"""Warped noise: latent noise that travels with the picture.

A fixed seed paints texture that stays glued to the screen while things move
under it (the 'shower door'); a new seed per frame boils. Carrying the noise
along the optical flow keeps texture on the surfaces; `boil` mixes fresh
noise back in, from 0 (texture follows the motion) to 1 (new noise each frame).
Mixing keeps unit variance: n = sqrt(1-b) * warped + sqrt(b) * fresh.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def warp_latent(noise: torch.Tensor, flow: np.ndarray) -> torch.Tensor:
    """Move latent noise [1,C,h,w] along an image-space flow [H,W,2] (cur -> prev),
    nearest sampling so the values stay Gaussian (no blur)."""
    _, _, h, w = noise.shape
    H, W = flow.shape[:2]
    fl = torch.from_numpy(np.ascontiguousarray(flow)).permute(2, 0, 1)[None].float()
    fl = F.interpolate(fl, size=(h, w), mode="bilinear", align_corners=False)[0]
    fl[0] *= w / W
    fl[1] *= h / H
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32), indexing="ij")
    gx = ((xs + fl[0]) / max(1, w - 1)) * 2 - 1
    gy = ((ys + fl[1]) / max(1, h - 1)) * 2 - 1
    grid = torch.stack([gx, gy], -1)[None].to(noise.device, noise.dtype)
    return F.grid_sample(noise, grid, mode="nearest", padding_mode="reflection", align_corners=True)


class WarpedNoise:
    def __init__(self, seed: int, boil: float = 0.3):
        self.gen = torch.Generator().manual_seed(int(seed))
        self.boil = float(max(0.0, min(1.0, boil)))
        self.prev = None

    def fresh(self, shape) -> torch.Tensor:
        return torch.randn(shape, generator=self.gen)

    def next(self, shape, flow: np.ndarray | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Noise for the next painted frame. `mask` [1,H,W,1]: where the flow is not
        trusted (occlusions, borders) the noise is fresh."""
        shape = tuple(shape)
        if self.prev is None or flow is None or tuple(self.prev.shape) != shape:
            self.prev = self.fresh(shape)
            return self.prev.clone()
        warped = warp_latent(self.prev, flow)
        fresh = self.fresh(shape)
        b = self.boil
        if mask is not None:
            m = F.interpolate(mask.permute(0, 3, 1, 2).float().cpu(), size=shape[-2:], mode="nearest")
            b_map = b + (1.0 - b) * (1.0 - m)
        else:
            b_map = torch.full((1, 1) + shape[-2:], b)
        n = torch.sqrt(1.0 - b_map) * warped + torch.sqrt(b_map) * fresh
        self.prev = n
        return n.clone()


def noise_rms_change(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(math.sqrt(float(((a - b) ** 2).mean())))
