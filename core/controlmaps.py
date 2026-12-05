"""Control maps that hold still: clip-wide depth normalisation, flow-guided temporal
smoothing, soft XDoG lines and subject masks.

A ControlNet repeats what it is shown. Depth estimated frame by frame is normalised frame
by frame (the far wall turns from black to grey when someone walks in) and Canny on a photo
re-draws its texture every frame, so the render flickers even with a fixed seed. These
helpers make the maps themselves steady before any model sees them.
"""
from __future__ import annotations

import numpy as np
import torch


def to_gray_u8(img: torch.Tensor) -> np.ndarray:
    """[1,H,W,C] or [H,W,C] float 0-1 -> uint8 [H,W]."""
    a = img[0] if img.dim() == 4 else img
    a = a[..., :3].float()
    g = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) if a.shape[-1] >= 3 else a[..., 0]
    return (g.clamp(0, 1) * 255).byte().cpu().numpy()


def normalize_depth(depth: torch.Tensor, mode: str = "clip", lo_pct: float = 2.0,
                    hi_pct: float = 98.0) -> torch.Tensor:
    """Depth batch [B,H,W,C] -> 0-1 grey [B,H,W,3].

    clip  = one range for the whole clip (no breathing)
    frame = per-frame stretch (what most estimators already do)
    off   = untouched
    """
    d = depth[..., :3].float().mean(-1, keepdim=True)
    if mode == "off":
        return d.expand(-1, -1, -1, 3).clamp(0, 1)
    if mode == "frame":
        flat = d.reshape(d.shape[0], -1)
        lo = torch.quantile(flat, lo_pct / 100, dim=1).view(-1, 1, 1, 1)
        hi = torch.quantile(flat, hi_pct / 100, dim=1).view(-1, 1, 1, 1)
    else:
        sample = d.reshape(-1)
        if sample.numel() > 4_000_000:   # quantile on a strided sample is plenty
            sample = sample[:: sample.numel() // 4_000_000 + 1]
        lo = torch.quantile(sample, lo_pct / 100)
        hi = torch.quantile(sample, hi_pct / 100)
    out = ((d - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
    return out.expand(-1, -1, -1, 3).contiguous()


def temporal_smooth(maps: torch.Tensor, frames: torch.Tensor, amount: float = 0.5,
                    flow_scale: float = 0.5, method: str = "farneback") -> torch.Tensor:
    """Exponential smoothing of a map batch along the clip's own motion.

    Each map is blended with the previous smoothed map warped onto it, only where the
    flow is trusted (forward-backward check); `amount` 0 = off, 0.8 = very steady.
    """
    amount = float(max(0.0, min(0.95, amount)))
    if amount <= 0 or maps.shape[0] < 2:
        return maps
    from .flow import warp_with_validity
    out = [maps[0:1].float()]
    prev_g = to_gray_u8(frames[0:1])
    for i in range(1, maps.shape[0]):
        g = to_gray_u8(frames[min(i, frames.shape[0] - 1):][:1])
        warped, valid = warp_with_validity(out[-1], g, prev_g, flow_scale, method, True)
        w = amount * valid
        out.append(maps[i:i + 1].float() * (1 - w) + warped * w)
        prev_g = g
    return torch.cat(out, 0).clamp(0, 1)


def xdog(frames: torch.Tensor, sigma: float = 0.8, k: float = 1.6, p: float = 20.0,
         eps: float = 0.0, phi: float = 10.0) -> torch.Tensor:
    """Soft line drawing (eXtended Difference of Gaussians), white lines on black, [B,H,W,3].

    Smoother and far steadier over time than Canny: it follows tone edges, not texture
    thresholds, and keeps a soft falloff a ControlNet reads as 'a light pencil line'.
    """
    import cv2
    out = []
    for i in range(frames.shape[0]):
        g = to_gray_u8(frames[i:i + 1]).astype(np.float32) / 255.0
        g1 = cv2.GaussianBlur(g, (0, 0), sigma)
        g2 = cv2.GaussianBlur(g, (0, 0), sigma * k)
        s = (1 + p) * g1 - p * g2
        e = np.where(s >= eps, 1.0, 1.0 + np.tanh(phi * (s - eps)))
        line = 1.0 - np.clip(e, 0, 1)          # lines = 1
        out.append(torch.from_numpy(line.astype(np.float32)))
    t = torch.stack(out, 0).unsqueeze(-1)
    return t.expand(-1, -1, -1, 3).contiguous()


def sobel_lines(frames: torch.Tensor, blur: float = 1.0) -> torch.Tensor:
    """Gradient-magnitude lines, normalised per clip, [B,H,W,3]."""
    import cv2
    mags = []
    for i in range(frames.shape[0]):
        g = to_gray_u8(frames[i:i + 1]).astype(np.float32) / 255.0
        if blur > 0:
            g = cv2.GaussianBlur(g, (0, 0), blur)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        mags.append(np.sqrt(gx * gx + gy * gy))
    m = np.stack(mags, 0)
    hi = np.percentile(m, 99) or 1.0
    t = torch.from_numpy(np.clip(m / hi, 0, 1).astype(np.float32)).unsqueeze(-1)
    return t.expand(-1, -1, -1, 3).contiguous()


def soften(maps: torch.Tensor, blur: float = 1.0, gamma: float = 1.0, strength: float = 1.0) -> torch.Tensor:
    """Blur, curve and scale a line map (light pencil, not ink)."""
    import cv2
    m = maps.float()
    if blur > 0:
        m = torch.stack([torch.from_numpy(cv2.GaussianBlur(m[i].numpy(), (0, 0), blur)) for i in range(m.shape[0])])
        if m.dim() == 3:
            m = m.unsqueeze(-1).expand(-1, -1, -1, 3)
    if gamma != 1.0:
        m = m.clamp(0, 1) ** float(gamma)
    return (m * float(strength)).clamp(0, 1).contiguous()


def mask_bhw1(mask: torch.Tensor | None, n: int, h: int, w: int) -> torch.Tensor | None:
    """ComfyUI MASK [B,H,W] (or [H,W]) -> [n,h,w,1] float, resized and length-matched."""
    if mask is None:
        return None
    m = mask.float()
    if m.dim() == 2:
        m = m.unsqueeze(0)
    if m.dim() == 4:
        m = m[..., 0]
    if m.shape[1] != h or m.shape[2] != w:
        m = torch.nn.functional.interpolate(m.unsqueeze(1), size=(h, w), mode="bilinear",
                                            align_corners=False).squeeze(1)
    if m.shape[0] != n:
        idx = [min(m.shape[0] - 1, round(i * (m.shape[0] - 1) / max(1, n - 1))) for i in range(n)]
        m = m[idx]
    return m.clamp(0, 1).unsqueeze(-1)


def feather(mask: torch.Tensor, radius: float) -> torch.Tensor:
    """Soft edge for a [B,H,W,1] mask."""
    if radius <= 0:
        return mask
    import cv2
    out = [torch.from_numpy(cv2.GaussianBlur(mask[i, ..., 0].numpy(), (0, 0), radius)) for i in range(mask.shape[0])]
    return torch.stack(out, 0).unsqueeze(-1).clamp(0, 1)


def blur_maps(maps: torch.Tensor, radius: float) -> torch.Tensor:
    import cv2
    if radius <= 0:
        return maps
    return torch.stack([torch.from_numpy(cv2.GaussianBlur(maps[i].float().numpy(), (0, 0), radius))
                        for i in range(maps.shape[0])], 0).reshape(maps.shape)
