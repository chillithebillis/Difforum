"""
Optical-flow temporal stabilizer (anti-flicker). Feedback animations flicker
because each frame re-rolls texture; naive frame blending fixes that but ghosts
anything that moves. This aligns the previous stabilized frame onto the current
one along dense optical flow first, then blends only where the alignment is
photometrically trustworthy - flicker dies, motion stays crisp.

Flow comes from OpenCV Farneback (lazy import, computed at reduced scale for
speed); the warp and blend are torch. Frames are [N,H,W,3] in 0..1.
"""

from __future__ import annotations

import numpy as np
import torch


def _flow_cur_to_prev(cur_g: np.ndarray, prev_g: np.ndarray, scale: float) -> np.ndarray:
    import cv2
    h, w = cur_g.shape
    if scale < 1.0:
        sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
        a = cv2.resize(cur_g, (sw, sh), interpolation=cv2.INTER_AREA)
        b = cv2.resize(prev_g, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        a, b = cur_g, prev_g
    flow = cv2.calcOpticalFlowFarneback(
        a, b, None, pyr_scale=0.5, levels=3, winsize=21,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    if scale < 1.0:
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= w / a.shape[1]
        flow[..., 1] *= h / a.shape[0]
    return flow


def _warp_by_flow(img: torch.Tensor, flow: np.ndarray) -> torch.Tensor:
    """Sample `img` [1,H,W,3] at pos+flow (flow maps current -> previous)."""
    _, h, w, _ = img.shape
    dev, dt = img.device, img.dtype
    fl = torch.from_numpy(flow).to(dev, dt)
    ys, xs = torch.meshgrid(
        torch.arange(h, device=dev, dtype=dt),
        torch.arange(w, device=dev, dtype=dt), indexing="ij")
    gx = ((xs + fl[..., 0]) / (w - 1)) * 2.0 - 1.0
    gy = ((ys + fl[..., 1]) / (h - 1)) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    chw = img.permute(0, 3, 1, 2)
    out = torch.nn.functional.grid_sample(
        chw, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.permute(0, 2, 3, 1)


def stabilize(frames: torch.Tensor, strength: float = 0.5,
              flow_scale: float = 0.5, error_gate: float = 0.15) -> torch.Tensor:
    """Flow-consistent temporal smoothing over a frame batch.

    strength: how much history to keep (0 = off, ~0.5 = strong deflicker).
    flow_scale: resolution factor for the flow computation (0.5 = fast).
    error_gate: photometric error above which blending shuts off (occlusions,
    new content) so moving/changing areas never ghost.
    """
    try:
        import cv2  # noqa: F401
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"OpenCV needed for flow stabilization ({e}). pip install opencv-python")
    if strength <= 0.0 or frames.shape[0] < 2:
        return frames

    s = float(min(0.95, strength))
    out = [frames[0:1]]
    prev_stab = frames[0:1]
    prev_g = (frames[0].mean(dim=-1).cpu().numpy() * 255).astype(np.uint8)
    for i in range(1, frames.shape[0]):
        cur = frames[i:i + 1]
        cur_g = (frames[i].mean(dim=-1).cpu().numpy() * 255).astype(np.uint8)
        flow = _flow_cur_to_prev(cur_g, prev_g, float(flow_scale))
        aligned = _warp_by_flow(prev_stab, flow)
        err = (aligned - cur).abs().mean(dim=-1, keepdim=True)          # [1,H,W,1]
        # judge mismatch over a neighbourhood, not per pixel, so grain/boil
        # (the thing we are removing) does not shut the blend off itself
        err = torch.nn.functional.avg_pool2d(
            err.permute(0, 3, 1, 2), 5, stride=1, padding=2).permute(0, 2, 3, 1)
        conf = (1.0 - err / max(1e-4, float(error_gate))).clamp(0.0, 1.0)
        w = s * conf
        stab = (cur * (1.0 - w) + aligned * w).clamp(0.0, 1.0)
        out.append(stab)
        prev_stab = stab
        prev_g = cur_g
    return torch.cat(out, dim=0)


MOSH_MODES = ("grid", "melt", "edge")


def datamosh(frames: torch.Tensor, intensity: float = 0.7, mode: str = "grid",
             block_size: int = 16, flow_scale: float = 0.5) -> torch.Tensor:
    """Datamosh: keep the motion vectors, drop the refresh. Each output frame
    is the previous OUTPUT warped by the real motion field, mixed with the true
    frame by intensity - the classic I-frame-removal smear, controllable."""
    import cv2
    if mode not in MOSH_MODES:
        raise ValueError(f"unknown mosh mode {mode!r}, pick from {MOSH_MODES}")
    n = frames.shape[0]
    if n < 2 or intensity <= 0.0:
        return frames
    h, w = frames.shape[1], frames.shape[2]
    out = [frames[0:1]]
    prev_out = frames[0:1]
    prev_g = (frames[0].mean(dim=-1).cpu().numpy() * 255).astype(np.uint8)
    for i in range(1, n):
        cur = frames[i:i + 1]
        cur_g = (frames[i].mean(dim=-1).cpu().numpy() * 255).astype(np.uint8)
        flow = _flow_cur_to_prev(cur_g, prev_g, float(flow_scale))
        if mode == "grid":
            bs = max(4, int(block_size))
            small = cv2.resize(flow, (max(1, w // bs), max(1, h // bs)),
                               interpolation=cv2.INTER_AREA)
            flow = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        elif mode == "melt":
            flow = cv2.GaussianBlur(flow, (0, 0), 9) * 1.6
        else:  # edge: mosh only along contours
            edges = cv2.Canny(cur_g, 60, 120)
            mask = cv2.dilate(edges, np.ones((5, 5), np.uint8)) / 255.0
            flow = flow * mask[..., None]
        pred = _warp_by_flow(prev_out, flow)
        mixed = (cur * (1.0 - intensity) + pred * intensity).clamp(0.0, 1.0)
        out.append(mixed)
        prev_out = mixed
        prev_g = cur_g
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------------------
# v1.2: flow with a validity mask (occlusion + out-of-frame) and RAFT option
# ---------------------------------------------------------------------------

FLOW_METHODS = ("farneback", "raft")
_RAFT = {}


def _raft_flow(a_g: np.ndarray, b_g: np.ndarray, scale: float) -> np.ndarray:
    """Dense flow a -> b with torchvision RAFT-small (weights download once)."""
    import torch.nn.functional as F
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if "m" not in _RAFT:
        _RAFT["m"] = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).eval().to(dev)
    h, w = a_g.shape
    sh = max(64, int(round(h * scale / 8)) * 8)
    sw = max(64, int(round(w * scale / 8)) * 8)

    def prep(g):
        t = torch.from_numpy(g).float().div(127.5).sub(1.0)[None, None].repeat(1, 3, 1, 1)
        return F.interpolate(t, size=(sh, sw), mode="bilinear", align_corners=False).to(dev)

    with torch.no_grad():
        fl = _RAFT["m"](prep(a_g), prep(b_g), num_flow_updates=12)[-1]
    fl = F.interpolate(fl, size=(h, w), mode="bilinear", align_corners=False)[0]
    fl[0] *= w / sw
    fl[1] *= h / sh
    return fl.permute(1, 2, 0).cpu().numpy().astype(np.float32)


def flow_between(a_g: np.ndarray, b_g: np.ndarray, scale: float = 0.5,
                 method: str = "farneback") -> np.ndarray:
    """Flow mapping pixels of `a` to their position in `b` ([H,W,2], pixels)."""
    if method == "raft":
        try:
            return _raft_flow(a_g, b_g, scale)
        except Exception:  # no torchvision / no weights: fall back quietly
            pass
    return _flow_cur_to_prev(a_g, b_g, scale)


def flow_validity(flow_cp: np.ndarray, flow_pc: np.ndarray, tol: float = 1.0,
                  rel: float = 0.05, feather: int = 3) -> np.ndarray:
    """Which current pixels can trust the warped previous frame (0..1, [H,W]).

    flow_cp maps current -> previous, flow_pc previous -> current. A pixel is
    valid when the round trip comes back (forward-backward consistency, i.e.
    not occluded or newly revealed) and its source lies inside the frame -
    the border pixels that `padding_mode=border` would smear are invalid.
    """
    import cv2
    h, w = flow_cp.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xs + flow_cp[..., 0], ys + flow_cp[..., 1]
    inside = (px >= 0) & (px <= w - 1) & (py >= 0) & (py <= h - 1)
    back = cv2.remap(flow_pc, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err = np.square(flow_cp + back).sum(-1)
    mag = np.square(flow_cp).sum(-1) + np.square(back).sum(-1)
    ok = (err <= rel * mag + tol * tol) & inside
    m = ok.astype(np.float32)
    if feather > 0:
        m = cv2.erode(m, np.ones((3, 3), np.uint8))
        m = cv2.GaussianBlur(m, (0, 0), feather)
    return np.clip(m, 0.0, 1.0)


def warp_with_validity(prev: torch.Tensor, cur_g: np.ndarray, prev_g: np.ndarray,
                       scale: float = 0.5, method: str = "farneback",
                       occlusion: bool = True):
    """Warp `prev` [1,H,W,3] onto the current frame; return (aligned, mask [1,H,W,1])."""
    f_cp = flow_between(cur_g, prev_g, scale, method)
    aligned = _warp_by_flow(prev, f_cp)
    if not occlusion:
        return aligned, torch.ones_like(aligned[..., :1])
    f_pc = flow_between(prev_g, cur_g, scale, method)
    m = flow_validity(f_cp, f_pc)
    return aligned, torch.from_numpy(m)[None, ..., None].to(aligned.device, aligned.dtype)


def warp_carry(img: torch.Tensor, conf: torch.Tensor, cur_g: np.ndarray, prev_g: np.ndarray,
               scale: float = 0.5, method: str = "farneback", occlusion: bool = True):
    """Warp `img` [1,H,W,3] and its confidence [1,H,W,1] onto the current frame.

    The confidence is carried along the chain (warped, then multiplied by this step's
    forward-backward validity), so a region that was occluded two frames ago stays
    marked as untrusted instead of being smeared into a "valid" area.
    """
    f_cp = flow_between(cur_g, prev_g, scale, method)
    aligned = _warp_by_flow(img, f_cp)
    carried = _warp_by_flow(conf.expand(-1, -1, -1, 3).contiguous(), f_cp)[..., :1].clamp(0, 1)
    if occlusion:
        f_pc = flow_between(prev_g, cur_g, scale, method)
        m = torch.from_numpy(flow_validity(f_cp, f_pc))[None, ..., None].to(aligned.device, aligned.dtype)
        carried = carried * m
    return aligned, carried


def blend_tween(a: torch.Tensor, ca: torch.Tensor, b: torch.Tensor, cb: torch.Tensor, alpha: float,
                eps: float = 1e-3) -> torch.Tensor:
    """In-between frame from the previous key `a` (carried forward) and the next key `b`
    (carried backward). Each side is weighted by its time distance and its confidence;
    where neither side is trusted, fall back to the plain time crossfade of the two
    painted keys (never to the raw source frame)."""
    wa = (1.0 - alpha) * ca
    wb = alpha * cb
    tot = wa + wb
    mixed = (a * wa + b * wb) / tot.clamp_min(eps)
    plain = a * (1.0 - alpha) + b * alpha
    k = (tot / 0.05).clamp(0, 1)          # smooth hand-over to the plain crossfade
    return mixed * k + plain * (1 - k)
