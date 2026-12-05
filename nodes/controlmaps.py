"""Difforum · Control Maps - steady depth / line / mask maps for any ControlNet."""
from __future__ import annotations

import torch

from ._common import CAT_RENDER


class DifforumControlMaps:
    """Make control maps hold still before a ControlNet sees them.

    - depth: one range for the whole clip (no breathing) + smoothing along the clip's motion
    - line: soft XDoG pencil (or Sobel), blurred and scaled - a light line, not Canny texture
    - mask (SAM, any MASK): full control on the subject, `outside_*` on the rest
    - combined: depth with the light line drawn in, for single-input ControlNets
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "images": ("IMAGE", {"tooltip": "The clip (or frames) the maps are made for."}),
            "depth_normalize": (["clip", "frame", "off"], {"default": "clip",
                                "tooltip": "clip = one depth range for the whole shot: the map stops breathing."}),
            "temporal": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.95, "step": 0.05,
                         "tooltip": "Smooth the maps along the clip's own motion (0 = off)."}),
            "line": (["xdog", "sobel", "none"], {"default": "xdog",
                     "tooltip": "xdog = soft pencil line, steady over time; sobel = gradient edges."}),
            "line_detail": ("FLOAT", {"default": 0.8, "min": 0.3, "max": 3.0, "step": 0.1,
                            "tooltip": "Line scale (blur sigma): low = fine detail, high = only big shapes."}),
            "line_softness": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 6.0, "step": 0.25,
                              "tooltip": "Blur applied to the line map afterwards."}),
            "line_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                              "tooltip": "Brightness of the line map (a light line = 0.3-0.6)."}),
            "combine_line": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                             "tooltip": "How much line is drawn into the `combined` depth map."}),
        }, "optional": {
            "depth": ("IMAGE", {"tooltip": "Depth batch (Depth Anything 3 / V2, any). Without it, depth = grey."}),
            "mask": ("MASK", {"tooltip": "Subject mask (SAM 3.1, rembg...). 1 = subject."}),
            "outside_line": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                             "tooltip": "Line kept outside the mask (0 = background has no line)."}),
            "outside_depth_blur": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 64.0, "step": 1.0,
                                   "tooltip": "Blur of the depth outside the mask: keeps the layout, frees the detail."}),
            "mask_feather": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 48.0, "step": 1.0}),
        }}

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("depth", "line", "combined", "mask", "info")
    FUNCTION = "run"
    CATEGORY = CAT_RENDER

    def run(self, images, depth_normalize, temporal, line, line_detail, line_softness, line_strength,
            combine_line, depth=None, mask=None, outside_line=0.25, outside_depth_blur=12.0, mask_feather=6.0):
        from ..core.controlmaps import (blur_maps, feather, mask_bhw1, normalize_depth, soften, sobel_lines,
                                        temporal_smooth, xdog)
        from ..core.engine import resize_bhwc
        frames = images[..., :3].float()
        n, h, w = frames.shape[0], frames.shape[1], frames.shape[2]
        notes = []

        if depth is not None:
            d = depth[..., :3].float()
            if d.shape[1] != h or d.shape[2] != w:
                d = resize_bhwc(d, w, h)
            if d.shape[0] != n:
                idx = [min(d.shape[0] - 1, round(i * (d.shape[0] - 1) / max(1, n - 1))) for i in range(n)]
                d = d[idx]
            d = normalize_depth(d, depth_normalize)
            notes.append(f"depth {depth_normalize}")
        else:
            d = torch.full_like(frames, 0.5)
            notes.append("no depth (grey)")

        if line == "xdog":
            ln = xdog(frames, sigma=float(line_detail))
        elif line == "sobel":
            ln = sobel_lines(frames, blur=float(line_detail))
        else:
            ln = torch.zeros_like(frames)
        ln = soften(ln, blur=float(line_softness), strength=float(line_strength))
        notes.append(f"line {line} (detail {line_detail:.1f}, soft {line_softness:.1f}, x{line_strength:.2f})")

        if float(temporal) > 0:
            d = temporal_smooth(d, frames, float(temporal))
            ln = temporal_smooth(ln, frames, float(temporal))
            notes.append(f"temporal {temporal:.2f}")

        m = mask_bhw1(mask, n, h, w)
        if m is not None:
            m = feather(m, float(mask_feather))
            ln = ln * (m + (1 - m) * float(outside_line))
            if float(outside_depth_blur) > 0:
                d = d * m + blur_maps(d, float(outside_depth_blur)) * (1 - m)
            notes.append(f"mask: outside line x{outside_line:.2f}, depth blur {outside_depth_blur:.0f}")
            out_mask = m[..., 0]
        else:
            out_mask = torch.ones((n, h, w))

        comb = (d * (1 - float(combine_line) * ln) + float(combine_line) * ln).clamp(0, 1) \
            if float(combine_line) > 0 else d
        info = f"{n} frames {w}x{h}: " + ", ".join(notes)
        return (d.contiguous(), ln.contiguous(), comb.contiguous(), out_mask.contiguous(), info)


NODE_CLASS_MAPPINGS = {"Difforum_ControlMaps": DifforumControlMaps}
NODE_DISPLAY_NAME_MAPPINGS = {"Difforum_ControlMaps": "Difforum · Control Maps"}
