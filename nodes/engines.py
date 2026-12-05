"""Render engines for Restyle: how one frame is repainted.

The Restyle loop (optical flow, feedback, colour hold, cadence, resume) stays
the same for every model. An engine only answers "repaint this frame at this
denoise". Without an `engine` input Restyle uses the classic path (any
SD / SDXL / Flux model through the KSampler, with an optional ControlNet).

- Engine · Fun Control: Z-Image Turbo / Qwen Image 2.1 Fun ControlNet
  (Load Model Patch) applied per frame, up to three control maps, optional
  source frame as inpaint guide.
- Engine · P-H3: P-H3-Image (MiniMax H3 based, 8-step distilled, no CFG).
  img2img by truncating the distilled sigma grid on an encoded AV latent.
"""

from __future__ import annotations

import math

import torch

from ._common import CAT_RENDER, check_interrupt

ENGINE = "DIFFORUM_ENGINE"

# P-H3-Image distilled schedule (official template, ManualSigmas)
PH3_GRID = "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0"


def parse_sigmas(text: str) -> list[float]:
    vals = [float(t) for t in str(text).replace(";", ",").split(",") if t.strip()]
    if len(vals) < 2:
        raise ValueError("sigmas: give at least two values, ending with 0.0")
    return vals


def truncate_grid(grid: list[float], denoise: float, mode: str = "nearest") -> list[float]:
    """Sigmas for img2img at `denoise` on a distilled grid.

    The model was trained on the grid points only, so the start sigma is
    snapped to a grid point (nearest, or the next one below with "floor")
    and the tail of the grid is kept. denoise 1.0 = the full grid.
    """
    d = max(0.0, min(1.0, float(denoise)))
    pts = grid[:-1]                      # last value is the terminal 0.0
    if mode == "range":
        # the P-H3 grid is top-heavy (6 of 8 sigmas above 0.81): below ~0.6 the frame
        # barely changes, so map denoise 0..1 onto start sigma 0.6..0.98 first
        d = 0.6 + 0.38 * d
        mode = "nearest"
    if mode == "floor":
        cand = [i for i, s in enumerate(pts) if s <= d + 1e-9]
        i = cand[0] if cand else len(pts) - 1
    else:
        i = min(range(len(pts)), key=lambda k: abs(pts[k] - d))
    return grid[i:]


class Engine:
    """Base: build a per-frame `diffuse(img, f, denoise, positive, negative, seed)`."""

    name = "base"
    size_multiple = 8
    fixed_cfg = None

    def describe(self) -> str:
        return self.name

    def build(self, ctx: dict):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Fun Control (Z-Image / Qwen Image 2.1 Fun ControlNet as a model patch)
# ---------------------------------------------------------------------------

class FunControlEngine(Engine):
    name = "fun control"
    size_multiple = 16

    def __init__(self, model_patch, maps, start_percent, end_percent, source_as_inpaint):
        self.model_patch = model_patch
        self.maps = maps                 # [(images [N,H,W,3], strength)]
        self.start, self.end = float(start_percent), float(end_percent)
        self.inpaint = bool(source_as_inpaint)

    def describe(self):
        s = ", ".join(f"map{i + 1} {st:.2f}" for i, (_m, st) in enumerate(self.maps))
        return f"fun control ({s or 'no map'}, {self.start:.2f}-{self.end:.2f}" \
               f"{', source inpaint' if self.inpaint else ''})"

    def build(self, ctx):
        from nodes import common_ksampler

        from ._common import call_comfy_node

        model, vae, n = ctx["model"], ctx["vae"], ctx["n"]
        w, h = ctx["width"], ctx["height"]
        from ..core.engine import resize_bhwc

        maps = []
        for imgs, st in self.maps:
            m = resize_bhwc(imgs[..., :3].float(), w, h)
            maps.append((m, float(st)))

        def frame_of(m, f):
            i = min(m.shape[0] - 1, round(f * (m.shape[0] - 1) / max(1, n - 1)))
            return m[i:i + 1]

        def diffuse(img, f, denoise, pos, neg, seed, steps, cfg, sampler_name, scheduler):
            check_interrupt()
            patched = model                  # always patch the clean base model (patches stack)
            for m, st in maps:
                if st == 0.0:
                    continue
                kw = dict(model=patched, model_patch=self.model_patch, vae=vae, strength=st,
                          image=frame_of(m, f), start_percent=self.start, end_percent=self.end)
                if self.inpaint:
                    kw["inpaint_image"] = img[..., :3]
                patched = call_comfy_node("ZImageFunControlnet", **kw)[0]
            latent = {"samples": vae.encode(img[..., :3])}
            out = common_ksampler(patched, int(seed), int(steps), float(cfg), sampler_name, scheduler,
                                  pos, neg, latent, denoise=float(denoise))[0]
            image = vae.decode(out["samples"])
            if image.dim() == 5:
                image = image.reshape(-1, *image.shape[-3:])
            return image[:1]

        return diffuse


# ---------------------------------------------------------------------------
# P-H3-Image
# ---------------------------------------------------------------------------

class PH3Engine(Engine):
    name = "p-h3"
    size_multiple = 32
    fixed_cfg = 1.0

    def __init__(self, sampler_name, sigmas, snap, positive=None):
        self.sampler_name = sampler_name
        self.grid = parse_sigmas(sigmas)
        self.snap = snap
        self.positive = positive

    def describe(self):
        return f"p-h3 ({self.sampler_name}, {len(self.grid) - 1}-step grid, snap {self.snap})"

    def build(self, ctx):
        import comfy.nested_tensor
        import comfy.sample
        import comfy.samplers

        model, vae = ctx["model"], ctx["vae"]
        sampler = comfy.samplers.sampler_object(self.sampler_name)
        own_pos = self.positive

        def diffuse(img, f, denoise, pos, neg, seed, steps, cfg, sampler_name, scheduler):
            check_interrupt()
            cond = own_pos if own_pos is not None else pos
            sig = truncate_grid(self.grid, denoise, self.snap if self.snap in ("floor", "range") else "nearest")
            if len(sig) < 2:
                return img[..., :3]
            video = vae.encode(img[..., :3])
            if video.dim() == 4:                       # [B,C,H,W] -> [B,C,1,H,W]
                video = video.unsqueeze(2)
            audio = torch.zeros([video.shape[0], 32, 2, 2], dtype=video.dtype, device=video.device)
            latent = comfy.nested_tensor.NestedTensor((video, audio))
            noise = comfy.sample.prepare_noise(latent, int(seed))
            sigmas = torch.tensor(sig, dtype=torch.float32)
            out = comfy.sample.sample_custom(model, noise, 1.0, sampler, sigmas, cond, cond, latent,
                                             disable_pbar=True, seed=int(seed))
            if getattr(out, "is_nested", False):
                out = out.unbind()[0]
            image = vae.decode(out)
            if image.dim() == 5:
                image = image.reshape(-1, *image.shape[-3:])
            return image[:1]

        return diffuse


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

class DifforumEngineFunControl:
    """Restyle engine for Z-Image Turbo / Qwen Image 2.1 Fun ControlNet Union.

    Load the control with Load Model Patch (e.g.
    Z-Image-Turbo-Fun-Controlnet-Union-2.1-2601-8steps). The patch is applied
    to the clean base model on every frame with that frame's control map.
    Maps: depth, HED / scribble (for line art), pose, canny, MLSD, gray.
    Normal maps are not a trained condition. Two maps: split the strength
    (e.g. depth 0.5 + HED 0.35). Use Restyle steps 8, cfg 1, euler / simple."""

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        f = {"default": 0.8, "min": 0.0, "max": 2.0, "step": 0.05}
        return {
            "required": {
                "model_patch": ("MODEL_PATCH",),
                "control_1": ("IMAGE", {"tooltip": "Control map frames (depth / HED / pose ...)."}),
                "strength_1": ("FLOAT", f),
                "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "end_percent": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01}),
                "source_as_inpaint": ("BOOLEAN", {"default": False,
                                      "tooltip": "Feed the frame being painted as the Fun inpaint guide "
                                                 "(holds layout at high denoise; experimental)."}),
            },
            "optional": {
                "control_2": ("IMAGE",),
                "strength_2": ("FLOAT", dict(f, default=0.35)),
                "control_3": ("IMAGE",),
                "strength_3": ("FLOAT", dict(f, default=0.3)),
            },
        }

    RETURN_TYPES = (ENGINE,)
    RETURN_NAMES = ("engine",)
    FUNCTION = "make"
    CATEGORY = CAT_RENDER

    def make(self, model_patch, control_1, strength_1, start_percent, end_percent, source_as_inpaint,
             control_2=None, strength_2=0.35, control_3=None, strength_3=0.3):
        maps = [(control_1, strength_1)]
        if control_2 is not None:
            maps.append((control_2, strength_2))
        if control_3 is not None:
            maps.append((control_3, strength_3))
        return (FunControlEngine(model_patch, maps, start_percent, end_percent, source_as_inpaint),)


class DifforumEnginePH3:
    """Restyle engine for P-H3-Image (Pruna, MiniMax H3 based, 8-step, no CFG).

    Model: UNETLoader (minimax_h3_fl2va / p-h3-image) + the P-H3 LoRA ->
    ModelSamplingMiniMaxH3 at 1.0 / 1.0. VAE: the P-H3 VAE. Conditioning:
    p-h3-image Conditioning (prompt, width / height = Restyle working size,
    multiple of 32) -> `positive` here or into Restyle.

    snap "range" (default): Restyle denoise 0..1 maps onto start sigma 0.6..0.98,
    then the nearest grid point - the useful band of a top-heavy distilled grid
    (denoise 0.45 -> 0.81, 2 steps; 0.75 -> 0.88, 3 steps; 0.9 -> 0.95, 5 steps).
    "nearest" / "floor" read denoise as the sigma itself (0.53 = a polish pass).
    Restyle steps / cfg / scheduler are ignored.
    euler keeps the frame deterministic for a given input (calmer video);
    er_sde re-injects noise every step (more boil)."""

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sampler_name": (["euler", "er_sde", "res_multistep", "dpmpp_2m"], {"default": "euler"}),
                "sigmas": ("STRING", {"default": PH3_GRID, "multiline": False,
                           "tooltip": "The distilled schedule; img2img starts at a point of it."}),
                "snap": (["range", "nearest", "floor"], {"default": "range",
                         "tooltip": "range: denoise 0..1 -> start sigma 0.6..0.98 (useful band). "
                                    "nearest / floor: denoise is the start sigma itself."}),
            },
            "optional": {
                "positive": ("CONDITIONING", {"tooltip": "From p-h3-image Conditioning. Without it Restyle's "
                                                         "positive is used (it must come from the same node)."}),
            },
        }

    RETURN_TYPES = (ENGINE,)
    RETURN_NAMES = ("engine",)
    FUNCTION = "make"
    CATEGORY = CAT_RENDER

    def make(self, sampler_name, sigmas, snap, positive=None):
        parse_sigmas(sigmas)
        return (PH3Engine(sampler_name, sigmas, snap, positive),)


def steps_for(steps: int, denoise: float, scaling: bool) -> int:
    return max(1, math.ceil(int(steps) * denoise)) if scaling and 0.0 < denoise < 1.0 else int(steps)


NODE_CLASS_MAPPINGS = {
    "Difforum_EngineFunControl": DifforumEngineFunControl,
    "Difforum_EnginePH3": DifforumEnginePH3,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Difforum_EngineFunControl": "Difforum · Engine · Fun Control (Z-Image / Qwen)",
    "Difforum_EnginePH3": "Difforum · Engine · P-H3-Image",
}
