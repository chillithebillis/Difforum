"""Restyle (vid2vid look pass), Upscale, and the Workflow Switches panel."""

from __future__ import annotations

import math
import time

import torch

from ._common import (
    CAT_POST, CAT_RENDER, CAT_SETUP, PROMPT, call_comfy_node, check_interrupt, progress_bar,
)
from .direction import DIRECTION

# ---------------------------------------------------------------------------
# Restyle
# ---------------------------------------------------------------------------

RESTYLE_STYLES = {
    # feedback: how much of the previous stylized frame (carried along optical
    # flow) goes into the next one; hold: colour held to the source frame;
    # noise: extra grain before sampling; per_frame_seed: texture re-rolls.
    "clean restyle": dict(feedback=0.0, per_frame_seed=False, hold=0.7, denoise_mul=1.0, noise=0.0),
    "animatediff boil": dict(feedback=0.15, per_frame_seed=True, hold=0.6, denoise_mul=1.0, noise=0.01),
    "deforum morph": dict(feedback=0.55, per_frame_seed=False, hold=0.35, denoise_mul=1.0, noise=0.02),
    "disco flicker": dict(feedback=0.25, per_frame_seed=True, hold=0.15, denoise_mul=1.25, noise=0.04),
}


def _samplers():
    try:
        import comfy.samplers
        return comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SCHEDULERS
    except Exception:
        return ["euler", "lcm"], ["normal", "sgm_uniform"]


def _gray_u8(img: torch.Tensor):
    import numpy as np
    return (img[0].mean(dim=-1).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def _size(h: int, w: int, long_edge: int, mult: int = 8) -> tuple[int, int]:
    m = max(8, int(mult))
    if long_edge <= 0:
        return max(m, w // m * m), max(m, h // m * m)
    s = long_edge / max(h, w)
    return max(m, round(w * s / m) * m), max(m, round(h * s / m) * m)


class _Mapped:
    """Index a per-frame track made for another length."""

    def __init__(self, track, n_src: int, n: int):
        self.track, self.n_src, self.n = track, max(1, n_src), max(1, n)

    def _i(self, f: int) -> int:
        return min(self.n_src - 1, round(f * (self.n_src - 1) / max(1, self.n - 1)))

    def __getitem__(self, f):
        return self.track[self._i(f)]

    def __len__(self):
        return self.n


class DifforumRestyle:
    """Give a video-model render the Deforum / AnimateDiff / Disco look.

    MiniMax H3 or LTX supplies the motion; an image model (SDXL, SD1.5, Flux,
    turbo distills) re-paints every frame in your look, with the previous
    stylized frame carried along the video's optical flow and mixed in. That
    feedback is what made Deforum morph and AnimateDiff boil - here it rides on
    the video model's motion instead of a synthetic camera.

    Styles: clean restyle (steady), animatediff boil (texture re-rolls each
    frame), deforum morph (strong feedback smear), disco flicker (high denoise,
    per-frame seed, loose colour). `custom` uses feedback / seed_mode /
    color_hold as set. Connect a Director to use its scene prompts and energy.
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _samplers()
        return {
            "required": {
                "video": ("IMAGE", {"tooltip": "Frames from H3 / LTX / any video (Get Video Components)."}),
                "model": ("MODEL",),
                "positive": ("CONDITIONING", {"tooltip": "The look, e.g. 'oil painting, thick brush strokes'."}),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "style": (list(RESTYLE_STYLES) + ["custom"], {"default": "deforum morph"}),
                "denoise": ("FLOAT", {"default": 0.45, "min": 0.05, "max": 1.0, "step": 0.01,
                            "tooltip": "How much each frame is re-painted. 0.3 keeps the render, 0.6+ re-imagines it."}),
                "steps": ("INT", {"default": 12, "min": 1, "max": 100,
                          "tooltip": "Full-denoise steps; each frame runs steps x denoise."}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers, {"default": "euler"}),
                "scheduler": (schedulers, {"default": "normal"}),
                "cadence": ("INT", {"default": 1, "min": 1, "max": 8,
                            "tooltip": "Re-paint every Nth frame; the rest follow the flow. 2 = twice as fast."}),
                "long_edge": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 64,
                              "tooltip": "Working size. 0 = the video's size. Upscale afterwards for 2K."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "direction": (DIRECTION, {"tooltip": "Director: scene prompts (with CLIP) and the energy curve."}),
                "prompts": (PROMPT,),
                "feedback": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 0.95, "step": 0.05,
                             "tooltip": "custom: share of the previous stylized frame in the next one."}),
                "seed_mode": (["fixed", "per frame", "increment"], {"default": "fixed",
                              "tooltip": "custom: per frame = texture re-rolls every frame (boil / flicker)."}),
                "color_hold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                               "tooltip": "custom: how much each frame keeps the source colours."}),
                "follow_energy": ("BOOLEAN", {"default": True,
                                  "tooltip": "With a Director: denoise follows its energy curve (0.5 = as set)."}),
                "flow_scale": ("FLOAT", {"default": 0.5, "min": 0.25, "max": 1.0, "step": 0.25}),
                "control_net": ("CONTROL_NET",),
                "control_image": ("IMAGE",),
                "control_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.05}),
                "engine": ("DIFFORUM_ENGINE", {"tooltip": "How a frame is repainted: Engine · Fun Control "
                                               "(Z-Image / Qwen) or Engine · P-H3. Empty = KSampler path."}),
                "init_video": ("IMAGE", {"tooltip": "Frames to paint FROM (e.g. a Blender beauty pass). "
                                         "`video` still drives flow and colour."}),
                "ranges": ("STRING", {"default": "", "multiline": True,
                           "tooltip": "Per frame-range overrides, one per line: "
                                      "'0-35: cadence 1 feedback 0.1 seed fixed denoise 0.6'. "
                                      "Keys: cadence, feedback, seed (fixed / per frame), denoise, hold."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                                "tooltip": "Render a chunk: first frame (with `prev_frame` for continuity)."}),
                "end_frame": ("INT", {"default": 0, "min": 0, "max": 100000,
                              "tooltip": "Last frame + 1 of the chunk. 0 = to the end."}),
                "prev_frame": ("IMAGE", {"tooltip": "Last painted frame of the previous chunk (feedback "
                                         "continues across chunks)."}),
                "flow_method": (["farneback", "raft"], {"default": "farneback",
                                "tooltip": "raft: sharper, steadier flow (torchvision RAFT-small, weights download "
                                           "once). Falls back to farneback if unavailable."}),
                "occlusion": ("BOOLEAN", {"default": True,
                              "tooltip": "Only carry the previous frame where the flow round-trips and stays "
                                         "inside the frame: no ghosts on occlusions, no smeared borders."}),
                "noise_mode": (["seed", "warped"], {"default": "seed",
                               "tooltip": "warped: the sampling noise travels with the picture (texture sticks to "
                                          "surfaces). KSampler path only."}),
                "boil": ("FLOAT", {"default": 0.3, "min": 0.0, "max": 1.0, "step": 0.05,
                         "tooltip": "warped noise: share of fresh noise per frame. 0 = glued to motion, "
                                    "1 = new noise every frame (classic boil)."}),
                "tween": (["flow", "hold", "crossfade"], {"default": "flow",
                          "tooltip": "In-betweens when cadence > 1. flow = both painted keys carried by the "
                                     "clip's motion (smooth); hold = repeat the key (stop motion on twos / "
                                     "threes); crossfade = plain dissolve between keys."}),
                "mask": ("MASK", {"tooltip": "Subject mask (SAM 3.1...). Inside it `mask_feedback` replaces "
                                             "`feedback`: carry more of the painted subject so it stays itself "
                                             "while the background boils."}),
                "mask_feedback": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "Feedback inside the mask (outside keeps `feedback`)."}),
                "cache_name": ("STRING", {"default": "",
                               "tooltip": "Resume: every painted frame is saved to output/difforum_cache/"
                                          "<name>/; a re-run skips frames already there. Empty = off."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "report")
    FUNCTION = "run"
    CATEGORY = CAT_RENDER

    def run(self, video, model, positive, negative, vae, style, denoise, steps, cfg, sampler_name,
            scheduler, cadence, long_edge, seed, direction=None, prompts=None, feedback=0.35,
            seed_mode="fixed", color_hold=0.5, follow_energy=True, flow_scale=0.5, control_net=None,
            control_image=None, control_strength=0.6, engine=None, init_video=None, ranges="",
            start_frame=0, end_frame=0, prev_frame=None, cache_name="",
            flow_method="farneback", occlusion=True, noise_mode="seed", boil=0.3, tween="flow",
            mask=None, mask_feedback=0.7):
        from ..core.color import match_color
        from ..core.engine import resize_bhwc
        from ..core.state import FrameCache, resolve_dir
        from .render import launch_warning, make_diffuser

        preset = RESTYLE_STYLES.get(style)
        if preset is None:
            preset = dict(feedback=float(feedback), per_frame_seed=seed_mode in ("per frame", "increment"),
                          hold=float(color_hold), denoise_mul=1.0, noise=0.0)
        n = int(video.shape[0])
        mult = int(getattr(engine, "size_multiple", 8)) if engine is not None else 8
        w, h = _size(int(video.shape[1]), int(video.shape[2]), int(long_edge), mult)
        src = resize_bhwc(video[..., :3].float(), w, h)
        paint_src = src
        if init_video is not None:
            iv = resize_bhwc(init_video[..., :3].float(), w, h)
            idx = [min(iv.shape[0] - 1, round(i * (iv.shape[0] - 1) / max(1, n - 1))) for i in range(n)]
            paint_src = iv[idx]

        energy = None
        if direction is not None:
            if prompts is None and direction.prompts is not None and len(direction.prompts):
                prompts = direction.prompts
            if follow_energy and direction.strength is not None:
                nd = int(direction.params["max_frames"])
                energy = _Mapped([float(direction.strength.at(i)) for i in range(nd)], nd, n)
        if prompts is not None:
            prompts = _Mapped(prompts, len(prompts), n)

        rng = parse_ranges(ranges)
        base = float(denoise) * float(preset["denoise_mul"])

        def opt(f, key, default):
            for a, b, kv in rng:
                if a <= f < b and key in kv:
                    return kv[key]
            return default

        def denoise_at(f):
            d = float(opt(f, "denoise", base))
            d = d * (energy[f] / 0.5 if energy is not None else 1.0)
            return max(0.02, min(1.0, d))

        ctrl = None
        if control_net is not None:
            # depth / canny / lineart maps of the clip, or the clip itself (tile ControlNet)
            ctrl = resize_bhwc(control_image[..., :3].float(), w, h) if control_image is not None else src
            if ctrl.shape[0] != n:
                idx = [min(ctrl.shape[0] - 1, round(i * (ctrl.shape[0] - 1) / max(1, n - 1))) for i in range(n)]
                ctrl = ctrl[idx]

        run_cfg = float(engine.fixed_cfg) if getattr(engine, "fixed_cfg", None) is not None else float(cfg)
        wn_state = {}
        if engine is not None:
            eng = engine.build(dict(model=model, vae=vae, n=n, width=w, height=h))

            def diffuse(img, f, per_frame):
                d = denoise_at(f)
                pos = prompts[f] if prompts is not None and len(prompts) else positive
                sd = int(seed) + f if per_frame else int(seed)
                st = max(1, math.ceil(int(steps) * d)) if 0.0 < d < 1.0 else int(steps)
                return eng(img, f, d, pos, negative, sd, st, run_cfg, sampler_name, scheduler)
        else:
            noise_at = None
            if noise_mode == "warped" and engine is None:
                from ..core.noise import WarpedNoise
                wn = WarpedNoise(int(seed), float(boil))

                def noise_at(_f, shape):
                    return wn.next(shape, wn_state.get("flow"), wn_state.get("mask"))
            fixed = make_diffuser(model, vae, positive, negative, steps, cfg, sampler_name, scheduler,
                                  denoise_at, lambda _f: float(cfg), prompts, int(seed), "fixed",
                                  control_net=control_net, control_image=ctrl,
                                  control_strength=float(control_strength), step_scaling="by energy (fast)",
                                  noise_at=noise_at)
            per_seed = make_diffuser(model, vae, positive, negative, steps, cfg, sampler_name, scheduler,
                                     denoise_at, lambda _f: float(cfg), prompts, int(seed), "increment",
                                     control_net=control_net, control_image=ctrl,
                                     control_strength=float(control_strength), step_scaling="by energy (fast)")

            def diffuse(img, f, per_frame):
                return (per_seed if per_frame else fixed)(img, f)
        try:
            import cv2  # noqa: F401

            from ..core.flow import blend_tween, flow_between, warp_carry
            has_flow = True
        except Exception:
            has_flow = False

        cache = None
        cache_dir = resolve_dir(cache_name)
        if cache_dir:
            cache = FrameCache(cache_dir, dict(
                style=style, denoise=float(denoise), steps=int(steps), cfg=run_cfg, sampler=sampler_name,
                scheduler=scheduler, cadence=int(cadence), size=[w, h], n=n, seed=int(seed),
                feedback=preset["feedback"], hold=preset["hold"], ranges=ranges, flow=float(flow_scale),
                flow_method=flow_method, occlusion=bool(occlusion), noise=noise_mode, boil=float(boil),
                tween=tween, mask=float(mask.float().mean()) if mask is not None else -1.0,
                mask_feedback=float(mask_feedback),
                engine=engine.describe() if engine is not None else "ksampler",
                control=float(control_strength) if control_net is not None else 0.0,
                frames=float(video[..., :3].float().mean()), init=init_video is not None))

        first = max(0, min(n - 1, int(start_frame)))
        last = n if int(end_frame) <= 0 else max(first + 1, min(n, int(end_frame)))
        gen = torch.Generator().manual_seed(int(seed))
        pbar = progress_bar(last - first)
        out, prev_out, prev_g, keys, cached = [], None, None, 0, 0
        prev_conf = None
        pending = []   # in-betweens waiting for the next painted key: (frame, a, conf_a, gray)
        if prev_frame is not None and first > 0:
            prev_out = resize_bhwc(prev_frame[-1:, ..., :3].float(), w, h)
            prev_g = _gray_u8(src[first - 1:first]) if has_flow else None

        pending_key = [prev_out]   # the painted key the pending run started from

        def resolve(key_img, key_g):
            """Fill the pending in-betweens from both painted keys (bidirectional tween)."""
            if not pending:
                return
            span = len(pending) + 1
            b, cb, bg = key_img, torch.ones_like(key_img[..., :1]), key_g
            filled = [None] * len(pending)
            for i in range(len(pending) - 1, -1, -1):
                fi, a, ca, gi = pending[i]
                if tween == "hold":
                    filled[i] = pending_key[0]
                    continue
                if tween == "crossfade":
                    alpha = (i + 1) / span
                    filled[i] = (pending_key[0] * (1 - alpha) + key_img * alpha).clamp(0, 1)
                    continue
                if has_flow:
                    b, cb = warp_carry(b, cb, gi, bg, float(flow_scale), flow_method, bool(occlusion))
                    bg = gi
                alpha = (i + 1) / span
                filled[i] = blend_tween(a, ca, b, cb, alpha).clamp(0, 1) if has_flow else \
                    (a * (1 - alpha) + b * alpha).clamp(0, 1)
            for (fi, _a, _c, _g), img_i in zip(pending, filled):
                if cache is not None:
                    cache.save(fi, img_i)
                out.append(img_i)
            pending.clear()

        subj = None
        if mask is not None:
            from ..core.controlmaps import mask_bhw1
            subj = mask_bhw1(mask, n, h, w)[first:last]
        t0 = time.perf_counter()
        for f in range(first, last):
            check_interrupt()
            cur = src[f:f + 1]
            g = _gray_u8(cur) if has_flow else None
            if cache is not None and cache.has(f):
                img = cache.load(f)
                cached += 1
                resolve(img, g)
                pending_key[0] = img
                prev_conf = None
            else:
                aligned, valid, conf = None, None, None
                if prev_out is not None:
                    if has_flow:
                        c_in = prev_conf if prev_conf is not None else torch.ones_like(prev_out[..., :1])
                        aligned, conf = warp_carry(prev_out, c_in, g, prev_g, float(flow_scale),
                                                   flow_method, bool(occlusion))
                        valid = conf
                        if noise_mode == "warped":
                            wn_state["flow"] = flow_between(g, prev_g, float(flow_scale), flow_method)
                            wn_state["mask"] = valid
                    else:
                        aligned = prev_out
                fb = float(opt(f, "feedback", preset["feedback"]))
                hold = float(opt(f, "hold", preset["hold"]))
                cad = max(1, int(opt(f, "cadence", cadence)))
                per_frame = str(opt(f, "seed", "per frame" if preset["per_frame_seed"] else "fixed")) \
                    .startswith(("per", "incr", "boil"))
                if (f - first) % cad == 0 or f == last - 1 or aligned is None:
                    base_img = paint_src[f:f + 1]
                    if aligned is None or fb <= 0:
                        init = base_img
                    else:
                        fb_map = fb if subj is None else fb * (1 - subj[f - first:f - first + 1]) + \
                            float(mask_feedback) * subj[f - first:f - first + 1]
                        w_fb = fb_map * (valid if valid is not None else 1.0)
                        init = base_img * (1.0 - w_fb) + aligned * w_fb
                    noise = float(preset["noise"])
                    if noise > 0:
                        init = (init + noise * torch.randn(init.shape, generator=gen)).clamp(0, 1)
                    img = diffuse(init, f, per_frame)[:1, ..., :3].float().cpu()
                    img = resize_bhwc(img, w, h)
                    if hold > 0:
                        img = match_color(img, cur, strength=hold)
                    img = img.clamp(0, 1)
                    keys += 1
                    resolve(img, g)
                    pending_key[0] = img
                    prev_conf = None
                    if cache is not None:
                        cache.save(f, img)
                else:
                    # in-between: carry the last key forward now, blend with the next key later
                    pending.append((f, aligned, conf if conf is not None else torch.ones_like(aligned[..., :1]), g))
                    prev_out, prev_g, prev_conf = aligned, g, conf
                    pbar.update_absolute(f - first + 1, last - first)
                    continue
            out.append(img)
            prev_out, prev_g = img, g
            pbar.update_absolute(f - first + 1, last - first)
        resolve(prev_out, prev_g)  # safety: never drop frames
        dt = time.perf_counter() - t0
        made = max(1, last - first - cached)
        report = (f"restyle '{style}': frames {first}-{last - 1} of {n}, {w}x{h}, {keys} painted"
                  f"{f', {cached} from cache' if cached else ''}, feedback {preset['feedback']:.2f}, "
                  f"hold {preset['hold']:.2f}, {'per-frame' if preset['per_frame_seed'] else 'fixed'} seed, "
                  f"engine {engine.describe() if engine is not None else 'ksampler'}; "
                  f"{dt:.0f}s ({dt / made:.2f}s/frame)"
                  + (f"\n  cache {cache.dir}" if cache is not None else "")
                  + (f"\n  ranges: {len(rng)}" if rng else "")
                  + (f"\n  tween {tween}" if int(cadence) > 1 else "")
                  + f"\n  flow {flow_method}{' + occlusion' if occlusion else ''}, noise {noise_mode}"
                  + (f" (boil {float(boil):.2f})" if noise_mode == "warped" else "")
                  + ("" if has_flow else "\n  ! OpenCV missing: feedback is not flow-aligned"))
        slow = launch_warning()
        if slow:
            report += f"\n  ! {slow}"
        return (torch.cat(out, dim=0), report)


def parse_ranges(text: str) -> list[tuple[int, int, dict]]:
    """'0-35: cadence 1 feedback 0.1 seed fixed' -> [(0, 36, {...})] (end inclusive)."""
    out = []
    for line in str(text or "").replace(";", "\n").splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        span, rest = line.split(":", 1)
        span = span.strip().replace(" ", "")
        try:
            a, b = (span.split("-", 1) + [span])[:2] if "-" in span else (span, span)
            a, b = int(a), int(b) + 1
        except ValueError:
            continue
        toks = rest.replace("=", " ").replace(",", " ").split()
        kv, i = {}, 0
        while i < len(toks) - 1:
            k, v = toks[i].lower(), toks[i + 1]
            if k == "seed" and v.lower() == "per" and i + 2 < len(toks):
                v = "per frame"
                i += 1
            try:
                kv[k] = v if k == "seed" else float(v)
            except ValueError:
                pass
            i += 2
        out.append((a, b, kv))
    return out


# ---------------------------------------------------------------------------
# Upscale
# ---------------------------------------------------------------------------

UPSCALE_TARGETS = {
    "2K (2048 long edge)": ("edge", 2048),
    "1080p (1920 long edge)": ("edge", 1920),
    "1440p (2560 long edge)": ("edge", 2560),
    "4K (3840 long edge)": ("edge", 3840),
    "x1.5": ("mul", 1.5),
    "x2": ("mul", 2.0),
    "x4": ("mul", 4.0),
}


def target_size(h: int, w: int, target: str) -> tuple[int, int]:
    kind, v = UPSCALE_TARGETS[target]
    s = v / max(h, w) if kind == "edge" else v
    return max(2, round(w * s / 2) * 2), max(2, round(h * s / 2) * 2)


def _resize(x: torch.Tensor, w: int, h: int, method: str) -> torch.Tensor:
    if x.shape[2] == w and x.shape[1] == h:
        return x
    chw = x.movedim(-1, 1)
    try:
        import comfy.utils
        out = comfy.utils.common_upscale(chw, w, h, method, "disabled")
    except Exception:
        out = torch.nn.functional.interpolate(chw, size=(h, w), mode="bicubic", align_corners=False)
    return out.movedim(1, -1).clamp(0, 1)


def _unsharp(x: torch.Tensor, amount: float) -> torch.Tensor:
    if amount <= 0:
        return x
    chw = x.movedim(-1, 1)
    k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=chw.dtype, device=chw.device)
    k = (k[:, None] * k[None, :]) / 256.0
    k = k.expand(chw.shape[1], 1, 5, 5)
    blur = torch.nn.functional.conv2d(torch.nn.functional.pad(chw, (2, 2, 2, 2), mode="replicate"),
                                      k, groups=chw.shape[1])
    return (chw + amount * (chw - blur)).clamp(0, 1).movedim(1, -1)


MODEL_USE = ("auto (when enlarging 2x or more)", "always", "never")


class DifforumUpscale:
    """Finish at 2K (or 1080p / 1440p / 4K / xN) for delivery.

    With an upscale model (Load Upscale Model: 4x-UltraSharp, RealESRGAN,
    4x_foolhardy_Remacri...) each frame is upscaled by the model in chunks,
    then resized to the exact target; without one it is a clean Lanczos
    resize. Aspect is kept and sizes stay even for video codecs. Bypass the
    node (or its group) to deliver at render size.
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "target": (list(UPSCALE_TARGETS), {"default": "2K (2048 long edge)"}),
                "method": (["lanczos", "bicubic", "bilinear", "area"], {"default": "lanczos"}),
                "sharpen": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 1.5, "step": 0.05}),
                "chunk": ("INT", {"default": 16, "min": 1, "max": 256,
                          "tooltip": "Frames per model pass; lower it if VRAM runs out."}),
            },
            "optional": {
                "upscale_model": ("UPSCALE_MODEL",),
                "model_use": (list(MODEL_USE), {"default": MODEL_USE[0]}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "info")
    FUNCTION = "run"
    CATEGORY = CAT_POST

    def run(self, frames, target, method, sharpen, chunk, upscale_model=None, model_use=MODEL_USE[0]):
        n, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        tw, th = target_size(h, w, target)
        scale = max(tw / w, th / h)
        skipped = ""
        if upscale_model is not None and (model_use.startswith("never")
                                          or (model_use.startswith("auto") and scale < 2.0)):
            # a 4x model on frames that only need x1.6 renders 6x the pixels it keeps
            upscale_model, skipped = None, f", model skipped at x{scale:.2f}"
        step = max(1, int(chunk))
        pbar = progress_bar(math.ceil(n / step))
        out = []
        for k, i in enumerate(range(0, n, step)):
            check_interrupt()
            x = frames[i:i + step, ..., :3]
            if upscale_model is not None:
                x = call_comfy_node("ImageUpscaleWithModel", upscale_model=upscale_model, image=x)[0]
            out.append(_unsharp(_resize(x.float().cpu(), tw, th, method), float(sharpen)))
            pbar.update_absolute(k + 1)
        info = (f"{n} frames {w}x{h} -> {tw}x{th} "
                f"({'model + ' if upscale_model is not None else ''}{method}{skipped})")
        return (torch.cat(out, dim=0), info)


# ---------------------------------------------------------------------------
# Workflow Switches (UI only)
# ---------------------------------------------------------------------------

class DifforumSwitches:
    """Control panel for the workflow: one switch per group.

    Turning a group off mutes it when it holds an output (Previz, Render) and
    bypasses it when it sits in the middle of the chain (Live Preview, Fill
    Reveal, Restyle, Look Mix, Upscale), so the rest of the graph still runs.
    ⌖ jumps the canvas to the group. The node runs nothing itself.
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}

    RETURN_TYPES = ()
    FUNCTION = "run"
    CATEGORY = CAT_SETUP

    def run(self):
        return ()


NODE_CLASS_MAPPINGS = {
    "Difforum_Restyle": DifforumRestyle,
    "Difforum_Upscale": DifforumUpscale,
    "Difforum_Switches": DifforumSwitches,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Difforum_Restyle": "Difforum · Restyle (Deforum / AnimateDiff look)",
    "Difforum_Upscale": "Difforum · Upscale (2K / 4K)",
    "Difforum_Switches": "Difforum · Workflow Switches",
}
