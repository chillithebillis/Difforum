"""Render nodes: the Feedback Sampler (Deforum look, any SD/SDXL/Flux model)
and the Live Sampler (realtime loop with live preview and VJ outputs)."""

from __future__ import annotations

import contextlib
import math
import os
import time

import torch

from ..core.color import COLOR_MODES
from ..core.engine import (
    ANCHOR_MODES, BORDER_MODES, DEPTH_TRACKING, EngineConfig, FeedbackEngine,
    iter_feedback, resize_bhwc,
)
from ..core.schedule import Schedule
from ..core.symmetry import SYMMETRY_MODES
from ._common import (
    CAMERA, CAT_RENDER, PARAMS, PROMPT, SCHEDULE, check_interrupt, progress_bar,
)
from .direction import DIRECTION

OPTIONS = "DIFFORUM_OPTIONS"


def _samplers():
    try:
        import comfy.samplers
        return comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SCHEDULERS
    except Exception:  # outside ComfyUI
        return ["euler", "lcm"], ["normal", "sgm_uniform"]


def _resolve(direction, params, camera, strength, cfg_curve, prompts):
    """Explicit sockets win over the direction wire."""
    if direction is not None:
        params = params or direction.params
        camera = camera or direction.camera
        strength = strength or direction.strength
        cfg_curve = cfg_curve or direction.cfg
        prompts = prompts if prompts is not None else direction.prompts
    if params is None or camera is None:
        raise ValueError("Connect a Director `direction` wire, or both `params` and `camera`.")
    return params, camera, strength, cfg_curve, prompts


def key_hook(key_images, key_indices, w, h, pull, approach):
    """pre_warp hook for image keyframes, or None."""
    if key_images is None or not str(key_indices or "").strip():
        return None
    from ..core.engine import key_pull
    idx = [int(t) for t in str(key_indices).replace(";", ",").split(",") if t.strip().lstrip("-").isdigit()]
    imgs = resize_bhwc(key_images[..., :3], w, h)
    keys = [(i, imgs[min(k, imgs.shape[0] - 1):min(k, imgs.shape[0] - 1) + 1]) for k, i in enumerate(idx)]
    return key_pull(keys, pull, approach)


def make_diffuser(model, vae, positive, negative, steps, cfg, sampler_name, scheduler,
                  strength_at, cfg_at, prompts, seed, seed_mode,
                  control_net=None, control_image=None, control_strength=0.6, step_scaling="fixed",
                  noise_at=None):
    """The img2img step the engine calls on key frames.

    step_scaling "by energy": a frame at denoise d runs ceil(steps * d) steps
    (Deforum / A1111 img2img); "fixed" runs `steps` on the truncated schedule.
    """
    from nodes import common_ksampler

    cn_apply = None
    if control_net is not None and control_strength > 0.0:
        from nodes import ControlNetApplyAdvanced
        cn_apply = ControlNetApplyAdvanced().apply_controlnet

    def diffuse(img: torch.Tensor, f: int) -> torch.Tensor:
        check_interrupt()
        with resident_models():
            return _diffuse(img, f)

    def _diffuse(img: torch.Tensor, f: int) -> torch.Tensor:
        denoise = max(0.0, min(1.0, float(strength_at(f))))
        pos = prompts[f] if prompts is not None and len(prompts) else positive
        neg = negative
        if cn_apply is not None:
            if control_image is not None:
                hint = control_image[f % control_image.shape[0]].unsqueeze(0)
            else:
                hint = img[..., :3]
            pos, neg = cn_apply(pos, neg, control_net, hint, float(control_strength),
                                0.0, 1.0, vae=vae)
        latent = {"samples": vae.encode(img[..., :3])}
        seed_f = int(seed) if seed_mode == "fixed" else int(seed) + f  # increment / per frame
        n_steps = int(steps)
        if step_scaling.startswith("by energy") and 0.0 < denoise < 1.0:
            n_steps = max(1, math.ceil(n_steps * denoise))
        custom = noise_at(f, latent["samples"].shape) if noise_at is not None else None
        if custom is not None:
            out = _sample_with_noise(model, custom, seed_f, n_steps, float(cfg_at(f)), sampler_name,
                                     scheduler, pos, neg, latent, denoise)
        else:
            out = common_ksampler(model, seed_f, n_steps, float(cfg_at(f)), sampler_name,
                                  scheduler, pos, neg, latent, denoise=denoise)[0]
        image = vae.decode(out["samples"])
        if image.dim() == 5:                 # video VAEs return [B,T,H,W,C]
            image = image.reshape(-1, *image.shape[-3:])
        return image[:1]

    return diffuse


def _sample_with_noise(model, noise, seed, steps, cfg, sampler_name, scheduler, pos, neg, latent, denoise):
    """common_ksampler with our own noise tensor (warped noise)."""
    import comfy.sample
    lat = latent["samples"]
    if hasattr(comfy.sample, "fix_empty_latent_channels"):
        lat = comfy.sample.fix_empty_latent_channels(model, lat)
    noise = noise.to(lat.dtype)
    if tuple(noise.shape) != tuple(lat.shape):
        noise = torch.nn.functional.interpolate(noise, size=lat.shape[-2:], mode="nearest")
        if noise.shape[1] != lat.shape[1]:
            noise = torch.randn(lat.shape, generator=torch.Generator().manual_seed(int(seed)))
    samples = comfy.sample.sample(model, noise, steps, cfg, sampler_name, scheduler, pos, neg, lat,
                                  denoise=denoise, seed=int(seed))
    out = latent.copy()
    out["samples"] = samples
    return out


_WARNED = []


@contextlib.contextmanager
def resident_models():
    """Keep the image model and its VAE loaded together while a frame is made.

    A feedback frame is VAE encode -> sample -> VAE decode. Under
    `--disable-smart-memory` ComfyUI unloads every other model before each of
    those loads, so the image model is re-staged twice per frame and a clip
    takes many times longer. Inside this block the flag is suspended (ComfyUI
    then frees memory only when it is actually needed) and restored on exit.
    Set DIFFORUM_RESPECT_MEMORY_FLAGS=1 to leave the launch flags untouched.
    """
    try:
        import comfy.model_management as mm
    except Exception:
        yield False
        return
    was = bool(getattr(mm, "DISABLE_SMART_MEMORY", False))
    active = was and not os.environ.get("DIFFORUM_RESPECT_MEMORY_FLAGS")
    if active:
        mm.DISABLE_SMART_MEMORY = False
    try:
        yield active
    finally:
        if active:
            mm.DISABLE_SMART_MEMORY = was


def few_step_size_warning(width: int, height: int, steps: int) -> str:
    """Few-step turbo models (SDXL Turbo, LCM) are trained around 512 px. In a feedback loop a
    frame above ~832 px degenerates into repeating patterns within a second, and the error
    compounds for the rest of the shot. Warn before the render, not after it."""
    if int(steps) <= 8 and max(int(width), int(height)) > 832:
        return (f"{int(width)}x{int(height)} with {int(steps)} steps: if this is SDXL Turbo or LCM, "
                "keep the long edge at 768 or below (or use SDXL + DMD2 / Z-Image for larger frames) "
                "and render a 2-3 s test first")
    return ""


def launch_warning() -> str:
    """Launch flags that make per-frame sampling slow (model re-staged every frame)."""
    try:
        import comfy.model_management as mm
        from comfy.cli_args import args
    except Exception:
        return ""
    bad, kept = [], ""
    if getattr(mm, "vram_state", None) in (mm.VRAMState.LOW_VRAM, mm.VRAMState.NO_VRAM):
        bad.append("--lowvram/--novram")
    if getattr(args, "disable_smart_memory", False):
        if os.environ.get("DIFFORUM_RESPECT_MEMORY_FLAGS"):
            bad.append("--disable-smart-memory")
        else:
            kept = ("--disable-smart-memory is suspended while frames are made, so the image model "
                    "and VAE stay loaded together")
    if not bad:
        return kept
    msg = (f"launched with {' '.join(bad)}: the image model may be re-loaded for every frame. "
           "If the image model fits in VRAM, run Feedback / Live renders without these flags.")
    if kept:
        msg += f" ({kept})"
    if not _WARNED:
        _WARNED.append(1)
        print(f"[Difforum] {msg}")
    return msg


def _options(direction, options) -> dict:
    """Engine settings: a Render Options node wins; otherwise the Director's
    look sets the colour and detail; otherwise the defaults."""
    opts = {k: spec.get("default") for k, (_t, spec) in _COMMON_OPTIONAL.items()}
    if options is not None:
        opts.update(options)
    elif direction is not None:
        opts.update(direction.look)
    return opts


_COMMON_OPTIONAL = {
    "color_coherence": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.05,
                        "tooltip": "How hard colours are held to the anchor."}),
    "color_mode": (list(COLOR_MODES), {"default": "lab"}),
    "anchor_mode": (list(ANCHOR_MODES), {"default": "scene",
                    "tooltip": "scene = re-anchor colour at each prompt scene; first = hold "
                               "frame 0; rolling = previous key; none = free."}),
    "sharpen": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 2.0, "step": 0.05}),
    "noise": ("FLOAT", {"default": 0.02, "min": 0.0, "max": 0.5, "step": 0.005}),
    "hole_noise": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                   "tooltip": "Extra noise where the camera reveals new area, so it is repainted."}),
    "symmetry": (list(SYMMETRY_MODES), {"default": "none"}),
    "symmetry_segments": ("INT", {"default": 6, "min": 2, "max": 64}),
    "border": (list(BORDER_MODES), {"default": "reflection"}),
    "depth_tracking": (list(DEPTH_TRACKING), {"default": "follow",
                       "tooltip": "follow = depth is re-projected with the image every frame."}),
    "translation_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.05,
                          "tooltip": "3D motion strength vs. the depth map's range."}),
    "near": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1000.0}),
    "far": ("FLOAT", {"default": 100.0, "min": 0.02, "max": 10000.0}),
    "invert_depth": ("BOOLEAN", {"default": False, "tooltip": "Enable if near things are dark in your depth map."}),
    "step_scaling": (["by energy (fast)", "fixed"], {"default": "by energy (fast)",
                     "tooltip": "by energy: a frame at denoise 0.5 runs half the steps, like Deforum "
                                "(about 2x faster at the same look). fixed: every frame runs all steps."}),
    "seed_mode": (["fixed", "increment", "per frame"], {"default": "fixed",
                  "tooltip": "fixed = same noise every frame (calmer texture)."}),
    "start_frame": ("INT", {"default": 0, "min": 0, "max": 1000000,
                    "tooltip": "Feedback Sampler: render a chunk; init_image is the frame at start_frame."}),
    "end_frame": ("INT", {"default": 0, "min": 0, "max": 1000000, "tooltip": "0 = to the end."}),
}


class DifforumRenderOptions:
    """Everything the samplers can fine-tune, kept off the sampler itself.

    Without this node the look (colour lock, sharpen, grain) comes from the
    Director's look and the rest uses sensible defaults. Connect it to take
    manual control: colour anchoring, detail guard, in-loop symmetry, 3D depth
    calibration, noise seeding and chunked rendering.
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(_COMMON_OPTIONAL)}

    RETURN_TYPES = (OPTIONS,)
    RETURN_NAMES = ("options",)
    FUNCTION = "run"
    CATEGORY = CAT_RENDER

    def run(self, **kw):
        return (dict(kw),)


class DifforumFeedbackSampler:
    """The Deforum look on any image model: every frame is the last one,
    moved by the camera and re-imagined by the sampler.

    Plug a Director `direction` wire and a first frame; that is the whole
    setup. Works with SD1.5, SDXL, Flux, SD3.5 and turbo/LCM/DMD2 distills
    (plain MODEL / VAE / CONDITIONING). Connect a depth map (e.g. Depth
    Anything V2 on the first frame) and set the Director to 3d for real
    parallax - the depth then follows the image frame by frame.

    Outputs the frames, the tracked depth per frame (for comp / relight /
    video-model guides) and a run report.
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _samplers()
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING", {"tooltip": "Used when no prompt travel is connected."}),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "init_image": ("IMAGE", {"tooltip": "The first frame."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers, {"default": "euler"}),
                "scheduler": (schedulers, {"default": "normal"}),
                "cadence": ("INT", {"default": 1, "min": 1, "max": 12,
                            "tooltip": "Diffuse every Nth frame; the rest are crossfaded warps. ~N x faster."}),
            },
            "optional": {
                "direction": (DIRECTION,),
                "options": (OPTIONS, {"tooltip": "Difforum · Render Options, for manual control."}),
                "params": (PARAMS,),
                "camera": (CAMERA,),
                "strength": (SCHEDULE, {"tooltip": "Overrides the Director's energy curve."}),
                "cfg_curve": (SCHEDULE,),
                "prompts": (PROMPT,),
                "depth": ("IMAGE", {"tooltip": "Depth of the first frame (white = near), or a per-frame batch."}),
                "control_net": ("CONTROL_NET",),
                "control_image": ("IMAGE",),
                "control_strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 3.0, "step": 0.05}),
                "energy": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01,
                           "tooltip": "Denoise when neither a Director nor a strength curve is connected."}),
                "key_images": ("IMAGE", {"tooltip": "Keyframe Images: the travel passes through these pictures."}),
                "key_indices": ("STRING", {"forceInput": True}),
                "key_pull": ("FLOAT", {"default": 0.65, "min": 0.0, "max": 1.0, "step": 0.05,
                             "tooltip": "How hard each keyframe image pulls the frame (1 = lands exactly on it)."}),
                "key_approach": ("INT", {"default": 12, "min": 1, "max": 240,
                                 "tooltip": "Frames before a key over which the pull ramps in."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("frames", "depth", "report")
    FUNCTION = "run"
    CATEGORY = CAT_RENDER

    def run(self, model, positive, negative, vae, init_image, steps, cfg, sampler_name,
            scheduler, cadence, direction=None, options=None, params=None, camera=None,
            strength=None, cfg_curve=None, prompts=None, depth=None, control_net=None,
            control_image=None, control_strength=0.6, energy=0.5, key_images=None,
            key_indices="", key_pull=0.65, key_approach=12):
        kw = _options(direction, options)
        start_frame, end_frame = int(kw["start_frame"]), int(kw["end_frame"])
        params, camera, strength, cfg_curve, prompts = _resolve(
            direction, params, camera, strength, cfg_curve, prompts)
        n = int(params["max_frames"])
        w, h = int(params["width"]), int(params["height"])
        seed = int(params.get("seed", 0))
        strength = strength or Schedule(values=[float(energy)] * n, fps=params["fps"])
        cfg_at = cfg_curve.at if cfg_curve is not None else (lambda _f: float(cfg))

        ctrl = resize_bhwc(control_image, w, h) if control_image is not None else None
        diffuse = make_diffuser(model, vae, positive, negative, steps, cfg, sampler_name,
                                scheduler, strength.at, cfg_at, prompts, seed,
                                kw["seed_mode"], control_net, ctrl, control_strength,
                                step_scaling=str(kw["step_scaling"]))
        slow = launch_warning()
        size_warn = few_step_size_warning(w, h, steps)
        if size_warn:
            print(f"[Difforum] ! {size_warn}")

        cfg_e = EngineConfig(
            width=w, height=h, border=kw["border"], symmetry=kw["symmetry"],
            symmetry_segments=int(kw["symmetry_segments"]), hole_noise=float(kw["hole_noise"]),
            cadence=int(cadence), anchor_mode=kw["anchor_mode"], near=float(kw["near"]),
            far=float(kw["far"]), invert_depth=bool(kw["invert_depth"]),
            translation_scale=float(kw["translation_scale"]),
            depth_tracking=kw["depth_tracking"], seed=seed,
            color_coherence=float(kw["color_coherence"]), color_mode=kw["color_mode"],
            sharpen=float(kw["sharpen"]), noise=float(kw["noise"]),
        )
        engine = FeedbackEngine(camera, cfg_e, depth=depth)
        if key_images is None and getattr(direction, "key_images", None) is not None:
            key_images, key_indices = direction.key_images, direction.key_indices
        hook = key_hook(key_images, key_indices, w, h, key_pull, key_approach)
        pbar = progress_bar(n)
        frames = []
        t0 = time.perf_counter()
        for f, img in iter_feedback(engine, init_image, n, diffuse=diffuse, prompt_track=prompts,
                                    start_frame=start_frame, end_frame=end_frame, pre_warp=hook):
            frames.append(img)
            pbar.update_absolute(f + 1, n)

        out = torch.cat(frames, dim=0)
        depth_out = self._depth_batch(engine, start_frame, len(frames), w, h)
        report = engine.report.text()
        dt = time.perf_counter() - t0
        report += (f"\n  {len(frames)} frames in {dt:.0f}s ({dt / max(1, len(frames)):.2f}s/frame, "
                   f"cadence {int(cadence)}, steps {kw['step_scaling'].split(' (')[0]})")
        if slow:
            report += f"\n  ! {slow}"
        if size_warn:
            report += f"\n  ! {size_warn}"
        if direction is not None and direction.direction.warnings:
            report += "\n" + "\n".join(f"  ! {x}" for x in direction.direction.warnings)
        return (out, depth_out, report)

    @staticmethod
    def _depth_batch(engine, start, count, w, h):
        if not engine.depth_log:
            return torch.full((1, h, w, 3), 0.5)
        keys = sorted(engine.depth_log)
        seq = []
        last = engine.depth_log[keys[0]]
        for f in range(start, start + count):
            last = engine.depth_log.get(f, last)
            seq.append(last.reshape(1, h, w))
        d = torch.cat(seq, dim=0).clamp(0, 1)
        return d.unsqueeze(-1).expand(-1, -1, -1, 3).contiguous()


# ---------------------------------------------------------------------------
# Live
# ---------------------------------------------------------------------------

def _to_preview(image, max_size=512):
    from PIL import Image
    arr = (image[0].clamp(0, 1).cpu().numpy() * 255).astype("uint8")
    return ("JPEG", Image.fromarray(arr), max_size)


class _SpoutSink:
    def __init__(self, name):
        self.sender = None
        if not name:
            return
        try:
            import SpoutGL
            self.sender = SpoutGL.SpoutSender()
            self.sender.setSenderName(name)
        except Exception as e:
            print(f"[Difforum] Spout output disabled ({e}); pip install SpoutGL to enable.")

    def send(self, image):
        if self.sender is None:
            return
        try:
            from OpenGL import GL
            arr = (image[0].clamp(0, 1).cpu().numpy() * 255).astype("uint8")
            self.sender.sendImage(arr.tobytes(), arr.shape[1], arr.shape[0], GL.GL_RGB, False, 0)
            self.sender.setFrameSync(self.sender.getName())
        except Exception:
            self.sender = None

    def close(self):
        try:
            if self.sender is not None:
                self.sender.releaseSender()
        except Exception:
            pass


class _LiveSource:
    """Webcam index ("0") or a video path (looped) via OpenCV."""

    def __init__(self, spec):
        self.cap = None
        self.is_file = False
        spec = (spec or "").strip()
        if not spec:
            return
        try:
            import cv2
            src = int(spec) if spec.lstrip("-").isdigit() else spec
            self.is_file = not isinstance(src, int)
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open {spec!r}")
        except Exception as e:
            print(f"[Difforum] live source disabled ({e})")
            self.cap = None

    def read(self, w, h):
        if self.cap is None:
            return None
        import cv2
        ok, frame = self.cap.read()
        if not ok and self.is_file:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
        if not ok:
            return None
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return resize_bhwc(torch.from_numpy(frame).float().div(255.0).unsqueeze(0), w, h)

    def close(self):
        if self.cap is not None:
            self.cap.release()


class DifforumLiveSampler:
    """Realtime Difforum: queue once and watch it play inside the node.

    Pair with a 1-4 step model (SD-Turbo, SDXL-Turbo, LCM, DMD2) at ~512 px.
    `live_source` turns it into a magic mirror (webcam "0" or a video path);
    `stream_dir` / `spout_name` feed OBS, Resolume or TouchDesigner. Only the
    last `keep_frames` frames are returned, so long sessions do not fill RAM.
    """

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = _samplers()
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "init_image": ("IMAGE",),
                "run_frames": ("INT", {"default": 480, "min": 1, "max": 10_000_000}),
                "steps": ("INT", {"default": 2, "min": 1, "max": 50}),
                "cfg": ("FLOAT", {"default": 1.2, "min": 0.0, "max": 15.0, "step": 0.1}),
                "sampler_name": (samplers, {"default": "lcm" if "lcm" in samplers else samplers[0]}),
                "scheduler": (schedulers, {"default": "sgm_uniform" if "sgm_uniform" in schedulers else schedulers[0]}),
                "cadence": ("INT", {"default": 1, "min": 1, "max": 12}),
                "target_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 60.0, "step": 0.5,
                               "tooltip": "0 = as fast as possible."}),
            },
            "optional": {
                "direction": (DIRECTION,),
                "options": (OPTIONS,),
                "params": (PARAMS,),
                "camera": (CAMERA,),
                "strength": (SCHEDULE,),
                "prompts": (PROMPT,),
                "depth": ("IMAGE",),
                "energy": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                "loop_camera": ("BOOLEAN", {"default": True}),
                "live_source": ("STRING", {"default": "", "tooltip": "'' off, '0' webcam, or a video path."}),
                "source_blend": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05}),
                "stream_dir": ("STRING", {"default": "", "tooltip": "Folder to write live PNG frames to."}),
                "spout_name": ("STRING", {"default": ""}),
                "keep_frames": ("INT", {"default": 240, "min": 1, "max": 100000}),
                "live_preview": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("frames", "report")
    FUNCTION = "run"
    CATEGORY = CAT_RENDER

    def run(self, model, positive, negative, vae, init_image, run_frames, steps, cfg,
            sampler_name, scheduler, cadence, target_fps, direction=None, options=None,
            params=None, camera=None, strength=None, prompts=None, depth=None, energy=0.5,
            loop_camera=True, live_source="", source_blend=0.9, stream_dir="",
            spout_name="", keep_frames=240, live_preview=True):
        from collections import deque
        from pathlib import Path

        from ..core.camera import CameraTrack

        kw = _options(direction, options)
        params, camera, strength, _cfgc, prompts = _resolve(
            direction, params, camera, strength, None, prompts)
        w, h = int(params["width"]), int(params["height"])
        n_cam = max(1, len(camera.deltas))
        total = int(run_frames)
        seed = int(params.get("seed", 0))

        # stretch the camera track to the run length (looped or held)
        idx = [(i % n_cam) if loop_camera else min(i, n_cam - 1) for i in range(total)]
        cam = CameraTrack(deltas=[camera.deltas[i] for i in idx], poses=[camera.poses[i] for i in idx],
                          zoom=[camera.zoom[i] for i in idx], fov=[camera.fov[i] for i in idx],
                          mode=camera.mode)
        sched = strength or Schedule(values=[float(energy)], fps=params["fps"])

        def strength_at(f):
            return sched.at(idx[f] if f < total else f)

        def prompt_view():
            if prompts is None:
                return None

            class _P:
                def __len__(self):
                    return total

                def __getitem__(self, f):
                    return prompts[idx[f]]
            return _P()

        diffuse = make_diffuser(model, vae, positive, negative, steps, cfg, sampler_name,
                                scheduler, strength_at, lambda _f: float(cfg), prompt_view(),
                                seed, kw["seed_mode"])
        cfg_e = EngineConfig(
            width=w, height=h, border=kw["border"], symmetry=kw["symmetry"],
            symmetry_segments=int(kw["symmetry_segments"]), hole_noise=float(kw["hole_noise"]),
            cadence=int(cadence), anchor_mode="first" if kw["anchor_mode"] == "scene" else kw["anchor_mode"],
            near=float(kw["near"]), far=float(kw["far"]), invert_depth=bool(kw["invert_depth"]),
            translation_scale=float(kw["translation_scale"]), depth_tracking=kw["depth_tracking"],
            seed=seed, color_coherence=float(kw["color_coherence"]), color_mode=kw["color_mode"],
            sharpen=float(kw["sharpen"]), noise=float(kw["noise"]),
        )
        engine = FeedbackEngine(cam, cfg_e, depth=depth)

        src = _LiveSource(live_source)
        sink = _SpoutSink(spout_name)
        out_dir = Path(stream_dir) if stream_dir else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        def pre_warp(prev, f):
            cam_frame = src.read(w, h)
            if cam_frame is None:
                return prev
            b = float(source_blend)
            return cam_frame.to(prev.dtype) * b + prev * (1.0 - b)

        pbar = progress_bar(total)
        kept = deque(maxlen=int(keep_frames))
        min_dt = 1.0 / target_fps if target_fps and target_fps > 0 else 0.0
        t_last = time.perf_counter()
        t0 = t_last
        try:
            for f, img in iter_feedback(engine, init_image, total, diffuse=diffuse,
                                        pre_warp=pre_warp if src.cap is not None else None):
                check_interrupt()
                kept.append(img)
                if live_preview:
                    pbar.update_absolute(f + 1, total, _to_preview(img))
                else:
                    pbar.update_absolute(f + 1, total)
                if out_dir is not None:
                    from PIL import Image
                    arr = (img[0].clamp(0, 1).cpu().numpy() * 255).astype("uint8")
                    Image.fromarray(arr).save(out_dir / f"live_{f:07d}.png")
                sink.send(img)
                if min_dt:
                    dt = time.perf_counter() - t_last
                    if dt < min_dt:
                        time.sleep(min_dt - dt)
                t_last = time.perf_counter()
        finally:
            src.close()
            sink.close()
        fps_real = total / max(1e-6, time.perf_counter() - t0)
        return (torch.cat(list(kept), dim=0),
                engine.report.text() + f"\n  {fps_real:.2f} fps measured"
                + (f"\n  ! {launch_warning()}" if launch_warning() else ""))


NODE_CLASS_MAPPINGS = {
    "Difforum_FeedbackSampler": DifforumFeedbackSampler,
    "Difforum_LiveSampler": DifforumLiveSampler,
    "Difforum_RenderOptions": DifforumRenderOptions,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "Difforum_FeedbackSampler": "Difforum · Feedback Sampler",
    "Difforum_LiveSampler": "Difforum · Live Sampler",
    "Difforum_RenderOptions": "Difforum · Render Options",
}
