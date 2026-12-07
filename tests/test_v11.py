"""v1.1: engines, ranges, chunks, resume cache, manifest."""

import torch
from conftest import StubModel, StubVAE


def _c():
    return [[torch.zeros(1, 4, 8), {}]]


class _FakeEngine:
    name = "fake"
    size_multiple = 32
    fixed_cfg = 1.0

    def __init__(self):
        self.calls = []

    def describe(self):
        return "fake"

    def build(self, ctx):
        def diffuse(img, f, d, pos, neg, seed, steps, cfg, sampler, sched):
            self.calls.append(dict(f=f, d=d, seed=seed, cfg=cfg, steps=steps))
            return (1.0 - img).clamp(0, 1)
        return diffuse


def test_truncate_grid():
    from difforum.nodes.engines import PH3_GRID, parse_sigmas, truncate_grid
    g = parse_sigmas(PH3_GRID)
    assert truncate_grid(g, 1.0)[0] == 1.0 and len(truncate_grid(g, 1.0)) == 9
    assert truncate_grid(g, 0.9)[0] == 0.881923          # nearest
    assert truncate_grid(g, 0.9, "floor")[0] == 0.881923
    assert truncate_grid(g, 0.85, "floor")[0] == 0.810083
    assert truncate_grid(g, 0.45) == [0.528718, 0.0]
    assert truncate_grid(g, 0.0)[-1] == 0.0


def test_parse_ranges():
    from difforum.nodes.finish import parse_ranges
    r = parse_ranges("0-35: cadence 1 feedback 0.1 seed fixed\n36-99: cadence 2, seed per frame, denoise 0.8")
    assert r[0] == (0, 36, {"cadence": 1.0, "feedback": 0.1, "seed": "fixed"})
    assert r[1][0:2] == (36, 100) and r[1][2]["seed"] == "per frame" and r[1][2]["denoise"] == 0.8


def test_restyle_engine_size_cfg_and_ranges():
    from difforum.nodes.finish import DifforumRestyle
    eng = _FakeEngine()
    video = torch.rand(8, 40, 72, 3)
    frames, report = DifforumRestyle().run(
        video, StubModel(), _c(), _c(), StubVAE(), "custom", 0.5, 8, 5.0, "euler", "normal", 1, 64, 7,
        engine=eng, ranges="4-7: cadence 2 seed per frame denoise 0.9")
    assert frames.shape[1] % 32 == 0 and frames.shape[2] % 32 == 0
    assert all(c["cfg"] == 1.0 for c in eng.calls)            # engine fixes cfg
    early = [c for c in eng.calls if c["f"] < 4]
    late = [c for c in eng.calls if c["f"] >= 4]
    assert len(early) == 4 and all(c["seed"] == 7 for c in early)
    assert len(late) < 4 and all(c["seed"] == 7 + c["f"] for c in late)
    assert all(abs(c["d"] - 0.9) < 1e-6 for c in late)
    assert "engine fake" in report


def test_restyle_chunks_and_resume(tmp_path):
    from difforum.nodes.finish import DifforumRestyle
    video = torch.rand(6, 40, 72, 3)
    args = (video, StubModel(), _c(), _c(), StubVAE(), "clean restyle", 0.5, 8, 5.0, "euler", "normal", 1, 64, 0)
    cache = str(tmp_path / "piece")
    e1 = _FakeEngine()
    part, _ = DifforumRestyle().run(*args, engine=e1, end_frame=3, cache_name=cache)
    assert part.shape[0] == 3 and len(e1.calls) == 3
    e2 = _FakeEngine()
    full, rep = DifforumRestyle().run(*args, engine=e2, cache_name=cache)
    assert full.shape[0] == 6 and len(e2.calls) == 3 and "3 from cache" in rep
    assert torch.allclose(full[:3], part, atol=1 / 255 + 1e-6)
    e3 = _FakeEngine()
    tail, _ = DifforumRestyle().run(*args, engine=e3, start_frame=3, prev_frame=part[-1:])
    assert tail.shape[0] == 3 and [c["f"] for c in e3.calls][0] == 3


def test_init_video_is_painted_from():
    from difforum.nodes.finish import DifforumRestyle
    eng = _FakeEngine()
    video = torch.rand(3, 32, 32, 3)
    beauty = torch.zeros(3, 32, 32, 3)
    frames, _ = DifforumRestyle().run(video, StubModel(), _c(), _c(), StubVAE(), "custom", 0.5, 8, 5.0,
                                      "euler", "normal", 1, 32, 0, engine=eng, init_video=beauty,
                                      feedback=0.0, color_hold=0.0)
    assert torch.allclose(frames, torch.ones_like(frames))   # 1 - beauty(0)


def test_manifest():
    from difforum.nodes.manifest import build_manifest
    prompt = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "dmd2.safetensors",
                                                              "strength_model": 1.0, "model": ["1", 0]}},
        "3": {"class_type": "ModelPatchLoader", "inputs": {"name": "Z-Image-Fun.safetensors"}},
        "4": {"class_type": "Difforum_Restyle", "inputs": {"denoise": 0.7, "model": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a tiny boxer with red gloves"}},
    }
    m = build_manifest(prompt, "BOXER")
    assert m["checkpoint"] == ["sd_xl_base_1.0.safetensors"]
    assert m["loras"] == [{"file": "dmd2.safetensors", "strength": 1.0}]
    assert m["model_patch"] == ["Z-Image-Fun.safetensors"]
    assert m["render"]["Difforum_Restyle#4"] == {"denoise": 0.7}
    assert m["prompts"] == ["a tiny boxer with red gloves"]


def test_new_nodes_registered():
    import difforum
    for k in ("Difforum_EngineFunControl", "Difforum_EnginePH3", "Difforum_Manifest"):
        assert k in difforum.NODE_CLASS_MAPPINGS


def test_flow_validity_marks_border_and_keeps_interior():
    import numpy as np
    from difforum.core.flow import flow_validity
    h, w = 40, 60
    f_cp = np.zeros((h, w, 2), np.float32)
    f_cp[..., 0] = -5.0          # current pixel came from 5 px to the left
    f_pc = -f_cp                 # consistent backward flow
    m = flow_validity(f_cp, f_pc, feather=0)
    assert m[:, :5].max() == 0.0          # sources outside the frame
    assert m[5:-5, 10:-5].min() == 1.0    # interior trusted
    bad = f_pc.copy()
    bad[10:20, 20:30] = 9.0               # inconsistent round trip = occlusion
    m2 = flow_validity(f_cp, bad, feather=0)
    assert m2[12:18, 27:33].max() == 0.0


def test_warped_noise_follows_motion_and_boils():
    import numpy as np
    from difforum.core.noise import WarpedNoise
    shape = (1, 4, 16, 16)
    flow = np.zeros((128, 128, 2), np.float32)
    flow[..., 0] = -8.0                   # 1 latent px shift
    still = WarpedNoise(1, boil=0.0)
    a = still.next(shape)
    b = still.next(shape, flow)
    assert torch.allclose(b[..., 2:], a[..., 1:-1], atol=1e-4)   # texture moved with the picture
    boil = WarpedNoise(1, boil=1.0)
    c = boil.next(shape)
    d = boil.next(shape, flow)
    assert float((d[..., 2:] - c[..., 1:-1]).abs().mean()) > 0.5  # fresh noise
    assert 0.8 < float(d.std()) < 1.2


def test_restyle_v12_inputs_run():
    from conftest import StubModel, StubVAE  # noqa: F401
    from difforum.nodes.finish import DifforumRestyle
    opt = DifforumRestyle.INPUT_TYPES()["optional"]
    for k in ("flow_method", "occlusion", "noise_mode", "boil"):
        assert k in opt

def test_truncate_grid_range_mode():
    from difforum.nodes.engines import PH3_GRID, parse_sigmas, truncate_grid
    g = parse_sigmas(PH3_GRID)
    assert len(truncate_grid(g, 0.45, "range")) - 1 == 2     # 0.6+0.171 -> 0.81
    assert len(truncate_grid(g, 0.9, "range")) - 1 == 5      # 0.942 -> 0.95
    assert len(truncate_grid(g, 1.0, "range")) - 1 >= 6


def test_restyle_run_does_not_shadow_inputs():
    """Regression: a local named `boil` once overwrote the `boil` input (float() on a function)."""
    import ast
    import pathlib
    src = pathlib.Path(__file__).resolve().parents[1] / "nodes" / "finish.py"
    tree = ast.parse(src.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DifforumRestyle")
    run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run")
    params = {a.arg for a in run.args.args + run.args.kwonlyargs} - {"self"}
    assigned = {t.id for n in ast.walk(run) if isinstance(n, ast.Assign)
                for t in n.targets if isinstance(t, ast.Name)}
    assert "boil" not in assigned and "noise_mode" not in assigned and "flow_method" not in assigned, params & assigned


def test_blend_conditioning_keeps_longer_prompt():
    import torch
    from difforum.core.prompt import blend_conditioning
    short = [[torch.ones(1, 4, 8), {"pooled_output": torch.ones(1, 8)}]]
    long_ = [[torch.full((1, 10, 8), 2.0), {"pooled_output": torch.zeros(1, 8), "attention_mask": torch.ones(1, 10)}]]
    out = blend_conditioning(short, long_, 0.5)
    assert out[0][0].shape[1] == 10            # the longer prompt is not cut
    assert torch.allclose(out[0][0][0, 6], torch.full((8,), 1.0))  # its tail fades in/out, not lost
    out2 = blend_conditioning(long_, short, 0.5)
    assert out2[0][0].shape[1] == 10 and out2[0][1]["attention_mask"].shape[-1] == 10


def test_blend_tween_never_falls_back_to_source():
    import torch
    from difforum.core.flow import blend_tween
    a = torch.zeros(1, 4, 4, 3)
    b = torch.ones(1, 4, 4, 3)
    none = torch.zeros(1, 4, 4, 1)
    full = torch.ones(1, 4, 4, 1)
    # nothing trusted: plain crossfade of the two painted keys
    assert torch.allclose(blend_tween(a, none, b, none, 0.25), torch.full_like(a, 0.25))
    # only the previous key trusted: take it
    assert torch.allclose(blend_tween(a, full, b, none, 0.5), a)
    # both trusted: time weighted
    assert torch.allclose(blend_tween(a, full, b, full, 0.75), torch.full_like(a, 0.75))


def test_warp_carry_keeps_shapes():
    import numpy as np
    import torch
    from difforum.core.flow import warp_carry
    g = (np.random.RandomState(0).rand(32, 48) * 255).astype(np.uint8)
    img = torch.rand(1, 32, 48, 3)
    out, conf = warp_carry(img, torch.ones(1, 32, 48, 1), g, g, 1.0, "farneback", True)
    assert out.shape == img.shape and conf.shape == (1, 32, 48, 1)
    assert float(conf.mean()) > 0.9   # identical frames: almost everything trusted


class _ConstEngine(_FakeEngine):
    """Paints every key as a smooth ramp that rises with the frame number."""

    def build(self, ctx):
        def diffuse(img, f, d, pos, neg, seed, steps, cfg, sampler, sched):
            self.calls.append(dict(f=f))
            ramp = torch.linspace(0, 0.4, img.shape[2]).view(1, 1, -1, 1)   # smooth painted look
            return (ramp + 0.08 * f).expand_as(img).clone()
        return diffuse


def test_cadence_tweens_come_from_painted_keys_only():
    """Cadence 3 on a noisy clip: in-betweens sit between the two painted keys, no source pixels."""
    from difforum.nodes.finish import DifforumRestyle
    eng = _ConstEngine()
    g = torch.Generator().manual_seed(1)
    bg = torch.rand(1, 64, 96, 3, generator=g)  # textured background: any leak shows as noise
    video = bg.repeat(7, 1, 1, 1).clone()
    for f in range(7):                          # a flat block sliding right uncovers the texture
        x = 8 + 8 * f
        video[f, 16:48, x:x + 24] = 0.5
    frames, _ = DifforumRestyle().run(video, StubModel(), _c(), _c(), StubVAE(), "custom", 0.5, 8, 5.0,
                                      "euler", "normal", 3, 64, 0, engine=eng, feedback=0.0,
                                      color_hold=0.0)
    keys = [c["f"] for c in eng.calls]
    assert keys == [0, 3, 6] and frames.shape[0] == 7
    for f in (1, 2, 4, 5):
        k0, k1 = (0, 3) if f < 3 else (3, 6)
        fr = frames[f]
        hf = float((fr[:, 1:] - fr[:, :-1]).abs().mean() + (fr[1:] - fr[:-1]).abs().mean())
        assert hf < 0.02, hf                                 # smooth: no source noise leaked in
        lo, hi = float(frames[k0].mean()), float(frames[k1].mean())
        assert lo - 0.03 <= float(fr.mean()) <= hi + 0.03    # between its two keys


def test_tween_hold_is_stop_motion():
    from difforum.nodes.finish import DifforumRestyle
    video = torch.rand(7, 64, 64, 3)
    for tween in ("hold", "crossfade", "flow"):
        eng = _ConstEngine()
        frames, rep = DifforumRestyle().run(video, StubModel(), _c(), _c(), StubVAE(), "custom", 0.5, 8, 5.0,
                                            "euler", "normal", 3, 64, 0, engine=eng, feedback=0.0,
                                            color_hold=0.0, tween=tween)
        assert frames.shape[0] == 7 and f"tween {tween}" in rep
        if tween == "hold":
            assert torch.equal(frames[1], frames[0]) and torch.equal(frames[2], frames[0])
            assert torch.equal(frames[4], frames[3])
        if tween == "crossfade":
            assert torch.allclose(frames[1], frames[0] * 2 / 3 + frames[3] / 3, atol=1e-5)


def test_control_maps_steady_depth_soft_line_and_mask():
    from difforum.nodes.controlmaps import DifforumControlMaps
    n, h, w = 6, 48, 64
    frames = torch.rand(1, h, w, 3).repeat(n, 1, 1, 1)
    # per-frame estimator output whose range drifts (the "breathing" the node removes)
    base = torch.linspace(0, 1, w).view(1, 1, w, 1).expand(n, h, w, 3).clone()
    depth = torch.stack([base[i] * (0.5 + 0.1 * i) for i in range(n)])
    mask = torch.zeros(n, h, w)
    mask[:, 10:38, 20:44] = 1
    d, ln, comb, m, info = DifforumControlMaps().run(frames, "clip", 0.0, "xdog", 0.8, 1.0, 0.6, 0.25,
                                                      depth=depth, mask=mask, outside_line=0.0,
                                                      outside_depth_blur=0.0, mask_feather=0.0)
    assert d.shape == (n, h, w, 3) and ln.shape == (n, h, w, 3) and comb.shape == (n, h, w, 3)
    assert float(d.max()) <= 1 and float(ln.max()) <= 0.6 + 1e-6
    assert float(ln[:, :5].abs().sum()) == 0.0        # no line outside the mask
    assert "depth clip" in info and m.shape == (n, h, w)
    # frame mode stretches every frame; clip mode keeps their relative brightness
    df, *_ = DifforumControlMaps().run(frames, "frame", 0.0, "none", 0.8, 0.0, 0.6, 0.0, depth=depth)
    assert abs(float(df[0].mean()) - float(df[-1].mean())) < 0.02
    assert float(d[-1].mean()) > float(d[0].mean()) + 0.1


def test_control_maps_temporal_smoothing_reduces_flicker():
    from difforum.nodes.controlmaps import DifforumControlMaps
    g = torch.Generator().manual_seed(0)
    frames = torch.rand(1, 48, 64, 3, generator=g).repeat(8, 1, 1, 1)
    noisy = torch.rand(8, 48, 64, 3, generator=g)
    d0, *_ = DifforumControlMaps().run(frames, "off", 0.0, "none", 0.8, 0.0, 0.6, 0.0, depth=noisy)
    d1, *_ = DifforumControlMaps().run(frames, "off", 0.8, "none", 0.8, 0.0, 0.6, 0.0, depth=noisy)
    jitter = lambda x: float((x[1:] - x[:-1]).abs().mean())  # noqa: E731
    assert jitter(d1) < 0.5 * jitter(d0)


def test_restyle_mask_feedback_runs():
    from difforum.nodes.finish import DifforumRestyle
    video = torch.rand(4, 32, 32, 3)
    mask = torch.zeros(4, 32, 32)
    mask[:, 8:24, 8:24] = 1
    frames, _ = DifforumRestyle().run(video, StubModel(), _c(), _c(), StubVAE(), "custom", 0.5, 8, 5.0,
                                      "euler", "normal", 1, 32, 0, engine=_FakeEngine(), mask=mask,
                                      mask_feedback=0.9)
    assert frames.shape == (4, 32, 32, 3)
