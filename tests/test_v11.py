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


def test_truncate_grid_range_mode():
    from difforum.nodes.engines import PH3_GRID, parse_sigmas, truncate_grid
    g = parse_sigmas(PH3_GRID)
    assert len(truncate_grid(g, 0.45, "range")) - 1 == 2     # 0.6+0.171 -> 0.81
    assert len(truncate_grid(g, 0.9, "range")) - 1 == 5      # 0.942 -> 0.95
    assert len(truncate_grid(g, 1.0, "range")) - 1 >= 6
