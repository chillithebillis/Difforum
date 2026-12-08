"""
Build the example workflows in example_workflows/ from code.

Widget order for Difforum nodes is read from the real INPUT_TYPES, so a
template can never drift out of sync with a node again (the 0.x templates
did: several shipped with camera values in the wrong fields). External nodes
are described in EXTERNAL below.

    python tools/build_workflows.py            # write
    python tools/build_workflows.py --check    # verify committed files are current
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]
OUT = PACK / "example_workflows"   # ComfyUI lists these in its Templates browser

if "difforum" not in sys.modules:
    _alias = types.ModuleType("difforum")
    _alias.__path__ = [str(PACK)]
    sys.modules["difforum"] = _alias

from difforum.core.direction import default_timeline, parse_timeline  # noqa: E402
from difforum.nodes import NODE_CLASS_MAPPINGS as DF  # noqa: E402

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN"}

# type -> (link inputs [(name, type)], widget names, outputs [(name, type)])
EXTERNAL = {
    "CheckpointLoaderSimple": ([], ["ckpt_name"], [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")]),
    "LoraLoader": ([("model", "MODEL"), ("clip", "CLIP")], ["lora_name", "strength_model", "strength_clip"],
                   [("MODEL", "MODEL"), ("CLIP", "CLIP")]),
    "CLIPTextEncode": ([("clip", "CLIP")], ["text"], [("CONDITIONING", "CONDITIONING")]),
    "EmptyLatentImage": ([], ["width", "height", "batch_size"], [("LATENT", "LATENT")]),
    "KSampler": ([("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                  ("latent_image", "LATENT")],
                 ["seed", "control_after_generate", "steps", "cfg", "sampler_name", "scheduler", "denoise"],
                 [("LATENT", "LATENT")]),
    "VAEDecode": ([("samples", "LATENT"), ("vae", "VAE")], [], [("IMAGE", "IMAGE")]),
    "LoadImage": ([], ["image", "upload"], [("IMAGE", "IMAGE"), ("MASK", "MASK")]),
    "LoadAudio": ([], ["audio", "audioUI", "upload"], [("AUDIO", "AUDIO")]),
    "PreviewImage": ([("images", "IMAGE")], [], []),
    "SaveImage": ([("images", "IMAGE")], ["filename_prefix"], []),
    "PreviewAny": ([("source", "*")], [], [("STRING", "STRING")]),
    "CreateVideo": ([("images", "IMAGE"), ("audio", "AUDIO")], ["fps"], [("VIDEO", "VIDEO")]),
    "SaveVideo": ([("video", "VIDEO")], ["filename_prefix", "format", "codec"], []),
    # core Depth Anything 3 (models/geometry_estimation). DynamicCombo sub-values are left to
    # their defaults (mono, v2_style = near white, no sky clip).
    "LoadDA3Model": ([], ["model_name", "weight_dtype"], [("DA3_MODEL", "DA3_MODEL")]),
    "DA3Inference": ([("da3_model", "DA3_MODEL"), ("image", "IMAGE")], ["resolution", "resize_method", "mode"],
                     [("da3_geometry", "DA3_GEOMETRY")]),
    "DA3Render": ([("da3_geometry", "DA3_GEOMETRY")], ["output"], [("IMAGE", "IMAGE")]),
    "ControlNetLoader": ([], ["control_net_name"], [("CONTROL_NET", "CONTROL_NET")]),
    "SetUnionControlNetType": ([("control_net", "CONTROL_NET")], ["type"], [("CONTROL_NET", "CONTROL_NET")]),
    "ControlNetApplyAdvanced": ([("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                                 ("control_net", "CONTROL_NET"), ("image", "IMAGE"), ("vae", "VAE")],
                                ["strength", "start_percent", "end_percent"],
                                [("positive", "CONDITIONING"), ("negative", "CONDITIONING")]),
    "Canny": ([("image", "IMAGE")], ["low_threshold", "high_threshold"], [("IMAGE", "IMAGE")]),
    "ImageScaleToTotalPixels": ([("image", "IMAGE")], ["upscale_method", "megapixels", "resolution_steps"],
                                [("IMAGE", "IMAGE")]),
    "VAEEncode": ([("pixels", "IMAGE"), ("vae", "VAE")], [], [("LATENT", "LATENT")]),
    # AnimateDiff-Evolved (Kosinkadink)
    "ADE_StandardUniformContextOptions": ([("prev_context", "CONTEXT_OPTIONS"), ("view_opts", "VIEW_OPTS")],
                                          ["context_length", "context_stride", "context_overlap", "fuse_method",
                                           "use_on_equal_length", "start_percent", "guarantee_steps"],
                                          [("CONTEXT_OPTS", "CONTEXT_OPTIONS")]),
    "ADE_AnimateDiffLoaderGen1": ([("model", "MODEL"), ("context_options", "CONTEXT_OPTIONS"),
                                   ("motion_lora", "MOTION_LORA"), ("ad_settings", "AD_SETTINGS"),
                                   ("ad_keyframes", "AD_KEYFRAMES"), ("sample_settings", "SAMPLE_SETTINGS"),
                                   ("scale_multival", "MULTIVAL"), ("effect_multival", "MULTIVAL"),
                                   ("per_block", "PER_BLOCK")], ["model_name", "beta_schedule"],
                                  [("MODEL", "MODEL")]),
    "EmptyLTXVLatentVideo": ([], ["width", "height", "length", "batch_size"], [("LATENT", "LATENT")]),
    "MarkdownNote": ([], ["text"], []),
    "ImageToMask": ([("image", "IMAGE")], ["channel"], [("MASK", "MASK")]),
    "BatchImagesNode": ([("images.image0", "IMAGE"), ("images.image1", "IMAGE"), ("images.image2", "IMAGE")],
                        [], [("IMAGE", "IMAGE")]),
    # MiniMax H3 (ComfyUI core) - names match the official templates
    "UNETLoader": ([], ["unet_name", "weight_dtype"], [("MODEL", "MODEL")]),
    "LoraLoaderModelOnly": ([("model", "MODEL")], ["lora_name", "strength_model"], [("MODEL", "MODEL")]),
    # ComfyUI-Advanced-ControlNet: ControlNets that work with AnimateDiff's sliding context
    "ControlNetLoaderAdvanced": ([("tk_optional", "TIMESTEP_KEYFRAME")], ["control_net_name"],
                                 [("CONTROL_NET", "CONTROL_NET")]),
    "ACN_AdvancedControlNetApply_v2": ([("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                                        ("control_net", "CONTROL_NET"), ("image", "IMAGE"),
                                        ("mask_optional", "MASK"), ("timestep_kf", "TIMESTEP_KEYFRAME"),
                                        ("latent_kf_override", "LATENT_KEYFRAME"),
                                        ("weights_override", "CONTROL_NET_WEIGHTS"), ("vae_optional", "VAE"),
                                        ("inpaint_mask", "MASK")],
                                       ["strength", "start_percent", "end_percent"],
                                       [("positive", "CONDITIONING"), ("negative", "CONDITIONING")]),
    "ACN_SparseCtrlIndexMethodNode": ([], ["indexes"], [("SPARSE_METHOD", "SPARSE_METHOD")]),
    "ACN_SparseCtrlLoaderAdvanced": ([("sparse_method", "SPARSE_METHOD"), ("tk_optional", "TIMESTEP_KEYFRAME")],
                                     ["sparsectrl_name", "use_motion", "motion_strength", "motion_scale",
                                      "context_aware", "sparse_hint_mult", "sparse_nonhint_mult",
                                      "sparse_mask_mult"], [("CONTROL_NET", "CONTROL_NET")]),
    "ACN_SparseCtrlRGBPreprocessor": ([("image", "IMAGE"), ("vae", "VAE"), ("latent_size", "LATENT")], [],
                                      [("proc_IMAGE", "IMAGE")]),
    "LatentUpscaleBy": ([("samples", "LATENT")], ["upscale_method", "scale_by"], [("LATENT", "LATENT")]),
    "CLIPLoader": ([], ["clip_name", "type", "device"], [("CLIP", "CLIP")]),
    "VAELoader": ([], ["vae_name"], [("VAE", "VAE")]),
    "MiniMaxH3ImageToVideo": ([("clip", "CLIP"), ("vae", "VAE"), ("first_frame", "IMAGE"), ("last_frame", "IMAGE")],
                              ["prompt", "width", "height", "length"],
                              [("positive", "CONDITIONING"), ("LATENT", "LATENT")]),
    "MiniMaxH3ReferenceToVideo": ([("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE"),
                                   ("ref_images.ref_image_0", "IMAGE")],
                                  ["prompt", "width", "height", "length", "ref_image_size"],
                                  [("positive", "CONDITIONING"), ("LATENT", "LATENT")]),
    "RandomNoise": ([], ["noise_seed", "control_after_generate"], [("NOISE", "NOISE")]),
    "KSamplerSelect": ([], ["sampler_name"], [("SAMPLER", "SAMPLER")]),
    "BasicScheduler": ([("model", "MODEL")], ["scheduler", "steps", "denoise"], [("SIGMAS", "SIGMAS")]),
    "BasicGuider": ([("model", "MODEL"), ("conditioning", "CONDITIONING")], [], [("GUIDER", "GUIDER")]),
    "SamplerCustomAdvanced": ([("noise", "NOISE"), ("guider", "GUIDER"), ("sampler", "SAMPLER"),
                               ("sigmas", "SIGMAS"), ("latent_image", "LATENT")], [],
                              [("output", "LATENT"), ("denoised_output", "LATENT")]),
    "VAEDecodeAudio": ([("samples", "LATENT"), ("vae", "VAE")], [], [("AUDIO", "AUDIO")]),
    # KJNodes (optional): live previews while sampling
    "ModelPreviewOverrideKJ": ([("model", "MODEL"), ("vae", "VAE"), ("audio_vae", "VAE")],
                               ["max_resolution", "jpeg_quality", "suppress_default_preview", "preview_frames",
                                "preview_fps", "tiny_vae"], [("MODEL", "MODEL")]),
    "UpscaleModelLoader": ([], ["model_name"], [("UPSCALE_MODEL", "UPSCALE_MODEL")]),
    # MiniMax H3 latent upscale (two-stage): core AV split/concat + LBH-123-AI upscaler.
    # Its `mode` is a DynamicCombo: the frontend restores the sub-value (scale 2.0) from its
    # default, so it is left out of widgets_values or every later widget shifts by one.
    "LTXVSeparateAVLatent": ([("av_latent", "LATENT")], [], [("video_latent", "LATENT"), ("audio_latent", "LATENT")]),
    "LTXVConcatAVLatent": ([("video_latent", "LATENT"), ("audio_latent", "LATENT")], [], [("latent", "LATENT")]),
    "ManualSigmas": ([], ["sigmas"], [("SIGMAS", "SIGMAS")]),
    "MinimaxH3LatentUpscaler3D": ([("latent", "*")], ["model_name", "mode", "align",
                                                     "enable_temporal_chunking", "force_unload", "device",
                                                     "precision"], [("latent", "*")]),
    # v1.1 engines: Z-Image Turbo Fun ControlNet (model patch) and P-H3-Image
    "ModelPatchLoader": ([], ["name"], [("MODEL_PATCH", "MODEL_PATCH")]),
    "ModelSamplingAuraFlow": ([("model", "MODEL")], ["shift"], [("MODEL", "MODEL")]),
    "ConditioningZeroOut": ([("conditioning", "CONDITIONING")], [], [("CONDITIONING", "CONDITIONING")]),
    "FluxGuidance": ([("conditioning", "CONDITIONING")], ["guidance"], [("CONDITIONING", "CONDITIONING")]),
    "PH3ImageConditioning": ([("clip", "CLIP"), ("vae", "VAE"), ("images.image_1", "IMAGE")],
                             ["prompt", "width", "height"], [("positive", "CONDITIONING"), ("LATENT", "LATENT")]),
    "MiniMaxH3SigmaShift": ([("model", "MODEL")], ["shift_video", "shift_audio"], [("MODEL", "MODEL")]),
    "LoadVideo": ([], ["file", "upload"], [("VIDEO", "VIDEO")]),
    "GetVideoComponents": ([("video", "VIDEO")], [], [("images", "IMAGE"), ("audio", "AUDIO"), ("fps", "FLOAT"),
                                                     ("bit_depth", "COMBO"), ("color_space", "COMBO")]),
}


def difforum_spec(type_):
    cls = DF[type_]
    it = cls.INPUT_TYPES()
    links, widgets = [], []
    for section in ("required", "optional"):
        for name, spec in it.get(section, {}).items():
            t = spec[0]
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if isinstance(t, (list, tuple)) or (t in WIDGET_TYPES and not opts.get("forceInput")):
                widgets.append(name)
                if t == "INT" and "seed" in name:
                    widgets.append(name + ".control")
            else:
                links.append((name, t))
    outs = list(zip(getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES), cls.RETURN_TYPES))
    defaults = {}
    for section in ("required", "optional"):
        for name, spec in it.get(section, {}).items():
            t = spec[0]
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            if "default" in opts:
                defaults[name] = opts["default"]
            elif isinstance(t, (list, tuple)) and t:
                defaults[name] = t[0]
    return links, widgets, outs, defaults


class Graph:
    """Template builder. Nodes are added inside named blocks (ComfyUI groups);
    json() lays every block out left to right along the data flow, so no
    coordinates are hand-placed and groups never overlap."""

    def __init__(self, title):
        self.title = title
        self.nodes, self.links = [], []
        self.blocks = []            # [{title, color, col, row, ids}]
        self._cur = None

    # -- blocks ------------------------------------------------------------
    def block(self, title, color, col=None, row=None):
        """col/row are ignored: blocks are placed by role (see _place)."""
        g = self

        class _Ctx:
            def __enter__(self_):
                blk = next((b for b in g.blocks if b["title"] == title), None)
                if blk is None:
                    r, under = _place(title)
                    blk = {"title": title, "color": color, "row": r, "under": under, "ids": []}
                    g.blocks.append(blk)
                self_.prev, g._cur = g._cur, blk
                return blk

            def __exit__(self_, *exc):
                g._cur = self_.prev
        return _Ctx()

    # -- nodes -------------------------------------------------------------
    def add(self, type_, size=(340, 200), title=None, mode=0, props=None, **values):
        if type_ in DF:
            links, widgets, outs, defaults = difforum_spec(type_)
        else:
            links, widgets, outs = EXTERNAL[type_]
            defaults = {}
        wv = []
        for w in widgets:
            if w.endswith(".control") or w == "control_after_generate":
                wv.append("fixed")
            else:
                if w not in values and w not in defaults and type_ not in EXTERNAL:
                    raise KeyError(f"{type_}.{w} has no default")
                wv.append(values.pop(w, defaults.get(w)))
        if values:
            raise KeyError(f"{type_}: unknown widgets {sorted(values)}")
        if self._cur is None:
            raise RuntimeError(f"{type_} added outside a block")
        # the frontend grows a node to fit its slots and widgets; reserve that height so
        # stacked nodes never overlap
        n_w = sum(1 for w in widgets if not w.endswith(".control"))
        est = 12 + 21 * max(len(links), len(outs)) + 24 * n_w
        size = (size[0], max(size[1], est))
        node = {
            "id": len(self.nodes) + 1, "type": type_, "pos": [0, 0], "size": list(size),
            "flags": {}, "order": len(self.nodes), "mode": mode,
            "inputs": [{"name": n, "type": t, "link": None} for n, t in links],
            "outputs": [{"name": n, "type": t, "links": [], "slot_index": i}
                        for i, (n, t) in enumerate(outs)],
            "properties": {"Node name for S&R": type_, **(props or {})},
            "widgets_values": wv,
        }
        if title:
            node["title"] = title
        self.nodes.append(node)
        self._cur["ids"].append(node["id"])
        return node["id"]

    def off(self, title):
        """Ship a block switched off (bypassed or muted, as Workflow Switches would do it)."""
        mode = 4 if title in BYPASS_BLOCKS else 2
        blk = next(b for b in self.blocks if b["title"] == title)
        for i in blk["ids"]:
            if self.nodes[i - 1]["type"] != "MarkdownNote":
                self.nodes[i - 1]["mode"] = mode

    def note(self, text, size=(420, 260)):
        return self.add("MarkdownNote", size=size, text=text)

    def link(self, src, out, dst, inp):
        s, d = self.nodes[src - 1], self.nodes[dst - 1]
        oi = next(i for i, o in enumerate(s["outputs"]) if o["name"] == out)
        ii = next((i for i, x in enumerate(d["inputs"]) if x["name"] == inp), None)
        if ii is None:                                  # link into a widget (convert-to-input)
            d["inputs"].append({"name": inp, "type": s["outputs"][oi]["type"], "link": None,
                                "widget": {"name": inp}})
            ii = len(d["inputs"]) - 1
        lid = len(self.links) + 1
        self.links.append([lid, src, oi, dst, ii, s["outputs"][oi]["type"]])
        s["outputs"][oi]["links"].append(lid)
        d["inputs"][ii]["link"] = lid

    # -- layout ------------------------------------------------------------
    TITLE, GAP_X, GAP_Y, PAD, HEAD, BLOCK_GAP = 30, 40, 26, 24, 56, 70

    def _depths(self):
        preds = {n["id"]: [] for n in self.nodes}
        for _lid, s, _o, d, _i, _t in self.links:
            preds[d].append(s)
        memo = {}

        def depth(i):
            if i not in memo:
                memo[i] = 0
                memo[i] = max((depth(p) + 1 for p in preds[i]), default=0)
            return memo[i]
        return {i: depth(i) for i in preds}

    def _layout(self):
        dep = self._depths()
        by_id = {n["id"]: n for n in self.nodes}
        sizes = {}
        for b in self.blocks:
            cols = sorted({dep[i] for i in b["ids"]})
            col_of = {d: k for k, d in enumerate(cols)}
            columns = [[] for _ in cols]
            for i in b["ids"]:
                columns[col_of[dep[i]]].append(i)
            x, local, bw, bh = 0, {}, 0, 0
            for ids in columns:
                w = max(by_id[i]["size"][0] for i in ids)
                y = 0
                for i in ids:
                    local[i] = (x, y + self.TITLE)
                    y += self.TITLE + by_id[i]["size"][1] + self.GAP_Y
                bh = max(bh, y - self.GAP_Y)
                x += w + self.GAP_X
                bw = x - self.GAP_X
            b["local"], b["w"], b["h"] = local, bw + 2 * self.PAD, bh + self.HEAD + self.PAD
            sizes[b["title"]] = (b["w"], b["h"])
        # rows top to bottom; in a row, slots left to right in creation order; a block
        # with `under` stacks below the block whose title starts with it
        slots = {}                      # row -> [[blocks]]
        for b in self.blocks:
            row = slots.setdefault(b["row"], [])
            host = next((sl for r in slots.values() for sl in r
                         if b["under"] and sl[0]["title"].startswith(b["under"])), None)
            if host is not None:
                host.append(b)
            else:
                row.append([b])
        pos, gy = {}, 0
        for r in sorted(slots):
            gx, rh = 0, 0
            for sl in slots[r]:
                sy, sw = gy, 0
                for b in sl:
                    pos[b["title"]] = (gx, sy)
                    sy += b["h"] + self.BLOCK_GAP
                    sw = max(sw, b["w"])
                rh = max(rh, sy - gy - self.BLOCK_GAP)
                gx += sw + self.BLOCK_GAP
            gy += rh + self.BLOCK_GAP
        groups = []
        for gi, b in enumerate(self.blocks, 1):
            gx, gy = pos[b["title"]]
            for i, (lx, ly) in b["local"].items():
                by_id[i]["pos"] = [gx + self.PAD + lx, gy + self.HEAD + ly - self.TITLE + 10]
            groups.append({"id": gi, "title": b["title"], "bounding": [gx, gy, b["w"], b["h"]],
                           "color": b["color"], "font_size": 22, "flags": {}})
        return groups

    def _switch_props(self):
        """Tell Workflow Switches how each group turns off: mute (skip it and what needs it),
        bypass (data passes through), or locked (always on, locate only)."""
        locked, modes = [], {}
        for b in self.blocks:
            t = b["title"]
            if t in BYPASS_BLOCKS:
                modes[t] = "bypass"
            elif t in LOCKED_BLOCKS or t.startswith("1 · "):
                locked.append(t)
            else:
                modes[t] = "mute"
        for n in self.nodes:
            if n["type"] == "Difforum_Switches":
                n["properties"].update(locked=locked, modes=modes)
                n["size"] = [340, 24 + 34 * len(self.blocks)]

    def json(self):
        self._switch_props()
        groups = self._layout()
        return {
            "last_node_id": len(self.nodes), "last_link_id": len(self.links),
            "nodes": self.nodes, "links": self.links, "groups": groups, "config": {},
            "extra": {"ds": {"scale": 0.55, "offset": [60, 80]}, "difforum": "1.0",
                      "title": self.title},
            "version": 0.4,
        }


def tl_json(frames, **patch):
    tl = default_timeline(frames)
    for k, v in patch.items():
        tl[k] = v
    return json.dumps(parse_timeline(tl))


# ---------------------------------------------------------------------------
# blocks
# ---------------------------------------------------------------------------

C_CONTROL, C_DIRECT, C_PREVIZ, C_MODELS = "#444", "#3f789e", "#8AA", "#88A"
C_RENDER, C_LIVE, C_FILL, C_STYLE, C_UP, C_OUT, C_MISC = (
    "#8A8", "#b58b2a", "#b06634", "#a1309b", "#b58b2a", "#8A8", "#A88")

B_CONTROL = "0 · Control"
B_DIRECT = "1 · Direction"
B_PREVIZ = "2 · Previz"
B_MODELS = "Models"
B_FIRST = "First frame"
B_LIVE = "Live Preview (TAEH3)"
B_FILL = "Fill Reveal (AI)"
B_RESTYLE = "Restyle (look pass)"
B_LOOKMIX = "Look Mix"
B_UPSCALE = "Upscale 2K"
B_H3UP = "H3 Latent Upscale (x2)"
B_POLISH = "Keyframe Polish"
B_DEPTH = "Depth (Depth Anything 3)"
B_STRUCT = "Structure (ControlNet)"
B_AD = "AnimateDiff (motion module)"
B_HIRES = "Hi-res pass (quality)"
B_SCRIPT = "1 · Shot script (timeline from text)"
B_ASSETS = "1 · Keyframe assets"
B_OUTPUT = "Output"
B_LOOKPASS = "3 · Look pass (Feedback)"
BYPASS_BLOCKS = {B_LIVE, B_FILL, B_RESTYLE, B_LOOKMIX, B_UPSCALE, B_H3UP, B_POLISH, B_DEPTH, B_STRUCT, B_AD, B_HIRES,
                 B_SCRIPT, "Audio"}
LOCKED_BLOCKS = {B_CONTROL, B_MODELS, B_FIRST, B_LOOKPASS, "3 · H3 guides", "3 · H3 shot", "Decode"}
UNDER = {B_LIVE: "3 · Render", B_LOOKMIX: B_RESTYLE, "4 · Import": "3 · Export"}
ROW0_PREFIX = ("0 · ", "1 · Direction", "1 · Source", "1 · Shot script", "1 · Keyframe assets", "1 · Pictures",
               "2 · Scene stills", "2 · ", "3 · H3", "3 · Look pass", "3 · LTX",
               "3 · Storyboard", "3 · Export", "Audio", B_FILL, B_POLISH, B_DEPTH)


def _place(title):
    """Row 0 = plan (control, direction, previz, bridges); row 1 = the render pipeline."""
    if title in UNDER:
        return 1, UNDER[title]
    return (0 if title.startswith(ROW0_PREFIX) else 1), None


def control(g, readme, size=(460, 300)):
    """Switches + read-me, top left of every template."""
    with g.block(B_CONTROL, C_CONTROL, col=0, row=0):
        g.add("Difforum_Switches", size=(320, 260), title="Workflow Switches")
        g.note(readme, size=size)


def previz(g, d, init=None, keys=None, depth=None, col=2, row=0):
    """Animatic -> video: previz the whole shot before rendering anything heavy."""
    with g.block(B_PREVIZ, C_PREVIZ, col=col, row=row):
        g.note("## Previz first\n\nThe **Animatic** plays the Director's camera, scenes, energy and keys "
               "over the first frame in seconds.\n\nSwitch **Render** off (or press **Previz only** on "
               "the Director) and Queue: only this runs.", size=(360, 200))
        an = g.add("Difforum_Animatic", size=(360, 180), title="Animatic (previz)")
        g.link(d, "direction", an, "direction")
        if init:
            g.link(init[0], init[1], an, "init_image")
        if depth:
            g.link(depth[0], depth[1], an, "depth")
        if keys:
            g.link(keys[0], "keyframes", an, "key_images")
            g.link(keys[0], "indices", an, "key_indices")
        cv = g.add("CreateVideo", size=(260, 100), fps=24.0)
        g.link(an, "frames", cv, "images")
        g.link(an, "fps", cv, "fps")
        sv = g.add("SaveVideo", size=(360, 320), title="Previz video",
                   filename_prefix="video/difforum_previz", format="auto", codec="auto")
        g.link(cv, "VIDEO", sv, "video")
    return an


def upscale(g, src, col, row=0, frames_out="frames"):
    """Model upscale + exact 2K resize; switch the group off to deliver at render size."""
    with g.block(B_UPSCALE, C_UP, col=col, row=row):
        um = g.add("UpscaleModelLoader", size=(320, 80), title="Upscale model",
                   model_name="RealESRGAN_x4plus.safetensors")
        up = g.add("Difforum_Upscale", size=(320, 200), target="2K (2048 long edge)")
        g.link(src[0], src[1], up, "frames")
        g.link(um, "UPSCALE_MODEL", up, "upscale_model")
    return up, "frames"


def output(g, src, col, row=0, prefix="video/difforum", audio=None, fps_src=None):
    with g.block(B_OUTPUT, C_OUT, col=col, row=row):
        cv = g.add("CreateVideo", size=(260, 100), fps=24.0)
        g.link(src[0], src[1], cv, "images")
        if audio:
            g.link(audio[0], audio[1], cv, "audio")
        if fps_src:
            g.link(fps_src[0], fps_src[1], cv, "fps")
        sv = g.add("SaveVideo", size=(480, 420), filename_prefix=prefix, format="auto", codec="auto")
        g.link(cv, "VIDEO", sv, "video")
    return sv


def sd_models(g, ckpt="sd_xl_base_1.0.safetensors", pos_text="", neg_text="", title="Checkpoint",
              pos_title="Look / style (positive)"):
    ck = g.add("CheckpointLoaderSimple", size=(320, 100), title=title, ckpt_name=ckpt)
    pos = g.add("CLIPTextEncode", size=(380, 140), title=pos_title,
                text=pos_text or "cinematic film still, rich detail, volumetric light, 35mm")
    neg = g.add("CLIPTextEncode", size=(380, 110), title="Negative",
                text=neg_text or "blurry, low quality, watermark, text, frame, border")
    g.link(ck, "CLIP", pos, "clip")
    g.link(ck, "CLIP", neg, "clip")
    return ck, pos, neg


def first_frame(g, ck, pos, neg, setup, steps=24, cfg=6.0, sampler="dpmpp_2m", scheduler="karras"):
    lat = g.add("EmptyLatentImage", size=(260, 110), width=1024, height=576, batch_size=1)
    g.link(setup, "width", lat, "width")
    g.link(setup, "height", lat, "height")
    ks = g.add("KSampler", size=(300, 260), title="First frame", seed=7, steps=steps,
               cfg=cfg, sampler_name=sampler, scheduler=scheduler, denoise=1.0)
    g.link(ck, "MODEL", ks, "model")
    g.link(pos, "CONDITIONING", ks, "positive")
    g.link(neg, "CONDITIONING", ks, "negative")
    g.link(lat, "LATENT", ks, "latent_image")
    dec = g.add("VAEDecode", size=(200, 60))
    g.link(ks, "LATENT", dec, "samples")
    g.link(ck, "VAE", dec, "vae")
    return dec


def direction_block(g, frames, seconds=5.0, target=None, long_edge=None, image_title="First frame",
                    **director):
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        kw = {"duration": seconds}
        if target:
            kw["target"] = target
        if long_edge:
            kw["long_edge"] = long_edge
        s = g.add("Difforum_Setup", size=(320, 300), **kw)
        img = g.add("LoadImage", size=(320, 360), image="example.png", title=image_title) if image_title else None
        d = g.add("Difforum_Director", size=(800, 880), timeline=director.pop("timeline", tl_json(frames)),
                  **director)
        g.link(s, "params", d, "params")
    return s, img, d


# ---------------------------------------------------------------------------
# 01 - 06: storyboard and feedback
# ---------------------------------------------------------------------------

def wf_storyboard():
    g = Graph("01 · Storyboard - direct a shot, no model needed")
    control(g, "## Start here - no model needed\n\n1. Load any still in **Load Image**.\n2. Edit the "
            "**Director** timeline: scenes, camera moves, keys; press ▶ to preview.\n3. Queue: the "
            "**Animatic** renders a previz video, the **Storyboard** a contact sheet, and **Camera → "
            "Prompt** writes the move in words for prompt-driven video models.\n\nThen move to 02 "
            "(feedback render) or 08 / 10 (MiniMax H3).")
    s, img, d = direction_block(g, 120, image_title="Image")
    previz(g, d, init=(img, "IMAGE"))
    with g.block("3 · Storyboard", C_RENDER, col=3):
        sb = g.add("Difforum_Storyboard", size=(320, 220))
        g.link(img, "IMAGE", sb, "init_image")
        g.link(d, "direction", sb, "direction")
        p1 = g.add("PreviewImage", size=(620, 380), title="Contact sheet")
        g.link(sb, "sheet", p1, "images")
        p2 = g.add("PreviewImage", size=(300, 300), title="Camera path (top view)")
        g.link(sb, "camera_path", p2, "images")
        cp = g.add("Difforum_CameraPrompt", size=(320, 160))
        g.link(d, "direction", cp, "direction")
        t = g.add("PreviewAny", size=(320, 200), title="Camera in words")
        g.link(cp, "text", t, "source")
    return g


def wf_feedback(depth=False, title="02 · Feedback render (SDXL)", camera_mode="2d", tl=None,
                duration=5.0, readme="", setup=None, director=None, models=None, sampler=None,
                first=None, readme_size=(460, 300), prefix="video/difforum"):
    g = Graph(title)
    control(g, readme, size=readme_size)
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), **{"duration": duration, "long_edge": 1024, **(setup or {})})
        d = g.add("Difforum_Director", size=(800, 880), camera_mode=camera_mode, timeline=tl or tl_json(120),
                  **(director or {}))
        g.link(s, "params", d, "params")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g, **(models or {}))
        g.link(ck, "CLIP", d, "clip")
    with g.block(B_FIRST, C_MODELS, col=1, row=1):
        dec = first_frame(g, ck, pos, neg, s, **(first or {}))
    dp = depth_block(g, (dec, "IMAGE")) if depth else None
    previz(g, d, init=(dec, "IMAGE"), depth=dp)
    with g.block("3 · Render · Feedback Sampler", C_RENDER, col=3):
        fb = g.add("Difforum_FeedbackSampler", size=(360, 460),
                   **{"steps": 20, "cfg": 6.0, "sampler_name": "dpmpp_2m", "scheduler": "karras",
                      "cadence": 2, **(sampler or {})})
        for a, b in (("MODEL", "model"), ("VAE", "vae")):
            g.link(ck, a, fb, b)
        g.link(pos, "CONDITIONING", fb, "positive")
        g.link(neg, "CONDITIONING", fb, "negative")
        g.link(dec, "IMAGE", fb, "init_image")
        g.link(d, "direction", fb, "direction")
        if depth:
            g.link(dp[0], dp[1], fb, "depth")
        st = g.add("Difforum_FlowStabilize", size=(300, 130), strength=0.45)
        g.link(fb, "frames", st, "frames")
        rp = g.add("PreviewAny", size=(300, 200), title="Run report")
        g.link(fb, "report", rp, "source")
    up = upscale(g, (st, "frames"), col=4)
    sv = output(g, up, col=5, prefix=prefix, fps_src=(s, "fps"))
    return g, s, d, fb, sv


FEEDBACK_README = ("## Feedback render (SDXL)\n\nThe classic Deforum look on a modern model: the "
                   "**Director** drives camera, energy and prompt travel through one `direction` wire.\n\n"
                   "- Any SD1.5 / SDXL / Flux checkpoint (plain MODEL / VAE / CONDITIONING).\n"
                   "- `cadence 2` diffuses every other frame; steps scale with the energy.\n"
                   "- Faster: a DMD2 / Lightning / Turbo LoRA at 4-8 steps, cfg 1-2.\n"
                   "- **Workflow Switches** turn Previz, Render and Upscale on and off; ⌖ jumps to a group.")


def _modern_loaders(g, kind):
    """Loaders for the modern-model feedback templates. Returns (model, clip, vae, pos, neg) as
    (node, output) pairs. Z-Image: AuraFlow shift + Qwen3 4B; Flux.1 dev: checkpoint + style LoRA."""
    if kind == "zimage":
        un = g.add("UNETLoader", size=(360, 90), unet_name="z_image_turbo_int8_convrot.safetensors",
                   weight_dtype="default")
        ms = g.add("ModelSamplingAuraFlow", size=(300, 80), shift=3.0)
        g.link(un, "MODEL", ms, "model")
        cl = g.add("CLIPLoader", size=(360, 110), clip_name="qwen_3_4b_fp8_mixed.safetensors",
                   type="lumina2", device="default")
        va = g.add("VAELoader", size=(300, 80), vae_name="ae.safetensors")
        pos = g.add("CLIPTextEncode", size=(380, 140), title="Look / style (positive)",
                    text="Cinematic 35mm film photograph, rich natural texture, soft directional light, "
                         "high detail.")
        g.link(cl, "CLIP", pos, "clip")
        neg = g.add("ConditioningZeroOut", size=(260, 60))
        g.link(pos, "CONDITIONING", neg, "conditioning")
        return (ms, "MODEL"), (cl, "CLIP"), (va, "VAE"), (pos, "CONDITIONING"), (neg, "CONDITIONING")
    ck = g.add("CheckpointLoaderSimple", size=(360, 100), ckpt_name="flux1-dev-fp8.safetensors")
    lo = g.add("LoraLoader", size=(380, 130), lora_name="flux1-lora-zyd232s_ink_style.safetensors",
               strength_model=0.8, strength_clip=0.8)
    g.link(ck, "MODEL", lo, "model")
    g.link(ck, "CLIP", lo, "clip")
    pos = g.add("CLIPTextEncode", size=(380, 140), title="Look / style (positive)",
                text="ink style, black ink brush strokes on rice paper, loose gestural lines")
    g.link(lo, "CLIP", pos, "clip")
    fg = g.add("FluxGuidance", size=(300, 80), guidance=3.0)
    g.link(pos, "CONDITIONING", fg, "conditioning")
    neg = g.add("ConditioningZeroOut", size=(260, 60))
    g.link(pos, "CONDITIONING", neg, "conditioning")
    return (lo, "MODEL"), (lo, "CLIP"), (ck, "VAE"), (fg, "CONDITIONING"), (neg, "CONDITIONING")


MODERN_FEEDBACK = {
    "zimage": dict(
        title="26 · Feedback render with Z-Image Turbo (classic Deforum loop)",
        readme="## Classic Deforum loop on Z-Image Turbo\n\nThe feedback loop of template 02 (last frame -> "
               "camera -> light repaint -> repeat, while the prompt travels) with Z-Image Turbo underneath: "
               "more detail and steadier faces than SDXL Turbo, and it holds larger frames.\n\n"
               "- Z-Image paints the first frame too (8 steps, cfg 1, res_multistep / simple).\n"
               "- Loop: cadence 1, energy 0.30-0.45 (the calm settings that glided in the study).\n"
               "- Steps scale with energy: 8 steps x 0.4 = ~3 steps per frame.\n"
               "- Test 2-3 s first; long_edge 768 to start, then 1024.",
        prefix="video/difforum_fb_zimage", first=dict(steps=8, cfg=1.0, sampler="res_multistep", scheduler="simple"),
        sampler=dict(steps=8, cfg=1.0, sampler_name="res_multistep", scheduler="simple", cadence=1)),
    "flux": dict(
        title="27 · Feedback render with Flux.1 dev + style LoRA (classic Deforum loop)",
        readme="## Classic Deforum loop on Flux.1 dev + a style LoRA\n\nThe feedback loop of template 02 "
               "with Flux.1 dev and a style LoRA: the LoRA keeps the medium (ink, anime, glass...) steady "
               "from frame to frame while the camera flies and the prompt travels.\n\n"
               "- Guidance lives in FluxGuidance (3.0); sampler cfg stays 1.0. Director prompts get Flux's "
               "default guidance.\n"
               "- 16 steps x energy 0.4 = ~6 steps per frame: slower than Z-Image, strongest styles.\n"
               "- Swap the LoRA on Load LoRA; put its trigger words in the scene prompts.\n"
               "- Test 2-3 s first; long_edge 768 to start.",
        prefix="video/difforum_fb_flux", first=dict(steps=20, cfg=1.0, sampler="euler", scheduler="simple"),
        sampler=dict(steps=16, cfg=1.0, sampler_name="euler", scheduler="simple", cadence=1)),
}


def wf_feedback_modern(kind):
    m = MODERN_FEEDBACK[kind]
    g = Graph(m["title"])
    control(g, m["readme"], size=(480, 340))
    tl = tl_json(120, energy=[[0, 0.32], [60, 0.42], [119, 0.36]])
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), duration=5.0, long_edge=768)
        d = g.add("Difforum_Director", size=(800, 880), camera_mode="2d", timeline=tl, look="cinematic")
        g.link(s, "params", d, "params")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        mo, cl, va, pos, neg = _modern_loaders(g, kind)
        g.link(cl[0], cl[1], d, "clip")
    f = m["first"]
    with g.block(B_FIRST, C_MODELS, col=1, row=1):
        lat = g.add("EmptyLatentImage", size=(260, 110), width=768, height=432, batch_size=1)
        g.link(s, "width", lat, "width")
        g.link(s, "height", lat, "height")
        ks = g.add("KSampler", size=(300, 260), title="First frame", seed=7, steps=f["steps"], cfg=f["cfg"],
                   sampler_name=f["sampler"], scheduler=f["scheduler"], denoise=1.0)
        g.link(mo[0], mo[1], ks, "model")
        g.link(pos[0], pos[1], ks, "positive")
        g.link(neg[0], neg[1], ks, "negative")
        g.link(lat, "LATENT", ks, "latent_image")
        dec = g.add("VAEDecode", size=(200, 60))
        g.link(ks, "LATENT", dec, "samples")
        g.link(va[0], va[1], dec, "vae")
    previz(g, d, init=(dec, "IMAGE"))
    with g.block("3 · Render · Feedback Sampler", C_RENDER, col=3):
        fb = g.add("Difforum_FeedbackSampler", size=(360, 460), **m["sampler"])
        g.link(mo[0], mo[1], fb, "model")
        g.link(va[0], va[1], fb, "vae")
        g.link(pos[0], pos[1], fb, "positive")
        g.link(neg[0], neg[1], fb, "negative")
        g.link(dec, "IMAGE", fb, "init_image")
        g.link(d, "direction", fb, "direction")
        st = g.add("Difforum_FlowStabilize", size=(300, 130), strength=0.45)
        g.link(fb, "frames", st, "frames")
        rp = g.add("PreviewAny", size=(300, 200), title="Run report")
        g.link(fb, "report", rp, "source")
    up = upscale(g, (st, "frames"), col=4)
    output(g, up, col=5, prefix=m["prefix"], fps_src=(s, "fps"))
    return g


def wf_restyle_blender_guide():
    """Blender (or After Effects) scene -> exact guides -> Z-Image restyle with prompt travel."""
    g = Graph("28 · Restyle a Blender guide scene (exact depth + line, prompt travel)")
    control(g, "## Direct in Blender, paint with Difforum\n\nModel the space and fly the camera in Blender "
            "(tools/blender/difforum_guide_scene.py builds a tunnel that opens into a labyrinth, an "
            "impossible crane and a light line that writes words). Render three guide videos and load them "
            "here:\n\n"
            "- **clay.mp4**: the grey render, used as the image the restyle starts from.\n"
            "- **depth.mp4**: Blender's mist pass, exact depth (no estimation, no flicker).\n"
            "- **line.mp4**: the line / word mask, so the writing holds its shape in every frame.\n\n"
            "The **Director** only carries the prompt travel (scenes) and the energy: the camera is already "
            "in the guides. Camera Import can still bring the same move into Previz or H3.\n\n"
            "- Z-Image Turbo + Fun ControlNet Union: depth 0.7 + line 0.35.\n"
            "- Restyle: denoise 0.85 (the guides hold the structure), cadence 3 + flow, seed fixed.\n"
            "- Test 2-3 s first (Restyle start / end).", size=(500, 420))
    tl = json.dumps(parse_timeline({
        "version": 2,
        "scenes": [
            {"start": 0, "mood": "calm",
             "prompt": "an ancient stone aqueduct tunnel lit by a thin thread of golden light running along "
                       "the floor, wet stone, moss, cinematic 35mm"},
            {"start": 140, "mood": "build",
             "prompt": "a sunlit hedge labyrinth, tall clipped walls of dark green leaves, warm afternoon "
                       "light, cinematic 35mm"},
            {"start": 178, "mood": "climax",
             "prompt": "aerial view of a vast hedge labyrinth at golden hour, the words \"ARE YOU\" written "
                       "in glowing golden light above the maze"},
            {"start": 211, "mood": "resolve",
             "prompt": "top-down view of a hedge labyrinth at dusk, the word \"EXPERIENCED?\" written in glowing "
                       "golden light floating above the maze"},
        ],
        "camera": [{"start": 0, "move": "still", "speed": 0.5, "intensity": 0.5, "ease": "linear"}],
        "keys": [{"start": 140, "label": "tunnel exit"}, {"start": 178, "label": "ARE YOU"},
                 {"start": 211, "label": "EXPERIENCED?"}],
        "energy": [[0, 0.8], [140, 0.85], [240, 0.85]],
    }))
    with g.block("1 · Guides from Blender", C_DIRECT, col=1):
        srcs = {}
        for name, f in (("clay", "difforum_guide_clay.mp4"), ("depth", "difforum_guide_depth.mp4"),
                        ("line", "difforum_guide_line.mp4")):
            lv = g.add("LoadVideo", size=(360, 420), title=f"Guide · {name}", file=f, upload="image")
            gc = g.add("GetVideoComponents", size=(260, 120))
            g.link(lv, "VIDEO", gc, "video")
            srcs[name] = gc
        s = g.add("Difforum_Setup", size=(320, 300), duration=10.0, long_edge=1024)
        d = g.add("Difforum_Director", size=(800, 880), camera_mode="2d", timeline=tl, look="cinematic")
        g.link(s, "params", d, "params")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un = g.add("UNETLoader", size=(360, 90), unet_name="z_image_turbo_int8_convrot.safetensors",
                   weight_dtype="default")
        ms = g.add("ModelSamplingAuraFlow", size=(300, 80), shift=3.0)
        g.link(un, "MODEL", ms, "model")
        cl = g.add("CLIPLoader", size=(360, 110), clip_name="qwen_3_4b_fp8_mixed.safetensors", type="lumina2",
                   device="default")
        va = g.add("VAELoader", size=(300, 80), vae_name="ae.safetensors")
        g.link(cl, "CLIP", d, "clip")
        pos = g.add("CLIPTextEncode", size=(380, 140), title="Look / style (positive)",
                    text="cinematic 35mm film photograph, rich natural texture, soft directional light")
        g.link(cl, "CLIP", pos, "clip")
        neg = g.add("ConditioningZeroOut", size=(260, 60))
        g.link(pos, "CONDITIONING", neg, "conditioning")
        mp = g.add("ModelPatchLoader", size=(420, 80),
                   name="Z-Image-Turbo-Fun-Controlnet-Union-2.1-2601-8steps.safetensors")
    with g.block(B_RESTYLE, C_STYLE, col=3):
        en = g.add("Difforum_EngineFunControl", size=(360, 260), strength_1=0.7, strength_2=0.35,
                   start_percent=0.0, end_percent=0.7, source_as_inpaint=False)
        g.link(mp, "MODEL_PATCH", en, "model_patch")
        g.link(srcs["depth"], "images", en, "control_1")
        g.link(srcs["line"], "images", en, "control_2")
        rs = g.add("Difforum_Restyle", size=(360, 640), style="clean restyle", denoise=0.85, steps=8, cfg=1.0,
                   sampler_name="res_multistep", scheduler="simple", cadence=3, tween="flow", long_edge=1024,
                   cache_name="blender_guide")
        g.link(srcs["clay"], "images", rs, "video")
        g.link(ms, "MODEL", rs, "model")
        g.link(va, "VAE", rs, "vae")
        g.link(pos, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
        g.link(en, "engine", rs, "engine")
        g.link(d, "direction", rs, "direction")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    up = upscale(g, (rs, "frames"), col=3)
    output(g, up, col=4, prefix="video/difforum_blender_guide", fps_src=(srcs["clay"], "fps"))
    _manifest(g, (rs, "frames"), "video/difforum_blender_guide")
    return g


def wf_feedback_2d():
    g, *_ = wf_feedback(readme=FEEDBACK_README)
    return g


def wf_parallax():
    tl = tl_json(120, camera=[
        {"start": 0, "move": "dolly_in", "speed": 0.9, "intensity": 0.8, "ease": "ease_in_out"},
        {"start": 40, "move": "orbit_right", "speed": 1.0, "intensity": 0.9, "ease": "ease_in_out"},
        {"start": 80, "move": "crane_up", "speed": 0.8, "intensity": 0.8, "ease": "ease_out"},
    ])
    g, *_ = wf_feedback(depth=True, title="03 · Real parallax (3D + depth)", camera_mode="3d", tl=tl,
                        readme="## Real parallax\n\nDepth Anything 3 (core) reads the first frame, the Director "
                        "is in **3d**, and the sampler re-projects the depth with the image every frame - "
                        "near things move faster than far ones for the whole clip.\n\nUses the core **Depth Anything 3** nodes. Too strong? Lower `translation_scale` on "
                        "Render Options. The sampler's `depth` output is the tracked depth per frame.")
    return g


def wf_audio():
    g, s, d, fb, sv = wf_feedback(title="04 · Audio reactive", duration=10.0, tl=tl_json(240, camera=[
        {"start": 0, "move": "zoom_in", "speed": 0.8, "intensity": 0.8, "ease": "ease_in_out",
         "react": "bass_speed"},
        {"start": 96, "move": "spiral", "speed": 1.0, "intensity": 1.0, "ease": "ease_in_out",
         "react": "beat_pulse"},
        {"start": 168, "move": "sway", "speed": 1.0, "intensity": 0.9, "ease": "ease_in_out",
         "react": "onset_shake"},
    ]), readme="## Audio reactive\n\nEach camera block on the Director picks an **Audio** reaction "
        "(beat pulse, onset shake, bass speed, mid sway): no expressions. The Audio Analyzer feeds the "
        "Director; Create Video puts the track back on the clip.\n\n`offset_seconds` on the analyzer "
        "syncs with your edit. The bands plot shows what the camera is listening to.")
    with g.block("Audio", C_MISC, col=0, row=2):
        au = g.add("LoadAudio", size=(320, 140), audio="track.mp3")
        an = g.add("Difforum_AudioAnalyzer", size=(320, 200))
        g.link(s, "params", an, "params")
        g.link(au, "AUDIO", an, "audio")
        g.link(an, "audio_curves", d, "audio")
        pv = g.add("PreviewImage", size=(320, 260), title="Bands: low / mid / high / beat")
        g.link(an, "bands_plot", pv, "images")
    cv = next(n for n in g.nodes if n["type"] == "CreateVideo" and any(
        link[3] == sv and link[1] == n["id"] for link in g.links))
    g.link(au, "AUDIO", cv["id"], "audio")
    return g


def wf_live():
    g = Graph("05 · Live (turbo models)")
    control(g, "## Live\n\nRealtime feedback with a turbo model (SDXL-Turbo, SD-Turbo, LCM, DMD2 at 1-4 "
            "steps). The Live Sampler plays inside the node, loops the camera, and can mirror a webcam "
            "(`live_source 0`) or a video, stream PNGs to a folder or Spout for Resolume / TouchDesigner / "
            "OBS.\n\nRender Options here sets a kaleidoscope symmetry in the loop.")
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), duration=10.0, long_edge=512)
        d = g.add("Difforum_Director", size=(800, 880), timeline=tl_json(240))
        g.link(s, "params", d, "params")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g, ckpt="sd_xl_turbo_1.0_fp16.safetensors")
    with g.block(B_FIRST, C_MODELS, col=1, row=1):
        dec = first_frame(g, ck, pos, neg, s, steps=2, cfg=1.0, sampler="euler_ancestral",
                          scheduler="sgm_uniform")
    previz(g, d, init=(dec, "IMAGE"))
    with g.block("3 · Render · Live Sampler", C_RENDER, col=3):
        op = g.add("Difforum_RenderOptions", size=(340, 560), title="Render Options (kaleidoscope)",
                   symmetry="kaleidoscope", symmetry_segments=8)
        lv = g.add("Difforum_LiveSampler", size=(360, 560), steps=2, cfg=1.0,
                   sampler_name="euler_ancestral", scheduler="sgm_uniform")
        g.link(op, "options", lv, "options")
        for a, b in (("MODEL", "model"), ("VAE", "vae")):
            g.link(ck, a, lv, b)
        g.link(pos, "CONDITIONING", lv, "positive")
        g.link(neg, "CONDITIONING", lv, "negative")
        g.link(dec, "IMAGE", lv, "init_image")
        g.link(d, "direction", lv, "direction")
        pv = g.add("PreviewImage", size=(400, 300))
        g.link(lv, "frames", pv, "images")
        rp = g.add("PreviewAny", size=(300, 160), title="Report")
        g.link(lv, "report", rp, "source")
    return g


def wf_loop():
    g = Graph("06 · Seamless loop (installations)")
    control(g, "## Loop without a crossfade\n\nThe Camera path is made periodic over 120 frames and "
            "rendered for 3 laps; the feedback settles onto its cycle and **Loop** keeps the last lap. "
            "For projections that run for hours.\n\n**Speed:** cadence 2 and steps x energy (10 of 20 at "
            "0.5). Faster: a DMD2 / Lightning LoRA (steps 4-6, cfg 1-2) or `long_edge` 512. Low-VRAM "
            "launch flags (`--lowvram`, `--disable-smart-memory`) reload the model every frame.")
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), duration_mode="frames", duration=360.0)
        cam = g.add("Difforum_Camera", size=(380, 360), keys="0: orbit_right 1.0 0.8\n60: spiral 1.2 1.0",
                    loop_mode="harmonic", cycle_frames=120)
        g.link(s, "params", cam, "params")
        sch = g.add("Difforum_Schedule", size=(380, 160), schedule="0:(0.5)")
        g.link(s, "params", sch, "params")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g)
    with g.block(B_FIRST, C_MODELS, col=1, row=1):
        dec = first_frame(g, ck, pos, neg, s)
    with g.block(B_PREVIZ, C_PREVIZ, col=2):
        sb = g.add("Difforum_Storyboard", size=(360, 220), title="Storyboard (previz the loop)")
        g.link(dec, "IMAGE", sb, "init_image")
        g.link(s, "params", sb, "params")
        g.link(cam, "camera", sb, "camera")
        sbp = g.add("PreviewImage", size=(360, 300), title="Contact sheet")
        g.link(sb, "sheet", sbp, "images")
    with g.block("3 · Render · Feedback loop", C_RENDER, col=3):
        fb = g.add("Difforum_FeedbackSampler", size=(360, 460), cadence=2)
        for a, b in (("MODEL", "model"), ("VAE", "vae")):
            g.link(ck, a, fb, b)
        g.link(pos, "CONDITIONING", fb, "positive")
        g.link(neg, "CONDITIONING", fb, "negative")
        g.link(dec, "IMAGE", fb, "init_image")
        g.link(s, "params", fb, "params")
        g.link(cam, "camera", fb, "camera")
        g.link(sch, "schedule", fb, "strength")
        lp = g.add("Difforum_Loop", size=(300, 160), method="keep settled lap")
        g.link(fb, "frames", lp, "frames")
        g.link(cam, "cycle_frames", lp, "cycle_frames")
    up = upscale(g, (lp, "frames"), col=4)
    output(g, up, col=5, prefix="video/difforum_loop")
    return g


# ---------------------------------------------------------------------------
# 07: LTX guides
# ---------------------------------------------------------------------------

def wf_ltx():
    g = Graph("07 · LTX-2 / 2.5 guides from the Director")
    control(g, "## Wire into your LTX graph\n\nConnect your LTX **positive / negative** (text encoded with "
            "the Camera → Prompt text appended) and the LTX **VAE** into **LTX Guides**. Its outputs "
            "replace the conditioning and latent going into your LTX sampler.\n\n- Setup target = LTX "
            "keeps length on 8k+1 and size on 32 px.\n- Guides every 1 s at strength 0.7; frame 0 at 1.0 "
            "locks the look.\n- Swap Guide Frames for a Feedback render or a Storyboard to guide with "
            "other images.")
    s, img, d = direction_block(g, 121, target="LTX-2 / 2.5", long_edge=1216, image_title="Anchor / first frame")
    previz(g, d, init=(img, "IMAGE"))
    with g.block("3 · LTX guides", C_RENDER, col=3):
        gf = g.add("Difforum_GuideFrames", size=(340, 200))
        g.link(img, "IMAGE", gf, "anchor_image")
        g.link(d, "direction", gf, "direction")
        kf = g.add("Difforum_Keyframes", size=(340, 220), every_seconds=1.0)
        g.link(gf, "guide_frames", kf, "frames")
        g.link(s, "fps", kf, "fps")
        lat = g.add("EmptyLTXVLatentVideo", size=(300, 160), width=1216, height=704, length=121, batch_size=1)
        g.link(s, "width", lat, "width")
        g.link(s, "height", lat, "height")
        g.link(kf, "length", lat, "length")
        lg = g.add("Difforum_LTXGuides", size=(340, 260))
        g.link(kf, "keyframes", lg, "keyframes")
        g.link(kf, "indices", lg, "indices")
        g.link(lat, "LATENT", lg, "latent")
        cp = g.add("Difforum_CameraPrompt", size=(340, 160), format="prompt suffix")
        g.link(d, "direction", cp, "direction")
        pv = g.add("PreviewImage", size=(340, 260), title="Keyframes")
        g.link(kf, "keyframes", pv, "images")
    return g


# ---------------------------------------------------------------------------
# 08, 10, 11: MiniMax H3
# ---------------------------------------------------------------------------

def h3_loaders(g, unet):
    un = g.add("UNETLoader", size=(420, 90), unet_name=unet, weight_dtype="default")
    cl = g.add("CLIPLoader", size=(420, 110), clip_name="qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
               type="minimax", device="default")
    vv = g.add("VAELoader", size=(420, 60), title="Video VAE",
               vae_name="minimax_h3_video_vae_int8_convrot.safetensors")
    va = g.add("VAELoader", size=(420, 60), title="Audio VAE", vae_name="minimax_h3_audio_vae_fp32.safetensors")
    return un, cl, vv, va


def h3_render(g, conditioning, latent, un, vv, va, lora, col, steps=4):
    """Official MiniMax H3 sampling tail, with a switchable TAEH3 live preview.
    Ships fast: Turbo LoRA on at 4 steps, the two-stage latent upscale off."""
    with g.block("3 · Render · MiniMax H3", C_RENDER, col=col):
        lo = g.add("LoraLoaderModelOnly", size=(360, 90),
                   title=f"Turbo LoRA ({steps} steps) · Ctrl+B + steps 20 for the base model",
                   lora_name=lora, strength_model=1.0)
        g.link(un, "MODEL", lo, "model")
    with g.block(B_LIVE, C_LIVE, col=col, row=1):
        g.note("## Live preview while H3 samples\n\n**Model Preview Override** (KJNodes) shows the video "
               "forming at every step, decoded by **taeh3** (put `taeh3.safetensors` in `models/vae_approx`). "
               "`preview_frames` > 1 plays it as a clip. Switch the group off to skip it.", size=(360, 200))
        mp = g.add("ModelPreviewOverrideKJ", size=(380, 640), max_resolution=768, jpeg_quality=80,
                   suppress_default_preview=True, preview_frames=16, preview_fps=12,
                   tiny_vae="taeh3.safetensors")
        g.link(lo, "MODEL", mp, "model")
    with g.block("3 · Render · MiniMax H3", C_RENDER, col=col):
        gd = g.add("BasicGuider", size=(220, 50))
        g.link(mp, "MODEL", gd, "model")
        g.link(conditioning[0], conditioning[1], gd, "conditioning")
        nz = g.add("RandomNoise", size=(260, 90), noise_seed=7)
        ks = g.add("KSamplerSelect", size=(260, 60), sampler_name="res_multistep")
        sc = g.add("BasicScheduler", size=(260, 110), scheduler="simple", steps=steps, denoise=1.0)
        g.link(mp, "MODEL", sc, "model")
        sa = g.add("SamplerCustomAdvanced", size=(260, 120))
        g.link(nz, "NOISE", sa, "noise")
        g.link(gd, "GUIDER", sa, "guider")
        g.link(ks, "SAMPLER", sa, "sampler")
        g.link(sc, "SIGMAS", sa, "sigmas")
        g.link(latent[0], latent[1], sa, "latent_image")
    # two-stage: H3 renders small and fast, a learned latent upscaler lifts it to ~1 MP and H3
    # re-samples a few steps at full size - real, temporally coherent detail, no VAE round trip
    with g.block(B_H3UP, C_UP, col=col):
        g.note("## H3 Latent Upscale (two-stage)\n\nH3 renders at the Setup size (640 px, fast), the "
               "**Minimax H3 Latent Upscaler (3D)** lifts the latent to ~1 MP, and H3 re-samples it for a few "
               "steps at full size: new detail that holds over time, no decode / re-encode.\n\n"
               "- Needs [Comfyui_Minimax_h3_latent_Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) "
               "and `minimax_h3_latent_upscaler_3d_fp16.safetensors` in `models/latent_upscale_models`.\n"
               "- Off by default: it is the quality pass, about as long again as the render.\n"
               "- Refine sigmas: `0.6316, 0.3158, 0.0000` with the Turbo LoRA; for the base model use "
               "`0.6316, 0.4737, 0.3158, 0.1579, 0.0000`. Start higher (0.8-0.9) for more new detail, lower "
               "(0.5) to keep the motion exactly.\n- **H3 Refine Guides** rebuilds the guides / first-last frames at the 2x "
               "size (the first pass encoded them small).\n- Saves time, not VRAM: the refine runs at the 2x size. Switch off to decode "
               "the small render directly.", size=(380, 360))
        sep = g.add("LTXVSeparateAVLatent", size=(240, 70))
        g.link(sa, "output", sep, "av_latent")
        up3 = g.add("MinimaxH3LatentUpscaler3D", size=(340, 260), title="Minimax H3 Latent Upscaler (3D)",
                    model_name="minimax_h3_latent_upscaler_3d_fp16.safetensors", mode="scale by multiplier",
                    align=32, enable_temporal_chunking=False, force_unload=True,
                    device="cuda", precision="fp16")
        g.link(sep, "video_latent", up3, "latent")
        cat = g.add("LTXVConcatAVLatent", size=(240, 70))
        g.link(up3, "latent", cat, "video_latent")
        g.link(sep, "audio_latent", cat, "audio_latent")
        # guides / first-last frames are encoded at the first-pass size: rebuild them at 2x
        rg = g.add("Difforum_H3RefineGuides", size=(300, 110), mode="re-encode")
        g.link(conditioning[0], conditioning[1], rg, "positive")
        g.link(cat, "latent", rg, "latent")
        g.link(vv, "VAE", rg, "vae")
        gd2 = g.add("BasicGuider", size=(220, 50), title="Refine guider")
        g.link(lo, "MODEL", gd2, "model")
        g.link(rg, "positive", gd2, "conditioning")
        ks2 = g.add("KSamplerSelect", size=(260, 60), sampler_name="euler")
        sg2 = g.add("ManualSigmas", size=(300, 60), title="Refine sigmas", sigmas="0.6316, 0.3158, 0.0000")
        sa2 = g.add("SamplerCustomAdvanced", size=(260, 120), title="Refine at 2x")
        g.link(nz, "NOISE", sa2, "noise")
        g.link(gd2, "GUIDER", sa2, "guider")
        g.link(ks2, "SAMPLER", sa2, "sampler")
        g.link(sg2, "SIGMAS", sa2, "sigmas")
        g.link(cat, "latent", sa2, "latent_image")
    g.off(B_H3UP)
    with g.block("3 · Render · MiniMax H3", C_RENDER, col=col):
        dv = g.add("VAEDecode", size=(200, 60))
        g.link(sa2, "output", dv, "samples")
        g.link(vv, "VAE", dv, "vae")
        da = g.add("VAEDecodeAudio", size=(200, 60))
        g.link(sa2, "output", da, "samples")
        g.link(va, "VAE", da, "vae")
    return (dv, "IMAGE"), (da, "AUDIO")


H3_TIMELINE = dict(scenes=[
    {"start": 0, "mood": "calm", "prompt": "misty ancient forest at dawn, light shafts through the canopy"},
    {"start": 62, "mood": "build", "prompt": "the mist lifts, glowing moss and roots in the foreground"},
], camera=[
    {"start": 0, "move": "dolly_in", "speed": 0.8, "intensity": 0.8, "ease": "ease_in_out"},
    {"start": 62, "move": "orbit_right", "speed": 0.9, "intensity": 0.8, "ease": "ease_in_out"},
])

SCENE = "misty ancient forest at dawn, light shafts through the canopy, mossy trees, volumetric light"


def fill_models(g, scene):
    ck = g.add("CheckpointLoaderSimple", size=(360, 100), title="Fill model (an inpaint model is best)",
               ckpt_name="sd_xl_base_1.0.safetensors")
    pos = g.add("CLIPTextEncode", size=(400, 120), title="Fill prompt (describe the scene)", text=scene)
    neg = g.add("CLIPTextEncode", size=(400, 90), title="Fill negative",
                text="border, frame, seam, blur, text, watermark")
    g.link(ck, "CLIP", pos, "clip")
    g.link(ck, "CLIP", neg, "clip")
    return ck, pos, neg


def fill_node(g, fm, frames, images_src, masks_src):
    ck, pos, neg = fm
    fr = g.add("Difforum_FillReveal", size=(360, 380), frames=frames, steps=24, cfg=5.0,
               sampler_name="dpmpp_2m", scheduler="karras")
    g.link(images_src[0], images_src[1], fr, "images")
    g.link(masks_src[0], masks_src[1], fr, "masks")
    g.link(ck, "MODEL", fr, "model")
    g.link(ck, "VAE", fr, "vae")
    g.link(pos, "CONDITIONING", fr, "positive")
    g.link(neg, "CONDITIONING", fr, "negative")
    return fr


def depth_block(g, image):
    """Core Depth Anything 3 on the first frame: real parallax for 3d camera moves."""
    with g.block(B_DEPTH, C_PREVIZ, col=0):
        dm = g.add("LoadDA3Model", size=(340, 90), model_name="depth_anything_3_mono_large.safetensors",
                   weight_dtype="default")
        di = g.add("DA3Inference", size=(320, 130), resolution=1008, resize_method="upper_bound_resize",
                   mode="mono")
        g.link(dm, "DA3_MODEL", di, "da3_model")
        g.link(image[0], image[1], di, "image")
        dr = g.add("DA3Render", size=(300, 110), output="depth")
        g.link(di, "da3_geometry", dr, "da3_geometry")
        pv = g.add("PreviewImage", size=(300, 220), title="Depth (white = near)")
        g.link(dr, "IMAGE", pv, "images")
    return dr, "IMAGE"


def polish_block(g, src, fm):
    """Re-paint keyframes at low denoise: they are warped (soft) and they set H3's look."""
    ck, pos, neg = fm
    with g.block(B_POLISH, C_FILL, col=0):
        g.note("## Keyframe Polish\n\nThe keyframes H3 follows come from warping one image along the camera, "
               "so they get softer the further the camera travels, and H3 copies that softness. This pass "
               "re-paints each keyframe with the image model at low denoise (`clean restyle`, 0.35): sharp "
               "detail back, same composition.\n\n- 0.25 = just sharpen, 0.45 = re-imagine textures.\n"
               "- The prompt is the Fill prompt: describe the scene and the look.", size=(360, 260))
        rs = g.add("Difforum_Restyle", size=(360, 520), title="Restyle (keyframe polish)", style="clean restyle",
                   denoise=0.35, steps=24, cfg=5.0, sampler_name="dpmpp_2m", scheduler="karras", cadence=1,
                   long_edge=0)
        g.link(src[0], src[1], rs, "video")
        g.link(ck, "MODEL", rs, "model")
        g.link(ck, "VAE", rs, "vae")
        g.link(pos, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
    return rs, "frames"


def restyle_block(g, video, ck, pos, neg, d, col, style="deforum morph"):
    with g.block(B_RESTYLE, C_STYLE, col=col, row=0):
        g.note("## Restyle: the look, on H3's motion\n\nAn image model re-paints every H3 frame in the "
               "chosen look, with the previous painted frame carried along the video's motion and mixed "
               "in - the feedback that made Deforum morph and AnimateDiff boil.\n\n- `deforum morph` smear, "
               "`animatediff boil` re-rolling texture, `disco flicker`, `clean restyle`.\n- `denoise` 0.3 "
               "keeps H3's image, 0.6 re-imagines it. Switch off for the clean H3 render.",
               size=(380, 300))
        rs = g.add("Difforum_Restyle", size=(360, 520), style=style, denoise=0.45, steps=6, cfg=1.5,
                   sampler_name="euler_ancestral", scheduler="sgm_uniform", cadence=1, long_edge=1024)
        g.link(video[0], video[1], rs, "video")
        g.link(ck, "MODEL", rs, "model")
        g.link(ck, "VAE", rs, "vae")
        g.link(pos, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
        g.link(d, "direction", rs, "direction")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    return rs, "frames"


def wf_h3():
    g = Graph("08 · MiniMax H3 first/last frame (FL2VA) from the Director")
    control(g, "## MiniMax H3 · first / last frame\n\nThe **Director** draws the move, **Guide Frames** "
            "carries your first frame to where the camera ends, and **Fill Reveal (AI)** paints what the "
            "camera uncovers. **H3 Shot** hands H3 the first frame, that last frame, the length (17k+5), the "
            "size and a prompt with the camera move and the Director's **look**.\n\n- **Switches**: Previz, "
            "Fill Reveal, Live Preview (TAEH3), Render, Upscale 2K.\n- Fill model: an inpaint checkpoint "
            "gives the cleanest seams.\n- Ships fast: Turbo LoRA on (8 steps), H3 Latent Upscale off. Live "
            "preview needs KJNodes.")
    s, img, d = direction_block(g, 124, target="MiniMax H3", long_edge=640, camera_mode="3d",
                                timeline=tl_json(124, **H3_TIMELINE))
    dp = depth_block(g, (img, "IMAGE"))
    previz(g, d, init=(img, "IMAGE"), depth=dp)
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un, cl, vv, va = h3_loaders(g, "minimax_h3_fl2va_pruned_int8_convrot.safetensors")
        fm = fill_models(g, SCENE)
    with g.block("3 · H3 shot", C_RENDER, col=3):
        gf = g.add("Difforum_GuideFrames", size=(340, 200), hole_fill="gray")
        g.link(img, "IMAGE", gf, "anchor_image")
        g.link(d, "direction", gf, "direction")
        g.link(dp[0], dp[1], gf, "depth")
        h3 = g.add("Difforum_H3Shot", size=(340, 320), segment_length="124 (~5s)",
                   shot_description="A misty ancient forest at dawn, light shafts cutting through the canopy.",
                   soundscape="Soft birdsong and a low wind moving through the trees.")
        g.link(gf, "guide_frames", h3, "frames")
        g.link(gf, "masks", h3, "masks")
        g.link(d, "direction", h3, "direction")
    with g.block(B_FILL, C_FILL, col=4):
        fr = fill_node(g, fm, "all", (h3, "last_frame"), (h3, "last_mask"))
        p1 = g.add("PreviewImage", size=(360, 260), title="Last frame, AI-filled")
        g.link(fr, "images", p1, "images")
    pl = polish_block(g, (fr, "images"), fm)
    with g.block("3 · H3 shot", C_RENDER, col=3):
        i2v = g.add("MiniMaxH3ImageToVideo", size=(420, 260), prompt="", width=832, height=480, length=124)
        g.link(cl, "CLIP", i2v, "clip")
        g.link(vv, "VAE", i2v, "vae")
        g.link(h3, "first_frame", i2v, "first_frame")
        g.link(pl[0], pl[1], i2v, "last_frame")
        for k in ("prompt", "width", "height", "length"):
            g.link(h3, k, i2v, k)
    video, audio = h3_render(g, (i2v, "positive"), (i2v, "LATENT"), un, vv, va,
                             "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", col=5, steps=8)
    up = upscale(g, video, col=6)
    output(g, up, col=7, prefix="video/difforum_h3", audio=audio)
    return g


def h3_guides(g, s, d, kf_source, kf_masks, anchor, cl, vv, va, fm=None, max_guides=4, cp_prefix="",
              col=3, soundscape=""):
    """Keyframes -> (Fill Reveal) -> H3 Guides on the official ref2va conditioning."""
    with g.block("3 · H3 guides", C_RENDER, col=col):
        kf = g.add("Difforum_Keyframes", size=(340, 240), grid="MiniMax H3 (17k+5)",
                   every_seconds=2.0 if max_guides <= 4 else 1.0)
        g.link(kf_source[0], kf_source[1], kf, "frames")
        if kf_masks:
            g.link(kf_masks[0], kf_masks[1], kf, "masks")
        g.link(s, "fps", kf, "fps")
        cp = g.add("Difforum_CameraPrompt", size=(340, 320), format="H3 structured", prefix=cp_prefix,
                   h3_mode="reference (ref2va / guides)", soundscape=soundscape)
        g.link(d, "direction", cp, "direction")
    keys = (kf, "keyframes")
    if fm is not None:
        with g.block(B_FILL, C_FILL, col=col + 1):
            fr = fill_node(g, fm, "all", (kf, "keyframes"), (kf, "key_masks"))
            keys = (fr, "images")
        keys = polish_block(g, keys, fm)
    with g.block("3 · H3 guides", C_RENDER, col=col):
        r2v = g.add("MiniMaxH3ReferenceToVideo", size=(420, 300), prompt="", width=832, height=480,
                    length=124, ref_image_size="match")
        g.link(cl, "CLIP", r2v, "clip")
        g.link(vv, "VAE", r2v, "vae")
        g.link(va, "VAE", r2v, "audio_vae")
        g.link(anchor[0], anchor[1], r2v, "ref_images.ref_image_0")
        g.link(cp, "text", r2v, "prompt")
        g.link(s, "width", r2v, "width")
        g.link(s, "height", r2v, "height")
        g.link(kf, "length", r2v, "length")
        hg = g.add("Difforum_H3Guides", size=(420, 220), max_guides=max_guides)
        g.link(r2v, "positive", hg, "positive")
        g.link(r2v, "LATENT", hg, "latent")
        g.link(vv, "VAE", hg, "vae")
        g.link(keys[0], keys[1], hg, "keyframes")
        g.link(kf, "indices", hg, "indices")
        pv = g.add("PreviewImage", size=(420, 280), title="Keyframes sent to H3")
        g.link(keys[0], keys[1], pv, "images")
    return (hg, "positive"), (r2v, "LATENT")


def wf_h3_guides():
    g = Graph("10 · MiniMax H3 multi-keyframe guides from the Director")
    control(g, "## MiniMax H3 · keyframes along your camera\n\n**Guide Frames** carries the anchor along "
            "the Director's move, **Keyframes** picks one every 2 s on the H3 grid, **Fill Reveal (AI)** "
            "paints what the camera uncovers, and **H3 Guides** anchors them inside the generation (core "
            "`MiniMaxH3AddGuide`).\n\n- The anchor is also `<Picture 1>`; **Camera → Prompt** adds the move "
            "and the **look**.\n- **Switches**: Previz, Fill Reveal, Live Preview (TAEH3), Render, Upscale "
            "2K.\n- Ships fast: Turbo LoRA on (4 steps), H3 Latent Upscale off. Live preview needs KJNodes.")
    s, img, d = direction_block(g, 124, target="MiniMax H3", long_edge=640, camera_mode="3d",
                                timeline=tl_json(124, **H3_TIMELINE),
                                image_title="Anchor image (also the H3 reference)")
    dp = depth_block(g, (img, "IMAGE"))
    previz(g, d, init=(img, "IMAGE"), depth=dp)
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un, cl, vv, va = h3_loaders(g, "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
        fm = fill_models(g, SCENE)
    with g.block("3 · H3 guides", C_RENDER, col=3):
        gf = g.add("Difforum_GuideFrames", size=(340, 200), hole_fill="gray")
        g.link(img, "IMAGE", gf, "anchor_image")
        g.link(d, "direction", gf, "direction")
        g.link(dp[0], dp[1], gf, "depth")
    cond, lat = h3_guides(g, s, d, (gf, "guide_frames"), (gf, "masks"), (img, "IMAGE"), cl, vv, va, fm, 4,
                          "a misty ancient forest at dawn, light shafts cutting through the canopy",
                          soundscape="Soft birdsong and a low wind moving through the trees.")
    video, audio = h3_render(g, cond, lat, un, vv, va,
                             "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", col=5)
    up = upscale(g, video, col=6)
    output(g, up, col=7, prefix="video/difforum_h3", audio=audio)
    return g


def wf_h3_deforum():
    g = Graph("11 · Deforum / AnimateDiff look on MiniMax H3")
    control(g, "## Deforum / AnimateDiff / Disco look, H3 motion\n\nThree stages, each on a switch:\n\n"
            "0. **First frame** - Z-Image Turbo paints the opening image from text (swap in a Load Image to "
            "start from your own picture).\n"
            "1. **Look pass** - a turbo **Feedback Sampler** renders the shot the Deforum way; its frames "
            "guide H3 (**H3 Guides**, one per second), so the morphs and dissolves happen in H3.\n"
            "2. **Restyle** (off by default, the slow stage) - the same image model re-paints every H3 frame "
            "in the look, carried along H3's motion (`deforum morph`, `animatediff boil`, `disco flicker`).\n"
            "3. **Look Mix** - grain / flicker cuts from the look pass, compositing only.\n\nThen **Upscale "
            "2K**. Ships fast: H3 Turbo LoRA at 4 steps, latent upscale and Restyle off. Switch them on for "
            "the final render. Change the Director's `look` to steer all of it.", size=(480, 440))
    tl = tl_json(124, scenes=[
        {"start": 0, "mood": "dream", "prompt": "misty ancient forest at dawn, painterly, volumetric light"},
        {"start": 40, "mood": "build", "prompt": "the forest dissolves into glowing bioluminescent coral"},
        {"start": 82, "mood": "climax", "prompt": "a vast nebula of light, cosmic, swirling colours"},
    ], camera=[
        {"start": 0, "move": "zoom_in", "speed": 1.0, "intensity": 1.0, "ease": "ease_in_out"},
        {"start": 62, "move": "spiral", "speed": 1.2, "intensity": 1.0, "ease": "ease_in"},
    ])
    s, img, d = direction_block(g, 124, target="MiniMax H3", long_edge=640, camera_mode="2d",
                                look="deforum_morph", timeline=tl, image_title=None)
    with g.block(B_FIRST, C_MODELS, col=2, row=1):
        # Z-Image Turbo paints the opening frame: far more detail than an SDXL Turbo frame at
        # this size, and everything after it (look pass, H3 anchor) inherits that detail.
        zu = g.add("UNETLoader", size=(360, 90), unet_name="z_image_turbo_int8_convrot.safetensors",
                   weight_dtype="default")
        zs = g.add("ModelSamplingAuraFlow", size=(300, 80), shift=3.0)
        g.link(zu, "MODEL", zs, "model")
        zc = g.add("CLIPLoader", size=(360, 110), clip_name="qwen_3_4b_fp8_mixed.safetensors",
                   type="lumina2", device="default")
        zv = g.add("VAELoader", size=(300, 80), vae_name="ae.safetensors")
        zp = g.add("CLIPTextEncode", size=(380, 160), title="First frame (positive)",
                   text="misty ancient forest at dawn, volumetric light. Cinematic 35mm film photograph, "
                        "rich natural texture, soft directional light, high detail.")
        g.link(zc, "CLIP", zp, "clip")
        zn = g.add("ConditioningZeroOut", size=(260, 60))
        g.link(zp, "CONDITIONING", zn, "conditioning")
        zl = g.add("EmptyLatentImage", size=(260, 110), width=384, height=640, batch_size=1)
        g.link(s, "width", zl, "width")
        g.link(s, "height", zl, "height")
        zk = g.add("KSampler", size=(300, 260), title="First frame (Z-Image)", seed=7, steps=8, cfg=1.0,
                   sampler_name="res_multistep", scheduler="simple", denoise=1.0)
        g.link(zs, "MODEL", zk, "model")
        g.link(zp, "CONDITIONING", zk, "positive")
        g.link(zn, "CONDITIONING", zk, "negative")
        g.link(zl, "LATENT", zk, "latent_image")
        zd = g.add("VAEDecode", size=(200, 60))
        g.link(zk, "LATENT", zd, "samples")
        g.link(zv, "VAE", zd, "vae")
    img = zd
    previz(g, d, init=(img, "IMAGE"))
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g, ckpt="sd_xl_turbo_1.0_fp16.safetensors", title="Look model (SDXL-Turbo / DMD2)",
                                 pos_text="painterly, dreamy, rich detail, glowing light",
                                 neg_text="blurry, text, watermark")
        g.link(ck, "CLIP", d, "clip")
        un, cl, vv, va = h3_loaders(g, "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    with g.block(B_LOOKPASS, C_STYLE, col=3):
        fb = g.add("Difforum_FeedbackSampler", size=(360, 460), steps=4, cfg=1.0,
                   sampler_name="euler", scheduler="sgm_uniform", cadence=2,
                   title="Feedback Sampler (look pass)")
        for a_, b_ in (("MODEL", "model"), ("VAE", "vae")):
            g.link(ck, a_, fb, b_)
        g.link(pos, "CONDITIONING", fb, "positive")
        g.link(neg, "CONDITIONING", fb, "negative")
        g.link(img, "IMAGE", fb, "init_image")
        g.link(d, "direction", fb, "direction")
    cond, lat = h3_guides(g, s, d, (fb, "frames"), None, (img, "IMAGE"), cl, vv, va, None, 6,
                          "the opening image of the piece", col=4,
                          soundscape="A low airy hum with faint crackles of static.")
    video, audio = h3_render(g, cond, lat, un, vv, va,
                             "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", col=5)
    rs = restyle_block(g, video, ck, pos, neg, d, col=6)
    g.off(B_RESTYLE)                  # the heavy stage: one image-model pass per H3 frame
    with g.block(B_LOOKMIX, C_STYLE, col=6, row=1):
        lm = g.add("Difforum_LookMix", size=(300, 300), blend="detail transfer", amount=0.5)
        g.link(rs[0], rs[1], lm, "video")
        g.link(fb, "frames", lm, "look_pass")
    up = upscale(g, (lm, "frames"), col=7)
    output(g, up, col=8, prefix="video/difforum_h3_look", audio=audio)
    return g


def wf_restyle_video():
    g = Graph("13 · Restyle any video (Deforum / AnimateDiff look)")
    control(g, "## Restyle any video\n\nLoad a clip you already rendered (MiniMax H3, LTX, Seedance, live "
            "action) and give it the Deforum / AnimateDiff / Disco look: an image model re-paints every "
            "frame, with the previous painted frame carried along the clip's own motion.\n\n- `style`: "
            "deforum morph, animatediff boil, disco flicker, clean restyle, custom.\n- With **Structure** on "
            "(depth ControlNet) `denoise` 0.6-0.8 re-imagines the texture and keeps the shapes; without it stay "
            "under 0.5.\n- For the real AnimateDiff look (motion module), use template 14.\n- The audio and "
            "fps of the source are kept. **Upscale 2K** on a switch.", size=(480, 360))
    with g.block("1 · Source", C_DIRECT, col=1):
        lv = g.add("LoadVideo", size=(360, 420), file="input.mp4", upload="image")
        gc = g.add("GetVideoComponents", size=(260, 120))
        g.link(lv, "VIDEO", gc, "video")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g, ckpt="sd_xl_turbo_1.0_fp16.safetensors", title="Look model (SDXL-Turbo / DMD2)",
                                 pos_text="oil painting, thick impasto brush strokes, vivid colour, "
                                          "painterly, dreamy",
                                 neg_text="blurry, text, watermark, photo")
    with g.block(B_STRUCT, C_FILL, col=2):
        g.note("## Structure\n\nDepth Anything 3 reads every frame of the clip and a ControlNet holds that "
               "structure while Restyle re-paints, so `denoise` can go to 0.6-0.8 - the range where the "
               "Deforum / AnimateDiff look actually appears - without losing the shapes.\n\n- SDXL: a union "
               "ControlNet (e.g. xinsir promax) set to depth; SD1.5: control_v11f1p_sd15_depth.\n"
               "- Switch off for a pure feedback restyle (keep denoise under 0.5 then).", size=(360, 260))
        dm = g.add("LoadDA3Model", size=(340, 90), model_name="depth_anything_3_mono_large.safetensors",
                   weight_dtype="default")
        di = g.add("DA3Inference", size=(320, 130), resolution=504, resize_method="upper_bound_resize", mode="mono")
        g.link(dm, "DA3_MODEL", di, "da3_model")
        g.link(gc, "images", di, "image")
        dr = g.add("DA3Render", size=(300, 110), output="depth")
        g.link(di, "da3_geometry", dr, "da3_geometry")
        cn = g.add("ControlNetLoader", size=(360, 80), control_net_name="xinsir-controlnet-union-sdxl-1.0-promax.safetensors")
        cu = g.add("SetUnionControlNetType", size=(300, 80), type="depth")
        g.link(cn, "CONTROL_NET", cu, "control_net")
    with g.block(B_RESTYLE, C_STYLE, col=2):
        rs = g.add("Difforum_Restyle", size=(360, 600), style="deforum morph", denoise=0.65, steps=6, cfg=1.5,
                   sampler_name="euler_ancestral", scheduler="sgm_uniform", cadence=3, tween="flow", long_edge=1024,
                   control_strength=0.6)
        g.link(gc, "images", rs, "video")
        g.link(cu, "CONTROL_NET", rs, "control_net")
        g.link(dr, "IMAGE", rs, "control_image")
        g.link(ck, "MODEL", rs, "model")
        g.link(ck, "VAE", rs, "vae")
        g.link(pos, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    up = upscale(g, (rs, "frames"), col=3)
    output(g, up, col=4, prefix="video/difforum_restyle", audio=(gc, "audio"), fps_src=(gc, "fps"))
    return g


def wf_animatediff_video(lcm=False):
    if lcm:
        g = Graph("15 · AnimateDiff LCM on any video (fast, hi-res)")
        control(g, "## AnimateDiff LCM on any video\n\nThe AnimateDiff look in a fraction of the time: the "
                "**AnimateLCM** motion module and its LoRA render in 8 steps at cfg ~1.8, and the time saved "
                "pays for a second **Hi-res pass** (x1.5, 6 steps, denoise 0.45) that adds the detail SD1.5 lacks "
                "at its native size. Depth and edge ControlNets from the clip keep its motion.\n\n"
                "- Needs [AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved), an "
                "SD1.5 checkpoint, `AnimateLCM_sd15_t2v.ckpt` (models/animatediff_models) and "
                "`AnimateLCM_sd15_t2v_lora.safetensors` (models/loras) from wangfuyun/AnimateLCM, SD1.5 depth / "
                "canny ControlNets.\n"
                "- Also needs [Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet): the "
                "core ControlNet nodes fail inside AnimateDiff's sliding context window.\n"
                "- Keep sampler `lcm` + scheduler `sgm_uniform`; cfg 1.5-2 (higher burns), "
                "steps 6-10. LoRA 0.8-1.0.\n- `denoise` 0.65 keeps the clip, 0.8 re-draws it.\n"
                "- Switch **Hi-res pass** off for the fastest preview; switch **AnimateDiff** off for per-frame "
                "flicker.", size=(520, 480))
    else:
        g = Graph("14 · AnimateDiff look on any video")
        control(g, "## AnimateDiff on any video\n\nThe real AnimateDiff look over a clip you already have "
                "(MiniMax H3, LTX, live action): an SD1.5 model with an AnimateDiff motion module re-draws the clip "
                "16 frames at a time, while depth and edge ControlNets taken from the clip keep its motion and "
                "composition.\n\n- Needs [AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-"
                "Evolved), an SD1.5 checkpoint, a motion module (`v3_sd15_mm.ckpt`; template 15 is the fast "
                "AnimateLCM version) and SD1.5 depth / canny ControlNets.\n"
                "- Also needs [Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet): the "
                "core ControlNet nodes fail inside AnimateDiff's sliding context window.\n"
                "- `denoise` 0.55 keeps the clip, 0.75 is the classic AnimateDiff re-draw.\n- Switch **AnimateDiff** off for per-frame img2img: the "
                "flickering Deforum / Disco look.\n- SD1.5 works at ~0.3 MP; **Upscale 2K** brings it to "
                "delivery size.", size=(500, 420))
    with g.block("1 · Source", C_DIRECT, col=1):
        lv = g.add("LoadVideo", size=(360, 420), file="input.mp4", upload="image")
        gc = g.add("GetVideoComponents", size=(260, 120))
        g.link(lv, "VIDEO", gc, "video")
        sc = g.add("ImageScaleToTotalPixels", size=(320, 110), title="Working size (SD1.5)",
                   upscale_method="lanczos", megapixels=0.3, resolution_steps=8)
        g.link(gc, "images", sc, "image")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g, ckpt="dreamshaper_8.safetensors", title="SD1.5 checkpoint",
                                 pos_text="masterpiece, painterly animation, thick brush strokes, glowing colours, "
                                          "dreamlike, intricate detail",
                                 neg_text="photo, blurry, low quality, watermark, text, deformed")
        model = (ck, "MODEL")
        if lcm:
            lo = g.add("LoraLoaderModelOnly", size=(360, 90), title="AnimateLCM LoRA",
                       lora_name="AnimateLCM_sd15_t2v_lora.safetensors", strength_model=1.0)
            g.link(ck, "MODEL", lo, "model")
            model = (lo, "MODEL")
    with g.block(B_STRUCT, C_FILL, col=2):
        # Advanced-ControlNet nodes: the core ControlNet cannot follow AnimateDiff's sliding context window
        dm = g.add("LoadDA3Model", size=(340, 90), model_name="depth_anything_3_mono_large.safetensors",
                   weight_dtype="default")
        di = g.add("DA3Inference", size=(320, 130), resolution=504, resize_method="upper_bound_resize", mode="mono")
        g.link(dm, "DA3_MODEL", di, "da3_model")
        g.link(sc, "IMAGE", di, "image")
        dr = g.add("DA3Render", size=(300, 110), output="depth")
        g.link(di, "da3_geometry", dr, "da3_geometry")
        ed = g.add("Canny", size=(300, 100), low_threshold=0.2, high_threshold=0.5)
        g.link(sc, "IMAGE", ed, "image")
        cd = g.add("ControlNetLoaderAdvanced", size=(340, 80), title="Depth ControlNet",
                   control_net_name="control_v11f1p_sd15_depth.pth")
        ce = g.add("ControlNetLoaderAdvanced", size=(340, 80), title="Edge ControlNet",
                   control_net_name="control_v11p_sd15_canny.pth")
        a1 = g.add("ACN_AdvancedControlNetApply_v2", size=(320, 170), title="Apply depth", strength=0.65,
                   start_percent=0.0, end_percent=1.0)
        g.link(pos, "CONDITIONING", a1, "positive")
        g.link(neg, "CONDITIONING", a1, "negative")
        g.link(cd, "CONTROL_NET", a1, "control_net")
        g.link(dr, "IMAGE", a1, "image")
        a2 = g.add("ACN_AdvancedControlNetApply_v2", size=(320, 170), title="Apply edges", strength=0.35,
                   start_percent=0.0, end_percent=0.7)
        g.link(a1, "positive", a2, "positive")
        g.link(a1, "negative", a2, "negative")
        g.link(ce, "CONTROL_NET", a2, "control_net")
        g.link(ed, "IMAGE", a2, "image")
    with g.block(B_AD, C_STYLE, col=3):
        cx = g.add("ADE_StandardUniformContextOptions", size=(340, 220), context_length=16, context_stride=1,
                   context_overlap=4, fuse_method="pyramid", use_on_equal_length=False, start_percent=0.0,
                   guarantee_steps=1)
        if lcm:
            ad = g.add("ADE_AnimateDiffLoaderGen1", size=(340, 170), title="AnimateLCM motion module",
                       model_name="AnimateLCM_sd15_t2v.ckpt", beta_schedule="lcm avg(sqrt_linear,linear)")
        else:
            ad = g.add("ADE_AnimateDiffLoaderGen1", size=(340, 170), model_name="v3_sd15_mm.ckpt",
                       beta_schedule="autoselect")
        g.link(model[0], model[1], ad, "model")
        g.link(cx, "CONTEXT_OPTS", ad, "context_options")
    with g.block("3 · Render · AnimateDiff" + (" LCM" if lcm else ""), C_RENDER, col=4):
        en = g.add("VAEEncode", size=(200, 60))
        g.link(sc, "IMAGE", en, "pixels")
        g.link(ck, "VAE", en, "vae")
        if lcm:
            ks = g.add("KSampler", size=(300, 260), title="Base pass (8 steps)", seed=7, steps=8, cfg=1.8,
                       sampler_name="lcm", scheduler="sgm_uniform", denoise=0.75)
        else:
            ks = g.add("KSampler", size=(300, 260), seed=7, steps=20, cfg=7.0, sampler_name="euler_ancestral",
                       scheduler="normal", denoise=0.7)
        g.link(ad, "MODEL", ks, "model")
        g.link(a2, "positive", ks, "positive")
        g.link(a2, "negative", ks, "negative")
        g.link(en, "LATENT", ks, "latent_image")
        if not lcm:
            dv = g.add("VAEDecode", size=(200, 60))
            g.link(ks, "LATENT", dv, "samples")
            g.link(ck, "VAE", dv, "vae")
    col = 5
    if lcm:
        with g.block(B_HIRES, C_UP, col=5):
            lu = g.add("LatentUpscaleBy", size=(280, 90), upscale_method="bislerp", scale_by=1.5)
            g.link(ks, "LATENT", lu, "samples")
            k2 = g.add("KSampler", size=(300, 260), title="Hi-res pass (6 steps)", seed=7, steps=6, cfg=1.5,
                       sampler_name="lcm", scheduler="sgm_uniform", denoise=0.45)
            g.link(ad, "MODEL", k2, "model")
            g.link(a2, "positive", k2, "positive")
            g.link(a2, "negative", k2, "negative")
            g.link(lu, "LATENT", k2, "latent_image")
        col = 6
        with g.block("Decode", C_RENDER, col=col):
            dv = g.add("VAEDecode", size=(200, 60))
            g.link(k2, "LATENT", dv, "samples")
            g.link(ck, "VAE", dv, "vae")
    up = upscale(g, (dv, "IMAGE"), col=col + 1)
    output(g, up, col=col + 2, prefix="video/difforum_animatediff" + ("_lcm" if lcm else ""),
           audio=(gc, "audio"), fps_src=(gc, "fps"))
    return g


def wf_h3_assets():
    g = Graph("16 · H3 from keyframe assets and a shot script (no look pass)")
    control(g, "## Keyframe assets + shot script → MiniMax H3\n\nThe fast way to a styled H3 shot: no look "
            "pass to render. Your own stills (any image model, Photoshop, a shoot) are the keyframes, and a "
            "text script writes the timeline.\n\n1. Put the stills in `ComfyUI/input/difforum_keys/`, named "
            "by time: `0s_wide.png`, `2s_roots.png`, `4.5s_sky.png` (or `f096.png`). Same look, same "
            "aspect.\n2. Write the beats in **Shot Script** (`TIME | MOOD | CAMERA | PROMPT`), point `file` "
            "at a .txt / .csv in input, or wire an LLM node into `script_in` (its prompt: the "
            "`llm_instructions` output). Switch **Shot script** off to draw the timeline by hand.\n"
            "3. Previz, then Render: the first still is `<Picture 1>`, every still is an H3 guide.\n\n"
            "- Director `external`: *text only* keeps your drawn camera and takes the words from the script.\n"
            "- Mixed sources? Run the stills through **Keyframe Polish** (template 10) at denoise 0.25-0.35 "
            "so they share one look before H3.", size=(520, 520))
    s, _img, d = direction_block(g, 124, target="MiniMax H3", long_edge=640, camera_mode="2d",
                                 timeline=tl_json(124, **H3_TIMELINE), image_title=None)
    with g.block(B_SCRIPT, C_DIRECT, col=1):
        sc = g.add("Difforum_ShotScript", size=(520, 300), title="Shot Script")
        g.link(s, "params", sc, "params")
        g.link(sc, "timeline", d, "timeline_in")
        ti = g.add("PreviewAny", size=(420, 200), title="Script read as")
        g.link(sc, "info", ti, "source")
    with g.block(B_ASSETS, C_DIRECT, col=1):
        ka = g.add("Difforum_KeyframeAssets", size=(340, 200), folder="difforum_keys", timing="filename",
                   fit="cover (crop)")
        g.link(d, "direction", ka, "direction")
        kp = g.add("PreviewImage", size=(420, 280), title="Keyframe assets")
        g.link(ka, "keyframes", kp, "images")
    previz(g, d, init=(ka, "first"), keys=(ka, None))
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un, cl, vv, va = h3_loaders(g, "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    with g.block("3 · H3 guides", C_RENDER, col=3):
        cp = g.add("Difforum_CameraPrompt", size=(340, 320), format="H3 structured",
                   h3_mode="reference (ref2va / guides)",
                   soundscape="Soft birdsong and a low wind moving through the trees.")
        g.link(d, "direction", cp, "direction")
        r2v = g.add("MiniMaxH3ReferenceToVideo", size=(420, 300), prompt="", width=832, height=480,
                    length=124, ref_image_size="match")
        g.link(cl, "CLIP", r2v, "clip")
        g.link(vv, "VAE", r2v, "vae")
        g.link(va, "VAE", r2v, "audio_vae")
        g.link(ka, "first", r2v, "ref_images.ref_image_0")
        g.link(cp, "text", r2v, "prompt")
        g.link(s, "width", r2v, "width")
        g.link(s, "height", r2v, "height")
        g.link(s, "frames", r2v, "length")
        hg = g.add("Difforum_H3Guides", size=(420, 220), max_guides=8)
        g.link(r2v, "positive", hg, "positive")
        g.link(r2v, "LATENT", hg, "latent")
        g.link(vv, "VAE", hg, "vae")
        g.link(ka, "keyframes", hg, "keyframes")
        g.link(ka, "indices", hg, "indices")
    video, audio = h3_render(g, (hg, "positive"), (r2v, "LATENT"), un, vv, va,
                             "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", col=5)
    up = upscale(g, video, col=6)
    output(g, up, col=7, prefix="video/difforum_h3_assets", audio=audio)
    return g


# ---------------------------------------------------------------------------
# 17 - 19: stories (grounded looks, gentle cameras)
# ---------------------------------------------------------------------------

STORY_NEG = "blurry, low quality, watermark, text, frame, border, people, faces, distorted, oversaturated"


def wf_story_h3():
    g = Graph("17 · Story in three shots (scene stills → MiniMax H3)")
    control(g, "## A short film in three shots\n\nThe timeline is the script. **Scene Stills** paints one "
            "picture per scene with the image model (each over the one before, so light and palette carry), "
            "and MiniMax H3 plays them as three shots with real motion and sound: pictures that already tell "
            "the story, a video model that only has to move them.\n\n- Change the story in the Director: "
            "scene prompts are what is on screen, camera blocks are the move of each shot.\n- `style` on "
            "Scene Stills is the look of the whole film, written once.\n- `continuity` 0.5 keeps the stills "
            "related; lower it for freer compositions.\n- **Camera → Prompt** has `cuts` on: every scene is "
            "a shot, not a morph.\n- Ships fast: Turbo LoRA on, H3 Latent Upscale off.\n- Objects, places "
            "and hands read better than faces at this size.", size=(500, 480))
    n = 192
    tl = tl_json(n, scenes=[
        {"start": 0, "mood": "calm",
         "prompt": "a small folded paper boat rests on a wooden windowsill beside a rain-streaked window"},
        {"start": 64, "mood": "build",
         "prompt": "the paper boat rides a thin stream of rainwater along a cobblestone gutter, tiny ripples"},
        {"start": 128, "mood": "resolve",
         "prompt": "the paper boat drifts out onto a wide still pond at sunrise, long reflections, mist"},
    ], camera=[
        {"start": 0, "move": "dolly_in", "speed": 0.5, "intensity": 0.5, "ease": "ease_in_out"},
        {"start": 64, "move": "pan_right", "speed": 0.7, "intensity": 0.6, "ease": "ease_in_out"},
        {"start": 128, "move": "crane_up", "speed": 0.5, "intensity": 0.6, "ease": "ease_out"},
    ], keys=[{"start": 150, "label": "The boat reaches open water"}])
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), target="MiniMax H3", duration=8.0, long_edge=640)
        d = g.add("Difforum_Director", size=(800, 880), camera_mode="2d", look="stop_motion", timeline=tl)
        g.link(s, "params", d, "params")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck = g.add("CheckpointLoaderSimple", size=(320, 100), title="Image model (stills)",
                   ckpt_name="sd_xl_base_1.0.safetensors")
        un, cl, vv, va = h3_loaders(g, "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    with g.block("2 · Scene stills", C_FILL, col=2):
        st = g.add("Difforum_SceneStills", size=(380, 520), steps=24, cfg=5.5, sampler_name="dpmpp_2m",
                   scheduler="karras", continuity=0.5, long_edge=1024,
                   style="Handmade stop-motion miniature, paper and felt and real water, soft window light, "
                         "shallow depth of field, macro lens, muted teal and warm amber palette",
                   negative=STORY_NEG)
        g.link(d, "direction", st, "direction")
        for a_, b_ in (("MODEL", "model"), ("CLIP", "clip"), ("VAE", "vae")):
            g.link(ck, a_, st, b_)
        pv = g.add("PreviewImage", size=(520, 300), title="Storyboard")
        g.link(st, "keyframes", pv, "images")
    previz(g, d, init=(st, "first"), keys=(st, None))
    with g.block("3 · H3 guides", C_RENDER, col=3):
        cp = g.add("Difforum_CameraPrompt", size=(340, 340), format="H3 structured", cuts=True,
                   h3_mode="reference (ref2va / guides)",
                   soundscape="Soft rain on glass, trickling water, then quiet morning air and distant birds.")
        g.link(d, "direction", cp, "direction")
        r2v = g.add("MiniMaxH3ReferenceToVideo", size=(420, 300), prompt="", width=832, height=480,
                    length=124, ref_image_size="match")
        g.link(cl, "CLIP", r2v, "clip")
        g.link(vv, "VAE", r2v, "vae")
        g.link(va, "VAE", r2v, "audio_vae")
        g.link(st, "first", r2v, "ref_images.ref_image_0")
        g.link(cp, "text", r2v, "prompt")
        g.link(s, "width", r2v, "width")
        g.link(s, "height", r2v, "height")
        g.link(s, "frames", r2v, "length")
        hg = g.add("Difforum_H3Guides", size=(420, 220), max_guides=6)
        g.link(r2v, "positive", hg, "positive")
        g.link(r2v, "LATENT", hg, "latent")
        g.link(vv, "VAE", hg, "vae")
        g.link(st, "keyframes", hg, "keyframes")
        g.link(st, "indices", hg, "indices")
    video, audio = h3_render(g, (hg, "positive"), (r2v, "LATENT"), un, vv, va,
                             "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", col=5)
    up = upscale(g, video, col=6)
    output(g, up, col=7, prefix="video/difforum_story", audio=audio)
    return g


def wf_story_parallax():
    n = 192
    ph = "photograph, natural light, 35mm, fine detail, "
    tl = tl_json(n, scenes=[
        {"start": 0, "mood": "calm",
         "prompt": ph + "a stone lighthouse on a rocky headland at dusk, calm sea, soft pink and blue sky"},
        {"start": 72, "mood": "calm",
         "prompt": ph + "the same lighthouse at blue hour, its lamp glowing warm, first stars, calm sea"},
        {"start": 136, "mood": "resolve",
         "prompt": ph + "the same lighthouse at night, a warm beam of light across the water, starry sky"},
    ], camera=[
        {"start": 0, "move": "dolly_in", "speed": 0.5, "intensity": 0.5, "ease": "ease_in_out"},
        {"start": 72, "move": "orbit_right", "speed": 0.5, "intensity": 0.45, "ease": "ease_in_out"},
        {"start": 136, "move": "crane_up", "speed": 0.4, "intensity": 0.5, "ease": "ease_out"},
    ], keys=[{"start": 72, "label": "the lamp lights"}],
        energy=[[0, 0.22], [60, 0.24], [80, 0.34], [100, 0.26], [136, 0.30], [160, 0.24], [191, 0.22]])
    g, *_ = wf_feedback(
        depth=True, title="18 · Living photograph (one place, time passing)", camera_mode="3d", tl=tl,
        setup={"duration": 8.0, "long_edge": 896},
        director={"look": "documentary"},
        models={"pos_text": "photograph of a stone lighthouse on a rocky headland at dusk, calm sea, soft pink "
                            "and blue sky, natural light, 35mm, fine detail",
                "neg_text": STORY_NEG, "pos_title": "First frame (the photograph)"},
        sampler={"steps": 20, "cfg": 5.0, "cadence": 2},
        prefix="video/difforum_living_photo", readme_size=(500, 460),
        readme="## One photograph, time passing\n\nA picture with real depth and a slow camera: push in, "
               "drift around, rise. The **energy** stays low (0.22-0.34), so the place holds still and only "
               "the light changes - dusk, the lamp, night. The one peak is on the key *the lamp lights*.\n\n"
               "- Use your own photograph: replace **First frame** with a Load Image.\n- Scenes describe "
               "the *same* place at another moment; keep the subject words identical.\n- Energy is the "
               "dial: 0.2 = a moving photograph, 0.35 = the light re-paints, above 0.45 things start to "
               "morph.\n- Moves are 3D on a depth map (Depth Anything 3). Too much parallax: lower "
               "`camera_scale` on the Director.\n- Faster: a DMD2 / Lightning LoRA at 6 steps, cfg 1.5.")
    return g


def wf_story_painted():
    n = 144                                               # 12 s at 12 fps
    look = ("gouache illustration on textured paper, flat shapes, visible brush strokes, soft edges, "
            "limited palette of sage green, ochre and deep blue")
    tl = tl_json(n, scenes=[
        {"start": 0, "mood": "calm", "prompt": look + ", a single seed in dark soil, cross-section, roots of light"},
        {"start": 36, "mood": "build", "prompt": look + ", a green sprout breaks the soil in soft rain, two small leaves"},
        {"start": 72, "mood": "build", "prompt": look + ", a young tree in a sunny meadow, wind in its leaves"},
        {"start": 108, "mood": "resolve", "prompt": look + ", a great old tree under a starry night sky, fireflies"},
    ], camera=[
        {"start": 0, "move": "zoom_in", "speed": 0.4, "intensity": 0.4, "ease": "ease_in_out"},
        {"start": 36, "move": "pan_up", "speed": 0.6, "intensity": 0.6, "ease": "ease_in_out"},
        {"start": 72, "move": "zoom_out", "speed": 0.5, "intensity": 0.5, "ease": "ease_in_out"},
        {"start": 108, "move": "pan_up", "speed": 0.4, "intensity": 0.4, "ease": "ease_out"},
    ], keys=[{"start": 36, "label": "the sprout"}, {"start": 108, "label": "night"}],
        energy=[[0, 0.34], [30, 0.36], [40, 0.46], [52, 0.38], [68, 0.38], [76, 0.46], [88, 0.38],
                [104, 0.38], [112, 0.46], [124, 0.36], [143, 0.32]])
    g, *_ = wf_feedback(
        title="19 · Painted story (one subject growing)", camera_mode="2d", tl=tl,
        setup={"duration": 12.0, "fps": 12.0, "long_edge": 768},
        director={"look": "hand_drawn"},
        models={"ckpt": "sd_xl_turbo_1.0_fp16.safetensors", "title": "Image model (SDXL-Turbo / DMD2)",
                "pos_text": look + ", a single seed in dark soil, cross-section, roots of light",
                "neg_text": STORY_NEG + ", photo, 3d render", "pos_title": "First frame"},
        first={"steps": 4, "cfg": 1.0, "sampler": "euler_ancestral", "scheduler": "sgm_uniform"},
        sampler={"steps": 4, "cfg": 1.0, "sampler_name": "euler_ancestral", "scheduler": "sgm_uniform",
                 "cadence": 2},
        prefix="video/difforum_painted_story", readme_size=(500, 480),
        readme="## A painted story\n\nThe feedback look used to tell something: one subject that grows - "
               "seed, sprout, tree, old tree at night - so every transformation reads as the story moving "
               "on, not as a random morph.\n\n- 12 fps on purpose: it reads as animation and renders in "
               "half the frames.\n- The camera only pans and zooms slowly. No rolls, no spirals.\n"
               "- **Energy** rests at 0.34-0.38 and rises to 0.46 only where a scene changes.\n- Put the "
               "look (medium, paper, palette) in every scene or in the model's positive prompt, and keep "
               "the subject in the centre of each prompt.\n- Turbo model, 4 steps, cadence 2. With a "
               "base model: steps 20, cfg 6.")
    return g



# ---------------------------------------------------------------------------
# 20 - 21: pictures on the Director (travel through your images)
# ---------------------------------------------------------------------------

TEA_SCENES = [
    {"start": 0, "mood": "calm", "sound": "a quiet room, a kettle settling",
     "prompt": "a ceramic teapot on a wooden table by a window, morning light, steam rising"},
    {"start": 64, "mood": "build", "sound": "tea pouring into a cup",
     "prompt": "tea pours into a cup, amber liquid swirling, steam curling in the light"},
    {"start": 128, "mood": "resolve", "sound": "a page turning, birds outside",
     "prompt": "the full cup beside an open book, sunlight moving across the table"},
]


def _pictures(g, d, n=3):
    """Load Image x n into the Director's picture inputs."""
    with g.block("1 · Pictures", C_DIRECT, col=1):
        g.note("## Pictures\n\nOne picture per scene, in order. Each is pinned to the start of its scene "
               "(Director `images_at`) and shown on the timeline after a run. Any size: they are cropped to "
               "the canvas. No pictures yet? Wire **Scene Stills** or **Keyframe Assets** into `images`.",
               size=(320, 190))
        for i in range(1, n + 1):
            li = g.add("LoadImage", size=(260, 300), image="example.png", title=f"Picture {i}")
            g.link(li, "IMAGE", d, f"image_{i}")


def wf_director_pictures_h3():
    g = Graph("20 · Pictures on the Director → MiniMax H3 with sound (+ AnimateDiff pass)")
    control(g, "## The Director with pictures\n\nPlug a picture per scene into the Director. The timeline "
            "says what the camera and the scene do in each frame range (the **Script** button shows it as "
            "text: `0-63 | calm | dolly_in | prompt | sound: …`), the pictures say what it looks like at "
            "each moment, and everything travels on the one `direction` wire.\n\n- **MiniMax H3** plays the "
            "in-betweens with real motion *and sound*: each scene's `sound` becomes the soundscape.\n"
            "- **AnimateDiff pass** (off) re-draws the H3 clip with AnimateLCM and the same prompt travel, "
            "frame by frame; it saves a second video with H3's sound.\n- Ships fast: Turbo LoRA on, H3 "
            "Latent Upscale off.\n- Previz first: the Animatic shows pictures, camera and timing in "
            "seconds.", size=(520, 470))
    tl = tl_json(192, scenes=TEA_SCENES, camera=[
        {"start": 0, "move": "dolly_in", "speed": 0.5, "intensity": 0.5, "ease": "ease_in_out"},
        {"start": 64, "move": "pan_right", "speed": 0.6, "intensity": 0.5, "ease": "ease_in_out"},
        {"start": 128, "move": "dolly_out", "speed": 0.5, "intensity": 0.5, "ease": "ease_out"},
    ], keys=[{"start": 64, "label": "The tea starts to pour"}])
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), target="MiniMax H3", duration=8.0, long_edge=640)
        d = g.add("Difforum_Director", size=(800, 880), camera_mode="2d", look="cinematic", timeline=tl)
        g.link(s, "params", d, "params")
    _pictures(g, d)
    previz(g, d)
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un, cl, vv, va = h3_loaders(g, "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    with g.block("3 · H3 guides", C_RENDER, col=3):
        cp = g.add("Difforum_CameraPrompt", size=(340, 340), format="H3 structured",
                   h3_mode="reference (ref2va / guides)")
        g.link(d, "direction", cp, "direction")
        r2v = g.add("MiniMaxH3ReferenceToVideo", size=(420, 300), prompt="", width=832, height=480,
                    length=124, ref_image_size="match")
        g.link(cl, "CLIP", r2v, "clip")
        g.link(vv, "VAE", r2v, "vae")
        g.link(va, "VAE", r2v, "audio_vae")
        g.link(d, "keyframes", r2v, "ref_images.ref_image_0")
        g.link(cp, "text", r2v, "prompt")
        g.link(s, "width", r2v, "width")
        g.link(s, "height", r2v, "height")
        g.link(s, "frames", r2v, "length")
        hg = g.add("Difforum_H3Guides", size=(420, 200), max_guides=6, title="H3 Guides (pictures from the Director)")
        g.link(r2v, "positive", hg, "positive")
        g.link(r2v, "LATENT", hg, "latent")
        g.link(vv, "VAE", hg, "vae")
        g.link(d, "direction", hg, "direction")
        t = g.add("PreviewAny", size=(420, 220), title="H3 prompt (camera, scenes, sound)")
        g.link(cp, "text", t, "source")
    video, audio = h3_render(g, (hg, "positive"), (r2v, "LATENT"), un, vv, va,
                             "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", col=5)
    up = upscale(g, video, col=6)
    output(g, up, col=7, prefix="video/difforum_pictures_h3", audio=audio)
    b_ad = "4 · AnimateDiff pass"
    with g.block(b_ad, C_STYLE, col=6):
        g.note("## AnimateDiff pass\n\nThe H3 clip re-drawn by AnimateLCM, 16 frames at a time, with the "
               "Director's prompt travel (**Travel Conditioning**: one prompt per frame) and a light edge "
               "ControlNet so the composition holds.\n\n- `denoise` 0.5 keeps H3's motion, 0.75 lets "
               "AnimateDiff move things its own way.\n- Lower the ControlNet `strength` / `end_percent` for "
               "more of AnimateDiff's motion.\n- Needs AnimateDiff-Evolved, Advanced-ControlNet, an SD1.5 "
               "checkpoint, AnimateLCM (module + LoRA) and `control_v11p_sd15_canny`.", size=(380, 300))
        ck = g.add("CheckpointLoaderSimple", size=(320, 100), title="SD1.5 checkpoint",
                   ckpt_name="dreamshaper_8.safetensors")
        g.link(ck, "CLIP", d, "clip")                    # encodes the scenes for the prompt travel
        sc = g.add("ImageScaleToTotalPixels", size=(320, 110), title="Working size (SD1.5)",
                   upscale_method="lanczos", megapixels=0.3, resolution_steps=8)
        g.link(video[0], video[1], sc, "image")
        tc = g.add("Difforum_TravelConditioning", size=(320, 110))
        g.link(d, "direction", tc, "direction")
        g.link(sc, "IMAGE", tc, "images")
        ng = g.add("CLIPTextEncode", size=(340, 100), title="Negative", text=STORY_NEG)
        g.link(ck, "CLIP", ng, "clip")
        ed = g.add("Canny", size=(300, 100), low_threshold=0.2, high_threshold=0.5)
        g.link(sc, "IMAGE", ed, "image")
        ce = g.add("ControlNetLoaderAdvanced", size=(340, 80), title="Edge ControlNet",
                   control_net_name="control_v11p_sd15_canny.pth")
        ap = g.add("ACN_AdvancedControlNetApply_v2", size=(320, 170), title="Apply edges", strength=0.45,
                   start_percent=0.0, end_percent=0.6)
        g.link(tc, "positive", ap, "positive")
        g.link(ng, "CONDITIONING", ap, "negative")
        g.link(ce, "CONTROL_NET", ap, "control_net")
        g.link(ed, "IMAGE", ap, "image")
        lo = g.add("LoraLoaderModelOnly", size=(360, 90), title="AnimateLCM LoRA",
                   lora_name="AnimateLCM_sd15_t2v_lora.safetensors", strength_model=1.0)
        g.link(ck, "MODEL", lo, "model")
        cx = g.add("ADE_StandardUniformContextOptions", size=(340, 220), context_length=16, context_stride=1,
                   context_overlap=4, fuse_method="pyramid", use_on_equal_length=False, start_percent=0.0,
                   guarantee_steps=1)
        ad = g.add("ADE_AnimateDiffLoaderGen1", size=(340, 170), title="AnimateLCM motion module",
                   model_name="AnimateLCM_sd15_t2v.ckpt", beta_schedule="lcm avg(sqrt_linear,linear)")
        g.link(lo, "MODEL", ad, "model")
        g.link(cx, "CONTEXT_OPTS", ad, "context_options")
        en = g.add("VAEEncode", size=(200, 60))
        g.link(sc, "IMAGE", en, "pixels")
        g.link(ck, "VAE", en, "vae")
        ks = g.add("KSampler", size=(300, 260), title="AnimateDiff pass (8 steps)", seed=7, steps=8, cfg=1.8,
                   sampler_name="lcm", scheduler="sgm_uniform", denoise=0.6)
        g.link(ad, "MODEL", ks, "model")
        g.link(ap, "positive", ks, "positive")
        g.link(ap, "negative", ks, "negative")
        g.link(en, "LATENT", ks, "latent_image")
        dv = g.add("VAEDecode", size=(200, 60))
        g.link(ks, "LATENT", dv, "samples")
        g.link(ck, "VAE", dv, "vae")
        u2 = g.add("Difforum_Upscale", size=(320, 200), target="2K (2048 long edge)")
        g.link(dv, "IMAGE", u2, "frames")
        cv = g.add("CreateVideo", size=(260, 100), fps=24.0)
        g.link(u2, "frames", cv, "images")
        g.link(audio[0], audio[1], cv, "audio")
        g.link(s, "fps", cv, "fps")
        sv = g.add("SaveVideo", size=(480, 420), title="AnimateDiff pass video",
                   filename_prefix="video/difforum_pictures_animatediff", format="auto", codec="auto")
        g.link(cv, "VIDEO", sv, "video")
    g.off(b_ad)
    return g


def wf_animatediff_travel():
    g = Graph("21 · AnimateDiff travel through your pictures (SparseCtrl + prompt travel)")
    control(g, "## AnimateDiff, keyframed\n\nAnimateDiff makes the motion itself here - nothing to restyle. "
            "The Director pins a picture to the start of each scene; **SparseCtrl** shows AnimateDiff those "
            "pictures only at those frames, and the motion module invents everything in between, 16 frames "
            "at a time, while **Travel Conditioning** changes the prompt frame by frame.\n\n- This is where "
            "AnimateDiff's own linked motion comes from: free frames between sparse anchors. A dense "
            "ControlNet on every frame (templates 14 / 15) holds the source motion instead.\n- "
            "`motion_strength` on the SparseCtrl loader and the ControlNet `strength` trade motion for "
            "fidelity to the pictures.\n- 12 fps, 512 px: AnimateDiff's home ground. Upscale 2K finishes "
            "it.\n- Needs AnimateDiff-Evolved, Advanced-ControlNet, an SD1.5 checkpoint, `v3_sd15_mm.ckpt` "
            "and `v3_sd15_sparsectrl_rgb.ckpt` (models/controlnet).\n- No sound here: for sound, send the "
            "pictures through MiniMax H3 (template 20).", size=(520, 520))
    tl = tl_json(96, scenes=[{**sc, "start": sc["start"] // 2} for sc in TEA_SCENES], camera=[
        {"start": 0, "move": "still", "speed": 1.0, "intensity": 1.0, "ease": "ease_in_out"}], keys=[])
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), duration=8.0, fps=12.0, long_edge=512)
        d = g.add("Difforum_Director", size=(800, 880), camera_mode="2d", look="animatediff_dream", timeline=tl)
        g.link(s, "params", d, "params")
    _pictures(g, d)
    previz(g, d)
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck = g.add("CheckpointLoaderSimple", size=(320, 100), title="SD1.5 checkpoint",
                   ckpt_name="dreamshaper_8.safetensors")
        g.link(ck, "CLIP", d, "clip")
        ng = g.add("CLIPTextEncode", size=(380, 110), title="Negative", text=STORY_NEG)
        g.link(ck, "CLIP", ng, "clip")
    with g.block("3 · Keyframes (SparseCtrl)", C_FILL, col=2):
        lat = g.add("EmptyLatentImage", size=(260, 110), width=512, height=288, batch_size=96)
        g.link(s, "width", lat, "width")
        g.link(s, "height", lat, "height")
        g.link(s, "frames", lat, "batch_size")
        tc = g.add("Difforum_TravelConditioning", size=(320, 110))
        g.link(d, "direction", tc, "direction")
        im = g.add("ACN_SparseCtrlIndexMethodNode", size=(300, 70), indexes="0")
        g.link(d, "indices", im, "indexes")
        sl = g.add("ACN_SparseCtrlLoaderAdvanced", size=(360, 240), sparsectrl_name="v3_sd15_sparsectrl_rgb.ckpt",
                   use_motion=True, motion_strength=1.0, motion_scale=1.0, context_aware="nearest_hint",
                   sparse_hint_mult=1.0, sparse_nonhint_mult=1.0, sparse_mask_mult=1.0)
        g.link(im, "SPARSE_METHOD", sl, "sparse_method")
        rp = g.add("ACN_SparseCtrlRGBPreprocessor", size=(300, 90))
        g.link(d, "keyframes", rp, "image")
        g.link(ck, "VAE", rp, "vae")
        g.link(lat, "LATENT", rp, "latent_size")
        ap = g.add("ACN_AdvancedControlNetApply_v2", size=(320, 170), title="Apply keyframes", strength=1.0,
                   start_percent=0.0, end_percent=0.9)
        g.link(tc, "positive", ap, "positive")
        g.link(ng, "CONDITIONING", ap, "negative")
        g.link(sl, "CONTROL_NET", ap, "control_net")
        g.link(rp, "proc_IMAGE", ap, "image")
        pv = g.add("PreviewImage", size=(420, 260), title="Pictures pinned by the Director")
        g.link(d, "keyframes", pv, "images")
    with g.block(B_AD, C_STYLE, col=3):
        cx = g.add("ADE_StandardUniformContextOptions", size=(340, 220), context_length=16, context_stride=1,
                   context_overlap=6, fuse_method="pyramid", use_on_equal_length=False, start_percent=0.0,
                   guarantee_steps=1)
        ad = g.add("ADE_AnimateDiffLoaderGen1", size=(340, 170), model_name="v3_sd15_mm.ckpt",
                   beta_schedule="autoselect")
        g.link(ck, "MODEL", ad, "model")
        g.link(cx, "CONTEXT_OPTS", ad, "context_options")
    with g.block("3 · Render · AnimateDiff", C_RENDER, col=4):
        ks = g.add("KSampler", size=(300, 260), seed=7, steps=20, cfg=7.0, sampler_name="dpmpp_2m",
                   scheduler="karras", denoise=1.0)
        g.link(ad, "MODEL", ks, "model")
        g.link(ap, "positive", ks, "positive")
        g.link(ap, "negative", ks, "negative")
        g.link(lat, "LATENT", ks, "latent_image")
        dv = g.add("VAEDecode", size=(200, 60))
        g.link(ks, "LATENT", dv, "samples")
        g.link(ck, "VAE", dv, "vae")
    up = upscale(g, (dv, "IMAGE"), col=5)
    output(g, up, col=6, prefix="video/difforum_animatediff_travel", fps_src=(s, "fps"))
    return g



# ---------------------------------------------------------------------------
# 09, 12
# ---------------------------------------------------------------------------

def wf_export():
    g = Graph("09 · Camera to After Effects / Blender (and back)")
    control(g, "## Camera interchange\n\n**Camera Export** writes to `output/difforum/`: a `.jsx` for After "
            "Effects (File > Scripts > Run Script File), a `.py` for Blender (Text Editor > Run) and a "
            "`.json`.\n\n**Camera Import** reads a `.json` from `input/` - from Camera Export or the helper "
            "scripts in `tools/` - so a move blocked in Blender or AE drives the AI shot. Switch **Import** "
            "off until a file is in `input/`.")
    s, img, d = direction_block(g, 120, camera_mode="3d", image_title="Image")
    previz(g, d, init=(img, "IMAGE"))
    with g.block("3 · Export", C_MISC, col=3):
        ex = g.add("Difforum_CameraExport", size=(360, 200))
        g.link(d, "direction", ex, "direction")
        t = g.add("PreviewAny", size=(360, 160), title="Written files")
        g.link(ex, "paths", t, "source")
    with g.block("4 · Import", C_MISC, col=3, row=1):
        im = g.add("Difforum_CameraImport", size=(360, 200))
        g.link(s, "params", im, "params")
        sb = g.add("Difforum_Storyboard", size=(320, 220))
        g.link(img, "IMAGE", sb, "init_image")
        g.link(s, "params", sb, "params")
        g.link(im, "camera", sb, "camera")
        pv = g.add("PreviewImage", size=(520, 320))
        g.link(sb, "sheet", pv, "images")
    return g


def wf_long_shot():
    g = Graph("12 · Long shot with key moments (installations)")
    fps, secs_ = 24, 30
    n = fps * secs_
    tl = tl_json(n, scenes=[
        {"start": 0, "mood": "calm", "prompt": "an empty white gallery, soft daylight, concrete floor"},
        {"start": 6 * fps, "mood": "dream", "prompt": "the walls breathe, ink blooms across the plaster"},
        {"start": 12 * fps, "mood": "build", "prompt": "a forest grows out of the ink, roots on the floor"},
        {"start": 19 * fps, "mood": "climax", "prompt": "the forest burns into light, a nebula fills the room"},
        {"start": 25 * fps, "mood": "resolve", "prompt": "stars settle into an empty white gallery"},
    ], camera=[
        {"start": 0, "move": "zoom_in", "speed": 0.5, "intensity": 0.6, "ease": "ease_in_out"},
        {"start": 6 * fps, "move": "drift", "speed": 0.8, "intensity": 0.8, "ease": "ease_in_out"},
        {"start": 12 * fps, "move": "pan_right", "speed": 0.9, "intensity": 0.8, "ease": "ease_in_out"},
        {"start": 19 * fps, "move": "vortex", "speed": 1.4, "intensity": 1.1, "ease": "ease_in"},
        {"start": 25 * fps, "move": "zoom_out", "speed": 0.5, "intensity": 0.6, "ease": "ease_out"},
    ], keys=[
        {"start": 0, "label": "opening image"},
        {"start": 12 * fps, "label": "the forest"},
        {"start": 25 * fps, "label": "back to the room"},
    ])
    control(g, "## Long shot, key moments\n\nA 30 s shot built for installations: five scenes, five camera "
            "moves and three **Keys** (the pink diamonds on the Director). **Keyframe Images** pins one "
            "picture to each key, and the **Feedback Sampler** travels *through* them, landing on each "
            "picture on cue (`key_pull`, `key_approach`).\n\n1. Switch **Render** off and Queue: the "
            "Animatic shows the 30 s in seconds.\n2. Mouse wheel on the timeline zooms, shift+wheel scrolls; "
            "**Fit** shows it all.\n3. Switch **Render** on. For H3 / LTX, feed Keyframe Images into their "
            "Guides nodes instead.\n\nLook: `disco_diffusion`. Try `flicker_experimental`, `vqgan_clip`.",
            size=(480, 420))
    with g.block(B_DIRECT, C_DIRECT, col=1, row=0):
        s = g.add("Difforum_Setup", size=(320, 300), duration=float(secs_), long_edge=768)
        d = g.add("Difforum_Director", size=(800, 880), camera_mode="2d", look="disco_diffusion", timeline=tl)
        g.link(s, "params", d, "params")
    with g.block("1 · Key images", C_DIRECT, col=1, row=1):
        imgs = [g.add("LoadImage", size=(320, 340), image="example.png", title=t)
                for t in ("Key 1 · opening", "Key 2 · the forest", "Key 3 · back to the room")]
        bt = g.add("BatchImagesNode", size=(260, 120), title="Batch Images (one per key)")
        for i, im in enumerate(imgs):
            g.link(im, "IMAGE", bt, f"images.image{i}")
        ki = g.add("Difforum_KeyframeImages", size=(340, 160))
        g.link(bt, "IMAGE", ki, "images")
        g.link(d, "direction", ki, "direction")
        kinfo = g.add("PreviewAny", size=(340, 140), title="Where the keys land")
        g.link(ki, "info", kinfo, "source")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck, pos, neg = sd_models(g, ckpt="sd_xl_turbo_1.0_fp16.safetensors",
                                 pos_text="painterly, dreamy, rich detail, glowing light")
        g.link(ck, "CLIP", d, "clip")
    previz(g, d, init=(imgs[0], "IMAGE"), keys=(ki,))
    with g.block("3 · Render · Feedback Sampler", C_RENDER, col=3):
        fb = g.add("Difforum_FeedbackSampler", size=(360, 520), steps=4, cfg=1.0,
                   sampler_name="euler_ancestral", scheduler="sgm_uniform", cadence=2, key_pull=0.65,
                   key_approach=24)
        for a_, b_ in (("MODEL", "model"), ("VAE", "vae")):
            g.link(ck, a_, fb, b_)
        g.link(pos, "CONDITIONING", fb, "positive")
        g.link(neg, "CONDITIONING", fb, "negative")
        g.link(imgs[0], "IMAGE", fb, "init_image")
        g.link(d, "direction", fb, "direction")
        g.link(ki, "keyframes", fb, "key_images")
        g.link(ki, "indices", fb, "key_indices")
        st = g.add("Difforum_FlowStabilize", size=(300, 130), strength=0.35)
        g.link(fb, "frames", st, "frames")
        rp = g.add("PreviewAny", size=(300, 200), title="Run report")
        g.link(fb, "report", rp, "source")
    up = upscale(g, (st, "frames"), col=4)
    output(g, up, col=5, prefix="video/difforum_long", fps_src=(s, "fps"))
    return g


def _source_and_depth(g):
    with g.block("1 · Source", C_DIRECT, col=1):
        lv = g.add("LoadVideo", size=(360, 420), file="input.mp4", upload="image")
        gc = g.add("GetVideoComponents", size=(260, 120))
        g.link(lv, "VIDEO", gc, "video")
    with g.block(B_STRUCT, C_FILL, col=2):
        dm = g.add("LoadDA3Model", size=(340, 90), model_name="depth_anything_3_mono_large.safetensors",
                   weight_dtype="default")
        di = g.add("DA3Inference", size=(320, 130), resolution=504, resize_method="upper_bound_resize", mode="mono")
        g.link(dm, "DA3_MODEL", di, "da3_model")
        g.link(gc, "images", di, "image")
        dr = g.add("DA3Render", size=(300, 110), output="depth")
        g.link(di, "da3_geometry", dr, "da3_geometry")
        cm = g.add("Difforum_ControlMaps", size=(360, 420), title="Control Maps (steady depth + light line)",
                   depth_normalize="clip", temporal=0.5, line="xdog", line_detail=0.8, line_softness=1.0,
                   line_strength=0.6, combine_line=0.25)
        g.link(gc, "images", cm, "images")
        g.link(dr, "IMAGE", cm, "depth")
        cp = g.add("PreviewAny", size=(300, 120), title="Control Maps info")
        g.link(cm, "info", cp, "source")
    return gc, (cm, "depth"), (cm, "line"), (cm, "combined")


def _manifest(g, src, prefix):
    with g.block(B_OUTPUT, C_OUT, col=4):
        mf = g.add("Difforum_Manifest", size=(360, 120), filename_prefix=prefix)
        g.link(src[0], src[1], mf, "trigger")


def wf_restyle_zimage(matte=False):
    g = Graph("29 · Restyle footage with a subject matte (Z-Image + Fun ControlNet)" if matte
              else "22 · Restyle with Z-Image Turbo + Fun ControlNet (engine)")
    control(g, "## Z-Image Turbo restyle, structure held per frame\n\nThe **Engine · Fun Control** repaints "
            "every frame with Z-Image Turbo and applies the Fun ControlNet Union (model patch) with that "
            "frame's depth and line map, so `denoise` 0.7-0.9 re-imagines the look and keeps the shapes.\n\n"
            "- Model patch: Z-Image-Turbo-Fun-Controlnet-Union-2.1-2601-8steps (Lite = faster, weaker).\n"
            "- **Control Maps** keep the maps still: one depth range for the clip, smoothed along the "
            "motion, and a soft XDoG pencil line instead of Canny texture.\n"
            "- Strength: depth 0.6 + light line 0.15, end_percent 0.6 (tested: 2-6x less flicker).\n"
            "- Restyle: 8 steps, cfg 1, res_multistep / simple.\n"
            "- `cache_name` = resume: frames are saved as they are made; a re-run skips them.\n"
            "- `ranges`: per-range cadence / seed / denoise (hybrid precise + boil).", size=(480, 360))
    gc, dmap, lmap, _cmb = _source_and_depth(g)
    mk = None
    if matte:
        with g.block("1b · Subject matte", C_FILL, col=1, row=1):
            g.note("## Subject matte\n\nA black / white video, white = subject (the swing, the hand and "
                   "the knife...). Make it with SAM 3.1, or with rembg on any machine: "
                   "`python tools/matte_video.py clip.mp4 matte.mp4`.\n\n"
                   "- Control Maps: full line on the subject, softer depth around it.\n"
                   "- Restyle `mask_feedback` 0.8: the subject carries its own previous frame, so it "
                   "stays on the footage's motion while the background is free to change.",
                   size=(380, 240))
            lv = g.add("LoadVideo", size=(360, 420), title="Subject matte", file="matte.mp4", upload="image")
            mg = g.add("GetVideoComponents", size=(260, 120))
            g.link(lv, "VIDEO", mg, "video")
            mk = g.add("ImageToMask", size=(260, 80), channel="red")
            g.link(mg, "images", mk, "image")
        g.link(mk, "MASK", dmap[0], "mask")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un = g.add("UNETLoader", size=(360, 90), unet_name="z_image_turbo_int8_convrot.safetensors",
                   weight_dtype="default")
        ms = g.add("ModelSamplingAuraFlow", size=(300, 80), shift=3.0)
        g.link(un, "MODEL", ms, "model")
        cl = g.add("CLIPLoader", size=(360, 110), clip_name="qwen_3_4b_fp8_mixed.safetensors", type="lumina2",
                   device="default")
        va = g.add("VAELoader", size=(300, 80), vae_name="ae.safetensors")
        pos = g.add("CLIPTextEncode", size=(380, 160), title="Look / style (positive)",
                    text="a tiny boxer, hand-painted gouache illustration, bold flat colour, paper texture, "
                         "visible brush strokes, natural light")
        g.link(cl, "CLIP", pos, "clip")
        neg = g.add("ConditioningZeroOut", size=(260, 60))
        g.link(pos, "CONDITIONING", neg, "conditioning")
        mp = g.add("ModelPatchLoader", size=(420, 80),
                   name="Z-Image-Turbo-Fun-Controlnet-Union-2.1-2601-8steps.safetensors")
    with g.block(B_RESTYLE, C_STYLE, col=3):
        en = g.add("Difforum_EngineFunControl", size=(360, 260), strength_1=0.6, strength_2=0.15,
                   start_percent=0.0, end_percent=0.6, source_as_inpaint=False)
        g.link(mp, "MODEL_PATCH", en, "model_patch")
        g.link(dmap[0], dmap[1], en, "control_1")
        g.link(lmap[0], lmap[1], en, "control_2")
        rs = g.add("Difforum_Restyle", size=(360, 640), style="clean restyle" if matte else "animatediff boil",
                   denoise=0.8, steps=8, cfg=1.0, sampler_name="res_multistep", scheduler="simple", cadence=3,
                   tween="flow", long_edge=1024, cache_name="zimage_matte" if matte else "zimage_restyle",
                   mask_feedback=0.8 if matte else 0.7)
        if mk:
            g.link(mk, "MASK", rs, "mask")
        g.link(gc, "images", rs, "video")
        g.link(ms, "MODEL", rs, "model")
        g.link(va, "VAE", rs, "vae")
        g.link(pos, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
        g.link(en, "engine", rs, "engine")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    up = upscale(g, (rs, "frames"), col=3)
    output(g, up, col=4, prefix="video/difforum_zimage", audio=(gc, "audio"), fps_src=(gc, "fps"))
    _manifest(g, (rs, "frames"), "video/difforum_zimage")
    return g


def wf_restyle_zimage_matte():
    return wf_restyle_zimage(matte=True)


def wf_restyle_ph3():
    g = Graph("23 · Restyle with P-H3-Image (engine)")
    control(g, "## P-H3-Image restyle\n\nP-H3-Image (Pruna, MiniMax H3 based) is 8-step distilled with no "
            "CFG. The **Engine · P-H3** repaints each frame by starting the distilled schedule part-way, on the "
            "encoded frame: Restyle `denoise` snaps to ~0.93 (4 steps), 0.88 (3), 0.81 (2) or 0.53 (1).\n\n"
            "- The look comes from the prompt; structure from the source frame + feedback (no ControlNet).\n"
            "- Width / height on p-h3-image Conditioning = the Restyle working size (multiple of 32).\n"
            "- euler = calmer; er_sde = more boil.\n"
            "- License: MiniMax H3 Community License (see the model card for regions).", size=(480, 360))
    with g.block("1 · Source", C_DIRECT, col=1):
        lv = g.add("LoadVideo", size=(360, 420), file="input.mp4", upload="image")
        gc = g.add("GetVideoComponents", size=(260, 120))
        g.link(lv, "VIDEO", gc, "video")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un = g.add("UNETLoader", size=(420, 90), unet_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                   weight_dtype="default")
        lo = g.add("LoraLoaderModelOnly", size=(360, 90), lora_name="p-h3-image_lora_bf16.safetensors",
                   strength_model=1.0)
        g.link(un, "MODEL", lo, "model")
        sh = g.add("MiniMaxH3SigmaShift", size=(300, 90), shift_video=1.0, shift_audio=1.0)
        g.link(lo, "MODEL", sh, "model")
        cl = g.add("CLIPLoader", size=(420, 110), clip_name="p-h3-image_text_encoder_int8_convrot.safetensors",
                   type="minimax", device="default")
        va = g.add("VAELoader", size=(360, 80), vae_name="p-h3-image_vae_int8_convrot.safetensors")
        pc = g.add("PH3ImageConditioning", size=(420, 220), title="Look / style (P-H3 prompt)",
                   prompt="Aspect ratio: 9:16\nA tiny boxer as a hand-painted gouache illustration, bold flat "
                          "colour, paper texture, visible brush strokes. No text.", width=576, height=1024)
        g.link(cl, "CLIP", pc, "clip")
        g.link(va, "VAE", pc, "vae")
    with g.block(B_RESTYLE, C_STYLE, col=3):
        en = g.add("Difforum_EnginePH3", size=(360, 160), sampler_name="euler", snap="nearest")
        g.link(pc, "positive", en, "positive")
        rs = g.add("Difforum_Restyle", size=(360, 640), style="animatediff boil", denoise=0.88, steps=8, cfg=1.0,
                   sampler_name="euler", scheduler="simple", cadence=3, tween="flow", long_edge=1024,
                   cache_name="ph3_restyle")
        g.link(gc, "images", rs, "video")
        g.link(sh, "MODEL", rs, "model")
        g.link(va, "VAE", rs, "vae")
        g.link(pc, "positive", rs, "positive")
        g.link(pc, "positive", rs, "negative")
        g.link(en, "engine", rs, "engine")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    up = upscale(g, (rs, "frames"), col=3)
    output(g, up, col=4, prefix="video/difforum_ph3", audio=(gc, "audio"), fps_src=(gc, "fps"))
    _manifest(g, (rs, "frames"), "video/difforum_ph3")
    return g


def wf_restyle_flux1_lora():
    g = Graph("24 · Restyle with Flux.1 dev + style LoRA + ControlNet Union")
    control(g, "## Flux.1 dev restyle with a style LoRA\n\nFlux.1 dev re-paints every frame; the **style "
            "LoRA** carries the look and the **ControlNet Union (depth)** holds the shapes, so `denoise` "
            "0.65-0.8 changes the medium without losing the body.\n\n"
            "- Guidance lives in **FluxGuidance** (3.0-3.5); Restyle `cfg` stays 1.0.\n"
            "- 16 steps x denoise = ~12 steps per frame. Swap the LoRA on Load LoRA; put its trigger words "
            "in the prompt.\n"
            "- `cache_name` = resume; frames are saved as they are made.", size=(480, 360))
    gc, _dmap, _lmap, cmb = _source_and_depth(g)
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        ck = g.add("CheckpointLoaderSimple", size=(360, 100), ckpt_name="flux1-dev-fp8.safetensors")
        lo = g.add("LoraLoader", size=(380, 130), lora_name="flux1-lora-zyd232s_ink_style.safetensors",
                   strength_model=0.9, strength_clip=0.9)
        g.link(ck, "MODEL", lo, "model")
        g.link(ck, "CLIP", lo, "clip")
        pos = g.add("CLIPTextEncode", size=(380, 160), title="Look / style (positive)",
                    text="ink style, a boxer throwing punches, black ink brush strokes on rice paper, "
                         "splashes, loose gestural lines")
        g.link(lo, "CLIP", pos, "clip")
        fg = g.add("FluxGuidance", size=(300, 80), guidance=3.5)
        g.link(pos, "CONDITIONING", fg, "conditioning")
        neg = g.add("ConditioningZeroOut", size=(260, 60))
        g.link(pos, "CONDITIONING", neg, "conditioning")
        cn = g.add("ControlNetLoader", size=(360, 80), control_net_name="Flux1Dev_CNup-FP8.safetensors")
        cu = g.add("SetUnionControlNetType", size=(300, 80), type="depth")
        g.link(cn, "CONTROL_NET", cu, "control_net")
    with g.block(B_RESTYLE, C_STYLE, col=3):
        rs = g.add("Difforum_Restyle", size=(360, 640), style="animatediff boil", denoise=0.75, steps=16, cfg=1.0,
                   sampler_name="euler", scheduler="simple", cadence=3, tween="flow", long_edge=1024, control_strength=0.5,
                   cache_name="flux1_restyle")
        g.link(gc, "images", rs, "video")
        g.link(lo, "MODEL", rs, "model")
        g.link(ck, "VAE", rs, "vae")
        g.link(fg, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
        g.link(cu, "CONTROL_NET", rs, "control_net")
        g.link(cmb[0], cmb[1], rs, "control_image")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    up = upscale(g, (rs, "frames"), col=3)
    output(g, up, col=4, prefix="video/difforum_flux1", audio=(gc, "audio"), fps_src=(gc, "fps"))
    _manifest(g, (rs, "frames"), "video/difforum_flux1")
    return g


def wf_restyle_flux2_klein():
    g = Graph("25 · Restyle with Flux.2 Klein 4B (fast, distilled)")
    control(g, "## Flux.2 Klein 4B restyle\n\nKlein 4B is a 4-step distilled Flux.2: the fastest Flux "
            "for a per-frame loop. No ControlNet here, so the shapes come from the source frame and the "
            "feedback: keep `denoise` 0.5-0.7.\n\n"
            "- Text encoder: Qwen3 4B (CLIPLoader type flux2), VAE: flux2-vae.\n"
            "- 4 steps, cfg 1, euler / simple.\n"
            "- `cache_name` = resume; frames are saved as they are made.", size=(480, 360))
    with g.block("1 · Source", C_DIRECT, col=1):
        lv = g.add("LoadVideo", size=(360, 420), file="input.mp4", upload="image")
        gc = g.add("GetVideoComponents", size=(260, 120))
        g.link(lv, "VIDEO", gc, "video")
    with g.block(B_MODELS, C_MODELS, col=0, row=1):
        un = g.add("UNETLoader", size=(360, 90), unet_name="flux-2-klein-4b-fp8.safetensors", weight_dtype="default")
        cl = g.add("CLIPLoader", size=(360, 110), clip_name="qwen_3_4b_fp8_mixed.safetensors", type="flux2",
                   device="default")
        va = g.add("VAELoader", size=(300, 80), vae_name="flux2-vae.safetensors")
        pos = g.add("CLIPTextEncode", size=(380, 160), title="Look / style (positive)",
                    text="a boxer throwing punches, hand-painted gouache illustration, bold flat colour, "
                         "paper texture, visible brush strokes")
        g.link(cl, "CLIP", pos, "clip")
        neg = g.add("ConditioningZeroOut", size=(260, 60))
        g.link(pos, "CONDITIONING", neg, "conditioning")
    with g.block(B_RESTYLE, C_STYLE, col=3):
        rs = g.add("Difforum_Restyle", size=(360, 640), style="animatediff boil", denoise=0.6, steps=4, cfg=1.0,
                   sampler_name="euler", scheduler="simple", cadence=3, tween="flow", long_edge=1024, cache_name="klein_restyle")
        g.link(gc, "images", rs, "video")
        g.link(un, "MODEL", rs, "model")
        g.link(va, "VAE", rs, "vae")
        g.link(pos, "CONDITIONING", rs, "positive")
        g.link(neg, "CONDITIONING", rs, "negative")
        rp = g.add("PreviewAny", size=(300, 160), title="Restyle report")
        g.link(rs, "report", rp, "source")
    up = upscale(g, (rs, "frames"), col=3)
    output(g, up, col=4, prefix="video/difforum_klein", audio=(gc, "audio"), fps_src=(gc, "fps"))
    _manifest(g, (rs, "frames"), "video/difforum_klein")
    return g


WORKFLOWS = {
    "01_storyboard_no_model.json": wf_storyboard,
    "02_feedback_sdxl.json": wf_feedback_2d,
    "03_parallax_3d_depth.json": wf_parallax,
    "04_audio_reactive.json": wf_audio,
    "05_live_turbo.json": wf_live,
    "06_seamless_loop.json": wf_loop,
    "07_ltx_guides.json": wf_ltx,
    "08_h3_first_last_frame.json": wf_h3,
    "09_camera_to_ae_blender.json": wf_export,
    "10_h3_multikeyframe_guides.json": wf_h3_guides,
    "11_h3_deforum_look.json": wf_h3_deforum,
    "12_long_shot_keys.json": wf_long_shot,
    "13_restyle_any_video.json": wf_restyle_video,
    "14_animatediff_on_video.json": wf_animatediff_video,
    "15_animatediff_lcm_fast.json": lambda: wf_animatediff_video(lcm=True),
    "16_h3_keyframe_assets.json": wf_h3_assets,
    "17_story_three_shots_h3.json": wf_story_h3,
    "18_story_living_photograph.json": wf_story_parallax,
    "19_story_painted.json": wf_story_painted,
    "20_director_pictures_h3_sound.json": wf_director_pictures_h3,
    "21_animatediff_travel_pictures.json": wf_animatediff_travel,
    "22_restyle_zimage_fun_control.json": wf_restyle_zimage,
    "23_restyle_p_h3_image.json": wf_restyle_ph3,
    "24_restyle_flux1_lora.json": wf_restyle_flux1_lora,
    "25_restyle_flux2_klein.json": wf_restyle_flux2_klein,
    "26_feedback_zimage.json": lambda: wf_feedback_modern("zimage"),
    "27_feedback_flux1_lora.json": lambda: wf_feedback_modern("flux"),
    "28_restyle_blender_guide.json": wf_restyle_blender_guide,
    "29_restyle_footage_matte.json": wf_restyle_zimage_matte,
}


def main(check=False):
    OUT.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, fn in WORKFLOWS.items():
        text = json.dumps(fn().json(), indent=1, ensure_ascii=False) + "\n"
        path = OUT / name
        if check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8")
            print("wrote", path.relative_to(PACK))
    if check and stale:
        print("stale workflows:", ", ".join(stale))
        sys.exit(1)


if __name__ == "__main__":
    main(check="--check" in sys.argv)
