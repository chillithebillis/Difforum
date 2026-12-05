"""Manifest: write <piece>.models.json next to the outputs.

Reads the queued workflow (hidden PROMPT) and records every model, LoRA,
ControlNet, model patch, upscaler and the Difforum render settings, so a
piece can be rebuilt and credited later. Wire anything (e.g. the frames) into
`trigger` so it runs after the render."""

from __future__ import annotations

import datetime
import json
import os

from ._common import CAT_POST

_MODEL_KEYS = {
    "ckpt_name": "checkpoint", "unet_name": "diffusion_model", "lora_name": "loras",
    "control_net_name": "controlnet", "vae_name": "vae", "clip_name": "text_encoder",
    "clip_name1": "text_encoder", "clip_name2": "text_encoder", "model_name": "other_models",
}
_RENDER_NODES = ("Difforum_Restyle", "Difforum_FeedbackSampler", "Difforum_EnginePH3",
                 "Difforum_EngineFunControl", "Difforum_Upscale", "Difforum_Setup")


def build_manifest(prompt: dict, piece: str) -> dict:
    m: dict = {"piece": piece, "saved": datetime.datetime.now().isoformat(timespec="seconds"),
               "checkpoint": [], "diffusion_model": [], "loras": [], "controlnet": [],
               "model_patch": [], "vae": [], "text_encoder": [], "other_models": [],
               "render": {}, "prompts": [], "inputs": []}
    for nid, node in (prompt or {}).items():
        ct = node.get("class_type", "")
        ins = node.get("inputs", {}) or {}
        for k, v in ins.items():
            if isinstance(v, list):
                continue
            if k in _MODEL_KEYS and isinstance(v, str):
                bucket = _MODEL_KEYS[k]
                if bucket == "loras":
                    m["loras"].append({"file": v, "strength": ins.get("strength_model", ins.get("strength"))})
                elif v not in m[bucket]:
                    m[bucket].append(v)
            if ct == "ModelPatchLoader" and k == "name":
                m["model_patch"].append(v)
            if k in ("text", "prompt", "value") and isinstance(v, str) and len(v) > 12:
                m["prompts"].append(v[:1200])
            if ct in ("LoadImage", "LoadVideo", "VHS_LoadVideo") and k in ("image", "file", "video"):
                m["inputs"].append(v)
        if ct in _RENDER_NODES:
            m["render"][f"{ct}#{nid}"] = {k: v for k, v in ins.items() if not isinstance(v, list)}
    return m


class DifforumManifest:
    """Save <piece>.models.json (models, LoRAs, ControlNets, render settings, prompts)."""

    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "filename_prefix": ("STRING", {"default": "SUTTAM/DIFFORUM/WORKS/PIECE/PIECE",
                                    "tooltip": "Same prefix as the Save Video node; .models.json is added."}),
            },
            "optional": {"trigger": ("*", {"tooltip": "Any output, so this runs after the render."})},
            "hidden": {"prompt": "PROMPT"},
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types=None, **_kw):
        return True

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("manifest",)
    OUTPUT_NODE = True
    FUNCTION = "save"
    CATEGORY = CAT_POST

    def save(self, filename_prefix, trigger=None, prompt=None):
        piece = os.path.basename(filename_prefix.rstrip("/")) or "piece"
        m = build_manifest(prompt or {}, piece)
        text = json.dumps(m, indent=2, ensure_ascii=False)
        try:
            import folder_paths
            base = folder_paths.get_output_directory()
        except Exception:
            base = os.getcwd()
        path = os.path.join(base, filename_prefix + ".models.json")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return {"ui": {"text": [text]}, "result": (text,)}


NODE_CLASS_MAPPINGS = {"Difforum_Manifest": DifforumManifest}
NODE_DISPLAY_NAME_MAPPINGS = {"Difforum_Manifest": "Difforum · Manifest (models.json)"}
