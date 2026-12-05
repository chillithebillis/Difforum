"""Frame cache for long renders: every painted frame is written as it is made,
so a render that stops (crash, interrupt, credits) resumes where it stopped.

Layout: <dir>/settings.json (hash of what shapes the pixels) and
<dir>/frame_000123.png. A different hash starts a fresh sub-folder, so a
changed setting never mixes with old frames."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import torch


def settings_hash(settings: dict) -> str:
    blob = json.dumps(settings, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


class FrameCache:
    def __init__(self, root: str, settings: dict):
        self.key = settings_hash(settings)
        self.dir = os.path.join(root, self.key)
        os.makedirs(self.dir, exist_ok=True)
        meta = os.path.join(self.dir, "settings.json")
        if not os.path.exists(meta):
            with open(meta, "w") as fh:
                json.dump(settings, fh, indent=1, sort_keys=True, default=str)

    def path(self, f: int) -> str:
        return os.path.join(self.dir, f"frame_{f:06d}.png")

    def has(self, f: int) -> bool:
        return os.path.exists(self.path(f))

    def done(self) -> int:
        return sum(1 for n in os.listdir(self.dir) if n.startswith("frame_") and n.endswith(".png"))

    def load(self, f: int) -> torch.Tensor:
        from PIL import Image
        arr = np.asarray(Image.open(self.path(f)).convert("RGB"), dtype=np.float32) / 255.0
        return torch.from_numpy(arr).unsqueeze(0)

    def save(self, f: int, img: torch.Tensor) -> None:
        from PIL import Image
        arr = (img[0, ..., :3].clamp(0, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        tmp = self.path(f) + ".tmp"
        Image.fromarray(arr).save(tmp, format="PNG", compress_level=1)
        os.replace(tmp, self.path(f))           # atomic: no half-written frames


def resolve_dir(name: str) -> str | None:
    """'' = off. A bare name goes under ComfyUI's output folder."""
    name = (name or "").strip()
    if not name:
        return None
    if os.path.isabs(name):
        return name
    try:
        import folder_paths
        base = folder_paths.get_output_directory()
    except Exception:
        base = os.getcwd()
    return os.path.join(base, "difforum_cache", name)
