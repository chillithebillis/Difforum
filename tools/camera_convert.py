"""Convert a camera between tools, outside ComfyUI.

    python tools/camera_convert.py scene_difforum_camera.json            # -> .jsx for After Effects
    python tools/camera_convert.py scene_difforum_camera.json --blender  # -> .py for Blender

Reads any camera JSON that Difforum · Camera Import reads (Difforum, the Blender exporter in
tools/blender, the After Effects exporter in tools/aftereffects) and writes the same move as an
After Effects script (File > Scripts > Run Script File: a 3D camera in a new comp) or a Blender
script. Use it to bring a camera flown in Blender into After Effects, add type, lines and
elements there in 3D, and render them as extra guides.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent.parent
if "difforum" not in sys.modules:
    spec = importlib.util.spec_from_file_location("difforum", PACK / "__init__.py",
                                                  submodule_search_locations=[str(PACK)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["difforum"] = pkg
    try:
        spec.loader.exec_module(pkg)
    except Exception:          # node registration needs ComfyUI; core modules do not
        pass

from difforum.core import export as X  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("camera_json")
    ap.add_argument("--blender", action="store_true", help="write a Blender .py instead of an AE .jsx")
    ap.add_argument("--name", default="Difforum Camera")
    a = ap.parse_args()
    data = json.loads(Path(a.camera_json).read_text(encoding="utf-8"))
    c2w, focals, w, h, fps = X.from_json(data)
    cam = X.world_to_camera_track(c2w, focals, w, mode="3d")
    src = Path(a.camera_json)
    if a.blender:
        out = src.with_suffix(".blender.py")
        out.write_text(X.to_blender_script(cam, w, h, fps, name=a.name.replace(" ", "")), encoding="utf-8")
    else:
        out = src.with_suffix(".jsx")
        out.write_text(X.to_ae_jsx(cam, w, h, fps, name=a.name), encoding="utf-8")
    print(f"{len(c2w)} frames, {w}x{h} @ {fps:g} fps -> {out}")


if __name__ == "__main__":
    main()
