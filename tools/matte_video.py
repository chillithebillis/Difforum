"""Subject matte for any clip, on any machine (CPU is fine): white = subject.

    pip install "rembg[cpu]"
    python tools/matte_video.py clip.mp4 matte.mp4 [--model isnet-general-use] [--smooth 0.4]

Feeds template 29 (Control Maps `mask` + Restyle `mask`). `isnet-general-use` finds the salient
objects (a swing and its chains, hands with a knife and a pan); `u2net_human_seg` keeps only
people. `--smooth` blends each matte with the previous one so the edge does not chatter.
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--model", default="isnet-general-use")
    ap.add_argument("--smooth", type=float, default=0.4)
    ap.add_argument("--fps", default="")
    a = ap.parse_args()
    from rembg import new_session, remove

    tmp = tempfile.mkdtemp(prefix="matte_")
    vf = ["-vf", f"fps={a.fps}"] if a.fps else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.src, *vf, os.path.join(tmp, "s_%05d.png")], check=True)
    rate = a.fps or subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
         "-of", "csv=p=0", a.src], capture_output=True, text=True, check=True).stdout.strip()
    session = new_session(a.model)
    prev = None
    frames = sorted(f for f in os.listdir(tmp) if f.startswith("s_"))
    for i, f in enumerate(frames):
        m = np.asarray(remove(Image.open(os.path.join(tmp, f)).convert("RGB"), session=session,
                              only_mask=True), dtype=np.float32) / 255.0
        if prev is not None:
            m = (1 - a.smooth) * m + a.smooth * prev
        prev = m
        Image.fromarray((np.clip(m, 0, 1) * 255).astype(np.uint8)).save(os.path.join(tmp, f"m_{i + 1:05d}.png"))
        print(f"\r{i + 1}/{len(frames)}", end="", flush=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", rate, "-i", os.path.join(tmp, "m_%05d.png"),
                    "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", a.out], check=True)
    print(f"\n{len(frames)} frames -> {a.out}")


if __name__ == "__main__":
    main()
