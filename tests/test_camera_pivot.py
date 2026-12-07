"""Orbit and crane turn around the subject; dolly zoom holds its size; tilts and rise point the
right way. Checked through the exporter, which is what After Effects and Blender receive."""
import json

import numpy as np
import pytest

from difforum.core.camera import build_camera
from difforum.core.direction import build_direction
from difforum.core.export import camera_track_to_world, reference_z

W, H, N = 1024, 576, 96


def _last(move):
    tl = {"version": 2, "scenes": [{"start": 0, "mood": "build", "prompt": "x"}],
          "camera": [{"start": 0, "move": move, "speed": 1, "intensity": 1, "lens": 40, "ease": "linear"}]}
    d = build_direction(json.dumps(tl), N, 24, "3d", width=W, height=H)
    sch = {k: list(v) for k, v in d.axes.items()}
    sch["fov"] = list(d.lens)
    c2w, fl = camera_track_to_world(build_camera(sch, N, "3d"), W, H)
    m = np.array(c2w[-1])
    zr = reference_z()
    p = np.linalg.inv(m) @ np.array([0.0, 0.0, zr, 1.0])
    subject = (fl[-1] * p[0] / p[2], fl[-1] * p[1] / p[2])
    size = (fl[-1] / p[2]) / (fl[0] / zr)
    return m[:3, 3], m[:3, 2], subject, size


@pytest.mark.parametrize("move,side", [("orbit_right", 1), ("orbit_left", -1)])
def test_orbit_circles_the_subject(move, side):
    pos, fwd, subject, size = _last(move)
    assert np.sign(pos[0]) == side and abs(pos[0]) > 10       # travelled sideways
    assert abs(subject[0]) < 2 and abs(subject[1]) < 2         # subject stays centred
    assert size == pytest.approx(1.0, abs=0.02)


def test_crane_rises_and_looks_down():
    pos, fwd, subject, _ = _last("crane_up")
    assert pos[1] < -10 and fwd[1] > 0.2                       # OpenCV: -y is up
    assert abs(subject[1]) < 80


def test_dolly_zoom_holds_subject_size_and_widens():
    pos, _, subject, size = _last("dolly_zoom")
    assert pos[2] > 10
    assert size == pytest.approx(1.0, abs=0.02)


def test_tilt_and_rise_directions():
    assert _last("tilt_up")[1][1] < 0 and _last("tilt_down")[1][1] > 0
    assert _last("rise")[0][1] < 0
