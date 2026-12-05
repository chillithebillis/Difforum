"""Difforum v1 nodes."""

from __future__ import annotations

from . import bridges, controlmaps, curves, direction, engines, export, finish, manifest, orchestrate, post, render, setup

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

for _m in (setup, direction, orchestrate, curves, render, controlmaps, engines, bridges, export, post, finish, manifest):
    NODE_CLASS_MAPPINGS.update(_m.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_m.NODE_DISPLAY_NAME_MAPPINGS)

from .tooltips import apply as _apply_tooltips  # noqa: E402

_apply_tooltips(NODE_CLASS_MAPPINGS)
