"""Difforum guide scene: a tunnel that opens into a labyrinth, an impossible crane, and a
light line that writes words in 3D space. Blender 5.x.

In Blender: open a NEW empty file, Text Editor > Open this file > Run Script. It builds the
scene (it starts from a clean file) and saves it; it renders only when run headless.
Headless:   blender -b -P difforum_guide_scene.py      (or python3 with the bpy module)

Settings (environment variables): DIFFORUM_OUT (folder), DIFFORUM_WORDS ("LATENT|PROCESS"),
DIFFORUM_W / DIFFORUM_H (768 x 432), DIFFORUM_SAMPLES (8), DIFFORUM_RENDER (1 headless).

Outputs: the .blend, `*_difforum_camera.json` (load with Difforum · Camera Import) and three
guide sequences: guide_clay (grey render, the restyle source), guide_mist (exact depth) and
guide_line (mask of the line and the words). Turn them into clay / depth / line .mp4 and load
them in template 28.
"""
import json
import math
import os
import random
import sys

import bpy
import bmesh  # after bpy: the bpy module provides it
from mathutils import Vector

OUT = os.environ.get("DIFFORUM_OUT", bpy.path.abspath("//") or os.path.join(os.path.expanduser("~"), "difforum_guide"))
WORDS = os.environ.get("DIFFORUM_WORDS", "LATENT|PROCESS").split("|")
FPS, SECONDS = 24, 10
N = FPS * SECONDS                     # 240 frames
W, H = int(os.environ.get("DIFFORUM_W", 768)), int(os.environ.get("DIFFORUM_H", 432))
RENDER = os.environ.get("DIFFORUM_RENDER", "1" if bpy.app.background else "0") == "1"
random.seed(7)

# --------------------------------------------------------------------------- reset
if bpy.app.background:
    bpy.ops.wm.read_factory_settings(use_empty=True)
else:                                   # in the UI: clear the current file instead of reloading
    for block in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.cameras,
                  bpy.data.lights, bpy.data.materials):
        for item in list(block):
            block.remove(item)
    for c in list(bpy.context.scene.collection.children):
        bpy.data.collections.remove(c)
scn = bpy.context.scene
scn.name = "DIFFORUM_TUNNEL_MAZE"
scn.render.fps = FPS
scn.frame_start, scn.frame_end = 1, N
scn.render.resolution_x, scn.render.resolution_y = W, H
scn.unit_settings.system = "METRIC"


def link(obj, coll=None):
    (coll or scn.collection).objects.link(obj)
    return obj


def collection(name):
    c = bpy.data.collections.new(name)
    scn.collection.children.link(c)
    return c


def mat(name, color, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = 0.8
    if emit:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emit
    return m


CLAY = mat("clay", (0.62, 0.60, 0.57))
CLAY_DARK = mat("clay_dark", (0.35, 0.34, 0.33))
GLOW = mat("line_glow", (1.0, 0.72, 0.30), emit=12.0)

# --------------------------------------------------------------------------- tunnel
# An S-curve tube from y=-30 to y=0, then the maze starts at y=0.
C_TUN = collection("TUNNEL")
tun_pts = [(0, -30, 1.6), (3, -22, 1.6), (-3, -12, 1.6), (0, -4, 1.6), (0, 0, 1.6)]
cu = bpy.data.curves.new("tunnel_path", "CURVE")
cu.dimensions = "3D"
sp = cu.splines.new("BEZIER")
sp.bezier_points.add(len(tun_pts) - 1)
for bp, p in zip(sp.bezier_points, tun_pts):
    bp.co = p
    bp.handle_left_type = bp.handle_right_type = "AUTO"
tun_path = link(bpy.data.objects.new("tunnel_path", cu), C_TUN)

# tube shell: a curve with a bevel radius, normals flipped so it reads from inside
shell_cu = cu.copy()
shell_cu.name = "tunnel_shell"
shell_cu.bevel_depth = 2.4
shell_cu.bevel_resolution = 6
shell_cu.use_fill_caps = False
shell = link(bpy.data.objects.new("tunnel_shell", shell_cu), C_TUN)
shell.data.materials.append(CLAY_DARK)

# ribs every ~1.6 m: torus rings along the path give strong parallax for depth/flow
dg = bpy.context.evaluated_depsgraph_get()
tp_eval = tun_path.evaluated_get(dg)
mesh_path = tp_eval.to_mesh()
verts = [tun_path.matrix_world @ v.co for v in mesh_path.vertices]
tp_eval.to_mesh_clear()
acc, ribs, last = 0.0, [], verts[0]
for i in range(1, len(verts)):
    acc += (verts[i] - last).length
    last = verts[i]
    if acc >= 1.6:
        acc = 0.0
        d = (verts[min(i + 1, len(verts) - 1)] - verts[i - 1]).normalized()
        ribs.append((verts[i].copy(), d))
for k, (p, d) in enumerate(ribs):
    bpy.ops.mesh.primitive_torus_add(major_radius=2.25, minor_radius=0.12, location=p,
                                     major_segments=32, minor_segments=8)
    r = bpy.context.active_object
    r.name = f"rib_{k:02d}"
    r.rotation_mode = "QUATERNION"
    r.rotation_quaternion = d.to_track_quat("Z", "Y")
    r.data.materials.append(CLAY)
    for c in r.users_collection:
        c.objects.unlink(r)
    C_TUN.objects.link(r)

# --------------------------------------------------------------------------- labyrinth
# A 12x12 maze (depth-first), cells of 3 m, walls 3.2 m tall, entrance on the tunnel axis.
C_MAZE = collection("LABYRINTH")
CELLS, CELL, WALL_H, WALL_T = 12, 3.0, 3.2, 0.35
x0, y0 = -(CELLS // 2 + 0.5) * CELL, 0.0          # entrance cell centred on x = 0
walls = {(c, r, d): True for c in range(CELLS) for r in range(CELLS) for d in "NESW"}
seen, stack = {(CELLS // 2, 0)}, [(CELLS // 2, 0)]
step = {"N": (0, 1), "S": (0, -1), "E": (1, 0), "W": (-1, 0)}
opp = {"N": "S", "S": "N", "E": "W", "W": "E"}
while stack:
    c, r = stack[-1]
    nb = [(d, c + dx, r + dy) for d, (dx, dy) in step.items()
          if 0 <= c + dx < CELLS and 0 <= r + dy < CELLS and (c + dx, r + dy) not in seen]
    if not nb:
        stack.pop()
        continue
    d, nc, nr = random.choice(nb)
    walls[(c, r, d)] = walls[(nc, nr, opp[d])] = False
    seen.add((nc, nr))
    stack.append((nc, nr))
walls[(CELLS // 2, 0, "S")] = False                  # entrance from the tunnel
for r in range(3):                                   # a straight corridor for the crane to rise from
    walls[(CELLS // 2, r, "N")] = walls[(CELLS // 2, r + 1, "S")] = False

bm_verts, bm_faces = [], []


def box(cx, cy, sx, sy, sz):
    b = len(bm_verts)
    for z in (0, sz):
        for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            bm_verts.append((cx + x * sx / 2, cy + y * sy / 2, z))
    bm_faces.extend([(b, b + 1, b + 2, b + 3), (b + 4, b + 7, b + 6, b + 5), (b, b + 4, b + 5, b + 1),
                     (b + 1, b + 5, b + 6, b + 2), (b + 2, b + 6, b + 7, b + 3), (b + 3, b + 7, b + 4, b)])


for (c, r, d), on in walls.items():
    if not on:
        continue
    cx, cy = x0 + (c + 0.5) * CELL, y0 + (r + 0.5) * CELL
    if d in "NS" and (d == "N" or r == 0):
        box(cx, cy + (CELL / 2 if d == "N" else -CELL / 2), CELL + WALL_T, WALL_T, WALL_H)
    if d in "EW" and (d == "E" or c == 0):
        box(cx + (CELL / 2 if d == "E" else -CELL / 2), cy, WALL_T, CELL + WALL_T, WALL_H)
mm = bpy.data.meshes.new("maze_walls")
mm.from_pydata(bm_verts, [], bm_faces)
_bm = bmesh.new()
_bm.from_mesh(mm)
bmesh.ops.recalc_face_normals(_bm, faces=_bm.faces)
_bm.to_mesh(mm)
_bm.free()
maze = link(bpy.data.objects.new("maze_walls", mm), C_MAZE)
maze.data.materials.append(CLAY)
bpy.ops.mesh.primitive_plane_add(size=1, location=(0, CELLS * CELL / 2, 0))
floor = bpy.context.active_object
floor.name = "ground"
floor.scale = (400, 400, 1)
floor.data.materials.append(CLAY_DARK)

# --------------------------------------------------------------------------- camera
# Impossible crane: through the tunnel at walking height, out into the first corridor,
# then straight up 45 m while tilting from horizon to zenith and rolling half a turn.
C_CAM = collection("CAMERA")
cam_data = bpy.data.cameras.new("DifforumCam")
cam_data.lens = 24
cam_data.clip_end = 500
cam = link(bpy.data.objects.new("DifforumCam", cam_data), C_CAM)
scn.camera = cam
cam.rotation_mode = "XYZ"
maze_c = Vector((x0 + CELLS * CELL / 2, CELLS * CELL / 2, 0))

# 1) Through the tunnel the camera rides the tunnel's own centre line (sampled from the curve),
#    looking along it, so it never touches the walls. 2) It carries on straight down the first
#    corridor. 3) Then the crane: straight up 45 m, tilting to the zenith and rolling half a turn.
TUNNEL_END = 132
seg = [0.0]
for a, b in zip(verts[:-1], verts[1:]):
    seg.append(seg[-1] + (b - a).length)
total = seg[-1]


def on_path(t):
    """Point and tangent at arc length t along the tunnel centre line."""
    t = max(0.0, min(total, t))
    k = max(1, next((n for n, v in enumerate(seg) if v >= t), len(seg) - 1))
    a, b = verts[k - 1], verts[k]
    u = 0.0 if seg[k] == seg[k - 1] else (t - seg[k - 1]) / (seg[k] - seg[k - 1])
    return a.lerp(b, u), (b - a).normalized()


def key(f, loc, rot, lens):
    cam.location = loc
    cam.rotation_euler = [math.radians(a) for a in rot]
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)
    cam_data.lens = lens
    cam_data.keyframe_insert("lens", frame=f)


prev_yaw = 0.0
for f in range(1, TUNNEL_END + 1, 2):
    x = (f - 1) / (TUNNEL_END - 1)
    ease = x * x * (3 - 2 * x) * 0.35 + x * 0.65          # gentle start, steady glide
    p, _ = on_path(ease * total)
    ahead, _ = on_path(ease * total + 5.0)                 # look at a point 5 m down the tunnel
    d = ahead - p
    yaw = math.degrees(math.atan2(-d.x, d.y)) if d.length > 1e-3 else prev_yaw
    prev_yaw = yaw
    key(f, (p.x, p.y, 1.6), (90, 0, yaw), 24 - 2 * x)
keys = [
    (140, (0, 2.0, 1.6), (89, 0, 0), 22),           # out of the tunnel, into the straight corridor
    (165, (0, 8.0, 2.6), (72, 0, 0), 20),           # crane starts: rise + tilt down
    (205, (0, 14, 24), (25, 0, 90), 28),            # half way: tilting, rolling
    (240, (maze_c.x, maze_c.y, 46), (0, 0, 180), 32),  # zenith over the maze centre
]
for f, loc, rot, lens in keys:
    key(f, loc, rot, lens)

# --------------------------------------------------------------------------- line + words
# A glowing line runs ahead of the camera through the tunnel (write-on along the path),
# then the words write themselves on the maze floor, one after the other, and dissolve.
C_LINE = collection("LINE_AND_WORDS")
line_cu = cu.copy()
line_cu.name = "guide_line"
line_cu.bevel_depth = 0.045
line_cu.bevel_factor_mapping_end = "SPLINE"
line = link(bpy.data.objects.new("guide_line", line_cu), C_LINE)
line.location.z = -0.9                     # runs along the tunnel floor
line.data.materials.append(GLOW)
line_cu.bevel_factor_mapping_start = "SPLINE"
# the head runs ahead of the camera, the tail follows just under it
line_cu.bevel_factor_end = 0.15
line_cu.keyframe_insert("bevel_factor_end", frame=1)
line_cu.bevel_factor_end = 1.0
line_cu.keyframe_insert("bevel_factor_end", frame=100)
line_cu.bevel_factor_start = 0.0
line_cu.keyframe_insert("bevel_factor_start", frame=1)
line_cu.bevel_factor_start = 1.0
line_cu.keyframe_insert("bevel_factor_start", frame=150)

word_objs = []
spans = [(178, 198, 210), (211, 234, 240)]  # one word at a time, centred  # (write starts, written by, dissolve done)
for i, word in enumerate(WORDS[:2]):
    td = bpy.data.curves.new(f"word_{i}_text", "FONT")
    td.body = word
    td.align_x, td.align_y = "CENTER", "CENTER"
    # the first word is written where the crane is looking mid-rise, the second at the zenith
    width = (14.0 if i == 0 else 30.0) * min(1.0, W / H * 0.85 + 0.15)   # narrower for 9:16
    td.size = min(7.0, width / (0.62 * max(len(word), 1)))
    tobj = link(bpy.data.objects.new(f"word_{i}_text", td), C_LINE)
    tobj.location = ((-8.5, 16.5, WALL_H + 0.4) if i == 0 else (maze_c.x, maze_c.y, WALL_H + 0.45))
    # each word faces the camera's heading while it is written (the crane rolls half a turn)
    tobj.rotation_euler = (0, 0, math.radians(62 if i == 0 else 180))
    # text -> curve outlines, so the strokes can be written on like the line
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    bpy.context.view_layer.objects.active = tobj
    tobj.select_set(True)
    bpy.ops.object.convert(target="CURVE")
    wc = tobj.data
    wc.fill_mode = "NONE" if hasattr(wc, "fill_mode") else None
    wc.bevel_depth = 0.09
    wc.extrude = 0.0
    wc.bevel_factor_mapping_end = "SPLINE"
    wc.bevel_factor_mapping_start = "SPLINE"
    for spl in wc.splines:                  # open the outlines so the strokes can write on
        spl.use_cyclic_u = False
    tobj.data.materials.append(GLOW)
    s0, s1, s2 = spans[i]
    wc.bevel_factor_end = 0.0
    wc.keyframe_insert("bevel_factor_end", frame=s0)
    wc.bevel_factor_end = 1.0
    wc.keyframe_insert("bevel_factor_end", frame=s1)
    if i == 0:                                   # the first word dissolves as the second writes
        wc.bevel_factor_start = 0.0
        wc.keyframe_insert("bevel_factor_start", frame=s1 + 4)
        wc.bevel_factor_start = 1.0
        wc.keyframe_insert("bevel_factor_start", frame=s2)
    word_objs.append(tobj)

# --------------------------------------------------------------------------- light, world
world = bpy.data.worlds.new("world")
scn.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.20, 0.22, 0.26, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 3.0
sun_o = link(bpy.data.objects.new("sun", sun))
sun_o.rotation_euler = (math.radians(50), 0, math.radians(30))
for k, (p, d) in enumerate(ribs[::4]):        # soft lamps along the tunnel
    pl = bpy.data.lights.new(f"tunnel_lamp_{k}", "POINT")
    pl.energy = 120
    link(bpy.data.objects.new(f"tunnel_lamp_{k}", pl), C_TUN).location = p + Vector((0, 0, 1.2))
world.mist_settings.start = 1.0
world.mist_settings.depth = 60.0

for o in [line] + word_objs:
    o.pass_index = 1
vl = scn.view_layers[0]
vl.use_pass_mist = True
vl.use_pass_object_index = True
world.mist_settings.start = 0.5
world.mist_settings.depth = 90.0

# --------------------------------------------------------------------------- save + camera json
os.makedirs(OUT, exist_ok=True)
blend = os.path.join(OUT, "DIFFORUM_TUNNEL_MAZE.blend")
bpy.ops.wm.save_as_mainfile(filepath=blend)

frames = []
for f in range(scn.frame_start, scn.frame_end + 1):
    scn.frame_set(f)
    d = cam.data
    focal_px = d.lens / d.sensor_width * W
    frames.append({"f": f - 1, "matrix": [list(r) for r in cam.matrix_world], "focal_px": focal_px})
with open(os.path.join(OUT, "DIFFORUM_TUNNEL_MAZE_difforum_camera.json"), "w") as fh:
    json.dump({"schema": "difforum.camera/1", "convention": "blender", "unit_scale": 0.1,
               "fps": FPS, "width": W, "height": H, "frames": frames}, fh)
print("saved", blend, "camera frames", len(frames))

if not RENDER:
    sys.exit(0)

# --------------------------------------------------------------------------- guide renders
# Cycles CPU, low samples: these are guides, not finals.
scn.render.engine = "CYCLES"
scn.cycles.device = "CPU"
scn.cycles.samples = int(os.environ.get("DIFFORUM_SAMPLES", 8))
scn.cycles.use_denoising = True
scn.cycles.max_bounces = 2
scn.render.image_settings.media_type = "IMAGE"
scn.render.image_settings.file_format = "PNG"
# compositor: raw mist (depth guide) and the line/word mask, 16-bit, one file per frame
ng = bpy.data.node_groups.new("difforum_guides", "CompositorNodeTree")
scn.compositing_node_group = ng
scn.render.use_compositing = True
rl = ng.nodes.new("CompositorNodeRLayers")
for name, sock in (("mist", "Mist"), ("line", "Object Index")):
    fo = ng.nodes.new("CompositorNodeOutputFile")
    fo.directory = os.path.join(OUT, f"guide_{name}") + "/"
    fo.file_name = f"{name}_"
    fo.format.media_type = "IMAGE"
    fo.format.file_format = "PNG"
    fo.format.color_mode = "BW"
    fo.format.color_depth = "16"
    fo.file_output_items.new("FLOAT", name)
    ng.links.new(rl.outputs[sock], fo.inputs[name])
scn.render.filepath = os.path.join(OUT, "guide_clay", "clay_")
only = [int(x) for x in os.environ.get("DIFFORUM_FRAMES", "").split(",") if x]
if only:
    for f in only:
        scn.frame_set(f)
        scn.render.filepath = os.path.join(OUT, "guide_clay", f"clay_{f:04d}")
        bpy.ops.render.render(write_still=True)
else:
    rng = os.environ.get("DIFFORUM_RANGE", "")          # e.g. "170-215" re-renders part of the shot
    if rng:
        scn.frame_start, scn.frame_end = (int(x) for x in rng.split("-"))
    bpy.ops.render.render(animation=True)
    scn.frame_start, scn.frame_end = 1, N
bpy.ops.wm.save_as_mainfile(filepath=blend)
print("rendered")
