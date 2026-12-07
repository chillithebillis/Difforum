# Bridges: video models and camera interchange

Difforum stays the director (camera, timing, prompts) and the video model does
the temporally coherent rendering. The bridges output plain `IMAGE`, `MASK`,
`INT` and `STRING` values, and the LTX bridge calls ComfyUI's own core
`LTXVAddGuide`, so none of them depend on another pack's internals.

## The building blocks

| Node | What it gives you |
|---|---|
| **Guide Frames** | One anchor image carried along the Director's camera path. Revealed areas are filled with neutral gray and marked in a mask (`1 = generate` is the convention VACE / LTX / H3 use). Works in 3D with a depth map. |
| **Keyframes** | Picks keyframes from *any* frame batch (Guide Frames, a Storyboard, a Feedback render) on a model's grid. Outputs the keyframes, their indices, a full-length sparse batch, the first and last frame, and the snapped length. |
| **Fill Reveal (AI)** | Inpaints the masked (revealed) area of the frames a video model will see, with any image model; known pixels stay untouched. |
| **Camera → Prompt** | The camera in words, for prompt-driven models. It uses the Director's blocks when present; otherwise it reads any camera track and names the moves. |

What to feed Keyframes:

- **Guide Frames**: exact geometry, gray where the camera reveals new area. Best
  for moves that stay inside the frame (push-in, orbit, spiral).
- **Feedback render**: every frame is a finished image, revealed areas included.
  Best for pans and long travels.
- **Storyboard**: the cheapest option. Warps only, no diffusion.

## LTX-2 / 2.5

Template: `07_ltx_guides`.

1. **Setup** target `LTX-2 / 2.5` keeps the length on 8k+1 and the size on 32 px.
2. **Director** → **Guide Frames** (or a Feedback render) → **Keyframes** (grid LTX,
   every 1 s; spacing snaps to the 8-frame latent stride).
3. **LTX Guides** takes your LTX positive / negative / VAE and an empty LTX latent
   whose length comes from Keyframes. It adds one guide per keyframe: frame 0 at
   `first_strength` (1.0 locks the look), the rest at `strength` (0.6-0.8 lets LTX
   move naturally between them).
4. Append **Camera → Prompt** (`prompt suffix`) to your LTX prompt, so the text
   agrees with the guides.

To use KJNodes' `LTXVAddGuidesFromBatch` instead, feed it Keyframes'
`sparse_batch`: every frame is black except the keys.

## MiniMax H3 (multi-keyframe guides)

Template: `10_h3_multikeyframe_guides`. This is the official *Multiframe Reference*
setup (ref2va model), with the guide images coming from your camera.

1. **Setup** target `MiniMax H3` locks 24 fps, the 17k+5 length grid and a 32 px size.
2. **Director** → **Guide Frames** (the anchor carried along the camera) →
   **Keyframes** (grid H3, every 2 s).
3. **MiniMax H3 Reference to Video** gets the anchor as `<Picture 1>` (identity
   and style), the prompt from **Camera → Prompt**, and the size and length
   from Setup / Keyframes.
4. **H3 Guides** anchors each keyframe at its frame, using the core
   `MiniMaxH3AddGuide`. `max_guides` (default 4) keeps the first, the last and
   evenly spaced ones in between. Connect an `audio` (and the audio VAE) to
   anchor a soundtrack at frame 0.
5. The rest is the official sampling tail: guider → SamplerCustomAdvanced →
   video + audio decode → Create Video. The Turbo LoRA node is bypassed; enable it
   with Ctrl+B and drop the steps to 4.

## MiniMax H3 (first / last frame)

Template: `08_h3_first_last_frame` (fl2va model), wired end to end.

1. **Setup** target `MiniMax H3` locks 24 fps and the 17k+5 length grid.
2. **H3 Shot** takes the frames (Guide Frames, a Feedback render or a Storyboard)
   and returns, for the chosen `segment`:
   `first_frame`, `last_frame`, `length`, `width`, `height` (32 px grid) and a
   `prompt` built from your shot description plus the camera move of that segment.
3. These feed core **MiniMax H3 Image to Video** directly. The last frame is
   the anchor carried to where the camera ends, so H3 performs the move you drew
   instead of improvising one.

**Longer than one generation (20 s):** `segments` tells you how many there are.
Render segment 0, then set `segment` 1 and use the previous render's last frame
as the next first frame. Segments share their boundary frame, so the joins are
seamless.

## After Effects and Blender

**Camera Export** writes to `ComfyUI/output/difforum/`:

- `.jsx`: *File → Scripts → Run Script File* in After Effects. In 3D mode it
  creates a keyed 3D camera, and layers at z = 0 sit at the render's reference depth.
  In 2D mode it creates a null whose transform reproduces the image motion
  exactly; parent your footage or titles to it.
- `_blender.py`: run it from Blender's Text Editor. It creates an animated camera
  and matches fps, resolution and frame range. `blender_unit_scale` sets how many
  metres one Difforum unit is.
- `.json`: camera-to-world matrices plus the focal length per frame (OpenCV
  convention, world = first camera), for Nuke, Houdini, Unreal or your own tools.

Set `translation_scale` to the same value as the sampler so the exported move
matches the render.

**Camera Import** goes the other way: block a move in Blender or After Effects,
export it with `tools/blender/difforum_export_camera.py` or
`tools/aftereffects/Difforum Export Camera.jsx`, drop the `.json` into
`ComfyUI/input/`, and it drives the Storyboard, Feedback Sampler or Guide Frames
like any Difforum camera. `retime = match frames` resamples it to your clip length.

Round trips (Difforum → JSON / Blender / AE → Difforum) are covered by the test
suite. After Effects rotations use X/Y/Z Rotation composed as Rz·Ry·Rx. If a
move looks mirrored in your AE version, check that the camera has no Orientation
values.

### Build the space in Blender, paint it in Difforum (template 28)

When the shot needs a real space and an exact camera (a tunnel, a labyrinth, an impossible
crane), build it in Blender and let Difforum paint over it:

1. `tools/blender/difforum_guide_scene.py` builds an example: a tunnel that opens into a
   labyrinth, a camera that flies the tunnel and cranes up 45 m to the zenith while rolling,
   and a light line that runs along the tunnel and then writes words over the maze
   (`DIFFORUM_WORDS="LATENT|PROCESS"`). Swap the words, the maze seed or the camera keys.
2. Rendered headless it writes three guides per frame: **clay** (grey render, the restyle
   source), **mist** (exact distance) and **line** (mask of the line and the words). Turn
   mist into a disparity depth map (near = white, one range per frame smoothed over time,
   sky black) and encode the three as `clay / depth / line .mp4`.
3. Template **28** loads them: depth and line go to the Z-Image Fun ControlNet, clay is the
   image the restyle starts from, and the Director carries only the prompt travel and energy.
   The structure comes from Blender, so it holds frame to frame; the prompt changes the world.
4. The scene also writes `*_difforum_camera.json`. **Camera Import** brings the same move into
   Previz or the H3 guides, and `python tools/camera_convert.py file.json` turns it into an
   After Effects script: a 3D camera for adding type, lines and elements in AE, rendered as
   more guides.

## Looks

The Director's `look` is one aesthetic choice for every renderer. On the
Feedback Sampler it sets colour lock, detail, grain and adds energy; on H3 /
LTX it appends a style sentence (Camera → Prompt and H3 Shot, `include_look`).

To push a model like H3 toward the Deforum or AnimateDiff look, use template
`11_h3_deforum_look`: a turbo Feedback Sampler pass renders the shot in the
chosen look, Keyframes takes one per second, and H3 Guides anchors them - H3
animates between Deforum frames. More guides stay closer to the look pass;
fewer give H3 more freedom.

### Upscaling H3: latent first, pixels last

| stage | where | what it adds |
|---|---|---|
| **H3 Latent Upscale (x2)** | inside H3, before decoding | H3 renders at 640 px; the Minimax H3 Latent Upscaler (3D) doubles the latent and H3 re-samples 4 steps (sigmas from 0.63) at full size. The new detail is generated by H3 itself, so it stays consistent from frame to frame, and the 5B VAE is never round-tripped. Saves time, not VRAM. |
| **Upscale 2K** | after decoding (and after Restyle) | a per-frame pixel upscaler to the delivery size. Sharper, but it invents no motion-aware detail. |

With the Turbo LoRA on, set the refine sigmas to `0.6316, 0.3158, 0.0000`. Higher first
sigma (0.8-0.9) = more new detail but the motion can drift; 0.5 = keeps the render.
Restyle runs on the decoded 2x render, then Upscale 2K.

### How the look gets onto H3 (and what each stage does)

H3 makes smooth, coherent motion and smooths away the boiling texture that made
Deforum, AnimateDiff and Disco Diffusion feel alive. Three stages bring it back,
each one a block you can switch off:

| stage | what it does | what you see |
|---|---|---|
| **Look pass** (template 11) | a turbo Feedback Sampler renders the shot the Deforum way; its frames guide H3 | the morphs and dissolves happen inside H3's motion |
| **Restyle** | an image model re-paints every H3 frame (img2img at `denoise` 0.3-0.6), mixing in the previous painted frame moved along the clip's optical flow | the actual Deforum / AnimateDiff texture, following H3's motion |
| **Look Mix** | compositing only: high-frequency detail, colour or cut-ins from the look pass | extra grain, strobe, stutter |

Restyle styles:

| style | feedback | seed | colour | reads as |
|---|---|---|---|---|
| `clean restyle` | 0 | fixed | held | a steady painted version of the clip |
| `animatediff boil` | 0.15 | per frame | mostly held | texture re-rolling every frame |
| `deforum morph` | 0.55 | fixed | loose | smear and morph along the motion |
| `disco flicker` | 0.25 | per frame, +25 % denoise | free | high-energy flicker |
| `custom` | your `feedback` | your `seed_mode` | your `color_hold` | |

Look Mix on its own does **not** re-paint anything: it layers texture from a
look pass that was rendered separately, so where the two drift apart the texture
swims. Use it on top of Restyle, or for flicker cuts and stutter.

### Getting closer to the real AnimateDiff / Deforum look

Per-frame img2img only stylises what is already there: at low `denoise` the clip
barely changes, at high `denoise` the structure falls apart. The classic looks
came from two things Restyle alone does not have:

| look | what actually produces it | where in Difforum |
|---|---|---|
| AnimateDiff | a motion module that denoises 16 frames together (sliding context), plus ControlNet (depth / canny / lineart) from the source | template 14 (AnimateDiff-Evolved). Turn the AnimateDiff block off for per-frame flicker |
| Deforum hybrid | high denoise with the structure held by ControlNet, plus optical-flow feedback of the previous frame | template 13: Restyle `deforum morph` + Structure (ControlNet) block, denoise 0.6-0.8 |

Template 14 needs [ComfyUI-AnimateDiff-Evolved](https://github.com/Kosinkadink/ComfyUI-AnimateDiff-Evolved),
an SD 1.5 checkpoint, a motion module (`v3_sd15_mm.ckpt`, or AnimateLCM for fewer
steps) and SD 1.5 ControlNets (`control_v11f1p_sd15_depth`, `control_v11p_sd15_canny`).
The ControlNets go through [ComfyUI-Advanced-ControlNet](https://github.com/Kosinkadink/ComfyUI-Advanced-ControlNet)
(`Load Advanced ControlNet Model` + `Apply Advanced ControlNet`): the core ControlNet
nodes fail inside AnimateDiff's sliding context window with *"Control type ControlNet
may not support required features for sliding context window"*.
If the Apply node's title reads *DUMMY* (or KSampler fails with *'NoneType' object is
not iterable*), a placeholder pack such as ComfyUI-Dummy_Node_Pack is overriding the
Advanced-ControlNet nodes with stubs that return nothing: remove it and restart.
Keep it at about 0.3 MP (SD 1.5 native size) and let Upscale 2K do the rest.
Template 13 needs an SDXL union ControlNet (`xinsir-controlnet-union-sdxl-1.0-promax`)
matching the SDXL / turbo image model.

### AnimateLCM: speed and quality (template 15)

AnimateLCM is a consistency-distilled AnimateDiff: its motion module plus its
LoRA render in 4-10 steps instead of 20-30. Template 15 spends the time saved on
a second pass at 1.5x, which is where SD 1.5 gets its detail back.

| setting | base pass | hi-res pass |
|---|---|---|
| motion module | `AnimateLCM_sd15_t2v.ckpt`, beta_schedule `lcm avg(sqrt_linear,linear)` | same model |
| LoRA | `AnimateLCM_sd15_t2v_lora.safetensors` at 0.8-1.0 | same |
| size | ~0.3 MP | latent x1.5 (`bislerp`) |
| sampler / scheduler | `lcm` / `sgm_uniform` | `lcm` / `sgm_uniform` |
| steps / cfg | 8 / 1.8 | 6 / 1.5 |
| denoise | 0.65-0.8 | 0.4-0.5 |

- cfg above ~2 burns the image with LCM; below 1.3 the negative prompt stops working.
- More steps do not add much past 10; raise the hi-res pass instead.
- Switch **Hi-res pass** off to preview a clip quickly, on for the final render.
- Both files are in the `wangfuyun/AnimateLCM` repository on Hugging Face: the
  `.ckpt` goes in `models/animatediff_models`, the LoRA in `models/loras`.

## Multikeyframing and previz

Put markers on the Director's **Keys** track (click the lane, drag to move,
alt-click to remove, name each one in the inspector). **Keyframe Images** pins
one picture per key (or takes times such as `0, 4s, 9.5s`) and outputs
`keyframes` + `indices`, which go to:

- **Feedback Sampler** `key_images` / `key_indices`: the travel steers toward each
  picture during `key_approach` frames, `key_pull` 1.0 lands on it exactly;
- **H3 Guides** / **LTX Guides**: anchored at those frames;
- **Animatic**: shown at their moments, with a flash.

The **Animatic** is the previz of the whole shot (low resolution, a few seconds
even for a minute of footage). Press **Previz only** on the Director to mute every
render output, queue, check, then press it again to render.

## Keyframes for video models

The guide keyframes are what H3 / LTX copy: their sharpness, palette and texture.

**How many.** The Director's **Keys** track marks exact moments (with Keyframe
Images). **Keyframes** samples a clip every `every_seconds` (or at explicit
`indices` such as `0, 48, 96, -1`) on the model's latent grid. **H3 Guides**
keeps up to `max_guides` of them: first, last, and the best spread in time. More
guides follow the frames closely; fewer leave more to the model.

**Quality.** Guide Frames warps one image along the camera, so keyframes soften as
the camera travels and the uncovered areas are empty. The H3 templates run three
switchable blocks before H3 Guides:

| block | what it does |
|---|---|
| **Depth (Depth Anything 3)** | core depth estimation on the anchor, so 3d moves have real parallax |
| **Fill Reveal (AI)** | an image model paints the uncovered areas (inpainting checkpoints seam best) |
| **Keyframe Polish** | Restyle `clean restyle` at denoise ~0.35 re-paints each keyframe: detail back, composition kept |

Consistent keyframes (same model, prompt and seed) interpolate better than a mix of
styles. Hand-made stills on the Keys track beat warped frames for important moments.

## H3 prompts from the timeline

Camera → Prompt (`format = H3 structured`) and H3 Shot (`prompt_style = H3
structured`) write the Director timeline in MiniMax H3's native prompt format:

| timeline | prompt |
|---|---|
| look | style that opens `[Shot 1]` |
| scenes | what is on screen; a transformation in one take, or a new `[Shot N]` at its cut time with `cuts` on |
| camera blocks | H3 camera vocabulary (push in, truck, arc, pedestal...) with amplitude and speed |
| key labels | the event at that moment |
| `soundscape` / `music` | `overall_soundscape` / `non_diegetic_music` |

`h3_mode` adds the I2VA or FL2VA alignment line, or writes the full-reference
sections for ref2va with H3 Guides. Scene prompts and key labels work best as
things that can be seen or heard.

## Pictures and frame ranges on the Director

The Director takes pictures directly: `images` (a batch) and `image_1..6` (any
size, cropped to the canvas). `images_at` pins them, in order, to the scene
starts (default), the Keys markers, or evenly from first to last frame. After a
run each picture shows on its scene in the timeline. They ride the `direction`
wire, so nothing else has to be wired:

| consumer | what it does with the pictures |
|---|---|
| Feedback Sampler | travels *through* them (`key_pull`, `key_approach`) while the prompt travels between scenes |
| H3 Guides / LTX Guides | anchors them in the video model (connect `direction`, leave `keyframes` empty) |
| Animatic | shows them at their moments; the first one is the plate |
| `keyframes` + `indices` outputs | for anything else: SparseCtrl, Fill Reveal, a preview |

The **Script** button on the Director shows the timeline as text, one line per
frame range, and applies what you type:

```
0-35   | calm  | zoom_in x0.6        | a teapot by a window | sound: a quiet room
35-238 | build | pan_right amp 0.6   | tea pours into a cup | sound: tea pouring
120    | key: the pour starts
120    | energy 0.5
```

Per range: the mood, the camera (move, `x` speed, `amp` amount, `fov`, easing,
audio reaction), what is on screen, and what is heard. `sound` goes to video
models that make audio: Camera → Prompt writes the scenes' sounds, in order, as
the H3 `overall_soundscape` unless you type one there.

The Script panel reads what people and language models actually write: a
markdown table, numbered or bold lines, `mood:` / `camera:` / `prompt:` labels,
a fenced block inside a longer answer, plain phrases ("the camera pushes in
slowly", "zoom para dentro devagar"). A camera it does not know is reported
under the box and left out, never guessed; a prompt is never read as a camera.
Text → timeline → text keeps every field.

### The preview and the free pose

The preview shows the picture pinned at the playhead (after a run, or straight
from a linked Load Image) moving under the camera the renderer will use; each
pinned picture starts square at its own frame. Without pictures it shows a grid.

A camera block can be a **Free pose** instead of a preset: double-click the
preview (or pick *Free pose* in the move grid), then

- **drag** to shift the frame,
- **scroll** to zoom,
- **shift-drag** to roll.

The playhead jumps to the block's last frame, because the pose is where the
block *ends*; the easing decides how it gets there, and the block starts from
wherever the previous one left the frame. The same pose can be typed (Shift X/Y
as fractions of the frame, Zoom, Roll in degrees) or written in a script:
`36-119 | build | free dx -0.2 dy 0.1 zoom 1.5 roll 12 ease_out | ...`.
`camera_scale` scales it like any other move. A free pose is a flat move (shift,
zoom, roll); for parallax combine it with blocks from the SPACE group.

### Where each look gets its motion

| you want | what makes the motion | template |
|---|---|---|
| the Deforum travel: camera warp + prompt travel through your pictures | Feedback Sampler | 02, 12 with pictures on the Director |
| real motion and sound between your pictures | MiniMax H3 guides | 16, 17, 20 |
| AnimateDiff's own linked motion between your pictures | SparseCtrl keyframes + Travel Conditioning | 21 |
| an AnimateDiff texture over a finished clip | AnimateDiff vid2vid with ControlNets | 14, 15, the pass in 20 |

Restyle and a ControlNet on every frame cannot produce AnimateDiff's motion:
Restyle paints frames one at a time (no motion module), and a dense depth /
edge ControlNet at denoise 0.5-0.75 pins every frame to the source, so the
motion module only has texture left to animate. AnimateDiff moves things itself
when frames are free: full denoise from an empty latent, pictures given only at
a few frames (SparseCtrl), a prompt that changes over time (Travel
Conditioning), and context windows that overlap (16 frames, overlap 4-6). In
templates 14 / 15, lowering the ControlNet strength and `end_percent` and
raising denoise moves toward that; template 21 starts there.

## Orchestration: scripts and assets

### Timeline from text

**Shot Script** turns text into the Director timeline; wire its `timeline`
into the Director's `timeline_in`. One beat per line:

```
0s   | calm    | dolly_in slow small | misty forest at dawn, light shafts
2s   | build   | orbit_left 35mm     | glowing moss and roots
3.5s | key: the light breaks
4s   | resolve | crane_up slow       | the canopy opens to a pale sky
```

- **TIME**: `4s`, `4.5s`, `00:09`, `1:02.5`, `f96` or a frame number.
- Fields are recognised by content: a mood, a camera move (`dolly_in`,
  `dolly in`, `push in`, `arc left`...) with `slow` / `fast`, `small` /
  `large`, `x1.3`, `35mm`, an easing or an audio reaction, `energy 0.6`,
  `key: label`; the rest is the prompt.
- Lines without a time are spread evenly over the clip (a list of prompts is
  enough).
- A CSV with a header (`time,mood,camera,prompt,key,energy`) or a Director
  JSON is read as is.

The text can come from the box, a file in `ComfyUI/input` (`file`, re-read when
it changes) or any STRING output in `script_in`: an LLM node, a text loader,
a spreadsheet export. The `llm_instructions` output is a ready prompt asking
an LLM for this format with the clip length and the move names.

The Director's `external` setting decides how the text meets what is drawn:

| external | from the input | kept from the editor |
|---|---|---|
| replace | everything | nothing |
| text only | scenes, keys, energy | camera |
| camera only | camera | scenes, keys, energy |
| add to drawn | its beats | the rest; the input wins on the same frame |

After each run the editor shows the timeline that was rendered.

### Keyframe assets instead of a look pass

A look pass (template 11) renders the whole shot with the Feedback Sampler only
to pick a few keyframes from it. When the look can be made as stills, skip it:

| route | cost | when |
|---|---|---|
| **Keyframe Assets** (template 16) | none: pictures you already have | stills from any image model, an art department, a shoot |
| **Scene Stills** (template 17) | one image per scene (3-6 images) | the timeline is the script; the image model paints the storyboard |
| Guide Frames + **Keyframe Polish** (template 10) | one image-model pass per keyframe (4-8 images) | one anchor image, the camera path must be exact |
| Look pass (template 11) | the whole shot through the Feedback Sampler | the look *is* the feedback (morphs, smears) |

**Keyframe Assets** reads a folder inside `ComfyUI/input`. Name the files by
time (`0s_wide.png`, `2s_roots.png`, `f096.png`, or a leading frame number), or
place them on the Director's Keys markers in name order, or spread them evenly.
`fit` crops (`cover`), pads with gray (`contain`, with `masks` for Fill Reveal)
or stretches. Outputs `keyframes` + `indices` for H3 / LTX Guides and the
Animatic, `first` / `last` for first-last-frame models.

For stills from different sources, pass them through Keyframe Polish at denoise
0.25-0.35 so they share one look; H3 copies whatever differs between guides.

**Scene Stills** (template 17) makes the stills from the timeline itself: one
picture per scene prompt, with a shared `style`, each painted over the one
before (`continuity`), at the image model's own size. With `cuts` on in Camera →
Prompt every scene becomes an H3 shot that opens on its still.

## Depth

Set the Director to **3d** and connect a depth map (white = near) to Guide Frames
or the Feedback Sampler. Templates 03, 08 and 10 use the core Depth Anything 3
nodes (`depth_anything_3_mono_large` in `models/geometry_estimation`, `v2_style`
render). The Feedback Sampler also outputs the tracked depth per frame for
compositing. Lower `translation_scale` if the parallax is too strong.
