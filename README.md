<div align="center">

<img src="docs/media/icon.png" width="96" alt="">

# Difforum

**Direct the camera. Let any model render it.**

A timeline for ComfyUI: draw scenes, camera moves and energy with the mouse,
then render the shot with MiniMax H3, LTX-2, or the classic Deforum
feedback look. The camera also goes out to After Effects and Blender.

[![CI](https://github.com/chillithebillis/Difforum/actions/workflows/ci.yml/badge.svg)](https://github.com/chillithebillis/Difforum/actions/workflows/ci.yml)
![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20nodes-4f8ef7)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

![Four 10-second stories: MiniMax H3 animating a Difforum look pass](docs/media/h3_lookpass.webp)

<sub>Moth · Salt flat · Candles · Canyon. One Director timeline each, a light Deforum look pass every second, MiniMax H3 in between. About three minutes of GPU per clip.</sub>

![The Director timeline](docs/media/director.jpg)

## What it does

Video models render well, but you steer them with words. Difforum gives you
back control over the **camera and the timing**:

1. **Direct.** In the **Director** node you lay out *scenes* (prompt + mood), *camera
   moves* (picked from 25 visual presets), *keys* (exact frames where something
   must happen) and an *energy curve*. Press ▶ to preview the move on your own
   picture; the preview uses the same engine that renders. Double-click the
   preview to frame a move by hand: drag, scroll and shift-drag set where the
   block ends. The mouse wheel zooms the timeline, so a
   60-second shot is as easy to edit as a 5-second one.
2. **Previz.** Every template has an **Animatic**: the whole shot, with timecode,
   prompt, camera move, energy and keys burnt in, in a few seconds. The
   Director's **Previz only** button mutes the render outputs, so Queue runs
   just the previz. Click it again to render.
3. **Render.** One `direction` wire goes to the renderer of your choice:

   | Renderer | Difforum node | You get |
   |---|---|---|
   | **MiniMax H3** | H3 Guides / H3 Shot | Your camera turned into keyframes, first/last frames and a camera prompt, with no hand-placed frames. Areas the camera uncovers are painted by **Fill Reveal (AI)** |
   | **LTX-2 / 2.5** | LTX Guides | Keyframes inside the LTX latent |
   | **Any image model** (SDXL, Flux, SD1.5, turbo) | Feedback Sampler | The Deforum look: every frame re-imagines the last |
   | **Realtime** (turbo models, webcam) | Live Sampler | Plays inside the node, with Spout / OBS output |

4. **Finish.** **Camera Export** writes the same camera for After Effects (`.jsx`)
   and Blender (`.py`) so titles, 3D and comp lock to the AI shot.

**Pick a look once.** The Director's `look` (cinematic, documentary,
deforum_morph, animatediff_dream, disco_diffusion, vqgan_clip,
flicker_experimental, psychedelic, music_video, stop_motion, hand_drawn) sets
the Feedback Sampler's colour, detail and energy, and adds the matching style
sentence to the H3 / LTX prompt, so the same aesthetic carries across
renderers.

**The Deforum / AnimateDiff look on MiniMax H3.** **Restyle** re-paints every
frame of an H3 / LTX render with an image model in your look, carrying the
previous painted frame along the clip's own motion: that feedback is what made
Deforum morph and AnimateDiff boil, now riding on H3's motion (`deforum morph`,
`animatediff boil`, `disco flicker`, `clean restyle`). **Look Mix** adds grain or
flicker cuts on top. Template 13 restyles any clip you already rendered, with a
depth ControlNet holding the structure so `denoise` can go up to 0.6-0.8.
Template 14 is the real AnimateDiff motion module on any video (vid2vid);
template 15 is its fast AnimateLCM version with a hi-res pass.

**Multikeyframing.** Mark moments on the **Keys** track and feed one picture per
key to **Keyframe Images**. The Feedback Sampler travels *through* them, H3 /
LTX Guides anchor them, the Animatic flashes them. Built for installations and
pieces that must hit an image on a beat.

**Pictures and frame ranges on the Director.** Plug a picture per scene into
the Director (`images`, `image_1..6`): each is pinned to its moment, shown on
the timeline, and carried by the `direction` wire to the Feedback Sampler, H3 /
LTX Guides and the Animatic. The **Script** button shows the same timeline as
text, one line per frame range - `0-35 | calm | zoom_in slow | prompt | sound: rain`
- and each scene's `sound` becomes the soundscape of video models with audio.
**Travel Conditioning** gives AnimateDiff a prompt per frame (templates 20, 21).

**Orchestration from outside.** **Shot Script** writes the Director timeline
from text (`0s | calm | dolly_in slow | prompt`), a CSV, a file in `input/` or
any STRING node such as an LLM. **Keyframe Assets** loads a folder of stills
named by time (`0s_wide.png`, `4.5s_sky.png`) as keyframes, so styled pictures
made anywhere drive H3 without rendering a look pass (template 16).
**Scene Stills** paints one still per scene from the timeline itself, each over
the one before; templates 17-19 are three short stories with grounded looks and
gentle cameras.

No camera expressions to write. They are still there if you want them.

## Field notes (December 2026)

One night of tests, one change at a time. *Flicker* is how much each frame jumps
against the one before it once motion is followed: lower is steadier, under ~8 looks fluid.
The animated comparisons and plain-language notes are in **[docs/STUDY.md](docs/STUDY.md)**.

![Source, Z-Image restyle, Z-Image with prompt travel](docs/media/study_modern_deforum.webp)

<sub>Deforum's loop (feedback, cadence, prompt travel, a directed camera) on today's models. Left: stock footage. Middle: Z-Image restyle. Right: the prompt travels while the clip plays.</sub>

| Question | Result | Use it as |
|---|---|---|
| What steadies a restyle? | Fixed seed + feedback 0.5: flicker 7–13. A new seed per frame: 20–33 | the default |
| Paint every frame, or one in N? | **Cadence 3 + flow tween**: flicker 7.1 at 0.52 s/frame, against 11.0 at 1.07 s/frame for every frame | the default |
| Do cleaner control maps help? | Clip-wide depth + soft line vs raw depth + edges: 7.0 vs 7.2. No real difference | optional |
| Why did the Deforum flights shake? | Cadence 2 + ancestral sampler + high energy. Cadence 1, euler, energy 0.32–0.45 halves the flicker | the feedback recipe |
| Video model or feedback? | H3 alone is smooth (1.7) but ignores prompt travel. **H3 + a light look pass** transforms and stays fluid (3.7–6.4) | the H3 recipe |
| Seeds for stop-motion layers? | Each seed is a different take at the same stability (6.7–14) | per render, not per frame |

## Quick start

1. Install from **ComfyUI Manager** (search "Difforum"), or:
   ```bash
   cd ComfyUI/custom_nodes && git clone https://github.com/chillithebillis/Difforum.git difforum
   ```
2. Restart ComfyUI and open **Templates → Difforum**.
3. Start with **`01_storyboard_no_model`**. It needs no model: load a picture, shape the
   timeline, press ▶, then Queue.

## Templates

| # | Template | What it shows | Needs |
|---|---|---|---|
| 01 | `storyboard_no_model` | Direct a shot and preview the whole move in about a second | an image |
| 02 | `feedback_sdxl` | The Deforum look on a modern model | SDXL / SD1.5 / Flux |
| 03 | `parallax_3d_depth` | Real 3D parallax from a depth map | + Depth Anything 3 model (core) |
| 04 | `audio_reactive` | Camera moves that react to music, with no expressions | + an audio file |
| 05 | `live_turbo` | Realtime feedback, webcam mirror, VJ output | a turbo model |
| 06 | `seamless_loop` | A loop without a crossfade, for installations | a checkpoint |
| 07 | `ltx_guides` | Director keyframes guiding LTX-2 / 2.5 | your LTX graph |
| 08 | `h3_first_last_frame` | **MiniMax H3 FL2VA**: first frame + the frame where your camera ends | MiniMax H3 fl2va |
| 09 | `camera_to_ae_blender` | Camera out to After Effects / Blender, and back in | nothing |
| 10 | `h3_multikeyframe_guides` | **MiniMax H3**: keyframes along your camera, anchored inside the generation | MiniMax H3 ref2va |
| 11 | `h3_deforum_look` | **Deforum / AnimateDiff look with H3 motion**: Z-Image paints the first frame, a turbo feedback pass sets the look, H3 animates between its frames, Look Mix brings the texture back | Z-Image + turbo SDXL + H3 ref2va |
| 12 | `long_shot_keys` | **A 30 s long shot** with five scenes, three image keys and a previz, for installations | a turbo model + 3 images |
| 13 | `restyle_any_video` | **Restyle a clip you already have** (H3, LTX, live action) into the Deforum / AnimateDiff / Disco look, then 2K | a turbo model + a video |
| 14 | `animatediff_on_video` | **AnimateDiff vid2vid**: SD 1.5 + AnimateDiff-Evolved + depth / canny ControlNets on any clip, then 2K | AnimateDiff-Evolved, Advanced-ControlNet, an SD 1.5 checkpoint, a motion module, SD 1.5 ControlNets |
| 15 | `animatediff_lcm_fast` | **AnimateDiff LCM**: template 14 in 8 steps with AnimateLCM, plus a x1.5 hi-res pass | as 14, with the AnimateLCM motion module + LoRA |
| 16 | `h3_keyframe_assets` | **Stills + shot script → H3**: a folder of styled keyframes and a text script drive H3 guides; no look pass | H3 ref2va + your stills |
| 17 | `story_three_shots_h3` | **A story in three shots**: Scene Stills paints one picture per scene, H3 plays them as shots with cuts | an image model + H3 ref2va |
| 18 | `story_living_photograph` | **Living photograph**: one place with real depth, a slow camera, low energy; only the light changes | an image model + Depth Anything 3 |
| 19 | `story_painted` | **Painted story**: one subject that grows, 12 fps gouache look, pans and zooms only | a turbo image model |
| 20 | `director_pictures_h3_sound` | **Pictures on the Director → H3 with sound**: a picture per scene, camera and sound per frame range, optional AnimateDiff pass | H3 ref2va (+ AnimateDiff-Evolved for the pass) |
| 21 | `animatediff_travel_pictures` | **AnimateDiff travel through your pictures**: SparseCtrl keyframes + a prompt per frame, AnimateDiff invents the in-betweens | AnimateDiff-Evolved, Advanced-ControlNet, SD 1.5, SparseCtrl RGB |
| 22 | `restyle_zimage_fun_control` | **Z-Image Turbo restyle with structure**: Fun ControlNet Union (depth + line) applied per frame through the Fun Control engine, resume cache on | Z-Image Turbo + Fun ControlNet Union 2.1 8-step |
| 23 | `restyle_p_h3_image` | **P-H3-Image restyle**: the distilled 8-step schedule started part-way on every frame through the P-H3 engine | MiniMax H3 fl2va + P-H3-Image LoRA, text encoder, VAE |
| 24 | `restyle_flux1_lora` | **Flux.1 + a style LoRA**: ink, retro anime, glass… with the union ControlNet on Control Maps | Flux.1 dev fp8 + LoRA + ControlNet union |
| 25 | `restyle_flux2_klein` | **Flux.2 Klein 4B**: the fast restyle, 4 steps, about 0.25 s/frame | Flux.2 Klein 4B + Qwen3 4B + Flux.2 VAE |

Templates 22 and 24 run through **Control Maps**: one depth normalisation for the
whole clip (no per-frame pumping), flow-smoothed maps, a soft XDoG line and an
optional subject mask that Restyle can repaint more strongly than the background.

Every template is laid out in the same blocks: **Control** (switches and notes),
**Direction**, **Previz** on the top row; **Models → Render → Restyle → Upscale 2K
→ Output** on the bottom row. The **Workflow Switches** panel turns each block on
or off (a render block is muted, a pass-through block such as Upscale is
bypassed) and ⌖ jumps to it. H3 templates have a **Live Preview (TAEH3)** block
that shows the video forming at every step with [KJNodes](https://github.com/kijai/ComfyUI-KJNodes)'
Model Preview Override and `taeh3.safetensors` in `models/vae_approx`. H3
templates render in **two stages**: H3 renders small (640 px), the **H3 Latent
Upscale** block lifts the latent 2x with the [Minimax H3 Latent
Upscaler](https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler) and H3
re-samples a few steps at full size, so the detail is generated by H3 and holds
over time. The **Upscale 2K** block then finishes in pixels (`RealESRGAN_x4plus`
or any model in `models/upscale_models`).

### MiniMax H3 in one picture

```
Load Image ─► Guide Frames ─► Keyframes ─► Fill Reveal (AI) ─► H3 Guides ─► Sampler ─► Video + audio
                  ▲                            ▲
Setup ─► Director (camera, scenes) ─► Camera → Prompt ─► MiniMax H3 Reference to Video
```

The official *Multiframe Reference* template anchors images you place by hand.
Template 10 anchors frames that come **from your camera move**, so H3 performs
the dolly, orbit or crane you drew. Template 08 does the same with H3's
first/last-frame model, and splits clips longer than 20 s into segments.
Both use ComfyUI's core MiniMax H3 nodes.

## The nodes

| Group | Nodes |
|---|---|
| **Setup** | Setup: duration in seconds, aspect, and snapping to each model's grid (H3 17k+5 @ 24 fps, LTX 8k+1, Wan 4k+1); Workflow Switches |
| **Direction** | Director (timeline), Camera (keys), Camera (expressions), Storyboard, Keyframe Images, Animatic (previz) |
| **Curves & prompts** | Schedule, Schedule Plot, Audio Analyzer, Audio Curve, Prompt Travel |
| **Render** | Feedback Sampler, Live Sampler, Restyle, Control Maps, Render Options, Engine · Fun Control, Engine · P-H3-Image |
| **Video model bridges** | Guide Frames, Keyframes, Fill Reveal (AI), Camera → Prompt, H3 Guides, H3 Shot, LTX Guides |
| **Export** | Camera Export (AE / Blender / JSON), Camera Import |
| **Post** | Upscale (2K / 4K), Look Mix, Loop, Symmetry, Echo Trails, Flow Stabilize, Detail Guard, Manifest |

The full reference is in **[docs/NODES.md](docs/NODES.md)**. Every node also shows its description inside ComfyUI.

## The Deforum look, rebuilt

![Three feedback flights: Tide, Archive, Garden](docs/media/feedback_flights.webp)

<sub>SDXL Turbo at 432×768, 24 fps, cadence 1, euler, energy 0.32–0.45. Turbo models break above ~768 px: use SDXL + DMD2 or Z-Image for larger frames.</sub>

The Feedback Sampler runs on any image model and fixes what made the original
Deforum hard to use:

- **Depth follows the image**, so parallax stays true for the whole clip.
- **3D moves never freeze.** Without a depth map they become pseudo-3D, and the node says so.
- **Cadence without pops.** Only every Nth frame is diffused. Restyle fills the gaps from *both* painted keys along the optical flow (`tween flow`), or holds them for a stepped, stop-motion feel (`tween hold`).
- **Revealed edges are repainted** instead of smeared.
- **Colour locks per scene**, so prompt travel can change the palette.
- **Steps scale with the energy**, like Deforum: a frame at denoise 0.5 runs half the
  steps. With `cadence 2` that is about 4x faster than sampling every frame in full.

## Documentation

| | |
|---|---|
| [Recipes](docs/EXAMPLES.md) | Ten short projects with shot scripts; fast settings for long pieces |
| [Bridges](docs/BRIDGES.md) | MiniMax H3, LTX-2, keyframes, H3 prompts, depth, After Effects, Blender |
| [Node reference](docs/NODES.md) | Every input and output |
| [Performance](docs/PERFORMANCE.md) | Speed vs. quality, Apple Silicon |
| [Models](docs/MODELS.md) | What works well, and the settings |
| [Field notes](docs/STUDY.md) | What we measured, the recipes that came out of it, and what failed |
| [Engines](docs/ENGINES.md) | Restyle with Z-Image Fun ControlNet or P-H3-Image; resume, chunks, ranges |
| [Prompt pack](docs/PROMPTS.md) | Ready-made scene sets |
| [Expressions](docs/EXPRESSIONS.md) | The math syntax, for power users |
| [Migrating from 0.x](docs/MIGRATION.md) | Old workflows still open; the new equivalents |
| [Architecture](docs/ARCHITECTURE.md) | How it is built, for contributors |

## Contributing

`pytest` runs without a GPU or ComfyUI. Templates and the node reference are
generated from the code (`tools/`). See [CONTRIBUTING.md](CONTRIBUTING.md).

MIT licensed.
