<div align="center">

<img src="docs/media/icon.png" width="96" alt="">

# Difforum

**Deforum's loop, directed on a timeline, rendered by today's models.**

A ComfyUI node pack. Draw the scenes, the camera and the timing with the mouse,
preview the whole shot in seconds, then render it with Z-Image, Flux, MiniMax H3,
LTX-2 or the classic Deforum feedback look. The camera also goes out to
After Effects and Blender.

[![CI](https://github.com/chillithebillis/Difforum/actions/workflows/ci.yml/badge.svg)](https://github.com/chillithebillis/Difforum/actions/workflows/ci.yml)
![ComfyUI](https://img.shields.io/badge/ComfyUI-custom%20nodes-4f8ef7)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

</div>

![Four 10-second stories: MiniMax H3 animating a Difforum look pass](docs/media/h3_lookpass.webp)

<sub>Moth · Salt flat · Candles · Canyon. One Director timeline each, a light Deforum look pass every second, MiniMax H3 in between. About three minutes of GPU per clip.</sub>

## The idea

Deforum made its look from a simple loop: take the last frame, move it with the camera,
repaint it a little, repeat, while the prompt travels from scene to scene. It was hard to
steer and tied to the models of its time.

Difforum keeps that loop (feedback, cadence, prompt travel, a directed camera) and adds
what was missing: a **timeline you draw**, a **preview before you render**, and **current
models** underneath. Z-Image for realism, Flux for strong styles, MiniMax H3 for motion.

![Source, Z-Image restyle, Z-Image with prompt travel](docs/media/study_modern_deforum.webp)

<sub>Left: stock footage. Middle: Z-Image restyle, same motion. Right: the prompt travels while the clip plays.</sub>

## How it works

![The Director timeline](docs/media/director.jpg)

1. **Direct.** In the **Director** node, lay out *scenes* (prompt + mood), *camera moves*
   (25 presets, picked from icons), *keys* (frames where something must happen) and an
   *energy* curve. Press ▶ to preview the move on your own picture.
2. **Previz.** Every template makes an **Animatic** of the whole shot in seconds, with
   timecode and prompt burnt in. **Previz only** in the Director skips the render.
3. **Render.** One `direction` wire drives the renderer you pick:
   - **any image model** (Z-Image, Flux, SDXL) → the Deforum feedback look, or a **Restyle** of a video;
   - **MiniMax H3** and **LTX-2** → your camera turned into guide frames;
   - **turbo models** → realtime, webcam, Spout / OBS.
4. **Finish.** **Camera Export** sends the same camera to After Effects and Blender, and
   **Upscale** takes the clip to 2K.

Pick a **look** once in the Director (cinematic, deforum_morph, disco_diffusion,
hand_drawn…) and it carries across every renderer.

## Quick start

1. Install from **ComfyUI Manager** (search "Difforum"), or:
   ```bash
   cd ComfyUI/custom_nodes && git clone https://github.com/chillithebillis/Difforum.git difforum
   ```
2. Restart ComfyUI and open **Templates → Difforum**.
3. Open **`01_storyboard_no_model`** first. It needs no model: load a picture, shape the
   timeline, press ▶, then Queue.

## Which template do I open?

| I want to… | Open | Needs |
|---|---|---|
| Try the Director with no model | **01** storyboard_no_model | a picture |
| The classic Deforum flight | **02** feedback_sdxl · **26** on Z-Image · **27** on Flux.1 + LoRA (new, being tested) | SDXL Turbo ≤ 768 px, Z-Image or Flux.1 |
| Restyle footage I already have | **22** Z-Image (realistic) · **24** Flux.1 + LoRA (strong style) · **25** Flux.2 Klein (fast) | the model + a video |
| Keep a subject on the footage's motion while the world changes | **29** restyle_footage_matte | Z-Image + a matte video |
| Deforum look with smooth H3 motion | **11** h3_deforum_look | Z-Image + SDXL Turbo + MiniMax H3 |
| H3 to follow my camera | **10** h3_multikeyframe_guides · **08** first/last frame | MiniMax H3 |
| A long shot for an installation | **12** long_shot_keys · **06** seamless_loop | a turbo model |
| Camera moves to music | **04** audio_reactive | an audio file |
| Build the space and the camera in Blender, then paint it | **28** restyle_blender_guide | Blender + Z-Image |
| Camera to After Effects / Blender | **09** camera_to_ae_blender | nothing |

All 29, with what each one needs: **[docs/TEMPLATES.md](docs/TEMPLATES.md)**.

## What we learned

One night of measured tests on Comfy Cloud, one change at a time. The animated
comparisons are in **[docs/STUDY.md](docs/STUDY.md)**.

![Same seed vs new seed every frame](docs/media/study_seed.webp)

- **Keep the seed fixed.** A new seed per frame makes the picture boil.
- **Paint one frame in three** and let optical flow carry the rest: twice as fast and smoother.
- **Calm settings glide.** For Deforum flights: cadence 1, `euler`, energy 0.3–0.45.
- **Never run a Turbo model above 768 px.** It collapses into a pattern. Test 2–3 s first.
- **MiniMax H3 + a light look pass** transforms *and* stays fluid.

## Still open

These parts work, but not well enough yet:

- When the source has no person (the swing), the one the model invents barely moves.
- Prompt travel changes the scene in a hard cut on a single frame.
- Abstract maps and ControlNet do not follow the motion of things well: only the grid
  pattern was clearly followed. Next tests: better-resolved masks and maps.

## Documentation

| | |
|---|---|
| [Field notes](docs/STUDY.md) | What we measured, with animated comparisons |
| [Templates](docs/TEMPLATES.md) | All 29 templates and how they are laid out |
| [Features](docs/FEATURES.md) | Looks, Restyle, keys, pictures, scripts, the Deforum engine, the node list |
| [Recipes](docs/EXAMPLES.md) | Ten short projects with shot scripts |
| [Bridges](docs/BRIDGES.md) | MiniMax H3, LTX-2, depth, After Effects, Blender |
| [Engines](docs/ENGINES.md) | Restyle with Z-Image Fun ControlNet or P-H3-Image |
| [Models](docs/MODELS.md) | What works well, and the settings |
| [Performance](docs/PERFORMANCE.md) | Speed vs. quality, Apple Silicon |
| [Node reference](docs/NODES.md) | Every input and output |
| [Prompt pack](docs/PROMPTS.md) | Ready-made scene sets |
| [Expressions](docs/EXPRESSIONS.md) | The math syntax, for power users |
| [Migrating from 0.x](docs/MIGRATION.md) | Old workflows still open |
| [Architecture](docs/ARCHITECTURE.md) | How it is built, for contributors |

## Contributing

`pytest` runs without a GPU or ComfyUI. Templates and the node reference are
generated from the code (`tools/`). See [CONTRIBUTING.md](CONTRIBUTING.md).

MIT licensed.
