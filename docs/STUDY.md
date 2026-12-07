# Field notes

What we learned from one night of tests (December 2026, Difforum 1.2 on Comfy Cloud).
Each comparison changes one thing and keeps the rest. All clips loop.

**How to read the numbers.** *Flicker* measures how much each frame jumps compared with
the one before it, after following the motion: under ~8 looks fluid, over ~15 looks shaky.
*s/frame* is GPU time per frame.

---

## The idea: Deforum's loop, today's models

![Source, Z-Image restyle, Z-Image with prompt travel](media/study_modern_deforum.webp)

Deforum made its look from a simple loop: take the last frame, move it with the camera,
repaint it a little, repeat, while the prompt travels from scene to scene. Difforum keeps
that loop (feedback, cadence, prompt travel, a directed camera) and runs it on current
models: **Z-Image** for realism, **Flux** for strong styles, **MiniMax H3** for motion.

Here the same stock clips go through Z-Image. In the middle, the picture is new but the
motion is the source's. On the right, the prompt changes as the clip plays: the kitchen
turns into blood oranges by candlelight, the swing goes from a baobab to a field of
sunflowers. Of every engine we tried, Z-Image stayed closest to the source and steadiest.

What still needs work: the scene change is a hard cut on a single frame, and when the
source has no person (the swing) the one the model invents barely moves.

## 1. Keep the seed, lose the boil

![Same seed vs new seed](media/study_seed.webp)

A new seed on every frame makes the picture boil. The same seed, with the previous frame
fed back in (feedback 0.5), keeps it steady (flicker 7–13 against 20–33).

**Use:** a fixed seed. For a different take, change the seed per render, never per frame.

## 2. Paint one frame in three

![Cadence](media/study_cadence.webp)

Painting every frame is the slowest option and the shakiest. Painting one frame in three
and letting optical flow move the picture between them is **twice as fast and smoother**.
`hold` keeps the painted frame still until the next one: a stepped look, on purpose.

**Watch the flow clip:** it shows a mask error, a ghost of the old picture where something
was hidden and comes into view (the cube in the pan). These clips were rendered before the
1.2 fix, which builds each in-between from *both* painted frames and only trusts the motion
where it is valid. The numbers stand; the clip will be re-rendered with the fix.

| | s/frame | flicker |
|---|---|---|
| every frame | 1.07 | 11.0 |
| 1 in 3, hold | 0.52 | 10.4 |
| **1 in 3, flow** | **0.52** | **7.1** |

**Use:** `cadence 3` + `tween flow`. It is the default in the Restyle templates.

## 3. Styles that hold

![Flux.1 LoRA looks](media/study_looks.webp)

A style LoRA on Flux.1 gives the strongest looks (ink, retro anime, glass) and stays stable
on real footage. Z-Image Turbo is the most faithful to the source; Flux.2 Klein is 3.5×
faster but drifts from it.

**Use:** Flux.1 + LoRA for a strong style, Z-Image for realism.

## 4. Deforum flights: calm settings glide

![Feedback flights, before and after](media/study_feedback.webp)

The first flights jittered: they painted every other frame, used a noisy sampler and pushed
the energy high. Painting every frame with `euler` and energy 0.32–0.45 **halves the flicker**.

**Use:** SDXL Turbo, cadence 1, `euler`, energy 0.3–0.45.

## 5. Never run a Turbo model above 768 px

![SDXL Turbo breaking at 1024 px](media/study_turbo_fail.webp)

At 1024×576, SDXL Turbo collapsed into a repeating pattern in the first second and stayed
there for the whole minute. Turbo models are made for small frames.

**Use:** Turbo up to 768 px; SDXL + DMD2 or Z-Image for bigger frames. Always render a
2–3 s test before the full clip. The Feedback Sampler now warns about this.

## 6. MiniMax H3 as the motion engine

![H3 alone vs H3 with a look pass](media/study_h3.webp)

H3 alone is the smoothest of everything we tested (flicker 1.7), but it ignores the
prompt changes: the canyon stays a canyon. Give it a light Difforum look pass (one frame
per second as guides) and it **transforms and stays fluid** (flicker 3.7–6.4).

**Use:** template 11. Z-Image paints the first frame, a light look pass sets the style,
H3 animates in between.

## 7. Abstract maps as structure

![Procedural map and result](media/study_maps.webp)

A moving pattern can steer the picture, QR-Monster style. Short, eased loops (5 s) work
better than slow 30 s ones. Feed the map **straight** into the ControlNet: sending it
through a depth estimator first erased its shapes. So far only the grid is clearly
followed, and the ControlNet did not pick up the motion of things well. Still open: next we try
better-resolved masks and maps.

## 8. Camera out to After Effects and Blender

The Director's 3D camera loads in Blender at 24 fps, one key per frame. The test caught
moves going the wrong way (orbit turned in place, crane sank, dolly zoom narrowed the
lens, tilt and rise were flipped). All fixed in 1.2: orbits and cranes now turn around the
subject, and the dolly zoom keeps it the same size.

---

## Recipes

| You want | Use |
|---|---|
| Restyle real footage, realistic | Z-Image Turbo + Fun ControlNet, fixed seed, feedback 0.5, cadence 3 + flow |
| A strong style | Flux.1 + LoRA, cadence 3 + flow |
| A classic Deforum flight | SDXL Turbo ≤ 768 px, cadence 1, `euler`, energy 0.3–0.45 |
| Fluid transformation | Template 11: Z-Image first frame → light look pass → MiniMax H3 |

## Three rules

1. Change one thing per test.
2. Render 2–3 seconds with the final settings before the full clip.
3. After changing a cloud deployment, reload the page and run one test job.
