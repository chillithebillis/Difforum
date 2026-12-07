# Field notes — December 2026

One night of tests on Comfy Cloud (RTX PRO 6000, 96 GB), Difforum 1.2.
Three stock clips (a kitchen, a swing, a swimmer; 10 s, 12 fps) and a handful
of Director timelines. One variable changes per comparison.

**Metrics**
- **flicker**: mean difference between a frame and the previous frame warped along
  the optical flow (0–255). Under ~8 reads as fluid, over ~15 as shaking.
- **s/frame**: GPU seconds per output frame.

## 1. Engines for realism

| Engine | s/frame | flicker | Notes |
|---|---|---|---|
| Z-Image Turbo + Fun ControlNet, fixed seed | ~0.9 | 7–13 | most faithful to the source, steadiest |
| Z-Image, new seed per frame | ~0.9 | 20–33 | the "boil" |
| Flux.2 Klein 4B, no ControlNet | ~0.25 | 13–19 | 3.5× faster, drifts from the source |
| Flux.1 dev + style LoRA, cadence 2 | ~1.0–1.2 | — | the strongest styles (ink, retro anime, glass) |

Stability comes from **a fixed seed and feedback ≈ 0.5**, not from the engine.

![Flux.1 LoRA looks on the same footage](media/study_looks.jpg)

## 2. Seeds as takes

The same shot rendered with seeds 21 and 42 gives different images at the
same stability (flicker 6.7–14). Change the seed per render, never per frame,
and layer the takes for a stop-motion feel.

## 3. Cadence

![Cadence study](media/study_cadence.jpg)

Kitchen clip, Z-Image, fixed seed.

| Setting | s/frame | flicker |
|---|---|---|
| cadence 1 (every frame) | 1.07 | 11.0 |
| cadence 2 · flow | 0.67 | 8.4 |
| cadence 2 · hold | 0.67 | 10.8 |
| cadence 2 · crossfade | 0.67 | 9.8 |
| **cadence 3 · flow** | **0.52** | **7.1** |
| cadence 3 · hold | 0.52 | 10.4 |
| cadence 3 · crossfade | 0.52 | 9.0 |

`flow` builds each in-between from both painted keys along the optical flow,
so the old "mask error" on occlusions is gone. `hold` is stepped on purpose.

## 4. Control Maps

Clean maps (clip-wide depth, flow smoothing, soft XDoG line) vs raw per-frame
depth + edges: flicker 7.0 vs 7.2 (swing), 11.0 vs 11.3 (kitchen). No
measurable difference; the maps are worth it for the mask and the softer line,
not for stability.

## 5. Abstract control maps

Procedural loops as structure (QR-Monster logic).

- 30 s loops shown for 10 s moved too little and read as stuck.
- 5 s eased loops (hold, then surge) carry 1.5–5× more change per second.
- Sending the map through a depth estimator first erased its shapes; feed the
  map **straight** into the ControlNet.
- Even then only the grid pattern was clearly followed. **Open question.** Next
  test: the map as the init image of a high-denoise P-H3 restyle.

## 6. Deforum feedback flights

SDXL Turbo, 432×768, 24 fps, 12 s.

| Flight | v1 | v2 |
|---|---|---|
| Tide (disco_diffusion) | 10.0 | 5.1 |
| Archive (hand_drawn) | 9.7 | 6.8 |
| Garden (deforum_morph) | 15.2 | 7.1 |

![Feedback flights v1 vs v2](media/study_feedback_v1_v2.jpg)

v1: cadence 2, euler ancestral, high energy. v2: cadence 1, euler, energy
0.32–0.45. The `look` also matters: `disco_diffusion` adds 0.12 energy and
loosens colour.

**Turbo models break above ~768 px.** At 1024×576 SDXL Turbo collapsed into a
circuit-board pattern within one second, on two 60 s renders. Use SDXL + DMD2
or Z-Image for larger frames, and always render a 2–3 s test first.

## 7. MiniMax H3 as the motion engine

Same timeline (canyon → waves → clouds → stars), same camera.

| Layer | GPU / 10 s | flicker | Reads as |
|---|---|---|---|
| H3 only (Director camera → guides) | 168 s | 1.7 | very fluid, ignores prompt travel |
| **H3 + light look pass** (1 guide per second) | 128 s | 6.4 | transforms *and* stays fluid |
| + Restyle `disco flicker` + flicker cuts | 265 s | 34.2 | Deforum shimmer, on purpose |

Four more stories with the light look pass (moth, salt flat, candles,
dandelion): flicker 3.7–5.7. Weak points found: the SDXL Turbo first frame is
low in detail (use Z-Image), and a Turbo look pass pulls everything towards
flat pop graphics.

## 8. Camera out to Blender

The Director's 3D camera loads in Blender at 24 fps with one key per frame.
The test found three moves wrong: `orbit` yawed in place instead of circling the
subject, `crane_up` went down and looked up, `dolly_zoom` pushed in *and* narrowed
the lens. Checking the rest showed `tilt_up`/`tilt_down` and `rise` were also
inverted. Fixed in 1.2: in 3d the Director turns orbits and cranes around the subject
(the point at the reference depth), and the dolly zoom widens the lens by exactly the
change in distance, so the subject keeps its size. The same track drives the render,
the previz and the AE / Blender exports, and `tests/test_camera_pivot.py` checks it.

## Recipes

- **Realistic restyle:** Z-Image Turbo + Fun ControlNet, fixed seed, feedback 0.5, colour hold 0.7, cadence 3 + flow.
- **Strong style:** Flux.1 + LoRA, cadence 2–3 + flow.
- **Deforum flight:** SDXL Turbo up to 768 px, cadence 1, euler, energy 0.3–0.45, look `cinematic`, `hand_drawn` or `deforum_morph`.
- **Fluid transformation:** first frame from Z-Image → light look pass → MiniMax H3 (template 11).

## Working rules

1. One question and one variable per test.
2. Render 2–3 s with the final settings and look at the frames before the full clip.
3. After switching a cloud deployment version, reload the page and validate one job.
