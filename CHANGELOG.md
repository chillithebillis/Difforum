# Changelog

## 1.2.0 (beta)

### New in December
- **Template 26**: the classic Deforum loop (camera, energy, prompt travel) on **Z-Image Turbo**.
- **Template 27**: the same loop on **Flux.1 dev + a style LoRA**.
- **Template 28**: build the space and the camera in **Blender**, paint it in Difforum. Exact depth and a
  line / word mask from the 3D scene drive the Z-Image Fun ControlNet; the Director carries the prompt
  travel. `tools/blender/difforum_guide_scene.py` builds the example: a tunnel that opens into a
  labyrinth, an impossible crane and a light line that writes words.
- `tools/camera_convert.py`: any camera JSON (Difforum, Blender, After Effects) to an After Effects or
  Blender script, so one move can be shared by Blender, AE and Difforum.
- README rewritten for newcomers; `docs/STUDY.md` field notes with animated comparisons;
  `docs/TEMPLATES.md` and `docs/FEATURES.md` hold the detail the README used to carry.
- CI: the Comfy Registry publish skips cleanly when the token is not set; actions updated.
- Tests import the package as `difforum`, so CI passes from any folder name.

### From the December study (docs/STUDY.md)
- Image-model restyle templates (13, 22-25) ship with **cadence 3 + `tween flow`**: in the study it gave
  flicker 7.1 at 0.52 s/frame, against 11.0 at 1.07 s/frame painting every frame.
- Template 11 paints its **first frame with Z-Image Turbo** instead of a Load Image placeholder; the look
  pass uses `euler` instead of `euler_ancestral` (less per-frame noise in the guides).
- **Camera moves fixed** (render, previz and AE / Blender export share the track): in 3d,
  `orbit_left/right` circle the subject instead of yawing in place, `crane_up` arcs up and over it
  (it used to sink and look up), `dolly_zoom` widens the lens by exactly the change in distance so the
  subject keeps its size. `tilt_up` / `tilt_down` and `rise` pointed the wrong way and are flipped.
  Timelines that used tilt or rise will now move the other way: the old direction contradicted the label.
- Feedback Sampler warns before the render (console and report) when a few-step model runs above
  ~832 px: SDXL Turbo / LCM collapse into repeating patterns in a feedback loop at that size.

Temporal quality for Restyle: the previous frame is only carried where the motion can be trusted,
and the sampling noise can travel with the picture.

### Fixed
- Restyle crashed on the sampler path (no engine) with `float() ... 'function'`: a local name shadowed
  the new `boil` input.
- Templates were still in the 1.1 widget order after the new Restyle inputs.

### New
- **Occlusion-aware feedback** (`occlusion`, on by default): forward-backward flow consistency plus an
  out-of-frame check give a per-pixel validity mask, carried along the chain of frames. Feedback uses
  the warped previous frame only where it is valid. Removes ghosts on occlusions and the smeared,
  trembling borders that `border` padding made.
- **Bidirectional in-betweens** (cadence > 1): each in-between blends the previous painted key carried
  forward and the next painted key carried backward, weighted by time and flow confidence. Revealed
  areas are filled from painted frames only (the first v1.2 draft patched them with the recoloured
  source frame, which read as a mask error on cadence 2).
- **`tween`** (cadence > 1): `flow` (bidirectional, smooth), `hold` (repeat the key: stop motion on
  twos / threes), `crossfade` (plain dissolve).
- **Difforum · Control Maps**: steady control maps for any ControlNet. Depth normalised once for the
  clip (no breathing) and smoothed along the motion; a soft XDoG pencil line instead of Canny texture;
  `combined` = depth with the light line drawn in (single-input ControlNets); a subject `mask`
  (SAM 3.1...) keeps full line on the subject and blurs the background depth. Templates 22 and 24 use it.
- **Restyle `mask` + `mask_feedback`**: more feedback inside the subject mask, so the subject stays
  itself while the background boils.
- **Templates 24 / 25**: Flux.1 dev + style LoRA + ControlNet Union (depth), and Flux.2 Klein 4B.
- **Prompt travel for LLM text encoders**: blends pad both prompts to the longer token length (a
  shorter prompt no longer cuts the longer one's concepts) and keep a merged attention mask.
- **RAFT flow** (`flow_method: raft`): torchvision RAFT-small, sharper and steadier than Farneback on
  fast motion; weights download once; falls back to Farneback when unavailable.
- **Warped noise** (`noise_mode: warped`, `boil`): latent noise is advected along the flow so texture
  sticks to surfaces instead of the screen. `boil` mixes fresh noise per frame (0 = glued to motion,
  1 = new noise every frame), variance-preserving; occluded areas always get fresh noise.
  KSampler path for now (engines keep seed noise).
- Report lists flow method, occlusion and noise mode; the resume cache keys include them.


## 1.1.0

Restyle becomes model-agnostic: the feedback loop (flow, colour hold, cadence) stays, and an
**engine** decides how a frame is repainted.

### New
- **Engines for Restyle** (`engine` input):
  - **Engine · Fun Control (Z-Image / Qwen)**: Z-Image Turbo or Qwen Image 2.1 with the Fun
    ControlNet Union (Load Model Patch) applied per frame, up to three control maps (depth + line + pose,
    split strengths), start / end percent, optional source frame as the Fun inpaint guide.
  - **Engine · P-H3-Image**: P-H3-Image (Pruna, MiniMax H3 based, 8-step distilled, no CFG). img2img by
    starting the distilled sigma grid part-way on the encoded AV latent; Restyle `denoise` snaps to the
    grid (~0.93 / 0.88 / 0.81 / 0.53). euler (calm) or er_sde (boil).
  - The working size follows the engine's grid (8 / 16 / 32 px).
- **Resume**: `cache_name` saves every painted frame to `output/difforum_cache/<name>/<settings hash>/`;
  a re-run skips frames already made. A changed setting starts a fresh folder.
- **Chunks**: `start_frame` / `end_frame` + `prev_frame` render a long piece as several jobs with the
  feedback carried across the cut.
- **Ranges** (hybrid cadence): per frame-range overrides of cadence, feedback, seed (fixed / per frame),
  denoise and colour hold — e.g. `13-39: cadence 1 seed fixed` / `40-90: cadence 2 seed per frame`.
- **init_video**: paint from another pass (e.g. a Blender beauty render) while `video` drives flow and colour.
- **Manifest** node: writes `<prefix>.models.json` (checkpoints, diffusion models, LoRAs + strength,
  ControlNets, model patches, VAE, text encoders, render settings, prompts, inputs) next to the outputs.
- Templates **22 · Restyle with Z-Image Turbo + Fun ControlNet** and **23 · Restyle with P-H3-Image**.

### Fixed
- Setup custom aspect accepts pixel sizes (`1024:568`), not only ratios up to 100.
- `seed_mode` accepts `fixed`, `per frame` and `increment` on both Restyle and Feedback Sampler.

## 1.0.0

Difforum becomes a direction layer: a visual timeline drives any renderer.

### New
- **Free pose** camera block: frame the end of a move by hand in the Director preview (drag
  = shift, scroll = zoom, shift-drag = roll), or type it (`free dx -0.2 zoom 1.5 roll 12`).
  The block ends exactly on that framing in the renderer.
- **Director preview shows the pinned pictures** under the camera, before the first run when
  a Load Image is linked.
- **Script parser** reads markdown tables, numbered / bold lines, labelled fields, fenced
  answers and plain camera phrases (English, Portuguese, Spanish); unknown cameras are
  reported instead of dropped silently; text ↔ timeline keeps guidance and free poses.
- **Director picture inputs** (`images`, `image_1..6`, `images_at`): pictures pinned to scene
  starts / Keys, thumbnails on the timeline, carried on the `direction` wire (Feedback Sampler,
  H3 / LTX Guides and Animatic use them without extra wiring); `keyframes` + `indices` outputs.
- **Script panel** on the Director: the timeline as text, one line per frame range
  (`0-35 | mood | camera | prompt | sound: ...`), both ways.
- **Scene sound**: a `sound` per scene, written into the H3 soundscape in time order.
- **Travel Conditioning**: the prompt travel as one conditioning with a prompt per frame, for
  AnimateDiff. Templates 20 (pictures → H3 with sound, optional AnimateDiff pass) and 21
  (AnimateDiff through your pictures with SparseCtrl).
- **Scene Stills**: one still per timeline scene, painted with continuity, as keyframes for
  H3 / LTX. Templates 17-19: a three-shot story on H3, a living photograph (depth, low
  energy) and a painted story at 12 fps.
- **Recipes**: ten shot scripts in `example_scripts/` (`examples/<name>.txt` in Shot Script)
  and `docs/EXAMPLES.md`, with fast settings for long pieces.
- **Shot Script**: the Director timeline from text, CSV, a file in `input/` or an LLM
  node (`TIME | MOOD | CAMERA | PROMPT`); Director `timeline_in` + `external` merge modes,
  the editor shows what was rendered.
- **Keyframe Assets**: a folder of stills named by time as keyframes (cover / contain /
  stretch); template 16 drives H3 from stills and a script with no look pass.
- **Restyle + ControlNet**: optional `control_net` / `control_image` / `control_strength`
  hold the source structure so Restyle can run at higher denoise (template 13 uses DA3
  depth + a union SDXL ControlNet).
- **Template 14 · AnimateDiff look on any video**: AnimateDiff-Evolved vid2vid with
  sliding 16-frame context, depth + canny ControlNets, 2K upscale and source audio.
- **Template 15 · AnimateDiff LCM (fast, hi-res)**: AnimateLCM motion module + LoRA
  in 8 steps, then a switchable x1.5 hi-res pass in 6 steps.
- Templates 14 and 15 use Advanced-ControlNet nodes, which work inside AnimateDiff's
  sliding context window (the core ControlNet nodes raise an error there).
- **Director (timeline)**: a multi-track editor with Scenes (prompt + mood), Camera
  (visual move picker, speed, amount, lens, easing, per-block audio reaction) and
  Energy (a drawable denoise curve), plus an animated camera preview computed by the
  render engine. A single `direction` wire feeds the renderers.
- **Setup** with target model grids: LTX 8k+1, MiniMax H3 17k+5 @ 24 fps, Wan 4k+1.
- Video model bridges: **Guide Frames**, **Keyframes**, **Camera → Prompt**,
  **LTX Guides** (core `LTXVAddGuide`), **H3 Guides** (core `MiniMaxH3AddGuide`, multi-keyframe)
  and **H3 Shot** (first/last frame, segments).
- **Fill Reveal (AI)**: inpaints what the camera uncovers (core `InpaintModelConditioning`,
  any image model), on the frames a video model will see.
- **Looks** on the Director (cinematic, documentary, deforum_morph, animatediff_dream,
  psychedelic, music_video, stop_motion, hand_drawn): one choice sets the feedback pass and the
  video-model prompt.
- **Previz everywhere**: the **Animatic** node renders the whole shot in seconds with timecode,
  prompt, move, energy and keys burnt in; every template has one, and the Director's
  **Previz only** button mutes the render outputs so Queue runs only the previz.
- **Keys track** on the Director (point markers at exact frames), timeline **zoom and scroll**
  for long shots, and **Keyframe Images** for multikeyframing: the Feedback Sampler travels
  through your pictures (`key_pull`, `key_approach`), H3 / LTX Guides anchor them.
- **Look Mix**: detail transfer, colour, flicker cuts or crossfade from a feedback pass onto
  an H3 / LTX render. New looks: disco_diffusion, vqgan_clip, flicker_experimental.
- Template **12 · long shot with key moments** (30 s, installations).
- **Hover help on every input** (one registry, `nodes/tooltips.py`, also in docs/NODES.md).
- **H3 structured prompts**: Camera → Prompt and H3 Shot write the whole Director timeline (look,
  scenes, camera in H3 vocabulary, key events, soundscape, music) in MiniMax H3's native format,
  with the I2VA / FL2VA alignment lines or the full-reference sections.
- H3 templates: **Keyframe Polish** (low-denoise re-paint of the warped keyframes) and **Depth**
  (core Depth Anything 3) blocks. Template 03 uses core Depth Anything 3 too.
- **Restyle**: gives any H3 / LTX / live-action clip the Deforum / AnimateDiff / Disco look with
  an image model, feedback carried along the clip's optical flow. Template **13 · restyle any video**.
- **Upscale (2K / 4K)**: upscale model + exact resize, chunked for long clips.
- MiniMax H3 templates render in two stages: a switchable **H3 Latent Upscale (x2)** block
  (Minimax H3 Latent Upscaler 3D + a short H3 refine at full size), then Upscale 2K in pixels.
- **Workflow Switches**: one switch per group (render groups muted, pass-through groups bypassed,
  dependent outputs muted with them) and ⌖ to jump to a group.
- Every template rebuilt in named blocks (Control, Direction, Previz, Models, Render, Restyle,
  Upscale 2K, Output); H3 templates add a **Live Preview (TAEH3)** block (KJNodes Model Preview
  Override).
- **Camera Export** to After Effects (.jsx), Blender (.py) and JSON; **Camera Import**
  from them, with helper exporters in `tools/`.
- 7 new moves: tilt up/down, crane up, handheld, drift, breathe, vortex.
- Feedback Sampler outputs the tracked depth per frame and a run report; its fine-tuning
  moved to a separate **Render Options** node, so the sampler stays small.
- 13 templates in ComfyUI's template browser, generated from the node definitions.

### Improved
- **Speed by default**: H3 templates ship with the Turbo LoRA on (4 / 8 steps) and the latent
  upscale off; template 11 ships with Restyle off.
- Per-frame loops keep the image model and VAE loaded under `--disable-smart-memory`.
- Upscale `model_use = auto`: the upscale model is skipped when the clip grows less than 2x.
- One shared feedback engine behind the Feedback Sampler, Live Sampler and Storyboard.
- Depth follows the image in 3D, and pseudo-3D replaces the silent freeze without depth.
- Steps scale with the energy, like Deforum (about 2x faster); the run report shows
  seconds per frame and warns when low-VRAM launch flags make ComfyUI reload the model
  every frame.
- Cadence crossfades between keys. Revealed areas are repainted with extra noise.
- Colour anchoring per scene. Lazy prompt travel. Ring buffer in the Live Sampler.
- Deterministic 3D z-buffer on CUDA / MPS / CPU.

### Fixed
- H3 two-stage refine (templates 08, 10, 11): guides and first / last frames were
  reused at the first-pass size and the refine stopped with a shape mismatch. The new
  **H3 Refine Guides** node re-encodes them at the upscaled size.
- Widgets named `mode` collided with the node's own mode in the ComfyUI frontend (mute / bypass
  stopped working on those nodes). Renamed: Camera (keys) `camera_mode`, Look Mix `blend`,
  Symmetry `symmetry`, Audio Curve `combine`. Saved workflows keep their values.
- The pack no longer imports a top-level `core` module (it collided with other packs).
- The 0.x templates `audio_reactive_video`, `deluxe` and `mesmerize` had camera values
  in the wrong fields. The v1 templates are generated, so this cannot recur.
- `feedback_classic` and `hybrid_wan_guides` rendered a static camera (3D move, no depth).

### Removed / deprecated
- 0.x nodes are kept under Difforum/legacy (hidden, deprecated) until 2.0. See
  docs/MIGRATION.md.
- Model Profile / Model Catalog → docs/MODELS.md. Load/Save Video → ComfyUI core
  nodes. Look, Grade, Glow, Glitch, Datamosh → legacy only.
- Media moved to `docs/media/` as small WebP files. The published package is ~40 MB lighter.
