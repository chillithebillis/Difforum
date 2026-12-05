# Restyle engines (1.1)

Restyle repaints every frame of a clip and carries the previous painted frame
along the clip's optical flow. The loop is the same for every model; an
**engine** decides how one frame is repainted. Without an engine Restyle uses
the KSampler path (SD 1.5 / SDXL / Flux, optional classic ControlNet).

## Engine · Fun Control (Z-Image Turbo / Qwen Image 2.1)

Structure held per frame at high denoise.

```
UNETLoader z_image_turbo_int8_convrot ─► ModelSamplingAuraFlow (3) ─► Restyle.model
CLIPLoader qwen_3_4b_fp8_mixed (lumina2) ─► CLIPTextEncode ─► Restyle.positive (+ ConditioningZeroOut ─► negative)
VAELoader ae ─► Restyle.vae
ModelPatchLoader Z-Image-Turbo-Fun-Controlnet-Union-2.1-2601-8steps ─► Engine · Fun Control ─► Restyle.engine
depth frames ─► control_1 (0.5)   line / HED frames ─► control_2 (0.35)
```

- Restyle: 8 steps, cfg 1, `res_multistep` or `euler`, scheduler `simple`, denoise 0.7-0.9.
- Control types the Fun Union knows: depth, HED / scribble (use for line art), pose, canny, MLSD, gray.
  Normal maps are not a trained condition.
- Two maps: split the strength (0.5 + 0.35). `end_percent` 0.8 leaves the last steps free for texture.
- The patch is applied to the clean base model on every frame (patches stack otherwise).
- `source_as_inpaint` feeds the frame being painted as the Fun inpaint guide: another way to hold layout at
  high denoise (experimental).
- Lite patches (3 control blocks instead of 15) are faster and hold less.

## Engine · P-H3-Image

P-H3-Image (Pruna, built on MiniMax H3) is distilled to 8 steps with no CFG. There is
no official img2img; the engine starts the distilled schedule part-way on the
encoded frame (a one-frame AV latent), which is how flow models do img2img.

```
UNETLoader minimax_h3_fl2va_pruned_int8_convrot ─► LoRA p-h3-image_lora_bf16 (1.0) ─► MiniMaxH3SigmaShift 1/1 ─► Restyle.model
CLIPLoader p-h3-image_text_encoder (minimax) + VAELoader p-h3-image_vae ─► p-h3-image Conditioning ─► Engine · P-H3 (positive)
```

| Restyle denoise | starts at | steps | feel |
|---|---|---|---|
| ~0.93 | 0.925 | 4 | re-invents (disco flicker) |
| ~0.88 | 0.882 | 3 | deforum morph |
| ~0.81 | 0.810 | 2 | medium restyle |
| ~0.53 | 0.529 | 1 | light (may look soft) |

- There is nothing between 0.53 and 0.81 on the grid. `snap nearest` picks the closest point, `floor` the next one below.
- `euler` makes a frame deterministic for its input (calmer); `er_sde` re-injects noise each step (more boil).
- Width / height on p-h3-image Conditioning: the Restyle working size (multiples of 32). Put `Aspect ratio: 9:16` in the prompt.
- Keep the prompt short; run the prompt upsampler once per scene, not per frame.
- int8 is near-identical to bf16; w4a8 can shift composition between frames (flicker).
- The MiniMax H3 Fun ControlNet does not run on a one-frame latent; structure comes from the frame and the feedback.
- License: MiniMax H3 Community License — check the model card for excluded regions before client work.

## Resume, chunks, ranges, init video

- `cache_name`: every painted frame is written to `output/difforum_cache/<name>/<settings hash>/` as it is made.
  Queue the same graph again after a crash or interrupt: finished frames are read back, the rest is painted.
  On serverless workers the disk may not survive the job; use chunks there.
- `start_frame` / `end_frame` + `prev_frame`: render 0-120, 120-240 ... as separate jobs; wire the last frame
  of the previous chunk into `prev_frame` so the feedback crosses the cut.
- `ranges`: one line per frame range, e.g.
  ```
  0-12: cadence 1 seed fixed feedback 0.1
  13-39: cadence 2 seed per frame denoise 0.85
  ```
  keys: `cadence`, `feedback`, `seed` (fixed / per frame), `denoise`, `hold`. Ranges are inclusive.
- `init_video`: frames to paint from (a Blender beauty pass, a cleaner render) while `video` still drives the
  flow and the colour hold.

## Manifest

**Manifest** writes `<filename_prefix>.models.json` next to the outputs with every checkpoint, diffusion model,
LoRA (with strength), ControlNet, model patch, VAE and text encoder in the graph, the Difforum render settings
and the prompts. Wire the frames into `trigger` so it runs after the render.
