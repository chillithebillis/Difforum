# Templates

Open them in ComfyUI from **Templates → Difforum**. Not sure where to start? See the short list in the [README](../README.md#which-template-do-i-open).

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
| 26 | `feedback_zimage` | **Classic Deforum loop on Z-Image Turbo**: camera, energy and prompt travel, calm settings (untested on Cloud yet) | Z-Image Turbo + Qwen3 4B + ae VAE |
| 27 | `feedback_flux1_lora` | **Classic Deforum loop on Flux.1 dev + a style LoRA** (untested on Cloud yet) | Flux.1 dev + a style LoRA |
| 28 | `restyle_blender_guide` | **Direct in Blender, paint in Difforum**: a Blender scene's exact depth and line/word mask hold the structure while Z-Image restyles it with prompt travel. Scene builder: `tools/blender/difforum_guide_scene.py` | Z-Image Turbo + Fun ControlNet Union + three guide videos |
| 29 | `restyle_footage_matte` | **Restyle footage with a subject matte**: template 22 plus a black / white matte of the subject (a swing, a hand with a knife) so it keeps its shape and motion while the world changes. Make the matte with SAM 3.1 or `tools/matte_video.py` (rembg) | Z-Image Turbo + Fun ControlNet Union + a matte video |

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

## MiniMax H3 in one picture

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
