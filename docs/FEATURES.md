# Features

Everything the Director and the renderers can do, in more detail than the README.

## Looks, Restyle and keys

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

## The Deforum look, rebuilt

![Three feedback flights: Tide, Archive, Garden](media/feedback_flights.webp)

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

The full reference is in **[NODES.md](NODES.md)**. Every node also shows its description inside ComfyUI.
