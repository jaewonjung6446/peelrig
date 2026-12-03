# Example: thornback

A non-human example: an original four-legged monster (side view, teal skin, two curved horns, purple back plates, long tail),
drawn with local Z-Image Turbo (1 of 3 candidates, 1344x768, 9 steps) and background-removed with rembg isnet-anime
(`source.png`). Run once: `python spine.py thornback.png --name thornback --qwen cloud`, with 12 Qwen layers.
It stopped at the animation plan, which is **awaiting approval** (no animation keys, no GIFs).

Prompt:
> four-legged game monster creature, original design, 2D game monster concept art, full body, strict side view three-quarter,
> standing pose with all four legs spread apart so each leg is clearly visible and separated, thick sturdy legs with clawed
> paws, a long thick tail, a single large curved horn on the head and a row of spiky dorsal fins along the back, teal and purple
> scaly skin, orange belly, yellow eyes, clean flat colors, bold clean outlines, cel shading, plain pure white background,
> no ground shadow, no text

| Metric | Value |
|---|---|
| Qwen layers | 12 (fixed by hand, see below) |
| Parts | 6 (`back_spikes`, `far_horn`, `body`, `belly_plates`, `legs_far`, `legs_near`); `legs_far` and `legs_near` are cut into 3 pieces each |
| Missing | 0.00 % |
| Colour mismatch | 1.11 % |
| Assembly MAE vs source | 0.08 |
| True duplicates | 1 pair (`legs_far` / `legs_near`, 40,386 px: the same leg drawn in both) |
| Bones | 28 (root + 27: three-bone chains for 6 leg pieces, 6 IK targets) |
| Cost | $0.13 (RunPod 4090, 9 min) + Claude calls on a subscription |
| Animations | plan awaiting approval |

What worked and what did not (honest notes):

- Legs: the pipeline made leg bones and leg pieces, but not one clean part per leg. Qwen returned the four legs as two mixed
  layers (front pair, back pair) and the pieces were cut from those, so there are 6 leg pieces / 6 leg chains for 4 legs, two
  of them overlapping duplicates. Moving a single leg works only roughly.
- Head and tail stay inside `body` (Qwen did not separate them), so there is no tail bone and no separate head part;
  only the far horn is its own part.
- An earlier run with the default 8 layers (about $0.15) merged all four legs and the tail into the body: those parts came out
  empty. 12 layers gave the leg pieces above. The layer count was set by writing `bcount/boundary_count.json` (`{"layers": 12}`)
  because the boundary model is not shipped.
- The Qwen step needs a rerun or a manual piece split to get one part per leg. This example shows the limit, not a finished rig.

Files: `source.png` (transparent), `generated_white_bg.png`, `qwen_sheet.jpg`, `qwen_layers/layer_*.png` (12), `read.json`, and in
`zimage/`: `pick.json`, `parts/*.png`, `zfill.json`, `check.json`, `parts_assembled.jpg`, `rig_bones.png`, `rig_bones.json`,
`spine/skeleton.json` (Spine 4.2 setup pose, no animations), `anim_plan.json` (six proposed animations, not approved).
Part labels in the sheet images are in Korean.