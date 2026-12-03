# Example: thornback

A non-human example: an original four-legged monster (side view, teal skin, two curved horns, purple back plates, long tail),
drawn with local Z-Image Turbo (1 of 3 candidates, 1344x768, 9 steps) and background-removed with rembg isnet-anime
(`source.png`). Qwen-Image-Layered ran once on RunPod with 12 layers (`qwen_layers/`). The parts and bones in `zimage/` are from
a second pass over the same 12 layers with the **semantic split** stage (2026-12-03, no new cloud cost):
`python qwen_pipeline/qwen_pipeline.py run thornback --from pick --to anim`. It stopped at the animation plan; after approval the six
animations were made with `--from anim` (GIFs, sheet and gap stats in [`anims/`](anims), sheet `anim_sheet.jpg`).

Prompt:
> four-legged game monster creature, original design, 2D game monster concept art, full body, strict side view three-quarter,
> standing pose with all four legs spread apart so each leg is clearly visible and separated, thick sturdy legs with clawed
> paws, a long thick tail, a single large curved horn on the head and a row of spiky dorsal fins along the back, teal and purple
> scaly skin, orange belly, yellow eyes, clean flat colors, bold clean outlines, cel shading, plain pure white background,
> no ground shadow, no text

## Why a split stage

Qwen-Image-Layered separates by colour and depth, not by body region. Here layer 10 is head + torso + tail in one piece, the
legs are in layers 1-4 with near / far and front / hind pieces mixed, and layers 0, 7 and 11 are ghosts. With 8 layers the legs
and tail merged into the body; 12 layers only added ghosts. So the layer count is not the lever.

![before / after](compare_split.jpg)

The split stage showed Claude every picked part with its connected pieces numbered on a coordinate grid
([`zimage/split/view_body.png`](zimage/split/view_body.png)) and Claude answered ([`zimage/split/split.json`](zimage/split/split.json)):

- `body` (layers 10, 5, 6) → `head`, `torso`, `tail` with two cut lines (neck behind the skull, tail root behind the hip) and one
  point per region; a stray hoof piece of layer 10 went to `leg_front_near`
  ([`result_body.png`](zimage/split/result_body.png)).
- `far_legs` and `near_legs` → one part per leg by island number; the far front leg and the near hind leg were spread over both
  parts and were merged by giving them the same name.
- `back_plates` → the back plates stay, the small plates on the tail go to `tail` (they swing with it).
- Claude's check of the cut ([`split/result_*.png`](zimage/split)) found nothing to fix.

No boundary model was used (`bcount/` had only the layer count): the cut is cut lines + island numbers + a marker watershed on
the source colours.

## Numbers

| | Before (pick only) | After (pick + split) |
|---|---|---|
| Parts | 6: `back_spikes`, `far_horn`, `legs_far`, `body` (head + torso + tail), `belly_plates`, `legs_near` | 8: `leg_back_far`, `leg_front_far`, `back_plates`, `tail`, `torso`, `head`, `leg_back_near`, `leg_front_near` |
| Head / tail / 4 legs as own parts | no / no / no (6 leg pieces, 2 duplicated) | **yes / yes / yes** |
| Missing (source pixel not covered) | 0.00 % | 0.00 % |
| Colour mismatch | 1.11 % | 1.12 % |
| Assembly MAE vs source | 0.08 | 0.02 |
| True duplicates | 1 pair (`legs_far` / `legs_near`, 40,386 px) | 0 (same-colour overlaps are the painted hidden areas, e.g. 7,357 px of neck under the head) |
| Hidden area painted | 1,724 px by Z-Image | 4,822 px by Z-Image + seam strips: 9,139 px of neck under the head (`torso`), 5,054 px of hip under the tail root (`tail`), 144 px (`back_plates`) |
| Bones (without root) | 27: 6 leg chains + 6 IK | 26: torso chain (3), head, tail (keyed root + 2 physics links), back plate chain (3), 4 legs × 3 bones + 4 foot IK |
| Claude calls to the plan | read, pick, bones + check | + split + split check (71 s) |
| Cost | $0.13 (RunPod 4090, 9 min) + Claude on a subscription | the same Qwen layers, no new cloud cost |

The seam strips (`split/under_*.png`) are the hidden area behind each cut: the neck that continues under the head and the hip
under the tail root. Z-Image painted them mostly as white background here (260 of 9,139 px on the neck), so the strips were filled
with the part's own colour instead (line pixels left out, blurred), so the cut does not open into empty space when the head nods or
the tail swings. Joint hints from the seams: head at (224, 223), tail at (808, 428); Claude put the head and tail pivots there.
Body plan `quadruped` turned on the body-plan bone rules (torso chain).

What is still rough:

- 3.1 % of the source (the cream tail underside, only in a ghost layer that was skipped) is in no layer and goes to the nearest part.
- The seam strips are a plain own-colour fill, not drawn shading; a large head turn shows a smooth teal neck.
- Claude's answer varies between runs (a first run of the same stage gave 9 parts with the tail plates as their own part).
- The animation plan below is the six ideas from `read.json`; it has no key times yet (Claude writes keys only after approval).

## Animation plan (awaiting approval)

| Animation | Plan (`zimage/anim_plan.json`, Korean in the file) |
|---|---|
| idle | the torso breathes slowly up and down, the head nods a little, the tail tip sways slowly |
| move | diagonal leg pairs step in turn, the torso bobs at each step, the tail swings the other way |
| attack (horn ram) | head pulled back in a crouch, then the body charges forward and the head swings up to ram with the horns |
| skill (tail spike swipe) | back plates rise, the torso twists, the long tail swings wide and hits |
| hit | torso and head jolt back, the head tips up, the tail bounces, back to rest |
| death | legs fold, the torso tips to the side and sinks, head and tail drop to the ground, then fade |

Files: `source.png` (transparent), `generated_white_bg.png`, `qwen_sheet.jpg`, `qwen_layers/layer_*.png` (12), `read.json`,
`compare_split.jpg`, and in `zimage/`: `pick_nosplit.json` (pick before the split), `pick.json` (after), `split/` (Claude's view of
`body`, cut results, label maps, seam strips, `split.json`), `parts/*.png`, `zfill.json`, `check.json`, `parts_assembled.jpg`,
`rig_bones.png`, `rig_bones.json`, `spine/skeleton.json` (Spine 4.2 setup pose, no animations), `anim_plan.json` (not approved).
Part labels in the sheet images are in Korean.
