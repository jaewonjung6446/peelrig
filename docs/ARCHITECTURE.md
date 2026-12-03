# Architecture

```
spine.py                  short commands: `spine.py image.png`, `spine.py approve <name>`, `spine.py plan image.png`, `spine.py web`
qwen_pipeline/            stage driver and the Qwen-specific steps
  qwen_pipeline.py        run / qwen-batch / plan / all / estimate; stages read → count → qwen → pick → split → gpt(fill) → check → sheet → anim → render → send
  boundary_count.py       count: boundary map → piece tree → layer count (needs BOUNDARY_MODEL)
  qwen_cloud_run.py       runs ON the cloud pod: Qwen-Image-Layered 4-bit, writes layer_<i>.png
  cloud_gpu.py            RunPod helper: up / push / run / pull / down, idle guard (auto delete)
  semantic_split.py       split: Claude cuts parts that hold several body regions (head + torso + tail, mixed legs) into one part per region
  zfill.py                fill: parts = chosen Qwen layers + source pixels, hidden gaps inpainted with Z-Image Turbo
  zorder.py               z-order fix: in every overlap, the part whose colours match the source goes in front
  qwen_rig.py             anim/render: human-style rig on the parts (prep → rig → skeleton → anim (plan gate) → seam → render)
  jobs.example.json       batch list for `all` (copy to jobs.json)
rigkit/                   rig and animation helpers (trimmed from a larger spine-parts tool)
  settings.py             env > config.toml > defaults (paths, model names, fonts, GPU lock)
  spine_parts.py          bone stage only: Claude places bones, checks them on a drawing, joint caps, cast shadows
  human_rig.py            3-bone limbs, foot IK, physics on loose parts, post-processing of animation keys
  line_bones.py           real bone lengths / rotations for the Spine export (instead of point bones)
  bodyplan.py             body type (biped / blob / serpent / ...) hints for bones and caps
  mesh_skin.py, mesh_ai.py   stretchy weighted meshes so neighbouring parts bend together (no gaps at joints)
  seam_fill.py, edge_clean.py, edges.py, shading.py, part_tidy.py   gap filling at seams, edge clean-up, lit fill
  spine_auto.py           headless rig page driver (Playwright), Claude animation keys, render, Spine 4.2 JSON
  web_ui.py, web_ui.html  local web page (`spine.py web`): upload, live log, plan editor, approve; calls spine.py in a subprocess
  rig_page.py, rig_template.html   single-file rig / animation web page (rig.html) used for preview and export
  boundary_net.py, boundary_label.py   boundary network definition + piece tree, overview drawings
  gpt_img.py              optional OpenAI image edit client (QWEN_FILL=gpt)
  gpulock.py              one GPU job at a time (file lock)
```

## Data flow of one run (`<RUNS_DIR>/qwenbf_<MMDD>_<name>/`)

| Stage | Reads | Writes | Runs on |
|---|---|---|---|
| read | source.png | read.json (caption_en, creature_ko, 6 anims) | Claude CLI |
| count | source.png | bcount/boundary_count.json, boundary_count.jpg, pieces.npy, pieces_overview.png | local GPU (IMG_PY) |
| qwen | source.png, read.json caption | qwen/layer_<i>.png, layer_<i>_up.png, qwen_sheet.jpg, cloud_cost.json | RunPod GPU |
| pick | source, qwen sheet, layers, pieces overview | pick.json (parts: name, layers, z, keep/complete, pieces) | Claude CLI |
| split | pick.json, layers, (pieces.npy) | pick.json (cut parts replaced, `split_groups`, `body_plan`), pick_nosplit.json, split/ (view_*, result_*, <part>.png label maps, under_*.png, split.json, parts_after_split.png) | Claude CLI + CPU |
| gpt (fill) | pick.json, layers, pieces.npy, split/ label maps and underlap strips | parts/<part>.png, zfill.json, parts/<part>_zfill/ (canvas, mask, raw) | local GPU (Z-Image) or OpenAI |
| check | parts | check.json (missing, mismatch, duplicates, MAE, z-order) | CPU |
| sheet | parts | parts_assembled.jpg | CPU |
| anim | parts, pick.json | rig/ (layout.json, plan.json, rig_bones.json, rig_bones.png, rig_project.json, spine/skeleton.json, anim_plan.json) | Claude CLI + local (Playwright) |
| render | rig/rig_project.json (with approved anims) | <anim>.mp4, anims3.mp4, anim_sheet.jpg, render_stats.json, rig/skeleton_anim.json | local (Playwright, ffmpeg) |

## Animation gate

`qwen_rig.anim` never writes animation keys on its own. Without `rig/anim_plan_ok.json` it writes `rig/anim_plan.json`
(the six proposed animations: idle, move, attack, skill, hit, death) and exits with code 3; `qwen_pipeline.py` stops there.
Review the plan, save the approved version as `anim_plan_ok.json` (same format; add `dur` per animation if you want),
then run `python spine.py approve <name>` (or `python qwen_pipeline/qwen_pipeline.py run <name> --from anim`). `QWEN_ANIM_GATE=0` turns the gate off.

## Fill (zfill) in short

1. Coverage of each part = union of its chosen Qwen layers (alpha > 128). A layer shared by several parts is split by the
   boundary pieces given in `pick.json` ("pieces"), nearest seed wins.
2. Visible pixels = for every source pixel, the covering part with the highest z; uncovered source pixels go to the nearest part.
   Visible pixels are copied from the source (source first).
3. Hidden pixels Qwen already painted are kept only inside the source silhouette.
4. Missing area = closing of (visible ∪ Qwen hidden) that lies under a front part and is still empty → Z-Image Turbo inpaint
   (4-bit, 9 steps). Near-white connected to the canvas border becomes transparent; small loose islands are removed.

## Semantic split (2026-12-03)

Qwen-Image-Layered separates by colour and depth, not by body region. On the four-legged `thornback` one layer held head + torso +
tail and the four legs were spread over four layers with near and far pieces mixed; 8 layers merged legs and tail into the body,
12 layers only added ghost layers. So the layer count is not the lever; a step after Qwen decides the body regions.

1. **Ask.** `semantic_split.build_prompt` draws `split/view_<part>.png` for every picked part: the source faded, the part's Qwen
   layers on top, every connected piece ("island") outlined and numbered, a grid in source pixels. Claude answers per part to cut:
   new part names, seeds (island numbers, points `[x, y]`, or boundary piece ids when `bcount/pieces.npy` exists), cut polylines
   across continuous flesh (neck, tail root), junk islands to drop, a back-to-front order of all parts, and the body plan.
   An empty `split` list means nothing changes.
2. **Cut** (`compute_labels`, numpy + OpenCV only, no boundary model needed). Cut lines are extended along their end segments
   until they leave the part, drawn 3 px thick, and the part mask minus the lines falls into connected pieces. A piece with point
   or piece seeds of one new part goes to it; with seeds of several new parts it is divided by a marker watershed on the source
   colours (borders follow drawn outlines); a piece without them takes the owner of the island it lies in; the cut lines and
   leftovers go to the nearest label. A new part that gets almost nothing is merged back and reported as a failure.
3. **Check.** Claude sees `split/result_<part>.png` (regions tinted, real cut lines in red) and the failures, answers ok or one
   corrected answer (`QWEN_SPLIT_REVIEW=0` skips this).
4. **Apply.** The same new name in two cut parts merges them (one leg spread over two Qwen layers). `pick.json` gets the new
   parts (`split_of: [[original part, label]]`, `layers` = union, `joint`), `split_groups` (original layers / pieces / z, label
   map path, cut lines, seams) and `body_plan`; the original pick stays in `pick_nosplit.json` (`--from split` starts from it).
   Generated extra parts keep their place in the order and are re-attached to the biggest new part when their reference was cut.
5. **Fill.** `zfill` covers a cut part as before (whole layers / boundary pieces) and then keeps the pixels with its label
   (`split_coverage`). At every seam the part further back gets an underlap strip (`split/under_<name>.png`,
   `QWEN_SPLIT_UNDERLAP` × √area, 10..64 px) reaching under the front part; it joins the area Z-Image inpaints. Z-Image tends to
   continue the white background there, so when it paints less than half of the strip, the whole strip is filled with the part's
   own colour instead (`bodyplan.own_fill`: nearest own colour without line pixels and near-white, blurred). Either way the neck
   under the head or the hip under the tail root is painted when the front part rotates (`zfill.json`: `seam_underlap_px`,
   `seam_own_fill_px`).
6. **Rig.** `qwen_rig.prep` passes the seam centre as the pivot hint of the cut-off part and a `joints` list to the bone prompt;
   an animal body plan (quadruped, multileg, serpent, bird) turns on the body-plan bone rules (`bodyplan.RIG_RULES`: spine chain on
   the torso, ball-joint pivots at seams). In `human_rig` a body tail (`tail`, not ponytail / coat tail) keeps a keyable root bone
   and only its two links are physics (`PHYS["tail"]`), so a tail swipe can be animated; legs are one-image limbs with 3 bones + IK.

## Rigid props, extra parts, seam fill (2026-12-03)

- **Rigid props.** `pick.json` marks hard objects (`"rigid": true`: weapons, tools, staffs, lanterns). Old runs without the field
  ask Claude once (`rig/props.json`). In the rig they become `"prop": true` parts: one bone (the shape-based strand chain in
  `spine_parts.ensure_chains` is skipped, and chain links an older rig made are removed), 100 % weight on that bone, and left out of
  the stretchy-mesh blending field so they neither bend nor drag the body (`rig_template.html meshW`, `mesh_skin.weights_stretch`).
  A held prop is a child of the hand's end bone, so the grip holds. Animation keys on a prop keep `sx = sy`.
- **Extra parts.** When an animation needs a body part the source does not show at all, `pick` may declare up to three
  (`"extra"` in `pick.json`; `QWEN_EXTRA_PARTS=0` turns it off). `zfill.build_extras` places the reference part (mirrored when
  `flip`) in the declared box and lets Z-Image Turbo redraw inside that shape (`QWEN_EXTRA_STRENGTH`, default 0.65), or draws
  from scratch inside the box without a reference. Debug files: `parts/<name>_extra/`. `check.json` counts them under `extra`
  and leaves them out of missing / duplicate / MAE; z-order fixing keeps their declared place. In the rig they are tagged
  `+generated`, do not pull visible parts in the mesh field, and the animation request lists them.
- **Seam fill.** `seam_fill` measures gaps on the same mesh deformation the rig page draws (`mesh_skin.MeshPose`: the page mesh
  plus a 20 px ring, per-pixel map back to the rest pose), grows parts only into areas hidden at rest and at most
  `SPINE_SEAM_GROW_MAX` px from the original outline. The mesh blending field always comes from the original part shapes
  (`seam_base/`), not the grown ones. Small loose islands that are hidden at rest are removed before seam fill.
- **Fades.** When every part has the same slot alpha (a death fade on `*`), the page draws the body opaque and fades the whole
  picture, so overlapping parts do not show through. Gap metrics ignore slot alpha.
