# Architecture

```
spine.py                  short commands: `spine.py image.png`, `spine.py approve <name>`, `spine.py plan image.png`, `spine.py web`
qwen_pipeline/            stage driver and the Qwen-specific steps
  qwen_pipeline.py        run / qwen-batch / plan / all / estimate; stages read → count → qwen → pick → gpt(fill) → check → sheet → anim → render → send
  boundary_count.py       count: boundary map → piece tree → layer count (needs BOUNDARY_MODEL)
  qwen_cloud_run.py       runs ON the cloud pod: Qwen-Image-Layered 4-bit, writes layer_<i>.png
  cloud_gpu.py            RunPod helper: up / push / run / pull / down, idle guard (auto delete)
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
| gpt (fill) | pick.json, layers, pieces.npy | parts/<part>.png, zfill.json, parts/<part>_zfill/ (canvas, mask, raw) | local GPU (Z-Image) or OpenAI |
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
