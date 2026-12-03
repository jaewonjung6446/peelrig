# qwen-spine-rig

<p align="center"><img src="docs/img/hero.gif" width="600" alt="lantern_bot animations: idle, move, attack, skill, hit, death"></p>

Turn **one 2D character image** into **Spine-style cut-out parts and a rigged skeleton**:
Qwen-Image-Layered splits the image into layers, Claude picks and names the parts, Z-Image Turbo fills the hidden areas,
and Claude places the bones (3-bone limbs, IK, physics, stretchy meshes). Animations are made only after you approve a plan.

[한국어 README](README.ko.md)

**[Try in the browser](https://jaewonjung6446.github.io/qwen-spine-rig/)** (interactive rig and animation page, no install) · run your own images locally with the [Web UI](#web-ui)

| Source | Qwen layers | Bones |
|---|---|---|
| <img src="examples/lantern_bot/source.png" height="300"> | <img src="examples/lantern_bot/qwen_sheet.jpg" height="300"> | <img src="examples/lantern_bot/zimage/rig_bones.png" height="300"> |

Note: the Spine 4.2 JSON *with* animations failed to export in this lantern_bot run (a missing page element, fixed on 2026-12-03;
`examples/wrench_wanderer/spine/skeleton_anim.json` is exported with the fix). Gap metrics per animation are in `examples/lantern_bot/zimage/anims/render_stats.json`.

## Pipeline

```mermaid
flowchart LR
    subgraph S1["1 · layers"]
        direction TB
        SRC["source.png"] --> READ["<b>read</b> · Claude<br/>caption, body notes,<br/>6 animation ideas"]
        READ --> COUNT["<b>count</b> · optional<br/>layer count 4–12"]
        COUNT --> QWEN["<b>qwen</b> · cloud GPU<br/>Qwen-Image-Layered<br/>→ N RGBA layers"]
    end
    subgraph S2["2 · parts"]
        direction TB
        PICK["<b>pick</b> · Claude<br/>layers → named parts,<br/>z-order"] --> FILL["<b>fill</b> · local GPU<br/>source pixels +<br/>Z-Image inpaint"]
        FILL --> CHECK["<b>check</b><br/>missing, duplicate,<br/>MAE, z-order fix"]
        CHECK --> SHEET["<b>sheet</b><br/>parts_assembled.jpg"]
    end
    subgraph S3["3 · rig and animation"]
        direction TB
        RIG["<b>anim</b> · Claude bones<br/>3-bone limbs, IK,<br/>physics, mesh"] --> PLAN{{"animation plan<br/>stops here"}}
        PLAN -- "spine.py approve" --> RENDER["<b>render</b><br/>mp4 / gif per animation,<br/>Spine 4.2 JSON"]
    end
    S1 --> S2 --> S3
```

| Stage group | Files in the run folder |
|---|---|
| 1 · layers | `read.json`, `bcount/`, `qwen/layer_*.png`, `qwen_sheet.jpg` |
| 2 · parts | `pick.json`, `parts/*.png`, `zfill.json`, `check.json`, `parts_assembled.jpg` |
| 3 · rig and animation | `rig/rig_bones.png`, `rig/spine/skeleton.json`, `rig/anim_plan.json` → after approval `*.mp4`, `rig/skeleton_anim.json` |

## Quick start

```bash
git clone <this repo> && cd qwen-spine-rig
python -m venv .venv && .venv\Scripts\activate          # Windows (tested); use bin/activate elsewhere
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m playwright install chromium                     # or keep playwright_channel = "chrome"
copy config.example.toml config.toml                      # edit paths if needed
set RUNPOD_API_KEY=...                                    # cloud GPU for Qwen-Image-Layered
claude --version                                          # Claude Code CLI, logged in (subscription or API key)

python spine.py my_char.png          # image -> parts -> bones, stops at the animation plan (~17 min, ~$0.14)
python spine.py approve my_char      # after checking rig/anim_plan.json: animate and render
```

Options: `--layers-from <folder>` uses Qwen layers you already have (`layer_0.png ...`) and skips the cloud GPU;
`--fill gpt` fills hidden areas with the OpenAI API instead of local Z-Image; `--name` sets the run name.
To change the plan first, edit `rig/anim_plan.json`, save it as `rig/anim_plan_ok.json`, then run `approve`.
Dry run (no cost): `python spine.py plan my_char.png`. A stopped run resumes with the same command.

## Web UI

```bash
python spine.py web            # opens http://127.0.0.1:7860/ ; options: --port 7860  --host 127.0.0.1  --no-browser
```

![Web UI](docs/img/web_ui.png)

One page for the whole flow: drop an image (and pick the fill mode, optionally a Qwen layers folder), press **Start**,
watch the live log, look at the layers / parts / bones, edit the animation plan in the table (or as JSON), press
**Approve this plan**, then play the animations and open the interactive `rig.html`. Past runs can be reopened and resumed.

- It only uses the Python standard library and calls `spine.py` in a subprocess, one job at a time. It listens on `127.0.0.1` only
  and serves files from `RUNS_DIR` only.
- Starting a new character uses the cloud GPU (about 17 minutes, $0.14, shown before you start). Stages that already have results are
  skipped, so resuming a finished run costs nothing.
- Tests (no GPU or cloud needed): `python tests/test_web_ui.py`.

<details><summary>Stage by stage (what <code>spine.py</code> runs)</summary>

```bash
python qwen_pipeline/qwen_pipeline.py run my_char --src my_char.png --to count   # read (+ layer count)
python qwen_pipeline/qwen_pipeline.py qwen-batch my_char                          # Qwen layers on one cloud pod
python qwen_pipeline/qwen_pipeline.py run my_char --to anim                       # pick -> fill -> check -> sheet -> bones -> plan
python qwen_pipeline/qwen_pipeline.py run my_char --from anim                     # after anim_plan_ok.json exists
```
More dry runs: `qwen-batch my_char --dry`, `python qwen_pipeline/zfill.py <run> --dry`.
</details>

## Stages

| Stage | What it does | Output | On failure |
|---|---|---|---|
| read | Claude (`claude -p`) reads the image: caption for Qwen, body description, six animations (idle, move, attack, skill, hit, death) | `read.json` | asks again once, then stops |
| count | (optional) boundary map at 768 px → piece tree → layer count = big chunks + half of mid chunks + 1 spare, clamped to 4..12 | `bcount/` | stops with a message if `BOUNDARY_MODEL` is missing |
| qwen | Qwen-Image-Layered 4-bit, 30 steps, 640 px, on one RunPod pod for all queued images; pip and model download once | `qwen/layer_*.png`, `qwen_sheet.jpg` | per-image exit codes; the pod is always deleted, plus an idle guard (20 min) and a pod-side auto stop |
| pick | Claude picks parts (2..16), names, input layers, z, what to keep / complete, which parts are **rigid** (weapons, tools, staffs); with Z-Image fill it also assigns boundary pieces when two parts share a layer. Only when an animation needs a body part the image does not show at all (the far arm hidden behind the body, a hand behind the back, an open mouth, a cape lining) it declares up to 3 **extra parts** (usually none): description, a visible part to copy (optionally mirrored), place, z | `pick.json` | checks names / counts, asks again |
| fill | `QWEN_FILL=zimage` (default): visible pixels copied from the source, hidden gaps inpainted by Z-Image Turbo. `QWEN_FILL=gpt`: OpenAI image edit per part. Extra parts are always drawn locally: the reference part (mirrored if asked) is fitted into the declared box and redrawn by Z-Image inside its shape (strength 0.65, so colours and line style come from the source), or drawn from scratch when there is no reference | `parts/*.png`, `zfill.json`, `parts/<extra>_extra/` | error message with the log |
| check | missing (source pixel not covered), duplicate (same colour drawn by two parts), mismatch, assembly MAE; z-order fixed where the source clearly shows which part is in front. Extra parts are left out of these numbers and counted separately (`extra`: size, pixels visible at rest, pixels outside the source) and framed orange in the sheet | `check.json` | z-order fix is reverted if MAE gets worse |
| sheet | parts sheet + source + assembled | `parts_assembled.jpg` | – |
| anim | human-style rig (`qwen_rig.py`): parts → Claude bones → 3-bone limbs, foot IK, physics, joint caps, shadows; rigid parts get one bone (no chain, no mesh blending, child of the holding hand) → Spine setup JSON → **animation plan gate** | `rig/` | exit code 3 = waiting for plan approval |
| render | seam fill (parts grown into hidden areas where the mesh actually opens) → frames from the rig page (Playwright) → mp4 per animation, `anims3.mp4`, `anim_sheet.jpg`, gap metrics (fades ignored), Spine 4.2 JSON with animations | `*.mp4`, `rig/skeleton_anim.json` | Spine export failure does not drop the videos |
| send | optional `SEND_HOOK <file> <caption>` | `sent.txt` | – |

Existing results are skipped, so the same command resumes a stopped run. `--from <stage>` redoes from that stage
(older results are renamed to `*.old_<time>`).

## Settings

Environment variable > `config.toml` > default. See [`config.example.toml`](config.example.toml).

| Variable | Default | Meaning |
|---|---|---|
| `IMG_PY` | current Python | interpreter with torch / diffusers / playwright for GPU stages |
| `FFMPEG` | `ffmpeg` on PATH | video encoding in render |
| `RUNS_DIR` | `<repo>/runs` | run folders, `pipeline.log`, `cost_log.jsonl` |
| `HF_HOME` | HF default | model cache |
| `QP_CLAUDE` | `opus` | model passed to `claude -p --model` |
| `QWEN_FILL` | `zimage` | `zimage` (local) or `gpt` (OpenAI API, needs `OPENAI_API_KEY`) |
| `QWEN_LAYERS_AUTO` | `0` | `1` = layer count from the boundary model (needs `BOUNDARY_MODEL`) |
| `BOUNDARY_MODEL` | – | boundary_net checkpoint (not shipped) |
| `ZFILL_LORA` | – | optional Z-Image LoRA for the fill (not shipped) |
| `QWEN_STAMP` | today `MMDD` | run folder suffix, keep it fixed when a run crosses midnight |
| `QWEN_CLOUD_GPU` / `QWEN_CLOUD_SECURE` | `4090` / `1` | RunPod GPU type(s), secure cloud |
| `RUNPOD_API_KEY` / `RUNPOD_KEY_FILE` / `RUNPOD_SSH_KEY` | – / `~/.runpod_key` / `~/.ssh/id_ed25519` | cloud access |
| `QWEN_RIG` | `human` | `simple` = one bone per part, whole-part affine (older rig) |
| `QWEN_ANIM_GATE` | `1` | `0` = animate without a plan approval |
| `QWEN_ZORDER` / `QWEN_ZORDER_REG` | `1` / `1` | z-order fix / shift-compensated z-order vote |
| `QWEN_RIG_SPLIT` | `1` | split a part with separate islands (two legs in one layer) into one part per island |
| `QWEN_BCOUNT_THETA` / `_SPARE` / `_SIDE` | `0.7` / `1` / `768` | layer count rule |
| `QWEN_ZFILL_ISLAND` / `QWEN_ZFILL_ISLAND_RATIO` | `1` / `0.01` | remove loose inpaint islands smaller than this share of the part |
| `QWEN_KEEP_BG` | `0` | `1` = keep the background as parts (card illustrations) |
| `QWEN_PAD` | `0.2` | render margin (simple rig) |
| `QWEN_EXTRA_PARTS` | `1` | `0` = never ask for or draw extra parts (parts not visible in the source) |
| `QWEN_EXTRA_STRENGTH` | `0.65` | how much Z-Image may redraw the mirrored / copied reference of an extra part (1 = from scratch) |
| `QWEN_RIGID_PROPS` | `1` | `0` = no rigid props (weapons and tools then bend with the mesh like before) |
| `SPINE_SEAM_MESH` / `SPINE_SEAM_GROW_MAX` / `SPINE_SEAM_STEP` | `1` / `16` / `2` | seam fill measures gaps on the same stretchy mesh as the rig page (`0` = old rigid estimate); grown pixels stay within this many px of the original outline; measure every n-th frame |
| `SPINE_MESH_FIELD_BASE` | `1` | joint blending field from the original part shapes, not the seam-grown ones |
| `SPINE_FLASH_MAX` | `0.45` | strongest hit flash (slot flash) |
| `PLAYWRIGHT_CHANNEL` | `chrome` | `chromium` to use Playwright's bundled browser |
| `GPU_LOCK` | temp dir | lock file so only one GPU job runs at a time |
| `SEND_HOOK` | – | command for `--send` |

## Requirements

Full list in [REQUIREMENTS.md](REQUIREMENTS.md). Short version:

- **OS**: tested on Windows 11 (x64). Linux should work (paths and the GPU lock are portable) but is untested.
- **Python**: 3.11+ (tested 3.13.5).
- **Local GPU**: NVIDIA with CUDA, **8 GB VRAM** is enough (tested RTX 3070 8 GB). Z-Image Turbo 4-bit with CPU offload
  uses about 6 GB; the boundary model about 1 GB. 32 GB system RAM recommended (offload).
- **Cloud GPU**: RunPod account with credit; RTX 4090 24 GB (secure cloud, about $0.89/h) for Qwen-Image-Layered 4-bit.
- **Disk**: about 30 GB for the Hugging Face cache (Z-Image Turbo) + ~50 MB per run. The pod uses a 30 GB disk.
- **CLI**: [Claude Code](https://docs.claude.com/en/docs/claude-code) (`claude`) logged in — a Claude subscription or API key.
  Optional: OpenAI API key for `QWEN_FILL=gpt`. `ssh` and `tar` on PATH (cloud transfer). ffmpeg for render.
  Google Chrome or `playwright install chromium`.

## Example: `examples/lantern_bot`

An original character made for this repository with local Z-Image Turbo. It was run twice from the same source, the same
11 Qwen layers (cloud run once) and the same part list (`pick.json`); only the fill step differs:
`QWEN_FILL=zimage` (local, free) and `QWEN_FILL=gpt` (OpenAI image edit, low quality). No fill LoRA. Files:
[`examples/lantern_bot/zimage`](examples/lantern_bot/zimage) and [`examples/lantern_bot/gpt`](examples/lantern_bot/gpt).

![Z-Image fill vs GPT fill](examples/lantern_bot/compare_zimage_vs_gpt.jpg)

| Metric | Z-Image fill | GPT fill |
|---|---|---|
| Qwen layers (boundary count) | 11 (2 skipped as silhouette / blob) | same layers |
| Parts | 10 | 11 (check step added `strap_plate`) |
| Missing (source pixel not covered) | 0.00 % | 0.34 % |
| True duplicates (left after check) | 0 pairs (9 small overlaps) | 0 pairs (5 small overlaps) |
| Colour mismatch | 1.66 % | 3.08 % |
| Assembly MAE vs source | 0.0 (visible pixels copied from the source) | 9.4 (parts are redrawn) |
| Hidden area in parts (sum of part pixels minus assembled silhouette) | 299,126 px | 204,888 px |
| Newly painted by the fill model | 4,250 px in 3 parts | whole parts redrawn (676,748 px) |
| Bones | 26 | 28 |
| Time: fill + check | 4.2 min (incl. ~3 min model load, local RTX 3070) | 2.7 min (36 s GPT, 128 s Claude review + 4 redo calls) |
| Cost | $0 (the shared Qwen cloud step was $0.14) | **$0.61** (14 GPT calls) + the same $0.14 |

How they differ in the figure:

- Z-Image keeps the source exactly (MAE 0), but the parts keep what Qwen left behind: `back_arm` still carries a ghost of the
  helmet, `head` has a cyan patch where the eye sits, `backpack` has a dark blob, and hidden areas are mostly not completed
  (only 4,250 px painted), so `body` is a cut-out shape.
- GPT gives cleaner and more complete parts (whole egg body, plain helmet dome, no helmet ghost in `back_arm`), but it redraws
  them: outlines, scarf and strap size change slightly, MAE 9.4, and small gaps appear (0.34 % missing). Assembly differs visibly
  from the source.
- So Z-Image is better when the rest pose must match the source and the parts only need to be good enough; GPT is better when you
  want complete parts to move apart and accept some drift and a small API cost. One character, one run each, so this is not a benchmark.

## Example: `examples/wrench_wanderer`

A second original character, a human this time (anime style, hooded cape, oversized wrench staff), drawn with local Z-Image Turbo
(1 of 3 candidates, 768x1344) and run once with the default settings (`python spine.py wrench.png --name wrench_wanderer`).
The animation plan was approved as proposed (`anim_plan_ok.json`) and animated with `python spine.py approve wrench_wanderer`.

| Source | Parts (assembled) | Bones |
|---|---|---|
| <img src="examples/wrench_wanderer/source.png" height="300"> | <img src="examples/wrench_wanderer/parts_assembled.jpg" height="300"> | <img src="examples/wrench_wanderer/rig_bones.png" height="300"> |

| Metric | Value |
|---|---|
| Qwen layers (boundary count) | 12 (6 skipped as silhouette / blob layers) |
| Parts | 9 (cape, 2 legs, 2 arms, body, head, pouch, wrench) |
| Missing (source pixel not covered) | 0.00 % |
| True duplicates | 1 pair (`body` / `waist_pouch`, 3,241 px: the pouch drawn over the body) |
| Colour mismatch | 2.43 % |
| Assembly MAE vs source | 0.0 |
| Newly painted by the fill model | 12,470 px |
| Bones | 27 (3-bone arms and legs, foot / hand IK, cape chain) |
| Time to the animation plan | about 19 min (cloud pod 12 min) |
| Cost | $0.18 (RunPod 4090) + Claude calls on a subscription |
| Animations | 6 from the approved plan; rigid props: `wrench`, `waist_pouch` |
| Time for the animations | about 13 min (Claude keys 3.5 min, seam fill 5.5 min, render 2.5 min), no cloud cost |

| idle | move | attack | skill | hit | death |
|---|---|---|---|---|---|
| <img src="examples/wrench_wanderer/anims/idle.gif" width="120"> | <img src="examples/wrench_wanderer/anims/move.gif" width="120"> | <img src="examples/wrench_wanderer/anims/attack.gif" width="120"> | <img src="examples/wrench_wanderer/anims/skill.gif" width="120"> | <img src="examples/wrench_wanderer/anims/hit.gif" width="120"> | <img src="examples/wrench_wanderer/anims/death.gif" width="120"> |

The first animation of this character (before the 2026-12-03 fixes, left in
[`anims/before_after.jpg`](examples/wrench_wanderer/anims/before_after.jpg)) bent the metal wrench like a rope, let the hand slip
off it, showed loose strips of the grown cape, flashed the first hit frame almost white and let the parts show through each other
during the death fade. Causes and fixes: the wrench got a strand bone chain from its long thin shape and was blended into the body
and cape by the stretchy-mesh field (now rigid props: one bone, no blending); the seam fill measured gaps with every part moved
rigidly, not with the mesh the page draws, and grew the cape by 55k px (now measured on the mesh, at most 16 px from the outline);
small source islands of the sleeve sat in the body part (now moved to the touching part); hit flash 0.8 (now at most 0.45, not on
frame 0); per-part fade (now the whole body fades). Gap per mille, measured the same way for both (wrench and pouch hidden, slot
colours off): idle 3.31 → 5.06, move 8.54 → 5.91, attack 5.51 → 7.49, skill 14.55 → 16.42, hit 6.18 → 5.27, death 15.33 → 12.45.
The keys were made again by Claude from the same plan, so the motions differ too; the numbers are only a rough guide.

Files: [`examples/wrench_wanderer`](examples/wrench_wanderer) (`source.png`, `qwen_sheet.jpg`, `parts/`, `parts_assembled.jpg`,
`rig_bones.png` (bones before the wrench chain was removed), `spine/skeleton.json`, `spine/skeleton_anim.json` + `spine/parts/`
(Spine 4.2 with animations), `check.json`, `anim_plan.json`, `anim_plan_ok.json`, `anims/`). Part labels in the sheet images are in Korean.

## Example: `examples/thornback`

A non-human example: an original four-legged monster (side view, two curved horns, back plates, long tail), drawn with local
Z-Image Turbo and run once (`python spine.py thornback.png --name thornback --qwen cloud`, 12 Qwen layers). The run stopped at the
animation plan, which is **awaiting approval** (no animation keys, no GIFs yet).

| Source | Parts (assembled) | Bones |
|---|---|---|
| <img src="examples/thornback/source.png" height="200"> | <img src="examples/thornback/zimage/parts_assembled.jpg" height="200"> | <img src="examples/thornback/zimage/rig_bones.png" height="200"> |

| Parts | Missing | Assembly MAE | Bones | Cost | Animations |
|---|---|---|---|---|---|
| 6 (legs cut into 6 pieces) | 0.00 % | 0.08 | 28 (6 leg chains + IK) | $0.13 | plan awaiting approval |

Limit shown honestly: the legs became separate bones and pieces, but not one clean part per leg (Qwen returned the front pair and
back pair mixed), and head and tail stay inside `body`. Details: [`examples/thornback`](examples/thornback).
## Known limitations

- Qwen layers are made at 640 px and scaled up to the source size, so edges can be off by about 0.5 %.
- The duplicate metric is "same place, same colour", so a correctly completed hidden area that matches the neighbour
  (wood behind wood) is also counted; values below 0.5 are judged by eye.
- Z-Image fill can leave small specks; loose islands are removed, but a fill can still differ in style from the source.
- `count` needs a boundary model checkpoint that is not distributed here. Without it use a fixed layer count (8) or set
  `layers` per job in `jobs.json`.
- Animations only rotate / move / scale / fade parts and bend the weighted meshes; no new effect drawings.
- Extra parts (drawn for body parts the source does not show) follow the reference shape closely (a mirrored fist stays a fist at
  the default strength) and a part drawn without a reference may not match the intended piece; check `parts_assembled.jpg`.
- Thin gaps can still open where a cape edge meets a moving leg; seam fill grows parts at most 16 px from their outline.
- The animation plan must be approved by a person before keys are made (by design).
- Each image calls Claude about 3–6 times (read, pick, bones + bone check, later animation).

## Cost and time (measured on the example, 2026-12-03)

| Step | Time | Cost |
|---|---|---|
| read (Claude) | 17 s | subscription |
| count (boundary model, RTX 3070) | 10 s | – |
| qwen, 11 layers (RunPod 4090 secure, incl. pod start, pip, model download) | 10 min (Qwen itself 5.3 min) | **$0.14** |
| pick (Claude) | 92 s | subscription |
| fill (Z-Image Turbo, RTX 3070, incl. ~3 min model load) | 4.2 min | – |
| check + sheet | 6 s | – |
| rig: bones + bone check (Claude, 2 calls), caps, shadows, Spine setup JSON | 72 s | subscription |
| **total to the animation plan** | **about 17 min** | **$0.14** + 4 Claude calls |

With `QWEN_FILL=gpt` add about $0.04 per GPT call (low quality, 1024 px): 14 calls = $0.61 on the example, no extra pod time.

Several images share one pod in `qwen-batch` (setup ~5 min once, then ~5 min per image).

## License

Code and the example: [Apache-2.0](LICENSE). Models, APIs and Spine have their own terms — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). **Opening the results in the Spine Editor needs your own Spine Editor license.**
