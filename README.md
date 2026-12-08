# PeelRig

<p align="center"><img src="docs/img/hero.gif" width="600" alt="lantern_bot animations: idle, move, attack, skill, hit, death"></p>

Turn **one 2D character image** into **Spine-style cut-out parts and a rigged skeleton**:
Qwen-Image-Layered splits the image into layers, Claude picks and names the parts and cuts the ones that still hold several
body regions (head + torso + tail, mixed legs) into one part per region, Z-Image Turbo fills the hidden areas,
and Claude places the bones (3-bone limbs, IK, physics, stretchy meshes). Animations are made only after you approve a plan.

[한국어 README](README.ko.md)

**[Try in the browser](https://jaewonjung6446.github.io/peelrig/)** (interactive rig and animation page, no install) · run your own images locally with the [Web UI](#web-ui)

| Source | Qwen layers | Bones |
|---|---|---|
| <img src="examples/lantern_bot/source.png" height="300"> | <img src="examples/lantern_bot/qwen_sheet.jpg" height="300"> | <img src="examples/lantern_bot/zimage/rig_bones.png" height="300"> |

Note: the Spine 4.2 JSON *with* animations failed to export in this lantern_bot run (a missing page element, fixed on 2026-12-03). Gap metrics per animation are in `examples/lantern_bot/zimage/anims/render_stats.json`.

## Pipeline

```mermaid
flowchart LR
    subgraph S1["1 · layers"]
        direction TB
        SRC["source.png"] --> READ["<b>read</b> · Claude<br/>caption, body notes,<br/>6 animation ideas"]
        READ --> COUNT["<b>count</b> · optional<br/>layer count 4–12"]
        COUNT --> QWEN["<b>qwen</b> · your GPU or RunPod<br/>Qwen-Image-Layered<br/>→ N RGBA layers"]
    end
    subgraph S2["2 · parts"]
        direction TB
        PICK["<b>pick</b> · Claude<br/>layers → named parts,<br/>z-order"] --> SPLIT["<b>split</b> · Claude<br/>one part per body region:<br/>head, tail, each leg"]
        SPLIT --> FILL["<b>fill</b> · local GPU<br/>source pixels +<br/>Z-Image inpaint"]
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
| 2 · parts | `pick.json`, `split/`, `parts/*.png`, `zfill.json`, `check.json`, `parts_assembled.jpg` |
| 3 · rig and animation | `rig/rig_bones.png`, `rig/spine/skeleton.json`, `rig/anim_plan.json` → after approval `*.mp4`, `rig/skeleton_anim.json` |

## Quick start

```bash
git clone <this repo> && cd peelrig
python -m venv .venv && .venv\Scripts\activate          # Windows (tested); use bin/activate elsewhere
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m playwright install chromium                     # or keep playwright_channel = "chrome"
copy config.example.toml config.toml                      # edit paths if needed
set RUNPOD_API_KEY=...                                    # optional: only if your GPU is too small for Qwen (see below)
claude --version                                          # Claude Code CLI, logged in (subscription or API key)

python spine.py my_char.png          # image -> parts -> bones, stops at the animation plan (~17 min, ~$0.14)
python spine.py approve my_char      # after checking rig/anim_plan.json: animate and render
```

Where Qwen-Image-Layered runs: `--qwen auto` (default) uses your own GPU when it has at least 16 GB of VRAM and
RunPod otherwise (only if `RUNPOD_API_KEY` is set); `--qwen local` / `--qwen cloud` force one. **RunPod is optional.**

Options: `--layers-from <folder>` uses Qwen layers you already have (`layer_0.png ...`) and skips the Qwen step;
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
- Starting a new character runs Qwen on your GPU, or on RunPod if your GPU is too small (about 17 minutes, $0.14, shown before you start). Stages that already have results are
  skipped, so resuming a finished run costs nothing.
- Tests (no GPU or cloud needed): `python tests/test_web_ui.py`.

<details><summary>Stage by stage (what <code>spine.py</code> runs)</summary>

```bash
python qwen_pipeline/qwen_pipeline.py run my_char --src my_char.png --to count   # read (+ layer count)
python qwen_pipeline/qwen_pipeline.py qwen-batch my_char                          # Qwen layers: your GPU or one RunPod pod
python qwen_pipeline/qwen_pipeline.py run my_char --to anim                       # pick -> split -> fill -> check -> sheet -> bones -> plan
python qwen_pipeline/qwen_pipeline.py run my_char --from split --to anim          # redo only the semantic split (and what follows)
python qwen_pipeline/qwen_pipeline.py run my_char --from anim                     # after anim_plan_ok.json exists
```
More dry runs: `qwen-batch my_char --dry`, `python qwen_pipeline/zfill.py <run> --dry`.
</details>

## Stages

| Stage | What it does | Output | On failure |
|---|---|---|---|
| read | Claude (`claude -p`) reads the image: caption for Qwen, body description, six animations (idle, move, attack, skill, hit, death) | `read.json` | asks again once, then stops |
| count | (optional) boundary map at 768 px → piece tree → layer count = big chunks + half of mid chunks + 1 spare, clamped to 4..12 | `bcount/` | stops with a message if `BOUNDARY_MODEL` is missing |
| qwen | Qwen-Image-Layered 4-bit, 30 steps, 640 px, on your GPU (`QWEN_RUNNER=local`) or on one RunPod pod for all queued images (`cloud`); `auto` picks by VRAM | `qwen/layer_*.png`, `qwen_sheet.jpg` | per-image exit codes; the pod is always deleted, plus an idle guard (20 min) and a pod-side auto stop |
| pick | Claude picks parts (2..16), names, input layers, z, what to keep / complete, which parts are **rigid** (weapons, tools, staffs); with Z-Image fill it also assigns boundary pieces when two parts share a layer. Only when an animation needs a body part the image does not show at all (the far arm hidden behind the body, a hand behind the back, an open mouth, a cape lining) it declares up to 3 **extra parts** (usually none): description, a visible part to copy (optionally mirrored), place, z | `pick.json` | checks names / counts, asks again |
| split | Qwen splits by colour and depth, not by body region, so one picked part can hold head + torso + tail, or one leg can be spread over two parts. Claude sees each part with its connected pieces numbered on a coordinate grid and, only where a region must move on its own, names the new parts and gives seeds (island numbers, points, or boundary pieces when `bcount/pieces.npy` exists) and cut lines across continuous flesh (neck, tail root). The cut runs on CPU (cut lines + marker watershed on the source colours, **no boundary model needed**); Claude checks the result once. Same name in two parts = merged. The part behind each seam gets an underlap strip for the fill; seam centres become joint hints for the bones. Nothing changes when Claude says nothing needs cutting | `split/`, `pick.json` (`pick_nosplit.json` = before) | a new part that gets almost nothing is merged back and shown to Claude in the check |
| fill | `QWEN_FILL=zimage` (default): visible pixels copied from the source, hidden gaps inpainted by Z-Image Turbo. `QWEN_FILL=gpt`: OpenAI image edit per part. Extra parts are always drawn locally: the reference part (mirrored if asked) is fitted into the declared box and redrawn by Z-Image inside its shape (strength 0.65, so colours and line style come from the source), or drawn from scratch when there is no reference. Parts from the split stage also get the underlap strip behind their seam painted (neck under the head, hip under the tail root): by Z-Image, or with the part's own colour where Z-Image leaves it empty | `parts/*.png`, `zfill.json`, `parts/<extra>_extra/` | error message with the log |
| check | missing (source pixel not covered), duplicate (same colour drawn by two parts), mismatch, assembly MAE; z-order fixed where the source clearly shows which part is in front. Extra parts are left out of these numbers and counted separately (`extra`: size, pixels visible at rest, pixels outside the source) and framed orange in the sheet | `check.json` | z-order fix is reverted if MAE gets worse |
| sheet | parts sheet + source + assembled | `parts_assembled.jpg` | – |
| anim | human-style rig (`qwen_rig.py`): parts → Claude bones → 3-bone limbs, foot IK, physics, joint caps, shadows; rigid parts get one bone (no chain, no mesh blending, child of the holding hand); animal body plans from the split stage add body-plan bone rules (torso chain, pivots on the cut seams), and a body `tail` keeps a keyable root bone (only its links are physics) → Spine setup JSON → **animation plan gate** | `rig/` | exit code 3 = waiting for plan approval |
| render | seam fill (parts grown into hidden areas where the mesh actually opens) → frames from the rig page (Playwright) → mp4 per animation, `anims3.mp4`, `anim_sheet.jpg`, gap metrics (fades ignored), Spine 4.2 JSON with animations | `*.mp4`, `rig/skeleton_anim.json` | Spine export failure does not drop the videos |
| send | optional `SEND_HOOK <file> <caption>` | `sent.txt` | – |

**Part motion modes (rotate or bend).** Before the animation request, Claude looks at the source and every part image and labels
each part `rigid` (shell, armour, stone, metal, wood, weapons, horns, claws, hard leg segments: animated by whole-part rotation,
joints hidden by overlap) or `bend` (flesh, cloth, hair, feathers, tails, stems, liquids: the mesh bends, chain links follow one
after another, compact blobs squash and stretch). The list goes into the animation request and into `anim_plan.json`, so you see
it when you approve the plan (`qwen_pipeline/part_mode.py`, result `rig/part_mode.json`, cached by the part images). Measured on one
mixed hard/soft test character (2 runs each, same approved plan): mean gap 5.0 per mille without it, 3.6 with it.
`QWEN_PART_MODE_MESH=1` also gives rigid parts one-bone mesh weights; it roughly halves how much hard parts bend
but feet with IK slide more (foot keep 0.55 to 0.35), so it is off by default.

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
| `QWEN_RUNNER` | `auto` | where Qwen-Image-Layered runs: `local` (your GPU), `cloud` (RunPod), `auto` = local if VRAM ≥ `QWEN_LOCAL_MIN_VRAM`, else RunPod when a key is set, else local with offload |
| `QWEN_LOCAL_MIN_VRAM` | `16` | GB of VRAM for `auto` to run locally |
| `QWEN_LOCAL_OFFLOAD` | `auto` | `none` (≥ 22 GB), `model` (≥ 14 GB), `sequential` (smaller, slow); `auto` picks by VRAM |
| `QWEN_CLOUD_GPU` / `QWEN_CLOUD_SECURE` | `4090` / `1` | RunPod GPU type(s), secure cloud |
| `RUNPOD_API_KEY` / `RUNPOD_KEY_FILE` / `RUNPOD_SSH_KEY` | – / `~/.runpod_key` / `~/.ssh/id_ed25519` | cloud access (optional) |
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
| `QWEN_SEMANTIC_SPLIT` | `1` | `0` = no split stage (parts stay one per picked Qwen layer group). On, Claude still leaves the pick unchanged when nothing needs cutting |
| `QWEN_SPLIT_REVIEW` | `1` | `0` = skip the one check call after the cut |
| `QWEN_SPLIT_UNDERLAP` | `0.18` | depth of the strip painted behind each seam, × √(smaller part area), 10..64 px |
| `QWEN_RIGID_PROPS` | `1` | `0` = no rigid props (weapons and tools then bend with the mesh like before) |
| `QWEN_PART_MODE` | `1` | `0` = no part motion modes (the animation request does not say which parts rotate and which bend) |
| `QWEN_PART_MODE_MESH` | `0` | `1` = rigid parts from the part modes get one-bone mesh weights (neighbours still follow them); feet with IK may slide |
| `PART_MODE_MODEL` | `QP_CLAUDE` | Claude model for the part modes |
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
- **Local GPU**: NVIDIA with CUDA. Everything except Qwen runs on **8 GB VRAM** (tested RTX 3070 8 GB): Z-Image Turbo 4-bit
  with CPU offload uses about 6 GB, the boundary model about 1 GB. 32 GB system RAM recommended (offload).
- **Qwen-Image-Layered** (one of these):
  - **your GPU, 16 GB+ VRAM** (24 GB runs without offload) — free. The 4-bit worker is the same script the cloud runs;
    the local path is new and has not been timed on a 16 / 24 GB card yet (the example was made on the cloud).
  - **RunPod (optional)** — account with credit, RTX 4090 24 GB secure cloud, about $0.89/h ($0.14 per character).
  - **neither** — bring your own layers with `--layers-from` (any tool that writes `layer_0.png ...`).
- **Disk**: about 30 GB for the Hugging Face cache (Z-Image Turbo) + ~50 MB per run. The pod uses a 30 GB disk.
- **CLI**: [Claude Code](https://docs.claude.com/en/docs/claude-code) (`claude`) logged in — a Claude subscription or API key.
  Optional: OpenAI API key for `QWEN_FILL=gpt`. `ssh` and `tar` on PATH (only for RunPod). ffmpeg for render.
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
- A second case (2026-12-08, a game monster we cannot publish): a tree stump covered by about ten overlapping mushrooms. Qwen
  layers were full of holes. With Z-Image fill the `body` kept holes where the stump top was hidden, the far arm carried pieces of
  mushrooms and body edge, and a cap part kept a stray outline arc. With GPT fill (12 calls, $0.52, same layers and `pick.json`)
  every part came out whole and clean, judged by eye on the part sheet. When many objects cover the main body, use `QWEN_FILL=gpt`.

## Example: `examples/thornback`

A non-human example: an original four-legged monster (side view, two curved horns, back plates, long tail), drawn with local
Z-Image Turbo, 12 Qwen layers from one RunPod run ($0.13). Qwen put head + torso + tail in one layer and mixed the four legs over
four layers, so the first pass (pick only) gave a `body` with head and tail inside and 6 overlapping leg pieces. The **split** stage
was then run on the same layers (`--from pick`, no new cloud cost): Claude cut the body at the neck and the tail root, sorted the leg
pieces into one part per leg and merged the leg pieces that Qwen had spread over two layers. After the animation plan was approved,
Claude wrote the six animations (about 7 minutes, `--from anim`):

| idle | move | attack |
|---|---|---|
| ![](examples/thornback/anims/idle.gif) | ![](examples/thornback/anims/move.gif) | ![](examples/thornback/anims/attack.gif) |
| **skill** | **hit** | **death** |
| ![](examples/thornback/anims/skill.gif) | ![](examples/thornback/anims/hit.gif) | ![](examples/thornback/anims/death.gif) |

Max gap per animation (permil of the body area): idle 1.15, move 5.86, attack 1.59, skill 3.00, hit 1.34, death 3.89
(`examples/thornback/anims/render_stats.json`). Spine 4.2 JSON with animations: `examples/thornback/anims/skeleton_anim.json`.

![before / after the split](examples/thornback/compare_split.jpg)

| | Parts | Head / tail / 4 legs separate | Missing | Assembly MAE | True duplicates | Bones |
|---|---|---|---|---|---|---|
| before (pick only) | 6 | no / no / no (6 leg pieces) | 0.00 % | 0.08 | 1 pair (40,386 px) | 27 + root |
| **after (pick + split)** | **8** | **yes / yes / yes** | 0.00 % | 0.02 | 0 | 26 + root (tail root keyable, legs 3 bones + IK) |

No boundary model was used for the cut. The neck under the head and the hip under the tail root are painted (seam strips).
Still rough: 3.1 % of the source (the tail underside, only in a skipped ghost layer) goes to the nearest part, and the seam strips
are a plain own-colour fill. Details, the cut images and the animation plan:
[`examples/thornback`](examples/thornback).

## How it compares

Open projects that also go from one illustration to a Spine rig (checked 2026-12-03, star counts from GitHub):

| | **PeelRig** (this) | [OCS](https://github.com/sleeeppy/OCS) | [spine-animation-ai](https://github.com/GenielabsOpenSource/spine-animation-ai) | [See-through](https://github.com/shitagaki-lab/see-through) |
|---|---|---|---|---|
| Input | one image | one image | separated part PNGs (or Gemini split) | one anime image |
| Works on | **any subject**: robots, monsters, animals, props (Claude names the parts per image) | anime-style people (uses See-through) | anything you already cut into parts | **anime-style people** (23 fixed body-part tags, trained on Live2D models) |
| Layer split | Qwen-Image-Layered + Claude picks / names parts | See-through | Gemini sprite sheet + connected components | its own model (SIGGRAPH 2026) |
| Hidden areas behind parts | **filled** (Z-Image inpaint or GPT) | not filled | not filled | partly (2.5D layers) |
| Bones | Claude places them, 3-bone limbs, IK, physics | you drag joints | SIFT/RANSAC positions + JSON | – (layers only) |
| Animations | 6 (idle, move, attack, skill, hit, death), **plan approved by a person first** | presets (idle, walk, wave, jump, turn_head) | Claude writes keys (idle, walk, run, attack, ...) | – |
| Output | Spine 4.2 JSON, mp4 / gif, rig web page | Spine 4.2 JSON + atlas + HTML preview | Spine 4.2 JSON + atlas + HTML preview | PSD layers |
| Measured quality | missing / duplicate / colour mismatch / MAE per run | – | – | paper metrics |
| GPU | 8 GB + 16 GB for Qwen locally, or RunPod | 8–16 GB (offload) or Apple Silicon | none (APIs) | GPU |
| Needs | Claude Code CLI | – | Claude (or Gemini for the split) | – |
| License | **Apache-2.0** | Apache-2.0 | PolyForm **Noncommercial** | Apache-2.0 |
| Stars | new | 5 | 867 | 6,026 |

Where this one is different: it is not tied to human anatomy (Qwen-Image-Layered is a general layer model and the part list is decided per image, so game monsters and props work), it fills what is hidden behind other parts so parts can move apart, it reports numbers for every
run, and animation keys are only made from a plan a person approved. Where others are ahead: OCS lets you fix bones by hand in
the browser and runs on Apple Silicon; spine-animation-ai needs no local GPU and has a reskin tool; See-through is a peer-reviewed
layer model. None of these were run side by side on the same image, so this table compares features, not quality.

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
- The split stage places cut lines from coordinates Claude reads on a grid, so a cut can sit a few pixels off the ideal neck or
  tail root; without the boundary model the border inside one connected piece follows source colour edges (watershed), not a
  learned boundary. Claude checks the cut once; check `split/result_*.png`.
- Each image calls Claude about 5–8 times (read, pick, split + split check, bones + bone check, later animation).

## Cost and time (measured on the example, 2026-12-03)

| Step | Time | Cost |
|---|---|---|
| read (Claude) | 17 s | subscription |
| count (boundary model, RTX 3070) | 10 s | – |
| qwen, 11 layers (RunPod 4090 secure, incl. pod start, pip, model download) | 10 min (Qwen itself 5.3 min) | **$0.14** (free on your own 16 GB+ GPU, not timed yet) |
| pick (Claude) | 92 s | subscription |
| split + split check (Claude, 2 calls; thornback) | 71 s | subscription |
| fill (Z-Image Turbo, RTX 3070, incl. ~3 min model load) | 4.2 min | – |
| check + sheet | 6 s | – |
| rig: bones + bone check (Claude, 2 calls), caps, shadows, Spine setup JSON | 72 s | subscription |
| **total to the animation plan** | **about 17 min** (+ about 1 min for split) | **$0.14** + 4 Claude calls (6 with split) |

With `QWEN_FILL=gpt` add about $0.04 per GPT call (low quality, 1024 px): 14 calls = $0.61 on the example, no extra pod time.

Several images share one pod in `qwen-batch` (setup ~5 min once, then ~5 min per image).

## License

Code and the example: [Apache-2.0](LICENSE). Models, APIs and Spine have their own terms — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). **Opening the results in the Spine Editor needs your own Spine Editor license.**
