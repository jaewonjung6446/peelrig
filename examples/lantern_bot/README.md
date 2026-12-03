# Example: lantern_bot

Original character made for this repository with local Z-Image Turbo (1 of 3 candidates, 768x1344, 9 steps), then
background removed with rembg isnet-anime (`source.png`, 766x1203).

Prompt:
> 2D game character concept art, full body, front three-quarter view, a cheerful little lantern-keeper robot explorer:
> round brass head with one big glowing cyan eye, short teal scarf, chunky orange backpack, two separate jointed metal arms
> with mitten hands, the right hand holding a small paper lantern on a short stick, two short sturdy legs with big brown boots,
> clean flat colors, bold clean outlines, cel shading, arms and legs clearly separated from the body, plain pure white
> background, no ground shadow, no text

Two runs share the same source, Qwen layers and `pick.json`; only the fill step differs (Claude Opus through the Claude Code CLI, 2026-12-03):

- `zimage/`: `QWEN_LAYERS_AUTO=1 QWEN_FILL=zimage`, no fill LoRA.
- `gpt/`: `QWEN_LAYERS_AUTO=1 QWEN_FILL=gpt` (OpenAI image edit, low quality, 1024 px), the Qwen layers and the part list were reused (cloud was not run again).

![Z-Image vs GPT fill](compare_zimage_vs_gpt.jpg)

Shared files (this folder):

| File | What |
|---|---|
| `generated_white_bg.png` / `source.png` | generated image / transparent source |
| `boundary_count.json`, `boundary_count.jpg` | layer count 11 (8 big chunks + 4 mid / 2 + 1 spare) |
| `qwen_layers/layer_*.png`, `qwen_sheet.jpg` | 11 Qwen-Image-Layered layers (cloud, 4090) |
| `read.json` | Claude's reading of the image |
| `compare_zimage_vs_gpt.jpg`, `compare_stats.json` | side by side figure and the numbers behind it |

Per fill method (`zimage/`, `gpt/`):

| File | What |
|---|---|
| `pick.json` | parts chosen by Claude (layers 0 and 6 skipped: silhouette / flat blob). `gpt/pick.json` is the Z-Image one plus `strap_plate`, added by the GPT check step |
| `parts/*.png` | the parts (full canvas, transparent): 10 for Z-Image, 11 for GPT |
| `zfill.json` (Z-Image) / `gpt_cost.json` (GPT) | inpainted area per part / calls, time and cost |
| `check.json` | metrics |
| `parts_assembled.jpg` | parts sheet + source + assembly |
| `rig_bones.png`, `rig_bones.json` | bones: 26 (Z-Image), 28 (GPT) |
| `spine/skeleton.json`, `spine/images/` | Spine 4.2 setup pose, no animations |
| `anim_plan.json` | proposed six animations, **not approved yet** -> no animation keys, no GIFs |

Animation GIFs: coming later (after the plan is approved).
