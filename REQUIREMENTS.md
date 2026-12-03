# Requirements

What the code actually loads, checked against the imports and model IDs in the source.

## System

| Item | Needed | Tested with |
|---|---|---|
| OS | Windows 10/11 x64 (Linux likely fine, untested) | Windows 11 Pro 26200 |
| Python | 3.11 or newer (`tomllib`) | 3.13.5 |
| Local GPU | NVIDIA, CUDA 12.x, **≥ 8 GB VRAM** for everything except Qwen; **≥ 16 GB** to also run Qwen-Image-Layered locally | RTX 3070 8 GB, CUDA 12.8, torch 2.11.0+cu128 (Qwen on the cloud) |
| System RAM | 32 GB recommended (Z-Image uses CPU offload) | 32 GB+ |
| Disk | ~30 GB Hugging Face cache + ~50 MB per run | – |
| Cloud GPU (optional) | only if your GPU is too small for Qwen: RunPod account with credit, RTX 4090 24 GB (secure), image `runpod/pytorch:1.6.0-cu1281-torch2130-ubuntu2204`, 30 GB disk | 4090 secure, $0.89/h |
| Browser | Google Chrome (default channel) or Playwright Chromium | Chrome |
| Tools on PATH | `claude` (Claude Code CLI, logged in), `ssh` and `tar` (RunPod only), `ffmpeg` (render only) | Claude Code 2.1, OpenSSH, bsdtar, ffmpeg 8.0.1 |

## Models per stage

| Stage | Model | Where | VRAM / note |
|---|---|---|---|
| read, pick, rig bones, animation keys | Claude via `claude -p --model $QP_CLAUDE` (default `opus`) | Anthropic | subscription usage or API billing |
| count (optional) | boundary_net (ConvNeXt-Tiny U-Net, `rigkit/boundary_net.py`), your own checkpoint in `BOUNDARY_MODEL` | local GPU | ~1 GB, about 7 s per image |
| qwen | `Qwen/Qwen-Image-Layered` + `OzzyGT/qwen-image-layered-bnb-4bit-transformer` / `-text-encoder` | your GPU (`QWEN_RUNNER=local`, 16 GB+ with model offload, 22 GB+ without) or RunPod (24 GB) | needs a diffusers with `QwenImageLayeredPipeline` (the pod installs diffusers @ 396d7a46, transformers 5.22.2, bitsandbytes ≥ 0.50); locally install the same into `IMG_PY`. About 25 GB of weights on first run |
| fill (default) | `Tongyi-MAI/Z-Image-Turbo`, transformer + text encoder in nf4, 9 steps | local GPU | about 6 GB with CPU offload, first load about 3 min, then ~20 s per part |
| fill (optional) | OpenAI image edit API (`QWEN_FILL=gpt`) | OpenAI | about $0.04 per call |
| source matte | rembg `isnet-anime` (only if the source is not transparent) | local | small, ONNX |
| rig page / render | headless Chrome via Playwright, ffmpeg | local | CPU |

SAM / SAM 2.1 is not used.

## Python packages

See [`requirements.txt`](requirements.txt). Install torch for your CUDA version first. The Z-Image inpaint pipeline
(`ZImageInpaintPipeline`) needs a recent diffusers; the example was made with diffusers 0.43.0.dev0 (installed from git).
