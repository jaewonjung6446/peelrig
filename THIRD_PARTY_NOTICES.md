# Third-party notices

This repository's own code is licensed under Apache-2.0 (see `LICENSE`). It does **not** include any model weights.
The models and tools below are downloaded or installed separately by the user, and each one keeps its own license.
Licenses were checked on the linked pages on 2026-12-03; check them again before you rely on them.

## Models

| Component | Used for | License | Link |
|---|---|---|---|
| Qwen-Image-Layered (Qwen team) | splitting the image into RGBA layers (`qwen` stage, cloud GPU) | Apache-2.0 | https://huggingface.co/Qwen/Qwen-Image-Layered |
| qwen-image-layered-bnb-4bit-transformer / -text-encoder (community 4-bit conversions) | same, 4-bit so it fits one 24 GB GPU | Apache-2.0 (as stated on the model cards) | https://huggingface.co/OzzyGT/qwen-image-layered-bnb-4bit-transformer , https://huggingface.co/OzzyGT/qwen-image-layered-bnb-4bit-text-encoder |
| Z-Image Turbo (Tongyi-MAI) | inpainting hidden areas of parts (`QWEN_FILL=zimage`, local GPU) | Apache-2.0 | https://huggingface.co/Tongyi-MAI/Z-Image-Turbo |
| isnet-anime (SkyTNT anime-segmentation), through rembg | background removal when the source image is not transparent | Apache-2.0 (model repo), rembg: MIT | https://github.com/SkyTNT/anime-segmentation , https://github.com/danielgatis/rembg |
| Boundary model (`rigkit/boundary_net.py` architecture, ConvNeXt-Tiny backbone from torchvision) | optional layer count (`QWEN_LAYERS_AUTO=1`) | code: Apache-2.0 (this repo); torchvision: BSD-3-Clause; **trained weights are not distributed** — bring your own checkpoint via `BOUNDARY_MODEL` | https://github.com/pytorch/vision |
| Claude (Anthropic), via the Claude Code CLI | reading the image, picking parts, placing bones, writing animation keys | Anthropic terms of service (subscription or API) | https://www.anthropic.com/legal |
| OpenAI image edit API (optional) | `QWEN_FILL=gpt` only | OpenAI terms of use (paid API) | https://openai.com/policies |

SAM / SAM 2.1 is **not** used by this repository.

## Libraries

PyTorch (BSD-3-Clause), diffusers (Apache-2.0), transformers (Apache-2.0), accelerate (Apache-2.0),
bitsandbytes (MIT), peft (Apache-2.0), OpenCV (Apache-2.0), NumPy (BSD-3-Clause), Pillow (MIT-CMU),
SciPy (BSD-3-Clause), scikit-image (BSD-3-Clause), requests (Apache-2.0), Playwright (Apache-2.0), FFmpeg (LGPL/GPL, installed separately).

## Spine

The pipeline writes Spine 4.2 JSON (`skeleton.json` / `skeleton_anim.json`) and part images. This repository does not contain
or modify any Spine Runtime or Spine Editor code.

- **To open or edit the results in the Spine Editor you need your own Spine Editor license** from Esoteric Software.
- If you load the exported data in your game with the official Spine Runtimes, the Spine Runtimes License applies:
  each user of your product needs their own Spine Editor license, among other conditions.
  https://esotericsoftware.com/spine-runtimes-license
- Spine is a trademark of Esoteric Software. This project is not affiliated with or endorsed by Esoteric Software.

## Example image

`examples/lantern_bot/source.png` is an original image generated locally with Z-Image Turbo for this repository
(prompt in `examples/lantern_bot/README.md`). All files under `examples/` are released under the same Apache-2.0 license as the code.
