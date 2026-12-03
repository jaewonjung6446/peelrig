"""Worker: split one image into RGBA layers with Qwen-Image-Layered (4-bit).
Runs on your own GPU (QWEN_RUNNER=local, called by `qwen_pipeline.py qwen-batch`) or on a rented cloud GPU
(QWEN_RUNNER=cloud, copied to the pod as run_cloud.py).

  python qwen_cloud_run.py <source.png> <out_dir> [--layers 8] [--steps 30] [--res 640] [--prompt "..."]
                           [--offload none|model|sequential]

--offload: none = everything on the GPU (about 20 GB VRAM); model = move whole models to the GPU only while
they run (16 GB cards); sequential = layer by layer (lowest VRAM, much slower).

Weights: Qwen/Qwen-Image-Layered (Apache-2.0) with community 4-bit transformer / text-encoder conversions
(OzzyGT/qwen-image-layered-bnb-4bit-*). See THIRD_PARTY_NOTICES.md.
"""
import sys, os, time, argparse

import torch, numpy as np
from PIL import Image
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--layers", type=int, default=5); ap.add_argument("--steps", type=int, default=30); ap.add_argument("--res", type=int, default=640)
ap.add_argument("--offload", default="none", choices=["none", "model", "sequential"])
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--prompt", default="A 2D game character illustration on transparent background.")
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)


from diffusers import QwenImageLayeredPipeline, QwenImageTransformer2DModel
from transformers import Qwen2_5_VLForConditionalGeneration
t0 = time.time()
tr = QwenImageTransformer2DModel.from_pretrained("OzzyGT/qwen-image-layered-bnb-4bit-transformer", torch_dtype=torch.bfloat16)
te = Qwen2_5_VLForConditionalGeneration.from_pretrained("OzzyGT/qwen-image-layered-bnb-4bit-text-encoder", torch_dtype=torch.bfloat16)
pipe = QwenImageLayeredPipeline.from_pretrained("Qwen/Qwen-Image-Layered", transformer=tr, text_encoder=te, torch_dtype=torch.bfloat16)
if a.offload == "model":
    pipe.enable_model_cpu_offload()
elif a.offload == "sequential":
    pipe.enable_sequential_cpu_offload()
else:
    pipe.to("cuda")
print("offload", a.offload, flush=True)
for fn in ("enable_tiling","enable_slicing"):
    try: getattr(pipe.vae, fn)(); print("vae", fn, flush=True)
    except Exception as e: print("vae", fn, "no", e, flush=True)
print(f"loaded {time.time()-t0:.0f}s", flush=True)
img = Image.open(a.src).convert("RGBA")
def cb(p, i, t, kw):
    print(f"step {i+1}/{a.steps} {time.time()-t0:.0f}s", flush=True)
    if i + 1 == a.steps:
        try:
            p.text_encoder = None; import gc; gc.collect(); torch.cuda.empty_cache(); print("freed text encoder", torch.cuda.memory_allocated()//2**20, "MiB", flush=True)
        except Exception as e: print("free fail", e, flush=True)
    return kw
out = pipe(image=img, prompt=a.prompt, negative_prompt=" ", layers=a.layers, num_inference_steps=a.steps, resolution=a.res, true_cfg_scale=4.0,
           generator=torch.Generator("cuda").manual_seed(a.seed), callback_on_step_end=cb, use_en_prompt=True)
ims = out.images[0] if isinstance(out.images[0], list) else out.images
for i, im in enumerate(ims):
    im.save(os.path.join(a.out, f"layer_{i}.png"))
print(f"DONE {len(ims)} layers {time.time()-t0:.0f}s", flush=True)
