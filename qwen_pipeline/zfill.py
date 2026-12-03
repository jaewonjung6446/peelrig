r"""큐웬 레이어 → 파츠, 가려져 모자란 곳만 로컬 Z-Image 터보 인페인트 (11-30 사용자 "zimage로 파츠 부족한 부분을 생성", QWEN_FILL=zimage).

GPT 보정(qwen_pipeline st_gpt) 대신. settings.IMG_PY 파이썬(torch·diffusers)으로 돈다. 클로드·GPT·클라우드 부르지 않음.

파츠 한 장 만드는 법:
  1. 덮는 곳(cov): 고른 레이어 알파>128 의 합. 한 레이어를 여러 파츠가 나눠 쓰면 pick 의 "pieces"(경계 조각 번호, bcount/pieces.npy)를
     씨앗으로 그 레이어 픽셀을 가장 가까운 씨앗 파츠에 나눔(조각 안 준 파츠는 남은 몫). 혼자 쓰는 레이어는 통째로.
  2. 보이는 곳 = 원화 픽셀마다 덮는 파츠 중 z 가 가장 큰 파츠. 아무도 안 덮은 원화 픽셀은 가장 가까운 파츠로(빠짐 0).
     보이는 곳은 원화 RGBA 그대로(원화 우선).
  3. 큐웬이 그려 둔 가려진 곳 = cov 중 앞 파츠가 차지한 곳, 원화 실루엣(3px 넓힘) 안만(밖은 실루엣·막이라 버림).
  4. 모자란 곳(need) = (보이는 곳 ∪ 큐웬 가려진 곳)을 닫기(반지름 = 파츠 크기의 12%, 9~61px)로 이은 모양 중 앞 파츠 밑이고 아직 빈 곳.
     파츠의 0.5% 또는 40px 미만이면 안 채움.
  5. need 만 Z-Image 터보 인페인트(4비트, 9걸음, 1024 쪽, 파츠 LoRA 있으면 씀) → 거의 흰 곳은 투명, 나머지 불투명.
     그 위에 다시 보이는 곳 원화를 얹음. 채운 넓이는 zfill.json 에 파츠마다(need_px·filled_px·filled_ratio).

  python zfill.py <run 폴더> [--only 파츠이름,...] [--seed 0] [--dry]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent / "rigkit"
sys.path.insert(0, str(ROOT))
import settings  # noqa: E402  (HF_HOME 등 설정 적용)
ZIMG_ID = "Tongyi-MAI/Z-Image-Turbo"
STYLE = ("same art style as the rest of the character, clean lineart, cel shading, flat colors, "
         "2D game character art, isolated on plain white background")
_PIPE = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jread(p, d=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else d


def zimage():
    """Z-Image 터보 nf4 인페인트 (+ 선택 LoRA: ZFILL_LORA)."""
    global _PIPE
    if _PIPE is None:
        import torch
        from diffusers import ZImageInpaintPipeline, ZImageTransformer2DModel
        from diffusers import BitsAndBytesConfig as DBnb
        from transformers import AutoModel, BitsAndBytesConfig as TBnb
        log("Z-Image 터보 불러오는 중 (4비트)")
        q = lambda C: C(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        tr = ZImageTransformer2DModel.from_pretrained(ZIMG_ID, subfolder="transformer", torch_dtype=torch.bfloat16, quantization_config=q(DBnb))
        te = AutoModel.from_pretrained(ZIMG_ID, subfolder="text_encoder", torch_dtype=torch.bfloat16, quantization_config=q(TBnb))
        pipe = ZImageInpaintPipeline.from_pretrained(ZIMG_ID, transformer=tr, text_encoder=te, torch_dtype=torch.bfloat16)
        lora = str(settings.ZFILL_LORA or "")   # 선택: 파츠 채우기 LoRA (저장소에 없음, ZFILL_LORA 로 지정)
        if lora and lora.lower() not in ("off", "0", "none"):
            try:
                lp = Path(lora)
                pipe.load_lora_weights(str(lp.parent), weight_name=lp.name, adapter_name="fill")
                log(f"채우기 LoRA 씀: {lp.name}")
            except Exception as e:
                log(f"LoRA 못 불러옴, 없이: {e!r}")
        pipe.enable_model_cpu_offload()
        _PIPE = pipe
    return _PIPE


def load(p):
    return np.array(Image.open(p).convert("RGBA"))


def on_white(a):
    al = a[..., 3:4].astype(np.float32) / 255
    return (a[..., :3].astype(np.float32) * al + 255 * (1 - al)).astype(np.uint8)


def coverage(R, parts, src_shape, pieces):
    """파츠마다 덮는 곳(bool) + 큐웬 색(파츠 레이어 합성 RGBA)."""
    H, W = src_shape
    use = {}
    for p in parts:
        for i in p.get("layers") or []:
            use.setdefault(int(i), []).append(p["name"])
    cov = {p["name"]: np.zeros((H, W), bool) for p in parts}
    lay = {}
    split_log = {}
    for i, owners in use.items():
        f = R / "qwen" / f"layer_{i}_up.png"
        L = load(f)
        lay[i] = L
        m = L[..., 3] > 128
        if len(owners) == 1 or pieces is None:
            for n in owners:
                cov[n] |= m
            split_log[i] = {"owners": owners, "how": "whole" if len(owners) == 1 else "whole_no_pieces"}
            continue
        from scipy import ndimage
        byname = {p["name"]: p for p in parts}
        seeds = {}
        for n in owners:
            ids = [int(x) for x in (byname[n].get("pieces") or [])]
            if ids:
                seeds[n] = np.isin(pieces, ids) & m
        rest = [n for n in owners if n not in seeds or not seeds[n].any()]
        if not seeds or all(not s.any() for s in seeds.values()):
            for n in owners:
                cov[n] |= m
            split_log[i] = {"owners": owners, "how": "whole_no_seed"}
            continue
        taken = np.zeros((H, W), bool)
        for s in seeds.values():
            taken |= s
        if rest:   # 조각 안 준 파츠 = 이 레이어에서 남은 조각들 (조각 있는 곳만)
            free = m & ~taken & (pieces >= 0)
            for n in rest:
                seeds[n] = free
        names = [n for n in owners if seeds.get(n) is not None and seeds[n].any()]
        dist = np.stack([ndimage.distance_transform_edt(~seeds[n]) for n in names])
        near = dist.argmin(0)
        for k, n in enumerate(names):
            cov[n] |= m & (near == k)
        split_log[i] = {"owners": owners, "how": "pieces", "seeded": [n for n in owners if n not in rest], "rest": rest}
    return cov, lay, split_log


def part_color(p, lay, shape):
    acc = Image.new("RGBA", (shape[1], shape[0]), (0, 0, 0, 0))
    for i in p.get("layers") or []:
        acc.alpha_composite(Image.fromarray(lay[int(i)]))
    return np.array(acc)


def build(R, only=None, seed=0, dry=False):
    pick = jread(R / "pick.json")
    parts = sorted(pick["parts"], key=lambda p: p.get("z", 0))
    src = load(R / "source.png")
    H, W = src.shape[:2]
    sa = src[..., 3] > 16
    pf = R / "bcount" / "pieces.npy"
    pieces = np.load(pf).astype(np.int32) if pf.exists() else None
    if pieces is not None and pieces.shape != (H, W):
        log("조각 크기가 원화와 달라 안 씀")
        pieces = None
    cov, lay, split_log = coverage(R, parts, (H, W), pieces)
    # 보이는 곳 주인: z 큰 쪽이 앞
    owner = np.full((H, W), -1, np.int32)
    for k, p in enumerate(parts):
        owner[cov[p["name"]] & sa] = k
    lost = sa & (owner < 0)
    lost_px = int(lost.sum())
    if lost.any() and (owner >= 0).any():
        from scipy import ndimage
        _, idx = ndimage.distance_transform_edt(owner < 0, return_indices=True)
        owner[lost] = owner[idx[0], idx[1]][lost]
    sil = cv2.dilate(sa.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    (R / "parts").mkdir(exist_ok=True)
    rec = {"mode": "zimage", "lost_src_px_to_nearest": lost_px, "lost_ratio": round(lost_px / max(1, int(sa.sum())), 4),
           "layer_split": split_log, "pieces": pf.exists(), "parts": {}}
    for k, p in enumerate(parts):
        name = p["name"]
        vis = owner == k
        front = (owner > k) & sa
        qcol = part_color(p, lay, (H, W))
        qhid = cov[name] & ~vis & front & sil
        have = vis | qhid
        out = np.zeros((H, W, 4), np.uint8)
        out[qhid] = qcol[qhid]
        out[qhid, 3] = np.maximum(out[qhid, 3], 1)
        n_have = int(have.sum())
        r = int(np.clip(0.12 * np.sqrt(max(n_have, 1)), 9, 61))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        shape = cv2.morphologyEx(have.astype(np.uint8), cv2.MORPH_CLOSE, ker) > 0
        need = shape & front & ~have
        n_need = int(need.sum())
        info = {"z": k, "vis_px": int(vis.sum()), "qwen_hidden_px": int(qhid.sum()), "close_r": r, "need_px": n_need,
                "filled_px": 0, "sec": 0}
        do_fill = n_need >= max(40, 0.005 * n_have) and (not only or name in only) and n_have > 0
        if do_fill and not dry:
            t = time.time()
            gen, raw_info = inpaint(R, p, out, vis, src, need, seed)
            fill = need & (gen[..., 3] > 0)
            out[fill] = gen[fill]
            info.update(filled_px=int(fill.sum()), sec=round(time.time() - t, 1), **raw_info)
        elif n_need:
            info["skipped"] = ("작음" if n_need < max(40, 0.005 * n_have) else ("only 밖" if only and name not in only else "dry"))
        out[vis] = src[vis]                                   # 원화 우선
        tot = int((out[..., 3] > 0).sum())
        info["total_px"] = tot
        info["filled_ratio"] = round(info["filled_px"] / max(tot, 1), 4)
        dbg = R / "parts" / f"{name}_zfill"
        dbg.mkdir(exist_ok=True)
        Image.fromarray((need * 255).astype(np.uint8)).save(dbg / "need.png")
        if not dry and (not only or name in only):
            Image.fromarray(out).save(R / "parts" / f"{name}.png")
        rec["parts"][name] = info
        log(f"  {name}: 보임 {info['vis_px']} 큐웬 가려진 {info['qwen_hidden_px']} 모자람 {n_need} → 채움 {info['filled_px']}px"
            f" ({info['filled_ratio']:.1%}){' ' + info.get('skipped', '') if info.get('skipped') else ''}")
    rec["filled_px_total"] = int(sum(v["filled_px"] for v in rec["parts"].values()))
    (R / ("zfill_dry.json" if dry else "zfill.json")).write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def inpaint(R, p, cur, vis, src, need, seed):
    """need 만 Z-Image 로. 칸 = 이 파츠(보이는 곳 원화 + 큐웬 가려진 곳) 흰 배경."""
    import torch
    from gpulock import GpuLock
    H, W = need.shape
    body = cur.copy()
    body[vis] = src[vis]
    ys, xs = np.nonzero((body[..., 3] > 0) | need)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(0.15 * max(x1 - x0, y1 - y0)) + 16
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    canvas = on_white(body[y0:y1, x0:x1])
    m = cv2.dilate(need[y0:y1, x0:x1].astype(np.uint8), np.ones((5, 5), np.uint8))
    sc = 1024 / max(canvas.shape[:2])
    tw, th = [max(256, int(round(d * sc / 16)) * 16) for d in (canvas.shape[1], canvas.shape[0])]
    ci = Image.fromarray(canvas).resize((tw, th), Image.LANCZOS)
    mi = Image.fromarray(m * 255).resize((tw, th), Image.NEAREST)
    what = p.get("keep") or p.get("ko") or p["name"]
    hid = p.get("complete") or ""
    prompt = (f"close-up of a single {p['name'].replace('_', ' ')} piece only, {what}. {hid} "
              f"Only this one piece continues into the masked area; no face, no eyes, no whole body, no extra character or object. "
              f"{STYLE}, same style as the rest of the image")
    dbg = R / "parts" / f"{p['name']}_zfill"
    dbg.mkdir(exist_ok=True)
    with GpuLock(f"qwen_pipeline Z-Image 채우기 {p['name']}", on_wait=lambda w: log("그래픽카드 기다림:", w), timeout=3600):
        res = zimage()(prompt=prompt, image=ci, mask_image=mi, height=th, width=tw, strength=1.0, num_inference_steps=9,
                       guidance_scale=0.0, generator=torch.Generator("cuda").manual_seed(seed)).images[0]
    res = np.array(res.convert("RGB").resize((x1 - x0, y1 - y0), Image.LANCZOS))
    Image.fromarray(canvas).save(dbg / "canvas.png")
    Image.fromarray(m * 255).save(dbg / "mask.png")
    Image.fromarray(res).save(dbg / "raw.png")
    (dbg / "prompt.txt").write_text(prompt, encoding="utf-8")
    gen = np.zeros((H, W, 4), np.uint8)
    gen[y0:y1, x0:x1, :3] = res
    # 바탕 = 거의 흰 곳 중 칸 가장자리와 이어진 덩어리만 (밝은 머리 하이라이트처럼 안쪽 흰 곳은 그림으로 둠, 11-30 시험에서 머리에 구멍 났음)
    white = (res.min(-1) >= 240).astype(np.uint8)
    n, lab = cv2.connectedComponents(white, connectivity=4)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(edge)) if edge else np.zeros(white.shape, bool)
    alpha = np.where(bg, 0, 255).astype(np.uint8)
    # 부스러기 섬 정리 (12-01 사용자 "로컬은 GPT보다 부스러기가 생겨"): 큰 덩어리와 떨어진 작은 섬은 지움. 끄기 QWEN_ZFILL_ISLAND=0
    if os.environ.get("QWEN_ZFILL_ISLAND", "1") != "0":
        nc, lb, st, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
        if nc > 2:
            big = st[1:, cv2.CC_STAT_AREA].max()
            lim = max(60, int(float(os.environ.get("QWEN_ZFILL_ISLAND_RATIO", "0.01")) * big))
            small = [i for i in range(1, nc) if st[i, cv2.CC_STAT_AREA] < lim]
            if small:
                alpha[np.isin(lb, small)] = 0
    gen[y0:y1, x0:x1, 3] = alpha
    return gen, {"box": [int(x0), int(y0), int(x1), int(y1)], "gen_size": [tw, th]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    rec = build(Path(a.run), only, a.seed, a.dry)
    print("RESULT " + json.dumps({"filled_px_total": rec["filled_px_total"], "lost_ratio": rec["lost_ratio"]}), flush=True)


if __name__ == "__main__":
    main()
