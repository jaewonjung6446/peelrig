r"""경계 모델로 큐웬 레이어 수 먼저 정하기 (11-30 사용자 "경계모델로 레이어 갯수를 선 분석하고, 이를 바탕으로 큐웬에서 분절").

settings.IMG_PY 파이썬(torch·cuda)으로 돈다. 그래픽카드 잠금(gpulock) 잡고 경계 모델 한 번(768px, 재귀 없음) → 조각 나무 → 레이어 수.

왜 768px 한 번만: 재귀 지도(boundary_plan RECUR, 512→64px 칸)는 벽돌 줄·솔 결까지 선으로 올려서(시험 그림 E>0.5 가 4.6%)
'레이어 덩어리' 수를 세면 텍스처 선이 덩어리를 잘게 쪼갠다. 그림 둘레로 잘라 768px 로 맞춘 한 번 지도는 큰 경계(팔·몸통·모자)만 남는다.

규칙 (근거는 boundary_count.json 에 그대로):
  1. 떨어진 덩어리 중 그림의 0.2% 미만(잡티)은 조각 나무에서 뺌. 남은 떨어진 덩어리 수 = islands.
  2. 조각 나무 병합 높이 h(k)(k 조각으로 자를 때 마지막으로 합친 경계의 평균 확률). 그림마다 선 세기가 달라서(시험 그림 0.6~0.99)
     h_ref = 알파 안 경계 확률의 98 백분위(그 그림의 선 세기) 기준 상대값으로: h(k) >= THETA(0.7)·h_ref 인 가장 큰 k = k*.
  3. k* 로 자른 조각 중 그림의 4% 이상 = 큰 덩어리(big), 1.5~4% = 작은 덩어리(mid, 둘이 레이어 하나를 나눠 쓴다고 보고 반만 셈).
  4. layers = big + ceil(mid/2) + SPARE(1: 큐웬이 실루엣·바탕 막에 쓰는 레이어, 11-29~30 8장 run 에서 고르기가 버린 레이어 1~6장).
     islands + 1 보다 작지 않게, LO~HI(4~12)로 자름.
나중에 Z-Image 채우기 모드에서 한 레이어를 두 파츠가 나눠 쓸 때 쓰는 조각(pieces.npy, 원화 크기, 약 PIECES 개)·번호 그림도 같이 남김.

  python boundary_count.py <run 폴더 | 그림.png> [--out 폴더] [--lo 4] [--hi 12]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent / "rigkit"
sys.path.insert(0, str(ROOT))
import settings  # noqa: E402

MODEL_PATH = settings.BOUNDARY_MODEL   # 경계 모델 체크포인트 (저장소에 없음, BOUNDARY_MODEL 로 지정)
SIDE = int(os.environ.get("QWEN_BCOUNT_SIDE", "768"))
THETA = float(os.environ.get("QWEN_BCOUNT_THETA", "0.7"))
BIG, MID = 0.04, 0.015
ISLAND_MIN = 0.002
SPARE = int(os.environ.get("QWEN_BCOUNT_SPARE", "1"))
PIECES = int(os.environ.get("QWEN_BCOUNT_PIECES", "40"))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def coarse_map(a):
    """그림 둘레로 잘라 긴 변 SIDE px 로 줄인 RGBA 와 경계 확률 (h,w), 자른 틀 (x0,y0,x1,y1)."""
    import torch
    from gpulock import GpuLock
    if not MODEL_PATH or not MODEL_PATH.exists():
        raise SystemExit("BOUNDARY_MODEL is not set or missing: point it to a boundary_net checkpoint, "
                         "or run without QWEN_LAYERS_AUTO=1 (fixed layer count)")
    from boundary_net import BoundaryNet, predict
    ys, xs = np.nonzero(a[..., 3] > 16)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    c = a[box[1]:box[3], box[0]:box[2]]
    h, w = c.shape[:2]
    s = SIDE / max(h, w)
    small = cv2.resize(c, (max(32, int(round(w * s))), max(32, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    with GpuLock("qwen_pipeline 레이어 수 세기(경계 모델)", on_wait=lambda who: log("그래픽카드 기다림:", who), timeout=3600):
        m = BoundaryNet(pretrained=False).cuda()
        m.load_state_dict(torch.load(MODEL_PATH, map_location="cpu")["model"])
        m.eval()
        E = predict(m, small)[0]
        del m
        torch.cuda.empty_cache()
    return small, E.astype(np.float32), box


def count_layers(small, E, lo=4, hi=12):
    from boundary_net import PieceTree
    alpha = small[..., 3] > 16
    area = int(alpha.sum())
    k, lab, st, _ = cv2.connectedComponentsWithStats(alpha.astype(np.uint8), connectivity=8)
    keep = np.nonzero(st[1:, 4] >= area * ISLAND_MIN)[0] + 1
    main = np.isin(lab, keep)
    islands = int(len(keep))
    tree = PieceTree(E, main, sigma=1.0, small_px=int(main.sum() * 0.01), small_w=1.0)
    ks = list(range(max(2, tree.n_min), 61))
    h = {kk: float(tree.height_at(kk)) for kk in ks}
    # 문턱은 이 지도 안 선 세기(알파 안 E 의 98 백분위)의 THETA 배: 선이 약하게 잡히는 그림체(p98 0.22)도,
    # 선이 꽉 찬 그림(p98 0.98)도 같은 뜻으로 '그 그림에서 뚜렷한 경계'만 남김 (11-30 6장 비교: h(2..4) 기준은 어떤 그림은 4장으로 너무 적었음)
    h_ref = float(np.percentile(E[alpha], 98))
    strong = [kk for kk in ks if h[kk] >= THETA * h_ref]
    kstar = max(strong) if strong else ks[0]
    P = tree.cut(kstar)
    ar = np.bincount(P[P >= 0]) / max(area, 1)
    big = int((ar >= BIG).sum())
    mid = int(((ar >= MID) & (ar < BIG)).sum())
    raw = big + math.ceil(mid / 2) + SPARE
    layers = int(min(hi, max(lo, raw, islands + 1)))
    curve = {}
    for kk in (2, 3, 4, 6, 8, 10, 12, 16, 20, 25, 30, 40, 60):
        if kk in h:
            Pk = tree.cut(kk)
            a2 = np.bincount(Pk[Pk >= 0]) / max(area, 1)
            curve[kk] = {"h": round(h[kk], 3), "big4": int((a2 >= BIG).sum()), "mid": int(((a2 >= MID) & (a2 < BIG)).sum())}
    ev = {"layers": layers, "raw": raw, "clamp": [lo, hi], "k_star": kstar, "h_ref": round(h_ref, 3), "theta": THETA,
          "h_at_kstar": round(h[kstar], 3), "big_chunks": big, "mid_chunks": mid, "spare": SPARE, "islands": islands,
          "chunk_areas": sorted([round(float(x), 3) for x in ar if x >= MID], reverse=True),
          "edge_density": round(float((E[alpha] > 0.5).mean()), 4), "curve": curve,
          "rule": f"layers = clamp(big(>={BIG:.0%}) + ceil(mid({MID:.1%}~{BIG:.0%})/2) + spare {SPARE}, islands+1, {lo}~{hi}); "
                  f"k* = max k with h(k) >= {THETA}*p98(E in alpha)"}
    return ev, P, tree


def overview(small, E, P, ev, path):
    """원화 | 경계 지도 | k* 조각(4% 이상 진한 색, 1.5~4% 옅은 색) + 숫자 한 장."""
    import boundary_label as pl
    h, w = P.shape
    rgb = pl.on_white(small)
    emap = cv2.cvtColor((255 - np.clip(E, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    alpha = small[..., 3] > 16
    area = max(int(alpha.sum()), 1)
    seg = rgb.astype(np.float32) * 0.35 + 255 * 0.65
    rng = np.random.RandomState(5)
    for i in range(int(P.max()) + 1):
        m = P == i
        fr = m.sum() / area
        if fr < MID:
            continue
        col = rng.randint(30, 230, 3).astype(np.float32)
        seg[m] = seg[m] * (0.25 if fr >= BIG else 0.6) + col * (0.75 if fr >= BIG else 0.4)
    seg = seg.astype(np.uint8)
    seg[pl.boundary(P) & alpha] = (40, 40, 40)
    row = np.concatenate([rgb, np.full((h, 8, 3), 255, np.uint8), emap, np.full((h, 8, 3), 255, np.uint8), seg], 1)
    im = Image.fromarray(row)
    bar = Image.new("RGB", (im.width, 56), (24, 26, 30))
    ImageDraw.Draw(bar).text((10, 10), f"레이어 {ev['layers']}장  (큰 덩어리 {ev['big_chunks']} + 작은 {ev['mid_chunks']}/2 + 여분 {ev['spare']}, "
                                        f"k*={ev['k_star']}, 떨어진 덩어리 {ev['islands']})", fill=(240, 240, 240),
                             font=settings.font(22))
    out = Image.new("RGB", (im.width, im.height + 56))
    out.paste(bar, (0, 0))
    out.paste(im, (0, 56))
    out.save(path, quality=88)


def split_pieces(tree, small, box, full_shape, n=PIECES):
    """Z-Image 모드에서 한 레이어를 두 파츠가 나눌 때 쓸 조각: 작게 본 지도로 n 조각 → 원화 크기로 (가장 가까운 값)."""
    Ps = tree.cut(n)
    H, W = full_shape
    x0, y0, x1, y1 = box
    up = cv2.resize(Ps.astype(np.int32), (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
    P = np.full((H, W), -1, np.int32)
    P[y0:y1, x0:x1] = up
    return P


def analyze(src, out, lo=4, hi=12):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    a = np.array(Image.open(src).convert("RGBA"))
    small, E, box = coarse_map(a)
    ev, P, tree = count_layers(small, E, lo, hi)
    overview(small, E, P, ev, out / "boundary_count.jpg")
    import boundary_label as pl
    Pf = split_pieces(tree, small, box, a.shape[:2])
    Pf[a[..., 3] <= 16] = -1
    np.save(out / "pieces.npy", Pf.astype(np.int16))
    pl.draw_pieces(a, Pf, out / "pieces_overview.png", crop=box,
                   scale=2 if max(box[2] - box[0], box[3] - box[1]) < 700 else 1)
    ev.update(src=Path(src).name, size=[int(a.shape[1]), int(a.shape[0])], box=list(box), side=SIDE, model=Path(MODEL_PATH).name,
              split_pieces=int(Pf.max()) + 1, sec=round(time.time() - t0, 1), time=time.strftime("%Y-%m-%d %H:%M"))
    (out / "boundary_count.json").write_text(json.dumps(ev, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"레이어 수 {ev['layers']} (큰 {ev['big_chunks']} 작은 {ev['mid_chunks']} 여분 {ev['spare']} k*={ev['k_star']} "
        f"섬 {ev['islands']}, {ev['sec']}초) → {out / 'boundary_count.json'}")
    return ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--out")
    ap.add_argument("--lo", type=int, default=4)
    ap.add_argument("--hi", type=int, default=12)
    a = ap.parse_args()
    t = Path(a.target)
    src = t / "source.png" if t.is_dir() else t
    out = Path(a.out) if a.out else ((t / "bcount") if t.is_dir() else t.parent / (t.stem + "_bcount"))
    ev = analyze(src, out, a.lo, a.hi)
    print("RESULT " + json.dumps({"layers": ev["layers"], "out": str(out)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
