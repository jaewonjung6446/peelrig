"""파츠 조각 정리 (11-24 사용자 "파츠 생성이 부자연스러워서 갈라짐으로 보인다", 켜기 SPINE_PART_TIDY=1, 기본 끔).

시험 그림 parts_sheet 를 보면 갈라짐의 큰 원인이 '지저분한 조각' — 남의 부스러기, 안쪽 구멍, 계단 칼선.
쉬는 자세 모습은 그대로 두고(다른 파츠가 덮는 곳에서만 고침) 움직일 때 드러나는 곳만 정리한다:
 1) 부스러기: 본체와 떨어진 작은 덩어리·가는 실(폭 ~6px 이하) 중 쉬는 자세에서 다른 파츠가 덮는 것 → 지움
 2) 안쪽 구멍: 파츠 안에 갇힌 투명 구멍 중 앞 파츠가 덮는 곳 → 자기 결(bodyplan.own_fill)로 메움 (덧그린 넓이로 셈)
 3) 계단 칼선: 외곽을 σ=1.5 로 둥글게, 앞 파츠가 덮는(쉬는 자세에서 안 보이는) 곳만 더하고 빼기
결과는 run/part_tidy.json (파츠별 지운·메운 px). 단위 = 원본 그림 px.
쓰는 곳: spine_auto(틈 메우기 바로 앞, 스위치 켤 때), 이미 끝난 run 은 python part_tidy.py <run> [<새 run>] 로.
"""
import os
import sys
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
_OFF = ("", "0", "false", "off", "no")


def enabled():
    return os.environ.get("SPINE_PART_TIDY", "0").strip().lower() not in _OFF


def _canvas(img, x, y, H, W):
    L = np.zeros((H, W, 4), np.uint8)
    x, y = int(x), int(y)
    sx0, sy0 = max(0, -x), max(0, -y)
    dx0, dy0 = max(0, x), max(0, y)
    h = min(img.shape[0] - sy0, H - dy0)
    w = min(img.shape[1] - sx0, W - dx0)
    if h > 0 and w > 0:
        L[dy0:dy0 + h, dx0:dx0 + w] = img[sy0:sy0 + h, sx0:sx0 + w]
    return L


def tidy(run, S=None, log=print, crumb_frac=0.05, crumb_max=2500, thin_r=3, smooth_sigma=1.5):
    import cv2
    from PIL import Image
    from scipy.ndimage import binary_fill_holes
    sys.path.insert(0, str(ROOT))
    import bodyplan
    run = Path(run)
    if S is None:
        S = json.loads((run / "rig_project.json").read_text(encoding="utf-8"))
    src = np.array(Image.open(run / "source.png").convert("RGBA"))
    H, W = src.shape[:2]
    lay = json.loads((run / "layout.json").read_text(encoding="utf-8"))   # 자리·그리는 순서는 layout.json (rig_page 와 같게)
    parts = sorted([q for q in lay if q.get("kind") != "shadow" and not str(q.get("name", "")).startswith("fx_")
                    and (run / "parts" / f"{q['name']}.png").exists()], key=lambda q: float(q.get("order", 0)))
    Ls = []
    for q in parts:   # 목록 순서 = 그리는 순서 (뒤 → 앞)
        im = np.array(Image.open(run / "parts" / f"{q['name']}.png").convert("RGBA"))
        Ls.append(_canvas(im, q.get("x", 0), q.get("y", 0), H, W))
    solid = np.stack([L[..., 3] >= 128 for L in Ls]) if Ls else np.zeros((0, H, W), bool)
    cnt = solid.sum(0)
    # i 보다 앞 파츠들이 덮는 곳 (뒤에서부터 누적)
    front = np.zeros_like(solid)
    acc = np.zeros((H, W), bool)
    for i in range(len(Ls) - 1, -1, -1):
        front[i] = acc
        acc = acc | solid[i]
    # 원래 자른 픽셀(owner.npy, plan.json 순서) — 이것 밖은 채우기·캡·틈 메우기가 덧그린 곳
    owner, pidx = None, {}
    if (run / "owner.npy").exists() and (run / "plan.json").exists():
        try:
            owner = np.load(run / "owner.npy")
            pidx = {p["name"]: k for k, p in enumerate(json.loads((run / "plan.json").read_text(encoding="utf-8")).get("parts") or [])}
            if owner.shape != (H, W):
                owner = None
        except Exception:
            owner = None
    ell = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    keys = ("crumb_px", "trim_px", "recolor_px", "smooth_add_px", "hole_filled_px")
    rep, tot = {}, {k: 0 for k in keys}
    for i, q in enumerate(parts):
        L = Ls[i]
        m = L[..., 3] > 16
        area = int(m.sum())
        if area < 50:
            continue
        others = (cnt - solid[i].astype(int)) > 0   # 쉬는 자세에서 다른 파츠가 덮는 곳
        hid = front[i]                                # 앞 파츠가 덮어 쉬는 자세에서 안 보이는 곳
        own = (owner == pidx[q["name"]]) & m if (owner is not None and q["name"] in pidx) else m.copy()
        # 1) 자른 곳의 부스러기: 열기(r=thin_r)로 떨어져 나가는 가는 실·작은 덩어리 중 남이 덮는 것 (뿌리 부스러기·옆 파츠 선 조각)
        oo = cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_OPEN, ell(thin_r)) > 0
        n, lab, st, _ = cv2.connectedComponentsWithStats(oo.astype(np.uint8), connectivity=8)
        if n > 1:
            big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            lim = min(crumb_frac * st[big, cv2.CC_STAT_AREA], crumb_max)
            keepc = np.isin(lab, [k for k in range(1, n) if k == big or st[k, cv2.CC_STAT_AREA] >= lim])
        else:
            keepc = oo
        body = cv2.dilate(keepc.astype(np.uint8), ell(thin_r + 1)) > 0   # 본체 + 제 외곽 둘레
        resid = own & ~body
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(resid.astype(np.uint8), connectivity=8)
        crumb = np.zeros_like(m)
        for k in range(1, n2):
            c = lab2 == k
            if (c & others).sum() >= 0.8 * st2[k, cv2.CC_STAT_AREA]:
                crumb |= c
        own &= ~crumb
        # 2) 덧그린 곳(자른 곳 밖): 모양을 둥글게(열고·닫고·σ) + 자른 곳에 이어진 덩어리만, 색은 자기 결(남의 선·유령 없앰)
        own_d = cv2.dilate(own.astype(np.uint8), ell(2)) > 0
        add0 = m & ~own_d & ~crumb
        nm = own_d & m & ~crumb
        if add0.sum() >= 30:
            A = cv2.morphologyEx(add0.astype(np.uint8), cv2.MORPH_OPEN, ell(4))
            A = cv2.morphologyEx(A | nm.astype(np.uint8), cv2.MORPH_CLOSE, ell(4)) > 0
            A = (cv2.GaussianBlur(A.astype(np.float32), (0, 0), smooth_sigma * 1.5) > 0.5) | nm
            n3, lab3, _, _ = cv2.connectedComponentsWithStats(A.astype(np.uint8), connectivity=8)
            hit = np.unique(lab3[nm & (lab3 > 0)])
            A = np.isin(lab3, hit[hit > 0]) | nm
            new_shape = A
        else:
            new_shape = nm | add0
        # 안쪽 구멍: 앞 파츠가 덮는 곳만 메움
        hole = binary_fill_holes(new_shape) & ~new_shape & hid
        new_shape |= hole
        trim = m & ~new_shape & ~crumb & others          # 지움 (남이 덮는 곳만 — 쉬는 자세 모습 그대로)
        grow = new_shape & ~m & hid                      # 새로 칠함 (앞 파츠 밑만)
        recol = new_shape & m & ~own_d & hid             # 덧그린 곳 다시 칠함 (앞 파츠 밑만)
        need = grow | recol
        if need.any():
            srcL = L.copy(); srcL[~own] = 0               # 자기 결 재료 = 원래 자른 픽셀만
            col = bodyplan.own_fill(srcL, need, r_sigma=8.0)
            if col is None:
                need[:] = False
            else:
                L[need, :3] = col.round().astype(np.uint8)
                L[need, 3] = 255
        L[crumb | trim] = 0
        r = {"crumb_px": int(crumb.sum()), "trim_px": int(trim.sum()), "recolor_px": int((recol & need).sum()),
             "smooth_add_px": int(((grow & ~hole) & need).sum()), "hole_filled_px": int((hole & grow & need).sum()), "area": area,
             "added_before_px": int(add0.sum())}
        if any(r[k] for k in keys):
            rep[q["name"]] = r
            for k in tot:
                tot[k] += r[k]
            x, y, w, h = int(q.get("x", 0)), int(q.get("y", 0)), int(q.get("w", 0)), int(q.get("h", 0))
            im0 = np.array(Image.open(run / "parts" / f"{q['name']}.png").convert("RGBA"))
            h, w = im0.shape[:2]
            out = np.zeros_like(im0)
            sy0, sx0 = max(0, -y), max(0, -x)
            dy0, dx0 = max(0, y), max(0, x)
            hh, ww = min(h - sy0, H - dy0), min(w - sx0, W - dx0)
            out[sy0:sy0 + hh, sx0:sx0 + ww] = L[dy0:dy0 + hh, dx0:dx0 + ww]
            Image.fromarray(out).save(run / "parts" / f"{q['name']}.png")
    res = {"total": tot, "parts": rep, "owner": owner is not None,
           "params": {"crumb_frac": crumb_frac, "crumb_max": crumb_max, "thin_r": thin_r, "smooth_sigma": smooth_sigma}}
    (run / "part_tidy.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"조각 정리: 부스러기 {tot['crumb_px']}px·덧그린 곳 들쭉날쭉 {tot['trim_px']}px 지움, 덧그린 곳 {tot['recolor_px']}px 자기 결로 다시 칠함, "
        f"새로 덧그림 {tot['smooth_add_px'] + tot['hole_filled_px']}px(구멍 {tot['hole_filled_px']}) (파츠 {len(rep)}개, 쉬는 자세에서 가려진 곳만)")
    return res


def main():
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src
    if dst != src:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, ignore=shutil.ignore_patterns("_frames", "*.mp4", "*.gif"))
    S = json.loads((dst / "rig_project.json").read_text(encoding="utf-8"))
    if "--noshadow" in sys.argv:   # 시험: 경계 그림자 조각(__shadow_*) 빼고 보기
        lay = json.loads((dst / "layout.json").read_text(encoding="utf-8"))
        (dst / "layout.json").write_text(json.dumps([m for m in lay if m.get("kind") != "shadow"], ensure_ascii=False, indent=1), encoding="utf-8")
    if "--notidy" not in sys.argv:
        tidy(dst, S)
    import rig_page
    rig_page.build(dst, S)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
