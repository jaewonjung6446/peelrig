"""애니에서 벌어지는 틈(갈라짐)만큼 파츠를 늘려 메운다 (2026-11-14 사용자 "부족한 만큼 파츠를 늘려서 갈라짐을 줄이자").

파츠는 뼈에 붙은 딱딱한 그림이라, 돌거나 움직이면 맞닿은 곳이 벌어져 뒤가 비친다.
1) 모든 애니를 30fps 로 리깅 페이지와 같은 계산(solve)으로 돌려 프레임마다 합친 알파를 만든다.
2) 틈 = 닫기(close)로 메워지는 가는 빈 곳 중, 근처 파츠들의 쉬는 자세로 되짚으면 원래 그림 안쪽이던 곳
   (원래부터 비어 있던 실루엣 오목한 곳은 빠짐).
3) 틈 픽셀마다 뒤쪽 파츠부터, 쉬는 자세에서 앞 파츠에 가려지는 자리라면 그 파츠가 맡는다
   (쉬는 자세 모습은 그대로). 맡은 자리를 모아 그 파츠를 자기 가장자리 색으로 늘린다.
4) 늘린 파츠로 다시 재서 남은 틈이 있으면 한 번 더 (최대 passes 번).
원본 파츠는 seam_base/ 에 두고 늘 거기서 다시 만든다 (애니가 바뀌어도 다시 돌리면 됨).
11-14 15시 더함 (사용자 3번 "인근 겹치는 부분과 움직임에서 갈라짐을 대비"):
 5) 쉬는 자세 겹침: 뒤 파츠가 맞닿은 앞 파츠 밑으로 REST px(기본 6, SPINE_SEAM_REST=0 끔) 들어가게 미리 늘림 — 애니 없이도
 6) 시험 움직임: 애니에 없더라도 뼈마다 ±PROBE 도(기본 12, SPINE_SEAM_PROBE=0 끔) 돌려 보고 그 틈도 메움
    (페이지에서 나중에 만든 애니도 대비). 시험 프레임은 rig_project 에 안 남김. 보고서엔 probe 로 따로.

  python seam_fill.py runs/<결과>            → parts/*.png·layout.json·rig_project.json 고침, seam_fill.json·seam_fill.png
  python seam_fill.py runs/<결과> --dry      → 재기만
"""
import argparse, json, math, shutil, sys, tempfile, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PAD = 96          # 캔버스 밖으로 움직이는 몫
R_CLOSE = 7       # 이 반지름보다 가는 틈만 (넓은 빈 곳은 원래 모양)
FPS = 30
import os
REST = int(os.environ.get("SPINE_SEAM_REST", "6"))
PROBE = float(os.environ.get("SPINE_SEAM_PROBE", "12"))
EDGE_CLEAN = os.environ.get("SPINE_EDGE_CLEAN", "1") != "0"   # 11-19 늘린 곳 색을 외곽선 말고 안쪽 밑색에서 (edge_clean.seam_src)
# 12-03: gaps are measured on the same stretchy mesh the rig page draws (mesh_skin.MeshPose), not by moving every part rigidly with its
# bone. The rigid model saw large fake gaps around chain / physics parts (a cape swinging as one piece) and grew a cape by 55k px;
# those grown pixels then showed as loose strips in the real (mesh) render. Off with SPINE_SEAM_MESH=0 (old rigid measure).
SEAM_MESH = os.environ.get("SPINE_SEAM_MESH", "1") not in ("0", "false", "off")
# grown pixels stay within this distance of the part's original outline (a seam gap is thin; far growth only shows up as strips)
GROW_MAX = float(os.environ.get("SPINE_SEAM_GROW_MAX", "16"))
STEP = max(1, int(os.environ.get("SPINE_SEAM_STEP", "2")))   # measure every STEP-th frame (the mesh measure is slower than the rigid one)


# ───── 리깅 페이지(rig_template.html)와 같은 계산 ─────
def mul(m, n):
    return [m[0]*n[0]+m[2]*n[1], m[1]*n[0]+m[3]*n[1], m[0]*n[2]+m[2]*n[3], m[1]*n[2]+m[3]*n[3],
            m[0]*n[4]+m[2]*n[5]+m[4], m[1]*n[4]+m[3]*n[5]+m[5]]


def sample(A, bn, tt):
    ks = A["bones"].get(bn) or []
    if not ks:
        return {"r": 0, "x": 0, "y": 0, "sx": 1, "sy": 1}
    g = lambda k: {c: k.get(c, 1 if c in ("sx", "sy") else 0) for c in ("r", "x", "y", "sx", "sy")}
    if tt <= ks[0]["t"]:
        return g(ks[0])
    if tt >= ks[-1]["t"]:
        return g(ks[-1])
    i = 0
    while ks[i + 1]["t"] < tt:
        i += 1
    a, b = g(ks[i]), g(ks[i + 1])
    u = (tt - ks[i]["t"]) / (ks[i + 1]["t"] - ks[i]["t"])
    c = ks[i].get("c") or ("smooth" if A.get("smooth") else "linear")   # 11-22 키마다 곡선 (rig_template EASE 와 같음)
    u = {"smooth": u * u * (3 - 2 * u), "in": u ** 3, "out": 1 - (1 - u) ** 3, "step": 0.0}.get(c, u)
    return {c: a[c] + (b[c] - a[c]) * u for c in a}


def solve(S, A, tt):
    W = {}

    def go(bn):
        if bn in W:
            return W[bn]
        b = S["bones"][bn]
        P = go(b["parent"]) if b.get("parent") else [1, 0, 0, 1, 0, 0]
        p = sample(A, bn, tt) if A else {"r": 0, "x": 0, "y": 0, "sx": 1, "sy": 1}
        c, s = math.cos(math.radians(p["r"])), math.sin(math.radians(p["r"]))
        L = [1, 0, 0, 1, b["px"] + p["x"], b["py"] + p["y"]]
        L = mul(L, [c * p["sx"], s * p["sx"], -s * p["sy"], c * p["sy"], 0, 0])
        L = mul(L, [1, 0, 0, 1, -b["px"], -b["py"]])
        W[bn] = mul(P, L)
        return W[bn]

    for bn in S["bones"]:
        go(bn)
    return W


def inv(m):
    a, b, c, d, e, f = m
    det = a * d - b * c
    return [d / det, -b / det, -c / det, a / det, (c * f - d * e) / det, (b * e - a * f) / det]


def cvm(m, dx=0.0, dy=0.0):
    """페이지 행렬(캔버스→캔버스) 을 PAD 캔버스용 cv2 2x3 으로. dx,dy = 파츠 그림 왼위 자리."""
    a, b, c, d, e, f = m
    return np.float32([[a, c, a * dx + c * dy + e + PAD], [b, d, b * dx + d * dy + f + PAD]])


# ───── 재기 ─────
class Rig:
    def __init__(self, run, S, parts_dir):
        self.run, self.S = run, S
        plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
        Wc, Hc = plan.get("size") or Image.open(run / "source.png").size
        self.size = (int(Wc) + 2 * PAD, int(Hc) + 2 * PAD)
        # 11-30 anim2: 소품(봉 등 "prop": true 파츠)은 몸과 이어진 살이 아니라 틈 재기·늘리기에서 뺌 (표시 없으면 예전과 같음)
        self.parts = [p for p in S["parts"] if (parts_dir / f"{p['name']}.png").exists() and not p.get("prop")]
        self.img = {p["name"]: np.array(Image.open(parts_dir / f"{p['name']}.png").convert("RGBA")) for p in self.parts}
        self.mesh = None
        self.maps = None
        if SEAM_MESH:
            try:
                self.mesh = mesh_pose(run, S, parts_dir)
            except Exception as e:   # 메시를 못 만들면 예전처럼 통째로
                print("seam_fill: mesh measure off:", repr(e)[:200])
                self.mesh = None

    def frames(self):
        out = []
        for an, A in (self.S.get("anims") or {}).items():
            n = max(2, int(round(A.get("dur", 1) * FPS)))
            st = 1 if an.startswith("__probe_") else STEP
            out += [(an, i / FPS, A) for i in range(0, n, st)]
        return out

    def warp(self, p, W, img, keep_map=None):
        """파츠 그림(img: 알파 또는 RGBA)을 이 자세로 PAD 캔버스에. 메시가 있으면 페이지와 같은 메시 변형, 없으면 제 뼈로 통째."""
        if self.mesh is not None and self.mesh.has(p["name"]):
            x0, y0, qx, qy = self.mesh.pose(p["name"], W, self.size, PAD)
            out = np.zeros((self.size[1], self.size[0]) + img.shape[2:], img.dtype)
            if qx is None:
                if keep_map is not None:
                    keep_map.append(None)
                return out
            mx = np.where(np.isnan(qx), -10, qx - p["x"]).astype(np.float32)
            my = np.where(np.isnan(qy), -10, qy - p["y"]).astype(np.float32)
            patch = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            h, w = patch.shape[:2]
            out[y0:y0 + h, x0:x0 + w] = patch
            if keep_map is not None:
                keep_map.append((x0, y0, qx, qy))
            return out
        sx, sy = p["w"] / img.shape[1], p["h"] / img.shape[0]
        M = cvm(mul(W[p["bone"]], [sx, 0, 0, sy, p["x"], p["y"]]))
        if keep_map is not None:
            keep_map.append(None)
        return cv2.warpAffine(img, M, self.size, flags=cv2.INTER_LINEAR, borderValue=0)

    def alphas(self, W):
        """파츠마다 PAD 캔버스 위 알파(0~1), 뒤→앞 순. self.maps = 파츠마다 (x0, y0, 쉬는 자세 x, y) 지도 (메시일 때)."""
        res, maps = [], []
        for p in self.parts:
            res.append(self.warp(p, W, self.img[p["name"]][..., 3], maps).astype(np.float32) / 255)
        self.maps = maps
        return res

    @staticmethod
    def cover(al):
        c = np.zeros_like(al[0])
        for a in al:
            c = c + a * (1 - c)
        return c


def find_gaps(rig, rest_al, rest_C, an, tt, A):
    """이 프레임의 틈 픽셀과, 픽셀마다 맡을 파츠·쉬는 자세 자리."""
    W = rig.S and solve(rig.S, A, tt)
    al = rig.alphas(W)
    C = rig.cover(al)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_CLOSE + 1, 2 * R_CLOSE + 1))
    closed = cv2.morphologyEx((C > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, k) > 0
    cand = closed & (C < 0.9)
    if not cand.any():
        return C, []
    ys, xs = np.nonzero(cand)
    Hh, Ww = C.shape
    near = []
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * R_CLOSE + 3, 2 * R_CLOSE + 3))
    for a in al:
        near.append(cv2.dilate((a > 0.3).astype(np.uint8), kd)[ys, xs] > 0)
    near = np.array(near)                       # (parts, n)
    inv_m = [inv(W[p["bone"]]) for p in rig.parts]
    qs = []
    for i, m in enumerate(inv_m):   # 쉬는 자세 캔버스(PAD 포함) 자리
        X, Y = xs - PAD, ys - PAD
        qx, qy = m[0] * X + m[2] * Y + m[4] + PAD, m[1] * X + m[3] * Y + m[5] + PAD
        mp = rig.maps[i] if rig.maps else None
        if mp is not None:   # 메시: 그 픽셀이 메시(+둘레 띠)에 닿으면 메시가 되짚는 쉬는 자세 자리
            x0, y0, mx, my = mp
            ix, iy = xs - x0, ys - y0
            ok = (ix >= 0) & (iy >= 0) & (ix < mx.shape[1]) & (iy < mx.shape[0])
            vx = np.full(len(xs), np.nan, np.float32); vy = np.full(len(xs), np.nan, np.float32)
            vx[ok] = mx[iy[ok], ix[ok]]; vy[ok] = my[iy[ok], ix[ok]]
            good = ~np.isnan(vx)
            qx = np.where(good, vx + PAD, qx); qy = np.where(good, vy + PAD, qy)
        qs.append((qx, qy))

    def at(img, qx, qy):
        ix, iy = np.clip(np.round(qx).astype(int), 0, Ww - 1), np.clip(np.round(qy).astype(int), 0, Hh - 1)
        return img[iy, ix]

    rc = np.array([at(rest_C, *q) for q in qs])  # 근처 파츠로 되짚은 쉬는 자세 덮임
    nn = near.sum(0)
    interior = (nn >= 2) & np.all(np.where(near, rc >= 0.5, True), axis=0)
    # 같은 자리가 쉬는 자세에서도 (같은 파츠 자리로) 비어 있었다면 원래 틈이 아님 → 위에서 걸러짐
    out = []
    for j in np.nonzero(interior)[0]:
        out.append((xs[j], ys[j], near[:, j], [(q[0][j], q[1][j]) for q in qs], 1 - C[ys[j], xs[j]]))
    return C, out


def front_cover(rest_al):
    """파츠 i 보다 앞 파츠들이 쉬는 자세에서 덮는 정도 (i 의 늘린 곳이 보이지 않을 자리)."""
    n = len(rest_al)
    fc = [None] * n
    c = np.zeros_like(rest_al[0])
    for i in range(n - 1, -1, -1):
        fc[i] = c.copy()
        c = c + rest_al[i] * (1 - c)
    return fc


def measure(rig, ref_C=None):
    """ref_C: '원래 그림 안쪽' 기준 덮임. 늘린 파츠로 다시 재면 기준이 넓어져 틈이 늘어 보여서(11-14) 처음 것을 고정해 넘긴다."""
    W0 = solve(rig.S, None, 0)
    rest_al = rig.alphas(W0)
    rest_C = rig.cover(rest_al) if ref_C is None else ref_C
    stats, gaps_all = {}, []
    worst = (0, None)
    for an, tt, A in rig.frames():
        C, g = find_gaps(rig, rest_al, rest_C, an, tt, A)
        s = stats.setdefault(an, {"frames": 0, "gap_px": 0.0, "max_px": 0.0})
        v = float(sum(x[4] for x in g))
        s["frames"] += 1; s["gap_px"] += v; s["max_px"] = max(s["max_px"], v)
        if v > worst[0]:
            worst = (v, (an, tt))
        gaps_all.append(g)
    for s in stats.values():
        s["mean_px"] = round(s["gap_px"] / max(1, s["frames"]), 1)
        s["gap_px"] = round(s["gap_px"], 1); s["max_px"] = round(s["max_px"], 1)
    return rest_al, rest_C, gaps_all, stats, worst


def assign(rig, rest_al, gaps_all):
    """틈 픽셀 → 맡을 파츠의 쉬는 자세 자리(가려진 곳만). 파츠별 필요 지도."""
    fc = front_cover(rest_al)
    shape = rest_al[0].shape
    need = [np.zeros(shape, np.uint8) for _ in rig.parts]
    lost = 0
    for g in gaps_all:
        for x, y, nr, qs, w in g:
            done = False
            for i in np.nonzero(nr)[0]:   # 뒤 파츠부터
                qx, qy = qs[i]
                ix, iy = int(round(qx)), int(round(qy))
                if not (0 <= ix < shape[1] and 0 <= iy < shape[0]):
                    continue
                if fc[i][iy, ix] >= 0.95 or rest_al[i][iy, ix] >= 0.95:
                    need[i][iy, ix] = 1
                    done = True
                    break
            lost += 0 if done else 1
    return need, fc, lost


def probe_anims(S, deg=PROBE):
    """뼈마다 -deg/+deg 두 프레임 (파츠가 붙은 뼈와 그 자손이 있는 뼈만)."""
    if deg <= 0:
        return {}
    used = {p["bone"] for p in S["parts"]}
    kids = {}
    for bn, b in S["bones"].items():
        if b.get("parent"):
            kids.setdefault(b["parent"], []).append(bn)

    def has(bn):
        return bn in used or any(has(k) for k in kids.get(bn, []))
    out = {}
    for bn, b in S["bones"].items():
        if not b.get("parent") or not has(bn):
            continue
        out[f"__probe_{bn}"] = {"dur": 2 / FPS, "bones": {bn: [{"t": 0, "r": -deg}, {"t": 1 / FPS, "r": deg}]}}
    return out


def rest_need(rig, rest_al, fc, r=REST):
    """쉬는 자세에서 뒤 파츠가 맞닿은 앞 파츠 밑으로 r px 들어가게 할 자리 (앞 파츠에 가려져 안 보이는 곳만)."""
    need = [np.zeros(rest_al[0].shape, np.uint8) for _ in rig.parts]
    if r <= 0:
        return need
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    kt = np.ones((5, 5), np.uint8)
    for i in range(len(rig.parts)):
        own = rest_al[i] > 0.6
        if not own.any():
            continue
        # 앞 파츠와 맞닿은 테두리에서만 (실루엣 바깥 가장자리는 늘리지 않음)
        touch = (cv2.dilate(own.astype(np.uint8), kt) > 0) & ~own & (fc[i] >= 0.95)
        if touch.sum() < 3:
            continue
        band = (cv2.dilate(touch.astype(np.uint8), k) > 0) & ~own & (fc[i] >= 0.95)
        need[i] = band.astype(np.uint8)
    return need


def grow(rig, need, fc, rest_al, margin=2, base_al=None):
    """필요 지도만큼 파츠 그림을 늘림 (가려진 자리에서만, 색 = 가장 가까운 자기 픽셀). 바뀐 파츠 이름·더한 픽셀.
    base_al: 늘리기 전 쉬는 자세 알파 — 늘린 곳은 그 윤곽에서 GROW_MAX px 안만 (12-03)."""
    from scipy.ndimage import distance_transform_edt
    changed = {}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    for i, p in enumerate(rig.parts):
        if not need[i].any():
            continue
        own = rest_al[i] > 0.6
        m = cv2.morphologyEx(need[i], cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        m = cv2.dilate(m, k) > 0
        # 자기 가장자리에서 필요 자리까지 이어지게: (자기 ∪ 필요) 닫기
        m = (cv2.morphologyEx((own | m).astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & ~own
        m &= (fc[i] >= 0.95)                     # 쉬는 자세에선 앞 파츠에 가려지는 곳만
        if GROW_MAX > 0 and base_al is not None:   # 원래 윤곽에서 GROW_MAX px 안만 (먼 곳은 틈이 아니라 떨어진 조각으로 보임)
            m &= cv2.distanceTransform((base_al[i] <= 0.6).astype(np.uint8), cv2.DIST_L2, 5) <= GROW_MAX
        if not m.any():
            continue
        im = rig.img[p["name"]]
        sx, sy = im.shape[1] / p["w"], im.shape[0] / p["h"]
        assert abs(sx - 1) < 1e-6 and abs(sy - 1) < 1e-6, "파츠 그림과 자리 크기가 다름"
        # PAD 캔버스 → 새 파츠 상자
        ys, xs = np.nonzero(m)
        x0 = min(p["x"], xs.min() - PAD); y0 = min(p["y"], ys.min() - PAD)
        x1 = max(p["x"] + p["w"], xs.max() - PAD + 1); y1 = max(p["y"] + p["h"], ys.max() - PAD + 1)
        nw, nh = int(x1 - x0), int(y1 - y0)
        big = np.zeros((nh, nw, 4), np.uint8)
        ox, oy = int(p["x"] - x0), int(p["y"] - y0)
        big[oy:oy + p["h"], ox:ox + p["w"]] = im
        add = np.zeros((nh, nw), bool)
        add[ys - PAD - int(y0), xs - PAD - int(x0)] = True
        a = big[..., 3]
        src = a >= 200                           # 색을 빌릴 자기 픽셀 (반투명 가장자리 말고)
        if not src.any():
            src = a > 0
        rim_cov = None
        if EDGE_CLEAN:   # 경계 청소 (11-19): 가장자리 어두운 테두리(외곽선)는 색 빌리기에서 빼고, 늘릴 자리에 붙은 자기 선(쉬는 자세에 가려진 곳)은 안쪽 색으로
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import edge_clean
            fcl = np.zeros((nh, nw), np.float32)
            Hf, Wf = fc[i].shape
            fy0, fx0 = int(y0) + PAD, int(x0) + PAD
            sy0, sx0, sy1, sx1 = max(0, fy0), max(0, fx0), min(Hf, fy0 + nh), min(Wf, fx0 + nw)
            if sy1 > sy0 and sx1 > sx0:
                fcl[sy0 - fy0:sy1 - fy0, sx0 - fx0:sx1 - fx0] = fc[i][sy0:sy1, sx0:sx1]
            src, rim_cov = edge_clean.seam_src(big, src, fcl, add)
        if EDGE_CLEAN:   # 안쪽 색을 부드럽게 번져서 (부챗살 줄무늬 줄이기)
            col = edge_clean.smooth_colors(big, src)
        else:
            _, (iy, ix) = distance_transform_edt(~src, return_indices=True)
            col = big[iy, ix, :3]
            col = cv2.GaussianBlur(col, (3, 3), 0)   # 늘린 곳 줄무늬 줄이기
        tgt = add | (add_n := (cv2.dilate(add.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (a < 200) & (a > 0))
        if rim_cov is not None and rim_cov.any():
            tgt = tgt | rim_cov
        big[tgt, :3] = col[tgt]
        big[add, 3] = 255
        big[add_n, 3] = 255
        rig.img[p["name"]] = big
        p.update({"x": int(x0), "y": int(y0), "w": nw, "h": nh})
        changed[p["name"]] = changed.get(p["name"], 0) + int(add.sum())
    return changed


def compare_png(rig, base_img, base_parts, worst, out):
    """가장 틈이 컸던 프레임: 고치기 전 | 고친 뒤 (어두운 바탕, 틈은 바탕색으로 보임)."""
    if not worst[1]:
        return None
    an, tt = worst[1]
    A = rig.S["anims"][an]

    def comp(imgs, parts):
        W = solve(rig.S, A, tt)
        cv_ = np.zeros((rig.size[1], rig.size[0], 4), np.float32)
        for p in parts:
            im = imgs[p["name"]].astype(np.float32) / 255
            w = rig.warp(p, W, im)
            al = w[..., 3:4]
            cv_[..., :3] = w[..., :3] * al + cv_[..., :3] * (1 - al)
            cv_[..., 3:4] = al + cv_[..., 3:4] * (1 - al)
        bg = np.array([52, 42, 38], np.float32) / 255   # (38,42,52) RGB → 그대로 RGB 순
        bg = np.array([38, 42, 52], np.float32) / 255
        rgb = cv_[..., :3] + bg * (1 - cv_[..., 3:4])
        return (rgb * 255).clip(0, 255).astype(np.uint8)

    a = comp(base_img, base_parts)
    b = comp(rig.img, rig.parts)
    ys, xs = np.nonzero(rig.cover(rig.alphas(solve(rig.S, A, tt))) > 0.05)
    y0, y1, x0, x1 = max(0, ys.min() - 10), ys.max() + 10, max(0, xs.min() - 10), xs.max() + 10
    a, b = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    sep = np.full((a.shape[0], 8, 3), 255, np.uint8)
    Image.fromarray(np.concatenate([a, sep, b], 1)).save(out)
    return {"anim": an, "t": round(tt, 3)}


def mesh_pose(run, S, parts_dir):
    """seam_fill 이 잴 메시: 늘리기 전 원본 파츠(parts_dir)로 페이지와 같은 메시를 만들어(seam_base/mesh/ 에 캐시) MeshPose 로."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import mesh_skin
    if not mesh_skin.enabled():
        return None
    run = Path(run)
    work = (run / "seam_base" / "mesh") if (run / "seam_base").exists() else Path(tempfile.mkdtemp(prefix="seam_mesh_"))
    (work / "parts").mkdir(parents=True, exist_ok=True)
    names = [p["name"] for p in S["parts"] if (Path(parts_dir) / f"{p['name']}.png").exists()]
    for n in names:
        src, dst = Path(parts_dir) / f"{n}.png", work / "parts" / f"{n}.png"
        if not dst.exists() or dst.read_bytes() != src.read_bytes():
            shutil.copy2(src, dst)
    lay = [{"name": p["name"], "x": p["x"], "y": p["y"], "w": p["w"], "h": p["h"]} for p in S["parts"] if p["name"] in names]
    (work / "layout.json").write_text(json.dumps(lay), encoding="utf-8")
    shutil.copy2(run / "plan.json", work / "plan.json")
    (work / "rig_project.json").write_text(json.dumps({"parts": S["parts"]}), encoding="utf-8")
    meshes = mesh_skin.build(work, log=lambda *a: None)["parts"]
    return mesh_skin.MeshPose(S, meshes, names)


def fold(stats):
    """시험 움직임(__probe_*) 통계를 probe 하나로 묶음."""
    out, pr = {}, {"frames": 0, "gap_px": 0.0, "max_px": 0.0}
    for k, s in stats.items():
        if k.startswith("__probe_"):
            pr["frames"] += s["frames"]; pr["gap_px"] += s["gap_px"]; pr["max_px"] = max(pr["max_px"], s["max_px"])
        else:
            out[k] = s
    if pr["frames"]:
        pr["mean_px"] = round(pr["gap_px"] / pr["frames"], 1); pr["gap_px"] = round(pr["gap_px"], 1)
        out["probe"] = pr
    return out


def main(run, dry=False, passes=3, log=print):
    run = Path(run)
    pj = run / "rig_project.json"
    S = json.loads(pj.read_text(encoding="utf-8"))
    probes = probe_anims(S)
    if not S.get("anims") and not probes and REST <= 0:
        log("틈 메우기: 애니가 없어 건너뜀"); return None
    base = run / "seam_base"
    if base.exists():   # 파츠를 새로 자른 뒤면(지난번 내가 쓴 것과 다르면) 보관본을 버리고 새로
        import hashlib
        md = json.loads((base / "out_md5.json").read_text(encoding="utf-8")) if (base / "out_md5.json").exists() else {}
        for q in (run / "parts").glob("*.png"):
            h = hashlib.md5(q.read_bytes()).hexdigest()
            b = base / "parts" / q.name
            if h != md.get(q.name) and not (b.exists() and h == hashlib.md5(b.read_bytes()).hexdigest()):
                log("틈 메우기: 파츠가 새로 잘려 보관본을 새로 만듦"); shutil.rmtree(base); break
    if not base.exists() and not dry:   # 원본 보관 (다시 돌리면 늘 여기서)
        base.mkdir()
        shutil.copytree(run / "parts", base / "parts")
        shutil.copy2(run / "layout.json", base / "layout.json")
        (base / "parts_xywh.json").write_text(json.dumps({p["name"]: [p["x"], p["y"], p["w"], p["h"]] for p in S["parts"]}), encoding="utf-8")
    src_dir = base / "parts" if base.exists() else run / "parts"
    if base.exists():   # 원본 자리로 되돌린 뒤 시작
        xywh = json.loads((base / "parts_xywh.json").read_text(encoding="utf-8"))
        for p in S["parts"]:
            if p["name"] in xywh:
                p["x"], p["y"], p["w"], p["h"] = xywh[p["name"]]
    t0 = time.time()
    rig = Rig(run, S, src_dir)
    rig.S = dict(S, anims={**(S.get("anims") or {}), **probes})   # 시험 움직임은 재기만, 저장 안 함
    base_img = dict(rig.img)
    base_parts = [dict(p) for p in rig.parts]
    rest_al, rest_C, gaps, before, worst = measure(rig)
    base_al = [a.copy() for a in rest_al]
    before = fold(before)
    log(f"틈 메우기: 고치기 전 " + ", ".join(f"{a} 평균 {s['mean_px']}·최대 {s['max_px']}px" for a, s in before.items()))
    grown, lost, after, it = {}, 0, before, 0
    rest_px = 0
    for it in range(passes):
        if (sum(s["gap_px"] for s in after.values()) < 1 and (it > 0 or REST <= 0)) or dry:
            break
        need, fc, lost = assign(rig, rest_al, gaps)
        if it == 0 and REST > 0:   # 쉬는 자세 겹침 (맞닿은 앞 파츠 밑으로 REST px)
            rn = rest_need(rig, rest_al, fc)
            rest_px = int(sum(int((r_ & ~n_.astype(bool)).sum()) for r_, n_ in zip([x > 0 for x in rn], need)))
            need = [np.maximum(n_, r_) for n_, r_ in zip(need, rn)]
        ch = grow(rig, need, fc, rest_al, base_al=base_al)
        if not ch:
            break
        for k_, v in ch.items():
            grown[k_] = grown.get(k_, 0) + v
        prev_tot = sum(s_["gap_px"] / max(1, s_["frames"]) for s_ in after.values())
        rest_al, _, gaps, after, w2 = measure(rig, rest_C)
        after = fold(after)
        tot = sum(s_["gap_px"] / max(1, s_["frames"]) for s_ in after.values())
        log(f"틈 메우기 {it + 1}차: 늘린 파츠 " + ", ".join(f"{k_} +{v}px" for k_, v in ch.items()) +
            " → " + ", ".join(f"{a} 평균 {s['mean_px']}·최대 {s['max_px']}px" for a, s in after.items()))
        if tot > 0.95 * prev_tot:   # 12-03: 5% 도 안 줄면 그만 (한 차례 더 돌려도 거의 그대로였음)
            break
    rep = {"before": before, "after": after, "grown_px": grown, "rest_overlap_px": rest_px, "rest_r": REST, "probe_deg": PROBE,
           "unassigned_px_last": lost, "passes": it + (0 if dry else 1),
           "sec": round(time.time() - t0, 1)}
    if grown and not dry:
        for p in rig.parts:
            if p["name"] in grown:
                Image.fromarray(rig.img[p["name"]]).save(run / "parts" / f"{p['name']}.png")
        lay = json.loads((base / "layout.json").read_text(encoding="utf-8"))
        geo = {p["name"]: p for p in rig.parts}
        for m in lay:
            if m["name"] in geo:
                g = geo[m["name"]]
                m.update({"x": g["x"], "y": g["y"], "w": g["w"], "h": g["h"]})
                if m["name"] in grown:
                    m["seam_px"] = grown[m["name"]]
        (run / "layout.json").write_text(json.dumps(lay, ensure_ascii=False, indent=1), encoding="utf-8")
        pj.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
        import hashlib
        (base / "out_md5.json").write_text(json.dumps({q.name: hashlib.md5(q.read_bytes()).hexdigest() for q in (run / "parts").glob("*.png")}), encoding="utf-8")
        rep["compare"] = compare_png(rig, base_img, base_parts, worst, run / "seam_fill.png")
    (run / "seam_fill.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--passes", type=int, default=3)
    a = ap.parse_args()
    print(json.dumps(main(a.run, a.dry, a.passes), ensure_ascii=False, indent=1))
