"""파츠를 가중치 메시로 (2026-11-14 저녁 사용자 "통 그림 조각 → 가중치 메시").

게임 아티스트 스파인(73개)은 99% 가 가중치 메시(중앙값 hull 31·정점 34, 정점당 뼈 1~3개)라 관절이 휘어서 이어진다.
우리 파츠는 딱딱한 그림이라 돌리면 맞닿은 곳이 벌어졌다. 여기서:
 1) build(run): 파츠 알파 윤곽으로 hull(24~40점, 알파를 다 감싸고 파츠 그림 칸 안) + 안쪽 점(눈금 + 다른 파츠와 맞닿은 곳)
    → 구속 들로네(빠진 hull 변은 가운데 점을 넣어 맞춤) 삼각형. 정점마다 다른 파츠 알파까지 거리(near), 파츠 두께(thick).
    run/mesh.json (파츠 그림 md5 가 같으면 다시 안 만듦).
 2) weights(S, meshes, part): 뼈 구조는 페이지에서 바뀔 수 있어 가중치는 그때그때 같은 식으로 (rig_template.html meshW 와 똑같이):
    조상·자손 뼈(부모·자식, 손자도)의 파츠 Q 와 관절 J(둘 사이 도는 뼈 축)에 대해 w = 0.5·fall(d_Q/R)·fall(|v-J|/(1.5R)), R = clamp(0.5·min(두께), 10, 70).
    이음선 바로 위는 양쪽 파츠 정점이 둘 다 50:50 이라 붙어서 움직인다. 다른 뼈 몫 합 ≤ 0.66, 상위 2개(정점당 뼈 ≤ 3).
 3) render/alpha: 페이지·스파인처럼 v' = Σ w·W[뼈]·v (선형 블렌드 스키닝), 삼각형마다 아핀으로 그림 (seam_fill 재기·평가용).
켜기 SPINE_MESH=1 (rig_page 가 mesh.json 을 넣고 페이지·스파인 JSON 이 메시로), 끄면 예전 딱딱한 조각.
11-17 가벼운 메시 옵션 SPINE_MESH_SLIM=1 (정점 60~78% 줄지만 틈 모자람이 늘어 기본 끔, 아래 SL_* 설명).
11-17 파츠별 AI 프로필 옵션 SPINE_MESH_AI=1 (mesh_ai.py: 오퍼스가 파츠마다 rigid/limb/core/soft 를 고르고 코드가 메시·가중치, 기본 끔).

11-14 밤 '늘어나는 메시'(SPINE_MESH_MODE=stretch, 기본 켬 — 끄기 SPINE_MESH=0, 예전 관절 식 SPINE_MESH_MODE=joint): 위 관절 식은 정점마다 따로 거리를 재 두 레이어가 이음선에서 안 맞고
(틈 거의 그대로), 형제·사촌 뼈 파츠(시험 그림 틈의 70%)는 아예 안 다뤘다. 그래서 '자리마다 하나인 마당':
  κ_Q(x) = 파츠 Q 마스크를 σ=0.6·R_Q 로 흐린 값, λ(x) = 맞닿은 두 파츠 윤곽이 둘 다 R 안인 곳 1 (→2R 에서 0, 3px 흐림),
  정점 가중치 = λ·(뼈별 최대 κ 비율) + (1-λ)·제 뼈.  x 만의 함수라 그 자리 모든 레이어(앞·뒤·옆 파츠)가 똑같이 움직여 안 벌어짐.
  팔이 몸 위에 크게 겹친 곳처럼 한 윤곽이 깊으면 λ=0 → 제 뼈 그대로(팔다리 모양 유지).
  띠(남의 뼈 몫 0.03~0.98)는 12~24px 줄로 촘촘히, 밖은 2배씩 성기게. 저장 lam·kap(이웃 파츠 이름별) → 뼈는 페이지에서 그때그때.
"""
import hashlib, json, math, os, re, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HULL_MAX = int(os.environ.get("SPINE_MESH_HULL", "40"))
NEAR_MAX = 80.0   # 이보다 먼 파츠 거리는 안 적음 (R 최대 70)
VER = 3
MODE = os.environ.get("SPINE_MESH_MODE", "stretch")   # stretch(11-14 밤, 기본) | joint(예전 관절 식)
GLUE = os.environ.get("SPINE_MESH_GLUE", "0") not in ("0", "", "false")   # 형제·사촌 뼈 파츠 맞닿은 hull 도 붙임


def enabled():
    """11-14 밤부터 기본 켬 (늘어나는 메시 + seam_fill 이 틈 모자람 시험 그림 두 장 242→0.6, 681→0.06). 끄기 SPINE_MESH=0."""
    return os.environ.get("SPINE_MESH", "1") not in ("0", "", "false")


# ───────────── 메시 만들기 ─────────────
def _poly_for(mask, w, h):
    """알파를 감싸는 hull 다각형 (그림 칸 안, 점 ≤ HULL_MAX). (N,2) float, 잃은 알파 비율."""
    a = (mask > 8).astype(np.uint8)
    if not a.any():
        return None, 0.0
    tot = float(mask.sum())
    best = None
    for eps in (1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0, 9.0, 12.0, 16.0, 21.0, 28.0):
        k = int(math.ceil(eps)) + 2
        m = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        n, _ = cv2.connectedComponents(m)
        r = 5
        while n > 2 and r < 60:    # 떨어진 조각은 닫기로 한 덩어리로
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            n, _ = cv2.connectedComponents(m); r *= 2
        if n > 2:   # 그래도 따로면 볼록 껍질
            pts = cv2.findNonZero(a)
            m = np.zeros_like(a); cv2.fillConvexPoly(m, cv2.convexHull(pts), 1)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        poly = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(poly) < 3:
            continue
        # 잃은 알파 (다각형 밖)
        pm = np.zeros_like(a); cv2.fillPoly(pm, [np.round(poly).astype(np.int32)], 1)
        pm = cv2.dilate(pm, np.ones((3, 3), np.uint8))   # 꼭짓점 둥글림 오차 1px
        lost = float(mask[pm == 0].sum()) / max(1.0, tot)
        if lost > 0.002 and best is not None:
            break
        best = (poly, lost)
        if len(poly) <= HULL_MAX:
            break
    poly, lost = best
    # 픽셀 가운데 → 픽셀 가장자리 좌표 (윤곽 점은 픽셀 칸 안, 칸 바깥쪽으로 0.5 내밀고 그림 칸 [0,w]x[0,h] 안으로)
    cx, cy = poly.mean(0)
    d = poly - [cx, cy]; nrm = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    poly = poly + 0.5 + 0.5 * d / nrm
    poly[:, 0] = poly[:, 0].clip(0, w); poly[:, 1] = poly[:, 1].clip(0, h)
    if _area(poly) < 0:
        poly = poly[::-1]
    return poly, lost


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _seg_dist(pts, poly):
    """점들에서 다각형 변까지 최소 거리."""
    a = poly; b = np.roll(poly, -1, axis=0)
    ab = b - a; L = (ab ** 2).sum(1) + 1e-9
    P = pts[:, None, :]
    t = (((P - a[None]) * ab[None]).sum(2) / L[None]).clip(0, 1)
    q = a[None] + t[..., None] * ab[None]
    return np.sqrt(((P - q) ** 2).sum(2)).min(1)


def _inside(pts, poly):
    pth = poly.astype(np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(pth, (float(x), float(y)), False) > 0 for x, y in pts], bool)


def _triangulate(hull, inner):
    """hull 변이 다 들어간 들로네 (빠진 변은 가운데 점을 hull 에 넣어 맞춤). 돌려주기: hull, inner, 삼각형 (K,3)."""
    from scipy.spatial import Delaunay
    hull = [tuple(p) for p in hull]
    # 11-19: 빠진 변이 계속 빠지면(겹친·거의 같은 점) 매번 hull 이 두 배가 돼 14번이면 수천 배 → 몇 시간 멈춤.
    # 늘어날 상한을 두고, 넘으면 그대로 삼각형을 쓴다(빠진 변 몇 개는 안쪽 판정으로 걸러짐).
    cap = max(4 * len(hull), 400)
    for _ in range(14):
        P = np.array(hull + [tuple(p) for p in inner], np.float64)
        T = Delaunay(P, qhull_options="QJ" if len(P) < 5 else "Qbb Qc Qz").simplices
        E = set()
        for t in T:
            for i in range(3):
                a, b = int(t[i]), int(t[(i + 1) % 3]); E.add((min(a, b), max(a, b)))
        n = len(hull)
        miss = [i for i in range(n) if (min(i, (i + 1) % n), max(i, (i + 1) % n)) not in E]
        if not miss or len(hull) + len(miss) > cap:
            break
        for i in sorted(miss, reverse=True):
            a, b = hull[i], hull[(i + 1) % n]
            hull.insert(i + 1, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
    P = np.array(hull + [tuple(p) for p in inner], np.float64)
    H = np.array(hull)
    keep = []
    for t in T if not miss else Delaunay(P).simplices:
        q = P[t]
        ar = 0.5 * ((q[1, 0] - q[0, 0]) * (q[2, 1] - q[0, 1]) - (q[2, 0] - q[0, 0]) * (q[1, 1] - q[0, 1]))
        if abs(ar) < 1e-3:
            continue
        if _inside(q.mean(0, keepdims=True), H)[0]:
            keep.append(t if ar > 0 else t[[0, 2, 1]])
    return H, np.array(inner).reshape(-1, 2), np.array(keep, np.int32)


def _fps(pts, k, min_d):
    """먼 점 고르기 (서로 min_d 이상)."""
    if not len(pts):
        return np.zeros((0, 2))
    out = [pts[len(pts) // 2]]
    d = np.linalg.norm(pts - out[0], axis=1)
    while len(out) < k:
        i = int(d.argmax())
        if d[i] < min_d:
            break
        out.append(pts[i]); d = np.minimum(d, np.linalg.norm(pts - pts[i], axis=1))
    return np.array(out)


def build_part(alpha, x0, y0, others):
    """alpha: 파츠 그림 알파(h,w). others: {이름: 캔버스 알파>0.5 거리 지도(float32, 캔버스 크기)}.
    돌려주기 dict(v=캔버스 좌표, t, hull, near, thick, lost)."""
    h, w = alpha.shape
    poly, lost = _poly_for(alpha, w, h)
    if poly is None:
        return None
    big = max(w, h)
    s = max(14.0, big / 4.5, min(w, h) / 2.5)   # 안쪽 눈금 간격
    gx, gy = np.meshgrid(np.arange(s / 2, w, s), np.arange(s / 2, h, s))
    G = np.stack([gx.ravel(), gy.ravel()], 1)
    am = alpha > 8
    G = G[[am[min(h - 1, int(y)), min(w - 1, int(x))] for x, y in G]] if len(G) else G
    inner = list(G)
    # 다른 파츠와 맞닿은 곳(4px 안)의 점 — 관절이 휘는 자리
    ys, xs = np.nonzero(am[::2, ::2]); ys, xs = ys * 2, xs * 2
    if len(xs):
        cont = np.zeros(len(xs), bool)
        for dm in others.values():
            H_, W_ = dm.shape
            cx_, cy_ = (xs + x0).clip(0, W_ - 1), (ys + y0).clip(0, H_ - 1)
            cont |= dm[cy_, cx_] <= 4
        C = np.stack([xs[cont], ys[cont]], 1).astype(np.float64) + 0.5
        inner += list(_fps(C, 10, s / 2))
    inner = np.array(inner).reshape(-1, 2)
    if len(inner):   # hull 변 가까이·서로 너무 가까운 점은 뺌
        inner = inner[_inside(inner, poly) & (_seg_dist(inner, poly) > max(4.0, s * 0.3))]
        if len(inner):
            inner = _fps(inner, 26, max(6.0, s * 0.45))
    H, I, T = _triangulate(poly, inner)
    V = np.concatenate([H, I.reshape(-1, 2)], 0)
    Vc = V + [x0, y0]
    near = []
    for vx, vy in Vc:
        dd = {}
        for nm, dm in others.items():
            H_, W_ = dm.shape
            d = float(dm[int(min(H_ - 1, max(0, vy))), int(min(W_ - 1, max(0, vx)))])
            if d < NEAR_MAX:
                dd[nm] = round(max(d, -NEAR_MAX), 1)
        near.append(dd)
    dt = cv2.distanceTransform(np.pad(am.astype(np.uint8), 1), cv2.DIST_L2, 5)
    return {"v": [[round(float(a), 2), round(float(b), 2)] for a, b in Vc], "t": T.ravel().tolist(), "hull": len(H),
            "near": near, "thick": round(float(dt.max()) * 2, 1), "lost": round(lost, 5)}


def _md5s(run, names):
    h = hashlib.md5()
    lay = json.loads((run / "layout.json").read_text(encoding="utf-8"))
    for m in sorted(lay, key=lambda m: m["name"]):
        if m["name"] in names:
            h.update(f"{m['name']}{m['x']},{m['y']},{m['w']},{m['h']}".encode())
            h.update((run / "parts" / f"{m['name']}.png").read_bytes())
    return h.hexdigest() + f"v{VER}"


def build(run, force=False, log=print):
    """run/mesh.json 만들기 (그림자 파츠 빼고). 파츠가 같으면 있는 것 씀."""
    if MODE == "stretch":
        if os.environ.get("SPINE_MESH_AI", "0") not in ("0", "", "false"):   # 11-17 파츠별 프로필(오퍼스가 고름), 옵션만 — mesh_ai.py
            try:
                import mesh_ai
                return mesh_ai.build(run, force, log)
            except Exception as e:
                log(f"AI 프로필 메시 실패 → 늘어나는 메시로: {e!r}")
        return build_stretch(run, force, log)
    run = Path(run)
    lay = [m for m in json.loads((run / "layout.json").read_text(encoding="utf-8"))
           if m.get("kind") != "shadow" and (run / "parts" / f"{m['name']}.png").exists()]
    names = {m["name"] for m in lay}
    sig = _md5s(run, names)
    out = run / "mesh.json"
    if out.exists() and not force:
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            if old.get("sig") == sig:
                return old
        except Exception:
            pass
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    Wc, Hc = plan.get("size") or Image.open(run / "source.png").size
    Wc, Hc = int(Wc), int(Hc)
    al, dist = {}, {}
    for m in lay:
        im = Image.open(run / "parts" / f"{m['name']}.png").convert("RGBA")
        if im.size != (m["w"], m["h"]):
            im = im.resize((m["w"], m["h"]), Image.LANCZOS)
        a = np.array(im)[..., 3]
        al[m["name"]] = a
        c = np.zeros((Hc, Wc), np.uint8)
        x0, y0 = m["x"], m["y"]
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(Wc, x0 + m["w"]), min(Hc, y0 + m["h"])
        if xb > xa and yb > ya:
            c[ya:yb, xa:xb] = a[ya - y0:yb - y0, xa - x0:xb - x0] > 128
        # 부호 거리: 밖 +, 안 - (안쪽 깊이로 '겹침'과 '맞닿음'을 가름)
        dist[m["name"]] = cv2.distanceTransform((1 - c).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(c, cv2.DIST_L2, 5)
    meshes, nv, nh = {}, [], []
    for m in lay:
        others = {k: v for k, v in dist.items() if k != m["name"]}
        r = build_part(al[m["name"]], m["x"], m["y"], others)
        if r:
            meshes[m["name"]] = r; nv.append(len(r["v"])); nh.append(r["hull"])
    res = {"sig": sig, "parts": meshes,
           "stats": {"parts": len(meshes), "verts_med": float(np.median(nv)) if nv else 0, "hull_med": float(np.median(nh)) if nh else 0,
                     "tris": int(sum(len(x["t"]) // 3 for x in meshes.values())),
                     "lost_alpha_max": max([x["lost"] for x in meshes.values()] or [0])}}
    out.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"메시: 파츠 {len(meshes)}개, 정점 중앙값 {res['stats']['verts_med']}, hull {res['stats']['hull_med']}, 삼각형 {res['stats']['tris']}")
    return res


# ───────────── 가중치 (rig_template.html meshW 와 똑같이) ─────────────
def fall(x):
    if x >= 1:
        return 0.0
    if x <= 0:
        return 1.0
    return 1 - x * x * (3 - 2 * x)


def _below(S, a, b):
    """a 가 b 의 조상이면, a 바로 아래(b 쪽) 뼈 = 둘 사이에서 도는 관절."""
    x = S["bones"].get(b)
    while x and x.get("parent"):
        if x["parent"] == a:
            return x
        x = S["bones"].get(x["parent"])
    return None


def joints(S, meshes, p):
    b = S["bones"].get(p["bone"])
    out = []
    if not b:
        return out
    M = meshes[p["name"]]
    for q in S["parts"]:
        if q["name"] == p["name"] or q["bone"] == p["bone"] or q["name"] not in meshes:
            continue
        c = S["bones"].get(q["bone"])
        if not c:
            continue
        j = _below(S, q["bone"], p["bone"]) or _below(S, p["bone"], q["bone"])   # 조상-자손 뼈면 그 사이 관절 (손자 뼈도)
        if not j:
            continue
        R = min(70.0, max(10.0, 0.5 * min(M["thick"], meshes[q["name"]]["thick"])))
        out.append((q["name"], q["bone"], j["px"], j["py"], R))
    return out


def glues(S, meshes, p):
    """형제·사촌 뼈(조상-자손 아님) 파츠: 맞닿은 테두리만 붙임 (11-14 저녁, 팔↔발 같은 형제 파츠 틈)."""
    out = []
    if not GLUE:
        return out
    for q in S["parts"]:
        if q["name"] == p["name"] or q["bone"] == p["bone"] or q["name"] not in meshes or q["bone"] not in S["bones"]:
            continue
        if _below(S, q["bone"], p["bone"]) or _below(S, p["bone"], q["bone"]):
            continue
        Rc = min(24.0, max(6.0, 0.25 * min(meshes[p["name"]]["thick"], meshes[q["name"]]["thick"])))
        out.append((q["name"], q["bone"], Rc))
    return out


def weights(S, meshes, p):
    """정점마다 [(뼈, 가중치)...] (합 1)."""
    M = meshes[p["name"]]
    if "lam" in M:
        return weights_stretch(S, meshes, p)
    nb = joints(S, meshes, p)
    gl = glues(S, meshes, p)
    res = []
    for i, (x, y) in enumerate(M["v"]):
        ws = {}
        nr = M["near"][i]
        for qn, qb, jx, jy, R in nb:
            d = nr.get(qn)
            if d is None:
                continue
            w = 0.5 * fall(max(0.0, d) / R) * fall(math.hypot(x - jx, y - jy) / (1.5 * R))
            if w > 0.004 and w > ws.get(qb, 0):
                ws[qb] = w
        for qn, qb, Rc in (gl if i < M["hull"] else ()):   # 테두리 점만, Q 안으로 Rc 넘게 깊으면 '겹침'이라 안 붙임
            d = nr.get(qn)
            if d is None or d < -Rc:
                continue
            w = 0.5 * fall(abs(d) / Rc)
            if w > 0.004 and w > ws.get(qb, 0):
                ws[qb] = w
        top = sorted(ws.items(), key=lambda kv: -kv[1])[:2]
        tot = sum(w for _, w in top)
        if tot > 0.66:
            top = [(b, w * 0.66 / tot) for b, w in top]; tot = 0.66
        res.append([(p["bone"], 1 - tot)] + top)
    return res


# ───────────── 늘어나는 메시 (11-14 밤, MODE=stretch) ─────────────
ST_K, ST_RMIN, ST_RMAX = 0.35, 6.0, 40.0          # 파츠 띠 반지름 R = clamp(0.35·두께, 6, 40)
ST_KSIG, ST_LBLUR, ST_FOLO = 0.6, 3.0, 0.03        # κ 흐림 σ=0.6R, λ 흐림 3px, 띠 = 남의 뼈 몫 0.03~0.98
ST_HB = (12.0, 24.0, 0.6)                          # 띠 정점 간격 clamp(0.6·R중앙값, 12, 24)
# 11-17 가벼운 메시(SPINE_MESH_SLIM=1, 옵션만 — 기본 끔): 사용자 "메시가 너무 최적화가 안 됨". 팀 스파인(정점 중앙값 34·hull 31)처럼
#  hull 은 크기 따라 eps 를 키워 SL_HULL 점 안팎(옅은 알파 SL_LOST 까지 잃어도 됨), 안쪽 점은 가중치 마당을 삼각형 직선 보간이
#  SL_TOL 넘게 틀리는 곳에만(한 뼈로만 움직이는 곳은 hull 만), 가중치는 정점당 뼈 ≤ SL_WMAX (넘는 몫을 빼고 다시 나눠 자리 따라 이어지게).
#  시험(시험 그림 세 장): 정점 합 60~78% 줄고 중앙값 36~55·hull 30~31 이지만 틈 모자람이 늘어
#  (시험 그림 애니 0.96→5.4·±20도 3.3→10.7, 10.4→12.4, ±20도 1.2→2.5 px/프레임) 미리 정한 기준(+10% 안)을 못 넘어 기본은 그대로.
SLIM = os.environ.get("SPINE_MESH_SLIM", "0") not in ("0", "", "false")
SL_HULL = 30                       # hull 목표 점 수 (팀 중앙값 31)
SL_LOST = 0.003                    # 잃어도 되는 알파 몫 (알파 가중 합, 옅은 가장자리)
SL_EPS = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 12.0, 15.0, 18.0)
SL_WMAX, SL_WMIN = 3, 0.0          # 정점당 뼈 최대, 이보다 작은 몫은 버림 (0.05 는 구멍·±20도 틈이 더 늘어 0)
SL_TOL, SL_FRAC = 0.12, 0.008     # 안쪽 점: 삼각형 직선 보간 몫이 참 몫과 SL_TOL(뼈 합/2) 넘게 다른 보이는 픽셀에 더함, 그런 픽셀이 SL_FRAC 아래면 끝
SL_DMIN, SL_DHULL = 8.0, 10.0      # 점끼리 최소 간격, hull 변에서 이보다 가까우면 hull 변 위에
SL_PICK, SL_VMAX = 6, 120          # 한 번에 더하는 점, 파츠당 정점 상한
ST_VER = "s3" if SLIM else "s2"


def _ss(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _samp(d, x, y):
    from scipy.ndimage import map_coordinates
    return map_coordinates(d, [np.asarray(y, float) - 0.5, np.asarray(x, float) - 0.5], order=1, mode="nearest")


def _graded(am, act, hb, s, poly):
    """띠는 hb 간격, 띠에서 멀어질수록 2배씩 성긴 정렬 격자 (삼각형 크기가 천천히 바뀌어 얇은 조각 없음)."""
    h, w = am.shape
    if hb is None:
        hb = s
        dist = np.full((h, w), 1e9, np.float32)
    else:
        dist = cv2.distanceTransform((~act).astype(np.uint8), cv2.DIST_L2, 5)
    pts, lv = [], 0
    while True:
        sp = hb * (2 ** lv)
        lo = 0 if lv == 0 else hb * 1.5 * (2 ** lv - 1)
        hi = hb * 1.5 * (2 ** (lv + 1) - 1)
        if sp >= s:
            hi = 1e18
        for r_, yy in enumerate(np.arange(sp / 2, h, sp * 0.866)):
            for xx in np.arange(sp / 2 * (1 + r_ % 2), w, sp):
                iy, ix = min(h - 1, int(yy)), min(w - 1, int(xx))
                if am[iy, ix] and lo <= dist[iy, ix] < hi:
                    pts.append((xx, yy, sp))
        if sp >= s:
            break
        lv += 1
    if not pts:
        return np.zeros((0, 2))
    P = np.array(pts)
    P = P[_inside(P[:, :2], poly) & (_seg_dist(P[:, :2], poly) > 0.35 * P[:, 2])]
    keep = []
    for x, y, sp in P:   # 층 경계에서 너무 가까운 점 빼기
        if all((x - q[0]) ** 2 + (y - q[1]) ** 2 >= (0.6 * min(sp, q[2])) ** 2 for q in keep[-400:]):
            keep.append((x, y, sp))
    return np.array([(x, y) for x, y, _ in keep]).reshape(-1, 2)


def _poly_cover(alpha, w, h):
    """알파(>8)를 한 픽셀도 안 잃고 감싸는 hull: 3px 부풀린 윤곽을 잃는 픽셀 0 인 가장 큰 eps 로 줄임 (쉬는 자세 그대로)."""
    a = (alpha > 8).astype(np.uint8)
    if not a.any():
        return None, 0.0
    m = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, _ = cv2.connectedComponents(m); r = 5
    while n > 2 and r < 60:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        n, _ = cv2.connectedComponents(m); r *= 2
    if n > 2:
        m = np.zeros_like(a); cv2.fillConvexPoly(m, cv2.convexHull(cv2.findNonZero(a)), 1)
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)
    poly = None
    for eps in (8.0, 6.0, 4.0, 3.0, 2.0, 1.0, 0.5):
        q = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(q) < 3:
            continue
        pm = np.zeros_like(a); cv2.fillPoly(pm, [np.round(q).astype(np.int32)], 1)
        if not (a & (1 - pm)).any():
            poly = q; break
    if poly is None:
        poly = c.reshape(-1, 2).astype(np.float64)
    cx, cy = poly.mean(0)
    d = poly - [cx, cy]; nrm = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    poly = poly + 0.5 + 0.5 * d / nrm
    poly[:, 0] = poly[:, 0].clip(0, w); poly[:, 1] = poly[:, 1].clip(0, h)
    if _area(poly) < 0:
        poly = poly[::-1]
    return poly, 0.0


def _poly_slim(alpha, w, h):
    """가벼운 hull: eps 를 키워 가며 점 ≤ SL_HULL 이고 잃은 알파(알파 가중) ≤ SL_LOST 인 첫 것. 윤곽은 eps 절반만큼 부풀려 잘 안 잃게."""
    a = (alpha > 8).astype(np.uint8)
    if not a.any():
        return None, 0.0
    tot = float(alpha[a > 0].astype(np.float64).sum())
    best = None   # (점 수, lost, poly)
    for eps in SL_EPS:
        r = max(3, int(math.ceil(0.5 * eps)) + 1)
        m = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        n, _ = cv2.connectedComponents(m); rr = 5
        while n > 2 and rr < 60:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1)))
            n, _ = cv2.connectedComponents(m); rr *= 2
        if n > 2:
            m = np.zeros_like(a); cv2.fillConvexPoly(m, cv2.convexHull(cv2.findNonZero(a)), 1)
            m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        q = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
        if len(q) < 3:
            continue
        pm = np.zeros_like(a); cv2.fillPoly(pm, [np.round(q).astype(np.int32)], 1)
        lost = float(alpha[(a > 0) & (pm == 0)].astype(np.float64).sum()) / max(1.0, tot)
        if lost > SL_LOST:
            if best is not None:
                break
            continue
        best = (len(q), lost, q)
        if len(q) <= SL_HULL:
            break
    if best is None:
        return _poly_cover(alpha, w, h)
    _, lost, poly = best
    cx, cy = poly.mean(0)
    d = poly - [cx, cy]; nrm = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    poly = poly + 0.5 + 0.5 * d / nrm
    poly[:, 0] = poly[:, 0].clip(0, w); poly[:, 1] = poly[:, 1].clip(0, h)
    if _area(poly) < 0:
        poly = poly[::-1]
    return poly, lost


def _prune(Wt, own):
    """Wt: (B, ...) 뼈별 몫(합 1). 정점당 뼈 ≤ SL_WMAX·SL_WMIN 아래 버림 — 문턱 t=max(WMIN, (WMAX+1)번째 몫)을 모두에서 빼고 다시 나눔
    (자리 따라 이어져 이음선이 안 튐). own: 제 뼈 번호(몫이 다 0 이면 제 뼈 1)."""
    B = Wt.shape[0]
    t = np.full(Wt.shape[1:], SL_WMIN, Wt.dtype)
    if B > SL_WMAX:
        t = np.maximum(t, -np.partition(-Wt, SL_WMAX, axis=0)[SL_WMAX])
    Wp = np.maximum(0, Wt - t)
    s = Wp.sum(0)
    z = s <= 1e-9
    Wp[:, z] = 0; Wp[own, z] = 1; s[z] = 1
    return Wp / s


def _combine(lamv, Kn, names, bone_of, bones, own):
    """weights_stretch 와 같은 식 + _prune. lamv (...), Kn {파츠: κ (...)} → (뼈 수, ...) 몫."""
    bi = {b: i for i, b in enumerate(bones)}
    K = np.zeros((len(bones),) + lamv.shape, np.float32)
    for n in names:
        k = np.where(Kn[n] > 0.003, Kn[n], 0)
        np.maximum(K[bi[bone_of[n]]], k, out=K[bi[bone_of[n]]])
    tot = K.sum(0)
    on = (lamv > 0.003) & (tot > 1e-6)
    Wt = np.where(on[None], lamv[None] * K / np.maximum(tot, 1e-6)[None], 0).astype(np.float32)
    Wt[own] += np.where(on, 1 - lamv, 1)
    return _prune(Wt, own)


def _bary_err(V, T, Wv, Wf, vis):
    """삼각형 직선 보간한 몫과 참 몫 차(뼈 합/2)를 보이는 픽셀마다. V (N,2) 칸 좌표, Wv (B,N), Wf (B,h,w)."""
    h, w = vis.shape
    idx = np.full((h, w), -1, np.int32)
    Ai = np.zeros((len(T), 3, 3))
    for k, t in enumerate(T):
        q = V[t]
        cv2.fillConvexPoly(idx, np.round(q * 16 - 8).astype(np.int32), int(k), lineType=cv2.LINE_8, shift=4)
        M3 = np.vstack([q.T, np.ones(3)])
        try:
            Ai[k] = np.linalg.inv(M3)
        except np.linalg.LinAlgError:
            pass
    ys, xs = np.nonzero(vis & (idx >= 0))
    err = np.zeros((h, w), np.float32)
    if not len(ys):
        return err
    k = idx[ys, xs]
    X = np.stack([xs + 0.5, ys + 0.5, np.ones(len(xs))], 1)
    L = np.einsum("nij,nj->ni", Ai[k], X)          # 무게중심 좌표
    Wi = np.einsum("ni,bni->bn", L, Wv[:, T[k]])   # 보간 몫
    err[ys, xs] = 0.5 * np.abs(Wi - Wf[:, ys, xs]).sum(0)
    return err


def _refine(poly, a, x0, y0, P, names, bone_of, KAP, lam):
    """가중치 마당을 hull 만으로 시작해, 직선 보간 몫이 참 몫과 SL_TOL 넘게 다른 보이는 픽셀에 점을 더함(hull 가까우면 hull 변 위에),
    그런 픽셀이 보이는 넓이의 SL_FRAC 아래면 끝. 한 뼈로만 움직이는 곳은 오차 0 이라 점이 안 생김. 돌려주기 hull, inner, 삼각형."""
    h, w = a.shape
    Hc, Wc = lam.shape
    vis = a > 8
    pad = lambda M_: np.pad(M_, ((max(0, -y0), max(0, y0 + h - Hc)), (max(0, -x0), max(0, x0 + w - Wc))), mode="edge")
    ya, yb, xa, xb = max(0, y0), min(Hc, y0 + h), max(0, x0), min(Wc, x0 + w)
    if yb <= ya or xb <= xa:
        return _triangulate(poly, np.zeros((0, 2)))
    crop = lambda M_: pad(M_[ya:yb, xa:xb])
    near = [n for n in names if n == P or KAP[n][ya:yb, xa:xb].max() > 0.003]
    bones = sorted({bone_of[n] for n in near})
    own = bones.index(bone_of[P])
    Kc = {n: crop(KAP[n]) for n in near}
    Wf = _combine(crop(lam), Kc, near, bone_of, bones, own)
    if float(np.abs(Wf - Wf[:, vis].mean(1)[:, None, None])[:, vis].max() if vis.any() else 0) < SL_TOL:
        return _triangulate(poly, np.zeros((0, 2)))      # 마당이 거의 한 가지 → hull 만
    poly = [tuple(p) for p in poly]
    inner = []
    vw = lambda V: _combine(_samp(lam, V[:, 0] + x0, V[:, 1] + y0), {n: _samp(KAP[n], V[:, 0] + x0, V[:, 1] + y0) for n in near},
                            near, bone_of, bones, own)
    for _ in range(60):
        H, I, T = _triangulate(np.array(poly), np.array(inner).reshape(-1, 2))
        V = np.concatenate([H, I.reshape(-1, 2)], 0)
        poly = [tuple(p) for p in H]
        if len(V) >= SL_VMAX:
            break
        err = _bary_err(V, T, vw(V), Wf, vis)
        if float((err > SL_TOL).sum()) <= SL_FRAC * float(vis.sum()):
            break
        ys, xs = np.nonzero(err > SL_TOL)
        o = np.argsort(-err[ys, xs])
        pick = []
        for j in o[:4000]:
            q = np.array([xs[j] + 0.5, ys[j] + 0.5])
            if np.min(np.hypot(*(V - q).T)) < SL_DMIN or any(np.hypot(*(q - r)) < 2.5 * SL_DMIN for r in pick):
                continue
            pick.append(q)
            if len(pick) >= SL_PICK:
                break
        if not pick:
            break
        Hn = np.array(poly)
        for q in pick:
            dseg = _seg_dist(q[None], Hn)[0]
            if dseg < SL_DHULL:   # hull 변 위에 (가장 가까운 변의 가장 가까운 점)
                b_ = np.roll(Hn, -1, axis=0); ab = b_ - Hn
                t_ = (((q - Hn) * ab).sum(1) / ((ab ** 2).sum(1) + 1e-9)).clip(0, 1)
                pr = Hn + t_[:, None] * ab
                i = int(np.argmin(np.hypot(*(pr - q).T)))
                if min(np.hypot(*(pr[i] - Hn[i])), np.hypot(*(pr[i] - b_[i]))) < SL_DMIN:
                    continue
                poly.insert(i + 1, tuple(pr[i])); Hn = np.array(poly)
            else:
                inner.append(tuple(q))
    return _triangulate(np.array(poly), np.array(inner).reshape(-1, 2))


def field_base(run):
    """{part: (layout entry, alpha)} of the original parts kept by seam_fill (seam_base/), only for parts whose current image is
    exactly what seam_fill wrote from that base (out_md5.json). Off with SPINE_MESH_FIELD_BASE=0."""
    run = Path(run)
    base = run / "seam_base"
    if os.environ.get("SPINE_MESH_FIELD_BASE", "1") in ("0", "false", "off") or not (base / "out_md5.json").exists():
        return {}
    try:
        md = json.loads((base / "out_md5.json").read_text(encoding="utf-8"))
        lay = {m["name"]: m for m in json.loads((base / "layout.json").read_text(encoding="utf-8"))}
        xywh = json.loads((base / "parts_xywh.json").read_text(encoding="utf-8")) if (base / "parts_xywh.json").exists() else {}
    except Exception:
        return {}
    out = {}
    for n, m in lay.items():
        cur, b = run / "parts" / f"{n}.png", base / "parts" / f"{n}.png"
        if not (cur.exists() and b.exists()) or hashlib.md5(cur.read_bytes()).hexdigest() != md.get(f"{n}.png"):
            continue
        m = dict(m)
        if n in xywh:
            m["x"], m["y"], m["w"], m["h"] = xywh[n]
        im = Image.open(b).convert("RGBA")
        if im.size != (m["w"], m["h"]):
            im = im.resize((m["w"], m["h"]), Image.LANCZOS)
        out[n] = (m, np.array(im)[..., 3])
    return out


def build_stretch(run, force=False, log=print):
    run = Path(run)
    lay = [m for m in json.loads((run / "layout.json").read_text(encoding="utf-8"))
           if m.get("kind") != "shadow" and (run / "parts" / f"{m['name']}.png").exists()]
    names = [m["name"] for m in lay]
    sig = _md5s(run, set(names)) + ST_VER + ("fb" if os.environ.get("SPINE_MESH_FIELD_BASE", "1") not in ("0", "false", "off") else "")
    bone_of = {n: n for n in names}   # 뼈를 모르면 파츠마다 다른 뼈로 (가장 촘촘)
    if SLIM:
        try:   # 띠 자리는 지금 뼈 배정으로 (뼈 배정이 바뀌면 sig 가 바뀌어 다시 만듦)
            Sx = json.loads((run / "rig_project.json").read_text(encoding="utf-8"))
            bone_of.update({q["name"]: q["bone"] for q in Sx["parts"] if q.get("bone") and q["name"] in bone_of})
        except Exception:
            pass
        sig += hashlib.md5(json.dumps(sorted(bone_of.items())).encode()).hexdigest()[:8]
    out = run / "mesh.json"
    if out.exists() and not force:
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            if old.get("sig") == sig:
                return old
        except Exception:
            pass
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    Wc, Hc = plan.get("size") or Image.open(run / "source.png").size
    Wc, Hc = int(Wc), int(Hc)
    # 12-03: the joint field (lambda, kappa) comes from the ORIGINAL part masks (seam_base/, before seam_fill grew hidden areas).
    # Grown hidden pixels are only extra texture under front parts; when they also widened kappa, a grown cape pulled the body
    # with its swinging bone and grown pixels showed up as loose strips (a staff-carrying test character, 12-03). The hull still covers the grown image.
    fbase = field_base(run)
    al, sdf, msk, thick = {}, {}, {}, {}
    for m in lay:
        im = Image.open(run / "parts" / f"{m['name']}.png").convert("RGBA")
        if im.size != (m["w"], m["h"]):
            im = im.resize((m["w"], m["h"]), Image.LANCZOS)
        a = np.array(im)[..., 3]; al[m["name"]] = a
        fm, fa = (fbase.get(m["name"]) or (m, a))
        c = np.zeros((Hc, Wc), np.uint8)
        x0, y0 = fm["x"], fm["y"]
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(Wc, x0 + fm["w"]), min(Hc, y0 + fm["h"])
        if xb > xa and yb > ya:
            c[ya:yb, xa:xb] = fa[ya - y0:yb - y0, xa - x0:xb - x0] > 128
        msk[m["name"]] = c
        sdf[m["name"]] = (cv2.distanceTransform((1 - c).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(c, cv2.DIST_L2, 5)).astype(np.float32)
        thick[m["name"]] = float(cv2.distanceTransform(np.pad((fa > 8).astype(np.uint8), 1), cv2.DIST_L2, 5).max()) * 2
    Rp = {n: min(ST_RMAX, max(ST_RMIN, ST_K * thick[n])) for n in names}
    pairs = {}   # 맞닿은 쌍 (겹침 포함): 두 윤곽 2px 안 픽셀 10개 이상
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cm = (sdf[a] <= 2) & (sdf[b] <= 2) & ((np.abs(sdf[a]) <= 3) | (np.abs(sdf[b]) <= 3))
            n = int(cm.sum())
            if n >= 10:
                pairs[(a, b)] = min(Rp[a], Rp[b])
    lam = np.zeros((Hc, Wc), np.float32)
    for (a, b), R in pairs.items():
        np.maximum(lam, 1 - _ss((np.maximum(np.abs(sdf[a]), np.abs(sdf[b])) - R) / R), out=lam)
    lam = cv2.GaussianBlur(lam, (0, 0), ST_LBLUR)
    KAP = {n: cv2.GaussianBlur(msk[n].astype(np.float32), (0, 0), ST_KSIG * Rp[n]) for n in names}
    meshes, nv, nh = {}, [], []
    for m in lay:
        P = m["name"]; a = al[P]; h, w = a.shape; x0, y0 = m["x"], m["y"]
        poly, lost = _poly_slim(a, w, h) if SLIM else _poly_cover(a, w, h)
        if poly is None:
            continue
        if SLIM:   # 11-17 가벼운 메시: 보간 오차가 큰 곳에만 점
            H, I, T = _refine(poly, a, x0, y0, P, names, bone_of, KAP, lam)
            hb = "slim"
        else:
            ya, yb, xa, xb = max(0, y0), min(Hc, y0 + h), max(0, x0), min(Wc, x0 + w)
            act = np.zeros((h, w), bool)
            if yb > ya and xb > xa:
                ksum = sum(KAP[n][ya:yb, xa:xb] for n in names) + 1e-6
                fo = lam[ya:yb, xa:xb] * (1 - KAP[P][ya:yb, xa:xb] / ksum)   # 남의 뼈 몫 (마당이 바뀌는 곳만 촘촘히)
                act[ya - y0:yb - y0, xa - x0:xb - x0] = (fo > ST_FOLO) & (fo < 0.98)
            act &= a > 8
            Rl = [R for (A, B), R in pairs.items() if P in (A, B)]
            hb = max(ST_HB[0], min(ST_HB[1], ST_HB[2] * float(np.median(Rl)))) if (Rl and act.any()) else None
        if hb and hb != "slim":   # hull 변을 띠 근처에서 촘촘히
            k_ = int(2 * hb) | 1
            actd = cv2.dilate(act.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))) > 0
            newp, n = [], len(poly)
            for i in range(n):
                p0, p1 = poly[i], poly[(i + 1) % n]; newp.append(p0)
                k = int(float(np.linalg.norm(p1 - p0)) // hb)
                for j in range(1, k + 1):
                    q = p0 + (p1 - p0) * j / (k + 1)
                    if actd[min(h - 1, int(q[1])), min(w - 1, int(q[0]))]:
                        newp.append(q)
            poly = np.array(newp)
        if not SLIM and strandish(P, a):   # 11-22 가닥(머리·리본·소매·치마): 길이 따라 휘게 hull 변을 촘촘히 (사슬 뼈 관절마다 정점)
            step = float(min(26.0, max(10.0, 0.6 * thick[P])))
            newp, n = [], len(poly)
            for i in range(n):
                p0, p1 = poly[i], poly[(i + 1) % n]; newp.append(p0)
                k = int(float(np.linalg.norm(p1 - p0)) // step)
                for j in range(1, k + 1):
                    newp.append(p0 + (p1 - p0) * j / (k + 1))
            poly = np.array(newp)
        if not SLIM:
            s = max(14.0, max(w, h) / 4.5, min(w, h) / 2.5)
            if strandish(P, a):
                s = max(12.0, min(s, 0.9 * thick[P]))
            inner = _graded(a > 8, act, hb, s, poly)
            H, I, T = _triangulate(poly, inner)
        Vc = np.concatenate([H, I.reshape(-1, 2)], 0) + [x0, y0]
        lv = _samp(lam, Vc[:, 0], Vc[:, 1])
        kap = [dict() for _ in Vc]
        on = np.nonzero(lv > 0.003)[0]
        if len(on):
            for Q in names:
                kq = _samp(KAP[Q], Vc[on, 0], Vc[on, 1])
                for j, i in enumerate(on):
                    if kq[j] > 0.003:
                        kap[i][Q] = round(float(kq[j]), 4)
        meshes[P] = {"v": [[round(float(x), 2), round(float(y), 2)] for x, y in Vc], "t": T.ravel().tolist(), "hull": len(H),
                     "lam": [round(float(x), 4) if x > 0.003 else 0 for x in lv], "kap": kap,
                     "thick": round(thick[P], 1), "lost": round(lost, 5)}
        if SLIM:
            meshes[P]["wm"] = [SL_WMAX, SL_WMIN]   # 가중치 줄이기 (weights_stretch·rig_template meshW 가 읽음)
        nv.append(len(Vc)); nh.append(len(H))
    res = {"sig": sig, "mode": "stretch", "parts": meshes, "pairs": [[a, b, round(R, 1)] for (a, b), R in pairs.items()],
           "stats": {"parts": len(meshes), "verts_med": float(np.median(nv)) if nv else 0, "verts_max": int(max(nv or [0])),
                     "hull_med": float(np.median(nh)) if nh else 0, "verts_sum": int(sum(nv)),
                     "tris": int(sum(len(x["t"]) // 3 for x in meshes.values())), "pairs": len(pairs)}}
    out.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"늘어나는 메시: 파츠 {len(meshes)}개, 정점 중앙값 {res['stats']['verts_med']}·최대 {res['stats']['verts_max']}, 맞닿은 쌍 {len(pairs)}")
    return res


# 11-22 REPORT 1·2번: 얼굴 부품(눈·눈썹·입)은 얼굴 위에 떠 있는 조각 — 이음 마당에 섞으면 깜빡임(눈 크기 y)이 테두리에서 머리에 붙잡혀
# 반만 감긴다. 그래서 얼굴 부품은 제 뼈 1, 다른 파츠도 얼굴 부품 κ 는 안 받음. rig_template.html FACE_RE 와 같게.
FACE_RE = re.compile(r"(^|_)(eye|eyes|eyelash|lash|lashes|eyelid|brow|brows|eyebrow|mouth|lip|lips|pupil|iris)(_|$|\d)")
STRAND_NAME = re.compile(r"(hair|twintail|twin_tail|ponytail|braid|lock|strand|ribbon|tassel|sleeve|skirt|cape|cloak|scarf|mantle|tail|sash|"
                         r"streamer|feather|frill|leaf|leaves|vine|flag|tentacle)")


def is_face(name):
    return bool(FACE_RE.search(str(name).lower()))


def strandish(name, a):
    """메시를 길이 따라 촘촘히 할 파츠: 가닥 이름이거나 아주 길쭉함(최소 상자 가로세로 3배)."""
    if STRAND_NAME.search(str(name).lower()):
        return True
    m = (a > 8).astype(np.uint8)
    if m.sum() < 30:
        return False
    (_, _), (rw, rh), _ = cv2.minAreaRect(cv2.findNonZero(m))
    return max(rw, rh) >= 3.0 * max(1.0, min(rw, rh))


def chain_of(S, p):
    """파츠 p 의 사슬: [제 뼈, 사슬 뼈 1, 2 ...] (뼈에 "chain": 파츠 이름 이 달린 외줄 자손). 없으면 [제 뼈].
    11-30 anim2: 한 뼈에 파츠가 여럿(몸통 앞벽·뒷벽, 몸통·이끼)이면 사슬 뼈의 "chain_also": [파츠 이름...] 로 같은 사슬을 함께 씀
    (필드가 없으면 예전과 똑같음, rig_template chainOf 와 같음)."""
    B = S["bones"]
    out = [p["bone"]]
    while True:
        nxt = [n for n, b in B.items() if b.get("parent") == out[-1]
               and (b.get("chain") == p["name"] or p["name"] in (b.get("chain_also") or []))]
        if not nxt:
            return out
        out.append(nxt[0])


def chain_weights(S, M, p, ch):
    """정점마다 사슬 뼈 몫 {뼈: 몫} (합 1). 사슬 선(관절 J0..Jn + 끝 E)에 가장 가까운 구간 k, 구간 안 위치 u:
    관절에서 앞뒤 뼈 50:50, 구간 가운데에서 제 뼈 1 (smoothstep). 뿌리 앞(u<0)은 제 뼈."""
    B = S["bones"]
    J = np.array([[B[n]["px"], B[n]["py"]] for n in ch], float)
    V = np.array(M["v"], float)
    d = J[-1] - J[-2]
    dn = d / (np.linalg.norm(d) + 1e-9)
    ext = max(float(np.linalg.norm(d)), float(((V - J[-1]) @ dn).max()) if len(V) else 0.0)
    E = J[-1] + dn * ext
    P = np.vstack([J, E[None]])          # 구간 k = P[k]→P[k+1], k = 0..n (마지막은 끝 뼈)
    n = len(ch)
    best_d = np.full(len(V), 1e18); best_k = np.zeros(len(V), int); best_u = np.zeros(len(V))
    for k in range(n):
        a_, b_ = P[k], P[k + 1]; ab = b_ - a_
        u = ((V - a_) @ ab) / max(1e-9, ab @ ab)
        uc = u.clip(0, 1)
        dd = np.hypot(*(V - (a_ + uc[:, None] * ab)).T)
        sel = dd < best_d - 1e-9
        best_d[sel], best_k[sel], best_u[sel] = dd[sel], k, u[sel]
    fall = lambda x: np.where(x >= 1, 0.0, np.where(x <= 0, 1.0, 1 - x * x * (3 - 2 * x)))
    hw = 0.3 if any(B[c].get("limb") for c in ch[1:]) else 0.5   # 11-24 팔다리 사슬은 관절 둘레만 섞음 (rig_template chainW 와 같음)
    res = []
    for k, u in zip(best_k, best_u):
        u = float(min(1.0, max(0.0, u)))
        wp = 0.5 * float(fall(u / hw)) if k > 0 else 0.0
        wn = 0.5 * float(fall((1 - u) / hw)) if k < n - 1 else 0.0
        w = {ch[k]: 1 - wp - wn}
        if wp > 1e-4:
            w[ch[k - 1]] = wp
        if wn > 1e-4:
            w[ch[k + 1]] = wn
        res.append(w)
    return res


def weights_stretch(S, meshes, p):
    """자리마다 하나인 마당: λ·(뼈별 최대 κ 비율) + (1-λ)·제 뼈, 뼈 ≤ 4 (rig_template.html meshW 와 같음).
    11-22: 얼굴 부품은 제 뼈 1·남의 얼굴 κ 무시, 사슬 뼈가 있으면 제 뼈 몫을 사슬 따라 나눔."""
    M = meshes[p["name"]]
    if is_face(p["name"]):
        return [[(p["bone"], 1.0)] for _ in M["v"]]
    bone_of = {q["name"]: q["bone"] for q in S["parts"]}
    ch = chain_of(S, p)
    cw = chain_weights(S, M, p, ch) if len(ch) > 1 else None
    wm = M.get("wm")
    # 11-30 큐웬 리깅(S["limbNoPull"], rig_template meshW 와 같음): 팔다리가 아닌 파츠는 팔다리 파츠 뼈에 안 끌려감
    limb_p = {b["chain"] for b in S["bones"].values() if b.get("limb") and b.get("chain")} if S.get("limbNoPull") else set()
    no_pull = bool(limb_p) and p["name"] not in limb_p
    # 11-30 anim2 (표시 없으면 예전과 같음, rig_template meshW 와 같음): 소품 파츠는 딱딱하게·남을 안 끎, S["limbOwn"] 이면 팔다리는 조상 뼈 파츠에만
    if p.get("prop") or p.get("rigid"):   # "rigid" = part_mode rigid with QWEN_PART_MODE_MESH=1: own bone only, neighbours still follow it
        return [[(p["bone"], 1.0)] for _ in M["v"]]
    prop_n = {q["name"] for q in S["parts"] if q.get("prop") or q.get("extra")}   # 12-03: 추가 생성 파츠도 남을 안 끎
    own = bool(S.get("limbOwn")) and p["name"] in limb_p   # 팔다리는 흔들리는 부속(physics 뼈)·다른 팔다리에 안 붙음
    phys_b = {x["bone"] for x in (S.get("human") or {}).get("physics", [])}
    root_r, rx, ry = 0.0, 0.0, 0.0
    if own and len(ch) > 1:   # 팔다리 뿌리 관절 둘레만 몸에 붙음 (rig_template meshW 와 같음)
        rx, ry = S["bones"][ch[0]]["px"], S["bones"][ch[0]]["py"]
        root_r = 0.6 * math.hypot(S["bones"][ch[1]]["px"] - rx, S["bones"][ch[1]]["py"] - ry)
    res = []
    for vi, (lam, kap) in enumerate(zip(M["lam"], M["kap"])):
        ws = {}
        far = own and math.hypot(M["v"][vi][0] - rx, M["v"][vi][1] - ry) > root_r
        for qn, k in kap.items():
            if no_pull and qn in limb_p:
                continue
            if qn in prop_n or (own and qn != p["name"] and (far or bone_of.get(qn) in phys_b or qn in limb_p)):
                continue
            qb = bone_of.get(qn)
            if qb and qb in S["bones"] and k > ws.get(qb, 0) and not is_face(qn):
                ws[qb] = k
        tot = sum(ws.values())
        if lam <= 0 or tot <= 1e-6:
            if cw:
                top = sorted(cw[vi].items(), key=lambda kv: (-kv[1], kv[0]))[:4]
                mine = [x for x in top if x[0] == p["bone"]] or [(p["bone"], 0.0)]
                res.append(mine + [x for x in top if x[0] != p["bone"]]); continue
            res.append([(p["bone"], 1.0)]); continue
        ws = {b: lam * k / tot for b, k in ws.items()}
        ws[p["bone"]] = ws.get(p["bone"], 0) + (1 - lam)
        if cw:   # 제 뼈 몫을 사슬 따라
            wo = ws.pop(p["bone"])
            for b, f in cw[vi].items():
                ws[b] = ws.get(b, 0) + wo * f
        if wm:   # 11-17 가벼운 메시: 문턱 t=max(WMIN, (WMAX+1)번째 몫)을 빼고 다시 나눔 (_prune 과 같음)
            vs = sorted(ws.values(), reverse=True)
            t = max(wm[1], vs[wm[0]] if len(vs) > wm[0] else 0.0)
            ws = {b: w - t for b, w in ws.items() if w - t > 0}
            if not ws:
                res.append([(p["bone"], 1.0)]); continue
        top = sorted(ws.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        t = sum(w for _, w in top)
        top = [(b, w / t) for b, w in top]
        # 12-03: was named `own`, which overwrote the limbOwn flag above after the first vertex (Python differed from the page)
        mine = [x for x in top if x[0] == p["bone"]] or [(p["bone"], 0.0)]
        res.append(mine + [x for x in top if x[0] != p["bone"]])
    return res


# ───────────── 그리기 (평가용, seam_fill 의 PAD 캔버스) ─────────────
def deform(M, wts, W):
    out = []
    for (x, y), ws in zip(M["v"], wts):
        X = Y = 0.0
        for bn, w in ws:
            m = W[bn]
            X += w * (m[0] * x + m[2] * y + m[4]); Y += w * (m[1] * x + m[3] * y + m[5])
        out.append((X, Y))
    return np.array(out)


def warp_mesh(img, p, M, Vd, size, pad):
    """img: 파츠 그림(h,w[,c]) uint8, Vd: 바뀐 정점(캔버스 좌표). PAD 캔버스 크기 size=(W,H) 에 그린 결과."""
    Wc, Hc = size
    sh = (Hc, Wc) + img.shape[2:]
    out = np.zeros(sh, img.dtype)
    V0 = np.array(M["v"]) - [p["x"], p["y"]]
    sx, sy = img.shape[1] / p["w"], img.shape[0] / p["h"]
    V0 = V0 * [sx, sy]
    T = np.array(M["t"]).reshape(-1, 3)
    D = Vd + pad
    for t in T:
        s = V0[t].astype(np.float32); d = D[t].astype(np.float32)
        x0, y0 = np.floor(d.min(0)).astype(int) - 1; x1, y1 = np.ceil(d.max(0)).astype(int) + 2
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(Wc, x1), min(Hc, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        A = cv2.getAffineTransform(s, (d - [x0, y0]).astype(np.float32))
        wp = cv2.warpAffine(img, A, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderValue=0)
        c = d.mean(0); dn = d - c; dn = d + 0.6 * dn / (np.linalg.norm(dn, axis=1, keepdims=True) + 1e-6)
        mk = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillConvexPoly(mk, np.round((dn - [x0, y0]) * 16).astype(np.int32), 1, lineType=cv2.LINE_8, shift=4)
        sl = out[y0:y1, x0:x1]
        sel = mk > 0
        sl[sel] = wp[sel]
    return out


class MeshPose:
    """Per-pixel mesh warp in Python, the same deformation the rig page draws (weights_stretch + linear blend skinning).

    For each part: the page mesh (rest vertices, triangles) plus an outer ring MARGIN px outside the hull (ring vertices copy the
    weights of their hull vertex), so pixels just outside the drawing (seam gaps, grown hidden areas) also map back to the rest pose.
    pose(name, W, size, pad) -> (x0, y0, qx, qy): for the posed bounding box on the PAD canvas, the rest-pose canvas position of every
    pixel (NaN where the mesh does not reach). seam_fill measures gaps with this instead of moving each part rigidly with its bone."""

    MARGIN = 20.0

    def __init__(self, S, meshes, names):
        self.S = S
        self.P = {}
        for n in names:
            M = meshes.get(n)
            p = next((q for q in S["parts"] if q["name"] == n), None)
            if not M or p is None:
                continue
            wts = weights_stretch(S, meshes, p) if M.get("lam") is not None else [[(p["bone"], 1.0)] for _ in M["v"]]
            V = np.asarray(M["v"], float)
            T = np.asarray(M["t"], int).reshape(-1, 3)
            nmesh = len(T)
            h = int(M.get("hull") or 0)
            if h >= 3:   # ring outside the hull (miter offset along the outward normal)
                Hh = V[:h]
                area = 0.5 * float(np.sum(Hh[:, 0] * np.roll(Hh[:, 1], -1) - np.roll(Hh[:, 0], -1) * Hh[:, 1]))
                sgn = 1.0 if area > 0 else -1.0
                e1 = Hh - np.roll(Hh, 1, 0); e2 = np.roll(Hh, -1, 0) - Hh
                def nrm(e):
                    L = np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
                    return sgn * np.c_[e[:, 1], -e[:, 0]] / L
                nv = nrm(e1) + nrm(e2)
                nv /= (np.linalg.norm(nv, axis=1, keepdims=True) + 1e-9)
                R = Hh + nv * self.MARGIN
                base = len(V)
                V = np.vstack([V, R])
                wts = list(wts) + [wts[i] for i in range(h)]
                band = []
                for i in range(h):
                    j = (i + 1) % h
                    band += [[i, j, base + i], [j, base + j, base + i]]
                T = np.vstack([T, np.asarray(band, int)])
            bones = sorted({b for ws in wts for b, _ in ws if b in S["bones"]})
            bi = {b: k for k, b in enumerate(bones)}
            Wm = np.zeros((len(V), len(bones)))
            for i, ws in enumerate(wts):
                for b, w in ws:
                    if b in bi:
                        Wm[i, bi[b]] += w
            self.P[n] = {"V": V, "T": T, "Wm": Wm, "bones": bones, "nmesh": nmesh}

    def has(self, n):
        return n in self.P

    def posed(self, n, W):
        d = self.P[n]
        V = d["V"]
        X = np.zeros(len(V)); Y = np.zeros(len(V))
        for k, b in enumerate(d["bones"]):
            m = W[b]
            w = d["Wm"][:, k]
            X += w * (m[0] * V[:, 0] + m[2] * V[:, 1] + m[4]); Y += w * (m[1] * V[:, 0] + m[3] * V[:, 1] + m[5])
        return np.c_[X, Y]

    def pose(self, n, W, size, pad):
        """(x0, y0, qx, qy) on the PAD canvas of size (Wc, Hc); qx/qy = rest canvas coords (NaN outside the mesh + ring)."""
        d = self.P[n]
        P = self.posed(n, W) + pad
        Wc, Hc = size
        x0 = int(max(0, np.floor(P[:, 0].min()) - 1)); y0 = int(max(0, np.floor(P[:, 1].min()) - 1))
        x1 = int(min(Wc, np.ceil(P[:, 0].max()) + 2)); y1 = int(min(Hc, np.ceil(P[:, 1].max()) + 2))
        if x1 <= x0 or y1 <= y0:
            return x0, y0, None, None
        T = d["T"]; V = d["V"]
        p0, p1, p2 = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
        ok = np.abs(det) > 1e-6
        lab = np.full((y1 - y0, x1 - x0), -1, np.int32)
        Q = np.round((P - [x0, y0]) * 16).astype(np.int32)
        order = np.nonzero(ok)[0]
        order = np.r_[order[order >= d["nmesh"]], order[order < d["nmesh"]]]   # ring band first, the real mesh drawn over it
        for k in order:
            cv2.fillConvexPoly(lab, Q[T[k]], int(k), lineType=cv2.LINE_8, shift=4)
        ys, xs = np.nonzero(lab >= 0)
        qx = np.full(lab.shape, np.nan, np.float32); qy = np.full(lab.shape, np.nan, np.float32)
        if len(xs):
            k = lab[ys, xs]
            # barycentric in the posed triangle -> the same weights on the rest triangle
            a, b_, c = P[T[k, 0]], P[T[k, 1]], P[T[k, 2]]
            X = xs + x0 + 0.0; Y = ys + y0 + 0.0
            dd = det[k]
            l1 = ((X - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (Y - a[:, 1])) / dd
            l2 = ((b_[:, 0] - a[:, 0]) * (Y - a[:, 1]) - (X - a[:, 0]) * (b_[:, 1] - a[:, 1])) / dd
            l0 = 1 - l1 - l2
            va, vb, vc = V[T[k, 0]], V[T[k, 1]], V[T[k, 2]]
            qx[ys, xs] = l0 * va[:, 0] + l1 * vb[:, 0] + l2 * vc[:, 0]
            qy[ys, xs] = l0 * va[:, 1] + l1 * vb[:, 1] + l2 * vc[:, 1]
        return x0, y0, qx, qy


def rigid_only(wts, bone):
    return all(len(ws) == 1 or all(w < 1e-6 for b, w in ws[1:]) for ws in wts)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = build(sys.argv[1], force="--force" in sys.argv)
    print(json.dumps(r["stats"], ensure_ascii=False))
