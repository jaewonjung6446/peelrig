"""선 본 (11-18 팀 아티스트 피드백): 자동 리깅이 만든 스파인 JSON 은 모든 뼈가 '점'(길이 0·회전 0)이다.
스파인 아티스트는 점 뼈는 몸 중심(root·골반) 1~2개만 쓰고 나머지는 길이·회전이 있는 '선 뼈'를 쓴다.
→ 내보낸 skeleton.json·skeleton_anim.json 을 선 뼈로 바꾸는 후처리. 화면 결과(모든 첨부·정점의 world 위치)는 그대로.

방향: 주 자식 뼈(자손 많은 쪽, 같으면 먼 쪽) pivot 쪽. 자식이 없으면 붙은 파츠(알파 픽셀)의 긴 축(파츠 무게중심 쪽),
파츠도 없으면 부모 방향 연장선. root 와 몸 중심 뼈 하나(hip·pelvis 등, 없으면 root 자식 중 자손이 가장 많은 뼈)는 점으로 둔다.
비균일 크기 키(sx≠sy)가 있는 뼈는 회전이 크기 축을 바꾸지 않게 방향을 90도 배수로 맞추고 90·270도면 sx·sy 를 맞바꾼다(정확).

바꾸는 것: 자식 뼈 x,y(부모 world 회전만큼 반대로), 영역 첨부 x,y·rotation, 메시 정점(가중치면 뼈별, 아니면 슬롯 뼈),
클리핑·바운딩 박스·점 첨부, 애니 translate 키(부모 world 회전만큼 반대로, 베지어 조절값도 — 두 채널 시간 조절점이 같으면 정확,
다르면 30fps 로 구움), scale 키(90·270도면 맞바꿈). rotate 키는 2D 회전이 교환돼 그대로.
못 다루는 것(deform·IK·transform·path·physics·shear 키·inherit 바꾼 뼈 등)이 있으면 바꾸지 않고 그대로 둔다(로그).
끄기 SPINE_LINE_BONES=0.
"""
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

CENTER_RE = re.compile(r"^(hip|hips|pelvis|cog|center|centre|body_root|waist|root_body)$")
SPINE_RE = re.compile(r"(neck|head|chest|spine|torso|upper_body|waist)")   # 몸통 사슬 이름 (주 자식 고를 때 우대)
MIN_CHILD = 3.0     # 자식 pivot 이 이보다 가까우면 방향 기준으로 안 씀(px)
MIN_LEN = 6.0


def enabled():
    return os.environ.get("SPINE_LINE_BONES", "1").strip().lower() not in ("0", "false", "no", "off")


def _rot(x, y, deg):
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return x * c - y * s, x * s + y * c


def _norm(a):
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if abs(a + 180.0) < 1e-9 else a


def _skins(J):
    sk = J.get("skins") or []
    if isinstance(sk, dict):   # 3.x 형식
        return [{"name": k, "attachments": v} for k, v in sk.items()]
    return sk


def is_point_form(J):
    for b in J.get("bones", []):
        if abs(b.get("rotation", 0)) > 1e-9 or b.get("length", 0) or abs(b.get("scaleX", 1) - 1) > 1e-9 or abs(b.get("scaleY", 1) - 1) > 1e-9 \
                or b.get("shearX", 0) or b.get("shearY", 0) or b.get("inherit", "normal") != "normal" or b.get("transform", "normal") != "normal":
            return False
    return True


def is_line(J):
    return any(abs(b.get("rotation", 0)) > 1e-9 or b.get("length", 0) for b in J.get("bones", []))


def _unsupported(J):
    why = []
    for k in ("ik", "transform", "path", "physics"):
        if J.get(k):
            why.append(f"제약 {k}")
    for an, A in (J.get("animations") or {}).items():
        for k in A:
            if k not in ("bones", "slots", "events", "drawOrder", "draworder"):
                why.append(f"{an}: {k} 타임라인")
        for bn, T in (A.get("bones") or {}).items():
            for tl in T:
                if tl not in ("rotate", "translate", "scale"):
                    why.append(f"{an}/{bn}: {tl}")
    for sk in _skins(J):
        for slot, atts in (sk.get("attachments") or {}).items():
            for an, A in atts.items():
                if A.get("type", "region") not in ("region", "mesh", "clipping", "boundingbox", "point", "linkedmesh"):
                    why.append(f"첨부 {an} {A.get('type')}")
    return why


def _world_point(J):
    W = {}
    for b in J["bones"]:
        p = b.get("parent")
        px, py = W[p] if p else (0.0, 0.0)
        W[b["name"]] = (px + float(b.get("x", 0)), py + float(b.get("y", 0)))
    return W


def _alpha(path):
    try:
        from PIL import Image
        im = Image.open(path)
        a = np.asarray(im.convert("RGBA"))[..., 3]
        return a
    except Exception:
        return None


def _part_points(J, base, W):
    """뼈마다 붙은 파츠 픽셀의 world 좌표(스파인 y 위) — 잎 뼈 방향용."""
    slot = {s["name"]: s for s in J.get("slots", [])}
    bones = [b["name"] for b in J["bones"]]
    img_dir = None
    if base is not None:
        img_dir = Path(base) / ((J.get("skeleton") or {}).get("images") or "./")
    pts = defaultdict(list)
    for sk in _skins(J):
        for sn, atts in (sk.get("attachments") or {}).items():
            s = slot.get(sn)
            if not s or s.get("blend", "normal") != "normal":
                continue
            b = s["bone"]
            for an, A in atts.items():
                t = A.get("type", "region")
                if t not in ("region", "mesh"):
                    continue
                al = _alpha(img_dir / ((A.get("path") or an) + ".png")) if img_dir is not None else None
                w, h = float(A.get("width", 0) or 0), float(A.get("height", 0) or 0)
                if al is not None and (al > 127).sum() >= 20:
                    ys, xs = np.nonzero(al > 127)
                    step = max(1, int(len(xs) // 4000))
                    xs, ys = xs[::step], ys[::step]
                    u = (xs + 0.5) / al.shape[1]
                    v = (ys + 0.5) / al.shape[0]
                else:
                    g = np.linspace(0.05, 0.95, 12)
                    u, v = [q.ravel() for q in np.meshgrid(g, g)]
                if t == "region":
                    lx = (u - 0.5) * w * A.get("scaleX", 1)
                    ly = (0.5 - v) * h * A.get("scaleY", 1)
                    r = math.radians(A.get("rotation", 0))
                    wx = W[b][0] + A.get("x", 0) + lx * math.cos(r) - ly * math.sin(r)
                    wy = W[b][1] + A.get("y", 0) + lx * math.sin(r) + ly * math.cos(r)
                else:
                    uv = np.asarray(A["uvs"], float).reshape(-1, 2)
                    n = len(uv)
                    vs = A["vertices"]
                    if len(vs) == 2 * n:
                        wv = np.asarray(vs, float).reshape(-1, 2) + np.asarray(W[b])
                    else:
                        wv, i = [], 0
                        for _ in range(n):
                            k = int(vs[i]); i += 1
                            x = y = 0.0
                            for _ in range(k):
                                bi, vx, vy, ww = int(vs[i]), vs[i + 1], vs[i + 2], vs[i + 3]; i += 4
                                bw = W[bones[bi]]
                                x += (bw[0] + vx) * ww; y += (bw[1] + vy) * ww
                            wv.append((x, y))
                        wv = np.asarray(wv, float)
                    A1 = np.c_[uv, np.ones(n)]
                    M, *_ = np.linalg.lstsq(A1, wv, rcond=None)
                    q = np.c_[u, v, np.ones(len(u))] @ M
                    wx, wy = q[:, 0], q[:, 1]
                pts[b].append(np.c_[wx, wy])
    return {b: np.concatenate(v) for b, v in pts.items()}


def _nonuniform_scale(J):
    out = set()
    for A in (J.get("animations") or {}).values():
        for bn, T in (A.get("bones") or {}).items():
            for k in T.get("scale") or []:
                if abs(k.get("x", 1) - k.get("y", 1)) > 1e-7:
                    out.add(bn)
                    break
                c = k.get("curve")
                if isinstance(c, list) and len(c) == 8 and (abs(c[1] - c[5]) > 1e-7 or abs(c[3] - c[7]) > 1e-7 or abs(c[0] - c[4]) > 1e-7 or abs(c[2] - c[6]) > 1e-7):
                    out.add(bn)
                    break
    return out


def _mixed_translate_parents(J):
    """이동 키의 x·y 채널 시간 조절점이 다른 뼈의 부모 — 이 부모가 90도 배수가 아니면 키를 한 베지어로 못 옮김."""
    par = {b["name"]: b.get("parent") for b in J.get("bones", [])}
    out = set()
    for A in (J.get("animations") or {}).values():
        for bn, T in (A.get("bones") or {}).items():
            for k in T.get("translate") or []:
                c = k.get("curve")
                if isinstance(c, list) and (len(c) != 8 or abs(c[0] - c[4]) > 1e-6 or abs(c[2] - c[6]) > 1e-6):
                    if par.get(bn):
                        out.add(par[bn])
                    break
    return out


def plan(J, base=None, keep=None):
    """뼈마다 (world 각도 도, 길이, 까닭). 점 뼈 JSON 기준."""
    W = _world_point(J)
    par = {b["name"]: b.get("parent") for b in J["bones"]}
    kids = defaultdict(list)
    for n, p in par.items():
        if p:
            kids[p].append(n)
    sub = {}

    def size(n):
        if n not in sub:
            sub[n] = 1 + sum(size(c) for c in kids[n])
        return sub[n]
    for n in par:
        size(n)
    roots = [n for n, p in par.items() if not p]
    if keep is None:
        keep = set(roots)
        rk = [c for r in roots for c in kids[r]]
        named = [c for c in rk if CENTER_RE.match(c.lower())]
        if named:
            keep.add(max(named, key=lambda c: sub[c]))
        elif rk:
            c = max(rk, key=lambda c: sub[c])
            if sub[c] >= 3:
                keep.add(c)
    nu = _nonuniform_scale(J)
    mixp = _mixed_translate_parents(J)
    pref = J.get("_prefer_child") or {}   # 11-24 사람 리그: IK 위·아래 뼈는 다음 관절 쪽으로 (human_rig.prefer_child)
    pts = None
    res = {}
    for b in J["bones"]:   # 부모 먼저
        n = b["name"]
        if n in keep:
            res[n] = (0.0, 0.0, "점(중심)")
            continue
        x0, y0 = W[n]
        ks = [c for c in kids[n] if math.hypot(W[c][0] - x0, W[c][1] - y0) > MIN_CHILD]
        d, why, L, P = None, "", 0.0, None
        if ks:
            pv = np.array([x0 - W[par[n]][0], y0 - W[par[n]][1]]) if par[n] else np.zeros(2)
            pl = float(np.hypot(*pv))

            def score(c):   # 사슬을 잇는 쪽(부모→이 뼈 방향과 나란한 자식)·몸통 이름·자손 수
                v = np.array([W[c][0] - x0, W[c][1] - y0]); vl = float(np.hypot(*v))
                al = float(v @ pv) / (vl * pl) if pl > MIN_CHILD else 0.0
                return al + (1.0 if SPINE_RE.search(c.lower()) else 0.0) + 0.15 * math.log(sub[c]) + 1e-4 * vl
            m = pref[n] if pref.get(n) in ks else max(ks, key=score)
            d = np.array([W[m][0] - x0, W[m][1] - y0])
            why = f"자식 {m}"
            T = d
        else:
            if pts is None:
                pts = _part_points(J, base, W)
            P = pts.get(n)
            if P is not None and len(P) >= 20:
                rel = P - np.array([x0, y0])
                cen = rel.mean(0)
                cov = np.cov(rel.T)
                ev, evec = np.linalg.eigh(cov)
                ax = evec[:, 1]
                elong = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
                cn = float(np.hypot(*cen))
                if elong >= 1.4 or cn < 0.15 * math.sqrt(max(ev[1], 1e-9)):
                    ref = cen if cn > 1e-6 else _pdir(n, par, res)
                    d = ax if float(ax @ ref) >= 0 else -ax
                    why = f"파츠 긴 축({elong:.1f}배)"
                else:
                    d = cen / cn
                    why = "파츠 무게중심 쪽"
                T = None
            else:
                pd = _pdir(n, par, res)
                p = par[n]
                v = np.array([x0 - W[p][0], y0 - W[p][1]]) if p else np.zeros(2)
                d = v if np.hypot(*v) > MIN_CHILD else pd
                why = "부모 방향 연장"
                T = None
        th = math.degrees(math.atan2(d[1], d[0]))
        if n in nu or n in mixp:   # 비균일 크기 키 / 자식 이동 키 채널 시간이 다름: 90도 배수로 (그래야 정확)
            th2 = round(th / 90.0) * 90.0
            why += f", {'비균일 크기 키' if n in nu else '자식 이동 키 채널이 따로'}라 {th:.0f}→{th2:.0f}도"
            th = th2
        u = np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        if ks:
            L = float(T @ u)
        elif P is not None and len(P) >= 20:
            L = float(np.percentile((P - np.array([x0, y0])) @ u, 95))
        else:
            p = par[n]
            L = 0.5 * res[p][1] if p and res.get(p, (0, 0))[1] > 0 else 20.0
        res[n] = (_norm(th), round(max(L, MIN_LEN), 2), why)
    return res


def _pdir(n, par, res):
    p = par.get(n)
    while p:
        th, L, _ = res.get(p, (0.0, 0.0, ""))
        if L > 0:
            return np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
        p = par.get(p)
    return np.array([0.0, 1.0])   # 위쪽


# ───────── 키 변환 ─────────
def _bez(t, t1, v1, cx1, cy1, cx2, cy2, t2, v2):
    """시간 t 에서 3차 베지어 값 (스파인 키 사이)."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        s = (lo + hi) / 2
        x = (1 - s) ** 3 * t1 + 3 * (1 - s) ** 2 * s * cx1 + 3 * (1 - s) * s * s * cx2 + s ** 3 * t2
        if x < t:
            lo = s
        else:
            hi = s
    s = (lo + hi) / 2
    return (1 - s) ** 3 * v1 + 3 * (1 - s) ** 2 * s * cy1 + 3 * (1 - s) * s * s * cy2 + s ** 3 * v2


def _sample2(keys, t, chans=("x", "y"), dflt=0.0):
    ks = keys
    if t <= ks[0].get("time", 0):
        return [ks[0].get(c, dflt) for c in chans]
    for i in range(len(ks) - 1):
        a, b = ks[i], ks[i + 1]
        ta, tb = a.get("time", 0), b.get("time", 0)
        if ta <= t < tb:
            c = a.get("curve")
            va = [a.get(q, dflt) for q in chans]
            vb = [b.get(q, dflt) for q in chans]
            if c == "stepped":
                return va
            if isinstance(c, list):
                return [_bez(t, ta, va[j], c[4 * j], c[4 * j + 1], c[4 * j + 2], c[4 * j + 3], tb, vb[j]) for j in range(len(chans))]
            f = (t - ta) / (tb - ta) if tb > ta else 0
            return [va[j] + (vb[j] - va[j]) * f for j in range(len(chans))]
    return [ks[-1].get(c, dflt) for c in chans]


def _rot_translate(keys, deg, fps=120):
    if abs(_norm(deg)) < 1e-9 or not keys:
        return keys, False
    same = True
    for k in keys:
        c = k.get("curve")
        if isinstance(c, list) and (len(c) != 8 or abs(c[0] - c[4]) > 1e-6 or abs(c[2] - c[6]) > 1e-6):
            same = False
    q = _norm(deg) / 90.0
    if not same and abs(q - round(q)) < 1e-5:   # 90도 배수: 채널을 맞바꾸고 부호만 → 정확
        m = {0: ((0, 1), (1, 1)), 1: ((1, -1), (0, 1)), 2: ((0, -1), (1, -1)), -1: ((1, 1), (0, -1)), -2: ((0, -1), (1, -1))}[int(round(q))]
        ch = ("x", "y")
        out = []
        for k in keys:
            nk = dict(k)
            for j, (src, sg) in enumerate(m):
                nk[ch[j]] = round(sg * k.get(ch[src], 0), 4)
            c = k.get("curve")
            if isinstance(c, list):
                nc = []
                for j, (src, sg) in enumerate(m):
                    t1, v1, t2, v2 = c[4 * src:4 * src + 4]
                    nc += [t1, round(sg * v1, 4), t2, round(sg * v2, 4)]
                nk["curve"] = nc
            out.append(nk)
        return out, False
    if not same:   # 두 채널 시간 조절점이 달라 섞으면 한 베지어로 못 씀 → 구움 (부모를 90도 배수로 맞춰서 보통은 안 옴)
        t0, t1 = keys[0].get("time", 0), keys[-1].get("time", 0)
        ts = sorted(set([round(t0 + i / fps, 4) for i in range(int(round((t1 - t0) * fps)) + 1)] + [k.get("time", 0) for k in keys]))
        out = []
        for t in ts:
            x, y = _sample2(keys, t)
            nx, ny = _rot(x, y, deg)
            out.append({"time": t, "x": round(nx, 4), "y": round(ny, 4)})
        return out, True
    out = []
    for k in keys:
        nk = dict(k)
        nx, ny = _rot(k.get("x", 0), k.get("y", 0), deg)
        nk["x"], nk["y"] = round(nx, 4), round(ny, 4)
        c = k.get("curve")
        if isinstance(c, list):
            a1, b1 = _rot(c[1], c[5], deg)
            a2, b2 = _rot(c[3], c[7], deg)
            nk["curve"] = [c[0], round(a1, 4), c[2], round(a2, 4), c[4], round(b1, 4), c[6], round(b2, 4)]
        out.append(nk)
    return out, False


def _swap_scale(keys):
    out = []
    for k in keys:
        nk = dict(k)
        nk["x"], nk["y"] = k.get("y", 1), k.get("x", 1)
        c = k.get("curve")
        if isinstance(c, list) and len(c) == 8:
            nk["curve"] = c[4:] + c[:4]
        out.append(nk)
    return out


def _is90(deg):
    return abs(abs(_norm(deg)) - 90.0) < 1e-3


def _map_atts(J, theta, sign=-1):
    """첨부를 뼈 회전만큼 돌림 (sign -1 = 점→선, +1 = 선→점)."""
    slot = {s["name"]: s["bone"] for s in J.get("slots", [])}
    names = [b["name"] for b in J["bones"]]
    for sk in _skins(J):
        for sn, atts in (sk.get("attachments") or {}).items():
            tb = theta[slot[sn]] * sign
            for an, A in atts.items():
                t = A.get("type", "region")
                if t in ("region", "point"):
                    x, y = _rot(A.get("x", 0), A.get("y", 0), tb)
                    A["x"], A["y"] = round(x, 3), round(y, 3)
                    r = _norm(A.get("rotation", 0) + tb)
                    if abs(r) > 1e-7:
                        A["rotation"] = round(r, 6)
                    else:
                        A.pop("rotation", None)
                elif t in ("mesh", "clipping", "boundingbox"):
                    vs = A.get("vertices") or []
                    n = len(A["uvs"]) // 2 if t == "mesh" else int(A.get("vertexCount", len(vs) // 2))
                    if len(vs) == 2 * n:
                        nv = []
                        for i in range(n):
                            x, y = _rot(vs[2 * i], vs[2 * i + 1], tb)
                            nv += [round(x, 3), round(y, 3)]
                    else:
                        nv, i = [], 0
                        for _ in range(n):
                            k = int(vs[i]); nv.append(k); i += 1
                            for _ in range(k):
                                bi = int(vs[i])
                                x, y = _rot(vs[i + 1], vs[i + 2], theta[names[bi]] * sign)
                                nv += [bi, round(x, 3), round(y, 3), vs[i + 3]]; i += 4
                    A["vertices"] = nv


def convert(J, base=None, log=None):
    """점 뼈 스파인 JSON → 선 뼈 (새 dict). base = JSON 이 있는 폴더(파츠 그림 찾기). 못 바꾸면 그대로 돌려줌."""
    say = log or (lambda *a: None)
    if not J.get("bones") or is_line(J):
        return J
    if not is_point_form(J):
        say("선 본: 점 뼈 형식이 아니라 그대로 둠")
        return J
    bad = _unsupported(J)
    if bad:
        say(f"선 본: 못 다루는 것이 있어 그대로 둠 — {bad[:4]}")
        return J
    J = json.loads(json.dumps(J))
    P = plan(J, base)
    theta = {n: v[0] for n, v in P.items()}
    par = {b["name"]: b.get("parent") for b in J["bones"]}
    nb, acc_r = [], {}
    for b in J["bones"]:
        n, p = b["name"], b.get("parent")
        o = {"name": n}
        if p:
            o["parent"] = p
        th, L, _ = P[n]
        if L > 0:
            o["length"] = L
        tp = acc_r[p] if p else 0.0   # 반올림한 부모 각도 위에 쌓아 world 각도가 정확히 th (90도 배수 뼈가 어긋나지 않게)
        r = _norm(th - tp)
        if abs(r) > 1e-9:
            o["rotation"] = round(r, 6)
        acc_r[n] = tp + o.get("rotation", 0.0)
        if p:
            x, y = _rot(b.get("x", 0), b.get("y", 0), -tp)
            o["x"], o["y"] = round(x, 3), round(y, 3)
        for k, v in b.items():
            if k not in o and k not in ("x", "y", "rotation", "length", "parent", "name"):
                o[k] = v
        nb.append(o)
    # 반올림한 각도로 다시 쌓은 world 각도 (첨부·키는 이걸로)
    th_r, acc = {}, {}
    for o in nb:
        acc[o["name"]] = (acc[o["parent"]] if o.get("parent") else 0.0) + o.get("rotation", 0.0)
    th_r = acc
    J["bones"] = nb
    _map_atts(J, th_r, -1)
    baked = []
    for an, A in (J.get("animations") or {}).items():
        for bn, T in (A.get("bones") or {}).items():
            tp = th_r[par[bn]] if par.get(bn) else 0.0
            if "translate" in T:
                T["translate"], bk = _rot_translate(T["translate"], -tp)
                if bk:
                    baked.append(f"{an}/{bn}")
            if "scale" in T and _is90(th_r[bn]):
                T["scale"] = _swap_scale(T["scale"])
    npt = sum(1 for o in nb if not o.get("length"))
    J.pop("_prefer_child", None)
    say(f"선 본: 뼈 {len(nb)}개 중 점 {npt}개({', '.join(o['name'] for o in nb if not o.get('length'))}), 선 {len(nb) - npt}개"
        + (f", 비균일 크기라 90도로 맞춘 뼈 {sorted(_nonuniform_scale(J) & {o['name'] for o in nb if o.get('length')})}" if _nonuniform_scale(J) else "")
        + (f", 구운 이동 키 {baked}" if baked else ""))
    return J


def unconvert_anims(J):
    """선 뼈 JSON 의 애니를 점 뼈 좌표계로 되돌림 (뼈·첨부를 점 뼈로 새로 쓰는 곳에서, 애니는 그대로 두고 싶을 때)."""
    if not is_line(J):
        return J.get("animations") or {}
    par = {b["name"]: b.get("parent") for b in J["bones"]}
    acc = {}
    for b in J["bones"]:
        acc[b["name"]] = (acc[b["parent"]] if b.get("parent") else 0.0) + b.get("rotation", 0.0)
    an = json.loads(json.dumps(J.get("animations") or {}))
    for A in an.values():
        for bn, T in (A.get("bones") or {}).items():
            if bn not in acc:
                continue
            tp = acc[par[bn]] if par.get(bn) else 0.0
            if "translate" in T:
                T["translate"], _ = _rot_translate(T["translate"], tp)
            if "scale" in T and _is90(acc[bn]):
                T["scale"] = _swap_scale(T["scale"])
    return an


def convert_file(path, out=None, log=None):
    """JSON 파일을 선 뼈로 (out 없으면 제자리). 꺼져 있으면 아무것도 안 함."""
    if not enabled():
        return False
    p = Path(path)
    J = json.loads(p.read_text(encoding="utf-8-sig"))
    J2 = convert(J, p.parent, log=log)
    if J2 is J:
        return False
    Path(out or p).write_text(json.dumps(J2, ensure_ascii=False, indent=1), encoding="utf-8")
    return True


def bone_shapes(bones, parts_dir=None, parts=None, prefer=None):
    """뼈 그림용: 그림 좌표(px,py, y 아래) 뼈 목록 → {이름: (각도(그림 좌표, 도), 길이)}. rig_overlay 가 물방울로 그림."""
    if not enabled():
        return {}
    J, rx, ry = _from_rig(bones, parts)
    if prefer:
        J["_prefer_child"] = prefer
    P = plan(J, parts_dir.parent if parts_dir else None)
    return {n: (-th, L) for n, (th, L, _) in P.items()}


def _from_rig(bones, parts=None):
    B = {b["name"]: b for b in bones}
    order, seen = [], set()

    def add(n, depth=0):
        if n in seen or n not in B or depth > 200:
            return
        p = B[n].get("parent")
        if p and p in B:
            add(p, depth + 1)
        seen.add(n); order.append(B[n])
    for n in B:
        add(n)
    bones = order
    root = next((b for b in bones if not b.get("parent")), bones[0])
    rx, ry = root["px"], root["py"]
    jb = []
    for b in bones:
        p = b.get("parent")
        if p and p in B:
            jb.append({"name": b["name"], "parent": p, "x": b["px"] - B[p]["px"], "y": -(b["py"] - B[p]["py"])})
        else:
            jb.append({"name": b["name"]})
    slots, att = [], {}
    for q in parts or []:
        bn = q.get("bone")
        if bn not in B:
            continue
        slots.append({"name": q["name"], "bone": bn, "attachment": q["name"]})
        att[q["name"]] = {q["name"]: {"x": q["x"] + q["w"] / 2 - B[bn]["px"], "y": -(q["y"] + q["h"] / 2 - B[bn]["py"]), "width": q["w"], "height": q["h"]}}
    J = {"skeleton": {"images": "./parts/"}, "bones": jb, "slots": slots, "skins": [{"name": "default", "attachments": att}]}
    return J, rx, ry
