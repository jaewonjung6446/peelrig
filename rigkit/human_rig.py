"""사람 리거식 리깅·애니 (11-24 사용자: "어색하다, 사람이라면 안 할 리깅이 있다").

뼈(spine_parts.step_rig 뒤):
  - 팔다리 = 위(어깨·골반 소켓) + 아래(팔꿈치·무릎 = 실제 굽는 곳) + 끝(손목·발목) 3뼈. 5마디 고무 사슬은 줄임.
    한 장짜리 팔다리 파츠는 사슬 링크(limb 표시)로 메시가 관절 둘레만 휨(mesh_skin·rig_template chainW 띠 0.3).
  - 굽는 방향 = 쉬는 자세의 굽은 쪽(bend), 다리 중 땅에 닿은 발은 IK(목표 뼈 ik_<다리> 는 root 자식 = 땅 고정, mix 1),
    나머지 팔다리도 IK 를 만들어 두되 꺼 둠(mix 0, FK 로 휘두름 — 사람 리그의 IK/FK 스위치).
  - 늘어지는 부속(머리카락·잎·리본·치마·칼라·방울·꼬리…) 사슬은 최대 3마디 + Spine 4.2 physics 제약.
  - 부모 = 그 뼈 pivot 이 실제로 올라앉은 파츠의 뼈(사슬이면 가까운 마디).
애니(spine_auto.apply 뒤):
  - LLM 키는 주동작 뼈만(부속·IK 로 움직이는 다리 뼈 키는 버림), 팔꿈치·무릎은 굽힘 한계(쉬는 쪽, 150도)로 자름.
  - 땅 고정 다리는 IK 를 파이썬으로 풀어 키로 구움(미리보기용), 부속은 Spine 4.2 PhysicsConstraint.update 를 그대로 옮긴
    흉내로 구움(반복 애니는 세 바퀴 돌려 마지막 바퀴, 이음 오차는 고르게 나눔).
  - 팔이 얼굴(head/face 파츠)을 가로지르는데 그리는 순서가 머리 뒤면 그 프레임만 앞으로(draw 키).
내보내기(spine_auto.render 의 선 본 뒤): 구운 키는 빼고 ik·physics 제약으로(스파인 에디터·게임 런타임이 직접 계산).
끄기: SPINE_HUMAN_RIG=0 (예전 뼈·애니 전부), SPINE_HUMAN_ANIM=0 (애니 후처리만), SPINE_PHYS_EXPORT=bake (physics 제약 대신 구운 키 그대로).
"""
import copy
import json
import math
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FPS = 30
_OFF = ("0", "false", "off", "no")


def rig_on():
    return os.environ.get("SPINE_HUMAN_RIG", "1").strip().lower() not in _OFF


def anim_on():
    return rig_on() and os.environ.get("SPINE_HUMAN_ANIM", "1").strip().lower() not in _OFF


def phys_export():
    return os.environ.get("SPINE_PHYS_EXPORT", "constraint").strip().lower()


LIMB_RE = re.compile(r"(^|_)(arm|arms|forearm|upperarm|hand|hands|elbow|wrist|leg|legs|thigh|shin|calf|knee|foot|feet|ankle|paw|paws)(_|$|\d)")
WHOLE_LIMB_RE = re.compile(r"(^|_)(arm|arms|leg|legs|tentacle|limb)(_|$|\d)")
PIECE_RE = re.compile(r"(upper|fore|lower|thigh|shin|calf|foot|feet|hand|cuff|wrist|ankle|knee|elbow|sleeve|paw)")
LEG_RE = re.compile(r"(^|_)(leg|legs|thigh|shin|calf|knee|foot|feet|ankle)(_|$|\d)")
SEC_RE = re.compile(r"(hair|twintail|twin_tail|ponytail|pony_tail|braid|lock|strand|bang|ribbon|tassel|sleeve|skirt|cape|cloak|"
                    r"scarf|mantle|tail|sash|streamer|ahoge|feather|frill|ruff|tie_end|ear_long|leaf|leaves|vine|flag|tentacle|"
                    r"bell|collar|pendant|earring|charm|fringe|strap|string|rope|antenna|whisker|apron|coat_tail|hem)")
NOT_SEC_RE = re.compile(r"(^|_)(head|face|eye|eyes|brow|mouth|arm|hand|thigh|shin|leg|foot|feet|calf|knee|torso|chest|body|pelvis|hip|hips|"
                        r"neck|finger|toe|boot|shoe|horn|weapon|staff|sword|spear|wand|gun|axe|shield|wheel|background|bg)(_|$|\d)")
FACE_RE = re.compile(r"(^|_)(head|face)(_|$|\d)")
CENTER_RE = re.compile(r"^(hip|hips|pelvis|cog|center|centre|body_root|root_body)$")
# 부속 종류별 physics 값 (스파인 4.2: inertia·strength·damping·mass, 바람·중력 0)
# 11-24 시험: 처음 값(관성 0.4~0.7·세기 110~220)은 공격 도약에서 가닥이 ±180도로 뒤집혀 관성 ×0.45·세기 ×1.8·속도 한계 1500px/s 로 낮춤
PHYS = {
    "hair":   dict(inertia=0.25, strength=250, damping=0.85, mass=1.0, limit=1500),
    "cloth":  dict(inertia=0.22, strength=300, damping=0.8, mass=1.0, limit=1500),
    "plant":  dict(inertia=0.18, strength=400, damping=0.85, mass=1.0, limit=1500),
    "weight": dict(inertia=0.3, strength=200, damping=0.9, mass=1.4, limit=1500),
    "stiff":  dict(inertia=0.1, strength=600, damping=0.85, mass=1.0, limit=1500),   # 앞머리·더듬이털: 얼굴 앞이라 덜 흔들리게
    "tail":   dict(inertia=0.2, strength=380, damping=0.85, mass=1.2, limit=1500),   # 12-03 짐승 꼬리 마디: 뿌리는 키, 마디만 따라옴
}
ROOT_SWAY = 10.0   # 부속 뿌리 뼈에 LLM 이 줄 수 있는 살랑임 키 한계(도) — physics 가 그 위에 더함


# 12-03 네발 몬스터(의미 자르기 단계가 머리·꼬리·다리를 따로 냄): 짐승 몸 꼬리는 머리카락처럼 흔들리기만 하는 부속이 아니라
# 휘두르고 치는 부위라, 뿌리 뼈는 애니 키를 받는 [main], 뒤 마디만 physics 로 따라오게. 이름이 tail(경계 _ 기준)이고 옷·머리카락이 아님.
BODY_TAIL_RE = re.compile(r"(^|_)tail(_|$|\d)")
NOT_BODY_TAIL_RE = re.compile(r"coat|hair|ribbon|pony|twin|braid|cape|scarf|sash|kite|flag")


def body_tail(name):
    n = str(name or "").lower()
    return bool(BODY_TAIL_RE.search(n)) and not NOT_BODY_TAIL_RE.search(n)


def phys_kind(name):
    n = name.lower()
    if body_tail(n):
        return "tail"
    if re.search(r"bang|ahoge|fringe", n):
        return "stiff"
    if re.search(r"bell|pendant|earring|charm|tassel", n):
        return "weight"
    if re.search(r"leaf|leaves|vine|feather|antenna|whisker|ahoge", n):
        return "plant"
    if re.search(r"skirt|sleeve|cape|cloak|scarf|mantle|sash|frill|ruff|collar|ribbon|streamer|flag|apron|hem|strap|fringe", n):
        return "cloth"
    return "hair"


def _secondary(name):
    n = name.lower()
    return bool(SEC_RE.search(n)) and not NOT_SEC_RE.search(n)


def _kids(B):
    k = {}
    for b in B.values():
        k.setdefault(b.get("parent"), []).append(b["name"])
    return k


def _desc(B, a, b):
    """a 가 b 의 자손(또는 b)이면 True."""
    x = B.get(a)
    seen = 0
    while x and seen < 500:
        if x["name"] == b:
            return True
        x = B.get(x.get("parent")); seen += 1
    return False


def _ang(v):
    return math.atan2(v[1], v[0])


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _alpha_of(out, m):
    from PIL import Image
    p = Path(out) / "parts" / f"{m['name']}.png"
    if not p.exists():
        return None
    al = np.asarray(Image.open(p).convert("RGBA"))[..., 3]
    if al.shape[1] != m["w"] or al.shape[0] != m["h"]:
        al = np.asarray(Image.fromarray(al).resize((m["w"], m["h"])))
    return al


def _inside(al, m, x, y, pad=4):
    if al is None:
        return 0.0
    ix, iy = int(round(x - m["x"])), int(round(y - m["y"]))
    h, w = al.shape
    if ix < -pad or iy < -pad or ix >= w + pad or iy >= h + pad:
        return 0.0
    win = al[max(0, iy - pad):min(h, iy + pad + 1), max(0, ix - pad):min(w, ix + pad + 1)]
    if not win.size or win.max() < 64:
        return 0.0
    # 깊이(가장자리까지 거리 근사): 중심 둘레 큰 창의 불투명 비율
    R = 14
    big = al[max(0, iy - R):min(h, iy + R + 1), max(0, ix - R):min(w, ix + R + 1)]
    return 0.05 + float((big > 64).mean()) if big.size else 0.05


def _near(al, m, x, y, r):
    """(x,y) 둘레 r px 안에 이 파츠 불투명 픽셀이 있나."""
    if al is None:
        return False
    ix, iy = int(round(x - m["x"])), int(round(y - m["y"]))
    h, w = al.shape
    win = al[max(0, iy - r):max(0, min(h, iy + r + 1)), max(0, ix - r):max(0, min(w, ix + r + 1))]
    return bool(win.size) and int(win.max()) >= 64


def _tip_of(al, m, root_xy):
    """파츠 알파에서 뿌리 점과 가장 먼 불투명 점."""
    if al is None:
        return None
    ys, xs = np.nonzero(al > 96)
    if not len(xs):
        return None
    X = xs + m["x"] + 0.5; Y = ys + m["y"] + 0.5
    d = (X - root_xy[0]) ** 2 + (Y - root_xy[1]) ** 2
    k = int(np.argmax(d))
    return float(X[k]), float(Y[k])


# ───────────────────────── 뼈 다듬기 ─────────────────────────
def _chain_list(B, kids, root, part):
    ch = [root]
    while True:
        nx = [c for c in kids.get(ch[-1], []) if B[c].get("chain") == part]
        if not nx:
            return ch
        ch.append(nx[0])


def _resample(points, fracs):
    P = np.asarray(points, float)
    seg = np.hypot(*np.diff(P, axis=0).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    out = []
    for f in fracs:
        s = L * f
        j = int(min(max(np.searchsorted(cum, s), 1), len(P) - 1))
        u = (s - cum[j - 1]) / max(1e-9, cum[j] - cum[j - 1])
        out.append(P[j - 1] + (P[j] - P[j - 1]) * u)
    return out, cum, L


def _reparent_children(B, kids, removed, keep_chain):
    """지운 사슬 마디의 자식(다른 파츠 뼈)을 남은 마디 중 가장 가까운 곳으로."""
    for r in removed:
        for c in list(kids.get(r, [])):
            if c in removed or c not in B or c in keep_chain:
                continue
            cx, cy = B[c]["px"], B[c]["py"]
            best = min((k for k in keep_chain if k != c), key=lambda k: (B[k]["px"] - cx) ** 2 + (B[k]["py"] - cy) ** 2)
            B[c]["parent"] = best


def normalize(bones, pmap, meta, out, size, log=print, path_fn=None):
    """오퍼스 뼈(+가닥 사슬) → 사람 리거 규칙. bones 는 root 포함 목록(부모 먼저), pmap 파츠→뼈 (제자리에서 고침).
    돌려줌 (bones, info): info = {limbs, ik, physics, notes}."""
    W, H = size
    B = {b["name"]: dict(b) for b in bones if not (str(b["name"]).startswith("ik_") and b["name"] not in pmap.values())}
    for b in B.values():
        if b.get("parent") not in B and b.get("parent") is not None:
            b["parent"] = next(n for n, x in B.items() if not x.get("parent"))
    notes = []
    metas = {m["name"]: m for m in meta}
    alpha = {n: _alpha_of(out, m) for n, m in metas.items()}
    on_bone = {}
    for p, bn in pmap.items():
        on_bone.setdefault(bn, []).append(p)
    kids = _kids(B)
    root = next(n for n, b in B.items() if not b.get("parent"))
    ground = B[root]["py"]
    limbs, used = [], set()

    # ① 한 장짜리 팔다리 (사슬 링크로 휘는 파츠): 위·아래·끝 3뼈로
    for p, bn in list(pmap.items()):
        if bn not in B or not LIMB_RE.search(p.lower()) or bn in used:
            continue
        ch = _chain_list(B, kids, bn, p)
        m = metas.get(p)
        if len(ch) == 1:   # 사슬 표시는 없지만 파츠 없는 외줄 자식 뼈가 이어지면(옆에 다른 파츠 뼈가 붙어 있어도) 그것을 사슬로
            cur = bn
            while True:
                nx = [c for c in kids.get(cur, []) if c in B and not on_bone.get(c) and not B[c].get("chain") and not B[c].get("ik_target")]
                if len(nx) != 1:
                    break
                cur = nx[0]; ch.append(cur)
            for c in ch[1:]:
                B[c]["chain"] = p
        if len(ch) == 1:   # 사슬 없는 한 장 팔다리: 길면 중심선 50%·85% 에 팔꿈치·끝 (여러 파츠 팔다리는 아래 ②)
            par_ = B[bn].get("parent")
            if (path_fn is None or not m or not WHOLE_LIMB_RE.search(p.lower()) or PIECE_RE.search(p.lower())
                    or any(LIMB_RE.search(q.lower()) for q in on_bone.get(par_, []))
                    or any(any(LIMB_RE.search(q.lower()) for q in on_bone.get(c, [])) for c in kids.get(bn, []))):
                continue   # 팔다리 통째 한 장일 때만 (위팔·아래팔·발·소매 끝 같은 조각은 ② 여러 파츠 팔다리)
            path, thick = path_fn(alpha.get(p), m["x"], m["y"], (B[bn]["px"], B[bn]["py"])) if alpha.get(p) is not None else (None, 0)
            if path is None or len(path) < 4:
                continue
            (e1, e2), _, Lp = _resample(path, [0.5, 0.85])
            if Lp < 3 * max(thick, 1.0):
                continue
            for nm_, q, par_ in ((f"{bn}_2", e1, bn), (f"{bn}_3", e2, f"{bn}_2")):
                B[nm_] = {"name": nm_, "ko": "팔꿈치·무릎" if nm_.endswith("_2") else "끝(손목·발목)", "parent": par_,
                          "px": round(float(q[0]), 1), "py": round(float(q[1]), 1), "chain": p}
                kids.setdefault(par_, []).append(nm_)
            ch = [bn, f"{bn}_2", f"{bn}_3"]
            notes.append(f"{p}: 한 장 팔다리에 팔꿈치·끝 뼈")
        pts = [(B[c]["px"], B[c]["py"]) for c in ch]
        tip = _tip_of(alpha.get(p), m, pts[0]) if m else None
        if len(ch) == 3 and all(B[c].get("chain") == p for c in ch[1:]) and any("팔꿈치" in str(B[c].get("ko")) for c in ch[1:2]):
            keep = ch
        elif len(ch) == 2:   # 위 + 마디 하나 → 그 마디를 팔꿈치로, 끝을 새로
            el = ch[1]
            if tip is None:
                continue
            ex, ey = B[el]["px"] + 0.8 * (tip[0] - B[el]["px"]), B[el]["py"] + 0.8 * (tip[1] - B[el]["py"])
            en = f"{bn}_3" if f"{bn}_3" not in B else f"{bn}_end"
            B[en] = {"name": en, "ko": "끝(손목·발목)", "parent": el, "px": round(ex, 1), "py": round(ey, 1), "chain": p}
            kids.setdefault(el, []).append(en)
            keep = [bn, el, en]
        else:
            P = np.asarray(pts, float)
            seg = np.hypot(*np.diff(P, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            L = cum[-1] or 1.0
            end = ch[-1]
            cand = ch[1:-1]

            def score(i):
                c = ch.index(i)
                v1, v2 = P[c] - P[c - 1], P[c + 1] - P[c]
                bend = abs(math.degrees(_wrap(_ang(v2) - _ang(v1))))
                return abs(cum[c] / L - 0.5) - 0.25 * min(bend, 60) / 60
            el = min(cand, key=score)
            keep = [bn, el, end]
            removed = [c for c in ch if c not in keep]
            B[el]["parent"] = bn; B[end]["parent"] = el
            _reparent_children(B, kids, set(removed), keep)
            for r in removed:
                B.pop(r, None)
            kids = _kids(B)
            if removed:
                notes.append(f"{p}: 팔다리 {len(ch)}마디→3뼈(팔꿈치·무릎 {el})")
        for c in keep[1:]:
            B[c]["chain"] = p; B[c]["limb"] = True
        B[keep[1]]["ko"] = B[keep[1]].get("ko") or "팔꿈치·무릎"
        limbs.append({"name": p, "part": p, "kind": "leg" if LEG_RE.search(p.lower()) else "arm", "upper": keep[0], "lower": keep[1], "end": keep[2]})
        used.update(keep)

    # ② 여러 파츠 팔다리: 위 파츠 뼈 → 아래 파츠 뼈 → (손·발 뼈 또는 새 끝 뼈)
    def limb_bone(n):
        return n in B and any(LIMB_RE.search(q.lower()) for q in on_bone.get(n, []))
    for n in list(B):
        if n in used or not limb_bone(n) or limb_bone(B[n].get("parent")):
            continue
        lows = [c for c in kids.get(n, []) if limb_bone(c) and c not in used]
        if len(lows) != 1:
            continue
        lo = lows[0]
        lpart = on_bone[lo][0]
        lm = metas.get(lpart)
        ends = [c for c in kids.get(lo, []) if c in B and not B[c].get("chain") == lpart]
        far = None
        if ends:
            far = max(ends, key=lambda c: (B[c]["px"] - B[lo]["px"]) ** 2 + (B[c]["py"] - B[lo]["py"]) ** 2)
            dist = math.hypot(B[far]["px"] - B[lo]["px"], B[far]["py"] - B[lo]["py"])
            ext = max(lm["w"], lm["h"]) if lm else 0
            if not (limb_bone(far) or dist >= 0.35 * ext):
                far = None
        if far is None:
            tip = _tip_of(alpha.get(lpart), lm, (B[lo]["px"], B[lo]["py"])) if lm else None
            if tip is None:
                continue
            far = f"{lo}_tip"
            ex = B[lo]["px"] + 0.85 * (tip[0] - B[lo]["px"]); ey = B[lo]["py"] + 0.85 * (tip[1] - B[lo]["py"])
            B[far] = {"name": far, "ko": "끝(손목·발목)", "parent": lo, "px": round(ex, 1), "py": round(ey, 1)}
            kids.setdefault(lo, []).append(far)
        names = on_bone.get(n, []) + on_bone.get(lo, [])
        nm = os.path.commonprefix([on_bone[n][0], lpart]).rstrip("_") or n
        kind = "leg" if any(LEG_RE.search(q.lower()) for q in names) else "arm"
        limbs.append({"name": nm, "part": None, "kind": kind, "upper": n, "lower": lo, "end": far})
        used.update([n, lo, far])

    # ③ 늘어지는 부속 사슬: 최대 3마디 (뿌리 + 2)
    for p, bn in list(pmap.items()):
        if bn not in B or bn in used:
            continue
        ch = _chain_list(B, kids, bn, p)
        if len(ch) <= 3:
            continue
        pts = [(B[c]["px"], B[c]["py"]) for c in ch]
        tip = _tip_of(alpha.get(p), metas.get(p), pts[0]) if metas.get(p) else None
        if tip is not None:
            pts = pts + [tip]
        else:
            pts = pts + [(2 * pts[-1][0] - pts[-2][0], 2 * pts[-1][1] - pts[-2][1])]
        new, _, _ = _resample(pts, [1 / 3, 2 / 3])
        keep = [ch[0], ch[1], ch[2]]
        removed = ch[3:]
        for c, q in zip(keep[1:], new):
            B[c]["px"], B[c]["py"] = round(float(q[0]), 1), round(float(q[1]), 1)
        _reparent_children(B, kids, set(removed), keep)
        for r in removed:
            B.pop(r, None)
        kids = _kids(B)
        notes.append(f"{p}: 부속 사슬 {len(ch)}→3마디")

    # ④ 부모 = pivot 이 올라앉은 파츠의 뼈
    def parts_of(n):   # 이 뼈가 나르는 파츠(사슬 링크면 사슬 파츠)
        if B[n].get("chain"):
            return [B[n]["chain"]]
        return on_bone.get(n, [])

    def seg_bone(part, x, y):   # 그 파츠의 뼈(사슬이면 가장 가까운 마디: 마디 구간에 투영)
        bn = pmap.get(part)
        if bn not in B:
            return None
        ch = _chain_list(B, kids, bn, part)
        if len(ch) == 1:
            return bn
        best, bd = bn, 1e18
        for i, c in enumerate(ch):
            a = np.array([B[c]["px"], B[c]["py"]])
            b_ = np.array([B[ch[i + 1]]["px"], B[ch[i + 1]]["py"]]) if i + 1 < len(ch) else a + (a - np.array([B[ch[i - 1]]["px"], B[ch[i - 1]]["py"]])) * 0.6
            ab = b_ - a
            u = float(np.clip(((np.array([x, y]) - a) @ ab) / max(1e-9, ab @ ab), 0, 1))
            d = float(np.hypot(*(np.array([x, y]) - (a + u * ab))))
            if d < bd:
                bd, best = d, c
        return best
    for n in list(B):
        b = B[n]
        par = b.get("parent")
        if n == root or not par or par == root or n in used or b.get("chain") or not on_bone.get(n) or any(_secondary(q) for q in on_bone.get(n, [])):
            continue   # 부속(머리카락·천…)은 리거가 정한 부모 그대로 (11-24 시험: 머리카락이 팔에 붙는 오판)
        if CENTER_RE.match(n) or (par in B and not parts_of(par) and not B[par].get("chain")):
            continue   # 몸 중심·묶음 뼈 밑은 그대로
        x, y = b["px"], b["py"]
        if any(_near(alpha.get(q), metas[q], x, y, 24) for q in parts_of(par) if q in metas):
            continue   # 지금 부모 파츠에 (24px 안) 붙어 있으면 그대로
        own = set(on_bone.get(n, []))
        cands = []
        for q, m in metas.items():
            if q in own or pmap.get(q) not in B or _desc(B, pmap[q], n) or _secondary(q):
                continue   # 몸·팔다리 파츠에만 붙임 (머리카락·천 같은 부속에는 안 붙임)
            s = _inside(alpha.get(q), m, x, y)
            if s > 0:
                cands.append((s - (0.3 if _secondary(q) else 0.0), q))
        if not cands:
            continue
        q = max(cands)[1]
        nb = seg_bone(q, x, y)
        if nb and nb != par and not _desc(B, nb, n):
            notes.append(f"{n}: parent {par}->{nb} (attached part {q})")
            b["parent"] = nb
    kids = _kids(B)

    # ⑤ 굽는 방향·IK 목표
    ik = []
    for L in limbs:
        u, l, e = (np.array([B[k]["px"], B[k]["py"]], float) for k in (L["upper"], L["lower"], L["end"]))
        v1, v2 = l - u, e - l
        bend = math.degrees(_wrap(_ang(v2) - _ang(v1)))
        L["rest_bend"] = round(bend, 2)
        L["bend"] = 1 if bend >= 0 else -1
        L["straight"] = abs(bend) < 8
        bottom = e[1]
        part = L["part"] or next(iter(on_bone.get(L["end"], []) or on_bone.get(L["lower"], [])), None)
        if part in alpha and alpha[part] is not None:
            ys = np.nonzero(alpha[part] > 96)[0]
            if len(ys):
                bottom = metas[part]["y"] + float(ys.max())
        L["planted"] = L["kind"] == "leg" and bottom >= ground - 0.07 * H
    if not any(L["planted"] for L in limbs):   # 다리가 있는데 땅 근처가 없으면 가장 낮은 다리 하나(키의 15% 안)
        legs = [L for L in limbs if L["kind"] == "leg"]
        if legs:
            lo = max(legs, key=lambda L: B[L["end"]]["py"])
            if B[lo["end"]]["py"] >= ground - 0.15 * H:
                lo["planted"] = True
    for L in limbs:
        tn = f"ik_{L['name']}"
        while tn in B:
            tn += "_t"
        tpar = root if L["planted"] else (B[L["upper"]].get("parent") or root)
        B[tn] = {"name": tn, "ko": ("발 IK 목표(땅 고정)" if L["planted"] else "IK 목표(꺼 둠)"), "parent": tpar,
                 "px": B[L["end"]]["px"], "py": B[L["end"]]["py"], "ik_target": True}
        L["target"] = tn
        ik.append({"name": tn, "bones": [L["upper"], L["lower"]], "target": tn, "end": L["end"], "kind": L["kind"],
                   "mix": 1 if L["planted"] else 0, "bend": L["bend"], "rest_bend": L["rest_bend"], "planted": L["planted"],
                   "straight": L["straight"]})

    # ⑥ physics: 부속 뼈(파츠·사슬 링크) + 부속만 거느린 묶음 뼈
    limb_bones = {k for L in limbs for k in (L["upper"], L["lower"], L["end"])}
    phys = []
    for n, b in B.items():
        if n == root or n in limb_bones or b.get("ik_target") or CENTER_RE.match(n):
            continue
        ps = parts_of(n)
        if ps and not b.get("chain") and all(body_tail(q) for q in on_bone.get(n, []) or [None]):
            notes.append(f"{n}: 짐승 꼬리 뿌리는 키 받는 뼈(마디만 physics)")
            continue
        if ps and all(_secondary(q) for q in ps):
            phys.append(n)
    kids = _kids(B)
    changed = True
    while changed:   # 파츠 없는 묶음 뼈(트윈테일 묶음)도: 자식이 모두 부속이면
        changed = False
        for n, b in B.items():
            if n in phys or n == root or b.get("ik_target") or parts_of(n) or n in limb_bones or CENTER_RE.match(n) or not _secondary(n):
                continue
            ks = kids.get(n, [])
            if ks and all(k in phys for k in ks):
                phys.append(n); changed = True
    physics = [{"bone": n, "kind": phys_kind(B[n].get("chain") or (parts_of(n) or [n])[0]),
                **PHYS[phys_kind(B[n].get("chain") or (parts_of(n) or [n])[0])]} for n in phys]
    # 묶음 뼈는 덜 흔들리게
    for ph in physics:
        if not parts_of(ph["bone"]):
            ph["inertia"] = round(ph["inertia"] * 0.6, 3)

    # 부모 먼저 순서로
    order, seen = [], set()

    def add(n, d=0):
        if n in seen or n not in B or d > 300:
            return
        p = B[n].get("parent")
        if p and p in B:
            add(p, d + 1)
        seen.add(n); order.append(B[n])
    for n in B:
        add(n)
    info = {"limbs": limbs, "ik": ik, "physics": physics, "notes": notes}
    log(f"  사람 리거 규칙: 팔다리 {len(limbs)}개({', '.join(L['name'] + ('·땅' if L['planted'] else '') for L in limbs)}), "
        f"IK {len(ik)}(켬 {sum(1 for k in ik if k['mix'])}), physics {len(physics)}, " + "; ".join(notes[:8]))
    return order, info


RIG_RULES = """
HUMAN RIGGER RULES (a professional Spine rigger's conventions; the code checks them):
- LIMBS (arms, legs, also tentacle- or root-like limbs): exactly upper + lower + end. Upper pivot = shoulder / hip socket,
  lower pivot ON the real elbow / knee (where the limb visibly bends; for a smooth limb about halfway), end bone at the
  wrist / ankle (hand, foot or the limb's last ~15%). If the limb is ONE image, name the bones <limb>, <limb>_2, <limb>_3 and keep
  the part on the first (its mesh bends at the elbow); if upper/lower/hand are separate parts, give each its own bone.
  Never 4 or more bones along one limb. The code adds IK (a planted foot is pinned to the ground) and bend limits.
- PARENT = the body part the piece physically grows out of (its root point lies ON that part): hair/ears/hat -> head,
  collar -> chest, skirt panels -> hip, held prop -> hand, a hair/root growing out of a leg -> that leg's bone. Never an unrelated strand.
- Dangling pieces (hair, leaves, ribbons, skirt panels, collars, bells, tails, sleeves) are moved by Spine PHYSICS constraints, not
  keys: give each at most 3 bones (root + 2 links), pivots on its centerline from the attachment point.
- An animal / monster BODY TAIL (a part named tail) gets the same root + 2 links, root pivot ON the tail root (where it leaves the
  hips); its root bone is a main bone the animator keys (swings, lashes), only the links follow by physics.
- Animal bodies (four legs, many legs): every leg part is one limb (upper + lower + end, the hip / shoulder pivot at the top of the
  leg where it meets the torso); the head is a child of the torso (pivot at the neck seam), the tail a child of the torso or hip.
- RIGID PROPS (parts tagged +rigid: weapons, tools, staffs, shields, lanterns, books): exactly ONE bone, never a chain (a metal
  staff must not bend). A held prop's pivot is the grip point inside the fist and its parent is that hand's END bone (<arm>_3),
  so the hand and the prop always move together.
"""

ANIM_RULES = """HUMAN ANIMATOR RULES (this rig has IK and physics like a professional Spine rig; the code enforces them):
- KEY ONLY THE MAIN BONES (tagged [main]): body center/hip, torso, neck/head, arms (upper/lower/hand), face, and foot IK targets.
  Hair, leaves, cloth, bells are simulated by physics from the motion you give their parents (real inertia and overlap). You may
  give a [physics root] bone a gentle sway (Idle wind/breath, within ±10 deg, offset in time between strands) - physics adds the
  follow-through on top. Never key [physics] link bones (keys there are dropped). Bones tagged [ik] belong to a planted leg: do NOT key them, the
  knee bends automatically; to lift or slide that foot move its IK target bone (x,y).
  So a typical animation keys only ~5-12 bones.
- WEIGHT: the center (hip) bone carries the weight. In EVERY animation key its "y" (and "x" when the weight shifts): Idle = a
  breathing bob of 1-2% of the character height (down on exhale; the planted feet stay, knees bend), Attack = sink 2-5% during
  the anticipation, drive forward/up into the strike, settle back. Tilt hip/torso a few degrees with the weight shift.
- STRUCTURE of actions: anticipation (opposite direction) -> fast action (2-8 frames) -> HOLD (2-6 frames, two equal keys)
  -> overshoot/settle -> return. OVERLAP: the hip leads, torso 1-2 frames later, head and arms 2-4 frames later; do not put every
  main bone's keys on the same frames. Exaggerate the key poses a little (clear silhouettes).
- JOINT LIMITS: elbows and knees bend only to the side they bend at rest and never more than ~150 deg; head within ±25 deg of the
  neck, each torso bone within ±30 deg. Arm swings arc AROUND the head (an overhead strike comes down at the side), never across
  the face. If an arm or prop must pass behind/in front of the head or body in a big motion, add a "draw" key for those frames.
- RIGID PROPS (bones tagged [rigid prop]): the image never bends or squashes (the code keeps sx = sy). A held prop moves WITH the
  hand: swing the ARM (upper/lower/hand bones) to swing the weapon; key the prop bone itself only to turn it a little in the grip
  (within ±40 deg). Make the arm reach the pose (raise the arm for an overhead swing) instead of rotating the prop far from the hand.
  If the plan drops the prop, let it leave the hand only near the end, fall beside the feet (offset away from the body) and lie
  flat on the ground line - never through the legs or body.
"""


# ───────────────────────── 애니: 페이지와 같은 FK ─────────────────────────
_EASE = {"smooth": lambda u: u * u * (3 - 2 * u), "in": lambda u: u ** 3, "out": lambda u: 1 - (1 - u) ** 3,
         "linear": lambda u: u, "step": lambda u: 0.0}
CH = ("r", "x", "y", "sx", "sy")
Z = {"r": 0.0, "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}


def sample(ks, t, smooth=True):
    if not ks:
        return dict(Z)
    if t <= ks[0]["t"]:
        return {c: ks[0].get(c, Z[c]) for c in CH}
    if t >= ks[-1]["t"]:
        return {c: ks[-1].get(c, Z[c]) for c in CH}
    i = 0
    while ks[i + 1]["t"] < t:
        i += 1
    a, b = ks[i], ks[i + 1]
    c = a.get("c") if a.get("c") in _EASE else ("smooth" if smooth else "linear")
    u = _EASE[c]((t - a["t"]) / max(1e-9, b["t"] - a["t"]))
    return {k: a.get(k, Z[k]) + (b.get(k, Z[k]) - a.get(k, Z[k])) * u for k in CH}


def _order(S):
    B = S["bones"]
    out, seen = [], set()

    def add(n, d=0):
        if n in seen or n not in B or d > 300:
            return
        p = B[n].get("parent")
        if p:
            add(p, d + 1)
        seen.add(n); out.append(n)
    for n in B:
        add(n)
    return out


def _local(b, v):
    r = math.radians(v["r"]); c, s = math.cos(r), math.sin(r)
    px, py = b["px"], b["py"]
    M = np.array([[c * v["sx"], -s * v["sy"], 0.0], [s * v["sx"], c * v["sy"], 0.0], [0, 0, 1.0]])
    T1 = np.array([[1, 0, px + v["x"]], [0, 1, py + v["y"]], [0, 0, 1.0]])
    T2 = np.array([[1, 0, -px], [0, 1, -py], [0, 0, 1.0]])
    return T1 @ M @ T2


def solve(S, vals, order=None, hook=None):
    """vals: 뼈→{r,x,y,sx,sy}. hook(n, Wn) → 고친 Wn (physics). 돌려줌 뼈→3x3 world."""
    B = S["bones"]
    Wd = {}
    for n in order or _order(S):
        b = B[n]
        P = Wd[b["parent"]] if b.get("parent") in Wd else np.eye(3)
        Wn = P @ _local(b, vals.get(n, Z))
        if hook:
            Wn = hook(n, Wn, P)
        Wd[n] = Wn
    return Wd


def _pt(Wn, x, y):
    return Wn[0, 0] * x + Wn[0, 1] * y + Wn[0, 2], Wn[1, 0] * x + Wn[1, 1] * y + Wn[1, 2]


def vals_at(S, A, t):
    sm = A.get("smooth", True) is not False
    return {bn: sample(ks, t, sm) for bn, ks in A.get("bones", {}).items()}


def simplify(times, rows, tol):
    """rows: [[r,x,y,sx,sy]...] → 고른 프레임 번호 (선형 보간 오차 ≤ tol, 회전 도·이동 px·크기 ×100)."""
    R = np.asarray(rows, float)
    sc = np.array([1.0, 1.0, 1.0, 100.0, 100.0])
    keep = {0, len(times) - 1}
    stack = [(0, len(times) - 1)]
    T = np.asarray(times, float)
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        u = (T[a + 1:b] - T[a]) / max(1e-9, T[b] - T[a])
        lin = R[a] + (R[b] - R[a]) * u[:, None]
        err = (np.abs(R[a + 1:b] - lin) * sc).max(1)
        k = int(np.argmax(err))
        if err[k] > tol:
            m = a + 1 + k
            keep.add(m); stack += [(a, m), (m, b)]
    return sorted(keep)


def _keys_from(times, rows, tol=0.2):
    idx = simplify(times, rows, tol)
    return [{"t": round(times[i], 4), **{c: round(float(rows[i][j]), 3 if c in ("r", "x", "y") else 4) for j, c in enumerate(CH)}, "c": "linear"}
            for i in idx]


def _is_loop(name, A):
    n = name.lower()
    if any(w in n for w in ("idle", "move", "walk", "run", "loop", "fly", "wait", "stand", "breath")):
        return True
    return False


def roles(S):
    """뼈 → main | physics | ik | ik_target | ik_target_off."""
    H = S.get("human") or {}
    R = {n: "main" for n in S["bones"]}
    carry = {p["bone"] for p in S.get("parts", [])}
    for ph in H.get("physics", []):
        if ph["bone"] in R:
            b = S["bones"][ph["bone"]]
            R[ph["bone"]] = "physics" if (ph["bone"] in carry and not b.get("chain")) else "physics_link"
    for p in S.get("parts", []):   # 12-03: 딱딱한 소품(한 뼈, 안 휨)
        if p.get("prop") and R.get(p["bone"]) == "main" and all(q.get("prop") for q in S["parts"] if q["bone"] == p["bone"]):
            R[p["bone"]] = "prop"
    for k in H.get("ik", []):
        if k["target"] in R:
            R[k["target"]] = "ik_target" if k["mix"] else "ik_target_off"
        if k["mix"]:
            for bn in k["bones"] + [k["end"]]:
                if bn in R:
                    R[bn] = "ik"
    return R


def role_tag(S, n, R=None):
    R = R or roles(S)
    r = R.get(n, "main")
    return {"main": " [main]", "physics": f" [physics root: optional gentle sway keys only, rotation within ±{ROOT_SWAY:.0f} deg]",
            "physics_link": " [physics: do not key]", "ik": " [ik: planted leg, do not key]",
            "ik_target": " [ik target of a planted foot: key x,y only to lift/step]",
            "ik_target_off": " [unused ik target: ignore]",
            "prop": " [rigid prop: never bends; moves with its parent hand; key only small turns in the grip, no squash]"}.get(r, "")


def bend_range(k):
    """아래 뼈 회전 r 의 허용 범위 (쉬는 쪽으로 0~150도 굽힘)."""
    b0 = k["rest_bend"]
    s = k["bend"]
    if s > 0:
        return (-3.0 - b0, 150.0 - b0)
    return (-150.0 - b0, 3.0 - b0)


def post_anim(S, name, run=None, log=print):
    """apply 뒤 애니 하나를 사람 애니메이터 규칙으로 (구운 키 표시는 A['auto'])."""
    H = S.get("human")
    A = S["anims"].get(name)
    if not H or not A or not anim_on():
        return []
    B = S["bones"]
    R = roles(S)
    notes = []
    src = {bn: copy.deepcopy(ks) for bn, ks in A["bones"].items() if bn in B}
    A["src"] = src
    # ① 부속·IK 다리 뼈 키 버림
    drop = [bn for bn in list(A["bones"]) if R.get(bn) in ("physics_link", "ik", "ik_target_off")]
    for bn in drop:
        A["bones"].pop(bn, None)
    if drop:
        notes.append(f"부속 마디·IK 뼈 키 {len(drop)}개 버림")
    sway = 0
    for bn in [b for b in A["bones"] if R.get(b) == "physics"]:   # 부속 뿌리: 회전만, ±ROOT_SWAY
        for q in A["bones"][bn]:
            r0 = q["r"]
            q.update(r=round(min(ROOT_SWAY, max(-ROOT_SWAY, r0)), 3), x=0.0, y=0.0, sx=1.0, sy=1.0)
            sway += abs(r0 - q["r"]) > 1e-6
        A["src"][bn] = copy.deepcopy(A["bones"][bn])
    if sway:
        notes.append(f"부속 뿌리 살랑임 키 {sway}개 ±{ROOT_SWAY:.0f}도로 자름")
    squash = 0
    for bn in [b for b in A["bones"] if R.get(b) == "prop"]:   # 12-03: 딱딱한 소품은 찌그러지지 않게 (sx = sy, 0.8~1.25)
        for q in A["bones"][bn]:
            u = min(1.25, max(0.8, (q["sx"] + q["sy"]) / 2))
            if abs(q["sx"] - u) > 1e-6 or abs(q["sy"] - u) > 1e-6:
                q["sx"] = q["sy"] = round(u, 4); squash += 1
    if squash:
        notes.append(f"소품 찌그러짐 키 {squash}개 고르게")
    # ② 팔꿈치·무릎 굽힘 한계 (FK 로 움직이는 팔다리)
    clamped = 0
    for k in H.get("ik", []):
        if k["mix"] and k.get("planted"):
            continue
        lo, hi = bend_range(k)
        if k.get("straight", abs(k.get("rest_bend", 90)) < 8):
            ks = A["bones"].get(k["bones"][1], [])
            big = max(ks, key=lambda q: abs(q["r"]), default=None)
            if big and abs(big["r"]) > 3:
                b0 = k["rest_bend"]
                lo, hi = (-3.0 - b0, 150.0 - b0) if big["r"] + b0 > 0 else (-150.0 - b0, 3.0 - b0)
        for q in A["bones"].get(k["bones"][1], []):
            v = min(hi, max(lo, q["r"]))
            if abs(v - q["r"]) > 1e-6:
                q["r"] = round(v, 3); clamped += 1
    if clamped:
        notes.append(f"굽힘 한계로 키 {clamped}개 자름")
    dur = float(A["dur"])
    nF = max(2, int(round(dur * FPS)))
    times = [round(i / FPS, 4) for i in range(nF + 1)]
    order = _order(S)
    auto = {}
    # ③ 땅 고정 다리 IK 굽기
    legs = [k for k in H.get("ik", []) if k["mix"] and k["target"] in B and all(b in B for b in k["bones"] + [k["end"]])]
    if legs:
        rows = {bn: [] for k in legs for bn in k["bones"] + [k["end"]]}
        for t in times:
            v = vals_at(S, A, t)
            for k in legs:
                up, lo_, en, tg = k["bones"][0], k["bones"][1], k["end"], k["target"]
                for bn in (up, lo_, en):
                    v[bn] = dict(Z)
                Wd = solve(S, v, order)
                bu, bl, be, bt = B[up], B[lo_], B[en], B[tg]
                # 스파인 IK(apply2)처럼 위 뼈의 부모 공간에서 푼다 (부모가 찌그러져도 같은 답)
                Pw = Wd[bu["parent"]] if bu.get("parent") in Wd else np.eye(3)
                Tw = np.array(_pt(Wd[tg], bt["px"], bt["py"]) + (1.0,))
                Tl = (np.linalg.inv(Pw) @ Tw)[:2]
                pu = np.array([bu["px"], bu["py"]]); v1 = np.array([bl["px"], bl["py"]]) - pu; v2 = np.array([be["px"], be["py"]]) - np.array([bl["px"], bl["py"]])
                l1 = float(np.hypot(*v1)); l2 = float(np.hypot(*v2))
                D = Tl - pu
                d = float(np.clip(np.hypot(*D), abs(l1 - l2) + 1e-3, (l1 + l2) * 0.99995))
                b0 = _wrap(_ang(v2) - _ang(v1))
                sgn = 1 if b0 >= 0 else -1
                cg = (d * d - l1 * l1 - l2 * l2) / (2 * l1 * l2)
                g = sgn * math.acos(max(-1.0, min(1.0, cg)))
                r2 = _wrap(g - b0)
                c2, s2 = math.cos(r2), math.sin(r2)
                uvec = v1 + np.array([c2 * v2[0] - s2 * v2[1], s2 * v2[0] + c2 * v2[1]])
                r1 = _wrap(_ang(D) - _ang(uvec))
                ru, rl = math.degrees(r1), math.degrees(r2)
                v[up] = dict(Z, r=ru)
                v[lo_] = dict(Z, r=rl)
                Wd = solve(S, v, order)
                fa = _ang(Wd[en][:2, 0]); ta = _ang(Wd[tg][:2, 0])
                re_ = math.degrees(_wrap(ta - fa))
                v[en] = dict(Z, r=re_)
                for bn, vv in ((up, ru), (lo_, rl), (en, re_)):
                    rows[bn].append([vv, 0, 0, 1, 1])
        for bn, rr in rows.items():
            if len(rr) == len(times):
                if _is_loop(name, A):
                    rr[-1] = list(rr[0])
                A["bones"][bn] = _keys_from(times, rr, 0.15)
                auto[bn] = "ik"
        notes.append(f"다리 IK 굽기 {len(legs)}")
    # ④ physics 굽기 (Spine 4.2 PhysicsConstraint.update 회전만 그대로)
    phys = [ph for ph in H.get("physics", []) if ph["bone"] in B]
    if phys:
        geo = phys_geometry(S, run)
        P = {ph["bone"]: ph for ph in phys}
        loop = _is_loop(name, A)
        cycles = 3 if loop else 1
        step = 1.0 / 60
        nS = max(2, int(round(dur * 60)))
        st = {n: dict(off=0.0, vel=0.0, cx=0.0, cy=0.0, tx=0.0, ty=0.0, reset=True, rem=0.0, last=0.0) for n in P}
        rec = {n: [] for n in P}
        clock = [0.0]

        dloc = {}

        def hook(n, Wn, Wp):
            ph = P.get(n)
            if not ph:
                return Wn
            s = st[n]
            b = B[n]
            d0, ln = geo.get(n, ((1.0, 0.0), 20.0))
            wx, wy = _pt(Wn, b["px"], b["py"])
            T = clock[0]
            o = max(T - s["last"], 0.0); s["rem"] += o; s["last"] = T
            lim = ph.get("limit", 5000.0) * o
            if s["reset"]:
                s["reset"] = False
            else:
                f = s["rem"]
                vx = Wn[0, 0] * d0[0] + Wn[0, 1] * d0[1]; vy = Wn[1, 0] * d0[0] + Wn[1, 1] * d0[1]
                p = math.atan2(vy, vx)
                C = min(lim, max(-lim, s["cx"] - wx)); Sy = min(lim, max(-lim, s["cy"] - wy))
                I = math.atan2(Sy + s["ty"], C + s["tx"]) - p - s["off"]
                s["off"] += _wrap(I) * ph["inertia"]
                if f >= step - 1e-9:
                    w = ph["damping"] ** (60 * step)
                    mi = step / ph["mass"]
                    while True:
                        f -= step
                        s["vel"] -= (s["off"] * ph["strength"]) * mi
                        s["off"] += s["vel"] * step
                        s["vel"] *= w
                        if f < step - 1e-9:
                            break
                s["rem"] = f
            s["cx"], s["cy"] = wx, wy
            a = s["off"]
            c, sn = math.cos(a), math.sin(a)
            Rm = np.array([[c, -sn, wx - c * wx + sn * wy], [sn, c, wy - sn * wx - c * wy], [0, 0, 1.0]])
            # 미리보기 키(부모 공간 회전)로 옮김: 뼈 축이 같은 world 방향을 가리키는 부모 공간 각도 차
            ew = Wn[:2, :2] @ np.array(d0)
            Pi = np.linalg.inv(Wp[:2, :2])
            dloc[n] = _wrap(_ang(Pi @ (Rm[:2, :2] @ ew)) - _ang(Pi @ ew))
            Wn = Rm @ Wn
            s["tx"] = ln * (Wn[0, 0] * d0[0] + Wn[0, 1] * d0[1]); s["ty"] = ln * (Wn[1, 0] * d0[0] + Wn[1, 1] * d0[1])
            return Wn
        for cyc in range(cycles):
            for j in range(nS + (1 if cyc == cycles - 1 else 0)):
                t = min(dur, j * step)
                clock[0] = cyc * dur + j * step
                Wsim = solve(S, vals_at(S, A, t), order, hook)
                if cyc == cycles - 1 and j % 2 == 0 and isinstance(DEBUG, dict):
                    DEBUG.setdefault(name, []).append({n: _pt(Wsim[n], B[n]["px"], B[n]["py"]) for n in P})
                if cyc == cycles - 1 and j % 2 == 0:
                    for n in P:
                        rec[n].append(math.degrees(dloc.get(n, st[n]["off"])))
        for n in P:
            rr = rec[n][:len(times)]
            while len(rr) < len(times):
                rr.append(rr[-1])
            if loop and len(rr) > 1:   # 이음: 처음·끝 차이를 고르게 나눔
                e = rr[-1] - rr[0]
                rr = [x - e * i / (len(rr) - 1) for i, x in enumerate(rr)]
            amp = max(abs(x) for x in rr)
            base = A["bones"].get(n)
            if amp < 0.05 and not base:
                continue
            sm = A.get("smooth", True) is not False
            A["bones"][n] = _keys_from(times, [[x + (sample(base, t, sm)["r"] if base else 0.0), 0, 0, 1, 1] for x, t in zip(rr, times)], 0.25)
            auto[n] = "physics"
        notes.append(f"physics 굽기 {len(auto) - sum(1 for v in auto.values() if v == 'ik')}뼈")
    # ⑤ 팔이 얼굴 앞을 지나는데 그리는 순서가 머리 뒤 → 그 프레임만 앞으로
    if run is not None:
        try:
            fx = face_overlap(S, name, run, fix=True)
            if fx.get("fixed"):
                notes.append(f"팔 그리는 순서 키 {fx['fixed']}구간")
        except Exception as e:
            notes.append(f"얼굴 겹침 검사 실패 {e!r}"[:120])
    A["auto"] = auto
    log(f"  사람 애니 규칙({name}): " + "; ".join(notes))
    return notes


_GEO = {}
DEBUG = None   # 시험용: dict 면 physics 흉내의 world pivot 을 애니별로 남김


def phys_geometry(S, run):
    """뼈 → (쉬는 자세 방향 단위벡터(그림 좌표), 길이) — 선 본(line_bones)과 같은 규칙이라 내보낸 physics 와 같은 지레."""
    import line_bones
    key = (str(run), tuple(sorted((n, b.get("parent"), b["px"], b["py"]) for n, b in S["bones"].items())))
    if key in _GEO:
        return _GEO[key]
    bones = [dict(b) for b in S["bones"].values()]
    shapes = line_bones.bone_shapes(bones, (Path(run) / "parts") if run else None, S.get("parts"), prefer=prefer_child(S))
    out = {}
    for n, (th, L) in shapes.items():
        if L > 0:
            out[n] = ((math.cos(math.radians(th)), math.sin(math.radians(th))), float(L))
    _GEO[key] = out
    return out


def prefer_child(S):
    """선 본 방향: IK 위 뼈 → 아래 뼈, 아래 뼈 → 끝 뼈 (스파인 IK 는 아래 뼈 끝을 목표에 맞춤)."""
    pc = {}
    for k in (S.get("human") or {}).get("ik", []):
        pc[k["bones"][0]] = k["bones"][1]
        pc[k["bones"][1]] = k["end"]
    return pc


# ───────────────────────── 팔-얼굴 겹침 ─────────────────────────
def _part_pts(run, p, step=3):
    from PIL import Image
    f = Path(run) / "parts" / f"{p['name']}.png"
    if not f.exists():
        return None
    al = np.asarray(Image.open(f).convert("RGBA"))[..., 3]
    ys, xs = np.nonzero(al[::step, ::step] > 128)
    if not len(xs):
        return None
    sx = p["w"] / al.shape[1]; sy = p["h"] / al.shape[0]
    return np.c_[p["x"] + (xs * step + 0.5) * sx, p["y"] + (ys * step + 0.5) * sy]


def face_overlap(S, name, run, fix=False, thr=0.12, A=None, by_name=False):
    """프레임마다 팔(팔 뼈·그 자손에 붙은 파츠)이 얼굴(head/face 파츠)을 덮는 비율. thr 넘는 프레임 수.
    fix: 팔이 머리보다 뒤에 그려지는 프레임은 draw 키로 머리 앞에."""
    A = A or S["anims"][name]
    B = S["bones"]
    face = [p for p in S["parts"] if FACE_RE.search(p["name"].lower())]
    if not face:
        return {"frames": 0, "total": 0, "na": True}
    arm_roots = set()
    for k in ([] if by_name else (S.get("human") or {}).get("ik", [])):
        if k["kind"] == "arm":
            arm_roots.add(k["bones"][0])
    if not arm_roots:   # 옛 리그: 이름으로
        for n in B:
            if re.search(r"(^|_)arm", n) and not re.search(r"(^|_)arm", B[n].get("parent") or ""):
                arm_roots.add(n)
    arms = [p for p in S["parts"] if any(_desc(B, p["bone"], r) for r in arm_roots)]
    if not arms:
        return {"frames": 0, "total": 0, "na": True}
    pts = {p["name"]: _part_pts(run, p) for p in face + arms}
    order = _order(S)
    rank = {p["name"]: i for i, p in enumerate(S["parts"])}
    nF = max(2, int(round(A["dur"] * FPS)))
    G = 4
    W_, H_ = 4000, 4000
    bad, behind = [], []
    rest_ov = None   # 11-30: 쉬는 자세(0프레임)에서 이미 겹친 몫은 뺌 — 큐웬 파츠는 가려진 곳까지 채워져 팔이 몸·얼굴 뒤에 원래 겹쳐 있음
    for i in range(nF):
        t = i / FPS
        Wd = solve(S, vals_at(S, A, t), order)

        def cells(plist):
            s = set()
            for p in plist:
                P = pts.get(p["name"])
                if P is None:
                    continue
                M = Wd[p["bone"]]
                X = M[0, 0] * P[:, 0] + M[0, 1] * P[:, 1] + M[0, 2]; Y = M[1, 0] * P[:, 0] + M[1, 1] * P[:, 1] + M[1, 2]
                s.update(zip((X // G).astype(int).tolist(), (Y // G).astype(int).tolist()))
            return s
        fc = cells(face); ac = cells(arms)
        if not fc:
            continue
        ov = len(fc & ac) / len(fc)
        if rest_ov is None:
            rest_ov = ov
        if ov > rest_ov + thr:
            bad.append(i)
            draw_rank = dict(rank)
            for d in A.get("draw") or []:
                if d["t"] <= t + 1e-6:
                    draw_rank = dict(rank) if not d.get("move") else {**rank, **{n: rank[n] + m for n, m in d["move"].items() if n in rank}}
            if min(draw_rank[p["name"]] for p in arms) < max(draw_rank[p["name"]] for p in face):
                behind.append(i)
    res = {"frames": len(bad), "total": nF, "behind": len(behind)}
    if fix and behind and not A.get("draw"):
        top = max(rank[p["name"]] for p in face)
        spans, cur = [], None
        for i in behind:
            if cur and i <= cur[1] + 2:
                cur[1] = i
            else:
                cur = [i, i]; spans.append(cur)
        draw = []
        for a, b in spans:
            mv = {p["name"]: top - rank[p["name"]] + 1 for p in arms if rank[p["name"]] <= top}
            draw.append({"t": round(max(0, a - 1) / FPS, 4), "move": mv})
            draw.append({"t": round(min(nF, b + 2) / FPS, 4), "move": {}})
        A["draw"] = draw
        res["fixed"] = len(spans)
    return res


# ───────────────────────── 내보내기: ik·physics 제약 ─────────────────────────
def _setup_world(sj):
    """스파인 JSON 셋업 자세 world (y 위): 뼈 → (x, y, 회전 도)."""
    W = {}
    for b in sj["bones"]:
        p = b.get("parent")
        if p:
            px, py, pr = W[p]
            c, s = math.cos(math.radians(pr)), math.sin(math.radians(pr))
            x, y = b.get("x", 0.0), b.get("y", 0.0)
            W[b["name"]] = (px + c * x - s * y, py + s * x + c * y, pr + b.get("rotation", 0.0))
        else:
            W[b["name"]] = (b.get("x", 0.0), b.get("y", 0.0), b.get("rotation", 0.0))
    return W


_BEZ = {"smooth": (0.0, 1.0), "in": (0.0, 0.0), "out": (1.0, 1.0)}


def _rot_timeline(ks, smooth=True):
    """페이지 키(r 시계 방향) → 스파인 rotate 타임라인 (rig_template sparseTL 과 같은 베지어)."""
    ks = sorted(ks, key=lambda k: k["t"])
    out = []
    for i, k in enumerate(ks):
        o = {"time": round(k["t"], 4), "value": round(-k["r"], 4)}
        if i < len(ks) - 1:
            b = ks[i + 1]; dt = b["t"] - k["t"]; a_, b_ = -k["r"], -b["r"]
            c = k.get("c") if k.get("c") in _EASE else ("smooth" if smooth else "linear")
            if abs(a_ - b_) < 1e-6 or c == "step":
                o["curve"] = "stepped"
            elif c != "linear":
                y1, y2 = _BEZ[c]
                o["curve"] = [round(k["t"] + dt / 3, 4), round(a_ + (b_ - a_) * y1, 4), round(k["t"] + 2 * dt / 3, 4), round(a_ + (b_ - a_) * y2, 4)]
        out.append(o)
    return out


def export(sj, S, log=print):
    """선 본으로 바꾼 skeleton_anim.json 에 ik·physics 제약을 넣고, 제약이 대신하는 구운 키는 뺀다."""
    H = S.get("human")
    if not H or not rig_on():
        return sj
    names = {b["name"]: b for b in sj.get("bones", [])}
    Wd = _setup_world(sj)
    ik, strip_rot, no_rot = [], set(), set()
    for i, k in enumerate(H.get("ik", [])):
        up, lo = k["bones"]
        if not all(n in names for n in (up, lo, k["target"])):
            continue
        P, C = Wd[up], Wd[lo]
        L2 = names[lo].get("length", 0.0)
        E = (C[0] + L2 * math.cos(math.radians(C[2])), C[1] + L2 * math.sin(math.radians(C[2])))
        cross = (C[0] - P[0]) * (E[1] - C[1]) - (C[1] - P[1]) * (E[0] - C[0])
        ik.append({"name": k["name"], "order": len(ik), "bones": [up, lo], "target": k["target"],
                   "bendPositive": bool(cross >= 0), "mix": float(k["mix"])})
        if k["mix"]:
            strip_rot.update([up, lo])
            if k["end"] in names:
                no_rot.add(k["end"])
    mode = phys_export()
    phys = []
    if mode != "bake":
        for ph in H.get("physics", []):
            n = ph["bone"]
            if n not in names or not names[n].get("length"):
                continue
            phys.append({"name": f"phys_{n}", "order": len(ik) + len(phys), "bone": n, "rotate": 1,
                         "inertia": ph["inertia"], "strength": ph["strength"], "damping": ph["damping"], "mass": ph["mass"],
                         **({"limit": ph["limit"]} if ph.get("limit") else {})})
            strip_rot.add(n)
    if ik:
        sj["ik"] = ik
    if phys:
        sj["physics"] = phys
    for n in no_rot:   # 발이 땅과 평평하게: 부모 회전을 안 받음 → 셋업 회전을 world 각도로 (셋업 모습 그대로)
        names[n]["inherit"] = "noRotationOrReflection"
        names[n]["rotation"] = round(Wd[n][2], 6)
        strip_rot.add(n)
    gone = 0
    for an, A in (sj.get("animations") or {}).items():
        auto = ((S.get("anims") or {}).get(an) or {}).get("auto") or {}
        for bn in list((A.get("bones") or {}).keys()):
            if bn in strip_rot and (bn in auto or bn in no_rot or bn in {x for k in ik if k["mix"] for x in k["bones"]}):
                T = A["bones"][bn]
                if "rotate" in T:
                    del T["rotate"]; gone += 1
                src = (((S.get("anims") or {}).get(an) or {}).get("src") or {}).get(bn)
                if src and auto.get(bn) == "physics" and any(abs(k["r"]) > 1e-4 for k in src):   # 뿌리 살랑임 키는 남김(physics 가 그 위에)
                    T["rotate"] = _rot_timeline(src, ((S.get("anims") or {}).get(an) or {}).get("smooth", True) is not False)
                if not T:
                    del A["bones"][bn]
    log(f"사람 리그 내보내기: IK {len(ik)}(켬 {sum(1 for k in ik if k['mix'])}), physics {len(phys)}"
        + (" (구운 키로 내보냄)" if mode == "bake" else "") + f", 제약이 대신해 뺀 회전 타임라인 {gone}")
    return sj


# ───────────────────────── 검사 숫자 ─────────────────────────
def limbs_for_metrics(S):
    """지금 리그의 팔다리 사슬(관절 목록). 새 리그는 human.limbs, 옛 리그는 이름·사슬로 찾음."""
    H = S.get("human")
    B = S["bones"]
    if H and H.get("limbs"):
        return [[L["upper"], L["lower"], L["end"]] for L in H["limbs"] if all(x in B for x in (L["upper"], L["lower"], L["end"]))]
    kids = _kids(B)
    out = []
    on = {}
    for p in S["parts"]:
        on.setdefault(p["bone"], []).append(p["name"])
    for p in S["parts"]:
        if not LIMB_RE.search(p["name"].lower()):
            continue
        ch = _chain_list(B, kids, p["bone"], p["name"])
        if len(ch) == 1:   # 사슬 표시 없는 외줄(파츠 없는 자식 뼈)
            while True:
                nx = [c for c in kids.get(ch[-1], []) if not on.get(c) and not B[c].get("chain")]
                if len(nx) != 1:
                    break
                ch.append(nx[0])
        if len(ch) >= 3:
            out.append(ch)
    seen = {x for c in out for x in c}

    def lb(n):
        return n in B and any(LIMB_RE.search(q.lower()) for q in on.get(n, []))
    for n in B:
        if n in seen or not lb(n) or lb(B[n].get("parent")):
            continue
        ch = [n]
        while True:
            nx = [c for c in kids.get(ch[-1], []) if lb(c)]
            if len(nx) != 1:
                break
            ch.append(nx[0])
        if len(ch) == 2 and kids.get(ch[-1]):
            ch.append(max(kids[ch[-1]], key=lambda c: (B[c]["px"] - B[ch[-1]]["px"]) ** 2 + (B[c]["py"] - B[ch[-1]]["py"]) ** 2))
        if len(ch) >= 3:
            out.append(ch)
    return out


def joint_violations(S, name, A=None):
    """프레임마다 팔다리 관절 굽힘이 쉬는 쪽 반대로 3도 넘게 꺾이거나 150도 넘으면 위반. 쉬는 자세가 곧으면(4도 안)
    애니 안에서 두 쪽으로 다 꺾이는 것(적은 쪽 프레임)을 위반. 돌려줌 (위반 프레임 수, 전체 프레임 수, 관절 수)."""
    A = A or S["anims"][name]
    B = S["bones"]
    chains = limbs_for_metrics(S)
    order = _order(S)
    nF = max(2, int(round(A["dur"] * FPS)))
    rest = solve(S, {}, order)

    def pts(Wd, ch):
        return [np.array(_pt(Wd[c], B[c]["px"], B[c]["py"])) for c in ch]
    joints = []
    for ch in chains:
        P = pts(rest, ch)
        for j in range(1, len(ch) - 1):
            b0 = math.degrees(_wrap(_ang(P[j + 1] - P[j]) - _ang(P[j] - P[j - 1])))
            joints.append((ch, j, b0))
    bad = set()
    signs = {}
    for i in range(nF):
        Wd = solve(S, vals_at(S, A, i / FPS), order)
        cache = {}
        for ch, j, b0 in joints:
            key = tuple(ch)
            if key not in cache:
                cache[key] = pts(Wd, ch)
            P = cache[key]
            b = math.degrees(_wrap(_ang(P[j + 1] - P[j]) - _ang(P[j] - P[j - 1])))
            if abs(b0) >= 8:   # post_anim 의 '곧은 팔다리' 기준과 같게
                s = 1 if b0 > 0 else -1
                if s * b < -3 or abs(b) > 150:
                    bad.add(i)
            else:
                if abs(b) > 150:
                    bad.add(i)
                if abs(b) > 3:
                    signs.setdefault((key, j), {1: [], -1: []})[1 if b > 0 else -1].append(i)
    for d in signs.values():
        minority = d[1] if len(d[1]) < len(d[-1]) else d[-1]
        bad.update(minority)
    return len(bad), nF, len(joints)
