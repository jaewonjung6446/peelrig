"""파츠별 메시 프로필 (2026-11-17 사용자 "완성된 파츠 이미지를 분석해서 메시 가중치를 클로드가 조정, 망토랑 팔다리가 다르듯").

옵션만 (기본 끔): SPINE_MESH_AI=1 이면 mesh_skin.build 가 이 파일의 build 를 씀. 실패하면 지금 늘어나는 메시로.
 1) ask(run): 오퍼스(claude -p --model opus, 그림은 Read 도구)가 parts_sheet·뼈 그림(mesh_ai_ref.png)·원본을 보고 파츠마다
    프로필 rigid / limb / core / soft 와 배수(blend·stiff·density·max_bones·soft_len)·매달린 파츠(anchor)를 고름 → run/mesh_profile.json.
    클로드는 고르기·숫자만, 메시·가중치 계산은 아래 코드.
 2) build(run): 늘어나는 메시(mesh_skin.build_stretch)와 같은 '자리마다 하나인 마당'에 파츠별 매개변수를 넣음:
    κ_Q = stiff_Q · 흐림(부풀린 마스크_Q, 0.6·R_Q), R_Q = clamp(k·두께, rmin, rmax) 프로필마다.
    맞닿은 쌍 띠 반지름 = 덜 뻣뻣한(stiff 작은) 쪽 R → 늘어남은 무른 파츠가 떠안음.
    rigid: 제 정점은 제 뼈 100%(고무처럼 안 휨), 마당에서도 빠져 이웃을 끌지 않음(v1 은 크게 끌었다가 쥔 손·팔이 휘어 뺌). 메시는 hull 만.
    soft(망토·치마·머리카락·꼬리·끈): 매달린 뼈(부모 뼈)→제 뼈로 파츠 전체 길이에 걸쳐 부드럽게 넘어감
      (피벗에서 먼 정도 d, 몫 a=1-smoothstep(d/(soft_len·L))), 띠 밖도 이 그라데이션, 정점 고르게 촘촘히, 마당 마스크는 0.5R 깎아
      이음선 50% 자리를 천 쪽으로. 뒤집힘 막기: 실제 애니(없으면 뼈마다 ±15도) 15fps 에서 띠 식보다 뒤집힌 삼각형이 FOLD_TOL 넘게
      많으면 soft_len 을 0.7·0.5·0.35 배로 줄이고, 그래도 안 되면 띠 식(soft→limb). 결과 mesh.json ai.fold_guard.
    limb·core: 지금 늘어나는 메시와 같은 띠 식(core 는 조금 더 뻣뻣).
    정점마다 최종 뼈 몫을 계산해 lam=1·kap={그 뼈의 대표 파츠: 몫} 으로 접어 저장 → rig_template.html meshW·mesh_skin.weights_stretch 가
    고치지 않고도 똑같이 읽음 (대신 페이지에서 파츠의 뼈를 바꾸면 그 몫은 만들 때 뼈 기준 그대로).
"""
import hashlib, json, math, os, re, shutil, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mesh_skin as ms

VER = "ai9"
MODEL = os.environ.get("SPINE_MESH_AI_MODEL") or os.environ.get("SPINE_LLM") or __import__("settings").CLAUDE_MODEL

# 프로필 기본값 (팀 스파인 통계 근거, 아래 TEAM 참고)
PROFILES = {
    #  R=clamp(k·두께,rmin,rmax) 띠 반지름 / gain κ 배수 / shift κ 마스크 부풀림(+)·깎음(-) ×R (경계 50% 자리를 이웃 쪽으로 옮김, 가파르게는 안 함)
    #  density 정점 배수 / max_bones 정점당 뼈 / soft_len 그라데이션 길이 몫
    "rigid": dict(k=0.25, rmin=4.0, rmax=20.0, gain=0.0, shift=0.0, density=1.0, max_bones=1, soft_len=0.0),   # 안 휨·안 끎(v1 은 이웃을 끌어 손·팔이 휨)
    "limb":  dict(k=0.35, rmin=6.0, rmax=36.0, gain=1.0, shift=0.0, density=1.0, max_bones=3, soft_len=0.0),
    "core":  dict(k=0.35, rmin=6.0, rmax=40.0, gain=1.0, shift=0.0, density=1.0, max_bones=4, soft_len=0.0),
    "soft":  dict(k=0.45, rmin=8.0, rmax=48.0, gain=1.0, shift=0.0, density=1.0, max_bones=3, soft_len=0.9),   # 깎기(-0.5)는 뒤집힘 늘려 뺌
}
RANGES = {"blend": (0.5, 2.0), "stiff": (0.5, 2.0), "density": (0.5, 2.0), "max_bones": (1, 4), "soft_len": (0.3, 1.0)}
SOFT_ROWS = 8          # soft 파츠: 길이 방향 줄 수(정점 간격 = 길이/줄, 12~28px)


def enabled():
    return os.environ.get("SPINE_MESH_AI", "0") not in ("0", "", "false")


def log_(*a):
    print(*a, flush=True)


# ───────────── 클로드에게 보일 그림 ─────────────
def ref_image(run, S, lay):
    """원본 위에 파츠 윤곽·이름, 뼈(부모→자식 선, 피벗 점)를 그린 그림 (뼈 그림 rig_bones.png 가 없어도 됨)."""
    src = Image.open(run / "source.png").convert("RGBA")
    W, H = src.size
    s = 2 if max(W, H) < 900 else 1
    bg = Image.new("RGBA", src.size, (255, 255, 255, 255)); bg.alpha_composite(src)
    im = bg.convert("RGB").resize((W * s, H * s), Image.LANCZOS)
    im = Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), 0.35)
    d = ImageDraw.Draw(im)
    try:
        font = __import__("settings").font(13 * s, bold=True)
    except Exception:
        font = ImageFont.load_default()
    rng = np.random.RandomState(3)
    for m in lay:
        a = np.array(Image.open(run / "parts" / f"{m['name']}.png").convert("RGBA").resize((m["w"], m["h"])))[..., 3] > 128
        cs, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col = tuple(int(c) for c in rng.randint(30, 220, 3))
        for c in cs:
            pts = [((x + m["x"]) * s, (y + m["y"]) * s) for x, y in c.reshape(-1, 2)]
            if len(pts) > 2:
                d.line(pts + [pts[0]], fill=col, width=2)
        ys, xs = np.nonzero(a)
        if len(xs):
            cx, cy = (xs.mean() + m["x"]) * s, (ys.mean() + m["y"]) * s
            d.text((cx, cy), m["name"], font=font, fill=col, anchor="mm", stroke_width=2, stroke_fill=(255, 255, 255))
    B = S["bones"]
    for b in B.values():
        if b.get("parent") and b["parent"] in B:
            q = B[b["parent"]]
            d.line([(q["px"] * s, q["py"] * s), (b["px"] * s, b["py"] * s)], fill=(255, 0, 160), width=3)
    for b in B.values():
        x, y = b["px"] * s, b["py"] * s
        d.ellipse((x - 5 * s, y - 5 * s, x + 5 * s, y + 5 * s), fill=(255, 0, 160), outline=(0, 0, 0))
        d.text((x + 7 * s, y - 7 * s), b["name"], font=font, fill=(160, 0, 100))
    out = run / "mesh_ai_ref.png"
    im.save(out)
    return out, s


PROMPT = """You are a senior Spine 2D rigger choosing how each finished part should DEFORM as a weighted mesh.
Subject: {subject}.
Read these images with the Read tool:
- {sheet}  (each finished part alone)
- {ref}    (original, {scale}x size, with every part outlined + named, bones in magenta: line parent->child, dot = pivot)
- {source} (original, transparent background)
Parts (name: bone <- parent bone | box x,y,w,h | thickness px | touching parts | max rotation of its bone in the animations):
{parts}

Pick ONE profile per part (the code computes the mesh and weights; you only choose):
- "rigid": hard things that must never bend like rubber: weapons, staffs, shields, tools, books, held props, hats/helmets, armor
  plates, horns, eyes/pupils/mouth pieces, gems, wheels. The part keeps 100% of its own bone; the softer neighbour stretches instead.
- "limb": arms, forearms, hands, legs, thighs, shins, feet, fingers, necks: skin bends only in a narrow band around the joint.
- "core": head, face, torso, chest, pelvis, main body mass: medium band, slightly stiffer than limbs.
- "soft": cloth and hair that sway: capes, cloaks, skirts, robes, coat tails, sashes, ribbons, scarves, sleeves that hang,
  hair locks/ponytails/back hair, tails, floppy ears, tassels, tentacles, leaves. Weights fade smoothly along the whole length from
  the part it hangs from (anchor) to its own bone, so rotating its bone curves it like cloth instead of turning a stiff plate.
Optional multipliers (omit = 1): "blend" 0.5-2 (width of the bending band), "stiff" 0.5-2, "density" 0.5-2 (mesh vertices),
"max_bones" 1-4 (bones per vertex), "soft_len" 0.3-1 (soft only: fraction of the length over which it fades; 1 = whole length).
For soft parts give "anchor": the part it hangs from (must be a part name), or null to use the parent bone.
If a soft part is long and would look better with extra chain bones (e.g. a cape that should wave in 2-3 segments), say so in
"chain_suggest" (it is only recorded, the skeleton is not changed now).
Answer with 2-4 short Korean lines and ONE ```json block:
{{"parts":{{"<part>":{{"profile":"soft","why":"짧은 한국어","anchor":"body","soft_len":0.9}}, ...}},
  "chain_suggest":[{{"part":"cape","bones":3,"why":"짧은 한국어"}}]}}
Every part listed above must appear exactly once."""


def _anim_rot(S):
    out = {}
    for A in (S.get("anims") or {}).values():
        for b, ks in (A.get("bones") or {}).items():
            for k in ks:
                out[b] = max(out.get(b, 0.0), abs(float(k.get("r", 0) or 0)))
    return out


def _parts_text(run, S, lay, info):
    rot = _anim_rot(S)
    B = S["bones"]
    lines = []
    for p in S["parts"]:
        if p["name"] not in info:
            continue
        m = info[p["name"]]
        b = B.get(p["bone"], {})
        lines.append(f"- {p['name']} ({p.get('ko', '')}): {p['bone']} <- {b.get('parent')} | box {m['x']},{m['y']},{m['w']},{m['h']} | "
                     f"thick {m['thick']:.0f} | touches {', '.join(m['touch']) or '-'} | rot {rot.get(p['bone'], 0):.0f} deg")
    return "\n".join(lines)


def _sig_parts(run, S, names):
    h = hashlib.md5(ms._md5s(run, set(names)).encode())
    h.update(json.dumps(sorted((p["name"], p["bone"]) for p in S["parts"] if p["name"] in names)).encode())
    return h.hexdigest()


def ask(run, S, lay, info, force=False, log=log_):
    """오퍼스가 파츠별 프로필을 고름 → run/mesh_profile.json (파츠·뼈가 같으면 다시 안 물음)."""
    names = [m["name"] for m in lay]
    sig = _sig_parts(run, S, names)
    pf = run / "mesh_profile.json"
    if pf.exists() and not force:
        try:
            old = json.loads(pf.read_text(encoding="utf-8"))
            if old.get("sig") == sig or os.environ.get("SPINE_MESH_AI_KEEP") == "1":
                return old
        except Exception:
            pass
    ref, scale = ref_image(run, S, lay)
    subject = "2D character"
    try:
        subject = json.loads((run / "plan.json").read_text(encoding="utf-8")).get("subject") or subject
    except Exception:
        pass
    pr = PROMPT.format(subject=subject, sheet=run / "parts_sheet.png", ref=ref, scale=scale, source=run / "source.png",
                       parts=_parts_text(run, S, lay, info))
    log("오퍼스가 파츠별 메시 프로필 고르는 중")
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    cmd = [shutil.which("claude") or "claude", "-p", pr, "--model", MODEL, "--allowedTools", "Read", "--output-format", "text"]
    r = subprocess.run(cmd, cwd=str(run), capture_output=True, text=True, encoding="utf-8", timeout=900, env=env)
    txt = r.stdout or ""
    (run / "opus_mesh_profile.txt").write_text(txt + "\n\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    blocks = re.findall(r"```json\s*(.*?)```", txt, re.S)
    raw = blocks[-1] if blocks else txt[txt.find("{"): txt.rfind("}") + 1]
    try:
        js = json.loads(raw)
    except Exception:
        js = json.loads(re.sub(r",\s*([}\]])", r"\1", raw))
    res = {"sig": sig, "model": MODEL, "parts": js.get("parts") or {}, "chain_suggest": js.get("chain_suggest") or [],
           "note": txt[:txt.find("```")].strip()[:600] if "```" in txt else ""}
    pf.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def resolve(prof, names):
    """프로필 JSON → 파츠별 매개변수 (범위 밖 숫자는 자름, 모르는 파츠는 limb)."""
    out = {}
    for n in names:
        q = (prof.get("parts") or {}).get(n) or {}
        kind = q.get("profile") if q.get("profile") in PROFILES else "limb"
        P = dict(PROFILES[kind]); P["profile"] = kind

        def num(key, lo, hi, d=1.0):
            try:
                return min(hi, max(lo, float(q.get(key, d))))
            except Exception:
                return d
        bl = num("blend", *RANGES["blend"])
        P["k"] *= bl; P["rmax"] *= bl; P["rmin"] *= min(1.0, bl) if bl < 1 else 1.0
        sf_ = num("stiff", *RANGES["stiff"])
        if kind == "rigid":
            P["gain"] *= sf_
        else:   # 뻣뻣함 = 경계를 이웃 쪽으로 (1.3 → +0.3R), κ 를 곱하면 경계가 가팔라져 팔다리가 꺾임(시험 v1)
            P["shift"] += sf_ - 1.0
        P["stiff"] = P["gain"] + P["shift"]   # 띠 반지름을 누가 떠안나 정할 때만
        P["density"] *= num("density", *RANGES["density"])
        P["max_bones"] = int(round(num("max_bones", *RANGES["max_bones"], d=P["max_bones"])))
        if kind == "soft":
            P["soft_len"] = num("soft_len", *RANGES["soft_len"], d=P["soft_len"])
            P["anchor"] = q.get("anchor") if q.get("anchor") in names and q.get("anchor") != n else None
        if kind == "rigid":
            P["max_bones"] = 1
        out[n] = P
    return out


# ───────────── 메시·가중치 ─────────────
def _load(run, lay, Wc, Hc):
    al, sdf, msk, thick = {}, {}, {}, {}
    for m in lay:
        im = Image.open(run / "parts" / f"{m['name']}.png").convert("RGBA")
        if im.size != (m["w"], m["h"]):
            im = im.resize((m["w"], m["h"]), Image.LANCZOS)
        a = np.array(im)[..., 3]; al[m["name"]] = a
        c = np.zeros((Hc, Wc), np.uint8)
        x0, y0 = m["x"], m["y"]
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(Wc, x0 + m["w"]), min(Hc, y0 + m["h"])
        if xb > xa and yb > ya:
            c[ya:yb, xa:xb] = a[ya - y0:yb - y0, xa - x0:xb - x0] > 128
        msk[m["name"]] = c
        sdf[m["name"]] = (cv2.distanceTransform((1 - c).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform(c, cv2.DIST_L2, 5)).astype(np.float32)
        thick[m["name"]] = float(cv2.distanceTransform(np.pad((a > 8).astype(np.uint8), 1), cv2.DIST_L2, 5).max()) * 2
    return al, sdf, msk, thick


def _pairs(names, sdf):
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            cm = (sdf[a] <= 2) & (sdf[b] <= 2) & ((np.abs(sdf[a]) <= 3) | (np.abs(sdf[b]) <= 3))
            if int(cm.sum()) >= 10:
                out.append((a, b))
    return out


def _anchor_bone(S, P, prm, bone_of, rep):
    """soft 파츠가 매달린 뼈: 고른 anchor 파츠의 뼈, 없으면 부모 뼈(파츠 없는 뼈면 위로)."""
    a = prm.get("anchor")
    if a and bone_of.get(a) and bone_of[a] != bone_of[P] and bone_of[a] in rep:
        return bone_of[a]
    b = S["bones"].get(bone_of[P], {}).get("parent")
    while b and b not in rep:
        b = S["bones"].get(b, {}).get("parent")
    return b


RIGID_HULL = 24      # rigid hull 목표 점 수 (팀 rigid 정점 중앙값 20)
LOOSE_ALL = os.environ.get("SPINE_MESH_AI_LOOSE", "1") == "1"   # 모든 파츠 hull 을 성기게(알파는 안 잃음, 투명 여백만 더 감쌈) — 정점 13~41% 줄고 틈은 비슷, 끄기 =0


def _poly_loose(alpha, w, h):
    """rigid 용 성긴 hull: 알파를 한 픽셀도 안 잃고(투명 여백은 더 감싸도 됨) 점 RIGID_HULL 안팎. 한 뼈 100% 라 모양 오차가 없음."""
    a = (alpha > 8).astype(np.uint8)
    if not a.any():
        return None, 0.0
    best = None
    for dil in (3, 6, 10, 16):
        m = cv2.dilate(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1)))
        n, _ = cv2.connectedComponents(m); r = 5
        while n > 2 and r < 60:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
            n, _ = cv2.connectedComponents(m); r *= 2
        if n > 2:
            m = np.zeros_like(a); cv2.fillConvexPoly(m, cv2.convexHull(cv2.findNonZero(a)), 1)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)
        for eps in (24.0, 18.0, 14.0, 10.0, 8.0, 6.0, 4.0, 3.0, 2.0):
            q = cv2.approxPolyDP(c, eps, True).reshape(-1, 2).astype(np.float64)
            if len(q) < 3:
                continue
            pm = np.zeros_like(a); cv2.fillPoly(pm, [np.round(q).astype(np.int32)], 1)
            if (a & (1 - pm)).any():
                continue
            if best is None or len(q) < len(best):
                best = q
            break
        if best is not None and len(best) <= RIGID_HULL:
            break
    if best is None:
        return ms._poly_cover(alpha, w, h)
    poly = best
    cx, cy = poly.mean(0)
    d = poly - [cx, cy]; nrm = np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    poly = poly + 0.5 + 0.5 * d / nrm
    poly[:, 0] = poly[:, 0].clip(0, w); poly[:, 1] = poly[:, 1].clip(0, h)
    if ms._area(poly) < 0:
        poly = poly[::-1]
    return poly, 0.0


def _prune(w, k, wmin=0.004):
    """정점 하나의 {뼈: 몫}: (k+1)번째 몫을 모두에서 빼고 다시 나눔 (mesh_skin._prune 과 같은 생각, 이웃 정점끼리 이어짐)."""
    vs = sorted(w.values(), reverse=True)
    t = max(wmin, vs[k] if len(vs) > k else 0.0)
    w = {b: x - t for b, x in w.items() if x - t > 0}
    s = sum(w.values())
    return {b: x / s for b, x in w.items()} if s > 0 else {}


# 11-17 밤 틈 고침(사용자 "메시 AI 는 있어야 해" → 메시 AI 의 틈을 고침):
#  시험 그림 틈의 ~80% 는 딱딱한 소품(지팡이·책·모자)이 제 뼈로 움직이며 그 밑 레이어의 안 그려진 곳을 드러낸 것.
#  늘어나는 메시는 소품을 휘어 가렸고(국수 지팡이), 여기선 소품은 그대로 두고 '소품 밑에 가려진 아래 레이어 자리'가 소품을 따라감(carry):
#  소품 Q 불투명 자리 안쪽 깊이 d 에서 c = smoothstep(d / min(CARRY_R, 그 근처 최대 깊이)) 만큼 소품 뼈 몫 → 윤곽(쉬는 자세에 보이는 곳)은 0.
#  자리마다 하나인 마당 원칙(같은 자리 레이어는 같이 움직임)을 소품 밑으로 넓힌 것. 위(앞) 레이어·딱딱한 파츠는 안 건드림. 끄기 SPINE_MESH_AI_CARRY=0.
CARRY = os.environ.get("SPINE_MESH_AI_CARRY", "0") not in ("0", "", "false")   # 11-18 기본 끔: fix1~3 모두 합격 못 함. 켜려면 =1 (+ _CARRY_MODE=glue _CARRY_R=40 _CARRY_GUARD=1 이 fix3)
CARRY_R = float(os.environ.get("SPINE_MESH_AI_CARRY_R", "24"))   # in: 따라감이 1 이 되는 깊이(px) 상한 / glue: 윤곽 밖으로 0 이 되는 거리
CARRY_MODE = os.environ.get("SPINE_MESH_AI_CARRY_MODE", "glue")    # in = 소품 안쪽 띠(윤곽 0) / glue = 소품 밑 전부 1, 윤곽 밖 CARRY_R 에서 0
CARRY_GUARD = os.environ.get("SPINE_MESH_AI_CARRY_GUARD", "0") not in ("0", "", "false")   # fix3: carry 로 뒤집힘이 늘면 몫 줄임
CARRY_A = 200          # 이 알파 이상이 '밑을 가리는' 불투명 자리
CARRY_HB = 10.0        # 따라감 띠 정점 간격(px)


def _carry_maps(names, prm, al, lay_by, bone_of, order, Wc, Hc):
    """딱딱한 파츠마다 캔버스 위 따라감 c(x) (0~1). 돌려주기 {파츠: c}."""
    out = {}
    for P in names:
        if prm[P]["profile"] != "rigid":
            continue
        m = lay_by[P]; a = al[P]
        O = np.zeros((Hc, Wc), np.uint8)
        x0, y0 = m["x"], m["y"]; h, w = a.shape
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(Wc, x0 + w), min(Hc, y0 + h)
        if xb <= xa or yb <= ya:
            continue
        O[ya:yb, xa:xb] = a[ya - y0:yb - y0, xa - x0:xb - x0] >= CARRY_A
        if not O.any():
            continue
        if CARRY_MODE == "glue":
            do = cv2.distanceTransform((1 - O).astype(np.uint8), cv2.DIST_L2, 5)
            out[P] = np.where(O > 0, 1.0, 1 - ms._ss(do / CARRY_R)).astype(np.float32)
            continue
        d = cv2.distanceTransform(O, cv2.DIST_L2, 5)
        r = int(math.ceil(CARRY_R))
        loc = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))   # 근처 최대 깊이 (가는 자루는 가운데 줄에서 1)
        den = np.maximum(1.5, np.minimum(CARRY_R, 0.999 * loc))
        out[P] = (ms._ss(d / den) * (O > 0)).astype(np.float32)
    return out


FOLD_TOL = 2          # soft 그라데이션: 띠 식보다 뒤집힌 삼각형-프레임이 이만큼까지만 많아도 됨
GUARD_FPS = 15        # 뒤집힘 재기 프레임 (애니 없으면 뼈마다 ±15도)


def _frames(S):
    """뒤집힘 재기용 뼈 행렬들: 애니 15fps, 애니가 없으면 뼈마다 ±15도."""
    import seam_fill as sf
    out = []
    an = dict(S.get("anims") or {}) or sf.probe_anims(S, 15)
    for A in an.values():
        n = max(2, int(round(float(A.get("dur", 1)) * GUARD_FPS)))
        for i in range(n):
            out.append(sf.solve(S, A, i / GUARD_FPS))
    return out


def _flips(wl, V, T, frames, P):
    """정점 몫 wl 로 프레임마다 뒤집힌 삼각형 수 합."""
    if not frames or not len(T):
        return 0
    bs = sorted({b for w in wl for b in w})
    if not bs:
        return 0
    Wm = np.zeros((len(V), len(bs)))
    bi = {b: i for i, b in enumerate(bs)}
    for i, w in enumerate(wl):
        for b, x in w.items():
            Wm[i, bi[b]] = x
    cr = lambda X: (X[T[:, 1], 0] - X[T[:, 0], 0]) * (X[T[:, 2], 1] - X[T[:, 0], 1]) - (X[T[:, 1], 1] - X[T[:, 0], 1]) * (X[T[:, 2], 0] - X[T[:, 0], 0])
    s0 = np.sign(cr(V))
    tot = 0
    for W in frames:
        M = np.array([W[b] for b in bs])          # (B,6) a b c d e f
        Xx = (Wm * (M[:, 0][None] * V[:, :1] + M[:, 2][None] * V[:, 1:2] + M[:, 4][None])).sum(1)
        Xy = (Wm * (M[:, 1][None] * V[:, :1] + M[:, 3][None] * V[:, 1:2] + M[:, 5][None])).sum(1)
        tot += int((np.sign(cr(np.stack([Xx, Xy], 1))) * s0 < 0).sum())
    return tot


def build(run, force=False, log=log_, prof=None):
    run = Path(run)
    S = json.loads((run / "rig_project.json").read_text(encoding="utf-8"))
    lay = [m for m in json.loads((run / "layout.json").read_text(encoding="utf-8"))
           if m.get("kind") != "shadow" and (run / "parts" / f"{m['name']}.png").exists()]
    pb = {p["name"]: p["bone"] for p in S["parts"] if p.get("bone") in S["bones"]}
    lay = [m for m in lay if m["name"] in pb]
    names = [m["name"] for m in lay]
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    Wc, Hc = plan.get("size") or Image.open(run / "source.png").size
    Wc, Hc = int(Wc), int(Hc)
    al, sdf, msk, thick = _load(run, lay, Wc, Hc)
    pairs = _pairs(names, sdf)
    touch = {n: [] for n in names}
    for a, b in pairs:
        touch[a].append(b); touch[b].append(a)
    info = {m["name"]: {**m, "thick": thick[m["name"]], "touch": touch[m["name"]]} for m in lay}
    if prof is None:
        prof = ask(run, S, lay, info, force=False, log=log)
    prm = resolve(prof, names)
    sig = ms._md5s(run, set(names)) + VER + hashlib.md5(json.dumps([prm, sorted(pb.items()), S.get("anims") or {}, [CARRY, CARRY_R, CARRY_MODE, CARRY_GUARD]], sort_keys=True).encode()).hexdigest()[:10]
    out = run / "mesh.json"
    if out.exists() and not force:
        try:
            old = json.loads(out.read_text(encoding="utf-8"))
            if old.get("sig") == sig:
                return old
        except Exception:
            pass
    bone_of = {n: pb[n] for n in names}
    rep = {}                                   # 뼈 → 대표 파츠 이름 (kap 열쇠)
    for n in names:
        rep.setdefault(bone_of[n], n)
    bones = sorted(rep)
    bi = {b: i for i, b in enumerate(bones)}
    Rp = {n: min(prm[n]["rmax"], max(prm[n]["rmin"], prm[n]["k"] * thick[n])) for n in names}
    st = {n: prm[n]["stiff"] for n in names}
    # 띠 λ: 맞닿은 쌍마다, 덜 뻣뻣한 쪽 R (늘어남은 무른 파츠가 떠안음; 같으면 작은 R)
    lam = np.zeros((Hc, Wc), np.float32)
    pairR = {}
    for a, b in pairs:
        if abs(st[a] - st[b]) < 1e-6:
            R = min(Rp[a], Rp[b])
        else:
            R = Rp[a] if st[a] < st[b] else Rp[b]
        pairR[(a, b)] = R
        if prm[a]["gain"] <= 0 or prm[b]["gain"] <= 0:   # rigid 낀 쌍은 섞지 않음
            continue
        np.maximum(lam, 1 - ms._ss((np.maximum(np.abs(sdf[a]), np.abs(sdf[b])) - R) / R), out=lam)
    lam = cv2.GaussianBlur(lam, (0, 0), ms.ST_LBLUR)
    # κ: 뻣뻣함 배수 × 흐린(부풀린) 마스크, 뼈마다 최대
    KB = np.zeros((len(bones), Hc, Wc), np.float32)
    for n in names:
        if prm[n]["gain"] <= 0:   # rigid: 마당에 안 넣음 → 이웃은 이 파츠가 없는 것처럼 (제 뼈만), 이 파츠도 제 뼈 100%
            continue
        mk_ = msk[n]
        dil = prm[n]["shift"] * Rp[n]
        if dil < 0:
            dil = -min(-dil, 0.25 * thick[n])
        r_ = int(round(abs(dil)))
        if r_ > 0:
            se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1))
            mk2 = cv2.dilate(mk_, se) if dil > 0 else cv2.erode(mk_, se)
            mk_ = mk2 if mk2.any() else mk_
        k = cv2.GaussianBlur(mk_.astype(np.float32), (0, 0), ms.ST_KSIG * Rp[n]) * prm[n]["gain"]
        np.maximum(KB[bi[bone_of[n]]], k, out=KB[bi[bone_of[n]]])
    meshes, nv, nh, kinds, guards = {}, [], [], {}, {}
    order = {p["name"]: i for i, p in enumerate(S["parts"])}          # 그리기 순서 (뒤→앞)
    lay_by = {m["name"]: m for m in lay}
    CM = _carry_maps(names, prm, al, lay_by, bone_of, order, Wc, Hc) if CARRY else {}
    carry_log = {}
    frames = _frames(S)
    for m in lay:
        P = m["name"]; a = al[P]; h, w = a.shape; x0, y0 = m["x"], m["y"]; pr = prm[P]; kind = pr["profile"]
        poly, lost = _poly_loose(a, w, h) if (kind == "rigid" or LOOSE_ALL) else ms._poly_cover(a, w, h)
        if poly is None:
            continue
        ya, yb, xa, xb = max(0, y0), min(Hc, y0 + h), max(0, x0), min(Wc, x0 + w)
        own = bi[bone_of[P]]
        anc = _anchor_bone(S, P, pr, bone_of, rep) if kind == "soft" else None
        if kind == "soft" and anc is None:
            kind = "limb"
        piv = S["bones"][bone_of[P]]
        if kind == "rigid":
            H, I, T = ms._triangulate(poly, np.zeros((0, 2)))       # 한 뼈 100% → 테두리만으로 충분
        else:
            act = np.zeros((h, w), bool)
            if kind == "soft":
                act[:] = a > 8
                ys_, xs_ = np.nonzero(a > 128)
                dd = np.hypot(xs_ + x0 - piv["px"], ys_ + y0 - piv["py"]) if len(xs_) else np.array([0.0])
                Lsoft = float(dd.max() - dd.min()) if len(dd) else max(w, h)
                hb = max(12.0, min(28.0, Lsoft / SOFT_ROWS)) / pr["density"]
                s = hb
            else:
                if yb > ya and xb > xa:
                    kc = KB[:, ya:yb, xa:xb]
                    fo = lam[ya:yb, xa:xb] * (1 - kc[own] / (kc.sum(0) + 1e-6))
                    act[ya - y0:yb - y0, xa - x0:xb - x0] = (fo > ms.ST_FOLO) & (fo < 0.98)
                act &= a > 8
                Rl = [R for (A, B), R in pairR.items() if P in (A, B)]
                hb = max(ms.ST_HB[0], min(ms.ST_HB[1], ms.ST_HB[2] * float(np.median(Rl)))) / pr["density"] if (Rl and act.any()) else None
                s = max(14.0, max(w, h) / 4.5, min(w, h) / 2.5) / pr["density"]
            if hb:   # hull 변을 띠(또는 soft 전체) 근처에서 촘촘히
                k_ = int(2 * hb) | 1
                actd = cv2.dilate(act.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_, k_))) > 0
                newp, n_ = [], len(poly)
                for i in range(n_):
                    p0, p1 = poly[i], poly[(i + 1) % n_]; newp.append(p0)
                    kk = int(float(np.linalg.norm(p1 - p0)) // hb)
                    for j in range(1, kk + 1):
                        q = p0 + (p1 - p0) * j / (kk + 1)
                        if kind == "soft" or actd[min(h - 1, int(q[1])), min(w - 1, int(q[0]))]:   # soft 는 몫이 어디서나 바뀌어 긴 변이 실처럼 늘어남 → 다 나눔
                            newp.append(q)
                poly = np.array(newp)
            carriers = [R for R in CM if order[R] > order[P] and bone_of[R] != bone_of[P]]
            zone = np.zeros((h, w), bool)
            if carriers and yb > ya and xb > xa:   # 앞 딱딱한 파츠 밑 따라감 띠 (0.01~0.99)
                cz = np.max([CM[R][ya:yb, xa:xb] for R in carriers], 0)
                zone[ya - y0:yb - y0, xa - x0:xb - x0] = (cz > 0.01) & (cz < 0.99)
                zone &= a > 8
            inner = ms._graded(a > 8, act, hb, s, poly)
            if zone.any():
                hbz = CARRY_HB / pr["density"]
                zd = cv2.dilate(zone.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * hbz) | 1, int(2 * hbz) | 1))) > 0
                newp, n_ = [], len(poly)
                for i in range(n_):    # 띠 안 hull 변을 hbz 로 더 나눔
                    p0, p1 = poly[i], poly[(i + 1) % n_]; newp.append(p0)
                    kk = int(float(np.linalg.norm(p1 - p0)) // hbz)
                    for j in range(1, kk + 1):
                        q = p0 + (p1 - p0) * j / (kk + 1)
                        if zd[min(h - 1, int(q[1])), min(w - 1, int(q[0]))]:
                            newp.append(q)
                poly = np.array(newp)
                iz = ms._graded(a > 8, zone, hbz, max(s, hbz), poly)
                if len(iz):
                    zdist = cv2.distanceTransform((~zone).astype(np.uint8), cv2.DIST_L2, 5)
                    iz = iz[zdist[np.clip(iz[:, 1].astype(int), 0, h - 1), np.clip(iz[:, 0].astype(int), 0, w - 1)] <= hbz]
                if len(inner):
                    inner = inner[ms._inside(inner, poly) & (ms._seg_dist(inner, poly) > 0.3 * hbz)] if len(inner) else inner
                if len(inner) and len(iz):
                    from scipy.spatial import cKDTree
                    dmin, _ = cKDTree(iz).query(inner)
                    inner = inner[dmin >= 0.7 * hbz]
                inner = np.concatenate([inner.reshape(-1, 2), iz.reshape(-1, 2)], 0)
            H, I, T = ms._triangulate(poly, inner)
        Vc = np.concatenate([H, I.reshape(-1, 2)], 0) + [x0, y0]
        lv = ms._samp(lam, Vc[:, 0], Vc[:, 1])
        Kv = np.stack([ms._samp(KB[i], Vc[:, 0], Vc[:, 1]) for i in range(len(bones))], 0)   # (B, N)
        def vw(av):
            """정점마다 {뼈: 몫}. av = soft 매달린 뼈 몫 (None 이면 띠 식만)."""
            res_ = []
            for i in range(len(Vc)):
                wsd = {}
                if kind != "rigid":
                    base = {bones[own]: 1.0}
                    if av is not None:
                        base = {bones[own]: 1 - av[i]}
                        base[anc] = base.get(anc, 0) + av[i]
                    tot = float(Kv[:, i].sum())
                    if lv[i] > 0.003 and tot > 1e-6:
                        for j in np.nonzero(Kv[:, i] > 0.003)[0]:
                            wsd[bones[j]] = wsd.get(bones[j], 0) + lv[i] * float(Kv[j, i]) / tot
                        for b_, x in base.items():
                            wsd[b_] = wsd.get(b_, 0) + (1 - lv[i]) * x
                    else:
                        wsd = base
                    wsd = _prune(wsd, pr["max_bones"])
                res_.append(wsd)
            return res_
        guard = None
        if kind == "soft":   # 천: 길이 전체 그라데이션, 실제 애니 프레임에서 삼각형이 뒤집히면 그라데이션을 줄임(→ 끝내 안 되면 띠 식)
            dv = np.hypot(Vc[:, 0] - piv["px"], Vc[:, 1] - piv["py"])
            d0 = float(dd.min()) if len(dd) else 0.0
            ref = _flips(vw(None), Vc, T, frames, P)
            guard = {"ref": ref, "tried": []}
            pick = None
            for f in (pr["soft_len"], pr["soft_len"] * 0.7, pr["soft_len"] * 0.5, pr["soft_len"] * 0.35):
                av = 1 - ms._ss((dv - d0) / max(1.0, f * Lsoft))      # 매달린 뼈 몫
                wl = vw(av)
                fl = _flips(wl, Vc, T, frames, P)
                guard["tried"].append([round(f, 3), fl])
                if fl <= ref + FOLD_TOL:
                    pick = wl; guard["soft_len"] = round(f, 3); break
            if pick is None:
                pick = vw(None); guard["soft_len"] = 0; kind = "soft→limb"
            wl = pick
        else:
            wl = vw(None)
        if kind != "rigid":
            carriers = [R for R in CM if order[R] > order[P] and bone_of[R] != bone_of[P]]
            if carriers:   # 앞 딱딱한 파츠 밑에 가려진 정점은 그 파츠 뼈를 따라감 (보이는 윤곽은 0)
                cv = np.stack([ms._samp(CM[R], Vc[:, 0], Vc[:, 1]) for R in carriers], 0)
                def carried(sc):
                    out_, nc_ = list(wl), 0
                    for i in range(len(Vc)):
                        j = int(np.argmax(cv[:, i])); c = float(cv[j, i]) * sc
                        if c <= 0.003:
                            continue
                        bR = bone_of[carriers[j]]
                        w_ = {b_: x * (1 - c) for b_, x in (wl[i] or {bones[own]: 1.0}).items()}
                        w_[bR] = w_.get(bR, 0) + c
                        out_[i] = _prune(w_, min(4, pr["max_bones"] + 1)); nc_ += 1
                    return out_, nc_
                if CARRY_GUARD:   # fix3: carry 로 뒤집힘이 늘면 몫을 줄이고, 끝내 늘면 이 파츠는 carry 안 함
                    ref_c = _flips(wl, Vc, T, frames, P); tried = []; pick = None
                    for sc in (1.0, 0.6, 0.35, 0.2):
                        w2, nc = carried(sc); fl = _flips(w2, Vc, T, frames, P); tried.append([sc, fl])
                        if fl <= ref_c + FOLD_TOL:
                            pick = (w2, nc, sc); break
                    if pick:
                        wl = pick[0]
                    carry_log[P] = {"by": carriers, "verts": pick[1] if pick else 0, "scale": pick[2] if pick else 0, "ref": ref_c, "tried": tried}
                else:
                    wl, nc = carried(1.0)
                    carry_log[P] = {"by": carriers, "verts": nc}
        lamo, kapo = [], []
        for wsd in wl:
            if not wsd or wsd.get(bones[own], 0) > 0.9995:
                lamo.append(0); kapo.append({}); continue
            kap = {}
            for b_, x in wsd.items():
                if x >= 5e-5:
                    kap[P if b_ == bones[own] else rep[b_]] = round(float(x), 4)
            lamo.append(1); kapo.append(kap)
        if guard:
            guards[P] = guard
        meshes[P] = {"v": [[round(float(x), 2), round(float(y), 2)] for x, y in Vc], "t": T.ravel().tolist(), "hull": len(H),
                     "lam": lamo, "kap": kapo, "thick": round(thick[P], 1), "lost": round(lost, 5), "profile": kind}
        nv.append(len(Vc)); nh.append(len(H)); kinds[P] = kind
    res = {"sig": sig, "mode": "stretch", "ai": {"ver": VER, "profiles": kinds, "params": prm, "fold_guard": guards, "carry": carry_log, "chain_suggest": prof.get("chain_suggest", [])},
           "parts": meshes, "pairs": [[a, b, round(R, 1)] for (a, b), R in pairR.items()],
           "stats": {"parts": len(meshes), "verts_med": float(np.median(nv)) if nv else 0, "verts_max": int(max(nv or [0])),
                     "hull_med": float(np.median(nh)) if nh else 0, "verts_sum": int(sum(nv)),
                     "tris": int(sum(len(x["t"]) // 3 for x in meshes.values())), "pairs": len(pairs)}}
    out.write_text(json.dumps(res, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    log(f"AI 프로필 메시: 파츠 {len(meshes)}개 ({', '.join(f'{k} {sum(1 for v in kinds.values() if v == k)}' for k in PROFILES)}), "
        f"정점 합 {res['stats']['verts_sum']}·중앙값 {res['stats']['verts_med']}")
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = build(sys.argv[1], force="--force" in sys.argv)
    print(json.dumps(r["stats"], ensure_ascii=False), json.dumps(r["ai"]["profiles"], ensure_ascii=False))
