"""Animation helpers for the rig page (trimmed for qwen-spine-rig).

Kept from the original natural-language spine workflow: the headless rig page driver (Page), the base project builder,
the Claude animation-key writer (anim_edit + apply) and the render / Spine 4.2 JSON export (render).
The original cut / brief / phone-delivery entry points are not part of this repository.

리깅 페이지(rig.html)를 헤드리스 크롬으로 그려 웹과 똑같은 프레임·GIF·영상·Spine 4.2 JSON 을 만든다.
"""
import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import settings  # noqa: E402

FF = settings.FFMPEG
LLM = os.environ.get("SPINE_LLM") or settings.CLAUDE_MODEL
ANIM_MODEL = os.environ.get("SPINE_ANIM_MODEL", LLM)


QUIET = False


def log(*a):
    if not QUIET:
        print("[spine_auto]", time.strftime("%H:%M:%S"), *a, flush=True)
    settings.RUNS.mkdir(parents=True, exist_ok=True)
    with open(settings.RUNS / "auto.log", "a", encoding="utf-8") as f:
        f.write(time.strftime("%m-%d %H:%M:%S ") + " ".join(map(str, a)) + "\n")


def ask(prompt, model, cwd, tag, tools="Read"):
    """claude -p 로 묻고 마지막 ```json 블록을 돌려준다."""
    log(f"{model} 에게 묻는 중 ({tag})")
    # 11-23 긴 프롬프트(기존 run 애니 고치기)가 명령 줄 길이(WinError 206)를 넘어 표준 입력으로 넘김
    cmd = [shutil.which("claude") or "claude", "-p", "--model", model, "--output-format", "text"]
    if tools:
        cmd += ["--allowedTools", tools]
    r = subprocess.run(cmd, cwd=str(cwd), input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=1800)
    txt = r.stdout or ""
    (Path(cwd) / f"ask_{tag}.txt").write_text(prompt[-3000:] + "\n\n=====\n" + txt + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    blocks = re.findall(r"```json\s*(.*?)```", txt, re.S)
    raw = blocks[-1] if blocks else txt[txt.find("{"): txt.rfind("}") + 1]
    try:
        return json.loads(raw)
    except Exception as e:
        try:   # 모델이 흔히 남기는 끝 쉼표·주석은 걷어 내고 한 번 더 (11-16 계획 단계에서 끝 쉼표로 실패)
            return json.loads(re.sub(r",(\s*[}\]])", r"\1", re.sub(r"^\s*//.*$", "", raw, flags=re.M)))
        except Exception:
            pass
        raise SystemExit(f"실패: {model} 답에서 JSON 을 못 읽었어요 ({e}) {txt[:400]}")


# ───────────────────────── 브라우저 (리깅 페이지 그대로) ─────────────────────────
class Page:
    def __init__(self, run, size=720):
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        self.b = self.pw.chromium.launch(channel=settings.get("PLAYWRIGHT_CHANNEL", "chrome") or None, headless=True)  # "" = bundled chromium
        self.pg = self.b.new_page(viewport={"width": size, "height": size})
        self.errs = []
        self.pg.on("pageerror", lambda e: self.errs.append(str(e)))
        self.pg.goto((run / "rig.html").as_uri())
        for _ in range(60):
            if self.pg.evaluate("Object.values(IM).every(i => i.complete) && Object.keys(ALPHA).length === D.parts.length && (typeof SIM === 'undefined' || Object.values(SIM).every(i => i.complete))"):
                break
            time.sleep(0.1)
        if self.errs:
            raise SystemExit("실패: 리깅 페이지 오류 " + self.errs[0])

    def ev(self, js):
        return self.pg.evaluate(js)

    def close(self):
        self.b.close(); self.pw.stop()


def base_project(run, base=None):
    if base:
        return json.loads(Path(base).read_text(encoding="utf-8"))
    pj = run / "rig_project.json"
    if pj.exists():
        return json.loads(pj.read_text(encoding="utf-8"))
    import rig_page
    rig_page.build(run)
    p = Page(run)
    s = p.ev("JSON.parse(JSON.stringify(S))")   # 처음 상태: 파츠 계획의 뼈 + 기본 대기·공격 (rig_template fresh)
    p.close()
    return s


# ───────────────────────── ③ 리깅·애니 ─────────────────────────
ANIM_PROMPT = """You are a senior Spine 2D animator (stage 3 of 3). An image is already cut into parts (joints chosen by a planner) and a rigger
placed the bones below on the finished parts; animate on this skeleton (change bones only if the user asks or a pivot is clearly wrong).
Subject: {subject}. Art style: {style}. (It may be a character, creature, animal, plant, vehicle, machine, object or a scene.)
Make the changes the user asked for, with motion that suits THIS subject (a tree sways in wind, a car's wheels spin and body
bounces, a cat breathes and flicks its tail, a robot moves stiffly, a flag waves...).

Look at the character with the Read tool: {source} ({W}x{H} px, transparent background) and {grid}
(same image on white with a coordinate grid; grid labels are ORIGINAL pixel coords).
{sheet}
COORDINATES (important): image pixels, x to the right, y DOWN. A bone's pivot (px,py) is its joint at rest.
Animation keys per bone: {{"t": seconds, "r": degrees (positive = CLOCKWISE on screen), "x","y": offset in px
(y positive = DOWN, so moving up is negative y), "sx","sy": scale (1 = rest)}}. All values are relative to the rest pose
and children inherit their parent's motion (FK). Between keys: smoothstep if "smooth": true, else linear (unless the key has "c").
TIMING (measured from the studio's Spine files): the game runs at 30 fps and every artist key sits on a frame. Write every "t" as
whole frames / 30 (0, 0.0333, 0.0667, 0.1 ...; main poses often on multiples of 5 frames); durations too (3.33 s = 100 frames).
The code snaps keys to the nearest frame.
CURVES: a key may carry "c" = the curve from this key to the next one: "smooth" (ease in-out; default when "smooth": true),
"out" (fast start then decelerate: strikes after contact, recoils, overshoot, settling), "in" (slow start then accelerate: the
wind-up rushing into a strike, falling), "linear" (constant speed: spins, drifts), "step" (hold then jump: blinks, snaps, impact
freeze). Mix them like an animator (a strike is "in" into contact, "step" hold, then "out"; idle breathing "smooth") -
never one curve for everything.
{deform}
Loops (Idle, Move, walk, run, fly, cast loop...): last key at t = dur must equal the key at t = 0.
KEYS LIKE A GAME ANIMATOR: only the poses that matter (game median ~4-5 keys per bone per second, typical 3-6 keys per bone in a cycle),
not every frame. To HOLD a pose (snappy stop, impact freeze, final pose) put two keys with identical values - it becomes a stepped hold.
{game}
One-shots (attack, hit, die, jump): anticipation → action → follow-through → settle.
CHAINS (hair locks, twintails, ribbons, sleeves, skirt panels, capes, tails): a chain = a root bone that carries the strand + link
bones without images (listed under "Chains" below). The strand's mesh is weighted along the links, so rotating the links BENDS it.
Animate chains like the studio's artists (key offset, no physics): each link repeats the previous link's poses 1-2 frames LATER and
its rotation grows toward the tip x1.4-2.0 per link (idle: root ~3 deg, tip 7-25 deg; attacks/hits larger). Easiest: key only the
chain ROOT bone and add to the animation "follow": {{"<chain root bone>": {{"delay": 2, "gain": 1.6}}}} (delay = frames per link,
gain = amplitude multiplier per link); the code writes every link's keys. Links you key yourself are kept as written.
Do NOT lag secondary motion by a big fraction of the animation (old habit 0.1-0.25 of dur): 1-2 frames per link.
FACE: if there are eye bones (eye_l, eye_r ...), every Idle BLINKS 1-2 times: eye bone "sy" 1 -> 0.1 in 2 frames, hold 1-2 frames
("c": "step"), back to 1 in 3 frames ("out"); brows may dip 1-2 px with it. Attack/Hit may change the expression (squint = eye sy
0.6, mouth sx/sy, brows y). If Idle has no blink the code inserts one.
SLOT KEYS (optional): "slots": {{"<part name or *>": [{{"t": 0, "a": 1, "color": "ffffff", "flash": 0, "flashColor": "ffffff", "c": "step"}}]}}
"a" = alpha 0-1 (turn a part on/off), "color" = multiply tint rrggbb, "flash" 0-1 = mix toward flashColor (hit flash), "*" = every
part. Each key states the full slot state (missing fields = a 1, color ffffff, flash 0).
DRAW ORDER KEYS (optional): "draw": [{{"t": 0.4, "move": {{"<part>": 3}}}}, {{"t": 0.9, "move": {{}}}}] - from t on (stepped), move a
part N places toward the front (+) or back (-) of the setup order; empty "move" = back to setup order. Use it when an arm, sleeve or
leg must pass in front of / behind the body in a big motion.
IMPACT (attacks/hits, measured from the studio's files):
- Squash & stretch on the body's CENTER bone (the hip/pelvis/body bone that carries the whole body) with sx/sy 0.1-0.4 away from 1,
  roughly keeping volume: crouch sx 1.15 sy 0.82, launch/stretch sx 0.85 sy 1.25, landing squash sx 1.2 sy 0.8, settle with "out".
- Anticipation: a clear opposite wind-up (crouch, pull back) over 8-25 frames; the STRIKE itself is FAST: 2-8 frames from the
  wind-up pose to contact ("in"), Apply event at contact, 2-4 frame hold ("step"), then follow-through/overshoot and a slower settle ("out").
- Hit: frame 0 -> 2 a big knockback (body/torso 10-28 deg away from the attacker + slight squash), then a DECAYING jitter of
  alternating sign every 2-3 frames (e.g. -28, -10, +12, +2, -6, +1, 0 deg), chains whipping after it, plus a COLOR FLASH:
  "slots": {{"*": [...]}} flash 0.3-0.45 (flashColor ffffff or ff4040) at frames 1-3, back to 0 by frame 5-7 (frame 0 stays the
  normal colour; a stronger white flash on a light background looks like the character fading out).
- Alpha (fade) keys only at the very END of a death/kill animation, on "*" (the whole body fades together), never in other animations.
Typical ranges: head 2-8°, torso 1-6°, upper arm 10-60°, legs 10-35° for walk, hair/cloth chain roots 3-12° (tips more), bob 2-10 px.
Look at the picture: some limbs may be hidden or missing as parts; only animate what exists. A "background" bone stays still
unless asked (parallax/sway is fine). Spinning things (wheels, fans) may use a full 360 rotation per loop.

Bones (name | parent | pivot px,py | parts on it):
{bones}
{chains}
Draw order back→front: {order}
Existing animations: {existing}
Full JSON of existing animations you may need to edit:
{anims}

User request (Korean): {req}
Rig changes requested: {rig}
Animations to make or change: {todo}
Animations to remove: {remove}
Events: an animation may carry "events": [{{"name": "Apply", "t": sec}}, {{"name": "End", "t": sec}}] - the game code listens by exact,
case-sensitive name: "Apply" = the hit/impact moment (the frame the weapon/body connects, after anticipation; game median ~58% of an Attack),
"End" = when the action is effectively over and the game may move on (game median ~80% of an Attack; recovery may continue after it).
Every Attack MUST have both. Hit and Kill get Apply at 0 and End at dur.

Answer with 1-3 short Korean lines (what you did) then ONE ```json block:
{{"bones": {{"<bone>": {{"parent": "..", "px": 0, "py": 0}}}},
 "parts": {{"<part>": {{"bone": ".."}}}},
 "order": null,
 "anims": {{"<name>": {{"dur": 1.0, "smooth": true, "bones": {{"<bone>": [{{"t": 0, "r": 0, "x": 0, "y": 0, "sx": 1, "sy": 1, "c": "smooth"}}]}},
             "follow": {{}}, "slots": {{}}, "draw": [], "events": []}}}},
 "remove": [],
 "note": "한국어 한 줄 요약"}}
"bones": only changed or NEW bones (new bones need parent, px, py). "parts": only parts whose bone changes.
"order": full back→front part list only if draw order must change, else null.
"anims": the COMPLETE content of every new or changed animation (it replaces the old one). Use only existing or newly added bones."""


# 팀 아티스트 스파인 애니에서 잰 값 (game_anims.json 이 있을 때만, 저장소엔 없음)
GAME_HINT = """Game standard (this studio's Spine files): animation names exactly Idle, Move, Attack, Hit, Kill (capitalised).
Measured from the artists' files: Idle loop median 3.33 s, gentle: rotation amplitude median ~5 deg per bone, body/hip bob ~1% of the
character height, sparse keys with many holds (stepped keys appear in 73% of files, bezier ease in 56%), 100% of keys on 30 fps
frames, mixed curve shapes, chains with 1-2 frame delay per link, blinking eyes in idles, hits with 2-frame knockback + decaying
jitter + color flash, attack strikes 2-8 frames with squash/stretch 0.1-0.4 on the center bone. {extra}"""


GAME_ANIMS = [
    {"name": "Idle", "desc": "제자리 대기 반복. 숨쉬기·작은 흔들림, 회전 폭 3~6도, 몸 위아래 키의 1% 안팎, 2~3번 부드럽게 오가는 정도. 눈이 있으면 깜빡임 1~2번, 가닥 사슬은 마디마다 1~2프레임 늦게·끝으로 갈수록 크게", "dur": 3.33},
    {"name": "Move", "desc": "이동 반복 두 걸음(걷기·뛰기·기어가기·떠다니기 등 이 대상에 맞는 이동). 처음과 끝 자세 같게", "dur": 2.0},
    {"name": "Attack", "desc": "공격 한 번: 예비 동작(웅크림·당김, 몸 중심 뼈 찌그러뜨리기 0.1~0.4) → 2~8프레임 빠른 타격(늘이기) → 타격 순간 2~4프레임 멈춤 → 천천히 제자리로. events 에 Apply(타격 순간, 길이의 55~60%쯤)·End(동작이 사실상 끝난 때, 80%쯤)", "dur": 2.0},
    {"name": "Skill", "desc": "스킬 한 번(공격과 다른 특수 동작): 힘 모으기(몸 웅크림·부위 들어올림) → 발동 → 여운 → 제자리. 이 대상 모양에 맞는 특수 동작을 고른다. events Apply(발동 순간)·End 끝", "dur": 2.0},
    {"name": "Hit", "desc": "맞았을 때 움찔: 2프레임 만에 뒤로 크게 튕겼다가(10~28도) 부호가 바뀌며 줄어드는 잔떨림(예 -28→-10→+12→+2→-6→+1도, 2~3프레임 간격)으로 제자리, 처음 2~4프레임 몸 전체 번쩍임(slots * flash). events Apply 0·End 끝", "dur": 0.93},
    {"name": "Kill", "desc": "쓰러짐(죽음) 한 번: 휘청 → 무너지거나 넘어짐 → 마지막 자세 유지(끝 키 두 개 같게). 처음으로 안 돌아옴. events Apply 0·End 끝", "dur": 2.0},
]


def game_extra():
    try:
        g = json.loads((ROOT / "game_anims.json").read_text(encoding="utf-8"))
        bits = []
        for k in ("move", "attack", "hit", "kill"):
            if k in g and g[k].get("dur"):
                x = g[k]; e = x.get("ev_Apply") if k == "attack" else None
                bits.append(f"{k.title()} ~{x['dur']:.2f}s" + (f" (rot amplitude median {x['rot_med']:.0f} deg)" if x.get("rot_med") else "") +
                            (f", Apply at ~{int(e['med_frac'] * 100)}% of it" if e else ""))
        return ("Measured medians: " + "; ".join(bits) + ".") if bits else ""
    except Exception:
        return ""


def anim_edit(run, S, req, job):
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    W, H = plan.get("size") or [0, 0]
    on = {}
    for p in S["parts"]:
        on.setdefault(p["bone"], []).append(f"{p['name']}({p.get('ko', '')}) box {p['x']},{p['y']},{p['w']}x{p['h']}")
    hr = None
    try:   # 11-24 사람 리그: 뼈마다 역할 표시(주동작·physics·IK)
        import human_rig
        hr = human_rig if (human_rig.anim_on() and S.get("human")) else None
    except Exception:
        hr = None
    RL = hr.roles(S) if hr else {}
    bones = "\n".join(f"- {b['name']} | {b.get('parent') or '-'} | {round(b['px'])},{round(b['py'])} | "
                      + ("; ".join(on.get(b["name"], [])) or (f"(chain link of {b['chain']}: no image, bends its mesh)" if b.get("chain") else "-"))
                      + (hr.role_tag(S, b["name"], RL) if hr else "")
                      for b in S["bones"].values())
    chains = []
    for p in S["parts"]:
        ch = chain_of(S, p["name"], p["bone"])
        if len(ch) > 1:
            chains.append(f"- {p['name']}: " + " -> ".join(ch))
    chains = ("Chains (root -> tip; key the root and use \"follow\", or key every link):\n" + "\n".join(chains)) if chains else "Chains: (none)"
    todo = job.get("anims") or []
    names = {a["name"] for a in todo}
    existing = {n: f"{A['dur']}s, {len(A['bones'])} bones" for n, A in S["anims"].items()}
    full = {n: ({**{k: v for k, v in A.items() if k not in ("src", "auto")}, "bones": A["src"]} if A.get("src") is not None else A)
            for n, A in S["anims"].items() if n in names}   # 11-24: 구운 키(IK·physics) 말고 LLM 이 넣은 키만 보여 줌
    sheet = f"Cut parts sheet: {run / 'parts_sheet.png'}\n" if (run / "parts_sheet.png").exists() else ""
    if not (run / "grid.png").exists():
        import numpy as np
        from PIL import Image
        sys.path.insert(0, str(ROOT))
        from spine_parts import grid_image
        grid_image(np.array(Image.open(run / "source.png").convert("RGBA")), run / "grid.png")
    meshed = False
    try:
        import mesh_skin
        meshed = mesh_skin.enabled()
    except Exception:
        pass
    deform = ("Parts are weighted meshes that stretch where touching parts meet (one shared deformation field per spot, so layers never "
              "separate, even between sibling bones); joints bend smoothly instead of opening a gap. Very large relative motion between "
              "touching parts (e.g. >30 deg far from the pivot) visibly stretches/squashes the skin there, so prefer moderate, natural angles." if meshed else
              "Parts are rigid images on their bone (no mesh deform), so keep rotations moderate where a joint would show a gap.")
    wants_game = any(a.get("name") in ("Idle", "Move", "Attack", "Hit", "Kill") for a in todo)
    game = GAME_HINT.format(extra=game_extra()) if wants_game else ""
    pr = ANIM_PROMPT.format(deform=deform, game=game, chains=chains, subject=plan.get("subject") or "2D character", style=plan.get("style") or "2D game art",
                            source=run / "source.png", grid=run / "grid.png", W=W, H=H, sheet=sheet, bones=bones,
                            order=", ".join(p["name"] for p in S["parts"]), existing=json.dumps(existing, ensure_ascii=False),
                            anims=json.dumps(full, ensure_ascii=False, separators=(",", ":"))[:30000] or "{}",
                            req=req, rig=job.get("rig") or "(none)",
                            todo=json.dumps(todo, ensure_ascii=False) if todo else "(none)",
                            remove=json.dumps(job.get("remove") or [], ensure_ascii=False))
    if hr:   # 11-24 사람 애니메이터 규칙: 사슬 따라오기 키 대신 physics·IK, 주동작 뼈만 키
        pr = re.sub(r"CHAINS \(hair locks.*?1-2 frames per link\.\n", lambda m_: hr.ANIM_RULES, pr, flags=re.S)
        pr = pr.replace("chains with 1-2 frame delay per link, ", "")
    return ask(pr, ANIM_MODEL, run, f"anim_{time.strftime('%H%M%S')}")


# ───────── 11-22 팀 아티스트 기준 (C:\tmp\spine_art_1122\REPORT.md 2~4번): 30fps 격자·곡선 섞기·사슬 따라오기·깜빡임·슬롯·그리는 순서 ─────────
FPS = 30


_CURVES = {"smooth": "smooth", "ease": "smooth", "easeinout": "smooth", "inout": "smooth", "bezier": "smooth", "sine": "smooth",
           "in": "in", "easein": "in", "accel": "in", "out": "out", "easeout": "out", "decel": "out",
           "linear": "linear", "step": "step", "stepped": "step", "hold": "step", "constant": "step"}


_EASE = {"smooth": lambda u: u * u * (3 - 2 * u), "in": lambda u: u ** 3, "out": lambda u: 1 - (1 - u) ** 3,
         "linear": lambda u: u, "step": lambda u: 0.0}


FACE_EYE = re.compile(r"(^|_)(eye|eyes|eyelid|eyelash|lash|lashes)(_|$|\d)")


def snap(t):
    """1/30초 격자 (팀 키 100% 가 프레임 위)."""
    return round(round(float(t) * FPS) / FPS, 4)


def curve_name(c):
    if not c or not isinstance(c, str):
        return None
    return _CURVES.get(re.sub(r"[^a-z]", "", c.lower()))


def dedupe(kk):
    out = {}
    for k in sorted(kk, key=lambda k: k["t"]):
        out[k["t"]] = k
    return [out[t] for t in sorted(out)]


def chain_of(S, part, bone):
    out = [bone]
    while True:
        nx = [n for n, b in S["bones"].items() if b.get("parent") == out[-1]
              and (b.get("chain") == part or part in (b.get("chain_also") or []))]   # 11-30 anim2 chain_also (없으면 예전과 같음)
        if not nx:
            return out
        out.append(nx[0])


def sample_keys(ks, t, smooth=True):
    """rig_template sample() 과 같은 값 (키마다 곡선)."""
    z = {"r": 0.0, "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}
    if not ks:
        return z
    if t <= ks[0]["t"]:
        return {c: ks[0][c] for c in z}
    if t >= ks[-1]["t"]:
        return {c: ks[-1][c] for c in z}
    i = 0
    while ks[i + 1]["t"] < t:
        i += 1
    a, b = ks[i], ks[i + 1]
    u = _EASE[a.get("c") or ("smooth" if smooth else "linear")]((t - a["t"]) / max(1e-9, b["t"] - a["t"]))
    return {c: a[c] + (b[c] - a[c]) * u for c in z}


def _is_loop(name, ks):
    n = name.lower()
    if any(w in n for w in ("idle", "move", "walk", "run", "loop", "fly", "wait", "stand", "breath")):
        return True
    return len(ks) >= 2 and all(abs(ks[0][c] - ks[-1][c]) < 1e-3 for c in ("r", "x", "y", "sx", "sy"))


def follow_chains(S, name, A, bones, dur):
    """사슬 따라오기: "follow": {뿌리 뼈: {delay 프레임, gain}} 또는 뿌리만 키가 있고 마디 키가 없는 사슬 → 마디 i 는 뿌리 회전을
    i·delay 프레임 늦게, gain^i 배로 (팀: 마디당 1~2프레임, 1.4~2.6배). 직접 넣은 마디 키는 그대로. 돌려줌 '뿌리:마디수' 목록."""
    spec = A.get("follow") or {}
    if isinstance(spec, list):
        spec = {str(x): {} for x in spec}
    smooth = A.get("smooth", True) is not False
    made = []
    for p in S["parts"]:
        ch = chain_of(S, p["name"], p["bone"])
        if len(ch) < 2:
            continue
        root = ch[0]
        sp = spec.get(root) if isinstance(spec.get(root), dict) else ({} if root in spec else None)
        rk = bones.get(root)
        if not rk or not any(abs(k["r"]) > 0.05 for k in rk):
            continue
        if sp is None and any(bones.get(c) for c in ch[1:]):
            continue   # 마디를 직접 키 넣었음
        sp = sp or {}
        try:
            delay = min(4.0, max(1.0, float(sp.get("delay", 2))))
            gain = min(2.6, max(1.0, float(sp.get("gain", 1.6))))
        except (TypeError, ValueError):
            delay, gain = 2.0, 1.6
        loop = _is_loop(name, rk)
        for i, c in enumerate(ch[1:], 1):
            if bones.get(c):
                continue
            dt = snap(i * delay / FPS)
            ts = {0.0, snap(dur)}
            src = {}
            for k in rk:
                t2 = k["t"] + dt
                if loop:
                    t2 = t2 % dur if t2 > dur + 1e-6 else t2
                elif t2 > dur + 1e-6:
                    continue
                t2 = snap(min(dur, t2)); ts.add(t2); src[t2] = k.get("c")
            keys = []
            for t2 in sorted(ts):
                tr = t2 - dt
                if loop:
                    tr = tr % dur
                v = sample_keys(rk, max(0.0, tr), smooth)
                k = {"t": t2, "r": round(v["r"] * gain ** i, 3), "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}
                if src.get(t2):
                    k["c"] = src[t2]
                keys.append(k)
            if loop and keys:   # 반복은 처음·끝 같게
                keys[-1]["r"] = keys[0]["r"]
            bones[c] = dedupe(keys)
        made.append(f"{root}:{len(ch)}")
    return made


def add_blink(S, name, bones, dur):
    """대기(Idle) 에 눈 뼈 깜빡임이 없으면 넣는다: sy 1→0.1 (2프레임) → 1프레임 감음 유지 → 3프레임에 뜸. 3초 넘으면 두 번."""
    if not re.search(r"idle|wait|stand|breath", name.lower()) or dur < 1.0:
        return ""
    heads = {p["bone"] for p in S["parts"] if re.search(r"(^|_)(head|face)(_|$|\d)", p["name"].lower())}
    eyes = sorted({p["bone"] for p in S["parts"] if FACE_EYE.search(p["name"].lower()) and p["bone"] not in heads
                   and sum(1 for q in S["parts"] if q["bone"] == p["bone"]) <= 2})
    if not eyes:
        return ""
    if any(k["sy"] < 0.6 for b in eyes for k in bones.get(b, [])):
        return ""
    f = 1.0 / FPS
    starts = [snap(dur * 0.38)] + ([snap(dur * 0.8)] if dur >= 2.5 else [])
    for b in eyes:
        ks = bones.get(b, [])
        new = [k for k in ks if not any(s0 - 1e-6 < k["t"] <= s0 + 6 * f + 1e-6 for s0 in starts)]
        for s0 in starts:
            for dt_, sy, c in ((0, 1.0, "in"), (2 * f, 0.1, "step"), (3 * f, 0.1, "out"), (6 * f, 1.0, None)):
                t = snap(s0 + dt_)
                v = sample_keys(ks, t) if ks else {"r": 0.0, "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}
                k = {"t": t, "r": v["r"], "x": v["x"], "y": v["y"], "sx": v["sx"], "sy": sy * (v["sy"] if ks else 1.0)}
                if c:
                    k["c"] = c
                new.append(k)
        for t in (0.0, snap(dur)):
            if not any(abs(k["t"] - t) < 1e-6 for k in new):
                v = sample_keys(ks, t) if ks else {"r": 0.0, "x": 0.0, "y": 0.0, "sx": 1.0, "sy": 1.0}
                new.append({"t": t, **{c_: v[c_] for c_ in ("r", "x", "y", "sx", "sy")}})
        bones[b] = dedupe(new)
    return f"{len(eyes)}눈 {len(starts)}번"


FLASH_MAX = float(os.environ.get("SPINE_FLASH_MAX", "0.45"))


def _hex(h):
    h = str(h or "").strip().lstrip("#").lower()
    return h if re.fullmatch(r"[0-9a-f]{6}", h) else None


def clean_slots(S, slots, dur):
    """슬롯 색 키 정리: {"파츠"|"*": [{t,a,color,flash,flashColor,c}]} → 파츠별 (별표는 모든 파츠, 이름 준 파츠는 그 키)."""
    if not isinstance(slots, dict):
        return {}
    names = [p["name"] for p in S["parts"]]
    out = {}

    def keys(ks):
        kk = []
        for k in ks if isinstance(ks, list) else []:
            try:
                o = {"t": snap(min(dur, max(0.0, float(k.get("t", 0)))))}
                if k.get("a") is not None:
                    o["a"] = round(min(1.0, max(0.0, float(k["a"]))), 3)
                if _hex(k.get("color")):
                    o["color"] = _hex(k["color"])
                if k.get("flash") is not None:   # 12-03: 0.8 white flash read as a fade-out on frame 0 of hit (cap, SPINE_FLASH_MAX)
                    o["flash"] = round(min(FLASH_MAX, max(0.0, float(k["flash"]))), 3)
                if _hex(k.get("flashColor") or k.get("flash_color")):
                    o["flashColor"] = _hex(k.get("flashColor") or k.get("flash_color"))
                c = curve_name(k.get("c") or k.get("curve"))
                if c:
                    o["c"] = c
                kk.append(o)
            except (TypeError, ValueError, AttributeError):
                continue
        return dedupe(kk)
    star = keys(slots.get("*")) if "*" in slots else []
    if star:
        for n in names:
            out[n] = [dict(k) for k in star]
    for n, ks in slots.items():
        if n in names:
            kk = keys(ks)
            if kk:
                out[n] = kk
    return out


def clean_draw(S, draw, dur):
    names = {p["name"] for p in S["parts"]}
    out = []
    for d in draw if isinstance(draw, list) else []:
        try:
            mv = {k: int(round(float(v))) for k, v in (d.get("move") or d.get("offsets") or {}).items() if k in names and int(round(float(v))) != 0}
            out.append({"t": snap(min(dur, max(0.0, float(d.get("t", d.get("time", 0)))))), "move": mv})
        except (TypeError, ValueError, AttributeError):
            continue
    out.sort(key=lambda d: d["t"])
    return out if any(d["move"] for d in out) else []


def apply(S, ed):
    B = S["bones"]
    done = []

    def desc(a, b):   # a 가 b 의 자손(또는 b 자신)이면 True
        x = B.get(a)
        while x:
            if x["name"] == b:
                return True
            x = B.get(x.get("parent"))
        return False
    for n, v in (ed.get("bones") or {}).items():
        if n == "root":
            continue
        if n not in B:
            if not all(k in v for k in ("parent", "px", "py")) or v["parent"] not in B:
                continue
            B[n] = {"name": n, "parent": v["parent"], "px": float(v["px"]), "py": float(v["py"])}
            pc = B[v["parent"]].get("chain") or next((q["name"] for q in S["parts"] if q["bone"] == v["parent"]
                                                       and sum(1 for r in S["parts"] if r["bone"] == v["parent"]) == 1), None)
            if pc and not any(q["bone"] == n for q in S["parts"]) and (B[v["parent"]].get("chain") or re.search(r"_\d+$", n)):
                B[n]["chain"] = pc   # 애니 단계에서 만든 사슬 뼈도 파츠 메시를 휘게 (11-22, 예전엔 뿌리 뼈에만 붙어 통째로 돌았음)
            done.append(f"새 뼈 {n}")
            continue
        b = B[n]
        if "px" in v and "py" in v:
            b["px"], b["py"] = float(v["px"]), float(v["py"])
        par = v.get("parent")
        if par and par in B and par != b.get("parent") and not desc(par, n):
            b["parent"] = par
            done.append(f"{n} 부모→{par}")
    for n, v in (ed.get("parts") or {}).items():
        p = next((q for q in S["parts"] if q["name"] == n), None)
        if p and v.get("bone") in B:
            p["bone"] = v["bone"]; done.append(f"{n}→{v['bone']} 뼈")
    if ed.get("order"):
        rank = {n: i for i, n in enumerate(ed["order"])}
        S["parts"].sort(key=lambda p: rank.get(p["name"], 1e9))
        done.append("그리는 순서")
    for n in ed.get("remove") or []:
        S["anims"].pop(n, None)
    new = []
    for n, A in (ed.get("anims") or {}).items():
        dur = max(0.2, snap(float(A.get("dur") or 1)))
        bones = {}
        for bn, ks in (A.get("bones") or {}).items():
            if bn not in B or not isinstance(ks, list):
                continue
            kk = []
            for k in ks:
                try:
                    kk.append({"t": snap(min(dur, max(0.0, float(k.get("t", 0))))), "r": float(k.get("r", 0)),
                               "x": float(k.get("x", 0)), "y": float(k.get("y", 0)),
                               "sx": float(k.get("sx", 1)), "sy": float(k.get("sy", 1))})
                    c = curve_name(k.get("c") or k.get("curve"))
                    if c:
                        kk[-1]["c"] = c
                except (TypeError, ValueError):
                    continue
            kk = dedupe(kk)
            if kk:
                bones[bn] = kk
        human = False
        try:
            import human_rig
            human = human_rig.anim_on() and bool(S.get("human"))
        except Exception:
            pass
        fol = [] if human else follow_chains(S, n, A, bones, dur)   # 사슬 따라오기 (사람 리그는 physics 가 대신, 11-24)
        if fol:
            done.append(f"{n} 사슬 따라오기 {fol}")
        bl = add_blink(S, n, bones, dur)
        if bl:
            done.append(f"{n} 깜빡임 {bl}")
        evs = []
        for e in A.get("events") or []:
            try:
                if isinstance(e, dict) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,31}", str(e.get("name", ""))):
                    evs.append({"name": str(e["name"]), "t": round(min(dur, max(0.0, float(e.get("t", e.get("time", 0))))), 3)})
            except (TypeError, ValueError):
                continue
        for e in evs:   # 게임 코드는 대소문자까지 같은 이름(Ordinal)으로 받음: Apply·End (11-14 SpinePlaybackUtility.cs)
            if e["name"].lower() in ("apply", "end"):
                e["name"] = e["name"].capitalize()
        if n in ("Attack", "Hit", "Kill"):   # 게임 규격: 빠지면 채움 (Attack Apply 는 60%, Hit·Kill 은 0)
            if not any(e["name"] == "Apply" for e in evs):
                evs.append({"name": "Apply", "t": round(dur * (0.6 if n == "Attack" else 0), 3)})
            if not any(e["name"] == "End" for e in evs):
                evs.append({"name": "End", "t": round(dur * (0.8 if n == "Attack" else 1), 3)})
        for e in evs:
            e["t"] = snap(e["t"])
        if bones:
            S["anims"][n] = {"dur": dur, "smooth": A.get("smooth", True) is not False, "bones": bones}
            sl = clean_slots(S, A.get("slots"), dur)
            if sl:
                S["anims"][n]["slots"] = sl
            dr = clean_draw(S, A.get("draw") or A.get("drawOrder"), dur)
            if dr:
                S["anims"][n]["draw"] = dr
            if evs:
                S["anims"][n]["events"] = sorted(evs, key=lambda e: e["t"])
            new.append(n)
    if not S["anims"]:
        S["anims"] = {}
    S["cur"] = new[0] if new else (S.get("cur") if S.get("cur") in S["anims"] else next(iter(S["anims"]), "idle"))
    S["rev"] = int(time.time() * 1000)
    return new, done


# ───────────────────────── ④ 그리기·내보내기 ─────────────────────────
def render(run, want, label_ko=None):
    from PIL import Image, ImageDraw, ImageFont
    p = Page(run)
    # 12-03: the English rig page has no 'askBar' element; $(i) was null and the Spine JSON export stopped here every time
    p.ev("playing=false; showBones=false; sel=null; ['side','tl','top','askBar'].forEach(i => { if ($(i)) $(i).style.display='none'; }); resize(); fit(); draw();")
    names = p.ev("Object.keys(S.anims)")
    S = p.ev("JSON.parse(JSON.stringify(S))")
    res = {"gifs": [], "video": None, "spine": None}
    font = __import__("settings").font(26, bold=True)
    fr = run / "_frames"
    shutil.rmtree(fr, ignore_errors=True)
    if want.get("video", True):
        fr.mkdir()
    n = 0
    for an in names:
        dur = p.ev(f"(S.cur={json.dumps(an)}, t=0, anim().dur)")
        f30 = []
        for i in range(max(2, int(round(dur * 30)))):
            u = p.ev(f"(t={i / 30}, draw(), cv.toDataURL('image/png'))")
            im = Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGBA")
            bg = Image.new("RGBA", im.size, (38, 42, 52, 255)); bg.alpha_composite(im)
            f30.append(bg.convert("RGB"))
        if want.get("gif", True):
            g = [f.resize((f.width * 5 // 9, f.height * 5 // 9), Image.LANCZOS) for f in f30[::2]]
            gp = run / f"rig_{an}.gif"
            g[0].save(gp, save_all=True, append_images=g[1:], duration=67, loop=0)
            res["gifs"].append(str(gp))
        if want.get("video", True):
            lab = f"{an}" + (f" — {label_ko[an]}" if label_ko and label_ko.get(an) else "")
            for _ in range(2 if dur >= 1.5 else 3):
                for f in f30:
                    im = f.copy(); d = ImageDraw.Draw(im)
                    d.rounded_rectangle((12, 12, 28 + d.textlength(lab, font=font), 54), 9, fill=(0, 0, 0))
                    d.text((20, 15), lab, font=font, fill=(255, 255, 255))
                    im.save(fr / f"{n:05d}.png"); n += 1
    if want.get("spine", True):
        sj = p.ev("spineJSON({bake: %s})" % ("true" if os.environ.get("SPINE_SPARSE", "1") in ("0", "false") else "false"))   # 11-14 저녁 기본 = 넣은 키만+베지어
        try:   # 점 뼈 → 선 뼈 (line_bones.py, 11-18 아트방 피드백, 끄기 SPINE_LINE_BONES=0) — 화면 결과는 그대로
            import line_bones
            if line_bones.enabled():
                try:
                    import human_rig
                    if S.get("human"):
                        sj["_prefer_child"] = human_rig.prefer_child(S)
                except Exception:
                    pass
                sj = line_bones.convert(sj, run, log=log)
        except Exception as e:
            log("선 본 바꾸기 실패, 점 뼈로 둠:", repr(e)[:200])
        sj.pop("_prefer_child", None)
        try:   # 11-24 사람 리그: ik·physics 제약(스파인 4.2)을 넣고 제약이 대신하는 구운 키는 뺌
            import human_rig
            if S.get("human") and any(b.get("length") for b in sj.get("bones", [])):
                sj = human_rig.export(sj, S, log=log)
        except Exception as e:
            log("IK·physics 제약 넣기 실패(키만 내보냄):", repr(e)[:200])
        sp = run / "skeleton_anim.json"
        sp.write_text(json.dumps(sj, ensure_ascii=False, indent=1), encoding="utf-8")
        res["spine"] = str(sp)
    p.close()
    if n:
        vp = run / f"{run.name}_anims.mp4"
        subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", "30", "-i", str(fr / "%05d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(vp)], check=True)
        res["video"] = str(vp)
    shutil.rmtree(fr, ignore_errors=True)
    return res, S

