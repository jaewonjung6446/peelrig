"""큐웬 파츠를 예전 스파인 파츠 리깅(사람 리거식)으로 (2026-11-30 사용자 "관절 및 리깅도 예전보다 오히려 부자연스러운 것 같아").

큐웬 파이프라인의 예전 anim/render 는 뼈 = 파츠 하나, 파츠마다 통째 아핀 변환이라 팔다리가 안 휘고(관절 없음), 몸이 기울면 발이 뜨고,
다리 두 개·방울 네 개가 한 장이면 같이 돌았다. 여기서는 큐웬 파츠를 11-24 경로(spine_parts.step_rig → human_rig → 관절 캡·그림자 →
spine_auto 애니 + human_rig 후처리(IK 땅 고정·physics) → seam_fill → rig.html 늘어나는 메시) 그대로 태운다.

  (settings.IMG_PY 파이썬: torch·playwright 필요)
  python qwen_rig.py <큐웬 run 폴더> [--out <새 폴더>] [--from prep|rig|anim|render]

단계:
  prep   큐웬 파츠(원화 크기 캔버스)를 잘라 parts/<이름>.png + layout.json·plan.json·owner.npy·parts_sheet.png.
         팔다리·방울처럼 따로 움직일 것이 한 장에 떨어진 섬으로 여럿 있으면 섬마다 파츠로 나눔(그림은 안 자름, 떨어진 조각만,
         끄기 QWEN_RIG_SPLIT=0).
  rig    spine_parts.py --only rig (오퍼스 뼈 + 사람 리거 규칙 + 관절 캡 + 그림자)
  anim   spine_auto.anim_edit(read.json 의 애니 3개) → apply → human_rig.post_anim
  seam   seam_fill(틈만큼 파츠 늘림) → rig.html. 팔다리가 아닌 파츠는 팔다리 뼈에 안 끌려감(S.limbNoPull, 끄기 QWEN_RIG_LIMB_PULL=1)
  render rig.html(메시)을 헤드리스 크롬으로 그려 큐웬 파이프라인과 같은 이름의 결과(idle.mp4 등·anims3.mp4·anim_sheet.jpg·
         render_stats.json)를 이 폴더에 씀. 틈 수치는 큐웬 파이프라인 holes() 와 같은 15px 닫기.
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

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PIPE = Path(__file__).resolve().parent
ROOT = PIPE.parent / "rigkit"
sys.path.insert(0, str(ROOT))
import settings  # noqa: E402

RUNS = settings.RUNS
IMG_PY = settings.IMG_PY
FF = settings.FFMPEG
FPS = 30
BG = (210, 210, 210)
STAGES = ["prep", "rig", "skeleton", "anim", "seam", "render"]
SPLIT_RE = re.compile(r"(^|_)(leg|legs|arm|arms|hand|hands|foot|feet|paw|paws|claw|claws|bell|bells|tentacle|tentacles|antenna|antennae|"
                      r"horn|horns|wing|wings|ear|ears|leaf|leaves|fin|fins|eye|eyes)(_|$|\d)")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jread(p, default=None):
    p = Path(p)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def jwrite(p, obj):
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def font(n):
    return settings.font(n)


def qwen_parts(Rq):
    pick = jread(Rq / "pick.json")
    return [p for p in pick["parts"] if (Rq / "parts" / f"{p['name']}.png").exists()]


def holes(alpha):
    """큐웬 파이프라인 holes() 와 같음: 15px 닫기로 메워지는 좁은 빈 곳 픽셀 수."""
    m = (alpha > 0.5).astype(np.uint8)
    closed = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return int(((closed > 0) & (m == 0)).sum())


# ───────────────────────── prep ─────────────────────────
def islands(a, min_frac=0.12):
    """떨어진 섬(작은 부스러기는 가장 가까운 큰 섬에 붙임). 큰 섬이 둘 이상일 때만 나눔."""
    m = (a > 40).astype(np.uint8)
    k, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    if k <= 2:
        return None
    areas = st[1:, cv2.CC_STAT_AREA]
    big = [i + 1 for i in np.argsort(-areas) if areas[i] >= min_frac * areas.max()]
    if len(big) < 2:
        return None
    big.sort(key=lambda i: (cen[i][0], cen[i][1]))   # 왼쪽부터
    owner = np.zeros(m.shape, np.int32)
    dist = []
    for i in big:   # 부스러기·반투명 둘레까지 가장 가까운 큰 섬으로
        d = cv2.distanceTransform((lab != i).astype(np.uint8), cv2.DIST_L2, 3)
        dist.append(d)
    owner = np.argmin(np.stack(dist), axis=0)
    return [owner == j for j in range(len(big))]


def prep(Rq, out):
    out.mkdir(parents=True, exist_ok=True)
    for f in ("source.png", "read.json", "pick.json", "parts_assembled.jpg"):
        if (Rq / f).exists():
            shutil.copy2(Rq / f, out / f)
    (out / "parts").mkdir(exist_ok=True)
    src = np.array(Image.open(out / "source.png").convert("RGBA"))
    H, W = src.shape[:2]
    split_on = os.environ.get("QWEN_RIG_SPLIT", "1") != "0"
    meta, pieces, flags = [], [], {}
    pick_all = jread(Rq / "pick.json", {}) or {}
    # 12-03 의미 자르기(split 단계)가 정한 이음매 가운데 = 관절 힌트 (머리·꼬리가 몸통에서 돌 축)
    joints = {p["name"]: p["joint"] for p in pick_all.get("parts", []) if isinstance(p.get("joint"), dict) and p["joint"].get("at")}
    for p in qwen_parts(Rq):
        im = np.array(Image.open(Rq / "parts" / f"{p['name']}.png").convert("RGBA"))
        if im.shape[:2] != (H, W):
            im = np.array(Image.fromarray(im).resize((W, H), Image.LANCZOS))
        sub = islands(im[..., 3]) if (split_on and SPLIT_RE.search(p["name"].lower()) and not p.get("extra")) else None
        flags[p["name"]] = {k: p[k] for k in ("rigid", "extra") if k in p}
        if sub:
            log(f"  {p['name']}: 떨어진 섬 {len(sub)}개 → 따로 움직이게 나눔")
            base = re.sub(r"s$", "", p["name"]) if p["name"].endswith(("legs", "arms", "bells", "eyes")) else p["name"]
            for j, mk in enumerate(sub):
                q = im.copy()
                q[..., 3] = np.where(mk, q[..., 3], 0)
                pieces.append((f"{base}_{j + 1}", f"{p.get('ko') or ''} {j + 1}(왼쪽부터)", q))
                flags[f"{base}_{j + 1}"] = flags[p["name"]]
        else:
            pieces.append((p["name"], p.get("ko") or "", im))
    # 11-30 사용자 "레이어 순서가 원화랑 일치하지 않는 부분": 겹친 곳에서 원화와 맞는 파츠를 앞으로 → order·슬롯 순서
    # (zorder.py, 섬 나눈 뒤 조각까지, 애니 중 앞뒤 바꾸기는 안 건드림, 끄기 QWEN_ZORDER=0)
    try:
        import zorder
        # 12-03: generated extra parts (not in the source) keep the z Claude gave them, right after the same neighbour
        real = [k for k, (n, _, _) in enumerate(pieces) if not flags.get(n, {}).get("extra")]
        if zorder.enabled() and len(real) > 1:
            zo, zrep = zorder.solve(src, [pieces[k][2] for k in real], [pieces[k][0] for k in real])
            jwrite(out / "zorder.json", zrep)
            if zo != list(range(len(real))):
                tail, prev = {}, None
                for k, pc in enumerate(pieces):
                    if k in real:
                        prev = k
                    else:
                        tail.setdefault(prev, []).append(pc)
                newp = list(tail.get(None, []))
                for j in zo:
                    newp.append(pieces[real[j]])
                    newp += tail.get(real[j], [])
                pieces = newp
                log(f"  앞뒤 순서 고침 {[(f['back'], f['front']) for f in zrep['fixed']]} 조립 MAE {zrep['mae_before']}→{zrep['mae_after']}")
    except Exception as e:
        log("  앞뒤 순서 맞추기 실패(건너뜀):", repr(e)[:200])
    owner = np.full((H, W), -1, np.int32)
    for order, (n, ko, im) in enumerate(pieces):
        a = im[..., 3]
        ys, xs = np.nonzero(a > 8)
        if not len(xs):
            continue
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        Image.fromarray(im[y0:y1, x0:x1]).save(out / "parts" / f"{n}.png")
        fl = flags.get(n, {})
        jt = joints.get(n)
        meta.append({"name": n, "ko": ko, "order": order, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0,
                     **({"pivot": jt["at"]} if jt else {}),
                     **({"rigid": True} if fl.get("rigid") else {}),
                     **({"extra": True, "generated_px": int((a > 8).sum())} if fl.get("extra") else {})})
        if not fl.get("extra"):   # 원화에 없던 추가 파츠는 원화 주인 지도에 안 넣음
            owner[a > 128] = order
    owner[src[..., 3] <= 16] = -1
    np.save(out / "owner.npy", owner)
    jwrite(out / "layout.json", meta)
    union = np.zeros((H, W), bool)
    for n, _, im in pieces:
        if not flags.get(n, {}).get("extra"):
            union |= im[..., 3] > 128
    ys, xs = np.nonzero(union)
    yb = ys.max()
    low = ys >= yb - 0.03 * (yb - ys.min())
    rd = jread(out / "read.json", {})
    plan = {"subject": rd.get("caption_en") or rd.get("creature_ko") or "2D game monster",
            "style": "2D game monster illustration, clean dark outline, cel shading",
            "size": [W, H], "root": [float(np.median(xs[low])), float(yb)],
            "joints": [{"child": n, "parent": j.get("parent"), "at": j["at"], "why": "seam where the split stage cut this part off"}
                       for n, j in joints.items() if any(m["name"] == n for m in meta)],
            **({"body_plan": pick_all["body_plan"]} if pick_all.get("body_plan") else {}),
            "parts": [{"name": m["name"], "ko": m["ko"], "order": m["order"]} for m in meta],
            "source": str(out / "source.png"), "from_qwen": str(Rq)}
    jwrite(out / "plan.json", plan)
    parts_sheet(out, meta)
    log(f"prep: 파츠 {len(meta)}개 (큐웬 {len(qwen_parts(Rq))}개) → {out}")
    return meta


def parts_sheet(out, meta):
    tw, th = 240, 240
    cols = min(5, len(meta))
    rows = (len(meta) + cols - 1) // cols
    sh = Image.new("RGB", (cols * (tw + 8) + 8, rows * (th + 34) + 8), (30, 32, 36))
    d = ImageDraw.Draw(sh)
    for i, m in enumerate(meta):
        im = Image.open(out / "parts" / f"{m['name']}.png").convert("RGBA")
        bg = Image.new("RGBA", im.size, BG + (255,))
        bg.alpha_composite(im)
        bg.thumbnail((tw, th))
        x, y = 8 + (i % cols) * (tw + 8), 8 + (i // cols) * (th + 34)
        sh.paste(bg.convert("RGB"), (x, y + 30))
        d.text((x, y + 4), m["name"] + (" (extra)" if m.get("extra") else ""),
               fill=(255, 190, 80) if m.get("extra") else (240, 240, 240), font=font(18))
    sh.save(out / "parts_sheet.png")


# ───────────────────────── rig ─────────────────────────
ANIMAL_PLANS = ("quadruped", "multileg", "serpent", "bird")


def rig_env(out):
    """12-03: an animal body plan from the split stage turns on the body-plan bone rules (spine chain on the big torso,
    ball-joint pivots on cut seams) unless SPINE_BODYPLAN is set by the user."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    bp = str((jread(out / "plan.json", {}) or {}).get("body_plan") or "").lower()
    if bp in ANIMAL_PLANS and "SPINE_BODYPLAN" not in os.environ:
        env["SPINE_BODYPLAN"] = "1"
    return env


def rig(out):
    r = subprocess.run([IMG_PY, str(ROOT / "spine_parts.py"), str(out / "source.png"), "--out", str(out), "--only", "rig"],
                       cwd=str(ROOT), env=rig_env(out), capture_output=True, text=True, encoding="utf-8")
    (out / "rig_log.txt").write_text((r.stdout or "") + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    for ln in (r.stdout or "").splitlines()[-12:]:
        log("  " + ln)
    if r.returncode or not (out / "rig_project.json").exists():
        raise SystemExit(f"뼈 심기 실패: {(r.stderr or '')[-800:]}")
    S = jread(out / "rig_project.json")
    if mark_props(out, S):
        jwrite(out / "rig_project.json", S)


# ───────────────────────── rigid props (12-03) ─────────────────────────
# 12-03 사용자 "애니메이션이 처참": 렌치(딱딱한 금속 지팡이)가 밧줄처럼 휨. 원인 두 가지 —
#  1) spine_parts.ensure_chains 가 길쭉한 파츠를 모양만 보고 가닥(머리카락·천)으로 여겨 사슬 뼈 3마디를 달았고,
#  2) 늘어나는 메시 마당(kappa)이 렌치 정점을 겹친 몸·망토 뼈에 0.17씩 묶어 아랫부분이 몸을 따라감(페이지 meshW 실측).
# 그래서 딱딱한 물건(무기·도구·지팡이·방패·든 물건)은 "prop": true → 한 뼈 100%(메시 마당에서 빠짐, rig_template·mesh_skin 의
# 기존 prop 길), 사슬 마디는 지움, 쥔 손 뼈의 자식. 판정은 pick.json 의 "rigid"(클로드), 없던 예전 run 은 클로드에 한 번 물어 rig/props.json.
RIGID_ASK = """You are a Spine 2D rigger. Look at the cut parts with the Read tool: {sheet} (source: {src}).
Parts: {parts}
Which parts are separate HARD OBJECTS that must never bend like rubber or cloth: weapons, tools, staffs, wands, shields, books,
lanterns, cups and other held or carried props? Parts of the body itself are NOT rigid even when they are metal or robotic
(head, helmet-head, face, eyes, torso, limbs), and neither are hair, cloth, capes, skirts, tails, ribbons, straps or bags.
Answer with one ```json block: {{"rigid": ["part_name", ...], "why": "short"}}"""


def props_on():
    return os.environ.get("QWEN_RIGID_PROPS", "1").strip().lower() not in ("0", "false", "off", "no")


def rigid_names(out, S, log=log):
    """딱딱한 파츠 이름 집합: layout.json(prep 이 pick.json 의 rigid 를 옮김) → 없으면 rig/props.json → 없으면 클로드에 한 번."""
    lay = jread(out / "layout.json", []) or []
    pick = jread(out / "pick.json", {}) or {}
    if any("rigid" in p for p in pick.get("parts", [])):
        return {m["name"] for m in lay if m.get("rigid")}
    cache = jread(out / "props.json")
    names = [p["name"] for p in S["parts"]]
    if cache is not None and set(cache.get("parts", [])) == set(names):
        return set(cache.get("rigid", [])) & set(names)
    try:
        sys.path.insert(0, str(ROOT))
        import spine_auto
        sheet = out / "parts_sheet.png"
        ans = spine_auto.ask(RIGID_ASK.format(sheet=sheet, src=out / "source.png", parts=", ".join(names)), settings.CLAUDE_MODEL, out, "rigid")
        rig_ = [n for n in (ans.get("rigid") or []) if n in names]
    except BaseException as e:   # 묻기 실패면 소품 표시 없이 (예전과 같음)
        log("딱딱한 파츠 묻기 실패(표시 없이):", repr(e)[:200])
        return set()
    jwrite(out / "props.json", {"parts": names, "rigid": rig_, "why": ans.get("why", "")})
    log(f"딱딱한 파츠(클로드): {rig_} — {ans.get('why', '')}")
    return set(rig_)


def mark_props(out, S, log=log):
    """딱딱한 파츠를 S 에 "prop": true 로, 그 파츠의 사슬 마디(그림 없는 링크 뼈)는 지움. 바뀌었으면 True."""
    if not props_on():
        return False
    import mesh_skin
    # 얼굴 부품(눈·입·눈썹)은 소품에서 뺌: 깜빡임이 세로 크기(sy)라 '소품은 고르게 크기' 규칙과 부딪힘 (12-03 lantern_bot 의 eye)
    rig_ = {n for n in rigid_names(out, S, log) if not mesh_skin.is_face(n)}
    B = S["bones"]
    changed, gone = False, []
    carried = {p["bone"] for p in S["parts"]}
    for p in S["parts"]:
        if p.get("prop") and p["name"] not in rig_:   # 예전 표시를 지움 (다시 돌릴 때)
            p.pop("prop"); changed = True
        if p["name"] not in rig_:
            continue
        if not p.get("prop"):
            p["prop"] = True; changed = True
        links = [n for n, b in B.items() if b.get("chain") == p["name"] and n not in carried and not b.get("limb")]
        for n in links:
            par = B[n].get("parent")
            while par in links:
                par = B[par].get("parent")
            for c in B.values():
                if c.get("parent") == n:
                    c["parent"] = par
            B.pop(n, None); gone.append(n); changed = True
    H = S.get("human") or {}
    if gone and H:
        H["physics"] = [ph for ph in H.get("physics", []) if ph["bone"] in B]
    for A in (S.get("anims") or {}).values():
        for n in gone:
            A.get("bones", {}).pop(n, None)
            (A.get("src") or {}).pop(n, None)
    if changed:
        log(f"딱딱한 소품: {sorted(rig_)} (한 뼈·안 휨)" + (f", 지운 사슬 마디 {gone}" if gone else ""))
    return changed


# ───────────────────────── skeleton (setup pose, before any animation) ─────────────────────────
def skeleton(out):
    """Spine 4.2 JSON of the setup pose (bones, slots, weighted meshes, no animations) + images/ → out/spine/.
    Works right after `rig`, so the skeleton can be checked in Spine before an animation plan is approved."""
    sys.path.insert(0, str(ROOT))
    import rig_page
    import spine_auto
    S = jread(out / "rig_project.json")
    S0 = dict(S, anims={})
    rig_page.build(out, S0)
    p = spine_auto.Page(out)
    try:
        sj = p.ev("spineJSON({bake: false})")
    finally:
        p.close()
    rig_page.build(out, S)   # 페이지는 원래 프로젝트로 되돌림
    d = out / "spine"
    (d / "images").mkdir(parents=True, exist_ok=True)
    sj.setdefault("skeleton", {})["images"] = "./images/"
    for m in jread(out / "layout.json", []):
        f = out / "parts" / f"{m['name']}.png"
        if f.exists():
            shutil.copy2(f, d / "images" / f.name)
    jwrite(d / "skeleton.json", sj)
    log(f"skeleton: 뼈 {len(sj.get('bones', []))}개, 슬롯 {len(sj.get('slots', []))}개 → {d / 'skeleton.json'}")
    return d / "skeleton.json"


# ───────────────────────── anim ─────────────────────────
def anim(out):
    sys.path.insert(0, str(ROOT))
    import spine_auto
    import human_rig
    rd = jread(out / "read.json", {})
    S = spine_auto.base_project(out)
    S["anims"] = {}
    S["limbNoPull"] = os.environ.get("QWEN_RIG_LIMB_PULL", "0") == "0"   # 땅 고정 다리가 머리·몸 메시를 구기지 않게 (mesh_skin·rig_template)
    # part motion modes (part_mode.py): each part is rigid (rotate as one piece) or bend (mesh follow-through); the list goes into
    # the animation request and anim_plan.json. QWEN_PART_MODE=0 turns it off, QWEN_PART_MODE_MESH=1 also makes rigid parts one-bone meshes.
    pm_hint, pm_list = "", None
    try:
        sys.path.insert(0, str(PIPE))
        import part_mode
        if part_mode.on():
            part_mode.analyze(out, log=log)
            part_mode.mark_mesh(out, S, log=log)
            pm_hint, pm_list = part_mode.anim_hint(out, S), part_mode.plan_list(out)
    except BaseException as e:   # analysis failed: animate as before
        log("part mode analysis failed (skipped):", repr(e)[:200])
    if mark_props(out, S):   # 12-03: 승인 뒤 애니만 다시 만드는 예전 run 도 딱딱한 소품 표시 (사슬 마디를 지웠으면 셋업 JSON 도 다시)
        jwrite(out / "rig_project.json", S)
        try:
            skeleton(out)
        except Exception as e:
            log("skeleton 다시 쓰기 실패(건너뜀):", repr(e)[:200])
    # 11-30 사용자 "리깅은 자연스러운데 애니메이팅이 부자연스러워. 먼저 어떤 애니를 할지 정하고 승인받으면 진행":
    # 승인된 계획(anim_plan_ok.json)이 없으면 제안(anim_plan.json)만 쓰고 멈춘다(종료 코드 3). 끄기 QWEN_ANIM_GATE=0.
    ok = jread(out / "anim_plan_ok.json")
    if ok is None and os.environ.get("QWEN_ANIM_GATE", "1") not in ("0", "false", "off", "no"):
        bones = [b.get("name") for b in (jread(out / "rig_bones.json", {}) or {}).get("bones", [])]
        jwrite(out / "anim_plan.json", {"creature": rd.get("creature_ko", ""), "bones": bones,
                                        "anims": [{"name": a["name"], "ko": a.get("ko", ""), "how": a.get("how", ""),
                                                   "kind": a.get("kind", "")} for a in (rd.get("anims") or [])[:6]],
                                        **({"part_modes": pm_list} if pm_list else {})})
        log(f"애니 계획 승인 대기: {out / 'anim_plan.json'} (승인되면 anim_plan_ok.json 을 두고 --from anim)")
        sys.exit(3)
    if ok is not None:   # 승인된 계획이 read.json 추천보다 먼저
        rd = dict(rd, anims=ok.get("anims") or rd.get("anims") or [])
    todo = []
    for a in (rd.get("anims") or [])[:6]:
        todo.append({"name": a["name"], "desc": f"{a.get('ko', '')}: {a.get('how', '')}",
                     **({"dur": float(a["dur"])} if a.get("dur") else
                        {"dur": 3.33} if a.get("kind") == "idle" or a["name"] == "idle" else {})})
    if not todo:
        todo = [dict(spine_auto.GAME_ANIMS[0])]
    req = (f"{rd.get('creature_ko', '')}\n애니 {len(todo)}개를 만들어 줘: "
           + "; ".join(f"{t['name']}({t['desc']})" for t in todo))
    ex = [m for m in (jread(out / "layout.json", []) or []) if m.get("extra")]
    if ex:   # 12-03: 원화에 없던 추가 생성 파츠 — 쉬는 자세에선 거의 가려져 있고, 애니에서 쓰라고 만든 것
        req += ("\n추가 생성 파츠(원화에 안 보이던 부위, 쉬는 자세에선 앞 파츠 뒤에 가려짐): " + ", ".join(m["name"] for m in ex)
                + ". 필요한 애니에서 움직여 보이게 써라(예: 걷기에서 반대쪽 팔 흔들기). 안 쓰는 애니에서는 쉬는 자세 그대로 둔다.")
    req += pm_hint
    ed = spine_auto.anim_edit(out, S, req, {"anims": todo, "new_cut": False})
    new, done = spine_auto.apply(S, ed)
    if human_rig.anim_on() and S.get("human"):
        for n in new:
            done += [f"{n}: " + x for x in human_rig.post_anim(S, n, out, log=log)]
    jwrite(out / "rig_project.json", S)
    jwrite(out / "anim_edit.json", {"note": ed.get("note"), "new": new, "done": done})
    log(f"anim: {new} — {ed.get('note', '')}")
    return S


ISLAND_FRAC = float(os.environ.get("QWEN_RIG_HIDDEN_ISLAND", "0.05"))


def drop_hidden_islands(out):
    """파츠의 작은 떨어진 섬 정리 (12-03, hooded character with a staff: 팔을 들면 허공에 작은 파란 조각이 뜸).
    섬 = 그 파츠에서 가장 큰 덩어리의 ISLAND_FRAC 보다 작은 떨어진 덩어리.
      - 쉬는 자세에서 80% 넘게 다른 파츠에 가려진 섬(큐웬 부스러기) → 지움.
      - 보이는 섬인데 제 큰 덩어리에서 3px 넘게 떨어져 있고 다른 파츠 큰 덩어리에 3px 안으로 붙어 있으면 → 그 파츠로 옮김
        (원화 픽셀이 큐웬 레이어에 없어 '가장 가까운 파츠'로 간 몫이 몸통에 붙은 소매 조각 등. 팔이 움직이면 몸통에 남아 떴음).
    쉬는 자세 모습은 그대로. seam_base/ 가 있으면 거기(틈 메우기 원본)를, 없으면 parts/ 를 고침. 끄기 QWEN_RIG_HIDDEN_ISLAND=0."""
    if ISLAND_FRAC <= 0 or not (out / "owner.npy").exists():
        return
    owner = np.load(out / "owner.npy")
    H, W = owner.shape
    base = out / "seam_base"
    pdir = base / "parts" if (base / "parts").exists() else out / "parts"
    if pdir.parent == base:   # 파츠를 새로 잘라 seam_base 가 낡았으면(seam_fill 이 parts/ 에서 새로 만듦) parts/ 를 고침
        import hashlib
        md = jread(base / "out_md5.json", {}) or {}
        for q in (out / "parts").glob("*.png"):
            h = hashlib.md5(q.read_bytes()).hexdigest()
            b = base / "parts" / q.name
            if h != md.get(q.name) and not (b.exists() and h == hashlib.md5(b.read_bytes()).hexdigest()):
                pdir = out / "parts"
                break
    in_base = pdir.parent == base
    lay = jread(out / "layout.json", []) or []
    xywh = jread(base / "parts_xywh.json", {}) if in_base else {}
    P = [m for m in lay if (pdir / f"{m['name']}.png").exists() and not m.get("extra") and m.get("kind") != "shadow"]
    geo = {m["name"]: list(xywh.get(m["name"]) or [m["x"], m["y"], m["w"], m["h"]]) for m in P}
    img = {m["name"]: np.array(Image.open(pdir / f"{m['name']}.png").convert("RGBA")) for m in P}
    order = {m["name"]: m["order"] for m in P}

    def canvas(n, mask):
        c = np.zeros((H, W), np.uint8)
        x0, y0 = geo[n][:2]
        h, w = mask.shape
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xb > xa and yb > ya:
            c[ya:yb, xa:xb] = mask[ya - y0:yb - y0, xa - x0:xb - x0]
        return c
    comps, dmain = {}, {}
    for n, im in img.items():
        k, lab, st, _ = cv2.connectedComponentsWithStats((im[..., 3] > 40).astype(np.uint8), 8)
        if k <= 1:
            continue
        top = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        comps[n] = (k, lab, st, top)
        dmain[n] = cv2.distanceTransform(1 - canvas(n, (lab == top).astype(np.uint8)), cv2.DIST_L2, 5)
    gone, moved, changed = {}, [], set()
    for n, (k, lab, st, top) in comps.items():
        big = st[top, cv2.CC_STAT_AREA]
        x0, y0 = geo[n][:2]
        for i in range(1, k):
            if i == top or st[i, cv2.CC_STAT_AREA] >= ISLAND_FRAC * big:
                continue
            ys, xs = np.nonzero(lab == i)
            X, Y = xs + x0, ys + y0
            ok = (X >= 0) & (Y >= 0) & (X < W) & (Y < H)
            if not ok.any():
                continue
            vis = int((owner[Y[ok], X[ok]] == order[n]).sum())
            if vis <= 0.2 * len(xs):
                img[n][ys, xs] = 0
                gone[n] = gone.get(n, 0) + len(xs); changed.add(n)
                continue
            d_own = float(dmain[n][Y[ok], X[ok]].min())
            if d_own <= 3:
                continue
            best = min(((float(dmain[q][Y[ok], X[ok]].min()), q) for q in dmain if q != n), default=(1e9, None))
            if best[1] is None or best[0] > 3 or best[0] >= d_own:
                continue
            q = best[1]
            px = img[n][ys, xs].copy()
            img[n][ys, xs] = 0
            gx0, gy0, gw, gh = geo[q]
            nx0, ny0 = min(gx0, int(X.min())), min(gy0, int(Y.min()))
            nx1, ny1 = max(gx0 + gw, int(X.max()) + 1), max(gy0 + gh, int(Y.max()) + 1)
            if (nx0, ny0, nx1 - nx0, ny1 - ny0) != (gx0, gy0, gw, gh):
                bigim = np.zeros((ny1 - ny0, nx1 - nx0, 4), np.uint8)
                bigim[gy0 - ny0:gy0 - ny0 + gh, gx0 - nx0:gx0 - nx0 + gw] = img[q]
                img[q] = bigim
                geo[q] = [nx0, ny0, nx1 - nx0, ny1 - ny0]
            tx, ty = X - geo[q][0], Y - geo[q][1]
            put = img[q][ty, tx, 3] < px[:, 3]
            img[q][ty[put], tx[put]] = px[put]
            owner[Y[ok], X[ok]] = np.where(owner[Y[ok], X[ok]] == order[n], order[q], owner[Y[ok], X[ok]])
            moved.append((f"{n}→{q}", len(xs))); changed.update([n, q])
    if not changed:
        return
    for n in changed:
        Image.fromarray(img[n]).save(pdir / f"{n}.png")
    np.save(out / "owner.npy", owner)
    if in_base:   # 틈 메우기 원본 자리
        xy = jread(base / "parts_xywh.json", {}) or {}
        xy.update({n: geo[n] for n in changed})
        jwrite(base / "parts_xywh.json", xy)
        bl = jread(base / "layout.json", []) or []
        for m in bl:
            if m["name"] in changed:
                m["x"], m["y"], m["w"], m["h"] = geo[m["name"]]
        jwrite(base / "layout.json", bl)
    else:
        for m in lay:
            if m["name"] in changed:
                m["x"], m["y"], m["w"], m["h"] = geo[m["name"]]
        jwrite(out / "layout.json", lay)
        S = jread(out / "rig_project.json")
        for p in S["parts"]:
            if p["name"] in changed:
                p["x"], p["y"], p["w"], p["h"] = geo[p["name"]]
        jwrite(out / "rig_project.json", S)
    mv = {}
    for k_, v in moved:
        c_, px_ = mv.get(k_, (0, 0)); mv[k_] = (c_ + 1, px_ + v)
    log("작은 섬 정리: " + ", ".join([f"{k} 숨은 섬 {v}px 지움" for k, v in gone.items()] + [f"{k} {c}개 {v}px 옮김" for k, (c, v) in mv.items()]))


def seam(out):
    """틈만큼 파츠 늘리기(seam_fill, 늘 seam_base 원본에서) → rig.html."""
    sys.path.insert(0, str(ROOT))
    S = jread(out / "rig_project.json")
    if "limbNoPull" not in S or os.environ.get("QWEN_RIG_LIMB_PULL"):
        S["limbNoPull"] = os.environ.get("QWEN_RIG_LIMB_PULL", "0") == "0"
        jwrite(out / "rig_project.json", S)
    try:
        drop_hidden_islands(out)
    except Exception as e:
        log("숨은 부스러기 지우기 실패(건너뜀):", repr(e)[:200])
    try:
        import seam_fill
        seam_fill.main(out, log=log)
    except Exception as e:
        log("틈 메우기 실패(건너뜀):", repr(e))
    S = jread(out / "rig_project.json")
    import rig_page
    rig_page.build(out, S)
    return S


# ───────────────────────── render (rig.html 메시) ─────────────────────────
class Cap:
    """rig.html 을 헤드리스 크롬으로 열어 애니 프레임을 RGBA 로 (spine_auto.Page 와 같은 방식)."""

    def __init__(self, run, size=720):
        sys.path.insert(0, str(ROOT))
        import spine_auto
        self.p = spine_auto.Page(Path(run), size)
        self.p.ev("playing=false; showBones=false; sel=null; ['side','tl','top','askBar'].forEach(i => { if ($(i)) $(i).style.display='none'; }); resize(); fit(); draw();")

    def names(self):
        return self.p.ev("Object.keys(S.anims)")

    def dur(self, an):
        return float(self.p.ev(f"(S.cur={json.dumps(an)}, t=0, anim().dur)"))

    def frame(self, an, t, hide_props=False, measure=False):
        if hide_props or measure:   # 11-30 anim2: 틈 재기는 소품(봉 등 "prop" 파츠) 빼고 (몸과 봉 사이 좁은 빈 곳을 틈으로 세지 않게)
            # 12-03: 잴 때는 슬롯 알파(쓰러짐 끝 페이드)도 무시 — 반투명 프레임의 겹침이 틈으로 세어져 death 33.6‰ 의 대부분이었음
            u = self.p.ev(f"(() => {{ const k = S.parts; if ({'true' if hide_props else 'false'}) S.parts = k.filter(p => !p.prop); "
                          f"NOFADE = true; S.cur={json.dumps(an)}; t={t}; draw(); "
                          f"const u = cv.toDataURL('image/png'); S.parts = k; NOFADE = false; return u; }})()")
            return np.array(Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGBA"))
        u = self.p.ev(f"(S.cur={json.dumps(an)}, t={t}, draw(), cv.toDataURL('image/png'))")
        return np.array(Image.open(io.BytesIO(base64.b64decode(u.split(",")[1]))).convert("RGBA"))

    def close(self):
        self.p.close()


def on_bg(rgba):
    a = rgba[..., 3:4].astype(np.float32) / 255
    return (rgba[..., :3] * a + np.array(BG, np.float32) * (1 - a)).astype(np.uint8)


def foot_keep(rest_a, a):
    """쉬는 자세 맨 아래 띠(키의 4%)를 지금 프레임이 얼마나 그대로 덮나 (1 = 발이 땅에 그대로)."""
    ys = np.nonzero(rest_a.any(1))[0]
    y1, y0 = ys.max(), ys.min()
    band = np.zeros_like(rest_a)
    band[int(y1 - 0.04 * (y1 - y0)):y1 + 1] = True
    r = rest_a & band
    f = a & band
    return float((r & f).sum() / max(1, (r | f).sum()))


def measure_frames(frames, rest):
    """frames = RGBA 목록. 틈(쉬는 자세보다 새로 생긴 좁은 틈) 최대 px·실루엣 넓이 대비 ‰, 발 고정 최소."""
    ra = rest[..., 3] > 128
    rh = holes(rest[..., 3] / 255.0)
    area = int(ra.sum())
    gap, keep, worst = 0, 1.0, 0
    for i, f in enumerate(frames):
        g = holes(f[..., 3] / 255.0) - rh
        if g > gap:
            gap, worst = g, i
        keep = min(keep, foot_keep(ra, f[..., 3] > 128))
    return {"gap_px_max": int(max(gap, 0)), "gap_permil": round(1000 * max(gap, 0) / max(area, 1), 2),
            "foot_keep_min": round(keep, 3), "worst_frame": worst, "area": area}


def render(out):
    cap = Cap(out)
    names = cap.names()
    S = jread(out / "rig_project.json")
    props = any(p.get("prop") for p in S.get("parts", []))   # 11-30 anim2: 소품 있으면 틈은 소품 빼고 잼 (없으면 예전과 같음)
    rest = cap.frame(names[0], 0, props, measure=True) if names else None
    stats = {}
    rd = jread(out / "read.json", {})
    ko = {a["name"]: a.get("ko", "") for a in rd.get("anims") or []}
    tmp = out / "_frames_all"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    k_all = 0
    sheet_rows = []
    for idx, an in enumerate(names[:6]):
        dur = cap.dur(an)
        n = max(2, int(round(dur * FPS)))
        S0 = S["anims"].get(an) or {}
        frames = [cap.frame(an, i / FPS) for i in range(n)]
        fades = any(k.get("a", 1) < 0.999 for ks in (S0.get("slots") or {}).values() for k in ks)
        meas = [cap.frame(an, i / FPS, props, measure=True) for i in range(n)] if (props or fades) else frames
        st = measure_frames(meas, rest)
        st["dur"] = dur
        stats[an] = st
        loops = 3 if re.search(r"idle", an, re.I) else 2
        fr = out / f"_loop_{an}"
        shutil.rmtree(fr, ignore_errors=True)
        fr.mkdir()
        k = 0
        for L in range(loops):
            for f in frames:
                im = on_bg(f)
                Image.fromarray(im).save(fr / f"{k:05d}.png")
                lab = label(im, f"{idx + 1}/3  {ko.get(an, '')} ({an})")
                lab.save(tmp / f"{k_all:05d}.png")
                k += 1
                k_all += 1
        ff_video(fr, out / f"{an}.mp4")
        shutil.rmtree(fr, ignore_errors=True)
        sheet_rows.append((an, dur, [on_bg(frames[int(u * (n - 1))]) for u in (0, 0.2, 0.4, 0.6, 0.8)]))
        if st["gap_px_max"]:
            f = meas[st["worst_frame"]]
            m = (f[..., 3] > 128).astype(np.uint8)
            cl = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
            v = on_bg(f)
            v[(cl > 0) & (m == 0)] = (255, 0, 255)
            Image.fromarray(v).save(out / f"gap_{an}.jpg", quality=85)
    cap.close()
    ff_video(tmp, out / "anims3.mp4")
    shutil.rmtree(tmp, ignore_errors=True)
    tw = 300
    hh = sheet_rows[0][2][0].shape[0] * tw // sheet_rows[0][2][0].shape[1] if sheet_rows else 300
    sh = Image.new("RGB", (5 * (tw + 8) + 8, len(sheet_rows) * (hh + 44) + 8), (24, 26, 30))
    d = ImageDraw.Draw(sh)
    for r, (an, dur, fs) in enumerate(sheet_rows):
        d.text((8, 8 + r * (hh + 44)), f"{r + 1}. {ko.get(an, '')} ({an}) {dur:.2f}초", fill=(240, 240, 240), font=font(24))
        for c, f in enumerate(fs):
            sh.paste(Image.fromarray(f).resize((tw, hh)), (8 + c * (tw + 8), 8 + r * (hh + 44) + 36))
    sh.save(out / "anim_sheet.jpg", quality=88)
    jwrite(out / "render_stats.json", stats)
    try:   # 스파인 4.2 JSON (선 본·IK·physics 제약, spine_auto.render 와 같은 길) → skeleton_anim.json
        sys.path.insert(0, str(ROOT))
        import spine_auto
        spine_auto.render(out, {"gif": False, "video": False, "spine": True})
    except Exception as e:
        log("스파인 JSON 내보내기 실패(영상은 있음):", repr(e)[:200])
    log("render:", json.dumps(stats, ensure_ascii=False))
    return stats


def label(img, text):
    im = Image.fromarray(img)
    bar = Image.new("RGB", (im.width, 56), (24, 26, 30))
    ImageDraw.Draw(bar).text((14, 10), text, fill=(240, 240, 240), font=font(28))
    o = Image.new("RGB", (im.width, im.height + 56))
    o.paste(bar, (0, 0))
    o.paste(im, (0, 56))
    return o


def ff_video(frdir, mp4, width=720):
    subprocess.run([FF, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(frdir / "%05d.png"),
                    "-vf", f"scale={width}:-2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                    "-movflags", "+faststart", str(mp4)], check=True)


def run(Rq, out, start="prep", stop="render"):
    Rq, out = Path(Rq), Path(out)
    t0 = time.time()
    stats = None
    for st in STAGES[STAGES.index(start):STAGES.index(stop) + 1]:
        log(f"[{out.name}] {st}")
        if st == "prep":
            prep(Rq, out)
        elif st == "rig":
            rig(out)
        elif st == "skeleton":
            try:
                skeleton(out)
            except Exception as e:   # 내보내기 실패는 리깅을 막지 않음
                log("skeleton 내보내기 실패(건너뜀):", repr(e)[:300])
        elif st == "anim":
            anim(out)
        elif st == "seam":
            seam(out)
        elif st == "render":
            stats = render(out)
    log(f"끝 {round((time.time() - t0) / 60, 1)}분")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qwen_run")
    ap.add_argument("--out")
    ap.add_argument("--from", dest="start", default="prep", choices=STAGES)
    ap.add_argument("--to", dest="stop", default="render", choices=STAGES)
    a = ap.parse_args()
    Rq = Path(a.qwen_run)
    if not Rq.is_absolute():
        Rq = RUNS / a.qwen_run
    out = Path(a.out) if a.out else RUNS / f"{Rq.name}_rigfix"
    if not out.is_absolute():
        out = RUNS / a.out
    run(Rq, out, a.start, a.stop)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
