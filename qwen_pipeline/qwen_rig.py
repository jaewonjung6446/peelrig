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
    meta, pieces = [], []
    for p in qwen_parts(Rq):
        im = np.array(Image.open(Rq / "parts" / f"{p['name']}.png").convert("RGBA"))
        if im.shape[:2] != (H, W):
            im = np.array(Image.fromarray(im).resize((W, H), Image.LANCZOS))
        sub = islands(im[..., 3]) if (split_on and SPLIT_RE.search(p["name"].lower())) else None
        if sub:
            log(f"  {p['name']}: 떨어진 섬 {len(sub)}개 → 따로 움직이게 나눔")
            base = re.sub(r"s$", "", p["name"]) if p["name"].endswith(("legs", "arms", "bells", "eyes")) else p["name"]
            for j, mk in enumerate(sub):
                q = im.copy()
                q[..., 3] = np.where(mk, q[..., 3], 0)
                pieces.append((f"{base}_{j + 1}", f"{p.get('ko') or ''} {j + 1}(왼쪽부터)", q))
        else:
            pieces.append((p["name"], p.get("ko") or "", im))
    # 11-30 사용자 "레이어 순서가 원화랑 일치하지 않는 부분": 겹친 곳에서 원화와 맞는 파츠를 앞으로 → order·슬롯 순서
    # (zorder.py, 섬 나눈 뒤 조각까지, 애니 중 앞뒤 바꾸기는 안 건드림, 끄기 QWEN_ZORDER=0)
    try:
        import zorder
        if zorder.enabled() and len(pieces) > 1:
            zo, zrep = zorder.solve(src, [q for _, _, q in pieces], [n for n, _, _ in pieces])
            jwrite(out / "zorder.json", zrep)
            if zo != list(range(len(pieces))):
                pieces = [pieces[k] for k in zo]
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
        meta.append({"name": n, "ko": ko, "order": order, "x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
        owner[a > 128] = order
    owner[src[..., 3] <= 16] = -1
    np.save(out / "owner.npy", owner)
    jwrite(out / "layout.json", meta)
    union = np.zeros((H, W), bool)
    for _, _, im in pieces:
        union |= im[..., 3] > 128
    ys, xs = np.nonzero(union)
    yb = ys.max()
    low = ys >= yb - 0.03 * (yb - ys.min())
    rd = jread(out / "read.json", {})
    plan = {"subject": rd.get("caption_en") or rd.get("creature_ko") or "2D game monster",
            "style": "2D game monster illustration, clean dark outline, cel shading",
            "size": [W, H], "root": [float(np.median(xs[low])), float(yb)], "joints": [],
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
        d.text((x, y + 4), m["name"], fill=(240, 240, 240), font=font(18))
    sh.save(out / "parts_sheet.png")


# ───────────────────────── rig ─────────────────────────
def rig(out):
    r = subprocess.run([IMG_PY, str(ROOT / "spine_parts.py"), str(out / "source.png"), "--out", str(out), "--only", "rig"],
                       cwd=str(ROOT), env=dict(os.environ, PYTHONIOENCODING="utf-8"), capture_output=True, text=True, encoding="utf-8")
    (out / "rig_log.txt").write_text((r.stdout or "") + "\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    for ln in (r.stdout or "").splitlines()[-12:]:
        log("  " + ln)
    if r.returncode or not (out / "rig_project.json").exists():
        raise SystemExit(f"뼈 심기 실패: {(r.stderr or '')[-800:]}")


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
    # 11-30 사용자 "리깅은 자연스러운데 애니메이팅이 부자연스러워. 먼저 어떤 애니를 할지 정하고 승인받으면 진행":
    # 승인된 계획(anim_plan_ok.json)이 없으면 제안(anim_plan.json)만 쓰고 멈춘다(종료 코드 3). 끄기 QWEN_ANIM_GATE=0.
    ok = jread(out / "anim_plan_ok.json")
    if ok is None and os.environ.get("QWEN_ANIM_GATE", "1") not in ("0", "false", "off", "no"):
        bones = [b.get("name") for b in (jread(out / "rig_bones.json", {}) or {}).get("bones", [])]
        jwrite(out / "anim_plan.json", {"creature": rd.get("creature_ko", ""), "bones": bones,
                                        "anims": [{"name": a["name"], "ko": a.get("ko", ""), "how": a.get("how", ""),
                                                   "kind": a.get("kind", "")} for a in (rd.get("anims") or [])[:6]]})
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
    ed = spine_auto.anim_edit(out, S, req, {"anims": todo, "new_cut": False})
    new, done = spine_auto.apply(S, ed)
    if human_rig.anim_on() and S.get("human"):
        for n in new:
            done += [f"{n}: " + x for x in human_rig.post_anim(S, n, out, log=log)]
    jwrite(out / "rig_project.json", S)
    jwrite(out / "anim_edit.json", {"note": ed.get("note"), "new": new, "done": done})
    log(f"anim: {new} — {ed.get('note', '')}")
    return S


def seam(out):
    """틈만큼 파츠 늘리기(seam_fill, 늘 seam_base 원본에서) → rig.html."""
    sys.path.insert(0, str(ROOT))
    S = jread(out / "rig_project.json")
    if "limbNoPull" not in S or os.environ.get("QWEN_RIG_LIMB_PULL"):
        S["limbNoPull"] = os.environ.get("QWEN_RIG_LIMB_PULL", "0") == "0"
        jwrite(out / "rig_project.json", S)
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

    def frame(self, an, t, hide_props=False):
        if hide_props:   # 11-30 anim2: 틈 재기는 소품(봉 등 "prop" 파츠) 빼고 (몸과 봉 사이 좁은 빈 곳을 틈으로 세지 않게)
            u = self.p.ev(f"(() => {{ const k = S.parts; S.parts = k.filter(p => !p.prop); S.cur={json.dumps(an)}; t={t}; draw(); "
                          f"const u = cv.toDataURL('image/png'); S.parts = k; return u; }})()")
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
    rest = cap.frame(names[0], 0, props) if names else None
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
        meas = [cap.frame(an, i / FPS, True) for i in range(n)] if props else frames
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
