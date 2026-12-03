"""Rig stage of the spine-parts workflow (trimmed for qwen-spine-rig).

Only the bone stage is kept: given a folder that already has cut parts (layout.json, parts/*.png, plan.json, source.png),
the Claude model (via the `claude` CLI) places bones, checks them on a drawn overlay once, then joint caps and cast shadows.
Outputs: rig_bones.json, rig_bones.png, rig_project.json (+ parts updated by caps / shadows).

  python spine_parts.py <folder>/source.png --out <folder> --only rig

The original workflow (SAM cut, inpaint fill, review) is not part of this repository; qwen_pipeline.py replaces it with
Qwen-Image-Layered layers + Z-Image fill.
뼈 심기 단계(⑥)·관절 캡(⑦ step_caps)·드리운 그림자(⑧ step_shadows, 끄기 SPINE_SHADOWS=0) 원본 코드를 그대로 옮겼다.
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import settings  # noqa: E402

LLM = os.environ.get("SPINE_LLM") or settings.CLAUDE_MODEL
TOP_MODEL = os.environ.get("SPINE_TOP_MODEL", LLM)
FABLE = TOP_MODEL   # 예전 이름 (계획·검토 모델 자리), 지금은 LLM 과 같음


def cap_model(m):
    """11-22 부터 상한 없음: 짧은 이름(opus·sonnet·haiku)이나 빈 값은 SPINE_LLM 으로 올린다."""
    return TOP_MODEL if str(m or "").lower() in ("", "opus", "sonnet", "haiku") else m


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def on_white(a):
    rgb = a[..., :3].astype(np.float32)
    al = a[..., 3:4].astype(np.float32) / 255
    return (rgb * al + 255 * (1 - al)).astype(np.uint8)


def grid_image(a, out, step=50):
    """Fable 이 좌표를 정확히 읽게 눈금을 그린 확대본 (2배)."""
    img = Image.fromarray(on_white(a)).convert("RGB")
    s = 2 if max(img.size) < 1400 else 1
    img = img.resize((img.width * s, img.height * s), Image.LANCZOS)
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 14 * s // 2 + 6)
    except Exception:
        font = ImageFont.load_default()
    W, H = a.shape[1], a.shape[0]
    for x in range(0, W, step):
        d.line([(x * s, 0), (x * s, H * s)], fill=(255, 0, 180) if x % 100 == 0 else (255, 170, 220), width=1)
        if x % 100 == 0:
            d.text((x * s + 2, 2), str(x), fill=(200, 120, 0), font=font)
    for y in range(0, H, step):
        d.line([(0, y * s), (W * s, y * s)], fill=(255, 0, 180) if y % 100 == 0 else (255, 170, 220), width=1)
        if y % 100 == 0:
            d.text((2, y * s + 2), str(y), fill=(200, 120, 0), font=font)
    img.save(out)
    return s


def ask_fable(prompt, cwd, tag, model=FABLE):
    """claude -p 로 SPINE_LLM(기본 Fable, 11-22)에게 묻고 마지막 ```json 블록을 돌려준다."""
    model = cap_model(model)
    who = "오퍼스" if "opus" in model else ("Fable" if "fable" in model else model)
    log(f"{who} 에게 묻는 중 ({tag})")
    import shutil
    cmd = [shutil.which("claude") or "claude", "-p", prompt, "--model", model, "--allowedTools", "Read", "--output-format", "text"]
    r = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, encoding="utf-8", timeout=3600)
    txt = r.stdout or ""
    (Path(cwd) / f"opus_{tag}.txt").write_text(txt + "\n\n[stderr]\n" + (r.stderr or ""), encoding="utf-8")
    blocks = re.findall(r"```json\s*(.*?)```", txt, re.S)
    raw = blocks[-1] if blocks else txt[txt.find("{"): txt.rfind("}") + 1]
    try:
        return json.loads(raw)
    except Exception as e:
        try:
            return json.loads(fix_json(raw))
        except Exception:
            raise SystemExit(f"{who} 답에서 JSON 을 못 읽었어요: {e}\n{txt[:800]}")


def fix_json(raw):
    """모델 JSON 의 흔한 오타를 고친다: "name":"x":"" (11-13 Fable), 끝 쉼표, 줄 주석."""
    raw = re.sub(r'("[A-Za-z_]+"\s*:\s*"[^"]*")\s*:\s*""', r"\1", raw)
    raw = re.sub(r",\s*([}\]])", r"\1", raw)
    raw = re.sub(r"^\s*//.*$", "", raw, flags=re.M)
    return raw


BRIEF = {}   # spine_auto.py 가 넘긴 요청 분석·실행계획 (--brief brief.json, 11-16)


def _bodyplan():
    """11-24 몸 구조별 분절·자기 결 캡 (bodyplan.py). SPINE_BODYPLAN=1 일 때만 모듈, 아니면 None (기본 흐름 그대로)."""
    try:
        sys.path.insert(0, str(ROOT))
        import bodyplan
        return bodyplan if bodyplan.on() else None
    except Exception as e:
        log(f"몸 구조 모듈 못 불러옴(예전대로): {e!r}")
        return None


LIT_FILL = os.environ.get("SPINE_LIT_FILL", "1") != "0"   # 가려진 곳을 받는 파츠의 밝은(기본) 톤으로 (11-14, 끄기 0)


def cast_for(p, i, owner, a, vis, ink):
    """채우기 전: 앞 파츠(owner > i) 중 큰 것(실루엣 2%↑)이 이 파츠에 드리운 그림자 띠 (shading.cast_model). 없거나 끄면 None.
    작은 앞 파츠(손·리본)는 뺀다: 소매 입구 안쪽처럼 원래 어두운 속을 그림자로 잘못 봤다 (11-14 시험 그림 arm_r←hand_r)."""
    if not LIT_FILL or p.get("background"):
        return None
    sys.path.insert(0, str(ROOT))
    import shading
    sil = max(1, int((a[..., 3] > 16).sum()))
    ids, cnt = np.unique(owner[owner > i], return_counts=True)
    big = ids[cnt >= shading.BIG * sil]
    if not len(big):
        return None
    try:
        c = shading.cast_model(a, vis & (a[..., 3] >= 250), np.isin(owner, big), ink)
    except Exception as e:
        log(f"  {p['name']}: 그림자 띠 찾기 실패 {e}")
        return None
    if c is not None:
        log(f"  {p['name']}: 앞 파츠 그림자 띠 {c['px']}px (L {c['dl']:.0f} 어두움) → 채울 땐 밝은 톤으로")
    return c


EDGE_CLEAN = os.environ.get("SPINE_EDGE_CLEAN", "1") != "0"   # 11-19 경계 청소(edge_clean.py): 뒤 파츠 경계 띠·드리운 그림자 벗겨 채우고 바깥에만 외곽선, 끄기 0


def ink_lines(a):
    """그림의 외곽선 픽셀. 주변보다 확 어두운 가는 줄(블랙햇) + 아주 어두운 곳 중 가는 것만.
    11-14: '아주 어두움' 을 통째로 선으로 쳐서 검은 스타킹·옷 그늘(실루엣의 29%)이 선이 됐고,
    앞 파츠가 그 그늘 띠를 가져가고 뒤 파츠에선 지워져 경계가 뭉개졌다 → 5px 보다 두꺼운 어두운 면은 뺀다."""
    src_in = a[..., 3] > 16
    luma = (a[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)).astype(np.uint8)
    bh = cv2.morphologyEx(luma, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    dark = (src_in & (luma < int(os.environ.get("SPINE_INK_LUMA", "38")))).astype(np.uint8)
    thick = cv2.morphologyEx(dark, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (6, 6))) > 0
    return src_in & ((bh > int(os.environ.get("SPINE_INK_BH", "22"))) | ((dark > 0) & ~thick))


def write_spine(plan, meta, out, rig_bones=None):
    """Spine 4.2 JSON (Import Data 로 바로 읽힘): 파츠마다 슬롯·영역 첨부, 뼈는 오퍼스가 심은 뼈(rig_bones) 또는 계획의 pivot."""
    W, H = plan["size"]
    rx, ry = plan.get("root") or [W / 2, H]
    to_s = lambda x, y: (float(x - rx), float(ry - y))  # 스파인은 y 가 위
    bones = {"root": (0.0, 0.0, None)}
    for b in rig_bones or []:   # 오퍼스 뼈 (11-13 3단계): 이미 부모가 앞에 오게 정렬돼 있음
        if b["name"] != "root":
            bones[b["name"]] = (*to_s(b["px"], b["py"]), b.get("parent") or "root")
    for m in meta:
        b = m.get("bone") or m["name"]
        if b in bones:
            continue
        px, py = m.get("pivot") or [m["x"] + m["w"] / 2, m["y"] + m["h"] / 2]
        bones[b] = (*to_s(px, py), m.get("parent") or "root")
    # 부모가 없는 뼈는 root 로
    for b, (x, y, par) in list(bones.items()):
        if par and par not in bones:
            bones[b] = (x, y, "root")
    ordered, seen = [], set()

    def add(b):
        if b in seen:
            return
        par = bones[b][2]
        if par:
            add(par)
        seen.add(b); ordered.append(b)
    for b in bones:
        add(b)
    jb = []
    for b in ordered:
        x, y, par = bones[b]
        if par:
            pxy = bones[par]
            jb.append({"name": b, "parent": par, "x": round(x - pxy[0], 2), "y": round(y - pxy[1], 2)})
        else:
            jb.append({"name": b})
    slots, skin = [], {}
    sm = sorted(meta, key=lambda m: m["order"])
    M = {m["name"]: m for m in sm}
    last = {m["receiver"]: m["name"] for m in sm if m.get("kind") == "shadow"}   # 받는 파츠마다 클리핑이 끝나는 그림자 슬롯
    clipped = set()
    for m in sm:
        b = m.get("bone") or m["name"]
        cx, cy = to_s(m["x"] + m["w"] / 2, m["y"] + m["h"] / 2)
        bx, by = bones[b][0], bones[b][1]
        if m.get("kind") == "shadow":   # 드리운 그림자 (11-14): 받는 파츠 바로 위, 드리운 파츠 뼈, 곱하기, 받는 파츠 실루엣으로 클리핑
            R = m["receiver"]
            if R not in clipped:
                clipped.add(R)
                rb = (M.get(R) or {}).get("bone") or m.get("clip_bone") or "root"
                rbx, rby = bones[rb][0], bones[rb][1]
                cn = f"{R}__clip"
                verts = []
                for x, y in m["clip"]:
                    sx, sy = to_s(x, y)
                    verts += [round(sx - rbx, 2), round(sy - rby, 2)]
                slots.append({"name": cn, "bone": rb, "attachment": cn})
                skin[cn] = {cn: {"type": "clipping", "end": last[R], "vertexCount": len(m["clip"]), "vertices": verts}}
            slots.append({"name": m["name"], "bone": b, "attachment": m["name"], "blend": "multiply"})
        else:
            slots.append({"name": m["name"], "bone": b, "attachment": m["name"]})
        skin[m["name"]] = {m["name"]: {"x": round(cx - bx, 2), "y": round(cy - by, 2), "width": m["w"], "height": m["h"]}}
    data = {"skeleton": {"spine": "4.2.00", "images": "./parts/", "width": W, "height": H},
            "bones": jb, "slots": slots, "skins": [{"name": "default", "attachments": skin}], "animations": {}}
    data = line_bones_json(data, out)
    (out / "skeleton.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def line_bones_json(J, out):
    """점 뼈 → 선 뼈 (line_bones.py, 11-18 아트방 피드백). 끄기 SPINE_LINE_BONES=0, 실패하면 점 뼈 그대로."""
    try:
        sys.path.insert(0, str(ROOT))
        import line_bones
        if not line_bones.enabled():
            return J
        return line_bones.convert(J, out, log=log)
    except Exception as e:
        log(f"선 본 바꾸기 실패, 점 뼈로 둠: {e!r}")
        return J


def respine_anim(out, S, W, H):
    """skeleton_anim.json 의 뼈·슬롯·첨부만 rig_project 로 새로 (애니 키는 그대로) — 선 뼈였으면 키를 점 뼈로 되돌린 뒤 다시 선 뼈로."""
    sa_ = out / "skeleton_anim.json"
    if not sa_.exists():
        return
    try:
        J = json.loads(sa_.read_text(encoding="utf-8"))
        try:
            sys.path.insert(0, str(ROOT))
            import line_bones
            J["animations"] = line_bones.unconvert_anims(J)
        except Exception as e:
            log(f"선 본 애니 되돌리기 실패: {e!r}")
        J["bones"], J["slots"], J["skins"] = spine_from_project(S, W, H)
        J = line_bones_json(J, out)
        sa_.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        log(f"skeleton_anim.json 못 고침: {e}")


# ───────────────────────── ⑥ 뼈 심기 (오퍼스) ─────────────────────────
RIG_MODEL = os.environ.get("SPINE_RIG_MODEL", LLM)


RIG_PROMPT = """You are a senior Spine 2D rigger (stage 2 of 3). The image is already cut into rigid parts and the hidden areas were
inpainted. Another planner chose the joints; YOU place the bones on the finished parts. An animator will animate your skeleton next.
Subject: {subject}. Style: {style}.

Read with the Read tool:
- {source}  (original, {W}x{H} px, transparent background)
- {grid}    (same on white with a coordinate grid, {scale}x enlarged; labels are ORIGINAL pixel coords)
- {sheet}   (each finished part alone; magenta tint = newly generated pixels)
{extra}
Parts (back→front; box = x,y,w,h in original px; parts are rigid images, no mesh):
{parts}
(+rigid = a hard object such as a weapon, tool or staff: ONE bone, no chain. +generated = an EXTRA part the pipeline drew because the
source does not show it, e.g. the far arm hidden behind the body: rig it like its visible counterpart, e.g. 3 bones for an arm.)
Joints the planner chose to articulate: {joints}
Ground/root point: {root}

Place bones in ORIGINAL pixel coords (x right, y DOWN):
- One bone per independently moving part (or group of parts that always move together). Every part goes on exactly one bone.
- A bone's pivot (px,py) = the point it rotates around relative to its parent: put it exactly on the joint, i.e. in the OVERLAP
  between the parent part and the child part (shoulder socket, elbow, neck base, hip socket, knee, wheel hub/axle, hinge of a lid,
  base of a tail/ear/hair lock, stem base of a leaf cluster, grip point of a held prop). Never at a part's center unless it spins
  around its center (wheel, fan, gem).
- Hierarchy: root → a body/hip bone near the center of mass → spine/torso → neck/head; limbs chain shoulder→elbow→hand,
  hip→knee→foot; held props are children of the holding hand's bone; hair, ears, hats, capes, skirts, tails are children of the
  part they hang from. For a plant: trunk → branches → leaves. For a vehicle: body → wheels/doors. Background stays on root.
- Use the joints list, but fix it if the finished parts show it is wrong (e.g. a joint point outside both parts).
- A bone may have no part only if it is a useful grouping parent (e.g. "hip" carrying torso and both legs) or a CHAIN link (below).
- STRANDS (11-22, like the studio's artists): every swaying strand part (hair lock, twintail, ponytail, braid, ribbon tail, scarf end,
  loose sleeve flare, skirt panel, cape, tail, long ear) gets a bone CHAIN of 3-6 links along its centerline from root to tip:
  the first bone (pivot at the root where it hangs from its parent) carries the part; the next links carry NO part, each is the
  child of the previous, named <first>_2, <first>_3 ..., pivots ON the strand's centerline spaced evenly, the last one ~1/(links)
  before the tip. Short strands 3 links, long ones (> ~1/3 of the picture) 5-6. The part's mesh is weighted along the chain,
  so the strand bends smoothly instead of rotating rigidly. Do NOT put another part on a chain link.
- FACE: eyes, eyebrows, mouth (and eyelashes) each get their own bone, child of the head bone; the eye bone pivot sits at the eye's
  vertical center (a scaleY toward 0 then closes the eye for a blink), brow pivot at the brow center, mouth pivot at its center.
{prev}
Answer with 1-3 short Korean lines (how you rigged it) and ONE ```json block:
{{"bones":[{{"name":"hip","ko":"골반","parent":"root","px":0,"py":0}}], "parts":{{"<part name>":"<bone name>"}}, "note":"한국어 한 줄"}}
"bones" excludes root (root is fixed at the ground point). Parents must be "root" or another bone in the list. snake_case names."""


RIG_CHECK = """
You rigged this before (JSON below). Now ALSO read {overlay}: your skeleton drawn over the image (cyan lines = bone from parent pivot
to child pivot, dots = pivots, labels = bone names, part outlines tinted by bone). Check every pivot sits on its real joint and every
part is on the right bone; output the COMPLETE corrected rig in the same JSON format (unchanged if it is already right).
Previous rig: {rig}
"""


def rig_overlay(a, bones, parts, out, path):
    """뼈를 원본 위에 그린 그림 (오퍼스 확인용·폰 전송용)."""
    H, W = a.shape[:2]
    s = 2 if max(H, W) < 900 else 1
    img = Image.fromarray(on_white(a)).resize((W * s, H * s), Image.LANCZOS).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    try:
        font = settings.font(13 if s == 1 else 22, bold=True)
    except Exception:
        font = ImageFont.load_default()
    pal = [(255, 80, 160), (80, 200, 255), (255, 200, 60), (120, 230, 120), (190, 130, 255), (255, 130, 80), (60, 220, 200)]
    bi = {b["name"]: i for i, b in enumerate(bones)}
    for p in parts:
        c = pal[bi.get(p["bone"], 0) % len(pal)]
        d.rectangle([p["x"] * s, p["y"] * s, (p["x"] + p["w"]) * s, (p["y"] + p["h"]) * s], outline=c + (150,), width=1)
    B = {b["name"]: b for b in bones}
    shapes = {}
    try:   # 선 본(11-18): 뼈마다 길쭉한 물방울(시작 = 축, 끝 = 길이), 점 뼈는 동그라미
        sys.path.insert(0, str(ROOT))
        import line_bones
        shapes = line_bones.bone_shapes(bones, out / "parts", [p for p in parts if p.get("bone") in B]) if line_bones.enabled() else {}
    except Exception as e:
        log(f"선 본 그림 못 그림(점으로): {e!r}")
    for b in bones:
        par = B.get(b.get("parent"))
        if par:
            d.line([par["px"] * s, par["py"] * s, b["px"] * s, b["py"] * s], fill=(0, 170, 255, 120 if shapes else 230), width=(1 if shapes else 2) * s)
    for b in bones:
        th, L = shapes.get(b["name"], (0.0, 0.0))
        if L > 0:
            x, y = b["px"] * s, b["py"] * s
            ux, uy = math.cos(math.radians(th)), math.sin(math.radians(th))
            w = min(9.0, max(4.0, 0.12 * L)) * s
            poly = [(x + ux * L * s, y + uy * L * s)]
            for k in range(0, 181, 15):   # 뿌리 쪽 반원 + 끝으로 모이는 물방울
                a = math.radians(th + 90 + k)
                poly.append((x + math.cos(a) * w, y + math.sin(a) * w))
            d.polygon(poly, fill=(0, 120, 255, 150), outline=(0, 0, 0, 255))
    for b in bones:
        x, y, r = b["px"] * s, b["py"] * s, (4 if shapes.get(b["name"], (0, 0))[1] > 0 or not shapes else 6) * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 210, 0, 255) if (b["name"] == "root" or (shapes and not shapes.get(b["name"], (0, 0))[1])) else (0, 120, 255, 255), outline=(0, 0, 0))
        d.text((x + r + 2, y - r - 2), b["name"], fill=(0, 0, 0), font=font, stroke_width=2, stroke_fill=(255, 255, 255))
    img.save(path)
    return path


def step_rig(plan, a, out, checks=1):
    """오퍼스가 완성된 파츠를 보고 뼈를 심는다 → rig_bones.json·rig_project.json·skeleton.json·rig_bones.png (11-13 사용자 3단계)."""
    meta = [m for m in json.loads((out / "layout.json").read_text(encoding="utf-8")) if m.get("kind") != "shadow"]
    W, H = plan["size"]
    root = plan.get("root") or [W / 2, H]
    gp = out / "grid.png"
    s = grid_image(a, gp)
    parts_txt = "\n".join(f"- {m['name']} ({m.get('ko') or ''}) order {m['order']} box {m['x']},{m['y']},{m['w']}x{m['h']}"
                          + (" +generated" if m.get("generated_px") else "") + (" +rigid" if m.get("rigid") else "")
                          + (f" | planner hint pivot {m['pivot']}" if m.get("pivot") else "")
                          for m in sorted(meta, key=lambda m: m["order"]))
    base = dict(subject=plan.get("subject") or "2D character", style=plan.get("style") or "2D game art", source=out / "source.png",
                grid=gp, scale=s, sheet=out / "parts_sheet.png", W=W, H=H, parts=parts_txt, root=[round(v) for v in root],
                joints=json.dumps(plan.get("joints") or "(none listed; infer from the parts)", ensure_ascii=False),
                extra=f"- {out / 'seg.png'} (segmentation map, 2x)\n" if (out / "seg.png").exists() else "")
    names = {m["name"] for m in meta}
    rig = None
    human = None
    try:   # 11-24 사람 리거 규칙 (human_rig.py, 끄기 SPINE_HUMAN_RIG=0)
        sys.path.insert(0, str(ROOT))
        import human_rig
        human = human_rig if human_rig.rig_on() else None
    except Exception as e:
        log(f"사람 리거 규칙 못 불러옴(예전대로): {e!r}")
    info = None
    for r in range(1 + max(0, checks)):
        prev = "" if rig is None else RIG_CHECK.format(overlay=out / "rig_bones.png", rig=json.dumps(
            {**rig, "bones": [b for b in rig["bones"] if not b.get("ik_target")], "human": None}, ensure_ascii=False))
        log(f"뼈 심기(오퍼스) {'확인 ' + str(r) if r else ''}".strip())
        rp = RIG_PROMPT.format(prev=prev, **base)
        if human:
            rp = rp.replace("a bone CHAIN of 3-6 links", "a bone CHAIN of 2-3 links").replace(
                "Short strands 3 links, long ones (> ~1/3 of the picture) 5-6.", "Use 3 links (2 for short ones), never more.")
            rp += "\n" + human.RIG_RULES
        if BRIEF.get("rig_text"):   # 요청 분석·실행계획의 뼈 부분 (11-16)
            rp += "\n\nExecution plan from the request analysis (the bones must make these planned motions possible):\n" + BRIEF["rig_text"]
        _bp = _bodyplan()
        if _bp:   # 11-24 몸 구조별 뼈: 이어진 큰 몸은 사슬 2~3마디(가중치 메시), 공 관절 축 (SPINE_BODYPLAN=1)
            rp += "\n" + _bp.rig_rules(plan.get("body_plan") or BRIEF.get("body_plan"))
        ans = ask_fable(rp, out, f"rig_{r}", model=RIG_MODEL)
        bones, bad = fix_bones(ans.get("bones") or [], root, W, H)
        pmap = {k: v for k, v in (ans.get("parts") or {}).items() if k in names}
        if _bp:
            try:
                bones = _bp.mark_chains(ans.get("bones"), bones, pmap, log=log)
            except Exception as e:
                log(f"  몸 사슬 표시 실패: {e!r}")
        if not bones:
            log(f"  오퍼스 뼈를 못 읽음: {bad}")
            if rig is None:
                raise SystemExit("오퍼스 뼈 심기 실패")
            break
        B = {b["name"] for b in bones}
        for m in meta:   # 뼈가 빠진 파츠: 계획 힌트 → 가장 가까운 뼈
            if pmap.get(m["name"]) not in B:
                hint = m.get("bone")
                if hint in B:
                    pmap[m["name"]] = hint
                else:
                    cx, cy = m["x"] + m["w"] / 2, m["y"] + m["h"] / 2
                    pmap[m["name"]] = min(bones, key=lambda b: (b["px"] - cx) ** 2 + (b["py"] - cy) ** 2)["name"]
                bad.append(f"{m['name']} 뼈 없음→{pmap[m['name']]}")
        try:   # 가닥 사슬 (11-22 REPORT 2번): 흔들릴 가닥 파츠에 사슬 뼈가 없으면 중심선 따라 3~6마디를 만들어 메시가 휘게
            bones = ensure_chains(bones, pmap, meta, out, bad, max_links=3 if human else 6)
        except Exception as e:
            log(f"  가닥 사슬 못 만듦: {e!r}")
        info = None
        if human:   # 팔다리 3뼈·부속 ≤3마디·부모 = 붙은 파츠·IK·physics (11-24)
            try:
                bones, info = human.normalize(bones, pmap, meta, out, (W, H), log=log, path_fn=strand_path)
            except Exception as e:
                import traceback
                log(f"  사람 리거 규칙 실패(예전 뼈로): {e!r}\n{traceback.format_exc()[-600:]}")
                info = None
        rig = {"bones": [b for b in bones if b["name"] != "root"], "parts": pmap, "note": ans.get("note", ""), **({"human": info} if info else {})}
        if bad:
            log("  고친 점:", "; ".join(bad))
        parts = [{"name": m["name"], "ko": m.get("ko") or "", "bone": pmap[m["name"]], "x": m["x"], "y": m["y"], "w": m["w"], "h": m["h"],
                  **({"prop": True} if m.get("rigid") else {}), **({"extra": True} if m.get("extra") else {})}
                 for m in sorted(meta, key=lambda m: m["order"])]
        rig_overlay(a, bones, parts, out, out / "rig_bones.png")
    (out / "rig_bones.json").write_text(json.dumps(rig, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "caps_base" / "bones0.json").unlink(missing_ok=True)   # 새 뼈 → 관절 캡은 이 뼈 기준으로 다시 (step_caps)
    # 레이아웃·스파인 JSON 도 오퍼스 뼈로
    Bd = {b["name"]: b for b in bones}
    for m in meta:
        b = Bd[pmap[m["name"]]]
        m["bone"], m["parent"], m["pivot"] = b["name"], b.get("parent"), [b["px"], b["py"]]
    (out / "layout.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    write_spine(plan, meta, out, rig_bones=bones)
    # 리깅 페이지 프로젝트: 이미 애니가 있으면 남아 있는 뼈의 키만 살린다
    pj = out / "rig_project.json"
    old = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
    anims = {}
    for n, A in (old.get("anims") or {}).items():
        kb = {bn: ks for bn, ks in A.get("bones", {}).items() if bn in Bd}
        if kb:
            anims[n] = {**A, "bones": kb}
    S = {"bones": {b["name"]: {"name": b["name"], "parent": b.get("parent"), "px": b["px"], "py": b["py"],
                               **({"chain": b["chain"]} if b.get("chain") else {}),
                               **{k: b[k] for k in ("limb", "ik_target") if b.get(k)}} for b in bones},
         "parts": parts, "anims": anims, "cur": next(iter(anims), "idle"), "rev": int(time.time() * 1000)}
    if info:
        S["human"] = info
    pj.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        sys.path.insert(0, str(ROOT))
        import rig_page
        rig_page.build(out, S)
    except Exception as e:
        log(f"리깅 페이지 못 만듦: {e}")
    log(f"뼈 심기 끝: 뼈 {len(bones) - 1}개 — {rig['note']}")
    return S


# ───────────── 가닥 사슬 (11-22 REPORT 2번) ─────────────
# 팀 리그는 머리·리본·소매·치마를 가닥마다 긴 사슬(3~19마디)로 휘게 한다. 예전 우리 결과는 사슬 뼈를 애니 단계에서 만들어도 파츠가
# 뿌리 뼈에만 붙어 통째로 돌았다(잎·트윈테일이 딱딱하게 돎). 여기서 사슬 뼈마다 "chain": 파츠 이름 을 달면 메시 가중치
# (mesh_skin.chain_weights·rig_template meshW)가 파츠 길이를 따라 사슬 뼈에 나눠 준다. 끄기 SPINE_CHAINS=0.
STRAND_RE = re.compile(r"(hair|twintail|twin_tail|ponytail|pony_tail|braid|lock|strand|bang|ribbon|tassel|sleeve|skirt|cape|cloak|"
                       r"scarf|mantle|tail|sash|streamer|ahoge|feather|frill|tie_end|ear_long|leaf|leaves|vine|flag|tentacle)")


NOT_STRAND_RE = re.compile(r"(head|face|band|clip|pin|ornament|eye|brow|mouth|arm|hand|thigh|shin|leg|foot|feet|calf|knee|waist|torso|"
                           r"chest|body|pelvis|hip|neck|finger|toe|boot|shoe|horn|weapon|staff|sword|spear|wand|gun|axe|shield|wheel)")


CHAINS = os.environ.get("SPINE_CHAINS", "1") != "0"


def strand_path(alpha, x0, y0, root):
    """파츠 알파(그림 칸) 안에서 뿌리에 가장 가까운 점부터 측지로 가장 먼 끝까지 중심선(두꺼운 곳을 따라감) 점들 (원본 좌표), 두께 중앙값."""
    import heapq
    m = (alpha > 64).astype(np.uint8)
    if m.sum() < 30:
        return None, 0.0
    sc = 1
    if max(m.shape) > 260:   # 큰 파츠는 줄여서 (다익스트라가 느려서)
        sc = max(m.shape) / 260.0
        m = (cv2.resize(m, (max(2, int(m.shape[1] / sc)), max(2, int(m.shape[0] / sc))), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
    h, w = m.shape
    dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None, 0.0
    r = (np.array(root, float) - [x0, y0]) / sc
    k = int(np.argmin((xs - r[0]) ** 2 + (ys - r[1]) ** 2))
    sx, sy = int(xs[k]), int(ys[k])
    INF = 1e18
    dist = np.full((h, w), INF); dist[sy, sx] = 0
    cost = 1.0 + 3.0 / (1.0 + dt)
    pq = [(0.0, sy, sx)]
    prev = {}
    nb = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (1, 1, 1.414)]
    while pq:
        d, y, x = heapq.heappop(pq)
        if d > dist[y, x]:
            continue
        for dy, dx, L in nb:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and m[yy, xx]:
                nd = d + L * cost[yy, xx]
                if nd < dist[yy, xx]:
                    dist[yy, xx] = nd; prev[(yy, xx)] = (y, x); heapq.heappush(pq, (nd, yy, xx))
    fin = np.where(dist < INF, dist, -1)
    ey, ex = np.unravel_index(int(np.argmax(fin)), fin.shape)
    path = [(ex, ey)]
    cur = (int(ey), int(ex))
    while cur in prev:
        cur = prev[cur]; path.append((cur[1], cur[0]))
    path = (np.array(path[::-1], float) + 0.5) * sc + [x0, y0]
    if len(path) >= 7:   # 계단 줄이기
        k_ = 5
        sm = np.array([path[max(0, i - k_):i + k_ + 1].mean(0) for i in range(len(path))])
        sm[0], sm[-1] = path[0], path[-1]
        path = sm
    thick = float(np.median(dt[m > 0])) * 2 * sc
    return path, thick


def ensure_chains(bones, pmap, meta, out, bad, max_links=6):
    """가닥 파츠(이름·모양)마다 사슬이 없으면 중심선 따라 3~6마디 사슬 뼈를 만든다.
    이미 파츠 없는 외줄 자식 뼈가 있으면(리거가 만든 사슬) 그 뼈들에 chain 표시만."""
    if not CHAINS:
        return bones
    B = {b["name"]: b for b in bones}
    kids = {}
    for b in bones:
        kids.setdefault(b.get("parent"), []).append(b["name"])
    used = set(pmap.values())
    on_bone = {}
    for n, bn in pmap.items():
        on_bone.setdefault(bn, []).append(n)
    made = []
    for m in meta:
        n = m["name"]; bn = pmap.get(n)
        if not bn or bn == "root" or bn not in B or len(on_bone.get(bn, [])) != 1 or m.get("rigid"):
            continue   # 12-03: 딱딱한 소품(렌치·칼·지팡이)은 길쭉해도 가닥이 아님 — 사슬을 달면 밧줄처럼 휨
        low = n.lower()
        cur, ch = bn, []
        while True:   # 리거가 만든 사슬: 파츠 없는 외줄 자식
            free = [k for k in kids.get(cur, []) if k not in used]
            if len(free) != 1 or kids.get(free[0]) and any(k in used for k in kids.get(free[0], [])):
                break
            cur = free[0]; ch.append(cur)
        named = bool(STRAND_RE.search(low)) and not NOT_STRAND_RE.search(low)
        if ch and (named or len(ch) >= 2):
            for c in ch:
                B[c]["chain"] = n
            made.append(f"{n}:{len(ch) + 1}마디(리거)")
            continue
        if ch:
            continue

        def has_parts_below(x):
            return any(k in used or has_parts_below(k) for k in kids.get(x, []))
        if has_parts_below(bn) or NOT_STRAND_RE.search(low):   # 가닥은 끝 뼈(밑에 파츠 없음)이고 팔다리·몸통이 아님
            continue
        png = out / "parts" / f"{n}.png"
        if not png.exists():
            continue
        al = np.array(Image.open(png).convert("RGBA"))[..., 3]
        if al.shape[1] != m["w"] or al.shape[0] != m["h"]:
            al = cv2.resize(al, (m["w"], m["h"]), interpolation=cv2.INTER_AREA)
        path, thick = strand_path(al, m["x"], m["y"], (B[bn]["px"], B[bn]["py"]))
        if path is None or len(path) < 4:
            continue
        seg = np.hypot(*np.diff(path, axis=0).T)
        L = float(seg.sum())
        if L < 40 or not ((named and L >= 2.0 * max(thick, 1.0)) or L >= 4.0 * max(thick, 1.0)):
            continue
        k = int(np.clip(round(L / 55.0), min(3, max_links), max_links))   # 마디 수 (뿌리 뼈 포함, 11-24 사람 리그는 ≤3)
        cum = np.concatenate([[0], np.cumsum(seg)])
        prevn = bn
        for i in range(1, k):
            s_ = L * i / k
            j = int(min(max(np.searchsorted(cum, s_), 1), len(path) - 1))
            u = (s_ - cum[j - 1]) / max(1e-6, cum[j] - cum[j - 1])
            px, py = path[j - 1] + (path[j] - path[j - 1]) * u
            nm = f"{bn}_{i + 1}"
            while nm in B:
                nm += "x"
            nb_ = {"name": nm, "ko": f"{m.get('ko') or n} {i + 1}마디", "parent": prevn, "px": round(float(px), 1),
                   "py": round(float(py), 1), "chain": n}
            bones.append(nb_); B[nm] = nb_; kids.setdefault(prevn, []).append(nm); prevn = nm
        made.append(f"{n}:{k}마디")
    if made:
        log(f"  가닥 사슬: {', '.join(made)}")
    return bones


def fix_bones(raw, root, W, H):
    """오퍼스 뼈 검사: 이름 중복·없는 부모·고리·그림 밖 좌표를 고치고 부모가 앞에 오게 정렬 (root 포함해 돌려줌)."""
    bad, B = [], {"root": {"name": "root", "parent": None, "px": float(root[0]), "py": float(root[1])}}
    for b in raw:
        try:
            n = re.sub(r"[^a-z0-9_]", "_", str(b["name"]).lower()).strip("_")
            px = float(min(max(float(b["px"]), -0.1 * W), 1.1 * W)); py = float(min(max(float(b["py"]), -0.1 * H), 1.1 * H))
        except (KeyError, TypeError, ValueError):
            bad.append(f"읽을 수 없는 뼈 {b}"); continue
        if not n or n == "root" or n in B:
            continue
        B[n] = {"name": n, "ko": b.get("ko", ""), "parent": str(b.get("parent") or "root"), "px": round(px, 1), "py": round(py, 1)}
    for b in B.values():
        if b["parent"] is not None and b["parent"] not in B:
            bad.append(f"{b['name']} 부모 {b['parent']} 없음→root"); b["parent"] = "root"
    out, seen = [], set()

    def add(n, path=()):
        if n in seen:
            return
        if n in path:   # 고리
            B[n]["parent"] = "root"; bad.append(f"{n} 고리→root")
        par = B[n]["parent"]
        if par and par not in seen:
            add(par, path + (n,))
        if n not in seen:
            seen.add(n); out.append(B[n])
    for n in list(B):
        add(n)
    return (out if len(out) > 1 else []), bad


# ───────────────────────── ⑦ 관절 캡 ─────────────────────────
# 파츠는 메시 없는 딱딱한 그림이라 관절을 돌리면 자른 선에서 파츠가 딱 끝나 배경이 뚫린다 (11-14 분석: 시험 그림 ±10도에
# 관절 합 925px). 생성 없이 원본 픽셀로 메운다: 뒤 파츠(order 작음)가 축 둘레 원 안의 앞 파츠 원본 픽셀을 함께 갖는다.
# 원은 축을 중심으로 돌아도 제자리라 자식이 돌아도 그 안은 늘 차 있고, 기본 자세에선 앞 파츠가 같은 픽셀로 덮어 모습이 같다.
# 축이 이음선 가운데에서 벗어나 있으면(시험 그림 무릎 21.6px·발목 31.6px) 원이 커지거나 이음선을 못 덮어, 먼저 축을 이음선 가운데로 옮긴다.
CAP_MOVE = float(os.environ.get("SPINE_CAP_MOVE", "0.15"))         # 축이 이음선 가운데에서 이음선 길이의 이 비율보다 멀면 옮김


CAP_MOVE_MAX = float(os.environ.get("SPINE_CAP_MOVE_MAX", "0.4"))  # 이보다 멀면 일부러 다른 데 둔 축(머리카락 뿌리·턱 밑 목 등)으로 보고 둠


# (0.6 으로 시험하니 머리 축이 턱 밑에서 옷깃으로 43px 내려가 ±20도 틈이 2→104px 로 늘었다, 11-14)
CAP_RMAX = float(os.environ.get("SPINE_CAP_RMAX", "64"))           # 캡 원 반지름 상한(px)


CAP_ALPHA = 250   # 반투명 가장자리는 넣지 않는다: 앞 파츠 반투명(240대) 밑에 깔리면 기본 자세가 최대 11/255 진해졌다


def joint_seam(owner, ci, pi, pivot):
    """두 파츠(owner 번호 ci·pi)가 맞닿는 이음선 중 축에 가장 가까운 덩어리.
    돌려줌: 이음선 픽셀, 가운데, 길이(주성분 방향 폭), 곧은지(가운데가 선 위에 있는지 — 얼굴을 감싸는 앞머리 같은 굽은 선이면 아님)."""
    k3 = np.ones((3, 3), np.uint8)
    mc, mp = (owner == ci).astype(np.uint8), (owner == pi).astype(np.uint8)
    bd = ((cv2.dilate(mc, k3) > 0) & (mp > 0)) | ((cv2.dilate(mp, k3) > 0) & (mc > 0))
    if bd.sum() < 8:
        return None
    _, lab = cv2.connectedComponents(cv2.dilate(bd.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
    ys, xs = np.where(bd)
    d = np.hypot(xs - pivot[0], ys - pivot[1])
    sel = lab[ys, xs] == lab[ys[d.argmin()], xs[d.argmin()]]
    xs, ys = xs[sel], ys[sel]
    if len(xs) < 8:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    pr = (pts - c) @ vt[0]
    L = float(pr.max() - pr.min()) + 1
    dc = np.hypot(xs - c[0], ys - c[1])
    return {"xs": xs, "ys": ys, "center": (float(c[0]), float(c[1])), "len": L, "px": int(len(xs)),
            "straight": bool(dc.min() <= max(3.0, 0.15 * L)), "on": (float(xs[dc.argmin()]), float(ys[dc.argmin()]))}


def spine_from_project(S, W, H):
    """rig_template.html 의 spineJSON() 과 같은 뼈·슬롯·첨부 (애니 없이)."""
    order, seen = [], set()

    def add(n):
        if n in seen or n not in S["bones"]:
            return
        p = S["bones"][n].get("parent")
        if p:
            add(p)
        seen.add(n); order.append(n)
    for n in S["bones"]:
        add(n)
    B = S["bones"]
    bones = [{"name": n} if not B[n].get("parent") else
             {"name": n, "parent": B[n]["parent"], "x": round(B[n]["px"] - B[B[n]["parent"]]["px"], 2),
              "y": round(-(B[n]["py"] - B[B[n]["parent"]]["py"]), 2)} for n in order]
    slots = []
    att = {}
    pb = {p["name"]: p["bone"] for p in S["parts"]}
    reg = lambda q, b: {q["name"]: {"x": round(q["x"] + q["w"] / 2 - B[b]["px"], 2), "y": round(-(q["y"] + q["h"] / 2 - B[b]["py"]), 2),
                                   "width": q["w"], "height": q["h"]}}
    for p in S["parts"]:
        slots.append({"name": p["name"], "bone": p["bone"], "attachment": p["name"]})
        att[p["name"]] = reg(p, p["bone"])
        shs = [s for s in S.get("shadows") or [] if s["receiver"] == p["name"] and pb.get(s["caster"]) in B]
        if shs:   # 드리운 그림자 (11-14): 받는 파츠 뼈에 클리핑, 그림자는 드리운 파츠 뼈·곱하기
            cn = f"{p['name']}__clip"
            rb = B[p["bone"]]
            slots.append({"name": cn, "bone": p["bone"], "attachment": cn})
            att[cn] = {cn: {"type": "clipping", "end": shs[-1]["name"], "vertexCount": len(shs[0]["clip"]),
                            "vertices": [round(v, 2) for x, y in shs[0]["clip"] for v in (x - rb["px"], -(y - rb["py"]))]}}
            for s in shs:
                cb = pb[s["caster"]]
                slots.append({"name": s["name"], "bone": cb, "attachment": s["name"], "blend": "multiply"})
                att[s["name"]] = reg(s, cb)
    return bones, slots, [{"name": "default", "attachments": att}]


def step_caps(out):
    """뼈가 정해진 뒤 관절 캡 (11-14): ① 부모-자식 뼈의 파츠가 맞닿는 이음선을 찾아 축이 많이 벗어났으면 이음선 가운데로
    ② 뒤 파츠가 축 둘레 원(반지름 ≈ 이음선 길이 절반) 안의 앞 파츠 원본 픽셀을 함께 갖게 → 파츠 PNG·layout·skeleton·rig_project·rig.html 갱신.
    원래 내보낸 파츠는 caps_base/ 에 두고 늘 거기서 다시 만든다(뼈를 다시 심어도 캡이 쌓이지 않게)."""
    import shutil
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    a = np.array(Image.open(out / "source.png").convert("RGBA"))
    H, W = a.shape[:2]
    owner = np.load(out / "owner.npy")
    owner[a[..., 3] <= 16] = -1
    order = [p["name"] for p in sorted(plan["parts"], key=lambda p: p["order"])]
    idx = {n: i for i, n in enumerate(order)}
    pj, rb = out / "rig_project.json", out / "rig_bones.json"
    S = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else None
    rig = json.loads(rb.read_text(encoding="utf-8")) if rb.exists() else None
    if S:   # 리깅 페이지·애니 단계가 고친 뼈까지 담긴 최신 뼈
        bones = {n: dict(b) for n, b in S["bones"].items()}
        pmap = {p["name"]: p["bone"] for p in S["parts"]}
    elif rig:
        root = plan.get("root") or [W / 2, H]
        bones = {"root": {"name": "root", "parent": None, "px": float(root[0]), "py": float(root[1])}}
        bones.update({b["name"]: dict(b) for b in rig["bones"]})
        pmap = dict(rig["parts"])
    else:
        log("관절 캡: 뼈가 없어 건너뜀 (rig_project.json·rig_bones.json 없음)")
        return None
    drop_shadows(out)   # 캡이 파츠를 새로 쓰면 그림자 결과는 낡음 → step_shadows 가 다시 (11-14)
    if S:
        S["shadows"] = []
    base = out / "caps_base"
    if not (base / "layout.json").exists():
        (base / "parts").mkdir(parents=True, exist_ok=True)
        for f in (out / "parts").glob("*.png"):
            shutil.copy2(f, base / "parts" / f.name)
        shutil.copy2(out / "layout.json", base / "layout.json")
    b0 = base / "bones0.json"   # 캡 전 축 (다시 돌려도 처음 축 기준으로 얼마나 옮겼는지 보고)
    if not b0.exists():
        b0.write_text(json.dumps({n: [b["px"], b["py"]] for n, b in bones.items()}), encoding="utf-8")
    bones0 = json.loads(b0.read_text(encoding="utf-8"))
    pos0 = {m["name"]: m for m in json.loads((base / "layout.json").read_text(encoding="utf-8"))}
    layers = {}
    for n in order:
        m, f = pos0.get(n), base / "parts" / f"{n}.png"
        if not m or not f.exists():
            continue
        L = np.zeros((H, W, 4), np.uint8)
        im = np.array(Image.open(f).convert("RGBA"))
        x0, y0 = int(m["x"]), int(m["y"])
        h, w = min(im.shape[0], H - y0), min(im.shape[1], W - x0)
        L[y0:y0 + h, x0:x0 + w] = im[:h, :w]
        layers[n] = L
    bp = {}
    for n, b in pmap.items():
        if n in layers and n in idx:
            bp.setdefault(b, []).append(n)

    # ① 이음선 찾기·축 옮기기
    pairs, moved, kept = [], [], []
    for b, bn in bones.items():
        if b not in bp:
            continue
        pp = bn.get("parent")
        while pp and pp not in bp:   # 부모 뼈에 파츠가 없으면(묶음 뼈) 조상으로
            pp = (bones.get(pp) or {}).get("parent")
        if not pp:
            continue
        piv = (float(bn["px"]), float(bn["py"]))
        cand = []
        for cn in bp[b]:
            for pn in bp[pp]:
                s = joint_seam(owner, idx[cn], idx[pn], piv)
                if s:
                    cand.append((cn, pn, s))
        if not cand:
            continue
        s = max(cand, key=lambda t: t[2]["px"])[2]
        off = float(np.hypot(piv[0] - s["center"][0], piv[1] - s["center"][1]))
        if off > CAP_MOVE * s["len"]:
            if s["straight"] and off <= CAP_MOVE_MAX * s["len"]:
                nx, ny = s["center"]
                if a[min(H - 1, int(round(ny))), min(W - 1, int(round(nx))), 3] <= 16:
                    nx, ny = s["on"]
                bn["px"], bn["py"] = round(nx, 1), round(ny, 1)
                moved.append(f"{b} {off:.0f}px({100 * off / s['len']:.0f}%)")
            else:
                kept.append(f"{b} {off:.0f}px({100 * off / s['len']:.0f}%{'' if s['straight'] else ', 굽은 선'})")
        pairs.append((b, cand))
    if moved:
        log("관절 캡: 축을 이음선 가운데로 옮김 — " + ", ".join(moved))
    if kept:
        log("관절 캡: 이음선에서 멀지만 일부러 둔 축으로 보고 그대로 — " + ", ".join(kept))

    sys.path.insert(0, str(ROOT))
    import edges
    # ② 캡: 뒤 파츠가 원 안의 앞 파츠 원본 픽셀을 함께 갖는다 (자기 픽셀은 그대로, 실루엣 밖 X, 이음선에 이어진 덩어리만)
    k3 = np.ones((3, 3), np.uint8)
    srcok = a[..., 3] >= CAP_ALPHA
    added, cap_log, skipped = {}, [], []
    cap_own = None
    try:   # 11-24 자기 결 캡 (bodyplan.py, 켜기 SPINE_CAP_OWN=1, 기본 끔)
        import bodyplan as _bpc
        cap_own = _bpc if _bpc.cap_own() else None
    except Exception as e:
        log(f"자기 결 캡 못 불러옴(예전대로): {e!r}")
    if cap_own:
        log("관절 캡: 자기 결로 채움 (SPINE_CAP_OWN=1)")
    for b, cand in pairs:
        px, py = float(bones[b]["px"]), float(bones[b]["py"])
        for cn, pn, s in cand:
            back, front = (cn, pn) if idx[cn] < idx[pn] else (pn, cn)
            r = min(0.5 * s["len"] + 4, CAP_RMAX)
            if float(np.hypot(s["xs"] - px, s["ys"] - py).min()) > r:
                skipped.append(f"{back}←{front}")
                continue
            x0, x1 = max(0, int(px - r) - 1), min(W, int(px + r) + 2)
            y0, y1 = max(0, int(py - r) - 1), min(H, int(py + r) + 2)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            fr = ((xx - px) ** 2 + (yy - py) ** 2 <= r * r) & (owner[y0:y1, x0:x1] == idx[front]) & srcok[y0:y1, x0:x1]
            seam = np.zeros(fr.shape, np.uint8)
            ok = (s["xs"] >= x0) & (s["xs"] < x1) & (s["ys"] >= y0) & (s["ys"] < y1)
            seam[s["ys"][ok] - y0, s["xs"][ok] - x0] = 1
            n_, lab = cv2.connectedComponents(fr.astype(np.uint8), connectivity=8)
            touch = np.unique(lab[(cv2.dilate(seam, k3) > 0) & fr])
            fr = np.isin(lab, touch[touch > 0])
            reg = layers[back][y0:y1, x0:x1]
            need = fr & (reg[..., 3] < 255)
            if not need.any():
                continue
            # 자기 픽셀(반투명 포함)은 위에 그대로 두고 그 밑에 원본을 깐다
            A = reg[..., 3][need].astype(np.float32)[:, None] / 255
            src = a[y0:y1, x0:x1][need].astype(np.float32)
            if cap_own:   # 11-24 SPINE_CAP_OWN=1: 앞 파츠 원본(유령·선 조각) 대신 뒤 파츠 자기 결(선 뺀 제 색을 부드럽게 늘림)
                mg = int(r) + 8
                X0, Y0, X1, Y1 = max(0, x0 - mg), max(0, y0 - mg), min(W, x1 + mg), min(H, y1 + mg)
                nb = np.zeros((Y1 - Y0, X1 - X0), bool); nb[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0] = need
                own = cap_own.own_fill(layers[back][Y0:Y1, X0:X1], nb)
                if own is None:
                    skipped.append(f"{back}<-{front}(no own color)")
                    continue
                src = np.concatenate([own, np.full((len(own), 1), 255.0, np.float32)], 1).astype(np.float32)
            sa = src[:, 3:4] / 255
            if edges.EDGE_UNIFY:   # 캡 조각 가장자리(원 테두리·앞 파츠 경계)도 파츠 가장자리처럼 부드럽게 (11-14)
                sa = sa * edges._soft(fr)[need][:, None]
            oa = A + sa * (1 - A)
            rgb = (reg[need][:, :3].astype(np.float32) * A + src[:, :3] * sa * (1 - A)) / np.maximum(oa, 1e-6)
            reg[need, :3] = np.clip(rgb.round(), 0, 255).astype(np.uint8)
            reg[need, 3] = np.clip((oa[:, 0] * 255).round(), 0, 255).astype(np.uint8)
            k = int(need.sum())
            added[back] = added.get(back, 0) + k
            cap_log.append({"bone": b, "back": back, "front": front, "r": round(r, 1), "px": k})
    log("관절 캡(뒤 파츠←앞 파츠 원본 px): " + (", ".join(f"{c['back']}←{c['front']} {c['px']}" for c in cap_log) or "없음")
        + (f" / 축이 이음선에서 멀어 건너뜀: {', '.join(skipped)}" if skipped else ""))

    # ③ 파츠 PNG 다시 쓰기 → layout·skeleton·rig_project·rig.html
    pdir = out / "parts"
    meta = [m for m in json.loads((out / "layout.json").read_text(encoding="utf-8")) if m.get("kind") != "shadow"]
    for m in meta:
        L = layers.get(m["name"])
        if L is not None:
            ys, xs = np.where(L[..., 3] > 0)
            if len(xs):
                bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
                Image.fromarray(L[by0:by1, bx0:bx1]).save(pdir / f"{m['name']}.png")
                m.update(x=bx0, y=by0, w=bx1 - bx0, h=by1 - by0)
        m["cap_px"] = added.get(m["name"], 0)
        b = pmap.get(m["name"]) or m.get("bone")
        if b in bones and b != "root":
            m["bone"], m["parent"], m["pivot"] = b, bones[b].get("parent"), [bones[b]["px"], bones[b]["py"]]
    (out / "layout.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    blist = [bones[n] for n in bones]
    write_spine(plan, meta, out, rig_bones=blist)
    if rig:
        for b in rig["bones"]:
            if b["name"] in bones:
                b["px"], b["py"] = bones[b["name"]]["px"], bones[b["name"]]["py"]
        rb.write_text(json.dumps(rig, ensure_ascii=False, indent=1), encoding="utf-8")
    M = {m["name"]: m for m in meta}
    if S:
        for n, b in S["bones"].items():
            b["px"], b["py"] = bones[n]["px"], bones[n]["py"]
        for p in S["parts"]:
            if p["name"] in M:
                p.update({k: M[p["name"]][k] for k in ("x", "y", "w", "h")})
        S["rev"] = int(time.time() * 1000)
        pj.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
        respine_anim(out, S, W, H)   # 애니 키는 뼈 이름·각도라 그대로, 뼈 위치·첨부 위치만 새로
    parts_ov = (S["parts"] if S else
                [{"name": m["name"], "bone": m.get("bone"), "x": m["x"], "y": m["y"], "w": m["w"], "h": m["h"]} for m in meta])
    try:
        rig_overlay(a, blist, parts_ov, out, out / "rig_bones.png")
    except Exception as e:
        log(f"뼈 그림 못 그림: {e}")
    try:
        sys.path.insert(0, str(ROOT))
        import rig_page
        rig_page.build(out, S)
    except Exception as e:
        log(f"리깅 페이지 못 만듦: {e}")
    shift = {n: round(float(np.hypot(bones[n]["px"] - xy[0], bones[n]["py"] - xy[1])), 1) for n, xy in bones0.items()
             if n in bones and (bones[n]["px"], bones[n]["py"]) != tuple(xy)}
    rep = {"moved": moved, "kept": kept, "shift_from_rig": shift, "caps": cap_log, "skipped": skipped,
           "params": {"move": CAP_MOVE, "move_max": CAP_MOVE_MAX, "rmax": CAP_RMAX, "alpha": CAP_ALPHA, **({"own": True} if cap_own else {})}}
    (out / "caps.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"관절 캡 끝: 축 {len(moved)}개 옮김, 캡 {len(cap_log)}곳 {sum(added.values())}px")
    return rep


# ───────────────────────── ⑧ 드리운 그림자 따로 (11-14) ─────────────────────────
SHADOWS = os.environ.get("SPINE_SHADOWS", "1") != "0"   # 끄기 0


def drop_shadows(out):
    """그림자 결과 지우기 (파츠를 새로 쓰면 낡음). 받는 파츠 되밝힘은 parts/ 를 새로 쓰는 쪽이 원래대로 돌린다."""
    import shutil
    out = Path(out)
    shutil.rmtree(out / "shadows_base", ignore_errors=True)
    for f in (out / "parts").glob("*__shadow_*.png"):
        f.unlink(missing_ok=True)


def edge_restore_slots(out, a, owner, order, M, recv, mult, pmap, bones, base, H, W, skip):
    """경계 청소(edge_clean.py)로 뒤 파츠에서 벗긴 자리 중 쉬는 자세에 보이는 곳: 원화 ÷ 지금 색 = 곱하기 비율 그림.
    가장 가까운 앞 파츠(선·그림자의 주인)마다 한 장, 그 뼈에 붙이고 받는 파츠 실루엣으로 클리핑 → 앞 파츠가 비키면 같이 비킴."""
    import shading
    res = []
    for R in order:
        f = out / "fill" / f"{R}_edgeclean.png"
        m = M.get(R)
        if R in skip or not m or not f.exists():
            continue
        ecm = np.array(Image.open(f)) > 127
        if ecm.shape != (H, W):
            continue
        if R in recv:
            L = recv[R]["L"]
        else:
            L = np.zeros((H, W, 4), np.uint8)
            im = np.array(Image.open(base / "parts" / f"{R}.png").convert("RGBA"))
            x0, y0 = int(m["x"]), int(m["y"])
            h, w = min(im.shape[0], H - y0), min(im.shape[1], W - x0)
            L[y0:y0 + h, x0:x0 + w] = im[:h, :w]
        ri = order.index(R)
        zone = ecm & (owner == ri) & (L[..., 3] > 0) & (a[..., 3] > 16)
        if zone.sum() < 30:
            continue
        mu = mult.get(R, 1.0)
        cur = L[..., :3].astype(np.float32) * mu
        up = zone & ((cur + 1) < (a[..., :3].astype(np.float32) + 1) * 0.97).any(-1)
        if up.any():   # 곱하기로는 밝힐 수 없음 → 지금 색이 원화보다 어두운 곳은 받는 파츠 색을 원화 ÷ 슬롯 곱으로 올림 (밑색 쪽으로)
            mm = mu if np.ndim(mu) else np.ones((H, W, 3), np.float32)
            lift = np.clip(a[..., :3].astype(np.float32) / np.maximum(mm, 0.05), 0, 255)
            L[up, :3] = np.maximum(L[up, :3].astype(np.float32), lift[up]).astype(np.uint8)
            recv.setdefault(R, {"L": L, "poly": None})
            cur = L[..., :3].astype(np.float32) * mu
        ratio = np.clip((a[..., :3].astype(np.float32) + 1) / (cur + 1), 0.0, 1.0)
        zone &= ratio.min(-1) < 0.97
        fr = (owner > ri)
        if not zone.any() or not fr.any():
            continue
        _, (iy, ix) = __import__("scipy.ndimage", fromlist=["x"]).distance_transform_edt(~fr, return_indices=True)
        cas = owner[iy, ix]
        poly = shading.clip_polygon(L[..., 3], prefer=zone)
        if poly is None:
            continue
        for ci in np.unique(cas[zone]):
            C = order[int(ci)]
            z = zone & (cas == ci)
            if z.sum() < 30 or C not in M:
                continue
            ys, xs = np.where(z)
            bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            img = np.zeros((H, W, 4), np.uint8)
            img[..., :3] = 255
            img[z, :3] = np.round(ratio[z] * 255).astype(np.uint8)
            img[z, 3] = 255
            name = f"{R}__shadow_{C}_edge"
            Image.fromarray(img[by0:by1, bx0:bx1]).save(out / "parts" / f"{name}.png")
            cb, rbn = pmap.get(C) or M[C].get("bone"), pmap.get(R) or m.get("bone")
            res.append(({"name": name, "kind": "shadow", "receiver": R, "caster": C, "bone": cb, "parent": (bones.get(cb) or {}).get("parent"),
                         "clip_bone": rbn, "x": bx0, "y": by0, "w": bx1 - bx0, "h": by1 - by0, "blend": "multiply",
                         "clip": poly.astype(int).tolist(), "shadow_px": int(z.sum()), "dl": 0.0, "generated_px": 0, "shadow_kind": "edge_clean"}, R))
    return res


def step_shadows(out):
    """큰 관절에서 앞 파츠가 뒤 파츠에 드리운 그림자를 따로 뗀다 (11-14 사용자 "그림자는 따로 슬롯").
    ① shading.pick_shadows: 자식 뼈 파츠 가장자리 옆 띠에서, 같은 색상의 띠 밖 기본 톤보다 L 이 뚜렷이 어둡고 띠 안에만 몰린 픽셀 (최대 3개)
    ② 받는 파츠: 그 띠를 비율 지도로 나눠 기본 톤으로 되밝힘 (선·결은 남음)
    ③ 그 비율 지도 = 곱하기(multiply) 그림 <받는>__shadow_<드리운>.png, 드리운 파츠 뼈, 받는 파츠 바로 위,
       받는 파츠 실루엣 다각형 클리핑(<받는>__clip, 받는 파츠 뼈) → 앞 파츠가 움직이면 그림자도 따라가되 받는 파츠 밖엔 안 보임.
    기본 자세에선 되밝힌 파츠 × 그림자 = 원래 모습. 원래 파츠는 shadows_base/ 에 두고 늘 거기서 다시 만든다(반복해도 안 쌓임)."""
    import shutil
    out = Path(out)
    if not SHADOWS:
        log("드리운 그림자: 꺼 둠 (SPINE_SHADOWS=0)")
        return None
    sys.path.insert(0, str(ROOT))
    import shading
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    a = np.array(Image.open(out / "source.png").convert("RGBA"))
    H, W = a.shape[:2]
    owner = np.load(out / "owner.npy")
    owner[a[..., 3] <= 16] = -1
    order = [p["name"] for p in sorted(plan["parts"], key=lambda p: p["order"])]
    skip = {p["name"] for p in plan["parts"] if p.get("background")}
    pj, rb = out / "rig_project.json", out / "rig_bones.json"
    S = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else None
    rig = json.loads(rb.read_text(encoding="utf-8")) if rb.exists() else None
    base = out / "shadows_base"
    if not (base / "layout.json").exists():
        (base / "parts").mkdir(parents=True, exist_ok=True)
        for f in (out / "parts").glob("*.png"):
            if "__shadow_" not in f.name:
                shutil.copy2(f, base / "parts" / f.name)
        lay = [m for m in json.loads((out / "layout.json").read_text(encoding="utf-8")) if m.get("kind") != "shadow"]
        (base / "layout.json").write_text(json.dumps(lay, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = json.loads((base / "layout.json").read_text(encoding="utf-8"))
    for f in (out / "parts").glob("*__shadow_*.png"):
        f.unlink(missing_ok=True)
    for m in meta:   # 지난번 되밝힘을 되돌림
        f = base / "parts" / f"{m['name']}.png"
        if f.exists():
            shutil.copy2(f, out / "parts" / f.name)
    if S:
        bones = S["bones"]
        pmap = {p["name"]: p["bone"] for p in S["parts"]}
    elif rig:
        root = plan.get("root") or [W / 2, H]
        bones = {b["name"]: b for b in rig["bones"]}
        bones.setdefault("root", {"name": "root", "parent": None, "px": root[0], "py": root[1]})
        pmap = dict(rig["parts"])
    else:
        bones = {}
        pmap = {m["name"]: m.get("bone") for m in meta}
    parent = {n: b.get("parent") for n, b in bones.items()} if bones else {m.get("bone"): m.get("parent") for m in meta}
    mode = os.environ.get("SPINE_SHADOW_MODE") or ("all" if plan.get("layers") else "joint")   # all = 모든 앞→뒤 맞닿음 (11-16 레이어 모드 기본)
    if mode == "all":
        picks = shading.pick_shadows_all(a, owner, order, ink_lines(a), skip)
    else:
        picks = shading.pick_shadows(a, owner, order, pmap, parent, ink_lines(a), skip)
    M = {m["name"]: m for m in meta}
    shadows, rep, recv = [], [], {}
    mult = {}   # 받는 파츠마다 이미 만든 그림자 슬롯의 곱 (경계 청소 되살림이 두 번 어둡게 하지 않게)
    for k, sh in enumerate(picks):
        R, C = sh["receiver"], sh["caster"]
        m = M.get(R)
        f = base / "parts" / f"{R}.png"
        if not m or not f.exists() or C not in M:
            continue
        if R not in recv:
            L = np.zeros((H, W, 4), np.uint8)
            im = np.array(Image.open(f).convert("RGBA"))
            x0, y0 = int(m["x"]), int(m["y"])
            h, w = min(im.shape[0], H - y0), min(im.shape[1], W - x0)
            L[y0:y0 + h, x0:x0 + w] = im[:h, :w]
            recv[R] = {"L": L, "poly": shading.clip_polygon(L[..., 3], prefer=sh["model"]["mask"])}
        L, poly = recv[R]["L"], recv[R]["poly"]
        if poly is None:
            continue
        P = np.zeros((H, W), np.uint8)
        cv2.fillPoly(P, [poly.astype(np.int32)], 1)
        # 비율은 받는 파츠 그림 자체로 재고, 원래 보이던 자리(owner)만 — 가려졌던 채운 곳은 이미 밝은 톤이라 나누면 형광색이 된다
        reg = (P > 0) & (L[..., 3] == 255) & (owner == order.index(R))
        ecf = out / "fill" / f"{R}_edgeclean.png"   # 경계 청소로 그림자를 이미 벗긴 곳(11-19): 비율은 원화로 재고, 그 자리는 되밝히지 않음
        ecm = None
        if EDGE_CLEAN and ecf.exists():
            ecm = np.array(Image.open(ecf)) > 127
            if ecm.shape != (H, W):
                ecm = None
        Lf = L
        if ecm is not None:
            Lf = L.copy(); sel = ecm & reg; Lf[sel, :3] = a[sel, :3]
        F, G = shading.shadow_factor(Lf, sh["model"], region=reg)
        if F is None:
            continue
        zone = G & (L[..., 3] > 0)
        relit, Fq = shading.relight(Lf[..., :3], F)
        if ecm is not None:
            zone_r = zone & ~ecm
            L[zone_r, :3] = relit[zone_r]
        else:
            L[zone, :3] = relit[zone]
        Fq[~zone] = 1.0
        act = (Fq < 0.999).any(-1)
        if act.sum() < 50:
            continue
        mult[R] = mult.get(R, np.ones((H, W, 3), np.float32)) * Fq
        ys, xs = np.where(act)
        bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        img = np.zeros((H, W, 4), np.uint8)
        img[..., :3] = np.clip(np.round(Fq * 255), 0, 255).astype(np.uint8)
        img[..., 3] = act.astype(np.uint8) * 255
        name = f"{R}__shadow_{C}" + ("_contact" if sh.get("kind") == "contact" else "")
        Image.fromarray(img[by0:by1, bx0:bx1]).save(out / "parts" / f"{name}.png")
        cb, rbn = pmap.get(C) or M[C].get("bone"), pmap.get(R) or m.get("bone")
        e = {"name": name, "kind": "shadow", "receiver": R, "caster": C, "bone": cb, "parent": (bones.get(cb) or {}).get("parent"),
             "clip_bone": rbn, "order": m["order"] + 0.5 + 0.01 * k, "x": bx0, "y": by0, "w": bx1 - bx0, "h": by1 - by0,
             "blend": "multiply", "clip": poly.astype(int).tolist(), "shadow_px": int(act.sum()), "dl": sh["dl"], "generated_px": 0,
             "shadow_kind": sh.get("kind", "cast")}
        shadows.append(e)
        rep.append(f"{R}←{C} {sh['px']}px L{sh['dl']:.0f}")
    if EDGE_CLEAN and os.environ.get("SPINE_EDGE_CLEAN_RESTORE", "1") != "0":   # 경계 청소로 벗긴 선·그림자 중 쉬는 자세에 보이는 곳 → 앞 파츠 뼈에 붙은 곱하기 슬롯으로 되살림 (11-19, 기본 자세 = 원화)
        for e, R in edge_restore_slots(out, a, owner, order, M, recv, mult, pmap, bones, base, H, W, skip):
            e["order"] = M[R]["order"] + 0.5 + 0.01 * (len(shadows) + 1)
            shadows.append(e)
            rep.append(f"{R}←{e['caster']} 경계 청소 되살림 {e['shadow_px']}px")
    for R, v in recv.items():   # 되밝힌 받는 파츠 (알파는 그대로라 자리·크기 같음)
        m = M[R]
        x0, y0 = int(m["x"]), int(m["y"])
        Image.fromarray(v["L"][y0:y0 + int(m["h"]), x0:x0 + int(m["w"])]).save(out / "parts" / f"{R}.png")
    meta2 = meta + shadows
    (out / "layout.json").write_text(json.dumps(meta2, ensure_ascii=False, indent=1), encoding="utf-8")
    if bones:
        write_spine(plan, meta2, out, rig_bones=[dict(b, name=n) for n, b in bones.items()])
    else:
        write_spine(plan, meta2, out)
    sp_sh = [{k_: e[k_] for k_ in ("name", "receiver", "caster", "x", "y", "w", "h", "clip")} for e in shadows]
    if S:
        S["shadows"] = sp_sh
        S["rev"] = int(time.time() * 1000)
        pj.write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
        respine_anim(out, S, W, H)   # 애니 키는 그대로, 슬롯·첨부만 새로
    try:
        import rig_page
        rig_page.build(out, S)
    except Exception as e:
        log(f"리깅 페이지 못 만듦: {e}")
    rep_j = {"shadows": [dict({k_: v for k_, v in e.items() if k_ != "clip"}, clip_n=len(e["clip"])) for e in shadows],
             "candidates": [{k_: v for k_, v in s_.items() if k_ != "model"} for s_ in picks]}
    (out / "shadows.json").write_text(json.dumps(rep_j, ensure_ascii=False, indent=1), encoding="utf-8")
    log("드리운 그림자 따로 뗌: " + (", ".join(rep) or "뚜렷한 그림자 없음"))
    return shadows


def main(argv=None):
    ap = argparse.ArgumentParser(description="bone stage only (see module docstring)")
    ap.add_argument("image")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", choices=["rig", "caps", "shadows"], default="rig")
    ap.add_argument("--rig-check", type=int, default=1, help="how many times the model looks at the bone drawing and fixes it")
    a_ = ap.parse_args(argv)
    out = Path(a_.out)
    if (out / "brief.json").exists():
        BRIEF.update(json.loads((out / "brief.json").read_text(encoding="utf-8")))
    if a_.only == "rig":
        plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
        step_rig(plan, np.array(Image.open(out / "source.png").convert("RGBA")), out, a_.rig_check)
        step_caps(out)
        step_shadows(out)
    elif a_.only == "caps":
        step_caps(out)
        step_shadows(out)
    else:
        step_shadows(out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
