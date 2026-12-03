"""몸 구조별 분절 + 자기 결 관절 캡 (11-24 사용자: "1. 인간형이 아니면 분절이 이상하다 2. 파츠 생성이 부자연스러워서 갈라짐으로 보인다").

원인(11-24 시험 그림으로 확인):
 1) 계획 프롬프트(boundary_plan.PLAN_PROMPT)가 사람 틀(head·neck·torso·pelvis·팔다리 위아래·'실제 스파인 리그만큼 잘게')을 깔아,
    몸 밑 뭉툭한 발 하나를 몸통에서 아무 선 없이 잘라 'feet' 로 만들고, 이어진 나무 살을 가로질러 자름.
 2) 관절 캡(step_caps)이 뒤 파츠 밑에 '앞 파츠 원본 픽셀'을 깔아, 몸통에 작은 장식 모양 유령·앞 파츠 외곽선 조각이 생김
    → 앞 파츠가 움직이면 유령·검은 호가 드러나 갈라진 것처럼 보임 (몸통 파츠: edges→caps 사이에 장식 둘이 새로 생김).

켜기(기본 끔, 7장 작업 중이라 스위치로만):
  SPINE_BODYPLAN=1  — 실행계획·계획에서 몸 구조 분류(humanoid/quadruped/multileg/blob/serpent/bird/plant/object) + '자를 이유'
                      (겹침·따로 움직임·얼굴) 없는 파츠는 빼고(이웃 파츠로), 이어진 큰 몸은 한 장 + 몸 사슬 뼈(메시 가중치로 휨)
  SPINE_CAP_OWN=1   — 관절 캡을 앞 파츠 픽셀 대신 '뒤 파츠 자기 결'(선 뺀 제 색을 늘려 부드럽게)로 채움 (공 관절처럼 축 둘레 원)
"""
import os
import re

import numpy as np

_OFF = ("", "0", "false", "off", "no")


def on():
    return os.environ.get("SPINE_BODYPLAN", "0").strip().lower() not in _OFF


def cap_own():
    return os.environ.get("SPINE_CAP_OWN", "0").strip().lower() not in _OFF


PLANS = ("humanoid", "quadruped", "multileg", "blob", "serpent", "bird", "plant", "object", "scene")
REASONS = ("overlap", "moves_alone", "face")

# ───────────── ① 실행계획(소넷/오퍼스 brief) 에 붙일 글 ─────────────
BRIEF_RULES = """
[몸 구조 먼저 — 11-24 사용자 "인간형이 아니면 분절이 이상하다"]
A. 먼저 몸 구조(body_plan)를 하나 고른다: humanoid(두 발로 서는 사람형) / quadruped(네발) / multileg(곤충·게·거미처럼 다리 여럿) /
   blob(덩어리·슬라임·그루터기·주머니처럼 둥근 몸) / serpent(뱀·벌레·촉수·물고기처럼 긴 몸) / bird(날개) / plant / object(사물·기계) / scene.
   사람 틀(머리·목·몸통·골반·윗팔·아랫팔·허벅지·정강이)을 사람형이 아닌 몸에 씌우지 않는다.
B. 사람 리거는 '자를 이유'가 있을 때만 자른다. split 의 why 는 반드시 다음 중 하나로 시작한다:
   "겹침:" (그 부분이 다른 부분 앞/뒤에 외곽선으로 겹쳐 그려져 있어 움직이면 밑이 드러남 — 몸 앞을 지나는 앞다리, 몸 위에 돋은 장식),
   "따로 움직임:" (애니에서 혼자 돌거나 흔들림 — 갓·잎·꼬리·더듬이·날개·뚜껑),
   "얼굴:" (눈·입 깜빡임·표정).
C. 이어진 살·몸통(선 없이 몸에서 자라난 뭉툭한 발·뿌리 혹, 몸통 위아래, 마디 사이에 선 없는 긴 몸)은 자르지 않고 keep_whole 에 넣는다.
   그런 몸이 휘거나 숨 쉬어야 하면 rig.chains 에 '몸통 2~3마디 사슬(아래→위)' 로 적는다 — 한 장 메시가 뼈 여러 개 가중치로 휜다.
D. 다리가 많아도 다리마다 한 장(마디로 쪼개지 않음), 걷지 않는 다리는 몸에 붙여 둔다. 파츠 수는 사람형보다 적은 게 정상이다(보통 4~12).
JSON 맨 앞에 "body_plan": "<위 영어 낱말 하나>", "body_plan_why": "한국어 한 줄" 을 넣는다.
"""


def brief_cut_lines(b):
    """brief JSON → cut_text 맨 앞에 붙일 영어 줄."""
    bp = str(b.get("body_plan") or "").strip().lower()
    if bp not in PLANS:
        return []
    return [f"Body plan: {bp} ({b.get('body_plan_why', '')}). " + PLAN_RULES.get(bp, "")]


# ───────────── ② 파츠 계획(경계 먼저 / 예전 SAM 계획) 에 붙일 글 ─────────────
PLAN_RULES = {
    "humanoid": "Standing person-like body: head, torso, upper/lower arms and legs only where they overlap or bend visibly; hair strands; face features.",
    "quadruped": "Four-legged animal: head (and jaw only if it opens), the body/torso as ONE part (it bends with a bone chain), each leg as ONE part "
                 "(far legs behind the body, near legs in front), tail, ears. Do not split legs into upper/lower unless an outline separates them.",
    "multileg": "Insect/crab/spider-like: the body/shell as ONE part (split shell segments only if each is outlined and overlaps the next), each leg ONE part "
                "(never cut a leg into segments), antennae, mandibles/claws, wings. Legs on the far side sit behind the body.",
    "blob": "Round mass (slime, stump, sack, ball creature): the main body is ONE part INCLUDING its stubby feet, bumps and roots that are continuous with it. "
            "Separate only things that are drawn with their own outline over/behind the body or that sway on their own (horns, leaves, "
            "branch-arms, hats) and face features. The body bends/squashes with a bone chain, not with cuts.",
    "serpent": "Long body (snake, worm, tentacle, fish): the long body is ONE part bent by a bone chain; head only if it is outlined over the body; fins/frills "
               "only if they sway on their own.",
    "bird": "Bird/winged: body+neck ONE part, head only if outlined over the body, each wing, tail fan (split into 2-3 parts only if the feathers overlap "
            "visibly), legs.",
    "plant": "Plant: trunk/stem ONE part; branches, leaf clusters, flowers that sway separately and have their own outline.",
    "object": "Object/machine: only mechanically moving rigid pieces (lid, wheel, door, arm, handle); the main body ONE part.",
    "scene": "Scene: background plus each moving element.",
}

CUT_RULE = """
BODY PLAN FIRST (overrides the human-body conventions above when the subject is not a standing person):
- First decide "body_plan": one of humanoid, quadruped, multileg, blob, serpent, bird, plant, object, scene.
  Do NOT force a human template (neck/torso/pelvis/upper-lower limbs) on a non-human body.
- A professional rigger cuts a part ONLY for a reason, and every part must state it in "reason":
  "overlap"     = it is drawn in front of / behind another part with an OUTLINE between them, so moving it reveals or covers something
                  (an arm crossing the body, a horn growing out of the head, a far leg behind the body);
  "moves_alone" = the planned animation rotates/swings/blinks it on its own (lid, tail, ear, antenna, cap, wing, leaf cluster);
  "face"        = eye, brow or mouth for blinking/expressions.
- CONTINUOUS FLESH IS NOT CUT: stubby feet/bumps/roots growing out of a blob body, the belly and back of one body, segments of a long body
  with no outline between them, a neck flowing into a body. Keep those in ONE part; it will bend with several bones' mesh weights.
  A cut through a flat, continuous coloured area shows as a crack when animated. Cut along DRAWN OUTLINES.
- Many legs: one part per leg (never upper/lower segments) unless an outline clearly separates the segments and they overlap.
- Fewer, larger parts are normal for non-human bodies (blob/object 3-10, animal/insect 6-16). Merge anything without a reason into the part it grows from.
"""


def plan_rules(body_plan=None):
    t = CUT_RULE
    bp = str(body_plan or "").lower()
    if bp in PLAN_RULES:
        t += f"- The request analysis classified this subject as body_plan = {bp}: {PLAN_RULES[bp]}\n"
    return t


JSON_HINT = ('Each part object ALSO carries "reason": "overlap"|"moves_alone"|"face" and "why": "<short>"; put "body_plan": "<one word>" '
             'at the top level of the JSON.')

# 경계 먼저 계획(boundary_plan.PLAN_PROMPT) 의 사람 틀 문단을 이 글로 바꿈
BOUNDARY_HUMAN_BLOCK = re.compile(r"Decide the parts like a professional Spine rigger.*?(?=- order: 0)", re.S)
BOUNDARY_REPLACE = """Decide the parts like a professional Spine rigger who will cut this picture into layered images:
- Use the piece boundaries: a clear boundary between pieces (a drawn outline) is where a part may end.
- FACE: if a face is visible, each eye (eye_l, eye_r), each eyebrow (brow_l, brow_r) and the mouth (mouth) are separate parts in
  front of the head (blink / expressions), when the pieces allow it. "_l"/"_r" = the subject's own left/right.
- STRANDS: swaying things (long hair, ribbon tails, capes, tails, leaf clusters) that have their own outline are separate parts.
""" + CUT_RULE


def boundary_prompt(prompt):
    """경계 먼저 계획 프롬프트(포맷 끝난 글)에서 사람 틀 문단을 몸 구조 규칙으로 바꾸고 JSON 칸을 더함."""
    p2, n = BOUNDARY_HUMAN_BLOCK.subn(lambda m: BOUNDARY_REPLACE, prompt, count=1)
    if not n:
        p2 = prompt + "\n" + CUT_RULE
    p2 = p2.replace(
        '{"name": "<snake_case>", "ko": "<한국어>", "order": <int>, "pieces": [<ids>]}',
        '{"name": "<snake_case>", "ko": "<한국어>", "order": <int>, "pieces": [<ids>], "reason": "overlap|moves_alone|face", "why": "<short>"}')
    p2 = p2.replace('{"subject": "<one line>", "parts"', '{"subject": "<one line>", "body_plan": "<one word>", "parts"')
    return p2 + "\n" + JSON_HINT


def filter_parts(parts, log=print, keep_min=2):
    """reason 이 없거나 허용 밖인 파츠는 뺀다(그 조각은 이름 붙이기에서 이웃 파츠로 감). 다 빠지면 그대로."""
    keep, drop = [], []
    for p in parts:
        r = str(p.get("reason") or "").strip().lower().replace(" ", "_")
        if r in REASONS or p.get("background"):
            keep.append(p)
        else:
            drop.append(f"{p.get('name')}({r or '이유 없음'})")
    # 가장 큰(또는 맨 처음) 몸 파츠는 이유가 없어도 남김 — 다른 파츠가 '자라 나오는' 바탕
    if drop and parts:
        body = next((p for p in parts if re.search(r"(^|_)(body|torso|trunk|stump|main|shell|sack)(_|$|\d)", str(p.get("name", "")).lower())), None)
        if body is not None and body not in keep:
            keep.insert(0, body)
            drop = [d for d in drop if not d.startswith(f"{body.get('name')}(")]
    if len(keep) < keep_min:
        return parts, []
    if drop:
        log(f"몸 구조 분절: 자를 이유 없는 파츠 뺌 {drop}")
    return keep, drop


# ───────────── ③ 뼈 ─────────────
RIG_RULES = """
BODY PLAN RULES (11-24, the subject's body plan is {bp}; these override the human-limb conventions for non-human bodies):
- The large continuous body part (body/trunk/torso/shell/long body) is ONE image: give it a SPINE CHAIN of 2-3 bones along its main axis
  (bottom→top for an upright blob/stump, tail→head for a long body): the first bone carries the part, the next bones carry NO part
  and are named <first>_2, <first>_3. Mark each link with "chain": "<that part name>". Parts that grow from the upper/front half
  of the body (things on top, head, upper arms/branches) are children of the nearest chain link, so they follow the bend.
- LIMB rules (upper+lower+end) apply only to real jointed limbs drawn as limbs; a stubby leg/branch/root that is one short piece
  gets ONE bone. Many legs: one bone per leg.
- Pivot of every cut part = the CENTER of the seam where it meets its parent (a ball joint), so it rotates in place without opening a gap.
"""


def rig_rules(bp):
    return RIG_RULES.format(bp=bp or "unknown")


def mark_chains(ans_bones, bones, pmap, log=print):
    """오퍼스가 뼈에 적은 "chain": 파츠 이름 을 살림 (fix_bones 가 버리는 칸). 뿌리 뼈가 그 파츠를 가진 사슬만."""
    want = {}
    for b in ans_bones or []:
        try:
            n = re.sub(r"[^a-z0-9_]", "_", str(b["name"]).lower()).strip("_")
        except (KeyError, TypeError):
            continue
        c = b.get("chain")
        if c and c in pmap:
            want[n] = c
    if not want:
        return bones
    B = {b["name"]: b for b in bones}
    used = set(pmap.values())
    ok = []
    for n, part in want.items():
        b = B.get(n)
        if not b or n in used:   # 사슬 마디는 파츠를 갖지 않음
            continue
        x, seen = b, 0
        root_ok = False
        while x and seen < 20:   # 조상 중에 그 파츠 뼈가 있고, 사이 마디가 모두 같은 사슬이어야
            par = B.get(x.get("parent"))
            if not par:
                break
            if pmap.get(part) == par["name"]:
                root_ok = True
                break
            if want.get(par["name"]) != part:
                break
            x = par; seen += 1
        if root_ok:
            b["chain"] = part
            ok.append(n)
    if ok:
        log(f"  몸 사슬(가중치 메시로 휨): {ok}")
    return bones


# ───────────── ④ 자기 결 관절 캡 ─────────────
def own_fill(L, need, r_sigma=4.0):
    """뒤 파츠 레이어 L(H,W,4 uint8, 칸 잘린 것) 의 need 자리를 L 자기 불투명 픽셀(선=어두운 가는 획 뺌) 색으로 채운 RGB (k,3).
    가장 가까운 제 색을 가져온 뒤 σ 흐림으로 결을 고르게(줄무늬·선 없음). 쓸 픽셀이 없으면 None."""
    import cv2
    from scipy import ndimage
    al = L[..., 3]
    rgb = L[..., :3].astype(np.float32)
    solid = al >= 250
    if solid.sum() < 20:
        return None
    luma = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    med = float(np.median(luma[solid]))
    bh = cv2.morphologyEx(luma, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    ink = (luma < 0.55 * med) | (bh > 35)
    known = solid & ~ink
    if known.sum() < 20:
        known = solid
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    near = rgb[iy, ix]
    reg = known | need
    w = reg.astype(np.float32)
    k = int(2 * round(3 * r_sigma) + 1)
    num = cv2.GaussianBlur(near * w[..., None], (k, k), r_sigma)
    den = cv2.GaussianBlur(w, (k, k), r_sigma)[..., None]
    sm = num / np.maximum(den, 1e-6)
    return np.clip(sm[need], 0, 255)
