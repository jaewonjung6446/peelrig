r"""Semantic split after Qwen (stage "split", between pick and fill).

Qwen-Image-Layered separates an image by colour and depth, not by body region: a four-legged monster came back with head + torso +
tail in one layer and the four legs scattered over several layers (near / far pieces mixed). More layers only added ghost layers.
So after `pick` Claude looks at every picked part and decides whether it holds several body regions that must move on their own
(head, tail, each leg). If so it says how to cut it, and this module turns that into a label map per part:

  * seeds   - per new part: island numbers (numbered connected pieces of the part, drawn in split/view_<part>.png),
              points [x, y] in source pixels, and - only when the boundary model ran (bcount/pieces.npy) - boundary piece ids.
  * cuts    - polylines [[x, y], ...] across continuous flesh (neck, tail root). Ends inside the part are extended along the
              line until they leave the part, so a cut always separates. The cut pixels go to the nearest side.
  * drop    - island numbers that are junk (shadow blobs, ghosts of other parts) and are removed from that part.

Assignment (no SAM, only numpy / OpenCV): the part mask minus the cut lines falls into connected pieces; a piece with seeds of one
new part goes to it, a piece with seeds of several new parts is divided by a marker watershed on the source image (borders follow
drawn outlines and colour edges), pieces without seeds and the cut lines go to the nearest labelled pixel. The same new name in two
parts merges them (one leg spread over two Qwen layers). Works without the boundary model; with it, piece ids are offered as seeds.

Seams: where two new parts of one cut part touch, the one further back gets an "underlap" strip (split/under_<name>.png) reaching
into the front part; zfill inpaints it with Z-Image, so the neck / tail root / leg root behind a cut is painted, not empty, when
the front part rotates. The seam centre is passed to the rig as a joint hint (pivot), and the body plan (quadruped, ...) too.

QWEN_SEMANTIC_SPLIT=0 turns the stage off. Claude may also answer that nothing needs cutting; then pick.json stays as it was.
"""
import json
import math
import os
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

OFF = ("0", "false", "off", "no")
PAL = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 200, 200), (240, 50, 230),
       (150, 150, 20), (0, 128, 128), (170, 110, 40), (128, 0, 0), (0, 0, 128), (128, 128, 0), (255, 105, 180)]
ANIMAL_PLANS = ("quadruped", "multileg", "serpent", "bird")
MAX_PARTS = 16


def _print(*a):
    line = " ".join(str(x) for x in a)
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode(), flush=True)


def on():
    try:
        import settings
        v = settings.get("QWEN_SEMANTIC_SPLIT", "1")
    except Exception:  # noqa: BLE001
        v = os.environ.get("QWEN_SEMANTIC_SPLIT", "1")
    return str(v).strip().lower() not in OFF


def review_on():
    return os.environ.get("QWEN_SPLIT_REVIEW", "1").strip().lower() not in OFF


def underlap_frac():
    try:
        return float(os.environ.get("QWEN_SPLIT_UNDERLAP", "0.18"))
    except ValueError:
        return 0.18


def snake(n):
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]", "_", str(n or "").lower())).strip("_")


def load_rgba(p):
    return np.array(Image.open(p).convert("RGBA"))


def on_white(a):
    al = a[..., 3:4].astype(np.float32) / 255
    return (a[..., :3].astype(np.float32) * al + 255 * (1 - al)).astype(np.uint8)


# ───────────────────────── masks and geometry ─────────────────────────
def part_mask(R, layers, shape):
    """Union of the part's Qwen layers (alpha > 128), the same coverage zfill uses."""
    M = np.zeros(shape, bool)
    for i in layers or []:
        f = Path(R) / "qwen" / f"layer_{int(i)}_up.png"
        if f.exists():
            M |= load_rgba(f)[..., 3] > 128
    return M


def part_covers(R, pick, shape, pieces=None):
    """What each picked part really covers before the split: the same rule zfill uses (a layer shared by several parts is
    divided by their boundary pieces, else every owner gets the whole layer). Not just the union of its layers."""
    import zfill
    parts = [p for p in pick["parts"] if not p.get("extra")]
    cov, _, _ = zfill.coverage(Path(R), parts, shape, pieces)
    return cov


def part_color(R, layers, shape):
    acc = Image.new("RGBA", (shape[1], shape[0]), (0, 0, 0, 0))
    for i in layers or []:
        f = Path(R) / "qwen" / f"layer_{int(i)}_up.png"
        if f.exists():
            acc.alpha_composite(Image.open(f).convert("RGBA"))
    return np.array(acc)


def number_islands(M, min_frac=0.003, min_px=150):
    """Connected pieces of the mask, numbered 1.. by size (big first). Tiny specks keep label 0 (they follow the nearest piece)."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(M.astype(np.uint8), connectivity=8)
    tot = max(int(M.sum()), 1)
    keep = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= max(min_px, min_frac * tot)]
    keep.sort(key=lambda i: -st[i, cv2.CC_STAT_AREA])
    out = np.zeros(M.shape, np.int32)
    info = []
    for j, i in enumerate(keep, 1):
        out[lab == i] = j
        x, y, w, h = (int(st[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        info.append({"id": j, "px": int(st[i, cv2.CC_STAT_AREA]), "box": [x, y, x + w, y + h],
                     "center": [int(round(cen[i][0])), int(round(cen[i][1]))]})
    return out, info


def inner_point(m):
    """Point deepest inside a mask (for labels)."""
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub = np.pad(m[y0:y1, x0:x1].astype(np.uint8), 1)
    d = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
    yy, xx = np.unravel_index(d.argmax(), d.shape)
    return int(x0 + xx - 1), int(y0 + yy - 1)


def _inside(M, x, y):
    H, W = M.shape
    xi, yi = int(round(x)), int(round(y))
    return 0 <= xi < W and 0 <= yi < H and bool(M[yi, xi])


def extend_line(pts, M, max_len=None):
    """Extend both ends of a polyline along its end segments while they are inside the mask, so the cut crosses the part."""
    P = [[float(x), float(y)] for x, y in pts]
    if len(P) < 2:
        return P
    H, W = M.shape
    max_len = max_len or 0.6 * math.hypot(H, W)
    Md = cv2.dilate(M.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

    def walk(a, b):   # from end a, direction a - b
        dx, dy = a[0] - b[0], a[1] - b[1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return a
        dx, dy = dx / L, dy / L
        x, y, s = a[0], a[1], 0.0
        while s < max_len and _inside(Md, x, y):
            x += 2 * dx; y += 2 * dy; s += 2
        return [x + 3 * dx, y + 3 * dy] if s > 0 else a
    P[0] = walk(P[0], P[1])
    P[-1] = walk(P[-1], P[-2])
    return P


def cut_mask(shape, cuts, thick=3):
    B = np.zeros(shape, np.uint8)
    for c in cuts:
        if len(c) >= 2:
            cv2.polylines(B, [np.round(np.asarray(c, np.float64)).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness=thick)
    return B > 0


def _disk(shape, x, y, r):
    m = np.zeros(shape, np.uint8)
    cv2.circle(m, (int(round(x)), int(round(y))), r, 1, -1)
    return m > 0


def _snap(M, x, y, r=30):
    """Nearest mask pixel to (x, y) within r px, or None."""
    if _inside(M, x, y):
        return x, y
    H, W = M.shape
    x0, x1 = max(0, int(x) - r), min(W, int(x) + r + 1)
    y0, y1 = max(0, int(y) - r), min(H, int(y) + r + 1)
    ys, xs = np.nonzero(M[y0:y1, x0:x1])
    if not len(xs):
        return None
    d = (xs + x0 - x) ** 2 + (ys + y0 - y) ** 2
    k = int(d.argmin())
    if d[k] > r * r:
        return None
    return float(xs[k] + x0), float(ys[k] + y0)


def compute_labels(M, src_rgb, subs, cuts=(), islands=None, pieces=None, drop=(), log=_print):
    """Label map (uint8, 0 = not in any new part) for one part. subs: [{"islands": [...], "points": [[x,y]], "pieces": [...]}]."""
    H, W = M.shape
    K = len(subs)
    if islands is None:
        islands, _ = number_islands(M)
    Mw = M.copy()
    if drop:
        Mw &= ~np.isin(islands, [int(d) for d in drop])
    cuts = [extend_line(c, Mw) for c in cuts if len(c) >= 2]
    barrier = cut_mask((H, W), cuts) & Mw
    free = Mw & ~barrier
    mk = np.zeros((H, W), np.int32)       # point / boundary-piece seeds (specific)
    claim = {}                            # island id -> new part (weak: whole islands)
    notes = []
    for k, s in enumerate(subs, 1):
        for i in s.get("islands") or []:
            if str(i).lstrip("-").isdigit() and int(i) not in claim:
                claim[int(i)] = k
    if pieces is not None:
        for k, s in enumerate(subs, 1):
            ids = [int(i) for i in s.get("pieces") or [] if str(i).lstrip("-").isdigit()]
            if ids:
                mk[np.isin(pieces, ids) & free] = k
    for k, s in enumerate(subs, 1):
        for pt in s.get("points") or []:
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError, IndexError):
                continue
            q = _snap(free, x, y)
            if q is None:
                notes.append(f"point {[round(x), round(y)]} of #{k} is outside the part")
                continue
            mk[_disk((H, W), q[0], q[1], 6) & free] = k
    # Pieces after cutting: specific seeds decide (one -> whole piece, several -> watershed); a piece without them takes the
    # claim of the island it lies in. So "torso: island 1" does not swallow the head and tail cut off from island 1.
    ncomp, comp = cv2.connectedComponents(free.astype(np.uint8), connectivity=8)
    sel = mk > 0
    pairs = np.unique(np.stack([comp[sel], mk[sel]], 1), axis=0) if sel.any() else np.zeros((0, 2), np.int64)
    by_comp = {}
    for c, k in pairs:
        by_comp.setdefault(int(c), []).append(int(k))
    lut = np.zeros(ncomp, np.int32)
    multi = []
    for c, ks in by_comp.items():
        if len(ks) == 1:
            lut[c] = ks[0]
        else:
            multi.append(c)
    if claim:
        ii = (free & (islands > 0))
        cp = np.unique(np.stack([comp[ii], islands[ii]], 1), axis=0, return_counts=True)
        best = {}
        for (c, i), n in zip(cp[0], cp[1]):
            c, i = int(c), int(i)
            if c not in by_comp and i in claim and n > best.get(c, (0, 0))[0]:
                best[c] = (int(n), claim[i])
        for c, (_, k) in best.items():
            lut[c] = k
    L = lut[comp]
    L[~free] = 0
    if multi:
        img = src_rgb if src_rgb.dtype == np.uint8 else src_rgb.astype(np.uint8)
        for c in multi:
            cm = comp == c
            ys, xs = np.nonzero(cm)
            y0, y1, x0, x1 = max(0, ys.min() - 2), min(H, ys.max() + 3), max(0, xs.min() - 2), min(W, xs.max() + 3)
            sub = cm[y0:y1, x0:x1]
            m2 = np.where(sub, mk[y0:y1, x0:x1], K + 1).astype(np.int32)
            ws = cv2.watershed(np.ascontiguousarray(img[y0:y1, x0:x1, :3]), m2)
            got = np.where(sub & (ws >= 1) & (ws <= K), ws, 0)
            L[y0:y1, x0:x1] = np.where(sub, got, L[y0:y1, x0:x1])
    # unassigned (cut lines, seedless pieces, watershed ridges) -> nearest label
    todo = Mw & (L == 0)
    if todo.any() and (L > 0).any():
        from scipy import ndimage
        _, (iy, ix) = ndimage.distance_transform_edt(L == 0, return_indices=True)
        L[todo] = L[iy[todo], ix[todo]]
    px = [int((L == k).sum()) for k in range(1, K + 1)]
    return L.astype(np.uint8), {"px": px, "cuts": [[[round(x, 1), round(y, 1)] for x, y in c] for c in cuts], "notes": notes,
                                "dropped_px": int((M & ~Mw).sum())}


# ───────────────────────── drawings for Claude ─────────────────────────
class Grid:
    """Picture with a coordinate grid; .xy(x, y) maps source px to the drawing."""

    def __init__(self, rgb, font, target=1200, step=50):
        H, W = rgb.shape[:2]
        self.s = max(0.5, min(2.0, target / max(H, W)))
        self.pad = 36
        im = Image.fromarray(rgb).resize((int(W * self.s), int(H * self.s)), Image.LANCZOS)
        self.img = Image.new("RGB", (im.width + self.pad + 6, im.height + self.pad + 6), (255, 255, 255))
        self.img.paste(im, (self.pad, self.pad))
        self.d = ImageDraw.Draw(self.img, "RGBA")
        self.font = font
        f = font(13)
        for x in range(0, W + 1, step):
            X = self.pad + x * self.s
            self.d.line([(X, self.pad), (X, self.pad + im.height)], fill=(0, 0, 0, 70 if x % 100 == 0 else 28))
            if x % 100 == 0:
                self.d.text((X + 2, 4), str(x), fill=(0, 0, 0), font=f)
        for y in range(0, H + 1, step):
            Y = self.pad + y * self.s
            self.d.line([(self.pad, Y), (self.pad + im.width, Y)], fill=(0, 0, 0, 70 if y % 100 == 0 else 28))
            if y % 100 == 0:
                self.d.text((2, Y + 2), str(y), fill=(0, 0, 0), font=f)

    def xy(self, x, y):
        return self.pad + x * self.s, self.pad + y * self.s

    def label(self, x, y, text, col=(0, 0, 160), size=16):
        try:
            f = self.font(size, bold=True)
        except TypeError:
            f = self.font(size)
        X, Y = self.xy(x, y)
        bb = self.d.textbbox((0, 0), text, font=f)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        self.d.rectangle([X - w / 2 - 3, Y - h / 2 - 3, X + w / 2 + 3, Y + h / 2 + 4], fill=(255, 255, 255, 235), outline=col + (255,))
        self.d.text((X - w / 2, Y - h / 2 - bb[1]), text, fill=col, font=f)

    def outline(self, m, col, width=2):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            pts = [self.xy(float(p[0][0]), float(p[0][1])) for p in c]
            if len(pts) > 2:
                self.d.line(pts + [pts[0]], fill=col + (255,), width=width)

    def tint(self, m, col, a=0.45):
        arr = np.array(self.img).astype(np.float32)
        H, W = m.shape
        mm = cv2.resize(m.astype(np.uint8), (int(W * self.s), int(H * self.s)), interpolation=cv2.INTER_NEAREST) > 0
        reg = arr[self.pad:self.pad + mm.shape[0], self.pad:self.pad + mm.shape[1]]
        reg[mm] = reg[mm] * (1 - a) + np.array(col, np.float32) * a
        self.img = Image.fromarray(arr.astype(np.uint8))
        self.d = ImageDraw.Draw(self.img, "RGBA")

    def line(self, pts, col=(255, 0, 0), width=3):
        self.d.line([self.xy(x, y) for x, y in pts], fill=col + (255,), width=width)


def faded(src, M=None, k=0.72):
    rgb = on_white(src).astype(np.float32)
    f = rgb * (1 - k) + 255 * k
    if M is not None:
        f[M] = rgb[M]
    return f.astype(np.uint8)


def view_part(R, p, src, font, path, M=None):
    """Part view for Claude: source faded, this part's Qwen pixels on top, numbered islands, grid in source px."""
    H, W = src.shape[:2]
    if M is None:
        M = part_mask(R, p.get("layers"), (H, W))
    isl, info = number_islands(M)
    base = faded(src)
    col = part_color(R, p.get("layers"), (H, W))
    col[~M, 3] = 0
    a = col[..., 3:4].astype(np.float32) / 255
    base = (base.astype(np.float32) * (1 - a) + col[..., :3].astype(np.float32) * a).astype(np.uint8)
    g = Grid(base, font)
    for it in info:
        c = PAL[(it["id"] - 1) % len(PAL)]
        g.outline(isl == it["id"], c)
        q = inner_point(isl == it["id"]) or it["center"]
        g.label(q[0], q[1], str(it["id"]), col=c)
    g.d.text((g.pad + 4, g.pad + 4), f"{p['name']} ({p.get('ko', '')}) layers {p.get('layers')}", fill=(0, 0, 0), font=font(16))
    g.img.save(path)
    return M, isl, info


def view_result(src, L, names, cuts, font, path, title=""):
    g = Grid(faded(src), font)
    for k, n in enumerate(names, 1):
        m = L == k
        if not m.any():
            continue
        c = PAL[(k - 1) % len(PAL)]
        g.tint(m, c)
    for k, n in enumerate(names, 1):
        m = L == k
        if m.any():
            c = PAL[(k - 1) % len(PAL)]
            g.outline(m, c)
            q = inner_point(m)
            g.label(q[0], q[1], n, col=c, size=15)
    for c in cuts:
        g.line(c, (255, 0, 0), 2)
    if title:
        g.d.text((g.pad + 4, g.pad + 4), title, fill=(0, 0, 0), font=font(16))
    g.img.save(path)


# ───────────────────────── Claude prompt ─────────────────────────
PROMPT = """너는 스파인 2D 리거다. 큐웬(Qwen-Image-Layered)은 그림을 색·앞뒤 깊이로 레이어를 나눠서, 몸 부위 단위가 아니다.
그래서 고른 파츠(pick) 하나에 여러 몸 부위가 붙어 있을 수 있다(예: 머리+몸통+꼬리가 한 장, 앞다리 둘이 한 장, 한 다리가 두 파츠에 나뉨).
애니에서 따로 움직일 몸 부위(머리·꼬리·다리 하나하나·팔 하나하나 등)가 한 파츠에 붙어 있으면 부위별로 자르는 방법을 정한다.

Read 도구로 직접 본다:
- 원화: {src}
- 파츠 조립 그림(지금 파츠마다 무엇이 들었는지): {sheet}
- 파츠마다 그림(원화는 흐리게, 이 파츠의 큐웬 레이어는 진하게, 떨어진 섬마다 색 테두리와 번호, 격자 숫자 = 원화 픽셀 좌표):
{views}
{pieces_line}
이 그림: {creature}
추천 애니: {anims}
지금 파츠 (뒤→앞):
{parts}

정하는 것:
1. body_plan: humanoid / quadruped / multileg / serpent / bird / blob / plant / object 중 하나.
2. split: 자를 파츠만. 이미 부위별로 잘 나뉘었으면(사람형에서 머리·팔·다리가 따로 등) 빈 목록 [] — 그러면 아무것도 바꾸지 않는다.
   자르는 이유는 '애니에서 따로 움직임'일 때만: 이 파츠의 큰 덩어리에 따로 움직일 부위(머리·꼬리·다른 다리·다른 팔)가 붙어 있을 때.
   그림에 보이는 이 파츠 몫(진한 부분)만 본다. 가장자리의 얇은 띠·작은 부스러기는 자를 이유가 아니다(보이는 픽셀은 앞뒤 순서로 알맞은 파츠가 가져감).
   다른 부위의 뚜렷한 조각(그 부위 파츠와 합쳐야 할 다리 끝·발굽 등)만 그 부위 이름으로 into 에 넣는다. 한 파츠에서 나오는 새 부위는 보통 2~4개.
   단단한 소품(rigid)·눈·작은 장식은 자르지 않는다. 몸통 하나를 위아래로 쪼개지 않는다. 사람형에서 팔·다리·머리가 이미 따로면 split 은 [].
   - part: 자를 파츠 이름. into: 새 부위 목록(2개 이상). 새 부위마다 name(영어 snake_case: head, torso, tail, leg_front_near 처럼),
     islands(통째로 이 부위인 섬 번호들), points(그 부위 안쪽 점 [x, y] 원화 좌표 하나 이상 — 자르는 선으로 갈리는 섬은 갈린 쪽마다 points 를 꼭){pieces_field}.
     자른 뒤 조각마다 points{pieces_or} 가 있으면 그것을 따르고, 없으면 그 조각이 속한 섬의 islands 주인을 따른다.
   - cuts: 이어진 살(선 없이 이어진 목·꼬리 뿌리·다리 뿌리)을 가를 선. [[x, y], [x, y], ...] 원화 좌표, 점 2개 이상.
     파츠 밖에서 시작해 부위 사이를 가로질러 반대쪽 밖에서 끝나게(끝이 안쪽이면 선 방향으로 저절로 늘림).
     목은 턱·뒤통수 뒤쪽(머리가 끄덕일 때 축이 될 곳), 꼬리는 엉덩이 뒤 꼬리가 시작하는 곳, 다리는 몸통 외곽선(다리가 나오는 곳).
     선 없이 섬 번호만으로 나뉘면 cuts 는 [].
   - drop: 이 파츠에서 버릴 섬 번호(그림자 덩어리, 다른 부위의 흐린 잔상). 없으면 [].
   - 한 부위가 두 파츠에 나뉘어 있으면(같은 다리가 두 레이어 파츠에) 두 split 의 into 에 같은 name 을 쓰면 한 파츠로 합쳐진다.
     그래서 다리가 여러 파츠에 섞여 있으면 그 파츠들을 모두 split 에 넣고 다리마다 같은 이름으로 모은다.
3. new_parts: into 에 나온 새 이름마다 ko(한국어), keep(영어: 이 부위에 담긴 것, 색·재질, 채우기 문구로 쓰임),
   complete(영어: 잘린 이음매 뒤·가려진 곳에 이어 그릴 것, 예: "the neck continues under the head"), rigid(false), attach(이 부위가 자라 나온 부위 이름).
4. order: 자른 뒤 모든 파츠(안 자른 파츠 + 새 파츠, 추가 생성 파츠는 빼고) 이름을 뒤→앞 순서로. 원화에서 앞에 보이는 것이 뒤.
   네발이면 보통 먼 쪽 다리 < 꼬리 < 몸통 < 머리 < 가까운 쪽 다리. 이음매에서 앞 부위가 뒤 부위를 덮는다(뒤 부위가 이음매 너머로 조금 이어 그려짐).
파츠는 모두 합쳐 {max_parts}개 이하.

답은 설명 없이 JSON 하나만.
```json
{{"body_plan": "quadruped", "body_plan_why": "한국어 한 줄",
 "split": [{{"part": "body", "why": "한국어", "cuts": [[[410, 120], [470, 330]]], "drop": [],
            "into": [{{"name": "head", "islands": [], "points": [[200, 220]]{pieces_ex}}}, {{"name": "torso", "islands": [1], "points": [[600, 250]]{pieces_ex}}}]}}],
 "new_parts": {{"head": {{"ko": "머리", "keep": "...", "complete": "...", "rigid": false, "attach": "torso"}}}},
 "order": ["...", "..."], "notes": "한국어 한 줄"}}
```"""

REVIEW = """앞에서 네가 정한 대로 잘랐다. 결과를 Read 로 본다(부위마다 색, 이름, 빨간 선 = 실제로 그은 자르는 선, 격자 = 원화 좌표):
{results}
부위별 넓이(px): {px}
{notes}
확인: 각 새 부위가 맞는 몸 부위만 담는가(머리에 몸통이 섞이거나 다리 끝이 다른 다리로 가지 않았나), 자르는 선이 목·꼬리 뿌리·다리 뿌리처럼
애니에서 축이 될 자연스러운 자리인가, 빠진 부위가 없나.
FAILED 가 적힌 파츠는 나누기가 안 된 것이니(점이 선 같은 쪽에 있거나 선이 안 가름) 꼭 고친다.
맞으면 {{"ok": true}} 만. 고칠 게 있으면 앞과 같은 형식의 전체 JSON 에 "ok": false 를 더해 답한다(앞 답 전체를 고친 것, 일부만이 아니라).
```json
{{"ok": true}}
```"""


def build_prompt(R, pick, rd, src, font, pieces_png=None, covers=None):
    R = Path(R)
    d = R / "split"
    d.mkdir(exist_ok=True)
    views, tables = [], {}
    for p in pick["parts"]:
        if p.get("extra") or not p.get("layers"):
            continue
        f = d / f"view_{p['name']}.png"
        _, _, info = view_part(R, p, src, font, f, (covers or {}).get(p["name"]))
        views.append(f"  - {p['name']}: {f.resolve()}")
        tables[p["name"]] = info
    parts_txt = "\n".join(
        f"- {p['name']} ({p.get('ko', '')}) z {p.get('z')} layers {p.get('layers')}{' rigid' if p.get('rigid') else ''}"
        f"{' extra(추가 생성, 자르지 않음)' if p.get('extra') else ''}: {str(p.get('keep', ''))[:160]}"
        + (" | 섬: " + "; ".join(f"#{i['id']} {i['px']}px 상자{i['box']}" for i in tables.get(p["name"], [])[:12]) if tables.get(p["name"]) else "")
        for p in sorted(pick["parts"], key=lambda p: p.get("z", 0)))
    has_pieces = pieces_png is not None and Path(pieces_png).exists()
    return PROMPT.format(
        src=(R / "source.png").resolve(), sheet=(R / "qwen_sheet.jpg").resolve(), views="\n".join(views),
        pieces_line=(f"- 경계 조각 번호 그림(그린 선을 따라 나뉜 조각, 번호 = pieces): {Path(pieces_png).resolve()}\n" if has_pieces else ""),
        pieces_field=(", pieces(경계 조각 번호들 — 조각 경계가 그린 선을 따르므로 있으면 points 보다 정확)" if has_pieces else ""),
        pieces_ex=(', "pieces": []' if has_pieces else ""), pieces_or=("·pieces" if has_pieces else ""),
        creature=rd.get("creature_ko", ""), anims="; ".join(f"{a.get('ko')}({a.get('name')}): {a.get('how', '')}" for a in rd.get("anims", [])),
        parts=parts_txt, max_parts=MAX_PARTS), tables


# ───────────────────────── apply ─────────────────────────
def _norm_spec(spec):
    """Make the answer safe to use: names snake_case, lists where lists are expected."""
    out = {"body_plan": str(spec.get("body_plan") or "").strip().lower(), "body_plan_why": spec.get("body_plan_why", ""),
           "split": [], "new_parts": {}, "order": [snake(n) for n in spec.get("order") or [] if snake(n)], "notes": spec.get("notes", "")}
    for s in spec.get("split") or []:
        if not isinstance(s, dict):
            continue
        into = []
        for e in s.get("into") or []:
            if isinstance(e, dict) and snake(e.get("name")):
                into.append({"name": snake(e["name"]), "islands": list(e.get("islands") or []), "points": list(e.get("points") or []),
                             "pieces": list(e.get("pieces") or [])})
        cuts = [c for c in (s.get("cuts") or []) if isinstance(c, list) and len(c) >= 2
                and all(isinstance(q, (list, tuple)) and len(q) == 2 for q in c)]
        out["split"].append({"part": str(s.get("part", "")), "why": s.get("why", ""), "into": into, "cuts": cuts,
                             "drop": [d for d in s.get("drop") or [] if str(d).lstrip("-").isdigit()]})
    for n, v in (spec.get("new_parts") or {}).items():
        if snake(n) and isinstance(v, dict):
            out["new_parts"][snake(n)] = v
    return out


def compute(R, pick, spec, src, pieces=None, log=_print, covers=None):
    """Label maps for every part Claude wants cut. Returns (groups, members, reports); nothing is written."""
    R = Path(R)
    H, W = src.shape[:2]
    if covers is None:
        covers = part_covers(R, pick, (H, W), pieces)
    byname = {p["name"]: p for p in pick["parts"]}
    groups, members, reports = {}, {}, {}
    fails = []
    src_rgb = on_white(src)
    for s in spec["split"]:
        g = s["part"]
        p = byname.get(g)
        if p is None or p.get("extra") or not p.get("layers") or g in groups:
            if s["part"]:
                log(f"  나누기 건너뜀: {g} (없는 파츠·추가 생성·레이어 없음)")
            continue
        into = []
        for e in s["into"]:
            if e["name"] not in [x["name"] for x in into]:
                into.append(e)
        if len(into) < 2:
            continue
        M = covers.get(g)
        if M is None or not M.any():
            continue
        isl, _ = number_islands(M)
        L, rep = compute_labels(M, src_rgb, into, s["cuts"], isl, pieces, s["drop"], log)
        tot = max(int((L > 0).sum()), 1)
        tiny = [k for k, n in enumerate(rep["px"], 1) if n < max(200, 0.003 * tot)]
        if tiny:   # a new part that got (almost) nothing: give its pixels to the neighbours
            for k in tiny:
                log(f"  {g}: '{into[k - 1]['name']}' 가 {rep['px'][k - 1]}px 뿐이라 이웃에 붙임")
                fails.append(f"{g}: '{into[k - 1]['name']}' got only {rep['px'][k - 1]} px (seeds or cut line did not separate it)")
            keep = [k for k in range(1, len(into) + 1) if k not in tiny]
            remap = np.zeros(len(into) + 1, np.uint8)
            for j, k in enumerate(keep, 1):
                remap[k] = j
            L2 = remap[L]
            hole = (L > 0) & (L2 == 0)
            if hole.any() and (L2 > 0).any():
                from scipy import ndimage
                _, (iy, ix) = ndimage.distance_transform_edt(L2 == 0, return_indices=True)
                L2[hole] = L2[iy[hole], ix[hole]]
            L = L2
            into = [into[k - 1] for k in keep]
            rep["px"] = [int((L == k).sum()) for k in range(1, len(into) + 1)]
        if len(into) < 2:
            log(f"  {g}: 나눌 부위가 하나만 남아 그대로 둠")
            fails.append(f"{g}: not split (only one new part kept)")
            continue
        names = [e["name"] for e in into]
        groups[g] = {"layers": list(p["layers"]), "pieces": list(p.get("pieces") or []), "z": p.get("z", 0), "into": names,
                     "labels": f"split/{g}.png", "cuts": rep["cuts"], "px": dict(zip(names, rep["px"])), "why": s.get("why", ""),
                     "dropped_px": rep["dropped_px"]}
        if rep["notes"]:
            groups[g]["notes"] = rep["notes"]
        reports[g] = (L, names, rep)
        for k, n in enumerate(names, 1):
            members.setdefault(n, []).append([g, k])
    # a new name that is an untouched part (a stray boot tip of the body that belongs to the existing leg part): that part
    # joins as a one-label group, so the piece merges into it instead of becoming a second part with the same meaning
    for n in list(members):
        p = byname.get(n)
        if n in groups or p is None or p.get("extra") or not p.get("layers") or covers.get(n) is None or not covers[n].any():
            continue
        M = covers[n]
        groups[n] = {"layers": list(p["layers"]), "pieces": list(p.get("pieces") or []), "z": p.get("z", 0), "into": [n],
                     "labels": f"split/{n}.png", "cuts": [], "px": {n: int(M.sum())}, "why": "merge target", "dropped_px": 0}
        reports[n] = (M.astype(np.uint8), [n], {"px": [int(M.sum())], "cuts": [], "notes": []})
        members[n].append([n, 1])
    compute.fails = fails
    return groups, members, reports


def _order(pick, groups, members, spec):
    """Final back-to-front list of the real (not generated) parts."""
    byname = {p["name"]: p for p in pick["parts"]}
    kept = [p["name"] for p in pick["parts"] if p["name"] not in groups and not p.get("extra")]
    new = [n for n in members if n not in kept]
    est = {n: byname[n].get("z", 0) for n in kept}
    for n in new:
        est[n] = float(np.mean([groups[g]["z"] for g, _ in members[n]]))
    want = [n for n in spec["order"] if n in est]
    seen = []
    for n in want:
        if n not in seen:
            seen.append(n)
    for n in sorted([n for n in est if n not in seen], key=lambda n: est[n]):
        pos = next((i for i, m in enumerate(seen) if est[m] > est[n]), len(seen))
        seen.insert(pos, n)
    return seen, est


def apply(R, pick, spec, src, groups, members, reports, log=_print):
    """New pick.json content: cut parts replaced by their body-region parts, z from the order, extras re-attached,
    label maps / underlap strips written to split/."""
    R = Path(R)
    d = R / "split"
    d.mkdir(exist_ok=True)
    H, W = src.shape[:2]
    byname = {p["name"]: p for p in pick["parts"]}
    kept_names = {p["name"] for p in pick["parts"] if p["name"] not in groups}
    # (merge targets are groups now; this only guards names that could not be merged, e.g. an extra part's name)
    for n in list(members):
        if n in kept_names:
            nn = n + "_s"
            members[nn] = members.pop(n)
            for g, k in members[nn]:
                groups[g]["into"][k - 1] = nn
            spec["new_parts"][nn] = spec["new_parts"].get(n, {})
    order, est = _order(pick, groups, members, spec)
    out_parts = []
    for n in order:
        if n in byname and n not in groups:
            out_parts.append(dict(byname[n]))
            continue
        info = spec["new_parts"].get(n, {})
        srcs = members[n]
        first = byname.get(n) or byname[srcs[0][0]]     # a merge target keeps its own texts
        layers = sorted({int(i) for g, _ in srcs for i in groups[g]["layers"]})
        out_parts.append({"name": n, "ko": info.get("ko") or (first.get("ko") if n in byname else None) or n, "layers": layers, "pieces": [],
                          "keep": info.get("keep") or first.get("keep", ""),
                          "complete": info.get("complete") or (first.get("complete", "") if n in byname else ""),
                          "erase": "", "not_draw": "", "rigid": bool(byname[n].get("rigid")) if n in byname else False,
                          "split_of": srcs, "attach": (snake(info.get("attach")) if snake(info.get("attach")) != n else None) or None})
    # generated extra parts: after the part whose original z is just below theirs
    extras = [dict(p) for p in pick["parts"] if p.get("extra")]
    big = {g: max(G["px"], key=G["px"].get) for g, G in groups.items()}
    for e in sorted(extras, key=lambda e: e.get("z", 0)):
        for key in ("ref", "attach"):
            if e.get(key) in groups:
                e[key] = big[e[key]]
        names = [p["name"] for p in out_parts]
        below = [i for i, n in enumerate(names) if est.get(n, 1e9) <= e.get("z", 0)]
        out_parts.insert((max(below) + 1) if below else 0, e)
    for z, p in enumerate(out_parts):
        p.setdefault("z_pick", p.get("z"))
        p["z"] = z
    zof = {p["name"]: p["z"] for p in out_parts}
    # label maps, underlap strips behind each seam, joint hints
    under = {}
    for g, (L, names, rep) in reports.items():
        names = groups[g]["into"]
        Image.fromarray(L).save(d / f"{g}.png")
        seams = []
        areas = {n: int((L == k).sum()) for k, n in enumerate(names, 1)}
        ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for a in range(1, len(names) + 1):
            ma = L == a
            grow_a = cv2.dilate(ma.astype(np.uint8), ring) > 0
            for b in range(a + 1, len(names) + 1):
                mb = L == b
                touch = grow_a & mb
                if touch.sum() < 6:
                    continue
                na, nb = names[a - 1], names[b - 1]
                back, front = (na, nb) if zof.get(na, 0) < zof.get(nb, 0) else (nb, na)
                kb, kf = (a, b) if back == na else (b, a)
                D = int(np.clip(underlap_frac() * math.sqrt(min(areas[na], areas[nb])), 10, 64))
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * D + 1, 2 * D + 1))
                U = (cv2.dilate((L == kb).astype(np.uint8), ker) > 0) & (L == kf)
                under[back] = under.get(back, np.zeros((H, W), bool)) | U
                ys, xs = np.nonzero(touch | (cv2.dilate(mb.astype(np.uint8), ring) > 0) & ma)
                seams.append({"a": na, "b": nb, "back": back, "front": front, "at": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
                              "len_px": int(round(math.hypot(xs.max() - xs.min(), ys.max() - ys.min()))), "underlap_px": int(U.sum()), "depth": D})
        groups[g]["seams"] = seams
    for n, U in under.items():
        if U.any():
            Image.fromarray((U * 255).astype(np.uint8)).save(d / f"under_{n}.png")
    pmap = {p["name"]: p for p in out_parts}
    for g, G in groups.items():
        biggest = big[g]
        for sm in G["seams"]:
            for child, other in ((sm["a"], sm["b"]), (sm["b"], sm["a"])):
                p = pmap.get(child)
                if not p or child == biggest:
                    continue
                parent = p.get("attach") if p.get("attach") in pmap else None
                if (parent or biggest) == other and "joint" not in p:
                    p["joint"] = {"parent": other, "at": sm["at"]}
    new = dict(pick)
    new["parts"] = out_parts
    new["split_groups"] = groups
    new["extra"] = [p["name"] for p in out_parts if p.get("extra")]
    new.pop("zorder_done", None)
    return new


def result_views(R, src, groups, reports, font):
    R = Path(R)
    files = []
    for g, (L, names, rep) in reports.items():
        f = R / "split" / f"result_{g}.png"
        view_result(src, L, groups[g]["into"], groups[g]["cuts"], font, f, title=f"{g} -> {', '.join(groups[g]['into'])}")
        files.append(f)
    return files


def sheet(R, pick, src, font, path):
    """All final parts' regions on one picture (before fill): tint per part, names."""
    R = Path(R)
    H, W = src.shape[:2]
    g = Grid(faded(src), font)
    labels = {gn: np.array(Image.open(R / G["labels"])) for gn, G in (pick.get("split_groups") or {}).items()}
    for i, p in enumerate([p for p in pick["parts"] if not p.get("extra")]):
        if p.get("split_of"):
            m = np.zeros((H, W), bool)
            for gn, k in p["split_of"]:
                m |= labels[gn] == k
        else:
            m = part_mask(R, p.get("layers"), (H, W))
        c = PAL[i % len(PAL)]
        g.tint(m, c, 0.35)
        q = inner_point(m)
        if q:
            g.label(q[0], q[1], p["name"], col=c, size=14)
    g.img.save(path)


def run(R, pick, ask, src, font, pieces=None, pieces_png=None, log=_print):
    """Whole stage. ask(prompt, tag) -> dict. Returns the new pick (or the old one with split_done "none")."""
    R = Path(R)
    rd = json.loads((R / "read.json").read_text(encoding="utf-8")) if (R / "read.json").exists() else {}
    covers = part_covers(R, pick, src.shape[:2], pieces)
    prompt, _ = build_prompt(R, pick, rd, src, font, pieces_png if pieces is not None else None, covers)
    spec = _norm_spec(ask(prompt, "split"))
    groups, members, reports = compute(R, pick, spec, src, pieces, log, covers)
    rounds = [{"spec": spec, "groups": sorted(groups), "fails": list(compute.fails)}]
    if (groups or compute.fails) and review_on():
        files = result_views(R, src, groups, reports, font)
        px = {g: G["px"] for g, G in groups.items()}
        notes = "; ".join([f"{g}: {', '.join(G['notes'])}" for g, G in groups.items() if G.get("notes")]
                          + ["FAILED " + f for f in compute.fails])
        ans = ask(prompt + "\n\n[네 첫 답]\n```json\n" + json.dumps(spec, ensure_ascii=False) + "\n```\n\n"
                  + REVIEW.format(results="\n".join(f"- {f.resolve()}" for f in files), px=json.dumps(px, ensure_ascii=False),
                                  notes=("메모: " + notes) if notes else ""), "split_check")
        if ans.get("ok") is False and ans.get("split") is not None:
            spec2 = _norm_spec(ans)
            g2, m2, r2 = compute(R, pick, spec2, src, pieces, log, covers)
            rounds.append({"spec": spec2, "groups": sorted(g2), "review": "fixed", "fails": list(compute.fails)})
            log(f"  나누기 확인: 고침 ({', '.join(sorted(g2)) or '안 나눔'})")
            spec, groups, members, reports = spec2, g2, m2, r2
        else:
            rounds.append({"review": "ok"})
            log("  나누기 확인: 그대로 좋음")
    rec = {"body_plan": spec["body_plan"], "body_plan_why": spec["body_plan_why"], "notes": spec["notes"], "rounds": rounds}
    if not groups:
        new = dict(pick)
        new["split_done"] = "none"
        if spec["body_plan"]:
            new["body_plan"] = spec["body_plan"]
        rec["result"] = "none"
        (R / "split" / "split.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        log(f"  의미 나누기: 자를 파츠 없음 (몸 구조 {spec['body_plan'] or '?'}): {spec['notes']}")
        return new
    new = apply(R, pick, spec, src, groups, members, reports, log)
    new["split_done"] = True
    new["body_plan"] = spec["body_plan"]
    new["split_notes"] = spec["notes"]
    result_views(R, src, groups, reports, font)
    sheet(R, new, src, font, R / "split" / "parts_after_split.png")
    rec.update(result="split", groups=groups, parts=[p["name"] for p in new["parts"]])
    (R / "split" / "split.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    what = ", ".join("%s -> %s" % (g, "/".join(G["into"])) for g, G in groups.items())
    log(f"  의미 나누기: {what}, 파츠 {len(pick['parts'])} → {len(new['parts'])} (몸 구조 {spec['body_plan']})")
    return new


# ───────────────────────── used by zfill (and the GPT fill) ─────────────────────────
def split_coverage(R, parts, groups, cov_fn):
    """zfill coverage with split parts. cov_fn(parts) is the normal per-layer coverage (whole layers / boundary pieces).
    Cut parts are covered as their original part ("group"), then each new part keeps the pixels with its label."""
    R = Path(R)
    plain = [p for p in parts if not p.get("split_of")]
    pseudo = [{"name": f"__group_{g}", "layers": G["layers"], "pieces": G.get("pieces") or []} for g, G in groups.items()]
    cov0, lay, log = cov_fn(plain + pseudo)
    labels = {g: np.array(Image.open(R / G["labels"])) for g, G in groups.items()}
    cov = {p["name"]: cov0[p["name"]] for p in plain}
    for p in parts:
        if not p.get("split_of"):
            continue
        m = None
        for g, k in p["split_of"]:
            c = cov0.get(f"__group_{g}")
            if c is None or g not in labels:
                continue
            mm = c & (labels[g] == int(k))
            m = mm if m is None else (m | mm)
        cov[p["name"]] = m if m is not None else np.zeros(next(iter(cov0.values())).shape, bool)
    for i, v in list(log.items()):
        v["owners"] = [o.replace("__group_", "split:") for o in v.get("owners", [])]
    return cov, lay, log


def label_mask(R, p, shape):
    """Pixels a split part owns in its cut parts (for the GPT fill input). None for normal parts."""
    if not p.get("split_of"):
        return None
    R = Path(R)
    m = np.zeros(shape, bool)
    for g, k in p["split_of"]:
        f = R / "split" / f"{g}.png"
        if f.exists():
            m |= np.array(Image.open(f)) == int(k)
    return m
