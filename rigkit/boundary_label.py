"""경계 조각 그림 도우미 (boundary_count.py 가 씀): 흰 바탕 합성, 조각 경계선, 번호 찍힌 조각 개요 그림."""
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont


def on_white(a):
    rgb = a[..., :3].astype(np.float32)
    al = a[..., 3:4].astype(np.float32) / 255
    return (rgb * al + 255 * (1 - al)).astype(np.uint8)


# ───────────────────────── 그림 ─────────────────────────
def font(sz):
    for f in ("arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except Exception:
            pass
    return ImageFont.load_default()


def label_points(P):
    """조각마다 가장 안쪽 점 (번호 찍을 곳)."""
    n = int(P.max() + 1)
    pts = {}
    for i in range(n):
        m = (P == i)
        ys, xs = np.where(m)
        if not len(xs):
            continue
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub = np.pad(m[y0:y1, x0:x1].astype(np.uint8), 1)
        d = cv2.distanceTransform(sub, cv2.DIST_L2, 3)
        yy, xx = np.unravel_index(d.argmax(), d.shape)
        pts[i] = (int(x0 + xx - 1), int(y0 + yy - 1), float(d.max()), int(m.sum()))
    return pts


def boundary(P):
    b = np.zeros(P.shape, bool)
    b[:, 1:] |= P[:, 1:] != P[:, :-1]
    b[1:, :] |= P[1:, :] != P[:-1, :]
    return b


def draw_pieces(a, P, path, crop=None, scale=1, numbers=None, pts=None, dim=0.0):
    """조각 경계(노란·검은 2색)와 번호. crop=(x0,y0,x1,y1), numbers=번호 찍을 조각 집합."""
    x0, y0, x1, y1 = crop or (0, 0, P.shape[1], P.shape[0])
    rgb = on_white(a)[y0:y1, x0:x1].astype(np.float32)
    if dim:
        rgb = rgb * (1 - dim) + 255 * dim
    img = Image.fromarray(rgb.astype(np.uint8)).resize(((x1 - x0) * scale, (y1 - y0) * scale), Image.NEAREST if scale > 2 else Image.LANCZOS)
    arr = np.array(img)
    Ps = cv2.resize(P[y0:y1, x0:x1].astype(np.int32), ((x1 - x0) * scale, (y1 - y0) * scale), interpolation=cv2.INTER_NEAREST)
    b = boundary(Ps)
    arr[b] = (255, 0, 200)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    pts = pts or label_points(P)
    for i, (x, y, r, s) in pts.items():
        if numbers is not None and i not in numbers:
            continue
        if not (x0 <= x < x1 and y0 <= y < y1):
            continue
        X, Y = (x - x0) * scale, (y - y0) * scale
        f = font(max(11, min(18, int(8 + 2 * scale))))
        t = str(i)
        bb = d.textbbox((0, 0), t, font=f)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        d.rectangle([X - w / 2 - 2, Y - h / 2 - 2, X + w / 2 + 2, Y + h / 2 + 3], fill=(255, 255, 255))
        d.text((X - w / 2, Y - h / 2 - bb[1]), t, fill=(0, 0, 160), font=f)
    img.save(path)

