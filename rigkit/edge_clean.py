"""경계 청소 (2026-11-19 사용자 "현업처럼: 경계선은 앞 파츠 몫, 뒤 파츠에선 지우고 안쪽 색으로, 드리운 그림자 빼고, 바깥 테두리에만 외곽선").

끄기 SPINE_EDGE_CLEAN=0 (그러면 11-19 오전 파이프라인 그대로).

① prepare()  채우기 전, 뒤 파츠의 '보이는 곳' 에서
     - 앞 파츠(order 큼)와 맞닿은 경계 띠 BAND px 안의 어두운 픽셀(선·선 둘레 섞인 색) + 맞닿은 1.5px
     - 앞 파츠가 드리운 그림자 띠 (shading.cast_model, spine_parts.cast_for 와 같은 큰 앞 파츠만)
     를 벗겨 Z-Image 채울 자리에 합친다. 원화 바깥 외곽(투명 배경에 닿은 KEEP px 안)은 건드리지 않는다.
     시작 그림의 벗긴 자리는 가까운 (선·그늘 아닌) 안쪽 색.
② finish()   다 그린 뒤
     - 새로 그린 곳 가장자리에 Z-Image 가 그은 어두운 선 중, 원화 바깥 외곽선에서 REACH px 넘게 떨어진 것은 안쪽 색으로 지움
       (앞 파츠 밑 깊은 끝(팔 뿌리 등)엔 선이 없게)
     - 원화 바깥 외곽선과 이어지는 곳(REACH px 안)에만 같은 색·굵기 외곽선을 다시 긋고 끝은 흐리게
③ seam_src() seam_fill(틈 늘림) 이 색을 빌릴 때 가장자리 RIM px 안 어두운 테두리(외곽선)는 빼고 안쪽 밑색에서,
     늘리는 자리에 붙은 자기 테두리 선(쉬는 자세에선 앞 파츠에 가려진 곳)도 안쪽 색으로 덮는다.
"""
import os

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

ENABLED = os.environ.get("SPINE_EDGE_CLEAN", "1") != "0"
BAND = float(os.environ.get("SPINE_EDGE_CLEAN_BAND", "6"))     # 앞 파츠와 맞닿은 경계 띠(px)
KEEP = float(os.environ.get("SPINE_EDGE_CLEAN_KEEP", "5"))     # 배경에 닿은 이 거리 안은 원화 외곽 → 안 지움
REACH = float(os.environ.get("SPINE_EDGE_CLEAN_REACH", "40"))  # 원화 바깥 외곽선에서 이만큼까지만 새 외곽선
RIM = int(os.environ.get("SPINE_EDGE_CLEAN_RIM", "8"))         # seam_fill: 가장자리 이 안의 어두운 픽셀은 색 빌리기에서 뺌
OPEN = int(os.environ.get("SPINE_EDGE_CLEAN_OPEN", "9"))      # 이보다 가는 생성 돌기는 모양에서 뺌
CAP = 0.45                                                     # 벗길 곳이 보이는 곳의 이 비율 넘으면 그림자는 빼고 경계 띠만


def luma(rgb):
    return rgb[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)


def _fill_nearest(img, src, dst):
    """dst 픽셀을 가장 가까운 src 픽셀 색으로 (제자리)."""
    if not src.any() or not dst.any():
        return img
    _, (iy, ix) = distance_transform_edt(~src, return_indices=True)
    img[dst] = img[iy[dst], ix[dst]]
    return img


def prepare(a, owner, i, ink, cast, canvas, m, box):
    """채우기 칸(box) 기준. 돌려줌 None(벗길 것 없음) 또는 dict(mask, init, strip, contact, shadow, keep_line, vis, medL, info)."""
    x0, y0, x1, y1 = box
    v = owner[y0:y1, x0:x1] == i
    f = owner[y0:y1, x0:x1] > i                      # 앞 파츠 (owner 번호 = order 순)
    if not v.any() or not f.any():
        return None
    bg = a[y0:y1, x0:x1, 3] <= 16
    ik = ink[y0:y1, x0:x1] if ink is not None else np.zeros_like(v)
    L = luma(canvas)
    base = v & ~ik
    medL = float(np.median(L[base])) if base.sum() > 20 else float(np.median(L[v]))
    d_front = distance_transform_edt(~f)
    d_bg = distance_transform_edt(~bg) if bg.any() else np.full(v.shape, 1e3, np.float32)
    dark = v & (ik | (L < medL * 0.75))
    contact = v & (d_front <= BAND) & dark
    contact = (cv2.dilate(contact.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & v & (d_front <= BAND + 1)
    contact |= v & (d_front <= 1.5)
    shadow = np.zeros_like(v)
    if cast is not None and cast.get("mask") is not None:
        shadow = cast["mask"][y0:y1, x0:x1] & v
        shadow = (cv2.dilate(shadow.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & v
    protect = d_bg <= KEEP                           # 원화 바깥 외곽(배경과 닿은 선)
    strip = (contact | shadow) & ~protect
    capped = False
    if strip.sum() > CAP * v.sum():
        strip = contact & ~protect
        capped = True
    if strip.sum() < 10:
        return None
    mask = m | strip
    init = canvas.copy()
    src = v & ~strip & ~dark
    if not src.any():
        src = v & ~strip
    _fill_nearest(init, src, strip)
    keep_line = v & dark & (d_bg <= 8) & ~strip     # 원화 바깥 외곽선 (색·굵기, 이어질 자리)
    info = {"strip_px": int(strip.sum()), "contact_px": int((contact & strip).sum()), "shadow_px": int((shadow & strip & ~contact).sum()),
            "capped": capped}
    return {"mask": mask, "init": init, "strip": strip, "vis": v, "keep_line": keep_line, "medL": medL, "info": info}


def _line_style(canvas, keep):
    if keep.sum() > 30:
        col = np.median(canvas[keep], 0).astype(np.float32)
        dd = distance_transform_edt(keep)
        sk = dd[keep & (dd >= 1)]
        width = float(np.clip(2 * np.percentile(sk, 75), 1.5, 6)) if sk.size else 2.5
    else:
        col, width = np.array([60, 45, 35], np.float32), 2.5
    return col, width


def finish(comp, canvas, mm, ec):
    """comp = 채운 칸(보이는 곳은 원화), mm = 그린 곳. 돌려줌 (rgb, info)."""
    v_keep = ec["vis"] & ~ec["strip"]
    hidden = mm & ~v_keep
    content = v_keep | (hidden & (comp.min(-1) < 246))   # 흰 바탕으로 남은 곳은 모양 밖
    nl, lab, st, _ = cv2.connectedComponentsWithStats(content.astype(np.uint8), 8)
    k = np.zeros(nl, bool); k[1:] = st[1:, 4] >= 40; content = k[lab]
    content = binary_fill_holes(content)   # 밝은 무 살결이 흰 바탕처럼 보여 생긴 속 구멍 둘레에 선이 고리로 그어지던 것 (11-19 몸통)
    shape = v_keep | ((cv2.GaussianBlur(content.astype(np.float32), (0, 0), 1.5) > 0.5) & (hidden | content))
    # 가는 돌기(모양 모델 마스크의 실 같은 끝)는 모양에서 뺌 → 흰색으로 두어 내보낼 때 빠지게 (선이 고리처럼 꼬이던 곳)
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN, OPEN))
    opened = cv2.morphologyEx(shape.astype(np.uint8), cv2.MORPH_OPEN, ko) > 0
    opened = (cv2.GaussianBlur(opened.astype(np.float32), (0, 0), 2.5) > 0.5) & shape
    spur = shape & ~opened & ~v_keep
    shape = opened | v_keep
    hid = shape & ~v_keep
    out = comp.astype(np.float32)
    out[spur] = 255
    keep = ec["keep_line"]
    col, width = _line_style(canvas, keep)
    din = distance_transform_edt(shape)
    d_keep = distance_transform_edt(~keep) if keep.any() else np.full(shape.shape, 1e3, np.float32)
    # 1) 새로 그린 가장자리의 어두운 선 중 원화 외곽선과 안 이어지는 것 → 안쪽 색
    Lc = luma(comp)
    rim = hid & (din <= width + 3)
    erase = rim & (Lc < ec["medL"] * 0.62) & (d_keep > REACH)
    erase = (cv2.dilate(erase.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & rim
    if erase.any():
        src = shape & ~rim & (Lc >= ec["medL"] * 0.62)
        if src.any():
            o8 = out.astype(np.uint8)
            _fill_nearest(o8, src, erase)
            out = o8.astype(np.float32)
    # 2) 원화 바깥 외곽선과 이어지는 곳에만 외곽선 (REACH 안, 끝 6px 흐리게)
    near_hid = cv2.dilate(hid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sel = distance_transform_edt(~near_hid)
    al = np.clip(width + 0.5 - din, 0, 1) * shape
    al *= np.clip(1.5 - sel / 2, 0, 1)
    al *= np.clip((REACH - d_keep) / 6.0, 0, 1)
    al = cv2.GaussianBlur(al.astype(np.float32), (0, 0), 0.6) * shape
    nl, lab, st, _ = cv2.connectedComponentsWithStats((al > 0.2).astype(np.uint8), 8)   # 짧은 선 토막(꼬인 점)은 안 그음
    k = np.zeros(nl, bool); k[1:] = st[1:, 4] >= 40; al *= k[lab]
    out = out * (1 - al[..., None]) + col[None, None] * al[..., None]
    info = {"line_px": int((al > 0.5).sum()), "erased_gen_line_px": int(erase.sum()), "spur_px": int(spur.sum()), "width": round(width, 2),
            "color": "#%02x%02x%02x" % tuple(int(c) for c in col)}
    return np.clip(out, 0, 255).astype(np.uint8), info


def seam_src(big, src, fc_local=None, add=None):
    """seam_fill.grow 용: 색을 빌릴 자기 픽셀에서 가장자리 어두운 테두리를 뺀 것, 덮을 자기 테두리(쉬는 자세에 가려진 곳).
    돌려줌 (src2, cover)."""
    a = big[..., 3]
    L = luma(big)
    if src.sum() < 50:
        return src, np.zeros_like(src)
    med = float(np.median(L[src]))
    din = distance_transform_edt(a >= 128)
    rim = src & (din <= RIM) & (L < med * 0.7)
    src2 = src & ~rim
    if src2.sum() < 50:
        return src, np.zeros_like(src)
    cover = np.zeros_like(src)
    if add is not None and add.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RIM + 1, 2 * RIM + 1))
        cover = rim & (cv2.dilate(add.astype(np.uint8), k) > 0)
        if fc_local is not None:
            cover &= fc_local >= 0.95
    return src2, cover


def smooth_colors(big, src, sigma=4.0):
    """seam_fill 늘린 곳 색: 안쪽 색을 부드럽게 번진 뒤 가장 가까운 것 (가까운 픽셀 하나씩이면 부챗살 줄무늬)."""
    rgb = big[..., :3].astype(np.float32)
    w = src.astype(np.float32)
    num = cv2.GaussianBlur(rgb * w[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    sm = num / np.maximum(den, 1e-4)[..., None]
    ok = src & (den > 0.2)
    if not ok.any():
        ok = src
    _, (iy, ix) = distance_transform_edt(~ok, return_indices=True)
    return np.clip(sm[iy, ix], 0, 255).astype(np.uint8)
