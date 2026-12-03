"""음영 다루기 (2026-11-14 사용자 "가려진 곳은 밝은 톤으로, 큰 관절 그림자는 따로 슬롯으로").

가려진 곳은 앞 파츠가 비켜야만 보인다 → 그땐 그림자를 드리운 것도 비켜 있으니 그 자리는 받는 파츠의 밝은(기본) 톤이어야 한다.
그런데 보이는 파츠에서 색을 빌려 오면 앞 파츠 가장자리 옆에 드리운 그림자 띠 색까지 따라 들어간다.

cast_model(): 받는 파츠(rec)에서 가리는 파츠(occ) 가장자리 옆 띠 안에만 몰려 있고(띠 밖엔 거의 없는 색),
              색상은 같고 더 밝은 '띠 밖 기본 톤'이 있는 픽셀 = 드리운 그림자. 그 톤·비율·마스크를 돌려준다.
lit_fill():   채운 픽셀 중 그림자 톤인 것을 기본 톤으로 되밝힘 (결·선은 남기고 비율만 나눔) — 1번
relight():    그림자 마스크 안을 비율 지도로 나눠 기본 톤으로 + 곱하기(multiply) 그림 — 2번 (spine_parts.step_shadows)
"""
import os

import numpy as np
import cv2

MIN_DL = float(os.environ.get("SPINE_SHADOW_DL", "10"))       # 그림자 = 같은 색상 기본 톤보다 L 이 이만큼 넘게 어두움
ENRICH = float(os.environ.get("SPINE_SHADOW_ENRICH", "3"))    # 띠 안 비율 / 띠 밖 비율이 이 배 넘는 색만 (띠 밖에도 흔한 색 = 원래 결 그늘)
LIT_MIN = float(os.environ.get("SPINE_SHADOW_LITMIN", "30"))  # 기본 톤이 이보다 어두우면(검은 옷·검은 나무) 그림자를 따지지 않음
MAX_DL = float(os.environ.get("SPINE_SHADOW_MAXDL", "45"))    # 이보다 큰 차이는 그림자가 아니라 다른 재질(남색 천 옆 밝은 수정 등)
TONE_TOL = 12.0                                               # 채운 픽셀이 그림자 톤과 이 Lab 거리 안이면 그림자 톤으로 봄
LB, AB, NB = 4.0, 5.0, 32                                     # 색 칸: L 4, a·b 5 단위, 축마다 32칸


def lab(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb[..., :3]).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def lab2rgb(px):
    px = np.asarray(px, np.float32).reshape(-1, 1, 3)
    return np.clip(cv2.cvtColor(px, cv2.COLOR_LAB2RGB).reshape(-1, 3) * 255, 0, 255)


def _bins(L):
    iL = np.clip((L[..., 0] / LB).astype(np.int32), 0, NB - 1)
    ia = np.clip(((L[..., 1] + 80) / AB).astype(np.int32), 0, NB - 1)
    ib = np.clip(((L[..., 2] + 80) / AB).astype(np.int32), 0, NB - 1)
    return (iL * NB + ia) * NB + ib


def _box3(h):
    """32³ 칸 히스토그램을 3×3×3 으로 펴기 (가까운 색끼리 같이 세기)."""
    p = np.pad(h, 1)
    s = np.zeros_like(h)
    for dz in range(3):
        for dy in range(3):
            for dx in range(3):
                s += p[dz:dz + NB, dy:dy + NB, dx:dx + NB]
    return s


def _modes(px, k=8):
    if len(px) > 20000:
        px = px[np.random.RandomState(0).choice(len(px), 20000, replace=False)]
    k = max(1, min(k, len(px) // 20))
    _, lb, cen = cv2.kmeans(px.astype(np.float32), k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5), 3,
                            cv2.KMEANS_PP_CENTERS)
    cnt = np.bincount(lb.ravel(), minlength=k) / len(lb)
    keep = cnt >= 0.02
    return cen[keep], cnt[keep]


def _normblur(v, w, sigma):
    """가중 가우스 평균 (w=0 인 곳은 둘레 값으로)."""
    k = int(sigma * 3) * 2 + 1
    den = cv2.GaussianBlur(w.astype(np.float32), (k, k), sigma)
    if v.ndim == 3:
        num = cv2.GaussianBlur(v * w[..., None], (k, k), sigma)
        return num / np.maximum(den, 1e-4)[..., None], den
    num = cv2.GaussianBlur(v * w, (k, k), sigma)
    return num / np.maximum(den, 1e-4), den


def cast_model(rgb, rec, occ, ink=None, band=None, min_dl=MIN_DL, lit_min=LIT_MIN):
    """받는 파츠 rec(보이는 불투명 픽셀) 위에 가리는 파츠 occ 가 드리운 그림자를 찾는다.
    돌려줌 None(뚜렷한 그림자 없음) 또는 dict:
      mask  드리운 그림자 픽셀(전체 그림 크기, 선 포함), ref 그 픽셀의 기본(밝은) 톤 RGB, dl 평균 L 차, dlmap 픽셀별 L 차, px 픽셀 수,
      modes 띠 밖 기본 톤들(Lab), tones [{shadow, lit(Lab), ratio(RGB, 그림자/기본)}], band 띠 폭."""
    H, W = rec.shape
    area = int(rec.sum())
    if area < 400 or not occ.any():
        return None
    band = float(band or np.clip(0.10 * np.sqrt(area), 8, 36))
    ys, xs = np.where(rec)
    pad = int(band * 2) + 4
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
    rc, oc = rec[y0:y1, x0:x1], occ[y0:y1, x0:x1]
    if not oc.any():
        return None
    ik = ink[y0:y1, x0:x1] if ink is not None else np.zeros_like(rc)
    d = cv2.distanceTransform((~oc).astype(np.uint8), cv2.DIST_L2, 5)
    Lc = lab(rgb[y0:y1, x0:x1])
    ok = rc & ~ik & (Lc[..., 0] > 6)
    near, far = ok & (d <= band), ok & (d > 1.5 * band)
    if near.sum() < 60 or far.sum() < 200:
        return None
    q = _bins(Lc)
    hn = _box3(np.bincount(q[near], minlength=NB ** 3).reshape(NB, NB, NB).astype(np.float32)).ravel()
    hf = _box3(np.bincount(q[far], minlength=NB ** 3).reshape(NB, NB, NB).astype(np.float32)).ravel()
    pn, pf = hn / hn.sum(), hf / hf.sum()
    enr = pn / (pf + 2.0 / far.sum())
    cand = near & (enr[q] >= ENRICH)
    if cand.sum() < 30:
        return None
    modes, cnt = _modes(Lc[far])
    P = Lc[cand]
    dab = np.linalg.norm(P[:, None, 1:] - modes[None, :, 1:], axis=-1)
    chroma = np.linalg.norm(modes[:, 1:], axis=-1)
    tol = 12 + 0.35 * chroma
    dL = modes[None, :, 0] - P[:, None, 0]
    valid = (dab <= tol[None]) & (dL >= min_dl) & (dL <= MAX_DL) & (modes[None, :, 0] >= lit_min)
    score = np.where(valid, dab + 0.15 * dL, np.inf)   # 같은 색상 중 덜 밝은 기본 톤 (가장 밝은 하이라이트로 되밝히면 주황 얼룩, 11-14 시험 그림 허리띠 자락)
    pick = score.argmin(1)
    hit = np.isfinite(score.min(1))
    if hit.sum() < 30:
        return None
    asg = np.full(rc.shape, -1, np.int32)
    cy, cx = np.where(cand)
    asg[cy[hit], cx[hit]] = pick[hit]
    # 자리: 가리는 파츠 가장자리에 붙은 덩어리만
    sp = (asg >= 0).astype(np.uint8)
    sp = cv2.morphologyEx(sp, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    sp = cv2.morphologyEx(sp, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lb, st, _ = cv2.connectedComponentsWithStats(sp, connectivity=8)
    edge = (d <= 3)
    keep = np.zeros(n, bool)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] >= 30 and (edge & (lb == k)).sum() >= 5:
            keep[k] = True
    S = keep[lb] & rc & (d <= 1.3 * band)
    S = (cv2.morphologyEx(S.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) & rc
    asg[~S] = -1
    if asg.max() < 0:
        return None
    ok_s = asg >= 0
    dls = modes[asg[ok_s], 0] - Lc[ok_s][:, 0]
    px = int(S.sum())
    if px < max(120, 0.006 * area) or float(dls.mean()) < min_dl:
        return None
    # 픽셀마다 기본 톤: 배정된 띠 밖 톤, 선·빈 곳은 가장 가까운 배정 픽셀 것
    mode_rgb = lab2rgb(modes)
    _, lab_i = cv2.distanceTransformWithLabels((~ok_s).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    sy, sx = np.where(ok_s)
    look = np.zeros(lab_i.max() + 1, np.int64)
    look[lab_i[ok_s]] = np.arange(len(sy))
    nearest = look[lab_i]
    ref_c = mode_rgb[asg[sy[nearest], sx[nearest]]].reshape(*rc.shape, 3)
    tones = []
    src = rgb[y0:y1, x0:x1, :3].astype(np.float32)
    for m in np.unique(asg[ok_s]):
        mm = asg == m
        sh = Lc[mm].mean(0)
        ratio = np.clip(np.median(src[mm] / np.maximum(mode_rgb[m], 1), 0), 0.05, 1.0)
        tones.append({"shadow": sh, "lit": modes[m], "ratio": ratio, "px": int(mm.sum())})
    dlm = np.zeros(rc.shape, np.float32)
    dlm[ok_s] = dls
    full = lambda v, fillv: _paste(v, (H, W), (y0, y1, x0, x1), fillv)
    return {"mask": full(S, False), "ref": full(ref_c.astype(np.float32), 0), "dl": float(dls.mean()), "px": px, "dlmap": full(dlm, 0),
            "modes": modes, "tones": tones, "band": band, "box": (x0, y0, x1, y1), "near_px": int(near.sum())}


def _paste(v, shape, box, fillv):
    y0, y1, x0, x1 = box
    out = np.full(shape + v.shape[2:], fillv, v.dtype)
    out[y0:y1, x0:x1] = v
    return out


def _lab_rgb(L):
    """Lab(H,W,3 float) → RGB float 0~255."""
    return np.clip(cv2.cvtColor(L.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255)


def shadow_factor(rgb, model, region=None, sigma=2.5):
    """그림자 곱하기 비율 지도 F (H,W,3, 0~1, 1=그대로). 되밝힌 그림 × F = 원래 그림자 픽셀.
    되밝힘은 Lab 에서 '기본 톤 − 그림자 톤' 만큼 옮김(부드럽게 편 것, L 은 올리기만) → 채널별로 나누면 진한 빨강이 노랗게 뜨던 것 막음.
    region: F 를 둘 곳(받는 파츠 클립 안·원래 보이던 자리). 띠 둘레 2px 은 옮김 0 으로 같이 세서 경계가 이어지게."""
    S = model["mask"] if region is None else (model["mask"] & region)
    if not S.any():
        return None, S
    G = cv2.dilate(S.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if region is not None:
        G &= region
    _, li = cv2.distanceTransformWithLabels((~S).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    sy, sx = np.where(S)
    look = np.zeros(li.max() + 1, np.int64)
    look[li[S]] = np.arange(len(sy))
    nn = look[li]
    ref = model["ref"][sy[nn], sx[nn]]
    Lt = lab(rgb)
    Lr = lab(np.clip(ref, 0, 255).astype(np.uint8))
    off = Lr - Lt
    off[..., 0] = np.maximum(off[..., 0], 0)
    w = (S & (Lt[..., 0] > 12)).astype(np.float32) + 0.5 * (G & ~S)
    off[~S] = 0
    O, den = _normblur(off.astype(np.float32), w, sigma)
    O = np.where((den > 1e-3)[..., None], O, 0)
    soft = cv2.GaussianBlur(S.astype(np.float32), (5, 5), 1.0)
    soft = np.clip(np.maximum(soft * 1.6, S), 0, 1)
    relit = _lab_rgb(Lt + O * soft[..., None])
    src = rgb[..., :3].astype(np.float32)
    F = np.clip(src / np.maximum(relit, 1), 0.05, 1.0)
    F[~G] = 1.0
    return F.astype(np.float32), G


def relight(rgb, F):
    """rgb / F (곱하기로 되돌리면 원래 모습). F 는 rgb/255 보다 작아지지 않게 다듬어 넘침 없이 되돌아오게."""
    src = rgb[..., :3].astype(np.float32)
    F = np.maximum(F, src / 255.0)
    F = np.maximum(F, 0.05)
    Fq = np.round(F * 255) / 255
    out = np.clip(np.round(src / np.maximum(Fq, 1e-3)), 0, 255)
    return out.astype(np.uint8), Fq.astype(np.float32)


def lit_fill(rgb, gen, model, box=None, sigma=4.0):
    """채운 픽셀(gen) 중 드리운 그림자 톤인 것을 기본 톤으로 되밝힘 (Lab 에서 '기본 − 그림자' 만큼, 부드럽게).
    rgb·gen 은 box 로 자른 칸. 원래 결 그늘(띠 밖에도 있는 톤)은 그대로 둔다. 돌려줌 (rgb, 되밝힌 픽셀 수)."""
    if model is None or not model["tones"] or not gen.any():
        return rgb, 0
    L = lab(rgb)
    g = L[gen]
    sh = np.array([t["shadow"] for t in model["tones"]], np.float32)
    lit = np.array([t["lit"] for t in model["tones"]], np.float32)
    ds = np.linalg.norm(g[:, None] - sh[None], axis=-1)
    dm = np.linalg.norm(g[:, None] - model["modes"][None], axis=-1).min(1)
    t = ds.argmin(1)
    dsm = ds.min(1)
    hit = (dsm < TONE_TOL) & (dsm < 0.8 * dm)
    if hit.sum() < 20:
        return rgb, 0
    shift = lit - sh
    shift[:, 0] = np.maximum(shift[:, 0], 0)
    off = np.zeros(rgb.shape[:2] + (3,), np.float32)
    w = np.zeros(rgb.shape[:2], np.float32)
    gy, gx = np.where(gen)
    off[gy[hit], gx[hit]] = shift[t[hit]]
    w[gy[hit], gx[hit]] = 1
    w2 = w + 0.3 * (gen & (w == 0))   # 그림자 톤 아닌 채운 픽셀은 옮김 0 으로 같이 세서 경계가 부드럽게
    O, den = _normblur(off, w2, sigma)
    O = np.where((den > 1e-3)[..., None], O, 0)
    zone = (cv2.dilate((w > 0).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0) & gen
    out = rgb.copy()
    new = _lab_rgb(L + O)
    out[zone] = np.round(new[zone]).astype(np.uint8)
    return out, int(hit.sum())


def crop_model(model, box):
    """cast_model 결과를 box(x0,y0,x1,y1) 칸 기준으로 (lit_fill·color_match 용 mask 만 자름)."""
    if model is None:
        return None
    x0, y0, x1, y1 = box
    m = dict(model)
    m["mask"] = model["mask"][y0:y1, x0:x1]
    return m


def clip_polygon(alpha, prefer=None, max_vertices=40):
    """받는 파츠 알파에서 클리핑 다각형 (점 수 적게). prefer 와 가장 많이 겹치는 덩어리. 돌려줌 (N,2) int 또는 None."""
    m = (alpha > 127).astype(np.uint8)
    m = cv2.erode(m, np.ones((3, 3), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    if prefer is not None and len(cs) > 1:
        def ov(c):
            z = np.zeros_like(m)
            cv2.drawContours(z, [c], -1, 1, -1)
            return int((z.astype(bool) & prefer).sum())
        c = max(cs, key=ov)
    else:
        c = max(cs, key=cv2.contourArea)
    eps = 1.0
    while True:
        p = cv2.approxPolyDP(c, eps, True)
        if len(p) <= max_vertices or eps > 60:
            break
        eps *= 1.25
    p = p.reshape(-1, 2)
    return p if len(p) >= 3 else None


MAX_SHADOWS = int(os.environ.get("SPINE_SHADOW_MAX", "3"))     # 캐릭터 하나에 따로 뺄 그림자 수 상한
BIG = float(os.environ.get("SPINE_SHADOW_BIG", "0.02"))          # 받는·드리우는 파츠 둘 다 실루엣의 이 비율 넘게 커야 (큰 관절만)


def pick_shadows(a, owner, order, part_bone, bone_parent, ink=None, skip=()):
    """큰 부모-자식 관절에서 앞(자식 뼈) 파츠가 뒤(부모 뼈) 파츠에 드리운 그림자를 고른다 (점수 = 픽셀 × 평균 L 차, 상위 MAX_SHADOWS).
    받는 파츠 하나에서 '앞 파츠 전부' 가장자리 띠로 그림자를 찾고, 덩어리마다 가까운 자식 뼈 파츠(큰 것 우대)를 드리운 쪽으로 정한다
    (시험 그림 목 그림자는 작은 목 리본 옆이지만 드리운 건 머리)."""
    sil = max(1, int((a[..., 3] > 16).sum()))
    area = {n: int((owner == i).sum()) for i, n in enumerate(order)}
    with_parts = set(part_bone.values())

    def up(b):
        p = bone_parent.get(b)
        while p and p not in with_parts:
            p = bone_parent.get(p)
        return p
    found = []
    for i, R in enumerate(order):
        rb = part_bone.get(R)
        if R in skip or not rb or area[R] < BIG * sil:
            continue
        rel = [(j, C) for j, C in enumerate(order) if j > i and C not in skip and part_bone.get(C) not in (None, rb)
               and up(part_bone.get(C)) == rb and area[C] >= BIG * sil]
        if not rel:
            continue
        rec = (owner == i) & (a[..., 3] >= 250)
        m = cast_model(a, rec, (owner > i), ink)
        if m is None:
            continue
        n, lb = cv2.connectedComponents(m["mask"].astype(np.uint8), connectivity=8)
        dist = {C: cv2.distanceTransform((owner != j).astype(np.uint8), cv2.DIST_L2, 5) for j, C in rel}
        groups = {}
        for k in range(1, n):
            comp = lb == k
            best = None
            for j, C in rel:
                cnt = int((comp & (dist[C] <= 2 * m["band"])).sum())
                if cnt < 0.3 * comp.sum():
                    continue
                w = cnt * np.sqrt(area[C])
                if best is None or w > best[0]:
                    best = (w, C)
            if best:
                groups[best[1]] = groups.get(best[1], np.zeros_like(comp)) | comp
        for C, g in groups.items():
            px = int(g.sum())
            dv = m["dlmap"][g & (m["dlmap"] > 0)]
            dl = float(dv.mean()) if len(dv) else 0.0
            if px < max(120, 0.006 * area[R]) or dl < MIN_DL:
                continue
            sub = dict(m, mask=g, px=px, dl=dl)
            found.append({"receiver": R, "caster": C, "model": sub, "px": px, "dl": round(dl, 1), "score": px * dl})
    found.sort(key=lambda s: -s["score"])
    return found[:MAX_SHADOWS]


# ───── 11-16 레이어 모드: 모든 앞→뒤 맞닿음에서 그림자 따로 (사용자 "레이어랑 그림자를 따로 관리") ─────
ALL_MIN = float(os.environ.get("SPINE_SHADOW_ALL_MIN", "0.004"))   # 받는·드리우는 파츠 둘 다 실루엣의 이 비율↑ (눈·작은 장식은 빼기)
MAX_ALL = int(os.environ.get("SPINE_SHADOW_MAX_ALL", "16"))
CONTACT_BAND = float(os.environ.get("SPINE_SHADOW_CONTACT_BAND", "8"))   # 접촉 그늘 띠 폭(px)
CONTACT_DL = float(os.environ.get("SPINE_SHADOW_CONTACT_DL", "6"))       # 접촉 그늘은 더 옅어도 (L 6↑)


def pick_shadows_all(a, owner, order, ink=None, skip=()):
    """뼈 관계와 상관없이 맞닿은 모든 앞(C)→뒤(R) 쌍. 받는 파츠마다
    ① 드리운 그림자(cast): cast_model 기본 띠 ② 접촉 그늘(contact): ①이 없는 쌍에서 좁은 띠(8px)·옅은 차(L6↑) — 원본에 실제 있는 어두움만
    (쉬는 자세 모습이 원본과 같아야 하니 지어낸 그늘은 없음). 덩어리마다 가장 가까운 맞닿은 앞 파츠가 드리운 쪽.
    거름: 그림자가 드리운 파츠 넓이보다 크면(원래 어두운 재질) 버림, 띠 평균 거리가 띠 폭보다 멀면 버림."""
    sil = max(1, int((a[..., 3] > 16).sum()))
    area = {n: int((owner == i).sum()) for i, n in enumerate(order)}
    k7 = np.ones((7, 7), np.uint8)
    found = []
    for i, R in enumerate(order):
        if R in skip or area[R] < ALL_MIN * sil:
            continue
        recd = cv2.dilate((owner == i).astype(np.uint8), k7) > 0
        rel = [(j, C) for j, C in enumerate(order) if j > i and C not in skip and area[C] >= ALL_MIN * sil
               and int(((owner == j) & recd).sum()) >= 15]
        if not rel:
            continue
        rec = (owner == i) & (a[..., 3] >= 250)
        occ = np.isin(owner, [j for j, _ in rel])
        dist = {C: cv2.distanceTransform((owner != j).astype(np.uint8), cv2.DIST_L2, 5) for j, C in rel}
        used = np.zeros(owner.shape, bool)
        got_pairs = set()
        for kind, band, mdl in (("cast", None, MIN_DL), ("contact", CONTACT_BAND, CONTACT_DL)):
            m = cast_model(a, rec, occ, ink, band=band, min_dl=mdl)
            if m is None:
                continue
            msk = m["mask"] & ~used
            n, lb = cv2.connectedComponents(msk.astype(np.uint8), connectivity=8)
            groups = {}
            for k in range(1, n):
                comp = lb == k
                best = None
                for j, C in rel:
                    cnt = int((comp & (dist[C] <= 2 * m["band"])).sum())
                    if cnt < 0.3 * comp.sum():
                        continue
                    w = cnt * np.sqrt(area[C])
                    if best is None or w > best[0]:
                        best = (w, C)
                if best:
                    groups[best[1]] = groups.get(best[1], np.zeros_like(comp)) | comp
            for C, g in groups.items():
                if kind == "contact" and C in got_pairs:
                    continue
                px = int(g.sum())
                dv = m["dlmap"][g & (m["dlmap"] > 0)]
                dl = float(dv.mean()) if len(dv) else 0.0
                md = float(dist[C][g].mean())
                if px < max(60, 0.003 * area[R]) or dl < mdl or px > area[C] or md > m["band"]:
                    continue
                sub = dict(m, mask=g, px=px, dl=dl)
                used |= g
                got_pairs.add(C)
                found.append({"receiver": R, "caster": C, "model": sub, "px": px, "dl": round(dl, 1), "score": px * dl, "kind": kind,
                              "mean_dist": round(md, 1)})
    found.sort(key=lambda s: -s["score"])
    return found[:MAX_ALL]
