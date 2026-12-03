"""파츠 가장자리(누끼) 다듬기 (2026-11-14). step_export 가 파츠를 다 만든 뒤, PNG 로 쓰기 전에 부른다.

① 조각 정리 (SPINE_CRUMBS=0 끔): 파츠 안 30px 아래 떨어진 조각. 보이는 조각은 맞닿은 파츠에 넘기고(기본 자세 그대로일 때만),
   가려진(생성) 조각은 지운다.
② 가려진 가장자리 통일 (SPINE_EDGE_UNIFY=0 끔): 생성(rembg)·채우기 끝 가장자리를 0.5 문턱 뒤 같은 2px 경사로 다시 →
   rembg 의 여러 px 흐린 테두리와 칼로 자른 테두리가 같은 부드러움.
③ 앞 파츠 경계 안티에일리어싱 (SPINE_EDGE_AA=0 끔): 앞 파츠가 뒤 파츠 위에 놓인 경계 ±2px 띠에서
   원본 색 = α·앞색 + (1-α)·뒤 합성색 으로 α 를 풀고(알파 매팅), 앞 파츠는 그 α 와 섞임을 뺀 앞색을, 뒤 파츠는 띠 안을 깨끗한 제 색으로.
   → 기본 자세는 원본과 같고, 움직이면 앞 파츠 테두리가 원본처럼 부드럽고 뒤 파츠에 어두운 테두리 찌꺼기가 안 남는다.
   앞색·뒤색 차이가 작아 α 를 못 풀면 거리 2px 경사(1px 페더).
④ 뒤 파츠 외곽선 되살리기 (SPINE_BACK_OUTLINE=0 끔): 맞닿은 선을 지운 뒤 파츠의, 앞 파츠 밑에 숨은 가장자리에
   같은 색·굵기 선을 안쪽으로 그린다(기본 자세에선 안 보임).
실루엣 바깥 가장자리는 원본 알파 그대로.
"""
import os
import numpy as np
import cv2

EDGE_AA = os.environ.get("SPINE_EDGE_AA", "1") != "0"
EDGE_UNIFY = os.environ.get("SPINE_EDGE_UNIFY", "1") != "0"
CRUMBS = os.environ.get("SPINE_CRUMBS", "1") != "0"
BACK_OUTLINE = os.environ.get("SPINE_BACK_OUTLINE", "1") != "0"
# 경계 청소(edge_clean.py, 11-19)가 켜져 있으면 뒤 파츠 숨은 가장자리 선은 안 그음 (바깥 외곽선과 이어지는 곳만 edge_clean 이 그음)
EDGE_CLEAN = os.environ.get("SPINE_EDGE_CLEAN", "1") != "0"
CRUMB_PX = int(os.environ.get("SPINE_CRUMB_PX", "30"))
BAND = 2.0          # 경계 띠 반폭(px)
SOLID = 250         # 실루엣 안(원본 알파)
SOFT_SIGMA = float(os.environ.get("SPINE_EDGE_SIGMA", "1.0"))   # 가려진 가장자리·못 푼 곳 흐림 정도(px)


def _nearest(src_mask, query_mask, box=None):
    """query 픽셀마다 가장 가까운 src 픽셀 좌표 (ys, xs). box=(y0,y1,x0,x1) 안에서만 계산."""
    H, W = src_mask.shape
    if box is None:
        ys, xs = np.where(src_mask | query_mask)
        if not len(xs):
            return None
        box = (max(0, ys.min() - 2), min(H, ys.max() + 3), max(0, xs.min() - 2), min(W, xs.max() + 3))
    y0, y1, x0, x1 = box
    s = src_mask[y0:y1, x0:x1]
    q = query_mask[y0:y1, x0:x1]
    if not s.any() or not q.any():
        return None
    _, lab = cv2.distanceTransformWithLabels((~s).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ky, kx = np.where(s)
    look = np.zeros(lab.max() + 1, np.int64)
    look[lab[s]] = np.arange(len(ky))
    idx = look[lab[q]]
    return ky[idx] + y0, kx[idx] + x0


def _bbox(m, pad, H, W):
    ys, xs = np.where(m)
    if not len(xs):
        return None
    return (max(0, ys.min() - pad), min(H, ys.max() + pad + 1), max(0, xs.min() - pad), min(W, xs.max() + pad + 1))


def _dist(M):
    """M 안쪽 픽셀의 경계까지 거리(경계 픽셀 = 1), 바깥 픽셀의 M 까지 거리."""
    Mu = M.astype(np.uint8)
    d_in = cv2.distanceTransform(Mu, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - Mu, cv2.DIST_L2, 5)
    return d_in, d_out


def _ramp(d_in, d_out, M):
    """부호 거리로 2px 경사 알파: 경계 안쪽 픽셀 0.75, 바깥 픽셀 0.25 (1~1.5px 안티에일리어싱)."""
    sd = np.where(M, d_in - 0.5, -(d_out - 0.5))
    return np.clip(0.5 + sd / 2.0, 0, 1)


def _soft(M):
    """굳은 마스크를 σ=1px 로 흐린 뒤 경사(1.6배) → 계단을 펴면서 1~1.5px 부드러운 알파.
    곧은 경계에서 안쪽 픽셀 ≈0.8, 바깥 ≈0.2. 거리 경사와 달리 계단 모서리가 둥글어진다."""
    b = cv2.GaussianBlur(M.astype(np.float32), (0, 0), SOFT_SIGMA)
    return np.clip((b - 0.5) * 1.6 + 0.5, 0, 1)


def _top(layers, thr=128):
    H, W = layers[0].shape[:2]
    top = np.full((H, W), -1, np.int32)
    for i, L in enumerate(layers):
        top[L[..., 3] >= thr] = i
    return top


def _composite_at(layers, upto, ys, xs):
    """layers[0:upto] 를 (ys,xs) 픽셀에서 합성 → 곱해진 rgb(0..255), 알파(0..1)."""
    rgb = np.zeros((len(ys), 3), np.float32)
    al = np.zeros((len(ys), 1), np.float32)
    for L in layers[:upto]:
        px = L[ys, xs].astype(np.float32)
        a = px[:, 3:4] / 255
        rgb = px[:, :3] * a + rgb * (1 - a)
        al = a + al * (1 - a)
    return rgb, al


def crumbs(layers, parts, a, log):
    """30px 아래 떨어진 조각: 보이는 조각은 맞닿은 파츠로(기본 자세가 그대로일 때만), 가려진 조각은 지운다."""
    H, W = a.shape[:2]
    n = len(layers)
    top = _top(layers, 1)
    k3 = np.ones((3, 3), np.uint8)
    moved, dropped, kept = {}, {}, {}
    for i, L in enumerate(layers):
        if parts[i].get("background"):
            continue
        m = (L[..., 3] > 0).astype(np.uint8)
        nc, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if nc <= 2:
            continue
        big = int(np.argmax(st[1:, 4])) + 1
        for c in range(1, nc):
            if c == big or st[c, 4] >= CRUMB_PX:
                continue
            x, y, w, h = st[c, :4]
            y0, y1, x0, x1 = max(0, y - 3), min(H, y + h + 3), max(0, x - 3), min(W, x + w + 3)
            cm = lab[y0:y1, x0:x1] == c
            vis = cm & (top[y0:y1, x0:x1] == i)
            if not vis.any():   # 다른 파츠 밑에 가려진 조각(생성 찌꺼기) → 지움
                L[y0:y1, x0:x1][cm] = 0
                dropped[parts[i]["name"]] = dropped.get(parts[i]["name"], 0) + int(cm.sum())
                continue
            ring = (cv2.dilate(cm.astype(np.uint8), k3) > 0) & ~cm
            cand = {}
            for j in range(n):
                if j == i or parts[j].get("background"):
                    continue
                t = int((ring & (layers[j][y0:y1, x0:x1, 3] >= 128)).sum())
                if t:
                    cand[j] = t
            done = False
            for j in sorted(cand, key=lambda j: -cand[j]):
                # 기본 자세 그대로: j 와 i 사이(또는 j 보다 위) 다른 파츠가 이 조각 자리를 덮지 않을 때만
                cover = False
                for k in range(j + 1, n):
                    if k != i and (layers[k][y0:y1, x0:x1, 3][cm] > 0).any():
                        cover = True
                        break
                if cover:
                    continue
                Rj, Ri = layers[j][y0:y1, x0:x1], L[y0:y1, x0:x1]
                Rj[cm] = a[y0:y1, x0:x1][cm]
                Ri[cm] = 0
                key = f"{parts[i]['name']}→{parts[j]['name']}"
                moved[key] = moved.get(key, 0) + int(cm.sum())
                done = True
                break
            if not done:
                kept[parts[i]["name"]] = kept.get(parts[i]["name"], 0) + int(cm.sum())
    if moved or dropped:
        log("조각 정리: 넘김 " + (", ".join(f"{k} {v}" for k, v in moved.items()) or "없음")
            + " / 가려진 조각 지움 " + (", ".join(f"{k} {v}" for k, v in dropped.items()) or "없음")
            + (" / 못 옮겨 둠 " + ", ".join(f"{k} {v}" for k, v in kept.items()) if kept else ""))
    return {"moved": moved, "dropped": dropped, "kept": kept}


def unify_hidden(layers, parts, a):
    """가려진 가장자리(생성·채우기 끝, 실루엣 안)를 문턱 0.5 + 2px 경사로. 보이는 픽셀은 안 건드린다."""
    H, W = a.shape[:2]
    solid = a[..., 3] >= SOLID
    top = _top(layers)
    cnt = {}
    for i, L in enumerate(layers):
        if parts[i].get("background"):
            continue
        box = _bbox(L[..., 3] > 0, 4, H, W)
        if box is None:
            continue
        y0, y1, x0, x1 = box
        R = L[y0:y1, x0:x1]
        A = R[..., 3].astype(np.float32) / 255
        M = A >= 0.5
        d_in, d_out = _dist(M)
        hid = top[y0:y1, x0:x1] != i
        sol = solid[y0:y1, x0:x1]
        # 경계 바깥이 실루엣 안(=안쪽 가장자리)인 곳만
        inner_edge = M & (d_in <= BAND) & hid & (cv2.dilate((~M & sol).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
        outer = ~M & (d_out <= 1.5) & sol & hid
        if inner_edge.any():   # 바깥 픽셀은 가장 가까운 안쪽 가장자리가 위 조건일 때만
            nn = _nearest(M, outer, (0, R.shape[0], 0, R.shape[1]))
            if nn is not None:
                ok = inner_edge[nn[0], nn[1]]
                o2 = np.zeros_like(outer); o2[np.where(outer)[0][ok], np.where(outer)[1][ok]] = True
                outer = o2
                oy, ox = np.where(outer)
                R[oy, ox, :3] = R[nn[0][ok], nn[1][ok], :3]
        else:
            outer[:] = False
        tgt = inner_edge | outer
        if not tgt.any():
            continue
        newa = _soft(M)
        R[..., 3][tgt] = np.clip(np.round(newa[tgt] * 255), 0, 255).astype(np.uint8)
        cnt[parts[i]["name"]] = int(tgt.sum())
    return cnt


def matte_fronts(layers, parts, a, ink):
    """앞 파츠가 뒤 파츠 위에 놓인 경계 띠에서 알파 매팅 (뒤에서 앞으로)."""
    H, W = a.shape[:2]
    n = len(layers)
    solid = a[..., 3] >= SOLID
    src = a.astype(np.float32)
    srcp = src[..., :3] * (src[..., 3:4] / 255)          # 원본 곱해진 색
    top0 = _top(layers)                                   # 매팅 전 기본 자세 맨 위 파츠
    prot = [np.zeros((H, W), bool) for _ in range(n)]     # 이미 매팅한 띠(뒤 파츠 정리에서 건드리지 않음)
    rep = {}
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for i in range(n):
        if parts[i].get("background"):
            continue
        L = layers[i]
        box = _bbox(L[..., 3] > 0, 4, H, W)
        if box is None:
            continue
        y0, y1, x0, x1 = box
        M = L[y0:y1, x0:x1, 3] >= 128
        d_in, d_out = _dist(M)
        t = top0[y0:y1, x0:x1]
        sol = solid[y0:y1, x0:x1]
        O = ~M & (d_out <= BAND) & sol & (t >= 0) & (t < i)
        if not O.any():
            continue
        I = M & (d_in <= 1.5) & sol & (t == i) & (cv2.dilate(O.astype(np.uint8), k5) > 0)
        band = O | I
        by, bx = np.where(band)
        gy, gx = by + y0, bx + x0
        # ── 뒤 색 추정: 띠 안 '바로 아래 파츠' 의 띠 밖 깨끗한 제 색(보이던 원래 픽셀, 선 아닌 곳 우선).
        #    앞 파츠 밑(안쪽 띠)은 그 색으로 바꿔 둔다(가려진 채우기 끝의 어두운 찌꺼기 정리). 바깥 띠는 매팅 뒤 섞임만 뺀다.
        far = np.zeros((H, W), bool)
        far[y0:y1, x0:x1] = ~M & (d_out > BAND + 0.5)
        isO = O[by, bx]
        below = np.full(len(gy), -1, np.int32)
        for j in range(i):
            below[layers[j][gy, gx, 3] >= 128] = j
        Bcl = np.full((len(gy), 3), np.nan, np.float32)
        for j in np.unique(below):
            if j < 0:
                continue
            sel = np.where((below == j) & ~prot[j][gy, gx])[0]
            if not len(sel):
                continue
            q = np.zeros((H, W), bool); q[gy[sel], gx[sel]] = True
            clean = (top0 == j) & far & ~ink & solid
            if clean.sum() < 3:
                clean = (top0 == j) & far & solid
            bb = _bbox(q, 12, H, W)
            nn = _nearest(clean, q, bb) if bb else None
            if nn is None:
                continue
            # _nearest 는 행 우선 순서 → sel 도 행 우선(gy,gx 가 np.where 순서라 같다)
            d = np.hypot(nn[0] - gy[sel], nn[1] - gx[sel])
            okk = d <= 8
            Bcl[sel[okk]] = layers[j][nn[0][okk], nn[1][okk], :3]
            inn = sel[okk & ~isO[sel]]
            layers[j][gy[inn], gx[inn], :3] = Bcl[inn].astype(np.uint8)
        # ── 아래 합성색
        Cb, ab = _composite_at(layers, i, gy, gx)
        # ── 앞색: 경계 픽셀에서 한 칸 안쪽(d_in≈2) 제 보이는 픽셀 중 가장 가까운 것 (선이면 선 가운데 색)
        q = np.zeros((H, W), bool); q[gy, gx] = True
        deep = np.zeros((H, W), bool)
        deep[y0:y1, x0:x1] = M & (d_in > 1.5) & (d_in <= 2.5) & (t == i)
        qb = _bbox(q, 6, H, W)
        nn = _nearest(deep, q, qb)
        if nn is None:
            deep[y0:y1, x0:x1] = M & (t == i)
            nn = _nearest(deep, q, qb)
        if nn is None:
            continue
        F = L[nn[0], nn[1], :3].astype(np.float32)
        far_f = np.hypot(nn[0] - gy, nn[1] - gx) > 4
        # 바깥 띠는 경계 바로 안 픽셀(d_in≈1)도 앞색 후보 — 선이 1~2px 로 가늘면 d_in≈2 는 선 너머 색이라
        edge1 = np.zeros((H, W), bool)
        edge1[y0:y1, x0:x1] = M & (d_in <= 1.5) & (t == i)
        nn1 = _nearest(edge1, q, qb)
        F1 = L[nn1[0], nn1[1], :3].astype(np.float32) if nn1 is not None else F
        C = srcp[gy, gx]
        Bm = np.where(isO[:, None] & ~np.isnan(Bcl), Bcl, Cb)

        def solve(F):
            dFB = F - Bm
            den = (dFB ** 2).sum(1)
            am = np.clip(((C - Bm) * dFB).sum(1) / np.maximum(den, 1e-6), 0, 1)
            res = np.sqrt(((C - (am[:, None] * F + (1 - am[:, None]) * Bm)) ** 2).sum(1))
            # 두 색 차이가 작거나(못 풂), 두 색 섞임으로 설명이 안 되면(잔차 큼) 못 믿음
            conf = np.clip((np.sqrt(den) - 20) / 40, 0, 1) * (res < np.maximum(25, 0.3 * np.sqrt(den)))
            return am, res, conf
        am, res, conf = solve(F)
        am1, res1, conf1 = solve(F1)
        use1 = isO & ((conf1 > conf) | ((conf1 == conf) & (res1 < res)))
        am, conf = np.where(use1, am1, am), np.where(use1, conf1, conf)
        F = np.where(use1[:, None], F1, F)
        conf = conf * ~(far_f & ~use1)
        rp = _soft(M)[by, bx]
        # 못 믿는 곳: 안쪽은 흐린 마스크 경사, 바깥은 계단 오목한 곳(rp>0.3)만 — 엉뚱한 색 테두리를 안 만든다
        fb = np.where(isO, np.where(rp > 0.3, rp, 0), rp)
        al = conf * am + (1 - conf) * fb
        # 아래가 덜 덮인 곳은 불투명도 유지: α ≥ (a_s - ab)/(1 - ab)
        a_s = src[gy, gx, 3] / 255
        amin = np.where(ab[:, 0] < 0.999, (a_s - ab[:, 0]) / np.maximum(1 - ab[:, 0], 1e-6), 0)
        al = np.maximum(al, np.clip(amin, 0, 1))
        al[isO & (al < 0.04)] = 0
        # 바깥 띠: 뒤 파츠(바로 아래, 불투명) 색에서 앞색 섞임을 뺀다 → 기본 자세 그대로, 앞이 비키면 깨끗한 뒤 색
        okb = isO & (al <= 0.75) & (below >= 0)
        Bref = np.where(np.isnan(Bcl), C, Bcl)
        for j in np.unique(below[okb]):
            s_ = np.where(okb & (below == j))[0]
            Bp = (C[s_] - al[s_, None] * F[s_]) / (1 - al[s_, None])
            Bp = np.clip(Bp, np.minimum(Bref[s_], C[s_]) - 25, np.maximum(Bref[s_], C[s_]) + 25)
            layers[j][gy[s_], gx[s_], :3] = np.round(np.clip(Bp, 0, 255)).astype(np.uint8)
        Cb, ab = _composite_at(layers, i, gy, gx)
        # 남은 차이는 앞색으로 (기본 자세 정확히 원본), α 작을수록 추정 앞색 쪽으로
        Fx = (C - (1 - al[:, None]) * Cb) / np.maximum(al[:, None], 1e-6)
        w = np.clip((al - 0.15) / 0.35, 0, 1)[:, None]
        # 앞색은 추정 앞색·원본색 사이(±25)를 넘지 않게 — 넘는 건 α 추정 오차라 움직이면 엉뚱한 색 점이 된다
        lo, hi = np.minimum(F, C) - 25, np.maximum(F, C) + 25
        Fn = np.clip(w * np.clip(Fx, lo, hi) + (1 - w) * F, 0, 255)
        L[gy, gx, :3] = np.round(Fn).astype(np.uint8)
        L[gy, gx, 3] = np.round(al * 255).astype(np.uint8)
        prot[i][gy, gx] = True
        rep[parts[i]["name"]] = {"band": int(len(gy)), "matted": int((conf > 0.5).sum()), "out_px": int((isO & (al > 0)).sum())}
    return rep


def back_outline(layers, parts, a, seams, ink):
    """선을 지운 뒤 파츠의 '앞 파츠 밑에 숨은 가장자리'에 같은 색·굵기 선 (기본 자세에선 안 보임)."""
    H, W = a.shape[:2]
    n = len(layers)
    solid = a[..., 3] >= SOLID
    rep = {}
    for j in range(n):
        sj = seams[j] if seams is not None else None
        if sj is None or sj.sum() < 15 or parts[j].get("background"):
            continue
        L = layers[j]
        box = _bbox(L[..., 3] > 0, 6, H, W)
        y0, y1, x0, x1 = box
        M = L[y0:y1, x0:x1, 3] >= 128
        d_in, d_out = _dist(M)
        # 선 색·굵기: 지운 선 자리의 원본
        cols = a[sj][:, :3].astype(np.float32)
        lum = cols @ np.array([0.299, 0.587, 0.114], np.float32)
        ink_col = np.median(cols[lum <= np.median(lum)], 0)
        dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
        ridge = (dt >= cv2.dilate(dt, np.ones((3, 3), np.uint8))) & sj & (dt > 0)
        wdt = float(np.clip(2 * np.median(dt[ridge]) - 1 if ridge.any() else 2, 1.5, 4))
        # 앞 파츠(선을 가져간 쪽)가 불투명하게 덮은 곳, 앞 파츠 경계에서 3px 넘게 안쪽
        cover = np.zeros((y1 - y0, x1 - x0), bool)
        for i in range(j + 1, n):
            if parts[i].get("background"):
                continue
            Fi = layers[i][y0:y1, x0:x1, 3] >= 250
            if not Fi.any():
                continue
            if not (sj[y0:y1, x0:x1] & (cv2.dilate(Fi.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)).any():
                continue
            cover |= cv2.erode(Fi.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        edge = M & (d_in <= 1) & (cv2.dilate((~M & solid[y0:y1, x0:x1]).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        edge &= cover
        if edge.sum() < 10:
            continue
        reach = cv2.dilate(edge.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(wdt) + 3,) * 2)) > 0
        cov = np.clip(wdt + 0.5 - d_in, 0, 1) * (reach & M & cover)
        R = L[y0:y1, x0:x1]
        c = cov[..., None]
        R[..., :3] = np.round(R[..., :3] * (1 - c) + ink_col * c).astype(np.uint8)
        rep[parts[j]["name"]] = {"px": int((cov > 0).sum()), "width": round(wdt, 1), "color": [int(v) for v in ink_col]}
    return rep


def finish(a, owner, parts, layers, ink, seams=None, log=print):
    """layers: 파츠 순서(order) 대로 (H,W,4) uint8 전체 캔버스, 제자리에서 고친다. 보고 dict."""
    rep = {}
    if not layers:
        return rep
    if CRUMBS:
        rep["crumbs"] = crumbs(layers, parts, a, log)
    if EDGE_UNIFY:
        rep["unify"] = unify_hidden(layers, parts, a)
    if EDGE_AA:
        rep["aa"] = matte_fronts(layers, parts, a, ink)
        log("가장자리 매팅(앞 파츠 띠 px): " + ", ".join(f"{k} {v['band']}" for k, v in rep["aa"].items()))
    if BACK_OUTLINE and not EDGE_CLEAN:
        rep["outline"] = back_outline(layers, parts, a, seams, ink)
        log("뒤 파츠 외곽선 되살림: " + (", ".join(f"{k} {v['px']}px/{v['width']}" for k, v in rep["outline"].items()) or "없음"))
    return rep
