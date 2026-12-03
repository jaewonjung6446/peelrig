"""파츠 앞뒤 순서를 원화에 맞추기 (2026-11-30 사용자 "스파인 남은 문제는 레이어 순서가 원화랑 일치하지 않는 부분 같다").

파츠 순서(pick.json z, layout.json order, 스파인 슬롯 순서)는 클로드가 고른 z·큐웬 레이어 순서를 따르는데, 원화의 앞뒤와 다를 수 있다.
여기서는 두 파츠가 겹치는 곳마다 각 파츠 색이 원화(source.png)와 더 맞는 쪽을 '앞(보이는 쪽)'으로 본다.
가려진 곳을 GPT·인페인트로 채운 쪽은 원화와 안 맞으니 자연히 '뒤' 표가 된다.
겹침 쌍마다 앞뒤를 정하고(표가 모자라거나 비슷하면 판정 안 함), 강한 쌍부터 넣되 고리가 생기는 약한 쌍은 버린 뒤
위상 정렬한다. 같은 조건이면 원래 순서를 지켜(판정 안 된 쌍은 기존 순서 그대로) 바뀌는 곳을 줄인다.
애니 중 앞뒤 바꾸기는 건드리지 않는다(기본 순서만).

끄기: QWEN_ZORDER=0
  python zorder.py <run 폴더>...   # 분석만(쓰지 않음): 틀린 쌍·조립 MAE 전후
"""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def enabled():
    return os.environ.get("QWEN_ZORDER", "1").strip().lower() not in ("0", "false", "off", "no")


def _rgba(im, shape):
    a = np.asarray(im)
    if a.shape[:2] != shape:
        a = np.array(Image.fromarray(a).resize((shape[1], shape[0]), Image.LANCZOS))
    return a


def composite(imgs, order):
    """imgs: RGBA 배열 목록, order: 뒤→앞 인덱스."""
    H, W = imgs[0].shape[:2]
    acc = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for i in order:
        acc.alpha_composite(Image.fromarray(imgs[i]))
    return np.array(acc)


def mae(src, ass):
    """check.json assembled_mae 와 같은 잣대: 원화·조립 둘 다 있는 곳 평균 RGB 차."""
    sa = src[..., 3] > 128
    aa = ass[..., 3] > 128
    m = sa & aa
    if not m.any():
        return None
    return float(np.abs(ass[..., :3].astype(np.int32) - src[..., :3].astype(np.int32)).mean(-1)[m].mean())


def register(src, im, r=40, gain=0.12):
    """GPT 가 파츠를 원화보다 조금 밀어 그렸으면(11-30 무 주름 깃: 왼쪽으로 약 45px) 그 어긋남을 찾음(평행 이동만).
    밀린 그림이 원화의 다른 파츠 자리에 놓여 '그 파츠가 앞'이라는 잘못된 표가 나오지 않게, 표는 맞춘 자리에서 센다.
    오차가 gain 이상 줄 때만 옮김. 돌려줌: (dx, dy)."""
    s = 2
    S = cv2.resize(src, (src.shape[1] // s, src.shape[0] // s), interpolation=cv2.INTER_AREA).astype(np.float32)
    P = cv2.resize(im, (im.shape[1] // s, im.shape[0] // s), interpolation=cv2.INTER_AREA).astype(np.float32)
    ys, xs = np.nonzero(P[..., 3] > 128)
    if len(xs) < 50:
        return 0, 0
    if len(xs) > 40000:
        k = np.random.default_rng(0).choice(len(xs), 40000, replace=False)
        ys, xs = ys[k], xs[k]
    h, w = S.shape[:2]
    col = P[ys, xs, :3]

    def err(dx, dy):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < h) & (x2 >= 0) & (x2 < w)
        if ok.sum() < 0.8 * len(ys):
            return 1e9
        t = S[y2[ok], x2[ok]]
        e = np.abs(t[:, :3] - col[ok]).mean(-1)
        e = np.where(t[:, 3] > 128, e, 120.0)      # 원화 바깥으로 나가면 큰 벌점
        return float(e.mean())

    rr = r // s
    e0 = err(0, 0)
    best = (e0, 0, 0)
    for dy in range(-rr, rr + 1, 2):
        for dx in range(-rr, rr + 1, 2):
            e = err(dx, dy)
            if e < best[0]:
                best = (e, dx, dy)
    _, bx, by = best
    for dy in range(by - 1, by + 2):
        for dx in range(bx - 1, bx + 2):
            e = err(dx, dy)
            if e < best[0]:
                best = (e, dx, dy)
    if best[0] > e0 * (1 - gain):
        return 0, 0
    return best[1] * s, best[2] * s


def shift(im, dx, dy):
    if not dx and not dy:
        return im
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(im, M, (im.shape[1], im.shape[0]), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))


def pair_votes(src, imgs, names=None, blur=1.2, good=28.0, margin=12.0):
    """겹침 쌍마다 앞뒤 표. 돌려줌: [{i, j, ov, vi, vj}] (vi = i 가 원화와 더 맞는 픽셀 수)."""
    H, W = src.shape[:2]
    sa = src[..., 3] > 128
    S = cv2.GaussianBlur(src[..., :3].astype(np.float32), (0, 0), blur)
    A = [im[..., 3] > 128 for im in imgs]
    D = []
    for im in imgs:
        P = cv2.GaussianBlur(im[..., :3].astype(np.float32), (0, 0), blur)
        D.append(np.abs(P - S).mean(-1))
    # 파츠 테두리 2px 은 반투명·외곽선이라 뺌
    core = [cv2.erode(a.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for a in A]
    out = []
    n = len(imgs)
    for i in range(n):
        for j in range(i + 1, n):
            ov = core[i] & core[j] & sa
            k = int(ov.sum())
            if k < 80:
                continue
            di, dj = D[i][ov], D[j][ov]
            ok = (np.minimum(di, dj) < good) & (np.abs(di - dj) > margin)
            vi = int((ok & (di < dj)).sum())
            vj = int((ok & (dj < di)).sum())
            # 겹친 곳이 여러 덩이면 덩이마다 이긴 쪽을 따로 봄: 어떤 덩이는 i 가, 어떤 덩이는 j 가 앞이면 '얽힘'
            # (11-30 시험: 한 가지가 위쪽 장식은 가리고 아래쪽 장식 뒤로는 들어감)
            ci = cj = 0
            ncomp, lab = cv2.connectedComponents(cv2.dilate(ov.astype(np.uint8), np.ones((9, 9), np.uint8)), connectivity=8)
            if ncomp > 2:
                wi_m = np.zeros((H, W), bool)
                wi_m[ov] = (ok & (di < dj))
                wj_m = np.zeros((H, W), bool)
                wj_m[ov] = (ok & (dj < di))
                li = np.bincount(lab[wi_m], minlength=ncomp)
                lj = np.bincount(lab[wj_m], minlength=ncomp)
                for c in range(1, ncomp):
                    if li[c] + lj[c] < 60:
                        continue
                    if li[c] > 2 * lj[c]:
                        ci += int(li[c] - lj[c])
                    elif lj[c] > 2 * li[c]:
                        cj += int(lj[c] - li[c])
            out.append({"i": i, "j": j, "ov": k, "vi": vi, "vj": vj, "ci": ci, "cj": cj})
    return out


def decide(votes, area_src, min_votes=None, min_share=0.6):
    # min_share 0.6: 얽힌 쌍(약초·밧줄이 솔 위·솔 채움이 약초 아래 둘 다 보임)은 한쪽 순서로 못 고치니 건드리지 않는다
    # (11-30 시험: 0.37·0.48 쌍을 뒤집으면 MAE 는 줄어도 작은 장식이 가려짐).
    """표 → 앞뒤 판정. 돌려줌: [(back, front, weight, share)]."""
    if min_votes is None:
        # 실루엣 넓이의 0.2% 미만 표는 판정 안 함: 그만큼 작은 겹침은 순서보다 GPT 가 조금 다른 자리에 그린 것
        # (11-30 시험: 자리 어긋난 작은 장식을 뒤로 보내 숨기던 것)
        min_votes = max(150, int(area_src * 0.002))
    edges = []
    for v in votes:
        tot = v["vi"] + v["vj"]
        if tot < min_votes:
            continue
        share = (v["vi"] - v["vj"]) / tot          # +면 i 가 앞
        if abs(share) < min_share:
            continue
        lo, hi = sorted((v.get("ci", 0), v.get("cj", 0)))
        if lo >= 60 and lo >= 0.25 * hi:      # 덩이마다 앞뒤가 갈림 = 얽힘, 한 순서로 못 맞춤
            continue
        w = abs(v["vi"] - v["vj"])
        if share > 0:
            edges.append((v["j"], v["i"], w, round(share, 2)))
        else:
            edges.append((v["i"], v["j"], w, round(-share, 2)))
    return edges


def _reach(adj, a, b):
    st, seen = [a], {a}
    while st:
        x = st.pop()
        if x == b:
            return True
        for y in adj[x]:
            if y not in seen:
                seen.add(y)
                st.append(y)
    return False


def topo(n, edges):
    """고리(서로 얽힌 파츠 묶음) 안의 쌍은 모두 버리고(= 그 묶음끼리는 기존 순서), 나머지로 원래 순서(인덱스 작은 것 먼저)를
    우선하는 위상 정렬. 돌려줌: (순서, 쓴 쌍, 버린 쌍)."""
    full = {i: set() for i in range(n)}
    for b, f, *_ in edges:
        full[b].add(f)
    comp = {}
    for i in range(n):   # 같은 고리 = 서로 닿는 두 점
        comp[i] = frozenset(j for j in range(n) if j == i or (_reach(full, i, j) and _reach(full, j, i)))
    adj = {i: set() for i in range(n)}
    used, dropped = [], []
    for e in sorted(edges, key=lambda e: -e[2]):
        b, f = e[0], e[1]
        if f in comp[b] or _reach(adj, f, b):
            dropped.append(e)
            continue
        adj[b].add(f)
        used.append(e)
    # 고리 묶음 안은 기존 순서를 지킴(묶음 밖 쌍이 끼어들어도 서로 뒤집히지 않게)
    for b in range(n):
        for f in comp[b]:
            if b < f and not _reach(adj, f, b):
                adj[b].add(f)
    indeg = [0] * n
    for b in adj:
        for f in adj[b]:
            indeg[f] += 1
    ready = sorted(i for i in range(n) if indeg[i] == 0)
    order = []
    while ready:
        x = ready.pop(0)
        order.append(x)
        for f in adj[x]:
            indeg[f] -= 1
            if indeg[f] == 0:
                ready.append(f)
        ready.sort()
    return least_change(order, adj), used, dropped


def least_change(order, adj):
    """위상 정렬 결과를 지키면서 원래 순서(0..n-1)에서 덜 움직이게: 파츠 하나를 다른 자리로 옮겨 보고,
    정한 앞뒤를 안 깨면서 원래 순서와 어긋난 쌍 수가 줄면 받아들임."""
    n = len(order)

    def ok(o):
        pos = {k: r for r, k in enumerate(o)}
        return all(pos[b] < pos[f] for b in adj for f in adj[b])

    def dist(o):
        return sum(1 for x in range(n) for y in range(x + 1, n) if o[x] > o[y])

    cur, best = list(order), dist(order)
    better = True
    while better:
        better = False
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                o = cur[:i] + cur[i + 1:]
                o.insert(j, cur[i])
                d = dist(o)
                if d < best and ok(o):
                    cur, best, better = o, d, True
    return cur


def solve(src, imgs, names):
    """imgs 는 지금 순서(뒤→앞). 돌려줌: (새 순서 인덱스 목록, 보고 dict)."""
    shape = src.shape[:2]
    imgs = [_rgba(im, shape) for im in imgs]
    area = max(1, int((src[..., 3] > 128).sum()))
    votes = pair_votes(src, imgs)
    edges = decide(votes, area)
    # 밀려 그린 파츠를 원화 자리에 맞춰 놓고 다시 센 표도 같은 앞뒤일 때만 씀(밀린 그림 때문에 생긴 표는 버림, 새 판정은 안 만듦)
    offs = [register(src, im) if os.environ.get("QWEN_ZORDER_REG", "1") != "0" else (0, 0) for im in imgs]
    veto = []
    if any(o != (0, 0) for o in offs):
        keep = {(b, f) for b, f, *_ in decide(pair_votes(src, [shift(im, *o) for im, o in zip(imgs, offs)]), area)}
        veto = [e for e in edges if (e[0], e[1]) not in keep]
        edges = [e for e in edges if (e[0], e[1]) in keep]
    order, used, dropped = topo(len(imgs), edges)
    wrong = [(names[b], names[f], s) for b, f, w, s in edges if b > f]           # 원래 순서에선 f 가 b 뒤(=틀림)
    pos = {k: r for r, k in enumerate(order)}
    fixed = [(names[b], names[f], s) for b, f, w, s in edges if b > f and pos[b] < pos[f]]
    left = [(names[b], names[f], s) for b, f, w, s in edges if pos[b] > pos[f]]
    before = mae(src, composite(imgs, list(range(len(imgs)))))
    after = mae(src, composite(imgs, order))
    loose = decide([dict(v, ci=0, cj=0) for v in votes], area, min_share=0.25)
    done = {(b, f) for b, f, *_ in edges}
    weak = [e for e in loose if (e[0], e[1]) not in done and e[0] > e[1]]   # 얽혀서·약해서 안 바꾼 쌍(기록만)
    rep = {"pairs_overlap": len(votes), "pairs_decided": len(edges),
           "shifted_parts": {names[k]: list(o) for k, o in enumerate(offs) if o != (0, 0)},
           "shift_vetoed": [{"back": names[b], "front": names[f], "share": s} for b, f, w, s in veto],
           "tangled_kept": [{"back_hint": names[b], "front_hint": names[f], "share": s} for b, f, w, s in weak],
           "wrong_before": [{"back_should": a, "front_should": b, "share": s} for a, b, s in wrong],
           "fixed": [{"back": a, "front": b, "share": s} for a, b, s in fixed],
           "still_wrong": [{"back_should": a, "front_should": b, "share": s} for a, b, s in left],
           "cycle_dropped": [{"back": names[b], "front": names[f], "share": s} for b, f, w, s in dropped],
           "order_before": list(names), "order_after": [names[k] for k in order],
           "mae_before": round(before, 3) if before is not None else None,
           "mae_after": round(after, 3) if after is not None else None}
    if after is not None and before is not None and after > before + 0.05:   # 안전장치: 조립이 원화에서 멀어지면 안 바꿈
        rep["reverted"] = True
        return list(range(len(imgs))), rep
    return order, rep


# ───────── 큐웬 파이프라인 pick.json 에 반영 ─────────
def apply_pick(R, log=print):
    """R/pick.json 파츠 순서·z 를 원화 앞뒤에 맞게 다시 매김. 기록 R/zorder.json. 바뀐 게 있으면 True."""
    R = Path(R)
    if not enabled():
        return False
    pick = json.loads((R / "pick.json").read_text(encoding="utf-8"))
    if pick.get("zorder_done"):
        return False
    plan = json.loads((R / "plan.json").read_text(encoding="utf-8")) if (R / "plan.json").exists() else {}
    hidden = {e.get("name") for e in plan.get("extras", []) or []}   # 바꿔 끼울 표정(셋업 투명)은 판정에서 빼고 원래 앞 파츠 뒤에 붙임
    hidden |= {p["name"] for p in pick["parts"] if p.get("extra")}   # 12-03: 새로 그린 추가 파츠도 (원화에 없어 표가 늘 '뒤'로 나옴)
    allp = list(pick["parts"])
    parts = [p for p in allp if (R / "parts" / f"{p['name']}.png").exists() and p["name"] not in hidden]
    rest = [p for p in allp if p not in parts and p["name"] not in hidden]
    tail = {}
    prev = None
    for p in allp:
        if p["name"] in hidden:
            tail.setdefault(prev, []).append(p)
        elif p in parts:
            prev = p["name"]
    if len(parts) < 2:
        return False
    src = np.array(Image.open(R / "source.png").convert("RGBA"))
    imgs = [np.array(Image.open(R / "parts" / f"{p['name']}.png").convert("RGBA")) for p in parts]
    order, rep = solve(src, imgs, [p["name"] for p in parts])
    (R / "zorder.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    changed = order != list(range(len(parts)))
    if changed:
        newp = list(tail.get(None, []))
        for k in order:
            newp.append(dict(parts[k]))
            newp += tail.get(parts[k]["name"], [])
        for r, p in enumerate(newp):
            p.setdefault("z_pick", p.get("z"))
            p["z"] = r
        pick["parts"] = newp + rest
    pick["zorder_done"] = True
    (R / "pick.json").write_text(json.dumps(pick, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"앞뒤 순서: 틀린 쌍 {len(rep['wrong_before'])} → 남음 {len(rep['still_wrong'])}, 조립 MAE {rep['mae_before']} → {rep['mae_after']}"
        + ("" if changed else " (바꿈 없음)"))
    return changed


def analyze(R):
    R = Path(R)
    pick = json.loads((R / "pick.json").read_text(encoding="utf-8"))
    parts = [p for p in pick["parts"] if (R / "parts" / f"{p['name']}.png").exists()]
    src = np.array(Image.open(R / "source.png").convert("RGBA"))
    imgs = [np.array(Image.open(R / "parts" / f"{p['name']}.png").convert("RGBA")) for p in parts]
    return solve(src, imgs, [p["name"] for p in parts])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for a in sys.argv[1:]:
        o, rep = analyze(a)
        print("==", Path(a).name)
        print(json.dumps(rep, ensure_ascii=False, indent=1))
