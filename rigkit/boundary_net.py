"""파츠 경계 모델 + 경계 확률 → 조각 나무 (ucm.py 복사). SPINE_BOUNDARY_PLAN 에서 씀."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def cbr(i, o, k=3):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Up(nn.Module):
    def __init__(self, i, skip, o):
        super().__init__()
        self.c = nn.Sequential(cbr(i + skip, o), cbr(o, o))

    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.c(torch.cat([x, s], 1))


class BoundaryNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None)
        f = m.features
        self.s4 = nn.Sequential(f[0], f[1])      # 96, 1/4
        self.s8 = nn.Sequential(f[2], f[3])      # 192, 1/8
        self.s16 = nn.Sequential(f[4], f[5])     # 384, 1/16
        self.s32 = nn.Sequential(f[6], f[7])     # 768, 1/32
        self.full = nn.Sequential(cbr(4, 24), cbr(24, 24))                       # 1/1 (RGB+알파)
        self.halfres = nn.Sequential(nn.Conv2d(24, 48, 3, 2, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True), cbr(48, 48))  # 1/2
        self.u16 = Up(768, 384, 256)
        self.u8 = Up(256, 192, 128)
        self.u4 = Up(128, 96, 64)
        self.u2 = Up(64, 48, 48)
        self.u1 = Up(48, 24, 32)
        self.head = nn.Conv2d(32, 2, 1)
        self.side = nn.Conv2d(64, 2, 1)          # 1/4 보조 출력(깊은 감독)

    def forward(self, x):
        """x: (B,4,H,W) float 0..1 (RGB 흰 배경 합성 + 알파). H,W 는 32 의 배수."""
        rgb = (x[:, :3] - MEAN.to(x)) / STD.to(x)
        h1 = self.full(x * 2 - 1)
        h2 = self.halfres(h1)
        a4 = self.s4(rgb); a8 = self.s8(a4); a16 = self.s16(a8); a32 = self.s32(a16)
        d = self.u16(a32, a16); d = self.u8(d, a8); d4 = self.u4(d, a4)
        d = self.u2(d4, h2); d = self.u1(d, h1)
        out = self.head(d)
        if self.training:
            return out, F.interpolate(self.side(d4), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return out


def edge_loss(logit, tg, va, lam=1.1):
    """클래스 불균형 가중 BCE(RCF 식) + Dice. tg/va (B,2,H,W). 채널 0 을 주로, 1 은 0.3."""
    tot = 0
    for c, wc in ((0, 1.0), (1, 0.3)):
        l, t, v = logit[:, c], tg[:, c], va[:, c]
        pos = (t * v).sum((1, 2)); neg = ((1 - t) * v).sum((1, 2))
        wp = (neg / (pos + neg).clamp(min=1)).view(-1, 1, 1)
        wn = (lam * pos / (pos + neg).clamp(min=1)).view(-1, 1, 1)
        w = (t * wp + (1 - t) * wn) * v
        bce = F.binary_cross_entropy_with_logits(l, t, weight=w, reduction="sum") / v.sum().clamp(min=1) * 10
        p = torch.sigmoid(l) * v
        dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / ((p * p).sum((1, 2)) + (t * v).sum((1, 2)) + 1)
        tot = tot + wc * (bce + dice.mean())
    return tot


@torch.no_grad()
def predict(model, rgba, dev="cuda", flip=True):
    """rgba (H,W,4) uint8 → 경계 확률 (2,H,W) float32. 흰 배경 합성, 32 배수로 채워서."""
    import numpy as np
    H, W = rgba.shape[:2]
    a = rgba[..., 3:4].astype(np.float32) / 255
    rgb = rgba[..., :3].astype(np.float32) / 255 * a + (1 - a)
    x = np.concatenate([rgb, a], -1).transpose(2, 0, 1)[None]
    Hp, Wp = (H + 31) // 32 * 32, (W + 31) // 32 * 32
    xt = torch.zeros(1, 4, Hp, Wp)
    xt[:, :3] = 1.0
    xt[:, :, :H, :W] = torch.from_numpy(x)
    xt = xt.to(dev)
    model.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        p = torch.sigmoid(model(xt).float())
        if flip:
            p2 = torch.sigmoid(model(torch.flip(xt, [3])).float())
            p = (p + torch.flip(p2, [3])) / 2
    return p[0, :, :H, :W].cpu().numpy()


# ───────── 조각 나무 (UCM 식 병합) ─────────
import heapq
import numpy as np
import cv2


class PieceTree:
    def __init__(self, E, alpha, sigma=1.0, small_px=None, small_w=0.0):
        """E: (H,W) 0..1 파츠 경계 확률, alpha: bool 그림 영역.
        small_w>0 이면 small_px 보다 작은 조각이 낀 쌍을 먼저 합침(선 비용 × (1 - small_w·(1 - 크기비)))."""
        from skimage.segmentation import watershed
        self.alpha = alpha
        Es = cv2.GaussianBlur(E.astype(np.float32), (0, 0), sigma) if sigma > 0 else E.astype(np.float32)
        q = np.round(Es * 255).astype(np.uint8)
        # 극소점: 양자화한 지도에서 3x3 최솟값과 같은 곳의 이어진 덩어리
        mn = cv2.erode(q, np.ones((3, 3), np.uint8))
        seeds = (q == mn) & alpha
        n, mk = cv2.connectedComponents(seeds.astype(np.uint8), connectivity=8)
        ws = watershed(q, markers=mk, mask=alpha)          # 0 = 바깥
        # 알파 안인데 씨앗 없는 섬(드묾)은 따로 번호
        lab = ws.astype(np.int64) - 1
        miss = alpha & (lab < 0)
        if miss.any():
            k, cc = cv2.connectedComponents(miss.astype(np.uint8))
            lab[miss] = cc[miss] - 1 + lab.max() + 1
        ids = np.unique(lab[lab >= 0])
        lut = np.full(lab.max() + 2, -1, np.int64); lut[ids] = np.arange(len(ids))
        self.P0 = np.where(lab >= 0, lut[np.maximum(lab, 0)], -1).astype(np.int32)
        self.n0 = len(ids)
        self._build(E.astype(np.float32), small_px, small_w)

    def _build(self, E, small_px, small_w):
        P = self.P0
        n = self.n0
        flat = P.ravel(); ok = flat >= 0
        area = np.bincount(flat[ok], minlength=n).astype(np.float64)
        nb = [dict() for _ in range(n)]
        for (A, B, G) in ((P[:, :-1], P[:, 1:], np.maximum(E[:, :-1], E[:, 1:])),
                          (P[:-1, :], P[1:, :], np.maximum(E[:-1, :], E[1:, :]))):
            m = (A != B) & (A >= 0) & (B >= 0)
            x, y, g = A[m], B[m], G[m]
            lo, hi = np.minimum(x, y), np.maximum(x, y)
            kk = lo.astype(np.int64) * 10000019 + hi
            u, inv = np.unique(kk, return_inverse=True)
            L = np.bincount(inv); S = np.bincount(inv, weights=g)
            for k, l_, s_ in zip(u, L, S):
                p, q = int(k // 10000019), int(k % 10000019)
                o = nb[p].get(q, (0, 0.0)); v = (o[0] + int(l_), o[1] + float(s_))
                nb[p][q] = v; nb[q][p] = v
        sp = small_px or 1

        def cost(p, q):
            l_, s_ = nb[p][q]
            c = s_ / max(l_, 1)
            if small_w > 0:
                r = min(1.0, min(area[p], area[q]) / sp)
                c *= 1 - small_w * (1 - r)
            return c
        parent = list(range(n)); ver = [0] * n
        h = [(cost(p, q), p, q, 0, 0) for p in range(n) for q in nb[p] if p < q]
        heapq.heapify(h)
        merges = []        # (합친 쪽 p, 사라진 쪽 q, 높이)
        while h:
            c_, p, q, vp, vq = heapq.heappop(h)
            if parent[p] != p or parent[q] != q or vp != ver[p] or vq != ver[q] or q not in nb[p]:
                continue
            area[p] += area[q]; parent[q] = p
            merges.append((p, q, c_))
            for r, (l_, s_) in nb[q].items():
                if r == p:
                    continue
                o = nb[p].get(r, (0, 0.0)); v = (o[0] + l_, o[1] + s_)
                nb[p][r] = v; nb[r][p] = v; nb[r].pop(q, None)
            nb[p].pop(q, None); nb[q] = {}
            ver[p] += 1
            for r in nb[p]:
                a_, b_ = min(p, r), max(p, r)
                heapq.heappush(h, (cost(p, r), a_, b_, ver[a_], ver[b_]))
        self.merges = merges
        self.n_min = n - len(merges)   # 다 합쳐도 남는 수(떨어진 섬)

    def cut(self, k):
        """조각 k 개(섬이 더 많으면 그 수)로 자른 라벨 (H,W), -1 = 바깥."""
        n = self.n0
        parent = list(range(n))
        todo = max(0, n - max(k, self.n_min))
        for p, q, _ in self.merges[:todo]:
            parent[q] = p

        def root(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        lut = np.array([root(i) for i in range(n)])
        Q = np.where(self.P0 >= 0, lut[np.maximum(self.P0, 0)], -1)
        ids = np.unique(Q[Q >= 0]); l2 = np.full(n, -1); l2[ids] = np.arange(len(ids))
        return np.where(Q >= 0, l2[np.maximum(Q, 0)], -1).astype(np.int32)

    def height_at(self, k):
        todo = max(0, self.n0 - max(k, self.n_min))
        return self.merges[todo - 1][2] if todo > 0 else 0.0


def oracle(P, gt):
    """조각마다 가장 많이 겹치는 정답 파츠(1..254)를 붙인 라벨 (묶기가 완벽할 때의 상한). -1 = 바깥/정답 없음."""
    dom = (gt > 0) & (gt < 255)
    n = int(P.max() + 1)
    out = np.full(n, -1, np.int64)
    m = dom & (P >= 0)
    key = P[m].astype(np.int64) * 256 + gt[m]
    u, c = np.unique(key, return_counts=True)
    best = {}
    for k, cnt in zip(u, c):
        p, g = int(k // 256), int(k % 256)
        if cnt > best.get(p, (0, 0))[0]:
            best[p] = (cnt, g)
    for p, (_, g) in best.items():
        out[p] = g
    return np.where(P >= 0, out[np.maximum(P, 0)], -1).astype(np.int32)
