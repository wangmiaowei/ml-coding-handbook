from build import md, code, ex

CELLS = [
    md(r'''
# 06 · ML-Flavored Algorithms (algorithm problems with an ML flavor)

**Learning goals**
- A "practical algorithmic problem solving" interview round is very likely to feature this kind of problem: **IoU / NMS, k-means, kNN, AUC, beam search, connected components, integral image** — not verbatim LeetCode problems, but they require algorithms + vectorization + edge cases
- Practice every problem the same way: first write a **loop reference** (the correctness baseline), then a **vectorized** version, and finally cross-check the two
- For every problem, be able to state its **time / space complexity** and **edge cases**

**Estimated time**: 3 hours (many problems, so you can split it into two sessions; priority: IoU/NMS → k-means → AUC → beam search → CC labeling → integral image → the rest)

> Suggested interview rhythm: (1) restate the input/output shapes and semantics (2) state the edge cases (3) write the simplest correct version first (4) verify with a small example (5) then vectorize / optimize and analyze the complexity.
'''),
    code(r'''
import math
import random
import itertools
from collections import OrderedDict, Counter, deque
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),

    # ------------------------------------------------------------------ IoU / NMS
    md(r'''
## 1. IoU (pairwise, vectorized)

Boxes format `xyxy`: `(x1, y1, x2, y2)` with $x_2 \ge x_1$, $y_2\ge y_1$, continuous coordinates (area $=(x_2-x_1)(y_2-y_1)$, no "+1" pixel convention). A box is the product of two intervals, $A = [x_1^A,x_2^A]\times[y_1^A,y_2^A]$.
$$\text{IoU}(A,B) = \frac{|A\cap B|}{|A\cup B|} = \frac{|A\cap B|}{|A| + |B| - |A\cap B|}\in[0,1]$$
(the second form is inclusion–exclusion: $|A\cup B| = |A|+|B|-|A\cap B|$).

**Why the intersection formula is right.** The intersection of two axis-aligned boxes is again an axis-aligned box (product of the interval intersections). Two intervals $[a_1,a_2]$, $[b_1,b_2]$ intersect in $[\max(a_1,b_1), \min(a_2,b_2)]$, which is empty exactly when $\max(a_1,b_1) > \min(a_2,b_2)$; its length is therefore $\max\big(0, \min(a_2,b_2)-\max(a_1,b_1)\big)$. Hence: `lt = max(a[:, None, :2], b[None, :, :2])`, `rb = min(a[:, None, 2:], b[None, :, 2:])`, `wh = (rb - lt).clamp(min=0)`, intersection = `wh[..., 0] * wh[..., 1]`.

Worked example: $A=(0,0,2,2)$, $B=(1,1,3,3)$: lt $=(1,1)$, rb $=(2,2)$, intersection $=1$, union $=4+4-1=7$, IoU $=1/7$. With $B=(3,3,4,4)$ (disjoint), rb $-$ lt $=(2,2)-(3,3) = (-1,-1)$: without the clamp the "intersection" would be $(-1)(-1)=+1$.

- Input `(N, 4)`, `(M, 4)` → output `(N, M)`, **broadcasting** `(N,1,2)` vs `(1,M,2)`
- **Complexity**: time $O(NM)$, space $O(NM)$ (for large N, process in chunks)
- **Edge cases**: degenerate boxes (area 0) → the union can be 0, so use `clamp(min=eps)`; disjoint boxes → `clamp(min=0)` is crucial (otherwise the product of two negatives becomes positive!)

> 🗣️ **How to say it in the interview**: "I'll broadcast boxes A as N by 1 and boxes B as 1 by M, take the elementwise max of the top-left corners and min of the bottom-right corners, and clamp the width and height at zero so disjoint boxes give zero intersection rather than a positive product of two negatives."
'''),
    ex(r'''
def box_iou(a, b, eps=1e-9):
    """Pairwise IoU. a: (N, 4), b: (M, 4) in xyxy format -> (N, M). Fully vectorized."""
    # TODO
    raise NotImplementedError
''', r'''
def box_iou(a, b, eps=1e-9):
    """Pairwise IoU. a: (N, 4), b: (M, 4) in xyxy format -> (N, M). Fully vectorized."""
    area_a = (a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0)
    area_b = (b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)
    lt = torch.max(a[:, None, :2], b[None, :, :2])      # (N, M, 2)
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])      # (N, M, 2)
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp(min=eps)
'''),
    code(r'''
# loop reference + tests
def iou_single(p, q):
    ix = max(0.0, min(p[2], q[2]) - max(p[0], q[0])); iy = max(0.0, min(p[3], q[3]) - max(p[1], q[1]))
    inter = ix * iy
    union = (p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - inter
    return inter / union if union > 0 else 0.0

def random_boxes(n, g, scale=10.0):
    xy = torch.rand(n, 2, generator=g, dtype=torch.float64) * scale
    wh = torch.rand(n, 2, generator=g, dtype=torch.float64) * scale / 2 + 0.1
    return torch.cat([xy, xy + wh], dim=1)

g = torch.Generator().manual_seed(0)
A, B = random_boxes(7, g), random_boxes(5, g)
ref = torch.tensor([[iou_single(p.tolist(), q.tolist()) for q in B] for p in A], dtype=torch.float64)
assert_shape(box_iou(A, B), (7, 5)); assert_close(box_iou(A, B), ref)
u = torch.tensor([[0., 0., 2., 2.]]); assert_close(box_iou(u, u), torch.ones(1, 1))
assert float(box_iou(u, torch.tensor([[3., 3., 4., 4.]]))[0, 0]) == 0.0           # disjoint (diagonal!)
assert abs(float(box_iou(u, torch.tensor([[1., 0., 3., 2.]]))[0, 0]) - 1 / 3) < 1e-6
assert float(box_iou(torch.tensor([[1., 1., 1., 1.]]), torch.tensor([[1., 1., 1., 1.]]))[0, 0]) == 0.0  # degenerate -> 0, no NaN
print("✅ box_iou")
'''),
    md(r'''
## 2. Non-Maximum Suppression (NMS)

**Definition (greedy NMS).** Input: boxes $b_1,\dots,b_N$ with scores $s_i$ and a threshold $\tau\in[0,1]$. Sort by score in descending order; keep the highest-scoring remaining box and delete all remaining boxes whose IoU with it is **>** $\tau$; repeat until no box remains. Output: indices of the kept boxes, in descending score order.

Equivalent characterisation (useful for tests): in score order, box $i$ is kept **iff** its IoU with every *previously kept* box is $\le\tau$. Suppressed boxes never suppress anything, which is why the loop only needs to run over kept boxes. Consequences: the kept boxes pairwise have IoU $\le\tau$, and every deleted box overlaps (IoU $>\tau$) some kept box with a higher (or equal, earlier-sorted) score.

- **Vectorization trick**: compute `iou = box_iou(boxes, boxes)` once ($O(N^2)$), then loop only over the "kept boxes", using a boolean mask `suppressed |= iou[i] > thr`
- **Complexity**: time $O(N\log N + N^2)$, space $O(N^2)$; number of loop iterations = number of kept boxes
- **Batched / per-class NMS trick**: add a large offset to the boxes of each class, `boxes + cls[:, None] * (max_coord + 1)`, so boxes of different classes never overlap and a single NMS call handles everything
- The offset trick works because shifting class $c$ by $c\cdot(\text{max\_coord}+1)$ along both axes puts boxes of different classes in disjoint regions (IoU $=0\le\tau$), while IoU within a class is translation-invariant; it assumes coordinates lie in $[0,\text{max\_coord}]$ (otherwise use the coordinate range)
- **Edge cases**: empty input returns an empty LongTensor; thr=1 removes nothing, not even exact duplicates (IoU $\le1$ always, and suppression requires IoU $>$ thr); thr=0 keeps only boxes that do not overlap any kept box at all; order when scores are equal (use a stable sort so the result is deterministic)
'''),
    ex(r'''
def nms(boxes, scores, iou_thr):
    """Greedy NMS. boxes: (N, 4) xyxy, scores: (N,). Suppress boxes with IoU > iou_thr
    w.r.t. an already-kept higher-scoring box. Returns LongTensor of kept indices, sorted by score desc.
    """
    # TODO
    raise NotImplementedError
''', r'''
def nms(boxes, scores, iou_thr):
    """Greedy NMS. boxes: (N, 4) xyxy, scores: (N,). Suppress boxes with IoU > iou_thr
    w.r.t. an already-kept higher-scoring box. Returns LongTensor of kept indices, sorted by score desc.
    """
    if boxes.numel() == 0:
        return torch.empty(0, dtype=torch.long)
    order = scores.argsort(descending=True, stable=True)
    iou = box_iou(boxes, boxes)
    suppressed = torch.zeros(len(scores), dtype=torch.bool)
    keep = []
    for i in order.tolist():
        if suppressed[i]:
            continue
        keep.append(i)
        suppressed |= iou[i] > iou_thr
    return torch.tensor(keep, dtype=torch.long)
'''),
    code(r'''
# pure-python loop reference + tests
def nms_reference(boxes, scores, thr):
    b, s = boxes.tolist(), scores.tolist()
    idx = sorted(range(len(s)), key=lambda i: -s[i])
    keep = []
    while idx:
        i = idx.pop(0); keep.append(i)
        idx = [j for j in idx if iou_single(b[i], b[j]) <= thr]
    return keep

g = torch.Generator().manual_seed(1)
for trial in range(20):
    n = int(torch.randint(1, 60, (1,), generator=g))
    boxes = random_boxes(n, g, scale=20.0); scores = torch.rand(n, generator=g, dtype=torch.float64)
    for thr in (0.3, 0.5, 0.7):
        assert [int(i) for i in nms(boxes, scores, thr)] == nms_reference(boxes, scores, thr), (trial, thr)
assert len(nms(torch.zeros(0, 4), torch.zeros(0), 0.5)) == 0
dup = torch.tensor([[0., 0., 1., 1.]] * 3); assert [int(i) for i in nms(dup, torch.tensor([.1, .9, .5]), 0.5)] == [1]
print("✅ nms")
'''),

    # ------------------------------------------------------------------ k-means
    md(r'''
## 3. k-means (k-means++ init, vectorized assignment, empty-cluster handling, convergence)

**Notation.** Data $x_1,\dots,x_N\in\mathbb R^D$ (rows of $X$), centers $c_1,\dots,c_K\in\mathbb R^D$, labels $\ell_i\in\{1,\dots,K\}$. The objective (inertia, within-cluster sum of squares) is a function of **both** the centers and the labels:
$$J(c,\ell) = \sum_{i=1}^N\|x_i - c_{\ell_i}\|^2 .$$

**Lloyd iteration**:
1. Assignment: $\ell_i = \arg\min_j \|x_i - c_j\|^2$. Vectorized: $\|x\|^2 - 2xc^\top + \|c\|^2$ (a single matmul, $O(NKD)$), with `clamp(min=0)` to guard against numerically negative values (the expansion cancels catastrophically when $x_i\approx c_j$)
2. Update: $c_j = \text{mean}\{x_i: \ell_i = j\}$. Vectorized: `sums = zeros(K, D).index_add_(0, labels, X)`, `counts = bincount(labels, minlength=K)`
3. **Empty clusters**: when count=0, dividing by 0 → NaN. Fix: re-place the empty cluster at "the point farthest from its own center": that point's cost drops from $\max_i\|x_i-c_{\ell_i}\|^2$ (the largest single term of $J$) to 0, the largest guaranteed decrease available from moving one center onto one data point
4. **Convergence**: center shift < tol or labels no longer change

**Lloyd = coordinate descent on $J$; proof that inertia never increases.**
- *Assignment step* (centers fixed): $J$ is a sum of independent terms, one per point, and $\ell_i = \arg\min_j\|x_i-c_j\|^2$ minimises each term. So $J(c,\ell^{new})\le J(c,\ell)$.
- *Update step* (labels fixed): $J$ separates over clusters, $J = \sum_j\sum_{i:\ell_i=j}\|x_i-c_j\|^2$. For a nonempty cluster $S_j$, the gradient $-2\sum_{i\in S_j}(x_i - c_j)$ vanishes at $c_j = \frac{1}{|S_j|}\sum_{i\in S_j}x_i$, and the function is strictly convex, so the mean is the unique minimiser. Equivalently, $\sum_{i\in S}\|x_i-c\|^2 = \sum_{i\in S}\|x_i-\bar x_S\|^2 + |S|\,\|\bar x_S - c\|^2$ (the cross term sums to 0), which is minimised at $c=\bar x_S$. So $J(c^{new},\ell)\le J(c,\ell)$.
- *Empty-cluster reseeding* keeps the guarantee: assigning the reseeded point to its new center makes its term 0, which is no larger than before, and the next assignment step can only decrease $J$ further.
- *Termination*: $J\ge0$ is non-increasing, and the iteration is determined by the partition, of which there are finitely many ($\le K^N$); with consistent tie-breaking, no partition can repeat once $J$ strictly decreases, so Lloyd stops after finitely many steps — at a **local** optimum (a fixed point), not necessarily the global one (finding the global optimum is NP-hard).

**k-means++ init ($D^2$ sampling).** Let $D(x)$ be the distance from $x$ to the nearest already-chosen center. The first center is uniformly random among the data points; each subsequent one is data point $x_i$ with probability
$$P(\text{pick } x_i) = \frac{D(x_i)^2}{\sum_{i'}D(x_{i'})^2}.$$
- **Why squared distances**: points that are poorly served by the current centers are exactly the ones contributing most to $J$, and $D(x)^2$ is each point's current contribution, so the sampling probability equals the point's share of the current cost. Points already chosen have $D=0$ and cannot be picked twice.
- **Guarantee** (Arthur & Vassilvitskii 2007): the expected inertia of the seeding alone is at most $8(\ln K + 2)\cdot\text{OPT}$, i.e. $O(\log K)$-competitive; Lloyd iterations then only decrease it.
- **Example**: two tight blobs 1000 apart, $K=2$: after the first center lands in one blob, every point of the other blob has $D^2\approx10^6$ while its own blob has $D^2\approx10^{-4}$, so the second center lands in the other blob with probability $\approx1$; uniform sampling would fail half of the time (the test checks this).
- **Cost**: $K$ rounds, each updating $D(x)^2$ against the newest center: $O(NKD)$ total.

**Complexity**: each iteration takes $O(NKD)$ time and $O(NK)$ space (the distance matrix).

> 🗣️ **How to say it in the interview**: "Each Lloyd iteration is coordinate descent on the inertia: assignment is optimal given centers and the mean is optimal given assignments, so inertia never increases, which I'll assert in the test. For empty clusters I re-seed the center at the point that's currently worst served, which can only decrease the objective."
'''),
    ex(r'''
def pairwise_sqdist(X, C):
    """X: (N, D), C: (K, D) -> (N, K) squared Euclidean distances via the matmul expansion (clamped >= 0)."""
    # TODO
    raise NotImplementedError


def kmeans_pp_init(X, k, gen):
    """k-means++ seeding. X: (N, D); gen: torch.Generator, the source of all random draws.
    Returns (k, D) centers (rows of X). First center uniform; each next center sampled with
    probability proportional to D(x)^2 (squared distance to the nearest already-chosen center).
    """
    # TODO
    raise NotImplementedError


def kmeans(X, k, n_iter=100, tol=1e-8, init=None, seed=0):
    """Lloyd's k-means. X: (N, D) float. init: optional (k, D) initial centers (else k-means++ drawn
    from a torch.Generator seeded with `seed`).
    Empty clusters: move that center to the point farthest from its assigned center.
    Returns (centers (k, D), labels (N,) long, inertia_history list[float]) where inertia_history[t]
    is sum of squared distances right after the t-th assignment step.
    """
    # TODO
    raise NotImplementedError
''', r'''
def pairwise_sqdist(X, C):
    """X: (N, D), C: (K, D) -> (N, K) squared Euclidean distances via the matmul expansion (clamped >= 0)."""
    d2 = (X * X).sum(1, keepdim=True) - 2 * X @ C.T + (C * C).sum(1)[None, :]
    return d2.clamp(min=0)


def kmeans_pp_init(X, k, gen):
    """k-means++ seeding. X: (N, D); gen: torch.Generator, the source of all random draws.
    Returns (k, D) centers (rows of X). First center uniform; each next center sampled with
    probability proportional to D(x)^2 (squared distance to the nearest already-chosen center).
    """
    N = X.shape[0]
    first = int(torch.randint(N, (1,), generator=gen))
    centers = [X[first]]
    d2 = pairwise_sqdist(X, X[first:first + 1])[:, 0]
    for _ in range(1, k):
        if d2.sum() <= 0:                       # all points coincide with chosen centers
            idx = int(torch.randint(N, (1,), generator=gen))
        else:
            idx = int(torch.multinomial(d2 / d2.sum(), 1, generator=gen))
        centers.append(X[idx])
        d2 = torch.minimum(d2, pairwise_sqdist(X, X[idx:idx + 1])[:, 0])
    return torch.stack(centers)


def kmeans(X, k, n_iter=100, tol=1e-8, init=None, seed=0):
    """Lloyd's k-means. X: (N, D) float. init: optional (k, D) initial centers (else k-means++ drawn
    from a torch.Generator seeded with `seed`).
    Empty clusters: move that center to the point farthest from its assigned center.
    Returns (centers (k, D), labels (N,) long, inertia_history list[float]) where inertia_history[t]
    is sum of squared distances right after the t-th assignment step.
    """
    gen = torch.Generator().manual_seed(seed)
    C = init.clone().to(X.dtype) if init is not None else kmeans_pp_init(X, k, gen)
    history = []
    labels = None
    for _ in range(n_iter):
        d2 = pairwise_sqdist(X, C)
        min_d2, labels = d2.min(dim=1)
        history.append(min_d2.sum().item())
        counts = torch.bincount(labels, minlength=k)
        sums = torch.zeros_like(C).index_add_(0, labels, X)
        newC = C.clone()
        nonempty = counts > 0
        newC[nonempty] = sums[nonempty] / counts[nonempty, None].to(X.dtype)
        empty = (~nonempty).nonzero().flatten()
        if len(empty) > 0:
            far = min_d2.topk(len(empty)).indices          # worst-served points
            newC[empty] = X[far]
        shift = (newC - C).pow(2).sum().sqrt().item()
        C = newC
        if shift < tol and len(empty) == 0:
            break
    d2 = pairwise_sqdist(X, C)
    min_d2, labels = d2.min(dim=1)
    history.append(min_d2.sum().item())
    return C, labels, history
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
true_c = torch.tensor([[0., 0.], [6., 0.], [0., 6.], [6., 6.]], dtype=torch.float64)
X = torch.cat([c + 0.5 * torch.randn(100, 2, generator=g, dtype=torch.float64) for c in true_c])

assert_close(pairwise_sqdist(X[:5], true_c), torch.cdist(X[:5], true_c) ** 2, atol=1e-9)

init = kmeans_pp_init(X, 4, torch.Generator().manual_seed(3))
assert init.shape == (4, 2) and all((X == c).all(1).any() for c in init)   # centers are data points

# D^2 sampling: two far-apart tight blobs -> with k=2 the second center is (almost surely) in the other blob,
# whatever the generator state. Plain uniform sampling would fail this about half of the time.
two = torch.cat([0.01 * torch.randn(50, 2, generator=g, dtype=torch.float64),
                 1000.0 + 0.01 * torch.randn(50, 2, generator=g, dtype=torch.float64)])
for sd in range(30):
    c2 = kmeans_pp_init(two, 2, torch.Generator().manual_seed(sd))
    assert (c2[:, 0] > 500).sum() == 1, sd

runs = [kmeans(X, 4, seed=s) for s in range(5)]          # n_init restarts: Lloyd only finds local optima
for _, _, hist in runs:
    assert all(b <= a + 1e-9 * max(1.0, a) for a, b in zip(hist, hist[1:])), "inertia must be non-increasing"
print("final inertia per restart:", [round(r[2][-1], 1) for r in runs])
C, labels, hist = min(runs, key=lambda r: r[2][-1])
match = torch.cdist(true_c, C).min(dim=1).values
assert (match < 0.3).all(), match                     # every true center recovered
assert torch.bincount(labels, minlength=4).min() > 50

# from a fixed init the result is deterministic: compare with a plain-loop Lloyd reference
init_fixed = true_c + torch.tensor([1.0, -1.0], dtype=torch.float64)
Cref = init_fixed.clone()
for _ in range(100):
    lab_ref = torch.stack([((X - c) ** 2).sum(1) for c in Cref], 1).argmin(1)
    Cref = torch.stack([X[lab_ref == j].mean(0) for j in range(4)])
C_fix, lab_fix, _ = kmeans(X, 4, init=init_fixed)
assert_close(C_fix, Cref, atol=1e-6)
assert same_values(lab_fix, lab_ref)

# empty-cluster handling: one center far away gets no points at the first assignment
bad_init = torch.tensor([[0., 0.], [6., 0.], [3., 3.], [1000., 1000.]], dtype=torch.float64)
C2, labels2, hist2 = kmeans(X, 4, init=bad_init)
assert not torch.isnan(C2).any()
assert torch.bincount(labels2, minlength=4).min() > 0, "no cluster may stay empty"
assert hist2[-1] < hist2[0]
print("✅ kmeans (k-means++, monotone inertia, empty cluster)")
'''),

    # ------------------------------------------------------------------ kNN
    md(r'''
## 4. kNN classifier

- Distance: `torch.cdist` or the `pairwise_sqdist` above ($O(MND)$)
- `topk(k, largest=False)` takes the nearest k ($O(MN)$ on average)
- Voting: `votes = zeros(M, C).scatter_add_(1, nn_labels, ones)` → `argmax` (`argmax` returns the first maximum → **ties go to the smallest label**, which should be stated clearly in the docstring)
- **Complexity**: prediction takes $O(MND)$ time and $O(MN)$ space; at large scale use a KD-tree / FAISS (ANN)
- **Edge cases**: k > N_train; ties in distance; features with different scales must be standardized first
'''),
    ex(r'''
def knn_predict(X_train, y_train, X_test, k, num_classes=None):
    """Majority vote among k nearest (Euclidean) training points; vote ties -> smallest label.
    X_train: (N, D), y_train: (N,) long, X_test: (M, D) -> (M,) long.
    """
    # TODO
    raise NotImplementedError
''', r'''
def knn_predict(X_train, y_train, X_test, k, num_classes=None):
    """Majority vote among k nearest (Euclidean) training points; vote ties -> smallest label.
    X_train: (N, D), y_train: (N,) long, X_test: (M, D) -> (M,) long.
    """
    C = num_classes or int(y_train.max()) + 1
    k = min(k, X_train.shape[0])
    d2 = pairwise_sqdist(X_test, X_train)                       # (M, N)
    nn_idx = d2.topk(k, dim=1, largest=False).indices           # (M, k)
    nn_lab = y_train[nn_idx]                                    # (M, k)
    votes = torch.zeros(X_test.shape[0], C, dtype=torch.long).scatter_add_(1, nn_lab, torch.ones_like(nn_lab))
    return votes.argmax(dim=1)
'''),
    code(r'''
# loop reference + tests
def knn_reference(Xtr, ytr, Xte, k):
    out = []
    for x in Xte:
        d = ((Xtr - x) ** 2).sum(1).tolist()
        nn_ = sorted(range(len(d)), key=lambda i: d[i])[:k]
        cnt = Counter(int(ytr[i]) for i in nn_)
        best = max(cnt.values())
        out.append(min(c for c, v in cnt.items() if v == best))
    return torch.tensor(out)

g = torch.Generator().manual_seed(0)
Xtr = torch.randn(80, 3, generator=g, dtype=torch.float64); ytr = torch.randint(0, 4, (80,), generator=g)
Xte = torch.randn(30, 3, generator=g, dtype=torch.float64)
for k in (1, 3, 4, 7):
    assert same_values(knn_predict(Xtr, ytr, Xte, k, 4), knn_reference(Xtr, ytr, Xte, k)), k
assert same_values(knn_predict(Xtr, ytr, Xtr, 1, 4), ytr)          # 1-NN on train = memorization
print("✅ knn_predict")
'''),

    # ------------------------------------------------------------------ logistic regression
    md(r'''
## 5. Logistic regression (vectorized GD)

$z = Xw + b$, $p = \sigma(z)$. **Numerically stable** BCE-with-logits:
$$\ell(z, y) = \text{softplus}(z) - y z = \max(z,0) - yz + \log(1 + e^{-|z|})$$
(Both forms equal $-y\log\sigma(z)-(1-y)\log(1-\sigma(z))$: use $\log\sigma(z) = -\text{softplus}(-z)$, $\log(1-\sigma(z)) = -\text{softplus}(z)$ and $\text{softplus}(z)-\text{softplus}(-z) = z$. The last form never exponentiates a positive number, so it cannot overflow.)

Gradient (be able to explain the derivation): $\frac{d}{dz}\text{softplus}(z) = \frac{e^z}{1+e^z} = \sigma(z)$, hence $\partial \ell/\partial z = \sigma(z) - y$; with $z_i = x_i^\top w + b$ and mean over $N$ samples, the chain rule gives
$$\nabla_w = \tfrac{1}{N} X^\top(\sigma(z) - y) + \lambda w,\qquad \nabla_b = \text{mean}(\sigma(z) - y)$$
(L2 is applied only to $w$: $\frac{\lambda}{2}\|w\|^2$)

**Complexity**: $O(ND)$ per step. **Edge cases**: on linearly separable data without regularization, $\|w\|\to\infty$; writing `log(sigmoid(z))` directly gives `log(0) = -inf` when $z$ is very negative.
'''),
    ex(r'''
def logreg_loss_grad(X, y, w, b, l2=0.0):
    """Mean BCE-with-logits loss + (l2/2)*||w||^2 and its gradients (closed form, no autograd).
    X: (N, D), y: (N,) float in {0,1}, w: (D,), b: scalar tensor. Returns (loss, grad_w, grad_b).
    """
    # TODO
    raise NotImplementedError


def fit_logreg(X, y, lr=0.5, steps=300, l2=0.0):
    """Full-batch gradient descent from zeros. Returns (w, b, losses list)."""
    # TODO
    raise NotImplementedError
''', r'''
def logreg_loss_grad(X, y, w, b, l2=0.0):
    """Mean BCE-with-logits loss + (l2/2)*||w||^2 and its gradients (closed form, no autograd).
    X: (N, D), y: (N,) float in {0,1}, w: (D,), b: scalar tensor. Returns (loss, grad_w, grad_b).
    """
    N = X.shape[0]
    z = X @ w + b
    loss = (F.softplus(z) - y * z).mean() + 0.5 * l2 * (w * w).sum()
    r = torch.sigmoid(z) - y                     # dloss/dz * N
    grad_w = X.T @ r / N + l2 * w
    grad_b = r.mean()
    return loss, grad_w, grad_b


def fit_logreg(X, y, lr=0.5, steps=300, l2=0.0):
    """Full-batch gradient descent from zeros. Returns (w, b, losses list)."""
    w = torch.zeros(X.shape[1], dtype=X.dtype)
    b = torch.zeros((), dtype=X.dtype)
    losses = []
    for _ in range(steps):
        loss, gw, gb = logreg_loss_grad(X, y, w, b, l2)
        losses.append(loss.item())
        w = w - lr * gw
        b = b - lr * gb
    return w, b, losses
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
N, D = 400, 5
w_true = torch.randn(D, generator=g, dtype=torch.float64); b_true = 0.5
X = torch.randn(N, D, generator=g, dtype=torch.float64)
y = (torch.rand(N, generator=g, dtype=torch.float64) < torch.sigmoid(3 * (X @ w_true) + b_true)).double()

# gradient check vs autograd (float64)
w0 = torch.randn(D, dtype=torch.float64, requires_grad=True); b0 = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
loss_ref = F.binary_cross_entropy_with_logits(X @ w0 + b0, y) + 0.5 * 0.1 * (w0 ** 2).sum()
loss_ref.backward()
loss, gw, gb = logreg_loss_grad(X, y, w0.detach(), b0.detach(), l2=0.1)
assert_close(loss, loss_ref.detach()); assert_close(gw, w0.grad); assert_close(gb, b0.grad)
# stability with huge logits
l_big, _, _ = logreg_loss_grad(torch.tensor([[1000.], [-1000.]], dtype=torch.float64), torch.tensor([0., 1.], dtype=torch.float64),
                               torch.ones(1, dtype=torch.float64), torch.zeros((), dtype=torch.float64))
assert abs(float(l_big) - 1000.0) < 1e-6   # finite and correct, no inf/nan

w, b, losses = fit_logreg(X, y, lr=0.5, steps=300)
acc = (((X @ w + b) > 0).double() == y).double().mean().item()
assert all(b_ <= a_ + 1e-12 for a_, b_ in zip(losses, losses[1:])), "GD on convex loss with small lr should decrease"
assert acc > 0.85, acc
cos = F.cosine_similarity(w, w_true, dim=0).item()
print(f"train acc {acc:.3f}, cos(w, w_true) = {cos:.3f}")
assert cos > 0.9
print("✅ logistic regression")
'''),

    # ------------------------------------------------------------------ PCA
    md(r'''
## 6. PCA: SVD vs covariance eigendecomposition

First **center**: $X_c = X - \mathbf 1\bar{x}^\top$ ($X\in\mathbb R^{N\times D}$, rows = samples). The sample covariance is $\Sigma = X_c^\top X_c/(N-1)$ (unbiased). PCA finds orthonormal directions $v$ maximising the projected variance $v^\top\Sigma v$; by the Rayleigh-quotient argument these are the eigenvectors of $\Sigma$, ordered by eigenvalue.
- **SVD**: $X_c = U S V^\top$ ⇒ $X_c^\top X_c = VS U^\top U S V^\top = V S^2 V^\top$, which is an eigendecomposition. So the principal components = the columns of $V$ (the rows of `Vh`), and explained variance $= S^2/(N-1)$; the projected data (scores) are $X_cV = US$
- **Eigen**: $\Sigma = X_c^\top X_c / (N-1)$; `torch.linalg.eigh` returns eigenvalues in **ascending** order → flip to descending
- **Sign ambiguity**: both eigenvectors $v$ and $-v$ are valid → in tests, either compare $|v_1\cdot v_2| \approx 1$ or apply sign normalization (e.g. make the entry with the largest absolute value in each component positive)
- **Complexity**: SVD $O(ND\min(N,D))$; covariance $O(ND^2 + D^3)$. SVD is numerically more stable (the covariance squares the condition number)
'''),
    ex(r'''
def pca_svd(X, k):
    """PCA via SVD of centered X. X: (N, D). Returns (components (k, D) orthonormal rows,
    explained_variance (k,) descending, using N-1 denominator)."""
    # TODO
    raise NotImplementedError


def pca_eig(X, k):
    """Same outputs as pca_svd but via torch.linalg.eigh of the covariance matrix."""
    # TODO
    raise NotImplementedError


def fix_signs(comp):
    """Make the largest-|.| entry of each row positive (removes sign ambiguity). comp: (k, D)."""
    # TODO
    raise NotImplementedError
''', r'''
def pca_svd(X, k):
    """PCA via SVD of centered X. X: (N, D). Returns (components (k, D) orthonormal rows,
    explained_variance (k,) descending, using N-1 denominator)."""
    Xc = X - X.mean(dim=0, keepdim=True)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    return Vh[:k], (S[:k] ** 2) / (X.shape[0] - 1)


def pca_eig(X, k):
    """Same outputs as pca_svd but via torch.linalg.eigh of the covariance matrix."""
    Xc = X - X.mean(dim=0, keepdim=True)
    cov = Xc.T @ Xc / (X.shape[0] - 1)
    evals, evecs = torch.linalg.eigh(cov)            # ascending
    order = evals.argsort(descending=True)[:k]
    return evecs[:, order].T, evals[order]


def fix_signs(comp):
    """Make the largest-|.| entry of each row positive (removes sign ambiguity). comp: (k, D)."""
    idx = comp.abs().argmax(dim=1, keepdim=True)
    sign = torch.sign(comp.gather(1, idx))
    return comp * sign
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
A = torch.randn(6, 6, generator=g, dtype=torch.float64)
X = torch.randn(300, 6, generator=g, dtype=torch.float64) @ A + 3.0       # correlated, non-centered
c1, v1 = pca_svd(X, 3); c2, v2 = pca_eig(X, 3)
assert c1.shape == (3, 6) and v1.shape == (3,)
assert_close(v1, v2); assert (v1[:-1] >= v1[1:]).all()
assert_close(fix_signs(c1), fix_signs(c2), atol=1e-8)
assert_close((c1 * c2).sum(1).abs(), torch.ones(3, dtype=torch.float64), atol=1e-8)   # sign-agnostic check
assert_close(c1 @ c1.T, torch.eye(3, dtype=torch.float64), atol=1e-10)
assert_close(fix_signs(torch.tensor([[-1.0, 2.0], [3.0, -4.0]])), [[-1.0, 2.0], [-3.0, 4.0]])   # largest |entry| made positive
# full PCA reconstructs exactly; total variance preserved
cf, vf = pca_svd(X, 6); Xc = X - X.mean(0)
assert_close((Xc @ cf.T) @ cf, Xc, atol=1e-8)
assert_close(vf.sum(), Xc.var(dim=0, unbiased=True).sum())
print("✅ PCA (svd == eig up to sign)")
'''),

    # ------------------------------------------------------------------ AUC
    md(r'''
## 7. ROC-AUC via rank statistic (Mann–Whitney U)

**Notation.** $n_+$ positives with scores $s^+_1,\dots,s^+_{n_+}$, $n_-$ negatives with scores $s^-_1,\dots,s^-_{n_-}$ (the formula below writes $P=n_+$, $N=n_-$), $n=n_++n_-$.

AUC = the probability that a randomly drawn positive sample has a higher score than a randomly drawn negative sample (ties count 1/2):
$$\text{AUC} = \frac{1}{n_+n_-}\sum_{i=1}^{n_+}\sum_{j=1}^{n_-}\Big(\mathbb 1[s^+_i > s^-_j] + \tfrac12\mathbb 1[s^+_i = s^-_j]\Big)
= \frac{\sum_{i\in P} \text{rank}_i - \frac{P(P+1)}{2}}{P\cdot N}$$
Here rank is the ascending rank among all samples (starting from 1), with **ties using the average rank** (midrank).

**Why the area under the ROC curve is this probability.** The ROC curve plots TPR against FPR as the threshold sweeps from $+\infty$ to $-\infty$. Lowering the threshold past a single negative score moves the curve right by $1/n_-$, at a height equal to the fraction of positives scored above it, i.e. that negative contributes the area $\frac{1}{n_-}\cdot\frac{\#\{i: s^+_i>s^-_j\}}{n_+}$. A group of tied scores containing both classes moves the curve diagonally, and the trapezoid adds exactly half of the tied pairs. Summing over negatives gives the double sum above.

**Proof of the rank formula (without ties first).** Sort all $n$ scores ascending. The positive with rank $r_i$ has $r_i-1$ samples below it; among those, the positives ranked below it are $(\text{its position among positives}) - 1$. So the number of negatives below positive $i$ is $r_i - 1 - (k_i - 1) = r_i - k_i$, where $k_i\in\{1,\dots,n_+\}$ is its rank among positives. Summing over positives, $\sum_i(r_i - k_i) = \sum_i r_i - \frac{n_+(n_++1)}{2}$ = the number of (positive, negative) pairs ordered correctly = the Mann–Whitney $U$ statistic. Divide by the number of pairs $n_+n_-$.
**With ties**: a tie group occupying ranks $a,\dots,b$ gives each member the midrank $(a+b)/2$. For a positive in a group with $t_+$ positives and $t_-$ negatives, the average rank counts, on average, half of the other group members as "below", i.e. $\frac{t_++t_--1}{2}$; after subtracting the within-positive part $\frac{t_+-1}{2}$, what remains is $\frac{t_-}{2}$ = half of the tied negatives. This is exactly the "ties count 1/2" rule.

Worked example: scores $(0.1, 0.4, 0.4, 0.8)$ with labels $(-,+,-,+)$. Ranks: $1, 2.5, 2.5, 4$. Positives' rank sum $=2.5+4=6.5$, minus $P(P+1)/2=3$ gives $U=3.5$, AUC $=3.5/4=0.875$. Pairwise check: $(0.4^+,0.1^-)=1$, $(0.4^+,0.4^-)=\frac12$, $(0.8^+,0.1^-)=1$, $(0.8^+,0.4^-)=1$, total $3.5$.

- Implementation: `argsort` → `unique_consecutive(return_counts=True)` to get the tie groups → average rank of each group $=(\text{start}+\text{end})/2$ → scatter back to the original positions
- **Complexity**: $O(n\log n)$; the pairwise reference is $O(PN)$
- **Edge cases**: AUC is undefined when there is only one class (raise); all scores equal → 0.5; AUC depends only on ranking, so it is invariant to monotonic transformations of the scores
'''),
    ex(r'''
def roc_auc(scores, labels):
    """ROC-AUC via average ranks (ties handled). scores: (n,) float, labels: (n,) in {0,1}.
    Raise ValueError if only one class present. Returns python float.
    """
    # TODO
    raise NotImplementedError
''', r'''
def roc_auc(scores, labels):
    """ROC-AUC via average ranks (ties handled). scores: (n,) float, labels: (n,) in {0,1}.
    Raise ValueError if only one class present. Returns python float.
    """
    labels = labels.bool()
    P = int(labels.sum()); N = labels.numel() - P
    if P == 0 or N == 0:
        raise ValueError("AUC undefined with a single class")
    order = scores.argsort()
    s_sorted = scores[order]
    _, inv, counts = torch.unique_consecutive(s_sorted, return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).double()                  # 1-based rank of last element in each tie group
    starts = ends - counts.double() + 1
    avg = (starts + ends) / 2
    ranks = torch.empty_like(avg[inv])
    ranks[order] = avg[inv]
    return ((ranks[labels].sum() - P * (P + 1) / 2) / (P * N)).item()
'''),
    code(r'''
# pairwise reference + tests
def auc_reference(s, y):
    pos = [a for a, l in zip(s.tolist(), y.tolist()) if l == 1]; neg = [a for a, l in zip(s.tolist(), y.tolist()) if l == 0]
    tot = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return tot / (len(pos) * len(neg))

g = torch.Generator().manual_seed(0)
for trial in range(30):
    n = int(torch.randint(2, 80, (1,), generator=g))
    y = torch.randint(0, 2, (n,), generator=g); y[0], y[1] = 0, 1
    s = torch.randint(0, 5, (n,), generator=g).double() if trial % 2 else torch.randn(n, generator=g, dtype=torch.float64)
    assert abs(roc_auc(s, y) - auc_reference(s, y)) < 1e-12, trial
y = torch.tensor([0, 0, 1, 1])
assert roc_auc(torch.tensor([.1, .2, .8, .9]), y) == 1.0 and roc_auc(torch.tensor([.9, .8, .2, .1]), y) == 0.0
assert roc_auc(torch.ones(4), y) == 0.5
s = torch.randn(50, dtype=torch.float64); yy = (torch.rand(50) < 0.5).long(); yy[:2] = torch.tensor([0, 1])
assert abs(roc_auc(s, yy) - roc_auc(torch.exp(3 * s), yy)) < 1e-12      # invariant to monotone transforms
try:
    roc_auc(torch.randn(5), torch.ones(5)); raise AssertionError("should raise")
except ValueError:
    pass
print("✅ roc_auc")
'''),
    code(r'''
# Worked example from the text: scores (0.1, 0.4, 0.4, 0.8), labels (-, +, -, +).
# Midranks 1, 2.5, 2.5, 4; positive rank sum 6.5; U = 6.5 - 2*3/2 = 3.5; AUC = 3.5 / (2*2) = 0.875.
s_ex = torch.tensor([0.1, 0.4, 0.4, 0.8], dtype=torch.float64)
y_ex = torch.tensor([0, 1, 0, 1])
print("AUC =", roc_auc(s_ex, y_ex))
assert abs(roc_auc(s_ex, y_ex) - 0.875) < 1e-12
'''),

    # ------------------------------------------------------------------ metrics
    md(r'''
## 8. Confusion matrix (bincount), Precision / Recall / F1 (macro), Top-k accuracy

**Confusion matrix trick**: encode (true, pred) as a single integer `true * C + pred`, then `bincount(minlength=C*C).view(C, C)` — $O(n + C^2)$, no Python loop. Rows = true, columns = pred.

From the CM: $TP_c = CM_{cc}$, $\text{precision}_c = TP_c / \sum_i CM_{ic}$ (column sum = number predicted as c), $\text{recall}_c = TP_c / \sum_j CM_{cj}$ (row sum).
$F1 = 2PR/(P+R)$. **When the denominator is 0, define it as 0** (sklearn's `zero_division=0`). Macro = the simple average over classes; micro (single-label multiclass) = accuracy.

**Top-k**: `logits.topk(k).indices` `(B, k)`, `(idx == y[:, None]).any(1)`. $O(B\,C)$ (topk is a partial selection). The semantics of ties depend on the topk implementation, so avoid them in tests.
'''),
    ex(r'''
def confusion_matrix(y_true, y_pred, num_classes):
    """(C, C) long tensor, rows = true, cols = pred. Use bincount (no Python loop)."""
    # TODO
    raise NotImplementedError


def precision_recall_f1(cm):
    """cm: (C, C) confusion matrix. Returns dict with per-class 'precision','recall','f1' (C,) float64
    tensors (0 where undefined) and 'macro_precision','macro_recall','macro_f1' python floats."""
    # TODO
    raise NotImplementedError


def topk_accuracy(logits, y, ks=(1, 5)):
    """logits: (B, C), y: (B,) -> dict {k: fraction of rows whose true label is in the top-k}."""
    # TODO
    raise NotImplementedError
''', r'''
def confusion_matrix(y_true, y_pred, num_classes):
    """(C, C) long tensor, rows = true, cols = pred. Use bincount (no Python loop)."""
    C = num_classes
    return torch.bincount(y_true * C + y_pred, minlength=C * C).view(C, C)


def precision_recall_f1(cm):
    """cm: (C, C) confusion matrix. Returns dict with per-class 'precision','recall','f1' (C,) float64
    tensors (0 where undefined) and 'macro_precision','macro_recall','macro_f1' python floats."""
    cm = cm.double()
    tp = cm.diag()
    pred_cnt, true_cnt = cm.sum(0), cm.sum(1)
    prec = torch.where(pred_cnt > 0, tp / pred_cnt.clamp(min=1), torch.zeros_like(tp))
    rec = torch.where(true_cnt > 0, tp / true_cnt.clamp(min=1), torch.zeros_like(tp))
    denom = prec + rec
    f1 = torch.where(denom > 0, 2 * prec * rec / denom.clamp(min=1e-300), torch.zeros_like(tp))
    return {"precision": prec, "recall": rec, "f1": f1,
            "macro_precision": prec.mean().item(), "macro_recall": rec.mean().item(), "macro_f1": f1.mean().item()}


def topk_accuracy(logits, y, ks=(1, 5)):
    """logits: (B, C), y: (B,) -> dict {k: fraction of rows whose true label is in the top-k}."""
    maxk = min(max(ks), logits.shape[1])
    idx = logits.topk(maxk, dim=1).indices              # (B, maxk), sorted desc
    correct = idx == y[:, None]
    return {k: correct[:, :k].any(dim=1).float().mean().item() for k in ks}
'''),
    code(r'''
# loop references + tests
g = torch.Generator().manual_seed(0)
C = 5
yt = torch.randint(0, C, (200,), generator=g); yp = torch.randint(0, C - 1, (200,), generator=g)   # class 4 never predicted
cm = confusion_matrix(yt, yp, C)
ref = torch.zeros(C, C, dtype=torch.long)
for a, b in zip(yt.tolist(), yp.tolist()):
    ref[a, b] += 1
assert same_values(cm, ref) and cm.sum() == 200

m = precision_recall_f1(cm)
for c in range(C):
    tp = sum(1 for a, b in zip(yt.tolist(), yp.tolist()) if a == c and b == c)
    pp = sum(1 for b in yp.tolist() if b == c); tt = sum(1 for a in yt.tolist() if a == c)
    p = tp / pp if pp else 0.0; r = tp / tt if tt else 0.0; f = 2 * p * r / (p + r) if p + r else 0.0
    assert abs(m["precision"][c] - p) < 1e-12 and abs(m["recall"][c] - r) < 1e-12 and abs(m["f1"][c] - f) < 1e-12
assert m["precision"][4] == 0 and not any(torch.isnan(m[k]).any() for k in ("precision", "recall", "f1"))
assert abs(m["macro_f1"] - m["f1"].mean().item()) < 1e-12
assert abs(cm.diag().sum().item() / 200 - (yt == yp).double().mean().item()) < 1e-12   # micro-F1 == accuracy

logits = torch.randn(300, 10, generator=g); y = torch.randint(0, 10, (300,), generator=g)
acc = topk_accuracy(logits, y, ks=(1, 3, 10))
for k in (1, 3):
    ref_k = sum(int(y[i]) in sorted(range(10), key=lambda j: -logits[i, j].item())[:k] for i in range(300)) / 300
    assert abs(acc[k] - ref_k) < 1e-6
assert acc[10] == 1.0 and abs(acc[1] - (logits.argmax(1) == y).float().mean().item()) < 1e-6
print("✅ confusion_matrix / PRF1 / topk_accuracy")
'''),

    # ------------------------------------------------------------------ beam search
    md(r'''
## 9. Beam search (vs exhaustive)

Given log-probs from `step_logp(prefix) -> (V,)`, find the length-$T$ sequence with the largest total log-prob.

**Objective.** By the chain rule of probability, $\log p(y_{1:T}) = \sum_{t=1}^T\log p(y_t\mid y_{<t})$, so the score of a prefix is the running sum of per-step log-probs. Each term is $\le0$, so extending a prefix can only lower its score.

**Algorithm (beam width $B$).** Keep a set $\mathcal B_t$ of at most $B$ prefixes of length $t$ with their scores. Step $t+1$: form all $|\mathcal B_t|\cdot V$ one-token extensions, score each as (parent score + log-prob of the new token), and keep the $B$ highest as $\mathcal B_{t+1}$. Return the best element of $\mathcal B_T$.
- **Greedy** = beam 1; **exhaustive** = $V^T$ sequences; beam search keeps the top-$B$ prefixes at each step
- **Why it is only a heuristic**: the pruning at step $t$ discards prefixes whose *current* score is not top-$B$, but a low-scoring prefix may be followed by very likely tokens and end up best. Example (tokens $\{a,b\}$, $T=2$): $p(a)=0.6$, $p(b)=0.4$; after $a$ the next token is $a$ or $b$ with probability $0.5$ each; after $b$ the next token is $a$ with probability 1. Greedy picks $a$ first and ends with probability $0.6\cdot0.5=0.3$, while the best sequence is $ba$ with $0.4\cdot1=0.4$. Beam 1 misses it; beam 2 (here $=V^{T-1}$, i.e. exhaustive) finds it.
- One vectorized step: `total = beam_scores[:, None] + logps` `(B, V)` → `total.flatten().topk(B)` → `beam_idx = idx // V`, `token = idx % V`
- **Complexity**: $O(T\cdot B\cdot V)$ scoring operations + $O(T\,BV\log B)$ selection; exhaustive is $O(V^T)$
- Properties: when $B \ge V^{T-1}$ it is equivalent to exhaustive: at every step $t\le T-1$ there are at most $V^t\le V^{T-1}\le B$ prefixes, so nothing is pruned before the last step, and the last step's top-1 is the global optimum. Beam search is **not guaranteed** to beat greedy (there are counterexamples where a wider beam keeps a prefix that later looks better, then loses), and increasing $B$ does not monotonically improve the final score in general
- Issues in real LMs: EOS handling (store finished hypotheses separately), **length normalization** (accumulated log-prob favors short sequences)

> 🗣️ **How to say it in the interview**: "At each step I expand every beam by every token, giving a B by V score matrix; I flatten it and take the top B, and recover the parent beam with integer division by V and the token with modulo V. To validate, on a tiny vocabulary I'll compare against exhaustive search, and check that beam size one reproduces greedy decoding."
'''),
    ex(r'''
def beam_search(step_logp, V, T, beam_size):
    """step_logp(prefix: tuple[int]) -> (V,) tensor of log-probs for the next token.
    Returns (best_sequence: tuple of length T, best_score: float) = highest total log-prob among
    sequences kept by beam search with width beam_size.
    """
    # TODO
    raise NotImplementedError
''', r'''
def beam_search(step_logp, V, T, beam_size):
    """step_logp(prefix: tuple[int]) -> (V,) tensor of log-probs for the next token.
    Returns (best_sequence: tuple of length T, best_score: float) = highest total log-prob among
    sequences kept by beam search with width beam_size.
    """
    seqs = [()]
    scores = torch.zeros(1, dtype=torch.float64)
    for _ in range(T):
        logps = torch.stack([step_logp(s).double() for s in seqs])     # (B, V)
        total = scores[:, None] + logps
        k = min(beam_size, total.numel())
        top = total.flatten().topk(k)
        beam_idx, tok = top.indices // V, top.indices % V
        seqs = [seqs[b] + (t,) for b, t in zip(beam_idx.tolist(), tok.tolist())]
        scores = top.values
    return seqs[0], scores[0].item()
'''),
    code(r'''
# toy model + exhaustive reference + tests
V, T = 4, 5
g = torch.Generator().manual_seed(0)
table = torch.log_softmax(2.0 * torch.randn(T, V + 1, V, generator=g, dtype=torch.float64), dim=-1)

def toy_logp(prefix):
    last = prefix[-1] if prefix else V            # index V = BOS
    return table[len(prefix), last]

def seq_score(seq):
    return sum(toy_logp(seq[:t])[seq[t]].item() for t in range(len(seq)))

best_ex = max(itertools.product(range(V), repeat=T), key=seq_score)
seq, sc = beam_search(toy_logp, V, T, beam_size=V ** (T - 1))
assert tuple(seq) == best_ex and abs(sc - seq_score(best_ex)) < 1e-9

greedy = []
for t in range(T):
    greedy.append(int(toy_logp(tuple(greedy)).argmax()))
seq1, sc1 = beam_search(toy_logp, V, T, beam_size=1)
assert [int(t) for t in seq1] == greedy and abs(sc1 - seq_score(tuple(greedy))) < 1e-9

for B in (2, 3, 8):
    s, scB = beam_search(toy_logp, V, T, B)
    assert len(s) == T and abs(scB - seq_score(s)) < 1e-9 and scB <= seq_score(best_ex) + 1e-9
print(f"greedy {sc1:.3f}  beam3 {beam_search(toy_logp, V, T, 3)[1]:.3f}  exhaustive {seq_score(best_ex):.3f}")
print("✅ beam_search")
'''),

    # ------------------------------------------------------------------ sampling / data
    md(r'''
## 10. Reservoir sampling (uniform sampling from a stream)

Uniformly sample $k$ items from a stream of unknown length (Algorithm R): put the first $k$ directly into the reservoir; the $i$-th item (0-based, $i \ge k$) replaces a random position in the reservoir with probability $k/(i+1)$ (`j = randint(0, i)`; if `j < k`, replace `res[j]`).

**Claim.** After the first $m\ge k$ items (indices $0,\dots,m-1$) have been processed, every one of them is in the reservoir with probability exactly $k/m$. (Assumption: `randint` is uniform and independent across steps; the stream order is arbitrary but fixed, not random.)

**Proof by induction on $m$.**
- *Base* $m=k$: all $k$ items are in the reservoir with probability $1 = k/k$.
- *Step* $m\to m+1$: the new item (index $m$) draws $j$ uniform on $\{0,\dots,m\}$ and enters iff $j<k$, i.e. with probability $\frac{k}{m+1}$ ✓. An old item that is in the reservoir (probability $\frac km$ by the induction hypothesis) is evicted only if the new item enters **and** lands on its slot: $j$ equal to its slot index, probability $\frac{1}{m+1}$. So it survives with probability $1-\frac{1}{m+1} = \frac{m}{m+1}$, independently of how it got there, and
$$P(\text{old item in reservoir after step}) = \frac km\cdot\frac{m}{m+1} = \frac{k}{m+1}. \ \checkmark$$

Unrolled, this is the telescoping product $\frac{k}{i+1}\cdot\frac{i+1}{i+2}\cdots\frac{n-1}{n} = \frac kn$ for item $i$. A slightly stronger statement holds by the same induction: every $k$-subset of the $n$ items is equally likely to be the final reservoir. Why it matters: you need not know $n$ in advance, and at every moment the reservoir is a valid uniform sample of the prefix seen so far.

**Complexity**: $O(n)$ time, $O(k)$ space. **Statistical test**: over many trials, each element's inclusion frequency ≈ $k/n$ (take a tolerance of a few standard deviations, $\sqrt{p(1-p)/\text{trials}}$).
'''),
    ex(r'''
def reservoir_sample(stream, k, rng):
    """Uniformly sample k items from an iterable of unknown length (Algorithm R).
    rng: random.Random. If the stream has fewer than k items, return all of them. Returns a list.
    """
    # TODO
    raise NotImplementedError
''', r'''
def reservoir_sample(stream, k, rng):
    """Uniformly sample k items from an iterable of unknown length (Algorithm R).
    rng: random.Random. If the stream has fewer than k items, return all of them. Returns a list.
    """
    res = []
    for i, item in enumerate(stream):
        if i < k:
            res.append(item)
        else:
            j = rng.randint(0, i)          # inclusive
            if j < k:
                res[j] = item
    return res
'''),
    code(r'''
# statistical test (seeded)
rng = random.Random(0)
n, k, trials = 20, 5, 20000
counts = Counter()
for _ in range(trials):
    s = reservoir_sample(iter(range(n)), k, rng)
    assert len(s) == k and len(set(s)) == k
    counts.update(s)
freq = np.array([counts[i] / trials for i in range(n)])
std = math.sqrt((k / n) * (1 - k / n) / trials)
print("max |freq - k/n| =", np.abs(freq - k / n).max().round(4), " (5 sigma =", round(5 * std, 4), ")")
assert np.abs(freq - k / n).max() < 5 * std
assert sorted(reservoir_sample(iter(range(3)), 5, rng)) == [0, 1, 2]
# the only source of randomness is the rng argument: same seed -> same sample
assert reservoir_sample(iter(range(100)), 5, random.Random(7)) == reservoir_sample(iter(range(100)), 5, random.Random(7))
print("✅ reservoir_sample")
'''),
    md(r'''
## 11. Stratified split & mini-batch iterator

**Stratified split**: shuffle each class separately and split it proportionally, so the class proportions in val match the overall ones (important with class imbalance). $O(n)$ (plus the shuffle).
Edge cases: a class with very few samples ($n_c \cdot \text{frac} < 1$) — use `round` and accept that the class may be absent from val; fix the seed for reproducibility.

**Mini-batch iterator**: `perm = randperm(n)` → slice by `batch_size`; `drop_last=True` drops the incomplete last batch (BatchNorm breaks with batch=1).
Number of batches: `n // bs` if drop_last else `ceil(n / bs)`. Use a different permutation every epoch (via `seed + epoch`).
'''),
    ex(r'''
def stratified_split(y, val_frac, seed=0):
    """y: (n,) long labels. For each class c with n_c samples, put round(n_c * val_frac) randomly chosen
    indices into val. Returns (train_idx, val_idx) as sorted LongTensors; disjoint and covering range(n).
    The same seed gives the same split."""
    # TODO
    raise NotImplementedError


def batch_iterator(n, batch_size, shuffle=True, drop_last=False, seed=0):
    """Yield LongTensor index batches over range(n). With shuffle, the order comes from a generator seeded with
    `seed` (same seed -> same order); without shuffle, batches are consecutive ranges."""
    # TODO
    raise NotImplementedError
''', r'''
def stratified_split(y, val_frac, seed=0):
    """y: (n,) long labels. For each class c with n_c samples, put round(n_c * val_frac) randomly chosen
    indices into val. Returns (train_idx, val_idx) as sorted LongTensors; disjoint and covering range(n).
    The same seed gives the same split."""
    g = torch.Generator().manual_seed(seed)
    tr, va = [], []
    for c in torch.unique(y).tolist():
        idx = (y == c).nonzero().flatten()
        idx = idx[torch.randperm(len(idx), generator=g)]
        n_val = int(round(len(idx) * val_frac))
        va.append(idx[:n_val]); tr.append(idx[n_val:])
    return torch.cat(tr).sort().values, torch.cat(va).sort().values


def batch_iterator(n, batch_size, shuffle=True, drop_last=False, seed=0):
    """Yield LongTensor index batches over range(n). With shuffle, the order comes from a generator seeded with
    `seed` (same seed -> same order); without shuffle, batches are consecutive ranges."""
    if shuffle:
        order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    else:
        order = torch.arange(n)
    stop = (n // batch_size) * batch_size if drop_last else n
    for start in range(0, stop, batch_size):
        yield order[start:start + batch_size]
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
y = torch.cat([torch.full((500,), 0), torch.full((90,), 1), torch.full((10,), 2)])[torch.randperm(600, generator=g)]
tr, va = stratified_split(y, 0.2, seed=1)
assert len(set(tr.tolist()) & set(va.tolist())) == 0 and len(tr) + len(va) == 600
assert same_values(torch.cat([tr, va]).sort().values, torch.arange(600))
assert torch.bincount(y[va], minlength=3).tolist() == [100, 18, 2]
tr2, va2 = stratified_split(y, 0.2, seed=1); assert same_values(va, va2)                     # reproducible

bs = list(batch_iterator(10, 3, shuffle=True, drop_last=False, seed=0))
assert [len(b) for b in bs] == [3, 3, 3, 1] and sorted(torch.cat(bs).tolist()) == list(range(10))
bs = list(batch_iterator(10, 3, shuffle=True, drop_last=True, seed=0))
assert [len(b) for b in bs] == [3, 3, 3] and len(set(torch.cat(bs).tolist())) == 9
assert same_values(torch.cat(list(batch_iterator(7, 2, shuffle=False))), torch.arange(7))
assert not same_values(torch.cat(list(batch_iterator(50, 8, seed=0))), torch.arange(50))
assert same_values(torch.cat(list(batch_iterator(50, 8, seed=3))), torch.cat(list(batch_iterator(50, 8, seed=3))))
assert list(batch_iterator(0, 4)) == [] and list(batch_iterator(2, 4, drop_last=True)) == []
print("✅ stratified_split / batch_iterator")
'''),

    # ------------------------------------------------------------------ streaming stats / EMA
    md(r'''
## 12. Streaming mean / variance (Welford + Chan merge)

The naive formula $\text{Var} = E[x^2] - E[x]^2$ suffers **catastrophic cancellation** when the mean is much larger than the standard deviation (subtracting two huge, nearly equal numbers).

Concretely, in float64 ($u\approx1.1\times10^{-16}$) with values $\approx10^9$ and standard deviation $\approx1$: $E[x^2]\approx10^{18}$ is stored with an absolute error $\approx10^{18}u\approx10^{2}$, far larger than the variance $1$ you are trying to recover.

**Chan et al. parallel merge** (merging one batch at a time): existing $(n_a, \mu_a, M_a)$, new batch $(n_b, \mu_b, M_b)$, $M = \sum (x-\mu)^2$ (sum of squared deviations from the set's own mean):
$$\delta = \mu_b - \mu_a,\quad n = n_a + n_b,\quad \mu = \mu_a + \delta\frac{n_b}{n},\quad M = M_a + M_b + \delta^2 \frac{n_a n_b}{n}$$
population var $= M/n$, unbiased $= M/(n-1)$. This is how BatchNorm running stats / distributed BN (SyncBN) merge statistics.

**Derivation.** Mean: $\mu = \frac{n_a\mu_a + n_b\mu_b}{n} = \mu_a + \frac{n_b}{n}(\mu_b-\mu_a)$. For $M$, use the shift identity for a set $S$ with mean $\mu_S$ and any constant $c$: $\sum_{x\in S}(x-c)^2 = \sum_{x\in S}(x-\mu_S)^2 + |S|(\mu_S-c)^2$ (the cross term $2(\mu_S-c)\sum(x-\mu_S)$ is 0). Apply it to both parts with $c=\mu$, using $\mu_a-\mu = -\delta\frac{n_b}{n}$ and $\mu_b-\mu = \delta\frac{n_a}{n}$:
$$M = M_a + n_a\delta^2\frac{n_b^2}{n^2} + M_b + n_b\delta^2\frac{n_a^2}{n^2} = M_a + M_b + \delta^2\frac{n_an_b(n_b+n_a)}{n^2} = M_a+M_b+\delta^2\frac{n_an_b}{n}.$$
**Welford** is the special case $n_b=1$ ($\mu_b = x$, $M_b=0$): $\delta = x-\mu_a$, $\mu = \mu_a+\delta/n$, $M = M_a + \delta^2\frac{n-1}{n} = M_a + \delta\,(x-\mu)$, since $x - \mu = \delta - \delta/n = \delta\frac{n-1}{n}$.
**Why it is stable**: every quantity is a deviation ($\delta$, $x-\mu$) of the size of the spread, not of $|\mu|$, so no large, nearly equal numbers are subtracted.

**Complexity**: $O(BD)$ per batch, $O(D)$ state.
'''),
    ex(r'''
class StreamingMeanVar:
    """Running per-feature mean/variance over batches x of shape (B, D) (or (B,)), via Chan's merge.
    Attributes after updates: n (int), mean (D,), M2 (D,). var(unbiased=False) -> (D,).
    """
    def __init__(self):
        # TODO
        raise NotImplementedError

    def update(self, x):
        # TODO
        raise NotImplementedError

    def var(self, unbiased=False):
        # TODO
        raise NotImplementedError
''', r'''
class StreamingMeanVar:
    """Running per-feature mean/variance over batches x of shape (B, D) (or (B,)), via Chan's merge.
    Attributes after updates: n (int), mean (D,), M2 (D,). var(unbiased=False) -> (D,).
    """
    def __init__(self):
        self.n = 0
        self.mean = None
        self.M2 = None

    def update(self, x):
        nb = x.shape[0]
        if nb == 0:
            return
        mb = x.mean(dim=0)
        M2b = ((x - mb) ** 2).sum(dim=0)
        if self.n == 0:
            self.n, self.mean, self.M2 = nb, mb, M2b
            return
        n = self.n + nb
        delta = mb - self.mean
        self.mean = self.mean + delta * (nb / n)
        self.M2 = self.M2 + M2b + delta ** 2 * (self.n * nb / n)
        self.n = n

    def var(self, unbiased=False):
        return self.M2 / (self.n - 1 if unbiased else self.n)
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
data = torch.randn(1000, 3, generator=g, dtype=torch.float64) * torch.tensor([1., 5., 0.1], dtype=torch.float64) + 7
st = StreamingMeanVar(); i = 0
for bsz in [1, 7, 100, 1, 391, 500]:
    st.update(data[i:i + bsz]); i += bsz
assert st.n == 1000
assert_close(st.mean, data.mean(0)); assert_close(st.var(), data.var(0, unbiased=False))
assert_close(st.var(unbiased=True), data.var(0, unbiased=True))

# catastrophic cancellation demo in float32: mean 1e4, std 1
x32 = (1e4 + torch.randn(10000, generator=g)).float()
naive = (x32 ** 2).mean() - x32.mean() ** 2
st32 = StreamingMeanVar()
for chunk in x32.split(100):
    st32.update(chunk)
true_var = x32.double().var(unbiased=False).item()
print(f"true var {true_var:.4f} | naive E[x^2]-E[x]^2 (fp32) {naive.item():.4f} | streaming (fp32) {float(st32.var()):.4f}")
assert abs(float(st32.var()) - true_var) < 1e-2
print("✅ StreamingMeanVar")
'''),
    md(r'''
## 13. EMA and moving average (time series)

- **EMA**: $m_t = \alpha m_{t-1} + (1-\alpha)x_t$ for $t = 0, 1, 2, \dots$ (0-based), decay $\alpha\in[0,1)$; the effective window is $\approx 1/(1-\alpha)$ samples (the weights' mean age is $\alpha/(1-\alpha)$).
  - Initializing with $m_{-1}=0$ biases early values toward 0 → **bias correction** (as used in Adam): $\hat m_t = m_t / (1-\alpha^{t+1})$. Derivation: unrolling, $m_t = (1-\alpha)\sum_{i=0}^{t}\alpha^{t-i}x_i$, whose weights sum to $(1-\alpha)\frac{1-\alpha^{t+1}}{1-\alpha} = 1-\alpha^{t+1}$ (the missing mass $\alpha^{t+1}$ sits on the fictitious $m_{-1}=0$). Dividing by that sum makes $\hat m_t$ a proper weighted average: if all $x_i = c$ then $\hat m_t = c$ exactly, and if $E[x_i]=\mu$ for all $i$ then $E[\hat m_t] = \mu$. (Adam counts steps from 1, hence its $1-\beta^t$.)
  - Another common approach: $m_0 = x_0$ (no correction needed)
  - An $O(T)$ loop is enough; the "vectorized" closed form $\sum \alpha^{t-i}x_i$ requires $\alpha^{-i}$, which **overflows** — be able to point this out in an interview
- **Moving average** (window $w$, 'valid'): prefix sum `c = cat([0], cumsum(x))`, `(c[w:] - c[:-w]) / w` → $O(T)$, independent of $w$
  - Note: cumsum over a long float32 sequence accumulates error; use float64 or `unfold(0, w, 1).mean(-1)` ($O(Tw)$)
'''),
    ex(r'''
def ema(x, alpha, bias_correction=False):
    """x: (T,) float. If bias_correction: m_{-1}=0, return m_t / (1 - alpha**(t+1)).
    Else: m_0 = x_0, m_t = alpha*m_{t-1} + (1-alpha)*x_t. Returns (T,)."""
    # TODO
    raise NotImplementedError


def moving_average(x, w):
    """'valid' moving average of window w via prefix sums. x: (T,) -> (T - w + 1,)."""
    # TODO
    raise NotImplementedError
''', r'''
def ema(x, alpha, bias_correction=False):
    """x: (T,) float. If bias_correction: m_{-1}=0, return m_t / (1 - alpha**(t+1)).
    Else: m_0 = x_0, m_t = alpha*m_{t-1} + (1-alpha)*x_t. Returns (T,)."""
    out = torch.empty_like(x)
    if bias_correction:
        m = 0.0
        for t in range(len(x)):
            m = alpha * m + (1 - alpha) * x[t]
            out[t] = m / (1 - alpha ** (t + 1))
    else:
        m = x[0]
        out[0] = m
        for t in range(1, len(x)):
            m = alpha * m + (1 - alpha) * x[t]
            out[t] = m
    return out


def moving_average(x, w):
    """'valid' moving average of window w via prefix sums. x: (T,) -> (T - w + 1,)."""
    c = torch.cat([x.new_zeros(1), x.cumsum(0)])
    return (c[w:] - c[:-w]) / w
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
x = torch.randn(200, generator=g, dtype=torch.float64).cumsum(0)
e = ema(x, 0.9)
assert_close(e[0], x[0]); assert_close(e[1], 0.9 * x[0] + 0.1 * x[1])
ebc = ema(x, 0.9, bias_correction=True)
assert_close(ebc[0], x[0])                                           # bias correction removes zero-init bias
assert_close(ebc[1], (0.9 * 0.1 * x[0] + 0.1 * x[1]) / (1 - 0.9 ** 2))
c = torch.full((50,), 3.0, dtype=torch.float64)
assert_close(ema(c, 0.99, True), c); assert_close(ema(c, 0.99), c)
for w in (1, 5, 17):
    ref = F.avg_pool1d(x.view(1, 1, -1), w, stride=1).flatten()
    assert_close(moving_average(x, w), ref); assert_shape(moving_average(x, w), (200 - w + 1,))
print("✅ ema / moving_average")
'''),

    # ------------------------------------------------------------------ histogram / quantile
    md(r'''
## 14. Histogram & quantiles

**Histogram** (equal width, `[lo, hi]`): `idx = floor((x - lo) / (hi - lo) * bins)`; **x == hi goes into the last bin** (clamp to bins-1); values outside the range are discarded → `bincount(minlength=bins)`. $O(n)$.

**Quantile** (linear interpolation, consistent with the defaults of `torch.quantile` / numpy): after sorting, position $pos = q(n-1)$, $\text{lo}=\lfloor pos\rfloor$, $\text{hi} = \lceil pos \rceil$, then interpolate. $O(n\log n)$ (quickselect gives expected $O(n)$).

Uses: data analysis, clipping outliers, **percentile-based normalization** (e.g. depth maps), calibration for quantization.
'''),
    ex(r'''
def histogram(x, bins, lo, hi):
    """Equal-width histogram of 1D x over [lo, hi] (x == hi goes to last bin; outside values dropped).
    Returns (bins,) long counts. Should equal torch.histc(x, bins, lo, hi)."""
    # TODO
    raise NotImplementedError


def quantile(x, q):
    """Linear-interpolation quantile of 1D x for q in [0, 1] (python float or 1D tensor). Matches torch.quantile."""
    # TODO
    raise NotImplementedError
''', r'''
def histogram(x, bins, lo, hi):
    """Equal-width histogram of 1D x over [lo, hi] (x == hi goes to last bin; outside values dropped).
    Returns (bins,) long counts. Should equal torch.histc(x, bins, lo, hi)."""
    x = x[(x >= lo) & (x <= hi)]
    idx = ((x - lo) / (hi - lo) * bins).floor().long().clamp(max=bins - 1)
    return torch.bincount(idx, minlength=bins)


def quantile(x, q):
    """Linear-interpolation quantile of 1D x for q in [0, 1] (python float or 1D tensor). Matches torch.quantile."""
    xs = x.sort().values
    q = torch.as_tensor(q, dtype=x.dtype)
    pos = q * (len(xs) - 1)
    lo = pos.floor().long()
    hi = pos.ceil().long()
    frac = pos - lo.to(x.dtype)
    return xs[lo] + frac * (xs[hi] - xs[lo])
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
x = torch.randn(5000, generator=g, dtype=torch.float64)
for bins, lo, hi in [(10, -2.0, 2.0), (7, -1.0, 3.0), (1, 0.0, 1.0)]:
    assert same_values(histogram(x, bins, lo, hi), torch.histc(x, bins, lo, hi).long()), (bins, lo, hi)
assert same_values(histogram(torch.tensor([0., 0.5, 1.0, 1.5]), 2, 0.0, 1.0), [1, 2])
qs = torch.tensor([0.0, 0.1, 0.25, 0.5, 0.9, 0.999, 1.0], dtype=torch.float64)
assert_close(quantile(x, qs), torch.quantile(x, qs))
assert_close(quantile(torch.tensor([1., 2., 3., 4.]), 0.5), 2.5)
print("✅ histogram / quantile")
'''),

    # ------------------------------------------------------------------ LRU
    md(r'''
## 15. LRU cache for embeddings (a small systems problem)

Scenario: computing embeddings / KV / features is expensive, so cache the `capacity` most recently used ones.
- `OrderedDict`: on a `get` hit, `move_to_end(key)`; after a `put`, if over capacity, `popitem(last=False)` evicts the least recently used — both are $O(1)$
- From scratch: hash map + doubly linked list
- Track `hits / misses` so the hit rate can be reported

**Edge cases**: capacity = 0; putting an existing key must update the value and refresh the order; when returning a tensor, make sure the caller can't modify it in place (use `.clone()` if necessary).
'''),
    ex(r'''
class LRUCache:
    """Fixed-capacity LRU cache. get(key) -> value or None (a hit refreshes recency);
    put(key, value) inserts/updates and evicts the least-recently-used entry when over capacity.
    Track self.hits / self.misses (counted in get). get_or_compute(key, fn) uses fn(key) on a miss and caches it.
    """
    def __init__(self, capacity):
        # TODO
        raise NotImplementedError

    def get(self, key):
        # TODO
        raise NotImplementedError

    def put(self, key, value):
        # TODO
        raise NotImplementedError

    def get_or_compute(self, key, fn):
        # TODO
        raise NotImplementedError

    def __len__(self):
        # TODO
        raise NotImplementedError
''', r'''
class LRUCache:
    """Fixed-capacity LRU cache. get(key) -> value or None (a hit refreshes recency);
    put(key, value) inserts/updates and evicts the least-recently-used entry when over capacity.
    Track self.hits / self.misses (counted in get). get_or_compute(key, fn) uses fn(key) on a miss and caches it.
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            self.hits += 1
            return self.data[key]
        self.misses += 1
        return None

    def put(self, key, value):
        if self.capacity <= 0:
            return
        if key in self.data:
            self.data.move_to_end(key)
        self.data[key] = value
        if len(self.data) > self.capacity:
            self.data.popitem(last=False)

    def get_or_compute(self, key, fn):
        v = self.get(key)
        if v is None:
            v = fn(key)
            self.put(key, v)
        return v

    def __len__(self):
        return len(self.data)
'''),
    code(r'''
# tests
c = LRUCache(2)
c.put("a", 1); c.put("b", 2)
assert c.get("a") == 1            # a is now most recent
c.put("c", 3)                     # evicts b
assert c.get("b") is None and c.get("c") == 3 and c.get("a") == 1 and len(c) == 2
c.put("a", 10); c.put("d", 4)     # updating a refreshes it -> evicts c
assert c.get("c") is None and c.get("a") == 10
assert (c.hits, c.misses) == (4, 2)

table = torch.randn(100, 8); calls = []
def embed(i):
    calls.append(i); return table[i]
cache = LRUCache(3)
for i in [1, 2, 1, 3, 4, 1, 2]:
    assert same_values(cache.get_or_compute(i, embed), table[i])
assert calls == [1, 2, 3, 4, 2]   # 1 stays hot; 2 was evicted by 4
z = LRUCache(0); z.put(1, 1); assert z.get(1) is None and len(z) == 0
print("✅ LRUCache")
'''),

    # ------------------------------------------------------------------ connected components
    md(r'''
## 16. Connected components labeling (binary mask, BFS)

A graph problem in vision: label connected foreground pixels in a mask with the same label (post-processing after instance segmentation, removing small components, counting).
- Scan each pixel in raster order; when you meet an unlabeled foreground pixel, start a new label and expand with BFS (`deque`) over the 4- or 8-neighborhood
- **Complexity**: $O(HW)$ time (each pixel is enqueued once), $O(HW)$ space
- Alternatives: DFS (recursion overflows the stack → use an explicit stack), **Union-Find two-pass** (classic CCL), label propagation on GPU (repeated `max_pool` until convergence)
- **Edge cases**: empty mask, all foreground, diagonal connectivity (4- vs 8-connectivity give different results), boundary bounds checks

> 🗣️ **How to say it in the interview**: "I'll scan pixels in raster order, and whenever I hit an unlabeled foreground pixel I start a new component and flood-fill it with a BFS queue. Every pixel is enqueued at most once, so it's linear in the number of pixels. I'll use an explicit queue rather than recursion to avoid stack overflow on large blobs."
'''),
    ex(r'''
def connected_components(mask, connectivity=4):
    """mask: (H, W) bool tensor. Returns (labels (H, W) long with 0 = background and components numbered
    1..K in raster-scan order of their first pixel, K). connectivity: 4 or 8. Use BFS with a deque.
    """
    # TODO
    raise NotImplementedError
''', r'''
def connected_components(mask, connectivity=4):
    """mask: (H, W) bool tensor. Returns (labels (H, W) long with 0 = background and components numbered
    1..K in raster-scan order of their first pixel, K). connectivity: 4 or 8. Use BFS with a deque.
    """
    H, W = mask.shape
    m = mask.tolist()                      # python lists are much faster to index than tensors
    lab = [[0] * W for _ in range(H)]
    if connectivity == 4:
        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    else:
        nbrs = [(di, dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di, dj) != (0, 0)]
    K = 0
    for i in range(H):
        for j in range(W):
            if m[i][j] and lab[i][j] == 0:
                K += 1
                lab[i][j] = K
                q = deque([(i, j)])
                while q:
                    a, b = q.popleft()
                    for di, dj in nbrs:
                        u, v = a + di, b + dj
                        if 0 <= u < H and 0 <= v < W and m[u][v] and lab[u][v] == 0:
                            lab[u][v] = K
                            q.append((u, v))
    return torch.tensor(lab, dtype=torch.long), K
'''),
    code(r'''
# tests
m = torch.tensor([[1, 1, 0, 0, 1],
                  [0, 1, 0, 1, 1],
                  [0, 0, 1, 0, 0],
                  [1, 0, 0, 0, 1]], dtype=torch.bool)
lab4, k4 = connected_components(m, 4)
assert k4 == 5, k4
assert same_values(lab4, [[1, 1, 0, 0, 2], [0, 1, 0, 2, 2], [0, 0, 3, 0, 0], [4, 0, 0, 0, 5]])
lab8, k8 = connected_components(m, 8)
assert k8 == 3, k8            # diagonal links merge {top-left, center, right-top}
assert connected_components(torch.zeros(3, 3, dtype=torch.bool))[1] == 0
assert connected_components(torch.ones(4, 6, dtype=torch.bool))[1] == 1

def same_partition(l1, l2):
    l1 = torch.as_tensor(l1)
    fg = l1 > 0
    if not same_values(fg, l2 > 0):
        return False
    pairs = set(zip(l1[fg].tolist(), l2[fg].tolist()))
    return len(pairs) == len(set(l1[fg].tolist())) == len(set(l2[fg].tolist()))

try:
    from scipy import ndimage
    g = torch.Generator().manual_seed(0)
    for trial in range(10):
        mm = torch.rand(30, 40, generator=g) < 0.45
        for conn, struct in ((4, None), (8, np.ones((3, 3)))):
            ref, nref = ndimage.label(mm.numpy(), structure=struct)
            mine, nmine = connected_components(mm, conn)
            assert nmine == nref and same_partition(mine, torch.from_numpy(ref).long()), (trial, conn)
    print("checked against scipy.ndimage.label")
except ImportError:
    print("scipy not available; skipped cross-check")
print("✅ connected_components")
'''),

    # ------------------------------------------------------------------ integral image
    md(r'''
## 17. 2D prefix sums (integral image) → the sum of any box in $O(1)$

$S[i, j] = \sum_{a<i, b<j} x[a, b]$ (with an extra row and column of 0, shape `(H+1, W+1)`): `F.pad(x.cumsum(-2).cumsum(-1), (1, 0, 1, 0))`.

The sum of box $[i, i+k) \times [j, j+k)$:
$$S[i+k, j+k] - S[i, j+k] - S[i+k, j] + S[i, j]$$
(inclusion–exclusion). Vectorized: use slices `S[k:, k:] - S[:-k, k:] - S[k:, :-k] + S[:-k, :-k]` to get all 'valid' positions at once.

- **Complexity**: preprocessing $O(HW)$, then $O(1)$ per box, independent of $k$ (a direct avg pool is $O(HWk^2)$)
- Uses: Viola-Jones Haar features, box filters, fast local mean/variance (the local version of $E[x^2]-E[x]^2$)
- ⚠️ Precision loss in cumsum for large images + float32 — use float64 or subtract the mean first
'''),
    ex(r'''
def integral_image(x):
    """x: (..., H, W) -> (..., H+1, W+1) with a leading zero row/col: S[i, j] = sum x[:i, :j]."""
    # TODO
    raise NotImplementedError


def box_mean(x, k):
    """Mean over every k x k window ('valid', stride 1) using the integral image.
    x: (N, C, H, W) -> (N, C, H-k+1, W-k+1). Should equal F.avg_pool2d(x, k, stride=1)."""
    # TODO
    raise NotImplementedError
''', r'''
def integral_image(x):
    """x: (..., H, W) -> (..., H+1, W+1) with a leading zero row/col: S[i, j] = sum x[:i, :j]."""
    return F.pad(x.cumsum(-2).cumsum(-1), (1, 0, 1, 0))


def box_mean(x, k):
    """Mean over every k x k window ('valid', stride 1) using the integral image.
    x: (N, C, H, W) -> (N, C, H-k+1, W-k+1). Should equal F.avg_pool2d(x, k, stride=1)."""
    S = integral_image(x)
    box = S[..., k:, k:] - S[..., :-k, k:] - S[..., k:, :-k] + S[..., :-k, :-k]
    return box / (k * k)
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
x = torch.randn(2, 3, 17, 13, generator=g, dtype=torch.float64)
S = integral_image(x)
assert_shape(S, (2, 3, 18, 14)); assert_close(S[..., -1, -1], x.sum((-2, -1)))
assert_close(S[0, 0, 5, 7], x[0, 0, :5, :7].sum())
for k in (1, 2, 3, 7, 13):
    assert_close(box_mean(x, k), F.avg_pool2d(x, k, stride=1)), k
print("✅ integral_image / box_mean")
'''),

    # ------------------------------------------------------------------ wrap-up
    md(r'''
## Complexity cheat sheet

| Problem | Time | Space | Key trick |
|---|---|---|---|
| pairwise IoU | $O(NM)$ | $O(NM)$ | broadcasting `(N,1,2)` vs `(1,M,2)` + clamp |
| NMS | $O(N\log N + N^2)$ | $O(N^2)$ | Precompute the IoU matrix, suppress with a boolean mask |
| k-means (per iteration) | $O(NKD)$ | $O(NK)$ | $\|x\|^2 - 2xc^\top + \|c\|^2$, `index_add_` + `bincount` |
| kNN prediction | $O(MND)$ | $O(MN)$ | `topk(largest=False)` + `scatter_add_` voting |
| logistic GD (per step) | $O(ND)$ | $O(D)$ | $\nabla = X^\top(\sigma(z)-y)/N$ |
| PCA (SVD) | $O(ND\min(N,D))$ | $O(ND)$ | Center first; sign ambiguity |
| ROC-AUC | $O(n\log n)$ | $O(n)$ | Average rank to handle ties |
| confusion matrix | $O(n + C^2)$ | $O(C^2)$ | `bincount(t*C + p)` |
| beam search | $O(TBV)$ | $O(TB)$ | flatten + topk, `//V` and `%V` |
| reservoir sampling | $O(n)$ | $O(k)$ | Replace with probability $k/(i+1)$ |
| streaming var | $O(BD)$/batch | $O(D)$ | Chan merge, avoids cancellation |
| moving average | $O(T)$ | $O(T)$ | prefix sums |
| quantile | $O(n\log n)$ | $O(n)$ | sort + linear interpolation (quickselect $O(n)$) |
| LRU | $O(1)$/op | $O(\text{cap})$ | OrderedDict / hashmap + doubly linked list |
| CC labeling | $O(HW)$ | $O(HW)$ | BFS with explicit queue / union-find |
| box filter | $O(HW)$ | $O(HW)$ | integral image inclusion–exclusion |

## ⚠️ Common pitfalls
1. IoU without clamping the intersection width/height → the product of two negatives gives a "positive intersection"
2. Empty k-means clusters cause NaN; the expanded distance formula produces tiny negative numbers → `clamp(min=0)` before `sqrt`
3. AUC with ties unhandled, or division by 0 when there is only one class
4. F1 with 0/0 → NaN; confusing macro vs micro
5. `log(sigmoid(z))` is unstable; use softplus / `logsigmoid`
6. Recursive DFS overflows the stack on large connected components
7. Testing randomized algorithms without fixing a seed, or with too tight a tolerance, leading to flaky tests

## Interview follow-up Q&A

**Q1. What if the $O(N^2)$ NMS IoU matrix doesn't fit in memory? What other NMS variants exist?**
<details><summary>Answer</summary>

Filter by a score threshold first + keep only the top-K candidates (e.g. 1000); or compute the IoU in chunks; on GPU, use bitmask NMS (store each box's suppression relation to the following boxes in a 64-bit mask). Variants: Soft-NMS (decay scores by IoU instead of deleting), per-class / batched NMS (the coordinate offset trick), DIoU-NMS, and set-prediction models such as DETR need no NMS at all.
</details>

**Q2. Does the k-means result depend on initialization? How do you choose K?**
<details><summary>Answer</summary>

Yes — Lloyd only converges to a local optimum. k-means++ gives an expected $O(\log K)$ approximation guarantee; in practice, restart multiple times and take the lowest inertia. Choosing K: the elbow method, silhouette score, BIC (GMM), or a downstream-task metric. k-means assumes clusters are isotropic and spherical with similar sizes. The codebook update of VQ-VAE (EMA k-means) and dead-code restarts follow the same idea (empty cluster = dead code).
</details>

**Q3. Why does AUC equal the Mann–Whitney U statistic? When are AUC and accuracy each appropriate?**
<details><summary>Answer</summary>

The area under the ROC curve = $P(s_+ > s_-)$; counting over all positive-negative pairs is equivalent to the sum of positive-sample ranks minus the number of within-positive pairs $P(P+1)/2$, divided by $PN$. AUC is threshold-independent and insensitive to class imbalance (though under extreme imbalance PR-AUC is more informative); accuracy depends on the threshold and the class ratio.
</details>

**Q4. Why does beam search favor short sequences? How do you correct it? Why can a large beam sometimes be worse?**
<details><summary>Answer</summary>

Each token's log-prob is ≤ 0, and accumulating them lowers the score of longer sequences. Fixes: length normalization (divide by $L^\alpha$, the GNMT length penalty), coverage penalty. A larger beam gets closer to the MAP solution, but a model's MAP solution is often degenerate (repetition, empty output — the "beam search curse"), so open-ended generation commonly uses sampling (top-k / nucleus).
</details>

**Q5. How do you do kNN over 100 million embeddings?**
<details><summary>Answer</summary>

Exact: chunked matmul (tile `X_test @ X_train.T` and maintain a running top-k). Approximate (ANN): IVF (k-means coarse quantization + inverted lists), PQ (product quantization for compression), HNSW graph index — FAISS / ScaNN. For cosine similarity, L2-normalize first so it becomes an inner product.
</details>

**Q6. How is streaming variance used in distributed training?**
<details><summary>Answer</summary>

SyncBatchNorm: each worker computes local $(n, \mu, M_2)$ or $(\sum x, \sum x^2, n)$, which are merged after an all-reduce. Chan's formula supports pairwise merging in any order (tree reduction) and is numerically more stable than directly aggregating $\sum x^2$.
</details>

**Q7. How can connected components be parallelized on a GPU?**
<details><summary>Answer</summary>

Label propagation: initialize each foreground pixel with its own unique index, then repeatedly take the "max over the neighborhood" (`F.max_pool2d(k=3, s=1, p=1)` followed by multiplying with the mask) until nothing changes; the number of iterations = the diameter of the largest connected component, worst case $O(HW)$. Faster options include parallel union-find (e.g. Playne-Equivalence).
</details>

**Q8. How do you extend reservoir sampling to weighted sampling?**
<details><summary>Answer</summary>

A-Res (Efraimidis–Spirakis): generate a key $u^{1/w}$ for each element ($u\sim U(0,1)$) and maintain the $k$ elements with the largest keys (a min-heap). The equivalent Gumbel-top-k trick: take the top-k of $\log w + \text{Gumbel}$ — this is also how sampling without replacement is done in LMs.
</details>

**Q9. Can an integral image compute local variance?**
<details><summary>Answer</summary>

Yes: build one integral image for $x$ and one for $x^2$, and the local variance $= E[x^2] - E[x]^2$ (watch out for cancellation; subtract the global mean first or use float64). This is how fast guided filters / local contrast normalization are implemented.
</details>
'''),
]
