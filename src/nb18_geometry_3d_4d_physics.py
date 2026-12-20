from build import md, code, ex

CELLS = [
    md(r'''
# 18 · Geometry, 3D/4D & Physics-Flavored ML Coding

Vision and graphics roles that touch 3D/4D content (4D generation, B-spline motion, diffeomorphic flow, Gaussian splatting, differentiable physics, point clouds) often ask you to **pick a "familiar operator" from this area and write it from scratch**. This chapter collects geometry & physics problems common in 3D/4D vision roles as practice exercises:

> implement from first principles → explain shapes / broadcasting / reductions → handle edge cases and numerical issues → verify with a small example → respond to changing constraints.

| § | Topic | Exercises |
|---|---|---|
| 1 | Point clouds | Chamfer (with chunking), FPS, kNN, PCA normals |
| 2 | Rotations | quaternion→R, Rodrigues (small-angle Taylor), 6D→R (Gram–Schmidt)|
| 3 | Kabsch / Procrustes | SVD + reflection fix + weights |
| 4 | Linear blend skinning | einsum, batching over the time dimension |
| 5 | B-splines (compact motion representation) | matrix-form evaluation/derivative, Cox–de Boor, **closed-form Laplacian-regularized fitting**, batched fitting of variable-length sequences |
| 6 | Flow / ODE | Euler / RK4 convergence order, round-trip, divergence (autograd / Hutchinson), log-det |
| 7 | Rendering | NeRF alpha compositing, 2D Gaussian splatting + fitting |
| 8 | Differentiable physics | mass–spring (symplectic Euler), energy, BPTT system identification |
| 9 | Mock interview | variable-length rays + early termination |

**Learning goals**
1. For every operator, be able to write a **vectorized** version in 10–15 minutes, stating the shapes out loud first.
2. Write a loop reference / scipy reference to verify yourself (in the interview: "how do I know it is correct?").
3. Know the numerical pitfalls of each operator: small angles, 0/0, SVD reflection, exclusive cumprod, float32 long rollouts.
4. Be able to **connect each operator to a real application** (B-spline motion fitting, velocity-field integration, physics with a generative prior) when explaining it.

**Conventions used throughout** (state them in an interview before writing code):
- In the math, points and vectors are **column vectors** ($p\in\mathbb R^3$, $Rp+t$). In the code, a point cloud is a tensor of **row vectors** `P: (N, 3)`, so the same map is written `P @ R.mT + t`.
- $\|\cdot\|$ is the Euclidean norm, $\|\cdot\|_F$ the Frobenius norm, $\mathrm{tr}$ the trace, $[\omega]_\times$ the skew matrix with $[\omega]_\times v=\omega\times v$.
- Tests run in float64 so that tolerances of $10^{-10}$ or so test the algebra, not round-off.

**Estimated time**: 4–5 hours (all cells run on CPU in < 1 minute).
'''),
    code(r'''
import math, time
import numpy as np
import scipy
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as SciRot
from scipy.interpolate import BSpline
from scipy.linalg import expm

torch.manual_seed(0)
DT = torch.float64   # use float64 for tight numerical checks
print("torch", torch.__version__, "| numpy", np.__version__, "| scipy", scipy.__version__)


# ---- independent reference implementations used by the tests (so a test never depends on YOUR earlier answers) ----
def ref_quat_to_matrix(q):
    """(..., 4) wxyz quaternion (any scale) -> (..., 3, 3) rotation, computed with scipy."""
    q = torch.as_tensor(q, dtype=DT)
    xyzw = q.reshape(-1, 4)[:, [1, 2, 3, 0]].numpy()
    return torch.from_numpy(SciRot.from_quat(xyzw).as_matrix()).reshape(q.shape[:-1] + (3, 3))


def ref_bspline_basis_matrix(t, K):
    """(T,) times in [0, 1] -> (T, K) uniform cubic B-spline basis matrix, computed with scipy."""
    s_ = np.asarray(t, dtype=float) * (K - 3)
    return torch.from_numpy(BSpline(np.arange(-3, K + 1, dtype=float), np.eye(K), 3)(s_))


def ref_bspline_eval(C, t):
    return ref_bspline_basis_matrix(t, C.shape[0]) @ C


def ref_fit_bspline(X, K, lam, t=None):
    """(T, D) samples -> (K, D) control points from (B^T B + lam L^T L) C = B^T X."""
    T = X.shape[0]
    t = torch.linspace(0, 1, T, dtype=DT) if t is None else t
    B = ref_bspline_basis_matrix(t, K)
    L = torch.zeros(K - 2, K, dtype=DT)
    for r in range(K - 2):
        L[r, r:r + 3] = torch.tensor([1.0, -2.0, 1.0], dtype=DT)
    return torch.linalg.solve(B.T @ B + lam * L.T @ L, B.T @ X)


def ref_volume_render(sigma, rgb, t_vals, far_delta=1e10):
    """Plain NeRF compositing with an exclusive cumprod -> color (R, 3), depth (R,), acc (R,)."""
    delta = torch.cat([t_vals[:, 1:] - t_vals[:, :-1], torch.full_like(t_vals[:, :1], far_delta)], -1)
    alpha = 1 - torch.exp(-sigma * delta)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1]], -1), -1)
    w = T * alpha
    return (w[..., None] * rgb).sum(1), (w * t_vals).sum(1), w.sum(1), w


def ref_rk4(v, x0, t0, t1, n):
    h = (t1 - t0) / n
    x = x0
    for i in range(n):
        t = t0 + i * h
        k1 = v(x, t); k2 = v(x + 0.5 * h * k1, t + 0.5 * h); k3 = v(x + 0.5 * h * k2, t + 0.5 * h); k4 = v(x + h * k3, t + h)
        x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
'''),

    # ------------------------------------------------------------------ 1. point clouds
    md(r'''
---
# 1. Point clouds

## 1.1 Chamfer distance

**Notation.** Two finite point sets $A=\{a_i\}_{i=1}^N\subset\mathbb R^3$ and $B=\{b_j\}_{j=1}^M\subset\mathbb R^3$ (in code: `a: (B, N, 3)`, `b: (B, M, 3)` with a leading batch dimension, output `(B,)`). The **symmetric squared Chamfer distance** is
$$\mathrm{CD}(A,B)=\underbrace{\frac1N\sum_{i=1}^{N}\min_{j}\|a_i-b_j\|^2}_{A\to B\text{: every }a\text{ has a close }b}+\underbrace{\frac1M\sum_{j=1}^{M}\min_{i}\|a_i-b_j\|^2}_{B\to A\text{: every }b\text{ has a close }a}.$$

**Why both directions.** The $A\to B$ term alone is 0 whenever $A\subseteq B$, e.g. if all of $A$ collapses onto one point of $B$; the $B\to A$ term alone is 0 whenever $B\subseteq A$. Only the sum is 0 exactly when $A=B$ as sets. CD is symmetric and non-negative, but it is **not a metric** (it uses squared distances and violates the triangle inequality); it is a training loss, not a distance in the strict sense.

**Pairwise distances in one matmul.** Expand the square:
$$D_{ij}=\|a_i-b_j\|^2=\|a_i\|^2+\|b_j\|^2-2\,a_i^\top b_j ,$$
so $D=\mathbf{s}_A\mathbf 1^\top+\mathbf 1\,\mathbf s_B^\top-2AB^\top$ with $\mathbf s_A\in\mathbb R^N$ the squared norms of the rows of $A$. The cross term is one batched matmul `(B,N,3) @ (B,3,M)`; no `(B,N,M,3)` difference tensor is materialised.

**Why `clamp_min(0)` and centring.** In floating point the three terms each carry an absolute rounding error of order $\varepsilon_{\text{mach}}(\|a\|^2+\|b\|^2)$. When $a_i\approx b_j$ the exact $D_{ij}$ is tiny, so the computed value can be slightly **negative** (cancellation). Clamping removes the sign error; centring the clouds first (subtracting a common mean, which leaves every $D_{ij}$ unchanged) shrinks $\|a\|^2+\|b\|^2$ and hence the error itself. Example: points at distance $10^3$ from the origin in float32 ($\varepsilon\approx6\times10^{-8}$) give absolute errors $\approx 0.1$ in $D$, larger than typical nearest-neighbour distances.

**Cost and chunking.** Time $O(BNM)$, memory $O(BNM)$ for $D$. **Changing constraint**: with $N=M=10^5$, $D$ has $10^{10}$ entries (40 GB in float32) → chunk along $N$, computing a `(B, n, M)` block per chunk of $n$ rows:
  - $A\to B$: each row minimum depends only on its own row, so each chunk yields its row minima directly;
  - $B\to A$: a column minimum is the minimum over all row-chunks, so keep a running `torch.minimum` across chunks.
Peak memory becomes $O(BnM)$ while the time stays $O(BNM)$. Each entry $D_{ij}$ is computed by the same formula in both versions, so chunked and unchunked results agree up to round-off.

**Gradient.** Where the nearest neighbour $j^*(i)=\arg\min_j D_{ij}$ is unique, $\min_j D_{ij}$ is differentiable and $\partial/\partial a_i\,\min_j D_{ij}=2(a_i-b_{j^*(i)})$: the gradient flows only to the argmin. At ties the min is not differentiable and autograd picks one argmin (a valid subgradient).

### 🗣️ How to say it in the interview
> "Shapes first: a is B×N×3, b is B×M×3, I'll build a B×N×M squared-distance matrix with the expansion trick so it's one batched matmul, clamp at zero for round-off, then take the min over each axis and average. Memory is O(BNM), so if N is large I'll chunk over N and keep a running min for the reverse direction — the result is bit-for-bit the same math."
'''),
    ex(r'''
def chamfer_distance(a, b, chunk_size=None):
    """Symmetric Chamfer distance with squared L2.
    a: (B, N, 3), b: (B, M, 3)  ->  (B,)
    CD = mean_i min_j ||a_i - b_j||^2  +  mean_j min_i ||a_i - b_j||^2
    chunk_size: if not None, process `a` in chunks of `chunk_size` points along N so that
                peak memory is O(B * chunk_size * M). Must give the same result as chunk_size=None.
    """
    # TODO
    raise NotImplementedError
''', r'''
def chamfer_distance(a, b, chunk_size=None):
    """Symmetric Chamfer distance with squared L2.
    a: (B, N, 3), b: (B, M, 3)  ->  (B,)
    """
    B, N, _ = a.shape
    M = b.shape[1]
    if chunk_size is None:
        chunk_size = N
    b2 = (b * b).sum(-1)                                            # (B, M)
    min_ab = []                                                     # per-chunk (B, n)
    min_ba = torch.full((B, M), float("inf"), dtype=a.dtype, device=a.device)
    for s in range(0, N, chunk_size):
        ac = a[:, s:s + chunk_size]                                 # (B, n, 3)
        d = (ac * ac).sum(-1)[:, :, None] + b2[:, None, :] - 2 * ac @ b.transpose(1, 2)
        d = d.clamp_min(0)                                          # (B, n, M)
        min_ab.append(d.min(dim=2).values)                          # nearest b for each a
        min_ba = torch.minimum(min_ba, d.min(dim=1).values)         # running min over chunks
    return torch.cat(min_ab, dim=1).mean(1) + min_ba.mean(1)
'''),
    code(r'''
# tests
def chamfer_loop(a, b):
    out = []
    for x, y in zip(a, b):
        d = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)      # (N, M)
        out.append(d.min(1).values.mean() + d.min(0).values.mean())
    return torch.stack(out)

a = torch.randn(3, 50, 3, dtype=DT)
b = torch.randn(3, 37, 3, dtype=DT) + 0.5                     # N != M on purpose
ref = chamfer_loop(a, b)
assert is_close(chamfer_distance(a, b), ref, atol=1e-10)
assert is_close(chamfer_distance(a, b, chunk_size=7), ref, atol=1e-10)   # 7 does not divide 50
assert is_close(chamfer_distance(a, a), torch.zeros(3, dtype=DT), atol=1e-10)
assert is_close(chamfer_distance(a, b), chamfer_distance(b, a), atol=1e-10)  # symmetric

# gradients identical with / without chunking
a1 = a.clone().requires_grad_(); a2 = a.clone().requires_grad_()
chamfer_distance(a1, b).sum().backward(); chamfer_distance(a2, b, chunk_size=8).sum().backward()
assert is_close(a1.grad, a2.grad, atol=1e-12)

# far from the origin: expansion trick still OK in float64 thanks to clamp_min (centering is better in fp32)
far = torch.tensor([1e3, -2e3, 5e2], dtype=DT)
assert is_close(chamfer_distance(a + far, b + far), ref, atol=1e-6)
print("✅ chamfer_distance (chunked == unchunked)")
'''),
    md(r'''
## 1.2 Farthest point sampling (FPS)

**Goal.** Choose $K$ of the $N$ points, $S=\{s_1,\dots,s_K\}$, that cover the cloud well, i.e. with a small **covering radius** $r(S)=\max_{x}\min_{s\in S}\|x-s\|$ (the $k$-center objective).

**Greedy algorithm.** Keep, for every point, its distance to the selected set, $\mathrm{dist}(x)=\min_{s\in S}\|x-s\|^2$, as a tensor `dist: (B, N)` initialised to $+\infty$.
1. Select $s_1=$ `start_idx`.
2. After selecting $s_k$, update $\mathrm{dist}(x)\leftarrow\min(\mathrm{dist}(x),\|x-s_k\|^2)$: the minimum over $S\cup\{s_k\}$ is the minimum of the old minimum and the new distance, so one pass over the points suffices.
3. Select $s_{k+1}=\arg\max_x \mathrm{dist}(x)$, the point currently worst covered.

Squared distances are used throughout; since $t\mapsto t^2$ is increasing on $t\ge0$, the argmax is the same as with plain distances.

**Why it works: the 2-approximation (Gonzalez, 1985).** Let $r_k=\sqrt{\max_x \mathrm{dist}(x)}$ after $k$ points are selected, so $r_K=r(S)$. Facts:
1. $r_1\ge r_2\ge\dots\ge r_K$, because adding a point can only decrease every $\mathrm{dist}(x)$.
2. Let $s_{K+1}$ be the point that would be picked next. Each $s_{k+1}$ was at distance $r_k\ge r_K$ from all of $s_1,\dots,s_k$. Hence the $K+1$ points $s_1,\dots,s_{K+1}$ are pairwise at distance $\ge r_K$.
3. Let $S^\star$ be an optimal set of $K$ centres with radius $r^\star$. By pigeonhole, two of the $K+1$ points, say $s_a,s_b$, share the same nearest optimal centre $c$. By the triangle inequality $r_K\le\|s_a-s_b\|\le\|s_a-c\|+\|c-s_b\|\le 2r^\star$.

So FPS is within a factor 2 of the optimal covering radius, for **any** start point. (Computing $r^\star$ exactly is NP-hard, and for general metrics no polynomial algorithm beats factor 2 unless P = NP.)

**Complexity.** $K$ iterations, each $O(BN)$ work → time $O(BNK)$, memory $O(BN)$. Each step is fully vectorised; the Python loop over $K$ is inherent, because step $k+1$ depends on step $k$.
- Starting point: a deterministic `start_idx` (the original PointNet++ uses a random start; the tests need determinism).
- Use batch indexing `x[arange(B), cur]` to fetch the current point of each batch element.
'''),
    ex(r'''
def farthest_point_sampling(x, K, start_idx=0):
    """x: (B, N, 3) -> idx: (B, K) long.
    idx[:, 0] = start_idx; each next index = argmax over points of (min squared distance to the
    already-selected set). Ties -> lowest index (torch.argmax behavior).
    """
    # TODO
    raise NotImplementedError
''', r'''
def farthest_point_sampling(x, K, start_idx=0):
    """x: (B, N, 3) -> idx: (B, K) long."""
    B, N, _ = x.shape
    idx = torch.empty(B, K, dtype=torch.long, device=x.device)
    dist = torch.full((B, N), float("inf"), dtype=x.dtype, device=x.device)
    cur = torch.full((B,), start_idx, dtype=torch.long, device=x.device)
    bidx = torch.arange(B, device=x.device)
    for k in range(K):
        idx[:, k] = cur
        d = ((x - x[bidx, cur][:, None, :]) ** 2).sum(-1)          # (B, N)
        dist = torch.minimum(dist, d)
        cur = dist.argmax(dim=1)
    return idx
'''),
    code(r'''
# tests
def fps_loop(x_np, K, start_idx=0):
    N = x_np.shape[0]
    sel = [start_idx]
    dist = np.full(N, np.inf)
    for _ in range(K - 1):
        dist = np.minimum(dist, ((x_np - x_np[sel[-1]]) ** 2).sum(-1))
        sel.append(int(dist.argmax()))
    return sel

x = torch.randn(4, 300, 3, dtype=DT)
idx = farthest_point_sampling(x, 32, start_idx=5)
assert idx.shape == (4, 32) and idx.dtype == torch.long
for bi in range(4):
    assert idx[bi].tolist() == fps_loop(x[bi].numpy(), 32, 5)
    assert len(set(idx[bi].tolist())) == 32                       # no duplicates

# coverage radius: FPS should cover the cloud better than a random subset
def coverage_radius(x, sel):
    return ((x[:, None] - x[sel][None]) ** 2).sum(-1).min(1).values.max()
g = torch.Generator().manual_seed(0)
rand_sel = torch.randperm(300, generator=g)[:32]
assert coverage_radius(x[0], idx[0]) < coverage_radius(x[0], rand_sel)
print("✅ farthest_point_sampling")
'''),
    md(r'''
## 1.3 kNN indices (topk) and PCA normal estimation

**kNN**: pairwise squared distance `(B,N,N)` → `topk(k, largest=False)` (returns sorted results). To exclude the point itself, set the diagonal to `+inf` (do **not** use the trick of "take entries 1..k": with duplicate points the point itself is not necessarily ranked 0th).

Cost: $O(BN^2)$ time and memory for the distance matrix, plus a `topk` selection over each of its $BN$ rows.

**Normal estimation.** Notation: $\mathcal N(i)$ is the set of the $k$ nearest neighbours of $x_i$ (including $x_i$ itself), $\bar x_i=\frac1k\sum_{j\in\mathcal N(i)}x_j$ their mean, and
$$C_i=\frac1k\sum_{j\in\mathcal N(i)}(x_j-\bar x_i)(x_j-\bar x_i)^\top\in\mathbb R^{3\times3}$$
the local covariance (symmetric positive semi-definite). The estimated normal $n_i$ is the unit eigenvector of $C_i$ for its **smallest** eigenvalue.

**Why the smallest eigenvector: total least-squares plane fit.** Assume the surface is locally a plane $\{x: n^\top(x-c)=0\}$ with $\|n\|=1$. Fit it by minimising the sum of squared **orthogonal** distances
$$E(n,c)=\sum_{j\in\mathcal N(i)}\big(n^\top(x_j-c)\big)^2 .$$
1. For fixed $n$, $\partial E/\partial c=-2\sum_j n\,n^\top(x_j-c)=0$ gives $n^\top c=n^\top\bar x_i$: the optimal plane passes through the centroid, so take $c=\bar x_i$.
2. Then $E(n)=\sum_j n^\top(x_j-\bar x_i)(x_j-\bar x_i)^\top n=k\,n^\top C_i n$.
3. Minimising the Rayleigh quotient $n^\top C_i n$ over unit $n$: write $n=\sum_m \beta_m e_m$ in the orthonormal eigenbasis $C_ie_m=\lambda_m e_m$ with $\lambda_0\le\lambda_1\le\lambda_2$. Then $n^\top C_i n=\sum_m\lambda_m\beta_m^2\ge\lambda_0\sum_m\beta_m^2=\lambda_0$, with equality at $n=e_0$.

So $n_i=e_0$, and $\lambda_0$ is the mean squared distance of the neighbours to the fitted plane. The ratio $\lambda_0/(\lambda_0+\lambda_1+\lambda_2)$ is a common **surface-variation** (curvature / noise) indicator: it is 0 on a perfect plane and $1/3$ for an isotropic blob. The $1/k$ factor rescales all eigenvalues and does not change the eigenvectors.

- `torch.linalg.eigh` on batched `(B,N,3,3)` symmetric matrices returns eigenvalues in **ascending** order, with eigenvectors in the **columns** → `evecs[..., :, 0]`.
- **sign ambiguity**: PCA normals are only defined up to ±. For consistent orientation: orient toward a viewpoint (`n·(viewpoint - x) > 0`) or use MST propagation (Hoppe 92).
- The gradient of eigh blows up when eigenvalues coincide: first-order perturbation theory gives $\partial e_0=\sum_{m\ne0}\frac{e_m^\top(\partial C)e_0}{\lambda_0-\lambda_m}e_m$, so $\lambda_0\approx\lambda_1$ (a neighbourhood that looks like a line or an isotropic blob, where the normal is genuinely ill-defined) produces huge gradients. On a clean plane $\lambda_0\approx0$ is well separated from $\lambda_1$, so the normal itself is stable; it is the two in-plane eigenvectors that are ill-defined when $\lambda_1\approx\lambda_2$.

**Changing constraint**: with N=1e6 the `(N,N)` matrix does not fit → chunk the query points / KD-tree / voxel hashing / GPU kNN (pytorch3d `knn_points`).
'''),
    ex(r'''
def knn_indices(x, k, include_self=False):
    """x: (B, N, 3) -> (B, N, k) long, neighbors sorted by increasing distance.
    If include_self is False the point itself is excluded (set its own distance to +inf).
    """
    # TODO
    raise NotImplementedError

def estimate_normals(x, k=16):
    """x: (B, N, 3) -> unit normals (B, N, 3).
    PCA of the k-NN neighborhood (including the point itself): normal = eigenvector of the smallest
    eigenvalue of the local covariance. Sign is arbitrary.
    """
    # TODO
    raise NotImplementedError
''', r'''
def knn_indices(x, k, include_self=False):
    """x: (B, N, 3) -> (B, N, k) long, sorted by increasing distance."""
    d = ((x[:, :, None, :] - x[:, None, :, :]) ** 2).sum(-1)     # (B, N, N)
    if not include_self:
        eye = torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
        d = d.masked_fill(eye, float("inf"))
    return d.topk(k, dim=-1, largest=False).indices

def estimate_normals(x, k=16):
    """x: (B, N, 3) -> unit normals (B, N, 3)."""
    B = x.shape[0]
    idx = knn_indices(x, k, include_self=True)                  # (B, N, k)
    nbrs = x[torch.arange(B, device=x.device)[:, None, None], idx]  # (B, N, k, 3)
    c = nbrs - nbrs.mean(dim=2, keepdim=True)
    cov = c.transpose(-1, -2) @ c / k                            # (B, N, 3, 3)
    evals, evecs = torch.linalg.eigh(cov)                        # ascending eigenvalues
    return evecs[..., :, 0]                                      # column of the smallest one
'''),
    code(r'''
# tests: kNN vs argsort
x = torch.randn(2, 120, 3, dtype=DT)
nn_idx = knn_indices(x, 5)
d = ((x[:, :, None] - x[:, None]) ** 2).sum(-1)
ref = d.argsort(-1)[..., 1:6]                    # continuous random data: self is unique at position 0
assert same_values(nn_idx, ref)
assert same_values(knn_indices(x, 5, include_self=True)[..., 0], torch.arange(120).expand(2, 120))

# normals on a noisy plane z = 0.3x - 0.2y
g = torch.Generator().manual_seed(1)
xy = torch.rand(1, 600, 2, generator=g, dtype=DT) * 2 - 1
z = 0.3 * xy[..., :1] - 0.2 * xy[..., 1:] + 0.002 * torch.randn(1, 600, 1, generator=g, dtype=DT)
pts = torch.cat([xy, z], -1)
n = estimate_normals(pts, k=16)
n_true = torch.tensor([-0.3, 0.2, 1.0], dtype=DT); n_true = n_true / n_true.norm()
cos = (n @ n_true).abs()                         # abs(): sign ambiguity
assert is_close(n.norm(dim=-1), torch.ones(1, 600, dtype=DT))
assert cos.min() > 0.99, cos.min()

# normals on a sphere ~ radial direction (up to sign)
s = torch.randn(1, 800, 3, generator=g, dtype=DT); s = s / s.norm(dim=-1, keepdim=True)
cs = (estimate_normals(s, k=12) * s).sum(-1).abs()
assert cs.mean() > 0.99 and cs.min() > 0.9, (cs.mean(), cs.min())
print("✅ knn_indices, estimate_normals | plane min|cos| = %.5f" % cos.min().item())
'''),

    # ------------------------------------------------------------------ 2. rotations
    md(r'''
---
# 2. Rotations

| Representation | Dim | Pros | Issues |
|---|---|---|---|
| Rotation matrix | 9 | Directly usable | Needs orthogonality constraint |
| Quaternion $(w,x,y,z)$ | 4 | No singularities, good interpolation (slerp)| double cover $q\sim -q$; **wxyz vs xyzw** convention |
| Axis-angle $\omega=\theta\hat k$ | 3 | Minimal parameters, exp map | $\sin\theta/\theta$ is 0/0 as $\theta\to0$; discontinuous at $\theta=\pi$ |
| 6D (Zhou et al. 2019)| 6 | **Continuous** representation, best for network regression | Redundant |

All representations below produce a matrix $R\in SO(3)=\{R\in\mathbb R^{3\times3}:R^\top R=I,\ \det R=+1\}$ acting on column vectors, $v\mapsto Rv$ (active rotation, right-hand rule: positive angle = counter-clockwise when the axis points at you).

### Quaternion → R
**Notation.** $q=(w,\mathbf u)$ with scalar part $w$ and vector part $\mathbf u=(x,y,z)$, stored **wxyz**. Quaternion product: $(w_1,\mathbf u_1)(w_2,\mathbf u_2)=(w_1w_2-\mathbf u_1\!\cdot\mathbf u_2,\ w_1\mathbf u_2+w_2\mathbf u_1+\mathbf u_1\times\mathbf u_2)$; conjugate $q^*=(w,-\mathbf u)$. A **unit** quaternion rotates a vector $v$ (embedded as $(0,v)$) by $v'=q\,v\,q^*$.

**Derivation.** Multiply out in two steps.
1. $q\,v=(-\mathbf u\!\cdot v,\ w v+\mathbf u\times v)$.
2. $(q v)q^*$: its vector part is $(\mathbf u\!\cdot v)\mathbf u+w(wv+\mathbf u\times v)-(wv+\mathbf u\times v)\times\mathbf u$. Use $(\mathbf u\times v)\times\mathbf u=(\mathbf u\!\cdot\mathbf u)v-(\mathbf u\!\cdot v)\mathbf u$ and $v\times\mathbf u=-\mathbf u\times v$:
$$v'=(w^2-\|\mathbf u\|^2)\,v+2(\mathbf u\!\cdot v)\,\mathbf u+2w\,(\mathbf u\times v)\quad\Longrightarrow\quad R=(w^2-\|\mathbf u\|^2)I+2\mathbf u\mathbf u^\top+2w[\mathbf u]_\times .$$
3. With $w^2+\|\mathbf u\|^2=1$, $w^2-\|\mathbf u\|^2=1-2(x^2+y^2+z^2)$. Writing out the entries (e.g. $R_{00}=1-2\|\mathbf u\|^2+2x^2$, $R_{01}=2xy-2wz$):
$$R=\begin{bmatrix}1-2(y^2+z^2)&2(xy-wz)&2(xz+wy)\\2(xy+wz)&1-2(x^2+z^2)&2(yz-wx)\\2(xz-wy)&2(yz+wx)&1-2(x^2+y^2)\end{bmatrix}.$$

Consequences:
- Every entry is quadratic in $q$, so $q$ and $-q$ give the same $R$ (**double cover**).
- Step 3 used $\|q\|=1$. For a non-unit $q$ the formula is no longer orthogonal (each entry is off by terms of order $\|q\|^2-1$), so **normalise first**.
- With $q=(\cos\frac\theta2,\ \sin\frac\theta2\,\hat k)$: $w^2-\|\mathbf u\|^2=\cos\theta$, $2\mathbf u\mathbf u^\top=(1-\cos\theta)\hat k\hat k^\top$, $2w[\mathbf u]_\times=\sin\theta[\hat k]_\times$, which is exactly Rodrigues' formula below.

### Axis-angle → R (Rodrigues)
**Notation.** $\omega\in\mathbb R^3$ (axis-angle vector), $\theta=\|\omega\|$, unit axis $\hat k=\omega/\theta$, $K=[\omega]_\times$ (unnormalised), $\hat K=[\hat k]_\times=K/\theta$.

**Derivation.** $R=\exp(\theta\hat K)$ (rotation at unit angular speed about $\hat k$ for time $\theta$). The skew matrix of a unit vector satisfies $\hat K^3=-\hat K$ (because $\hat k\times(\hat k\times(\hat k\times v))=-\hat k\times v$). Group the exponential series by odd and even powers:
$$e^{\theta\hat K}=I+\Big(\theta-\frac{\theta^3}{3!}+\dots\Big)\hat K+\Big(\frac{\theta^2}{2!}-\frac{\theta^4}{4!}+\dots\Big)\hat K^2=I+\sin\theta\,\hat K+(1-\cos\theta)\hat K^2 .$$
Substituting $\hat K=K/\theta$ gives the form used in code, which takes $\omega$ directly:
$$R=I+\underbrace{\frac{\sin\theta}{\theta}}_{A(\theta)}K+\underbrace{\frac{1-\cos\theta}{\theta^2}}_{B(\theta)}K^2 .$$

**Why a small-angle branch.** $A$ and $B$ are $0/0$ at $\theta=0$ (their limits are $1$ and $\frac12$), and for small $\theta$ the direct formula for $B$ loses precision: $1-\cos\theta\approx\theta^2/2$ is computed as the difference of two numbers near 1, with an absolute error $\approx\varepsilon_{\text{mach}}$, so the relative error is of order $\varepsilon_{\text{mach}}/\theta^2$ (in float32 at $\theta=10^{-3}$ the computed $B$ is $0.477$ instead of $0.5$, a 5% error). Taylor series:
$$A=1-\frac{\theta^2}{6}+\frac{\theta^4}{120}-\dots,\qquad B=\frac12-\frac{\theta^2}{24}+\frac{\theta^4}{720}-\dots$$
Truncating after the $\theta^2$ term leaves an error below $\theta^4/120$; with the branch threshold $\theta^2<10^{-8}$ this is below $10^{-18}$, under float64 resolution. Both branches only need $\theta^2$, so no square root of 0 is ever taken.

**Double-`where` trick.** `torch.where(small, taylor, exact)` returns the right **value**, but backward still differentiates **both** branches and multiplies the unselected one by 0. If `exact` is evaluated at $\theta=0$, its derivative is NaN or inf, and $0\cdot\text{NaN}=\text{NaN}$ poisons the gradient. So first replace the input of the dangerous branch (`theta2 → 1` where small), then evaluate it: the unselected branch is now finite and its zero weight really gives 0.

### 6D → R (Gram–Schmidt)
**Notation.** $d\in\mathbb R^6=(a_1,a_2)$, two arbitrary vectors in $\mathbb R^3$.
$$b_1=\frac{a_1}{\|a_1\|},\qquad b_2=\frac{a_2-(b_1^\top a_2)\,b_1}{\|a_2-(b_1^\top a_2)\,b_1\|},\qquad b_3=b_1\times b_2,\qquad R=[b_1\ b_2\ b_3]\ \text{(columns)}.$$
**Why the result is in $SO(3)$.**
1. $\|b_1\|=1$. Subtracting the projection makes $a_2-(b_1^\top a_2)b_1$ orthogonal to $b_1$ (dot with $b_1$: $b_1^\top a_2-b_1^\top a_2\cdot 1=0$), and normalising gives $\|b_2\|=1$.
2. For orthonormal $b_1,b_2$ the cross product $b_3$ is a unit vector orthogonal to both, so the columns are orthonormal: $R^\top R=I$.
3. $\det R=b_3^\top(b_1\times b_2)=\|b_3\|^2=+1$: a rotation, never a reflection.
4. The map is continuous wherever it is defined (everywhere except the measure-zero set $a_1=0$ or $a_2\parallel a_1$), and it is a right inverse of "take the first two columns": feeding $R$'s first two columns back returns $R$ exactly. These two properties are why it suits network regression (§Q&A 2).

The convention matters: here the $b$'s are **columns**; the pytorch3d implementation stacks them as rows, which gives $R^\top$. State your convention in the interview.
'''),
    ex(r'''
def quat_to_matrix(q):
    """q: (..., 4) quaternion in (w, x, y, z) order, NOT necessarily unit -> R: (..., 3, 3).
    Normalize first. q and -q give the same R.
    """
    # TODO
    raise NotImplementedError

def axis_angle_to_matrix(aa):
    """aa: (..., 3) axis-angle (unit axis * angle in radians) -> R: (..., 3, 3) via Rodrigues.
    Use a Taylor expansion when theta^2 < 1e-8 so that values AND gradients are finite at aa = 0.
    """
    # TODO
    raise NotImplementedError

def rot6d_to_matrix(d6):
    """d6: (..., 6) = concat(a1, a2) -> R: (..., 3, 3) with COLUMNS [b1, b2, b3] (Gram-Schmidt):
    b1 = normalize(a1), b2 = normalize(a2 - (b1.a2) b1), b3 = b1 x b2.
    """
    # TODO
    raise NotImplementedError
''', r'''
def quat_to_matrix(q):
    """q: (..., 4) (w, x, y, z) -> R: (..., 3, 3)."""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y),
        2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y),
    ], dim=-1)
    return R.reshape(q.shape[:-1] + (3, 3))

def skew(w):
    """w: (..., 3) -> [w]_x: (..., 3, 3) such that [w]_x v = w x v."""
    wx, wy, wz = w.unbind(-1)
    O = torch.zeros_like(wx)
    return torch.stack([O, -wz, wy, wz, O, -wx, -wy, wx, O], -1).reshape(w.shape[:-1] + (3, 3))

def axis_angle_to_matrix(aa):
    """aa: (..., 3) -> R: (..., 3, 3)."""
    theta2 = (aa * aa).sum(-1)[..., None, None]                  # (..., 1, 1)
    small = theta2 < 1e-8
    t2_safe = torch.where(small, torch.ones_like(theta2), theta2)   # double-where trick
    t_safe = t2_safe.sqrt()
    A = torch.where(small, 1 - theta2 / 6, torch.sin(t_safe) / t_safe)
    Bc = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(t_safe)) / t2_safe)
    K = skew(aa)
    I = torch.eye(3, dtype=aa.dtype, device=aa.device)
    return I + A * K + Bc * (K @ K)

def rot6d_to_matrix(d6):
    """d6: (..., 6) -> R: (..., 3, 3) with columns b1, b2, b3."""
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)                     # stack as columns
'''),
    code(r'''
# tests
def check_rotation(R, tol=1e-10):
    I = torch.eye(3, dtype=R.dtype).expand_as(R)
    assert is_close(R.mT @ R, I, atol=tol), "not orthonormal"
    assert is_close(torch.linalg.det(R), torch.ones(R.shape[:-2], dtype=R.dtype), atol=tol), "det != 1"

# quaternion vs scipy (scipy default order is scalar-LAST: x, y, z, w)
q = torch.randn(5, 7, 4, dtype=DT) * 3                       # non-unit on purpose
R = quat_to_matrix(q)
assert R.shape == (5, 7, 3, 3)
check_rotation(R)
qn = (q / q.norm(dim=-1, keepdim=True)).reshape(-1, 4).numpy()
R_sp = SciRot.from_quat(qn[:, [1, 2, 3, 0]]).as_matrix()
assert is_close(R.reshape(-1, 3, 3), R_sp, atol=1e-12)
assert is_close(quat_to_matrix(-q), R)                 # double cover

# Rodrigues vs scipy, incl. tiny angles
aa = torch.randn(100, 3, dtype=DT) * 2
aa[:3] *= 1e-6                                               # tiny angles hit the Taylor branch
Ra = axis_angle_to_matrix(aa)
check_rotation(Ra)
assert is_close(Ra, SciRot.from_rotvec(aa.numpy()).as_matrix(), atol=1e-12)

# quaternion and Rodrigues agree on the same rotation: q = (cos(t/2), sin(t/2) * axis)
axis = F.normalize(torch.randn(20, 3, dtype=DT), dim=-1); ang = torch.rand(20, 1, dtype=DT) * math.pi
q_same = torch.cat([torch.cos(ang / 2), torch.sin(ang / 2) * axis], -1)
assert is_close(quat_to_matrix(q_same), axis_angle_to_matrix(ang * axis), atol=1e-12)

# value and gradient at exactly zero
z = torch.zeros(3, dtype=DT, requires_grad=True)
Rz = axis_angle_to_matrix(z)
assert is_close(Rz, torch.eye(3, dtype=DT))
(Rz * torch.randn(3, 3, dtype=DT)).sum().backward()
assert torch.isfinite(z.grad).all(), "NaN gradient at zero angle"

# 6D: orthonormal, det +1, exact round trip from the first two columns
d6 = torch.randn(64, 6, dtype=DT, requires_grad=True)
R6 = rot6d_to_matrix(d6)
check_rotation(R6.detach())
R6.sum().backward(); assert torch.isfinite(d6.grad).all()
Rt = ref_quat_to_matrix(torch.randn(10, 4, dtype=DT))
d6_from_R = torch.cat([Rt[..., :, 0], Rt[..., :, 1]], -1)
assert is_close(rot6d_to_matrix(d6_from_R), Rt, atol=1e-12)
print("✅ quat_to_matrix, axis_angle_to_matrix, rot6d_to_matrix")
'''),
    code(r'''
# worked check of the derivations above (prints and asserts only)
def _skew(w):                                                    # [w]_x, independent of the exercise's skew()
    return torch.tensor([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=DT)
_q = F.normalize(torch.tensor([0.9, -0.2, 0.3, 0.25], dtype=DT), dim=0)
_w, _u = _q[0], _q[1:]
_R_vec = (_w ** 2 - _u @ _u) * torch.eye(3, dtype=DT) + 2 * torch.outer(_u, _u) + 2 * _w * _skew(_u)
assert is_close(_R_vec, quat_to_matrix(_q), atol=1e-14)          # (w^2-|u|^2) I + 2 u u^T + 2 w [u]_x
_kh = F.normalize(torch.tensor([1.0, 2.0, -0.5], dtype=DT), dim=0)
_Kh = _skew(_kh)
assert is_close(_Kh @ _Kh @ _Kh, -_Kh, atol=1e-14)               # K^3 = -K for a unit axis
_th = 0.7                                                        # Rodrigues == matrix exponential
assert is_close(axis_angle_to_matrix(_th * _kh), torch.from_numpy(expm(_th * _Kh.numpy())), atol=1e-13)
for _t in (1e-3, 1e-2):                                          # float32 cancellation in (1 - cos t) / t^2
    _t32 = torch.tensor(_t, dtype=torch.float32)
    print(f"theta={_t:g}: float32 (1-cos)/theta^2 = {((1 - torch.cos(_t32)) / _t32 ** 2).item():.6f}  (exact ~ 0.5)")
'''),

    # ------------------------------------------------------------------ 3. Kabsch
    md(r'''
---
# 3. Kabsch / Procrustes (with reflection fix and weights)

**Notation.** Corresponding points $p_i,q_i\in\mathbb R^3$ (columns), weights $w_i\ge0$ with $\sum_iw_i>0$, $i=1..N$. In code `P, Q: (..., N, 3)` (rows), `w: (..., N)`. Goal:
$$\min_{R\in SO(3),\ t\in\mathbb R^3}\ E(R,t)=\sum_i w_i\|Rp_i+t-q_i\|^2 .$$

**Algorithm.**
1. Weighted centroids $\bar p=\sum_i w_ip_i/\sum_i w_i$, $\bar q$ likewise; centred points $\tilde p_i=p_i-\bar p$, $\tilde q_i=q_i-\bar q$.
2. Cross-covariance $H=\sum_i w_i\,\tilde p_i\,\tilde q_i^\top=P_c^\top WQ_c\in\mathbb R^{3\times3}$ with $W=\mathrm{diag}(w)$ (in row-vector code: `Pc.mT @ (w * Qc)`).
3. SVD $H=U\Sigma V^\top$ with $\Sigma=\mathrm{diag}(\sigma_1\ge\sigma_2\ge\sigma_3\ge0)$; $d=\mathrm{sign}\det(VU^\top)$; $R=V\,\mathrm{diag}(1,1,d)\,U^\top$; $t=\bar q-R\bar p$.

**Derivation.**
1. *Translation.* $\partial E/\partial t=2\sum_iw_i(Rp_i+t-q_i)=0$ gives $t=\bar q-R\bar p$. Substituting, $Rp_i+t-q_i=R\tilde p_i-\tilde q_i$: the problem reduces to the centred points.
2. *Reduce to a trace.* $\|R\tilde p_i-\tilde q_i\|^2=\|\tilde p_i\|^2+\|\tilde q_i\|^2-2\,\tilde q_i^\top R\tilde p_i$ because $\|R\tilde p\|=\|\tilde p\|$. Only the last term depends on $R$, so we **maximise**
$$\sum_iw_i\,\tilde q_i^\top R\tilde p_i=\mathrm{tr}\Big(R\sum_iw_i\tilde p_i\tilde q_i^\top\Big)=\mathrm{tr}(RH),$$
using $a^\top Rb=\mathrm{tr}(Rba^\top)$.
3. *Use the SVD.* $\mathrm{tr}(RU\Sigma V^\top)=\mathrm{tr}(V^\top RU\,\Sigma)=\sum_k\sigma_kZ_{kk}$ with $Z=V^\top RU$. $Z$ is orthogonal (a product of orthogonal matrices), so every entry satisfies $|Z_{kk}|\le1$.
4. *Optimal orthogonal matrix.* Over all orthogonal $R$, the bound $\sum_k\sigma_kZ_{kk}\le\sigma_1+\sigma_2+\sigma_3$ is reached at $Z=I$, i.e. $R=VU^\top$.
5. *Reflection fix.* $\det Z=\det V^\top\det R\det U$, so requiring $\det R=+1$ forces $\det Z=\det(V^\top U)=d$. If $d=+1$, $Z=I$ is allowed and we are done. If $d=-1$, $Z$ must have determinant $-1$; for such orthogonal matrices $\sum_k\sigma_kZ_{kk}\le\sigma_1+\sigma_2-\sigma_3$ (a known result on the diagonals of orthogonal matrices, used in Umeyama 1991, *IEEE TPAMI*), attained by $Z=\mathrm{diag}(1,1,-1)$. In words: flip the direction with the **smallest** singular value, because that costs the least ($2\sigma_3$). Both cases are $Z=\mathrm{diag}(1,1,d)$, i.e. $R=VZ\,U^\top=V\,\mathrm{diag}(1,1,d)\,U^\top$.

**When does $d=-1$ happen?** When the best orthogonal fit really is a reflection: mirrored data (see the test), or nearly coplanar / very noisy points where $\sigma_3\approx0$ and the sign of the third direction is decided by noise. Without the fix you would return a matrix with $\det=-1$.

**Uniqueness.** $R$ is unique when $\sigma_2>0$ and, in the case $d=-1$, also $\sigma_2>\sigma_3$. It is not unique when the centred points are collinear (rank $H\le1$): any rotation about that line is then equally good.

Cost: $O(N)$ to form $H$, plus a constant-size $3\times3$ SVD.

**Convention**: for a row-vector point cloud `P (N,3)`, the transformed result is `P @ R.T + t`. This is the most common source of bugs (row vs column vectors).

### 🗣️ How to say it in the interview
> "I center both sets with the weighted centroids, form the 3×3 cross-covariance, take its SVD and set R = V U^T — but I check the determinant and flip the last singular direction if it's −1, otherwise I could return a reflection. Translation then falls out as q̄ − R p̄. Weights just enter the centroids and the covariance, which gives robustness: zero-weight the outliers, or iterate it as IRLS."
'''),
    ex(r'''
def kabsch(P, Q, w=None):
    """Weighted rigid alignment.
    P, Q: (..., N, 3) corresponding points (row vectors); w: (..., N) non-negative weights or None.
    Returns R: (..., 3, 3) with det(R) = +1 and t: (..., 3) minimizing
        sum_i w_i || R p_i + t - q_i ||^2      i.e.  Q ~= P @ R.mT + t
    """
    # TODO
    raise NotImplementedError
''', r'''
def kabsch(P, Q, w=None):
    """P, Q: (..., N, 3); w: (..., N) or None -> R (..., 3, 3), t (..., 3)."""
    if w is None:
        w = torch.ones(P.shape[:-1], dtype=P.dtype, device=P.device)
    w = (w / w.sum(-1, keepdim=True))[..., None]               # (..., N, 1)
    mp = (w * P).sum(-2)                                        # (..., 3)
    mq = (w * Q).sum(-2)
    Pc = P - mp[..., None, :]
    Qc = Q - mq[..., None, :]
    H = Pc.mT @ (w * Qc)                                        # (..., 3, 3) = sum w p q^T
    U, S, Vh = torch.linalg.svd(H)
    V = Vh.mT
    d = torch.sign(torch.linalg.det(V @ U.mT))                  # (...,)
    ones = torch.ones_like(d)
    D = torch.diag_embed(torch.stack([ones, ones, d], -1))      # (..., 3, 3)
    R = V @ D @ U.mT
    t = mq - (R @ mp[..., None])[..., 0]
    return R, t
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(3)
R_true = ref_quat_to_matrix(torch.randn(4, generator=g, dtype=DT))
t_true = torch.randn(3, generator=g, dtype=DT)
P = torch.randn(100, 3, generator=g, dtype=DT)
Q = P @ R_true.T + t_true
R, t = kabsch(P, Q)
assert is_close(R, R_true, atol=1e-10) and is_close(t, t_true, atol=1e-10)

# batched
Rb_true = ref_quat_to_matrix(torch.randn(6, 4, generator=g, dtype=DT))
tb_true = torch.randn(6, 3, generator=g, dtype=DT)
Pb = torch.randn(6, 40, 3, generator=g, dtype=DT)
Rb, tb = kabsch(Pb, Pb @ Rb_true.mT + tb_true[:, None])
assert is_close(Rb, Rb_true, atol=1e-10) and is_close(tb, tb_true, atol=1e-10)

# reflection: target is a mirrored copy -> naive V U^T has det -1, ours stays a rotation
Qm = P @ torch.diag(torch.tensor([1.0, 1.0, -1.0], dtype=DT))
U, S, Vh = torch.linalg.svd((P - P.mean(0)).T @ (Qm - Qm.mean(0)))
assert torch.linalg.det(Vh.T @ U.T) < 0                     # naive answer is a reflection
Rm, _ = kabsch(P, Qm)
assert is_close(torch.linalg.det(Rm), torch.tensor(1.0, dtype=DT), atol=1e-10)

# weighted vs scipy.align_vectors (noisy data, weights): same weighted least-squares problem
w = torch.rand(100, generator=g, dtype=DT) + 0.1
Qn = Q + 0.05 * torch.randn(100, 3, generator=g, dtype=DT)
Rw, tw = kabsch(P, Qn, w)
wn = w / w.sum()
mp = (wn[:, None] * P).sum(0); mq = (wn[:, None] * Qn).sum(0)
rot_sp, _ = SciRot.align_vectors((Qn - mq).numpy(), (P - mp).numpy(), weights=w.numpy())
assert is_close(Rw, rot_sp.as_matrix(), atol=1e-9)
print("✅ kabsch (incl. reflection fix, batched, weighted == scipy)")
'''),
    md(r'''
### Follow-up (changing constraint): 30% of correspondences are outliers
Interviewer: "Now 30% of the correspondences are garbage. What do you do?" → Weighted version: set the weights to 0 when outliers are known; when unknown, use IRLS (update weights from residuals, e.g. Huber / Geman–McClure) or RANSAC (minimal set of 3 non-collinear points). Below we verify that zero weights recover the transform exactly, while the unweighted version is pulled off.

**Why IRLS works.** Replace the squared loss by a robust loss $\sum_i\rho(r_i)$ with residual $r_i=\|Rp_i+t-q_i\|$. Setting the gradient to zero gives $\sum_i\frac{\rho'(r_i)}{r_i}\,r_i\,\partial r_i/\partial\theta=0$, which is exactly the stationarity condition of a **weighted** least-squares problem with $w_i=\rho'(r_i)/r_i$ held fixed. IRLS alternates "solve weighted Kabsch" and "recompute $w_i$". For Geman–McClure, $\rho(r)=\frac{c^2r^2}{2(c^2+r^2)}$, so $w_i=\rho'(r_i)/r_i=\frac{c^4}{(c^2+r_i^2)^2}$: about 1 for $r\ll c$ and decaying like $r^{-4}$ for outliers (the code drops the constant factor $c^2$, which the weighted centroids normalise away). It is a non-convex loss, so IRLS needs a reasonable initialisation (here the unweighted fit) to converge to the right solution.
'''),
    code(r'''
Qo = Q.clone()
bad = torch.rand(100, generator=g) < 0.3
Qo[bad] = 5 * torch.randn(int(bad.sum()), 3, generator=g, dtype=DT)
R_unw, _ = kabsch(P, Qo)
R_w, t_w = kabsch(P, Qo, (~bad).to(DT))
err = lambda A, B: (A - B).norm().item()
assert err(R_w, R_true) < 1e-10 and is_close(t_w, t_true, atol=1e-10)
assert err(R_unw, R_true) > 1e-2

def kabsch_irls(P, Q, iters=20, c=0.1):
    """Robust Kabsch: re-weight by Geman-McClure on residuals (no outlier labels needed)."""
    w = torch.ones(P.shape[0], dtype=P.dtype)
    for _ in range(iters):
        R, t = kabsch(P, Q, w)
        r2 = ((P @ R.T + t - Q) ** 2).sum(-1)
        w = c ** 2 / (c ** 2 + r2) ** 2
    return R, t

R_irls, _ = kabsch_irls(P, Qo)
print(f"rotation error  unweighted={err(R_unw, R_true):.3e}  oracle-weights={err(R_w, R_true):.1e}  IRLS={err(R_irls, R_true):.1e}")
assert err(R_irls, R_true) < 1e-6
print("✅ weighted / robust Kabsch")
'''),

    # ------------------------------------------------------------------ 4. LBS
    md(r'''
---
# 4. Linear blend skinning (LBS)

**Notation.** Rest-pose vertices $v_i\in\mathbb R^3$, $i=1..V$; joints $j=1..J$, each with an affine transform $A_j=[R_j\ |\ t_j]\in\mathbb R^{3\times4}$ (the top three rows of a $4\times4$ homogeneous matrix) mapping rest pose to posed space; skinning weights $w_{ij}\ge0$ with $\sum_jw_{ij}=1$; homogeneous coordinate $\hat v_i=[v_i;1]\in\mathbb R^4$. Optionally a leading time axis $T$ on the transforms.
$$v_i'=\sum_{j=1}^{J} w_{ij}\,A_j\hat v_i=\Big(\sum_{j=1}^{J} w_{ij}A_j\Big)\hat v_i .$$
The two forms are equal because matrix–vector multiplication is linear in the matrix; this is what lets you choose the contraction order.

**Why the weights must sum to 1.** If every joint has the same transform $A$, the skin should move rigidly with it: $\sum_jw_{ij}A\hat v_i=(\sum_jw_{ij})A\hat v_i$, which equals $A\hat v_i$ only if $\sum_jw_{ij}=1$. In particular the translations $t_j$ are blended as an affine combination. In 4D generation, skinning weights are often predicted by a network, with a softmax over $J$ guaranteeing non-negativity and unit row sums.

**Two contraction orders** (worth discussing in the interview), for transforms of shape `(T, J, 3, 4)`:

| Order | einsum | Largest intermediate | Multiply–adds |
|---|---|---|---|
| Blend matrices, then transform | `vj,...jab->...vab`, then `...vab,vb->...va` | `(T,V,3,4)`: $12TV$ | $12TVJ+12TV$ |
| Transform per joint, then blend | `...jab,vb->...vja`, then `vj,...vja->...va` | `(T,V,J,3)`: $3TVJ$ | $12TVJ+3TVJ$ |

The arithmetic is of the same order; the difference is **memory**: the per-joint intermediate grows with $J$ and is larger as soon as $J>4$ (SMPL has $J=24$).

Both `(J,4,4)` and `(J,3,4)` are accepted: simply take `[..., :3, :]`. For the time dimension `(T,J,4,4)`, use `...` to batch automatically.

**Known problem: the blended matrix is not a rotation.** A convex combination of rotations is generally not orthogonal. Worked example: a vertex weighted $\frac12,\frac12$ between two joints that twist by $\pm\theta$ about the $x$ axis gives $\frac12(R_x(\theta)+R_x(-\theta))=\mathrm{diag}(1,\cos\theta,\cos\theta)$: the cross-section shrinks by $\cos\theta$, and at $\theta=90°$ it collapses onto the axis (the "candy-wrapper" artefact). Dual quaternion skinning blends in a space where the result stays rigid.
'''),
    ex(r'''
def linear_blend_skinning(verts, weights, transforms):
    """verts: (V, 3); weights: (V, J) rows sum to 1;
    transforms: (..., J, 4, 4) or (..., J, 3, 4) rigid/affine per-joint transforms (column-vector
    convention: x' = A [x; 1]). Leading dims (e.g. time T) are batch dims.
    Returns skinned verts (..., V, 3). Fully vectorized with einsum (no Python loops).
    """
    # TODO
    raise NotImplementedError
''', r'''
def linear_blend_skinning(verts, weights, transforms):
    """verts (V,3), weights (V,J), transforms (...,J,4,4)|(...,J,3,4) -> (...,V,3)."""
    A = transforms[..., :3, :]                                           # (..., J, 3, 4)
    vh = torch.cat([verts, torch.ones_like(verts[:, :1])], dim=-1)       # (V, 4) homogeneous
    blended = torch.einsum("vj,...jab->...vab", weights, A)               # (..., V, 3, 4)
    return torch.einsum("...vab,vb->...va", blended, vh)                 # (..., V, 3)
'''),
    code(r'''
# tests
def rigid_4x4(R, t):
    T = torch.eye(4, dtype=R.dtype).repeat(R.shape[:-2] + (1, 1))
    T[..., :3, :3] = R; T[..., :3, 3] = t
    return T

def lbs_loop(verts, weights, T44):
    out = torch.zeros_like(verts)
    for i in range(verts.shape[0]):
        for j in range(weights.shape[1]):
            out[i] += weights[i, j] * (T44[j, :3, :3] @ verts[i] + T44[j, :3, 3])
    return out

g = torch.Generator().manual_seed(4)
V, J, T = 30, 4, 5
verts = torch.randn(V, 3, generator=g, dtype=DT)
weights = torch.softmax(3 * torch.randn(V, J, generator=g, dtype=DT), -1)
Tj = rigid_4x4(ref_quat_to_matrix(torch.randn(J, 4, generator=g, dtype=DT)), torch.randn(J, 3, generator=g, dtype=DT))

out = linear_blend_skinning(verts, weights, Tj)
assert out.shape == (V, 3)
assert is_close(out, lbs_loop(verts, weights, Tj), atol=1e-12)
assert is_close(linear_blend_skinning(verts, weights, Tj[:, :3, :]), out)          # (J,3,4) input
assert is_close(linear_blend_skinning(verts, weights, torch.eye(4, dtype=DT).repeat(J, 1, 1)), verts)

# all weight on one joint -> exactly that rigid transform
w1 = torch.zeros(V, J, dtype=DT); w1[:, 2] = 1
assert is_close(linear_blend_skinning(verts, w1, Tj), verts @ Tj[2, :3, :3].T + Tj[2, :3, 3])

# time-batched (T, J, 4, 4)
Tt = rigid_4x4(ref_quat_to_matrix(torch.randn(T, J, 4, generator=g, dtype=DT)), torch.randn(T, J, 3, generator=g, dtype=DT))
out_t = linear_blend_skinning(verts, weights, Tt)
assert out_t.shape == (T, V, 3)
assert is_close(out_t, torch.stack([lbs_loop(verts, weights, Tt[k]) for k in range(T)]), atol=1e-12)
print("✅ linear_blend_skinning (single frame, (J,3,4), time-batched)")
'''),

    # ------------------------------------------------------------------ 5. B-splines
    md(r'''
---
# 5. B-splines (representing motion of arbitrary length with a fixed number K of control points)

## 5.1 Matrix form of the uniform cubic B-spline

**Notation.** $K\ge4$ control points stacked as rows of $C\in\mathbb R^{K\times D}$ ($D$ = dimension of the trajectory, e.g. 3 for a point, more for poses). They define $K-3$ cubic segments. Global parameter $t\in[0,1]$ → spline parameter $s=t(K-3)\in[0,K-3]$, segment index $i=\mathrm{clamp}(\lfloor s\rfloor,0,K-4)$ (at $t=1$ it falls on the last segment with $u=1$), local parameter $u=s-i\in[0,1]$:
$$p(u)=\underbrace{\begin{bmatrix}u^3&u^2&u&1\end{bmatrix}}_{\mathbf u^\top}\,\underbrace{\frac16\begin{bmatrix}-1&3&-3&1\\3&-6&3&0\\-3&0&3&0\\1&4&1&0\end{bmatrix}}_{M}\begin{bmatrix}C_i\\C_{i+1}\\C_{i+2}\\C_{i+3}\end{bmatrix}=\sum_{k=0}^{3}b_k(u)\,C_{i+k}.$$
Column $k$ of $M$ holds the polynomial coefficients of the blending function $b_k$:
$$b_0=\tfrac16(1-u)^3,\quad b_1=\tfrac16(3u^3-6u^2+4),\quad b_2=\tfrac16(-3u^3+3u^2+3u+1),\quad b_3=\tfrac16u^3 .$$

**Where $M$ comes from (derivation).** We want piecewise cubics such that (a) each control point's weight is one fixed function shifted by one segment per index (uniformity), (b) the curve is $C^2$ at segment joints for **any** $C$, and (c) the weights sum to 1. Uniformity means the weight of control point $C_{i+k}$ on segment $i$ is the piece $b_k$ of one function $N$ that spans the 4 segments $b_3,b_2,b_1,b_0$ in that order. $C^2$ for arbitrary $C$ then requires each consecutive pair of pieces to match in value, first and second derivative at the joints, $b_{k}^{(r)}(1)=b_{k-1}^{(r)}(0)$ for $r=0,1,2$, and $N$ must vanish with $C^2$ contact at both ends: $b_3^{(r)}(0)=0$, $b_0^{(r)}(1)=0$.
1. $b_3(0)=b_3'(0)=b_3''(0)=0$ ⟹ $b_3=\alpha u^3$; symmetry of $N$ gives $b_0(u)=b_3(1-u)=\alpha(1-u)^3$.
2. Matching $b_2$ to $b_3$ at the joint: $b_2(0)=\alpha$, $b_2'(0)=3\alpha$, $b_2''(0)=6\alpha$ ⟹ $b_2=\alpha+3\alpha u+3\alpha u^2+\beta u^3$; symmetry gives $b_1(u)=b_2(1-u)$.
3. $C^2$ between $b_2$ and $b_1$ at the middle joint, $b_2''(1)=b_1''(0)=b_2''(1)$ is automatic, while the first-derivative condition $b_2'(1)=b_1'(0)=-b_2'(1)$ forces $b_2'(1)=0$: $3\alpha+6\alpha+3\beta=0$ ⟹ $\beta=-3\alpha$.
4. Partition of unity at $u=0$: $b_0(0)+b_1(0)+b_2(0)+b_3(0)=\alpha+b_2(1)+\alpha+0=\alpha+(\alpha+3\alpha+3\alpha-3\alpha)+\alpha=6\alpha=1$ ⟹ $\alpha=\frac16$.

This gives exactly the four functions above; the next cell checks every condition numerically, and the tests after the exercise compare the result with `scipy.interpolate.BSpline`. ($N$ is the cardinal cubic B-spline, the 4-fold convolution of the unit box function.)

**Derivative.** By the chain rule $\frac{dp}{dt}=\frac{dp}{du}\frac{du}{ds}\frac{ds}{dt}$ with $du/ds=1$ and $ds/dt=K-3$ (do not forget this factor):
$$\frac{dp}{dt}=(K-3)\begin{bmatrix}3u^2&2u&1&0\end{bmatrix}M\,[C_i;\dots;C_{i+3}].$$

**Properties** (each follows from the $b_k$):
- **Partition of unity**: $\sum_kb_k(u)=1$ for all $u$ (sum the columns of $M$: $(0,0,0,6)/6$). Hence **affine invariance**: transforming the control points by $x\mapsto Ax+c$ transforms the curve the same way.
- **Non-negativity** on $[0,1]$, so $p(u)$ is a convex combination and lies in the convex hull of $C_i..C_{i+3}$.
- **$C^2$ continuity** across segments (by construction).
- **Local support**: $C_k$ affects only the (at most) 4 segments $k-3..k$.
- **No interpolation**: at a joint $p=\frac16(C_i+4C_{i+1}+C_{i+2})$, generally not equal to any control point (for this uniform, non-clamped spline).
- **Linear precision**: control points $C_k=\alpha+\beta k$ give $p=\alpha+\beta(s+1)$, a straight line traversed at constant speed (used in §5.3).

Vectorization: `seg (T,)` → `idx = seg[:,None] + arange(4)` → `C[idx] (T,4,D)` → `einsum('tk,tkd->td', U@M, C[idx])`.
'''),
    code(r'''
M_BSPLINE = torch.tensor([[-1, 3, -3, 1],
                          [3, -6, 3, 0],
                          [-3, 0, 3, 0],
                          [1, 4, 1, 0]], dtype=DT) / 6

# worked check of the derivation: b_k(u) = [u^3, u^2, u, 1] @ M[:, k]
_b = lambda u, r=0: (torch.stack([u ** 3, u ** 2, u, torch.ones_like(u)], -1) if r == 0 else
                     torch.stack([3 * u ** 2, 2 * u, torch.ones_like(u), torch.zeros_like(u)], -1) if r == 1 else
                     torch.stack([6 * u, 2 * torch.ones_like(u), torch.zeros_like(u), torch.zeros_like(u)], -1)) @ M_BSPLINE
_z, _o = torch.tensor([0.0], dtype=DT), torch.tensor([1.0], dtype=DT)
for _r in range(3):                                           # C^2 joints b_k(1) = b_{k-1}(0), zero ends
    assert is_close(_b(_o, _r)[0, 1:], _b(_z, _r)[0, :-1], atol=1e-15)
    assert abs(_b(_z, _r)[0, 3].item()) < 1e-15 and abs(_b(_o, _r)[0, 0].item()) < 1e-15
_u = torch.linspace(0, 1, 11, dtype=DT)
assert is_close(_b(_u).sum(-1), torch.ones(11, dtype=DT)) and (_b(_u) >= 0).all()   # partition of unity, >= 0
assert is_close(_b(_u) @ torch.arange(4, dtype=DT), _u + 1)                          # linear precision
print("weights at a joint (u=0):", (6 * _b(_z)[0]).tolist(), "/ 6")
'''),
    ex(r'''
def uniform_bspline_eval(C, t, derivative=False):
    """Uniform cubic B-spline in matrix form.
    C: (K, D) control points, K >= 4; t: (T,) in [0, 1] -> (T, D).
    s = t * (K - 3); seg = clamp(floor(s), 0, K - 4); u = s - seg.
    derivative=True returns dp/dt (remember ds/dt = K - 3). Use M_BSPLINE (cast to C.dtype).
    """
    # TODO
    raise NotImplementedError
''', r'''
def _segment_and_u(t, K):
    s = t * (K - 3)
    seg = s.floor().clamp(0, K - 4).long()                      # t = 1 -> last segment, u = 1
    return seg, s - seg.to(s.dtype)

def uniform_bspline_eval(C, t, derivative=False):
    """C: (K, D), t: (T,) -> (T, D)."""
    K = C.shape[0]
    M = M_BSPLINE.to(C.dtype)
    seg, u = _segment_and_u(t.to(C.dtype), K)
    if derivative:
        U = torch.stack([3 * u ** 2, 2 * u, torch.ones_like(u), torch.zeros_like(u)], -1) * (K - 3)
    else:
        U = torch.stack([u ** 3, u ** 2, u, torch.ones_like(u)], -1)      # (T, 4)
    W = U @ M                                                           # (T, 4) basis weights
    idx = seg[:, None] + torch.arange(4, device=C.device)               # (T, 4)
    return torch.einsum("tk,tkd->td", W, C[idx])
'''),
    code(r'''
# tests vs scipy: uniform knots tau_i = i - 3 (i = 0..K+3) on the parameter s = t (K - 3)
g = torch.Generator().manual_seed(5)
K, D = 9, 3
C = torch.randn(K, D, generator=g, dtype=DT)
t = torch.linspace(0, 1, 101, dtype=DT)
spl = BSpline(np.arange(-3, K + 1, dtype=float), C.numpy(), 3)
s = t.numpy() * (K - 3)
assert is_close(uniform_bspline_eval(C, t), spl(s), atol=1e-12)
assert is_close(uniform_bspline_eval(C, t, derivative=True), spl.derivative()(s) * (K - 3), atol=1e-10)

# partition of unity: constant control points -> constant curve, zero velocity
Cc = torch.ones(K, D, dtype=DT) * torch.tensor([1.0, -2.0, 3.0], dtype=DT)
assert is_close(uniform_bspline_eval(Cc, t), Cc[:1].expand(101, D))
assert is_close(uniform_bspline_eval(Cc, t, derivative=True), torch.zeros(101, D, dtype=DT), atol=1e-12)

# derivative vs finite differences
h = 1e-6; tm = torch.tensor([0.13, 0.5, 0.77], dtype=DT)
fd = (uniform_bspline_eval(C, tm + h) - uniform_bspline_eval(C, tm - h)) / (2 * h)
assert is_close(fd, uniform_bspline_eval(C, tm, derivative=True), atol=1e-6)
print("✅ uniform_bspline_eval (value + derivative) == scipy")
'''),
    md(r'''
## 5.2 Cox–de Boor (arbitrary degree, arbitrary knot vector)

**Notation.** Knot vector $\tau_0\le\tau_1\le\dots\le\tau_{m-1}$ ($m$ knots, repeats allowed), degree $p\ge0$, basis functions $N_{i,p}(t)$.
$$N_{i,0}(t)=\mathbb 1[\tau_i\le t<\tau_{i+1}],\qquad N_{i,p}(t)=\frac{t-\tau_i}{\tau_{i+p}-\tau_i}N_{i,p-1}(t)+\frac{\tau_{i+p+1}-t}{\tau_{i+p+1}-\tau_{i+1}}N_{i+1,p-1}(t)$$

**How to read the recursion.** On its support, $N_{i,p}$ blends two degree-$(p-1)$ functions with weights that are linear in $t$: the first factor rises from 0 at $\tau_i$ to 1 at $\tau_{i+p}$, the second falls from 1 at $\tau_{i+1}$ to 0 at $\tau_{i+p+1}$. So each level raises the polynomial degree by one and widens the support by one knot interval. By induction on $p$:
1. **Local support**: $N_{i,p}(t)=0$ outside $[\tau_i,\tau_{i+p+1})$, since both terms vanish there.
2. **Non-negativity**: on the support both linear factors are in $[0,1]$ and the lower-degree functions are $\ge0$.
3. **Partition of unity**: $\sum_iN_{i,p}(t)=1$ for $t$ in the "full" domain $[\tau_p,\tau_{m-p-1})$. Induction step: collect the coefficient of each $N_{i,p-1}$ in $\sum_iN_{i,p}$; it gets $\frac{t-\tau_i}{\tau_{i+p}-\tau_i}$ from $N_{i,p}$ and $\frac{\tau_{i+p}-t}{\tau_{i+p}-\tau_i}$ from $N_{i-1,p}$, which sum to 1. So $\sum_iN_{i,p}=\sum_iN_{i,p-1}=\dots=1$. Outside the full domain some contributing functions are missing and the sum is $<1$; clamped knots make the full domain equal to $[\tau_0,\tau_{m-1}]$.
4. Inside a knot interval each $N_{i,p}$ is a polynomial of degree $p$; at a knot of multiplicity $\mu$ it is $C^{p-\mu}$.

The uniform cubic of §5.1 is the special case $p=3$, $\tau_i=i-3$: then $N_{i,3}(s)$ restricted to segment $s\in[i',i'+1)$ is exactly $b_{i-i'}(s-i')$.

Implementation notes:
- **Counting**: $N_{i,p}$ needs knots $\tau_i..\tau_{i+p+1}$, so $i\le m-p-2$: `m` knots → `m-p-1` basis functions at degree p. Vectorization: slice along the i dimension (`knots[:-p-1]`, `knots[p:-1]`, ...) and loop only over p. Cost $O(T\,m\,p)$.
- **0/0 := 0**. With repeated knots, $\tau_{i+p}=\tau_i$ makes the first denominator 0. But then the support $[\tau_i,\tau_{i+p})$ of $N_{i,p-1}$ is empty, so $N_{i,p-1}\equiv0$: the term is "something $\times\,0$" and the correct value is 0. The convention just encodes this (and must be implemented with a safe division so no NaN appears).
- **Right endpoint**: the half-open intervals make everything 0 at $t=\tau_{m-1}$; assign it to the last non-empty interval (equivalently: take the limit from the left).
- **Clamped** knot vector (first and last knots each repeated p+1 times) → the curve interpolates the first and last control points. Representations that map a "variable-length sequence → fixed K control points" commonly use clamped knots so that the first and last frames are represented exactly.
'''),
    ex(r'''
def bspline_basis(t, knots, degree):
    """Cox-de Boor recursion, vectorized over t and basis index.
    t: (T,), knots: (m,) non-decreasing, degree p >= 0 -> (T, m - p - 1) with N[:, i] = N_{i,p}(t).
    Conventions: 0/0 := 0; t == knots[-1] belongs to the last non-empty knot interval.
    """
    # TODO
    raise NotImplementedError
''', r'''
def _safe_div(num, den):
    ok = den > 0
    return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))

def bspline_basis(t, knots, degree):
    """t: (T,), knots: (m,) -> (T, m - degree - 1)."""
    t = t[:, None]                                                  # (T, 1)
    m = knots.shape[0]
    N = ((t >= knots[:-1]) & (t < knots[1:])).to(knots.dtype)      # (T, m-1) degree 0
    nonempty = torch.nonzero(knots[1:] > knots[:-1]).flatten()
    last = int(nonempty[-1])
    at_end = t == knots[-1]                                         # (T, 1)
    onehot = (torch.arange(m - 1, device=knots.device) == last).to(knots.dtype)
    N = torch.where(at_end, onehot, N)
    for p in range(1, degree + 1):
        left = _safe_div(t - knots[:-p - 1], knots[p:-1] - knots[:-p - 1]) * N[:, :-1]
        right = _safe_div(knots[p + 1:] - t, knots[p + 1:] - knots[1:-p]) * N[:, 1:]
        N = left + right                                            # (T, m-p-1)
    return N
'''),
    code(r'''
# tests vs scipy: evaluate the spline with identity coefficients to get every basis function
def scipy_basis(x, knots, k):
    n = len(knots) - k - 1
    return BSpline(knots, np.eye(n), k)(x)

x = torch.linspace(0, 1, 57, dtype=DT)                         # includes both endpoints
cases = [
    (torch.tensor([0, 0, 0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1], dtype=DT), 3),    # clamped cubic
    (torch.tensor([0, 0, 0, 0.1, 0.45, 0.5, 0.9, 1, 1, 1], dtype=DT), 2),      # clamped quadratic, non-uniform
    (torch.tensor([0, 0, 0, 0, 0.3, 0.3, 0.7, 1, 1, 1, 1], dtype=DT), 3),      # repeated interior knot (0/0)
    (torch.tensor([0, 0, 0.5, 1, 1], dtype=DT), 1),                            # linear "hat" functions
]
for knots, p in cases:
    Nb = bspline_basis(x, knots, p)
    assert Nb.shape == (57, len(knots) - p - 1)
    assert is_close(Nb, scipy_basis(x.numpy(), knots.numpy(), p), atol=1e-12), (knots, p)
    assert is_close(Nb.sum(1), torch.ones(57, dtype=DT))          # partition of unity
    assert torch.isfinite(Nb).all()

# clamped -> interpolates the end control points
knots, p = cases[0]
Nb = bspline_basis(torch.tensor([0.0, 1.0], dtype=DT), knots, p)
assert is_close(Nb[0, 0], torch.tensor(1.0, dtype=DT)) and is_close(Nb[1, -1], torch.tensor(1.0, dtype=DT))
print("✅ bspline_basis (Cox-de Boor) == scipy")
'''),
    md(r'''
## 5.3 Closed-form least-squares fitting with Laplacian regularization (a common motion-fitting solver)

**Notation.** A trajectory of $T$ samples $X\in\mathbb R^{T\times D}$ at timestamps $t_k=k/(T-1)$, $k=0..T-1$; unknown control points $C\in\mathbb R^{K\times D}$; regularisation weight $\lambda\ge0$.
- $B\in\mathbb R^{T\times K}$: basis matrix; row $k$ holds the 4 nonzero weights $b_0..b_3$ at $t_k$, scattered into columns $i..i+3$ of its segment. Then `B @ C` equals `uniform_bspline_eval(C, t)` of 5.1.
- $L\in\mathbb R^{(K-2)\times K}$: second difference (discrete Laplacian), row $r$ is $[1,-2,1]$ at columns $r,r+1,r+2$, so $(LC)_r=C_r-2C_{r+1}+C_{r+2}$ is the control points' discrete "acceleration".

**Objective and normal equations (derivation).**
$$J(C)=\|BC-X\|_F^2+\lambda\|LC\|_F^2 .$$
1. $J$ separates over the $D$ columns of $C$, so think of one column $c\in\mathbb R^K$ with data $x\in\mathbb R^T$: $J=(Bc-x)^\top(Bc-x)+\lambda\,c^\top L^\top Lc$.
2. Gradient: $\nabla_cJ=2B^\top(Bc-x)+2\lambda L^\top Lc$.
3. Hessian: $2(B^\top B+\lambda L^\top L)$, positive semi-definite, so $J$ is **convex** and every stationary point is a global minimum.
4. Setting the gradient to 0 and stacking the $D$ columns:
$$(B^\top B+\lambda L^\top L)\,C=B^\top X .$$
5. The solution is **unique** iff $A=B^\top B+\lambda L^\top L$ is positive definite, i.e. iff $c^\top Ac=\|Bc\|^2+\lambda\|Lc\|^2>0$ for every $c\ne0$, i.e. iff no nonzero $c$ has both $Bc=0$ and ($\lambda=0$ or $Lc=0$).

Solve with `torch.linalg.solve` (or Cholesky, since $A$ is SPD): $O(K^3)$ per solve plus $O(TK)$ to form $A$ and $B^\top X$ (each row of $B$ has 4 nonzeros, so $O(T)$ with sparsity). Do **not** form the explicit inverse: it costs more flops than one factorisation and is less accurate.

**When is the system well posed? (conditioning)**
- $\lambda=0$: need $B$ to have full column rank $K$. When $T<K$, $\mathrm{rank}(B)\le T<K$ → infinitely many solutions. Even with $T\ge K$, if some control point's support contains no sample (Schoenberg–Whitney condition violated), its column of $B$ is 0 and the system is singular; with only barely enough samples it is ill-conditioned.
- $\lambda>0$: by step 5, $A$ is singular only if some $c\ne0$ has $Lc=0$ and $Bc=0$. $Lc=0$ means $c_k=\alpha+\beta k$ (affine in the index), and by linear precision (§5.1) $B c$ samples the line $\alpha+\beta(s+1)$ at the times $s_k=t_k(K-3)$. A line vanishing at two distinct times is identically zero. Hence **with $\lambda>0$ and at least 2 distinct sample times, $A$ is SPD and the solution is unique**, for any $T$ (even $T<K$).
- The null space of $L$ (straight-line motion at constant speed) is **not penalised**: the regulariser biases toward linear motion, not toward standing still.
- Noisy data: $\lambda$ is a bias–variance knob that suppresses high-frequency jitter (the jitter in 4D generation). Increasing $\lambda$ can only decrease $\|LC\|$ and increase the data residual (the test below checks both monotonicities).
- Benefit: the output is always `(K,D)`, independent of T → gives a generative model a **compact fixed-length representation**, and it is differentiable (gradients can flow through the solve, $\partial C=A^{-1}(B^\top\partial X)$).

### 🗣️ How to say it in the interview
> "I'll build the T×K basis matrix by scattering the four cubic weights per sample, then it's ridge-style least squares with a second-difference penalty on the control points. The normal equations are K×K and SPD once λ>0 and there are at least two distinct sample times, so I call `linalg.solve` (or Cholesky) — never an explicit inverse. The nice property is that any sequence length maps to the same K control points, and the solve is differentiable, so it can sit inside a training pipeline."
'''),
    ex(r'''
def uniform_bspline_basis_matrix(t, K):
    """t: (T,) in [0,1], K >= 4 -> B: (T, K) such that B @ C == uniform_bspline_eval(C, t)."""
    # TODO
    raise NotImplementedError

def second_difference_matrix(K, dtype=torch.float64):
    """-> L: (K-2, K), row r has [1, -2, 1] at columns r, r+1, r+2."""
    # TODO
    raise NotImplementedError

def fit_bspline(X, K, lam=0.0, t=None):
    """Least-squares fit of control points with Laplacian regularization (closed form).
    X: (T, D) samples; t: (T,) times in [0,1] (default linspace(0, 1, T)) -> C: (K, D)
    solving (B^T B + lam L^T L) C = B^T X with torch.linalg.solve.
    """
    # TODO
    raise NotImplementedError
''', r'''
def uniform_bspline_basis_matrix(t, K):
    """t: (T,) -> B: (T, K)."""
    t = t.to(DT) if not t.is_floating_point() else t
    seg, u = _segment_and_u(t, K)
    U = torch.stack([u ** 3, u ** 2, u, torch.ones_like(u)], -1)
    W = U @ M_BSPLINE.to(t.dtype)                                    # (T, 4)
    idx = seg[:, None] + torch.arange(4, device=t.device)             # (T, 4), distinct per row
    return torch.zeros(t.shape[0], K, dtype=t.dtype, device=t.device).scatter(1, idx, W)

def second_difference_matrix(K, dtype=torch.float64):
    """-> (K-2, K)."""
    L = torch.zeros(K - 2, K, dtype=dtype)
    r = torch.arange(K - 2)
    L[r, r] = 1.0
    L[r, r + 1] = -2.0
    L[r, r + 2] = 1.0
    return L

def fit_bspline(X, K, lam=0.0, t=None):
    """X: (T, D) -> C: (K, D)."""
    T = X.shape[0]
    if t is None:
        t = torch.linspace(0, 1, T, dtype=X.dtype, device=X.device)
    B = uniform_bspline_basis_matrix(t, K)                            # (T, K)
    L = second_difference_matrix(K, X.dtype).to(X.device)
    A = B.T @ B + lam * (L.T @ L)                                     # (K, K) SPD if lam > 0
    return torch.linalg.solve(A, B.T @ X)
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(6)
K, D = 8, 3
C_true = torch.randn(K, D, generator=g, dtype=DT)
tt = torch.rand(40, generator=g, dtype=DT)
assert is_close(uniform_bspline_basis_matrix(tt, K) @ C_true, ref_bspline_eval(C_true, tt), atol=1e-12)
assert is_close(uniform_bspline_basis_matrix(tt, K).sum(1), torch.ones(40, dtype=DT))
assert same_values(second_difference_matrix(5)[1], torch.tensor([0., 1, -2, 1, 0], dtype=DT))

# exact recovery with lam = 0 for any T >= K (data is itself a spline)
for T in [K, K + 3, 50, 333]:
    X = ref_bspline_eval(C_true, torch.linspace(0, 1, T, dtype=DT))
    C_fit = fit_bspline(X, K, lam=0.0)
    assert C_fit.shape == (K, D)
    assert is_close(C_fit, C_true, atol=1e-8), T

# T < K: B^T B is rank-deficient; the regularizer makes the system well-posed
X_short = ref_bspline_eval(C_true, torch.linspace(0, 1, 5, dtype=DT))
B_short = uniform_bspline_basis_matrix(torch.linspace(0, 1, 5, dtype=DT), K)
L = second_difference_matrix(K)
assert torch.linalg.matrix_rank(B_short.T @ B_short) < K
assert torch.linalg.matrix_rank(B_short.T @ B_short + 1e-3 * L.T @ L) == K
assert torch.isfinite(fit_bspline(X_short, K, lam=1e-3)).all()

# noisy data: larger lam -> smoother control points (||LC|| decreases) and larger data residual
T = 120
tt = torch.linspace(0, 1, T, dtype=DT)
X_clean = torch.stack([torch.sin(2 * math.pi * tt), torch.cos(3 * tt), tt ** 2], -1)
X_noisy = X_clean + 0.05 * torch.randn(T, 3, generator=g, dtype=DT)
B = uniform_bspline_basis_matrix(tt, 16)
L = second_difference_matrix(16)
rough, resid = [], []
for lam in [0.0, 1e-3, 1e-2, 1e-1, 1.0]:
    Cl = fit_bspline(X_noisy, 16, lam)
    rough.append((L @ Cl).norm().item()); resid.append((B @ Cl - X_noisy).norm().item())
assert all(r1 >= r2 - 1e-12 for r1, r2 in zip(rough, rough[1:])), rough
assert all(e1 <= e2 + 1e-12 for e1, e2 in zip(resid, resid[1:])), resid
print("||L C|| vs lam:", [f"{r:.3f}" for r in rough])

# conditioning: condition number of the normal matrix with / without the regularizer (T just above K)
Bk = uniform_bspline_basis_matrix(torch.linspace(0, 1, 17, dtype=DT), 16)
print("cond(B^T B)            =", f"{torch.linalg.cond(Bk.T @ Bk).item():.2e}")
print("cond(B^T B + 1e-2 L^TL) =", f"{torch.linalg.cond(Bk.T @ Bk + 1e-2 * L.T @ L).item():.2e}")

# differentiable: gradients flow from the fitted control points back to the data
Xg = X_noisy.clone().requires_grad_()
fit_bspline(Xg, 16, 1e-2).pow(2).sum().backward()
assert torch.isfinite(Xg.grad).all() and Xg.grad.abs().sum() > 0
print("✅ basis matrix, second-difference matrix, fit_bspline (exact recovery, smoothing, T < K)")
'''),
    md(r'''
### Follow-up (changing constraint): a batch contains S sequences of **different lengths**
Each motion clip in the dataset has a different number of frames; pad to `X_pad (S, Tmax, D)` + `lengths (S,)`. Requirement: one batched solve that returns `(S, K, D)`.

Key point: each sequence's timestamps are $t=k/(T_s-1)$ (normalized per sequence), and padded positions get mask weight 0:
$$(B_s^\top W_s B_s+\lambda L^\top L)\,C_s=B_s^\top W_s X_s,\quad W_s=\mathrm{diag}(\text{mask}_s)$$
Why this is the same problem: $B_s^\top W_sB_s=\sum_k\text{mask}_{s,k}\,\mathbf b_k\mathbf b_k^\top$ (with $\mathbf b_k^\top$ the rows of $B_s$), so a 0 in the mask deletes row $k$ from the least-squares problem exactly, and the per-sequence normal equations of 5.3 are recovered. The batched `torch.linalg.solve` takes `(S,K,K)` directly. Note that `X` at padded positions may be garbage (even NaN), and $0\cdot\text{NaN}=\text{NaN}$, so multiplying by the mask is not enough → first `where(mask, X, 0)`.
'''),
    ex(r'''
def fit_bspline_padded(X_pad, lengths, K, lam=1e-3):
    """Batched fit for variable-length sequences.
    X_pad: (S, Tmax, D) (entries beyond lengths[s] are padding and may contain garbage/NaN),
    lengths: (S,) long with 2 <= lengths[s] <= Tmax. Sequence s uses times t_k = k / (lengths[s] - 1).
    Returns C: (S, K, D); C[s] must equal fit_bspline(X_pad[s, :lengths[s]], K, lam).
    """
    # TODO
    raise NotImplementedError
''', r'''
def fit_bspline_padded(X_pad, lengths, K, lam=1e-3):
    """(S, Tmax, D), (S,) -> (S, K, D)."""
    S, Tmax, D = X_pad.shape
    k = torch.arange(Tmax, device=X_pad.device)
    mask = k[None, :] < lengths[:, None]                                   # (S, Tmax)
    t = (k[None, :].to(X_pad.dtype) / (lengths[:, None] - 1).to(X_pad.dtype)).clamp(0, 1)
    B = uniform_bspline_basis_matrix(t.reshape(-1), K).reshape(S, Tmax, K)
    m = mask[..., None].to(X_pad.dtype)
    X = torch.where(mask[..., None], X_pad, torch.zeros_like(X_pad))     # kill NaN padding
    L = second_difference_matrix(K, X_pad.dtype).to(X_pad.device)
    A = B.mT @ (m * B) + lam * (L.T @ L)                                    # (S, K, K)
    rhs = B.mT @ (m * X)                                                    # (S, K, D)
    return torch.linalg.solve(A, rhs)
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(7)
lengths = torch.tensor([12, 40, 25, 9])
S, Tmax, D, K = 4, 40, 3, 8
X_pad = torch.full((S, Tmax, D), float("nan"), dtype=DT)
for s_, Ls in enumerate(lengths.tolist()):
    tt = torch.linspace(0, 1, Ls, dtype=DT)
    X_pad[s_, :Ls] = torch.stack([torch.sin(3 * tt + s_), tt * s_, torch.cos(tt)], -1) + 0.01 * torch.randn(Ls, 3, generator=g, dtype=DT)
C_b = fit_bspline_padded(X_pad, lengths, K, lam=1e-3)
assert C_b.shape == (S, K, D) and torch.isfinite(C_b).all()
for s_, Ls in enumerate(lengths.tolist()):
    assert is_close(C_b[s_], ref_fit_bspline(X_pad[s_, :Ls], K, 1e-3), atol=1e-10), s_
print("✅ fit_bspline_padded (variable-length batch, NaN padding safe)")
'''),

    # ------------------------------------------------------------------ 6. ODE / flows
    md(r'''
---
# 6. Flow / ODE integration (diffeomorphic flows, flow matching sampling)

**Notation.** State $x\in\mathbb R^D$ (in code a batch `(B, D)`), velocity field $v:\mathbb R^D\times\mathbb R\to\mathbb R^D$, ODE $\dot x=v(x,t)$, flow map $\phi_{t_0\to t_1}(x_0)=x(t_1)$ for the solution starting at $x(t_0)=x_0$.

**Why the flow map is invertible.** If $v$ is continuous in $t$ and Lipschitz in $x$ with constant $\mathrm{Lip}(v)$, the Picard–Lindelöf theorem gives a unique solution through every initial point. Uniqueness means two trajectories can never meet (if they met, the meeting point would have two solutions through it), so $\phi_{t_0\to t_1}$ is injective, and its inverse is $\phi_{t_1\to t_0}$, the backward integration. Grönwall's inequality gives $\|\phi(x)-\phi(y)\|\le e^{\mathrm{Lip}(v)|t_1-t_0|}\|x-y\|$, so both directions are Lipschitz (a bi-Lipschitz homeomorphism). If $v$ is also $C^1$ in $x$, $\phi$ is a $C^1$ **diffeomorphism**. This is exactly the object behind diffeomorphic point-cloud interpolation, Neural ODE / CNF, and flow matching sampling.

**Fixed-step integrators.** Step size $h=(t_1-t_0)/n$, $t_k=t_0+kh$:
- **Euler**: $x_{k+1}=x_k+h\,v(x_k,t_k)$. 1 evaluation of $v$ per step.
- **RK4**: $k_1=v(x,t)$, $k_2=v(x+\frac h2k_1,t+\frac h2)$, $k_3=v(x+\frac h2k_2,t+\frac h2)$, $k_4=v(x+hk_3,t+h)$, $x\leftarrow x+\frac h6(k_1+2k_2+2k_3+k_4)$. 4 evaluations per step.

**Error orders (local vs global).**
1. *Local error* of Euler: Taylor-expand the exact solution, $x(t+h)=x(t)+h\dot x(t)+\frac{h^2}2\ddot x(\xi)$. Euler keeps the first two terms, so one step from the exact state errs by $\frac{h^2}{2}\ddot x=O(h^2)$.
2. *Global error*: the $n=(t_1-t_0)/h$ local errors add up, each amplified by at most $e^{\mathrm{Lip}(v)(t_1-t_0)}$ on its way to $t_1$ (Grönwall). Total $\le n\cdot O(h^{p+1})\cdot e^{\mathrm{Lip}\,(t_1-t_0)}=O(h^p)$: a method with local error $O(h^{p+1})$ has global order $p$.
3. Euler: $p=1$. RK4 matches the Taylor series of the exact solution through the $h^4$ term (one checks this by expanding $k_1..k_4$; e.g. Hairer, Nørsett and Wanner, *Solving ODEs I*, §II.1), so its local error is $O(h^5)$ and $p=4$.

**Empirical convergence order**: if $e(h)\approx c\,h^p$ then $e(h)/e(h/2)\approx2^p$, so $p\approx\log_2\big(e(h)/e(h/2)\big)$. Halving $h$ should cut the error by about $2\times$ for Euler and $16\times$ for RK4. The test uses the linear time-varying ODE $\dot x=\cos(t)Ax$, with analytic solution $x(t)=\exp(A\sin t)\,x_0$. Check: $\frac{d}{dt}e^{A\sin t}=\cos t\,A\,e^{A\sin t}$, which is valid because all the matrices $A\sin t$ commute with each other (they are multiples of the same $A$); for a general time-varying matrix $A(t)$ this formula would be wrong.

**Round-trip**: integrate forward, then integrate from $t_1$ back to $t_0$ (negative step). Neither Euler nor RK4 is exactly reversible, so the round-trip error is the sum of two integration errors and decreases like $O(h^p)$ (the test checks the RK4 ratio $\approx2^4$). The diffeomorphism property is a continuous-time guarantee; the discrete Euler map $x\mapsto x+hv(x)$ is guaranteed invertible when $h\,\mathrm{Lip}(v)<1$ (then $x=y-hv(x)$ is a contraction in $x$, with a unique fixed point), and can fold space when $h\,\mathrm{Lip}(v)\gtrsim1$.
'''),
    code(r'''
class VelocityMLP(nn.Module):
    """Small time-dependent velocity field v(x, t): (B, D), float t -> (B, D)."""
    def __init__(self, dim=2, hidden=32, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(dim + 1, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, dim))
    def forward(self, x, t):
        tt = x.new_full((x.shape[0], 1), float(t))
        return self.net(torch.cat([x, tt], dim=-1))

vel_mlp = VelocityMLP(dim=2).double()
for p_ in vel_mlp.parameters():
    p_.requires_grad_(False)
'''),
    ex(r'''
def odeint_fixed(v, x0, t0, t1, n_steps, method="rk4"):
    """Integrate dx/dt = v(x, t) from t0 to t1 with n_steps fixed steps (t1 < t0 allowed: backward).
    v: callable (x, t_float) -> same shape as x; x0: tensor of any shape; method in {"euler", "rk4"}.
    Returns x(t1) (same shape as x0). Must be differentiable w.r.t. x0 and parameters of v.
    """
    # TODO
    raise NotImplementedError
''', r'''
def odeint_fixed(v, x0, t0, t1, n_steps, method="rk4"):
    """Fixed-step Euler / RK4."""
    h = (t1 - t0) / n_steps
    x = x0
    for i in range(n_steps):
        t = t0 + i * h
        if method == "euler":
            x = x + h * v(x, t)
        elif method == "rk4":
            k1 = v(x, t)
            k2 = v(x + 0.5 * h * k1, t + 0.5 * h)
            k3 = v(x + 0.5 * h * k2, t + 0.5 * h)
            k4 = v(x + h * k3, t + h)
            x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(method)
    return x
'''),
    code(r'''
# tests: empirical convergence order on dx/dt = cos(t) A x, exact x(t) = expm(A sin t) x0
A = torch.tensor([[-0.2, -1.0], [1.0, -0.1]], dtype=DT)
v_lin = lambda x, t: math.cos(t) * (x @ A.T)
x0 = torch.tensor([[1.0, 0.5], [-0.3, 2.0]], dtype=DT)
t1 = 2.0
x_exact = x0 @ torch.from_numpy(expm(A.numpy() * math.sin(t1))).T

def order(method, ns=(10, 20, 40, 80)):
    errs = [(odeint_fixed(v_lin, x0, 0.0, t1, n, method) - x_exact).norm().item() for n in ns]
    return errs, [math.log2(e1 / e2) for e1, e2 in zip(errs, errs[1:])]

e_eu, o_eu = order("euler"); e_rk, o_rk = order("rk4")
print("Euler errs", [f"{e:.1e}" for e in e_eu], "orders", [f"{o:.2f}" for o in o_eu])
print("RK4   errs", [f"{e:.1e}" for e in e_rk], "orders", [f"{o:.2f}" for o in o_rk])
assert abs(o_eu[-1] - 1) < 0.15 and abs(o_rk[-1] - 4) < 0.3

# round trip forward then backward with a nonlinear time-dependent MLP field
xs = torch.randn(64, 2, dtype=DT)
rt = []
for n in (20, 40):
    x1 = odeint_fixed(vel_mlp, xs, 0.0, 1.0, n)
    rt.append((odeint_fixed(vel_mlp, x1, 1.0, 0.0, n) - xs).abs().max().item())
print("round-trip error (n=20, 40):", [f"{e:.1e}" for e in rt])
assert rt[1] < 1e-7 and rt[0] / rt[1] > 8               # ~2^4 for RK4

# differentiable w.r.t. x0
xg = xs.clone().requires_grad_()
odeint_fixed(vel_mlp, xg, 0.0, 1.0, 10).sum().backward()
assert torch.isfinite(xg.grad).all()
print("✅ odeint_fixed (Euler O(h), RK4 O(h^4), invertible round trip)")
'''),
    md(r'''
## 6.2 Divergence: exact (autograd) vs Hutchinson

**Notation.** Jacobian $J(x,t)=\partial v/\partial x\in\mathbb R^{D\times D}$, $J_{ij}=\partial v_i/\partial x_j$. Divergence $\nabla\cdot v=\sum_i\partial v_i/\partial x_i=\mathrm{tr}\,J$. Reverse-mode autograd computes **vector–Jacobian products** (VJPs) $u^\top J$ for one $u$ at the cost of about one backward pass; it never forms $J$.

**Exact divergence with $D$ VJPs.** With $u=e_i$ (the $i$-th unit vector), $e_i^\top J$ is row $i$ of $J$, and its $i$-th entry is $J_{ii}$. Summing over $i=1..D$ gives $\mathrm{tr}\,J$. Cost: $D$ backward passes, i.e. $O(D)$ times the cost of evaluating $v$.

*Batch trick and its assumption.* For a batch $x^{(1)},\dots,x^{(B)}$, call grad on $\sum_bv_i(x^{(b)})$. Its derivative w.r.t. $x^{(b)}$ is $\partial v_i(x^{(b)})/\partial x^{(b)}$ **only if** $v(x^{(b')})$ does not depend on $x^{(b)}$ for $b'\neq b$. This holds for per-sample MLPs, and fails for BatchNorm in train mode or attention across the batch (then cross-sample terms leak into the result).

**Hutchinson's estimator.** Let $\epsilon\in\mathbb R^D$ be random, independent of $x$, with $\mathbb E[\epsilon\epsilon^\top]=I$ (e.g. Rademacher: i.i.d. $\pm1$ with probability $\frac12$; or standard Gaussian). Then $\epsilon^\top J\epsilon$ is an **unbiased** estimate of $\mathrm{tr}\,J$:
$$\mathbb E[\epsilon^\top J\epsilon]=\mathbb E\Big[\sum_{i,j}\epsilon_iJ_{ij}\epsilon_j\Big]=\sum_{i,j}J_{ij}\,\mathbb E[\epsilon_i\epsilon_j]=\sum_{i,j}J_{ij}\,\delta_{ij}=\mathrm{tr}\,J .$$
(Linearity of expectation; $J$ is fixed given $x$.) Computing it costs **one** VJP, $u=\epsilon$ gives $\epsilon^\top J$, then a dot product with $\epsilon$. Averaging $n$ independent $\epsilon$'s keeps it unbiased and divides the variance by $n$. FFJORD uses this to make the cost of a CNF's divergence $O(1)$ backward passes instead of $O(D)$.

**Variance (why Rademacher).** Split $\epsilon^\top J\epsilon=\sum_iJ_{ii}\epsilon_i^2+\sum_{i<j}(J_{ij}+J_{ji})\epsilon_i\epsilon_j$.
- Rademacher: $\epsilon_i^2=1$, so the first sum is exactly $\mathrm{tr}\,J$ with no randomness. The products $\epsilon_i\epsilon_j$ ($i<j$) have mean 0, variance 1 and are pairwise uncorrelated, so $\mathrm{Var}=\sum_{i<j}(J_{ij}+J_{ji})^2$. For a **diagonal** $J$ this is 0: the estimate is exact.
- Gaussian: $\mathrm{Var}=\sum_{i<j}(J_{ij}+J_{ji})^2+2\sum_iJ_{ii}^2$, larger by $2\sum_iJ_{ii}^2$ (because $\mathrm{Var}(\epsilon_i^2)=2$).
- For symmetric $J$ these are $2\sum_{i\ne j}J_{ij}^2$ (Rademacher) and $2\|J\|_F^2$ (Gaussian).

During training, `create_graph=True` is required (the divergence enters the loss and must itself be differentiated).

## 6.3 Instantaneous change of variables for the log-det

**Notation.** $\Phi(t)=\partial x(t)/\partial x_0\in\mathbb R^{D\times D}$, the Jacobian of the flow map; $\ell(t)=\log|\det\Phi(t)|$.

**Claim.**
$$\frac{d}{dt}\log\Big|\det\frac{\partial x(t)}{\partial x_0}\Big|=\nabla\!\cdot v(x(t),t),\qquad\text{so}\qquad \ell(t_1)=\int_{t_0}^{t_1}\nabla\!\cdot v(x(t),t)\,dt .$$
**Derivation.**
1. Differentiate $\dot x=v(x,t)$ with respect to $x_0$ (chain rule): $\dot\Phi=J(x(t),t)\,\Phi$, with $\Phi(t_0)=I$.
2. Jacobi's formula $\frac{d}{dt}\det\Phi=\det\Phi\cdot\mathrm{tr}(\Phi^{-1}\dot\Phi)$ gives $\frac{d}{dt}\det\Phi=\det\Phi\cdot\mathrm{tr}(\Phi^{-1}J\Phi)=\det\Phi\cdot\mathrm{tr}\,J$ (trace is invariant under similarity).
3. Divide by $\det\Phi$: $\frac{d}{dt}\log|\det\Phi|=\mathrm{tr}\,J=\nabla\cdot v$. Since $\det\Phi(t_0)=1$, $\det\Phi(t)=\exp(\int\nabla\cdot v)>0$ for all $t$: the flow never folds space (orientation is preserved).
4. Densities: if $x_0\sim p_0$, change of variables gives $\log p_{t}(x(t))=\log p_0(x_0)-\ell(t)$. This is the CNF likelihood.

Implementation: integrate the augmented state $(x,\ \ell)$ with $\dot\ell=\nabla\cdot v(x,t)$, $\ell(t_0)=0$. Because $\dot\ell$ does not depend on $\ell$, RK4 on the augmented system is just RK4 for $x$ plus a quadrature rule for $\ell$ along the computed trajectory.

Checks: for the linear field $v=Ax$, $\nabla\cdot v=\mathrm{tr}A$ is constant, so $\ell=\mathrm{tr}(A)\,(t_1-t_0)$, which RK4 integrates exactly; this agrees with Liouville's formula $\det e^{A\tau}=e^{\tau\,\mathrm{tr}A}$. For nonlinear fields, compare with $\log|\det|$ of the Jacobian of the **discrete** RK4 map: the two differ by the $O(h^4)$ discretisation error only.
'''),
    ex(r'''
def divergence_exact(v, x, t, create_graph=False):
    """x: (B, D) -> (B,) exact trace of dv/dx per sample, using D autograd passes.
    Works whether or not x already requires grad. Assumes samples are independent."""
    # TODO
    raise NotImplementedError

def divergence_hutchinson(v, x, t, n_samples=1, generator=None, create_graph=False):
    """x: (B, D) -> (B,) unbiased estimate mean_k eps_k^T (dv/dx) eps_k with Rademacher eps.
    Vectorize over samples: repeat x n_samples times, ONE forward and ONE backward pass."""
    # TODO
    raise NotImplementedError

def flow_with_logdet(v, x0, t0, t1, n_steps):
    """Integrate the augmented ODE d/dt [x, l] = [v(x,t), div v(x,t)] with RK4 (reuse odeint_fixed).
    x0: (B, D) -> (x1 (B, D), logdet (B,)) where logdet = log|det d x1 / d x0|."""
    # TODO
    raise NotImplementedError
''', r'''
def divergence_exact(v, x, t, create_graph=False):
    """x: (B, D) -> (B,)."""
    with torch.enable_grad():
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        out = v(x, t)
        div = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        for i in range(x.shape[1]):
            gi = torch.autograd.grad(out[:, i].sum(), x, create_graph=create_graph, retain_graph=True)[0]
            div = div + gi[:, i]
    return div

def divergence_hutchinson(v, x, t, n_samples=1, generator=None, create_graph=False):
    """x: (B, D) -> (B,)."""
    B, D = x.shape
    with torch.enable_grad():
        xr = x.repeat(n_samples, 1) if x.requires_grad else x.detach().repeat(n_samples, 1).requires_grad_(True)
        eps = torch.randint(0, 2, xr.shape, generator=generator).to(x.dtype) * 2 - 1   # Rademacher
        out = v(xr, t)
        vjp = torch.autograd.grad((out * eps).sum(), xr, create_graph=create_graph)[0]  # eps^T J
    est = (vjp * eps).sum(-1)                                          # (n_samples * B,)
    return est.reshape(n_samples, B).mean(0)

def flow_with_logdet(v, x0, t0, t1, n_steps):
    """-> x1 (B, D), logdet (B,)."""
    def aug(z, t):
        x = z[:, :-1]
        return torch.cat([v(x, t), divergence_exact(v, x, t)[:, None]], dim=-1)
    z0 = torch.cat([x0, torch.zeros_like(x0[:, :1])], dim=-1)
    z1 = odeint_fixed(aug, z0, t0, t1, n_steps, "rk4")
    return z1[:, :-1], z1[:, -1]
'''),
    code(r'''
# tests: divergence
A3 = torch.tensor([[0.5, 1.0, 0.0], [-2.0, -0.3, 0.4], [0.1, 0.2, 0.7]], dtype=DT)
v_lin3 = lambda x, t: x @ A3.T
x3 = torch.randn(10, 3, dtype=DT)
assert is_close(divergence_exact(v_lin3, x3, 0.0), torch.full((10,), A3.trace().item(), dtype=DT))

# Rademacher Hutchinson is EXACT for a diagonal Jacobian
Ad = torch.diag(torch.tensor([0.3, -1.2, 2.0], dtype=DT))
gen = torch.Generator().manual_seed(0)
assert is_close(divergence_hutchinson(lambda x, t: x @ Ad.T, x3, 0.0, 1, gen), torch.full((10,), Ad.trace().item(), dtype=DT))

# nonlinear field: exact == trace of autograd Jacobian; Hutchinson close with many samples
vel3 = VelocityMLP(dim=3, seed=1).double()
xq = torch.randn(5, 3, dtype=DT)
tr_ref = torch.stack([torch.autograd.functional.jacobian(lambda z: vel3(z[None], 0.3)[0], xq[i]).trace() for i in range(5)])
div_ex = divergence_exact(vel3, xq, 0.3)
assert is_close(div_ex, tr_ref, atol=1e-12)
div_h = divergence_hutchinson(vel3, xq, 0.3, n_samples=4000, generator=gen)
print("exact     ", [f"{d:.4f}" for d in div_ex.tolist()])
print("hutchinson", [f"{d:.4f}" for d in div_h.tolist()])
assert (div_h - div_ex).abs().max() < 0.05

# create_graph=True -> divergence is differentiable (needed when it is part of a loss)
xg = xq.clone().requires_grad_()
divergence_exact(vel3, xg, 0.3, create_graph=True).sum().backward()
assert xg.grad is not None and torch.isfinite(xg.grad).all()

# log-det: linear field -> trace(A) * T exactly, and x1 = expm(A T) x0
x1, ld = flow_with_logdet(v_lin3, x3, 0.0, 0.7, 20)
assert is_close(ld, torch.full((10,), 0.7 * A3.trace().item(), dtype=DT), atol=1e-12)
assert is_close(x1, x3 @ torch.from_numpy(expm(0.7 * A3.numpy())).T, atol=1e-6)

# nonlinear: compare with log|det| of the Jacobian of the discrete RK4 flow map
x_one = torch.randn(1, 2, dtype=DT)
_, ld_nl = flow_with_logdet(vel_mlp, x_one, 0.0, 1.0, 50)
Jmap = torch.autograd.functional.jacobian(lambda z: ref_rk4(vel_mlp, z[None], 0.0, 1.0, 50)[0], x_one[0])
ld_ref = torch.linalg.slogdet(Jmap).logabsdet
print(f"logdet via div integral = {ld_nl.item():.8f}   via Jacobian of flow map = {ld_ref.item():.8f}")
assert abs(ld_nl.item() - ld_ref.item()) < 1e-6
print("✅ divergence_exact, divergence_hutchinson, flow_with_logdet")
'''),
    code(r'''
# worked check: Hutchinson mean and variance by EXACT enumeration of all 2^3 Rademacher vectors
import itertools
_J = torch.tensor([[1.0, 2.0, 0.0], [-1.0, 0.5, 3.0], [0.5, 0.0, -2.0]], dtype=DT)   # not symmetric
_eps = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=3)), dtype=DT)        # (8, 3), each prob 1/8
_est = torch.einsum("ni,ij,nj->n", _eps, _J, _eps)                                     # eps^T J eps
_var_formula = sum((_J[i, j] + _J[j, i]) ** 2 for i in range(3) for j in range(i + 1, 3))
print(f"tr J = {_J.trace().item():.3f} | mean over all eps = {_est.mean().item():.3f}")
print(f"variance by enumeration = {_est.var(unbiased=False).item():.3f} | formula sum_(i<j) (J_ij+J_ji)^2 = {_var_formula.item():.3f}")
assert is_close(_est.mean(), _J.trace()) and is_close(_est.var(unbiased=False), _var_formula)
'''),

    # ------------------------------------------------------------------ 7. rendering
    md(r'''
---
# 7. Volume rendering and 2D Gaussian splatting

## 7.1 NeRF-style alpha compositing

**Continuous model.** A ray $r(t)=o+t\,\mathbf d$ passes through a medium with density $\sigma(t)\ge0$ (probability of hitting a particle per unit length) and emitted colour $c(t)$. The **transmittance** $T(t)$ is the probability that light travels from the ray start $t_0$ to $t$ unblocked. Over $[t,t+dt]$ it is blocked with probability $\sigma(t)\,dt$, so
$$T(t+dt)=T(t)\,(1-\sigma(t)\,dt)\ \Longrightarrow\ \frac{dT}{dt}=-\sigma(t)\,T(t),\quad T(t_0)=1\ \Longrightarrow\ T(t)=\exp\Big(-\int_{t_0}^{t}\sigma(s)\,ds\Big).$$
The ray terminates in $[t,t+dt]$ with probability $T(t)\sigma(t)\,dt$, so the expected colour is $C=\int T(t)\sigma(t)c(t)\,dt$.

**Discretisation (derivation of the quadrature).** Notation: each ray has $S$ samples at increasing depths $t_0<\dots<t_{S-1}$, interval lengths $\delta_i=t_{i+1}-t_i$ (the last one uses a very large value `far_delta`, meaning "the last sample extends to infinity"), densities $\sigma_i$, colours $c_i$, optical depths $\tau_i=\sigma_i\delta_i$. Assume $\sigma$ and $c$ are **constant on each interval** $[t_i,t_{i+1})$.
1. Inside interval $i$, the ODE has constant coefficient, so $T(t_i+s)=T_i\,e^{-\sigma_is}$ for $s\in[0,\delta_i]$, where $T_i=T(t_i)$.
2. Hence $T_{i+1}=T_ie^{-\tau_i}$, and unrolling from $T_0=1$: $T_i=\exp\big(-\sum_{j<i}\tau_j\big)=\prod_{j<i}(1-\alpha_j)$ with $\alpha_i=1-e^{-\tau_i}$.
3. The contribution of interval $i$: $\int_0^{\delta_i}T_ie^{-\sigma_is}\sigma_ic_i\,ds=c_iT_i\big(1-e^{-\sigma_i\delta_i}\big)=c_i\,T_i\alpha_i$.

So, **exactly** under the piecewise-constant assumption (not just as an approximation):
$$\alpha_i=1-e^{-\sigma_i\delta_i},\quad T_i=\prod_{j<i}(1-\alpha_j)=\exp\Big(-\sum_{j<i}\sigma_j\delta_j\Big),\quad w_i=T_i\alpha_i$$
$$\hat C=\sum_i w_ic_i,\quad \hat d=\sum_iw_it_i,\quad \text{acc}=\sum_iw_i=1-T_{S}$$
The last identity telescopes: $w_i=T_i(1-e^{-\tau_i})=T_i-T_{i+1}$, so $\sum_{i=0}^{S-1}w_i=T_0-T_S=1-T_S$, where $T_S=\exp(-\sum_{j=0}^{S-1}\tau_j)$ is the transmittance after the last interval. The weights are a probability distribution over "where the ray stops" (plus mass $T_S$ for "never stops"); $\hat d$ is the expected stopping depth using the start of each interval as its representative depth (a convention).

Implementation notes:
- **Exclusive** cumprod/cumsum: $T_0=1$ (the first sample is not occluded by itself). Take `cumsum(tau)`, shift right by one (prepend 0), then `exp(-·)`. Why this is more accurate than `torch.cumprod(1 - alpha)`: if $\alpha$ is computed first, $1-\alpha=e^{-\tau}$ is recovered by subtracting from 1, with absolute error $\approx\varepsilon_{\text{mach}}$, so for $e^{-\tau}\lesssim\varepsilon_{\text{mach}}$ (e.g. $\tau\gtrsim16$ in float32) the factor becomes 0 or pure rounding noise, and every later $T_i$ is wrong. Summing $\tau$ keeps the exact optical depth. It also does not need the `+1e-10` hack from the original NeRF code.
- `alpha = -torch.expm1(-tau)`: more accurate than `1-exp(-tau)` for small $\tau$. For $\tau\ll\varepsilon_{\text{mach}}$, `exp(-tau)` rounds to 1 and `1-exp(-tau)` returns exactly 0 (relative error 100%), whereas `expm1` returns $\approx-\tau$ to full relative precision.
- **Do not modify in place** tensors that need backprop (things like `T[:, 1:] = ...` trigger an autograd error or silently go wrong).
- Boundaries: $\sigma=0$ → fully transparent; $\sigma$ extremely large → $w$ becomes one-hot, $T$ is all 0 afterwards, and gradients remain finite.
'''),
    ex(r'''
def volume_render(sigma, rgb, t_vals, far_delta=1e10):
    """sigma: (R, S) >= 0, rgb: (R, S, 3), t_vals: (R, S) increasing sample depths.
    delta_i = t_{i+1} - t_i, last delta = far_delta.
    Returns color (R, 3), depth (R,), acc (R,), weights (R, S).
    Transmittance must be EXCLUSIVE (T_0 = 1); no in-place ops on tensors that need grad.
    """
    # TODO
    raise NotImplementedError
''', r'''
def volume_render(sigma, rgb, t_vals, far_delta=1e10):
    """-> color (R,3), depth (R,), acc (R,), weights (R,S)."""
    deltas = torch.cat([t_vals[:, 1:] - t_vals[:, :-1],
                        torch.full_like(t_vals[:, :1], far_delta)], dim=-1)     # (R, S)
    tau = sigma * deltas
    alpha = -torch.expm1(-tau)                                                 # 1 - exp(-tau)
    log_T = torch.cat([torch.zeros_like(tau[:, :1]), torch.cumsum(tau, -1)[:, :-1]], -1)  # exclusive
    weights = torch.exp(-log_T) * alpha
    color = (weights[..., None] * rgb).sum(1)
    depth = (weights * t_vals).sum(1)
    acc = weights.sum(1)
    return color, depth, acc, weights
'''),
    code(r'''
# tests
def volume_render_loop(sigma, rgb, t_vals, far_delta=1e10):
    R, S = sigma.shape
    color = torch.zeros(R, 3, dtype=sigma.dtype); depth = torch.zeros(R, dtype=sigma.dtype)
    acc = torch.zeros(R, dtype=sigma.dtype)
    for r in range(R):
        T = 1.0
        for s in range(S):
            delta = t_vals[r, s + 1] - t_vals[r, s] if s < S - 1 else far_delta
            a = 1 - math.exp(-sigma[r, s].item() * float(delta))
            w = T * a
            color[r] += w * rgb[r, s]; depth[r] += w * t_vals[r, s]; acc[r] += w
            T *= 1 - a
    return color, depth, acc

g = torch.Generator().manual_seed(8)
R, S = 6, 16
sigma = torch.rand(R, S, generator=g, dtype=DT) * 3
rgb = torch.rand(R, S, 3, generator=g, dtype=DT)
t_vals = torch.sort(torch.rand(R, S, generator=g, dtype=DT) * 4 + 1, dim=-1).values
c, d, a, w = volume_render(sigma, rgb, t_vals)
cl, dl, al = volume_render_loop(sigma, rgb, t_vals)
assert is_close(c, cl, atol=1e-12) and is_close(d, dl, atol=1e-12) and is_close(a, al, atol=1e-12)
# acc = 1 - T_final; with a huge last delta every ray is opaque unless sigma_last = 0
sig2 = sigma.clone(); sig2[:, -1] = 0
_, _, a2, _ = volume_render(sig2, rgb, t_vals)
deltas = t_vals[:, 1:] - t_vals[:, :-1]
assert is_close(a2, 1 - torch.exp(-(sig2[:, :-1] * deltas).sum(1)), atol=1e-12)

# gradcheck (float64, small problem)
sg = (torch.rand(2, 5, generator=g, dtype=DT) + 0.1).requires_grad_()
cg = torch.rand(2, 5, 3, generator=g, dtype=DT).requires_grad_()
tg = torch.sort(torch.rand(2, 5, generator=g, dtype=DT), -1).values
assert torch.autograd.gradcheck(lambda s_, c_: volume_render(s_, c_, tg, far_delta=1.0)[0], (sg, cg))

# edge cases: all-zero density -> transparent; one huge density -> one-hot weights
c0, d0, a0, w0 = volume_render(torch.zeros(R, S, dtype=DT), rgb, t_vals)
assert torch.all(c0 == 0) and torch.all(a0 == 0)
sh = torch.zeros(R, S, dtype=DT); sh[:, 4] = 1e6
sh.requires_grad_()
ch, dh, ah, wh = volume_render(sh, rgb, t_vals)
assert is_close(wh.detach(), F.one_hot(torch.full((R,), 4), S).to(DT))
assert is_close(ch.detach(), rgb[:, 4]) and is_close(ah.detach(), torch.ones(R, dtype=DT))
(ch.sum() + dh.sum()).backward()
assert torch.isfinite(sh.grad).all()
print("✅ volume_render (loop, gradcheck, edge cases)")
'''),
    code(r'''
# worked check: for piecewise-constant sigma and c, the alpha-compositing sum equals the integral
# C = int T(t) sigma(t) c(t) dt EXACTLY (here vs a fine midpoint rule on the continuous model)
_tk = torch.tensor([[0.0, 0.5, 1.2, 2.0]], dtype=DT)              # 4 samples; last interval has length 1.0
_sg = torch.tensor([[0.3, 2.0, 0.0, 5.0]], dtype=DT)
_cl = torch.tensor([[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0], [1.0, 1.0, 1.0]]], dtype=DT)
_C_sum = ref_volume_render(_sg, _cl, _tk, far_delta=1.0)[0][0]
_n = 400000
_ts = (torch.arange(_n, dtype=DT) + 0.5) * (3.0 / _n)              # midpoints on [0, 3]
_seg = torch.bucketize(_ts, _tk[0], right=True) - 1               # interval index of each t
_tau_cum = torch.cumsum(_sg[0][_seg], 0) * (3.0 / _n)             # int_0^t sigma, discretised
_integrand = torch.exp(-_tau_cum)[:, None] * _sg[0][_seg][:, None] * _cl[0][_seg]
_C_int = _integrand.sum(0) * (3.0 / _n)
print("quadrature:", [f"{v:.5f}" for v in _C_sum.tolist()], "| fine integral:", [f"{v:.5f}" for v in _C_int.tolist()])
assert is_close(_C_sum, _C_int, atol=1e-4)
'''),
    md(r'''
## 7.2 2D Gaussian splatting (the 2D version of 3DGS)

Each Gaussian: mean $\mu_n\in\mathbb R^2$ (pixel coordinates $(x,y)$), covariance $\Sigma_n=R(\theta_n)\,\mathrm{diag}(s_n^2)\,R(\theta_n)^\top$ (**parameterized by rotation + log-scale to guarantee SPD**; optimizing $\Sigma$ directly would lose positive definiteness), color $c_n$, opacity $o_n$, depth $z_n$.

At pixel $p$: $\alpha_n(p)=\min\big(0.99,\ o_n\exp(-\tfrac12(p-\mu_n)^\top\Sigma_n^{-1}(p-\mu_n))\big)$.

After sorting by depth **from near to far**, do front-to-back compositing: $C(p)=\sum_n c_n\alpha_n\prod_{m<n}(1-\alpha_m)$ (+ background $\times T_{\text{final}}$).

**Why the parameterisation is SPD.** $\Sigma=(RS)(RS)^\top$ with $S=\mathrm{diag}(s)$, $s=e^{\ell}>0$ with $\ell$ the stored log-scale. For $y\ne0$: $y^\top\Sigma y=\|S R^\top y\|^2>0$ because $R^\top$ and $S$ are invertible. Any $(\theta,\ell)\in\mathbb R\times\mathbb R^2$ is valid, so gradient steps can never leave the SPD cone.

**Mahalanobis distance without inversion.** $R$ is orthogonal, so $\Sigma^{-1}=(RS^2R^\top)^{-1}=RS^{-2}R^\top$ and
$$(p-\mu)^\top\Sigma^{-1}(p-\mu)=\big\|S^{-1}R^\top(p-\mu)\big\|^2=(l_0/s_0)^2+(l_1/s_1)^2,\qquad l=R^\top(p-\mu).$$
With $R=\begin{bmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{bmatrix}$: $l_0=\cos\theta\,d_0+\sin\theta\,d_1$, $l_1=-\sin\theta\,d_0+\cos\theta\,d_1$ for $d=p-\mu$. Interpretation: rotate the offset into the Gaussian's own axes, then measure it in units of the standard deviations.

The compositing is the same exclusive-transmittance sum as §7.1, with $\alpha_n(p)$ given directly instead of via $1-e^{-\sigma\delta}$.

Vectorization: small N, many pixels → tensor `(N, P)`; do the exclusive `cumprod` along N (after sorting). Real 3DGS is a tile-based CUDA rasterizer (each 16×16 tile only processes the Gaussians intersecting it, and stops early when $T<10^{-4}$).

**Note**: sorting (`argsort` by depth) is not differentiable; depth only determines the order, and no gradient flows to $z$.
'''),
    ex(r'''
def render_gaussians_2d(means, log_scales, thetas, colors, opacities, depths, H, W, bg=None):
    """means: (N, 2) in pixel coords (x, y); pixel (row i, col j) is at p = (j, i).
    log_scales: (N, 2); thetas: (N,) rotation angles; colors: (N, 3); opacities: (N,) in [0, 1];
    depths: (N,) smaller = closer. bg: (3,) or None (black).
    alpha_n(p) = clamp(opacity_n * exp(-0.5 maha), max=0.99); front-to-back compositing sorted by depth.
    Returns image (H, W, 3). Vectorized over pixels and Gaussians (no Python loops).
    """
    # TODO
    raise NotImplementedError
''', r'''
def render_gaussians_2d(means, log_scales, thetas, colors, opacities, depths, H, W, bg=None):
    """-> (H, W, 3)."""
    order = torch.argsort(depths)                                       # front to back
    means, log_scales, thetas = means[order], log_scales[order], thetas[order]
    colors, opacities = colors[order], opacities[order]
    ys, xs = torch.meshgrid(torch.arange(H, dtype=means.dtype), torch.arange(W, dtype=means.dtype), indexing="ij")
    p = torch.stack([xs, ys], -1).reshape(-1, 2)                        # (P, 2)
    d = p[None, :, :] - means[:, None, :]                               # (N, P, 2)
    c, s = torch.cos(thetas)[:, None], torch.sin(thetas)[:, None]       # (N, 1)
    l0 = c * d[..., 0] + s * d[..., 1]                                  # R^T d
    l1 = -s * d[..., 0] + c * d[..., 1]
    sc = torch.exp(log_scales)
    maha = (l0 / sc[:, :1]) ** 2 + (l1 / sc[:, 1:]) ** 2                # (N, P)
    alpha = (opacities[:, None] * torch.exp(-0.5 * maha)).clamp(max=0.99)
    one_minus = 1 - alpha
    T = torch.cat([torch.ones_like(alpha[:1]), torch.cumprod(one_minus, 0)[:-1]], 0)   # exclusive
    w = alpha * T                                                       # (N, P)
    img = w.T @ colors                                                  # (P, 3)
    if bg is not None:
        img = img + (T[-1] * one_minus[-1])[:, None] * bg
    return img.reshape(H, W, 3)
'''),
    code(r'''
# tests vs a per-pixel loop on a tiny image
def render_gaussians_loop(means, log_scales, thetas, colors, opacities, depths, H, W, bg=None):
    img = torch.zeros(H, W, 3, dtype=means.dtype)
    order = sorted(range(len(depths)), key=lambda n: depths[n].item())
    for i in range(H):
        for j in range(W):
            T = 1.0
            for n in order:
                c, s = math.cos(thetas[n]), math.sin(thetas[n])
                R = torch.tensor([[c, -s], [s, c]], dtype=means.dtype)
                Sig = R @ torch.diag(torch.exp(2 * log_scales[n])) @ R.T
                dv = torch.tensor([j, i], dtype=means.dtype) - means[n]
                a = min(0.99, (opacities[n] * torch.exp(-0.5 * dv @ torch.linalg.solve(Sig, dv))).item())
                img[i, j] += T * a * colors[n]
                T *= 1 - a
            if bg is not None:
                img[i, j] += T * bg
    return img

g = torch.Generator().manual_seed(9)
N, H, W = 5, 6, 7
args = (torch.rand(N, 2, generator=g, dtype=DT) * torch.tensor([W, H], dtype=DT),
        torch.randn(N, 2, generator=g, dtype=DT) * 0.3 + 0.3,
        torch.rand(N, generator=g, dtype=DT) * math.pi,
        torch.rand(N, 3, generator=g, dtype=DT),
        torch.rand(N, generator=g, dtype=DT),
        torch.randn(N, generator=g, dtype=DT))
bg = torch.tensor([0.1, 0.2, 0.3], dtype=DT)
img = render_gaussians_2d(*args, H, W, bg=bg)
assert img.shape == (H, W, 3)
assert is_close(img, render_gaussians_loop(*args, H, W, bg=bg), atol=1e-12)
assert is_close(render_gaussians_2d(*args, H, W), render_gaussians_loop(*args, H, W), atol=1e-12)

# input order does not matter (sorted internally)
perm = torch.randperm(N, generator=g)
assert is_close(render_gaussians_2d(*[a_[perm] for a_ in args], H, W), render_gaussians_2d(*args, H, W), atol=1e-12)

# single opaque Gaussian at a pixel center -> 0.99 * color there
one = (torch.tensor([[3.0, 2.0]], dtype=DT), torch.zeros(1, 2, dtype=DT), torch.zeros(1, dtype=DT),
       torch.tensor([[1.0, 0.5, 0.25]], dtype=DT), torch.ones(1, dtype=DT), torch.zeros(1, dtype=DT))
assert is_close(render_gaussians_2d(*one, H, W)[2, 3], 0.99 * one[3][0])
print("✅ render_gaussians_2d == loop")
'''),
    md(r'''
### Fitting a small image with Adam (the "overfit one image" sanity check)
Parameterization: `means` free, `log_scales` free, `thetas` free, `colors = sigmoid(raw)`, `opacities = sigmoid(raw)`, depths fixed (non-differentiable). The learning rate for means should be larger than for the other parameters (pixel units); this is the same reasoning as setting per-parameter-group learning rates in 3DGS.
'''),
    ex(r'''
def fit_gaussians_to_image(target, n_gaussians=40, steps=300, lr=0.05, seed=0):
    """target: (H, W, 3) in [0, 1] (float32). Optimize Gaussian params with Adam on MSE.
    Parametrization: colors = sigmoid(color_raw), opacities = sigmoid(opa_raw), depths fixed random.
    Use a larger learning rate for means (pixel units), e.g. 10 * lr.
    Returns (rendered_image (H, W, 3) detached, losses: list[float] of length `steps`).
    """
    # TODO
    raise NotImplementedError
''', r'''
def fit_gaussians_to_image(target, n_gaussians=40, steps=300, lr=0.05, seed=0):
    """-> (image, losses)."""
    g = torch.Generator().manual_seed(seed)
    H, W, _ = target.shape
    N = n_gaussians
    means = (torch.rand(N, 2, generator=g) * torch.tensor([W, H], dtype=torch.float32)).requires_grad_()
    log_scales = (torch.full((N, 2), math.log(min(H, W) / 8)) + 0.1 * torch.randn(N, 2, generator=g)).requires_grad_()
    thetas = (torch.rand(N, generator=g) * math.pi).requires_grad_()
    color_raw = (0.1 * torch.randn(N, 3, generator=g)).requires_grad_()
    opa_raw = torch.zeros(N).requires_grad_()
    depths = torch.rand(N, generator=g)
    opt = torch.optim.Adam([
        {"params": [means], "lr": 10 * lr},
        {"params": [log_scales, thetas, color_raw, opa_raw], "lr": lr},
    ])
    losses = []
    for _ in range(steps):
        img = render_gaussians_2d(means, log_scales, thetas, torch.sigmoid(color_raw),
                                  torch.sigmoid(opa_raw), depths, H, W)
        loss = F.mse_loss(img, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return img.detach(), losses
'''),
    code(r'''
# target: red disk + green square + blue blob on black, 24 x 24
H = W = 24
ys, xs = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
target = torch.zeros(H, W, 3)
target[..., 0] = (((xs - 7) ** 2 + (ys - 7) ** 2) < 25).float()
target[..., 1] = ((xs >= 13) & (xs <= 20) & (ys >= 12) & (ys <= 19)).float()
target[..., 2] = torch.exp(-((xs - 6) ** 2 + (ys - 18) ** 2) / 10)
t0 = time.time()
img_fit, losses = fit_gaussians_to_image(target, n_gaussians=40, steps=300, lr=0.05)
print(f"loss {losses[0]:.4f} -> {losses[-1]:.4f}  ({time.time() - t0:.1f}s)")
assert losses[-1] < 0.2 * losses[0]
assert min(losses[-10:]) < losses[0]
print("✅ fit_gaussians_to_image")
'''),

    # ------------------------------------------------------------------ 8. physics
    md(r'''
---
# 8. Differentiable physics: mass–spring

**Notation.** Node positions and velocities `x, v: (N,2)`, masses $m_n>0$, gravity $g=(0,-9.8)$. Springs `(E,2)` index pairs $(i,j)$ with rest length $L_e$, stiffness $k$ (scalar or per spring), damping coefficient $c\ge0$; $d=x_j-x_i$, $\hat d=d/\|d\|$, time step $h$.

**Spring force (derivation from the potential).** The spring's elastic energy is $U_e=\frac12k(\|d\|-L_e)^2$. Since $\partial\|d\|/\partial x_i=-\hat d$, the force on node $i$ is $-\partial U_e/\partial x_i=k(\|d\|-L_e)\,\hat d$, and on node $j$ it is the negative of that. Adding a damper acting along the spring:
$$f_e=k(\|d\|-L_e)\hat d+c\,\big((v_j-v_i)\cdot\hat d\big)\hat d\quad\text{on }i,\qquad -f_e\ \text{on }j .$$
Sanity checks: a stretched spring ($\|d\|>L_e$) pulls $i$ toward $j$; equal and opposite forces mean internal forces sum to 0 (Newton's third law, momentum conserved); the damper removes energy at rate $c\,((v_j-v_i)\cdot\hat d)^2\ge0$ per spring.

**Scatter.** Each node appears in several springs, so per-spring forces must be summed into the nodes with `index_add_` / `scatter_add_`. `F[i] += f` with a repeated index in `i` is executed as `F[i] = F[i] + f`, a gather then a scatter-write, so duplicates overwrite each other and only one contribution survives.

**Integrators** (with $a(x,v)=F(x,v)/m+g$):
- explicit Euler: $x'=x+hv,\ v'=v+ha(x,v)$.
- semi-implicit / **symplectic Euler**: $v'=v+ha(x,v),\ x'=x+hv'$ (the new velocity is used for the position update).

**Energy behaviour, derived on the harmonic oscillator** $\ddot x=-\omega^2x$, $E=\frac12(v^2+\omega^2x^2)$:
1. *Explicit Euler*: $x'=x+hv$, $v'=v-h\omega^2x$. Expand: $v'^2+\omega^2x'^2=v^2-2h\omega^2xv+h^2\omega^4x^2+\omega^2x^2+2h\omega^2xv+h^2\omega^2v^2=(1+h^2\omega^2)(v^2+\omega^2x^2)$. So $E\leftarrow(1+\omega^2h^2)E$ **every step, for every $h>0$**: the energy grows geometrically, $E_n=(1+\omega^2h^2)^nE_0$, and an undamped oscillation always blows up eventually.
2. *Symplectic Euler*: $v'=v-h\omega^2x$, $x'=x+hv'$. The step is the linear map $\begin{bmatrix}x'\\v'\end{bmatrix}=\begin{bmatrix}1-h^2\omega^2&h\\-h\omega^2&1\end{bmatrix}\begin{bmatrix}x\\v\end{bmatrix}$ with **determinant 1** (it preserves phase-space area, which in 2-D is the defining property of a symplectic map). It exactly conserves the modified energy
$$\tilde E=\tfrac12\big(v^2+\omega^2x^2-h\omega^2xv\big)$$
(expand $\tilde E(x',v')$ to check; the next cell does it numerically). Since $\omega|x||v|\le\frac12(v^2+\omega^2x^2)=E$, we get $|E-\tilde E|=\frac12h\omega^2|xv|\le\frac{h\omega}{2}E$: the true energy **oscillates within a relative band of about $\pm h\omega/2$** around a conserved value and does not drift.
3. *Stability* of symplectic Euler: the matrix has trace $2-h^2\omega^2$ and determinant 1, so its eigenvalues lie on the unit circle iff $|2-h^2\omega^2|\le2$, i.e. $h\omega\le2$ (strictly $<2$ to avoid the repeated eigenvalue $-1$). For $h\omega>2$ one eigenvalue exceeds 1 in modulus and it blows up too. For a mass–spring system, $\omega$ is the largest normal-mode frequency, of order $\sqrt{k/m}$ times a small constant.

The test below switches gravity off and compares 1000 steps of both integrators on the spring grid.

**Ground**: when $y<y_{\text{ground}}$, project back onto the ground and set the downward velocity to 0 (inelastic). Write it with `torch.where` to stay differentiable almost everywhere (the derivative jumps at the contact boundary).

Energy: $E=\sum_n\frac12m_n\|v_n\|^2+\sum_e\frac12k(\|d_e\|-L_e)^2-\sum_n m_n\,g\cdot x_n$ (with $g=(0,-9.8)$ the last term is $+9.8\sum_n m_ny_n$: weight times height).
'''),
    code(r'''
# worked check on the harmonic oscillator (omega = 10, h = 0.02 -> h*omega = 0.2): exact per-step
# energy factors and the conserved modified energy of symplectic Euler
_om, _h = 10.0, 0.02
_E = lambda x, v: 0.5 * (v * v + _om ** 2 * x * x)
_Et = lambda x, v: 0.5 * (v * v + _om ** 2 * x * x - _h * _om ** 2 * x * v)
_xe, _ve = 1.0, 0.0                                     # explicit Euler
_xs, _vs = 1.0, 0.0                                     # symplectic Euler
_Es, _Ets = [], []
for _ in range(500):
    _xe, _ve = _xe + _h * _ve, _ve - _h * _om ** 2 * _xe
    _vs = _vs - _h * _om ** 2 * _xs
    _xs = _xs + _h * _vs
    _Es.append(_E(_xs, _vs)); _Ets.append(_Et(_xs, _vs))
print(f"explicit:   E_500/E_0 = {_E(_xe, _ve) / _E(1.0, 0.0):.3e}   predicted (1 + h^2 w^2)^500 = {(1 + _h ** 2 * _om ** 2) ** 500:.3e}")
print(f"symplectic: E in [{min(_Es):.4f}, {max(_Es):.4f}] (E_0 = 50), band h*w/2 = {_h * _om / 2:.2f};  E~ range = {max(_Ets) - min(_Ets):.1e}")
assert abs(_E(_xe, _ve) / 50.0 / (1 + _h ** 2 * _om ** 2) ** 500 - 1) < 1e-9
assert max(_Ets) - min(_Ets) < 1e-9 and max(abs(e / 50.0 - 1) for e in _Es) <= _h * _om / 2 / (1 - _h * _om / 2)
'''),
    code(r'''
def make_grid(nx=3, ny=3, spacing=0.2, origin=(0.0, 1.0)):
    """Grid of nx*ny nodes with structural + shear springs. Returns x (N,2), springs (E,2), rest (E,)."""
    nid = lambda i, j: j * nx + i
    x = torch.tensor([[origin[0] + i * spacing, origin[1] + j * spacing] for j in range(ny) for i in range(nx)], dtype=DT)
    sp = []
    for j in range(ny):
        for i in range(nx):
            if i + 1 < nx: sp.append((nid(i, j), nid(i + 1, j)))
            if j + 1 < ny: sp.append((nid(i, j), nid(i, j + 1)))
            if i + 1 < nx and j + 1 < ny:
                sp.append((nid(i, j), nid(i + 1, j + 1))); sp.append((nid(i + 1, j), nid(i, j + 1)))
    springs = torch.tensor(sp, dtype=torch.long)
    rest = (x[springs[:, 1]] - x[springs[:, 0]]).norm(dim=-1)
    return x, springs, rest

GRAVITY = torch.tensor([0.0, -9.8], dtype=DT)
'''),
    ex(r'''
def spring_forces(x, v, springs, rest, k, damping=0.0):
    """x, v: (N, 2); springs: (E, 2) long; rest: (E,); k: scalar tensor/float or (E,).
    Returns F: (N, 2) total spring force per node (use index_add_, NOT F[i] += f)."""
    # TODO
    raise NotImplementedError

def simulate_step(x, v, springs, rest, k, mass, dt, damping=0.0, gravity=GRAVITY,
                  ground_y=None, method="symplectic"):
    """One step. mass: (N,). method: "symplectic" (v' = v + dt a; x' = x + dt v')
    or "explicit" (x' = x + dt v; v' = v + dt a). If ground_y is not None: nodes below it are
    projected to y = ground_y and their downward y-velocity is set to 0. Returns (x', v')."""
    # TODO
    raise NotImplementedError

def total_energy(x, v, springs, rest, k, mass, gravity=GRAVITY):
    """Kinetic + spring potential + gravitational potential -> scalar."""
    # TODO
    raise NotImplementedError
''', r'''
def spring_forces(x, v, springs, rest, k, damping=0.0):
    """-> (N, 2)."""
    i, j = springs[:, 0], springs[:, 1]
    d = x[j] - x[i]                                                   # (E, 2)
    length = d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    dirn = d / length
    k = torch.as_tensor(k, dtype=x.dtype)
    k = k[:, None] if k.dim() == 1 else k
    f = k * (length - rest[:, None]) * dirn                           # pulls i toward j when stretched
    if damping:
        f = f + damping * ((v[j] - v[i]) * dirn).sum(-1, keepdim=True) * dirn
    Fn = torch.zeros_like(x)
    Fn.index_add_(0, i, f)                                            # handles repeated indices
    Fn.index_add_(0, j, -f)
    return Fn

def simulate_step(x, v, springs, rest, k, mass, dt, damping=0.0, gravity=GRAVITY,
                  ground_y=None, method="symplectic"):
    """-> (x', v')."""
    a = spring_forces(x, v, springs, rest, k, damping) / mass[:, None] + gravity
    if method == "symplectic":
        v_new = v + dt * a
        x_new = x + dt * v_new
    elif method == "explicit":
        x_new = x + dt * v
        v_new = v + dt * a
    else:
        raise ValueError(method)
    if ground_y is not None:
        below = x_new[:, 1:] < ground_y                               # (N, 1)
        x_new = torch.cat([x_new[:, :1], torch.where(below, torch.full_like(x_new[:, 1:], ground_y), x_new[:, 1:])], -1)
        v_new = torch.cat([v_new[:, :1], torch.where(below, v_new[:, 1:].clamp_min(0), v_new[:, 1:])], -1)
    return x_new, v_new

def total_energy(x, v, springs, rest, k, mass, gravity=GRAVITY):
    """-> scalar."""
    ke = 0.5 * (mass[:, None] * v ** 2).sum()
    ext = (x[springs[:, 1]] - x[springs[:, 0]]).norm(dim=-1) - rest
    pe_s = 0.5 * (torch.as_tensor(k, dtype=x.dtype) * ext ** 2).sum()
    pe_g = -(mass[:, None] * x * gravity).sum()
    return ke + pe_s + pe_g
'''),
    code(r'''
# tests: forces vs loop, Newton's third law
x_rest, springs, rest = make_grid(3, 3)
g = torch.Generator().manual_seed(10)
x0 = x_rest + 0.03 * torch.randn(x_rest.shape, generator=g, dtype=DT)
v0 = 0.1 * torch.randn(x_rest.shape, generator=g, dtype=DT)
k_true, mass = 100.0, torch.ones(x_rest.shape[0], dtype=DT)

Fv = spring_forces(x0, v0, springs, rest, k_true, damping=0.5)
F_loop = torch.zeros_like(x0)
for e, (i, j) in enumerate(springs.tolist()):
    d = x0[j] - x0[i]; L = d.norm(); u = d / L
    f = k_true * (L - rest[e]) * u + 0.5 * ((v0[j] - v0[i]) @ u) * u
    F_loop[i] += f; F_loop[j] -= f
assert is_close(Fv, F_loop, atol=1e-12)
assert is_close(Fv.sum(0), torch.zeros(2, dtype=DT), atol=1e-12)          # internal forces cancel
assert is_close(spring_forces(x_rest, torch.zeros_like(x_rest), springs, rest, k_true), torch.zeros_like(x_rest), atol=1e-12)

# energy: symplectic Euler stays bounded, explicit Euler blows up (no damping, no ground).
# Gravity is switched off here: under constant gravity symplectic Euler's position lags by g*h*t/2,
# a linearly growing O(h) energy error that would mask the (bounded) oscillation we want to show.
G0 = torch.zeros(2, dtype=DT)
def run_energy(method, steps=1000, dt=5e-3):
    x, v = x0.clone(), v0.clone()
    E = [total_energy(x, v, springs, rest, k_true, mass, G0).item()]
    for _ in range(steps):
        x, v = simulate_step(x, v, springs, rest, k_true, mass, dt, gravity=G0, method=method)
        E.append(total_energy(x, v, springs, rest, k_true, mass, G0).item())
    return np.array(E)

E_sym, E_exp = run_energy("symplectic"), run_energy("explicit")
E0 = E_sym[0]
drift_sym = np.abs(E_sym - E0).max() / abs(E0); growth_exp = abs(E_exp[-1] - E0) / abs(E0)
print(f"E0={E0:.4f} | symplectic max rel. drift={drift_sym:.2e} | explicit final rel. change={growth_exp:.2e}")
print('symplectic: E min/max =', f'{E_sym.min():.4f} / {E_sym.max():.4f}')
assert drift_sym < 0.1 and growth_exp > 10

# ground plane: nothing goes below it
x, v = x0.clone(), v0.clone()
for _ in range(400):
    x, v = simulate_step(x, v, springs, rest, k_true, mass, 5e-3, damping=0.5, ground_y=0.0)
assert x[:, 1].min() >= 0.0 and torch.isfinite(x).all()
print("✅ spring_forces, simulate_step, total_energy (symplectic vs explicit, ground)")
'''),
    md(r'''
## 8.2 System identification: recovering stiffness via BPTT

Given an observed trajectory (generated with the true $k^*$), start from a wrong initial value and optimize $\log k$ by **backpropagating through the whole rollout** (log parameterization guarantees positivity and gives $k$ of different magnitudes similar step sizes).

Discussion points (the interviewer's favorites):
- **Exploding / vanishing gradients**: write one step as $z_{t+1}=f(z_t,\theta)$ with full state $z=(x,v)$ and step Jacobian $J_t=\partial f/\partial z\,|_{z_t}$. Unrolling the chain rule, $\frac{\partial z_T}{\partial\theta}=\sum_{t=0}^{T-1}\big(J_{T-1}J_{T-2}\cdots J_{t+1}\big)\,\frac{\partial f}{\partial\theta}\Big|_{z_t}$, a sum of **products of Jacobians**. If their norms are typically $>1$ the terms grow like $\rho^{T-t}$; if $<1$ they vanish. Stiff springs, contact, chaotic systems → exponential growth. Remedies: short horizon / multiple shooting, gradient clipping, trajectory-level loss (supervise every frame rather than only the last one), curriculum that gradually lengthens the horizon.
- **Loss landscape**: the final-frame position of an oscillatory system is periodic in $k$ (frequency) → a long-horizon final-frame loss has many local minima. A trajectory loss + short horizon is more convex.
- **Memory**: BPTT stores all intermediate states, $O(T)$ → gradient checkpointing (`torch.utils.checkpoint` stores once every m steps, $O(T/m)$ memory + one recomputation), or the adjoint method (integrate the adjoint ODE backward, $O(1)$ memory but unstable for non-invertible/dissipative systems).
- **Contact**: the gradient of projection/clamp is a subgradient and is discontinuous at the moment of collision → soft contact (penalty / log-barrier) or randomized smoothing.
- Connection to generative priors: using a video diffusion prior to distill motion and supervise differentiable physics parameters is essentially this loop, just with the loss coming from an SDS-style gradient.
'''),
    ex(r'''
def rollout(x0, v0, springs, rest, k, mass, dt, n_steps, **step_kwargs):
    """-> trajectory (n_steps + 1, N, 2) of positions, differentiable w.r.t. k, x0, v0."""
    # TODO
    raise NotImplementedError

def identify_stiffness(target_traj, x0, v0, springs, rest, mass, dt, k_init, iters=100, lr=0.1):
    """Recover k by Adam on log k, minimizing mean squared error between rollout(...) and
    target_traj (T+1, N, 2) over the WHOLE trajectory. Returns (k_hat: float, losses: list[float])."""
    # TODO
    raise NotImplementedError
''', r'''
def rollout(x0, v0, springs, rest, k, mass, dt, n_steps, **step_kwargs):
    """-> (n_steps + 1, N, 2)."""
    xs = [x0]
    x, v = x0, v0
    for _ in range(n_steps):
        x, v = simulate_step(x, v, springs, rest, k, mass, dt, **step_kwargs)
        xs.append(x)
    return torch.stack(xs)

def identify_stiffness(target_traj, x0, v0, springs, rest, mass, dt, k_init, iters=100, lr=0.1):
    """-> (k_hat, losses)."""
    log_k = torch.tensor(math.log(k_init), dtype=x0.dtype, requires_grad=True)
    opt = torch.optim.Adam([log_k], lr=lr)
    n_steps = target_traj.shape[0] - 1
    losses = []
    for _ in range(iters):
        traj = rollout(x0, v0, springs, rest, log_k.exp(), mass, dt, n_steps)
        loss = ((traj - target_traj) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return log_k.exp().item(), losses
'''),
    code(r'''
# tests: recover k* = 100 from k_init = 40
dt, n_steps = 5e-3, 40
with torch.no_grad():
    target = rollout(x0, v0, springs, rest, torch.tensor(k_true, dtype=DT), mass, dt, n_steps)
t0 = time.time()
k_hat, losses = identify_stiffness(target, x0, v0, springs, rest, mass, dt, k_init=40.0, iters=150, lr=0.1)
print(f"k_hat = {k_hat:.4f} (true {k_true})  loss {losses[0]:.2e} -> {losses[-1]:.2e}  ({time.time() - t0:.1f}s)")
assert abs(k_hat - k_true) / k_true < 1e-2

# gradient magnitude vs horizon (final-position loss) -- grows with horizon
print("horizon | d loss / d log k  (final-frame loss)")
for T_h in (25, 100, 400):
    lk = torch.tensor(math.log(80.0), dtype=DT, requires_grad=True)
    with torch.no_grad():
        tgt = rollout(x0, v0, springs, rest, torch.tensor(k_true, dtype=DT), mass, dt, T_h)[-1]
    xf = rollout(x0, v0, springs, rest, lk.exp(), mass, dt, T_h)[-1]
    ((xf - tgt) ** 2).sum().backward()
    print(f"{T_h:7d} | {lk.grad.item(): .3e}")
print("✅ rollout, identify_stiffness (BPTT)")
'''),

    # ------------------------------------------------------------------ 9. mock interview
    md(r'''
---
# 9. Mock interview (about 25 minutes)

> **Interviewer**: "Implement differentiable alpha compositing for a batch of rays."
> (You write the `volume_render` from §7.1.)
>
> **Interviewer**: "Now rays have **variable numbers of samples** — you get padded tensors and a mask."
>
> **Interviewer**: "Finally, add **early ray termination** when transmittance drops below 1e-4. How does it interact with gradients?"

### Clarifying questions to ask first
1. Is the input density $\sigma$ or already-computed alpha? Is $t$ the sample depth or the interval endpoints? How is the last $\delta$ handled (infinity / up to the far plane)?
2. Is padding always at the tail (the mask is prefix-shaped)? Can padded values be garbage/NaN?
3. What outputs are needed: color, depth, acc, weights (needed for hierarchical sampling)? Is there a background color?
4. Early termination: is it to save compute (really skipping in a CUDA kernel), or just simulating the numerical behavior in PyTorch? Must backward be consistent with forward?
5. dtype / scale: how large is R×S? Do we need to chunk over rays?

### Staged plan
- **Stage 1**: §7.1 is already done; state the shapes and the exclusive transmittance out loud.
- **Stage 2 (mask)**: padded samples have $\tau=0$ → $\alpha=0$ and T is unchanged → no contribution; the $\delta$ of the **last valid sample** must use `far_delta` (not "t of the next padding minus the current t"). NaN safety: **first `where` the inputs to 0, then multiply** (`where(mask, sigma*delta, 0)` is not enough: the unselected branch gets a `0 * NaN = NaN` gradient in backward).
- **Stage 3 (early termination)**: set the weights of samples with $T_i<\epsilon$ to 0. Since $T_i$ is non-increasing in $i$, the dropped samples form a suffix $i\ge i_{\text{cut}}$, and by the telescoping identity $w_i=T_i-T_{i+1}$ the total discarded weight is $\sum_{i\ge i_{\text{cut}}}w_i=T_{i_{\text{cut}}}-T_S<\epsilon$ → $|\Delta C|\le\epsilon\max|c|$.
'''),
    ex(r'''
def composite_rays_masked(sigma, rgb, t_vals, mask, far_delta=1e10):
    """sigma: (R, S), rgb: (R, S, 3), t_vals: (R, S), mask: (R, S) bool, valid samples form a PREFIX.
    Padded entries may contain NaN/inf. The last VALID sample of each ray uses far_delta.
    Returns color (R, 3), depth (R,), acc (R,), weights (R, S) (weights == 0 at padding).
    Outputs and gradients must be finite. Rays with zero valid samples give zeros."""
    # TODO
    raise NotImplementedError
''', r'''
def composite_rays_masked(sigma, rgb, t_vals, mask, far_delta=1e10):
    """-> color, depth, acc, weights."""
    zero = torch.zeros((), dtype=sigma.dtype)
    sigma = torch.where(mask, sigma, zero)                               # sanitize BEFORE any arithmetic
    t_vals = torch.where(mask, t_vals, zero)
    rgb = torch.where(mask[..., None], rgb, zero)
    next_valid = torch.cat([mask[:, 1:], torch.zeros_like(mask[:, :1])], dim=1)
    last_valid = mask & ~next_valid
    raw_delta = torch.cat([t_vals[:, 1:] - t_vals[:, :-1], torch.zeros_like(t_vals[:, :1])], dim=1)
    deltas = torch.where(last_valid, torch.full_like(raw_delta, far_delta), raw_delta)
    deltas = torch.where(mask, deltas, zero)
    tau = sigma * deltas                                                 # exactly 0 at padding
    alpha = -torch.expm1(-tau)
    log_T = torch.cat([torch.zeros_like(tau[:, :1]), torch.cumsum(tau, -1)[:, :-1]], -1)
    weights = torch.exp(-log_T) * alpha
    color = (weights[..., None] * rgb).sum(1)
    return color, (weights * t_vals).sum(1), weights.sum(1), weights
'''),
    code(r'''
# tests: compare with the unpadded renderer ray by ray; NaN padding must not leak into outputs/grads
g = torch.Generator().manual_seed(11)
R, S = 5, 12
lens = [12, 7, 1, 0, 4]
mask = torch.arange(S)[None] < torch.tensor(lens)[:, None]
sig = torch.rand(R, S, generator=g, dtype=DT) * 2
col = torch.rand(R, S, 3, generator=g, dtype=DT)
tv = torch.sort(torch.rand(R, S, generator=g, dtype=DT) * 3 + 1, -1).values
sig = torch.where(mask, sig, torch.tensor(float("nan"), dtype=DT)).requires_grad_()
tv_nan = torch.where(mask, tv, torch.tensor(float("inf"), dtype=DT))
col = col.requires_grad_()
c, d, a, w = composite_rays_masked(sig, col, tv_nan, mask)
for r in range(R):
    if lens[r] == 0:
        assert torch.all(c[r] == 0) and a[r] == 0
        continue
    L = lens[r]
    cr, dr, ar, _ = ref_volume_render(sig[r:r + 1, :L].detach(), col[r:r + 1, :L].detach(), tv[r:r + 1, :L])
    assert is_close(c[r], cr[0], atol=1e-12) and is_close(d[r], dr[0], atol=1e-12) and is_close(a[r], ar[0])
assert torch.all(w[~mask] == 0)
(c.sum() + d.sum()).backward()
assert torch.isfinite(sig.grad).all() and torch.isfinite(col.grad).all()
assert torch.all(sig.grad[~mask] == 0)
print("✅ composite_rays_masked (matches per-ray render, NaN-safe gradients)")
'''),
    ex(r'''
def composite_rays_early_stop(sigma, rgb, t_vals, thresh=1e-4, far_delta=1e10):
    """Same as volume_render, but samples whose EXCLUSIVE transmittance T_i < thresh get weight 0
    (simulates early ray termination). The termination decision is treated as a constant (no grad).
    Returns color (R, 3), depth (R,), acc (R,), weights (R, S)."""
    # TODO
    raise NotImplementedError
''', r'''
def composite_rays_early_stop(sigma, rgb, t_vals, thresh=1e-4, far_delta=1e10):
    """-> color, depth, acc, weights."""
    deltas = torch.cat([t_vals[:, 1:] - t_vals[:, :-1], torch.full_like(t_vals[:, :1], far_delta)], -1)
    tau = sigma * deltas
    alpha = -torch.expm1(-tau)
    T = torch.exp(-torch.cat([torch.zeros_like(tau[:, :1]), torch.cumsum(tau, -1)[:, :-1]], -1))
    alive = (T >= thresh).detach()                                       # non-differentiable decision
    weights = torch.where(alive, T * alpha, torch.zeros_like(alpha))
    color = (weights[..., None] * rgb).sum(1)
    return color, (weights * t_vals).sum(1), weights.sum(1), weights
'''),
    code(r'''
# tests: error bound |dC| <= thresh * max|c|, zero gradient for terminated samples
g = torch.Generator().manual_seed(12)
R, S = 8, 64
sig = (torch.rand(R, S, generator=g, dtype=DT) * 6).requires_grad_()
col = torch.rand(R, S, 3, generator=g, dtype=DT)
tv = torch.sort(torch.rand(R, S, generator=g, dtype=DT) * 4 + 1, -1).values
thresh = 1e-4
c_full, _, a_full, w_full = ref_volume_render(sig, col, tv)
c_es, _, a_es, w_es = composite_rays_early_stop(sig, col, tv, thresh)
n_dropped = (w_es == 0).sum().item()
assert n_dropped > 0, "test should actually terminate some samples"
assert (c_full - c_es).abs().max() <= thresh * col.abs().max() + 1e-15
assert torch.all(a_full - a_es <= thresh + 1e-15)
c_es.sum().backward()
dropped = (w_es == 0) & (w_full > 0)
assert torch.all(sig.grad[dropped] == 0)
print(f"dropped {n_dropped}/{R*S} samples, max |dC| = {(c_full - c_es).abs().max().item():.2e}")
print("✅ composite_rays_early_stop")
'''),
    md(r'''
<details><summary>Follow-up discussion: early termination and gradients (click to open)</summary>

First the exact gradient of the full renderer. With $w_i=T_i\alpha_i$, $\partial\alpha_j/\partial\sigma_j=\delta_je^{-\tau_j}$ and $\partial T_i/\partial\sigma_j=-\delta_jT_i$ for $i>j$ (0 otherwise):
$$\frac{\partial\hat C}{\partial\sigma_j}=\delta_j\Big(T_{j+1}\,c_j-\sum_{i>j}w_i\,c_i\Big),\qquad\frac{\partial\hat C}{\partial c_j}=w_j .$$
(Raising $\sigma_j$ makes sample $j$ more visible and hides everything behind it.)

1. **The forward bias is bounded**: the discarded weight sum is $T_{i_{\text{cut}}}-T_S\le T_{i_{\text{cut}}}<\epsilon$ (telescoping), so the color error is $\le\epsilon\max|c|$ and acc is underestimated by less than $\epsilon$.
2. **Truncated samples get zero gradient**: their true gradients are also small ($\partial\hat C/\partial c_i=w_i\le T_i<\epsilon$; $|\partial\hat C/\partial\sigma_i|\le2\delta_iT_{i+1}\max|c|$ by the formula above, since $\sum_{l>i}w_l\le T_{i+1}$), so this is a bounded bias rather than a bug.
3. **Samples before the cutoff also get a slightly biased gradient**: in $\partial\hat C/\partial\sigma_j$ the sum $-\delta_j\sum_{i>j}w_ic_i$ runs over all later samples; after truncation only the surviving ones remain → bias $\le\delta_j\epsilon\max|c|$.
4. **The decision itself is non-differentiable**: the cutoff position is a piecewise-constant function of $\sigma$, whose derivative is 0; we express this explicitly with `.detach()`.
5. **Consistency in the CUDA implementation**: the backward of 3DGS / instant-NGP must "replay" the forward's cutoff position (store each ray's termination index, or start from the same position when traversing back-to-front); otherwise forward/backward inconsistency yields wrong gradients. The backward of 3DGS goes from the last contributing Gaussian backward and recovers each $T_i$ from $T_{\text{final}}$ (dividing by $1-\alpha_i$, which is why $\alpha\le0.99$ is clamped to avoid division by 0).
6. **Training dynamics**: early stopping means density in occluded regions no longer receives gradients → "floaters" are hard to remove; common remedies are random background, opacity reset (3DGS), and distortion loss (Mip-NeRF 360).
</details>

### 🗣️ How to say it in the interview
> "For padding, I make padded samples contribute exactly zero optical depth, and I sanitize the padded inputs with `where` *before* multiplying — otherwise a NaN in the masked branch turns into a NaN gradient through `0 * NaN`. For early termination, the dropped weights sum to at most the transmittance at the cut, so the color error is bounded by ε times the max color. Gradients for terminated samples become exactly zero, which is a bounded bias, and the termination index itself is a non-differentiable decision — in a CUDA kernel the backward pass has to replay the same index."
'''),

    # ------------------------------------------------------------------ pitfalls & QA
    md(r'''
---
# Pitfalls (where points are easily lost)

| Pitfall | Explanation / remedy |
|---|---|
| Quaternion order **wxyz vs xyzw** | scipy defaults to scalar-last (xyzw); pytorch3d / most papers use wxyz. Write it in the docstring and reorder explicitly in tests. $q$ and $-q$ are the same rotation (double cover) → a quaternion regression loss should use $\min(\|q-\hat q\|,\|q+\hat q\|)$ or $1-|q\cdot\hat q|$.|
| Row vs column vectors | A point cloud `(N,3)` consists of row vectors: `P @ R.T + t`; derivations in math usually use column vectors $Rp+t$. The most common bug in LBS / Kabsch.|
| Homogeneous coords | Mixing `(J,4,4)` and `(J,3,4)`; multiply `[x;1]` rather than `[x;0]` (0 is only for direction vectors); divide by w after perspective projection.|
| SVD reflection | Kabsch must apply the $\det$ correction, otherwise you get a reflection when nearly coplanar / very noisy.|
| Small-angle 0/0 | Rodrigues, log map, and slerp all need a Taylor branch + double-`where`, otherwise backward produces NaN.|
| Cumprod exclusive vs inclusive | $T_i=\prod_{j<i}$ (exclusive); an off-by-one makes the first sample occlude itself. Using cumsum-of-log is more stable.|
| In-place on autograd tensors | `T[:,1:] *= ...`, `x[mask] = ...` on tensors that require grad → error or wrong gradients. Use `cat` / `where`.|
| `F[i] += f` with repeated indices | Adds only once! Use `index_add_` / `scatter_add_`.|
| float32 long rollouts | Error accumulation + energy drift; use float64 for physics / ODE tests, and watch $dt$ and stiffness ($\omega h<2$) during training.|
| Cancellation in the expansion trick | $\|a\|^2+\|b\|^2-2a^\top b$ can be negative → `clamp_min(0)`; the gradient of `sqrt` at 0 is infinite → use squared distances or add eps.|
| eigh / SVD gradients | When eigenvalues coincide, the gradient $\propto 1/(\lambda_i-\lambda_j)$ explodes (normals of line-like or isotropic neighbourhoods, Kabsch with symmetric shapes).|
| Divergence batch trick | `grad(out[:, i].sum(), x)` assumes independent samples; BatchNorm / cross-sample attention breaks it.|
'''),
    md(r'''
# Interview follow-up Q&A

**1. What are the drawbacks of Chamfer distance? When should you use EMD?**

<details><summary>Answer</summary>

Chamfer is insensitive to density: many points collapsing onto the same nearest neighbor are not penalized ("clumping"), and it is sensitive to outliers (squared). EMD (optimal transport, one-to-one matching) constrains the distribution of points, but costs $O(N^3)$ (Hungarian, exact) or $O(N^2)$ per iteration with an entropy-regularised Sinkhorn approximation, versus $O(NM)$ for Chamfer. Compromises: density-aware Chamfer, one-sided Chamfer (with partial observations, use only one of pred→gt or gt→pred), and L1/Huber instead of squared distance.
</details>

**2. Why is the 6D representation recommended when a neural network regresses rotations?**

<details><summary>Answer</summary>

Zhou et al. 2019 proved that representations of $SO(3)$ in $\mathbb R^d$ cannot be continuous for $d\le4$ (Euler angles and quaternions both have discontinuities: quaternions require choosing a hemisphere, and axis-angle jumps at $\pi$). The 6D representation (two columns + Gram–Schmidt) is continuous and easier for networks to learn; the training loss is often the geodesic $\arccos((\mathrm{tr}(R^\top\hat R)-1)/2)$ or Frobenius.
</details>

**3. When is the Kabsch gradient unstable?**

<details><summary>Answer</summary>

The backward pass of the SVD contains $1/(\sigma_i^2-\sigma_j^2)$, which blows up when singular values coincide (e.g. the point cloud has symmetry, or $H$ is rank-deficient, as with collinear points). Remedies: add a small perturbation/regularization, use Horn's method based on quaternion eigenvectors (which has the same eigenvalue-coincidence problem), or avoid backpropagating directly through R in the loss (e.g. use only the post-alignment residual and detach R).
</details>

**4. How do you choose K in B-spline fitting? How do you choose λ?**

<details><summary>Answer</summary>

K determines the highest representable frequency (one cubic polynomial per segment): too small underfits fast motion, too large overfits noise and is ill-conditioned when $T<K$. λ is the bias–variance knob: choose it with GCV / L-curve / a validation set; in a generative model K is usually fixed (a compact latent) and λ guarantees a unique solution even for short sequences. You can also use clamped knots so that the first and last frames are interpolated exactly, or non-uniform knots to adapt to the motion speed.
</details>

**5. Why use normal equations rather than lstsq for B-spline fitting? When should you switch?**

<details><summary>Answer</summary>

The normal equations only require solving a K×K system (K is small), and it is banded: each row of $B$ has 4 consecutive nonzeros, so $(B^\top B)_{jk}\ne0$ only for $|j-k|\le3$ (7 diagonals), and $L^\top L$ has $|j-k|\le2$. It is SPD (under the conditions of 5.3), so Cholesky / a banded solver works and suits batched GPU use. The drawback is that the condition number is squared: for $B$ with full column rank, $\kappa_2(B^\top B)=\kappa_2(B)^2$ (the singular values get squared), so about twice as many digits are lost. When the data is ill-conditioned and λ=0, switching to `torch.linalg.lstsq` with QR on the augmented matrix $[B;\sqrt\lambda L]$ is more stable.
</details>

**6. RK4 takes 4 function evaluations per step, Euler takes 1. Which is better at equal compute? Why is Euler commonly used for flow matching sampling?**

<details><summary>Answer</summary>

On smooth fields, RK4 typically has errors several orders of magnitude lower at the same NFE ($O(h^4)$ vs $O(h)$). But the trajectories learned by flow matching / rectified flow are nearly straight lines, so Euler is already good with few steps, and the network's approximation error is often larger than the integration error; the midpoint method / Heun is also a common compromise. Diffusion solvers such as DPM-Solver exploit the semi-linear structure to achieve high order. In autoregressive video generation the number of steps directly determines latency, so models are distilled to few steps.
</details>

**7. How do you reduce the variance of the Hutchinson estimator?**

<details><summary>Answer</summary>

Use Rademacher instead of Gaussian (variance $\sum_{i<j}(J_{ij}+J_{ji})^2$ vs that plus $2\sum_iJ_{ii}^2$; for symmetric $J$: $2\sum_{i\ne j}J_{ij}^2$ vs $2\|J\|_F^2$, derived in §6.2), so Rademacher wins whenever the diagonal carries much of the mass; average multiple samples; Hutch++ (handles the large-eigenvalue part with a low-rank approximation); during training you can use just 1 sample per batch, since SGD itself averages. You can also design networks whose Jacobian structure allows the trace to be computed analytically (autoregressive / coupling flows).
</details>

**8. Why does a diffeomorphic flow guarantee topology preservation? Can the discrete implementation break it?**

<details><summary>Answer</summary>

In continuous time, the ODE solution for a Lipschitz velocity field is unique → trajectories do not intersect → the flow map is a bijection whose inverse is the backward integration (and a diffeomorphism if $v$ is $C^1$), see §6; it cannot tear or fold (the Jacobian det is always > 0, $\log\det=\int\nabla\cdot v\,dt$). In discrete time, if the step is too large ($h\,\mathrm{Lip}(v)\gtrsim1$), the Euler map $x+hv(x)$ may be non-invertible (folding). Remedies: more steps, scaling-and-squaring (for static fields), constraining the Lipschitz constant (spectral norm), checking the discrete Jacobian det.
</details>

**9. Why does 3DGS clamp α ≤ 0.99? Why is the covariance R S Sᵀ Rᵀ?**

<details><summary>Answer</summary>

(1) Backward recovers $T_i=T_{i+1}/(1-\alpha_i)$ from $T_{\text{final}}$, and $\alpha=1$ would divide by 0; it also ensures that later Gaussians still receive some gradient. (2) Optimizing Σ directly cannot guarantee SPD; $RSS^\top R^\top$ (quaternion + log-scale) is SPD by construction, and its parameters have geometric meaning (convenient for densify/split).
</details>

**10. In differentiable physics, when are BPTT gradients useless?**

<details><summary>Answer</summary>

(1) Chaos or a long horizon: gradient variance/norm grows exponentially and the direction is random; (2) discontinuities from contact/friction: gradients are 0 or wrong outside a measure-zero set ("stuck"), e.g. before an object touches the target, the gradient does not know to "go touch it"; (3) a loss that is periodic in the parameter (frequency) causes many local minima. Remedies: short horizon + multiple shooting, smooth contact, trajectory-level supervision, zeroth-order / RL hybrids, and using a diffusion prior to provide dense per-frame supervision (the idea of motion distillation).
</details>
'''),
]
