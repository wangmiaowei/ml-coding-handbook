from build import md, code, ex

CELLS = [
    md(r'''
# 19 · From "Plotting a Probability Histogram" to a "Differentiable Distribution Loss" (a frequently asked vision question, escalating easy → deep)

**The question**: first you are asked to **compute/plot the probability distribution of a set of data (histogram / probability chart)**; then the follow-up: *"Can we use this as a quantity in the loss to train a network?"*
Key insight: **a hard histogram is discrete (binning = rounding/comparison), so its gradient w.r.t. the input is zero almost everywhere** → you must **make it continuous**: **treat each point as a Gaussian** (soft histogram / kernel density estimation), so that each bin's probability becomes a smooth function of the input and can be backpropagated.

This kind of question is a classic "escalating (easy → deep)" one, and this notebook is organized along the interview ladder:

| Level | What the interviewer might say | What it tests |
|---|---|---|
| 0 | "Compute the histogram / probability of these values." | `bucketize` / `bincount`, boundaries, normalization |
| 1 | "Now a 2D joint histogram of two channels. Mutual information?" | joint distribution, marginals, `log 0` |
| 2 | "Can we use this histogram inside a loss?" | why the gradient is 0 (discretization) |
| 3 | "Make it differentiable." | **each point = a Gaussian**: integrate with the CDF into bins; the role of σ; σ→0 recovers hard |
| 4 | "What's the continuous version?" | KDE, bandwidth (Silverman), log-likelihood |
| 5 | "Which loss would you put between two distributions?" | soft-hist L1/KL, 1D Wasserstein (sorting), MMD (Gaussian kernel) |
| 6 | "Train a network with it." | a generator matching a target distribution; a learnable tone curve matching an image histogram |
| 7 | "Where else do you see 'points as Gaussians'?" | keypoint heatmap, density maps (crowd counting), soft-argmax, Gaussian splatting |

**Notation used throughout.**
- Samples $x = (x_1,\dots,x_N)\in\mathbb R^N$ (1-D unless stated), treated as i.i.d. draws from an unknown density $p$.
- Range $[lo, hi]$ split into $K$ equal bins of width $w = (hi-lo)/K$; edges $e_k = lo + k\,w$ for $k=0,\dots,K$; bin $k$ (0-based) is $[e_k, e_{k+1})$ with centre $c_k = lo + (k+\tfrac12)w$.
- Histogram $h\in\mathbb R^K$ with $h_k$ = fraction of samples in bin $k$ (a probability, so $\sum_k h_k = 1$); the matching *density* estimate is $h_k/w$.
- $\varphi(t) = e^{-t^2/2}/\sqrt{2\pi}$ and $\Phi(t) = \int_{-\infty}^t\varphi$ are the standard normal pdf and CDF; $\mathcal N(y;\mu,\sigma^2) = \varphi\big((y-\mu)/\sigma\big)/\sigma$.
- $\sigma$ is the kernel width (bandwidth / temperature) of every relaxation in this chapter.

**Learning goals**: be able to walk from Level 0 all the way to Level 6, and at each level explain the trade-offs (bias vs gradient, the choice of σ, computational complexity).
**Estimated time**: 2.5–3 hours.
'''),
    code(r'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import stats

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
print("torch", torch.__version__)


# Reference implementations used by the later tests, so they do not depend on your earlier answers.
def ref_hard_histogram(x, K, lo, hi):
    c, _ = np.histogram(x.detach().numpy(), bins=K, range=(lo, hi))
    return torch.tensor(c / max(c.sum(), 1), dtype=x.dtype)

def ref_w1(a, b):
    return stats.wasserstein_distance(a.detach().numpy(), b.detach().numpy())
'''),
    md(r'''
## Level 0 · Hard histogram (get the simple version right first)

Given values `x: (N,)`, split the interval `[lo, hi)` evenly into `K` bins and return the **probability** of each bin (summing to 1).

Clarify first:
- Is a bin left-closed, right-open? Does `x == hi` count in the last bin? (The last bin of `np.histogram` is **closed**.)
- Out-of-range values: drop them, or clamp them to the two ends?
- Return counts or probability (divide by N, or by the number of in-range values)? Or density (further divide by the bin width)?
- Empty input?

**The bin index formula.** For $x\in[lo, hi)$, $x$ lies in bin $k$ iff $e_k\le x<e_{k+1}$ iff $k \le (x-lo)/w < k+1$, so
$$k(x) = \Big\lfloor \frac{x-lo}{w}\Big\rfloor = \Big\lfloor K\,\frac{x-lo}{hi-lo}\Big\rfloor .$$
At $x = hi$ the formula gives $k = K$ (one past the end); clamping to $K-1$ implements numpy's "last bin is closed" rule. Counting is then `bincount` over these indices, which is $O(N + K)$ time and $O(K)$ extra memory.

**Normalisation choices** (state which one you return): counts $n_k$; probability $h_k = n_k/\sum_j n_j$ (normalised by in-range samples, as here); or density $n_k/(N_{\text{in}}\,w)$, which integrates to 1 over $[lo,hi]$ (numpy's `density=True`).

🗣️ *"I'll follow numpy's convention: bins are half-open except the last one, which includes the right edge; values outside the range are ignored, and I'll return probabilities normalized by the number of in-range values, guarding against an empty input."*
'''),
    ex(r'''
def hard_histogram(x, K, lo, hi):
    """x: (N,) float. K equal-width bins over [lo, hi]; last bin includes hi (numpy convention).
    Values outside [lo, hi] are ignored. Return probabilities (K,) summing to 1
    (all zeros if no value is in range)."""
    # TODO
    raise NotImplementedError
''', r'''
def hard_histogram(x, K, lo, hi):
    """x: (N,) float. K equal-width bins over [lo, hi]; last bin includes hi (numpy convention).
    Values outside [lo, hi] are ignored. Return probabilities (K,) summing to 1
    (all zeros if no value is in range)."""
    inside = (x >= lo) & (x <= hi)
    xi = x[inside]
    idx = ((xi - lo) / (hi - lo) * K).floor().long().clamp(max=K - 1)   # x == hi -> last bin
    counts = torch.bincount(idx, minlength=K).to(x.dtype)
    return counts / counts.sum().clamp_min(1)
'''),
    code(r'''
x = torch.randn(1000, dtype=torch.float64)
p = hard_histogram(x, 10, -2.0, 2.0)
ref, _ = np.histogram(x.numpy(), bins=10, range=(-2, 2))
assert_close(p, torch.tensor(ref / ref.sum()))
# edge values
p2 = hard_histogram(torch.tensor([0.0, 1.0, 0.5, 2.0]), 2, 0.0, 1.0)     # 2.0 ignored, 1.0 -> last bin
assert_close(p2, torch.tensor([1 / 3, 2 / 3]))
assert hard_histogram(torch.tensor([5.0]), 3, 0.0, 1.0).sum() == 0          # nothing in range
print("✅ hard_histogram matches np.histogram")
'''),
    md(r'''
## Level 1 · 2D joint histogram → joint probability, marginals, mutual information

For example two channels of an image / corresponding pixels of two frames. Let $a, b\in\mathbb R^N$ be paired samples, and bin both on the same $K$ bins with indices $i_a(n), i_b(n)\in\{0,\dots,K-1\}$.

- **Joint probability**: $P\in\mathbb R^{K\times K}$, $P(i,j) = \frac1N\#\{n: i_a(n)=i,\ i_b(n)=j\}$.
- **Marginals**: $P_A(i) = \sum_j P(i,j)$ (row sums), $P_B(j) = \sum_i P(i,j)$ (column sums). In code, keep them as $(K,1)$ and $(1,K)$ so that $P_A P_B$ broadcasts to the $(K,K)$ outer product.
- **Mutual information** (in nats): $I(A;B)=\sum_{i,j} P(i,j)\log\frac{P(i,j)}{P_A(i)P_B(j)} = \mathrm{KL}\big(P\,\|\,P_A\otimes P_B\big)\ge 0$, a classic similarity measure in multimodal registration because it rewards any functional relationship between intensities, not only a linear one.

Two sanity values you should be able to derive:
1. **Independent** $A, B$: $P = P_A\otimes P_B$, every log term is $\log 1 = 0$, so $I = 0$. The *plug-in* estimate from finite $N$ is slightly positive; its bias is approximately $(K-1)^2/(2N)$ (Miller–Madow), i.e. $49/40000\approx 0.0012$ nats in the test below.
2. **Identical** $A = B$ with $K$ equiprobable bins: $P$ is diagonal with $P(i,i) = 1/K$ and $P_A(i)=P_B(i)=1/K$, so $I = \sum_i \frac1K \log\frac{1/K}{1/K^2} = \log K$ (in general $I(A;A) = H(A)$).

Trick: flatten the 2D bin index into 1D as `ia * K + ib` (a bijection $\{0..K-1\}^2\to\{0..K^2-1\}$, row-major), then `bincount(minlength=K*K)`, and finally `view(K, K)`.
⚠️ Convention $0\log 0 = 0$ (the limit of $t\log t$ as $t\to 0^+$): sum only over cells with $P(i,j)>0$. Whenever $P(i,j)>0$ both marginals are also $>0$, so the remaining logs are finite.
'''),
    ex(r'''
def joint_histogram(a, b, K, lo, hi):
    """a, b: (N,) values in [lo, hi] (clamp anything outside). Return (K, K) joint probability."""
    # TODO
    raise NotImplementedError

def mutual_information(P):
    """P: (K, K) joint probability. Return I(A;B) in nats (0 log 0 = 0)."""
    # TODO
    raise NotImplementedError
''', r'''
def joint_histogram(a, b, K, lo, hi):
    """a, b: (N,) values in [lo, hi] (clamp anything outside). Return (K, K) joint probability."""
    def to_idx(v):
        return ((v.clamp(lo, hi) - lo) / (hi - lo) * K).floor().long().clamp(0, K - 1)
    flat = to_idx(a) * K + to_idx(b)
    counts = torch.bincount(flat, minlength=K * K).to(a.dtype).view(K, K)
    return counts / counts.sum()

def mutual_information(P):
    """P: (K, K) joint probability. Return I(A;B) in nats (0 log 0 = 0)."""
    Pa = P.sum(1, keepdim=True)
    Pb = P.sum(0, keepdim=True)
    nz = P > 0
    return (P[nz] * (P[nz].log() - (Pa * Pb).expand_as(P)[nz].log())).sum()
'''),
    code(r'''
torch.manual_seed(0)
a = torch.rand(20000, dtype=torch.float64)
P_ind = joint_histogram(a, torch.rand(20000, dtype=torch.float64), 8, 0.0, 1.0)
P_dep = joint_histogram(a, a, 8, 0.0, 1.0)
ref, _, _ = np.histogram2d(a.numpy(), a.numpy(), bins=8, range=[[0, 1], [0, 1]])
assert_close(P_dep, torch.tensor(ref / ref.sum()))
mi_ind, mi_dep = mutual_information(P_ind).item(), mutual_information(P_dep).item()
print(f"MI independent ~ {mi_ind:.4f}, MI identical = {mi_dep:.4f} (log 8 = {math.log(8):.4f})")
assert mi_ind < 0.01 and abs(mi_dep - math.log(8)) < 0.01
print("✅ joint histogram + mutual information")
'''),
    md(r'''
## Level 2 · "Can we put this in a loss?" -- why not

**Claim.** Each $h_k$ is a piecewise-constant function of every input $x_i$, so $\partial h_k/\partial x_i = 0$ for almost every $x$, and is undefined on a set of measure zero.

**Proof.** Write the hard histogram with indicator functions:
$$h_k(x) = \frac1N\sum_{i=1}^N \mathbb 1\big[e_k\le x_i<e_{k+1}\big].$$
1. Fix all samples except $x_i$. As a function of $x_i$, the $i$-th term is a step function that equals $1/N$ on $[e_k, e_{k+1})$ and $0$ elsewhere; the other terms do not depend on $x_i$.
2. On each open interval between consecutive edges the step function is constant, hence differentiable with derivative $0$.
3. At the $K+1$ edges it jumps by $\pm 1/N$, so it is not differentiable there; the edges form a finite set, which has Lebesgue measure zero.
4. For any loss $L(h)$, the chain rule gives $\partial L/\partial x_i = \sum_k \frac{\partial L}{\partial h_k}\frac{\partial h_k}{\partial x_i} = 0$ wherever the derivative exists. If $x$ comes from a network with continuous output distribution, it lands exactly on an edge with probability 0, so gradient descent sees $0$ every step. ∎

(In the sense of distributions, $\frac{d}{dx_i}\mathbb 1[e_k\le x_i<e_{k+1}] = \delta(x_i-e_k)-\delta(x_i-e_{k+1})$: all the "information" sits in Dirac spikes at the edges. Level 3 smooths exactly these spikes.)

How this shows up in code:
- `floor` has autograd derivative 0 everywhere (PyTorch returns the a.e. value);
- `bincount` outputs integer counts and **cuts the computation graph** (integer tensors cannot require grad);
- `(x >= e_k) & (x < e_{k+1})` followed by `.float().sum()` also yields `requires_grad=False`, because comparisons produce booleans.

Using it as a loss, the network receives no signal at all. Let's verify below.
'''),
    code(r'''
x = torch.randn(100, requires_grad=True)
edges = torch.linspace(-2, 2, 11)
hist_via_compare = ((x[:, None] >= edges[:-1]) & (x[:, None] < edges[1:])).float().sum(0)
print("requires_grad of compare-based histogram:", hist_via_compare.requires_grad)
hist_via_floor = F.one_hot(((x + 2) / 4 * 10).floor().long().clamp(0, 9), 10).float().sum(0)
print("requires_grad of floor-based histogram:", hist_via_floor.requires_grad)
y = ((x + 2) / 4 * 10).floor()             # floor itself is "differentiable" but gradient is 0
y.sum().backward()
print("grad of floor wrt x (all zeros):", x.grad.abs().max().item())
assert not hist_via_compare.requires_grad and x.grad.abs().max() == 0
'''),
    md(r'''
### 🗣️ How to say it in the interview
> "Not directly. Binning is a piecewise-constant function of the inputs — `floor` and comparisons have zero gradient almost everywhere, and `bincount` isn't differentiable at all — so the network would get no learning signal. We need a continuous relaxation: instead of assigning each sample to exactly one bin, spread it over nearby bins with a smooth kernel. If I treat each sample as a small Gaussian, the probability mass that falls in bin k is a difference of Gaussian CDFs, which is smooth in the sample position."
'''),
    md(r'''
## Level 3 · Soft histogram: each point = a Gaussian

**Model.** Replace the point $x_i$ by a random variable $X_i = x_i + \sigma\varepsilon$ with $\varepsilon\sim\mathcal N(0,1)$, i.e. a Gaussian "blob" $\mathcal N(x_i,\sigma^2)$, and let $m_{ik}$ be the probability mass of that blob inside bin $k=[e_k, e_{k+1})$.

**Derivation of the bin mass.**
$$m_{ik} = P\big(e_k\le x_i+\sigma\varepsilon< e_{k+1}\big) = P\Big(\tfrac{e_k-x_i}{\sigma}\le\varepsilon<\tfrac{e_{k+1}-x_i}{\sigma}\Big) = \Phi\!\Big(\frac{e_{k+1}-x_i}{\sigma}\Big) - \Phi\!\Big(\frac{e_k-x_i}{\sigma}\Big),$$
and the soft histogram is the sample average $h_k = \frac1N\sum_i m_{ik}$. Equivalently, $m_{ik} = \big(\mathbb 1_{[e_k,e_{k+1})} * \mathcal N(\cdot\,;0,\sigma^2)\big)(x_i)$: the hard indicator of Level 2 convolved with a Gaussian, which is why it becomes smooth.

**Properties (each follows in one or two lines).**
1. **Gradient.** By the chain rule with $\Phi' = \varphi$ and $\frac{\partial}{\partial x_i}\frac{e-x_i}{\sigma} = -\frac1\sigma$:
   $$\frac{\partial m_{ik}}{\partial x_i} = \frac1\sigma\Big[\varphi\Big(\frac{e_k-x_i}{\sigma}\Big) - \varphi\Big(\frac{e_{k+1}-x_i}{\sigma}\Big)\Big].$$
   It is $C^\infty$ and nonzero except at the bin centre ($\varphi$ is even, so the two terms cancel exactly when $x_i = c_k$). It is non-negligible only when $x_i$ is within about $3\sigma$ of an edge of bin $k$, because $\varphi(3)\approx 0.0044$. This is the Dirac pair $\delta(x_i-e_k)-\delta(x_i-e_{k+1})$ of Level 2, smoothed into two Gaussian bumps of width $\sigma$.
2. **Mass conservation (telescoping).** $\sum_{k=0}^{K-1} m_{ik} = \Phi\big(\frac{hi-x_i}{\sigma}\big)-\Phi\big(\frac{lo-x_i}{\sigma}\big)\le 1$: the intermediate edges cancel, so only the mass that leaves $[lo,hi]$ is lost. Pass `normalize=True` to renormalise to 1 (Level 6 shows when this is a bad idea).
3. **Limit σ→0 recovers the hard histogram.** Let $\sigma\to 0^+$ with $x_i$ fixed.
   - If $e_k<x_i<e_{k+1}$: $\frac{e_{k+1}-x_i}{\sigma}\to+\infty$ and $\frac{e_k-x_i}{\sigma}\to-\infty$, so $m_{ik}\to 1-0 = 1$.
   - If $x_i<e_k$ (or $x_i> e_{k+1}$): both arguments go to $+\infty$ (or both to $-\infty$), so $m_{ik}\to 0$.
   - If $x_i = e_k$ exactly: $\Phi(0)=\tfrac12$, so the sample is split half/half between bins $k-1$ and $k$. This differs from numpy's half-open rule, but only on a measure-zero set.

   Rate: if $d_i$ is the distance from $x_i$ to the nearest edge, $|m_{ik}-\mathbb 1[x_i\in\text{bin}_k]|\le 2\Phi(-d_i/\sigma)\le e^{-d_i^2/(2\sigma^2)}$, using the standard tail bound $\Phi(-t)\le\tfrac12 e^{-t^2/2}$ for $t\ge 0$. The gradient does **not** converge to anything useful: it becomes a spike of height $\varphi(0)/\sigma = 1/(\sigma\sqrt{2\pi})$ at the edges and $\approx 0$ everywhere else.
4. **Bias–gradient trade-off.** Larger $\sigma$ means more samples lie within $3\sigma$ of an edge and receive gradient, but $\mathbb E[h_k]$ becomes the bin mass of $p*\mathcal N(0,\sigma^2)$ instead of $p$, a blurred target (bias). A common heuristic, not a theorem: $\sigma\approx$ 0.5–1 bin widths.
5. **Cost.** $O(NK)$ time and $O(NK)$ memory for the $(N, K+1)$ CDF matrix; chunk over samples if $N$ is large, or evaluate only the $\approx 6\sigma/w + 2$ bins near each sample.

**Worked numbers** (one sample $x_i = 0.3$, one bin $[0,1)$):

| $\sigma$ | $m = \Phi(0.7/\sigma) - \Phi(-0.3/\sigma)$ | $\partial m/\partial x_i = \frac1\sigma[\varphi(-0.3/\sigma)-\varphi(0.7/\sigma)]$ |
|---|---|---|
| 0.1 | $\Phi(7)-\Phi(-3) = 0.99865$ (≈ hard value 1) | $10\,[\varphi(3)-\varphi(7)] = 0.0443$ (tiny) |
| 0.5 | $\Phi(1.4)-\Phi(-0.6) = 0.64499$ (biased) | $2\,[\varphi(0.6)-\varphi(1.4)] = 0.3670$ (useful) |

The positive gradient says "moving the sample right (towards the bin centre 0.5) puts more mass in the bin", which is correct.

**Two other relaxations.**
- **Soft assignment**: evaluate the Gaussian at the bin *centres* and normalise per sample, $a_{ik} = \operatorname{softmax}_k\big(-\frac{(x_i-c_k)^2}{2\sigma^2}\big)$. Each row sums to 1 by construction. As $\sigma\to0$ the softmax becomes a one-hot at the nearest centre, and for equal-width bins the nearest centre is the centre of the bin containing $x_i$, so it also recovers the hard histogram for in-range samples (out-of-range samples go to an edge bin).
- **Linear (triangular) kernel**: with continuous index $t = (x_i-lo)/w - \tfrac12$ (centre $c_k$ sits at $t=k$), give weight $1-(t-\lfloor t\rfloor)$ to bin $\lfloor t\rfloor$ and $t-\lfloor t\rfloor$ to bin $\lfloor t\rfloor+1$. The weights sum to 1, are continuous in $x_i$, and have derivative $\pm1/w$ almost everywhere. This is 1-D bilinear splatting, the same weights as bilinear interpolation (Chapter 16), and each sample touches only 2 bins ($O(N)$ instead of $O(NK)$).
'''),
    ex(r'''
def soft_histogram(x, K, lo, hi, sigma, normalize=False):
    """x: (N,) float. Gaussian-CDF soft histogram over K equal bins in [lo, hi].
    Return (K,) = mean over samples of the Gaussian mass in each bin.
    If normalize=True, divide by the total (so it sums to 1)."""
    # TODO
    raise NotImplementedError

def soft_assignment_histogram(x, K, lo, hi, sigma):
    """Variant: weights proportional to exp(-(x - c_k)^2 / (2 sigma^2)) over bin centers c_k,
    normalized per sample (softmax over bins), then averaged over samples. Returns (K,) summing to 1."""
    # TODO
    raise NotImplementedError

def linear_soft_histogram(x, K, lo, hi):
    """Triangular kernel: each sample splits its unit mass between the two nearest bin centers
    (linear weights), clamped at the ends. Returns (K,) summing to 1. Differentiable a.e."""
    # TODO
    raise NotImplementedError
''', r'''
def soft_histogram(x, K, lo, hi, sigma, normalize=False):
    """x: (N,) float. Gaussian-CDF soft histogram over K equal bins in [lo, hi].
    Return (K,) = mean over samples of the Gaussian mass in each bin.
    If normalize=True, divide by the total (so it sums to 1)."""
    edges = torch.linspace(lo, hi, K + 1, dtype=x.dtype, device=x.device)       # (K+1,)
    cdf = torch.special.ndtr((edges[None, :] - x[:, None]) / sigma)             # (N, K+1)
    mass = cdf[:, 1:] - cdf[:, :-1]                                              # (N, K)
    h = mass.mean(0)
    return h / h.sum().clamp_min(1e-12) if normalize else h

def soft_assignment_histogram(x, K, lo, hi, sigma):
    """Variant: weights proportional to exp(-(x - c_k)^2 / (2 sigma^2)) over bin centers c_k,
    normalized per sample (softmax over bins), then averaged over samples. Returns (K,) summing to 1."""
    w = (hi - lo) / K
    centers = lo + w * (torch.arange(K, dtype=x.dtype, device=x.device) + 0.5)
    logits = -(x[:, None] - centers[None, :]) ** 2 / (2 * sigma ** 2)
    return logits.softmax(dim=1).mean(0)

def linear_soft_histogram(x, K, lo, hi):
    """Triangular kernel: each sample splits its unit mass between the two nearest bin centers
    (linear weights), clamped at the ends. Returns (K,) summing to 1. Differentiable a.e."""
    w = (hi - lo) / K
    pos = ((x - lo) / w - 0.5).clamp(0, K - 1)              # continuous index in center units
    i0 = pos.floor().clamp(max=K - 2).long() if K > 1 else torch.zeros_like(pos, dtype=torch.long)
    frac = pos - i0.to(x.dtype)
    h = torch.zeros(K, dtype=x.dtype, device=x.device)
    h = h.index_add(0, i0, 1 - frac)
    if K > 1:
        h = h.index_add(0, i0 + 1, frac)
    return h / x.shape[0]
'''),
    code(r'''
torch.manual_seed(0)
x = (torch.randn(2000, dtype=torch.float64) * 0.6).clamp(-1.9, 1.9)
# sigma -> 0 recovers the hard histogram
assert_close(soft_histogram(x, 10, -2.0, 2.0, sigma=1e-6), ref_hard_histogram(x, 10, -2.0, 2.0), atol=1e-3, rtol=0)
# mass conservation: total = fraction of Gaussian mass inside [lo, hi]
h = soft_histogram(x, 10, -2.0, 2.0, sigma=0.2)
inside = (torch.special.ndtr((2.0 - x) / 0.2) - torch.special.ndtr((-2.0 - x) / 0.2)).mean()
assert_close(h.sum(), inside)
assert abs(soft_histogram(x, 10, -2.0, 2.0, 0.2, normalize=True).sum().item() - 1) < 1e-12
# variants sum to 1
assert abs(soft_assignment_histogram(x, 10, -2.0, 2.0, 0.2).sum().item() - 1) < 1e-12
assert abs(linear_soft_histogram(x, 10, -2.0, 2.0).sum().item() - 1) < 1e-12
# linear kernel: a sample exactly at a bin center puts all its mass there
lh = linear_soft_histogram(torch.tensor([-1.8, 0.2], dtype=torch.float64), 10, -2.0, 2.0)   # centers -1.8 and 0.2
assert_close(lh[[0, 5]], torch.tensor([0.5, 0.5], dtype=torch.float64))
# gradients exist and match finite differences
xs = torch.randn(7, dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(lambda v: soft_histogram(v, 6, -2.0, 2.0, 0.3), (xs,))
assert torch.autograd.gradcheck(lambda v: soft_assignment_histogram(v, 6, -2.0, 2.0, 0.3), (xs,))
print("✅ soft histograms: sigma->0 limit, mass conservation, gradcheck")
'''),
    code(r'''
# Worked example from the markdown: one sample x = 0.3, one bin [0, 1).
# Closed-form mass and gradient vs autograd; self-contained (does not use your exercise code).
for s, m_expected, g_expected in [(0.1, 0.99865, 0.0443), (0.5, 0.64499, 0.3670)]:
    xi = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    m = torch.special.ndtr((1.0 - xi) / s) - torch.special.ndtr((0.0 - xi) / s)
    m.backward()
    phi = lambda t: math.exp(-t * t / 2) / math.sqrt(2 * math.pi)
    g_formula = (phi((0.0 - 0.3) / s) - phi((1.0 - 0.3) / s)) / s       # (1/sigma)[phi(left) - phi(right)]
    print(f"sigma={s}: mass {m.item():.5f}, dm/dx autograd {xi.grad.item():.4f}, formula {g_formula:.4f}")
    assert abs(m.item() - m_expected) < 1e-5 and abs(xi.grad.item() - g_formula) < 1e-12
    assert abs(g_formula - g_expected) < 1e-4
'''),
    md(r'''
### Effect of σ (bias vs gradient)
Printed below, for $N=4000$ standard-normal samples and 10 bins of width $w=0.4$ on $[-2,2]$:
- **Bias**: $\|h_\sigma - h_{\text{hard}}\|_1$, which grows with σ because $h_\sigma$ estimates the bin masses of the blurred density $p*\mathcal N(0,\sigma^2)$ rather than of $p$.
- **Gradient coverage**: the fraction of samples with $|\partial h_0/\partial x_i|>10^{-8}$. By property 1 above, sample $i$ influences bin 0 only through $\varphi$ evaluated at its distance to the two edges of bin 0 (divided by σ), so coverage grows roughly like the fraction of samples within a few σ of those edges. With `normalize=True` a sample also influences $h_0$ through the normaliser $\sum_k h_k$, which by the telescoping property depends only on its distance to $lo$ and $hi$, so it does not change this picture. Once σ is comparable to the range, essentially every sample is "near" an edge and coverage approaches 1.
'''),
    code(r'''
x = torch.randn(4000, dtype=torch.float64).clamp(-1.99, 1.99)
hard = ref_hard_histogram(x, 10, -2.0, 2.0)
for s in [0.02, 0.1, 0.4, 1.0]:
    xv = x.clone().requires_grad_()
    hs = soft_histogram(xv, 10, -2.0, 2.0, s, normalize=True)
    hs[0].backward()                       # how many samples can influence the first bin?
    frac = (xv.grad.abs() > 1e-8).double().mean().item()
    print(f"sigma={s:<5} L1 bias vs hard = {(hs.detach() - hard).abs().sum():.3f} | samples with nonzero grad to bin 0: {frac:.2f}")
'''),
    md(r'''
### Follow-up: want the exact hard histogram in the forward pass but gradients in the backward pass? → Straight-Through Estimator
`h = hard.detach() + soft - soft.detach()`.
- **Forward**: numerically `soft - soft.detach()` is exactly 0 (same tensor values), so `h == hard`.
- **Backward**: `detach()` has zero Jacobian, so $\partial h/\partial x = 0 + \partial\,\text{soft}/\partial x - 0 = \partial\,\text{soft}/\partial x$.
- **What is approximated**: the true gradient of the hard histogram is 0 a.e. (Level 2), so the STE gradient is not the gradient of the forward value; it is a *biased surrogate*, the gradient of a nearby smooth function. It works well when σ is small enough that `soft` ≈ `hard`. Same idea as the codebook lookup in VQ-VAE and the "straight-through" (hard) Gumbel-softmax.
'''),
    ex(r'''
def ste_histogram(x, K, lo, hi, sigma):
    """Forward value == hard_histogram(x); gradient == gradient of soft_histogram(..., normalize=True)."""
    # TODO
    raise NotImplementedError
''', r'''
def ste_histogram(x, K, lo, hi, sigma):
    """Forward value == hard_histogram(x); gradient == gradient of soft_histogram(..., normalize=True)."""
    soft = soft_histogram(x, K, lo, hi, sigma, normalize=True)
    hard = hard_histogram(x.detach(), K, lo, hi)
    return hard + soft - soft.detach()
'''),
    code(r'''
x1 = torch.randn(50, dtype=torch.float64).clamp(-1.9, 1.9).requires_grad_()
h = ste_histogram(x1, 8, -2.0, 2.0, 0.2)
assert_close(h.detach(), ref_hard_histogram(x1.detach(), 8, -2.0, 2.0))
w = torch.randn(8, dtype=torch.float64)
(h * w).sum().backward(); g_ste = x1.grad.clone(); x1.grad = None
(soft_histogram(x1, 8, -2.0, 2.0, 0.2, normalize=True) * w).sum().backward()
assert_close(g_ste, x1.grad)
print("✅ straight-through histogram")
'''),
    md(r'''
## Level 4 · The continuous version: Kernel Density Estimation (KDE)

**Definition.** The Gaussian KDE with bandwidth $\sigma$ is
$$\hat p_\sigma(y) = \frac1N\sum_{i=1}^N \mathcal N(y;\,x_i,\,\sigma^2) = \frac{1}{N\sigma}\sum_{i=1}^N \varphi\Big(\frac{y-x_i}{\sigma}\Big),$$
i.e. the empirical distribution $\frac1N\sum_i\delta_{x_i}$ convolved with $\mathcal N(0,\sigma^2)$. It is a valid density (non-negative, integrates to 1) and is smooth in both $y$ and the samples $x_i$.

**Why it is the limit of the soft histogram.** The soft-histogram *density* in bin $k$ is
$$\frac{h_k}{w} = \frac1N\sum_i \frac1w\int_{e_k}^{e_{k+1}}\mathcal N(t;\,x_i,\sigma^2)\,dt .$$
By the mean-value theorem each integral equals $w\,\mathcal N(t^*;x_i,\sigma^2)$ for some $t^*\in[e_k,e_{k+1}]$; as $w\to 0$ with $y\in$ bin $k$, $t^*\to y$, so $h_k/w\to\hat p_\sigma(y)$. Infinitely fine bins of the soft histogram give the KDE.

**Bandwidth: where the $N^{-1/5}$ comes from.** Assume $p$ is twice differentiable. For a kernel $K$ with $\int K = 1$, $\int tK(t)\,dt = 0$, $\mu_2 = \int t^2K(t)\,dt$, $R(K) = \int K^2$:
1. Bias: $\mathbb E\,\hat p_\sigma(y) = (p*K_\sigma)(y) = p(y) + \tfrac12\sigma^2\mu_2\,p''(y) + O(\sigma^4)$ (Taylor-expand $p(y-\sigma t)$ inside the convolution; the first-order term vanishes by symmetry).
2. Variance: $\operatorname{Var}\hat p_\sigma(y) = \frac{R(K)\,p(y)}{N\sigma} + O(1/N)$ (it is an average of $N$ i.i.d. terms, each with second moment $\approx p(y)R(K)/\sigma$).
3. Integrating squared bias plus variance gives the asymptotic mean integrated squared error $\text{AMISE}(\sigma) = \tfrac14\sigma^4\mu_2^2R(p'') + \frac{R(K)}{N\sigma}$.
4. Setting $d\,\text{AMISE}/d\sigma = \sigma^3\mu_2^2R(p'') - \frac{R(K)}{N\sigma^2} = 0$ gives $\sigma^* = \Big(\frac{R(K)}{\mu_2^2\,R(p'')\,N}\Big)^{1/5}\propto N^{-1/5}$.
5. **Normal reference rule**: for the Gaussian kernel $R(K) = \frac{1}{2\sqrt\pi}$, $\mu_2 = 1$; if $p = \mathcal N(\mu, s^2)$ then $R(p'') = \frac{3}{8\sqrt\pi\,s^5}$, giving $\sigma^* = (4/3)^{1/5}\,s\,N^{-1/5}\approx 1.06\,s\,N^{-1/5}$.

The two rules of thumb are variants of step 5 (heuristics, optimal only for Gaussian data):
- **Scott** (scipy's default, 1-D form): $\sigma = \hat s\,N^{-1/5}$ with $\hat s$ the unbiased sample standard deviation (the constant 1.06 rounded to 1; in $d$ dimensions the factor is $N^{-1/(d+4)}$).
- **Silverman**: $\sigma = 0.9\min(\hat s, \text{IQR}/1.34)\,N^{-1/5}$. $\text{IQR}/1.34$ is a robust estimate of $s$ (for a normal, IQR $= 1.349\,s$), which is not inflated by outliers or by the spread between modes; the smaller constant 0.9 deliberately undersmooths a little so that bimodal densities are not merged.

**Numerically stable log-density.** With $a_i(y) = -\tfrac12\big(\tfrac{y-x_i}{\sigma}\big)^2 - \log\sigma - \tfrac12\log 2\pi = \log\mathcal N(y;x_i,\sigma^2)$,
$$\log\hat p_\sigma(y) = \log\sum_i e^{a_i(y)} - \log N = \operatorname{logsumexp}_i\,a_i(y) - \log N .$$
`logsumexp` subtracts $m=\max_i a_i$ first: $\log\sum_i e^{a_i} = m + \log\sum_i e^{a_i-m}$, and the largest summand is $e^0 = 1$, so the inner sum lies in $[1, N]$ and can neither underflow nor overflow (Chapter 03). Without it, a query at $y = 60$ with $\sigma = 0.1$ has $z\approx 600$, $e^{-z^2/2} = e^{-180000}$ underflows to 0 in float64 and you get $\log 0 = -\infty$. Cost: $O(MN)$ time and memory for $M$ queries.

"Each point is a Gaussian" in 2D is Gaussian splatting / density maps (Level 7).
'''),
    ex(r'''
def kde_log_density(query, samples, sigma):
    """query: (M,), samples: (N,). Return log p_hat(query) (M,) for a Gaussian KDE with bandwidth sigma.
    Use logsumexp (no underflow for far-away queries)."""
    # TODO
    raise NotImplementedError

def scott_bandwidth(samples):
    """Scott's rule for 1-D: std (unbiased) * N^(-1/5)."""
    # TODO
    raise NotImplementedError
''', r'''
def kde_log_density(query, samples, sigma):
    """query: (M,), samples: (N,). Return log p_hat(query) (M,) for a Gaussian KDE with bandwidth sigma.
    Use logsumexp (no underflow for far-away queries)."""
    N = samples.shape[0]
    z = (query[:, None] - samples[None, :]) / sigma                                 # (M, N)
    log_k = -0.5 * z ** 2 - math.log(sigma) - 0.5 * math.log(2 * math.pi)
    return torch.logsumexp(log_k, dim=1) - math.log(N)

def scott_bandwidth(samples):
    """Scott's rule for 1-D: std (unbiased) * N^(-1/5)."""
    return samples.std(unbiased=True) * samples.shape[0] ** (-1 / 5)
'''),
    code(r'''
torch.manual_seed(0)
s = torch.randn(500, dtype=torch.float64)
q = torch.linspace(-3, 3, 13, dtype=torch.float64)
bw = scott_bandwidth(s)
ref = stats.gaussian_kde(s.numpy())                       # scipy uses Scott's rule by default
assert_close(kde_log_density(q, s, bw.item()), torch.tensor(ref.logpdf(q.numpy())), atol=1e-10, rtol=1e-8)
far = kde_log_density(torch.tensor([60.0], dtype=torch.float64), s, 0.1)
assert torch.isfinite(far).all(), "logsumexp must avoid -inf for far queries"
print("✅ KDE log density matches scipy.gaussian_kde; far query log p =", far.item())
'''),
    md(r'''
## Level 5 · Which loss between two distributions?

Setting: samples $x_1..x_N\sim P$ (generated) and $y_1..y_M\sim Q$ (target), independent. $x_{(1)}\le\dots\le x_{(N)}$ denotes the sorted sample (order statistics).

| Loss | Formula / approach | Pros | Cons |
|---|---|---|---|
| soft-histogram L1/L2 | $\|h_\sigma(x) - h_\sigma(y)\|$ | intuitive, continuous with the original question | a sample gets gradient only if it is within ~3σ of a bin edge inside $[lo,hi]$; the number of bins is $K^D$ in $D$ dimensions |
| KL / JS on histograms | add ε smoothing to avoid $\log 0$ | clear probabilistic meaning | $\mathrm{KL}(h_x\|h_y)=\infty$ if some bin has $h_{y,k}=0<h_{x,k}$; with disjoint supports JS is the constant $\log 2$, so its gradient is 0 |
| **1D Wasserstein-1** | with $N=M$: $\frac1N\sum_i|x_{(i)}-y_{(i)}|$ (**align after sorting**) | no bins, no bandwidth; gradient magnitude $1/N$ per sample however far apart the supports are | 1-D only (in $D$ dimensions use sliced W: random 1-D projections) |
| **MMD** (Gaussian kernel) | $\mathbb E k(x,x') + \mathbb E k(y,y') - 2\mathbb E k(x,y)$ | a direct embodiment of "each point is a Gaussian"; any dimension | $O((N+M)^2 D)$ time; bandwidth must be chosen (sum over several scales); gradient decays like $e^{-d^2/(2\sigma^2)}$ when the two sample sets are $d\gg\sigma$ apart |

### Why 1-D W1 is "sort and match": a proof

**Definition.** $W_1(P,Q) = \min_{\gamma\in\Pi(P,Q)}\mathbb E_{(X,Y)\sim\gamma}|X-Y|$, where $\Pi(P,Q)$ is the set of couplings (joint distributions with marginals $P$ and $Q$).

**Claim.** For two empirical distributions with the same number $N$ of equally weighted atoms, $W_1 = \frac1N\sum_{i=1}^N |x_{(i)}-y_{(i)}|$.

**Proof.**
1. *Reduce to permutations.* A coupling of two uniform $N$-point distributions is an $N\times N$ matrix $\gamma\ge 0$ with all row and column sums $1/N$, i.e. $\frac1N\times$ a doubly stochastic matrix. The cost $\sum_{ij}\gamma_{ij}|x_i-y_j|$ is linear in $\gamma$, so its minimum over this polytope is attained at a vertex, and by the Birkhoff–von Neumann theorem the vertices are the permutation matrices. Hence $W_1 = \min_\pi \frac1N\sum_i|x_i - y_{\pi(i)}|$.
2. *Uncrossing never hurts.* Take $x\le x'$ and $y\le y'$. We show $|x-y|+|x'-y'|\le|x-y'|+|x'-y|$ (the matched-in-order pair is no worse than the crossed pair). Put $a = x-y'$ and $d = x'-y$. Then $b = x-y$ and $c = x'-y'$ both lie in $[a,d]$ and $b+c = a+d$, so $b = \lambda a+(1-\lambda)d$ and $c = (1-\lambda)a+\lambda d$ for some $\lambda\in[0,1]$. Convexity of $f(t) = |t|$ gives $f(b)+f(c)\le\lambda f(a)+(1-\lambda)f(d)+(1-\lambda)f(a)+\lambda f(d) = f(a)+f(d)$. ∎ for the pair.
3. *Conclude.* Start from an optimal permutation. While two pairs are crossed ($x_i<x_j$ but $y_{\pi(i)}>y_{\pi(j)}$), swap their partners; by step 2 the cost does not increase, and each swap strictly reduces the number of inversions of $\pi$, so the process terminates at the sorted matching $x_{(i)}\leftrightarrow y_{(i)}$, which is therefore also optimal. ∎

The same argument works for any convex cost $c(x-y)$, so $W_p^p$ in 1-D is also computed by sorting. In the continuous case this reads $W_1 = \int_0^1|F_P^{-1}(u)-F_Q^{-1}(u)|\,du = \int_{\mathbb R}|F_P(t)-F_Q(t)|\,dt$ (quantile functions $F^{-1}$; for an $N$-point empirical distribution $F^{-1}(u) = x_{(i)}$ for $u\in(\frac{i-1}N,\frac iN]$, which gives the sum above). The second form, the area between the two CDFs, is what `scipy.stats.wasserstein_distance` evaluates, and it also handles $N\ne M$.

**Gradient.** Away from ties the sorting permutation is locally constant, so $\partial W_1/\partial x_{(i)} = \frac1N\operatorname{sign}(x_{(i)}-y_{(i)})$: every sample is pushed towards its matched target quantile with the same magnitude $1/N$, however far away it is. That is the "gradient even with disjoint supports" property. Cost $O(N\log N)$.

### MMD: definition and the biased vs unbiased estimator

Let $k$ be a positive-definite kernel with feature map $\phi$ into a reproducing-kernel Hilbert space $\mathcal H$, so $k(a,b) = \langle\phi(a),\phi(b)\rangle_{\mathcal H}$, and let $\mu_P = \mathbb E_{x\sim P}\phi(x)$ be the *mean embedding*.
$$\mathrm{MMD}^2(P,Q) = \|\mu_P-\mu_Q\|^2_{\mathcal H} = \langle\mu_P,\mu_P\rangle - 2\langle\mu_P,\mu_Q\rangle + \langle\mu_Q,\mu_Q\rangle = \mathbb E\,k(x,x') - 2\,\mathbb E\,k(x,y) + \mathbb E\,k(y,y'),$$
with $x,x'\sim P$, $y,y'\sim Q$ all independent (use linearity: $\langle\mathbb E\phi(x),\mathbb E\phi(y)\rangle = \mathbb E\langle\phi(x),\phi(y)\rangle$). Equivalently $\mathrm{MMD}(P,Q) = \sup_{\|f\|_{\mathcal H}\le 1}\big(\mathbb E_P f-\mathbb E_Q f\big)$. For a *characteristic* kernel such as the Gaussian, $\mathrm{MMD}(P,Q) = 0\iff P = Q$. A sum of Gaussian kernels at several bandwidths is again positive definite and characteristic, and covers several length scales at once.

**Estimators.** Write $S_{XX} = \sum_{i,j}k(x_i,x_j)$ etc.
- *Biased (V-statistic, what `mmd2_gaussian` returns)*: $\widehat{\mathrm{MMD}}^2_b = \frac{S_{XX}}{N^2}+\frac{S_{YY}}{M^2}-\frac{2S_{XY}}{NM} = \big\|\tfrac1N\sum_i\phi(x_i)-\tfrac1M\sum_j\phi(y_j)\big\|^2\ge 0$.
- *Unbiased (U-statistic)*: drop the diagonal terms $i=j$ of the two within-sample sums, $\widehat{\mathrm{MMD}}^2_u = \frac{1}{N(N-1)}\sum_{i\ne j}k(x_i,x_j)+\frac{1}{M(M-1)}\sum_{i\ne j}k(y_i,y_j)-\frac{2}{NM}\sum_{i,j}k(x_i,y_j)$.

**Proof of unbiasedness.** For $i\ne j$, $x_i$ and $x_j$ are independent draws from $P$, so $\mathbb E\,k(x_i,x_j) = \mathbb E\,k(x,x')$; averaging $N(N-1)$ such terms keeps that expectation. Likewise for the $Y$ term, and every cross pair $(x_i,y_j)$ is independent, so $\mathbb E\,k(x_i,y_j) = \mathbb E\,k(x,y)$. By linearity of expectation, $\mathbb E\,\widehat{\mathrm{MMD}}^2_u = \mathrm{MMD}^2$. ∎

**Bias of the V-statistic.** The diagonal terms have $\mathbb E\,k(x_i,x_i) = \mathbb E\,k(x,x)\ne\mathbb E\,k(x,x')$. Counting $N$ diagonal and $N(N-1)$ off-diagonal terms,
$$\mathbb E\,\widehat{\mathrm{MMD}}^2_b = \mathrm{MMD}^2 + \tfrac1N\big(\mathbb E k(x,x)-\mathbb E k(x,x')\big) + \tfrac1M\big(\mathbb E k(y,y)-\mathbb E k(y,y')\big).$$
For a sum of $S$ Gaussian kernels $k(a,a) = S$ is the maximum value of $k$, so the bias is positive and $O(1/N)$. That is why the test below sees a small positive $\widehat{\mathrm{MMD}}^2_b$ for two samples of the *same* distribution, while the unbiased estimate fluctuates around 0 and can be negative. For training, either works in practice; the biased form has the advantage of being non-negative.

### Sliced Wasserstein

$\mathrm{SW}_1(P,Q) = \mathbb E_{\theta\sim\mathrm{Unif}(S^{D-1})}\,W_1\big(\theta^\top_\# P,\ \theta^\top_\# Q\big)$: project both samples onto a random unit direction $\theta$, solve the 1-D problem by sorting, and average over directions (Monte-Carlo with `n_proj` directions, an unbiased estimate of $\mathrm{SW}_1$ for the two empirical distributions). A uniform direction is obtained by normalising a standard Gaussian vector: the isotropic Gaussian is rotation-invariant, so its direction is uniform on the sphere. Cost $O(n_{\text{proj}}\,N\,(D+\log N))$.
'''),
    ex(r'''
def wasserstein1_1d(x, y):
    """x: (N,), y: (N,) equal sizes. W1 between the empirical distributions via sorting."""
    # TODO
    raise NotImplementedError

def mmd2_gaussian(x, y, sigmas=(0.1, 0.5, 1.0, 2.0)):
    """x: (N, D), y: (M, D). Biased MMD^2 with a sum of Gaussian kernels
    k(a, b) = sum_s exp(-||a - b||^2 / (2 s^2)). Returns a scalar >= 0 (up to rounding)."""
    # TODO
    raise NotImplementedError

def sliced_wasserstein(x, y, n_proj=64, generator=None):
    """x, y: (N, D) equal sizes. Average over random unit directions of W1 of the 1-D projections."""
    # TODO
    raise NotImplementedError
''', r'''
def wasserstein1_1d(x, y):
    """x: (N,), y: (N,) equal sizes. W1 between the empirical distributions via sorting."""
    assert x.shape == y.shape
    return (torch.sort(x).values - torch.sort(y).values).abs().mean()

def mmd2_gaussian(x, y, sigmas=(0.1, 0.5, 1.0, 2.0)):
    """x: (N, D), y: (M, D). Biased MMD^2 with a sum of Gaussian kernels
    k(a, b) = sum_s exp(-||a - b||^2 / (2 s^2)). Returns a scalar >= 0 (up to rounding)."""
    def k(a, b):
        d2 = torch.cdist(a, b) ** 2
        return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas)
    return k(x, x).mean() + k(y, y).mean() - 2 * k(x, y).mean()

def sliced_wasserstein(x, y, n_proj=64, generator=None):
    """x, y: (N, D) equal sizes. Average over random unit directions of W1 of the 1-D projections."""
    D = x.shape[1]
    dirs = torch.randn(D, n_proj, generator=generator, dtype=x.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    px, py = x @ dirs, y @ dirs                                   # (N, n_proj)
    return (torch.sort(px, dim=0).values - torch.sort(py, dim=0).values).abs().mean()
'''),
    code(r'''
torch.manual_seed(0)
a = torch.randn(3000, dtype=torch.float64); b = torch.randn(3000, dtype=torch.float64) + 2.0
assert_close(wasserstein1_1d(a, b), torch.tensor(stats.wasserstein_distance(a.numpy(), b.numpy()), dtype=torch.float64))
assert abs(wasserstein1_1d(a, b).item() - 2.0) < 0.1
# disjoint supports: KL of hard histograms is useless, W1 still informative
x2 = torch.randn(400, 2, dtype=torch.float64); y_same = torch.randn(400, 2, dtype=torch.float64); y_far = y_same + 3
m_same, m_far = mmd2_gaussian(x2, y_same).item(), mmd2_gaussian(x2, y_far).item()
print(f"MMD^2 same dist {m_same:.4f}, shifted {m_far:.4f}")
assert m_far > 20 * max(m_same, 1e-4) and m_same > -1e-9
g = torch.Generator().manual_seed(0)
sw_same, sw_far = sliced_wasserstein(x2, y_same, generator=g).item(), sliced_wasserstein(x2, y_far, generator=g).item()
print(f"sliced W1 same {sw_same:.3f}, shifted {sw_far:.3f}")
assert sw_far > 5 * sw_same
print("✅ W1 (sorting) matches scipy; MMD and sliced-W separate distributions")
'''),
    code(r'''
# Worked checks of the two proofs above (self-contained, independent of your exercise code).
import itertools

# (1) Sorted matching is optimal: brute force over all 5! = 120 permutations.
torch.manual_seed(1)
xa, yb = torch.randn(5, dtype=torch.float64), torch.randn(5, dtype=torch.float64) * 2 + 0.5
best = min((xa - yb[list(p)]).abs().mean().item() for p in itertools.permutations(range(5)))
sorted_cost = (xa.sort().values - yb.sort().values).abs().mean().item()
print(f"min over permutations {best:.6f} | sorted matching {sorted_cost:.6f}")
assert abs(best - sorted_cost) < 1e-12

# (2) Biased vs unbiased MMD^2 for two samples of the SAME distribution.
def _k(a, b, sigmas=(0.5, 1.0)):
    d2 = torch.cdist(a, b) ** 2
    return sum(torch.exp(-d2 / (2 * s ** 2)) for s in sigmas)

def _mmd2(x, y, unbiased):
    n, m = x.shape[0], y.shape[0]
    kxx, kyy, kxy = _k(x, x), _k(y, y), _k(x, y)
    if unbiased:
        sxx = (kxx.sum() - kxx.diagonal().sum()) / (n * (n - 1))
        syy = (kyy.sum() - kyy.diagonal().sum()) / (m * (m - 1))
        return sxx + syy - 2 * kxy.mean()
    return kxx.mean() + kyy.mean() - 2 * kxy.mean()

gen1 = torch.Generator().manual_seed(0)
b_vals, u_vals = [], []
for _ in range(200):
    xs_, ys_ = torch.randn(30, 2, generator=gen1, dtype=torch.float64), torch.randn(30, 2, generator=gen1, dtype=torch.float64)
    b_vals.append(_mmd2(xs_, ys_, False).item()); u_vals.append(_mmd2(xs_, ys_, True).item())
b_mean, u_mean = np.mean(b_vals), np.mean(u_vals)
print(f"same distribution, N=M=30, 200 repeats: mean biased {b_mean:.4f} | mean unbiased {u_mean:.4f} "
      f"| min unbiased {min(u_vals):.4f} (can be < 0) | min biased {min(b_vals):.4f} (always >= 0)")
assert min(b_vals) >= -1e-12 and b_mean > 0.02 and abs(u_mean) < 0.01
'''),
    md(r'''
## Level 6 · Actually train a network with it

### 6a · Train a 1D generator to match a target distribution
Generator $G:\ z\sim\mathcal N(0,1)\mapsto x$ (a small MLP), with a bimodal Gaussian mixture as the target. Train it with three different losses: soft-histogram L2, 1D W1, MMD.
Finally evaluate with the **hard** histogram's L1 distance and W1 (evaluation may be non-differentiable, training must be differentiable).

⚠️ **A pitfall worth knowing: escaping mass.** Train the soft-histogram loss with `normalize=True` and the generator is free to push samples **outside** $[lo, hi]$:
1. With normalisation, $\tilde h = h/\sum_k h_k$ depends only on the samples that stay (near) inside the range; a sample far outside contributes ≈ 0 to both numerator and denominator, so it simply drops out of the loss.
2. Therefore any configuration where *some* samples match the target shape and the rest have escaped is (nearly) a minimiser: the loss has no term that penalises losing samples.
3. Once a sample is more than ~3σ outside $[lo,hi]$, its gradient is $\propto\varphi(d/\sigma)/\sigma\approx 0$ (property 1 of Level 3), so nothing ever pulls it back.

With the settings of the exercise below (seed 0), `normalize=True` ended with about 47% of the generated samples outside $[-3,3]$ and a hard W1 of about 2.5. With `normalize=False`, $\sum_k h_k = \frac1N\sum_i[\Phi(\frac{hi-x_i}\sigma)-\Phi(\frac{lo-x_i}\sigma)]$ falls below the target's total whenever mass leaves the range, and the L2 loss penalises that deficit, so W1 drops to about 0.1. (Exact numbers depend on the PyTorch version and seed.)

More generally: **a soft histogram only provides gradient to samples within ~3σ of a bin edge inside the range**, so samples far from the range receive no signal (vanishing gradient). This is exactly the advantage of W1 (gradient magnitude $1/N$ regardless of distance) and, to a lesser extent, of MMD with a wide bandwidth: they still provide gradient when the supports do not overlap. Raising this point proactively in an interview earns bonus points.

**Evaluation vs training.** Train with a differentiable surrogate, but report metrics that do not depend on the surrogate's σ (the hard-histogram L1, and W1 from scipy) on fresh samples, so that the surrogate's bias cannot flatter the result.
'''),
    code(r'''
def sample_target(n, gen=None):
    """n samples from the target mixture 0.5*N(-1.5, 0.3^2) + 0.5*N(1.5, 0.3^2)."""
    comp = torch.randint(0, 2, (n,), generator=gen)
    return (comp.float() * 3 - 1.5) + 0.3 * torch.randn(n, generator=gen)
'''),
    ex(r'''
def train_generator(loss_name, steps=400, batch=512, seed=0):
    """Train a small MLP generator G: (B,1) noise -> (B,) samples to match the target mixture
    0.5*N(-1.5, 0.3^2) + 0.5*N(1.5, 0.3^2). loss_name in {"softhist", "w1", "mmd"}.
    softhist: L2 between soft_histogram(G(z), 40 bins on [-3,3], sigma=0.2, normalize=False)
              and the same soft histogram of target samples. (normalize=False on purpose: see the
              markdown above - with normalization, samples can escape the range for free.)
    Use Adam lr 1e-2. Return the trained generator (nn.Module).
    sample_target(n) (defined in the cell above) draws n samples from the target mixture."""
    # TODO
    raise NotImplementedError
''', r'''
def train_generator(loss_name, steps=400, batch=512, seed=0):
    """Train a small MLP generator G: (B,1) noise -> (B,) samples to match the target mixture
    0.5*N(-1.5, 0.3^2) + 0.5*N(1.5, 0.3^2). loss_name in {"softhist", "w1", "mmd"}.
    softhist: L2 between soft_histogram(G(z), 40 bins on [-3,3], sigma=0.2, normalize=False)
              and the same soft histogram of target samples. (normalize=False on purpose: see the
              markdown above - with normalization, samples can escape the range for free.)
    Use Adam lr 1e-2. Return the trained generator (nn.Module).
    sample_target(n) (defined in the cell above) draws n samples from the target mixture."""
    torch.manual_seed(seed)
    G = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
    opt = torch.optim.Adam(G.parameters(), lr=1e-2)
    for step in range(steps):
        x = G(torch.randn(batch, 1)).squeeze(1)
        y = sample_target(batch)
        if loss_name == "softhist":
            loss = ((soft_histogram(x, 40, -3.0, 3.0, 0.2, normalize=False)
                     - soft_histogram(y, 40, -3.0, 3.0, 0.2, normalize=False)) ** 2).sum()
        elif loss_name == "w1":
            loss = wasserstein1_1d(x, y)
        elif loss_name == "mmd":
            loss = mmd2_gaussian(x[:, None], y[:, None], sigmas=(0.1, 0.3, 1.0))
        else:
            raise ValueError(loss_name)
        opt.zero_grad(); loss.backward(); opt.step()
    return G
'''),
    code(r'''
gen = torch.Generator().manual_seed(123)
y_eval = sample_target(5000, gen)
results = {}
G0 = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
with torch.no_grad():
    x0 = G0(torch.randn(5000, 1, generator=gen)).squeeze(1)
print(f"untrained:  W1 {ref_w1(x0, y_eval):.3f} | hard-hist L1 {(ref_hard_histogram(x0, 40, -3., 3.) - ref_hard_histogram(y_eval, 40, -3., 3.)).abs().sum():.3f}")
for name in ["softhist", "w1", "mmd"]:
    G = train_generator(name)
    with torch.no_grad():
        xg = G(torch.randn(5000, 1, generator=gen)).squeeze(1)
    w1 = ref_w1(xg, y_eval)
    l1 = (ref_hard_histogram(xg, 40, -3., 3.) - ref_hard_histogram(y_eval, 40, -3., 3.)).abs().sum().item()
    results[name] = w1
    print(f"{name:9s}: W1 {w1:.3f} | hard-hist L1 {l1:.3f} | frac in right mode {(xg > 0).float().mean():.2f}")
assert all(v < 0.25 for v in results.values()), results
print("✅ all three differentiable distribution losses train the generator")
'''),
    md(r'''
### 6b · Learn an image tone curve with a histogram loss (vision version)
Target image = source image after an unknown gamma correction $y = x^{\gamma^*}$ (pixel values $x\in(0,1]$). You are given only the **target's histogram** (no pixel correspondences!), and learn $\gamma$ so that the soft histogram matches.

Why this is well posed and how the gradient flows:
1. **Identifiability.** $t\mapsto t^\gamma$ is strictly increasing on $(0,1]$, so it maps quantiles to quantiles: the $q$-quantile of the output is $Q_x(q)^\gamma$. For any quantile value $t\in(0,1)$, $t^\gamma$ is strictly decreasing in $\gamma$, so two different $\gamma$ give different output distributions as long as the source has values in $(0,1)$. Matching the histogram therefore pins down $\gamma$, up to the binning resolution.
2. **Parameterisation.** $\gamma = e^{\ell}$ keeps $\gamma>0$ without constraints and makes steps multiplicative.
3. **Chain rule.** With $u_i = x_i^\gamma$: $\frac{\partial u_i}{\partial\ell} = \gamma\,u_i\log x_i$ (since $\frac{d}{d\gamma}x^\gamma = x^\gamma\log x$ and $\frac{d\gamma}{d\ell}=\gamma$), and $\frac{\partial\mathcal L}{\partial\ell} = \sum_k\frac{\partial\mathcal L}{\partial h_k}\sum_i\frac{\partial h_k}{\partial u_i}\frac{\partial u_i}{\partial\ell}$ with $\partial h_k/\partial u_i$ from Level 3. With the hard histogram the middle factor is 0 a.e., so $\ell$ receives no gradient (checked at the end).
4. σ = 0.02 is about 0.64 of the bin width $1/32$, inside the heuristic range of Level 3.
'''),
    ex(r'''
def fit_gamma_by_histogram(src, target_hist, K=32, sigma=0.02, steps=300, lr=0.05):
    """src: (N,) pixel values in (0, 1]. target_hist: (K,) probabilities over [0, 1].
    Parameterize gamma = exp(log_gamma), init gamma = 1. Minimize L1 between
    soft_histogram(src ** gamma, K, 0, 1, sigma, normalize=True) and target_hist with Adam.
    Return the learned gamma (float)."""
    # TODO
    raise NotImplementedError
''', r'''
def fit_gamma_by_histogram(src, target_hist, K=32, sigma=0.02, steps=300, lr=0.05):
    """src: (N,) pixel values in (0, 1]. target_hist: (K,) probabilities over [0, 1].
    Parameterize gamma = exp(log_gamma), init gamma = 1. Minimize L1 between
    soft_histogram(src ** gamma, K, 0, 1, sigma, normalize=True) and target_hist with Adam.
    Return the learned gamma (float)."""
    log_gamma = torch.zeros((), dtype=src.dtype, requires_grad=True)
    opt = torch.optim.Adam([log_gamma], lr=lr)
    for _ in range(steps):
        h = soft_histogram(src ** log_gamma.exp(), K, 0.0, 1.0, sigma, normalize=True)
        loss = (h - target_hist).abs().sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return log_gamma.exp().item()
'''),
    code(r'''
torch.manual_seed(0)
# a synthetic "image": smooth gradient + blobs, flattened
H = W = 64
yy, xx = torch.meshgrid(torch.linspace(0, 1, H, dtype=torch.float64), torch.linspace(0, 1, W, dtype=torch.float64), indexing="ij")
img = (0.15 + 0.7 * xx * yy + 0.1 * torch.sin(8 * xx)).clamp(0.01, 1.0)
gamma_true = 2.2
target = img ** gamma_true
target_hist = ref_hard_histogram(target.flatten(), 32, 0.0, 1.0)
g_hat = fit_gamma_by_histogram(img.flatten(), target_hist)
print(f"true gamma {gamma_true}, recovered {g_hat:.3f}")
assert abs(g_hat - gamma_true) < 0.15
# hard histogram gives no gradient to gamma
lg = torch.zeros((), dtype=torch.float64, requires_grad=True)
hh = hard_histogram((img.flatten() ** lg.exp()), 32, 0.0, 1.0)
print("hard histogram requires_grad:", hh.requires_grad)
assert not hh.requires_grad
print("✅ gamma recovered from histograms only (no pixel correspondences)")
'''),
    md(r'''
## Level 7 · "Treating points as Gaussians" is everywhere in vision

1. **Keypoint heatmaps** (pose estimation): GT keypoints are rendered as Gaussian heatmaps as regression targets; inference uses argmax (non-differentiable, quantized to whole pixels) or **soft-argmax** (softmax over the heatmap, then take the expected coordinate; differentiable, sub-pixel).
2. **Density map / crowd counting**: place one **normalized** Gaussian at each head position; the sum of the density map = the number of people; the network regresses the density map, and the count = the sum. Note that truncation at the border loses mass → renormalize on the grid.
3. **Gaussian splatting**: 3D/2D Gaussians render images (Chapter 18).
4. **Regression as classification with soft labels**: encode a continuous target (depth, angle, box offset) as a distribution over bins, train with cross-entropy, then decode via the expectation. Examples: Gaussian soft labels over bin centres (as in the exercise below); Distribution Focal Loss, which uses the two-neighbour *linear* soft label (exactly the triangular kernel of Level 3) and decodes by expectation; DORN, which discretises depth into ordinal bins (a related, ordinal-regression variant).

### Soft-argmax, precisely
Notation: heatmap logits $H\in\mathbb R^{h\times w}$ (one keypoint), pixel $j$ at integer coordinates $(x_j, y_j)$ (pixel-centre convention, $x$ = column, $y$ = row), inverse temperature $\beta>0$.
$$p_j = \frac{e^{\beta H_j}}{\sum_l e^{\beta H_l}},\qquad \hat x = \sum_j p_j x_j,\quad \hat y = \sum_j p_j y_j .$$
Because $x_j$ depends only on the column, $\hat x = \sum_{c} c\,\big(\sum_{r}p_{r,c}\big)$: sum $p$ over rows to get the column marginal, then take its mean. That is the $O(hw)$ implementation below.
1. **Gradient.** From $\partial p_i/\partial H_j = \beta\,p_i(\delta_{ij}-p_j)$: $\ \partial\hat x/\partial H_j = \sum_i x_i\,\beta p_i(\delta_{ij}-p_j) = \beta\,p_j\,(x_j-\hat x)$. Raising a logit pulls $\hat x$ towards that pixel, in proportion to its probability and its offset. Hard argmax has gradient 0 a.e. (Level 2 argument again).
2. **Limits.** $\beta\to\infty$: $p$ becomes one-hot at the maximum (if unique), so $\hat x\to$ argmax. $\beta\to 0$: $p$ becomes uniform, so $\hat x\to$ the image centre $(w-1)/2$: a small β (or a flat heatmap) biases the estimate towards the centre.
3. **Why it is sub-pixel exact for a log-Gaussian heatmap.** If $\beta H_j = -\|(x_j,y_j)-\mu\|^2/(2s^2)$ + const, then $p$ is a Gaussian with mean $\mu$ sampled on the integer grid. On an infinite grid its mean equals $\mu$ up to an error of order $s^2e^{-2\pi^2s^2}$ (Poisson summation), with $e^{-2\pi^2s^2}\approx e^{-44}$ for $s=1.5$; truncation by the image border adds an error that is exponentially small in $(d/s)^2$ for a centre at distance $d$ from the border. Both are negligible in the test below.
4. **Failure mode.** With two peaks, $\hat x$ is their probability-weighted *midpoint*, which may lie on neither; soft-argmax assumes a unimodal heatmap.

**Density map normalisation.** A continuous 2-D Gaussian integrates to 1, but its samples on the pixel grid sum to $\sum_{j}\exp(-d_j^2/2\sigma^2)$, which is close to $2\pi\sigma^2$ only for interior points with $\sigma\gtrsim 1$; near the border part of the Gaussian falls off the grid. Dividing each point's kernel by its own grid sum makes every point contribute exactly 1, so `density.sum()` is exactly the count $P$.
'''),
    ex(r'''
def render_density_map(points, H, W, sigma):
    """points: (P, 2) in pixel coords (x, y). Return (H, W) density where each point contributes
    a Gaussian normalized to sum to exactly 1 ON THE GRID (renormalize after truncation),
    so density.sum() == P."""
    # TODO
    raise NotImplementedError

def soft_argmax_2d(heatmaps, beta=1.0):
    """heatmaps: (K, H, W) logits. Return (K, 2) expected (x, y) under softmax(beta * heatmap)."""
    # TODO
    raise NotImplementedError

def encode_soft_label(values, K, lo, hi, sigma):
    """Regression -> classification: values (N,) -> (N, K) soft labels = Gaussian over bin centers,
    normalized per row (use soft_assignment-style softmax)."""
    # TODO
    raise NotImplementedError
''', r'''
def render_density_map(points, H, W, sigma):
    """points: (P, 2) in pixel coords (x, y). Return (H, W) density where each point contributes
    a Gaussian normalized to sum to exactly 1 ON THE GRID (renormalize after truncation),
    so density.sum() == P."""
    ys = torch.arange(H, dtype=points.dtype)[:, None]
    xs = torch.arange(W, dtype=points.dtype)[None, :]
    d2 = (xs[None] - points[:, 0, None, None]) ** 2 + (ys[None] - points[:, 1, None, None]) ** 2   # (P, H, W)
    g = torch.exp(-d2 / (2 * sigma ** 2))
    g = g / g.sum(dim=(1, 2), keepdim=True)
    return g.sum(0)

def soft_argmax_2d(heatmaps, beta=1.0):
    """heatmaps: (K, H, W) logits. Return (K, 2) expected (x, y) under softmax(beta * heatmap)."""
    K, H, W = heatmaps.shape
    p = (beta * heatmaps).reshape(K, -1).softmax(-1).reshape(K, H, W)
    xs = torch.arange(W, dtype=heatmaps.dtype)
    ys = torch.arange(H, dtype=heatmaps.dtype)
    ex_ = (p.sum(1) * xs).sum(-1)              # marginal over rows -> (K, W)
    ey_ = (p.sum(2) * ys).sum(-1)              # marginal over cols -> (K, H)
    return torch.stack([ex_, ey_], -1)

def encode_soft_label(values, K, lo, hi, sigma):
    """Regression -> classification: values (N,) -> (N, K) soft labels = Gaussian over bin centers,
    normalized per row (use soft_assignment-style softmax)."""
    w = (hi - lo) / K
    centers = lo + w * (torch.arange(K, dtype=values.dtype) + 0.5)
    return (-(values[:, None] - centers[None]) ** 2 / (2 * sigma ** 2)).softmax(-1)
'''),
    code(r'''
pts = torch.tensor([[3.0, 4.0], [20.5, 10.25], [0.0, 0.0]], dtype=torch.float64)   # one point at the corner
dm = render_density_map(pts, 16, 24, sigma=2.0)
assert_close(dm.sum(), torch.tensor(3.0, dtype=torch.float64))
# soft-argmax recovers sub-pixel locations from log-Gaussian heatmaps (beta=1, log of a Gaussian)
H, W = 32, 40
true = torch.tensor([[10.3, 7.6], [25.0, 20.5]], dtype=torch.float64)
ys = torch.arange(H, dtype=torch.float64)[:, None]; xs = torch.arange(W, dtype=torch.float64)[None, :]
logits = torch.stack([-((xs - t[0]) ** 2 + (ys - t[1]) ** 2) / (2 * 1.5 ** 2) for t in true])
est = soft_argmax_2d(logits)
assert_close(est, true, atol=1e-3, rtol=0)
# differentiable: gradient reaches the heatmap
lg = logits.clone().requires_grad_(); soft_argmax_2d(lg).sum().backward(); assert lg.grad.abs().sum() > 0
# soft labels: decode by expectation
vals = torch.tensor([0.37, 2.9, -1.2], dtype=torch.float64)
lab = encode_soft_label(vals, 64, -4.0, 4.0, sigma=0.25)
centers = -4.0 + 8.0 / 64 * (torch.arange(64, dtype=torch.float64) + 0.5)
assert_close(lab @ centers, vals, atol=1e-3, rtol=0)
print("✅ density map (sum = count), soft-argmax (sub-pixel), Gaussian soft labels")
'''),
    md(r'''
## "Standard answer roadmap" from easy to deep (follow it in the interview)

1. **Level 0**: get the hard histogram right (boundaries, out-of-range values, empty input, normalization) → test against `np.histogram`.
2. **Level 2**: when asked whether it can be a loss → answer directly "no, piecewise constant / discrete → zero gradient" and **prove it live** (`requires_grad`/`grad`).
3. **Level 3**: propose **each point = a Gaussian**, with bin probability = a CDF difference; state that σ→0 recovers hard, the σ bias/gradient trade-off, and the O(NK) complexity; gradcheck.
4. **Level 4–5**: generalize to KDE (continuous) and distribution distances (W1 by sorting, MMD, sliced W); discuss the pros and cons of each (non-overlapping supports, dimensionality, complexity).
5. **Level 6**: give a training demo, and stress **train with the differentiable surrogate, evaluate with the original discrete metric**.
6. **Level 7**: connect to vision (heatmap / soft-argmax / density map / Gaussian splatting / soft labels) -- show your breadth.

### 🗣️ What you can say to wrap up
> "The general pattern is: when a quantity we care about is discrete — counts, argmax, rounding — we keep the discrete version for evaluation but train on a continuous relaxation: Gaussian kernels for histograms, softmax for argmax, straight-through or Gumbel-softmax for sampling. The relaxation temperature, here σ, trades bias for gradient signal, and it's common to anneal it during training."
'''),
    md(r'''
## Interview follow-up Q&A

<details><summary>1. How do you choose σ? Can it change during training?</summary>

Empirically 0.5–1 times the bin width (a heuristic: below that, samples in the middle of a bin get almost no gradient; above it, neighbouring bins blur together). You can also **anneal** it from large to small: early on a large σ gives every sample a gradient (many samples within 3σ of an edge), later a small σ reduces the bias towards $p*\mathcal N(0,\sigma^2)$. This is the same idea as temperature annealing in Gumbel-softmax. For KDE, σ can be set from the data (Silverman/Scott, derived in Level 4 from the AMISE trade-off $\sigma^4$ bias² vs $1/(N\sigma)$ variance).
</details>

<details><summary>2. What is the difference between evaluating a Gaussian at the bin centers (soft assignment) and integrating with the CDF?</summary>

The CDF-integration version gives "the true mass of the sample's Gaussian inside the bin interval"; as σ→0 it recovers the hard histogram exactly, and the total = the mass inside the range. The center-evaluation version is a softmax over bins, where each sample's total mass is fixed at 1 (out-of-range samples are forcibly assigned to the edge bins); it is simple to implement, and for small σ it is equivalent to nearest-bin assignment.
</details>

<details><summary>3. Why is KL(hist_x || hist_y) not a good loss?</summary>

$\mathrm{KL}(h_x\|h_y) = \sum_k h_{x,k}\log\frac{h_{x,k}}{h_{y,k}}$ is $+\infty$ as soon as some bin has $h_{y,k}=0<h_{x,k}$. When the supports do not overlap, KL is infinite and $\mathrm{JS} = \tfrac12\mathrm{KL}(h_x\|m)+\tfrac12\mathrm{KL}(h_y\|m)$ with $m=\tfrac12(h_x+h_y)$ equals exactly $\log 2$ (on each bin, one of the two is 0 and $m$ is half the other), whatever the distance between the supports, so its gradient is 0 (the classic argument for GAN training instability). Wasserstein still has gradient of magnitude $1/N$ per sample, and MMD keeps a nonzero (if small) gradient. When you need KL, add ε smoothing; note the soft histogram already makes all $h_{y,k}>0$ in exact arithmetic, but they can underflow to 0 far from the samples.
</details>

<details><summary>4. Why can 1D W1 be computed by sorting? Is sorting differentiable?</summary>

1D optimal transport with a convex cost is a monotone matching (the i-th smallest to the i-th smallest), $W_1 = \int_0^1|F_x^{-1}(u)-F_y^{-1}(u)|\,du$. Proof sketch (full version in Level 5): optimal couplings of two uniform $N$-point measures can be taken to be permutations (Birkhoff–von Neumann), and swapping the partners of any crossed pair does not increase $|x-y|+|x'-y'|$ by convexity, so the sorted matching is optimal. Sorting applies a permutation that is locally constant when there are no ties, so the Jacobian of the sorted vector w.r.t. the input is that permutation matrix (differentiable a.e.; at ties it is continuous but not differentiable).
</details>

<details><summary>5. Why do histograms fail in high dimensions? What do you do?</summary>

The number of bins grows exponentially with the dimension and samples become sparse. Use MMD (a kernel method, any dimension), sliced Wasserstein (random projections to 1D), or learn a critic (WGAN). An image color histogram (3D) can use marginal histograms / a low-resolution 3D histogram.
</details>

<details><summary>6. Complexity and memory?</summary>

With $N$ samples, $K$ bins of width $w$, dimension $D$: the soft histogram is $O(NK)$ in time and memory (restricting each sample to the bins within ±3σ gives $O(N(6\sigma/w+2))$); the linear-kernel histogram is $O(N+K)$; KDE at $M$ queries is $O(MN)$; MMD is $O(N^2D)$ time and $O(N^2)$ memory for the kernel matrices (random Fourier features or linear-time block estimators reduce this); 1D W1 is $O(N\log N)$ for the sort; sliced W with $L$ projections is $O(L\,N(D+\log N))$.
</details>

<details><summary>7. Besides the Gaussian relaxation, what other ways are there to make discrete operations differentiable?</summary>

Straight-through estimator, Gumbel-softmax / concrete distribution, REINFORCE (score function estimator, high variance), differentiable sorting (Sinkhorn, NeuralSort), soft-argmax, softplus in place of ReLU, etc.
</details>

<details><summary>8. Why does a density map need to be renormalized on the grid?</summary>

The Gaussian of a point near the border is truncated, so the sum on the grid is < 1 and the count is underestimated; normalizing on the grid (or integrating with the CDF onto pixels) guarantees each point contributes exactly 1.
</details>
'''),
]
