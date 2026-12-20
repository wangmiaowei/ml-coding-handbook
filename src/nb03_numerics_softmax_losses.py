from build import md, code, ex

CELLS = [
    md(r'''
# 03 · Numerics, Softmax & Losses (numerical stability)

> "Numerical behaviour" questions mostly cover: **overflow / underflow, catastrophic cancellation, where to put eps, low precision (fp16/bf16), where NaN comes from**.
> This chapter writes softmax / logsumexp / BCE / CE / variance / Welford all from first principles, and tests them with extreme inputs (±1000, float16, all -inf).

**Learning goals**
1. Remember the range and precision of float32 / float16 / bfloat16 (`torch.finfo`), and be able to predict when `exp` overflows.
2. Write a stable softmax / log_softmax / logsumexp / sigmoid / log-sigmoid / softplus, handling all-`-inf` rows.
3. Write BCE-with-logits and cross-entropy (`ignore_index` + label smoothing + multi-dimensional) matching PyTorch exactly.
4. Understand biased vs unbiased variance, the catastrophic cancellation in $E[x^2]-E[x]^2$, **Welford**, and **Chan's parallel merge** (SyncBatchNorm / streaming statistics).
5. Master eps placement, `log1p/expm1`, `allclose` semantics, finite-difference gradient checks, high-precision accumulation, KL / entropy.

**Estimated time**: 2.5 – 3 hours.
'''),
    code(r'''
import math
import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Floating-point formats cheat sheet (`torch.finfo`)

### 1.1 Representation

A normal binary floating-point number with **precision** $p$ (significand bits, *including* the implicit leading 1) and exponent range $[e_{\min}, e_{\max}]$ is

$$x = (-1)^{s}\cdot(1.b_1b_2\dots b_{p-1})_2\cdot 2^{e},\qquad e_{\min}\le e\le e_{\max}.$$

| dtype | exponent / stored mantissa bits | $p$ | $e_{\min}, e_{\max}$ | max $=(2-2^{1-p})\,2^{e_{\max}}$ | `tiny` $=2^{e_{\min}}$ (smallest normal) | `eps` $=2^{1-p}$ | `exp(x)` overflows for $x>\ln(\max)$ |
|---|---|---|---|---|---|---|---|
| float32 | 8 / 23 | 24 | $-126, 127$ | ~3.4e38 | ~1.2e-38 | ~1.19e-7 | x > ~88.72 |
| float16 | 5 / 10 | 11 | $-14, 15$ | **65504** | ~6.1e-5 | ~9.8e-4 | x > ~11.09 |
| bfloat16 | 8 / 7 | 8 | $-126, 127$ | ~3.4e38 | ~1.2e-38 | **~7.8e-3** | x > ~88.72 |

Below `tiny` come the **subnormal** numbers $(0.b_1\dots b_{p-1})_2\cdot 2^{e_{\min}}$, with uniform spacing $2^{e_{\min}-p+1}$: about $1.4\times10^{-45}$ in float32 and $6\times10^{-8}$ in float16. They extend the range downwards at the cost of relative precision.

### 1.2 Spacing, machine epsilon and rounding

1. **Spacing (ulp).** Inside one binade $[2^e, 2^{e+1})$ consecutive numbers differ by $\text{ulp} = 2^{e}\cdot 2^{1-p}=2^e\cdot\text{eps}$. So the spacing near $x$ lies between $\tfrac12|x|\,\text{eps}$ and $|x|\,\text{eps}$; for example the float32 spacing near $10^8$ is $2^{26}\cdot2^{-23}=8$.
2. **Machine epsilon** `eps` $=2^{1-p}$ is the spacing just above 1 (the distance from 1 to the next float). The **unit roundoff** $u=\text{eps}/2=2^{-p}$ is the worst relative error of round-to-nearest.
3. **The standard model.** IEEE 754 arithmetic computes $+,-,\times,/,\sqrt{\ }$ as if exactly and then rounds to nearest (ties to an even last bit). Barring overflow and underflow,
$$\text{fl}(a \circ b) = (a\circ b)(1+\delta),\qquad |\delta|\le u .$$
Every error analysis in this chapter starts from this one line.
4. **Overflow and underflow of `exp`.** $e^x$ overflows to `inf` iff $x>\ln(\max)$ (88.72 for float32, 11.09 for float16). It becomes subnormal below $x=\ln(\texttt{tiny})\approx-87.3$ (float32) and rounds to exactly 0 below $\ln(2^{-150})\approx-103.97$.

**Worked examples** (all printed by the code cell below).
- float32 `1e4 + 1e-4 == 1e4`: the spacing near $10^4\in[2^{13},2^{14})$ is $2^{13}\cdot2^{-23}=2^{-10}\approx9.8\times10^{-4}$, and $10^{-4}$ is less than half of it, so the sum rounds back to $10^4$. Likewise `1e4 + 0.1` gives $10000.0996$: the increment is rounded to a multiple of $2^{-10}$.
- bfloat16 `256 + 1 == 256`: $p=8$, so the spacing near $256=2^8$ is $2^{8}\cdot2^{-7}=2$. $257$ lies exactly halfway between $256$ and $258$, and ties-to-even picks $256$ (whose last significand bit is 0).
- **fp16**: small range, so activations and gradients easily overflow or underflow (hence loss scaling). **bf16**: the same exponent range as fp32 but $p=8$, i.e. $\log_{10}2^8\approx2.4$ significant decimal digits.
- Rule of thumb: **exp fears large positive numbers (overflow → inf), log fears 0 (→ -inf), division fears 0, and subtracting nearly equal large numbers fears cancellation.**
'''),
    code(r'''
for dt in [torch.float32, torch.float16, torch.bfloat16, torch.float64]:
    fi = torch.finfo(dt)
    print(f"{str(dt):15s} max={fi.max:.3e} tiny={fi.tiny:.3e} eps={fi.eps:.3e}  log(max)={math.log(fi.max):.1f}")
print("exp(89.) fp32 :", torch.exp(torch.tensor(89.0)).item())
print("exp(12.) fp16 :", torch.exp(torch.tensor(12.0, dtype=torch.float16)).item())
print("bf16 256 + 1  :", (torch.tensor(256.0, dtype=torch.bfloat16) + 1).item())
print("fp32 1e4+1e-4 == 1e4 ?", (torch.tensor(1e4) + 1e-4 == torch.tensor(1e4)).item(), "  1e4+0.1 =", (torch.tensor(1e4) + 0.1).item())
print("fp32 spacing near 1e8:", (torch.nextafter(torch.tensor(1e8), torch.tensor(1e9)) - 1e8).item())
print("fp32 exp(-103.) =", torch.exp(torch.tensor(-103.0)).item(), " exp(-104.) =", torch.exp(torch.tensor(-104.0)).item(), "(subnormal, then 0)")
print("fp32 1/0, 0/0, inf-inf:", (torch.tensor(1.0) / 0).item(), (torch.tensor(0.0) / 0).item(), (torch.tensor(float('inf')) - float('inf')).item())
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. Softmax / log-softmax / logsumexp

**Notation.** $x\in\mathbb R^n$ (one row; batched versions apply this along `dim`), $m=\max_j x_j$, and
$$p_i=\text{softmax}(x)_i=\frac{e^{x_i}}{\sum_j e^{x_j}},\qquad \text{LSE}(x)=\log\sum_{j} e^{x_j}.$$

**Shift invariance (exact, not approximate).** For any constant $c\in\mathbb R$,
$$\frac{e^{x_i-c}}{\sum_j e^{x_j-c}}=\frac{e^{-c}\,e^{x_i}}{e^{-c}\sum_j e^{x_j}}=\frac{e^{x_i}}{\sum_j e^{x_j}},\qquad \text{LSE}(x)=\log\Big(e^{c}\sum_j e^{x_j-c}\Big)=c+\text{LSE}(x-c).$$

**Why $c=m$ is the right choice.**
1. Every exponent satisfies $x_j-m\le0$, so $e^{x_j-m}\in(0,1]$: **no overflow**, whatever the size of $x$.
2. The maximising index contributes $e^{0}=1$, so the denominator $\sum_j e^{x_j-m}\in[1,n]$: **no division by 0** and no $\log 0$ in the LSE.
3. Terms that underflow to 0 are those with $x_j-m<-104$ (float32), whose true contribution relative to the max term is below $e^{-104}\approx10^{-45}$, far below $u$: dropping them changes nothing at working precision.

As a by-product, $m\le\text{LSE}(x)\le m+\log n$ (the sum lies in $[1,n]$), which is why LSE is called a "soft maximum".

**Log-softmax.** Taking the log of $p_i$ and using the identity above,
$$\log p_i = x_i-\text{LSE}(x) = (x_i-m)-\log\sum_j e^{x_j-m}.$$
**Do not** write `torch.log(softmax(x))`: if $x_i-m<-104$ then $p_i$ underflows to 0 and `log(0) = -inf`, whereas the formula above returns the finite number $x_i-m-\log(\cdot)$.

**Derivatives** (used for cross-entropy in Section 5). Differentiating $\log p_i = x_i-\text{LSE}(x)$ with $\partial\,\text{LSE}/\partial x_j = e^{x_j}/\sum_k e^{x_k}=p_j$:
$$\frac{\partial \log p_i}{\partial x_j}=\delta_{ij}-p_j,\qquad \frac{\partial p_i}{\partial x_j}=p_i\,(\delta_{ij}-p_j),\quad\text{i.e. } J=\operatorname{diag}(p)-pp^\top .$$
Each row of $J$ sums to 0 ($\sum_j p_i(\delta_{ij}-p_j)=p_i-p_i=0$), which is the infinitesimal form of shift invariance.

### ⚠️ All-`-inf` rows (everything masked)
$m = -\infty$, so $x - m = -\infty - (-\infty)$, which IEEE 754 defines as NaN, and the whole row is NaN. PyTorch's `F.softmax` also returns NaN.
Fix: replace a non-finite $m$ with 0 (allowed, because any shift gives the same exact result), so the exponentials are $e^{-\infty}=0$; then `clamp_min(tiny)` the denominator, so fully masked rows output $0/\texttt{tiny}=0$. For LSE, the same guard gives $\log 0=-\infty$, the correct value of $\log\sum_j 0$. A $+\infty$ entry gives $m=+\infty$, which the guard also replaces by 0, so the sum is $+\infty$ and LSE $=+\infty$, again the correct limit.

> 🗣️ **How to say it in the interview**
> "Softmax is shift-invariant, so I'll subtract the row max before exponentiating — that guarantees every exponent is at most zero and the denominator is at least one. One edge case: if an entire row is masked to minus infinity, the max is also minus infinity and I'd get NaN, so I'll guard that explicitly."
'''),
    code(r'''
x = torch.tensor([1000.0, 999.0, -1000.0])
naive = torch.exp(x) / torch.exp(x).sum()
print("naive softmax  :", naive)
print("F.softmax      :", F.softmax(x, 0))
print("log(softmax)   :", torch.log(F.softmax(x, 0)), " <- -inf for the tiny one")
print("F.log_softmax  :", F.log_softmax(x, 0))
print("all -inf row   :", F.softmax(torch.full((3,), float("-inf")), 0))
# shift invariance and the soft-max bounds m <= LSE <= m + log n
xs = torch.tensor([0.5, -1.0, 2.0, 0.0], dtype=torch.float64)
assert torch.allclose(F.softmax(xs, 0), F.softmax(xs - 123.4, 0))
lse = torch.logsumexp(xs, 0)
assert xs.max() <= lse <= xs.max() + math.log(4)
# softmax Jacobian = diag(p) - p p^T, rows sum to 0
J = torch.autograd.functional.jacobian(lambda t: F.softmax(t, 0), xs)
p = F.softmax(xs, 0)
assert torch.allclose(J, torch.diag(p) - torch.outer(p, p)) and torch.allclose(J.sum(1), torch.zeros(4, dtype=torch.float64))
print("shift invariance, LSE bounds and Jacobian diag(p) - pp^T verified")
'''),
    ex(r'''
def stable_softmax(x, dim=-1):
    """Numerically stable softmax along `dim` (subtract the max, keepdim). Same shape as x.
    Must match F.softmax for finite inputs, including +-1000 and float16 inputs."""
    # TODO
    raise NotImplementedError


def stable_log_softmax(x, dim=-1):
    """log_softmax = x - logsumexp(x) along dim, computed stably (never take log of a softmax)."""
    # TODO
    raise NotImplementedError


def my_logsumexp(x, dim=-1, keepdim=False):
    """log(sum(exp(x))) along dim, stable. Must match torch.logsumexp, including:
    all -inf slice -> -inf (NOT NaN), and any +inf entry -> +inf."""
    # TODO
    raise NotImplementedError
''', r'''
def stable_softmax(x, dim=-1):
    """Numerically stable softmax along `dim` (subtract the max, keepdim). Same shape as x.
    Must match F.softmax for finite inputs, including +-1000 and float16 inputs."""
    m = x.amax(dim=dim, keepdim=True)
    e = torch.exp(x - m)                       # all exponents <= 0
    return e / e.sum(dim=dim, keepdim=True)    # denominator >= 1


def stable_log_softmax(x, dim=-1):
    """log_softmax = x - logsumexp(x) along dim, computed stably (never take log of a softmax)."""
    m = x.amax(dim=dim, keepdim=True)
    z = x - m
    return z - torch.log(torch.exp(z).sum(dim=dim, keepdim=True))


def my_logsumexp(x, dim=-1, keepdim=False):
    """log(sum(exp(x))) along dim, stable. Must match torch.logsumexp, including:
    all -inf slice -> -inf (NOT NaN), and any +inf entry -> +inf."""
    m = x.amax(dim=dim, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))   # avoid (-inf) - (-inf) = NaN
    out = m + torch.log(torch.exp(x - m).sum(dim=dim, keepdim=True))
    return out if keepdim else out.squeeze(dim)
'''),
    code(r'''
for x in [torch.randn(4, 7), torch.randn(3, 5) * 50, torch.tensor([[1000.0, 999.0, -1000.0], [-1000.0, -1001.0, -1002.0]])]:
    assert_close(stable_softmax(x), F.softmax(x, -1))
    assert_close(stable_log_softmax(x), F.log_softmax(x, -1))
    assert_close(my_logsumexp(x), torch.logsumexp(x, -1))
    assert_close(my_logsumexp(x, 0, keepdim=True), torch.logsumexp(x, 0, keepdim=True))
x3 = torch.randn(2, 3, 4)
assert_close(stable_softmax(x3, dim=1), F.softmax(x3, dim=1))
# log_softmax stays finite where log(softmax) would be -inf
assert torch.isfinite(stable_log_softmax(torch.tensor([1000.0, -1000.0]))).all()
# float16 extreme inputs
xh = torch.tensor([[1000.0, 999.0, 0.0], [-60000.0, 60000.0, 0.0]], dtype=torch.float16)
assert_close(stable_softmax(xh), F.softmax(xh.float(), -1).half(), atol=1e-3, rtol=1e-3)
assert_close(my_logsumexp(xh), torch.logsumexp(xh, -1))
# infinities
ninf = torch.tensor([[float("-inf")] * 3, [0.0, float("-inf"), 1.0], [float("inf"), 0.0, 1.0]])
assert_close(my_logsumexp(ninf), torch.logsumexp(ninf, -1))
print("lse with infs:", my_logsumexp(ninf))
print("✅ stable_softmax / stable_log_softmax / my_logsumexp")
'''),
    ex(r'''
def masked_softmax(x, mask, dim=-1):
    """x: float tensor, mask: bool broadcastable to x (True = keep).
    Softmax over `dim` using only kept positions; masked positions get probability 0.
    Rows where EVERYTHING is masked must return all zeros (no NaN).
    Gradients w.r.t. x must also be NaN-free."""
    # TODO
    raise NotImplementedError
''', r'''
def masked_softmax(x, mask, dim=-1):
    """x: float tensor, mask: bool broadcastable to x (True = keep).
    Softmax over `dim` using only kept positions; masked positions get probability 0.
    Rows where EVERYTHING is masked must return all zeros (no NaN).
    Gradients w.r.t. x must also be NaN-free."""
    x = x.masked_fill(~mask, float("-inf"))
    m = x.amax(dim=dim, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m)).detach()   # shift is a constant
    e = torch.exp(x - m)                                                  # masked -> exp(-inf) = 0
    denom = e.sum(dim=dim, keepdim=True)
    return e / denom.clamp_min(torch.finfo(x.dtype).tiny)                 # 0 / tiny = 0 for empty rows
'''),
    code(r'''
x = torch.randn(3, 5, requires_grad=True)
mask = torch.tensor([[1, 1, 0, 1, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
p = masked_softmax(x, mask)
assert_close(p[0, mask[0]], F.softmax(x[0, mask[0]], -1))
assert_close(p[1], torch.zeros(5))
assert_close(p[2], F.softmax(x[2], -1))
assert (p[~mask] == 0).all()
(p * torch.randn(3, 5)).sum().backward()
assert torch.isfinite(x.grad).all(), "grads must be finite"
print("✅ masked_softmax")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. Sigmoid, log-sigmoid, softplus

$$\sigma(x) = \frac{1}{1+e^{-x}} = \frac{e^{x}}{1+e^{x}},\qquad \sigma'(x)=\sigma(x)\,\big(1-\sigma(x)\big),\qquad 1-\sigma(x)=\sigma(-x).$$

- $x \ll 0$: $e^{-x}$ overflows → `1/(1+inf) = 0`. The value is acceptable (the true value is below the float range anyway for $x<-104$), but its log gives $-\infty$, while the true $\log\sigma(x)\approx x$ is finite.
- **Stable formulation.** Let $z = e^{-|x|} \in (0, 1]$. For $x\ge0$, $\sigma(x)=\frac{1}{1+e^{-x}}=\frac{1}{1+z}$. For $x<0$, multiply numerator and denominator by $e^{x}$: $\sigma(x)=\frac{e^{x}}{e^{x}+1}=\frac{z}{1+z}$. In both branches $1\le1+z\le2$, so nothing overflows and nothing divides by a small number.

**Softplus and log-sigmoid.** Define $\text{softplus}(x)=\log(1+e^x)$; note $\text{softplus}'(x)=\frac{e^x}{1+e^x}=\sigma(x)$.
1. For $x\ge0$, factor out $e^x$: $\log(1+e^x)=\log\big(e^x(e^{-x}+1)\big)=x+\log(1+e^{-x})$. For $x<0$ the definition is already safe. Together: $\text{softplus}(x)=\max(x,0)+\log\big(1+e^{-|x|}\big)$.
2. $\log\sigma(x)=-\log(1+e^{-x})=-\text{softplus}(-x)=\min(x,0)-\log\big(1+e^{-|x|}\big)$.
3. $\text{softplus}(x)-\text{softplus}(-x)=\log\frac{1+e^{x}}{1+e^{-x}}=\log e^{x}=x$ (multiply the denominator by $e^x$). We use this for BCE in Section 4.

`log1p(v)` computes $\log(1+v)$ accurately when $v$ is tiny: `1 + 1e-10` already rounds to 1 in fp32 (the spacing near 1 is $1.2\times10^{-7}$), so `log(1+1e-10)` is 0, while `log1p(1e-10) = 1e-10`; `expm1` likewise. In the formulas above $v=e^{-|x|}\in(0,1]$. It matters most for $\log\sigma(x)$ with $x\gg0$: the true value $-\log(1+e^{-x})\approx-e^{-x}$ is tiny but nonzero (and is the whole answer), so `log(1 + v)` would return 0 once $v<u$, whereas `log1p(v)` keeps full relative precision.

**⚠️ The gradient pitfall of `torch.where`**: the forward value of `torch.where(x >= 0, 1/(1+exp(-x)), exp(x)/(1+exp(x)))` is correct, but **both branches are computed** for every element. Backward of $y=\text{where}(q,a,b)$ sends $g\cdot[q]$ to $a$ and $g\cdot[\lnot q]$ to $b$, and the chain rule then multiplies by each branch's local derivative. At $x=1000$ the unselected branch $e^{x}/(1+e^{x})=\infty/\infty$ is NaN, and so is its derivative; IEEE 754 defines $0\cdot\text{NaN}=\text{NaN}$, so the gradient is NaN even though the branch was "not selected".
The right approach: first make the input of every branch safe (here $z = e^{-|x|}$), so that both branches and their derivatives are finite everywhere.

**⚠️ A pitfall within the pitfall: one-sided derivatives at $x=0$.** PyTorch defines $\frac{d}{dx}|x|$ at $0$ as $0$ (`sign(0) = 0`), but `clamp_min(0)` / `clamp_max(0)` pass gradient 1 at the boundary. Each choice is a valid subgradient on its own, but mixing them breaks the chain rule at 0:
- `sigmoid` via `exp(-x.abs())`: $\sigma'(0)$ comes out as $0$ instead of $0.25$.
- `softplus` via `x.clamp_min(0) + log1p(exp(-x.abs()))`: the derivative at 0 is $1+0=1$ instead of $\sigma(0)=0.5$.
- `log_sigmoid` via `x.clamp_max(0) - log1p(exp(-x.abs()))`: $1$ instead of $0.5$.

Fix: build every non-smooth piece from **one** comparison, e.g. `pos = x >= 0`, $-|x|$ as `where(pos, -x, x)` and $\max(x,0)$ as `where(pos, x, 0)`. Then at $x=0$ every piece uses the same (right-hand) branch, $x+\log(1+e^{-x})$, whose derivative at 0 is $1-\tfrac12=\tfrac12$. This matters in practice: a zero-initialised output layer produces logits that are exactly 0 at the first step. The code cell after the tests demonstrates the effect.
'''),
    code(r'''
x = torch.tensor([-1000.0, -100.0, 0.0, 100.0, 1000.0], requires_grad=True)
bad = torch.where(x >= 0, 1 / (1 + torch.exp(-x)), torch.exp(x) / (1 + torch.exp(x)))
bad.sum().backward()
print("where-sigmoid value:", bad.detach())
print("where-sigmoid grad :", x.grad, " <- NaN from the unselected branch!")
t = torch.tensor(1e-10)
print("log(1+1e-10) =", torch.log(1 + t).item(), "  log1p(1e-10) =", torch.log1p(t).item())
print("exp(1e-10)-1 =", (torch.exp(t) - 1).item(), "  expm1(1e-10) =", torch.expm1(t).item())
'''),
    ex(r'''
def stable_sigmoid(x):
    """Elementwise sigmoid, stable for |x| up to 1e4 in float32, with finite gradients everywhere.
    Use z = exp(-|x|) so neither branch can overflow."""
    # TODO
    raise NotImplementedError


def stable_softplus(x):
    """log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|)). Must match F.softplus (default beta=1, threshold=20),
    finite for |x| = 1e4."""
    # TODO
    raise NotImplementedError


def stable_log_sigmoid(x):
    """log(sigmoid(x)) = min(x, 0) - log1p(exp(-|x|)). Must match F.logsigmoid, finite for x = -1000."""
    # TODO
    raise NotImplementedError
''', r'''
def stable_sigmoid(x):
    """Elementwise sigmoid, stable for |x| up to 1e4 in float32, with finite gradients everywhere.
    Use z = exp(-|x|) so neither branch can overflow."""
    # z = exp(-|x|) in (0, 1], never overflows. Written via where (not x.abs()) because
    # d|x|/dx at 0 is 0 in PyTorch, which would give a wrong gradient (0 instead of 0.25) at x = 0.
    z = torch.exp(torch.where(x >= 0, -x, x))
    return torch.where(x >= 0, 1 / (1 + z), z / (1 + z))


def stable_softplus(x):
    """log(1 + exp(x)) = max(x, 0) + log1p(exp(-|x|)). Must match F.softplus (default beta=1, threshold=20),
    finite for |x| = 1e4."""
    # Both non-smooth pieces come from ONE comparison, so at x = 0 both use the x >= 0 branch
    # x + log1p(exp(-x)), whose derivative there is 1 - 1/2 = sigmoid(0). (Mixing x.clamp_min(0),
    # gradient 1 at 0, with x.abs(), gradient 0 at 0, would give 1 instead of 0.5.)
    pos = x >= 0
    return torch.where(pos, x, torch.zeros_like(x)) + torch.log1p(torch.exp(torch.where(pos, -x, x)))


def stable_log_sigmoid(x):
    """log(sigmoid(x)) = min(x, 0) - log1p(exp(-|x|)). Must match F.logsigmoid, finite for x = -1000."""
    pos = x >= 0                                   # same single-comparison trick as stable_softplus
    return torch.where(pos, torch.zeros_like(x), x) - torch.log1p(torch.exp(torch.where(pos, -x, x)))
'''),
    code(r'''
x = torch.cat([torch.randn(50) * 5, torch.tensor([-1e4, -1000.0, -100.0, -20.0, 0.0, 20.0, 100.0, 1000.0, 1e4])]).requires_grad_()
s = stable_sigmoid(x)
assert_close(s, torch.sigmoid(x))
s.sum().backward()
assert torch.isfinite(x.grad).all()
assert_close(x.grad, (torch.sigmoid(x) * (1 - torch.sigmoid(x))).detach())
xd = x.detach()
assert_close(stable_softplus(xd), F.softplus(xd))
assert_close(stable_log_sigmoid(xd), F.logsigmoid(xd))
assert_close(stable_log_sigmoid(torch.tensor(-1000.0)), torch.tensor(-1000.0))
xh = torch.tensor([-30.0, -5.0, 0.0, 5.0, 30.0], dtype=torch.float16)
assert_close(stable_sigmoid(xh), torch.sigmoid(xh.float()).half(), atol=1e-3, rtol=1e-3)
print("✅ stable_sigmoid / stable_softplus / stable_log_sigmoid")
'''),
    code(r'''
# Derivatives at exactly x = 0: mixed subgradient conventions vs one shared comparison
def softplus_mixed(x):                      # clamp_min: grad 1 at 0;  abs: grad 0 at 0
    return x.clamp_min(0) + torch.log1p(torch.exp(-x.abs()))

def softplus_one_cmp(x):                    # both pieces from the same comparison
    pos = x >= 0
    return torch.where(pos, x, torch.zeros_like(x)) + torch.log1p(torch.exp(torch.where(pos, -x, x)))

def grad_at_zero(fn):
    z = torch.zeros(1, requires_grad=True)
    fn(z).sum().backward()
    return z.grad.item()

assert grad_at_zero(softplus_mixed) == 1.0          # wrong: softplus'(0) = sigmoid(0) = 0.5
assert grad_at_zero(softplus_one_cmp) == 0.5
assert grad_at_zero(F.softplus) == 0.5
print("your stable_softplus'(0)    =", grad_at_zero(stable_softplus), "(should be 0.5)")
print("your stable_log_sigmoid'(0) =", grad_at_zero(stable_log_sigmoid), "(should be 0.5)")
print("your stable_sigmoid'(0)     =", grad_at_zero(stable_sigmoid), "(should be 0.25)")
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Binary cross-entropy with logits

**Notation.** Logit $x\in\mathbb R$ (one element; the loss is applied elementwise), target $y\in[0,1]$ (soft labels allowed), predicted probability $\sigma(x)$.

$$\ell(x, y) = -\big[y\log\sigma(x) + (1-y)\log(1-\sigma(x))\big]$$

**Derivation of the stable form.**
1. From Section 3: $\log\sigma(x)=-\text{softplus}(-x)$, and since $1-\sigma(x)=\sigma(-x)$, $\log(1-\sigma(x))=-\text{softplus}(x)$.
2. Substitute: $\ell=y\,\text{softplus}(-x)+(1-y)\,\text{softplus}(x)$.
3. Use $\text{softplus}(-x)=\text{softplus}(x)-x$ (Section 3, identity 3): $\ell=y\,\text{softplus}(x)-xy+(1-y)\,\text{softplus}(x)=\text{softplus}(x)-xy$.
4. Expand softplus stably:
$$\ell(x, y) = \max(x, 0) - x\,y + \log\big(1 + e^{-|x|}\big).$$
Every term is finite for every finite $x$: the exponent $-|x|\le0$ cannot overflow, and no log of a possibly-zero quantity is taken.

**Gradient.** From step 3, $\frac{\partial\ell}{\partial x}=\sigma(x)-y\in[-1,1]$: bounded, and zero exactly when the prediction equals the target.

**With `pos_weight`** $w$ (the weight of the positive term, for class imbalance), PyTorch defines $\ell=-\big[w\,y\log\sigma(x)+(1-y)\log(1-\sigma(x))\big]$. The same steps give
$$\ell=w\,y\,\text{softplus}(-x)+(1-y)\big(x+\text{softplus}(-x)\big)=(1-y)\,x+\big(1+(w-1)\,y\big)\,\text{softplus}(-x),$$
with $\text{softplus}(-x)=\max(-x,0)+\log(1+e^{-|x|})$, and gradient $\frac{\partial\ell}{\partial x}=(1-y)-\big(1+(w-1)y\big)\,\sigma(-x)$. For $w=1$ this reduces to the formulas above.

**At $x=0$** the same subgradient trap as in Section 3 applies: writing the loss with `x.clamp_min(0)` and `x.abs()` yields $\partial\ell/\partial x = 1-y$ at $x=0$ instead of $\sigma(0)-y=\tfrac12-y$. Build $\max(\cdot,0)$ and $-|x|$ from a single comparison.

**Why not `F.binary_cross_entropy(torch.sigmoid(x), y)`?** For $x>17$ (float32), $\sigma(x)$ rounds to exactly 1, so $\log(1-\sigma(x))=\log 0$; for $x<-104$, $\sigma(x)$ underflows to 0. PyTorch clamps these logs to $-100$, so the loss saturates at 100 instead of the true value $\approx|x|$, and the gradient through the clamp is wrong (it vanishes) exactly for the most confidently wrong predictions.
'''),
    ex(r'''
def bce_with_logits(x, y, pos_weight=None, reduction="mean"):
    """x: logits (any shape), y: targets in [0, 1] (same shape, float; soft labels allowed).
    pos_weight: optional tensor broadcastable to x (weight on the positive term).
    reduction: "mean" | "sum" | "none". Must match F.binary_cross_entropy_with_logits, finite for |x| = 1000.
    """
    # TODO
    raise NotImplementedError
''', r'''
def bce_with_logits(x, y, pos_weight=None, reduction="mean"):
    """x: logits (any shape), y: targets in [0, 1] (same shape, float; soft labels allowed).
    pos_weight: optional tensor broadcastable to x (weight on the positive term).
    reduction: "mean" | "sum" | "none". Must match F.binary_cross_entropy_with_logits, finite for |x| = 1000.
    """
    # softplus(-x) = max(-x, 0) + log1p(exp(-|x|)), both pieces from ONE comparison so that the
    # gradient at x = 0 is correct (see Section 3): d/dx softplus(-x) = -sigmoid(-x) = -1/2 there.
    pos = x >= 0
    sp_neg = torch.where(pos, torch.zeros_like(x), -x) + torch.log1p(torch.exp(torch.where(pos, -x, x)))
    if pos_weight is None:
        loss = (1 - y) * x + sp_neg                # = softplus(x) - x*y = max(x,0) - x*y + log1p(exp(-|x|))
    else:
        loss = (1 - y) * x + (1 + (pos_weight - 1) * y) * sp_neg
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
'''),
    code(r'''
x = torch.cat([torch.randn(20) * 3, torch.tensor([1000.0, -1000.0, 1000.0, -1000.0, 0.0])])
y = torch.cat([torch.rand(20), torch.tensor([1.0, 0.0, 0.0, 1.0, 0.5])])
for red in ["mean", "sum", "none"]:
    assert_close(bce_with_logits(x, y, reduction=red), F.binary_cross_entropy_with_logits(x, y, reduction=red))
pw = torch.tensor(3.0)
assert_close(bce_with_logits(x, y, pos_weight=pw), F.binary_cross_entropy_with_logits(x, y, pos_weight=pw))
X, Y = torch.randn(4, 3), torch.randint(0, 2, (4, 3)).float()
pwv = torch.tensor([1.0, 2.0, 0.5])
assert_close(bce_with_logits(X, Y, pos_weight=pwv, reduction="none"),
                           F.binary_cross_entropy_with_logits(X, Y, pos_weight=pwv, reduction="none"))
l = bce_with_logits(x, y, reduction="none")
print("loss at x=+1000,y=0:", l[22].item(), "  x=-1000,y=1:", l[23].item())
print("naive via sigmoid  :", F.binary_cross_entropy(torch.sigmoid(x[22:24]), y[22:24], reduction="none"), "(clamped at 100)")
print("✅ bce_with_logits")
# gradient check of dl/dx = sigmoid(x) - y, including logits that are exactly 0
xg = torch.tensor([-3.0, 0.0, 0.0, 0.0, 2.5], requires_grad=True); yg = torch.tensor([1.0, 0.0, 1.0, 0.5, 0.2])
bce_with_logits(xg, yg, reduction="sum").backward()
print("your grad:", xg.grad.tolist())
print("sigma - y:", (torch.sigmoid(xg) - yg).detach().tolist())
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. Cross-entropy from logits (`ignore_index` + label smoothing + multi-dimensional)

**Notation.** Logits $z \in \mathbb{R}^C$ for one sample, label $y\in\{1,\dots,C\}$, predicted distribution $p=\text{softmax}(z)$, smoothing coefficient $\varepsilon\in[0,1]$. PyTorch's convention for the target distribution is
$$q=(1-\varepsilon)\,\text{onehot}(y) + \frac{\varepsilon}{C}\mathbf 1,\qquad\text{so } q_y = 1-\varepsilon+\tfrac{\varepsilon}{C},\ q_c=\tfrac{\varepsilon}{C}\ (c\ne y),\ \textstyle\sum_c q_c=1 .$$
The loss is the cross-entropy $H(q,p)=-\sum_c q_c\log p_c$; splitting $q$ into its two parts,

$$\ell = (1-\varepsilon)\big(-\log p_y\big) + \frac{\varepsilon}{C}\sum_{c=1}^{C}\big(-\log p_c\big),\qquad \log p = \text{log\_softmax}(z).$$

The second term is $\varepsilon$ times the *mean* over classes of $-\log p_c$, which is how the code computes it.

**Gradient with respect to the logits (derivation).** Using $\log p_c = z_c-\text{LSE}(z)$ and $\partial\,\text{LSE}/\partial z_j=p_j$ (Section 2):
$$\frac{\partial \ell}{\partial z_j}=-\sum_c q_c\frac{\partial \log p_c}{\partial z_j}=-\sum_c q_c\,(\delta_{cj}-p_j)=-q_j+p_j\sum_c q_c = p_j-q_j .$$
Consequences: (1) every component lies in $[-1,1]$, so the loss cannot produce exploding gradients by itself; (2) the components sum to $0$ (shift invariance again); (3) without smoothing, $\partial\ell/\partial z = p-\text{onehot}(y)$; (4) the gradient vanishes iff $p=q$. Computing $\ell$ through `log_softmax` (never `log(softmax)`) keeps both the loss and this gradient finite for any finite logits.

`reduction="mean"`: average over the **non-ignored** samples, i.e. $\frac{1}{|V|}\sum_{i\in V}\ell_i$ with $V=\{i: y_i\ne\texttt{ignore\_index}\}$ (the denominator is $|V|$, not N).
The `ignore_index` label value (default −100) cannot be fed directly to `gather` (out of bounds) → first replace it with 0, then zero it out with a mask.

Multi-dimensional (e.g. segmentation `(B, C, H, W)` + `(B, H, W)`, or LM `(B, T, V)`, which must first become `(B, V, T)`): the PyTorch convention puts the **class dim at dim=1**.

### ⚠️ Common pitfalls
- All samples are ignored: PyTorch returns `nan` (0/0). In training, a batch that is entirely padding yields NaN — real code can `clamp_min(1)` the denominator or skip the batch.
- LM logits are `(B, T, V)`; passing them straight to `F.cross_entropy` treats C=T! Use `logits.transpose(1, 2)` or `reshape(-1, V)`.

> 🗣️ **How to say it in the interview**
> "I'll compute log-softmax once and reuse it for both the NLL term and the smoothing term. Ignored positions are excluded from both the numerator and the denominator of the mean. I'll clarify one edge case: if every target is ignored, PyTorch returns NaN — do we want to match that or return zero?"
'''),
    ex(r'''
def cross_entropy(logits, target, ignore_index=-100, label_smoothing=0.0):
    """logits: (N, C) or (N, C, d1, d2, ...) -- class dim is 1 (PyTorch convention).
    target: (N,) or (N, d1, d2, ...) long class indices; entries == ignore_index are skipped.
    Returns scalar mean loss over non-ignored elements, matching F.cross_entropy(..., reduction="mean").
    If all targets are ignored, return NaN (like PyTorch).
    """
    # TODO
    raise NotImplementedError
''', r'''
def cross_entropy(logits, target, ignore_index=-100, label_smoothing=0.0):
    """logits: (N, C) or (N, C, d1, d2, ...) -- class dim is 1 (PyTorch convention).
    target: (N,) or (N, d1, d2, ...) long class indices; entries == ignore_index are skipped.
    Returns scalar mean loss over non-ignored elements, matching F.cross_entropy(..., reduction="mean").
    If all targets are ignored, return NaN (like PyTorch).
    """
    C = logits.shape[1]
    z = logits.movedim(1, -1).reshape(-1, C)              # (M, C), M = N * d1 * d2 ...
    t = target.reshape(-1)                                # (M,)
    logp = stable_log_softmax(z, dim=-1)                  # (M, C)
    valid = t != ignore_index                             # (M,)
    t_safe = torch.where(valid, t, torch.zeros_like(t))   # ignore_index may be out of range for gather
    nll = -logp.gather(1, t_safe[:, None]).squeeze(1)     # (M,)
    smooth = -logp.mean(dim=-1)                           # (1/C) * sum_c -log p_c
    loss = (1 - label_smoothing) * nll + label_smoothing * smooth
    loss = torch.where(valid, loss, torch.zeros_like(loss))
    return loss.sum() / valid.sum()                       # 0/0 -> NaN if all ignored
'''),
    code(r'''
N, C = 8, 5
logits = torch.randn(N, C) * 3
target = torch.randint(0, C, (N,))
assert_close(cross_entropy(logits, target), F.cross_entropy(logits, target))
target_ig = target.clone(); target_ig[[1, 4]] = -100
for eps in [0.0, 0.1, 0.3]:
    assert_close(cross_entropy(logits, target_ig, label_smoothing=eps),
                               F.cross_entropy(logits, target_ig, label_smoothing=eps))
# custom ignore_index, extreme logits
ext = torch.tensor([[1000.0, -1000.0, 0.0], [-1000.0, 1000.0, 999.0], [0.0, 0.0, 0.0]])
tt = torch.tensor([1, 2, 7])
assert_close(cross_entropy(ext, tt, ignore_index=7, label_smoothing=0.1),
                           F.cross_entropy(ext, tt, ignore_index=7, label_smoothing=0.1))
# segmentation-style (B, C, H, W) and LM-style (B, T, V)
seg_logits, seg_t = torch.randn(2, 4, 3, 5), torch.randint(0, 4, (2, 3, 5))
seg_t[0, 0, :2] = -100
assert_close(cross_entropy(seg_logits, seg_t, label_smoothing=0.2),
                           F.cross_entropy(seg_logits, seg_t, label_smoothing=0.2))
lm, lm_t = torch.randn(2, 6, 11), torch.randint(0, 11, (2, 6))
assert_close(cross_entropy(lm.transpose(1, 2), lm_t), F.cross_entropy(lm.reshape(-1, 11), lm_t.reshape(-1)))
# all ignored -> NaN, like PyTorch
assert torch.isnan(cross_entropy(logits, torch.full((N,), -100))) and torch.isnan(F.cross_entropy(logits, torch.full((N,), -100)))
# float16 logits
lh = (torch.randn(4, 6) * 100).half(); th = torch.randint(0, 6, (4,))
assert_close(cross_entropy(lh.float(), th), F.cross_entropy(lh.float(), th))
print("✅ cross_entropy")
# the derived gradient dl/dz = p - q, checked against autograd (reduction="sum" so there is no 1/N)
zg = torch.randn(4, 5, dtype=torch.float64, requires_grad=True); yg = torch.tensor([0, 3, 1, 4]); eps_ls = 0.1
F.cross_entropy(zg, yg, label_smoothing=eps_ls, reduction="sum").backward()
q_target = (1 - eps_ls) * F.one_hot(yg, 5) + eps_ls / 5
assert torch.allclose(zg.grad, F.softmax(zg, -1).detach() - q_target)
assert torch.allclose(zg.grad.sum(-1), torch.zeros(4, dtype=torch.float64))
print("dCE/dz == softmax(z) - q verified; each row of the gradient sums to 0")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. Variance: biased vs unbiased, and catastrophic cancellation

**Notation.** Samples $x_1,\dots,x_N$, mean $\bar x=\frac1N\sum_i x_i$, sum of squared deviations $M_2=\sum_i (x_i-\bar x)^2$.

$$\text{Var}_{\text{biased}} = \frac{M_2}{N},\qquad \text{Var}_{\text{unbiased}} = \frac{M_2}{N-1} \;(\text{Bessel's correction})$$

**Why $N-1$ (assumption: $x_i$ i.i.d. with mean $\mu$ and variance $\sigma^2$).**
1. Insert $\mu$: $\sum_i(x_i-\bar x)^2=\sum_i\big((x_i-\mu)-(\bar x-\mu)\big)^2=\sum_i(x_i-\mu)^2-2(\bar x-\mu)\sum_i(x_i-\mu)+N(\bar x-\mu)^2$.
2. Since $\sum_i(x_i-\mu)=N(\bar x-\mu)$, the last two terms combine: $M_2=\sum_i(x_i-\mu)^2-N(\bar x-\mu)^2$.
3. Take expectations: $E\big[\sum_i(x_i-\mu)^2\big]=N\sigma^2$ and $E\big[(\bar x-\mu)^2\big]=\operatorname{Var}(\bar x)=\sigma^2/N$ (independence). So $E[M_2]=N\sigma^2-\sigma^2=(N-1)\sigma^2$.

Hence $M_2/(N-1)$ is unbiased and $M_2/N$ underestimates $\sigma^2$ by the factor $(N-1)/N$: the sample mean is fitted to the data, so deviations from it are smaller on average than deviations from the true mean. (Unbiasedness does not mean lower error: the biased version has a smaller mean squared error for Gaussian data. Which one to use is a convention of the layer you are reproducing.)

- `torch.var(x)` is unbiased by default (`correction=1`); `unbiased=False` is equivalent to `correction=0`; in general it divides by $N-\text{correction}$.
- **BatchNorm**: normalization uses the biased var (it is a deterministic transformation of the current batch, not an estimate); the `running_var` update uses the **unbiased** var, because the running statistic is meant to estimate the population variance used at eval time (a frequent interview question!). LayerNorm uses biased.
- When $N=1$, unbiased variance $=0/0$ → NaN (PyTorch gives a warning).

### Catastrophic cancellation in $E[x^2]-E[x]^2$

The **single-pass "textbook" formula** $\text{Var}_{\text{biased}} = \overline{x^2} - \bar x^2$ is exact in real arithmetic (expand $\frac1N\sum(x_i-\bar x)^2$), but fails in floating point when the data has a large offset.

**Analysis.** Write $\mu\approx\bar x$ and $\sigma^2$ for the true variance. The two terms are both about $\mu^2+\sigma^2$, and each is computed with a relative error of at least $u$ (one rounding of the final result; summation adds more). Their absolute errors are therefore about $u(\mu^2+\sigma^2)$ and do not cancel, while the true difference is only $\sigma^2$:
$$\frac{|\text{error}|}{\sigma^2}\;\gtrsim\; u\,\frac{\mu^2+\sigma^2}{\sigma^2}=u\,\kappa^2,\qquad \kappa^2 = 1+\frac{\mu^2}{\sigma^2}.$$
$\kappa=\sqrt{1+\mu^2/\sigma^2}$ is the condition number of the variance problem. **Example:** $x \approx 10^4 + \mathcal{N}(0,1)$ gives $\overline{x^2}\approx10^8$; the float32 spacing near $10^8$ is $8$ (Section 1), so a single rounding of $\overline{x^2}$ can move it by up to 4 while the answer is 1. The result is pure noise, and can even be **negative** (then `sqrt` → NaN).

**The two-pass algorithm** first computes $\bar x$ and then $\frac1N\sum(x_i-\bar x)^2$. The deviations $x_i-\bar x$ have size $\sigma$, not $\mu$, so the large offset is removed *before* squaring. A classical analysis (Chan, Golub and LeVeque, "Algorithms for computing the sample variance", 1983) shows its relative error is about $u + (u\kappa)^2$ times summation growth factors, versus about $u\kappa^2$ for the textbook formula: the condition number enters only squared *and multiplied by* $u^2$.

Fixes: **two-pass**, **Welford** (single-pass, online, Section 7), or a **shift** (subtract any value $K$ close to the mean, e.g. the first sample: variance is shift-invariant, $\operatorname{Var}(x-K)=\operatorname{Var}(x)$, and the shift reduces $\kappa$).
'''),
    code(r'''
torch.manual_seed(1)
data = torch.randn(10000) + 1e4                                   # true var ~ 1
truth = data.double().var(unbiased=False).item()
one_pass = ((data ** 2).mean() - data.mean() ** 2).item()
two_pass = ((data - data.mean()) ** 2).mean().item()
print(f"truth(fp64)={truth:.5f}  one-pass E[x^2]-E[x]^2 (fp32)={one_pass:.5f}  two-pass(fp32)={two_pass:.5f}  torch.var={data.var(unbiased=False).item():.5f}")
'''),
    ex(r'''
def variance(x, dim=None, correction=1, keepdim=False):
    """Two-pass variance. dim: int, tuple of ints, or None (all elements).
    Divides by (count - correction). Must match torch.var(x, dim=dim, correction=correction, keepdim=keepdim)."""
    # TODO
    raise NotImplementedError
''', r'''
def variance(x, dim=None, correction=1, keepdim=False):
    """Two-pass variance. dim: int, tuple of ints, or None (all elements).
    Divides by (count - correction). Must match torch.var(x, dim=dim, correction=correction, keepdim=keepdim)."""
    if dim is None:
        dim = tuple(range(x.ndim))
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    count = math.prod(x.shape[d] for d in dims)
    mean = x.mean(dim=dims, keepdim=True)
    ss = ((x - mean) ** 2).sum(dim=dims, keepdim=keepdim)
    return ss / (count - correction)
'''),
    code(r'''
x = torch.randn(4, 5, 6) * 2 + 3
for dim in [None, 0, -1, (0, 2), (1,)]:
    for corr in [0, 1]:
        for kd in [False, True]:
            if dim is None and kd:
                continue
            ref = torch.var(x, correction=corr) if dim is None else torch.var(x, dim=dim, correction=corr, keepdim=kd)
            assert_close(variance(x, dim, corr, kd), ref)
assert_close(variance(data, correction=0), data.var(unbiased=False), rtol=1e-4, atol=1e-4)
print("✅ variance")
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. Welford's online algorithm and Chan's parallel merge

**State.** For a set of samples, keep the triple $(n, \mu, M_2)$: the count, the mean and $M_2 = \sum_i (x_i-\mu)^2$. The variance is then $M_2/n$ (biased) or $M_2/(n-1)$ (unbiased). We derive the general merge first and get Welford as a special case.

**Chan et al. parallel merge.** Two disjoint groups $A$, $B$ with statistics $(n_a, \mu_a, M_{2,a})$ and $(n_b, \mu_b, M_{2,b})$; let $n=n_a+n_b$ and $\delta=\mu_b-\mu_a$.
1. **Mean.** $\mu=\frac{n_a\mu_a+n_b\mu_b}{n}=\mu_a+\frac{n_b}{n}(\mu_b-\mu_a)=\mu_a+\delta\,\frac{n_b}{n}$. Symmetrically $\mu-\mu_b=-\delta\,\frac{n_a}{n}$.
2. **Re-centring one group.** For group $A$, insert $\mu_a$:
$$\sum_{i\in A}(x_i-\mu)^2=\sum_{i\in A}(x_i-\mu_a)^2+2(\mu_a-\mu)\underbrace{\sum_{i\in A}(x_i-\mu_a)}_{=0}+n_a(\mu_a-\mu)^2=M_{2,a}+n_a(\mu_a-\mu)^2 .$$
The middle term vanishes because deviations from a group's own mean sum to zero. The same holds for $B$.
3. **Add the groups** and substitute step 1:
$$M_2=M_{2,a}+M_{2,b}+n_a\frac{n_b^2\delta^2}{n^2}+n_b\frac{n_a^2\delta^2}{n^2}=M_{2,a}+M_{2,b}+\delta^2\,\frac{n_an_b\,(n_a+n_b)}{n^2}=M_{2,a}+M_{2,b}+\delta^2\frac{n_a n_b}{n}.$$

$$\boxed{\,n = n_a+n_b,\quad \mu = \mu_a + \delta\frac{n_b}{n},\quad M_2 = M_{2,a} + M_{2,b} + \delta^2\frac{n_a n_b}{n}\,}$$

Dividing step 3 by $n$ gives the **law of total variance**: total variance = weighted mean of the within-group variances + variance of the group means. The term $\delta^2 n_an_b/n$ is the between-group part.

**Welford's online update** is the merge with a single new sample, $B=\{x\}$: $n_b=1$, $\mu_b=x$, $M_{2,b}=0$. With $\delta=x-\mu_{\text{old}}$ and the new count $n$:
$$\mu_{\text{new}}=\mu_{\text{old}}+\frac{\delta}{n},\qquad M_2\leftarrow M_2+\delta^2\,\frac{n-1}{n}=M_2+\delta\,(x-\mu_{\text{new}}),$$
where the last step uses $x-\mu_{\text{new}}=\delta-\frac{\delta}{n}=\delta\frac{n-1}{n}$. In code:

$$n \leftarrow n+1,\quad \delta = x - \mu,\quad \mu \leftarrow \mu + \frac{\delta}{n},\quad M_2 \leftarrow M_2 + \delta\,(x - \mu_{\text{new}})$$

**Why these are numerically stable.** Neither formula ever forms $\sum x_i^2$. Every quantity that is squared or multiplied is a *deviation* ($\delta$, $x-\mu$), whose size is of order $\sigma$ (or of the distance between group means), not $|\mu|$. So the cancellation of Section 6 does not occur, and in practice the error is comparable to the two-pass algorithm. The form $\mu_a+\delta\,n_b/n$ also avoids forming the large products $n_a\mu_a$.

**Applications**:
- **SyncBatchNorm**: each GPU computes local (count, mean, var), then all-gather and merge → global mean/var (the batch size on each GPU may differ! Directly averaging the per-GPU var is wrong: by the law of total variance it drops the between-group term, and it also weights the groups equally instead of by $n_k/n$).
- Streaming data / statistics over huge datasets (e.g. mean/std normalization of latents, the VAE latent scaling factor).
- Edge case: an empty shard with $n=0$ must merge correctly (just return the other side, avoiding 0/0).

> 🗣️ **How to say it in the interview**
> "Averaging per-device variances is wrong when the means differ or batch sizes are unequal — the between-group term is missing. I'll carry (count, mean, M2) per shard and merge them with Chan's formula, which also handles an empty shard and is numerically stable because it never forms E[x²] − E[x]²."
'''),
    ex(r'''
def welford(x):
    """x: (N, D). Process rows ONE AT A TIME (Python loop over N is fine) with Welford's update.
    Return (n, mean, M2) with n an int, mean and M2 of shape (D,). M2 = sum_i (x_i - mean)^2."""
    # TODO
    raise NotImplementedError


def chan_merge(a, b):
    """a, b: tuples (n, mean, M2) with n int (may be 0), mean/M2 tensors of shape (D,).
    Return the merged (n, mean, M2) as if computed on the concatenated data."""
    # TODO
    raise NotImplementedError
''', r'''
def welford(x):
    """x: (N, D). Process rows ONE AT A TIME (Python loop over N is fine) with Welford's update.
    Return (n, mean, M2) with n an int, mean and M2 of shape (D,). M2 = sum_i (x_i - mean)^2."""
    n = 0
    mean = torch.zeros(x.shape[1], dtype=x.dtype)
    M2 = torch.zeros(x.shape[1], dtype=x.dtype)
    for row in x:
        n += 1
        delta = row - mean
        mean = mean + delta / n
        M2 = M2 + delta * (row - mean)          # uses the UPDATED mean
    return n, mean, M2


def chan_merge(a, b):
    """a, b: tuples (n, mean, M2) with n int (may be 0), mean/M2 tensors of shape (D,).
    Return the merged (n, mean, M2) as if computed on the concatenated data."""
    na, ma, M2a = a
    nb, mb, M2b = b
    if na == 0:
        return b
    if nb == 0:
        return a
    n = na + nb
    delta = mb - ma
    mean = ma + delta * (nb / n)
    M2 = M2a + M2b + delta ** 2 * (na * nb / n)
    return n, mean, M2
'''),
    code(r'''
torch.manual_seed(2)
X = torch.randn(500, 3) * torch.tensor([1.0, 10.0, 0.1]) + torch.tensor([1e4, -5.0, 3e3])
n, mean, M2 = welford(X)
assert n == 500
assert_close(mean, X.double().mean(0).float())
assert_close(M2 / (n - 1), X.double().var(0).float(), rtol=1e-3, atol=1e-4)
naive = (X ** 2).mean(0) - X.mean(0) ** 2
print("var col0: fp64 truth", X.double().var(0, unbiased=False)[0].item(), " welford", (M2 / n)[0].item(), " naive", naive[0].item())

# simulate SyncBN: uneven shards (incl. an empty one), local stats -> merge
shards = torch.split(X, [100, 0, 37, 263, 100])
stats = [(s.shape[0], s.mean(0) if len(s) else torch.zeros(3), ((s - s.mean(0)) ** 2).sum(0) if len(s) else torch.zeros(3)) for s in shards]
acc = (0, torch.zeros(3), torch.zeros(3))
for st in stats:
    acc = chan_merge(acc, st)
n_all, mean_all, M2_all = acc
assert n_all == 500
assert_close(mean_all, X.mean(0))
assert_close(M2_all / n_all, X.var(0, unbiased=False), rtol=1e-3, atol=1e-4)
# averaging shard variances is WRONG:
wrong = torch.stack([s.var(0, unbiased=False) for s in shards if len(s)]).mean(0)
print("avg-of-shard-vars:", wrong.tolist(), " vs true:", X.var(0, unbiased=False).tolist())
print("✅ welford / chan_merge")
'''),
    ex(r'''
class RunningStats:
    """Streaming per-feature mean/variance over batches of shape (B, D) (B may vary, may be 0).
    Use chan_merge to fold in each batch's (count, mean, M2).
    .mean -> (D,), .var(correction=1) -> (D,)"""

    def __init__(self, D):
        # TODO
        raise NotImplementedError

    def update(self, batch):
        # TODO
        raise NotImplementedError

    @property
    def mean(self):
        # TODO
        raise NotImplementedError

    def var(self, correction=1):
        # TODO
        raise NotImplementedError
''', r'''
class RunningStats:
    """Streaming per-feature mean/variance over batches of shape (B, D) (B may vary, may be 0).
    Use chan_merge to fold in each batch's (count, mean, M2).
    .mean -> (D,), .var(correction=1) -> (D,)"""

    def __init__(self, D):
        self.state = (0, torch.zeros(D, dtype=torch.float64), torch.zeros(D, dtype=torch.float64))

    def update(self, batch):
        B = batch.shape[0]
        if B == 0:
            return
        b = batch.double()                     # accumulate in higher precision
        m = b.mean(0)
        self.state = chan_merge(self.state, (B, m, ((b - m) ** 2).sum(0)))

    @property
    def mean(self):
        return self.state[1]

    def var(self, correction=1):
        n, _, M2 = self.state
        return M2 / (n - correction)
'''),
    code(r'''
rs = RunningStats(4)
chunks = [torch.randn(b, 4) * 3 + 100 for b in [5, 0, 1, 17, 64, 2]]
for c in chunks:
    rs.update(c)
allx = torch.cat(chunks).double()
assert_close(rs.mean, allx.mean(0))
assert_close(rs.var(), allx.var(0))
assert_close(rs.var(correction=0), allx.var(0, unbiased=False))
print("✅ RunningStats")
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Where does eps go?

Normalization is commonly written in two ways:

$$\text{(A)}\ \frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}} \qquad \text{(B)}\ \frac{x-\mu}{\sqrt{\sigma^2}+\varepsilon}$$

- BatchNorm / LayerNorm / GroupNorm (PyTorch) all use **(A)**: eps **inside** the sqrt.
- **The benefit of (A), derived.** $\frac{d}{dv}\sqrt{v}=\frac{1}{2\sqrt v}\to\infty$ as $v\to0$, whereas $\frac{d}{dv}\sqrt{v+\varepsilon}=\frac{1}{2\sqrt{v+\varepsilon}}\le\frac{1}{2\sqrt\varepsilon}$ for all $v\ge0$ (about 158 for $\varepsilon=10^{-5}$). Now take a constant input, so $\sigma^2=0$. With (B) the chain rule multiplies $\frac{d\sqrt v}{dv}\big|_{v=0}=\infty$ by $\frac{\partial v}{\partial x_i}=\frac{2}{N}(x_i-\mu)=0$, and IEEE 754 defines $\infty\cdot0=\text{NaN}$. With (A) the same product is $\frac{1}{2\sqrt\varepsilon}\cdot0=0$.
- **The two give different numbers.** For $\sigma^2\gg\varepsilon$, a first-order Taylor expansion gives $\sqrt{\sigma^2+\varepsilon}=\sigma\sqrt{1+\varepsilon/\sigma^2}\approx\sigma+\frac{\varepsilon}{2\sigma}$, while (B) adds exactly $\varepsilon$. For small $\sigma$ the difference is large: with $\sigma=10^{-3}$, $\varepsilon=10^{-5}$, (A) divides by $\sqrt{1.1\times10^{-5}}\approx3.3\times10^{-3}$ and (B) by $1.01\times10^{-3}$. **When reproducing someone else's model you must match the original implementation**.
- Similarly, a hand-written `sqrt((x ** 2).sum())` or `sqrt(dist ** 2)` has a NaN gradient at 0 for the same $\infty\cdot0$ reason → use `sqrt(s + eps)`. (`torch.linalg.norm` / `x.norm()` special-case this and return a zero subgradient at $x=0$; the code cell below shows both.)
- In fp16, eps=1e-5 is itself (approximately) representable: it is below the smallest normal $6.1\times10^{-5}$, so it is stored as a subnormal, $\approx1.0014\times10^{-5}$. But `var + 1e-5` gets rounded away when var≈1, because the fp16 spacing near 1 is $2^{-10}\approx9.8\times10^{-4}$ and $10^{-5}$ is far below half of it. That is why normalization statistics are usually computed in fp32.
'''),
    code(r'''
x = torch.zeros(4, requires_grad=True)               # constant input -> var = 0
for name, fn in [("eps inside  (A)", lambda v: torch.sqrt(v + 1e-5)), ("eps outside (B)", lambda v: torch.sqrt(v) + 1e-5)]:
    x.grad = None
    v = ((x - x.mean()) ** 2).mean()
    y = ((x - x.mean()) / fn(v)).sum() + fn(v)
    y.backward()
    print(name, "grad:", x.grad.tolist())
z = torch.zeros(3, requires_grad=True)
z.pow(2).sum().sqrt().backward()
print("grad of sqrt(sum x^2) at 0:", z.grad.tolist(), "  -> use sqrt(s + eps)")
z.grad = None
z.norm().backward()
print("grad of z.norm() at 0     :", z.grad.tolist(), "  (special-cased subgradient)")
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. Comparing floats: `allclose` semantics

`torch.allclose(a, b, rtol, atol)` checks: $|a - b| \le \text{atol} + \text{rtol}\cdot|b|$ (**asymmetric**: rtol multiplies $|b|$, i.e. the reference).
- Defaults are `rtol=1e-5, atol=1e-8`; `torch.testing.assert_close` picks them automatically by dtype (fp32: rtol=1.3e-6, atol=1e-5; fp16: rtol=1e-3, atol=1e-5).
- `inf == inf` counts as close; `nan` by default equals nothing (equal only with `equal_nan=True`).
- Values near 0 rely mainly on **atol**; large values rely mainly on **rtol**. Comparing floats with `==` is almost always wrong.
- **Why both tolerances.** A pure relative test $|a-b|\le\text{rtol}\,|b|$ fails for every $a\ne0$ when the reference is $b=0$, yet results that should be 0 typically come out as $\pm u\cdot(\text{size of the intermediate terms})$, e.g. the self-distances of Chapter 01. A pure absolute test is meaningless for large values, whose spacing alone exceeds any fixed atol. The sum covers both regimes: the switch-over happens around $|b|\approx\text{atol}/\text{rtol}$.
- **Asymmetry, worked example** with rtol $=0.5$, atol $=0$: `allclose(2, 1)` tests $|2-1|\le0.5\cdot1$, false; `allclose(1, 2)` tests $|1-2|\le0.5\cdot2$, true. Always pass the trusted reference as `b`.
'''),
    ex(r'''
def my_allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    """Return a Python bool matching torch.allclose(a, b, rtol, atol, equal_nan) for same-shape float tensors.
    Rule: |a - b| <= atol + rtol * |b| elementwise; infinities are close only if exactly equal (same sign);
    NaNs are close to each other only if equal_nan."""
    # TODO
    raise NotImplementedError
''', r'''
def my_allclose(a, b, rtol=1e-5, atol=1e-8, equal_nan=False):
    """Return a Python bool matching torch.allclose(a, b, rtol, atol, equal_nan) for same-shape float tensors.
    Rule: |a - b| <= atol + rtol * |b| elementwise; infinities are close only if exactly equal (same sign);
    NaNs are close to each other only if equal_nan."""
    exact = a == b                                           # handles inf == inf
    finite = torch.isfinite(a) & torch.isfinite(b)
    within = (a - b).abs() <= atol + rtol * b.abs()
    close = exact | (finite & within)
    if equal_nan:
        close = close | (torch.isnan(a) & torch.isnan(b))
    return bool(close.all())
'''),
    code(r'''
inf, nan = float("inf"), float("nan")
cases = [
    (torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0 + 1e-6]), {}),
    (torch.tensor([1e-9]), torch.tensor([0.0]), {}),
    (torch.tensor([1e-6]), torch.tensor([0.0]), {}),
    (torch.tensor([1000.0]), torch.tensor([1000.009]), {}),
    (torch.tensor([1000.0]), torch.tensor([1000.009]), {"rtol": 1e-4}),
    (torch.tensor([inf, -inf]), torch.tensor([inf, -inf]), {}),
    (torch.tensor([inf]), torch.tensor([-inf]), {}),
    (torch.tensor([inf]), torch.tensor([1e38]), {}),
    (torch.tensor([nan, 1.0]), torch.tensor([nan, 1.0]), {}),
    (torch.tensor([nan, 1.0]), torch.tensor([nan, 1.0]), {"equal_nan": True}),
    (torch.tensor([0.0]), torch.tensor([1.0]), {"atol": 1.0}),
    (torch.tensor([2.0]), torch.tensor([1.0]), {"rtol": 1.0, "atol": 0.0}),
    (torch.tensor([1.0]), torch.tensor([2.0]), {"rtol": 0.5, "atol": 0.0}),
]
for a, b, kw in cases:
    assert my_allclose(a, b, **kw) == torch.allclose(a, b, **kw), (a, b, kw)
print("asymmetry: allclose(2,1,rtol=.5)=", torch.allclose(torch.tensor([2.0]), torch.tensor([1.0]), rtol=0.5, atol=0),
      " allclose(1,2,rtol=.5)=", torch.allclose(torch.tensor([1.0]), torch.tensor([2.0]), rtol=0.5, atol=0))
print("✅ my_allclose")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Finite-difference gradient check

Central difference: $\frac{\partial f}{\partial x_i} \approx D_h=\frac{f(x + h e_i) - f(x - h e_i)}{2h}$, where $e_i$ is the $i$-th standard basis vector.

**Truncation error (Taylor).** Along the coordinate $i$, write $g(t)=f(x+te_i)$ (assume $g$ is three times continuously differentiable). Then $g(\pm h)=g(0)\pm hg'(0)+\frac{h^2}{2}g''(0)\pm\frac{h^3}{6}g^{(3)}(\xi_\pm)$. Subtracting, the even-order terms cancel:
$$D_h=g'(0)+\frac{h^2}{12}\big(g^{(3)}(\xi_+)+g^{(3)}(\xi_-)\big)=g'(0)+O(h^2).$$
(The one-sided difference $\frac{g(h)-g(0)}{h}$ only has error $O(h)$, since the $h^2$ term does not cancel.)

**Rounding error.** Each evaluation of $f$ carries an absolute error of at least about $u|f|$. The numerator subtracts two nearly equal numbers, so its absolute error is about $2u|f|$, and after dividing by $2h$ the error is about $u|f|/h$, which **grows** as $h\to0$.

**Optimal step.** With $M_3$ a bound on $|g^{(3)}|$, the total error is about $E(h)=\frac{M_3h^2}{6}+\frac{u|f|}{h}$. Setting $E'(h)=\frac{M_3h}{3}-\frac{u|f|}{h^2}=0$ gives
$$h^*=\Big(\frac{3u|f|}{M_3}\Big)^{1/3}\propto u^{1/3},\qquad E(h^*)\propto u^{2/3}.$$
For float64, $u\approx1.1\times10^{-16}$: $h^*\sim5\times10^{-6}$ and $E\sim10^{-11}$ (for $f$, $M_3$ of order 1). For float32, $u\approx6\times10^{-8}$: $h^*\sim4\times10^{-3}$ and $E\sim10^{-5}$, the same size as typical bugs, so the check cannot tell a bug from noise.

- Hence you must use **float64**, and $h \approx 10^{-6}$ is the usual choice (close to $h^*$).
- `torch.autograd.gradcheck(fn, inputs)` does exactly this (requires double inputs).
- In an interview, after writing a custom backward (e.g. a hand-written BatchNorm backward), saying "I'd verify it with gradcheck in float64" earns bonus points.
'''),
    ex(r'''
def numerical_grad(f, x, h=1e-6):
    """f: function mapping a tensor of x's shape to a SCALAR tensor. x: float64 tensor (any shape).
    Return a tensor of x's shape with central-difference partial derivatives. Do not modify x."""
    # TODO
    raise NotImplementedError
''', r'''
def numerical_grad(f, x, h=1e-6):
    """f: function mapping a tensor of x's shape to a SCALAR tensor. x: float64 tensor (any shape).
    Return a tensor of x's shape with central-difference partial derivatives. Do not modify x."""
    x = x.detach().clone()
    grad = torch.zeros_like(x)
    flat, gflat = x.view(-1), grad.view(-1)       # views share memory with x / grad
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h
        fp = f(x).item()
        flat[i] = old - h
        fm = f(x).item()
        flat[i] = old
        gflat[i] = (fp - fm) / (2 * h)
    return grad
'''),
    code(r'''
x = torch.randn(3, 4, dtype=torch.float64)
w = torch.randn(3, 4, dtype=torch.float64)
fns = {
    "logsumexp": lambda t: my_logsumexp(t, -1).sum(),
    "log_softmax.w": lambda t: (stable_log_softmax(t, -1) * w).sum(),
    "softplus": lambda t: stable_softplus(t).sum(),
    "masked_softmax.w": lambda t: (masked_softmax(t, w > 0) * w).sum(),
}
for name, f in fns.items():
    xr = x.clone().requires_grad_()
    f(xr).backward()
    assert_close(numerical_grad(f, x), xr.grad, atol=1e-6, rtol=1e-5)
xs = x[:, :2].clone()
before = xs.clone(); numerical_grad(fns["softplus"], xs); assert same_values(xs, before)
assert torch.autograd.gradcheck(lambda t: stable_log_softmax(t, -1), (x.clone().requires_grad_(),))
print("✅ numerical_grad (and torch.autograd.gradcheck)")
'''),

    # ------------------------------------------------------------------ 11
    md(r'''
## 11. Accumulation precision: fp16 summation and Kahan summation

- In fp16 ($p=11$), the spacing in $[2^{11},2^{12})=[2048,4096)$ is $2^{11}\cdot2^{-10}=2$. $2049$ is exactly halfway between $2048$ and $2050$, ties-to-even returns $2048$, so counting 1s with an fp16 accumulator gets stuck at 2048 forever.
- PyTorch's `sum` / `mean` internally use **fp32 accumulation** for fp16/bf16; so does matmul (the basis of mixed precision). Be careful when writing your own reduction kernel / loop accumulation.
- **Error of naive recursive summation.** Adding $x_1,\dots,x_n$ one by one, each partial sum is rounded once (relative error $\le u$), and errors made early are carried through every later addition. To first order the computed sum $\hat s$ satisfies
$$|\hat s-s|\;\lesssim\;(n-1)\,u\sum_i|x_i| ,$$
a bound that grows linearly with $n$ (Higham, *Accuracy and Stability of Numerical Algorithms*, Ch. 4). The worst case is a large running sum plus many small terms: each small term is rounded to the spacing of the large sum. In the code below, $1\times10^4$ followed by 9999 values of $0.1$: near $10^4$ the float32 spacing is $2^{-10}$, so each $0.1$ is added as a multiple of $2^{-10}$ (e.g. $0.0996$), and the per-step error of about $4\times10^{-4}$ accumulates to about 4 over 9999 steps.
- **Kahan (compensated) summation** keeps a compensation variable $c$ that stores the rounding error of the previous addition and feeds it back into the next one:

```
y = x_i - c          # add back what was lost last time (c holds MINUS the lost part)
t = s + y            # big + small: the low-order bits of y are lost here
c = (t - s) - y      # (t - s) is what was actually added; minus y gives -(lost part)
s = t                # algebraically c = 0, but in floating point it captures the rounding error
```

**Why `(t - s) - y` is the rounding error.** When $|s|\ge|y|$ and $t=\text{fl}(s+y)$ in binary round-to-nearest arithmetic, both $t-s$ and $(t-s)-y$ are computed *exactly* (Dekker's Fast2Sum lemma). So $t-s$ is precisely the part of $y$ that made it into $t$, and $c=(t-s)-y=t-(s+y)$ is exactly the (negated) rounding error of the addition. The next iteration adds it back. The resulting error bound is $|\hat s - s|\lesssim(2u+O(nu^2))\sum_i|x_i|$, **independent of $n$ to first order** (Goldberg, "What every computer scientist should know about floating-point arithmetic", 1991; Higham Ch. 4.3). Cost: 4 flops per element instead of 1.
- In compiled code, "fast-math" reassociation (e.g. `-ffast-math`) may legally simplify `(t - s) - y` to 0 and silently remove the compensation; in NumPy/Python each operation is rounded as written.
'''),
    code(r'''
h = np.float16(0)
for _ in range(5000):
    h = np.float16(h + np.float16(1))
print("fp16 loop counting 5000 ones:", h)
print("torch fp16 sum of 10000 ones:", torch.ones(10000, dtype=torch.float16).sum().item(), "(fp32 accumulator inside)")
'''),
    ex(r'''
def kahan_sum(x):
    """x: 1D numpy float32 array. Sequentially sum with Kahan compensation, doing EVERY operation in
    np.float32 (wrap results with np.float32(...)). Return np.float32."""
    # TODO
    raise NotImplementedError
''', r'''
def kahan_sum(x):
    """x: 1D numpy float32 array. Sequentially sum with Kahan compensation, doing EVERY operation in
    np.float32 (wrap results with np.float32(...)). Return np.float32."""
    s = np.float32(0.0)
    c = np.float32(0.0)
    for v in x:
        y = np.float32(v - c)
        t = np.float32(s + y)
        c = np.float32(np.float32(t - s) - y)   # = -(low-order part of y lost in s + y)
        s = t
    return s
'''),
    code(r'''
vals = np.full(10000, 0.1, dtype=np.float32); vals[0] = 1e4
truth = float(vals.astype(np.float64).sum())
naive = np.float32(0)
for v in vals:
    naive = np.float32(naive + v)
k = kahan_sum(vals)
print(f"truth={truth:.4f}  naive fp32 loop={float(naive):.4f}  kahan fp32={float(k):.4f}")
assert abs(float(k) - truth) < 1e-2 and abs(float(naive) - truth) > 1.0
print("✅ kahan_sum")
'''),

    # ------------------------------------------------------------------ 12
    md(r'''
## 12. Entropy and KL divergence

**Notation.** $p, q$ are probability vectors over $C$ classes ($p_i\ge0$, $\sum_ip_i=1$); $\text{supp}(p)=\{i:p_i>0\}$.

$$H(p) = -\sum_i p_i\log p_i \quad (0\log 0 := 0), \qquad \text{KL}(p\,\|\,q) = \sum_i p_i\big(\log p_i - \log q_i\big)$$

The convention $0\log0=0$ is the continuous extension, since $t\log t\to0$ as $t\to0^+$. In the same way, terms with $p_i=0$ contribute 0 to KL even if $q_i=0$.

**Properties (with proofs).**
1. **Gibbs' inequality, $\text{KL}(p\|q)\ge0$, with equality iff $p=q$.** Use $\log t\le t-1$ for $t>0$ (the concave $\log$ lies below its tangent at $t=1$, with equality only at $t=1$). Summing over the support of $p$:
$$-\text{KL}(p\|q)=\sum_{i\in\text{supp}(p)}p_i\log\frac{q_i}{p_i}\le\sum_{i\in\text{supp}(p)}p_i\Big(\frac{q_i}{p_i}-1\Big)=\sum_{i\in\text{supp}(p)}q_i-1\le0 .$$
Equality needs $q_i=p_i$ on the support and $\sum_{\text{supp}(p)}q_i=1$, i.e. $q=p$. (If some $q_i=0$ with $p_i>0$, the left side is $-\infty$ and the inequality holds trivially.)
2. **$\text{KL}=+\infty$ iff some $p_i>0$ has $q_i=0$**: $q$ does not cover the support of $p$, the term $-p_i\log 0$ is $+\infty$.
3. **Asymmetry, worked example.** $p=(1,0)$, $q=(\tfrac12,\tfrac12)$: $\text{KL}(p\|q)=1\cdot\log\frac{1}{1/2}=\log2$, but $\text{KL}(q\|p)=\tfrac12\log\frac{1/2}{1}+\tfrac12\log\frac{1/2}{0}=+\infty$.
4. **Entropy bounds** $0\le H(p)\le\log C$. The lower bound holds because $-p_i\log p_i\ge0$ for $p_i\in[0,1]$. For the upper bound, take $q=$ uniform: $0\le\text{KL}(p\|q)=\sum_ip_i\log p_i+\log C=\log C-H(p)$.
5. **Cross-entropy decomposition.** $H(p,q)=-\sum_ip_i\log q_i=H(p)+\text{KL}(p\|q)$. Minimising cross-entropy over $q$ (with $p$ fixed, e.g. the data or a teacher) is the same as minimising KL, and its minimum value is $H(p)$, not 0 (see Q7 for label smoothing).

**Computing from logits.** With $\log p = \text{log\_softmax}(z_p)$ and $\log q = \text{log\_softmax}(z_q)$, both logs are finite for finite logits (Section 2), so $\text{KL}=\sum_ip_i(\log p_i-\log q_i)$ is finite; where $p_i$ underflows to 0, the term is $0\cdot\text{finite}=0$, which is also the correct limit.

**$H$ from logits.** Substituting $\log p_i=z_i-\text{LSE}(z)$ and $\sum_ip_i=1$:
$$H=-\sum_ip_i\big(z_i-\text{LSE}(z)\big)=\text{LSE}(z)-\sum_i p_i z_i .$$
- The argument convention of `F.kl_div(input, target)` is counterintuitive: `input` is **log q** (the model), `target` is **p**, and it computes $\text{KL}(p\|q)$; also `reduction="mean"` averages over all elements (not per-sample), so use `"batchmean"`. In addition it yields NaN when $p_i=0, q_i=0$ ($0\cdot(-\infty)$).
'''),
    ex(r'''
def entropy(p, dim=-1):
    """p: probabilities (rows sum to 1, may contain exact zeros). Return H along dim, with 0*log0 = 0 (no NaN)."""
    # TODO
    raise NotImplementedError


def entropy_from_logits(z, dim=-1):
    """z: logits. H(softmax(z)) computed stably: logsumexp(z) - sum softmax(z) * z. Finite for |z| = 1e4."""
    # TODO
    raise NotImplementedError


def kl_div_probs(p, q, dim=-1):
    """KL(p || q) along dim for probability tensors. Terms with p == 0 contribute 0 (even if q == 0);
    p > 0 with q == 0 gives +inf. No NaN."""
    # TODO
    raise NotImplementedError


def kl_div_logits(zp, zq, dim=-1):
    """KL(softmax(zp) || softmax(zq)) computed from logits via log_softmax. Always finite for finite logits."""
    # TODO
    raise NotImplementedError
''', r'''
def entropy(p, dim=-1):
    """p: probabilities (rows sum to 1, may contain exact zeros). Return H along dim, with 0*log0 = 0 (no NaN)."""
    return -torch.xlogy(p, p).sum(dim)          # xlogy(0, 0) = 0
    # equivalently: -torch.where(p > 0, p * p.clamp_min(tiny).log(), 0).sum(dim)


def entropy_from_logits(z, dim=-1):
    """z: logits. H(softmax(z)) computed stably: logsumexp(z) - sum softmax(z) * z. Finite for |z| = 1e4."""
    logp = stable_log_softmax(z, dim)
    p = logp.exp()
    return -(p * logp).sum(dim)                 # p underflows to 0 where logp is very negative -> 0 * finite = 0


def kl_div_probs(p, q, dim=-1):
    """KL(p || q) along dim for probability tensors. Terms with p == 0 contribute 0 (even if q == 0);
    p > 0 with q == 0 gives +inf. No NaN."""
    terms = torch.xlogy(p, p) - torch.xlogy(p, q)   # xlogy(p, 0) = -inf when p > 0 -> +inf term
    return terms.sum(dim)


def kl_div_logits(zp, zq, dim=-1):
    """KL(softmax(zp) || softmax(zq)) computed from logits via log_softmax. Always finite for finite logits."""
    logp = stable_log_softmax(zp, dim)
    logq = stable_log_softmax(zq, dim)
    return (logp.exp() * (logp - logq)).sum(dim)
'''),
    code(r'''
from scipy.special import rel_entr
from scipy.stats import entropy as sp_entropy
p = torch.tensor([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5], [1.0, 0.0, 0.0]], dtype=torch.float64)
q = torch.tensor([[0.25, 0.75, 0.0], [0.1, 0.1, 0.8], [0.5, 0.5, 0.0]], dtype=torch.float64)
assert_close(entropy(p), torch.distributions.Categorical(probs=p).entropy())
assert_close(entropy(p), torch.from_numpy(sp_entropy(p.numpy(), axis=-1)))
assert_close(kl_div_probs(p, q), torch.from_numpy(rel_entr(p.numpy(), q.numpy()).sum(-1)))
q_bad = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float64)
assert float(kl_div_probs(p[:1], q_bad)) == float("inf"), "p>0 where q=0 -> inf"
print("F.kl_div NaN pitfall (p=q=0 entry):", F.kl_div(q.log(), p, reduction="none").sum(-1).tolist())

zp, zq = torch.randn(4, 6) * 3, torch.randn(4, 6) * 3
assert_close(kl_div_logits(zp, zq), F.kl_div(F.log_softmax(zq, -1), F.log_softmax(zp, -1), reduction="none", log_target=True).sum(-1))
assert_close(entropy_from_logits(zp), torch.distributions.Categorical(logits=zp).entropy())
ext_p, ext_q = torch.tensor([[1e4, -1e4, 0.0]]), torch.tensor([[-1e4, 1e4, 0.0]])
assert torch.isfinite(kl_div_logits(ext_p, ext_q)).all() and torch.isfinite(entropy_from_logits(ext_p)).all()
print("KL from extreme logits:", kl_div_logits(ext_p, ext_q).item())
assert (kl_div_logits(zp, zq) >= -1e-6).all() and torch.allclose(kl_div_logits(zp, zp), torch.zeros(4), atol=1e-6)
print("✅ entropy / entropy_from_logits / kl_div_probs / kl_div_logits")
'''),

    # ------------------------------------------------------------------ Q&A
    md(r'''
## NaN debugging checklist (when asked in an interview "loss became NaN, what do you check?")

1. `exp` overflow (softmax / sigmoid not stabilized) → inf → `inf - inf` / `inf / inf` = NaN.
2. `log(0)`, the gradient of `sqrt` at 0, division by 0 (std=0, count=0, fully masked rows).
3. fp16 overflow (> 65504) → use loss scaling / bf16 / do key reductions in fp32.
4. The unselected branch of `torch.where` produces inf/NaN → NaN gradient.
5. Learning rate too large / exploding gradients → gradient clipping.
6. Tools: `torch.autograd.set_detect_anomaly(True)`, `torch.isfinite(t).all()` assertions, printing max/min layer by layer.

> 🗣️ **How to say it in the interview**
> "My first suspects for NaNs are exp overflow, log or division at zero, and fully masked softmax rows. I'd add isfinite assertions after each block, turn on anomaly detection to find the first op producing NaN in backward, and check whether the issue only appears in fp16."

## Interview follow-up Q&A

**Q1. Why does subtracting the max not change the softmax result? Can we subtract the min instead?**
<details><summary>Answer</summary>

Softmax is invariant to adding a constant: in $e^{x_i-c}/\sum_j e^{x_j-c}$, numerator and denominator are both multiplied by $e^{-c}$, which cancels exactly. Any $c$ is therefore *mathematically* allowed; the choice only affects floating point. Subtracting the min does not work: the other exponents become $x_j-\min\ge0$, up to the range of the row, so $e^{\text{range}}$ overflows as soon as the range exceeds 88.7 (float32). Subtracting the max guarantees all exponents are $\le 0$ (no overflow) and the denominator is $\ge 1$ (no division by 0, no $\log 0$).
</details>

**Q2. Why can't log_softmax be written as `log(softmax(x))`?**
<details><summary>Answer</summary>

Very small probabilities in softmax underflow to 0, `log(0) = -inf`, cross-entropy becomes inf, and the gradient is NaN. `x - logsumexp(x)` directly gives a finite, large negative number. It also saves one exp/log, so it is faster and more accurate.
</details>

**Q3. Does BatchNorm's running_var use biased or unbiased variance?**
<details><summary>Answer</summary>

In training, the **biased** var of the current batch is used for normalization, but the `running_var` update uses the **unbiased** var (multiplied by $\frac{n}{n-1}$). At eval time the running statistics are used. When $n=1$ (e.g. batch=1 and spatial size 1×1), training mode raises an error because the variance cannot be estimated.
</details>

**Q4. How does multi-GPU SyncBatchNorm get the global mean/var? What if the per-GPU batch sizes differ?**
<details><summary>Answer</summary>

Each GPU computes (count, sum, sum of squares) or (count, mean, M2), then all-gathers and merges. Using (count, mean, M2) + Chan's merge formula is more stable and naturally supports different counts and empty shards; with sum/sumsq you must watch out for the cancellation in $E[x^2]-E[x]^2$ (PyTorch's implementation actually uses a Welford-style merge). Directly averaging the per-GPU var is wrong (it misses the between-group variance term $\delta^2 n_a n_b / n$).
</details>

**Q5. What should you watch out for in fp16 and bf16 training respectively?**
<details><summary>Answer</summary>

fp16: small range (max 65504, min normal 6e-5) → activations/gradients easily overflow/underflow, so you need **loss scaling** (GradScaler). bf16: same range as fp32, usually no loss scaling needed, but it has only ~8 bits of mantissa, so accumulation and small incremental updates (such as `w += lr*g`) lose precision → keep master weights / optimizer state in fp32 and do reductions in fp32. Softmax, norms, and the loss are usually upcast to fp32.
</details>

**Q6. How do you derive the stable formula for BCE-with-logits?**
<details><summary>Answer</summary>

$\ell = -y\log\sigma(x) - (1-y)\log(1-\sigma(x))$. Using $\log\sigma(x) = -\text{softplus}(-x)$ and $\log(1-\sigma(x))=\log\sigma(-x) = -\text{softplus}(x)$ gives $\ell=y\,\text{softplus}(-x)+(1-y)\,\text{softplus}(x)$; then $\text{softplus}(-x) = \text{softplus}(x)-x$ gives $\ell = \text{softplus}(x) - xy = \max(x,0) - xy + \log(1+e^{-|x|})$. No term can overflow, and the gradient is $\sigma(x)-y\in[-1,1]$. Implementation detail: build $\max(x,0)$ and $-|x|$ from one comparison, or the gradient at exactly $x=0$ comes out as $1-y$ instead of $\tfrac12-y$.
</details>

**Q7. Is the minimum of cross-entropy still 0 under label smoothing?**
<details><summary>Answer</summary>

No. By the decomposition $H(q,p)=H(q)+\text{KL}(q\|p)$ and Gibbs' inequality, the minimum over $p$ is $H(q)$, attained exactly at $p = q$; for $\varepsilon>0$ the target $q = (1-\varepsilon)\text{onehot} + \varepsilon/C$ is not one-hot, so $H(q) > 0$ and the loss never reaches 0.
The optimal logits are finite: $p=q$ means $z_y-z_c=\log\frac{q_y}{q_c}=\log\frac{1-\varepsilon+\varepsilon/C}{\varepsilon/C}$ for every $c\ne y$ (e.g. $\approx\log 91\approx4.5$ for $\varepsilon=0.1$, $C=10$). Without smoothing ($\varepsilon=0$) the optimum $p=\text{onehot}$ is not attainable with finite logits, and the gradient $p-\text{onehot}$ keeps pushing $z_y-z_c\to\infty$. Bounding the logit gaps is the regularizing effect.
</details>

**Q8. When is the KL divergence inf? How do you avoid it in real training (e.g. VAE / distillation / RLHF)?**
<details><summary>Answer</summary>

When $p_i > 0$ and $q_i = 0$. Avoid it by: computing in logit space (`log_softmax` is always finite); clamping probabilities to a tiny value; temperature scaling; for a VAE, the Gaussian KL has the closed form $\frac12\sum(\mu^2 + \sigma^2 - 1 - \log\sigma^2)$, and parameterizing with `logvar` avoids $\log 0$.
</details>

**Q9. When does `E[x²] − E[x]²` go wrong? How do you fix it?**
<details><summary>Answer</summary>

When $|\mu| \gg \sigma$ (large offset): both terms are about $\mu^2+\sigma^2$, each carries an absolute rounding error of about $u(\mu^2+\sigma^2)$, and their difference is only $\sigma^2$, so the relative error is about $u\,\kappa^2$ with $\kappa^2=1+\mu^2/\sigma^2$ (catastrophic cancellation). The result can be negative. Example: $\mu=10^4$, $\sigma=1$ in float32 gives $u\kappa^2\approx6$, i.e. 600% error. Fixes: two-pass (error about $u+(u\kappa)^2$), Welford/Chan, subtract an approximate mean first (variance is shift-invariant), or accumulate in fp64.
</details>

**Q10. Why must finite-difference gradient checks use float64? How do you choose h?**
<details><summary>Answer</summary>

Error = truncation error $\approx M_3h^2/6$ (Taylor: the even terms cancel in the central difference) + rounding error $\approx u|f|/h$. Minimising over $h$ gives $h^* \propto u^{1/3}$ and an error $\propto u^{2/3}$ (Section 10). In fp32, $u^{1/3}\approx 4\times10^{-3}$ and the best achievable error is ~$10^{-5}$ or worse, the same size as many real bugs; in fp64, $h\approx10^{-6}$ gives an error ~$10^{-10}$ to $10^{-11}$, which is very reliable.
</details>
'''),
]
