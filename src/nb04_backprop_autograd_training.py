from build import md, code, ex

CELLS = [
    md(r'''
# 04 · Backprop from First Principles, Autograd & Training Loop

> What interviewers typically look for: implementing NN building blocks from first principles (not library APIs), reasoning about shapes, and validating with small examples.
> This notebook lets you write the forward/backward of any small network **without autograd**, verify it with finite differences / autograd,
> then write optimizers from scratch (SGD / Momentum / Adam / AdamW), gradient clipping, dropout, initialization, and finally a **correct** training loop.

## Learning goals
1. Matrix-form chain rule: for $Y = XW + b$ derive $dX = dY\,W^\top,\ dW = X^\top dY,\ db = \sum_n dY$, and use the **shape trick to reverse-engineer the formula**.
2. Hand-write the backward of Linear / ReLU / sigmoid / tanh / GELU / softmax / softmax+CE / MSE.
3. Write a central-difference gradient check (float64 + relative error).
4. Implement the forward + backward of a 2-layer MLP with pure tensor operations (no autograd); plus a mini Module system.
5. Write SGD, Momentum, Adam (bias correction), and AdamW (decoupled weight decay) from scratch, and check them step by step against `torch.optim`.
6. A correct training loop (train/eval, zero_grad, no_grad), global-norm clipping, inverted dropout, Xavier/Kaiming, gradient accumulation.
7. Custom `autograd.Function` (SiLU, straight-through estimator), and the pitfalls of `detach / requires_grad / retain_grad / in-place`.

## Estimated time
- Read through + run the solutions: 50 min
- Do all exercises yourself: 2.5–3 h
- Pre-interview review (formula table + ⚠️ + Q&A): 15 min
'''),
    code(r'''
import math
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
DT = torch.float64   # use float64 whenever we compare gradients
'''),
    md(r'''
## 1. Matrix form of the chain rule — derive the formulas from shapes

**Notation and layout convention (used in the whole chapter).**
- $X\in\mathbb{R}^{N\times D_{in}}$ ($N$ samples as **rows**), $W\in\mathbb{R}^{D_{in}\times D_{out}}$, $b\in\mathbb{R}^{D_{out}}$, $Y = XW + \mathbf 1_N b^\top \in\mathbb{R}^{N\times D_{out}}$ (the code writes `X @ W + b`; broadcasting adds $b$ to every row).
- $L$ is a **scalar** loss. For any tensor $T$ we write $dT := \partial L/\partial T$ for the tensor of partial derivatives $(dT)_{\dots} = \partial L/\partial T_{\dots}$, which by definition **has the same shape as $T$**. This is the "gradient" (denominator-layout) convention used by every deep-learning framework; we never form the full Jacobian $\partial Y/\partial W$, which would be a 4-index object of size $N D_{out}\times D_{in}D_{out}$.
- $dY$ is the **upstream gradient**: it is handed to this layer by the layers above it and is treated as known.

**Element-wise derivation (scalar chain rule).** Entry by entry, $Y_{ij} = \sum_{k} X_{ik}W_{kj} + b_j$. The loss depends on $W_{kj}$ only through the entries of $Y$, so the multivariate chain rule sums over **all** of them:
$$
\frac{\partial L}{\partial W_{kj}} = \sum_{i,j'}\frac{\partial L}{\partial Y_{ij'}}\frac{\partial Y_{ij'}}{\partial W_{kj}} .
$$
Since $\partial Y_{ij'}/\partial W_{kj} = X_{ik}\,\delta_{jj'}$ ($W_{kj}$ only appears in column $j$ of $Y$), the sum over $j'$ collapses:
$$
\frac{\partial L}{\partial W_{kj}} = \sum_i dY_{ij}\,X_{ik} = \sum_i (X^\top)_{ki}\,dY_{ij} = (X^\top dY)_{kj}.
$$
In the same way, $\partial Y_{i'j}/\partial X_{ik} = W_{kj}\,\delta_{ii'}$ (sample $i$ only affects row $i$) and $\partial Y_{ij}/\partial b_{j'} = \delta_{jj'}$ for **every** $i$:
$$
\frac{\partial L}{\partial X_{ik}} = \sum_j dY_{ij}\,W_{kj} = (dY\,W^\top)_{ik},\qquad
\frac{\partial L}{\partial b_j} = \sum_i dY_{ij}.
$$

$$
\boxed{dX = dY\,W^\top\ (N\times D_{in}),\quad dW = X^\top dY\ (D_{in}\times D_{out}),\quad db = dY.\mathrm{sum}(0)\ (D_{out})}
$$

**Why the backward is a vector–Jacobian product.** Each formula above is $dX = \big(\partial Y/\partial X\big)^{\!\top}[dY]$, i.e. the transposed Jacobian applied to the upstream gradient, written without materialising the Jacobian. Reverse-mode autodiff is nothing but a chain of such products from the scalar loss downwards, which is why one backward pass gives the gradient w.r.t. *all* parameters at a cost of a small constant times the forward pass.

**Cost.** The forward $XW$ costs $2ND_{in}D_{out}$ flops; $dX$ and $dW$ each cost the same, so the backward of a linear layer is $\approx 2\times$ the forward. The backward needs $X$ (for $dW$) and $W$ (for $dX$) to be kept in memory.

**Shape trick (the fastest derivation in an interview)**: because of the convention above, a gradient always has the same shape as its tensor. $dW$ must be $(D_{in}, D_{out})$, and all you have are $X:(N,D_{in})$ and $dY:(N,D_{out})$,
so the only product you can form is $X^\top dY$; $N$ is contracted away = sum over samples. The shape argument picks the candidate; the element-wise derivation above is what proves it (shapes alone cannot distinguish, e.g., $W$ from a wrongly transposed square $W^\top$).

**The backward of a broadcast is a sum (general rule).** If a tensor $b$ is copied $N$ times (broadcast), each copy contributes its own term to $L$, and by the chain rule $\partial L/\partial b = \sum_{\text{copies}}\partial L/\partial(\text{copy})$. Conversely the backward of a sum is a broadcast. The same reasoning explains $dW$ as a sum over samples: $W$ is "reused" by every row of $X$.

**Note the `nn.Linear` convention**: weight is stored as `(out, in)`, $Y = XW^\top + b$ ⇒ `dW = dY.T @ X` (shape `(out, in)`), `dX = dY @ W`.

**Extra leading dims**: for a token input of shape `(B, T, D_in)`, first `reshape(-1, D_in)` (so $N = BT$ rows) and then use the same formulas; $dW$ sums over **all** batch/token positions, because $W$ is shared by all of them.

🗣️ **How to say it in the interview**
> "The gradient of a parameter always has the same shape as the parameter, so dW must be D_in by D_out, and the only way to build that from X and dY is X-transpose times dY — the batch dimension gets contracted, which is the sum over examples.
> The bias is broadcast across the batch, and the backward of a broadcast is a sum, so db is dY summed over dim 0.
> For 3D token inputs I'll just flatten the leading dimensions first."
'''),
    ex(r'''
def linear_backward(dY, X, W):
    """Backward of Y = X @ W + b.
    X: (..., Din), W: (Din, Dout), dY: (..., Dout)  (arbitrary leading dims, e.g. (B, T)).
    Returns (dX, dW, db) with shapes (..., Din), (Din, Dout), (Dout,).
    """
    # TODO
    raise NotImplementedError
''', r'''
def linear_backward(dY, X, W):
    """Backward of Y = X @ W + b.
    X: (..., Din), W: (Din, Dout), dY: (..., Dout)  (arbitrary leading dims, e.g. (B, T)).
    Returns (dX, dW, db) with shapes (..., Din), (Din, Dout), (Dout,).
    """
    Din, Dout = W.shape
    X2 = X.reshape(-1, Din)          # (M, Din), M = prod(leading dims)
    dY2 = dY.reshape(-1, Dout)       # (M, Dout)
    dX = dY @ W.T                    # (..., Din)
    dW = X2.T @ dY2                  # (Din, Dout)
    db = dY2.sum(0)                  # (Dout,)
    return dX, dW, db
'''),
    code(r'''
# tests: compare against autograd in float64, for 2D and 3D inputs
for shape in [(5, 4), (2, 3, 4)]:
    X = torch.randn(*shape, dtype=DT, requires_grad=True)
    W = torch.randn(4, 6, dtype=DT, requires_grad=True)
    b = torch.randn(6, dtype=DT, requires_grad=True)
    Y = X @ W + b
    dY = torch.randn_like(Y)
    Y.backward(dY)
    dX, dW, db = linear_backward(dY, X.detach(), W.detach())
    assert_close(dX, X.grad); assert_close(dW, W.grad); assert_close(db, b.grad)
print("✅ linear_backward")
'''),
    code(r'''
# Worked example (2 samples, 2 -> 2): L = sum(Y) so dY = all ones.
# Then dW[k, j] = sum_i X[i, k]  (column sums of X, repeated for every j),
#      dX[i, k] = sum_j W[k, j]  (row sums of W, repeated for every sample i),
#      db[j]    = N = 2.
X = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=DT)
W = torch.tensor([[1.0, -1.0], [2.0, 0.5]], dtype=DT)
dY = torch.ones(2, 2, dtype=DT)
dX, dW, db = dY @ W.T, X.T @ dY, dY.sum(0)
print("dW =", dW.tolist())   # [[4, 4], [6, 6]]: column sums of X are 1+3=4 and 2+4=6
print("dX =", dX.tolist())   # [[0, 2.5], [0, 2.5]]: row sums of W are 1-1=0 and 2+0.5=2.5
print("db =", db.tolist())   # [2, 2]
assert dW.tolist() == [[4.0, 4.0], [6.0, 6.0]] and dX.tolist() == [[0.0, 2.5], [0.0, 2.5]]
'''),
    md(r'''
## 2. Backward of element-wise activations and softmax

**Element-wise functions.** If $y=f(x)$ is applied entry by entry ($y_i = f(x_i)$, any shape), then $\partial y_i/\partial x_j = f'(x_i)\,\delta_{ij}$: the Jacobian is **diagonal**, and the chain rule $dx_j = \sum_i dy_i\,\partial y_i/\partial x_j$ collapses to
$$
dx = dy\odot f'(x)\qquad(\odot = \text{element-wise product, cost } O(\text{numel})).
$$
A common trick: **express the derivative in terms of the forward output**, so backward can reuse the cached $y$ instead of recomputing $f$:

- **sigmoid.** $\sigma(x) = (1+e^{-x})^{-1}$ ⇒ $\sigma'(x) = \dfrac{e^{-x}}{(1+e^{-x})^2} = \underbrace{\dfrac{1}{1+e^{-x}}}_{\sigma}\cdot\underbrace{\dfrac{e^{-x}}{1+e^{-x}}}_{1-\sigma} = \sigma(1-\sigma)$. Maximum $1/4$ at $x=0$, which is one reason deep sigmoid stacks have vanishing gradients (each layer multiplies the gradient by at most $1/4$ times a weight).
- **tanh.** $\tanh = \sinh/\cosh$ ⇒ $\tanh' = (\cosh^2-\sinh^2)/\cosh^2 = 1-\tanh^2$ (using $\cosh^2-\sinh^2=1$). Equivalently $\tanh x = 2\sigma(2x)-1$.
- **SiLU.** Product rule: $(x\sigma)' = \sigma + x\sigma(1-\sigma) = \sigma\,(1 + x(1-\sigma))$.
- **GELU (exact).** $\Phi' = \varphi$ (standard normal density) ⇒ $(x\Phi)' = \Phi + x\varphi$.
- **GELU (tanh).** Write $u(x)=\sqrt{2/\pi}\,(x+0.044715x^3)$, so $u' = \sqrt{2/\pi}\,(1+3\cdot0.044715x^2)$; product rule plus chain rule on $\tanh u$ gives the table entry.

| Function | forward | $f'$ | What backward needs cached |
|---|---|---|---|
| ReLU | $\max(0,x)$ | $\mathbb{1}[x>0]$ | x (or mask) |
| sigmoid | $\sigma(x)=\frac{1}{1+e^{-x}}$ | $\sigma(1-\sigma)$ | y |
| tanh | $\tanh x$ | $1-\tanh^2 x$ | y |
| SiLU | $x\sigma(x)$ | $\sigma(x)\,(1 + x(1-\sigma(x)))$ | x |
| GELU (exact) | $x\Phi(x)$ | $\Phi(x) + x\varphi(x)$ | x |
| GELU (tanh) | $\tfrac12 x(1+\tanh u)$, $u=\sqrt{2/\pi}(x+0.044715x^3)$ | $\tfrac12(1+\tanh u) + \tfrac12 x(1-\tanh^2u)\sqrt{2/\pi}(1+3\cdot0.044715x^2)$ | x |

**Softmax** (along the last dim, one row $z\in\mathbb R^C$; rows are independent). $p_i = e^{z_i}/S$ with $S=\sum_k e^{z_k}$. Softmax is **not** element-wise: every $p_i$ depends on every $z_j$ through $S$. Differentiate $\log p_i = z_i - \log S$:
$$
\frac{\partial \log p_i}{\partial z_j} = \delta_{ij} - \frac{e^{z_j}}{S} = \delta_{ij}-p_j
\quad\Rightarrow\quad
\frac{\partial p_i}{\partial z_j} = p_i\,\frac{\partial \log p_i}{\partial z_j} = p_i(\delta_{ij}-p_j),
\qquad J = \mathrm{diag}(p) - pp^\top .
$$
Then the vector–Jacobian product (note $J$ is symmetric, so $J^\top = J$):
$$
dz_j = \sum_i dp_i\,p_i(\delta_{ij}-p_j) = p_j\,dp_j - p_j\sum_i dp_i p_i = p_j\Big(dp_j - \langle dp, p\rangle\Big)
\quad\Rightarrow\quad dz = p\odot\big(dp - \langle dp, p\rangle\,\mathbf 1\big).
$$
Three facts worth stating:
1. **Cost**: $O(C)$ per row instead of the $O(C^2)$ of forming $J$.
2. **The gradient sums to zero**: $\sum_j dz_j = \langle p, dp\rangle - \langle dp,p\rangle\sum_j p_j = 0$. Reason: softmax is invariant to adding a constant to all logits ($J\mathbf 1 = p - p\,(p^\top\mathbf 1) = 0$), so the gradient has no component along $\mathbf 1$.
3. This is exactly the formula used in attention backward (`D = rowsum(dO ⊙ O)` in FlashAttention computes the $\langle dp,p\rangle$ term).

⚠️ ReLU is not differentiable at 0; PyTorch's convention is a derivative of 0 (`x > 0`, not `>=`). Any value in $[0,1]$ is a valid subgradient; the choice matters only for exactly-zero inputs (e.g. after a previous ReLU or with padded zeros).
'''),
    ex(r'''
def relu_backward(dY, X):
    """dY, X: same shape. Returns dX (gradient 0 at X == 0, like PyTorch)."""
    # TODO
    raise NotImplementedError


def sigmoid_backward(dY, Y):
    """Y = sigmoid(X) (forward OUTPUT). Returns dX."""
    # TODO
    raise NotImplementedError


def tanh_backward(dY, Y):
    """Y = tanh(X) (forward OUTPUT). Returns dX."""
    # TODO
    raise NotImplementedError


def softmax_backward(dP, P):
    """P = softmax(Z, dim=-1) (forward OUTPUT), dP = dL/dP, both (..., C). Returns dZ (..., C)."""
    # TODO
    raise NotImplementedError
''', r'''
def relu_backward(dY, X):
    """dY, X: same shape. Returns dX (gradient 0 at X == 0, like PyTorch)."""
    return dY * (X > 0).to(dY.dtype)


def sigmoid_backward(dY, Y):
    """Y = sigmoid(X) (forward OUTPUT). Returns dX."""
    return dY * Y * (1 - Y)


def tanh_backward(dY, Y):
    """Y = tanh(X) (forward OUTPUT). Returns dX."""
    return dY * (1 - Y * Y)


def softmax_backward(dP, P):
    """P = softmax(Z, dim=-1) (forward OUTPUT), dP = dL/dP, both (..., C). Returns dZ (..., C)."""
    return P * (dP - (dP * P).sum(-1, keepdim=True))
'''),
    code(r'''
# tests
def autograd_grad(fn, x, dy):
    x = x.clone().requires_grad_(True)
    y = fn(x); y.backward(dy)
    return x.grad

X = torch.randn(4, 7, dtype=DT); X[0, 0] = 0.0      # include the kink
dY = torch.randn(4, 7, dtype=DT)
assert_close(relu_backward(dY, X), autograd_grad(torch.relu, X, dY))
assert_close(sigmoid_backward(dY, torch.sigmoid(X)), autograd_grad(torch.sigmoid, X, dY))
assert_close(tanh_backward(dY, torch.tanh(X)), autograd_grad(torch.tanh, X, dY))
sm = lambda z: torch.softmax(z, dim=-1)
assert_close(softmax_backward(dY, sm(X)), autograd_grad(sm, X, dY))
print("✅ activation backward")
'''),
    ex(r'''
def gelu_tanh(x):
    """GELU, tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))."""
    # TODO
    raise NotImplementedError


def gelu_tanh_backward(dY, X):
    """Gradient of gelu_tanh at X, times dY. Same shape as X."""
    # TODO
    raise NotImplementedError


def gelu_exact_backward(dY, X):
    """Gradient of exact GELU x * Phi(x) (Phi = standard normal CDF) at X, times dY."""
    # TODO
    raise NotImplementedError
''', r'''
def gelu_tanh(x):
    """GELU, tanh approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 x^3)))."""
    c = math.sqrt(2.0 / math.pi)
    return 0.5 * x * (1.0 + torch.tanh(c * (x + 0.044715 * x ** 3)))


def gelu_tanh_backward(dY, X):
    """Gradient of gelu_tanh at X, times dY. Same shape as X."""
    c = math.sqrt(2.0 / math.pi)
    t = torch.tanh(c * (X + 0.044715 * X ** 3))
    du = c * (1.0 + 3 * 0.044715 * X ** 2)
    return dY * (0.5 * (1.0 + t) + 0.5 * X * (1.0 - t * t) * du)


def gelu_exact_backward(dY, X):
    """Gradient of exact GELU x * Phi(x) (Phi = standard normal CDF) at X, times dY."""
    Phi = 0.5 * (1.0 + torch.erf(X / math.sqrt(2.0)))
    phi = torch.exp(-0.5 * X * X) / math.sqrt(2.0 * math.pi)
    return dY * (Phi + X * phi)
'''),
    code(r'''
# tests
X = torch.randn(5, 9, dtype=DT) * 3; dY = torch.randn(5, 9, dtype=DT)
assert_close(gelu_tanh(X), F.gelu(X, approximate="tanh"))
assert_close(gelu_tanh_backward(dY, X), autograd_grad(lambda x: F.gelu(x, approximate="tanh"), X, dY))
assert_close(gelu_exact_backward(dY, X), autograd_grad(F.gelu, X, dY))
print("max |gelu_tanh - gelu_exact| for x ~ 3*randn:", (F.gelu(X, approximate="tanh") - F.gelu(X)).abs().max().item())
print("✅ gelu backward")
'''),
    md(r'''
## 3. Loss backward: fused softmax + cross-entropy gradient, MSE

**Notation.** Logits $z\in\mathbb{R}^{N\times C}$ ($N$ samples, $C$ classes), integer labels $y_n\in\{0,\dots,C-1\}$, probabilities $p_{n,c} = e^{z_{n,c}}/\sum_k e^{z_{n,k}}$, one-hot matrix $Y_{n,c} = \mathbb 1[c=y_n]$, **mean** reduction over the batch:
$$
L = \frac1N\sum_n \ell_n,\qquad \ell_n = -\log p_{n,y_n} = -z_{n,y_n} + \log\sum_c e^{z_{n,c}} .
$$
**Derivation 1 (direct).** $\ell_n$ depends only on row $n$ of $z$. The first term is linear in $z$; the derivative of the log-sum-exp is the softmax:
$$
\frac{\partial \ell_n}{\partial z_{n,c}} = -\mathbb{1}[c=y_n] + \frac{e^{z_{n,c}}}{\sum_k e^{z_{n,k}}} = p_{n,c} - \mathbb{1}[c=y_n]
\quad\Rightarrow\quad
\boxed{dz = \frac{\mathrm{softmax}(z) - \mathrm{onehot}(y)}{N}}
$$
the factor $1/N$ coming from $\partial L/\partial \ell_n = 1/N$.

**Derivation 2 (through the softmax backward of Section 2, as a consistency check).** $L$ depends on $p$ only through $p_{n,y_n}$, so $dp_{n,c} = -\mathbb 1[c=y_n]/(N\,p_{n,y_n})$. Then $\langle dp_n, p_n\rangle = -p_{n,y_n}/(N p_{n,y_n}) = -1/N$ and
$$
dz_{n,c} = p_{n,c}\big(dp_{n,c} + \tfrac1N\big) = -\frac{\mathbb 1[c=y_n]}{N} + \frac{p_{n,c}}{N},
$$
the same result. The fused form is preferred because it never forms $1/p_{n,y_n}$: if $p_{n,y_n}$ underflows to 0 (a confidently wrong prediction), the two-step route computes $0\cdot\infty=$ `nan`, while the fused form gives the correct, bounded gradient $-1/N$.

**Properties you can test.** Each row of $dz$ sums to 0 ($\sum_c p_{n,c}=1=\sum_c Y_{n,c}$), every entry lies in $[-1/N, 1/N]$, and the gradient vanishes only when $p_n = $ onehot, i.e. in the limit $z_{n,y_n}-z_{n,c}\to\infty$.

**Numerical stability (log-sum-exp trick)**: for any constant $m$, $\log\sum_c e^{z_c} = m + \log\sum_c e^{z_c - m}$ (factor $e^{m}$ out of the sum) — the identity is **exact**. Choosing $m=\max_c z_c$ makes every exponent $\le 0$, so `exp` cannot overflow, and the largest term equals $e^0=1$, so the sum is in $[1, C]$ and its log is finite. Without the shift, $z=1000$ makes `exp` overflow to `inf` (float64 overflows above $\approx 709.8$, float32 above $\approx 88.7$).

**MSE** (mean over **all** $M$ = `numel` elements): $L = \frac{1}{M}\sum_i (p_i - t_i)^2$ ⇒ $\partial L/\partial p_i = \frac{1}{M}\cdot 2(p_i-t_i)$, i.e. $dp = \frac{2}{M}(p-t)$.

⚠️ **Common pitfalls**
- Forgetting to divide by $N$ (reduction='mean') — gradients are N times too large, equivalent to multiplying the learning rate by N.
- Computing `-log(softmax(z))` separately: softmax underflows to 0 → `log(0) = -inf`. Use `log_softmax` / logsumexp.
- The mean in MSE is over **all elements** (N·D), not just N.
'''),
    ex(r'''
def softmax_cross_entropy(logits, targets):
    """logits: (N, C) float; targets: (N,) int64 class indices.
    Returns (loss, dlogits): loss is a 0-dim tensor = mean over N of -log softmax(logits)[n, targets[n]];
    dlogits: (N, C) = dloss/dlogits. Must be numerically stable for logits ~ 1e3.
    """
    # TODO
    raise NotImplementedError


def mse_loss(pred, target):
    """pred, target: same shape. Returns (loss, dpred): loss = mean over ALL elements of (pred - target)^2."""
    # TODO
    raise NotImplementedError
''', r'''
def softmax_cross_entropy(logits, targets):
    """logits: (N, C) float; targets: (N,) int64 class indices.
    Returns (loss, dlogits): loss is a 0-dim tensor = mean over N of -log softmax(logits)[n, targets[n]];
    dlogits: (N, C) = dloss/dlogits. Must be numerically stable for logits ~ 1e3.
    """
    N = logits.shape[0]
    z = logits - logits.max(dim=1, keepdim=True).values      # stable shift
    logsumexp = torch.log(torch.exp(z).sum(dim=1, keepdim=True))
    logp = z - logsumexp                                      # (N, C) log-softmax
    loss = -logp[torch.arange(N), targets].mean()
    dlogits = torch.exp(logp)
    dlogits[torch.arange(N), targets] -= 1.0
    return loss, dlogits / N


def mse_loss(pred, target):
    """pred, target: same shape. Returns (loss, dpred): loss = mean over ALL elements of (pred - target)^2."""
    diff = pred - target
    return diff.pow(2).mean(), 2.0 * diff / diff.numel()
'''),
    code(r'''
# tests
logits = torch.randn(6, 5, dtype=DT, requires_grad=True); y = torch.randint(0, 5, (6,))
ref = F.cross_entropy(logits, y); ref.backward()
loss, dlog = softmax_cross_entropy(logits.detach(), y)
assert_close(loss, ref.detach()); assert_close(dlog, logits.grad)
# each row of the gradient sums to 0 (softmax sums to 1, onehot sums to 1)
assert_close(dlog.sum(1), torch.zeros(6, dtype=DT))
# huge logits: no inf/nan
big = torch.tensor([[1000.0, 0.0, -1000.0], [0.0, 1000.0, 999.0]], dtype=DT)
l, g = softmax_cross_entropy(big, torch.tensor([0, 2]))
assert torch.isfinite(l) and torch.isfinite(g).all()
assert_close(l, F.cross_entropy(big, torch.tensor([0, 2])))

p = torch.randn(4, 3, dtype=DT, requires_grad=True); t = torch.randn(4, 3, dtype=DT)
ref = F.mse_loss(p, t); ref.backward()
l, dp = mse_loss(p.detach(), t)
assert_close(l, ref.detach()); assert_close(dp, p.grad)
print("✅ softmax_cross_entropy / mse_loss")
'''),
    md(r'''
## 4. Finite-difference gradient check

**Notation.** $f:\mathbb R^P\to\mathbb R$ a scalar function (the loss as a function of one tensor flattened to $P$ entries), $e_i$ the $i$-th unit vector, step $h>0$. Assume $f$ is three times continuously differentiable near $x$ (this fails at kinks, see below). Write $\phi(t) = f(x+te_i)$, so $\phi'(0)=\partial f/\partial x_i$.

**Central difference**
$$
\frac{\partial f}{\partial x_i} \approx \frac{f(x + h e_i) - f(x - h e_i)}{2h}.
$$
**Why the error is $O(h^2)$ (Taylor expansion).**
$$
\phi(\pm h) = \phi(0) \pm h\phi'(0) + \tfrac{h^2}{2}\phi''(0) \pm \tfrac{h^3}{6}\phi^{(3)}(0) + O(h^4).
$$
Subtracting, the even-order terms ($\phi(0)$, $\phi''$) cancel:
$$
\frac{\phi(h)-\phi(-h)}{2h} = \phi'(0) + \frac{h^2}{6}\phi^{(3)}(0) + O(h^4).
$$
The **forward difference** $(\phi(h)-\phi(0))/h = \phi'(0) + \frac h2\phi''(0)+O(h^2)$ keeps the $\phi''$ term, so its truncation error is only $O(h)$.

**Why float64, and how to choose $h$ (rounding vs truncation).** Each evaluation of $f$ is computed with a relative rounding error of order the unit roundoff $u$ ($u\approx1.1\times10^{-16}$ in float64, $6\times10^{-8}$ in float32), i.e. an absolute error $\lesssim u|f|$. The difference of two such values carries an absolute error of up to $\approx 2u|f|$, which is then divided by $2h$. So the total error is roughly
$$
E(h)\approx \underbrace{\frac{h^2}{6}|\phi^{(3)}|}_{\text{truncation}} + \underbrace{\frac{u|f|}{h}}_{\text{rounding}},\qquad
E'(h)=0\ \Rightarrow\ h^\star = \Big(\frac{3u|f|}{|\phi^{(3)}|}\Big)^{1/3}\sim u^{1/3},\quad E(h^\star)\sim u^{2/3}
$$
(when $|f|$ and $|\phi^{(3)}|$ are of order 1).
- float64: $u^{1/3}\approx 5\times10^{-6}$, best attainable error $\sim u^{2/3}\approx 2\times 10^{-11}$. Hence $h\approx10^{-5}$–$10^{-6}$.
- float32: $u^{1/3}\approx 4\times10^{-3}$, best error only $\sim 10^{-5}$; with $h=10^{-6}$ the rounding term is $u/h\approx 0.06$, i.e. the "gradient" is mostly noise. This is why gradient checks **must use float64**. The code cell after the tests measures $E(h)$ for both dtypes.

**Comparing two gradients: the relative error.** For the analytic gradient $a$ and the numerical one $b$ (both shaped like $x$),
$$
\mathrm{rel}(a,b) = \frac{\max_i|a_i-b_i|}{\max_i(|a_i|+|b_i|)} .
$$
- **Scale-invariant**: multiplying $f$ by $c\neq 0$ multiplies numerator and denominator by $|c|$, so one threshold works for every loss scale (an absolute error of $10^{-6}$ is excellent for gradients of size $10^3$ and meaningless for gradients of size $10^{-6}$).
- **Symmetric** in $a,b$, and **bounded**: $|a_i-b_i|\le|a_i|+|b_i|$, so $\mathrm{rel}\in[0,1]$; a value near 1 means e.g. one gradient is zero where the other is not, or the signs are flipped.
- Taking the **max over all entries** in the denominator (instead of a per-entry ratio) avoids huge ratios at entries where the true gradient is essentially 0. The `tiny` clamp handles $a=b=0$.
- Rules of thumb (heuristics, for float64 and smooth $f$): $<10^{-7}$ great; $\sim10^{-4}$ suspicious; $>10^{-2}$ almost certainly a bug.

**Kinks.** At a non-differentiable point the Taylor argument fails. For ReLU, if some pre-activation satisfies $|x_i|<h$, the two evaluations straddle the kink and the difference quotient returns a mixture of the two one-sided slopes (e.g. $1/2$ when $x_i=0$), which disagrees with the subgradient your backward uses — not a bug in your code. Use inputs away from kinks.

**Cost.** $2P$ evaluations of $f$, i.e. $O(P\cdot F)$ where $F$ is the cost of one forward pass, against $\approx 3F$ for one forward + backward. Use it only on tiny examples (or on a random subset of coordinates).

🗣️ **How to say it in the interview**
> "To validate my backward I'd do a central-difference check in float64 on a tiny input — central differences have O(h²) truncation error, and float64 avoids round-off dominating.
> I'd compare with a relative error, since absolute error depends on the gradient scale."
'''),
    ex(r'''
def numerical_grad(f, x, h=1e-6):
    """Central-difference gradient of scalar function f at x.
    f: callable taking a tensor shaped like x and returning a 0-dim tensor (or float).
    x: float64 tensor (any shape). Must NOT modify x permanently.
    Returns tensor shaped like x.
    """
    # TODO
    raise NotImplementedError


def rel_error(a, b, tiny=1e-12):
    """max |a - b| / max(max(|a| + |b|), tiny) as a Python float."""
    # TODO
    raise NotImplementedError
''', r'''
def numerical_grad(f, x, h=1e-6):
    """Central-difference gradient of scalar function f at x.
    f: callable taking a tensor shaped like x and returning a 0-dim tensor (or float).
    x: float64 tensor (any shape). Must NOT modify x permanently.
    Returns tensor shaped like x.
    """
    x = x.detach().clone()
    grad = torch.zeros_like(x)
    flat, gflat = x.view(-1), grad.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + h; fp = float(f(x))
        flat[i] = old - h; fm = float(f(x))
        flat[i] = old                                          # restore
        gflat[i] = (fp - fm) / (2 * h)
    return grad


def rel_error(a, b, tiny=1e-12):
    """max |a - b| / max(max(|a| + |b|), tiny) as a Python float."""
    num = (a - b).abs().max()
    den = (a.abs() + b.abs()).max().clamp(min=tiny)
    return float(num / den)
'''),
    code(r'''
# tests
x = torch.randn(3, 4, dtype=DT)
x0 = x.clone()
f = lambda t: (torch.sin(t) * t ** 2).sum()
g_num = numerical_grad(f, x)
g_true = torch.cos(x) * x ** 2 + 2 * x * torch.sin(x)
assert same_values(x, x0), "x was modified"
print("rel error (float64):", rel_error(g_num, g_true))
assert rel_error(g_num, g_true) < 1e-8
# float32 is much worse -- this is why we use float64
g32 = numerical_grad(lambda t: (torch.sin(t) * t ** 2).sum(), x.float(), h=1e-6)
print("rel error (float32, h=1e-6):", rel_error(g32.double(), g_true))
assert abs(rel_error(torch.tensor([1.0, 2.0]), torch.tensor([1.0, 3.0])) - 0.2) < 1e-6   # 1 / 5
assert rel_error(torch.zeros(3), torch.zeros(3)) == 0.0
# check a softmax-CE gradient numerically too (reference gradient: softmax - onehot, divided by N)
logits = torch.randn(4, 3, dtype=DT); y = torch.tensor([0, 2, 1, 1])
ce_ref = lambda z: F.cross_entropy(z, y)
ce_grad = (torch.softmax(logits, 1) - F.one_hot(y, 3).to(DT)) / 4
assert rel_error(numerical_grad(ce_ref, logits), ce_grad) < 1e-7
print("✅ numerical_grad / rel_error")
'''),
    code(r'''
# Worked example: error of the central difference vs h, for f(x) = sin(x) at x = 1 (exact f'(1) = cos 1).
# Large h: truncation error ~ h^2/6 * |f^(3)| dominates (100x smaller per 10x smaller h).
# Small h: rounding error ~ u|f|/h dominates (10x LARGER per 10x smaller h).
x1 = 1.0
for dtype, u in ((torch.float64, 2.0 ** -53), (torch.float32, 2.0 ** -24)):
    row = []
    for h in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8):
        xp, xm = torch.tensor(x1 + h, dtype=dtype), torch.tensor(x1 - h, dtype=dtype)
        est = (torch.sin(xp) - torch.sin(xm)).item() / (2 * h)
        row.append(f"{h:.0e}:{abs(est - math.cos(x1)):.0e}")
    print(f"{str(dtype)[6:]:7s} u^(1/3)={u ** (1 / 3):.0e} | error by h  ", "  ".join(row))
'''),
    md(r'''
## 5. Two-layer MLP: pure hand-written forward + backward (no autograd)

Network: $X(N,D) \xrightarrow{W_1,b_1} H_{pre}(N,H) \xrightarrow{\text{ReLU}} A(N,H) \xrightarrow{W_2,b_2} Z(N,C) \xrightarrow{\text{CE}} L$

Here $N$ = batch size, $D$ = input dim, $H$ = hidden width, $C$ = number of classes; $W_1\in\mathbb R^{D\times H}$, $b_1\in\mathbb R^{H}$, $W_2\in\mathbb R^{H\times C}$, $b_2\in\mathbb R^{C}$; mean cross-entropy as in Section 3.

**Backward (from back to front, write the shape at every step).** The graph is a chain, so each gradient is obtained from the one above it by a single rule already derived: Section 3 for the loss, Section 1 for each linear layer (with $A$ or $X$ playing the role of the layer input), Section 2 for the ReLU.
$$
\begin{aligned}
dZ &= (\mathrm{softmax}(Z)-\mathrm{onehot}(y))/N &&(N,C) &&\text{softmax + CE, Section 3}\\
dW_2 &= A^\top dZ &&(H,C)\qquad db_2 = \textstyle\sum_n dZ\ (C) &&\text{linear, input } A\\
dA &= dZ\,W_2^\top &&(N,H) &&\text{linear, input gradient}\\
dH_{pre} &= dA\odot\mathbb{1}[H_{pre}>0] &&(N,H) &&\text{ReLU (diagonal Jacobian)}\\
dW_1 &= X^\top dH_{pre} &&(D,H)\qquad db_1 = \textstyle\sum_n dH_{pre}\ (H) &&\text{linear, input } X
\end{aligned}
$$
$dX = dH_{pre}W_1^\top$ is not needed (the data is not a parameter), so it is skipped.

**What must be cached, and why.** Every backward rule above uses a forward quantity: $A$ for $dW_2$, $W_2$ for $dA$, the sign pattern of $H_{pre}$ for the ReLU, $X$ for $dW_1$, and $p=\mathrm{softmax}(Z)$ for $dZ$. That is $O(N(D+2H+C))$ numbers for this network — in general, activation memory grows linearly with batch size and depth, and is usually larger than the parameter memory during training. Gradient checkpointing trades it for compute: discard some activations and recompute them from the nearest saved one during backward.

**Cost.** Forward $\approx 2N(DH+HC)$ flops, backward $\approx 2\times$ that (two matmuls per linear layer, minus the skipped $dX$).

🗣️ **How to say it in the interview**
> "I'll cache the intermediate activations in the forward pass because the backward needs them: A for dW2, the pre-activation for the ReLU mask, and X for dW1.
> Then I go backwards layer by layer, and at each step I check that the gradient has the same shape as the tensor it belongs to."
'''),
    ex(r'''
def mlp_forward_backward(X, y, params):
    """2-layer MLP: logits = relu(X @ W1 + b1) @ W2 + b2, loss = mean cross-entropy.
    X: (N, D); y: (N,) int64; params: dict with W1 (D, H), b1 (H,), W2 (H, C), b2 (C,).
    No autograd allowed. Returns (loss: 0-dim tensor, grads: dict with same keys/shapes as params).
    """
    # TODO
    raise NotImplementedError
''', r'''
def mlp_forward_backward(X, y, params):
    """2-layer MLP: logits = relu(X @ W1 + b1) @ W2 + b2, loss = mean cross-entropy.
    X: (N, D); y: (N,) int64; params: dict with W1 (D, H), b1 (H,), W2 (H, C), b2 (C,).
    No autograd allowed. Returns (loss: 0-dim tensor, grads: dict with same keys/shapes as params).
    """
    W1, b1, W2, b2 = params["W1"], params["b1"], params["W2"], params["b2"]
    # forward (cache what backward needs)
    Hpre = X @ W1 + b1                 # (N, H)
    A = Hpre.clamp(min=0)              # (N, H)
    Z = A @ W2 + b2                    # (N, C)
    loss, dZ = softmax_cross_entropy(Z, y)
    # backward
    dA, dW2, db2 = linear_backward(dZ, A, W2)
    dHpre = relu_backward(dA, Hpre)
    _, dW1, db1 = linear_backward(dHpre, X, W1)
    return loss, {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
'''),
    code(r'''
# tests: compare against autograd AND finite differences
torch.manual_seed(0)
N, D, H, C = 8, 5, 16, 3
X = torch.randn(N, D, dtype=DT); y = torch.randint(0, C, (N,))
params = {"W1": torch.randn(D, H, dtype=DT) * 0.5, "b1": torch.randn(H, dtype=DT) * 0.1,
          "W2": torch.randn(H, C, dtype=DT) * 0.5, "b2": torch.randn(C, dtype=DT) * 0.1}
with torch.no_grad():                                   # prove we don't rely on autograd
    loss, grads = mlp_forward_backward(X, y, params)
P = {k: v.clone().requires_grad_(True) for k, v in params.items()}
ref = F.cross_entropy(F.relu(X @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"], y)
ref.backward()
assert_close(loss, ref.detach())
for k in params:
    assert grads[k].shape == params[k].shape, k
    assert_close(grads[k], P[k].grad)
# finite-difference check on W1
def loss_wrt_W1(W1):
    return mlp_forward_backward(X, y, {**params, "W1": W1})[0]
print("W1 rel err vs numeric:", rel_error(numerical_grad(loss_wrt_W1, params["W1"]), grads["W1"]))
print("✅ mlp_forward_backward")
'''),
    md(r'''
## 6. Mini Module system (forward caches its input, backward returns the upstream gradient)

This is the "manual version" of PyTorch `nn.Module` + autograd: each layer's `forward(x)` caches the tensors it needs, and `backward(dout)` computes this layer's parameter gradients (stored in `self.grads`) and returns `dx`.
`Sequential.backward` only needs to call each layer's backward in **reverse order**.

**The contract, stated precisely.** For a layer $y = f(x;\theta)$ inside a network with scalar loss $L$: `backward` receives $dy = \partial L/\partial y$ (same shape as $y$), stores $d\theta = (\partial y/\partial\theta)^\top dy$ and returns $dx = (\partial y/\partial x)^\top dy$, which is exactly the $dy$ of the layer below. Composition then is the chain rule: for $x\to h=f_1(x)\to y=f_2(h)$, $dx = J_{f_1}^\top J_{f_2}^\top dy$, evaluated right to left (reverse order), never forming a Jacobian.

Two deliberate simplifications versus PyTorch: (1) each `backward` **overwrites** `self.grads` instead of accumulating into it (PyTorch accumulates, see Section 12), and (2) a layer may be called only once per backward, since it caches only its latest input (PyTorch keeps one saved tensor per graph node, so a module reused twice gets the sum of both gradient contributions).

```
forward:   x ──L1──► h1 ──ReLU──► h2 ──L2──► out
backward: dx ◄──L1── dh1 ◄──ReLU── dh2 ◄──L2── dout
```
'''),
    code(r'''
class Module:
    """Base class for the mini framework. Subclasses fill self.params / self.grads (dicts of tensors)."""
    def __init__(self):
        self.params, self.grads = {}, {}

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def param_grad_pairs(self):
        """List of (param, grad) tuples (grad may be None before backward)."""
        return [(self.params[k], self.grads.get(k)) for k in self.params]
'''),
    ex(r'''
class Linear(Module):
    """y = x @ W + b. W: (din, dout) Kaiming-normal init (std = sqrt(2/din)), b: zeros. x: (N, din)."""
    def __init__(self, din, dout, dtype=torch.float64):
        super().__init__()
        self.params["W"] = torch.randn(din, dout, dtype=dtype) * math.sqrt(2.0 / din)
        self.params["b"] = torch.zeros(dout, dtype=dtype)

    def forward(self, x):
        # TODO: cache x
        raise NotImplementedError

    def backward(self, dout):
        # TODO: fill self.grads["W"], self.grads["b"]; return dx
        raise NotImplementedError


class ReLU(Module):
    def forward(self, x):
        # TODO
        raise NotImplementedError

    def backward(self, dout):
        # TODO
        raise NotImplementedError


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        # TODO
        raise NotImplementedError

    def backward(self, dout):
        # TODO: reverse order; return dx
        raise NotImplementedError

    def param_grad_pairs(self):
        # TODO: concatenate the pairs of all layers
        raise NotImplementedError
''', r'''
class Linear(Module):
    """y = x @ W + b. W: (din, dout) Kaiming-normal init (std = sqrt(2/din)), b: zeros. x: (N, din)."""
    def __init__(self, din, dout, dtype=torch.float64):
        super().__init__()
        self.params["W"] = torch.randn(din, dout, dtype=dtype) * math.sqrt(2.0 / din)
        self.params["b"] = torch.zeros(dout, dtype=dtype)

    def forward(self, x):
        self.x = x
        return x @ self.params["W"] + self.params["b"]

    def backward(self, dout):
        dx, self.grads["W"], self.grads["b"] = linear_backward(dout, self.x, self.params["W"])
        return dx


class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, dout):
        return dout * self.mask


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def param_grad_pairs(self):
        return [pg for layer in self.layers for pg in layer.param_grad_pairs()]
'''),
    code(r'''
# tests: same weights in torch -> same loss & grads
torch.manual_seed(0)
net = Sequential(Linear(4, 16), ReLU(), Linear(16, 16), ReLU(), Linear(16, 3))
X = torch.randn(10, 4, dtype=DT); y = torch.randint(0, 3, (10,))
def ce_and_grad(z, y):          # reference loss + dlogits, independent of your softmax_cross_entropy
    zz = z.detach().clone().requires_grad_(True)
    l = F.cross_entropy(zz, y); l.backward()
    return l.detach(), zz.grad

out = net(X)
loss, dout = ce_and_grad(out, y)
dX = net.backward(dout)
assert dX.shape == X.shape
lins = [l for l in net.layers if isinstance(l, Linear)]
Ws = [l.params["W"].clone().requires_grad_(True) for l in lins]
bs = [l.params["b"].clone().requires_grad_(True) for l in lins]
Xg = X.clone().requires_grad_(True)
h = Xg
for i, (W, b) in enumerate(zip(Ws, bs)):
    h = h @ W + b
    if i < len(Ws) - 1:
        h = F.relu(h)
F.cross_entropy(h, y).backward()
for l, W, b in zip(lins, Ws, bs):
    assert_close(l.grads["W"], W.grad); assert_close(l.grads["b"], b.grad)
assert_close(dX, Xg.grad)
assert len(net.param_grad_pairs()) == 6

# a few steps of plain SGD with the mini framework: loss must go down
losses = []
for step in range(50):
    loss, dout = ce_and_grad(net(X), y)
    net.backward(dout)
    for p, g in net.param_grad_pairs():
        p -= 0.1 * g
    losses.append(loss.item())
print(f"mini-framework loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
assert losses[-1] < 0.5 * losses[0]
print("✅ mini Module system")
'''),
    md(r'''
## 7. Writing optimizers from scratch

**Notation.** $\theta_t\in\mathbb R^P$ are the parameters after $t$ updates ($\theta_0$ = initialisation), $g_t = \nabla_\theta L_t(\theta_{t-1})$ is the minibatch gradient computed at step $t = 1, 2, \dots$, $\eta$ = learning rate, $\lambda$ = weight decay. All products, squares, square roots and divisions of vectors below are **element-wise** (each coordinate has its own state).

**SGD**: $\theta_t = \theta_{t-1} - \eta g_t$. With weight_decay (L2): $g_t \leftarrow g_t + \lambda\theta_{t-1}$, which is the gradient of the extra term $\frac\lambda2\|\theta\|^2$ added to the loss.

**SGD + momentum (PyTorch convention, dampening=0)**:
$$
b_1 = g_1,\qquad b_t = \mu b_{t-1} + g_t,\qquad \theta_t = \theta_{t-1} - \eta\,b_t .
$$
**Momentum is a (scaled) exponential moving average of past gradients.** With $b_0 = 0$ (which reproduces $b_1=g_1$), unrolling the recursion gives
$$
b_t = g_t + \mu g_{t-1} + \mu^2 g_{t-2} + \dots = \sum_{s=1}^{t}\mu^{t-s} g_s .
$$
The weights $\mu^{t-s}$ decay geometrically with age; they sum to $\frac{1-\mu^t}{1-\mu}\to\frac{1}{1-\mu}$. So $b_t = \frac{1}{1-\mu}\times$(a weighted average of recent gradients with an effective window of $\approx 1/(1-\mu)$ steps). Two consequences:
1. **Noise averaging**: components of $g$ that flip sign from step to step (oscillations across a narrow valley, minibatch noise) partly cancel in the sum, while consistent components add up.
2. **Effective step size**: if the gradient is constant, $b_t\to g/(1-\mu)$, so the step tends to $\eta g/(1-\mu)$ — $10\times$ plain SGD for $\mu=0.9$. Changing $\mu$ therefore also changes the effective learning rate.

Other conventions: Nesterov (PyTorch) uses $g_t + \mu b_t$ in place of $b_t$ (a "look-ahead" of one momentum step). The textbook form $v_t = \mu v_{t-1} - \eta g_t$, $\theta_t = \theta_{t-1} + v_t$ gives $v_t = -\eta\sum_s \mu^{t-s}g_s = -\eta b_t$, i.e. it is **identical when $\eta$ is constant**; under a schedule $\eta_t$ the two differ, because the textbook form bakes old learning rates into $v$.

**Adam**:
$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t, & v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2, & m_0&=v_0=0\\
\hat m_t &= \frac{m_t}{1-\beta_1^t}, & \hat v_t &= \frac{v_t}{1-\beta_2^t}\\
\theta_t &= \theta_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}
\end{aligned}
$$
$m_t$ estimates the first moment $E[g]$ and $v_t$ the (uncentred) second moment $E[g^2]$ of each coordinate's gradient; $\epsilon$ (default $10^{-8}$, added **after** the square root in PyTorch) only prevents division by zero.

**Derivation of the bias correction.** Unroll the recursion as for momentum:
$$
m_t = (1-\beta_1)\sum_{s=1}^{t}\beta_1^{t-s} g_s .
$$
Assume the gradients are stationary in expectation, $E[g_s] = E[g]$ for all $s$. By linearity of expectation and the geometric series $\sum_{k=0}^{t-1}\beta^k = \frac{1-\beta^t}{1-\beta}$,
$$
E[m_t] = (1-\beta_1)\,E[g]\sum_{k=0}^{t-1}\beta_1^{k} = (1-\beta_1^t)\,E[g] .
$$
The weights of an EMA started at 0 sum to $1-\beta_1^t<1$, not 1: the missing mass $\beta_1^t$ sits on the fictitious $m_0 = 0$. Dividing by $1-\beta_1^t$ renormalises the weights to sum to 1, so $E[\hat m_t] = E[g]$; identically $E[\hat v_t] = E[g^2]$. (If the gradient distribution drifts, an extra error term appears that is small when old gradients have small weight; Kingma & Ba 2015, Sec. 3.) The correction matters most for $v$: with $\beta_2=0.999$ the factor $1-\beta_2^t$ is $0.001$ at $t=1$ and still only $0.63$ at $t=1000$.

**What the first step looks like.** At $t=1$: $\hat m_1 = g_1$, $\hat v_1 = g_1^2$, so $\Delta\theta = -\eta\,g_1/(|g_1|+\epsilon)\approx-\eta\,\mathrm{sign}(g_1)$: every coordinate moves by $\approx\eta$. Without any correction, $m_1 = 0.1g_1$ and $\sqrt{v_1} = \sqrt{0.001}|g_1|$, so the step is $0.1/\sqrt{0.001}\approx 3.16\,\eta$; correcting only $m$ would give $1/\sqrt{0.001}\approx 31.6\,\eta$. Either way the early steps are too large exactly when the estimates are least reliable.

**Scale invariance.** If the loss is multiplied by $c>0$, then $g\to cg$, $\hat m\to c\hat m$, $\hat v\to c^2\hat v$, and $\hat m/\sqrt{\hat v}$ is unchanged (up to $\epsilon$). This is why the test below sees a first step of $\approx$ lr for gradients of size $10^3$ and $10^{-3}$ alike, and why Adam's lr is a step size in parameter units rather than a multiplier of the gradient.

**Weight decay: L2 (coupled) vs decoupled.**
- Adam's `weight_decay` is **L2 regularization**: $g_t \leftarrow g_t + \lambda\theta_{t-1}$, which then enters $m$ and $v$. For coordinate $i$ the decay contribution to the step is roughly $\eta\lambda\theta_i/\sqrt{\hat v_i}$: it is divided by the same adaptive denominator as the gradient, so coordinates with a large gradient history (large $\hat v_i$) are decayed **less**, and the effective regularisation strength depends on the gradient statistics.
- **AdamW (decoupled weight decay, Loshchilov & Hutter 2019)** applies the decay outside the adaptive update:
$$
\theta_t = (1-\eta\lambda)\,\theta_{t-1} \;-\; \eta\,\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon}\qquad(\hat m,\hat v\text{ computed from the raw }g_t).
$$
Every coordinate shrinks by the same factor $1-\eta\lambda$ per step. PyTorch multiplies the decay by the current lr, so with lr $=10^{-3}$ and $\lambda=0.1$ the per-step shrink is $10^{-4}$. Because the Adam direction does not depend on $\theta$, "decay first, then Adam step" gives exactly the formula above (both terms use $\theta_{t-1}$).
- **For plain SGD the two coincide**: $\theta - \eta(g+\lambda\theta) = (1-\eta\lambda)\theta - \eta g$. The distinction only matters for optimizers that transform the gradient (momentum slightly, adaptive methods fundamentally).

AdamW is the standard default for transformer and diffusion training; by convention weight decay is usually not applied to biases, norm $\gamma/\beta$, or (often) embeddings, since shrinking a scale or offset toward 0 is not a meaningful complexity penalty.

**Memory.** SGD keeps no state; momentum keeps one buffer ($P$ numbers); Adam keeps two ($2P$). In float32 that is 8 extra bytes per parameter for Adam.

⚠️ **Common pitfalls**: the update must be done inside `torch.no_grad()` (otherwise the in-place modification of a leaf that requires grad raises an error, or the update is recorded into the graph); the states $m,v$ are kept **per parameter**; the step count $t$ starts at 1 (with $t=0$ the corrections divide by zero).

🗣️ **How to say it in the interview**
> "Adam keeps exponential moving averages of the gradient and the squared gradient; since they start at zero they are biased toward zero early on, so we divide by one minus beta to the t.
> AdamW differs only in how weight decay is applied: instead of adding lambda·theta to the gradient — which then gets rescaled by the adaptive denominator — it shrinks the weights directly by lr·lambda·theta."
'''),
    code(r'''
def compare_optimizers(make_mine, make_ref, steps=15, seed=0):
    """Run both optimizers on identical float64 params with a non-trivial loss; assert identical trajectories."""
    torch.manual_seed(seed)
    A = torch.randn(6, 4, dtype=DT); tgt = torch.randn(6, dtype=DT)
    init = [torch.randn(4, 3, dtype=DT), torch.randn(3, dtype=DT)]
    pa = [p.clone().requires_grad_(True) for p in init]
    pb = [p.clone().requires_grad_(True) for p in init]
    oa, ob = make_mine(pa), make_ref(pb)
    def loss_fn(ps):
        W, v = ps
        return ((A @ W @ v - tgt) ** 2).mean() + 0.1 * (W ** 4).sum()
    for _ in range(steps):
        for ps, opt in ((pa, oa), (pb, ob)):
            opt.zero_grad()
            loss_fn(ps).backward()
            opt.step()
    for a, b in zip(pa, pb):
        assert_close(a, b)
    return pa
'''),
    ex(r'''
class MySGD:
    """SGD with optional momentum and L2 weight decay, matching torch.optim.SGD (dampening=0, nesterov=False).
    params: list of tensors with requires_grad=True.
    """
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.momentum, self.weight_decay = lr, momentum, weight_decay
        self.bufs = [None] * len(self.params)

    def zero_grad(self):
        # TODO: set every p.grad to None
        raise NotImplementedError

    @torch.no_grad()
    def step(self):
        # TODO
        raise NotImplementedError
''', r'''
class MySGD:
    """SGD with optional momentum and L2 weight decay, matching torch.optim.SGD (dampening=0, nesterov=False).
    params: list of tensors with requires_grad=True.
    """
    def __init__(self, params, lr, momentum=0.0, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.momentum, self.weight_decay = lr, momentum, weight_decay
        self.bufs = [None] * len(self.params)

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            if self.weight_decay != 0:
                g = g + self.weight_decay * p
            if self.momentum != 0:
                if self.bufs[i] is None:
                    self.bufs[i] = g.clone()
                else:
                    self.bufs[i].mul_(self.momentum).add_(g)
                g = self.bufs[i]
            p.sub_(self.lr * g)
'''),
    code(r'''
# tests
compare_optimizers(lambda ps: MySGD(ps, lr=0.01), lambda ps: torch.optim.SGD(ps, lr=0.01))
compare_optimizers(lambda ps: MySGD(ps, lr=0.01, momentum=0.9), lambda ps: torch.optim.SGD(ps, lr=0.01, momentum=0.9))
compare_optimizers(lambda ps: MySGD(ps, lr=0.01, momentum=0.9, weight_decay=0.1),
                   lambda ps: torch.optim.SGD(ps, lr=0.01, momentum=0.9, weight_decay=0.1))
print("✅ MySGD matches torch.optim.SGD")
'''),
    ex(r'''
class MyAdam:
    """Adam with bias correction and (coupled, L2-style) weight_decay, matching torch.optim.Adam."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        # TODO
        raise NotImplementedError


class MyAdamW(MyAdam):
    """AdamW: decoupled weight decay (p <- p - lr * wd * p, then Adam without L2), matching torch.optim.AdamW."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, lr, betas, eps, weight_decay)

    @torch.no_grad()
    def step(self):
        # TODO
        raise NotImplementedError
''', r'''
class MyAdam:
    """Adam with bias correction and (coupled, L2-style) weight_decay, matching torch.optim.Adam."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        self.params = list(params)
        self.lr, self.betas, self.eps, self.weight_decay = lr, betas, eps, weight_decay
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def _adam_update(self, l2):
        b1, b2 = self.betas
        self.t += 1
        bc1, bc2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad
            if l2 != 0:
                g = g + l2 * p
            m.mul_(b1).add_((1 - b1) * g)
            v.mul_(b2).add_((1 - b2) * g * g)
            m_hat = m / bc1
            v_hat = v / bc2
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))

    @torch.no_grad()
    def step(self):
        self._adam_update(l2=self.weight_decay)


class MyAdamW(MyAdam):
    """AdamW: decoupled weight decay (p <- p - lr * wd * p, then Adam without L2), matching torch.optim.AdamW."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, lr, betas, eps, weight_decay)

    @torch.no_grad()
    def step(self):
        for p in self.params:
            if p.grad is not None:
                p.mul_(1 - self.lr * self.weight_decay)
        self._adam_update(l2=0.0)
'''),
    code(r'''
# tests
compare_optimizers(lambda ps: MyAdam(ps, lr=0.05), lambda ps: torch.optim.Adam(ps, lr=0.05))
compare_optimizers(lambda ps: MyAdam(ps, lr=0.05, betas=(0.8, 0.99), weight_decay=0.1),
                   lambda ps: torch.optim.Adam(ps, lr=0.05, betas=(0.8, 0.99), weight_decay=0.1))
compare_optimizers(lambda ps: MyAdamW(ps, lr=0.05, weight_decay=0.1),
                   lambda ps: torch.optim.AdamW(ps, lr=0.05, weight_decay=0.1))
# Adam(wd) and AdamW(wd) are genuinely different
pa = compare_optimizers(lambda ps: MyAdam(ps, lr=0.05, weight_decay=0.1), lambda ps: torch.optim.Adam(ps, lr=0.05, weight_decay=0.1))
pw = compare_optimizers(lambda ps: MyAdamW(ps, lr=0.05, weight_decay=0.1), lambda ps: torch.optim.AdamW(ps, lr=0.05, weight_decay=0.1))
assert not is_close(pa[0], pw[0])
# first Adam step has magnitude ~lr per coordinate regardless of gradient scale (thanks to bias correction)
p = torch.tensor([1.0, 1.0], dtype=DT, requires_grad=True)
opt = MyAdam([p], lr=0.1); (1000 * p[0] + 1e-3 * p[1]).backward(); opt.step()
print("first Adam step:", (1.0 - p.detach()).tolist())
print("✅ MyAdam / MyAdamW match torch.optim")
'''),
    md(r'''
## 8. Gradient clipping by global norm

**Notation.** The model has parameter tensors $p = 1,\dots,K$ with gradients $g_p$; concatenating all of them into one vector $g\in\mathbb R^P$ ($P$ = total number of parameters), the global norm is the ordinary Euclidean norm of that vector. $M$ = `max_norm`.
$$
\|g\|_{global} = \sqrt{\sum_{p}\|g_p\|_2^2},\qquad
c = \min\Big(1,\ \frac{M}{\|g\|_{global}+10^{-6}}\Big),\qquad g_p \leftarrow c\, g_p .
$$

**Why it does what it claims.**
1. **Direction preserved**: all tensors are multiplied by the *same* scalar $c\in(0,1]$, so the concatenated vector becomes $cg$, which points in the same direction as $g$.
2. **Norm bounded**: if $\|g\|\le M$ (more precisely $\le M-10^{-6}$) then $c=1$ and nothing changes; otherwise $\|cg\| = M\,\|g\|/(\|g\|+10^{-6}) < M$. The $10^{-6}$ only prevents division by zero.
3. **Interpretation**: an SGD step with clipping is $-\eta c g$, i.e. an ordinary step with the learning rate reduced to $\eta c$ on the steps where the gradient is unusually large. The length of the step is capped at $\eta M$ while small gradients pass through untouched.
4. **Alternatives change the direction**: clipping each tensor separately rescales layers by different factors; clipping each value to $[-M, M]$ (`clip_grad_value_`) changes the ratios between coordinates.

**Cost.** One reduction over all $P$ gradient entries plus one in-place multiply: $O(P)$ time, $O(K)$ extra memory for the per-tensor norms. In data-parallel training the norm must be computed after gradients are all-reduced, so every worker uses the same $c$.

- **Global** (rather than per-parameter) clipping preserves the **direction** of the whole gradient vector and only rescales its length.
- Returns the total norm **before clipping** (commonly used for logging: an early signal of exploding gradients).
- Order: `loss.backward()` → (with AMP, first `scaler.unscale_(opt)`) → `clip_grad_norm_` → `opt.step()`.
'''),
    ex(r'''
def clip_grad_norm(params, max_norm, eps=1e-6):
    """In-place global-norm clipping, matching torch.nn.utils.clip_grad_norm_ (L2 norm).
    params: iterable of tensors; params whose .grad is None are skipped.
    Returns the total norm BEFORE clipping as a 0-dim tensor.
    """
    # TODO
    raise NotImplementedError
''', r'''
def clip_grad_norm(params, max_norm, eps=1e-6):
    """In-place global-norm clipping, matching torch.nn.utils.clip_grad_norm_ (L2 norm).
    params: iterable of tensors; params whose .grad is None are skipped.
    Returns the total norm BEFORE clipping as a 0-dim tensor.
    """
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    total = torch.sqrt(sum(g.detach().pow(2).sum() for g in grads))
    coef = max_norm / (total + eps)
    if coef < 1:
        for g in grads:
            g.mul_(coef)
    return total
'''),
    code(r'''
# tests
def make_params_with_grads(scale, seed=0):
    torch.manual_seed(seed)
    ps = [torch.randn(3, 4, dtype=DT, requires_grad=True), torch.randn(5, dtype=DT, requires_grad=True),
          torch.randn(2, dtype=DT, requires_grad=True)]
    for p in ps[:2]:
        p.grad = torch.randn_like(p) * scale
    return ps   # last param has grad None

for scale, max_norm in [(10.0, 1.0), (0.01, 1.0), (1.0, 0.5)]:
    mine, ref = make_params_with_grads(scale), make_params_with_grads(scale)
    n_mine = clip_grad_norm(mine, max_norm)
    n_ref = torch.nn.utils.clip_grad_norm_(ref, max_norm)
    assert_close(n_mine, n_ref)
    for a, b in zip(mine[:2], ref[:2]):
        assert_close(a.grad, b.grad)
    new_norm = torch.sqrt(sum(p.grad.pow(2).sum() for p in mine[:2]))
    assert new_norm <= max_norm + 1e-6 or n_mine <= max_norm
print("✅ clip_grad_norm")
'''),
    md(r'''
## 9. Dropout (inverted dropout)

**Notation.** $x$ is the input (any shape, treated as fixed), $p\in[0,1)$ the **drop** probability, $m$ a mask of the same shape with i.i.d. entries $m_i\sim\mathrm{Bernoulli}(1-p)$ (1 = keep), drawn fresh at every forward pass and independent of $x$. During training each element is zeroed with probability $p$, and the surviving elements are **divided by $1-p$**:
$$
y = \frac{m\odot x}{1-p} .
$$
**Expectation argument.** $E[m_i] = 1\cdot(1-p) + 0\cdot p = 1-p$, so, taking the expectation over the mask only,
$$
E[y_i] = \frac{E[m_i]\,x_i}{1-p} = x_i .
$$
At eval time the layer is the identity, which therefore matches the **mean** activation seen during training. For a linear next layer this is exact in expectation: $E[Wy+b] = Wx+b$. Through a nonlinearity it is only an approximation ($E[f(y)]\ne f(E[y])$ in general).

**The variance does change.** $E[m_i^2] = 1-p$, so $E[y_i^2] = x_i^2/(1-p)$ and $\mathrm{Var}(y_i) = x_i^2\big(\tfrac{1}{1-p}-1\big) = x_i^2\,\tfrac{p}{1-p}$ (e.g. $x_i^2$ for $p=0.5$). The train/eval mismatch in second moments is why dropout placed right before BatchNorm can shift its running statistics.

**Backward.** $y_i = m_i x_i/(1-p)$ is linear in $x_i$ with slope $m_i/(1-p)$, so $dx = dy\odot m/(1-p)$: the backward must reuse **the same mask** as the forward (cache it, $1$ byte per element as `bool`, or regenerate it from the saved RNG state).
- **Inverted**: the scaling is done at training time ⇒ at eval it is simply the identity, with zero inference overhead (the original paper multiplied by $1-p$ at eval).
- `model.eval()` turns dropout off (and makes BN use running stats); `torch.no_grad()` does **not** turn dropout off — the two are orthogonal, and you need both at eval.
- Edge cases: `p=0` → identity; `p=1` → all zeros (must not divide by 0; the expectation argument fails since nothing survives); `p` outside $[0,1]$ → raise an error.
- Implementation of the mask: `torch.rand_like(x) >= p` is True with probability $P(U\ge p) = 1-p$ for $U\sim U[0,1)$.
'''),
    ex(r'''
def dropout(x, p, training=True):
    """Inverted dropout. x: any shape. p: drop probability in [0, 1] (else ValueError).
    training=False or p == 0 -> return x unchanged; p == 1 -> zeros.
    Otherwise keep each element with prob 1-p and scale kept elements by 1/(1-p).
    """
    # TODO
    raise NotImplementedError


class MyDropout(nn.Module):
    """nn.Module wrapper: behaves according to self.training (toggled by .train()/.eval())."""
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        # TODO
        raise NotImplementedError
''', r'''
def dropout(x, p, training=True):
    """Inverted dropout. x: any shape. p: drop probability in [0, 1] (else ValueError).
    training=False or p == 0 -> return x unchanged; p == 1 -> zeros.
    Otherwise keep each element with prob 1-p and scale kept elements by 1/(1-p).
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"dropout probability must be in [0, 1], got {p}")
    if not training or p == 0.0:
        return x
    if p == 1.0:
        return torch.zeros_like(x)
    mask = (torch.rand_like(x) >= p).to(x.dtype)            # P(keep) = 1 - p
    return x * mask / (1.0 - p)


class MyDropout(nn.Module):
    """nn.Module wrapper: behaves according to self.training (toggled by .train()/.eval())."""
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        return dropout(x, self.p, self.training)
'''),
    code(r'''
# tests
torch.manual_seed(0)
x = torch.randn(200, 500)
y = dropout(x, 0.3)
kept = y != 0
print("drop fraction:", 1 - kept.float().mean().item())
assert abs((1 - kept.float().mean().item()) - 0.3) < 0.01
assert_close(y[kept], x[kept] / 0.7)                  # kept entries scaled by 1/(1-p)
ones = torch.ones(1000, 1000)
assert abs(dropout(ones, 0.5).mean().item() - 1.0) < 0.01           # expectation preserved
assert same_values(dropout(x, 0.3, training=False), x)
assert same_values(dropout(x, 0.0), x)
assert same_values(dropout(x, 1.0), torch.zeros_like(x))
for bad in (-0.1, 1.5):
    try:
        dropout(x, bad); raise AssertionError("should raise")
    except ValueError:
        pass
m = MyDropout(0.5)
m.eval(); assert same_values(m(x), x)
m.train(); assert not same_values(m(x), x)
# gradient flows through the same mask
xr = torch.randn(50, 50, requires_grad=True)
yr = dropout(xr, 0.4); yr.sum().backward()
assert_close(xr.grad, (yr != 0).float() / 0.6)
print("✅ dropout / MyDropout")
'''),
    md(r'''
## 10. Weight initialization: Xavier / Kaiming and why

**Notation and assumptions.** One layer $y = Wx$ (bias initialised to 0), $W\in\mathbb{R}^{fan_{out}\times fan_{in}}$ (PyTorch layout `(out, in)`).
(A1) The entries $W_{ij}$ are i.i.d. with mean 0 and variance $\sigma_w^2$, and **independent of** $x$.
(A2) The input components $x_j$ are identically distributed with second moment $E[x_j^2] =: q_x$ (no zero-mean assumption on $x$ yet).
Variances are over the random initialisation and the data.

**Step 1: forward variance of one layer.** Since $E[W_{ij}]=0$ and $W\perp x$, every term $W_{ij}x_j$ has mean $E[W_{ij}]E[x_j]=0$ and second moment $E[W_{ij}^2]E[x_j^2] = \sigma_w^2 q_x$. Different terms are uncorrelated: for $j\ne k$, $E[W_{ij}x_jW_{ik}x_k] = E[W_{ij}]E[W_{ik}]E[x_jx_k] = 0$. So the variance of the sum is the sum of the variances:
$$
\mathrm{Var}(y_i) = \sum_{j=1}^{fan_{in}} \mathrm{Var}(W_{ij}x_j) = fan_{in}\,\sigma_w^2\,q_x ,\qquad E[y_i]=0 .
$$
If $x$ itself has mean 0 then $q_x = \mathrm{Var}(x_j)$ and **keeping the variance constant** from layer to layer requires $fan_{in}\sigma_w^2 = 1$, i.e. $\sigma_w^2 = 1/fan_{in}$ (LeCun).

**Step 2: why it compounds.** Stacking $L$ such layers multiplies the variance by the factor $r = fan_{in}\sigma_w^2\cdot(\text{activation factor})$ at each layer, so $\mathrm{Var}(y^{(L)}) = r^{L}\,\mathrm{Var}(y^{(0)})$: any $r\neq1$ makes activations vanish ($r<1$) or explode ($r>1$) **exponentially** in depth. Initialisation schemes are just the choice $r=1$.

**Step 3: backward variance.** The backward is $dx = W^\top dy$, a sum over $fan_{out}$ terms, so the same computation gives $\mathrm{Var}(dx_j) = fan_{out}\,\sigma_w^2\,\mathrm{Var}(dy_i)$: preserving gradient variance would require $\sigma_w^2 = 1/fan_{out}$.

- **Xavier/Glorot** (linear or tanh, which is $\approx$ identity near 0, so activation factor 1): you cannot satisfy both $1/fan_{in}$ and $1/fan_{out}$ unless they are equal, so take the reciprocal of their average: $\sigma_w^2 = \frac{2}{fan_{in}+fan_{out}}$.
  The uniform version is $U(-a,a)$: $\mathrm{Var}(U(-a,a)) = \frac{1}{2a}\int_{-a}^{a}w^2\,dw = \frac{a^2}{3}$, and $\frac{a^2}{3} = \frac{2}{fan_{in}+fan_{out}}$ gives $a = \text{gain}\cdot\sqrt{6/(fan_{in}+fan_{out})}$.
- **Kaiming/He** (ReLU): now $x = \mathrm{relu}(z)$ where $z$ is the previous pre-activation. By Step 1 applied to the previous layer, $z$ is a sum of zero-mean terms with symmetric weights, so (assume) its distribution is **symmetric about 0**. Then
$$
q_x = E[\mathrm{relu}(z)^2] = E[z^2\,\mathbb 1[z>0]] = \tfrac12 E[z^2] = \tfrac12\mathrm{Var}(z),
$$
because $z^2$ takes the same values on both halves. Plugging into Step 1: $\mathrm{Var}(y) = \tfrac12 fan_{in}\sigma_w^2\,\mathrm{Var}(z)$, and $r=1$ requires $\sigma_w^2 = \frac{2}{fan_{in}}$, std $=\sqrt2/\sqrt{fan_{in}}$ (gain $=\sqrt2$). Note that $x$ is **not** zero-mean here; that is why Step 1 is written with the second moment $q_x$.
- conv weights `(out, in, kh, kw)`: each output is a sum over $in\cdot kh\cdot kw$ products, so $fan_{in} = in\cdot kh\cdot kw$, and symmetrically $fan_{out} = out\cdot kh\cdot kw$.
- PyTorch's `nn.Linear` default is `kaiming_uniform_(a=√5)`: gain $=\sqrt{2/(1+a^2)} = \sqrt{1/3}$, bound $=\text{gain}\cdot\sqrt{3/fan_{in}} = 1/\sqrt{fan_{in}}$, i.e. exactly $U(\pm 1/\sqrt{fan_{in}})$ with variance $\frac{1}{3fan_{in}}$ — not pure Kaiming (whose variance is $6\times$ larger).
- **Predicting the experiment below** (width 256, ReLU, 20 layers; per-layer variance factor $r = \frac12\cdot256\,\sigma_w^2$): std $=0.01$ gives $r = 0.0128$, so the std shrinks by $\sqrt r\approx0.11$ per layer, to $\sim10^{-19}$; Xavier gives $\sigma_w^2 = 2/512$, $r = 0.5$, std factor $0.71$ per layer, $\approx 0.71^{20}\approx10^{-3}$; Kaiming gives $r=1$, std stays $O(1)$.
- Common in Transformers: scale the last layer of a residual branch by $1/\sqrt{2L}$ or zero-init it (see AdaLN-Zero in Chapter 08).
'''),
    ex(r'''
def compute_fans(w):
    """w: weight of shape (out, in) or (out, in, *kernel). Returns (fan_in, fan_out) as ints."""
    # TODO
    raise NotImplementedError


def xavier_uniform_(w, gain=1.0):
    """In-place Xavier/Glorot uniform: U(-a, a), a = gain * sqrt(6 / (fan_in + fan_out)).
    Fills w in place (no autograd tracking) and returns w."""
    # TODO
    raise NotImplementedError


def kaiming_normal_(w, nonlinearity="relu"):
    """In-place Kaiming/He normal, mode='fan_in': N(0, std^2), std = gain / sqrt(fan_in),
    gain = sqrt(2) for 'relu', 1 for 'linear'. Fills w in place (no autograd tracking) and returns w."""
    # TODO
    raise NotImplementedError
''', r'''
def compute_fans(w):
    """w: weight of shape (out, in) or (out, in, *kernel). Returns (fan_in, fan_out) as ints."""
    receptive = 1
    for s in w.shape[2:]:
        receptive *= s
    return w.shape[1] * receptive, w.shape[0] * receptive


def xavier_uniform_(w, gain=1.0):
    """In-place Xavier/Glorot uniform: U(-a, a), a = gain * sqrt(6 / (fan_in + fan_out)).
    Fills w in place (no autograd tracking) and returns w."""
    fan_in, fan_out = compute_fans(w)
    a = gain * math.sqrt(6.0 / (fan_in + fan_out))
    with torch.no_grad():
        return w.uniform_(-a, a)


def kaiming_normal_(w, nonlinearity="relu"):
    """In-place Kaiming/He normal, mode='fan_in': N(0, std^2), std = gain / sqrt(fan_in),
    gain = sqrt(2) for 'relu', 1 for 'linear'. Fills w in place (no autograd tracking) and returns w."""
    gains = {"relu": math.sqrt(2.0), "linear": 1.0}
    fan_in, _ = compute_fans(w)
    std = gains[nonlinearity] / math.sqrt(fan_in)
    with torch.no_grad():
        return w.normal_(0.0, std)
'''),
    code(r'''
# tests: statistical (any correct sampler passes; the exact random stream does not matter)
assert compute_fans(torch.empty(64, 32)) == (32, 64)
assert compute_fans(torch.empty(16, 8, 3, 3)) == (72, 144)
torch.manual_seed(1)
for shape in [(512, 256), (256, 128, 3, 3)]:
    fan_in, fan_out = compute_fans(torch.empty(shape))
    w = torch.empty(shape)
    out = xavier_uniform_(w, gain=1.5)
    a = 1.5 * math.sqrt(6.0 / (fan_in + fan_out))
    assert out is w or same_values(out, w)
    assert w.abs().max() <= a * (1 + 1e-6) and w.abs().max() > 0.98 * a      # bounded by a, and fills the range
    assert abs(w.mean()) < 0.02 * a and abs(w.std() / (a / math.sqrt(3)) - 1) < 0.02
    assert not w.requires_grad
    for nl, gain in (("relu", math.sqrt(2.0)), ("linear", 1.0)):
        w = torch.empty(shape)
        out = kaiming_normal_(w, nl)
        std = gain / math.sqrt(fan_in)
        assert out is w or same_values(out, w)
        assert abs(w.mean()) < 0.02 * std and abs(w.std() / std - 1) < 0.02
# a Parameter (requires_grad=True) must also be fillable in place
p = nn.Parameter(torch.empty(64, 64)); xavier_uniform_(p); kaiming_normal_(p); assert p.std() > 0
print("✅ init functions have the right distributions")

# WHY: activation std through a 20-layer ReLU MLP (width 256)
torch.manual_seed(0)
x0 = torch.randn(512, 256)
for name, init in [("std=0.01", lambda w: w.normal_(0, 0.01)),
                   ("xavier", lambda w: xavier_uniform_(w)),
                   ("kaiming", lambda w: kaiming_normal_(w, "relu"))]:
    h = x0
    for _ in range(20):
        W = init(torch.empty(256, 256))
        h = torch.relu(h @ W.T)
    print(f"{name:9s} -> activation std after 20 layers: {h.std().item():.3e}")
'''),
    md(r'''
## 11. A correct minimal training loop

```python
model.train()                         # 1. dropout/BN enter training mode
for xb, yb in batches:
    optimizer.zero_grad(set_to_none=True)   # 2. gradients are *accumulated* by default
    logits = model(xb)                # 3. forward
    loss = F.cross_entropy(logits, yb)
    loss.backward()                   # 4. backward
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # (optional)
    optimizer.step()                  # 5. update

model.eval()                          # evaluation: dropout off / BN uses running stats
with torch.no_grad():                 # no graph: saves memory, faster
    acc = (model(X).argmax(-1) == y).float().mean()
```

⚠️ **Common pitfalls**
- Forgetting `zero_grad` → gradients accumulate across steps.
- Forgetting to switch back to `model.train()` after eval (dropout stays off in the next epoch).
- Using only `no_grad` without `eval()` (dropout is still active → evaluation results are random); or the reverse, using only `eval()` without `no_grad` (wastes memory).
- Use `loss.item()` for logging instead of appending `loss` directly (the latter keeps the entire computation graph in memory).
- Re-shuffle every epoch; use `argmax(-1)`, not `argmax()` (the latter flattens).
- The input to CrossEntropy is **logits**; do not apply softmax first.
'''),
    code(r'''
def make_two_moons(n, noise=0.1, seed=0):
    """Two interleaving half circles. Returns X (n, 2) float32, y (n,) int64."""
    g = torch.Generator().manual_seed(seed)
    n0 = n // 2; n1 = n - n0
    t0 = torch.rand(n0, generator=g) * math.pi
    t1 = torch.rand(n1, generator=g) * math.pi
    a = torch.stack([torch.cos(t0), torch.sin(t0)], 1)
    b = torch.stack([1 - torch.cos(t1), 0.5 - torch.sin(t1)], 1)
    X = torch.cat([a, b]) + noise * torch.randn(n, 2, generator=g)
    y = torch.cat([torch.zeros(n0, dtype=torch.long), torch.ones(n1, dtype=torch.long)])
    perm = torch.randperm(n, generator=g)
    return X[perm], y[perm]

X_train, y_train = make_two_moons(1000, noise=0.15, seed=0)
X_test, y_test = make_two_moons(500, noise=0.15, seed=1)
print(X_train.shape, y_train.shape, "class balance:", y_train.float().mean().item())
'''),
    ex(r'''
def train(model, X, y, epochs=60, batch_size=64, lr=1e-2, seed=0):
    """Minibatch training with Adam + cross-entropy. Reshuffle every epoch.
    X: (N, D) float, y: (N,) int64. Returns list of mean training loss per epoch (Python floats).
    Leaves the model in train mode.
    """
    # TODO
    raise NotImplementedError


def evaluate(model, X, y):
    """Accuracy (Python float in [0, 1]) with model.eval() and no graph construction.
    Restore the model's previous train/eval mode before returning.
    """
    # TODO
    raise NotImplementedError
''', r'''
def train(model, X, y, epochs=60, batch_size=64, lr=1e-2, seed=0):
    """Minibatch training with Adam + cross-entropy. Reshuffle every epoch.
    X: (N, D) float, y: (N,) int64. Returns list of mean training loss per epoch (Python floats).
    Leaves the model in train mode.
    """
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    N = X.shape[0]
    history = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N, generator=g)
        total, count = 0.0, 0
        for i in range(0, N, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = X[idx], y[idx]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx); count += len(idx)
        history.append(total / count)
    return history


def evaluate(model, X, y):
    """Accuracy (Python float in [0, 1]) with model.eval() and no graph construction.
    Restore the model's previous train/eval mode before returning.
    """
    was_training = model.training
    model.eval()
    with torch.no_grad():
        acc = (model(X).argmax(dim=-1) == y).float().mean().item()
    model.train(was_training)
    return acc
'''),
    code(r'''
# tests
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Dropout(0.1),
                      nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
hist = train(model, X_train, y_train, epochs=60)
assert model.training
acc_tr, acc_te = evaluate(model, X_train, y_train), evaluate(model, X_test, y_test)
print(f"loss {hist[0]:.3f} -> {hist[-1]:.3f} | train acc {acc_tr:.3f} | test acc {acc_te:.3f}")
assert hist[-1] < hist[0] and acc_te >= 0.95
assert evaluate(model, X_test, y_test) == acc_te         # deterministic => dropout really off in eval
assert model.training                                     # mode restored
print("✅ train / evaluate")
'''),
    md(r'''
## 12. Gradient accumulation: why it is equivalent, and when it is not

When memory only fits a micro-batch, split one large batch into $K$ parts, call `backward()` several times so gradients **accumulate** in `.grad`, and call `step()` once at the end.

**Notation and assumption.** A batch of $N$ samples is split into disjoint micro-batches $B_1,\dots,B_K$ with $\sum_k|B_k| = N$. **Assumption (separability):** the loss is a sum of per-sample terms, $\ell_n(\theta)$ depending only on sample $n$ and the parameters. $L_k = \frac{1}{|B_k|}\sum_{n\in B_k}\ell_n$ is what `F.cross_entropy(model(xb), yb)` returns on micro-batch $k$ (mean reduction).

**Why accumulation works.** Two facts:
1. `backward()` **adds** into `.grad` (the multivariate chain rule sums contributions; see Q5), so after $K$ calls `.grad` holds $\sum_k \nabla(\text{loss passed to backward}_k)$.
2. The gradient is **linear**: $\nabla\sum_k w_k L_k = \sum_k w_k\nabla L_k$.

So it suffices to write the full-batch loss as a weighted sum of micro-batch losses:
$$
L = \frac1N\sum_{n=1}^N \ell_n = \sum_k \frac{|B_k|}{N}\Big(\frac{1}{|B_k|}\sum_{n\in B_k}\ell_n\Big) = \sum_k \frac{|B_k|}{N} L_k
$$
⇒ each micro-batch's loss must be multiplied by $w_k = \frac{|B_k|}{N}$ ($1/K$ when sizes are equal) before backward, and then the gradient matches the full batch **exactly** (up to floating-point summation order).

**Sum vs mean reduction.** With `reduction="sum"`, $L = \sum_n\ell_n = \sum_k\big(\sum_{n\in B_k}\ell_n\big)$: the weights are all 1, so you just call backward on each micro-batch sum (and scale once at the end, if you want a mean). With mean reduction the weights depend on the micro-batch sizes.

**What the naive $1/K$ weighting computes.** Sample $n\in B_k$ gets weight $\frac{1}{K|B_k|}$ instead of $\frac1N$, so samples in **smaller** micro-batches are over-weighted. In the test below ($N=50$, chunks of 7, so $K=8$ and the last chunk has 1 sample) that single sample gets weight $1/8$ instead of $1/50$, about $6\times$ too much.

**Cases where it is not equivalent** (the separability assumption fails or something else depends on the split):
- BatchNorm: the normalisation statistics are computed per micro-batch, so $\ell_n$ depends on the other samples in its micro-batch and the forward itself differs.
- Losses averaged by token count: if micro-batch $k$ contains $T_k$ valid tokens and the target is the mean over all $T=\sum_kT_k$ tokens, the weight is $T_k/T$, not $|B_k|/N$ or $1/K$; normalise by the global token count.
- Dropout randomness: equivalent in distribution, different numerically.
- Bookkeeping: the optimizer, lr schedule and gradient clipping act once per **optimizer step** (after all $K$ backward calls), not per micro-batch.
'''),
    ex(r'''
def accumulated_grads(model, X, y, micro_batch_size):
    """Compute gradients of mean cross-entropy over the FULL batch (X, y) using micro-batches of size
    micro_batch_size (the last one may be smaller) and gradient accumulation.
    Zero the grads first. Returns [p.grad.clone() for p in model.parameters()].
    """
    # TODO
    raise NotImplementedError
''', r'''
def accumulated_grads(model, X, y, micro_batch_size):
    """Compute gradients of mean cross-entropy over the FULL batch (X, y) using micro-batches of size
    micro_batch_size (the last one may be smaller) and gradient accumulation.
    Zero the grads first. Returns [p.grad.clone() for p in model.parameters()].
    """
    model.zero_grad(set_to_none=True)
    N = X.shape[0]
    for i in range(0, N, micro_batch_size):
        xb, yb = X[i:i + micro_batch_size], y[i:i + micro_batch_size]
        loss = F.cross_entropy(model(xb), yb) * (xb.shape[0] / N)   # weight by micro-batch share
        loss.backward()                                               # grads accumulate in .grad
    return [p.grad.clone() for p in model.parameters()]
'''),
    code(r'''
# tests
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 2)).double()
Xa, ya = X_train[:50].double(), y_train[:50]
net.zero_grad(); F.cross_entropy(net(Xa), ya).backward()
full = [p.grad.clone() for p in net.parameters()]
for mbs in (10, 7, 50):                                    # 7 -> unequal last chunk (50 = 7*7 + 1)
    acc = accumulated_grads(net, Xa, ya, mbs)
    for a, b in zip(acc, full):
        assert_close(a, b)
# the naive version (divide by number of chunks) is WRONG for unequal chunks
net.zero_grad()
chunks = list(range(0, 50, 7))
for i in chunks:
    (F.cross_entropy(net(Xa[i:i + 7]), ya[i:i + 7]) / len(chunks)).backward()
print("naive 1/K weighting max error:", max((p.grad - f).abs().max().item() for p, f in zip(net.parameters(), full)))
print("✅ accumulated_grads")
'''),
    md(r'''
## 13. Custom `torch.autograd.Function`

### 13.1 SiLU (Swish)
$\mathrm{silu}(x) = x\sigma(x)$. Product rule with $\sigma' = \sigma(1-\sigma)$ (Section 2): $\frac{d}{dx} = \sigma(x) + x\sigma(x)(1-\sigma(x)) = \sigma(x)\big(1 + x(1-\sigma(x))\big)$.
Save $x$ (rather than $y$): SiLU is not monotonic (it has a minimum $\approx-0.278$ at $x\approx-1.278$), so two different $x$ can give the same $y$ and $\sigma(x)$ cannot be uniquely recovered from $y$. Compare sigmoid and tanh, which are strictly increasing, so their derivative is a function of the output.

A custom `Function` must satisfy the same contract as the Module of Section 6: `backward(ctx, dy)` returns $(\partial y/\partial x)^\top dy$, one gradient per input of `forward` (or `None` for non-differentiable inputs). `torch.autograd.gradcheck` verifies it with the central differences of Section 4, in float64.

### 13.2 Straight-Through Estimator (STE) and VQ
Discrete operations such as `round` and `argmin` have gradients that are 0 almost everywhere / non-differentiable. STE: **use the discrete value in forward, pretend it is the identity in backward**.
Two ways to write it:
1. `autograd.Function`: `forward` returns `x.round()`, `backward` returns `dy`.
2. **detach trick**: `y = x + (q(x) - x).detach()`. Write $\mathrm{sg}[\cdot]$ (stop-gradient) for `.detach()`: it is the identity in the forward pass and has zero derivative. Then
   - value: $y = x + q(x) - x = q(x)$ (in floating point up to one rounding of the final addition, which is why the VQ test uses `assert_close`);
   - gradient: $\partial y/\partial x = I + \partial\,\mathrm{sg}[q(x)-x]/\partial x = I + 0 = I$.

Why this is a reasonable (biased) gradient: the true derivative of `round` is 0 almost everywhere, which would stop all learning upstream; STE instead treats $q(x)\approx x$, i.e. it uses the gradient of the identity as a surrogate. It is exact when the quantisation error $q(x)-x$ is small compared with the scale on which the loss changes.

This is exactly how **VQ-VAE / video tokenizers** (world models often use discrete latents) pass gradients from the decoder back to the encoder:
`z_q = z + (codebook[idx] - z).detach()`; the codebook is trained by a separate codebook loss $\|sg[z]-e\|^2$, and the encoder also has a commitment loss $\beta\|z - sg[e]\|^2$. (Since the straight-through path sends no gradient into the codebook, the codebook loss is its only training signal.)

**Nearest-code search in matmul form.** For $z\in\mathbb R^{N\times D}$, codebook $E\in\mathbb R^{K\times D}$: $\|z_n-e_k\|^2 = \|z_n\|^2 - 2\,z_n\!\cdot e_k + \|e_k\|^2$, so the full $(N,K)$ distance matrix is two row-norm vectors plus one matmul $zE^\top$: $O(NKD)$ time and $O(NK)$ memory, instead of the $O(NKD)$ memory of broadcasting `z[:, None] - E[None]`. The $\|z_n\|^2$ term is constant per row and could even be dropped for the argmin.
'''),
    ex(r'''
class SiLUFn(torch.autograd.Function):
    """y = x * sigmoid(x), with a hand-written backward."""

    @staticmethod
    def forward(ctx, x):
        # TODO
        raise NotImplementedError

    @staticmethod
    def backward(ctx, dy):
        # TODO
        raise NotImplementedError


class RoundSTE(torch.autograd.Function):
    """Forward: torch.round(x). Backward: identity (straight-through)."""

    @staticmethod
    def forward(ctx, x):
        # TODO
        raise NotImplementedError

    @staticmethod
    def backward(ctx, dy):
        # TODO
        raise NotImplementedError
''', r'''
class SiLUFn(torch.autograd.Function):
    """y = x * sigmoid(x), with a hand-written backward."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(x)

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        s = torch.sigmoid(x)
        return dy * s * (1 + x * (1 - s))


class RoundSTE(torch.autograd.Function):
    """Forward: torch.round(x). Backward: identity (straight-through)."""

    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, dy):
        return dy
'''),
    code(r'''
# tests
x = torch.randn(4, 5, dtype=DT, requires_grad=True)
assert_close(SiLUFn.apply(x), F.silu(x))
assert torch.autograd.gradcheck(SiLUFn.apply, (x,))
xr = (torch.randn(10, dtype=DT) * 3).requires_grad_(True)
yr = RoundSTE.apply(xr)
assert same_values(yr, torch.round(xr.detach()))
g = torch.randn(10, dtype=DT); yr.backward(g)
assert_close(xr.grad, g)
# plain round has zero gradient -- this is why we need STE
xp = xr.detach().clone().requires_grad_(True); torch.round(xp).sum().backward()
assert (xp.grad == 0).all()
print("✅ SiLUFn (gradcheck) / RoundSTE")
'''),
    ex(r'''
def vector_quantize_st(z, codebook):
    """Nearest-neighbour vector quantization with a straight-through gradient.
    z: (N, D) encoder outputs; codebook: (K, D).
    Returns (z_q_st, idx): idx (N,) int64 = argmin_k ||z_n - codebook_k||_2;
    z_q_st (N, D) equals codebook[idx] in value, but d z_q_st / d z = identity and
    no gradient flows from z_q_st into codebook.
    """
    # TODO
    raise NotImplementedError
''', r'''
def vector_quantize_st(z, codebook):
    """Nearest-neighbour vector quantization with a straight-through gradient.
    z: (N, D) encoder outputs; codebook: (K, D).
    Returns (z_q_st, idx): idx (N,) int64 = argmin_k ||z_n - codebook_k||_2;
    z_q_st (N, D) equals codebook[idx] in value, but d z_q_st / d z = identity and
    no gradient flows from z_q_st into codebook.
    """
    # ||z - e||^2 = ||z||^2 - 2 z.e + ||e||^2 ; (N, K)
    d2 = z.pow(2).sum(1, keepdim=True) - 2 * z @ codebook.T + codebook.pow(2).sum(1)[None, :]
    idx = d2.argmin(dim=1)
    z_q = codebook[idx]
    z_q_st = z + (z_q - z).detach()
    return z_q_st, idx
'''),
    code(r'''
# tests
torch.manual_seed(0)
z = torch.randn(16, 4, dtype=DT, requires_grad=True)
cb = torch.randn(8, 4, dtype=DT, requires_grad=True)
zq, idx = vector_quantize_st(z, cb)
assert idx.shape == (16,) and idx.dtype == torch.int64
assert same_values(idx, torch.cdist(z.detach(), cb.detach()).argmin(1))
assert_close(zq, cb.detach()[idx])
g = torch.randn(16, 4, dtype=DT); zq.backward(g)
assert_close(z.grad, g)                       # straight-through
assert cb.grad is None or (cb.grad == 0).all()              # codebook untouched by this path
print("✅ vector_quantize_st")
'''),
    md(r'''
## 14. Autograd pitfalls: `requires_grad`, `detach`, `retain_grad`, in-place

| API | Effect |
|---|---|
| `requires_grad_(True/False)` | Whether a leaf tensor needs a gradient (freezing a parameter = False) |
| `x.detach()` | Returns a new tensor that **shares storage** and is not in the graph (modifying it in place changes the original data!) |
| `torch.no_grad()` / `torch.inference_mode()` | No graph is built inside the block; inference_mode is faster but its outputs can no longer enter autograd |
| `retain_grad()` | Makes a **non-leaf** tensor also keep `.grad` (by default only leaves do) |
| `backward(retain_graph=True)` | Allows backward twice through the same graph |
| `.data` | Old API that bypasses autograd's version check and may silently compute wrong results — use `detach()` |

**In-place pitfalls**: autograd uses a **version counter** to detect whether a tensor saved for backward has been modified.
Example: `y = x.sigmoid()` saves the output `y`; then `y.mul_(2)` ⇒ backward raises `RuntimeError: ... modified by an inplace operation`.
Fix: use an out-of-place op (`y = y * 2`) or `clone()`.
'''),
    code(r'''
# 1) leaf vs non-leaf, retain_grad
x = torch.randn(3, requires_grad=True)
h = x * 2            # non-leaf
h.retain_grad()
y = (h ** 2).sum()
y.backward()
assert_close(h.grad, 2 * h.detach())          # dy/dh = 2h
assert_close(x.grad, 8 * x.detach())          # dy/dx = 2h * 2 = 8x
print("leaf:", x.is_leaf, "| non-leaf:", h.is_leaf)

# 2) grads ACCUMULATE across backward calls (why we zero_grad)
w = torch.ones(2, requires_grad=True)
for _ in range(3):
    (w * 5).sum().backward()
assert_close(w.grad, torch.full((2,), 15.0))

# 3) detach shares storage and blocks gradient
a = torch.randn(4, requires_grad=True)
b = a.detach()
assert b.data_ptr() == a.data_ptr() and not b.requires_grad
loss = (a * b).sum(); loss.backward()
assert_close(a.grad, b)                       # only one path gets gradient (not 2a)

# 4) in-place on a tensor saved for backward -> RuntimeError
x = torch.randn(5, requires_grad=True)
s = torch.sigmoid(x)          # sigmoid saves its OUTPUT
s.mul_(2)
try:
    s.sum().backward(); raise AssertionError("expected RuntimeError")
except RuntimeError as e:
    print("in-place error:", str(e).split(".")[0][:90], "...")
x.grad = None
s = torch.sigmoid(x); s = s * 2; s.sum().backward()         # out-of-place is fine
assert x.grad is not None

# 5) backward twice needs retain_graph
x = torch.randn(3, requires_grad=True)
y = (x.exp()).sum()
y.backward(retain_graph=True); y.backward()
assert_close(x.grad, 2 * x.detach().exp())

# 6) no_grad: no graph; freezing params
with torch.no_grad():
    z = x * 3
assert not z.requires_grad and z.grad_fn is None
lin = nn.Linear(3, 3); lin.weight.requires_grad_(False)
lin(torch.randn(2, 3)).sum().backward()
assert lin.weight.grad is None and lin.bias.grad is not None
print("✅ autograd pitfalls demonstrated")
'''),
    md(r'''
## 15. Formula cheat sheet (take a quick look before the interview)

| Layer | forward | backward |
|---|---|---|
| Linear | $Y = XW + b$ | $dX = dY W^\top,\ dW = X^\top dY,\ db=\sum_n dY$ |
| nn.Linear | $Y = XW^\top + b$ | $dX = dY W,\ dW = dY^\top X$ |
| ReLU | $\max(0,x)$ | $dy\odot\mathbb 1[x>0]$ |
| sigmoid | $\sigma$ | $dy\odot\sigma(1-\sigma)$ |
| tanh | $t$ | $dy\odot(1-t^2)$ |
| softmax | $p$ | $p\odot(dp - \langle dp,p\rangle)$ |
| softmax+CE (mean) | $-\frac1N\sum\log p_{y}$ | $(p - \mathrm{onehot})/N$ |
| MSE (mean) | $\frac1M\sum(p-t)^2$ | $2(p-t)/M$ |
| broadcast | $x$ broadcast to a larger shape | **sum** over the broadcast dimensions |
| sum / mean | $\sum x$ / $\frac1n\sum x$ | broadcast $dy$ / broadcast $dy/n$ |
| matmul $C=AB$ | | $dA = dC\,B^\top,\ dB = A^\top dC$ |
| dropout | $m\odot x/(1-p)$ | $m\odot dy/(1-p)$ |
| LayerNorm | see Chapter 08 | $\frac1\sigma(g-\bar g-\hat x\,\overline{g\hat x})$, $g=\gamma\odot dy$, bars = mean over the normalised dim |
'''),
    md(r'''
## Interview follow-up Q&A

**Q1. Why is the gradient of softmax + cross-entropy simply (p − onehot)/N?**
<details><summary>Answer</summary>

$\ell = -z_y + \log\sum_c e^{z_c}$; differentiating w.r.t. $z_c$: the first term gives $-\mathbb1[c=y]$, the second gives $e^{z_c}/\sum e^{z_k} = p_c$. With mean reduction, divide by $N$ again. The fused implementation avoids $1/p$ (which blows up numerically when p is tiny) and also saves the $O(C^2)$ of the full softmax Jacobian.
</details>

**Q2. How do you know dW = Xᵀ dY and not dY Xᵀ or something else?**
<details><summary>Answer</summary>

Shape check: dW must have the same shape as W, $(D_{in}, D_{out})$. Multiplying $X^\top (D_{in}\times N)$ by $dY (N\times D_{out})$ is the only valid combination; the contracted N dimension corresponds to "sum over all samples", because W is shared by all samples. The element-wise derivation confirms it: $\partial L/\partial W_{kj} = \sum_i dY_{ij}X_{ik}$.
</details>

**Q3. What's the difference between Adam with weight_decay and AdamW?**
<details><summary>Answer</summary>

Adam's weight_decay adds $\lambda\theta$ to the gradient, which is then divided by $\sqrt{\hat v}$ — parameters with large gradients are regularized less, so the regularization strength is coupled to the learning rate / adaptive scaling. AdamW directly does $\theta \leftarrow \theta(1-\eta\lambda)$, decoupled from the gradient statistics: every coordinate shrinks by the same factor, which is what "weight decay" means. For plain SGD the two are algebraically identical ($\theta-\eta(g+\lambda\theta) = (1-\eta\lambda)\theta-\eta g$); they differ only because Adam divides by $\sqrt{\hat v}$. Empirically (Loshchilov & Hutter) the decoupled form generalizes better and makes the optimal $\lambda$ less dependent on the learning rate; transformers use AdamW by default.
</details>

**Q4. Why does Adam need bias correction? What happens without it?**
<details><summary>Answer</summary>

$m_0=v_0=0$. Unrolling, $m_t = (1-\beta_1)\sum_{s\le t}\beta_1^{t-s}g_s$, whose weights sum to $1-\beta_1^t$; if $E[g_s]=E[g]$ for all $s$, then $E[m_t]=(1-\beta_1^t)E[g]$, and likewise $E[v_t]=(1-\beta_2^t)E[g^2]$. Both are too small early on, and dividing by $1-\beta^t$ makes them unbiased. Because $\beta_2=0.999$ decays much more slowly than $\beta_1=0.9$, without correction $\sqrt{v}$ is underestimated more severely ⇒ the first step is $0.1/\sqrt{0.001}\approx3.16\times$ too large, which easily causes instability. After correction the first step is $\hat m/\sqrt{\hat v} = g/|g| = \pm1$, so each coordinate's step size is about lr.
</details>

**Q5. Why do PyTorch gradients accumulate, and when is that useful?**
<details><summary>Answer</summary>

`backward()` does `+=` on `.grad`: when a parameter is used multiple times in the graph its gradients must be summed (multivariate chain rule), and the implementation unifies this as accumulation; it also naturally supports gradient accumulation and calling backward separately on multiple losses. The cost is that you must `zero_grad()` every step (`set_to_none=True` saves more memory, and the optimizer skips parameters whose grad is None).
</details>

**Q6. Why inverted dropout, and what does model.eval() vs torch.no_grad() do?**
<details><summary>Answer</summary>

Inverted dropout divides by $1-p$ at training time to preserve the expectation, and does nothing at inference (zero overhead, no need to change inference code). `model.eval()` changes **layer behavior** (dropout off, BN uses running stats); `torch.no_grad()` only **stops building the computation graph** (saves memory/time). You need both at evaluation.
</details>

**Q7. Kaiming vs Xavier — when and why?**
<details><summary>Answer</summary>

Both are based on "keeping the activation variance constant across layers": $\mathrm{Var}(y) = fan_{in}\sigma_w^2\mathrm{Var}(x)$. Xavier assumes linear/tanh (approximately linear near 0) and compromises between fan_in and fan_out: $2/(fan_{in}+fan_{out})$. Kaiming targets ReLU: half the outputs are 0, the second moment is halved, so $2/fan_{in}$ is needed. With a bad initialization, activations in a deep network vanish or explode exponentially (see the 20-layer experiment in Section 10). With norm layers the network is less sensitive to initialization, but the scaling of the residual branch (zero-init / $1/\sqrt{L}$) still matters.
</details>

**Q8. Is gradient accumulation exactly equivalent to a larger batch?**
<details><summary>Answer</summary>

For a per-sample-independent mean loss, as long as you weight by $|B_k|/N$ the gradient is exactly identical (up to tiny differences from floating-point summation order). Not equivalent: BatchNorm (statistics come from the micro-batch), losses normalized by token count (use the global token count), dropout random numbers, and the optimizer's step count (the lr schedule must count optimizer steps).
</details>

**Q9. Why clip by global norm rather than per-parameter or by value?**
<details><summary>Answer</summary>

Global-norm clipping multiplies all gradients by the same coefficient, so it **keeps the update direction unchanged** and only limits the step size; per-value clipping changes the direction; per-parameter clipping changes the relative proportions between layers. The returned pre-clip norm is also an important metric for monitoring training stability (spikes often foreshadow loss spikes). With mixed precision, unscale first and then clip.
</details>

**Q10. detach() vs .data vs torch.no_grad()?**
<details><summary>Answer</summary>

`detach()` returns a tensor that shares storage and is not in the graph; in-place modification is caught by the version counter; `.data` also shares storage but bypasses the check and may silently produce wrong gradients, so it is not recommended; `no_grad()` is a context in which no operation builds a graph (used for eval, parameter updates, EMA updates). STE / VQ's `x + (q - x).detach()` is the canonical legitimate use of `detach`.
</details>
'''),
]
