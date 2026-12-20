from build import md, code, ex

CELLS = [
    md(r'''
# 05 · Classic ML from Scratch (hand-written implementations of classic machine learning)

**Learning goals**
- The **classic ML from scratch** problems that appear frequently in public ML coding question banks ("20 ML algorithms to implement" style lists): linear regression (closed form / GD / Ridge / Lasso / SGD), Naive Bayes, decision trees, random forests, Gradient Boosting, Focal loss, K-fold CV, online logistic regression, class imbalance, matrix factorization, outlier detection, bias–variance
- The routine for each problem: **concept + formula → write the implementation → cross-check against closed form / numpy / scipy / a brute-force loop**
- Be able to explain **numerical stability** (why not `inv`, log-space, logsumexp, centering), **complexity**, and **edge cases**
- Already covered in Chapter 06 and not repeated here: k-means, kNN, logistic regression GD, PCA, ROC-AUC, P/R/F1, confusion matrix, reservoir sampling, NMS, stratified split

**Estimated time**: 3–3.5 hours (can be split into two sessions). Priority: linear regression family → decision tree split → Naive Bayes → K-fold → Focal loss → GBM / RF → the rest

> Interview rhythm: (1) restate the input/output shapes + objective function (2) state the edge cases (3) write the simplest correct version first (4) verify with a small example / closed form (5) then discuss vectorization, complexity, and variants.
'''),
    code(r'''
import math
import numpy as np
import torch
import torch.nn.functional as F
import scipy
import scipy.stats
import scipy.special
from scipy.special import xlogy, expit

torch.manual_seed(0)
np.random.seed(0)
# classic-ML numerics: use float64 everywhere so closed-form comparisons can use tight tolerances
torch.set_default_dtype(torch.float64)
print("torch", torch.__version__, "| numpy", np.__version__, "| scipy", scipy.__version__)
'''),

    # ================================================================== 1. Linear regression
    md(r'''
## 1. The linear regression family

### 1.1 Normal equation: use `lstsq` / `solve`, not `inv`

**Notation.** Design matrix $X\in\mathbb R^{N\times D}$ (one sample per **row**), targets $y\in\mathbb R^N$, weights $w\in\mathbb R^D$, bias $b\in\mathbb R$, $\mathbf 1$ = all-ones vector of length $N$.
Objective: $\min_{w,b}\ \|Xw + b\mathbf 1 - y\|_2^2$. Append the bias as a column of ones: $A = [X, \mathbf 1]\in\mathbb R^{N\times(D+1)}$, $\theta = (w, b)\in\mathbb R^{D+1}$, so the objective is $f(\theta) = \|A\theta - y\|^2$.

**Derivation of the normal equation.** Expand $f(\theta) = \theta^\top A^\top A\theta - 2y^\top A\theta + y^\top y$. Its gradient is $\nabla f = 2A^\top A\theta - 2A^\top y$ (using $\nabla_\theta\,\theta^\top M\theta = 2M\theta$ for symmetric $M$). Since the Hessian $2A^\top A$ is positive semidefinite, $f$ is convex and every stationary point is a global minimum:
$$A^\top A\,\theta = A^\top y \quad\Longleftrightarrow\quad A^\top(y - A\theta) = 0 .$$
**Geometric reading**: the residual $r = y - A\theta$ is orthogonal to every column of $A$, i.e. $A\theta$ is the orthogonal projection of $y$ onto the column space of $A$. In particular the column of ones gives $\sum_i r_i = 0$ (residuals have mean zero whenever there is an intercept) — the tests check exactly these equations. The solution is unique iff $A$ has full column rank ($A^\top A$ invertible); otherwise there is a whole affine set of minimisers.

**Why not `torch.linalg.inv(A.T @ A) @ A.T @ y`?**
- **Squared conditioning**: with the SVD $A = U\Sigma V^\top$, $A^\top A = V\Sigma^2V^\top$, so the 2-norm condition numbers satisfy $\kappa(A^\top A) = \sigma_{\max}^2/\sigma_{\min}^2 = \kappa(A)^2$. A backward-stable solver on a system with condition number $\kappa$ loses about $\log_{10}\kappa$ significant digits (relative error $\lesssim\kappa\,u$, $u$ = unit roundoff). With $\kappa(A)=10^4$ the normal equation has $\kappa = 10^8$, and float32 ($u\approx 6\times10^{-8}$) is left with no significant digits, whereas QR on $A$ itself (error $\propto\kappa(A)$ for small residuals) still has about 3
- `inv` is slower than `solve` and has larger error (explicit inversion followed by a multiply = two roundings; solve uses LU once)
- When **rank-deficient** (duplicate columns / $D > N$), $A^\top A$ is singular and `inv` raises an error or returns garbage; `lstsq` (QR / SVD, driver `gelsd`) returns the **minimum-norm** solution
- Preferred: `torch.linalg.lstsq(A, y)` (QR/SVD on $A$, does not square the condition number); if you must solve the normal equation, use `solve` or Cholesky ($A^\top A$ is SPD)

Complexity: QR $O(ND^2)$; normal equation $O(ND^2 + D^3)$ ($ND^2$ to form $A^\top A$, $D^3/3$ for Cholesky). The normal equation is about $2\times$ cheaper for $N\gg D$, which is its only advantage.

> 🗣️ **How to say it in the interview**: "I'll append a column of ones for the bias and call lstsq, which uses QR or SVD on X directly. Forming X transpose X squares the condition number, and explicitly inverting it is both slower and less accurate than a solve; lstsq also gives the minimum-norm solution if the design matrix is rank-deficient."
'''),
    ex(r'''
def lstsq_fit(X, y, fit_intercept=True):
    """Ordinary least squares: argmin_{w,b} ||X w + b - y||^2.
    X: (N, D), y: (N,). Returns (w: (D,), b: 0-dim tensor). If not fit_intercept, b = 0.
    Use torch.linalg.lstsq (driver="gelsd" -> min-norm for rank-deficient X), NOT inv(X^T X)."""
    # TODO
    raise NotImplementedError
''', r'''
def lstsq_fit(X, y, fit_intercept=True):
    """Ordinary least squares: argmin_{w,b} ||X w + b - y||^2.
    X: (N, D), y: (N,). Returns (w: (D,), b: 0-dim tensor). If not fit_intercept, b = 0.
    Use torch.linalg.lstsq (driver="gelsd" -> min-norm for rank-deficient X), NOT inv(X^T X)."""
    N, D = X.shape
    A = torch.cat([X, torch.ones(N, 1, dtype=X.dtype)], dim=1) if fit_intercept else X
    theta = torch.linalg.lstsq(A, y[:, None], driver="gelsd").solution[:, 0]
    if fit_intercept:
        return theta[:D], theta[D]
    return theta, torch.zeros((), dtype=X.dtype)
'''),
    code(r'''
# tests: vs numpy lstsq, normal equations hold, rank-deficient -> min-norm, conditioning squared
g = torch.Generator().manual_seed(0)
N, D = 100, 4
X = torch.randn(N, D, generator=g)
w_true, b_true = torch.tensor([1.0, -2.0, 0.5, 3.0]), 0.7
y = X @ w_true + b_true + 0.1 * torch.randn(N, generator=g)

w, b = lstsq_fit(X, y)
ref = np.linalg.lstsq(np.c_[X.numpy(), np.ones(N)], y.numpy(), rcond=None)[0]
assert_close(w, ref[:D], atol=1e-8); assert_close(b, ref[D], atol=1e-8)
r = y - X @ w - b
assert_close(X.T @ r, torch.zeros(D), atol=1e-9); assert abs(r.sum().item()) < 1e-9, "normal equations"
w0, b0 = lstsq_fit(X, y, fit_intercept=False)
assert float(b0) == 0.0; assert_close(X.T @ (y - X @ w0), torch.zeros(D), atol=1e-9)

# normal equation via solve agrees when well-conditioned
A = torch.cat([X, torch.ones(N, 1)], 1)
assert_close(torch.linalg.solve(A.T @ A, A.T @ y), torch.cat([torch.as_tensor(w), torch.as_tensor(b).reshape(1)]), atol=1e-10)

# rank-deficient: duplicated column -> same fitted values, min-norm splits weight equally
Xd = torch.cat([X, X[:, :1]], 1)
wd, bd = lstsq_fit(Xd, y)
assert_close(Xd @ wd + bd, X @ w + b, atol=1e-8)
assert abs((wd[0] - wd[-1]).item()) < 1e-8 and abs((wd[0] + wd[-1] - w[0]).item()) < 1e-8

# conditioning: kappa(A^T A) == kappa(A)^2
kA, kAtA = torch.linalg.cond(A), torch.linalg.cond(A.T @ A)
assert torch.isclose(kAtA, kA ** 2, rtol=1e-6)

# demo: nearly collinear features in float32 -> inv(X^T X) loses accuracy, lstsq does not
t = torch.linspace(0, 1, 200)
Xc = torch.stack([t, t + 1e-4 * torch.randn(200, generator=g)], 1)
yc = Xc @ torch.tensor([1.0, 1.0])
X32, y32 = Xc.float(), yc.float()
w_inv = torch.linalg.inv(X32.T @ X32) @ X32.T @ y32
w_ls = torch.linalg.lstsq(X32, y32[:, None]).solution[:, 0]
print(f"cond(X)={torch.linalg.cond(Xc):.2e}  fit residual float32: inv={((X32 @ w_inv - y32).norm()):.2e}  lstsq={((X32 @ w_ls - y32).norm()):.2e}")
print("✅ lstsq_fit")
'''),
    md(r'''
### 1.2 Gradient descent (vectorized, converges to the closed form)

$L(w,b) = \frac{1}{2N}\|Xw+b-y\|^2$, $\nabla_w L = \frac1N X^\top r$, $\nabla_b L = \bar r$, $r = Xw+b-y$.

(Derivation: $L = \frac{1}{2N}\sum_i r_i^2$ with $\partial r_i/\partial w = x_i$ and $\partial r_i/\partial b = 1$, so $\nabla_w L = \frac1N\sum_i r_i x_i = \frac1N X^\top r$ and $\nabla_b L = \frac1N\sum_i r_i$.)

**Convergence analysis (exact for a quadratic).** With $A=[X,\mathbf 1]$, $\theta=(w,b)$, the Hessian is the constant matrix $H = A^\top A/N$ (symmetric PSD, eigenvalues $0\le\lambda_{\min}\le\dots\le\lambda_{\max}$). Let $\theta^\star$ be a minimiser, so $\nabla L(\theta) = H(\theta-\theta^\star)$. One GD step $\theta_{t+1} = \theta_t - \eta\nabla L(\theta_t)$ gives for the error $e_t = \theta_t-\theta^\star$:
$$e_{t+1} = (I-\eta H)\,e_t \quad\Rightarrow\quad \text{along eigenvector } i:\ e_{t+1,i} = (1-\eta\lambda_i)\,e_{t,i}.$$
- **Step size**: GD converges iff $|1-\eta\lambda_i|<1$ for every $\lambda_i>0$, i.e. $0<\eta<2/\lambda_{\max}$; $\eta > 2/\lambda_{\max}$ **diverges** along the top eigenvector. $\lambda_{\max}$ is also the Lipschitz constant $L_{\max}$ of $\nabla L$, and the standard safe choice $\eta = 1/L_{\max}$ makes every factor lie in $[0,1)$, so the loss **decreases monotonically**.
- **Convergence speed**: with $\eta = 1/\lambda_{\max}$ the slowest direction shrinks by $1 - \lambda_{\min}/\lambda_{\max} = 1 - 1/\kappa(H)$ per step (linear convergence, $\mu=\lambda_{\min}$), so reducing the error by a factor $\varepsilon$ takes $\approx\kappa(H)\ln(1/\varepsilon)$ steps, and $\kappa(H) = \kappa(A)^2$. Unstandardized features (columns on very different scales, or a large mean so the ones column is nearly collinear with them) → large $\kappa$ → very slow GD. This, not "numerical niceness", is the real reason for feature scaling.
- $O(ND)$ per step; the closed form costs $O(ND^2)$ once. Use (S)GD only when $D$ is large / $N$ is too large to fit in memory

> 🗣️ **How to say it in the interview**: "The loss is a quadratic, so the gradient is Lipschitz with constant equal to the top eigenvalue of X-transpose-X over N. With step size one over that, gradient descent decreases the loss monotonically and converges linearly, at a rate governed by the condition number, which is why we standardize features."
'''),
    ex(r'''
def linreg_gd(X, y, lr=None, n_steps=2000):
    """Full-batch GD on L(w,b) = 1/(2N) ||X w + b - y||^2, starting from w=0, b=0.
    lr=None -> 1/L_max with L_max = largest eigenvalue of A^T A / N, A = [X, 1].
    Returns (w (D,), b 0-dim, losses: list of n_steps+1 floats = loss before each step, then final)."""
    # TODO
    raise NotImplementedError
''', r'''
def linreg_gd(X, y, lr=None, n_steps=2000):
    """Full-batch GD on L(w,b) = 1/(2N) ||X w + b - y||^2, starting from w=0, b=0.
    lr=None -> 1/L_max with L_max = largest eigenvalue of A^T A / N, A = [X, 1].
    Returns (w (D,), b 0-dim, losses: list of n_steps+1 floats = loss before each step, then final)."""
    N, D = X.shape
    if lr is None:
        A = torch.cat([X, torch.ones(N, 1, dtype=X.dtype)], 1)
        lr = 1.0 / torch.linalg.eigvalsh(A.T @ A / N).max().item()
    w, b = torch.zeros(D, dtype=X.dtype), torch.zeros((), dtype=X.dtype)
    losses = []
    for _ in range(n_steps):
        r = X @ w + b - y
        losses.append(0.5 * (r @ r).item() / N)
        w = w - lr * (X.T @ r) / N
        b = b - lr * r.mean()
    r = X @ w + b - y
    losses.append(0.5 * (r @ r).item() / N)
    return w, b, losses
'''),
    code(r'''
w_gd, b_gd, losses = linreg_gd(X, y)
w_ls, b_ls = lstsq_fit(X, y)
assert len(losses) == 2001
assert_close(w_gd, w_ls, atol=1e-7); assert_close(b_gd, b_ls, atol=1e-7)  # GD should reach the closed form
assert all(l1 <= l0 + 1e-15 for l0, l1 in zip(losses, losses[1:])), "monotone with lr = 1/L"

# gradient matches autograd
wt = torch.randn(D, generator=g).requires_grad_(); bt = torch.zeros((), requires_grad=True)
(0.5 * ((X @ wt + bt - y) ** 2).mean()).backward()
r_ = (X @ wt + bt - y).detach()
assert torch.allclose(wt.grad, X.T @ r_ / N) and torch.isclose(bt.grad, r_.mean())

# step size too large -> diverges
A = torch.cat([X, torch.ones(N, 1)], 1)
Lmax = torch.linalg.eigvalsh(A.T @ A / N).max().item()
_, _, bad = linreg_gd(X, y, lr=2.5 / Lmax, n_steps=200)
assert bad[-1] > bad[0], "lr > 2/L must diverge"
print("✅ linreg_gd")
'''),
    md(r'''
### 1.3 Ridge (L2) closed form — do not regularize the bias

$$\min_{w,b}\ J(w,b) = \|y - Xw - b\mathbf 1\|^2 + \lambda\|w\|^2,\qquad \lambda\ge 0 .$$
Notation: $\bar x = \frac1N X^\top\mathbf 1\in\mathbb R^D$ (column means), $\bar y = \frac1N\mathbf 1^\top y$, centered data $X_c = X - \mathbf 1\bar x^\top$, $y_c = y - \bar y\mathbf 1$.

**Step 1: eliminate the bias.** $\partial J/\partial b = -2\,\mathbf 1^\top(y - Xw - b\mathbf 1) = -2N(\bar y - \bar x^\top w - b) = 0$ ⇒ $b = \bar y - \bar x^\top w$.
**Step 2: substitute.** $y - Xw - b\mathbf 1 = (y-\bar y\mathbf 1) - (X - \mathbf 1\bar x^\top)w = y_c - X_cw$, so the problem becomes a bias-free ridge on **centered** data, $\min_w\|y_c - X_cw\|^2 + \lambda\|w\|^2$.
**Step 3: solve.** Gradient $-2X_c^\top(y_c - X_cw) + 2\lambda w = 0$:
$$w = (X_c^\top X_c + \lambda I)^{-1} X_c^\top y_c,\qquad b = \bar y - \bar x^\top w .$$

- **Why the bias is not penalized (shift equivariance).** If every target is shifted, $y\to y + c\mathbf 1$, then $y_c$ is unchanged, so $w$ is unchanged and $b\to b+c$: predictions shift by exactly $c$, as they should — the units/origin of $y$ are arbitrary (temperature in °C vs K). If $b$ were penalized by $\lambda b^2$, the optimal bias would become $b = N(\bar y-\bar x^\top w)/(N+\lambda)$, shrunk toward 0, so the fit would depend on where the origin of $y$ happens to be (adding 100 to all targets would pull predictions toward 0 by $100\lambda/(N+\lambda)$). Penalizing $w$ makes sense because large weights mean a sensitive, high-variance function of $x$; a constant offset carries no such complexity.
- **Conditioning.** $X_c^\top X_c$ has eigenvalues $s_i^2\ge0$ ($s_i$ = singular values of $X_c$); adding $\lambda I$ shifts them to $s_i^2+\lambda>0$. So for $\lambda > 0$ the matrix is SPD (always solvable, Cholesky works, $D > N$ is fine) and $\kappa = \frac{s_{\max}^2+\lambda}{s_{\min}^2+\lambda} < \frac{s_{\max}^2}{s_{\min}^2}$.
- **Shrinkage in the SVD basis.** With $X_c = U S V^\top$: $w = \sum_i \frac{s_i}{s_i^2+\lambda}\,(u_i^\top y_c)\,v_i$, compared with $\frac{1}{s_i}(u_i^\top y_c)\,v_i$ for OLS. Each direction is shrunk by the factor $\frac{s_i^2}{s_i^2+\lambda}\in(0,1)$, most strongly along low-variance directions (small $s_i$), which are exactly the ones OLS estimates with the highest variance. This also shows $\|w\|$ decreases monotonically in $\lambda$ (test 7).
- **Dual form** ($D \gg N$): $w = X_c^\top (X_c X_c^\top + \lambda I)^{-1} y_c$, $O(N^2 D + N^3)$ — the starting point of kernel ridge
- Equivalent augmented least squares: $\begin{bmatrix} X_c \\ \sqrt\lambda I\end{bmatrix} w \approx \begin{bmatrix} y_c \\ 0\end{bmatrix}$
- In practice, **standardize** the features first, otherwise $\lambda$ penalizes features of different scales unfairly

> 🗣️ **How to say it in the interview**: "I don't want to penalize the intercept, so I center X and y, solve the ridge system on the centered data with a Cholesky-friendly SPD solve, and recover the bias as y-bar minus x-bar dot w. A quick sanity check: shifting y by a constant should only shift the bias."
'''),
    ex(r'''
def ridge_closed_form(X, y, lam):
    """argmin_{w,b} ||y - X w - b||^2 + lam * ||w||^2   (bias NOT penalized).
    X: (N, D), y: (N,), lam >= 0. Returns (w (D,), b 0-dim tensor).
    Center X and y, solve (Xc^T Xc + lam I) w = Xc^T yc with torch.linalg.solve, b = y_mean - x_mean @ w."""
    # TODO
    raise NotImplementedError
''', r'''
def ridge_closed_form(X, y, lam):
    """argmin_{w,b} ||y - X w - b||^2 + lam * ||w||^2   (bias NOT penalized).
    X: (N, D), y: (N,), lam >= 0. Returns (w (D,), b 0-dim tensor).
    Center X and y, solve (Xc^T Xc + lam I) w = Xc^T yc with torch.linalg.solve, b = y_mean - x_mean @ w."""
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    A = Xc.T @ Xc + lam * torch.eye(X.shape[1], dtype=X.dtype)
    w = torch.linalg.solve(A, Xc.T @ yc)
    return w, y_mean - x_mean @ w
'''),
    code(r'''
lam = 3.0
w_r, b_r = ridge_closed_form(X, y, lam)
# 1) stationarity of the full objective (autograd)
wt = w_r.clone().requires_grad_(); bt = b_r.clone().requires_grad_()
(((y - X @ wt - bt) ** 2).sum() + lam * (wt ** 2).sum()).backward()
assert wt.grad.abs().max() < 1e-9 and bt.grad.abs() < 1e-9, "gradient must vanish"
# 2) lam = 0 -> OLS
w0, b0 = ridge_closed_form(X, y, 0.0); wl, bl = lstsq_fit(X, y)
assert_close(w0, wl, atol=1e-10); assert_close(b0, bl, atol=1e-10)
# 3) shifting y shifts only the bias (would FAIL if the bias were penalized)
w5, b5 = ridge_closed_form(X, y + 5.0, lam)
assert_close(w5, w_r); assert_close(b5, b_r + 5.0)
# 4) equals augmented least squares on centered data
Xc, yc = X - X.mean(0), y - y.mean()
w_aug = torch.linalg.lstsq(torch.cat([Xc, math.sqrt(lam) * torch.eye(D)]), torch.cat([yc, torch.zeros(D)])[:, None]).solution[:, 0]
assert_close(w_aug, w_r, atol=1e-10)
# 5) D > N works, and the dual form agrees
Xw = torch.randn(20, 50, generator=g); yw = torch.randn(20, generator=g)
w_p, b_p = ridge_closed_form(Xw, yw, 0.5)
Xwc, ywc = Xw - Xw.mean(0), yw - yw.mean()
w_dual = Xwc.T @ torch.linalg.solve(Xwc @ Xwc.T + 0.5 * torch.eye(20), ywc)
assert_close(w_p, w_dual, atol=1e-10)   # primal vs dual
# 6) huge lam -> w -> 0, b -> mean(y)
wh, bh = ridge_closed_form(X, y, 1e12)
assert wh.abs().max() < 1e-8 and abs((bh - y.mean()).item()) < 1e-6
# 7) ||w|| shrinks monotonically with lam
norms = [ridge_closed_form(X, y, l)[0].norm().item() for l in [0, 1, 10, 100, 1000]]
assert all(a > b_ for a, b_ in zip(norms, norms[1:]))
print("✅ ridge_closed_form")
'''),
    md(r'''
### 1.4 Lasso (L1): coordinate descent + soft-thresholding

sklearn's objective: $\displaystyle\min_{w,b}\ \frac{1}{2N}\|y - Xw - b\|^2 + \lambda\|w\|_1$.

L1 is non-differentiable → no closed form, but the **single-coordinate** subproblem has a closed form. As for ridge, the unpenalized bias is eliminated by centering ($b = \bar y - \bar x^\top w$), so below $X$ and $y$ denote the **centered** data, $x_j\in\mathbb R^N$ is column $j$, and $r = y - Xw$ is the current residual.

**Step 1: the one-dimensional problem.** Fix all coordinates except $w_j$. Write $r_{-j} = r + x_jw_j$ (the residual with feature $j$ removed). As a function of $w_j$ alone the objective is
$$\phi(w_j) = \frac{1}{2N}\|r_{-j} - x_jw_j\|^2 + \lambda|w_j| + \text{const} = \frac{a_j}{2}w_j^2 - \rho_j w_j + \lambda|w_j| + \text{const},$$
with $a_j = \frac1N\|x_j\|^2$ (curvature) and $\rho_j = \frac1N x_j^\top r_{-j} = \frac1N x_j^\top(r + x_jw_j)$ (correlation of feature $j$ with the partial residual).

**Step 2: subgradient optimality.** $\phi$ is convex; $w_j^\star$ minimises it iff $0\in\partial\phi(w_j^\star)$, where the subdifferential of $|w|$ is $\{\operatorname{sign} w\}$ for $w\ne0$ and the interval $[-1,1]$ at $w=0$:
$$0 \in a_jw_j - \rho_j + \lambda\,\partial|w_j| .$$
Three cases ($a_j>0$):
- $w_j>0$: $a_jw_j = \rho_j - \lambda$, consistent only if $\rho_j>\lambda$;
- $w_j<0$: $a_jw_j = \rho_j + \lambda$, consistent only if $\rho_j<-\lambda$;
- $w_j=0$: need $\rho_j\in\lambda[-1,1]$, i.e. $|\rho_j|\le\lambda$.

The three cases cover every $\rho_j$ exactly once, and together they say
$$w_j \leftarrow \frac{S(\rho_j, \lambda)}{a_j},\qquad S(z,t) = \operatorname{sign}(z)\max(|z|-t, 0)\ \ (\text{soft-thresholding}).$$
$S(\cdot,t)$ is the proximal operator of $t|\cdot|$, i.e. $\arg\min_x\frac12(x-z)^2+t|x|$ (the test after `soft_threshold` checks this by grid search). Compare ridge, whose 1-D update $\rho_j/(a_j+\lambda)$ only rescales and is never exactly 0.

**Why coordinate descent converges here.** Each update exactly minimises the objective over one coordinate, so the objective never increases; since the non-smooth part $\lambda\sum_j|w_j|$ is **separable** across coordinates, a point where no single coordinate can improve is a global minimum (Tseng 2001). Non-separable non-smooth penalties would break this argument.

- **Maintain the residual** $r$ instead of recomputing $Xw$ every time: each coordinate update is $O(N)$, one sweep is $O(ND)$
- **KKT / subgradient optimality conditions for the full problem** (use them in tests!). At the optimum Step 2 holds for every $j$ simultaneously; since $\rho_j - a_jw_j = \frac1N x_j^\top r =: g_j$ (correlation of feature $j$ with the **full** residual), the condition $g_j\in\lambda\,\partial|w_j|$ reads:
  - $w_j \ne 0$: $g_j = \lambda\,\operatorname{sign}(w_j)$
  - $w_j = 0$: $|g_j| \le \lambda$
  plus $\sum_i r_i = 0$ from the unpenalized bias.
- $\lambda \ge \lambda_{\max} = \max_j |x_j^\top y_c|/N$ ⇒ $w = 0$ (the starting point of the regularization path). Proof: at $w=0$ the residual is $y_c$, so $g_j = x_j^\top y_c/N$ and the inactive condition $|g_j|\le\lambda$ holds for all $j$ exactly when $\lambda\ge\lambda_{\max}$; by convexity, KKT is sufficient.
- Why L1 produces sparsity: from the subgradient view, a coordinate whose correlation with the residual satisfies $|g_j|<\lambda$ is pinned at exactly 0, because the subdifferential of $|w|$ at 0 is a whole interval that can absorb the gradient; L2's derivative $2\lambda w$ vanishes at 0 and cannot. Geometrically, the L1 ball has corners on the axes
- Edge: constant feature $a_j = 0$ → set $w_j=0$ directly; the bias is likewise handled by centering and not penalized

> 🗣️ **How to say it in the interview**: "Lasso has no closed form, but each one-dimensional subproblem does: it's a soft-threshold of the partial correlation with the residual. I keep the residual updated incrementally so each coordinate step is O(N), and I verify the solution with the KKT conditions: active coordinates have correlation exactly lambda times their sign, inactive ones at most lambda."
'''),
    ex(r'''
def soft_threshold(z, t):
    """Elementwise S(z, t) = sign(z) * max(|z| - t, 0). z: tensor, t >= 0 scalar. Same shape as z."""
    # TODO
    raise NotImplementedError
''', r'''
def soft_threshold(z, t):
    """Elementwise S(z, t) = sign(z) * max(|z| - t, 0). z: tensor, t >= 0 scalar. Same shape as z."""
    return torch.sign(z) * (z.abs() - t).clamp_min(0.0)
'''),
    code(r'''
z = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
assert same_values(soft_threshold(z, 1.0), torch.tensor([-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0]))
assert same_values(soft_threshold(z, 0.0), z)
# it is the prox of t*|.|: argmin_x 0.5 (x - z)^2 + t |x|  (check by grid search)
grid = torch.linspace(-5, 5, 100001)
for zz in [-2.3, -0.4, 0.7, 1.9]:
    x_star = grid[torch.argmin(0.5 * (grid - zz) ** 2 + 0.8 * grid.abs())]
    assert abs(x_star.item() - float(soft_threshold(torch.tensor(zz), 0.8))) < 1e-3
print("✅ soft_threshold")
'''),
    ex(r'''
def lasso_cd(X, y, lam, max_iter=10000, tol=1e-10):
    """min_{w,b} 1/(2N) ||y - X w - b||^2 + lam * ||w||_1   (bias unpenalized, sklearn objective).
    Cyclic coordinate descent on centered data, maintaining the residual r = yc - Xc w.
    Stop when the largest |delta w_j| in a full sweep < tol. Constant features keep w_j = 0.
    X: (N, D), y: (N,). Returns (w (D,), b 0-dim tensor, n_sweeps int)."""
    # TODO
    raise NotImplementedError
''', r'''
def lasso_cd(X, y, lam, max_iter=10000, tol=1e-10):
    """min_{w,b} 1/(2N) ||y - X w - b||^2 + lam * ||w||_1   (bias unpenalized, sklearn objective).
    Cyclic coordinate descent on centered data, maintaining the residual r = yc - Xc w.
    Stop when the largest |delta w_j| in a full sweep < tol. Constant features keep w_j = 0.
    X: (N, D), y: (N,). Returns (w (D,), b 0-dim tensor, n_sweeps int)."""
    N, D = X.shape
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    a = ((Xc * Xc).sum(0) / N).tolist()            # per-coordinate curvature
    cols = [Xc[:, j] for j in range(D)]
    w = torch.zeros(D, dtype=X.dtype)
    r = yc.clone()                                  # residual yc - Xc @ w
    for sweep in range(1, max_iter + 1):
        max_delta = 0.0
        for j in range(D):
            if a[j] == 0.0:
                continue                            # constant feature
            w_old = w[j].item()
            rho = (cols[j] @ r).item() / N + a[j] * w_old
            w_new = math.copysign(max(abs(rho) - lam, 0.0), rho) / a[j]   # soft-threshold / a_j
            if w_new != w_old:
                r -= cols[j] * (w_new - w_old)
                w[j] = w_new
                max_delta = max(max_delta, abs(w_new - w_old))
        if max_delta < tol:
            break
    return w, y_mean - x_mean @ w, sweep
'''),
    code(r'''
gL = torch.Generator().manual_seed(1)
N, D = 200, 20
XL = torch.randn(N, D, generator=gL)
w_star = torch.zeros(D); w_star[[2, 7, 11]] = torch.tensor([3.0, -2.0, 1.5])
yL = XL @ w_star + 4.0 + 0.1 * torch.randn(N, generator=gL)

def check_kkt(X, y, w, b, lam, atol=1e-6):
    r = y - X @ w - b
    gcorr = X.T @ r / len(y)
    act = w != 0
    assert abs(r.mean().item()) < 1e-9, "bias optimality: residual mean zero"
    assert_close(gcorr[act], lam * torch.sign(w[act]), atol=atol)   # active KKT
    assert (gcorr[~act].abs() <= lam + atol).all(), "inactive KKT"

lam = 0.1
wL, bL, it = lasso_cd(XL, yL, lam)
check_kkt(XL, yL, wL, bL, lam)
assert set(torch.nonzero(wL).flatten().tolist()) == {2, 7, 11}, "support recovery"
assert (wL[[2, 7, 11]].abs() < w_star[[2, 7, 11]].abs()).all(), "L1 shrinks active coefs toward 0"
print(f"lasso converged in {it} sweeps, b={bL.item():.3f}")

# lam >= lam_max -> all zero ; just below -> exactly one feature enters
yc = yL - yL.mean(); Xc = XL - XL.mean(0)
lam_max = (Xc.T @ yc).abs().max().item() / N
assert (lasso_cd(XL, yL, lam_max * 1.0001)[0] == 0).all()
assert (lasso_cd(XL, yL, lam_max * 0.99)[0] != 0).sum() == 1
# lam -> 0 recovers OLS
w_ols, b_ols = lstsq_fit(XL, yL)
w_l0, b_l0, _ = lasso_cd(XL, yL, 1e-12)
assert_close(w_l0, w_ols, atol=1e-6)
# constant feature is ignored without division by zero
Xk = torch.cat([XL, torch.full((N, 1), 7.0)], 1)
wk, _, _ = lasso_cd(Xk, yL, lam)
assert wk[-1] == 0; assert_close(wk[:-1], wL, atol=1e-8)
# more regularization -> sparser
nnz = [(lasso_cd(XL, yL, l)[0] != 0).sum().item() for l in [0.001, 0.05, 0.5, 2.0]]
assert all(a >= b_ for a, b_ in zip(nnz, nnz[1:])), nnz
print("✅ lasso_cd (KKT verified)")
'''),
    md(r'''
### 1.5 Mini-batch SGD + learning-rate schedule

- Reshuffle every epoch (`torch.randperm` + a fixed `Generator` → reproducible), and keep the last incomplete batch
- **Why decay**: the minibatch gradient is $\nabla L + \xi_t$ with zero-mean noise $\xi_t$ of variance $\approx\sigma^2/B$ ($\sigma^2$ = per-sample gradient variance, $B$ = batch size, samples drawn independently). Even at the optimum (where $\nabla L=0$) each step moves the iterate by $\eta\xi_t$. For a $\mu$-strongly convex quadratic, the contraction $(1-\eta\mu)$ per step balances this injected noise at a stationary mean squared distance $E\|\theta-\theta^\star\|^2 = O\big(\eta\sigma^2/(\mu B)\big)$: with a fixed lr SGD converges only to a "noise ball" of radius $\propto\sqrt{\eta\,\sigma^2/(\mu B)}$. Only lr → 0 gives true convergence; Robbins–Monro conditions $\sum\eta_t=\infty$ (enough total movement to reach the optimum from anywhere) and $\sum\eta_t^2<\infty$ (total injected noise variance is finite)
- Common schedules: constant / step (×0.1 at 50%, 75%) / **cosine**: $\eta_t = \tfrac12\eta_0(1+\cos(\pi t/T))$ / linear **warmup** (stabilizes early training for large batches, Adam, Transformers)

> 🗣️ **How to say it in the interview**: "With a constant learning rate SGD only reaches a noise ball around the optimum whose size scales with the learning rate times gradient noise over batch size. Decaying the rate, here with a cosine schedule after a short warmup, shrinks that ball, so I expect the cosine run to land much closer to the closed-form solution."
'''),
    ex(r'''
def lr_schedule(step, total_steps, lr0, kind="cosine", warmup=0):
    """LR at 0-indexed `step`. First `warmup` steps: linear warmup lr0 * (step + 1) / warmup.
    Then kind: 'constant' -> lr0 ; 'step' -> lr0 * 0.1**(#milestones passed), milestones at 50% and 75%
    of total_steps ; 'cosine' -> 0.5 * lr0 * (1 + cos(pi * t)), t = (step - warmup) / (total_steps - warmup)."""
    # TODO
    raise NotImplementedError


def sgd_linreg(X, y, batch_size=32, epochs=30, lr0=0.1, kind="cosine", warmup=0, seed=0):
    """Mini-batch SGD on 1/(2|B|) ||X_B w + b - y_B||^2 from w=0, b=0. Reshuffle each epoch using a generator
    seeded with `seed` (same seed -> identical result); keep the last partial batch. LR from lr_schedule, per step.
    Returns (w (D,), b 0-dim, epoch_losses: list of full-data losses 1/(2N)||Xw+b-y||^2 after each epoch)."""
    # TODO
    raise NotImplementedError
''', r'''
def lr_schedule(step, total_steps, lr0, kind="cosine", warmup=0):
    """LR at 0-indexed `step`. First `warmup` steps: linear warmup lr0 * (step + 1) / warmup.
    Then kind: 'constant' -> lr0 ; 'step' -> lr0 * 0.1**(#milestones passed), milestones at 50% and 75%
    of total_steps ; 'cosine' -> 0.5 * lr0 * (1 + cos(pi * t)), t = (step - warmup) / (total_steps - warmup)."""
    if step < warmup:
        return lr0 * (step + 1) / warmup
    if kind == "constant":
        return lr0
    if kind == "step":
        return lr0 * 0.1 ** ((step >= 0.5 * total_steps) + (step >= 0.75 * total_steps))
    if kind == "cosine":
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * lr0 * (1.0 + math.cos(math.pi * t))
    raise ValueError(kind)


def sgd_linreg(X, y, batch_size=32, epochs=30, lr0=0.1, kind="cosine", warmup=0, seed=0):
    """Mini-batch SGD on 1/(2|B|) ||X_B w + b - y_B||^2 from w=0, b=0. Reshuffle each epoch using a generator
    seeded with `seed` (same seed -> identical result); keep the last partial batch. LR from lr_schedule, per step.
    Returns (w (D,), b 0-dim, epoch_losses: list of full-data losses 1/(2N)||Xw+b-y||^2 after each epoch)."""
    N, D = X.shape
    gen = torch.Generator().manual_seed(seed)
    total = epochs * math.ceil(N / batch_size)
    w, b = torch.zeros(D, dtype=X.dtype), torch.zeros((), dtype=X.dtype)
    step, hist = 0, []
    for _ in range(epochs):
        perm = torch.randperm(N, generator=gen)
        for s in range(0, N, batch_size):
            idx = perm[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            r = Xb @ w + b - yb
            lr = lr_schedule(step, total, lr0, kind, warmup)
            w = w - lr * (Xb.T @ r) / len(idx)
            b = b - lr * r.mean()
            step += 1
        r = X @ w + b - y
        hist.append(0.5 * (r @ r).item() / N)
    return w, b, hist
'''),
    code(r'''
# schedule values
assert lr_schedule(0, 100, 1.0, "cosine") == 1.0 and abs(lr_schedule(50, 100, 1.0, "cosine") - 0.5) < 1e-12
assert lr_schedule(99, 100, 1.0, "cosine") < 1e-3
assert [lr_schedule(s, 100, 1.0, "step") for s in (0, 49, 50, 74, 75)] == [1.0, 1.0, 0.1, 0.1, 0.1 ** 2]
assert [lr_schedule(s, 100, 1.0, "constant", warmup=4) for s in range(5)] == [0.25, 0.5, 0.75, 1.0, 1.0]
assert lr_schedule(4, 100, 1.0, "cosine", warmup=4) == 1.0

gS = torch.Generator().manual_seed(2)
XS = torch.randn(1000, 5, generator=gS)
yS = XS @ torch.tensor([1.0, -1.0, 2.0, 0.0, 0.5]) - 1.0 + 0.5 * torch.randn(1000, generator=gS)
w_cf, b_cf = lstsq_fit(XS, yS)
w_cos, b_cos, h_cos = sgd_linreg(XS, yS, kind="cosine", warmup=20)
w_con, b_con, h_con = sgd_linreg(XS, yS, kind="constant")
d_cos = (torch.cat([w_cos, b_cos[None]]) - torch.cat([w_cf, b_cf[None]])).norm().item()
d_con = (torch.cat([w_con, b_con[None]]) - torch.cat([w_cf, b_cf[None]])).norm().item()
print(f"dist to closed form: cosine={d_cos:.2e}  constant={d_con:.2e}")
assert d_cos < 0.02, "cosine-decayed SGD should approach the closed form"
assert d_cos < d_con, "decay beats constant LR noise ball"
assert len(h_cos) == 30 and h_cos[-1] < h_cos[0]
# same seed -> identical result
w2, b2, _ = sgd_linreg(XS, yS, kind="cosine", warmup=20)
assert same_values(w2, w_cos)
print("✅ lr_schedule / sgd_linreg")
'''),

    # ================================================================== 2. Gaussian NB
    md(r'''
## 2. Gaussian Naive Bayes (log space)

**Notation.** Classes $c=1,\dots,C$, feature vector $x\in\mathbb R^D$, prior $\pi_c = p(y=c)$, per-class per-feature mean $\mu_{cj}$ and variance $\sigma^2_{cj}$.
**Assumption (the "naive" part):** given the class, features are conditionally independent and Gaussian, $p(x\mid y=c) = \prod_{j=1}^D\mathcal N(x_j;\mu_{cj},\sigma^2_{cj})$.

**Derivation of the log-space posterior.** Bayes' rule: $p(y=c\mid x) = \dfrac{\pi_c\,p(x\mid c)}{\sum_{c'}\pi_{c'}\,p(x\mid c')}$. Take logs; the product over features becomes a sum, and $\log\mathcal N(x;\mu,\sigma^2) = -\frac12\big[\log(2\pi\sigma^2) + (x-\mu)^2/\sigma^2\big]$:
$$\log p(y=c\mid x) = \underbrace{\log\pi_c - \tfrac12\sum_j\Big[\log(2\pi\sigma_{cj}^2) + \tfrac{(x_j-\mu_{cj})^2}{\sigma_{cj}^2}\Big]}_{\text{joint log-likelihood } J_c(x)=\log p(x,\,y=c)} - \underbrace{\operatorname{logsumexp}_{c'} J_{c'}(x)}_{\log p(x)}.$$
The denominator is $\log\sum_{c'}e^{J_{c'}}$, computed with the max-shift of log-sum-exp; the posterior is therefore exactly `log_softmax(J, dim=1)`, and the prediction is $\arg\max_c J_c(x)$ (the normaliser does not depend on $c$).

**Why the fit is per-class sample statistics.** Maximum likelihood of $\sum_i\log p(x_i, y_i)$ separates into independent terms: the prior term gives $\pi_c = N_c/N$ (multinomial MLE), and each $(c,j)$ Gaussian is fitted on the $N_c$ values of feature $j$ in class $c$ alone, giving the sample mean and the **biased** ($1/N_c$) variance.

- **Fit**: $\pi_c = N_c/N$, $\mu_{cj}$ = within-class mean, $\sigma^2_{cj}$ = within-class **biased** variance (MLE, `ddof=0`)
- **Variance floor** (sklearn `var_smoothing`): $\sigma^2_{cj} \mathrel{+}= \epsilon$, $\epsilon = 10^{-9}\cdot\max_j \operatorname{Var}(X_{:,j})$ — a relative scale, preventing division by 0 when a feature is constant within a class
- **Stay in log space throughout**: multiplying $D$ likelihoods underflows (e.g. $D=1000$ densities of $\approx0.1$ give $10^{-1000}$, below the float64 minimum $\approx10^{-308}$); `predict_proba` normalizes with `logsumexp` (the $J_c$ of an outlier can be $-10^6$, and a direct `exp` gives 0/0 = NaN, while subtracting $\max_c J_c$ first makes the largest term $e^0=1$)
- **Complexity**: fit $O(ND)$, predict $O(CD)$ per sample, memory $O(CD)$
- Compute the variance with the centered formula $\frac1{N_c}\sum(x-\mu)^2$, not $E[x^2]-\mu^2$ (cancellation)
- **Edge cases**: constant feature (identical across all classes → every class gets the same contribution, which cancels after normalization); **unseen class** (`n_classes` is specified but the class is absent from the training set → prior = 0 → $\log\pi = -\infty$ → the probability is exactly 0, and must not produce NaN)

> 🗣️ **How to say it in the interview**: "I'll keep everything in log space: log prior plus a sum of Gaussian log densities gives a C-column joint log-likelihood, and I normalize with logsumexp so far-away points don't produce zero over zero. Variances get a floor proportional to the largest feature variance, like sklearn's var_smoothing, so a feature that is constant within a class doesn't divide by zero."
'''),
    ex(r'''
class GaussianNB:
    """Gaussian Naive Bayes. fit(X (N, D) float, y (N,) long in [0, C), n_classes=None -> C = y.max()+1).
    Classes absent from y get prior 0 (probability exactly 0, no NaN); give them dummy mean 0 / var 1.
    Attributes after fit: theta (C, D) means, var (C, D) biased variances + epsilon,
    epsilon = var_smoothing * max_j Var(X[:, j]) (floored at the smallest positive float), log_prior (C,).
    predict_log_proba / predict_proba: (M, C); predict: (M,) long."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y, n_classes=None):
        # TODO
        raise NotImplementedError

    def joint_log_likelihood(self, X):
        # TODO: (M, C) = log prior + sum_j log N(x_j; mu_cj, var_cj)
        raise NotImplementedError

    def predict_log_proba(self, X):
        # TODO: normalize with logsumexp
        raise NotImplementedError

    def predict_proba(self, X):
        return self.predict_log_proba(X).exp()

    def predict(self, X):
        return self.joint_log_likelihood(X).argmax(1)
''', r'''
class GaussianNB:
    """Gaussian Naive Bayes. fit(X (N, D) float, y (N,) long in [0, C), n_classes=None -> C = y.max()+1).
    Classes absent from y get prior 0 (probability exactly 0, no NaN); give them dummy mean 0 / var 1.
    Attributes after fit: theta (C, D) means, var (C, D) biased variances + epsilon,
    epsilon = var_smoothing * max_j Var(X[:, j]) (floored at the smallest positive float), log_prior (C,).
    predict_log_proba / predict_proba: (M, C); predict: (M,) long."""

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing

    def fit(self, X, y, n_classes=None):
        C = int(y.max()) + 1 if n_classes is None else n_classes
        onehot = F.one_hot(y, C).to(X.dtype)                    # (N, C)
        counts = onehot.sum(0)                                   # (C,)
        safe = counts.clamp_min(1.0)[:, None]
        self.theta = onehot.T @ X / safe                         # (C, D)
        diff = X - self.theta[y]                                 # centered -> no cancellation
        var = onehot.T @ (diff * diff) / safe                    # biased (MLE) variance
        self.epsilon = max(self.var_smoothing * X.var(0, unbiased=False).max().item(), torch.finfo(X.dtype).tiny)
        empty = counts == 0
        var[empty] = 1.0                                         # dummy for unseen classes
        self.var = var + self.epsilon
        self.log_prior = torch.log(counts / counts.sum())        # log(0) = -inf for unseen class
        return self

    def joint_log_likelihood(self, X):
        diff = X[:, None, :] - self.theta[None]                  # (M, C, D)
        ll = -0.5 * (torch.log(2 * math.pi * self.var)[None] + diff ** 2 / self.var[None]).sum(-1)
        return self.log_prior[None] + ll                         # (M, C)

    def predict_log_proba(self, X):
        jll = self.joint_log_likelihood(X)
        return jll - torch.logsumexp(jll, dim=1, keepdim=True)

    def predict_proba(self, X):
        return self.predict_log_proba(X).exp()

    def predict(self, X):
        return self.joint_log_likelihood(X).argmax(1)
'''),
    code(r'''
from scipy.stats import norm
from scipy.special import logsumexp as sp_logsumexp

gN = torch.Generator().manual_seed(3)
C, D, n_per = 3, 4, 60
means = torch.tensor([[0., 0., 0., 0.], [2., -1., 0., 1.], [-2., 1., 1., -1.]])
Xg = torch.cat([means[c] + torch.randn(n_per + 10 * c, D, generator=gN) * (0.5 + 0.3 * c) for c in range(C)])
yg = torch.cat([torch.full((n_per + 10 * c,), c) for c in range(C)])
nb = GaussianNB().fit(Xg, yg)

# fitted parameters vs a numpy per-class loop
Xn, yn = Xg.numpy(), yg.numpy()
eps = 1e-9 * Xn.var(0).max()
for c in range(C):
    assert_close(nb.theta[c], Xn[yn == c].mean(0))
    assert_close(nb.var[c], Xn[yn == c].var(0) + eps)
assert_close(torch.as_tensor(nb.log_prior).exp(), np.bincount(yn) / len(yn))

# posterior vs direct scipy.stats.norm computation
Xq = torch.randn(25, D, generator=gN) * 2
ref = np.zeros((25, C))
for i in range(25):
    for c in range(C):
        ref[i, c] = float(nb.log_prior[c]) + norm.logpdf(Xq[i].numpy(), loc=nb.theta[c].numpy(), scale=np.sqrt(nb.var[c].numpy())).sum()
ref = ref - sp_logsumexp(ref, axis=1, keepdims=True)
assert_close(nb.predict_log_proba(Xq), ref, atol=1e-10)   # vs scipy
acc = (torch.as_tensor(nb.predict(Xg)) == yg).double().mean().item()
assert acc > 0.85, acc

# far-away point: naive exp(jll) underflows to 0/0, logsumexp does not
far = torch.full((1, D), 1e3)
assert torch.exp(nb.joint_log_likelihood(far)).sum() == 0, "naive normalization would be 0/0"
p = nb.predict_proba(far)
assert torch.isfinite(p).all() and abs(float(p.sum()) - 1) < 1e-12

# zero-variance feature: a constant column must not change the posterior (and no NaN)
Xconst = torch.cat([torch.full((len(yg), 1), 3.0), Xg], 1)
nb_c = GaussianNB().fit(Xconst, yg)
assert_close(nb_c.predict_proba(torch.cat([torch.full((25, 1), 3.0), Xq], 1)), nb.predict_proba(Xq), atol=1e-12)
# feature constant inside ONE class only -> var = epsilon, still finite
Xw = Xg.clone(); Xw[yg == 0, 0] = 0.0
pw = GaussianNB().fit(Xw, yg).predict_proba(Xq)
assert torch.isfinite(pw).all(); assert_close(pw.sum(1), torch.ones(25))

# unseen class: n_classes=4 but no label 3 -> probability exactly 0, rows sum to 1
nb4 = GaussianNB().fit(Xg, yg, n_classes=4)
p4 = nb4.predict_proba(Xq)
assert tuple(p4.shape) == (25, 4) and (p4[:, 3] == 0).all(); assert_close(p4.sum(1), torch.ones(25))
assert_close(p4[:, :3], nb.predict_proba(Xq))
print("✅ GaussianNB (matches scipy.stats.norm)")
'''),

    # ================================================================== 3. Multinomial NB
    md(r'''
## 3. Multinomial Naive Bayes + Laplace smoothing (short)

A classic for text classification: $x\in\mathbb N^V$ are word counts.
$$\log p(x\mid c) = \sum_v x_v \log\theta_{cv} + \text{const},\qquad \theta_{cv} = \frac{N_{cv} + \alpha}{\sum_{v'} N_{cv'} + \alpha V}.$$

Here $N_{cv}$ = total count of word $v$ over the training documents of class $c$, $V$ = vocabulary size, $\alpha\ge0$ the smoothing constant. The model: a document of class $c$ is a sequence of independent draws from a categorical distribution $\theta_c$ over the vocabulary, so $p(x\mid c) = \frac{(\sum_v x_v)!}{\prod_v x_v!}\prod_v\theta_{cv}^{x_v}$; the multinomial coefficient is the same for every class, which is the "const". With $\alpha=0$, $\theta_{cv}$ is the MLE (relative frequency); with $\alpha>0$ it is the posterior mean under a symmetric Dirichlet($\alpha$) prior (equivalently: pretend every word was seen $\alpha$ extra times in every class).

- **Laplace (add-one, $\alpha=1$) smoothing**: if a word never appears in a class's training set → $\theta_{cv}=0$ → $\log 0 = -\infty$ → a single word vetoes the whole class (the zero-frequency problem); with $\alpha=0$ you also get `0 * (-inf) = NaN` (the terms with $x_v=0$ in the matrix product!)
- Prediction is just one matmul: $J = X\,\log\Theta^\top + \log\pi$, $(M,V)\times(V,C)$

> 🗣️ **How to say it in the interview**: "Multinomial naive Bayes is linear in log space: the joint log-likelihood is the count matrix times the log word-probability matrix plus the log prior. I add alpha to every count so an unseen word doesn't zero out a class, and so zero counts never multiply a negative infinity."
'''),
    ex(r'''
class MultinomialNB:
    """fit(X (N, V) nonnegative counts, y (N,) long, n_classes=None). Laplace/Lidstone smoothing alpha.
    feature_log_prob (C, V) = log((N_cv + alpha) / (sum_v N_cv + alpha V)); class_log_prior (C,) empirical.
    predict_log_proba: (M, C) normalized with logsumexp; predict: (M,)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y, n_classes=None):
        # TODO
        raise NotImplementedError

    def predict_log_proba(self, X):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        return self.predict_log_proba(X).argmax(1)
''', r'''
class MultinomialNB:
    """fit(X (N, V) nonnegative counts, y (N,) long, n_classes=None). Laplace/Lidstone smoothing alpha.
    feature_log_prob (C, V) = log((N_cv + alpha) / (sum_v N_cv + alpha V)); class_log_prior (C,) empirical.
    predict_log_proba: (M, C) normalized with logsumexp; predict: (M,)."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y, n_classes=None):
        C = int(y.max()) + 1 if n_classes is None else n_classes
        onehot = F.one_hot(y, C).to(X.dtype)
        smoothed = onehot.T @ X + self.alpha                     # (C, V)
        self.feature_log_prob = torch.log(smoothed) - torch.log(smoothed.sum(1, keepdim=True))
        counts = onehot.sum(0)
        self.class_log_prior = torch.log(counts) - torch.log(counts.sum())
        return self

    def predict_log_proba(self, X):
        jll = X @ self.feature_log_prob.T + self.class_log_prior
        return jll - torch.logsumexp(jll, dim=1, keepdim=True)

    def predict(self, X):
        return self.predict_log_proba(X).argmax(1)
'''),
    code(r'''
# hand-computed toy: vocab of 3 words
Xm = torch.tensor([[2., 1., 0.], [1., 0., 0.], [0., 1., 2.]])
ym = torch.tensor([0, 0, 1])
mnb = MultinomialNB(alpha=1.0).fit(Xm, ym)
assert_close(mnb.feature_log_prob.exp(), torch.tensor([[4 / 7, 2 / 7, 1 / 7], [1 / 6, 2 / 6, 3 / 6]]))
x_new = torch.tensor([[1., 0., 1.]])        # contains word 2, never seen in class 0
j0 = math.log(2 / 3) + math.log(4 / 7) + math.log(1 / 7)
j1 = math.log(1 / 3) + math.log(1 / 6) + math.log(3 / 6)
p_ref = torch.tensor([math.exp(j0), math.exp(j1)]); p_ref /= p_ref.sum()
assert_close(mnb.predict_log_proba(x_new).exp()[0], p_ref)
assert (mnb.predict_log_proba(x_new).exp() > 0).all(), "smoothing keeps both classes alive"
assert_close(mnb.feature_log_prob.exp().sum(1), torch.ones(2))
# demo (not asserted): with alpha = 0 an unseen word gives -inf log-probs, and a naive matmul turns 0 * (-inf) into NaN
with torch.no_grad():
    bad = MultinomialNB(alpha=0.0).fit(Xm, ym).predict_log_proba(torch.tensor([[0., 1., 1.]]))
print("alpha=0 posterior:", bad.tolist())
print("✅ MultinomialNB")
'''),

    # ================================================================== 4. Decision tree
    md(r'''
## 4. Decision trees (CART)

### 4.1 Best split: sort + cumulative class counts, $O(n\log n)$ per feature

**Notation.** A node holds $n$ samples with class proportions $p = (p_1,\dots,p_C)$, $p_c = n_c/n$. A split "$x_j\le t$" sends $n_L$ samples left and $n_R = n-n_L$ right.

Impurity: $\text{Gini}(p) = 1-\sum_c p_c^2$, $\text{Entropy}(p) = -\sum_c p_c\log p_c$ ($0\log 0=0$ by continuity, use `scipy.special.xlogy`).
- **Interpretation of Gini**: draw two labels independently from $p$; $\sum_c p_c^2$ is the probability they agree, so Gini $=\sum_c p_c(1-p_c)$ is the probability that a random label drawn from the node's distribution misclassifies a random sample of the node. Entropy is the expected code length (in nats) of a label.
- **Common properties**: both are 0 iff the node is pure, both are maximal at the uniform distribution ($1-1/C$ and $\log C$), and both are strictly **concave** in $p$. Concavity is what makes splitting never increase impurity: the parent distribution is the mixture $p = \frac{n_L}{n}p_L + \frac{n_R}{n}p_R$, so by Jensen $I(p)\ge\frac{n_L}{n}I(p_L)+\frac{n_R}{n}I(p_R)$.

Cost of the split $x\le t$ = weighted child impurity: $\frac{n_L I(L) + n_R I(R)}{n}$. The gain $I(\text{parent}) - \frac{n_L I(L) + n_R I(R)}{n}\ge0$ differs from it only by the parent term, which is the same for every candidate split of this node, so minimizing the cost ⇔ maximizing the gain (information gain, for entropy).

**Why only $n-1$ thresholds per feature need checking.** The partition induced by $x_j\le t$ only changes when $t$ crosses an observed value. After sorting the values $x_{(1)}\le\dots\le x_{(n)}$, every distinct partition is "the first $i$ sorted samples go left" for some $i\in\{1,\dots,n-1\}$ with $x_{(i)}<x_{(i+1)}$; any $t\in[x_{(i)},x_{(i+1)})$ realises it, and the midpoint is the conventional choice.

**Vectorization**:
1. `order = argsort(x)`, giving `xs, ys`
2. `left = cumsum(onehot(ys))[:-1]` → row $i$ = class counts of the first $i+1$ samples (all $n-1$ split positions computed at once); `right = total - left`
3. Compute the impurity of all split positions in one shot
4. **Only allow splits between adjacent distinct values**: `valid = xs[1:] > xs[:-1]` (identical values cannot be separated); the threshold is the midpoint

**Complexity argument.** Moving from split position $i$ to $i+1$ moves exactly one sample from right to left, so the class counts change by $\pm1$ in one class: the left counts are a prefix sum of the one-hot labels, and each position's impurity is then $O(C)$. Total per feature: sorting $O(n\log n)$ + prefix sums and impurities $O(nC)$. The naive version recounts both children for every threshold: $O(n)$ per threshold × $n-1$ thresholds = $O(n^2)$. Per node with $D$ candidate features: $O(D(n\log n + nC))$. (The comparison-sort lower bound means $O(n\log n)$ cannot be beaten without pre-sorting or histogram binning, which is what LightGBM/XGBoost-hist do: $O(n + \text{bins}\cdot C)$.)

> 🗣️ **How to say it in the interview**: "For one feature I sort once, then a cumulative sum of one-hot labels gives the left-child class counts for every split position at once; the right counts are total minus left. That makes the split search O(n log n) instead of O(n squared). I mask out positions between equal values, since identical feature values can't be separated."
'''),
    ex(r'''
def best_split_cls(x, y, n_classes, criterion="gini"):
    """Best threshold for ONE feature (numpy). x: (n,) float, y: (n,) int in [0, n_classes).
    Minimize weighted child impurity (n_L * I(L) + n_R * I(R)) / n, L = {x <= t}, R = {x > t}.
    criterion: 'gini' | 'entropy' (natural log). Thresholds = midpoints between distinct consecutive sorted
    values. Vectorized: argsort + cumulative one-hot counts. Ties -> smallest threshold.
    Returns (threshold: float, impurity: float), or (None, inf) if no valid split (n < 2 or x constant)."""
    # TODO
    raise NotImplementedError
''', r'''
def best_split_cls(x, y, n_classes, criterion="gini"):
    """Best threshold for ONE feature (numpy). x: (n,) float, y: (n,) int in [0, n_classes).
    Minimize weighted child impurity (n_L * I(L) + n_R * I(R)) / n, L = {x <= t}, R = {x > t}.
    criterion: 'gini' | 'entropy' (natural log). Thresholds = midpoints between distinct consecutive sorted
    values. Vectorized: argsort + cumulative one-hot counts. Ties -> smallest threshold.
    Returns (threshold: float, impurity: float), or (None, inf) if no valid split (n < 2 or x constant)."""
    n = len(x)
    if n < 2:
        return None, math.inf
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    onehot = np.eye(n_classes)[ys]                       # (n, C)
    cum = np.cumsum(onehot, axis=0)
    left = cum[:-1]                                      # (n-1, C): counts of first i+1 samples
    right = cum[-1] - left
    nL = np.arange(1, n, dtype=float)[:, None]
    nR = n - nL
    pL, pR = left / nL, right / nR
    if criterion == "gini":
        iL, iR = 1.0 - (pL ** 2).sum(1), 1.0 - (pR ** 2).sum(1)
    elif criterion == "entropy":
        iL, iR = -xlogy(pL, pL).sum(1), -xlogy(pR, pR).sum(1)
    else:
        raise ValueError(criterion)
    imp = (nL[:, 0] * iL + nR[:, 0] * iR) / n
    valid = xs[1:] > xs[:-1]
    if not valid.any():
        return None, math.inf
    imp = np.where(valid, imp, np.inf)
    i = int(np.argmin(imp))
    return float(0.5 * (xs[i] + xs[i + 1])), float(imp[i])
'''),
    code(r'''
def _imp_np(y, C, criterion):
    p = np.bincount(y, minlength=C) / len(y)
    return 1 - (p ** 2).sum() if criterion == "gini" else -xlogy(p, p).sum()

def split_cost(x, y, C, t, criterion):
    m = x <= t
    return (m.sum() * _imp_np(y[m], C, criterion) + (~m).sum() * _imp_np(y[~m], C, criterion)) / len(y)

def brute_split_cls(x, y, C, criterion):
    best_imp, best_t = math.inf, None
    vals = np.unique(x)
    for a, b_ in zip(vals[:-1], vals[1:]):
        t = 0.5 * (a + b_)
        c = split_cost(x, y, C, t, criterion)
        if c < best_imp:
            best_imp, best_t = c, t
    return best_t, best_imp

rng = np.random.default_rng(0)
for trial in range(30):
    n = int(rng.integers(2, 60)); C = int(rng.integers(2, 5))
    x = rng.integers(0, 8, n).astype(float) if trial % 2 else rng.normal(size=n)   # many duplicates half the time
    y_ = rng.integers(0, C, n)
    for crit in ("gini", "entropy"):
        t, imp = best_split_cls(x, y_, C, crit)
        tb, impb = brute_split_cls(x, y_, C, crit)
        if tb is None:
            assert t is None and imp == math.inf
        else:
            assert abs(imp - impb) < 1e-12, (trial, crit)
            assert abs(split_cost(x, y_, C, t, crit) - impb) < 1e-12   # returned t achieves the optimum
# edge cases
assert best_split_cls(np.ones(5), np.array([0, 1, 0, 1, 1]), 2) == (None, math.inf)
assert best_split_cls(np.array([1.0]), np.array([0]), 2) == (None, math.inf)
t, imp = best_split_cls(np.array([1., 2., 3., 10., 11.]), np.array([0, 0, 0, 1, 1]), 2)
assert t == 6.5 and imp == 0.0
print("✅ best_split_cls (matches brute force)")
'''),
    md(r'''
### 4.2 Recursive tree building: max_depth / min_samples_split / predict

Stopping conditions (→ leaf, storing the class distribution `proba`): `max_depth` reached; sample count `< min_samples_split`; node already pure; no valid split (all features are constant).

**Beware XOR**: at the root, the Gini gain of any axis-aligned split is approximately 0. If you require "split only if gain > 0", the tree cannot grow at all on XOR — a blind spot of greedy methods. CART (sklearn's default `min_impurity_decrease=0`) accepts the best split whenever the node is impure, so it can fit XOR when deep enough.

- `max_features`: randomly choose a subset of features at each node (preparation for random forest)
- Predict: do not recurse per sample; route the **index set** to the left/right subtrees together with a mask (one vectorized comparison per level)

> 🗣️ **How to say it in the interview**: "The tree builder is a straightforward recursion: check the stopping rules, search the best split over the candidate features, partition with a boolean mask and recurse. I don't require strictly positive gain, because on XOR-like data the first split has essentially zero gain but enables perfect splits one level down."
'''),
    ex(r'''
class DecisionTreeClassifier:
    """CART classifier on numpy arrays. fit(X (N, D), y (N,) int, n_classes=None).
    The fitted tree is stored in self.root as nested dicts:
    leaf -> {"leaf": True, "proba": (C,) class frequencies};
    internal -> {"leaf": False, "feature": int, "threshold": float, "left": node, "right": node} (left: x <= t).
    Stop (make leaf) if depth == max_depth, n < min_samples_split, node pure, or no valid split.
    max_features=None -> all features; int k -> consider only k randomly chosen features (without replacement) at each node, drawn from a generator seeded with `seed`.
    predict_proba(X) -> (M, C); predict(X) -> (M,) argmax."""

    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini", max_features=None, seed=0):
        self.max_depth, self.min_samples_split = max_depth, min_samples_split
        self.criterion, self.max_features, self.seed = criterion, max_features, seed

    def fit(self, X, y, n_classes=None):
        # TODO
        raise NotImplementedError

    def predict_proba(self, X):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
''', r'''
class DecisionTreeClassifier:
    """CART classifier on numpy arrays. fit(X (N, D), y (N,) int, n_classes=None).
    The fitted tree is stored in self.root as nested dicts:
    leaf -> {"leaf": True, "proba": (C,) class frequencies};
    internal -> {"leaf": False, "feature": int, "threshold": float, "left": node, "right": node} (left: x <= t).
    Stop (make leaf) if depth == max_depth, n < min_samples_split, node pure, or no valid split.
    max_features=None -> all features; int k -> consider only k randomly chosen features (without replacement) at each node, drawn from a generator seeded with `seed`.
    predict_proba(X) -> (M, C); predict(X) -> (M,) argmax."""

    def __init__(self, max_depth=None, min_samples_split=2, criterion="gini", max_features=None, seed=0):
        self.max_depth, self.min_samples_split = max_depth, min_samples_split
        self.criterion, self.max_features, self.seed = criterion, max_features, seed

    def fit(self, X, y, n_classes=None):
        self.C = int(y.max()) + 1 if n_classes is None else n_classes
        self.rng = np.random.default_rng(self.seed)
        self.root = self._build(X, y, 0)
        return self

    def _leaf(self, y):
        counts = np.bincount(y, minlength=self.C).astype(float)
        return {"leaf": True, "proba": counts / counts.sum()}

    def _build(self, X, y, depth):
        if ((self.max_depth is not None and depth >= self.max_depth)
                or len(y) < self.min_samples_split or np.all(y == y[0])):
            return self._leaf(y)
        D = X.shape[1]
        feats = range(D) if self.max_features is None else self.rng.choice(D, self.max_features, replace=False)
        best_imp, best_f, best_t = math.inf, None, None
        for f in feats:
            t, imp = best_split_cls(X[:, f], y, self.C, self.criterion)
            if t is not None and imp < best_imp:
                best_imp, best_f, best_t = imp, int(f), t
        if best_f is None:
            return self._leaf(y)
        m = X[:, best_f] <= best_t
        return {"leaf": False, "feature": best_f, "threshold": best_t,
                "left": self._build(X[m], y[m], depth + 1), "right": self._build(X[~m], y[~m], depth + 1)}

    def _route(self, node, X, idx, out):
        if node["leaf"]:
            out[idx] = node["proba"]
            return
        m = X[idx, node["feature"]] <= node["threshold"]
        self._route(node["left"], X, idx[m], out)
        self._route(node["right"], X, idx[~m], out)

    def predict_proba(self, X):
        out = np.empty((len(X), self.C))
        self._route(self.root, X, np.arange(len(X)), out)
        return out

    def predict(self, X):
        return self.predict_proba(X).argmax(1)
'''),
    code(r'''
def tree_depth(node):
    return 0 if node["leaf"] else 1 + max(tree_depth(node["left"]), tree_depth(node["right"]))

rng = np.random.default_rng(1)
Xx = rng.uniform(-1, 1, (400, 2)); yx = ((Xx[:, 0] > 0) ^ (Xx[:, 1] > 0)).astype(int)
Xt = rng.uniform(-1, 1, (2000, 2)); yt = ((Xt[:, 0] > 0) ^ (Xt[:, 1] > 0)).astype(int)
for crit in ("gini", "entropy"):
    deep = DecisionTreeClassifier(criterion=crit).fit(Xx, yx)
    assert (deep.predict(Xx) == yx).all(), "unlimited depth must fit XOR training set perfectly"
    test_acc = (deep.predict(Xt) == yt).mean()
    assert test_acc > 0.93, (crit, test_acc)
stump = DecisionTreeClassifier(max_depth=1).fit(Xx, yx)
assert tree_depth(stump.root) == 1 and (stump.predict(Xt) == yt).mean() < 0.7, "a stump cannot do XOR"
# the stump's split is the global best split over features
imps = [brute_split_cls(Xx[:, f], yx, 2, "gini")[1] for f in range(2)]
assert imps[stump.root["feature"]] <= min(imps) + 1e-12
# max_features=1: only one randomly chosen feature is considered per node -> the root feature varies with the seed,
# yet an unlimited-depth tree still fits the training set
roots = set()
for sd in range(20):
    tr_ = DecisionTreeClassifier(max_features=1, seed=sd).fit(Xx, yx)
    roots.add(tr_.root["feature"])
    assert (tr_.predict(Xx) == yx).all()
assert roots == {0, 1}, roots
# probabilities valid; max_depth respected
P = deep.predict_proba(Xt)
assert P.shape == (2000, 2); assert_close(P.sum(1), np.ones(2000))
assert tree_depth(DecisionTreeClassifier(max_depth=3).fit(Xx, yx).root) <= 3
# min_samples_split > N -> single leaf predicting class frequencies
leaf = DecisionTreeClassifier(min_samples_split=1000).fit(Xx, yx)
assert leaf.root["leaf"]; assert_close(leaf.root["proba"], np.bincount(yx) / len(yx))
# duplicated points with conflicting labels -> no valid split -> leaf, no crash
dup = DecisionTreeClassifier().fit(np.zeros((4, 2)), np.array([0, 1, 1, 1]))
assert dup.root["leaf"]; assert_close(dup.root["proba"], [0.25, 0.75])
print(f"✅ DecisionTreeClassifier (XOR depth={tree_depth(deep.root)}, test acc={test_acc:.3f})")
'''),
    md(r'''
### 4.3 Regression tree: MSE split (variance reduction)

$\text{SSE}(S) = \sum_{i\in S}(y_i-\bar y_S)^2 = \sum y_i^2 - (\sum y_i)^2/|S|$. (Derivation: expand $\sum(y_i-\bar y)^2 = \sum y_i^2 - 2\bar y\sum y_i + |S|\bar y^2$ and use $\sum y_i = |S|\bar y$.) So the SSE of a set depends only on the three numbers $(|S|, \sum y, \sum y^2)$, and prefix sums of $y$ and $y^2$ over the sorted order give $\text{SSE}_L + \text{SSE}_R$ for all split positions in $O(n)$ after the sort. Minimizing it ⇔ maximizing the variance reduction $\text{SSE}(\text{parent}) - \text{SSE}_L - \text{SSE}_R$, because the parent term is fixed.

**Why the leaf value is the mean.** For a leaf predicting the constant $v$, $\sum_{i\in S}(y_i - v)^2$ has derivative $-2\sum(y_i-v)$, zero at $v = \bar y_S$. Hence SSE is exactly the training loss of a leaf after its optimal prediction, and the split criterion is "the split that most reduces squared training loss".

- **Numerics**: $\sum y^2 - (\sum y)^2/n$ suffers catastrophic cancellation (when the mean of $y$ is large and the variance is small) → subtract the node mean first and then do the cumsum
- `min_samples_leaf`: only allow positions where $n_L, n_R \ge m$
- Leaf value = mean (the optimal constant for squared loss)

> 🗣️ **How to say it in the interview**: "Same sort-then-prefix-sum trick, but with running sums of y and y squared, so every candidate split's SSE is O(1). I center y first because the sum-of-squares-minus-square-of-sum formula cancels catastrophically when the mean is large relative to the spread."
'''),
    ex(r'''
def best_split_reg(x, y, min_samples_leaf=1):
    """Best threshold for ONE feature minimizing SSE_L + SSE_R (numpy). x, y: (n,) float.
    Prefix sums of CENTERED y and y^2. Midpoint thresholds between distinct consecutive sorted values,
    both children must have >= min_samples_leaf samples. Ties -> smallest threshold.
    Returns (threshold, sse) or (None, inf)."""
    # TODO
    raise NotImplementedError


class RegressionTree:
    """CART regression tree (numpy). Leaf value = mean of y. Stop if depth == max_depth,
    n < 2 * min_samples_leaf, y constant, or no valid split. The tree is stored in self.root as nested dicts like
    the classifier, but leaves store {"leaf": True, "value": float}. fit(X (N, D), y (N,)) -> self; predict(X) -> (M,)."""

    def __init__(self, max_depth=3, min_samples_leaf=1):
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf

    def fit(self, X, y):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError
''', r'''
def best_split_reg(x, y, min_samples_leaf=1):
    """Best threshold for ONE feature minimizing SSE_L + SSE_R (numpy). x, y: (n,) float.
    Prefix sums of CENTERED y and y^2. Midpoint thresholds between distinct consecutive sorted values,
    both children must have >= min_samples_leaf samples. Ties -> smallest threshold.
    Returns (threshold, sse) or (None, inf)."""
    n = len(x)
    m = min_samples_leaf
    if n < max(2, 2 * m):
        return None, math.inf
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order] - y.mean()
    cs, cs2 = np.cumsum(ys), np.cumsum(ys * ys)
    nL = np.arange(1, n, dtype=float)
    sL, s2L = cs[:-1], cs2[:-1]
    sR, s2R = cs[-1] - sL, cs2[-1] - s2L
    sse = (s2L - sL ** 2 / nL) + (s2R - sR ** 2 / (n - nL))
    valid = (xs[1:] > xs[:-1]) & (nL >= m) & (n - nL >= m)
    if not valid.any():
        return None, math.inf
    sse = np.where(valid, sse, np.inf)
    i = int(np.argmin(sse))
    return float(0.5 * (xs[i] + xs[i + 1])), float(sse[i])


class RegressionTree:
    """CART regression tree (numpy). Leaf value = mean of y. Stop if depth == max_depth,
    n < 2 * min_samples_leaf, y constant, or no valid split. The tree is stored in self.root as nested dicts like
    the classifier, but leaves store {"leaf": True, "value": float}. fit(X (N, D), y (N,)) -> self; predict(X) -> (M,)."""

    def __init__(self, max_depth=3, min_samples_leaf=1):
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf

    def fit(self, X, y):
        self.root = self._build(X, y, 0)
        return self

    def _build(self, X, y, depth):
        leaf = {"leaf": True, "value": float(y.mean())}
        if (self.max_depth is not None and depth >= self.max_depth) or len(y) < 2 * self.min_samples_leaf \
                or np.ptp(y) == 0:
            return leaf
        best_sse, best_f, best_t = math.inf, None, None
        for f in range(X.shape[1]):
            t, sse = best_split_reg(X[:, f], y, self.min_samples_leaf)
            if t is not None and sse < best_sse:
                best_sse, best_f, best_t = sse, f, t
        if best_f is None:
            return leaf
        m = X[:, best_f] <= best_t
        return {"leaf": False, "feature": best_f, "threshold": best_t,
                "left": self._build(X[m], y[m], depth + 1), "right": self._build(X[~m], y[~m], depth + 1)}

    def _route(self, node, X, idx, out):
        if node["leaf"]:
            out[idx] = node["value"]
            return
        m = X[idx, node["feature"]] <= node["threshold"]
        self._route(node["left"], X, idx[m], out)
        self._route(node["right"], X, idx[~m], out)

    def predict(self, X):
        out = np.empty(len(X))
        self._route(self.root, X, np.arange(len(X)), out)
        return out
'''),
    code(r'''
def brute_split_reg(x, y, m=1):
    best, bt = math.inf, None
    vals = np.unique(x)
    for a, b_ in zip(vals[:-1], vals[1:]):
        t = 0.5 * (a + b_); L = x <= t
        if L.sum() < m or (~L).sum() < m:
            continue
        sse = ((y[L] - y[L].mean()) ** 2).sum() + ((y[~L] - y[~L].mean()) ** 2).sum()
        if sse < best:
            best, bt = sse, t
    return bt, best

rng = np.random.default_rng(2)
for trial in range(30):
    n = int(rng.integers(2, 50)); m = int(rng.integers(1, 4))
    x = rng.integers(0, 10, n).astype(float) if trial % 2 else rng.normal(size=n)
    yv = rng.normal(size=n) * 3 + 1e6           # large mean, small spread: an uncentered sum-of-squares formula loses all digits
    t, sse = best_split_reg(x, yv, m); tb, sseb = brute_split_reg(x, yv, m)
    if tb is None:
        assert t is None
    else:
        assert abs(sse - sseb) < 1e-8 * max(1.0, sseb), (trial, sse, sseb)

# regression trees fit piecewise-constant targets exactly
xr = np.linspace(0, 1, 200)[:, None]
step = np.where(xr[:, 0] < 0.3, 1.0, np.where(xr[:, 0] < 0.55, -2.0, np.where(xr[:, 0] < 0.8, 4.0, 0.5)))
assert_close(RegressionTree(max_depth=2).fit(xr, step).predict(xr), step)
assert not is_close(RegressionTree(max_depth=1).fit(xr, step).predict(xr), step)
# training SSE non-increasing in depth; min_samples_leaf respected
yn = np.sin(6 * xr[:, 0]) + 0.1 * rng.normal(size=200)
sses = [((RegressionTree(max_depth=d).fit(xr, yn).predict(xr) - yn) ** 2).sum() for d in range(0, 7)]
assert all(a >= b_ - 1e-9 for a, b_ in zip(sses, sses[1:]))
pred = np.asarray(RegressionTree(max_depth=None, min_samples_leaf=10).fit(xr, yn).predict(xr))
assert np.unique(pred, return_counts=True)[1].min() >= 10
print("✅ best_split_reg / RegressionTree")
'''),

    # ================================================================== 5. Random forest
    md(r'''
## 5. Random Forest: bootstrap + feature subsampling + voting + OOB

- **Bagging**: each tree is trained on a bootstrap sample ($N$ draws with replacement). A single deep tree has low bias / high variance; averaging reduces the variance but leaves the bias unchanged (the average of identically distributed predictors has the same expectation as one of them).
- **Variance of an average of correlated predictors.** Fix an input $x$ and let $T_1,\dots,T_B$ be the predictions of $B$ trees. Assume (randomness over the bootstrap samples and feature draws) each $T_b$ has variance $\sigma^2$ and every pair has correlation $\rho$, i.e. covariance $\rho\sigma^2$. Then
$$\mathrm{Var}\Big(\frac1B\sum_b T_b\Big) = \frac{1}{B^2}\Big(\sum_b\mathrm{Var}(T_b) + \sum_{b\ne b'}\mathrm{Cov}(T_b,T_{b'})\Big) = \frac{1}{B^2}\big(B\sigma^2 + B(B-1)\rho\sigma^2\big) = \rho\sigma^2 + \frac{1-\rho}{B}\sigma^2 .$$
  As $B\to\infty$ the second term vanishes but the first does not: **adding trees can only remove the $(1-\rho)\sigma^2/B$ part**, so the achievable variance is limited by the correlation $\rho$ (and more trees never hurt the variance, which is why RF does not overfit by adding trees).
- **Feature subsampling** (`max_features = sqrt(D)` at each node) reduces the correlation $\rho$ between trees (with all features available, every tree tends to pick the same strong features at the top, making the trees similar) — this is why RF is stronger than plain bagging. The price is a slightly higher bias/variance per tree.
- **OOB (out-of-bag)**: a bootstrap sample is $N$ independent uniform draws from $N$ points. A fixed sample $i$ is missed by one draw with probability $1-1/N$, hence by all $N$ draws with probability
$$\Big(1-\frac1N\Big)^N = \exp\Big(N\log\big(1-\tfrac1N\big)\Big) = \exp\Big(-1-\frac{1}{2N}-O(N^{-2})\Big)\ \xrightarrow{N\to\infty}\ e^{-1}\approx 36.8\%$$
  (Taylor: $\log(1-u) = -u-u^2/2-\dots$ with $u=1/N$). So each bootstrap contains $\approx63.2\%$ distinct samples, and each sample is out-of-bag for $\approx36.8\%$ of the trees, i.e. $\approx0.368B$ trees. Let only the trees that "have not seen it" vote on it → a nearly free validation estimate (each OOB prediction uses a smaller ensemble, so it is slightly pessimistic)
- Prediction: majority vote (hard vote); or average `predict_proba` (soft vote, what sklearn does)

> 🗣️ **How to say it in the interview**: "Each tree sees a bootstrap sample and a random subset of features at every split, which decorrelates the trees so averaging actually reduces variance. About 37 percent of points are left out of each bootstrap, so I can accumulate out-of-bag votes and get a nearly free generalization estimate without a separate validation set."
'''),
    ex(r'''
class RandomForestClassifier:
    """fit(X (N, D), y (N,) int, n_classes=None). For each of n_trees: draw a bootstrap sample of N indices
    (with replacement) from a generator seeded with `seed` (same seed -> identical forest); fit
    DecisionTreeClassifier(max_depth, min_samples_split, max_features=k, seed=<a different seed per tree>)
    where k = max(1, int(sqrt(D))) if max_features == "sqrt" else max_features.
    OOB: accumulate hard votes from trees for which the sample is out-of-bag; self.oob_score = accuracy over
    samples with >= 1 OOB vote. predict(X): hard majority vote (ties -> smallest class) -> (M,)."""

    def __init__(self, n_trees=50, max_depth=None, max_features="sqrt", min_samples_split=2, seed=0):
        self.n_trees, self.max_depth, self.max_features = n_trees, max_depth, max_features
        self.min_samples_split, self.seed = min_samples_split, seed

    def fit(self, X, y, n_classes=None):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError
''', r'''
class RandomForestClassifier:
    """fit(X (N, D), y (N,) int, n_classes=None). For each of n_trees: draw a bootstrap sample of N indices
    (with replacement) from a generator seeded with `seed` (same seed -> identical forest); fit
    DecisionTreeClassifier(max_depth, min_samples_split, max_features=k, seed=<a different seed per tree>)
    where k = max(1, int(sqrt(D))) if max_features == "sqrt" else max_features.
    OOB: accumulate hard votes from trees for which the sample is out-of-bag; self.oob_score = accuracy over
    samples with >= 1 OOB vote. predict(X): hard majority vote (ties -> smallest class) -> (M,)."""

    def __init__(self, n_trees=50, max_depth=None, max_features="sqrt", min_samples_split=2, seed=0):
        self.n_trees, self.max_depth, self.max_features = n_trees, max_depth, max_features
        self.min_samples_split, self.seed = min_samples_split, seed

    def fit(self, X, y, n_classes=None):
        N, D = X.shape
        self.C = int(y.max()) + 1 if n_classes is None else n_classes
        k = max(1, int(math.sqrt(D))) if self.max_features == "sqrt" else self.max_features
        rng = np.random.default_rng(self.seed)
        self.trees = []
        oob_votes = np.zeros((N, self.C))
        for _ in range(self.n_trees):
            idx = rng.integers(0, N, N)
            oob = np.ones(N, dtype=bool)
            oob[idx] = False
            tree = DecisionTreeClassifier(self.max_depth, self.min_samples_split, max_features=k,
                                          seed=int(rng.integers(2 ** 31))).fit(X[idx], y[idx], self.C)
            self.trees.append(tree)
            rows = np.flatnonzero(oob)
            if len(rows):
                oob_votes[rows, tree.predict(X[rows])] += 1   # rows unique -> fancy += is safe
        has = oob_votes.sum(1) > 0
        self.oob_score = float((oob_votes[has].argmax(1) == y[has]).mean())
        return self

    def predict(self, X):
        votes = np.zeros((len(X), self.C))
        rows = np.arange(len(X))
        for tree in self.trees:
            votes[rows, tree.predict(X)] += 1
        return votes.argmax(1)
'''),
    code(r'''
def noisy_dataset(n, rng, flip=0.2, D=8):
    # oblique boundary: axis-aligned shallow trees approximate it poorly, averaging many trees smooths it
    X = rng.uniform(-1, 1, (n, D))
    clean = (X[:, 0] + X[:, 1] + X[:, 2] - X[:, 3] + 0.5 * np.sin(3 * X[:, 4]) > 0).astype(int)
    noisy = np.where(rng.uniform(size=n) < flip, 1 - clean, clean)
    return X, clean, noisy

rng = np.random.default_rng(42)
Xtr, _, ytr = noisy_dataset(600, rng)
Xte, yte_clean, yte_noisy = noisy_dataset(3000, rng)
rf = RandomForestClassifier(n_trees=60, max_depth=10, seed=0).fit(Xtr, ytr)
acc_rf = (rf.predict(Xte) == yte_clean).mean()
acc_shallow = (DecisionTreeClassifier(max_depth=3).fit(Xtr, ytr).predict(Xte) == yte_clean).mean()
acc_deep = (DecisionTreeClassifier().fit(Xtr, ytr).predict(Xte) == yte_clean).mean()
acc_rf_noisy = (rf.predict(Xte) == yte_noisy).mean()
print(f"clean-label test acc: RF={acc_rf:.3f}  shallow tree={acc_shallow:.3f}  deep tree={acc_deep:.3f} | "
      f"OOB={rf.oob_score:.3f} vs noisy test={acc_rf_noisy:.3f}")
assert acc_rf > acc_shallow + 0.05, "RF should beat a single shallow tree"
assert acc_rf > acc_deep + 0.05, "RF should beat a single overfit deep tree"
assert abs(rf.oob_score - acc_rf_noisy) < 0.08, "OOB approximates held-out accuracy"
# reproducible
assert (RandomForestClassifier(n_trees=5, max_depth=4, seed=1).fit(Xtr, ytr).predict(Xte)
        == RandomForestClassifier(n_trees=5, max_depth=4, seed=1).fit(Xtr, ytr).predict(Xte)).all()
# fraction of OOB samples per tree ~ 1/e
oob_frac = np.mean([1 - len(np.unique(np.random.default_rng(s).integers(0, 600, 600))) / 600 for s in range(200)])
assert abs(oob_frac - math.exp(-1)) < 0.01
print("✅ RandomForestClassifier")
'''),

    # ================================================================== 6. Gradient boosting
    md(r'''
## 6. Gradient Boosting (regression, squared loss)

Additive model $F_M(x) = F_0 + \nu\sum_{m=1}^M h_m(x)$, $F_0 = \bar y$ (the best constant under squared loss). Each round:
1. pseudo-residual $r_i = -\partial L/\partial F(x_i)$; for squared loss $L=\frac12(y-F)^2$, $r_i = y_i - F(x_i)$
2. Fit a shallow regression tree $h_m \approx r$
3. $F \leftarrow F + \nu h_m$ (**shrinkage** $\nu\in(0,1]$: small steps + more trees → better generalization)

**Gradient boosting = gradient descent in function space.** Consider the training loss as a function of the $N$ prediction values $F = (F(x_1),\dots,F(x_N))\in\mathbb R^N$:
$$\mathcal L(F) = \sum_{i=1}^N L\big(y_i, F_i\big),\qquad \frac{\partial\mathcal L}{\partial F_i} = \frac{\partial L(y_i,F_i)}{\partial F_i}.$$
Plain gradient descent on these $N$ numbers would be $F\leftarrow F - \nu\nabla_F\mathcal L = F + \nu r$. That only changes predictions **at the training points** and says nothing about new $x$. Boosting instead fits a tree $h_m$ to the vector $r$ (least squares), i.e. projects the negative gradient onto the set of functions a shallow tree can represent, which defines the step at every $x$. For squared loss $L = \frac12(y-F)^2$ the negative gradient is $y_i - F_i$, the ordinary residual, so "fit the residuals" is exactly functional gradient descent; other losses only change step 1 (e.g. $y_i - p_i$ for log-loss).

**Training loss is monotonically non-increasing (provable).** Fix the partition (leaves) chosen by the tree. Each leaf predicts the mean of $r$ over its samples, which is the least-squares fit of $r$ by piecewise-constant functions on that partition, i.e. $h$ (as a vector in $\mathbb R^N$) is the **orthogonal projection** of $r$ onto that subspace. Hence $r-h\perp h$, i.e. $\langle r,h\rangle = \|h\|^2$. The new residual is $r - \nu h$, and
$$\|r-\nu h\|^2 = \|r\|^2 - 2\nu\langle r,h\rangle + \nu^2\|h\|^2 = \|r\|^2 - (2\nu-\nu^2)\|h\|^2 \le \|r\|^2\quad(0\le\nu\le 2),$$
with strict decrease whenever $h\ne0$ and $0<\nu<2$. The training loss is $\frac12\|r\|^2$, so it never increases; $\nu=1$ gives the largest decrease per round, and a smaller $\nu$ is chosen for generalization, not for training loss.

- vs RF: RF reduces **variance** in parallel (averaging deep trees); GBM reduces **bias** sequentially (accumulating shallow trees)
- General loss: fit the negative gradient; XGBoost uses second-order information, with leaf weight $w^* = -G/(H+\lambda)$

> 🗣️ **How to say it in the interview**: "For squared loss the negative gradient is just the residual, so each round I fit a shallow regression tree to the current residuals and add it with a shrinkage factor. Because leaf values are means, the tree output is an orthogonal projection of the residual, which guarantees the training loss can't go up for a learning rate up to two; I'll assert monotonic decrease."
'''),
    ex(r'''
class GradientBoostingRegressor:
    """Squared-loss gradient boosting with RegressionTree(max_depth, min_samples_leaf) base learners.
    fit(X (N, D), y (N,)): f0 = mean(y); each round fit a tree to residuals y - F, F += learning_rate * h(X).
    self.train_loss: list of n_estimators+1 MSEs (before any tree, then after each tree).
    predict(X) -> f0 + learning_rate * sum_m h_m(X), shape (M,)."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=2, min_samples_leaf=1):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf

    def fit(self, X, y):
        # TODO
        raise NotImplementedError

    def predict(self, X):
        # TODO
        raise NotImplementedError
''', r'''
class GradientBoostingRegressor:
    """Squared-loss gradient boosting with RegressionTree(max_depth, min_samples_leaf) base learners.
    fit(X (N, D), y (N,)): f0 = mean(y); each round fit a tree to residuals y - F, F += learning_rate * h(X).
    self.train_loss: list of n_estimators+1 MSEs (before any tree, then after each tree).
    predict(X) -> f0 + learning_rate * sum_m h_m(X), shape (M,)."""

    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=2, min_samples_leaf=1):
        self.n_estimators, self.learning_rate = n_estimators, learning_rate
        self.max_depth, self.min_samples_leaf = max_depth, min_samples_leaf

    def fit(self, X, y):
        self.f0 = float(y.mean())
        F_ = np.full(len(y), self.f0)
        self.trees, self.train_loss = [], [float(((y - F_) ** 2).mean())]
        for _ in range(self.n_estimators):
            residual = y - F_                       # = negative gradient of 0.5 (y - F)^2
            tree = RegressionTree(self.max_depth, self.min_samples_leaf).fit(X, residual)
            F_ = F_ + self.learning_rate * tree.predict(X)
            self.trees.append(tree)
            self.train_loss.append(float(((y - F_) ** 2).mean()))
        return self

    def predict(self, X):
        out = np.full(len(X), self.f0)
        for tree in self.trees:
            out += self.learning_rate * tree.predict(X)
        return out
'''),
    code(r'''
rng = np.random.default_rng(5)
Xb = rng.uniform(-3, 3, (300, 2)); yb = np.sin(Xb[:, 0]) * np.cos(Xb[:, 1]) + 0.1 * rng.normal(size=300)
Xbt = rng.uniform(-3, 3, (2000, 2)); ybt = np.sin(Xbt[:, 0]) * np.cos(Xbt[:, 1])
gbm = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, min_samples_leaf=3).fit(Xb, yb)
L = np.array(gbm.train_loss)
assert len(L) == 201 and np.all(np.diff(L) <= 1e-12), "training loss must be non-increasing"
assert L[-1] < 0.1 * L[0]
assert abs(((yb - np.asarray(gbm.predict(Xb))) ** 2).mean() - L[-1]) < 1e-10
mse_gbm = ((gbm.predict(Xbt) - ybt) ** 2).mean()
mse_tree = ((RegressionTree(max_depth=3).fit(Xb, yb).predict(Xbt) - ybt) ** 2).mean()
print(f"test MSE: GBM={mse_gbm:.4f}  single depth-3 tree={mse_tree:.4f}")
assert mse_gbm < 0.5 * mse_tree
# lr = 1, one estimator == one regression tree fit on y
one = GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=2).fit(Xb, yb)
assert_close(one.predict(Xbt), RegressionTree(max_depth=2).fit(Xb, yb).predict(Xbt))
# monotone even with lr = 1.5 (< 2), as the projection argument predicts
assert np.all(np.diff(GradientBoostingRegressor(30, 1.5, 2).fit(Xb, yb).train_loss) <= 1e-12)
print("✅ GradientBoostingRegressor")
'''),

    # ================================================================== 7. Focal loss
    md(r'''
## 7. Focal loss (RetinaNet)

$$\text{FL}(p_t) = -\alpha_t\,(1-p_t)^\gamma\log p_t,\qquad p_t = \begin{cases}p & y=1\\ 1-p & y=0\end{cases}$$

Notation: logit $z$, $p=\sigma(z)$, label $y\in\{0,1\}$, $p_t$ = probability assigned to the **true** class, $\alpha_t$ = class weight of the true class, focusing parameter $\gamma\ge0$.

- $(1-p_t)^\gamma$ pushes the loss of **easy examples** ($p_t\to1$) to almost 0, so the huge number of easy negatives in dense detection no longer dominates the gradient. Example: $p_t = 0.9$, $\gamma=2$: factor $(0.1)^2 = 0.01$, i.e. $100\times$ less loss than cross-entropy; a hard example with $p_t=0.1$ keeps $81\%$ of it.
- $\gamma = 0$ ⇒ (α-weighted) cross-entropy — a must-test

**Gradient w.r.t. the logit (derivation).** Let $s = +1$ if $y=1$ and $s=-1$ if $y=0$; then $p_t = \sigma(sz)$ in both cases, so $\frac{dp_t}{dz} = s\,p_t(1-p_t)$. Differentiate $\text{FL} = -\alpha_t(1-p_t)^\gamma\log p_t$ with the product rule:
$$\frac{d\,\text{FL}}{dp_t} = -\alpha_t\Big[-\gamma(1-p_t)^{\gamma-1}\log p_t + \frac{(1-p_t)^\gamma}{p_t}\Big],$$
$$\frac{d\,\text{FL}}{dz} = \frac{d\,\text{FL}}{dp_t}\cdot s\,p_t(1-p_t) = -s\,\alpha_t(1-p_t)^{\gamma}\Big[(1-p_t) - \gamma\,p_t\log p_t\Big].$$
- Check $\gamma=0$: $-s\alpha_t(1-p_t)$, which is $\alpha_t(p-y)$ in both cases — the familiar cross-entropy gradient.
- Easy examples: as $p_t\to1$, $\log p_t\approx-(1-p_t)$, so the bracket $\approx(1+\gamma)(1-p_t)$ and the gradient $\approx -s\alpha_t(1+\gamma)(1-p_t)^{\gamma+1}$, versus $(1-p_t)$ for cross-entropy: the ratio is $\approx(1+\gamma)(1-p_t)^\gamma\to0$. With $p_t=0.9$, $\gamma=2$ the exact magnitude is $0.01\,[0.1+1.8\cdot0.1054]\approx0.0029$ vs $0.1$ for CE, about $35\times$ smaller.
- The sign is always that of cross-entropy (the bracket is positive because $\log p_t\le0$): focal loss reweights examples, it never reverses their gradient.
- **Stable computation from logits**: $\log p = \text{logsigmoid}(z)$, $\log(1-p) = \text{logsigmoid}(-z)$; for multiclass use `log_softmax` + `gather`. Do **not** apply `log` after `sigmoid` ($\log 0 = -\infty$ at $z=-100$)
- Compute $1-p_t$ with `-expm1(log_pt)`, which is more accurate than `1 - exp(log_pt)` when $p_t\approx1$
- $\alpha$ for binary: positive-class weight $\alpha$, negative-class weight $1-\alpha$ (RetinaNet uses $\alpha=0.25,\gamma=2$); $\alpha$ for multiclass: a class-weight vector of length $C$
- **Mind the reduction**: the mean of `F.cross_entropy(weight=w)` is a **weighted average** (divided by $\sum w_{y_i}$), whereas focal loss is usually divided by $N$ (RetinaNet divides by the number of positive samples)

> 🗣️ **How to say it in the interview**: "I compute log p_t directly from logits with logsigmoid or log_softmax, so the loss stays finite even for logits of plus or minus a hundred, and get one minus p_t with expm1 for precision. Setting gamma to zero must reproduce weighted cross-entropy exactly, which is my first test; then I check that the gradient on an easy example is orders of magnitude smaller than cross-entropy's."
'''),
    ex(r'''
def focal_loss_binary(logits, targets, alpha=None, gamma=2.0, reduction="mean"):
    """logits: (N,) raw scores, targets: (N,) float in {0, 1}. alpha: None or float in (0,1)
    (weight alpha for positives, 1 - alpha for negatives). FL = -alpha_t (1 - p_t)^gamma log p_t,
    computed from logits via F.logsigmoid. reduction: 'mean' | 'sum' | 'none'."""
    # TODO
    raise NotImplementedError


def focal_loss_multiclass(logits, targets, alpha=None, gamma=2.0, reduction="mean"):
    """logits: (N, C), targets: (N,) long. alpha: None or (C,) per-class weights.
    log p_t via log_softmax + gather. 'mean' divides by N (NOT by the sum of alpha weights)."""
    # TODO
    raise NotImplementedError
''', r'''
def _reduce(loss, reduction):
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(reduction)


def focal_loss_binary(logits, targets, alpha=None, gamma=2.0, reduction="mean"):
    """logits: (N,) raw scores, targets: (N,) float in {0, 1}. alpha: None or float in (0,1)
    (weight alpha for positives, 1 - alpha for negatives). FL = -alpha_t (1 - p_t)^gamma log p_t,
    computed from logits via F.logsigmoid. reduction: 'mean' | 'sum' | 'none'."""
    log_pt = targets * F.logsigmoid(logits) + (1 - targets) * F.logsigmoid(-logits)
    one_minus_pt = -torch.expm1(log_pt)                  # accurate when p_t ~ 1
    loss = -(one_minus_pt ** gamma) * log_pt
    if alpha is not None:
        loss = (alpha * targets + (1 - alpha) * (1 - targets)) * loss
    return _reduce(loss, reduction)


def focal_loss_multiclass(logits, targets, alpha=None, gamma=2.0, reduction="mean"):
    """logits: (N, C), targets: (N,) long. alpha: None or (C,) per-class weights.
    log p_t via log_softmax + gather. 'mean' divides by N (NOT by the sum of alpha weights)."""
    log_pt = F.log_softmax(logits, dim=-1).gather(1, targets[:, None])[:, 0]
    loss = -(-torch.expm1(log_pt)) ** gamma * log_pt
    if alpha is not None:
        loss = alpha[targets] * loss
    return _reduce(loss, reduction)
'''),
    code(r'''
gF = torch.Generator().manual_seed(7)
z = torch.randn(64, generator=gF) * 3
t = (torch.rand(64, generator=gF) < 0.3).double()
# gamma = 0 -> BCE / weighted BCE
assert_close(focal_loss_binary(z, t, gamma=0.0), F.binary_cross_entropy_with_logits(z, t))
w_ref = 0.25 * t + 0.75 * (1 - t)
assert_close(focal_loss_binary(z, t, alpha=0.25, gamma=0.0), F.binary_cross_entropy_with_logits(z, t, weight=w_ref))
# vs naive probability formula on moderate logits
p = torch.sigmoid(z); pt = torch.where(t == 1, p, 1 - p); at = torch.where(t == 1, 0.25, 0.75)
assert_close(focal_loss_binary(z, t, 0.25, 2.0, "none"), -at * (1 - pt) ** 2 * torch.log(pt))
# focal <= CE elementwise; extreme logits finite
assert (focal_loss_binary(z, t, None, 2.0, "none") <= F.binary_cross_entropy_with_logits(z, t, reduction="none") + 1e-12).all()
ext = focal_loss_binary(torch.tensor([100., -100., 100., -100.]), torch.tensor([1., 0., 0., 1.]), 0.25, 2.0, "none")
assert torch.isfinite(ext).all() and (ext[:2] < 1e-100).all(); assert_close(ext[2:], torch.tensor([75., 25.]))
# gradient sanity: gradcheck + easy examples are down-weighted, hard ones much less so
zz = (torch.randn(8, generator=gF) * 2).requires_grad_()
tt = (torch.rand(8, generator=gF) < 0.5).double()
assert torch.autograd.gradcheck(lambda q: focal_loss_binary(q, tt, 0.25, 2.0), (zz,))
def grad_ratio(logit, label):
    a = torch.tensor([logit], requires_grad=True); focal_loss_binary(a, torch.tensor([label]), None, 2.0).backward()
    b_ = torch.tensor([logit], requires_grad=True); F.binary_cross_entropy_with_logits(b_, torch.tensor([label])).backward()
    return (a.grad / b_.grad).item()
assert grad_ratio(5.0, 1.0) < 1e-3, "easy example: gradient nearly suppressed"
assert grad_ratio(-3.0, 1.0) > 0.5, "hard example: gradient mostly kept"

# multiclass
Z = torch.randn(32, 5, generator=gF) * 2; T = torch.randint(0, 5, (32,), generator=gF)
assert_close(focal_loss_multiclass(Z, T, gamma=0.0), F.cross_entropy(Z, T))
wc = torch.tensor([0.5, 1.0, 2.0, 1.0, 3.0])
# weighted CE 'mean' divides by sum of weights -> compare with sum / N instead
assert_close(focal_loss_multiclass(Z, T, wc, 0.0), F.cross_entropy(Z, T, weight=wc, reduction="sum") / 32)
assert not is_close(focal_loss_multiclass(Z, T, wc, 0.0), F.cross_entropy(Z, T, weight=wc))
# binary == 2-class multiclass with logits [0, z]
Z2 = torch.stack([torch.zeros(64), z], 1)
assert_close(focal_loss_multiclass(Z2, t.long(), None, 2.0, "none"), focal_loss_binary(z, t, None, 2.0, "none"))
assert torch.isfinite(focal_loss_multiclass(Z * 100, T)).all()
Zg = Z.clone().requires_grad_()
assert torch.autograd.gradcheck(lambda q: focal_loss_multiclass(q, T, wc, 2.0), (Zg,))
print("✅ focal_loss_binary / focal_loss_multiclass")
'''),
    code(r'''
# Worked example: the closed-form focal-loss gradient dFL/dz = -s (1-p_t)^g [(1-p_t) - g p_t log p_t]
# (alpha = None, s = +1 for y = 1 and -1 for y = 0) agrees with autograd; easy examples get a tiny gradient.
zz = torch.tensor([2.1972245773, -2.1972245773, 0.0, 3.0], dtype=torch.float64, requires_grad=True)  # p = 0.9, 0.1, 0.5, 0.95
yy = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
gam = 2.0
focal_loss_binary(zz, yy, None, gam, "sum").backward()
s = 2 * yy - 1
pt = torch.sigmoid(s * zz.detach())
closed = -s * (1 - pt) ** gam * ((1 - pt) - gam * pt * torch.log(pt))
assert_close(zz.grad, closed)
ce_grad = torch.sigmoid(zz.detach()) - yy
for i in range(4):
    print(f"y={int(yy[i])} p_t={pt[i].item():.2f}  dFL/dz={zz.grad[i].item():+.4f}  dCE/dz={ce_grad[i].item():+.4f}")
# p_t = 0.9 (easy positive): |dFL/dz| ~ 0.0029 vs 0.1 for cross-entropy
assert abs(abs(zz.grad[0].item()) - 0.0028965) < 1e-6
'''),

    # ================================================================== 8. K-fold CV
    md(r'''
## 8. K-fold cross-validation (+ stratified) and hyperparameter selection

- **K-fold**: after shuffling (fixed seed → reproducible), cut into $K$ parts; the first $n \bmod K$ parts get one extra element (consistent with sklearn) → fold sizes differ by ≤ 1, and each index appears in **exactly** one validation fold
- **Stratified K-fold**: shuffle within each class → concatenate the classes → deal round-robin by position (position $p$ → fold $p \bmod K$). The per-class count in each fold differs by ≤ 1, and the total fold sizes differ by ≤ 1 (a neat one-line trick)
- **Selecting hyperparameters with CV**: use the **same set of folds** for all $\lambda$ (paired comparison, lower variance); all preprocessing (standardization, feature selection) must be **fit inside the fold**, otherwise there is leakage
- After choosing hyperparameters, retrain on all the training data; if you also want to report generalization error → **nested CV**
- Time series must not be shuffled (forward chaining / `TimeSeriesSplit`); multiple samples from the same user / video need **GroupKFold**

> 🗣️ **How to say it in the interview**: "I shuffle once with a seeded generator and cut the permutation into K contiguous chunks, giving the first n mod K folds one extra element, so every index lands in exactly one validation fold. For model selection I reuse the same folds for every lambda so the comparison is paired, and any preprocessing is fit inside each training fold to avoid leakage."
'''),
    ex(r'''
def kfold_indices(n, k, shuffle=True, seed=0):
    """Returns a list of k (train_idx, val_idx) LongTensor pairs. Raise ValueError unless 2 <= k <= n.
    Permute 0..n-1 with a generator seeded by `seed` if shuffle (same seed -> same folds), else keep the natural order.
    Fold i takes a contiguous chunk of the permutation of size n // k + (1 if i < n % k else 0); train = the rest."""
    # TODO
    raise NotImplementedError


def stratified_kfold_indices(y, k, seed=0):
    """y: (n,) long labels. Shuffle indices within each class (seeded), concatenate classes in label order,
    assign position p -> fold p % k. Returns list of k (train_idx, val_idx) LongTensor pairs."""
    # TODO
    raise NotImplementedError
''', r'''
def kfold_indices(n, k, shuffle=True, seed=0):
    """Returns a list of k (train_idx, val_idx) LongTensor pairs. Raise ValueError unless 2 <= k <= n.
    Permute 0..n-1 with a generator seeded by `seed` if shuffle (same seed -> same folds), else keep the natural order.
    Fold i takes a contiguous chunk of the permutation of size n // k + (1 if i < n % k else 0); train = the rest."""
    if not 2 <= k <= n:
        raise ValueError(f"need 2 <= k <= n, got k={k}, n={n}")
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)) if shuffle else torch.arange(n)
    folds, start = [], 0
    for i in range(k):
        size = n // k + (1 if i < n % k else 0)
        val = perm[start:start + size]
        train = torch.cat([perm[:start], perm[start + size:]])
        folds.append((train, val))
        start += size
    return folds


def stratified_kfold_indices(y, k, seed=0):
    """y: (n,) long labels. Shuffle indices within each class (seeded), concatenate classes in label order,
    assign position p -> fold p % k. Returns list of k (train_idx, val_idx) LongTensor pairs."""
    gen = torch.Generator().manual_seed(seed)
    order = torch.cat([idx[torch.randperm(len(idx), generator=gen)]
                       for c in torch.unique(y) for idx in [torch.nonzero(y == c).flatten()]])
    fold_of = torch.empty(len(y), dtype=torch.long)
    fold_of[order] = torch.arange(len(y)) % k
    return [(torch.nonzero(fold_of != f).flatten(), torch.nonzero(fold_of == f).flatten()) for f in range(k)]
'''),
    code(r'''
def check_partition(folds, n):
    folds = [(torch.as_tensor(tr), torch.as_tensor(va)) for tr, va in folds]
    vals = torch.cat([v for _, v in folds])
    assert same_values(torch.sort(vals).values, torch.arange(n)), "each index in exactly one val fold"
    sizes = [len(v) for _, v in folds]
    assert max(sizes) - min(sizes) <= 1, sizes
    for tr, va in folds:
        assert len(tr) + len(va) == n and not set(tr.tolist()) & set(va.tolist())

for n, k in [(10, 3), (100, 5), (7, 7), (23, 4)]:
    check_partition(kfold_indices(n, k), n)
f1, f2, f3 = kfold_indices(50, 5, seed=1), kfold_indices(50, 5, seed=1), kfold_indices(50, 5, seed=2)
assert all(same_values(a[1], b_[1]) for a, b_ in zip(f1, f2)), "same seed -> same folds"
assert not all(same_values(a[1], b_[1]) for a, b_ in zip(f1, f3))
assert [len(v) for _, v in kfold_indices(10, 3)] == [4, 3, 3]
assert same_values(kfold_indices(6, 3, shuffle=False)[1][1], torch.tensor([2, 3]))
assert same_values(kfold_indices(6, 3, shuffle=False)[2][0], torch.tensor([0, 1, 2, 3]))   # train = everything else, in order
for bad_k in (1, 11):
    try:
        kfold_indices(10, bad_k); raise AssertionError("expected ValueError")
    except ValueError:
        pass

ys = torch.cat([torch.zeros(70), torch.ones(20), torch.full((13,), 2.0)]).long()
ys = ys[torch.randperm(len(ys), generator=torch.Generator().manual_seed(0))]
sf = stratified_kfold_indices(ys, 5)
check_partition(sf, len(ys))
for c in range(3):
    per_fold = [(ys[torch.as_tensor(v)] == c).sum().item() for _, v in sf]
    assert max(per_fold) - min(per_fold) <= 1, (c, per_fold)
print("✅ kfold_indices / stratified_kfold_indices")
'''),
    ex(r'''
def cv_select_ridge(X, y, lambdas, k=5, seed=0):
    """K-fold CV for ridge_closed_form. Same folds (kfold_indices(N, k, seed=seed)) for every lambda.
    Score = mean over folds of validation MSE. Returns (best_lambda, cv_mse: (L,) tensor)."""
    # TODO
    raise NotImplementedError
''', r'''
def cv_select_ridge(X, y, lambdas, k=5, seed=0):
    """K-fold CV for ridge_closed_form. Same folds (kfold_indices(N, k, seed=seed)) for every lambda.
    Score = mean over folds of validation MSE. Returns (best_lambda, cv_mse: (L,) tensor)."""
    folds = kfold_indices(len(y), k, seed=seed)
    cv = torch.zeros(len(lambdas))
    for li, lam in enumerate(lambdas):
        errs = []
        for tr, va in folds:
            w, b = ridge_closed_form(X[tr], y[tr], lam)
            errs.append(((X[va] @ w + b - y[va]) ** 2).mean())
        cv[li] = torch.stack(errs).mean()
    return lambdas[int(torch.argmin(cv))], cv
'''),
    code(r'''
gC = torch.Generator().manual_seed(11)
Xcv = torch.randn(60, 40, generator=gC)
ycv = Xcv[:, :3] @ torch.tensor([2.0, -1.0, 1.5]) + 0.5 * torch.randn(60, generator=gC)
lambdas = [10.0 ** e for e in range(-4, 5)]
best, cv = cv_select_ridge(Xcv, ycv, lambdas)
print("CV MSE:", ["%.3g" % v for v in cv.tolist()], "-> best lambda", best)
assert best not in (lambdas[0], lambdas[-1]), "best lambda should be interior (U-shaped CV curve)"
assert cv.min() < cv[0] and cv.min() < cv[-1]
# one lambda by hand
folds = kfold_indices(60, 5, seed=0)
manual = np.mean([((Xcv[va] @ w + b - ycv[va]) ** 2).mean().item()
                  for tr, va in folds for w, b in [ridge_closed_form(Xcv[tr], ycv[tr], 1.0)]])
assert abs(cv[lambdas.index(1.0)].item() - manual) < 1e-12
print("✅ cv_select_ridge")
'''),

    # ================================================================== 9. Online logreg + imbalance
    md(r'''
## 9. Online logistic regression + class imbalance

### 9.1 Streaming SGD (one sample at a time)

Objective (per-sample average): $\mathbb E\big[\ell(y, \sigma(w^\top x+b))\big] + \frac\lambda2\|w\|^2$, single-sample gradient $g = (\sigma(z)-y)\,x + \lambda w$, bias not regularized.

**Gradient derivation.** With $z = w^\top x + b$, $p = \sigma(z)$ and $\ell = -y\log p-(1-y)\log(1-p)$: $\frac{d\ell}{dp} = -\frac yp + \frac{1-y}{1-p} = \frac{p-y}{p(1-p)}$ and $\frac{dp}{dz} = p(1-p)$, so $\frac{d\ell}{dz} = p-y$ (the same "prediction minus target" as softmax + CE). Then $\nabla_w\ell = (p-y)x$, $\partial\ell/\partial b = p-y$, and the regularizer adds $\lambda w$. In practice compute $\ell$ from $z$ with `logsigmoid` / `softplus` rather than from $p$.

- **Step size** $\eta_t = \eta_0/(1+\eta_0\lambda t)$ (Bottou): an $O(1/t)$ schedule for $\lambda$-strongly convex objectives. Why $1/t$: for a $\lambda$-strongly convex loss, $\eta_t\approx\frac{1}{\lambda t}$ makes the expected squared error decay as $O(1/t)$, the best possible rate for stochastic gradients; the $\eta_0$ in the denominator caps the first steps at $\eta_0$
- **Polyak averaging**: $\bar w_t = \frac1t\sum_{s=1}^t w_s$, incremental update $\bar w_t = \bar w_{t-1} + (w_t-\bar w_{t-1})/t$ (subtract the two definitions: $t\bar w_t - (t-1)\bar w_{t-1} = w_t$). The iterates fluctuate around the optimum with roughly zero-mean noise; averaging $t$ of them reduces that noise variance (roughly by a factor of the number of effectively independent iterates), so the average is much closer to the optimum than the last iterate
- Needs only $O(D)$ memory — suited to data streams / settings where data cannot be stored; use `scipy.special.expit` for a stable sigmoid
- Compared with the batch solution (Newton / IRLS): the two should be **approximately** equal

> 🗣️ **How to say it in the interview**: "Each incoming sample triggers one SGD step with gradient p minus y times x plus lambda w, and a step size decaying like one over t, which suits a strongly convex objective. I also keep a running Polyak average of the iterates in O(D) memory; that average should approach the batch Newton solution."
'''),
    ex(r'''
class OnlineLogReg:
    """Streaming L2-regularized logistic regression (numpy, float64). Labels y in {0, 1}.
    partial_fit(x (D,), y) performs ONE SGD step at t = number of previous steps:
        lr_t = lr0 / (1 + lr0 * lam * t);  p = expit(w.x + b);  w -= lr_t ((p - y) x + lam w);  b -= lr_t (p - y)
    and updates Polyak averages w_avg, b_avg (running mean of iterates after each step).
    Public attributes: w (D,), b (float), w_avg (D,), b_avg (float), t (steps taken).
    predict_proba(X (M, D), averaged=True) -> (M,); averaged=False uses the last iterate (w, b)."""

    def __init__(self, D, lam=1e-2, lr0=0.5):
        # TODO
        raise NotImplementedError

    def partial_fit(self, x, y):
        # TODO
        raise NotImplementedError

    def predict_proba(self, X, averaged=True):
        # TODO
        raise NotImplementedError
''', r'''
class OnlineLogReg:
    """Streaming L2-regularized logistic regression (numpy, float64). Labels y in {0, 1}.
    partial_fit(x (D,), y) performs ONE SGD step at t = number of previous steps:
        lr_t = lr0 / (1 + lr0 * lam * t);  p = expit(w.x + b);  w -= lr_t ((p - y) x + lam w);  b -= lr_t (p - y)
    and updates Polyak averages w_avg, b_avg (running mean of iterates after each step).
    Public attributes: w (D,), b (float), w_avg (D,), b_avg (float), t (steps taken).
    predict_proba(X (M, D), averaged=True) -> (M,); averaged=False uses the last iterate (w, b)."""

    def __init__(self, D, lam=1e-2, lr0=0.5):
        self.lam, self.lr0 = lam, lr0
        self.w, self.b = np.zeros(D), 0.0
        self.w_avg, self.b_avg = np.zeros(D), 0.0
        self.t = 0

    def partial_fit(self, x, y):
        lr = self.lr0 / (1.0 + self.lr0 * self.lam * self.t)
        err = expit(x @ self.w + self.b) - y
        self.w = self.w - lr * (err * x + self.lam * self.w)
        self.b = self.b - lr * err
        self.t += 1
        self.w_avg += (self.w - self.w_avg) / self.t
        self.b_avg += (self.b - self.b_avg) / self.t
        return self

    def predict_proba(self, X, averaged=True):
        w, b = (self.w_avg, self.b_avg) if averaged else (self.w, self.b)
        return expit(X @ w + b)
'''),
    code(r'''
def logreg_newton(X, y, lam, iters=25):
    """Batch reference: mean logloss + lam/2 ||w||^2 (bias unpenalized), Newton / IRLS."""
    N, D = X.shape
    A = np.c_[X, np.ones(N)]
    R = lam * np.eye(D + 1); R[-1, -1] = 0.0
    th = np.zeros(D + 1)
    for _ in range(iters):
        p = expit(A @ th)
        grad = A.T @ (p - y) / N + R @ th
        H = (A * (p * (1 - p))[:, None]).T @ A / N + R
        th -= np.linalg.solve(H, grad)
    p = expit(A @ th)
    assert np.abs(A.T @ (p - y) / N + R @ th).max() < 1e-10, "Newton converged"
    return th[:D], th[D]

rng = np.random.default_rng(8)
No, Do, lam_o = 4000, 5, 1e-2
Xo = rng.normal(size=(No, Do)); w_gen = np.array([1.5, -2.0, 0.5, 0.0, 1.0])
yo = (rng.uniform(size=No) < expit(Xo @ w_gen - 0.5)).astype(float)
w_b, b_b = logreg_newton(Xo, yo, lam_o)
# two steps by hand. Step 1 from w = 0, b = 0: p = 0.5, so w = -lr0 * (0.5 - y) * x and b = -lr0 * (0.5 - y)
m1 = OnlineLogReg(2, lam=0.1, lr0=0.5)
m1.partial_fit(np.array([2.0, -1.0]), 1.0)
assert_close(m1.w, [0.5, -0.25]); assert_close(m1.b, 0.25)
assert_close(m1.w_avg, m1.w); assert_close(m1.b_avg, m1.b)
m1.partial_fit(np.array([0.0, 1.0]), 0.0)          # step 2 uses lr_t = lr0 / (1 + lr0 * lam * 1)
p2 = expit(-0.25 + 0.25)
lr2 = 0.5 / (1 + 0.5 * 0.1 * 1)
w2_ = np.array([0.5, -0.25]); w2_ = w2_ - lr2 * (p2 * np.array([0.0, 1.0]) + 0.1 * w2_)
assert_close(m1.w, w2_); assert_close(m1.b, 0.25 - lr2 * p2)
assert_close(m1.w_avg, (np.array([0.5, -0.25]) + w2_) / 2)

model = OnlineLogReg(Do, lam=lam_o, lr0=0.5)
for epoch in range(3):                              # a stream: one sample at a time
    for i in rng.permutation(No):
        model.partial_fit(Xo[i], yo[i])
th_b = np.r_[w_b, b_b]
rel_avg = np.linalg.norm(np.r_[model.w_avg, model.b_avg] - th_b) / np.linalg.norm(th_b)
rel_last = np.linalg.norm(np.r_[model.w, model.b] - th_b) / np.linalg.norm(th_b)
print(f"relative distance to batch Newton solution: averaged={rel_avg:.4f}  last iterate={rel_last:.4f}")
assert rel_avg < 0.03 and rel_last < 0.1
assert np.abs(model.predict_proba(Xo) - expit(Xo @ w_b + b_b)).max() < 0.05
print("✅ OnlineLogReg")
'''),
    md(r'''
### 9.2 Class imbalance: class weights / oversampling / threshold moving (short)

- **Class weights** (sklearn `"balanced"`): $w_c = \frac{N}{C\cdot N_c}$ ⇒ class $c$ has total weight $N_c\cdot w_c = N/C$, the same for every class, and the total weight is still $N$. A weighted loss equals, in expectation, the loss on a dataset where class $c$ is resampled with probability $\propto w_c$ (each sample's expected number of copies is proportional to its weight), so weighting ≈ oversampling the minority class
- **Random oversampling**: resample the minority class with replacement up to the majority class size; **do it only on the training fold** (oversample before splitting → the same sample appears in both train / val → leakage)
- **Threshold moving**: do not change training; on validation, choose the threshold that maximizes F1 (or the business metric). Vectorized: sort scores in descending order, use `cumsum` to get TP / FP at every threshold, $F_1 = \frac{2TP}{TP + FP + P}$
- F1 formula: $F_1 = \frac{2PR}{P+R}$ with precision $\frac{TP}{TP+FP}$ and recall $\frac{TP}{P}$ simplifies to $\frac{2TP}{2TP+FP+FN}$, and $FN = P - TP$ ($P$ = number of positives) gives $\frac{2TP}{TP+FP+P}$
- Weighting / resampling changes the **calibration** of predicted probabilities (prior shift); when you need probabilities, apply a prior correction: $\text{logit} \mathrel{-}= \log\frac{w_+}{w_-}$. Why: the minimiser of the weighted log-loss at input $x$ is the probability $q(x)$ with $\frac{q}{1-q} = \frac{w_+\,p(y=1\mid x)}{w_-\,p(y=0\mid x)}$ (the weights act like extra copies of each class), so the weighted model's log-odds are the true log-odds plus the constant $\log\frac{w_+}{w_-}$

> 🗣️ **How to say it in the interview**: "There are three levers: reweight the loss so each class has equal total weight, resample the minority class inside the training fold only, or keep the model and move the decision threshold on validation data. For the threshold I sort scores once and use cumulative sums of positives, so every candidate threshold's F1 comes out in one vectorized pass."
'''),
    ex(r'''
def balanced_class_weights(y, n_classes):
    """y: (N,) long. w_c = N / (n_classes * N_c); classes with N_c = 0 get weight 0. Returns (C,) float."""
    # TODO
    raise NotImplementedError


def random_oversample(X, y, seed=0):
    """Oversample every class (with replacement, torch.Generator(seed)) up to the majority count.
    Returns (X_new, y_new): all original rows first (unchanged order), then the extra sampled rows."""
    # TODO
    raise NotImplementedError


def best_f1_threshold(scores, y):
    """scores: (N,) float, y: (N,) {0,1}. Predict positive iff score >= t. Candidates t = the unique scores.
    Vectorized: sort descending, cumsum TP / FP, evaluate only at the last element of each tie group.
    Returns (best_t: float, best_f1: float); ties -> highest threshold."""
    # TODO
    raise NotImplementedError
''', r'''
def balanced_class_weights(y, n_classes):
    """y: (N,) long. w_c = N / (n_classes * N_c); classes with N_c = 0 get weight 0. Returns (C,) float."""
    counts = torch.bincount(y, minlength=n_classes).to(torch.get_default_dtype())
    w = len(y) / (n_classes * counts.clamp_min(1))
    return torch.where(counts > 0, w, torch.zeros_like(w))


def random_oversample(X, y, seed=0):
    """Oversample every class (with replacement, torch.Generator(seed)) up to the majority count.
    Returns (X_new, y_new): all original rows first (unchanged order), then the extra sampled rows."""
    gen = torch.Generator().manual_seed(seed)
    counts = torch.bincount(y)
    target = counts.max().item()
    extra = []
    for c in range(len(counts)):
        idx = torch.nonzero(y == c).flatten()
        need = target - len(idx)
        if need > 0:
            extra.append(idx[torch.randint(len(idx), (need,), generator=gen)])
    sel = torch.cat([torch.arange(len(y))] + extra)
    return X[sel], y[sel]


def best_f1_threshold(scores, y):
    """scores: (N,) float, y: (N,) {0,1}. Predict positive iff score >= t. Candidates t = the unique scores.
    Vectorized: sort descending, cumsum TP / FP, evaluate only at the last element of each tie group.
    Returns (best_t: float, best_f1: float); ties -> highest threshold."""
    s, order = torch.sort(scores, descending=True)
    ys = y[order].to(torch.get_default_dtype())
    tp = torch.cumsum(ys, 0)
    fp = torch.cumsum(1 - ys, 0)
    P = ys.sum()
    f1 = 2 * tp / (tp + fp + P).clamp_min(1e-12)
    last_of_group = torch.ones(len(s), dtype=torch.bool)
    last_of_group[:-1] = s[1:] != s[:-1]
    f1 = torch.where(last_of_group, f1, torch.full_like(f1, -1.0))
    i = int(torch.argmax(f1))                       # first max = highest threshold
    return s[i].item(), f1[i].item()
'''),
    code(r'''
yi = torch.tensor([0] * 90 + [1] * 10)
cw = balanced_class_weights(yi, 3)
assert_close(cw, torch.tensor([100 / 270, 100 / 30, 0.0]))       # absent class 2 -> weight 0
assert_close(torch.as_tensor(cw)[:2] * torch.bincount(yi), torch.full((2,), 100 / 3))   # equal total weight N/C per class
assert_close(balanced_class_weights(yi, 2), torch.tensor([100 / 180, 100 / 20]))
Xi = torch.arange(100.)[:, None]
Xo_, yo_ = random_oversample(Xi, yi)
assert same_values(torch.bincount(yo_), torch.tensor([90, 90])) and same_values(Xo_[:100], Xi)
assert (yo_[100:] == 1).all() and set(Xo_[100:, 0].tolist()) <= set(range(90, 100))

def f1_at(scores, y, t):
    pred = scores >= t; tp = (pred & (y == 1)).sum().item(); fp = (pred & (y == 0)).sum().item()
    fn = (~pred & (y == 1)).sum().item()
    return 2 * tp / max(1e-12, 2 * tp + fp + fn)

gI = torch.Generator().manual_seed(9)
sc = torch.round(torch.rand(200, generator=gI) * 50) / 50            # many ties
lab = (torch.rand(200, generator=gI) < 0.2 + 0.5 * sc).long()
t_best, f_best = best_f1_threshold(sc, lab)
brute = max(f1_at(sc, lab, t) for t in torch.unique(sc).tolist())
assert abs(f_best - brute) < 1e-12 and abs(f1_at(sc, lab, t_best) - f_best) < 1e-12

# demo: imbalanced logistic regression, unweighted vs balanced weights vs threshold moving
gI2 = torch.Generator().manual_seed(10)
Xim = torch.randn(4000, 2, generator=gI2)
yim = (torch.rand(4000, generator=gI2) < torch.sigmoid(2 * Xim[:, 0] + Xim[:, 1] - 4)).double()
def fit_logreg(weights, steps=500, lr=1.0):
    w = torch.zeros(2); b = torch.zeros(())
    for _ in range(steps):
        p = torch.sigmoid(Xim @ w + b); r = weights * (p - yim) / weights.sum()
        w, b = w - lr * Xim.T @ r, b - lr * r.sum()
    return w, b
cwi = torch.as_tensor(balanced_class_weights(yim.long(), 2))
for name, wts in [("unweighted", torch.ones(4000)), ("balanced", cwi[yim.long()])]:
    w_, b_ = fit_logreg(wts)
    s_ = torch.sigmoid(Xim @ w_ + b_)
    rec = ((s_ >= 0.5) & (yim == 1)).sum().item() / yim.sum().item()
    print(f"{name:>10}: positives={yim.mean().item():.3f} recall@0.5={rec:.3f} F1@0.5={f1_at(s_, yim, 0.5):.3f}")
    if name == "unweighted":
        rec_u, s_u = rec, s_
    else:
        rec_b = rec
assert rec_b > rec_u + 0.2, "class weights raise minority recall"
t_u, f_u = best_f1_threshold(s_u, yim)
assert t_u < 0.5 and f_u >= f1_at(s_u, yim, 0.5), "threshold moving can only improve F1 over 0.5"
print(f"threshold moving on unweighted model: t={t_u:.3f}  F1={f_u:.3f}")
print("✅ class imbalance tools")
'''),

    # ================================================================== 10. Matrix factorization
    md(r'''
## 10. Matrix factorization collaborative filtering (ALS)

Observed set $\Omega$ (mask), objective
$$\min_{U,V}\ \sum_{(i,j)\in\Omega}(R_{ij} - u_i^\top v_j)^2 + \lambda(\|U\|_F^2 + \|V\|_F^2).$$
Notation: $R\in\mathbb R^{m\times n}$ ($m$ users, $n$ items), $U\in\mathbb R^{m\times k}$ with rows $u_i^\top$, $V\in\mathbb R^{n\times k}$ with rows $v_j^\top$, rank $k$, $\Omega_i = \{j:(i,j)\in\Omega\}$ the items rated by user $i$, mask $M_{ij} = \mathbb 1[(i,j)\in\Omega]$.

Non-convex jointly (the product $u_i^\top v_j$ is bilinear), but with $V$ fixed the objective is a convex quadratic in $U$ that **separates over users**: $u_i$ appears only in $\sum_{j\in\Omega_i}(R_{ij}-u_i^\top v_j)^2 + \lambda\|u_i\|^2$, an independent ridge regression with design rows $v_j^\top$ and targets $R_{ij}$. Setting its gradient to zero,
$$-2\sum_{j\in\Omega_i}(R_{ij}-v_j^\top u_i)\,v_j + 2\lambda u_i = 0 \quad\Rightarrow\quad \Big(\sum_{j\in\Omega_i} v_j v_j^\top + \lambda I\Big)u_i = \sum_{j\in\Omega_i} R_{ij} v_j ,$$
$$u_i = \Big(\sum_{j\in\Omega_i} v_j v_j^\top + \lambda I\Big)^{-1}\sum_{j\in\Omega_i} R_{ij} v_j ,$$
and symmetrically $v_j = \big(\sum_{i:(i,j)\in\Omega} u_iu_i^\top + \lambda I\big)^{-1}\sum_{i} R_{ij}u_i$ with $U$ fixed. For $\lambda>0$ the $k\times k$ matrix is SPD, so the solution is unique.

**Why the objective never increases.** Let $f(U,V)$ be the objective. The $U$-step returns the exact minimiser over $U$, so $f(U_{t+1},V_t)\le f(U_t,V_t)$ (the old $U_t$ was one of the candidates); likewise $f(U_{t+1},V_{t+1})\le f(U_{t+1},V_t)$. Since $f\ge0$, the sequence of objective values converges. (This does not imply convergence to the global minimum: the problem is non-convex.)

- **Batched vectorization**: $A_i = \sum_j M_{ij} v_j v_j^\top$ = `einsum('ij,jk,jl->ikl', M, V, V)`, $(m,k,k)$; right-hand side `(M*R) @ V`; `torch.linalg.solve` solves $m$ systems of size $k\times k$ in one batched call
- Each round is an exact block minimization ⇒ the objective is **monotonically non-increasing** (test it)
- **Non-convex** ⇒ may get stuck in a bad local optimum: with small random initialization, on some seeds the held-out RMSE is worse than the global mean. Using **spectral init** (truncated SVD of the zero-filled matrix scaled up by the inverse observation rate $1/p$) almost always lands in a good basin (the standard approach in matrix completion theory)
- Cold-start users (no observations): $A=\lambda I$, $b=0$ ⇒ $u_i=0$, which requires $\lambda>0$
- $R$ at unobserved positions may be NaN / garbage → first `torch.where(mask, R, 0)`, otherwise `0 * NaN = NaN`
- Alternative: SGD updating only on observed entries (more common for large-scale sparse data); implicit feedback → weighted ALS
- Complexity per round $O(|\Omega|k^2 + (m+n)k^3)$

> 🗣️ **How to say it in the interview**: "With V fixed, every user vector is an independent ridge regression on the items that user rated, so I build all the k-by-k normal matrices at once with an einsum over the mask and do one batched solve. Alternating exact minimizations means the objective can never increase, which I'll check, and I evaluate RMSE only on held-out observed entries."
'''),
    ex(r'''
def als_mf(R, mask, rank, lam=0.1, n_iters=30, init="svd", seed=0):
    """R: (m, n) ratings (entries where mask is False are ignored and may be NaN), mask: (m, n) bool.
    Minimize sum_{mask} (R - U V^T)^2 + lam (||U||^2 + ||V||^2) by alternating batched ridge solves
    (update U first, then V). init="svd": spectral init from the zero-filled matrix rescaled by 1/p
    (p = observed fraction): V = V_k sqrt(S_k) of its truncated SVD (U is overwritten by the first solve);
    init="random": U, V ~ 0.1 * randn drawn from a generator seeded with `seed`.
    Returns (U (m, rank), V (n, rank), losses: list of objective values after each full iteration)."""
    # TODO
    raise NotImplementedError
''', r'''
def als_mf(R, mask, rank, lam=0.1, n_iters=30, init="svd", seed=0):
    """R: (m, n) ratings (entries where mask is False are ignored and may be NaN), mask: (m, n) bool.
    Minimize sum_{mask} (R - U V^T)^2 + lam (||U||^2 + ||V||^2) by alternating batched ridge solves
    (update U first, then V). init="svd": spectral init from the zero-filled matrix rescaled by 1/p
    (p = observed fraction): V = V_k sqrt(S_k) of its truncated SVD (U is overwritten by the first solve);
    init="random": U, V ~ 0.1 * randn drawn from a generator seeded with `seed`.
    Returns (U (m, rank), V (n, rank), losses: list of objective values after each full iteration)."""
    m, n = R.shape
    R0 = torch.where(mask, R, torch.zeros_like(R))          # kill NaNs / garbage
    M = mask.to(R0.dtype)
    if init == "svd":                                       # spectral init: avoids bad local minima
        _, S, Vh = torch.linalg.svd(R0 / M.mean().clamp_min(1e-12), full_matrices=False)
        V = Vh[:rank].T * S[:rank].sqrt()
    else:
        gen = torch.Generator().manual_seed(seed)
        _ = torch.randn(m, rank, generator=gen)             # (U init is irrelevant: U is solved first)
        V = 0.1 * torch.randn(n, rank, generator=gen)
    I = lam * torch.eye(rank)

    def solve_side(Mx, Rx, Other):
        A = torch.einsum("ij,jk,jl->ikl", Mx, Other, Other) + I   # (rows, k, k)
        bvec = Rx @ Other                                         # (rows, k)
        return torch.linalg.solve(A, bvec[..., None])[..., 0]

    losses = []
    for _ in range(n_iters):
        U = solve_side(M, R0, V)
        V = solve_side(M.T, R0.T, U)
        err = M * (R0 - U @ V.T)
        losses.append(((err ** 2).sum() + lam * ((U ** 2).sum() + (V ** 2).sum())).item())
    return U, V, losses
'''),
    code(r'''
gM = torch.Generator().manual_seed(12)
m, n, k = 60, 50, 3
Rtrue = torch.randn(m, k, generator=gM) @ torch.randn(n, k, generator=gM).T
Robs = Rtrue + 0.05 * torch.randn(m, n, generator=gM)
u = torch.rand(m, n, generator=gM)
train_mask, test_mask = u < 0.5, u >= 0.8
Rin = torch.where(train_mask, Robs, torch.full_like(Robs, float("nan")))    # unobserved = NaN
U, V, losses = als_mf(Rin, train_mask, rank=k, lam=0.1)
assert all(l1 <= l0 * (1 + 1e-10) for l0, l1 in zip(losses, losses[1:])), "ALS objective non-increasing"
pred = U @ V.T
rmse_test = ((pred - Robs)[test_mask] ** 2).mean().sqrt().item()
rmse_base = ((Robs[train_mask].mean() - Robs)[test_mask] ** 2).mean().sqrt().item()
print(f"held-out RMSE: ALS={rmse_test:.4f}  global-mean baseline={rmse_base:.3f}")
assert rmse_test < 0.15 and rmse_test < 0.1 * rmse_base
# random init also works for most seeds, but non-convexity means it can get stuck; SVD init is deterministic
good = sum(((lambda UV: ((UV[0] @ UV[1].T - Robs)[test_mask] ** 2).mean().sqrt().item())(
    als_mf(Rin, train_mask, k, 0.1, 30, init="random", seed=s_)[:2]) < 0.15) for s_ in range(4))
print(f"random init reached a good solution in {good}/4 seeds")
# one iteration == spectral init + one explicit (loop) user solve + one explicit item solve.
# Compare the product U V^T: it does not depend on the sign / rotation convention of the factors.
R0_ = torch.where(train_mask, Robs, torch.zeros_like(Robs))
_, S_, Vh_ = torch.linalg.svd(R0_ / train_mask.double().mean(), full_matrices=False)
Vr = Vh_[:k].T * S_[:k].sqrt()
Ur = torch.stack([torch.linalg.solve(Vr[train_mask[i]].T @ Vr[train_mask[i]] + 0.1 * torch.eye(k),
                                     Vr[train_mask[i]].T @ Robs[i, train_mask[i]]) for i in range(m)])
Vr = torch.stack([torch.linalg.solve(Ur[train_mask[:, j]].T @ Ur[train_mask[:, j]] + 0.1 * torch.eye(k),
                                     Ur[train_mask[:, j]].T @ Robs[train_mask[:, j], j]) for j in range(n)])
U1, V1, _ = als_mf(Rin, train_mask, rank=k, lam=0.1, n_iters=1)
assert_close(U1 @ V1.T, Ur @ Vr.T, atol=1e-8)
# cold-start user (no observations) -> zero vector, no NaN
cold = train_mask.clone(); cold[0] = False
Uc, Vc, _ = als_mf(Rin, cold, rank=k, lam=0.1, n_iters=5)
assert torch.isfinite(Uc).all(); assert_close(Uc[0], torch.zeros(k))
print("✅ als_mf")
'''),

    # ================================================================== 11. Outliers
    md(r'''
## 11. Outlier detection: z-score vs MAD vs IQR (short)

- **z-score**: $|x-\bar x|/s > 3$. Problem: the mean and standard deviation are themselves pulled off by the outliers (the **masking effect**) — the more outliers, the harder they are to detect
- **Robust MAD** (modified z-score, Iglewicz–Hoaglin): $M_i = 0.6745\,|x_i - \tilde x|/\text{MAD}$, $\text{MAD} = \operatorname{median}|x - \tilde x|$ ($\tilde x$ = median), threshold 3.5. Breakdown point 50%: up to half of the data can be moved arbitrarily far without making the median or MAD arbitrarily large, whereas a single point can make $\bar x$ and $s$ arbitrarily large (breakdown point 0).
- **Where $0.6745$ comes from (consistency constant).** Assume clean data $X\sim\mathcal N(\mu,\sigma^2)$. The population median is $\mu$, and the population MAD is the number $c$ with $P(|X-\mu|\le c) = \frac12$. Standardising, $P(|Z|\le c/\sigma) = 2\Phi(c/\sigma)-1 = \frac12$ ⇒ $\Phi(c/\sigma) = \frac34$ ⇒ $c = \Phi^{-1}(0.75)\,\sigma\approx0.6745\,\sigma$. So $\text{MAD}/0.6745\approx1.4826\,\text{MAD}$ is a consistent estimator of $\sigma$, and $M_i = |x_i-\tilde x|/(1.4826\,\text{MAD})$ is "a z-score with robust estimates of $\mu$ and $\sigma$".
- **IQR (Tukey fences)**: $x < Q_1 - 1.5\,\text{IQR}$ or $x > Q_3 + 1.5\,\text{IQR}$. For normal data $Q_{1,3} = \mu\mp0.6745\sigma$ and $\text{IQR}\approx1.349\sigma$, so the fences sit at $\mu\pm2.698\sigma$ and flag $\approx0.7\%$ of clean data
- **Pitfall**: for even lengths `torch.median` returns the **lower median** (does not average); for the true median use `torch.quantile(x, 0.5)`
- Edge: MAD = 0 (more than half of the values are identical) → degenerates to "anything not equal to the median is an outlier"

> 🗣️ **How to say it in the interview**: "A plain z-score uses the mean and standard deviation, which the outliers themselves inflate, so a cluster of outliers can hide itself. I'd use the median and the median absolute deviation instead, which tolerate up to half the data being contaminated, and handle the MAD-equals-zero edge case explicitly."
'''),
    ex(r'''
def outlier_masks(x, z_thr=3.0, mad_thr=3.5, iqr_k=1.5):
    """x: (N,) float. Returns dict of (N,) bool masks (True = outlier):
    'z':   |x - mean| / std > z_thr          (std with unbiased=False)
    'mad': 0.6745 |x - med| / MAD > mad_thr, med = torch.quantile(x, 0.5), MAD = quantile(|x - med|, 0.5);
           if MAD == 0: mask = x != med
    'iqr': x < Q1 - iqr_k * IQR or x > Q3 + iqr_k * IQR (torch.quantile, linear interpolation)."""
    # TODO
    raise NotImplementedError
''', r'''
def outlier_masks(x, z_thr=3.0, mad_thr=3.5, iqr_k=1.5):
    """x: (N,) float. Returns dict of (N,) bool masks (True = outlier):
    'z':   |x - mean| / std > z_thr          (std with unbiased=False)
    'mad': 0.6745 |x - med| / MAD > mad_thr, med = torch.quantile(x, 0.5), MAD = quantile(|x - med|, 0.5);
           if MAD == 0: mask = x != med
    'iqr': x < Q1 - iqr_k * IQR or x > Q3 + iqr_k * IQR (torch.quantile, linear interpolation)."""
    std = x.std(unbiased=False)
    z = (x - x.mean()).abs() / std if std > 0 else torch.zeros_like(x)
    med = torch.quantile(x, 0.5)
    dev = (x - med).abs()
    mad = torch.quantile(dev, 0.5)
    mad_mask = (0.6745 * dev / mad > mad_thr) if mad > 0 else (x != med)
    q1, q3 = torch.quantile(x, 0.25), torch.quantile(x, 0.75)
    iqr = q3 - q1
    return {"z": z > z_thr, "mad": mad_mask,
            "iqr": (x < q1 - iqr_k * iqr) | (x > q3 + iqr_k * iqr)}
'''),
    code(r'''
gO = torch.Generator().manual_seed(13)
xo = torch.cat([torch.randn(90, generator=gO), torch.full((10,), 6.0)])
is_out = torch.arange(100) >= 90
mk = {k_: torch.as_tensor(v) for k_, v in outlier_masks(xo).items()}
print({k_: (v[is_out].sum().item(), v[~is_out].sum().item()) for k_, v in mk.items()}, "(caught outliers, false positives)")
assert mk["z"][is_out].sum() < 10, "masking: z-score misses outliers that inflate the std"
assert mk["mad"][is_out].all() and mk["iqr"][is_out].all(), "robust methods catch all 10"
assert mk["mad"][~is_out].sum() <= 3 and mk["iqr"][~is_out].sum() <= 3
# torch.median pitfall + quantile matches numpy
ev = torch.tensor([1.0, 2.0, 3.0, 10.0])
assert torch.median(ev).item() == 2.0 and torch.quantile(ev, 0.5).item() == np.median(ev.numpy()) == 2.5
assert np.isclose(torch.quantile(xo, 0.25).item(), np.percentile(xo.numpy(), 25))
# MAD == 0 edge case
m0 = outlier_masks(torch.tensor([5.0, 5.0, 5.0, 5.0, 5.0, 9.0]))["mad"]
assert [bool(v) for v in m0] == [False] * 5 + [True]
# no outliers in clean data with robust methods (few false positives)
clean = torch.randn(10000, generator=gO)
assert torch.as_tensor(outlier_masks(clean)["mad"]).double().mean() < 0.002
print("✅ outlier_masks")
'''),

    # ================================================================== 12. Bias-variance
    md(r'''
## 12. Bias–variance / regularization demo (short)

Polynomial features $[x, x^2, \dots, x^d]$ + ridge (bias not penalized). Fix a high degree and sweep $\lambda$:
- **train MSE is monotonically non-decreasing in $\lambda$** (provable). Write the objective as $T(w)+\lambda P(w)$ with $T$ = training SSE and $P = \|w\|^2$, and let $w_1, w_2$ be minimisers for $\lambda_1<\lambda_2$. Optimality of each gives
  $T(w_1)+\lambda_1P(w_1)\le T(w_2)+\lambda_1P(w_2)$ and $T(w_2)+\lambda_2P(w_2)\le T(w_1)+\lambda_2P(w_1)$.
  Adding them: $(\lambda_2-\lambda_1)\big(P(w_2)-P(w_1)\big)\le0$, so $P(w_2)\le P(w_1)$. Then the first inequality gives $T(w_1)-T(w_2)\le\lambda_1\big(P(w_2)-P(w_1)\big)\le0$: **$T(w_1)\le T(w_2)$**. (The same argument holds for any penalty.)
- **validation MSE is U-shaped** (typically, not a theorem): $\lambda$ too small → high variance (overfitting the noise); too large → high bias (underfitting)
- Expected error decomposition at a fixed input $x$, assuming $y = f(x)+\varepsilon$ with $E[\varepsilon]=0$, $\mathrm{Var}(\varepsilon)=\sigma^2$, $\varepsilon$ independent of the training set $\mathcal D$ that produced $\hat f$: writing $\bar f(x) = E_{\mathcal D}[\hat f(x)]$,
$$\mathbb E[(y-\hat f(x))^2] = \underbrace{(f(x)-\bar f(x))^2}_{\text{Bias}^2} + \underbrace{E_{\mathcal D}[(\hat f(x)-\bar f(x))^2]}_{\text{Var}} + \sigma^2,$$
  because the cross terms vanish ($E[\varepsilon]=0$, and $E_{\mathcal D}[\hat f-\bar f]=0$)
- In practice: high-degree polynomial features have wildly different scales (Vandermonde is ill-conditioned) → use float64, standardization, or orthogonal polynomials (Legendre / Chebyshev)

> 🗣️ **How to say it in the interview**: "With a degree-twelve polynomial and only twenty points, tiny lambda interpolates the noise, so training error is near zero but validation error is large; huge lambda flattens the curve. Training error is monotone in lambda by construction, while validation error is U-shaped, and cross-validation picks the bottom of the U."
'''),
    ex(r'''
def poly_features(x, degree):
    """x: (N,) -> (N, degree) with columns x^1 .. x^degree (no constant column; ridge handles the bias)."""
    # TODO
    raise NotImplementedError


def ridge_curve(x_tr, y_tr, x_va, y_va, degree, lambdas):
    """Fit ridge_closed_form on poly_features(x_tr, degree) for each lambda.
    Returns (train_mse: (L,) tensor, val_mse: (L,) tensor)."""
    # TODO
    raise NotImplementedError
''', r'''
def poly_features(x, degree):
    """x: (N,) -> (N, degree) with columns x^1 .. x^degree (no constant column; ridge handles the bias)."""
    return x[:, None] ** torch.arange(1, degree + 1, dtype=x.dtype)


def ridge_curve(x_tr, y_tr, x_va, y_va, degree, lambdas):
    """Fit ridge_closed_form on poly_features(x_tr, degree) for each lambda.
    Returns (train_mse: (L,) tensor, val_mse: (L,) tensor)."""
    P_tr, P_va = poly_features(x_tr, degree), poly_features(x_va, degree)
    tr, va = [], []
    for lam in lambdas:
        w, b = ridge_closed_form(P_tr, y_tr, lam)
        tr.append(((P_tr @ w + b - y_tr) ** 2).mean())
        va.append(((P_va @ w + b - y_va) ** 2).mean())
    return torch.stack(tr), torch.stack(va)
'''),
    code(r'''
gB = torch.Generator().manual_seed(14)
f_true = lambda x: torch.sin(math.pi * x)
x_tr = torch.rand(20, generator=gB) * 2 - 1; y_tr = f_true(x_tr) + 0.2 * torch.randn(20, generator=gB)
x_va = torch.rand(500, generator=gB) * 2 - 1; y_va = f_true(x_va) + 0.2 * torch.randn(500, generator=gB)
assert_close(poly_features(torch.tensor([2.0, -1.0]), 3), torch.tensor([[2., 4., 8.], [-1., 1., -1.]]))
lams = [10.0 ** e for e in range(-10, 4)]
tr_mse, va_mse = ridge_curve(x_tr, y_tr, x_va, y_va, 12, lams)
for lam_, a, b_ in zip(lams, tr_mse.tolist(), va_mse.tolist()):
    print(f"lambda={lam_:8.0e}  train={a:.4f}  val={b_:.4f}")
assert (tr_mse[1:] >= tr_mse[:-1] * (1 - 1e-6)).all(), "train MSE non-decreasing in lambda"
best = int(torch.argmin(va_mse))
assert 0 < best < len(lams) - 1, "validation curve is U-shaped"
assert va_mse[0] > 1.5 * va_mse[best] and va_mse[-1] > 3 * va_mse[best]
assert tr_mse[0] < 0.8 * tr_mse[best] and va_mse[0] > 10 * va_mse[best], "small lambda overfits: low train, high val"
print("✅ poly_features / ridge_curve")
'''),

    # ================================================================== wrap-up
    md(r'''
## Common Pitfalls

1. Solving linear regression with `inv(X.T @ X)` (squared condition number, breaks when rank-deficient) — use `lstsq` / `solve` / Cholesky
2. Ridge / Lasso **penalizing the bias** (after shifting y the prediction is pulled toward 0); or not standardizing features first so that λ is unfair to features of different scales
3. Lasso recomputing `X @ w` every time ($O(ND)$ per coordinate) instead of maintaining the residual incrementally
4. Naive Bayes multiplying in probability space → underflow; normalizing after `exp` → 0/0; no variance floor → division by 0
5. Multinomial NB without smoothing → `log 0` and `0 * -inf = NaN`
6. A decision tree splitting **between identical feature values**; mixing `<` and `<=` for the threshold so that train / predict are inconsistent
7. Regression-tree SSE computed as $\sum y^2 - (\sum y)^2/n$ without centering first → cancellation
8. Requiring split gain > 0 → the tree cannot grow on XOR
9. RF's OOB using trees that **have seen** the sample to vote; forgetting feature subsampling after bootstrapping (that is just bagging)
10. Focal loss applying `sigmoid` then `log` (overflow); the mean of `F.cross_entropy(weight=...)` is a weighted average, not a division by N
11. Oversampling / standardizing before the CV split → **leakage**; shuffled K-fold on time series
12. `torch.median` returns the lower median for even lengths; z-score masked by the outliers themselves
13. In ALS, directly computing `M * R` when unobserved positions are NaN (`0 * NaN = NaN`); with λ=0 the cold-start user matrix is singular
14. Tests for randomized algorithms without a fixed seed and with too tight a margin → flaky

## Complexity cheat sheet

| Algorithm | Training | Prediction / notes |
|---|---|---|
| OLS (QR / lstsq) | $O(ND^2)$ | $O(D)$ per sample |
| Normal equation + solve | $O(ND^2 + D^3)$ | $\kappa$ is squared |
| GD linear regression | $O(ND)$ per iter | iterations $\propto \kappa$ |
| Ridge primal / dual | $O(ND^2+D^3)$ / $O(N^2D+N^3)$ | use the dual for $D\gg N$ |
| Lasso CD | $O(ND)$ per sweep | maintain the residual |
| Gaussian NB | $O(ND)$ | $O(CD)$ per sample |
| Multinomial NB | $O(\text{nnz}(X))$ | one matmul |
| Best split (one feature) | $O(n\log n + nC)$ | naive $O(n^2)$ |
| Decision tree | $O(D\,N\log N\cdot\text{depth})$ | $O(\text{depth})$ per sample |
| Random forest | $T\times$ tree ($D\to\sqrt D$) | $O(T\cdot\text{depth})$; parallelizable |
| GBM | $M\times$ tree | $O(M\cdot\text{depth})$; sequential |
| Focal loss | $O(NC)$ | — |
| K-fold | $O(N)$ to generate indices | training $K\times$ |
| Online logreg | $O(D)$ per sample | $O(D)$ memory |
| ALS | $O(|\Omega|k^2 + (m+n)k^3)$ per iter | $O(k)$ per entry |
| Outliers (median / quantile) | $O(N\log N)$ (or selection $O(N)$) | — |

## Interview follow-up Q&A

**Q1. The data is too large to fit in memory; how do you do linear regression?**
<details><summary>Answer</summary>

(1) Stream-accumulate the sufficient statistics $X^\top X$ ($D\times D$) and $X^\top y$, then solve at the end — but the condition number is squared, so use float64 + ridge; (2) TSQR (blocked QR, then merge the R matrices), numerically better; (3) mini-batch SGD / Adam. When $D$ is also large, only iterative methods work (SGD, conjugate gradient, which need only matvecs).
</details>

**Q2. Why does L1 produce sparse solutions while L2 does not? How do you see it from a Bayesian view?**
<details><summary>Answer</summary>

Geometry: the L1 ball has corners on the coordinate axes, and the level sets hit a corner first → some coordinates are exactly 0; the L2 ball is smooth. Optimization: the L1 subgradient at 0 is the interval $[-\lambda,\lambda]$, so coordinates with correlation $|g_j|<\lambda$ are pinned at 0 (soft-threshold); L2 only shrinks proportionally. Bayesian: Ridge = MAP under a Gaussian prior, Lasso = MAP under a Laplace prior. Within a group of correlated features Lasso picks only one and is unstable → Elastic Net (L1+L2).
</details>

**Q3. The independence assumption of Naive Bayes clearly does not hold, so why does it often work well? What are its drawbacks?**
<details><summary>Answer</summary>

Classification only needs the argmax to be correct, not the probabilities to be accurate; even if the probability estimates are heavily biased, the ranking / decision boundary is often still fine. It has few parameters ($O(CD)$), trains in $O(ND)$, and is hard to overfit on small data. Drawbacks: overconfident probabilities (correlated features are counted repeatedly) and poor calibration; when the Gaussian assumption is wrong you need a transformation or KDE. Gaussian NB with a shared covariance → LDA (linear boundary); with unshared full covariances → QDA.
</details>

**Q4. Gini vs entropy: which to choose? Do trees need feature scaling? How are categorical features / missing values handled?**
<details><summary>Answer</summary>

The two usually give almost identical results; Gini needs no log and is slightly faster. A tree depends only on the **ordering** of features, is invariant to monotonic transformations, and needs no standardization. Categorical features: one-hot, or (for binary classification / regression) sort the categories by their target mean and scan them as an ordered variable — this is optimal for binary classification (Breiman). Missing values: surrogate splits (CART) or learning a default direction (XGBoost / LightGBM try sending missing values left / right during the split).
</details>

**Q5. What is the essential difference between random forest and gradient boosting? What hyperparameters does each mainly tune?**
<details><summary>Answer</summary>

RF: trains deep trees with low bias and high variance in parallel, reducing variance by averaging (and decorrelating via feature subsampling); more trees is better and does not overfit; mainly tune `max_features`, `min_samples_leaf`. GBM: sequentially fits shallow trees to residuals / negative gradients, reducing bias; too many trees overfit, so it needs shrinkage (learning rate) + early stopping, `max_depth`, subsample (stochastic GB), and L2 on leaf weights. GBM is usually stronger on tabular data but more sensitive to tuning.
</details>

**Q6. Gradient boosting for general losses (e.g. logloss) and XGBoost's second-order approximation?**
<details><summary>Answer</summary>

General GBM: each round fits the negative gradient $-\partial L/\partial F$, then does a line search per leaf for the optimal constant. XGBoost: takes a second-order Taylor expansion of the loss, with $g_i, h_i$ the first and second derivatives; the optimal leaf weight is $w^* = -\frac{\sum g_i}{\sum h_i + \lambda}$, and the split gain is $=\frac12\big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\big]-\gamma$. For logloss, $g = p - y$, $h = p(1-p)$. The split search is again sort + prefix sums (or histogram binning).
</details>

**Q7. How do α and γ interact in focal loss? Why does RetinaNet also need a special initialization of the classification bias?**
<details><summary>Answer</summary>

γ suppresses easy examples (mostly easy negatives), which already shifts a lot of weight toward positives, so the optimal α is actually < 0.5 (RetinaNet α=0.25, γ=2). The bias initialization $b = -\log\frac{1-\pi}{\pi}$ (π=0.01) makes the initial predicted probability ≈ π; otherwise the loss from the huge number of negatives is enormous at the start and training is unstable. Also, the loss is normalized by the number of positive samples rather than the total number of anchors.
</details>

**Q8. What are common CV pitfalls? When is nested CV needed?**
<details><summary>Answer</summary>

Leakage: standardization / feature selection / oversampling / target encoding fit on all the data before the split; samples of the same entity (user, patient, video clip) landing in different folds (use GroupKFold); time series predicting the past from the future (use forward chaining). After selecting hyperparameters with CV, the best CV score is **optimistically biased** (you took a max over fold noise) — when you need an unbiased generalization estimate, use nested CV (outer loop evaluates, inner loop selects hyperparameters) or hold out an independent test set.
</details>

**Q9. For class imbalance: resampling vs weighting vs threshold moving, and how do you choose the evaluation metric?**
<details><summary>Answer</summary>

A weighted loss is equivalent to oversampling (in expectation), but weighting does not increase the sample count and has no overfitting from duplicated samples; undersampling discards information but is fast. Threshold moving does not change the model, only the decision, and has no effect on ranking metrics (AUC). Metrics: do not use accuracy; use PR-AUC, F1 / Fβ, recall at fixed precision, or business cost. Resampling / weighting breaks probability calibration, so it needs a prior correction or a later calibration step (Platt / isotonic).
</details>

**Q10. ALS vs SGD for matrix factorization? How do you handle implicit feedback and cold start?**
<details><summary>Answer</summary>

ALS: each step is a closed-form solution, there is no learning rate, it parallelizes easily (each user is independent), and it decreases monotonically; each round costs $O(|\Omega|k^2 + (m+n)k^3)$ (building the $k\times k$ normal matrices, then solving them). SGD: $O(k)$ per observation, suited to very large sparse data and online updates, but the lr must be tuned. Implicit feedback (clicks, views): all entries are "observed", so use weighted ALS with confidence weights $c_{ij} = 1+\alpha r_{ij}$ (Hu–Koren–Volinsky), precomputing $V^\top V$ to avoid $O(mn)$. Cold start: use content features (side information / two-tower model) and a popularity fallback. Adding user / item bias terms usually improves results significantly.
</details>
'''),
]
