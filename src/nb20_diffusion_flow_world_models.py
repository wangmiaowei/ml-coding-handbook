from build import md, code, ex

CELLS = [
    md(r'''
# 20 · Diffusion / Flow Matching / Video World Model Operations

> An autoregressive video world model does interactive video generation: given past frames + user actions, it generates the next frame (within a frame, usually denoised via diffusion / flow matching).
> An interview may ask you to hand-write one of its "small components": noise schedule, `q_sample`, DDIM step, CFG, flow matching loss, top-p sampling, video patchify, rollout loop, EMA, ...
> The focus remains: **shapes, broadcasting, numerical behavior, edge cases, and verifying with small examples**.

## Learning goals
- DDPM: beta schedule (linear / cosine), $\bar\alpha_t$, closed-form $q(x_t|x_0)$, `extract` broadcasting (the classic shape bug)
- Conversions among the three parameterizations $\epsilon$ / $x_0$ / $v$ (round-trip tests)
- One DDPM reverse step (posterior mean/variance), DDIM ($\eta=0$ is deterministic); verify the sampler with an **oracle** model
- Classifier-free guidance: the combination formula + conditioning dropout during training
- Rectified flow / flow matching loss + Euler sampling; train a 2D toy model in a few seconds on CPU
- Autoregressive token sampling: temperature / top-k / top-p
- Video tensors: spatiotemporal patchify / unpatchify, 3D positional encoding, frame-wise vs causal temporal conv
- World model rollout (sliding context window), teacher forcing vs rollout (exposure bias), EMA

## Estimated time
About 3-3.5 hours (first pass); about 80 minutes for review (exercises only).

**Conventions** (used everywhere below):
- A data sample is $x_0\in\mathbb R^D$ (for an image, $D=C\cdot H\cdot W$; all operations act per coordinate, so we can think of one coordinate at a time). $\epsilon\sim\mathcal N(0,I_D)$ is standard Gaussian noise, **independent of $x_0$**.
- DDPM timestep index $t\in\{0,\dots,T-1\}$ (consistent with most codebases), $\alpha_t=1-\beta_t$, $\bar\alpha_t=\prod_{s\le t}\alpha_s$, and by convention $\bar\alpha_{-1}:=1$. Code index $t$ is step $t+1$ in the DDPM paper (whose steps run $1..T$); the "state before index 0" is the clean data $x_0$ itself. So **the subscript $0$ on $x_0$ always means clean data**, while $x_t$ for an integer code index $t\ge 0$ is a noisy state.
- Shorthand: $a_t=\sqrt{\bar\alpha_t}$ (signal scale), $\sigma_t=\sqrt{1-\bar\alpha_t}$ (noise scale), $a_t^2+\sigma_t^2=1$.
- In flow matching, $t\in[0,1]$ is continuous, $t=0$ is data and $t=1$ is noise.
'''),
    code(r'''
import math
import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Noise schedule

**Forward process (definition).** A Markov chain that adds a little Gaussian noise at each step:
$$q(x_t\mid x_{t-1})=\mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big),\qquad \alpha_t = 1-\beta_t,\ \ 0<\beta_t<1,$$
i.e. $x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t$ with fresh $\epsilon_t\sim\mathcal N(0,I)$ independent of everything before (with the convention above, the input of the first step, index $0$, is the data $x_0$).

**Claim (closed form).**
$$q(x_t\mid x_0)=\mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big),\qquad\text{equivalently}\qquad x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,\ \ \epsilon\sim\mathcal N(0,I).$$

**Proof by induction on $t$.** Two facts are used: (i) if $u\sim\mathcal N(0,\sigma_1^2I)$ and $w\sim\mathcal N(0,\sigma_2^2I)$ are independent, then $u+w\sim\mathcal N(0,(\sigma_1^2+\sigma_2^2)I)$; (ii) $c\,u\sim\mathcal N(0,c^2\sigma_1^2 I)$.
- *Base case* (index 0, the previous state is the data, $\bar\alpha_{-1}=1$): $x_0^{\text{noisy}}=\sqrt{\alpha_0}\,x_0+\sqrt{\beta_0}\,\epsilon_0$, and $\bar\alpha_0=\alpha_0$, $1-\bar\alpha_0=\beta_0$. ✓
- *Step*: assume $x_{t-1}=\sqrt{\bar\alpha_{t-1}}\,x_0+\sqrt{1-\bar\alpha_{t-1}}\,\bar\epsilon$ with $\bar\epsilon\sim\mathcal N(0,I)$. Then
$$x_t=\sqrt{\alpha_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t=\underbrace{\sqrt{\alpha_t\bar\alpha_{t-1}}}_{=\sqrt{\bar\alpha_t}}\,x_0+\underbrace{\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\bar\epsilon+\sqrt{1-\alpha_t}\,\epsilon_t}_{\text{indep. Gaussians}}.$$
  By (i)-(ii) the noise part is $\mathcal N\big(0,[\alpha_t-\alpha_t\bar\alpha_{t-1}+1-\alpha_t]I\big)=\mathcal N\big(0,(1-\bar\alpha_t)I\big)$. ∎

**Consequences.**
1. *Variance preserving.* With $x_0$ independent of $\epsilon$: $\mathrm{Var}(x_t)=\bar\alpha_t\mathrm{Var}(x_0)+(1-\bar\alpha_t)$. If the data is standardised ($\mathrm{Var}(x_0)=1$) then $\mathrm{Var}(x_t)=1$ for every $t$, so the network sees inputs of constant scale. (For other data variance $s^2$, $\mathrm{Var}(x_t)=1+\bar\alpha_t(s^2-1)$ interpolates between $s^2$ and $1$.)
2. *Training never has to simulate the chain*: one draw of $\epsilon$ gives $x_t$ for any $t$ in $O(D)$.
3. *Endpoint requirement*: sampling starts from $\mathcal N(0,I)$, which is only correct if $\bar\alpha_{T-1}\approx 0$ (signal std $\sqrt{\bar\alpha_{T-1}}$ negligible).

**Schedules.**
- **Linear** (DDPM): $\beta_t$ increases linearly from $10^{-4}$ to $0.02$, $T=1000$. Endpoint: $\log\bar\alpha_{T-1}=\sum_t\log(1-\beta_t)\approx-\sum_t\beta_t-\tfrac12\sum_t\beta_t^2=-10.05-0.07$, so $\bar\alpha_{T-1}\approx e^{-10.12}\approx 4.0\times10^{-5}$ (signal std $\approx0.006$, small but **not zero**: the "non-zero terminal SNR" mismatch between the last training step and the pure-noise start of sampling).
- **Cosine** (Nichol & Dhariwal): $f(u)=\cos^2\!\big(\frac{u/T+s}{1+s}\cdot\frac{\pi}{2}\big)$ for $u=0..T$, and in this chapter's code indexing $\bar\alpha_t = f(t+1)/f(0)$ (code index $t$ = paper step $t+1$), $\beta_t = 1-\bar\alpha_t/\bar\alpha_{t-1}=1-f(t+1)/f(t)$.
  - $f(T)=\cos^2(\pi/2)=0$ would make the last $\beta=1$ (and $\bar\alpha_{T-1}=0$, so $\hat x_0=(x_t-\sigma\hat\epsilon)/\sqrt{\bar\alpha_t}$ would divide by zero); hence $\beta$ is clipped to $\le 0.999$, which makes the final $\bar\alpha$ tiny but positive ($\approx2\times10^{-9}$).
  - The offset $s=0.008$ keeps $\beta_0$ from being vanishingly small: $\beta_0\approx 4\times10^{-5}$, i.e. $\sqrt{\beta_0}\approx0.0064$, just below one 8-bit pixel bin $2/255\approx0.0078$ for data in $[-1,1]$ (without $s$, $\beta_0\approx(\pi/2T)^2\approx2.5\times10^{-6}$, noise far below quantisation, which made $\epsilon$ hard to predict).
  - *In what sense "more uniform"*: $\mathrm{SNR}=\bar\alpha/(1-\bar\alpha)=\cot^2\theta$ with $\theta$ linear in $t$, so $\log\mathrm{SNR}=-2\log\tan\theta$ falls roughly linearly through the middle of the range. The linear schedule instead spends many steps at almost zero signal: $\bar\alpha_t<0.01$ for **32.7%** of its 1000 steps versus **6.5%** for cosine, and at $t=T/2$ it has $\bar\alpha\approx0.079$ versus $0.49$ (cell below). Steps with essentially no signal contribute little to learning or sampling, which is the waste Nichol & Dhariwal observed (most pronounced at low resolution).
- **SNR**: $\mathrm{SNR}(t)=\bar\alpha_t/(1-\bar\alpha_t)=a_t^2/\sigma_t^2$, strictly decreasing because $\bar\alpha_t$ is. *Why higher resolution needs more noise*: neighbouring pixels of a natural image are strongly correlated while the noise is i.i.d. per pixel; averaging an $s\times s$ block keeps the signal but divides the noise variance by $s^2$, so the low-frequency content of a $2\times$ larger image sees an effective SNR $4\times$ higher ($\log\mathrm{SNR}$ shifted by $+2\log 2$). To destroy the same image structure, high-resolution image and video models shift the schedule toward higher noise (lower $\log\mathrm{SNR}$).
'''),
    ex(r'''
def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    """Return betas (T,) float64, linearly spaced from beta_start to beta_end (inclusive)."""
    # TODO
    raise NotImplementedError


def cosine_beta_schedule(T, s=0.008, max_beta=0.999):
    """
    Return betas (T,) float64 from the cosine alpha-bar schedule:
      f(u) = cos(((u / T) + s) / (1 + s) * pi / 2) ** 2  for u = 0..T  (T+1 values)
      alphas_cumprod[i] = f(i+1) / f(0), i = 0..T-1
      betas[i] = 1 - f(i+1) / f(i), clipped to [0, max_beta].
    """
    # TODO
    raise NotImplementedError


def schedule_terms(betas):
    """
    betas: (T,) float64. Return a dict of (T,) float64 tensors:
      betas, alphas = 1 - betas, alphas_cumprod, alphas_cumprod_prev (= 1 at t=0),
      sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod,
      posterior_variance = betas * (1 - ab_prev) / (1 - ab),
      posterior_mean_coef1 = betas * sqrt(ab_prev) / (1 - ab),          # multiplies x0
      posterior_mean_coef2 = (1 - ab_prev) * sqrt(alphas) / (1 - ab).   # multiplies x_t
    """
    # TODO
    raise NotImplementedError
''', r'''
def linear_beta_schedule(T, beta_start=1e-4, beta_end=0.02):
    """Return betas (T,) float64, linearly spaced from beta_start to beta_end (inclusive)."""
    return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)


def cosine_beta_schedule(T, s=0.008, max_beta=0.999):
    """
    Return betas (T,) float64 from the cosine alpha-bar schedule:
      f(u) = cos(((u / T) + s) / (1 + s) * pi / 2) ** 2  for u = 0..T  (T+1 values)
      alphas_cumprod[i] = f(i+1) / f(0), i = 0..T-1
      betas[i] = 1 - f(i+1) / f(i), clipped to [0, max_beta].
    """
    u = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((u / T + s) / (1 + s) * math.pi / 2) ** 2
    betas = 1 - f[1:] / f[:-1]
    return betas.clamp(0, max_beta)


def schedule_terms(betas):
    """
    betas: (T,) float64. Return a dict of (T,) float64 tensors:
      betas, alphas = 1 - betas, alphas_cumprod, alphas_cumprod_prev (= 1 at t=0),
      sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod,
      posterior_variance = betas * (1 - ab_prev) / (1 - ab),
      posterior_mean_coef1 = betas * sqrt(ab_prev) / (1 - ab),          # multiplies x0
      posterior_mean_coef2 = (1 - ab_prev) * sqrt(alphas) / (1 - ab).   # multiplies x_t
    """
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    ab_prev = torch.cat([ab.new_ones(1), ab[:-1]])
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": ab,
        "alphas_cumprod_prev": ab_prev,
        "sqrt_alphas_cumprod": ab.sqrt(),
        "sqrt_one_minus_alphas_cumprod": (1 - ab).sqrt(),
        "posterior_variance": betas * (1 - ab_prev) / (1 - ab),
        "posterior_mean_coef1": betas * ab_prev.sqrt() / (1 - ab),
        "posterior_mean_coef2": (1 - ab_prev) * alphas.sqrt() / (1 - ab),
    }
'''),
    code(r'''
# tests
T = 1000
lin = schedule_terms(linear_beta_schedule(T))
cos_ = schedule_terms(cosine_beta_schedule(T))
for name, tm in [("linear", lin), ("cosine", cos_)]:
    ab = tm["alphas_cumprod"]
    assert ab.shape == (T,) and ab.dtype == torch.float64
    assert (ab[1:] < ab[:-1]).all(), "alpha-bar must be strictly decreasing"
    assert ab[0] > 0.99 and ab[-1] < 1e-3
    assert tm["alphas_cumprod_prev"][0] == 1.0 and same_values(tm["alphas_cumprod_prev"][1:], ab[:-1])
    assert tm["posterior_variance"][0] == 0 and tm["posterior_mean_coef2"][0] == 0
    assert abs(tm["posterior_mean_coef1"][0] - 1) < 1e-9          # beta_0 / (1 - (1 - beta_0)): not bit-exact!
    snr = ab / (1 - ab)
    print(f"{name:6s}: ab[0]={ab[0]:.5f}  ab[T/2]={ab[T // 2]:.4f}  ab[-1]={ab[-1]:.2e}  logSNR range [{snr.log().min():.1f}, {snr.log().max():.1f}]")
assert abs(lin["betas"][0] - 1e-4) < 1e-12 and abs(lin["betas"][-1] - 0.02) < 1e-12
assert abs(lin["alphas_cumprod"][-1] - 4.0e-5) < 1e-5
# cosine: alpha-bar from cumprod(betas) equals f(t+1)/f(0) wherever no clipping happened
u = torch.arange(T + 1, dtype=torch.float64)
f = torch.cos((u / T + 0.008) / 1.008 * math.pi / 2) ** 2
assert is_close(cos_["alphas_cumprod"][:-1], (f[1:] / f[0])[:-1], atol=1e-10)
assert cos_["betas"].max() <= 0.999
# cosine keeps more signal in the middle than linear
assert cos_["alphas_cumprod"][T // 2] > lin["alphas_cumprod"][T // 2]
print("✅ schedules")
'''),
    code(r'''
# worked check 1: iterate the one-step chain and compare with the closed form q(x_t | x_0)
g = torch.Generator().manual_seed(10)
x = torch.full((200_000,), 1.5, dtype=torch.float64)        # x_0 = 1.5 for every sample
betas = lin["betas"]
for s in range(200):                                          # x_s = sqrt(alpha_s) x_{s-1} + sqrt(beta_s) eps_s
    x = (1 - betas[s]).sqrt() * x + betas[s].sqrt() * torch.randn(x.shape, generator=g, dtype=torch.float64)
ab199 = lin["alphas_cumprod"][199]
print(f"after 200 steps: mean {x.mean():.4f} vs sqrt(ab)*1.5 = {ab199.sqrt() * 1.5:.4f};  var {x.var():.4f} vs 1-ab = {1 - ab199:.4f}")
assert abs(x.mean() - ab199.sqrt() * 1.5) < 5e-3 and abs(x.var() - (1 - ab199)) < 5e-3

# worked check 2: how many steps carry almost no signal?
for name, tm in [("linear", lin), ("cosine", cos_)]:
    ab = tm["alphas_cumprod"]
    print(f"{name}: fraction of steps with alpha-bar < 0.01: {(ab < 0.01).double().mean():.3f};  alpha-bar at T/2: {ab[T // 2 - 1]:.3f}")
assert (lin["alphas_cumprod"] < 0.01).double().mean() > 0.3 > 0.1 > (cos_["alphas_cumprod"] < 0.01).double().mean()
# linear endpoint via the log-sum approximation: log ab_{T-1} ~ -sum(beta) - sum(beta^2)/2
approx = math.exp(-(lin["betas"].sum() + 0.5 * (lin["betas"] ** 2).sum()).item())
print(f"linear endpoint: exact {lin['alphas_cumprod'][-1]:.3e}, second-order approximation {approx:.3e}")
assert abs(approx / lin["alphas_cumprod"][-1].item() - 1) < 0.01
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. `extract`: the classic broadcasting shape bug

Each sample has its own timestep `t: (B,)`, coefficient `a[t]: (B,)`, while `x: (B,C,H,W)` (for video, `(B,T,C,H,W)`).
**Broadcasting rule (NumPy/PyTorch).** Shapes are aligned from the **right**; missing leading dims count as size 1; two aligned sizes are compatible iff they are equal or one of them is 1, and the output takes the larger. So `(B,)` vs `(B,C,H,W)` compares `B` with `W`:
- If $W\ne B$ (and neither is 1): an error is raised (good).
- If $W = B$: **silently wrong** (bad): element `[b, c, h, w]` is multiplied by `a[t[w]]`, the coefficient of sample $w$, i.e. coefficients are indexed by **width position** instead of by sample.

The correct approach: reshape to `(B, 1, 1, ..., 1)` with `len(x.shape)` dims. Now the size-`B` axis is aligned with the batch axis and the size-1 axes broadcast over everything else, so element `[b, ...]` gets `a[t[b]]`. Cost: an $O(B)$ gather, no copy of `x`.
'''),
    ex(r'''
def extract(a, t, x_shape):
    """
    a: (T,) tensor of per-timestep coefficients; t: (B,) long timesteps; x_shape: shape of x (B, ...).
    Return a[t] reshaped to (B, 1, ..., 1) with len(x_shape) dims (keeps a's dtype; on t's device).
    """
    # TODO
    raise NotImplementedError
''', r'''
def extract(a, t, x_shape):
    """
    a: (T,) tensor of per-timestep coefficients; t: (B,) long timesteps; x_shape: shape of x (B, ...).
    Return a[t] reshaped to (B, 1, ..., 1) with len(x_shape) dims (keeps a's dtype; on t's device).
    """
    B = t.shape[0]
    out = a.to(t.device).gather(0, t)
    return out.reshape(B, *([1] * (len(x_shape) - 1)))
'''),
    code(r'''
# tests
a = torch.arange(10.)
t = torch.tensor([3, 0, 7, 7])
x = torch.ones(4, 3, 5, 4)                           # W == B == 4: the silent-bug case
e = extract(a, t, x.shape)
assert e.shape == (4, 1, 1, 1)
y = e * x
assert same_values(y[:, 0, 0, 0], torch.tensor([3., 0., 7., 7.])) and same_values(y[1], torch.zeros(3, 5, 4))
wrong = a[t] * x                                     # broadcasts along W instead of B: no error!
assert wrong.shape == x.shape and not same_values(wrong, y)
print("silent bug: a[t]*x[0,0,0] =", wrong[0, 0, 0].tolist(), " (should be all 3.0)")
assert extract(a, t, (4, 2, 8, 3, 16, 16)).shape == (4, 1, 1, 1, 1, 1)    # video (B,T,C,H,W)
assert extract(a, t, (4, 2)).shape == (4, 1)
print("✅ extract")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. Forward noising $q(x_t|x_0)$ and the training loss

Training ($\epsilon$-prediction, the DDPM "simple" loss), with $x_0\sim p_{\text{data}}$:
$$t\sim\mathcal U\{0..T-1\},\ \epsilon\sim\mathcal N(0,I),\ x_t=a_t x_0+\sigma_t\epsilon,\quad \mathcal L_{\text{simple}}=\mathbb E_{x_0,t,\epsilon}\|\epsilon_\theta(x_t,t)-\epsilon\|^2$$
(the code takes the mean over elements instead of the sum over $D$; this only rescales the loss by $1/D$).

Other targets: $x_0$-prediction, or **$v$-prediction**: $v=a_t\,\epsilon-\sigma_t\,x_0$ (Salimans & Ho; numerically well-behaved at both the high-noise and low-noise ends, see §4; common in video models).

### 3.1 What does the $\epsilon$-predictor learn? (denoising score matching)
1. *The MSE minimiser is a conditional mean.* For a fixed $(x_t,t)$, $\mathbb E[\|f-\epsilon\|^2\mid x_t]$ is a quadratic in $f$ minimised at $f=\mathbb E[\epsilon\mid x_t]$ (set the derivative $2(f-\mathbb E[\epsilon|x_t])$ to zero). With enough capacity, $\epsilon_\theta^\*(x_t,t)=\mathbb E[\epsilon\mid x_t]$.
2. *Conditional score.* From $q(x_t\mid x_0)=\mathcal N(a_tx_0,\sigma_t^2I)$: $\nabla_{x_t}\log q(x_t\mid x_0)=-(x_t-a_tx_0)/\sigma_t^2=-\epsilon/\sigma_t$.
3. *Marginal score = posterior average of conditional scores.* With $q_t(x_t)=\int q(x_t|x_0)p(x_0)\,dx_0$,
$$\nabla\log q_t(x_t)=\frac{\int \nabla q(x_t|x_0)\,p(x_0)\,dx_0}{q_t(x_t)}=\int \nabla\log q(x_t|x_0)\,\underbrace{\frac{q(x_t|x_0)p(x_0)}{q_t(x_t)}}_{q(x_0|x_t)}dx_0=\mathbb E\big[-\epsilon/\sigma_t\,\big|\,x_t\big].$$
4. Combining 1 and 3: $\boxed{\epsilon_\theta^\*(x_t,t)=-\sigma_t\,\nabla_{x_t}\log q_t(x_t)}$, i.e. $\hat\epsilon\approx-\sqrt{1-\bar\alpha_t}\,\nabla\log p_t$. The $\epsilon$-loss is therefore denoising score matching (Vincent 2011) with weight $\sigma_t^2$: $\|\epsilon_\theta-\epsilon\|^2=\sigma_t^2\|s_\theta+\epsilon/\sigma_t\|^2$ with $s_\theta=-\epsilon_\theta/\sigma_t$. The same argument gives *Tweedie's formula* $\mathbb E[x_0|x_t]=(x_t+\sigma_t^2\nabla\log q_t(x_t))/a_t$, which is exactly what $\hat x_0$ from $\hat\epsilon$ (§4) computes.

### 3.2 Why the simple loss is a reweighted ELBO
The negative ELBO is a sum of terms $L_{t}=\mathrm{KL}\big(q(x_{t-1}|x_t,x_0)\,\|\,p_\theta(x_{t-1}|x_t)\big)$ (plus a decoder term at the last step). Both are Gaussians with the same fixed covariance $\tilde\beta_tI$ (posterior variance, §5), and for two such Gaussians $\mathrm{KL}=\|\mu_1-\mu_2\|^2/(2\tilde\beta_t)$. Writing both means in $\epsilon$-form (derived in §5), $\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sigma_t}\epsilon\big)$ and $\mu_\theta=\frac{1}{\sqrt{\alpha_t}}\big(x_t-\frac{\beta_t}{\sigma_t}\epsilon_\theta\big)$:
$$L_t=\frac{\beta_t^2}{2\tilde\beta_t\,\alpha_t\,\sigma_t^2}\|\epsilon-\epsilon_\theta\|^2=\underbrace{\frac{\beta_t}{2\alpha_t(1-\bar\alpha_{t-1})}}_{\lambda_t}\|\epsilon-\epsilon_\theta\|^2=\tfrac12\Big(\frac{\mathrm{SNR}(t-1)}{\mathrm{SNR}(t)}-1\Big)\|\epsilon-\epsilon_\theta\|^2$$
(using $\tilde\beta_t=\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$, valid for $t\ge1$; the last equality is checked numerically below). For the linear schedule $\lambda_t$ is largest at the lowest noise levels ($0.60$ at $t=1$, $0.079$ at $t=10$) and only $0.005$–$0.01$ for $t\ge100$; the first 10% of steps carry about 39% of the total weight. So the true ELBO spends much of its effort on nearly imperceptible fine detail. DDPM sets $\lambda_t\equiv1$; relative to the ELBO this **up-weights high-noise steps**, where the coarse structure that dominates perceived quality is decided. It is a *heuristic* with better samples but a worse likelihood bound; any positive weighting has the same minimiser $\mathbb E[\epsilon|x_t]$ per $t$ given infinite capacity, so the weighting only matters for how finite capacity is spent.
'''),
    ex(r'''
def q_sample(x0, t, noise, terms):
    """x_t = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * noise. x0, noise: (B, ...); t: (B,) long.
    Cast coefficients to x0.dtype."""
    # TODO
    raise NotImplementedError


def diffusion_loss(model, x0, t, noise, terms, target="eps"):
    """
    model(x_t, t) -> prediction with x0's shape. target in {"eps", "x0", "v"}:
      eps: noise;  x0: x0;  v: sqrt(ab_t) * noise - sqrt(1 - ab_t) * x0.
    Return the scalar MSE (mean over all elements).
    """
    # TODO
    raise NotImplementedError
''', r'''
def q_sample(x0, t, noise, terms):
    """x_t = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * noise. x0, noise: (B, ...); t: (B,) long.
    Cast coefficients to x0.dtype."""
    sa = extract(terms["sqrt_alphas_cumprod"], t, x0.shape).to(x0.dtype)
    s1 = extract(terms["sqrt_one_minus_alphas_cumprod"], t, x0.shape).to(x0.dtype)
    return sa * x0 + s1 * noise


def diffusion_loss(model, x0, t, noise, terms, target="eps"):
    """
    model(x_t, t) -> prediction with x0's shape. target in {"eps", "x0", "v"}:
      eps: noise;  x0: x0;  v: sqrt(ab_t) * noise - sqrt(1 - ab_t) * x0.
    Return the scalar MSE (mean over all elements).
    """
    x_t = q_sample(x0, t, noise, terms)
    pred = model(x_t, t)
    if target == "eps":
        tgt = noise
    elif target == "x0":
        tgt = x0
    elif target == "v":
        sa = extract(terms["sqrt_alphas_cumprod"], t, x0.shape).to(x0.dtype)
        s1 = extract(terms["sqrt_one_minus_alphas_cumprod"], t, x0.shape).to(x0.dtype)
        tgt = sa * noise - s1 * x0
    else:
        raise ValueError(target)
    return F.mse_loss(pred, tgt)
'''),
    code(r'''
# tests
terms = lin
g = torch.Generator().manual_seed(0)
N = 200_000
x0 = torch.tensor([2.0, -1.0], dtype=torch.float64).expand(N, 2)
t = torch.full((N,), 300)
xt = q_sample(x0, t, torch.randn(N, 2, generator=g, dtype=torch.float64), terms)
ab = terms["alphas_cumprod"][300]
assert is_close(xt.mean(0), ab.sqrt() * x0[0], atol=0.01)
assert is_close(xt.var(0), (1 - ab).expand(2), atol=0.01)
# at the last step x_t is essentially pure noise
xT = q_sample(x0, torch.full((N,), T - 1), torch.randn(N, 2, generator=g, dtype=torch.float64), terms)
assert xT.mean(0).abs().max() < 0.02 and (xT.var(0) - 1).abs().max() < 0.02
# loss targets
B = 8
x0 = torch.randn(B, 3, 4, 4, dtype=torch.float64); noise = torch.randn_like(x0); t = torch.randint(0, T, (B,))
zero = lambda x, t: torch.zeros_like(x)
assert is_close(diffusion_loss(zero, x0, t, noise, terms, "eps"), noise.pow(2).mean())
assert is_close(diffusion_loss(zero, x0, t, noise, terms, "x0"), x0.pow(2).mean())
sa, s1 = extract(terms["sqrt_alphas_cumprod"], t, x0.shape), extract(terms["sqrt_one_minus_alphas_cumprod"], t, x0.shape)
assert is_close(diffusion_loss(zero, x0, t, noise, terms, "v"), (sa * noise - s1 * x0).pow(2).mean())
assert diffusion_loss(lambda x, t: noise, x0, t, noise, terms, "eps") == 0
print("✅ q_sample / diffusion_loss")
'''),
    code(r'''
# worked check of 3.1: for Gaussian data x0 ~ N(m, s^2), q_t = N(a m, a^2 s^2 + sigma^2) and
# E[eps | x_t] = sigma (x_t - a m) / (a^2 s^2 + sigma^2) = -sigma * d/dx log q_t(x_t).
g = torch.Generator().manual_seed(11)
m, s, tt = 0.5, 0.7, 150
a, sig = lin["sqrt_alphas_cumprod"][tt].item(), lin["sqrt_one_minus_alphas_cumprod"][tt].item()
x0 = m + s * torch.randn(400_000, generator=g, dtype=torch.float64)
eps = torch.randn(400_000, generator=g, dtype=torch.float64)
xt = a * x0 + sig * eps
slope_mc = ((xt - xt.mean()) * eps).mean() / xt.var()             # least-squares fit of eps on x_t
slope_score = sig / (a ** 2 * s ** 2 + sig ** 2)                     # from -sigma * grad log q_t
print(f"E[eps|x_t] slope: Monte Carlo {slope_mc:.4f}, -sigma*score {slope_score:.4f}")
assert abs(slope_mc - slope_score) < 5e-3

# worked check of 3.2: the ELBO weight lambda_t in two equivalent forms (t >= 1)
ab, abp, be, al = lin["alphas_cumprod"], lin["alphas_cumprod_prev"], lin["betas"], lin["alphas"]
lam = be[1:] / (2 * al[1:] * (1 - abp[1:]))
snr = ab / (1 - ab)
assert is_close(lam, 0.5 * (snr[:-1] / snr[1:] - 1), atol=1e-10)
# and from the KL formula with the posterior variance: beta^2 / (2 * post_var * alpha * sigma^2)
assert is_close(lam, be[1:] ** 2 / (2 * lin["posterior_variance"][1:] * al[1:] * (1 - ab[1:])), atol=1e-10)
print(f"ELBO weight lambda_t: t=1 {lam[0]:.3f}, t=10 {lam[9]:.3f}, t=100 {lam[99]:.4f}, t=999 {lam[-1]:.4f}  (simple loss uses 1 for all t)")
print(f"share of total ELBO weight on t = 1..99: {lam[:99].sum() / lam.sum():.2f}")
assert lam[0] > 50 * lam[99]
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Conversions between parameterizations: $\epsilon \leftrightarrow x_0 \leftrightarrow v$

Fix $t$ and write $a=a_t=\sqrt{\bar\alpha_t}$, $\sigma=\sigma_t=\sqrt{1-\bar\alpha_t}$ ($a^2+\sigma^2=1$, both $>0$ for every code index), $x_t = a x_0 + \sigma\epsilon$, $v = a\epsilon - \sigma x_0$. All relations are per coordinate.

**$\epsilon\leftrightarrow x_0$.** Solve the single linear equation $x_t=ax_0+\sigma\epsilon$ for the unknown:
$$\hat x_0=\frac{x_t-\sigma\hat\epsilon}{a},\qquad \hat\epsilon=\frac{x_t-a\hat x_0}{\sigma}.$$

**$v\leftrightarrow(x_0,\epsilon)$.** Stack the two definitions:
$$\begin{pmatrix}x_t\\ v\end{pmatrix}=\underbrace{\begin{pmatrix}a&\sigma\\-\sigma&a\end{pmatrix}}_{R}\begin{pmatrix}x_0\\ \epsilon\end{pmatrix},\qquad R^\top R=\begin{pmatrix}a^2+\sigma^2&0\\0&a^2+\sigma^2\end{pmatrix}=I.$$
$R$ is a **rotation** (orthogonal, $\det R=a^2+\sigma^2=1$), so $R^{-1}=R^\top$:
$$\hat x_0 = a\,x_t - \sigma\,\hat v,\qquad \hat\epsilon = \sigma\,x_t + a\,\hat v.$$
Geometric meaning: with $a=\cos\phi$, $\sigma=\sin\phi$, $x_t=\cos\phi\,x_0+\sin\phi\,\epsilon$ and $v=\frac{dx_t}{d\phi}$ is the velocity along the circle. Rotations preserve norms, so $x_t^2+v^2=x_0^2+\epsilon^2$ (tested below).

**Numerics: how a prediction error propagates.** Suppose the network's output is off by $\delta$ and $x_t$ is exact. Differentiate the conversions:
| network predicts | error in $\hat x_0$ | error in $\hat\epsilon$ |
|---|---|---|
| $\hat\epsilon=\epsilon+\delta$ | $-(\sigma/a)\,\delta$ | $\delta$ |
| $\hat x_0=x_0+\delta$ | $\delta$ | $-(a/\sigma)\,\delta$ |
| $\hat v=v+\delta$ | $-\sigma\,\delta$ ($|\sigma|\le1$) | $a\,\delta$ ($|a|\le1$) |

- $\epsilon$-prediction blows up $\hat x_0$ at **high noise**: $\sigma/a=1/\sqrt{\mathrm{SNR}}\approx 1/0.0064\approx 157$ at the end of the linear schedule.
- $x_0$-prediction blows up $\hat\epsilon$ at **low noise**: $a/\sigma\approx 100$ at $t=0$ ($\beta_0=10^{-4}$).
- $v$ never amplifies: both factors are at most 1, because $R$ is orthogonal.

**Implied loss weighting.** Expressed as a multiple of the $x_0$-error $\|\hat x_0-x_0\|^2$ (with $x_t$ fixed): $\|\hat\epsilon-\epsilon\|^2=\mathrm{SNR}\cdot\|\hat x_0-x_0\|^2$ and $\|\hat v-v\|^2=\|\hat\epsilon-\epsilon\|^2/a^2=(1+\mathrm{SNR})\|\hat x_0-x_0\|^2$ (from $\hat v=(\hat\epsilon-\sigma x_t)/a$ and $1/a^2=(1+\mathrm{SNR})/\mathrm{SNR}$). So the three MSE losses have the same per-$t$ minimiser but weight the noise levels differently: $x_0$-loss weight $1$, $\epsilon$-loss weight $\mathrm{SNR}$ (tiny at high noise), $v$-loss weight $1+\mathrm{SNR}$ (never below 1).
'''),
    ex(r'''
def x0_from_eps(x_t, t, eps, terms):
    """x0 = (x_t - sqrt(1-ab_t) * eps) / sqrt(ab_t)."""
    # TODO
    raise NotImplementedError


def eps_from_x0(x_t, t, x0, terms):
    """eps = (x_t - sqrt(ab_t) * x0) / sqrt(1-ab_t)."""
    # TODO
    raise NotImplementedError


def v_from_x0_eps(x0, eps, t, terms):
    """v = sqrt(ab_t) * eps - sqrt(1-ab_t) * x0."""
    # TODO
    raise NotImplementedError


def x0_eps_from_v(x_t, t, v, terms):
    """Return (x0, eps) with x0 = sqrt(ab)*x_t - sqrt(1-ab)*v,  eps = sqrt(1-ab)*x_t + sqrt(ab)*v."""
    # TODO
    raise NotImplementedError
''', r'''
def _ab_coefs(t, x, terms):
    sa = extract(terms["sqrt_alphas_cumprod"], t, x.shape).to(x.dtype)
    s1 = extract(terms["sqrt_one_minus_alphas_cumprod"], t, x.shape).to(x.dtype)
    return sa, s1


def x0_from_eps(x_t, t, eps, terms):
    """x0 = (x_t - sqrt(1-ab_t) * eps) / sqrt(ab_t)."""
    sa, s1 = _ab_coefs(t, x_t, terms)
    return (x_t - s1 * eps) / sa


def eps_from_x0(x_t, t, x0, terms):
    """eps = (x_t - sqrt(ab_t) * x0) / sqrt(1-ab_t)."""
    sa, s1 = _ab_coefs(t, x_t, terms)
    return (x_t - sa * x0) / s1


def v_from_x0_eps(x0, eps, t, terms):
    """v = sqrt(ab_t) * eps - sqrt(1-ab_t) * x0."""
    sa, s1 = _ab_coefs(t, x0, terms)
    return sa * eps - s1 * x0


def x0_eps_from_v(x_t, t, v, terms):
    """Return (x0, eps) with x0 = sqrt(ab)*x_t - sqrt(1-ab)*v,  eps = sqrt(1-ab)*x_t + sqrt(ab)*v."""
    sa, s1 = _ab_coefs(t, x_t, terms)
    return sa * x_t - s1 * v, s1 * x_t + sa * v
'''),
    code(r'''
# tests: round trips in float64
torch.manual_seed(1)
B = 16
x0 = torch.randn(B, 2, 3, 3, dtype=torch.float64); eps = torch.randn_like(x0)
t = torch.randint(0, T, (B,)); t[0], t[1] = 0, T - 1          # include both ends
x_t = q_sample(x0, t, eps, terms)
assert is_close(x0_from_eps(x_t, t, eps, terms), x0, atol=1e-8)
assert is_close(eps_from_x0(x_t, t, x0, terms), eps, atol=1e-8)
v = v_from_x0_eps(x0, eps, t, terms)
x0_v, eps_v = x0_eps_from_v(x_t, t, v, terms)
assert is_close(x0_v, x0, atol=1e-10) and is_close(eps_v, eps, atol=1e-10)
# rotation: norms are preserved per element pair: x_t^2 + v^2 == x0^2 + eps^2
assert is_close(x_t ** 2 + v ** 2, x0 ** 2 + eps ** 2)
# error amplification of x0-from-eps at high noise
err = 1e-3
amp_hi = (x0_from_eps(x_t, t, eps + err, terms) - x0)[1].abs().mean() / err
amp_lo = (x0_from_eps(x_t, t, eps + err, terms) - x0)[0].abs().mean() / err
print(f"eps error amplification into x0: t=0 -> {amp_lo:.3f}x,  t=T-1 -> {amp_hi:.1f}x")
assert amp_hi > 100
print("✅ eps / x0 / v conversions")
'''),
    code(r'''
# worked check of the implied loss weights: perturb the x0 prediction by delta and measure
# the induced eps- and v-errors at fixed x_t; ratios must be SNR and 1 + SNR.
torch.manual_seed(12)
tq = torch.tensor([0, 200, 600, 999])
x0q = torch.randn(4, 5, dtype=torch.float64); epsq = torch.randn_like(x0q)
xtq = q_sample(x0q, tq, epsq, terms)
delta = 1e-3 * torch.randn_like(x0q)
eps_err = eps_from_x0(xtq, tq, x0q + delta, terms) - epsq
v_err = v_from_x0_eps(x0q + delta, eps_from_x0(xtq, tq, x0q + delta, terms), tq, terms) - v_from_x0_eps(x0q, epsq, tq, terms)
snr_q = (terms["alphas_cumprod"] / (1 - terms["alphas_cumprod"]))[tq]
r_eps = eps_err.pow(2).sum(1) / delta.pow(2).sum(1)
r_v = v_err.pow(2).sum(1) / delta.pow(2).sum(1)
for i in range(4):
    print(f"t={tq[i].item():3d}  SNR={snr_q[i]:.3e}  |d eps|^2/|d x0|^2={r_eps[i]:.3e}  |d v|^2/|d x0|^2={r_v[i]:.3e}")
assert is_close(r_eps, snr_q, rtol=1e-6) and is_close(r_v, 1 + snr_q, rtol=1e-6)
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. One DDPM reverse step: posterior $q(x_{t-1}\mid x_t, x_0)$

$$q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_t I),\quad
\tilde\mu_t=\underbrace{\frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t}}_{\text{coef1}}x_0+\underbrace{\frac{(1-\bar\alpha_{t-1})\sqrt{\alpha_t}}{1-\bar\alpha_t}}_{\text{coef2}}x_t,\quad
\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$$

**Derivation (Bayes + completing the square).** All covariances are multiples of $I$, so work with one coordinate.
1. Bayes and the Markov property $q(x_t|x_{t-1},x_0)=q(x_t|x_{t-1})$:
$q(x_{t-1}|x_t,x_0)\propto q(x_t|x_{t-1})\,q(x_{t-1}|x_0)$, as a function of $x_{t-1}$.
2. Take logs (dropping terms without $x_{t-1}$):
$$-\tfrac12\Big[\frac{(x_t-\sqrt{\alpha_t}x_{t-1})^2}{\beta_t}+\frac{(x_{t-1}-\sqrt{\bar\alpha_{t-1}}x_0)^2}{1-\bar\alpha_{t-1}}\Big]=-\tfrac12\Big[A\,x_{t-1}^2-2B\,x_{t-1}\Big]+\text{const},$$
$$A=\frac{\alpha_t}{\beta_t}+\frac{1}{1-\bar\alpha_{t-1}}=\frac{\alpha_t(1-\bar\alpha_{t-1})+\beta_t}{\beta_t(1-\bar\alpha_{t-1})}=\frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})},\qquad B=\frac{\sqrt{\alpha_t}}{\beta_t}x_t+\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0$$
   (numerator of $A$: $\alpha_t-\alpha_t\bar\alpha_{t-1}+1-\alpha_t=1-\bar\alpha_t$).
3. A log-density $-\tfrac12(Ax^2-2Bx)$ is Gaussian with variance $1/A$ and mean $B/A$. Hence $\tilde\beta_t=1/A$ (as above) and
$$\tilde\mu_t=\frac{B}{A}=\frac{\beta_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\Big(\frac{\sqrt{\alpha_t}}{\beta_t}x_t+\frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0\Big)=\text{coef2}\cdot x_t+\text{coef1}\cdot x_0.\ ∎$$
4. *$\epsilon$-form.* Substitute $x_0=(x_t-\sigma_t\epsilon)/\sqrt{\bar\alpha_t}$ and use $\sqrt{\bar\alpha_{t-1}}/\sqrt{\bar\alpha_t}=1/\sqrt{\alpha_t}$: the $x_t$ coefficient becomes $\frac{\beta_t+\alpha_t(1-\bar\alpha_{t-1})}{(1-\bar\alpha_t)\sqrt{\alpha_t}}=\frac{1}{\sqrt{\alpha_t}}$ and the $\epsilon$ coefficient $-\frac{\beta_t\sigma_t}{(1-\bar\alpha_t)\sqrt{\alpha_t}}$, so
$$\tilde\mu_t=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\Big).$$
5. *Boundary* (code index $t=0$, $\bar\alpha_{-1}=1$): coef1 $=\beta_0/(1-\alpha_0)=1$, coef2 $=0$, $\tilde\beta_0=0$: the "previous state" is the data itself, a point mass at $x_0$.

Sanity identities (tested below): averaging over $x_t\sim q(x_t|x_0)$ must give back $q(x_{t-1}|x_0)$, i.e. $\text{coef1}+\text{coef2}\sqrt{\bar\alpha_t}=\sqrt{\bar\alpha_{t-1}}$ (means) and, by the law of total variance, $\text{coef2}^2(1-\bar\alpha_t)+\tilde\beta_t=1-\bar\alpha_{t-1}$.

**Sampling.** The model does not know $x_0$; plug in its estimate $\hat x_0$ (from $\hat\epsilon$, §4): $x_{t-1}=\tilde\mu_t(\hat x_0, x_t)+\sqrt{\tilde\beta_t}\,z$, $z\sim\mathcal N(0,I)$, **with no noise added at $t=0$** ($\tilde\beta_0=0$; adding noise there would leave visible grain in the output). Using $\tilde\beta_t$ as the reverse variance is one of the two choices in DDPM ($\beta_t$ is the other; they are the optimal variances when $x_0$ is a point mass and when $x_0\sim\mathcal N(0,I)$ respectively).

**Oracle testing trick**: if the dataset is a single point $x_0^\*$, then $x_0$ is known given $x_t$, so $\mathbb E[\epsilon|x_t]$ (the optimal predictor, §3.1) is $\epsilon^\*(x_t,t)=(x_t-\sqrt{\bar\alpha_t}x_0^\*)/\sqrt{1-\bar\alpha_t}$. Running the sampler with it must return **exactly** to $x_0^\*$ — a tool for verifying a sampler without training any network. Be precise about what it proves: since the oracle makes $\hat x_0=x_0^\*$ exact at every step and the last step returns $\text{coef1}_0\hat x_0=\hat x_0$ without noise, the full-chain test catches wrong conversions, a timestep mismatch between the model call and the conversion, noise at $t=0$, or NaN at the boundaries, but it **cannot** detect wrong intermediate coefficients. That is why the tests below also check the coefficient identities (a) and the one-step distribution (b).
'''),
    ex(r'''
def q_posterior(x0, x_t, t, terms):
    """Return (mean, var): mean has x_t's shape, var is (B, 1, ..., 1). t: (B,) long."""
    # TODO
    raise NotImplementedError


def p_sample_step(eps_model, x_t, t, terms, noise):
    """
    One DDPM ancestral step. eps_model(x_t, t) -> eps_hat.
    x0_hat = x0_from_eps(...); mean, var = q_posterior(x0_hat, x_t, t);
    return mean + sqrt(var) * noise, but with NO noise where t == 0.
    """
    # TODO
    raise NotImplementedError
''', r'''
def q_posterior(x0, x_t, t, terms):
    """Return (mean, var): mean has x_t's shape, var is (B, 1, ..., 1). t: (B,) long."""
    c1 = extract(terms["posterior_mean_coef1"], t, x_t.shape).to(x_t.dtype)
    c2 = extract(terms["posterior_mean_coef2"], t, x_t.shape).to(x_t.dtype)
    var = extract(terms["posterior_variance"], t, x_t.shape).to(x_t.dtype)
    return c1 * x0 + c2 * x_t, var


def p_sample_step(eps_model, x_t, t, terms, noise):
    """
    One DDPM ancestral step. eps_model(x_t, t) -> eps_hat.
    x0_hat = x0_from_eps(...); mean, var = q_posterior(x0_hat, x_t, t);
    return mean + sqrt(var) * noise, but with NO noise where t == 0.
    """
    eps_hat = eps_model(x_t, t)
    x0_hat = x0_from_eps(x_t, t, eps_hat, terms)
    mean, var = q_posterior(x0_hat, x_t, t, terms)
    nonzero = (t > 0).to(x_t.dtype).reshape(-1, *([1] * (x_t.dim() - 1)))
    return mean + nonzero * var.sqrt() * noise
'''),
    code(r'''
# tests
# (a) analytic: law of total variance -> Var(mean) + post_var == 1 - ab_prev, E[mean] = sqrt(ab_prev) x0
abp, ab_ = terms["alphas_cumprod_prev"], terms["alphas_cumprod"]
lhs = terms["posterior_mean_coef2"] ** 2 * (1 - ab_) + terms["posterior_variance"]
assert is_close(lhs, 1 - abp, atol=1e-12)
assert is_close(terms["posterior_mean_coef1"] + terms["posterior_mean_coef2"] * ab_.sqrt(), abp.sqrt(), atol=1e-12)
# (b) Monte Carlo of the same statement at t = 50
g = torch.Generator().manual_seed(2)
N, tt = 400_000, 50
x0 = torch.full((N, 1), 1.5, dtype=torch.float64); tv = torch.full((N,), tt)
x_t = q_sample(x0, tv, torch.randn(N, 1, generator=g, dtype=torch.float64), terms)
mean, var = q_posterior(x0, x_t, tv, terms)
assert var.shape == (N, 1)
x_prev = mean + var.sqrt() * torch.randn(N, 1, generator=g, dtype=torch.float64)
assert abs(x_prev.mean() - abp[tt].sqrt() * 1.5) < 5e-3 and abs(x_prev.var() - (1 - abp[tt])) < 5e-3
# (c) oracle full DDPM sampling returns exactly x0*
x0_star = torch.tensor([[0.7, -1.2, 2.0]], dtype=torch.float64).expand(4, 3)
oracle = lambda x, t: eps_from_x0(x, t, x0_star, terms)
x = torch.randn(4, 3, generator=g, dtype=torch.float64)
for step in reversed(range(T)):
    x = p_sample_step(oracle, x, torch.full((4,), step), terms, torch.randn(4, 3, generator=g, dtype=torch.float64))
assert is_close(x, x0_star, atol=1e-8)
# (d) t == 0 must not add noise
y = p_sample_step(oracle, x0_star + 0.01, torch.zeros(4, dtype=torch.long), terms, torch.full((4, 3), 100.0, dtype=torch.float64))
assert is_close(y, x0_star, atol=1e-8)
print("✅ q_posterior / p_sample_step (oracle DDPM recovers x0)")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. DDIM

Jump from $t$ to any $t'<t$ (steps can be skipped, e.g. 1000 training steps, 50 sampling steps):
$$\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\hat\epsilon}{\sqrt{\bar\alpha_t}},\qquad
x_{t'}=\sqrt{\bar\alpha_{t'}}\,\hat x_0+\sqrt{1-\bar\alpha_{t'}-\sigma^2}\;\hat\epsilon+\sigma z$$
$$\sigma=\eta\sqrt{\frac{1-\bar\alpha_{t'}}{1-\bar\alpha_t}}\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_{t'}}}$$

**Where the update comes from.** The DDPM loss only ever uses the marginals $q(x_t|x_0)$, never the one-step chain. DDIM therefore looks for *other* reverse kernels with the same marginals. Try the Gaussian family
$$q_\sigma(x_{t'}\mid x_t,x_0)=\mathcal N\Big(\sqrt{\bar\alpha_{t'}}\,x_0+\sqrt{1-\bar\alpha_{t'}-\sigma^2}\;\underbrace{\frac{x_t-\sqrt{\bar\alpha_t}x_0}{\sqrt{1-\bar\alpha_t}}}_{=\epsilon},\ \sigma^2I\Big),\qquad 0\le\sigma^2\le1-\bar\alpha_{t'}.$$
*Claim:* if $x_t\sim q(x_t|x_0)$ then $x_{t'}\sim q(x_{t'}|x_0)=\mathcal N(\sqrt{\bar\alpha_{t'}}x_0,(1-\bar\alpha_{t'})I)$ for **every** admissible $\sigma$.
*Proof:* given $x_0$, the underbraced term is exactly the $\epsilon\sim\mathcal N(0,I)$ that produced $x_t$, so $x_{t'}=\sqrt{\bar\alpha_{t'}}x_0+\sqrt{1-\bar\alpha_{t'}-\sigma^2}\,\epsilon+\sigma z$ with independent $\epsilon,z$: mean $\sqrt{\bar\alpha_{t'}}x_0$, variance $(1-\bar\alpha_{t'}-\sigma^2)+\sigma^2=1-\bar\alpha_{t'}$. ∎
Because only marginals matter, the same trained $\hat\epsilon$ works for any $\sigma$ and for any decreasing subsequence of timesteps. The sampler replaces the unknown $(x_0,\epsilon)$ by the model's $(\hat x_0,\hat\epsilon)$, which gives the update above.

**Special cases.**
1. **$\eta=0$ is deterministic.** Then $\sigma=0$, the update has no $z$, and $x_{t'}$ is a fixed function of $x_t$ (through $\hat\epsilon_\theta(x_t,t)$). Composing the steps gives a deterministic map $x_T\mapsto x_0$: same initial noise → same sample.
   *It is Euler on an ODE.* Divide the update by $\sqrt{\bar\alpha_{t'}}$ and substitute $\hat x_0$:
   $$\frac{x_{t'}}{\sqrt{\bar\alpha_{t'}}}=\frac{x_t}{\sqrt{\bar\alpha_t}}+\big(\gamma_{t'}-\gamma_t\big)\,\hat\epsilon,\qquad \gamma_t:=\sqrt{\tfrac{1-\bar\alpha_t}{\bar\alpha_t}}=\mathrm{SNR}(t)^{-1/2}.$$
   With $y=x/\sqrt{\bar\alpha}$ this is exactly one Euler step of $dy/d\gamma=\hat\epsilon$, the probability-flow ODE in these coordinates. Running the same Euler steps forward in $\gamma$ maps an image to noise (**DDIM inversion**); it is only approximately invertible because each step evaluates $\hat\epsilon$ at the start of the interval, and it becomes exact only as the step size goes to 0.
   *Why the oracle is exact for any step count:* for single-point data $\hat\epsilon=(y-x_0^\*)/\gamma$, so the exact ODE solution has $y-x_0^\*\propto\gamma$, a straight line in $(\gamma,y)$, and Euler integrates straight lines exactly.
2. **$\eta=1$, $t'=t-1$ recovers DDPM exactly.** $\sigma^2=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}(1-\alpha_t)=\tilde\beta_t$. The mean also matches: $1-\bar\alpha_{t-1}-\tilde\beta_t=\frac{(1-\bar\alpha_{t-1})(\alpha_t-\bar\alpha_t)}{1-\bar\alpha_t}$, so $\sqrt{\cdot}=\frac{(1-\bar\alpha_{t-1})\sqrt{\alpha_t}}{\sqrt{1-\bar\alpha_t}}$. Substituting $\hat\epsilon=(x_t-\sqrt{\bar\alpha_t}\hat x_0)/\sigma_t$ gives the $x_t$ coefficient coef2 and the $\hat x_0$ coefficient $\sqrt{\bar\alpha_{t-1}}\big(1-\frac{\alpha_t(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}\big)=\frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t}=$ coef1 (checked numerically below).
3. **Last step.** For $t'=-1$ the convention is $\bar\alpha_{-1}=1$, so $\sigma=0$ and the output is $\hat x_0$.

Cost: one network evaluation per visited timestep, so $n$ sampling steps cost $n$ forwards regardless of $T$.
'''),
    ex(r'''
def ddim_step(x_t, eps, t, t_prev, terms, eta=0.0, noise=None):
    """
    x_t, eps: (B, ...); t, t_prev: python ints with t_prev < t (t_prev = -1 means alpha-bar = 1).
    Return x_{t_prev} per the DDIM update above (noise required iff eta > 0).
    """
    # TODO
    raise NotImplementedError


def ddim_sample(eps_model, x_T, terms, n_steps, eta=0.0, generator=None):
    """
    Timesteps: torch.linspace(T-1, 0, n_steps).round().long() (decreasing), then a final jump to -1.
    eps_model(x, t_batch) with t_batch a (B,) long tensor. Return x_0 estimate, same shape as x_T.
    """
    # TODO
    raise NotImplementedError
''', r'''
def ddim_step(x_t, eps, t, t_prev, terms, eta=0.0, noise=None):
    """
    x_t, eps: (B, ...); t, t_prev: python ints with t_prev < t (t_prev = -1 means alpha-bar = 1).
    Return x_{t_prev} per the DDIM update above (noise required iff eta > 0).
    """
    ab_t = terms["alphas_cumprod"][t].item()
    ab_p = terms["alphas_cumprod"][t_prev].item() if t_prev >= 0 else 1.0
    x0_hat = (x_t - math.sqrt(1 - ab_t) * eps) / math.sqrt(ab_t)
    sigma = eta * math.sqrt((1 - ab_p) / (1 - ab_t)) * math.sqrt(1 - ab_t / ab_p)
    x_prev = math.sqrt(ab_p) * x0_hat + math.sqrt(max(1 - ab_p - sigma ** 2, 0.0)) * eps
    if eta > 0:
        x_prev = x_prev + sigma * noise
    return x_prev


def ddim_sample(eps_model, x_T, terms, n_steps, eta=0.0, generator=None):
    """
    Timesteps: torch.linspace(T-1, 0, n_steps).round().long() (decreasing), then a final jump to -1.
    eps_model(x, t_batch) with t_batch a (B,) long tensor. Return x_0 estimate, same shape as x_T.
    """
    T = terms["alphas_cumprod"].shape[0]
    ts = torch.linspace(T - 1, 0, n_steps).round().long().tolist()
    x = x_T
    B = x.shape[0]
    for i, t in enumerate(ts):
        t_prev = ts[i + 1] if i + 1 < len(ts) else -1
        eps = eps_model(x, torch.full((B,), t, dtype=torch.long))
        noise = torch.randn(x.shape, generator=generator, dtype=x.dtype) if eta > 0 else None
        x = ddim_step(x, eps, t, t_prev, terms, eta, noise)
    return x
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(3)
x0_star = torch.tensor([[0.7, -1.2, 2.0]], dtype=torch.float64).expand(5, 3)
oracle = lambda x, t: eps_from_x0(x, t, x0_star, terms)
for sched in [lin, cos_]:
    for n in [1, 10, 50]:
        xT = torch.randn(5, 3, generator=g, dtype=torch.float64)
        out = ddim_sample(lambda x, t: eps_from_x0(x, t, x0_star, sched), xT, sched, n)
        assert is_close(out, x0_star, atol=1e-6), n
# determinism with eta=0 (non-oracle model)
toy = lambda x, t: 0.5 * x
xT = torch.randn(5, 3, generator=g, dtype=torch.float64)
assert same_values(ddim_sample(toy, xT, terms, 20), ddim_sample(toy, xT, terms, 20))
# eta = 1 and t_prev = t-1: sigma^2 equals the DDPM posterior variance
for t_ in [1, 10, 500, 999]:
    ab_t, ab_p = terms["alphas_cumprod"][t_], terms["alphas_cumprod"][t_ - 1]
    sigma2 = (1 - ab_p) / (1 - ab_t) * (1 - ab_t / ab_p)
    assert is_close(sigma2, terms["posterior_variance"][t_])
# one DDIM step with oracle eps lands exactly on the q(x_{t'}|x0) "same-noise" point
eps = torch.randn(5, 3, generator=g, dtype=torch.float64)
x_t = q_sample(x0_star, torch.full((5,), 700), eps, terms)
x_p = ddim_step(x_t, eps, 700, 300, terms)
assert is_close(x_p, q_sample(x0_star, torch.full((5,), 300), eps, terms), atol=1e-10)
# eta = 1, t_prev = t - 1 is EXACTLY one DDPM ancestral step (same mean and variance), for any eps
z = torch.randn(5, 3, generator=g, dtype=torch.float64)
x_t = torch.randn(5, 3, generator=g, dtype=torch.float64)
for t_ in [1, 37, 500, 999]:
    ddpm = p_sample_step(lambda x, tb: toy(x, tb), x_t, torch.full((5,), t_), terms, z)
    assert is_close(ddim_step(x_t, toy(x_t, None), t_, t_ - 1, terms, eta=1.0, noise=z), ddpm, atol=1e-10), t_
# eta = 0 in (gamma, y) coordinates: y' = y + (gamma' - gamma) * eps
ab_all = terms["alphas_cumprod"]
gam = lambda t_: math.sqrt((1 - ab_all[t_].item()) / ab_all[t_].item())
x_p = ddim_step(x_t, toy(x_t, None), 700, 300, terms)
assert is_close(x_p / ab_all[300].sqrt(), x_t / ab_all[700].sqrt() + (gam(300) - gam(700)) * toy(x_t, None), atol=1e-10)
print("✅ DDIM (oracle recovers x0 with 1/10/50 steps, both schedules)")
'''),
    md(r'''
### 🗣️ How to say it in the interview
> "To test the sampler without training anything, I use a dataset with a single point x0-star. Then the optimal epsilon-predictor is known in closed form: eps-star equals x_t minus sqrt(alpha-bar) x0-star, over sqrt(one minus alpha-bar). Plugging that oracle into DDIM with eta zero must return x0-star exactly, for any number of steps — if it doesn't, I have an indexing or coefficient bug."

> "A classic shape bug: alphas_cumprod[t] has shape (B,), and multiplying it with a (B, C, H, W) tensor broadcasts against the *width* axis. If W happens to equal B, it silently gives the wrong answer, so I always reshape the coefficient to (B, 1, 1, 1)."
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. Classifier-free guidance (CFG)

Training: with probability $p_{\text{uncond}}$ (~10%), replace the condition $c$ with the null condition $\varnothing$ (a learnable null embedding or all zeros), so that **a single network learns both** $\epsilon(x,c)$ and $\epsilon(x,\varnothing)$.
Sampling:
$$\tilde\epsilon = \epsilon(x,\varnothing) + w\,\big(\epsilon(x,c)-\epsilon(x,\varnothing)\big)$$
$w=1$ is the plain conditional model, $w=0$ is unconditional, and $w>1$ strengthens conditioning adherence (at the cost of diversity; too large causes saturation/overexposure). (Some papers write $(1+w)\epsilon_c - w\epsilon_u$, i.e. $w_{\text{here}} = 1+w$; clarify the convention first in the interview.)

**Why this formula: Bayes-rule guidance.** Notation: $p_t(x)$ is the marginal of $x_t$, $p_t(x|c)$ the conditional, $p_t(c|x)$ the posterior of the condition given a noisy input (an implicit classifier).
1. Bayes: $p_t(c|x)=p_t(x|c)\,p(c)/p_t(x)$. Take $\nabla_x\log$; $p(c)$ does not depend on $x$:
$$\nabla_x\log p_t(c|x)=\nabla_x\log p_t(x|c)-\nabla_x\log p_t(x).$$
   So the difference of a conditional and an unconditional score **is** a classifier gradient, without training any classifier.
2. *Classifier guidance* samples the "sharpened" density $p_t^{(w)}(x|c)\propto p_t(x)\,p_t(c|x)^w$, whose score is
$$\nabla\log p_t(x)+w\,\nabla\log p_t(c|x)=(1-w)\nabla\log p_t(x)+w\,\nabla\log p_t(x|c).$$
3. Convert scores to $\epsilon$ with $\hat\epsilon=-\sigma_t\nabla\log p_t$ (§3.1): multiply by $-\sigma_t$ to get $(1-w)\epsilon_u+w\epsilon_c=\epsilon_u+w(\epsilon_c-\epsilon_u)$. ∎
4. *Caveat (fact, not heuristic):* the tilted densities $p_t^{(w)}$ at different $t$ are generally **not** the noised versions of one clean distribution $p_0(x)p_0(c|x)^w$, so plugging $\tilde\epsilon$ into DDIM/DDPM does not sample that distribution exactly. CFG is a well-motivated heuristic, not an exact sampler.

**Worked example (why diversity drops and outputs oversaturate).** Take 1-D Gaussians $p(x)=\mathcal N(0,1)$, $p(x|c)=\mathcal N(\mu,s^2)$ with $s<1$. Then $p^{1-w}p(\cdot|c)^w$ has precision $(1-w)+w/s^2$, hence
$$\text{variance}=\frac{s^2}{w-(w-1)s^2},\qquad\text{mean}=\frac{w\mu}{w-(w-1)s^2}.$$
For $w>1$ the denominator is $w-(w-1)s^2<w$ and $>1$ (since $(w-1)(1-s^2)>0$), so the variance is **below** $s^2$ (less diversity) and the mean **overshoots** $\mu$ (exaggerated class features, the 1-D version of saturated colours). With $\mu=1$, $s=0.5$, $w=3$: variance $0.1$ (vs $0.25$), mean $1.2$ (vs $1$). Checked in the cell after the tests.

**Implementation.** Concatenate cond / uncond into **one batch of size 2B** and do a single forward pass. It is valid because the network treats batch rows independently (no train-mode BatchNorm or other cross-sample layer at inference); it is faster than two passes because one large batch uses the hardware better and launches each kernel once, while the FLOPs are the same ($2\times$ an unguided step).
In a world model, the condition can be action / text / past frames; there are also variants that apply guidance separately to different conditions.
'''),
    ex(r'''
def cfg_combine(eps_uncond, eps_cond, w):
    """Return eps_uncond + w * (eps_cond - eps_uncond)."""
    # TODO
    raise NotImplementedError


def cfg_dropout(cond, null_cond, p, generator=None):
    """
    cond: (B, Dc); null_cond: (Dc,). For each row independently, with probability p replace it by null_cond.
    Use torch.rand(B, generator=generator) < p. Return (new_cond (B, Dc), dropped (B,) bool).
    """
    # TODO
    raise NotImplementedError


def cfg_eps(model, x_t, t, cond, null_cond, w):
    """
    Guided prediction with ONE batched forward of size 2B:
    model(x (2B,...), t (2B,), c (2B, Dc)) -> (2B, ...). First half conditional, second half null.
    """
    # TODO
    raise NotImplementedError
''', r'''
def cfg_combine(eps_uncond, eps_cond, w):
    """Return eps_uncond + w * (eps_cond - eps_uncond)."""
    return eps_uncond + w * (eps_cond - eps_uncond)


def cfg_dropout(cond, null_cond, p, generator=None):
    """
    cond: (B, Dc); null_cond: (Dc,). For each row independently, with probability p replace it by null_cond.
    Use torch.rand(B, generator=generator) < p. Return (new_cond (B, Dc), dropped (B,) bool).
    """
    B = cond.shape[0]
    dropped = torch.rand(B, generator=generator) < p
    new = torch.where(dropped[:, None], null_cond.expand_as(cond), cond)
    return new, dropped


def cfg_eps(model, x_t, t, cond, null_cond, w):
    """
    Guided prediction with ONE batched forward of size 2B:
    model(x (2B,...), t (2B,), c (2B, Dc)) -> (2B, ...). First half conditional, second half null.
    """
    B = x_t.shape[0]
    x2 = torch.cat([x_t, x_t], 0)
    t2 = torch.cat([t, t], 0)
    c2 = torch.cat([cond, null_cond.expand(B, -1)], 0)
    eps_c, eps_u = model(x2, t2, c2).chunk(2, dim=0)
    return cfg_combine(eps_u, eps_c, w)
'''),
    code(r'''
# tests
eu, ec = torch.randn(4, 3), torch.randn(4, 3)
assert is_close(cfg_combine(eu, ec, 0.0), eu) and is_close(cfg_combine(eu, ec, 1.0), ec)
assert is_close(cfg_combine(eu, ec, 3.0), ec + 2 * (ec - eu))
cond = torch.randn(20000, 5); null = torch.zeros(5)
new, dropped = cfg_dropout(cond, null, 0.1, torch.Generator().manual_seed(0))
assert new.shape == cond.shape and dropped.dtype == torch.bool
assert abs(dropped.float().mean() - 0.1) < 0.01
assert same_values(new[dropped], torch.zeros(int(dropped.sum()), 5)) and same_values(new[~dropped], cond[~dropped])
assert cfg_dropout(cond[:10], null, 0.0)[1].sum() == 0 and cfg_dropout(cond[:10], null, 1.0)[1].all()
# batched cfg == two separate forwards
W = torch.randn(5, 3)
model = lambda x, t, c: x * 0.9 + c @ W + t[:, None].float() * 1e-3
x = torch.randn(4, 3); t = torch.randint(0, 1000, (4,)); c = torch.randn(4, 5)
ref = cfg_combine(model(x, t, null.expand(4, -1)), model(x, t, c), 4.0)
assert is_close(cfg_eps(model, x, t, c, null, 4.0), ref, atol=1e-6)
print("✅ CFG")
'''),
    code(r'''
# worked example: guided score for p(x) = N(0, 1), p(x|c) = N(mu, s^2) is linear in x;
# its zero is the mean and minus its slope is the precision of the guided density.
mu, s, w = 1.0, 0.5, 3.0
score_u = lambda x: -x
score_c = lambda x: -(x - mu) / s ** 2
guided = lambda x: score_u(x) + w * (score_c(x) - score_u(x))       # same combination as cfg_combine
slope = guided(1.0) - guided(0.0)                                    # = -precision
mean = -guided(0.0) / slope
var = -1 / slope
print(f"guided density: mean {mean:.3f} (conditional {mu}), variance {var:.3f} (conditional {s ** 2})")
assert abs(mean - w * mu / (w - (w - 1) * s ** 2)) < 1e-12 and abs(var - s ** 2 / (w - (w - 1) * s ** 2)) < 1e-12
assert mean > mu and var < s ** 2
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Rectified flow / flow matching

Straight-line interpolation ($t\in[0,1]$, $t=0$ data, $t=1$ noise, $x_0\sim p_{\text{data}}$ independent of $\epsilon\sim\mathcal N(0,I)$):
$$x_t=(1-t)\,x_0+t\,\epsilon,\qquad \frac{dx_t}{dt}=\epsilon-x_0\quad\Rightarrow\quad \mathcal L=\mathbb E_{t,x_0,\epsilon}\|v_\theta(x_t,t)-(\epsilon-x_0)\|^2$$

**Why regressing on the per-sample velocity is enough.** The per-sample velocity $\epsilon-x_0$ is not a function of $(x_t,t)$ alone (many pairs $(x_0,\epsilon)$ pass through the same $x_t$). Define the *marginal velocity* $u_t(x)=\mathbb E[\epsilon-x_0\mid x_t=x]$.
1. *Same minimiser.* Expand $\|v-(\epsilon-x_0)\|^2=\|v-u_t\|^2+2(v-u_t)\cdot(u_t-(\epsilon-x_0))+\|u_t-(\epsilon-x_0)\|^2$. Conditioning on $x_t$, the cross term has expectation $0$ because $\mathbb E[u_t-(\epsilon-x_0)\mid x_t]=0$, and the last term does not depend on $\theta$. So $\mathcal L=\mathbb E\|v_\theta-u_t(x_t)\|^2+\text{const}$, minimised by $v_\theta^\*=u_t$ (this is the conditional flow matching argument of Lipman et al. 2023).
2. *The ODE with velocity $u_t$ transports the marginals.* The flow $dx/dt=u_t(x)$ started at $x_1\sim p_1=\mathcal N(0,I)$ has marginal $p_t$ at every $t$ (the continuity equation $\partial_tp_t+\nabla\cdot(p_tu_t)=0$ holds for this $u_t$; see Lipman et al. or Liu et al. for the proof). Integrating backwards to $t=0$ therefore produces data samples.

**Sampling.** Start from $x_1\sim\mathcal N(0,I)$ and solve $dx/dt=v_\theta$ from $t=1$ to $0$. Euler with step $\Delta=1/n$: $x_{t-\Delta}=x_t-\Delta\cdot v_\theta(x_t,t)$. Its local error is $\tfrac12\Delta^2\,\|\ddot x\|$, so the global error is $O(\Delta)$ times the path's curvature; a straight path ($\ddot x=0$) is integrated exactly.

- **Relation to diffusion.** Same Gaussian-path family $x_t=a_tx_0+\sigma_t\epsilon$ with $a_t=1-t$, $\sigma_t=t$ (not variance preserving: for unit-variance data $\mathrm{Var}(x_t)=(1-t)^2+t^2$, minimum $\tfrac12$ at $t=\tfrac12$). Its $\mathrm{SNR}=((1-t)/t)^2$, so $\log\mathrm{SNR}=-2\,\mathrm{logit}(t)$. A VP state $a x_0+\sigma\epsilon$ divided by $a+\sigma$ is the rectified-flow state at $t=\sigma/(a+\sigma)$, so the two differ only by a per-time rescaling and a change of time variable.
- **Conversions** (solve $x_t=(1-t)x_0+t\epsilon$, $v=\epsilon-x_0$ for the unknowns): $\hat x_0 = x_t - t\,\hat v$, $\hat\epsilon = x_t + (1-t)\hat v$. Check: $x_t-t(\epsilon-x_0)=(1-t)x_0+t\epsilon-t\epsilon+tx_0=x_0$.
- **Oracle**: for single-point data $x_0^\*$, $\epsilon=(x-(1-t)x_0^\*)/t$ is determined by $x_t=x$, so $v^\*(x,t)=\epsilon-x_0^\*=(x-x_0^\*)/t$. Along a solution $x_t-x_0^\*=t\,c$ for a constant vector $c$ (check: $\dot x=c=(x-x_0^\*)/t$), a straight line, so Euler is **exact** for any number of steps; $t=0$ is never evaluated, so the division is safe. With real data, the *per-sample* paths are straight but the *marginal* ODE paths are curved (where paths from different $x_0$ cross, $u_t$ averages them), so you need several steps, or reflow / distillation to straighten them.
- **Logit-normal $t$** (SD3 and many video models): sample $\mathrm{logit}(t)\sim\mathcal N(m,s^2)$. By the identity above this is exactly a Gaussian over $\log\mathrm{SNR}$ ($\mathcal N(-2m,4s^2)$), concentrating training on intermediate noise levels where the velocity is hardest to predict. At the ends it is easy: for data with a smooth density, $u_t(x)\approx x-\mathbb E[x_0]$ near $t=1$ (since $x_t\approx\epsilon$), and $u_t(x)\approx -x$ near $t=0$ (since $x_t\approx x_0$ and $\mathbb E[\epsilon|x_t]=-t\nabla\log p_t\to0$).
'''),
    ex(r'''
def flow_matching_loss(model, x0, eps, t):
    """
    x0, eps: (B, ...); t: (B,) float in [0, 1]. x_t = (1-t) x0 + t eps (t broadcast over non-batch dims).
    Target velocity = eps - x0. Return scalar MSE of model(x_t, t) vs target.
    """
    # TODO
    raise NotImplementedError


def euler_sample(velocity_fn, x1, n_steps):
    """
    Integrate dx/dt = velocity_fn(x, t_batch) from t=1 to t=0 with n_steps equal Euler steps.
    t_batch is a (B,) tensor (dtype of x1) filled with the current t. Return x at t=0.
    """
    # TODO
    raise NotImplementedError
''', r'''
def flow_matching_loss(model, x0, eps, t):
    """
    x0, eps: (B, ...); t: (B,) float in [0, 1]. x_t = (1-t) x0 + t eps (t broadcast over non-batch dims).
    Target velocity = eps - x0. Return scalar MSE of model(x_t, t) vs target.
    """
    tb = t.reshape(-1, *([1] * (x0.dim() - 1))).to(x0.dtype)
    x_t = (1 - tb) * x0 + tb * eps
    return F.mse_loss(model(x_t, t), eps - x0)


def euler_sample(velocity_fn, x1, n_steps):
    """
    Integrate dx/dt = velocity_fn(x, t_batch) from t=1 to t=0 with n_steps equal Euler steps.
    t_batch is a (B,) tensor (dtype of x1) filled with the current t. Return x at t=0.
    """
    ts = torch.linspace(1.0, 0.0, n_steps + 1, dtype=x1.dtype)
    x = x1
    B = x.shape[0]
    for i in range(n_steps):
        t, t_next = ts[i], ts[i + 1]
        v = velocity_fn(x, t.expand(B))
        x = x - (t - t_next) * v
    return x
'''),
    code(r'''
# tests
torch.manual_seed(4)
x0 = torch.randn(6, 2, 3, dtype=torch.float64); eps = torch.randn_like(x0); t = torch.rand(6, dtype=torch.float64)
zero = lambda x, t: torch.zeros_like(x)
assert is_close(flow_matching_loss(zero, x0, eps, t), (eps - x0).pow(2).mean())
# a model that knows x0 and eps exactly gives zero loss; check the interpolation inside
def check_model(x_t, tt):
    tb = tt[:, None, None]
    assert is_close(x_t, (1 - tb) * x0 + tb * eps)
    return eps - x0
assert flow_matching_loss(check_model, x0, eps, t) == 0
# oracle Euler is exact for a single data point, for any number of steps
x0_star = torch.tensor([[1.0, -2.0]], dtype=torch.float64)
oracle_v = lambda x, tt: (x - x0_star) / tt[:, None]
for n in [1, 3, 20]:
    out = euler_sample(oracle_v, torch.randn(5, 2, dtype=torch.float64), n)
    assert is_close(out, x0_star.expand(5, 2), atol=1e-10), n
print("✅ flow_matching_loss / euler_sample")
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. End-to-end: train a 2D flow matching model in a few seconds on CPU

Data: a mixture of two Gaussians, centers $(\pm2, 0)$, std 0.3. Model: a small MLP with input $[x, t]$.
Check: sample mean ≈ 0, std in the $x$ direction ≈ $2.02$, std in the $y$ direction ≈ 0.3, and both modes are covered (no mode collapse).
Where 2.02 comes from (law of total variance, mode $m\in\{\pm2\}$ equally likely): $\mathrm{Var}(x_1)=\mathbb E[\mathrm{Var}(x_1|m)]+\mathrm{Var}(\mathbb E[x_1|m])=0.3^2+\mathrm{Var}(m)=0.09+4$, so $\mathrm{std}=\sqrt{4.09}\approx2.02$. Mean and std alone could be matched by a single broad Gaussian, which is why the test also checks that most samples lie near a mode and that the two modes get roughly equal mass.
'''),
    ex(r'''
class VelocityMLP(nn.Module):
    """
    v_theta(x, t): x (B, dim), t (B,) -> (B, dim).
    Input = cat([x, t[:, None]], -1); MLP: Linear(dim+1, hidden) -> SiLU -> Linear(hidden, hidden) -> SiLU -> Linear(hidden, dim).
    Store it as self.net (nn.Sequential).
    """
    def __init__(self, dim=2, hidden=128):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, t):
        # TODO
        raise NotImplementedError
''', r'''
class VelocityMLP(nn.Module):
    """
    v_theta(x, t): x (B, dim), t (B,) -> (B, dim).
    Input = cat([x, t[:, None]], -1); MLP: Linear(dim+1, hidden) -> SiLU -> Linear(hidden, hidden) -> SiLU -> Linear(hidden, dim).
    Store it as self.net (nn.Sequential).
    """
    def __init__(self, dim=2, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x, t):
        return self.net(torch.cat([x, t[:, None].to(x.dtype)], dim=-1))
'''),
    code(r'''
# train (a few seconds on CPU)
torch.manual_seed(0)
def sample_data(n):
    sign = torch.randint(0, 2, (n,)).float() * 2 - 1
    return torch.stack([2.0 * sign, torch.zeros(n)], 1) + 0.3 * torch.randn(n, 2)

net = VelocityMLP(2, 128)
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
t0 = time.time()
for step in range(1500):
    x0 = sample_data(256)
    loss = flow_matching_loss(net, x0, torch.randn_like(x0), torch.rand(256))
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        print(f"step {step:4d}  loss {loss.item():.3f}")
print(f"train time {time.time() - t0:.1f}s")

with torch.no_grad():
    samples = euler_sample(net, torch.randn(4000, 2), 50)
data = sample_data(4000)
print("data   mean", data.mean(0).numpy().round(2), " std", data.std(0).numpy().round(2))
print("sample mean", samples.mean(0).numpy().round(2), " std", samples.std(0).numpy().round(2))
assert samples.mean(0).abs().max() < 0.3
assert abs(samples[:, 0].std() - 2.02) < 0.3 and samples[:, 1].std() < 0.6
near_mode = ((samples[:, 0].abs() - 2).abs() < 0.9).float().mean()
frac_right = (samples[:, 0] > 0).float().mean()
print(f"fraction near a mode {near_mode:.2f}, fraction in right mode {frac_right:.2f}")
assert near_mode > 0.8 and 0.35 < frac_right < 0.65
print("✅ toy flow matching model matches the data distribution")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Autoregressive token sampling: temperature / top-k / top-p

When sampling from a discrete-token world model (e.g. tokenize frames into VQ codes, then do next-token prediction). Notation: logits $z\in\mathbb R^V$ for a vocabulary of size $V$, $p_i=\mathrm{softmax}(z)_i=e^{z_i}/\sum_je^{z_j}$.
- **Temperature** $\tau>0$: $p^{(\tau)}_i\propto\exp(z_i/\tau)$. Limits: for $\tau\to0$ the ratio $p^{(\tau)}_i/p^{(\tau)}_{i^\*}=e^{(z_i-z_{i^\*})/\tau}\to0$ for every $i$ with $z_i<z_{i^\*}=\max z$, so the distribution concentrates on the argmax (greedy; uniform over ties); for $\tau\to\infty$ all $z_i/\tau\to0$, so it tends to uniform. $\tau=1$ is the model's distribution. $\tau=0$ needs a special case (division by zero), implemented as argmax.
- **Top-k (definition)**: keep the indices whose logit is $\ge z_{(k)}$, the $k$-th largest value; set the others to $-\infty$. With ties at the $k$-th value this keeps more than $k$ tokens (our convention). Since $z\mapsto z/\tau$ is strictly increasing for $\tau>0$, the kept set does not depend on the temperature.
- **Top-p / nucleus (definition)**: sort probabilities in descending order $p_{(1)}\ge p_{(2)}\ge\dots$, let $C_j=\sum_{i\le j}p_{(i)}$, and keep the first $k^\*=\min\{j: C_j\ge p\}$ tokens (the **smallest prefix** with mass $\ge p$).
  *Implementation and proof:* `remove = (cumsum - probs) >= p` removes sorted position $j$ iff $C_{j-1}\ge p$ (the mass **before** it already suffices). Since $C$ is non-decreasing, $C_{j-1}\ge p\iff j-1\ge k^\*\iff j>k^\*$, so exactly the first $k^\*$ tokens are kept. Consequences: position 1 has $C_0=0<p$ and is **always kept** (even when $p$ is tiny), and the token that crosses $p$ (position $k^\*$) is included. Unlike top-k, the kept set depends on the temperature (it is computed on $p^{(\tau)}$).
- **Renormalisation**: after filtering, the softmax of the masked logits gives $\Pr(i)=p_i/\sum_{j\in S}p_j$ for $i$ in the kept set $S$ (in the test: $0.5/(0.5+0.3)=0.625$).
- Order (HF convention): temperature → top-k → top-p → softmax → multinomial.
- Filter by setting **logits to $-\infty$** ($e^{-\infty}=0$ exactly). Setting a logit to 0 does *not* remove the token ($e^0=1$), and zeroing probabilities after the softmax requires a renormalisation step.
'''),
    ex(r'''
def top_k_filter(logits, k):
    """logits (..., V). Keep the k largest per row (ties with the k-th value kept), set the rest to -inf."""
    # TODO
    raise NotImplementedError


def top_p_filter(logits, p):
    """
    logits (..., V). Keep the smallest set of highest-probability tokens whose cumulative prob >= p;
    the most likely token is always kept. Others -> -inf. Must work for unsorted logits.
    """
    # TODO
    raise NotImplementedError


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """
    logits (B, V) -> token ids (B,) long. temperature == 0 -> argmax (greedy).
    Otherwise: logits / temperature -> top_k -> top_p -> softmax -> torch.multinomial(..., 1, generator=generator).
    """
    # TODO
    raise NotImplementedError
''', r'''
def top_k_filter(logits, k):
    """logits (..., V). Keep the k largest per row (ties with the k-th value kept), set the rest to -inf."""
    k = min(k, logits.shape[-1])
    kth = logits.topk(k, dim=-1).values[..., -1:]                   # (..., 1)
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits, p):
    """
    logits (..., V). Keep the smallest set of highest-probability tokens whose cumulative prob >= p;
    the most likely token is always kept. Others -> -inf. Must work for unsorted logits.
    """
    sorted_logits, idx = logits.sort(dim=-1, descending=True)
    probs = sorted_logits.softmax(-1)
    cum = probs.cumsum(-1)
    remove_sorted = (cum - probs) >= p                                # mass BEFORE this token already >= p
    remove = torch.zeros_like(remove_sorted).scatter(-1, idx, remove_sorted)
    return logits.masked_fill(remove, float("-inf"))


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, generator=None):
    """
    logits (B, V) -> token ids (B,) long. temperature == 0 -> argmax (greedy).
    Otherwise: logits / temperature -> top_k -> top_p -> softmax -> torch.multinomial(..., 1, generator=generator).
    """
    if temperature == 0:
        return logits.argmax(-1)
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_filter(logits, top_k)
    if top_p is not None:
        logits = top_p_filter(logits, top_p)
    probs = logits.softmax(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
'''),
    code(r'''
# tests
probs = torch.tensor([[0.05, 0.5, 0.15, 0.3], [0.25, 0.25, 0.25, 0.25]])
logits = probs.log()
kept = lambda l: torch.isfinite(l)
assert kept(top_p_filter(logits, 0.75))[0].tolist() == [False, True, False, True]   # 0.5 + 0.3 >= 0.75
assert kept(top_p_filter(logits, 0.85))[0].tolist() == [False, True, True, True]    # needs 0.95
assert kept(top_p_filter(logits, 1e-4))[0].tolist() == [False, True, False, False]  # first always kept
assert kept(top_p_filter(logits, 1.0))[0].all()
assert kept(top_p_filter(logits, 0.6))[1].sum() == 3                                 # uniform row: 0.75 >= 0.6
assert kept(top_k_filter(logits, 2))[0].tolist() == [False, True, False, True]
assert kept(top_k_filter(logits, 10)).all()
# sampling
assert same_values(sample_next_token(logits, temperature=0), torch.tensor([1, 0]))
g = torch.Generator().manual_seed(0)
draws = sample_next_token(logits[:1].expand(20000, 4), top_k=2, generator=g)
assert set(draws.unique().tolist()) == {1, 3}
assert abs((draws == 1).float().mean() - 0.5 / 0.8) < 0.02
draws = sample_next_token(logits[:1].expand(20000, 4), top_p=0.75, generator=g)
assert set(draws.unique().tolist()) == {1, 3}
cold = sample_next_token(logits[:1].expand(5000, 4), temperature=0.05, generator=g)
assert (cold == 1).float().mean() > 0.99
hot = sample_next_token(logits[:1].expand(20000, 4), temperature=100.0, generator=g)
assert abs((hot == 0).float().mean() - 0.25) < 0.03                                 # nearly uniform
print("✅ temperature / top-k / top-p sampling")
'''),

    # ------------------------------------------------------------------ 11
    md(r'''
## 11. Video tensor operations: spatiotemporal patchify

Video $(B,T,C,H,W)$ → each patch has size $(p_t,p_h,p_w)$ → token sequence $(B,N,p_tp_hp_wC)$, $N=\frac{T}{p_t}\frac{H}{p_h}\frac{W}{p_w}$.
Steps:
1. `reshape` splits each axis into (number of blocks, within-block): $(B,\ n_t,p_t,\ C,\ n_h,p_h,\ n_w,p_w)$
2. `permute` to $(B,\ n_t,n_h,n_w,\ p_t,p_h,p_w,C)$ — token order is $(t,h,w)$ raster, feature order is $(p_t,p_h,p_w,C)$
3. `reshape` to $(B,N,p_tp_hp_wC)$ (after permute the tensor is non-contiguous, so you must use `reshape`)

Unpatchify is the exact inverse: reshape back to 8 dims, apply the inverse permutation, then reshape.

**Index map (what "correct" means).** With $n_t=T/p_t$ etc., token $n$ and feature $f$ correspond to
$$n=(i_t\,n_h+i_h)\,n_w+i_w,\qquad f=\big((j_t\,p_h+j_h)\,p_w+j_w\big)\,C+c,$$
and hold the video element $x[b,\ i_tp_t+j_t,\ c,\ i_hp_h+j_h,\ i_wp_w+j_w]$, with block indices $i_\cdot$ and within-block offsets $j_\cdot$. Why step 1 is right: in row-major order, splitting an axis of length $T$ into $(n_t,p_t)$ by `reshape` gives index $(i_t,j_t)$ with $t=i_tp_t+j_t$, i.e. **blocks first, offsets second**. Splitting it as $(p_t,n_t)$ would instead give $t=j_t\,n_t+i_t$, a strided (non-contiguous) selection: same shape, wrong content.
Worked shape example (the test): $(B,T,C,H,W)=(2,4,3,8,12)$, $(p_t,p_h,p_w)=(2,4,3)$ gives $N=2\cdot2\cdot4=16$ tokens of $2\cdot4\cdot3\cdot3=72$ features.

**Pitfalls**:
- A direct `x.reshape(B, N, -1)` has the right shape, but row-major flattening of $(T,C,H,W)$ makes each "token" a run of consecutive elements along $W$ (then $H$, …), not a spatiotemporal block.
- Getting the (number of blocks, within-block) order backwards when splitting axes also fails silently (see above).
- After `permute` the strides no longer describe a contiguous layout, so `view` raises an error; `reshape` copies when necessary (one $O(BTCHW)$ copy).

Always test by taking out one patch and comparing it with the corresponding slice of the original video.
'''),
    ex(r'''
def patchify_video(x, pt, ph, pw):
    """
    x: (B, T, C, H, W) with T % pt == H % ph == W % pw == 0 (assert).
    Return (B, N, pt*ph*pw*C), N = (T/pt)*(H/ph)*(W/pw); tokens ordered (t, h, w) raster;
    features within a token ordered (pt, ph, pw, C).
    """
    # TODO
    raise NotImplementedError


def unpatchify_video(tokens, video_shape, pt, ph, pw):
    """tokens (B, N, pt*ph*pw*C), video_shape = (T, C, H, W). Exact inverse of patchify_video."""
    # TODO
    raise NotImplementedError
''', r'''
def patchify_video(x, pt, ph, pw):
    """
    x: (B, T, C, H, W) with T % pt == H % ph == W % pw == 0 (assert).
    Return (B, N, pt*ph*pw*C), N = (T/pt)*(H/ph)*(W/pw); tokens ordered (t, h, w) raster;
    features within a token ordered (pt, ph, pw, C).
    """
    B, T, C, H, W = x.shape
    assert T % pt == 0 and H % ph == 0 and W % pw == 0, "video dims must be divisible by patch size"
    nt, nh, nw = T // pt, H // ph, W // pw
    x = x.reshape(B, nt, pt, C, nh, ph, nw, pw)
    x = x.permute(0, 1, 4, 6, 2, 5, 7, 3)                  # (B, nt, nh, nw, pt, ph, pw, C)
    return x.reshape(B, nt * nh * nw, pt * ph * pw * C)


def unpatchify_video(tokens, video_shape, pt, ph, pw):
    """tokens (B, N, pt*ph*pw*C), video_shape = (T, C, H, W). Exact inverse of patchify_video."""
    T, C, H, W = video_shape
    B = tokens.shape[0]
    nt, nh, nw = T // pt, H // ph, W // pw
    x = tokens.reshape(B, nt, nh, nw, pt, ph, pw, C)
    x = x.permute(0, 1, 4, 7, 2, 5, 3, 6)                  # (B, nt, pt, C, nh, ph, nw, pw)
    return x.reshape(B, T, C, H, W)
'''),
    code(r'''
# tests
torch.manual_seed(5)
B, T_, C, H, W = 2, 4, 3, 8, 12
pt, ph, pw = 2, 4, 3
vid = torch.randn(B, T_, C, H, W)
tok = patchify_video(vid, pt, ph, pw)
nt, nh, nw = T_ // pt, H // ph, W // pw
assert tok.shape == (B, nt * nh * nw, pt * ph * pw * C)
# token n = (it * nh + ih) * nw + iw must contain exactly that spatiotemporal block
for (b, it, ih, iw) in [(0, 0, 0, 0), (1, 1, 1, 3), (0, 1, 0, 2)]:
    n = (it * nh + ih) * nw + iw
    block = vid[b, it * pt:(it + 1) * pt, :, ih * ph:(ih + 1) * ph, iw * pw:(iw + 1) * pw]   # (pt, C, ph, pw)
    assert same_values(tok[b, n], block.permute(0, 2, 3, 1).reshape(-1))
assert same_values(unpatchify_video(tok, (T_, C, H, W), pt, ph, pw), vid)
assert not same_values(vid.reshape(B, nt * nh * nw, -1), tok)          # the naive reshape is wrong
try:
    patchify_video(torch.randn(1, 3, 3, 8, 12), 2, 4, 3); raise RuntimeError("should assert")
except AssertionError:
    pass
print("✅ patchify / unpatchify video")
'''),
    md(r'''
### 3D positional encoding
- **Factorized learned**: a spatial table $(n_hn_w, D)$ + a temporal table $(n_t, D)$, added via broadcasting: `temporal[:, None, :] + spatial[None, :, :]` → $(n_t, n_hn_w, D)$ → reshape to $(N,D)$; row $i_t\,n_hn_w+s$ equals `temporal[i_t] + spatial[s]` because reshape flattens row-major. Parameters drop from $N\cdot D$ to $(n_t+n_hn_w)D$. A longer video only needs more temporal rows, but those rows were never trained, so in practice you train on the longest length you need or interpolate the table.
- **Fixed 3D sincos**: split $D$ into three equal parts and apply 1D sincos to the $t,h,w$ coordinates separately, then concat. Each 1D part needs an even width (sin and cos halves), hence $D\equiv0\pmod 6$. Frequencies $w_i=\text{base}^{-2i/d}$ form a geometric sequence, so one part resolves both small and large coordinate differences, and $\langle e(p),e(q)\rangle=\sum_i\cos((p-q)w_i)$ depends only on the offset $p-q$.
- **3D RoPE**: likewise, split the head dim into three parts and rotate each separately (commonly used in modern video DiTs).
The token order must match the patchify order (here $(t,h,w)$ raster, `meshgrid(indexing="ij")`).
'''),
    code(r'''
def sincos_1d(pos, dim, base=10000.0):
    """pos: (N,) float -> (N, dim) = cat([sin(pos*w), cos(pos*w)]), w_i = base^(-2i/dim)."""
    assert dim % 2 == 0
    w = base ** (-torch.arange(dim // 2, dtype=torch.float64) * 2 / dim)
    ang = pos.to(torch.float64)[:, None] * w[None, :]
    return torch.cat([ang.sin(), ang.cos()], dim=-1).float()

# worked example: factorized learned embeddings via broadcasting
nt, nh, nw, D = 3, 2, 4, 8
temporal = torch.randn(nt, D); spatial = torch.randn(nh * nw, D)
pe = (temporal[:, None, :] + spatial[None, :, :]).reshape(nt * nh * nw, D)
assert same_values(pe[1 * nh * nw + 5], temporal[1] + spatial[5])
print("factorized PE", tuple(pe.shape))
'''),
    ex(r'''
def pos_embed_3d(nt, nh, nw, dim):
    """
    Fixed 3D sincos embedding, (nt*nh*nw, dim) float32, dim % 6 == 0 (assert).
    Row n corresponds to (it, ih, iw) in (t, h, w) raster order (same as patchify_video).
    Row = cat([sincos_1d(it, dim/3), sincos_1d(ih, dim/3), sincos_1d(iw, dim/3)]).
    """
    # TODO
    raise NotImplementedError
''', r'''
def pos_embed_3d(nt, nh, nw, dim):
    """
    Fixed 3D sincos embedding, (nt*nh*nw, dim) float32, dim % 6 == 0 (assert).
    Row n corresponds to (it, ih, iw) in (t, h, w) raster order (same as patchify_video).
    Row = cat([sincos_1d(it, dim/3), sincos_1d(ih, dim/3), sincos_1d(iw, dim/3)]).
    """
    assert dim % 6 == 0
    d = dim // 3
    gt, gh, gw = torch.meshgrid(torch.arange(nt), torch.arange(nh), torch.arange(nw), indexing="ij")
    return torch.cat([sincos_1d(gt.reshape(-1), d), sincos_1d(gh.reshape(-1), d), sincos_1d(gw.reshape(-1), d)], dim=-1)
'''),
    code(r'''
# tests
nt, nh, nw, D = 3, 4, 5, 24
pe = pos_embed_3d(nt, nh, nw, D)
assert pe.shape == (nt * nh * nw, D) and pe.dtype == torch.float32
idx = lambda it, ih, iw: (it * nh + ih) * nw + iw
assert same_values(pe[idx(2, 1, 3), :8], sincos_1d(torch.tensor([2.]), 8)[0])
assert same_values(pe[idx(2, 1, 3), 8:16], sincos_1d(torch.tensor([1.]), 8)[0])
assert same_values(pe[idx(2, 1, 3), 16:], sincos_1d(torch.tensor([3.]), 8)[0])
# tokens of the same frame share the temporal part; all rows distinct
assert same_values(pe[idx(1, 0, 0), :8], pe[idx(1, 3, 4), :8])
assert torch.unique(pe, dim=0).shape[0] == nt * nh * nw
# combine with patchify output
tok = patchify_video(torch.randn(2, 6, 3, 16, 20), 2, 4, 4)
assert (tok @ torch.randn(tok.shape[-1], D) + pos_embed_3d(3, 4, 5, D)).shape == (2, 60, D)
print("✅ pos_embed_3d")
'''),

    # ------------------------------------------------------------------ 12
    md(r'''
## 12. Frame-wise vs causal temporal processing

- **Frame-wise**: fold the time axis into the batch, $(B,T,C,H,W)\to(BT,C,H,W)$, process each frame with a 2D network (e.g. an image VAE encoder), then reshape back. No information flows between frames.
- **Causal temporal**: convolution along time sees only the past: `Conv3d` pads **only at the front by $k_t-1$** in the time dimension (symmetric padding in the spatial dimensions).
  This way the output at frame $t$ depends only on frames $\le t$ — autoregressive world models / causal video VAEs (e.g. MAGVIT-v2, the Cosmos tokenizer) need this property in order to encode frame by frame and stream inference.
  *Proof.* After front-padding, padded index $\tau$ holds original frame $\tau-(k_t-1)$ (zeros for negative indices). A stride-1 conv with no temporal padding computes output $t$ from padded indices $t,\dots,t+k_t-1$, i.e. original frames $t-k_t+1,\dots,t$. The output length is $(T+k_t-1)-k_t+1=T$. Stacking $L$ such layers keeps causality and gives a temporal receptive field of $L(k_t-1)+1$ frames.
  A regular Conv3d with symmetric padding $\lfloor k_t/2\rfloor$ reads frames $t-\lfloor k_t/2\rfloor..t+\lfloor k_t/2\rfloor$ and so **leaks the future**.
- The argument order of `F.pad` starts from the **last dimension**: `(W_left, W_right, H_top, H_bottom, T_front, T_back)`.
'''),
    ex(r'''
def apply_framewise(fn, x):
    """x: (B, T, C, H, W); fn maps (N, C, H, W) -> (N, C', H', W'). Return (B, T, C', H', W')."""
    # TODO
    raise NotImplementedError


class CausalConv3d(nn.Module):
    """
    Input/output layout (B, C, T, H, W). kernel = (kt, kh, kw) with odd kh, kw.
    self.conv = nn.Conv3d(c_in, c_out, kernel, padding=(0, kh//2, kw//2)).
    forward: left-pad time by kt-1 (zeros) with F.pad, then conv. Output has the same T, H, W.
    """
    def __init__(self, c_in, c_out, kernel=(3, 3, 3)):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x):
        # TODO
        raise NotImplementedError
''', r'''
def apply_framewise(fn, x):
    """x: (B, T, C, H, W); fn maps (N, C, H, W) -> (N, C', H', W'). Return (B, T, C', H', W')."""
    B, T = x.shape[:2]
    y = fn(x.reshape(B * T, *x.shape[2:]))
    return y.reshape(B, T, *y.shape[1:])


class CausalConv3d(nn.Module):
    """
    Input/output layout (B, C, T, H, W). kernel = (kt, kh, kw) with odd kh, kw.
    self.conv = nn.Conv3d(c_in, c_out, kernel, padding=(0, kh//2, kw//2)).
    forward: left-pad time by kt-1 (zeros) with F.pad, then conv. Output has the same T, H, W.
    """
    def __init__(self, c_in, c_out, kernel=(3, 3, 3)):
        super().__init__()
        kt, kh, kw = kernel
        self.kt = kt
        self.conv = nn.Conv3d(c_in, c_out, kernel, padding=(0, kh // 2, kw // 2))

    def forward(self, x):
        x = F.pad(x, (0, 0, 0, 0, self.kt - 1, 0))          # (W_l, W_r, H_t, H_b, T_front, T_back)
        return self.conv(x)
'''),
    code(r'''
# tests
torch.manual_seed(6)
conv2d = nn.Conv2d(3, 5, 3, padding=1, stride=2)
x = torch.randn(2, 4, 3, 8, 8)
y = apply_framewise(conv2d, x)
assert y.shape == (2, 4, 5, 4, 4)
assert is_close(y[1, 2], conv2d(x[1, 2:3])[0], atol=1e-6)
cc = CausalConv3d(3, 4, (3, 3, 3))
v = torch.randn(1, 3, 6, 8, 8)                           # (B, C, T, H, W)
out = cc(v)
assert out.shape == (1, 4, 6, 8, 8)
v2 = v.clone(); v2[:, :, 3] += torch.randn(3, 8, 8)    # perturb frame 3
out2 = cc(v2)
assert is_close(out[:, :, :3], out2[:, :, :3])                 # past unaffected
assert not is_close(out[:, :, 3], out2[:, :, 3])
assert not is_close(out[:, :, 5], out2[:, :, 5])               # frame 5 sees 3,4,5
assert is_close(out[:, :, 0], cc(v[:, :, :1])[:, :, 0], atol=1e-6)   # streaming: first frame alone
# contrast: a symmetric-padded Conv3d leaks the future
sym = nn.Conv3d(3, 4, 3, padding=1)
assert not is_close(sym(v)[:, :, 2], sym(v2)[:, :, 2])
print("✅ apply_framewise / CausalConv3d")
'''),

    # ------------------------------------------------------------------ 13
    md(r'''
## 13. World model autoregressive rollout (sliding context window)

The inference loop of an interactive world model:
```
frames = init_frames                      # (B, T0, C, H, W)
for k in range(K):
    ctx = frames[:, -L:]                  # only the most recent L frames
    nxt = step(ctx, actions[:, k])        # (B, C, H, W)
    frames = append(frames, nxt)
```
Key points:
- The context length is capped at $L$ (memory / compute / the length seen during training); when $T_0<L$, the context first grows and then stays fixed.
- Generated frames become later inputs → **error accumulation / drift**.
- In real systems, `step` may internally be multi-step diffusion denoising, combined with a KV cache (compute KV only for the new frame and drop old frames beyond the window).
- Copy cost (in frames copied): concatenating onto the **entire** history at step $k$ copies $T_0+k$ frames, so $K$ steps cost $\sum_{k<K}(T_0+k)=KT_0+K(K-1)/2=O(K^2)$. Keeping only the last $L$ frames (as the solution does) makes each step $O(L)$, total $O(KL)$; a preallocated ring buffer avoids the copies entirely (but then the window must be read in the right order).
'''),
    ex(r'''
def rollout(step_fn, init_frames, actions, context_len):
    """
    step_fn(ctx (B, L', C, H, W), action (B, A)) -> next frame (B, C, H, W), with L' = min(context_len, #frames so far).
    init_frames: (B, T0, C, H, W), T0 >= 1; actions: (B, K, A).
    Return the K generated frames (B, K, C, H, W). The context for step k is the LAST context_len frames
    of [init_frames, generated frames 0..k-1].
    """
    # TODO
    raise NotImplementedError
''', r'''
def rollout(step_fn, init_frames, actions, context_len):
    """
    step_fn(ctx (B, L', C, H, W), action (B, A)) -> next frame (B, C, H, W), with L' = min(context_len, #frames so far).
    init_frames: (B, T0, C, H, W), T0 >= 1; actions: (B, K, A).
    Return the K generated frames (B, K, C, H, W). The context for step k is the LAST context_len frames
    of [init_frames, generated frames 0..k-1].
    """
    K = actions.shape[1]
    history = init_frames[:, -context_len:]                  # keep only what can ever be used
    outs = []
    for k in range(K):
        nxt = step_fn(history, actions[:, k])
        outs.append(nxt)
        history = torch.cat([history, nxt[:, None]], dim=1)[:, -context_len:]
    return torch.stack(outs, dim=1)
'''),
    code(r'''
# tests: frames are labelled by their global index so we can check exactly which frames were in context
B, C, H, W, A = 2, 1, 2, 2, 3
def make_frames(idxs):
    return torch.tensor(idxs, dtype=torch.float32)[None, :, None, None, None].expand(B, len(idxs), C, H, W).clone()

for T0, L, K in [(5, 3, 6), (2, 4, 5), (1, 1, 4)]:
    seen = []
    def step(ctx, action):
        assert ctx.dim() == 5 and ctx.shape[0] == B and ctx.shape[2:] == (C, H, W) and action.shape == (B, A)
        seen.append(ctx[0, :, 0, 0, 0].tolist())
        return ctx[:, -1] + 1 + 0 * action.sum()           # next index
    gen = rollout(step, make_frames(list(range(T0))), torch.randn(B, K, A), L)
    assert gen.shape == (B, K, C, H, W)
    assert gen[0, :, 0, 0, 0].tolist() == list(range(T0, T0 + K))
    for k, ctx_ids in enumerate(seen):
        n = T0 + k                                         # frames available before step k
        assert ctx_ids == list(range(max(0, n - L), n)), (T0, L, k, ctx_ids)
# actions are used per step: a step function that returns the action (broadcast) as the frame
acts = torch.arange(B * 4 * A, dtype=torch.float32).view(B, 4, A)
gen = rollout(lambda ctx, a: a[:, :1, None, None].expand(B, C, H, W), make_frames([0]), acts, 2)
assert same_values(gen[:, :, 0, 0, 0], acts[:, :, 0])
print("✅ rollout with sliding context window")
'''),
    md(r'''
### Teacher forcing vs rollout (exposure bias)
- **Teacher forcing**: during training, the input at each step is the **ground-truth** history → the error at each step is just a single-step error.
- **Rollout / inference**: the input is the frames the model **generated itself** → train/test distribution mismatch (exposure bias), errors accumulate, showing up as drift, blur, color shift, and objects disappearing.
- Mitigations: add noise to context frames during training (noise augmentation / "diffusion forcing" with an independent noise level per frame), scheduled sampling, run short rollouts during training and compute the loss on the rollout results (requires gradient truncation / BPTT), self-forcing, and longer training context.

**General error recursion.** True dynamics $x_{k+1}=Ax_k$, model $\hat A=A+E$. Teacher forcing at step $k+1$ predicts $\hat Ax_k$, error $Ex_k$: a **single-step** error that never accumulates. Rollout keeps its own state $\hat x_k$; with $e_k=\hat x_k-x_k$, $e_0=0$:
$$e_{k+1}=\hat A\hat x_k-Ax_k=\hat A\,e_k+E\,x_k\quad\Rightarrow\quad e_k=\sum_{j=0}^{k-1}\hat A^{\,k-1-j}E\,x_j .$$
The rollout error is a sum of $k$ propagated one-step errors. If $\|\hat A\|\le1$ and $\|x_j\|$ stays bounded, $\|e_k\|\le k\,\|E\|\max_j\|x_j\|$, which grows **at most linearly**. If $\hat A$ has spectral radius $>1$, it can grow **exponentially**. This is exposure bias in miniature: the model is trained only on inputs $x_k$ but at test time is fed $\hat x_k$.

**Exact example below.** True $A=R_\theta$ (a 2-D rotation), model $\hat A=R_{\theta+\delta}$, $\|x_0\|=1$. Rotations commute and preserve norms, so
- teacher forcing: $\|R_{\theta+\delta}x_k-R_\theta x_k\|=\|(R_\delta-I)x_k\|=2\sin(\delta/2)$ for every $k$ (constant, $\approx\delta$);
- rollout: $\|R_{\theta+\delta}^kx_0-R_\theta^kx_0\|=\|(R_{k\delta}-I)x_0\|=2\sin(k\delta/2)$ (growing, $\approx k\delta$ while $k\delta\ll1$).
  Here $\|(R_\phi-I)u\|=2|\sin(\phi/2)|\,\|u\|$ is the chord length for rotating a unit vector by angle $\phi$.
With $\delta=0.02$, step 50 gives $2\sin(0.5)\approx0.96$ versus $2\sin(0.01)\approx0.02$, a ratio of about 48.
'''),
    ex(r'''
def tf_vs_rollout_errors(A_true, A_model, x0, K):
    """
    A_true, A_model: (d, d); x0: (B, d). True trajectory x_{k+1} = x_k @ A_true.T, k = 0..K-1.
    Teacher forcing prediction for step k+1: x_k(true) @ A_model.T.
    Rollout prediction: xhat_0 = x0, xhat_{k+1} = xhat_k @ A_model.T.
    Return (tf_err, ro_err), each (K,): mean over batch of the L2 error at steps 1..K.
    """
    # TODO
    raise NotImplementedError
''', r'''
def tf_vs_rollout_errors(A_true, A_model, x0, K):
    """
    A_true, A_model: (d, d); x0: (B, d). True trajectory x_{k+1} = x_k @ A_true.T, k = 0..K-1.
    Teacher forcing prediction for step k+1: x_k(true) @ A_model.T.
    Rollout prediction: xhat_0 = x0, xhat_{k+1} = xhat_k @ A_model.T.
    Return (tf_err, ro_err), each (K,): mean over batch of the L2 error at steps 1..K.
    """
    x_true, x_hat = x0, x0
    tf_err, ro_err = [], []
    for _ in range(K):
        nxt_true = x_true @ A_true.T
        tf_pred = x_true @ A_model.T                          # uses ground-truth input
        x_hat = x_hat @ A_model.T                             # uses its own previous output
        tf_err.append((tf_pred - nxt_true).norm(dim=-1).mean())
        ro_err.append((x_hat - nxt_true).norm(dim=-1).mean())
        x_true = nxt_true
    return torch.stack(tf_err), torch.stack(ro_err)
'''),
    code(r'''
# tests
rot = lambda th: torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=torch.float64)
x0 = torch.randn(64, 2, dtype=torch.float64)
x0 = x0 / x0.norm(dim=-1, keepdim=True)
tf, ro = tf_vs_rollout_errors(rot(0.3), rot(0.32), x0, 50)
assert tf.shape == ro.shape == (50,)
assert is_close(tf[0], ro[0])
assert is_close(tf, tf[0].expand(50), atol=1e-10)       # teacher-forcing error stays constant
assert is_close(ro, 2 * torch.sin(0.02 * torch.arange(1, 51, dtype=torch.float64) / 2), atol=1e-10)
print(f"step 1: tf {tf[0]:.4f} ro {ro[0]:.4f} | step 50: tf {tf[-1]:.4f} ro {ro[-1]:.4f}")
assert ro[-1] > 30 * tf[-1]
print("✅ teacher forcing vs rollout error")
'''),

    # ------------------------------------------------------------------ 14
    md(r'''
## 14. EMA of model weights

$$\theta_{\text{ema}}\leftarrow d\,\theta_{\text{ema}}+(1-d)\,\theta,\qquad d\approx0.999\text{–}0.9999$$
Diffusion / flow models **almost always sample with EMA weights** (sample quality is noticeably better). Unrolling $n$ steps:
$$\theta_{\text{ema}}^{(n)}=d^n\theta^{(0)}+(1-d)\sum_{i=1}^{n}d^{\,n-i}\theta^{(i)}$$
*Derivation:* induction on $n$; if the formula holds for $n-1$, then $d\,\theta_{\text{ema}}^{(n-1)}+(1-d)\theta^{(n)}=d^n\theta^{(0)}+(1-d)\sum_{i=1}^{n-1}d^{\,n-i}\theta^{(i)}+(1-d)d^{0}\theta^{(n)}$. ✓ The weights sum to one: $d^n+(1-d)\sum_{j=0}^{n-1}d^j=d^n+(1-d^n)=1$, so the EMA is a weighted average of iterates (a convex combination for $0\le d\le1$).

**Window size, precisely.** The weight on an iterate $j$ steps old is $(1-d)d^j$, a geometric distribution with mean age $\sum_j j(1-d)d^j=d/(1-d)\approx1/(1-d)$ and half-life $\ln2/(-\ln d)\approx0.69/(1-d)$ steps. For $d=0.999$ that is a mean age of about 1000 steps and a half-life of about 693.

Implementation notes:
- The shadow is an **independent copy** (`detach().clone()`), not a reference; the update is done in place under `torch.no_grad()` with `lerp_` / `mul_().add_()` (`s.lerp_(p, 1-d)` computes $s+(1-d)(p-s)=ds+(1-d)p$).
- Buffers (BN running stats) are usually copied directly rather than EMA'd.
- **Why warmup is needed.** The initial weights keep weight $d^n$ after $n$ updates. With $d=0.9999$ and $n=10^4$ steps that is $e^{-1}\approx0.37$, so the "average" is still 37% random initialisation. Warmup $d_{\text{eff}}=\min(d, \frac{1+n}{10+n})$ starts with a small decay ($0.1$ at $n=0$, $0.5$ at $n=8$) and lets $d_{\text{eff}}$ approach $d$ only once enough iterates exist.
- At sampling time, copy the EMA weights into an eval model; in distributed training the EMA is identical on every rank (the parameters are already synchronized).
'''),
    ex(r'''
class EMA:
    """
    self.decay = decay
    self.shadow = {name: param.detach().clone() for name, param in model.named_parameters()}
    update(model): shadow = decay * shadow + (1 - decay) * param  (in place, no grad)
    copy_to(model): copy shadow values into model's parameters (in place).
    """
    def __init__(self, model, decay=0.999):
        # TODO
        raise NotImplementedError

    def update(self, model):
        # TODO
        raise NotImplementedError

    def copy_to(self, model):
        # TODO
        raise NotImplementedError
''', r'''
class EMA:
    """
    self.decay = decay
    self.shadow = {name: param.detach().clone() for name, param in model.named_parameters()}
    update(model): shadow = decay * shadow + (1 - decay) * param  (in place, no grad)
    copy_to(model): copy shadow values into model's parameters (in place).
    """
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters()}

    @torch.no_grad()
    def update(self, model):
        for n, p in model.named_parameters():
            self.shadow[n].lerp_(p.detach(), 1 - self.decay)     # s + (1-d)(p - s) = d s + (1-d) p

    @torch.no_grad()
    def copy_to(self, model):
        for n, p in model.named_parameters():
            p.copy_(self.shadow[n])
'''),
    code(r'''
# tests vs the closed-form formula
torch.manual_seed(7)
model = nn.Linear(3, 2).double()
d = 0.9
ema = EMA(model, decay=d)
theta0 = {n: p.detach().clone() for n, p in model.named_parameters()}
history = []
opt = torch.optim.SGD(model.parameters(), lr=0.1)
for i in range(5):
    loss = model(torch.randn(8, 3, dtype=torch.float64)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    history.append({n: p.detach().clone() for n, p in model.named_parameters()})
    ema.update(model)
n_steps = len(history)
for name in theta0:
    expected = d ** n_steps * theta0[name] + (1 - d) * sum(d ** (n_steps - 1 - i) * history[i][name] for i in range(n_steps))
    assert is_close(ema.shadow[name], expected, atol=1e-12), name
# shadow is an independent copy
w_before = ema.shadow["weight"].clone()
with torch.no_grad():
    model.weight.add_(100.0)
assert same_values(ema.shadow["weight"], w_before)
# copy_to writes into a separate eval model
eval_model = copy.deepcopy(model)
ema.copy_to(eval_model)
assert same_values(eval_model.weight, ema.shadow["weight"]) and not same_values(eval_model.weight, model.weight)
# decay = 0 -> shadow == params ; decay = 1 -> frozen
e0 = EMA(model, 0.0); e1 = EMA(model, 1.0)
with torch.no_grad():
    model.bias.mul_(-2)
e0.update(model); e1.update(model)
assert same_values(e0.shadow["bias"], model.bias) and not same_values(e1.shadow["bias"], model.bias)
print("✅ EMA")
'''),
    md(r'''
### ⚠️ Common pitfalls (summary)
- `a[t] * x` without reshape → broadcasts onto the last dimension (silently wrong when W==B).
- A float64 schedule coefficient times a float32 `x` → the result is **promoted to float64** (silently slower, inconsistent dtype); use `extract(...).to(x.dtype)`.
- Timestep off-by-one: $\bar\alpha_{t-1}$ should be 1 at $t=0$; the last DDPM step ($t=0$) adds no noise.
- Training uses integers $t\in[0,T-1]$, but the time embedding / model input sometimes uses $t/T$; training and sampling must be consistent.
- Recovering $\hat x_0$ from $\hat\epsilon$ amplifies errors at the high-noise end; many implementations clip $\hat x_0$ to $[-1,1]$ (for images).
- CFG: the null condition used in dropout must be **the same one** at training and sampling time; watch the guidance formula convention ($w$ vs $1+w$).
- top-p that drops "the token that crosses p" or also removes the first token (with tiny $p$ you get an empty set → softmax over all -inf → NaN).
- Getting the (number of blocks, within-block) axis-splitting order backwards in patchify reshape; using `view` after permute.
- Causal conv with symmetric padding → future information leaks (training loss looks great, inference collapses).
- EMA shadow stores a reference rather than a copy; or is updated inside a graph with gradients.

### 🗣️ How to say it in the interview
> "For the autoregressive rollout I keep a sliding window of the last L frames. Before writing the loop, I'll label each frame by its global index so the test can check exactly which frames were in the context at every step — including the warm-up case where we have fewer than L frames."

> "Teacher forcing feeds ground-truth history, so the per-step error stays flat; at inference the model consumes its own outputs, so errors compound — that's exposure bias. Common mitigations are noise augmentation on the context frames, training on short self-generated rollouts, and per-frame independent noise levels as in diffusion forcing."
'''),

    # ------------------------------------------------------------------ Q&A
    md(r'''
## Interview follow-up Q&A

**Q1. Why can the diffusion training objective be simplified to an MSE on predicting the noise?**
<details><summary>Answer</summary>
Each term in the ELBO is $\mathrm{KL}(q(x_{t-1}|x_t,x_0)\|p_\theta(x_{t-1}|x_t))$. Both are Gaussians with the same fixed covariance $\tilde\beta_tI$, so the KL is $\|\tilde\mu_t-\mu_\theta\|^2/(2\tilde\beta_t)$. Writing both means in $\epsilon$-form, $\mu=\frac{1}{\sqrt{\alpha_t}}(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon)$, the mean difference is $\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}(\epsilon_\theta-\epsilon)$, so the term is $\lambda_t\|\epsilon-\epsilon_\theta\|^2$ with $\lambda_t=\frac{\beta_t}{2\alpha_t(1-\bar\alpha_{t-1})}=\tfrac12(\mathrm{SNR}(t-1)/\mathrm{SNR}(t)-1)$ (§3.2). DDPM replaces $\lambda_t$ by 1 (the "simple" loss). Relative to the ELBO this up-weights high-noise steps, and empirically it gives better samples at the cost of a worse likelihood bound. For each $t$ the minimiser is the same, $\mathbb E[\epsilon|x_t]$, and by the score identity (§3.1) $\mathbb E[\epsilon|x_t]=-\sqrt{1-\bar\alpha_t}\,\nabla\log p_t(x_t)$, so the loss is also denoising score matching with weight $\sigma_t^2$.
</details>

**Q2. How do you choose among $\epsilon$-prediction, $x_0$-prediction, and $v$-prediction?**
<details><summary>Answer</summary>
The three are information-equivalent: given $x_t$ and $t$, each determines the others by an invertible linear map (§4). They differ in two ways.
1. *Implicit loss weighting.* In units of the $x_0$-error, the $\epsilon$-MSE has weight $\mathrm{SNR}(t)$, the $x_0$-MSE weight $1$, and the $v$-MSE weight $1+\mathrm{SNR}(t)$.
2. *Error amplification.*
   - $\epsilon$-prediction: converting to $\hat x_0$ multiplies the error by $\sigma/a=\mathrm{SNR}^{-1/2}$, which is huge at high noise and infinite at zero terminal SNR.
   - $x_0$-prediction: converting to $\hat\epsilon$ multiplies the error by $a/\sigma$, which is huge at low noise; there the target is also nearly the input itself.
   - $v$: the map is a rotation, so errors are never amplified (factors $\le1$).

That is why $v$ suits zero-terminal-SNR schedules and progressive distillation (where the student must predict well at very few, very noisy steps). Many video models use $v$ or the flow-matching velocity.
</details>

**Q3. Why can DDIM skip steps? Why is $\eta=0$ deterministic?**
<details><summary>Answer</summary>
The DDPM loss depends only on the marginals $q(x_t|x_0)$. DDIM builds a family of non-Markovian processes, indexed by $\sigma$, with exactly these marginals for any decreasing subsequence of timesteps. The proof is one line: $x_{t'}=\sqrt{\bar\alpha_{t'}}x_0+\sqrt{1-\bar\alpha_{t'}-\sigma^2}\,\epsilon+\sigma z$ has variance $1-\bar\alpha_{t'}$. So the same trained $\epsilon_\theta$ can be used with any number of steps.

When $\eta=0$, $\sigma=0$ and the update has no random term, so $x_T\mapsto x_0$ is a deterministic function. In the coordinates $y=x/\sqrt{\bar\alpha}$, $\gamma=\mathrm{SNR}^{-1/2}$ the update is exactly an Euler step $y'=y+(\gamma'-\gamma)\hat\epsilon$ of the probability-flow ODE $dy/d\gamma=\hat\epsilon$. Running the same steps in the other direction encodes an image into noise (DDIM inversion), which is exact only in the limit of small steps. With $\eta=1$ and consecutive steps it reproduces the DDPM ancestral step exactly.
</details>

**Q4. Why does CFG work? What does it cost?**
<details><summary>Answer</summary>
By Bayes' rule $\nabla\log p_t(c|x)=\nabla\log p_t(x|c)-\nabla\log p_t(x)$. Hence $\epsilon_u + w(\epsilon_c-\epsilon_u)$, multiplied by $-1/\sigma_t$, is the score $\nabla\log p_t(x) + w\nabla\log p_t(c|x)$ of the tilted density $p_t(x)p_t(c|x)^w$. This is classifier guidance with an implicit classifier, and it puts more mass where the condition is likely, improving condition adherence.

It is a heuristic: the tilted densities at different noise levels are not one consistent diffusion, so the sampler does not exactly sample $p_0(x)p_0(c|x)^w$.

Costs:
- Diversity drops. In the 1-D Gaussian example of §7, the variance shrinks from $s^2$ to $s^2/(w-(w-1)s^2)$.
- The mean overshoots, to $w\mu/(w-(w-1)s^2)>\mu$. That is the mechanism behind oversaturated colours and artifacts at large $w$.
- Each step needs two forward passes (batch 2B), which doubles compute; guidance distillation removes this.
</details>

**Q5. How are flow matching and diffusion related? Why is it popular?**
<details><summary>Answer</summary>
Both use Gaussian paths $x_t=a_tx_0+\sigma_t\epsilon$ and learn a quantity that determines the marginal velocity or score. Rectified flow uses $a_t=1-t$, $\sigma_t=t$ with target velocity $\epsilon-x_0$. The regression onto the per-sample velocity has the marginal velocity $\mathbb E[\epsilon-x_0|x_t]$ as its minimiser, because the cross term vanishes in conditional expectation (§8).

A VP diffusion state divided by $a+\sigma$ is a rectified-flow state at time $\sigma/(a+\sigma)$, so the two differ only in time parameterisation and scaling, and the parameterisations convert into each other.

Advantages:
- Simple formulation, with no $\bar\alpha$ bookkeeping.
- Straight per-sample paths, so the marginal paths tend to be less curved than VP paths and few-step Euler errs less. Marginal paths are still curved in general, since $u_t$ averages crossing paths.
- Reflow and distillation straighten the paths further.
- Logit-normal $t$ sampling is simply a Gaussian over $\log\mathrm{SNR}$.

Used by SD3 and many video models.
</details>

**Q6. Why do video world models often use frame-causal attention + intra-frame diffusion rather than pure token-level autoregression?**
<details><summary>Answer</summary>
A frame can have hundreds or thousands of tokens, and pure token-level AR would need that many serial decoding steps per frame, so latency is too high (interactive use needs real time). Frame-level autoregression + parallel intra-frame denoising (diffusion/flow, just a few steps) makes per-frame latency depend only on the number of denoising steps; the frame-causal mask guarantees dependence only on past frames and actions, enabling streaming generation, and the KV of past frames can be cached. Downsides: intra-frame diffusion needs multiple steps, and exposure bias must be handled (context noising, etc.).
</details>

**Q7. Interactive world model inference is slow; how do you speed it up?**
<details><summary>Answer</summary>
Reduce the number of denoising steps (distillation: consistency / progressive / DMD / shortcut models), KV-cache past frames (only possible with frame-causal attention), limit the context with a sliding window, GQA, larger patches / a video tokenizer with stronger compression (fewer tokens per frame), guidance distillation to remove CFG's 2x overhead, quantization and fused kernels (FlashAttention).
</details>

**Q8. What happens with top-p sampling when $p$ is very small? What is the difference between top-k and top-p?**
<details><summary>Answer</summary>
In a correct implementation, $p\to0$ degenerates to greedy: the kept count is $k^\*=\min\{j:C_j\ge p\}$, and for $p\le p_{(1)}$ that is 1, so only the highest-probability token is kept. An incorrect implementation, for example `remove = cumsum > p`, deletes even the first token when $p_{(1)}>p$, leaving all logits at $-\infty$; the softmax is then $0/0$, i.e. NaN.

Top-k keeps a fixed number of tokens regardless of the distribution's shape. When the distribution is sharp it keeps junk tokens; when it is flat it truncates too aggressively. Top-p keeps the smallest set covering mass $p$, so the number kept adapts to the entropy. Top-k is invariant to temperature; top-p is not.
</details>

**Q9. How do you choose the EMA decay? Why is EMA especially important for diffusion?**
<details><summary>Answer</summary>
The weights are geometric, with mean age $d/(1-d)\approx1/(1-d)$ steps. Use 0.999 (window of about 1k steps) when total training steps are few and 0.9999 (about 10k) for long training. The window should be a small fraction of training, otherwise the average includes stale early weights. Use warmup early on: the initialization keeps weight $d^n$, which is 37% after $10^4$ steps at $d=0.9999$. The diffusion loss is very noisy (random $t$ and $\epsilon$), so the parameters jitter around the optimum; EMA acts as averaging over iterates (Polyak averaging), reducing variance and significantly improving sample quality (FID). There is also post-hoc EMA (EDM2), which selects the EMA length after training.
</details>

**Q10. How do you do action conditioning when training a video diffusion model?**
<details><summary>Answer</summary>
Common approaches: (1) add the action embedding to the timestep embedding and modulate every layer through adaLN (DiT style); (2) concatenate it into the sequence as extra tokens; (3) cross-attention. When each frame has a corresponding action, make sure the generation of frame $t$ sees only actions $\le t$ (causal). During training you can also apply dropout to the action to support CFG (action guidance).
</details>
'''),
]
