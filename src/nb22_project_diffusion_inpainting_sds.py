from build import md, code, ex

CELLS = [
    md(r'''
# 22 · Project: Train a Conditional Diffusion Model from Scratch → Inpainting → SDS

This chapter walks through a classic diffusion project end to end: **train a class-conditional diffusion model → inpaint with it → inpaint with Score Distillation Sampling (SDS)**. The structure below is the common shape of such projects (for example, a take-home on MNIST):

| Project part | Corresponding exercise here |
|---|---|
| Model (noise prediction network, conditioned on `t` and class `y`) | §1.2 `TinyUNet` (GroupNorm + time/class embedding + skip) |
| `diffusion_forward` / `compute_loss` / training loop | §1.3 (with CFG label dropout, loss logging and curve) |
| `sample_from_model` (grid of 4 samples per class) | §1.4 (DDPM ancestral sampling + classifier-free guidance) |
| `inpaint_with_diffusion_model` | §2 (replacement method + RePaint resampling) |
| `sds_loss` / `inpaint_with_sds` (DreamFusion's SDS, optimizing a single 2D image only) | §3 |

So that **training finishes in a few minutes on CPU**, we do not use MNIST but a procedurally generated 16×16 "glyph" dataset (4 classes: horizontal bar, vertical bar, cross, box; random position/size). The method and code structure are identical to the MNIST/GPU version; §4 explains how to migrate to MNIST + a Colab GPU.

**Learning goals**
1. Write a clean conditional UNet (time embedding, class embedding, a null class for CFG).
2. Correctly implement forward diffusion, the ε-prediction loss, DDPM sampling, and CFG.
3. Understand and implement two kinds of inpainting: **replacing the known region during sampling** (replacement / RePaint) and **optimization-based SDS**.
4. Be able to explain why the SDS gradient "skips the UNet Jacobian", and the roles of t-annealing, CFG scale, and the known-region constraint.
5. Meet the usual project requirements: log the loss, plot the convergence curve, write the reflection paragraph, and keep the code quality high.

**Estimated time**: 3–4 hours (the first training run takes about 6–7 minutes on CPU; afterwards the model is loaded directly from `checkpoints/`).
'''),
    code(r'''
import math, time
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt

torch.manual_seed(0)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(max(1, torch.get_num_threads()))
print("torch", torch.__version__, "| device", device)

IMG = 16            # image size
NUM_CLASSES = 4     # 0: horizontal bar, 1: vertical bar, 2: plus, 3: square ring
NULL_CLASS = NUM_CLASSES   # extra embedding index = "no label" (for classifier-free guidance)
CLASS_NAMES = ["hbar", "vbar", "plus", "ring"]
CKPT_DIR = Path("checkpoints"); CKPT_DIR.mkdir(exist_ok=True)
'''),
    md(r'''
## 0. Toy dataset (given code)

Like MNIST: single channel, value range $[-1, 1]$ (background −1, strokes +1), with class labels. `make_glyphs` samples fresh data on every call, so it amounts to an infinite dataset.
'''),
    code(r'''
def make_glyphs(n, generator=None):
    """Return x: (n, 1, IMG, IMG) in [-1, 1], y: (n,) long in [0, NUM_CLASSES)."""
    g = generator
    y = torch.randint(0, NUM_CLASSES, (n,), generator=g)
    cy = 7.5 + torch.randint(-2, 3, (n,), generator=g).float()
    cx = 7.5 + torch.randint(-2, 3, (n,), generator=g).float()
    half_len = 3.5 + torch.randint(0, 3, (n,), generator=g).float()
    r = torch.arange(IMG).float()
    yy, xx = torch.meshgrid(r, r, indexing="ij")                       # (IMG, IMG)
    dy = (yy[None] - cy[:, None, None]).abs()                          # (n, IMG, IMG)
    dx = (xx[None] - cx[:, None, None]).abs()
    L = half_len[:, None, None]
    hbar = (dy <= 1.0) & (dx <= L)
    vbar = (dx <= 1.0) & (dy <= L)
    cheb = torch.maximum(dx, dy)
    ring = (cheb <= L) & (cheb >= L - 1.5)
    yb = y[:, None, None]
    img = torch.where(yb == 0, hbar, torch.where(yb == 1, vbar, torch.where(yb == 2, hbar | vbar, ring)))
    return (img.float() * 2 - 1)[:, None], y

x_demo, y_demo = make_glyphs(8, torch.Generator().manual_seed(0))
fig, axes = plt.subplots(1, 8, figsize=(10, 1.6))
for a, img, lab in zip(axes, x_demo, y_demo):
    a.imshow(img[0] * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1); a.set_title(CLASS_NAMES[lab], fontsize=8); a.axis("off")
plt.show()
print(x_demo.shape, x_demo.min().item(), x_demo.max().item())
'''),
    md(r'''
### 0.1 Small classifier for evaluation (given code)
Generation quality has no ground truth; a common approach is to use a **pretrained classifier** to judge whether a sample looks like the requested class ("classifier accuracy", a poor man's FID). Trains in 300 steps, a few seconds.
'''),
    code(r'''
def train_eval_classifier(steps=300, seed=0):
    torch.manual_seed(seed)
    clf = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        nn.Linear(32, NUM_CLASSES)).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=3e-3)
    for _ in range(steps):
        x, y = make_glyphs(128)
        x = x + 0.1 * torch.randn_like(x)                         # a bit of robustness to imperfect samples
        loss = F.cross_entropy(clf(x.to(device)), y.to(device))
        opt.zero_grad(); loss.backward(); opt.step()
    clf.eval()
    xv, yv = make_glyphs(512, torch.Generator().manual_seed(1))
    with torch.no_grad():
        acc = (clf(xv.to(device)).argmax(1).cpu() == yv).float().mean().item()
    return clf, acc

clf, clf_acc = train_eval_classifier()
print(f"eval classifier accuracy on clean data: {clf_acc:.3f}")
assert clf_acc > 0.95

@torch.no_grad()
def class_accuracy(x, y):
    return (clf(x.to(device)).argmax(1).cpu() == y.cpu()).float().mean().item()
'''),
    md(r'''
---
# Part 1 · Conditional diffusion model

## 1.1 Noise schedule

**Notation.** An image is a vector $x\in\mathbb R^{D}$ ($D = 1\cdot16\cdot16 = 256$ here; in code it has shape `(1, H, W)`, and a batch is `(B, 1, H, W)`). Clean data is $x_0\sim p_{\text{data}}$. The forward (noising) process is a Markov chain with per-step variances $\beta_t\in(0,1)$ and $\alpha_t := 1-\beta_t$:
$$q(x_t\mid x_{t-1}) = \mathcal N\big(\sqrt{\alpha_t}\,x_{t-1},\ \beta_t I\big),\qquad\text{i.e.}\quad x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,z_t,\ \ z_t\sim\mathcal N(0,I)\ \text{i.i.d.}$$
Write $\bar\alpha_t := \prod_{s\le t}\alpha_s$ and $\sigma_t := \sqrt{1-\bar\alpha_t}$ (the noise standard deviation at level $t$).

**Claim (closed form).** $q(x_t\mid x_0) = \mathcal N\big(\sqrt{\bar\alpha_t}\,x_0,\ (1-\bar\alpha_t)I\big)$, i.e. $x_t = \sqrt{\bar\alpha_t}\,x_0 + \sigma_t\,\epsilon$ with $\epsilon\sim\mathcal N(0,I)$.

*Proof by induction.* Base: before any noising step, $x = x_0$, which is the formula with $\bar\alpha = 1$ (empty product). Step: suppose $x_{t-1} = \sqrt{\bar\alpha_{t-1}}\,x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon'$ with $\epsilon'\sim\mathcal N(0,I)$ independent of $z_t$. Then
$$x_t = \sqrt{\alpha_t}\sqrt{\bar\alpha_{t-1}}\,x_0 + \underbrace{\sqrt{\alpha_t(1-\bar\alpha_{t-1})}\,\epsilon' + \sqrt{\beta_t}\,z_t}_{\text{sum of independent zero-mean Gaussians}}.$$
The mean coefficient is $\sqrt{\alpha_t\bar\alpha_{t-1}} = \sqrt{\bar\alpha_t}$. The noise term is Gaussian (a linear combination of independent Gaussians) with covariance $\big(\alpha_t(1-\bar\alpha_{t-1}) + \beta_t\big)I = \big(\alpha_t - \bar\alpha_t + 1 - \alpha_t\big)I = (1-\bar\alpha_t)I$. $\square$

Consequence (**variance preserving**): if $\mathrm{Var}(x_0)=1$ per coordinate and $\epsilon\perp x_0$, then $\mathrm{Var}(x_t) = \bar\alpha_t + (1-\bar\alpha_t) = 1$ for all $t$. The signal-to-noise ratio $\mathrm{SNR}(t) = \bar\alpha_t/(1-\bar\alpha_t)$ decreases monotonically from $\approx\infty$ to $\approx 0$.

**Cosine schedule** (Nichol & Dhariwal 2021), written in the paper's 1-based indexing $\tau = 1..T$: $f(\tau)=\cos^2\!\big(\frac{\tau/T+s}{1+s}\cdot\frac{\pi}{2}\big)$, target $\bar\alpha_\tau = f(\tau)/f(0)$, and $\beta_\tau = \min\big(1-\bar\alpha_\tau/\bar\alpha_{\tau-1},\,0.999\big)$ (so that the cumulative product of $1-\beta$ reproduces the target). Why the clip: $f(T)=\cos^2(\pi/2)=0$, so the unclipped last $\beta$ would be exactly 1 and the last step would erase $x$ completely, making $\bar\alpha_{T}=0$ and $\hat x_0 = (x_t - \sigma_t\hat\epsilon)/\sqrt{\bar\alpha_t}$ a division by zero. With the clip, the cumulative product equals $f(\tau)/f(0)$ everywhere except at the last step, where it is $10^{-3}$ times the previous value. The small offset $s=0.008$ keeps $\beta_1$ from being vanishingly small. Compared with the linear schedule, $\bar\alpha$ decays roughly linearly in the middle instead of collapsing early, so fewer steps are spent at near-pure noise.
We use $T=200$ steps (enough for toy data; MNIST commonly uses 1000).

⚠️ **Index convention.** In the code `t ∈ {0, …, T-1}` and `ab[t]` $=\prod_{s=0}^{t}\alpha_s$, i.e. $\bar\alpha$ **after t+1 noising steps** (so code index `t` is paper index $\tau=t+1$). Clean data therefore sits at "index −1" with $\bar\alpha_{-1} := 1$, which is exactly what `ab_prev[0] = 1` encodes. As long as forward process, loss, and sampling all use the **same convention**, it is fine; mixing conventions produces an off-by-one that the loss curve will not reveal.
'''),
    ex(r'''
def make_schedule(T=200, s=0.008):
    """Return dict of 1-D float tensors of length T: betas, alphas, alphas_cumprod ('ab'),
    and posterior_var (beta_tilde_t = beta_t * (1 - ab[t-1]) / (1 - ab[t]), with ab[-1] := 1)."""
    # TODO
    raise NotImplementedError
''', r'''
def make_schedule(T=200, s=0.008):
    """Return dict of 1-D float tensors of length T: betas, alphas, alphas_cumprod ('ab'),
    and posterior_var (beta_tilde_t = beta_t * (1 - ab[t-1]) / (1 - ab[t]), with ab[-1] := 1)."""
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    ab_full = f / f[0]                                     # length T+1, ab_full[0] = 1
    betas = (1 - ab_full[1:] / ab_full[:-1]).clamp(max=0.999)
    alphas = 1 - betas
    ab = torch.cumprod(alphas, 0)
    ab_prev = torch.cat([torch.ones(1, dtype=ab.dtype), ab[:-1]])
    posterior_var = betas * (1 - ab_prev) / (1 - ab)
    return {k: v.float() for k, v in dict(betas=betas, alphas=alphas, ab=ab, ab_prev=ab_prev,
                                          posterior_var=posterior_var).items()}
'''),
    code(r'''
T = 200
SCHED = {k: v.to(device) for k, v in make_schedule(T).items()}
ab = SCHED["ab"]
assert ab.shape == (T,) and (ab[1:] < ab[:-1]).all(), "ab must be strictly decreasing"
assert ab[0] > 0.99 and ab[-1] < 1e-3
assert SCHED["posterior_var"][0].abs() < 1e-6          # no noise added at the last sampling step
print(f"✅ schedule: ab[0]={ab[0]:.4f}, ab[T//2]={ab[T//2]:.3f}, ab[-1]={ab[-1]:.2e}")
'''),
    code(r'''
# Worked check of the closed form (the induction above, done numerically):
# iterate the one-step recursion on (mean coefficient m, variance v) of x_t given x_0,
#   m_t = sqrt(alpha_t) * m_{t-1},   v_t = alpha_t * v_{t-1} + beta_t,   from m = 1, v = 0 (clean x_0),
# and compare with (sqrt(ab_t), 1 - ab_t) from the cumulative product.
sd = {k: v.double().cpu() for k, v in SCHED.items()}
m_, v_ = 1.0, 0.0
for t_ in range(T):
    m_ = sd["alphas"][t_].sqrt() * m_
    v_ = sd["alphas"][t_] * v_ + sd["betas"][t_]
    assert abs(m_ - sd["ab"][t_].sqrt()) < 1e-5 and abs(v_ - (1 - sd["ab"][t_])) < 1e-5
snr = sd["ab"] / (1 - sd["ab"])
print(f"closed form matches the recursion; log-SNR goes from {snr[0].log():.1f} (t=0) to {snr[-1].log():.1f} (t=T-1)")
print(f"last beta is clipped: beta[T-1] = {sd['betas'][-1]:.4f}, ab[T-1]/ab[T-2] = {sd['ab'][-1] / sd['ab'][-2]:.4f}")
'''),
    md(r'''
## 1.2 Model: TinyUNet (noise prediction network)

Design (in interviews and projects alike you must be able to explain the reason for each block):
- **Time embedding**: sinusoidal (same as the Transformer positional encoding) → MLP. With $h=\text{dim}/2$ frequencies $f_i = 10000^{-i/h}$ (geometric, from 1 down to about $10^{-4}$ rad per step), the high frequencies separate neighbouring $t$ and the low ones vary smoothly over the whole range $0..T-1$ without wrapping; the MLP then maps this fixed feature vector to whatever function of $t$ the network needs.
- **Class embedding**: `nn.Embedding(NUM_CLASSES + 1, d)`; the extra index is the **null class**, to which the label is replaced with probability $p_{uncond}$ during training → the same network learns both a conditional and an unconditional model, used for classifier-free guidance.
- Conditioning vector `c = time_emb + class_emb`, added to the feature map inside every ResBlock via `Linear(c)` (you can also use the scale-shift of AdaGN / FiLM).
- **GroupNorm** (not BatchNorm! Generative models have small batches, and train/inference behavior must be consistent -- see Chapters 07 and 08).
- 16×16 → 8×8 downsample once, then upsample back, concatenating with skip connections.

### Exercise 1.2a — sinusoidal time embedding
'''),
    ex(r'''
def timestep_embedding(t, dim):
    """t: (B,) long/float timesteps -> (B, dim) with [sin(t*f_0..f_{h-1}), cos(...)],
    f_i = exp(-ln(10000) * i / h), h = dim // 2. dim must be even."""
    # TODO
    raise NotImplementedError
''', r'''
def timestep_embedding(t, dim):
    """t: (B,) long/float timesteps -> (B, dim) with [sin(t*f_0..f_{h-1}), cos(...)],
    f_i = exp(-ln(10000) * i / h), h = dim // 2. dim must be even."""
    assert dim % 2 == 0
    h = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(h, device=t.device, dtype=torch.float32) / h)
    args = t.float()[:, None] * freqs[None, :]                      # (B, h)
    return torch.cat([args.sin(), args.cos()], dim=-1)
'''),
    code(r'''
e = timestep_embedding(torch.tensor([0, 1, 50]), 8)
assert e.shape == (3, 8)
assert_close(e[0], torch.tensor([0., 0, 0, 0, 1, 1, 1, 1]))
assert not is_close(e[1], e[2])
print("✅ timestep_embedding")
'''),
    md(r'''
### Exercise 1.2b — Conditional ResBlock
`GN → SiLU → Conv3x3 → (+ Linear(c) broadcast over space) → GN → SiLU → Conv3x3`, then add a residual (use a 1×1 conv when the channel counts differ).
'''),
    ex(r'''
class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, groups=8):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, c):
        """x: (B, cin, H, W), c: (B, cond_dim) -> (B, cout, H, W)"""
        # TODO
        raise NotImplementedError
''', r'''
class ResBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.cond = nn.Linear(cond_dim, cout)
        self.norm2 = nn.GroupNorm(groups, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        """x: (B, cin, H, W), c: (B, cond_dim) -> (B, cout, H, W)"""
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.cond(c)[:, :, None, None]                       # (B, cout, 1, 1) broadcast over H, W
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)
'''),
    code(r'''
blk = ResBlock(8, 16, 32)
out = blk(torch.randn(2, 8, 6, 6), torch.randn(2, 32))
assert out.shape == (2, 16, 6, 6)
# conditioning must matter
x_ = torch.randn(1, 8, 6, 6)
assert not is_close(blk(x_, torch.zeros(1, 32)), blk(x_, torch.ones(1, 32)))
print("✅ ResBlock")
'''),
    md(r'''
### TinyUNet (given code, make sure you understand it)
'''),
    code(r'''
class TinyUNet(nn.Module):
    """eps-prediction network: forward(x (B,1,H,W), t (B,), y (B,)) -> (B,1,H,W)."""
    def __init__(self, num_classes=NUM_CLASSES, ch=32, cond_dim=128):
        super().__init__()
        self.num_classes = num_classes
        self.t_mlp = nn.Sequential(nn.Linear(64, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.y_emb = nn.Embedding(num_classes + 1, cond_dim)          # last index = null class
        self.inp = nn.Conv2d(1, ch, 3, padding=1)
        self.enc = ResBlock(ch, ch, cond_dim)
        self.down = nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1)       # H -> H/2
        self.enc2 = ResBlock(2 * ch, 2 * ch, cond_dim)
        self.mid = ResBlock(2 * ch, 2 * ch, cond_dim)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec = ResBlock(2 * ch + ch, ch, cond_dim)                  # concat skip
        self.out = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(), nn.Conv2d(ch, 1, 3, padding=1))

    def forward(self, x, t, y):
        c = self.t_mlp(timestep_embedding(t, 64)) + self.y_emb(y)      # (B, cond_dim)
        h0 = self.enc(self.inp(x), c)                                   # (B, ch, H, W)
        h1 = self.mid(self.enc2(self.down(h0), c), c)                   # (B, 2ch, H/2, W/2)
        h = self.dec(torch.cat([self.up(h1), h0], dim=1), c)            # (B, ch, H, W)
        return self.out(h)

model = TinyUNet().to(device)
print(f"params: {sum(p.numel() for p in model.parameters()) / 1e3:.1f}K")
with torch.no_grad():
    o = model(torch.randn(2, 1, IMG, IMG, device=device), torch.tensor([0, 5], device=device), torch.tensor([1, NULL_CLASS], device=device))
assert o.shape == (2, 1, IMG, IMG)
'''),
    md(r'''
## 1.3 Forward diffusion, loss, training

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \mathcal L = \mathbb E_{t,\epsilon}\big\|\epsilon_\theta(x_t, t, \tilde y) - \epsilon\big\|^2$$

where $t\sim\mathcal U\{0,\dots,T-1\}$, $\epsilon\sim\mathcal N(0,I)$ independent of $(x_0,y)$, and $\tilde y$ is $y$ replaced by the null class with probability $p_{uncond}=0.1$ (independently per sample). The code averages the squared error over all $B\cdot D$ elements (`F.mse_loss`), which only rescales the loss by $1/D$.

**What does the optimal $\epsilon_\theta$ compute?** Fix $t$ and $y$, and write $p_t(x_t\mid y)$ for the marginal density of $x_t$.
1. *Regression fact.* For a squared loss, the minimiser over all functions of $x_t$ is the conditional mean: $\epsilon^\*(x_t) = \mathbb E[\epsilon\mid x_t]$ (any other function adds $\mathbb E\|f(x_t) - \mathbb E[\epsilon\mid x_t]\|^2\ge 0$ to the loss).
2. *Score of the marginal (Tweedie).* $p_t(x_t) = \int q(x_t\mid x_0)\,p(x_0)\,dx_0$. Differentiating under the integral and using $\nabla q = q\,\nabla\log q$:
$$\nabla_{x_t}\log p_t(x_t) = \frac{\int q(x_t\mid x_0)\,p(x_0)\,\nabla_{x_t}\log q(x_t\mid x_0)\,dx_0}{p_t(x_t)} = \mathbb E\big[\nabla_{x_t}\log q(x_t\mid x_0)\,\big|\,x_t\big].$$
3. *Gaussian score.* $\log q(x_t\mid x_0) = -\frac{\|x_t-\sqrt{\bar\alpha_t}x_0\|^2}{2\sigma_t^2} + \text{const}$, so $\nabla_{x_t}\log q(x_t\mid x_0) = -\frac{x_t-\sqrt{\bar\alpha_t}x_0}{\sigma_t^2} = -\frac{\epsilon}{\sigma_t}$.
4. Combining 1–3: $\boxed{\epsilon^\*(x_t, t, y) = -\sigma_t\,\nabla_{x_t}\log p_t(x_t\mid y)}$. The $\epsilon$-network is a **scaled score estimator** (denoising score matching), and this is the identity behind CFG (§1.4) and SDS (Part 3).

**Relation to the ELBO.** The DDPM variational bound has one KL term per step, $\mathrm{KL}\big(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\big)$. Both are Gaussians with the same fixed variance $\tilde\beta_t$, so the KL is $\|\tilde\mu_t - \mu_\theta\|^2/(2\tilde\beta_t)$; with the means of §1.4 this equals $\frac{\beta_t^2}{2\tilde\beta_t\,\alpha_t\,(1-\bar\alpha_t)}\|\epsilon-\epsilon_\theta\|^2 = \frac{\beta_t}{2\alpha_t(1-\bar\alpha_{t-1})}\|\epsilon-\epsilon_\theta\|^2$ (for $t>0$; the $t=0$ term is a separate decoder likelihood). The "simple" loss above **drops this $t$-dependent weight** (sets it to 1). This is a heuristic reweighting of the ELBO, not the ELBO itself: it gives up exact likelihood optimisation and, empirically, improves sample quality, because the true weight is huge for small $t$ (imperceptible noise) and would dominate the gradient.

⚠️ Common pitfall: `ab[t]` is `(B,)`; you need `view(-1, 1, 1, 1)` to broadcast against `(B, 1, H, W)` (multiplying directly aligns with the last dimension W -- silently wrong when B == W!).
'''),
    ex(r'''
def diffusion_forward(x_0, t, noise=None):
    """x_0: (B, C, H, W), t: (B,) long. Return (x_t, noise) using SCHED['ab']."""
    # TODO
    raise NotImplementedError

def compute_loss(model, x_0, y, p_uncond=0.1):
    """Sample t ~ U{0..T-1} and eps, replace labels by NULL_CLASS with prob p_uncond,
    return mean MSE between predicted and true noise (scalar)."""
    # TODO
    raise NotImplementedError
''', r'''
def diffusion_forward(x_0, t, noise=None):
    """x_0: (B, C, H, W), t: (B,) long. Return (x_t, noise) using SCHED['ab']."""
    if noise is None:
        noise = torch.randn_like(x_0)
    a = SCHED["ab"][t].view(-1, *([1] * (x_0.dim() - 1)))           # (B, 1, 1, 1)
    return a.sqrt() * x_0 + (1 - a).sqrt() * noise, noise

def compute_loss(model, x_0, y, p_uncond=0.1):
    """Sample t ~ U{0..T-1} and eps, replace labels by NULL_CLASS with prob p_uncond,
    return mean MSE between predicted and true noise (scalar)."""
    B = x_0.shape[0]
    t = torch.randint(0, T, (B,), device=x_0.device)
    x_t, noise = diffusion_forward(x_0, t)
    drop = torch.rand(B, device=x_0.device) < p_uncond
    y_in = torch.where(drop, torch.full_like(y, NULL_CLASS), y)
    return F.mse_loss(model(x_t, t, y_in), noise)
'''),
    code(r'''
# tests: statistics of the forward process
x0 = torch.ones(20000, 1, 1, 1, device=device) * 0.5
t = torch.full((20000,), T // 2, device=device)
xt, n = diffusion_forward(x0, t)
a = SCHED["ab"][T // 2]
assert abs(xt.mean().item() - 0.5 * a.sqrt().item()) < 0.02
assert abs(xt.var().item() - (1 - a).item()) < 0.02
xt2, _ = diffusion_forward(x0[:3], torch.zeros(3, dtype=torch.long, device=device), torch.zeros_like(x0[:3]))
assert_close(xt2, x0[:3] * SCHED["ab"][0].sqrt())
l = compute_loss(model, make_glyphs(8)[0].to(device), torch.randint(0, 4, (8,), device=device))
assert l.dim() == 0 and l.requires_grad
print("✅ diffusion_forward / compute_loss")
'''),
    md(r'''
### Training loop (given code; note the project requirement: **log the loss and plot the convergence curve**)
- Adam lr 2e-3 + cosine decay, 1500 steps, batch 128; about 6–7 minutes on CPU (a dozen or so seconds on GPU).
- Save a checkpoint after training and load it directly when re-running the notebook (also good practice in any project, to avoid retraining after a Colab disconnect).
'''),
    code(r'''
def train_diffusion(model, steps=1500, batch_size=128, lr=2e-3, log_every=100):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history = []
    t0 = time.time()
    model.train()
    for step in range(steps):
        x0, y = make_glyphs(batch_size)
        loss = compute_loss(model, x0.to(device), y.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        history.append(loss.item())
        if step % log_every == 0 or step == steps - 1:
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {sched.get_last_lr()[0]:.2e} | {time.time() - t0:.0f}s")
    model.eval()
    return history

ckpt = CKPT_DIR / "ch22_tiny_unet.pt"
torch.manual_seed(0)
model = TinyUNet().to(device)
loaded = False
if ckpt.exists():
    try:
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model"]); history = state["history"]; model.eval()
        loaded = True
        print(f"loaded {ckpt} (delete it to retrain)")
    except RuntimeError as err:          # e.g. checkpoint made with a differently structured ResBlock
        print("cached checkpoint does not match your model, retraining:", str(err)[:120])
        model = TinyUNet().to(device)
if not loaded:
    history = train_diffusion(model)
    torch.save({"model": model.state_dict(), "history": history}, ckpt)

def smooth(v, k=50):
    v = torch.tensor(v); k = min(k, len(v))
    return torch.nn.functional.avg_pool1d(v[None, None], k, 1).flatten()

plt.figure(figsize=(6, 3))
plt.plot(history, alpha=0.3, label="loss"); plt.plot(range(len(smooth(history))), smooth(history), label="moving avg (50)")
plt.yscale("log"); plt.xlabel("step"); plt.ylabel("eps MSE"); plt.title("diffusion training loss"); plt.legend(); plt.show()
assert sum(history[-100:]) / 100 < 0.5 * sum(history[:100]) / 100, "loss should go down substantially"
'''),
    md(r'''
## 1.4 Sampling: DDPM ancestral sampling + Classifier-Free Guidance

$$\hat\epsilon = \epsilon_\theta(x_t, t, \varnothing) + w\,\big(\epsilon_\theta(x_t, t, y) - \epsilon_\theta(x_t, t, \varnothing)\big)$$

$$\mu_\theta(x_t) = \frac{1}{\sqrt{\alpha_t}}\Big(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\hat\epsilon\Big),\qquad x_{t-1} = \mu_\theta + \sqrt{\tilde\beta_t}\,z\ \ (t>0),\quad z\sim\mathcal N(0,I)$$

Here $w$ (`guidance`) is the guidance scale, $\varnothing$ the null class, and $\tilde\beta_t = \beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$ (`posterior_var`). Where these formulas come from:

**(a) The posterior $q(x_{t-1}\mid x_t, x_0)$.** By Bayes and the Markov property, $q(x_{t-1}\mid x_t,x_0)\propto q(x_t\mid x_{t-1})\,q(x_{t-1}\mid x_0)$. Both factors are Gaussian in $x_{t-1}$, so the product is Gaussian; read off precision and mean by completing the square in the exponent $-\frac{\|x_t-\sqrt{\alpha_t}x_{t-1}\|^2}{2\beta_t} - \frac{\|x_{t-1}-\sqrt{\bar\alpha_{t-1}}x_0\|^2}{2(1-\bar\alpha_{t-1})}$:
- precision: $\frac{\alpha_t}{\beta_t} + \frac{1}{1-\bar\alpha_{t-1}} = \frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{\beta_t(1-\bar\alpha_{t-1})} = \frac{1-\bar\alpha_t}{\beta_t(1-\bar\alpha_{t-1})}$, so the variance is $\tilde\beta_t$;
- mean: $\tilde\mu_t = \tilde\beta_t\Big(\frac{\sqrt{\alpha_t}}{\beta_t}x_t + \frac{\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_{t-1}}x_0\Big) = \frac{(1-\bar\alpha_{t-1})\sqrt{\alpha_t}}{1-\bar\alpha_t}\,x_t + \frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{1-\bar\alpha_t}\,x_0.$

**(b) Plug in $\hat x_0$.** The model does not know $x_0$; it predicts $\hat\epsilon$, and inverting $x_t=\sqrt{\bar\alpha_t}x_0+\sigma_t\epsilon$ gives $\hat x_0 = (x_t - \sigma_t\hat\epsilon)/\sqrt{\bar\alpha_t}$. Substituting into $\tilde\mu_t$:
- coefficient of $x_t$: $\frac{(1-\bar\alpha_{t-1})\sqrt{\alpha_t}}{1-\bar\alpha_t} + \frac{\beta_t\sqrt{\bar\alpha_{t-1}}}{(1-\bar\alpha_t)\sqrt{\bar\alpha_t}} = \frac{\alpha_t(1-\bar\alpha_{t-1}) + \beta_t}{(1-\bar\alpha_t)\sqrt{\alpha_t}} = \frac{1}{\sqrt{\alpha_t}}$ (using $\sqrt{\bar\alpha_{t-1}/\bar\alpha_t} = 1/\sqrt{\alpha_t}$);
- coefficient of $\hat\epsilon$: $-\frac{\beta_t\sqrt{\bar\alpha_{t-1}}\,\sigma_t}{(1-\bar\alpha_t)\sqrt{\bar\alpha_t}} = -\frac{\beta_t}{\sqrt{\alpha_t}\sqrt{1-\bar\alpha_t}}$. This is $\mu_\theta$ above, and what `p_sample_step` computes.

**(c) Why no noise at $t=0$.** In code convention $\bar\alpha_{-1}=1$, so $\tilde\beta_0 = \beta_0\cdot 0/(1-\bar\alpha_0) = 0$: the last step is deterministic and returns the posterior mean (adding noise there would put visible grain on the final image).

**(d) CFG is Bayes-rule guidance.** By §1.3, $\epsilon_\theta(x_t,t,y)\approx-\sigma_t\nabla\log p_t(x_t\mid y)$ and $\epsilon_\theta(x_t,t,\varnothing)\approx-\sigma_t\nabla\log p_t(x_t)$ (the null class is trained on all images, i.e. the unconditional model). Bayes' rule $p_t(y\mid x_t) = p_t(x_t\mid y)\,p(y)/p_t(x_t)$ gives, since $p(y)$ does not depend on $x_t$,
$$\nabla\log p_t(y\mid x_t) = \nabla\log p_t(x_t\mid y) - \nabla\log p_t(x_t)\quad\Longrightarrow\quad \epsilon_c - \epsilon_u \approx -\sigma_t\,\nabla\log p_t(y\mid x_t).$$
Hence $\hat\epsilon = \epsilon_u + w(\epsilon_c-\epsilon_u)\approx -\sigma_t\nabla\log\big[p_t(x_t)\,p_t(y\mid x_t)^{w}\big]$: sampling follows the score of a **sharpened** distribution in which the implicit classifier is raised to the power $w$. $w=0$: unconditional; $w=1$: plain conditional; $w>1$: more class-typical, less diverse samples. (Caveat: $p_t(x_t)p_t(y\mid x_t)^w$ for different $t$ are not the noised versions of one common distribution, so CFG is a heuristic, not an exact sampler of $p(x_0)p(y\mid x_0)^w$.)

Implementation trick: concatenate the conditional / unconditional inputs into one batch of size 2B and compute them with a single forward (interviewers often ask "how many forward passes does CFG cost?" → 2×, but they can be batched).
'''),
    ex(r'''
@torch.no_grad()
def eps_cfg(model, x, t, y, guidance=2.0):
    """x: (B,1,H,W); t: int or (B,) long; y: (B,) long. Return guided eps (B,1,H,W)
    using ONE model call on a concatenated batch of size 2B. guidance=1 -> pure conditional."""
    # TODO
    raise NotImplementedError

@torch.no_grad()
def p_sample_step(model, x, t, y, guidance=2.0):
    """One ancestral step x_t -> x_{t-1} for integer t (same t for the whole batch)."""
    # TODO
    raise NotImplementedError

@torch.no_grad()
def sample_from_model(model, num_samples, digit_class, guidance=2.0, generator_seed=None):
    """Start from N(0, I) and run t = T-1 ... 0. Return (num_samples, 1, IMG, IMG) clamped to [-1, 1]."""
    # TODO
    raise NotImplementedError
''', r'''
@torch.no_grad()
def eps_cfg(model, x, t, y, guidance=2.0):
    """x: (B,1,H,W); t: int or (B,) long; y: (B,) long. Return guided eps (B,1,H,W)
    using ONE model call on a concatenated batch of size 2B. guidance=1 -> pure conditional."""
    B = x.shape[0]
    if not torch.is_tensor(t):
        t = torch.full((B,), int(t), device=x.device, dtype=torch.long)
    e = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, NULL_CLASS)]))
    e_cond, e_uncond = e.chunk(2)
    return e_uncond + guidance * (e_cond - e_uncond)

@torch.no_grad()
def p_sample_step(model, x, t, y, guidance=2.0):
    """One ancestral step x_t -> x_{t-1} for integer t (same t for the whole batch)."""
    eps = eps_cfg(model, x, t, y, guidance)
    beta, alpha, abar = SCHED["betas"][t], SCHED["alphas"][t], SCHED["ab"][t]
    mean = (x - beta / (1 - abar).sqrt() * eps) / alpha.sqrt()
    if t == 0:
        return mean
    return mean + SCHED["posterior_var"][t].sqrt() * torch.randn_like(x)

@torch.no_grad()
def sample_from_model(model, num_samples, digit_class, guidance=2.0, generator_seed=None):
    """Start from N(0, I) and run t = T-1 ... 0. Return (num_samples, 1, IMG, IMG) clamped to [-1, 1]."""
    if generator_seed is not None:
        torch.manual_seed(generator_seed)
    x = torch.randn(num_samples, 1, IMG, IMG, device=device)
    y = torch.full((num_samples,), int(digit_class), device=device, dtype=torch.long)
    for t in reversed(range(T)):
        x = p_sample_step(model, x, t, y, guidance)
    return x.clamp(-1, 1)
'''),
    code(r'''
# Worked check of (a)+(b): posterior mean with x0_hat plugged in == the eps-form mean used in p_sample_step
sd = {k: v.double().cpu() for k, v in SCHED.items()}
xt_, eh_ = torch.randn(5, dtype=torch.float64), torch.randn(5, dtype=torch.float64)
for t_ in [20, 100, 180]:          # (float32-stored schedule: avoid t near 0 where 1 - ab_prev loses digits)
    b, a, abt, abp = sd["betas"][t_], sd["alphas"][t_], sd["ab"][t_], sd["ab_prev"][t_]
    x0h = (xt_ - (1 - abt).sqrt() * eh_) / abt.sqrt()
    mu_post = (abp.sqrt() * b / (1 - abt)) * x0h + ((1 - abp) * a.sqrt() / (1 - abt)) * xt_
    mu_eps = (xt_ - b / (1 - abt).sqrt() * eh_) / a.sqrt()
    assert is_close(mu_post, mu_eps, atol=1e-5)
    # precision from completing the square == 1 / posterior_var
    assert abs(a / b + 1 / (1 - abp) - 1 / sd["posterior_var"][t_]) / (1 / sd["posterior_var"][t_]) < 1e-3
print("✅ posterior mean (x0 form) == mean (eps form); posterior variance matches completing the square")
'''),
    code(r'''
torch.manual_seed(0)
samples = {c: sample_from_model(model, 16, c, guidance=2.0) for c in range(NUM_CLASSES)}
# 4 samples per class grid (a 10x4 grid for MNIST)
fig, axes = plt.subplots(NUM_CLASSES, 4, figsize=(4, 4))
for c in range(NUM_CLASSES):
    for j in range(4):
        axes[c, j].imshow(samples[c][j, 0].cpu() * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1); axes[c, j].axis("off")
    axes[c, 0].set_title(CLASS_NAMES[c], fontsize=8, loc="left")
plt.tight_layout(); plt.show()

xs = torch.cat([samples[c] for c in range(NUM_CLASSES)])
ys = torch.arange(NUM_CLASSES).repeat_interleave(16)
acc = class_accuracy(xs, ys)
print(f"class-conditional sample accuracy (judged by classifier): {acc:.3f}")
assert acc >= 0.8
print("✅ conditional sampling works")
'''),
    md(r'''
### 🔬 Mini experiment: effect of the guidance scale
The larger $w$ is → the more "typical" the samples and the higher the class consistency, but diversity drops, and too large a value causes saturation/artifacts. SDS usually needs a very large $w$ (DreamFusion uses 100); see Part 3 for why.
'''),
    code(r'''
for w in [0.0, 1.0, 3.0]:
    torch.manual_seed(1)
    xs_w = torch.cat([sample_from_model(model, 8, c, guidance=w) for c in range(NUM_CLASSES)])
    ys_w = torch.arange(NUM_CLASSES).repeat_interleave(8)
    print(f"guidance w={w:.1f}: class accuracy {class_accuracy(xs_w, ys_w):.2f}, pixel std across samples {xs_w.std(0).mean():.3f}")
'''),
    md(r'''
---
# Part 2 · Inpainting with a diffusion model

Given `image_masked` and `mask` (1 = unknown region), the goal: the unknown region is completed and the whole image looks like the specified class; the known region stays unchanged.

**Common methods (name 2–3 in an interview and compare them):**
1. **Replacement (Song et al. 2021 / the basis of RePaint)**: after every reverse sampling step, replace the known region with "the ground truth noised to the current noise level":
   $x_{t-1} = m \odot x_{t-1}^{\text{unknown}} + (1-m)\odot x_{t-1}^{\text{known}}$, where $x_{t-1}^{\text{known}}\sim q(x_{t-1}\mid x_0)$. No retraining needed.
2. **RePaint resampling (Lugmayr et al. CVPR 2022)**: the problem with replacement is that the unknown region cannot "see" the semantics of the known region (they are only stitched together at the pixel level, which easily looks incoherent). At every t, RePaint does $U$ rounds: take one step $x_t\to x_{t-1}$, then re-noise back to $x_t$ with $q(x_t\mid x_{t-1})$, letting the two parts "harmonize" repeatedly. Cost: $U\times$ the compute.
3. **Guidance / DPS**: guide sampling with $\nabla_{x_t}\|(1-m)\odot(\hat x_0(x_t) - x_0^{\text{known}})\|^2$ (requires backpropagating through the UNet).
4. **A dedicated inpainting model**: feed the mask and the masked image as extra input channels (the Stable Diffusion inpainting approach).
5. **Part 3's SDS optimization**.

### 2.1 The replacement rule, precisely

**Notation.** $m\in\{0,1\}^{D}$ is the mask (1 = unknown, broadcast over the batch), $\odot$ is the elementwise product, $x_0^{\text{known}}$ is the given image (only its $(1-m)$ part is meaningful). For any $x$, write $x^{\mathcal K} = (1-m)\odot x$ (known pixels) and $x^{\mathcal U}=m\odot x$ (unknown pixels). Target: samples from $p(x_0^{\mathcal U}\mid x_0^{\mathcal K}, y)$.

**One reverse step** $t\to t-1$ (code index; $\bar\alpha_{-1}=1$):
$$x_{t-1}^{\mathcal U}\sim p_\theta(x_{t-1}\mid x_t, y)\ \text{(model, restricted to } m),\qquad x_{t-1}^{\mathcal K} = \sqrt{\bar\alpha_{t-1}}\,x_0^{\mathcal K} + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon',\ \ \epsilon'\sim\mathcal N(0,I),$$
$$x_{t-1} = m\odot x_{t-1}^{\mathcal U} + (1-m)\odot x_{t-1}^{\mathcal K}.$$

**Why this approximates the conditional.**
1. *The known part is exact in distribution.* The forward noise is i.i.d. per pixel, so $q(x_{t-1}\mid x_0)$ factorises over pixels, and $x_{t-1}^{\mathcal K}$ drawn as above has exactly the marginal law that the known pixels of a real noisy image at level $t-1$ would have. The network therefore always sees inputs at the noise level it was trained on.
2. *The unknown part is conditioned only through $x_t$.* $p_\theta(x_{t-1}\mid x_t)$ sees the known region only via its noisy copy inside $x_t$. The exact conditional step would be $p(x_{t-1}^{\mathcal U}\mid x_t, x_0^{\mathcal K})$, which uses the clean $x_0^{\mathcal K}$ and not only its noisy version.
3. *The two parts are drawn independently.* $\epsilon'$ is fresh, so $x_{t-1}^{\mathcal K}$ is not correlated with $x_{t-1}^{\mathcal U}$ the way it would be in a real sample from $q(x_{t-1}\mid x_0)$ (where the unknown pixels were generated from the same image). Each half is marginally right; the joint is not.
4. *Consequence.* At large $t$ the noisy known pixels carry almost no information ($\mathrm{SNR}\approx0$), yet that is when the coarse layout of the unknown region is decided; small-$t$ steps only refine details and cannot move a stroke. The result can be locally plausible but globally inconsistent at the mask boundary. At $t\to 0$ the error vanishes for the known part (it is pasted exactly), not for the semantics of the unknown part.

### 2.2 Why RePaint's resampling helps
After the combined $x_{t-1}$ is formed, RePaint renoises it **one step forward** with the true forward kernel and denoises again:
$$x_t \leftarrow \sqrt{\alpha_t}\,x_{t-1} + \sqrt{\beta_t}\,z,\quad z\sim\mathcal N(0,I)\qquad(\text{a sample of } q(x_t\mid x_{t-1})).$$
1. *It keeps the noise level right.* If $x_{t-1} = \sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1-\bar\alpha_{t-1}}\epsilon'$, then the renoised value has mean $\sqrt{\alpha_t\bar\alpha_{t-1}}\,x_0 = \sqrt{\bar\alpha_t}x_0$ and variance $\alpha_t(1-\bar\alpha_{t-1}) + \beta_t = 1-\bar\alpha_t$: exactly $q(x_t\mid x_0)$ (same algebra as the induction in §1.1). So the model is again fed an in-distribution $x_t$.
2. *It lets information flow from the known to the unknown region.* The new $x_t$ now contains the pasted known pixels at level $t-1$ (plus a small $\sqrt{\beta_t}$ noise), and the next denoising pass predicts $\hat x_0$ from that whole image, so the unknown region is re-predicted in the context of the known one. Each round is "one forward step + one reverse step (+ replacement)", i.e. one transition of a Markov chain at a fixed noise level, in the spirit of the Langevin corrector of predictor-corrector samplers. It is a heuristic (there is no proof that the chain's stationary law is the exact conditional), but each extra round gives the unknown region another chance to adapt to the known one, and empirically the boundary becomes more coherent as $U$ grows.
3. *Cost.* $U$ rounds per level means $U\cdot T$ network evaluations (each one a 2B CFG batch). The original paper also jumps back $j>1$ steps at a time ($q(x_{t+j-1}\mid x_{t-1})$) to harmonise at coarser levels; this notebook uses $j=1$.
'''),
    code(r'''
# Worked check of 2.2(1): renoising a sample of q(x_{t-1}|x_0) with q(x_t|x_{t-1}) gives a sample of q(x_t|x_0)
g_ = torch.Generator().manual_seed(0)
sd = {k: v.double().cpu() for k, v in SCHED.items()}
x0_val, t_ = 0.8, 120
x_prev = sd["ab"][t_ - 1].sqrt() * x0_val + (1 - sd["ab"][t_ - 1]).sqrt() * torch.randn(200_000, generator=g_, dtype=torch.float64)
x_re = sd["alphas"][t_].sqrt() * x_prev + sd["betas"][t_].sqrt() * torch.randn(200_000, generator=g_, dtype=torch.float64)
print(f"renoised: mean {x_re.mean():.4f} (exact {sd['ab'][t_].sqrt() * x0_val:.4f}), var {x_re.var():.4f} (exact {1 - sd['ab'][t_]:.4f})")
assert abs(x_re.mean() - sd["ab"][t_].sqrt() * x0_val) < 0.01 and abs(x_re.var() - (1 - sd["ab"][t_])) < 0.01
'''),
    ex(r'''
@torch.no_grad()
def inpaint_with_diffusion_model(model, image_masked, mask, digit_class, guidance=2.0, resample_steps=1):
    """image_masked: (B,1,H,W) (unknown region arbitrary), mask: (1 or B,1,H,W), 1 = unknown.
    digit_class: int or (B,) long. Replacement method; if resample_steps U > 1, apply RePaint-style
    resampling: after each step x_t -> x_{t-1} (except the last of the U), renoise x_{t-1} -> x_t with
    x_t = sqrt(alpha_t) x_{t-1} + sqrt(beta_t) z. Return (B,1,H,W) clamped to [-1, 1], with the known
    region equal to the input exactly."""
    # TODO
    raise NotImplementedError
''', r'''
@torch.no_grad()
def inpaint_with_diffusion_model(model, image_masked, mask, digit_class, guidance=2.0, resample_steps=1):
    """image_masked: (B,1,H,W) (unknown region arbitrary), mask: (1 or B,1,H,W), 1 = unknown.
    digit_class: int or (B,) long. Replacement method; if resample_steps U > 1, apply RePaint-style
    resampling: after each step x_t -> x_{t-1} (except the last of the U), renoise x_{t-1} -> x_t with
    x_t = sqrt(alpha_t) x_{t-1} + sqrt(beta_t) z. Return (B,1,H,W) clamped to [-1, 1], with the known
    region equal to the input exactly."""
    x0_known = image_masked.to(device)
    m = mask.to(device).float()
    B = x0_known.shape[0]
    y = digit_class.to(device) if torch.is_tensor(digit_class) else torch.full((B,), int(digit_class), device=device)
    x = torch.randn_like(x0_known)
    for t in reversed(range(T)):
        for u in range(resample_steps):
            x_unknown = p_sample_step(model, x, t, y, guidance)                 # x_{t-1} from the model
            if t > 0:
                x_known, _ = diffusion_forward(x0_known, torch.full((B,), t - 1, device=device))   # q(x_{t-1} | x_0)
            else:
                x_known = x0_known
            x = m * x_unknown + (1 - m) * x_known
            if u < resample_steps - 1 and t > 0:                                # RePaint: jump back x_{t-1} -> x_t
                x = SCHED["alphas"][t].sqrt() * x + SCHED["betas"][t].sqrt() * torch.randn_like(x)
    x = m * x + (1 - m) * x0_known                                              # known region exact
    return x.clamp(-1, 1)
'''),
    code(r'''
def create_mask(image_size, box_h, box_w, top, left):
    mask = torch.zeros(1, 1, image_size, image_size)
    mask[..., top:top + box_h, left:left + box_w] = 1
    return mask

gen = torch.Generator().manual_seed(123)
gt, y_gt = make_glyphs(32, gen)
mask = create_mask(IMG, 7, 8, 2, 4)                       # hide the upper-middle region
image_masked = gt * (1 - mask) + mask * (-1)              # convention: mask=1 is the unknown region, filled with -1

def masked_mse(x):
    return ((((x.cpu() - gt) ** 2) * mask).sum() / (mask.sum() * len(gt))).item()

base_mse, base_acc = masked_mse(image_masked), class_accuracy(image_masked, y_gt)
print(f"baseline (fill with background): masked MSE {base_mse:.3f}, class acc {base_acc:.2f}")
results = {}
for U in [1, 3]:
    torch.manual_seed(0); t0 = time.time()
    out = inpaint_with_diffusion_model(model, image_masked, mask, y_gt, resample_steps=U).cpu()
    results[U] = out
    print(f"replacement U={U}: masked MSE {masked_mse(out):.3f}, class acc {class_accuracy(out, y_gt):.2f}, {time.time() - t0:.1f}s")
    assert_close(out * (1 - mask), gt * (1 - mask))      # known region untouched
assert masked_mse(results[1]) < 0.8 * base_mse and class_accuracy(results[1], y_gt) >= 0.8

fig, axes = plt.subplots(4, 6, figsize=(7, 5))
for j in range(6):
    for r, (name, im) in enumerate([("original", gt), ("masked", image_masked), ("U=1", results[1]), ("U=3", results[3])]):
        axes[r, j].imshow(im[j, 0] * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1); axes[r, j].axis("off")
        if j == 0: axes[r, j].set_title(name, fontsize=8, loc="left")
plt.tight_layout(); plt.show()
print("✅ diffusion inpainting")
'''),
    md(r'''
### 🗣️ How to say it in the interview
> "The simplest approach that reuses the trained model is the replacement trick: at every reverse step I sample the unknown region from the model, and overwrite the known region with the ground truth noised to the same level, so the two parts stay statistically consistent. Its weakness is that the known region only influences the unknown region through the network's receptive field at each step, so I'd add RePaint-style resampling — renoise and denoise several times per step — at the cost of U× more compute."
'''),
    md(r'''
---
# Part 3 · Score Distillation Sampling (SDS) Inpainting

**DreamFusion's SDS**: optimize the parameters $\theta$ (here, just the image $x$ itself) so that $x$ "looks plausible" under a frozen diffusion model.

**Notation.** $x\in\mathbb R^{D}$ is the image being optimised (in DreamFusion $x=g(\theta)$ is a rendering of 3D parameters $\theta$; here $g$ is the identity, so $\partial x/\partial\theta = I$). $\hat\epsilon_\phi(x_t,t,y)$ is the frozen, CFG-guided noise predictor (§1.4), $x_t = \sqrt{\bar\alpha_t}\,x + \sigma_t\,\epsilon$ with $\sigma_t=\sqrt{1-\bar\alpha_t}$, $\epsilon\sim\mathcal N(0,I)$, and $w(t)\ge0$ a weight. $J_t := \partial\hat\epsilon_\phi/\partial x_t\in\mathbb R^{D\times D}$ is the U-Net Jacobian. Gradients are column vectors.

### 3.1 Start from the denoising loss
Treat the training loss of the frozen model as a function of the image:
$$\mathcal L_{\text{diff}}(x) = \mathbb E_{t,\epsilon}\Big[\tfrac12 w(t)\,\big\|\hat\epsilon_\phi(x_t,t,y) - \epsilon\big\|^2\Big],\qquad x_t = \sqrt{\bar\alpha_t}\,x + \sigma_t\,\epsilon .$$
The chain rule (only $\hat\epsilon_\phi$ depends on $x$, through $x_t$, and $\partial x_t/\partial x = \sqrt{\bar\alpha_t}\,I$) gives
$$\nabla_x\mathcal L_{\text{diff}} = \mathbb E_{t,\epsilon}\Big[w(t)\,\sqrt{\bar\alpha_t}\;\underbrace{J_t^{\top}}_{\text{U-Net Jacobian}}\,\big(\hat\epsilon_\phi(x_t,t,y) - \epsilon\big)\Big].$$
SDS **replaces $J_t^\top$ by the identity** and absorbs the constant $\sqrt{\bar\alpha_t}$ into $w(t)$:
$$\nabla_x \mathcal L_{\text{SDS}} \;:=\; \mathbb E_{t,\epsilon}\big[w(t)\,(\hat\epsilon_\phi(x_t, t, y) - \epsilon)\big].$$
$\mathcal L_{\text{SDS}}$ is defined only through its gradient; there is in general no scalar function the code is minimising whose value you could log.

### 3.2 Why dropping the Jacobian is justified
1. *Cost.* Keeping $J_t^\top v$ needs a backward pass through the U-Net (activations stored, roughly 2–3× the compute and memory of the forward). Dropping it needs one no-grad forward (two CFG branches, batched).
2. *Conditioning.* By §1.3, $\hat\epsilon\approx-\sigma_t\nabla\log p_t$, so $J_t\approx -\sigma_t\nabla^2\log p_t(x_t)$, a scaled Hessian. When the data lie near a low-dimensional set and $\sigma_t$ is small, $p_t$ is very peaked in the normal directions (curvature $\sim 1/\sigma_t^2$) and flat along the data (curvature $\sim 1/s^2$ for a data spread $s\gg\sigma_t$), so the eigenvalues of $J_t$ range from about $\sigma_t/s^2$ to $1/\sigma_t$: a condition number of order $s^2/\sigma_t^2$. Multiplying the residual by such a matrix makes the gradient dominated by a few directions and amplifies the Monte Carlo noise in $\hat\epsilon - \epsilon$ (the worked example below computes these numbers).
3. *What remains is an exact gradient of a meaningful objective.* Consider the KL between the noised version of the single image $x$ and the model's noised marginal at level $t$:
$$\mathrm{KL}_t(x) := \mathrm{KL}\big(q(x_t\mid x)\,\|\,p_t(x_t\mid y)\big) = \mathbb E_{\epsilon}\big[\log q(x_t\mid x) - \log p_t(x_t\mid y)\big].$$
With the reparameterisation $x_t = \sqrt{\bar\alpha_t}x + \sigma_t\epsilon$: (i) $\log q(x_t\mid x) = -\|\epsilon\|^2/2 + \text{const}$ does not depend on $x$; (ii) $\nabla_x\big[-\log p_t(x_t\mid y)\big] = -\sqrt{\bar\alpha_t}\,\nabla_{x_t}\log p_t(x_t\mid y)\approx\frac{\sqrt{\bar\alpha_t}}{\sigma_t}\hat\epsilon_\phi(x_t,t,y)$. Hence
$$\nabla_x\mathrm{KL}_t(x) \approx \frac{\sqrt{\bar\alpha_t}}{\sigma_t}\,\mathbb E_\epsilon\big[\hat\epsilon_\phi(x_t,t,y)\big] = \frac{\sqrt{\bar\alpha_t}}{\sigma_t}\,\mathbb E_\epsilon\big[\hat\epsilon_\phi(x_t,t,y) - \epsilon\big],$$
where the last step uses $\mathbb E[\epsilon]=0$: subtracting $\epsilon$ does not change the expectation, but it is a **control variate** that cancels much of the Monte Carlo noise: $\hat\epsilon(x_t)$ contains a component proportional to the very $\epsilon$ that was injected (in the Gaussian example of §3.4 its coefficient is $\sigma_t^2/(\bar\alpha_t s^2+\sigma_t^2)$, close to 1 at high noise), and subtracting $\epsilon$ removes most of it. No U-Net Jacobian appears, because we differentiate $\log p_t$ (whose gradient *is* $\hat\epsilon$ up to scale), not the squared error. So $\nabla_x\mathcal L_{\text{SDS}} = \nabla_x\,\mathbb E_t\big[w(t)\,\tfrac{\sigma_t}{\sqrt{\bar\alpha_t}}\,\mathrm{KL}_t(x)\big]$, which is DreamFusion's result.

### 3.3 Relation to $\hat x_0$ (derivation)
The denoiser's estimate of the clean image is $\hat x_0 = (x_t - \sigma_t\hat\epsilon)/\sqrt{\bar\alpha_t}$. Substitute $x_t = \sqrt{\bar\alpha_t}x + \sigma_t\epsilon$:
$$\sqrt{\bar\alpha_t}\,\hat x_0 = \sqrt{\bar\alpha_t}\,x + \sigma_t(\epsilon - \hat\epsilon)\quad\Longrightarrow\quad \hat\epsilon - \epsilon = \frac{\sqrt{\bar\alpha_t}}{\sigma_t}\,\big(x - \hat x_0\big).$$
With the weight used here, $w(t)=1-\bar\alpha_t=\sigma_t^2$, the per-sample gradient is $g = \sigma_t\sqrt{\bar\alpha_t}\,(x - \hat x_0)$, and a gradient-descent step $x\leftarrow x-\eta g$ moves $x$ a fraction $\eta\,\sigma_t\sqrt{\bar\alpha_t}\le\eta/2$ of the way toward $\hat x_0$ (the maximum $1/2$ is at $\bar\alpha_t = 1/2$). So SDS repeatedly pulls $x$ toward "what the (guided) denoiser thinks the clean image is" at a random noise level.

### 3.4 Mode seeking, in one line of algebra
If the prior were Gaussian, $p_{\text{data}} = \mathcal N(\mu, s^2 I)$, then $p_t = \mathcal N(\sqrt{\bar\alpha_t}\mu, (\bar\alpha_t s^2 + \sigma_t^2)I)$ and the exact predictor is $\hat\epsilon = \sigma_t(x_t - \sqrt{\bar\alpha_t}\mu)/(\bar\alpha_t s^2+\sigma_t^2)$. Taking $\mathbb E_\epsilon$ (with $\mathbb E[x_t] = \sqrt{\bar\alpha_t}x$):
$$\mathbb E_\epsilon[\hat\epsilon - \epsilon] = \frac{\sigma_t\sqrt{\bar\alpha_t}}{\bar\alpha_t s^2+\sigma_t^2}\,(x - \mu).$$
The SDS gradient vanishes only at $x=\mu$, for **every** $s$: SDS converges to the mode, not to a sample of the distribution (a sample would have spread $s$). For a multimodal prior, large-$t$ terms see a heavily smoothed, nearly unimodal $p_t$ whose mode is close to the data mean (a gray image), which is why small guidance gives washed-out results and why a large CFG scale (which sharpens $p(y\mid x_t)^w$) is needed.

**Key implementation points (always asked in interviews):**
- The model forward runs under `no_grad`; the gradient $g$ is a constant tensor. Use the "reparameterization trick" to turn it into a loss: `loss = 0.5 * ((x - (x - g).detach())**2).sum()`, so that $\partial\,\text{loss}/\partial x = g$. (Or `(g.detach() * x).sum()`.) The **value** of this loss is meaningless; when logging, record $\|g\|$ or $\|\hat\epsilon-\epsilon\|^2$ instead.
- $w(t) = 1-\bar\alpha_t$ (DreamFusion's choice).
- **The CFG scale must be large** (5–10 here; 100 in DreamFusion): SDS is mode-seeking, and with a small $w$ the result is grayish and blurry.
- **Sampling t**: $t\sim U[t_{min}, t_{max}]$; a common practice is to anneal $t_{max}$ from large to small (settle the coarse structure first, then refine the details).
- **Known region**: a soft constraint $\lambda\|(1-m)\odot(x - x_{gt})\|^2$ (the project requires that the "known part matches"), or a hard parameterization $x = (1-m)\odot x_{gt} + m\odot\theta$.
- Relation to $\hat x_0$ (§3.3): $\hat\epsilon - \epsilon = \frac{\sqrt{\bar\alpha_t}}{\sqrt{1-\bar\alpha_t}}(x - \hat x_0)$, so SDS essentially pulls $x$ toward "what the denoiser thinks it should look like".
- Batch scaling: the code divides both loss terms by $B$, so each image receives gradient $g/B$; the ratio between the SDS and known-region terms is unchanged, and Adam is (up to its $\epsilon$) invariant to that global scale.
'''),
    code(r'''
# Worked example for 3.2-3.4 with an analytic "denoiser": prior N(mu, diag(s^2)) in 2D, one wide and one thin direction.
# The exact eps-predictor of this prior is eps_hat(x_t) = sigma (x_t - sqrt(ab) mu) / (ab s^2 + sigma^2).
sd = {k: v.double().cpu() for k, v in SCHED.items()}
mu_g, s_g = torch.tensor([0.5, -0.3], dtype=torch.float64), torch.tensor([1.0, 0.01], dtype=torch.float64)
def eps_exact(x_t, abar):
    sig = (1 - abar).sqrt()
    return sig * (x_t - abar.sqrt() * mu_g) / (abar * s_g ** 2 + sig ** 2)

g_ = torch.Generator().manual_seed(0)
x_img = torch.tensor([2.0, 1.0], dtype=torch.float64)
t_ = 100; abar = sd["ab"][t_]; sig = (1 - abar).sqrt()
eps_mc = torch.randn(100_000, 2, generator=g_, dtype=torch.float64)
x_t = abar.sqrt() * x_img + sig * eps_mc
res = eps_exact(x_t, abar) - eps_mc
# (3.3) identity eps_hat - eps = sqrt(ab)/sigma * (x - x0_hat), sample by sample
x0_hat = (x_t - sig * eps_exact(x_t, abar)) / abar.sqrt()
assert is_close(res, abar.sqrt() / sig * (x_img - x0_hat), atol=1e-9)
# (3.4) E[eps_hat - eps] = sigma sqrt(ab) (x - mu) / (ab s^2 + sigma^2)
closed = sig * abar.sqrt() * (x_img - mu_g) / (abar * s_g ** 2 + sig ** 2)
print("MC mean of eps_hat - eps:", res.mean(0).numpy().round(3), " closed form:", closed.numpy().round(3))
assert is_close(res.mean(0), closed, atol=0.01)
# control variate: Var(eps_hat - eps) vs Var(eps_hat), per coordinate
print("variance with / without subtracting eps:", res.var(0).numpy().round(3), eps_exact(x_t, abar).var(0).numpy().round(3))
# (3.2) conditioning of the Jacobian J = sigma / (ab s^2 + sigma^2) (diagonal here) at a small and a large t
for tt in [2, 100]:
    ab_ = sd["ab"][tt]; sg = (1 - ab_).sqrt()
    J = sg / (ab_ * s_g ** 2 + sg ** 2)
    print(f"t={tt:3d}: sigma={sg:.3f}, Jacobian eigenvalues {J.numpy().round(3)}, condition number {J.max() / J.min():.0f}")
# SDS descent with w(t) = sigma^2 and random t converges to the MODE mu, not to a sample.
# Single-sample gradients are noisy (SGD jitter of ~0.2 in the wide direction), so average the last 1500 iterates.
x_sds_toy, x_avg = x_img.clone(), torch.zeros(2, dtype=torch.float64)
for it in range(3000):
    tt = int(torch.randint(4, int(0.98 * T), (1,), generator=g_)); ab_ = sd["ab"][tt]; sg = (1 - ab_).sqrt()
    e_ = torch.randn(2, generator=g_, dtype=torch.float64)
    x_sds_toy -= 0.5 * sg ** 2 * (eps_exact(ab_.sqrt() * x_sds_toy + sg * e_, ab_) - e_)
    if it >= 1500:
        x_avg += x_sds_toy / 1500
print("SDS on a Gaussian prior: averaged iterate", x_avg.numpy().round(3), " mode mu =", mu_g.numpy())
assert is_close(x_avg, mu_g, atol=0.1)
'''),
    ex(r'''
def sds_loss(model, opt_image, gt_image, mask, digit_class, step, num_steps,
             guidance=7.5, lam_known=10.0, t_range=(0.02, 0.98), t_anneal_to=0.4):
    """opt_image: (B,1,H,W) leaf tensor with requires_grad. mask: 1 = unknown.
    - t_max anneals linearly from t_range[1] to t_anneal_to (fractions of T) over the run;
      sample ONE integer t ~ U[t_min*T, t_max*T) for the whole batch.
    - g = (1 - ab[t]) * (eps_cfg(x_t) - eps), computed without grad.
    - sds = 0.5 * sum((x - (x - g).detach())^2) / B ;  known = lam_known * sum(((x - gt) * (1-m))^2) / B
    Return (total_loss, logs) with logs = dict(t=..., sds_grad_norm=..., known=..., eps_residual=...)."""
    # TODO
    raise NotImplementedError
''', r'''
def sds_loss(model, opt_image, gt_image, mask, digit_class, step, num_steps,
             guidance=7.5, lam_known=10.0, t_range=(0.02, 0.98), t_anneal_to=0.4):
    """opt_image: (B,1,H,W) leaf tensor with requires_grad. mask: 1 = unknown.
    - t_max anneals linearly from t_range[1] to t_anneal_to (fractions of T) over the run;
      sample ONE integer t ~ U[t_min*T, t_max*T) for the whole batch.
    - g = (1 - ab[t]) * (eps_cfg(x_t) - eps), computed without grad.
    - sds = 0.5 * sum((x - (x - g).detach())^2) / B ;  known = lam_known * sum(((x - gt) * (1-m))^2) / B
    Return (total_loss, logs) with logs = dict(t=..., sds_grad_norm=..., known=..., eps_residual=...)."""
    B = opt_image.shape[0]
    frac = step / max(1, num_steps - 1)
    t_max = t_range[1] + (t_anneal_to - t_range[1]) * frac
    lo, hi = int(t_range[0] * T), max(int(t_max * T), int(t_range[0] * T) + 1)
    t = int(torch.randint(lo, hi, (1,)).item())
    y = digit_class if torch.is_tensor(digit_class) else torch.full((B,), int(digit_class), device=opt_image.device)
    with torch.no_grad():
        eps = torch.randn_like(opt_image)
        abar = SCHED["ab"][t]
        x_t = abar.sqrt() * opt_image + (1 - abar).sqrt() * eps
        eps_hat = eps_cfg(model, x_t, t, y.to(opt_image.device), guidance)
        g = (1 - abar) * (eps_hat - eps)
    sds = 0.5 * ((opt_image - (opt_image - g).detach()) ** 2).sum() / B      # d/dx = g
    known = lam_known * (((opt_image - gt_image) * (1 - mask)) ** 2).sum() / B
    logs = dict(t=t, sds_grad_norm=g.norm().item() / B ** 0.5, known=known.item(),
                eps_residual=((eps_hat - eps) ** 2).mean().item())
    return sds + known, logs
'''),
    ex(r'''
def inpaint_with_sds(model, gt_image, mask, digit_class, num_optimization_steps=300, lr=0.05, **sds_kwargs):
    """Initialize x = gt * (1 - mask) + 0 * mask (unknown starts at 0 = mid-gray), optimize with Adam.
    Clamp x to [-1, 1] after each step (in-place under no_grad). Return (x.detach(), history list of logs)."""
    # TODO
    raise NotImplementedError
''', r'''
def inpaint_with_sds(model, gt_image, mask, digit_class, num_optimization_steps=300, lr=0.05, **sds_kwargs):
    """Initialize x = gt * (1 - mask) + 0 * mask (unknown starts at 0 = mid-gray), optimize with Adam.
    Clamp x to [-1, 1] after each step (in-place under no_grad). Return (x.detach(), history list of logs)."""
    gt_image, mask = gt_image.to(device), mask.to(device).float()
    x = (gt_image * (1 - mask)).clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=lr)
    history = []
    for step in range(num_optimization_steps):
        loss, logs = sds_loss(model, x, gt_image, mask, digit_class, step, num_optimization_steps, **sds_kwargs)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(-1, 1)
        history.append(logs)
        if step % 100 == 0 or step == num_optimization_steps - 1:
            print(f"step {step:4d} | t {logs['t']:3d} | |g| {logs['sds_grad_norm']:.3f} | known {logs['known']:.4f} | eps res {logs['eps_residual']:.3f}")
    return x.detach(), history
'''),
    code(r'''
torch.manual_seed(0); t0 = time.time()
x_sds, sds_hist = inpaint_with_sds(model, gt, mask, y_gt.to(device), num_optimization_steps=300)
x_sds = x_sds.cpu()
print(f"SDS: masked MSE {masked_mse(x_sds):.3f}, class acc {class_accuracy(x_sds, y_gt):.2f}, "
      f"known-region mean abs err {((x_sds - gt) * (1 - mask)).abs().mean():.4f}, {time.time() - t0:.1f}s")

fig, axes = plt.subplots(1, 3, figsize=(10, 2.5))
axes[0].plot([h["known"] for h in sds_hist]); axes[0].set_yscale("log"); axes[0].set_title("known-region loss")
axes[1].plot(smooth([h["sds_grad_norm"] for h in sds_hist], 20)); axes[1].set_title("|SDS grad| (smoothed)")
axes[2].plot([h["t"] for h in sds_hist], ".", ms=2); axes[2].set_title("sampled t (annealed)")
for a in axes: a.set_xlabel("step")
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(3, 6, figsize=(7, 3.8))
for j in range(6):
    for r, (name, im) in enumerate([("original", gt), ("masked", image_masked), ("SDS", x_sds)]):
        axes[r, j].imshow(im[j, 0] * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1); axes[r, j].axis("off")
        if j == 0: axes[r, j].set_title(name, fontsize=8, loc="left")
plt.tight_layout(); plt.show()

assert masked_mse(x_sds) < 0.8 * base_mse and class_accuracy(x_sds, y_gt) >= 0.75
assert ((x_sds - gt) * (1 - mask)).abs().mean() < 0.05
print("✅ SDS inpainting")
'''),
    md(r'''
### 🔬 Ablations (do them yourself and put them in your write-up's reflection paragraph)
1. `guidance=1.0` vs `7.5` vs `30`: small guidance gives grayish results (at large $t$ the mode of the smoothed prior is close to the gray data mean, §3.4); large guidance is sharper but may oversaturate.
2. Remove t-annealing (`t_anneal_to=0.98`): slower convergence / messier structure.
3. `lam_known=0`: the known region drifts; compare with the hard parameterization $x=(1-m)\,x_{gt}+m\,\theta$.
4. Keep the UNet Jacobian (no detach; backpropagate directly through $\|\hat\epsilon-\epsilon\|^2$): about 2–3× slower per step and noisier, with updates dominated by the few high-curvature directions of $J_t$ (§3.2) -- which is why SDS removes it.
5. Initialization: fill the unknown region with 0 / random noise / the mean image.
'''),
    code(r'''
for w in [1.0, 7.5]:
    torch.manual_seed(0)
    xw, _ = inpaint_with_sds(model, gt[:16], mask, y_gt[:16].to(device), num_optimization_steps=150, guidance=w)
    xw = xw.cpu()
    print(f"guidance {w}: class acc {class_accuracy(xw, y_gt[:16]):.2f}, mean |x| in unknown region {(xw.abs() * mask).sum() / (mask.sum() * 16):.2f}  (saturation)")
'''),
    md(r'''
---
# Part 4 · Migrating to MNIST + Colab GPU (notes for a real MNIST project)

- **Data**: `transforms.Resize((16,16))` + `Normalize((0.5,), (0.5,))` → $[-1,1]$. Note that placing `Resize` after `ToTensor` does an antialiased resize on the tensor, which is fine.
- **Model**: the same UNet, widened (ch=64–128), two downsampling levels (16→8→4), with a self-attention block at 8×8; a few M to 30M parameters. Conditioning again uses `Embedding(10 + 1, d)`.
- **Training**: T=1000 (linear or cosine), Adam 1e-4~2e-4 (a common choice in project skeletons is 1e-4), 7 epochs × 469 steps; **EMA weights** (decay 0.999) noticeably improve sample quality; set `num_workers` to 2 on Colab. Use `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler` to speed up.
- **Sampling**: 1000-step DDPM is too slow → DDIM with 50–100 steps (see Chapter 20); or run DDPM directly with a smaller T.
- **Inpainting mask convention**: in the usual skeleton `mask=1` is the unknown region, and the unknown region of `image_masked` is filled with −1; note that `create_mask` returns `(1,1,H,W)` while the image from `valset[i]` is `(1,H,W)` -- you must `unsqueeze(0)` before feeding the model; `label` is a Python int and must be converted to a tensor.
- **Pitfalls in SDS skeletons**: do not let `inpaint_with_sds` create its optimized image from a global variable -- build it from the function's arguments; and to do t-annealing, `sds_loss` needs the step as a parameter, so add it.
- **Code quality**: type hints, docstrings that state shapes, no global variables, all hyperparameters in one config dataclass, single-responsibility functions, fixed random seeds, loss curves with a title and axis labels.
- **Reflection paragraph template** (typically required in a write-up):
  > *What I tried*: … *What worked*: … (with numbers: final loss, classifier accuracy, masked MSE) *What didn't*: … *How I debugged*: overfit a single batch first; checked forward-process statistics; visualized $\hat x_0$ at several t; verified CFG with w=0/1. *With more time*: EMA, DDIM sampler, RePaint resampling sweep, hard-constraint SDS, VSD (ProlificDreamer) instead of SDS.
'''),
    md(r'''
## Interview follow-up Q&A

<details><summary>1. Why predict ε rather than x₀ directly? What other parameterizations exist?</summary>

The target $\epsilon\sim\mathcal N(0,I)$ has unit variance at every $t$, so the regression target has the same scale at all noise levels and a uniform-in-$t$ loss is well balanced; with $x_0$-prediction the irreducible error $\mathbb E\|x_0-\mathbb E[x_0\mid x_t]\|^2$ is near 0 at small $t$ and near $\mathrm{Var}(x_0)$ at large $t$, so the loss scale varies strongly with $t$. The uniform $\epsilon$-loss is the ELBO with the per-step weight $\beta_t/(2\alpha_t(1-\bar\alpha_{t-1}))$ replaced by 1 (§1.3), i.e. a reweighted ELBO, and its minimiser is the scaled score $-\sigma_t\nabla\log p_t$. You can also predict $x_0$ or $v=\sqrt{\bar\alpha}\epsilon-\sqrt{1-\bar\alpha}x_0$ (v-pred is more stable at the high-noise end and is commonly used for distillation / few-step sampling). Flow matching predicts the velocity $\epsilon - x_0$ (many recent video models use flow matching). The three can be converted into one another (see Chapter 20).
</details>

<details><summary>2. Why does CFG need label dropout during training?</summary>

The same network must learn both $\epsilon(x_t, t, y)\approx-\sigma_t\nabla\log p_t(x_t\mid y)$ and $\epsilon(x_t, t, \varnothing)\approx-\sigma_t\nabla\log p_t(x_t)$. By Bayes' rule, $\nabla\log p_t(y\mid x_t) = \nabla\log p_t(x_t\mid y) - \nabla\log p_t(x_t)$, so their difference approximates $-\sigma_t\,\nabla\log p_t(y\mid x_t)$: the gradient of an implicit classifier, obtained without training one (§1.4 (d)). Without dropout the null embedding is never trained, $\epsilon(x_t,t,\varnothing)$ is an arbitrary function, and the difference has no meaning. The dropout rate trades capacity: with $p_{uncond}=0.1$, 90% of updates train the conditional model.
</details>

<details><summary>3. Why does the replacement method noise the known region to t−1 instead of pasting in the clean x₀?</summary>

The network at the next step is evaluated at level $t-1$ and was trained only on inputs in which **every** pixel is $\sqrt{\bar\alpha_{t-1}}x_0 + \sqrt{1-\bar\alpha_{t-1}}\,\epsilon$. Pasting clean pixels gives the known region noise variance 0 instead of $1-\bar\alpha_{t-1}$ (and scale 1 instead of $\sqrt{\bar\alpha_{t-1}}$); e.g. near the start of sampling $1-\bar\alpha_{t-1}\approx 1$, so the known pixels would be off-distribution by a full unit of standard deviation. The network then treats that region as an anomalous signal and its $\hat\epsilon$ there and at the boundary is meaningless, producing seams. Noising the known region with $q(x_{t-1}\mid x_0)$ makes it exactly in-distribution (§2.1).
</details>

<details><summary>4. Why does SDS still work after dropping the UNet Jacobian?</summary>

Three reasons (§3.2): (1) the Jacobian is expensive (a backward pass through the U-Net per step); (2) it approximates a scaled Hessian $-\sigma_t\nabla^2\log p_t$, whose eigenvalues span roughly $\sigma_t/s^2$ to $1/\sigma_t$, so at small noise levels it is badly conditioned and amplifies the Monte Carlo noise; (3) the remaining expression is not an ad-hoc truncation but, up to the score approximation, the **exact** gradient of a weighted KL: with $x_t=\sqrt{\bar\alpha_t}x+\sigma_t\epsilon$, $\nabla_x\mathrm{KL}\big(q(x_t\mid x)\,\|\,p_t(x_t\mid y)\big) = \frac{\sqrt{\bar\alpha_t}}{\sigma_t}\mathbb E_\epsilon[\hat\epsilon - \epsilon]$, because the entropy term of $q(x_t\mid x)$ does not depend on $x$ and the gradient of $\log p_t$ is the score itself (no Jacobian of $\hat\epsilon$ appears); the $-\epsilon$ is a zero-mean control variate. Geometrically, $\hat\epsilon-\epsilon = \frac{\sqrt{\bar\alpha_t}}{\sigma_t}(x-\hat x_0)$, so each step pushes $x$ toward the denoiser's $\hat x_0$.
</details>

<details><summary>5. Why are SDS results often oversaturated and oversmoothed? How can this be improved?</summary>

SDS is mode-seeking (its fixed point is a mode of the noise-smoothed, guided density, not a sample; §3.4) and its single-sample gradient has high variance. At large $t$ the smoothed prior's mode is close to the data mean, so it needs a large CFG to obtain sharp results, whose side effect is saturation. Improvements: VSD (ProlificDreamer, which uses a LoRA to estimate the score of the current distribution in place of $\epsilon$), NFSD, a DDIM-inversion version of SDS (using deterministic noise instead of random ε), t-annealing, negative prompts.
</details>

<details><summary>6. How do you debug a diffusion model whose training loss decreases but whose samples are all noise?</summary>

Check in order: (1) whether the t index convention is consistent between forward and sampling (off-by-one); (2) the broadcast shape of `ab[t]`; (3) that the model is in eval mode and under `no_grad` during sampling; (4) the data range $[-1,1]$ and the final clamp/denormalization; (5) use an oracle: feed the true $\epsilon$ into the sampling formula, which should reconstruct $x_0$ perfectly; (6) single step: given $x_t$, visualize $\hat x_0$; (7) overfit a single batch.
</details>

<details><summary>7. Why does the diffusion UNet use GroupNorm instead of BatchNorm?</summary>

Small batches (memory), train/eval consistency, and samples at different t within the same batch have wildly different statistics -- BN would mix samples of different noise levels when computing statistics, which makes little sense.
</details>

<details><summary>8. What does "inpainting" correspond to in an autoregressive video world model (AR DiT)?</summary>

Autoregressively generating the next frame is essentially **inpainting / extrapolation along the time axis**: past frames are the known region (clean or lightly noised context, provided through causal attention + KV cache), and future frames are the unknown region. Methods such as Diffusion Forcing give each frame an independent noise level, unifying "conditioning frames" and "generated frames".
</details>
'''),
]
