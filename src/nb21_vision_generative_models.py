from build import md, code, ex

CELLS = [
    md(r'''
# 21 · Vision Generative Model Building Blocks (VAE / VQ / GAN / FID / perceptual loss / distillation)

A modern video world model = **an autoregressive diffusion transformer in latent space** + few-step distillation. An interviewer will likely start from "the generative-model components you know", ask you to **write a small op from scratch**, and then keep probing (escalating, easy → deep):

| Part | Level 0 (warm-up) | Deeper follow-ups |
|---|---|---|
| 1. VAE | reparameterization, closed-form KL | the ELBO reduction trap (= implicit β), logvar clamp, posterior collapse, KL annealing / free bits |
| 2. VQ-VAE | vectorized nearest-neighbor codebook lookup | straight-through, where to put the detach in the codebook/commitment loss, EMA codebook, dead codes, FSQ |
| 3. GAN losses | non-saturating vs minimax | hinge, WGAN-GP (`create_graph=True`), R1, spectral norm power iteration |
| 4. Evaluation metrics | Fréchet distance | `sqrtm` numerical issues, torch-only version, small-sample bias, IS, KID (unbiased MMD) |
| 5. Perceptual loss | LPIPS-style distance | Gram / style loss, feature matching |
| 6. Few-step distillation | progressive distillation target | consistency model: EMA target, stopgrad, boundary conditions c_skip / c_out |
| 7. Latent diffusion | latent scaling factor | why it changes the effective SNR of the noise schedule |

Already covered in other notebooks and **not repeated** here: DDPM/DDIM/CFG/flow matching/v-pred/EMA (Chapter 20), diffusion training + RePaint + SDS (Chapter 22), soft histogram / MMD / Wasserstein (Chapter 19).

**Learning goals**
- For every component you should be able to: write the formula → state the shapes → write the vectorized implementation → verify with a small example / closed-form solution → explain the numerical pitfalls.
- Where the detach / stopgrad goes and which parameters the gradient reaches should be something you can **prove with a test**, not just assert.
- Be able to talk through the code in English while writing it (see the 🗣️ blocks).

**Estimated time**: 4-5 hours (can be split up by part).
'''),
    code(r'''
import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy
import scipy.linalg

torch.manual_seed(0)
np.random.seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
print("torch", torch.__version__, "| numpy", np.__version__, "| scipy", scipy.__version__)
'''),

    # ------------------------------------------------------------------ VAE
    md(r'''
# Part 1 · VAE

### Interview rhythm (staging)
> **Interviewer:** "Let's start simple. Your encoder outputs `mu` and `logvar` of shape `(B, D)`. Sample a latent so that we can backprop into the encoder."
>
> **Follow-up 1:** "Write the KL term. How do you check it's correct?"
>
> **Follow-up 2:** "Your reconstruction loss uses `F.mse_loss` with default reduction and the KL is summed. What did you just implicitly do?"
>
> **Follow-up 3:** "Training produces NaNs after a few thousand steps / the decoder ignores the latent. What's going on?"

## 1.1 Reparameterization trick

**Notation.** $x$ is one data point; the encoder with parameters $\phi$ outputs $\mu=\mu_\phi(x)\in\mathbb R^{D}$ and $\ell=\log\sigma^2_\phi(x)\in\mathbb R^{D}$ (in code both are `(B, D)`, one row per sample); $q_\phi(z|x)=\mathcal N(\mu,\mathrm{diag}(\sigma^2))$ is the approximate posterior; $f(z)$ is any downstream loss (e.g. $-\log p_\theta(x|z)$). We need $\nabla_\phi\,\mathbb E_{z\sim q_\phi}[f(z)]$.

**The problem.** The parameters $\phi$ sit inside the *distribution* we take the expectation over, so we cannot simply push $\nabla_\phi$ inside $\mathbb E$; and a sampled number $z$ carries no derivative w.r.t. $\mu,\sigma$ (sampling is not a differentiable function of its parameters).

**The fix.** Write the sample as a deterministic, differentiable function of the parameters and of parameter-free noise:
$$z = g_\phi(\epsilon) = \mu + \sigma \odot \epsilon,\quad \epsilon\sim\mathcal N(0, I),\quad \sigma = \exp(\tfrac12 \ell)$$
Since $\epsilon$'s distribution does not depend on $\phi$, the gradient can be moved inside (under mild regularity, dominated convergence):
$$\nabla_\phi\,\mathbb E_{\epsilon}\big[f(g_\phi(\epsilon))\big] = \mathbb E_{\epsilon}\Big[\Big(\tfrac{\partial g_\phi(\epsilon)}{\partial\phi}\Big)^{\!\top}\nabla_z f(z)\Big]$$
Per coordinate: $\partial z_d/\partial\mu_d = 1$ and $\partial z_d/\partial\ell_d = \tfrac{\partial}{\partial\ell_d}e^{\ell_d/2}\epsilon_d = \tfrac12\sigma_d\epsilon_d$ (the Jacobian is diagonal).

**Pathwise vs score-function (REINFORCE).** The alternative identity $\nabla_\phi\mathbb E_{q_\phi}[f] = \mathbb E_{q_\phi}[f(z)\,\nabla_\phi\log q_\phi(z)]$ works for any distribution and non-differentiable $f$, but uses only the *value* of $f$, not its slope, and so typically has much higher variance. Worked example ($D=1$, $f(z)=z^2$, $\mu=\sigma=1$, true gradient $\partial_\mu(\mu^2+\sigma^2)=2\mu=2$):
1. pathwise: $2z = 2(\mu+\epsilon)$, mean $2$, variance $4\sigma^2 = 4$;
2. score function: $f(z)\,(z-\mu)/\sigma^2 = (1+\epsilon)^2\epsilon$, mean $\mathbb E[\epsilon+2\epsilon^2+\epsilon^3]=2$, variance $\mathbb E[(\epsilon+2\epsilon^2+\epsilon^3)^2]-4 = (1+12+15+6)-4 = 30$ (using $\mathbb E\epsilon^2=1,\mathbb E\epsilon^4=3,\mathbb E\epsilon^6=15$, odd moments 0).
Both are unbiased; the pathwise one has 7.5× smaller variance here. The cell after the test checks this numerically.

`torch.distributions.Normal(mu, std).rsample()` does exactly this (`r` = reparameterized); `.sample()` samples under `no_grad`, so the **gradient is cut**.

Why the network outputs `logvar` rather than `std`: $\ell$ is an unconstrained real number, so $\sigma=e^{\ell/2}>0$ holds automatically, and $\log\sigma^2$ appears directly in the KL (1.2), so no extra `log` is needed.
'''),
    ex(r'''
def reparameterize(mu, logvar, eps=None):
    """mu, logvar: (B, D). eps: optional (B, D) standard-normal noise (sampled if None).
    Return z = mu + exp(0.5 * logvar) * eps, shape (B, D), differentiable w.r.t. mu and logvar."""
    # TODO
    raise NotImplementedError
''', r'''
def reparameterize(mu, logvar, eps=None):
    """mu, logvar: (B, D). eps: optional (B, D) standard-normal noise (sampled if None).
    Return z = mu + exp(0.5 * logvar) * eps, shape (B, D), differentiable w.r.t. mu and logvar."""
    if eps is None:
        eps = torch.randn_like(mu)
    return mu + torch.exp(0.5 * logvar) * eps
'''),
    code(r'''
torch.manual_seed(0)
B, D = 4, 3
mu = torch.randn(B, D, dtype=torch.float64, requires_grad=True)
logvar = torch.randn(B, D, dtype=torch.float64, requires_grad=True)

# equivalence with Normal.rsample: recover the eps rsample used, feed it to ours
z_rs = torch.distributions.Normal(mu, torch.exp(0.5 * logvar)).rsample()
eps = ((z_rs - mu) / torch.exp(0.5 * logvar)).detach()
z = reparameterize(mu, logvar, eps)
assert_close(z, z_rs)

# gradients: dz/dmu = 1, dz/dlogvar = 0.5 * std * eps  (and identical to rsample's)
g1 = torch.autograd.grad(z.sum(), (mu, logvar))
g2 = torch.autograd.grad(z_rs.sum(), (mu, logvar))
assert_close(g1[0], torch.ones_like(mu))
assert_close(g1[1], 0.5 * torch.exp(0.5 * logvar.detach()) * eps)
assert_close(g1[1], g2[1])
# .sample() cuts the graph
assert not torch.distributions.Normal(mu, logvar.exp()).sample().requires_grad
# statistics of sampled z
zz = reparameterize(torch.full((200000, 1), 2.0, dtype=torch.float64), torch.full((200000, 1), math.log(9.0), dtype=torch.float64))
assert abs(zz.mean().item() - 2.0) < 0.03 and abs(zz.std().item() - 3.0) < 0.03
print("✅ reparameterize (matches Normal.rsample incl. gradients)")
'''),
    code(r'''
# worked example from 1.1: gradient of E[z^2] w.r.t. mu at mu = sigma = 1 (true value 2)
g_ = torch.Generator().manual_seed(1)
e_ = torch.randn(1_000_000, generator=g_, dtype=torch.float64)
z_ = 1.0 + e_
pathwise = 2 * z_                         # d f / d z * d z / d mu
score_fn = z_ ** 2 * (z_ - 1.0) / 1.0     # f(z) * d log q / d mu
print(f"pathwise: mean {pathwise.mean():.3f} var {pathwise.var():.2f} (theory 2, 4)")
print(f"score-fn: mean {score_fn.mean():.3f} var {score_fn.var():.2f} (theory 2, 30)")
assert abs(pathwise.mean() - 2) < 0.02 and abs(score_fn.mean() - 2) < 0.05
assert abs(pathwise.var() - 4) < 0.1 and abs(score_fn.var() - 30) < 1.5
'''),
    md(r'''
## 1.2 KL( N(μ, σ²) ‖ N(0, I) ): closed form vs Monte Carlo vs `torch.distributions`

**Notation.** $q=\mathcal N(\mu,\mathrm{diag}(\sigma^2))$ with $\mu,\sigma^2\in\mathbb R^D$, prior $p=\mathcal N(0,I_D)$, $\mathrm{KL}(q\|p)=\mathbb E_{z\sim q}[\log q(z)-\log p(z)]$ in nats.

**Derivation (one dimension).** $\log q(z) = -\tfrac12\log(2\pi\sigma^2) - \frac{(z-\mu)^2}{2\sigma^2}$ and $\log p(z) = -\tfrac12\log(2\pi) - \tfrac{z^2}{2}$. Take $\mathbb E_q$ term by term, using $\mathbb E_q[(z-\mu)^2]=\sigma^2$ and $\mathbb E_q[z^2]=\mu^2+\sigma^2$:
$$\mathrm{KL} = -\tfrac12\log\sigma^2 - \tfrac12 + \tfrac12(\mu^2+\sigma^2) = \tfrac12\big(\mu^2+\sigma^2-\log\sigma^2-1\big)$$
(the $\log 2\pi$ terms cancel). **Several dimensions:** both $q$ and $p$ factorize over $d$, so $\log q-\log p$ is a sum of per-dimension terms and the KL of a product of independent factors is the sum of the factor KLs. This gives the per-sample KL, shape `(B,)`:
$$\mathrm{KL} = \frac12\sum_{d}\left(\mu_d^2 + \sigma_d^2 - \log\sigma_d^2 - 1\right)$$
**Sanity facts.** Each summand is $\tfrac12\mu_d^2 + \tfrac12(\sigma_d^2-1-\log\sigma_d^2)\ge0$, because $u-1-\log u\ge0$ for $u>0$ with equality only at $u=1$; so KL $=0$ iff $\mu=0,\sigma=1$. Worked number: $\mu=1,\sigma^2=e$ gives $\tfrac12(1+e-1-1)=\tfrac12(e-1)\approx0.859$ nats.

Three ways to verify:
1. `torch.distributions.kl_divergence(Normal(mu, std), Normal(0, 1)).sum(-1)`;
2. Monte Carlo: $\mathbb E_{z\sim q}[\log q(z) - \log p(z)]$, which converges to the closed form with many samples (the closed form has zero variance, so prefer it for training);
3. Properties: $\ge 0$, and equal to 0 when $\mu=0,\log\sigma^2=0$.

🗣️ *"For a diagonal Gaussian against a standard normal the KL has a closed form, so I don't need a Monte Carlo estimate — it's exact and zero-variance. I sum over latent dimensions to get a per-sample KL, then average over the batch together with the reconstruction term. I'll sanity-check against torch.distributions and an MC estimate."*
'''),
    ex(r'''
def kl_normal_std(mu, logvar):
    """mu, logvar: (B, D). Return KL(N(mu, exp(logvar)) || N(0, I)) per sample, summed over D -> (B,)."""
    # TODO
    raise NotImplementedError
''', r'''
def kl_normal_std(mu, logvar):
    """mu, logvar: (B, D). Return KL(N(mu, exp(logvar)) || N(0, I)) per sample, summed over D -> (B,)."""
    return 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0).sum(dim=-1)
'''),
    code(r'''
torch.manual_seed(0)
mu = torch.randn(5, 3, dtype=torch.float64)
logvar = torch.randn(5, 3, dtype=torch.float64) * 0.5
kl = kl_normal_std(mu, logvar)
assert kl.shape == (5,)
q = torch.distributions.Normal(mu, torch.exp(0.5 * logvar))
p = torch.distributions.Normal(torch.zeros_like(mu), torch.ones_like(mu))
assert_close(kl, torch.distributions.kl_divergence(q, p).sum(-1))

# Monte Carlo estimate
S = 400000
zs = q.sample((S,))                                   # (S, B, D)
kl_mc = (q.log_prob(zs) - p.log_prob(zs)).sum(-1).mean(0)
print("closed form:", kl.numpy().round(4), "\nMonte Carlo:", kl_mc.numpy().round(4))
assert is_close(kl, kl_mc, atol=0.03)

assert torch.all(kl >= 0)
assert_close(kl_normal_std(torch.zeros(2, 4), torch.zeros(2, 4)), torch.zeros(2))
print("✅ kl_normal_std (closed form == torch.distributions ~= MC)")
'''),
    md(r'''
## 1.3 ELBO: Gaussian / Bernoulli likelihood + the reduction trap

**Notation.** Generative model $p_\theta(x,z)=p(z)\,p_\theta(x|z)$ with prior $p(z)=\mathcal N(0,I)$ and decoder likelihood $p_\theta(x|z)$; encoder $q_\phi(z|x)$ as in 1.1; $x$ has $D_x$ elements (pixels × channels), $z$ has $D$ elements. The marginal likelihood $p_\theta(x)=\int p(z)p_\theta(x|z)\,dz$ is intractable, so we maximize a lower bound.

**Derivation 1 (Jensen).** For any $q$ with $q(z|x)>0$ wherever $p_\theta(x,z)>0$:
$$\log p_\theta(x) = \log\int q(z|x)\frac{p_\theta(x,z)}{q(z|x)}dz = \log\mathbb E_{q}\Big[\frac{p_\theta(x,z)}{q(z|x)}\Big] \;\ge\; \mathbb E_{q}\Big[\log\frac{p_\theta(x,z)}{q(z|x)}\Big] =: \mathrm{ELBO}$$
because $\log$ is concave ($\log\mathbb E[Y]\ge\mathbb E[\log Y]$).

**Derivation 2 (the exact gap).** Write $p_\theta(x,z)=p_\theta(z|x)\,p_\theta(x)$ inside the ELBO:
$$\mathrm{ELBO}=\mathbb E_q\big[\log p_\theta(x) + \log p_\theta(z|x) - \log q(z|x)\big] = \log p_\theta(x) - \mathrm{KL}\big(q(z|x)\,\|\,p_\theta(z|x)\big)$$
So $\log p_\theta(x) = \mathrm{ELBO} + \mathrm{KL}(q\|p_\theta(z|x))$: the bound is tight iff $q$ equals the true posterior, and maximizing the ELBO over $\phi$ is the same as minimizing that KL (since $\log p_\theta(x)$ does not depend on $\phi$).

**Derivation 3 (the training form).** Write instead $p_\theta(x,z)=p_\theta(x|z)\,p(z)$:
$$\log p(x) \ge \mathrm{ELBO} = \underbrace{\mathbb E_{q(z|x)}[\log p(x|z)]}_{\text{reconstruction}} - \underbrace{\mathrm{KL}(q(z|x)\,\|\,p(z))}_{\text{closed form, 1.2}}$$
Training minimizes $\mathcal L = \underbrace{-\log p(x|z)}_{\text{recon}} + \beta\,\mathrm{KL}$ with $z=\mu+\sigma\odot\epsilon$ (a single-sample, reparameterized MC estimate of the recon term; $\beta=1$ is the true negative ELBO).

- **Bernoulli** (binary / [0,1] pixels): $-\log p(x|z) = \sum_{\text{pixels}} \mathrm{BCEWithLogits}(\text{logits}, x)$ — the logits version is numerically stable.
- **Gaussian** (fixed $\sigma$): $-\log p(x|z) = \sum \left[\frac{(x-\hat x)^2}{2\sigma^2} + \tfrac12\log(2\pi\sigma^2)\right]$. The summed squared error $\mathrm{SSE}=\sum(x-\hat x)^2$ is this with the constant dropped and multiplied by $2\sigma^2$.
    → **σ itself is an implicit β**: $\tfrac{1}{2\sigma^2}\mathrm{SSE}+\mathrm{KL} \propto \mathrm{SSE} + 2\sigma^2\,\mathrm{KL}$, so the smaller $\sigma$ is, the larger the recon weight relative to the KL.

⚠️ **Reduction trap**: if recon uses `F.mse_loss(x_hat, x)` (default `mean`, i.e. $\mathrm{SSE}/D_x$) while the KL is summed over the latent dimensions, then $\mathcal L = \mathrm{SSE}/D_x + \mathrm{KL} \propto \mathrm{SSE} + D_x\cdot \mathrm{KL}$. Relative to SSE the KL weight is $D_x$; relative to the exact $\sigma=1$ NLL $\tfrac12\mathrm{SSE}+\mathrm{KL}$ it is **β_eff = D_x/2** (for a 64×64×3 image, $D_x=12288$, so β_eff≈6144!), resulting in blurry reconstructions / posterior collapse. The correct approach: sum both terms per sample, then average over the batch.

**β-VAE**: $\beta>1$ gives a stronger information bottleneck → more disentangled but blurrier; the VAE in latent diffusion is exactly the opposite: it uses a very small KL weight (~1e-6) + perceptual + GAN loss, and the KL is only a light regularizer.
'''),
    ex(r'''
def elbo_loss(x, x_out, mu, logvar, likelihood="bernoulli", beta=1.0, sigma=1.0):
    """x: (B, ...) data; x_out: (B, ...) decoder output (logits if bernoulli, mean if gaussian).
    mu, logvar: (B, D) posterior params.
    recon: (B,) = -log p(x|z) summed over ALL non-batch dims (include the Gaussian constant
           0.5*log(2*pi*sigma^2) per pixel so it is an exact NLL).
    kl: (B,) closed-form KL summed over D.
    Return (loss, recon, kl) with loss = mean over batch of (recon + beta * kl) (scalar)."""
    # TODO
    raise NotImplementedError
''', r'''
def elbo_loss(x, x_out, mu, logvar, likelihood="bernoulli", beta=1.0, sigma=1.0):
    """x: (B, ...) data; x_out: (B, ...) decoder output (logits if bernoulli, mean if gaussian).
    mu, logvar: (B, D) posterior params.
    recon: (B,) = -log p(x|z) summed over ALL non-batch dims (include the Gaussian constant
           0.5*log(2*pi*sigma^2) per pixel so it is an exact NLL).
    kl: (B,) closed-form KL summed over D.
    Return (loss, recon, kl) with loss = mean over batch of (recon + beta * kl) (scalar)."""
    if likelihood == "bernoulli":
        nll = F.binary_cross_entropy_with_logits(x_out, x, reduction="none")
    elif likelihood == "gaussian":
        nll = 0.5 * (x - x_out).pow(2) / sigma**2 + 0.5 * math.log(2 * math.pi * sigma**2)
    else:
        raise ValueError(likelihood)
    recon = nll.flatten(1).sum(1)
    kl = kl_normal_std(mu, logvar)
    return (recon + beta * kl).mean(), recon, kl
'''),
    code(r'''
torch.manual_seed(0)
B, Dx, Dz = 6, 2 * 4 * 4, 5
x_bin = (torch.rand(B, 2, 4, 4, dtype=torch.float64) > 0.5).double()
logits = torch.randn(B, 2, 4, 4, dtype=torch.float64)
mu, logvar = torch.randn(B, Dz, dtype=torch.float64), torch.randn(B, Dz, dtype=torch.float64)

loss, recon, kl = elbo_loss(x_bin, logits, mu, logvar, "bernoulli", beta=0.5)
ref = -torch.distributions.Bernoulli(logits=logits).log_prob(x_bin).flatten(1).sum(1)
assert_close(recon, ref)
assert_close(loss, (ref + 0.5 * kl_normal_std(mu, logvar)).mean())

x_real = torch.randn(B, 2, 4, 4, dtype=torch.float64)
xhat = torch.randn(B, 2, 4, 4, dtype=torch.float64)
_, recon_g, _ = elbo_loss(x_real, xhat, mu, logvar, "gaussian", sigma=0.3)
ref_g = -torch.distributions.Normal(xhat, 0.3).log_prob(x_real).flatten(1).sum(1)
assert_close(recon_g, ref_g)

# reduction pitfall: mean-over-pixels recon + summed KL  ==  (sum recon + Dx * KL) / Dx
mse_mean = F.mse_loss(xhat, x_real, reduction="none").flatten(1).mean(1)
mse_sum = F.mse_loss(xhat, x_real, reduction="none").flatten(1).sum(1)
kl_ = kl_normal_std(mu, logvar)
assert_close((mse_mean + kl_) * Dx, mse_sum + Dx * kl_)
print(f"mean-reduced recon + summed KL  ==> effective beta = Dx = {Dx}")
print("✅ elbo_loss (Bernoulli + Gaussian NLL exact)")
'''),
    md(r'''
## 1.4 Tiny VAE + numerically stable logvar + training

Numerical issue: `logvar` comes from an unconstrained linear layer and occasionally shoots up to 100 → `exp(logvar)` = inf → KL = inf → NaN. Common fixes:
- `logvar.clamp(-30, 20)` (this is what diffusers' `DiagonalGaussianDistribution` does): then $\sigma^2\in[e^{-30},e^{20}]\approx[9\times10^{-14},\,4.9\times10^{8}]$, finite in fp32 (but note $e^{20}$ already overflows fp16, whose max is 65504, so compute this part in fp32). Note the clamp has zero gradient outside the range, so a saturated unit stops learning; it is a safety net, not a substitute for sane initialization;
- or `std = F.softplus(raw) + 1e-4`;
- the decoder outputs logits, and the loss uses `*_with_logits`.

Data: 8×8 binary "horizontal bar / vertical bar" images (16 patterns), with a Bernoulli likelihood. After a few hundred training steps the ELBO loss should drop significantly.
'''),
    ex(r'''
class TinyVAE(nn.Module):
    """MLP VAE for flattened inputs x: (B, x_dim).
    enc: Linear(x_dim, h) -> ReLU -> Linear(h, 2*z_dim)  (split into mu, logvar along last dim)
    dec: Linear(z_dim, h) -> ReLU -> Linear(h, x_dim)    (outputs logits)
    encode(x) -> (mu, logvar), each (B, z_dim), logvar clamped to [logvar_min, logvar_max].
    forward(x) -> (logits (B, x_dim), mu, logvar), using reparameterize()."""
    def __init__(self, x_dim=64, h=128, z_dim=8, logvar_min=-30.0, logvar_max=20.0):
        super().__init__()
        # TODO
        raise NotImplementedError

    def encode(self, x):
        # TODO
        raise NotImplementedError

    def decode(self, z):
        # TODO
        raise NotImplementedError

    def forward(self, x):
        # TODO
        raise NotImplementedError
''', r'''
class TinyVAE(nn.Module):
    """MLP VAE for flattened inputs x: (B, x_dim).
    enc: Linear(x_dim, h) -> ReLU -> Linear(h, 2*z_dim)  (split into mu, logvar along last dim)
    dec: Linear(z_dim, h) -> ReLU -> Linear(h, x_dim)    (outputs logits)
    encode(x) -> (mu, logvar), each (B, z_dim), logvar clamped to [logvar_min, logvar_max].
    forward(x) -> (logits (B, x_dim), mu, logvar), using reparameterize()."""
    def __init__(self, x_dim=64, h=128, z_dim=8, logvar_min=-30.0, logvar_max=20.0):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(x_dim, h), nn.ReLU(), nn.Linear(h, 2 * z_dim))
        self.dec = nn.Sequential(nn.Linear(z_dim, h), nn.ReLU(), nn.Linear(h, x_dim))
        self.logvar_min, self.logvar_max = logvar_min, logvar_max

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=-1)
        return mu, logvar.clamp(self.logvar_min, self.logvar_max)

    def decode(self, z):
        return self.dec(z)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = reparameterize(mu, logvar)
        return self.decode(z), mu, logvar
'''),
    code(r'''
def make_bars(n, g):
    """(n, 8, 8) binary images, each with one horizontal or vertical bar."""
    r = torch.arange(8)
    which = torch.randint(0, 2, (n,), generator=g)
    pos = torch.randint(0, 8, (n,), generator=g)
    hor = (r[None, :, None] == pos[:, None, None]).expand(n, 8, 8)
    ver = (r[None, None, :] == pos[:, None, None]).expand(n, 8, 8)
    return torch.where(which[:, None, None] == 0, hor, ver).float()

torch.manual_seed(0)
vae = TinyVAE()
logits, mu, logvar = vae(torch.rand(5, 64))
assert logits.shape == (5, 64) and mu.shape == (5, 8) and logvar.shape == (5, 8)
# numerical stability: absurd input -> logvar is clamped, exp finite
_, lv = vae.encode(torch.rand(5, 64) * 1e6)
assert lv.max() <= 20.0 and lv.min() >= -30.0 and torch.isfinite(lv.exp()).all()

g = torch.Generator().manual_seed(0)
x_eval = make_bars(1024, g).flatten(1)

def eval_loss():
    with torch.no_grad():
        torch.manual_seed(123)
        lo, m, lv = vae(x_eval)
        return elbo_loss(x_eval, lo, m, lv, "bernoulli")[0].item()

opt = torch.optim.Adam(vae.parameters(), lr=3e-3)
init = eval_loss()
for step in range(300):
    x = make_bars(128, g).flatten(1)
    lo, m, lv = vae(x)
    loss, recon, kl = elbo_loss(x, lo, m, lv, "bernoulli")
    opt.zero_grad()
    loss.backward()
    opt.step()
final = eval_loss()
print(f"-ELBO: {init:.2f} -> {final:.2f} nats  (log 16 = {math.log(16):.2f} is the ideal KL cost of 16 patterns)")
assert final < 0.5 * init
print("✅ TinyVAE trains, ELBO improves")
'''),
    md(r'''
## 1.5 Posterior collapse, KL annealing, free bits, active units

**Posterior collapse**: $q(z|x)\approx p(z)$ holds for all $x$ (KL≈0), and the decoder ignores $z$.

**Why the objective allows (even favours) it.** Average the KL term over the data distribution $p_{\text{data}}(x)$ and let $q(z)=\mathbb E_x q(z|x)$ be the aggregate posterior. Adding and subtracting $\log q(z)$:
$$\mathbb E_x\,\mathrm{KL}(q(z|x)\|p(z)) = \underbrace{\mathbb E_x\,\mathrm{KL}(q(z|x)\|q(z))}_{=\;I_q(x;z)} + \mathrm{KL}(q(z)\|p(z)) \;\ge\; I_q(x;z)$$
So the KL term charges at least one nat for every nat of information $z$ carries about $x$. The reconstruction term pays back only if the decoder *needs* that information. If the decoder can already model $p(x)$ without $z$, the cheapest solution is $I_q(x;z)=0$, i.e. $q(z|x)=p(z)$, and then Derivation 2 of 1.3 shows the ELBO gap is also 0 (the true posterior equals the prior when $x$ and $z$ are independent under the model): a perfectly valid optimum of the ELBO in which the latent is useless. Typical causes:
- the decoder is too strong (an autoregressive decoder can model $p(x)$ by itself, e.g. a PixelCNN / LSTM decoder);
- early in training, the gradient of the KL term first pushes the posterior to the prior before recon has learned to use $z$;
- a wrong reduction makes β_eff huge (see 1.3).

**Remedies**:
- **KL annealing**: β rises linearly from 0 to 1; **cyclical annealing** (Fu et al. 2019) repeats this periodically, rising linearly during the first `ratio` fraction of each cycle and staying at 1 afterwards.
- **Free bits** (Kingma et al. 2016): when a latent dimension's KL (batch-averaged) is below a threshold λ it is no longer penalized: $\sum_d \max(\lambda, \overline{\mathrm{KL}_d})$. Since $\partial\max(\lambda,u)/\partial u = \mathbb 1[u>\lambda]$, dimensions below λ get zero KL gradient: each dimension may carry up to λ nats "for free", which removes the incentive above to push $I_q(x;z_d)$ all the way to 0. (The objective is then no longer a bound on $\log p(x)$; report the true ELBO separately.)
- Weaken the decoder, δ-VAE, VQ-VAE (a discrete latent has no KL to collapse, but suffers from codebook collapse).

**Diagnostic**: *active units* (Burda et al.): $A_d = \mathrm{Var}_x(\mathbb E_{q(z|x)}[z_d])$ (the diagonal of $\mathrm{Cov}_x(\mu(x))$); dimensions with $A_d > 0.01$ count as active. Rationale: a collapsed dimension has $\mu_d(x)\approx0$ for every $x$, so its posterior mean does not vary across the dataset and carries no information about $x$.
'''),
    ex(r'''
def kl_anneal_weight(step, total_steps, n_cycles=1, ratio=0.5):
    """Cyclical KL annealing. period = total_steps / n_cycles; tau = (step mod period) / period.
    Return min(1, tau / ratio) as a python float (n_cycles=1 -> linear warm-up over first ratio*total)."""
    # TODO
    raise NotImplementedError

def free_bits_kl(mu, logvar, free_bits):
    """mu, logvar: (B, D). Per-dim KL averaged over batch -> (D,), clamp each to >= free_bits,
    sum over D -> scalar."""
    # TODO
    raise NotImplementedError

def active_units(mu, threshold=0.01):
    """mu: (N, D) posterior means over a dataset. Return number of dims whose variance across N
    (unbiased) exceeds threshold (python int)."""
    # TODO
    raise NotImplementedError
''', r'''
def kl_anneal_weight(step, total_steps, n_cycles=1, ratio=0.5):
    """Cyclical KL annealing. period = total_steps / n_cycles; tau = (step mod period) / period.
    Return min(1, tau / ratio) as a python float (n_cycles=1 -> linear warm-up over first ratio*total)."""
    period = total_steps / n_cycles
    tau = (step % period) / period
    return float(min(1.0, tau / ratio))

def free_bits_kl(mu, logvar, free_bits):
    """mu, logvar: (B, D). Per-dim KL averaged over batch -> (D,), clamp each to >= free_bits,
    sum over D -> scalar."""
    kl_per_dim = 0.5 * (mu.pow(2) + logvar.exp() - logvar - 1.0).mean(0)
    return kl_per_dim.clamp(min=free_bits).sum()

def active_units(mu, threshold=0.01):
    """mu: (N, D) posterior means over a dataset. Return number of dims whose variance across N
    (unbiased) exceeds threshold (python int)."""
    return int((mu.var(dim=0) > threshold).sum().item())
'''),
    code(r'''
assert kl_anneal_weight(0, 1000) == 0.0
assert abs(kl_anneal_weight(250, 1000) - 0.5) < 1e-12 and kl_anneal_weight(600, 1000) == 1.0
# 4 cycles of 250 steps, ramp over first 125 steps of each
assert kl_anneal_weight(250, 1000, n_cycles=4) == 0.0
assert abs(kl_anneal_weight(250 + 62.5, 1000, n_cycles=4) - 0.5) < 1e-12
assert kl_anneal_weight(250 + 200, 1000, n_cycles=4) == 1.0

# free bits: dim 0 has large KL, dim 1 tiny KL -> dim 1 gets zero gradient
mu = torch.tensor([[2.0, 0.01], [-2.0, 0.0]], dtype=torch.float64, requires_grad=True)
logvar = torch.zeros(2, 2, dtype=torch.float64, requires_grad=True)
fb = free_bits_kl(mu, logvar, free_bits=0.5)
fb.backward()
assert_close(fb, torch.tensor(2.0 + 0.5, dtype=torch.float64))
assert mu.grad[:, 1].abs().max() == 0 and mu.grad[:, 0].abs().min() > 0

# active units: collapsed dims have constant mu
m = torch.cat([torch.randn(500, 3), torch.zeros(500, 2) + 0.001 * torch.randn(500, 2)], 1)
assert active_units(m) == 3
with torch.no_grad():
    au = active_units(vae.encode(x_eval)[0])
print(f"trained TinyVAE active units: {au} / 8")
assert au >= 1
print("✅ kl_anneal_weight / free_bits_kl / active_units")
'''),

    # ------------------------------------------------------------------ VQ
    md(r'''
# Part 2 · VQ-VAE

### Interview rhythm (staging)
> **Interviewer:** "Encoder output `z` is `(B, H, W, D)`, codebook is `(K, D)`. Return the index of the nearest code for every position, vectorized."
>
> **Follow-up 1:** "argmin isn't differentiable. How does the encoder get gradients? Write the loss terms and tell me which parameters each term updates."
>
> **Follow-up 2:** "Half of the codebook is never used. Diagnose and fix." → perplexity, EMA update, dead-code restart, FSQ.

## 2.1 Vectorized nearest-neighbor lookup

**Notation.** Flatten the encoder output to $Z\in\mathbb R^{N\times D}$ with $N=B\cdot H\cdot W$ rows $z_i$; codebook $E\in\mathbb R^{K\times D}$ with rows $e_k$. We want $k_i=\arg\min_k\|z_i-e_k\|^2$.

Expanding the square, $\|z_i-e_k\|^2 = \|z_i\|^2 + \|e_k\|^2 - 2 z_i^\top e_k$, so the full distance matrix is $\mathrm{sq}(Z)\mathbf 1_K^\top + \mathbf 1_N\mathrm{sq}(E)^\top - 2ZE^\top$ → one `(N, K)` matmul costing $O(NKD)$ time and $O(NK)$ extra memory. **Do not** build an `(N, K, D)` difference tensor: same time but $O(NKD)$ memory (e.g. $N=32\cdot32\cdot32=32768$, $K=8192$, $D=256$ in fp32 is 275 GB). Note $\|z_i\|^2$ is constant in $k$ and could even be dropped for the argmin; it is kept so the values are true distances.
- `(N,1) + (K,) - 2 (N,D)@(D,K)` → `(N,K)`, broadcasting is correct;
- floating-point cancellation can make a distance slightly negative: this does not affect argmin, but if you use the distance values themselves you need `clamp_min(0)`;
- you can also use `torch.cdist`, but interviewers usually want to see you derive this expansion.
'''),
    ex(r'''
def vq_nearest(z, codebook):
    """z: (B, H, W, D); codebook: (K, D).
    Return (idx (B, H, W) long, zq (B, H, W, D) = codebook[idx]).
    Use ||z||^2 + ||e||^2 - 2 z.e, no (N, K, D) intermediate."""
    # TODO
    raise NotImplementedError
''', r'''
def vq_nearest(z, codebook):
    """z: (B, H, W, D); codebook: (K, D).
    Return (idx (B, H, W) long, zq (B, H, W, D) = codebook[idx]).
    Use ||z||^2 + ||e||^2 - 2 z.e, no (N, K, D) intermediate."""
    D = z.shape[-1]
    zf = z.reshape(-1, D)                                            # (N, D)
    d2 = zf.pow(2).sum(1, keepdim=True) + codebook.pow(2).sum(1) - 2.0 * zf @ codebook.T   # (N, K)
    idx = d2.argmin(dim=1)
    zq = codebook[idx].view(z.shape)
    return idx.view(z.shape[:-1]), zq
'''),
    code(r'''
torch.manual_seed(0)
z = torch.randn(2, 5, 6, 4, dtype=torch.float64)
cb = torch.randn(16, 4, dtype=torch.float64)
idx, zq = vq_nearest(z, cb)
assert idx.shape == (2, 5, 6) and zq.shape == z.shape and idx.dtype == torch.long
ref = torch.cdist(z.reshape(-1, 4), cb).argmin(1).view(2, 5, 6)
assert same_values(idx, ref)
assert_close(zq, cb[ref])
# codes placed exactly on codebook entries are recovered
perm = torch.randint(0, 16, (1, 3, 3))
idx2, _ = vq_nearest(cb[perm], cb)
assert same_values(idx2, perm)
print("✅ vq_nearest")
'''),
    md(r'''
## 2.2 Straight-through estimator + codebook / commitment loss

**Notation.** $z=\mathrm{enc}_\phi(x)$ (one position), $k=\arg\min_j\|z-e_j\|$, $z_q=e_k$; $\mathrm{sg}[\cdot]$ is stop-gradient (identity in the forward pass, zero Jacobian in the backward pass; `.detach()`).

**The problem.** $z\mapsto z_q$ is piecewise constant (constant inside each Voronoi cell of the codebook), so $\partial z_q/\partial z=0$ almost everywhere: the encoder would receive no gradient from the reconstruction loss.

**Straight-through estimator.** Feed the decoder $\tilde z = z + \mathrm{sg}[z_q - z]$. Forward: $\tilde z = z + z_q - z = z_q$. Backward: $\partial\tilde z/\partial z = I$ and $\partial\tilde z/\partial e_k = 0$ (it sits inside $\mathrm{sg}$). Hence $\nabla_z\mathcal L_{\text{rec}} = \nabla_{\tilde z}\mathcal L_{\text{rec}}\big|_{\tilde z=z_q}$: the decoder's gradient at $z_q$ is copied to $z$ (a first-order approximation that is good when $\|z-z_q\|$ is small; see Q&A 4). Because the codebook receives nothing from this path, it needs its own loss:
$$\mathcal L = \mathcal L_{\text{rec}}(\text{dec}(z + \mathrm{sg}[z_q - z])) + \underbrace{\|\mathrm{sg}[z] - e_k\|^2}_{\text{codebook loss}} + \beta\underbrace{\|z - \mathrm{sg}[e_k]\|^2}_{\text{commitment}}$$

**Gradients of the two extra terms** (summing over positions $i$ with assigned codes $k_i$):
1. codebook: $\nabla_{e_k} = 2\sum_{i:k_i=k}(e_k - z_i)$, zero w.r.t. $z$. Setting it to 0 gives $e_k = \frac{1}{n_k}\sum_{i:k_i=k}z_i$, the cluster mean: gradient descent on this term is a (soft) k-means M-step, while the argmin is the E-step.
2. commitment: $\nabla_{z_i} = 2\beta(z_i - e_{k_i})$, zero w.r.t. the codebook. It pulls the encoder output toward its chosen code.

**Why exactly these stop-gradients.** Without any $\mathrm{sg}$, the two terms would be $(1+\beta)\|z-e_k\|^2$, one term that moves $z$ and $e_k$ toward each other with the *same* weight $1+\beta$. The $\mathrm{sg}$'s split it so the two directions get independent weights: the codebook moves with weight 1 (it should track the data), the encoder with a small weight β (it should be driven mostly by reconstruction, and only gently kept from drifting away from the codebook, which moves slowly).

| Term | Who it updates | Role |
|---|---|---|
| recon (via STE) | encoder + decoder (**not** the codebook) | `z + (zq - z).detach()`: forward value = zq, backward gradient w.r.t. z = identity |
| codebook loss | **only** the codebook | pulls each code toward the encoder outputs assigned to it (the M step of k-means) |
| commitment (β≈0.25) | **only** the encoder | keeps encoder outputs from growing without bound and jumping around between codes |

⚠️ Common mistakes: `zq_st = zq + (z - zq).detach()` (forward value $= z_q + z - z_q = z$, so the decoder sees the **unquantized** $z$, and the backward gradient goes to the codebook entry instead of the encoder); or forgetting the detach so the codebook loss and commitment loss merge into the single $(1+\beta)$ term above (β loses its meaning).

🗣️ *"The argmin has zero gradient, so I use a straight-through estimator: the forward pass uses the quantized vector, but in the backward pass I copy the decoder's gradient straight to the encoder output. The codebook doesn't get gradients from the reconstruction at all — it's trained by the codebook loss, where I stop the gradient on the encoder output, and the commitment loss is the mirror image with the stop-gradient on the code, weighted by beta. Let me verify that with a gradient test."*
'''),
    ex(r'''
def vq_ste(z, codebook, beta=0.25):
    """z: (B, H, W, D) encoder output (requires grad); codebook: (K, D) parameter.
    Return (zq_st, vq_loss, idx):
      zq_st (B, H, W, D): forward value == codebook[idx]; backward: identity to z, nothing to codebook.
      vq_loss scalar = mse(zq, sg[z]) + beta * mse(z, sg[zq])   (mse = mean over all elements)
      idx (B, H, W)."""
    # TODO
    raise NotImplementedError
''', r'''
def vq_ste(z, codebook, beta=0.25):
    """z: (B, H, W, D) encoder output (requires grad); codebook: (K, D) parameter.
    Return (zq_st, vq_loss, idx):
      zq_st (B, H, W, D): forward value == codebook[idx]; backward: identity to z, nothing to codebook.
      vq_loss scalar = mse(zq, sg[z]) + beta * mse(z, sg[zq])   (mse = mean over all elements)
      idx (B, H, W)."""
    idx, zq = vq_nearest(z, codebook)          # zq is differentiable w.r.t. codebook (gather)
    codebook_loss = F.mse_loss(zq, z.detach())
    commit_loss = F.mse_loss(z, zq.detach())
    zq_st = z + (zq - z).detach()
    return zq_st, codebook_loss + beta * commit_loss, idx
'''),
    code(r'''
torch.manual_seed(0)
B, H, W, D, K, beta = 2, 3, 3, 4, 8, 0.25
z0 = torch.randn(B, H, W, D, dtype=torch.float64)
cb0 = torch.randn(K, D, dtype=torch.float64)

# (a) reconstruction path: identity gradient to z, no gradient to codebook
z = z0.clone().requires_grad_(True); cb = cb0.clone().requires_grad_(True)
zq_st, vq_loss, idx = vq_ste(z, cb, beta)
assert_close(zq_st, cb0[idx])
gup = torch.randn_like(z0)
(zq_st * gup).sum().backward()
assert_close(z.grad, gup)
assert cb.grad is None or cb.grad.abs().max() == 0       # nothing flows to the codebook

# (b) vq loss path: codebook grad from codebook loss only, z grad from commitment only
z = z0.clone().requires_grad_(True); cb = cb0.clone().requires_grad_(True)
_, vq_loss, idx = vq_ste(z, cb, beta)
vq_loss.backward()
n = z0.numel()
e = cb0[idx]
diff = (e - z0).reshape(-1, D)
cb_grad_ref = torch.zeros_like(cb0).index_add_(0, idx.reshape(-1), 2.0 * diff / n)
assert_close(cb.grad, cb_grad_ref)
assert_close(z.grad, beta * 2.0 * (z0 - e) / n)
print("✅ vq_ste: STE identity, detach placement verified by gradients")
'''),
    md(r'''
## 2.3 EMA codebook update (VQ-VAE-2 / most open-source implementations)

Instead of a codebook loss, maintain, like online k-means, EMAs of each code's assignment count $N_k$ and of the sum of vectors assigned to it $m_k$. Per batch, $n_k=\#\{i:k_i=k\}$ and $s_k=\sum_{i:k_i=k}z_i\in\mathbb R^D$; decay $\gamma\in[0,1)$:
$$N_k \leftarrow \gamma N_k + (1-\gamma) n_k,\qquad m_k \leftarrow \gamma m_k + (1-\gamma)\,s_k,\qquad e_k = m_k/N_k$$
**Why a ratio of two EMAs, not an EMA of batch means.** $m_k/N_k$ is a count-weighted average of all past assigned vectors (with exponentially decaying weights), exactly the k-means centroid of a sliding window. An EMA of per-batch means would give a batch where code $k$ received 1 vector the same weight as a batch where it received 1000.

**What one update does.** Substitute $m_k = N_k e_k$ (old values) into the new ratio:
$$e_k^{\text{new}} = \frac{\gamma N_k e_k + (1-\gamma)s_k}{N_k^{\text{new}}} = e_k - \frac{(1-\gamma)\,n_k}{N_k^{\text{new}}}\big(e_k - \bar z_k\big),\qquad \bar z_k = s_k/n_k$$
(use $\gamma N_k = N_k^{\text{new}} - (1-\gamma)n_k$). This is a step from $e_k$ toward the batch cluster mean $\bar z_k$, i.e. gradient descent on the codebook loss with an automatic per-code step size $(1-\gamma)n_k/N_k^{\text{new}}$; no optimizer, no learning rate. With $\gamma=0$ it is the exact k-means M-step $e_k=\bar z_k$ (tested below).

**Laplace smoothing** prevents division by zero for a code that has never been used ($N_k\to0$): $\tilde N_k = \frac{N_k + \epsilon}{n + K\epsilon}\,n$ with $n=\sum_j N_j$, then $e_k = m_k / \tilde N_k$. The factor is chosen so that $\sum_k\tilde N_k = n$ (total count unchanged) while every $\tilde N_k\ge \epsilon n/(n+K\epsilon)>0$.
(Only the commitment loss is kept here; the codebook is not an `nn.Parameter` but a buffer, updated under `no_grad`.)

Vectorized: `onehot = F.one_hot(idx, K)` `(N,K)`; `n = onehot.sum(0)`; `sums = onehot.T @ z` `(K,D)`.
'''),
    ex(r'''
def ema_codebook_update(z_flat, idx, ema_count, ema_sum, decay=0.99, eps=1e-5):
    """z_flat: (N, D) encoder outputs; idx: (N,) assigned code ids in [0, K);
    ema_count: (K,), ema_sum: (K, D) running statistics.
    Return (new_codebook (K, D), new_ema_count (K,), new_ema_sum (K, D)) using Laplace-smoothed
    counts as described above. Pure function: do not modify inputs in place."""
    # TODO
    raise NotImplementedError
''', r'''
def ema_codebook_update(z_flat, idx, ema_count, ema_sum, decay=0.99, eps=1e-5):
    """z_flat: (N, D) encoder outputs; idx: (N,) assigned code ids in [0, K);
    ema_count: (K,), ema_sum: (K, D) running statistics.
    Return (new_codebook (K, D), new_ema_count (K,), new_ema_sum (K, D)) using Laplace-smoothed
    counts as described above. Pure function: do not modify inputs in place."""
    K = ema_count.shape[0]
    onehot = F.one_hot(idx, K).to(z_flat.dtype)          # (N, K)
    counts = onehot.sum(0)                                # (K,)
    sums = onehot.T @ z_flat                              # (K, D)
    new_count = decay * ema_count + (1 - decay) * counts
    new_sum = decay * ema_sum + (1 - decay) * sums
    n = new_count.sum()
    smoothed = (new_count + eps) / (n + K * eps) * n
    return new_sum / smoothed[:, None], new_count, new_sum
'''),
    code(r'''
torch.manual_seed(0)
N, D, K = 50, 3, 6
zf = torch.randn(N, D, dtype=torch.float64)
idx = torch.randint(0, K - 1, (N,))                      # code K-1 never used
cnt0 = torch.rand(K, dtype=torch.float64) * 5
sum0 = torch.randn(K, D, dtype=torch.float64)
cnt0_saved, sum0_saved = cnt0.clone(), sum0.clone()
cb, cnt, sm = ema_codebook_update(zf, idx, cnt0, sum0, decay=0.9, eps=1e-5)

# manual loop reference
cnt_ref, sum_ref = cnt0.clone(), sum0.clone()
for k in range(K):
    members = [zf[i] for i in range(N) if idx[i] == k]
    nk = float(len(members))
    sk = torch.stack(members).sum(0) if members else torch.zeros(D, dtype=torch.float64)
    cnt_ref[k] = 0.9 * cnt0[k] + 0.1 * nk
    sum_ref[k] = 0.9 * sum0[k] + 0.1 * sk
tot = cnt_ref.sum()
cb_ref = torch.stack([sum_ref[k] / ((cnt_ref[k] + 1e-5) / (tot + K * 1e-5) * tot) for k in range(K)])
assert_close(cnt, cnt_ref); assert_close(sm, sum_ref); assert_close(cb, cb_ref)
assert same_values(cnt0, cnt0_saved) and same_values(sum0, sum0_saved)   # inputs untouched (pure)

# decay=0, all codes used -> codebook == cluster means (k-means M-step)
idx_all = torch.arange(N) % K
cb0_, _, _ = ema_codebook_update(zf, idx_all, torch.zeros(K, dtype=torch.float64), torch.zeros(K, D, dtype=torch.float64), decay=0.0, eps=1e-12)
means = torch.stack([zf[idx_all == k].mean(0) for k in range(K)])
assert_close(cb0_, means)
print("✅ ema_codebook_update matches manual computation")
'''),
    md(r'''
## 2.4 Codebook usage: perplexity + dead-code restart

- **Perplexity** $=\exp(H(p))$ with $H(p)=-\sum_k p_k\log p_k$ (convention $0\log0=0$), where $p_k$ = the usage frequency of code $k$ within a batch. Since $0\le H\le\log K$ (maximum at the uniform distribution), $1\le\text{perplexity}\le K$: uniform usage → $K$; using only one code → 1. It reads as "the effective number of codes in use": using $m$ codes equally often gives exactly $m$ (e.g. `[0,0,1,1]` → $H=\log2$ → 2). Monitoring it during training is the most direct signal of codebook collapse.
- **Dead-code restart** (Jukebox / many VQGAN implementations): re-initialize codes whose EMA count falls below a threshold with **random encoder outputs from the current batch** (often adding a bit of noise, and resetting its EMA statistics at the same time).
- Other remedies: lower the codebook dimension + L2 normalize (ViT-VQGAN's factorized / cosine lookup), k-means initialization, a lower codebook lr, **FSQ** (no codebook at all).
'''),
    ex(r'''
def codebook_perplexity(idx, K):
    """idx: any shape long tensor of code ids in [0, K). Return exp(entropy of usage frequencies)
    as a 0-dim float tensor (0 log 0 = 0)."""
    # TODO
    raise NotImplementedError

def restart_dead_codes(codebook, usage, z_flat, threshold=1.0, generator=None):
    """codebook: (K, D); usage: (K,) (e.g. EMA counts); z_flat: (N, D) recent encoder outputs.
    Codes with usage < threshold are replaced by randomly chosen rows of z_flat (randint with generator).
    Return (new_codebook (K, D) - a new tensor, dead_mask (K,) bool)."""
    # TODO
    raise NotImplementedError
''', r'''
def codebook_perplexity(idx, K):
    """idx: any shape long tensor of code ids in [0, K). Return exp(entropy of usage frequencies)
    as a 0-dim float tensor (0 log 0 = 0)."""
    counts = torch.bincount(idx.reshape(-1), minlength=K).double()
    p = counts / counts.sum()
    ent = -(p * torch.where(p > 0, p.log(), torch.zeros_like(p))).sum()
    return ent.exp()

def restart_dead_codes(codebook, usage, z_flat, threshold=1.0, generator=None):
    """codebook: (K, D); usage: (K,) (e.g. EMA counts); z_flat: (N, D) recent encoder outputs.
    Codes with usage < threshold are replaced by randomly chosen rows of z_flat (randint with generator).
    Return (new_codebook (K, D) - a new tensor, dead_mask (K,) bool)."""
    dead = usage < threshold
    new = codebook.detach().clone()
    n_dead = int(dead.sum())
    if n_dead > 0:
        ridx = torch.randint(0, z_flat.shape[0], (n_dead,), generator=generator)
        new[dead] = z_flat[ridx].detach().to(new.dtype)
    return new, dead
'''),
    code(r'''
K = 8
assert abs(float(codebook_perplexity(torch.arange(K).repeat(10), K)) - K) < 1e-9
assert abs(float(codebook_perplexity(torch.full((5, 5), 3), K)) - 1.0) < 1e-9
pp = float(codebook_perplexity(torch.tensor([0, 0, 1, 1]), K))
assert abs(pp - 2.0) < 1e-9

torch.manual_seed(0)
cb = torch.randn(K, 4, dtype=torch.float64)
usage = torch.tensor([5.0, 0.1, 3.0, 0.0, 2.0, 0.5, 9.0, 1.5], dtype=torch.float64)
zf = torch.randn(100, 4, dtype=torch.float64) + 10.0
new_cb, dead = restart_dead_codes(cb, usage, zf, threshold=1.0, generator=torch.Generator().manual_seed(0))
assert dead.tolist() == [False, True, False, True, False, True, False, False]
assert_close(new_cb[~dead], cb[~dead])                  # alive codes untouched
assert torch.cdist(new_cb[dead], zf).min(1).values.max() < 1e-12      # each restarted code is an encoder output
assert not same_values(new_cb, cb)
print("✅ codebook_perplexity / restart_dead_codes")
'''),
    md(r'''
## 2.5 FSQ (Finite Scalar Quantization, Mentzer et al. 2023): a modern alternative

Bound each dimension of $z\in\mathbb R^d$ and then **round it directly** to $L_i$ integer levels: the implicit codebook size is $\prod_i L_i$ (e.g. `[8,5,5,5]` = 1000), with no codebook parameters, no commitment / codebook loss, no collapse, and utilization close to 100%. Adopted by video tokenizers such as the Cosmos tokenizer.

The odd-$L$ version (even $L$ needs a half-step offset, omitted here): $\hat z = \mathrm{round\_ste}(\tanh(z)\cdot h)/h$, $h=(L-1)/2$. Since $\tanh(z)\cdot h\in(-h,h)$, rounding gives one of the $L$ integers $\{-h,\dots,h\}$, and dividing by $h$ puts $\hat z$ on an evenly spaced grid in $[-1,1]$ (e.g. $L=5$: $\{-1,-\tfrac12,0,\tfrac12,1\}$).
`round_ste(x) = x + (x.round() - x).detach()` treats rounding as the identity in the backward pass (the same STE as in 2.2), so by the chain rule $\partial\hat z/\partial z = \frac1h\cdot1\cdot h(1-\tanh^2 z) = 1-\tanh^2 z$.
index: encode each dimension's digit $q_i + h_i \in [0, L_i)$ as a single integer in mixed radix, to be used as the token by an AR transformer.
'''),
    ex(r'''
def fsq_quantize(z, levels):
    """z: (..., d) real; levels: list of d ODD ints.
    zq = round_ste(tanh(z) * h) / h with h = (L-1)/2 per dim  -> values in [-1, 1], (..., d).
    idx: (...,) long, mixed-radix code: sum_i digit_i * prod_{j<i} L_j, digit_i = round(tanh(z_i)*h_i) + h_i.
    Return (zq, idx). Gradient of zq w.r.t. z must be (1 - tanh(z)^2) elementwise."""
    # TODO
    raise NotImplementedError
''', r'''
def fsq_quantize(z, levels):
    """z: (..., d) real; levels: list of d ODD ints.
    zq = round_ste(tanh(z) * h) / h with h = (L-1)/2 per dim  -> values in [-1, 1], (..., d).
    idx: (...,) long, mixed-radix code: sum_i digit_i * prod_{j<i} L_j, digit_i = round(tanh(z_i)*h_i) + h_i.
    Return (zq, idx). Gradient of zq w.r.t. z must be (1 - tanh(z)^2) elementwise."""
    L = torch.tensor(levels, dtype=z.dtype, device=z.device)
    half = (L - 1) / 2
    zb = torch.tanh(z) * half
    q = zb + (zb.round() - zb).detach()                    # round with straight-through
    digits = (q.detach() + half).round().long()
    basis = torch.cumprod(torch.tensor([1] + list(levels[:-1]), device=z.device), 0)
    idx = (digits * basis).sum(-1)
    return q / half, idx
'''),
    code(r'''
torch.manual_seed(0)
levels = [5, 5, 3]
z = (torch.randn(4000, 3, dtype=torch.float64) * 2).requires_grad_(True)
zq, idx = fsq_quantize(z, levels)
assert zq.shape == z.shape and idx.shape == (4000,)
half = torch.tensor([2.0, 2.0, 1.0], dtype=torch.float64)
assert_close(zq * half, (zq * half).round())             # on the integer grid
assert zq.abs().max() <= 1.0
assert idx.min() >= 0 and idx.max() < 75 and idx.unique().numel() == 75   # all 5*5*3 codes reachable
zq.sum().backward()
assert_close(z.grad, 1 - torch.tanh(z.detach()) ** 2)       # STE through round
# index is a bijection of the digits: decode and compare
d0, d1, d2 = idx % 5, (idx // 5) % 5, idx // 25
assert_close(torch.stack([d0, d1, d2], -1).double() - half, (zq * half).detach())
print("✅ fsq_quantize (grid values, mixed-radix index, STE gradient)")
'''),

    # ------------------------------------------------------------------ GAN
    md(r'''
# Part 3 · GAN losses

### Interview rhythm (staging)
> **Interviewer:** "Given discriminator logits on real and fake batches, write the D and G losses."
>
> **Follow-up 1:** "Why does everyone use the 'non-saturating' generator loss? Show me numerically."
>
> **Follow-up 2:** "Implement the WGAN-GP gradient penalty. What does `create_graph=True` do, and how would you test it?"
>
> **Follow-up 3:** "StyleGAN uses R1 instead — what's the difference? And how does spectral norm enforce Lipschitz-ness?"

## 3.1 Minimax vs non-saturating vs hinge (all written with logits $l$, numerically stable)

$D(x)=\sigma(l)$; use $-\log\sigma(l) = \mathrm{softplus}(-l)$, $-\log(1-\sigma(l)) = \mathrm{softplus}(l)$:

| loss | formula (to minimize) |
|---|---|
| D (BCE) | $\mathrm{softplus}(-l_r) + \mathrm{softplus}(l_f)$ |
| G minimax | $\log(1-D(G(z))) = -\mathrm{softplus}(l_f)$ |
| G non-saturating | $-\log D(G(z)) = \mathrm{softplus}(-l_f)$ |
| D hinge | $\mathrm{ReLU}(1-l_r) + \mathrm{ReLU}(1+l_f)$ |
| G hinge | $-l_f$ |

**Notation.** $l_r=l(x)$, $x\sim p_{\text{data}}$, and $l_f=l(G(z))$, $z\sim p(z)$, are discriminator logits; $D=\sigma(l)$ is the probability "real"; $p_g$ is the distribution of $G(z)$. Losses are batch means.

**Where the losses come from.** The original game is $\min_G\max_D V$, $V=\mathbb E_{p_{\text{data}}}[\log D(x)]+\mathbb E_{p_g}[\log(1-D(x))]$.
1. *Optimal D.* For fixed $G$, maximize pointwise $a\log D+b\log(1-D)$ with $a=p_{\text{data}}(x)$, $b=p_g(x)$: derivative $a/D-b/(1-D)=0$ gives $D^*(x)=\frac{p_{\text{data}}(x)}{p_{\text{data}}(x)+p_g(x)}$. The `d_bce` loss is exactly $-V$, so minimizing it trains D toward $D^*$.
2. *What G then minimizes.* Plugging $D^*$ in: $V(G,D^*) = 2\,\mathrm{JSD}(p_{\text{data}}\|p_g) - \log4$, minimized iff $p_g=p_{\text{data}}$ (where $D^*\equiv\tfrac12$).
3. *Non-saturating G.* Goodfellow et al. replace $\min\log(1-D(G(z)))$ by $\min -\log D(G(z))$. Both are decreasing functions of $D(G(z))$, so they push $l_f$ in the same direction and share the stationary point $p_g=p_{\text{data}}$; but they are different objectives (with D held at $D^*$, the expected non-saturating G gradient equals the gradient of $\mathrm{KL}(p_g\|p_{\text{data}})-2\,\mathrm{JSD}$, Arjovsky & Bottou 2017), and they differ greatly in gradient magnitude:

**Saturation, derived.** Using $\frac{d}{dl}\mathrm{softplus}(l)=\sigma(l)$:
$$\frac{\partial}{\partial l_f}\big[-\mathrm{softplus}(l_f)\big] = -\sigma(l_f),\qquad \frac{\partial}{\partial l_f}\big[\mathrm{softplus}(-l_f)\big] = -\sigma(-l_f) = -(1-\sigma(l_f))$$
Early in training D easily recognizes fakes, $l_f\ll0$, so $\sigma(l_f)\approx e^{l_f}$. At $l_f=-10$: minimax gives $-4.5\times10^{-5}$ (vanishing gradient), non-saturating gives $-0.99995$. The gradient that reaches G is this factor times $\partial l_f/\partial\theta_G$, so the minimax G learns almost nothing exactly when it is worst. Near the end ($l_f\approx0$) both factors are $\approx-\tfrac12$. (Both are negative: descending them increases $l_f$, i.e. makes fakes look more real.)

**Hinge.** D is penalized only for real logits below $+1$ and fake logits above $-1$ (a margin, like an SVM), so once a sample is classified with margin it contributes zero gradient to D; G simply maximizes the critic's score $l_f$.
'''),
    ex(r'''
def gan_losses(d_real, d_fake):
    """d_real: (B,) D logits on real; d_fake: (B,) D logits on fake. All losses are batch means (scalars).
    Return dict with keys: 'd_bce', 'g_minimax', 'g_nonsat', 'd_hinge', 'g_hinge' (see table)."""
    # TODO
    raise NotImplementedError
''', r'''
def gan_losses(d_real, d_fake):
    """d_real: (B,) D logits on real; d_fake: (B,) D logits on fake. All losses are batch means (scalars).
    Return dict with keys: 'd_bce', 'g_minimax', 'g_nonsat', 'd_hinge', 'g_hinge' (see table)."""
    return {
        "d_bce": F.softplus(-d_real).mean() + F.softplus(d_fake).mean(),
        "g_minimax": -F.softplus(d_fake).mean(),
        "g_nonsat": F.softplus(-d_fake).mean(),
        "d_hinge": F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean(),
        "g_hinge": -d_fake.mean(),
    }
'''),
    code(r'''
torch.manual_seed(0)
lr_, lf_ = torch.randn(16, dtype=torch.float64), torch.randn(16, dtype=torch.float64)
L = gan_losses(lr_, lf_)
bce = F.binary_cross_entropy_with_logits
assert_close(L["d_bce"], bce(lr_, torch.ones_like(lr_)) + bce(lf_, torch.zeros_like(lf_)))
assert_close(L["g_minimax"], torch.log(1 - torch.sigmoid(lf_)).mean())
assert_close(L["g_nonsat"], bce(lf_, torch.ones_like(lf_)))
Lh = gan_losses(torch.tensor([2.0, 0.5]), torch.tensor([-3.0, 0.0]))
assert abs(float(Lh["d_hinge"]) - (0.25 + 0.5)) < 1e-6 and abs(float(Lh["g_hinge"]) - 1.5) < 1e-6
# no overflow for extreme logits
assert math.isfinite(float(gan_losses(torch.tensor([1e4]), torch.tensor([-1e4]))["g_nonsat"]))

# saturation demo: D is confident the fake is fake (logit -10)
lf = torch.tensor([-10.0], dtype=torch.float64, requires_grad=True)
g_mm, = torch.autograd.grad(gan_losses(torch.zeros(1, dtype=torch.float64), lf)["g_minimax"], lf)
g_ns, = torch.autograd.grad(gan_losses(torch.zeros(1, dtype=torch.float64), lf)["g_nonsat"], lf)
print(f"dL/dlogit at l_f=-10: minimax {g_mm.item():.2e}   non-saturating {g_ns.item():.4f}")
assert abs(g_mm.item()) < 1e-4 and abs(g_ns.item()) > 0.99
print("✅ gan_losses (+ saturation shown numerically)")
'''),
    md(r'''
## 3.2 WGAN-GP gradient penalty

**Why a Lipschitz critic.** WGAN minimizes the Wasserstein-1 distance $W_1(p_r,p_g)=\inf_{\pi}\mathbb E_{(x,y)\sim\pi}\|x-y\|$ (inf over couplings $\pi$ with marginals $p_r,p_g$). The Kantorovich–Rubinstein duality turns it into an optimization over functions:
$$W_1(p_r,p_g)=\sup_{\|f\|_L\le1}\ \mathbb E_{p_r}[f(x)]-\mathbb E_{p_g}[f(x)]$$
where $\|f\|_L\le1$ means $|f(x)-f(y)|\le\|x-y\|$ for all $x,y$. The critic $D$ plays the role of $f$ (critic loss $\mathbb E_{p_g}[D]-\mathbb E_{p_r}[D]$, G loss $-\mathbb E_{p_g}[D]$), so the constraint must be enforced somehow; without it the sup is $+\infty$ (scale $D$ up). For a differentiable $f$, 1-Lipschitz $\iff\|\nabla f(x)\|_2\le1$ everywhere (mean value theorem in one direction, directional derivative in the other).

**Why penalize on interpolates.** Enforcing $\|\nabla D\|\le1$ on all of $\mathbb R^{CHW}$ is impossible to check. Gulrajani et al. (Prop. 1) show that the optimal critic $f^*$ has $\|\nabla f^*\|=1$ almost surely at points $x_t=tx+(1-t)y$ on segments between pairs $(x,y)$ of the optimal coupling, with the gradient pointing along the segment: intuitively, $f^*$ rises at the maximal allowed rate along each transport path. That is where the constraint is active, so that is where it is enforced (two-sided, toward 1, as a soft penalty). Sampling a real and a fake *independently* and a uniform $\alpha$ is a cheap heuristic stand-in for the optimal coupling; it covers the region between the two distributions, which is where G's samples move. GP penalizes at random interpolation points $\hat x = \alpha x_r + (1-\alpha)x_f$, $\alpha\sim\mathcal U[0,1]$:
$$\lambda\,\mathbb E_{\hat x}\big[(\|\nabla_{\hat x} D(\hat x)\|_2 - 1)^2\big],\qquad\lambda=10\text{ in the paper}$$
Implementation notes:
- the shape of $\alpha$ is `(B, 1, 1, 1)` (**one per sample**, broadcast to all pixels), not `(B, C, H, W)`;
- `x_hat` needs `requires_grad_(True)`; real / fake are `detach()`ed first (GP is only used to update D);
- `torch.autograd.grad(D(x_hat).sum(), x_hat, create_graph=True)`: `create_graph=True` puts this gradient itself in the computation graph so that the penalty can backpropagate to D's parameters (second-order derivative / double backprop); `.sum()` is used because samples are independent: $\partial\big(\sum_j D(\hat x_j)\big)/\partial\hat x_i = \partial D(\hat x_i)/\partial\hat x_i$, since $D(\hat x_j)$ does not depend on $\hat x_i$ for $j\ne i$, so one backward pass yields every per-sample input gradient at once;
- compute the norm per sample over `flatten(1)`; add a small eps to avoid a NaN gradient from the sqrt when $\|g\|=0$.
- ⚠️ Cannot be used with BatchNorm (it couples samples, so each sample's gradient is no longer independent); the WGAN-GP critic uses LayerNorm / no norm.

**Test design**: a linear critic $D(x)=w^\top x+b$ has gradient $w$ everywhere → penalty $=(\|w\|-1)^2$, which is 0 when $\|w\|=1$, and its gradient w.r.t. $w$ is (chain rule, $\nabla_w\|w\|=w/\|w\|$) $2(\|w\|-1)\,w/\|w\|$; w.r.t. $b$ it is 0 because $b$ does not appear in $\nabla_x D$. Worked number: $\|w\|=3$ → penalty $4$, gradient $4\,w/\|w\|$ (norm 4).
'''),
    ex(r'''
def gradient_penalty(critic, real, fake, alpha=None):
    """critic: module mapping (B, ...) -> (B,) or (B, 1). real, fake: (B, ...).
    alpha: optional (B, 1, ..., 1) interpolation weights (uniform random if None).
    Return scalar mean over batch of (||grad_x critic(x_hat)||_2 - 1)^2; must be differentiable
    w.r.t. critic parameters (double backprop)."""
    # TODO
    raise NotImplementedError
''', r'''
def gradient_penalty(critic, real, fake, alpha=None):
    """critic: module mapping (B, ...) -> (B,) or (B, 1). real, fake: (B, ...).
    alpha: optional (B, 1, ..., 1) interpolation weights (uniform random if None).
    Return scalar mean over batch of (||grad_x critic(x_hat)||_2 - 1)^2; must be differentiable
    w.r.t. critic parameters (double backprop)."""
    B = real.shape[0]
    if alpha is None:
        alpha = torch.rand(B, *([1] * (real.dim() - 1)), dtype=real.dtype, device=real.device)
    x_hat = (alpha * real.detach() + (1 - alpha) * fake.detach()).requires_grad_(True)
    out = critic(x_hat)
    grad, = torch.autograd.grad(out.sum(), x_hat, create_graph=True)
    norm = torch.sqrt(grad.flatten(1).pow(2).sum(1) + 1e-12)
    return (norm - 1).pow(2).mean()
'''),
    code(r'''
torch.manual_seed(0)
critic = nn.Sequential(nn.Flatten(), nn.Linear(3 * 4 * 4, 1)).double()
real = torch.randn(8, 3, 4, 4, dtype=torch.float64)
fake = torch.randn(8, 3, 4, 4, dtype=torch.float64)
w = critic[1].weight
for target_norm in [1.0, 3.0]:
    with torch.no_grad():
        w.copy_(w / w.norm() * target_norm)
    critic.zero_grad()
    gp = gradient_penalty(critic, real, fake)
    gp.backward()
    assert abs(float(torch.as_tensor(gp).detach()) - (target_norm - 1) ** 2) < 1e-6
    ref_grad = 2 * (target_norm - 1) * w.detach() / w.detach().norm()
    assert_close(w.grad, ref_grad)                 # gradient flows into D params
    print(f"||w||={target_norm}: GP={float(torch.as_tensor(gp).detach()):.6f}")
bg = critic[1].bias.grad                                             # bias does not affect grad_x
assert bg is None or bg.abs().max() == 0
# nonlinear critic: penalty differentiable, non-trivial grads
mlp = nn.Sequential(nn.Flatten(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 1)).double()
gp = gradient_penalty(mlp, real, fake)
gp.backward()
for p in (mlp[1].weight, mlp[1].bias, mlp[3].weight):           # last bias never affects grad_x
    assert p.grad is not None and p.grad.abs().sum() > 0
print("✅ gradient_penalty (create_graph=True, analytic linear-critic check)")
'''),
    md(r'''
## 3.3 R1 penalty (Mescheder et al. 2018, StyleGAN family)

$$R_1 = \frac{\gamma}{2}\,\mathbb E_{x\sim p_{\text{data}}}\big[\|\nabla_x D(x)\|^2\big]$$
Difference from GP: it applies only on **real data** and pushes the gradient **toward 0** (rather than 1). Intuition: at equilibrium ($p_g=p_{\text{data}}$) D should be flat on the data, so that G is not pushed back and forth when it approaches the data.

**Why it helps: the Dirac-GAN example** (Mescheder et al.). Data $p_{\text{data}}=\delta_0$, generator $p_g=\delta_\theta$ (one parameter), linear discriminator $D_\psi(x)=\psi x$. The objective is $L(\theta,\psi)=f(\psi\theta)+f(0)$ for a GAN-loss shape $f$ with $f'(0)\ne0$; D ascends, G descends:
$$\dot\theta=-\partial_\theta L=-\psi f'(\psi\theta),\qquad \dot\psi=+\partial_\psi L=\theta f'(\psi\theta)$$
The equilibrium is $(\theta,\psi)=(0,0)$. The Jacobian there is $\begin{pmatrix}0&-f'(0)\\ f'(0)&0\end{pmatrix}$ with eigenvalues $\pm i f'(0)$: purely imaginary, so the continuous dynamics circle forever and simultaneous gradient steps $(I+\eta J)$ have $|1\pm i\eta f'(0)|>1$, i.e. they spiral **outward**. R1 on real data ($x=0$) penalizes $\|\nabla_x D\|^2=\psi^2$, so D ascends $L-\tfrac\gamma2\psi^2$ and $\dot\psi$ gains $-\gamma\psi$. The Jacobian becomes $\begin{pmatrix}0&-f'(0)\\ f'(0)&-\gamma\end{pmatrix}$: trace $-\gamma<0$, determinant $f'(0)^2>0$, so both eigenvalues have negative real part ($-\tfrac\gamma2\pm\sqrt{\gamma^2/4-f'(0)^2}$) and the equilibrium becomes locally attracting (for small enough step size).

StyleGAN2 uses **lazy regularization**: compute it once every 16 steps and multiply by 16 to compensate, so the expected regularization strength per step is unchanged while the double-backprop cost drops 16×.

Test: $D(x) = \tfrac{c}{2}\|x\|^2$ → $\nabla_x D = c\,x$ → $R_1 = \tfrac{\gamma}{2}c^2\,\mathbb E\|x\|^2$, $\partial R_1/\partial c = \gamma c\,\mathbb E\|x\|^2$.
'''),
    ex(r'''
def r1_penalty(critic, real, gamma=10.0):
    """critic: (B, ...) -> (B,) or (B, 1); real: (B, ...).
    Return scalar gamma/2 * mean_b ||grad_x critic(real_b)||^2, differentiable w.r.t. critic params."""
    # TODO
    raise NotImplementedError
''', r'''
def r1_penalty(critic, real, gamma=10.0):
    """critic: (B, ...) -> (B,) or (B, 1); real: (B, ...).
    Return scalar gamma/2 * mean_b ||grad_x critic(real_b)||^2, differentiable w.r.t. critic params."""
    x = real.detach().requires_grad_(True)
    out = critic(x)
    grad, = torch.autograd.grad(out.sum(), x, create_graph=True)
    return 0.5 * gamma * grad.flatten(1).pow(2).sum(1).mean()
'''),
    code(r'''
class QuadCritic(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(c, dtype=torch.float64))
    def forward(self, x):
        return 0.5 * self.c * x.flatten(1).pow(2).sum(1)

torch.manual_seed(0)
x = torch.randn(10, 2, 3, dtype=torch.float64)
qc = QuadCritic(1.5)
r1 = r1_penalty(qc, x, gamma=4.0)
r1.backward()
msq = x.flatten(1).pow(2).sum(1).mean()
assert_close(r1, 0.5 * 4.0 * 1.5**2 * msq)
assert_close(qc.c.grad, 4.0 * 1.5 * msq)
assert x.grad is None                                               # real data itself untouched
print("✅ r1_penalty")
'''),
    md(r'''
## 3.4 Spectral norm via power iteration (Miyato et al. 2018)

**Notation.** $W\in\mathbb R^{m\times n}$ with SVD $W=\sum_{i}\sigma_i u_i v_i^\top$, $\sigma_1\ge\sigma_2\ge\dots\ge0$; the spectral norm is $\sigma(W)=\sigma_1=\max_{\|x\|=1}\|Wx\|_2$.

**Why divide by $\sigma_1$.** The map $x\mapsto Wx+b$ has Lipschitz constant exactly $\sigma_1$ in the $L_2$ norm ($\|W(x-y)\|\le\sigma_1\|x-y\|$, with equality for $x-y\propto v_1$). Lipschitz constants multiply under composition, $\mathrm{Lip}(f\circ g)\le\mathrm{Lip}(f)\,\mathrm{Lip}(g)$, and ReLU / LeakyReLU(slope≤1) are 1-Lipschitz, so with every $W_l$ replaced by $W_l/\sigma(W_l)$ the whole network is ≤1-Lipschitz (an upper bound, often loose).

**Power iteration:** $v \leftarrow \frac{W^\top u}{\|W^\top u\|},\; u \leftarrow \frac{Wv}{\|Wv\|}$, $\sigma \approx u^\top W v$.

**Convergence (derivation).** One iteration maps $v_{\text{old}}\mapsto v\propto W^\top W v_{\text{old}}$ (because $u\propto Wv_{\text{old}}$). Write $v_0=\sum_i c_iv_i$; then after $k$ iterations $v_k\propto\sum_i c_i\sigma_i^{2k}v_i$. If $c_1\ne0$ and $\sigma_1>\sigma_2$, the angle $\theta_k$ between $v_k$ and $v_1$ satisfies
$$\tan\theta_k=\frac{\big(\sum_{i\ge2}c_i^2\sigma_i^{4k}\big)^{1/2}}{|c_1|\sigma_1^{2k}}\le\tan\theta_0\Big(\frac{\sigma_2}{\sigma_1}\Big)^{2k}$$
i.e. linear convergence with rate $(\sigma_2/\sigma_1)^2$ per iteration. The estimate $u^\top Wv=\|Wv\|$ (since $u=Wv/\|Wv\|$) is always $\le\sigma_1$, and writing $v=\cos\theta\,v_1+\sin\theta\,w$ ($w\perp v_1$, unit) gives $\|Wv\|^2=\cos^2\theta\,\sigma_1^2+\sin^2\theta\,\|Ww\|^2$, so $\sigma_1^2-\|Wv\|^2\le\sin^2\theta\,\sigma_1^2$: the error of $\sigma$ is quadratic in the vector error, $O\big((\sigma_2/\sigma_1)^{4k}\big)$. A random $v_0$ has $c_1\ne0$ with probability 1. The cell after the tests prints this rate on a matrix with $\sigma_2/\sigma_1=0.6$.

- During training do only **1** iteration per step, and persist $u$ as a buffer (warm start): $W$ changes only slightly per step, so the stored $u$ is already close to $u_1$, and the iterations accumulate across steps;
- $u, v$ are not differentiated (`no_grad`), while $\sigma = u^\top W v$ is differentiated w.r.t. W → $\partial(u^\top Wv)/\partial W = u v^\top$. This equals the true gradient of $\sigma_1$ at convergence, because first-order SVD perturbation gives $d\sigma_1=u_1^\top(dW)\,v_1$ when $\sigma_1$ is simple;
- A conv weight `(out, in, kh, kw)` is reshaped to `(out, in*kh*kw)`. ⚠️ This is only the spectral norm of the reshaped matrix, **not** the true Lipschitz constant of the convolution operator. Derivation of the gap (stride 1, zero padding): the conv output is $y=\sum_{o=1}^{k_hk_w}W_o S_o x$, where $S_o$ shifts the input by kernel offset $o$ ($\|S_ox\|\le\|x\|$) and $W_o\in\mathbb R^{\text{out}\times\text{in}}$ is the kernel slice. Stacking, $y=[W_1\cdots W_{k_hk_w}]\,[S_1x;\dots;S_{k_hk_w}x]$, the block matrix is a column permutation of the reshaped weight (same $\sigma_1$), and the stacked vector has norm $\le\sqrt{k_hk_w}\,\|x\|$. Hence $\|\mathrm{conv}\|\le\sqrt{k_hk_w}\;\sigma(W_{\text{reshaped}})$: up to a factor 3 for a 3×3 kernel.
'''),
    ex(r'''
def spectral_norm_power_iteration(W, n_iters=1, u=None, eps=1e-12):
    """W: (out, ...) weight (reshaped to (out, -1)). u: optional (out,) init (random normalized if None).
    Run n_iters power iterations WITHOUT gradient, then sigma = u^T W v WITH gradient w.r.t. W.
    Return (sigma 0-dim, u (out,), v (in_flat,))."""
    # TODO
    raise NotImplementedError
''', r'''
def spectral_norm_power_iteration(W, n_iters=1, u=None, eps=1e-12):
    """W: (out, ...) weight (reshaped to (out, -1)). u: optional (out,) init (random normalized if None).
    Run n_iters power iterations WITHOUT gradient, then sigma = u^T W v WITH gradient w.r.t. W.
    Return (sigma 0-dim, u (out,), v (in_flat,))."""
    Wm = W.reshape(W.shape[0], -1)
    if u is None:
        u = F.normalize(torch.randn(Wm.shape[0], dtype=W.dtype, device=W.device), dim=0, eps=eps)
    with torch.no_grad():
        for _ in range(n_iters):
            v = F.normalize(Wm.T @ u, dim=0, eps=eps)
            u = F.normalize(Wm @ v, dim=0, eps=eps)
    sigma = u @ Wm @ v
    return sigma, u, v
'''),
    code(r'''
from torch.nn.utils.parametrizations import spectral_norm
torch.manual_seed(0)
# known spectrum: U diag(s) V^T
U, _ = torch.linalg.qr(torch.randn(20, 20, dtype=torch.float64))
V, _ = torch.linalg.qr(torch.randn(30, 30, dtype=torch.float64))
s = torch.linspace(5, 0.1, 20, dtype=torch.float64); s[1] = 3.0
Wk = (U[:, :20] * s) @ V[:, :20].T
sigma, u, v = spectral_norm_power_iteration(Wk, n_iters=50)
assert abs(float(sigma) - 5.0) < 1e-8

# random matrix vs torch.linalg.matrix_norm(ord=2); gradient = u v^T
W = torch.randn(20, 30, dtype=torch.float64, requires_grad=True)
sigma, u, v = spectral_norm_power_iteration(W, n_iters=500)
true = torch.linalg.matrix_norm(W.detach(), ord=2)
assert abs(float(torch.as_tensor(sigma).detach()) - true.item()) / true.item() < 1e-6
sigma.backward()
assert_close(W.grad, torch.outer(u, v))
assert abs(torch.linalg.matrix_norm(W.detach() / sigma.detach(), ord=2).item() - 1.0) < 1e-6

# conv weight: reshape (out, in*kh*kw)
Wc = torch.randn(8, 3, 3, 3, dtype=torch.float64)
sc, _, _ = spectral_norm_power_iteration(Wc, n_iters=300)
assert abs(float(sc) - torch.linalg.matrix_norm(Wc.reshape(8, -1), ord=2).item()) < 1e-6

# PyTorch parametrization: after enough train-mode forwards (1 iteration each), ||W_sn||_2 ~ 1
lin = spectral_norm(nn.Linear(30, 20).double())
xin = torch.randn(4, 30, dtype=torch.float64)
for _ in range(200):
    lin(xin)
W_orig = lin.parametrizations.weight.original.detach()
ours, _, _ = spectral_norm_power_iteration(W_orig, n_iters=500)
assert_close(lin.weight.detach(), W_orig / ours, atol=1e-6, rtol=1e-5)
print(f"||W_sn||_2 = {torch.linalg.matrix_norm(lin.weight.detach(), ord=2).item():.6f}")
print("✅ spectral_norm_power_iteration (vs matrix_norm and nn.utils.parametrizations.spectral_norm)")
'''),
    code(r'''
# convergence rate of power iteration: sigma_2 / sigma_1 = 0.6 -> sigma error shrinks ~ 0.6^4 = 0.13 per iteration
torch.manual_seed(1)
U6, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
V6, _ = torch.linalg.qr(torch.randn(8, 8, dtype=torch.float64))
s6 = torch.tensor([5.0, 3.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1], dtype=torch.float64)
W6 = (U6 * s6) @ V6.T
u0 = F.normalize(torch.randn(8, dtype=torch.float64), dim=0)
errs = [5.0 - float(spectral_norm_power_iteration(W6, n_iters=k, u=u0)[0]) for k in range(1, 7)]
print("sigma_1 - estimate:", ["%.2e" % e for e in errs])
print("ratios:", [round(errs[i + 1] / errs[i], 3) for i in range(4)], " theory ~", round(0.6 ** 4, 3))
assert all(e >= -1e-12 for e in errs)                       # never overestimates
assert all(errs[i + 1] < 0.3 * errs[i] for i in range(4))
'''),

    # ------------------------------------------------------------------ FID
    md(r'''
# Part 4 · Evaluation metrics: FID / IS / KID

### Interview rhythm (staging)
> **Interviewer:** "Given two sets of Inception features, compute FID."
>
> **Follow-up 1:** "`scipy.linalg.sqrtm` returned a complex matrix / NaNs. Why, and what do you do?"
>
> **Follow-up 2:** "Can you do it in pure torch on GPU, without a general matrix square root?"
>
> **Follow-up 3:** "We only have 500 generated videos. Is FID still meaningful?" → bias, KID.

## 4.1 Fréchet distance between Gaussians

**Notation.** Features (e.g. 2048-d Inception pool features) of real and generated images are modeled as $\mathcal N(\mu_1,\Sigma_1)$ and $\mathcal N(\mu_2,\Sigma_2)$, $\mu_i\in\mathbb R^d$, $\Sigma_i\in\mathbb R^{d\times d}$ symmetric PSD.
$$d^2 = \|\mu_1-\mu_2\|^2 + \mathrm{Tr}\big(\Sigma_1 + \Sigma_2 - 2(\Sigma_1\Sigma_2)^{1/2}\big)$$
This is the squared 2-Wasserstein distance $W_2^2=\inf_\pi\mathbb E_\pi\|X-Y\|^2$ between the two Gaussians (FID uses it as a definition; the Gaussian assumption is the approximation).

**Derivation (key steps).**
1. *Mean term separates.* For any coupling, with $\tilde X=X-\mu_1$, $\tilde Y=Y-\mu_2$: $\mathbb E\|X-Y\|^2=\|\mu_1-\mu_2\|^2+\mathbb E\|\tilde X-\tilde Y\|^2$ (the cross term has zero mean).
2. *Only the cross-covariance is free.* $\mathbb E\|\tilde X-\tilde Y\|^2=\mathrm{Tr}\Sigma_1+\mathrm{Tr}\Sigma_2-2\,\mathrm{Tr}\,C$ with $C=\mathbb E[\tilde X\tilde Y^\top]$, so we must **maximize** $\mathrm{Tr}\,C$ subject to the joint covariance $\begin{pmatrix}\Sigma_1&C\\C^\top&\Sigma_2\end{pmatrix}\succeq0$.
3. *1-D case* ($d=1$): Cauchy–Schwarz gives $C\le\sigma_1\sigma_2$, attained by $Y-\mu_2=\frac{\sigma_2}{\sigma_1}(X-\mu_1)$; so $W_2^2=(\mu_1-\mu_2)^2+(\sigma_1-\sigma_2)^2$. Worked number: $\mathcal N(0,1)$ vs $\mathcal N(1,4)$ → $1+(1-2)^2=2$.
4. *General case:* the maximum is $\max\mathrm{Tr}\,C=\mathrm{Tr}\big(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}\big)^{1/2}$ (Dowson & Landau 1982; Givens & Shortt 1984), attained by a linear map $Y-\mu_2=T(X-\mu_1)$. This equals $\mathrm{Tr}(\Sigma_1\Sigma_2)^{1/2}$ because the two matrices inside have the same eigenvalues (shown in 4.2).
5. *Check:* if $\Sigma_1,\Sigma_2$ commute (share eigenvectors, eigenvalues $a_i,b_i$), the formula reduces to $\|\mu_1-\mu_2\|^2+\sum_i(\sqrt{a_i}-\sqrt{b_i})^2$: the 1-D result per eigen-direction. Test 1-2 below use exactly this.

Numerical issue: $\Sigma_1\Sigma_2$ is **not symmetric** (although its eigenvalues are non-negative reals); `sqrtm` goes through a Schur decomposition, which under finite precision produces a **tiny imaginary part**, or yields NaN / inf when $\Sigma$ is singular (common when the number of samples < the feature dimension, as with 2048-dim Inception features). The standard approach (pytorch-fid):
1. if the result is not finite → add `eps*I` to the diagonal and recompute;
2. if it is complex → check that the imaginary part is small enough, then take `.real`, otherwise raise an error.
'''),
    ex(r'''
def frechet_distance_np(mu1, s1, mu2, s2, eps=1e-6):
    """numpy float64. mu: (d,), s: (d, d) covariance. Return python float FID using scipy.linalg.sqrtm.
    If sqrtm(s1 @ s2) is not finite, retry with eps*I added to both covariances.
    If complex: raise ValueError when max |imag| of its diagonal > 1e-3, else take the real part."""
    # TODO
    raise NotImplementedError
''', r'''
def frechet_distance_np(mu1, s1, mu2, s2, eps=1e-6):
    """numpy float64. mu: (d,), s: (d, d) covariance. Return python float FID using scipy.linalg.sqrtm.
    If sqrtm(s1 @ s2) is not finite, retry with eps*I added to both covariances.
    If complex: raise ValueError when max |imag| of its diagonal > 1e-3, else take the real part."""
    def _sqrtm(a):
        out = scipy.linalg.sqrtm(a)
        return out[0] if isinstance(out, tuple) else out
    diff = mu1 - mu2
    covmean = _sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        offset = np.eye(s1.shape[0]) * eps
        covmean = _sqrtm((s1 + offset) @ (s2 + offset))
    if np.iscomplexobj(covmean):
        if np.abs(np.diagonal(covmean).imag).max() > 1e-3:
            raise ValueError("imaginary component too large")
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean))
'''),
    md(r'''
## 4.2 Torch-only version: the symmetrization trick

$\mathrm{Tr}\big((\Sigma_1\Sigma_2)^{1/2}\big)$ only needs the **eigenvalues** of $\Sigma_1\Sigma_2$: if $\Sigma_1\Sigma_2=P\Lambda P^{-1}$ with $\lambda_i\ge0$, its principal square root is $P\Lambda^{1/2}P^{-1}$ and the trace is $\sum_i\sqrt{\lambda_i}$.

**Claim:** with $A=\Sigma_1^{1/2}$ (symmetric PSD, computed with `eigh`), $\Sigma_1\Sigma_2$ and the **symmetric PSD matrix** $M = A\Sigma_2A$ have the same eigenvalues.
1. $\Sigma_1\Sigma_2 = A\cdot(A\Sigma_2)$ and $M=(A\Sigma_2)\cdot A$. For square matrices, $XY$ and $YX$ always have the same eigenvalues (with multiplicity), so the claim holds, **even if $\Sigma_1$ is singular**. (When $A$ is invertible this is the similarity $\Sigma_1\Sigma_2=AMA^{-1}$.)
2. $M$ is symmetric and $y^\top My=(Ay)^\top\Sigma_2(Ay)\ge0$, so its eigenvalues are real and $\ge0$; this also proves that $\Sigma_1\Sigma_2$, although not symmetric, has real non-negative eigenvalues.
3. $M$ is diagonalizable (symmetric), and when $A$ is invertible so is $\Sigma_1\Sigma_2=AMA^{-1}$, which justifies the trace formula above.
$$\mathrm{Tr}\big((\Sigma_1\Sigma_2)^{1/2}\big) = \sum_i \sqrt{\lambda_i(M)}$$
Worked 2×2 example: $\Sigma_1=\mathrm{diag}(4,1)$, $\Sigma_2=\begin{pmatrix}1&0.5\\0.5&1\end{pmatrix}$. Then $A=\mathrm{diag}(2,1)$, $M=\begin{pmatrix}4&1\\1&1\end{pmatrix}$, $\lambda=\tfrac{5\pm\sqrt{13}}2=\{4.303,0.697\}$, and $\Sigma_1\Sigma_2=\begin{pmatrix}4&2\\0.5&1\end{pmatrix}$ (not symmetric) has the same trace 5 and determinant 3. So $\mathrm{Tr}(\cdot)^{1/2}=\sqrt{4.303}+\sqrt{0.697}=2.909$.

`eigvalsh` is stable for symmetric matrices, can be batched on GPU, and is differentiable (where eigenvalues are distinct and positive); clamp the negative numerical-noise eigenvalues with `clamp_min(0)`. Cost: two $d\times d$ eigendecompositions, $O(d^3)$ each.

🗣️ *"I don't actually need the matrix square root, only its trace, which is the sum of square roots of the eigenvalues of Σ1Σ2. That product isn't symmetric, but it's similar to A Σ2 A with A the symmetric square root of Σ1, so I can use eigh/eigvalsh, which is stable, runs on GPU and gives real eigenvalues; I clamp tiny negative ones to zero."*
'''),
    ex(r'''
def sqrtm_psd(S):
    """S: (d, d) symmetric PSD. Return symmetric square root via eigh (clamp negative eigenvalues to 0)."""
    # TODO
    raise NotImplementedError

def frechet_distance_torch(mu1, s1, mu2, s2):
    """Torch tensors, mu: (d,), s: (d, d). Return 0-dim tensor FID using
    Tr((s1 s2)^{1/2}) = sum sqrt(eigvalsh(A s2 A)), A = sqrtm_psd(s1)."""
    # TODO
    raise NotImplementedError
''', r'''
def sqrtm_psd(S):
    """S: (d, d) symmetric PSD. Return symmetric square root via eigh (clamp negative eigenvalues to 0)."""
    evals, evecs = torch.linalg.eigh((S + S.T) / 2)
    return (evecs * evals.clamp_min(0).sqrt()) @ evecs.T

def frechet_distance_torch(mu1, s1, mu2, s2):
    """Torch tensors, mu: (d,), s: (d, d). Return 0-dim tensor FID using
    Tr((s1 s2)^{1/2}) = sum sqrt(eigvalsh(A s2 A)), A = sqrtm_psd(s1)."""
    A = sqrtm_psd(s1)
    M = A @ s2 @ A
    tr_covmean = torch.linalg.eigvalsh((M + M.T) / 2).clamp_min(0).sqrt().sum()
    return (mu1 - mu2).pow(2).sum() + torch.trace(s1) + torch.trace(s2) - 2.0 * tr_covmean
'''),
    code(r'''
torch.manual_seed(0)
d = 6
# 1) diagonal covariances: closed form sum (sqrt a - sqrt b)^2 + ||dmu||^2
a, b = torch.rand(d, dtype=torch.float64) + 0.1, torch.rand(d, dtype=torch.float64) + 0.1
m1, m2 = torch.randn(d, dtype=torch.float64), torch.randn(d, dtype=torch.float64)
closed = (m1 - m2).pow(2).sum() + (a.sqrt() - b.sqrt()).pow(2).sum()
assert_close(frechet_distance_torch(m1, torch.diag(a), m2, torch.diag(b)), closed)
assert abs(frechet_distance_np(m1.numpy(), np.diag(a.numpy()), m2.numpy(), np.diag(b.numpy())) - closed.item()) < 1e-8

# 2) commuting covariances (shared eigenvectors) -> same closed form in the eigenbasis
Q, _ = torch.linalg.qr(torch.randn(d, d, dtype=torch.float64))
S1, S2 = (Q * a) @ Q.T, (Q * b) @ Q.T
assert_close(frechet_distance_torch(m1, S1, m2, S2), closed)

# 3) general SPD: torch == scipy
def rand_spd(d):
    X = torch.randn(d, 3 * d, dtype=torch.float64)
    return X @ X.T / (3 * d)
S1, S2 = rand_spd(d), rand_spd(d)
f_t = float(frechet_distance_torch(m1, S1, m2, S2))
f_np = frechet_distance_np(m1.numpy(), S1.numpy(), m2.numpy(), S2.numpy())
assert abs(f_t - f_np) < 1e-8, (f_t, f_np)

# 4) identical distributions -> ~0
assert abs(float(frechet_distance_torch(m1, S1, m1, S1))) < 1e-8
assert abs(frechet_distance_np(m1.numpy(), S1.numpy(), m1.numpy(), S1.numpy())) < 1e-6

# 5) singular covariances (N < d): both stay finite and agree roughly
f1, f2 = torch.randn(10, 32, dtype=torch.float64), torch.randn(10, 32, dtype=torch.float64) + 0.5
C1, C2 = torch.cov(f1.T), torch.cov(f2.T)
fs_t = float(frechet_distance_torch(f1.mean(0), C1, f2.mean(0), C2))
fs_np = frechet_distance_np(f1.mean(0).numpy(), C1.numpy(), f2.mean(0).numpy(), C2.numpy())
print(f"singular cov: torch {fs_t:.5f}  scipy {fs_np:.5f}")
assert math.isfinite(fs_t) and math.isfinite(fs_np) and abs(fs_t - fs_np) < 1e-2 * abs(fs_t)
print("✅ frechet_distance_np / frechet_distance_torch")
'''),
    code(r'''
# worked 2x2 example from 4.2: Sigma1 Sigma2 is not symmetric but has the eigenvalues of A Sigma2 A
S1w = torch.diag(torch.tensor([4.0, 1.0], dtype=torch.float64))
S2w = torch.tensor([[1.0, 0.5], [0.5, 1.0]], dtype=torch.float64)
Mw = sqrtm_psd(S1w) @ S2w @ sqrtm_psd(S1w)
ev_prod = torch.linalg.eigvals(S1w @ S2w).real.sort().values
ev_M = torch.linalg.eigvalsh(Mw)
print("eig(S1 S2) =", ev_prod.numpy().round(4), " eig(A S2 A) =", ev_M.numpy().round(4), " Tr sqrt =", round(float(ev_M.sqrt().sum()), 4))
assert is_close(ev_prod, ev_M) and abs(float(ev_M.sqrt().sum()) - 2.9093) < 1e-4
# 1-D check of W2: N(0, 1) vs N(1, 4) -> (0-1)^2 + (1-2)^2 = 2
assert abs(float(frechet_distance_torch(torch.zeros(1, dtype=torch.float64), torch.eye(1, dtype=torch.float64),
                                         torch.ones(1, dtype=torch.float64), 4 * torch.eye(1, dtype=torch.float64))) - 2.0) < 1e-12
'''),
    md(r'''
## 4.3 FID from features + small-sample bias

`fid_from_features(f1, f2)`: mean + **unbiased covariance** (`torch.cov(f.T)`, dividing by N−1) → Fréchet distance.

FID is a **biased** estimator: even if two sample sets come from the same distribution, the estimation error of $\hat\mu,\hat\Sigma$ at finite N makes FID > 0.

**Where the bias comes from** (samples i.i.d., $\hat\mu_j$ the mean of $N_j$ samples):
1. *Mean term, exactly:* $\hat\mu_1-\hat\mu_2$ has mean $\mu_1-\mu_2$ and covariance $\Sigma_1/N_1+\Sigma_2/N_2$, so $\mathbb E\|\hat\mu_1-\hat\mu_2\|^2=\|\mu_1-\mu_2\|^2+\mathrm{Tr}\Sigma_1/N_1+\mathrm{Tr}\Sigma_2/N_2$ (for $E\|Y\|^2=\|EY\|^2+\mathrm{Tr}\,\mathrm{Cov}\,Y$). Same distribution, $\Sigma=I_d$, $N_1=N_2=N$: bias $2d/N$.
2. *Trace terms:* $\mathrm{Tr}\hat\Sigma_j$ is unbiased (divide by $N-1$), but $\mathrm{Tr}(\hat\Sigma_1\hat\Sigma_2)^{1/2}$ is a nonlinear (square-root-like, concave in the eigenvalues) function of noisy estimates, so its expectation is off: it is underestimated, which again increases FID. For $d=16$, $N=50$, $\Sigma=I$: the mean term contributes $2d/N=0.64$, while $\mathbb E\,\mathrm{Tr}(\hat\Sigma_1\hat\Sigma_2)^{1/2}\approx14.6$ instead of 16 adds another $\approx2\times1.4=2.8$ (measured by simulation); the covariance part dominates.
Empirically $\mathbb E[\mathrm{FID}_N]\approx\mathrm{FID}_\infty+c/N$ (Chong & Forsyth 2020), and $c$ **depends on the model itself** (Bińkowski et al. 2018: different models have different biases, so at small N even the ranking can flip). In practice: compare at a fixed N (usually 50k), or extrapolate to $N\to\infty$; the same holds for video FVD (I3D features). Below we demonstrate N=50 vs N=2000 under the same distribution, and check item 1 exactly.
'''),
    ex(r'''
def fid_from_features(f1, f2):
    """f1: (N1, d), f2: (N2, d) feature matrices (torch float64).
    Use means and unbiased covariances (torch.cov on transposed features). Return 0-dim tensor."""
    # TODO
    raise NotImplementedError
''', r'''
def fid_from_features(f1, f2):
    """f1: (N1, d), f2: (N2, d) feature matrices (torch float64).
    Use means and unbiased covariances (torch.cov on transposed features). Return 0-dim tensor."""
    return frechet_distance_torch(f1.mean(0), torch.cov(f1.T), f2.mean(0), torch.cov(f2.T))
'''),
    code(r'''
torch.manual_seed(0)
d = 16
X = torch.randn(3000, d, dtype=torch.float64)
assert abs(float(fid_from_features(X, X))) < 1e-8
# shifted mean by delta in every dim -> FID ~ d * delta^2 for large N
Y = torch.randn(20000, d, dtype=torch.float64) + 0.5
Z = torch.randn(20000, d, dtype=torch.float64)
fid_shift = float(fid_from_features(Y, Z))
assert abs(fid_shift - d * 0.25) < 0.2, fid_shift

# bias: two independent samples of the SAME distribution
def avg_fid_same(N, trials=10):
    return sum(float(fid_from_features(torch.randn(N, d, dtype=torch.float64), torch.randn(N, d, dtype=torch.float64))) for _ in range(trials)) / trials
fid_small, fid_large = avg_fid_same(50), avg_fid_same(2000)
print(f"same distribution, d={d}: FID(N=50) = {fid_small:.3f}   FID(N=2000) = {fid_large:.4f}")
assert fid_small > 10 * fid_large and fid_large < 0.2
print("✅ fid_from_features (+ small-sample bias)")
'''),
    code(r'''
# bias item 1: E||mu1_hat - mu2_hat||^2 = 2 d / N for the same N(0, I_d)
N_, trials = 50, 4000
gen = torch.Generator().manual_seed(5)
m_a = torch.randn(trials, N_, d, generator=gen, dtype=torch.float64).mean(1)
m_b = torch.randn(trials, N_, d, generator=gen, dtype=torch.float64).mean(1)
mean_term = (m_a - m_b).pow(2).sum(1).mean().item()
print(f"mean-term bias: simulated {mean_term:.4f}  theory 2d/N = {2 * d / N_:.4f}  (total FID bias at N=50 was {fid_small:.3f})")
assert abs(mean_term - 2 * d / N_) < 0.03 and fid_small > mean_term
'''),
    md(r'''
## 4.4 Inception Score & KID

**Inception Score**: $\mathrm{IS} = \exp\big(\mathbb E_x\,\mathrm{KL}(p(y|x)\,\|\,p(y))\big)$, $p(y)=\mathbb E_x p(y|x)$.
- Each image's prediction should be **confident** ($p(y|x)$ low entropy) and the set overall **diverse** ($p(y)$ high entropy); $1 \le \mathrm{IS} \le C$. Proof: expand the log ratio,
  $\mathbb E_x\mathrm{KL}(p(y|x)\|p(y)) = -\sum_y p(y)\log p(y) - \mathbb E_x\big[-\sum_y p(y|x)\log p(y|x)\big] = H(y)-\mathbb E_x H(y|x) = I(x;y)$,
  the mutual information between image and label. Since $0\le I\le H(y)\le\log C$, $\mathrm{IS}=e^{I}\in[1,C]$; the upper bound needs $H(y|x)=0$ (one-hot predictions) **and** $p(y)$ uniform.
- Drawbacks: it does not look at real data, depends heavily on the ImageNet classes, and is insensitive to within-class diversity / mode dropping.

**KID** (Kernel Inception Distance): the **unbiased** MMD² under the polynomial kernel $k(x,y) = (\frac{1}{d}x^\top y + 1)^3$:
$$\widehat{\mathrm{MMD}}^2_u = \frac{\sum_{i\ne j}k(x_i,x_j)}{m(m-1)} + \frac{\sum_{i\ne j}k(y_i,y_j)}{n(n-1)} - \frac{2}{mn}\sum_{i,j}k(x_i,y_j)$$
**Why it is unbiased.** The population quantity is $\mathrm{MMD}^2=\mathbb E_{x,x'}k(x,x')+\mathbb E_{y,y'}k(y,y')-2\,\mathbb E_{x,y}k(x,y)$ with $x,x'\sim P$ **independent** (and $y,y'\sim Q$). With i.i.d. samples:
1. for $i\ne j$, $x_i,x_j$ are independent, so $\mathbb E\,k(x_i,x_j)=\mathbb E_{x,x'}k(x,x')$; averaging the $m(m-1)$ off-diagonal terms keeps that expectation;
2. the diagonal term $k(x_i,x_i)$ has expectation $\mathbb E_x k(x,x)$, which is a **different** number (for a PSD kernel it is the larger one, $\mathbb E k(x,x)\ge\mathbb E k(x,x')$, since $\mathbb E\|\varphi(x)-\varphi(x')\|^2\ge0$ in feature space); including it (dividing by $m^2$) adds a positive bias of order $1/m$;
3. every pair $(x_i,y_j)$ is independent, so the cross term needs no correction.
Hence $\mathbb E[\widehat{\mathrm{MMD}}^2_u]=\mathrm{MMD}^2$ exactly, for any $m,n\ge2$; under the same distribution the expectation is **exactly 0** (a single estimate can therefore be negative). That makes KID more reliable than FID at small sample sizes; in practice it is averaged over several random subsets (e.g. 100 subsets of 1000) and reported with its standard deviation.

**Caveat (precision).** The cubic polynomial kernel is not characteristic: its feature map consists of monomials of degree ≤3, so $\mathrm{MMD}^2=0$ only says the first three moments of the features match, not that the distributions are equal. (For the MMD derivation see Chapter 19.)
'''),
    ex(r'''
def inception_score(p_yx, eps=1e-12):
    """p_yx: (N, C) rows are class probabilities p(y|x). Return 0-dim tensor
    exp(mean_x KL(p(y|x) || p(y))) with p(y) = mean over x; eps inside logs."""
    # TODO
    raise NotImplementedError

def kid_unbiased(f1, f2, degree=3, coef0=1.0, gamma=None):
    """f1: (m, d), f2: (n, d). Polynomial kernel k(a, b) = (gamma * a.b + coef0)^degree, gamma = 1/d default.
    Return 0-dim tensor: unbiased MMD^2 (exclude diagonal of the within-set kernel matrices)."""
    # TODO
    raise NotImplementedError
''', r'''
def inception_score(p_yx, eps=1e-12):
    """p_yx: (N, C) rows are class probabilities p(y|x). Return 0-dim tensor
    exp(mean_x KL(p(y|x) || p(y))) with p(y) = mean over x; eps inside logs."""
    p_y = p_yx.mean(0, keepdim=True)
    kl = (p_yx * (torch.log(p_yx + eps) - torch.log(p_y + eps))).sum(1)
    return kl.mean().exp()

def kid_unbiased(f1, f2, degree=3, coef0=1.0, gamma=None):
    """f1: (m, d), f2: (n, d). Polynomial kernel k(a, b) = (gamma * a.b + coef0)^degree, gamma = 1/d default.
    Return 0-dim tensor: unbiased MMD^2 (exclude diagonal of the within-set kernel matrices)."""
    m, n, d = f1.shape[0], f2.shape[0], f1.shape[1]
    gamma = 1.0 / d if gamma is None else gamma
    k = lambda a, b: (gamma * a @ b.T + coef0) ** degree
    Kxx, Kyy, Kxy = k(f1, f1), k(f2, f2), k(f1, f2)
    sxx = (Kxx.sum() - Kxx.diagonal().sum()) / (m * (m - 1))
    syy = (Kyy.sum() - Kyy.diagonal().sum()) / (n * (n - 1))
    return sxx + syy - 2.0 * Kxy.mean()
'''),
    code(r'''
C = 10
assert abs(float(inception_score(torch.full((100, C), 1.0 / C, dtype=torch.float64))) - 1.0) < 1e-6    # unconfident
assert abs(float(inception_score(torch.eye(C, dtype=torch.float64).repeat(5, 1))) - C) < 1e-6           # confident + diverse
assert abs(float(inception_score(F.one_hot(torch.full((50,), 3), C).double())) - 1.0) < 1e-6          # mode collapse
torch.manual_seed(0)
p = torch.distributions.Dirichlet(torch.full((C,), 0.3)).sample((500,)).double()
is_ = float(inception_score(p))
assert 1.0 <= is_ <= C

# KID vs brute-force loops
f1, f2 = torch.randn(7, 3, dtype=torch.float64), torch.randn(5, 3, dtype=torch.float64) + 1
kf = lambda a, b: (a @ b / 3 + 1) ** 3
sxx = sum(kf(f1[i], f1[j]) for i in range(7) for j in range(7) if i != j) / (7 * 6)
syy = sum(kf(f2[i], f2[j]) for i in range(5) for j in range(5) if i != j) / (5 * 4)
sxy = sum(kf(f1[i], f2[j]) for i in range(7) for j in range(5)) / 35
assert_close(kid_unbiased(f1, f2), sxx + syy - 2 * sxy)

# unbiasedness: same distribution, small sets, average over trials ~ 0; the biased version is > 0
def kid_biased(f1, f2):
    k = lambda a, b: (a @ b.T / a.shape[1] + 1) ** 3
    return k(f1, f1).mean() + k(f2, f2).mean() - 2 * k(f1, f2).mean()
u_vals, b_vals = [], []
for _ in range(300):
    a_, b_ = torch.randn(20, 4, dtype=torch.float64), torch.randn(20, 4, dtype=torch.float64)
    u_vals.append(float(kid_unbiased(a_, b_))); b_vals.append(kid_biased(a_, b_).item())
mu_u, mu_b = np.mean(u_vals), np.mean(b_vals)
diff_dist = float(kid_unbiased(torch.randn(20, 4, dtype=torch.float64), torch.randn(20, 4, dtype=torch.float64) + 2))
print(f"same dist: unbiased KID mean {mu_u:.4f} (min {min(u_vals):.3f}), biased mean {mu_b:.4f}; shifted dist KID {diff_dist:.3f}")
assert abs(mu_u) < 0.3 * mu_b and min(u_vals) < 0 and diff_dist > 3 * mu_b
print("✅ inception_score / kid_unbiased")
'''),

    # ------------------------------------------------------------------ Perceptual
    md(r'''
# Part 5 · Perceptual / feature losses

## 5.1 LPIPS-style distance

LPIPS (Zhang et al. 2018):
$$d(x, y) = \sum_l \frac{1}{H_lW_l}\sum_{h,w}\big\|w_l\odot(\hat f^l_{hw}(x) - \hat f^l_{hw}(y))\big\|_2^2$$
- $\hat f^l$ = layer-$l$ features **unit-normalized along the channel dimension** (at each spatial position, the C-dim vector divided by its L2 norm). Why: raw activation magnitudes differ by orders of magnitude between layers and positions; after normalization every position compares only the *direction* of its feature vector, $\|\hat a-\hat b\|^2=2-2\cos\angle(a,b)$, which lies in $[0,4]$, and in $[0,2]$ for post-ReLU (non-negative) features, so no layer dominates by scale alone;
- squared difference → (optional) per-channel linear weights $w_l$ (LPIPS learns them from human perceptual data; without the weights it is the "baseline" version) → spatial average → sum over layers;
- the backbone is frozen (VGG / AlexNet), but we differentiate w.r.t. the **input**: it is used as a training loss for VAEs / tokenizers (SD's VAE and VQGAN both use LPIPS + GAN loss, otherwise L2 reconstructions are very blurry).

Here a **fixed random conv net** stands in for VGG (no weights to download) to check the properties: $d(x,x)=0$, symmetry, larger perturbations give larger distances, and gradients reach the input.
'''),
    code(r'''
class RandomFeatureNet(nn.Module):
    """Frozen random conv backbone returning a list of 3 feature maps (stand-in for VGG)."""
    def __init__(self, seed=0):
        super().__init__()
        g_state = torch.random.get_rng_state()
        torch.manual_seed(seed)
        self.convs = nn.ModuleList([
            nn.Conv2d(3, 8, 3, padding=1),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
        ])
        torch.random.set_rng_state(g_state)
        self.requires_grad_(False)
        self.eval()

    def forward(self, x):
        feats, h = [], x
        for conv in self.convs:
            h = F.relu(conv(h))
            feats.append(h)
        return feats

fnet = RandomFeatureNet().double()
print([tuple(f.shape) for f in fnet(torch.rand(2, 3, 16, 16, dtype=torch.float64))])
'''),
    ex(r'''
def normalize_channels(f, eps=1e-10):
    """f: (B, C, H, W). Divide each spatial position's C-vector by its L2 norm: f / sqrt(sum_c f^2 + eps)."""
    # TODO
    raise NotImplementedError

def lpips_like(feats_x, feats_y, weights=None):
    """feats_x, feats_y: lists of (B, C_l, H_l, W_l) feature maps (same shapes per layer).
    weights: optional list of (C_l,) non-negative per-channel weights.
    Per layer: normalize channels, squared diff, (weighted) sum over C, mean over H, W -> (B,).
    Return (B,) = sum over layers."""
    # TODO
    raise NotImplementedError
''', r'''
def normalize_channels(f, eps=1e-10):
    """f: (B, C, H, W). Divide each spatial position's C-vector by its L2 norm: f / sqrt(sum_c f^2 + eps)."""
    return f / torch.sqrt(f.pow(2).sum(dim=1, keepdim=True) + eps)

def lpips_like(feats_x, feats_y, weights=None):
    """feats_x, feats_y: lists of (B, C_l, H_l, W_l) feature maps (same shapes per layer).
    weights: optional list of (C_l,) non-negative per-channel weights.
    Per layer: normalize channels, squared diff, (weighted) sum over C, mean over H, W -> (B,).
    Return (B,) = sum over layers."""
    total = 0.0
    for l, (fx, fy) in enumerate(zip(feats_x, feats_y)):
        diff = (normalize_channels(fx) - normalize_channels(fy)).pow(2)      # (B, C, H, W)
        if weights is not None:
            diff = diff * weights[l].view(1, -1, 1, 1)
        total = total + diff.sum(1).mean(dim=(1, 2))
    return total
'''),
    code(r'''
torch.manual_seed(0)
x = torch.rand(4, 3, 16, 16, dtype=torch.float64)
y = torch.rand(4, 3, 16, 16, dtype=torch.float64)
dist = lambda a, b, w=None: lpips_like(fnet(a), fnet(b), w)
d_xy = dist(x, y)
assert d_xy.shape == (4,) and (d_xy > 0).all()
assert dist(x, x).abs().max() < 1e-12                          # identity
assert_close(d_xy, dist(y, x))                   # symmetry
n = torch.randn_like(x)
ds = [dist(x, x + s * n).mean().item() for s in [0.01, 0.05, 0.2, 0.5]]
print("distance vs perturbation scale:", np.round(ds, 5))
assert all(ds[i] < ds[i + 1] for i in range(3))
nf = normalize_channels(fnet(x)[1])
nrm = nf.pow(2).sum(1)
assert ((nrm - 1).abs() < 1e-6).float().mean() > 0.9           # unit norm except at all-zero positions
w = [torch.rand(c, dtype=torch.float64) for c in (8, 16, 32)]
assert dist(x, x, w).abs().max() < 1e-12 and (dist(x, y, w) > 0).all()
xg = x.clone().requires_grad_(True)
dist(xg, y).sum().backward()
assert xg.grad.abs().sum() > 0 and all(p.grad is None for p in fnet.parameters())
print("✅ lpips_like")
'''),
    md(r'''
## 5.2 Gram-matrix style loss & feature matching

**Gram matrix**: reshape layer-$l$ features to $F\in\mathbb R^{C\times HW}$ (one row per channel, one column per position); then $G^l = \frac{1}{CHW}FF^\top$, i.e. $G^l_{ij} = \frac{1}{C H W}\sum_{h,w} F_{i,hw}F_{j,hw}$, batched `(B, C, C)`. It is a (non-centred) channel–channel covariance averaged over positions: it discards **spatial position** information and keeps only the second-order correlations between channels ("texture / style").

**Permutation invariance, proved.** A rearrangement of the pixels is $F\mapsto FP$ with $P$ an $HW\times HW$ permutation matrix, and $PP^\top=I$, so $(FP)(FP)^\top=FPP^\top F^\top=FF^\top$. (Tested below.) Consequence: two images with the same textures in different layouts have the same Gram matrices, which is why the style loss transfers texture and not structure.

State the normalization factor explicitly: $\sum_{hw}$ grows with $HW$, so without dividing by $CHW$ (or a similar factor) the scales of different layers differ by orders of magnitude and the largest layer dominates the summed loss.

**Feature matching loss**: an extra loss for G built from D's intermediate features $D_l(\cdot)$. Two common variants: Salimans et al. 2016 match the **batch-mean** features with an L2 loss, $\|\mathbb E_x D_l(x)-\mathbb E_z D_l(G(z))\|_2^2$; pix2pixHD (paired data) matches **per-sample** features with L1, $\sum_l \|D_l(x) - D_l(G(z))\|_1$ — the version implemented here. The real features are **detach**ed (this loss only trains G and should not change D's features).
'''),
    ex(r'''
def gram_matrix(f):
    """f: (B, C, H, W) -> (B, C, C) normalized by C*H*W."""
    # TODO
    raise NotImplementedError

def style_loss(feats_x, feats_y):
    """Lists of (B, C_l, H_l, W_l). Return scalar sum over layers of mse(gram(fx), gram(fy))."""
    # TODO
    raise NotImplementedError

def feature_matching_loss(feats_real, feats_fake):
    """Lists of (B, C_l, H_l, W_l) discriminator features. Return scalar sum over layers of
    mean |sg[real] - fake| (no gradient into the real features)."""
    # TODO
    raise NotImplementedError
''', r'''
def gram_matrix(f):
    """f: (B, C, H, W) -> (B, C, C) normalized by C*H*W."""
    B, C, H, W = f.shape
    Fm = f.reshape(B, C, H * W)
    return Fm @ Fm.transpose(1, 2) / (C * H * W)

def style_loss(feats_x, feats_y):
    """Lists of (B, C_l, H_l, W_l). Return scalar sum over layers of mse(gram(fx), gram(fy))."""
    return sum(F.mse_loss(gram_matrix(fx), gram_matrix(fy)) for fx, fy in zip(feats_x, feats_y))

def feature_matching_loss(feats_real, feats_fake):
    """Lists of (B, C_l, H_l, W_l) discriminator features. Return scalar sum over layers of
    mean |sg[real] - fake| (no gradient into the real features)."""
    return sum((fr.detach() - ff).abs().mean() for fr, ff in zip(feats_real, feats_fake))
'''),
    code(r'''
torch.manual_seed(0)
f = torch.randn(2, 5, 4, 6, dtype=torch.float64)
G = gram_matrix(f)
assert G.shape == (2, 5, 5)
assert_close(G, torch.einsum("bihw,bjhw->bij", f, f) / (5 * 4 * 6))
assert_close(G, G.transpose(1, 2))
# spatial permutation invariance: style loss between f and pixel-shuffled f is 0
perm = torch.randperm(24)
f_perm = f.reshape(2, 5, 24)[:, :, perm].reshape(2, 5, 4, 6)
assert float(style_loss([f], [f_perm])) < 1e-20
assert F.mse_loss(f, f_perm).item() > 0.1                         # but pixels clearly differ
assert float(style_loss([f], [f + 0.5])) > 0

real_feats = [torch.randn(2, 4, 8, 8, dtype=torch.float64, requires_grad=True), torch.randn(2, 8, 4, 4, dtype=torch.float64, requires_grad=True)]
fake_feats = [t.detach().clone().add_(0.3).requires_grad_(True) for t in real_feats]
fm = feature_matching_loss(real_feats, fake_feats)
fm.backward()
assert abs(float(torch.as_tensor(fm).detach()) - 0.6) < 1e-9
assert all(t.grad is None for t in real_feats) and all(t.grad is not None for t in fake_feats)
print("✅ gram_matrix / style_loss / feature_matching_loss")
'''),

    # ------------------------------------------------------------------ Distillation
    md(r'''
# Part 6 · Few-step distillation losses (concepts + small code)

Denote the VP parameterization $x_t = \alpha_t x_0 + \sigma_t\epsilon$, $\alpha_t^2+\sigma_t^2=1$, continuous time $t\in[0,1]$ with $\alpha_t/\sigma_t$ (the square root of the SNR) strictly decreasing; $s<t$ is the earlier (less noisy) time. One DDIM (η=0) step, written with the $x_0$-prediction $\hat x_0$: first recover the noise that is consistent with $x_t$ and $\hat x_0$, then re-noise $\hat x_0$ to level $s$ with **that same** noise:
$$\hat\epsilon = \frac{x_t - \alpha_t\hat x_0}{\sigma_t},\qquad x_s = \alpha_s\hat x_0 + \sigma_s\hat\epsilon$$
(Chapter 20 derives this update.) Note $x_s$ is **affine** in $\hat x_0$: $x_s=\big(\alpha_s-\tfrac{\sigma_s}{\sigma_t}\alpha_t\big)\hat x_0+\tfrac{\sigma_s}{\sigma_t}x_t$, which is what makes the target below solvable in closed form.

## 6.1 Progressive distillation (Salimans & Ho 2022)

The student's **one** step ($t\to s$) must equal the teacher's **two** steps ($t\to t'\to s$). The teacher's two steps give $\tilde x_s$; solve for the $\tilde x_0$ the student needs to predict so that one DDIM step lands exactly on $\tilde x_s$:
$$\alpha_s\tilde x_0 + \frac{\sigma_s}{\sigma_t}(x_t - \alpha_t\tilde x_0) = \tilde x_s \;\Rightarrow\; \tilde x_0 = \frac{\tilde x_s - \frac{\sigma_s}{\sigma_t}x_t}{\alpha_s - \frac{\sigma_s}{\sigma_t}\alpha_t}$$
The denominator is never 0: $\alpha_s-\frac{\sigma_s}{\sigma_t}\alpha_t=\sigma_s\big(\frac{\alpha_s}{\sigma_s}-\frac{\alpha_t}{\sigma_t}\big)>0$ because $\alpha/\sigma$ is strictly decreasing in time and $s<t$ (for $s=0$, $\sigma_s=0$, it equals $\alpha_0=1$). For the cosine schedule $\alpha=\cos\phi,\sigma=\sin\phi$ it equals $\sin(\phi_t-\phi_s)/\sin\phi_t$.

loss $= w(\lambda_t)\|\hat x_0^{\text{student}}(x_t) - \tilde x_0\|^2$ (the target is computed under `no_grad`; the paper uses the "truncated SNR" weight $w=\max(\mathrm{SNR}_t,1)$, so high-noise steps are not weighted to zero). Each round halves the number of steps (e.g. 1024 → 512 → … → 4), and the student becomes the teacher of the next round. The paper also introduces **v-prediction**, because with very few steps ε-prediction blows up numerically as $\alpha_t\to0$ ($\hat x_0 = (x_t-\sigma_t\hat\epsilon)/\alpha_t$ amplifies any error in $\hat\epsilon$ by $\sigma_t/\alpha_t\to\infty$; at the first step of a 1-step sampler $\alpha_t\approx0$).

Boundary: when $s=0$, $\sigma_s=0$ and $\alpha_s=1$ → $\tilde x_0 = \tilde x_s$ (the teacher's final clean sample).

**Sanity check (exact teacher).** If the teacher always predicts the true $x_0$ for $x_t=\alpha_tx_0+\sigma_t\epsilon$, then $\hat\epsilon=\epsilon$ and every DDIM step lands on $\alpha_sx_0+\sigma_s\epsilon$, so $\tilde x_s=\alpha_sx_0+\sigma_s\epsilon$ and the formula returns $\tilde x_0=x_0$ (tested below).
'''),
    ex(r'''
def ddim_step_x0(x_t, x0_hat, a_t, s_t, a_s, s_s):
    """Deterministic DDIM step from t to s given an x0 prediction. All tensors broadcastable / floats."""
    # TODO
    raise NotImplementedError

def progressive_distillation_target(x_t, t, t_mid, s, teacher, alpha, sigma):
    """x_t: (B, D). teacher(x, t) -> x0_hat (B, D). alpha(t), sigma(t) -> python floats.
    Teacher takes two DDIM steps t -> t_mid -> s. Return x0_target (B, D) such that ONE DDIM step
    t -> s with x0_hat = x0_target lands exactly on the teacher's x_s. No gradient (no_grad)."""
    # TODO
    raise NotImplementedError
''', r'''
def ddim_step_x0(x_t, x0_hat, a_t, s_t, a_s, s_s):
    """Deterministic DDIM step from t to s given an x0 prediction. All tensors broadcastable / floats."""
    eps_hat = (x_t - a_t * x0_hat) / s_t
    return a_s * x0_hat + s_s * eps_hat

def progressive_distillation_target(x_t, t, t_mid, s, teacher, alpha, sigma):
    """x_t: (B, D). teacher(x, t) -> x0_hat (B, D). alpha(t), sigma(t) -> python floats.
    Teacher takes two DDIM steps t -> t_mid -> s. Return x0_target (B, D) such that ONE DDIM step
    t -> s with x0_hat = x0_target lands exactly on the teacher's x_s. No gradient (no_grad)."""
    with torch.no_grad():
        a_t, s_t, a_m, s_m, a_s, s_s = alpha(t), sigma(t), alpha(t_mid), sigma(t_mid), alpha(s), sigma(s)
        x_mid = ddim_step_x0(x_t, teacher(x_t, t), a_t, s_t, a_m, s_m)
        x_s = ddim_step_x0(x_mid, teacher(x_mid, t_mid), a_m, s_m, a_s, s_s)
        ratio = s_s / s_t
        return (x_s - ratio * x_t) / (a_s - ratio * a_t)
'''),
    code(r'''
torch.manual_seed(0)
alpha = lambda t: math.cos(math.pi / 2 * t)
sigma = lambda t: math.sin(math.pi / 2 * t)
D = 5
Wt = torch.randn(D, D, dtype=torch.float64) * 0.3
teacher = lambda x, t: (x @ Wt.T) * (1 - 0.3 * t)          # toy linear x0-predictor
x_t = torch.randn(4, D, dtype=torch.float64)
t, tm, s = 0.8, 0.6, 0.4

tgt = progressive_distillation_target(x_t, t, tm, s, teacher, alpha, sigma)
assert tgt.shape == (4, D) and not tgt.requires_grad
# teacher two steps
x_mid = ddim_step_x0(x_t, teacher(x_t, t), alpha(t), sigma(t), alpha(tm), sigma(tm))
x_s_teacher = ddim_step_x0(x_mid, teacher(x_mid, tm), alpha(tm), sigma(tm), alpha(s), sigma(s))
# student one step with the target lands on the same point
x_s_student = ddim_step_x0(x_t, tgt, alpha(t), sigma(t), alpha(s), sigma(s))
assert_close(x_s_student, x_s_teacher)
# boundary s = 0: target equals teacher's final clean sample
tgt0 = progressive_distillation_target(x_t, t, tm, 0.0, teacher, alpha, sigma)
x0_teacher = ddim_step_x0(x_mid, teacher(x_mid, tm), alpha(tm), sigma(tm), alpha(0.0), sigma(0.0))
assert_close(tgt0, x0_teacher)
# a perfect teacher (x0_hat == true x0 always) -> target is the true x0
x0_true = torch.randn(4, D, dtype=torch.float64)
eps_true = torch.randn(4, D, dtype=torch.float64)
xt_true = alpha(t) * x0_true + sigma(t) * eps_true
oracle = lambda x, tt: (x - sigma(tt) * eps_true) / alpha(tt)
assert_close(progressive_distillation_target(xt_true, t, tm, s, oracle, alpha, sigma), x0_true)
print("✅ progressive_distillation_target (student 1 step == teacher 2 steps)")
'''),
    md(r'''
## 6.2 Consistency models (Song et al. 2023)

**Notation (EDM / variance-exploding).** $x_t = x_0 + t\,z$, $z\sim\mathcal N(0,I)$, so $t$ is the noise std, $t\in[\epsilon,T]$ with $\epsilon=0.002$, $T=80$; $\sigma_d=0.5$ is the data std; $F_\theta$ is the raw network. The probability-flow ODE is $\frac{dx}{dt}=-t\,\nabla_x\log p_t(x)$; its solution through any $x_t$ is a deterministic trajectory $\{x_\tau\}_{\tau\in[\epsilon,T]}$.

Learn a function $f_\theta(x_t, t)$ that maps **any point** on the same PF-ODE trajectory to its starting point $x_\epsilon\approx x_0$ → one-step generation: sample $x_T\sim\mathcal N(0,T^2I)$ and output $f_\theta(x_T,T)$.

The **boundary condition** $f_\theta(x, \epsilon) = x$ is **hard-coded** via the skip parameterization:
$$f_\theta(x,t) = c_{\text{skip}}(t)\,x + c_{\text{out}}(t)\,F_\theta(x,t),\quad c_{\text{skip}} = \frac{\sigma_d^2}{(t-\epsilon)^2+\sigma_d^2},\quad c_{\text{out}} = \frac{\sigma_d(t-\epsilon)}{\sqrt{\sigma_d^2+t^2}}$$
At $t=\epsilon$, $c_{\text{skip}}=1, c_{\text{out}}=0$, independent of the network. As $t\to\infty$, $c_{\text{skip}}\to0$ and $c_{\text{out}}\to\sigma_d$: at high noise the output is (a scaled) network prediction of $x_0$, at low noise mostly the input itself, which mirrors EDM's preconditioning.

**Why self-consistency + boundary is enough (induction).** Discretize $\epsilon=t_0<t_1<\dots<t_N=T$. If $f(\cdot,t_0)$ is exact (true by construction) and the loss forces $f(x_{t_{n+1}},t_{n+1})=f(x_{t_n},t_n)$ for adjacent points of the same trajectory, then by induction on $n$, $f(x_{t_n},t_n)=x_{t_0}$ for every $n$. Errors accumulate at most additively over the $N$ links (the paper bounds the total by $O((\Delta t)^p)$ for a $p$-th order ODE solver).

**Consistency training (CT) loss** (no teacher needed): the same $x_0$ and the same noise $z$, at adjacent times $t_n < t_{n+1}$:
$$\mathcal L = d\big(f_\theta(x_0 + t_{n+1}z,\, t_{n+1}),\; \mathrm{sg}[f_{\theta^-}(x_0 + t_n z,\, t_n)]\big)$$
- $\theta^-$ = the EMA target (original paper; iCT changes this to $\theta^-=\mathrm{sg}[\theta]$, i.e. EMA decay 0);
- **The noisier end** goes through the online network and carries gradients; the less noisy end is the target. This is the direction of the induction above: correctness propagates outward from the boundary $t_0$, so the point closer to the boundary (whose $f$ is already more reliable) must be the teacher of the noisier one, never the reverse;
- consistency distillation (CD) instead uses the teacher's ODE solver to take one step from $x_{t_{n+1}}$ to $\hat x_{t_n}$ in place of the shared noise.
- **Why sharing $z$ is a valid ODE step (CT without a teacher).** One Euler step of the PF-ODE from $t_{n+1}$ to $t_n$ is $x_{t_n}\approx x_{t_{n+1}}+(t_n-t_{n+1})\cdot\big(-t_{n+1}\nabla\log p_{t_{n+1}}(x_{t_{n+1}})\big)$. Replace the unknown score by its single-sample (denoising score matching) estimate given $x_0$: $\nabla\log p_t(x_t\mid x_0)=-(x_t-x_0)/t^2=-z/t$. Then $x_{t_n}\approx x_0+t_{n+1}z+(t_n-t_{n+1})z=x_0+t_nz$: exactly the pair used in the loss. Song et al. show CT and CD agree up to $o(\Delta t)$ in this sense.
- Follow-ups: sCM / continuous-time CM, shortcut models, MeanFlow, DMD (distribution matching): the few-step routes of real-time interactive video models all fall within this family.

🗣️ *"The boundary condition is built into the parametrization, so it holds exactly for any network weights. The online network sees the noisier point, the target network sees the less noisy point on the same trajectory and is wrapped in no_grad, so gradients only update the online parameters; the target is an EMA of the online weights."*
'''),
    ex(r'''
def consistency_coeffs(t, sigma_data=0.5, eps=0.002):
    """t: (B,) tensor. Return (c_skip, c_out), each (B,), as defined above."""
    # TODO
    raise NotImplementedError

def consistency_fn(net, x, t, sigma_data=0.5, eps=0.002):
    """net(x, t) -> (B, ...) same shape as x; x: (B, ...); t: (B,).
    Return c_skip(t) * x + c_out(t) * net(x, t) with coefficients broadcast over non-batch dims."""
    # TODO
    raise NotImplementedError

def consistency_training_loss(online, target, x0, t_n, t_np1, z):
    """x0, z: (B, ...); t_n < t_np1: (B,). Build x_n = x0 + t_n z, x_np1 = x0 + t_np1 z.
    Return scalar mse(consistency_fn(online, x_np1, t_np1), sg[consistency_fn(target, x_n, t_n)])."""
    # TODO
    raise NotImplementedError
''', r'''
def consistency_coeffs(t, sigma_data=0.5, eps=0.002):
    """t: (B,) tensor. Return (c_skip, c_out), each (B,), as defined above."""
    c_skip = sigma_data**2 / ((t - eps) ** 2 + sigma_data**2)
    c_out = sigma_data * (t - eps) / torch.sqrt(sigma_data**2 + t**2)
    return c_skip, c_out

def consistency_fn(net, x, t, sigma_data=0.5, eps=0.002):
    """net(x, t) -> (B, ...) same shape as x; x: (B, ...); t: (B,).
    Return c_skip(t) * x + c_out(t) * net(x, t) with coefficients broadcast over non-batch dims."""
    c_skip, c_out = consistency_coeffs(t, sigma_data, eps)
    shape = (-1,) + (1,) * (x.dim() - 1)
    return c_skip.view(shape) * x + c_out.view(shape) * net(x, t)

def consistency_training_loss(online, target, x0, t_n, t_np1, z):
    """x0, z: (B, ...); t_n < t_np1: (B,). Build x_n = x0 + t_n z, x_np1 = x0 + t_np1 z.
    Return scalar mse(consistency_fn(online, x_np1, t_np1), sg[consistency_fn(target, x_n, t_n)])."""
    shape = (-1,) + (1,) * (x0.dim() - 1)
    x_np1 = x0 + t_np1.view(shape) * z
    x_n = x0 + t_n.view(shape) * z
    pred = consistency_fn(online, x_np1, t_np1)
    with torch.no_grad():
        tgt = consistency_fn(target, x_n, t_n)
    return F.mse_loss(pred, tgt)
'''),
    code(r'''
class ToyNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d + 1, d)
    def forward(self, x, t):
        return self.lin(torch.cat([x, t[:, None]], dim=1))

torch.manual_seed(0)
Dd = 6
online = ToyNet(Dd).double()
target = copy.deepcopy(online).requires_grad_(False)
x = torch.randn(4, Dd, dtype=torch.float64)

# boundary condition f(x, eps) = x exactly, regardless of the network
t_eps = torch.full((4,), 0.002, dtype=torch.float64)
assert same_values(consistency_fn(online, x, t_eps), x)
cs, co = consistency_coeffs(torch.tensor([0.002, 1.0, 80.0], dtype=torch.float64))
assert cs[0] == 1 and co[0] == 0 and cs[2] < 1e-4 and abs(float(co[2]) - 0.5) < 1e-3

# stop-grad placement: only online params get grads
x0, z = torch.randn(4, Dd, dtype=torch.float64), torch.randn(4, Dd, dtype=torch.float64)
t_n = torch.tensor([0.1, 0.5, 1.0, 2.0], dtype=torch.float64)
t_np1 = t_n * 1.5
with torch.no_grad():
    online.lin.weight.add_(0.1 * torch.randn_like(online.lin.weight))     # make online != target
loss = consistency_training_loss(online, target, x0, t_n, t_np1, z)
assert_shape(loss, ())
assert float(torch.as_tensor(loss).detach()) > 0
loss.backward()
assert online.lin.weight.grad is not None and online.lin.weight.grad.abs().sum() > 0
assert all(p.grad is None for p in target.parameters())
# same network and same time -> zero loss
assert float(torch.as_tensor(consistency_training_loss(target, target, x0, t_n, t_n, z)).detach()) == 0.0
# EMA target update (theta^- <- mu theta^- + (1-mu) theta)
with torch.no_grad():
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.lerp_(po, 1 - 0.95)
print("✅ consistency_coeffs / consistency_fn / consistency_training_loss")
'''),

    # ------------------------------------------------------------------ Latent diffusion
    md(r'''
# Part 7 · Latent diffusion: latent scaling factor

The diffusion noise schedule ($\alpha_t,\sigma_t$) is designed under the assumption of "unit-variance data". The variance of a VAE latent is arbitrary (the KL weight is tiny, so the latent std can be 5):
- SD v1's latent std ≈ 5.5 → `scaling_factor = 0.18215 ≈ 1/5.49`; SDXL 0.13025; SD3/Flux additionally subtract a `shift_factor`: $z' = (z - \text{shift})\cdot\text{scale}$.
- Computation: compute the **global** scalar std over the latents of a batch of training data, scale = 1/std (this is the image-LDM convention, and what is implemented below). Some video VAEs instead ship per-channel means/stds; either works if the exact same statistics are inverted before decoding, and the bug is mixing conventions. Divide it back out before decoding: $z=z'/\text{scale}+\text{shift}$.

**Why it matters (derivation).** The schedule's nominal SNR is $\mathrm{SNR}(t)=\alpha_t^2/\sigma_t^2$, the signal-to-noise power ratio *when the data has unit variance*. Suppose instead we diffuse a latent $\ell$ whose elements have std $s_\ell$, i.e. $\ell=s_\ell u$ with $\mathrm{Var}(u)=1$. Then $x_t=\alpha_t s_\ell u+\sigma_t\epsilon$ has signal power $\alpha_t^2s_\ell^2$ and noise power $\sigma_t^2$:
$$\mathrm{SNR}_{\text{eff}}(t)=\frac{\alpha_t^2s_\ell^2}{\sigma_t^2},\qquad\log\mathrm{SNR}_{\text{eff}} = \log\mathrm{SNR} + 2\log s_\ell$$
With $s_\ell=5$ the whole logSNR curve shifts **up** by $2\ln5\approx3.2$ (the SNR is multiplied by 25) at every $t$. Consequences:
1. samples in the "middle" of the schedule are barely corrupted, so the model rarely sees truly high-noise inputs during training;
2. at the last step, e.g. $\bar\alpha_{T}\approx4\times10^{-5}$ for the linear DDPM schedule, the nominal logSNR $\approx-10.1$ becomes $\approx-6.9$: the training distribution of $x_T$ still contains visible signal, but sampling starts from pure $\mathcal N(0,I)$, a train/test mismatch at the very first step;
3. this is the same family of problems as needing a shifted schedule at high resolution and zero-terminal-SNR.
Scaling the latent by $1/s_\ell$ restores $\log\mathrm{SNR}_{\text{eff}}=\log\mathrm{SNR}$. Worked check (the code below): at $\alpha=\sigma=1/\sqrt2$, $\mathrm{corr}(x_0,x_t)=\sqrt{\mathrm{SNR}/(1+\mathrm{SNR})}$, which is $0.707$ for unit-variance data and $\sqrt{25/26}=0.981$ for std 5.
'''),
    ex(r'''
def latent_shift_and_scale(latents):
    """latents: (N, C, H, W). Return (shift, scale) as 0-dim tensors: global mean and 1/global std
    (unbiased), so that (latents - shift) * scale has mean 0 and std 1."""
    # TODO
    raise NotImplementedError

def effective_log_snr(log_snr, data_std):
    """Return logSNR of alpha * x0 + sigma * eps when x0 has std data_std instead of 1."""
    # TODO
    raise NotImplementedError
''', r'''
def latent_shift_and_scale(latents):
    """latents: (N, C, H, W). Return (shift, scale) as 0-dim tensors: global mean and 1/global std
    (unbiased), so that (latents - shift) * scale has mean 0 and std 1."""
    flat = latents.reshape(-1)
    return flat.mean(), 1.0 / flat.std()

def effective_log_snr(log_snr, data_std):
    """Return logSNR of alpha * x0 + sigma * eps when x0 has std data_std instead of 1."""
    return log_snr + 2.0 * math.log(data_std)
'''),
    code(r'''
torch.manual_seed(0)
lat = torch.randn(64, 4, 8, 8, dtype=torch.float64) * 5.49 + 0.3
shift, scale = latent_shift_and_scale(lat)
zn = (lat - shift) * scale
assert abs(float(zn.mean())) < 1e-10 and abs(zn.std().item() - 1.0) < 1e-10
print(f"scale = {float(scale):.5f}  (SD v1 uses 0.18215)")
assert abs(float(scale) - 0.18215) < 0.005

# effective SNR shift, checked by sampling at alpha = sigma = 1/sqrt(2) (logSNR = 0)
a = s_ = 1 / math.sqrt(2)
for std in [1.0, 5.0]:
    x0 = torch.randn(200000, dtype=torch.float64) * std
    xt = a * x0 + s_ * torch.randn_like(x0)
    corr = torch.corrcoef(torch.stack([x0, xt]))[0, 1].item()
    snr = math.exp(effective_log_snr(0.0, std))
    print(f"data std {std}: effective logSNR = {effective_log_snr(0.0, std):.3f}, corr(x0, x_t) = {corr:.3f}")
    assert abs(corr - math.sqrt(snr / (1 + snr))) < 0.005
assert abs(effective_log_snr(0.0, 5.0) - 2 * math.log(5)) < 1e-12
print("✅ latent_shift_and_scale / effective_log_snr")
'''),

    # ------------------------------------------------------------------ Pitfalls + Q&A
    md(r'''
# Common pitfalls

1. **Inconsistent ELBO reduction**: recon uses `mean` while KL uses `sum` → the KL is weighted by the number of elements $D_x$ relative to the summed squared error ($D_x/2$ relative to the exact unit-variance Gaussian NLL). Sum both terms over the sample, average over the batch.
2. **Unconstrained logvar**: `exp(logvar)` overflows → NaN. Use clamp or softplus; the decoder outputs logits + `*_with_logits`.
3. **`Normal(...).sample()` instead of `rsample()`**: the gradient is silently cut, and the encoder receives only the KL gradient.
4. **VQ's STE written backwards**: `zq + (z - zq).detach()` has forward value $z$ (no quantization at all) and sends the gradient to the codebook; with the detach positions of codebook / commitment swapped, the codebook moves with weight β and the encoder with weight 1, the opposite of what is intended.
5. **Building an `(N, K, D)` tensor for VQ distances**: memory blows up; use the expanded matmul form.
6. **EMA codebook without Laplace smoothing**: unused codes divide by 0; after restarting a dead code, forgetting to reset its EMA statistics.
7. **GAN using `torch.log(torch.sigmoid(l))`**: for large |l|, `log(0)` = −inf; use `softplus` / `logsigmoid`.
8. **GP forgetting `create_graph=True`**: no gradient flows to D through the penalty (the loss cannot decrease and no error is raised); `alpha` shaped `(B,C,H,W)`; using BatchNorm in the critic.
9. **Spectral norm conv reshape** does not give the true spectral norm of the convolution operator; in eval mode `u` is not updated.
10. **FID**: imaginary part / NaN from `sqrtm`; biased vs unbiased covariance; FIDs at different N are not comparable; different Inception weights / resize methods change the result a lot (clean-fid).
11. **Inception Score's eps and the placement of the log**: `log(p+eps)`; getting the KL direction backwards.
12. **KID without removing the diagonal** → biased, always positive under the same distribution.
13. **LPIPS forgetting channel normalization** → dominated by large-magnitude layers; backbone not frozen.
14. **Consistency loss putting stopgrad on the online side**, or the target side using the larger noise.
15. **Latent scale bookkeeping**: forgetting to divide it back out before decoding; inverting with different statistics than were applied (global vs per-channel); changing the VAE without updating the scale.

# 🗣️ How to say it in the interview (general template)
> "Let me first pin down shapes and the reduction: per-sample sums, batch mean. I'll write the straightforward vectorized version, then test it against a closed form or a library reference in float64, and check the gradients go where I expect — for anything with detach or straight-through I'd rather prove it with a gradient test than argue it. Then I'll talk about numerical edge cases."
'''),
    md(r'''
# Interview follow-up Q&A

<details><summary>1. Why are VAE reconstructions blurry? How do you improve them?</summary>

A fixed-variance Gaussian likelihood = L2 loss, which takes the mean of a multimodal conditional distribution $p(x|z)$ → blur; the KL bottleneck also limits the information in $z$. Improvements: reduce β / learn the decoder variance, add perceptual (LPIPS) + adversarial loss (the VAEs of VQGAN / SD use L1 + LPIPS + PatchGAN + a tiny KL), a stronger decoder (but possible posterior collapse), or hand generation to a diffusion model on the latent so that the VAE only does high-fidelity compression.
</details>

<details><summary>2. What is the difference between the reparameterization trick and the score-function (REINFORCE) estimator? What about discrete latents?</summary>

Reparam: $\nabla_\phi \mathbb E_{\epsilon}[f(g_\phi(\epsilon))]$, a pathwise gradient with low variance, but it needs $f$ to be differentiable and the distribution to be reparameterizable (continuous). REINFORCE: $\mathbb E[f(z)\nabla\log q_\phi(z)]$, which works for any distribution / non-differentiable $f$, but has high variance and needs a baseline. For discrete latents: Gumbel-softmax (a biased continuous relaxation + temperature), straight-through (VQ, FSQ), REINFORCE.
</details>

<details><summary>3. What is the VQ-VAE commitment loss for? What β? What happens if you remove it?</summary>

The codebook moves only slowly via the codebook loss (or EMA); if encoder outputs are unconstrained they may grow without bound and jump back and forth between codes, making training unstable. Commitment keeps the encoder output close to the selected code. The paper uses β=0.25 and is not very sensitive in 0.1-2. Without it the encoder's norm drifts, the codebook cannot keep up, and utilization drops.
</details>

<details><summary>4. The STE gradient is "wrong"; why does it still work?</summary>

It approximates the Jacobian of $z_q$ w.r.t. $z$ by the identity. As long as $z$ and $z_q$ are close enough (which the commitment loss ensures), the decoder's gradient at $z_q$ is a good approximation of its gradient at $z$ (first-order Taylor). The bias causes codebook-utilization problems; improvements include the rotation trick, FSQ, Gumbel/soft VQ, etc.
</details>

<details><summary>5. Why does WGAN-GP penalize at interpolated points? Why can't it use BatchNorm?</summary>

By Kantorovich–Rubinstein duality the critic must be 1-Lipschitz, i.e. $\|\nabla D\|\le1$ everywhere. The optimal critic has gradient norm exactly 1 on the segments connecting pairs of the optimal coupling of $p_r$ and $p_g$ (Gulrajani et al., Prop. 1), so that is where the constraint is active; constraining the whole space is impossible, so we sample on segments between (independently drawn) real and fake points as a cheap proxy (see 3.2). BatchNorm makes each sample's output depend on the other samples in the batch, so $\nabla_{x_i}D$ is no longer a per-sample gradient and the meaning of the penalty is broken; use LayerNorm/InstanceNorm or no normalization.
</details>

<details><summary>6. Compare GP, R1, and spectral norm.</summary>

GP: a soft constraint, ‖∇‖→1, at interpolated points, needs double backprop (expensive). R1: only on real data, ‖∇‖→0, the default in the StyleGAN family, paired with lazy regularization to reduce the cost. Spectral norm: an architectural constraint making each dense layer ≈1-Lipschitz (approximately, since power iteration slightly *under*estimates $\sigma_1$, and for convs only the reshaped matrix is normalized, see 3.4), with nearly zero extra overhead (1 power iteration), but the product of per-layer bounds is a fairly loose upper bound for the whole network that may over-restrict capacity; BigGAN uses it in both G and D.
</details>

<details><summary>7. What are the limitations of FID? How do you evaluate video?</summary>

It assumes the features are Gaussian (only the first two moments); it is biased and depends on N; it depends on Inception features (ImageNet bias, sensitivity to resize/JPEG); a single number cannot separate fidelity from diversity (supplement with precision/recall). For video use FVD (I3D features, same formula), but it is not sensitive enough to temporal quality and favors single-frame appearance; for world models you also need to evaluate action controllability, long-horizon consistency, and interaction latency. For small samples use KID.
</details>

<details><summary>8. Why does the torch FID use eigh rather than eig directly on Σ1Σ2?</summary>

Σ1Σ2 is not symmetric; `torch.linalg.eig` returns complex numbers, is numerically unstable, and backpropagates poorly. It is similar to the symmetric PSD matrix $\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2}$ and has the same eigenvalues; `eigvalsh` is stable, real, batchable, and runs on GPU, and you just clamp negatives at the −1e-12 level.
</details>

<details><summary>9. What is the idea behind progressive distillation, consistency models, and DMD?</summary>

PD: regression target = teacher's two steps → student's one step, iteratively halving the step count; needs multiple training rounds, and quality drops when the step count is very small. CM: directly learn the map from an ODE trajectory to its starting point, with self-consistency + a boundary condition, for one/two-step generation; CT needs no teacher. DMD / adversarial distillation (ADD, LADD): do not require trajectory alignment but make the student's output distribution match the teacher / real distribution (the distribution-level KL gradient = the difference of two scores, or a GAN loss), usually with the best quality at 1-4 steps. Real-time interactive video has strict latency requirements and almost necessarily relies on such few-step methods + causal / autoregressive rollout training (self forcing, etc.).
</details>

<details><summary>10. Why is the KL weight of the VAE in latent diffusion so small? How do you choose the number of latent channels?</summary>

Latent diffusion needs **high-fidelity, invertible compression**, not a good prior to sample from, so the KL is only a light regularizer (~1e-6) that keeps the latent space from being unbounded / too irregular, and the scaling factor then brings the variance to 1. The channel count is a trade-off between reconstruction quality and generation difficulty: more channels reconstruct better, but the latent is "harder" to generate (SD 4 channels → SD3/Flux 16 channels + a larger diffusion model); a video VAE also compresses along the time dimension (e.g. 4×8×8) and needs causal convolutions to support autoregressive / streaming decoding.
</details>
'''),
]
