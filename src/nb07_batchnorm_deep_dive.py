from build import md, code, ex

CELLS = [
    md(r'''
# 07 · BatchNorm Deep Dive ⭐ (the classic interview question)

> "Implement or reason about a familiar machine learning operation, such as **batch normalization**" is one of the most common ML coding interview prompts.
> So this chapter is a **core** one. Goal: within 50 minutes, while talking, write a **correct, readable, tested** BatchNorm, and handle the interviewer's various "changing constraints" follow-ups.

**Learning goals**
1. Write BN forward with your eyes closed (both train / eval modes), for arbitrary dimensions `(N, C, *)`.
2. Match PyTorch's details exactly: biased var for normalization, unbiased var for updating running_var, the definition of `momentum`, `num_batches_tracked`, `momentum=None`.
3. Derive and implement BN backward by hand, and verify it with autograd / `gradcheck`.
4. Edge cases and numerics: batch=1, constant channels, catastrophic cancellation from large offsets, fp16 overflow.
5. Variant follow-ups: masked BN (variable-length sequences), SyncBN (merging distributed statistics), BN folding (fusing into conv at inference), channels-last.

**Estimated time**: 3–4 hours the first pass; redo it timed a few days later (goal: finish forward + running stats + tests within 25 minutes).
'''),
    code(r'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
print("torch", torch.__version__)
'''),
    md(r'''
## 0. Interview opening: clarify first, then start coding

When you get "Implement batch normalization", **spend 2–3 minutes asking questions first**; this itself earns points (the evaluation criterion: *clarifying the problem, inputs, outputs, and assumptions*).

| Question to ask | Why it matters | My default assumption (if they say it's up to you) |
|---|---|---|
| Input shape? `(N, D)` or `(N, C, H, W)`? | Determines the reduction axes | Write it generically as `(N, C, *)` |
| Forward only, or backward too? May I use autograd? | Determines the amount of work | Forward first, backward as a follow-up |
| Do we need both train / eval modes + running stats? | This is where BN is most error-prone | Yes |
| Is there a learnable `gamma/beta` (affine)? | | Yes, initialized to 1 / 0 |
| Numerics: what eps? dtype? | fp16 needs special handling | eps=1e-5, float32 |
| Must it match `nn.BatchNorm2d` exactly? | Determines biased vs unbiased var | Yes, match PyTorch |

### 🗣️ How to say it in the interview (English narration)
> "Before I start, let me confirm the input layout. I'll assume `x` is `(N, C, H, W)` and we normalize **per channel**, so statistics are reduced over the batch and spatial dimensions `(0, 2, 3)`. I'll implement training mode with batch statistics and an eval mode with running statistics, matching PyTorch's conventions. Does that sound right?"
'''),
    md(r'''
## 1. The formula and "which axes to reduce over"

**Notation.** The input is $x\in\mathbb R^{N\times C\times H\times W}$ (batch $N$, channels $C$, spatial $H\times W$; for other layouts replace $H\cdot W$ by the product of all spatial sizes). For a channel $c$ let

$$\mathcal S_c=\{(n,c,h,w):\ 0\le n<N,\ 0\le h<H,\ 0\le w<W\},\qquad m=|\mathcal S_c|=N\cdot H\cdot W .$$

So every channel owns $m$ scalars, and one index $i\in\mathcal S_c$ stands for a triple $(n,h,w)$. The learnable parameters are $\gamma,\beta\in\mathbb R^{C}$ (one scale and one shift per channel), and $\epsilon>0$ is a small constant (PyTorch default $10^{-5}$).

**Training mode** (statistics are computed from the current batch, so they are functions of $x$). For each channel $c$:

$$\mu_c = \frac{1}{m}\sum_{i \in \mathcal{S}_c} x_i,\qquad \sigma_c^2 = \frac{1}{m}\sum_{i \in \mathcal{S}_c}(x_i-\mu_c)^2 \quad(\text{biased: divide by } m,\ \text{not } m-1)$$

$$\hat{x}_i = \frac{x_i-\mu_c}{\sqrt{\sigma_c^2+\epsilon}},\qquad y_i = \gamma_c\,\hat{x}_i + \beta_c\qquad (i\in\mathcal S_c).$$

Shapes: $\mu,\sigma^2\in\mathbb R^{C}$ (stored as `(1, C, 1, 1)` with `keepdim=True` so they broadcast), $\hat x, y\in\mathbb R^{N\times C\times H\times W}$.

Two facts you will use again and again, both immediate from the definitions:
1. $\sum_{i\in\mathcal S_c}\hat x_i = \frac{1}{\sqrt{\sigma_c^2+\epsilon}}\sum_i (x_i-\mu_c) = 0$ (the deviations from a mean sum to zero).
2. $\frac1m\sum_{i\in\mathcal S_c}\hat x_i^2 = \frac{\sigma_c^2}{\sigma_c^2+\epsilon}$, which is $1$ up to a relative error $\epsilon/(\sigma_c^2+\epsilon)$. So with $\gamma=1,\beta=0$ every channel of the output has mean exactly $0$ and (biased) variance just below $1$.

```
x: (N, C, H, W)
BatchNorm   : reduce over (N, H, W)  -> stats shape (C,)        one set of statistics per channel
LayerNorm   : reduce over (C, H, W)  -> stats shape (N,)        one set per sample
InstanceNorm: reduce over (H, W)     -> stats shape (N, C)
GroupNorm   : reduce over (C/G, H, W)-> stats shape (N, G)
```

**Running statistics (PyTorch convention, must be memorized):**

$$\text{running\_mean} \leftarrow (1-\text{momentum})\cdot\text{running\_mean} + \text{momentum}\cdot\mu_B$$
$$\text{running\_var} \leftarrow (1-\text{momentum})\cdot\text{running\_var} + \text{momentum}\cdot\underbrace{\sigma_B^2\cdot\tfrac{m}{m-1}}_{\text{unbiased}}$$

- Note that PyTorch's `momentum=0.1` is the **weight of the new value** (the opposite of the optimizer's momentum!).
- **Normalize with the biased var, update running_var with the unbiased var** — a classic interview detail (derived in §1.2).
- With `momentum=None`, use a cumulative moving average: factor = `1 / num_batches_tracked` (derived in §1.3).
- Eval mode: normalize with running_mean / running_var, and **do not update** any buffer. In eval mode $\mu,\sigma^2$ are constants, not functions of $x$; this is what changes the backward (§5.5).
'''),
    md(r'''
### 1.1 Worked example: compute a tiny example by hand (use this kind of example to test in the interview)
'''),
    code(r'''
x = torch.tensor([[1., 2.], [3., 6.]])   # (N=2, D=2)
# channel 0: values [1, 3] -> mean 2, biased var 1
# channel 1: values [2, 6] -> mean 4, biased var 4
mean = x.mean(0)
var = x.var(0, unbiased=False)
xhat = (x - mean) / torch.sqrt(var + 0.0)   # eps=0 only to make the hand computation easy
print(mean, var)
print(xhat)   # each column should be [-1, 1]
ref = F.batch_norm(x, None, None, training=True, eps=1e-12)   # newer PyTorch requires eps > 0
print(ref)
'''),
    md(r'''
### 1.2 Why biased variance to normalize, but unbiased variance for running_var

The two variances answer two different questions.

**(a) Normalization is a deterministic transformation of the batch you have.** The goal is that the output of this very batch is standardized. With the biased $\sigma^2$ (divide by $m$), fact 2 above gives $\frac1m\sum\hat x_i^2=\sigma^2/(\sigma^2+\epsilon)\approx 1$. With the unbiased one (divide by $m-1$) you would get $\frac{m-1}{m}\cdot\frac{\sigma^2}{\sigma^2+\epsilon}$, which is not $1$ for small $m$. The biased variance is also the maximum-likelihood estimate under a Gaussian, and the backward formula in §5 assumes it (using $m-1$ there is Bug C of Exercise 8.5).

**(b) running_var is an estimator** of the population variance $\sigma_*^2$ that eval mode will use. Here bias matters. Assume the $m$ values of one channel, $x_1,\dots,x_m$, are i.i.d. with mean $\mu_*$ and variance $\sigma_*^2$, and let $\bar x=\frac1m\sum_i x_i$.

1. Write $x_i-\mu_* = (x_i-\bar x) + (\bar x-\mu_*)$, square and sum over $i$:
$$\sum_i (x_i-\mu_*)^2 = \sum_i (x_i-\bar x)^2 + 2(\bar x-\mu_*)\underbrace{\sum_i (x_i-\bar x)}_{=0} + m(\bar x-\mu_*)^2 .$$
2. Rearrange: $\sum_i (x_i-\bar x)^2 = \sum_i (x_i-\mu_*)^2 - m(\bar x-\mu_*)^2$.
3. Take expectations. $\mathbb E(x_i-\mu_*)^2=\sigma_*^2$, and by independence $\mathbb E(\bar x-\mu_*)^2=\operatorname{Var}(\bar x)=\sigma_*^2/m$. Hence
$$\mathbb E\Big[\sum_i (x_i-\bar x)^2\Big] = m\sigma_*^2 - m\cdot\frac{\sigma_*^2}{m} = (m-1)\,\sigma_*^2 .$$
4. Therefore $\mathbb E[\sigma_B^2]=\frac{m-1}{m}\sigma_*^2$ (biased low: the sample mean is fitted to the same data, so the deviations around it are systematically too small), while $\frac{m}{m-1}\sigma_B^2$ has expectation exactly $\sigma_*^2$ (Bessel's correction).

Caveats worth saying out loud:
- In a conv layer the $m=N\cdot H\cdot W$ values are **not** independent (neighbouring pixels are correlated), so the i.i.d. assumption is violated and the correction is a convention. For typical sizes it is negligible ($m=32\cdot56\cdot56\Rightarrow m/(m-1)\approx 1+10^{-5}$); it matters for `BatchNorm1d` on small batches ($m=8\Rightarrow 8/7\approx1.14$).
- An unbiased $\sigma^2$ does not make $1/\sqrt{\sigma^2+\epsilon}$ unbiased ($x\mapsto 1/\sqrt{x}$ is convex, so by Jensen $\mathbb E[1/\sqrt{\hat\sigma^2}]\ge 1/\sqrt{\mathbb E\hat\sigma^2}$). Train and eval normalizations therefore never match exactly; this is one source of the train/eval gap at small batch sizes.

### 1.3 The momentum convention, unrolled

Let $v_t$ be the batch statistic at step $t$ and $\alpha=$ `momentum`. PyTorch's update $r_t=(1-\alpha)r_{t-1}+\alpha v_t$ is an exponential moving average. Unrolling the recursion $t$ times:

$$r_t=(1-\alpha)^t r_0+\alpha\sum_{k=1}^{t}(1-\alpha)^{t-k}v_k .$$

- The weights $\alpha(1-\alpha)^{t-k}$ decay geometrically into the past and sum to $1-(1-\alpha)^t$; the initial value $r_0$ keeps the remaining weight $(1-\alpha)^t$. With $\alpha=0.1$ that weight drops below $10\%$ after $t=22$ steps ($0.9^{22}\approx0.098$), and the average age of the information is $\sum_{j\ge0} j\,\alpha(1-\alpha)^j=(1-\alpha)/\alpha=9$ steps. So a larger `momentum` means a **shorter** memory.
- Keras/TF writes $r\leftarrow\rho\,r+(1-\rho)v$ with default $\rho=0.99$: the same EMA with $\alpha=1-\rho=0.01$. Porting a model requires `momentum_torch = 1 - momentum_keras`.
- Since each $v_k$ (the unbiased variance) has expectation $\sigma_*^2$ and the weights on the $v_k$ sum to $1-(1-\alpha)^t\to1$, running_var is asymptotically unbiased if the distribution were stationary. In reality the weights change during training, so the EMA lags behind the current network; that is why "recompute BN statistics after training" (a pass with `momentum=None`) can help.

**`momentum=None` gives the exact cumulative mean.** PyTorch then uses $\alpha_t=1/t$ with $t=$ `num_batches_tracked` (incremented before the update). Claim: $r_t=\frac1t\sum_{k=1}^t v_k$. Proof by induction: at $t=1$, $\alpha_1=1$ so $r_1=v_1$ ($r_0$ is discarded). If $r_{t-1}=\frac{1}{t-1}\sum_{k<t}v_k$, then
$r_t=\big(1-\tfrac1t\big)r_{t-1}+\tfrac1t v_t=\tfrac{t-1}{t}\cdot\tfrac{1}{t-1}\sum_{k<t}v_k+\tfrac1t v_t=\tfrac1t\sum_{k\le t}v_k$. $\blacksquare$
'''),
    code(r'''
# Worked check of 1.2 and 1.3 (plain torch, independent of the exercises)
torch.manual_seed(0)
m, trials = 5, 200_000
samples = torch.randn(trials, m, dtype=torch.float64) * 2.0        # population variance 4
print("E[biased var]   ~", samples.var(1, unbiased=False).mean().item(), " theory:", (m - 1) / m * 4)
print("E[unbiased var] ~", samples.var(1, unbiased=True).mean().item(), " theory:", 4.0)

# momentum=None is the exact running mean of the batch statistics
v = torch.tensor([3.0, 5.0, 10.0, 2.0])
r = torch.tensor(123.0)                      # arbitrary initial value: it gets weight 0
for t, vt in enumerate(v, start=1):
    r = (1 - 1 / t) * r + (1 / t) * vt
assert abs(r.item() - v.mean().item()) < 1e-6
# momentum=0.1: unrolled closed form equals the recursion
alpha, r0, r = 0.1, 1.0, 1.0
for vt in v.tolist():
    r = (1 - alpha) * r + alpha * vt
closed = (1 - alpha) ** 4 * r0 + alpha * sum((1 - alpha) ** (4 - k) * vk for k, vk in enumerate(v.tolist(), start=1))
assert abs(r - closed) < 1e-12
print("✅ estimator bias and EMA formulas check out")
'''),
    md(r'''
## 2. Forward (training mode, functional)

### Exercise 2.1 — `(N, D)` input
`F.batch_norm` / `nn.BatchNorm*` are not allowed; use only basic tensor ops.
'''),
    ex(r'''
def batchnorm_forward_2d(x, gamma, beta, eps=1e-5):
    """Training-mode BN for x: (N, D).
    gamma, beta: (D,). Returns y: (N, D), using biased batch variance.
    """
    # TODO
    raise NotImplementedError
''', r'''
def batchnorm_forward_2d(x, gamma, beta, eps=1e-5):
    """Training-mode BN for x: (N, D).
    gamma, beta: (D,). Returns y: (N, D), using biased batch variance.
    """
    mean = x.mean(dim=0)                                  # (D,)
    var = ((x - mean) ** 2).mean(dim=0)                   # (D,) biased
    xhat = (x - mean) / torch.sqrt(var + eps)             # (N, D) broadcast
    return gamma * xhat + beta
'''),
    code(r'''
# tests
x = torch.randn(16, 5) * 3 + 2
g, b = torch.randn(5), torch.randn(5)
assert_close(batchnorm_forward_2d(x, g, b), F.batch_norm(x, None, None, g, b, training=True, eps=1e-5))
y = batchnorm_forward_2d(x, torch.ones(5), torch.zeros(5))
assert_close(y.mean(0), torch.zeros(5), atol=1e-5, rtol=0)
assert_close(y.var(0, unbiased=False), torch.ones(5), atol=1e-3, rtol=0)
print("✅ batchnorm_forward_2d")
'''),
    md(r'''
### Exercise 2.2 — generic `(N, C, *)`: 1D sequence / 2D image / 3D video

Idea: reduction axes = all axes except dim 1; the parameters must be reshaped to `(1, C, 1, 1, ...)` to broadcast correctly.

⚠️ Common pitfall: writing `x * gamma` directly, where `gamma` is `(C,)`, aligns it with the **last dim** (W), not C! When `W == C` it doesn't even raise an error — a silent bug.
'''),
    ex(r'''
def batchnorm_forward_nd(x, gamma, beta, eps=1e-5):
    """Training-mode BN for x: (N, C, *spatial) with any number of spatial dims (incl. zero).
    gamma, beta: (C,). Returns (y, mean, var_biased) where mean/var have shape (C,).
    """
    # TODO
    raise NotImplementedError
''', r'''
def batchnorm_forward_nd(x, gamma, beta, eps=1e-5):
    """Training-mode BN for x: (N, C, *spatial) with any number of spatial dims (incl. zero).
    gamma, beta: (C,). Returns (y, mean, var_biased) where mean/var have shape (C,).
    """
    assert x.dim() >= 2, "need at least (N, C)"
    C = x.shape[1]
    dims = [0] + list(range(2, x.dim()))                 # all but channel
    shape = [1, C] + [1] * (x.dim() - 2)                  # for broadcasting params
    mean = x.mean(dim=dims, keepdim=True)
    var = ((x - mean) ** 2).mean(dim=dims, keepdim=True)  # two-pass, biased
    xhat = (x - mean) * torch.rsqrt(var + eps)
    y = xhat * gamma.view(shape) + beta.view(shape)
    return y, mean.view(C), var.view(C)
'''),
    code(r'''
# tests: 2D (N,C), 1D seq (N,C,L), image (N,C,H,W), video (N,C,T,H,W)
for shape in [(8, 4), (8, 4, 10), (8, 4, 5, 6), (2, 4, 3, 5, 6)]:
    x = torch.randn(*shape) * 2 - 1
    g, b = torch.randn(4), torch.randn(4)
    y, m, v = batchnorm_forward_nd(x, g, b)
    assert_close(y, F.batch_norm(x, None, None, g, b, training=True))
    assert m.shape == (4,) and v.shape == (4,)
# the W == C silent-broadcast trap: our version must still be right
x = torch.randn(3, 4, 4, 4)
g, b = torch.randn(4), torch.randn(4)
assert_close(batchnorm_forward_nd(x, g, b)[0], F.batch_norm(x, None, None, g, b, training=True))
print("✅ batchnorm_forward_nd")
'''),
    md(r'''
### 🗣️ How to say it in the interview
> "I'll compute the reduction dims as every dim except the channel dim. I use `keepdim=True` so the mean broadcasts back against `x` without manual reshapes, and I reshape gamma and beta to `(1, C, 1, 1)` — if I broadcast a `(C,)` vector directly it would align with the **last** axis, which is a silent bug when `W == C`."
'''),
    md(r'''
## 3. The full `nn.Module`: train / eval + running stats

### Exercise 3.1 — running stats update formula (written as a pure function, easy to test)
'''),
    ex(r'''
def update_running_stats(running_mean, running_var, batch_mean, batch_var_biased, n, momentum):
    """Return NEW (running_mean, running_var) following PyTorch's convention.
    n = number of elements per channel used for the batch stats (N*H*W).
    momentum: weight of the NEW observation. running_var uses the UNBIASED batch var.
    """
    # TODO
    raise NotImplementedError
''', r'''
def update_running_stats(running_mean, running_var, batch_mean, batch_var_biased, n, momentum):
    """Return NEW (running_mean, running_var) following PyTorch's convention.
    n = number of elements per channel used for the batch stats (N*H*W).
    momentum: weight of the NEW observation. running_var uses the UNBIASED batch var.
    """
    unbiased = batch_var_biased * n / (n - 1)
    new_mean = (1 - momentum) * running_mean + momentum * batch_mean
    new_var = (1 - momentum) * running_var + momentum * unbiased
    return new_mean, new_var
'''),
    code(r'''
# tests vs F.batch_norm's in-place running stat update
x = torch.randn(6, 3, 4, 4) + 5
rm, rv = torch.zeros(3), torch.ones(3)
F.batch_norm(x, rm, rv, training=True, momentum=0.1)          # updates rm, rv in place
m = x.mean((0, 2, 3)); v = x.var((0, 2, 3), unbiased=False)
nm, nv = update_running_stats(torch.zeros(3), torch.ones(3), m, v, n=6 * 4 * 4, momentum=0.1)
assert_close(nm, rm); assert_close(nv, rv)
print("✅ update_running_stats")
'''),
    md(r'''
### Exercise 3.2 — `MyBatchNorm` (the full form you are most likely to be asked to write in the interview)

Requirements:
- `__init__(num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)`
- Parameters `weight` / `bias` (`nn.Parameter`), buffers `running_mean` / `running_var` / `num_batches_tracked` (use `register_buffer`, so the `state_dict` can be loaded to and from `nn.BatchNorm2d`, and `.to(device)` moves them along).
- When `self.training` is True: normalize with batch stats + update running stats (update under `torch.no_grad()`, so it does not enter the computation graph).
- `momentum=None`: cumulative average, factor = `1 / num_batches_tracked`.
- eval: use running stats; if `track_running_stats=False`, eval also uses batch stats.
- If each channel has only 1 value during training (`N*H*W == 1`), `raise ValueError` like PyTorch (unbiased var would divide by 0).
'''),
    ex(r'''
class MyBatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        # TODO: parameters + buffers
        raise NotImplementedError

    def forward(self, x):
        """x: (N, C, *). Returns same shape."""
        # TODO
        raise NotImplementedError
''', r'''
class MyBatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self.num_features, self.eps, self.momentum = num_features, eps, momentum
        self.affine, self.track_running_stats = affine, track_running_stats
        if affine:
            self.weight = nn.Parameter(torch.ones(num_features))
            self.bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        if track_running_stats:
            self.register_buffer("running_mean", torch.zeros(num_features))
            self.register_buffer("running_var", torch.ones(num_features))
            self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))
        else:
            self.register_buffer("running_mean", None)
            self.register_buffer("running_var", None)
            self.register_buffer("num_batches_tracked", None)

    def forward(self, x):
        """x: (N, C, *). Returns same shape."""
        if x.dim() < 2 or x.shape[1] != self.num_features:
            raise ValueError(f"expected (N, {self.num_features}, *), got {tuple(x.shape)}")
        C = self.num_features
        dims = [0] + list(range(2, x.dim()))
        shape = [1, C] + [1] * (x.dim() - 2)
        use_batch_stats = self.training or not self.track_running_stats

        if use_batch_stats:
            n = x.numel() // C
            if self.training and n <= 1:
                raise ValueError("Expected more than 1 value per channel when training")
            mean = x.mean(dim=dims)
            var = ((x - mean.view(shape)) ** 2).mean(dim=dims)     # biased, used to normalize
            if self.training and self.track_running_stats:
                with torch.no_grad():
                    self.num_batches_tracked += 1
                    f = (1.0 / self.num_batches_tracked.item()) if self.momentum is None else self.momentum
                    self.running_mean.mul_(1 - f).add_(f * mean)
                    self.running_var.mul_(1 - f).add_(f * var * n / (n - 1))
        else:
            mean, var = self.running_mean, self.running_var

        y = (x - mean.view(shape)) * torch.rsqrt(var.view(shape) + self.eps)
        if self.affine:
            y = y * self.weight.view(shape) + self.bias.view(shape)
        return y
'''),
    code(r'''
# tests: match nn.BatchNorm2d over several train steps, then eval; also momentum=None and state_dict compat
def compare(momentum, steps=4):
    torch.manual_seed(1)
    mine, ref = MyBatchNorm(3, momentum=momentum), nn.BatchNorm2d(3, momentum=momentum)
    with torch.no_grad():
        w, b = torch.randn(3), torch.randn(3)
        mine.weight.copy_(w); mine.bias.copy_(b); ref.weight.copy_(w); ref.bias.copy_(b)
    for _ in range(steps):
        x = torch.randn(5, 3, 4, 4) * 2 + 3
        assert_close(mine(x), ref(x))
    assert_close(mine.running_mean, ref.running_mean)
    assert_close(mine.running_var, ref.running_var)
    assert mine.num_batches_tracked.item() == ref.num_batches_tracked.item() == steps
    mine.eval(); ref.eval()
    x = torch.randn(2, 3, 4, 4)
    assert_close(mine(x), ref(x))
    rm_before = mine.running_mean.clone(); mine(x)
    assert same_values(mine.running_mean, rm_before), "eval must not update running stats"
    return mine

m = compare(0.1)
compare(None)
# state_dict compatible with nn.BatchNorm2d
ref = nn.BatchNorm2d(3); ref.load_state_dict(m.state_dict())
# gradients flow to x, weight, bias
m.train(); x = torch.randn(4, 3, 2, 2, requires_grad=True)
m(x).pow(2).sum().backward()
assert x.grad is not None and m.weight.grad is not None and m.bias.grad is not None
# batch-of-one error
try:
    MyBatchNorm(3)(torch.randn(1, 3)); raise AssertionError("should have raised")
except ValueError:
    pass
# (N, C) input also works (BatchNorm1d semantics)
b1 = MyBatchNorm(5); r1 = nn.BatchNorm1d(5); xx = torch.randn(7, 5)
assert_close(b1(xx), r1(xx))
print("✅ MyBatchNorm matches nn.BatchNorm1d/2d")
'''),
    md(r'''
### ⚠️ Common pitfalls (Module version)
1. Running stats update not under `no_grad` → the computation graph grows without bound / memory leak.
2. running_var uses the biased var (doesn't match PyTorch), or normalization uses the unbiased var.
3. `momentum` direction reversed: `running = momentum * running + (1-momentum) * batch` ❌.
4. Using a plain attribute `self.running_mean = torch.zeros(C)` instead of `register_buffer` → `.cuda()` doesn't move it and it is not in the `state_dict`.
5. Forgetting to switch to eval mode (`model.eval()`): at inference the batch stats depend on the batch composition, and with batch=1 it blows up outright.
6. Updating running stats with `self.running_mean = ...` (rebinding) instead of in-place — usually works inside a module too, but it breaks buffer sharing / DDP broadcast etc.; in-place is safer.
'''),
    md(r'''
## 4. Edge cases and numerical behavior

The interviewer's evaluation criterion verbatim: *"Ability to reason about shapes, edge cases, numerical behavior"*. You should bring up the following **proactively**:

| Case | Symptom | Response |
|---|---|---|
| A channel is constant (var=0) | $\hat{x} = 0/\sqrt{\epsilon} = 0$, output = $\beta$ | eps guarantees no division by 0; correct behavior |
| `N*H*W == 1` (training) | unbiased var divides by 0; everything is 0 after normalization | raise an error / use GroupNorm |
| `N*H*W == 2` (e.g. `BatchNorm1d`, N=2) | the two deviations are $\pm d$, so $\hat x=\pm d/\sqrt{d^2+\epsilon}\approx\pm1$ whatever the input; output ≈ $\beta\pm\gamma$ and $dx\approx0$ (§5.3) | avoid; the layer carries almost no information |
| Very small batch (N=2) | noisy statistics, large train/eval gap | GroupNorm / LayerNorm, or SyncBN |
| Data with a large offset (x ≈ 1e4 + noise) | `E[x²]-E[x]²` catastrophic cancellation, var may be negative → NaN | two-pass or Welford |
| fp16 input | `sum` overflows 65504; insufficient variance precision | accumulate statistics in fp32 (this is what PyTorch/cuDNN does) |
| Input contains NaN/Inf | the whole channel is contaminated, and so are the running stats | check upstream; `torch.isfinite` |
'''),
    md(r'''
### Exercise 4.1 — demonstrate the catastrophic cancellation of one-pass variance
Implement `var_one_pass(x)` (using $E[x^2]-E[x]^2$) and `var_two_pass(x)`, and compare them in float32 with offset=1e4.

**Why the one-pass formula fails (an error estimate).** Both formulas are algebraically equal: $\frac1m\sum(x_i-\bar x)^2=\frac1m\sum x_i^2-\bar x^2$. The difference is what gets rounded. Let $u\approx 6\times10^{-8}$ be the float32 unit roundoff (the relative error of one rounding), and let the data be $x\approx\mu+\text{noise}$ with noise std $\sigma\ll|\mu|$.
1. One-pass: $E[x^2]\approx\mu^2+\sigma^2$ is stored with an absolute error of order $u\,\mu^2$, and so is $\bar x^2\approx\mu^2$. Their difference, the true variance $\sigma^2$, therefore carries an absolute error of order $u\,\mu^2$, i.e. a **relative** error of order $u\,(\mu/\sigma)^2$. For $\mu=10^4,\sigma=1$ that is $6\times10^{-8}\cdot10^{8}\approx 6$: the result is noise and may even be negative (then `sqrt` gives NaN). This is catastrophic cancellation: subtracting two nearly equal large numbers keeps mostly their rounding errors.
2. Two-pass: $\bar x$ is computed with some small error $\delta$; the deviations $x_i-\bar x$ are of size $\sigma$, so they and their squares are computed with small relative error. The mean error only adds $\delta^2$, because $\frac1m\sum(x_i-\bar x-\delta)^2=\sigma_B^2+\delta^2$ (the cross term vanishes since $\sum(x_i-\bar x)=0$). The cost is reading the data twice ($2m$ instead of $m$ reads per channel); Welford's online update gets comparable stability in one pass.
'''),
    ex(r'''
def var_one_pass(x):
    """Biased variance of 1-D tensor via E[x^2] - E[x]^2 (numerically BAD)."""
    # TODO
    raise NotImplementedError

def var_two_pass(x):
    """Biased variance of 1-D tensor via mean((x - mean)^2) (numerically good)."""
    # TODO
    raise NotImplementedError
''', r'''
def var_one_pass(x):
    """Biased variance of 1-D tensor via E[x^2] - E[x]^2 (numerically BAD)."""
    return (x * x).mean() - x.mean() ** 2

def var_two_pass(x):
    """Biased variance of 1-D tensor via mean((x - mean)^2) (numerically good)."""
    mu = x.mean()
    return ((x - mu) ** 2).mean()
'''),
    code(r'''
torch.manual_seed(0)
noise = torch.randn(10_000, dtype=torch.float64)
true_var = noise.var(unbiased=False).item()
for offset in [0.0, 1e2, 1e4]:
    x32 = (noise + offset).float()
    print(f"offset={offset:>8}: true={true_var:.5f}  one-pass={var_one_pass(x32).item():.5f}  two-pass={var_two_pass(x32).item():.5f}")
x32 = (noise + 1e4).float()
assert abs(var_two_pass(x32).item() - true_var) < 1e-2
assert abs(var_one_pass(x32).item() - true_var) > 1e-2, "one-pass should be visibly wrong here"
print("✅ catastrophic cancellation demonstrated")
'''),
    md(r'''
### Exercise 4.2 — mixed precision: fp16 input, fp32 statistics
`x` is float16. Upcast the computation to float32, then cast back to float16 at the end. Also see how a naive fp16 `sum` overflows to `inf`.
'''),
    ex(r'''
def batchnorm_train_mixed(x_half, gamma, beta, eps=1e-5):
    """x_half: (N, C, *) float16; gamma/beta float32 (C,). Return float16 output.
    Statistics must be computed in float32."""
    # TODO
    raise NotImplementedError
''', r'''
def batchnorm_train_mixed(x_half, gamma, beta, eps=1e-5):
    """x_half: (N, C, *) float16; gamma/beta float32 (C,). Return float16 output.
    Statistics must be computed in float32."""
    y, _, _ = batchnorm_forward_nd(x_half.float(), gamma.float(), beta.float(), eps)
    return y.to(x_half.dtype)
'''),
    code(r'''
x = (torch.randn(64, 2, 32, 32) * 3 + 10).half()     # 65536 values / channel around 10
print("naive fp16 sum:", x[:, 0].sum(dtype=torch.float16).item(), " (fp16 max =", torch.finfo(torch.float16).max, ")")
g, b = torch.ones(2), torch.zeros(2)
y = batchnorm_train_mixed(x, g, b)
assert y.dtype == torch.float16 and torch.isfinite(y).all()
ref = F.batch_norm(x.float(), None, None, g, b, training=True).half()
assert_close(y, ref, atol=2e-3, rtol=2e-3)
print("✅ mixed-precision BN")
'''),
    md(r'''
### Exercise 4.3 — constant channel and eps
Predict: if all values of some channel equal 7, with `gamma=2, beta=0.5`, what is the output? Answer verbally first, then run the code to verify.
<details><summary>Answer</summary>

$x-\mu = 0$, so $\hat{x}=0/\sqrt{0+\epsilon}=0$, and the output is all $\beta = 0.5$. The role of eps is to avoid 0/0 = NaN. With eps=0 you get NaN.
</details>
'''),
    code(r'''
x = torch.randn(4, 2, 3, 3); x[:, 1] = 7.0
y, _, v = batchnorm_forward_nd(x, torch.tensor([1.0, 2.0]), torch.tensor([0.0, 0.5]))
print("var of constant channel:", v[1].item())
assert_close(y[:, 1], torch.full_like(y[:, 1], 0.5))
y0, _, _ = batchnorm_forward_nd(x, torch.ones(2), torch.zeros(2), eps=0.0)
print("eps=0 -> contains NaN:", torch.isnan(y0[:, 1]).any().item())
print("✅ constant channel -> beta")
'''),
    md(r'''
## 5. Backward (derive by hand + implement)

The interviewer is likely to follow up: "Can you derive the gradient w.r.t. x?" Remember the **three paths**: $x$ affects $\hat{x}$ directly, and also indirectly through $\mu$ and $\sigma^2$. This section derives everything with no skipped algebra; Exercises 5.1 and 5.2 then turn each form into code.

### 5.0 Setup: one channel is enough

**Assumptions.** Training mode (so $\mu,\sigma^2$ are functions of $x$), biased variance, $\epsilon>0$ inside the square root, and the upstream gradient $g=\partial L/\partial y$ is given (same shape as $y$). For any intermediate quantity $z$ we write $dz := \partial L/\partial z$, the **total** derivative of the scalar loss $L$ with respect to $z$; it always has the shape of $z$.

**Reduction to one channel.** Flatten `(N, C, *)` to a matrix of shape $(m, C)$, one row per position $(n,h,w)$ and one column per channel, $m=N\cdot H\cdot W$. The statistics and the output of column $c$ depend only on column $c$, so the Jacobian $\partial y/\partial x$ is block-diagonal over channels. It suffices to derive the gradient for **one column** and apply the formula column-wise. For one channel, $x,\hat x,y,g\in\mathbb R^m$ and $\mu,\sigma^2,s,\gamma,\beta$ are scalars, where

$$s := (\sigma^2+\epsilon)^{-1/2}$$

is the inverse standard deviation (`inv_std` or `rstd` in code).

**Computational graph** (shapes for one channel and for the whole layer):

| node | definition | depends on | shape, one channel | shape, whole layer |
|---|---|---|---|---|
| $x$ | input | – | $(m)$ | $(m, C)$ |
| $\mu$ | $\frac1m\sum_j x_j$ | $x$ | scalar | $(C)$ |
| $\sigma^2$ | $\frac1m\sum_j (x_j-\mu)^2$ | $x,\ \mu$ | scalar | $(C)$ |
| $\hat x$ | $\hat x_j=(x_j-\mu)\,(\sigma^2+\epsilon)^{-1/2}$ | $x,\ \mu,\ \sigma^2$ | $(m)$ | $(m, C)$ |
| $y$ | $y_j=\gamma\hat x_j+\beta$ | $\hat x,\ \gamma,\ \beta$ | $(m)$ | $(m, C)$; $\gamma,\beta$: $(C)$ |

```
          +-------------- path 1: direct ---------------+
          |                                             v
   x -----+--> mu ------------- path 2 --------------> xhat --> y --> L
          |     |  (mu -> sigma^2 has zero weight)      ^       ^
          +-----+--> sigma^2 ----- path 3 --------------+     gamma, beta
```

**Local derivatives** (each one holds the node's other inputs fixed):

$$\frac{\partial \hat x_j}{\partial x_i}\Big|_{\mu,\sigma^2}=s\,\delta_{ij},\qquad
\frac{\partial \hat x_j}{\partial \mu}=-s,\qquad
\frac{\partial \hat x_j}{\partial \sigma^2}=(x_j-\mu)\cdot\big(-\tfrac12\big)(\sigma^2+\epsilon)^{-3/2}=-\tfrac12 s^3(x_j-\mu),$$

$$\frac{\partial \sigma^2}{\partial x_i}\Big|_{\mu}=\frac{2}{m}(x_i-\mu),\qquad
\frac{\partial \sigma^2}{\partial \mu}=-\frac{2}{m}\sum_j (x_j-\mu)=0,\qquad
\frac{\partial \mu}{\partial x_i}=\frac1m .$$

Why $\partial\sigma^2/\partial\mu=0$: the deviations from a mean sum to zero. Equivalently, $\mu$ is the minimizer of $c\mapsto\frac1m\sum_j(x_j-c)^2$, so the derivative of that function at $c=\mu$ is zero.

**Backprop rule.** Visit the nodes in reverse topological order ($y\to\hat x\to\sigma^2\to\mu\to x$). The total derivative of a node is the sum, over all of its children, of (child's total derivative) × (local derivative of the child w.r.t. the node).

### 5.1 The five staged steps

1. **Parameters.** $y_j=\gamma\hat x_j+\beta$, and both $\gamma$ and $\beta$ feed **every** $y_j$, so their gradients sum over all $m$ children:
$$d\beta=\sum_j g_j,\qquad d\gamma=\sum_j g_j\,\hat x_j .$$
For the whole layer this is a sum over all rows of column $c$, i.e. over the batch **and** the spatial positions; the results have shape $(C)$.
2. **Normalized input.** $\hat x_j$ has one child, $y_j$: $\ d\hat x_j=\gamma\,g_j$.
3. **Variance.** $\sigma^2$ has the $m$ children $\hat x_1,\dots,\hat x_m$:
$$d\sigma^2=\sum_j d\hat x_j\,\frac{\partial\hat x_j}{\partial\sigma^2}=-\tfrac12 s^3\sum_j d\hat x_j\,(x_j-\mu)=-\tfrac12 s^2\sum_j d\hat x_j\,\hat x_j\qquad(\text{using } x_j-\mu=\hat x_j/s).$$
4. **Mean.** $\mu$ has the children $\hat x_1,\dots,\hat x_m$ and $\sigma^2$:
$$d\mu=\sum_j d\hat x_j\,(-s)+d\sigma^2\cdot\frac{\partial\sigma^2}{\partial\mu}=-s\sum_j d\hat x_j+d\sigma^2\cdot 0=-s\sum_j d\hat x_j .$$
5. **Input.** $x_i$ has the children $\hat x_i$ (path 1), $\mu$ (path 2) and $\sigma^2$ (path 3):
$$dx_i=\underbrace{d\hat x_i\,s}_{\text{path 1}}+\underbrace{d\mu\cdot\frac1m}_{\text{path 2}}+\underbrace{d\sigma^2\cdot\frac{2(x_i-\mu)}{m}}_{\text{path 3}} .$$

### 5.2 Simplification to the compact form

Substitute steps 3 and 4 into step 5, one path at a time.
- Path 1: $\ s\,d\hat x_i=\frac{s}{m}\,m\,d\hat x_i$.
- Path 2: $\ d\mu\cdot\frac1m=-\frac{s}{m}\sum_j d\hat x_j$.
- Path 3: $\ d\sigma^2\cdot\frac{2(x_i-\mu)}{m}=\Big(-\tfrac12 s^2\sum_j d\hat x_j\hat x_j\Big)\cdot\frac{2\,\hat x_i}{s\,m}=-\frac{s}{m}\,\hat x_i\sum_j d\hat x_j\hat x_j$.

Adding the three gives the **compact form** (recommended to memorize):

$$dx_i = \frac{s}{m}\Big(m\,d\hat{x}_i - \sum_j d\hat{x}_j - \hat{x}_i \sum_j d\hat{x}_j\,\hat{x}_j\Big),\qquad\text{i.e.}\qquad dx=s\big(d\hat x-\operatorname{mean}(d\hat x)\,\mathbf 1-\hat x\,\operatorname{mean}(d\hat x\odot\hat x)\big).$$

Because $d\hat x=\gamma g$, the two sums are exactly the parameter gradients: $\sum_j d\hat x_j=\gamma\,d\beta$ and $\sum_j d\hat x_j\hat x_j=\gamma\,d\gamma$. Hence the form used by fused kernels:

$$dx_i=\frac{\gamma\,s}{m}\big(m\,g_i-d\beta-\hat x_i\,d\gamma\big).$$

So the whole backward costs **two reductions per channel** (which you need for $d\gamma,d\beta$ anyway) plus elementwise work: $O(mC)$ time and $O(C)$ extra memory beyond the cached $\hat x$ (or $x$).

**The same result via the Jacobian.** Differentiate $\hat x_j=(x_j-\mu)\,s$ totally w.r.t. $x_i$ (product rule), using $\partial\mu/\partial x_i=\frac1m$ and $\partial s/\partial x_i=-\tfrac12 s^3\cdot\frac{2(x_i-\mu)}{m}=-\frac{s^2\hat x_i}{m}$ (here $\sigma^2$'s total derivative is just $\frac{2}{m}(x_i-\mu)$, since its $\mu$-path vanishes):

$$J_{ji}:=\frac{\partial\hat x_j}{\partial x_i}=s\Big(\delta_{ij}-\frac1m\Big)+(x_j-\mu)\Big(-\frac{s^2\hat x_i}{m}\Big)=\frac{s}{m}\big(m\,\delta_{ij}-1-\hat x_i\hat x_j\big),\qquad J=\frac{s}{m}\big(mI-\mathbf 1\mathbf 1^\top-\hat x\hat x^\top\big).$$

$J$ is symmetric, and $dx=J^\top d\hat x=J\,d\hat x$ reproduces the compact form. (Chapter 08 derives LayerNorm this way.) Never materialize $J$ in code: it has $m^2$ entries per channel, whereas the compact form needs $O(m)$ work.

### 5.3 The projection interpretation, proved

**Lemma (invariance implies an orthogonal gradient).** Let $f:\mathbb R^m\to\mathbb R^m$ have Jacobian $J$, and let $L=\ell(f(x))$. If $f(x+t v)=f(x)$ for all small $t$, then differentiating at $t=0$ gives $Jv=0$, so $\langle\nabla_x L, v\rangle=\langle J^\top\nabla_f\ell, v\rangle=\langle\nabla_f\ell, Jv\rangle=0$. In words: if moving the input along $v$ cannot change the output, no loss whatsoever can have a gradient component along $v$.

**Theorem A (shift; exact for every $\epsilon$).** $\sum_i dx_i=0$.
*Proof.* Replacing $x$ by $x+t\mathbf 1$ adds $t$ to $\mu$ and leaves every $x_j-\mu$, hence $\sigma^2$ and $\hat x$, unchanged. By the lemma with $v=\mathbf 1$, $\mathbf 1^\top dx=0$. Algebraic check from the compact form: $\sum_i dx_i=\frac{s}{m}\big(m\sum_j d\hat x_j-m\sum_j d\hat x_j-(\sum_i\hat x_i)\sum_j d\hat x_j\hat x_j\big)=0$, because $\sum_i\hat x_i=0$. $\blacksquare$

**Theorem B (scale; exact only for $\epsilon=0$).** $\displaystyle\sum_i \hat x_i\,dx_i=\epsilon\,s^3\sum_j\hat x_j\,d\hat x_j=\frac{\epsilon}{\sigma^2+\epsilon}\cdot s\sum_j\hat x_j\,d\hat x_j .$
*Proof.* Stretch the input about its mean: $x(a)=\mu\mathbf 1+a(x-\mu\mathbf 1)$ with $a>0$. Its mean stays $\mu$ and its variance becomes $a^2\sigma^2$, so
$\hat x(a)=\dfrac{a(x-\mu\mathbf 1)}{\sqrt{a^2\sigma^2+\epsilon}}$. The direction of motion at $a=1$ is $\frac{dx(a)}{da}=x-\mu\mathbf 1=\hat x/s$, and
$$\frac{d\hat x(a)}{da}\Big|_{a=1}=(x-\mu\mathbf 1)\Big[(\sigma^2+\epsilon)^{-1/2}-\sigma^2(\sigma^2+\epsilon)^{-3/2}\Big]=(x-\mu\mathbf 1)\,s\cdot\frac{\epsilon}{\sigma^2+\epsilon}=\epsilon s^2\,\hat x .$$
By the chain rule this derivative also equals $J\,(\hat x/s)$, so $J\hat x=\epsilon s^3\hat x$, and $\hat x^\top dx=\hat x^\top J\,d\hat x=(J\hat x)^\top d\hat x=\epsilon s^3\,\hat x^\top d\hat x$ ($J$ is symmetric). Algebraic check: $\sum_i\hat x_i dx_i=\frac{s}{m}\big(m\sum\hat x\,d\hat x-0-(\sum_i\hat x_i^2)\sum\hat x\,d\hat x\big)$ with $\sum_i\hat x_i^2=m\sigma^2s^2$ (fact 2 of §1), which gives $s(1-\sigma^2s^2)\sum\hat x\,d\hat x=\epsilon s^3\sum\hat x\,d\hat x$. $\blacksquare$

So with $\epsilon>0$ the scale invariance is broken (stretching the data does not stretch $\epsilon$), and $\sum_i\hat x_i dx_i$ is not zero but smaller than its natural size $s\sum\hat x\,d\hat x$ by the factor $\epsilon/(\sigma^2+\epsilon)$, e.g. $10^{-5}$ when $\sigma^2=1$. It is only large for near-constant channels ($\sigma^2\lesssim\epsilon$).

**The projection.** Take $\epsilon=0$ (or $\sigma^2\gg\epsilon$). Then $u_1=\mathbf 1/\sqrt m$ and $u_2=\hat x/\sqrt m$ are orthonormal: $\mathbf 1^\top\hat x=0$ (fact 1) and $\|\hat x\|^2=m$ (fact 2). The Jacobian becomes $J=s\,(I-u_1u_1^\top-u_2u_2^\top)=s\,P$. $P$ is symmetric and idempotent ($P^2=P$: expand and use orthonormality), so it is the orthogonal projector onto $\operatorname{span}\{\mathbf 1,\hat x\}^\perp$, a subspace of dimension $m-2$. Therefore

$$dx=s\,P\,d\hat x:$$

delete from the upstream gradient its components along the shift direction $\mathbf 1$ and the scale direction $\hat x$, then multiply by $s=1/\sqrt{\sigma^2+\epsilon}$.

Consequences you can quote:
1. $\operatorname{rank}J=m-2$. For $m=2$ the Jacobian is $0$: with two values per channel, $\hat x=\pm1$ whatever the input (the degenerate row of the §4 table). For $m=1$, $\hat x=0$.
2. $\|dx\|\le s\,\|d\hat x\|$: the larger the input scale $\sigma$, the smaller the gradient. If the input is $x=Wu$ (a linear layer before BN), then $\mathrm{BN}(aWu)=\mathrm{BN}(Wu)$ for $a>0$ (with $\epsilon=0$), so $\nabla_W L$ evaluated at $aW$ equals $\frac1a\nabla_W L$ evaluated at $W$: growing weights shrink their own gradients. This is the "effective learning rate $\propto\eta/\|W\|^2$" effect that weight decay interacts with.
3. A bias added just before BN receives the gradient $\sum_i dx_i=0$: it can never learn, which is why the conv before BN uses `bias=False`.
4. As unit tests: $\sum_i dx_i=0$ holds to rounding error; $\sum_i\hat x_i dx_i=0$ holds only up to the factor $\epsilon/(\sigma^2+\epsilon)$ (Theorem B).
'''),
    code(r'''
# Worked example for 5.1-5.3 (plain autograd, independent of the exercises).
# One channel, m = 4, eps = 0 so that the numbers are exact by hand:
#   x = [0, 0, 2, 2] -> mu = 1, sigma^2 = 1, s = 1, xhat = [-1, -1, 1, 1]
#   g = [1, 0, 0, 0], gamma = 1 -> mean(g) = 1/4, mean(g * xhat) = -1/4
#   dx = s * (g - 1/4 - xhat * (-1/4)) = [1/2, -1/2, 0, 0]
def bn1(x, eps):                     # one channel, training mode, gamma=1, beta=0
    mu = x.mean()
    return (x - mu) / torch.sqrt(((x - mu) ** 2).mean() + eps)

x = torch.tensor([0., 0., 2., 2.], dtype=torch.float64, requires_grad=True)
g = torch.tensor([1., 0., 0., 0.], dtype=torch.float64)
bn1(x, 0.0).backward(g)
print("dx =", x.grad)                # raise x0 AND lower its partner x1: mu and sigma^2 stay put
assert_close(x.grad, torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=torch.float64))

# Jacobian = s * P with P the orthogonal projector onto span{1, xhat}^perp (eps = 0, s = 1 here)
J = torch.autograd.functional.jacobian(lambda v: bn1(v, 0.0), x.detach())
xhat = bn1(x.detach(), 0.0); one = torch.ones(4, dtype=torch.float64)
P = torch.eye(4, dtype=torch.float64) - torch.outer(one, one) / 4 - torch.outer(xhat, xhat) / 4
assert_close(J, P)
assert_close(P @ P, P)
print("rank J =", torch.linalg.matrix_rank(J).item(), "(= m - 2)")

# Theorem B with eps > 0 on random data: sum(xhat*dx) = eps * s^3 * sum(xhat*dxhat), and sum(dx) = 0
torch.manual_seed(0)
x = torch.randn(6, dtype=torch.float64, requires_grad=True); eps = 0.3; dxhat = torch.randn(6, dtype=torch.float64)
bn1(x, eps).backward(dxhat)
var = x.detach().var(unbiased=False); s = (var + eps) ** -0.5; xh = bn1(x.detach(), eps)
print("sum(dx) =", x.grad.sum().item())
assert abs(x.grad.sum().item()) < 1e-12
assert_close((xh * x.grad).sum(), eps * s ** 3 * (xh * dxhat).sum())

# m = 2 degeneracy: the Jacobian vanishes (exactly, for eps = 0)
J2 = torch.autograd.functional.jacobian(lambda v: bn1(v, 0.0), torch.tensor([3.0, -1.0], dtype=torch.float64))
assert_close(J2, torch.zeros(2, 2, dtype=torch.float64))
print("✅ worked backward example, projection and eps-corrected scale identity")
'''),
    md(r'''
### Exercise 5.1 — staged backward (step by step along the computation graph)
'''),
    ex(r'''
def bn_forward_with_cache(x, gamma, beta, eps=1e-5):
    """x: (N, D). Returns y and a cache tuple for backward."""
    # TODO
    raise NotImplementedError

def bn_backward_staged(dout, cache):
    """dout: (N, D). Returns dx (N, D), dgamma (D,), dbeta (D,). Follow the 5 steps above."""
    # TODO
    raise NotImplementedError
''', r'''
def bn_forward_with_cache(x, gamma, beta, eps=1e-5):
    """x: (N, D). Returns y and a cache tuple for backward."""
    mu = x.mean(0)
    xc = x - mu
    var = (xc ** 2).mean(0)
    s = 1.0 / torch.sqrt(var + eps)
    xhat = xc * s
    y = gamma * xhat + beta
    return y, (xhat, xc, var, s, gamma, eps)

def bn_backward_staged(dout, cache):
    """dout: (N, D). Returns dx (N, D), dgamma (D,), dbeta (D,). Follow the 5 steps above."""
    xhat, xc, var, s, gamma, eps = cache
    m = dout.shape[0]
    dbeta = dout.sum(0)
    dgamma = (dout * xhat).sum(0)
    dxhat = dout * gamma
    dvar = (dxhat * xc).sum(0) * -0.5 * (var + eps) ** -1.5
    dmu = (-dxhat * s).sum(0) + dvar * (-2.0 / m) * xc.sum(0)
    dx = dxhat * s + dvar * 2.0 * xc / m + dmu / m
    return dx, dgamma, dbeta
'''),
    md(r'''
### Exercise 5.2 — compact backward
'''),
    ex(r'''
def bn_backward_compact(dout, cache):
    """Same outputs as bn_backward_staged, using the compact formula (no explicit dvar/dmu)."""
    # TODO
    raise NotImplementedError
''', r'''
def bn_backward_compact(dout, cache):
    """Same outputs as bn_backward_staged, using the compact formula (no explicit dvar/dmu)."""
    xhat, xc, var, s, gamma, eps = cache
    m = dout.shape[0]
    dbeta = dout.sum(0)
    dgamma = (dout * xhat).sum(0)
    dxhat = dout * gamma
    dx = (s / m) * (m * dxhat - dxhat.sum(0) - xhat * (dxhat * xhat).sum(0))
    return dx, dgamma, dbeta
'''),
    code(r'''
# tests vs autograd in float64
torch.manual_seed(0)
x = torch.randn(10, 4, dtype=torch.float64, requires_grad=True)
g = torch.randn(4, dtype=torch.float64, requires_grad=True)
b = torch.randn(4, dtype=torch.float64, requires_grad=True)
dout = torch.randn(10, 4, dtype=torch.float64)
y = F.batch_norm(x, None, None, g, b, training=True, eps=1e-5)
y.backward(dout)
y2, cache = bn_forward_with_cache(x.detach(), g.detach(), b.detach())
assert_close(y2, y.detach())
for fn in (bn_backward_staged, bn_backward_compact):
    dx, dg, db = fn(dout, cache)
    assert_close(dx, x.grad); assert_close(dg, g.grad); assert_close(db, b.grad)
# sanity properties of dx
dx, _, _ = bn_backward_compact(dout, cache)
print("sum(dx) per channel ~ 0:", dx.sum(0))
print("✅ BN backward (staged + compact) matches autograd")
'''),
    md(r'''
### Exercise 5.3 — `torch.autograd.Function` + `gradcheck`
Wrap forward / compact backward into a custom autograd Function, supporting `(N, C, *)` (hint: first `movedim(1, -1).reshape(-1, C)` to get `(M, C)`, then restore after computing).
'''),
    ex(r'''
class BatchNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, eps):
        """x: (N, C, *). Training mode. Save what backward needs."""
        # TODO
        raise NotImplementedError

    @staticmethod
    def backward(ctx, dout):
        """Return (dx, dgamma, dbeta, None)."""
        # TODO
        raise NotImplementedError
''', r'''
class BatchNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gamma, beta, eps):
        """x: (N, C, *). Training mode. Save what backward needs."""
        C = x.shape[1]
        x2 = x.movedim(1, -1)                       # (N, *, C)
        flat = x2.reshape(-1, C)                    # (M, C)
        mu = flat.mean(0)
        var = ((flat - mu) ** 2).mean(0)
        s = torch.rsqrt(var + eps)
        xhat = (flat - mu) * s
        y = xhat * gamma + beta
        ctx.save_for_backward(xhat, s, gamma)
        ctx.shape2 = x2.shape
        return y.reshape(x2.shape).movedim(-1, 1)

    @staticmethod
    def backward(ctx, dout):
        """Return (dx, dgamma, dbeta, None)."""
        xhat, s, gamma = ctx.saved_tensors
        C = gamma.shape[0]
        g = dout.movedim(1, -1).reshape(-1, C)
        m = g.shape[0]
        dbeta = g.sum(0)
        dgamma = (g * xhat).sum(0)
        dxhat = g * gamma
        dx = (s / m) * (m * dxhat - dxhat.sum(0) - xhat * (dxhat * xhat).sum(0))
        return dx.reshape(ctx.shape2).movedim(-1, 1), dgamma, dbeta, None
'''),
    code(r'''
x = torch.randn(3, 2, 4, 5, dtype=torch.float64, requires_grad=True)
g = torch.randn(2, dtype=torch.float64, requires_grad=True)
b = torch.randn(2, dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(lambda x, g, b: BatchNormFn.apply(x, g, b, 1e-5), (x, g, b))
assert_close(BatchNormFn.apply(x, g, b, 1e-5), F.batch_norm(x, None, None, g, b, training=True))
print("✅ BatchNormFn passes gradcheck")
'''),
    md(r'''
### 5.5 Follow-up: what is the backward in eval mode?
<details><summary>Answer (with derivation)</summary>

In eval mode $\mu_R,\sigma_R^2\in\mathbb R^C$ are **buffers**: constants that do not depend on the current $x$. In the graph of §5.0 the nodes $\mu$ and $\sigma^2$ lose their incoming edges from $x$, so $\partial\mu/\partial x_i=0$ and $\partial\sigma^2/\partial x_i=0$, and paths 2 and 3 disappear. With $s_R=(\sigma_R^2+\epsilon)^{-1/2}$, BN is the per-channel affine map $y_i=\gamma s_R\,x_i+(\beta-\gamma s_R\mu_R)$ and

$$dx_i=\gamma\,s_R\,g_i,\qquad d\gamma=\sum_i g_i\,\hat x_i\ \ (\hat x_i=(x_i-\mu_R)s_R),\qquad d\beta=\sum_i g_i .$$

1. The Jacobian $\partial y/\partial x$ is **diagonal**: no coupling between samples, no reduction needed for $dx$.
2. $\sum_i dx_i=\gamma s_R\sum_i g_i\neq0$ in general: shift invariance is gone because the constants $\mu_R$ do not move with the data, so Theorem A does not apply.
3. This is the backward you get when fine-tuning with frozen BN (`model.eval()` for the BN layers), and it is why eval-mode BN can be **folded into the preceding conv** (§6.3).
4. A related bug: in train mode, detaching $\mu$ and $\sigma^2$ from the graph (e.g. computing them under `no_grad`) silently produces this eval-style gradient with batch statistics, i.e. it drops paths 2 and 3. The numerical check of Exercise 8.2 catches it.
</details>
'''),
    md(r'''
## 6. Changing constraints (the interviewer's favorite follow-ups)

> Evaluation criterion: *"Ability to respond productively to hints, questions, or changing constraints."*
> For each follow-up, first state clearly **what changed**, then **over which elements the statistics should be computed**, and finally change the code + add tests.

### 6.1 Variable-length sequences: Masked BatchNorm
Input `x: (B, C, T)`, `mask: (B, T)` (True = valid token). Statistics may only be computed over valid positions, and padding positions output 0.

**Definition.** Let $M_{b,t}\in\{0,1\}$ be the mask as numbers and $n_v=\sum_{b,t}M_{b,t}$ the number of valid positions (the same for every channel). For each channel $c$:

$$\mu_c=\frac{1}{n_v}\sum_{b,t}M_{b,t}\,x_{b,c,t},\qquad \sigma_c^2=\frac{1}{n_v}\sum_{b,t}M_{b,t}\,(x_{b,c,t}-\mu_c)^2,\qquad y_{b,c,t}=M_{b,t}\Big(\gamma_c\frac{x_{b,c,t}-\mu_c}{\sqrt{\sigma_c^2+\epsilon}}+\beta_c\Big).$$

Shapes: `mask[:, None, :]` is `(B, 1, T)` and broadcasts over channels; $\mu,\sigma^2$ are `(C,)`.

Why this is right, and what follows from it:
1. The sums only see terms with $M=1$, so the statistics equal ordinary BN statistics over the gathered set $\{x_{b,:,t}: M_{b,t}=1\}$ of $n_v$ tokens. That is exactly what the test compares against (`x.permute(0, 2, 1)[mask]` has shape `(n_v, C)`).
2. Backward: padded positions influence nothing, so their gradient is $0$; valid positions get the compact formula of §5.2 with $m=n_v$ and all sums restricted to valid positions.
3. Running stats (if you keep them) must use the Bessel factor $n_v/(n_v-1)$, not one based on $B\cdot T$.
4. Edge cases: $n_v=0$ makes the denominator $0$, hence `clamp_min(1)`. Multiplying by the mask is not enough if padding can contain `inf`/`NaN`, because $0\cdot\infty=\text{NaN}$; use `torch.where(mask, x, 0)` in that case.
'''),
    ex(r'''
def masked_batchnorm(x, mask, gamma, beta, eps=1e-5):
    """x: (B, C, T), mask: (B, T) bool. Per-channel stats over valid (b, t) positions only.
    Returns y: (B, C, T) with padded positions set to 0."""
    # TODO
    raise NotImplementedError
''', r'''
def masked_batchnorm(x, mask, gamma, beta, eps=1e-5):
    """x: (B, C, T), mask: (B, T) bool. Per-channel stats over valid (b, t) positions only.
    Returns y: (B, C, T) with padded positions set to 0."""
    m = mask[:, None, :].to(x.dtype)                         # (B, 1, T)
    count = m.sum(dim=(0, 2)).clamp_min(1)                   # (1,) broadcast later; same for every channel
    mean = (x * m).sum(dim=(0, 2)) / count                   # (C,)
    xc = (x - mean[None, :, None]) * m
    var = (xc ** 2).sum(dim=(0, 2)) / count                  # (C,) biased
    y = xc * torch.rsqrt(var + eps)[None, :, None]
    y = y * gamma[None, :, None] + beta[None, :, None]
    return y * m
'''),
    code(r'''
torch.manual_seed(0)
B, C, T = 3, 4, 6
lengths = torch.tensor([6, 2, 4])
mask = torch.arange(T)[None, :] < lengths[:, None]            # (B, T)
x = torch.randn(B, C, T); x[~mask[:, None, :].expand(B, C, T)] = 1e3   # garbage in padding
g, b = torch.randn(C), torch.randn(C)
y = masked_batchnorm(x, mask, g, b)
valid = x.permute(0, 2, 1)[mask]                              # (num_valid, C)
ref = F.batch_norm(valid, None, None, g, b, training=True)
assert_close(y.permute(0, 2, 1)[mask], ref)
assert (y.permute(0, 2, 1)[~mask] == 0).all()
print("✅ masked_batchnorm ignores padding")
'''),
    md(r'''
### 6.2 Distributed / SyncBN: merging the statistics of each worker
"Now assume the batch is split across K GPUs. How do you get the **global** batch statistics?"

**Notation.** Worker $k\in\{1,\dots,K\}$ holds a set $\mathcal B_k$ of $n_k$ values of one channel (all its positions $(n,h,w)$), with local mean $\bar x_k=\frac1{n_k}\sum_{i\in\mathcal B_k}x_i$ and local sum of squared deviations $M2_k=\sum_{i\in\mathcal B_k}(x_i-\bar x_k)^2$. The goal is the mean $\bar x$ and biased variance of the union, $n=\sum_k n_k$ values, as if the whole batch were on one device.

Each worker computes `(n_k, mean_k, M2_k)` (all `(C,)` except the count), and after an all-gather they are merged with the **Chan et al. parallel algorithm**:

$$n = \sum_k n_k,\quad \bar{x} = \frac{\sum_k n_k\bar{x}_k}{n},\quad M2 = \sum_k \Big[M2_k + n_k(\bar{x}_k-\bar{x})^2\Big],\quad \sigma^2 = M2/n$$

**Derivation.**
1. Mean: $\sum_{i}x_i=\sum_k\sum_{i\in\mathcal B_k}x_i=\sum_k n_k\bar x_k$; divide by $n$. (It is a count-weighted average of the local means.)
2. $M2$: split each deviation as $x_i-\bar x=(x_i-\bar x_k)+(\bar x_k-\bar x)$ for $i\in\mathcal B_k$ and square:
$$\sum_{i\in\mathcal B_k}(x_i-\bar x)^2=\underbrace{\sum_{i\in\mathcal B_k}(x_i-\bar x_k)^2}_{M2_k}+2(\bar x_k-\bar x)\underbrace{\sum_{i\in\mathcal B_k}(x_i-\bar x_k)}_{=0}+n_k(\bar x_k-\bar x)^2 .$$
Summing over $k$ gives the formula. The extra term $n_k(\bar x_k-\bar x)^2$ is the "between-worker" part of the variance (law of total variance: total = within + between).
3. Pairwise form (merge two parts $a,b$; apply repeatedly or in a tree): with $\delta=\bar x_b-\bar x_a$ one has $\bar x_a-\bar x=-\frac{n_b}{n}\delta$ and $\bar x_b-\bar x=\frac{n_a}{n}\delta$, so
$$M2=M2_a+M2_b+n_a\frac{n_b^2\delta^2}{n^2}+n_b\frac{n_a^2\delta^2}{n^2}=M2_a+M2_b+\frac{n_an_b}{n}\delta^2 .$$
Welford's online algorithm is the special case $n_b=1$ (merging one new value).

Practical notes:
- You can also all-reduce `(n, Σx, Σx²)` (one all-reduce of fixed size, less communication), but then $\sigma^2=\frac{\Sigma x^2}{n}-\big(\frac{\Sigma x}{n}\big)^2$ is the one-pass formula with the cancellation problem of §4.1. Chan's merge only combines quantities that are already centered, so it keeps the two-pass accuracy. PyTorch SyncBN all-gathers `(mean, invstd, count)` per worker and merges them this way.
- Each worker's $n_k$ may differ (the last batch is not full), so **you cannot simply average the means**; the unweighted average is only correct when all $n_k$ are equal.
- The backward also needs global quantities: the two sums of §5.2 ($\sum g$ and $\sum g\,\hat x$ over the whole distributed batch) must be all-reduced, and then each worker applies the compact formula with the global $m=n$.
'''),
    ex(r'''
def local_stats(x):
    """x: (N, C, *) -> (n, mean (C,), M2 (C,)) where n = elements per channel."""
    # TODO
    raise NotImplementedError

def merge_stats(stats):
    """stats: list of (n_k, mean_k, M2_k). Return global (n, mean, var_biased)."""
    # TODO
    raise NotImplementedError
''', r'''
def local_stats(x):
    """x: (N, C, *) -> (n, mean (C,), M2 (C,)) where n = elements per channel."""
    C = x.shape[1]
    flat = x.movedim(1, -1).reshape(-1, C)
    mean = flat.mean(0)
    M2 = ((flat - mean) ** 2).sum(0)
    return flat.shape[0], mean, M2

def merge_stats(stats):
    """stats: list of (n_k, mean_k, M2_k). Return global (n, mean, var_biased)."""
    n = sum(s[0] for s in stats)
    mean = sum(s[0] * s[1] for s in stats) / n
    M2 = sum(s[2] + s[0] * (s[1] - mean) ** 2 for s in stats)
    return n, mean, M2 / n
'''),
    code(r'''
torch.manual_seed(0)
shards = [torch.randn(n, 3, 4, 4) * (i + 1) + i for i, n in enumerate([5, 2, 7, 1])]   # uneven shard sizes
n, mean, var = merge_stats([local_stats(s) for s in shards])
full = torch.cat(shards)
assert_close(mean, full.mean((0, 2, 3)))
assert_close(var, full.var((0, 2, 3), unbiased=False))
assert n == full.numel() // 3
# naive mistake: averaging per-shard means ignores uneven sizes
naive = torch.stack([s.mean((0, 2, 3)) for s in shards]).mean(0)
print("naive mean error:", (naive - mean).abs().max().item())
print("✅ merge_stats == stats over concatenated batch")
'''),
    md(r'''
### 6.3 Inference speedup: BN folding (fuse eval-mode BN into the preceding Conv)
"At inference, can we remove the BN layer entirely?" — Yes, in eval BN is a per-channel affine:

$$\text{scale}_c = \frac{\gamma_c}{\sqrt{\sigma^2_{R,c}+\epsilon}},\qquad W'_{c} = W_c\cdot \text{scale}_c,\qquad b'_c = (b_c - \mu_{R,c})\cdot\text{scale}_c + \beta_c$$

**Notation.** The conv has weight $W\in\mathbb R^{C_{out}\times C_{in}\times k_h\times k_w}$ and bias $b\in\mathbb R^{C_{out}}$ (take $b=0$ if the conv has none); $W_c\in\mathbb R^{C_{in}\times k_h\times k_w}$ is the filter of output channel $c$. BN has $\gamma,\beta,\mu_R,\sigma_R^2\in\mathbb R^{C_{out}}$.

**Derivation.** The conv output for channel $c$ is $z_c=W_c\star x+b_c$ ($\star$ = the conv sum over input channels and kernel window). Eval-mode BN applies $y_c=\text{scale}_c\,(z_c-\mu_{R,c})+\beta_c$. Substituting:

$$y_c=\text{scale}_c\,(W_c\star x)+\text{scale}_c\,(b_c-\mu_{R,c})+\beta_c=(\text{scale}_c\,W_c)\star x+\big[(b_c-\mu_{R,c})\,\text{scale}_c+\beta_c\big],$$

where the last step uses linearity of convolution in the weights: $a\,(W\star x)=(aW)\star x$ for a scalar $a$. Matching with a conv $W'\star x+b'$ gives the formulas above. In code, `scale` must be reshaped to `(C_out, 1, 1, 1)` so it multiplies whole filters.

Conditions: (1) eval mode only, since the statistics must be constants (train-mode statistics depend on the batch); (2) nothing non-linear between the conv and the BN (conv → BN → ReLU folds; conv → ReLU → BN does not); (3) the same derivation folds BN into a preceding `Linear` ($W'=\operatorname{diag}(\text{scale})\,W$). The cost saving: one fewer elementwise pass over the activation ($O(N C_{out} H W)$ reads and writes) at no extra cost, since the folding is done once offline.
'''),
    ex(r'''
def fold_bn_into_conv(conv_w, conv_b, bn_rm, bn_rv, bn_w, bn_b, eps=1e-5):
    """conv_w: (C_out, C_in, kh, kw); conv_b: (C_out,) or None; BN params/buffers: (C_out,).
    Return (w_folded, b_folded) such that conv(x, w_folded, b_folded) == bn_eval(conv(x, conv_w, conv_b))."""
    # TODO
    raise NotImplementedError
''', r'''
def fold_bn_into_conv(conv_w, conv_b, bn_rm, bn_rv, bn_w, bn_b, eps=1e-5):
    """conv_w: (C_out, C_in, kh, kw); conv_b: (C_out,) or None; BN params/buffers: (C_out,).
    Return (w_folded, b_folded) such that conv(x, w_folded, b_folded) == bn_eval(conv(x, conv_w, conv_b))."""
    if conv_b is None:
        conv_b = torch.zeros_like(bn_rm)
    scale = bn_w * torch.rsqrt(bn_rv + eps)                       # (C_out,)
    w = conv_w * scale.view(-1, *([1] * (conv_w.dim() - 1)))
    b = (conv_b - bn_rm) * scale + bn_b
    return w, b
'''),
    code(r'''
torch.manual_seed(0)
conv = nn.Conv2d(3, 8, 3, padding=1, bias=False)
bn = nn.BatchNorm2d(8)
bn.train()
for _ in range(5):                          # populate running stats
    bn(conv(torch.randn(4, 3, 8, 8)))
with torch.no_grad():
    bn.weight.uniform_(0.5, 1.5); bn.bias.uniform_(-1, 1)
bn.eval()
x = torch.randn(2, 3, 8, 8)
with torch.no_grad():
    ref = bn(conv(x))
    w, b = fold_bn_into_conv(conv.weight, conv.bias, bn.running_mean, bn.running_var, bn.weight, bn.bias, bn.eps)
    out = F.conv2d(x, w, b, padding=1)
assert_close(out, ref, atol=1e-5, rtol=1e-5)
print("✅ BN folded into conv")
'''),
    md(r'''
### 6.4 Other possible follow-ups (answer verbally; answers are collapsed)

<details><summary>Q: What if the input is channels-last `(N, H, W, C)`?</summary>

The reduction axes become `(0, 1, 2)`, and the parameters of shape `(C,)` broadcast directly against the last dim. Or uniformly write `x.reshape(-1, C)`. Channels-last is friendlier to GPU memory access (C is contiguous).
</details>

<details><summary>Q: What if you can't use PyTorch, only NumPy?</summary>

Exactly the same: `x.mean(axis=(0,2,3), keepdims=True)`, and `np.var` is biased by default (ddof=0). Note that `torch.var` is **unbiased** by default (correction=1) while `np.var` is **biased** by default — the two frameworks have opposite defaults, a common pitfall.
</details>

<details><summary>Q: What if memory is tight / data arrives as a stream and you can't see the whole batch at once?</summary>

Use Welford to update `(n, mean, M2)` online, or compute local statistics per chunk and then merge them as in §6.2. The two-pass method needs to read the data twice; Welford needs only one pass and is numerically stable.
</details>

<details><summary>Q: Why do video generation models / Transformers rarely use BN?</summary>

(1) BN relies on batch statistics, and generative models often have very small batches (memory is eaten by high-resolution video), so the statistics are noisy; (2) train/eval behavior differs; (3) with autoregressive / frame-by-frame inference, batch=1; (4) samples are coupled through the statistics, which can leak information (e.g. contrastive learning needs shuffle BN). So Transformers use LayerNorm / RMSNorm, Diffusion U-Nets use GroupNorm, and DiT uses AdaLN.
</details>

<details><summary>Q: Why does BN help?</summary>

The original paper attributed it to reducing internal covariate shift; later work (Santurkar et al. 2018) argued that it mainly makes the loss landscape smoother (more Lipschitz gradients), allowing larger learning rates; there is also some regularization effect (batch noise). BN makes the network invariant to the scale of the weights feeding it (§5.3, consequence 2): with $\epsilon\approx0$, $\mathrm{BN}(aWu)=\mathrm{BN}(Wu)$ for $a>0$, so the gradient w.r.t. $W$ scales like $1/\|W\|$ and is orthogonal to $W$ (lemma of §5.3 with $v=W$). Orthogonal steps make $\|W\|$ grow ($\|W+\Delta\|^2=\|W\|^2+\|\Delta\|^2$), which lowers the effective learning rate $\eta/\|W\|^2$; weight decay shrinks $\|W\|$ and so acts as a regulator of the effective learning rate rather than as a classic capacity penalty. The "why" is still debated; separate the facts (the invariance, the gradient scaling) from the hypotheses (covariate shift, smoothness).
</details>

<details><summary>Q: What if the batch is very small during fine-tuning?</summary>

Freeze BN (train in `eval()` mode, using the pretrained running stats, and optionally freeze gamma/beta), or switch to GroupNorm, or use SyncBN to pool statistics across GPUs.
</details>

<details><summary>Q: Does BN go before or after the activation? Is the conv bias still needed?</summary>

The original paper puts it before the non-linearity (conv → BN → ReLU). The conv before BN **does not need a bias**: subtracting the mean cancels a constant bias, which BN's beta replaces.
</details>

<details><summary>Q: In training mode, is a sample's output affected by the other samples in the batch?</summary>

Yes. This is BN's cross-sample coupling. It is also why eval must use running stats: the inference result should not depend on the other samples in the same batch. You can write a test: change the 2nd sample in the batch, and see that the output of the 1st sample changes in train mode but not in eval mode.
</details>
'''),
    md(r'''
### Exercise 6.5 — write a test proving cross-sample coupling in train mode (and its absence in eval mode)
'''),
    ex(r'''
def coupling_check(bn_module):
    """Return (changed_in_train: bool, changed_in_eval: bool):
    whether sample 0's output changes when we modify sample 1, in train vs eval mode.
    Use a fixed input x of shape (4, C, 5, 5). Restore the module's mode afterwards is not required."""
    # TODO
    raise NotImplementedError
''', r'''
def coupling_check(bn_module):
    """Return (changed_in_train: bool, changed_in_eval: bool):
    whether sample 0's output changes when we modify sample 1, in train vs eval mode.
    Use a fixed input x of shape (4, C, 5, 5). Restore the module's mode afterwards is not required."""
    C = bn_module.num_features
    x = torch.randn(4, C, 5, 5)
    x2 = x.clone(); x2[1] += 10.0
    res = []
    for mode in (True, False):
        bn_module.train(mode)
        with torch.no_grad():
            a, b = bn_module(x)[0], bn_module(x2)[0]
        res.append(not torch.allclose(a, b))
    return tuple(res)
'''),
    code(r'''
ct, ce = coupling_check(MyBatchNorm(3))
assert bool(ct) is True and bool(ce) is False
print("✅ train-mode coupling:", ct, "| eval-mode coupling:", ce)
'''),
    md(r'''
## 7. Timed mock (repeat it a few days later)

Close the solutions, **start a 25-minute timer**, and write from scratch in a blank cell:
1. `MyBatchNorm` (train/eval, running stats, arbitrary `(N,C,*)`)
2. Three tests: compare with `nn.BatchNorm2d` over multiple train steps + eval; a constant channel; batch=1 raises an error.

Then spend **10 minutes** writing the compact backward + an autograd comparison.

### Suggested time allocation for the 50-minute interview
| Time | What to do | What to say |
|---|---|---|
| 0–5 | Clarify shape / mode / whether backward is needed | "Let me restate the problem…" |
| 5–10 | Explain the plan: reduction axes, broadcasting, running-stats conventions | "My plan is…, the tricky parts are…" |
| 10–28 | Write the code (simple and correct first, then generalize) | Say the shapes as you write: "this is (C,) after the reduction" |
| 28–38 | Test: hand-computed small example + compare with `nn.BatchNorm2d` + edge cases | "Let me sanity check with a 2×2 example…" |
| 38–50 | Follow-ups: backward / masked / SyncBN / fold / fp16 | State the idea first, then change the code |

### 🗣️ What you can say at the wrap-up
> "To summarize: training mode normalizes with biased batch statistics and updates running estimates with the unbiased variance under `no_grad`; eval mode uses the running estimates, so outputs don't depend on other samples. I tested it against `nn.BatchNorm2d` across multiple steps, a constant channel, and the batch-of-one case. If I had more time I'd add a fused backward and handle mixed precision by accumulating statistics in float32."
'''),
    md(r'''
## 8. Frequently asked: "Implement BatchNorm forward AND backward by hand"

A very common interview variant asks for a **hand-written BatchNorm forward and backward pass**. Assume the worst case: **NumPy only, no autograd**, and you must convince the interviewer the gradient is right **without** `torch.autograd`. This section is that interview end to end.

> **Interviewer:** "Implement batch normalization's forward and backward pass from scratch. Input is `(N, D)`. Return the output and the gradients with respect to the input, gamma and beta."

<details><summary>Clarifying questions to ask (write yours first)</summary>

- Training mode (batch statistics) or eval mode (running statistics)? → training first; eval is a common follow-up.
- NumPy or PyTorch? Can I use autograd? → assume NumPy, no autograd.
- Biased variance for normalization (like PyTorch)? eps inside the sqrt? eps value?
- What should the forward return for the backward — may I cache intermediates? (Yes: a `cache` tuple, like CS231n.)
- Do you also want running-stat updates? (They don't affect the gradient.)
</details>

**Plan to say out loud (2 min):**
1. Forward: `mu = mean(x, 0)`, `var = mean((x-mu)^2, 0)`, `xhat = (x-mu)/sqrt(var+eps)`, `y = gamma*xhat + beta`; cache `xhat`, `inv_std`, `gamma`.
2. Backward: `dbeta = sum(dy)`, `dgamma = sum(dy*xhat)`, `dxhat = dy*gamma`, then the compact formula
   $dx = \frac{\text{inv\_std}}{N}\big(N\,d\hat x - \sum d\hat x - \hat x\sum d\hat x\,\hat x\big)$ — and *say why*: x affects the loss through xhat directly **and** through mu and var (§5 has the derivation).
3. Verify: a **finite-difference gradient check I write myself**, plus the properties $\sum_i dx_i = 0$ (exact) and $\sum_i dx_i\hat x_i \approx 0$ (exact only for $\epsilon=0$; with $\epsilon>0$ it equals $\epsilon s^3\sum_i d\hat x_i\hat x_i$, Theorem B of §5.3).

| Time | Stage |
|---|---|
| 0–5 | clarify + plan |
| 5–15 | forward with cache (Exercise 8.1) |
| 15–30 | backward: derive on the whiteboard, then code (8.1) |
| 30–38 | numerical gradient check (8.2) |
| 38–50 | follow-ups: `(N,C,H,W)` (8.3), eval mode (8.4), find the bug (8.5), complexity / memory |
'''),
    code(r'''
import numpy as np
rng = np.random.default_rng(0)
'''),
    md(r'''
### Exercise 8.1 — NumPy forward with cache + backward (no autograd)
'''),
    ex(r'''
def bn_forward_np(x, gamma, beta, eps=1e-5):
    """x: (N, D) float64 ndarray; gamma, beta: (D,). Training mode, biased variance.
    Return (out (N, D), cache) where cache holds what backward needs."""
    # TODO
    raise NotImplementedError

def bn_backward_np(dout, cache):
    """dout: (N, D). Return (dx (N, D), dgamma (D,), dbeta (D,)). No autograd."""
    # TODO
    raise NotImplementedError
''', r'''
def bn_forward_np(x, gamma, beta, eps=1e-5):
    """x: (N, D) float64 ndarray; gamma, beta: (D,). Training mode, biased variance.
    Return (out (N, D), cache) where cache holds what backward needs."""
    mu = x.mean(axis=0)                          # (D,)
    xc = x - mu                                  # (N, D)
    var = (xc ** 2).mean(axis=0)                 # (D,) biased
    inv_std = 1.0 / np.sqrt(var + eps)           # (D,)
    xhat = xc * inv_std                          # (N, D)
    out = gamma * xhat + beta
    return out, (xhat, inv_std, gamma)

def bn_backward_np(dout, cache):
    """dout: (N, D). Return (dx (N, D), dgamma (D,), dbeta (D,)). No autograd."""
    xhat, inv_std, gamma = cache
    N = dout.shape[0]
    dbeta = dout.sum(axis=0)
    dgamma = (dout * xhat).sum(axis=0)
    dxhat = dout * gamma
    dx = (inv_std / N) * (N * dxhat - dxhat.sum(axis=0) - xhat * (dxhat * xhat).sum(axis=0))
    return dx, dgamma, dbeta
'''),
    code(r'''
# tests: forward stats, then compare to PyTorch autograd (allowed in the TEST, not in the solution)
x = rng.normal(3.0, 2.0, size=(8, 5)); g = rng.normal(size=5); b = rng.normal(size=5)
out, cache = bn_forward_np(x, g, b)
y_unit, _ = bn_forward_np(x, np.ones(5), np.zeros(5))
assert_close(np.asarray(y_unit).mean(0), np.zeros(5), atol=1e-9, rtol=0)
assert_close(np.asarray(y_unit).var(0), np.ones(5), atol=1e-4, rtol=0)
dout = rng.normal(size=(8, 5))
dx, dg, db = bn_backward_np(dout, cache)
xt = torch.tensor(x, requires_grad=True); gt = torch.tensor(g, requires_grad=True); bt = torch.tensor(b, requires_grad=True)
F.batch_norm(xt, None, None, gt, bt, training=True, eps=1e-5).backward(torch.tensor(dout))
assert_close(out, F.batch_norm(torch.tensor(x), None, None, torch.tensor(g), torch.tensor(b), training=True))
assert_close(dx, xt.grad); assert_close(dg, gt.grad); assert_close(db, bt.grad)
dx = np.asarray(dx)
xhat_ref = (x - x.mean(0)) / np.sqrt(x.var(0) + 1e-5)
print("sum(dx) per feature:", dx.sum(0).round(12), "| sum(dx*xhat):", (dx * xhat_ref).sum(0).round(12))
print("✅ NumPy BN forward + backward match PyTorch")
'''),
    md(r'''
### Exercise 8.2 — your own finite-difference gradient check

Interviewers love "how do you know your backward is right?" Without autograd, the answer is a **numerical gradient**: for a scalar loss $L = \sum(\text{out}\odot\text{dout})$, perturb each input entry by $\pm h$ and use the central difference $\frac{L(x+h) - L(x-h)}{2h}$ (error $O(h^2)$). Compare with the **relative error** $\frac{|a-b|}{\max(|a|+|b|, \epsilon)}$; in float64 with $h\approx10^{-5}$ you should see $<10^{-7}$.

**Why central differences and why $h\approx10^{-5}$.** Taylor-expand $L(x\pm h e_i)=L\pm h\,\partial_iL+\frac{h^2}{2}\partial_i^2L\pm\frac{h^3}{6}\partial_i^3L+O(h^4)$. Subtracting the two cancels the even-order terms, so $\frac{L(x+h)-L(x-h)}{2h}=\partial_iL+\frac{h^2}{6}\partial_i^3L+O(h^4)$: truncation error $O(h^2)$ (the one-sided difference has $O(h)$). Each evaluation of $L$ also carries a rounding error of about $u|L|$ ($u\approx1.1\times10^{-16}$ in float64), which the division by $2h$ amplifies to about $u|L|/h$. The total $\frac{h^2}{6}|\partial^3L|+\frac{u|L|}{h}$ is minimized at $h\sim u^{1/3}\approx5\times10^{-6}$, giving an error around $u^{2/3}\approx10^{-11}$ relative to the function scale. Too small an $h$ is as bad as too large; in float32 ($u\approx6\times10^{-8}$) the best $h$ is about $10^{-3}$ and the check is far less sharp, which is why gradient checks are done in float64. Cost: $2\cdot(\text{number of inputs})$ forward passes, so only for tiny shapes.
'''),
    ex(r'''
def numerical_grad(f, x, dout, h=1e-5):
    """f: ndarray -> ndarray (same shape as dout). Return d/dx of sum(f(x) * dout) via central
    differences, same shape as x. Must not modify x permanently."""
    # TODO
    raise NotImplementedError

def rel_error(a, b):
    """Max elementwise relative error."""
    # TODO
    raise NotImplementedError
''', r'''
def numerical_grad(f, x, dout, h=1e-5):
    """f: ndarray -> ndarray (same shape as dout). Return d/dx of sum(f(x) * dout) via central
    differences, same shape as x. Must not modify x permanently."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + h; lp = (f(x) * dout).sum()
        x[i] = old - h; lm = (f(x) * dout).sum()
        x[i] = old                                   # restore
        grad[i] = (lp - lm) / (2 * h)
    return grad

def rel_error(a, b):
    """Max elementwise relative error."""
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12)))
'''),
    code(r'''
x = rng.normal(size=(6, 4)); g = rng.normal(size=4); b = rng.normal(size=4); dout = rng.normal(size=(6, 4))
_, cache = bn_forward_np(x, g, b)
dx, dg, db = bn_backward_np(dout, cache)
x_copy = x.copy()
dx_num = numerical_grad(lambda v: bn_forward_np(v, g, b)[0], x, dout)
dg_num = numerical_grad(lambda v: bn_forward_np(x, v, b)[0], g, dout)
db_num = numerical_grad(lambda v: bn_forward_np(x, g, v)[0], b, dout)
errs = [rel_error(dx, dx_num), rel_error(dg, dg_num), rel_error(db, db_num)]
print("relative errors (dx, dgamma, dbeta):", ["%.1e" % e for e in errs])
assert max(errs) < 1e-6 and same_values(x, x_copy), "numerical_grad must restore x"
# numerical_grad on a function with a known gradient: d/dx sum(x**3 * dout) = 3 x**2 * dout
_xx = rng.normal(size=(3, 2)); _dd = rng.normal(size=(3, 2))
assert_close(numerical_grad(lambda v: v ** 3, _xx.copy(), _dd), 3 * _xx ** 2 * _dd, atol=1e-6, rtol=1e-6)
assert_close(rel_error(np.array([1.0, 2.0]), np.array([1.0, 2.2])), 0.2 / 4.2, atol=1e-6, rtol=1e-6)
print("✅ analytic gradients agree with finite differences")
'''),
    md(r'''
### Exercise 8.3 — follow-up: "Now the input is `(N, C, H, W)`."

🗣️ *"Per-channel statistics, so I'll move C to the last axis and flatten everything else into rows: `(N·H·W, C)`. Then the 2-D forward and backward apply unchanged, and I reshape the gradient back. The only thing that changes is m = N·H·W instead of N."*
'''),
    ex(r'''
def bn4d_forward_np(x, gamma, beta, eps=1e-5):
    """x: (N, C, H, W); gamma, beta: (C,). Return (out, cache) reusing bn_forward_np."""
    # TODO
    raise NotImplementedError

def bn4d_backward_np(dout, cache):
    """dout: (N, C, H, W). Return (dx, dgamma, dbeta) reusing bn_backward_np."""
    # TODO
    raise NotImplementedError
''', r'''
def bn4d_forward_np(x, gamma, beta, eps=1e-5):
    """x: (N, C, H, W); gamma, beta: (C,). Return (out, cache) reusing bn_forward_np."""
    N, C, H, W = x.shape
    x2 = x.transpose(0, 2, 3, 1).reshape(-1, C)                       # (N*H*W, C)
    out2, cache2 = bn_forward_np(x2, gamma, beta, eps)
    out = out2.reshape(N, H, W, C).transpose(0, 3, 1, 2)
    return out, (cache2, x.shape)

def bn4d_backward_np(dout, cache):
    """dout: (N, C, H, W). Return (dx, dgamma, dbeta) reusing bn_backward_np."""
    cache2, (N, C, H, W) = cache
    d2 = dout.transpose(0, 2, 3, 1).reshape(-1, C)
    dx2, dgamma, dbeta = bn_backward_np(d2, cache2)
    return dx2.reshape(N, H, W, C).transpose(0, 3, 1, 2), dgamma, dbeta
'''),
    code(r'''
x = rng.normal(size=(2, 3, 4, 5)); g = rng.normal(size=3); b = rng.normal(size=3); dout = rng.normal(size=x.shape)
out, cache = bn4d_forward_np(x, g, b)
dx, dg, db = bn4d_backward_np(dout, cache)
xt = torch.tensor(x, requires_grad=True); gt = torch.tensor(g, requires_grad=True); bt = torch.tensor(b, requires_grad=True)
yt = F.batch_norm(xt, None, None, gt, bt, training=True); yt.backward(torch.tensor(dout))
assert_close(out, yt.detach()); assert_close(dx, xt.grad)
assert_close(dg, gt.grad); assert_close(db, bt.grad)
print("✅ (N, C, H, W) forward + backward match PyTorch")
'''),
    md(r'''
### Exercise 8.4 — follow-up: "What changes in eval mode?"

In eval mode $\mu_R, \sigma_R^2$ are **constants**, so BN is a per-channel affine map. The backward has **no cross-sample terms**: $dx = d\text{out}\cdot\gamma/\sqrt{\sigma_R^2+\epsilon}$. (This is also why eval-mode BN can be folded into the previous conv, §6.3.)
'''),
    ex(r'''
def bn_eval_forward_backward_np(x, dout, running_mean, running_var, gamma, beta, eps=1e-5):
    """x, dout: (N, D). Eval-mode forward with running stats, and its backward.
    Return (out, dx, dgamma, dbeta)."""
    # TODO
    raise NotImplementedError
''', r'''
def bn_eval_forward_backward_np(x, dout, running_mean, running_var, gamma, beta, eps=1e-5):
    """x, dout: (N, D). Eval-mode forward with running stats, and its backward.
    Return (out, dx, dgamma, dbeta)."""
    inv_std = 1.0 / np.sqrt(running_var + eps)
    xhat = (x - running_mean) * inv_std
    out = gamma * xhat + beta
    dx = dout * gamma * inv_std
    return out, dx, (dout * xhat).sum(0), dout.sum(0)
'''),
    code(r'''
x = rng.normal(size=(5, 4)); dout = rng.normal(size=(5, 4))
rm, rv = rng.normal(size=4), rng.uniform(0.5, 2.0, size=4); g, b = rng.normal(size=4), rng.normal(size=4)
out, dx, dg, db = bn_eval_forward_backward_np(x, dout, rm, rv, g, b)
xt = torch.tensor(x, requires_grad=True); gt = torch.tensor(g, requires_grad=True); bt = torch.tensor(b, requires_grad=True)
yt = F.batch_norm(xt, torch.tensor(rm), torch.tensor(rv), gt, bt, training=False); yt.backward(torch.tensor(dout))
assert_close(out, yt.detach()); assert_close(dx, xt.grad)
assert_close(dg, gt.grad); assert_close(db, bt.grad)
print("eval-mode sum(dx) is NOT zero in general:", dx.sum(0).round(3))
print("✅ eval-mode forward + backward")
'''),
    md(r'''
### Exercise 8.5 — find the bug: three classic broken backward passes

Each buggy version below **runs** and returns the right shapes, which is what makes these bugs dangerous. Run the numerical check on each, then fix `bn_backward_buggy` (it contains all three bugs).

- Bug A: forgetting the path through the mean (dropping the $-\sum d\hat x$ term).
- Bug B: forgetting the path through the variance (dropping the $-\hat x\sum d\hat x\,\hat x$ term).
- Bug C: using $N-1$ (unbiased) where the forward used $N$.
'''),
    code(r'''
# Self-contained reference forward for this exercise: it does not depend on YOUR bn_forward_np,
# so any cache layout you chose in 8.1 is fine. Its cache is the tuple (xhat, inv_std, gamma).
def _ref_bn_forward(x, gamma, beta, eps=1e-5):
    xc = x - x.mean(axis=0)
    inv_std = 1.0 / np.sqrt((xc ** 2).mean(axis=0) + eps)
    xhat = xc * inv_std
    return gamma * xhat + beta, (xhat, inv_std, gamma)

def bn_backward_no_mean_path(dout, cache):
    xhat, inv_std, gamma = cache; N = dout.shape[0]; dxhat = dout * gamma
    return (inv_std / N) * (N * dxhat - xhat * (dxhat * xhat).sum(0))
def bn_backward_no_var_path(dout, cache):
    xhat, inv_std, gamma = cache; N = dout.shape[0]; dxhat = dout * gamma
    return (inv_std / N) * (N * dxhat - dxhat.sum(0))
x = rng.normal(size=(6, 3)); g = rng.normal(size=3); b = rng.normal(size=3); dout = rng.normal(size=(6, 3))
_, cache = _ref_bn_forward(x, g, b)
dx_num = numerical_grad(lambda v: _ref_bn_forward(v, g, b)[0], x, dout)
for name, fn in [("no mean path", bn_backward_no_mean_path), ("no var path", bn_backward_no_var_path)]:
    print(f"{name:13s}: rel error {rel_error(fn(dout, cache), dx_num):.2e}  <- the numerical check catches it")
'''),
    ex(r'''
def bn_backward_buggy(dout, cache):
    """cache is the tuple (xhat, inv_std, gamma) produced by _ref_bn_forward above."""
    # TODO: fix the bugs (A, B and C above). Return (dx, dgamma, dbeta).
    xhat, inv_std, gamma = cache
    N = dout.shape[0]
    dbeta = dout.sum(axis=0)
    dgamma = (dout * xhat).sum(axis=0)
    dxhat = dout * gamma
    dx = (inv_std / (N - 1)) * (N * dxhat)
    return dx, dgamma, dbeta
''', r'''
def bn_backward_buggy(dout, cache):
    """cache is the tuple (xhat, inv_std, gamma) produced by _ref_bn_forward above."""
    # FIXED: divide by N (not N-1) and include both the mean path and the variance path.
    xhat, inv_std, gamma = cache
    N = dout.shape[0]
    dbeta = dout.sum(axis=0)
    dgamma = (dout * xhat).sum(axis=0)
    dxhat = dout * gamma
    dx = (inv_std / N) * (N * dxhat - dxhat.sum(axis=0) - xhat * (dxhat * xhat).sum(axis=0))
    return dx, dgamma, dbeta
'''),
    code(r'''
dx_fixed, dg_fixed, db_fixed = bn_backward_buggy(dout, cache)
assert rel_error(np.asarray(dx_fixed), dx_num) < 1e-6
assert_close(dg_fixed, (dout * cache[0]).sum(0)); assert_close(db_fixed, dout.sum(0))
# a second, independent input
x2 = rng.normal(size=(9, 2)) * 3 + 1; g2 = rng.normal(size=2); d2 = rng.normal(size=(9, 2))
_, cache2 = _ref_bn_forward(x2, g2, np.zeros(2))
assert rel_error(np.asarray(bn_backward_buggy(d2, cache2)[0]), numerical_grad(lambda v: _ref_bn_forward(v, g2, np.zeros(2))[0], x2, d2)) < 1e-6
print("✅ bug fixed: matches the numerical gradient")
'''),
    md(r'''
### More follow-ups for this question (answer out loud)

<details><summary>"What's the time and memory cost of your backward? Can you save memory?"</summary>

Time O(N·D) — two reductions over the batch plus elementwise work, same order as forward. Memory: the cache stores `xhat` (N·D) + `inv_std` (D). To save memory you can store only `x` (which the previous layer often keeps anyway) and `mu`, `inv_std`, and recompute `xhat` in backward — trading a little compute for one activation-sized buffer (this is what fused / in-place BN implementations do).
</details>

<details><summary>"Why does sum(dx) = 0 in training mode?"</summary>

BN's output is invariant to adding a constant to every sample of a feature (the mean subtracts it), so the loss is constant along that direction and the gradient must be orthogonal to it: $\sum_i dx_i = 0$. Similarly, invariance to scaling the centered input gives $\sum_i dx_i\hat x_i = 0$, but only when $\epsilon=0$: with $\epsilon>0$ the sum equals $\frac{\epsilon}{\sigma^2+\epsilon}\,s\sum_i d\hat x_i\hat x_i$ (§5.3, Theorem B), small but not zero, which is why the printout of Exercise 8.1 shows values of order $10^{-7}$ to $10^{-5}$ for `sum(dx*xhat)` while `sum(dx)` is at rounding level. Good sanity checks, but neither holds in eval mode (§5.5).
</details>

<details><summary>"How would you derive it if you forgot the compact formula?"</summary>

Draw the graph x → (mu) → xc → (var) → inv_std → xhat → y and backprop node by node (§5, Exercise 5.1): dxhat → dvar → dmu → dx with three contributions. Then simplify using $\sum_i (x_i-\mu) = 0$. Writing the staged version first and then the compact one is a perfectly good interview answer.
</details>

<details><summary>"How does this differ for LayerNorm?"</summary>

Same formula, but the reductions run over the feature axis of each sample instead of over the batch (see Chapter 08): `sum(axis=1, keepdims=True)` instead of `sum(axis=0)`, and dgamma/dbeta are summed over the batch (and tokens).
</details>
'''),
    md(r'''
## Interview follow-up Q&A (self-test)

<details><summary>1. Why normalize with the biased var but use the unbiased var for running_var?</summary>

When normalizing, what we want is the standardization of "this batch itself" (the biased variance makes the variance of $\hat{x}$ equal to $\sigma^2/(\sigma^2+\epsilon)$, i.e. 1 up to $\epsilon$; the unbiased one would give $\frac{m-1}{m}$ of that); running_var is an estimate of the **population variance**, and only the unbiased version is an unbiased estimator: $\mathbb E[\sigma_B^2]=\frac{m-1}{m}\sigma_*^2$ for i.i.d. values (derivation in §1.2). That is what PyTorch does. Caveat: spatial positions are correlated, so the i.i.d. assumption is only approximate, and for large $m$ the factor $\frac{m}{m-1}$ is negligible.
</details>

<details><summary>2. What does momentum=0.1 mean? Is it the same as in Keras/TF?</summary>

PyTorch: the new value has weight 0.1. TF/Keras: `momentum=0.99` is the weight of the **old value**. The two are in opposite directions — a common bug when porting models across frameworks.
</details>

<details><summary>3. Where does eps go? Why not sqrt(var)+eps?</summary>

$\sqrt{\sigma^2+\epsilon}$ (the PyTorch convention). Both prevent division by zero, but the numbers differ; to match the reference it must go inside the sqrt. Putting it inside also keeps the derivative of the sqrt bounded when var=0.
</details>

<details><summary>4. In BN training, does the gradient of sample i in the batch depend on sample j?</summary>

Yes, through $\mu$ and $\sigma^2$. In the compact backward, $\sum_j d\hat{x}_j$ and $\sum_j d\hat{x}_j\hat{x}_j$ are the coupling terms. Precisely, from the Jacobian of §5.2 the off-diagonal entries are $\partial\hat x_j/\partial x_i=-\frac{s}{m}(1+\hat x_i\hat x_j)$ for $i\ne j$: each is $O(1/m)$, so the coupling per pair shrinks as the batch grows but never vanishes. In eval mode the Jacobian is diagonal (§5.5).
</details>

<details><summary>5. Complexity?</summary>

Time O(N·C·H·W), two passes (mean, var) + one pass for the output; extra memory O(C) for statistics, and backward needs to cache $\hat{x}$ (or recompute from x and invstd to save memory).
</details>

<details><summary>6. What happens if a batch consists entirely of identical images?</summary>

At each spatial position the N values are identical, but there is still variance along the spatial dims, so it's generally fine; but if all `N*H*W` values are identical, var=0, the output = beta, and running_var gets pulled toward 0, which may amplify noise at eval time later.
</details>

<details><summary>7. How do you verify your implementation is correct (without relying on nn.BatchNorm)?</summary>

(a) A hand-computed 2×2 example; (b) property test: with gamma=1, beta=0 the output has per-channel mean≈0, var≈1; (c) invariance: applying $a x + b$ (a>0, per channel) to the input leaves the output unchanged (exactly for the shift; for the scale only up to $\epsilon$, so test with large-variance data or a tolerance); (d) backward: finite differences / gradcheck; (e) the $\sum dx = 0$ property.
</details>

<details><summary>8. What is Ghost BatchNorm?</summary>

Split a large batch into several "virtual small batches" and compute statistics for each, to simulate the regularizing noise of small batches (used in large-batch training). Implementation: reshape to `(G, N/G, C, ...)` and reduce over dims (1, 3, 4).
</details>
'''),
]
