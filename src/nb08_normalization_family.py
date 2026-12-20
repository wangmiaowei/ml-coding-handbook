from build import md, code, ex

CELLS = [
    md(r'''
# 08 · Normalization Family: LayerNorm / RMSNorm / GroupNorm / InstanceNorm / AdaLN

> A classic interview prompt: "implement or reason about a familiar ML operation, such as batch normalization".
> For the full BatchNorm deep dive see **Chapter 07**; this chapter treats BN as the "known reference point" and focuses on the fact that **the other normalizations just change the axes you reduce over**,
> plus the variants you will actually meet in Transformers / DiT (Diffusion Transformer, the workhorse architecture of video generation & world models).

## Learning goals
1. State the difference between BN / LN / IN / GN in one sentence: **over which axes you compute mean/var** (shape reasoning).
2. Implement LayerNorm (last-dim and (C,H,W)), RMSNorm, GroupNorm (the reshape trick), and InstanceNorm from scratch, and check them against `F.*`.
3. Understand the shapes of the affine parameters: per-channel `(C,)` vs per-element `normalized_shape`.
4. Implement DiT-style **AdaLN / AdaLN-Zero** and FiLM conditional modulation (broadcasting `[:, None]`).
5. Derive **LayerNorm backward** by hand, check it against autograd in float64, and write an `autograd.Function` that passes `gradcheck`.
6. Numerical issues: where eps goes, computing statistics in fp32 under fp16, masked mean under a padding mask.

## Estimated time
- Read through + run the solutions: 45 min
- Do all exercises yourself: 2–2.5 h
- Quick pre-interview review (only the ⚠️ and Q&A): 15 min
'''),
    code(r'''
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),
    md(r'''
## 1. A unified view: every Norm = standardize over some axes + affine

**Notation.** Let $x$ be a tensor and $i$ a multi-index into it, e.g. $i=(n,c,h,w)$ for $x\in\mathbb R^{N\times C\times H\times W}$. A normalization layer **partitions** the indices into disjoint groups $\mathcal S$ ("statistics groups"); each element $x_i$ belongs to exactly one group $\mathcal S(i)$, and every group gets its own mean and variance. $|\mathcal S|$ is the number of elements in the group, $\epsilon>0$ a small constant, and $\gamma,\beta$ learnable tensors that broadcast against $x$. For any normalization, for $i\in\mathcal S$:

$$
\hat{x}_i = \frac{x_i - \mu_{\mathcal{S}}}{\sqrt{\sigma^2_{\mathcal{S}} + \epsilon}},\qquad
\mu_{\mathcal{S}} = \frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}} x_i,\qquad
\sigma^2_{\mathcal{S}} = \frac{1}{|\mathcal{S}|}\sum_{i\in\mathcal{S}} (x_i-\mu_{\mathcal{S}})^2
$$

$$
y = \gamma \odot \hat{x} + \beta
$$

The only differences are the **set $\mathcal{S}$ (the axes you reduce over)** and the **shapes of $\gamma,\beta$**. For image features `x: (N, C, H, W)`:

```
Each cell = the H×W plane of one (n, c); █ = the range covered by one set of mean/var (taking the first group as an example)

        BatchNorm          LayerNorm          InstanceNorm       GroupNorm (G=2)
        n0 n1 n2 n3        n0 n1 n2 n3        n0 n1 n2 n3        n0 n1 n2 n3
   c0   █  █  █  █         █  ·  ·  ·         █  ·  ·  ·         █  ·  ·  ·
   c1   ·  ·  ·  ·         █  ·  ·  ·         ·  ·  ·  ·         █  ·  ·  ·
   c2   ·  ·  ·  ·         █  ·  ·  ·         ·  ·  ·  ·         ·  ·  ·  ·
   c3   ·  ·  ·  ·         █  ·  ·  ·         ·  ·  ·  ·         ·  ·  ·  ·

reduce dims   (0, 2, 3)          (1, 2, 3)          (2, 3)             (C/G, H, W) of (N,G,C/G,H,W)
#stats        C                  N                  N·C                N·G
stat shape    (1, C, 1, 1)       (N, 1, 1, 1)       (N, C, 1, 1)       (N, G, 1, 1, 1)
Depends on batch?   yes (train/eval differ) no                 no                 no
Typical affine   per-channel (C,)   per-element (C,H,W) per-channel (C,)  per-channel (C,)
```

| Norm | Usage on Transformer tokens `(B, T, D)` |
|---|---|
| LayerNorm | reduce `D` (each token independent) |
| RMSNorm | reduce `D`, but no mean subtraction (LLaMA, many video DiTs) |
| BatchNorm | reduce `(B, T)`, needs padding masks, and depends on the batch → rarely used in transformers |

**Key points**:
- Always use `keepdim=True` when reducing, so the result can broadcast straight back to `x`.
- Use the **biased** variance (divide by $|\mathcal{S}|$, `unbiased=False` / `correction=0`), consistent with PyTorch's forward.
- $\epsilon$ goes **inside the sqrt**: $\sqrt{\sigma^2+\epsilon}$.

🗣️ **How to say it in the interview (English narration)**
> "All of these normalizations compute the same thing — subtract the mean and divide by the standard deviation — they only differ in which axes we reduce over.
> For an (N, C, H, W) tensor, BatchNorm reduces over N, H, W so we get one statistic per channel; LayerNorm reduces over C, H, W so we get one per sample.
> I'll use keepdim=True so the statistics broadcast back against x, and I'll use the biased variance to match PyTorch."
'''),
    ex(r'''
def normalize(x, dims, eps=1e-5):
    """Standardize x over the axes in `dims` (no affine).
    x: any shape; dims: tuple of ints (may be negative).
    Returns tensor of same shape as x: (x - mean) / sqrt(var + eps), biased variance.
    """
    # TODO
    raise NotImplementedError
''', r'''
def normalize(x, dims, eps=1e-5):
    """Standardize x over the axes in `dims` (no affine).
    x: any shape; dims: tuple of ints (may be negative).
    Returns tensor of same shape as x: (x - mean) / sqrt(var + eps), biased variance.
    """
    dims = tuple(dims)
    mean = x.mean(dim=dims, keepdim=True)
    var = (x - mean).pow(2).mean(dim=dims, keepdim=True)  # biased, two-pass (stable)
    return (x - mean) / torch.sqrt(var + eps)
'''),
    code(r'''
# tests: the SAME helper reproduces BN (train mode) / LN / IN just by changing dims
x = torch.randn(4, 6, 5, 5)
assert_close(normalize(x, (0, 2, 3)), F.batch_norm(x, None, None, training=True, eps=1e-5))
assert_close(normalize(x, (1, 2, 3)), F.layer_norm(x, x.shape[1:], eps=1e-5))
assert_close(normalize(x, (2, 3)), F.instance_norm(x, eps=1e-5))
# negative dims also work; tokens (B,T,D)
t = torch.randn(2, 7, 16)
assert_close(normalize(t, (-1,)), F.layer_norm(t, (16,)))
print("✅ normalize")
'''),
    md(r'''
⚠️ **Common pitfalls**
- Forgetting `keepdim=True` → `(N,C,H,W) - (C,)` broadcasts against the **last dim** (W), and the result is silently wrong (when C==W there is not even an error!).
- `torch.var` is **unbiased** by default (divides by n-1). For the forward normalize use `unbiased=False` / `correction=0`; only BN's running_var uses the unbiased one (see Chapter 07).
- `x.std() + eps` ≠ `sqrt(var + eps)`. The former has a NaN gradient when var=0 (the derivative of sqrt at 0 is infinite).
- Computing var in one pass with $E[x^2]-E[x]^2$: with a large mean you get catastrophic cancellation, even negative values → sqrt NaN. Use two-pass or Welford.
'''),
    md(r'''
### 1.1 Which axes, and why: the statistics groups written out

For $x\in\mathbb R^{N\times C\times H\times W}$, with $G$ groups of $C/G$ consecutive channels for GroupNorm:

| Norm | one statistics group $\mathcal S$ | $\lvert\mathcal S\rvert$ | number of groups |
|---|---|---|---|
| BatchNorm | $\{(n,c,h,w): \text{all } n,h,w\}$ for a fixed $c$ | $NHW$ | $C$ |
| LayerNorm | $\{(n,c,h,w): \text{all } c,h,w\}$ for a fixed $n$ | $CHW$ | $N$ |
| InstanceNorm | $\{(n,c,h,w): \text{all } h,w\}$ for fixed $(n,c)$ | $HW$ | $NC$ |
| GroupNorm | $\{(n,c,h,w): c\in[g\tfrac CG,(g+1)\tfrac CG),\ \text{all } h,w\}$ for fixed $(n,g)$ | $\tfrac CG HW$ | $NG$ |
| LayerNorm on tokens $(B,T,D)$ | $\{(b,t,d): \text{all } d\}$ for fixed $(b,t)$ | $D$ | $BT$ |

**Definition (batch independence).** A layer is batch-independent if the output for sample $n$ depends only on the input of sample $n$.

**Proposition.** A normalization is batch-independent if and only if no statistics group contains elements of two different samples. BatchNorm (training mode) is the only one in the table that violates this.
*Proof.* (If) The statistics of a group are functions of that group's elements only. If all of them belong to sample $n$, then every $\hat x_i$ with $i$ in the group, and hence $y_i$, depends on sample $n$ alone. (Only if) If a group $\mathcal S$ contains $i$ from sample $n$ and $j$ from sample $n'\neq n$, the Jacobian of Chapter 07, §5.2 gives $\partial\hat x_i/\partial x_j=-\frac{1}{|\mathcal S|\sqrt{\sigma_{\mathcal S}^2+\epsilon}}(1+\hat x_i\hat x_j)$, which is nonzero except on the measure-zero set $\hat x_i\hat x_j=-1$. So the output of sample $n$ moves when sample $n'$ changes. $\blacksquare$

Consequences of batch independence (LN, RMSNorm, GN, IN):
1. Train and eval modes compute the same function: no running statistics, no train/eval gap, nothing to fold or recalibrate.
2. Batch size 1 works, and so does streaming / autoregressive decoding where one token arrives at a time.
3. The Jacobian is block-diagonal across samples: no gradient coupling and no information leakage between samples (BN's leakage is why contrastive methods needed "shuffle BN").
4. No cross-device communication (no SyncBN).

Why each layer reduces over the axes it does:
- **BN** pools the most elements per group ($NHW$), so with large batches its statistics are the least noisy, and in eval mode they are constants that fold into the previous conv (Chapter 07, §6.3). The price is batch dependence.
- **LN on tokens** treats a token's $D$ features as one vector and normalizes its scale and offset; tokens never see each other, so padding and sequence length do not matter.
- **IN** removes each channel's per-image mean and standard deviation, which encode contrast and colour ("style"); that is exactly what style transfer wants to discard, and too much information to discard for recognition.
- **GN** is the compromise for convolutional nets with small batches: each group still has $\tfrac CG HW$ elements (thousands at typical sizes, so stable statistics even with $N=1$), but different groups of channels keep separate statistics. $G=1$ recovers LN over $(C,H,W)$ (all channels forced to share one mean and variance) and $G=C$ recovers IN.

**Invariances** (used for the backward in §8). Inside each group, replacing $x_{\mathcal S}$ by $a\,x_{\mathcal S}+b\mathbf 1$ ($a>0$) leaves $\hat x_{\mathcal S}$ unchanged: exactly for the shift $b$, and for the scale $a$ only when $\epsilon=0$ (since $\epsilon$ is not rescaled). By the invariance lemma of Chapter 07, §5.3, every group therefore satisfies $\sum_{i\in\mathcal S}dx_i=0$ exactly and $\sum_{i\in\mathcal S}\hat x_i\,dx_i\approx0$ up to a relative $\epsilon/(\sigma_{\mathcal S}^2+\epsilon)$. RMSNorm (§4) has only the scale invariance.
'''),
    code(r'''
# Batch independence, tested directly: change sample 1 and look at sample 0's output
torch.manual_seed(0)
x = torch.randn(4, 8, 5, 5)
x2 = x.clone(); x2[1] = 10 * torch.randn(8, 5, 5) + 3
layers = {
    "BatchNorm (train)": lambda t: F.batch_norm(t, None, None, training=True),
    "LayerNorm (C,H,W)": lambda t: F.layer_norm(t, t.shape[1:]),
    "InstanceNorm":      lambda t: F.instance_norm(t),
    "GroupNorm (G=4)":   lambda t: F.group_norm(t, 4),
}
for name, f in layers.items():
    changed = not torch.allclose(f(x)[0], f(x2)[0])
    print(f"{name:18s}: sample 0 output changed = {changed}")
    assert changed == name.startswith("BatchNorm")
print("✅ only BatchNorm couples samples")
'''),
    md(r'''
## 2. LayerNorm

### 2.1 LN in a Transformer: `(B, T, D)`, reduce only the last dim

$$
\mu_{b,t} = \frac1D\sum_{d} x_{b,t,d},\quad
\sigma^2_{b,t} = \frac1D\sum_d (x_{b,t,d}-\mu_{b,t})^2,\quad
y_{b,t,d} = \gamma_d\,\frac{x_{b,t,d}-\mu_{b,t}}{\sqrt{\sigma^2_{b,t}+\epsilon}} + \beta_d
$$

- Statistics have shape `(B, T, 1)`; $\gamma,\beta$ have shape `(D,)`, broadcasting along the last dim.
- **Why do transformers use LN rather than BN?**
  1. **Batch independence**: each token computes its own statistics, train/eval behavior is identical, no running stats are needed, and batch size=1 works (inference, autoregressive generation).
  2. **Variable-length sequences / padding**: BN needs statistics across (B,T), and padding tokens contaminate them; LN is per-token, so padding does not affect valid tokens.
  3. During autoregressive decoding only one token arrives at a time, so BN's batch statistics are meaningless.
  4. Distributed training does not need SyncBN.

### 2.2 The general form: `normalized_shape`
`F.layer_norm(x, normalized_shape)` normalizes over the **last `len(normalized_shape)` dims**, and the affine is **per-element**:
`weight.shape == normalized_shape`. For example, on a CNN with `normalized_shape=(C,H,W)`, $\gamma$ has $C\cdot H\cdot W$ parameters (unlike GN's per-channel).
'''),
    ex(r'''
def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    """LayerNorm over the LAST len(normalized_shape) dims.
    x: (..., *normalized_shape)
    weight, bias: None or shape == normalized_shape (per-element affine)
    Returns same shape as x.
    Raise ValueError if x's trailing dims don't match normalized_shape.
    """
    # TODO
    raise NotImplementedError
''', r'''
def layer_norm(x, normalized_shape, weight=None, bias=None, eps=1e-5):
    """LayerNorm over the LAST len(normalized_shape) dims.
    x: (..., *normalized_shape)
    weight, bias: None or shape == normalized_shape (per-element affine)
    Returns same shape as x.
    Raise ValueError if x's trailing dims don't match normalized_shape.
    """
    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)
    normalized_shape = tuple(normalized_shape)
    k = len(normalized_shape)
    if tuple(x.shape[-k:]) != normalized_shape:
        raise ValueError(f"trailing dims {tuple(x.shape[-k:])} != normalized_shape {normalized_shape}")
    dims = tuple(range(-k, 0))
    mean = x.mean(dim=dims, keepdim=True)
    var = x.var(dim=dims, unbiased=False, keepdim=True)
    y = (x - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight          # (*normalized_shape) broadcasts against trailing dims
    if bias is not None:
        y = y + bias
    return y
'''),
    code(r'''
# tests
# (B, T, D) tokens
x = torch.randn(2, 5, 32); w = torch.randn(32); b = torch.randn(32)
assert_close(layer_norm(x, (32,), w, b), F.layer_norm(x, (32,), w, b))
assert_close(layer_norm(x, 32), F.layer_norm(x, (32,)))
# (N, C, H, W) over (C, H, W) with per-element affine
x = torch.randn(3, 4, 6, 6); w = torch.randn(4, 6, 6); b = torch.randn(4, 6, 6)
assert_close(layer_norm(x, (4, 6, 6), w, b), F.layer_norm(x, (4, 6, 6), w, b))
# matches nn.LayerNorm module
m = nn.LayerNorm((4, 6, 6)); nn.init.normal_(m.weight); nn.init.normal_(m.bias)
assert_close(layer_norm(x, (4, 6, 6), m.weight, m.bias), m(x))
# shape mismatch must raise
try:
    layer_norm(x, (6, 4, 6)); raise AssertionError("should have raised")
except ValueError:
    pass
# edge case: constant row -> output = bias (x_hat = 0), no NaN thanks to eps
c = torch.full((2, 8), 3.0)
out = layer_norm(c, 8, torch.ones(8), torch.arange(8.0))
assert_close(out, torch.arange(8.0).expand(2, 8))
print("✅ layer_norm")
'''),
    md(r'''
### 2.3 The interviewer changes the constraint: "now the feature map is (N, C, H, W), but I want ConvNeXt-style LayerNorm — normalize over C only"

This is called **channels-first LayerNorm / LayerNorm2d**: one set of statistics per pixel position (n, h, w), reduce `dim=1`, the affine is `(C,)`,
and it must be reshaped to `(1, C, 1, 1)` to broadcast. An equivalent formulation: `permute(0,2,3,1)` → last-dim LN → `permute(0,3,1,2)`.

🗣️ **How to say it in the interview**
> "Here the normalized axis is the channel axis, which is not the last one, so I reduce over dim=1 with keepdim and reshape gamma to (1, C, 1, 1).
> As a sanity check I'll compare against permuting to channels-last and calling F.layer_norm."
'''),
    ex(r'''
def layer_norm_channels_first(x, weight, bias, eps=1e-6):
    """ConvNeXt-style LayerNorm2d.
    x: (N, C, H, W); weight, bias: (C,)
    Normalize over C only, independently for each (n, h, w). Returns (N, C, H, W).
    """
    # TODO
    raise NotImplementedError
''', r'''
def layer_norm_channels_first(x, weight, bias, eps=1e-6):
    """ConvNeXt-style LayerNorm2d.
    x: (N, C, H, W); weight, bias: (C,)
    Normalize over C only, independently for each (n, h, w). Returns (N, C, H, W).
    """
    mean = x.mean(dim=1, keepdim=True)                       # (N,1,H,W)
    var = x.var(dim=1, unbiased=False, keepdim=True)         # (N,1,H,W)
    xhat = (x - mean) / torch.sqrt(var + eps)
    return xhat * weight[None, :, None, None] + bias[None, :, None, None]
'''),
    code(r'''
# tests
x = torch.randn(2, 8, 5, 7); w = torch.randn(8); b = torch.randn(8)
ref = F.layer_norm(x.permute(0, 2, 3, 1), (8,), w, b, eps=1e-6).permute(0, 3, 1, 2)
assert_close(layer_norm_channels_first(x, w, b), ref)
print("✅ layer_norm_channels_first")
'''),
    md(r'''
## 3. InstanceNorm and GroupNorm

### 3.1 InstanceNorm
Each `(n, c)` plane is standardized separately: reduce `(H, W)` (for video `(N,C,T,H,W)` that is reduce `(T,H,W)`). Commonly used in style transfer: it erases each channel's "contrast/brightness" (i.e. the style statistics).
The affine of `F.instance_norm` is per-channel `(C,)`.

### 3.2 GroupNorm: the reshape trick
Split the C channels into G groups; the C/G channels in each group + all spatial positions share one set of statistics:

$$
x \in \mathbb{R}^{N\times C\times H\times W}
\;\xrightarrow{\text{reshape}}\;
\mathbb{R}^{N\times G\times (C/G)\times H\times W}
\;\xrightarrow{\text{reduce }(2,3,4)}\;
\mu,\sigma^2 \in \mathbb{R}^{N\times G\times 1\times1\times1}
$$

After normalizing, reshape back to `(N,C,H,W)`, **then** multiply by the per-channel $\gamma_c$ and add $\beta_c$ (the affine is per-channel, not per-group).

- Must have `C % G == 0`, otherwise raise an error (check this proactively in the interview).
- A more general formulation: `x.reshape(N, G, -1)` and then reduce the last dim — automatically supports any number of spatial dims (1D audio, 2D image, 3D video).
- **Special cases**:
  - `G = 1` ⇒ all channels in one group ⇒ equivalent to LayerNorm over `(C,H,W)` (but the affine is per-channel rather than per-element).
  - `G = C` ⇒ one channel per group ⇒ equivalent to InstanceNorm.
- Why diffusion U-Nets / video VAEs love GN (commonly G=32): the batch is tiny (a single GPU fits only 1–2 samples of high-resolution video), so BN's batch statistics are too noisy; GN is independent of batch size.

⚠️ **Common pitfalls**
- `reshape(N, G, C//G, H, W)` requires channels to be **contiguously grouped** (c0..c{C/G-1} form group 0), which matches PyTorch; don't write `reshape(N, C//G, G, ...)` (that is interleaved grouping).
- `.view` raises an error on non-contiguous tensors (e.g. after a permute); use `.reshape`.
- Multiplying by $\gamma$ without reshaping back → shapes don't match, or worse: it broadcasts to the wrong dimension.
'''),
    ex(r'''
def instance_norm(x, weight=None, bias=None, eps=1e-5):
    """x: (N, C, *spatial) with >= 1 spatial dim; weight, bias: None or (C,).
    Normalize each (n, c) slice over all spatial dims. Returns same shape as x.
    """
    # TODO
    raise NotImplementedError
''', r'''
def instance_norm(x, weight=None, bias=None, eps=1e-5):
    """x: (N, C, *spatial) with >= 1 spatial dim; weight, bias: None or (C,).
    Normalize each (n, c) slice over all spatial dims. Returns same shape as x.
    """
    dims = tuple(range(2, x.dim()))
    mean = x.mean(dim=dims, keepdim=True)
    var = x.var(dim=dims, unbiased=False, keepdim=True)
    y = (x - mean) / torch.sqrt(var + eps)
    shape = (1, -1) + (1,) * (x.dim() - 2)                   # (1, C, 1, ..., 1)
    if weight is not None:
        y = y * weight.reshape(shape)
    if bias is not None:
        y = y + bias.reshape(shape)
    return y
'''),
    code(r'''
# tests
x = torch.randn(3, 4, 6, 5); w = torch.randn(4); b = torch.randn(4)
assert_close(instance_norm(x), F.instance_norm(x))
assert_close(instance_norm(x, w, b), F.instance_norm(x, weight=w, bias=b))
v = torch.randn(2, 3, 4, 5, 5)   # video (N, C, T, H, W)
assert_close(instance_norm(v), F.instance_norm(v))
print("✅ instance_norm")
'''),
    ex(r'''
def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
    """x: (N, C, *spatial); weight, bias: None or (C,) (per-CHANNEL affine).
    Channels are split into `num_groups` contiguous groups of C // num_groups channels.
    Raise ValueError if C % num_groups != 0.
    Returns same shape as x.
    """
    # TODO
    raise NotImplementedError
''', r'''
def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
    """x: (N, C, *spatial); weight, bias: None or (C,) (per-CHANNEL affine).
    Channels are split into `num_groups` contiguous groups of C // num_groups channels.
    Raise ValueError if C % num_groups != 0.
    Returns same shape as x.
    """
    N, C = x.shape[:2]
    G = num_groups
    if C % G != 0:
        raise ValueError(f"num_channels {C} must be divisible by num_groups {G}")
    xg = x.reshape(N, G, -1)                                 # (N, G, C//G * prod(spatial))
    mean = xg.mean(dim=-1, keepdim=True)                     # (N, G, 1)
    var = xg.var(dim=-1, unbiased=False, keepdim=True)
    y = ((xg - mean) / torch.sqrt(var + eps)).reshape(x.shape)
    shape = (1, C) + (1,) * (x.dim() - 2)
    if weight is not None:
        y = y * weight.reshape(shape)
    if bias is not None:
        y = y + bias.reshape(shape)
    return y
'''),
    code(r'''
# tests
x = torch.randn(2, 12, 5, 5); w = torch.randn(12); b = torch.randn(12)
for G in (1, 2, 3, 4, 6, 12):
    assert_close(group_norm(x, G, w, b), F.group_norm(x, G, w, b))
v = torch.randn(2, 8, 3, 4, 4)   # video (N, C, T, H, W)
assert_close(group_norm(v, 4), F.group_norm(v, 4))
m = nn.GroupNorm(4, 8); nn.init.normal_(m.weight); nn.init.normal_(m.bias)
assert_close(group_norm(v, 4, m.weight, m.bias), m(v))
try:
    group_norm(x, 5); raise AssertionError("should raise for C % G != 0")
except ValueError as e:
    print("raised as expected:", e)
print("✅ group_norm")
'''),
    md(r'''
### 3.3 Verify the identities (great material for "validate with small examples" in the interview)
'''),
    code(r'''
x = torch.randn(2, 6, 4, 4)
# GN(G=1) == LN over (C,H,W)   (without affine)
assert_close(group_norm(x, 1), F.layer_norm(x, x.shape[1:]))
# GN(G=C) == InstanceNorm
assert_close(group_norm(x, 6), F.instance_norm(x))
# With affine they differ in PARAMETER COUNT: GN has 2*C, LN over (C,H,W) has 2*C*H*W
print("GN affine params:", sum(p.numel() for p in nn.GroupNorm(1, 6).parameters()),
      "| LN(C,H,W) affine params:", sum(p.numel() for p in nn.LayerNorm((6, 4, 4)).parameters()))
# LN output stats: each sample ~ mean 0, var 1 over (C,H,W)
y = group_norm(x, 1)
print("per-sample mean", y.mean((1, 2, 3)), "var", y.var((1, 2, 3), unbiased=False))
'''),
    md(r'''
## 4. RMSNorm (LLaMA / many modern DiTs)

$$
\mathrm{RMS}(x) = \sqrt{\frac1D\sum_{d=1}^D x_d^2 + \epsilon},\qquad
y = \frac{x}{\mathrm{RMS}(x)} \odot \gamma
$$

Notation: $x\in\mathbb R^{D}$ is one row (one token; the formula is applied independently to every row of `(..., D)`), $\gamma\in\mathbb R^D$, and the statistic $\mathrm{RMS}(x)$ is one scalar per row, shape `(..., 1)`.

- **No mean subtraction, no β**: only re-scaling, no re-centering. One fewer reduction, so faster; in practice quality is on par with LN.
- Invariance: LN is invariant to both **shift and scaling** of the input; RMSNorm is invariant only to **scaling** ($x \to a x$, $a>0$), and that only exactly when $\epsilon=0$: $\frac{ax}{\sqrt{a^2\,\mathrm{ms}(x)+\epsilon}}\ne\frac{x}{\sqrt{\mathrm{ms}(x)+\epsilon}}$ for $\epsilon>0$, where $\mathrm{ms}(x)=\frac1D\sum_d x_d^2$. That is why the test below uses `eps=0.0`.
- **Relation to LN.** Expanding the square, $\frac1D\sum_d x_d^2=\frac1D\sum_d(x_d-\mu)^2+2\mu\cdot\frac1D\sum_d(x_d-\mu)+\mu^2=\sigma^2+\mu^2$ (the middle term is $0$). So $\mathrm{RMS}(x)^2=\sigma^2+\mu^2+\epsilon$. When the input mean is $0$, $\mathrm{RMS}=\sqrt{\sigma^2+\epsilon}$ and $x=x-\mu$, so RMSNorm == LN without bias (same $\epsilon$). When $|\mu|\gg\sigma$, RMSNorm divides by roughly $|\mu|$ and keeps the offset: it does not center.
- In DiT/MMDiT you also commonly see **QK-Norm**: apply RMSNorm to the attention q and k (per head, normalizing `head_dim`) to prevent attention logits from exploding.
- The default eps of `nn.RMSNorm(D, eps=None)` is `torch.finfo(x.dtype).eps`, so pass eps explicitly when comparing.
'''),
    ex(r'''
def rms_norm(x, weight, eps=1e-6):
    """x: (..., D), weight: (D,) -> same shape as x.
    y = x / sqrt(mean(x^2 over last dim) + eps) * weight
    """
    # TODO
    raise NotImplementedError
''', r'''
def rms_norm(x, weight, eps=1e-6):
    """x: (..., D), weight: (D,) -> same shape as x.
    y = x / sqrt(mean(x^2 over last dim) + eps) * weight
    """
    rms = torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x / rms * weight
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 8); w = torch.randn(8)
ref = torch.nn.RMSNorm(8, eps=1e-6)
with torch.no_grad():
    ref.weight.copy_(w)
assert_close(rms_norm(x, w), ref(x))
# zero-mean input -> RMSNorm == LN without bias
z = x - x.mean(-1, keepdim=True)
assert_close(rms_norm(z, w, eps=1e-5), F.layer_norm(z, (8,), w, None, eps=1e-5))
# scale invariance (a > 0), but NOT shift invariance
assert_close(rms_norm(5 * x, w, eps=0.0), rms_norm(x, w, eps=0.0))
assert not is_close(rms_norm(x + 3, w), rms_norm(x, w))
# QK-norm usage: (B, heads, T, head_dim), normalize head_dim
q = torch.randn(2, 4, 10, 16)
assert rms_norm(q, torch.ones(16)).shape == q.shape
print("✅ rms_norm")
'''),
    md(r'''
## 5. Padding mask and masked statistics

**LayerNorm itself is immune to padding**: each token is normalized independently, and the values of padding tokens do not affect the output of valid tokens.
But whenever statistics are computed **across tokens** (mean pooling, BN over `(B,T)`, sequence-level norm, averaging a loss), you must use a mask:

$$
\text{masked\_mean}(x)_{b,:} = \frac{\sum_t m_{b,t}\,x_{b,t,:}}{\max\big(\sum_t m_{b,t},\,1\big)}
$$

- `mask` is usually a `(B, T)` bool (True=valid), and you need `mask[..., None]` to broadcast against `(B,T,D)`.
- **Edge case**: a sample that is entirely padding → denominator 0 → NaN. Use `clamp(min=1)` and make the output 0.
- Don't use `x[mask].mean()` to compute a per-sample mean (that mixes all samples together).
'''),
    code(r'''
# Demo: LN is per-token, so padded content never leaks into valid tokens
B, T, D = 2, 6, 8
x = torch.randn(B, T, D)
mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
x_garbage = x.clone(); x_garbage[~mask] = 1e4 * torch.randn_like(x_garbage[~mask])
assert_close(F.layer_norm(x, (D,))[mask], F.layer_norm(x_garbage, (D,))[mask])
print("LN valid-token outputs unchanged by padding content ✔")
# Edge: an all-zero padding token -> var = 0 -> (0-0)/sqrt(0+eps) = 0 (finite); with eps=0 -> NaN
zero_tok = torch.zeros(1, D)
print("eps=1e-5:", F.layer_norm(zero_tok, (D,), eps=1e-5)[0, :3], "| eps=0:", F.layer_norm(zero_tok, (D,), eps=0.0)[0, :3])
'''),
    ex(r'''
def masked_mean(x, mask):
    """x: (B, T, D) float; mask: (B, T) bool, True = valid token.
    Returns (B, D): mean over valid tokens of each sample. A sample with NO valid
    tokens must give zeros (not NaN).
    """
    # TODO
    raise NotImplementedError


def masked_feature_norm(x, mask, eps=1e-5):
    """BatchNorm-style normalization for padded sequences (training statistics only).
    x: (B, T, D); mask: (B, T) bool.
    For each feature d, compute mean / biased var over ALL valid tokens in the batch
    (i.e. over the set {(b, t) : mask[b, t]}), normalize valid tokens with them,
    and set padded positions of the output to 0. Returns (B, T, D).
    """
    # TODO
    raise NotImplementedError
''', r'''
def masked_mean(x, mask):
    """x: (B, T, D) float; mask: (B, T) bool, True = valid token.
    Returns (B, D): mean over valid tokens of each sample. A sample with NO valid
    tokens must give zeros (not NaN).
    """
    m = mask.to(x.dtype).unsqueeze(-1)                       # (B, T, 1)
    total = (x * m).sum(dim=1)                               # (B, D)
    count = m.sum(dim=1).clamp(min=1.0)                      # (B, 1)
    return total / count


def masked_feature_norm(x, mask, eps=1e-5):
    """BatchNorm-style normalization for padded sequences (training statistics only).
    x: (B, T, D); mask: (B, T) bool.
    For each feature d, compute mean / biased var over ALL valid tokens in the batch
    (i.e. over the set {(b, t) : mask[b, t]}), normalize valid tokens with them,
    and set padded positions of the output to 0. Returns (B, T, D).
    """
    m = mask.to(x.dtype).unsqueeze(-1)                       # (B, T, 1)
    n = m.sum().clamp(min=1.0)
    mean = (x * m).sum(dim=(0, 1), keepdim=True) / n         # (1, 1, D)
    var = (((x - mean) * m) ** 2).sum(dim=(0, 1), keepdim=True) / n
    return (x - mean) / torch.sqrt(var + eps) * m
'''),
    code(r'''
# tests
B, T, D = 3, 5, 4
x = torch.randn(B, T, D)
mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
mm = masked_mean(x, mask)
assert mm.shape == (B, D)
assert_close(mm[0], x[0, :3].mean(0))
assert_close(mm[1], x[1].mean(0))
assert_close(mm[2], torch.zeros(D))        # all-padding sample -> zeros, no NaN

mask2 = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
y = masked_feature_norm(x, mask2)
ref_valid = F.batch_norm(x[mask2], None, None, training=True, eps=1e-5)   # (num_valid, D)
assert_close(y[mask2], ref_valid)
assert (y[~mask2] == 0).all()
# padding content must not matter
x_bad = x.clone(); x_bad[~mask2] = 1e6
assert_close(masked_feature_norm(x_bad, mask2), y)
print("✅ masked_mean / masked_feature_norm")
'''),
    md(r'''
## 6. Numerical stability: LayerNorm under fp16 / bf16

In mixed-precision training the activations are fp16/bf16, but **the norm statistics should be computed in fp32** (PyTorch's fused LN kernel, Apex,
and most DiT code do this; many RMSNorm implementations explicitly write `x.float()`). Reasons:

| Problem | Explanation |
|---|---|
| Overflow | The fp16 max is 65504. With $x \approx 300$, $x^2 = 9\times10^4$ → `inf`. |
| Precision | fp16 has only a 10-bit mantissa (~3 decimal digits); `sum` over many elements has large accumulation error; bf16 has only a 7-bit mantissa. |
| cancellation | $E[x^2]-E[x]^2$ subtracts two large numbers, and the result can be negative → `sqrt(negative)` = NaN. |
| eps underflow | `1e-12` is 0 in fp16 (smallest subnormal ≈ 6e-8). Choose eps by dtype or add it in fp32. |

Recipe: `x32 = x.float()` → compute mean/var/normalize → **cast back to the original dtype** → then apply the affine (or finish the affine in fp32 and then cast; both are common).

🗣️ **How to say it in the interview**
> "In mixed precision I'd upcast to fp32 for the reduction, because squaring values around a few hundred already overflows fp16, and summing many low-precision numbers loses accuracy.
> I'd also use the two-pass variance rather than E[x²] − E[x]², which suffers from catastrophic cancellation. Then I cast back to the input dtype so the rest of the network stays in half precision."
'''),
    code(r'''
x16 = (torch.randn(4, 512) * 0.5 + 300).half()
naive_var = (x16 * x16).mean(-1) - x16.mean(-1) ** 2          # all in fp16
print("naive fp16 E[x^2]-E[x]^2:", naive_var)
assert not torch.isfinite(naive_var).all()
good_var = x16.float().var(-1, unbiased=False)
print("fp32 two-pass var:", good_var)
# even in fp32, the one-pass formula loses precision when mean >> std:
xb = torch.randn(10000, dtype=torch.float64) + 1e4
one_pass = (xb.float().pow(2).mean() - xb.float().mean() ** 2).item()
print(f"true var {xb.var(unbiased=False).item():.4f} | fp32 one-pass {one_pass:.4f} | fp32 two-pass {xb.float().var(unbiased=False).item():.4f}")
'''),
    ex(r'''
def layer_norm_fp32_stats(x, weight, bias, eps=1e-5):
    """Mixed-precision-safe LayerNorm over the last dim.
    x: (..., D) in any float dtype (e.g. float16); weight, bias: (D,) same dtype as x.
    Compute statistics and normalization in float32, apply affine in float32,
    return a tensor with the SAME dtype as x. Must be finite for |x| ~ 300 in fp16.
    """
    # TODO
    raise NotImplementedError
''', r'''
def layer_norm_fp32_stats(x, weight, bias, eps=1e-5):
    """Mixed-precision-safe LayerNorm over the last dim.
    x: (..., D) in any float dtype (e.g. float16); weight, bias: (D,) same dtype as x.
    Compute statistics and normalization in float32, apply affine in float32,
    return a tensor with the SAME dtype as x. Must be finite for |x| ~ 300 in fp16.
    """
    orig_dtype = x.dtype
    x32 = x.float()
    mean = x32.mean(-1, keepdim=True)
    var = (x32 - mean).pow(2).mean(-1, keepdim=True)
    y = (x32 - mean) * torch.rsqrt(var + eps)
    y = y * weight.float() + bias.float()
    return y.to(orig_dtype)
'''),
    code(r'''
# tests
x16 = (torch.randn(4, 64) * 0.5 + 300).half()
w16 = torch.randn(64).half(); b16 = torch.randn(64).half()
out = layer_norm_fp32_stats(x16, w16, b16)
assert out.dtype == torch.float16 and torch.isfinite(out).all()
ref = F.layer_norm(x16.float(), (64,), w16.float(), b16.float()).half()
assert_close(out, ref, atol=2e-2, rtol=1e-2)
# bf16 too
xb = torch.randn(2, 3, 32).bfloat16()
outb = layer_norm_fp32_stats(xb, torch.ones(32).bfloat16(), torch.zeros(32).bfloat16())
assert outb.dtype == torch.bfloat16
assert_close(outb.float(), F.layer_norm(xb.float(), (32,)), atol=3e-2, rtol=2e-2)
print("✅ layer_norm_fp32_stats")
'''),
    md(r'''
## 7. Conditional modulation: FiLM, AdaLN, AdaLN-Zero (the core of DiT / video world models)

### 7.1 FiLM (Feature-wise Linear Modulation)
A conditioning vector $c$ (class, text, action, timestep embedding) passes through an MLP to produce **per-channel** $\gamma(c), \beta(c)$:

$$
\mathrm{FiLM}(x; c)_{n,c,h,w} = \gamma_{n,c}\,x_{n,c,h,w} + \beta_{n,c}
$$

Shapes: `x (N,C,H,W)`, `gamma, beta (N,C)` → need `[:, :, None, None]`. Note that **γ is per-sample** (the batch dim is not 1), which differs from an ordinary affine.

### 7.2 AdaLN (Adaptive LayerNorm)
Replace LN's $\gamma,\beta$ from "learnable constants" with "predicted from the condition": first apply an **LN without affine** (`elementwise_affine=False`), then

$$
\mathrm{modulate}(x, \text{shift}, \text{scale}) = \mathrm{LN}(x)\odot(1+\text{scale}) + \text{shift}
$$

- `x: (B, T, D)`; `shift, scale: (B, D)` → `shift[:, None]`, `scale[:, None]` become `(B, 1, D)`, broadcasting to all tokens.
- Use `1 + scale` rather than `scale`: when the MLP outputs 0, `modulate` reduces to the plain normalization $\mathrm{LN}(x)$ (scale factor 1, shift 0), i.e. the layer starts as an ordinary LayerNorm. With a bare `scale`, a zero output would multiply the normalized features by 0 and cut the signal into the branch.

### 7.3 AdaLN-Zero (DiT, Peebles & Xie 2023)
Each block regresses **6 vectors** from the condition $c$: `shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp` (each `(B, D)`),

$$
\begin{aligned}
x &\leftarrow x + \text{gate}_{msa}\odot \mathrm{Attn}\big(\mathrm{modulate}(\mathrm{LN}_1(x), \text{shift}_{msa}, \text{scale}_{msa})\big)\\
x &\leftarrow x + \text{gate}_{mlp}\odot \mathrm{MLP}\big(\mathrm{modulate}(\mathrm{LN}_2(x), \text{shift}_{mlp}, \text{scale}_{mlp})\big)
\end{aligned}
$$

- The regression layer `Linear(D_c, 6D)` is **zero-init** ⇒ at the start all gates = 0 ⇒ **every residual block is the identity map**, so deep networks train more stably (same idea as ResNet's zero-init of the last BN γ). Proof and gradient analysis below.
- The condition is usually `timestep_emb + class/text/action embedding`, passed through `SiLU` first.
- **Video / world models**: tokens are `(B, F, N, D)` (F frames, N patches per frame). If the condition is **per-frame** (e.g. each frame's action, or the per-frame noise level in diffusion forcing), shift/scale are `(B, F, D)`, and you need `[:, :, None, :]` to broadcast to all patches of each frame.

🗣️ **How to say it in the interview**
> "The conditioning MLP outputs shift, scale and gate of shape (B, D); I unsqueeze them to (B, 1, D) so they broadcast over the token dimension.
> We use (1 + scale) and zero-initialize the projection, so at initialization every block is exactly the identity — the gate is zero, so the residual branch contributes nothing.
> If the conditioning is per-frame, like actions in a world model, the modulation has shape (B, F, D) and I unsqueeze the patch axis instead."

### 7.4 Why zero-init gives the identity, and why it still learns

**Notation.** $x\in\mathbb R^{B\times T\times D}$ tokens, $c\in\mathbb R^{B\times D_c}$ the condition. The projection is $A(c)=W_a\,\mathrm{SiLU}(c)+b_a$ with $W_a\in\mathbb R^{6D\times D_c}$, $b_a\in\mathbb R^{6D}$, and its output is chunked into the six $(B,D)$ vectors. Write one residual branch as $z=x+\text{gate}[:,\text{None}]\odot h$, with $h=F(\mathrm{modulate}(\mathrm{LN}(x),\text{shift},\text{scale}))$, $F$ being attention or the MLP, and let $\delta=\partial L/\partial z$ be the upstream gradient.

**Claim 1 (identity at init).** If $W_a=0$ and $b_a=0$, then $A(c)=0$ for every $c$, so all six vectors are $0$ and each branch gives $z=x+0\odot h=x$ (for any finite $h$). Both branches of every block are the identity, so for **any** input and **any** condition the stack of blocks is the identity map. $\blacksquare$

**Claim 2 (gradients at init).** By the chain rule through $z=x+\text{gate}\odot h$:
1. $\partial L/\partial x$ along the skip path is $\delta$, and every path through $h$ is multiplied by $\text{gate}=0$. So the block's input-output Jacobian is exactly $I$: gradients pass through any depth unchanged, neither exploding nor vanishing.
2. $\partial L/\partial\text{gate}_{b,d}=\sum_t\delta_{b,t,d}\,h_{b,t,d}$, which is generically nonzero because $h$ is not zero.
3. Every parameter inside the branch (attention and MLP weights) and the shift/scale outputs only affect $L$ through $\text{gate}\odot h$, so their gradients are $0$ at the first step.
4. Hence $\partial L/\partial W_a=\sum_b \partial L/\partial A_b\;\mathrm{SiLU}(c_b)^\top$ is nonzero **only in the rows that produce the two gates**. After the first optimizer step the gates are nonzero, and from then on all parameters receive gradient. Zero-init does not get stuck, because one factor of the product ($h$) is nonzero; it would get stuck if both factors were zero.

The test after the exercise checks Claim 1 (`assert_close(out, x)`) and that $W_a$ gets a gradient; the cell right after it checks which rows.
'''),
    ex(r'''
def film(x, gamma, beta):
    """x: (N, C, H, W); gamma, beta: (N, C) per-sample per-channel. Returns gamma*x + beta, shape (N, C, H, W)."""
    # TODO
    raise NotImplementedError


def modulate(x, shift, scale):
    """AdaLN modulation for tokens.
    x: (B, T, D); shift, scale: (B, D). Returns x * (1 + scale) + shift broadcast over T -> (B, T, D).
    """
    # TODO
    raise NotImplementedError


def modulate_per_frame(x, shift, scale):
    """Per-frame AdaLN modulation for video tokens.
    x: (B, F, N, D) (F frames, N patches per frame); shift, scale: (B, F, D).
    Returns x * (1 + scale) + shift broadcast over N -> (B, F, N, D).
    """
    # TODO
    raise NotImplementedError
''', r'''
def film(x, gamma, beta):
    """x: (N, C, H, W); gamma, beta: (N, C) per-sample per-channel. Returns gamma*x + beta, shape (N, C, H, W)."""
    return gamma[:, :, None, None] * x + beta[:, :, None, None]


def modulate(x, shift, scale):
    """AdaLN modulation for tokens.
    x: (B, T, D); shift, scale: (B, D). Returns x * (1 + scale) + shift broadcast over T -> (B, T, D).
    """
    return x * (1 + scale[:, None]) + shift[:, None]


def modulate_per_frame(x, shift, scale):
    """Per-frame AdaLN modulation for video tokens.
    x: (B, F, N, D) (F frames, N patches per frame); shift, scale: (B, F, D).
    Returns x * (1 + scale) + shift broadcast over N -> (B, F, N, D).
    """
    return x * (1 + scale[:, :, None, :]) + shift[:, :, None, :]
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 4, 4); g = torch.randn(2, 3); b = torch.randn(2, 3)
y = film(x, g, b)
assert y.shape == x.shape
assert_close(y[1, 2], g[1, 2] * x[1, 2] + b[1, 2])

B, T, D = 2, 5, 8
x = torch.randn(B, T, D); sh = torch.randn(B, D); sc = torch.randn(B, D)
y = modulate(x, sh, sc)
assert y.shape == (B, T, D)
assert_close(y[1, 3], x[1, 3] * (1 + sc[1]) + sh[1])
assert_close(modulate(x, torch.zeros(B, D), torch.zeros(B, D)), x)   # identity at zero

Fr, Np = 3, 4
xv = torch.randn(B, Fr, Np, D); shv = torch.randn(B, Fr, D); scv = torch.randn(B, Fr, D)
yv = modulate_per_frame(xv, shv, scv)
assert yv.shape == (B, Fr, Np, D)
assert_close(yv[1, 2, 3], xv[1, 2, 3] * (1 + scv[1, 2]) + shv[1, 2])
# if every frame has the same conditioning, per-frame == global modulation on flattened tokens
y_glob = modulate(xv.reshape(B, Fr * Np, D), sh, sc).reshape(B, Fr, Np, D)
assert_close(modulate_per_frame(xv, sh[:, None].expand(B, Fr, D), sc[:, None].expand(B, Fr, D)), y_glob)
print("✅ film / modulate / modulate_per_frame")
'''),
    ex(r'''
class AdaLNZeroBlock(nn.Module):
    """DiT block with adaLN-Zero conditioning.
    x: (B, T, D) tokens, c: (B, Dc) conditioning vector -> (B, T, D).
    """
    def __init__(self, D, num_heads, Dc, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(D, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(D, mlp_ratio * D), nn.GELU(approximate="tanh"), nn.Linear(mlp_ratio * D, D))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(Dc, 6 * D))
        nn.init.zeros_(self.adaLN[-1].weight)   # adaLN-Zero
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x, c):
        # TODO: chunk adaLN(c) into (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp), each (B, D),
        #       then apply the two gated residual branches (use `modulate`; attention: self.attn(h, h, h, need_weights=False)[0]).
        raise NotImplementedError
''', r'''
class AdaLNZeroBlock(nn.Module):
    """DiT block with adaLN-Zero conditioning.
    x: (B, T, D) tokens, c: (B, Dc) conditioning vector -> (B, T, D).
    """
    def __init__(self, D, num_heads, Dc, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(D, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(D, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(D, mlp_ratio * D), nn.GELU(approximate="tanh"), nn.Linear(mlp_ratio * D, D))
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(Dc, 6 * D))
        nn.init.zeros_(self.adaLN[-1].weight)   # adaLN-Zero
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(c).chunk(6, dim=-1)
        h = modulate(self.norm1(x), shift_msa, scale_msa)
        x = x + gate_msa[:, None] * self.attn(h, h, h, need_weights=False)[0]
        h = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp[:, None] * self.mlp(h)
        return x
'''),
    code(r'''
# tests
torch.manual_seed(0)
B, T, D, Dc = 2, 7, 16, 8
blk = AdaLNZeroBlock(D, 4, Dc)
x = torch.randn(B, T, D); c = torch.randn(B, Dc)
out = blk(x, c)
assert out.shape == (B, T, D)
assert_close(out, x)          # adaLN-Zero: identity at init
# gradient still flows into the adaLN projection at init (gate gets grad even though it's 0)
out.sum().backward()
assert blk.adaLN[-1].weight.grad.abs().sum() > 0
print("adaLN weight grad norm at init:", blk.adaLN[-1].weight.grad.norm().item())

# after "training", compare against an explicit reference
with torch.no_grad():
    nn.init.normal_(blk.adaLN[-1].weight, std=0.2); nn.init.normal_(blk.adaLN[-1].bias, std=0.2)
mod = blk.adaLN(c)
s1, sc1, g1, s2, sc2, g2 = [mod[:, i * D:(i + 1) * D] for i in range(6)]
h = F.layer_norm(x, (D,), eps=1e-6) * (1 + sc1[:, None]) + s1[:, None]
x1 = x + g1[:, None] * blk.attn(h, h, h, need_weights=False)[0]
h2 = F.layer_norm(x1, (D,), eps=1e-6) * (1 + sc2[:, None]) + s2[:, None]
ref = x1 + g2[:, None] * blk.mlp(h2)
assert_close(blk(x, c), ref)
# different conditioning per sample -> different outputs for identical tokens
xs = x[:1].expand(2, T, D)
o = blk(xs, c)
assert not is_close(o[0], o[1])
print("✅ AdaLNZeroBlock")
'''),
    code(r'''
# Claim 2 of 7.4: at zero init only the GATE rows of the adaLN projection receive gradient
# (self-contained: a one-branch block written out with plain tensors)
torch.manual_seed(0)
B, T, D, Dc = 2, 5, 6, 3
x = torch.randn(B, T, D); c = torch.randn(B, Dc)
W_a = torch.zeros(3 * D, Dc, requires_grad=True)           # rows: [shift | scale | gate]
W_f = torch.randn(D, D, requires_grad=True)                 # the branch F(h) = h @ W_f
A = F.silu(c) @ W_a.T                                       # (B, 3D)
shift, scale, gate = A.chunk(3, dim=-1)
h = (F.layer_norm(x, (D,)) * (1 + scale[:, None]) + shift[:, None]) @ W_f
z = x + gate[:, None] * h
assert_close(z, x)                                          # identity at init
z.pow(2).sum().backward()
row_norms = W_a.grad.norm(dim=1).reshape(3, D).sum(1)
print("grad norm of shift rows, scale rows, gate rows:", row_norms.tolist())
assert row_norms[0] == 0 and row_norms[1] == 0 and row_norms[2] > 0
assert W_f.grad.abs().max() == 0                            # branch weights get no gradient yet
print("✅ only the gate rows learn at step 0")
'''),
    md(r'''
## 8. Deriving LayerNorm backward by hand

### 8.0 Setup, notation, graph

**Assumptions.** LayerNorm over the last dim of $x\in\mathbb R^{\dots\times D}$, biased variance, $\epsilon>0$ inside the square root, per-element affine $\gamma,\beta\in\mathbb R^D$. The upstream gradient $dy=\partial L/\partial y$ has the shape of $y$. As in Chapter 07, $dz:=\partial L/\partial z$ is the total derivative of the scalar loss w.r.t. any intermediate $z$.

**Reduction to one row.** Flatten the leading dims into $R$ rows ($R=B\cdot T$ for tokens): $x\in\mathbb R^{R\times D}$. Each row has its own statistics and its output depends on that row only, so the Jacobian is block-diagonal over rows; derive for **one row** $x\in\mathbb R^D$ and apply row-wise. (Compare BatchNorm: there the statistics run down a column, over the batch; here along a row, over the features. The algebra is the same with $m$ replaced by $D$.)

| node | definition | shape, one row | shape, all rows |
|---|---|---|---|
| $x$ | input | $(D)$ | $(R, D)$ |
| $\mu$ | $\frac1D\sum_j x_j$ | scalar | $(R, 1)$ |
| $\sigma^2$ | $\frac1D\sum_j (x_j-\mu)^2$ | scalar | $(R, 1)$ |
| $\sigma_\epsilon$ | $\sqrt{\sigma^2+\epsilon}$ (code: `rstd` $=1/\sigma_\epsilon$) | scalar | $(R, 1)$ |
| $\hat x$ | $\hat x_i=(x_i-\mu)/\sigma_\epsilon$ | $(D)$ | $(R, D)$ |
| $y$ | $y_i=\gamma_i\hat x_i+\beta_i$ | $(D)$ | $(R, D)$; $\gamma,\beta$: $(D)$ |

### 8.1 Parameter gradients

**Step 0 — the affine part (simplest)**. $\gamma_i$ and $\beta_i$ appear in $y_i$ of **every row** (they are shared across rows, but each acts on one feature), so their total derivatives sum over rows:
$$
\frac{\partial L}{\partial \beta_i} = \sum_{\text{rows}} dy_i,\qquad
\frac{\partial L}{\partial \gamma_i} = \sum_{\text{rows}} dy_i\,\hat{x}_i,\qquad
g_i := \frac{\partial L}{\partial \hat{x}_i} = dy_i\,\gamma_i
$$
Shapes: $d\gamma,d\beta\in\mathbb R^D$ (sum over all leading dims, i.e. batch and tokens); $g$ has the shape of $x$. Note the contrast with BN: there $d\gamma$ sums over rows for a per-column parameter; here $\gamma$ is per-feature, so the sum is again over rows, but the normalization statistics run across features.

### 8.2 Gradient w.r.t. $x$: the Jacobian route

**Step 1 — derivatives of the intermediate quantities w.r.t. $x_j$** (total derivatives):
$$
\frac{\partial \mu}{\partial x_j} = \frac1D,\qquad
\frac{\partial \sigma^2}{\partial x_j} = \frac{2}{D}(x_j-\mu)-\frac2D\sum_i (x_i-\mu)\cdot\frac{\partial\mu}{\partial x_j}=\frac{2}{D}(x_j-\mu)\;\;(\text{since }\textstyle\sum_i (x_i-\mu)=0),\qquad
\frac{\partial \sigma_\epsilon}{\partial x_j} = \frac{1}{2\sigma_\epsilon}\cdot\frac{2}{D}(x_j-\mu) = \frac{\hat{x}_j}{D}
$$

**Step 2 — the Jacobian of $\hat{x}_i=(x_i-\mu)/\sigma_\epsilon$ w.r.t. $x_j$** (quotient rule: $\partial(u/v)=\partial u/v-u\,\partial v/v^2$):
$$
\frac{\partial \hat{x}_i}{\partial x_j}
= \frac{1}{\sigma_\epsilon}\Big(\delta_{ij}-\frac1D\Big) - \frac{x_i-\mu}{\sigma_\epsilon^2}\cdot\frac{\hat{x}_j}{D}
= \frac{1}{\sigma_\epsilon}\Big(\delta_{ij}-\frac1D-\frac{\hat{x}_i\hat{x}_j}{D}\Big),
\qquad
J=\frac{1}{\sigma_\epsilon}\Big(I-\frac{\mathbf 1\mathbf 1^\top}{D}-\frac{\hat x\hat x^\top}{D}\Big)\ (\text{symmetric}).
$$

**Step 3 — chain rule, summing over $i$** (every $\hat x_i$ depends on every $x_j$):
$$
\frac{\partial L}{\partial x_j} = \sum_i g_i\frac{\partial \hat{x}_i}{\partial x_j}
= \frac1{\sigma_\epsilon}\Big(g_j - \frac1D\sum_i g_i - \hat{x}_j\,\frac1D\sum_i g_i\hat{x}_i\Big)
$$

$$
\boxed{\;dx = \frac{1}{\sqrt{\sigma^2+\epsilon}}\Big(g - \mathrm{mean}(g) - \hat{x}\odot\mathrm{mean}(g\odot\hat{x})\Big),\quad g = dy\odot\gamma,\ \text{means over the normalized (last) dim}\;}
$$

### 8.3 Cross-check: the three-path route (as for BN in Chapter 07)

Treat $\mu$ and $\sigma^2$ as nodes. Local derivatives: $\partial\hat x_i/\partial x_i|_{\mu,\sigma^2}=1/\sigma_\epsilon$, $\partial\hat x_i/\partial\mu=-1/\sigma_\epsilon$, $\partial\hat x_i/\partial\sigma^2=-\tfrac12(x_i-\mu)\sigma_\epsilon^{-3}$, $\partial\sigma^2/\partial x_j|_\mu=\frac2D(x_j-\mu)$, $\partial\sigma^2/\partial\mu=0$, $\partial\mu/\partial x_j=\frac1D$. Then
1. $d\sigma^2=\sum_i g_i\cdot\big(-\tfrac12(x_i-\mu)\sigma_\epsilon^{-3}\big)=-\frac{1}{2\sigma_\epsilon^2}\sum_i g_i\hat x_i$.
2. $d\mu=-\frac{1}{\sigma_\epsilon}\sum_i g_i+d\sigma^2\cdot0$.
3. $dx_j=\frac{g_j}{\sigma_\epsilon}+\frac{d\mu}{D}+d\sigma^2\,\frac{2(x_j-\mu)}{D}=\frac{g_j}{\sigma_\epsilon}-\frac{1}{D\sigma_\epsilon}\sum_i g_i-\frac{\hat x_j}{D\sigma_\epsilon}\sum_i g_i\hat x_i$,

using $\frac{2(x_j-\mu)}{D}\cdot\big(-\frac{1}{2\sigma_\epsilon^2}\big)=-\frac{\hat x_j}{D\sigma_\epsilon}$ in the last term. This is the boxed formula: the direct path gives $g/\sigma_\epsilon$, the mean path gives $-\mathrm{mean}(g)/\sigma_\epsilon$, and the variance path gives $-\hat x\,\mathrm{mean}(g\hat x)/\sigma_\epsilon$.

### 8.4 What the formula means (proved, not just intuited)

LN's output for a row is invariant to a **shift** $x\to x+t\mathbf 1$ (exactly) and to a **scaling** about the mean $x\to\mu\mathbf 1+a(x-\mu\mathbf 1)$, $a>0$ (exactly only for $\epsilon=0$). By the invariance lemma (Chapter 07, §5.3), the gradient has no component along an invariant direction. Concretely, from the boxed formula, using $\sum_j\hat x_j=0$ and $\sum_j\hat x_j^2=D\sigma^2/(\sigma^2+\epsilon)$:
1. $\sum_j dx_j=\frac1{\sigma_\epsilon}\big(\sum g-\sum g-0\big)=0$ exactly.
2. $\sum_j\hat x_j\,dx_j=\frac1{\sigma_\epsilon}\sum_i g_i\hat x_i\Big(1-\frac{\sigma^2}{\sigma^2+\epsilon}\Big)=\frac{\epsilon}{\sigma^2+\epsilon}\cdot\frac{1}{\sigma_\epsilon}\sum_i g_i\hat x_i$: not zero, but smaller than its natural size by the factor $\epsilon/(\sigma^2+\epsilon)$.
3. For $\epsilon=0$, $\mathbf 1/\sqrt D$ and $\hat x/\sqrt D$ are orthonormal, $J=\frac{1}{\sigma}P$ with $P$ the orthogonal projector onto $\operatorname{span}\{\mathbf 1,\hat x\}^\perp$, and $dx=\frac1\sigma Pg$: subtracting `mean(g)` removes the component of $g$ along $\mathbf 1$, subtracting `x̂·mean(g x̂)` removes the component along $\hat{x}$ (here $\frac1D\|\hat x\|^2=1$), and the result is divided by $\sigma$.

You can use this as a sanity check: `dx.sum(-1) ≈ 0` (exact up to rounding), `(dx * x̂).sum(-1) ≈ 0` (only approximate, because eps slightly breaks scale invariance; the test below allows for that).

**Cost.** Per row: two reductions over $D$ ($\mathrm{mean}(g)$, $\mathrm{mean}(g\hat x)$) plus elementwise work, so $O(RD)$ time for the whole tensor; the parameter gradients add two reductions over rows. Memory: either cache $\hat x$ ($RD$ values) or cache $\mu$ and `rstd` ($2R$ values) and recompute $\hat x$ from $x$.

### 8.5 RMSNorm backward

**Setup.** One row $x\in\mathbb R^D$, $r=\sqrt{\frac1D\sum_i x_i^2+\epsilon}$ (scalar), $\hat x=x/r$, $y=\gamma\odot\hat x$, $g=dy\odot\gamma$. Graph: $x\to r\to\hat x\to y$, plus the direct edge $x\to\hat x$. There is no $\mu$ node, so there are only **two** paths.

1. $\dfrac{\partial r}{\partial x_j}=\dfrac{1}{2r}\cdot\dfrac{2x_j}{D}=\dfrac{x_j}{D\,r}=\dfrac{\hat x_j}{D}$.
2. Quotient rule: $\dfrac{\partial \hat x_i}{\partial x_j}=\dfrac{\delta_{ij}}{r}-\dfrac{x_i}{r^2}\cdot\dfrac{\hat x_j}{D}=\dfrac1r\Big(\delta_{ij}-\dfrac{\hat x_i\hat x_j}{D}\Big)$.
3. Chain rule: $dx_j=\sum_i g_i\,\dfrac{\partial\hat x_i}{\partial x_j}$, so
$$
dx = \frac1r\big(g - \hat{x}\odot\mathrm{mean}(g\odot\hat{x})\big),\qquad d\gamma=\sum_{\text{rows}}dy\odot\hat x .
$$
(The `- mean(g)` term is missing, because there is no mean subtraction.)

Properties: $\sum_j dx_j=\frac1r\big(\sum g-\sum\hat x\cdot\mathrm{mean}(g\hat x)\big)\neq0$ in general (no shift invariance, $\sum_j\hat x_j\ne0$). With $\frac1D\sum\hat x_j^2=\frac{\mathrm{ms}}{\mathrm{ms}+\epsilon}$, where $\mathrm{ms}=\frac1D\sum x_j^2$: $\ \sum_j\hat x_jdx_j=\frac{\epsilon}{r^3}\sum_i g_i\hat x_i$, which vanishes for $\epsilon=0$ (scale invariance). For $\epsilon=0$, $dx=\frac1r(I-\frac{\hat x\hat x^\top}{D})g$ is $\frac1r$ times the projection onto $\hat x^\perp$, a subspace of dimension $D-1$.

> BN's backward formula has exactly the same structure, except the mean is along the batch axis (see Chapter 07).

🗣️ **How to say it in the interview**
> "Gamma and beta are shared across rows, so their gradients are sums over the batch and token dimensions.
> For dx, the normalization couples all features in a row through the mean and the variance, so I get the upstream gradient minus its mean, minus x-hat times the mean of g·x-hat, all scaled by one over sigma.
> I'll check it against autograd in float64, and also verify that dx is orthogonal to the all-ones vector, which must hold since LayerNorm is shift-invariant."
'''),
    code(r'''
# Worked example for 8.2-8.5 (plain autograd, independent of the exercises).
# One row, D = 4, eps = 0: x = [0, 0, 2, 2] -> mu = 1, sigma = 1, xhat = [-1, -1, 1, 1]
# g = [1, 0, 0, 0] -> mean(g) = 1/4, mean(g*xhat) = -1/4 -> dx = g - 1/4 + xhat/4 = [1/2, -1/2, 0, 0]
def ln_row(v, eps):
    mu = v.mean(); return (v - mu) / torch.sqrt(((v - mu) ** 2).mean() + eps)

x = torch.tensor([0., 0., 2., 2.], dtype=torch.float64, requires_grad=True)
ln_row(x, 0.0).backward(torch.tensor([1., 0., 0., 0.], dtype=torch.float64))
assert_close(x.grad, torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=torch.float64))

# The Jacobian matches J = (I - 11^T/D - xhat xhat^T/D) / sigma_eps for eps > 0 too
torch.manual_seed(0)
x = torch.randn(5, dtype=torch.float64) * 3 + 1; eps = 0.1; D = 5
J = torch.autograd.functional.jacobian(lambda v: ln_row(v, eps), x)
sig = torch.sqrt(x.var(unbiased=False) + eps); xh = ln_row(x, eps); one = torch.ones(D, dtype=torch.float64)
assert_close(J, (torch.eye(D, dtype=torch.float64) - torch.outer(one, one) / D - torch.outer(xh, xh) / D) / sig)
# 8.4 property 2 (exact, with eps): <xhat, dx> = eps/(sigma^2+eps) * <g, xhat> / sigma_eps
g = torch.randn(D, dtype=torch.float64); dx = J.T @ g
assert_close(xh @ dx, eps / sig ** 2 * (g @ xh) / sig)
assert abs(dx.sum().item()) < 1e-12

# RMSNorm: <xhat, dx> = eps / r^3 * <g, xhat>, and sum(dx) != 0
rms_row = lambda v: v / torch.sqrt(v.pow(2).mean() + eps)
Jr = torch.autograd.functional.jacobian(rms_row, x); dxr = Jr.T @ g
r = torch.sqrt(x.pow(2).mean() + eps); xr = x / r
assert_close(xr @ dxr, eps / r ** 3 * (g @ xr))
print("RMSNorm sum(dx) =", dxr.sum().item(), "(not 0: no shift invariance)")
print("✅ LayerNorm / RMSNorm Jacobians and invariance identities check out")
'''),
    ex(r'''
def layer_norm_backward(dy, x, weight, eps=1e-5):
    """Manual backward of y = LayerNorm(x) over the last dim with affine (weight, bias).
    dy, x: (..., D); weight: (D,)
    Returns (dx, dweight, dbias) with shapes (..., D), (D,), (D,).
    (Recompute mean / var / x_hat from x inside.)
    """
    # TODO
    raise NotImplementedError
''', r'''
def layer_norm_backward(dy, x, weight, eps=1e-5):
    """Manual backward of y = LayerNorm(x) over the last dim with affine (weight, bias).
    dy, x: (..., D); weight: (D,)
    Returns (dx, dweight, dbias) with shapes (..., D), (D,), (D,).
    (Recompute mean / var / x_hat from x inside.)
    """
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, unbiased=False, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    xhat = (x - mean) * rstd
    g = dy * weight                                           # dL/dxhat
    dx = rstd * (g - g.mean(-1, keepdim=True) - xhat * (g * xhat).mean(-1, keepdim=True))
    red = tuple(range(dy.dim() - 1))                          # all leading dims
    dweight = (dy * xhat).sum(dim=red)
    dbias = dy.sum(dim=red)
    return dx, dweight, dbias
'''),
    code(r'''
# tests (float64 for tight comparison)
torch.manual_seed(1)
x = torch.randn(3, 5, 10, dtype=torch.float64, requires_grad=True)
w = torch.randn(10, dtype=torch.float64, requires_grad=True)
b = torch.randn(10, dtype=torch.float64, requires_grad=True)
y = F.layer_norm(x, (10,), w, b, eps=1e-5)
dy = torch.randn_like(y)
y.backward(dy)
dx, dw, db = layer_norm_backward(dy, x.detach(), w.detach(), eps=1e-5)
assert_close(dx, x.grad)
assert_close(dw, w.grad)
assert_close(db, b.grad)
# invariance checks: dx orthogonal to 1 (exact: shift invariance), and ~orthogonal to x_hat
# (only approximate, because eps slightly breaks scale invariance)
xhat = F.layer_norm(x.detach(), (10,), eps=1e-5)
print("max |sum(dx)|:", dx.sum(-1).abs().max().item(), " max |<dx, xhat>|:", (dx * xhat).sum(-1).abs().max().item())
assert dx.sum(-1).abs().max() < 1e-10
assert (dx * xhat).sum(-1).abs().max() < 1e-4 * dx.norm(dim=-1).max()
print("✅ layer_norm_backward")
'''),
    ex(r'''
def rms_norm_backward(dy, x, weight, eps=1e-6):
    """Manual backward of y = x / sqrt(mean(x^2, -1) + eps) * weight.
    dy, x: (..., D); weight: (D,). Returns (dx, dweight): shapes (..., D), (D,).
    """
    # TODO
    raise NotImplementedError
''', r'''
def rms_norm_backward(dy, x, weight, eps=1e-6):
    """Manual backward of y = x / sqrt(mean(x^2, -1) + eps) * weight.
    dy, x: (..., D); weight: (D,). Returns (dx, dweight): shapes (..., D), (D,).
    """
    rinv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    xhat = x * rinv
    g = dy * weight
    dx = rinv * (g - xhat * (g * xhat).mean(-1, keepdim=True))
    dweight = (dy * xhat).reshape(-1, x.shape[-1]).sum(0)
    return dx, dweight
'''),
    code(r'''
# tests
x = torch.randn(4, 6, 12, dtype=torch.float64, requires_grad=True)
w = torch.randn(12, dtype=torch.float64, requires_grad=True)
y = F.rms_norm(x, (12,), w, eps=1e-6)
dy = torch.randn_like(y); y.backward(dy)
dx, dw = rms_norm_backward(dy, x.detach(), w.detach(), eps=1e-6)
assert_close(dx, x.grad); assert_close(dw, w.grad)
print("✅ rms_norm_backward")
'''),
    md(r'''
## 9. Wrapping the hand-written backward in a `torch.autograd.Function`

Template (writing this in an interview earns bonus points):
```python
class MyFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b, eps):          # non-tensor arguments (eps) can also be passed
        ...; ctx.save_for_backward(tensors...); ctx.eps = eps
        return y
    @staticmethod
    def backward(ctx, dy):                    # number of return values == number of forward inputs
        ...; return dx, dw, db, None          # return None for non-tensor inputs
```
- `gradcheck` uses **float64** + small shapes; it checks your backward against finite differences (comparing the Jacobian column by column).
- Saving `x_hat` and `rstd` (rather than `x`) saves the recomputation in backward: a typical **memory vs compute** trade-off (fused kernels usually save the mean and rstd, 2 scalars per row).
'''),
    ex(r'''
class LayerNormFn(torch.autograd.Function):
    """LayerNorm over last dim. forward(x (..., D), weight (D,), bias (D,), eps float) -> (..., D).
    backward must use the closed-form gradient (no autograd inside)."""

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        # TODO
        raise NotImplementedError

    @staticmethod
    def backward(ctx, dy):
        # TODO: return dx, dweight, dbias, None
        raise NotImplementedError
''', r'''
class LayerNormFn(torch.autograd.Function):
    """LayerNorm over last dim. forward(x (..., D), weight (D,), bias (D,), eps float) -> (..., D).
    backward must use the closed-form gradient (no autograd inside)."""

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        xhat = (x - mean) * rstd
        ctx.save_for_backward(xhat, rstd, weight)
        return xhat * weight + bias

    @staticmethod
    def backward(ctx, dy):
        xhat, rstd, weight = ctx.saved_tensors
        g = dy * weight
        dx = rstd * (g - g.mean(-1, keepdim=True) - xhat * (g * xhat).mean(-1, keepdim=True))
        red = tuple(range(dy.dim() - 1))
        return dx, (dy * xhat).sum(red), dy.sum(red), None
'''),
    code(r'''
# tests
x = torch.randn(3, 4, 6, dtype=torch.float64, requires_grad=True)
w = torch.randn(6, dtype=torch.float64, requires_grad=True)
b = torch.randn(6, dtype=torch.float64, requires_grad=True)
assert_close(LayerNormFn.apply(x, w, b, 1e-5), F.layer_norm(x, (6,), w, b, eps=1e-5))
assert torch.autograd.gradcheck(LayerNormFn.apply, (x, w, b, 1e-5), eps=1e-6, atol=1e-6)
# also works for 2D input
x2 = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(LayerNormFn.apply, (x2, w, b, 1e-5))
print("✅ LayerNormFn passes gradcheck")
'''),
    md(r'''
## 10. Summary: how to choose a Norm?

| Scenario | Common Norm | Reason |
|---|---|---|
| CNN classification, large batch | BatchNorm | stable batch statistics, can be folded into conv at inference |
| Transformer / LLM | LayerNorm → RMSNorm (Pre-Norm) | batch-independent, variable-length sequences, faster |
| Diffusion U-Net / video VAE | GroupNorm (G=32) | small batch at high resolution, batch-independent |
| Style transfer | InstanceNorm / AdaIN | removes per-instance style statistics |
| DiT / video DiT / world model | LN(no affine) + AdaLN-Zero, QK-RMSNorm | condition injection + stable training |
| ConvNeXt | channels-first LN | each pixel is normalized over C |

### Pre-Norm vs Post-Norm
- Post-LN (original Transformer): `x = LN(x + f(x))`; in deep networks the gradients in early layers are unstable, and warmup is needed.
- Pre-LN (after GPT-2): `x = x + f(LN(x))`; the residual stream has a "clean" identity path, so training is stable; a final LN is needed at the end.

⚠️ **Common pitfalls (whole-chapter summary)**
1. `keepdim=False` causes broadcasting to the wrong dimension.
2. Using the unbiased var for the forward normalization.
3. eps placed outside the sqrt / eps underflows to 0 in fp16.
4. For GN, forgetting to check `C % G`, or writing the affine as per-group.
5. The affine of LN over `(C,H,W)` is per-element, while that of GN(G=1) is per-channel — not fully equivalent.
6. Forgetting `[:, None]` for AdaLN's `shift/scale (B,D)` → `(B,D)` broadcasts with `(B,T,D)`: when B==T there is no error but the result is wrong!
7. Masked-mean denominator of 0 → NaN; padding values contaminate cross-token statistics.
8. In a hand-written backward, forgetting to sum the gradients of $\gamma,\beta$ over the batch/token dims.
'''),
    md(r'''
## Interview follow-up Q&A

**Q1. Why do transformers use LayerNorm instead of BatchNorm?**
<details><summary>Answer</summary>

LN computes statistics independently for each sample/token: (1) it is independent of batch size, train/eval behavior is identical, and no running stats are needed; (2) variable-length sequences/padding do not contaminate the statistics; (3) autoregressive inference has only 1 token at a time, where BN cannot work; (4) in NLP the activation distributions differ greatly across positions and samples, so cross-batch statistics are noisy. Distributed training also does not need SyncBN.
</details>

**Q2. Where does epsilon go, and why?**
<details><summary>Answer</summary>

$\sqrt{\sigma^2+\epsilon}$. (1) It prevents division by 0 when var=0 (constant input, all-zero padding tokens); (2) the derivative of sqrt at 0 is infinite, and putting eps inside keeps the gradient bounded. `std + eps` has a NaN gradient when var=0. Under fp16, eps must be large enough (≥ ~1e-5) or be added in fp32.
</details>

**Q3. What if the number of channels is not divisible by the number of groups?**
<details><summary>Answer</summary>

PyTorch raises an error directly, and I would raise ValueError too. Alternatives: pick a G that divides C (commonly `math.gcd(C, 32)`), or design groups of unequal size (complex to implement and rarely used).
</details>

**Q4. RMSNorm vs LayerNorm — what do you lose, why is it used?**
<details><summary>Answer</summary>

RMSNorm does not subtract the mean and has no bias; it retains only the re-scaling invariance and loses the re-centering (shift) invariance. Benefits: one fewer reduction (no mean), no $\beta$, and a simpler backward (two paths instead of three, §8.5), with comparable quality in practice. Be precise about the speed-up: in an unfused implementation each reduction is a separate pass over memory, so dropping one saves a full read of the activation; in a fused kernel the row is read once either way, and the saving is one fewer cross-thread reduction and fewer FLOPs, which is modest because normalization is memory-bound. LLaMA, many DiTs, and QK-Norm all use it.
</details>

**Q5. Why zero-initialize the adaLN projection (adaLN-Zero)?**
<details><summary>Answer</summary>

At the start gate=0 → each residual block outputs its input (identity map), so the whole deep network is the identity function at initialization, and gradient propagation is stable; shift=scale=0 also makes modulate the identity. In the DiT paper, adaLN-Zero gives clearly better FID than adaLN, cross-attention, and in-context conditioning. Note that zero initialization **does not** get stuck: the gradient of the gate is $\sum_t \text{branch\_output}\odot dy$, which is nonzero. At the very first step only the gate rows of the projection receive gradient (the branch parameters and shift/scale are multiplied by gate $=0$); after one update everything learns (§7.4).
</details>

**Q6. Normalization in mixed precision — what can go wrong?**
<details><summary>Answer</summary>

$x^2$ overflows fp16 (>65504), summing many elements loses precision, $E[x^2]-E[x]^2$ suffers catastrophic cancellation giving a negative variance, and eps underflows. Fix: compute statistics in fp32 with two-pass/Welford, then cast back to the original dtype. Under autocast, PyTorch automatically puts layer_norm on the fp32 list.
</details>

**Q7. How does LayerNorm behave at inference vs training? Compare with BN.**
<details><summary>Answer</summary>

LN is exactly the same (no running stats), and `model.eval()` has no effect on LN. BN in training uses batch statistics and updates running mean/var (unbiased var), and in eval uses the running statistics; so BN's outputs differ between train/eval, and at eval it can be folded into the preceding conv/linear. See Chapter 07 for details.
</details>

**Q8. You have padded sequences and need sequence-level statistics. How do you handle the mask?**
<details><summary>Answer</summary>

Turn the mask `(B,T)` into a float `(B,T,1)`, numerator `(x*m).sum(1)`, denominator `m.sum(1).clamp(min=1)`; for the variance use `((x-mean)*m)**2` likewise. Watch out for all-padding samples, the mask dtype, and padding values must not participate in any reduction (including the loss). LN itself is per-token and needs no mask.
</details>

**Q9. What is the gradient of LayerNorm w.r.t. its input, intuitively?**
<details><summary>Answer</summary>

$dx = \frac1{\sigma_\epsilon}(g - \bar g - \hat x\,\overline{g\hat x})$ with $\sigma_\epsilon=\sqrt{\sigma^2+\epsilon}$, $g = dy\cdot\gamma$, and bars denoting means over the normalized dim. For $\epsilon=0$ it is exactly the orthogonal projection of $g$ onto the subspace orthogonal to both $\mathbf 1$ and $\hat x$, divided by $\sigma$. Reason: LN's output is invariant to shifting and to scaling $x$, perturbations along these two directions do not change the output, so the gradient is 0 along them. With $\epsilon>0$ the shift component is still exactly 0, while the $\hat x$ component is reduced to a fraction $\epsilon/(\sigma^2+\epsilon)$ instead of vanishing (§8.4). It also shows: the larger the input scale, the smaller the gradient ($1/\sigma_\epsilon$).
</details>

**Q10. In a video world model, how would you condition each frame on its own action / noise level?**
<details><summary>Answer</summary>

Turn each frame's condition embedding (action embedding + timestep/noise-level embedding) into `(B, F, Dc)`, pass it through the adaLN MLP to get `(B, F, 6D)`, reshape the tokens to `(B, F, N, D)`, and broadcast the modulation to all patches of that frame with `[:, :, None, :]`. This is the common approach for per-frame noise levels in diffusion forcing / autoregressive video DiTs. You can also repeat_interleave `(B,F,D)` into `(B, F*N, D)` and multiply with the flattened tokens.
</details>
'''),
]
