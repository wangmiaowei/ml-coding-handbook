from build import md, code, ex

CELLS = [
    md(r'''
# 29 · Mock Interviews (7 full-length 50-minute simulations, plus a practical-engineering pointer)

**How to use this notebook**
- Every problem follows the rhythm of a real interview: **interviewer's prompt → clarifying questions you should ask → Stage 1 implementation → tests → interviewer changes the constraints (Follow-up 1/2)**.
- Keep strict time: 50 minutes per problem. Start a timer and **talk through it out loud in English** (record audio/screen to review later, or ask a friend to play the interviewer).
- First read only the "interviewer's prompt", write down your own clarifying questions, then expand the section to compare with the reference answer.
- When you finish, score yourself with the **Rubric** at the end.

Suggested schedule: after finishing Parts I–II (tensors, numerics, attention), do Mock 1 and 2. After Parts III–IV (vision, video, generative models), do Mock 3, 6 and 7. Do Mock 4 and 5 whenever you want a general ML-coding warm-up, and finish by redoing your lowest-scoring problem.
Mock 6 and 7 are the **vision / video generation track**: they combine video tensors, attention masks, KV caches and geometry, and are the best preparation for roles around generative video models. Mock 8 points to the practical-engineering chapters.
'''),
    code(r'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),
    md(r'''
---
## Mock 1 · Normalization on video tensors (BN variants + changing constraints)

> **Interviewer:** "We have a batch of video clips, `x` of shape `(B, T, C, H, W)`. Implement a batch-norm-style layer that normalizes each channel using statistics computed over the batch, time and spatial dimensions. It should work for training and inference."

<details><summary>Clarifying questions you should ask (write your own first, then expand)</summary>

- Stats per channel over `(B, T, H, W)` — confirm. Learnable per-channel affine?
- Training vs inference: running stats with momentum like PyTorch (momentum=0.1 is the weight of the new value)? Unbiased var for running stats?
- eps value / dtype? Will inputs be fp16 (then accumulate in fp32)?
- Can I use `F.batch_norm`? (Usually no — first principles.)
- Is T variable across batches? (Doesn't matter for per-channel stats.)
</details>

**Stage 1 (~20 min)**: implement `VideoBatchNorm`.
'''),
    ex(r'''
class VideoBatchNorm(nn.Module):
    """x: (B, T, C, H, W). Per-channel BN with running stats (PyTorch conventions: normalize with
    biased batch variance, update the running variance with the unbiased one). Learnable per-channel
    parameters `weight` / `bias`, buffers `running_mean` / `running_var` (the tests read them)."""
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x):
        # TODO
        raise NotImplementedError
''', r'''
class VideoBatchNorm(nn.Module):
    """x: (B, T, C, H, W). Per-channel BN with running stats (PyTorch conventions)."""
    def __init__(self, C, eps=1e-5, momentum=0.1):
        super().__init__()
        self.C, self.eps, self.momentum = C, eps, momentum
        self.weight = nn.Parameter(torch.ones(C))
        self.bias = nn.Parameter(torch.zeros(C))
        self.register_buffer("running_mean", torch.zeros(C))
        self.register_buffer("running_var", torch.ones(C))

    def forward(self, x):
        assert x.dim() == 5 and x.shape[2] == self.C, f"expected (B,T,{self.C},H,W), got {tuple(x.shape)}"
        dims = (0, 1, 3, 4)
        shape = (1, 1, self.C, 1, 1)
        if self.training:
            n = x.numel() // self.C
            if n <= 1:
                raise ValueError("need more than 1 value per channel")
            mean = x.mean(dims)
            var = ((x - mean.view(shape)) ** 2).mean(dims)
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)              # (1-m)*rm + m*mean
                self.running_var.lerp_(var * n / (n - 1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        xhat = (x - mean.view(shape)) * torch.rsqrt(var.view(shape) + self.eps)
        return xhat * self.weight.view(shape) + self.bias.view(shape)
'''),
    code(r'''
# tests: equivalent to BatchNorm3d on (B, C, T, H, W)
torch.manual_seed(0)
mine, ref = VideoBatchNorm(3), nn.BatchNorm3d(3)
for _ in range(3):
    x = torch.randn(2, 4, 3, 5, 5) * 2 + 1
    assert_close(mine(x), ref(x.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4))
assert_close(mine.running_var, ref.running_var)
mine.eval(); ref.eval()
x = torch.randn(1, 2, 3, 5, 5)
assert_close(mine(x), ref(x.permute(0, 2, 1, 3, 4)).permute(0, 2, 1, 3, 4))
print("✅ Mock1 stage 1")
'''),
    md(r'''
**Follow-up 1 (~10 min)**: *"Our autoregressive video world model generates video **frame by frame** at inference. During training we want each frame's normalization to only use statistics from frames ≤ t (causal), so training matches inference. Implement causal per-channel statistics over time."*

Hint: for each t, the statistics come from `x[:, :t+1]` (batch + first t+1 frames + space). Use `cumsum` along the time dimension to accumulate `sum` and `sum of squares` (or use shifted data for numerical stability), avoiding an O(T²) loop. Explain the numerical risk of the cumsum approach.

<details><summary>Reference answer: the formulas and the numerical risk</summary>

Per channel $c$, let $m = BHW$ be the number of values per frame, $S_1(t) = \sum_{\tau\le t}\sum_{b,h,w} x$ and $S_2(t) = \sum_{\tau\le t}\sum_{b,h,w} x^2$ (two `cumsum`s over time), and $n_t = (t+1)m$. Then
$$\mu_t = S_1(t)/n_t,\qquad \sigma_t^2 = S_2(t)/n_t - \mu_t^2,$$
which follows from $\frac1n\sum(x-\mu)^2 = \frac1n\sum x^2 - \mu^2$. Cost: $O(BTCHW)$ instead of $O(T^2\cdot BCHW)$ for recomputing every prefix.

**The risk: catastrophic cancellation.** $\sigma^2$ is computed as the difference of two numbers of size about $\mu^2 + \sigma^2$. Each is rounded with relative error at least the unit roundoff $\varepsilon$ (and a long `cumsum` accumulates error roughly proportional to the number of terms), so the absolute error in $\sigma^2$ is about $\varepsilon(\mu^2+\sigma^2)$, a **relative** error of about $\varepsilon\,(1 + \mu^2/\sigma^2)$. In the test, $\mu = 100$, $\sigma = 3$: $\mu^2/\sigma^2 \approx 1100$, so float32 ($\varepsilon \approx 6\times10^{-8}$) loses about 3 of its 7 significant digits before any accumulation error; a mean of $10^4$ would leave almost nothing, and the difference can even come out negative (hence the `clamp_min(0)`).

**The fixes in the solution.** (1) Shift by a reference value $K$ (here the first frame's mean): variance is shift-invariant, $\text{Var}(x) = \text{Var}(x - K)$, and after the shift $\mu^2/\sigma^2$ is small. (2) Accumulate in float64. Alternatives: Welford's / Chan's update, which merges running $(n, \mu, M_2)$ without ever forming $\sum x^2$.
</details>
'''),
    ex(r'''
def causal_time_norm(x, eps=1e-5):
    """x: (B, T, C, H, W). For each t and channel c, normalize x[:, t, c] using biased mean/var
    over x[:, :t+1, c] (all of B, H, W). No affine. Returns same shape."""
    # TODO
    raise NotImplementedError
''', r'''
def causal_time_norm(x, eps=1e-5):
    """x: (B, T, C, H, W). For each t and channel c, normalize x[:, t, c] using biased mean/var
    over x[:, :t+1, c] (all of B, H, W). No affine. Returns same shape."""
    B, T, C, H, W = x.shape
    # shift by a per-channel reference (first frame mean) to reduce cancellation in sum of squares
    ref = x[:, 0].mean(dim=(0, 2, 3)).view(1, 1, C, 1, 1)
    xs = (x - ref).to(torch.float64) if x.dtype != torch.float64 else x - ref
    s1 = xs.sum(dim=(0, 3, 4)).cumsum(0)              # (T, C)
    s2 = (xs ** 2).sum(dim=(0, 3, 4)).cumsum(0)       # (T, C)
    cnt = torch.arange(1, T + 1, device=x.device, dtype=xs.dtype)[:, None] * (B * H * W)
    mean_s = s1 / cnt
    var = (s2 / cnt - mean_s ** 2).clamp_min(0)
    mean = (mean_s.view(1, T, C, 1, 1) + ref.to(xs.dtype))
    y = (x.to(xs.dtype) - mean) * torch.rsqrt(var.view(1, T, C, 1, 1) + eps)
    return y.to(x.dtype)
'''),
    code(r'''
torch.manual_seed(0)
x = torch.randn(2, 5, 3, 4, 4) * 3 + 100
y = causal_time_norm(x)
# reference with an explicit loop over t
for t in range(5):
    ctx = x[:, : t + 1]
    m = ctx.mean(dim=(0, 1, 3, 4)).view(1, 3, 1, 1)
    v = ctx.var(dim=(0, 1, 3, 4), unbiased=False).view(1, 3, 1, 1)
    assert_close(y[:, t], (x[:, t] - m) / torch.sqrt(v + 1e-5), atol=1e-4, rtol=1e-4)
# causality: perturbing future frames does not change earlier outputs
x2 = x.clone(); x2[:, 3:] += 50
assert_close(causal_time_norm(x2)[:, :3], y[:, :3])
print("✅ Mock1 follow-up 1 (causal stats)")
'''),
    md(r'''
**Follow-up 2 (verbal)**: *"Batch size per GPU is 1 for long videos. What breaks and what would you do?"*
<details><summary>Reference answer</summary>

With one clip per GPU the per-channel statistics come from a single sample: $m = THW$ values that are strongly correlated (neighbouring pixels and frames of one video), so the estimates are noisy and, worse, **sample-specific**: each clip is normalized with its own mean and variance, which removes per-clip information (e.g. global brightness) during training but not at eval, where the running averages are used. The train/eval mismatch grows. Options:
- **SyncBN** across $G$ GPUs: each GPU computes $(n_g, \mu_g, M_{2,g})$ with $M_2 = \sum(x-\mu)^2$, and the pairs are merged with Chan's formula: for parts $a, b$, $n = n_a + n_b$, $\delta = \mu_b - \mu_a$, $\mu = \mu_a + \delta\,n_b/n$, $M_2 = M_{2,a} + M_{2,b} + \delta^2 n_a n_b/n$, $\sigma^2 = M_2/n$ (one all-reduce per BN layer per step).
- **GroupNorm / LayerNorm**: per-sample statistics, identical computation in train and eval, no batch dependence; standard in diffusion U-Nets and DiTs.
- **Freeze BN**: use pretrained running statistics in both modes (BN becomes a fixed per-channel affine map).
</details>
'''),
    md(r'''
---
## Mock 2 · Causal Multi-Head Self-Attention + KV cache

> **Interviewer:** "Implement multi-head causal self-attention from scratch for `x: (B, T, D)`. Then we'll make it support incremental decoding."

<details><summary>Clarifying questions</summary>

- num_heads `H`, `D % H == 0`? Separate Q/K/V projections or fused? Bias?
- Causal only, or also a padding mask? Dropout? (Assume no dropout.)
- Return just output `(B, T, D)` or also attention weights?
- Can I use `F.scaled_dot_product_attention`? (Assume no; use it only to test.)
</details>
'''),
    ex(r'''
class CausalSelfAttention(nn.Module):
    """Attributes the tests rely on: `self.qkv = nn.Linear(D, 3*D)` (outputs concatenated as q | k | v,
    each split into H heads of size D // H) and `self.proj = nn.Linear(D, D)` (applied last)."""
    def __init__(self, D, H):
        super().__init__()
        # TODO: fused qkv Linear(D, 3D) and out proj Linear(D, D)
        raise NotImplementedError

    def forward(self, x, kv_cache=None):
        """x: (B, T, D). kv_cache: None or dict with 'k','v' of shape (B, H, T_past, Dh).
        Returns (out (B, T, D), new_cache); new_cache is a dict in the same format as kv_cache and
        includes the new tokens. New queries attend to all past keys + causal within x."""
        # TODO
        raise NotImplementedError
''', r'''
class CausalSelfAttention(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        assert D % H == 0
        self.D, self.H, self.Dh = D, H, D // H
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)

    def forward(self, x, kv_cache=None):
        """x: (B, T, D). kv_cache: None or dict with 'k','v' of shape (B, H, T_past, Dh).
        Returns (out (B, T, D), new_cache). New queries attend to all past keys + causal within x."""
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)                                  # each (B, T, D)
        q, k, v = (t.view(B, T, self.H, self.Dh).transpose(1, 2) for t in (q, k, v))   # (B, H, T, Dh)
        if kv_cache is not None:
            k = torch.cat([kv_cache["k"], k], dim=2)
            v = torch.cat([kv_cache["v"], v], dim=2)
        Tk = k.shape[2]
        P = Tk - T                                                              # number of past tokens
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.Dh)                   # (B, H, T, Tk)
        # query i (absolute position P+i) may attend key j iff j <= P+i
        allowed = torch.arange(Tk, device=x.device)[None, :] <= (P + torch.arange(T, device=x.device))[:, None]
        scores = scores.masked_fill(~allowed, float("-inf"))
        attn = scores.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, T, D)                       # (B, T, D)
        return self.proj(out), {"k": k, "v": v}
'''),
    code(r'''
torch.manual_seed(0)
attn = CausalSelfAttention(16, 4)
x = torch.randn(2, 7, 16)
out, _ = attn(x)
# reference with SDPA
q, k, v = attn.qkv(x).split(16, -1)
q, k, v = (t.view(2, 7, 4, 4).transpose(1, 2) for t in (q, k, v))
ref = attn.proj(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(2, 7, 16))
assert_close(out, ref, atol=1e-5, rtol=1e-5)
# incremental decoding: prefix of 3 then one token at a time == full forward
o1, cache = attn(x[:, :3])
outs = [o1]
for t in range(3, 7):
    o, cache = attn(x[:, t:t + 1], cache)
    outs.append(o)
assert_close(torch.cat(outs, 1), out, atol=1e-5, rtol=1e-5)
# causality: changing a future token does not change earlier outputs
x2 = x.clone(); x2[:, 5] += 1
assert_close(attn(x2)[0][:, :5], out[:, :5])
print("✅ Mock2 stage 1 (MHA + KV cache)")
'''),
    md(r'''
**Follow-up (~10 min)**: *"Sequences in the batch have different lengths (right-padded). Add a key padding mask. What happens to a padded query row?"*

Make clear that: padded **keys** must be masked out; the output of a padded **query** row is meaningless (just ignore it in the loss), but if every key in some row is masked (e.g. with left-padding + causal masking, where the first token is a pad), softmax produces NaN -- this needs handling.

<details><summary>Reference answer: why the KV cache is exact, its cost, and exactly when NaN rows occur</summary>

- **Why caching is exact.** With causal masking, the key and value of token $j$ are $k_j = W_K x_j$, $v_j = W_V x_j$ (per layer: functions of the layer input at position $j$ only), and the layer input at position $j$ depends only on tokens $\le j$. So appending a new token never changes any past $k_j, v_j$; they can be computed once and stored. The new query at absolute position $P+i$ attends to keys $j \le P+i$, which is the mask in the solution.
- **Cost per decoding step** (one new token, context length $n$, per layer): computing the new $q,k,v$ is $O(D^2)$; attention is $O(nD)$ (one row of scores, $H$ heads of size $D_h$, $HD_h = D$). Without a cache, recomputing the full sequence costs $O(nD^2 + n^2D)$ per step. Cache memory is derived in Mock 6.
- **NaN rows, precisely.** A query row gives NaN iff its allowed set is empty (Drill 7 of Chapter 28: all scores $-\infty$, so $-\infty - (-\infty)$). With **right** padding and length $\ell \ge 1$, query $t$ may attend keys $j \le t$ with $j < \ell$, a set that always contains $j = 0$: no NaN, and padded query rows ($t \ge \ell$) produce finite garbage that you ignore. Only $\ell = 0$ (an empty sequence) gives empty rows. With **left** padding of $q$ pads, query $t < q$ is a pad that may only attend keys $j\le t$, all of which are pads: rows $0..q-1$ are empty → NaN, which then propagates through later layers and backward. The solution handles empty rows by replacing their scores by 0 before the softmax and multiplying the probabilities by `any_ok` afterwards.
</details>
'''),
    ex(r'''
def masked_causal_attention(q, k, v, lengths):
    """q,k,v: (B, H, T, Dh); lengths: (B,) valid lengths (right padding).
    Causal + key padding mask. Rows with no valid key must output zeros (not NaN).
    Returns (B, H, T, Dh)."""
    # TODO
    raise NotImplementedError
''', r'''
def masked_causal_attention(q, k, v, lengths):
    """q,k,v: (B, H, T, Dh); lengths: (B,) valid lengths (right padding).
    Causal + key padding mask. Rows with no valid key must output zeros (not NaN).
    Returns (B, H, T, Dh)."""
    B, H, T, Dh = q.shape
    causal = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()                  # (T, T)
    key_ok = torch.arange(T, device=q.device)[None, :] < lengths[:, None]                # (B, T)
    allowed = causal[None, None] & key_ok[:, None, None, :]                               # (B, 1, T, T)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(Dh)
    scores = scores.masked_fill(~allowed, float("-inf"))
    any_ok = allowed.any(-1, keepdim=True)                                                # (B, 1, T, 1)
    scores = torch.where(any_ok, scores, torch.zeros_like(scores))                        # avoid all -inf rows
    attn = scores.softmax(-1) * any_ok
    return attn @ v
'''),
    code(r'''
torch.manual_seed(0)
B, H, T, Dh = 3, 2, 5, 4
q, k, v = torch.randn(3, B, H, T, Dh).unbind(0)
lengths = torch.tensor([5, 3, 0])
out = masked_causal_attention(q, k, v, lengths)
assert torch.isfinite(out).all()
for b in range(B):
    L = int(lengths[b])
    if L > 0:
        ref = F.scaled_dot_product_attention(q[b:b+1, :, :L], k[b:b+1, :, :L], v[b:b+1, :, :L], is_causal=True)
        assert_close(out[b:b+1, :, :L], ref, atol=1e-5, rtol=1e-5)
assert (out[2] == 0).all()
print("✅ Mock2 follow-up (padding mask, no NaN)")
'''),
    md(r'''
---
## Mock 3 · Conv2d from scratch → causal temporal conv

> **Interviewer:** "Implement a 2D convolution forward pass — `(N, C_in, H, W)` input, `(C_out, C_in, kH, kW)` weight, with stride and zero padding. Don't use `F.conv2d`."

<details><summary>Clarifying questions</summary>

- Square stride/padding or per-axis? Dilation? groups? bias?
- Cross-correlation (like PyTorch, no kernel flip) — confirm.
- Performance expectations: loops OK first, then vectorize (im2col)?
- Output size formula: `floor((H + 2p - k) / s) + 1` (count of window starts $i s$ with $is + k \le H + 2p$; derivation in Chapter 09, Section 1).
</details>

Say up front: **write the loop version first to make sure it is correct, then vectorize with unfold/im2col**.
'''),
    ex(r'''
def conv2d_im2col(x, w, b=None, stride=1, padding=0):
    """x: (N, C_in, H, W); w: (C_out, C_in, kH, kW); b: (C_out,) or None.
    Vectorized (no Python loops over output pixels). Allowed: F.pad, Tensor.unfold / as_strided, matmul.
    Returns (N, C_out, H_out, W_out)."""
    # TODO
    raise NotImplementedError
''', r'''
def conv2d_im2col(x, w, b=None, stride=1, padding=0):
    """x: (N, C_in, H, W); w: (C_out, C_in, kH, kW); b: (C_out,) or None.
    Vectorized (no Python loops over output pixels). Allowed: F.pad, Tensor.unfold / as_strided, matmul.
    Returns (N, C_out, H_out, W_out)."""
    N, C, H, W = x.shape
    Co, Ci, kH, kW = w.shape
    assert C == Ci
    x = F.pad(x, (padding, padding, padding, padding))
    # patches: (N, C, H_out, W_out, kH, kW)
    patches = x.unfold(2, kH, stride).unfold(3, kW, stride)
    Ho, Wo = patches.shape[2], patches.shape[3]
    cols = patches.permute(0, 2, 3, 1, 4, 5).reshape(N, Ho * Wo, C * kH * kW)   # (N, L, C*kH*kW)
    out = cols @ w.reshape(Co, -1).T                                              # (N, L, Co)
    if b is not None:
        out = out + b
    return out.transpose(1, 2).reshape(N, Co, Ho, Wo)
'''),
    code(r'''
torch.manual_seed(0)
for (H, W, k, s, p) in [(7, 7, 3, 1, 1), (8, 6, 3, 2, 1), (5, 9, 2, 3, 0), (4, 4, 1, 1, 0)]:
    x = torch.randn(2, 3, H, W); w = torch.randn(4, 3, k, k); b = torch.randn(4)
    assert_close(conv2d_im2col(x, w, b, s, p), F.conv2d(x, w, b, s, p), atol=1e-5, rtol=1e-5)
print("✅ Mock3 stage 1 (im2col conv2d)")
'''),
    md(r'''
**Follow-up (~10 min)**: *"Now the input is video `(N, C, T, H, W)` and we need a **causal** 3D conv in time (output at frame t only sees frames ≤ t), 'same' spatial padding, stride 1. Implement it using `F.conv3d` for the core op — the point is the padding."*

The argument to say out loud: after padding $k_T - 1$ frames on the past side only, output $t$ is $\sum_{a=0}^{k_T-1} w_a\, x[t - (k_T-1-a)]$, so it reads lags $0..k_T-1$, all non-negative (never the future), and $T_{out} = T + (k_T-1) - k_T + 1 = T$. Symmetric padding $\lfloor k_T/2\rfloor$ would make it read $x[t + \lfloor k_T/2 \rfloor]$.
'''),
    ex(r'''
def causal_conv3d(x, w, b=None):
    """x: (N, C_in, T, H, W); w: (C_out, C_in, kT, kH, kW) with odd kH, kW. Stride 1.
    Temporal: pad kT-1 frames on the PAST side only. Spatial: symmetric 'same' padding.
    Returns (N, C_out, T, H, W)."""
    # TODO
    raise NotImplementedError
''', r'''
def causal_conv3d(x, w, b=None):
    """x: (N, C_in, T, H, W); w: (C_out, C_in, kT, kH, kW) with odd kH, kW. Stride 1.
    Temporal: pad kT-1 frames on the PAST side only. Spatial: symmetric 'same' padding.
    Returns (N, C_out, T, H, W)."""
    kT, kH, kW = w.shape[2:]
    # F.pad order: last dim first -> (W_left, W_right, H_top, H_bottom, T_front, T_back)
    x = F.pad(x, (kW // 2, kW // 2, kH // 2, kH // 2, kT - 1, 0))
    return F.conv3d(x, w, b)
'''),
    code(r'''
torch.manual_seed(0)
x = torch.randn(1, 2, 6, 5, 5); w = torch.randn(3, 2, 3, 3, 3)
y = causal_conv3d(x, w)
assert y.shape == (1, 3, 6, 5, 5)
x2 = x.clone(); x2[:, :, 4:] += 10.0          # perturb future frames
assert_close(causal_conv3d(x2, w)[:, :, :4], y[:, :, :4])
assert not torch.allclose(causal_conv3d(x2, w)[:, :, 4:], y[:, :, 4:])
print("✅ Mock3 follow-up (causal temporal conv)")
'''),
    md(r'''
---
## Mock 4 · Softmax cross-entropy: forward + hand-written gradient + one training step

> **Interviewer:** "Given logits `(N, K)` and integer labels `(N,)`, implement mean cross-entropy loss and its gradient w.r.t. the logits without autograd. Make it numerically stable."

<details><summary>Clarifying questions</summary>

- Reduction mean over N? Labels guaranteed in `[0, K)`? Any `ignore_index`?
- Logits can be large (e.g. 1000)? → log-sum-exp trick.
- Return loss scalar + grad `(N, K)`.
</details>
'''),
    ex(r'''
def ce_loss_and_grad(logits, y):
    """logits: (N, K), y: (N,) long. Return (loss scalar tensor, dlogits (N, K)) for mean CE.
    Must be stable for huge logits."""
    # TODO
    raise NotImplementedError
''', r'''
def ce_loss_and_grad(logits, y):
    """logits: (N, K), y: (N,) long. Return (loss scalar tensor, dlogits (N, K)) for mean CE.
    Must be stable for huge logits."""
    N = logits.shape[0]
    z = logits - logits.max(dim=1, keepdim=True).values           # shift: exp(z) <= 1
    lse = torch.log(torch.exp(z).sum(dim=1, keepdim=True))         # (N, 1)
    logp = z - lse                                                 # log-softmax
    loss = -logp[torch.arange(N), y].mean()
    grad = logp.exp()
    grad[torch.arange(N), y] -= 1
    return loss, grad / N
'''),
    code(r'''
torch.manual_seed(0)
logits = (torch.randn(6, 5, dtype=torch.float64) * 3).requires_grad_()
y = torch.randint(0, 5, (6,))
loss, g = ce_loss_and_grad(logits.detach(), y)
ref = F.cross_entropy(logits, y); ref.backward()
assert_close(loss, ref.detach()); assert_close(g, logits.grad)
big = torch.tensor([[1000.0, 0.0, -1000.0]]); l, gg = ce_loss_and_grad(big, torch.tensor([1]))
assert torch.isfinite(l) and torch.isfinite(gg).all()
assert_close(l, F.cross_entropy(big, torch.tensor([1])))
print("✅ Mock4 stage 1")
'''),
    md(r'''
**Follow-up (~12 min)**: *"Add `ignore_index` (labels equal to -100 are ignored; mean over non-ignored) and label smoothing ε. Then use your gradient to train a linear classifier for a few SGD steps and show the loss goes down."*

Label smoothing target distribution: $q = (1-\epsilon)\,\text{onehot} + \epsilon/K$, loss $= -\sum_k q_k \log p_k$, gradient $= p - q$ (then divide by the number of valid samples).

Derivation of the gradient (one sample, logits $z\in\mathbb R^K$, $p = \text{softmax}(z)$, any target distribution $q$ with $\sum_k q_k = 1$): $\log p_k = z_k - \text{LSE}(z)$ with $\text{LSE}(z) = \log\sum_j e^{z_j}$ and $\partial\,\text{LSE}/\partial z_j = p_j$. So
$$\frac{\partial}{\partial z_j}\Big(-\sum_k q_k \log p_k\Big) = -q_j + \Big(\sum_k q_k\Big)p_j = p_j - q_j .$$
The one-hot case of Stage 1 is $q = \text{onehot}(y)$. With `ignore_index`, ignored rows contribute neither to the sum nor to the count, so the mean divides by $n_{valid}$ and their gradient rows are 0. Stability: computing $\log p = z - \max z - \log\sum e^{z - \max z}$ never exponentiates a positive number, so it cannot overflow.
'''),
    ex(r'''
def ce_loss_and_grad_v2(logits, y, ignore_index=-100, label_smoothing=0.0):
    """Like ce_loss_and_grad but with ignore_index and label smoothing (PyTorch semantics).
    If all targets are ignored, return loss 0 and zero grad (document this choice)."""
    # TODO
    raise NotImplementedError
''', r'''
def ce_loss_and_grad_v2(logits, y, ignore_index=-100, label_smoothing=0.0):
    """Like ce_loss_and_grad but with ignore_index and label smoothing (PyTorch semantics).
    If all targets are ignored, return loss 0 and zero grad (document this choice)."""
    N, K = logits.shape
    valid = y != ignore_index                                       # (N,)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return logits.new_zeros(()), torch.zeros_like(logits)
    z = logits - logits.max(1, keepdim=True).values
    logp = z - z.exp().sum(1, keepdim=True).log()
    y_safe = torch.where(valid, y, torch.zeros_like(y))            # avoid indexing with -100
    q = torch.full_like(logp, label_smoothing / K)
    q[torch.arange(N), y_safe] += 1 - label_smoothing
    per = -(q * logp).sum(1) * valid
    loss = per.sum() / n_valid
    grad = (logp.exp() - q) * valid[:, None] / n_valid
    return loss, grad
'''),
    code(r'''
torch.manual_seed(0)
logits = torch.randn(8, 4, dtype=torch.float64, requires_grad=True)
y = torch.tensor([0, 3, -100, 1, 2, -100, 3, 0])
for eps in [0.0, 0.1]:
    logits.grad = None
    ref = F.cross_entropy(logits, y, ignore_index=-100, label_smoothing=eps); ref.backward()
    l, g = ce_loss_and_grad_v2(logits.detach(), y, label_smoothing=eps)
    assert_close(l, ref.detach()); assert_close(g, logits.grad)
l0, g0 = ce_loss_and_grad_v2(torch.randn(2, 3), torch.tensor([-100, -100]))
assert l0.item() == 0 and (g0 == 0).all()
# train a linear classifier with manual gradients
X = torch.randn(200, 2); Y = (X[:, 0] + X[:, 1] > 0).long()
W = torch.zeros(2, 2); bvec = torch.zeros(2); losses = []
for step in range(100):
    l, dlogits = ce_loss_and_grad_v2(X @ W + bvec, Y)
    W -= 0.5 * (X.T @ dlogits); bvec -= 0.5 * dlogits.sum(0); losses.append(l.item())
acc = ((X @ W + bvec).argmax(1) == Y).float().mean().item()
print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f}, acc {acc:.2f}")
assert losses[-1] < losses[0] and acc > 0.95
print("✅ Mock4 follow-up")
'''),
    md(r'''
---
## Mock 5 · "Algorithms + ML": vectorized k-means (with changing constraints)

> **Interviewer:** "Implement k-means for `X: (N, D)` with `k` clusters. Vectorize the assignment step. Then we'll talk about edge cases."

<details><summary>Clarifying questions</summary>

- Initialization: random points or k-means++? Seeded for determinism?
- Stopping criterion: max iters / assignments unchanged / centroid shift < tol?
- What to do with empty clusters? (Re-seed to the farthest point / keep old centroid.)
- Distance: squared Euclidean. Memory: N×k distance matrix OK?
</details>
'''),
    ex(r'''
def kmeans(X, k, iters=100, seed=0):
    """X: (N, D) float. Return (centroids (k, D), labels (N,) long).
    Init: k-means++ (torch.Generator seeded): first center uniform, next ones sampled with
    probability proportional to squared distance to the nearest chosen center.
    Assignment vectorized via ||x||^2 + ||c||^2 - 2 x.c. Empty cluster -> reassign its centroid
    to the point farthest from its assigned centroid. Stop when labels stop changing."""
    # TODO
    raise NotImplementedError
''', r'''
def kmeans_pp_init(X, k, g):
    N = X.shape[0]
    idx = [int(torch.randint(N, (1,), generator=g))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)                                              # (N,)
    for _ in range(1, k):
        if d2.sum() <= 0:                                                           # all points identical to centers
            nxt = int(torch.randint(N, (1,), generator=g))
        else:
            nxt = int(torch.multinomial(d2, 1, generator=g))
        idx.append(nxt)
        d2 = torch.minimum(d2, ((X - X[nxt]) ** 2).sum(1))
    return X[idx].clone()

def kmeans(X, k, iters=100, seed=0):
    """X: (N, D) float. Return (centroids (k, D), labels (N,) long).
    Init: k-means++ (torch.Generator seeded): first center uniform, next ones sampled with
    probability proportional to squared distance to the nearest chosen center.
    Assignment vectorized via ||x||^2 + ||c||^2 - 2 x.c. Empty cluster -> reassign its centroid
    to the point farthest from its assigned centroid. Stop when labels stop changing."""
    N, D = X.shape
    assert 1 <= k <= N
    g = torch.Generator().manual_seed(seed)
    C = kmeans_pp_init(X, k, g)
    labels = None
    for _ in range(iters):
        d2 = (X * X).sum(1, keepdim=True) + (C * C).sum(1)[None] - 2 * X @ C.T      # (N, k)
        new_labels = d2.argmin(1)
        if labels is not None and torch.equal(new_labels, labels):
            break
        labels = new_labels
        counts = torch.bincount(labels, minlength=k)                                # (k,)
        sums = torch.zeros(k, D, dtype=X.dtype).index_add_(0, labels, X)
        C = sums / counts.clamp_min(1)[:, None].to(X.dtype)
        dist_to_own = d2.gather(1, labels[:, None]).squeeze(1).clone()
        for j in torch.nonzero(counts == 0).flatten().tolist():                     # empty clusters
            far = dist_to_own.argmax()
            C[j] = X[far]
            dist_to_own[far] = -1.0                                                 # don't reuse the same point
    return C, labels
'''),
    code(r'''
torch.manual_seed(0)
centers = torch.tensor([[0., 0.], [10., 0.], [0., 10.]])
X = torch.cat([c + torch.randn(50, 2) * 0.5 for c in centers])
C, lab = kmeans(X, 3)
# each true cluster maps to exactly one label
groups = [set(lab[i * 50:(i + 1) * 50].tolist()) for i in range(3)]
assert all(len(s) == 1 for s in groups) and len(set.union(*groups)) == 3
assert_close(torch.sort(C[:, 0] + 100 * C[:, 1]).values,
                           torch.sort(centers[:, 0] + 100 * centers[:, 1]).values, atol=0.5 * 101, rtol=0)
# edge case: duplicate points + k == N
Xd = torch.tensor([[1., 1.], [1., 1.], [5., 5.]])
C2, l2 = kmeans(Xd, 3)
assert l2.shape == (3,) and torch.isfinite(C2).all()
print("✅ Mock5 k-means")
'''),
    md(r'''
**Follow-up (verbal + optional code)**:
1. *"N = 100M points, doesn't fit in memory."* → mini-batch k-means (update each centroid with a running mean per batch, learning rate = 1/count), or compute the distance matrix `(chunk, k)` in chunks.
2. *"Why k-means++ instead of random init?"* → random initialization may put two centers in the same cluster → convergence to a bad local minimum (this problem's test would fail with random init). k-means++ samples proportionally to $D(x)^2$ and has an O(log k) approximation guarantee; in practice you also run several restarts and keep the one with the smallest inertia.
3. *"Complexity?"* → O(N·k·D) time per iteration, O(N·k) memory (the distance matrix; can be chunked down to O(chunk·k)).
4. *"Why does `||x||²+||c||²-2x·c` sometimes give small negative numbers?"* → floating-point cancellation: when $x \approx c$ the true value is tiny but it is computed as a difference of two numbers of size $\approx 2\|x\|^2$, each with rounding error $\approx\varepsilon\|x\|^2$, so the result can be off by that much in either direction. Argmin is usually unaffected (the error is similar for all centroids), but if you take a sqrt you need `clamp_min(0)`.
5. *"Does Lloyd's algorithm always stop?"* → Yes. The objective (inertia) $J = \sum_i \|x_i - c_{\ell_i}\|^2$ never increases: the assignment step picks, for fixed centroids, the closest centroid for every point; the update step sets each centroid to the mean of its points, which minimizes $\sum_{i\in S}\|x_i - c\|^2$ over $c$ (the gradient $2\sum_{i\in S}(c - x_i)$ vanishes at the mean). If ties are broken consistently (a point changes cluster only when another centroid is strictly closer), every change of labels strictly decreases $J$, so no partition can repeat; there are finitely many partitions of $N$ points into $k$ clusters, so the labels eventually stop changing (the `iters` cap guards against floating-point ties). Re-seeding an empty cluster at the farthest point also lowers $J$, since that point's distance drops to 0. It converges to a **local** minimum only, which is why initialization matters.
'''),
    md(r'''
---
## Mock 6 · Video generation: video tokens + frame-causal attention + per-frame KV cache (autoregressive video world models)

> **Interviewer:** "We're building an autoregressive video world model: each frame is generated conditioned on previous frames. Step one: turn a video `x: (B, T, C, H, W)` into a sequence of patch tokens, and back. Then implement the attention mask so tokens in frame t can attend to all tokens in frames ≤ t — including other tokens in the same frame — but never to future frames."

<details><summary>Clarifying questions</summary>

- Patch size: spatial `p` only, or also temporal `pt` (tubelets)? Assume `H % p == 0`, `W % p == 0`, `T % pt == 0`?
- Token order: frame-major (all tokens of frame 0 first)? (Needed so the block-causal mask is a clean block lower-triangular matrix.)
- Within a frame: bidirectional attention? (Yes — frames are generated as a whole, e.g. by a diffusion head.)
- Single head or multi-head? Do I need incremental decoding later? (Probably — design the cache in.)
</details>

**Stage 1 (~12 min)**: patchify / unpatchify (must be exact inverses) + frame-causal mask.
'''),
    ex(r'''
def patchify_video(x, p, pt=1):
    """x: (B, T, C, H, W) -> tokens (B, N, pt*p*p*C) with N = (T//pt) * (H//p) * (W//p),
    frame-major order (time-patch index outermost, then row, then column).
    Feature layout within a token: (pt, p, p, C)."""
    # TODO
    raise NotImplementedError

def unpatchify_video(tokens, T, C, H, W, p, pt=1):
    """Exact inverse of patchify_video."""
    # TODO
    raise NotImplementedError

def frame_causal_mask(num_frames, tokens_per_frame, device=None):
    """bool (N, N), N = num_frames * tokens_per_frame. True = query i may attend key j,
    iff frame(j) <= frame(i)."""
    # TODO
    raise NotImplementedError
''', r'''
def patchify_video(x, p, pt=1):
    """x: (B, T, C, H, W) -> tokens (B, N, pt*p*p*C) with N = (T//pt) * (H//p) * (W//p),
    frame-major order (time-patch index outermost, then row, then column).
    Feature layout within a token: (pt, p, p, C)."""
    B, T, C, H, W = x.shape
    assert T % pt == 0 and H % p == 0 and W % p == 0, "sizes must be divisible by patch sizes"
    x = x.reshape(B, T // pt, pt, C, H // p, p, W // p, p)
    x = x.permute(0, 1, 4, 6, 2, 5, 7, 3)          # (B, T', H', W', pt, p, p, C)
    return x.reshape(B, (T // pt) * (H // p) * (W // p), pt * p * p * C)

def unpatchify_video(tokens, T, C, H, W, p, pt=1):
    """Exact inverse of patchify_video."""
    B = tokens.shape[0]
    x = tokens.reshape(B, T // pt, H // p, W // p, pt, p, p, C)
    x = x.permute(0, 1, 4, 7, 2, 5, 3, 6)          # (B, T', pt, C, H', p, W', p)
    return x.reshape(B, T, C, H, W)

def frame_causal_mask(num_frames, tokens_per_frame, device=None):
    """bool (N, N), N = num_frames * tokens_per_frame. True = query i may attend key j,
    iff frame(j) <= frame(i)."""
    f = torch.arange(num_frames * tokens_per_frame, device=device) // tokens_per_frame
    return f[:, None] >= f[None, :]
'''),
    code(r'''
torch.manual_seed(0)
x = torch.randn(2, 4, 3, 8, 12)
for p, pt in [(4, 1), (2, 2), (4, 4)]:
    tok = patchify_video(x, p, pt)
    assert tok.shape == (2, (4 // pt) * (8 // p) * (12 // p), pt * p * p * 3)
    assert_close(unpatchify_video(tok, 4, 3, 8, 12, p, pt), x)
# content check: first token = top-left p x p patch of frame 0, laid out as (p, p, C)
tok = patchify_video(x, 4, 1)
assert_close(tok[0, 0], x[0, 0, :, :4, :4].permute(1, 2, 0).reshape(-1))
# frame-major: token index (H/p)*(W/p) is the first patch of frame 1
assert_close(tok[0, (8 // 4) * (12 // 4)], x[0, 1, :, :4, :4].permute(1, 2, 0).reshape(-1))
m = frame_causal_mask(3, 2)
expected = torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0],
                         [1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.bool)
assert same_values(m, expected)
# equivalent Kronecker construction: tril over frames (x) ones over tokens
assert_close(m.int(), torch.kron(torch.ones(3, 3).tril(), torch.ones(2, 2)).int())
print("✅ Mock6 stage 1 (video patchify + frame-causal mask)")
'''),
    md(r'''
**Stage 2 (~15 min)**: *"Now generation happens one frame at a time. Implement multi-head attention with a KV cache where each call receives the tokens of the next frame(s), and show it matches running the full sequence with the frame-causal mask."*

Key points (say them while you write):
- The cache stores the **already-projected** K and V: `(B, H, T_past, Dh)`; the query of a new frame can see all past frames + all tokens of the current frame (bidirectional within a frame).
- When the new input contains multiple frames (chunked prefill), the mask uses **absolute frame indices**: query frame index = `past_frames + local_frame`.
- Complexity (per layer, model width $D$, $P$ tokens per frame, $N_{past}$ cached tokens): generating one frame costs $O(PD^2)$ for the projections plus $O(P\,(N_{past}+P)\,D)$ for the attention scores and weighted sum, instead of $O(N^2 D)$ attention when recomputing the whole sequence of $N$ tokens.
- Memory: `2 · B · layers · H_kv · N · Dh · bytes` (derivation in the follow-up below; $H_{kv} = H$ here).
'''),
    ex(r'''
class FrameCausalAttention(nn.Module):
    """Attributes the tests rely on: `self.qkv = nn.Linear(D, 3*D)` (outputs concatenated as q | k | v,
    each split into H heads of size D // H) and `self.proj = nn.Linear(D, D)` (applied last)."""
    def __init__(self, D, H, tokens_per_frame):
        super().__init__()
        # TODO: fused qkv Linear(D, 3D), out proj Linear(D, D)
        raise NotImplementedError

    def forward(self, x, cache=None):
        """x: (B, n*P, D) tokens of n new frames (P = tokens_per_frame).
        cache: None or dict(k=(B,H,N_past,Dh), v=(B,H,N_past,Dh)).
        Returns (out (B, n*P, D), new_cache) with new_cache in the same dict format, new tokens included."""
        # TODO
        raise NotImplementedError
''', r'''
class FrameCausalAttention(nn.Module):
    def __init__(self, D, H, tokens_per_frame):
        super().__init__()
        assert D % H == 0
        self.D, self.H, self.Dh, self.P = D, H, D // H, tokens_per_frame
        self.qkv = nn.Linear(D, 3 * D)
        self.proj = nn.Linear(D, D)

    def forward(self, x, cache=None):
        """x: (B, n*P, D) tokens of n new frames (P = tokens_per_frame).
        cache: None or dict(k=(B,H,N_past,Dh), v=(B,H,N_past,Dh)).
        Returns (out (B, n*P, D), new_cache)."""
        B, N, D = x.shape
        assert N % self.P == 0, "input must contain whole frames"
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, N, self.H, self.Dh).transpose(1, 2) for t in (q, k, v))   # (B, H, N, Dh)
        if cache is not None:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        Nk = k.shape[2]
        past = Nk - N
        q_frame = (past + torch.arange(N, device=x.device)) // self.P                   # absolute frame ids
        k_frame = torch.arange(Nk, device=x.device) // self.P
        allowed = q_frame[:, None] >= k_frame[None, :]                                  # (N, Nk)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.Dh)
        attn = scores.masked_fill(~allowed, float("-inf")).softmax(-1)                 # every row has >= 1 key
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.proj(out), {"k": k, "v": v}
'''),
    code(r'''
torch.manual_seed(0)
B, F_, P, D, H = 2, 4, 6, 16, 4
attn = FrameCausalAttention(D, H, P)
x = torch.randn(B, F_ * P, D)
full, _ = attn(x)
# reference: SDPA with the frame-causal boolean mask
q, k, v = attn.qkv(x).split(D, -1)
q, k, v = (t.view(B, -1, H, D // H).transpose(1, 2) for t in (q, k, v))
ref = attn.proj(F.scaled_dot_product_attention(q, k, v, attn_mask=frame_causal_mask(F_, P)).transpose(1, 2).reshape(B, -1, D))
assert_close(full, ref, atol=1e-5, rtol=1e-5)
# frame-by-frame generation with cache == full forward
outs, cache = [], None
for f in range(F_):
    o, cache = attn(x[:, f * P:(f + 1) * P], cache)
    outs.append(o)
assert_close(torch.cat(outs, 1), full, atol=1e-5, rtol=1e-5)
# chunked prefill: 2 frames, then 1, then 1
o1, c = attn(x[:, :2 * P]); o2, c = attn(x[:, 2 * P:3 * P], c); o3, c = attn(x[:, 3 * P:], c)
assert_close(torch.cat([o1, o2, o3], 1), full, atol=1e-5, rtol=1e-5)
# causality: editing frame 2 changes nothing in frames 0-1; within-frame attention is bidirectional
x2 = x.clone(); x2[:, 2 * P + 3] += 5.0
o_edit, _ = attn(x2)
assert_close(o_edit[:, :2 * P], full[:, :2 * P])
assert not torch.allclose(o_edit[:, 2 * P], full[:, 2 * P]), "token 0 of frame 2 should see token 3 of frame 2"
print("✅ Mock6 stage 2 (frame-causal attention + per-frame KV cache)")
'''),
    md(r'''
**Follow-up (verbal, ~8 min)**: *"Videos are minutes long, so the cache grows without bound. What do you do?"*
<details><summary>Reference answer: key points</summary>

- **Sliding window over frames** (keep only the K/V of the most recent W frames): the mask becomes `0 <= frame(i) - frame(j) < W`; the cache is a ring buffer, memory O(W·P). Downside: content beyond the window is "forgotten" (the object permanence problem).
- **Local + global context**: sliding window + a few global / sink tokens (or compressed memory tokens, a first-frame anchor), balancing detail and long-range consistency.
- **Compress old frames**: pool / learned-compress old frames before putting them in the cache; or lower their spatial resolution.
- **Positional encoding**: with RoPE, mind the relative positions after the window slides (does the cache store rotated K or raw K?); absolute position encodings go beyond the training length.
- **Memory estimate, derived.** For every layer and every cached token you store one key vector and one value vector per KV head, each of $D_h$ numbers. So per token per layer: $2\cdot H_{kv}\cdot D_h$ numbers. Multiplying by the number of layers $L$, cached tokens $N = F\cdot P$ (frames × tokens per frame), batch size $B$ and bytes per number $b$:
  $$M_{KV} = 2\cdot B\cdot L\cdot H_{kv}\cdot D_h\cdot N\cdot b .$$
  With standard multi-head attention $H_{kv}D_h = H D_h = D$. Example: $B=1$, $L=30$, $D=2048$, $P=1024$ tokens per frame, $F = 64$ frames ($N = 65{,}536$), fp16 ($b=2$): $2\cdot30\cdot2048\cdot65{,}536\cdot2\ \text{B} \approx 1.6\times10^{10}$ B ≈ 16 GB, i.e. about 0.25 GB **per frame**, growing linearly with video length, which is why windowing / compression is needed. Grouped-query attention reduces it by the factor $H/H_{kv}$ (e.g. 4x with 32 query heads sharing 8 KV heads); an 8-bit cache halves it again. The cell below checks the formula against the cache tensors of `FrameCausalAttention`.
- **Exposure bias**: training uses teacher forcing while inference uses the model's own generated frames → drift; fixes: add noise to context frames (Diffusion Forcing), autoregressive rollout during training (Self-Forcing).
</details>
'''),
    code(r'''
# KV-cache memory formula vs the actual cache tensors (one layer of FrameCausalAttention)
def kv_cache_bytes(B, layers, H_kv, Dh, N, bytes_per):
    return 2 * B * layers * H_kv * Dh * N * bytes_per

torch.manual_seed(0)
Bc, Fc, Pc, Dc, Hc = 2, 3, 5, 16, 4
layer = FrameCausalAttention(Dc, Hc, Pc)
_, cache_c = layer(torch.randn(Bc, Fc * Pc, Dc))
actual = sum(t.numel() * t.element_size() for t in cache_c.values())
assert actual == kv_cache_bytes(Bc, 1, Hc, Dc // Hc, Fc * Pc, 4)          # float32: 4 bytes
print(f"cache of {Fc * Pc} tokens: {actual} bytes (formula agrees)")
gb = kv_cache_bytes(1, 30, 2048 // 64, 64, 64 * 1024, 2) / 1e9               # the worked example above
print(f"30 layers, D=2048, 64 frames x 1024 tokens, fp16: {gb:.1f} GB")
assert 16 < gb < 17
'''),
    md(r'''
---
## Mock 7 · Vision: optical-flow backward warp (without grid_sample) + occlusion detection

> **Interviewer:** "Given an image `img: (B, C, H, W)` and an optical flow `flow: (B, 2, H, W)` in pixels (channel 0 = x/horizontal, channel 1 = y/vertical), implement backward warping: `out[b, :, y, x] = img[b, :, y + flow_y, x + flow_x]` with bilinear interpolation. Out-of-bounds samples contribute zero. Please don't use `grid_sample` — we'll use it to test."

<details><summary>Clarifying questions</summary>

- Flow convention: backward flow (target pixel → source location)? Units pixels? Channel order (x, y)?
- Out-of-bounds: zero padding per corner (like `grid_sample(padding_mode='zeros')`) or border clamp?
- Pixel-center convention: integer coordinates are pixel centers (`align_corners=True` equivalent when converting to grid_sample's normalized coords).
- Need gradients w.r.t. flow? (Yes for unsupervised flow training — bilinear weights give gradients; `floor` doesn't, which is fine.)
</details>
'''),
    ex(r'''
def warp_bilinear(img, flow):
    """img: (B, C, H, W); flow: (B, 2, H, W) in pixels (x then y). Backward warp with bilinear
    interpolation; each of the 4 corners outside the image contributes 0. No grid_sample.
    Returns (B, C, H, W)."""
    # TODO
    raise NotImplementedError
''', r'''
def warp_bilinear(img, flow):
    """img: (B, C, H, W); flow: (B, 2, H, W) in pixels (x then y). Backward warp with bilinear
    interpolation; each of the 4 corners outside the image contributes 0. No grid_sample.
    Returns (B, C, H, W)."""
    B, C, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, device=img.device, dtype=img.dtype),
                            torch.arange(W, device=img.device, dtype=img.dtype), indexing="ij")
    sx = xs[None] + flow[:, 0]                                       # (B, H, W) source x
    sy = ys[None] + flow[:, 1]
    x0, y0 = sx.floor(), sy.floor()
    wx1, wy1 = sx - x0, sy - y0                                      # weights of the +1 corners
    flat = img.reshape(B, C, H * W)
    out = torch.zeros_like(img)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        cx, cy = x0 + dx, y0 + dy
        w = (wx1 if dx else 1 - wx1) * (wy1 if dy else 1 - wy1)     # (B, H, W)
        valid = (cx >= 0) & (cx <= W - 1) & (cy >= 0) & (cy <= H - 1)
        idx = (cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)).long().reshape(B, 1, H * W).expand(B, C, H * W)
        vals = flat.gather(2, idx).reshape(B, C, H, W)
        out = out + vals * (w * valid)[:, None]
    return out
'''),
    code(r'''
def warp_reference(img, flow):
    B, C, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, dtype=img.dtype), torch.arange(W, dtype=img.dtype), indexing="ij")
    gx = 2 * (xs[None] + flow[:, 0]) / (W - 1) - 1                  # pixel -> [-1, 1] with align_corners=True
    gy = 2 * (ys[None] + flow[:, 1]) / (H - 1) - 1
    return F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=True)

torch.manual_seed(0)
img = torch.randn(2, 3, 9, 11, dtype=torch.float64)
flow = torch.randn(2, 2, 9, 11, dtype=torch.float64) * 3
assert_close(warp_bilinear(img, flow), warp_reference(img, flow))
assert_close(warp_bilinear(img, torch.zeros_like(flow)), img)                     # zero flow
shift = torch.zeros_like(flow); shift[:, 0] = 2.0                                                  # integer shift
assert_close(warp_bilinear(img, shift)[..., :-2], img[..., 2:])
# gradient flows to the flow field (needed for unsupervised flow training)
fl = flow.clone().requires_grad_(); warp_bilinear(img, fl).sum().backward()
assert fl.grad is not None and fl.grad.abs().sum() > 0
print("✅ Mock7 stage 1 (bilinear backward warp from scratch)")
'''),
    md(r'''
**Follow-up 1 (~10 min)**: *"Warping is wrong in occluded regions. Given forward flow `f_fw` (frame1→frame2) and backward flow `f_bw` (frame2→frame1), compute an occlusion mask for frame 1 using forward–backward consistency."*

The UnFlow (Meister et al. 2018) criterion: pixel $x$ is considered occluded when
$$\big|f_{fw}(x) + \tilde f_{bw}(x)\big|^2 > \alpha_1\big(|f_{fw}(x)|^2 + |\tilde f_{bw}(x)|^2\big) + \alpha_2,\qquad \tilde f_{bw}(x) = f_{bw}\big(x + f_{fw}(x)\big)$$
Commonly $\alpha_1 = 0.01,\ \alpha_2 = 0.5$. $\tilde f_{bw}$ is just $f_{bw}$ warped by $f_{fw}$ -- reuse the `warp_bilinear` you just wrote.

<details><summary>What the criterion means (say this before coding)</summary>

- **Notation.** $x$ is a pixel position in frame 1, $f_{fw}(x)\in\mathbb R^2$ its displacement to frame 2, $f_{bw}(y)$ the displacement of a frame-2 pixel $y$ back to frame 1 (both in pixels). $|\cdot|$ is the Euclidean norm.
- **The round trip.** If the scene point seen at $x$ is visible in both frames and both flows are correct, then going forward and back returns to the start: $x \to y = x + f_{fw}(x) \to y + f_{bw}(y) = x$. Hence $f_{fw}(x) + f_{bw}(x + f_{fw}(x)) = 0$, i.e. $f_{fw}(x) + \tilde f_{bw}(x) = 0$. The left-hand side of the criterion is the squared length of the **round-trip error**.
- **Why occlusion violates it.** If the point at $x$ is hidden in frame 2, then $y$ shows a *different* surface (the occluder), and $f_{bw}(y)$ describes the occluder's motion, which in general is not $-f_{fw}(x)$. So the round-trip error is large exactly where correspondence does not exist. It is also large where either flow estimate is simply wrong, so the mask flags "occluded **or** unreliable", which is what you want for masking a loss.
- **Why the tolerance grows with the flow magnitude.** Flow errors scale roughly with the motion (large displacements are harder and interpolation errors grow with them), so a fixed threshold would flag many fast-moving but visible pixels. The bound is relative ($\alpha_1 = 0.01$: round-trip error up to about 10% of the flow length, since $\sqrt{0.01}=0.1$) plus an absolute slack ($\alpha_2 = 0.5$: about 0.7 px for small motions) for sub-pixel noise and bilinear sampling error.
- **Out of the frame.** If $x + f_{fw}(x)$ lands outside frame 2, the point has left the view (an occlusion by the image border); it has no correspondence and is marked occluded too.
</details>
'''),
    ex(r'''
def occlusion_mask(f_fw, f_bw, alpha1=0.01, alpha2=0.5):
    """f_fw, f_bw: (B, 2, H, W). Return float mask (B, 1, H, W): 1 = occluded / inconsistent,
    0 = consistent. Pixels whose forward target lands outside the image are occluded too."""
    # TODO
    raise NotImplementedError

def masked_photometric_loss(img1, img2, f_fw, occ):
    """Mean L1 between img1 and img2 warped by f_fw, over NON-occluded pixels and all channels.
    Returns 0 (not NaN) if everything is occluded."""
    # TODO
    raise NotImplementedError
''', r'''
def occlusion_mask(f_fw, f_bw, alpha1=0.01, alpha2=0.5):
    """f_fw, f_bw: (B, 2, H, W). Return float mask (B, 1, H, W): 1 = occluded / inconsistent,
    0 = consistent. Pixels whose forward target lands outside the image are occluded too."""
    B, _, H, W = f_fw.shape
    f_bw_w = warp_bilinear(f_bw, f_fw)                                   # f_bw sampled at x + f_fw(x)
    diff = ((f_fw + f_bw_w) ** 2).sum(1, keepdim=True)
    bound = alpha1 * ((f_fw ** 2).sum(1, keepdim=True) + (f_bw_w ** 2).sum(1, keepdim=True)) + alpha2
    ys, xs = torch.meshgrid(torch.arange(H, device=f_fw.device, dtype=f_fw.dtype),
                            torch.arange(W, device=f_fw.device, dtype=f_fw.dtype), indexing="ij")
    tx, ty = xs + f_fw[:, 0], ys + f_fw[:, 1]
    outside = ((tx < 0) | (tx > W - 1) | (ty < 0) | (ty > H - 1))[:, None]
    return ((diff > bound) | outside).to(f_fw.dtype)

def masked_photometric_loss(img1, img2, f_fw, occ):
    """Mean L1 between img1 and img2 warped by f_fw, over NON-occluded pixels and all channels.
    Returns 0 (not NaN) if everything is occluded."""
    valid = 1 - occ                                                       # (B, 1, H, W)
    err = (img1 - warp_bilinear(img2, f_fw)).abs() * valid
    denom = valid.sum() * img1.shape[1]
    return err.sum() / denom.clamp_min(1.0)
'''),
    code(r'''
torch.manual_seed(0)
B, H, W = 1, 8, 10
f_fw = torch.zeros(B, 2, H, W); f_fw[:, 0] = 2.0          # everything moves 2 px right
f_bw = torch.zeros(B, 2, H, W); f_bw[:, 0] = -2.0
occ = occlusion_mask(f_fw, f_bw)
assert occ.shape == (B, 1, H, W)
assert occ[..., :W - 2].sum() == 0, "interior must be consistent"
assert (occ[..., W - 2:] == 1).all(), "pixels moving out of frame are occluded"
# inconsistent backward flow -> occluded
bad = f_bw.clone(); bad[..., 3:5] = 5.0
assert occlusion_mask(f_fw, bad)[..., 1:3].sum() > 0
# photometric loss: img2 is img1 shifted right by 2 -> zero loss on visible pixels
img1 = torch.randn(B, 3, H, W)
img2 = torch.zeros_like(img1); img2[..., 2:] = img1[..., :-2]
# with f_fw pointing +2: img2 warped at x+2 = img1 at x  -> loss 0 where visible
assert masked_photometric_loss(img1, img2, f_fw, occ) < 1e-6
assert masked_photometric_loss(img1, img2, torch.zeros_like(f_fw), torch.zeros_like(occ)) > 0.1
assert masked_photometric_loss(img1, img2, f_fw, torch.ones_like(occ)) == 0
print("✅ Mock7 follow-up 1 (forward-backward occlusion + masked photometric loss)")
'''),
    md(r'''
**Follow-up 2 (~5 min, classic pitfall)**: *"Our flow network predicts flow at half resolution. Upsample it to full resolution."*

🗣️ *"Upsampling the flow field isn't just resizing the tensor: flow values are displacements in pixels, so when the resolution doubles the values must double too. And x/y must be scaled separately if the two axes are scaled by different factors."*

Why (with `align_corners=False`, Chapter 09 Section 11): a continuous horizontal coordinate maps as $u_{hi} = u_{lo}\cdot W/w$. A displacement is a difference of two coordinates, $\delta = u' - u$, so $\delta_{hi} = (u'_{lo} - u_{lo})\,W/w = \delta_{lo}\,W/w$: the offset $-0.5$ of the pixel-index convention cancels in the difference, and only the scale factor remains. The same holds vertically with $H/h$.
'''),
    ex(r'''
def upsample_flow(flow, out_h, out_w):
    """flow: (B, 2, h, w) in pixels of the low-res grid (x then y). Bilinear resize to (out_h, out_w)
    with align_corners=False AND rescale the x component by out_w / w and y by out_h / h."""
    # TODO
    raise NotImplementedError
''', r'''
def upsample_flow(flow, out_h, out_w):
    """flow: (B, 2, h, w) in pixels of the low-res grid (x then y). Bilinear resize to (out_h, out_w)
    with align_corners=False AND rescale the x component by out_w / w and y by out_h / h."""
    h, w = flow.shape[-2:]
    up = F.interpolate(flow, size=(out_h, out_w), mode="bilinear", align_corners=False)
    scale = torch.tensor([out_w / w, out_h / h], dtype=flow.dtype, device=flow.device).view(1, 2, 1, 1)
    return up * scale
'''),
    code(r'''
lo = torch.zeros(1, 2, 4, 5); lo[:, 0] = 1.5; lo[:, 1] = -0.5
up = upsample_flow(lo, 8, 15)
assert up.shape == (1, 2, 8, 15)
assert_close(up[:, 0], torch.full((1, 8, 15), 4.5))     # x scaled by 15/5 = 3
assert_close(up[:, 1], torch.full((1, 8, 15), -1.0))    # y scaled by 8/4 = 2
print("✅ Mock7 follow-up 2 (flow upsampling rescales values)")
'''),
    md(r'''
**More possible follow-ups (verbal)**
<details><summary>Show</summary>

- *"Gradient of warp w.r.t. flow is zero at integer positions?"* -- Not zero, but not unique. Inside one cell ($x_0 \le s_x < x_0+1$) the output is $\sum (1-w_x \text{ or } w_x)(1-w_y \text{ or } w_y)\,I[\cdot]$ with $w_x = s_x - x_0$, so
  $\partial\,\text{out}/\partial s_x = (1-w_y)\big(I[y_0, x_0+1] - I[y_0, x_0]\big) + w_y\big(I[y_0+1, x_0+1] - I[y_0+1, x_0]\big)$: an interpolated **finite difference of the image**. The function is piecewise bilinear, continuous, with kinks at integer $s_x$ where the left and right derivatives differ (autograd returns the right-hand one, because `floor` has zero gradient and $w_x = s_x - x_0$ has derivative 1). The practical problem is different: in flat-texture regions the image differences are ≈ 0, so the photometric loss gives ≈ 0 gradient to the flow there (the aperture problem), and the gradient only "sees" one pixel of context → you need a smoothness loss / census loss / multi-scale (coarse-to-fine) training.
- *"Forward warping (splatting) vs backward warping?"* -- backward warp looks up one source position per target pixel (no holes, differentiable); forward splatting produces holes and many-to-one conflicts, requiring softmax splatting / a z-buffer.
- *"How would you use this in a video world model?"* -- as a temporal-consistency metric (warp frame t+1 to frame t and compute a masked error; see Chapter 16); as conditioning (flow / motion tokens); or warp in latent space as an initialization for the AR prediction.
- *"Make it run on 4K video in real time?"* -- use the CUDA kernel of `grid_sample`, half precision, tiling; this implementation's 4 gathers are memory-bound.
</details>
'''),
    md(r'''
---
## Mock 8 · Practical engineering (pointer)

The seven mocks above are **algorithm / tensor-code** interviews. Many interviews also include a **practical engineering** round: you get a small, realistic task (clean up a data pipeline, speed up a training loop, make an evaluation script reproducible, or fix a flaky experiment) and are judged on how you work, not on a single clever function.

Use **Chapters 25–27** as your Mock 8 material. Run them the same way as the mocks: read the prompt, write your clarifying questions, keep a 50-minute timer, narrate out loud, and score yourself with the rubric below. For this round, pay extra attention to the *Testing* and *Communication* rows: say how you would verify the change, and what you would measure before and after.
'''),
    md(r'''
---
## Self-assessment Rubric (score each problem when done, 1–4)

| Dimension | 1 point | 4 points |
|---|---|---|
| Clarifying & structured thinking | Starts coding immediately | Restates the problem, confirms shapes / modes / constraints, then explains the approach |
| Correct, readable code | Bugs / confusing variable names | Correct first time, small clear functions, shape comments |
| Tensor ops & ML concepts | Papers over it with loops or APIs | Correct reduction axes, broadcasting, keepdim; knows PyTorch conventions |
| Shapes / edge cases / numerics | Not mentioned | Proactively raises batch=1, fully masked rows, overflow, eps, dtype |
| Testing | No tests | Hand-computed small example + comparison with a reference + property tests |
| Communication | Long silences | Keeps narrating; says what you are thinking when stuck |
| Responding to changing constraints | Starts over / panics | First states what changed, then makes a small change + a new test |

**Total score ≥ 22/28** means you can go in with reasonable confidence. For any problem below this score, redo it the next day.

### "Help phrases" for when you are stuck (don't go silent!)
- "I'm deciding between X and Y; X is simpler but Y handles the edge case of …. I'll start with X."
- "Let me write the shapes down first: q is (B, H, T, Dh), so q @ kᵀ is (B, H, T, T)."
- "I think my mask is off by one — let me test on a T=3 example to check."
- "Would it be OK if I use `torch.cdist` here to save time and come back to it if needed?"
'''),
]
