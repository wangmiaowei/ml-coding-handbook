from build import md, code, ex

CELLS = [
    md(r'''
# 10 · Attention & Transformer (implemented from scratch)

> Transformer + attention is the backbone of modern language models and of autoregressive / diffusion video generation (world models).
> The most common interview form: **"Implement multi-head attention from scratch, then add a causal mask / KV cache / make it memory-efficient."**

## Learning goals
- Hand-write scaled dot-product attention and be able to explain clearly **why we divide by $\sqrt{d}$** (variance argument + experiment)
- All kinds of masks: causal, key padding (generated from lengths), combined masks, and the **fully-masked row → NaN** problem and its fix
- Multi-head attention: the reshape/transpose $(B,T,D)\to(B,H,T,D_h)$, fused QKV, and matching `nn.MultiheadAttention`
- Cross-attention, GQA/MQA, KV cache (step-by-step decoding == full causal forward)
- RoPE (rotate-half) + a relative-position property test; sinusoidal PE
- Pre-norm Transformer block + tiny causal LM (tied embeddings)
- **Online softmax / FlashAttention-style blocked attention** (the numerical-reasoning highlight)
- The **block-causal (frame-causal) mask** for video world models + sliding window
- Attention backward (softmax Jacobian), matching autograd in float64

## Estimated time
About 3–3.5 hours (first pass); for review, doing only the exercises takes about 75 minutes.

**Convention**: in a bool mask, `True = allowed to attend` (consistent with `F.scaled_dot_product_attention`; **opposite to `nn.MultiheadAttention`**, where `True = masked out`).
'''),
    code(r'''
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Scaled dot-product attention

**Notation.** Rows are tokens (row-vector convention). $Q\in\mathbb{R}^{T_q\times d}$ holds one query $q_i\in\mathbb R^{d}$ per row, $K\in\mathbb{R}^{T_k\times d}$ one key $k_j$ per row, $V\in\mathbb{R}^{T_k\times d_v}$ one value $v_j$ per row. Queries and keys must share the dimension $d$; values may have a different $d_v$. Any leading batch/head dims "$\dots$" are carried along unchanged.

$$S=\frac{QK^\top}{\sqrt{d}}\in\mathbb R^{T_q\times T_k},\qquad P=\mathrm{softmax}_{\text{row}}(S),\quad P_{ij}=\frac{e^{S_{ij}}}{\sum_{j'}e^{S_{ij'}}},\qquad O=PV\in\mathbb R^{T_q\times d_v}.$$

Softmax normalizes along the **last dim (the key dim)**, so every row of $P$ is a probability distribution over keys: $P_{ij}\ge0$, $\sum_j P_{ij}=1$.

### Attention as a soft dictionary lookup
A hash map with keys $k_j$ and values $v_j$ answers a query $q$ by returning the single $v_j$ whose key matches. Attention replaces "matches" by a similarity score $s_j = q\cdot k_j/\sqrt d$ and "returns the one value" by a **convex combination**
$$o = \sum_j p_j v_j,\qquad p=\mathrm{softmax}(s).$$
1. Because $p$ is a probability vector, $o$ lies in the convex hull of the values: attention can only *mix* values, never extrapolate beyond them.
2. As the scores are multiplied by a growing factor, $\mathrm{softmax}$ tends to a one-hot vector on $\arg\max_j s_j$ (assuming a unique maximum), and $o$ tends to the single best-matching value: the hard lookup is the zero-temperature limit.
3. Unlike the hard lookup, the soft one is differentiable in $q$, $k_j$ and $v_j$, which is what makes it trainable.

### Why divide by $\sqrt{d}$? (variance argument, derived)
**Assumption** (a model of initialization, not a fact about trained networks): the $2d$ entries $q_1,\dots,q_d,k_1,\dots,k_d$ are mutually independent, each with mean 0 and variance 1.

1. Each term has mean zero: $E[q_ik_i]=E[q_i]E[k_i]=0$ (independence), so $E[q\cdot k]=0$.
2. Each term has variance one: $\mathrm{Var}(q_ik_i)=E[q_i^2k_i^2]-(E[q_ik_i])^2=E[q_i^2]\,E[k_i^2]-0=1\cdot1=1$.
3. Different terms are uncorrelated: for $i\ne l$, $\mathrm{Cov}(q_ik_i,q_lk_l)=E[q_ik_iq_lk_l]-0=E[q_i]E[k_i]E[q_l]E[k_l]=0$.
4. The variance of a sum of uncorrelated terms is the sum of the variances:
$$\mathrm{Var}(q\cdot k)=\sum_{i=1}^d\mathrm{Var}(q_ik_i)=d,\qquad \mathrm{Var}\!\Big(\frac{q\cdot k}{\sqrt d}\Big)=\frac{d}{(\sqrt d)^2}=1.$$

So unscaled logits have standard deviation $\sqrt d$ (e.g. 32 for $d=1024$), while scaled logits have standard deviation 1 for **every** $d$.

### Consequence: softmax saturation kills the gradient
The softmax Jacobian (derived in Section 11) is $\frac{\partial p_i}{\partial s_j}=p_i(\delta_{ij}-p_j)$. If one logit exceeds all others by a margin $\Delta$, then $p_{\max}\ge \frac{1}{1+(T_k-1)e^{-\Delta}}\to1$ and every other $p_j\to 0$. Then every Jacobian entry is a product containing either $p_j\approx0$ or $(1-p_{\max})\approx0$, so $\partial p/\partial s\to 0$: the gradient reaching $q$ and $k$ vanishes (**saturation**). With logit spread $\sim\sqrt d$, the typical gap between the largest logits grows like $\sqrt d$, so large heads saturate at initialization unless you scale. Dividing by $\sqrt d$ keeps the spread $O(1)$, independent of $d$. The experiment below measures both effects: $\mathrm{Var}(q\cdot k)\approx d$ and the mean of the largest attention probability.
'''),
    code(r'''
# Experiment: variance grows linearly with d; after scaling ≈ 1; without scaling softmax saturates
for d in [16, 64, 256, 1024]:
    q = torch.randn(4096, d)
    k = torch.randn(4096, d)
    dots = (q * k).sum(-1)
    s = torch.randn(256, 64, d) @ torch.randn(256, d, 64)       # (256, 64, 64) logits
    p_raw = s.softmax(-1).amax(-1).mean()
    p_scaled = (s / math.sqrt(d)).softmax(-1).amax(-1).mean()
    print(f"d={d:5d}  Var(q·k)={dots.var():8.1f}  Var(q·k/√d)={(dots / math.sqrt(d)).var():.3f}  "
          f"mean max-prob raw={p_raw:.3f} scaled={p_scaled:.3f}")
'''),
    md(r'''
### Exercise 1 — `scaled_dot_product_attention`
Write the most naive version first (the mask uses `masked_fill(~mask, -inf)`); Section 2 then handles fully-masked rows.
'''),
    ex(r'''
def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q: (..., Tq, d), k: (..., Tk, d), v: (..., Tk, dv)
    mask: optional bool tensor broadcastable to (..., Tq, Tk); True = allowed to attend.
    Returns (out, attn): out (..., Tq, dv), attn (..., Tq, Tk) (rows sum to 1).
    Scale by 1/sqrt(d) where d = q.shape[-1].
    """
    # TODO
    raise NotImplementedError
''', r'''
def scaled_dot_product_attention(q, k, v, mask=None):
    """
    q: (..., Tq, d), k: (..., Tk, d), v: (..., Tk, dv)
    mask: optional bool tensor broadcastable to (..., Tq, Tk); True = allowed to attend.
    Returns (out, attn): out (..., Tq, dv), attn (..., Tq, Tk) (rows sum to 1).
    Scale by 1/sqrt(d) where d = q.shape[-1].
    """
    d = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)          # (..., Tq, Tk)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = scores.softmax(dim=-1)
    return attn @ v, attn
'''),
    code(r'''
# tests
q = torch.randn(2, 3, 5, 8, dtype=torch.float64)
k = torch.randn(2, 3, 7, 8, dtype=torch.float64)
v = torch.randn(2, 3, 7, 4, dtype=torch.float64)
out, attn = scaled_dot_product_attention(q, k, v)
assert out.shape == (2, 3, 5, 4) and attn.shape == (2, 3, 5, 7)
assert is_close(attn.sum(-1), torch.ones(2, 3, 5, dtype=torch.float64))
ref = F.scaled_dot_product_attention(q, k, v)
assert is_close(out, ref, atol=1e-10)
# tiny hand example: identical keys -> uniform attention -> mean of v
q1 = torch.ones(1, 2); k1 = torch.ones(3, 2); v1 = torch.tensor([[1.], [2.], [6.]])
o1, a1 = scaled_dot_product_attention(q1, k1, v1)
assert is_close(a1, torch.full((1, 3), 1 / 3)) and is_close(o1, torch.tensor([[3.]]))
print("✅ scaled_dot_product_attention")
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. Masks: causal / key padding / combined / fully-masked rows

- **Causal mask** $(T,T)$: query $i$ can only see keys $j\le i$ → lower triangle `tril`.
- **Key padding mask**: sequences in a batch have different lengths, `lengths=(B,)`, valid positions are `arange(T) < lengths[:,None]` → $(B,T)$.
  Broadcasting to scores $(B,H,T_q,T_k)$ needs `[:, None, None, :]`.
- **Combining**: logical AND `&`. causal $(T,T)$ & padding $(B,1,1,T)$ → $(B,1,T,T)$.

### What masking means, precisely
Let $M\in\{0,1\}^{T_q\times T_k}$ be the bool mask ($M_{ij}=1$: query $i$ may attend key $j$) and $A_i=\{j: M_{ij}=1\}$ the allowed set of row $i$. **Masked attention is defined as the softmax restricted to $A_i$**:
$$P_{ij}=\begin{cases}\dfrac{e^{S_{ij}}}{\sum_{j'\in A_i}e^{S_{ij'}}} & j\in A_i\\[4pt] 0 & j\notin A_i\end{cases}$$
Setting $S_{ij}=-\infty$ for $j\notin A_i$ and taking an ordinary softmax implements exactly this, because $e^{-\infty}=0$ removes those terms from both numerator and denominator. An equivalent view is an **additive mask** $S+B$ with $B_{ij}\in\{0,-\infty\}$; a float mask is always added, a bool mask is converted to this form.

### ⚠️ Fully-masked rows → NaN
If $A_i=\varnothing$ (e.g. a padding query row combined with query-side padding, or a misconfigured sliding window), the definition above has an empty denominator. In floating point, softmax first subtracts the row max $m=\max_j S_{ij}=-\infty$, and $S_{ij}-m=(-\infty)-(-\infty)=\text{NaN}$; without max-subtraction you would get $e^{-\infty}/\sum e^{-\infty}=0/0=\text{NaN}$. Either way the row is NaN, and the NaN spreads: in the next layer that token's key/value enters every other row's weighted sum ($0\cdot\text{NaN}=\text{NaN}$, so even zero attention weight does not protect you), LayerNorm mixes all features of a token, and once any loss term is NaN the mean loss and **every parameter gradient** are NaN.

Comparison of fixes:
| Approach | Result |
|---|---|
| Use `-inf` | Fully-masked rows become NaN ❌ |
| Use `finfo.min` / `-1e9` instead of `-inf` | No NaN, but fully-masked rows become a **uniform distribution**, peeking at padding (a silent error); in fp16 `-1e9` also overflows |
| **safe softmax**: fill the scores of fully-masked rows with 0 before softmax, then zero out the masked positions after softmax | Fully-masked rows output 0, and forward/backward are both finite ✅ |

Note: if you only apply `nan_to_num` **after** softmax, the forward is fine but the **backward is still NaN**: softmax's backward is $ds_j=p_j\big(dp_j-\sum_l p_l\,dp_l\big)$ (Section 11), it uses the saved output $p$, which is NaN in that row, and $\text{NaN}\cdot0=\text{NaN}$ even when the incoming $dp$ is zero.

**Why the safe softmax is correct and finite** (three short facts):
1. Rows with $A_i\neq\varnothing$ are untouched by the "fill with 0" step, so they get exactly the restricted softmax above.
2. An empty row is replaced by an all-zero score row, whose softmax is the finite uniform vector $1/T_k$; the final `masked_fill(~mask, 0)` sets it to 0, so the output row $O_i=\sum_j 0\cdot v_j=0$.
3. Backward: `masked_fill` passes zero gradient to filled positions, and softmax's backward only involves the finite saved $p$, so every gradient is finite (the empty row receives exactly zero gradient).
'''),
    ex(r'''
def causal_mask(T, device=None):
    """Return bool (T, T), True = allowed to attend (j <= i)."""
    # TODO
    raise NotImplementedError


def key_padding_mask(lengths, T):
    """
    lengths: (B,) long, each in [0, T].
    Return bool (B, T), True = real token (position < length), False = padding.
    """
    # TODO
    raise NotImplementedError


def combine_masks(lengths, T, causal=True):
    """
    Build an attention mask of shape (B, 1, T, T) (broadcastable over heads), True = allowed.
    Key j is allowed for query i iff j is a real token and (not causal or j <= i).
    """
    # TODO
    raise NotImplementedError
''', r'''
def causal_mask(T, device=None):
    """Return bool (T, T), True = allowed to attend (j <= i)."""
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def key_padding_mask(lengths, T):
    """
    lengths: (B,) long, each in [0, T].
    Return bool (B, T), True = real token (position < length), False = padding.
    """
    return torch.arange(T, device=lengths.device)[None, :] < lengths[:, None]


def combine_masks(lengths, T, causal=True):
    """
    Build an attention mask of shape (B, 1, T, T) (broadcastable over heads), True = allowed.
    Key j is allowed for query i iff j is a real token and (not causal or j <= i).
    """
    m = key_padding_mask(lengths, T)[:, None, None, :]        # (B,1,1,T): key axis
    if causal:
        m = m & causal_mask(T, device=lengths.device)        # (T,T) broadcasts -> (B,1,T,T)
    return m
'''),
    code(r'''
# tests
m = causal_mask(4)
assert m.shape == (4, 4) and m.dtype == torch.bool and m[0, 1] == False and m[3, 0] == True
assert m.sum() == 10
kp = key_padding_mask(torch.tensor([2, 4, 0]), 4)
assert same_values(kp, [[True, True, False, False], [True] * 4, [False] * 4])
cm = combine_masks(torch.tensor([2, 4]), 4)
assert cm.shape == (2, 1, 4, 4)
assert same_values(cm[0, 0, 3], [True, True, False, False])     # query 3 of seq 0: only keys 0,1
assert same_values(cm[1, 0, 1], [True, True, False, False])     # causal
assert same_values(combine_masks(torch.tensor([3]), 4, causal=False)[0, 0, 0], [True, True, True, False])
print("✅ masks")
'''),
    code(r'''
# Demo: fully-masked row -> NaN
q = torch.randn(1, 3, 4); k = torch.randn(1, 3, 4); v = torch.randn(1, 3, 4)
bad = torch.tensor([[[True, False, False], [False, False, False], [True, True, True]]])  # row 1 fully masked
out, attn = scaled_dot_product_attention(q, k, v, bad)
print("row with no allowed key:", attn[0, 1], "-> output", out[0, 1])
print("F.scaled_dot_product_attention (this torch version):", F.scaled_dot_product_attention(q, k, v, attn_mask=bad)[0, 1])
'''),
    md(r'''
### Exercise 2 — `masked_softmax` (safe) + `attention`
'''),
    ex(r'''
def masked_softmax(scores, mask=None, dim=-1):
    """
    scores: float tensor; mask: bool broadcastable to scores, True = allowed.
    Softmax over `dim` restricted to allowed entries. Rows with NO allowed entry
    must return all zeros (not NaN), and gradients must be finite.
    """
    # TODO
    raise NotImplementedError


def attention(q, k, v, mask=None):
    """Same contract as scaled_dot_product_attention but uses masked_softmax.
    Returns (out (..., Tq, dv), attn (..., Tq, Tk))."""
    # TODO
    raise NotImplementedError
''', r'''
def masked_softmax(scores, mask=None, dim=-1):
    """
    scores: float tensor; mask: bool broadcastable to scores, True = allowed.
    Softmax over `dim` restricted to allowed entries. Rows with NO allowed entry
    must return all zeros (not NaN), and gradients must be finite.
    """
    if mask is None:
        return scores.softmax(dim)
    mask = mask.expand_as(scores)
    scores = scores.masked_fill(~mask, float("-inf"))
    empty = ~mask.any(dim=dim, keepdim=True)                  # rows with nothing allowed
    scores = scores.masked_fill(empty, 0.0)                   # avoid softmax(all -inf) = NaN
    return scores.softmax(dim).masked_fill(~mask, 0.0)


def attention(q, k, v, mask=None):
    """Same contract as scaled_dot_product_attention but uses masked_softmax.
    Returns (out (..., Tq, dv), attn (..., Tq, Tk))."""
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    attn = masked_softmax(scores, mask, dim=-1)
    return attn @ v, attn
'''),
    code(r'''
# tests
s = torch.randn(1, 3, 3, dtype=torch.float64, requires_grad=True)
p = masked_softmax(s, bad)
assert torch.isfinite(p).all()
assert is_close(p[0, 1], torch.zeros(3, dtype=torch.float64))
assert is_close(p[0, 0], torch.tensor([1., 0., 0.], dtype=torch.float64))
assert is_close(p[0, 2], s[0, 2].softmax(-1))
p.pow(2).sum().backward()
assert torch.isfinite(s.grad).all(), "gradient must be finite"
# compare with PyTorch on a batch where every row has >=1 allowed key
B, H, T, d = 2, 3, 6, 8
q, k, v = (torch.randn(B, H, T, d, dtype=torch.float64) for _ in range(3))
mask = combine_masks(torch.tensor([6, 4]), T)                # causal & padding, every row has key 0
out, _ = attention(q, k, v, mask)
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
assert is_close(out, ref, atol=1e-10)
ref_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
assert is_close(attention(q, k, v, causal_mask(T))[0], ref_causal, atol=1e-10)
print("✅ masked_softmax / attention (matches F.scaled_dot_product_attention)")
'''),
    md(r'''
### ⚠️ Common pitfalls (masks)
- **Reversed mask semantics**: for `F.scaled_dot_product_attention` a bool `True = attend`; for `nn.MultiheadAttention`'s `attn_mask`/`key_padding_mask` a bool `True = not allowed to see`. State your convention first in an interview.
- Wrong broadcast dim for the padding mask: $(B,T)$ must become $(B,1,1,T)$ (it masks the **key** dim), not $(B,1,T,1)$.
- Query-side padding rows usually need no mask (their outputs are simply ignored in the loss); if you mask both query rows and key rows, fully-masked rows appear → NaN.
- `-1e9` overflows to `-inf` in fp16 (fp16 max ≈ 65504); use `torch.finfo(dtype).min` or `-inf` + safe softmax.
- Do not mix additive masks (float, 0 / -inf) with bool masks; a float mask is **added to** the scores.

### 🗣️ How to say it in the interview (English narration)
> "I'll use the convention that True means *allowed to attend*. The padding mask has shape (B, T) over keys, so I unsqueeze it to (B, 1, 1, T) to broadcast over heads and queries, and AND it with the (T, T) lower-triangular causal mask. One edge case: if a row has no allowed keys, softmax of all minus-infinity is 0/0, which is NaN, so I fill those rows with zeros before the softmax and zero the masked entries after, which keeps both forward and backward finite."
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. Multi-head attention

**Notation.** $B$ batch size, $T$ sequence length, $D$ model width, $H$ heads, $D_h=D/H$ head width (so $D=H\cdot D_h$ must divide exactly). Per head $h$ there are projections $W_Q^{(h)},W_K^{(h)},W_V^{(h)}\in\mathbb R^{D\times D_h}$ and an output projection $W_O\in\mathbb R^{D\times D}$:
$$\mathrm{head}_h=\mathrm{Attn}\big(XW_Q^{(h)},XW_K^{(h)},XW_V^{(h)}\big)\in\mathbb R^{T\times D_h},\qquad \mathrm{MHA}(X)=[\mathrm{head}_1,\dots,\mathrm{head}_H]\,W_O.$$
Stacking the $H$ matrices $W_Q^{(h)}$ side by side gives one $D\times D$ matrix $W_Q$, so all heads' queries come from **one** linear layer whose output columns $hD_h,\dots,(h+1)D_h-1$ belong to head $h$. The reshape below is nothing more than "cut the last dim into $H$ consecutive blocks of $D_h$".

Shape flow, one step per line:
```
x                         (B, T, D)
qkv = Linear(D, 3D)(x)    (B, T, 3D)      columns ordered [q | k | v]
q, k, v = chunk(3, -1)    3 x (B, T, D)
.view(B, T, H, Dh)        (B, T, H, Dh)   last dim cut into H blocks of Dh: q[b,t,h,:] = q[b,t,h*Dh:(h+1)*Dh]
.transpose(1, 2)          (B, H, T, Dh)   heads become a batch dim
scores = q @ k^T / sqrt(Dh) (B, H, T, T)
attn = softmax(scores)    (B, H, T, T)
out = attn @ v            (B, H, T, Dh)
.transpose(1, 2)          (B, T, H, Dh)   non-contiguous
.reshape(B, T, D)         (B, T, D)       concatenate heads along features
out_proj = Linear(D, D)   (B, T, D)
```
- After `transpose` the tensor is **non-contiguous** (its strides no longer match a row-major layout), so merging needs `.reshape` (or `.contiguous().view`).
- **Why the scale is $1/\sqrt{D_h}$, not $1/\sqrt D$**: each head's dot product sums over $D_h$ terms, so the Section 1 variance argument gives $\mathrm{Var}=D_h$.
- **fused QKV**: one `Linear(D, 3D)` computes the same numbers as three `Linear(D, D)` (stack the weights row-wise), but as one larger GEMM it launches one kernel and reads $x$ once. `nn.MultiheadAttention.in_proj_weight` is exactly $(3D, D)$, stacked in q,k,v order.
- Common bug: directly `x.view(B, H, T, Dh)` — the shape is right but the **semantics are wrong**. `view` reinterprets memory in row-major order, so `x.view(B,H,T,Dh)[b,h,t]` is the $(hT+t)$-th consecutive chunk of length $D_h$ among the $T\cdot D$ numbers of sample $b$. Worked case ($T=3$, $D=8$, $H=4$, $D_h=2$): element `[b,1,0]` is chunk 3 = token 0, features 6:8 (the correct head-1 slice is token 0, features 2:4), and element `[b,1,1]` is chunk 4 = token 1, features 0:2. So the wrong "head 1" mixes slices of different heads, and the head axis no longer separates feature blocks. The test below checks this.
- **Cost** (forward, a multiply-add counted as 2 FLOPs): projections $2\cdot T\cdot D\cdot 3D+2\cdot T\cdot D\cdot D=8TD^2$; scores $H\cdot 2T^2D_h=2T^2D$; $PV$ another $2T^2D$. Memory for the scores: $B\cdot H\cdot T^2$ numbers.
'''),
    ex(r'''
def split_heads(x, n_heads):
    """(B, T, D) -> (B, H, T, Dh) with Dh = D // H. Assert D % H == 0."""
    # TODO
    raise NotImplementedError


def merge_heads(x):
    """(B, H, T, Dh) -> (B, T, H*Dh). Inverse of split_heads."""
    # TODO
    raise NotImplementedError
''', r'''
def split_heads(x, n_heads):
    """(B, T, D) -> (B, H, T, Dh) with Dh = D // H. Assert D % H == 0."""
    B, T, D = x.shape
    assert D % n_heads == 0, f"D={D} not divisible by H={n_heads}"
    return x.view(B, T, n_heads, D // n_heads).transpose(1, 2)


def merge_heads(x):
    """(B, H, T, Dh) -> (B, T, H*Dh). Inverse of split_heads."""
    B, H, T, Dh = x.shape
    return x.transpose(1, 2).reshape(B, T, H * Dh)
'''),
    code(r'''
# tests
x = torch.arange(2 * 3 * 8.).view(2, 3, 8)
h = split_heads(x, 4)
assert h.shape == (2, 4, 3, 2)
assert same_values(h[0, 1, 2], x[0, 2, 2:4])          # head 1 of token 2 = features 2:4
assert same_values(merge_heads(h), x)
wrong = x.view(2, 4, 3, 2)                             # the classic bug: same shape, wrong content
assert not same_values(wrong, h)
try:
    split_heads(x, 3); raise RuntimeError("should have asserted")
except AssertionError:
    pass
print("✅ split_heads / merge_heads")
'''),
    ex(r'''
class MultiHeadAttention(nn.Module):
    """
    Self-attention with a fused QKV projection.
      self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)   # rows ordered [q; k; v]
      self.out_proj = nn.Linear(d_model, d_model, bias=bias)
      self.n_heads = n_heads
    forward(x (B,T,D), mask=None) -> (B,T,D); mask bool broadcastable to (B,H,T,T), True = allowed.
    Use split_heads / merge_heads / attention from above.
    """
    def __init__(self, d_model, n_heads, bias=True):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, mask=None):
        # TODO
        raise NotImplementedError
''', r'''
class MultiHeadAttention(nn.Module):
    """
    Self-attention with a fused QKV projection.
      self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)   # rows ordered [q; k; v]
      self.out_proj = nn.Linear(d_model, d_model, bias=bias)
      self.n_heads = n_heads
    forward(x (B,T,D), mask=None) -> (B,T,D); mask bool broadcastable to (B,H,T,T), True = allowed.
    Use split_heads / merge_heads / attention from above.
    """
    def __init__(self, d_model, n_heads, bias=True):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

    def forward(self, x, mask=None):
        q, k, v = self.qkv(x).chunk(3, dim=-1)                # each (B,T,D)
        q, k, v = (split_heads(t, self.n_heads) for t in (q, k, v))
        out, _ = attention(q, k, v, mask)                     # (B,H,T,Dh)
        return self.out_proj(merge_heads(out))
'''),
    code(r'''
# tests: compare with nn.MultiheadAttention by copying weights
torch.manual_seed(1)
B, T, D, H = 3, 7, 16, 4
ours = MultiHeadAttention(D, H).double()
ref = nn.MultiheadAttention(D, H, batch_first=True).double().eval()
with torch.no_grad():
    ours.qkv.weight.copy_(ref.in_proj_weight)                # (3D, D)
    ours.qkv.bias.copy_(ref.in_proj_bias)
    ours.out_proj.weight.copy_(ref.out_proj.weight)
    ours.out_proj.bias.copy_(ref.out_proj.bias)
x = torch.randn(B, T, D, dtype=torch.float64)
assert is_close(ours(x), ref(x, x, x, need_weights=False)[0], atol=1e-10)
# causal: nn.MHA uses True = NOT allowed -> pass ~mask
cm = causal_mask(T)
assert is_close(ours(x, cm), ref(x, x, x, attn_mask=~cm, need_weights=False)[0], atol=1e-10)
# key padding
lengths = torch.tensor([7, 3, 5])
kp = key_padding_mask(lengths, T)
y_ours = ours(x, kp[:, None, None, :])
y_ref = ref(x, x, x, key_padding_mask=~kp, need_weights=False)[0]
assert is_close(y_ours, y_ref, atol=1e-10)
print("✅ MultiHeadAttention matches nn.MultiheadAttention (no mask / causal / key padding)")
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Cross-attention ($T_q\neq T_k$)

The query comes from one sequence (e.g. video tokens, $(B,T_q,D)$), and key/value come from **another** sequence (e.g. text / action embeddings, $(B,T_k,D_{kv})$).
The scores have shape $(B,H,T_q,T_k)$ and **no causal mask is needed** (usually only a padding mask for the context).
In diffusion / world models, conditioning (text, actions) is often injected via cross-attention.
'''),
    ex(r'''
class CrossAttention(nn.Module):
    """
      self.q_proj  = nn.Linear(d_model, d_model)
      self.kv_proj = nn.Linear(d_kv, 2 * d_model)     # rows ordered [k; v]
      self.out_proj = nn.Linear(d_model, d_model)
    forward(x (B,Tq,D), context (B,Tk,Dkv), context_mask=None) -> (B,Tq,D)
    context_mask: optional bool (B, Tk), True = real context token.
    """
    def __init__(self, d_model, d_kv, n_heads):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, context, context_mask=None):
        # TODO
        raise NotImplementedError
''', r'''
class CrossAttention(nn.Module):
    """
      self.q_proj  = nn.Linear(d_model, d_model)
      self.kv_proj = nn.Linear(d_kv, 2 * d_model)     # rows ordered [k; v]
      self.out_proj = nn.Linear(d_model, d_model)
    forward(x (B,Tq,D), context (B,Tk,Dkv), context_mask=None) -> (B,Tq,D)
    context_mask: optional bool (B, Tk), True = real context token.
    """
    def __init__(self, d_model, d_kv, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_kv, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, context, context_mask=None):
        q = split_heads(self.q_proj(x), self.n_heads)                     # (B,H,Tq,Dh)
        k, v = self.kv_proj(context).chunk(2, dim=-1)
        k, v = split_heads(k, self.n_heads), split_heads(v, self.n_heads)  # (B,H,Tk,Dh)
        mask = None if context_mask is None else context_mask[:, None, None, :]
        out, _ = attention(q, k, v, mask)                                 # (B,H,Tq,Dh)
        return self.out_proj(merge_heads(out))
'''),
    code(r'''
# tests: different Tq / Tk / Dkv; compare with nn.MultiheadAttention(kdim, vdim)
torch.manual_seed(2)
B, Tq, Tk, D, Dkv, H = 2, 5, 9, 16, 12, 4
ca = CrossAttention(D, Dkv, H).double()
ref = nn.MultiheadAttention(D, H, kdim=Dkv, vdim=Dkv, batch_first=True).double().eval()
with torch.no_grad():
    ca.q_proj.weight.copy_(ref.q_proj_weight)
    ca.kv_proj.weight.copy_(torch.cat([ref.k_proj_weight, ref.v_proj_weight], 0))
    ca.q_proj.bias.copy_(ref.in_proj_bias[:D])
    ca.kv_proj.bias.copy_(ref.in_proj_bias[D:])
    ca.out_proj.weight.copy_(ref.out_proj.weight); ca.out_proj.bias.copy_(ref.out_proj.bias)
x = torch.randn(B, Tq, D, dtype=torch.float64)
ctx = torch.randn(B, Tk, Dkv, dtype=torch.float64)
y = ca(x, ctx)
assert y.shape == (B, Tq, D)
assert is_close(y, ref(x, ctx, ctx, need_weights=False)[0], atol=1e-10)
cmask = key_padding_mask(torch.tensor([9, 4]), Tk)
assert is_close(ca(x, ctx, cmask), ref(x, ctx, ctx, key_padding_mask=~cmask, need_weights=False)[0], atol=1e-10)
print("✅ CrossAttention")
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. Grouped-query attention (GQA) / Multi-query attention (MQA)

- MHA: $H_q = H_{kv}$; MQA: $H_{kv}=1$; GQA: $1<H_{kv}<H_q$, every $g=H_q/H_{kv}$ query heads share one set of K/V.
- Motivation: **KV cache size** $\propto H_{kv}$. When decoding one token, each layer reads its whole cache, $2\cdot B\cdot H_{kv}\cdot T\cdot D_h$ numbers, but does only about $2\cdot 2\cdot B\cdot H_q\cdot T\cdot D_h$ FLOPs with them (scores and $PV$), i.e. $2g$ FLOPs per number read (about $g$ FLOPs per byte in bf16), far below what a GPU can sustain per byte of memory traffic. So decoding attention is memory-bandwidth bound, and its time is proportional to the bytes of KV read: GQA cuts both cache memory and decode-attention time by the factor $g=H_q/H_{kv}$ (chapter 14 derives this roofline argument in detail).
- Implementation: `k.repeat_interleave(g, dim=1)`: kv head $j$ is copied to query heads $jg,\dots,jg+g-1$, i.e. query head $h$ uses kv head $\lfloor h/g\rfloor$.
  Note it is `repeat_interleave` (`[k0,k0,k1,k1]`), **not** `repeat` (`[k0,k1,k0,k1]`) — it must match the weight-layout convention.
- An efficient implementation does not actually copy (use `expand` / reshape to $(B,H_{kv},g,T,D_h)$); here we spell out the semantics first.
'''),
    ex(r'''
def gqa_attention(q, k, v, mask=None):
    """
    q: (B, Hq, Tq, Dh); k, v: (B, Hkv, Tk, Dh) with Hq % Hkv == 0.
    Query head h uses kv head h // (Hq // Hkv).
    mask: bool broadcastable to (B, Hq, Tq, Tk), True = allowed.
    Returns out (B, Hq, Tq, Dh).
    """
    # TODO
    raise NotImplementedError
''', r'''
def gqa_attention(q, k, v, mask=None):
    """
    q: (B, Hq, Tq, Dh); k, v: (B, Hkv, Tk, Dh) with Hq % Hkv == 0.
    Query head h uses kv head h // (Hq // Hkv).
    mask: bool broadcastable to (B, Hq, Tq, Tk), True = allowed.
    Returns out (B, Hq, Tq, Dh).
    """
    Hq, Hkv = q.shape[1], k.shape[1]
    assert Hq % Hkv == 0
    g = Hq // Hkv
    k = k.repeat_interleave(g, dim=1)
    v = v.repeat_interleave(g, dim=1)
    return attention(q, k, v, mask)[0]
'''),
    code(r'''
# tests
torch.manual_seed(3)
B, Hq, Hkv, T, Dh = 2, 8, 2, 6, 4
q = torch.randn(B, Hq, T, Dh, dtype=torch.float64)
k = torch.randn(B, Hkv, T, Dh, dtype=torch.float64)
v = torch.randn(B, Hkv, T, Dh, dtype=torch.float64)
out = gqa_attention(q, k, v, causal_mask(T))
assert out.shape == (B, Hq, T, Dh)
# head 5 uses kv head 5 // 4 = 1
o5 = attention(q[:, 5], k[:, 1], v[:, 1], causal_mask(T))[0]
assert is_close(out[:, 5], o5)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
assert is_close(out, ref, atol=1e-10)
# MQA (Hkv = 1) and MHA (Hkv = Hq) special cases
assert is_close(gqa_attention(q, k[:, :1], v[:, :1]), attention(q, k[:, :1].expand(-1, Hq, -1, -1), v[:, :1].expand(-1, Hq, -1, -1))[0])
kk, vv = torch.randn(B, Hq, T, Dh, dtype=torch.float64), torch.randn(B, Hq, T, Dh, dtype=torch.float64)
assert is_close(gqa_attention(q, kk, vv), attention(q, kk, vv)[0])
print("✅ gqa_attention")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. KV cache (incremental decoding)

When autoregressively generating the $t$-th token, the $K,V$ of earlier tokens do not change → cache them, and at each step compute only the $q,k,v$ of the **new token**.

### Why the cache is exact (causality argument)
**Setting.** A stack of $L$ causal layers. Write $h^{(\ell)}_j\in\mathbb R^D$ for the hidden state of position $j$ after layer $\ell$ ($h^{(0)}_j$ = embedding of token $x_j$ plus its position). In every layer, the only operation that mixes positions is attention with mask $j\le i$; everything else (LayerNorm, MLP, residual adds, projections) acts on each position separately.

**Claim.** For every layer $\ell$, $h^{(\ell)}_j$ is a function of $x_1,\dots,x_j$ only.

**Proof (induction on $\ell$).** For $\ell=0$ it holds by definition. Assume it for $\ell-1$. The key and value of position $j$ in layer $\ell$ are $k_j=\mathrm{LN}(h_j^{(\ell-1)})W_K$ and $v_j=\mathrm{LN}(h_j^{(\ell-1)})W_V$, hence functions of $x_{\le j}$. The attention output of query $i$ is $\sum_{j\le i}P_{ij}v_j$ with $P_{i\cdot}$ computed from $q_i$ and $k_1,\dots,k_i$, all functions of $x_{\le i}$; the per-position operations preserve this. $\square$

**Consequence.** Appending new tokens $x_{p+1},\dots$ cannot change any $k_j,v_j$ with $j\le p$ in any layer, so they can be stored once and reused. The new query at position $i>p$ needs exactly the keys/values $\{k_j,v_j\}_{j\le i}$ = cached ones ($j\le p$) plus the new ones, which is the same set the full causal forward uses, so the outputs are **identical** (up to floating-point summation order). The argument breaks for anything that lets the past see the future: bidirectional attention, normalization across the time axis, or a position encoding that depends on the total length.

### Cost
- Without a cache, step $t$ reruns the whole prefix of length $t$: per layer $O(tD^2)$ for projections/MLP plus $O(t^2D)$ for attention; summed over $t=1..T$ that is $O(T^2D^2+T^3D)$.
- With a cache, step $t$ processes one token: $O(D^2)$ for projections/MLP plus $O(tD)$ for attending to $t$ cached keys; total $O(TD^2+T^2D)$.
- Cache shape: per layer, K and V of shape $(B, H_{kv}, T_{\text{past}}, D_h)$. Memory $= 2\cdot L\cdot B\cdot H_{kv}\cdot T\cdot D_h\cdot\text{bytes per element}$ (the 2 is for K and V). Example: $L=32$, $B=1$, $H_{kv}=8$, $T=8192$, $D_h=128$, bf16 (2 bytes) gives $2\cdot32\cdot8\cdot8192\cdot128\cdot2\approx1.07\,$GB.
- **Chunked prefill**: when feeding $T_{new}>1$ tokens at once, a new query $i$ (global position $p+i$) can see keys $j\le p+i$ — the mask is a "bottom-right aligned" lower triangle of shape $(T_{new}, p+T_{new})$.
  (`F.scaled_dot_product_attention(is_causal=True)` is **top-left aligned**, so it cannot be used directly when $T_q\ne T_k$!)
- No mask is needed for single-token decoding (the cache contains only the past).
- With RoPE, the new token's position is $p+i$, not $i$.
'''),
    ex(r'''
class KVCache:
    """Holds k, v of shape (B, H, T_past, Dh); starts empty (None)."""
    def __init__(self):
        self.k = None
        self.v = None

    def __len__(self):
        """Number of cached positions (0 if empty)."""
        # TODO
        raise NotImplementedError

    def update(self, k_new, v_new):
        """Append (B, H, T_new, Dh) along the time dim; return the full (k, v)."""
        # TODO
        raise NotImplementedError


def mha_forward_with_cache(mha, x_new, cache):
    """
    mha: a MultiHeadAttention (uses mha.qkv, mha.out_proj, mha.n_heads).
    x_new: (B, T_new, D) = the next T_new tokens (T_new >= 1), cache: KVCache with p past positions.
    Returns (B, T_new, D) equal to the corresponding rows of the full causal forward.
    New query i (global position p+i) may attend keys j <= p+i.
    """
    # TODO
    raise NotImplementedError
''', r'''
class KVCache:
    """Holds k, v of shape (B, H, T_past, Dh); starts empty (None)."""
    def __init__(self):
        self.k = None
        self.v = None

    def __len__(self):
        """Number of cached positions (0 if empty)."""
        return 0 if self.k is None else self.k.shape[2]

    def update(self, k_new, v_new):
        """Append (B, H, T_new, Dh) along the time dim; return the full (k, v)."""
        if self.k is None:
            self.k, self.v = k_new, v_new
        else:
            self.k = torch.cat([self.k, k_new], dim=2)
            self.v = torch.cat([self.v, v_new], dim=2)
        return self.k, self.v


def mha_forward_with_cache(mha, x_new, cache):
    """
    mha: a MultiHeadAttention (uses mha.qkv, mha.out_proj, mha.n_heads).
    x_new: (B, T_new, D) = the next T_new tokens (T_new >= 1), cache: KVCache with p past positions.
    Returns (B, T_new, D) equal to the corresponding rows of the full causal forward.
    New query i (global position p+i) may attend keys j <= p+i.
    """
    p, T_new = len(cache), x_new.shape[1]
    q, k, v = mha.qkv(x_new).chunk(3, dim=-1)
    q, k, v = (split_heads(t, mha.n_heads) for t in (q, k, v))
    k_all, v_all = cache.update(k, v)                                 # (B,H,p+T_new,Dh)
    q_pos = p + torch.arange(T_new, device=x_new.device)
    k_pos = torch.arange(p + T_new, device=x_new.device)
    mask = k_pos[None, :] <= q_pos[:, None]                          # (T_new, p+T_new), bottom-right aligned
    out, _ = attention(q, k_all, v_all, mask)
    return mha.out_proj(merge_heads(out))
'''),
    code(r'''
# tests: token-by-token decoding == full causal forward; chunked prefill too
torch.manual_seed(4)
B, T, D, H = 2, 9, 16, 4
mha = MultiHeadAttention(D, H).double()
x = torch.randn(B, T, D, dtype=torch.float64)
full = mha(x, causal_mask(T))

cache = KVCache()
assert len(cache) == 0
steps = [mha_forward_with_cache(mha, x[:, t:t + 1], cache) for t in range(T)]
assert len(cache) == T and cache.k.shape == (B, H, T, D // H)
assert is_close(torch.cat(steps, 1), full, atol=1e-10)

cache = KVCache()
y_prefill = mha_forward_with_cache(mha, x[:, :4], cache)            # prefill 4 tokens at once
y_rest = [mha_forward_with_cache(mha, x[:, 4:6], cache)] + [mha_forward_with_cache(mha, x[:, t:t + 1], cache) for t in range(6, T)]
assert is_close(torch.cat([y_prefill] + y_rest, 1), full, atol=1e-10)
print("✅ KV cache: incremental == full causal forward (incl. chunked prefill)")
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. Positional encodings: RoPE and sinusoidal

### RoPE (rotary position embedding, rotate-half form)
**Notation.** $x\in\mathbb R^{D_h}$ is one head's query or key at integer position $m$; $D_h$ is even; $b$ is the base (10000). Split $x=[x_1,x_2]$ into halves $x_1,x_2\in\mathbb R^{D_h/2}$. For $i=0,\dots,D_h/2-1$ define the frequency $\theta_i=b^{-2i/D_h}$ (from $\theta_0=1$ down to nearly $1/b$). The $i$-th **pair** is $(x_{1,i},x_{2,i})=(x_i,\,x_{i+D_h/2})$.

**Definition.** RoPE rotates pair $i$ by the angle $m\theta_i$ with the $2\times2$ rotation matrix
$$\rho(\phi)=\begin{pmatrix}\cos\phi&-\sin\phi\\ \sin\phi&\cos\phi\end{pmatrix},\qquad \begin{pmatrix}x'_{1,i}\\ x'_{2,i}\end{pmatrix}=\rho(m\theta_i)\begin{pmatrix}x_{1,i}\\ x_{2,i}\end{pmatrix}=\begin{pmatrix}x_{1,i}\cos m\theta_i-x_{2,i}\sin m\theta_i\\ x_{2,i}\cos m\theta_i+x_{1,i}\sin m\theta_i\end{pmatrix}.$$
Collect all pairs into one block-diagonal orthogonal matrix $R_m\in\mathbb R^{D_h\times D_h}$ (after permuting coordinates so each pair is adjacent). Reading the right-hand side coordinate-wise gives the vectorized form used in code:
$$\mathrm{RoPE}(x, m) = R_m x = x\odot\cos(m\theta) + \mathrm{rotate\_half}(x)\odot\sin(m\theta),\qquad \mathrm{rotate\_half}([x_1,x_2]) = [-x_2, x_1],$$
where $\cos(m\theta)$ is `cat([angles, angles])` of length $D_h$ (the same angle for both members of a pair). Check: first half $x_1\cos-x_2\sin$, second half $x_2\cos+x_1\sin$, exactly the matrix above.

**Theorem (relative position).** $\langle R_m q,\,R_n k\rangle = q^\top R_{n-m}\,k$, so the attention score between a query at $m$ and a key at $n$ depends on the positions only through $n-m$.

**Proof.** Two facts about planar rotations:
1. $\rho(\alpha)^\top=\rho(-\alpha)$ (transpose flips the sign of the sine entries, and $\cos$ is even, $\sin$ is odd).
2. $\rho(\alpha)\rho(\beta)=\rho(\alpha+\beta)$ (multiply out and use $\cos(\alpha+\beta)=\cos\alpha\cos\beta-\sin\alpha\sin\beta$, $\sin(\alpha+\beta)=\sin\alpha\cos\beta+\cos\alpha\sin\beta$).

Hence per pair $\rho(m\theta_i)^\top\rho(n\theta_i)=\rho(-m\theta_i)\rho(n\theta_i)=\rho((n-m)\theta_i)$. Block-diagonal matrices multiply block by block, so $R_m^\top R_n=R_{n-m}$ and
$$\langle R_mq,R_nk\rangle=(R_mq)^\top(R_nk)=q^\top R_m^\top R_n k=q^\top R_{n-m}k.\qquad\square$$
Corollaries: $R_0=I$ (position 0 is the identity) and $\|R_mx\|=\|x\|$ (orthogonal), both tested below.

**Where to apply it.** To q and k (**not to v**), after splitting heads and before the dot product: the theorem is about the score, and rotating v would only make the output depend on absolute positions. With a KV cache, keys are rotated with their own absolute position before being cached; that is valid because $R_n k$ depends only on $n$ and $k$.

**Why a geometric range of frequencies.** Pair $i$ has period $2\pi/\theta_i=2\pi b^{2i/D_h}$ tokens, from $2\pi\approx6$ (fast pairs resolve neighbouring positions) up to about $2\pi b$ (slow pairs vary little over long ranges), so the set of pairs encodes offsets at many scales.

**Layouts.** HF-style LLaMA code uses rotate-half (pairs $(i, i+D_h/2)$); the RoFormer paper, GPT-J and the original LLaMA reference code use the interleaved form with pairs $(x_0,x_1),(x_2,x_3),\dots$; GPT-NeoX uses rotate-half. The two layouts differ by a permutation of the q/k projection's output dims, so converting weights between them requires permuting those rows.

### Sinusoidal PE (original Transformer paper)
**Notation.** $pos$ is the position, $D$ the model width (even), $i=0,\dots,D/2-1$, $b=10000$, $\omega_i=b^{-2i/D}$.
$$PE_{(pos,2i)}=\sin(pos\,\omega_i),\quad PE_{(pos,2i+1)}=\cos(pos\,\omega_i)$$
It is **added** to the token embedding (absolute position) and has no parameters. Useful facts:
1. Each pair $(\sin pos\,\omega_i,\cos pos\,\omega_i)$ is a point on the unit circle (tested below), so all entries lie in $[-1,1]$.
2. A shift by $k$ is a fixed linear map: by the angle-addition formulas, $\begin{pmatrix}\sin(pos+k)\omega_i\\ \cos(pos+k)\omega_i\end{pmatrix}=\begin{pmatrix}\cos k\omega_i&\sin k\omega_i\\ -\sin k\omega_i&\cos k\omega_i\end{pmatrix}\begin{pmatrix}\sin pos\,\omega_i\\ \cos pos\,\omega_i\end{pmatrix}$, a rotation matrix that depends on $k$ but not on $pos$. This lets attention express relative offsets linearly, which is the original motivation.
3. It can be evaluated at any position, including ones longer than seen in training; whether the model then *generalizes* to those lengths is an empirical question (often it does not without extra techniques).
'''),
    ex(r'''
def rope_cos_sin(T, head_dim, base=10000.0, dtype=torch.float32, offset=0):
    """
    Return (cos, sin), each (T, head_dim), for positions offset..offset+T-1.
    inv_freq = base ** (-arange(0, head_dim, 2) / head_dim)       # (head_dim/2,)
    angles = pos[:, None] * inv_freq[None, :]                      # (T, head_dim/2)
    cos = cat([cos(angles), cos(angles)], -1); same for sin.
    """
    # TODO
    raise NotImplementedError


def rotate_half(x):
    """[x1, x2] -> [-x2, x1] along the last dim (split in halves)."""
    # TODO
    raise NotImplementedError


def apply_rope(x, cos, sin):
    """x: (..., T, head_dim); cos/sin: (T, head_dim). Return x*cos + rotate_half(x)*sin."""
    # TODO
    raise NotImplementedError
''', r'''
def rope_cos_sin(T, head_dim, base=10000.0, dtype=torch.float32, offset=0):
    """
    Return (cos, sin), each (T, head_dim), for positions offset..offset+T-1.
    inv_freq = base ** (-arange(0, head_dim, 2) / head_dim)       # (head_dim/2,)
    angles = pos[:, None] * inv_freq[None, :]                      # (T, head_dim/2)
    cos = cat([cos(angles), cos(angles)], -1); same for sin.
    """
    assert head_dim % 2 == 0
    inv_freq = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    pos = torch.arange(offset, offset + T, dtype=torch.float64)
    angles = pos[:, None] * inv_freq[None, :]
    emb = torch.cat([angles, angles], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    """[x1, x2] -> [-x2, x1] along the last dim (split in halves)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(x, cos, sin):
    """x: (..., T, head_dim); cos/sin: (T, head_dim). Return x*cos + rotate_half(x)*sin."""
    return x * cos + rotate_half(x) * sin
'''),
    code(r'''
# tests
torch.manual_seed(5)
T, Dh = 32, 8
cos, sin = rope_cos_sin(T, Dh, dtype=torch.float64)
assert cos.shape == (T, Dh) and is_close(cos[0], torch.ones(Dh, dtype=torch.float64))
assert is_close(rotate_half(torch.tensor([1., 2., 3., 4.])), torch.tensor([-3., -4., 1., 2.]))
x = torch.randn(2, 3, T, Dh, dtype=torch.float64)
xr = apply_rope(x, cos, sin)
assert is_close(xr[..., 0, :], x[..., 0, :])                     # position 0 = identity
assert is_close(xr.norm(dim=-1), x.norm(dim=-1))                # rotation preserves norm
# relative-position property: <R_m q, R_n k> depends only on n - m
q, k = torch.randn(Dh, dtype=torch.float64), torch.randn(Dh, dtype=torch.float64)
Q = apply_rope(q.expand(T, Dh), cos, sin)                             # q placed at every position
K = apply_rope(k.expand(T, Dh), cos, sin)
S = Q @ K.T                                                           # S[m, n] = <R_m q, R_n k>
for delta in [-5, 0, 3, 10]:
    diag = torch.diagonal(S, offset=delta)
    assert is_close(diag, diag[0].expand_as(diag), atol=1e-10), delta
# offset is consistent (needed with a KV cache)
c2, s2 = rope_cos_sin(4, Dh, dtype=torch.float64, offset=7)
assert is_close(c2, cos[7:11]) and is_close(s2, sin[7:11])
print("✅ RoPE (norm-preserving, relative-position property, offsets)")
'''),
    ex(r'''
def sinusoidal_pe(T, d_model, base=10000.0):
    """
    Return (T, d_model) float32 with pe[pos, 2i] = sin(pos / base**(2i/d_model)),
    pe[pos, 2i+1] = cos(pos / base**(2i/d_model)). d_model must be even.
    """
    # TODO
    raise NotImplementedError
''', r'''
def sinusoidal_pe(T, d_model, base=10000.0):
    """
    Return (T, d_model) float32 with pe[pos, 2i] = sin(pos / base**(2i/d_model)),
    pe[pos, 2i+1] = cos(pos / base**(2i/d_model)). d_model must be even.
    """
    assert d_model % 2 == 0
    pos = torch.arange(T, dtype=torch.float32)[:, None]                         # (T,1)
    div = base ** (torch.arange(0, d_model, 2, dtype=torch.float32) / d_model)  # (D/2,)
    pe = torch.zeros(T, d_model)
    pe[:, 0::2] = torch.sin(pos / div)
    pe[:, 1::2] = torch.cos(pos / div)
    return pe
'''),
    code(r'''
# tests
pe = torch.as_tensor(sinusoidal_pe(50, 16))    # accept a NumPy array too
assert pe.shape == (50, 16)
assert is_close(pe[0, 0::2], torch.zeros(8)) and is_close(pe[0, 1::2], torch.ones(8))
assert abs(pe[3, 4].item() - math.sin(3 / 10000 ** (4 / 16))) < 1e-6
assert abs(pe[7, 5].item() - math.cos(7 / 10000 ** (4 / 16))) < 1e-6
assert pe.abs().max() <= 1.0 + 1e-6
# each (sin, cos) pair has unit norm
assert is_close(pe[:, 0::2] ** 2 + pe[:, 1::2] ** 2, torch.ones(50, 8), atol=1e-5)
print("✅ sinusoidal_pe")
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Pre-norm Transformer block + tiny causal LM

Pre-norm (the mainstream since GPT-2):
$$x \leftarrow x + \mathrm{MHA}(\mathrm{LN}(x)),\qquad x \leftarrow x + \mathrm{MLP}(\mathrm{LN}(x)),\quad \mathrm{MLP}=W_2\,\mathrm{GELU}(W_1 x),\ W_1: D\to 4D$$
- **Why pre-norm trains more easily when deep.** Unroll $L$ pre-norm sublayers: $x_L=x_0+\sum_{\ell<L}f_\ell(\mathrm{LN}(x_\ell))$, so $\frac{\partial x_L}{\partial x_0}=I+\sum_\ell(\dots)$: there is an identity path from the loss to every layer, and the gradient cannot shrink to zero through it. In post-norm, $x\leftarrow \mathrm{LN}(x+f(x))$, every layer's Jacobian is multiplied by the LayerNorm Jacobian, and the product of $L$ such factors can shrink or grow; empirically (Xiong et al., 2020) post-norm needs learning-rate warmup and is fragile at depth, while pre-norm often trains without warmup. This is an empirical regularity with a heuristic gradient argument, not a theorem.
- Pre-norm needs a **final LayerNorm** (`ln_f`) at the end, since the residual stream itself is never normalized (only the inputs to each sublayer are).
- **Tied embeddings**: `lm_head.weight = tok_emb.weight` (the same Parameter, $(V,D)$). It saves $V\cdot D$ parameters (often a large fraction of a small model) and makes the logit of token $w$ equal to $\langle h, e_w\rangle$, the similarity of the hidden state to that token's input embedding; whether it helps quality is empirical (it often does for small models).
- **Sanity check: initial loss $\approx\ln V$.** With all logits equal, the prediction is uniform, $p_w=1/V$, and cross-entropy is $-\ln(1/V)=\ln V$ for any target. At init the logits are nearly equal: $\mathrm{ln\_f}$ output has entries of variance about 1, embedding entries have std $0.02$, so each logit $\langle h,e_w\rangle$ has std about $0.02\sqrt D$ (0.11 for $D=32$), and the loss is $\ln V$ plus a small correction. A much larger initial loss signals a bad initialization or a scaling bug.
'''),
    ex(r'''
class TransformerBlock(nn.Module):
    """
    Pre-norm block:  x = x + attn(ln1(x), mask);  x = x + mlp(ln2(x))
      self.ln1, self.ln2 = nn.LayerNorm(d_model)
      self.attn = MultiHeadAttention(d_model, n_heads)
      self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio*d_model), nn.GELU(), nn.Linear(mlp_ratio*d_model, d_model))
    forward(x (B,T,D), mask=None) -> (B,T,D)
    """
    def __init__(self, d_model, n_heads, mlp_ratio=4):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, mask=None):
        # TODO
        raise NotImplementedError


class TinyCausalLM(nn.Module):
    """
    tok_emb: nn.Embedding(vocab, d_model)   (init normal std=0.02)
    pos_emb: nn.Embedding(max_len, d_model) (init normal std=0.02)
    blocks:  nn.ModuleList of n_layers TransformerBlock
    ln_f:    nn.LayerNorm(d_model)
    lm_head: nn.Linear(d_model, vocab, bias=False) with weight TIED to tok_emb.weight
    forward(idx (B,T) long) -> logits (B,T,vocab), using a causal mask.
    """
    def __init__(self, vocab, d_model, n_heads, n_layers, max_len):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, idx):
        # TODO
        raise NotImplementedError
''', r'''
class TransformerBlock(nn.Module):
    """
    Pre-norm block:  x = x + attn(ln1(x), mask);  x = x + mlp(ln2(x))
      self.ln1, self.ln2 = nn.LayerNorm(d_model)
      self.attn = MultiHeadAttention(d_model, n_heads)
      self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio*d_model), nn.GELU(), nn.Linear(mlp_ratio*d_model, d_model))
    forward(x (B,T,D), mask=None) -> (B,T,D)
    """
    def __init__(self, d_model, n_heads, mlp_ratio=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_ratio * d_model), nn.GELU(),
                                 nn.Linear(mlp_ratio * d_model, d_model))

    def forward(self, x, mask=None):
        x = x + self.attn(self.ln1(x), mask)
        x = x + self.mlp(self.ln2(x))
        return x


class TinyCausalLM(nn.Module):
    """
    tok_emb: nn.Embedding(vocab, d_model)   (init normal std=0.02)
    pos_emb: nn.Embedding(max_len, d_model) (init normal std=0.02)
    blocks:  nn.ModuleList of n_layers TransformerBlock
    ln_f:    nn.LayerNorm(d_model)
    lm_head: nn.Linear(d_model, vocab, bias=False) with weight TIED to tok_emb.weight
    forward(idx (B,T) long) -> logits (B,T,vocab), using a causal mask.
    """
    def __init__(self, vocab, d_model, n_heads, n_layers, max_len):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight                 # tie

    def forward(self, idx):
        B, T = idx.shape
        assert T <= self.max_len
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None]
        mask = causal_mask(T, device=idx.device)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.ln_f(x))
'''),
    code(r'''
# tests
torch.manual_seed(6)
V, D, H, L, Tmax = 23, 32, 4, 2, 16
lm = TinyCausalLM(V, D, H, L, Tmax)
idx = torch.randint(0, V, (3, 10))
logits = lm(idx)
assert logits.shape == (3, 10, V)
assert lm.lm_head.weight is lm.tok_emb.weight, "embeddings must be tied"
n_params = sum(p.numel() for p in lm.parameters())       # tied weight is counted once
assert n_params == sum(p.numel() for p in set(lm.parameters()))
# causality: changing token 7 must not affect logits at positions < 7
idx2 = idx.clone(); idx2[:, 7] = (idx2[:, 7] + 1) % V
l2 = lm(idx2)
assert is_close(logits[:, :7], l2[:, :7], atol=1e-6) and not is_close(logits[:, 7:], l2[:, 7:])
# initial loss ≈ ln V
loss0 = F.cross_entropy(logits[:, :-1].reshape(-1, V), idx[:, 1:].reshape(-1))
print(f"initial loss {loss0.item():.3f}  vs ln V = {math.log(V):.3f}")
assert abs(loss0.item() - math.log(V)) < 0.3
# can overfit a single fixed batch
opt = torch.optim.AdamW(lm.parameters(), lr=3e-3)
for _ in range(60):
    lo = F.cross_entropy(lm(idx)[:, :-1].reshape(-1, V), idx[:, 1:].reshape(-1))
    opt.zero_grad(); lo.backward(); opt.step()
print(f"after 60 steps: {lo.item():.3f}")
assert lo.item() < 0.5 * loss0.item()
print("✅ TransformerBlock / TinyCausalLM")
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. Online softmax and FlashAttention-style blocked attention (numerical highlight)

**Problem**: naive attention materializes the $(T_q, T_k)$ scores, with $O(T^2)$ memory. In a video world model, 16 frames × 1024 tokens per frame = 16k tokens, and a single head's fp32 scores already take $16384^2\times 4\text{B}\approx 1\text{GB}$; multiplied by batch and heads they simply do not fit.

**Notation** (one query row; every row is independent). Scores $s_1,\dots,s_N$ (already scaled), values $v_j\in\mathbb R^{d_v}$. Target: $o=\sum_j e^{s_j}v_j\big/\sum_j e^{s_j}$. The keys are split into consecutive blocks $\mathcal B_1,\dots,\mathcal B_n$; $J_b=\mathcal B_1\cup\dots\cup\mathcal B_b$ is the set of keys seen after $b$ blocks.

**Why subtracting a constant is exact.** For any $c$, $\frac{e^{s_j-c}}{\sum_l e^{s_l-c}}=\frac{e^{-c}e^{s_j}}{e^{-c}\sum_l e^{s_l}}=\frac{e^{s_j}}{\sum_l e^{s_l}}$: the factor $e^{-c}$ cancels. Choosing $c=\max_l s_l$ makes every exponent $\le0$, so no term overflows ($e^{s}$ overflows fp32 for $s>\ln(3.4\cdot10^{38})\approx88.7$), the largest term equals $1$, so the denominator is $\ge1$ and cannot underflow to 0. Terms that underflow (to subnormals or 0) are below about $10^{-38}$ while the denominator is $\ge1$, a negligible relative error.

**Online softmax state**, maintained for each row:
- $m$: the largest logit seen so far (running max)
- $\ell$: $\sum_j e^{s_j - m}$ (running denominator, relative to the current $m$)
- $\mathrm{acc}$: $\sum_j e^{s_j - m} v_j$ (unnormalized output)

Start with $m_0=-\infty$, $\ell_0=0$, $\mathrm{acc}_0=0$. When block $b$ (scores $S^{(b)}$, values $V^{(b)}$) arrives:
$$m_b = \max\big(m_{b-1}, \max_{j\in\mathcal B_b} s_j\big),\quad \alpha = e^{m_{b-1} - m_b},\quad P_j = e^{s_j - m_b}\ (j\in\mathcal B_b)$$
$$\ell_b = \alpha\,\ell_{b-1} + \textstyle\sum_{j\in\mathcal B_b} P_j,\qquad \mathrm{acc}_b = \alpha\,\mathrm{acc}_{b-1} + \sum_{j\in\mathcal B_b}P_j\,v_j$$

**Invariant.** After block $b$: $m_b=\max_{j\in J_b}s_j$, $\ell_b=\sum_{j\in J_b}e^{s_j-m_b}$, $\mathrm{acc}_b=\sum_{j\in J_b}e^{s_j-m_b}v_j$.

**Proof (induction on $b$).** $b=0$: $J_0=\varnothing$, empty sums are 0 and the max of nothing is $-\infty$. Step: $m_b$ is the max over $J_{b-1}$ and over $\mathcal B_b$, i.e. over $J_b$. For the denominator, use $e^{m_{b-1}-m_b}e^{s_j-m_{b-1}}=e^{s_j-m_b}$:
$$\ell_b=e^{m_{b-1}-m_b}\sum_{j\in J_{b-1}}e^{s_j-m_{b-1}}+\sum_{j\in\mathcal B_b}e^{s_j-m_b}=\sum_{j\in J_{b-1}}e^{s_j-m_b}+\sum_{j\in\mathcal B_b}e^{s_j-m_b}=\sum_{j\in J_b}e^{s_j-m_b}.$$
The same algebra with an extra factor $v_j$ proves the claim for $\mathrm{acc}_b$. $\square$

**Correctness of the output.** After the last block $J_n$ is all keys, so
$$\frac{\mathrm{acc}_n}{\ell_n}=\frac{\sum_je^{s_j-m_n}v_j}{\sum_je^{s_j-m_n}}=o\quad\text{(the constant } e^{-m_n}\text{ cancels)},\qquad m_n+\log\ell_n=\log\sum_je^{s_j}=\mathrm{logsumexp}(s).$$
The result does not depend on the block size or on where the block boundaries fall; only floating-point rounding differs. Numerically, $m_b\ge m_{b-1}$ gives $\alpha\in(0,1]$ and every $P_j\le1$, so nothing overflows.

**Edge case: $m=-\infty$.** In the first block, $\alpha=e^{-\infty-m_1}=0$ correctly zeroes the empty state. But if a row has seen only masked keys so far, $m_b=-\infty$ too and $\alpha=e^{(-\infty)-(-\infty)}=\text{NaN}$. The implementation below substitutes 0 for $m_b$ in the exponent while it is $-\infty$; then $\alpha=0$ and $P=0$, which is the correct (empty) state.

**Memory.** Naive attention stores $S$ and $P$: $O(T_qT_k)$ numbers per head. The streaming version holds the state ($m,\ell$: $O(T_q)$; $\mathrm{acc}$: $O(T_qd_v)$, the size of the output anyway) plus one block of scores, $O(T_q\cdot\text{block})$. **Real FlashAttention** also tiles the queries (outer loop) so a $B_r\times B_c$ tile of scores lives only in on-chip SRAM; extra memory beyond inputs and outputs is $O(T)$ per head (the logsumexp). Backward uses the stored logsumexp to **recompute** $P_{ij}=e^{s_{ij}-\mathrm{lse}_i}$ rather than storing $P$ (recomputation trades extra FLOPs for $O(T^2)$ memory).
'''),
    code(r'''
# Demo: softmax without subtracting the max overflows
x = torch.tensor([10.0, 100.0, 1000.0])
naive = x.exp() / x.exp().sum()
print("naive exp/sum:", naive, "   stable:", x.softmax(-1))
'''),
    ex(r'''
def online_logsumexp(x, block_size):
    """
    x: (N,) float. Compute logsumexp(x) by scanning blocks of size block_size,
    keeping only a running max m and running sum l = sum exp(x_j - m).
    Must not overflow for large values (e.g. x ~ 1e4). Return a 0-dim tensor.
    """
    # TODO
    raise NotImplementedError
''', r'''
def online_logsumexp(x, block_size):
    """
    x: (N,) float. Compute logsumexp(x) by scanning blocks of size block_size,
    keeping only a running max m and running sum l = sum exp(x_j - m).
    Must not overflow for large values (e.g. x ~ 1e4). Return a 0-dim tensor.
    """
    m = torch.tensor(float("-inf"), dtype=x.dtype)
    l = torch.tensor(0.0, dtype=x.dtype)
    for s in range(0, x.shape[0], block_size):
        blk = x[s:s + block_size]
        m_new = torch.maximum(m, blk.max())
        l = l * torch.exp(m - m_new) + torch.exp(blk - m_new).sum()
        m = m_new
    return m + torch.log(l)
'''),
    code(r'''
# tests
x = torch.randn(1000, dtype=torch.float64) * 5
for bs in [1, 7, 64, 1000, 4096]:
    assert is_close(online_logsumexp(x, bs), torch.logsumexp(x, 0)), bs
big = torch.tensor([1e4, 1e4 - 1, -1e4, 3.0])
assert math.isfinite(float(online_logsumexp(big, 2))) and is_close(online_logsumexp(big, 2), torch.logsumexp(big, 0))
print("✅ online_logsumexp")
'''),
    ex(r'''
def flash_attention(q, k, v, block_size=16, causal=False):
    """
    Tiled attention over KEY blocks with online softmax (never materializes (Tq, Tk) at once).
    q: (..., Tq, d); k: (..., Tk, d); v: (..., Tk, dv). Scale 1/sqrt(d).
    causal=True requires Tq == Tk (query i attends keys j <= i).
    Returns (out (..., Tq, dv), lse (..., Tq)) where lse = logsumexp of the scaled, masked scores per row.
    """
    # TODO
    raise NotImplementedError
''', r'''
def flash_attention(q, k, v, block_size=16, causal=False):
    """
    Tiled attention over KEY blocks with online softmax (never materializes (Tq, Tk) at once).
    q: (..., Tq, d); k: (..., Tk, d); v: (..., Tk, dv). Scale 1/sqrt(d).
    causal=True requires Tq == Tk (query i attends keys j <= i).
    Returns (out (..., Tq, dv), lse (..., Tq)) where lse = logsumexp of the scaled, masked scores per row.
    """
    Tq, d = q.shape[-2], q.shape[-1]
    Tk = k.shape[-2]
    if causal:
        assert Tq == Tk
    scale = 1.0 / math.sqrt(d)
    batch = q.shape[:-2]
    m = q.new_full((*batch, Tq, 1), float("-inf"))
    l = q.new_zeros((*batch, Tq, 1))
    acc = q.new_zeros((*batch, Tq, v.shape[-1]))
    q_idx = torch.arange(Tq, device=q.device)[:, None]
    for s in range(0, Tk, block_size):
        kb, vb = k[..., s:s + block_size, :], v[..., s:s + block_size, :]
        S = (q @ kb.transpose(-2, -1)) * scale                         # (..., Tq, bs)
        if causal:
            k_idx = torch.arange(s, s + kb.shape[-2], device=q.device)[None, :]
            S = S.masked_fill(k_idx > q_idx, float("-inf"))
        m_new = torch.maximum(m, S.amax(-1, keepdim=True))
        # guard rows whose max is still -inf (no allowed key seen yet): avoid (-inf) - (-inf) = NaN
        m_safe = torch.where(torch.isinf(m_new), torch.zeros_like(m_new), m_new)
        alpha = torch.exp(m - m_safe)                                  # rescale old stats
        P = torch.exp(S - m_safe)
        l = alpha * l + P.sum(-1, keepdim=True)
        acc = alpha * acc + P @ vb
        m = m_new
    out = acc / l
    lse = (m + torch.log(l)).squeeze(-1)
    return out, lse
'''),
    code(r'''
# tests: must equal naive attention (float64), for any block size, causal or not
torch.manual_seed(7)
B, H, Tq, Tk, d = 2, 3, 13, 29, 8
q = torch.randn(B, H, Tq, d, dtype=torch.float64)
k = torch.randn(B, H, Tk, d, dtype=torch.float64)
v = torch.randn(B, H, Tk, 5, dtype=torch.float64)
ref, _ = attention(q, k, v)
ref_lse = torch.logsumexp(q @ k.transpose(-2, -1) / math.sqrt(d), -1)
for bs in [1, 4, 7, 16, 64]:
    out, lse = flash_attention(q, k, v, block_size=bs)
    assert is_close(out, ref, atol=1e-10) and is_close(lse, ref_lse, atol=1e-10), bs
T = 21
q, k, v = (torch.randn(B, H, T, d, dtype=torch.float64) for _ in range(3))
for bs in [1, 5, 8, 32]:
    out, _ = flash_attention(q, k, v, block_size=bs, causal=True)
    assert is_close(out, attention(q, k, v, causal_mask(T))[0], atol=1e-10), bs
# numerics: huge logits in float32 -> still finite and correct
qb = torch.randn(1, 1, 8, 16) * 40; kb = torch.randn(1, 1, 40, 16) * 40; vb = torch.randn(1, 1, 40, 4)
out, _ = flash_attention(qb, kb, vb, block_size=8)
assert torch.isfinite(out).all()
assert is_close(out, F.scaled_dot_product_attention(qb, kb, vb), atol=1e-4)
print("✅ flash_attention == naive attention")
'''),
    md(r'''
### Complexity summary
| | Compute | Extra memory |
|---|---|---|
| naive attention | $O(T^2 d)$ | $O(T^2)$ (scores + probs, which must also be saved for backward) |
| FlashAttention | $O(T^2 d)$ (**FLOPs unchanged**) | $O(T)$ (only stores $m,\ell$ / logsumexp) |
| sliding window $W$ | $O(TWd)$ | implementation-dependent |

FlashAttention's speedup comes from **reducing HBM reads/writes** (IO-aware), not from reducing FLOPs. Quantitatively (Dao et al., 2022, Theorem 2), with sequence length $T$, head dim $d$ and on-chip SRAM of $M$ numbers ($d\le M\le Td$), standard attention performs $\Theta(Td+T^2)$ HBM accesses (it writes and re-reads $S$ and $P$), FlashAttention $\Theta(T^2d^2/M)$. For typical $d=64$–$128$ and $M\approx 10^5$, $d^2/M\ll1$, so FlashAttention moves many times fewer bytes.
'''),
    code(r'''
for T in [1024, 4096, 16 * 1024, 64 * 1024]:
    gb = T * T * 4 / 1e9
    print(f"T={T:6d}: one fp32 (T,T) score matrix per head = {gb:8.2f} GB")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Block-causal (frame-causal) mask for video world models

A video is tokenized into $T$ frames with $P$ tokens per frame (e.g. patches), so the sequence length is $N=T\cdot P$, and token $n$ belongs to frame $\lfloor n/P\rfloor$.
- **Frame-causal**: a token in frame $t$ can see tokens from **all** frames $\le t$ (within the same frame it is **bidirectional**).
  $\text{mask}[i,j] = \mathrm{frame}(i) \ge \mathrm{frame}(j)$, equivalent to `kron(tril(ones(T,T)), ones(P,P))`.
- This lets the model generate autoregressively frame by frame (each step generates a whole frame, with intra-frame parallel/diffusion denoising), while the spatial structure within a frame stays global.
- **Sliding window**: look only at the most recent $W$ frames: $t-W < \mathrm{frame}(j) \le t$ — this bounds memory/compute, and together with a KV cache allows unbounded rollout (keep only the KV of the last $W$ frames).
- Difference from a token-level causal mask: a token-level causal mask imposes a raster order within the frame as well, so generating one frame takes $P$ steps.
'''),
    ex(r'''
def frame_causal_mask(n_frames, tokens_per_frame, device=None):
    """
    Return bool (N, N), N = n_frames * tokens_per_frame, True = allowed.
    Token i (frame fi = i // P) may attend token j (frame fj) iff fj <= fi.
    """
    # TODO
    raise NotImplementedError


def sliding_frame_mask(n_frames, tokens_per_frame, window, device=None):
    """
    Like frame_causal_mask but only the most recent `window` frames (incl. the current one):
    allowed iff fi - window < fj <= fi. window >= 1.
    """
    # TODO
    raise NotImplementedError
''', r'''
def frame_causal_mask(n_frames, tokens_per_frame, device=None):
    """
    Return bool (N, N), N = n_frames * tokens_per_frame, True = allowed.
    Token i (frame fi = i // P) may attend token j (frame fj) iff fj <= fi.
    """
    frame = torch.arange(n_frames * tokens_per_frame, device=device) // tokens_per_frame
    return frame[None, :] <= frame[:, None]


def sliding_frame_mask(n_frames, tokens_per_frame, window, device=None):
    """
    Like frame_causal_mask but only the most recent `window` frames (incl. the current one):
    allowed iff fi - window < fj <= fi. window >= 1.
    """
    assert window >= 1
    frame = torch.arange(n_frames * tokens_per_frame, device=device) // tokens_per_frame
    fi, fj = frame[:, None], frame[None, :]
    return (fj <= fi) & (fj > fi - window)
'''),
    code(r'''
# tests
Tf, P = 4, 3
m = frame_causal_mask(Tf, P)
assert m.shape == (12, 12)
assert same_values(m, torch.kron(torch.ones(Tf, Tf).tril(), torch.ones(P, P)).bool())
assert m[0, 2] == True          # same frame: bidirectional
assert m[2, 3] == False         # frame 0 cannot see frame 1
assert m[11, 0] == True
print(m.int())
assert same_values(sliding_frame_mask(Tf, P, Tf), m)
assert same_values(sliding_frame_mask(Tf, P, 1), torch.block_diag(*[torch.ones(P, P)] * Tf).bool())
sw = sliding_frame_mask(Tf, P, 2)
assert sw[9, 6] == True and sw[9, 5] == False      # token 9 (frame 3) sees frames 2,3 = tokens 6..11 only
# with P = 1 it reduces to the usual causal mask
assert same_values(frame_causal_mask(5, 1), causal_mask(5))
# behaviour inside a model: perturbing frame 2 leaves frames 0-1 unchanged, but changes all tokens of frame 2
torch.manual_seed(8)
blk = TransformerBlock(16, 4).double()
x = torch.randn(1, Tf * P, 16, dtype=torch.float64)
x2 = x.clone(); x2[:, 2 * P + 1] += torch.randn(16, dtype=torch.float64)  # perturb middle token of frame 2 (not a constant shift: LN would erase it!)
y, y2 = blk(x, m), blk(x2, m)
assert is_close(y[:, :2 * P], y2[:, :2 * P])
assert not is_close(y[:, 2 * P], y2[:, 2 * P])     # first token of frame 2 sees a later token in its frame
print("✅ frame_causal_mask / sliding_frame_mask")
'''),

    # ------------------------------------------------------------------ 11
    md(r'''
## 11. Attention backward (softmax Jacobian)

**Notation.** Single head, batch omitted. $Q\in\mathbb R^{T_q\times d}$, $K\in\mathbb R^{T_k\times d}$, $V\in\mathbb R^{T_k\times d_v}$, $c = 1/\sqrt d$. Forward: $S = c\,QK^\top$, $P=\mathrm{softmax}_{\text{row}}(S)$, $O = PV$. For a scalar loss $\mathcal L$, write $dX=\partial\mathcal L/\partial X$ (same shape as $X$). Given $dO\in\mathbb R^{T_q\times d_v}$, we want $dQ,dK,dV$.

**Matrix-product rule.** If $C=AB$ then $dA=dC\,B^\top$ and $dB=A^\top dC$. Proof: $C_{ik}=\sum_jA_{ij}B_{jk}$, so $\partial\mathcal L/\partial A_{ij}=\sum_k dC_{ik}B_{jk}=(dC\,B^\top)_{ij}$, and similarly for $B$. Applied to $O=PV$:
$$dV = P^\top dO\ \ (T_k\times d_v),\qquad dP = dO\,V^\top\ \ (T_q\times T_k).$$

**Softmax Jacobian (one row, drop the row index).** $p_j=e^{s_j}/Z$ with $Z=\sum_le^{s_l}$. By the quotient rule and $\partial Z/\partial s_k=e^{s_k}$:
$$\frac{\partial p_j}{\partial s_k}=\frac{\delta_{jk}e^{s_j}Z-e^{s_j}e^{s_k}}{Z^2}=p_j\delta_{jk}-p_jp_k=p_j(\delta_{jk}-p_k).$$
**Chain rule through it.** $ds_k=\sum_j dp_j\,\frac{\partial p_j}{\partial s_k}=\sum_j dp_j\,p_j(\delta_{jk}-p_k)=p_k\,dp_k-p_k\sum_jp_j\,dp_j=p_k\big(dp_k-\textstyle\sum_jp_jdp_j\big).$
Doing this for every row at once:
$$dS = P\odot\big(dP - \mathrm{rowsum}(dP\odot P)\big),\qquad \mathrm{rowsum}(X)_i=\textstyle\sum_jX_{ij}\ \text{(broadcast back over } j).$$
Interpretation: $\sum_jp_jdp_j$ is the $p$-weighted mean of $dp$, so $dS$ is $p$ times the centred upstream gradient; consequently every row of $dS$ sums to 0 (softmax is invariant to adding a constant to a row, so the gradient has no component along $(1,\dots,1)$).

**FlashAttention's $D_i$.** $\sum_j dP_{ij}P_{ij}=\sum_j\big(\sum_c dO_{ic}V_{jc}\big)P_{ij}=\sum_c dO_{ic}\big(\sum_jP_{ij}V_{jc}\big)=\sum_c dO_{ic}O_{ic}$. So $D_i=\mathrm{rowsum}(dP\odot P)_i=\mathrm{rowsum}(dO\odot O)_i$ costs $O(T_qd_v)$ from the stored output and $dO$, without needing $P$. The backward kernel can then recompute $P$ tile by tile and form $dS$ tile by tile.

**Back to $Q$ and $K$.** $S=c\,QK^\top$ is a matrix product with $B=K^\top$, so by the rule above
$$dQ = c\cdot dS\,K\ \ (T_q\times d),\qquad dK = c\cdot (Q^\top dS)^\top=c\cdot dS^\top Q\ \ (T_k\times d).$$
**Masks.** At masked positions $P_{ij}=0$, so $dS_{ij}=P_{ij}(\dots)=0$: masked keys receive no gradient through those entries, automatically.

**Worked $1\times2$ example.** $s=(0,0)$ so $p=(\tfrac12,\tfrac12)$; take $dp=(1,0)$. Then $\sum_jp_jdp_j=\tfrac12$ and $ds=(\tfrac12(1-\tfrac12),\ \tfrac12(0-\tfrac12))=(\tfrac14,-\tfrac14)$, which sums to 0 as claimed; the cell after the exercise checks it against autograd.
'''),
    ex(r'''
def attention_backward(q, k, v, dout):
    """
    Manual backward of out = softmax(q k^T / sqrt(d)) v (no mask).
    q: (..., Tq, d), k: (..., Tk, d), v: (..., Tk, dv), dout: (..., Tq, dv).
    Return (dq, dk, dv) with the same shapes as q, k, v. Recompute P from q, k.
    """
    # TODO
    raise NotImplementedError
''', r'''
def attention_backward(q, k, v, dout):
    """
    Manual backward of out = softmax(q k^T / sqrt(d)) v (no mask).
    q: (..., Tq, d), k: (..., Tk, d), v: (..., Tk, dv), dout: (..., Tq, dv).
    Return (dq, dk, dv) with the same shapes as q, k, v. Recompute P from q, k.
    """
    c = 1.0 / math.sqrt(q.shape[-1])
    P = (q @ k.transpose(-2, -1) * c).softmax(-1)               # (..., Tq, Tk)
    dv = P.transpose(-2, -1) @ dout                             # (..., Tk, dv)
    dP = dout @ v.transpose(-2, -1)                             # (..., Tq, Tk)
    dS = P * (dP - (dP * P).sum(-1, keepdim=True))
    dq = c * dS @ k
    dk = c * dS.transpose(-2, -1) @ q
    return dq, dk, dv
'''),
    code(r'''
# tests vs autograd in float64
torch.manual_seed(9)
q = torch.randn(2, 3, 5, 4, dtype=torch.float64, requires_grad=True)
k = torch.randn(2, 3, 7, 4, dtype=torch.float64, requires_grad=True)
v = torch.randn(2, 3, 7, 6, dtype=torch.float64, requires_grad=True)
out = F.scaled_dot_product_attention(q, k, v)
dout = torch.randn_like(out)
out.backward(dout)
dq, dk, dv = attention_backward(q.detach(), k.detach(), v.detach(), dout)
assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
assert is_close(dq, q.grad, atol=1e-10)
assert is_close(dk, k.grad, atol=1e-10)
assert is_close(dv, v.grad, atol=1e-10)
# identity used by FlashAttention backward: rowsum(dP * P) == rowsum(dout * out)
P = (q @ k.transpose(-2, -1) / 2.0).softmax(-1).detach()
dP = dout @ v.detach().transpose(-2, -1)
assert is_close((dP * P).sum(-1), (dout * out.detach()).sum(-1))
assert torch.autograd.gradcheck(lambda a, b, c: F.scaled_dot_product_attention(a, b, c), (q, k, v))
print("✅ attention_backward matches autograd")
'''),
    code(r'''
# Worked example from the text: s = (0, 0), dp = (1, 0)  ->  ds = (1/4, -1/4), and rows of dS sum to 0
s = torch.zeros(2, dtype=torch.float64, requires_grad=True)
s.softmax(-1).backward(torch.tensor([1.0, 0.0], dtype=torch.float64))
print("ds =", s.grad.tolist())
assert is_close(s.grad, torch.tensor([0.25, -0.25], dtype=torch.float64))
S_ = torch.randn(4, 6, dtype=torch.float64, requires_grad=True)
S_.softmax(-1).backward(torch.randn(4, 6, dtype=torch.float64))
assert is_close(S_.grad.sum(-1), torch.zeros(4, dtype=torch.float64), atol=1e-12)   # softmax gradient is centred per row
'''),
    md(r'''
### ⚠️ Common pitfalls (summary)
- softmax along the wrong dim (`dim=-2`): each column sums to 1 instead of each row. Test `attn.sum(-1) == 1`.
- Forgetting the scale, or using $\sqrt{D}$ (model dim) instead of $\sqrt{D_h}$ (the dim **per head**).
- `view` errors after `transpose` (non-contiguous) → use `reshape`.
- `x.view(B,H,T,Dh)` has the right shape but wrong semantics.
- KV cache + RoPE: the new token's position needs an offset; the causal mask for chunked prefill is bottom-right aligned.
- GQA using `repeat` instead of `repeat_interleave`.
- Online softmax forgetting to rescale **acc** with $\alpha$ (only $\ell$ was rescaled).
- Fully-masked rows → NaN; `-1e9` overflows in fp16.
- Tied embedding: if written as `lm_head.weight.data = tok_emb.weight.data`, the optimizer sees two parameters and the gradients are not shared — you must assign the Parameter itself.

### 🗣️ How to say it in the interview (English narration)
> "For the memory-efficient version I stream over key blocks and keep three running statistics per query row: the max logit m, the normalizer l relative to m, and the unnormalized output accumulator. When a new block raises the max, I rescale both l and the accumulator by exp(m_old − m_new). FLOPs are the same as naive attention, but memory drops from O(T²) to O(T), and the max-subtraction keeps every exponent non-positive so nothing overflows. I'll check it against the naive version in float64 with a few block sizes, including ones that don't divide T."

> "For video, I build the mask at the frame level: token i can attend token j iff frame(j) ≤ frame(i). That's a block lower-triangular matrix — bidirectional within a frame, causal across frames — so the model can generate one whole frame per autoregressive step."
'''),

    # ------------------------------------------------------------------ Q&A
    md(r'''
## Interview follow-up Q&A

**Q1. Why $\sqrt{d}$ rather than $d$?**
<details><summary>Answer</summary>
Assuming the components of q and k are independent, zero-mean, and unit-variance, the variance of $q\cdot k$ is $d$ and the standard deviation is $\sqrt d$. Dividing by $\sqrt d$ makes the logit variance 1; dividing by $d$ would make the logits shrink toward 0 as $d$ grows, softmax would tend to uniform, and the model would need to learn very large weights to recover discriminability. Some models (muP, certain ViT variants) use $1/d$ or a learnable temperature, or apply QK-norm to q and k to stabilize large-model training.
</details>

**Q2. What property does self-attention have with respect to the permutation of input tokens? Why do we need positional encodings?**
<details><summary>Answer</summary>
Without a mask and without positional encodings, self-attention is permutation-equivariant: shuffling the input order shuffles the output in the same way. Proof: let $\Pi$ be a $T\times T$ permutation matrix ($\Pi^\top\Pi=I$). Replacing $X$ by $\Pi X$ gives $Q\to\Pi Q$, $K\to\Pi K$, $V\to\Pi V$, so $S\to\Pi S\Pi^\top$ (rows and columns permuted the same way). Row-wise softmax commutes with permuting rows, and permuting the entries inside a row permutes its softmax the same way, so $P\to\Pi P\Pi^\top$ and $O\to\Pi P\Pi^\top\Pi V=\Pi PV=\Pi O$. Every other sublayer acts per token, so the whole Transformer satisfies $f(\Pi X)=\Pi f(X)$. So it has no notion of order by itself and needs positional encodings (absolute sinusoidal / learned, relative, RoPE). With a causal mask some positional information is in fact already implicit (the number of visible tokens differs per position).
</details>

**Q3. Parameter count and FLOPs of MHA?**
<details><summary>Answer</summary>
Parameters: QKV $3D^2$ + out $D^2$ = $4D^2$ (plus bias $4D$). FLOPs per sequence (forward, counting a multiply-add as 2): projections $2T\cdot D\cdot 3D+2T\cdot D\cdot D=8TD^2$, scores $2T^2D$ (summed over heads: $H\cdot 2T^2D_h$), multiply by V $2T^2D$. The $T^2$ terms ($4T^2D$) exceed the projections ($8TD^2$) when $T>2D$. The whole block adds the MLP, $2\cdot T\cdot D\cdot4D\cdot2=16TD^2$, so for the full block the quadratic part dominates when $4T^2D>24TD^2$, i.e. $T>6D$. (The causal mask halves the useful score FLOPs, but dense kernels often compute them anyway.)
</details>

**Q4. How do you compute KV cache memory? How do you reduce it?**
<details><summary>Answer</summary>
$2\times n_{layers}\times B\times H_{kv}\times T\times D_h\times$ bytes. Reduce it with: GQA/MQA (reduce $H_{kv}$), quantized KV (int8/fp8), sliding window (keep only the last W), MLA (low-rank compressed latent), paged attention (reduces fragmentation, not the total).
</details>

**Q5. Why is FlashAttention fast? Did the FLOPs go down?**
<details><summary>Answer</summary>
The FLOPs did not go down (backward even does slightly more because of recomputation). The speedup is in IO: on GPU attention is memory-bound, and the naive implementation writes the $T\times T$ S and P back to HBM and reads them again; FlashAttention puts Q/K/V tiles in SRAM, finishes with online softmax on-chip, and writes only the final output and logsumexp. Memory drops from $O(T^2)$ to $O(T)$.
</details>

**Q6. What happens if a whole row is masked out? How do you handle it?**
<details><summary>Answer</summary>
softmax over all $-\infty$ → 0/0 = NaN, and the NaN propagates to the loss and all gradients. Fix: safe softmax (fill those rows with 0 before softmax, then set the masked positions to 0 afterward, giving a zero output vector); or guarantee every row has at least one visible key (e.g. it can always see itself). Using `finfo.min` instead of `-inf` avoids NaN but makes that row uniform, silently attending to padding. Recent PyTorch versions (2.5 and later) make the SDPA math path return 0 for fully-masked rows, but other backends and older versions differ, so check the demo cell's output for your version rather than relying on it.
</details>

**Q7. Pre-norm vs post-norm?**
<details><summary>Answer</summary>
Post-norm: $\mathrm{LN}(x + f(x))$, the original Transformer; in deep models the gradient is repeatedly rescaled inside LN, which needs warmup and diverges easily, though once tuned it sometimes gives better final results. Pre-norm: $x + f(\mathrm{LN}(x))$, the residual is an identity mapping, gradients flow straight through, and deep models are stable; the downside is that the norm of the residual stream grows with depth so later layers contribute relatively less, and a final LN is needed. Modern LLMs / DiTs basically use pre-norm (DiT uses adaLN modulation).
</details>

**Q8. What are the advantages of RoPE over a learned absolute position embedding?**
<details><summary>Answer</summary>
(1) q·k depends only on relative position, giving translation invariance; (2) it needs no extra parameters, and the sequence length is not limited by the size of an embedding table; (3) combined with interpolation methods such as NTK/YaRN it can extrapolate to longer lengths; (4) it acts on q and k rather than being added to the residual stream, so it does not pollute the value content. For video you can use 3D RoPE (split $D_h$ into three parts that encode t, h, w respectively).
</details>

**Q9. How do you do efficient inference under a frame-causal mask?**
<details><summary>Answer</summary>
Generate frame by frame: after each frame is generated, append the K/V of that frame's $P$ tokens to the cache (appending $P$ at once). The new frame's queries see all past frames in the cache + all tokens of the current frame (bidirectional within the frame), so the chunk mask is "all past visible + all of the current frame visible". If the frame uses multi-step diffusion denoising, each denoising step must recompute the current frame's K/V, but the cache for past frames does not change (the clean-context KV is computed only once). With a sliding window, drop the oldest frame's KV (ring buffer).
</details>

**Q10. If the interviewer says "T is large and the scores don't fit in memory", what do you change?**
<details><summary>Answer</summary>
(1) First mention online softmax / blocking (Section 9 of this notebook), with $O(T)$ memory; (2) you can also block over queries (chunked attention, each chunk has an independent softmax, since softmax is per query row and needs no online trick); (3) structural reductions: sliding window, block-sparse, linear attention; (4) call a fused kernel via `F.scaled_dot_product_attention`.
</details>
'''),
]
