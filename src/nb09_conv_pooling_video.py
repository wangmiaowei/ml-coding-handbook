from build import md, code, ex

CELLS = [
    md(r'''
# 09 · Convolution, Pooling & Video Tensors

**Learning goals**
- Be able to rattle off the **output size formulas** for conv / transposed conv / pooling, and use them for shape reasoning
- Implement `conv2d` from first principles: naive loops → im2col (`F.unfold`) + matmul → groups / depthwise
- Derive and implement the conv2d **backward** (dX via transposed conv, dW via correlation), and verify with float64 + autograd
- Implement transposed conv from scratch (zero-insertion + conv), and max/avg pool (including max-pool backward routing)
- Compute the **receptive field**, parameter count, and FLOPs
- Video tensors `(N, C, T, H, W)`: 3D conv, **causal temporal padding** (pad only past frames) with a causality check; (2+1)D factorization
- Upsampling (nearest / bilinear), pixel shuffle / space-to-depth — ubiquitous in world models / video generation

**Estimated time**: 2.5 – 3 hours (write it yourself first, then check against the answers)

> Video generation and world models work on tensors of shape `(N, C, T, H, W)`, and for autoregressive models causality (no peeking at future frames) is the core constraint. An interviewer may well ask you to "implement a causal 3D conv" or "what's the output shape of ...?".
'''),
    code(r'''
import math
import itertools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)

def close(a, b, atol=1e-5, rtol=1e-5):
    return is_close(a, b, atol=atol, rtol=rtol)   # value comparison; works for tensors or arrays
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Output size formulas (must be answerable instantly)

For each spatial dim (H and W computed independently):

$$
H_{out} = \left\lfloor \frac{H + 2p - d\,(k-1) - 1}{s} \right\rfloor + 1
$$

**Notation** (one spatial axis; all quantities are non-negative integers): $H$ input length, $k$ kernel size, $s\ge 1$ stride, $p$ zero padding added on **each** side, $d\ge 1$ dilation (spacing between kernel taps; $d=1$ is an ordinary kernel). Indices are 0-based.

**Derivation** (count the valid window positions):
1. After padding, the signal has length $L_p = H + 2p$, with indices $0,\dots,L_p-1$.
2. A dilated kernel has taps at offsets $0, d, 2d, \dots, (k-1)d$, so it spans $k_{eff} = d(k-1)+1$ consecutive positions (the **effective kernel size**).
3. Output position $i$ places the first tap at $i\,s$, so the window covers $[\,i s,\ i s + k_{eff} - 1\,]$. It is valid iff it stays inside the padded signal: $i s + k_{eff} - 1 \le L_p - 1 \iff i \le (L_p - k_{eff})/s$.
4. The valid positions are the integers $i = 0, 1, \dots, \lfloor (L_p - k_{eff})/s \rfloor$, which is $\lfloor (L_p - k_{eff})/s\rfloor + 1$ positions. Substituting $L_p$ and $k_{eff}$ gives the formula above. (It requires $L_p \ge k_{eff}$; otherwise there is no valid window and PyTorch raises an error.)
5. The floor means the last $(L_p - k_{eff}) \bmod s$ padded positions are never the start of a window and may be covered by no window at all: they are **dropped**. This is the information that `output_padding` restores in Sections 5 and 6.

Consequences:
- "same" padding ($s=1$): $H_{out}=H \iff 2p = k_{eff}-1 = d(k-1)$, so $p = d(k-1)/2$, which is an integer only when $d(k-1)$ is even (e.g. odd $k$). For even $k$ you need asymmetric padding.
- Pooling uses the same formula. With `ceil_mode=True` replace the floor by a ceil, **with one exception**: a window that would *start* in the right padding (i.e. $(H_{out}-1)s \ge H + p$) is dropped, so $H_{out}$ is decreased by one in that case.

**Mental-math practice** (work it out yourself before looking at the answers):
1. $H=32, k=3, s=1, p=1$ → ?
2. $H=32, k=3, s=2, p=1$ → ?
3. $H=224, k=7, s=2, p=3$ → ? (ResNet stem)
4. $H=28, k=3, s=1, p=0, d=2$ → ?
5. $H=7, k=3, s=2, p=0$ → ?

<details><summary>Answer</summary>

1. $\lfloor (32+2-3)/1\rfloor+1 = 32$
2. $\lfloor (32+2-3)/2\rfloor+1 = \lfloor 15.5\rfloor+1 = 16$
3. $\lfloor (224+6-7)/2\rfloor+1 = \lfloor 111.5\rfloor+1 = 112$
4. $k_{eff} = 2\cdot 2+1 = 5$, so $\lfloor (28-5)/1\rfloor+1 = 24$
5. $\lfloor (7-3)/2\rfloor + 1 = 3$ (windows start at 0, 2, 4; nothing is dropped because $4 \bmod 2 = 0$)
</details>

> 🗣️ **How to say it in the interview**: "The effective kernel size with dilation is d times k minus one, plus one. The number of valid sliding positions is the padded length minus the effective kernel, divided by the stride, floored, plus one. Let me sanity-check with a 3x3 same-padding conv: 32 plus 2 minus 3 plus 1 gives 32."
'''),
    ex(r'''
def conv_out_size(H, k, s=1, p=0, d=1):
    """Output length along one spatial dim for conv2d / pooling (floor mode).
    H: input size, k: kernel, s: stride, p: padding per side, d: dilation.
    """
    # TODO
    raise NotImplementedError
''', r'''
def conv_out_size(H, k, s=1, p=0, d=1):
    """Output length along one spatial dim for conv2d / pooling (floor mode).
    H: input size, k: kernel, s: stride, p: padding per side, d: dilation.
    """
    return (H + 2 * p - d * (k - 1) - 1) // s + 1
'''),
    code(r'''
# tests
assert conv_out_size(32, 3, 1, 1) == 32 and conv_out_size(32, 3, 2, 1) == 16
assert conv_out_size(224, 7, 2, 3) == 112
assert conv_out_size(28, 3, 1, 0, 2) == 24
assert conv_out_size(7, 3, 2, 0) == 3
# brute-force against F.conv2d on random configs
g = torch.Generator().manual_seed(0)
for _ in range(50):
    H = int(torch.randint(5, 20, (1,), generator=g)); k = int(torch.randint(1, 4, (1,), generator=g))
    s = int(torch.randint(1, 4, (1,), generator=g)); p = int(torch.randint(0, 3, (1,), generator=g))
    d = int(torch.randint(1, 3, (1,), generator=g))
    if H + 2 * p < d * (k - 1) + 1:
        continue
    y = F.conv2d(torch.zeros(1, 1, H, H), torch.zeros(1, 1, k, k), stride=s, padding=p, dilation=d)
    assert y.shape[-1] == conv_out_size(H, k, s, p, d), (H, k, s, p, d)
print("✅ conv_out_size")
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. Naive conv2d (loops)

**Convolution vs cross-correlation.** In 1D, with signal $x$ and kernel $w$ of length $k$, the two operations are
$$
\text{(convolution)}\ \ (x * w)[i] = \sum_{a} x[i - a]\, w[a], \qquad
\text{(cross-correlation)}\ \ (x \star w)[i] = \sum_{a} x[i + a]\, w[a].
$$
Convolution slides a **flipped** kernel; cross-correlation slides the kernel as stored. They are related by $x \star w = x * \tilde w$ (up to an index shift of $k-1$) with $\tilde w[a] = w[k-1-a]$. Deep-learning "convolution" layers, including PyTorch's `conv2d`, compute the **cross-correlation**. For a learned layer the distinction is immaterial (the network can learn $\tilde w$ instead of $w$), but it matters when you load hand-designed kernels (e.g. an asymmetric edge filter), port weights between conventions, or derive the backward pass (Section 5), where flips appear.

With the notation `x`: `(N, C_in, H, W)`, `w`: `(C_out, C_in, kh, kw)`, `b`: `(C_out,)`, output `(N, C_out, H_out, W_out)`, and $X_{pad}$ the input zero-padded by $p$ on each side:

$$
Y[n, o, i, j] = b[o] + \sum_{c=0}^{C_{in}-1}\sum_{a=0}^{k_h-1}\sum_{e=0}^{k_w-1} X_{pad}[n, c,\; i s + a d,\; j s + e d]\; W[o, c, a, e]
$$

- Each output element is a dot product of length $C_{in} k_h k_w$ between the weights of filter $o$ and one input patch. Every output channel sees **all** input channels (this changes with groups, Section 4).
- Assumption: the same $s, p, d$ on both spatial axes (PyTorch also accepts per-axis tuples; the formulas apply per axis).
- The most reliable way to write it in an interview: **loop over the output positions (i, j) only** (two loops), take the patch `(N, C_in, kh, kw)` at each position, and use `einsum('nckl,ockl->no')` to sum over C_in, kh, kw. Seven nested loops are too slow and easy to get wrong.
- Patch slicing with dilation: `xp[:, :, hs : hs + d*(kh-1) + 1 : d, ...]`

⚠️ **Common pitfalls**
- Forgetting to pad first; padding is **p on each side**
- bias must be reshaped to `(1, C_out, 1, 1)` to broadcast correctly
- Use `x.new_zeros` to keep dtype/device consistent
'''),
    ex(r'''
def conv2d_naive(x, w, b=None, stride=1, padding=0, dilation=1):
    """Naive conv2d (cross-correlation), loops over output positions only.
    x: (N, C_in, H, W); w: (C_out, C_in, kh, kw); b: (C_out,) or None.
    Returns (N, C_out, H_out, W_out). Must match F.conv2d.
    """
    # TODO
    raise NotImplementedError
''', r'''
def conv2d_naive(x, w, b=None, stride=1, padding=0, dilation=1):
    """Naive conv2d (cross-correlation), loops over output positions only.
    x: (N, C_in, H, W); w: (C_out, C_in, kh, kw); b: (C_out,) or None.
    Returns (N, C_out, H_out, W_out). Must match F.conv2d.
    """
    N, C_in, H, W = x.shape
    C_out, C_in_w, kh, kw = w.shape
    assert C_in == C_in_w, "channel mismatch"
    s, p, d = stride, padding, dilation
    Ho = (H + 2 * p - d * (kh - 1) - 1) // s + 1
    Wo = (W + 2 * p - d * (kw - 1) - 1) // s + 1
    xp = F.pad(x, (p, p, p, p))
    out = x.new_zeros(N, C_out, Ho, Wo)
    for i in range(Ho):
        for j in range(Wo):
            hs, ws = i * s, j * s
            patch = xp[:, :, hs: hs + d * (kh - 1) + 1: d, ws: ws + d * (kw - 1) + 1: d]  # (N, C_in, kh, kw)
            out[:, :, i, j] = torch.einsum("nckl,ockl->no", patch, w)
    if b is not None:
        out = out + b.view(1, -1, 1, 1)
    return out
'''),
    code(r'''
# tests
for (s, p, d) in [(1, 0, 1), (1, 1, 1), (2, 1, 1), (2, 2, 2), (3, 0, 1)]:
    x = torch.randn(2, 3, 9, 8)
    w = torch.randn(4, 3, 3, 2)
    b = torch.randn(4)
    ref = F.conv2d(x, w, b, stride=s, padding=p, dilation=d)
    out = conv2d_naive(x, w, b, stride=s, padding=p, dilation=d)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert close(out, ref, atol=1e-4), (s, p, d)
# 1x1 conv == per-pixel linear layer over channels
x = torch.randn(2, 5, 4, 4); w = torch.randn(7, 5, 1, 1)
assert close(conv2d_naive(x, w), torch.einsum("nchw,oc->nohw", x, w[:, :, 0, 0]), atol=1e-5)
print("✅ conv2d_naive")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. im2col + matmul (one of the ways it is actually done in industry)

Idea: flatten the patch corresponding to each output position into a column → convolution becomes one big GEMM.

- `F.unfold(x, kernel_size, dilation, padding, stride)` returns `(N, C_in*kh*kw, L)`, $L = H_{out} W_{out}$
- The row order is **C outermost, then kh, then kw** (consistent with the flattening order of `w.view(C_out, -1)`!)
- Convolution = `w.view(C_out, C_in*kh*kw) @ cols` → `(N, C_out, L)` → `view(N, C_out, H_out, W_out)`

**Why this is exactly the conv (equivalence proof).** Let $K = C_{in} k_h k_w$. Define a row index $r(c,a,e) = c\,k_h k_w + a\,k_w + e$ and a column index $l(i,j) = i\,W_{out} + j$ (both row-major, which is what `view` / `reshape` produce). Define
$$
\text{cols}_n[r(c,a,e),\ l(i,j)] = X_{pad}[n, c,\ i s + a d,\ j s + e d], \qquad W_{mat}[o,\ r(c,a,e)] = W[o,c,a,e].
$$
Then
$$
(W_{mat}\,\text{cols}_n)[o, l(i,j)] = \sum_{r=0}^{K-1} W_{mat}[o,r]\,\text{cols}_n[r, l(i,j)] = \sum_{c,a,e} W[o,c,a,e]\,X_{pad}[n,c,is+ad,js+ed] = Y[n,o,i,j] - b[o],
$$
because $r \mapsto (c,a,e)$ is a bijection from $\{0..K-1\}$ to the index triples. So $Y_n = W_{mat}\,\text{cols}_n + b\mathbf 1^\top$, a $(C_{out}\times K)\cdot(K\times L)$ GEMM per sample. Two facts follow: the row order of `cols` **must** match the flattening order of `w` (otherwise you sum products of mismatched weights and pixels, with no error raised), and $\text{cols}_n$ is a **linear** function of $X_n$ (each entry copies one input pixel or a padding zero), which Section 5 uses.

**A clever way to hand-write im2col**: don't loop over output positions; loop over the **kernel offsets (a, e)** instead (only kh·kw iterations), and each time use a strided slice to grab all output positions at once:

```
sl = xp[:, :, a*d : a*d + s*(Ho-1) + 1 : s,  e*d : e*d + s*(Wo-1) + 1 : s]   # (N, C, Ho, Wo)
```
Then `stack(dim=2)` → `(N, C, kh*kw, Ho, Wo)` → `reshape(N, C*kh*kw, Ho*Wo)`.

**Memory cost**: `cols` has $C_{in} k_h k_w \cdot H_{out} W_{out}$ entries per sample versus $C_{in} H W$ for the input, a ratio of $k_h k_w\,\frac{H_{out}W_{out}}{HW} \approx k_h k_w / s^2$ (9x for a 3×3 stride-1 "same" conv), because every pixel is copied once per window that contains it. This is why production libraries also use implicit GEMM (build the patches on the fly in on-chip memory), Winograd or FFT algorithms.

> 🗣️ **How to say it in the interview**: "I'll lower the convolution to a matrix multiply. Unfold gives me a matrix of shape N by C_in times kh times kw by L, where L is the number of output positions. The weight flattened to C_out by C_in kh kw multiplies it, and I reshape L back to H_out by W_out."
'''),
    ex(r'''
def im2col_manual(x, kh, kw, stride=1, padding=0, dilation=1):
    """Manual im2col matching F.unfold exactly.
    x: (N, C, H, W) -> (N, C*kh*kw, Ho*Wo), row order: c major, then a (kh), then e (kw).
    Hint: loop over kernel offsets (kh*kw iterations), not over output positions.
    """
    # TODO
    raise NotImplementedError
''', r'''
def im2col_manual(x, kh, kw, stride=1, padding=0, dilation=1):
    """Manual im2col matching F.unfold exactly.
    x: (N, C, H, W) -> (N, C*kh*kw, Ho*Wo), row order: c major, then a (kh), then e (kw).
    Hint: loop over kernel offsets (kh*kw iterations), not over output positions.
    """
    N, C, H, W = x.shape
    s, p, d = stride, padding, dilation
    Ho = (H + 2 * p - d * (kh - 1) - 1) // s + 1
    Wo = (W + 2 * p - d * (kw - 1) - 1) // s + 1
    xp = F.pad(x, (p, p, p, p))
    slices = []
    for a in range(kh):
        for e in range(kw):
            sl = xp[:, :, a * d: a * d + s * (Ho - 1) + 1: s, e * d: e * d + s * (Wo - 1) + 1: s]
            slices.append(sl)  # (N, C, Ho, Wo)
    cols = torch.stack(slices, dim=2)  # (N, C, kh*kw, Ho, Wo)
    return cols.reshape(N, C * kh * kw, Ho * Wo)
'''),
    code(r'''
# tests
for (kh, kw, s, p, d) in [(3, 3, 1, 1, 1), (2, 3, 2, 0, 1), (3, 3, 2, 2, 2), (1, 1, 1, 0, 1)]:
    x = torch.randn(2, 3, 10, 9)
    ref = F.unfold(x, (kh, kw), dilation=d, padding=p, stride=s)
    out = im2col_manual(x, kh, kw, s, p, d)
    assert same_values(out, ref), (kh, kw, s, p, d)
print("✅ im2col_manual matches F.unfold")
'''),
    ex(r'''
def conv2d_im2col(x, w, b=None, stride=1, padding=0, dilation=1):
    """conv2d via F.unfold + matmul.
    x: (N, C_in, H, W); w: (C_out, C_in, kh, kw); b: (C_out,) or None -> (N, C_out, Ho, Wo).
    """
    # TODO
    raise NotImplementedError
''', r'''
def conv2d_im2col(x, w, b=None, stride=1, padding=0, dilation=1):
    """conv2d via F.unfold + matmul.
    x: (N, C_in, H, W); w: (C_out, C_in, kh, kw); b: (C_out,) or None -> (N, C_out, Ho, Wo).
    """
    N, C_in, H, W = x.shape
    C_out, _, kh, kw = w.shape
    Ho = (H + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    Wo = (W + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    cols = F.unfold(x, (kh, kw), dilation=dilation, padding=padding, stride=stride)  # (N, C_in*kh*kw, L)
    out = w.reshape(C_out, -1) @ cols                                                # (N, C_out, L)
    if b is not None:
        out = out + b.view(1, -1, 1)
    return out.view(N, C_out, Ho, Wo)
'''),
    code(r'''
# tests
for (s, p, d) in [(1, 0, 1), (1, 1, 1), (2, 1, 1), (2, 2, 2)]:
    x = torch.randn(3, 4, 11, 10); w = torch.randn(6, 4, 3, 3); b = torch.randn(6)
    ref = F.conv2d(x, w, b, stride=s, padding=p, dilation=d)
    assert close(conv2d_im2col(x, w, b, s, p, d), ref, atol=1e-4)
    assert close(conv2d_im2col(x, w, None, s, p, d), F.conv2d(x, w, None, s, p, d), atol=1e-4)
print("✅ conv2d_im2col")
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Groups and depthwise conv

`groups=G`: split both C_in and C_out into G parts; the outputs of group g only see the inputs of group g.
- weight shape: `(C_out, C_in // G, kh, kw)` (note the second dim is **C_in/G**)
- Formally, with $C_g = C_{in}/G$ and output channel $o$ belonging to group $g(o) = \lfloor o / (C_{out}/G) \rfloor$:
  $Y[n,o,i,j] = b[o] + \sum_{c'=0}^{C_g-1}\sum_{a,e} X_{pad}[n,\ g(o) C_g + c',\ is+ad,\ js+ed]\,W[o,c',a,e]$.
  The dot product per output element has length $C_g k_h k_w$ instead of $C_{in}k_hk_w$, so the parameter count and MACs both become $1/G$ of the ungrouped conv (same $C_{in}, C_{out}$). Equivalently, the full $C_{out}\times C_{in}$ channel-mixing matrix is block-diagonal with $G$ blocks.
- **depthwise**: `G = C_in` (usually `C_out = C_in` or `C_out = m·C_in`). **depthwise-separable** = depthwise 3×3 + pointwise 1×1 (MobileNet)

Implementing it with unfold: the rows of `cols` are C-major, so simply `view(N, G, (C_in/G)*kh*kw, L)` splits the channels into groups;
weight `view(G, C_out/G, -1)`; then `einsum('gok,ngkl->ngol')`.

⚠️ **Common pitfalls**: requires `C_in % G == 0` and `C_out % G == 0`; the output channels of group g are **contiguous**, `[g*C_out/G, (g+1)*C_out/G)`.
'''),
    ex(r'''
def conv2d_grouped(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    """Grouped conv2d via unfold + batched matmul (no Python loop over groups needed).
    x: (N, C_in, H, W); w: (C_out, C_in // groups, kh, kw); b: (C_out,) or None.
    Returns (N, C_out, Ho, Wo); must match F.conv2d(..., groups=groups).
    """
    # TODO
    raise NotImplementedError
''', r'''
def conv2d_grouped(x, w, b=None, stride=1, padding=0, dilation=1, groups=1):
    """Grouped conv2d via unfold + batched matmul (no Python loop over groups needed).
    x: (N, C_in, H, W); w: (C_out, C_in // groups, kh, kw); b: (C_out,) or None.
    Returns (N, C_out, Ho, Wo); must match F.conv2d(..., groups=groups).
    """
    N, C_in, H, W = x.shape
    C_out, Cg, kh, kw = w.shape
    G = groups
    assert C_in % G == 0 and C_out % G == 0 and Cg == C_in // G
    Ho = (H + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    Wo = (W + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    cols = F.unfold(x, (kh, kw), dilation=dilation, padding=padding, stride=stride)  # (N, C_in*kh*kw, L)
    L = cols.shape[-1]
    cols = cols.view(N, G, Cg * kh * kw, L)
    wg = w.reshape(G, C_out // G, Cg * kh * kw)
    out = torch.einsum("gok,ngkl->ngol", wg, cols).reshape(N, C_out, L)
    if b is not None:
        out = out + b.view(1, -1, 1)
    return out.view(N, C_out, Ho, Wo)
'''),
    code(r'''
# tests
for (C_in, C_out, G) in [(4, 6, 1), (4, 6, 2), (6, 6, 3), (8, 8, 8), (4, 8, 4)]:   # last two: depthwise
    x = torch.randn(2, C_in, 9, 9); w = torch.randn(C_out, C_in // G, 3, 3); b = torch.randn(C_out)
    for (s, p) in [(1, 1), (2, 0)]:
        ref = F.conv2d(x, w, b, stride=s, padding=p, groups=G)
        assert close(conv2d_grouped(x, w, b, s, p, 1, G), ref, atol=1e-4), (C_in, C_out, G, s, p)
# depthwise-separable param count vs full conv
C, k = 64, 3
full = nn.Conv2d(C, C, k, bias=False); dw = nn.Conv2d(C, C, k, groups=C, bias=False); pw = nn.Conv2d(C, C, 1, bias=False)
n_full = sum(p.numel() for p in full.parameters()); n_sep = sum(p.numel() for m in (dw, pw) for p in m.parameters())
print(f"full 3x3: {n_full}, depthwise-separable: {n_sep}  (ratio {n_full / n_sep:.1f}x)")
assert n_sep == C * k * k + C * C
print("✅ conv2d_grouped / depthwise")
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. Conv2d backward (dX, dW, db)

**Setup.** $L$ is a scalar loss, $G = \partial L/\partial Y$ has the shape of $Y$, `(N, C_out, Ho, Wo)`, and we want $dX = \partial L/\partial X$, $dW$, $db$. Since $Y$ is linear in each of $X$, $W$, $b$ separately, every gradient is a sum over the output elements that the variable touches: $\partial L/\partial \theta = \sum_{y} G[y]\,\partial y/\partial \theta$.

**db**: $b[o]$ is added to every $Y[n,o,i,j]$ with coefficient 1, so $db[o] = \sum_{n,i,j} G[n,o,i,j]$ → `G.sum((0,2,3))`.

**dW (a correlation of the input with $G$)**: in the im2col view (Section 3), $Y_n = W_{mat}\, \text{cols}_n + b\mathbf 1^\top$ with $W_{mat}\in\mathbb R^{C_{out}\times K}$, $\text{cols}_n \in \mathbb R^{K\times L}$. For a matrix product $Y = W C$, $\partial Y[o,l]/\partial W[o',r] = \delta_{oo'} C[r,l]$, hence $\partial L/\partial W[o,r] = \sum_l G[o,l]\, C[r,l]$, i.e. $G C^\top$. The same weights are used for every sample, so the per-sample contributions add:
$$dW_{mat} = \sum_n G_n\, \text{cols}_n^\top \quad\Rightarrow\quad \texttt{einsum('nol,nkl->ok')}.$$
Element-wise this reads $dW[o,c,a,e] = \sum_{n,i,j} G[n,o,i,j]\,X_{pad}[n,c,is+ad,js+ed]$: a cross-correlation of $X_{pad}$ with $G$ used as the "kernel" (taps spaced by $s$ because of the stride).

**dX, matrix view**: by the same rule, $d\text{cols}_n = W_{mat}^\top G_n$ ($K\times L$). Then $\text{cols}_n = U X_n$ for a fixed 0/1 matrix $U$ (each row of $U$ selects one pixel, or nothing for a padding zero), so $dX_n = U^\top d\text{cols}_n$. Applying $U^\top$ means: send every entry of $d\text{cols}$ back to the pixel it was copied from and **sum** the contributions of all windows that contain that pixel. That is `F.fold` (col2im).

**dX, index view (where the flipped kernel comes from).** Take 1D, one channel, $d=1$, $p=0$ to keep indices short: $Y[i] = \sum_{a=0}^{k-1} W[a]\,X[is+a]$. Pixel $X[u]$ appears in output $i$ with tap $a = u - is$ whenever $0 \le u - is \le k-1$, so
$$dX[u] = \sum_{i:\ 0\le u-is\le k-1} G[i]\, W[u - is].$$
- **Stride 1**: $dX[u] = \sum_{a} G[u-a]\,W[a]$. Substitute $a' = k-1-a$ and define $\tilde W[a'] = W[k-1-a']$ (the flipped kernel): $dX[u] = \sum_{a'} G[u-(k-1)+a']\,\tilde W[a']$. With $G_{full}$ = $G$ zero-padded by $k-1$ on both sides, $G_{full}[m] = G[m-(k-1)]$, this is $dX[u] = \sum_{a'} G_{full}[u + a']\,\tilde W[a']$: a **"full" cross-correlation of $G$ with the flipped kernel**, whose output length is $H_{out} + 2(k-1) - k + 1 = H_{out}+k-1 = H$. ✓.
- **Stride $s$**: define $G_\uparrow$ by inserting $s-1$ zeros between consecutive entries of $G$ ($G_\uparrow[is] = G[i]$, zero elsewhere). Then $\sum_{i} G[i]\,W[u-is] = \sum_m G_\uparrow[m]\,W[u-m]$, which is the stride-1 case applied to $G_\uparrow$.
- **Channels**: $Y[o] = \sum_c W[o,c]\star X[c]$ gives $dX[c] = \sum_o (\text{full correlation of } G[o] \text{ with flipped } W[o,c])$, i.e. a conv whose weight is $W$ flipped spatially with its in/out axes **swapped**, `w.flip(-2,-1).transpose(0,1)`.
- **Padding $p$**: the derivation gives the gradient w.r.t. $X_{pad}$; the gradient w.r.t. $X$ is that tensor with $p$ entries cropped from each side. **Dilation $d$**: replace the kernel offsets $a$ by $a d$ (the flipped kernel is dilated too).

This recipe (zero-insert $G$, pad by $k-1$, correlate with the flipped, axis-swapped kernel, crop $p$) is by definition the **transposed convolution** of Section 6: `F.conv_transpose2d(G, w, stride, padding, output_padding, dilation)`.

**`output_padding`.** The transposed conv only knows $H_{out}$, and many $H$ give the same $H_{out}$ (step 5 of Section 1). The input positions after the last window receive zero gradient and must be appended explicitly:
$$op = H - \big[(H_{out}-1)s - 2p + d(k-1) + 1\big] = (H + 2p - k_{eff}) - s\Big\lfloor \tfrac{H+2p-k_{eff}}{s}\Big\rfloor = (H + 2p - k_{eff}) \bmod s,$$
so $0 \le op < s$, and $op = 0$ whenever $s = 1$.

> 🗣️ **How to say it in the interview**: "The gradient w.r.t. the input of a convolution is a transposed convolution of the upstream gradient with the same weights. The gradient w.r.t. the weights is a correlation between the input and the upstream gradient, which in im2col form is just G times cols transposed, summed over the batch. I'll verify both against autograd in float64."

⚠️ **Common pitfalls**: forgetting `output_padding` when stride > 1, so dX's shape is short by a row or two; forgetting to sum dW over the batch.
'''),
    ex(r'''
def conv2d_backward(x, w, grad_out, stride=1, padding=0, dilation=1):
    """Gradients of y = F.conv2d(x, w, b, stride, padding, dilation) given grad_out = dL/dy.
    x: (N, C_in, H, W); w: (C_out, C_in, kh, kw); grad_out: (N, C_out, Ho, Wo).
    Returns (dx, dw, db) with shapes of x, w, and (C_out,).
    dx: use F.conv_transpose2d (compute output_padding!). dw: unfold + einsum.
    """
    # TODO
    raise NotImplementedError
''', r'''
def conv2d_backward(x, w, grad_out, stride=1, padding=0, dilation=1):
    """Gradients of y = F.conv2d(x, w, b, stride, padding, dilation) given grad_out = dL/dy.
    x: (N, C_in, H, W); w: (C_out, C_in, kh, kw); grad_out: (N, C_out, Ho, Wo).
    Returns (dx, dw, db) with shapes of x, w, and (C_out,).
    dx: use F.conv_transpose2d (compute output_padding!). dw: unfold + einsum.
    """
    N, C_in, H, W = x.shape
    C_out, _, kh, kw = w.shape
    Ho, Wo = grad_out.shape[-2:]
    s, p, d = stride, padding, dilation
    op_h = H - ((Ho - 1) * s - 2 * p + d * (kh - 1) + 1)
    op_w = W - ((Wo - 1) * s - 2 * p + d * (kw - 1) + 1)
    dx = F.conv_transpose2d(grad_out, w, stride=s, padding=p, output_padding=(op_h, op_w), dilation=d)
    cols = F.unfold(x, (kh, kw), dilation=d, padding=p, stride=s)        # (N, C_in*kh*kw, L)
    g = grad_out.reshape(N, C_out, -1)                                     # (N, C_out, L)
    dw = torch.einsum("nol,nkl->ok", g, cols).view_as(w)
    db = grad_out.sum(dim=(0, 2, 3))
    return dx, dw, db
'''),
    code(r'''
# tests: compare with autograd in float64
for (H, W, k, s, p, d) in [(7, 7, 3, 1, 1, 1), (8, 9, 3, 2, 1, 1), (10, 10, 3, 3, 0, 1), (9, 8, 2, 2, 2, 2)]:
    x = torch.randn(2, 3, H, W, dtype=torch.float64, requires_grad=True)
    w = torch.randn(4, 3, k, k, dtype=torch.float64, requires_grad=True)
    b = torch.randn(4, dtype=torch.float64, requires_grad=True)
    y = F.conv2d(x, w, b, stride=s, padding=p, dilation=d)
    G = torch.randn_like(y)
    (y * G).sum().backward()
    dx, dw, db = conv2d_backward(x.detach(), w.detach(), G, s, p, d)
    assert dx.shape == x.shape, (dx.shape, x.shape)
    assert_close(dx, x.grad); assert_close(dw, w.grad); assert_close(db, b.grad)
print("✅ conv2d_backward matches autograd (float64)")
'''),
    code(r'''
# worked example: dX via matmul + col2im (F.fold) is the same thing as conv_transpose2d
x = torch.randn(2, 3, 9, 9, dtype=torch.float64); w = torch.randn(5, 3, 3, 3, dtype=torch.float64)
s, p = 2, 1
y = F.conv2d(x, w, stride=s, padding=p); G = torch.randn_like(y)
dcols = w.reshape(5, -1).T @ G.reshape(2, 5, -1)                          # (N, C_in*k*k, L)
dx_fold = F.fold(dcols, (9, 9), (3, 3), padding=p, stride=s)              # overlaps are summed
dx_ct, _, _ = conv2d_backward(x, w, G, s, p)
print("fold vs conv_transpose max diff:", (dx_fold - dx_ct).abs().max().item())
assert_close(dx_fold, dx_ct)
'''),
    code(r'''
# worked example of the index derivation (1D, one channel, d = 1, p = 0)
w1 = torch.tensor([[[1.0, 2.0, 3.0]]], dtype=torch.float64)        # k = 3, asymmetric so the flip matters
# stride 1: dX = "full" correlation of G (padded by k-1 = 2 on both sides) with the FLIPPED kernel
x1 = torch.randn(1, 1, 7, dtype=torch.float64, requires_grad=True)
y1 = F.conv1d(x1, w1); G1 = torch.randn_like(y1)                     # H_out = 7 - 3 + 1 = 5
(y1 * G1).sum().backward()
assert_close(F.conv1d(F.pad(G1, (2, 2)), w1.flip(-1)), x1.grad)
assert not is_close(F.conv1d(F.pad(G1, (2, 2)), w1), x1.grad)       # without the flip it is wrong
# stride 2: H = 8 -> H_out = floor((8 - 3) / 2) + 1 = 3, op = (8 - 3) mod 2 = 1
x2 = torch.randn(1, 1, 8, dtype=torch.float64, requires_grad=True)
y2 = F.conv1d(x2, w1, stride=2); G2 = torch.randn_like(y2)
(y2 * G2).sum().backward()
G_up = torch.zeros(1, 1, (3 - 1) * 2 + 1, dtype=torch.float64); G_up[..., ::2] = G2   # zero-insertion
dx2 = F.conv1d(F.pad(G_up, (2, 2 + 1)), w1.flip(-1))                # pad k-1 (+ op on the right)
print("dX (stride 2) :", dx2.flatten().tolist())
print("autograd      :", x2.grad.flatten().tolist())
assert_close(dx2, x2.grad)
print("✅ dX = zero-insert + full correlation with the flipped kernel")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. Transposed convolution ("deconv", upsampling)

**Definition (the adjoint).** Fix $k, s, p, d$ and the sizes. The conv $x \mapsto \text{conv}(x)$ (no bias) is linear, so it is a matrix $K \in \mathbb R^{(C_{out}H_{out}W_{out}) \times (C_{in}HW)}$ acting on the flattened input. The **transposed convolution** with the same weight tensor and hyper-parameters is the linear map $y \mapsto K^\top y$. Equivalently, it is the unique linear map $\text{conv}^\top$ with
$$\langle \text{conv}(x),\, y\rangle = \langle x,\, \text{conv}^\top(y)\rangle \quad \text{for all } x, y,$$
which the test below checks numerically. Three consequences:
1. It is **not** the inverse of conv: $K^\top K \ne I$ in general. It maps an output-shaped tensor back to an input-*shaped* tensor; that is why it is used for upsampling.
2. Its formula is the dX computation of Section 5 with $G$ replaced by the input $y$ (because $dX = K^\top G$). So it needs no new derivation: zero-insertion, padding by $k_{eff}-1-p$, flipped and axis-swapped kernel.
3. Its weight tensor is stored with the shape of the conv it is the transpose of, `(C_in_of_transposed, C_out_of_transposed, kh, kw)` = `(C_out_conv, C_in_conv, kh, kw)`. That is why `ConvTranspose2d` weights are `(C_in, C_out/G, kh, kw)`, the opposite of `Conv2d`.

**Output size** (invert the conv formula; `output_padding` resolves the ambiguity). We need the input length $H'$ of a conv that maps $H'$ to $H$ (the transposed conv's input length). From Section 1, $H = \lfloor (H' + 2p - k_{eff})/s\rfloor + 1$ holds iff $(H-1)s \le H' + 2p - k_{eff} \le (H-1)s + s - 1$. So the admissible values are
$$H_{out} = H' = (H-1)s - 2p + d(k-1) + 1 + op,\qquad op \in \{0, \dots, s-1\}$$
(PyTorch enforces $op < \max(s, d)$). For $s=1$ the answer is unique.

**Implementing from scratch (dilation=1)**: transposed conv = "insert $s-1$ zeros between input pixels" + "pad $k-1-p$ on both sides" + "run a stride-1 conv with the **flipped** kernel with **in/out swapped**". (This is the Section 5 recipe; the padding is $k-1-p$ because "pad by $k-1$, then crop $p$" is the same as padding by $k-1-p$ directly, which is why the code assumes $p \le k-1$.)
1. zero-insertion: `xu = zeros(N, C_in, (H-1)s+1, (W-1)s+1); xu[..., ::s, ::s] = x`
2. pad: left/top $k-1-p$, right/bottom $k-1-p+op$
3. kernel: the shape of `w` is `(C_in, C_out, kh, kw)` (note it is the opposite of conv!) → `w.flip(-2,-1).transpose(0,1)` gives `(C_out, C_in, kh, kw)`
4. `conv2d(xu_pad, w_conv, b)`, stride 1

Another view (the same map, read row by row of $K^\top$): each input pixel $y[i]$ "stamps" $y[i]\cdot w$ (scatter-add) onto the output, starting at position $is - p$, so the stride sets the spacing between stamps and overlaps add up. In 1D, ignoring the borders, output position $u$ receives a contribution from tap $a$ of input $i$ iff $u + p = is + a$, so the number of stamps covering $u$ is $\#\{a \in [0,k) : a \equiv u+p \pmod s\}$, which equals $\lceil k/s\rceil$ for some residues of $u$ mod $s$ and $\lfloor k/s\rfloor$ for the others. It is the same for every $u$ **iff $s$ divides $k$**. Otherwise even a constant input produces a periodic pattern with period $s$: the **checkerboard artifact** (in 2D the pattern is the product of the two 1D patterns). Making $k$ divisible by $s$ removes the uneven overlap, but learned weights can still produce the pattern, so many generative models switch to **nearest/bilinear upsample + conv** or **pixel shuffle**.
'''),
    ex(r'''
def conv_transpose_out_size(H, k, s=1, p=0, op=0, d=1):
    """Output length of conv_transpose2d along one dim."""
    # TODO
    raise NotImplementedError


def conv_transpose2d_scratch(x, w, b=None, stride=1, padding=0, output_padding=0):
    """Transposed conv via zero-insertion + padding + flipped-kernel stride-1 conv (dilation=1).
    x: (N, C_in, H, W); w: (C_in, C_out, kh, kw)  <-- note layout; b: (C_out,) or None.
    Assume padding <= k - 1. Must match F.conv_transpose2d.
    You may use your conv2d_im2col (or F.conv2d) for the final stride-1 conv.
    """
    # TODO
    raise NotImplementedError
''', r'''
def conv_transpose_out_size(H, k, s=1, p=0, op=0, d=1):
    """Output length of conv_transpose2d along one dim."""
    return (H - 1) * s - 2 * p + d * (k - 1) + op + 1


def conv_transpose2d_scratch(x, w, b=None, stride=1, padding=0, output_padding=0):
    """Transposed conv via zero-insertion + padding + flipped-kernel stride-1 conv (dilation=1).
    x: (N, C_in, H, W); w: (C_in, C_out, kh, kw)  <-- note layout; b: (C_out,) or None.
    Assume padding <= k - 1. Must match F.conv_transpose2d.
    You may use your conv2d_im2col (or F.conv2d) for the final stride-1 conv.
    """
    N, C_in, H, W = x.shape
    _, C_out, kh, kw = w.shape
    s, op = stride, output_padding
    xu = x.new_zeros(N, C_in, (H - 1) * s + 1, (W - 1) * s + 1)
    xu[:, :, ::s, ::s] = x
    ph, pw = kh - 1 - padding, kw - 1 - padding
    assert ph >= 0 and pw >= 0
    xu = F.pad(xu, (pw, pw + op, ph, ph + op))
    w_conv = w.flip(-2, -1).transpose(0, 1)          # (C_out, C_in, kh, kw)
    return conv2d_im2col(xu, w_conv, b)
'''),
    code(r'''
# tests
assert conv_transpose_out_size(16, 4, 2, 1) == 32          # classic DCGAN 2x upsampling
assert conv_transpose_out_size(7, 3, 2, 1, 1) == 14
for (H, k, s, p, op) in [(5, 3, 1, 0, 0), (5, 3, 2, 1, 0), (5, 3, 2, 1, 1), (4, 4, 2, 1, 0), (6, 5, 3, 2, 2)]:
    x = torch.randn(2, 3, H, H + 1); w = torch.randn(3, 4, k, k); b = torch.randn(4)
    ref = F.conv_transpose2d(x, w, b, stride=s, padding=p, output_padding=op)
    out = conv_transpose2d_scratch(x, w, b, s, p, op)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    assert out.shape[-2] == conv_transpose_out_size(H, k, s, p, op)
    assert close(out, ref, atol=1e-4), (H, k, s, p, op)
# conv_transpose is the adjoint of conv: <conv(x), y> == <x, conv_T(y)>
x = torch.randn(1, 3, 8, 8, dtype=torch.float64); w = torch.randn(5, 3, 3, 3, dtype=torch.float64)
y = torch.randn(1, 5, 4, 4, dtype=torch.float64)
lhs = (F.conv2d(x, w, stride=2, padding=1) * y).sum()
rhs = (x * F.conv_transpose2d(y, w, stride=2, padding=1, output_padding=1)).sum()
assert_close(lhs, rhs)
print("✅ conv_transpose2d_scratch (and adjointness)")
'''),
    code(r'''
# worked example: stamp counts of a 1D transposed conv (all-ones input and kernel, no padding)
ones = torch.ones(1, 1, 6)
for k, s in [(3, 2), (4, 2), (3, 3)]:
    cover = F.conv_transpose1d(ones, torch.ones(1, 1, k), stride=s)[0, 0]
    interior = cover[k: -k].tolist()                                   # away from the borders
    print(f"k={k}, s={s}: interior stamp counts {interior}")
    assert (len(set(interior)) == 1) == (k % s == 0)                   # uniform iff s divides k
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. Pooling (max / avg / global) and max-pool backward

- **max pool**: first `F.pad(value=-inf)` (PyTorch's max-pool padding is equivalent to $-\infty$, not 0!) → `F.unfold` → `view(N, C, k*k, L).max(dim=2)`
- **avg pool** (`count_include_pad=True` by default): zero padding, divide by $k^2$
- **global average pool**: `x.mean(dim=(-2, -1))` → `(N, C)`; works for any resolution, so classification heads often use it
- **max-pool backward**: the gradient is only **routed** to the argmax of each window; when windows overlap ($k > s$) the same input may receive several gradients, which must be **accumulated** → `scatter` into `(N, C, k*k, L)` then `F.fold` (col2im sums automatically)

**Why routing to the argmax is the gradient.** For one window with entries $x_1,\dots,x_m$ ($m = k^2$), $y = \max_q x_q$. If the maximum is attained at a unique index $q^*$, then in a small neighbourhood of $x$ the same index stays the maximum, so $y = x_{q^*}$ there and $\partial y/\partial x_q = \mathbb 1[q = q^*]$. Each input pixel $u$ may belong to several windows $l$, so by the chain rule $dX[u] = \sum_{l:\ u \in \text{window}(l)} G[l]\,\mathbb 1[u = \text{argmax}(l)]$, which is "scatter into the argmax slot, then col2im-sum". At ties the max is not differentiable; PyTorch returns a subgradient that sends the whole gradient to one of the tied entries, which is why the tests use continuous random inputs. Average pooling is linear: $y = \frac1{k^2}\sum_q x_q$ gives $\partial y/\partial x_q = 1/k^2$ for every entry of the window (with `count_include_pad=True`).

**Why $-\infty$ padding for max.** Padding must not change the result for windows that contain at least one real pixel. The identity element of $\max$ is $-\infty$ ($\max(a, -\infty) = a$), just as 0 is the identity of a sum. A zero pad is only correct when the real entries of the window are $\ge 0$.

⚠️ **Common pitfalls**
- The padding built into `F.unfold` is 0 — wrong for max pool (an all-negative input would pick the 0)
- Tie-breaking in max pool: PyTorch takes the first maximum; in tests use continuous random numbers to avoid ties
- The semantics of `count_include_pad` in avg pool: whether edge windows divide by $k^2$ or by the number of valid pixels
'''),
    ex(r'''
def maxpool2d(x, k, s=None, p=0):
    """Max pool via unfold. x: (N, C, H, W) -> (N, C, Ho, Wo). s defaults to k. Padding acts as -inf."""
    # TODO
    raise NotImplementedError


def avgpool2d(x, k, s=None, p=0):
    """Avg pool via unfold, count_include_pad=True (zero padding, divide by k*k). s defaults to k."""
    # TODO
    raise NotImplementedError


def global_avg_pool(x):
    """(N, C, H, W) -> (N, C)."""
    # TODO
    raise NotImplementedError
''', r'''
def maxpool2d(x, k, s=None, p=0):
    """Max pool via unfold. x: (N, C, H, W) -> (N, C, Ho, Wo). s defaults to k. Padding acts as -inf."""
    s = s or k
    N, C, H, W = x.shape
    Ho = (H + 2 * p - k) // s + 1
    Wo = (W + 2 * p - k) // s + 1
    xp = F.pad(x, (p, p, p, p), value=float("-inf"))
    cols = F.unfold(xp, k, stride=s).view(N, C, k * k, Ho * Wo)
    return cols.max(dim=2).values.view(N, C, Ho, Wo)


def avgpool2d(x, k, s=None, p=0):
    """Avg pool via unfold, count_include_pad=True (zero padding, divide by k*k). s defaults to k."""
    s = s or k
    N, C, H, W = x.shape
    Ho = (H + 2 * p - k) // s + 1
    Wo = (W + 2 * p - k) // s + 1
    cols = F.unfold(x, k, padding=p, stride=s).view(N, C, k * k, Ho * Wo)
    return cols.mean(dim=2).view(N, C, Ho, Wo)


def global_avg_pool(x):
    """(N, C, H, W) -> (N, C)."""
    return x.mean(dim=(-2, -1))
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 9, 10)
for (k, s, p) in [(2, None, 0), (3, 2, 1), (3, 1, 1), (2, 3, 0)]:
    assert close(maxpool2d(x, k, s, p), F.max_pool2d(x, k, s, p)), (k, s, p)
    assert close(avgpool2d(x, k, s, p), F.avg_pool2d(x, k, s, p)), (k, s, p)
neg = -torch.rand(1, 1, 4, 4) - 1.0            # all negative: zero padding would be wrong for max pool
assert close(maxpool2d(neg, 3, 1, 1), F.max_pool2d(neg, 3, 1, 1))
assert close(global_avg_pool(x), F.adaptive_avg_pool2d(x, 1).flatten(1))
print("✅ maxpool2d / avgpool2d / global_avg_pool")
'''),
    ex(r'''
def maxpool2d_backward(x, grad_out, k, s=None):
    """Gradient of F.max_pool2d(x, k, s) (no padding) w.r.t. x.
    x: (N, C, H, W); grad_out: (N, C, Ho, Wo). Route each grad to its window's argmax;
    overlapping windows accumulate. Hint: unfold -> argmax -> scatter -> F.fold.
    """
    # TODO
    raise NotImplementedError
''', r'''
def maxpool2d_backward(x, grad_out, k, s=None):
    """Gradient of F.max_pool2d(x, k, s) (no padding) w.r.t. x.
    x: (N, C, H, W); grad_out: (N, C, Ho, Wo). Route each grad to its window's argmax;
    overlapping windows accumulate. Hint: unfold -> argmax -> scatter -> F.fold.
    """
    s = s or k
    N, C, H, W = x.shape
    cols = F.unfold(x, k, stride=s).view(N, C, k * k, -1)       # (N, C, k*k, L)
    L = cols.shape[-1]
    idx = cols.argmax(dim=2, keepdim=True)                       # (N, C, 1, L)
    g = torch.zeros_like(cols).scatter_(2, idx, grad_out.reshape(N, C, 1, L))
    return F.fold(g.view(N, C * k * k, L), (H, W), k, stride=s)  # sums overlaps
'''),
    code(r'''
# tests vs autograd (float64), including overlapping windows (k > s)
for (H, W, k, s) in [(8, 8, 2, 2), (9, 7, 3, 2), (6, 6, 3, 1)]:
    x = torch.randn(2, 3, H, W, dtype=torch.float64, requires_grad=True)
    y = F.max_pool2d(x, k, s)
    G = torch.randn_like(y)
    (y * G).sum().backward()
    dx = maxpool2d_backward(x.detach(), G, k, s)
    assert_close(dx, x.grad, msg=str((H, W, k, s)))
print("✅ maxpool2d_backward")
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Receptive field

**Definition.** The (theoretical) receptive field $r_l$ of layer $l$ along one axis is the length of the smallest interval of input pixels that contains every input pixel on which one unit of layer $l$ can depend. Layer $l$ has kernel $k_l$, stride $s_l$, dilation $d_l$; layer 0 is the input. Padding shifts positions but does not change lengths, so we ignore it.

Recurse from input to output, maintaining two quantities:
- $j$ (jump): the step on the input between adjacent output pixels of the current layer, $j_{l} = j_{l-1} \cdot s_l$
- $r$ (receptive field): $r_l = r_{l-1} + (k_l - 1)\, d_l\, j_{l-1}$

Initially $r_0 = 1, j_0 = 1$. Pooling layers work the same way (they also have k and s).

**Derivation.**
1. *Jump.* Adjacent units of layer $l$ start their windows $s_l$ units apart in layer $l-1$, and adjacent units of layer $l-1$ are $j_{l-1}$ input pixels apart. So adjacent units of layer $l$ are $j_l = s_l\, j_{l-1}$ input pixels apart, and $j_l = \prod_{m\le l} s_m$.
2. *Receptive field.* A unit of layer $l$ reads the layer-$(l-1)$ units at indices $i s_l + a d_l$, $a = 0,\dots,k_l-1$. The first and the last of them are $(k_l-1)d_l$ indices apart, i.e. $(k_l-1)\,d_l\,j_{l-1}$ input pixels apart. Each of them sees an interval of $r_{l-1}$ input pixels, and these intervals are translates of each other. The union's extent is therefore "distance between the first and last start" plus "length of one interval": $r_l = (k_l-1)\,d_l\,j_{l-1} + r_{l-1}$.
3. Unrolled: $r_L = 1 + \sum_{l=1}^{L} (k_l-1)\,d_l \prod_{m<l} s_m$. A stride early in the network multiplies the contribution of **every** later layer.

**Caveat (holes).** $r_l$ is the *extent*. With dilation the covered set can have holes: a single 3-tap conv with $d=2$ reads pixels $\{0,2,4\}$, so $r=5$ but only 3 pixels matter. Stacking dilations $1,2,4,\dots$ (WaveNet-style) fills the holes exactly.

**Example**: three 3×3 stride-1 convs → $r = 1 + 2 + 2 + 2 = 7$ (this is why VGG uses three 3×3 in place of one 7×7: the same receptive field, with parameters $3\cdot 9C^2 = 27C^2$ vs $49C^2$ for $C$ channels in and out, plus two extra nonlinearities).
**Worked example with strides**: layers $(k,s) = (7,2), (3,2), (3,1), (3,1)$: $j = 1, 2, 4, 4, 4$ and $r = 1 \to 1 + 6\cdot 1 = 7 \to 7 + 2\cdot 2 = 11 \to 11 + 2 \cdot 4 = 19 \to 19 + 2\cdot 4 = 27$.

**Empirical check**: take the gradient of one output pixel w.r.t. the input; the extent of the nonzero region is the receptive field. Use all-positive weights (here all ones) so that no two paths cancel: with positive weights and a linear network, $\partial y/\partial x_u$ is a sum of positive products over all paths from $x_u$ to $y$, so it is nonzero exactly when such a path exists.

> 🗣️ **How to say it in the interview**: "Each layer grows the receptive field by (k minus one) times dilation times the current jump, and the jump multiplies by the stride. So strides early in the network make later kernels see much larger regions. I can sanity-check it empirically by back-propagating from a single output pixel and measuring the non-zero gradient support."
'''),
    ex(r'''
def receptive_field(layers):
    """layers: list of (k, s) or (k, s, d) tuples, applied in order from the input.
    Returns (rf, jump): receptive field size (one dim) and cumulative stride of the last layer.
    """
    # TODO
    raise NotImplementedError
''', r'''
def receptive_field(layers):
    """layers: list of (k, s) or (k, s, d) tuples, applied in order from the input.
    Returns (rf, jump): receptive field size (one dim) and cumulative stride of the last layer.
    """
    r, j = 1, 1
    for layer in layers:
        k, s = layer[0], layer[1]
        d = layer[2] if len(layer) > 2 else 1
        r = r + (k - 1) * d * j
        j = j * s
    return r, j
'''),
    code(r'''
# tests
assert same_values(receptive_field([(3, 1)] * 3), (7, 1))
assert same_values(receptive_field([(7, 2), (3, 2), (3, 1), (3, 1)]), (27, 4))
assert same_values(receptive_field([(3, 1, 1), (3, 1, 2), (3, 1, 4)]), (15, 1))        # WaveNet-style dilations

def empirical_rf(layers, size=64):
    x = torch.zeros(1, 1, size, size, requires_grad=True)
    h = x
    for layer in layers:
        k, s = layer[0], layer[1]; d = layer[2] if len(layer) > 2 else 1
        h = F.conv2d(h, torch.ones(1, 1, k, k), stride=s, dilation=d)
    h[0, 0, 0, 0].backward()
    nz = (x.grad[0, 0] != 0).nonzero()
    return int(nz[:, 0].max() - nz[:, 0].min() + 1)

for layers in ([(3, 1)] * 3, [(7, 2), (3, 2), (3, 1), (3, 1)], [(3, 1, 1), (3, 1, 2), (3, 1, 4)], [(2, 2), (3, 1), (2, 2), (3, 1)]):
    assert empirical_rf(layers) == receptive_field(layers)[0], layers
print("✅ receptive_field (formula == empirical)")
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. Parameter count and FLOPs

For `Conv2d(C_in, C_out, k, groups=G)` with output $H_{out}\times W_{out}$:
- **params** $= C_{out}\cdot \frac{C_{in}}{G}\cdot k^2 + C_{out}$ (bias)
- **MACs** (multiply-accumulates) $= C_{out}\cdot H_{out} W_{out}\cdot \frac{C_{in}}{G} k^2$ (per sample)
- **FLOPs** $\approx 2\times$ MACs (one multiply and one add); the bias addition is usually ignored

Derivation: there are $C_{out} H_{out} W_{out}$ output elements per sample, and each is a dot product of length $\frac{C_{in}}{G}k^2$ (one MAC per term), which is exactly the K dim of the im2col GEMM. Equivalently, the GEMM $(C_{out}\times K)\cdot(K \times L)$ costs $C_{out} K L$ MACs. Parameters do not depend on the resolution; MACs scale linearly with $H_{out}W_{out}$.
Worked example (ResNet stem, $C_{in}=3$, $C_{out}=64$, $k=7$, $112\times112$ output): params $= 64\cdot 3\cdot 49 + 64 = 9472$; MACs $= 64 \cdot 112^2 \cdot 147 \approx 118$ M per image.

3D conv: multiply additionally by $k_t$ (in both params and MACs) and by $T_{out}$ (in MACs). For a clip of $T$ frames, a stride-1 3D conv costs $k_t T$ times the per-frame 2D conv, which is why video-model FLOPs explode.
'''),
    ex(r'''
def conv_params_macs(C_in, C_out, k, H_out, W_out, groups=1, bias=True):
    """Return (num_params, macs_per_sample) for a square-kernel Conv2d."""
    # TODO
    raise NotImplementedError
''', r'''
def conv_params_macs(C_in, C_out, k, H_out, W_out, groups=1, bias=True):
    """Return (num_params, macs_per_sample) for a square-kernel Conv2d."""
    per_out = (C_in // groups) * k * k
    params = C_out * per_out + (C_out if bias else 0)
    macs = C_out * H_out * W_out * per_out
    return params, macs
'''),
    code(r'''
# tests
for (C_in, C_out, k, G, bias) in [(3, 64, 7, 1, True), (64, 64, 3, 1, False), (32, 32, 3, 32, True), (16, 32, 1, 4, True)]:
    m = nn.Conv2d(C_in, C_out, k, groups=G, bias=bias)
    params, macs = conv_params_macs(C_in, C_out, k, 10, 12, G, bias)
    assert params == sum(p.numel() for p in m.parameters())
    assert macs == C_out * 10 * 12 * (C_in // G) * k * k
p, m = conv_params_macs(3, 64, 7, 112, 112)
print(f"ResNet stem conv: {p} params, {m / 1e6:.1f} M MACs ≈ {2 * m / 1e9:.2f} GFLOPs per image")
print("✅ conv_params_macs")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Video tensors and causal 3D conv

Video layout: `(N, C, T, H, W)` (PyTorch `Conv3d`'s convention; note it is not `(N, T, C, H, W)` — the latter is common in dataloaders and needs `permute(0, 2, 1, 3, 4)`).

`Conv3d` weight: `(C_out, C_in, kt, kh, kw)`.

**Causal temporal padding** (the key for world models / autoregressive video):
- On the time dim pad **only on the past side** by $(k_t - 1)\cdot d_t$ frames, and 0 on the future side → output $t$ depends only on inputs $\le t$, and $T_{out} = T$
- Spatial dims use the usual "same" padding: $p_h = (k_h-1)/2$
- The pad-tuple order of `F.pad` for 5D inputs goes **from the last dim backward**: `(W_left, W_right, H_top, H_bottom, T_front, T_back)`
- The "past" of the first frame is filled with zeros (you can also replicate the first frame, which CausalVAE-style models often do)

**Why past-only padding is causal (proof, time axis only, stride 1).** Let $P = (k_t-1)d_t$ and define the padded sequence $x_{pad}[\tau] = x[\tau - P]$ for $\tau \ge P$ and $x_{pad}[\tau] = 0$ for $0 \le \tau < P$. The stride-1 cross-correlation gives
$$y[t] = \sum_{a=0}^{k_t-1} w[a]\, x_{pad}[t + a d_t] = \sum_{a=0}^{k_t-1} w[a]\, x[t - (k_t-1-a)\,d_t],$$
where terms with a negative index are padding zeros. The lags $(k_t-1-a)d_t$ range over $\{0, d_t, \dots, (k_t-1)d_t\}$, all $\ge 0$, so $y[t]$ depends only on $x[t], x[t-d_t], \dots, x[t-(k_t-1)d_t]$: never on the future. The length is $T_{out} = T + P - (k_t-1)d_t = T$.
With symmetric padding $P/2$ on each side the same computation gives lags from $-P/2$ to $+P/2$, so $y[t]$ reads $x[t + P/2]$: $P/2$ frames of future leak. With temporal stride $s_t$, output $t'$ reads $x[s_t t' - (k_t-1-a)d_t]$, i.e. inputs in $[s_t t' - P,\ s_t t']$: still causal, aligned to the **last** frame of its window.

**Verifying causality**: perturb the frames with $t \ge t_0$; the outputs at $t < t_0$ must be **completely unchanged**, while the output at $t_0$ should change. (The test is exact in principle because the outputs at $t<t_0$ are computed from bit-identical inputs; the tolerance only guards against different summation orders in the backend.)

> 🗣️ **How to say it in the interview**: "For causality I pad only on the past side of the time axis, by (kt minus one) times the temporal dilation, so output frame t only sees input frames up to t. To test it, I'll perturb all frames from t0 onward and assert the outputs before t0 are bit-for-bit identical."

⚠️ **Common pitfalls**: symmetric padding `padding=(kt//2, ...)` leaks the future; with stride > 1, be extra careful about the alignment of causality + downsampling; getting the F.pad dim order backwards.
'''),
    ex(r'''
def causal_conv3d(x, w, b=None, dilation_t=1):
    """Causal-in-time, 'same'-in-space 3D conv.
    x: (N, C_in, T, H, W); w: (C_out, C_in, kt, kh, kw) with odd kh, kw; b: (C_out,) or None.
    Pad time on the PAST side only by (kt-1)*dilation_t; pad space symmetrically.
    Returns (N, C_out, T, H, W). Use F.pad + F.conv3d.
    """
    # TODO
    raise NotImplementedError
''', r'''
def causal_conv3d(x, w, b=None, dilation_t=1):
    """Causal-in-time, 'same'-in-space 3D conv.
    x: (N, C_in, T, H, W); w: (C_out, C_in, kt, kh, kw) with odd kh, kw; b: (C_out,) or None.
    Pad time on the PAST side only by (kt-1)*dilation_t; pad space symmetrically.
    Returns (N, C_out, T, H, W). Use F.pad + F.conv3d.
    """
    kt, kh, kw = w.shape[-3:]
    assert kh % 2 == 1 and kw % 2 == 1
    pt = (kt - 1) * dilation_t
    ph, pw = (kh - 1) // 2, (kw - 1) // 2
    xp = F.pad(x, (pw, pw, ph, ph, pt, 0))     # (W_l, W_r, H_t, H_b, T_front(past), T_back(future))
    return F.conv3d(xp, w, b, dilation=(dilation_t, 1, 1))
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 8, 6, 6, dtype=torch.float64)
w = torch.randn(4, 3, 3, 3, 3, dtype=torch.float64); b = torch.randn(4, dtype=torch.float64)
for dt in (1, 2):
    y = causal_conv3d(x, w, b, dilation_t=dt)
    assert y.shape == (2, 4, 8, 6, 6), y.shape
    for t0 in (0, 3, 7):
        x2 = x.clone(); x2[:, :, t0:] += torch.randn_like(x2[:, :, t0:])
        y2 = causal_conv3d(x2, w, b, dilation_t=dt)
        assert is_close(y[:, :, :t0], y2[:, :, :t0], rtol=0, atol=1e-12), f"future leaked into past (t0={t0})"
        assert not is_close(y[:, :, t0], y2[:, :, t0]), "frame t0 should change"
# a symmetric-padding conv is NOT causal
y_sym = F.conv3d(x, w, b, padding=1); x2 = x.clone(); x2[:, :, 5:] += 1.0
assert not same_values(y_sym[:, :, :5], F.conv3d(x2, w, b, padding=1)[:, :, :5])
# kt=1 reduces to a per-frame 2D conv
w1 = torch.randn(4, 3, 1, 3, 3, dtype=torch.float64)
per_frame = torch.stack([F.conv2d(x[:, :, t], w1[:, :, 0], padding=1) for t in range(8)], dim=2)
assert_close(causal_conv3d(x, w1), per_frame)
print("✅ causal_conv3d is causal and shape-preserving")
'''),
    md(r'''
### (2+1)D factorization

Split a $k_t\times k\times k$ 3D conv into a **spatial** `(1, k, k)` + nonlinearity + **temporal** `(k_t, 1, 1)` (R(2+1)D):
- Parameters (ignoring biases): $C_{mid} C_{in} k^2 + C_{out} C_{mid} k_t$ vs the full 3D's $C_{out} C_{in} k_t k^2$. Setting them equal gives $C_{mid} = \frac{k_t k^2 C_{in} C_{out}}{k^2 C_{in} + k_t C_{out}}$, the choice the R(2+1)D paper uses to compare at equal parameter count (e.g. $C_{in}=C_{out}=64$, $k=k_t=3$: $C_{mid} = 144$).
- Expressiveness: without a nonlinearity in between, the composition is itself a 3D conv with kernel $W[o,c,t,h,w] = \sum_{m=0}^{C_{mid}-1} W_t[o,m,t]\,W_s[m,c,h,w]$, i.e. a 3D kernel whose $(o,t)\times(c,h,w)$ unfolding has rank at most $C_{mid}$ (a restricted family when $C_{mid}$ is small); the ReLU in between adds one nonlinearity per block. That it is "easier to optimize" is an empirical finding of the R(2+1)D paper (lower training error at equal parameters), not a theorem.
- The temporal part can separately be made causal (as below)
- The "spatial attention + temporal attention" factorization common in video diffusion / world models is the same idea
'''),
    ex(r'''
class Conv2Plus1D(nn.Module):
    """(2+1)D block: Conv3d(c_in, c_mid, (1,k,k), same spatial pad) -> ReLU ->
    Conv3d(c_mid, c_out, (kt,1,1)) with CAUSAL temporal padding (past side only).
    Input/output: (N, C, T, H, W) with T, H, W preserved. c_mid defaults to c_out. Both convs have bias.
    """
    def __init__(self, c_in, c_out, k=3, kt=3, c_mid=None):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x):
        # TODO
        raise NotImplementedError
''', r'''
class Conv2Plus1D(nn.Module):
    """(2+1)D block: Conv3d(c_in, c_mid, (1,k,k), same spatial pad) -> ReLU ->
    Conv3d(c_mid, c_out, (kt,1,1)) with CAUSAL temporal padding (past side only).
    Input/output: (N, C, T, H, W) with T, H, W preserved. c_mid defaults to c_out. Both convs have bias.
    """
    def __init__(self, c_in, c_out, k=3, kt=3, c_mid=None):
        super().__init__()
        c_mid = c_mid or c_out
        self.kt = kt
        self.spatial = nn.Conv3d(c_in, c_mid, (1, k, k), padding=(0, k // 2, k // 2))
        self.temporal = nn.Conv3d(c_mid, c_out, (kt, 1, 1))

    def forward(self, x):
        h = F.relu(self.spatial(x))
        h = F.pad(h, (0, 0, 0, 0, self.kt - 1, 0))
        return self.temporal(h)
'''),
    code(r'''
# tests
m = Conv2Plus1D(3, 8, k=3, kt=3, c_mid=6)
x = torch.randn(2, 3, 5, 7, 7)
y = m(x)
assert y.shape == (2, 8, 5, 7, 7), y.shape
n_params = sum(p.numel() for p in m.parameters())
assert n_params == (6 * 3 * 9 + 6) + (8 * 6 * 3 + 8), n_params
full = nn.Conv3d(3, 8, 3, padding=1)
print("(2+1)D params:", n_params, " full 3D params:", sum(p.numel() for p in full.parameters()))
with torch.no_grad():
    x2 = x.clone(); x2[:, :, 3:] = torch.randn_like(x2[:, :, 3:])
    assert_close(m(x)[:, :, :3], m(x2)[:, :, :3], rtol=0, atol=1e-6)
print("✅ Conv2Plus1D")
'''),

    # ------------------------------------------------------------------ 11
    md(r'''
## 11. Upsampling: nearest / bilinear (matching `F.interpolate`)

**nearest** (PyTorch's `mode='nearest'`): output index $i$ maps to $\text{src} = \lfloor i \cdot \frac{H_{in}}{H_{out}} \rfloor$ (computed in float32, clamped to $H_{in}-1$), then use **advanced indexing** `x[:, :, idx_h][:, :, :, idx_w]`.
(`mode='nearest-exact'` is $\lfloor (i+0.5)\cdot scale \rfloor$, which is more symmetric.)

**bilinear, `align_corners=False`** (half-pixel centers):
$$\text{src} = (i + 0.5)\frac{H_{in}}{H_{out}} - 0.5,\quad \text{clamp}(\text{src}, \min=0)$$
$i_0 = \lfloor \text{src} \rfloor$, $i_1 = \min(i_0+1, H_{in}-1)$, $\lambda = \text{src} - i_0$, output $= (1-\lambda)x[i_0] + \lambda x[i_1]$. Interpolate along H first, then along W (separable).

*Derivation of the mapping.* Model the image as covering the continuous interval $[0, H_{in})$, with pixel $i$ occupying $[i, i+1)$ and its **center** at $i + 0.5$. Resizing must map the interval $[0, H_{out})$ onto $[0, H_{in})$, so a continuous coordinate scales as $u_{in} = u_{out}\cdot H_{in}/H_{out}$. Output pixel $i$ has center $u_{out} = i+0.5$, which lands at $u_{in} = (i+0.5)H_{in}/H_{out}$. Converting back from a center coordinate to a (fractional) pixel *index* subtracts $0.5$, giving the formula. Example ($H_{in}=2 \to H_{out}=4$): src $= -0.25, 0.25, 0.75, 1.25$ → after the clamp at 0 and at $H_{in}-1$ the outputs are $x_0,\ 0.75x_0 + 0.25x_1,\ 0.25x_0+0.75x_1,\ x_1$.

*Why bilinear is separable.* 2D bilinear interpolation is $\sum_{a,b\in\{0,1\}} w^h_a w^w_b\, x[h_a, w_b]$ with product weights, so it equals 1D interpolation along H followed by 1D interpolation along W (or the reverse order).

`align_corners=True`: $\text{src} = i\cdot\frac{H_{in}-1}{H_{out}-1}$ (corner pixel centers aligned). Here the image is modelled as the samples at the centers $0, \dots, H_{in}-1$, and the first and last centers of input and output are forced to coincide. The difference between the two is a common interview follow-up (Q7).
'''),
    ex(r'''
def upsample_nearest(x, size):
    """Match F.interpolate(x, size=size, mode='nearest'). x: (N, C, H, W), size: (Ho, Wo).
    src index = floor(i * (H/Ho)) computed in float32, clamped to H-1. Use advanced indexing.
    """
    # TODO
    raise NotImplementedError


def upsample_bilinear(x, size):
    """Match F.interpolate(x, size=size, mode='bilinear', align_corners=False). x: (N, C, H, W)."""
    # TODO
    raise NotImplementedError
''', r'''
def upsample_nearest(x, size):
    """Match F.interpolate(x, size=size, mode='nearest'). x: (N, C, H, W), size: (Ho, Wo).
    src index = floor(i * (H/Ho)) computed in float32, clamped to H-1. Use advanced indexing.
    """
    H, W = x.shape[-2:]
    Ho, Wo = size

    def idx(n_out, n_in):
        scale = torch.tensor(n_in / n_out, dtype=torch.float32)
        return (torch.arange(n_out, dtype=torch.float32) * scale).floor().long().clamp(max=n_in - 1)

    return x[:, :, idx(Ho, H)][:, :, :, idx(Wo, W)]


def upsample_bilinear(x, size):
    """Match F.interpolate(x, size=size, mode='bilinear', align_corners=False). x: (N, C, H, W)."""
    H, W = x.shape[-2:]
    Ho, Wo = size

    def coords(n_out, n_in):
        src = (torch.arange(n_out, dtype=torch.float64) + 0.5) * (n_in / n_out) - 0.5
        src = src.clamp(min=0)
        i0 = src.floor().long().clamp(max=n_in - 1)
        i1 = (i0 + 1).clamp(max=n_in - 1)
        lam = (src - i0).to(x.dtype)
        return i0, i1, lam

    h0, h1, lh = coords(Ho, H)
    w0, w1, lw = coords(Wo, W)
    lh = lh.view(-1, 1)
    xh = (1 - lh) * x[:, :, h0, :] + lh * x[:, :, h1, :]          # (N, C, Ho, W)
    return (1 - lw) * xh[:, :, :, w0] + lw * xh[:, :, :, w1]       # (N, C, Ho, Wo)
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 5, 7)
for size in [(10, 14), (15, 21), (7, 9), (3, 4), (5, 7), (11, 6)]:
    assert same_values(upsample_nearest(x, size), F.interpolate(x, size=size, mode="nearest")), size
    ref = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    assert close(upsample_bilinear(x, size), ref, atol=1e-5), size
# integer 2x nearest == repeat_interleave
assert same_values(upsample_nearest(x, (10, 14)), x.repeat_interleave(2, -2).repeat_interleave(2, -1))
print("✅ upsample_nearest / upsample_bilinear")
'''),

    # ------------------------------------------------------------------ 12
    md(r'''
## 12. Pixel shuffle / space-to-depth

- **pixel_shuffle** (depth-to-space, sub-pixel conv): `(N, C·r², H, W) → (N, C, H·r, W·r)`
  - `view(N, C, r, r, H, W)` → `permute(0, 1, 4, 2, 5, 3)` → `reshape(N, C, H·r, W·r)`
  - output pixel `(c, h·r + i, w·r + j)` comes from `(h, w)` of input channel `c·r² + i·r + j`
  - Why: `view(N, C, r, r, H, W)` reads the channel index $q$ in row-major order as $q = c r^2 + i r + j$; `permute(0, 1, 4, 2, 5, 3)` reorders the axes to $(n, c, h, i, w, j)$; the final `reshape` merges adjacent pairs row-major, so the row index is $h r + i$ and the column index is $w r + j$. Each element moves exactly once, so the map is a permutation (no arithmetic), hence exactly invertible.
- **pixel_unshuffle** (space-to-depth): the inverse. Video VAEs / tokenizers often use it for lossless downsampling (there are also spatio-temporal versions: fold $r_t\times r\times r$ blocks into channels)
- Compared with transposed conv: first generate $C r^2$ channels with an ordinary conv and then shuffle, giving **no checkerboard artifacts** (together with ICNR initialization)

⚠️ **Common pitfalls**: a wrong permute order raises no error and just produces a "scrambled" image — always check against `F.pixel_shuffle`, and verify `unshuffle(shuffle(x)) == x`.

> 🗣️ **How to say it in the interview**: "Pixel shuffle is just a reshape and a permute: I split the channel dimension into C, r, r, then interleave the two r factors with H and W. Since it's a pure permutation of elements, I'll check it's exactly invertible and matches the reference bit-for-bit."
'''),
    ex(r'''
def pixel_shuffle(x, r):
    """(N, C*r*r, H, W) -> (N, C, H*r, W*r); must equal F.pixel_shuffle(x, r)."""
    # TODO
    raise NotImplementedError


def pixel_unshuffle(x, r):
    """(N, C, H, W) -> (N, C*r*r, H//r, W//r); must equal F.pixel_unshuffle(x, r)."""
    # TODO
    raise NotImplementedError
''', r'''
def pixel_shuffle(x, r):
    """(N, C*r*r, H, W) -> (N, C, H*r, W*r); must equal F.pixel_shuffle(x, r)."""
    N, Crr, H, W = x.shape
    C = Crr // (r * r)
    return x.view(N, C, r, r, H, W).permute(0, 1, 4, 2, 5, 3).reshape(N, C, H * r, W * r)


def pixel_unshuffle(x, r):
    """(N, C, H, W) -> (N, C*r*r, H//r, W//r); must equal F.pixel_unshuffle(x, r)."""
    N, C, H, W = x.shape
    assert H % r == 0 and W % r == 0
    return x.view(N, C, H // r, r, W // r, r).permute(0, 1, 3, 5, 2, 4).reshape(N, C * r * r, H // r, W // r)
'''),
    code(r'''
# tests
for r in (2, 3):
    x = torch.randn(2, 3 * r * r, 4, 5)
    assert same_values(pixel_shuffle(x, r), F.pixel_shuffle(x, r))
    z = torch.randn(2, 3, 4 * r, 5 * r)
    assert same_values(pixel_unshuffle(z, r), F.pixel_unshuffle(z, r))
    assert same_values(pixel_unshuffle(pixel_shuffle(x, r), r), x)
# element mapping: out[c, h*r+i, w*r+j] == in[c*r*r + i*r + j, h, w]
r = 2; x = torch.randn(1, 2 * 4, 3, 3); y = pixel_shuffle(x, r)
assert same_values(y[0, 1, 2 * 1 + 1, 2 * 2 + 0], x[0, 1 * 4 + 1 * 2 + 0, 1, 2])
print("✅ pixel_shuffle / pixel_unshuffle")
'''),

    # ------------------------------------------------------------------ wrap-up
    md(r'''
## ⚠️ Summary of common pitfalls

1. PyTorch conv is a **cross-correlation** and does not flip the kernel; only the equivalent conv of a transposed conv needs a flip
2. `Conv2d` weight `(C_out, C_in/G, kh, kw)`, `ConvTranspose2d` weight `(C_in, C_out/G, kh, kw)` — opposite dim order
3. With stride > 1 the output size involves a floor, so backward/transposed ops need `output_padding` to recover it
4. max pool's padding is $-\infty$, avg pool defaults to `count_include_pad=True`
5. Video layout `(N, C, T, H, W)` vs `(N, T, C, H, W)`; the `F.pad` pad tuple goes from the last dim backward
6. Causal convolution pads only the past side; symmetric padding leaks future frames
7. `view` only works on contiguous tensors; after permute use `reshape` or `.contiguous().view`
8. im2col inflates memory by about $k^2/s^2$ (per spatial dim pair); infeasible on high-resolution video (use implicit GEMM)

## Interview follow-up Q&A

**Q1. Why is the input gradient of a conv a transposed conv?**
<details><summary>Answer</summary>

Any linear map $Y = KX$ has input gradient $\partial L/\partial X = K^\top G$ (chain rule: $\partial L/\partial X_u = \sum_v G_v K_{vu}$). For conv, $K = W_{mat}\,U$ in the im2col view, where $U$ is the 0/1 patch-extraction matrix, so $K^\top G = U^\top (W_{mat}^\top G)$: "matmul with $W^\top$, then col2im" (`F.fold`, which sums at overlaps). The map $G \mapsto K^\top G$ is by definition the transposed conv, the **adjoint** of conv, satisfying $\langle \text{conv}(x), y\rangle = \langle x, \text{conv}^\top(y)\rangle$. Element-wise (Section 5) it is a full cross-correlation of the zero-inserted $G$ with the spatially flipped, in/out-swapped kernel.
</details>

**Q2. Why does transposed conv produce checkerboard artifacts? How do you avoid them?**
<details><summary>Answer</summary>

When the kernel size is not divisible by the stride, different output pixels are "stamped" a different number of times (uneven overlap), producing a periodic strong/weak pattern. Fixes: make `k` divisible by `s` (e.g. k=4, s=2), or **resize (nearest/bilinear) + conv**, or **pixel shuffle** + ICNR initialization.
</details>

**Q3. What is a 1×1 conv?**
<details><summary>Answer</summary>

A cross-channel linear layer applied independently at every pixel: `einsum('nchw,oc->nohw')`. It is used for raising/lowering dimensions (bottleneck), as the pointwise part of depthwise-separable convs, and for QKV projections in attention (on feature maps).
</details>

**Q4. How much compute does depthwise-separable conv save?**
<details><summary>Answer</summary>

MACs per output pixel (stride 1, no bias): standard $C_{out} C_{in} k^2$; separable = depthwise ($C_{in}$ filters of size $k^2$, one input channel each: $C_{in}k^2$) + pointwise ($C_{in}C_{out}$), total $C_{in} k^2 + C_{in} C_{out}$. The ratio is exactly
$$\frac{C_{in}k^2 + C_{in}C_{out}}{C_{out}C_{in}k^2} = \frac{1}{C_{out}} + \frac{1}{k^2},$$
e.g. $C_{out}=256$, $k=3$: $0.0039 + 0.111 = 0.115$, about 8.7x fewer MACs (and the same ratio for parameters). The cost: slightly weaker expressiveness, and depthwise has low arithmetic intensity on GPU (memory-bound), so the real speedup is smaller than the FLOPs ratio.
</details>

**Q5. How do you make a 3D conv / video model "causal"? How do you keep causality with stride-2 temporal downsampling?**
<details><summary>Answer</summary>

Pad only the past side of the time dim by $P = (k_t-1)d_t$; then output $t$ reads inputs at lags $0, d_t, \dots, P$ only (proof in Section 10). With stride $s_t$: still pad only $P$ on the past side; output frame $t'$ reads inputs in $[s_t t' - P,\ s_t t']$, so with $s_t = 2$, $d_t = 1$ it covers $[2t' - (k_t-1), 2t']$, depending only on the past. The output length is $\lfloor (T-1)/s_t\rfloor + 1$, and output $t'$ is aligned to input frame $s_t t'$; the common practice is to encode the first frame separately (e.g. the $T = 1 + 4k$ design in causal video VAEs) so that the first frame can be handled independently as an image. How to verify: perturb future frames and assert the past outputs are bit-exact unchanged.
</details>

**Q6. What is the difference between the receptive field and the effective receptive field?**
<details><summary>Answer</summary>

The theoretical RF is the whole input region that can possibly influence the output (the formula in this notebook); the effective RF (Luo et al. 2016) is the region where the gradient magnitude is significant, usually Gaussian-shaped and much smaller than the theoretical RF, with the center pixel contributing the most. Dilation / downsampling / attention can enlarge the effective RF.
</details>

**Q7. What is the difference between `align_corners=True/False` in bilinear?**
<details><summary>Answer</summary>

False (default): pixels are unit-area cells with centers at $i+0.5$; the image extent $[0, H)$ is preserved and coordinates scale by exactly $H_{in}/H_{out}$, so $\text{src}=(i+0.5)\cdot \frac{H_{in}}{H_{out}} - 0.5$ (Section 11). Concrete consequence: for an exact 2x downsample, output $i$ samples $\text{src} = 2i + 0.5$, the midpoint of input pixels $2i$ and $2i+1$ ($\lambda = 0.5$), so bilinear 2x downsampling equals 2×2 average pooling (checked in the cell below); it is also the convention used by pooling and strided convs, where output $i$ summarizes input pixels $[is, is+k)$. True: the first and last pixel *centers* coincide, $\text{src} = i\cdot\frac{H_{in}-1}{H_{out}-1}$. The effective scale $\frac{H_{in}-1}{H_{out}-1}$ differs from the size ratio $\frac{H_{in}}{H_{out}}$, so a point at pixel-index coordinate $x$ moves to $x\cdot\frac{H_{out}-1}{H_{in}-1}$ rather than to $(x+0.5)\frac{H_{out}}{H_{in}}-0.5$; if you rescale keypoints or flow by the plain size ratio while resizing images with `align_corners=True`, they become misaligned (at $x=0$ the two conventions differ by $(r-1)/2$ output pixels for a scale factor $r = H_{out}/H_{in}$, e.g. half a pixel for 2x). Training and inference must use the same setting.
</details>

**Q8. What are the memory and compute complexity of implementing conv with im2col?**
<details><summary>Answer</summary>

The size of cols is $N \cdot C_{in}k^2 \cdot H_{out}W_{out}$ (about $k^2/s^2$ times the input); the GEMM is $(C_{out}\times C_{in}k^2)\cdot(C_{in}k^2 \times L)$, i.e. $O(N C_{out} C_{in} k^2 H_{out} W_{out})$ MACs — the same as naive, but a GEMM has excellent cache / SIMD utilization.
</details>

**Q9. What are the benefits of global average pooling over flatten + FC?**
<details><summary>Answer</summary>

Fewer parameters (no big $C\cdot H\cdot W\times D$ matrix), insensitivity to input resolution, some translation invariance, and less overfitting; it also enables CAM (class activation map) visualization.
</details>
'''),
    code(r'''
# Q7 check: with align_corners=False, an exact 2x bilinear downsample equals 2x2 average pooling
xq = torch.randn(2, 3, 8, 10, dtype=torch.float64)
down = F.interpolate(xq, size=(4, 5), mode="bilinear", align_corners=False)
assert_close(down, F.avg_pool2d(xq, 2))
down_ac = F.interpolate(xq, size=(4, 5), mode="bilinear", align_corners=True)
assert not is_close(down_ac, F.avg_pool2d(xq, 2))
print("✅ align_corners=False: bilinear 2x downsample == avg_pool2d(2); align_corners=True does not match")
'''),
]
