from build import md, code, ex

CELLS = [
    md(r'''
# 01 · Tensor Fundamentals

> Most bugs in tensor code are mistakes in **shapes, broadcasting, or reduction dimensions**. This chapter builds the habits that prevent them.

**Learning goals**
1. Use the standard shape naming conventions fluently: `(N, C, H, W)`, `(B, T, D)`, and video `(B, T, C, H, W)`.
2. Work out broadcasting results in your head, and recognise classic bugs such as `(N,)` vs `(N, 1)`.
3. Reduce over the right `dim` with or without `keepdim`, and understand `view / reshape / permute / transpose / contiguous` in terms of **strides**.
4. Use `einsum`, `gather` / `scatter_add_` / `index_select`, boolean masks, `torch.where`, `masked_fill`, and `unfold`.
5. Write vectorised implementations without Python loops and validate them against small examples and a PyTorch reference.

**Estimated time**: 2.5 to 3 hours (attempt each exercise yourself before reading the solution).

**How to use it**: for each exercise, read the shape conventions in the docstring, write down the intermediate shapes on paper or in comments, implement the function, and then run the test cell below it.
'''),
    code(r'''
import math
import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Shape naming conventions

| Setting | Typical shape | Meaning |
|---|---|---|
| Images / CNN | `(N, C, H, W)` | batch, channels, height, width (PyTorch is channels-first by default) |
| Sequences / Transformer | `(B, T, D)` | batch, time/tokens, model dim (sometimes written `(B, L, C)`) |
| Multi-head attention | `(B, H, T, Dh)` | the heads dimension sits before T so that `q @ k.transpose(-2, -1)` works directly |
| Video | `(B, T, C, H, W)` | a sequence of frames; usually reshaped to `(B*T, C, H, W)` before a 2D CNN |
| Video for 3D conv | `(B, C, T, H, W)` | the layout `nn.Conv3d` expects |
| Logits | `(N, C)` or `(B, T, V)` | V = vocab size |

**Habit**: annotate the shape at the end of every line, for example `# (B, T, D)`. Reviewers (and your future self) will thank you.

> 🗣️ **What to say out loud**
> "Before I write anything, let me fix the shapes: the input is `(B, T, C, H, W)`, and I'll annotate every intermediate tensor. I'll assume float32 and that the batch dimension is always first. If any of these assumptions is wrong, please stop me."
'''),
    code(r'''
B, T, C, H, W = 2, 3, 4, 8, 8
video = torch.randn(B, T, C, H, W)
print("video          ", tuple(video.shape))
print("frames as batch", tuple(video.reshape(B * T, C, H, W).shape))   # merging B and T is safe: they are adjacent in memory
print("conv3d layout  ", tuple(video.permute(0, 2, 1, 3, 4).shape))    # (B, C, T, H, W)
print("numel", video.numel(), "ndim", video.ndim, "dtype", video.dtype)
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. Broadcasting rules

**Notation.** Let $a$ have shape $(a_1,\dots,a_m)$ and $b$ have shape $(b_1,\dots,b_n)$, and let $k=\max(m,n)$. An elementwise binary operation $a \odot b$ (`+`, `-`, `*`, `/`, comparisons, `torch.where`, ...) is defined in two steps.

**Step 1: right-align.** Prepend $k-m$ ones to the shape of $a$ and $k-n$ ones to the shape of $b$, giving padded shapes $\tilde a=(\tilde a_1,\dots,\tilde a_k)$ and $\tilde b=(\tilde b_1,\dots,\tilde b_k)$. This changes nothing about the data: a tensor of shape $(a_1,\dots,a_m)$ and one of shape $(1,\dots,1,a_1,\dots,a_m)$ hold the same elements in the same order.

**Step 2: combine each dimension.** For every $d=1,\dots,k$,

$$
\text{out}_d=\begin{cases}
\tilde a_d & \text{if } \tilde a_d=\tilde b_d,\\
\tilde b_d & \text{if } \tilde a_d=1,\\
\tilde a_d & \text{if } \tilde b_d=1,\\
\text{error (RuntimeError)} & \text{otherwise.}
\end{cases}
$$

**Step 3: element semantics.** For an output index $(i_1,\dots,i_k)$, operand $a$ is read at index $(j_1,\dots,j_k)$ with $j_d=i_d$ if $\tilde a_d=\text{out}_d$ and $j_d=0$ if $\tilde a_d=1$ (the same for $b$). In words: a size-1 dimension is "stretched" by reading its single entry for every output position along that dimension.

**Worked example.** `(3, 1, 5)` with `(4, 5)`: pad the second shape to `(1, 4, 5)`; dimension 1 gives 3 vs 1 → 3, dimension 2 gives 1 vs 4 → 4, dimension 3 gives 5 vs 5 → 5. The result has shape `(3, 4, 5)` and `out[i, j, l] = a[i, 0, l] + b[j, l]`.

**Remarks.**
1. You often see the shortcut $\text{out}_d=\max(\tilde a_d,\tilde b_d)$. It is wrong for empty dimensions: `(1,)` with `(0,)` broadcasts to `(0,)`, because a size-1 dimension stretches to *any* size, including 0. The case analysis above is the precise rule, and it is what the `broadcast_shape` tests below check.
2. The rule is symmetric in $a$ and $b$ and associative, so a broadcast of three or more tensors can be computed pairwise (`torch.broadcast_shapes(s1, s2, s3)`).
3. Memory: the **inputs are not copied**. A stretched dimension is implemented with stride 0 (Section 4), so every index along it reads the same element. Only the output is materialised, with $\prod_d \text{out}_d$ elements.
4. In-place operations `a += b` additionally require $\text{out} = $ shape of `a`, since `a` cannot grow in place.

### ⚠️ Common pitfalls
- **`(N,)` vs `(N, 1)`**: if `pred` is `(N, 1)` (the output of a Linear layer) and `target` is `(N,)`, then `target` is padded to `(1, N)`; dimension 1 gives N vs 1 → N and dimension 2 gives 1 vs N → N. So `(pred - target)[i, j] = pred[i, 0] - target[j]` for **all pairs** $(i, j)$: the mean squared error averages $N^2$ cross differences instead of $N$ matched ones. Nothing raises an error.
- To operate per sample (per row), compute statistics with `keepdim=True`. Otherwise `(N, D) - (N,)` right-aligns the length-N vector against the D dimension, which either raises an error or (when N == D) is a **silent bug**.
- Square shapes (N == D) are the most dangerous: the only safety net is the "otherwise error" case of Step 2, and equal sizes satisfy the rule by coincidence. Deliberately use **distinct** dimension sizes in tests (for example N=5, D=3).
'''),
    code(r'''
N = 4
pred = torch.randn(N, 1)      # e.g. output of nn.Linear(d, 1)
target = torch.randn(N)
bad = (pred - target) ** 2
good = (pred.squeeze(-1) - target) ** 2
print("bad shape :", tuple(bad.shape), " <- silently (N, N)!")
print("good shape:", tuple(good.shape))
print("F.mse_loss would warn about this:", end=" ")
import warnings
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    F.mse_loss(pred, target)
    print(bool(w) and "UserWarning raised")
'''),
    ex(r'''
def broadcast_shape(a, b):
    """Return the broadcast result shape of two shapes (tuples of ints), following
    PyTorch/NumPy rules (right-align, size-1 dims expand). Raise ValueError if incompatible.
    e.g. broadcast_shape((3, 1, 5), (4, 5)) -> (3, 4, 5)
    Do NOT call torch.broadcast_shapes.
    """
    # TODO
    raise NotImplementedError
''', r'''
def broadcast_shape(a, b):
    """Return the broadcast result shape of two shapes (tuples of ints), following
    PyTorch/NumPy rules (right-align, size-1 dims expand). Raise ValueError if incompatible.
    e.g. broadcast_shape((3, 1, 5), (4, 5)) -> (3, 4, 5)
    Do NOT call torch.broadcast_shapes.
    """
    n = max(len(a), len(b))
    a = (1,) * (n - len(a)) + tuple(a)   # left-pad with 1s == right-align
    b = (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(a, b):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            raise ValueError(f"incompatible dims {x} vs {y}")
    return tuple(out)
'''),
    code(r'''
cases = [((3, 1, 5), (4, 5)), ((2, 3), (3,)), ((8, 1, 6, 1), (7, 1, 5)), ((), (2, 3)), ((5, 0), (1,)), ((1,), (0,))]
for a, b in cases:
    assert broadcast_shape(a, b) == tuple(torch.broadcast_shapes(a, b)), (a, b)
for a, b in [((2, 3), (2,)), ((4, 3), (3, 4))]:
    try:
        broadcast_shape(a, b)
        raise AssertionError("should have raised")
    except ValueError:
        pass
print("✅ broadcast_shape")
'''),
    ex(r'''
def manual_broadcast_add(a, b):
    """Compute a + b WITHOUT relying on implicit broadcasting:
    1) compute the output shape with broadcast_shape,
    2) make each operand that exact shape using view/reshape (to add leading 1s) + .expand (no copy),
    3) add the two same-shape tensors.
    Returns (out, a_expanded, b_expanded).
    """
    # TODO
    raise NotImplementedError
''', r'''
def manual_broadcast_add(a, b):
    """Compute a + b WITHOUT relying on implicit broadcasting:
    1) compute the output shape with broadcast_shape,
    2) make each operand that exact shape using view/reshape (to add leading 1s) + .expand (no copy),
    3) add the two same-shape tensors.
    Returns (out, a_expanded, b_expanded).
    """
    shape = broadcast_shape(tuple(a.shape), tuple(b.shape))
    n = len(shape)
    a_e = a.reshape((1,) * (n - a.ndim) + tuple(a.shape)).expand(shape)
    b_e = b.reshape((1,) * (n - b.ndim) + tuple(b.shape)).expand(shape)
    assert a_e.shape == b_e.shape
    return a_e + b_e, a_e, b_e
'''),
    code(r'''
a, b = torch.randn(3, 1, 5), torch.randn(4, 5)
out, a_e, b_e = manual_broadcast_add(a, b)
assert_close(out, a + b)
assert a_e.shape == b_e.shape == (3, 4, 5)
assert a_e.stride()[1] == 0 and b_e.stride()[0] == 0, "expand should give stride-0 dims (no copy)"
assert a_e.data_ptr() == a.data_ptr(), "expand must not copy"
print("strides:", a_e.stride(), b_e.stride())
print("✅ manual_broadcast_add")
'''),
    md(r'''
### 🧠 Shape reasoning drill (work it out yourself first, then open the answers)

| # | Expression | Your answer |
|---|---|---|
| 1 | `torch.zeros(3,1,5) + torch.zeros(4,5)` | ? |
| 2 | `torch.zeros(2,3) + torch.zeros(2)` | ? |
| 3 | `a = torch.zeros(N); a - a[:, None]` | ? |
| 4 | `torch.zeros(8,1,6,1) * torch.zeros(7,1,5)` | ? |
| 5 | `x: (B,T,D);  x - x.mean(1, keepdim=True)` | ? |
| 6 | `x: (B,T,D);  x / x.sum(-1)`(B=2, T=3, D=4) | ? |
| 7 | `x: (B,T,D);  x / x.sum(-1, keepdim=True)` | ? |
| 8 | `torch.einsum('bij,bjk->bik', (2,3,4), (2,4,5))` | ? |
| 9 | `x: (B,C,H,W);  x.flatten(2).transpose(1,2)` | ? |
| 10 | `q: (B,H,T,Dh);  q @ q.transpose(-2,-1)` | ? |
| 11 | `x: (B,C,H,W);  x.mean((2,3))[:, :, None, None] * x` | ? |
| 12 | `torch.zeros(5,3)[torch.tensor([0,2,2])]` | ? |

<details><summary>Answers</summary>

1. `(3, 4, 5)`
2. Error: after right-alignment, 3 vs 2 is incompatible.
3. `(N, N)`: `(N,)` right-aligns to `(1, N)` and broadcasts against `(N, 1)` like an outer product.
4. `(8, 7, 6, 5)`
5. `(B, T, D)`: subtracts, for each sample and each feature, the mean over time.
6. Error: `(2,3,4) / (2,3)` right-aligns 4 against 3, which is incompatible (if T == D this would be a **silent bug**).
7. `(B, T, D)`: each token's D features are normalised to sum to 1.
8. `(2, 3, 5)`
9. `(B, H*W, C)`: turns a feature map into a token sequence.
10. `(B, H, T, T)`
11. `(B, C, H, W)`: channel gating similar to squeeze-and-excitation.
12. `(3, 3)`: fancy indexing selects rows along dimension 0 (it copies, and rows may repeat).
</details>
'''),
    code(r'''
# Check the drill answers in code
Bb, Tt, Dd, Cc, Hh, Ww = 2, 3, 4, 5, 6, 7
x = torch.zeros(Bb, Tt, Dd)
assert (torch.zeros(3, 1, 5) + torch.zeros(4, 5)).shape == (3, 4, 5)
a = torch.zeros(6); assert (a - a[:, None]).shape == (6, 6)
assert (torch.zeros(8, 1, 6, 1) * torch.zeros(7, 1, 5)).shape == (8, 7, 6, 5)
assert (x - x.mean(1, keepdim=True)).shape == (Bb, Tt, Dd)
try:
    x / x.sum(-1); raise AssertionError
except RuntimeError:
    pass
assert (x / x.sum(-1, keepdim=True)).shape == (Bb, Tt, Dd)
img = torch.zeros(Bb, Cc, Hh, Ww)
assert img.flatten(2).transpose(1, 2).shape == (Bb, Hh * Ww, Cc)
assert (img.mean((2, 3))[:, :, None, None] * img).shape == img.shape
assert torch.zeros(5, 3)[torch.tensor([0, 2, 2])].shape == (3, 3)
print("✅ drill answers check out")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. Reductions: `dim` and `keepdim`

**Definition.** Let $x$ have shape $(n_0,\dots,n_{k-1})$ and let $S\subseteq\{0,\dots,k-1\}$ be the set of reduced dimensions. Write an index as $(\mathbf i_{\bar S}, \mathbf i_S)$, the kept and the reduced coordinates. Then

$$y[\mathbf i_{\bar S}] = \sum_{\mathbf i_S} x[\mathbf i_{\bar S}, \mathbf i_S]\quad(\texttt{sum}),\qquad y[\mathbf i_{\bar S}] = \frac{1}{\prod_{d\in S} n_d}\sum_{\mathbf i_S} x[\mathbf i_{\bar S}, \mathbf i_S]\quad(\texttt{mean}).$$

Without `keepdim` the dimensions in $S$ are **removed** from the shape; with `keepdim=True` they stay with size 1.

**Why `keepdim` matters (a precise statement).** Broadcasting right-aligns shapes (Section 2). If you remove the dimensions in $S$, the remaining sizes shift to the right, so $y$ lines up with the correct dimensions of $x$ **only when $S$ is a set of leading dimensions** $\{0,\dots,r-1\}$. For example `x - x.mean(0)` with `x: (N, D)` is correct, but `x - x.mean(1)` is not. With `keepdim=True`, every kept dimension stays in its original position, so `x - y` is correct for **any** $S$.

- `dim` can be a tuple: `x.mean(dim=(2, 3))` averages over H and W (global average pooling).
- `x.max(dim)` returns `(values, indices)` as a namedtuple; `x.amax(dim)` returns only the values and accepts a tuple of dimensions.
- `x.var(dim)` is **unbiased** by default: it divides the sum of squared deviations by $m-1$, where $m$ is the number of reduced elements (Bessel's correction, which makes the estimator unbiased for i.i.d. samples; the derivation is in Chapter 03). BatchNorm and LayerNorm normalise with the **biased** variance (divide by $m$), so use `x.var(dim, unbiased=False)` or `correction=0`.
- `torch.logsumexp(x, dim)` computes $\log\sum_i e^{x_i}$ without overflow by factoring out the maximum (derivation in Chapter 03).

**Rule of thumb**: *"reduce over the dims you want to collapse; keepdim if you'll broadcast back."*
'''),
    code(r'''
x = torch.randn(2, 3, 4)
print("sum(-1)                 ", tuple(x.sum(-1).shape))
print("sum(-1, keepdim=True)   ", tuple(x.sum(-1, keepdim=True).shape))
print("mean((0, 2))            ", tuple(x.mean((0, 2)).shape))
vals, idx = x.max(dim=1)
print("max(dim=1) -> values", tuple(vals.shape), "indices", tuple(idx.shape), idx.dtype)
print("argmax over all (flat idx):", x.argmax().item(), "== unravel:", tuple(int(i) for i in np.unravel_index(x.argmax().item(), x.shape)))
v = torch.tensor([1.0, 2.0, 3.0, 4.0])
print("var unbiased:", v.var().item(), " biased:", v.var(unbiased=False).item(), " correction=0:", v.var(correction=0).item())
print("logsumexp([1000,1000]) =", torch.logsumexp(torch.tensor([1000.0, 1000.0]), 0).item(), "(naive:", torch.log(torch.exp(torch.tensor([1000.0, 1000.0])).sum()).item(), ")")

# keepdim: removing a NON-leading reduced dim misaligns the result under right-alignment
x = torch.randn(5, 3)                                     # (N, D) with N != D
assert (x - x.mean(0)).shape == (5, 3)                    # S = {0} is leading: (D,) aligns with D, correct
assert torch.allclose((x - x.mean(1, keepdim=True)).mean(1), torch.zeros(5), atol=1e-6)
try:
    x - x.mean(1)                                         # (5, 3) - (5,): 3 vs 5 -> error
    raise AssertionError("should have raised")
except RuntimeError:
    print("x - x.mean(1) raises; x - x.mean(1, keepdim=True) centres each row")
'''),
    ex(r'''
def per_sample_standardize(x, eps=1e-5):
    """x: (N, *) -- any number of trailing dims.
    Normalize EACH sample over ALL its non-batch dims: (x - mean) / sqrt(var + eps),
    with biased variance (divide by count, like LayerNorm). Output has same shape as x.
    A constant sample must map to all zeros (no NaN).
    """
    # TODO
    raise NotImplementedError
''', r'''
def per_sample_standardize(x, eps=1e-5):
    """x: (N, *) -- any number of trailing dims.
    Normalize EACH sample over ALL its non-batch dims: (x - mean) / sqrt(var + eps),
    with biased variance (divide by count, like LayerNorm). Output has same shape as x.
    A constant sample must map to all zeros (no NaN).
    """
    dims = tuple(range(1, x.ndim))
    mean = x.mean(dim=dims, keepdim=True)                       # (N, 1, 1, ...)
    var = ((x - mean) ** 2).mean(dim=dims, keepdim=True)        # two-pass, biased
    return (x - mean) / torch.sqrt(var + eps)
'''),
    code(r'''
x = torch.randn(5, 3, 4, 2) * 3 + 7
ref = F.layer_norm(x, x.shape[1:], eps=1e-5)
assert_close(per_sample_standardize(x), ref, atol=1e-5, rtol=1e-5)
x2 = torch.randn(4, 6)
assert_close(per_sample_standardize(x2), F.layer_norm(x2, (6,)), atol=1e-5, rtol=1e-5)
const = torch.full((2, 3), 4.0)
out = per_sample_standardize(const)
assert torch.isfinite(out).all() and (out == 0).all()
print("✅ per_sample_standardize")
'''),
    md(r'''
### Masked averages: the formula and why `clamp_min(1)` is exact

**Notation.** $x\in\mathbb R^{B\times T\times D}$, mask $m\in\{0,1\}^{B\times T}$ ($m_{bt}=1$ means token $t$ of sequence $b$ is valid), and $n_b=\sum_t m_{bt}$, the number of valid tokens.

$$\text{masked\_mean}(x,m)_{b,:}=\frac{\sum_{t} m_{bt}\,x_{bt,:}}{\max(n_b,\,1)}$$

Why the `max(n_b, 1)` guard changes nothing except the empty case:
1. $n_b$ is an integer. If $n_b\ge1$ then $\max(n_b,1)=n_b$, so the formula is the ordinary mean over the valid tokens.
2. If $n_b=0$, every term of the numerator is multiplied by $m_{bt}=0$, so the numerator is exactly $0$ and the result is $0/1=0$ instead of $0/0=\text{NaN}$.

Multiplying by the mask (rather than boolean indexing `x[mask]`) keeps every shape static: the cost is $O(BTD)$ time and no data-dependent shapes (see Q9). The same argument applies to `segment_mean` in Section 6.
'''),
    ex(r'''
def masked_mean(x, mask):
    """x: (B, T, D) float, mask: (B, T) bool (True = valid token).
    Return (B, D): mean over the valid tokens of each sequence.
    Sequences with ZERO valid tokens must return 0 (not NaN). No Python loops.
    """
    # TODO
    raise NotImplementedError
''', r'''
def masked_mean(x, mask):
    """x: (B, T, D) float, mask: (B, T) bool (True = valid token).
    Return (B, D): mean over the valid tokens of each sequence.
    Sequences with ZERO valid tokens must return 0 (not NaN). No Python loops.
    """
    m = mask.unsqueeze(-1).to(x.dtype)                 # (B, T, 1)
    total = (x * m).sum(dim=1)                         # (B, D)
    count = m.sum(dim=1).clamp_min(1.0)                # (B, 1); clamp avoids 0/0
    return total / count
'''),
    code(r'''
x = torch.randn(3, 5, 4)
mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=torch.bool)
out = masked_mean(x, mask)
assert out.shape == (3, 4)
assert_close(out[0], x[0, :3].mean(0))
assert_close(out[1], x[1].mean(0))
assert_close(out[2], torch.zeros(4))
print("✅ masked_mean")
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Memory layout: `view` / `reshape` / `permute` / `transpose` / `contiguous` / `expand`

### 4.1 The strided memory model

A tensor is a **storage** (a flat 1D block of memory) plus four pieces of metadata: a storage offset $o$, a shape $(n_0,\dots,n_{k-1})$ and strides $(s_0,\dots,s_{k-1})$, all counted in **elements** (not bytes). By definition, the element with index $(i_0,\dots,i_{k-1})$, where $0\le i_d<n_d$, lives at storage position

$$\text{pos}(i_0,\dots,i_{k-1}) = o + \sum_{d=0}^{k-1} i_d\, s_d .$$

**Row-major (C-contiguous) strides.** Lay the elements out so that the last index varies fastest. Incrementing $i_d$ by one must then skip one complete block of all trailing dimensions, which holds $\prod_{j>d} n_j$ elements. Hence

$$s_{k-1}=1,\qquad s_d = s_{d+1}\,n_{d+1}\ \Longrightarrow\ s_d=\prod_{j>d} n_j .$$

Example: shape `(3, 4)` has strides `(4, 1)`; element `[1, 2]` sits at $1\cdot4+2\cdot1=6$, which is exactly its value in `torch.arange(12).reshape(3, 4)`.

**Contiguity.** `x.is_contiguous()` is true iff the strides equal the row-major strides of the shape (dimensions of size 1 are exempt, because their stride is multiplied by $i_d=0$ and never used). Equivalently: visiting the elements in logical row-major order visits storage positions $o, o+1, o+2, \dots$.

### 4.2 Metadata-only operations (O(1), no copy)

Each of these returns a new tensor header that shares the storage; only $(o, \text{shape}, \text{strides})$ change.

1. **`transpose(d, e)` / `permute(π)`** apply the same permutation to the shape and to the strides. Derivation for a matrix: $x^\top[i,j]=x[j,i]$ is stored at $j s_0 + i s_1$, so $x^\top$ has strides $(s_1, s_0)$. For shape `(3, 4)` this gives `x.t()` with shape `(4, 3)` and strides `(1, 4)`, while row-major strides for `(4, 3)` would be `(3, 1)`: the result is **non-contiguous**.
2. **Slicing** `x[..., a:b:c, ...]` along dimension $d$ adds $a\,s_d$ to the offset and multiplies the stride by $c$.
3. **`unsqueeze` / `squeeze`** insert or delete a size-1 dimension (its stride is irrelevant).
4. **`expand`** turns a size-1 dimension into size $n$ with stride $0$. Since $i_d\cdot 0=0$, every index along that dimension reads the same element. This is how broadcasting avoids copies.
5. **`Tensor.unfold(d, k, s)`** (Section 7) creates a window dimension with stride $s\cdot s_d$ and a within-window dimension with stride $s_d$.

### 4.3 When can `view` reinterpret the data without copying?

`view(new_shape)` and `reshape(new_shape)` both have the same **logical semantics**: flatten the tensor in row-major order, then refill the new shape in row-major order. The flat sequence of elements never changes. `view` must achieve this by choosing new strides over the *same* storage. It can be built from two primitive moves:

1. **Split** a dimension of size $n=n'n''$ and stride $s$ into sizes $(n', n'')$ with strides $(n''s,\ s)$. This is **always** possible, because the flat index $i=i'n''+i''$ is stored at $is = i'(n''s)+i''s$.
2. **Merge** two adjacent dimensions $d, d+1$ (sizes $n_d, n_{d+1}$, strides $s_d, s_{d+1}$) into one dimension of size $n_d n_{d+1}$ and stride $s_{d+1}$. The merged index $t=i_d n_{d+1}+i_{d+1}$ must be stored at $t\,s_{d+1}=i_d n_{d+1}s_{d+1}+i_{d+1}s_{d+1}$, and this equals the true position $i_d s_d+i_{d+1}s_{d+1}$ for all $i_d$ **iff**
$$s_d = n_{d+1}\, s_{d+1}\qquad(\text{the merge condition; automatically true when } n_d = 1).$$

`view` succeeds iff the target shape can be reached by splits and merges that all satisfy the merge condition; otherwise it raises a `RuntimeError`. `reshape` does the same when possible and otherwise falls back to `contiguous()` followed by `view`, which costs $O(\text{numel})$ time and memory.

**Worked example.** `x = torch.arange(12).reshape(3, 4)` has strides `(4, 1)`; `x.t()` has shape `(4, 3)` and strides `(1, 4)`. `x.t().view(12)` must merge both dimensions: the condition requires $s_0 = n_1 s_1$, i.e. $1 = 3\cdot 4 = 12$, which is false, so `view` fails. Intuitively, the logical order of `x.t()` is `0, 4, 8, 1, 5, 9, ...`, which is not an arithmetic progression in storage, so no single stride can describe it. `x.t().reshape(12)` therefore copies (shown in the code cell below).

**Why `reshape` cannot replace `permute`.** `reshape` preserves the flat row-major order, `permute` changes it. Tiny example with $T=2$, $C=3$: the matrix `[[0, 1, 2], [3, 4, 5]]` reshaped to `(3, 2)` is `[[0, 1], [2, 3], [4, 5]]`, but its transpose is `[[0, 3], [1, 4], [2, 5]]`. Same shape, different contents. Merging `(B, T)` into `B*T` for a contiguous video, on the other hand, satisfies the merge condition $s_B = T\,s_T$, so it is a free view and keeps every frame intact.

| Operation | Copies? | Notes |
|---|---|---|
| `view` | never | requires compatible strides, otherwise `RuntimeError` |
| `reshape` | when needed | returns a view if possible, otherwise copies |
| `transpose` / `permute` / `.T` / `.mT` | no | only changes strides, so the result is usually non-contiguous |
| `contiguous()` | when needed | re-lays out memory in the current logical order |
| `unsqueeze` / `squeeze` | no | adds or removes size-1 dimensions |
| `expand` | no | gives size-1 dimensions stride 0; **do not write to the result in place** |
| `repeat` | yes | really copies the data, so memory grows by the repeat factor |

Why care about contiguity at all, if `reshape` copies for you? (1) A copy costs $O(\text{numel})$ time and memory, which matters inside a hot loop; (2) some kernels and APIs (`view`, many custom CUDA kernels, some `torch.compile` paths) require a contiguous input; (3) the memory access pattern of a non-contiguous tensor can make elementwise kernels slower.

### ⚠️ Common pitfalls
- **Using `reshape` instead of `permute`**: going from `(B, T, C, H, W)` to `(B, C, T, H, W)` requires `permute(0,2,1,3,4)`. `reshape(B, C, T, H, W)` gives the right shape but the data is **scrambled**.
- `x.transpose(1, 2).view(...)` raises an error; use `.reshape` or `.contiguous().view` instead.
- Modifying an `expand`ed tensor in place either raises an error or writes to several positions at once.
- A bare `squeeze()` also removes the batch dimension when the batch size happens to be 1; always write `squeeze(-1)` (or another explicit dim).
'''),
    code(r'''
x = torch.arange(12).reshape(3, 4)
print("x.stride()", x.stride(), "contiguous", x.is_contiguous())
i, j = 1, 2
assert x.flatten()[x.storage_offset() + i * x.stride(0) + j * x.stride(1)] == x[i, j]   # pos = o + sum_d i_d s_d
xt = x.t()
print("x.t().stride()", xt.stride(), "contiguous", xt.is_contiguous(), "same storage", xt.data_ptr() == x.data_ptr())
print("merge condition s0 == n1*s1 for x.t():", xt.stride(0) == xt.shape[1] * xt.stride(1), "-> view(12) must fail")
try:
    xt.view(12)
except RuntimeError as e:
    print("view on transposed ->", type(e).__name__)
y = xt.reshape(12)
print("reshape copies here:", y.data_ptr() != x.data_ptr(), y.tolist())

e = torch.zeros(3, 1).expand(3, 1000)
r = torch.zeros(3, 1).repeat(1, 1000)
print("expand stride", e.stride(), "storage elems", e.untyped_storage().nbytes() // 4)
print("repeat stride", r.stride(), "storage elems", r.untyped_storage().nbytes() // 4)

# reshape-instead-of-permute bug
v = torch.arange(2 * 3 * 4).reshape(1, 2, 3, 4)       # (B=1, T=2, C=3, HW=4)
right = v.permute(0, 2, 1, 3)                          # (B, C, T, HW)
wrong = v.reshape(1, 3, 2, 4)
print("permute == reshape ?", torch.equal(right, wrong))
'''),
    ex(r'''
def frames_to_batch(video):
    """video: (B, T, C, H, W) -> (B*T, C, H, W) so a 2D CNN can process every frame."""
    # TODO
    raise NotImplementedError


def batch_to_frames(x, B):
    """x: (B*T, C', H', W') -> (B, T, C', H', W'). Infer T from x.shape[0] // B."""
    # TODO
    raise NotImplementedError


def to_conv3d_layout(video):
    """(B, T, C, H, W) -> contiguous (B, C, T, H, W) for nn.Conv3d."""
    # TODO
    raise NotImplementedError
''', r'''
def frames_to_batch(video):
    """video: (B, T, C, H, W) -> (B*T, C, H, W) so a 2D CNN can process every frame."""
    B, T, C, H, W = video.shape
    return video.reshape(B * T, C, H, W)   # B,T adjacent in memory -> free view if contiguous


def batch_to_frames(x, B):
    """x: (B*T, C', H', W') -> (B, T, C', H', W'). Infer T from x.shape[0] // B."""
    BT = x.shape[0]
    assert BT % B == 0, f"{BT} not divisible by B={B}"
    return x.reshape(B, BT // B, *x.shape[1:])


def to_conv3d_layout(video):
    """(B, T, C, H, W) -> contiguous (B, C, T, H, W) for nn.Conv3d."""
    return video.permute(0, 2, 1, 3, 4).contiguous()
'''),
    code(r'''
video = torch.randn(2, 3, 4, 5, 6)
fb = frames_to_batch(video)
assert fb.shape == (6, 4, 5, 6)
assert_close(fb[4], video[1, 1])           # frame (b=1, t=1) -> row 1*3+1
conv = torch.nn.Conv2d(4, 7, 3, padding=1)
out = batch_to_frames(conv(fb), B=2)
assert out.shape == (2, 3, 7, 5, 6)
assert_close(out[1, 2], conv(video[1, 2][None])[0])
c3 = to_conv3d_layout(video)
assert c3.shape == (2, 4, 3, 5, 6) and c3.is_contiguous()
assert_close(c3[1, :, 2], video[1, 2])
print("✅ frames_to_batch / batch_to_frames / to_conv3d_layout")
'''),
    md(r'''
### Patchify (the first step of ViT, DiT, and video tokenizers)

Cut `(B, C, H, W)` into non-overlapping `p×p` patches and flatten each patch into one token:

$$ (B, C, H, W) \to (B, C, h, p, w, p) \to (B, h, w, p, p, C) \to (B, h\cdot w, p\cdot p\cdot C),\quad h=H/p,\ w=W/p$$

The key pattern is **reshape to split dimensions, permute to reorder, reshape to merge**. Splitting is always a free view (Section 4.3); a reshape that merges dimensions which are not adjacent in memory copies; and a dimension is only ever *moved* by `permute`.
Inside a token we use the order `(p, p, C)` (the MAE convention); `F.unfold` uses `(C, p, p)`. Always state which one you are using.

**Index bookkeeping (why the three steps are correct).** Write every pixel row as $y = i p + r$ and column as $x = j p + s$ with $0\le i<h$, $0\le r<p$, $0\le j<w$, $0\le s<p$; by the division algorithm this decomposition is unique. Then:
1. `reshape(B, C, h, p, w, p)` only splits dimensions, so $A[b,c,i,r,j,s]=x[b,c,\,ip+r,\,jp+s]$.
2. `permute(0, 2, 4, 3, 5, 1)` reorders the axes: $P[b,i,j,r,s,c]=A[b,c,i,r,j,s]$.
3. `reshape(B, h*w, p*p*C)` merges $(i,j)$ into the token index $t=iw+j$ and $(r,s,c)$ into the feature index $f=(rp+s)C+c$ (row-major merges).

Altogether
$$\text{tokens}[b,\; iw+j,\; (rp+s)C+c] = x[b,\; c,\; ip+r,\; jp+s].$$
For example, with $W=12$, $p=4$ (so $w=3$), the patch in grid row 1 and column 2 is token $1\cdot3+2=5$, and its top-left pixel is $(4, 8)$; the test below checks exactly this. `unpatchify` inverts each step in reverse order; the inverse of the permutation $(0,2,4,3,5,1)$ is $(0,5,1,3,2,4)$ (find where each original axis $b,c,i,r,j,s$ ended up). Cost: step 3 merges axes that are no longer adjacent in memory after the permute, so it copies, $O(BCHW)$ time and memory.

> 🗣️ **What to say out loud**
> "I'll assume H and W are divisible by the patch size; otherwise I'd either pad or raise. The trick is reshape to split, permute to reorder, reshape to merge — I never use reshape to move a dimension. I'll verify with a round-trip test: unpatchify(patchify(x)) should equal x exactly."
'''),
    ex(r'''
def patchify(x, p):
    """x: (B, C, H, W), patch size p (H % p == 0 and W % p == 0, else raise ValueError).
    Return tokens: (B, (H//p)*(W//p), p*p*C). Patches in row-major order over the (h, w) grid;
    inside each token the flattened order is (p_row, p_col, C).
    """
    # TODO
    raise NotImplementedError


def unpatchify(tokens, p, C, H, W):
    """Inverse of patchify: (B, (H//p)*(W//p), p*p*C) -> (B, C, H, W)."""
    # TODO
    raise NotImplementedError
''', r'''
def patchify(x, p):
    """x: (B, C, H, W), patch size p (H % p == 0 and W % p == 0, else raise ValueError).
    Return tokens: (B, (H//p)*(W//p), p*p*C). Patches in row-major order over the (h, w) grid;
    inside each token the flattened order is (p_row, p_col, C).
    """
    B, C, H, W = x.shape
    if H % p or W % p:
        raise ValueError(f"H={H}, W={W} not divisible by p={p}")
    h, w = H // p, W // p
    x = x.reshape(B, C, h, p, w, p)              # split H -> (h, p), W -> (w, p)
    x = x.permute(0, 2, 4, 3, 5, 1)              # (B, h, w, p, p, C)
    return x.reshape(B, h * w, p * p * C)


def unpatchify(tokens, p, C, H, W):
    """Inverse of patchify: (B, (H//p)*(W//p), p*p*C) -> (B, C, H, W)."""
    B = tokens.shape[0]
    h, w = H // p, W // p
    x = tokens.reshape(B, h, w, p, p, C)
    x = x.permute(0, 5, 1, 3, 2, 4)              # (B, C, h, p, w, p)
    return x.reshape(B, C, H, W)
'''),
    code(r'''
x = torch.randn(2, 3, 8, 12)
p = 4
tok = patchify(x, p)
assert tok.shape == (2, (8 // 4) * (12 // 4), 4 * 4 * 3)
# reference via F.unfold, whose per-patch order is (C, p, p)
ref = F.unfold(x, kernel_size=p, stride=p).transpose(1, 2)          # (B, L, C*p*p)
ref = ref.reshape(2, -1, 3, p, p).permute(0, 1, 3, 4, 2).reshape(2, -1, p * p * 3)
assert_close(tok, ref)
# patch (row 1, col 2) is the top-left at (4, 8)
assert_close(tok[0, 1 * 3 + 2].reshape(p, p, 3).permute(2, 0, 1), x[0, :, 4:8, 8:12])
assert_close(unpatchify(tok, p, 3, 8, 12), x, rtol=0, atol=0)
try:
    patchify(torch.randn(1, 3, 10, 12), 4); raise AssertionError("should raise")
except ValueError:
    pass
print("✅ patchify / unpatchify")
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. `einsum`: writing shapes as letters

The rule: input subscripts are separated by commas, and the output subscripts follow `->`; **letters that appear in the inputs but not in the output are summed over**.

**Formal semantics.** Let the operands be $X_1,\dots,X_K$ with subscript strings $S_1,\dots,S_K$, let $L$ be the set of all letters and $O\subseteq L$ the output letters. Every letter $\ell$ has one size $n_\ell$ (all its occurrences must agree). Then

$$\text{out}[\mathbf i_O] \;=\; \sum_{\mathbf i_{L\setminus O}}\ \prod_{k=1}^{K} X_k[\mathbf i_{S_k}],$$

where the sum runs over all values of the letters that are not in the output, and $\mathbf i_{S_k}$ means "read the index values of the letters of $S_k$ in that order". Everything else follows from this one formula:

| Role of a letter | Example | Effect |
|---|---|---|
| in the output and in one operand | `i` in `'ij->i'` | free index |
| in one operand only, not in the output | `j` in `'ij->i'` | summed out (a reduction, here a row sum) |
| in several operands and in the output | `b` in `'bij,bjk->bik'` | batch index (elementwise pairing) |
| in several operands, not in the output | `j` in `'ij,jk->ik'` | contracted (a matrix-product index) |
| repeated inside one operand | `'ii->i'` | diagonal: only entries with equal indices are read |

**Worked example.** `'bhqd,bhkd->bhqk'`: $b, h$ are batch letters, $q, k$ free, $d$ contracted, so $S[b,h,q,k]=\sum_d Q[b,h,q,d]\,K[b,h,k,d] = (QK^\top)[b,h,q,k]$. No explicit transpose is needed because you *name* the axes instead of positioning them.

**Implicit mode.** Without `->`, the output letters are those that appear exactly once, **sorted alphabetically**. So `'ij,jk'` means `'ij,jk->ik'`, but `'ba'` means `'ba->ab'`, a transpose. Always write the `->` part explicitly.

**Cost.** Evaluated literally, the formula loops over all $\prod_{\ell\in L} n_\ell$ index combinations; for the bilinear form `'ni,oij,nj->no'` that is $N\cdot O\cdot D_1\cdot D_2$ multiply-adds. PyTorch contracts the operands pairwise (left to right, or in an optimised order if `opt_einsum` is installed) and maps each pairwise contraction to a batched matrix multiplication, so with three or more operands the order and the size of the intermediates can matter.

| Operation | einsum |
|---|---|
| matmul | `'ij,jk->ik'` |
| batched matmul | `'bij,bjk->bik'` |
| outer product | `'i,j->ij'` |
| batched outer | `'bi,bj->bij'` |
| row-wise dot product | `'nd,nd->n'` |
| trace / diag | `'ii->'` / `'ii->i'` |
| attention scores | `'bhqd,bhkd->bhqk'` |
| attention output | `'bhqk,bhkd->bhqd'` |
| bilinear | `'ni,oij,nj->no'` |

`einsum` is readable and makes transpose mistakes hard to commit. Use it first to get the answer right, and then replace it with `@` or `bmm` if you need to optimise.

### Pairwise squared distances as one matrix product

**Notation.** $a\in\mathbb R^{N\times D}$ with rows $a_i$, $b\in\mathbb R^{M\times D}$ with rows $b_j$; we want $S\in\mathbb R^{N\times M}$ with $S_{ij}=\|a_i-b_j\|^2$. Expanding the square coordinate by coordinate,

$$S_{ij}=\sum_{d}(a_{id}-b_{jd})^2=\underbrace{\sum_d a_{id}^2}_{\|a_i\|^2\ \to\ (N,1)}+\underbrace{\sum_d b_{jd}^2}_{\|b_j\|^2\ \to\ (1,M)}-2\underbrace{\sum_d a_{id}b_{jd}}_{(ab^\top)_{ij}\ \to\ (N,M)} .$$

The three terms broadcast to `(N, M)`. Cost: one GEMM, $O(NMD)$ time and $O(NM)$ extra memory. The direct form `((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)` has the same time complexity but materialises an $N\times M\times D$ intermediate, i.e. $O(NMD)$ memory. The expansion is exact in real arithmetic but not in floating point; the note after the tests quantifies the error.

### The attention-score scale $1/\sqrt{D_h}$

**Assumption** (the usual initialisation heuristic): the entries of a query $q\in\mathbb R^{D_h}$ and a key $k\in\mathbb R^{D_h}$ are independent with mean 0 and variance 1. Then each product $q_dk_d$ has mean $0$ and variance $E[q_d^2]\,E[k_d^2]=1$, and the $D_h$ products are independent, so

$$\operatorname{Var}(q\cdot k)=\sum_{d=1}^{D_h}\operatorname{Var}(q_dk_d)=D_h,\qquad \operatorname{Var}\!\Big(\frac{q\cdot k}{\sqrt{D_h}}\Big)=1 .$$

Without the scale, the logits would have standard deviation $\sqrt{D_h}$ (8 for $D_h=64$), the softmax would be close to one-hot, and its gradients would be close to zero. Chapter 10 discusses this further.
'''),
    ex(r'''
def pairwise_sq_dists(a, b):
    """a: (N, D), b: (M, D) -> (N, M) squared Euclidean distances. No Python loops.
    Use ||a||^2 + ||b||^2 - 2 a.b ; clamp to >= 0 (rounding can make it slightly negative).
    """
    # TODO
    raise NotImplementedError


def batched_outer(a, b):
    """a: (B, N), b: (B, M) -> (B, N, M) with out[b, i, j] = a[b, i] * b[b, j]."""
    # TODO
    raise NotImplementedError


def bilinear(x1, x2, W, bias):
    """x1: (N, D1), x2: (N, D2), W: (O, D1, D2), bias: (O,) -> (N, O)
    out[n, o] = sum_ij x1[n,i] W[o,i,j] x2[n,j] + bias[o]   (same as F.bilinear)."""
    # TODO
    raise NotImplementedError
''', r'''
def pairwise_sq_dists(a, b):
    """a: (N, D), b: (M, D) -> (N, M) squared Euclidean distances. No Python loops.
    Use ||a||^2 + ||b||^2 - 2 a.b ; clamp to >= 0 (rounding can make it slightly negative).
    """
    a2 = (a * a).sum(-1, keepdim=True)       # (N, 1)
    b2 = (b * b).sum(-1)[None, :]            # (1, M)
    sq = a2 + b2 - 2 * a @ b.T               # (N, M)
    return sq.clamp_min(0)


def batched_outer(a, b):
    """a: (B, N), b: (B, M) -> (B, N, M) with out[b, i, j] = a[b, i] * b[b, j]."""
    return torch.einsum("bi,bj->bij", a, b)   # == a[:, :, None] * b[:, None, :]


def bilinear(x1, x2, W, bias):
    """x1: (N, D1), x2: (N, D2), W: (O, D1, D2), bias: (O,) -> (N, O)
    out[n, o] = sum_ij x1[n,i] W[o,i,j] x2[n,j] + bias[o]   (same as F.bilinear)."""
    return torch.einsum("ni,oij,nj->no", x1, W, x2) + bias
'''),
    code(r'''
a, b = torch.randn(5, 3), torch.randn(4, 3)
assert_close(pairwise_sq_dists(a, b), torch.cdist(a, b) ** 2, atol=1e-5, rtol=1e-5)
d_self = pairwise_sq_dists(a + 1000, a + 1000)           # large offset -> cancellation
assert (d_self >= 0).all(), "must clamp"
print("self-distance diag with offset 1000 (should be ~0):", d_self.diagonal().abs().max().item())

A, Bm = torch.randn(2, 3), torch.randn(2, 4)
assert_close(batched_outer(A, Bm), torch.bmm(A.unsqueeze(2), Bm.unsqueeze(1)))

x1, x2 = torch.randn(6, 3), torch.randn(6, 5)
Wt, bias = torch.randn(2, 3, 5), torch.randn(2)
assert_close(bilinear(x1, x2, Wt, bias), F.bilinear(x1, x2, Wt, bias), atol=1e-5, rtol=1e-5)
print("✅ pairwise_sq_dists / batched_outer / bilinear")
'''),
    md(r'''
💡 **Why the self-distances are not 0.** float32 rounds every operation with a relative error of at most $u=2^{-24}\approx6\times10^{-8}$ (the unit roundoff, Chapter 03). In the offset=1000 example each $\|a_i\|^2\approx3\times10^6$ (three coordinates of about 1000), so each of the terms $\|a_i\|^2$, $\|a_i\|^2$ and $2a_i\cdot a_i\approx6\times10^6$ already carries an absolute rounding error of order $u\cdot6\times10^6\approx0.4$ (the spacing between neighbouring float32 numbers near $3\times10^6$ is $0.25$). These errors do not cancel, so the computed $S_{ii}$ is of order $0.1$ to $1$ while the true value is $0$.
In general the absolute error is about $c\,u\,(\|a_i\|^2+\|b_j\|^2)$ for a small constant $c$, so the **relative** error of $S_{ij}$ is about $c\,u\,(\|a_i\|^2+\|b_j\|^2)/S_{ij}$, which is unbounded as the true distance goes to 0. This is **catastrophic cancellation**: subtracting two large, nearly equal numbers leaves only their rounding errors.
Fix: distances are translation-invariant, $\|(a_i-c)-(b_j-c)\|=\|a_i-b_j\|$, so subtracting a common centre $c$ (for example the mean of the data) shrinks the norms, and with them the error, without changing the exact answer. Alternatively use float64 ($u\approx1.1\times10^{-16}$). This matters in kNN and VQ codebook lookup; Chapter 03 analyses the same effect for variances.
'''),
    ex(r'''
def attention_scores(q, k, mask=None):
    """q: (B, H, Tq, Dh), k: (B, H, Tk, Dh). Return scaled scores (B, H, Tq, Tk):
        scores = q k^T / sqrt(Dh)
    mask: optional bool tensor broadcastable to (B, H, Tq, Tk), True = may attend.
    Masked-out positions must be -inf. Use einsum + masked_fill.
    """
    # TODO
    raise NotImplementedError
''', r'''
def attention_scores(q, k, mask=None):
    """q: (B, H, Tq, Dh), k: (B, H, Tk, Dh). Return scaled scores (B, H, Tq, Tk):
        scores = q k^T / sqrt(Dh)
    mask: optional bool tensor broadcastable to (B, H, Tq, Tk), True = may attend.
    Masked-out positions must be -inf. Use einsum + masked_fill.
    """
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    return scores
'''),
    code(r'''
q, k, v = torch.randn(2, 3, 4, 8), torch.randn(2, 3, 6, 8), torch.randn(2, 3, 6, 8)
s = attention_scores(q, k)
assert_close(s, q @ k.transpose(-2, -1) / math.sqrt(8))
keep = torch.rand(2, 1, 4, 6) > 0.3
keep[..., 0] = True                                    # every query sees >= 1 key
s = attention_scores(q, k, keep)
assert torch.isinf(s[~keep.expand_as(s)]).all()
out = torch.softmax(s, -1) @ v
ref = F.scaled_dot_product_attention(q, k, v, attn_mask=keep)
assert_close(out, ref, atol=1e-5, rtol=1e-5)
print("✅ attention_scores (matches SDPA)")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. Indexing: fancy indexing, `gather`, `scatter_add_`, `index_select`

| API | Semantics | Typical use |
|---|---|---|
| `x[idx]` (LongTensor) | picks rows along dim 0 (copies) | embedding lookup |
| `x[rows, cols]` | picks element pairs; shape = broadcast(rows, cols) | the logit of each row's label |
| `x.index_select(dim, idx)` | picks whole slices along any dim | selecting channels or frames |
| `x.gather(dim, idx)` | `out[i][j] = x[i][idx[i][j]]` (dim=1); **idx has the same shape as out** | picking a different column in each row |
| `x.scatter_(dim, idx, src)` | the inverse of gather: writes values | one-hot encoding |
| `x.scatter_add_(dim, idx, src)` / `index_add_` | accumulating write (repeated indices add up) | segment sums, bincount, gradient aggregation |
| `torch.where(cond, a, b)` | elementwise selection | piecewise functions |
| `x.masked_fill(mask, v)` | fills positions where the mask is True with v | attention masks |
| `x[mask]` | boolean indexing gives a **1D** result (data-dependent shape) | selecting valid tokens |

**Precise definitions for a general `dim`.** Let $x$ have $k$ dimensions and let `idx` be a long tensor with the **same number of dimensions** $k$. For `gather` along dimension $d$, the index tensor replaces the $d$-th coordinate:

$$\texttt{out}[i_0,\dots,i_{k-1}] = x[i_0,\dots,i_{d-1},\ \texttt{idx}[i_0,\dots,i_{k-1}],\ i_{d+1},\dots,i_{k-1}],$$

so `out.shape == idx.shape`, and `idx.size(e) <= x.size(e)` is required for $e\ne d$. `scatter_add_` writes in the opposite direction and accumulates:

$$\texttt{out}[i_0,\dots,\texttt{idx}[\mathbf i],\dots,i_{k-1}] \mathrel{+}= \texttt{src}[\mathbf i]\quad\text{for every index } \mathbf i \text{ of idx}.$$

**`scatter_add` is the adjoint (transpose) of `gather`.** Take the 1D case $y_i = x_{\text{idx}_i}$. For any $g$ of the same shape as $y$,

$$\langle \text{gather}(x),\, g\rangle=\sum_i x_{\text{idx}_i}\,g_i=\sum_j x_j\!\!\sum_{i:\,\text{idx}_i=j}\!\! g_i=\langle x,\ \text{scatter\_add}(g)\rangle .$$

Two consequences: (1) the backward pass of `gather` (and of fancy indexing and embedding lookup) is a `scatter_add` of the upstream gradient, because $\partial L/\partial x_j=\sum_{i:\,\text{idx}_i=j}\partial L/\partial y_i$; (2) when an index repeats, the contributions must **add**, which is exactly why a plain overwrite (`x[idx] = ...`) is the wrong primitive for accumulation.

### ⚠️ Common pitfalls
- With repeated entries in `idx`, `x[idx] = val` performs an overwrite in which it is **unspecified which write wins** (on GPU it can vary between runs), not an accumulation. Use `index_add_` or `scatter_add_` to accumulate. `x[idx] += v` is no better: Python runs it as `tmp = x[idx]` (a copy), `tmp += v`, `x[idx] = tmp`, so a repeated position receives the same value $x_j+v$ several times and ends up incremented once.
- The `index` of `gather` must have the **same number of dimensions** as the input (use `unsqueeze` if needed).
- The output shape of `x[mask]` depends on the data, which is unfriendly to `torch.compile` and ONNX; prefer `where` or multiplying by the mask when you can.
- With ties in `topk`, filtering by "value >= the k-th largest" keeps more than k entries; use `scatter` with the returned indices to keep exactly k. (Reason: a threshold test keeps *every* entry equal to the $k$-th value, while `topk` returns exactly $k$ distinct positions.)
'''),
    code(r'''
logits = torch.tensor([[2.0, 0.5, -1.0], [0.1, 0.2, 3.0]])
labels = torch.tensor([0, 2])
print("fancy  :", logits[torch.arange(2), labels])
print("gather :", logits.gather(1, labels[:, None]).squeeze(1))
print("index_select cols [2,0]:\n", logits.index_select(1, torch.tensor([2, 0])))
print("where  :", torch.where(logits > 0, logits, torch.zeros_like(logits)))
print("cumsum :", torch.tensor([3, 1, 2]).cumsum(0), " exclusive:", torch.tensor([3, 1, 2]).cumsum(0) - torch.tensor([3, 1, 2]))
vals, idx = logits.topk(2, dim=-1); print("topk   :", vals, idx)
sv, si = logits.sort(dim=-1, descending=True); print("sort   :", si)
acc = torch.zeros(3); acc[torch.tensor([0, 0, 1])] += 1.0
print("x[idx] += 1 with dup idx ->", acc, "(NOT accumulated!)")
print("index_add_                ->", torch.zeros(3).index_add_(0, torch.tensor([0, 0, 1]), torch.ones(3)))

# adjointness: <gather(x), g> == <x, scatter_add(g)>, and autograd's gather-backward is that scatter_add
xg = torch.randn(4, requires_grad=True); gi = torch.tensor([2, 0, 2, 2, 1]); g = torch.randn(5)
lhs = (xg.gather(0, gi) * g).sum()
rhs = (xg * torch.zeros(4).scatter_add(0, gi, g)).sum()
assert torch.allclose(lhs, rhs)
lhs.backward()
assert torch.allclose(xg.grad, torch.zeros(4).scatter_add(0, gi, g))
print("gather backward == scatter_add of the upstream gradient:", xg.grad)
'''),
    ex(r'''
def gather_label_logits(logits, labels):
    """logits: (N, C), labels: (N,) long -> (N,) with out[i] = logits[i, labels[i]]. Use gather."""
    # TODO
    raise NotImplementedError


def one_hot_scatter(labels, num_classes):
    """labels: long tensor of ANY shape (*) with values in [0, num_classes) -> (*, num_classes) int64.
    Implement with scatter_ (not F.one_hot). Raise ValueError if any label is out of range.
    """
    # TODO
    raise NotImplementedError
''', r'''
def gather_label_logits(logits, labels):
    """logits: (N, C), labels: (N,) long -> (N,) with out[i] = logits[i, labels[i]]. Use gather."""
    return logits.gather(1, labels.unsqueeze(1)).squeeze(1)    # index must have same ndim as input


def one_hot_scatter(labels, num_classes):
    """labels: long tensor of ANY shape (*) with values in [0, num_classes) -> (*, num_classes) int64.
    Implement with scatter_ (not F.one_hot). Raise ValueError if any label is out of range.
    """
    if labels.numel() and (labels.min() < 0 or labels.max() >= num_classes):
        raise ValueError("label out of range")
    out = torch.zeros(*labels.shape, num_classes, dtype=torch.long, device=labels.device)
    out.scatter_(-1, labels.unsqueeze(-1), 1)
    return out
'''),
    code(r'''
logits = torch.randn(7, 5); labels = torch.randint(0, 5, (7,))
assert_close(gather_label_logits(logits, labels), logits[torch.arange(7), labels])
lab = torch.randint(0, 6, (2, 3, 4))
assert same_values(one_hot_scatter(lab, 6), F.one_hot(lab, 6))
assert one_hot_scatter(torch.tensor([], dtype=torch.long), 3).shape == (0, 3)
try:
    one_hot_scatter(torch.tensor([0, 3]), 3); raise AssertionError("should raise")
except ValueError:
    pass
print("✅ gather_label_logits / one_hot_scatter")
'''),
    ex(r'''
def segment_sum(values, seg_ids, num_segments):
    """values: (N, D) float, seg_ids: (N,) long in [0, num_segments).
    Return (num_segments, D): out[s] = sum of values[i] with seg_ids[i] == s. Use scatter_add_ (or index_add_).
    Empty segments -> zeros.
    """
    # TODO
    raise NotImplementedError


def segment_mean(values, seg_ids, num_segments):
    """Same shapes as segment_sum; mean per segment. Use torch.bincount(minlength=...) for counts.
    Empty segments -> zeros (not NaN).
    """
    # TODO
    raise NotImplementedError
''', r'''
def segment_sum(values, seg_ids, num_segments):
    """values: (N, D) float, seg_ids: (N,) long in [0, num_segments).
    Return (num_segments, D): out[s] = sum of values[i] with seg_ids[i] == s. Use scatter_add_ (or index_add_).
    Empty segments -> zeros.
    """
    D = values.shape[1]
    out = values.new_zeros(num_segments, D)
    idx = seg_ids.unsqueeze(1).expand(-1, D)           # (N, D): scatter_add_ needs index same shape as src
    return out.scatter_add_(0, idx, values)


def segment_mean(values, seg_ids, num_segments):
    """Same shapes as segment_sum; mean per segment. Use torch.bincount(minlength=...) for counts.
    Empty segments -> zeros (not NaN).
    """
    s = segment_sum(values, seg_ids, num_segments)
    cnt = torch.bincount(seg_ids, minlength=num_segments).to(values.dtype)   # (S,)
    return s / cnt.clamp_min(1).unsqueeze(1)
'''),
    code(r'''
vals = torch.randn(10, 3); seg = torch.tensor([0, 2, 2, 0, 4, 4, 4, 0, 2, 4]); S = 6
ref = torch.stack([vals[seg == s].sum(0) for s in range(S)])
assert_close(segment_sum(vals, seg, S), ref)
assert_close(segment_sum(vals, seg, S), torch.zeros(S, 3).index_add_(0, seg, vals))
ref_mean = torch.stack([vals[seg == s].mean(0) if (seg == s).any() else torch.zeros(3) for s in range(S)])
out = segment_mean(vals, seg, S)
assert_close(out, ref_mean)
assert torch.isfinite(out).all()
print("✅ segment_sum / segment_mean")
'''),
    ex(r'''
def topk_filter(logits, k):
    """logits: (B, V). Keep exactly the top-k entries of each row, set the rest to -inf
    (top-k sampling filter). Must keep EXACTLY k per row even with ties. Return same shape.
    """
    # TODO
    raise NotImplementedError
''', r'''
def topk_filter(logits, k):
    """logits: (B, V). Keep exactly the top-k entries of each row, set the rest to -inf
    (top-k sampling filter). Must keep EXACTLY k per row even with ties. Return same shape.
    """
    k = min(k, logits.shape[-1])
    vals, idx = logits.topk(k, dim=-1)                       # (B, k)
    out = torch.full_like(logits, float("-inf"))
    return out.scatter(-1, idx, vals)
'''),
    code(r'''
lg = torch.randn(4, 10)
f = topk_filter(lg, 3)
assert (torch.isfinite(f).sum(-1) == 3).all()
assert_close(f.max(-1).values, lg.max(-1).values)
ties = torch.tensor([[1.0, 2.0, 2.0, 2.0, 0.0]])
assert torch.isfinite(topk_filter(ties, 2)).sum() == 2, "threshold-based filtering would keep 3 here"
assert torch.isfinite(topk_filter(lg, 100)).all()
print("✅ topk_filter")
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. Masks and sliding windows: causal mask, padding mask, `unfold`

Convention (always state it explicitly): in this chapter, for a **boolean mask, True means the position may be attended to / is valid** (this matches the boolean `attn_mask` of `F.scaled_dot_product_attention`).
The `key_padding_mask` of `nn.MultiheadAttention` is the opposite: **True means ignore**. This is a common source of bugs.

**Notation.** Queries are indexed by $i\in\{0,\dots,T_q-1\}$ and keys by $j\in\{0,\dots,T_k-1\}$; $\text{pos}(i)$ is the absolute position of query $i$ in the sequence. A mask is a boolean matrix $M\in\{0,1\}^{T_q\times T_k}$.

**Causal mask** ($T_q=T_k=T$, $\text{pos}(i)=i$): query $i$ may only see keys $j \le i$, which is `torch.tril(torch.ones(T, T, dtype=torch.bool))`. Row $i$ has $i+1$ allowed keys.

**KV-cache case** ($T_q < T_k$): the cache holds positions $0,\dots,T_k-1$ and the new queries are the **last** $T_q$ of them, so $\text{pos}(i)=T_k-T_q+i$ and the causal condition $j\le\text{pos}(i)$ becomes $j \le T_k - T_q + i$ (bottom-right alignment: the last query row is all True).
Note that SDPA's `is_causal=True` uses top-left alignment ($j\le i$) when $T_q \ne T_k$, which is wrong for this case.

**Sliding-window (local) causal**: $0 \le \text{pos}(i) - j < w$, i.e. each query sees itself and the $w-1$ previous keys (fewer near the start).

**Implementation by broadcasting.** Build `qpos` with shape `(Tq, 1)` and `kpos` with shape `(1, Tk)`; their difference has shape `(Tq, Tk)` (Section 2) and every condition above is a comparison on it. Memory: $T_qT_k$ booleans.

> 🗣️ **What to say out loud**
> "Let me state the mask convention first: True means the query is allowed to attend to that key. For the cached-decoding case where there are fewer queries than keys, I'll align the mask to the bottom-right, since the new queries are the last positions of the sequence."
'''),
    ex(r'''
def causal_mask(Tq, Tk=None, window=None):
    """Bool mask (Tq, Tk), True = allowed. Tk defaults to Tq.
    Queries are the LAST Tq positions of a length-Tk sequence (bottom-right aligned, KV-cache style):
    query i has absolute position Tk - Tq + i and may attend key j iff j <= Tk - Tq + i.
    If window is given, additionally require (abs_pos_i - j) < window (sliding-window attention).
    Use broadcasting of aranges (no loops, no tril).
    """
    # TODO
    raise NotImplementedError


def padding_mask(lengths, T=None):
    """lengths: (B,) long. Return (B, T) bool, True for valid positions t < lengths[b].
    T defaults to lengths.max(). No loops."""
    # TODO
    raise NotImplementedError
''', r'''
def causal_mask(Tq, Tk=None, window=None):
    """Bool mask (Tq, Tk), True = allowed. Tk defaults to Tq.
    Queries are the LAST Tq positions of a length-Tk sequence (bottom-right aligned, KV-cache style):
    query i has absolute position Tk - Tq + i and may attend key j iff j <= Tk - Tq + i.
    If window is given, additionally require (abs_pos_i - j) < window (sliding-window attention).
    Use broadcasting of aranges (no loops, no tril).
    """
    Tk = Tq if Tk is None else Tk
    qpos = torch.arange(Tq)[:, None] + (Tk - Tq)    # (Tq, 1) absolute positions
    kpos = torch.arange(Tk)[None, :]                # (1, Tk)
    diff = qpos - kpos                              # (Tq, Tk)
    m = diff >= 0
    if window is not None:
        m = m & (diff < window)
    return m


def padding_mask(lengths, T=None):
    """lengths: (B,) long. Return (B, T) bool, True for valid positions t < lengths[b].
    T defaults to lengths.max(). No loops."""
    T = int(lengths.max()) if T is None else T
    return torch.arange(T, device=lengths.device)[None, :] < lengths[:, None]
'''),
    code(r'''
assert same_values(causal_mask(5), torch.tril(torch.ones(5, 5, dtype=torch.bool)))
m = causal_mask(2, 4)
assert m.tolist() == [[True, True, True, False], [True, True, True, True]]
assert causal_mask(1, 7).all()                          # single decoding step sees everything
w = causal_mask(5, window=2)
assert w.tolist()[3] == [False, False, True, True, False]
assert same_values(causal_mask(5, window=2), torch.tril(torch.ones(5, 5, dtype=torch.bool)) & ~torch.tril(torch.ones(5, 5, dtype=torch.bool), -2))
pm = padding_mask(torch.tensor([3, 0, 5]))
assert pm.shape == (3, 5) and pm.sum(1).tolist() == [3, 0, 5]
assert padding_mask(torch.tensor([2]), T=4).tolist() == [[True, True, False, False]]
# combine: causal + key padding -> (B, 1, T, T) broadcastable to (B, H, T, T)
combined = causal_mask(5)[None, None] & padding_mask(torch.tensor([3, 5]))[:, None, None, :]
assert combined.shape == (2, 1, 5, 5)
print("✅ causal_mask / padding_mask")
'''),
    ex(r'''
def ragged_to_padded(flat, lengths, pad_value=0.0):
    """flat: (sum(lengths), D) -- sequences concatenated; lengths: (B,) long (may contain 0).
    Return (padded, mask): padded (B, Tmax, D) filled with pad_value at invalid positions,
    mask (B, Tmax) bool True = valid. No Python loops (hint: padding_mask + boolean-index assignment).
    """
    # TODO
    raise NotImplementedError
''', r'''
def ragged_to_padded(flat, lengths, pad_value=0.0):
    """flat: (sum(lengths), D) -- sequences concatenated; lengths: (B,) long (may contain 0).
    Return (padded, mask): padded (B, Tmax, D) filled with pad_value at invalid positions,
    mask (B, Tmax) bool True = valid. No Python loops (hint: padding_mask + boolean-index assignment).
    """
    assert flat.shape[0] == int(lengths.sum())
    mask = padding_mask(lengths)                              # (B, Tmax)
    padded = flat.new_full((lengths.shape[0], mask.shape[1], flat.shape[1]), pad_value)
    padded[mask] = flat          # boolean index enumerates (b, t) in row-major order == concat order
    return padded, mask
'''),
    code(r'''
lengths = torch.tensor([3, 0, 1, 4])
flat = torch.randn(int(lengths.sum()), 2)
padded, mask = ragged_to_padded(flat, lengths, pad_value=-1.0)
ref = torch.nn.utils.rnn.pad_sequence(list(torch.split(flat, lengths.tolist())), batch_first=True, padding_value=-1.0)
assert_close(padded, ref)
assert mask.sum().item() == int(lengths.sum())
assert_close(padded[mask], flat)               # round trip
print("✅ ragged_to_padded")
'''),
    md(r'''
### Sliding windows: `Tensor.unfold(dim, size, step)`

`x.unfold(dim, k, s)` extracts windows of length k with step s along `dim`: that dimension becomes the number of windows $L = \lfloor (T-k)/s \rfloor + 1$, and a new dimension of size k is appended at the **end**. It returns a **view (no copy)** using a stride trick.
(Do not confuse it with `F.unfold`, which is im2col for `(N, C, H, W)` inputs.)

**Deriving $L$** (assume $T\ge k$). Window $l$ covers positions $ls,\dots,ls+k-1$, and it fits iff $ls+k-1\le T-1$, i.e. $l\le (T-k)/s$. The valid $l$ are $0,1,\dots,\lfloor (T-k)/s\rfloor$, which is $\lfloor (T-k)/s\rfloor+1$ windows.

**Why it is a view.** If `dim` has stride $\sigma$, element $r$ of window $l$ is at position $(ls+r)\sigma = l\,(s\sigma) + r\,\sigma$. So the window dimension gets stride $s\sigma$ and the new in-window dimension gets stride $\sigma$: both are plain strides over the same storage (overlapping windows simply share memory when $s<k$).

**Moving average via prefix sums.** Let $c_0=0$ and $c_t=\sum_{u<t}x_u$ (an exclusive prefix sum, $T+1$ entries). Then for every window start $t$,
$$\sum_{u=t}^{t+k-1}x_u = c_{t+k}-c_t ,$$
because the terms with $u<t$ cancel. This costs $O(BTD)$ instead of $O(BTDk)$ for summing each window. The price is numerical: $c_t$ grows with $t$, and the difference of two large prefix sums has an absolute error of about $u\,|c_{t+k}|$ (the same cancellation as in Section 5). For long series use float64 accumulation or a convolution.
'''),
    ex(r'''
def sliding_windows(x, k, s):
    """x: (B, T, D) -> (B, L, k, D) with L = (T - k) // s + 1;
    out[b, l] = x[b, l*s : l*s + k]. Use Tensor.unfold (no loops, no copy)."""
    # TODO
    raise NotImplementedError


def moving_average(x, k):
    """x: (B, T, D) -> (B, T - k + 1, D): mean over each length-k window (stride 1).
    Implement with cumsum (O(T), no unfold): window sum = c[t+k] - c[t] where c is an exclusive prefix sum."""
    # TODO
    raise NotImplementedError
''', r'''
def sliding_windows(x, k, s):
    """x: (B, T, D) -> (B, L, k, D) with L = (T - k) // s + 1;
    out[b, l] = x[b, l*s : l*s + k]. Use Tensor.unfold (no loops, no copy)."""
    return x.unfold(1, k, s).transpose(-1, -2)          # (B, L, D, k) -> (B, L, k, D)


def moving_average(x, k):
    """x: (B, T, D) -> (B, T - k + 1, D): mean over each length-k window (stride 1).
    Implement with cumsum (O(T), no unfold): window sum = c[t+k] - c[t] where c is an exclusive prefix sum."""
    c = torch.cat([x.new_zeros(x.shape[0], 1, x.shape[2]), x.cumsum(1)], dim=1)   # (B, T+1, D)
    return (c[:, k:] - c[:, :-k]) / k
'''),
    code(r'''
x = torch.randn(2, 10, 3)
w = sliding_windows(x, 4, 3)
ref = torch.stack([x[:, l * 3:l * 3 + 4] for l in range((10 - 4) // 3 + 1)], dim=1)
assert w.shape == (2, 3, 4, 3)
assert_close(w, ref)
print("tip: Tensor.unfold returns a view (no copy):", w.data_ptr() == x.data_ptr())
ma = moving_average(x, 4)
assert_close(ma, sliding_windows(x, 4, 1).mean(2), atol=1e-5, rtol=1e-5)
assert_close(moving_average(x, 1), x, atol=1e-6, rtol=1e-6)
print("✅ sliding_windows / moving_average")
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Summary checklist (say it out loud while you code)

1. **State the shapes** of every input and output, and write tests with small, mutually different sizes (for example B=2, T=3, D=4).
2. **Reductions**: over which dimension? `keepdim`? Biased or unbiased?
3. **Broadcasting**: `(N,)` vs `(N,1)`? Square shapes can hide bugs.
4. **Layout**: use `permute` to move dimensions; use `reshape` only to split or merge **adjacent** dimensions.
5. **Edge cases**: empty sequences or length 0, fully masked rows, repeated indices, ties, and patch sizes that do not divide the image.
6. **Validate**: compare with a PyTorch reference (`torch.testing.assert_close`) and work through one tiny 2×3 example by hand.

> 🗣️ **What to say out loud**
> "Let me sanity-check with a tiny example where I can compute the answer by hand, and then compare against the PyTorch reference on random inputs with non-square shapes so broadcasting mistakes can't hide."
'''),
    md(r'''
## Follow-up Q&A

**Q1. What is the difference between `view` and `reshape`? When does `view` fail?**
<details><summary>Answers</summary>

Both have the same logical result (row-major flatten, then row-major refill). `view` never copies and only succeeds when the new shape can be expressed with new strides over the existing storage: splitting a dimension is always possible, while merging adjacent dimensions $d, d+1$ requires $s_d = n_{d+1}s_{d+1}$ (Section 4.3). It therefore fails, for example, when you merge dimensions that a transpose has permuted apart. `reshape` returns a view when it can and copies otherwise ($O(\text{numel})$), so its result **may or may not** share memory with the original. Relying on that for in-place modification is dangerous.
</details>

**Q2. What is the difference between `expand` and `repeat`?**
<details><summary>Answers</summary>

`expand` can only grow size-1 dimensions, does so by setting the stride to 0, and is therefore **zero-copy**; you must not write to the result in place. `repeat` genuinely copies the data, so memory grows by the repeat factor. When you need broadcasting, prefer `expand` (or rely on implicit broadcasting).
</details>

**Q3. Why can't you use `reshape` to turn `(B, T, C, H, W)` into `(B, C, T, H, W)`?**
<details><summary>Answers</summary>

`reshape` reinterprets the data in memory order and does not move elements; changing the **order** of dimensions requires `permute(0, 2, 1, 3, 4)`. With `reshape` the shape looks right but the contents are scrambled, and nothing raises an error. If you later need `view` or a high-performance kernel, add `.contiguous()`.
</details>

**Q4. What happens with `x[idx] += 1` when `idx` has repeats? How do you accumulate correctly?**
<details><summary>Answers</summary>

`x[idx] += 1` is executed as a read-modify-write: `tmp = x[idx]` (a gathered copy), `tmp += 1`, `x[idx] = tmp`. Every copy of a repeated position $j$ holds the same value $x_j + 1$, so writing them back increments $x_j$ only once. The correct tools are `x.index_add_(0, idx, ones)`, `x.scatter_add_(...)`, `torch.bincount`, or `x.index_put_((idx,), vals, accumulate=True)`.
</details>

**Q5. How do you compute N×M pairwise distances without loops? What numerical problems arise?**
<details><summary>Answers</summary>

Use $\|a_i-b_j\|^2=\|a_i\|^2 + \|b_j\|^2 - 2a_i\cdot b_j$ with broadcasting: `(N,1) + (1,M) - 2 (N,M)`, one GEMM, $O(NMD)$ time and $O(NM)$ memory. The problem is catastrophic cancellation: the absolute rounding error is about $u(\|a_i\|^2+\|b_j\|^2)$, so small true distances are dominated by noise and can even come out negative; apply `clamp_min(0)`. If you then take a square root, note $\frac{d}{ds}\sqrt s = \frac{1}{2\sqrt s}\to\infty$ as $s\to0$, so use `sqrt(s + eps)` or take the root only where the value is positive. If the data has a large offset, centre it first (distances are translation-invariant, so this is exact). When $O(NM)$ memory is too large, process the rows of $a$ in chunks.
</details>

**Q6. Which is better, `gather` or fancy indexing `x[torch.arange(N), labels]`?**
<details><summary>Answers</summary>

They give the same result. `gather` works for any dim and suits higher-rank tensors (for example picking the label logit of shape `(B, T)` from `(B, T, V)`: `x.gather(-1, y.unsqueeze(-1)).squeeze(-1)`). Fancy indexing reads well but needs several aranges and broadcasting in higher dimensions. Both support backpropagation, and their backward pass is the same: a `scatter_add` of the upstream gradient into a zero tensor of the input's shape (Section 6, adjointness), so positions that were selected several times receive the sum of their gradients.
</details>

**Q7. What should you watch out for with the causal mask during KV-cache decoding (Tq < Tk)?**
<details><summary>Answers</summary>

The new queries correspond to the last Tq positions of the sequence, so the mask must be bottom-right aligned: allow $j \le T_k - T_q + i$. Using `tril(ones(Tq, Tk))` directly is top-left aligned and would hide most of the history from the new tokens. Single-step decoding (Tq=1) needs no causal mask at all (only a padding mask).
</details>

**Q8. What happens when you apply softmax to a fully masked row?**
<details><summary>Answers</summary>

The whole row is `-inf`, so `max = -inf`, and `x - max` $=-\infty-(-\infty)$, which IEEE 754 defines as NaN; the output is NaN, which then contaminates everything downstream through matmuls. Fixes: make sure every query can see at least one key; or use a large finite negative number (such as `torch.finfo(dtype).min`) instead of -inf; or explicitly zero fully masked rows after the softmax (see `masked_softmax` in Chapter 03).
</details>

**Q9. Why is boolean indexing `x[mask]` discouraged in production and compiled code?**
<details><summary>Answers</summary>

The output shape depends on the data, which forces a host-device synchronisation (the GPU must first count the True entries), causes `torch.compile` graph breaks, and prevents static memory allocation. Alternatives that keep a fixed shape: `torch.where`, multiplying by the mask, or `masked_fill`.
</details>

**Q10. How can you check whether one tensor is a view of another?**
<details><summary>Answers</summary>

Compare `x.untyped_storage().data_ptr()` (shared storage), or check `x._base is y`. `data_ptr()` is the address of the first element, which can differ for a sliced view, so comparing the storage is more reliable. Inspecting `stride()` also helps you understand the layout.
</details>
'''),
]
