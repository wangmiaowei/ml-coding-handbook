from build import md, code, ex

CELLS = [
    md(r'''
# 16 · Vision Ops from Scratch

> Autoregressive video models generate interactive video frame by frame. Video = a stack of images + temporal correspondences (optical flow / warping).
> Vision interviews frequently hand you a "familiar vision operator" (bilinear sampling, `grid_sample`, ROI Align, Gaussian blur, SSIM, ...) and ask you to write it **from first principles**, then check it against the PyTorch / torchvision reference.

**Learning goals**
1. Get the **coordinate conventions** completely straight: pixel center, `align_corners=True/False`, (x, y) vs (row, col), half-pixel offset.
2. Implement from scratch bilinear sampling → `grid_sample` → `affine_grid` → **optical-flow backward warping** (including the forward-backward occlusion check).
3. Implement bilinear resize and **ROI Align**, and match `F.interpolate` / `torchvision.ops.roi_align` element by element.
4. Image filtering: separable Gaussian, Sobel, finite differences; histogram equalization (`bincount` + `cumsum`).
5. **Broadcasting** for color spaces and ImageNet normalize; batch-level vectorized data augmentation (per-sample crop / flip + box transforms).
6. ViT patch embedding (`Conv2d(k=p, s=p)` ≡ patchify + Linear), 2D sincos positional embedding.
7. Metrics: PSNR, SSIM, IoU / Dice (including empty masks), and **temporal consistency** in world models (flow-warped masked L1).

**Estimated time**: 3 – 3.5 hours (write the exercises yourself first, then look at the solutions).

**How to use**: for each exercise, first read the shape / semantic conventions in the docstring → write the intermediate shapes in comments → implement → run the next test cell. All tests run on CPU and finish within seconds.
'''),
    code(r'''
# Import order matters on some Windows setups: importing torch first breaks torchvision's PIL import (a DLL error),
# so PIL is imported before torch here. On other platforms the order makes no difference.
try:
    import PIL.Image  # noqa: F401
except Exception:
    pass
import math
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import torchvision
    from torchvision.ops import roi_align as tv_roi_align
    import torchvision.transforms.functional as TF
    HAS_TV = True
    _tv_ver = torchvision.__version__
except Exception as e:  # keep the notebook runnable without torchvision
    HAS_TV = False
    _tv_ver = "unavailable (" + type(e).__name__ + ")"

warnings.filterwarnings("ignore", message=".*unit-size grids.*")   # we test the size-1 edge case on purpose
torch.manual_seed(0)
print("torch", torch.__version__, "| torchvision", _tv_ver, "| numpy", np.__version__)

def close(a, b, atol=1e-6, rtol=1e-6):
    # value comparison via the shared helper: accepts tensors or arrays, float32 or float64
    return is_close(a, b, rtol=rtol, atol=atol)
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Coordinate conventions: pixel center and `align_corners`

The most error-prone part of the whole vision-operator world is **coordinates**. Fix the conventions first.

**Notation.** One image axis has $S$ pixels ($S=W$ for the x axis, $S=H$ for the y axis). $i$ is a continuous **pixel coordinate** along that axis and $x$ the corresponding **normalized coordinate**. Both are real numbers (fractional values are allowed), and the maps below are applied independently per axis.

- **Pixel-center convention (assumption used throughout this notebook)**: the **center** of pixel $k\in\{0,\dots,S-1\}$ sits exactly at the integer coordinate $i=k$. Pixel $k$ covers the continuous interval $[k-\tfrac12,\ k+\tfrac12]$, so the whole image covers $[-\tfrac12,\ S-\tfrac12]$.
  - The other common convention, **pixel-edge coordinates** $u = i + \tfrac12$, puts pixel $k$ on $[k, k+1)$ and the image on $[0, S]$. Boxes (§6, §10) use it. Every "$\pm 0.5$" in this notebook converts between the two conventions.
- **Normalized coords** (used by `F.grid_sample` / `F.affine_grid`): the image spans roughly $[-1, 1]$ on each axis, and **the last dimension of a grid is (x, y)**, i.e. (width, height) order. That is exactly the opposite of tensor indexing `img[row, col] = img[y, x]`.

**Deriving the two mappings.** The map must be affine, $x = a\,i + b$, so that straight lines and uniform spacing are preserved. Two anchor points fix $a$ and $b$:

1. `align_corners=True` anchors the **centers** of the corner pixels: $i=0 \mapsto -1$ and $i=S-1 \mapsto +1$.
   - From $b=-1$ and $a(S-1)-1=1$ we get $a=\frac{2}{S-1}$, so $x=\frac{2i}{S-1}-1$.
   - Solving for $i$ gives $i=\frac{(x+1)(S-1)}{2}$.
2. `align_corners=False` anchors the **outer edges** of the corner pixels: $i=-\tfrac12 \mapsto -1$ and $i=S-\tfrac12 \mapsto +1$.
   - Subtracting the two equations gives $aS = 2$, so $a=\frac{2}{S}$.
   - Then $b = -1 + \frac{a}{2} = \frac1S - 1$, so $x=\frac{2i+1}{S}-1$ and $i=\frac{(x+1)S-1}{2}$.

| | `-1` corresponds to | `+1` corresponds to | spacing between adjacent pixel centers | pixel → norm | norm → pixel |
|---|---|---|---|---|---|
| `align_corners=True` | the **center** of the first pixel ($i=0$) | the **center** of the last pixel ($i=S-1$) | $\frac{2}{S-1}$ | $x = \frac{2i}{S-1} - 1$ | $i = \frac{(x+1)(S-1)}{2}$ |
| `align_corners=False` | the **left edge** of the first pixel ($i=-0.5$) | the **right edge** of the last pixel ($i=S-0.5$) | $\frac{2}{S}$ | $x = \frac{2i+1}{S} - 1$ | $i = \frac{(x+1)S - 1}{2}$ |

**Worked example ($S=4$).** The pixel centers $i=0,1,2,3$ map to:

- with `True`: $x=-1,\ -\tfrac13,\ \tfrac13,\ 1$;
- with `False`: $x=-\tfrac34,\ -\tfrac14,\ \tfrac14,\ \tfrac34$.

With `False`, the sampling point $x=-1$ is $i=-0.5$, i.e. half a pixel outside the first center.

**Why `False` is resolution-independent (and `True` is not).**

1. Measure physical position as the fraction $t\in[0,1]$ of the image extent.
2. With pixel-edge coordinates $u = i+\tfrac12$ we have $t = u/S$. Then `False` gives $x = \frac{2i+1}{S}-1 = 2t-1$, which does not involve $S$. The same $x$ therefore names the same physical point on a 32×32 and on a 64×64 version of the image, which is what resize and multi-scale feature maps need.
3. With `True`, the centers of the first and last pixel, at $t=\frac{1}{2S}$ and $t=1-\frac{1}{2S}$, are pinned to $\pm1$. Those physical positions move as $S$ changes, so the same $x$ points to slightly different content at different resolutions.

`False` is the PyTorch default. Older optical-flow code (PWC-Net, RAFT's `bilinear_sampler`) normalizes with $2i/(S-1)-1$, which is the `True` convention.

**Edge case.** With `align_corners=True` and $S = 1$, the denominator $S-1$ is 0. PyTorch defines the normalized coordinate to be 0 in that case (`affine_grid` returns 0). In the other direction, norm → pixel gives $i=(x+1)\cdot 0/2 = 0$ for every $x$, so the two maps are no longer mutual inverses for $S=1$, and the round-trip tests below use $S\ge2$.

> 🗣️ **How to say it in the interview**
> "Before touching any sampling code I want to pin down the coordinate convention. I'll treat pixel i as centered at integer coordinate i. With align_corners=False, minus one and plus one are the outer edges of the border pixels, so a pixel spans two over S in normalized units; with align_corners=True they are the centers of the corner pixels, so the spacing is two over S minus one. Also, grid_sample's last dimension is x then y — the opposite of tensor indexing."
'''),
    ex(r'''
def pix_to_norm(i, size, align_corners):
    """Map pixel-center coordinate(s) i (float or tensor, any shape) along an axis of length `size`
    to normalized coords in the grid_sample convention.
    align_corners=True : -1/+1 are the centers of the first/last pixel.
    align_corners=False: -1/+1 are the outer edges of the first/last pixel.
    Edge case: align_corners=True and size == 1 -> return 0 (PyTorch convention).
    """
    # TODO
    raise NotImplementedError


def norm_to_pix(x, size, align_corners):
    """Inverse of pix_to_norm: normalized coords x (any shape) -> pixel-center coords."""
    # TODO
    raise NotImplementedError
''', r'''
def pix_to_norm(i, size, align_corners):
    """Map pixel-center coordinate(s) i (float or tensor, any shape) along an axis of length `size`
    to normalized coords in the grid_sample convention.
    align_corners=True : -1/+1 are the centers of the first/last pixel.
    align_corners=False: -1/+1 are the outer edges of the first/last pixel.
    Edge case: align_corners=True and size == 1 -> return 0 (PyTorch convention).
    """
    if align_corners:
        if size == 1:
            return i * 0.0
        return 2.0 * i / (size - 1) - 1.0
    return (2.0 * i + 1.0) / size - 1.0


def norm_to_pix(x, size, align_corners):
    """Inverse of pix_to_norm: normalized coords x (any shape) -> pixel-center coords."""
    if align_corners:
        return (x + 1.0) * (size - 1) / 2.0
    return ((x + 1.0) * size - 1.0) / 2.0
'''),
    code(r'''
# tests
for ac in (True, False):
    for S in (2, 5, 8, 13):
        i = torch.arange(S, dtype=torch.float64)
        assert close(norm_to_pix(pix_to_norm(i, S, ac), S, ac), i), (ac, S)
        x = torch.linspace(-1.3, 1.3, 11, dtype=torch.float64)
        assert close(pix_to_norm(norm_to_pix(x, S, ac), S, ac), x), (ac, S)
# endpoints
assert pix_to_norm(0, 5, True) == -1 and pix_to_norm(4, 5, True) == 1
assert pix_to_norm(-0.5, 4, False) == -1 and pix_to_norm(3.5, 4, False) == 1
assert norm_to_pix(-1.0, 4, False) == -0.5
# cross-check against the identity grid produced by F.affine_grid
for ac in (True, False):
    for (H, W) in ((1, 5), (4, 7), (8, 8)):
        g = F.affine_grid(torch.eye(2, 3, dtype=torch.float64)[None], (1, 1, H, W), align_corners=ac)
        assert close(g[0, 0, :, 0], pix_to_norm(torch.arange(W, dtype=torch.float64), W, ac)), (ac, H, W)
        assert close(g[0, :, 0, 1], pix_to_norm(torch.arange(H, dtype=torch.float64), H, ac)), (ac, H, W)
print("✅ pix_to_norm / norm_to_pix")
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. Bilinear sampling: from a single-point loop to vectorized, then to `grid_sample`

**Notation.**

- `img` is $I\in\mathbb R^{H\times W}$, indexed `I[row, col] = I[y, x]`.
- $(x, y)$ is a continuous sampling location in pixel-center coordinates (§1).
- The 4 neighbors are $x_0=\lfloor x\rfloor,\ x_1=x_0+1$ and $y_0=\lfloor y\rfloor,\ y_1=y_0+1$.
- The fractional parts are $\alpha = x - x_0\in[0,1)$ and $\beta = y-y_0\in[0,1)$.

$$
I(x,y) = \sum_{x_k\in\{x_0,x_1\}}\sum_{y_k\in\{y_0,y_1\}} \underbrace{(1-|x-x_k|)(1-|y-y_k|)}_{\text{tent weight}}\; I[y_k, x_k]
= (1-\alpha)(1-\beta)I_{00} + \alpha(1-\beta)I_{01} + (1-\alpha)\beta I_{10} + \alpha\beta I_{11},
$$

with $I_{ab} = I[y_a, x_b]$. Equivalently, with the tent (hat) function $\Lambda(t)=\max(0,\,1-|t|)$, the sum can run over **all** pixels:

$$I(x,y)=\sum_{k,l}\Lambda(x-k)\,\Lambda(y-l)\,I[l,k].$$

Only the 4 neighbors have nonzero tent weights, because $\Lambda(t)=0$ for $|t|\ge1$.

**Properties, each with its reason:**

1. **Separable weighted average.** Each weight is a product $w^x_k\,w^y_l$ with $w^x\in\{1-\alpha,\ \alpha\}$ and $w^y\in\{1-\beta,\ \beta\}$.
   - All weights are $\ge 0$, and they sum to $\big((1-\alpha)+\alpha\big)\big((1-\beta)+\beta\big) = 1$, so $I(x,y)$ is a **convex combination** of the 4 neighbors and always lies between their min and max.
   - Separability also means you can interpolate along x in both rows first and then along y between the two results (or the other order); the product of weights is the same either way.
2. **Exact on pixel centers and on affine functions.**
   - At $\alpha=\beta=0$ only $I_{00}$ has weight 1.
   - For $I[l,k]=ak+bl+c$, the x-part gives $(1-\alpha)x_0+\alpha(x_0+1) = x_0+\alpha = x$, and the same holds for y. The interpolant therefore equals $ax+by+c$ exactly; the tests use a linear ramp for this reason.
   - The name is "bi"-linear because the result is linear in $\alpha$ for fixed $\beta$ and vice versa. The $\alpha\beta$ cross term makes it a saddle-shaped (hyperbolic-paraboloid) patch, not a plane.
3. **Continuous everywhere.** $\Lambda$ is continuous, so $I(x,y)$ is a finite sum of continuous functions. When $x$ crosses an integer, the weight of the neighbor being dropped goes to 0 continuously.
4. **Piecewise-linear gradient.** Inside a cell (both $\alpha,\beta\in(0,1)$):
   $$\frac{\partial I}{\partial x} = (1-\beta)(I_{01}-I_{00}) + \beta\,(I_{11}-I_{10}),\qquad \frac{\partial I}{\partial y} = (1-\alpha)(I_{10}-I_{00}) + \alpha\,(I_{11}-I_{01}).$$
   - $\partial I/\partial x$ is a blend of forward differences. It is constant in $x$ within a cell and **jumps** when $x$ crosses an integer.
   - $I$ is therefore Lipschitz and differentiable except on the grid lines $x\in\mathbb Z$ or $y\in\mathbb Z$; autograd returns the one-sided derivative of the cell selected by `floor`.
   - `floor` itself has zero gradient. This is harmless: within a cell $x_0$ is constant and all the $x$-dependence sits in $\alpha = x - x_0$, which autograd differentiates correctly.
   - This is what lets `grid_sample` pass gradients to the flow or grid (spatial transformers and flow networks rely on it).
5. **Zero padding** (`padding_mode='zeros'`): out-of-bounds neighbors contribute 0, but their weights are not redistributed.
   - Near the border the in-bounds weights therefore sum to **less than 1**, and the result is pulled toward 0 (it looks "darker" for non-negative images).
   - Example: at $x=-0.5$ only the pixel $x_1=0$ is in bounds, with weight $1-\alpha = 0.5$, so the value is $0.5\,I[y,0]$.

**Worked example** ($2\times2$ image $\begin{bmatrix}0&1\\2&3\end{bmatrix}$, i.e. $I[y,x]=x+2y$, sampled at $(x,y)=(0.25, 0.5)$):

- $\alpha=0.25$ and $\beta=0.5$, so the weights are $0.375,\ 0.125,\ 0.375,\ 0.125$ for $I_{00}=0,\ I_{01}=1,\ I_{10}=2,\ I_{11}=3$.
- They sum to 1, and the value is $0.125+0.75+0.375=1.25 = x+2y$, as property 2 predicts.

**Vectorization recipe.**

1. Flatten `(H, W)` into `H*W` and `gather` with the **linear index** `y*W + x`.
2. First `clamp` out-of-bounds indices to valid values, so that `gather` never indexes out of range.
3. Then multiply by a `valid` mask to zero out their contribution.

Cost: $O(N\,C\,H_{out}W_{out})$ time (4 gathers and multiply-adds per output element) and $O(N\,C\,H_{out}W_{out})$ extra memory for the gathered values.

**Exercise 2a**: first write the single-point loop version (it is the reference for every vectorized implementation that follows).
'''),
    ex(r'''
def bilinear_at(img, x, y):
    """Bilinearly sample a single-channel image at ONE fractional location.
    img: (H, W) tensor. x: column coordinate (float), y: row coordinate (float), pixel-center convention.
    Zero padding: neighbors outside [0, W-1] x [0, H-1] contribute 0.
    Returns a Python float.
    """
    # TODO
    raise NotImplementedError
''', r'''
def bilinear_at(img, x, y):
    """Bilinearly sample a single-channel image at ONE fractional location.
    img: (H, W) tensor. x: column coordinate (float), y: row coordinate (float), pixel-center convention.
    Zero padding: neighbors outside [0, W-1] x [0, H-1] contribute 0.
    Returns a Python float.
    """
    H, W = img.shape
    x0, y0 = math.floor(x), math.floor(y)
    val = 0.0
    for yk in (y0, y0 + 1):
        for xk in (x0, x0 + 1):
            if 0 <= xk < W and 0 <= yk < H:
                w = (1.0 - abs(x - xk)) * (1.0 - abs(y - yk))
                val += w * float(img[yk, xk])
    return val
'''),
    code(r'''
# tests
img = torch.arange(12, dtype=torch.float64).reshape(3, 4)        # img[y, x] = 4*y + x  (a linear ramp)
assert abs(bilinear_at(img, 2, 1) - img[1, 2].item()) < 1e-12               # integer coords -> exact pixel
assert abs(bilinear_at(img, 0.5, 0.5) - img[:2, :2].mean().item()) < 1e-12
for (x, y) in [(0.3, 1.7), (2.9, 0.1), (1.25, 1.5)]:              # bilinear reproduces linear functions exactly
    assert abs(bilinear_at(img, x, y) - (4 * y + x)) < 1e-12
assert bilinear_at(img, -5.0, 1.0) == 0.0 and bilinear_at(img, 1.0, 7.3) == 0.0
assert abs(bilinear_at(img, -0.5, 1.0) - 0.5 * img[1, 0].item()) < 1e-12   # half outside -> half weight (zeros padding)
print("✅ bilinear_at")
'''),
    code(r'''
# Worked example from the text: I = [[0, 1], [2, 3]] (I[y, x] = x + 2y) sampled at (x, y) = (0.25, 0.5).
_I = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.float64)
_a, _b = 0.25, 0.5                                            # fractional parts alpha, beta
_w = torch.tensor([[(1 - _a) * (1 - _b), _a * (1 - _b)],     # weights laid out like the 2x2 neighborhood
                   [(1 - _a) * _b,       _a * _b]], dtype=torch.float64)
print("weights:", _w.flatten().tolist(), "sum =", _w.sum().item(), "value =", (_w * _I).sum().item())
assert abs(_w.sum().item() - 1) < 1e-15 and abs((_w * _I).sum().item() - 1.25) < 1e-15
# the same number from F.grid_sample (align_corners=True, S=2: x_n = 2x/(S-1) - 1)
_g = torch.tensor([[[[2 * 0.25 - 1, 2 * 0.5 - 1]]]], dtype=torch.float64)
assert abs(F.grid_sample(_I[None, None], _g, align_corners=True).item() - 1.25) < 1e-12
# the x-derivative inside the cell is (1-beta)(I01-I00) + beta(I11-I10) = 0.5*1 + 0.5*1 = 1
_xy = torch.tensor([0.25, 0.5], dtype=torch.float64, requires_grad=True)
_gg = torch.stack([2 * _xy[0] - 1, 2 * _xy[1] - 1]).view(1, 1, 1, 2)
F.grid_sample(_I[None, None], _gg, align_corners=True).sum().backward()
print("d I / d(x, y) =", _xy.grad.tolist())                  # (1, 2): the ramp's slopes
assert torch.allclose(_xy.grad, torch.tensor([1.0, 2.0], dtype=torch.float64))
'''),
    md(r'''
**Exercise 2b**: the vectorized version `bilinear_sample(img, coords)`.

- `img`: `(N, C, H, W)`; `coords`: `(N, H_out, W_out, 2)`, **pixel coordinates**, `[..., 0] = x`, `[..., 1] = y`.
- Output `(N, C, H_out, W_out)`.
- Hint: `flat = img.reshape(N, C, H*W)`; index shape `(N, 1, H_out*W_out)` → `expand(N, C, -1)` → `gather(2, idx)`.
- Compute each of the 4 corners once: `value * weight * valid`. Cast the weights to `img.dtype`.
'''),
    ex(r'''
def bilinear_sample(img, coords):
    """Vectorized bilinear sampling with zero padding.
    img:    (N, C, H, W) float
    coords: (N, Hout, Wout, 2) pixel-center coordinates, last dim = (x, y)
    returns (N, C, Hout, Wout)
    """
    # TODO
    raise NotImplementedError
''', r'''
def bilinear_sample(img, coords):
    """Vectorized bilinear sampling with zero padding.
    img:    (N, C, H, W) float
    coords: (N, Hout, Wout, 2) pixel-center coordinates, last dim = (x, y)
    returns (N, C, Hout, Wout)
    """
    N, C, H, W = img.shape
    Ho, Wo = coords.shape[1:3]
    coords = coords.to(img.dtype)
    x, y = coords[..., 0], coords[..., 1]                    # (N, Ho, Wo)
    x0, y0 = x.floor(), y.floor()
    x1, y1 = x0 + 1, y0 + 1
    wx1, wy1 = x - x0, y - y0                                # weight of the "+1" neighbor
    wx0, wy0 = 1 - wx1, 1 - wy1
    flat = img.reshape(N, C, H * W)

    def tap(xk, yk, w):
        valid = (xk >= 0) & (xk <= W - 1) & (yk >= 0) & (yk <= H - 1)
        idx = (yk.clamp(0, H - 1) * W + xk.clamp(0, W - 1)).long()       # (N, Ho, Wo)
        v = flat.gather(2, idx.reshape(N, 1, Ho * Wo).expand(N, C, Ho * Wo))
        v = v.reshape(N, C, Ho, Wo)
        return v * (w * valid.to(img.dtype)).unsqueeze(1)

    return (tap(x0, y0, wx0 * wy0) + tap(x1, y0, wx1 * wy0)
            + tap(x0, y1, wx0 * wy1) + tap(x1, y1, wx1 * wy1))
'''),
    code(r'''
# tests: compare with the loop reference, including out-of-bounds coordinates
N, C, H, W, Ho, Wo = 2, 3, 5, 7, 4, 6
img = torch.randn(N, C, H, W, dtype=torch.float64)
coords = torch.empty(N, Ho, Wo, 2, dtype=torch.float64)
coords[..., 0].uniform_(-1.5, W + 0.5)
coords[..., 1].uniform_(-1.5, H + 0.5)
out = bilinear_sample(img, coords)
assert out.shape == (N, C, Ho, Wo)
ref = torch.tensor([[[[bilinear_at(img[n, c], coords[n, i, j, 0].item(), coords[n, i, j, 1].item())
                       for j in range(Wo)] for i in range(Ho)] for c in range(C)] for n in range(N)],
                   dtype=torch.float64)
assert close(out, ref, atol=1e-12), (out - ref).abs().max()
# identity grid returns the image
ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
ident = torch.stack([xs, ys], -1).to(torch.float64)[None].expand(N, H, W, 2)
assert close(bilinear_sample(img, ident), img)
print("✅ bilinear_sample")
'''),
    md(r'''
**Exercise 2c**: `grid_sample_scratch(x, grid, align_corners)` -- you only need to map the normalized grid back to pixel coordinates with `norm_to_pix`, then call `bilinear_sample`. It must match `F.grid_sample(mode='bilinear', padding_mode='zeros')` element by element under both `align_corners` settings.

Note that x is denormalized with `W` and y with `H` (don't swap them! This bug only shows up on non-square images → the test uses `H != W`).
'''),
    ex(r'''
def grid_sample_scratch(x, grid, align_corners):
    """Re-implementation of F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=...).
    x:    (N, C, H, W)
    grid: (N, Hout, Wout, 2) normalized coords in [-1, 1] (values outside are allowed), last dim = (x, y)
    returns (N, C, Hout, Wout)
    """
    # TODO
    raise NotImplementedError
''', r'''
def grid_sample_scratch(x, grid, align_corners):
    """Re-implementation of F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=...).
    x:    (N, C, H, W)
    grid: (N, Hout, Wout, 2) normalized coords in [-1, 1] (values outside are allowed), last dim = (x, y)
    returns (N, C, Hout, Wout)
    """
    H, W = x.shape[-2:]
    px = norm_to_pix(grid[..., 0], W, align_corners)
    py = norm_to_pix(grid[..., 1], H, align_corners)
    return bilinear_sample(x, torch.stack([px, py], dim=-1))
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 6, 9, dtype=torch.float64)                  # H != W on purpose
grid = torch.empty(2, 5, 7, 2, dtype=torch.float64).uniform_(-1.2, 1.2)
for ac in (True, False):
    ref = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=ac)
    out = grid_sample_scratch(x, grid, ac)
    assert close(out, ref, atol=1e-10), (ac, (out - ref).abs().max())
# gradients flow to the grid as well (this is what spatial transformers / flow nets rely on)
g = grid.clone().requires_grad_(True)
grid_sample_scratch(x, g, False).sum().backward()
assert g.grad is not None and torch.isfinite(g.grad).all()
print("✅ grid_sample_scratch matches F.grid_sample (both align_corners)")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. `affine_grid`: generating a sampling grid from a 2×3 matrix

`F.affine_grid(theta, size)` computes, for each **output** pixel center $(x_o, y_o)$ (normalized, via §1 with the output's own $W, H$), the input sampling position:

$$
\begin{bmatrix} x_{in} \\ y_{in}\end{bmatrix} = \theta \begin{bmatrix} x_o \\ y_o \\ 1\end{bmatrix},\qquad \theta = [A \mid t]\in\mathbb{R}^{2\times 3},\ A\in\mathbb R^{2\times2},\ t\in\mathbb R^2 .
$$

`grid_sample` then reads the input at that position, so $\text{out}(p_o) = \text{in}(\theta\,[p_o;1])$. This is a **backward mapping** (output → input). It describes where each output pixel *comes from*, not where each input pixel *goes*.

**Translation, derived.** Write the per-axis map of §1 as $x = s_W\, i + b_W$, with scale $s_W = \frac{2}{W}$ (`False`) or $\frac{2}{W-1}$ (`True`).

1. "Content moves right by $d_x$ pixels" means $\text{out}[i] = \text{in}[i - d_x]$, i.e. the output pixel $i$ samples the input pixel $i-d_x$.
2. In normalized units: $x_{in} = s_W(i-d_x) + b_W = x_o - s_W d_x$.
3. Hence $A=I$ and $t_x = -d_x\, s_W$: the sampling position moves **left** when the content moves right. The same holds for y, with $s_H$.

**Rotation and the aspect ratio, derived.** A rotation must be rigid in **pixel** units. Normalized units are not isotropic when $W\ne H$: one pixel is $2/W$ wide but $2/H$ tall (for `False`).

1. Use **centered pixel coordinates** $q = (i_x - c_x,\ i_y - c_y)$, measured from the image center $c = \big(\frac{W-1}{2}, \frac{H-1}{2}\big)$.
   - For `False`: $x = \frac{2i+1}{W} - 1 = \frac{2}{W}\big(i - \frac{W-1}{2}\big)$.
   - So $q = D\,n$, where $n=(x,y)$ is the normalized position, $D = \operatorname{diag}\big(\tfrac{W}{2}, \tfrac{H}{2}\big)$ for `False`, and $D=\operatorname{diag}\big(\tfrac{W-1}{2}, \tfrac{H-1}{2}\big)$ for `True`.
2. Suppose you want the backward map $q_{in} = R\,q_o + \tau$ in centered pixels, with $R$ a rotation and $\tau$ a pixel offset. Substituting $q = Dn$ gives $D n_{in} = R D n_o + \tau$, so
   $$ n_{in} = D^{-1} R D\; n_o + D^{-1}\tau \quad\Longrightarrow\quad A = D^{-1}RD,\qquad t = D^{-1}\tau .$$
3. For $R = \begin{bmatrix}c&-s\\ s&c\end{bmatrix}$ ($c=\cos\varphi$, $s=\sin\varphi$) and `False`:
   $$ A = \begin{bmatrix} c & -s\,\tfrac{H}{W}\\[2pt] s\,\tfrac{W}{H} & c\end{bmatrix} .$$
   For `True`, replace $H/W$ by $(H-1)/(W-1)$.
4. Plugging $R$ in directly as $A$ (no correction) is the same as rotating in a coordinate system that has been squashed by $W/H$. That map is not rigid in pixels, so the content is **sheared and stretched**.
   - For a square image $D$ is a multiple of $I$, so $A=R$ and the correction disappears; that is why the rotation test below uses a square image.
   - The next code cell checks rigidity on a 6×10 image.
5. **Direction.** Pixel coordinates are y-down. The backward map $q_{in}=Rq_o$ with $\varphi=+90°$ makes the **content** rotate counter-clockwise on screen, matching `torch.rot90(k=1)`; Chapter 17 derives this sign in detail.

**Implementation**: base grid `(H, W, 3)` = `[x_norm, y_norm, 1]`, then `einsum('hwk,njk->nhwj', base, theta)`. That is one $2\times3$ matrix-vector product per output pixel, $O(NHW)$.

**Exercise 3**: implement `affine_grid_scratch` and `shift_theta` (construct a translation matrix such that the output satisfies `out[y, x] = in[y - dy, x - dx]`).
'''),
    ex(r'''
def affine_grid_scratch(theta, size, align_corners):
    """Re-implementation of F.affine_grid for 2D.
    theta: (N, 2, 3); size: (N, C, H, W) (only N, H, W are used)
    returns grid (N, H, W, 2), last dim = (x, y) normalized input coords.
    """
    # TODO
    raise NotImplementedError


def shift_theta(dx, dy, H, W, align_corners, dtype=torch.float64):
    """Return a (2, 3) theta that translates image CONTENT by (+dx, +dy) pixels,
    i.e. out[y, x] = in[y - dy, x - dx] (when in-bounds).
    """
    # TODO
    raise NotImplementedError
''', r'''
def affine_grid_scratch(theta, size, align_corners):
    """Re-implementation of F.affine_grid for 2D.
    theta: (N, 2, 3); size: (N, C, H, W) (only N, H, W are used)
    returns grid (N, H, W, 2), last dim = (x, y) normalized input coords.
    """
    N, _, H, W = size
    xs = pix_to_norm(torch.arange(W, dtype=theta.dtype), W, align_corners)   # (W,)
    ys = pix_to_norm(torch.arange(H, dtype=theta.dtype), H, align_corners)   # (H,)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")                           # (H, W)
    base = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1)                # (H, W, 3)
    return torch.einsum("hwk,njk->nhwj", base, theta)                       # (N, H, W, 2)


def shift_theta(dx, dy, H, W, align_corners, dtype=torch.float64):
    """Return a (2, 3) theta that translates image CONTENT by (+dx, +dy) pixels,
    i.e. out[y, x] = in[y - dy, x - dx] (when in-bounds).
    """
    sx = 2.0 / (W - 1) if align_corners else 2.0 / W     # normalized units per pixel
    sy = 2.0 / (H - 1) if align_corners else 2.0 / H
    return torch.tensor([[1.0, 0.0, -dx * sx],
                         [0.0, 1.0, -dy * sy]], dtype=dtype)
'''),
    code(r'''
# tests: grid equals F.affine_grid
theta = torch.randn(2, 2, 3, dtype=torch.float64)
for ac in (True, False):
    for size in ((2, 3, 5, 7), (2, 1, 1, 4)):
        ref = F.affine_grid(theta, size, align_corners=ac)
        assert close(affine_grid_scratch(theta, size, ac), ref, atol=1e-12), (ac, size)

# rotate a SQUARE image by 90 degrees == torch.rot90 (pixel centers map onto pixel centers)
img = torch.randn(1, 2, 6, 6, dtype=torch.float64)
a = math.pi / 2
rot = torch.tensor([[[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0]]], dtype=torch.float64)
for ac in (True, False):
    out = grid_sample_scratch(img, affine_grid_scratch(rot, img.shape, ac), ac)
    assert close(out, torch.rot90(img, k=1, dims=(-2, -1)), atol=1e-9), ac

# translate by integer pixels == torch.roll in the region that stays in-bounds
img = torch.randn(1, 2, 7, 9, dtype=torch.float64)
dx, dy = 2, -1
for ac in (True, False):
    th = shift_theta(dx, dy, 7, 9, ac)[None]
    out = grid_sample_scratch(img, affine_grid_scratch(th, img.shape, ac), ac)
    rolled = torch.roll(img, shifts=(dy, dx), dims=(-2, -1))
    assert close(out[..., :7 + dy, dx:], rolled[..., :7 + dy, dx:], atol=1e-9), ac
    assert out[..., :, :dx].abs().max() < 1e-9          # columns that came from outside are zero
print("✅ affine_grid_scratch / shift_theta (rotation == rot90, translation == roll)")
'''),
    code(r'''
# Aspect-ratio correction on a NON-square image: theta[:, :2] = D^-1 R D is rigid in pixels, plain R is not.
_H, _W, _phi = 6, 10, 0.4
_c, _s = math.cos(_phi), math.sin(_phi)
for _ac in (False, True):
    _Dx, _Dy = ((_W - 1) / 2, (_H - 1) / 2) if _ac else (_W / 2, _H / 2)
    _corr = torch.tensor([[[_c, -_s * _Dy / _Dx, 0.0], [_s * _Dx / _Dy, _c, 0.0]]], dtype=torch.float64)
    _naive = torch.tensor([[[_c, -_s, 0.0], [_s, _c, 0.0]]], dtype=torch.float64)

    def _centered_px(theta):                                   # normalized grid -> centered pixel coords q = D n
        g = F.affine_grid(theta, (1, 1, _H, _W), align_corners=_ac).reshape(-1, 2)
        return g * torch.tensor([_Dx, _Dy], dtype=torch.float64)

    def _pdist(p):
        return (p[:, None, :] - p[None, :, :]).norm(dim=-1)

    _base = _centered_px(torch.eye(2, 3, dtype=torch.float64)[None])
    _err_c = (_pdist(_centered_px(_corr)) - _pdist(_base)).abs().max().item()
    _err_n = (_pdist(_centered_px(_naive)) - _pdist(_base)).abs().max().item()
    print(f"align_corners={_ac}: max change of pairwise pixel distances  corrected {_err_c:.1e} | naive {_err_n:.2f} px")
    assert _err_c < 1e-9 and _err_n > 0.5
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Optical-flow backward warping (the core of video / world models)

**Flow convention.**

- `flow_{t→t+1}` $= f_{t\to t+1}$ has shape `(N, 2, H, W)` and is measured in **pixels**.
- `flow[:, 0] = u` is the x displacement and `flow[:, 1] = v` the y displacement.
- It is **defined on the pixel grid of frame $t$**: the scene point seen at pixel $p=(x,y)$ of frame $t$ is located at $p + f(p)$ in frame $t+1$, generally a non-integer position.

**Backward warping.** To align frame $t+1$ to frame $t$, **sample** frame $t+1$ at $p + f_{t\to t+1}(p)$ for every pixel $p$ of $t$ (bilinearly, §2):

$$
\hat I_t(p) = I_{t+1}\big(p + f_{t\to t+1}(p)\big)
$$

**Why backward warping, not forward splatting?**

1. **Backward warping** loops over **output** pixels. Each output pixel gets exactly one value (a bilinear read), so there are no holes and no conflicts by construction.
   - The result is linear in $I_{t+1}$ and piecewise bilinear in $f$ (§2), so it is differentiable almost everywhere w.r.t. both.
   - The price: the flow must be defined on the **output** grid. To produce a frame-$t$-aligned image you need $f_{t\to t+1}$, i.e. the flow *from* the frame you want to reconstruct.
2. **Forward splatting** loops over **source** pixels and pushes each value of $I_t$ to $p + f(p)$ in the target. This has two structural problems:
   - **Holes.** Where the motion expands the image locally ($\det(I + \nabla f) > 1$), the pushed lattice is sparser than one point per pixel: an area-$A$ region of the target receives only about $A/\det(I+\nabla f) < A$ source points. Some target pixels therefore receive nothing, no matter how you round.
   - **Conflicts.** Where the motion contracts the image, or at occlusions, several source pixels land on the same target pixel. You need a z-buffer or a weighting rule (e.g. softmax splatting) to decide which wins.
   - Rounding to the nearest pixel also makes the output piecewise constant in $f$, i.e. zero gradient almost everywhere. Bilinear splatting fixes the gradient but not the holes.

When implementing with `F.grid_sample`, you must normalize `p + f` (§1). The common flow-code form uses `align_corners=True`: $x_n = 2x/(W-1) - 1$.

**Occlusion: forward-backward consistency check** (Sundaram et al. 2010; UnFlow).

- *Notation*: $f_{fw} = f_{t\to t+1}$ lives on frame $t$, and $f_{bw} = f_{t+1\to t}$ lives on frame $t+1$.
- $\tilde f_{bw}(p) = f_{bw}\big(p + f_{fw}(p)\big) = \text{warp}(f_{bw}, f_{fw})(p)$ is the backward flow **read at the point where $p$ lands**, brought back to frame $t$'s grid by backward warping.

*Why the sum should vanish.*

1. If the scene point at $p$ is visible in both frames, it moves $p \to q = p + f_{fw}(p)$ and then back, $q \to q + f_{bw}(q) = p$.
2. Subtracting $p$ gives $f_{fw}(p) + \tilde f_{bw}(p) = 0$: the round trip returns to the start.
3. If $p$ is **occluded** in frame $t+1$, then $f_{bw}(q)$ describes the occluder, a different surface with different motion, so the round trip does not close. If $q$ leaves the frame, `warp` with zero padding returns $\tilde f_{bw}\approx 0$ and the residual is $\approx f_{fw}(p)$.

*The test.* Because estimated flows are noisy, the tolerance grows with the motion size:

$$
\big|f_{fw}(p) + \tilde f_{bw}(p)\big|^2 > \alpha_1\big(|f_{fw}(p)|^2 + |\tilde f_{bw}(p)|^2\big) + \alpha_2
\;\Rightarrow\; p \text{ occluded}
$$

with the common choice $\alpha_1 = 0.01$, $\alpha_2 = 0.5$:

- The $\alpha_1$ term is a **relative** tolerance. For a consistent pair, $|f_{fw}|\approx|\tilde f_{bw}| = m$, so the bound is $\approx 0.02\,m^2$, i.e. a residual of about $0.14\,m$.
- The $\alpha_2$ term is an **absolute** tolerance of $\sqrt{0.5}\approx 0.71$ px for small motions.
- For a point that leaves the frame ($\tilde f_{bw}=0$), the test reads $0.99\,|f_{fw}|^2 > 0.5$. It is flagged once $|f_{fw}| > 0.71$ px.

This mask marks pixels of frame $t$ that are not visible in $t+1$ (occlusions). Pixels of $t+1$ that were hidden in $t$ (disocclusions) need the symmetric check on $f_{bw}$.

> 🗣️ **How to say it in the interview**
> "I'll do backward warping: for every pixel in frame t I sample frame t+1 at p plus flow of p, using bilinear interpolation, so the output is dense and differentiable w.r.t. both the image and the flow. Flow channel zero is x, channel one is y, in pixels. I'll test it with zero flow, which must be the identity, and an integer translation, which must equal torch.roll away from the borders. For occlusions I'd use a forward-backward consistency check."
'''),
    ex(r'''
def warp(img, flow):
    """Backward-warp img with a dense flow field (pixel units).
    img:  (N, C, H, W)
    flow: (N, 2, H, W), flow[:, 0] = dx (columns), flow[:, 1] = dy (rows)
    returns out (N, C, H, W) with out[n, :, y, x] = img[n, :, y + dy, x + dx] (bilinear, zeros outside)
    """
    # TODO
    raise NotImplementedError
''', r'''
def warp(img, flow):
    """Backward-warp img with a dense flow field (pixel units).
    img:  (N, C, H, W)
    flow: (N, 2, H, W), flow[:, 0] = dx (columns), flow[:, 1] = dy (rows)
    returns out (N, C, H, W) with out[n, :, y, x] = img[n, :, y + dy, x + dx] (bilinear, zeros outside)
    """
    N, C, H, W = img.shape
    ys, xs = torch.meshgrid(torch.arange(H, dtype=flow.dtype), torch.arange(W, dtype=flow.dtype), indexing="ij")
    base = torch.stack([xs, ys], dim=-1)                       # (H, W, 2) as (x, y)
    coords = base[None] + flow.permute(0, 2, 3, 1)            # (N, H, W, 2)
    return bilinear_sample(img, coords)
'''),
    code(r'''
# tests
N, C, H, W = 2, 3, 8, 10
img = torch.randn(N, C, H, W, dtype=torch.float64)
assert close(warp(img, torch.zeros(N, 2, H, W, dtype=torch.float64)), img)          # zero flow = identity
flow = torch.zeros(N, 2, H, W, dtype=torch.float64)
flow[:, 0], flow[:, 1] = 2.0, 1.0                                                     # sample 2 right, 1 down
out = warp(img, flow)
rolled = torch.roll(img, shifts=(-1, -2), dims=(-2, -1))                              # out[y,x] = img[y+1, x+2]
assert close(out[..., :H - 1, :W - 2], rolled[..., :H - 1, :W - 2])
assert out[..., :, W - 2:].abs().max() == 0                                           # sampled outside -> 0
# random flow vs F.grid_sample with the usual align_corners=True normalization
flow = torch.randn(N, 2, H, W, dtype=torch.float64) * 3
ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
gx = 2 * (xs + flow[:, 0]) / (W - 1) - 1
gy = 2 * (ys + flow[:, 1]) / (H - 1) - 1
ref = F.grid_sample(img, torch.stack([gx, gy], -1), mode="bilinear", padding_mode="zeros", align_corners=True)
assert close(warp(img, flow), ref, atol=1e-10)
print("✅ warp")
'''),
    ex(r'''
def fb_occlusion_mask(flow_fw, flow_bw, alpha1=0.01, alpha2=0.5):
    """Forward-backward consistency check.
    flow_fw: (N, 2, H, W) flow t -> t+1 ; flow_bw: (N, 2, H, W) flow t+1 -> t (pixel units, x then y).
    Pixel p is occluded if |f_fw + f_bw_w|^2 > alpha1 * (|f_fw|^2 + |f_bw_w|^2) + alpha2,
    where f_bw_w = warp(flow_bw, flow_fw) (backward flow sampled at p + f_fw(p)).
    returns bool mask (N, 1, H, W), True = occluded / inconsistent.
    """
    # TODO
    raise NotImplementedError
''', r'''
def fb_occlusion_mask(flow_fw, flow_bw, alpha1=0.01, alpha2=0.5):
    """Forward-backward consistency check.
    flow_fw: (N, 2, H, W) flow t -> t+1 ; flow_bw: (N, 2, H, W) flow t+1 -> t (pixel units, x then y).
    Pixel p is occluded if |f_fw + f_bw_w|^2 > alpha1 * (|f_fw|^2 + |f_bw_w|^2) + alpha2,
    where f_bw_w = warp(flow_bw, flow_fw) (backward flow sampled at p + f_fw(p)).
    returns bool mask (N, 1, H, W), True = occluded / inconsistent.
    """
    bw_w = warp(flow_bw, flow_fw)                                   # (N, 2, H, W)
    diff = (flow_fw + bw_w).pow(2).sum(1, keepdim=True)
    mag = flow_fw.pow(2).sum(1, keepdim=True) + bw_w.pow(2).sum(1, keepdim=True)
    return diff > alpha1 * mag + alpha2
'''),
    code(r'''
# tests
N, H, W = 1, 6, 9
fw = torch.zeros(N, 2, H, W, dtype=torch.float64); fw[:, 0] = 2.0     # everything moves 2 px right
bw = torch.zeros(N, 2, H, W, dtype=torch.float64); bw[:, 0] = -2.0    # and back
occ = fb_occlusion_mask(fw, bw)
assert occ.shape == (N, 1, H, W) and occ.dtype == torch.bool
assert not occ[..., :W - 2].any()          # consistent where p + f lands inside frame t+1
assert occ[..., W - 2:].all()              # leaves the frame -> no valid backward flow -> flagged
assert fb_occlusion_mask(fw, torch.zeros_like(bw)).all()              # inconsistent flows everywhere
print("✅ fb_occlusion_mask")
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. Bilinear resize = bilinear sampling with the right coordinates

**Notation**: along one axis, the input has $S_{in}$ pixels and the output $S_{out}$. Output pixel $i\in\{0,\dots,S_{out}-1\}$ reads the input at the continuous pixel-center coordinate $\text{src}(i)$. Each axis is handled independently.

**Derivation (`align_corners=False`).** Both images cover the same physical extent, so a point at fraction $t\in[0,1]$ of the extent has pixel-edge coordinate $tS$ in an image with $S$ pixels (§1).

1. The center of output pixel $i$ is at $t = (i+\tfrac12)/S_{out}$. Convert center to edge (+½), then divide by the size.
2. In the input, that $t$ has edge coordinate $tS_{in}$, i.e. center coordinate $tS_{in} - \tfrac12$. Hence
$$
\text{src}(i) = \Big(i + \tfrac12\Big)\cdot\frac{S_{in}}{S_{out}} - \tfrac12,\qquad \text{then clamp to } [0, S_{in}-1].
$$
3. This is the same as `grid_sample(align_corners=False)` on the identity grid of the output: substitute $x_n = \frac{2i+1}{S_{out}}-1$ into $\frac{(x_n+1)S_{in}-1}{2}$.

**Details:**

- "+0.5 / −0.5" is the **half-pixel offset**: convert the output pixel center to a continuous edge coordinate, scale, then convert back to an input pixel center. Writing $\text{src}(i) = i\,S_{in}/S_{out}$ instead misaligns the two images by $\tfrac12(S_{in}/S_{out} - 1)$ input pixels.
- **Clamping** is equivalent to **border replicate**, not zero padding, so with `bilinear_sample` you just clamp the coordinates first. It only matters near the borders when upsampling: for $S_{in}/S_{out}<1$ we get $\text{src}(0) = \tfrac12(S_{in}/S_{out}-1) < 0$.
- **Exact special case**: for an exact 2× downsample, $\text{src}(i) = 2i+\tfrac12$. Both neighbors $2i$ and $2i+1$ get weight $\tfrac12$ on each axis, so the result equals `F.avg_pool2d(x, 2)` exactly (checked below). This is the "aligned with pooling" property of `align_corners=False`.
- `align_corners=True`: $\text{src}(i) = i\cdot\frac{S_{in}-1}{S_{out}-1}$. Substitute $x_n=\frac{2i}{S_{out}-1}-1$ into $\frac{(x_n+1)(S_{in}-1)}{2}$.
- If you pass `scale_factor` instead of `size`, PyTorch by default uses `1/scale_factor` directly as the ratio (`recompute_scale_factor` changes this). That ratio can differ slightly from $S_{in}/S_{out}$ when the output size was rounded.

**Antialiasing: the Nyquist argument.**

1. Downsampling by $s = S_{in}/S_{out}$ keeps one sample every $s$ input pixels. The new Nyquist frequency is $\frac{1}{2s}$ cycles per input pixel (it was $\frac12$).
2. A component at frequency $f > \frac1{2s}$ cannot be represented. After sampling it is indistinguishable from the folded frequency $|f - k/s|$ (for the integer $k$ that brings it into $[0, \frac1{2s}]$), so it shows up as a false low-frequency pattern (moiré).
3. The only way to avoid this is to remove such frequencies **before** sampling, with a low-pass filter whose width grows with $s$.
4. Bilinear interpolation is a 2-tap filter per axis whose width does **not** grow with $s$:
   - For $s\le 2$, consecutive sample positions are at most 2 pixels apart, so every input pixel gets some weight. At $s=2$ this is exactly a 2-pixel box filter.
   - For $s>2$, the input pixels between the taps get **zero weight**. They are simply skipped, and the high frequencies pass through almost unattenuated.

**Worked numbers for the demo below** ($f = 0.23$ cycles/pixel, $s=4$):

- The new Nyquist frequency is $0.125 < 0.23$, so the stripes alias.
- In output units the frequency is $4\times0.23 = 0.92$ cycles per output pixel, which folds to $|0.92-1| = 0.08$: a moiré with a period of 12.5 output pixels.
- With $\text{src}(i) = 4i+1.5$, bilinear averages pixels $4i+1$ and $4i+2$. The amplitude response of that 2-tap average is $|\cos(\pi f)| = \cos(0.23\pi)\approx 0.75$, so the aliased output keeps an amplitude of about 0.75, i.e. a standard deviation of about $0.75/\sqrt2\approx0.53$.
- An ideal low-pass filter would output 0.

**Fixes**: low-pass first (Gaussian blur, area/box average), or use `F.interpolate(..., antialias=True)`. The latter is PIL-style: a triangle filter whose support is stretched by $s$. Generative-model evaluation (the resize inside FID) and VAE training-data preprocessing both depend on this, because the two choices give measurably different images.
'''),
    ex(r'''
def resize_bilinear(img, out_hw):
    """Bilinear resize matching F.interpolate(img, size=out_hw, mode='bilinear', align_corners=False).
    img: (N, C, H, W); out_hw: (Hout, Wout). Returns (N, C, Hout, Wout).
    Use bilinear_sample with half-pixel-offset source coordinates clamped to [0, size-1].
    """
    # TODO
    raise NotImplementedError
''', r'''
def resize_bilinear(img, out_hw):
    """Bilinear resize matching F.interpolate(img, size=out_hw, mode='bilinear', align_corners=False).
    img: (N, C, H, W); out_hw: (Hout, Wout). Returns (N, C, Hout, Wout).
    Use bilinear_sample with half-pixel-offset source coordinates clamped to [0, size-1].
    """
    N, C, H, W = img.shape
    Ho, Wo = out_hw
    ys = ((torch.arange(Ho, dtype=img.dtype) + 0.5) * (H / Ho) - 0.5).clamp(0, H - 1)
    xs = ((torch.arange(Wo, dtype=img.dtype) + 0.5) * (W / Wo) - 0.5).clamp(0, W - 1)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([xx, yy], dim=-1)[None].expand(N, Ho, Wo, 2)
    return bilinear_sample(img, coords)
'''),
    code(r'''
# tests
x = torch.randn(2, 3, 7, 9, dtype=torch.float64)
for size in ((14, 18), (4, 5), (7, 9), (10, 3), (1, 1), (23, 31)):
    ref = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    assert close(resize_bilinear(x, size), ref, atol=1e-10), size

# antialiasing demo: a high-frequency cosine downsampled 4x aliases into a low-frequency moire
H = W = 128
xs = torch.arange(W, dtype=torch.float64)
stripes = torch.cos(2 * math.pi * 0.23 * xs).expand(1, 1, H, W).contiguous()
no_aa = F.interpolate(stripes, size=(32, 32), mode="bilinear", align_corners=False)
aa = F.interpolate(stripes, size=(32, 32), mode="bilinear", align_corners=False, antialias=True)
print(f"output std: no antialias {no_aa.std():.3f} | antialias {aa.std():.3f}  (ideal low-pass: ~0)")
assert aa.std() < 0.5 * no_aa.std()
print("✅ resize_bilinear")
'''),
    code(r'''
# Facts from the text, checked numerically.
# (1) predicted std of the aliased output: 2-tap average response |cos(pi f)|, sinusoid std = amplitude / sqrt(2)
print(f"predicted no-antialias std: cos(0.23*pi)/sqrt(2) = {math.cos(0.23 * math.pi) / math.sqrt(2):.3f}")
# (2) exact 2x downsample with align_corners=False == 2x2 average pooling, since src(i) = 2i + 0.5
_x = torch.randn(1, 2, 8, 10, dtype=torch.float64)
assert torch.allclose(F.interpolate(_x, size=(4, 5), mode="bilinear", align_corners=False), F.avg_pool2d(_x, 2), atol=1e-12)
print("2x bilinear downsample == avg_pool2d(2): True")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. ROI Align (Mask R-CNN) vs ROI Pooling

Given a feature map `(N, C, H, W)` and boxes `(K, 5) = [batch_idx, x1, y1, x2, y2]` (in **image coordinates**), output a fixed-size feature for each ROI `(K, C, PH, PW)`.

**Conventions.** Box corners are continuous **pixel-edge** coordinates of the image: pixel $k$ covers $[k, k+1)$, as in §1. `spatial_scale` $=1/\text{stride}$ converts image units to feature-map units. Feature cell $(i_y, i_x)$ is centered at the integer point $(i_y, i_x)$, which is the pixel-center convention.

**ROI Align (`aligned=True`) steps**:

1. **Scale, then convert edge coordinates to center coordinates**: `x1' = x1 * spatial_scale - 0.5`.
   - The $-0.5$ is exactly the edge → center shift of §1: the feature-map edge coordinate $u$ corresponds to the center coordinate $u-\tfrac12$.
   - `aligned=False` is the original Mask R-CNN code. It omits the shift, so every sample is displaced by half a feature cell (+½ cell toward the bottom-right in feature units). It also clamps the RoI width and height to at least 1 cell.
2. `bin_w = (x2' - x1') / PW`, and likewise `bin_h`: the RoI is split into a $PH\times PW$ grid of equal bins.
3. Place `s × s` regular sample points inside each bin (`sampling_ratio = s`) at the midpoints of $s$ equal sub-intervals:
   $$y = y_1' + bin_h\cdot\Big(p_h + \frac{i_y + 0.5}{s}\Big),\qquad i_y\in\{0,\dots,s-1\},$$
   and likewise for $x$.
4. Interpolate bilinearly at each sample point. torchvision's boundary rule is **different** from `grid_sample`'s zero padding:
   - if $y < -1$ or $y > H$ (or the same for $x$ with $W$), the contribution is 0;
   - otherwise $y$ is first clamped to $[0, H-1]$ and then interpolated, so the band between $-1$ and $0$ behaves like border replicate.
5. **Average** the $s^2$ samples in each bin (not max).

**Why this is the right operator.**

- Steps 3–5 are the **composite midpoint rule** for the mean of the continuous bilinear interpolant $\tilde F$ over the bin:
  $$\text{out}[p_h, p_w] \approx \frac{1}{|\text{bin}|}\iint_{\text{bin}} \tilde F(x,y)\,dx\,dy .$$
  The midpoint rule's error per bin is $O\big((bin_h/s)^2 + (bin_w/s)^2\big)$ times the second derivatives of $\tilde F$, so increasing $s$ converges to the true bin average.
- Every step is a continuous function of the box coordinates, and the output is **linear in the features**, with $\partial\,\text{out}/\partial F[i_y,i_x]$ = the sum of the bilinear weights of that cell divided by $s^2$. Gradients therefore reach the features smoothly.

**ROI Pooling (Fast R-CNN)** quantizes twice:

1. It **rounds** the box coordinates to integer cells.
2. It rounds each bin's boundaries again, then max-pools.

Each rounding moves a boundary by up to half a cell, i.e. up to `0.5 / spatial_scale` image pixels (8 px at stride 16). That is a large fraction of a small object and ruins pixel-accurate mask prediction. Rounding also makes the output piecewise constant in the box coordinates. ROI Align removes all quantization.

**Cost**: $O(K\,C\,PH\,PW\,s^2)$ time, plus $O(K\,C\,PH\,PW\,s^2)$ memory for the intermediate samples in the vectorized version.

**Vectorization idea**: the y coordinates of all sample points have shape `(K, PH*s)` and the x coordinates `(K, PW*s)` → combine into a pixel-coordinate grid of `(K, PH*s, PW*s, 2)` → `bilinear_sample(feat[batch_idx], coords)` → reshape `(K, C, PH, s, PW, s)` → `mean((3, 5))`.

Below is first a **loop reference** that directly translates the torchvision C++ kernel (read and understand it), and then you write the vectorized version.
'''),
    code(r'''
def _tv_bilinear(fm, y, x):
    """torchvision-style bilinear for roi_align. fm: (C, H, W). Returns (C,)."""
    C, H, W = fm.shape
    if y < -1.0 or y > H or x < -1.0 or x > W:
        return fm.new_zeros(C)
    y, x = max(y, 0.0), max(x, 0.0)
    y0, x0 = int(y), int(x)
    if y0 >= H - 1:
        y0 = y1 = H - 1; y = float(y0)
    else:
        y1 = y0 + 1
    if x0 >= W - 1:
        x0 = x1 = W - 1; x = float(x0)
    else:
        x1 = x0 + 1
    ly, lx = y - y0, x - x0
    hy, hx = 1 - ly, 1 - lx
    return hy * hx * fm[:, y0, x0] + hy * lx * fm[:, y0, x1] + ly * hx * fm[:, y1, x0] + ly * lx * fm[:, y1, x1]


def roi_align_loop(feat, boxes, output_size, spatial_scale, sampling_ratio):
    """Loop reference of torchvision.ops.roi_align(..., aligned=True) with a fixed sampling_ratio."""
    PH, PW = output_size
    s = sampling_ratio
    K, C = boxes.shape[0], feat.shape[1]
    out = feat.new_zeros(K, C, PH, PW)
    for k in range(K):
        b = int(boxes[k, 0])
        x1, y1, x2, y2 = [float(v) * spatial_scale - 0.5 for v in boxes[k, 1:]]
        bw, bh = (x2 - x1) / PW, (y2 - y1) / PH
        for ph in range(PH):
            for pw in range(PW):
                acc = feat.new_zeros(C)
                for iy in range(s):
                    for ix in range(s):
                        y = y1 + ph * bh + (iy + 0.5) * bh / s
                        x = x1 + pw * bw + (ix + 0.5) * bw / s
                        acc = acc + _tv_bilinear(feat[b], y, x)
                out[k, :, ph, pw] = acc / (s * s)
    return out
'''),
    ex(r'''
def roi_align_scratch(feat, boxes, output_size, spatial_scale=1.0, sampling_ratio=2):
    """Vectorized ROI Align, equivalent to
    torchvision.ops.roi_align(feat, boxes, output_size, spatial_scale, sampling_ratio, aligned=True).
    feat:  (N, C, H, W)
    boxes: (K, 5) float, rows = [batch_idx, x1, y1, x2, y2] in image coordinates
    output_size: (PH, PW); sampling_ratio: s > 0 sample points per bin per axis
    returns (K, C, PH, PW)
    Boundary rule per sample point: 0 if y < -1 or y > H or x < -1 or x > W,
    otherwise clamp (x, y) into [0, W-1] x [0, H-1] and interpolate bilinearly.
    """
    # TODO
    raise NotImplementedError
''', r'''
def roi_align_scratch(feat, boxes, output_size, spatial_scale=1.0, sampling_ratio=2):
    """Vectorized ROI Align, equivalent to
    torchvision.ops.roi_align(feat, boxes, output_size, spatial_scale, sampling_ratio, aligned=True).
    feat:  (N, C, H, W)
    boxes: (K, 5) float, rows = [batch_idx, x1, y1, x2, y2] in image coordinates
    output_size: (PH, PW); sampling_ratio: s > 0 sample points per bin per axis
    returns (K, C, PH, PW)
    Boundary rule per sample point: 0 if y < -1 or y > H or x < -1 or x > W,
    otherwise clamp (x, y) into [0, W-1] x [0, H-1] and interpolate bilinearly.
    """
    N, C, H, W = feat.shape
    PH, PW = output_size
    s = sampling_ratio
    K = boxes.shape[0]
    bidx = boxes[:, 0].long()
    x1, y1, x2, y2 = (boxes[:, 1:].to(feat.dtype) * spatial_scale - 0.5).unbind(1)   # each (K,)
    bw, bh = (x2 - x1) / PW, (y2 - y1) / PH
    ty = (torch.arange(PH * s, dtype=feat.dtype) + 0.5) / s       # bin units: ph + (iy + 0.5) / s
    tx = (torch.arange(PW * s, dtype=feat.dtype) + 0.5) / s
    ys = y1[:, None] + ty[None, :] * bh[:, None]                  # (K, PH*s)
    xs = x1[:, None] + tx[None, :] * bw[:, None]                  # (K, PW*s)
    yy = ys[:, :, None].expand(K, PH * s, PW * s)
    xx = xs[:, None, :].expand(K, PH * s, PW * s)
    valid = (yy >= -1) & (yy <= H) & (xx >= -1) & (xx <= W)       # (K, PH*s, PW*s)
    coords = torch.stack([xx.clamp(0, W - 1), yy.clamp(0, H - 1)], dim=-1)
    samples = bilinear_sample(feat[bidx], coords)                 # (K, C, PH*s, PW*s)
    samples = samples * valid[:, None].to(feat.dtype)
    return samples.reshape(K, C, PH, s, PW, s).mean(dim=(3, 5))
'''),
    code(r'''
# tests
feat = torch.randn(2, 3, 10, 12, dtype=torch.float64)
boxes = torch.tensor([
    [0,  2.0,  3.0, 14.0, 11.0],
    [1,  0.0,  0.0, 24.0, 20.0],      # whole image (spatial_scale = 0.5)
    [1, -6.0, -4.0,  5.0,  7.0],      # partially outside (top-left)
    [0, 18.0, 15.0, 27.0, 26.0],      # partially outside (bottom-right)
    [1,  7.3,  4.1,  8.0,  5.2],      # tiny box (smaller than one feature cell)
], dtype=torch.float64)
out = roi_align_scratch(feat, boxes, (3, 4), spatial_scale=0.5, sampling_ratio=2)
ref_loop = roi_align_loop(feat, boxes, (3, 4), 0.5, 2)
assert out.shape == (5, 3, 3, 4)
assert close(out, ref_loop, atol=1e-10), (out - ref_loop).abs().max()
if HAS_TV:
    ref_tv = tv_roi_align(feat, boxes, output_size=(3, 4), spatial_scale=0.5, sampling_ratio=2, aligned=True)
    assert close(out, ref_tv, atol=1e-10), (out - ref_tv).abs().max()
    print("✅ roi_align_scratch matches torchvision.ops.roi_align (aligned=True)")
else:
    print("✅ roi_align_scratch matches the loop reference (torchvision not importable here)")
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. Image filtering: Gaussian blur, Sobel, finite differences

**Notation**:

- $I\in\mathbb R^{H\times W}$ is one channel.
- $k\in\mathbb R^{K}$ is a 1-D kernel with taps $t\in\{-r,\dots,r\}$, $K = 2r+1$.
- `F.conv2d` computes the **cross-correlation** $(I\star G)[y,x] = \sum_{a,b} G[a,b]\,I[y+a,\,x+b]$, with no kernel flip.

**Gaussian kernel**: $k[t] = \exp\!\big(-\frac{t^2}{2\sigma^2}\big)\big/Z$, where $Z = \sum_{t=-r}^{r}\exp\!\big(-\frac{t^2}{2\sigma^2}\big)$. A common choice is $r = \lceil 3\sigma\rceil$: the continuous Gaussian puts only $P(|Z|>3)\approx 0.27\%$ of its mass beyond $3\sigma$, so truncating there changes little.

- Normalizing ($\sum k = 1$) makes the **DC gain** 1. A constant image $I\equiv c$ maps to $\sum_t k[t]\,c = c$, so brightness is preserved.
- Without normalization the truncated, sampled kernel sums to $Z\approx\sqrt{2\pi}\sigma\ne1$, and the image would be rescaled.

**Separability, and why it equals the 2-D filter.**

1. Because $\exp\!\big(-\frac{a^2+b^2}{2\sigma^2}\big) = \exp\!\big(-\frac{a^2}{2\sigma^2}\big)\exp\!\big(-\frac{b^2}{2\sigma^2}\big)$, the normalized 2-D kernel is the outer product $G[a,b] = k[a]\,k[b]$, i.e. $G = kk^\top$, a rank-1 matrix.
   - Its normalizer is $\sum_{a,b}k[a]k[b] = (\sum_a k[a])^2 = 1$.
2. For any rank-1 kernel $G[a,b]=u[a]\,v[b]$, the finite double sum can be reordered:
   $$(I\star G)[y,x] = \sum_a u[a]\sum_b v[b]\,I[y+a,\,x+b] = \sum_a u[a]\,J[y+a,\,x],\qquad J[y',x] = \sum_b v[b]\,I[y',\,x+b].$$
   $J$ is the 1-D filter $v$ along W, and the outer sum is the 1-D filter $u$ along H. The two results are **exactly** equal (up to floating-point rounding), not an approximation.
3. Padding. The code pads the image once, on both axes, before the two "valid" passes. Then both computations read the same padded array, and step 2 applies verbatim.
4. Cost per output pixel per channel: $K^2$ multiply-adds for the 2-D kernel vs $2K$ for the two passes. For $\sigma=1.5$ ($K=11$) that is 121 vs 22.

**Implementation details**:

- For multiple channels use a **depthwise conv**: weight `(C, 1, 1, K)` + `groups=C`. Each channel is filtered independently, with no channel mixing.
- Cross-correlation vs convolution only differs by a kernel flip. That is irrelevant for the symmetric Gaussian, but it flips the sign of antisymmetric kernels like Sobel (below).

**Padding modes** (`F.pad`):

- `reflect` = `d c b | a b c d | c b a`: does not repeat the edge pixel; corresponds to scipy's `mirror`.
- `replicate` = `a a a | a b c d`: scipy `nearest`.
- `constant` = 0: darkens the edges, because part of the kernel mass falls on zeros.
- `reflect` requires pad < the length of that dimension.

**Sobel = smoothing × derivative.**
$$
K_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix} = \underbrace{\begin{bmatrix}1\\2\\1\end{bmatrix}}_{s\ \text{(smooth along } y)}\underbrace{\begin{bmatrix}-1&0&1\end{bmatrix}}_{d\ \text{(differentiate along } x)},\qquad K_y = K_x^\top
$$

1. $d = [-1, 0, 1]$ applied as a cross-correlation gives $I[x+1]-I[x-1]$. By Taylor expansion, $I(x+1)-I(x-1) = 2I'(x) + \tfrac13 I^{(3)}(x) + \dots$, i.e. twice the derivative with $O(h^2)$ error.
2. $s=[1,2,1]$ is a binomial smoothing kernel (sum 4, variance $\tfrac12$ after normalization, roughly a small Gaussian). It suppresses noise perpendicular to the derivative direction.
3. Being a rank-1 kernel, Sobel is separable by the argument above.
4. Ramp check, for $I = ax + by$:
   - $d$ gives $2a$ in every row, and $s$ sums three rows with weights $1+2+1=4$, so $G_x = 8a$. Divide by 8 for a true derivative estimate.
   - Likewise $G_y = 8b$.
5. Sign. With cross-correlation, $G_x>0$ where intensity increases to the right. A true convolution (with the kernel flipped) would give the opposite sign.
6. Gradient magnitude $\sqrt{G_x^2+G_y^2}$. If you backpropagate through it, $\frac{d}{du}\sqrt u = \frac{1}{2\sqrt u}$ is $+\infty$ at $u=0$, and the chain rule multiplies it by $\partial u/\partial G_x = 2G_x = 0$. In IEEE arithmetic $\infty\cdot0=$ NaN, so flat regions produce **NaN** gradients. Use $\sqrt{G_x^2+G_y^2+\varepsilon}$.

**Finite differences** (used in TV and smoothness losses): `dx = I[..., 1:] - I[..., :-1]` is the forward difference, one element shorter than the input.

- Taylor: $I(x+1)-I(x) = I'(x) + \tfrac12 I''(x)+\dots$. It is a first-order estimate of the derivative at $x$, or equivalently a second-order estimate at the midpoint $x+\tfrac12$.
'''),
    ex(r'''
def gaussian_kernel1d(sigma, radius=None, dtype=torch.float64):
    """Normalized 1D Gaussian kernel of length 2*radius+1; radius defaults to ceil(3*sigma)."""
    # TODO
    raise NotImplementedError


def gaussian_blur(img, sigma, radius=None):
    """Separable Gaussian blur with REFLECT padding (output has the same H, W).
    img: (N, C, H, W) float. Each channel is filtered independently (depthwise conv, groups=C).
    """
    # TODO
    raise NotImplementedError
''', r'''
def gaussian_kernel1d(sigma, radius=None, dtype=torch.float64):
    """Normalized 1D Gaussian kernel of length 2*radius+1; radius defaults to ceil(3*sigma)."""
    if radius is None:
        radius = math.ceil(3 * sigma)
    t = torch.arange(-radius, radius + 1, dtype=dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def gaussian_blur(img, sigma, radius=None):
    """Separable Gaussian blur with REFLECT padding (output has the same H, W).
    img: (N, C, H, W) float. Each channel is filtered independently (depthwise conv, groups=C).
    """
    N, C, H, W = img.shape
    k = gaussian_kernel1d(sigma, radius, img.dtype)
    r = (k.numel() - 1) // 2
    x = F.pad(img, (r, r, r, r), mode="reflect")
    kx = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)     # (C, 1, 1, K): filter along W
    ky = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)     # (C, 1, K, 1): filter along H
    x = F.conv2d(x, kx, groups=C)
    return F.conv2d(x, ky, groups=C)
'''),
    code(r'''
# tests
import scipy.ndimage as ndi
k = gaussian_kernel1d(1.5)
assert k.numel() == 2 * math.ceil(4.5) + 1 and abs(k.sum().item() - 1) < 1e-12
assert close(k, k.flip(0)) and k.argmax().item() == k.numel() // 2
kb = gaussian_kernel1d(4.0, radius=20)                          # variance ~ sigma^2 for a wide support
t = torch.arange(-20, 21, dtype=torch.float64)
assert abs((kb * t ** 2).sum().item() - 16.0) < 1e-3

img = torch.randn(2, 3, 16, 13, dtype=torch.float64)
sigma = 1.5; r = math.ceil(3 * sigma)
out = gaussian_blur(img, sigma)
assert out.shape == img.shape
# (a) separable == direct 2D conv with the outer-product kernel
k2 = torch.outer(k, k).expand(3, 1, -1, -1).contiguous()
direct = F.conv2d(F.pad(img, (r, r, r, r), mode="reflect"), k2, groups=3)
assert close(out, direct, atol=1e-12)
# (b) matches scipy (torch 'reflect' == scipy 'mirror')
ref = ndi.gaussian_filter(img.numpy(), sigma=sigma, mode="mirror", radius=r, axes=(2, 3))
assert close(out, torch.from_numpy(ref), atol=1e-10)
# (c) DC gain 1: a constant image stays constant
assert close(gaussian_blur(torch.full((1, 1, 9, 9), 3.0, dtype=torch.float64), 1.0), torch.full((1, 1, 9, 9), 3.0, dtype=torch.float64))
print("✅ gaussian_kernel1d / gaussian_blur")
'''),
    ex(r'''
def sobel(img):
    """Sobel gradients with REPLICATE padding.
    img: (N, 1, H, W) float. Returns gx, gy, mag, each (N, 1, H, W);
    gx > 0 where intensity increases with x (to the right), gy > 0 where it increases with y (downwards);
    mag = sqrt(gx^2 + gy^2).
    """
    # TODO
    raise NotImplementedError


def image_gradients(img):
    """Forward finite differences, zero-padded at the end so the shape is preserved.
    img: (N, C, H, W). Returns dx, dy (N, C, H, W):
    dx[..., :, :-1] = img[..., :, 1:] - img[..., :, :-1], dx[..., :, -1] = 0; dy likewise along H.
    """
    # TODO
    raise NotImplementedError
''', r'''
def sobel(img):
    """Sobel gradients with REPLICATE padding.
    img: (N, 1, H, W) float. Returns gx, gy, mag, each (N, 1, H, W);
    gx > 0 where intensity increases with x (to the right), gy > 0 where it increases with y (downwards);
    mag = sqrt(gx^2 + gy^2).
    """
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=img.dtype)
    w = torch.stack([kx, kx.T])[:, None]                 # (2, 1, 3, 3)
    g = F.conv2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), w)
    gx, gy = g[:, 0:1], g[:, 1:2]
    return gx, gy, torch.sqrt(gx ** 2 + gy ** 2)


def image_gradients(img):
    """Forward finite differences, zero-padded at the end so the shape is preserved.
    img: (N, C, H, W). Returns dx, dy (N, C, H, W):
    dx[..., :, :-1] = img[..., :, 1:] - img[..., :, :-1], dx[..., :, -1] = 0; dy likewise along H.
    """
    dx = torch.zeros_like(img)
    dy = torch.zeros_like(img)
    dx[..., :, :-1] = img[..., :, 1:] - img[..., :, :-1]
    dy[..., :-1, :] = img[..., 1:, :] - img[..., :-1, :]
    return dx, dy
'''),
    code(r'''
# tests
H, W = 9, 11
ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
ramp = (3 * xs + 2 * ys)[None, None]
gx, gy, mag = sobel(ramp)
assert close(gx[..., 1:-1, 1:-1], torch.full_like(gx[..., 1:-1, 1:-1], 24.0))       # 8 * a
assert close(gy[..., 1:-1, 1:-1], torch.full_like(gy[..., 1:-1, 1:-1], 16.0))       # 8 * b
assert close(mag[..., 1:-1, 1:-1], torch.full_like(mag[..., 1:-1, 1:-1], math.hypot(24, 16)))
# full image (incl. borders) vs scipy, whose 'nearest' mode == torch 'replicate'
img = torch.randn(2, 1, H, W, dtype=torch.float64)
gx, gy, _ = sobel(img)
for n in range(2):
    a = img[n, 0].numpy()
    assert close(gx[n, 0], torch.from_numpy(ndi.sobel(a, axis=1, mode="nearest")), atol=1e-10)
    assert close(gy[n, 0], torch.from_numpy(ndi.sobel(a, axis=0, mode="nearest")), atol=1e-10)
dx, dy = image_gradients(ramp.expand(2, 3, H, W))
assert dx.shape == (2, 3, H, W)
assert (dx[..., :-1] == 3).all() and (dx[..., -1] == 0).all()
assert (dy[..., :-1, :] == 2).all() and (dy[..., -1, :] == 0).all()
print("✅ sobel / image_gradients")
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Histogram equalization (uint8, vectorized)

Goal: remap the gray levels with a monotone lookup table so that the output histogram is as flat as possible.

**Notation**:

- The image has $n$ pixels with levels in $\{0,\dots,255\}$.
- $h[k]$ is the number of pixels with level $k$, and $c[k] = \sum_{j\le k} h[j]$ is the cumulative count (the unnormalized CDF), so $c[255]=n$.
- $c_{min}=c[k_{min}] = h[k_{min}]$, where $k_{min}$ is the lowest level actually present.

**Why the CDF is the right map (continuous version).**

1. Let a gray level $X$ have a continuous, strictly increasing CDF $F_X$, and set $Y = F_X(X)$.
2. For $u\in[0,1]$: $P(Y\le u) = P\big(F_X(X)\le u\big) = P\big(X\le F_X^{-1}(u)\big) = F_X\big(F_X^{-1}(u)\big) = u$.
3. So $Y\sim\text{Uniform}(0,1)$. This is the probability integral transform: mapping every value through its own CDF flattens the histogram, and $255\,F_X$ flattens it on $[0,255]$.

**Discrete version used here.**

$$
\text{lut}[k] = \text{round}\Big(\frac{c[k] - c_{min}}{n - c_{min}}\cdot 255\Big),\qquad \text{out} = \text{lut}[\text{img}]
$$

1. **Monotone.** $c$ is non-decreasing, so lut is non-decreasing. The order of gray levels is preserved, and the image is never "inverted".
2. **Full range.** Subtracting $c_{min}$ and dividing by $n - c_{min}$ sends the lowest present level to 0 ($c[k_{min}]=c_{min}$) and the highest present level to 255 ($c=n$). Using $c[k]/n$ alone would leave the darkest level at $255\,h[k_{min}]/n > 0$.
3. **Only approximately uniform.** All pixels sharing a level map to the same output level. A level holding 30% of the pixels stays a 30% spike, and only the cumulative distribution is (approximately) stretched to a straight line.

**Worked example**: levels $[10, 10, 20, 30]$, so $n=4$.

- $c[10]=2$, $c[20]=3$, $c[30]=4$, and $c_{min}=2$.
- Then lut$[10]=0$, lut$[20]=\lfloor \tfrac{1}{2}\cdot255+0.5\rfloor = 128$, and lut$[30]=255$.

**Cost**: $O(n + 256)$ time (one `bincount`, one `cumsum` over 256 bins, one gather) and $O(256)$ extra memory.

- Vectorization: `torch.bincount(img.flatten().long(), minlength=256)` → `cumsum` → table lookup `lut[img.long()]` (gather is just indexing).
- **uint8 pitfalls**: `bincount` / indexing needs `long`; do intermediate computations in float64; `(cdf - cdf_min) * 255` can **overflow** in uint8 / int32.
- **Edge case**: a constant image has $n = c_{min}$ → the denominator is 0; just return the original image.
- Round with `floor(v + 0.5)` (`torch.round` is round-half-to-even, which can differ by 1 from Python / OpenCV).
'''),
    code(r'''
def hist_equalize_loop(img):
    """Pure-Python loop reference. img: (H, W) uint8 tensor."""
    vals = [int(v) for v in img.flatten().tolist()]
    n = len(vals)
    hist = [0] * 256
    for v in vals:
        hist[v] += 1
    cdf, run = [], 0
    for h in hist:
        run += h
        cdf.append(run)
    cdf_min = next(c for c, h in zip(cdf, hist) if h > 0)
    if n == cdf_min:
        return img.clone()
    lut = [min(255, max(0, math.floor((c - cdf_min) * 255.0 / (n - cdf_min) + 0.5))) for c in cdf]
    return torch.tensor([lut[v] for v in vals], dtype=torch.uint8).reshape(img.shape)
'''),
    ex(r'''
def hist_equalize(img):
    """Vectorized histogram equalization (no Python loops over pixels or bins).
    img: (H, W) uint8. Returns (H, W) uint8, same result as hist_equalize_loop
    (lut = floor((cdf - cdf_min) * 255 / (n - cdf_min) + 0.5), clamped to [0, 255]; constant image -> unchanged).
    """
    # TODO
    raise NotImplementedError
''', r'''
def hist_equalize(img):
    """Vectorized histogram equalization (no Python loops over pixels or bins).
    img: (H, W) uint8. Returns (H, W) uint8, same result as hist_equalize_loop
    (lut = floor((cdf - cdf_min) * 255 / (n - cdf_min) + 0.5), clamped to [0, 255]; constant image -> unchanged).
    """
    flat = img.flatten().long()
    hist = torch.bincount(flat, minlength=256)              # (256,)
    cdf = hist.cumsum(0)
    n = flat.numel()
    cdf_min = cdf[hist > 0][0]
    if n == cdf_min.item():
        return img.clone()
    lut = torch.floor((cdf - cdf_min).double() * 255.0 / (n - cdf_min).double() + 0.5)
    lut = lut.clamp(0, 255).to(torch.uint8)
    return lut[flat].reshape(img.shape)
'''),
    code(r'''
# tests
low_contrast = torch.randint(60, 110, (24, 20), dtype=torch.uint8)
out = torch.as_tensor(hist_equalize(low_contrast))      # accept a NumPy return as well
assert out.dtype == torch.uint8 and out.shape == low_contrast.shape
assert same_values(out, hist_equalize_loop(low_contrast))
assert out.min() == 0 and out.max() == 255                           # contrast stretched to the full range
v_in, v_out = low_contrast.flatten().long(), out.flatten().long()    # mapping is monotonic
order = torch.argsort(v_in)
assert (v_out[order].diff() >= 0).all()
const = torch.full((5, 5), 77, dtype=torch.uint8)
assert same_values(hist_equalize(const), const)                      # edge case: constant image
skew = (torch.rand(32, 32) ** 4 * 255).to(torch.uint8)               # dark-skewed image
assert same_values(hist_equalize(skew), hist_equalize_loop(skew))
# uint8 overflow, the classic trap
a = torch.tensor([200], dtype=torch.uint8); b = torch.tensor([100], dtype=torch.uint8)
assert (a + b).item() == 44 and (b - a).item() == 156                 # wraps mod 256!
print("✅ hist_equalize")
'''),
    code(r'''
# Worked example from the text (loop reference): levels [10, 10, 20, 30] -> [0, 0, 128, 255]
_out = hist_equalize_loop(torch.tensor([[10, 10], [20, 30]], dtype=torch.uint8)).flatten().tolist()
print("equalized:", _out)
assert _out == [0, 0, 128, 255]
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. Color spaces and broadcasting in normalize

- **Grayscale** (ITU-R BT.601 luma): $Y = 0.299R + 0.587G + 0.114B$ (green has the largest weight, as the human eye is most sensitive to it). torchvision uses 0.2989.
- **YCbCr** (JPEG full-range, input in [0,1]):
$$
\begin{bmatrix}Y\\C_b\\C_r\end{bmatrix} = M\begin{bmatrix}R\\G\\B\end{bmatrix} + \begin{bmatrix}0\\0.5\\0.5\end{bmatrix},\quad
M = \begin{bmatrix}0.299 & 0.587 & 0.114\\ -0.168736 & -0.331264 & 0.5\\ 0.5 & -0.418688 & -0.081312\end{bmatrix}
$$
  **Where the chroma rows come from.**

  1. $C_b$ and $C_r$ are scaled color differences: $C_b = \frac{B - Y}{2(1-0.114)} + 0.5 = \frac{B-Y}{1.772}+0.5$ and $C_r = \frac{R - Y}{2(1-0.299)} + 0.5 = \frac{R-Y}{1.402}+0.5$.
  2. The scale is chosen so that each difference spans exactly $[-0.5, 0.5]$. For example, $B - Y$ is largest for pure blue, where it equals $1-0.114$.
  3. Expanding gives the second and third rows of $M$. For instance, $-0.299/1.772 = -0.168736$ and $-0.587/1.402 = -0.418688$.
  4. A neutral gray $R=G=B$ has $Y=R$, so $C_b=C_r=0.5$, which the test checks.

  Inverse transform: $M^{-1}(\cdot - \text{offset})$. Video codecs and VAE-latent analysis often work in YCbCr / YUV (high-resolution luma, subsampled chroma).
- A color transform is a **per-pixel 3×3 matmul**: `einsum('ij,...jhw->...ihw', M, img)`. That is $9$ multiply-adds per pixel, $O(NHW)$.
- **ImageNet normalize**: `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` (RGB order, [0,1] range!).
  - **The broadcasting rule.** Shapes are aligned from the **right**, and each aligned pair of sizes must be equal or contain a 1. Missing leading dimensions count as 1.
  - NCHW: the mean needs `view(1, 3, 1, 1)` (or `(3, 1, 1)`) so that the 3 lines up with C. In NHWC, `(3,)` already right-aligns with the last dimension, C.
  - **Silent bug**: subtracting a `(3,)` mean directly from an `(N, 3, H, W)` image aligns the 3 with **W**.
    - If `W == 3`, the rule is satisfied and the mean is applied per column instead of per channel, with no error.
    - If `W == 1`, the result silently grows to `(N, 3, H, 3)`.
    - Only other widths raise an error.
  - OpenCV reads images as **BGR** + uint8 [0,255]; forgetting `[..., ::-1]` and `/255` is a classic accident.
'''),
    code(r'''
YCBCR_M = torch.tensor([[0.299, 0.587, 0.114],
                        [-0.168736, -0.331264, 0.5],
                        [0.5, -0.418688, -0.081312]], dtype=torch.float64)
YCBCR_OFFSET = torch.tensor([0.0, 0.5, 0.5], dtype=torch.float64)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])
'''),
    ex(r'''
def rgb_to_gray(img):
    """img: (..., 3, H, W) float RGB. Returns (..., 1, H, W) with weights (0.299, 0.587, 0.114)."""
    # TODO
    raise NotImplementedError


def rgb_to_ycbcr(img):
    """img: (..., 3, H, W) float RGB in [0, 1] -> (..., 3, H, W) YCbCr using YCBCR_M and YCBCR_OFFSET."""
    # TODO
    raise NotImplementedError


def ycbcr_to_rgb(img):
    """Exact inverse of rgb_to_ycbcr (use torch.linalg.inv(YCBCR_M))."""
    # TODO
    raise NotImplementedError


def normalize(img, mean, std, channel_dim=-3):
    """(img - mean) / std with mean, std of shape (C,) broadcast along `channel_dim`
    (channel_dim=-3 for (..., C, H, W), channel_dim=-1 for (..., H, W, C))."""
    # TODO
    raise NotImplementedError


def denormalize(img, mean, std, channel_dim=-3):
    """Inverse of normalize."""
    # TODO
    raise NotImplementedError
''', r'''
def rgb_to_gray(img):
    """img: (..., 3, H, W) float RGB. Returns (..., 1, H, W) with weights (0.299, 0.587, 0.114)."""
    w = torch.tensor([0.299, 0.587, 0.114], dtype=img.dtype, device=img.device)
    return (img * w.view(3, 1, 1)).sum(dim=-3, keepdim=True)


def rgb_to_ycbcr(img):
    """img: (..., 3, H, W) float RGB in [0, 1] -> (..., 3, H, W) YCbCr using YCBCR_M and YCBCR_OFFSET."""
    M = YCBCR_M.to(img)
    return torch.einsum("ij,...jhw->...ihw", M, img) + YCBCR_OFFSET.to(img).view(3, 1, 1)


def ycbcr_to_rgb(img):
    """Exact inverse of rgb_to_ycbcr (use torch.linalg.inv(YCBCR_M))."""
    Minv = torch.linalg.inv(YCBCR_M).to(img)
    return torch.einsum("ij,...jhw->...ihw", Minv, img - YCBCR_OFFSET.to(img).view(3, 1, 1))


def _chan_shape(img, channel_dim):
    shape = [1] * img.ndim
    shape[channel_dim] = -1
    return shape


def normalize(img, mean, std, channel_dim=-3):
    """(img - mean) / std with mean, std of shape (C,) broadcast along `channel_dim`
    (channel_dim=-3 for (..., C, H, W), channel_dim=-1 for (..., H, W, C))."""
    shape = _chan_shape(img, channel_dim)
    return (img - mean.to(img).view(shape)) / std.to(img).view(shape)


def denormalize(img, mean, std, channel_dim=-3):
    """Inverse of normalize."""
    shape = _chan_shape(img, channel_dim)
    return img * std.to(img).view(shape) + mean.to(img).view(shape)
'''),
    code(r'''
# tests
rgb = torch.rand(2, 3, 5, 3, dtype=torch.float64)             # W == 3 on purpose (see the silent bug below)
g = rgb_to_gray(rgb)
assert g.shape == (2, 1, 5, 3)
assert close(rgb_to_gray(torch.ones(3, 4, 4, dtype=torch.float64)), torch.ones(1, 4, 4, dtype=torch.float64))
if HAS_TV:
    assert close(g.float(), TF.rgb_to_grayscale(rgb.float()), atol=1e-3)
ycc = rgb_to_ycbcr(rgb)
assert close(ycbcr_to_rgb(ycc), rgb, atol=1e-10)
gray3 = torch.full((3, 2, 2), 0.3, dtype=torch.float64)
assert close(rgb_to_ycbcr(gray3)[1:], torch.full((2, 2, 2), 0.5, dtype=torch.float64))   # neutral -> Cb = Cr = 0.5
red = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).view(3, 1, 1)
assert close(rgb_to_ycbcr(red).flatten(), torch.tensor([0.299, 0.5 - 0.168736, 1.0], dtype=torch.float64))

x = normalize(rgb, IMAGENET_MEAN, IMAGENET_STD)
manual = (rgb - IMAGENET_MEAN.double().view(1, 3, 1, 1)) / IMAGENET_STD.double().view(1, 3, 1, 1)
assert close(x, manual) and close(denormalize(x, IMAGENET_MEAN, IMAGENET_STD), rgb)
x_nhwc = normalize(rgb.permute(0, 2, 3, 1), IMAGENET_MEAN, IMAGENET_STD, channel_dim=-1)
assert close(x_nhwc.permute(0, 3, 1, 2), x)
if HAS_TV:
    assert close(x, TF.normalize(rgb, IMAGENET_MEAN.tolist(), IMAGENET_STD.tolist()))
wrong = (rgb - IMAGENET_MEAN.double()) / IMAGENET_STD.double()   # broadcasts along W, no error raised!
assert wrong.shape == rgb.shape and not close(wrong, x)
print("✅ color conversions / normalize (and the silent broadcasting bug)")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Vectorized data augmentation (per-sample random crop / flip + box transforms)

When training world models / video diffusion, data augmentation is often done on the GPU for the whole batch, with different parameters per sample → you **cannot** write `for i in range(N)`.

**Random crop (integer offsets)**: fetch everything in one shot with advanced indexing:
```python
rows = top[:, None] + torch.arange(h)          # (N, h)
cols = left[:, None] + torch.arange(w)         # (N, w)
out = imgs[n_idx[:, None, None], :, rows[:, :, None], cols[:, None, :]]   # -> (N, h, w, C) !
```
⚠️ When advanced indices are separated by a slice `:`, the broadcast dimensions are placed **first** → the result is `(N, h, w, C)`, which needs `permute(0, 3, 1, 2)`.
(Equivalent approaches: `gather`; or build a pixel grid with `bilinear_sample` / `grid_sample` -- the latter also supports sub-pixel offset, scale, and rotation, i.e. the GPU version of RandomResizedCrop.)

**Per-sample flip**: `torch.where(mask.view(N, 1, 1, 1), imgs.flip(-1), imgs)`.

**Box transforms** (`xyxy`, **pixel-edge continuous coordinates** as in §1: pixel $k$ covers $[k, k+1)$, a box covers $[x_1, x_2)\times[y_1,y_2)$, and coordinates range over $[0, W]$):

- **Crop**: the crop window $[\text{left}, \text{left}+w)$ becomes the new origin.
  - Translate with `x -= left, y -= top`.
  - The visible part of the box is the **intersection** of intervals $[x_1,x_2)\cap[0,w)$, which is exactly clipping both endpoints to $[0,w]$ (the same for y).
  - A box whose intersection is empty ends up with $x_1 = x_2$ or $y_1=y_2$, i.e. zero area, and is marked invalid.
- **Hflip**: the continuous map is $x\mapsto w - x$ (a reflection about the center line $x=w/2$).
  - *Check on pixels.* Pixel $k$, covering $[k, k+1)$, maps to $(w-k-1,\ w-k]$, which is pixel $w-1-k$, as `flip(-1)` does. That is why the formula uses `w` and not `w - 1`; the `w - 1 - k` form is for **integer pixel indices**, not edge coordinates.
  - A reflection reverses order, so the interval $[x_1, x_2)$ maps to $(w-x_2,\ w-x_1]$. The endpoints **swap roles**: `x1' = w - x2, x2' = w - x1`. Without the swap you get $x_1 > x_2$.
- **Order**: the flip is applied after the crop, so it uses the **crop** width $w$, not the original $W$.

> 🗣️ **How to say it in the interview**
> "Since each sample has its own crop offset, I'll build per-sample row and column index tensors and use a single advanced-indexing call, which is fully vectorized. One subtlety: because the advanced indices are separated by a slice, PyTorch moves the broadcast dimensions to the front, so I get N, h, w, C and need a permute. For the boxes I'm using continuous edge coordinates, so a horizontal flip maps x to w minus x and swaps x1 and x2."
'''),
    ex(r'''
def batch_random_crop(imgs, offsets, size):
    """Per-sample crop without Python loops.
    imgs: (N, C, H, W); offsets: (N, 2) long, rows = [top, left]; size: (h, w), crops assumed in-bounds.
    returns (N, C, h, w) with out[n] = imgs[n, :, top:top+h, left:left+w].
    """
    # TODO
    raise NotImplementedError


def batch_hflip(imgs, flip):
    """imgs: (N, C, H, W); flip: (N,) bool. Flip horizontally only the samples where flip is True."""
    # TODO
    raise NotImplementedError
''', r'''
def batch_random_crop(imgs, offsets, size):
    """Per-sample crop without Python loops.
    imgs: (N, C, H, W); offsets: (N, 2) long, rows = [top, left]; size: (h, w), crops assumed in-bounds.
    returns (N, C, h, w) with out[n] = imgs[n, :, top:top+h, left:left+w].
    """
    N = imgs.shape[0]
    h, w = size
    rows = offsets[:, 0:1] + torch.arange(h)             # (N, h)
    cols = offsets[:, 1:2] + torch.arange(w)             # (N, w)
    n = torch.arange(N)[:, None, None]                   # (N, 1, 1)
    out = imgs[n, :, rows[:, :, None], cols[:, None, :]] # (N, h, w, C): advanced dims go first
    return out.permute(0, 3, 1, 2).contiguous()


def batch_hflip(imgs, flip):
    """imgs: (N, C, H, W); flip: (N,) bool. Flip horizontally only the samples where flip is True."""
    return torch.where(flip.view(-1, 1, 1, 1), imgs.flip(-1), imgs)
'''),
    code(r'''
# tests
N, C, H, W, h, w = 5, 3, 12, 16, 7, 9
imgs = torch.randn(N, C, H, W)
offsets = torch.stack([torch.randint(0, H - h + 1, (N,)), torch.randint(0, W - w + 1, (N,))], 1)
crops = batch_random_crop(imgs, offsets, (h, w))
assert crops.shape == (N, C, h, w)
for n in range(N):
    t, l = offsets[n].tolist()
    assert same_values(crops[n], imgs[n, :, t:t + h, l:l + w])
# same crop via bilinear_sample on an integer pixel grid
ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
coords = torch.stack([xs[None] + offsets[:, 1, None, None], ys[None] + offsets[:, 0, None, None]], -1).float()
assert close(bilinear_sample(imgs, coords), crops)
flip = torch.tensor([True, False, True, False, False])
fl = batch_hflip(imgs, flip)
for n in range(N):
    assert same_values(fl[n], imgs[n].flip(-1) if flip[n] else imgs[n])
print("✅ batch_random_crop / batch_hflip")
'''),
    ex(r'''
def transform_boxes(boxes, offsets, size, flip):
    """Apply the same crop-then-hflip to boxes.
    boxes:   (N, M, 4) float xyxy, continuous pixel-edge coords (box covers [x1, x2) x [y1, y2))
    offsets: (N, 2) [top, left]; size: (h, w) crop size; flip: (N,) bool (flip applied AFTER the crop)
    returns new_boxes (N, M, 4) clipped to [0, w] x [0, h] with x1 <= x2, and valid (N, M) bool (area > 0).
    """
    # TODO
    raise NotImplementedError
''', r'''
def transform_boxes(boxes, offsets, size, flip):
    """Apply the same crop-then-hflip to boxes.
    boxes:   (N, M, 4) float xyxy, continuous pixel-edge coords (box covers [x1, x2) x [y1, y2))
    offsets: (N, 2) [top, left]; size: (h, w) crop size; flip: (N,) bool (flip applied AFTER the crop)
    returns new_boxes (N, M, 4) clipped to [0, w] x [0, h] with x1 <= x2, and valid (N, M) bool (area > 0).
    """
    h, w = size
    top = offsets[:, 0:1].to(boxes.dtype)          # (N, 1) broadcasts over M
    left = offsets[:, 1:2].to(boxes.dtype)
    x1 = (boxes[..., 0] - left).clamp(0, w)
    y1 = (boxes[..., 1] - top).clamp(0, h)
    x2 = (boxes[..., 2] - left).clamp(0, w)
    y2 = (boxes[..., 3] - top).clamp(0, h)
    f = flip[:, None]
    nx1 = torch.where(f, w - x2, x1)
    nx2 = torch.where(f, w - x1, x2)
    out = torch.stack([nx1, y1, nx2, y2], dim=-1)
    valid = (nx2 > nx1) & (y2 > y1)
    return out, valid
'''),
    code(r'''
# tests: rasterize each box into a mask, transform the mask with the image ops, read the box back
N, M, H, W, h, w = 6, 3, 20, 24, 12, 14
g = torch.Generator().manual_seed(1)
offsets = torch.stack([torch.randint(0, H - h + 1, (N,), generator=g), torch.randint(0, W - w + 1, (N,), generator=g)], 1)
flip = torch.rand(N, generator=g) < 0.5
x1 = torch.randint(0, W - 2, (N, M), generator=g); y1 = torch.randint(0, H - 2, (N, M), generator=g)
x2 = x1 + torch.randint(1, 10, (N, M), generator=g); y2 = y1 + torch.randint(1, 10, (N, M), generator=g)
boxes = torch.stack([x1, y1, x2.clamp(max=W), y2.clamp(max=H)], -1).float()
new_boxes, valid = transform_boxes(boxes, offsets, (h, w), flip)
assert new_boxes.shape == (N, M, 4) and valid.shape == (N, M)
assert (new_boxes[..., 2] >= new_boxes[..., 0]).all()
for m in range(M):
    masks = torch.zeros(N, 1, H, W)
    for n in range(N):
        bx1, by1, bx2, by2 = boxes[n, m].long().tolist()
        masks[n, 0, by1:by2, bx1:bx2] = 1
    tm = batch_hflip(batch_random_crop(masks, offsets, (h, w)), flip)
    for n in range(N):
        nz = tm[n, 0].nonzero()
        if nz.numel() == 0:
            assert not valid[n, m]
            continue
        exp = torch.tensor([nz[:, 1].min(), nz[:, 0].min(), nz[:, 1].max() + 1, nz[:, 0].max() + 1]).float()
        assert valid[n, m] and same_values(new_boxes[n, m], exp), (n, m, new_boxes[n, m], exp)
print("✅ transform_boxes (checked against transformed masks)")
'''),

    # ------------------------------------------------------------------ 11
    md(r'''
## 11. ViT patch embedding and 2D sincos positional embedding

**Patch embedding**: cut `(N, C, H, W)` into $L = \frac{H}{p}\cdot\frac{W}{p}$ patches of `p×p`, flatten each patch into $C p^2$ dimensions, then pass through a Linear to $D$ dimensions.

- `nn.Conv2d(C, D, kernel_size=p, stride=p)` is **exactly equivalent**.
  - *Proof*: the conv output at token $(r, s)$ and channel $d$ is
    $$\text{out}[d,r,s] = b_d + \sum_{c<C}\sum_{a<p}\sum_{e<p} \mathcal W[d,c,a,e]\; x[c,\, rp+a,\, sp+e].$$
  - With stride $=$ kernel $=p$, the windows $\{rp,\dots,rp+p-1\}\times\{sp,\dots,sp+p-1\}$ tile the image with no overlap. The sum is therefore the dot product of row $d$ of the reshaped weight `(D, C·p·p)` with the patch flattened in the **same** index order $(c, a, e)$, plus $b_d$. That is a Linear layer applied to each patch.
  - Cost: $O(N\,L\,C p^2 D) = O(N\,CHW\,D)$ multiply-adds either way.
- patchify: `x.reshape(N, C, H/p, p, W/p, p).permute(0, 2, 4, 1, 3, 5).reshape(N, L, C*p*p)`, with tokens in row-major order (rows first, then columns).
- The same holds in a video DiT: `Conv3d(k=(pt, p, p), s=(pt, p, p))` = tubelet embedding.

**2D sincos PE** (MAE / DiT style): half of $D$ encodes the row $y$, the other half the column $x$; each 1D encoding:
$$
\omega_k = \frac{1}{T^{k/(D/4)}},\ k=0..\tfrac D4-1,\qquad \text{PE}_{1D}(pos) = [\sin(pos\,\omega),\ \cos(pos\,\omega)]
$$
**Notation**: $T$ is the temperature, 10000 by default. The frequencies $\omega_k$ form a geometric sequence from $1$ down to $T^{-(D/4-1)/(D/4)}$, so the wavelengths $2\pi/\omega_k$ range from about 6 to about $2\pi T$ grid steps. Which half (row or column) comes first is a convention that differs between implementations; it only has to be consistent between training and inference.

**Property (relative position), derived.**

1. By $\sin a\sin b + \cos a\cos b = \cos(a-b)$, the row block contributes $\sum_k\big[\sin(y_p\omega_k)\sin(y_q\omega_k) + \cos(y_p\omega_k)\cos(y_q\omega_k)\big] = \sum_k \cos\big((y_p-y_q)\omega_k\big)$, and likewise for the column block. Hence
$$\langle \text{PE}(p), \text{PE}(q)\rangle = \sum_k \cos((y_p-y_q)\omega_k) + \sum_k \cos((x_p-x_q)\omega_k),$$
   which depends only on the **displacement** $p-q$.
2. More strongly, shifting a position by $\Delta$ rotates each $(\sin, \cos)$ pair by the angle $\Delta\omega_k$. So $\text{PE}(p+\Delta) = R_\Delta\,\text{PE}(p)$ for a fixed orthogonal matrix $R_\Delta$ that does not depend on $p$, and a linear layer can in principle express relative offsets.
3. Since PE is a fixed function of the integer grid position, a new resolution only requires regenerating it on the new grid. A learned PE table would instead have to be interpolated.

> 🗣️ **How to say it in the interview**
> "A patch embedding is just a strided convolution whose kernel equals the stride, so patches don't overlap. Equivalently I can patchify with reshape and permute and apply a linear layer; the two match exactly if I flatten each patch in channel, row, column order, which is the memory order of the conv weight. Let me prove it by copying the weights and comparing outputs."
'''),
    ex(r'''
def patchify(x, p):
    """x: (N, C, H, W) with H, W divisible by p.
    returns (N, L, C*p*p), L = (H/p)*(W/p), tokens in row-major patch order,
    each patch flattened in (c, ph, pw) order (matches Conv2d weight layout).
    """
    # TODO
    raise NotImplementedError


def sincos_2d_pos_embed(D, gh, gw, temperature=10000.0):
    """2D sincos positional embedding. D divisible by 4.
    returns (gh*gw, D); token l = r*gw + c has
    [sin(r*omega), cos(r*omega), sin(c*omega), cos(c*omega)], omega_k = temperature**(-k/(D/4)), k < D/4.
    """
    # TODO
    raise NotImplementedError
''', r'''
def patchify(x, p):
    """x: (N, C, H, W) with H, W divisible by p.
    returns (N, L, C*p*p), L = (H/p)*(W/p), tokens in row-major patch order,
    each patch flattened in (c, ph, pw) order (matches Conv2d weight layout).
    """
    N, C, H, W = x.shape
    assert H % p == 0 and W % p == 0
    gh, gw = H // p, W // p
    x = x.reshape(N, C, gh, p, gw, p).permute(0, 2, 4, 1, 3, 5)   # (N, gh, gw, C, p, p)
    return x.reshape(N, gh * gw, C * p * p)


def sincos_2d_pos_embed(D, gh, gw, temperature=10000.0):
    """2D sincos positional embedding. D divisible by 4.
    returns (gh*gw, D); token l = r*gw + c has
    [sin(r*omega), cos(r*omega), sin(c*omega), cos(c*omega)], omega_k = temperature**(-k/(D/4)), k < D/4.
    """
    assert D % 4 == 0
    q = D // 4
    omega = temperature ** (-torch.arange(q, dtype=torch.float64) / q)       # (q,)
    rr, cc = torch.meshgrid(torch.arange(gh, dtype=torch.float64), torch.arange(gw, dtype=torch.float64), indexing="ij")
    r = rr.reshape(-1, 1) * omega                                           # (L, q)
    c = cc.reshape(-1, 1) * omega
    return torch.cat([r.sin(), r.cos(), c.sin(), c.cos()], dim=1)           # (L, D)
'''),
    code(r'''
# tests: Conv2d(k=p, s=p) == patchify + Linear with copied weights
N, C, H, W, p, D = 2, 3, 12, 16, 4, 8
x = torch.randn(N, C, H, W, dtype=torch.float64)
conv = nn.Conv2d(C, D, kernel_size=p, stride=p).double()
lin = nn.Linear(C * p * p, D).double()
with torch.no_grad():
    lin.weight.copy_(conv.weight.reshape(D, -1))
    lin.bias.copy_(conv.bias)
tok_conv = conv(x).flatten(2).transpose(1, 2)        # (N, L, D)
tok_lin = lin(patchify(x, p))
assert tok_conv.shape == (N, (H // p) * (W // p), D)
assert close(tok_conv, tok_lin, atol=1e-10)
assert close(patchify(x, p), F.unfold(x, kernel_size=p, stride=p).transpose(1, 2))   # same as unfold

pe = sincos_2d_pos_embed(16, 3, 5)
assert pe.shape == (15, 16) and pe.abs().max() <= 1
assert close(pe[0], torch.cat([torch.zeros(4), torch.ones(4), torch.zeros(4), torch.ones(4)]).double())
assert close(pe[0, 8:], pe[5, 8:]) and close(pe[0, :8], pe[1, :8])   # col part depends only on col, row part on row
# inner product depends only on the relative offset
q = 4; omega = 10000.0 ** (-torch.arange(q, dtype=torch.float64) / q)
G = pe @ pe.T
pos = torch.tensor([[l // 5, l % 5] for l in range(15)], dtype=torch.float64)
d = pos[:, None, :] - pos[None, :, :]                                  # (L, L, 2)
expected = torch.cos(d[..., :1] * omega).sum(-1) + torch.cos(d[..., 1:] * omega).sum(-1)
assert close(G, expected, atol=1e-10)
print("✅ patchify == Conv2d patch embed, sincos_2d_pos_embed")
'''),

    # ------------------------------------------------------------------ 12
    md(r'''
## 12. Metrics: PSNR, SSIM, IoU / Dice

**PSNR.** For one image pair $x, y$ with $m$ values each (all channels and pixels), $\text{MSE} = \frac1m\sum_j (x_j-y_j)^2$ and

$$\text{PSNR} = 10\log_{10}\frac{L^2}{\text{MSE}}\ \text{dB},$$

where $L$ = `data_range` is the maximum possible value (1 for [0,1] images, 255 for uint8).

- *Scale*: MSE $=0.01$ with $L=1$ gives $10\log_{10}100 = 20$ dB. Halving the RMSE (dividing MSE by 4) adds $10\log_{10}4\approx 6.02$ dB.
- *Per image, then average.* $-10\log_{10}(\cdot)$ is convex, so by Jensen's inequality $\frac1N\sum_i \text{PSNR}_i \ \ge\ \text{PSNR}\big(\tfrac1N\sum_i \text{MSE}_i\big)$. The mean of per-image PSNRs is never below the "one MSE over the whole batch" number, and the two are equal only when all MSEs are equal. Papers report the former, so do the same.
- MSE $=0$ gives `inf`. For uint8 inputs, convert to float before subtracting, otherwise `b - a` wraps around mod 256.

**SSIM** (Wang et al. 2004).

*Local statistics*: with a normalized Gaussian window $G$ ($\sum G = 1$; the reference implementation uses $\sigma=1.5$, 11×11) applied by depthwise 'valid' convolution:

- the weighted means are $\mu_x = G * x$ and $\mu_y = G * y$;
- the weighted (biased) variances are $\sigma_x^2 = G*(x^2) - \mu_x^2$ and $\sigma_y^2 = G*(y^2) - \mu_y^2$;
- the weighted covariance is $\sigma_{xy} = G*(xy) - \mu_x\mu_y$.

These follow from $\operatorname{Var}=E[X^2]-E[X]^2$ under the window weights.

*Three comparison terms*:

$$
l = \frac{2\mu_x\mu_y + C_1}{\mu_x^2+\mu_y^2+C_1},\quad
c = \frac{2\sigma_x\sigma_y + C_2}{\sigma_x^2+\sigma_y^2+C_2},\quad
s = \frac{\sigma_{xy} + C_3}{\sigma_x\sigma_y+C_3},
$$

where $l$ compares luminance, $c$ contrast and $s$ structure (a correlation). The constants are $C_1=(0.01L)^2$ and $C_2=(0.03L)^2$.

*Combined formula*: with the standard choice $C_3 = C_2/2$, the factor $2\sigma_x\sigma_y+C_2 = 2(\sigma_x\sigma_y + C_3)$ cancels between $c$ and $s$, giving

$$
\text{SSIM}(x,y) = l\cdot c\cdot s = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2+\mu_y^2+C_1)(\sigma_x^2+\sigma_y^2+C_2)} .
$$

The reported score is the mean of this map over all window positions.

*Properties*:

1. It is symmetric in $x,y$.
2. $l\le 1$, because $2\mu_x\mu_y\le\mu_x^2+\mu_y^2 \iff (\mu_x-\mu_y)^2\ge0$.
3. The second factor is $\le 1$ because $2\sigma_{xy}\le 2\sigma_x\sigma_y\le\sigma_x^2+\sigma_y^2$ (Cauchy–Schwarz, then AM–GM).
4. Hence SSIM $\le 1$, with equality iff the local means, variances and correlation all match, e.g. for $x=y$.
5. SSIM can be negative for anti-correlated patches.

*Why $C_1, C_2$*: in flat, dark regions both numerator and denominator approach 0, and the ratio would be numerically unstable. The constants make SSIM $\to 1$ there instead.

*Assessment*: SSIM separates luminance, contrast and structure and correlates better with perceived quality than PSNR. Both are still pixel-aligned full-reference metrics, weaker than LPIPS / FVD for evaluating generated video (Q8). Library defaults differ (window type and size, padding, downsampling), so compare numbers only under identical settings.

**IoU / Dice** (segmentation masks $P, T$ as sets of pixels):

$$\text{IoU} = \frac{|P\cap T|}{|P\cup T|},\qquad \text{Dice} = \frac{2|P\cap T|}{|P|+|T|}.$$

- *Relation.* Since $|P|+|T| = |P\cup T| + |P\cap T|$, $\text{Dice} = \frac{2I}{U+I} = \frac{2\,\text{IoU}}{1+\text{IoU}}$, where $I$ is the intersection and $U$ the union.
- So Dice $\ge$ IoU, with equality only at 0 and 1, and Dice is a monotone function of IoU: both rank predictions of a single image identically. Averages over a dataset can rank methods differently, because the map is nonlinear.
- **Empty masks.** When pred and target are both empty, both scores are $0/0$. By convention they are set to 1 (a perfect prediction of "no object"), exposed through the parameter `empty_value`. If only one mask is empty, the intersection is 0 and the union is positive, so both scores are 0.
'''),
    ex(r'''
def psnr(x, y, data_range=1.0):
    """Per-image PSNR. x, y: (N, ...) any dtype (uint8 allowed). Returns float64 (N,), inf where mse == 0."""
    # TODO
    raise NotImplementedError


def ssim(x, y, data_range=1.0, sigma=1.5, radius=5):
    """Simple SSIM with a (2r+1)x(2r+1) Gaussian window, 'valid' convolution (no padding),
    C1 = (0.01*L)^2, C2 = (0.03*L)^2. x, y: (N, C, H, W) float. Returns (N,) = mean of the SSIM map.
    """
    # TODO
    raise NotImplementedError
''', r'''
def psnr(x, y, data_range=1.0):
    """Per-image PSNR. x, y: (N, ...) any dtype (uint8 allowed). Returns float64 (N,), inf where mse == 0."""
    mse = (x.double() - y.double()).pow(2).flatten(1).mean(1)
    return 10.0 * torch.log10(data_range ** 2 / mse)


def ssim(x, y, data_range=1.0, sigma=1.5, radius=5):
    """Simple SSIM with a (2r+1)x(2r+1) Gaussian window, 'valid' convolution (no padding),
    C1 = (0.01*L)^2, C2 = (0.03*L)^2. x, y: (N, C, H, W) float. Returns (N,) = mean of the SSIM map.
    """
    C = x.shape[1]
    k = gaussian_kernel1d(sigma, radius, x.dtype)
    win = torch.outer(k, k).expand(C, 1, -1, -1).contiguous()       # (C, 1, K, K)

    def filt(t):
        return F.conv2d(t, win, groups=C)

    mx, my = filt(x), filt(y)
    sxx = filt(x * x) - mx ** 2
    syy = filt(y * y) - my ** 2
    sxy = filt(x * y) - mx * my
    C1, C2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    s = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx ** 2 + my ** 2 + C1) * (sxx + syy + C2))
    return s.flatten(1).mean(1)
'''),
    code(r'''
# tests
x = torch.rand(3, 3, 32, 32, dtype=torch.float64)
p = psnr(x, (x + 0.1))
assert p.shape == (3,) and close(p, torch.full((3,), 20.0, dtype=torch.float64))   # mse = 0.01 -> 20 dB
assert torch.isinf(psnr(x, x)).all()
a = torch.full((1, 4, 4), 200, dtype=torch.uint8); b = torch.full((1, 4, 4), 100, dtype=torch.uint8)
assert close(psnr(a, b, 255.0), psnr(b, a, 255.0))                                 # no uint8 wrap-around
assert close(psnr(a, b, 255.0), torch.tensor([10 * math.log10(255 ** 2 / 100 ** 2)], dtype=torch.float64))

assert close(ssim(x, x), torch.ones(3, dtype=torch.float64), atol=1e-10)           # identity -> 1
assert close(ssim(x, x.flip(0)), ssim(x.flip(0), x))                               # symmetric
vals = [ssim(x, (x + s * torch.randn_like(x)).clamp(0, 1)).mean().item() for s in (0.01, 0.05, 0.1, 0.2, 0.4)]
print("SSIM vs noise std:", [round(v, 3) for v in vals])
assert all(v1 > v2 for v1, v2 in zip(vals, vals[1:])) and vals[0] <= 1.0          # monotone under noise
print("✅ psnr / ssim")
'''),
    ex(r'''
def iou_dice(pred, target, empty_value=1.0):
    """Per-sample IoU and Dice for binary masks.
    pred, target: (N, ...) bool (or 0/1). Returns (iou, dice), each float64 (N,).
    If both masks are empty for a sample, both scores = empty_value. No NaNs.
    """
    # TODO
    raise NotImplementedError
''', r'''
def iou_dice(pred, target, empty_value=1.0):
    """Per-sample IoU and Dice for binary masks.
    pred, target: (N, ...) bool (or 0/1). Returns (iou, dice), each float64 (N,).
    If both masks are empty for a sample, both scores = empty_value. No NaNs.
    """
    p = pred.flatten(1).bool()
    t = target.flatten(1).bool()
    inter = (p & t).sum(1).double()
    ps, ts = p.sum(1).double(), t.sum(1).double()
    union = ps + ts - inter
    fill = torch.full_like(inter, empty_value)
    iou = torch.where(union > 0, inter / union.clamp_min(1), fill)
    dice = torch.where(ps + ts > 0, 2 * inter / (ps + ts).clamp_min(1), fill)
    return iou, dice
'''),
    code(r'''
# tests
pred = torch.zeros(4, 4, 4, dtype=torch.bool); tgt = torch.zeros(4, 4, 4, dtype=torch.bool)
pred[0, :2, :2] = True; tgt[0, :2, :3] = True          # inter 4, union 6
pred[1, 0, 0] = True                                   # target empty -> 0
# sample 2: both empty -> empty_value
pred[3] = True; tgt[3] = True                          # identical -> 1
iou, dice = iou_dice(pred, tgt)
assert close(iou, torch.tensor([4 / 6, 0.0, 1.0, 1.0], dtype=torch.float64))
assert close(dice, torch.tensor([8 / 10, 0.0, 1.0, 1.0], dtype=torch.float64))
assert close(dice, 2 * iou / (1 + iou))
iou0, dice0 = iou_dice(pred, tgt, empty_value=0.0)
assert iou0[2] == 0 and dice0[2] == 0 and not np.isnan(np.asarray(iou0, dtype=float)).any()
print("✅ iou_dice")
'''),

    # ------------------------------------------------------------------ 13
    md(r'''
## 13. Connecting to world models: temporal consistency metric

One of the most common failure modes of generated video is **flicker / temporal inconsistency**. A simple, interpretable metric (similar to the warping error in the video style transfer / video-to-video literature):

$$
E_{warp} = \frac{\sum_p M(p)\,\big\|I_t(p) - \text{warp}(I_{t+1}, f_{t\to t+1})(p)\big\|_1}{\sum_p M(p)}
$$

- $f_{t\to t+1}$ is typically estimated with a flow network such as RAFT on **real video / generated video**.
- **Notation**: $I_t, I_{t+1}\in\mathbb R^{C\times H\times W}$, $p$ ranges over the pixels of frame $t$, $\|\cdot\|_1$ is averaged over channels in the implementation, and $M(p)\in\{0,1\}$.
- **Assumption**: brightness constancy, i.e. a visible scene point keeps its color between frames. Under this assumption, and with the true flow, every term with $M(p)=1$ is 0 up to interpolation error. Lighting changes and specular highlights violate it, so $E_{warp}$ is a proxy, not a pure flicker measure.
- mask $M$ = (the sampling point $p+f(p)$ falls inside the frame) ∧ (not occluded, from the forward-backward check of §4). Without a mask, out-of-frame and occluded pixels compare $I_t(p)$ with an unrelated value (or with the zero padding), and those errors dominate the average.
- Take the mean over channels and then mask; clamp the denominator with `clamp_min(1)` to avoid division by 0 when everything is masked out.
- In a world model it can also be used as an **auxiliary loss** (making the generated frame consistent with the flow-warped previous frame), or as a metric for evaluating the stability of interactive rollouts (together with FVD).

> 🗣️ **How to say it in the interview**
> "To measure temporal consistency I'd warp frame t+1 back to frame t using the estimated flow, then take an L1 error only over pixels that are both in-bounds and not occluded according to the forward-backward check. I normalize by the number of valid pixels, clamped to at least one, so an all-masked frame doesn't produce a NaN. As a sanity check, a pure integer translation with the correct flow should give exactly zero error, and a wrong flow — zero or with the sign flipped — should give a clearly non-zero one."
'''),
    ex(r'''
def temporal_consistency_error(frame_t, frame_t1, flow, occ=None):
    """Masked L1 warping error between frame t and frame t+1 warped back to t.
    frame_t, frame_t1: (N, C, H, W); flow: (N, 2, H, W) flow t -> t+1 in pixels (x then y);
    occ: optional (N, 1, H, W) bool, True = occluded (excluded).
    Valid pixels: p + flow(p) inside [0, W-1] x [0, H-1] and not occluded.
    Per pixel error = mean over channels of |frame_t - warp(frame_t1, flow)|.
    Returns (N,) = sum(err * valid) / max(sum(valid), 1).
    """
    # TODO
    raise NotImplementedError
''', r'''
def temporal_consistency_error(frame_t, frame_t1, flow, occ=None):
    """Masked L1 warping error between frame t and frame t+1 warped back to t.
    frame_t, frame_t1: (N, C, H, W); flow: (N, 2, H, W) flow t -> t+1 in pixels (x then y);
    occ: optional (N, 1, H, W) bool, True = occluded (excluded).
    Valid pixels: p + flow(p) inside [0, W-1] x [0, H-1] and not occluded.
    Per pixel error = mean over channels of |frame_t - warp(frame_t1, flow)|.
    Returns (N,) = sum(err * valid) / max(sum(valid), 1).
    """
    N, C, H, W = frame_t.shape
    warped = warp(frame_t1, flow)
    ys, xs = torch.meshgrid(torch.arange(H, dtype=flow.dtype), torch.arange(W, dtype=flow.dtype), indexing="ij")
    tx = xs + flow[:, 0]                                       # (N, H, W)
    ty = ys + flow[:, 1]
    valid = ((tx >= 0) & (tx <= W - 1) & (ty >= 0) & (ty <= H - 1))[:, None]   # (N, 1, H, W)
    if occ is not None:
        valid = valid & ~occ
    err = (frame_t - warped).abs().mean(1, keepdim=True)       # (N, 1, H, W)
    v = valid.to(err.dtype)
    return (err * v).flatten(1).sum(1) / v.flatten(1).sum(1).clamp_min(1)
'''),
    code(r'''
# tests: frame t+1 = frame t translated by (+3, +1) pixels (content moves right/down)
N, C, H, W = 2, 3, 16, 20
f_t = gaussian_blur(torch.rand(N, C, H, W, dtype=torch.float64), 1.0)       # smooth-ish content
dx, dy = 3, 1
f_t1 = torch.roll(f_t, shifts=(dy, dx), dims=(-2, -1))
flow = torch.zeros(N, 2, H, W, dtype=torch.float64); flow[:, 0], flow[:, 1] = dx, dy
e_good = temporal_consistency_error(f_t, f_t1, flow)
e_zero = temporal_consistency_error(f_t, f_t1, torch.zeros_like(flow))
e_flip = temporal_consistency_error(f_t, f_t1, -flow)
print("warp error: correct flow", e_good.tolist(), "| zero flow", [round(v, 4) for v in e_zero.tolist()],
      "| negated flow", [round(v, 4) for v in e_flip.tolist()])
assert e_good.shape == (N,) and e_good.abs().max() < 1e-12
assert (e_zero > 1e-3).all() and (e_flip > 1e-3).all()          # wrong flow (or wrong sign) -> clearly non-zero
# occlusion mask from the forward-backward check, and the all-masked edge case
occ = fb_occlusion_mask(flow, -flow)
assert torch.isfinite(temporal_consistency_error(f_t, f_t1, flow, occ)).all()
all_occ = torch.ones(N, 1, H, W, dtype=torch.bool)
assert (temporal_consistency_error(f_t, f_t1, flow, all_occ) == 0).all()     # no NaN when nothing is valid
print("✅ temporal_consistency_error")
'''),

    # ------------------------------------------------------------------ pitfalls
    md(r'''
## Common pitfalls (checklist)

1. **`align_corners`**: `grid_sample` / `affine_grid` / `interpolate` must match training; the default is `False`. Flow code often uses the `True` normalization $2x/(W-1)-1$. If you normalize with `True` but sample with `False`, pixel $i$ is read at $\frac{iS}{S-1}-\frac12$: an error that runs from $-\tfrac12$ px at the first pixel to $+\tfrac12$ px at the last (a slight scaling about the center). The error accumulates into noticeable drift in multi-scale / multi-step warping.
2. **(x, y) vs (row, col)**: `grid[..., 0]` is x (column, width), while tensor indexing is `img[..., y, x]`; flow channel 0 is x. Testing only with square images hides this bug → **test with `H != W`**.
3. **Half-pixel offset**: the `(i + 0.5) * scale - 0.5` of resize; the `-0.5` of ROI Align `aligned=True`; box pixel-edge vs pixel-index coordinates (does flip use `w - x` or `w - 1 - x`).
4. **Backward vs forward mapping**: `affine_grid` / `warp` describe "where each output pixel samples from", so translating the content by `+dx` requires $t_x$ to be **negative**. Getting the flow direction wrong ($t\to t+1$ vs $t+1\to t$) makes the error larger instead of raising an error.
5. **uint8**: addition/subtraction wraps around (`200 + 100 = 44`); `bincount` / indexing needs `long`; `mean()` does not support integer types; do `.float() / 255` first.
6. **RGB vs BGR**: OpenCV defaults to BGR; ImageNet mean/std are in RGB order and [0,1] scale.
7. **NCHW vs NHWC**: PyTorch conv wants NCHW, while PIL / numpy / TF are NHWC; the shape of the normalize mean must align with the channel dimension (`(1,C,1,1)` vs `(C,)`) -- a mistake can **broadcast silently**.
8. **Zero padding darkens the border**: both `grid_sample(padding_mode='zeros')` and the zero padding of `conv` darken the edges; use `reflect` for blur, and `border` or an explicit valid mask for warp.
9. **Numerics**: the gradient of `sqrt` at 0 is inf (add eps to gradient magnitudes); PSNR with MSE=0; empty masks in IoU/Dice; SSIM's $C_1, C_2$.
10. **Floor for integer coordinates**: use `floor` for negative coordinates rather than `int()` / `.long()` (the latter truncates toward 0, so -0.5 becomes 0!).

## Interview follow-up Q&A

**Q1. What is the fundamental difference between `align_corners=True` and `False`? Why did PyTorch change the default to False?**
<details><summary>Answer</summary>

True maps ±1 to the **centers** of the corner pixels; False maps them to the **outer edges** of the corner pixels, treating pixels as unit squares.

- **False is resolution-independent.** It gives $x = 2t-1$, where $t$ is the fraction of the image extent (§1), so the same grid points to the same physical location on feature maps of different resolutions.
- **False is consistent with pooling.** A 2× bilinear downsample under False is exactly `avg_pool2d(2)` (§5).
- **True breaks the pixel geometry.** It stretches the sampling lattice: a 2× upsample of $S$ pixels places the output centers at spacing $\frac{S-1}{2S-1}$ input pixels instead of $\tfrac12$, so the output does not correspond to splitting each pixel into 2×2. These half-pixel-scale errors accumulate across the levels of a pyramid.

`F.interpolate` defaults to False. `grid_sample` / `affine_grid` have defaulted to False since PyTorch 1.3.0 (before that they behaved like True), and they still warn when the argument is left unspecified.
</details>

**Q2. Why is backward warping usually used rather than forward warping?**
<details><summary>Answer</summary>

Backward: each output pixel samples the source image once → the output is dense, has no holes, and is differentiable w.r.t. both the image and the flow (bilinear). Forward (splatting): source pixels are "pushed" to target positions, several pixels may land on the same point (needing a z-buffer or softmax splatting to decide which is visible), and holes are left behind. The cost is that backward warping needs the flow in the **target-frame-to-source-frame** direction.
</details>

**Q3. What does the gradient of `grid_sample` w.r.t. the grid look like? What are the issues?**
<details><summary>Answer</summary>

Bilinear interpolation is piecewise bilinear in the coordinates (§2), so its derivative is a local finite difference:

$$\partial I/\partial x = (1-\beta)(I[y_0,x_1] - I[y_0,x_0]) + \beta\,(I[y_1,x_1] - I[y_1,x_0]),$$

where $\beta = y - y_0$ is the fractional part of $y$.

Issues:

1. **Tiny receptive field.** The gradient depends only on the 2×2 neighborhood. If the true match is several pixels away, the local differences carry no information about it, so the signal is weak or misleading for large displacements. Flow networks use coarse-to-fine / multi-scale schemes and smooth (blurred) inputs for this reason.
2. **Kinks.** The derivative jumps across integer coordinates (left and right derivatives differ), so the function is not differentiable there; autograd returns one side.
3. **Borders.** In zero-padding regions the gradient is 0, or it points toward the artificial 0-valued border.
</details>

**Q4. What does ROI Align improve over ROI Pooling? What does `aligned=True` further fix?**
<details><summary>Answer</summary>

ROI Pooling has two **quantizations** (box coordinates rounded to feature cells, bin boundaries rounded again), which misalign the features with the original image region, hurt small objects and mask prediction badly, and make the gradient discontinuous w.r.t. the box coordinates. ROI Align uses continuous coordinates + bilinear sampling + averaging, with no rounding at all. `aligned=True` further subtracts the half-pixel offset of 0.5 so that the pixel-center convention is consistent (the original Mask R-CNN implementation has a half-pixel bias); it also no longer clamps the roi width/height to ≥1.
</details>

**Q5. Why antialias when downsampling an image? How is it done?**
<details><summary>Answer</summary>

Sampling theorem: after downsampling by $s$, the Nyquist frequency drops from $\tfrac12$ to $\tfrac1{2s}$ cycles per input pixel. Frequencies above it fold into lower ones (moiré, jaggies) and cannot be separated afterwards.

Bilinear uses only 2 taps per axis, a filter whose width does not grow with $s$. For $s>2$ it skips input pixels entirely and barely attenuates high frequencies (§5).

Fix: first apply a low-pass filter whose width is proportional to $s$, then sample:

- an area / box filter of width $s$;
- a Gaussian with $\sigma \approx s/2$ (a common heuristic, not an exact rule);
- `F.interpolate(..., antialias=True)`, which uses a triangle filter whose support is stretched by $s$ (consistent with PIL).

The resize implementation must be the same in training and evaluation, because different filters give measurably different images and scores (the clean-FID discussion).
</details>

**Q6. When does separable convolution hold? What is the complexity?**
<details><summary>Answer</summary>

Exactly when the 2D kernel is a rank-1 matrix, $G = u v^\top$. Then $\sum_{a,b}u_a v_b I[y+a,x+b] = \sum_a u_a\big(\sum_b v_b I[y+a,x+b]\big)$: first filter with $v$ along W, then with $u$ along H (§7).

- Gaussian, box and Sobel kernels are rank 1. A Laplacian kernel or a disc kernel is not.
- The per-pixel cost goes from $K^2$ to $2K$ multiply-adds.
- A general kernel has an SVD $G = \sum_{j=1}^{\rho}\sigma_j u_j v_j^\top$, where $\rho$ is the rank. That is $\rho$ separable passes at cost $2\rho K$. Keeping the top terms gives the best low-rank approximation in Frobenius norm (Eckart–Young).
</details>

**Q7. How do you get an occlusion mask from forward/backward flow? What alternatives are there?**
<details><summary>Answer</summary>

Forward-backward consistency: $|f_{fw}(p) + f_{bw}(p + f_{fw}(p))|^2 > \alpha_1(|f_{fw}|^2 + |\tilde f_{bw}|^2) + \alpha_2$ is treated as occlusion (allowing larger error for large displacements). Alternatives: a range map / forward-splatting count (if a pixel in the target frame is not "hit" by any source pixel, it is a disocclusion); or have the network directly predict visibility / confidence. Out-of-bounds can be determined directly from the range of the sampling coordinates.
</details>

**Q8. What are the limitations of PSNR and SSIM? What do you use to evaluate generated video?**
<details><summary>Answer</summary>

PSNR only looks at per-pixel MSE, is extremely sensitive to slight shifts/blur, and is inconsistent with perception; SSIM models local luminance/contrast/structure, which is better but is still a pixel-aligned full-reference metric. For generative models (diverse outputs that need not align pixel by pixel with the GT), use distributional metrics: FID (frame level), **FVD** (video features based on I3D), LPIPS (perceptual distance), plus temporal-consistency metrics (flow-warp error) and human eval. For world models you also look at action-conditioned controllability / long-horizon rollout drift.
</details>

**Q9. Why is `Conv2d(k=p, s=p)` equal to patchify + Linear? When is it not equivalent?**
<details><summary>Answer</summary>

When stride = kernel the windows do not overlap and exactly tile the image, so each output position is a linear map of one patch with weights shared across all patches -- exactly "patchify + the same Linear". Cases where it is not equivalent: H/W not divisible by p (conv drops the edges, while the patchify reshape raises an error), padding / dilation, or a patch flattening order that does not match the weight layout (e.g. with `(ph, pw, c)` order the weights must be permuted accordingly).
</details>

**Q10. How do you do per-sample RandomResizedCrop + rotation on a batch on the GPU?**
<details><summary>Answer</summary>

Build an affine matrix $\theta_n$ for each sample (scale, translation, rotation; for non-square images remember to multiply in the aspect ratio), generate a grid of the **output size** with `F.affine_grid(theta, size=(N, C, h, w))`, then finish with a single `F.grid_sample`. For boxes, transform the four corners with the inverse of the same affine matrix and take the min/max; for masks, sample with `mode='nearest'`. When the downsampling factor is large, blur first to prevent aliasing.
</details>
'''),
]
