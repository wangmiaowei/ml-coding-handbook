from build import md, code, ex

CELLS = [
    md(r'''
# 17 · Image Rotation and Geometric Transforms (a deep dive into a frequently asked vision question)

> A frequently asked vision question: **"Use PyTorch to rotate an image by N degrees."**
> A common version: rotate by an arbitrary angle using **inverse mapping** + **nearest-neighbor** sampling; the output canvas is enlarged to fit the whole image:
> $W' = \lceil W|\cos\theta| + H|\sin\theta| \rceil,\quad H' = \lceil W|\sin\theta| + H|\cos\theta| \rceil$, and pixels outside the source image are filled with 0.

This question looks simple, but over 50 minutes the interviewer can keep following up: coordinate conventions → interpolation → canvas size → batching → differentiability → bbox / keypoints → general affine / homography → video. This notebook advances through **live-interview** stages, then extends to general geometric transforms and camera-motion augmentation for video models.

**Learning goals**
1. State all the **clarifying questions** within 30 seconds, and write the conventions into the docstring (degrees, CCW-on-screen, center = $((W-1)/2, (H-1)/2)$, y axis pointing down).
2. Explain and demonstrate why **inverse mapping** is necessary (forward mapping leaves holes / collisions).
3. Implement nearest / bilinear rotation without loops, and **match element-wise** against `torch.rot90`, `F.grid_sample`, and torchvision `TF.rotate`.
4. Handle the expanded canvas and a different angle for each sample in a batch correctly (the **aspect ratio** pitfall of `F.affine_grid`).
5. Follow-ups: differentiability w.r.t. the angle (recover an unknown angle by gradient descent), synchronized keypoint / bbox transforms, uint8 input.
6. Generalization: composing 3×3 homogeneous affines, shear, homography (DLT), resize and antialiasing, Paeth three-shear rotation.
7. Video: fold T into the batch, apply a per-frame camera-motion trajectory to a clip, and run a consistency check.

**Estimated time**: 2.5 – 3 hours. Do the core-question part (Sections 1 – 7) once with a strict 50-minute timer.

**Conventions (uniform across the whole notebook)**
- Pixel $(row, col) = (y, x)$, pixel centers are at integer coordinates; x points right, **y points down**.
- Rotation center $c = \left(\frac{W-1}{2}, \frac{H-1}{2}\right)$ (pixel-center coordinates), which is also torchvision's center.
- `angle_deg > 0` means **counter-clockwise on screen (CCW-on-screen)**, consistent with `torch.rot90(img, k=1, dims=(-2, -1))` and torchvision `TF.rotate` (verified below).

**Notation (used in every formula below)**
- $H, W$: source height and width in pixels; $H', W'$: output canvas size (equal to $H, W$ unless the canvas is expanded).
- $p=(x,y)^\top\in\mathbb R^2$: a **column vector** of continuous pixel coordinates in the source; $p'=(x',y')^\top$ in the output. A pixel with tensor index `[i, j]` has centre $(x, y) = (j, i)$.
- $c=(c_x,c_y)=\big(\tfrac{W-1}{2},\tfrac{H-1}{2}\big)$, $c'=\big(\tfrac{W'-1}{2},\tfrac{H'-1}{2}\big)$: source and output centres.
- $\theta$ = `angle_deg` $\cdot\,\pi/180$ (radians); we abbreviate $\cos\theta, \sin\theta$ as $\cos,\sin$ (or $c_\theta, s_\theta$) inside matrices.
- $M_\theta\in\mathbb R^{2\times 2}$: the **forward** map (source offset → output offset); the image is produced with its inverse $M_\theta^{-1}$ (Section 0).
- Homogeneous matrices ($3\times3$) act on $\tilde p=(x,y,1)^\top$ from the left; "$A$ then $B$" is the product $BA$.
'''),
    code(r'''
from PIL import Image  # imported before torch on purpose: on some Windows setups importing torch first breaks torchvision's PIL import
import math
import time
import warnings
import torch
import torch.nn.functional as F

try:
    import torchvision
    import torchvision.transforms.functional as TF
    from torchvision.transforms import InterpolationMode
    HAS_TV = True
    _tv_ver = torchvision.__version__
except Exception as e:  # the notebook must still pass without torchvision
    HAS_TV = False
    _tv_ver = "unavailable (" + type(e).__name__ + ")"

torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False, linewidth=120)
print("torch", torch.__version__, "| torchvision", _tv_ver, "| HAS_TV =", HAS_TV)


def make_test_image(H=24, W=32, dtype=torch.float64):
    """(3, H, W) asymmetric test image: ch0 = letter 'F' mask, ch1 = x-gradient, ch2 = y-gradient.
    An 'F' looks different under every rotation / flip, so sign mistakes are visible."""
    img = torch.zeros(3, H, W, dtype=dtype)
    r0, r1 = int(0.15 * H), int(0.85 * H)
    c0, c1 = int(0.25 * W), int(0.38 * W)
    img[0, r0:r1, c0:c1] = 1.0                                  # vertical stem
    img[0, r0:r0 + max(2, H // 8), c0:int(0.75 * W)] = 1.0      # top bar
    img[0, H // 2 - 1:H // 2 + 1, c0:int(0.62 * W)] = 1.0       # middle bar (shorter)
    img[1] = torch.linspace(0, 1, W, dtype=dtype)[None, :].expand(H, W)
    img[2] = torch.linspace(0, 1, H, dtype=dtype)[:, None].expand(H, W)
    return img


def smooth_image(H=32, W=32, dtype=torch.float64):
    """(1, H, W) smooth, asymmetric image (sum of anisotropic Gaussians) - good for gradient-based fitting."""
    ys, xs = torch.meshgrid(torch.arange(H, dtype=dtype), torch.arange(W, dtype=dtype), indexing="ij")
    out = torch.zeros(H, W, dtype=dtype)
    for (cx, cy, sx, sy, a) in [(0.30, 0.35, 3.0, 5.0, 1.0), (0.68, 0.30, 4.0, 2.5, 0.8), (0.55, 0.72, 3.5, 3.5, 0.6)]:
        out += a * torch.exp(-((xs - cx * (W - 1)) ** 2) / (2 * sx ** 2) - ((ys - cy * (H - 1)) ** 2) / (2 * sy ** 2))
    return out[None]


def show(t2d, thr=0.5):
    """Tiny ASCII viewer for a (H, W) mask-like tensor."""
    for row in t2d:
        print("".join("#" if v > thr else "." for v in row.tolist()))


IMG = make_test_image(12, 10)
show(IMG[0])
'''),

    # ------------------------------------------------------------------ 0
    md(r'''
## 0. Clarifying questions (ask before writing code)

When the interviewer says "rotate an image by N degrees", **spend 1–2 minutes asking about / stating the conventions first**, and write them into the docstring:

| Question | My default choice (say it out loud) |
|---|---|
| Angle unit: degrees or radians? | degrees as input, `math.radians` internally. `torch.cos` takes radians! |
| Positive direction: CCW or CW? | **CCW-on-screen** (consistent with `torch.rot90(k=1)`, torchvision, PIL) |
| Rotate about where? | The image center $c=((W-1)/2,(H-1)/2)$ (pixel-center coordinates; not $W/2$!) |
| Canvas: keep $H\times W$ (crop corners) or expand? | Keep for Stage 1/2; expand for Stage 3: $W'=\lceil W|\cos|+H|\sin|\rceil$ |
| Interpolation: nearest / bilinear / bicubic? | nearest (required by the problem) → bilinear (follow-up) |
| What to fill for pixels outside the source? | `fill=0` (configurable) |
| Input layout? | `(H,W)`, `(C,H,W)`, `(B,C,H,W)`; write `(C,H,W)` first, and use reshape to support arbitrary leading dims |
| dtype? | compute in float internally; uint8 input → float → round → clamp → uint8 |
| Coordinate system? | **y axis points down**: the CCW matrix from math class looks CW on screen! The sign of $\sin$ must be flipped |

### The sign flip caused by the downward y axis

In math coordinates (y up), a CCW rotation by $\theta$ is $R_\theta=\begin{bmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{bmatrix}$. Derivation of the on-screen version, step by step:

1. A point with image offset $(d_x, d_y)$ (y down) has math offset $(d_x, -d_y)$ (y up). Write this change of frame as $S=\text{diag}(1,-1)$; note $S^{-1}=S$.
2. To rotate CCW **as seen on screen**: convert to the math frame, apply $R_\theta$, convert back: $M_\theta = S R_\theta S$.
3. Multiply out: $S R_\theta S = \begin{bmatrix}1&0\\0&-1\end{bmatrix}\begin{bmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{bmatrix}\begin{bmatrix}1&0\\0&-1\end{bmatrix} = \begin{bmatrix}\cos\theta&\sin\theta\\ -\sin\theta&\cos\theta\end{bmatrix}$ (conjugating by a reflection negates the off-diagonal entries, i.e. it turns $R_\theta$ into $R_{-\theta}$).

Rotation about the centre: move the centre to the origin, rotate, move to the output centre:

$$
\begin{bmatrix}x'-c'_x\\ y'-c'_y\end{bmatrix} = \underbrace{\begin{bmatrix}\cos\theta&\sin\theta\\ -\sin\theta&\cos\theta\end{bmatrix}}_{M_\theta\ (\text{forward})}\begin{bmatrix}x-c_x\\ y-c_y\end{bmatrix}
$$

Check: for $\theta=90^\circ$, the point to the right of the center $(d_x,d_y)=(1,0)\mapsto(\cos 90^\circ, -\sin 90^\circ) = (0,-1)$, i.e. it moves to **above** the center (smaller $y$ = higher on screen); counter-clockwise on screen, correct.

### Inverse mapping (derivation)

Each output pixel $p'$ goes to the source image to **look up** where it came from. Solve the forward equation $p'-c' = M_\theta(p-c)$ for $p$:

1. $M_\theta$ is orthogonal: $M_\theta^\top M_\theta = \begin{bmatrix}\cos^2+\sin^2 & \cos\sin-\sin\cos\\ \sin\cos-\cos\sin & \sin^2+\cos^2\end{bmatrix}=I$, hence $M_\theta^{-1}=M_\theta^\top = M_{-\theta}$ (rotating back by $-\theta$).
2. Left-multiply by $M_\theta^{-1}$: $p - c = M_\theta^\top (p'-c')$, i.e. $p = c + M_\theta^\top(p'-c')$. The inverse of "rotate about $c$, land at $c'$" is "rotate by $-\theta$ about $c'$, land at $c$": the roles of the two centres swap, and the angle flips sign.
3. In components, with $d'_x = x'-c'_x$, $d'_y = y'-c'_y$:

$$
x = c_x + \cos\theta\,d'_x - \sin\theta\,d'_y,\qquad y = c_y + \sin\theta\,d'_x + \cos\theta\,d'_y.
$$

Then sample at $(x, y)$ (nearest: `round`; bilinear: weighted sum of 4 neighbors). If $(x,y)$ falls outside $[0,W-1]\times[0,H-1]$ → `fill`.

Worked example ($\theta=90^\circ$, $9\times 9$ image, $c=c'=(4,4)$): output pixel $p'=(4,2)$ (two rows above the centre) has $d'=(0,-2)$, so $x = 4 + 0 - 1\cdot(-2) = 6$, $y = 4 + 0 + 0 = 4$: it is filled from the pixel two columns to the **right** of the centre, which is what a CCW quarter turn must do. The cell below checks these identities numerically.

> 🗣️ **How to say it in the interview**
> "Before I code, a few conventions. I'll take the angle in degrees, positive means counter-clockwise as seen on screen, rotating about the image center at (W-1)/2, (H-1)/2 in pixel-center coordinates. Since the image y-axis points down, the on-screen counter-clockwise matrix has the sine signs flipped relative to the textbook one. I'll keep the canvas size first, fill with zeros, and use inverse mapping: for every output pixel I compute where it came from in the source and sample there — that guarantees no holes. Input is C by H by W float; I'll handle uint8 and batches afterwards."
'''),
    code(r'''
# worked check of Section 0: the y-down conjugation, orthogonality, and the inverse map about the centre
t = math.radians(30.0)
R_math = torch.tensor([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]], dtype=torch.float64)  # CCW, y up
S = torch.diag(torch.tensor([1.0, -1.0], dtype=torch.float64))                                         # y-down <-> y-up
M = S @ R_math @ S                                                                                    # CCW on screen
assert torch.allclose(M, torch.tensor([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]], dtype=torch.float64))
assert torch.allclose(M.T @ M, torch.eye(2, dtype=torch.float64))                # orthogonal -> inverse = transpose
c_src, c_out = torch.tensor([4.5, 3.0], dtype=torch.float64), torch.tensor([7.0, 6.5], dtype=torch.float64)
p = torch.tensor([1.0, 5.0], dtype=torch.float64)
p_out = c_out + M @ (p - c_src)                                                  # forward: source -> output
assert torch.allclose(c_src + M.T @ (p_out - c_out), p)                          # inverse recovers the source point
print("M_30 (CCW on screen) =\n", M)
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. Why inverse mapping: forward mapping leaves holes

The most intuitive approach is **forward mapping**: iterate over source pixels, compute where each one is rotated to, `round`, and write it there. The problems:

Write the forward-mapping rule as $\phi(p) = \text{round}\big(c' + M_\theta(p-c)\big)$, a map from source pixels $\mathbb Z^2$ to output pixels $\mathbb Z^2$.

1. **Counting.** Restrict to a large disc of radius $\rho$ around the centre. It contains about $\pi\rho^2$ source pixels, and (because a rotation preserves area) their images land in a disc that also contains about $\pi\rho^2$ output pixels. So $\phi$ hits every output pixel (surjective) only if it is also (nearly) injective: **every collision forces a hole somewhere else**.
2. **Collisions happen.** The rotated points $M_\theta(p-c)$ form a rotated copy of the lattice, which is not aligned with the output lattice. Their rounding residuals (offset from the nearest integer point) are spread over the whole cell $[-\tfrac12,\tfrac12)^2$, so some output cells receive two rotated points and, by step 1, some receive none. Hence **holes** (never written) and **collisions** (written twice).
3. **Exceptions.** At multiples of $90^\circ$, $M_\theta$ has entries in $\{0,\pm1\}$ and maps the lattice onto itself, so $\phi$ is a permutation (square image): no holes.
4. **Size of the effect** (measured on a $101\times101$ disc, a heuristic not a theorem): about 2% of the pixels are holes at $10^\circ$, 8% at $20^\circ$, 13% at $30^\circ$, and the maximum, about 17%, at $45^\circ$, symmetric about $45^\circ$.
5. **Nondeterminism.** The write order decides who wins a collision; with a parallel scatter on the GPU that order is not fixed.

Inverse mapping evaluates exactly one source location per output pixel: the output is dense by construction (no holes), deterministic, a pure gather (easy to vectorize), and differentiable when the sampler is bilinear.
'''),
    ex(r'''
def inverse_rotation_coords(H, W, angle_deg, out_h=None, out_w=None, dtype=torch.float64):
    """Source coordinates for every OUTPUT pixel of a rotation about the image center.

    Output canvas is (out_h, out_w) (defaults to (H, W)); its center is ((out_w-1)/2, (out_h-1)/2).
    Source center is ((W-1)/2, (H-1)/2). Positive angle = counter-clockwise ON SCREEN (y axis points down).
    angle_deg may be a python float or a 0-d tensor (keep it differentiable: use torch.cos/torch.sin).

    Returns (src_x, src_y), each (out_h, out_w) of `dtype`:
        src_x = cx + cos*dx' - sin*dy'
        src_y = cy + sin*dx' + cos*dy'      with dx' = x' - cx', dy' = y' - cy'
    """
    # TODO
    raise NotImplementedError


def forward_rotate_nearest(img, angle_deg):
    """FORWARD mapping (the wrong way, for the demo). img: (C, H, W).
    Every source pixel (x, y) is pushed to round(c + M @ ((x, y) - c)) with M = [[cos, sin], [-sin, cos]]
    and written there (out-of-canvas destinations dropped).
    Returns (out (C, H, W) zero-initialised, written (H, W) bool mask of destinations that received a value)."""
    # TODO
    raise NotImplementedError
''', r'''
def inverse_rotation_coords(H, W, angle_deg, out_h=None, out_w=None, dtype=torch.float64):
    """Source coordinates for every OUTPUT pixel of a rotation about the image center.

    Output canvas is (out_h, out_w) (defaults to (H, W)); its center is ((out_w-1)/2, (out_h-1)/2).
    Source center is ((W-1)/2, (H-1)/2). Positive angle = counter-clockwise ON SCREEN (y axis points down).
    angle_deg may be a python float or a 0-d tensor (keep it differentiable: use torch.cos/torch.sin).

    Returns (src_x, src_y), each (out_h, out_w) of `dtype`:
        src_x = cx + cos*dx' - sin*dy'
        src_y = cy + sin*dx' + cos*dy'      with dx' = x' - cx', dy' = y' - cy'
    """
    out_h = H if out_h is None else out_h
    out_w = W if out_w is None else out_w
    theta = torch.as_tensor(angle_deg, dtype=dtype) * (math.pi / 180.0)   # degrees -> radians
    c, s = torch.cos(theta), torch.sin(theta)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    ocx, ocy = (out_w - 1) / 2.0, (out_h - 1) / 2.0
    dy, dx = torch.meshgrid(torch.arange(out_h, dtype=dtype) - ocy,
                            torch.arange(out_w, dtype=dtype) - ocx, indexing="ij")   # (out_h, out_w) each
    src_x = cx + c * dx - s * dy
    src_y = cy + s * dx + c * dy
    return src_x, src_y


def forward_rotate_nearest(img, angle_deg):
    """FORWARD mapping (the wrong way, for the demo). img: (C, H, W).
    Every source pixel (x, y) is pushed to round(c + M @ ((x, y) - c)) with M = [[cos, sin], [-sin, cos]]
    and written there (out-of-canvas destinations dropped).
    Returns (out (C, H, W) zero-initialised, written (H, W) bool mask of destinations that received a value)."""
    C, H, W = img.shape
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    cx, cy = (W - 1) / 2.0, (H - 1) / 2.0
    ys, xs = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(W, dtype=torch.float64), indexing="ij")
    dx, dy = xs - cx, ys - cy
    tx = (cx + c * dx + s * dy).round().long()
    ty = (cy - s * dx + c * dy).round().long()
    valid = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
    out = torch.zeros_like(img)
    written = torch.zeros(H, W, dtype=torch.bool)
    out[:, ty[valid], tx[valid]] = img[:, ys.long()[valid], xs.long()[valid]]   # collisions: last write wins
    written[ty[valid], tx[valid]] = True
    return out, written
'''),
    code(r'''
# tests: inverse coords + forward-mapping holes
H, W = 6, 8
sx, sy = inverse_rotation_coords(H, W, 0.0)
assert sx.shape == (H, W) and sy.shape == (H, W) and sx.dtype == torch.float64
assert is_close(sx, torch.arange(W, dtype=torch.float64).expand(H, W), atol=1e-9), "angle 0 must be identity"
assert is_close(sy, torch.arange(H, dtype=torch.float64)[:, None].expand(H, W), atol=1e-9)
# center maps to center for any angle (odd sizes: the center is a pixel)
sx, sy = inverse_rotation_coords(7, 9, 37.0)
assert abs(sx[3, 4].item() - 4.0) < 1e-12 and abs(sy[3, 4].item() - 3.0) < 1e-12
# 90 deg CCW on screen: output pixel ABOVE the center comes from the source pixel to the RIGHT of it
sx, sy = inverse_rotation_coords(9, 9, 90.0)
assert abs(sx[2, 4].item() - 6.0) < 1e-12 and abs(sy[2, 4].item() - 4.0) < 1e-12, "sign convention wrong"
# differentiable w.r.t. a tensor angle
a = torch.tensor(10.0, dtype=torch.float64, requires_grad=True)
sx, sy = inverse_rotation_coords(5, 5, a)
(sx.sum() + sy.sum()).backward()
assert a.grad is not None

# forward mapping demo: count holes inside a central disc (where every output pixel SHOULD get a value)
N = 33
img = make_test_image(N, N)
yy, xx = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
disc = ((xx - (N - 1) / 2) ** 2 + (yy - (N - 1) / 2) ** 2) <= (N / 2 - 3) ** 2
for ang in [0.0, 90.0, 30.0, 45.0]:
    out, written = forward_rotate_nearest(img, ang)
    holes = int((disc & ~written).sum())
    n_dst = int(written.sum())
    print(f"forward mapping {ang:5.1f} deg: holes in disc = {holes:3d}, distinct destinations = {n_dst} / {N*N} sources")
    if ang in (0.0, 90.0):
        assert holes == 0, "multiples of 90 deg are a permutation - no holes"
    else:
        assert holes > 0, "forward mapping at non-axis angles must leave holes"
print("✅ inverse_rotation_coords / forward_rotate_nearest")
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. Stage 1 — `rotate_nearest` (same-size canvas, no loops)

Steps (say them while you write):
1. `meshgrid` generates the output pixel coordinates → `inverse_rotation_coords` gives the source coordinates `(src_x, src_y)`, shape `(H, W)`.
2. nearest: `ix = src_x.round().long()`. **Not** `.floor()`. Why: the pixel nearest to a continuous coordinate $s$ is the one whose centre is closest, $\text{round}(s)$, with error $|\text{round}(s)-s|\le\tfrac12$ and mean error 0 if the fractional parts of $s$ are spread uniformly. `floor` has error $\lfloor s\rfloor - s\in(-1,0]$, mean $-\tfrac12$: every sampling position is biased half a pixel toward the top-left of the source, so the output content is displaced by half a pixel (and the maximum error doubles to almost 1 pixel).
3. `valid = (0 <= ix < W) & (0 <= iy < H)`; `clamp` first and then index (to avoid going out of bounds), then use `masked_fill(~valid, fill)`.
4. Advanced indexing: `img[:, iy, ix]` → `(C, H, W)`. The two `(H, W)` long indices broadcast together; it is **not** a Cartesian product.

`torch.round` is **round-half-to-even** (banker's rounding): 0.5 → 0, 1.5 → 2. At angles like 45° with even sizes you occasionally hit coordinates that are exactly .5, which may differ by one pixel from other implementations; worth mentioning in the interview.

### Direction of `torch.rot90` (verified)
`torch.rot90(img, k=1, dims=(-2, -1))` = **CCW 90° on screen**: `out[i, j] = img[j, W-1-i]` (the top-right corner goes to the top-left). With the convention above, `rotate_nearest(img, 90*k)` and `torch.rot90(img, k, dims=(-2,-1))` are element-wise equal for square images of **both odd and even** sizes. Proof for $k=1$ on an $N\times N$ image ($c=c'=(\tfrac{N-1}{2},\tfrac{N-1}{2})$, $\cos=0$, $\sin=1$): the inverse map gives

$$
x = c_x - (y' - c_y) = (N-1) - y',\qquad y = c_y + (x' - c_x) = x',
$$

so `out[y', x'] = img[x', N-1-y']`, which is exactly the `rot90` formula with $(i,j)=(y',x')$. The centre cancels ($2c_x = N-1$ is an integer even when $c_x$ is a half-integer), so the source coordinates are integers and `round` is exact up to the $\cos 90^\circ\approx6\times10^{-17}$ noise. `k=-1` corresponds to CW, i.e. `angle=-90`.
'''),
    ex(r'''
def sample_nearest(img, src_x, src_y, fill=0.0):
    """img: (N, H, W). src_x, src_y: (h, w) float pixel-center coords into img.
    Returns (N, h, w): img[:, round(src_y), round(src_x)], or `fill` where the rounded index is out of bounds."""
    # TODO
    raise NotImplementedError


def rotate_nearest(img, angle_deg, fill=0.0):
    """Rotate about the image center, same canvas, nearest-neighbour, inverse mapping. No python loops over pixels.
    img: (..., H, W) float, e.g. (H, W), (C, H, W) or (B, C, H, W). Returns the same shape and dtype.
    Positive angle = counter-clockwise on screen; rotate_nearest(img, 90) == torch.rot90(img, 1, dims=(-2, -1))."""
    # TODO
    raise NotImplementedError
''', r'''
def sample_nearest(img, src_x, src_y, fill=0.0):
    """img: (N, H, W). src_x, src_y: (h, w) float pixel-center coords into img.
    Returns (N, h, w): img[:, round(src_y), round(src_x)], or `fill` where the rounded index is out of bounds."""
    N, H, W = img.shape
    ix = src_x.round().long()                    # round, NOT floor (floor = half-pixel shift)
    iy = src_y.round().long()
    valid = (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)          # (h, w)
    out = img[:, iy.clamp(0, H - 1), ix.clamp(0, W - 1)]          # (N, h, w) advanced indexing
    return out.masked_fill(~valid, fill)


def rotate_nearest(img, angle_deg, fill=0.0):
    """Rotate about the image center, same canvas, nearest-neighbour, inverse mapping. No python loops over pixels.
    img: (..., H, W) float, e.g. (H, W), (C, H, W) or (B, C, H, W). Returns the same shape and dtype.
    Positive angle = counter-clockwise on screen; rotate_nearest(img, 90) == torch.rot90(img, 1, dims=(-2, -1))."""
    *lead, H, W = img.shape
    flat = img.reshape(-1, H, W)
    src_x, src_y = inverse_rotation_coords(H, W, angle_deg)
    return sample_nearest(flat, src_x, src_y, fill).reshape(*lead, H, W)
'''),
    code(r'''
# tests: rotate_nearest
img = make_test_image(24, 32)
assert same_values(rotate_nearest(img, 0.0), img), "angle 0 must be identity"
assert same_values(rotate_nearest(img, 360.0), img), "angle 360 must be identity"
assert same_values(rotate_nearest(img, -360.0), img)
for N in [7, 8, 15, 16]:                                     # odd AND even square sizes
    sq = torch.rand(3, N, N, dtype=torch.float64)
    for k in [1, 2, 3]:
        assert same_values(rotate_nearest(sq, 90.0 * k), torch.rot90(sq, k, dims=(-2, -1))), (N, k)
        assert same_values(rotate_nearest(sq, -90.0 * k), torch.rot90(sq, -k, dims=(-2, -1))), (N, -k)
# layouts: (H, W) and (B, C, H, W) behave like (C, H, W)
assert same_values(rotate_nearest(img[0], 33.0), rotate_nearest(img, 33.0)[0])
b = torch.stack([img, img.flip(-1)])
assert same_values(rotate_nearest(b, 33.0)[1], rotate_nearest(img.flip(-1), 33.0))
# fill value appears in the corners (they come from outside the source)
r = rotate_nearest(img, 45.0, fill=-1.0)
assert (r[:, 0, 0] == -1).all() and (r[:, -1, -1] == -1).all()
# 180 on a non-square image is still exact (both flips)
assert same_values(rotate_nearest(img, 180.0), img.flip(-1).flip(-2))
# +theta then -theta: nearest is NOT invertible, but the interior of a piecewise-constant image mostly survives
N = 41
F_img = make_test_image(N, N)[:1]
back = rotate_nearest(rotate_nearest(F_img, 23.0), -23.0)
yy, xx = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
inner = ((xx - 20) ** 2 + (yy - 20) ** 2) <= 15 ** 2
agree = (back[0][inner] == F_img[0][inner]).double().mean().item()
print(f"+23 then -23 deg (nearest): {agree:.3f} of interior pixels unchanged")
assert agree > 0.9
assert not same_values(back, F_img), "nearest round-trip is lossy (expected)"
print("rotate_nearest(F, 90):"); show(rotate_nearest(make_test_image(12, 12)[0], 90.0))
print("✅ rotate_nearest")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. Stage 2 — `rotate_bilinear`

Source coordinates $(x, y)$; let $x_0=\lfloor x\rfloor,\ x_1=x_0+1,\ w_x=x-x_0$ (likewise for $y$):

$$
I(x,y) = (1-w_x)(1-w_y)I_{y_0x_0} + w_x(1-w_y)I_{y_0x_1} + (1-w_x)w_yI_{y_1x_0} + w_xw_yI_{y_1x_1}
$$

Here $I_{y_kx_k}$ is the pixel value at row $y_k$, column $x_k$, and $w_x, w_y\in[0,1)$. Properties, each with its one-line reason:

1. **Separable weighted average.** The four weights are products $a_i b_j$ with $(a_0,a_1)=(1-w_x,w_x)$ and $(b_0,b_1)=(1-w_y,w_y)$, so they are non-negative and sum to $(a_0+a_1)(b_0+b_1)=1\cdot1=1$. The result is a convex combination: it stays within $[\min,\max]$ of the four corners (no overshoot), and it equals "interpolate linearly along $x$ in both rows, then linearly along $y$" (the order does not matter).
2. **Exact on affine functions.** If $I_{yx}=\alpha x+\beta y+\gamma$, then $\sum a_ib_j(\alpha x_i+\beta y_j+\gamma) = \alpha(x_0+w_x)+\beta(y_0+w_y)+\gamma=\alpha x+\beta y+\gamma$, because $\sum_i a_i x_i = x_0 + w_x$. So rotating a linear ramp is exact (up to padding).
3. **Continuous.** When $x$ crosses an integer $n$ from below, $w_x\to1$ and only the column $x_1=n$ keeps weight; from above, $x_0=n$ with $w_x=0$: the same value. The jump of `floor` is invisible in the output.
4. **Piecewise-linear gradient.** Inside a cell, $\frac{\partial I}{\partial x} = (1-w_y)(I_{y_0x_1}-I_{y_0x_0}) + w_y(I_{y_1x_1}-I_{y_1x_0})$, a $w_y$-weighted finite difference; likewise for $y$. It is constant along $x$ within a cell and jumps at integer coordinates (a kink, where autograd returns the one-sided value). The gradient of `floor` is 0 almost everywhere, which is harmless: the coordinate dependence lives in $w_x, w_y$.
- **per-corner padding**: each corner is checked for out-of-bounds individually, and out-of-bounds corners use `fill`: the output is $\sum_{\text{in}} w_k I_k + \text{fill}\cdot\sum_{\text{out}} w_k$. With `fill=0` this is `grid_sample(padding_mode="zeros")`. So pixels near the border are "faded out" (their in-bounds weights sum to less than 1); this is the semantics of zero padding, not a bug.

### Aligning with `F.grid_sample(align_corners=True)`
The last dimension of the grid is **(x, y)**, normalized as $g_x = \frac{2x}{W-1}-1$ (align_corners=True: ±1 = the corner pixel centers). Build the grid from the same source coordinates; the two should be element-wise equal in float64 (1e-12).

### Conventions of torchvision `TF.rotate` (read from the source `_functional_tensor.rotate / _gen_affine_grid` and verified)
- Positive angle = CCW-on-screen; center = image center. Its base grid is `linspace(-W/2+0.5, W/2-0.5)` (i.e. $x-\frac{W-1}{2}$), then divided by $W/2$, and then `grid_sample(align_corners=False)` is used. $\frac{2i+1}{W}-1$ and the division by $W/2$ **cancel exactly**, so in pixel units the center is $((W-1)/2,(H-1)/2)$ with **no half-pixel offset**; our bilinear differs from it only by float32 rounding (~1e-6).
- `fill=None` (default): pure zero padding → consistent over the whole image.
- **`fill=0` is not equivalent to `fill=None`!** When fill is given, torchvision additionally samples an all-ones mask channel $m$, and the output $= I_{\text{zeros}}\cdot m + (1-m)\cdot\text{fill}$. Border pixels get multiplied by $m$ twice (double attenuation), so they agree only in the **interior**; differences at the border can reach 0.2+.
- Old versions / PIL backend: PIL uses pixel-corner coordinates with center $(W/2, H/2)$, which is equivalent to $((W-1)/2,(H-1)/2)$ in pixel-center coordinates.
'''),
    ex(r'''
def sample_bilinear(img, src_x, src_y, fill=0.0):
    """img: (N, H, W). src_x, src_y: (h, w) float pixel-center coords. Returns (N, h, w) in img.dtype.
    4-corner gather; each corner that is out of bounds contributes `fill` (fill=0 == grid_sample zeros padding).
    Must be differentiable w.r.t. src_x / src_y (gradient flows through the fractional weights)."""
    # TODO
    raise NotImplementedError


def rotate_bilinear(img, angle_deg, fill=0.0):
    """Same contract as rotate_nearest but bilinear. img: (..., H, W) float. angle_deg: float or 0-d tensor
    (output is differentiable w.r.t. a tensor angle)."""
    # TODO
    raise NotImplementedError
''', r'''
def sample_bilinear(img, src_x, src_y, fill=0.0):
    """img: (N, H, W). src_x, src_y: (h, w) float pixel-center coords. Returns (N, h, w) in img.dtype.
    4-corner gather; each corner that is out of bounds contributes `fill` (fill=0 == grid_sample zeros padding).
    Must be differentiable w.r.t. src_x / src_y (gradient flows through the fractional weights)."""
    N, H, W = img.shape
    x0f, y0f = torch.floor(src_x), torch.floor(src_y)
    wx1 = (src_x - x0f).to(img.dtype)            # differentiable part
    wy1 = (src_y - y0f).to(img.dtype)
    wx0, wy0 = 1 - wx1, 1 - wy1
    x0, y0 = x0f.long(), y0f.long()
    out = torch.zeros(N, *src_x.shape, dtype=img.dtype)
    for xi, wx in ((x0, wx0), (x0 + 1, wx1)):
        for yi, wy in ((y0, wy0), (y0 + 1, wy1)):
            valid = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
            v = img[:, yi.clamp(0, H - 1), xi.clamp(0, W - 1)].masked_fill(~valid, fill)
            out = out + (wx * wy) * v                 # (h, w) broadcasts against (N, h, w)
    return out


def rotate_bilinear(img, angle_deg, fill=0.0):
    """Same contract as rotate_nearest but bilinear. img: (..., H, W) float. angle_deg: float or 0-d tensor
    (output is differentiable w.r.t. a tensor angle)."""
    *lead, H, W = img.shape
    src_x, src_y = inverse_rotation_coords(H, W, angle_deg)
    return sample_bilinear(img.reshape(-1, H, W), src_x, src_y, fill).reshape(*lead, H, W)
'''),
    code(r'''
# tests: rotate_bilinear
img = make_test_image(20, 28)
assert is_close(rotate_bilinear(img, 0.0), img, atol=1e-12)
for N in [7, 8]:
    sq = torch.rand(2, N, N, dtype=torch.float64)
    for k in [1, 2, 3]:
        assert is_close(rotate_bilinear(sq, 90.0 * k), torch.rot90(sq, k, dims=(-2, -1)), atol=1e-12), (N, k)

# vs F.grid_sample(align_corners=True) with a grid built from the same pixel coordinates
for ang in [17.0, -33.3, 120.0]:
    C, H, W = img.shape
    sx, sy = inverse_rotation_coords(H, W, ang)
    grid = torch.stack([2 * sx / (W - 1) - 1, 2 * sy / (H - 1) - 1], dim=-1)[None]   # (1, H, W, 2), last dim = (x, y)
    ref = F.grid_sample(img[None], grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0]
    assert is_close(rotate_bilinear(img, ang), ref, atol=1e-12), ang

# vs torchvision (float32)
if HAS_TV:
    img32 = img.float()
    C, H, W = img.shape
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    for ang in [17.0, 33.3, -50.0]:
        ours = rotate_bilinear(img32, ang)
        tv_none = TF.rotate(img32, ang, interpolation=InterpolationMode.BILINEAR)            # fill=None
        tv_zero = TF.rotate(img32, ang, interpolation=InterpolationMode.BILINEAR, fill=0.0)  # mask-blend path
        d_none = (ours - tv_none).abs().max().item()
        assert d_none < 1e-5, ("torchvision fill=None should match everywhere", d_none)
        # interior: all 4 bilinear corners inside the source
        sx, sy = inverse_rotation_coords(H, W, ang)
        interior = (sx >= 0) & (sx <= W - 1) & (sy >= 0) & (sy <= H - 1)
        interior = interior & (sx.floor() + 1 <= W - 1) & (sy.floor() + 1 <= H - 1)
        d_int = (ours - tv_zero)[:, interior].abs().max().item()
        d_bdry = (ours - tv_zero).abs().max().item()
        assert d_int < 1e-5, d_int
        print(f"{ang:6.1f} deg | vs TV fill=None max|diff| = {d_none:.1e} | vs TV fill=0: interior {d_int:.1e}, border {d_bdry:.3f}")
    # nearest agrees too (ties of round-half-even could in principle differ; none occur here)
    assert same_values(rotate_nearest(img32, 33.3), TF.rotate(img32, 33.3, interpolation=InterpolationMode.NEAREST))
else:
    print("torchvision unavailable - skipped TF.rotate comparison")
print("✅ rotate_bilinear")
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. Stage 3 — expand the canvas: `rotate_expand`

Bounding box after rotation. **Assumption:** the image is the continuous rectangle covered by its pixels, $[-\tfrac12, W-\tfrac12]\times[-\tfrac12, H-\tfrac12]$ (each pixel is a unit square around its centre), so relative to $c$ its corners are $(d_x,d_y)=(\pm\tfrac W2,\pm\tfrac H2)$.

**Derivation.**
1. The forward map sends an offset $(d_x,d_y)$ to $x'$-offset $\cos\theta\,d_x + \sin\theta\,d_y$ and $y'$-offset $-\sin\theta\,d_x+\cos\theta\,d_y$ (rows of $M_\theta$).
2. A linear function attains its extremes over a rectangle at a corner, and $\max_{\pm,\pm}\big(a(\pm u) + b(\pm v)\big) = |a|u+|b|v$ (choose each sign to match the sign of its coefficient). With $u=\tfrac W2, v=\tfrac H2$:
   $\max d'_x = \tfrac W2|\cos\theta|+\tfrac H2|\sin\theta|$, and the minimum is its negative (the rectangle is symmetric about $c$).
3. Width of the rotated rectangle $= 2\max d'_x = W|\cos\theta|+H|\sin\theta|$; the same argument on the second row gives the height $W|\sin\theta|+H|\cos\theta|$.
4. A canvas has an integer number of pixels, so round up:

$$
W' = \lceil W|\cos\theta| + H|\sin\theta| \rceil,\qquad H' = \lceil W|\sin\theta| + H|\cos\theta| \rceil
$$

5. It fits: the output canvas covers $c'_x \pm \tfrac{W'}{2}$ (same pixel-square assumption) and $\tfrac{W'}2\ge\max d'_x$, so no part of the rotated rectangle is cut off. Worked example: $W=32$, $H=24$, $\theta=30^\circ$: $W'=\lceil 32\cdot0.866+24\cdot0.5\rceil=\lceil 39.71\rceil=40$, $H'=\lceil 32\cdot0.5+24\cdot0.866\rceil=\lceil 36.78\rceil=37$.

- Output center $c' = ((W'-1)/2, (H'-1)/2)$; use $c'$ in inverse mapping, while the source still uses $c$. `inverse_rotation_coords` already supports `out_h, out_w`.
- **Numerical pitfall**: $\cos 90^\circ$ is `6.1e-17` in floating point rather than 0, so $H + W\cdot 6\text{e-}17$ can become $H+\varepsilon$, and `ceil` then produces an extra row! Fix: `ceil(x - 1e-9)` (torchvision truncates with 1e-4).
- **The size of torchvision's `expand=True` does not always equal this formula**: it computes `ceil(W/2 + e/2) - floor(W/2 - e/2)` ($e$ is the width after rotation), i.e. it expands the bounding box symmetrically about the original center out to **integer boundaries**, giving a result with the **same parity** as $W$ (for even $W$, $W/2$ is an integer and the span is $2\lceil e/2\rceil$, even; for odd $W$ it is $2\lceil e/2-\tfrac12\rceil+1$, odd), so the centre keeps the same sub-pixel position and the size can be 1 larger than the formula. Example: a $10\times10$ image rotated by 45° → formula gives 15, torchvision gives 16. In the interview say: "I use the formula given in the problem; torchvision pads one extra column to keep the center aligned."
- 90°: $W'=H, H'=W$, and the result should be exactly equal to `torch.rot90`, with the **pixel sum conserved** (a permutation). 45° + nearest: the pixel sum is approximately conserved. Reason: $\det M_\theta=1$, so the set of output pixels whose source point lands inside the image has area $HW$ up to a boundary layer of $O(H+W)$ pixels; each of them copies one source value. For a constant image the relative error is therefore $O\big(\tfrac{H+W}{HW}\big)$; for a general image it also depends on which source pixels get duplicated or skipped.
'''),
    ex(r'''
def expanded_size(H, W, angle_deg):
    """(H', W') = (ceil(W|sin| + H|cos|), ceil(W|cos| + H|sin|)) with a small epsilon so that 90 deg gives (W, H)."""
    # TODO
    raise NotImplementedError


def rotate_expand(img, angle_deg, mode="nearest", fill=0.0):
    """Rotate about the center onto an enlarged canvas that contains the whole rotated image.
    img: (..., H, W) float. mode: "nearest" | "bilinear". Returns (..., H', W') with (H', W') = expanded_size.
    Output center ((W'-1)/2, (H'-1)/2) corresponds to source center ((W-1)/2, (H-1)/2)."""
    # TODO
    raise NotImplementedError
''', r'''
def expanded_size(H, W, angle_deg):
    """(H', W') = (ceil(W|sin| + H|cos|), ceil(W|cos| + H|sin|)) with a small epsilon so that 90 deg gives (W, H)."""
    t = math.radians(angle_deg)
    c, s = abs(math.cos(t)), abs(math.sin(t))
    eps = 1e-9                                    # cos(90 deg) = 6e-17, not 0
    return math.ceil(W * s + H * c - eps), math.ceil(W * c + H * s - eps)


def rotate_expand(img, angle_deg, mode="nearest", fill=0.0):
    """Rotate about the center onto an enlarged canvas that contains the whole rotated image.
    img: (..., H, W) float. mode: "nearest" | "bilinear". Returns (..., H', W') with (H', W') = expanded_size.
    Output center ((W'-1)/2, (H'-1)/2) corresponds to source center ((W-1)/2, (H-1)/2)."""
    *lead, H, W = img.shape
    oh, ow = expanded_size(H, W, angle_deg)
    src_x, src_y = inverse_rotation_coords(H, W, angle_deg, oh, ow)
    sampler = {"nearest": sample_nearest, "bilinear": sample_bilinear}[mode]
    return sampler(img.reshape(-1, H, W), src_x, src_y, fill).reshape(*lead, oh, ow)
'''),
    code(r'''
# tests: rotate_expand
H, W = 24, 32
img = make_test_image(H, W)
for ang in [0.0, 17.0, 45.0, 90.0, 135.0, -60.0, 180.0]:
    t = math.radians(ang)
    exp_w = math.ceil(round(W * abs(math.cos(t)) + H * abs(math.sin(t)), 9))
    exp_h = math.ceil(round(W * abs(math.sin(t)) + H * abs(math.cos(t)), 9))
    out = rotate_expand(img, ang)
    assert out.shape == (3, exp_h, exp_w), (ang, out.shape, exp_h, exp_w)
assert expanded_size(H, W, 90.0) == (W, H) and expanded_size(H, W, 270.0) == (W, H)
# 90 deg: exactly rot90, mass preserved exactly (non-square, both modes)
assert same_values(rotate_expand(img, 90.0), torch.rot90(img, 1, dims=(-2, -1)))
assert is_close(rotate_expand(img, 90.0, "bilinear"), torch.rot90(img, 1, dims=(-2, -1)), atol=1e-12)
assert is_close(rotate_expand(img, 90.0).sum(), img.sum(), atol=1e-9)
# 45 deg nearest: nothing is cropped and the total mass is approximately preserved
ones = torch.ones(1, 40, 56, dtype=torch.float64)
for ang in [45.0, 30.0, -70.0]:
    r = rotate_expand(ones, ang)
    rel = abs(r.sum().item() - ones.sum().item()) / ones.sum().item()
    print(f"{ang:6.1f} deg nearest expand: canvas {tuple(r.shape[-2:])}, relative mass error {rel:.4f}")
    assert rel < 0.03
    # no source pixel touches the border of the expanded canvas -> nothing was cut off
    assert (r[..., 0, :].sum() + r[..., -1, :].sum() + r[..., :, 0].sum() + r[..., :, -1].sum()) <= 4 * max(r.shape[-2:]) * 0.2
F_mass = img[0].sum().item()
rel = abs(rotate_expand(img[:1], 45.0)[0].sum().item() - F_mass) / F_mass
assert rel < 0.05, rel

def tv_expand_size(H, W, angle_deg):
    """Reproduces torchvision's _compute_affine_output_size: symmetric integer bounds around the center."""
    t = math.radians(angle_deg)
    ew = round(W * abs(math.cos(t)) + H * abs(math.sin(t)), 9)    # snap float noise (cos 90 = 6e-17)
    eh = round(W * abs(math.sin(t)) + H * abs(math.cos(t)), 9)
    k = 10000                                   # torchvision truncates to 1e-4 before ceil/floor
    def span(n, e):
        hi, lo = n / 2 + e / 2, n / 2 - e / 2
        return math.ceil(math.trunc(hi * k) / k) - math.floor(math.trunc(lo * k) / k)
    return span(H, eh), span(W, ew)

for (h, w, ang) in [(10, 10, 45.0), (24, 32, 17.0), (11, 11, 30.0), (24, 32, 90.0), (20, 28, -50.0)]:
    ours = expanded_size(h, w, ang)
    tvs = tv_expand_size(h, w, ang)
    assert all(t_ - o in (0, 1) for t_, o in zip(tvs, ours)), (ours, tvs)
    if HAS_TV:
        got = tuple(TF.rotate(torch.zeros(1, h, w), ang, expand=True).shape[-2:])
        assert got == tvs, (got, tvs)
        if got != ours:
            print(f"  {h}x{w} @ {ang} deg: formula {ours} vs torchvision {got} (parity-preserving pad)")
if HAS_TV:   # same canvas -> same content
    got = TF.rotate(img.float(), 17.0, interpolation=InterpolationMode.BILINEAR, expand=True)
    hh, ww = got.shape[-2:]
    sx, sy = inverse_rotation_coords(H, W, 17.0, hh, ww)
    assert is_close(sample_bilinear(img.float(), sx, sy), got, atol=1e-5)
print("✅ rotate_expand")
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. Stage 4 — batch, a different angle per sample: `F.affine_grid` + `F.grid_sample`

In `F.affine_grid(theta, size)`, `theta: (B, 2, 3)` maps the **output normalized coordinates** to the **input normalized coordinates** (already an inverse mapping). Normalization (`align_corners=False`): $x_n = \frac{2x+1}{W}-1 = \frac{x - c_x}{W/2}$, $y_n = \frac{y - c_y}{H/2}$; **x and y are scaled differently**!

**Derivation** (same-size canvas, so $c'=c$ and input and output share the normalization):
1. Write the normalization of centred offsets as $n = D\,d$ with $d = p - c$ and $D=\text{diag}\big(\tfrac 2W,\tfrac 2H\big)$.
2. In pixels the inverse map is $d = M_\theta^\top d'$ with $M_\theta^\top=\begin{bmatrix}\cos&-\sin\\ \sin&\cos\end{bmatrix}$.
3. Substitute $d = D^{-1}n$, $d'=D^{-1}n'$: $D^{-1}n = M_\theta^\top D^{-1}n'$, so $n = \big(D M_\theta^\top D^{-1}\big)\,n'$.
4. Conjugating by a diagonal matrix scales entry $(i,j)$ by $D_{ii}/D_{jj}$: entry $(0,1)$ gets $\tfrac{2/W}{2/H}=\tfrac HW$, entry $(1,0)$ gets $\tfrac WH$, diagonal entries are unchanged. The translation column is 0 because the centre maps to the centre ($n=0\leftrightarrow d=0$).

$$
\theta = \begin{bmatrix}\cos\theta & -\sin\theta\cdot\frac{H}{W} & 0\\ \sin\theta\cdot\frac{W}{H} & \cos\theta & 0\end{bmatrix}
$$

With `align_corners=True`, $x_n=\frac{2x}{W-1}-1=\frac{x-c_x}{(W-1)/2}$, so $D=\text{diag}\big(\tfrac2{W-1},\tfrac2{H-1}\big)$ and $H/W$ is replaced by $(H-1)/(W-1)$.

Worked example: $H=20$, $W=30$, $\theta=90^\circ$ gives $\theta_{\text{grid}}=\begin{bmatrix}0&-\tfrac23&0\\ \tfrac32&0&0\end{bmatrix}$. The output's right edge $n'=(1,0)$ samples $n=(0,\tfrac32)$, i.e. $15$ pixels below the centre, matching the pixel-space rule "the point to the right of the centre comes from below it".

**Common bug**: using $\begin{bmatrix}\cos&-\sin\\ \sin&\cos\end{bmatrix}$ directly. On a square image this is fine, but when $H\neq W$ the "rotation" in normalized space is, in pixel space, **a rotation + non-uniform scaling/shear**, and the image gets squashed. The test below demonstrates this bug explicitly.

> 🗣️ **How to say it in the interview**
> "For a batch with per-sample angles I'll build a B-by-2-by-3 theta and use affine_grid plus grid_sample — that's one fused kernel instead of a Python loop. The subtle part is that normalized coordinates scale x by W over 2 and y by H over 2, so a pixel-space rotation becomes cos, minus sine times H over W, sine times W over H, cos. If I forget the aspect ratio it still looks right on square test images, so I'll test on a non-square image against my loop implementation."
'''),
    ex(r'''
def rotation_theta(angles_deg, H, W, align_corners=False, ignore_aspect=False):
    """angles_deg: (B,) tensor. Returns theta (B, 2, 3) for F.affine_grid that rotates each image about its center
    by angles_deg[b] (CCW on screen). ignore_aspect=True reproduces the classic bug ([[c, -s], [s, c]]).
    Keep it differentiable w.r.t. angles_deg (build with torch.stack, no in-place writes into a leaf)."""
    # TODO
    raise NotImplementedError


def rotate_batch(imgs, angles_deg, mode="bilinear", align_corners=False, ignore_aspect=False):
    """imgs: (B, C, H, W) float; angles_deg: (B,) tensor. Returns (B, C, H, W) via affine_grid + grid_sample
    (zeros padding)."""
    # TODO
    raise NotImplementedError
''', r'''
def rotation_theta(angles_deg, H, W, align_corners=False, ignore_aspect=False):
    """angles_deg: (B,) tensor. Returns theta (B, 2, 3) for F.affine_grid that rotates each image about its center
    by angles_deg[b] (CCW on screen). ignore_aspect=True reproduces the classic bug ([[c, -s], [s, c]]).
    Keep it differentiable w.r.t. angles_deg (build with torch.stack, no in-place writes into a leaf)."""
    t = angles_deg * (math.pi / 180.0)
    c, s = torch.cos(t), torch.sin(t)
    if ignore_aspect:
        r = 1.0
    else:
        r = (H - 1) / (W - 1) if align_corners else H / W     # x_n scale / y_n scale ratio
    z = torch.zeros_like(t)
    row0 = torch.stack([c, -s * r, z], dim=-1)
    row1 = torch.stack([s / r, c, z], dim=-1)
    return torch.stack([row0, row1], dim=-2)                   # (B, 2, 3)


def rotate_batch(imgs, angles_deg, mode="bilinear", align_corners=False, ignore_aspect=False):
    """imgs: (B, C, H, W) float; angles_deg: (B,) tensor. Returns (B, C, H, W) via affine_grid + grid_sample
    (zeros padding)."""
    B, C, H, W = imgs.shape
    theta = rotation_theta(angles_deg.to(imgs.dtype), H, W, align_corners, ignore_aspect)
    grid = F.affine_grid(theta, (B, C, H, W), align_corners=align_corners)    # (B, H, W, 2)
    return F.grid_sample(imgs, grid, mode=mode, padding_mode="zeros", align_corners=align_corners)
'''),
    code(r'''
# tests: rotate_batch vs the per-sample loop
B, C, H, W = 4, 3, 20, 30          # NON-square on purpose
imgs = torch.stack([make_test_image(H, W), make_test_image(H, W).flip(-1),
                    torch.rand(3, H, W, dtype=torch.float64), make_test_image(H, W) * 0.5])
angles = torch.tensor([0.0, 25.0, -70.0, 180.0], dtype=torch.float64)
loop = torch.stack([rotate_bilinear(imgs[b], angles[b].item()) for b in range(B)])
for ac in [False, True]:
    out = rotate_batch(imgs, angles, align_corners=ac)
    assert out.shape == (B, C, H, W)
    err = (out - loop).abs().max().item()
    assert err < 1e-10, (ac, err)
bug = rotate_batch(imgs, angles, ignore_aspect=True)
err_bug = (bug - loop)[1:3].abs().max().item()
print(f"correct theta: max err ~1e-12 | ignore_aspect bug on 20x30: max err {err_bug:.3f}")
assert err_bug > 0.1, "the aspect-ratio bug should be clearly visible on non-square images"
sq = torch.rand(2, 3, 16, 16, dtype=torch.float64)
a2 = torch.tensor([30.0, -45.0], dtype=torch.float64)
assert is_close(rotate_batch(sq, a2, ignore_aspect=True), rotate_batch(sq, a2), atol=1e-12), "square: bug invisible"
# nearest mode of grid_sample agrees with rotate_nearest (up to rare .5 ties)
nb = rotate_batch(imgs, angles, mode="nearest")
nl = torch.stack([rotate_nearest(imgs[b], angles[b].item()) for b in range(B)])
mismatch = (nb != nl).double().mean().item()
assert mismatch < 0.01, mismatch
# gradient w.r.t. per-sample angles
ang = angles.clone().requires_grad_(True)
rotate_batch(imgs, ang).pow(2).sum().backward()
assert ang.grad is not None and ang.grad.shape == (B,)
print("✅ rotate_batch")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. Stage 5 — Follow-ups

### 6a. Differentiable w.r.t. the angle: recover an unknown angle by gradient descent

Chain rule for one output pixel $p'$, whose source point is $(x,y)=\big(c_x+\cos\theta\,d'_x-\sin\theta\,d'_y,\ c_y+\sin\theta\,d'_x+\cos\theta\,d'_y\big)$:

$$
\frac{\partial I_{\text{out}}(p')}{\partial\theta} = \frac{\partial I}{\partial x}\frac{\partial x}{\partial\theta}+\frac{\partial I}{\partial y}\frac{\partial y}{\partial\theta},\qquad
\frac{\partial (x, y)}{\partial\theta}=(-\sin\theta\,d'_x-\cos\theta\,d'_y,\ \ \cos\theta\,d'_x-\sin\theta\,d'_y).
$$

- The vector $\partial(x,y)/\partial\theta$ is perpendicular to the source offset $(x-c_x, y-c_y)$ (their dot product is 0) and has length $|d'|$: the sampling point moves along a circle around $c$, faster the farther it is from the centre. So pixels near the centre contribute almost no gradient.
- The parameter is in **degrees**, so autograd multiplies by $\frac{d\theta}{d\,\text{deg}}=\frac{\pi}{180}$.
- $\partial I/\partial x,\ \partial I/\partial y$ are the bilinear finite differences of Section 3, property 4.

- bilinear: $w_x, w_y$ are differentiable w.r.t. the coordinates → gradients exist (they are the local finite-difference image gradients).
- nearest: integer indexing after `round().long()` **cuts the computation graph**, so the gradient of the output w.r.t. the angle is 0 everywhere / does not exist.
- Needs a **smooth** image + a small initial error: the bilinear gradient only sees a 2×2 neighborhood, so with a high-frequency image the loss landscape has many local minima. In practice use coarse-to-fine / blur first.
'''),
    ex(r'''
def recover_angle(src, target, init_deg=0.0, steps=150, lr=0.5):
    """Find angle (degrees) such that rotate_bilinear(src, angle) ~= target by gradient descent on the MSE.
    src, target: (C, H, W) float64. Use a 0-d float64 tensor with requires_grad and torch.optim.Adam.
    Returns (angle_deg: float, losses: list[float])."""
    # TODO
    raise NotImplementedError
''', r'''
def recover_angle(src, target, init_deg=0.0, steps=150, lr=0.5):
    """Find angle (degrees) such that rotate_bilinear(src, angle) ~= target by gradient descent on the MSE.
    src, target: (C, H, W) float64. Use a 0-d float64 tensor with requires_grad and torch.optim.Adam.
    Returns (angle_deg: float, losses: list[float])."""
    ang = torch.tensor(float(init_deg), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([ang], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    losses = []
    for _ in range(steps):
        opt.zero_grad()
        loss = (rotate_bilinear(src, ang) - target).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    return ang.item(), losses
'''),
    code(r'''
# tests: differentiability + angle recovery
src = smooth_image(32, 32)
a = torch.tensor(5.0, dtype=torch.float64, requires_grad=True)
out_n = rotate_nearest(src, a)
assert not out_n.requires_grad, "nearest: integer indices cut the graph -> no gradient to the angle"
out_b = rotate_bilinear(src, a)
assert out_b.requires_grad
g, = torch.autograd.grad(out_b.sum(), a)
# finite-difference check of d/d(angle)
eps = 1e-5
fd = (rotate_bilinear(src, 5.0 + eps).sum() - rotate_bilinear(src, 5.0 - eps).sum()) / (2 * eps)
assert abs(g.item() - fd.item()) < 1e-5 * max(1.0, abs(fd.item())), (g.item(), fd.item())

true_deg = 8.0
target = rotate_bilinear(src, true_deg)
t0 = time.time()
est, losses = recover_angle(src, target, init_deg=0.0)
print(f"recovered {est:.3f} deg (true {true_deg}) | loss {losses[0]:.2e} -> {losses[-1]:.2e} | {time.time()-t0:.2f}s")
assert abs(est - true_deg) < 1.0
assert losses[-1] < 0.05 * losses[0]
print("✅ recover_angle")
'''),
    md(r'''
### 6b. Keypoints / bounding boxes rotate along with the image

In data augmentation, **the labels must use the same transform** (forward direction! the image is sampled with inverse mapping, but the points are "pushed forward"). Why forward: the output satisfies $I_{\text{out}}(p') = I(c + M_\theta^\top(p'-c'))$, so the content that sat at source point $p$ appears at the $p'$ solving $c+M_\theta^\top(p'-c') = p$, i.e. $p' = c' + M_\theta(p-c)$:

$$p' = c' + M_\theta (p - c),\qquad M_\theta=\begin{bmatrix}\cos&\sin\\-\sin&\cos\end{bmatrix}$$

- Keypoints: apply the formula directly. Mind the `(x, y)` order (keypoints are usually (x, y), tensor indexing is [y, x]).
- Axis-aligned box `(x0, y0, x1, y1)`: take the 4 corner points → rotate → take min/max to get the new AABB (the 4 corners suffice because the rotated box is a convex polygon whose extremes are at vertices, as in the Section 4 derivation). This AABB **grows**: a $w\times h$ box becomes $(w|\cos|+h|\sin|)\times(w|\sin|+h|\cos|)$; for a square ($w=h=L$) the area is $L^2(|\cos|+|\sin|)^2 = L^2(1+|\sin2\theta|)$, which reaches $2L^2$ at 45°; in detection tasks it is usually paired with an IoU-threshold filter, or you switch to a rotated box / recompute the box from a mask.
- Box convention of this notebook: coordinates are **pixel centers**, both ends inclusive (`mask[y0:y1+1, x0:x1+1] = 1`).
'''),
    ex(r'''
def rotate_points(pts, angle_deg, H, W, out_h=None, out_w=None):
    """pts: (N, 2) float (x, y) pixel-center coords in an (H, W) image. Returns (N, 2): where those points land
    after rotate_nearest/rotate_bilinear (out canvas (out_h, out_w), default (H, W); use (H', W') for rotate_expand).
    FORWARD map: p' = c' + M (p - c), M = [[cos, sin], [-sin, cos]]."""
    # TODO
    raise NotImplementedError


def rotate_box(box, angle_deg, H, W, out_h=None, out_w=None):
    """box: (4,) tensor (x0, y0, x1, y1). Returns the axis-aligned box (4,) enclosing the 4 rotated corners."""
    # TODO
    raise NotImplementedError
''', r'''
def rotate_points(pts, angle_deg, H, W, out_h=None, out_w=None):
    """pts: (N, 2) float (x, y) pixel-center coords in an (H, W) image. Returns (N, 2): where those points land
    after rotate_nearest/rotate_bilinear (out canvas (out_h, out_w), default (H, W); use (H', W') for rotate_expand).
    FORWARD map: p' = c' + M (p - c), M = [[cos, sin], [-sin, cos]]."""
    out_h = H if out_h is None else out_h
    out_w = W if out_w is None else out_w
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    M = torch.tensor([[c, s], [-s, c]], dtype=pts.dtype)
    ctr = torch.tensor([(W - 1) / 2, (H - 1) / 2], dtype=pts.dtype)
    octr = torch.tensor([(out_w - 1) / 2, (out_h - 1) / 2], dtype=pts.dtype)
    return octr + (pts - ctr) @ M.T          # row-vector form: (N, 2) @ (2, 2)^T


def rotate_box(box, angle_deg, H, W, out_h=None, out_w=None):
    """box: (4,) tensor (x0, y0, x1, y1). Returns the axis-aligned box (4,) enclosing the 4 rotated corners."""
    x0, y0, x1, y1 = box.tolist()
    corners = torch.tensor([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=box.dtype)
    r = rotate_points(corners, angle_deg, H, W, out_h, out_w)
    return torch.cat([r.min(0).values, r.max(0).values])
'''),
    code(r'''
# tests: keypoints / boxes consistent with the image
H, W = 31, 41
pts = torch.tensor([[5.0, 7.0], [30.0, 3.0], [20.0, 15.0]], dtype=torch.float64)
assert is_close(rotate_points(rotate_points(pts, 37.0, H, W), -37.0, H, W), pts, atol=1e-12)
assert is_close(rotate_points(pts, 0.0, H, W), pts)
# a single bright pixel lands exactly where rotate_points says (90 deg on a square image -> exact)
N = 21
dot = torch.zeros(1, N, N, dtype=torch.float64)
dot[0, 4, 15] = 1.0                       # (x, y) = (15, 4)
r = rotate_nearest(dot, 90.0)
yx = torch.nonzero(r[0])[0]
p = rotate_points(torch.tensor([[15.0, 4.0]], dtype=torch.float64), 90.0, N, N)[0]
assert is_close(p, torch.tensor([4.0, 5.0], dtype=torch.float64), atol=1e-12)   # right of center -> above it
assert (yx.tolist() == [round(p[1].item()), round(p[0].item())])
# expand canvas: the dot also matches
r = rotate_expand(dot, 30.0, "bilinear")
oh, ow = r.shape[-2:]
p = rotate_points(torch.tensor([[15.0, 4.0]], dtype=torch.float64), 30.0, N, N, oh, ow)[0]
iy, ix = divmod(int(r[0].argmax()), ow)
assert abs(ix - p[0].item()) <= 1 and abs(iy - p[1].item()) <= 1
# box: draw a box mask, rotate the IMAGE, compare the bbox of the rotated mask to rotate_box (within 1 px)
box = torch.tensor([12.0, 10.0, 26.0, 18.0], dtype=torch.float64)
mask = torch.zeros(1, H, W, dtype=torch.float64)
mask[0, 10:19, 12:27] = 1.0
for ang in [20.0, 45.0, -60.0, 90.0]:
    rm = rotate_nearest(mask, ang)[0]
    ys_, xs_ = torch.nonzero(rm, as_tuple=True)
    got = torch.tensor([xs_.min(), ys_.min(), xs_.max(), ys_.max()], dtype=torch.float64)
    pred = rotate_box(box, ang, H, W)
    assert (got - pred).abs().max() <= 1.0, (ang, got, pred)
print("rotate_box(45 deg) =", rotate_box(box, 45.0, H, W))
print("✅ rotate_points / rotate_box")
'''),
    md(r'''
### 6c. uint8 input

- Arithmetic on uint8 **overflows and wraps around**: `torch.tensor([250], dtype=torch.uint8) + 10 == 4`; `img * 0.5` is promoted to float, but `img // 2 + img // 2` loses precision.
- Correct flow: `float()` → interpolate → `round()` → `clamp(0, 255)` → `to(torch.uint8)`.
- `to(uint8)` without `round` = **truncation** toward 0. For a non-negative value $v$, $\lfloor v\rfloor - v = -\text{frac}(v)\in(-1,0]$; if the fractional parts after interpolation are roughly uniform on $[0,1)$, the mean error is $-\tfrac12$ grey level (a systematic darkening), while `round` has error in $[-\tfrac12,\tfrac12]$ with mean $\approx 0$. The test below measures both.
- Range: bilinear with a fill in $[0,255]$ is a convex combination (Section 3, property 1) and cannot leave $[0,255]$; bicubic / Lanczos kernels have negative lobes, so they overshoot and must be clamped. Converting an out-of-range float to uint8 is undefined behaviour in C/C++, and its result in PyTorch is platform dependent, so clamp first.
- nearest can index uint8 directly (no need to convert to float): a pure gather.
'''),
    ex(r'''
def rotate_uint8(img, angle_deg, mode="bilinear", fill=0):
    """img: (..., H, W) torch.uint8. Rotate in float32, then round, clamp to [0, 255] and cast back to uint8.
    mode: "nearest" | "bilinear"."""
    # TODO
    raise NotImplementedError
''', r'''
def rotate_uint8(img, angle_deg, mode="bilinear", fill=0):
    """img: (..., H, W) torch.uint8. Rotate in float32, then round, clamp to [0, 255] and cast back to uint8.
    mode: "nearest" | "bilinear"."""
    assert img.dtype == torch.uint8
    x = img.to(torch.float32)
    fn = {"nearest": rotate_nearest, "bilinear": rotate_bilinear}[mode]
    out = fn(x, angle_deg, fill=float(fill))
    return out.round().clamp(0, 255).to(torch.uint8)
'''),
    code(r'''
# tests: uint8
u8 = (make_test_image(24, 32) * 255).round().to(torch.uint8)
for mode in ["nearest", "bilinear"]:
    r = rotate_uint8(u8, 33.0, mode)
    assert r.dtype == torch.uint8 and r.shape == u8.shape
ref = rotate_bilinear(u8.double(), 33.0)
r = rotate_uint8(u8, 33.0, "bilinear")
assert (r.double() - ref).abs().max() <= 0.5 + 1e-4
assert same_values(rotate_uint8(u8, 33.0, "nearest"), rotate_nearest(u8.float(), 33.0).to(torch.uint8))
u8sq = u8[:, :, :24]                                                    # square -> 90 deg is exact
assert same_values(rotate_uint8(u8sq, 90.0, "bilinear"), torch.rot90(u8sq, 1, dims=(-2, -1)))
# pitfalls, demonstrated
assert (torch.tensor([250], dtype=torch.uint8) + 10).item() == 4, "uint8 wraps around"
trunc = rotate_bilinear(u8.float(), 33.0).to(torch.uint8).double()      # no round -> truncation bias
bias_trunc = (trunc - ref).mean().item()
bias_round = (r.double() - ref).mean().item()
print(f"mean bias: truncation {bias_trunc:+.3f} vs round {bias_round:+.3f} grey levels")
assert bias_trunc < -0.1 and abs(bias_round) < 0.1
print("✅ rotate_uint8")
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. 50-minute time allocation (for this question)

| Time | Content | Output |
|---|---|---|
| 0 – 4 min | Clarifying questions, write down the conventions (degrees, CCW-on-screen, center, canvas, fill, layout) | docstring |
| 4 – 14 min | Stage 1: `inverse_rotation_coords` + `rotate_nearest`; explain out loud why inverse mapping | 0°/90°/360° tests |
| 14 – 22 min | Stage 2: bilinear (4-corner gather), verify against `grid_sample` | allclose test |
| 22 – 30 min | Stage 3: expand-canvas formula + center $c'$; mass conservation at 90° | shape + sum test |
| 30 – 38 min | Stage 4: batch per-sample angle, the aspect ratio of `affine_grid` | compare with the loop |
| 38 – 46 min | Follow-ups: differentiability / bbox / uint8 / complexity ($O(BCHW)$, grid memory $O(BHW)$) | spoken + small tests |
| 46 – 50 min | Summarize trade-offs, ask the interviewer questions | — |

Principle: **first write a minimal version that runs + one sanity test (0° and 90° vs `rot90`)**, then add features. State the shapes before adding each layer.

> 🗣️ **How to say it in the interview (wrap-up)**
> "To summarize: inverse mapping with a meshgrid gives a loop-free O(C·H·W) implementation; nearest is exact for multiples of 90 degrees and matches rot90; bilinear matches grid_sample to machine precision and is differentiable in the angle; for batches I use affine_grid with an aspect-corrected theta. The main pitfalls I guarded against are the y-down sign flip, the half-pixel center, ceil on floating noise for the expanded canvas, and uint8 rounding."
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. Generalization: general affine (3×3 homogeneous)

Write a 2D affine as a $3\times3$ homogeneous matrix (acting on the column vector $[x, y, 1]^\top$, **forward**: source → target):

$$
T(t)=\begin{bmatrix}1&0&t_x\\0&1&t_y\\0&0&1\end{bmatrix},\
R(\theta)=\begin{bmatrix}\cos&\sin&0\\-\sin&\cos&0\\0&0&1\end{bmatrix},\
S=\begin{bmatrix}s_x&0&0\\0&s_y&0\\0&0&1\end{bmatrix},\
Sh=\begin{bmatrix}1&k_x&0\\k_y&1&0\\0&0&1\end{bmatrix}
$$

Why the extra coordinate: a translation $p\mapsto p+t$ is not linear in $p$ (it moves the origin), so it has no $2\times2$ matrix. Appending a constant 1 makes it linear: $T(t)\,(x,y,1)^\top = (x+t_x, y+t_y, 1)^\top$. Every affine map $p\mapsto Lp+t$ becomes the single matrix $\begin{bmatrix}L&t\\0&1\end{bmatrix}$, and composing maps becomes matrix multiplication.

- **Composition order.** With column vectors, applying $A$ and then $B$ gives $B(A\tilde p) = (BA)\tilde p$: the matrix applied **first** stands on the **right**. **Order matters**: $T R \neq R T$ in general. Example: $T(5,0)R(90^\circ)$ rotates about the origin and then shifts right by 5; $R(90^\circ)T(5,0)$ first shifts, so the shift itself gets rotated and becomes "5 pixels up" (translation part $R\,t = (0,-5)$).
- **Rotation about the center** $= T(c)\,R(\theta)\,T(-c)$: **read from right to left**: first move the center to the origin, rotate, then move back. Multiplying out gives $\begin{bmatrix}R_{2\times2} & c - R_{2\times2}c\\ 0 & 1\end{bmatrix}$, and $c$ is a fixed point: $R c + c - R c = c$.
- **Inverse of a composition**: $(BA)^{-1}=A^{-1}B^{-1}$ (undo the last step first). In particular $\big(T(c)R(\theta)T(-c)\big)^{-1} = T(c)R(-\theta)T(-c)$, using $T(-c)^{-1}=T(c)$ and $R(\theta)^{-1}=R(-\theta)$.
- When warping use inverse mapping: output pixel $p'$ samples the source at $A^{-1}p'$. Compose all the matrices first and interpolate once. Why sequential warps are worse: bilinear interpolation at a fractional offset $\delta\in(0,1)$ is the 2-tap filter $(1-\delta,\ \delta)$, whose frequency response $|(1-\delta)+\delta e^{-i\omega}|$ is $<1$ for every $\omega\neq0$ (strictly, by the triangle inequality, because the two terms point in different directions). Each pass attenuates high frequencies again, so $k$ passes multiply $k$ such factors: accumulated blur. Composing matrices is exact arithmetic and costs no blur.
- Shear $Sh(k_x)$ about the center: row $y$ as a whole shifts right by $k_x (y-c_y)$ (from $x' = x + k_x(y-c_y)$, $y'=y$); when $k_x(y-c_y)$ is an integer, the nearest result is an exact row-wise shift.
'''),
    ex(r'''
def T_mat(tx, ty):
    """(3, 3) float64 translation."""
    # TODO
    raise NotImplementedError


def R_mat(angle_deg):
    """(3, 3) float64 rotation about the ORIGIN, CCW on screen (y down): [[c, s, 0], [-s, c, 0], [0, 0, 1]]."""
    # TODO
    raise NotImplementedError


def S_mat(sx, sy):
    """(3, 3) float64 scaling."""
    # TODO
    raise NotImplementedError


def Sh_mat(kx, ky):
    """(3, 3) float64 shear: x' = x + kx*y, y' = y + ky*x."""
    # TODO
    raise NotImplementedError


def about_center(A, cx, cy):
    """Conjugate a (3, 3) transform so it acts about (cx, cy): T(c) @ A @ T(-c)."""
    # TODO
    raise NotImplementedError


def apply_affine(A, pts):
    """A: (3, 3); pts: (N, 2) (x, y). Returns (N, 2) = A applied to the homogeneous points."""
    # TODO
    raise NotImplementedError


def warp_affine(img, A, out_hw=None, mode="bilinear", fill=0.0):
    """img: (..., H, W) float. A: (3, 3) FORWARD pixel-space map (source (x, y) -> output (x', y')).
    Inverse mapping: output pixel p' samples the source at A^{-1} p'. out_hw defaults to (H, W).
    mode: "nearest" | "bilinear". Returns (..., out_h, out_w)."""
    # TODO
    raise NotImplementedError
''', r'''
def T_mat(tx, ty):
    """(3, 3) float64 translation."""
    return torch.tensor([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=torch.float64)


def R_mat(angle_deg):
    """(3, 3) float64 rotation about the ORIGIN, CCW on screen (y down): [[c, s, 0], [-s, c, 0], [0, 0, 1]]."""
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    return torch.tensor([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)


def S_mat(sx, sy):
    """(3, 3) float64 scaling."""
    return torch.tensor([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)


def Sh_mat(kx, ky):
    """(3, 3) float64 shear: x' = x + kx*y, y' = y + ky*x."""
    return torch.tensor([[1.0, kx, 0.0], [ky, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)


def about_center(A, cx, cy):
    """Conjugate a (3, 3) transform so it acts about (cx, cy): T(c) @ A @ T(-c)."""
    return T_mat(cx, cy) @ A @ T_mat(-cx, -cy)


def apply_affine(A, pts):
    """A: (3, 3); pts: (N, 2) (x, y). Returns (N, 2) = A applied to the homogeneous points."""
    ph = torch.cat([pts, torch.ones(pts.shape[0], 1, dtype=pts.dtype)], dim=1)   # (N, 3)
    return (ph @ A.T.to(pts.dtype))[:, :2]


def warp_affine(img, A, out_hw=None, mode="bilinear", fill=0.0):
    """img: (..., H, W) float. A: (3, 3) FORWARD pixel-space map (source (x, y) -> output (x', y')).
    Inverse mapping: output pixel p' samples the source at A^{-1} p'. out_hw defaults to (H, W).
    mode: "nearest" | "bilinear". Returns (..., out_h, out_w)."""
    *lead, H, W = img.shape
    oh, ow = out_hw if out_hw is not None else (H, W)
    Ainv = torch.linalg.inv(A.to(torch.float64))
    ys, xs = torch.meshgrid(torch.arange(oh, dtype=torch.float64), torch.arange(ow, dtype=torch.float64), indexing="ij")
    src_x = Ainv[0, 0] * xs + Ainv[0, 1] * ys + Ainv[0, 2]
    src_y = Ainv[1, 0] * xs + Ainv[1, 1] * ys + Ainv[1, 2]
    sampler = {"nearest": sample_nearest, "bilinear": sample_bilinear}[mode]
    return sampler(img.reshape(-1, H, W), src_x, src_y, fill).reshape(*lead, oh, ow)
'''),
    code(r'''
# tests: affine algebra + warp_affine
assert is_close(apply_affine(R_mat(90.0), torch.tensor([[1.0, 0.0]], dtype=torch.float64)),
                      torch.tensor([[0.0, -1.0]], dtype=torch.float64), atol=1e-12), "right -> up on screen"
assert is_close(R_mat(30.0) @ R_mat(45.0), R_mat(75.0), atol=1e-12)
assert is_close(torch.linalg.inv(R_mat(30.0)), R_mat(-30.0), atol=1e-12)
A_rc = about_center(R_mat(33.0), 4.5, 7.0)
assert is_close(apply_affine(A_rc, torch.tensor([[4.5, 7.0]], dtype=torch.float64)),
                      torch.tensor([[4.5, 7.0]], dtype=torch.float64), atol=1e-12), "center is a fixed point"
# order matters
TR, RT = T_mat(5.0, 0.0) @ R_mat(90.0), R_mat(90.0) @ T_mat(5.0, 0.0)
assert not is_close(TR, RT)
# composition on points == sequential application
pts = torch.rand(10, 2, dtype=torch.float64) * 20
A = about_center(R_mat(20.0) @ S_mat(1.2, 0.8), 10.0, 8.0)
B = T_mat(3.0, -2.0) @ Sh_mat(0.3, 0.0)
assert is_close(apply_affine(B @ A, pts), apply_affine(B, apply_affine(A, pts)), atol=1e-12)

img = make_test_image(24, 32)
H, W = 24, 32
cx, cy = (W - 1) / 2, (H - 1) / 2
# rotation as a special case of warp_affine
assert is_close(warp_affine(img, about_center(R_mat(27.0), cx, cy)), rotate_bilinear(img, 27.0), atol=1e-12)
# composition == sequential warps when every step is exact (integer translations, 180 deg about the center)
A1 = T_mat(3.0, -2.0)
A2 = about_center(R_mat(180.0), cx, cy)
A3 = T_mat(-1.0, 4.0)
seq = warp_affine(warp_affine(warp_affine(img, A1, mode="nearest"), A2, mode="nearest"), A3, mode="nearest")
once = warp_affine(img, A3 @ A2 @ A1, mode="nearest")
assert same_values(seq, once)
# but with interpolation, warping once is better than warping several times
Ar = about_center(R_mat(15.0), cx, cy)
twice = warp_affine(warp_affine(img, Ar), Ar)
direct = warp_affine(img, Ar @ Ar)
inner = (slice(None), slice(8, 16), slice(10, 22))
blur_gap = (twice[inner] - direct[inner]).abs().mean().item()
print(f"mean |two bilinear warps - one composed warp| in the interior = {blur_gap:.4f} (extra blur)")
assert blur_gap > 1e-3
# shear about the center with an odd height: integer row shifts -> exact
Hs, Ws = 9, 20
im = torch.rand(1, Hs, Ws, dtype=torch.float64)
sh = warp_affine(im, about_center(Sh_mat(1.0, 0.0), (Ws - 1) / 2, (Hs - 1) / 2), mode="nearest")
manual = torch.zeros_like(im)
for y in range(Hs):
    k = y - (Hs - 1) // 2                       # row y moves right by k
    for x in range(Ws):
        if 0 <= x - k < Ws:
            manual[0, y, x] = im[0, y, x - k]
assert same_values(sh, manual)
print("✅ affine matrices / warp_affine / shear")
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. Homography / perspective warp (DLT)

**Notation.** A correspondence is a source point $(x,y)$ and its image $(u,v)$. The homography is $H\in\mathbb{R}^{3\times3}$ with entries $h_1,\dots,h_9$ in row-major order, stacked as $\mathbf h\in\mathbb R^9$; $\tilde p=(x,y,1)^\top$. The model is $\tilde p' \sim H\tilde p$, where $\sim$ means "equal up to a non-zero scale": $H$ and $\lambda H$ describe the same map, so $H$ has $9-1=8$ **degrees of freedom**. After the perspective divide:

$$
u = \frac{h_1x+h_2y+h_3}{h_7x+h_8y+h_9},\qquad v = \frac{h_4x+h_5y+h_6}{h_7x+h_8y+h_9}.
$$

**DLT derivation** (Direct Linear Transform):
1. Multiply each equation by the (non-zero) denominator: $u\,(h_7x+h_8y+h_9) = h_1x+h_2y+h_3$ and $v\,(h_7x+h_8y+h_9) = h_4x+h_5y+h_6$.
2. Move everything to one side. Both equations are **linear in $\mathbf h$** (the data $x,y,u,v$ only appear as coefficients):
   $\ \ h_1x+h_2y+h_3 - h_7ux - h_8uy - h_9u = 0$, $\quad h_4x+h_5y+h_6 - h_7vx - h_8vy - h_9v = 0$.
   So **each correspondence gives 2 equations**.
3. Counting: 8 unknowns (degrees of freedom) / 2 equations per point = **4 correspondences** are the minimum.
4. **Inhomogeneous version**: fix the scale by $h_9=1$ (valid only if $h_9\neq0$, i.e. the source origin does not map to infinity), move the $h_9$ terms to the right-hand side; 4 point pairs → an $8\times8$ linear system, two rows per point:

$$
\begin{bmatrix}x&y&1&0&0&0&-ux&-uy\\0&0&0&x&y&1&-vx&-vy\end{bmatrix}\mathbf{h}_{1:8} = \begin{bmatrix}u\\v\end{bmatrix}
$$

5. **Homogeneous version** for $N\ge4$ points (or without assuming $h_9\neq0$): stack all rows of step 2 into $A\in\mathbb{R}^{2N\times9}$ with $A\mathbf h=0$. With noise there is no exact solution, so solve $\min_{\|\mathbf h\|=1}\|A\mathbf h\|^2$ (the constraint excludes $\mathbf h=0$ and fixes the scale). With the SVD $A=U\Sigma V^\top$, $\|A\mathbf h\|^2=\sum_k\sigma_k^2 (v_k^\top\mathbf h)^2$ and $\sum_k (v_k^\top\mathbf h)^2=1$, so the minimum $\sigma_{\min}^2$ is attained at $\mathbf h = v_{\min}$, the **right singular vector for the smallest singular value** (`Vh[-1]`, since `torch.linalg.svd` sorts singular values in descending order). In exact data $\sigma_{\min}=0$.
6. **Conditioning**: entries of $A$ mix $1$, $x\sim10^2$ and $ux\sim10^4$ in pixel units, which makes $A$ badly conditioned. **Hartley normalization**: translate each point set to its centroid and scale it to mean distance $\sqrt2$ (similarities $T_s, T_d$), solve for $\hat H$, then de-normalize $H = T_d^{-1}\hat H T_s$.
7. **Degeneracy** (minimal case): if 3 of the 4 points are collinear in either image, the $8\times8$ system is singular. Reason: an invertible homography maps lines to lines, so three collinear source points must go to three collinear targets; that collinearity is one condition already implied by the other equations, so the 6 equations of those 3 points have rank at most 5, and the 4 correspondences give at most 7 independent constraints for 8 unknowns (or are inconsistent if the targets are not collinear).

Warp: again inverse mapping, with output pixel $\tilde p = H^{-1}\tilde p'$; **remember to divide by the third component**. An affine map is the special case $h_7=h_8=0$, $h_9=1$, where the divide is by 1.
'''),
    ex(r'''
def find_homography(src, dst):
    """src, dst: (4, 2) float64 (x, y) correspondences. Returns H (3, 3) float64 with H[2, 2] = 1
    such that dst ~ H @ [src, 1]. Solve the 8x8 DLT system with torch.linalg.solve."""
    # TODO
    raise NotImplementedError


def find_homography_svd(src, dst):
    """src, dst: (N, 2), N >= 4. Homogeneous DLT: A (2N, 9) h = 0, h = last right-singular vector.
    Return H normalised so that H[2, 2] = 1."""
    # TODO
    raise NotImplementedError


def apply_homography(Hm, pts):
    """Hm: (3, 3); pts: (N, 2). Returns (N, 2) after the perspective divide."""
    # TODO
    raise NotImplementedError


def warp_perspective(img, Hm, out_hw=None, mode="bilinear", fill=0.0):
    """img: (..., H, W). Hm: FORWARD homography (source -> output pixel coords). Inverse mapping with Hm^{-1}
    and perspective divide; returns (..., out_h, out_w)."""
    # TODO
    raise NotImplementedError
''', r'''
def find_homography(src, dst):
    """src, dst: (4, 2) float64 (x, y) correspondences. Returns H (3, 3) float64 with H[2, 2] = 1
    such that dst ~ H @ [src, 1]. Solve the 8x8 DLT system with torch.linalg.solve."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src.tolist(), dst.tolist()):
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]); rhs.append(u)
        rows.append([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]); rhs.append(v)
    A = torch.tensor(rows, dtype=torch.float64)
    b = torch.tensor(rhs, dtype=torch.float64)
    h = torch.linalg.solve(A, b)
    return torch.cat([h, torch.ones(1, dtype=torch.float64)]).reshape(3, 3)


def find_homography_svd(src, dst):
    """src, dst: (N, 2), N >= 4. Homogeneous DLT: A (2N, 9) h = 0, h = last right-singular vector.
    Return H normalised so that H[2, 2] = 1."""
    x, y = src[:, 0], src[:, 1]
    u, v = dst[:, 0], dst[:, 1]
    o, z = torch.ones_like(x), torch.zeros_like(x)
    r1 = torch.stack([x, y, o, z, z, z, -u * x, -u * y, -u], dim=1)
    r2 = torch.stack([z, z, z, x, y, o, -v * x, -v * y, -v], dim=1)
    A = torch.cat([r1, r2], dim=0)                     # (2N, 9)
    _, _, Vh = torch.linalg.svd(A)
    Hm = Vh[-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def apply_homography(Hm, pts):
    """Hm: (3, 3); pts: (N, 2). Returns (N, 2) after the perspective divide."""
    ph = torch.cat([pts, torch.ones(pts.shape[0], 1, dtype=pts.dtype)], dim=1) @ Hm.T.to(pts.dtype)
    return ph[:, :2] / ph[:, 2:3]


def warp_perspective(img, Hm, out_hw=None, mode="bilinear", fill=0.0):
    """img: (..., H, W). Hm: FORWARD homography (source -> output pixel coords). Inverse mapping with Hm^{-1}
    and perspective divide; returns (..., out_h, out_w)."""
    *lead, H, W = img.shape
    oh, ow = out_hw if out_hw is not None else (H, W)
    Hinv = torch.linalg.inv(Hm.to(torch.float64))
    ys, xs = torch.meshgrid(torch.arange(oh, dtype=torch.float64), torch.arange(ow, dtype=torch.float64), indexing="ij")
    p = torch.stack([xs, ys, torch.ones_like(xs)], dim=-1) @ Hinv.T     # (oh, ow, 3)
    src_x, src_y = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    sampler = {"nearest": sample_nearest, "bilinear": sample_bilinear}[mode]
    return sampler(img.reshape(-1, H, W), src_x, src_y, fill).reshape(*lead, oh, ow)
'''),
    code(r'''
# tests: homography
H_true = torch.tensor([[0.9, 0.1, 2.0], [-0.05, 1.1, 1.0], [1e-3, -2e-3, 1.0]], dtype=torch.float64)
Hh, Ww = 24, 32
corners = torch.tensor([[0, 0], [Ww - 1, 0], [Ww - 1, Hh - 1], [0, Hh - 1]], dtype=torch.float64)
dst = apply_homography(H_true, corners)
H4 = find_homography(corners, dst)
assert is_close(H4, H_true, atol=1e-9), "4-point DLT must recover the matrix exactly"
assert is_close(apply_homography(H4, corners), dst, atol=1e-9)
many = torch.rand(12, 2, dtype=torch.float64) * torch.tensor([Ww, Hh], dtype=torch.float64)
Hs = find_homography_svd(many, apply_homography(H_true, many))
assert is_close(Hs, H_true, atol=1e-8)
# a square mapped onto an arbitrary quadrilateral
sq = torch.tensor([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=torch.float64)
quad = torch.tensor([[3, 2], [10, 1], [12, 9], [1, 7]], dtype=torch.float64)
assert is_close(apply_homography(find_homography(sq, quad), sq), quad, atol=1e-9)
# an affine homography warps exactly like warp_affine
img = make_test_image(Hh, Ww)
A = about_center(R_mat(20.0) @ S_mat(1.1, 0.9), (Ww - 1) / 2, (Hh - 1) / 2)
assert is_close(warp_perspective(img, A), warp_affine(img, A), atol=1e-12)
# warp with H then with H^-1 recovers the interior (two bilinear passes -> small error)
src = smooth_image(Hh, Ww)
back = warp_perspective(warp_perspective(src, H_true), torch.linalg.inv(H_true))
inner = (slice(None), slice(6, 18), slice(8, 24))
err = (back[inner] - src[inner]).abs().max().item()
print(f"homography round-trip interior max err = {err:.4f}")
assert err < 0.05
# a bright pixel moves to H(p)
dot = torch.zeros(1, Hh, Ww, dtype=torch.float64); dot[0, 10, 12] = 1.0
w = warp_perspective(dot, H_true, mode="nearest")
iy, ix = divmod(int(w[0].argmax()), Ww)
p = apply_homography(H_true, torch.tensor([[12.0, 10.0]], dtype=torch.float64))[0]
assert abs(ix - p[0].item()) <= 1 and abs(iy - p[1].item()) <= 1
print("✅ homography (DLT 8x8, SVD) / warp_perspective")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Resize and antialiasing

`align_corners=False` (half-pixel centers): the center of output pixel $i$ is at source coordinate $x = (i+0.5)\cdot\frac{W_{in}}{W_{out}} - 0.5$. Derivation: measure position by $e = x + \tfrac12$ ("edge coordinates", where the image spans $[0, W]$ and pixel $i$ is the interval $[i, i+1]$). Resizing stretches $[0,W_{out}]$ onto $[0,W_{in}]$, i.e. $e_{in} = e_{out}\cdot\frac{W_{in}}{W_{out}}$. The centre of output pixel $i$ has $e_{out}=i+\tfrac12$; convert back with $x = e_{in}-\tfrac12$.

- **bilinear** (`F.interpolate(mode="bilinear", align_corners=False)`): the formula above, then **clamp negatives to 0** (PyTorch's rule), $x_0=\lfloor x\rfloor$, $x_1=\min(x_0+1, W_{in}-1)$. Separable: rows first, then columns.
- **nearest**: PyTorch's `mode="nearest"` is the legacy $\lfloor i\cdot s\rfloor$ (**no** half-pixel, shifts everything toward the top-left); only `mode="nearest-exact"` is $\lfloor (i+0.5)s\rfloor$ (consistent with PIL / OpenCV INTER_NEAREST_EXACT). PyTorch computes the scale internally in **float32**; for some sizes where $i\cdot s$ is exactly an integer, a float64 implementation may be off by 1, so to match element-wise we also use float32.
- bilinear is **separable**: its weights are products $a_i(x)\,b_j(y)$ (Section 3), so interpolating all rows along $y$ and then the result along $x$ gives the same numbers as the 2-D formula, at cost $O(C\,H_{out}W_{in} + C\,H_{out}W_{out})$ instead of 4 gathers per output pixel.

### Antialiasing: the Nyquist argument

Frequencies $f$ are measured in cycles per **input** pixel; a sampled signal can only represent $|f|\le\tfrac12$ (the Nyquist limit for unit spacing).

1. **Aliasing identity.** Downsampling by an integer factor $s$ keeps the samples $n s$, $n\in\mathbb Z$. For any integer $k$, $\cos\!\big(2\pi(f+\tfrac ks)\,ns\big)=\cos(2\pi f\,ns + 2\pi kn) = \cos(2\pi f\,ns)$: the frequencies $f$ and $f+k/s$ produce **identical** samples.
2. So the new grid can only distinguish $|f|\le\tfrac1{2s}$ (its Nyquist limit, $\tfrac12$ cycle per **output** pixel = $\tfrac1{2s}$ per input pixel). Every component of the input with $\tfrac{1}{2s}<|f|\le\tfrac12$ does not vanish; it reappears ("folds") at a low frequency in $[0,\tfrac1{2s}]$: stripes become moiré.
3. Example (the test below): the 1-pixel checkerboard $(x+y)\bmod 2 = \tfrac12-\tfrac12\cos(\pi(x+y))$ has $f=\tfrac12$ along each axis. Sampling every $s=4$ pixels: $\tfrac12 = 0 + \tfrac{2}{4}$, i.e. $k=2$ folds it onto $f=0$, a constant. Nearest therefore returns a **solid** image (all 0 or all 1, depending on the sampling phase) instead of the true local mean $0.5$.
4. **Fix: low-pass before sampling**, removing (attenuating) $|f|>\tfrac1{2s}$ first. Nearest takes 1 pixel and bilinear at most 2 per axis, so for $s>2$ most input pixels get zero weight: they do not low-pass at the needed scale.
5. Practical filters: box / area of width $s$ (frequency response $\frac{\sin(\pi f s)}{s\sin(\pi f)}$, which is exactly 0 at every $f=\tfrac ks\in(0,\tfrac12]$; for the checkerboard it gives exactly $0.5$); Gaussian with $\sigma\approx s/2$ (a common heuristic, not a derived optimum); or the triangle filter whose support scales with $s$ in `F.interpolate(..., antialias=True)`. For integer-factor downsampling `mode="area"` = box filter = `avg_pool2d`.
'''),
    ex(r'''
def resize_nearest(img, out_h, out_w, exact=True):
    """img: (C, H, W). exact=True  -> F.interpolate(mode="nearest-exact"): src = floor((i + 0.5) * in/out)
                         exact=False -> F.interpolate(mode="nearest")      : src = floor(i * in/out)
    Clamp to in-1. Compute scale and products in float32 to match PyTorch bit-for-bit."""
    # TODO
    raise NotImplementedError


def resize_bilinear(img, out_h, out_w):
    """img: (C, H, W) float. Matches F.interpolate(mode="bilinear", align_corners=False, antialias=False).
    Separable: interpolate rows then columns. src = (i + 0.5) * in/out - 0.5, clamped below at 0."""
    # TODO
    raise NotImplementedError


def downscale_box(img, factor):
    """img: (C, H, W) with H, W divisible by integer `factor`. Box-filter (area) downscale via reshape + mean."""
    # TODO
    raise NotImplementedError
''', r'''
def _nearest_idx(n_in, n_out, exact):
    scale = torch.tensor(n_in / n_out, dtype=torch.float32)
    i = torch.arange(n_out, dtype=torch.float32)
    src = torch.floor((i + 0.5) * scale) if exact else torch.floor(i * scale)
    return src.long().clamp(max=n_in - 1)


def resize_nearest(img, out_h, out_w, exact=True):
    """img: (C, H, W). exact=True  -> F.interpolate(mode="nearest-exact"): src = floor((i + 0.5) * in/out)
                         exact=False -> F.interpolate(mode="nearest")      : src = floor(i * in/out)
    Clamp to in-1. Compute scale and products in float32 to match PyTorch bit-for-bit."""
    C, H, W = img.shape
    iy = _nearest_idx(H, out_h, exact)
    ix = _nearest_idx(W, out_w, exact)
    return img[:, iy[:, None], ix[None, :]]          # (C, out_h, out_w)


def _linear_axis(n_in, n_out, dtype):
    scale = n_in / n_out
    src = ((torch.arange(n_out, dtype=torch.float64) + 0.5) * scale - 0.5).clamp(min=0.0)
    i0 = src.floor().long().clamp(max=n_in - 1)
    i1 = (i0 + 1).clamp(max=n_in - 1)
    w1 = (src - i0).to(dtype)
    return i0, i1, w1


def resize_bilinear(img, out_h, out_w):
    """img: (C, H, W) float. Matches F.interpolate(mode="bilinear", align_corners=False, antialias=False).
    Separable: interpolate rows then columns. src = (i + 0.5) * in/out - 0.5, clamped below at 0."""
    C, H, W = img.shape
    y0, y1, wy = _linear_axis(H, out_h, img.dtype)
    x0, x1, wx = _linear_axis(W, out_w, img.dtype)
    rows = img[:, y0, :] * (1 - wy)[:, None] + img[:, y1, :] * wy[:, None]    # (C, out_h, W)
    return rows[:, :, x0] * (1 - wx) + rows[:, :, x1] * wx                    # (C, out_h, out_w)


def downscale_box(img, factor):
    """img: (C, H, W) with H, W divisible by integer `factor`. Box-filter (area) downscale via reshape + mean."""
    C, H, W = img.shape
    assert H % factor == 0 and W % factor == 0
    return img.reshape(C, H // factor, factor, W // factor, factor).mean(dim=(2, 4))
'''),
    code(r'''
# tests: resize vs F.interpolate
img = torch.rand(3, 14, 21)
for (oh, ow) in [(20, 30), (7, 9), (14, 21), (28, 42), (5, 33), (31, 8)]:
    ref_ex = F.interpolate(img[None], size=(oh, ow), mode="nearest-exact")[0]
    ref_lg = F.interpolate(img[None], size=(oh, ow), mode="nearest")[0]
    assert same_values(resize_nearest(img, oh, ow, exact=True), ref_ex), (oh, ow)
    assert same_values(resize_nearest(img, oh, ow, exact=False), ref_lg), (oh, ow)
    ref_bl = F.interpolate(img[None], size=(oh, ow), mode="bilinear", align_corners=False)[0]
    assert is_close(resize_bilinear(img, oh, ow), ref_bl, atol=1e-5), (oh, ow)
# legacy "nearest" is shifted: 2x downscale picks even pixels, nearest-exact picks odd ones
row = torch.arange(8.0)[None, None, :]
print("nearest      :", resize_nearest(row, 1, 4, exact=False).flatten().tolist())
print("nearest-exact:", resize_nearest(row, 1, 4, exact=True).flatten().tolist())
# box downscale == F.interpolate(mode="area") == avg_pool2d
x = torch.rand(2, 16, 24)
assert is_close(downscale_box(x, 4), F.interpolate(x[None], scale_factor=0.25, mode="area")[0], atol=1e-6)
assert is_close(downscale_box(x, 4), F.avg_pool2d(x[None], 4)[0], atol=1e-6)

# aliasing demo: 1-pixel checkerboard (the highest frequency there is), downscale 4x
N = 64
yy, xx = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
checker = ((xx + yy) % 2).float()[None]                 # true local mean = 0.5 everywhere
near = resize_nearest(checker, N // 4, N // 4)
box = downscale_box(checker, 4)
aa = F.interpolate(checker[None], size=(N // 4, N // 4), mode="bilinear", antialias=True, align_corners=False)[0]
for name, t in [("nearest", near), ("box/area", box), ("bilinear+antialias", aa)]:
    print(f"{name:20s} mean {t.mean().item():.3f}  std {t.std().item():.3f}")
assert abs(near.mean().item() - 0.5) > 0.4, "nearest aliases the checkerboard into a flat colour"
assert abs(box.mean().item() - 0.5) < 1e-6 and box.std().item() < 1e-6
assert abs(aa.mean().item() - 0.5) < 0.02 and aa.std().item() < 0.05
print("✅ resize_nearest / resize_bilinear / downscale_box (+ aliasing demo)")
'''),

    # ------------------------------------------------------------------ 11
    md(r'''
## 11. Advanced follow-up: three-shear rotation (Paeth 1986)

A rotation matrix can be decomposed into three shears (our forward matrix $M_\theta$):

$$
\begin{bmatrix}\cos\theta&\sin\theta\\-\sin\theta&\cos\theta\end{bmatrix}
= \begin{bmatrix}1&a\\0&1\end{bmatrix}\begin{bmatrix}1&0\\b&1\end{bmatrix}\begin{bmatrix}1&a\\0&1\end{bmatrix},\quad a=\tan\tfrac{\theta}{2},\ b=-\sin\theta
$$

**Proof that the product is $M_\theta$.** Write $X(a)=\begin{bmatrix}1&a\\0&1\end{bmatrix}$ (x-shear) and $Y(b)=\begin{bmatrix}1&0\\b&1\end{bmatrix}$ (y-shear).

1. $X(a)Y(b) = \begin{bmatrix}1+ab & a\\ b & 1\end{bmatrix}$.
2. $X(a)Y(b)X(a) = \begin{bmatrix}1+ab & a(1+ab)+a\\ b & ab+1\end{bmatrix}=\begin{bmatrix}1+ab & a(2+ab)\\ b & 1+ab\end{bmatrix}$.
3. Half-angle identities: $\sin\theta = 2\sin\tfrac\theta2\cos\tfrac\theta2$ and $1-2\sin^2\tfrac\theta2=\cos\theta=2\cos^2\tfrac\theta2-1$.
4. Diagonal: $1+ab = 1-\tan\tfrac\theta2\cdot2\sin\tfrac\theta2\cos\tfrac\theta2 = 1-2\sin^2\tfrac\theta2=\cos\theta$.
5. Lower-left: $b=-\sin\theta$ by definition.
6. Upper-right: $a(2+ab) = \tan\tfrac\theta2\,(1+\cos\theta) = \tan\tfrac\theta2\cdot 2\cos^2\tfrac\theta2 = 2\sin\tfrac\theta2\cos\tfrac\theta2=\sin\theta$.

So $X(a)Y(b)X(a)=\begin{bmatrix}\cos\theta&\sin\theta\\-\sin\theta&\cos\theta\end{bmatrix}=M_\theta$. (Conversely, $a$ and $b$ are forced: matching the lower-left entry gives $b$, matching the diagonal gives $a = (\cos\theta-1)/b = \tan\tfrac\theta2$.) The product is a palindrome, so applying the shears in the order x, y, x as image operations (first one on the right) is unambiguous.

- Each shear is a **row-wise (or column-wise) 1D translation**: the x-shear $x'=x+a(y-c_y)$ shifts row $y$ right by $\text{round}(a(y-c_y))$; the y-shear $y' = y + b(x-c_x)$ shifts column $x$ down by $\text{round}(b(x-c_x))$.
- **Why it is exactly lossless with integer shifts**: shifting each row by its own integer amount is a bijection of $\mathbb Z^2$ (within a row it is a permutation, and rows are not mixed); likewise for columns. A composition of bijections is a bijection, so the whole is a **permutation** of pixels: **no holes, no duplicates, pixel values and histogram are exactly conserved**, and the inverse (the three shears with $-\theta$, or the negated shifts in reverse order) restores the image exactly. The price: the rounding makes each pixel's final position deviate from the exact rotation by a bounded amount (each rounding contributes at most $\tfrac12$ pixel, carried through the later shears), so edges look slightly jagged. With 1D sub-pixel interpolation (e.g. FFT shift / sinc) the quality is very high (only 1D interpolation per step).
- Limitation: $|\theta|\le 90^\circ$. For $|\theta|\le90^\circ$ we have $|a|=|\tan\tfrac\theta2|\le1$ and $|b|\le1$, so every shift is at most the pixel's distance from the centre; as $\theta\to180^\circ$, $a=\tan\tfrac\theta2\to\infty$ and the intermediate images become arbitrarily wide. For larger angles first rotate by $k\cdot90^\circ$ with `rot90` (an exact permutation), leaving $|\theta|\le45^\circ$.
- Intermediate results exceed the canvas → pad first, and crop back to the original size at the end. Bound (up to $\pm1$ pixel of rounding), using $|a|,|b|\le1$: the source occupies $|x-c_x|\le\tfrac W2$, $|y-c_y|\le\tfrac H2$; after the x-shear $|x-c_x|\le\tfrac{W+H}2$; after the y-shear $|y-c_y|\le\tfrac H2+\tfrac{W+H}2 = H+\tfrac W2$; the last x-shear produces the rotated image itself, which lies within $\tfrac{W+H}2$ of the centre (Section 4). The padded canvas has half-extents $P+\tfrac W2$ in x and $P+\tfrac H2$ in y, so $P=H+W$ contains every intermediate and no content is lost.
'''),
    ex(r'''
def rotate_three_shear(img, angle_deg, fill=0.0):
    """Paeth rotation with INTEGER per-row / per-column shifts. img: (C, H, W). |angle_deg| <= 90.
    Pad by P = H + W on all sides with `fill`, apply x-shear(a), y-shear(b), x-shear(a) about the (padded) center
    with a = tan(theta/2), b = -sin(theta), then crop back to (C, H, W). Same CCW-on-screen convention.
    x-shear: out[:, y, x] = in[:, y, x - round(a * (y - cy))]; y-shear: out[:, y, x] = in[:, y - round(b * (x - cx)), x]."""
    # TODO
    raise NotImplementedError
''', r'''
def _shear_rows(x, a, cy, fill):
    """x: (C, Hp, Wp). Row y is shifted right by round(a * (y - cy))."""
    C, Hp, Wp = x.shape
    shift = torch.round(a * (torch.arange(Hp, dtype=torch.float64) - cy)).long()        # (Hp,)
    src = torch.arange(Wp)[None, :] - shift[:, None]                                       # (Hp, Wp)
    valid = (src >= 0) & (src < Wp)
    out = x.gather(2, src.clamp(0, Wp - 1).expand(C, Hp, Wp))
    return out.masked_fill(~valid, fill)


def _shear_cols(x, b, cx, fill):
    """x: (C, Hp, Wp). Column x is shifted down by round(b * (x - cx))."""
    C, Hp, Wp = x.shape
    shift = torch.round(b * (torch.arange(Wp, dtype=torch.float64) - cx)).long()        # (Wp,)
    src = torch.arange(Hp)[:, None] - shift[None, :]                                       # (Hp, Wp)
    valid = (src >= 0) & (src < Hp)
    out = x.gather(1, src.clamp(0, Hp - 1).expand(C, Hp, Wp))
    return out.masked_fill(~valid, fill)


def rotate_three_shear(img, angle_deg, fill=0.0):
    """Paeth rotation with INTEGER per-row / per-column shifts. img: (C, H, W). |angle_deg| <= 90.
    Pad by P = H + W on all sides with `fill`, apply x-shear(a), y-shear(b), x-shear(a) about the (padded) center
    with a = tan(theta/2), b = -sin(theta), then crop back to (C, H, W). Same CCW-on-screen convention.
    x-shear: out[:, y, x] = in[:, y, x - round(a * (y - cy))]; y-shear: out[:, y, x] = in[:, y - round(b * (x - cx)), x]."""
    assert abs(angle_deg) <= 90.0
    C, H, W = img.shape
    t = math.radians(angle_deg)
    a, b = math.tan(t / 2), -math.sin(t)
    P = H + W
    x = F.pad(img, (P, P, P, P), value=fill)
    cx, cy = P + (W - 1) / 2, P + (H - 1) / 2
    x = _shear_rows(x, a, cy, fill)
    x = _shear_cols(x, b, cx, fill)
    x = _shear_rows(x, a, cy, fill)
    return x[:, P:P + H, P:P + W]
'''),
    code(r'''
# tests: three-shear rotation
for N in [9, 15, 21]:                                    # odd -> integer center -> all shifts are integers at 90 deg
    sq = torch.rand(2, N, N, dtype=torch.float64)
    assert same_values(rotate_three_shear(sq, 90.0), torch.rot90(sq, 1, dims=(-2, -1))), N
    assert same_values(rotate_three_shear(sq, -90.0), torch.rot90(sq, -1, dims=(-2, -1))), N
img = make_test_image(24, 32)
assert same_values(rotate_three_shear(img, 0.0), img)
# bijective: content inside a central disc keeps exactly the same multiset of values
N = 41
yy, xx = torch.meshgrid(torch.arange(N), torch.arange(N), indexing="ij")
disc = (((xx - 20) ** 2 + (yy - 20) ** 2) <= 16 ** 2).double()
blob = torch.rand(1, N, N, dtype=torch.float64) * disc
for ang in [10.0, 33.0, -71.0]:
    r = rotate_three_shear(blob, ang)
    assert same_values(r.flatten().sort().values, blob.flatten().sort().values), "integer shears are a permutation"
    rn = rotate_nearest(blob, ang)
    print(f"{ang:6.1f} deg: three-shear sum {r.sum().item():.6f} (exact) | inverse-mapping nearest sum {rn.sum().item():.6f}")
# small angle: close to the bilinear rotation on a smooth image
sm = smooth_image(40, 40)
for ang in [5.0, 12.0]:
    ref = rotate_bilinear(sm, ang)
    d = (rotate_three_shear(sm, ang) - ref)[:, 6:34, 6:34].abs()
    dn = (rotate_nearest(sm, ang) - ref)[:, 6:34, 6:34].abs()          # baseline: ordinary nearest
    print(f"{ang:5.1f} deg: |three-shear - bilinear| mean {d.mean().item():.4f} max {d.max().item():.4f}"
          f" | |nearest - bilinear| mean {dn.mean().item():.4f}")
    assert d.mean().item() < 2.5 * dn.mean().item() and d.max().item() < 0.3
print("✅ rotate_three_shear")
'''),

    # ------------------------------------------------------------------ 12
    md(r'''
## 12. Video / world model: per-frame camera-motion trajectory

In an interactive video generation model (a world model), camera motion is part of the **action / conditioning**. Common needs:
- Apply a **different** rotation / translation per frame to a clip `(B, T, C, H, W)` (simulating camera roll / pan), for data augmentation or to synthesize training pairs with known motion.
- Implementation: **fold T into the batch**: `(B*T, C, H, W)`, one `affine_grid + grid_sample`, then reshape back. Use `reshape` rather than `view` (the input may be non-contiguous, e.g. permuted from `(B, C, T, H, W)`).
- **Consistency check**: if the original clip is static (every frame equals one image $I$), frame $t$ after augmentation shows the content of source point $p$ at $A_t\tilde p$. The same content appears in frame $t+1$ at $A_{t+1}\tilde p = (A_{t+1}A_t^{-1})(A_t\tilde p)$, so the relative motion between adjacent frames is exactly $A_{t+1}A_t^{-1}$ (apply $A_t^{-1}$ to go back to the source, then $A_{t+1}$). Use it to warp frame $t$ to frame $t+1$; the interior should match up to interpolation blur. This is also how to check that "labels (actions) and pixels are consistent": if the action is camera motion, **the action label must be transformed in sync**, otherwise the model learns a wrong action → motion correspondence.
- General tool: convert the **pixel-space forward matrix** $A$ into the $\theta$ of `affine_grid` (`align_corners=False`). Derivation: let $N$ be the homogeneous pixel → normalized map $x_n=\frac{2x+1}{W}-1$, $y_n=\frac{2y+1}{H}-1$, i.e. $N=\begin{bmatrix}2/W&0&1/W-1\\0&2/H&1/H-1\\0&0&1\end{bmatrix}$. For an output pixel with normalized coordinate $\tilde n'$: (1) its pixel position is $N^{-1}\tilde n'$; (2) inverse mapping gives the source pixel $A^{-1}N^{-1}\tilde n'$; (3) its normalized coordinate is $N A^{-1}N^{-1}\tilde n'$. `affine_grid` wants exactly this map, so $\theta = (N A^{-1} N^{-1})_{[:2]}$ (the last row is always $(0,0,1)$ and is dropped). The same $N$ is used on both sides because input and output are both $H\times W$. For a pure rotation about the centre this reproduces the aspect-corrected matrix of Section 5 (tested below).
'''),
    ex(r'''
def pixel_affine_to_theta(A, H, W):
    """A: (..., 3, 3) FORWARD pixel-space affine (source -> output). Returns theta (..., 2, 3) for
    F.affine_grid(..., align_corners=False) on an (H, W) -> (H, W) warp: theta = (N A^{-1} N^{-1})[:2]
    with N = [[2/W, 0, 1/W - 1], [0, 2/H, 1/H - 1], [0, 0, 1]]."""
    # TODO
    raise NotImplementedError


def rotate_clip(clip, angles_deg, mode="bilinear"):
    """clip: (B, T, C, H, W) float; angles_deg: (B, T). Fold T into the batch, call rotate_batch, unfold.
    Must work for non-contiguous inputs."""
    # TODO
    raise NotImplementedError


def camera_motion_augment(clip, max_deg_per_frame=3.0, max_px_per_frame=1.0, generator=None):
    """Smooth per-clip camera trajectory: angle_t = w * t, shift_t = v * t (t = 0..T-1), with
    w ~ U(-max_deg_per_frame, max_deg_per_frame), v ~ U(-max_px, max_px)^2 sampled per clip.
    Frame t is warped by A_t = T(shift_t) @ about_center(R(angle_t)) (forward, pixel space), via
    pixel_affine_to_theta + affine_grid + grid_sample (bilinear, zeros, align_corners=False).
    clip: (B, T, C, H, W). Returns (out (B, T, C, H, W), A (B, T, 3, 3) float64)."""
    # TODO
    raise NotImplementedError
''', r'''
def pixel_affine_to_theta(A, H, W):
    """A: (..., 3, 3) FORWARD pixel-space affine (source -> output). Returns theta (..., 2, 3) for
    F.affine_grid(..., align_corners=False) on an (H, W) -> (H, W) warp: theta = (N A^{-1} N^{-1})[:2]
    with N = [[2/W, 0, 1/W - 1], [0, 2/H, 1/H - 1], [0, 0, 1]]."""
    Nm = torch.tensor([[2.0 / W, 0.0, 1.0 / W - 1.0],
                       [0.0, 2.0 / H, 1.0 / H - 1.0],
                       [0.0, 0.0, 1.0]], dtype=A.dtype)
    theta = Nm @ torch.linalg.inv(A) @ torch.linalg.inv(Nm)
    return theta[..., :2, :]


def rotate_clip(clip, angles_deg, mode="bilinear"):
    """clip: (B, T, C, H, W) float; angles_deg: (B, T). Fold T into the batch, call rotate_batch, unfold.
    Must work for non-contiguous inputs."""
    B, T, C, H, W = clip.shape
    out = rotate_batch(clip.reshape(B * T, C, H, W), angles_deg.reshape(B * T), mode=mode)
    return out.reshape(B, T, C, H, W)


def camera_motion_augment(clip, max_deg_per_frame=3.0, max_px_per_frame=1.0, generator=None):
    """Smooth per-clip camera trajectory: angle_t = w * t, shift_t = v * t (t = 0..T-1), with
    w ~ U(-max_deg_per_frame, max_deg_per_frame), v ~ U(-max_px, max_px)^2 sampled per clip.
    Frame t is warped by A_t = T(shift_t) @ about_center(R(angle_t)) (forward, pixel space), via
    pixel_affine_to_theta + affine_grid + grid_sample (bilinear, zeros, align_corners=False).
    clip: (B, T, C, H, W). Returns (out (B, T, C, H, W), A (B, T, 3, 3) float64)."""
    B, T, C, H, W = clip.shape
    w = (torch.rand(B, generator=generator, dtype=torch.float64) * 2 - 1) * max_deg_per_frame
    v = (torch.rand(B, 2, generator=generator, dtype=torch.float64) * 2 - 1) * max_px_per_frame
    cx, cy = (W - 1) / 2, (H - 1) / 2
    A = torch.empty(B, T, 3, 3, dtype=torch.float64)
    for b in range(B):
        for t in range(T):
            A[b, t] = T_mat(v[b, 0].item() * t, v[b, 1].item() * t) @ about_center(R_mat(w[b].item() * t), cx, cy)
    theta = pixel_affine_to_theta(A, H, W).reshape(B * T, 2, 3).to(clip.dtype)
    grid = F.affine_grid(theta, (B * T, C, H, W), align_corners=False)
    out = F.grid_sample(clip.reshape(B * T, C, H, W), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out.reshape(B, T, C, H, W), A
'''),
    code(r'''
# tests: pixel_affine_to_theta, rotate_clip, camera_motion_augment
H, W = 20, 30
img = make_test_image(H, W)
cx, cy = (W - 1) / 2, (H - 1) / 2
A = T_mat(2.5, -1.0) @ about_center(R_mat(21.0) @ S_mat(1.1, 0.95), cx, cy)
theta = pixel_affine_to_theta(A, H, W)[None]
via_grid = F.grid_sample(img[None], F.affine_grid(theta, (1, 3, H, W), align_corners=False),
                         mode="bilinear", padding_mode="zeros", align_corners=False)[0]
assert is_close(via_grid, warp_affine(img, A), atol=1e-10)
# pure rotation: pixel_affine_to_theta reproduces rotation_theta (with the aspect fix)
ang = torch.tensor([33.0], dtype=torch.float64)
assert is_close(pixel_affine_to_theta(about_center(R_mat(33.0), cx, cy), H, W)[None], rotation_theta(ang, H, W), atol=1e-12)

# rotate_clip == per-frame loop, also for a NON-contiguous clip
B, T, C = 2, 4, 3
base = torch.stack([make_test_image(H, W), torch.rand(3, H, W, dtype=torch.float64)])        # (B, C, H, W)
clip_bcthw = base[:, :, None].expand(B, C, T, H, W).contiguous() * torch.linspace(0.5, 1, T, dtype=torch.float64)[:, None, None]
clip = clip_bcthw.permute(0, 2, 1, 3, 4)                    # (B, T, C, H, W), non-contiguous
assert not clip.is_contiguous()
angles = torch.tensor([[0.0, 5.0, 10.0, 15.0], [0.0, -20.0, -40.0, -60.0]], dtype=torch.float64)
out = rotate_clip(clip, angles)
loop = torch.stack([torch.stack([rotate_bilinear(clip[b, t], angles[b, t].item()) for t in range(T)]) for b in range(B)])
assert out.shape == (B, T, C, H, W) and is_close(out, loop, atol=1e-10)

# camera motion augmentation on a STATIC clip + temporal consistency check
g = torch.Generator().manual_seed(0)
static = smooth_image(32, 40).expand(1, 6, 1, 32, 40).repeat(2, 1, 1, 1, 1)                 # (B=2, T=6, 1, 32, 40)
aug, A = camera_motion_augment(static, max_deg_per_frame=3.0, max_px_per_frame=1.0, generator=g)
assert aug.shape == static.shape and A.shape == (2, 6, 3, 3)
assert is_close(aug[:, 0], static[:, 0], atol=1e-10), "t=0 is the identity"
inner = (slice(None), slice(8, 24), slice(10, 30))
errs, naives = [], []
for b in range(2):
    for t in range(5):
        rel = A[b, t + 1] @ torch.linalg.inv(A[b, t])           # relative camera motion t -> t+1
        pred = warp_affine(aug[b, t], rel)
        err = (pred - aug[b, t + 1])[inner].abs().mean().item()        # residual = re-interpolation blur only
        naive = (aug[b, t] - aug[b, t + 1])[inner].abs().mean().item()  # "no motion" label
        errs.append(err); naives.append(naive)
        assert err < 0.01 and err < 0.5 * naive, (b, t, err, naive)
print(f"consistency residual (true relative motion): mean {sum(errs)/len(errs):.4f} vs ignoring motion {sum(naives)/len(naives):.4f}")
print("✅ pixel_affine_to_theta / rotate_clip / camera_motion_augment")
'''),
    code(r'''
# optional figure (Agg backend, nothing is shown or saved by default)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    img = make_test_image(48, 64)
    panels = [("original", img), ("nearest 30", rotate_nearest(img, 30.0)), ("bilinear 30", rotate_bilinear(img, 30.0)),
              ("expand 30", rotate_expand(img, 30.0, "bilinear")), ("three-shear 30", rotate_three_shear(img, 30.0))]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
    for ax, (name, t) in zip(axes, panels):
        ax.imshow(t.permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_title(name)
        ax.axis("off")
    plt.tight_layout()
    # fig.savefig("rotations.png")
    plt.close(fig)
    print("figure built")
except ImportError:
    print("matplotlib not installed - skipping figure")
'''),

    # ------------------------------------------------------------------ 13
    md(r'''
## 13. Pitfalls checklist

| Pitfall | Symptom | Remedy |
|---|---|---|
| degrees vs radians | Rotated by $30$ rad ≈ 1719° | degrees as input, `math.radians` / `* pi/180` internally |
| sign with y axis down | Direction reversed (CW/CCW) | Sanity-test 90° against `torch.rot90(k=1)` |
| (x, y) vs (row, col) | Skewed / out of bounds on non-square images | Name coordinate variables `x, y`, index with `img[:, y, x]`; the last grid dimension is (x, y) |
| Center off by half a pixel | The 90° result is shifted by 1 pixel | Center $((W-1)/2,(H-1)/2)$, not $(W/2,H/2)$ (the latter is the "corner coordinates" convention) |
| `align_corners` | Half-pixel offset / scale mismatch vs the reference | Pick one explicitly and keep it consistent in the normalized ↔ pixel conversion |
| aspect ratio of normalized coords | Non-square images are stretched/sheared | $\theta_{01}=-\sin\cdot H/W$, $\theta_{10}=\sin\cdot W/H$ |
| nearest with `.floor()` | Whole image shifted by half a pixel | `.round()` (mind the half-to-even ties) |
| `ceil` floating-point noise | 90° expand yields an extra row | `ceil(x - eps)` |
| uint8 | Overflow wraparound, truncation bias | compute in float → round → clamp → uint8 |
| forward mapping | Holes + collisions + nondeterministic | inverse mapping |
| multiple warps | Accumulated blur | Compose the matrices first, then warp once |
| semantics of fill | torchvision `fill=0` ≠ `fill=None` at the border | Understand the difference between zero padding and mask blending |
| downsampling without antialias | moiré / checkerboard turns into solid color | Low-pass first (area / Gaussian / `antialias=True`) |
'''),

    # ------------------------------------------------------------------ 14
    md(r'''
## 14. Interview follow-up Q&A

**Q1. Why use inverse mapping? Can forward mapping be fixed?**
<details><summary>Answer</summary>

Forward mapping pushes source pixels to target positions and rounds; the rotated lattice is not aligned with the output lattice, so after rounding there are both **holes** and **collisions** (the 45° demo above lets you count them), and the scatter write order decides the result, which is nondeterministic and hard to parallelize. It can be fixed: splatting (distribute each source pixel to its 4 neighbors with bilinear weights, then normalize by the accumulated weights) + inpainting the remaining holes, or softmax splatting to handle occlusion; this is the idea behind forward warping / 3D Gaussian splatting. But for pure geometric transforms, inverse mapping samples each output pixel exactly once, and is dense, deterministic, and differentiable, so it is the standard approach.
</details>

**Q2. Why are your `rotate(img, 90)` and `torch.rot90` element-wise equal? Does it work for even sizes where the center is on a half pixel?**
<details><summary>Answer</summary>

Multiples of 90° map $(dx, dy)$ to $(\pm dy, \mp dx)$. For odd sizes the center is an integer; for even sizes the center is $k+0.5$, so $dx, dy$ are both half-integers, and after swapping and adding the center the result is still an integer (explicitly, at $+90^\circ$ the source of output pixel $(x',y')$ is $(N-1-y',\ x')$; see Section 2); so the source coordinates are always integers (the $\cos 90^\circ\approx 6\times10^{-17}$ noise does not affect the round). Only **square images** match rot90 on a same-size canvas; for a non-square image, a 90° rotation needs expand ($W'=H$), otherwise it crops. Direction: `rot90(k=1)` is CCW on screen, equal to our `+90`.
</details>

**Q3. What center and align_corners does torchvision's `TF.rotate` use? Why does it agree with your result?**
<details><summary>Answer</summary>

It builds a base grid `linspace(-W/2+0.5, W/2-0.5, W)` (pixel-center coordinates relative to the image center), multiplies by the inverse matrix, divides by $W/2$, and then calls `grid_sample(align_corners=False)`. The un-normalization of align_corners=False is $i = \frac{(g+1)W-1}{2} = g\cdot\frac W2 + \frac{W-1}{2}$, which cancels the "divide by $W/2$", so it is equivalent to rotating about $((W-1)/2,(H-1)/2)$ in pixel space, exactly as ours does (float32 error ~1e-6). The differences: when `fill` is not None it uses mask-blend, with border pixels attenuated twice; and the size with `expand=True` keeps the same parity as the original size, so it can be 1 larger than the ceil formula.
</details>

**Q4. Why does theta of `F.affine_grid` need to be multiplied by $H/W$ on non-square images?**
<details><summary>Answer</summary>

theta acts on normalized coordinates, and $x_n = dx/(W/2)$, $y_n = dy/(H/2)$ are scaled differently. A pixel-space rotation $R$ becomes $D R D^{-1}$ in normalized space, with $D=\text{diag}(2/W, 2/H)$, so the off-diagonal entries are multiplied by $H/W$ and $W/H$. Using $R$ directly amounts to doing $D^{-1}RD$ in pixel space. With $R=\begin{bmatrix}c&-s\\s&c\end{bmatrix}$ this is $\begin{bmatrix}c&-s\,W/H\\ s\,H/W&c\end{bmatrix}$: its determinant is still $c^2+s^2=1$ (area is preserved, so the bug is easy to miss), but its columns have lengths $\sqrt{c^2+s^2H^2/W^2}\neq1$ and are not orthogonal ($-cs\,W/H + cs\,H/W\neq0$ when $H\ne W$ and $cs\ne0$). It is therefore not a rotation: a rotation combined with non-uniform scaling, which stretches the image into a parallelogram. On a square image $D\propto I$, the conjugation does nothing and the bug is invisible, so **always test with a non-square image**.
</details>

**Q5. Gradient w.r.t. the angle: what is the difference between nearest and bilinear? How do you make angle estimation more robust?**
<details><summary>Answer</summary>

The output of nearest is a copy of source pixels, the indices are integers (round + long), the computation graph is cut, and the gradient is 0. The output of bilinear is piecewise linear in the coordinates, $\partial I/\partial\theta = \nabla I\cdot\partial(x,y)/\partial\theta$, where $\nabla I$ is the finite difference over a 2×2 neighborhood. The problem: the receptive field is small, and the loss is non-convex for high-frequency images. Ways to be more robust: blur first / image-pyramid coarse-to-fine, use a smoother loss over a larger support (e.g. SSIM / feature loss), or estimate the angle directly with a frequency-domain method (Fourier-Mellin: the log-polar transform of the magnitude spectrum turns rotation into translation, then use phase correlation).
</details>

**Q6. How do you make a rotation "lossless and invertible"?**
<details><summary>Answer</summary>

(1) For multiples of 90°, use `rot90` (a permutation); (2) Paeth three-shear + integer shifts: every step is a permutation, the whole is a bijection, the multiset of pixel values is exactly unchanged, and rotating back restores it exactly (enough padding is needed); (3) general nearest/bilinear rotations are not invertible: nearest has duplicates and losses, and bilinear is a low-pass filter (blur). For data augmentation this is usually acceptable; for multi-step editing (e.g. repeated rotations), keep the original image and compose the transform matrices so that only one resampling is done.
</details>

**Q7. How do you handle bounding boxes under rotation? What are the issues?**
<details><summary>Answer</summary>

Transform the 4 corner points with the forward matrix, take min/max to get the new AABB, then clip to the canvas. The problem: the AABB inflates (a square box's area doubles at 45°), introducing a lot of background → the detector learns loose boxes. Improvements: if you have a segmentation mask, rotate the mask directly and take its box (most accurate); or approximate with an inscribed ellipse (take the AABB of the rotated inscribed ellipse of the box); or switch to a rotated-box representation $(c_x,c_y,w,h,\theta)$. Keypoints are transformed forward directly, and those that go out of bounds should be marked invisible.
</details>

**Q8. Complexity and memory? What if the image is very large (4K video, GPU)?**
<details><summary>Answer</summary>

Time is $O(B\cdot C\cdot H'W')$, with a constant number of gathers per output pixel; grid memory is $O(B\cdot H'W'\cdot 2)$ (about 66MB per 4K frame in float32). Optimizations: use the fused `grid_sample` kernel; the grid depends only on the angle, so it can be shared across samples with the same angle (`expand` without copying); tiling; or the three-shear method (each step is a contiguous 1D memory gather, cache friendly). The gathers of bilinear are random accesses and cache-unfriendly, especially at large angles.
</details>

**Q9. How do you apply a different angle per frame in a video? What should you watch for in world-model training?**
<details><summary>Answer</summary>

Fold T into the batch: `(B*T, C, H, W)` + per-frame theta → one `affine_grid/grid_sample` → reshape back (use `reshape` to handle non-contiguous inputs). Notes: (1) the trajectory must be **smooth** (small relative motion between frames), otherwise you create unphysical jitter; (2) if the model is conditioned on camera pose / action, the **action label must be transformed in sync** after augmentation (the relative motion $A_{t+1}A_t^{-1}$ must be composed into the action), otherwise the action is inconsistent with the pixel motion; (3) the zero-filled border changes frame by frame → the model may learn a shortcut of "moving black borders", usually avoided by cropping / zooming in; (4) validate the pipeline with a consistency check (compare the interior after warping $t\to t+1$).
</details>

**Q10. When should you use bicubic / Lanczos? What extra pitfalls are there?**
<details><summary>Answer</summary>

For upscaling or high-quality resampling, bicubic (4×4 neighborhood) is sharper than bilinear. Pitfalls: (1) the kernel has negative lobes, so the output **overshoots** (beyond [0,1] or [0,255]) and must be clamped, with uint8 in particular needing round before clamp; (2) the border needs a 4×4 neighborhood, so the padding mode matters more; (3) PyTorch's bicubic uses parameter $a=-0.75$ while PIL uses $a=-0.5$, so the results differ; (4) downsampling still needs antialiasing (`antialias=True`).
</details>
'''),
]
