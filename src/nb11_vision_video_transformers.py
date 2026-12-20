from build import md, code, ex

CELLS = [
    md(r'''
# 11 · Vision & Video Transformers (ViT / MAE / Swin / DiT / Video / CLIP / LoRA / KD / Grad-CAM)

> An autoregressive video world model is typically a **diffusion transformer** that generates latent video frame by frame, with the action as a condition. An interviewer may well ask you to "write a vision Transformer component you know from scratch" and then keep changing the constraints: change the resolution, add a mask, make it causal, add conditioning, swap the loss, ...
> This notebook strings together the **10 components most often asked to be hand-written** in vision/video Transformers; every section follows the rhythm of **Interviewer question → implementation → follow-up**.

**Learning goals**
1. End-to-end ViT forward (patch embed / cls token / learned pos-emb / pre-norm block / head), plus **interpolating pos-emb to a new resolution**.
2. MAE random masking: `noise + argsort` gives `ids_keep` / `ids_restore`, `gather` the visible tokens, unshuffle with mask tokens, **compute the loss only on masked patches**.
3. Swin: `window_partition` / `window_reverse`, the **relative position bias index** ($(2M-1)^2$ table), **shifted window + attention mask**, and checking it against dense block-mask attention.
4. DiT block (**adaLN-Zero**), final layer + unpatchify, tiny DiT forward; understand "at init each block is the identity, and gradients flow in step by step".
5. Video: TimeSformer **divided space-time attention** (including causal temporal), the FLOPs formula, **3D axial RoPE**.
6. World-model-style **latent-frame AR rollout + action adaLN conditioning** (sliding context window, causality test).
7. CLIP InfoNCE (learnable temperature) and the **SigLIP** sigmoid loss.
8. **LoRA** (zero-init B, merge/unmerge, train only A/B, attached to the q/v projections).
9. **Knowledge distillation** (why multiply by $T^2$ -- verified numerically).
10. **Grad-CAM** (hooks to grab activations and gradients), verified for localization on a constructed CNN.

**Estimated time**: 3.5 - 4 hours (first pass); review with just the exercises takes about 90 minutes.

**Covered in depth in other notebooks (only called here, not repeated)**: SDPA / MHA / GQA / KV cache / 1D RoPE / flash attention / frame-causal mask (Chapter 10), AdaLN / FiLM basics (Chapter 08), video patchify (Chapter 20), patch embed = conv, 2D sincos (Chapter 16).

**Convention**: in the bool attention mask, `True = allowed to attend` (consistent with `F.scaled_dot_product_attention`). All tests finish on CPU within a few seconds; use `float64` when you need tight comparisons.
'''),
    code(r'''
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
np.random.seed(0)
print("torch", torch.__version__, "| numpy", np.__version__)

def close(a, b, atol=1e-8, rtol=1e-6):
    return is_close(a, b, atol=atol, rtol=rtol)

_T0 = time.time()
'''),
    md(r'''
### Shared building blocks: `Attention` and `Mlp` (already hand-written in Chapter 10; here we use SDPA directly)

`Attention.forward(x, attn_mask=None, is_causal=False)`: `x: (B, L, D)`, and `attn_mask` can be a bool `(L, L)` (True = attend) or an additive float.
`attention_reference` is a reference implementation with explicit softmax, used in the tests to check against the various "reshape tricks".
'''),
    code(r'''
class Attention(nn.Module):
    """Multi-head self-attention on (B, L, D) with fused qkv, using F.scaled_dot_product_attention."""
    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.dh = num_heads, dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, attn_mask=None, is_causal=False):
        B, L, D = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)  # each (B, h, L, dh)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        return self.proj(o.transpose(1, 2).reshape(B, L, D))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def attention_reference(mod, x, allowed=None, bias=None):
    """Explicit-softmax reference for `Attention`. allowed: bool (L, L) or None; bias: (h, L, L) additive or None."""
    B, L, D = x.shape
    dh = D // mod.h
    q, k, v = mod.qkv(x).reshape(B, L, 3, mod.h, dh).permute(2, 0, 3, 1, 4)
    s = q @ k.transpose(-2, -1) / math.sqrt(dh)
    if bias is not None:
        s = s + bias
    if allowed is not None:
        s = s.masked_fill(~allowed, float("-inf"))
    o = s.softmax(-1) @ v
    return mod.proj(o.transpose(1, 2).reshape(B, L, D))


_m = Attention(16, 4).double()
_x = torch.randn(2, 5, 16, dtype=torch.float64)
assert close(_m(_x), attention_reference(_m, _x))
_c = torch.tril(torch.ones(5, 5, dtype=torch.bool))
assert close(_m(_x, is_causal=True), attention_reference(_m, _x, allowed=_c))
print("Attention / Mlp ready")
'''),

    # ------------------------------------------------------------------ 1
    md(r'''
## 1. ViT end-to-end forward + pos-emb interpolation

> **Interviewer:** "Write a minimal ViT classifier forward: image `(B, C, H, W)` → logits. You can use `F.scaled_dot_product_attention`."
> **Follow-ups:** "Where does the cls token go, and does it get a position embedding?" → "Pre-norm or post-norm, and why?" → "Now fine-tune at a higher resolution — what breaks and how do you fix it?"

The pipeline (write the shape all the way down):

| Step | Operation | shape |
|---|---|---|
| patch embed | `Conv2d(C, D, k=p, s=p)` | $(B, D, H/p, W/p)$ |
| flatten | `.flatten(2).transpose(1, 2)` | $(B, N, D)$, $N = HW/p^2$ |
| cls token | `cat([cls.expand(B,-1,-1), x], 1)` | $(B, 1+N, D)$ |
| pos emb | `+ pos_embed` (learned, $(1, 1+N, D)$, **cls gets one too**) | $(B, 1+N, D)$ |
| blocks | pre-norm: $x \leftarrow x + \mathrm{Attn}(\mathrm{LN}(x))$; $x \leftarrow x + \mathrm{MLP}(\mathrm{LN}(x))$ | unchanged |
| head | `norm` → take `[:, 0]` → `Linear` | $(B, K)$ |

**Pre-norm vs post-norm**: in pre-norm the residual stream is a "clean" identity path, so gradients flow directly from the loss to the lowest layers, deep training is stable and insensitive to warmup; the cost is that a final LN is needed at the end (otherwise the scale of the residual stream grows with depth).

> 🗣️ **How to say it in the interview (English narration)**
> "I'll patchify with a stride-p conv, which is the same as reshape-into-patches plus a shared linear layer. Then I flatten to B by N by D, prepend a learned cls token expanded over the batch, and add a learned position embedding of length one plus N — the cls slot has its own position vector. The blocks are pre-norm, so the residual stream stays an identity path, and I apply a final LayerNorm before reading out the cls token into the linear head."

**Exercise 1a**: the pre-norm Transformer `Block`.
'''),
    ex(r'''
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, attn_mask=None):
        """x: (B, L, D) -> (B, L, D).
        Pre-norm: x = x + attn(norm1(x), attn_mask); x = x + mlp(norm2(x))."""
        # TODO
        raise NotImplementedError
''', r'''
class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x, attn_mask=None):
        """x: (B, L, D) -> (B, L, D).
        Pre-norm: x = x + attn(norm1(x), attn_mask); x = x + mlp(norm2(x))."""
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x
'''),
    code(r'''
# tests
torch.manual_seed(0)
blk = Block(16, 4).double()
x = torch.randn(2, 7, 16, dtype=torch.float64)
h = x + attention_reference(blk.attn, blk.norm1(x))
ref = h + blk.mlp(blk.norm2(h))
assert blk(x).shape == (2, 7, 16)
assert close(blk(x), ref), "pre-norm block mismatch"
print("✅ Block")
'''),
    md(r'''
**Exercise 1b**: `ViT.forward_features` / `forward`. If the patch grid for the input resolution differs from the training-time `self.grid`, call 1c's `interpolate_pos_embed` (the name is only resolved at run time, so you can write 1b before 1c).
'''),
    ex(r'''
class ViT(nn.Module):
    def __init__(self, img_size=32, patch=8, in_ch=3, dim=64, depth=2, heads=4, num_classes=10):
        super().__init__()
        self.patch = patch
        self.grid = (img_size // patch, img_size // patch)
        N = self.grid[0] * self.grid[1]
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + N, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)

    def forward_features(self, x):
        """x: (B, C, H, W), H and W divisible by patch -> (B, 1 + (H/p)*(W/p), D) after the final norm.
        Token 0 is the cls token. If (H/p, W/p) != self.grid, use
        interpolate_pos_embed(self.pos_embed, self.grid, (H/p, W/p)) instead of self.pos_embed."""
        # TODO
        raise NotImplementedError

    def forward(self, x):
        """x: (B, C, H, W) -> logits (B, num_classes), read out from the cls token."""
        # TODO
        raise NotImplementedError
''', r'''
class ViT(nn.Module):
    def __init__(self, img_size=32, patch=8, in_ch=3, dim=64, depth=2, heads=4, num_classes=10):
        super().__init__()
        self.patch = patch
        self.grid = (img_size // patch, img_size // patch)
        N = self.grid[0] * self.grid[1]
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos_embed = nn.Parameter(torch.randn(1, 1 + N, dim) * 0.02)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)

    def forward_features(self, x):
        """x: (B, C, H, W), H and W divisible by patch -> (B, 1 + (H/p)*(W/p), D) after the final norm.
        Token 0 is the cls token. If (H/p, W/p) != self.grid, use
        interpolate_pos_embed(self.pos_embed, self.grid, (H/p, W/p)) instead of self.pos_embed."""
        B, C, H, W = x.shape
        p = self.patch
        assert H % p == 0 and W % p == 0, "image size must be divisible by patch"
        x = self.patch_embed(x).flatten(2).transpose(1, 2)          # (B, N, D)
        x = torch.cat([self.cls_token.expand(B, -1, -1), x], dim=1)  # (B, 1+N, D)
        new_grid = (H // p, W // p)
        pos = self.pos_embed if new_grid == self.grid else interpolate_pos_embed(self.pos_embed, self.grid, new_grid)
        x = x + pos
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, x):
        """x: (B, C, H, W) -> logits (B, num_classes), read out from the cls token."""
        return self.head(self.forward_features(x)[:, 0])
'''),
    code(r'''
# tests
torch.manual_seed(0)
vit = ViT(img_size=32, patch=8, dim=32, depth=2, heads=4, num_classes=10).double().eval()
imgs = torch.randn(3, 3, 32, 32, dtype=torch.float64)
feats = vit.forward_features(imgs)
assert feats.shape == (3, 1 + 16, 32), feats.shape
logits = vit(imgs)
assert logits.shape == (3, 10)
assert close(logits, vit.head(feats[:, 0])), "head must read the cls token after the final norm"
# batch independence: sample 1 alone gives the same logits (catches reshapes that mix the batch)
assert close(vit(imgs[1:2])[0], logits[1])
# positions matter: swapping two patches changes the output (pos-emb was added)
sw = imgs.clone()
sw[..., 0:8, 0:8], sw[..., 0:8, 8:16] = imgs[..., 0:8, 8:16], imgs[..., 0:8, 0:8]
assert not close(vit(sw), logits)
print("✅ ViT forward")
'''),
    md(r'''
### 1c. Interpolating pos-emb to a new resolution

Train at 224 / patch 16 → grid 14×14; fine-tune at 384 → grid 24×24. The learned pos-emb length no longer matches; the fix (DeiT / timm `resample_abs_pos_embed`) is:

1. Split off the prefix (cls) and the grid part; **leave cls's pos untouched**.
2. Grid part `(1, h·w, D)` → `reshape(1, h, w, D).permute(0, 3, 1, 2)` → `(1, D, h, w)` (channels-first is required to use `F.interpolate`).
3. `F.interpolate(..., size=(h', w'), mode='bicubic', align_corners=False)`.
4. `permute(0, 2, 3, 1).reshape(1, h'·w', D)`, then concatenate with cls again.

Pitfall: **the reshape order must be row-major (h, w)**, consistent with the order of the patch embed `flatten(2)`; with a non-square grid, swapping h/w fails "silently" -- so the test uses a non-square grid. Bicubic can overshoot (irrelevant for pos-emb).

**Why the same size is the identity.** With `align_corners=False`, output index $i'$ (pixel centre at $i'+\tfrac12$) samples the input at the continuous coordinate $u=(i'+\tfrac12)\frac{h}{h'}-\tfrac12$ (pixel-centre convention). For $h'=h$ this is $u=i'$, an integer, and the cubic convolution kernel evaluated at offsets $-1,0,1,2$ from an integer point has weights $(0,1,0,0)$, so every value is copied exactly. **Why fine-tuning is still needed after resizing**: the interpolated vectors are new inputs the blocks never saw, so the network is not invariant to this change; interpolation only gives a smooth starting point.
'''),
    ex(r'''
def interpolate_pos_embed(pos_embed, old_hw, new_hw, num_prefix=1):
    """pos_embed: (1, num_prefix + h*w, D), grid part in row-major (h, w) order.
    old_hw = (h, w), new_hw = (h2, w2).
    Returns (1, num_prefix + h2*w2, D): prefix tokens untouched, grid resized with
    F.interpolate(mode='bicubic', align_corners=False)."""
    # TODO
    raise NotImplementedError
''', r'''
def interpolate_pos_embed(pos_embed, old_hw, new_hw, num_prefix=1):
    """pos_embed: (1, num_prefix + h*w, D), grid part in row-major (h, w) order.
    old_hw = (h, w), new_hw = (h2, w2).
    Returns (1, num_prefix + h2*w2, D): prefix tokens untouched, grid resized with
    F.interpolate(mode='bicubic', align_corners=False)."""
    (h, w), (h2, w2) = old_hw, new_hw
    D = pos_embed.shape[-1]
    prefix, grid = pos_embed[:, :num_prefix], pos_embed[:, num_prefix:]
    assert grid.shape[1] == h * w, "grid length does not match old_hw"
    grid = grid.reshape(1, h, w, D).permute(0, 3, 1, 2)                 # (1, D, h, w)
    grid = F.interpolate(grid, size=(h2, w2), mode="bicubic", align_corners=False)
    grid = grid.permute(0, 2, 3, 1).reshape(1, h2 * w2, D)
    return torch.cat([prefix, grid], dim=1)
'''),
    code(r'''
# tests
torch.manual_seed(0)
pe = torch.randn(1, 1 + 4 * 6, 8, dtype=torch.float64)
# same resolution -> identity
assert close(interpolate_pos_embed(pe, (4, 6), (4, 6)), pe, atol=1e-12), "same size must be identity"
out = interpolate_pos_embed(pe, (4, 6), (8, 5))
assert out.shape == (1, 1 + 40, 8)
assert same_values(out[:, :1], pe[:, :1]), "cls pos-emb must be untouched"
# orientation test on a NON-square grid: ch0 = row index, ch1 = col index
h, w = 4, 6
rr, cc = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
pe2 = torch.cat([torch.zeros(1, 1, 2, dtype=torch.float64),
                 torch.stack([rr, cc], -1).reshape(1, h * w, 2)], 1)
g = interpolate_pos_embed(pe2, (h, w), (8, 5))[0, 1:].reshape(8, 5, 2)
assert close(g[..., 0], g[..., 0][:, :1].expand(8, 5)), "row channel must be constant along columns"
assert close(g[..., 1], g[..., 1][:1, :].expand(8, 5)), "col channel must be constant along rows"
assert g[0, 0, 0] < g[-1, 0, 0] and g[0, 0, 1] < g[0, -1, 1]
# ViT at a new resolution: 48x40 -> grid (6, 5)
logits = vit(torch.randn(2, 3, 48, 40, dtype=torch.float64))
assert logits.shape == (2, 10)
assert vit.forward_features(torch.randn(1, 3, 48, 40, dtype=torch.float64)).shape == (1, 31, 32)
print("✅ interpolate_pos_embed")
'''),

    # ------------------------------------------------------------------ 2
    md(r'''
## 2. MAE random masking

> **Interviewer:** "Implement MAE-style random masking for a batch of patch tokens `(B, N, D)`: keep a random 25% per sample, vectorized — no Python loop over the batch."
> **Follow-ups:** "How do you put the decoder tokens back in the original order?" → "Write the reconstruction loss. Which patches contribute?" → "What is `norm_pix_loss` and why does it help?"

**Trick (official MAE implementation)**:
- `noise = rand(B, N)`; `ids_shuffle = argsort(noise, dim=1)` is an independent random permutation per sample (ascending: the small ones are kept).
- `ids_restore = argsort(ids_shuffle, dim=1)` -- the **inverse of the permutation**. Proof: write $\pi=$ `ids_shuffle[b]`, so $\pi[k]$ is the original index of the token placed at shuffled position $k$. Sorting the values $\pi[0..N-1]$ (which are $0..N-1$, each once) puts value $i$ at position $i$, and argsort returns where that value came from: $\text{argsort}(\pi)[i]=k$ with $\pi[k]=i$, i.e. $\pi^{-1}[i]$. Therefore gathering a shuffled-order tensor $z$ with `ids_restore` gives $z[\pi^{-1}[i]]$ = the item that came from original position $i$, which is exactly "unshuffle".
- Why noise + argsort gives a **uniform** random subset: the noise values are i.i.d. continuous, so (with probability 1, no ties) every ordering of them is equally likely, i.e. $\pi$ is a uniformly random permutation, and its first $L$ entries are a uniformly random $L$-subset. It is vectorized because argsort runs independently on every row.
- `ids_keep = ids_shuffle[:, :L]`, $L = \mathrm{round}(N(1-r))$; `x_vis = gather(x, 1, ids_keep[..., None].expand(-1, -1, D))`.
- binary mask: first build `[0]*L + [1]*(N-L)` in shuffled order, then `gather(mask, 1, ids_restore)` to return to the original order (1 = masked).
- decoder: `cat([x_vis, mask_token.expand(B, N-L, D)], 1)` then `gather(..., ids_restore)` → original order.

**Loss.** Notation: $x_{bn}\in\mathbb R^{P}$ is patch $n$ of image $b$ flattened by `patchify`, $P=p^2C$; $\hat x_{bn}$ the decoder prediction; $m_{bn}\in\{0,1\}$ the mask (1 = masked). `norm_pix_loss` replaces the target by $\tilde x_{bn}=(x_{bn}-\mu_{bn})/\sqrt{\sigma^2_{bn}+\epsilon}$ with $\mu_{bn}$ the mean of the $P$ entries and $\sigma^2_{bn}=\frac{1}{P-1}\sum(x-\mu)^2$ (the MAE code uses `var(dim=-1)`, i.e. the **unbiased** estimator, and $\epsilon=10^{-6}$); otherwise $\tilde x_{bn}=x_{bn}$.
$$\mathcal{L} = \frac{\sum_{b,n} m_{bn}\, \tfrac{1}{P}\|\hat x_{bn} - \tilde x_{bn}\|^2}{\sum_{b,n} m_{bn}}$$
- **Invariance of the normalized target.** For a per-patch affine change $x\to ax+c$ with $a>0$: $\mu\to a\mu+c$, $\sigma\to a\sigma$, so $\tilde x\to(ax+c-a\mu-c)/(a\sigma)=\tilde x$ (exactly when $\epsilon=0$). The target therefore carries no information about patch brightness or contrast, only about local structure; the paper reports this improves representation quality (an empirical finding).
- **Masked patches only** ($m=1$). The decoder receives the encoder's features of visible patches, so predicting those is largely reconstruction of information it already has; the MAE paper reports that also including visible patches lowers downstream accuracy. Normalizing by $\sum m$ (not by $B\cdot N$) makes the loss a mean over masked patches, independent of the mask ratio.

> 🗣️ **How to say it in the interview (English narration)**
> "To get an independent random subset per sample without a loop, I draw uniform noise of shape B by N and argsort it — that's a random permutation per row. The first L indices are kept. The argsort of that permutation is its inverse, ids_restore, which I use both to scatter the binary mask back to the original order and to unshuffle the decoder tokens after appending mask tokens. The loss is averaged only over masked patches."

**Exercise 2a**: `patchify` (given) + `random_masking`.
'''),
    code(r'''
def patchify(imgs, p):
    """(B, C, H, W) -> (B, N, p*p*C), patch order row-major, features ordered (p_row, p_col, c) like MAE / DiT."""
    B, C, H, W = imgs.shape
    h, w = H // p, W // p
    x = imgs.reshape(B, C, h, p, w, p)
    x = torch.einsum("nchpwq->nhwpqc", x)
    return x.reshape(B, h * w, p * p * C)
'''),
    ex(r'''
def random_masking(x, mask_ratio, generator=None):
    """x: (B, N, D). Per-sample random masking via noise + argsort.
    len_keep = int(round(N * (1 - mask_ratio))).
    Returns
      x_vis:       (B, len_keep, D)  kept tokens, in ids_keep order
      mask:        (B, N) float, 1 = masked, 0 = kept, in ORIGINAL token order
      ids_restore: (B, N) long, inverse permutation of ids_shuffle
      ids_keep:    (B, len_keep) long, original indices of kept tokens
    Use torch.rand(B, N, generator=generator) for the noise."""
    # TODO
    raise NotImplementedError
''', r'''
def random_masking(x, mask_ratio, generator=None):
    """x: (B, N, D). Per-sample random masking via noise + argsort.
    len_keep = int(round(N * (1 - mask_ratio))).
    Returns
      x_vis:       (B, len_keep, D)  kept tokens, in ids_keep order
      mask:        (B, N) float, 1 = masked, 0 = kept, in ORIGINAL token order
      ids_restore: (B, N) long, inverse permutation of ids_shuffle
      ids_keep:    (B, len_keep) long, original indices of kept tokens
    Use torch.rand(B, N, generator=generator) for the noise."""
    B, N, D = x.shape
    len_keep = int(round(N * (1 - mask_ratio)))
    noise = torch.rand(B, N, generator=generator).to(x.device)
    ids_shuffle = torch.argsort(noise, dim=1)          # small noise = keep
    ids_restore = torch.argsort(ids_shuffle, dim=1)    # inverse permutation
    ids_keep = ids_shuffle[:, :len_keep]
    x_vis = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))
    mask = torch.ones(B, N, device=x.device, dtype=x.dtype)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, 1, ids_restore)          # back to original order
    return x_vis, mask, ids_restore, ids_keep
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(0)
for N, r in [(16, 0.75), (49, 0.75), (10, 0.5), (7, 0.0), (36, 0.9)]:
    x = torch.randn(4, N, 6, dtype=torch.float64)
    x_vis, mask, ids_restore, ids_keep = random_masking(x, r, generator=g)
    L = int(round(N * (1 - r)))
    assert x_vis.shape == (4, L, 6) and ids_keep.shape == (4, L) and mask.shape == (4, N)
    assert torch.all(mask.sum(1) == N - L), "exactly N - len_keep masked per sample"
    for b in range(4):
        assert same_values(x_vis[b], x[b, ids_keep[b]])
        assert torch.all(mask[b, ids_keep[b]] == 0), "kept tokens must have mask 0"
        assert same_values(ids_restore[b, ids_keep[b]], torch.arange(L)), "ids_restore must invert the shuffle (kept tokens come first)"
        assert sorted(ids_restore[b].tolist()) == list(range(N)), "ids_restore must be a permutation"
x = torch.randn(8, 16, 4)
_, mask, _, _ = random_masking(x, 0.75, generator=g)
assert len({tuple(m.tolist()) for m in mask}) > 1, "masks must differ across samples"
print("✅ random_masking")
'''),
    md(r'''
**Exercise 2b**: the unshuffle before the decoder (fill in with `mask_token` + `ids_restore` gather).
'''),
    ex(r'''
def unshuffle_tokens(x_vis, mask_token, ids_restore):
    """x_vis: (B, L, D) visible tokens in ids_keep order; mask_token: (1, 1, D); ids_restore: (B, N).
    Returns (B, N, D) in ORIGINAL order: visible positions hold their token, masked positions hold mask_token."""
    # TODO
    raise NotImplementedError
''', r'''
def unshuffle_tokens(x_vis, mask_token, ids_restore):
    """x_vis: (B, L, D) visible tokens in ids_keep order; mask_token: (1, 1, D); ids_restore: (B, N).
    Returns (B, N, D) in ORIGINAL order: visible positions hold their token, masked positions hold mask_token."""
    B, L, D = x_vis.shape
    N = ids_restore.shape[1]
    full = torch.cat([x_vis, mask_token.expand(B, N - L, D)], dim=1)  # shuffled order
    return torch.gather(full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, D))
'''),
    code(r'''
# tests
g = torch.Generator().manual_seed(1)
x = torch.randn(3, 20, 5, dtype=torch.float64)
def ref_masking(x, L, g):            # reference masking built in the test, independent of random_masking
    B, N, D = x.shape
    ids_shuffle = torch.argsort(torch.rand(B, N, generator=g), dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :L]
    mask = torch.ones(B, N, dtype=x.dtype); mask[:, :L] = 0
    return torch.gather(x, 1, ids_keep[..., None].expand(-1, -1, D)), torch.gather(mask, 1, ids_restore), ids_restore
x_vis, mask, ids_restore = ref_masking(x, 8, g)
mt = torch.full((1, 1, 5), 7.0, dtype=torch.float64)
y = unshuffle_tokens(x_vis, mt, ids_restore)
assert y.shape == x.shape
keep = mask == 0
assert same_values(y[keep], x[keep]), "visible tokens restored to original positions"
assert torch.all(y[~keep] == 7.0), "masked positions hold the mask token"
# r = 0 -> exact reconstruction
xv, m0, ir = ref_masking(x, 20, g)
assert same_values(unshuffle_tokens(xv, mt, ir), x)
print("✅ unshuffle_tokens")
'''),
    md(r'''
**Exercise 2c**: the MAE loss (per-patch normalized target, masked patches only).
'''),
    ex(r'''
def mae_loss(pred, imgs, mask, p, norm_pix_loss=True, eps=1e-6):
    """pred: (B, N, p*p*C) decoder output; imgs: (B, C, H, W); mask: (B, N) 1 = masked.
    target = patchify(imgs, p); if norm_pix_loss: per patch (t - mean) / sqrt(var + eps),
    var = target.var(dim=-1, keepdim=True)   (unbiased, as in the MAE repo).
    Loss = mean over masked patches of the per-patch MSE (mean over the p*p*C features)."""
    # TODO
    raise NotImplementedError
''', r'''
def mae_loss(pred, imgs, mask, p, norm_pix_loss=True, eps=1e-6):
    """pred: (B, N, p*p*C) decoder output; imgs: (B, C, H, W); mask: (B, N) 1 = masked.
    target = patchify(imgs, p); if norm_pix_loss: per patch (t - mean) / sqrt(var + eps),
    var = target.var(dim=-1, keepdim=True)   (unbiased, as in the MAE repo).
    Loss = mean over masked patches of the per-patch MSE (mean over the p*p*C features)."""
    target = patchify(imgs, p)
    if norm_pix_loss:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + eps) ** 0.5
    per_patch = ((pred - target) ** 2).mean(dim=-1)      # (B, N)
    return (per_patch * mask).sum() / mask.sum()
'''),
    code(r'''
# tests
torch.manual_seed(0)
B, C, H, W, p = 2, 3, 8, 8, 4
imgs = torch.randn(B, C, H, W, dtype=torch.float64)
N, P = (H // p) * (W // p), p * p * C
mask = torch.zeros(B, N, dtype=torch.float64)           # fixed mask (independent of random_masking)
mask[0, [1, 3]] = 1.0
mask[1, [0, 2, 3]] = 1.0
pred = torch.randn(B, N, P, dtype=torch.float64, requires_grad=True)
loss = mae_loss(pred, imgs, mask, p)
# loop reference
t = patchify(imgs, p)
num, den = 0.0, 0.0
for b in range(B):
    for n in range(N):
        if mask[b, n] == 1:
            tt = (t[b, n] - t[b, n].mean()) / torch.sqrt(t[b, n].var() + 1e-6)
            num += ((pred[b, n] - tt) ** 2).mean()
            den += 1
assert close(loss, num / den)
# visible patches are ignored: zero gradient and changing them does not change the loss
loss.backward()
vis = mask == 0
assert torch.all(pred.grad[vis] == 0), "visible patches must get zero gradient"
pred2 = pred.detach().clone()
pred2[vis] += 100.0
assert close(mae_loss(pred2, imgs, mask, p), loss.detach())
# perfect prediction of the normalized target -> 0
tn = (t - t.mean(-1, keepdim=True)) / torch.sqrt(t.var(-1, keepdim=True) + 1e-6)
assert mae_loss(tn, imgs, mask, p).item() < 1e-20
# norm_pix_loss is invariant to per-patch affine brightness changes of the target (approximately, via eps)
assert close(mae_loss(tn, 3.0 * imgs + 5.0, mask, p), torch.tensor(0.0, dtype=torch.float64), atol=1e-6)
print("✅ mae_loss")
'''),

    # ------------------------------------------------------------------ 3
    md(r'''
## 3. Swin: window attention, relative position bias, shifted windows

> **Interviewer:** "Global attention over a 56×56 feature map is too expensive. Implement Swin-style window attention."
> **Follow-ups:** "Windows never talk to each other — fix that." (shifted windows) → "After the cyclic shift, some windows contain pixels from opposite image borders. Build the mask." → "How is the relative position bias indexed?"

**Notation.** Feature map $(B,H,W,C)$, window side $M$ (with $M\mid H$, $M\mid W$), $n_W=\frac{H}{M}\cdot\frac{W}{M}$ windows per image, $L=M^2$ tokens per window, shift $s$ (Swin uses $s=\lfloor M/2\rfloor$).

**Window partition**: $(B, H, W, C) \to (B, \tfrac{H}{M}, M, \tfrac{W}{M}, M, C) \xrightarrow{\text{permute}(0,1,3,2,4,5)} (B, \tfrac{H}{M}, \tfrac{W}{M}, M, M, C)\to(B\cdot n_W, M, M, C)$. Windows are ordered batch-major, then row-major. Pixel $(y,x)$ goes to window $(\lfloor y/M\rfloor,\lfloor x/M\rfloor)$ at in-window position $(y\bmod M, x\bmod M)$.

**Cost.** Global attention on $HW$ tokens: score and $PV$ matmuls cost $2\cdot 2(HW)^2C$ FLOPs. Window attention: $n_W$ independent problems of size $M^2$, $n_W\cdot 4(M^2)^2C=4\,HW\,M^2C$ FLOPs. Ratio $M^2/(HW)$: for a $56\times56$ map and $M=7$ that is $49/3136=1/64$. Both add the same $O(HWC^2)$ projection cost. The price: tokens in different windows never interact within one layer.

**Relative position bias**: the relative offset between two tokens in a window is $(\Delta y, \Delta x) \in [-(M-1), M-1]^2$, giving $(2M-1)^2$ cases, each with one learnable scalar per head. Swin's index:
$$\text{idx}(i, j) = (\Delta y + M - 1)(2M - 1) + (\Delta x + M - 1),\quad \Delta = c_i - c_j\ (\text{query} - \text{key})$$
Why this is a bijection onto $\{0,\dots,(2M-1)^2-1\}$: adding $M-1$ maps each component to $a=\Delta y+M-1$, $b=\Delta x+M-1\in\{0,\dots,2M-2\}$, i.e. a "digit" in base $2M-1$; $a(2M-1)+b$ is the two-digit base-$(2M-1)$ number, and every pair $(a,b)$ gives a distinct number (division with remainder recovers $a$ and $b$). Swapping query and key negates $\Delta$, so $\text{idx}(i,j)+\text{idx}(j,i)=2\big((M-1)(2M-1)+(M-1)\big)$ (tested).
`bias = table[idx.view(-1)].view(M², M², heads).permute(2, 0, 1)` is added to the logits.

**Shifted windows**: the next layer applies `torch.roll(x, (-s, -s), dims=(1, 2))` to the feature map, then does the usual window partition. In original coordinates this is the same as partitioning with the window grid offset by $s$.
- **Why this connects windows.** With $s=M/2$, an interior shifted window covers one quadrant from each of four neighbouring regular windows. So in two consecutive layers (regular, then shifted), a token can receive information from any token of the $2\times2$ group of regular windows around it; stacking pairs of layers grows the receptive field by about $M/2$ per side per pair, like a CNN.
- **Why a mask is needed.** After the cyclic roll, windows in the last window-row/column contain pixels that wrapped around from the opposite border; they are not neighbours in the image and **must not attend to each other**. Construction (original Swin): in the rolled frame label the 3×3 regions via `slice(0, -M), slice(-M, -s), slice(-s, None)` on each axis (the last slice is exactly the wrapped rows/columns); after partition, put `-100` where `region_i != region_j` in the same window, 0 elsewhere, and finally `roll(+s, +s)` back.
- **Exactness.** With the mask, every window computes attention among exactly the tokens that would form one (possibly smaller) window of the offset grid, so rolled attention equals attention over the offset partition; the test checks this against dense attention with an explicit mask in original coordinates. $-100$ instead of $-\infty$ is safe here: every token shares its own region, so no row is fully masked, and a masked entry's weight relative to an allowed one is $e^{(s_{\text{masked}}-s_{\text{allowed}})-100}$, which is $\approx4\times10^{-44}$ times $e^{\text{logit gap}}$: negligible as long as logits within a window differ by much less than 100 (true in practice).

> 🗣️ **How to say it in the interview (English narration)**
> "Window attention is just a reshape: I split H and W into blocks of M, permute so the two window-grid axes come first, and fold them into the batch. For cross-window communication, the next layer cyclically shifts by half a window. That creates windows whose tokens came from opposite borders, so I label the shifted image into nine regions, partition the label map the same way, and add minus a hundred wherever two tokens in a window carry different labels. Then I roll back."

**Exercise 3a**: `window_partition` / `window_reverse` (inverses of each other).
'''),
    ex(r'''
def window_partition(x, M):
    """x: (B, H, W, C), H and W divisible by M -> (B * H//M * W//M, M, M, C).
    Windows ordered batch-major, then row-major over the window grid."""
    # TODO
    raise NotImplementedError


def window_reverse(windows, M, H, W):
    """windows: (B * H//M * W//M, M, M, C) -> (B, H, W, C). Exact inverse of window_partition."""
    # TODO
    raise NotImplementedError
''', r'''
def window_partition(x, M):
    """x: (B, H, W, C), H and W divisible by M -> (B * H//M * W//M, M, M, C).
    Windows ordered batch-major, then row-major over the window grid."""
    B, H, W, C = x.shape
    assert H % M == 0 and W % M == 0
    x = x.view(B, H // M, M, W // M, M, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, M, M, C)


def window_reverse(windows, M, H, W):
    """windows: (B * H//M * W//M, M, M, C) -> (B, H, W, C). Exact inverse of window_partition."""
    C = windows.shape[-1]
    B = windows.shape[0] // ((H // M) * (W // M))
    x = windows.view(B, H // M, W // M, M, M, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)
'''),
    code(r'''
# tests
x = torch.randn(2, 8, 12, 3)
w = window_partition(x, 4)
assert w.shape == (2 * 2 * 3, 4, 4, 3)
assert same_values(w[0], x[0, 0:4, 0:4]) and same_values(w[1], x[0, 0:4, 4:8]), "row-major windows"
assert same_values(w[3], x[0, 4:8, 0:4]) and same_values(w[6], x[1, 0:4, 0:4]), "batch-major"
assert same_values(window_reverse(w, 4, 8, 12), x), "window_reverse must invert window_partition"
print("✅ window_partition / window_reverse")
'''),
    md(r'''
**Exercise 3b**: `relative_position_index(M)` -- exactly identical to the official Swin implementation: `coords = stack(meshgrid(arange(M), arange(M), indexing='ij'))` → flatten → `rel = c[:, :, None] - c[:, None, :]` → add `(M-1)` to each of the two components, multiply the row component by `(2M-1)` → sum.
'''),
    ex(r'''
def relative_position_index(M):
    """Returns (M*M, M*M) long. Entry [i, j] (query i, key j, both flattened row-major in an MxM window) =
    (dy + M - 1) * (2M - 1) + (dx + M - 1), where (dy, dx) = coord_i - coord_j. Values in [0, (2M-1)^2)."""
    # TODO
    raise NotImplementedError
''', r'''
def relative_position_index(M):
    """Returns (M*M, M*M) long. Entry [i, j] (query i, key j, both flattened row-major in an MxM window) =
    (dy + M - 1) * (2M - 1) + (dx + M - 1), where (dy, dx) = coord_i - coord_j. Values in [0, (2M-1)^2)."""
    coords = torch.stack(torch.meshgrid(torch.arange(M), torch.arange(M), indexing="ij"))  # (2, M, M)
    flat = coords.flatten(1)                                  # (2, M*M)
    rel = flat[:, :, None] - flat[:, None, :]                 # (2, M*M, M*M)
    rel = rel.permute(1, 2, 0).contiguous()                   # (M*M, M*M, 2)
    rel[:, :, 0] += M - 1
    rel[:, :, 1] += M - 1
    rel[:, :, 0] *= 2 * M - 1
    return rel.sum(-1)
'''),
    code(r'''
# tests
for M in (1, 2, 3, 4, 7):
    idx = relative_position_index(M)
    assert idx.shape == (M * M, M * M) and idx.dtype == torch.long
    assert idx.min() >= 0 and idx.max() < (2 * M - 1) ** 2
    assert idx.unique().numel() == (2 * M - 1) ** 2, "every relative offset must appear"
    center = (M - 1) * (2 * M - 1) + (M - 1)
    assert torch.all(idx.diagonal() == center), "zero offset -> center of the table"
    assert torch.all(idx + idx.T == 2 * center), "offset (i,j) is the negation of (j,i)"
# depends only on the relative offset
M = 4
idx = relative_position_index(M)
for i in range(M * M):
    for j in range(M * M):
        dy, dx = i // M - j // M, i % M - j % M
        assert idx[i, j] == (dy + M - 1) * (2 * M - 1) + (dx + M - 1)
print("✅ relative_position_index")
'''),
    md(r'''
**Exercise 3c**: `WindowAttention.forward`. `mask` (optional) is an additive mask of shape `(nW, M², M²)`, which must be broadcast to `(B, nW, heads, M², M²)`: `attn.view(B_ // nW, nW, h, L, L) + mask[None, :, None]`.
'''),
    ex(r'''
class WindowAttention(nn.Module):
    def __init__(self, dim, M, num_heads):
        super().__init__()
        self.M, self.h = M, num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.rpb_table = nn.Parameter(torch.randn((2 * M - 1) ** 2, num_heads) * 0.02)
        self.register_buffer("rel_index", relative_position_index(M), persistent=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        """x: (B_, L=M*M, C) tokens of B_ = B * nW windows (batch-major order).
        mask: None or additive (nW, L, L).
        logits = q k^T * scale + rel_pos_bias (h, L, L) [+ mask]; softmax; @ v; proj. Returns (B_, L, C)."""
        # TODO
        raise NotImplementedError
''', r'''
class WindowAttention(nn.Module):
    def __init__(self, dim, M, num_heads):
        super().__init__()
        self.M, self.h = M, num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.rpb_table = nn.Parameter(torch.randn((2 * M - 1) ** 2, num_heads) * 0.02)
        self.register_buffer("rel_index", relative_position_index(M), persistent=False)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask=None):
        """x: (B_, L=M*M, C) tokens of B_ = B * nW windows (batch-major order).
        mask: None or additive (nW, L, L).
        logits = q k^T * scale + rel_pos_bias (h, L, L) [+ mask]; softmax; @ v; proj. Returns (B_, L, C)."""
        B_, L, C = x.shape
        q, k, v = self.qkv(x).reshape(B_, L, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        attn = (q * self.scale) @ k.transpose(-2, -1)                     # (B_, h, L, L)
        bias = self.rpb_table[self.rel_index.view(-1)].view(L, L, self.h).permute(2, 0, 1)
        attn = attn + bias.unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.h, L, L) + mask[None, :, None].to(attn.dtype)
            attn = attn.view(B_, self.h, L, L)
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B_, L, C)
        return self.proj(out)
'''),
    code(r'''
# tests: no mask -> equals explicit attention with the bias gathered from the table
torch.manual_seed(0)
M, C, h = 3, 8, 2
wa = WindowAttention(C, M, h).double()
xw = torch.randn(5, M * M, C, dtype=torch.float64)
bias = wa.rpb_table[relative_position_index(M)].permute(2, 0, 1)  # (h, L, L)
assert close(wa(xw), attention_reference(wa, xw, bias=bias))
# the bias really matters: re-randomizing the table changes the result
with torch.no_grad():
    saved = wa.rpb_table.clone(); wa.rpb_table.normal_(0, 1.0)
assert not close(wa(xw), attention_reference(wa, xw, bias=bias))
with torch.no_grad():
    wa.rpb_table.copy_(saved)
print("✅ WindowAttention")
'''),
    md(r'''
**Exercise 3d**: `shifted_window_mask(H, W, M, s)` -- region id map → partition → pairwise comparison.
'''),
    ex(r'''
def shifted_window_mask(H, W, M, s, neg=-100.0, dtype=torch.float32):
    """Attention mask for shifted-window attention (shift s, 0 < s < M), in the ROLLED frame.
    Label the (H, W) map with 9 region ids using slices (0, -M), (-M, -s), (-s, None) on each axis,
    partition it into windows -> (nW, M*M), and return (nW, M*M, M*M) with 0 where ids are equal
    and `neg` where they differ."""
    # TODO
    raise NotImplementedError
''', r'''
def shifted_window_mask(H, W, M, s, neg=-100.0, dtype=torch.float32):
    """Attention mask for shifted-window attention (shift s, 0 < s < M), in the ROLLED frame.
    Label the (H, W) map with 9 region ids using slices (0, -M), (-M, -s), (-s, None) on each axis,
    partition it into windows -> (nW, M*M), and return (nW, M*M, M*M) with 0 where ids are equal
    and `neg` where they differ."""
    img = torch.zeros(1, H, W, 1)
    cnt = 0
    slices = (slice(0, -M), slice(-M, -s), slice(-s, None))
    for hs in slices:
        for ws in slices:
            img[:, hs, ws, :] = cnt
            cnt += 1
    ids = window_partition(img, M).view(-1, M * M)            # (nW, L)
    diff = ids[:, None, :] - ids[:, :, None]                  # (nW, L, L)
    mask = torch.zeros(diff.shape, dtype=dtype)
    return mask.masked_fill(diff != 0, neg)
'''),
    code(r'''
# tests: independent check via "wrapped" flags in the rolled frame
H, W, M, s = 8, 12, 4, 2
am = shifted_window_mask(H, W, M, s)
nW = (H // M) * (W // M)
assert am.shape == (nW, M * M, M * M)
r = torch.arange(H)[:, None].expand(H, W)
c = torch.arange(W)[None, :].expand(H, W)
wrap = torch.stack([(r >= H - s), (c >= W - s)], -1).float()   # pixels that came from the opposite border
wf = window_partition(wrap[None], M).view(nW, M * M, 2)
same = (wf[:, :, None, :] == wf[:, None, :, :]).all(-1)
assert same_values(am == 0, same), "mask must block exactly the cross-region pairs"
# interior windows (not in last window row/col) are fully unmasked
assert torch.all(am[0] == 0)
# the bottom-right window has 4 regions
assert (wf[-1].unique(dim=0)).shape[0] == 4
print("✅ shifted_window_mask")
'''),
    md(r'''
**Exercise 3e**: the complete (shifted) window attention: roll → partition → `WindowAttention(mask)` → reverse → roll back. The test checks it element by element against a reference implementation of **dense attention + block mask** (explicitly constructing, in the original coordinate system, the bool mask of "same window and same region" and the relative bias).
'''),
    ex(r'''
def swin_attention(x, attn, M, shift):
    """x: (B, H, W, C); attn: WindowAttention; shift: 0 (regular windows) or s in (0, M).
    If shift > 0: roll by (-s, -s) on (H, W), use shifted_window_mask, and roll back by (+s, +s) at the end.
    Returns (B, H, W, C)."""
    # TODO
    raise NotImplementedError
''', r'''
def swin_attention(x, attn, M, shift):
    """x: (B, H, W, C); attn: WindowAttention; shift: 0 (regular windows) or s in (0, M).
    If shift > 0: roll by (-s, -s) on (H, W), use shifted_window_mask, and roll back by (+s, +s) at the end.
    Returns (B, H, W, C)."""
    B, H, W, C = x.shape
    if shift > 0:
        x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
        mask = shifted_window_mask(H, W, M, shift, dtype=x.dtype).to(x.device)
    else:
        mask = None
    win = window_partition(x, M).view(-1, M * M, C)
    out = attn(win, mask=mask)
    out = window_reverse(out.view(-1, M, M, C), M, H, W)
    if shift > 0:
        out = torch.roll(out, shifts=(shift, shift), dims=(1, 2))
    return out
'''),
    code(r'''
# tests
def dense_swin_reference(x, wa, M, s):
    """Dense attention over all H*W tokens with an explicit bool mask (same shifted window AND same region)
    and the relative-position bias computed from ORIGINAL coordinates."""
    B, H, W, C = x.shape
    L = H * W
    ys, xs = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    ys, xs = ys.flatten(), xs.flatten()
    ry, rx = (ys - s) % H, (xs - s) % W                          # position in the rolled frame
    win = (ry // M) * (W // M) + rx // M
    def region(rv, S):
        return torch.where(rv < S - M, 0, torch.where(rv < S - s, 1, 2)) if s > 0 else torch.zeros_like(rv)
    reg = region(ry, H) * 3 + region(rx, W)
    allowed = (win[:, None] == win[None]) & (reg[:, None] == reg[None])
    dy = (ys[:, None] - ys[None]).clamp(-(M - 1), M - 1)        # clamp only matters for disallowed pairs
    dx = (xs[:, None] - xs[None]).clamp(-(M - 1), M - 1)
    idx = (dy + M - 1) * (2 * M - 1) + (dx + M - 1)
    bias = wa.rpb_table[idx].permute(2, 0, 1)                   # (h, L, L)
    out = attention_reference(wa, x.reshape(B, L, C), allowed=allowed, bias=bias)
    return out.reshape(B, H, W, C)

torch.manual_seed(0)
H, W, M, C = 8, 8, 4, 8
wa = WindowAttention(C, M, 2).double()
x = torch.randn(2, H, W, C, dtype=torch.float64)
# roll / unroll is identity
assert same_values(torch.roll(torch.roll(x, (-2, -2), (1, 2)), (2, 2), (1, 2)), x)
for s in (0, 2):
    out = swin_attention(x, wa, M, s)
    assert out.shape == x.shape
    assert close(out, dense_swin_reference(x, wa, M, s), atol=1e-10), f"mismatch for shift={s}"
# shifted windows really mix information across regular-window borders
y0 = swin_attention(x, wa, M, 0); y2 = swin_attention(x, wa, M, 2)
xp = x.clone(); xp[:, 3, 3] += 1.0                     # pixel in regular window (0,0)
assert close(swin_attention(xp, wa, M, 0)[:, 4, 4], y0[:, 4, 4]), "regular windows are isolated"
assert not close(swin_attention(xp, wa, M, 2)[:, 4, 4], y2[:, 4, 4]), "shifted window crosses the border"
print("✅ swin_attention == dense block-masked attention")
'''),

    # ------------------------------------------------------------------ 4
    md(r'''
## 4. DiT block (adaLN-Zero) + tiny DiT

> **Interviewer:** "Implement a DiT block conditioned on timestep and class label."
> **Follow-ups:** "Why initialize the modulation to zero? What does the block compute at init?" → "Will gradients ever reach the adaLN weights if they start at zero?" → "Write the final layer and unpatchify back to `(B, C, H, W)`." → "Alternatives to adaLN for conditioning?"

The conditioning vector is $c = \mathrm{MLP}(\mathrm{sinusoidal}(t)) + \mathrm{Emb}(y)$ ($y$ has one extra null class for CFG dropout).
Each block: `adaLN_modulation = Sequential(SiLU, Linear(D, 6D))`, chunked into
`shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp` (**in this order**), and then
$$x \leftarrow x + g_1 \odot \mathrm{Attn}\big(\mathrm{LN}(x)(1 + \gamma_1) + \beta_1\big),\qquad x \leftarrow x + g_2 \odot \mathrm{MLP}\big(\mathrm{LN}(x)(1 + \gamma_2) + \beta_2\big)$$
The LN has no affine (`elementwise_affine=False`) -- the affine is produced by the condition.

**Notation.** $x\in\mathbb R^{B\times L\times D}$ tokens, $c\in\mathbb R^{B\times D}$ condition, $\gamma,\beta,g\in\mathbb R^{B\times D}$ (scale, shift, gate) broadcast over the $L$ tokens, $\odot$ elementwise. $\mathrm{LN}$ normalizes each token over its $D$ features.

**adaLN-Zero**: the weight and bias of that last `Linear(D, 6D)` are all zero, and the final layer's `linear` is zero too. In the DiT paper it beats adaLN / cross-attn / in-context in FID.

**Claim 1 (identity at init).** Every block computes $x\mapsto x$ exactly and the network output is exactly 0.
*Proof.* The modulation is $\mathrm{Linear}(\mathrm{SiLU}(c))=0\cdot\mathrm{SiLU}(c)+0=0$, so $\gamma_1=\beta_1=g_1=\gamma_2=\beta_2=g_2=0$ for every input. Then $x+g_1\odot\mathrm{Attn}(\cdot)=x+0=x$ (the attention output is finite, and $0\cdot a=0$ exactly in floating point for finite $a$), likewise for the MLP branch. The final layer outputs $0\cdot h+0=0$. $\square$ (The test checks bit-exact equality.)
Why this helps: the deep network starts as a well-conditioned map (each residual branch is switched off), training begins from "do nothing", and each block's contribution is scaled up by its gate only as far as the loss asks for it, the same idea as zero-initializing the last BN $\gamma$ of each ResNet block.

**Claim 2 (how gradients flow in; a classic follow-up).** With plain SGD:
1. *1st backward.* Let $\delta=\partial\mathcal L/\partial(\text{output})$. The final linear $y=W_fh+b_f$ gets $\partial\mathcal L/\partial W_f=\delta h^\top\ne0$ and $\partial\mathcal L/\partial b_f=\delta\ne0$. Everything upstream receives $\partial\mathcal L/\partial h=W_f^\top\delta=0$, so all other parameters get exactly zero gradient.
2. *2nd backward* (after one step, $W_f\neq0$). Now $\partial\mathcal L/\partial x\neq0$ at the blocks' outputs. For the attention branch $x_{\text{out}}=x+g_1\odot a$ with $a=\mathrm{Attn}(\cdot)$: $\partial\mathcal L/\partial g_1=\sum_{\text{tokens}}a\odot\partial\mathcal L/\partial x_{\text{out}}\neq0$, so the **gate** rows of the modulation weight get gradient. But $\partial\mathcal L/\partial a=g_1\odot\partial\mathcal L/\partial x_{\text{out}}=0$, so nothing reaches $\gamma_1,\beta_1$ or the attention weights.
3. *3rd backward* (gates now nonzero): $\partial\mathcal L/\partial a\neq0$, and shift/scale rows and the attention/MLP weights receive gradient.

So the zero init is **not** a dead saddle: the zeros are unblocked one layer of the product at a time. It is the same reasoning as LoRA's $B=0$ (Section 8); the test below checks steps 1–3 exactly.

**Other ways to condition (conceptual)**:
- **In-context conditioning**: concatenate the embeddings of $t$ and $y$ into the sequence as extra tokens and drop them at the end -- zero extra parameters, but the condition can only affect each token indirectly through attention.
- **Cross-attention**: add to each block an attention layer with `q = image tokens, k/v = condition tokens` -- suitable for **sequence-type** conditions (text, multi-frame action sequences), about +15% FLOPs.
- **adaLN**: suitable for **global vector** conditions ($t$, class, a single action); every token is modulated directly, with almost no extra FLOPs. In world models, per-frame action usually uses adaLN (per-frame modulation, see Section 6).

> 🗣️ **How to say it in the interview (English narration)**
> "The conditioning vector goes through SiLU and a linear layer to six D-dimensional vectors: shift, scale and gate for attention and for the MLP. LayerNorm has no affine parameters, the shift and scale come from the condition, and the gate multiplies the residual branch. I zero-initialize that linear layer, so each block is exactly the identity at init and the whole network starts as a well-behaved function; the gates get gradient as soon as the output layer moves away from zero."
'''),
    code(r'''
def timestep_embedding(t, dim, max_period=10000):
    """t: (B,) float/int -> (B, dim) sinusoidal embedding [cos | sin] (DiT / ADM convention)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / half)
    args = t.to(torch.float64)[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def modulate(x, shift, scale):
    """x: (B, L, D); shift/scale: (B, D) (broadcast over tokens) or (B, L, D) (per-token)."""
    if shift.dim() == x.dim() - 1:
        shift, scale = shift.unsqueeze(1), scale.unsqueeze(1)
    return x * (1 + scale) + shift
'''),
    ex(r'''
class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        """norm1/norm2: LayerNorm(dim, elementwise_affine=False, eps=1e-6); attn: Attention; mlp: Mlp;
        adaLN_modulation: Sequential(SiLU(), Linear(dim, 6*dim)) with the Linear ZERO-initialized (weight and bias)."""
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, c):
        """x: (B, L, D), c: (B, D) -> (B, L, D).
        chunk order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp."""
        # TODO
        raise NotImplementedError
''', r'''
class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        """norm1/norm2: LayerNorm(dim, elementwise_affine=False, eps=1e-6); attn: Attention; mlp: Mlp;
        adaLN_modulation: Sequential(SiLU(), Linear(dim, 6*dim)) with the Linear ZERO-initialized (weight and bias)."""
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        """x: (B, L, D), c: (B, D) -> (B, L, D).
        chunk order: shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp."""
        sh1, sc1, g1, sh2, sc2, g2 = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), sh1, sc1))
        x = x + g2.unsqueeze(1) * self.mlp(modulate(self.norm2(x), sh2, sc2))
        return x
'''),
    code(r'''
# tests
torch.manual_seed(0)
blk = DiTBlock(32, 4).double()
x = torch.randn(2, 6, 32, dtype=torch.float64)
c = torch.randn(2, 32, dtype=torch.float64)
assert same_values(blk(x, c), x), "adaLN-Zero block must be the exact identity at init"
# after perturbing the modulation, the conditioning matters per sample
with torch.no_grad():
    blk.adaLN_modulation[-1].weight.normal_(0, 0.1)
y = blk(x, c)
assert not close(y, x)
assert close(blk(x[:1], c[:1]), y[:1]), "per-sample conditioning, no batch mixing"
# explicit reference for the documented chunk order (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
sh1, sc1, g1, sh2, sc2, g2 = blk.adaLN_modulation(c).chunk(6, dim=-1)
h_ref = x + g1[:, None] * blk.attn(blk.norm1(x) * (1 + sc1[:, None]) + sh1[:, None])
y_ref = h_ref + g2[:, None] * blk.mlp(blk.norm2(h_ref) * (1 + sc2[:, None]) + sh2[:, None])
assert close(y, y_ref), "modulation chunk order / formula mismatch"
c2 = c.clone(); c2[1] += 1.0
y2 = blk(x, c2)
assert close(y2[0], y[0]) and not close(y2[1], y[1])
print("✅ DiTBlock")
'''),
    md(r'''
**Exercise 4b**: `FinalLayer` (adaLN shift/scale + zero-init linear to $p^2 C_{out}$) and `unpatchify` (the inverse of `patchify`, feature order `(p_row, p_col, c)`).
'''),
    ex(r'''
class FinalLayer(nn.Module):
    def __init__(self, dim, p, out_ch):
        """norm_final: LayerNorm(dim, elementwise_affine=False, eps=1e-6);
        adaLN_modulation: Sequential(SiLU(), Linear(dim, 2*dim)) zero-init; linear: Linear(dim, p*p*out_ch) zero-init."""
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, c):
        """x: (B, N, D), c: (B, D) -> (B, N, p*p*out_ch). chunk order: shift, scale."""
        # TODO
        raise NotImplementedError


def unpatchify(x, p, C, H, W):
    """x: (B, N=(H/p)*(W/p), p*p*C) with features ordered (p_row, p_col, c) -> (B, C, H, W).
    Inverse of patchify(imgs, p)."""
    # TODO
    raise NotImplementedError
''', r'''
class FinalLayer(nn.Module):
    def __init__(self, dim, p, out_ch):
        """norm_final: LayerNorm(dim, elementwise_affine=False, eps=1e-6);
        adaLN_modulation: Sequential(SiLU(), Linear(dim, 2*dim)) zero-init; linear: Linear(dim, p*p*out_ch) zero-init."""
        super().__init__()
        self.norm_final = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.linear = nn.Linear(dim, p * p * out_ch)
        for lin in (self.adaLN_modulation[-1], self.linear):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, c):
        """x: (B, N, D), c: (B, D) -> (B, N, p*p*out_ch). chunk order: shift, scale."""
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


def unpatchify(x, p, C, H, W):
    """x: (B, N=(H/p)*(W/p), p*p*C) with features ordered (p_row, p_col, c) -> (B, C, H, W).
    Inverse of patchify(imgs, p)."""
    B = x.shape[0]
    h, w = H // p, W // p
    assert x.shape[1] == h * w
    x = x.reshape(B, h, w, p, p, C)
    x = torch.einsum("nhwpqc->nchpwq", x)
    return x.reshape(B, C, H, W)
'''),
    code(r'''
# tests
imgs = torch.randn(2, 3, 8, 12)
assert same_values(unpatchify(patchify(imgs, 4), 4, 3, 8, 12), imgs), "unpatchify must invert patchify"
assert same_values(unpatchify(patchify(imgs, 2), 2, 3, 8, 12), imgs)
fl = FinalLayer(16, 2, 4)
out = fl(torch.randn(3, 5, 16), torch.randn(3, 16))
assert out.shape == (3, 5, 2 * 2 * 4) and torch.all(out == 0), "zero-init final layer outputs zeros"
print("✅ FinalLayer / unpatchify")
'''),
    md(r'''
**Exercise 4c**: tiny DiT forward: latent $(B, C, H, W)$ + $t$ + $y$ → $(B, C, H, W)$ (predicting $\epsilon$ or the flow-matching velocity; the shape is the same).
'''),
    ex(r'''
class TinyDiT(nn.Module):
    def __init__(self, in_ch=4, img=8, p=2, dim=64, depth=2, heads=4, num_classes=10, freq_dim=64):
        super().__init__()
        self.p, self.in_ch, self.freq_dim = p, in_ch, freq_dim
        N = (img // p) ** 2
        self.x_embed = nn.Conv2d(in_ch, dim, kernel_size=p, stride=p)
        self.pos_embed = nn.Parameter(torch.randn(1, N, dim) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embed = nn.Embedding(num_classes + 1, dim)   # last index = null class (CFG dropout)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.final = FinalLayer(dim, p, in_ch)

    def forward(self, x, t, y):
        """x: (B, C, H, W) latents, t: (B,) timesteps, y: (B,) long labels -> (B, C, H, W).
        tokens = x_embed(x) flattened + pos_embed; c = t_mlp(timestep_embedding(t, freq_dim)) + y_embed(y)
        (cast the timestep embedding to x.dtype); blocks; final layer; unpatchify."""
        # TODO
        raise NotImplementedError
''', r'''
class TinyDiT(nn.Module):
    def __init__(self, in_ch=4, img=8, p=2, dim=64, depth=2, heads=4, num_classes=10, freq_dim=64):
        super().__init__()
        self.p, self.in_ch, self.freq_dim = p, in_ch, freq_dim
        N = (img // p) ** 2
        self.x_embed = nn.Conv2d(in_ch, dim, kernel_size=p, stride=p)
        self.pos_embed = nn.Parameter(torch.randn(1, N, dim) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embed = nn.Embedding(num_classes + 1, dim)   # last index = null class (CFG dropout)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads) for _ in range(depth)])
        self.final = FinalLayer(dim, p, in_ch)

    def forward(self, x, t, y):
        """x: (B, C, H, W) latents, t: (B,) timesteps, y: (B,) long labels -> (B, C, H, W).
        tokens = x_embed(x) flattened + pos_embed; c = t_mlp(timestep_embedding(t, freq_dim)) + y_embed(y)
        (cast the timestep embedding to x.dtype); blocks; final layer; unpatchify."""
        B, C, H, W = x.shape
        tok = self.x_embed(x).flatten(2).transpose(1, 2) + self.pos_embed   # (B, N, D)
        c = self.t_mlp(timestep_embedding(t, self.freq_dim).to(x.dtype)) + self.y_embed(y)
        for blk in self.blocks:
            tok = blk(tok, c)
        out = self.final(tok, c)                                              # (B, N, p*p*C)
        return unpatchify(out, self.p, self.in_ch, H, W)
'''),
    code(r'''
# tests
torch.manual_seed(0)
dit = TinyDiT(in_ch=4, img=8, p=2, dim=32, depth=2, heads=4, num_classes=5).double()
x = torch.randn(3, 4, 8, 8, dtype=torch.float64)
t = torch.tensor([0, 500, 999])
y = torch.tensor([0, 3, 5])                     # 5 = null class
# blocks are identity at init (check every block via forward hooks)
seen = []
hooks = [b.register_forward_hook(lambda m, inp, out: seen.append(same_values(inp[0], out))) for b in dit.blocks]
out = dit(x, t, y)
for hk in hooks:
    hk.remove()
assert seen == [True, True], "every DiT block must be identity at init"
assert out.shape == x.shape and torch.all(out == 0), "adaLN-Zero DiT outputs exactly zero at init"

# how gradients enter an adaLN-Zero network (plain SGD, no weight decay)
opt = torch.optim.SGD(dit.parameters(), lr=0.5)
target = torch.randn_like(x)
def grads_after_backward():
    opt.zero_grad()
    F.mse_loss(dit(x, t, y), target).backward()
    W = dit.blocks[0].adaLN_modulation[-1].weight.grad      # (6D, D)
    D = W.shape[1]
    return (dit.final.linear.weight.grad.abs().sum().item(),
            W[2 * D:3 * D].abs().sum().item(),                 # gate_msa rows
            W[0:2 * D].abs().sum().item())                     # shift_msa / scale_msa rows
g_final, g_gate, g_shift = grads_after_backward()
assert g_final > 0 and g_gate == 0 and g_shift == 0, "step 1: only the final linear gets gradient"
opt.step()
g_final, g_gate, g_shift = grads_after_backward()
assert g_gate > 0 and g_shift == 0, "step 2: gates get gradient, shift/scale still blocked by gate=0"
opt.step()
g_final, g_gate, g_shift = grads_after_backward()
assert g_gate > 0 and g_shift > 0, "step 3: all adaLN rows receive gradient"
print("✅ TinyDiT (identity at init, output shape, gradient flow into adaLN)")
'''),

    # ------------------------------------------------------------------ 5
    md(r'''
## 5. Video Transformer: divided space-time attention, FLOPs, 3D RoPE

> **Interviewer:** "You have video tokens `(B, T, N, D)` — T frames, N patches per frame. Full attention over T·N tokens is too expensive. Implement factorized space-time attention."
> **Follow-ups:** "Make the temporal part causal for autoregressive generation." → "Show me it equals full attention with some mask." → "What's the cost of each?" → "How do you encode position in 3D with RoPE?"

**Divided attention (TimeSformer)**:
- spatial: attend within each frame -- `(B, T, N, D) → (B·T, N, D)`, a direct `reshape` (T and N are adjacent, no permute needed).
- temporal: attend across time at the same spatial position -- `permute(0, 2, 1, 3) → (B, N, T, D) → (B·N, T, D)`, then permute back afterwards (**after the permute use reshape, not view**, because the tensor is non-contiguous).
- equivalence: flatten tokens by $(t, n)$ into a sequence of length $T\cdot N$; spatial = full attention + mask $[t_i = t_j]$; temporal = mask $[n_i = n_j]$; causal temporal adds $[t_j \le t_i]$.

**FLOPs, derived.** Count only the two attention matmuls (the projections and MLP are per-token and do not depend on how tokens are grouped). For one sequence of length $L$ with total width $D$ (summed over heads), $QK^\top$ is $(L\times D)(D\times L)$: $L^2D$ multiply-adds $=2L^2D$ FLOPs, and $PV$ is another $2L^2D$, so one sequence costs $4L^2D$.
- full: one sequence of $L=TN$: $4(TN)^2D$.
- spatial: $T$ sequences of length $N$: $T\cdot4N^2D$. temporal: $N$ sequences of length $T$: $N\cdot4T^2D$.
$$\text{full} = 4 (TN)^2 D,\qquad \text{divided} = 4TN^2D + 4NT^2D=4TN(N+T)D,\qquad \frac{\text{divided}}{\text{full}} = \frac{4TN(N+T)D}{4T^2N^2D}=\frac{N + T}{TN}=\frac1T+\frac1N.$$
Example: $T=16, N=256$: ratio $272/4096$, about 15× cheaper. Caveats: (1) a divided block has two attention layers, each with its own QKV/output projections, so the per-token projection cost ($8D^2$ FLOPs per token per attention layer) doubles; (2) information needs two hops to get from $(t, n)$ to $(t', n')$ with $t\ne t'$ and $n\ne n'$ (weaker per layer; stacking layers recovers full connectivity).

**3D axial RoPE.** Split the head dim $D_h=d_t+d_h+d_w$ (each even) into three segments; segment one is a 1D RoPE (rotate-half, Chapter 10) driven by the $t$ coordinate, segment two by $h$, segment three by $w$. For a token at $p=(t,h,w)$ the rotation is block-diagonal, $R(p)=\mathrm{diag}\big(R^{(d_t)}_t,R^{(d_h)}_h,R^{(d_w)}_w\big)$. Using the 1D result $R_m^\top R_n=R_{n-m}$ in each block,
$$\langle R(p)q,R(p')k\rangle=q^\top R(p)^\top R(p')k=\sum_{\text{axis}\in\{t,h,w\}}q_{\text{axis}}^\top R^{(d_{\text{axis}})}_{p'_{\text{axis}}-p_{\text{axis}}}k_{\text{axis}},$$
which depends only on the offset $p'-p$ (proved per block, summed). Consequences: scores are invariant to a common shift in $t$, $h$ and $w$ (tested), a cached key rotated with its own absolute position stays valid when a sliding window drops old frames, and the encoding can be evaluated at more frames or larger grids than seen in training (whether quality holds there is an empirical question).

> 🗣️ **How to say it in the interview (English narration)**
> "For spatial attention I fold time into the batch — a plain reshape to B·T by N by D. For temporal attention I permute so the spatial index sits next to batch, fold that in, and attend over T — with a causal mask for autoregressive generation. Each is equivalent to full attention over all T·N tokens with a block mask, and the cost drops from four (TN)² D to four TN(N+T) D. For positions I split the head dimension into three chunks and apply 1D RoPE to each with the t, h and w coordinate, so scores depend only on relative offsets."

**Exercise 5a**: `spatial_attention` / `temporal_attention`.
'''),
    ex(r'''
def spatial_attention(x, attn):
    """x: (B, T, N, D) -> (B, T, N, D): each frame attends within itself (fold T into batch)."""
    # TODO
    raise NotImplementedError


def temporal_attention(x, attn, causal=False):
    """x: (B, T, N, D) -> (B, T, N, D): each spatial location n attends over time.
    (B, T, N, D) -> (B, N, T, D) -> (B*N, T, D); causal=True: frame t attends to t' <= t."""
    # TODO
    raise NotImplementedError
''', r'''
def spatial_attention(x, attn):
    """x: (B, T, N, D) -> (B, T, N, D): each frame attends within itself (fold T into batch)."""
    B, T, N, D = x.shape
    return attn(x.reshape(B * T, N, D)).reshape(B, T, N, D)


def temporal_attention(x, attn, causal=False):
    """x: (B, T, N, D) -> (B, T, N, D): each spatial location n attends over time.
    (B, T, N, D) -> (B, N, T, D) -> (B*N, T, D); causal=True: frame t attends to t' <= t."""
    B, T, N, D = x.shape
    y = x.permute(0, 2, 1, 3).reshape(B * N, T, D)
    y = attn(y, is_causal=causal)
    return y.reshape(B, N, T, D).permute(0, 2, 1, 3)
'''),
    code(r'''
# tests: equivalence with full attention over T*N tokens + block mask
torch.manual_seed(0)
B, T, N, D = 2, 3, 5, 8
att = Attention(D, 2).double()
x = torch.randn(B, T, N, D, dtype=torch.float64)
tid = torch.arange(T).repeat_interleave(N)      # token (t, n) flattened t-major
nid = torch.arange(N).repeat(T)
flat = x.reshape(B, T * N, D)
m_sp = tid[:, None] == tid[None]
m_tm = nid[:, None] == nid[None]
m_tc = m_tm & (tid[None] <= tid[:, None])
assert close(spatial_attention(x, att), att(flat, attn_mask=m_sp).reshape(B, T, N, D))
assert close(temporal_attention(x, att), att(flat, attn_mask=m_tm).reshape(B, T, N, D))
assert close(temporal_attention(x, att, causal=True), att(flat, attn_mask=m_tc).reshape(B, T, N, D))
# causality: perturbing the last frame cannot change earlier frames
xp = x.clone(); xp[:, -1] += 1.0
a, b = temporal_attention(x, att, True), temporal_attention(xp, att, True)
assert close(a[:, :-1], b[:, :-1]) and not close(a[:, -1], b[:, -1])
# divided block (temporal then spatial) is NOT the same as full attention (just documenting)
div = spatial_attention(temporal_attention(x, att), att)
assert not close(div, att(flat).reshape(B, T, N, D))
print("✅ spatial / temporal attention == block-masked full attention")
'''),
    md(r'''
**Exercise 5b**: `attn_flops(T, N, D, mode)`; the test uses `torch.utils.flop_counter.FlopCounterMode` to cross-check on explicit matmuls.
'''),
    ex(r'''
def attn_flops(T, N, D, mode):
    """FLOPs of the two attention matmuls (QK^T and AV), counting 2 FLOPs per multiply-add,
    summed over all heads (total width D). mode in {"full", "spatial", "temporal", "divided"}.
    full: one sequence of length T*N; spatial: T sequences of length N; temporal: N sequences of length T;
    divided = spatial + temporal. Return an int."""
    # TODO
    raise NotImplementedError
''', r'''
def attn_flops(T, N, D, mode):
    """FLOPs of the two attention matmuls (QK^T and AV), counting 2 FLOPs per multiply-add,
    summed over all heads (total width D). mode in {"full", "spatial", "temporal", "divided"}.
    full: one sequence of length T*N; spatial: T sequences of length N; temporal: N sequences of length T;
    divided = spatial + temporal. Return an int."""
    def one(num_seq, L):
        return num_seq * 2 * (2 * L * L * D)     # two matmuls, each L*L*D MACs
    if mode == "full":
        return one(1, T * N)
    if mode == "spatial":
        return one(T, N)
    if mode == "temporal":
        return one(N, T)
    if mode == "divided":
        return one(T, N) + one(N, T)
    raise ValueError(mode)
'''),
    code(r'''
# tests
from torch.utils.flop_counter import FlopCounterMode

def measured(num_seq, L, D):
    q = torch.randn(num_seq, L, D); k = torch.randn(num_seq, L, D); v = torch.randn(num_seq, L, D)
    with FlopCounterMode(display=False) as fc:
        (q @ k.transpose(-2, -1)).softmax(-1) @ v
    return fc.get_total_flops()

T, N, D = 4, 6, 8
assert attn_flops(T, N, D, "full") == measured(1, T * N, D)
assert attn_flops(T, N, D, "spatial") == measured(T, N, D)
assert attn_flops(T, N, D, "temporal") == measured(N, T, D)
for T, N in [(16, 256), (8, 64), (2, 3)]:
    full, div = attn_flops(T, N, 64, "full"), attn_flops(T, N, 64, "divided")
    assert div == 4 * T * N * (N + T) * 64
    assert abs(div / full - (N + T) / (T * N)) < 1e-12
print("speedup T=16,N=256: %.1fx" % (attn_flops(16, 256, 64, "full") / attn_flops(16, 256, 64, "divided")))
print("✅ attn_flops")
'''),
    md(r'''
**Exercise 5c**: 3D axial RoPE. Inside each segment use the **rotate-half** convention: for a $d$-dim chunk, $i \in [0, d/2)$ pairs $(i, i + d/2)$, frequency $\theta_i = \text{base}^{-2i/d}$, angle = coordinate × $\theta_i$.
'''),
    code(r'''
def video_coords(T, H, W):
    """(T*H*W, 3) integer coords (t, h, w), t-major then row-major -- matches tokens flattened from (T, H, W)."""
    t, h, w = torch.meshgrid(torch.arange(T), torch.arange(H), torch.arange(W), indexing="ij")
    return torch.stack([t, h, w], -1).reshape(-1, 3)
'''),
    ex(r'''
def rope_3d(x, pos, dims, base=10000.0):
    """x: (..., L, Dh) e.g. (B, heads, L, Dh); pos: (L, 3) coords (t, h, w); dims = (dt, dh, dw), each even,
    dt + dh + dw == Dh. x[..., :dt] is rotated by t, x[..., dt:dt+dh] by h, x[..., dt+dh:] by w.
    Within a chunk of size d: pairs (i, i + d/2), freq_i = base ** (-2i/d), angle = coord * freq_i,
    (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos). Returns the same shape/dtype as x."""
    # TODO
    raise NotImplementedError
''', r'''
def rope_3d(x, pos, dims, base=10000.0):
    """x: (..., L, Dh) e.g. (B, heads, L, Dh); pos: (L, 3) coords (t, h, w); dims = (dt, dh, dw), each even,
    dt + dh + dw == Dh. x[..., :dt] is rotated by t, x[..., dt:dt+dh] by h, x[..., dt+dh:] by w.
    Within a chunk of size d: pairs (i, i + d/2), freq_i = base ** (-2i/d), angle = coord * freq_i,
    (x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos). Returns the same shape/dtype as x."""
    assert sum(dims) == x.shape[-1] and all(d % 2 == 0 for d in dims)
    outs, start = [], 0
    for axis, d in enumerate(dims):
        xc = x[..., start:start + d]
        half = d // 2
        freqs = base ** (-torch.arange(half, dtype=x.dtype, device=x.device) * 2.0 / d)   # (half,)
        ang = pos[:, axis].to(x.dtype)[:, None] * freqs[None]                             # (L, half)
        cos, sin = ang.cos(), ang.sin()
        x1, x2 = xc[..., :half], xc[..., half:]
        outs.append(torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1))
        start += d
    return torch.cat(outs, dim=-1)
'''),
    code(r'''
# tests
torch.manual_seed(0)
dims = (4, 6, 6)
Dh = sum(dims)
pos = video_coords(3, 4, 5)
L = pos.shape[0]
q = torch.randn(2, 2, L, Dh, dtype=torch.float64)
qr = rope_3d(q, pos, dims)
assert qr.shape == q.shape
assert close(qr.norm(dim=-1), q.norm(dim=-1)), "rotation preserves norms"
assert close(rope_3d(q, torch.zeros_like(pos), dims), q), "position 0 -> identity"
# axis separation: changing only h leaves the t and w chunks untouched
p2 = pos.clone(); p2[:, 1] += 3
q2 = rope_3d(q, p2, dims)
assert close(q2[..., :4], qr[..., :4]) and close(q2[..., 10:], qr[..., 10:]) and not close(q2[..., 4:10], qr[..., 4:10])
# relative-position property: <R(p) a, R(p') b> depends only on p - p'
a = torch.randn(Dh, dtype=torch.float64)
b = torch.randn(Dh, dtype=torch.float64)
def score(pa, pb):
    ra = rope_3d(a[None], torch.tensor([pa]), dims)[0]
    rb = rope_3d(b[None], torch.tensor([pb]), dims)[0]
    return (ra * rb).sum()
for pa, pb in [((0, 0, 0), (2, 1, 3)), ((5, 2, 7), (1, 4, 0))]:
    s0 = score(pa, pb)
    for shift in [(1, 0, 0), (0, 3, 0), (0, 0, 5), (7, -2, 11)]:
        sa = tuple(u + v for u, v in zip(pa, shift)); sb = tuple(u + v for u, v in zip(pb, shift))
        assert close(score(sa, sb), s0, atol=1e-9), "score must be invariant to a common (t,h,w) shift"
    assert not close(score(pa, (pb[0] + 1, pb[1], pb[2])), s0)
print("✅ rope_3d")
'''),

    # ------------------------------------------------------------------ 6
    md(r'''
## 6. Latent-frame AR rollout + action conditioning (world-model style)

> **Interviewer:** "Sketch a tiny action-conditioned world model on latent frames: given past latent frames and actions, predict the next frame, and roll it out autoregressively with a bounded context."
> **Follow-ups:** "Prove to me that an action only affects the future." → "What happens to the cost as the rollout grows? How would a KV cache change that, and does your position encoding allow caching with a sliding window?" → "Where would diffusion / flow matching enter?"

Design (small enough to test, structurally close to real autoregressive video world models):
- latent frames $(B, T, C, h, w)$, one token per latent pixel: `in_proj: Linear(C, D)` → $(B, T, N=hw, D)$, add spatial pos + **in-context** temporal pos.
- action $a_t$ (discrete, `nn.Embedding`) is the **action taken after seeing frame $t$**; it serves as the adaLN condition for all tokens of frame $t$ (**per-token modulation**, shape $(B, L, D)$).
- frame-causal mask (tokens of frame $t$ can see all tokens of frames $\le t$), and the output `out[:, t]` predicts frame $t+1$. So under teacher forcing a single forward gives the predictions at all positions, and `step(ctx) = forward(ctx)[:, -1]`.
- rollout: at each step take the most recent `window` frames (and their actions) and **recompute the whole thing** (KV-cache-free), then append the predicted frame.

> ⚠️ Here adaLN is **not** zero-initialized (otherwise the action has no effect at init and the causality test is meaningless). Real training uses adaLN-Zero.
> ⚠️ In a real AR diffusion world model, "predict the next frame" means multi-step denoising of the **noised next-frame tokens** (the flow-matching velocity), while the context frames are clean (or get a little noise to counter exposure bias, as in Diffusion Forcing). Here a deterministic regression head stands in, which makes it easy to test shape and causality.

**Cost**: KV-cache-free recomputes the entire window at every step: $O(\text{depth}\cdot (WN)^2 D)$; with a KV cache only the $N$ queries of the new frame are computed: $O(\text{depth}\cdot N \cdot WN \cdot D)$. **But**: this model's temporal pos is the "index within the window", so as the window slides the position encoding of the same frame changes → cached K becomes invalid; only **RoPE (relative position)** lets you reuse K/V under a sliding window (just drop the oldest frame).

> 🗣️ **How to say it in the interview (English narration)**
> "Each latent pixel becomes a token; the action taken after frame t is embedded and used as the adaLN condition for every token of frame t. With a frame-causal mask, the output at frame t is a prediction of frame t+1, so training is one parallel forward with teacher forcing, and inference is a loop: take the last W frames, predict, append. I'll test causality by changing a single action and checking that only later frames change, and test the window by perturbing a frame that has fallen out of context."
'''),
    code(r'''
def frame_causal_mask(T, N, device=None):
    """bool (T*N, T*N), True = may attend: token of frame i attends to all tokens of frames <= i (see Chapter 10)."""
    f = torch.arange(T, device=device).repeat_interleave(N)
    return f[None, :] <= f[:, None]
'''),
    ex(r'''
class ActionAdaLNBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))   # NOT zero-init here (see note)

    def forward(self, x, cond, attn_mask):
        """x: (B, L, D); cond: (B, L, D) PER-TOKEN condition; attn_mask: bool (L, L).
        Same structure as DiTBlock (shift, scale, gate x2, same chunk order) with per-token modulation."""
        # TODO
        raise NotImplementedError


class TinyWorldModel(nn.Module):
    def __init__(self, C=4, hw=(4, 4), dim=32, heads=4, depth=2, num_actions=5, max_T=8):
        super().__init__()
        self.C, self.hw, self.max_T = C, hw, max_T
        N = hw[0] * hw[1]
        self.in_proj = nn.Linear(C, dim)
        self.sp_pos = nn.Parameter(torch.randn(1, 1, N, dim) * 0.1)
        self.t_pos = nn.Parameter(torch.randn(1, max_T, 1, dim) * 0.1)
        self.act_emb = nn.Embedding(num_actions, dim)
        self.blocks = nn.ModuleList([ActionAdaLNBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, C)

    def forward(self, frames, actions):
        """frames: (B, T, C, h, w), actions: (B, T) long (a_t taken after frame t), T <= max_T.
        Returns (B, T, C, h, w): out[:, t] = prediction of frame t+1 from frames <= t and actions <= t.
        tokens (B, T, N, D) = in_proj(per-pixel channels) + sp_pos + t_pos[:, :T];
        cond = act_emb(actions) broadcast to every token of its frame; frame_causal_mask; blocks; norm; out."""
        # TODO
        raise NotImplementedError

    def step(self, ctx, act):
        """ctx: (B, Tc, C, h, w), act: (B, Tc) -> next frame (B, C, h, w)."""
        return self.forward(ctx, act)[:, -1]
''', r'''
class ActionAdaLNBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))   # NOT zero-init here (see note)

    def forward(self, x, cond, attn_mask):
        """x: (B, L, D); cond: (B, L, D) PER-TOKEN condition; attn_mask: bool (L, L).
        Same structure as DiTBlock (shift, scale, gate x2, same chunk order) with per-token modulation."""
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(cond).chunk(6, dim=-1)     # each (B, L, D)
        x = x + g1 * self.attn(modulate(self.norm1(x), sh1, sc1), attn_mask=attn_mask)
        x = x + g2 * self.mlp(modulate(self.norm2(x), sh2, sc2))
        return x


class TinyWorldModel(nn.Module):
    def __init__(self, C=4, hw=(4, 4), dim=32, heads=4, depth=2, num_actions=5, max_T=8):
        super().__init__()
        self.C, self.hw, self.max_T = C, hw, max_T
        N = hw[0] * hw[1]
        self.in_proj = nn.Linear(C, dim)
        self.sp_pos = nn.Parameter(torch.randn(1, 1, N, dim) * 0.1)
        self.t_pos = nn.Parameter(torch.randn(1, max_T, 1, dim) * 0.1)
        self.act_emb = nn.Embedding(num_actions, dim)
        self.blocks = nn.ModuleList([ActionAdaLNBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, C)

    def forward(self, frames, actions):
        """frames: (B, T, C, h, w), actions: (B, T) long (a_t taken after frame t), T <= max_T.
        Returns (B, T, C, h, w): out[:, t] = prediction of frame t+1 from frames <= t and actions <= t.
        tokens (B, T, N, D) = in_proj(per-pixel channels) + sp_pos + t_pos[:, :T];
        cond = act_emb(actions) broadcast to every token of its frame; frame_causal_mask; blocks; norm; out."""
        B, T, C, h, w = frames.shape
        assert T <= self.max_T and actions.shape == (B, T)
        N = h * w
        tok = self.in_proj(frames.permute(0, 1, 3, 4, 2).reshape(B, T, N, C))   # (B, T, N, D)
        tok = tok + self.sp_pos + self.t_pos[:, :T]
        D = tok.shape[-1]
        cond = self.act_emb(actions)[:, :, None, :].expand(B, T, N, D).reshape(B, T * N, D)
        x = tok.reshape(B, T * N, D)
        mask = frame_causal_mask(T, N, device=x.device)
        for blk in self.blocks:
            x = blk(x, cond, mask)
        out = self.out(self.norm(x))                                             # (B, T*N, C)
        return out.reshape(B, T, h, w, C).permute(0, 1, 4, 2, 3)

    def step(self, ctx, act):
        """ctx: (B, Tc, C, h, w), act: (B, Tc) -> next frame (B, C, h, w)."""
        return self.forward(ctx, act)[:, -1]
'''),
    code(r'''
# tests: teacher-forced parallel forward == step on every prefix (validates the frame-causal mask)
torch.manual_seed(0)
wm = TinyWorldModel(C=4, hw=(3, 3), dim=32, heads=4, depth=2, num_actions=5, max_T=8).double().eval()
B, T = 2, 5
frames = torch.randn(B, T, 4, 3, 3, dtype=torch.float64)
acts = torch.randint(0, 5, (B, T))
with torch.no_grad():
    full = wm(frames, acts)
    assert full.shape == frames.shape
    for t in range(T):
        assert close(wm.step(frames[:, :t + 1], acts[:, :t + 1]), full[:, t]), f"prefix {t}"
    # action at frame 2 affects predictions at t >= 2 only
    a2 = acts.clone(); a2[:, 2] = (a2[:, 2] + 1) % 5
    f2 = wm(frames, a2)
    assert close(f2[:, :2], full[:, :2]) and not close(f2[:, 2], full[:, 2])
print("✅ ActionAdaLNBlock / TinyWorldModel")
'''),
    md(r'''
**Exercise 6b**: `rollout` -- sliding context window, KV-cache-free recomputation.
'''),
    ex(r'''
@torch.no_grad()
def rollout(model, init_frames, actions, K, window):
    """init_frames: (B, T0, C, h, w); actions: (B, T0 + K - 1) long, a_t is taken after frame t.
    Generate K frames x_{T0}, ..., x_{T0+K-1}. To produce x_{t+1} (t = latest frame index), call
    model.step(frames[lo:t+1], actions[lo:t+1]) with lo = max(0, t - window + 1), then append the prediction.
    Returns (B, K, C, h, w)."""
    # TODO
    raise NotImplementedError
''', r'''
@torch.no_grad()
def rollout(model, init_frames, actions, K, window):
    """init_frames: (B, T0, C, h, w); actions: (B, T0 + K - 1) long, a_t is taken after frame t.
    Generate K frames x_{T0}, ..., x_{T0+K-1}. To produce x_{t+1} (t = latest frame index), call
    model.step(frames[lo:t+1], actions[lo:t+1]) with lo = max(0, t - window + 1), then append the prediction.
    Returns (B, K, C, h, w)."""
    T0 = init_frames.shape[1]
    assert actions.shape[1] >= T0 + K - 1
    frames = list(init_frames.unbind(1))
    outs = []
    for k in range(K):
        t = T0 - 1 + k
        lo = max(0, t - window + 1)
        ctx = torch.stack(frames[lo:t + 1], dim=1)
        nxt = model.step(ctx, actions[:, lo:t + 1])
        frames.append(nxt)
        outs.append(nxt)
    return torch.stack(outs, dim=1)
'''),
    code(r'''
# tests
torch.manual_seed(1)
T0, K, Wn = 4, 5, 3
init = torch.randn(2, T0, 4, 3, 3, dtype=torch.float64)
acts = torch.randint(0, 5, (2, T0 + K - 1))
# record context lengths passed to step
ctx_lens = []
orig_step = wm.step
wm.step = lambda ctx, act: (ctx_lens.append((ctx.shape[1], act.shape[1])), orig_step(ctx, act))[1]
out = rollout(wm, init, acts, K, Wn)
wm.step = orig_step
assert out.shape == (2, K, 4, 3, 3)
assert ctx_lens == [(Wn, Wn)] * K, ctx_lens
# first generated frame equals a single step on the last W frames
assert close(out[:, 0], wm.step(init[:, -Wn:], acts[:, T0 - Wn:T0]))
# causality: change a_j -> generated frames x_t with t <= j unchanged, later ones change
j = T0 + 1                                   # affects x_{j+1} = out[:, j + 1 - T0] = out[:, 2]
a2 = acts.clone(); a2[:, j] = (a2[:, j] + 1) % 5
out2 = rollout(wm, init, a2, K, Wn)
assert close(out2[:, :2], out[:, :2]), "past frames must not depend on a future action"
assert not close(out2[:, 2], out[:, 2]) and not close(out2[:, 4], out[:, 4])
# context truncation: frame 0 and action 0 are outside the window from the start -> no effect at all
init3 = init.clone(); init3[:, 0] += 5.0
a3 = acts.clone(); a3[:, 0] = (a3[:, 0] + 1) % 5
assert close(rollout(wm, init3, a3, K, Wn), out), "frames/actions outside the window must be ignored"
init4 = init.clone(); init4[:, -1] += 1.0
assert not close(rollout(wm, init4, acts, K, Wn)[:, 0], out[:, 0])
# a bigger window sees frame 0
assert not close(rollout(wm, init3, acts, K, 8), rollout(wm, init, acts, K, 8))
print("✅ rollout (shapes, causality, context truncation)")
'''),

    # ------------------------------------------------------------------ 7
    md(r'''
## 7. CLIP contrastive (InfoNCE) loss and SigLIP

> **Interviewer:** "Implement the CLIP loss for a batch of B image and text embeddings."
> **Follow-ups:** "Why normalize? Why a learnable temperature, and why clamp it?" → "What if two captions in the batch are identical?" → "How does SigLIP differ, and why does it scale better?"

**Notation.** A batch of $B$ matched pairs: image embeddings $u_i\in\mathbb R^{D}$ and text embeddings $v_i\in\mathbb R^{D}$, $i=1..B$; pair $(i,i)$ is positive, $(i,j\ne i)$ negative. $\tau$ is the learnable log-scale; the **temperature** is $T=e^{-\tau}$ and the **logit scale** is $e^{\tau}=1/T$.
$$\hat u_i = \frac{u_i}{\|u_i\|},\ \hat v_j = \frac{v_j}{\|v_j\|},\quad S_{ij} = e^{\tau}\,\hat u_i^\top \hat v_j=\frac{\cos(u_i,v_j)}{T},\quad \mathcal L = \tfrac12\Big[\mathrm{CE}(S, \mathrm{arange}) + \mathrm{CE}(S^\top, \mathrm{arange})\Big]$$

**InfoNCE is cross-entropy over the batch.** Row $i$ of $S$ is treated as the logits of a $B$-way classifier whose "classes" are the $B$ texts in the batch and whose correct class is $i$:
$$\ell_i^{\text{i2t}}=-\log\frac{e^{S_{ii}}}{\sum_{j=1}^Be^{S_{ij}}}=-S_{ii}+\log\sum_je^{S_{ij}},\qquad \mathrm{CE}(S,\mathrm{arange})=\frac1B\sum_i\ell_i^{\text{i2t}}.$$
The transposed term is the text-to-image classifier (columns). Its gradient, with $P_{ij}=\mathrm{softmax}_j(S_{i\cdot})$, is $\partial\ell_i/\partial S_{ij}=P_{ij}-\delta_{ij}$; through $S_{ij}=\hat u_i^\top\hat v_j/T$:
$$\frac{\partial\ell_i}{\partial\hat u_i}=\frac1T\Big(\sum_jP_{ij}\hat v_j-\hat v_i\Big),$$
so gradient descent moves $\hat u_i$ towards its positive $\hat v_i$ and away from the $P$-weighted average of all texts; each negative is pushed with weight $P_{ij}\propto e^{\cos_{ij}/T}$. (Known bound, van den Oord et al. 2018: $I(u;v)\ge\log B-\mathcal L_{\text{InfoNCE}}$, so the loss can certify at most $\log B$ nats of mutual information.)

**Role of the temperature** (fixing $T$ to see the effect):
- **Large $T$ (small scale)**: all logits are $\approx0$, $P_{ij}\approx1/B$, every negative gets the same weight and the loss is $\approx\log B$ regardless of the embeddings (tested with $\tau=-20$).
- **Small $T$ (large scale)**: $P_{ij}$ concentrates on the most similar negatives, so the loss focuses on hard negatives; because $|\cos|\le1$, the logits are bounded by $1/T$, and $1/T$ sets the largest achievable margin between positive and negative logits.
- $\tau$ is learned in **log-space** (keeps $T>0$, multiplicative steps), init $\log(1/0.07)$, and $e^\tau$ is **clamped to 100** to keep logits from growing without bound and destabilizing training (CLIP paper). When the clamp is active, its derivative is 0, so $\tau$ gets no gradient (tested).
- Normalization is what makes $T$ meaningful: without it the network could scale the embeddings and change the effective temperature, and the logits would be unbounded.

- **Duplicate captions / false negatives**: if texts $0$ and $1$ are identical, then $S_{00}=S_{01}$ exactly for image 0, so $P_{00}\le\tfrac12$ and $\ell_0\ge\log2$ however good the embeddings are, and the gradient pushes image 0 away from a text that is actually correct. Mitigations: deduplicate, soft labels (by text similarity), or SigLIP (each pair is independent).
- **Hard negatives**: only large batches contain enough hard negatives; you can mine them explicitly, or lower the bias under SigLIP.

**SigLIP**: each pair $(i, j)$ is an independent binary classification: $z_{ij} = 2\cdot[i=j] - 1$,
$$\mathcal{L} = -\frac{1}{B}\sum_{i,j}\log\sigma\big(z_{ij}(e^{t'}\hat u_i^\top \hat v_j + b)\big),\quad t' = \log 10,\ b = -10\ \text{(init)}$$
No softmax normalization over the whole row is needed: the loss is a plain sum of $B^2$ independent terms, so any block of the $B\times B$ similarity matrix can be computed and summed separately (tested below) → in distributed training there is no need to all-gather all embeddings for a global softmax; chunks can be exchanged and accumulated block by block; the paper also reports better results at small batch sizes.
**Why $b=-10$.** There are $B$ positives and $B^2-B$ negatives. At init the cosines are near 0, so every logit is $\approx b$. With $b=0$ each term costs $\log2$ and the $\approx B^2$ negative terms dominate the loss and its gradient. With $b=-10$, a negative term costs $-\log\sigma(10)\approx4.5\times10^{-5}$ and a positive term $-\log\sigma(-10)\approx10$: the prior already says "most pairs are negative", and early training is driven by the positives.

> 🗣️ **How to say it in the interview (English narration)**
> "I L2-normalize both sides so the logits are cosine similarities times a learned scale, which I keep in log space and clamp at one hundred. The positives are on the diagonal, so it's cross-entropy with arange labels, applied to the logit matrix and its transpose, averaged. SigLIP replaces the row-wise softmax with an independent sigmoid per pair, so the loss decomposes over blocks of the similarity matrix."
'''),
    ex(r'''
def clip_loss(img_emb, txt_emb, logit_scale):
    """img_emb, txt_emb: (B, D) unnormalized; logit_scale: scalar tensor tau (log space).
    scale = exp(tau) clamped to max 100; logits = scale * norm(img) @ norm(txt).T  (B, B);
    return the mean of CE(logits, arange) and CE(logits.T, arange)."""
    # TODO
    raise NotImplementedError
''', r'''
def clip_loss(img_emb, txt_emb, logit_scale):
    """img_emb, txt_emb: (B, D) unnormalized; logit_scale: scalar tensor tau (log space).
    scale = exp(tau) clamped to max 100; logits = scale * norm(img) @ norm(txt).T  (B, B);
    return the mean of CE(logits, arange) and CE(logits.T, arange)."""
    img = F.normalize(img_emb, dim=-1)
    txt = F.normalize(txt_emb, dim=-1)
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * img @ txt.T
    labels = torch.arange(img.shape[0], device=img.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
'''),
    code(r'''
# tests
torch.manual_seed(0)
B, D = 6, 16
u = torch.randn(B, D, dtype=torch.float64)
v = torch.randn(B, D, dtype=torch.float64)
tau = torch.tensor(math.log(1 / 0.07), dtype=torch.float64)
# loop reference
un, vn = u / u.norm(dim=1, keepdim=True), v / v.norm(dim=1, keepdim=True)
s = min(math.exp(tau.item()), 100.0)
i2t = sum(-(s * un[i] @ vn[i]) + torch.logsumexp(s * un[i] @ vn.T, 0) for i in range(B)) / B
t2i = sum(-(s * vn[j] @ un[j]) + torch.logsumexp(s * vn[j] @ un.T, 0) for j in range(B)) / B
assert close(clip_loss(u, v, tau), (i2t + t2i) / 2)
# invariance to embedding norms
assert close(clip_loss(3 * u, 0.5 * v, tau), clip_loss(u, v, tau))
# tiny scale -> loss ~ log B (all logits equal)
assert abs(clip_loss(u, v, torch.tensor(-20.0, dtype=torch.float64)).item() - math.log(B)) < 1e-6
# perfect alignment with orthonormal embeddings -> loss near 0 at high scale, decreasing in scale
E = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))[0][:B]
losses = [clip_loss(E, E, torch.tensor(math.log(sc), dtype=torch.float64)).item() for sc in (1, 3, 10, 30)]
assert all(a > b for a, b in zip(losses, losses[1:])), "loss must decrease with the scale"
assert clip_loss(E, E, torch.tensor(math.log(100.0), dtype=torch.float64)).item() < 1e-6
# clamp at 100: scale 1000 gives the same loss as 100, and no gradient flows to tau
t_big = torch.tensor(math.log(1000.0), dtype=torch.float64, requires_grad=True)
lb = clip_loss(u, v, t_big)
assert close(lb, clip_loss(u, v, torch.tensor(math.log(100.0), dtype=torch.float64)))
if lb.requires_grad:
    lb.backward()
assert t_big.grad is None or t_big.grad.abs().item() == 0.0
# duplicate captions: two identical texts -> the loss cannot go below log(2)/B, even with perfect embeddings
E2 = E.clone()
txt = E2.clone(); txt[1] = txt[0]; img = E2.clone(); img[1] = img[0]
ld = clip_loss(img, txt, torch.tensor(math.log(100.0), dtype=torch.float64)).item()
assert ld >= math.log(2) * 2 / B - 1e-9, ld
print("CLIP loss vs scale:", ["%.4f" % l for l in losses], "| with duplicate caption: %.4f" % ld)
print("✅ clip_loss")
'''),
    ex(r'''
def siglip_loss(img_emb, txt_emb, t_prime, bias):
    """SigLIP: logits = exp(t_prime) * norm(img) @ norm(txt).T + bias  (B, B);
    labels z = +1 on the diagonal, -1 elsewhere; loss = -sum(logsigmoid(z * logits)) / B."""
    # TODO
    raise NotImplementedError
''', r'''
def siglip_loss(img_emb, txt_emb, t_prime, bias):
    """SigLIP: logits = exp(t_prime) * norm(img) @ norm(txt).T + bias  (B, B);
    labels z = +1 on the diagonal, -1 elsewhere; loss = -sum(logsigmoid(z * logits)) / B."""
    img = F.normalize(img_emb, dim=-1)
    txt = F.normalize(txt_emb, dim=-1)
    logits = t_prime.exp() * img @ txt.T + bias
    B = img.shape[0]
    z = 2 * torch.eye(B, dtype=logits.dtype, device=logits.device) - 1
    return -F.logsigmoid(z * logits).sum() / B
'''),
    code(r'''
# tests
torch.manual_seed(0)
B, D = 8, 16
u = torch.randn(B, D, dtype=torch.float64); v = torch.randn(B, D, dtype=torch.float64)
tp = torch.tensor(math.log(10.0), dtype=torch.float64); bb = torch.tensor(-10.0, dtype=torch.float64)
loss = siglip_loss(u, v, tp, bb)
un, vn = F.normalize(u, dim=1), F.normalize(v, dim=1)
ref = 0.0
for i in range(B):
    for j in range(B):
        z = 1.0 if i == j else -1.0
        ref += -math.log(1 / (1 + math.exp(-z * (10.0 * float(un[i] @ vn[j]) - 10.0))))
assert abs(loss.item() - ref / B) < 1e-9
# decomposes over blocks (what makes chunked / distributed SigLIP possible)
def block_term(ui, vj, diag):
    lg = tp.exp() * F.normalize(ui, dim=1) @ F.normalize(vj, dim=1).T + bb
    z = (2 * torch.eye(len(ui), dtype=lg.dtype) - 1) if diag else -torch.ones_like(lg)
    return -F.logsigmoid(z * lg).sum()
chunks = [slice(0, 4), slice(4, 8)]
tot = sum(block_term(u[a], v[b], a == b) for a in chunks for b in chunks) / B
assert close(tot, loss)
# swapping modalities gives the same loss (symmetric pairwise loss)
assert close(siglip_loss(v, u, tp, bb), loss)
print("✅ siglip_loss")
'''),

    # ------------------------------------------------------------------ 8
    md(r'''
## 8. LoRA

> **Interviewer:** "Fine-tune a big pretrained transformer cheaply. Implement LoRA for an `nn.Linear`."
> **Follow-ups:** "Why is B zero and A random — not the other way round, or both random?" → "How do you serve it with no extra latency?" → "Apply it to the q and v projections of every attention layer and count trainable parameters."

$$y = W_0 x + \frac{\alpha}{r} B A x,\qquad A \in \mathbb{R}^{r\times d_{in}}\ (\text{kaiming}),\ B \in \mathbb{R}^{d_{out}\times r}\ (\text{zeros})$$
**Notation.** Column-vector convention: $x\in\mathbb R^{d_{in}}$, frozen $W_0\in\mathbb R^{d_{out}\times d_{in}}$, rank $r\ll\min(d_{in},d_{out})$, scaling $s=\alpha/r$, upstream gradient $g=\partial L/\partial y\in\mathbb R^{d_{out}}$.

**Rank argument.** The update $\Delta W=sBA$ has $\mathrm{rank}(\Delta W)\le\min(\mathrm{rank}B,\mathrm{rank}A)\le r$, because the image of $BA$ is contained in the image of $B$, which is spanned by $r$ columns. LoRA therefore restricts fine-tuning to rank-$r$ changes of each wrapped matrix, with $r(d_{in}+d_{out})$ trainable numbers instead of $d_{in}d_{out}$ (for $d_{in}=d_{out}=4096$, $r=8$: $65{,}536$ vs $16.8$M, 0.4%). The hypothesis behind it (LoRA paper, an empirical claim) is that the weight change needed for adaptation has low "intrinsic rank", so little is lost.

**Gradients** (from $y=W_0x+sBAx$, using $\partial(a^\top Mb)/\partial M=ab^\top$):
$$\frac{\partial L}{\partial B}=s\,g\,(Ax)^\top,\qquad \frac{\partial L}{\partial A}=s\,B^\top g\,x^\top.$$
- $B=0$ ⇒ $\Delta W=0$, so **at init the output is exactly identical to the base** (fine-tuning starts from the pretrained function).
- With $B=0$, $\partial L/\partial A=0$ on the first step, but $\partial L/\partial B=s\,g(Ax)^\top\neq0$ because $A$ is random; after one step $B\ne0$ and $A$ starts learning too -- same reasoning as adaLN-Zero.
- If **both** were zero, both gradients would be zero forever (each contains the other factor): a stationary point that SGD never leaves. $A=0$ with random $B$ would also work by symmetry; the convention is $B=0$.

**Why $\alpha/r$** (a heuristic, not a theorem): $A$'s init scale does not depend on $r$, and with Adam each entry of $B$ moves by roughly the learning rate per step regardless of gradient size. $(BAx)_i=\sum_{l=1}^rB_{il}(Ax)_l$ sums $r$ terms, so if the updates are coherent the change grows like $r$, and $1/r$ cancels it; then you need not retune the learning rate when you change $r$. If the terms are incoherent the sum grows like $\sqrt r$, which is the argument for rsLoRA's $\alpha/\sqrt r$.
- **merge**: $W \leftarrow W_0 + sBA$ gives $Wx=W_0x+sBAx$, exactly the LoRA output (in exact arithmetic) → zero extra inference overhead; unmerge subtracts it back (there is roundoff in floating point, so production setups often keep a copy of the original weights).

> 🗣️ **How to say it in the interview (English narration)**
> "I freeze the base linear and add a low-rank branch B times A, scaled by alpha over r. A is Kaiming-initialized and B is zero, so at initialization the wrapped layer computes exactly the pretrained function, and the first update only moves B. For deployment I merge: W plus scaling times B A, which removes the extra matmul."
'''),
    ex(r'''
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8.0):
        """Freeze base (weight and bias requires_grad=False). A: (r, in) kaiming_uniform_(a=sqrt(5)),
        B: (out, r) zeros, same dtype/device as base.weight. scaling = alpha / r. self.merged = False."""
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x):
        """base(x) + scaling * (x @ A.T @ B.T) unless merged."""
        # TODO
        raise NotImplementedError

    @torch.no_grad()
    def merge(self):
        """W += scaling * B @ A, in place on the wrapped base layer's weight (idempotent: do nothing if already merged)."""
        # TODO
        raise NotImplementedError

    @torch.no_grad()
    def unmerge(self):
        """W -= scaling * B @ A, in place on the wrapped base layer's weight (do nothing if not merged)."""
        # TODO
        raise NotImplementedError


def apply_lora(model, target_names=("q_proj", "v_proj"), r=4, alpha=8.0):
    """Freeze ALL parameters of model, then replace every nn.Linear child whose attribute name is in
    target_names with LoRALinear(child, r, alpha) (in place). Returns model."""
    # TODO
    raise NotImplementedError
''', r'''
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=4, alpha=8.0):
        """Freeze base (weight and bias requires_grad=False). A: (r, in) kaiming_uniform_(a=sqrt(5)),
        B: (out, r) zeros, same dtype/device as base.weight. scaling = alpha / r. self.merged = False."""
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        out_f, in_f = base.weight.shape
        kw = dict(dtype=base.weight.dtype, device=base.weight.device)
        self.A = nn.Parameter(torch.empty(r, in_f, **kw))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(out_f, r, **kw))
        self.r, self.scaling = r, alpha / r
        self.merged = False

    def forward(self, x):
        """base(x) + scaling * (x @ A.T @ B.T) unless merged."""
        y = self.base(x)
        if not self.merged:
            y = y + (x @ self.A.T @ self.B.T) * self.scaling
        return y

    @torch.no_grad()
    def merge(self):
        """W += scaling * B @ A, in place on the wrapped base layer's weight (idempotent: do nothing if already merged)."""
        if not self.merged:
            self.base.weight += self.scaling * self.B @ self.A
            self.merged = True

    @torch.no_grad()
    def unmerge(self):
        """W -= scaling * B @ A, in place on the wrapped base layer's weight (do nothing if not merged)."""
        if self.merged:
            self.base.weight -= self.scaling * self.B @ self.A
            self.merged = False


def apply_lora(model, target_names=("q_proj", "v_proj"), r=4, alpha=8.0):
    """Freeze ALL parameters of model, then replace every nn.Linear child whose attribute name is in
    target_names with LoRALinear(child, r, alpha) (in place). Returns model."""
    for p in model.parameters():
        p.requires_grad_(False)
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in target_names and isinstance(child, nn.Linear):
                setattr(parent, name, LoRALinear(child, r=r, alpha=alpha))
    return model
'''),
    code(r'''
# tests
torch.manual_seed(0)
base = nn.Linear(16, 12).double()
W0 = base.weight.detach().clone()
lora = LoRALinear(base, r=4, alpha=8.0)
x = torch.randn(5, 16, dtype=torch.float64)
assert same_values(lora(x), F.linear(x, W0, base.bias)), "zero-init B -> identical output at init"
assert [n for n, p in lora.named_parameters() if p.requires_grad] == ["A", "B"]
# first backward: only B gets gradient
lora(x).pow(2).sum().backward()
assert lora.A.grad.abs().sum() == 0 and lora.B.grad.abs().sum() > 0
# merge / unmerge equivalence (after giving B some values)
with torch.no_grad():
    lora.B.normal_(0, 0.1)
y = lora(x)
lora.merge(); lora.merge()                              # idempotent
assert lora.merged and close(lora(x), y)
assert close(base.weight, W0 + (8.0 / 4) * lora.B @ lora.A)
lora.unmerge()
assert close(base.weight, W0, atol=1e-12) and close(lora(x), y)

# apply to q/v projections of a toy 2-layer attention stack
class ToyAttn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d) for _ in range(4))
    def forward(self, x):
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        return x + self.o_proj(F.scaled_dot_product_attention(q, k, v))
class ToyNet(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.layers = nn.ModuleList([ToyAttn(d) for _ in range(n)])
    def forward(self, x):
        for l in self.layers:
            x = l(x)
        return x
torch.manual_seed(0)
d, nl, r = 24, 3, 4
net = ToyNet(d, nl).double()
xx = torch.randn(2, 7, d, dtype=torch.float64)
y0 = net(xx)
apply_lora(net, ("q_proj", "v_proj"), r=r, alpha=16.0)
assert close(net(xx), y0), "LoRA model must match the base model at init"
n_train = sum(p.numel() for p in net.parameters() if p.requires_grad)
assert n_train == nl * 2 * r * (d + d), n_train
assert isinstance(net.layers[0].q_proj, LoRALinear) and isinstance(net.layers[0].k_proj, nn.Linear)
n_total = sum(p.numel() for p in net.parameters())
print(f"trainable {n_train} / total {n_total} ({100 * n_train / n_total:.1f}%)")
print("✅ LoRALinear / apply_lora")
'''),

    # ------------------------------------------------------------------ 9
    md(r'''
## 9. Knowledge distillation

> **Interviewer:** "Write the Hinton distillation loss. Why multiply by $T^2$?"
> **Follow-ups:** "Show it numerically." → "KL vs CE with soft targets — any difference for the gradient?" → "Distillation for diffusion models?"

$$\mathcal L = \alpha\, T^2\, \mathrm{KL}\big(\mathrm{softmax}(z_t/T)\,\|\,\mathrm{softmax}(z_s/T)\big) + (1-\alpha)\,\mathrm{CE}(z_s, y)$$
- `F.kl_div(input=log p_s, target=log p_t, log_target=True, reduction='batchmean')` -- **mind the argument order**: `input` is the student's **log**-prob; `reduction='mean'` divides by $B\cdot K$ (wrong).
**Notation.** One sample (the batch mean just averages): student logits $z_s\in\mathbb R^K$, teacher logits $z_t\in\mathbb R^K$ (detached), temperature $T>0$, softened distributions $p^T_s=\mathrm{softmax}(z_s/T)$, $p^T_t=\mathrm{softmax}(z_t/T)$, $\bar z=\frac1K\sum_kz_k$.

**Step 1: exact gradient of the soft term.** $\mathrm{KL}(p_t^T\|p_s^T)=\sum_jp^T_{t,j}\log p^T_{t,j}-\sum_jp^T_{t,j}\log p^T_{s,j}$; only the second sum depends on $z_s$. With $\log p^T_{s,j}=z_{s,j}/T-\log\sum_le^{z_{s,l}/T}$ we get $\partial\log p^T_{s,j}/\partial z_{s,k}=(\delta_{jk}-p^T_{s,k})/T$, hence
$$\frac{\partial\,\mathrm{KL}}{\partial z_{s,k}}=-\sum_jp^T_{t,j}\frac{\delta_{jk}-p^T_{s,k}}{T}=\frac1T\big(p^T_{s,k}-p^T_{t,k}\big)\quad(\text{using }\textstyle\sum_jp^T_{t,j}=1).$$
**Step 2: large-$T$ expansion.** Assume $T\gg|z_k|$ so $e^{z_k/T}=1+z_k/T+O(T^{-2})$. Then
$$p^T_k=\frac{1+z_k/T}{K(1+\bar z/T)}+O(T^{-2})=\frac1K\Big(1+\frac{z_k-\bar z}{T}\Big)+O(T^{-2}).$$
**Step 3: combine.** The $\frac1K$ terms cancel in the difference:
$$\frac{\partial\,\mathrm{KL}}{\partial z_{s,k}}=\frac{(z_{s,k}-\bar z_s)-(z_{t,k}-\bar z_t)}{KT^2}+O(T^{-3}).$$
So **the soft-term gradient shrinks like $1/T^2$** (one $1/T$ from the chain rule through $z/T$, one from the probability differences themselves being $O(1/T)$). Multiplying the loss by $T^2$ makes it $\frac1K[(z_s-\bar z_s)-(z_t-\bar z_t)]_k$, independent of $T$, while the hard CE gradient $\mathrm{softmax}(z_s)-\mathrm{onehot}(y)$ does not depend on $T$ at all; so the relative weight of the two terms is set by $\alpha$ alone and stays put when you tune $T$. The limit is the gradient of $\frac1{2K}\|(z_s-\bar z_s)-(z_t-\bar z_t)\|^2$: **large-$T$ distillation = matching centred logits** (Caruana's logit regression). The test checks both the $1/T^2$ shrinkage (ratio 4 between $T=100$ and $200$) and this limit.
- KL and soft-target CE differ only by the teacher entropy $\sum_jp^T_{t,j}\log p^T_{t,j}$, a constant w.r.t. the student, so their gradients are identical; the benefit of KL is that it equals 0 at the optimum, which is convenient for monitoring.
- Distillation for diffusion: progressive distillation (2 steps → 1 step), consistency distillation, DMD / score distillation -- the outputs are continuous quantities, so use regression / distribution matching rather than KL over classes.

> 🗣️ **How to say it in the interview (English narration)**
> "The soft term's gradient with respect to the student logits is one over T times the difference of the softened probabilities, and for large T that difference itself scales like one over T, so the gradient shrinks like one over T squared. Multiplying by T squared keeps the soft term's gradient magnitude roughly constant when I tune the temperature."
'''),
    ex(r'''
def kd_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.9):
    """student/teacher logits: (B, K); labels: (B,) long.
    soft = T^2 * KL(softmax(t/T) || softmax(s/T)), batchmean (teacher detached);
    hard = CE(student_logits, labels). Return alpha * soft + (1 - alpha) * hard."""
    # TODO
    raise NotImplementedError
''', r'''
def kd_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.9):
    """student/teacher logits: (B, K); labels: (B,) long.
    soft = T^2 * KL(softmax(t/T) || softmax(s/T)), batchmean (teacher detached);
    hard = CE(student_logits, labels). Return alpha * soft + (1 - alpha) * hard."""
    log_ps = F.log_softmax(student_logits / T, dim=-1)
    log_pt = F.log_softmax(teacher_logits.detach() / T, dim=-1)
    soft = F.kl_div(log_ps, log_pt, log_target=True, reduction="batchmean") * (T * T)
    hard = F.cross_entropy(student_logits, labels)
    return alpha * soft + (1 - alpha) * hard
'''),
    code(r'''
# tests
torch.manual_seed(0)
B, K = 4, 10
s = torch.randn(B, K, dtype=torch.float64)
t = torch.randn(B, K, dtype=torch.float64)
y = torch.randint(0, K, (B,))
T = 3.0
pt = (t / T).softmax(-1); ps = (s / T).softmax(-1)
ref_soft = (pt * (pt.log() - ps.log())).sum(-1).mean() * T * T
assert close(kd_loss(s, t, y, T, alpha=1.0), ref_soft)
assert close(kd_loss(s, t, y, T, alpha=0.0), F.cross_entropy(s, y))
assert kd_loss(t, t, y, T, alpha=1.0).abs().item() < 1e-12, "student == teacher -> soft term 0"
# teacher is detached
tt = t.clone().requires_grad_(True)
kd_loss(s.clone().requires_grad_(True), tt, y, T).backward()
assert tt.grad is None or tt.grad.abs().sum() == 0

# gradient-scale argument, numerically
def soft_grad(T, scale_T2=True):
    ss = s.clone().requires_grad_(True)
    l = F.kl_div(F.log_softmax(ss / T, -1), F.log_softmax(t / T, -1), log_target=True, reduction="batchmean")
    (l * (T * T if scale_T2 else 1.0)).backward()
    return ss.grad
g_lim = ((s - s.mean(-1, keepdim=True)) - (t - t.mean(-1, keepdim=True))) / (K * B)   # large-T limit with T^2
norms = {T: soft_grad(T).norm().item() for T in (25.0, 50.0, 100.0, 200.0)}
assert abs(norms[100.0] / norms[200.0] - 1) < 0.02, "with T^2 the gradient scale is ~T-independent"
assert (soft_grad(200.0) - g_lim).norm() / g_lim.norm() < 0.02, "matches the logit-matching limit"
r_raw = soft_grad(100.0, False).norm().item() / soft_grad(200.0, False).norm().item()
assert abs(r_raw - 4.0) < 0.1, "without T^2 the gradient shrinks like 1/T^2"
print("grad norm with T^2:", {k: round(v, 5) for k, v in norms.items()}, "| raw ratio T=100/200: %.3f" % r_raw)
print("✅ kd_loss")
'''),

    # ------------------------------------------------------------------ 10
    md(r'''
## 10. Grad-CAM

> **Interviewer:** "Given a trained CNN, show me where it looks for class c. Implement Grad-CAM with hooks."
> **Follow-ups:** "Why the ReLU?" → "Relation to CAM?" → "How would you do this for a ViT?"

**Notation.** $A\in\mathbb R^{K\times h\times w}$ is the target layer's activation for one image ($K$ channels $A^k$, spatial size $h\times w$, $Z=hw$); $y^c$ is the **pre-softmax** score (logit) of class $c$.

**Definition.**
$$\alpha_k^c = \frac{1}{Z}\sum_{i,j}\frac{\partial y^c}{\partial A^k_{ij}},\qquad L^c = \mathrm{ReLU}\Big(\sum_k \alpha_k^c A^k\Big)\ \xrightarrow{\text{bilinear upsample}}\ \text{input size}$$
$\alpha^c_k$ is the spatially averaged sensitivity of the class score to channel $k$ ("how important is channel $k$ for class $c$"), and the map is the importance-weighted sum of channels. Interpretation via a first-order Taylor expansion: $y^c(A)\approx y^c(0)+\sum_{k,i,j}\frac{\partial y^c}{\partial A^k_{ij}}A^k_{ij}$; replacing each gradient by its spatial mean $\alpha^c_k$ gives $y^c\approx\text{const}+\sum_{i,j}\sum_k\alpha^c_kA^k_{ij}$, so the (pre-ReLU) map at $(i,j)$ is that location's additive share of the class score.

**Relation to CAM, derived.** If the head is global average pooling followed by a linear layer, $y^c=\sum_kw_{ck}\frac1Z\sum_{i,j}A^k_{ij}+b_c$ with no nonlinearity after $A$, then $\partial y^c/\partial A^k_{ij}=w_{ck}/Z$ for every $(i,j)$, so $\alpha^c_k=w_{ck}/Z$ and $\sum_k\alpha^c_kA^k=\frac1Z\sum_kw_{ck}A^k$, which is CAM up to the positive factor $1/Z$; min-max normalization removes that factor.
- Use a **forward hook** to grab the target layer's output $A$, and inside the hook call `register_hook` on the output to get the gradient (more robust than `register_full_backward_hook`). **Always remove** the hook when done (`try/finally`).
- ReLU: keep only locations whose share of $y^c$ is **positive** (evidence for class $c$); negative locations push the score down and are, heuristically, evidence for other classes. A class whose map is negative everywhere yields an all-zero map (tested).
- Use logits, not softmax probabilities: $\partial p_c/\partial A=p_c\sum_j(\delta_{cj}-p_j)\partial y^j/\partial A$ mixes in other classes' gradients and vanishes when $p_c\approx1$ (saturation).
- The CAM equivalence above is verified in the test (CAM of Zhou et al.).
- Normalization: per-sample min-max (with eps; when the whole map is 0, return 0 instead of NaN).
- ViT: take the patch tokens of the last block (drop cls) and reshape to $(D, h, w)$ as $A$; or use attention rollout.

> 🗣️ **How to say it in the interview (English narration)**
> "I register a forward hook on the last conv layer to keep its activations and attach a tensor hook to capture their gradient. After backpropagating the class score, the channel weights are the spatially averaged gradients; the map is the ReLU of the weighted sum of activation channels, upsampled to the input size and min-max normalized. I always remove the hooks in a finally block."
'''),
    ex(r'''
def grad_cam(model, target_layer, x, class_idx):
    """model: CNN returning logits (B, K); target_layer: a submodule (e.g. the last conv) whose output is A (B, k, h, w);
    x: (B, C, H, W); class_idx: int or (B,) long.
    weights = mean over (h, w) of dy_c/dA; cam = ReLU(sum_k weights_k * A_k); bilinear upsample to (H, W)
    (align_corners=False); per-sample min-max normalize with eps=1e-8. Returns (B, H, W).
    Hooks must be removed before returning, even on error."""
    # TODO
    raise NotImplementedError
''', r'''
def grad_cam(model, target_layer, x, class_idx):
    """model: CNN returning logits (B, K); target_layer: a submodule (e.g. the last conv) whose output is A (B, k, h, w);
    x: (B, C, H, W); class_idx: int or (B,) long.
    weights = mean over (h, w) of dy_c/dA; cam = ReLU(sum_k weights_k * A_k); bilinear upsample to (H, W)
    (align_corners=False); per-sample min-max normalize with eps=1e-8. Returns (B, H, W).
    Hooks must be removed before returning, even on error."""
    store = {}

    def fwd_hook(module, inp, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        x = x.detach().clone().requires_grad_(True)   # make sure the graph exists even with frozen params
        model.zero_grad(set_to_none=True)
        logits = model(x)
        B = logits.shape[0]
        idx = torch.as_tensor(class_idx, device=logits.device).expand(B) if torch.as_tensor(class_idx).dim() == 0 \
            else torch.as_tensor(class_idx, device=logits.device)
        logits.gather(1, idx[:, None]).sum().backward()
    finally:
        handle.remove()
    A, G = store["act"].detach(), store["grad"].detach()
    w = G.mean(dim=(2, 3), keepdim=True)                         # (B, k, 1, 1)
    cam = F.relu((w * A).sum(dim=1, keepdim=True))               # (B, 1, h, w)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    mn = cam.amin(dim=(-2, -1), keepdim=True)
    mx = cam.amax(dim=(-2, -1), keepdim=True)
    return (cam - mn) / (mx - mn + 1e-8)
'''),
    code(r'''
# tests: a fixed-weight CNN whose class-0 evidence is "a bright square" and class-1 evidence is "dark background"
class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 2, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(2, 2, 3, padding=1)
        self.fc = nn.Linear(2, 3)
    def forward(self, x):
        a = self.pool(F.relu(self.conv1(x)))
        a = F.relu(self.conv2(a))
        return self.fc(a.mean(dim=(2, 3)))

net = TinyCNN().double()
with torch.no_grad():
    box = torch.ones(3, 3, dtype=torch.float64) / 9
    net.conv1.weight.zero_(); net.conv1.weight[0, 0] = box; net.conv1.weight[1, 0] = -box
    net.conv1.bias.copy_(torch.tensor([0.0, 0.5]))             # ch0: brightness, ch1: background detector
    net.conv2.weight.zero_(); net.conv2.weight[0, 0] = box; net.conv2.weight[1, 1] = box
    net.conv2.bias.zero_()
    net.fc.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]))
    net.fc.bias.zero_()

torch.manual_seed(0)
img = 0.02 * torch.randn(2, 1, 32, 32, dtype=torch.float64)
r0, c0 = (18, 4), (6, 20)                                       # square top-left per sample (8x8)
for b, (rr, cc) in enumerate([(18, 4), (6, 20)]):
    img[b, 0, rr:rr + 8, cc:cc + 8] += 1.0

cam0 = grad_cam(net, net.conv2, img, 0)
assert cam0.shape == (2, 32, 32) and cam0.min() >= 0 and cam0.max() <= 1
for b, (rr, cc) in enumerate([(18, 4), (6, 20)]):
    pk = int(cam0[b].argmax()); py, px = pk // 32, pk % 32
    assert rr <= py < rr + 8 and cc <= px < cc + 8, f"class-0 CAM peak {(py, px)} outside the square"
    inside = cam0[b, rr:rr + 8, cc:cc + 8].mean()
    assert inside > 3 * cam0[b].mean()
# class 1 (background): low inside the square
cam1 = grad_cam(net, net.conv2, img, torch.tensor([1, 1]))
for b, (rr, cc) in enumerate([(18, 4), (6, 20)]):
    assert cam1[b, rr + 3:rr + 5, cc + 3:cc + 5].max() < 0.1 and cam1[b].mean() > 0.5
# class 2 has only negative weights -> CAM is all zero, no NaN
cam2 = grad_cam(net, net.conv2, img, 2)
assert torch.isfinite(cam2).all() and cam2.abs().max() == 0
# hooks were removed
assert len(net.conv2._forward_hooks) == 0
# Grad-CAM == CAM for a GAP + linear head (single-channel classes here)
with torch.no_grad():
    A = F.relu(net.conv2(net.pool(F.relu(net.conv1(img)))))
    for c, camc in ((0, cam0), (1, cam1)):
        ref = F.relu(torch.einsum("k,bkhw->bhw", net.fc.weight[c], A))[:, None]
        ref = F.interpolate(ref, size=(32, 32), mode="bilinear", align_corners=False)[:, 0]
        ref = (ref - ref.amin((-2, -1), keepdim=True)) / (ref.amax((-2, -1), keepdim=True) - ref.amin((-2, -1), keepdim=True) + 1e-8)
        assert close(camc, ref, atol=1e-4)   # eps=1e-8 acts at different absolute scales
print("✅ grad_cam")
print(f"total runtime so far: {time.time() - _T0:.1f}s")
'''),

    # ------------------------------------------------------------------ pitfalls
    md(r'''
## 11. Pitfalls checklist (check item by item after writing the code)

| Topic | Common mistakes | How to avoid / how to test |
|---|---|---|
| ViT | forgetting that cls also has a pos-emb; forgetting `transpose(1,2)` after `flatten(2)` → $(B, D, N)$ | write shape comments; batch independence test |
| pos-emb interpolation | reshaping the grid as $(w, h)$; interpolating cls too; feeding channels-last directly to `F.interpolate` | non-square grid + row/col coordinate-channel test |
| MAE | wrong `ids_restore` (should be `argsort(ids_shuffle)`); averaging the loss over all patches; `gather` index not expanded to D | check the mask is 0 at `ids_keep`; gradient is 0 at visible positions |
| Swin | `view` vs `reshape` (non-contiguous after permute); roll direction reversed; mask broadcast only to batch and not to heads; relative index using key−query | partition/reverse are inverses; align with the dense block-mask reference |
| DiT | LN with affine; wrong chunk order; gate not multiplied; forgetting to zero-init the final linear | at init the block output is exactly equal to its input |
| Video attention | temporal branch uses `view` directly after permute; causal mask direction reversed (should be $t_k \le t_q$) | compare with block-masked full attention; perturb the last frame |
| 3D RoPE | the three segments share the same $d$ for frequencies; axes and chunks mismatched; odd dimensions | change only the h coordinate → only the h segment changes |
| AR rollout | predicted frame not appended; window index off-by-one; action misaligned with the frame by one step | record the context length at each step; changing one action only affects what follows |
| CLIP | not normalized; temperature used directly as a learnable linear quantity (can go negative); only one-directional CE | loop reference; gradient is 0 after clamp |
| LoRA | A and B both 0; forgetting to freeze the base's bias; merging twice | parameter count; merge is idempotent |
| KD | `kl_div` argument order/`log_target`; `reduction='mean'`; forgetting $T^2$; teacher not detached | align with a hand-written KL; student==teacher → 0 |
| Grad-CAM | hook not removed; taking the gradient of softmax rather than logits (saturates); dividing an all-zero map by 0 | `_forward_hooks` is empty; an all-negative class returns 0 |
'''),

    # ------------------------------------------------------------------ Q&A
    md(r'''
## 12. Interview follow-up Q&A

**Q1. Why does a ViT need pos-emb? Besides interpolation, what other options exist when the resolution changes?**
<details><summary>Answer</summary>

Self-attention is equivariant to token permutation (without position information, shuffling the patches shuffles the output accordingly, while the cls output is unchanged), so position must be injected. When the resolution changes: (1) bicubic-interpolate the learned abs pos-emb and then fine-tune (the standard DeiT/ViT recipe); (2) use 2D sincos (can be generated directly for the new grid); (3) relative positions (Swin's bias table, 2D/3D RoPE) naturally support any length and extrapolate better; (4) FlexiViT also resizes the patch-embed kernel (PI-resize) to support different patch sizes. In addition, a conv stem / CPE (conditional position encoding, producing position information with a depthwise conv) can also handle arbitrary resolutions.
</details>

**Q2. Why does MAE use a high 75% mask ratio? Why does the encoder process only the visible tokens?**
<details><summary>Answer</summary>

Images are extremely spatially redundant; at a low mask ratio the reconstruction can be done by interpolating neighboring pixels, so no semantics are learned; 75% forces the model to reason holistically. Encoding only the visible tokens (25%) cuts the encoder compute to about 1/4 (attention to 1/16), so you can use a large encoder + a lightweight decoder; mask tokens are introduced only in the decoder, avoiding a distribution mismatch between pretraining (with mask tokens) and downstream (without). Video MAE (VideoMAE) uses 90%+ and even tube masking, because temporal redundancy is even greater.
</details>

**Q3. Why does Swin's shifted window use cyclic shift + mask rather than padding?**
<details><summary>Answer</summary>

Directly offsetting the window grid by $M/2$ would make the boundary windows smaller, changing the number of windows from $\lceil H/M\rceil^2$ to $(\lceil H/M\rceil + 1)^2$, with unequal sizes that cannot be batched; padding to whole windows wastes compute. After a cyclic shift the number of windows is unchanged and the sizes are uniform, so one batched attention suffices, at the cost of only an additive mask (-100) that screens out tokens from the opposite edge. Finally you roll back.
</details>

**Q4. How does adaLN-Zero differ from plain adaLN, cross-attention, and in-context conditioning?**
<details><summary>Answer</summary>

adaLN: the condition regresses the LN's scale/shift; adaLN-Zero additionally regresses a residual gate and zero-initializes the regression layer so that every block is the identity at init (similar to the γ=0 of the last BN in a ResNet, or Fixup), which trains large models more stably; in the DiT paper it has the best FID and the lowest compute overhead. Cross-attention suits sequence conditions (text, multi-token action), at a cost of ~15% FLOPs. In-context: the condition is extra tokens, with no extra parameters but an indirect effect. A common combination in world models: timestep via adaLN; per-frame action via per-frame adaLN (shared by all tokens within a frame) or an additive embedding; text/prompt via cross-attn.
</details>

**Q5. In AR video diffusion, how do the KV cache, the sliding window, and the position encoding work together?**
<details><summary>Answer</summary>

When generating each frame, you only compute Q for the N tokens of the new frame and cache K/V of the old frames; with a sliding window you drop the K/V of the oldest frame (ring buffer). This requires that the cached K be independent of its "absolute position" or that the position encoding be relative: in RoPE, K is rotated by its own position and the score depends only on the relative difference, so the old K stays valid after the window slides; if you use a learned absolute position encoding on the "index within the window" (the toy model in Section 6 of this notebook), sliding the window changes every frame's pos → the cache is invalid and must be recomputed. Also, in the diffusion setting the context frames should be cached once in a clean (or fixed small-noise) state, while the current frame has to be recomputed at every denoising step (only the context part is cached).
</details>

**Q6. What are the limitations of divided space-time attention? What are the alternatives?**
<details><summary>Answer</summary>

The interaction between (t, n) and (t', n') needs two hops (time first, then space), which models large motion poorly (when the same object sits in different patches in different frames) -- the temporal branch only looks at the same position. Alternatives: full 3D attention (expensive), local 3D windows (Video Swin), temporal attention with a larger spatial neighborhood, token merging/downsampling followed by global attention (e.g. full attention after a latent-compression VAE; Sora/HunyuanVideo and others take the full 3D + heavy compression route), and frame-causal block attention (AR world models).
</details>

**Q7. Why does CLIP's batch size matter? How does SigLIP address it?**
<details><summary>Answer</summary>

InfoNCE is a B-way classification with B−1 negatives; the larger B is, the harder the negatives and the higher the MI lower bound $\log B$, and the better the results (CLIP used 32k). But the softmax needs global normalization → in distributed training you must all-gather all embeddings and build a $B\times B$ matrix. SigLIP treats each pair as an independent binary classification with no row normalization, so the computation can be exchanged in chunks (the "chunked" implementation) with $O(b^2)$ memory per device; it also does better at small batch sizes, and the gains saturate beyond a batch of ~32k. Negatives vastly outnumber positives, so the bias is initialized to −10 to keep the early phase from being dominated by negatives.
</details>

**Q8. How do you choose LoRA's rank? When is it not suitable? What variants exist?**
<details><summary>Answer</summary>

Empirically r=4-64; when the task is close to the pretraining distribution, a low rank suffices (the intrinsic rank of the weight update is low). Not suitable: when you need to learn a lot of new knowledge / a new modality / a large distribution shift (full fine-tuning or a higher rank is better). Variants: QLoRA (4-bit base + LoRA), DoRA (decompose into magnitude and direction), rsLoRA ($\alpha/\sqrt r$ scaling), LoRA+ (different learning rates for A/B); it can also be placed on MLPs and convs (style LoRA for diffusion). Multiple LoRAs can be added with weights at inference (style mixing), but they interfere with each other.
</details>

**Q9. Why are soft targets useful in distillation? What are the counterparts for world models / diffusion?**
<details><summary>Answer</summary>

Soft targets carry "dark knowledge": the relative probabilities among the incorrect classes (which classes are similar), providing far more per-sample information than one-hot, low-variance gradients, and a regularizing effect. The larger T is, the more it emphasizes the structure among low-probability classes. The diffusion counterpart: step distillation (progressive distillation, consistency models, DMD / distribution matching distillation) distills a many-step teacher into a 1-4 step student -- crucial for real-time interactive world models (interactive generation requires low-latency frame-by-frame sampling); there is also distillation from a bidirectional teacher → a causal AR student (e.g. the CausVid / Self-Forcing line).
</details>

**Q10. What are Grad-CAM's limitations? How do you do it for a Transformer?**
<details><summary>Answer</summary>

Resolution is limited by the spatial size of the target layer (coarse, needs upsampling); averaging gradients fails in saturated regions (improved by Grad-CAM++ / Score-CAM); it is only a correlational explanation with no causal guarantee (you should run faithfulness tests such as deletion/insertion); take the gradient w.r.t. logits rather than post-softmax probabilities to avoid saturation and cross-class coupling. For Transformers: reshape the patch tokens of the last layer (or the second-to-last, since the last layer has weak gradients for tokens other than cls) into $(D, h, w)$ as the feature map; or attention rollout (multiply the per-layer attentions, each with identity added); or Chefer et al.'s gradient-weighted attention relevance.
</details>
'''),
]
