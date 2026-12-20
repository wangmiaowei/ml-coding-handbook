# ML Coding Cheat Sheet

## First 30 seconds
> "Let me restate the problem and confirm shapes and assumptions first. … My plan is X. The tricky parts are A and B. I'll write a simple correct version first, test it on a tiny example, then handle edge cases."

## BatchNorm (PyTorch conventions) — Chapter 07
- `x: (N, C, *)` → reduce over `dims = [0] + list(range(2, x.dim()))`; reshape params to `(1, C, 1, 1…)`
- train: normalize with the **biased** var; `running = (1-m)*running + m*batch`, running_var uses the **unbiased** var (×n/(n-1)), updated under `torch.no_grad()`; `momentum=0.1` is the weight of the **new** value (Keras uses the opposite convention)
- eval: use running stats, don't update buffers; buffers via `register_buffer`
- eps inside the sqrt: `(x-μ) * rsqrt(var+eps)`
- `N*H*W == 1` in training → error; constant channel → output = β
- backward (compact): `dx = (s/m) * (m*dxh - dxh.sum(0) - xh*(dxh*xh).sum(0))`, `dxh = dout*γ`, `s = rsqrt(var+eps)`; sanity: `sum(dx)=0`, `sum(dx*xh)=0` (train mode only)
- multi-device stats merge: `n=Σn_k; μ=Σn_kμ_k/n; M2=Σ[M2_k + n_k(μ_k-μ)²]; var=M2/n`
- fold into conv: `scale=γ/√(rv+eps); W'=W*scale; b'=(b-rm)*scale+β`

## Reduction axes (x: N,C,H,W) — Chapter 08
| BN | LN | IN | GN | RMSNorm |
|---|---|---|---|---|
| (N,H,W) → (C,) | (C,H,W) → (N,) | (H,W) → (N,C) | reshape (N,G,C/G,H,W), reduce (C/G,H,W) | no mean subtraction, `x * rsqrt(mean(x²)+eps)` |

## Numerics — Chapter 03
- softmax/logsumexp: subtract the max first; a fully `-inf` row → NaN, handle it explicitly
- CE from logits: `logp = z - logsumexp(z)`; gradient `(softmax - onehot)/N`
- BCE with logits: `max(x,0) - x*y + log1p(exp(-|x|))`
- never compute variance as `E[x²]-E[x]²` (catastrophic cancellation) → two-pass / Welford
- fp16 max is 65504; accumulate statistics in fp32
- `torch.var` defaults to unbiased; `np.var` defaults to biased

## Attention — Chapters 10, 13, 15
- `scores = q @ k.transpose(-2,-1) / sqrt(Dh)`, shape `(B,H,Tq,Tk)`
- causal: `torch.ones(T,T).tril().bool()` (True = may attend); with a KV cache, query i's absolute position is P+i
- heads: `(B,T,D) → view(B,T,H,Dh) → transpose(1,2)`; back: `transpose(1,2).reshape(B,T,D)` (`view` after `transpose` fails → `reshape`)
- online softmax: `m_new=max(m,m_blk); l = l*exp(m-m_new) + Σexp(s-m_new); o = o*exp(m-m_new) + exp(s-m_new)@v`
- frame-causal (video): frame id `f = idx // P`, mask = `f_q[:,None] >= f_k[None,:]`
- KV-cache bytes = `2 · layers · heads · Dh · tokens · bytes_per_value`
- left-padded batched generation: attention mask + position ids that skip the pads

## Conv — Chapter 09
- output size: `floor((H + 2p - d(k-1) - 1)/s) + 1`
- im2col: `x.unfold(2,kH,s).unfold(3,kW,s)` → `(N,C,Ho,Wo,kH,kW)` → matmul with `w.reshape(Co,-1)`
- causal temporal conv: pad `kT-1` frames on the **past** side only

## Diffusion / flow — Chapters 20–22
- `x_t = √ab·x0 + √(1-ab)·ε`; `ab[t]` needs `view(-1,1,1,1)` before broadcasting
- DDPM step: `μ = (x - β/√(1-ab)·ε̂)/√α`, add `√β̃·z` when t > 0
- CFG: `ε̂ = ε_u + w(ε_c - ε_u)`; ~10% label dropout during training; one 2B forward pass
- flow matching: `x_t = (1-t)x0 + t·ε`, target `ε - x0`, Euler integration
- inpainting (replacement / RePaint): each step `x = m·x_model + (1-m)·q(x_{t-1}|x0_known)`
- SDS: `g = w(t)(ε̂(x_t) - ε)` (no backprop through the denoiser), `loss = 0.5·||x - (x-g).detach()||²`

## Image rotation — Chapter 17
- ask: degrees? counter-clockwise? center `((W-1)/2, (H-1)/2)`? keep size or expand? nearest/bilinear? fill?
- **inverse mapping** (for every output pixel find its source); forward mapping leaves holes
- y points down. Inverse map for CCW-on-screen θ: `x = cx + cosθ(x'-cx) - sinθ(y'-cy)`, `y = cy + sinθ(x'-cx) + cosθ(y'-cy)`
- expanded canvas: `W' = ceil(W|cosθ| + H|sinθ|)`, `H' = ceil(W|sinθ| + H|cosθ|)`
- test 0/90/180/270 against `torch.rot90`; batched via `affine_grid` — mind the aspect ratio

## Histogram → loss — Chapter 19
- hard binning has zero gradient → not trainable
- soft histogram: each sample is N(x_i, σ²); bin mass = `Φ((e_{k+1}-x)/σ) - Φ((e_k-x)/σ)`; σ→0 recovers the hard version
- alternatives: KDE, 1-D W1 by sorting, MMD with Gaussian kernels, sliced Wasserstein

## Vision — Chapter 16
- `align_corners=False`: `x_norm = (2i+1)/W - 1`; `True`: `x_norm = 2i/(W-1) - 1`; grid's last dim is **(x, y)**
- backward warp: `grid = base + flow`, then sample; upsampling a flow field must also scale its values
- NMS: sort by score, suppress IoU > threshold

## Backprop — Chapter 04
- `Y = XW + b`: `dX = dY Wᵀ`, `dW = Xᵀ dY`, `db = dY.sum(0)`
- ReLU: `dX = dY * (X > 0)`; sigmoid: `σ(1-σ)`; tanh: `1-tanh²`
- gradient check in float64 with central differences

## Evaluation — Chapter 24
- pass@k = `1 - C(n-c,k)/C(n,k)` computed as a product; bootstrap CIs; paired comparisons on the same items; ECE + temperature scaling

## Practical rounds — Chapters 25–27
- write each level's tests before moving to the next level; keep invariants explicit
- inject clocks / RNGs / sleep functions to make time and randomness testable
- threads for I/O-bound work, processes for CPU-bound work, asyncio for many concurrent I/O tasks

## Testing checklist (say it for every problem)
1. a hand-computed 2×2 example  2. compare to a reference implementation
3. property tests (mean≈0 / var≈1, invariances, sums to zero, causality)
4. edge cases: batch = 1, length 0, fully masked, extreme values, fp16, non-divisible sizes

## When stuck
"I'm deciding between X and Y…" / "Let me write the shapes down…" / "Let me test with T=3 to check the off-by-one."
