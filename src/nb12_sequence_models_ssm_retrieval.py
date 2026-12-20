from build import md, code, ex

CELLS = [
    md(r'''
# 12 · Sequence Models, SSMs & Retrieval: RNN/LSTM, linear-RNN parallel scan, Mamba-style selective SSM, TF-IDF + retrieval

Topics that commonly appear in public question banks ("implement an RNN / LSTM from scratch", "selective state space model", "TF-IDF", "exact cosine top-k retrieval for RAG") and that complement the attention chapters.
Why they matter: **long-video and other very-long-sequence models must handle long time series**, and recurrent / SSM-style architectures (constant-memory state) are another route besides attention + KV cache; an interviewer may follow up with "what happens if you replace attention with a recurrence?".

**Learning goals**: hand-write an LSTM cell and match `nn.LSTM`; understand the **associative scan** of linear recurrences (parallel vs sequential, numerical stability); write sequential and chunked implementations of a simplified selective SSM; TF-IDF + cosine top-k.
**Estimated time**: 2 hours.
'''),
    code(r'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

torch.manual_seed(0)
print("torch", torch.__version__)
'''),
    md(r'''
## 1 · LSTM from scratch (matching the weight layout of `nn.LSTM`)

**Notation.** Input $x_t \in \mathbb R^{D}$, hidden state $h_t \in \mathbb R^{H}$, cell state $c_t \in \mathbb R^{H}$, for $t = 1..T$ with $h_0, c_0$ given. Parameters $W_{ih}\in\mathbb R^{4H\times D}$, $W_{hh}\in\mathbb R^{4H\times H}$, $b_{ih}, b_{hh}\in\mathbb R^{4H}$. Formulas use column vectors; the code uses a batch of row vectors, so $W x$ becomes `x @ W.T`. $\sigma$ is the logistic sigmoid, $\odot$ the element-wise product.

$$\begin{aligned}
(\hat i_t,\hat f_t,\hat g_t,\hat o_t) &= \text{split}_4\big(W_{ih}x_t + b_{ih} + W_{hh}h_{t-1} + b_{hh}\big) \quad(\text{order: } i, f, g, o;\ \text{each in } \mathbb R^H)\\
i_t = \sigma(\hat i_t),\ f_t &= \sigma(\hat f_t),\ o_t = \sigma(\hat o_t) \in (0,1)^H,\qquad g_t = \tanh(\hat g_t)\in(-1,1)^H\\
c_t &= f_t\odot c_{t-1} + i_t\odot g_t,\qquad h_t = o_t\odot\tanh(c_t)
\end{aligned}$$

- $f_t$ (forget gate) decides, per coordinate, which fraction of the old cell to keep; $i_t$ (input gate) how much of the candidate $g_t$ to write; $o_t$ (output gate) how much of the squashed cell to expose as $h_t$.
- The two biases always appear as a sum $b_{ih}+b_{hh}$, so only the sum is identifiable (PyTorch keeps both for compatibility with fused GPU kernels).
- Cost per step: $O(4H(D+H))$ MACs; the input projection $W_{ih}x_t$ does not depend on $h_{t-1}$, so it is precomputed for all $t$ in one GEMM (as the solution does); only $W_{hh}h_{t-1}$ is inherently sequential.

⚠️ PyTorch's gate order is **i, f, g, o**; `weight_ih_l0` has shape `(4H, D)`. In an interview, first confirm batch_first.
'''),
    ex(r'''
def lstm_forward(x, h0, c0, W_ih, W_hh, b_ih, b_hh):
    """x: (B, T, D) batch_first; h0, c0: (B, H); W_ih: (4H, D); W_hh: (4H, H); biases (4H,).
    Return (out (B, T, H), (h_T, c_T))."""
    # TODO
    raise NotImplementedError
''', r'''
def lstm_forward(x, h0, c0, W_ih, W_hh, b_ih, b_hh):
    """x: (B, T, D) batch_first; h0, c0: (B, H); W_ih: (4H, D); W_hh: (4H, H); biases (4H,).
    Return (out (B, T, H), (h_T, c_T))."""
    h, c = h0, c0
    xw = x @ W_ih.T + b_ih                       # precompute input projections for all steps: (B, T, 4H)
    outs = []
    for t in range(x.shape[1]):
        gates = xw[:, t] + h @ W_hh.T + b_hh
        i, f, g, o = gates.chunk(4, dim=-1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        outs.append(h)
    return torch.stack(outs, 1), (h, c)
'''),
    code(r'''
torch.manual_seed(0)
B, T, D, Hd = 3, 6, 5, 4
lstm = nn.LSTM(D, Hd, batch_first=True).double()
x = torch.randn(B, T, D, dtype=torch.float64)
h0 = torch.randn(1, B, Hd, dtype=torch.float64); c0 = torch.randn(1, B, Hd, dtype=torch.float64)
ref_out, (ref_h, ref_c) = lstm(x, (h0, c0))
out, (h, c) = lstm_forward(x, h0[0], c0[0], lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0)
assert_close(out, ref_out); assert_close(h, ref_h[0]); assert_close(c, ref_c[0])
print("✅ LSTM matches nn.LSTM")
'''),
    md(r'''
### Follow-up: what about variable-length sequences?
Padded positions must not update the state: `h = where(mask_t, h_new, h_old)` (equivalent to `pack_padded_sequence`). The h at the last **valid** time step is the sequence representation.

Why this is exact: with right padding, sequence $b$ has valid steps $t < \ell_b$ followed only by padding. For $t \ge \ell_b$ the `where` copies the old state, so by induction $(h_t, c_t) = (h_{\ell_b-1}, c_{\ell_b-1})$ for all $t\ge \ell_b$, and the final state equals the state after the last valid step, which is exactly what the packed (unpadded) run computes. Computing `h_new` on padding and then discarding it wastes work but cannot change the result, because `where` selects values rather than multiplying by a 0/1 mask (a multiplication would turn an `inf` in a discarded value into `NaN`, since `inf * 0 = NaN`).
'''),
    ex(r'''
def lstm_forward_masked(x, lengths, W_ih, W_hh, b_ih, b_hh):
    """Like lstm_forward with zero initial state, but sequence b only has lengths[b] valid steps.
    Padded steps must not change (h, c); outputs at padded steps are 0.
    Return (out (B, T, H), h_last (B, H)) where h_last is the state after the last valid step."""
    # TODO
    raise NotImplementedError
''', r'''
def lstm_forward_masked(x, lengths, W_ih, W_hh, b_ih, b_hh):
    """Like lstm_forward with zero initial state, but sequence b only has lengths[b] valid steps.
    Padded steps must not change (h, c); outputs at padded steps are 0.
    Return (out (B, T, H), h_last (B, H)) where h_last is the state after the last valid step."""
    B, T, _ = x.shape
    Hd = W_hh.shape[1]
    h = x.new_zeros(B, Hd); c = x.new_zeros(B, Hd)
    xw = x @ W_ih.T + b_ih
    outs = []
    for t in range(T):
        i, f, g, o = (xw[:, t] + h @ W_hh.T + b_hh).chunk(4, -1)
        c_new = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_new = torch.sigmoid(o) * torch.tanh(c_new)
        m = (t < lengths)[:, None]
        h, c = torch.where(m, h_new, h), torch.where(m, c_new, c)
        outs.append(h_new * m)
    return torch.stack(outs, 1), h
'''),
    code(r'''
lengths = torch.tensor([6, 2, 4])
out_m, h_last = lstm_forward_masked(x, lengths, lstm.weight_ih_l0, lstm.weight_hh_l0, lstm.bias_ih_l0, lstm.bias_hh_l0)
packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
ref_p, (ref_hn, _) = lstm(packed)
ref_pad, _ = nn.utils.rnn.pad_packed_sequence(ref_p, batch_first=True, total_length=T)
assert_close(out_m, ref_pad); assert_close(h_last, ref_hn[0])
print("✅ masked LSTM matches pack_padded_sequence")
'''),
    md(r'''
## 2 · Linear recurrence and parallel scan (parallel / associative scan)

**Setup.** Linear RNN: $h_t = a_t \odot h_{t-1} + b_t$ for $t = 0..T-1$, with $h_{-1} = 0$, where $a_t, b_t, h_t \in \mathbb R^{D}$ (one independent scalar recurrence per coordinate, i.e. a *diagonal* transition; batch dims are carried along). $a_t, b_t$ are known in advance (they do not depend on $h$), e.g. $\bar A_t$ and $\bar B_t x_t$ after SSM discretization (Section 3). That is what makes the recurrence parallelizable; an LSTM's gates depend on $h_{t-1}$, so it is not.

**Unrolled form** (induction on $t$): $h_t = \sum_{s\le t}\big(\prod_{r=s+1}^{t} a_r\big) b_s$ (empty product = 1). Base $t=0$: $h_0 = b_0$ ✓. Step: $a_{t+1}h_t + b_{t+1} = \sum_{s\le t}\big(\prod_{r=s+1}^{t+1} a_r\big)b_s + b_{t+1}$, which is the formula at $t+1$ (the last term is $s = t+1$ with an empty product) ✓.

**Five ways to compute it** (work = total operations, depth = longest chain of dependent operations; per coordinate):
- **Sequential**: work $O(T)$, depth $O(T)$ → $T$ dependent steps, poor GPU utilization.
- **Parallel (cumprod/cumsum version)**: let $P_t=\prod_{r\le t}a_r$. If all $P_s \ne 0$, then $\prod_{r=s+1}^{t}a_r = P_t/P_s$ and $h_t = P_t\sum_{s\le t} b_s/P_s$: one `cumprod` + one `cumsum`. ⚠️ **Numerical disaster** (quantified below): $P_t$ decays exponentially, underflows to 0, $b_s/P_s$ overflows to `inf`, and $0\cdot\infty = $ `NaN`.
- **Log space** (requires $a_t > 0$ and $b_t \ge 0$ so that the logs exist): $\log P_t = \text{cumsum}(\log a)$, $\log h_t = \log P_t + \log\sum_{s\le t}\exp(\log b_s - \log P_s)$, where the inner term is `logcumsumexp`.
- **Chunked**: split the time axis into chunks of length $L$; inside a chunk use the closed form (products of at most $L$ factors cannot underflow when $L$ is small), and carry the state between chunks sequentially. Work $O(TL)$ per coordinate for the $(L\times L)$ decay matrices, sequential depth $T/L$. This is the structure used by Mamba-2-style SSD kernels and chunked linear attention.
- **Associative scan** (see the proof below): work $O(T)$ (Blelloch) or $O(T\log T)$ (Hillis–Steele), depth $O(\log T)$, using only multiplications and additions: no division, no log.

**The associative operator and its proof.** Represent step $t$ by the affine map $\phi_t(h) = a_t h + b_t$, stored as the pair $(a_t, b_t)$. Applying $\phi_1$ and then $\phi_2$ gives $\phi_2(\phi_1(h)) = a_2(a_1 h + b_1) + b_2 = (a_1a_2)h + (a_2b_1 + b_2)$, so define
$$(a_1,b_1)\bullet(a_2,b_2) = (a_1a_2,\ a_2b_1+b_2)\qquad(\text{"first 1, then 2"}).$$
*Associativity*, by direct expansion:
$$\big((a_1,b_1)\bullet(a_2,b_2)\big)\bullet(a_3,b_3) = (a_1a_2,\ a_2b_1+b_2)\bullet(a_3,b_3) = (a_1a_2a_3,\ a_3a_2b_1 + a_3b_2 + b_3),$$
$$(a_1,b_1)\bullet\big((a_2,b_2)\bullet(a_3,b_3)\big) = (a_1,b_1)\bullet(a_2a_3,\ a_3b_2+b_3) = (a_1a_2a_3,\ a_2a_3b_1 + a_3b_2+b_3).$$
The two agree (element-wise products commute). Conceptually this is no accident: $\bullet$ is composition of affine maps, and function composition is always associative. The operator is **not commutative** (order of time steps matters), has identity $(1, 0)$, and with $h_{-1}=0$ the state is the second component of the prefix product: $h_t = \big[(a_0,b_0)\bullet\cdots\bullet(a_t,b_t)\big]_2$. Associativity is exactly what allows the prefix products to be computed in any bracketing, e.g. as a balanced tree of depth $\lceil\log_2 T\rceil$. (For a full matrix transition $A_t$ the same holds with $(A_1,b_1)\bullet(A_2,b_2) = (A_2A_1, A_2b_1+b_2)$, but each combine then costs a $D\times D$ matrix product.)

**Stability analysis of the cumprod formula** (constant $a_t = a \in (0,1)$, $b_t = 1$, exact answer $h_t = (1-a^{t+1})/(1-a) \to 1/(1-a)$):
1. $P_t = a^{t+1}$. In float64 the smallest positive (subnormal) number is $\approx 4.9\times10^{-324} = 2^{-1074}$, so for $a = 1/2$, $P_t$ becomes exactly 0 once $t+1 > 1074$; and $1/P_t = 2^{t+1}$ exceeds the largest double ($\approx 1.8\times10^{308} \approx 2^{1024}$) once $t+1 \ge 1024$. In float32 the thresholds are $t+1 \approx 150$ and $128$. So the formula fails after a few hundred steps in float32, even though $h_t$ itself is perfectly bounded.
2. Even before overflow, $h_t = P_t\cdot S_t$ multiplies a tiny number by a huge one; each is rounded with relative error $\approx\varepsilon$, so the product is still accurate to $O(\varepsilon)$ relative error, but subnormal $P_t$ have fewer significant bits, so accuracy degrades before the outright failure.
3. **Log space** removes both problems: $\log P_t = -(t+1)\ln 2$ is a moderate number, and `logcumsumexp` evaluates $\log\sum_s e^{u_s}$ with a running max subtracted so every exponential is $\le 1$. The remaining error: $\log h_t$ is the sum of two large terms of opposite sign ($\log P_t \approx -1386$ and $\text{LSE}_t \approx +1387$ at $t = 2000$), each with absolute rounding error $\approx \varepsilon\cdot|\log P_t|$; an absolute error $\delta$ in $\log h$ is a relative error $\approx\delta$ in $h$. So the relative error grows **linearly in $T$**: $\approx 2\times10^{-16}\cdot 1400 \approx 3\times10^{-13}$ in float64, but $\approx 6\times10^{-8}\cdot 1400 \approx 10^{-4}$ in float32. This is one reason production kernels prefer chunking, which keeps every exponent bounded by the chunk length.
'''),
    ex(r'''
def linear_scan_sequential(a, b, h0=None):
    """a, b: (B, T, D). h_t = a_t * h_{t-1} + b_t, h_{-1} = h0 (default 0). Return (B, T, D)."""
    # TODO
    raise NotImplementedError

def linear_scan_log_space(a, b):
    """Same as sequential with h0 = 0, for a > 0 and b >= 0, computed WITHOUT a Python loop and
    stable for long sequences: log h_t = log P_t + logcumsumexp(log b_s - log P_s)."""
    # TODO
    raise NotImplementedError

def linear_scan_chunked(a, b, chunk=16):
    """Same as sequential with h0 = 0 for arbitrary-sign a, b. Within each chunk use the
    cumprod formula (safe because chunks are short); carry the state between chunks."""
    # TODO
    raise NotImplementedError
''', r'''
def linear_scan_sequential(a, b, h0=None):
    """a, b: (B, T, D). h_t = a_t * h_{t-1} + b_t, h_{-1} = h0 (default 0). Return (B, T, D)."""
    h = torch.zeros_like(b[:, 0]) if h0 is None else h0
    out = []
    for t in range(a.shape[1]):
        h = a[:, t] * h + b[:, t]
        out.append(h)
    return torch.stack(out, 1)

def linear_scan_log_space(a, b):
    """Same as sequential with h0 = 0, for a > 0 and b >= 0, computed WITHOUT a Python loop and
    stable for long sequences: log h_t = log P_t + logcumsumexp(log b_s - log P_s)."""
    logP = torch.cumsum(torch.log(a), dim=1)
    return torch.exp(logP + torch.logcumsumexp(torch.log(b) - logP, dim=1))

def linear_scan_chunked(a, b, chunk=16):
    """Same as sequential with h0 = 0 for arbitrary-sign a, b. Within each chunk use the
    cumprod formula (safe because chunks are short); carry the state between chunks."""
    B, T, D = a.shape
    h = torch.zeros(B, D, dtype=b.dtype, device=b.device)
    outs = []
    for s in range(0, T, chunk):
        ac, bc = a[:, s:s + chunk], b[:, s:s + chunk]
        L = ac.shape[1]
        # decay[t, s'] = prod_{r=s'+1..t} a_r for s' <= t (within chunk), via a small (L, L) product table
        cum = torch.cumprod(ac, dim=1)                                   # prod_{r<=t} a_r (chunk-local)
        idx = torch.arange(L, device=a.device)
        # build prod_{r=s'+1..t} a_r directly by masked products to avoid dividing by tiny values
        logabs = torch.log(ac.abs().clamp_min(1e-300))
        neg = (ac < 0).to(ac.dtype)
        clog = torch.cumsum(logabs, 1); cneg = torch.cumsum(neg, 1)
        lmat = clog[:, :, None, :] - clog[:, None, :, :]                 # (B, t, s', D): sum_{r=s'+1..t} log|a_r|
        nmat = cneg[:, :, None, :] - cneg[:, None, :, :]
        sign = 1 - 2 * torch.remainder(nmat, 2)
        causal = (idx[:, None] >= idx[None, :])[None, :, :, None]
        decay = torch.where(causal, sign * torch.exp(lmat), torch.zeros_like(lmat))
        hc = (decay * bc[:, None, :, :]).sum(2) + cum * h[:, None, :]     # intra-chunk + carried state
        outs.append(hc)
        h = hc[:, -1]
    return torch.cat(outs, 1)
'''),
    code(r'''
torch.manual_seed(0)
a = torch.rand(2, 50, 3, dtype=torch.float64) * 0.5 + 0.5; b = torch.rand(2, 50, 3, dtype=torch.float64)
ref = linear_scan_sequential(a, b)
assert_close(linear_scan_log_space(a, b), ref)
a2 = torch.randn(2, 50, 3, dtype=torch.float64).clamp(-0.99, 0.99); b2 = torch.randn(2, 50, 3, dtype=torch.float64)
assert_close(linear_scan_chunked(a2, b2, chunk=8), linear_scan_sequential(a2, b2))
assert_close(linear_scan_chunked(a2, b2, chunk=7), linear_scan_sequential(a2, b2))   # ragged last chunk
# the naive cumprod formula breaks on long sequences with strong decay
aL = torch.full((1, 2000, 1), 0.5, dtype=torch.float64); bL = torch.ones(1, 2000, 1, dtype=torch.float64)
P = torch.cumprod(aL, 1); naive = P * torch.cumsum(bL / P, 1)
print("naive cumprod formula finite?", torch.isfinite(naive).all().item(), "| log-space finite?", torch.isfinite(linear_scan_log_space(aL, bL)).all().item())
assert_close(linear_scan_log_space(aL, bL)[0, -1], torch.tensor([2.0], dtype=torch.float64))   # fixed point 1/(1-0.5)
print("✅ sequential == log-space == chunked scans")
'''),
    code(r'''
# worked example: the associative operator and a log-depth (Hillis-Steele) scan, self-contained
def combine(left, right):
    """(a1, b1) . (a2, b2) = (a1*a2, a2*b1 + b2): apply `left` first, then `right`."""
    (a1, b1), (a2, b2) = left, right
    return a1 * a2, a2 * b1 + b2

torch.manual_seed(1)
e1, e2, e3 = [(torch.randn(4, dtype=torch.float64), torch.randn(4, dtype=torch.float64)) for _ in range(3)]
lhs, rhs = combine(combine(e1, e2), e3), combine(e1, combine(e2, e3))
assert_close(lhs[0], rhs[0]); assert_close(lhs[1], rhs[1])                  # associative
assert not is_close(combine(e1, e2)[1], combine(e2, e1)[1])                 # but not commutative

def hillis_steele_scan(a, b):
    """Inclusive scan over dim 1 in ceil(log2 T) rounds; returns h with h_{-1} = 0."""
    A, Bv = a.clone(), b.clone()
    step, rounds = 1, 0
    while step < a.shape[1]:
        A_prev, B_prev = torch.ones_like(A), torch.zeros_like(Bv)          # identity element (1, 0)
        A_prev[:, step:], B_prev[:, step:] = A[:, :-step], Bv[:, :-step]   # element t - step (earlier)
        A, Bv = combine((A_prev, B_prev), (A, Bv))                         # earlier block first
        step, rounds = 2 * step, rounds + 1
    return Bv, rounds

a3 = torch.randn(2, 37, 3, dtype=torch.float64).clamp(-0.99, 0.99); b3 = torch.randn(2, 37, 3, dtype=torch.float64)
h, hs = torch.zeros(2, 3, dtype=torch.float64), []
for t in range(37):                                                         # sequential reference
    h = a3[:, t] * h + b3[:, t]; hs.append(h)
h_scan, rounds = hillis_steele_scan(a3, b3)
assert_close(h_scan, torch.stack(hs, 1))
print(f"T = 37 solved in {rounds} parallel rounds (ceil(log2 37) = {math.ceil(math.log2(37))})")
# the underflow / overflow thresholds quoted above (a = 1/2, P_t = 2^-(t+1))
for dt in (torch.float64, torch.float32):
    P = torch.cumprod(torch.full((1200,), 0.5, dtype=dt), 0)
    print(dt, "| first t with P_t == 0:", int((P == 0).nonzero()[0]), "| first t with 1/P_t == inf:", int(torch.isinf(1 / P).nonzero()[0]))
'''),
    md(r'''
## 3 · Mamba-style selective SSM (simplified, each input channel independent)

**Continuous-time model (one input channel).** State $h(\tau)\in\mathbb R^N$, scalar input $x(\tau)$, scalar output $y(\tau)$:
$$h'(\tau) = A\, h(\tau) + B\, x(\tau),\qquad y(\tau) = C^\top h(\tau) + D\,x(\tau),$$
with $A = \text{diag}(A_1,\dots,A_N)$, $A_n < 0$ (real, negative), $B, C \in \mathbb R^N$, $D\in\mathbb R$. In the model, each of the $D_m$ channels runs its own copy with its own $A$ row and its own step size, while $B_t, C_t$ are shared across channels.

**Discretization with step $\Delta>0$** (sample at $\tau_t$, $\tau_{t+1} = \tau_t + \Delta$):
1. **Zero-order hold (ZOH), exact under its assumption.** Assume $x(\tau) = x_t$ is constant on $[\tau_t, \tau_t+\Delta)$ (and $A, B$ constant there). The linear ODE has the exact solution (variation of constants)
   $$h(\tau_t+\Delta) = e^{\Delta A}h(\tau_t) + \Big(\int_0^{\Delta} e^{\sigma A}\,d\sigma\Big) B\,x_t = e^{\Delta A}h(\tau_t) + A^{-1}\big(e^{\Delta A} - I\big)B\,x_t.$$
   For diagonal $A$ this is per coordinate: $\bar A_n = e^{\Delta A_n}$, $\bar B_n = \frac{e^{\Delta A_n}-1}{A_n}B_n$.
2. **Forward Euler, first-order approximation.** $h(\tau+\Delta) \approx h(\tau) + \Delta h'(\tau)$ gives $\bar A_n = 1 + \Delta A_n$, $\bar B_n = \Delta B_n$. Its local error is $O(\Delta^2)$.
3. **What Mamba (and this notebook) use: a mix.** $\bar A_t = \exp(\Delta_t A)$ (the ZOH transition) and $\bar B_t = \Delta_t B_t$ (the Euler input matrix). Since $\frac{e^{\Delta A_n}-1}{A_n} = \Delta + \frac{\Delta^2 A_n}{2} + O(\Delta^3)$, the simplified $\bar B$ agrees with ZOH to first order in $\Delta$.
4. **Why exp for $A$ and not Euler** (stability). With $A_n<0$ and $\Delta>0$, $e^{\Delta A_n}\in(0,1)$ for **every** $\Delta$, so $|h_t|$ stays bounded for bounded inputs (unconditional stability). Euler's $1+\Delta A_n$ lies in $(-1,1)$ only if $\Delta < 2/|A_n|$; a larger step makes $|\bar A_n|>1$ and the recurrence diverges (see the cell below). Since $\Delta_t$ is produced by the network (softplus of a projection), unbounded steps must be safe.

**Selective SSM (discrete, as implemented).** $\Delta_t, B_t, C_t$ depend on the input at step $t$ ("selective"):
$$\bar A_t = \exp(\Delta_t A),\quad \bar B_t = \Delta_t B_t,\quad h_t = \bar A_t\odot h_{t-1} + \bar B_t x_t,\quad y_t = \langle C_t, h_t\rangle + D x_t.$$
Interpretation of the step size (per channel): $\Delta_t \to \infty$ gives $\bar A_t \to 0$, i.e. **reset** the state and write the current input; $\Delta_t \to 0$ gives $\bar A_t \to 1$ and $\bar B_t \to 0$, i.e. **ignore** the current input and keep the state.

Shapes (single layer, each channel d has its own N-dim state): `x: (B, T, Dm)`, `A: (Dm, N)`, `delta: (B, T, Dm)`, `Bt, Ct: (B, T, N)`, state `h: (B, Dm, N)`.
This is exactly the linear recurrence of Section 2 ($a=\bar A_t$, $b=\bar B_t x_t$, flattened over the $D_m\cdot N$ state coordinates), so a chunked scan can parallelize it. Costs: the sequential version uses $O(B\,T\,D_m N)$ time and $O(B\,D_m N)$ state memory; the scan version as written materializes all states, $O(B\,T\,D_m N)$ memory, which is why fused kernels keep the states in on-chip memory and write out only $y$.
'''),
    ex(r'''
def selective_ssm_sequential(x, delta, A, Bt, Ct, Dskip):
    """x, delta: (B, T, Dm); A: (Dm, N) negative; Bt, Ct: (B, T, N); Dskip: (Dm,).
    Return y: (B, T, Dm). Loop over T, state h: (B, Dm, N)."""
    # TODO
    raise NotImplementedError

def selective_ssm_scan(x, delta, A, Bt, Ct, Dskip, chunk=16):
    """Same output using linear_scan_chunked on the flattened (Dm*N) state."""
    # TODO
    raise NotImplementedError
''', r'''
def selective_ssm_sequential(x, delta, A, Bt, Ct, Dskip):
    """x, delta: (B, T, Dm); A: (Dm, N) negative; Bt, Ct: (B, T, N); Dskip: (Dm,).
    Return y: (B, T, Dm). Loop over T, state h: (B, Dm, N)."""
    Bsz, T, Dm = x.shape
    N = A.shape[1]
    h = x.new_zeros(Bsz, Dm, N)
    ys = []
    for t in range(T):
        dA = torch.exp(delta[:, t, :, None] * A[None])                  # (B, Dm, N)
        dBx = delta[:, t, :, None] * Bt[:, t, None, :] * x[:, t, :, None]
        h = dA * h + dBx
        ys.append((h * Ct[:, t, None, :]).sum(-1) + Dskip * x[:, t])
    return torch.stack(ys, 1)

def selective_ssm_scan(x, delta, A, Bt, Ct, Dskip, chunk=16):
    """Same output using linear_scan_chunked on the flattened (Dm*N) state."""
    Bsz, T, Dm = x.shape
    N = A.shape[1]
    a = torch.exp(delta[..., None] * A[None, None])                     # (B, T, Dm, N)
    b = delta[..., None] * Bt[:, :, None, :] * x[..., None]
    h = linear_scan_chunked(a.reshape(Bsz, T, Dm * N), b.reshape(Bsz, T, Dm * N), chunk).reshape(Bsz, T, Dm, N)
    return (h * Ct[:, :, None, :]).sum(-1) + Dskip * x
'''),
    code(r'''
torch.manual_seed(0)
Bsz, T, Dm, N = 2, 40, 3, 4
x = torch.randn(Bsz, T, Dm, dtype=torch.float64)
delta = F.softplus(torch.randn(Bsz, T, Dm, dtype=torch.float64))          # positive step sizes
A = -torch.exp(torch.randn(Dm, N, dtype=torch.float64))                    # negative real -> stable
Bt, Ct = torch.randn(Bsz, T, N, dtype=torch.float64), torch.randn(Bsz, T, N, dtype=torch.float64)
Dskip = torch.randn(Dm, dtype=torch.float64)
y_seq = selective_ssm_sequential(x, delta, A, Bt, Ct, Dskip)
assert_close(selective_ssm_scan(x, delta, A, Bt, Ct, Dskip, chunk=8), y_seq)
# causality: changing x at t=30 does not affect y before 30
x2 = x.clone(); x2[:, 30] += 3
assert_close(selective_ssm_sequential(x2, delta, A, Bt, Ct, Dskip)[:, :30], y_seq[:, :30])
print("✅ selective SSM: sequential == chunked scan, causal")
'''),
    code(r'''
# worked example: ZOH vs Euler discretization of h' = A h + B x for one coordinate (A = -2, B = 1)
A_n, B_n = -2.0, 1.0
for dlt in (0.01, 0.1, 0.5, 2.0):
    a_zoh, b_zoh = math.exp(dlt * A_n), (math.exp(dlt * A_n) - 1) / A_n * B_n
    a_eul, b_eul = 1 + dlt * A_n, dlt * B_n
    print(f"delta={dlt:<5} ZOH: a={a_zoh:.4f} b={b_zoh:.4f} | Euler: a={a_eul:+.4f} b={b_eul:.4f} | stable Euler? {abs(a_eul) < 1}")
# the simplified B (delta * B) matches ZOH to first order: relative gap ~ |delta * A| / 2
dlt = 0.01
assert abs(dlt * B_n - (math.exp(dlt * A_n) - 1) / A_n * B_n) / (dlt * B_n) < abs(dlt * A_n)
# Euler diverges for delta > 2/|A| = 1, ZOH does not: run 50 steps with constant input x = 1
h_e = h_z = 0.0
for _ in range(50):
    h_e = (1 + 2.0 * A_n) * h_e + 2.0 * B_n
    h_z = math.exp(2.0 * A_n) * h_z + (math.exp(2.0 * A_n) - 1) / A_n * B_n
print(f"after 50 steps with delta=2: Euler h = {h_e:.3g}, ZOH h = {h_z:.4f} (steady state -B/A = {-B_n / A_n})")
assert abs(h_e) > 1e10 and abs(h_z - 0.5) < 1e-6
'''),
    md(r'''
### Follow-up (verbal): SSM vs attention + KV cache (for video world models)
<details><summary>Key points</summary>

- **Inference memory**: the SSM state is a fixed O(Dm·N), independent of sequence length; the attention KV cache is O(T). For long-video rollouts SSMs / linear attention are very attractive.
- **Expressiveness**: attention can precisely "look back" at any past token (retrieval, object permanence); an SSM compresses history into a fixed state, so long-range exact memory is weaker → the common approach is a **hybrid** (a few attention layers + SSM/local-attention layers), or local attention + a few global tokens (local plus global context).
- **Training parallelism**: SSMs parallelize via scan / chunked form; attention is naturally parallel.
- **Numerics**: $A<0$ guarantees stability ($|\bar A|<1$); use log space or chunking to avoid cumprod underflow.
</details>
'''),
    md(r'''
## 4 · TF-IDF + cosine top-k retrieval (the minimal version of RAG)

**Definitions.** Corpus of $N$ documents $d$ (token lists), vocabulary of $V$ terms $t$ (sorted, built from the corpus; query terms outside it are dropped).
- Term frequency: $\text{tf}(t,d) = \text{count}(t,d)$, the raw count (the default of sklearn's `TfidfVectorizer`, and what the exercise uses).
- Document frequency: $\text{df}(t) = \#\{d : \text{count}(t,d) > 0\}$, the number of documents containing $t$ at least once.
- Smoothed inverse document frequency: $\text{idf}(t)=\ln\frac{1+N}{1+\text{df}(t)}+1$ (natural log; sklearn's `smooth_idf=True`). The "$1+$" terms act as if one extra document contained every term once, so no division by zero for unseen terms; the final "$+1$" keeps terms that occur in every document at weight 1 instead of 0.
- Document vector: $v_d[t] = \text{tf}(t,d)\,\text{idf}(t)$, then L2-normalized: $\hat v_d = v_d/\|v_d\|_2$.

**Why these choices.**
1. idf down-weights terms by how *uninformative* they are: a term in every document cannot discriminate between documents, a rare term can. $\ln\frac{N}{\text{df}}$ is the information content $-\ln p$ of "a random document contains $t$" with $p = \text{df}/N$.
2. Length normalization: the textbook variant $\text{tf} = \text{count}/|d|$ gives **the same** normalized vector, because dividing by $|d|$ scales the whole vector $v_d$ by a positive constant and $\frac{cv}{\|cv\|} = \frac{v}{\|v\|}$ for $c>0$. So after L2 normalization the two tf conventions are interchangeable; only unnormalized scores differ.
3. Cosine: $\cos(u,v) = \frac{\langle u,v\rangle}{\|u\|\|v\|}$, so for unit vectors the dot product **is** the cosine, and ranking by `Q @ D.T` ranks by cosine similarity. A zero vector (e.g. a query whose words are all out of vocabulary) is left as zero by the `clamp_min` and scores 0 against every document.

**Worked example** (corpus of the test cell, $N=4$): "the" occurs in 2 documents → $\text{idf} = \ln(5/3)+1 \approx 1.511$; "video" occurs in 1 → $\ln(5/2)+1 \approx 1.916$. A term in all 4 documents would get exactly $\ln(5/5)+1 = 1$.

Retrieval: `scores = Q @ D.T` ($O(Q\,N\,V)$ dense, or proportional to the number of non-zeros with sparse vectors), then top-$k$; break ties by ascending document id (deterministic), which a **stable** sort on $-\text{score}$ gives for free because it preserves the original index order among equal keys.
'''),
    ex(r'''
def tfidf_matrix(docs, vocab=None):
    """docs: list of token lists. Return (X (num_docs, V) float64 L2-normalized TF-IDF, vocab list sorted).
    tf = raw count (sklearn default), idf = log((1 + N) / (1 + df)) + 1."""
    # TODO
    raise NotImplementedError

def cosine_topk(query_vecs, doc_vecs, k):
    """query_vecs: (Q, V), doc_vecs: (N, V), rows L2-normalized (zero rows allowed).
    Return (scores (Q, k), idx (Q, k)); ties broken by smaller doc index."""
    # TODO
    raise NotImplementedError
''', r'''
def tfidf_matrix(docs, vocab=None):
    """docs: list of token lists. Return (X (num_docs, V) float64 L2-normalized TF-IDF, vocab list sorted).
    tf = raw count (sklearn default), idf = log((1 + N) / (1 + df)) + 1."""
    if vocab is None:
        vocab = sorted({w for d in docs for w in d})
    index = {w: i for i, w in enumerate(vocab)}
    N, V = len(docs), len(vocab)
    tf = torch.zeros(N, V, dtype=torch.float64)
    for r, d in enumerate(docs):
        for w in d:
            if w in index:
                tf[r, index[w]] += 1
    df = (tf > 0).sum(0).to(torch.float64)
    idf = torch.log((1 + N) / (1 + df)) + 1
    X = tf * idf
    return X / X.norm(dim=1, keepdim=True).clamp_min(1e-12), vocab

def cosine_topk(query_vecs, doc_vecs, k):
    """query_vecs: (Q, V), doc_vecs: (N, V), rows L2-normalized (zero rows allowed).
    Return (scores (Q, k), idx (Q, k)); ties broken by smaller doc index."""
    scores = query_vecs @ doc_vecs.T                                   # (Q, N)
    N = scores.shape[1]
    # stable sort on -score keeps the original (index) order among ties
    order = torch.sort(-scores, dim=1, stable=True).indices[:, :k]
    return scores.gather(1, order), order
'''),
    code(r'''
docs = [["the", "cat", "sat"], ["the", "dog", "sat"], ["a", "cat", "and", "a", "dog"], ["video", "world", "model"]]
X, vocab = tfidf_matrix(docs)
# reference computed by hand-written numpy (mirrors sklearn TfidfVectorizer defaults)
cnt = np.array([[d.count(w) for w in vocab] for d in docs], dtype=float)
idf = np.log((1 + len(docs)) / (1 + (cnt > 0).sum(0))) + 1
ref = cnt * idf; ref = ref / np.linalg.norm(ref, axis=1, keepdims=True)
assert_close(X, torch.tensor(ref))
q, _ = tfidf_matrix([["cat", "dog"]], vocab)
s, idx = cosine_topk(q, X, 2)
assert idx[0, 0].item() == 2, "doc with both cat and dog should rank first"
s2, i2 = cosine_topk(torch.tensor([[1.0, 0.0]]), torch.tensor([[0.5, 0.5], [1.0, 0.0], [1.0, 0.0]]), 2)
assert same_values(i2, [[1, 2]])
print("✅ TF-IDF + cosine top-k (deterministic ties)")
'''),
    code(r'''
# worked example (self-contained): idf values and the invariance of the normalized vector to tf/|d|
docs_w = [["the", "cat", "sat"], ["the", "dog", "sat"], ["a", "cat", "and", "a", "dog"], ["video", "world", "model"]]
voc = sorted({w for d in docs_w for w in d})
cnt_w = np.array([[d.count(w) for w in voc] for d in docs_w], dtype=float)          # (N, V) raw counts
idf_w = np.log((1 + len(docs_w)) / (1 + (cnt_w > 0).sum(0))) + 1
print({w: round(float(v), 3) for w, v in zip(voc, idf_w) if w in ("the", "video", "a")})
assert abs(idf_w[voc.index("the")] - (math.log(5 / 3) + 1)) < 1e-12
unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
lengths_w = np.array([len(d) for d in docs_w], dtype=float)[:, None]
assert np.allclose(unit(cnt_w * idf_w), unit(cnt_w / lengths_w * idf_w))          # count vs count/|d|: same vectors
# note: in the test cell the query is vectorized with its OWN idf (a 1-document corpus, so every idf = 1);
# in a real system you weight the query with the CORPUS idf. Here that would favour the rarer of two terms.
'''),
    md(r'''
## Interview follow-up Q&A

<details><summary>1. Why can an LSTM alleviate vanishing gradients?</summary>

**Vanilla RNN first.** $h_t = \tanh(W h_{t-1} + U x_t + b)$. The Jacobian of one step is $J_t = \partial h_t/\partial h_{t-1} = \text{diag}(1-h_t^2)\,W$, and by the chain rule a loss at step $T$ reaches step $t$ through $\partial h_T/\partial h_t = J_T J_{T-1}\cdots J_{t+1}$. With $\|\cdot\|$ the spectral norm and $0 < 1-h^2 \le 1$:
$$\Big\|\frac{\partial h_T}{\partial h_t}\Big\| \le \prod_{s=t+1}^{T}\|\text{diag}(1-h_s^2)\|\,\|W\| \le \|W\|^{T-t}.$$
So if $\|W\| < 1$ the gradient vanishes at least geometrically in the distance $T-t$; if $\|W\|>1$ it *can* explode (the bound no longer forces decay, and for saturated units $1-h^2 \ll 1$ makes it vanish anyway). Either way, information about long-range dependencies is carried by a product of $T-t$ matrices that is rarely close to norm 1.

**LSTM.** The cell update $c_t = f_t\odot c_{t-1} + i_t\odot g_t$ is **additive** in $c_{t-1}$. Its Jacobian has two parts: the direct path, $\text{diag}(f_t)$, and indirect paths through $h_{t-1}$ (the gates and $g_t$ depend on $h_{t-1} = o_{t-1}\odot\tanh(c_{t-1})$). Along the direct path alone,
$$\Big(\frac{\partial c_T}{\partial c_t}\Big)_{\text{direct}} = \prod_{s=t+1}^{T}\text{diag}(f_s),$$
a diagonal matrix whose entries are products of forget-gate values. There is no weight matrix and no $\tanh'$ factor in this product, and the gates are **input-dependent**: when the network sets $f_s \approx 1$ on a coordinate, that coordinate's gradient passes through many steps almost unchanged (the "constant error carousel"), and when it sets $f_s\approx 0$ it deliberately cuts the path. The decay rate is thus learned and controlled per coordinate, instead of being fixed by $\|W\|$.

Practical consequences: the forget-gate bias is often initialized to about 1 so that $\sigma(1)\approx 0.73$ at the start (PyTorch initializes all biases uniformly in $\pm 1/\sqrt H$, so you set it by hand; remember there are two bias vectors that add). The indirect paths through $W_{hh}$ can still explode, so gradient clipping is still used with LSTMs. The argument concerns *vanishing*; it does not make LSTMs immune to explosion.
</details>

<details><summary>2. Why is the cumprod version of the parallel scan unstable? How do you fix it?</summary>

$P_t=\prod_{r\le t} a_r$ decays geometrically when $|a_r|<1$: for $a = 1/2$ it reaches 0 in float32 after about 150 steps (float64: about 1075), while $1/P_s$ overflows to `inf` after about 128 (float64: 1024) steps; then $P_t\cdot\sum b_s/P_s$ is $0\cdot\infty = $ `NaN`. The true $h_t$ is bounded, so this is a failure of the formula, not of the problem. Fixes: log space (`logcumsumexp`; requires $a>0$, $b\ge0$; relative error grows like $\varepsilon\cdot|\log P_t|$, linear in $T$), chunking (products of at most $L$ factors inside a chunk; the state is carried between chunks), or the associative scan (only multiplications and additions of bounded quantities, no division, no log; it is exactly as stable as the sequential loop up to the order of rounding).
</details>

<details><summary>3. What does "selective" mean in Mamba?</summary>

$\Delta, B, C$ depend on the input $x_t$ (obtained by linear projections), so the model can decide by content to "remember / ignore" — large $\Delta$ → small $\bar A$ → forget the old state and focus on the current input. The cost: it is no longer a time-invariant system. For a time-invariant SSM ($\bar A, \bar B, C$ fixed), unrolling gives $y_t = \sum_{s\le t} C^\top \bar A^{t-s}\bar B\, x_s$, a causal convolution with the fixed kernel $K_j = C^\top\bar A^{j}\bar B$, computable for the whole sequence with an FFT in $O(T\log T)$. With input-dependent parameters the coefficient of $x_s$ in $y_t$ is $C_t^\top\big(\prod_{r=s+1}^t\bar A_r\big)\bar B_s$, which depends on both $s$ and $t$, not only on $t-s$, so no single kernel exists and you must use a scan (or a chunked/matrix form).
</details>

<details><summary>4. How do you do cosine top-k retrieval over millions of documents?</summary>

Exact: blocked matrix multiplication + per-block topk and then merge (O(NV), but GPU-parallelizable); approximate: ANN (IVF, HNSW, PQ quantization). After normalization, maximum inner product = cosine.
</details>
'''),
]
