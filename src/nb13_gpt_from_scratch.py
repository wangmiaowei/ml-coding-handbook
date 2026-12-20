from build import md, code, ex

CELLS = [
    md(r'''
# 13 · Build a GPT from Scratch

> A frequently reported live-round prompt at research labs is short: **"Implement a small GPT and train it."** In 45–60 minutes you are expected to write the data pipeline, the model, the loss, a correct training loop, and generation, while testing each piece and explaining your choices. The follow-ups are almost always the same: *now make generation fast* (KV cache) and *now batch prompts of different lengths* (left padding).

## Learning goals
- Build a **deterministic synthetic corpus** in code, a **character-level tokenizer** with an exact encode/decode round trip, a train/val/test split, and two batching schemes: random contexts from a token stream, and padded examples with `ignore_index` targets
- Write a **pre-norm GPT**: token + position embeddings, causal multi-head self-attention, GELU MLP, final LayerNorm, **weight-tied** LM head, **GPT-2 initialisation** with scaled residual projections, and derive the **parameter count** exactly
- Run the two sanity checks every interviewer wants to see: **initial loss ≈ ln V** (with a derivation) and **overfitting one batch**
- Write a correct training loop: **AdamW with decoupled weight decay only on 2-D weights**, **linear warmup + cosine decay**, **global-norm gradient clipping**, periodic validation under `torch.no_grad()` + `model.eval()`; train on CPU until the model solves the task on **held-out** inputs
- Generation: greedy / temperature / top-k, **KV-cache decoding that matches full recomputation**, **batched generation with left padding** (attention mask + position ids) that matches per-sequence generation, stopping at an end token
- Back-of-envelope: the **6·N·T FLOPs** rule (derived), mixed precision, activation checkpointing (with its 4/3 compute cost)

## Estimated time
About 3.5–4 hours on a first pass (22 exercises); about 90 minutes as a timed re-run of the exercises only.

## What this chapter builds on
Attention, masks, the KV cache and RoPE are taught in depth in **Chapter 10**; sampling variants (top-p, min-p), beam search, speculative decoding, quantisation and roofline analysis are in **Chapter 14**. Here we assemble the pieces into one working system and focus on the details that make or break a live round.

## The staged interview this chapter follows
1. **Interviewer:** "Implement the forward pass of a small GPT." → §1–§3
2. **Follow-up 1:** "Now train it on this data and show me it learned something." → §4
3. **Follow-up 2:** "Generation is slow. Make it fast." → §5 (KV cache)
4. **Follow-up 3:** "Now batch prompts of different lengths." → §6 (left padding)

**Conventions.** Shapes: $B$ batch, $T$ sequence length, $D$ = `d_model`, $H$ heads, $D_h = D/H$, $V$ vocabulary size, $L$ number of blocks. In every boolean mask, **`True` means "real token / allowed to attend"**.
'''),
    code(r'''
import math
import time
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Tiny models run faster single-threaded (no thread-synchronisation overhead), and the
# timings below become reproducible on a busy machine. Restored at the end of the chapter.
_THREADS_BEFORE = torch.get_num_threads()
torch.set_num_threads(1)
torch.manual_seed(0)
random.seed(0)
print("torch", torch.__version__, "| threads", torch.get_num_threads())
'''),

    # ================================================================== 1. data
    md(r'''
## 1. Data: a synthetic task, a tokenizer, and batches

### 1.1 The task
We need data that (a) is generated in code, deterministically, with no copyrighted text; (b) is small enough to learn on a CPU in seconds; and (c) has a **right answer**, so we can measure generalisation instead of staring at a loss curve. We use **digit sorting**: each line is

```
<digits> > <the same digits sorted ascending> \n
e.g.   "4031>0134\n"
```

with 3 to 6 digits. A line starts after the previous line's `"\n"`, so `"\n"` plays two roles: **end of sequence** (the model must learn to stop) and **beginning of sequence** (every prompt starts with it). The prompt for input `s` is `"\n" + s + ">"`; the answer is `sorted(s) + "\n"`.

Why this task is a good test of a transformer: the $k$-th output digit is the $k$-th order statistic of the input, so the model must *look back* at all input digits (attention) and *count* (MLP); a model that only memorises cannot sort strings it has never seen. We hold out a **test set of distinct strings** that never appear in training.

### 1.2 Character-level tokenizer
A tokenizer is a bijection between strings over an alphabet $\Sigma$ and sequences of ids in $\{0,\dots,V-1\}$, $V=|\Sigma|$. With ids assigned in **sorted character order**, the map is deterministic and independent of the order in which characters appear in the corpus. The property to test is the **round trip**: `decode(encode(s)) == s` for every string over $\Sigma$. Characters outside $\Sigma$ must raise an error, never be silently dropped (silent dropping is a classic source of misaligned targets).
'''),
    code(r'''
NL = "\n"          # end-of-line token: used as both BOS and EOS
DIGITS = "0123456789"


def make_problems(n, min_len=3, max_len=6, seed=0):
    """n DISTINCT random digit strings (lengths in [min_len, max_len]) in a seeded random order."""
    rng = random.Random(seed)
    seen, out = set(), []
    while len(out) < n:
        s = "".join(rng.choice(DIGITS) for _ in range(rng.randint(min_len, max_len)))
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def solve(s):
    return "".join(sorted(s))


def prompt_text(s):
    return NL + s + ">"


def answer_text(s):
    return solve(s) + NL


problems = make_problems(9000, seed=0)
test_problems, val_problems, train_problems = problems[:500], problems[500:800], problems[800:]
assert not set(test_problems) & set(train_problems)          # held-out means held-out
corpus = NL + "".join(s + ">" + solve(s) + NL for s in train_problems)
print(len(train_problems), "train /", len(val_problems), "val /", len(test_problems), "test problems")
print(repr(corpus[:60]))
'''),
    ex(r'''
class CharTokenizer:
    """Character-level tokenizer.
    __init__(text): vocabulary = the sorted list of distinct characters of `text`;
                    id i  <->  the i-th character in sorted order.
    vocab_size:     property, number of distinct characters.
    encode(s) -> list[int]: ids of the characters of s; raises ValueError on a character not in the vocabulary.
    decode(ids) -> str:     inverse of encode; `ids` may be a list of ints or a 1-D integer tensor.
    """
    def __init__(self, text):
        # TODO
        raise NotImplementedError

    @property
    def vocab_size(self):
        raise NotImplementedError  # TODO

    def encode(self, s):
        raise NotImplementedError  # TODO

    def decode(self, ids):
        raise NotImplementedError  # TODO
''', r'''
class CharTokenizer:
    """Character-level tokenizer.
    __init__(text): vocabulary = the sorted list of distinct characters of `text`;
                    id i  <->  the i-th character in sorted order.
    vocab_size:     property, number of distinct characters.
    encode(s) -> list[int]: ids of the characters of s; raises ValueError on a character not in the vocabulary.
    decode(ids) -> str:     inverse of encode; `ids` may be a list of ints or a 1-D integer tensor.
    """
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, s):
        try:
            return [self.stoi[c] for c in s]
        except KeyError as e:
            raise ValueError(f"unknown character {e.args[0]!r}") from None

    def decode(self, ids):
        if torch.is_tensor(ids):
            ids = ids.tolist()
        return "".join(self.chars[int(i)] for i in ids)
'''),
    code(r'''
# tests: CharTokenizer
t = CharTokenizer("banana\n")
assert t.vocab_size == 4
assert t.encode("\nabn") == [0, 1, 2, 3]                     # sorted order: "\n" < "a" < "b" < "n"
for s in ["", "a", "banana", "nab\nnab"]:
    assert t.decode(t.encode(s)) == s                         # round trip
assert t.decode(torch.tensor([3, 1])) == "na"                 # tensors accepted
try:
    t.encode("bandana")                                        # 'd' is not in the vocabulary
    raise AssertionError("expected ValueError for an unknown character")
except ValueError:
    pass

tok = CharTokenizer(corpus)
V = tok.vocab_size
NL_ID = tok.encode(NL)[0]
assert V == 12 and tok.decode(tok.encode(corpus[:500])) == corpus[:500]
data = torch.tensor(tok.encode(corpus), dtype=torch.long)
print("vocab:", repr(tok.decode(list(range(V)))), "| V =", V, "| corpus tokens:", len(data))
print("✅ CharTokenizer")
'''),
    md(r'''
### 1.3 Batching random contexts from a token stream
For free text (the usual "train a char-level GPT" prompt) the corpus is one long id sequence $d_0, d_1, \dots, d_{N-1}$. A training example is a window of length $T$ (`block_size`) starting at a uniformly random index $i$:

$$x = (d_i,\dots,d_{i+T-1}),\qquad y = (d_{i+1},\dots,d_{i+T}).$$

Every position $t$ is a training signal: the model predicts $y_t = d_{i+t+1}$ from $x_{\le t}$, so one window gives $T$ next-token predictions. Since $y$ needs index $i+T \le N-1$, the valid starts are $i \in \{0,\dots,N-T-1\}$, i.e. **$N-T$ choices** (an off-by-one here either crashes or silently never samples the last window).

**Randomness is injected**: all random draws come from the `torch.Generator` you pass in, so a run is reproducible and tests can compare two calls with identically seeded generators.
'''),
    ex(r'''
def get_batch(data, block_size, batch_size, generator):
    """Sample `batch_size` random windows from the 1-D long tensor `data` (length N > block_size).
    Starts i are drawn uniformly from {0, ..., N - block_size - 1} using ONLY `generator`.
    Returns (x, y), both (batch_size, block_size) long, with x[b] = data[i_b : i_b + block_size]
    and y[b] = data[i_b + 1 : i_b + block_size + 1]."""
    # TODO
    raise NotImplementedError
''', r'''
def get_batch(data, block_size, batch_size, generator):
    """Sample `batch_size` random windows from the 1-D long tensor `data` (length N > block_size).
    Starts i are drawn uniformly from {0, ..., N - block_size - 1} using ONLY `generator`.
    Returns (x, y), both (batch_size, block_size) long, with x[b] = data[i_b : i_b + block_size]
    and y[b] = data[i_b + 1 : i_b + block_size + 1]."""
    n_starts = len(data) - block_size
    assert n_starts >= 1, "data must be longer than block_size"
    ix = torch.randint(0, n_starts, (batch_size,), generator=generator)
    offsets = torch.arange(block_size)
    x = data[ix[:, None] + offsets]
    y = data[ix[:, None] + offsets + 1]
    return x, y
'''),
    code(r'''
# tests: get_batch (data = arange, so a window is identified by its first element)
d = torch.arange(100)
x, y = get_batch(d, 8, 5, torch.Generator().manual_seed(0))
assert_shape(x, (5, 8)); assert_shape(y, (5, 8))
for b in range(5):
    i = int(x[b, 0])
    assert same_values(x[b], d[i:i + 8]) and same_values(y[b], d[i + 1:i + 9])
x2, y2 = get_batch(d, 8, 5, torch.Generator().manual_seed(0))
assert same_values(x, x2) and same_values(y, y2), "same seed must give the same batch"
# exactly the valid starts {0, 1, 2} are reachable when N - T = 3
starts = set()
g = torch.Generator().manual_seed(1)
for _ in range(50):
    xb, _ = get_batch(torch.arange(11), 8, 4, g)
    starts |= set(xb[:, 0].tolist())
assert starts == {0, 1, 2}, starts
xs, ys = get_batch(data, 32, 2, torch.Generator().manual_seed(0))
print(repr(tok.decode(xs[0])), "->", repr(tok.decode(ys[0])))
print("✅ get_batch")
'''),
    md(r'''
### 1.4 Batching padded examples with `ignore_index`
For a task with prompts and answers we can do better than random windows: train on **aligned examples**, one per row, so that every row starts at position 0 exactly as at inference time. An example is a pair (prompt ids $p_1..p_m$, answer ids $a_1..a_k$); let $s = (p_1,\dots,p_m,a_1,\dots,a_k)$, $n = m+k$. Then

$$x = (s_1,\dots,s_{n-1}),\qquad y = (s_2,\dots,s_n).$$

1. **Loss only on the answer.** Target $y_t = s_{t+1}$ is a prompt token when $t+1 \le m$, i.e. for the first $m-1$ positions. Prompt digits here are uniformly random, so predicting them is pure noise (irreducible loss $\ln 10$ per digit) and wastes capacity. We set those targets to `ignore_index = -100`, which `F.cross_entropy` skips (it averages only over non-ignored targets).
2. **Right padding.** Rows have different $n$; we pad $x$ on the right with `pad_id` up to $T = \max n - 1$ and set the corresponding targets to `-100`.
3. **Why right padding needs no attention mask during training.** Under the causal mask, position $t$ attends only to positions $\le t$. Every pad sits *after* all real tokens of its row, so no real position ever attends to a pad; and pad positions have ignored targets. Hence the loss is exactly the per-example loss. (At generation time we will pad on the *left*, and then a mask is required; see §6.)
'''),
    ex(r'''
def make_batch(examples, pad_id, mask_prompt=True, ignore_index=-100):
    """examples: list of (prompt_ids, answer_ids), each a non-empty list of ints.
    For s = prompt + answer (length n): x row = s[:-1], y row = s[1:], right-padded to
    T = max(n) - 1 with pad_id in x and ignore_index in y.
    If mask_prompt, also set y[t] = ignore_index for t < len(prompt) - 1 (targets that are prompt tokens).
    Returns (x, y): (B, T) long tensors."""
    # TODO
    raise NotImplementedError
''', r'''
def make_batch(examples, pad_id, mask_prompt=True, ignore_index=-100):
    """examples: list of (prompt_ids, answer_ids), each a non-empty list of ints.
    For s = prompt + answer (length n): x row = s[:-1], y row = s[1:], right-padded to
    T = max(n) - 1 with pad_id in x and ignore_index in y.
    If mask_prompt, also set y[t] = ignore_index for t < len(prompt) - 1 (targets that are prompt tokens).
    Returns (x, y): (B, T) long tensors."""
    T = max(len(p) + len(a) for p, a in examples) - 1
    x = torch.full((len(examples), T), pad_id, dtype=torch.long)
    y = torch.full((len(examples), T), ignore_index, dtype=torch.long)
    for r, (p, a) in enumerate(examples):
        s = list(p) + list(a)
        n = len(s)
        x[r, :n - 1] = torch.tensor(s[:-1])
        y[r, :n - 1] = torch.tensor(s[1:])
        if mask_prompt:
            y[r, :len(p) - 1] = ignore_index
    return x, y
'''),
    code(r'''
# tests: make_batch
exs = [([7, 1, 2], [3, 4]), ([7, 5], [6])]
x, y = make_batch(exs, pad_id=0)
assert same_values(x, [[7, 1, 2, 3], [7, 5, 0, 0]])
assert same_values(y, [[-100, -100, 3, 4], [-100, 6, -100, -100]])
x, y = make_batch(exs, pad_id=9, mask_prompt=False)
assert same_values(x, [[7, 1, 2, 3], [7, 5, 9, 9]])
assert same_values(y, [[1, 2, 3, 4], [5, 6, -100, -100]])


def encode_problem(s):
    return tok.encode(prompt_text(s)), tok.encode(answer_text(s))


train_examples = [encode_problem(s) for s in train_problems]
val_examples = [encode_problem(s) for s in val_problems]
test_examples = [encode_problem(s) for s in test_problems]
xb, yb = make_batch(train_examples[:2], NL_ID)
print(xb.tolist()); print(yb.tolist())
print("✅ make_batch")
'''),
    md(r'''
### ⚠️ Common pitfalls (data)
- Sampling starts from `randint(0, N - T - 1)` (exclusive upper bound) silently drops the last window; `randint(0, N - T + 1)` indexes past the end.
- Using Python's global `random` / `torch.manual_seed` inside the batch function: results then depend on every other random call in the program. Inject a generator.
- Forgetting that `"\n"` is a real token: if the model never sees the end token as a target, it never learns to stop.
- Leaking test inputs into training (here guaranteed impossible by construction and checked with an `assert`).

> 🗣️ **How to say it in the interview**: "I'll generate the data in code so it's deterministic and I know the right answers, and I'll keep a held-out set of inputs the model never sees. The tokenizer is character-level with ids in sorted order, and I'll check the encode-decode round trip first. For batches I train on aligned examples with right padding; targets for the prompt and the padding are set to minus one hundred so cross-entropy ignores them, and because attention is causal, right padding can't leak into real positions."
'''),

    # ================================================================== 2. model
    md(r'''
## 2. The model: "implement the forward pass"

**Interviewer:** *"Implement a small GPT: embeddings, a few transformer blocks, and the LM head. Show me it is causal."*

### 2.1 Architecture (pre-norm GPT)
For token ids $x_1..x_T$ and position ids $p_1..p_T$ (normally $p_t = t-1$):

$$h^{(0)}_t = E[x_t] + P[p_t],\qquad E\in\mathbb R^{V\times D},\ P\in\mathbb R^{T_{\max}\times D}$$
$$u = h + \mathrm{Attn}(\mathrm{LN}_1(h)),\qquad h' = u + W_2\,\mathrm{GELU}(W_1\,\mathrm{LN}_2(u))\quad(\text{per block, } W_1: D\to 4D,\ W_2: 4D\to D)$$
$$\text{logits}_t = \mathrm{LN}_f(h^{(L)}_t)\,E^\top \quad(\text{weight tying: the LM head reuses } E).$$

- **Pre-norm** keeps an identity path from input to output, so gradients reach early layers unattenuated; it requires a final LayerNorm $\mathrm{LN}_f$ because the residual stream itself is never normalised.
- **Weight tying** saves $V D$ parameters and makes "input meaning" and "output scoring" share one embedding space.

### 2.2 Causal attention with a cache offset and a key mask
Let $q \in \mathbb R^{B\times H\times T_q\times D_h}$ and $k, v \in \mathbb R^{B\times H\times T_k\times D_h}$ with $T_q \le T_k$. We adopt the convention that the queries are the **last** $T_q$ of the $T_k$ positions (this is exactly the situation with a KV cache: $T_k - T_q$ cached positions plus $T_q$ new ones). Query $i$ sits at absolute position $T_k - T_q + i$, so

$$\text{allowed}(b, i, j) = \big[\,j \le T_k - T_q + i\,\big]\ \wedge\ \text{key\_mask}[b, j],\qquad
\text{out}_{i} = \sum_j \mathrm{softmax}_j\!\Big(\tfrac{q_i\cdot k_j}{\sqrt{D_h}}\ \text{masked}\Big)\, v_j .$$

**Fully-masked rows.** With left padding (§6), a pad query at the very start of a row has *no* allowed key. Softmax over all $-\infty$ gives $0/0 = $ NaN, and a NaN in any position poisons the next layer's keys and values. We define the output of such rows as **zero**. (Chapter 10 §2 discusses this in detail.)
'''),
    ex(r'''
def causal_attention(q, k, v, key_mask=None):
    """q: (B, H, Tq, Dh); k, v: (B, H, Tk, Dh) with Tq <= Tk. Query i is at absolute position Tk - Tq + i.
    key_mask: None or (B, Tk) bool, True = real token.
    Query i may attend key j iff j <= Tk - Tq + i and key_mask[b, j].
    Softmax-weighted sum of v with scale 1/sqrt(Dh). Rows with no allowed key return zeros.
    Returns (B, H, Tq, Dh)."""
    # TODO
    raise NotImplementedError
''', r'''
def causal_attention(q, k, v, key_mask=None):
    """q: (B, H, Tq, Dh); k, v: (B, H, Tk, Dh) with Tq <= Tk. Query i is at absolute position Tk - Tq + i.
    key_mask: None or (B, Tk) bool, True = real token.
    Query i may attend key j iff j <= Tk - Tq + i and key_mask[b, j].
    Softmax-weighted sum of v with scale 1/sqrt(Dh). Rows with no allowed key return zeros.
    Returns (B, H, Tq, Dh)."""
    Tq, Tk = q.shape[-2], k.shape[-2]
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    qpos = torch.arange(Tk - Tq, Tk, device=q.device)[:, None]
    kpos = torch.arange(Tk, device=q.device)[None, :]
    allowed = (kpos <= qpos)[None, None]                       # (1, 1, Tq, Tk)
    if key_mask is not None:
        allowed = allowed & key_mask[:, None, None, :].bool()  # (B, 1, Tq, Tk)
    has_any = allowed.any(dim=-1, keepdim=True)
    scores = scores.masked_fill(~allowed, float("-inf")).masked_fill(~has_any, 0.0)
    weights = torch.softmax(scores, dim=-1) * has_any          # fully-masked rows -> exactly 0
    return weights @ v
'''),
    code(r'''
# tests: causal_attention
def _ref_attention(q, k, v, key_mask=None):
    B, H, Tq, Dh = q.shape
    Tk = k.shape[2]
    out = torch.zeros(B, H, Tq, Dh, dtype=q.dtype)
    for b in range(B):
        for i in range(Tq):
            js = [j for j in range(Tk) if j <= Tk - Tq + i and (key_mask is None or bool(key_mask[b, j]))]
            if js:
                s = torch.einsum("hd,hjd->hj", q[b, :, i], k[b, :, js]) / math.sqrt(Dh)   # (H, |js|)
                out[b, :, i] = torch.einsum("hj,hjd->hd", torch.softmax(s, -1), v[b, :, js])
    return out

g = torch.Generator().manual_seed(0)
q = torch.randn(2, 3, 5, 4, generator=g, dtype=torch.float64)
k = torch.randn(2, 3, 5, 4, generator=g, dtype=torch.float64)
v = torch.randn(2, 3, 5, 4, generator=g, dtype=torch.float64)
assert_close(causal_attention(q, k, v), _ref_attention(q, k, v))
assert_close(causal_attention(q, k, v), F.scaled_dot_product_attention(q, k, v, is_causal=True))
# queries = the last 2 of 5 positions (KV-cache situation)
assert_close(causal_attention(q[:, :, 3:], k, v), _ref_attention(q[:, :, 3:], k, v))
assert_close(causal_attention(q[:, :, 3:], k, v), causal_attention(q, k, v)[:, :, 3:])
# key mask with left padding: row 0 has 2 pads -> its first two query rows have no allowed key
km = torch.tensor([[False, False, True, True, True], [True] * 5])
out = causal_attention(q, k, v, km)
assert_close(out, _ref_attention(q, k, v, km))
assert torch.isfinite(out).all() and same_values(out[0, :, :2], torch.zeros(3, 2, 4))
print("✅ causal_attention")
'''),
    md(r'''
### 2.3 Multi-head self-attention module with a KV cache interface
With $X \in \mathbb R^{B\times T\times D}$, a fused projection `qkv` produces $[Q\,|\,K\,|\,V] \in \mathbb R^{B\times T\times 3D}$; each of $Q,K,V$ is reshaped $(B,T,D)\to(B,T,H,D_h)\to(B,H,T,D_h)$. If cached keys/values from earlier positions are supplied (`past_kv`, each $(B,H,P,D_h)$), the new $K,V$ are **appended** along the time axis, attention runs with $T_q = T$ queries against $T_k = P + T$ keys, and the concatenated $(K, V)$ is returned so the caller can pass it back next time. The heads are merged back to $(B,T,D)$ and projected by `proj`.
'''),
    ex(r'''
class CausalSelfAttention(nn.Module):
    """Public structure (used by the tests and by later sections):
      self.qkv  = nn.Linear(d_model, 3 * d_model)   output columns ordered [q | k | v], heads contiguous inside each
      self.proj = nn.Linear(d_model, d_model)
    forward(x (B, T, D), past_kv=None or (k, v) each (B, H, P, Dh), key_mask=None or (B, P + T) bool)
      -> (y (B, T, D), (k_all, v_all)) with k_all, v_all of shape (B, H, P + T, Dh).
    Uses causal_attention (queries are the last T of the P + T positions)."""
    def __init__(self, d_model, n_heads):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, past_kv=None, key_mask=None):
        # TODO
        raise NotImplementedError
''', r'''
class CausalSelfAttention(nn.Module):
    """Public structure (used by the tests and by later sections):
      self.qkv  = nn.Linear(d_model, 3 * d_model)   output columns ordered [q | k | v], heads contiguous inside each
      self.proj = nn.Linear(d_model, d_model)
    forward(x (B, T, D), past_kv=None or (k, v) each (B, H, P, Dh), key_mask=None or (B, P + T) bool)
      -> (y (B, T, D), (k_all, v_all)) with k_all, v_all of shape (B, H, P + T, Dh).
    Uses causal_attention (queries are the last T of the P + T positions)."""
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x, past_kv=None, key_mask=None):
        B, T, D = x.shape
        H = self.n_heads
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, H, D // H).transpose(1, 2) for t in (q, k, v))
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        y = causal_attention(q, k, v, key_mask)
        y = y.transpose(1, 2).reshape(B, T, D)
        return self.proj(y), (k, v)
'''),
    code(r'''
# tests: CausalSelfAttention (reference built from the same weights)
torch.manual_seed(1)
D_, H_ = 16, 4
att = CausalSelfAttention(D_, H_).double()
x = torch.randn(2, 6, D_, dtype=torch.float64)
y, (k_all, v_all) = att(x)
assert_shape(y, (2, 6, D_)); assert_shape(k_all, (2, H_, 6, D_ // H_))
qr, kr, vr = (x @ att.qkv.weight.T + att.qkv.bias).split(D_, -1)
heads = lambda t: t.view(2, 6, H_, D_ // H_).transpose(1, 2)
ref = F.scaled_dot_product_attention(heads(qr), heads(kr), heads(vr), is_causal=True)
ref = ref.transpose(1, 2).reshape(2, 6, D_) @ att.proj.weight.T + att.proj.bias
assert_close(y, ref)
assert_close(k_all, heads(kr)); assert_close(v_all, heads(vr))
# incremental: first 4 positions, then 2 more with the cache == full forward
y1, past = att(x[:, :4])
y2, (k2, v2) = att(x[:, 4:], past_kv=past)
assert_close(torch.cat([y1, y2], 1), y)
assert_shape(k2, (2, H_, 6, D_ // H_))
print("✅ CausalSelfAttention")
'''),
    md(r'''
### 2.4 The block and GPT-2 initialisation

**Initialisation rule (GPT-2).** All `Linear` and `Embedding` weights $\sim \mathcal N(0, 0.02^2)$, biases $0$, LayerNorm $\gamma=1,\beta=0$, **except** the two residual output projections of each block (`attn.proj` and `mlp_proj`), which use std $0.02/\sqrt{2L}$.

**Why $1/\sqrt{2L}$ — a derivation.** Write the residual stream after all $L$ blocks as the input plus the $2L$ sublayer outputs (one attention and one MLP per block):
$$h^{(L)} = h^{(0)} + \sum_{j=1}^{2L} r_j,\qquad r_j = W^{(j)} u_j,$$
where $u_j \in \mathbb R^{m}$ is the input of the $j$-th output projection and $W^{(j)} \in \mathbb R^{D\times m}$ has i.i.d. entries $\mathcal N(0, s^2)$.

1. *One coordinate of one sublayer.* $r_{j,i} = \sum_{a=1}^{m} W^{(j)}_{ia} u_{j,a}$. Conditioned on $u_j$, this is a sum of $m$ independent zero-mean terms, so $\mathbb E[r_{j,i}] = 0$ and $\mathrm{Var}(r_{j,i}) = s^2 \,\mathbb E\|u_j\|^2 =: s^2 c_j$.
2. *Different sublayers are uncorrelated.* For $j \ne j'$, $\mathbb E[r_{j,i}\, r_{j',i}] = \sum_{a,a'} \mathbb E[W^{(j)}_{ia}]\,\mathbb E[\dots] = 0$, because $W^{(j)}$ is zero-mean and independent of everything entering $r_{j'}$ before it (at initialisation the weights are independent draws).
3. *Variances add.* Hence $\mathrm{Var}(h^{(L)}_i) = \mathrm{Var}(h^{(0)}_i) + s^2\sum_{j=1}^{2L} c_j \approx \mathrm{Var}(h^{(0)}_i) + 2L\, s^2 \bar c$.
4. *Choose $s$.* With a fixed $s=0.02$, the residual variance grows **linearly in depth**. With $s = 0.02/\sqrt{2L}$, the sum becomes $0.02^2\,\bar c$, **independent of $L$**: a 2-block and a 48-block model start with residual streams of the same scale, so the same learning rate and the same final LayerNorm statistics work across depths.

(Pre-norm already normalises each sublayer's *input*, which keeps every $c_j$ bounded; the scaled init controls the *sum*.)

**Parameter count — a derivation.** Per block: `ln1` $2D$; `qkv` $3D^2 + 3D$; `proj` $D^2 + D$; `ln2` $2D$; `mlp_fc` $4D^2 + 4D$; `mlp_proj` $4D^2 + D$. Sum: $12D^2 + 13D$. Plus embeddings $VD + T_{\max}D$, plus `ln_f` $2D$; a tied head adds nothing (an untied head adds $VD$):
$$N = VD + T_{\max}D + L(12D^2 + 13D) + 2D\ \ (+\,VD \text{ if untied}).$$
Worked example ($V=12$, $T_{\max}=16$, $D=64$, $L=2$): $768 + 1024 + 2(49152 + 832) + 128 = 101{,}888$.
'''),
    ex(r'''
class Block(nn.Module):
    """Pre-norm transformer block. Public structure:
      self.ln1 = nn.LayerNorm(d_model); self.attn = CausalSelfAttention(d_model, n_heads)
      self.ln2 = nn.LayerNorm(d_model); self.mlp_fc = nn.Linear(d_model, 4 * d_model)
      self.mlp_proj = nn.Linear(4 * d_model, d_model)          (activation: GELU, exact erf form)
    forward(x, past_kv=None, key_mask=None) -> (x_out, present_kv):
      a, present_kv = attn(ln1(x), past_kv, key_mask); x = x + a; x = x + mlp_proj(gelu(mlp_fc(ln2(x))))"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, x, past_kv=None, key_mask=None):
        # TODO
        raise NotImplementedError
''', r'''
class Block(nn.Module):
    """Pre-norm transformer block. Public structure:
      self.ln1 = nn.LayerNorm(d_model); self.attn = CausalSelfAttention(d_model, n_heads)
      self.ln2 = nn.LayerNorm(d_model); self.mlp_fc = nn.Linear(d_model, 4 * d_model)
      self.mlp_proj = nn.Linear(4 * d_model, d_model)          (activation: GELU, exact erf form)
    forward(x, past_kv=None, key_mask=None) -> (x_out, present_kv):
      a, present_kv = attn(ln1(x), past_kv, key_mask); x = x + a; x = x + mlp_proj(gelu(mlp_fc(ln2(x))))"""
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp_fc = nn.Linear(d_model, 4 * d_model)
        self.mlp_proj = nn.Linear(4 * d_model, d_model)

    def forward(self, x, past_kv=None, key_mask=None):
        a, present = self.attn(self.ln1(x), past_kv, key_mask)
        x = x + a
        x = x + self.mlp_proj(F.gelu(self.mlp_fc(self.ln2(x))))
        return x, present
'''),
    code(r'''
# tests: Block
torch.manual_seed(2)
blk = Block(16, 4).double()
x = torch.randn(2, 5, 16, dtype=torch.float64)
out, (kb, vb) = blk(x)
a_ref, _ = blk.attn(blk.ln1(x))
h = x + a_ref
ref = h + blk.mlp_proj(F.gelu(blk.mlp_fc(blk.ln2(h))))
assert_close(out, ref)
o1, past = blk(x[:, :3]); o2, _ = blk(x[:, 3:], past_kv=past)
assert_close(torch.cat([o1, o2], 1), out)
print("✅ Block")
'''),
    ex(r'''
class GPT(nn.Module):
    """Decoder-only LM. Public structure:
      self.block_size = block_size (max number of positions)
      self.tok_emb = nn.Embedding(vocab_size, d_model); self.pos_emb = nn.Embedding(block_size, d_model)
      self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
      self.ln_f = nn.LayerNorm(d_model)
      self.lm_head = nn.Linear(d_model, vocab_size, bias=False), weight TIED to tok_emb.weight (same Parameter)
    Init (GPT-2): Linear/Embedding weights N(0, 0.02^2), Linear biases 0, LayerNorm default (1, 0);
      every block's attn.proj.weight and mlp_proj.weight: N(0, (0.02 / sqrt(2 * n_layers))^2).
    forward(idx (B, T) long, position_ids=None, key_mask=None, past_kvs=None) -> (logits (B, T, V), presents)
      past_kvs: None or list (one per block) of (k, v) each (B, H, P, Dh); presents: same structure with P + T.
      position_ids: (B, T) long; default = P, P+1, ..., P+T-1 for every row.
      key_mask: None or (B, P + T) bool, True = real token (passed to every attention layer)."""
    def __init__(self, vocab_size, block_size, d_model, n_heads, n_layers):
        super().__init__()
        # TODO
        raise NotImplementedError

    def forward(self, idx, position_ids=None, key_mask=None, past_kvs=None):
        # TODO
        raise NotImplementedError
''', r'''
class GPT(nn.Module):
    """Decoder-only LM. Public structure:
      self.block_size = block_size (max number of positions)
      self.tok_emb = nn.Embedding(vocab_size, d_model); self.pos_emb = nn.Embedding(block_size, d_model)
      self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
      self.ln_f = nn.LayerNorm(d_model)
      self.lm_head = nn.Linear(d_model, vocab_size, bias=False), weight TIED to tok_emb.weight (same Parameter)
    Init (GPT-2): Linear/Embedding weights N(0, 0.02^2), Linear biases 0, LayerNorm default (1, 0);
      every block's attn.proj.weight and mlp_proj.weight: N(0, (0.02 / sqrt(2 * n_layers))^2).
    forward(idx (B, T) long, position_ids=None, key_mask=None, past_kvs=None) -> (logits (B, T, V), presents)
      past_kvs: None or list (one per block) of (k, v) each (B, H, P, Dh); presents: same structure with P + T.
      position_ids: (B, T) long; default = P, P+1, ..., P+T-1 for every row.
      key_mask: None or (B, P + T) bool, True = real token (passed to every attention layer)."""
    def __init__(self, vocab_size, block_size, d_model, n_heads, n_layers):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight                     # tie
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, 0.0, 0.02)
                if getattr(mod, "bias", None) is not None:
                    nn.init.zeros_(mod.bias)
        for blk in self.blocks:                                       # scaled residual projections
            nn.init.normal_(blk.attn.proj.weight, 0.0, 0.02 / math.sqrt(2 * n_layers))
            nn.init.normal_(blk.mlp_proj.weight, 0.0, 0.02 / math.sqrt(2 * n_layers))

    def forward(self, idx, position_ids=None, key_mask=None, past_kvs=None):
        B, T = idx.shape
        P = 0 if past_kvs is None else past_kvs[0][0].shape[2]
        if position_ids is None:
            position_ids = torch.arange(P, P + T, device=idx.device).expand(B, T)
        assert int(position_ids.max()) < self.block_size, "position beyond block_size"
        x = self.tok_emb(idx) + self.pos_emb(position_ids)
        presents = []
        for i, blk in enumerate(self.blocks):
            x, present = blk(x, None if past_kvs is None else past_kvs[i], key_mask)
            presents.append(present)
        return self.lm_head(self.ln_f(x)), presents
'''),
    code(r'''
# tests: GPT structure, init statistics, causality, cache interface
torch.manual_seed(3)
m = GPT(vocab_size=50, block_size=32, d_model=128, n_heads=4, n_layers=4)
assert m.lm_head.weight is m.tok_emb.weight, "LM head must be tied to the token embedding"
idx = torch.randint(0, 50, (2, 10))
logits, presents = m(idx)
assert_shape(logits, (2, 10, 50)) and len(presents) == 4
assert_shape(presents[0][0], (2, 4, 10, 32))
std = lambda w: float(w.detach().std())
assert abs(std(m.tok_emb.weight) / 0.02 - 1) < 0.06 and abs(std(m.pos_emb.weight) / 0.02 - 1) < 0.08
for blk in m.blocks:
    assert abs(std(blk.attn.qkv.weight) / 0.02 - 1) < 0.05
    assert abs(std(blk.mlp_fc.weight) / 0.02 - 1) < 0.05
    for w in (blk.attn.proj.weight, blk.mlp_proj.weight):
        assert abs(std(w) / (0.02 / math.sqrt(8)) - 1) < 0.05, "residual projections need std 0.02/sqrt(2L)"
    assert float(blk.attn.qkv.bias.detach().abs().max()) == 0 and float(blk.mlp_proj.bias.detach().abs().max()) == 0
# causality: changing token 6 changes nothing at positions < 6
idx2 = idx.clone(); idx2[:, 6] = (idx2[:, 6] + 1) % 50
l2, _ = m(idx2)
assert is_close(logits[:, :6], l2[:, :6]) and not is_close(logits[:, 6:], l2[:, 6:])
# cache interface: prefix forward + continuation with past_kvs == full forward
la, past = m(idx[:, :7])
lb, pres = m(idx[:, 7:], past_kvs=past)
assert_close(torch.cat([la, lb], 1), logits, atol=1e-5)
assert_shape(pres[0][0], (2, 4, 10, 32))
print("✅ GPT")
'''),
    ex(r'''
def gpt_param_count(vocab_size, block_size, d_model, n_layers, tied=True):
    """Exact number of parameters of the GPT above (tied head counted once); if tied=False,
    count an untied LM head (an extra vocab_size x d_model matrix, no bias)."""
    # TODO
    raise NotImplementedError
''', r'''
def gpt_param_count(vocab_size, block_size, d_model, n_layers, tied=True):
    """Exact number of parameters of the GPT above (tied head counted once); if tied=False,
    count an untied LM head (an extra vocab_size x d_model matrix, no bias)."""
    V, T, D, L = vocab_size, block_size, d_model, n_layers
    n = V * D + T * D + L * (12 * D * D + 13 * D) + 2 * D
    return n if tied else n + V * D
'''),
    code(r'''
# tests: parameter count formula vs the real module
for (V_, T_, D_, H_, L_) in [(12, 16, 64, 4, 2), (50, 32, 128, 4, 4), (7, 5, 8, 2, 3)]:
    mm = GPT(V_, T_, D_, H_, L_)
    actual = sum(p.numel() for p in mm.parameters())           # parameters() lists the tied weight once
    assert gpt_param_count(V_, T_, D_, L_) == actual, (gpt_param_count(V_, T_, D_, L_), actual)
    assert gpt_param_count(V_, T_, D_, L_, tied=False) == actual + V_ * D_
assert gpt_param_count(12, 16, 64, 2) == 101_888
print("✅ gpt_param_count")
'''),
    md(r'''
### ⚠️ Common pitfalls (model)
- `view` after `transpose` without `reshape`/`contiguous` → runtime error; or merging heads with the wrong axis order (silently scrambles heads).
- Tying by copying (`lm_head.weight.data = tok_emb.weight.data`) instead of sharing the Parameter: the two drift apart after the first step.
- Counting the tied weight twice: `sum(p.numel() for p in model.parameters())` is correct because `parameters()` de-duplicates; summing over `state_dict()` double-counts.
- Re-initialising *after* tying with a loop that touches `lm_head` last, overwriting the embedding init (harmless here, since both use std 0.02, but a bug if the stds differ).
- Fully-masked attention rows producing NaN (§2.2); positions $\ge$ `block_size` indexing past the position table.

> 🗣️ **How to say it in the interview**: "The model is a pre-norm decoder: token plus position embeddings, L blocks of causal attention and a GELU MLP, each wrapped in a residual with LayerNorm in front, then a final LayerNorm and an LM head tied to the token embedding. I initialise weights with standard deviation 0.02 and the two residual output projections with 0.02 over root 2L, so the variance of the residual stream at initialisation doesn't grow with depth. I'll check causality by perturbing one token and confirming earlier logits don't move."
'''),

    # ================================================================== 3. loss + sanity
    md(r'''
## 3. Loss and the two sanity checks

### 3.1 Next-token cross-entropy with ignored targets
With logits $z \in \mathbb R^{B\times T\times V}$ and targets $y \in \{0..V-1\}\cup\{\text{ignore}\}$, let $\mathcal S = \{(b,t): y_{bt} \ne \text{ignore}\}$. The loss is the **mean over valid targets only**:
$$\mathcal L = \frac{1}{|\mathcal S|}\sum_{(b,t)\in\mathcal S}\Big(-z_{bt,y_{bt}} + \log\sum_{v} e^{z_{bt,v}}\Big).$$
Averaging over all $BT$ positions instead would make the loss depend on how much padding a batch happens to contain. If $\mathcal S = \varnothing$ we return $0$ (keeping the graph connected so `backward()` still works).
'''),
    ex(r'''
def lm_loss(logits, targets, ignore_index=-100):
    """logits (B, T, V) float, targets (B, T) long. Mean cross-entropy over the positions whose
    target differs from ignore_index. If no target is valid, return a zero scalar that is still differentiable w.r.t. logits."""
    # TODO
    raise NotImplementedError
''', r'''
def lm_loss(logits, targets, ignore_index=-100):
    """logits (B, T, V) float, targets (B, T) long. Mean cross-entropy over the positions whose
    target differs from ignore_index. If no target is valid, return a zero scalar that is still differentiable w.r.t. logits."""
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.cross_entropy(flat_logits[valid], flat_targets[valid])
'''),
    code(r'''
# tests: lm_loss
g = torch.Generator().manual_seed(0)
lg = torch.randn(3, 4, 7, generator=g, dtype=torch.float64, requires_grad=True)
tg = torch.randint(0, 7, (3, 4), generator=g)
tg[0, :2] = -100; tg[2, 3] = -100
assert_close(lm_loss(lg, tg), F.cross_entropy(lg.reshape(-1, 7), tg.reshape(-1), ignore_index=-100))
# ignored positions do not influence the value, and receive zero gradient
lg2 = lg.detach().clone(); lg2[0, :2] += 100.0
assert_close(lm_loss(lg2, tg), lm_loss(lg, tg).detach())
lm_loss(lg, tg).backward()
assert same_values(lg.grad[0, :2], torch.zeros(2, 7)) and lg.grad[1].abs().sum() > 0
# all ignored -> 0, differentiable
z = lm_loss(lg, torch.full((3, 4), -100))
assert float(z.detach()) == 0.0 and z.requires_grad
assert_close(lm_loss(lg, torch.full((3, 4), 5), ignore_index=5), 0.0)
print("✅ lm_loss")
'''),
    md(r'''
### 3.2 Sanity check 1: the initial loss should be ≈ ln V — a derivation
**Claim.** At GPT-2 initialisation, $\mathbb E[\mathcal L] \approx \ln V + \tfrac{\sigma^2}{2}$ with $\sigma^2 = 0.02^2 D$, which is $\approx \ln V$ for small models.

1. *The final hidden state has fixed norm.* $\mathrm{LN}_f$ with $\gamma=1,\beta=0$ outputs a vector $h$ whose $D$ coordinates have empirical mean $0$ and empirical variance $1$, so $\|h\|^2 = D$ exactly (up to LayerNorm's $\epsilon$).
2. *Logits are small Gaussians.* $z_v = h\cdot e_v$ where $e_v$ is row $v$ of the embedding, with i.i.d. $\mathcal N(0, 0.02^2)$ entries. Treating $e_v$ as independent of $h$ (exact for $v$ not among the input tokens, a good approximation otherwise), $z_v \mid h \sim \mathcal N(0, 0.02^2\|h\|^2) = \mathcal N(0, \sigma^2)$, independently over $v$.
3. *Expand the cross-entropy.* $\mathcal L = -z_y + \log\sum_v e^{z_v} = -z_y + \ln V + \log\big(\tfrac1V\sum_v e^{z_v}\big)$. The first term has mean $0$. For the last term use $\tfrac1V\sum_v e^{z_v} \approx \mathbb E[e^{z}] = e^{\sigma^2/2}$ (log-normal mean; the approximation is the law of large numbers over $V$ terms).
4. *Result.* $\mathbb E[\mathcal L] \approx \ln V + \sigma^2/2$. For $D=64$: $\sigma^2 = 0.0004\cdot 64 = 0.0256$, so the correction is $0.013$; with $V = 12$, $\ln V = 2.485$.

**Interpretation.** A loss far *above* $\ln V$ at step 0 means the initial logits are large (e.g. std-1 init of the head: $\sigma^2 = D$, a confidently wrong model); a loss *below* $\ln V$ before training means target leakage (e.g. a non-causal mask).
'''),
    code(r'''
torch.manual_seed(0)
m0 = GPT(V, block_size=16, d_model=64, n_heads=4, n_layers=2)
x0, y0 = make_batch(train_examples[:256], NL_ID)
with torch.no_grad():
    loss0 = float(lm_loss(m0(x0)[0], y0))
sigma2 = 0.02 ** 2 * 64
print(f"initial loss {loss0:.4f} | ln V = {math.log(V):.4f} | ln V + sigma^2/2 = {math.log(V) + sigma2 / 2:.4f}")
assert abs(loss0 - math.log(V)) < 0.1
'''),
    md(r'''
### 3.3 Sanity check 2: overfit one batch
Take one fixed small batch and train on it alone. A model with $\sim 10^4$–$10^5$ parameters can memorise a handful of examples, so the loss must go to $\approx 0$. If it does not, the bug is in the model, the loss, or the optimiser wiring — **not** in the data or the hyperparameters — which halves the search space before you spend time on a full run. Typical failures: targets not shifted (the model is asked to copy its input — the loss still drops, so also check the first sanity check), `optimizer.zero_grad()` missing, the optimiser built over a different model's parameters, or `loss.item()` taken before `backward()` on a detached tensor.
'''),
    ex(r'''
def overfit_one_batch(model, x, y, steps=150, lr=3e-3):
    """Train `model` (returning (logits, ...) from model(x)) on the single batch (x, y) for `steps`
    AdamW steps (weight_decay=0, learning rate lr) with lm_loss. Returns the list of `steps` loss values
    (python floats), each measured before its update."""
    # TODO
    raise NotImplementedError
''', r'''
def overfit_one_batch(model, x, y, steps=150, lr=3e-3):
    """Train `model` (returning (logits, ...) from model(x)) on the single batch (x, y) for `steps`
    AdamW steps (weight_decay=0, learning rate lr) with lm_loss. Returns the list of `steps` loss values
    (python floats), each measured before its update."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.train()
    losses = []
    for _ in range(steps):
        loss = lm_loss(model(x)[0], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses
'''),
    code(r'''
# tests: overfit_one_batch
torch.manual_seed(4)
tiny = GPT(V, block_size=16, d_model=32, n_heads=2, n_layers=1)
xo, yo = make_batch(train_examples[:4], NL_ID)
losses = overfit_one_batch(tiny, xo, yo, steps=150, lr=3e-3)
assert len(losses) == 150 and abs(losses[0] - math.log(V)) < 0.2
print(f"loss {losses[0]:.3f} -> {losses[-1]:.4f}")
assert losses[-1] < 0.1, "a correct model + loss + optimiser must memorise 4 examples"
print("✅ overfit_one_batch")
'''),

    # ================================================================== 4. training
    md(r'''
## 4. Training: "now train it"

**Follow-up 1:** *"Train it on this data. Show me that it learned the task, not just that the loss went down."*

### 4.1 AdamW and why weight decay goes only on 2-D weights
Adam keeps exponential moving averages of the gradient $g_t$ and its square,
$$m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2,\qquad \hat m_t = \frac{m_t}{1-\beta_1^t},\ \hat v_t = \frac{v_t}{1-\beta_2^t}.$$

- **L2 regularisation inside Adam** adds $\lambda\theta$ to $g_t$. That term is then divided by $\sqrt{\hat v_t}$, so parameters with large gradient variance are decayed *less* — the regulariser's strength becomes an accident of gradient statistics.
- **AdamW (decoupled)** applies the decay outside the adaptive step:
$$\theta_t = \theta_{t-1} - \eta\Big(\frac{\hat m_t}{\sqrt{\hat v_t}+\epsilon} + \lambda\,\theta_{t-1}\Big)\quad\Longleftrightarrow\quad \theta \leftarrow (1-\eta\lambda)\,\theta,\ \text{then the Adam step}.$$
  Every decayed parameter shrinks by the same factor $(1-\eta\lambda)$ per step.

**Which parameters to decay.** The standard rule is "decay tensors with $\ge 2$ dimensions" (all matmul weights and embeddings), and not 1-D tensors (biases, LayerNorm $\gamma,\beta$):
1. Weight decay is a prior "this parameter should be near 0". For a matmul weight that prior limits the function's scale (useful). For a LayerNorm gain the natural value is **1**, not 0: decaying $\gamma$ toward 0 shrinks every normalised activation and fights the normalisation.
2. Biases and gains are $O(D)$ parameters versus $O(D^2)$ for weights, so they contribute negligibly to capacity; decaying them buys no regularisation.

Implementation: two parameter groups, iterating `model.parameters()` (which lists a tied weight **once**; a parameter in two groups is an error in PyTorch).
'''),
    ex(r'''
def configure_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    """Return torch.optim.AdamW over all trainable parameters of `model` (each exactly once) such that
    parameters with dim >= 2 use `weight_decay` and parameters with dim < 2 use weight decay 0."""
    # TODO
    raise NotImplementedError
''', r'''
def configure_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    """Return torch.optim.AdamW over all trainable parameters of `model` (each exactly once) such that
    parameters with dim >= 2 use `weight_decay` and parameters with dim < 2 use weight decay 0."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=betas)
'''),
    code(r'''
# tests: configure_optimizer (behavioural: with zero gradients, AdamW only applies the decay)
torch.manual_seed(5)
mo = GPT(V, 16, 32, 2, 2)
opt = configure_optimizer(mo, lr=0.1, weight_decay=0.5)
assert isinstance(opt, torch.optim.AdamW)
in_opt = [p for grp in opt.param_groups for p in grp["params"]]
assert len(in_opt) == len({id(p) for p in in_opt}) == len(list(mo.parameters())), "every parameter exactly once"
before = {name: p.detach().clone() for name, p in mo.named_parameters()}
for p in mo.parameters():
    p.grad = torch.zeros_like(p)
opt.step()
for name, p in mo.named_parameters():
    factor = (1 - 0.1 * 0.5) if p.dim() >= 2 else 1.0           # decoupled decay: theta *= (1 - lr * wd)
    assert_close(p.detach(), before[name] * factor, msg=name)
print("✅ configure_optimizer")
'''),
    md(r'''
### 4.2 Learning-rate schedule: linear warmup + cosine decay
For step $s$ (0-based), peak rate $\eta_{\max}$, warmup length $W$, total steps $S$, floor $\eta_{\min}$:
$$\eta(s) = \begin{cases}\eta_{\max}\,\dfrac{s+1}{W} & s < W\\[6pt]
\eta_{\min} + \tfrac12(\eta_{\max}-\eta_{\min})\big(1+\cos(\pi\,\rho)\big),\ \ \rho = \dfrac{s-W}{S-W} & W \le s < S\\[6pt]
\eta_{\min} & s \ge S\end{cases}$$
Check the endpoints: at $s=W$, $\rho=0$, $\cos 0 = 1$, $\eta = \eta_{\max}$ (continuous with the end of warmup); as $s\to S$, $\rho\to1$, $\cos\pi=-1$, $\eta\to\eta_{\min}$.

**Why warm up.** Adam's normalised update $\hat m/\sqrt{\hat v}$ has magnitude $\approx 1$ per coordinate *regardless of the gradient's scale* (at $t=1$: $\hat m_1/\sqrt{\hat v_1} = g_1/|g_1| = \pm1$). So the first steps move every weight by $\approx \eta$, even though $\hat v$ is estimated from one or two samples and the network is far from any sensible region. A ramp keeps those early, poorly-informed steps small. **Why decay.** Near a minimum, gradient noise makes the iterate bounce in a region of radius proportional to $\eta$; shrinking $\eta$ shrinks that region.

### 4.3 Gradient clipping (global norm)
With all gradients concatenated into one vector $g$, clipping to $c$ rescales $g \leftarrow g\cdot\min\!\big(1, \tfrac{c}{\|g\|_2}\big)$. This preserves the **direction** of the update and only caps its length, protecting against rare loss spikes. (Clipping each parameter separately changes the direction.) It must be applied **after** `backward()` and **before** `step()`.
'''),
    ex(r'''
def lr_at(step, max_lr, warmup_steps, total_steps, min_lr):
    """Linear warmup then cosine decay (0-based step):
       step < warmup_steps:                 max_lr * (step + 1) / warmup_steps
       warmup_steps <= step < total_steps:  min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * (step - warmup_steps) / (total_steps - warmup_steps)))
       step >= total_steps:                 min_lr
    Returns a python float."""
    # TODO
    raise NotImplementedError
''', r'''
def lr_at(step, max_lr, warmup_steps, total_steps, min_lr):
    """Linear warmup then cosine decay (0-based step):
       step < warmup_steps:                 max_lr * (step + 1) / warmup_steps
       warmup_steps <= step < total_steps:  min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(pi * (step - warmup_steps) / (total_steps - warmup_steps)))
       step >= total_steps:                 min_lr
    Returns a python float."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return float(min_lr)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
'''),
    code(r'''
# tests: lr_at
assert_close(lr_at(0, 1.0, 10, 110, 0.1), 0.1)
assert_close(lr_at(9, 1.0, 10, 110, 0.1), 1.0)
assert_close(lr_at(10, 1.0, 10, 110, 0.1), 1.0)
assert_close(lr_at(60, 1.0, 10, 110, 0.1), 0.55)                 # half-way: cos(pi/2) = 0
assert_close(lr_at(110, 1.0, 10, 110, 0.1), 0.1) and is_close(lr_at(500, 1.0, 10, 110, 0.1), 0.1)
sched = [lr_at(s, 1.0, 10, 110, 0.1) for s in range(110)]
assert all(a <= b for a, b in zip(sched[:10], sched[1:11])) and all(a >= b for a, b in zip(sched[10:], sched[11:]))
print("✅ lr_at")
'''),
    md(r'''
### 4.4 Validation: `torch.no_grad()` and `model.eval()` do different things
- `torch.no_grad()` stops autograd from **recording** the graph: no activations are kept for backward, so evaluation uses less memory and time, and no `.grad` can be produced.
- `model.eval()` switches **layer behaviour**: dropout becomes the identity, batch-norm uses running statistics. It does *not* disable gradients.
You need both, and you must **restore the previous mode** afterwards (a training loop that calls `evaluate` and then silently keeps training in eval mode trains without dropout).

For the validation loss we average over **tokens**, not over batches: $\bar{\mathcal L} = \sum_{\text{batches}} \sum_{\text{valid}} \ell \big/ \sum_{\text{batches}} |\mathcal S|$. (A mean of per-batch means over-weights small batches.)
'''),
    ex(r'''
def evaluate(model, batches, ignore_index=-100):
    """Token-weighted mean cross-entropy of `model` over a list of (x, y) batches (model(x)[0] = logits),
    ignoring targets == ignore_index. Runs under torch.no_grad() in eval mode and restores the model's
    previous training/eval mode before returning. Returns a python float."""
    # TODO
    raise NotImplementedError
''', r'''
def evaluate(model, batches, ignore_index=-100):
    """Token-weighted mean cross-entropy of `model` over a list of (x, y) batches (model(x)[0] = logits),
    ignoring targets == ignore_index. Runs under torch.no_grad() in eval mode and restores the model's
    previous training/eval mode before returning. Returns a python float."""
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        with torch.no_grad():
            for x, y in batches:
                logits = model(x)[0]
                total += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                         ignore_index=ignore_index, reduction="sum").item()
                count += int((y != ignore_index).sum())
    finally:
        model.train(was_training)
    return total / max(count, 1)
'''),
    code(r'''
# tests: evaluate
class _DropoutLM(nn.Module):               # a model whose output depends on train/eval mode
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, V)
        self.drop = nn.Dropout(0.5)
    def forward(self, x):
        return self.drop(self.emb(x)), None

torch.manual_seed(6)
dm = _DropoutLM()
vb = [make_batch(val_examples[:3], NL_ID), make_batch(val_examples[3:10], NL_ID)]
manual_sum = sum(F.cross_entropy(dm.emb(x).reshape(-1, V), y.reshape(-1), reduction="sum").item() for x, y in vb)
manual_cnt = sum(int((y != -100).sum()) for _, y in vb)
dm.train()
assert_close(evaluate(dm, vb), manual_sum / manual_cnt)           # eval mode: dropout off, token-weighted
assert dm.training, "previous (train) mode must be restored"
dm.eval(); evaluate(dm, vb); assert not dm.training, "previous (eval) mode must be restored"
assert all(p.grad is None for p in dm.parameters())
print("✅ evaluate")
'''),
    md(r'''
### 4.5 The training loop
One step, in order — every line is a classic interview bug if misplaced:
1. set the learning rate for this step in **every** param group;
2. fetch a batch; forward; `lm_loss`;
3. `zero_grad` → `backward` → **clip** → `step` (clip after backward, before step);
4. log the loss as a python float (`loss.item()`; storing the tensor keeps the whole graph alive);
5. every `eval_every` steps (and after the last step), compute the validation loss with `evaluate`.
'''),
    ex(r'''
def train(model, get_train_batch, cfg, val_batches=None):
    """Train `model` in place. get_train_batch() -> (x, y). cfg: dict with keys
      steps, max_lr, min_lr, warmup_steps, weight_decay, grad_clip, eval_every, and optional betas (default (0.9, 0.95)).
    Optimizer: configure_optimizer(model, cfg["max_lr"], cfg["weight_decay"], betas). For step s = 0..steps-1:
      lr = lr_at(s, max_lr, warmup_steps, steps, min_lr) in all param groups; loss = lm_loss(model(x)[0], y);
      zero_grad, backward, clip the global grad norm to grad_clip, optimizer step.
      If val_batches is given and ((s + 1) % eval_every == 0 or s == steps - 1): record (s, evaluate(model, val_batches)).
    Returns {"train_loss": [float per step], "lr": [float per step], "val_loss": [(step, float), ...]}.
    The model must be in training mode when the function returns."""
    # TODO
    raise NotImplementedError
''', r'''
def train(model, get_train_batch, cfg, val_batches=None):
    """Train `model` in place. get_train_batch() -> (x, y). cfg: dict with keys
      steps, max_lr, min_lr, warmup_steps, weight_decay, grad_clip, eval_every, and optional betas (default (0.9, 0.95)).
    Optimizer: configure_optimizer(model, cfg["max_lr"], cfg["weight_decay"], betas). For step s = 0..steps-1:
      lr = lr_at(s, max_lr, warmup_steps, steps, min_lr) in all param groups; loss = lm_loss(model(x)[0], y);
      zero_grad, backward, clip the global grad norm to grad_clip, optimizer step.
      If val_batches is given and ((s + 1) % eval_every == 0 or s == steps - 1): record (s, evaluate(model, val_batches)).
    Returns {"train_loss": [float per step], "lr": [float per step], "val_loss": [(step, float), ...]}.
    The model must be in training mode when the function returns."""
    opt = configure_optimizer(model, cfg["max_lr"], cfg["weight_decay"], cfg.get("betas", (0.9, 0.95)))
    hist = {"train_loss": [], "lr": [], "val_loss": []}
    model.train()
    S = cfg["steps"]
    for s in range(S):
        lr = lr_at(s, cfg["max_lr"], cfg["warmup_steps"], S, cfg["min_lr"])
        for group in opt.param_groups:
            group["lr"] = lr
        x, y = get_train_batch()
        loss = lm_loss(model(x)[0], y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        hist["train_loss"].append(loss.item())
        hist["lr"].append(lr)
        if val_batches is not None and ((s + 1) % cfg["eval_every"] == 0 or s == S - 1):
            hist["val_loss"].append((s, evaluate(model, val_batches)))
    model.train()
    return hist
'''),
    code(r'''
# tests: train (small run; checks the contract, not the final quality)
torch.manual_seed(7)
small = GPT(V, 16, 32, 2, 1)
g_small = torch.Generator().manual_seed(0)

def small_batch():
    ix = torch.randint(0, len(train_examples), (32,), generator=g_small).tolist()
    return make_batch([train_examples[i] for i in ix], NL_ID)

cfg_small = dict(steps=25, max_lr=3e-3, min_lr=3e-4, warmup_steps=5, weight_decay=0.1, grad_clip=1.0, eval_every=10)
h = train(small, small_batch, cfg_small, val_batches=[make_batch(val_examples[:64], NL_ID)])
assert len(h["train_loss"]) == 25 and len(h["lr"]) == 25
assert_close(h["lr"], [lr_at(s, 3e-3, 5, 25, 3e-4) for s in range(25)])
assert [s for s, _ in h["val_loss"]] == [9, 19, 24]
assert small.training
assert h["train_loss"][-1] < h["train_loss"][0]
print("✅ train (contract)")
'''),
    md(r'''
### 4.6 The real run
Model: $D=64$, $H=4$, $L=2$, `block_size` 16 (the longest example has $1+6+1+6+1 = 15$ tokens, so $x$ has at most 14). Batches of 64 random training examples drawn with a seeded generator; 450 steps; peak LR $3\cdot10^{-3}$ with 40 warmup steps; $\beta_2 = 0.98$ (a shorter second-moment memory suits a short run). On one CPU thread this takes roughly 10–25 s depending on the machine.
'''),
    code(r'''
torch.manual_seed(0)
model = GPT(V, block_size=16, d_model=64, n_heads=4, n_layers=2)
g_train = torch.Generator().manual_seed(1)


def get_train_batch(batch_size=64):
    ix = torch.randint(0, len(train_examples), (batch_size,), generator=g_train).tolist()
    return make_batch([train_examples[i] for i in ix], NL_ID)


val_batches = [make_batch(val_examples[i:i + 150], NL_ID) for i in range(0, len(val_examples), 150)]
cfg = dict(steps=450, max_lr=3e-3, min_lr=3e-4, warmup_steps=40, weight_decay=0.1, grad_clip=1.0,
           eval_every=150, betas=(0.9, 0.98))
t0 = time.time()
history = train(model, get_train_batch, cfg, val_batches)
train_seconds = time.time() - t0
for s, vl in history["val_loss"]:
    print(f"step {s:4d}  train {history['train_loss'][s]:.4f}  val {vl:.4f}")
print(f"trained {gpt_param_count(V, 16, 64, 2):,} parameters in {train_seconds:.1f} s")
assert history["val_loss"][-1][1] < 0.1, "validation loss on answer tokens should be clearly low"
'''),
    md(r'''
### 4.7 Measuring the task, not the loss: teacher-forced exact match
**Definition.** An example (prompt, answer $a_1..a_k$) is *solved under teacher forcing* if, feeding prompt $+\,a_1..a_{k-1}$, the argmax prediction at every answer position $j$ equals $a_j$.

**Claim.** This holds iff greedy decoding from the prompt produces exactly $a_1..a_k$ (ignoring exact ties in the argmax).
1. (⇒) Greedy step 1 sees the prompt — the same context as teacher forcing at position 1 — so it emits $\arg\max = a_1$. Inductively, if greedy has emitted $a_1..a_{j-1}$, its context at step $j$ equals the teacher-forced context, so it emits $a_j$.
2. (⇐) Let $j$ be the first position where the teacher-forced argmax differs from $a_j$. Greedy has emitted $a_1..a_{j-1}$ (by the argument above), so its context at step $j$ is the teacher-forced one and it emits the wrong token.

So one batched forward pass measures the same thing as $k$ sequential decoding steps. (For *sampling*, there is no such shortcut.)
'''),
    ex(r'''
def exact_match_accuracy(model, examples, pad_id):
    """examples: list of (prompt_ids, answer_ids). Fraction (python float) of examples for which the argmax of
    model(x)[0] (teacher forcing, x from make_batch with mask_prompt=True) equals the target at EVERY answer
    position. Evaluate under torch.no_grad() in eval mode and restore the previous mode."""
    # TODO
    raise NotImplementedError
''', r'''
def exact_match_accuracy(model, examples, pad_id):
    """examples: list of (prompt_ids, answer_ids). Fraction (python float) of examples for which the argmax of
    model(x)[0] (teacher forcing, x from make_batch with mask_prompt=True) equals the target at EVERY answer
    position. Evaluate under torch.no_grad() in eval mode and restore the previous mode."""
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            x, y = make_batch(examples, pad_id)
            pred = model(x)[0].argmax(dim=-1)
            ok = ((pred == y) | (y == -100)).all(dim=1)
    finally:
        model.train(was_training)
    return ok.float().mean().item()
'''),
    code(r'''
# tests: exact_match_accuracy with a rule-based "oracle" LM for the sorting format
GT_ID = tok.encode(">")[0]

class _SortOracle(nn.Module):
    """Predicts the correct next token after '>' (optionally wrong for inputs of length `break_len`)."""
    def __init__(self, break_len=None):
        super().__init__()
        self.break_len = break_len
    def forward(self, x):
        out = torch.zeros(*x.shape, V)
        for b, row in enumerate(x.tolist()):
            gt = row.index(GT_ID)
            s = tok.decode(row[1:gt])
            answer = tok.encode(answer_text(s))
            for t in range(gt, len(row)):
                k = t - gt
                if k < len(answer):
                    target = answer[k]
                    if self.break_len == len(s) and k == 0:
                        target = (target + 1) % V
                    out[b, t, target] = 10.0
        return out, None

assert exact_match_accuracy(_SortOracle(), test_examples[:100], NL_ID) == 1.0
expected = 1 - sum(len(s) == 5 for s in test_problems[:100]) / 100
assert_close(exact_match_accuracy(_SortOracle(break_len=5), test_examples[:100], NL_ID), expected)
# the trained model on HELD-OUT inputs
acc = exact_match_accuracy(model, test_examples, NL_ID)
print(f"held-out exact-match accuracy: {acc:.3f}")
assert acc >= 0.9, "the trained model should sort unseen digit strings"
print("✅ exact_match_accuracy")
'''),
    md(r'''
### ⚠️ Common pitfalls (training)
- Calling `clip_grad_norm_` before `backward()` (clips stale gradients) or after `step()` (no effect).
- `hist.append(loss)` instead of `loss.item()`: every stored tensor keeps its computation graph alive → memory grows every step.
- Setting the LR only in `param_groups[0]` when there are two groups.
- Building the optimiser *before* tying weights or *before* moving the model to a device (it then holds stale Parameters).
- Evaluating with `torch.no_grad()` but without `model.eval()` (dropout still on), or vice versa, and not restoring train mode.
- Reporting only the loss: on a task with an answer, report exact-match accuracy on **held-out** inputs.

> 🗣️ **How to say it in the interview**: "I use AdamW with weight decay only on the matrices — biases and LayerNorm gains stay undecayed because their natural value isn't zero. The learning rate warms up linearly, since Adam's first updates have unit size per coordinate regardless of the gradient, and then decays on a cosine. I clip the global gradient norm between backward and step. Every few hundred steps I evaluate under no_grad in eval mode, and at the end I measure exact-match accuracy on inputs the model has never seen, which under teacher forcing is equivalent to greedy decoding."
'''),

    # ================================================================== 5. generation
    md(r'''
## 5. Generation: "now generate fast"

### 5.1 Decoding rules
Given the last-position logits $z \in \mathbb R^{V}$:
- **Greedy** ($\tau = 0$): $\arg\max_v z_v$.
- **Temperature** $\tau > 0$: sample from $p_v \propto \exp(z_v/\tau)$. $\tau < 1$ sharpens, $\tau > 1$ flattens; $\tau \to 0$ recovers greedy.
- **Top-k**: keep the $k$ largest $z_v$ (set the rest to $-\infty$) before the softmax, so $p_v = e^{z_v/\tau}/\sum_{u\in\text{top-}k} e^{z_u/\tau}$ for $v$ in the top-$k$ and $0$ otherwise.
Chapter 14 covers top-p / min-p, sorting-free top-k and beam search.
'''),
    ex(r'''
def sample_next(logits, temperature=1.0, top_k=None, generator=None):
    """logits: (B, V). Returns (B,) long next-token ids.
    temperature == 0: argmax (deterministic). Otherwise sample from softmax(logits / temperature), restricted
    to the top_k largest logits if top_k is not None (ties at the k-th value may be kept). Use only `generator`
    for randomness."""
    # TODO
    raise NotImplementedError
''', r'''
def sample_next(logits, temperature=1.0, top_k=None, generator=None):
    """logits: (B, V). Returns (B,) long next-token ids.
    temperature == 0: argmax (deterministic). Otherwise sample from softmax(logits / temperature), restricted
    to the top_k largest logits if top_k is not None (ties at the k-th value may be kept). Use only `generator`
    for randomness."""
    if temperature == 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if top_k is not None:
        k = min(int(top_k), logits.shape[-1])
        kth = torch.topk(logits, k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
'''),
    code(r'''
# tests: sample_next
g = torch.Generator().manual_seed(0)
lg = torch.randn(4, 10, generator=g)
assert same_values(sample_next(lg, temperature=0), lg.argmax(-1))
assert same_values(sample_next(lg, 1.0, top_k=1, generator=g), lg.argmax(-1))
row = torch.tensor([[2.0, 0.5, 1.5, -1.0, 0.0, 1.0]])
N = 20000
s = sample_next(row.expand(N, 6), temperature=0.7, generator=torch.Generator().manual_seed(1))
freq = torch.bincount(s, minlength=6).double() / N
assert_close(freq, torch.softmax(row[0].double() / 0.7, -1), atol=0.015)
s = sample_next(row.expand(N, 6), temperature=1.0, top_k=3, generator=torch.Generator().manual_seed(2))
assert set(s.tolist()) <= {0, 2, 5}, "top-k must never sample outside the k largest logits"
ref = torch.zeros(6, dtype=torch.float64); ref[[0, 2, 5]] = torch.softmax(row[0, [0, 2, 5]].double(), -1)
assert_close(torch.bincount(s, minlength=6).double() / N, ref, atol=0.015)
a = sample_next(row.expand(50, 6), 1.0, generator=torch.Generator().manual_seed(3))
b = sample_next(row.expand(50, 6), 1.0, generator=torch.Generator().manual_seed(3))
assert same_values(a, b), "same generator seed -> same samples"
print("✅ sample_next")
'''),
    md(r'''
### 5.2 The naive generator (full recomputation)
At each step, run the model on the whole sequence so far (cropped to the last `block_size` tokens), take the last position's logits, choose a token, append it. Stop after `max_new_tokens` or right after emitting `eos_id`. Cost for a prompt of length $m$ and $n$ new tokens: the step that produces token $j$ processes $m+j-1$ positions, so the total is $\sum_{j=1}^{n}(m+j-1) = nm + n(n-1)/2 = O(nm + n^2)$ position-forwards, each of which also attends over the prefix.
'''),
    ex(r'''
def generate_naive(model, prompt, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, generator=None):
    """prompt: non-empty list of ids. Autoregressive generation for ONE sequence by full recomputation:
    each step runs model on the last model.block_size ids, takes the last logits, picks the next id with
    sample_next(..., temperature, top_k, generator). Stops after max_new_tokens ids, or right after eos_id
    is generated (eos included). Runs under torch.no_grad() in eval mode, restores the previous mode.
    Returns the list of NEW ids only."""
    # TODO
    raise NotImplementedError
''', r'''
def generate_naive(model, prompt, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, generator=None):
    """prompt: non-empty list of ids. Autoregressive generation for ONE sequence by full recomputation:
    each step runs model on the last model.block_size ids, takes the last logits, picks the next id with
    sample_next(..., temperature, top_k, generator). Stops after max_new_tokens ids, or right after eos_id
    is generated (eos included). Runs under torch.no_grad() in eval mode, restores the previous mode.
    Returns the list of NEW ids only."""
    was_training = model.training
    model.eval()
    ids, new = list(prompt), []
    try:
        with torch.no_grad():
            for _ in range(max_new_tokens):
                ctx = torch.tensor([ids[-model.block_size:]], dtype=torch.long)
                logits = model(ctx)[0][:, -1]
                nxt = int(sample_next(logits, temperature, top_k, generator)[0])
                ids.append(nxt)
                new.append(nxt)
                if eos_id is not None and nxt == eos_id:
                    break
    finally:
        model.train(was_training)
    return new
'''),
    code(r'''
# tests: generate_naive
for s in test_problems[:20]:
    out = generate_naive(model, tok.encode(prompt_text(s)), 8, eos_id=NL_ID)
    assert out[-1] == NL_ID or len(out) == 8
    assert NL_ID not in out[:-1], "generation must stop right after the end token"
ok = sum(tok.decode(generate_naive(model, tok.encode(prompt_text(s)), 8, eos_id=NL_ID)) == answer_text(s)
         for s in test_problems[:50])
print(f"greedy generation solves {ok}/50 held-out prompts, e.g.",
      repr(test_problems[0]), "->", repr(tok.decode(generate_naive(model, tok.encode(prompt_text(test_problems[0])), 8, eos_id=NL_ID))))
assert ok >= 45
# max_new_tokens respected without eos; training mode restored
model.train()
assert len(generate_naive(model, [NL_ID], 5)) == 5 and model.training
print("✅ generate_naive")
'''),
    md(r'''
### 5.3 Why a KV cache gives *identical* outputs — the causality argument
Let $h^{(l)}_t$ be the hidden state of layer $l$ at position $t$, and $k^{(l)}_t, v^{(l)}_t$ the key/value computed from it.

**Lemma.** In a causal decoder, $h^{(l)}_t$ is a function of $(x_1,\dots,x_t)$ only (and their position ids).

*Proof by induction on $l$.* For $l=0$, $h^{(0)}_t = E[x_t] + P[p_t]$ depends on $x_t$ only. Assume the claim for layer $l-1$. In layer $l$: LayerNorm and the MLP act on each position separately, so they preserve the property. Attention at query position $t$ combines $q_t$ with $k_s, v_s$ for $s \le t$ only (causal mask); by the induction hypothesis these depend on $x_{\le s} \subseteq x_{\le t}$. The residual additions preserve it too. ∎

**Consequence.** When we append token $x_{t+1}$, all $k^{(l)}_s, v^{(l)}_s$ for $s \le t$ are **unchanged** — recomputing them is pure waste. Caching them and running the network on the single new position (whose query attends to the cached keys plus its own) produces the same numbers as the full forward, up to floating-point summation order. This is why the test below can demand equality of the generated tokens.

**Cost.** Prefill processes $m$ positions once; each decode step processes **one** position, attending over $t$ cached keys: $O(tD)$ per layer instead of $O(t D^2 + t^2 D)$ for recomputation. **Memory**: the cache holds $2 \cdot L \cdot B \cdot t \cdot D$ numbers (keys and values, every layer) — the quantity that dominates serving (Chapter 15).

**Interface used below.** `model(ids)` returns `(logits, presents)`; feeding `model(new_ids, past_kvs=presents)` continues the sequence, and position ids default to $P, P+1, \dots$ where $P$ is the cached length.
'''),
    ex(r'''
def generate_kv(model, prompt, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, generator=None):
    """Same contract and output as generate_naive, but with a KV cache: one forward over the prompt (prefill),
    then one forward per generated token feeding only that token with past_kvs.
    Assume len(prompt) + max_new_tokens <= model.block_size."""
    # TODO
    raise NotImplementedError
''', r'''
def generate_kv(model, prompt, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, generator=None):
    """Same contract and output as generate_naive, but with a KV cache: one forward over the prompt (prefill),
    then one forward per generated token feeding only that token with past_kvs.
    Assume len(prompt) + max_new_tokens <= model.block_size."""
    was_training = model.training
    model.eval()
    new = []
    try:
        with torch.no_grad():
            logits, past = model(torch.tensor([list(prompt)], dtype=torch.long))
            for step in range(max_new_tokens):
                nxt = int(sample_next(logits[:, -1], temperature, top_k, generator)[0])
                new.append(nxt)
                if (eos_id is not None and nxt == eos_id) or step == max_new_tokens - 1:
                    break
                logits, past = model(torch.tensor([[nxt]], dtype=torch.long), past_kvs=past)
    finally:
        model.train(was_training)
    return new
'''),
    code(r'''
# tests: generate_kv == generate_naive (trained model with eos, and a random model filling the context)
for s in test_problems[:30]:
    p = tok.encode(prompt_text(s))
    assert generate_kv(model, p, 8, eos_id=NL_ID) == generate_naive(model, p, 8, eos_id=NL_ID), s
torch.manual_seed(8)
rnd = GPT(V, 16, 32, 2, 2)
for L0 in [1, 3, 9]:
    p = torch.randint(0, V, (L0,), generator=torch.Generator().manual_seed(L0)).tolist()
    assert generate_kv(rnd, p, 16 - L0) == generate_naive(rnd, p, 16 - L0)
# speed (printed only): a deeper context makes the difference visible
big = GPT(V, 256, 64, 4, 2)
p = [NL_ID] * 8
t0 = time.time(); generate_naive(big, p, 200); t_naive = time.time() - t0
t0 = time.time(); generate_kv(big, p, 200); t_kv = time.time() - t0
print(f"200 tokens: naive {t_naive:.2f}s, KV cache {t_kv:.2f}s ({t_naive / max(t_kv, 1e-9):.1f}x)")
print("✅ generate_kv")
'''),
    md(r'''
### ⚠️ Common pitfalls (generation)
- Forgetting to advance the **position ids** of the new token (it must be $P$, not $0$); our `GPT` derives it from the cache length.
- Feeding the whole sequence again *and* passing the cache (keys get duplicated).
- Cropping the context to `block_size` with a cache: absolute positions keep growing; you must either stop or re-prefill (or use relative positions such as RoPE with a sliding window — Chapter 10/14).
- Sampling in train mode (dropout on) or without `no_grad` (memory grows with every step).
- Checking `eos` before appending it: the spec here *includes* the end token in the output.

> 🗣️ **How to say it in the interview**: "Because attention is causal, the keys and values of earlier positions never change when I append a token, so I cache them per layer. Generation becomes one prefill over the prompt and then one single-token forward per step, attending to the cache. I'll prove it's correct by checking that greedy decoding with and without the cache gives the same tokens."
'''),

    # ================================================================== 6. batched
    md(r'''
## 6. Batched generation: "now batch prompts of different lengths"

**Follow-up 3:** *"You have many prompts of different lengths. Generate for all of them in one batch, and make sure the result is the same as generating them one by one."*

### 6.1 Why left padding, and why it needs both a mask and position ids
Let prompt $b$ have length $m_b$ and $M = \max_b m_b$.

1. **Left, not right.** In a decode step every row appends one token, and with a KV cache that token becomes one new **column** of the batch tensor. With left padding the last real token of every row is in column $M-1$, so each step appends column $M, M+1, \dots$ for all rows simultaneously. With right padding, row $b$'s next token belongs in column $m_b$, which differs across rows; a single new column cannot serve all rows.
2. **Mask.** Row $b$ has $M - m_b$ pad tokens in columns $0..M-m_b-1$. Pad keys must receive **zero** attention weight, so we pass `key_mask[b, j] = (j ≥ M - m_b)`, extended with `True` for every generated column.
3. **Position ids.** With learned absolute positions, the token in column $c$ of row $b$ is the $(c - (M - m_b))$-th real token. If we used the column index as its position, the first real token would get embedding $P[M-m_b]$ instead of $P[0]$ and the computation would differ from the unpadded one. So `position_ids[b, c] = c - (M - m_b)` for real tokens, i.e. the running count of real tokens minus one (`cumsum(mask) - 1`); pads get $0$ (any valid index — they are never attended to). New tokens continue from the row's last position $+1$.
4. **Equivalence.** For a real query of row $b$, the allowed keys are exactly its real tokens at or before it, with the same token ids and the same position ids as in the unpadded sequence; by the lemma of §5.3 (applied per row), every real hidden state, key, value and logit equals the unpadded one. Pad positions compute meaningless values (or zeros, for fully-masked rows) that no real position ever reads.
'''),
    ex(r'''
def left_pad(prompts, pad_id):
    """prompts: list of non-empty lists of ids. Returns (ids, key_mask, position_ids), each (B, M), M = max length:
      ids: left-padded with pad_id (long); key_mask: True at real tokens (bool);
      position_ids: 0, 1, ..., m_b - 1 at the real tokens of row b, 0 at pads (long)."""
    # TODO
    raise NotImplementedError
''', r'''
def left_pad(prompts, pad_id):
    """prompts: list of non-empty lists of ids. Returns (ids, key_mask, position_ids), each (B, M), M = max length:
      ids: left-padded with pad_id (long); key_mask: True at real tokens (bool);
      position_ids: 0, 1, ..., m_b - 1 at the real tokens of row b, 0 at pads (long)."""
    M = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), M), pad_id, dtype=torch.long)
    mask = torch.zeros(len(prompts), M, dtype=torch.bool)
    for b, p in enumerate(prompts):
        ids[b, M - len(p):] = torch.tensor(p, dtype=torch.long)
        mask[b, M - len(p):] = True
    position_ids = (mask.long().cumsum(dim=1) - 1).clamp(min=0)
    return ids, mask, position_ids
'''),
    code(r'''
# tests: left_pad
ids, km, pos = left_pad([[5, 6, 7], [8], [1, 2]], pad_id=0)
assert same_values(ids, [[5, 6, 7], [0, 0, 8], [0, 1, 2]])
assert same_values(km, [[True, True, True], [False, False, True], [False, True, True]])
assert same_values(pos, [[0, 1, 2], [0, 0, 0], [0, 0, 1]])
# model-level check: left-padded batch forward == per-sequence forward at the real positions
prompts = [tok.encode(prompt_text(s)) for s in ["93", "4031", "777012"]]
ids, km, pos = left_pad(prompts, NL_ID)
model.eval()
with torch.no_grad():
    batched = model(ids, position_ids=pos, key_mask=km)[0]
    for b, p in enumerate(prompts):
        single = model(torch.tensor([p]))[0][0]
        assert_close(batched[b, ids.shape[1] - len(p):], single, atol=1e-5)
    wrong = model(ids, key_mask=km)[0]                       # column indices as positions -> different logits
    assert not is_close(wrong[1, -1], batched[1, -1], atol=1e-3)
model.train()
print("✅ left_pad")
'''),
    ex(r'''
def generate_batched(model, prompts, max_new_tokens, pad_id, eos_id=None):
    """Greedy generation for a batch of prompts of different lengths, using left_pad, key_mask, position_ids
    and the KV cache. Result for prompt b must equal generate_kv(model, prompts[b], max_new_tokens, eos_id=eos_id)
    (greedy). Returns a list (one per prompt) of lists of NEW ids, each cut right after its first eos_id.
    Runs under torch.no_grad() in eval mode and restores the previous mode.
    Assume max(len(p)) + max_new_tokens <= model.block_size."""
    # TODO
    raise NotImplementedError
''', r'''
def generate_batched(model, prompts, max_new_tokens, pad_id, eos_id=None):
    """Greedy generation for a batch of prompts of different lengths, using left_pad, key_mask, position_ids
    and the KV cache. Result for prompt b must equal generate_kv(model, prompts[b], max_new_tokens, eos_id=eos_id)
    (greedy). Returns a list (one per prompt) of lists of NEW ids, each cut right after its first eos_id.
    Runs under torch.no_grad() in eval mode and restores the previous mode.
    Assume max(len(p)) + max_new_tokens <= model.block_size."""
    was_training = model.training
    model.eval()
    B = len(prompts)
    outs, done = [[] for _ in range(B)], [False] * B
    try:
        with torch.no_grad():
            ids, mask, pos = left_pad(prompts, pad_id)
            logits, past = model(ids, position_ids=pos, key_mask=mask)
            last_pos = pos[:, -1]
            for step in range(max_new_tokens):
                nxt = logits[:, -1].argmax(dim=-1)                   # (B,)
                for b in range(B):
                    if not done[b]:
                        outs[b].append(int(nxt[b]))
                        done[b] = eos_id is not None and int(nxt[b]) == eos_id
                if all(done) or step == max_new_tokens - 1:
                    break
                last_pos = last_pos + 1
                mask = torch.cat([mask, torch.ones(B, 1, dtype=torch.bool)], dim=1)
                logits, past = model(nxt[:, None], position_ids=last_pos[:, None], key_mask=mask, past_kvs=past)
    finally:
        model.train(was_training)
    return outs
'''),
    code(r'''
# tests: generate_batched == per-sequence generation
prompts = [tok.encode(prompt_text(s)) for s in test_problems[:40]]
assert len({len(p) for p in prompts}) > 1, "prompts must have different lengths"
batched = generate_batched(model, prompts, 8, pad_id=NL_ID, eos_id=NL_ID)
for p, out in zip(prompts, batched):
    assert out == generate_kv(model, p, 8, eos_id=NL_ID)
# random model, no eos, very different lengths
rp = [torch.randint(0, V, (n,), generator=torch.Generator().manual_seed(10 + n)).tolist() for n in [1, 4, 9, 2]]
outs = generate_batched(rnd, rp, 7, pad_id=0)
for p, out in zip(rp, outs):
    assert out == generate_kv(rnd, p, 7) and len(out) == 7
# the whole held-out set in one batch
t0 = time.time()
all_outs = generate_batched(model, [tok.encode(prompt_text(s)) for s in test_problems], 8, NL_ID, NL_ID)
gen_acc = sum(tok.decode(o) == answer_text(s) for o, s in zip(all_outs, test_problems)) / len(test_problems)
print(f"batched greedy accuracy on {len(test_problems)} held-out prompts: {gen_acc:.3f} ({time.time() - t0:.2f}s)")
assert abs(gen_acc - acc) < 0.01, "teacher-forced exact match and greedy accuracy must agree (section 4.7)"
assert gen_acc >= 0.9
print("✅ generate_batched")
'''),
    md(r'''
### ⚠️ Common pitfalls (batching)
- Right-padding prompts for generation: the next token of a short row lands after its pads.
- Masking pads but keeping column-index positions (the test above shows the logits change).
- `NaN` from pad queries with no allowed key: one NaN in layer 1 becomes NaN keys/values in layer 2 and, through $0\cdot\text{NaN}=\text{NaN}$, can poison real rows even when the mask gives them zero weight. Define fully-masked rows as zeros.
- Forgetting to extend `key_mask` with a `True` column at each decode step (shape mismatch, or new tokens masked out).
- Stopping the whole batch at the first `eos`: rows finish independently; keep decoding until all are done and cut each row after its own `eos`.

> 🗣️ **How to say it in the interview**: "I left-pad so that every row's next token lands in the same new column, which keeps one rectangular KV cache. Two things then have to be fixed: an attention mask so nothing attends to pads, and position ids that count only real tokens, so each row sees exactly the positions it would see alone. Rows that hit the end token are marked done, and I check the batched result against one-at-a-time generation."
'''),

    # ================================================================== 7. compute
    md(r'''
## 7. Compute and memory: FLOPs, mixed precision, activation checkpointing

### 7.1 Deriving "training FLOPs ≈ 6 · N · tokens"
Count one multiply-add as **2 FLOPs**. Consider a weight matrix $W \in \mathbb R^{m\times n}$ applied to one token, $y = W x$, and let $N$ be the total number of matmul weights.

1. **Forward: 2 FLOPs per weight per token.** $y_i = \sum_{a=1}^{n} W_{ia}x_a$ takes $n$ multiply-adds for each of $m$ outputs: $mn$ multiply-adds $= 2mn = 2\cdot(\#\text{weights})$.
2. **Backward: 4 FLOPs per weight per token.** Given $\partial\mathcal L/\partial y$, we need
   - the input gradient $\partial\mathcal L/\partial x = W^\top \partial\mathcal L/\partial y$: another $mn$ multiply-adds $= 2mn$ (needed to keep backpropagating), and
   - the weight gradient $\partial\mathcal L/\partial W = (\partial\mathcal L/\partial y)\,x^\top$: $mn$ multiply-adds $= 2mn$.
3. **Total**: $(2 + 4)\,mn$ per weight matrix per token; summing over all matrices gives $6N$ per token, so a run over $D_{\text{tok}}$ tokens costs $C \approx 6 N D_{\text{tok}}$.
4. **Attention scores** are matmuls between activations, not weights. Per layer and per token with context $T$: $q\cdot k$ against $T$ keys costs $T D$ multiply-adds, and the weighted sum of $T$ values another $T D$: $4TD$ FLOPs forward, $\times 3$ for forward+backward $= 12TD$; over $L$ layers, $12 L T D$ per token. Total: $C \approx (6N + 12 L T D)\,D_{\text{tok}}$. (Causal kernels skip about half of the score matrix; the formula counts the full square.)
5. **What counts in $N$.** Embedding lookups are gathers (no FLOPs), but a (tied) LM head *is* a matmul with $VD$ weights, so it counts. Biases and LayerNorms are $O(D)$ per token — negligible.

**Worked example.** A 7B-parameter model on $2\cdot10^{12}$ tokens: $C = 6\cdot 7\cdot10^9\cdot 2\cdot10^{12} = 8.4\cdot10^{22}$ FLOPs. On 1024 accelerators with a peak of $10^{15}$ FLOP/s each at 40% model-FLOPs utilisation (MFU), the throughput is $1024\cdot10^{15}\cdot0.4 = 4.1\cdot10^{17}$ FLOP/s, so the run takes $8.4\cdot10^{22}/4.1\cdot10^{17} \approx 2.05\cdot10^5$ s $\approx 2.4$ days.
'''),
    ex(r'''
def estimate_train_flops(n_params, n_tokens, n_layers=0, d_model=0, seq_len=0):
    """Training FLOPs = 6 * n_params * n_tokens + 12 * n_layers * d_model * seq_len * n_tokens
    (the second term is attention scores; it vanishes with the default zeros)."""
    # TODO
    raise NotImplementedError


def estimate_train_days(total_flops, n_devices, peak_flops_per_device, mfu):
    """Wall-clock days = total_flops / (n_devices * peak_flops_per_device * mfu) / 86400."""
    # TODO
    raise NotImplementedError
''', r'''
def estimate_train_flops(n_params, n_tokens, n_layers=0, d_model=0, seq_len=0):
    """Training FLOPs = 6 * n_params * n_tokens + 12 * n_layers * d_model * seq_len * n_tokens
    (the second term is attention scores; it vanishes with the default zeros)."""
    return 6 * n_params * n_tokens + 12 * n_layers * d_model * seq_len * n_tokens


def estimate_train_days(total_flops, n_devices, peak_flops_per_device, mfu):
    """Wall-clock days = total_flops / (n_devices * peak_flops_per_device * mfu) / 86400."""
    return total_flops / (n_devices * peak_flops_per_device * mfu) / 86400.0
'''),
    code(r'''
# tests: FLOPs estimates
assert_close(estimate_train_flops(7e9, 2e12), 8.4e22)
assert_close(estimate_train_days(8.4e22, 1024, 1e15, 0.4), 8.4e22 / 4.096e17 / 86400)
assert_close(estimate_train_flops(100, 10, n_layers=2, d_model=4, seq_len=8), 6000 + 7680)

# empirical check with PyTorch's FLOP counter on our GPT (forward + backward of one batch)
from torch.utils.flop_counter import FlopCounterMode
Bc, Tc = 8, 16
fm = GPT(V, Tc, 64, 4, 2)
xc = torch.randint(0, V, (Bc, Tc))
with FlopCounterMode(display=False) as fc:
    lm_loss(fm(xc)[0], xc).backward()
measured = fc.get_total_flops()
n_matmul = sum(p.numel() for n, p in fm.named_parameters() if p.dim() == 2 and "pos_emb" not in n)  # tok_emb == head
predicted = estimate_train_flops(n_matmul, Bc * Tc, n_layers=2, d_model=64, seq_len=Tc)
print(f"measured {measured:.3e} FLOPs vs 6NT + 12LTD·tokens = {predicted:.3e} (ratio {measured / predicted:.3f})")
assert 0.85 < measured / predicted < 1.15
print("✅ estimate_train_flops / estimate_train_days")
'''),
    md(r'''
### 7.2 Mixed precision (concept)
| format | exponent bits | mantissa bits | max | notes |
|---|---|---|---|---|
| fp32 | 8 | 23 | $3.4\cdot10^{38}$ | reference |
| fp16 | 5 | 10 | $6.5\cdot10^{4}$ | small range: gradients underflow → needs **loss scaling** |
| bf16 | 8 | 7 | $3.4\cdot10^{38}$ | fp32's range, coarse precision: no loss scaling needed |

- **What runs in low precision**: matmuls and attention (most of the FLOPs, and tensor cores are 2–16× faster in bf16/fp16). **What stays in fp32**: softmax/LayerNorm reductions, the loss, the optimiser state, and a **master copy of the weights** — an update $\eta\,\Delta$ smaller than $2^{-8}|\theta|$ is rounded away in bf16 (7 mantissa bits ⇒ relative spacing $2^{-7}$ to $2^{-8}$), so accumulating updates directly in bf16 stalls training.
- **Loss scaling (fp16)**: multiply the loss by $S$ (e.g. $2^{16}$) so small gradients are representable, unscale before the optimiser step, and skip steps with `inf`/`NaN` gradients while lowering $S$ (dynamic scaling).
- **Memory per parameter for mixed-precision Adam**: bf16 weights (2) + bf16 grads (2) + fp32 master weights (4) + Adam $m$ and $v$ (4 + 4) $= 16$ bytes. A 7B model needs $\approx 112$ GB *before* activations — why sharding (ZeRO/FSDP) exists.
In PyTorch: `with torch.autocast(device_type, dtype=torch.bfloat16): loss = ...` (shown below on CPU).

### 7.3 Activation checkpointing
Backward needs the activations of the forward pass. Storing them costs memory $\propto L\cdot B\cdot T\cdot D$ (times a constant of roughly 10–30 tensors per block). **Checkpointing** a block stores only its **input** and recomputes the block's internals during backward.
- *Memory*: per block, from $\sim c\,BTD$ to $BTD$ (plus one block's internals at a time during backward).
- *Compute*: forward $2N$ + recomputed forward $2N$ + backward $4N$ $= 8N$ per token instead of $6N$: **+33%** compute, i.e. a factor $4/3$.
- *Correctness*: recomputation must be deterministic (same dropout masks — PyTorch saves and restores the RNG state), and the result is bit-for-bit the same computation, so gradients match.
'''),
    code(r'''
# mixed precision demo (CPU bf16 autocast): loss changes only slightly
xb, yb = make_batch(val_examples[:64], NL_ID)
with torch.no_grad():
    l32 = float(lm_loss(model(xb)[0], yb))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        l16 = float(lm_loss(model(xb)[0].float(), yb))
print(f"fp32 loss {l32:.4f} | bf16 autocast loss {l16:.4f}")
assert abs(l16 - l32) < 0.05 + 0.1 * l32
'''),
    ex(r'''
def forward_checkpointed(model, idx):
    """Same logits as model(idx)[0] (no cache, default positions), but every block runs under
    torch.utils.checkpoint.checkpoint(..., use_reentrant=False) so its internal activations are recomputed
    in backward. Uses the public submodules of GPT (tok_emb, pos_emb, blocks, ln_f, lm_head)."""
    # TODO
    raise NotImplementedError
''', r'''
def forward_checkpointed(model, idx):
    """Same logits as model(idx)[0] (no cache, default positions), but every block runs under
    torch.utils.checkpoint.checkpoint(..., use_reentrant=False) so its internal activations are recomputed
    in backward. Uses the public submodules of GPT (tok_emb, pos_emb, blocks, ln_f, lm_head)."""
    T = idx.shape[1]
    x = model.tok_emb(idx) + model.pos_emb(torch.arange(T, device=idx.device))
    for blk in model.blocks:
        x = checkpoint(lambda h, blk=blk: blk(h)[0], x, use_reentrant=False)
    return model.lm_head(model.ln_f(x))
'''),
    code(r'''
# tests: activation checkpointing gives the same logits and the same gradients
torch.manual_seed(9)
cm = GPT(V, 16, 32, 2, 2).double()
xc, yc = make_batch(train_examples[:8], NL_ID)
lm_loss(cm(xc)[0], yc).backward()
g_ref = {n: p.grad.clone() for n, p in cm.named_parameters()}
cm.zero_grad()
logits_ck = forward_checkpointed(cm, xc)
assert_close(logits_ck, cm(xc)[0])
lm_loss(logits_ck, yc).backward()
for n, p in cm.named_parameters():
    assert_close(p.grad, g_ref[n], msg=n)
print("✅ forward_checkpointed")
'''),

    # ================================================================== wrap-up
    md(r'''
## 8. Summary

### ⚠️ Common pitfalls (whole chapter)
1. Targets not shifted by one, or shifted twice. (Loss falls fast and the model generates garbage.)
2. Loss averaged over padding, or prompt tokens included in the loss for a prompt/answer task.
3. Non-causal attention (loss drops below what is achievable; generation is garbage) — caught by the perturbation test.
4. Initial loss far from $\ln V$ — initialisation or a scale bug.
5. Weight decay on LayerNorm gains and biases; LR set in only one param group; clipping in the wrong place.
6. No `model.eval()` / `torch.no_grad()` at evaluation, and not restoring train mode.
7. KV cache with wrong position ids; recomputation and the cache disagree.
8. Left padding without a mask, without position ids, or with NaNs from fully-masked rows.

### 🗣️ How to say it in the interview (the whole round in five sentences)
"I'll start with deterministic synthetic data and a character tokenizer, and check the round trip. The model is a pre-norm GPT with tied embeddings and GPT-2 initialisation; I check causality, that the initial loss is about ln V, and that it can overfit one batch before I train for real. Training uses AdamW with decay on the matrices only, warmup plus cosine, and global-norm clipping, and I report exact-match accuracy on held-out inputs rather than just the loss. For fast generation I cache keys and values, which is exact because attention is causal, and verify it against full recomputation. For batches of different lengths I left-pad, mask the pads and use position ids that count only real tokens, and I verify against one-at-a-time generation."

### The staged interview, recapped
- **Interviewer:** "Implement the forward." → embeddings, causal attention, blocks, tied head; tests: shapes, causality, $\ln V$.
- **Follow-up 1:** "Now train it." → loss with `ignore_index`, overfit one batch, AdamW groups, schedule, clipping, evaluation; held-out accuracy.
- **Follow-up 2:** "Now generate fast." → KV cache, exactness argument, equality test, complexity.
- **Follow-up 3:** "Now batch prompts of different lengths." → left padding, mask, position ids, equality test.
'''),
    md(r'''
## Interview follow-up Q&A

**Q1. Your initial loss is 9.5 with V = 12. What is wrong?**
<details><summary>Answer</summary>
Expected is $\ln 12 \approx 2.48$. A much larger value means the initial logits are large: by §3.2 the loss is $\approx \ln V + \sigma^2/2$ with $\sigma^2 = s^2 D$ for head-weight std $s$; $9.5 - 2.5 = 7$ means $\sigma^2 \approx 14$, e.g. a head initialised with std $\approx 0.5$ for $D=64$ (default `nn.Linear` init is $U(\pm 1/\sqrt{D})$, std $\approx 0.07$, so look for a custom init, a missing final LayerNorm, or logits multiplied by something). The model starts confidently wrong and wastes the first steps unlearning it.
</details>

**Q2. Why pre-norm instead of post-norm?**
<details><summary>Answer</summary>
In pre-norm, $h_{l+1} = h_l + f(\mathrm{LN}(h_l))$, so $\partial h_L/\partial h_0 = I + \sum(\dots)$: an identity path carries gradients to every layer, and deep stacks train without careful warmup. Post-norm, $h_{l+1} = \mathrm{LN}(h_l + f(h_l))$, puts a normalisation Jacobian on the main path at every layer; gradients to early layers can vanish or explode with depth, which is why the original Transformer needed warmup and is hard to train beyond a few dozen layers. The cost of pre-norm is the extra final LayerNorm and a residual stream whose scale grows with depth (mitigated by the scaled init).
</details>

**Q3. Does weight tying change the gradient of the embedding?**
<details><summary>Answer</summary>
Yes: the shared matrix $E$ receives the sum of two gradients, one from the input lookup (only rows of tokens present in the batch) and one from the output projection (every row, since every logit depends on its row of $E$). Autograd accumulates both automatically because it is one Parameter. With a copy instead of sharing, the two matrices would diverge after the first step.
</details>

**Q4. Why is the KV cache exact, and when is it not?**
<details><summary>Answer</summary>
Exact because of causality (§5.3): keys and values of earlier positions depend only on earlier tokens, so appending a token cannot change them. It is *not* exact if anything non-causal touches the prefix: bidirectional attention, batch-norm over the sequence, a sliding window implemented by re-prefilling with shifted absolute positions, or a model whose position encoding of old tokens changes when the sequence grows. Numerically, cached and recomputed results differ only by floating-point summation order (~1e-6 in fp32), which can flip an argmax only at exact near-ties.
</details>

**Q5. How much memory does the KV cache of your model use, and how does it scale?**
<details><summary>Answer</summary>
$2$ (K and V) $\times L \times B \times T \times D$ numbers $\times$ bytes per number. For our model ($L=2$, $D=64$) and one sequence of 16 tokens in fp32: $2\cdot2\cdot16\cdot64\cdot4 = 16$ KiB. It is linear in batch size and in context length; for large models it dominates serving memory, which motivates GQA/MQA (fewer KV heads), quantised caches and paged allocation (Chapter 15).
</details>

**Q6. Why apply weight decay to embeddings but not to LayerNorm gains?**
<details><summary>Answer</summary>
The embedding is a 2-D matrix used like a matmul weight (and, when tied, it *is* the output projection), so the "small weights" prior regularises the scale of logits. A LayerNorm gain multiplies a normalised activation; its natural value is 1, and decaying it toward 0 shrinks the signal that the normalisation just standardised. Some recipes also exempt embeddings; the "dim ≥ 2" rule is the common default.
</details>

**Q7. The validation loss is low but generation is bad. What do you check?**
<details><summary>Answer</summary>
(1) That the validation loss is measured on the same positions you care about (here: answer tokens only). (2) Teacher forcing vs free running: compute teacher-forced exact match; if it is high but greedy decoding fails, the generation code is wrong (positions, cache, stopping), since §4.7 shows the two must agree. (3) Prompt format mismatch between training and generation (missing BOS, wrong separator). (4) Sampling settings: temperature too high. (5) Train/eval mode.
</details>

**Q8. How would you scale this run to a real dataset on many GPUs?**
<details><summary>Answer</summary>
Use the 6·N·D rule to budget compute and choose $N$ and $D_{\text{tok}}$ (compute-optimal training uses roughly 20 tokens per parameter). Use bf16 autocast with fp32 master weights; data parallelism with gradient all-reduce (DDP), sharding the 16 bytes/parameter of optimiser state with ZeRO/FSDP when memory is tight; activation checkpointing to trade 33% compute for memory; gradient accumulation to reach the target batch size; FlashAttention-style kernels; and periodic checkpoints plus loss-spike monitoring.
</details>

**Q9. With left padding, why not just let pad tokens attend to themselves to avoid NaN?**
<details><summary>Answer</summary>
That also works: allowing the diagonal for pad queries makes every row non-empty, and pad outputs are never read by real positions because pad *keys* stay masked. What must never happen is a real query attending to a pad key. Either convention (self-attention for pads, or zeroing fully-masked rows) is fine; the bug is producing NaN, because NaN values in a masked position still propagate through $0\cdot\text{NaN}$ in a matmul.
</details>

**Q10. What changes if you use RoPE instead of learned absolute positions?**
<details><summary>Answer</summary>
Positions enter by rotating $q$ and $k$, so you rotate each new key by its position before caching it, and the query by its own position; attention scores then depend on relative offsets only. With left padding you still need per-row position ids (rotation angles) counting only real tokens, although for a purely relative scheme a constant shift per row cancels in $q\cdot k$, so column-index positions would also give correct scores. There is no position table to overflow, but quality beyond the training length still degrades without extensions such as position interpolation (Chapter 10).
</details>
'''),
    code(r'''
torch.set_num_threads(_THREADS_BEFORE)       # restore the thread setting changed at the top of the chapter
print("chapter complete; threads restored to", torch.get_num_threads())
'''),
]
