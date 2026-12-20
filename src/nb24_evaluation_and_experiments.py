from build import md, code, ex

CELLS = [
    md(r'''
# 24 · Evaluation & Experiment Code

Most of the code an ML researcher writes is not the model. It is the code that decides **whether the model is better**: metrics, masks, aggregation, confidence intervals, significance tests, calibration, rating systems, and data hygiene. A frequently reported interview question type is simply *"implement this metric correctly"*. The formula is usually one line; the grading is on the edge cases, the masking, the aggregation, and whether you know the statistics well enough to say if a difference is real.

| § | Topic | Typical opener | Key points tested |
|---|---|---|---|
| 1 | pass@k | "We sample n completions per problem. Report pass@k." | unbiased estimator, stable product form, $n-c<k$, why the plug-in is biased |
| 2 | Perplexity & bits-per-byte | "Compute perplexity of this model on a batch." | shift by one, prompt + padding masks, token-weighted vs sequence mean, tokenizer-free BPB |
| 3 | Uncertainty | "Is 71.2 vs 70.4 a real improvement?" | percentile bootstrap, **paired** bootstrap, McNemar / exact sign test |
| 4 | Calibration | "Is the model over-confident? Fix it." | ECE (equal-width / equal-mass), reliability diagram, temperature scaling |
| 5 | Pairwise preferences | "Rank these models from head-to-head votes." | win rate with ties, Bradley–Terry (MM), Elo, order dependence |
| 6 | Agreement | "How much do the two annotators agree?" | Cohen's kappa |
| 7 | Data hygiene | "Is the benchmark in the training set?" | normalisation, hash dedup, n-gram contamination |
| 8 | Multiple seeds | "Your new method is +0.3. Convince me." | mean ± std, standard error, t-interval |
| 9 | Staged interview | "pass@k → with CIs → compare two models fairly" | putting it all together |

**Learning goals**
- Implement the standard evaluation metrics so that they are *correct on edge cases*: empty masks, ties, tiny or huge counts, variable-length sequences, Unicode text.
- Know which **unit to resample** (items/problems, not tokens or samples) and why two models evaluated on the same items must be compared with a **paired** method.
- Fit and evaluate calibration (ECE, temperature scaling) and rating models (Bradley–Terry, Elo), and check them on simulated data where the truth is known.
- Explain every choice out loud (🗣️ blocks): what is averaged over what, and what would bias the number.

**Estimated time**: 3–4 hours (22 exercises; sections are independent except §9, which reuses §1 and §3).

All randomness in this chapter is passed in explicitly (`rng=np.random.Generator`, `torch.Generator`), so every result is reproducible and the tests never depend on how many random numbers your code draws.
'''),
    code(r'''
import math
import hashlib
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np
import scipy
from scipy import optimize, special, stats
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(0)
torch.manual_seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
print("torch", torch.__version__, "| numpy", np.__version__, "| scipy", scipy.__version__)


def raises(fn, *args, exc=ValueError, **kwargs):
    """True if fn(*args, **kwargs) raises exc (used by the tests below)."""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False
'''),

    # ------------------------------------------------------------------ 1. PASS@K
    md(r'''
## 1 · pass@k: unbiased and numerically stable

**Interviewer:** *"For every problem we sample n = 200 programs and run the unit tests. Report pass@1, pass@10 and pass@100."*

**Follow-ups**: Why not just generate k samples per problem? Why is $1-(1-c/n)^k$ wrong, and in which direction? What happens when $n=2000$? What if fewer than k samples failed?

### Notation and assumptions
- A benchmark has problems $j=1..P$. For problem $j$ the model's samples are **i.i.d.** given the problem, each correct with an unknown probability $p_j$ (fixed prompt, fixed decoding settings).
- The quantity we want is $\text{pass@}k = \frac1P\sum_j \pi_k(p_j)$ with $\pi_k(p) = 1-(1-p)^k$: the probability that at least one of $k$ independent samples is correct.
- For each problem we draw $n \ge k$ samples and observe $c$ correct ones, so $c \sim \text{Binomial}(n, p)$.

### The estimator and why it is unbiased
$$\hat\pi_k(n,c) = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}, \qquad \text{with } \binom{n-c}{k}=0 \text{ when } n-c<k.$$

**Claim.** $\mathbb E\big[\hat\pi_k(n,c)\big] = 1-(1-p)^k$ for every $p$.

**Proof.**
1. Fix the $n$ observed samples and choose a subset $S$ of size $k$ uniformly at random among the $\binom nk$ subsets. Exactly $\binom{n-c}{k}$ of them contain only incorrect samples, so $P(\text{all of } S \text{ wrong} \mid \text{samples}) = \binom{n-c}{k}/\binom nk$.
2. Take the expectation over the samples: $\mathbb E\big[\binom{n-c}{k}/\binom nk\big] = P(\text{all of } S \text{ wrong})$, now over both the samples and the choice of $S$.
3. The samples are i.i.d. and $S$ is chosen independently of their values, so the $k$ samples in $S$ are themselves $k$ i.i.d. draws, each wrong with probability $1-p$. Hence $P(\text{all of } S\text{ wrong}) = (1-p)^k$.
4. Therefore $\mathbb E[\hat\pi_k] = 1-(1-p)^k = \pi_k(p)$. By linearity, the benchmark average $\frac1P\sum_j \hat\pi_k(n_j,c_j)$ is unbiased for pass@k. ∎

Using all $\binom nk$ subsets instead of one batch of $k$ samples is also what makes the estimator low-variance: it averages over every way of picking $k$ of the $n$ samples.

### Why the plug-in estimator is biased low
The plug-in estimator is $\tilde\pi_k = \pi_k(\hat p)$ with $\hat p = c/n$.
1. $\hat p$ is unbiased: $\mathbb E\hat p = p$.
2. $\pi_k''(p) = -k(k-1)(1-p)^{k-2} \le 0$, so $\pi_k$ is **concave** on $[0,1]$ (strictly for $k\ge2$, $p<1$).
3. Jensen's inequality for a concave function: $\mathbb E[\pi_k(\hat p)] \le \pi_k(\mathbb E\hat p) = \pi_k(p)$, with equality only if $k=1$ or $\hat p$ is deterministic ($p\in\{0,1\}$).

So the plug-in **underestimates** pass@k; the gap grows with $k/n$.

**Worked example** ($n=k=2$, $p=\tfrac12$, so the truth is $1-\tfrac14 = 0.75$). $c\in\{0,1,2\}$ with probabilities $\tfrac14,\tfrac12,\tfrac14$.

| $c$ | prob | unbiased $1-\binom{2-c}{2}/\binom22$ | plug-in $1-(1-c/2)^2$ |
|---|---|---|---|
| 0 | 1/4 | 0 | 0 |
| 1 | 1/2 | 1 | 0.75 |
| 2 | 1/4 | 1 | 1 |
| **mean** | | **0.75** ✓ | **0.625** (biased low) |

### A numerically stable form
$\binom{2000}{1000}\approx 10^{600}$ overflows float64, and `inf/inf` is `nan`. Cancel the factorials before computing anything (assume $n-c\ge k$):
1. $\dfrac{\binom{n-c}{k}}{\binom nk} = \dfrac{(n-c)!}{k!\,(n-c-k)!}\cdot\dfrac{k!\,(n-k)!}{n!} = \dfrac{(n-c)!}{n!}\cdot\dfrac{(n-k)!}{(n-c-k)!}.$
2. $\dfrac{(n-c)!}{n!} = \prod_{i=n-c+1}^{n}\dfrac1i$ and $\dfrac{(n-k)!}{(n-c-k)!} = \prod_{i=n-c+1}^{n}(i-k)$ (both products have exactly $c$ factors).
3. Combining factor by factor: $\dfrac{\binom{n-c}{k}}{\binom nk} = \prod_{i=n-c+1}^{n}\dfrac{i-k}{i} = \prod_{i=n-c+1}^{n}\Big(1-\dfrac{k}{i}\Big).$

Each factor lies in $[0,1)$ (because $i \ge n-c+1 > k$), so the running product only shrinks: no overflow, at most underflow to 0, which is the correct limit. Cost: $O(c)$ multiplications. If $n-c<k$ the answer is exactly 1 (no all-wrong subset exists) and should be returned before the loop.

🗣️ **How to say it in the interview**
> "I draw n samples per problem, count c correct, and estimate pass@k as one minus the probability that a random k-subset is all wrong, which is C(n−c,k)/C(n,k). It's unbiased because a random k-subset of i.i.d. samples is itself k i.i.d. samples. I compute the ratio as a product of c factors 1−k/i, so it never overflows, and if fewer than k samples are wrong the answer is exactly 1. The naive 1−(1−c/n)^k is a concave function of an unbiased estimate, so by Jensen it's biased low."
'''),
    code(r'''
# worked example: the binomials overflow long before the ratio becomes interesting
n, c, k = 2000, 37, 100
print("scipy.special.comb(2000, 1000) =", special.comb(2000, 1000))        # inf in float64
print("ratio via float comb:", special.comb(n - c, k) / special.comb(n, k))  # fine here, but ...
with np.errstate(invalid="ignore"):
    print("ratio via float comb, k=1000:", special.comb(n - c, 1000) / special.comb(n, 1000))  # inf/inf = nan
exact = Fraction(math.comb(n - c, k), math.comb(n, k))                       # exact rational, slow for big n
prod = np.prod(1.0 - k / np.arange(n - c + 1, n + 1))
print(f"exact ratio = {float(exact):.12g} | product form = {prod:.12g}")
'''),
    ex(r'''
def pass_at_k(n, c, k):
    """Unbiased pass@k for ONE problem from n samples of which c are correct.

    pass@k = 1 - C(n-c, k) / C(n, k)        (probability that a random size-k subset
                                              of the n samples contains a correct one)
    Requirements: integers with 0 <= c <= n and 1 <= k <= n; otherwise raise ValueError.
    If n - c < k, every size-k subset contains a correct sample: return 1.0.
    Must stay accurate and finite for n in the thousands (do not form huge binomials
    in floating point). Returns a float in [0, 1]."""
    # TODO
    raise NotImplementedError
''', r'''
def pass_at_k(n, c, k):
    """Unbiased pass@k for one problem (see stub docstring)."""
    if not (0 <= c <= n) or not (1 <= k <= n):
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    ratio = 1.0
    for i in range(n - c + 1, n + 1):      # C(n-c,k)/C(n,k) = prod_{i=n-c+1}^{n} (1 - k/i)
        ratio *= 1.0 - k / i
    return 1.0 - ratio
'''),
    code(r'''
# tests: exact rational reference on a full small grid, large n, edge cases, invalid input
def _pass_exact(n, c, k):
    if n - c < k:
        return 1.0
    return float(1 - Fraction(math.comb(n - c, k), math.comb(n, k)))

for n in range(1, 13):
    for c in range(n + 1):
        for k in range(1, n + 1):
            assert_close(pass_at_k(n, c, k), _pass_exact(n, c, k), atol=1e-12)
assert_close(pass_at_k(10, 3, 1), 0.3)                    # pass@1 is just c/n
assert_close(pass_at_k(10, 0, 5), 0.0)
assert_close(pass_at_k(10, 10, 5), 1.0)
assert_close(pass_at_k(10, 6, 5), 1.0)                    # only 4 failures < k = 5
for n, c, k in [(2000, 37, 100), (2000, 1, 1000), (5000, 2500, 2500), (200, 3, 100)]:
    v = pass_at_k(n, c, k)
    assert math.isfinite(v) and 0.0 <= v <= 1.0, (n, c, k, v)
    assert_close(v, _pass_exact(n, c, k), rtol=1e-9, atol=1e-12)
for bad in [(5, 6, 1), (5, 2, 0), (5, 2, 6), (5, -1, 1)]:
    assert raises(pass_at_k, *bad), f"pass_at_k{bad} should raise ValueError"
print("✅ pass_at_k")
'''),
    ex(r'''
def mean_pass_at_k(n, c, k):
    """Benchmark-level pass@k = mean over problems of pass_at_k(n_i, c_i, k).

    n: an int (same number of samples for every problem) or a 1-D sequence/array with
       one sample count per problem.  c: 1-D sequence/array of correct counts.
    Raise ValueError if any problem has n_i < k (pass@k is not estimable there) or if
    there are no problems. Returns a float."""
    # TODO
    raise NotImplementedError
''', r'''
def mean_pass_at_k(n, c, k):
    """Mean of per-problem unbiased pass@k (see stub docstring)."""
    c = np.asarray(c, dtype=int).reshape(-1)
    n = np.broadcast_to(np.asarray(n, dtype=int), c.shape)
    if c.size == 0:
        raise ValueError("no problems")
    return float(np.mean([pass_at_k(int(ni), int(ci), k) for ni, ci in zip(n, c)]))
'''),
    code(r'''
# tests
assert_close(mean_pass_at_k(10, [0, 5, 10], 1), (0 + 0.5 + 1) / 3)
assert_close(mean_pass_at_k([10, 20, 5], [1, 4, 0], 3),
             np.mean([_pass_exact(10, 1, 3), _pass_exact(20, 4, 3), 0.0]))
assert_close(mean_pass_at_k(np.array([50] * 4), np.array([0, 1, 2, 50]), 10),
             np.mean([_pass_exact(50, c, 10) for c in [0, 1, 2, 50]]))
assert raises(mean_pass_at_k, [10, 4], [1, 1], 5)      # second problem has only 4 samples
assert raises(mean_pass_at_k, 10, [], 1)
print("✅ mean_pass_at_k")
'''),
    code(r'''
# worked example: the plug-in estimator is biased low; the unbiased one is not
rng = np.random.default_rng(0)
P = rng.beta(0.3, 1.5, size=4000)                  # per-problem true solve rates (many hard problems)
n, k = 20, 10
truth = np.mean(1 - (1 - P) ** k)
C = rng.binomial(n, P)                             # what we observe
unbiased = mean_pass_at_k(n, C, k)
plugin = np.mean(1 - (1 - C / n) ** k)
print(f"true pass@{k} = {truth:.4f} | unbiased = {unbiased:.4f} | plug-in = {plugin:.4f}  (biased low)")
'''),
    md(r'''
### ⚠️ Common pitfalls
- Using the plug-in $1-(1-c/n)^k$: biased low, and the bias grows with $k/n$.
- Forming $\binom{n}{k}$ in floating point (`scipy.special.comb`, `math.factorial` then `float`): `inf/inf = nan` for large n.
- Forgetting $n-c<k \Rightarrow 1$ (the product form handles it only if you stop at a zero factor; guard it explicitly).
- Reporting pass@k with $k > n$, or mixing problems with different n without saying so.
- Choosing which samples to count *after* looking at them (e.g. "best of n by the test results") and calling that pass@1.
'''),

    # ------------------------------------------------------------------ 2. PERPLEXITY
    md(r'''
## 2 · Perplexity and bits-per-byte with masks

**Interviewer:** *"Here are the logits of a causal LM on a padded batch of prompt + completion pairs. Compute the perplexity of the completions."*

### Notation
- Batch of $B$ rows, padded length $T$, token ids $x_{b,0..T-1}$. `logits[b, t]` is the model's prediction of $x_{b,t+1}$ given $x_{b,0..t}$.
- Target log-probs, for $t = 0..T-2$: $\ell_{b,t} = \log\operatorname{softmax}(\text{logits}_{b,t})[x_{b,t+1}]$.
- Scoring mask $m_{b,t}\in\{0,1\}$: 1 iff the **target** token $t+1$ is a real token (attention mask 1) **and** belongs to the completion ($t+1 \ge$ prompt length). Both conditions refer to position $t+1$, so both masks are shifted by one along with the targets.
- Per-row totals: $\text{NLL}_b = \sum_t m_{b,t}(-\ell_{b,t})$ and $n_b = \sum_t m_{b,t}$.

### Definitions
Perplexity is the exponentiated average NLL, i.e. the **geometric mean of the inverse probabilities** of the scored tokens: $\exp\big(\frac1n\sum -\log q_i\big) = \big(\prod_i q_i^{-1}\big)^{1/n}$. A uniform model over $V$ tokens has perplexity exactly $V$. Two averages are both called "perplexity":

$$\text{PPL}_\text{token} = \exp\Big(\frac{\sum_b \text{NLL}_b}{\sum_b n_b}\Big), \qquad \text{PPL}_\text{seq} = \exp\Big(\frac{1}{|\mathcal B|}\sum_{b\in\mathcal B}\frac{\text{NLL}_b}{n_b}\Big),\quad \mathcal B=\{b: n_b>0\}.$$

**How they relate.** Write $\bar\ell_b = \text{NLL}_b/n_b$ (mean NLL of row $b$). Then $\log\text{PPL}_\text{token} = \sum_b w_b\,\bar\ell_b$ with weights $w_b = n_b/\sum_{b'} n_{b'}$, while $\log\text{PPL}_\text{seq}$ uses equal weights $1/|\mathcal B|$. They coincide when all $n_b$ are equal or all $\bar\ell_b$ are equal; otherwise they differ, and the sign of the difference depends on whether long rows are easier or harder. Token-weighted is the corpus perplexity language-modelling papers report; it also aggregates correctly across batches: accumulate $\sum\text{NLL}$ and $\sum n$ and exponentiate **once** at the end.

**Worked example.** Row 1: 4 tokens at $q=0.5$ ($\bar\ell=\ln2$); row 2: 1 token at $q=0.1$ ($\bar\ell=\ln10$). Token-weighted: $\exp\big((4\ln2+\ln10)/5\big)=160^{1/5}\approx2.76$. Sequence mean: $\exp\big((\ln2+\ln10)/2\big)=\sqrt{20}\approx4.47$.

### Bits per byte
Per-token perplexity depends on the tokenizer: a tokenizer that produces fewer, longer tokens has a higher per-token NLL for the same text. The **total** NLL of a text, $-\log P_\text{model}(\text{text})$, does not depend on how we count tokens, so normalise it by a tokenizer-independent length, the number of UTF-8 bytes:

$$\text{BPB} = \frac{\sum \text{NLL}_\text{nats}}{\ln 2\cdot\sum\text{bytes}} = \frac{\text{tokens}}{\text{bytes}}\cdot\frac{\text{nats per token}}{\ln 2}.$$

The factor $1/\ln 2$ converts nats to bits. Count bytes with `len(s.encode("utf-8"))`: "é" is 1 character but 2 bytes, "日" is 3 bytes.

🗣️ **How to say it in the interview**
> "First I shift: logits at position t score the token at t+1, so the mask has to be built on the target positions, which means both the padding mask and the prompt mask are shifted by one. Then I sum the negative log-probs over scored tokens and divide by the number of scored tokens, not by the batch size or the padded length. If we compare models with different tokenizers I'd report bits per byte instead, since the per-token number depends on how many tokens the text was split into."
'''),
    ex(r'''
def target_logprobs(logits, input_ids, attention_mask, prompt_lens):
    """Log-probs of the next tokens of a causal LM, with the scoring mask.

    logits: (B, T, V) float tensor; logits[b, t] is the prediction for input_ids[b, t+1].
    input_ids: (B, T) long. attention_mask: (B, T) of 0/1 or bool, 1 = real token
    (right padding). prompt_lens: (B,) long; the first prompt_lens[b] tokens of row b
    are the prompt and must NOT be scored (prompt_lens[b] may exceed the real length).
    Returns (logp, mask), both of shape (B, T-1):
        logp[b, t] = log_softmax(logits[b, t])[input_ids[b, t+1]]
        mask[b, t] = True iff attention_mask[b, t+1] == 1 and t + 1 >= prompt_lens[b]
    mask may be bool or 0/1; logp at positions where mask is False may hold any value."""
    # TODO
    raise NotImplementedError
''', r'''
def target_logprobs(logits, input_ids, attention_mask, prompt_lens):
    """Next-token log-probs and scoring mask (see stub docstring)."""
    logp_all = torch.log_softmax(logits[:, :-1].float(), dim=-1)            # (B, T-1, V)
    targets = input_ids[:, 1:]                                              # (B, T-1)
    logp = logp_all.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    T = input_ids.shape[1]
    pos = torch.arange(1, T, device=input_ids.device)                       # target positions
    mask = attention_mask[:, 1:].bool() & (pos[None, :] >= prompt_lens[:, None])
    return logp, mask
'''),
    code(r'''
# tests: compare with a slow per-position reference
g = torch.Generator().manual_seed(0)
B, T, V = 3, 7, 11
logits = torch.randn(B, T, V, generator=g) * 3
ids = torch.randint(V, (B, T), generator=g)
lengths = torch.tensor([7, 5, 3])
attn = (torch.arange(T)[None, :] < lengths[:, None]).long()
prompt_lens = torch.tensor([2, 1, 4])                     # row 2: prompt longer than the sequence
lp_full = torch.log_softmax(logits.double(), -1)
ref_lp = torch.zeros(B, T - 1, dtype=torch.float64)
ref_mask = torch.zeros(B, T - 1, dtype=torch.bool)
for b in range(B):
    for t in range(T - 1):
        ref_lp[b, t] = lp_full[b, t, ids[b, t + 1]]
        ref_mask[b, t] = bool(attn[b, t + 1]) and (t + 1 >= int(prompt_lens[b]))
logp, mask = target_logprobs(logits, ids, attn, prompt_lens)
assert_shape(logp, (B, T - 1)); assert_shape(mask, (B, T - 1))
assert same_values(torch.as_tensor(mask).bool(), ref_mask), f"mask wrong:\n{mask}\nexpected\n{ref_mask}"
assert_close(torch.as_tensor(logp)[ref_mask], ref_lp[ref_mask])
assert int(ref_mask[2].sum()) == 0                        # nothing scored in row 2
# bool attention mask works too
logp2, mask2 = target_logprobs(logits, ids, attn.bool(), prompt_lens)
assert same_values(torch.as_tensor(mask2).bool(), ref_mask)
print("✅ target_logprobs")
'''),
    ex(r'''
def perplexity(logp, mask, reduction="token"):
    """Perplexity from target log-probs (natural log) and a scoring mask, both (B, L).

    reduction="token":    exp( sum(-logp * mask) / sum(mask) )      (corpus perplexity)
    reduction="sequence": exp( mean over rows with >= 1 scored token of
                               [ sum_t(-logp[b, t] * mask[b, t]) / sum_t(mask[b, t]) ] )
    Values of logp where mask is 0 must be ignored (they may be arbitrary finite numbers).
    Raise ValueError if no position is scored, or for an unknown reduction. Returns a float."""
    # TODO
    raise NotImplementedError
''', r'''
def perplexity(logp, mask, reduction="token"):
    """Token-weighted or sequence-mean perplexity (see stub docstring)."""
    logp = torch.as_tensor(logp, dtype=torch.float64)
    m = torch.as_tensor(mask).to(torch.float64)
    nll = torch.where(m > 0, -logp, torch.zeros_like(logp))
    if m.sum() == 0:
        raise ValueError("no scored tokens")
    if reduction == "token":
        return float(torch.exp(nll.sum() / m.sum()))
    if reduction == "sequence":
        cnt = m.sum(dim=1)
        keep = cnt > 0
        return float(torch.exp((nll.sum(dim=1)[keep] / cnt[keep]).mean()))
    raise ValueError(f"unknown reduction {reduction!r}")
'''),
    code(r'''
# tests: a long easy sequence (p = 0.5 per token) and a short hard one (p = 0.1)
lp = torch.tensor([[math.log(0.5)] * 4, [math.log(0.1), -1e4, -1e4, -1e4]])
m = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]])
assert_close(perplexity(lp, m, "token"), 160 ** (1 / 5), rtol=1e-5)          # (2^4 * 10)^(1/5)
assert_close(perplexity(lp, m, "sequence"), math.sqrt(2 * 10), rtol=1e-5)    # geometric mean of 2 and 10
assert_close(perplexity(lp, m), 160 ** (1 / 5), rtol=1e-5)                   # default is token-weighted
# a row with no scored tokens is skipped by "sequence" and contributes nothing to "token"
lp3 = torch.cat([lp, torch.full((1, 4), -7.0)]); m3 = torch.cat([m, torch.zeros(1, 4, dtype=torch.long)])
assert_close(perplexity(lp3, m3, "sequence"), math.sqrt(20), rtol=1e-5)
assert_close(perplexity(lp3, m3.bool(), "token"), 160 ** (1 / 5), rtol=1e-5)
# uniform model over V tokens has perplexity V
V = 37
assert_close(perplexity(torch.full((2, 5), -math.log(V)), torch.ones(2, 5)), float(V), rtol=1e-5)
# with target_logprobs from above
p_tok = perplexity(logp, mask, "token")
ref = math.exp(float(-(ref_lp[ref_mask]).mean()))
assert_close(p_tok, ref, rtol=1e-5)
assert raises(perplexity, lp, torch.zeros(2, 4))
assert raises(perplexity, lp, m, "batch")
print("✅ perplexity")
'''),
    ex(r'''
def bits_per_byte(nll_nats, texts):
    """Tokenizer-independent bits per byte.

    nll_nats: sequence of floats, the TOTAL negative log-likelihood (natural log) the model
    assigns to each text (summed over all its tokens). texts: the corresponding strings.
    BPB = sum(nll_nats) / (ln 2 * total number of UTF-8 bytes of all texts).
    Raise ValueError if the texts contain zero bytes in total. Returns a float."""
    # TODO
    raise NotImplementedError
''', r'''
def bits_per_byte(nll_nats, texts):
    """Total NLL in bits divided by total UTF-8 bytes (see stub docstring)."""
    n_bytes = sum(len(t.encode("utf-8")) for t in texts)
    if n_bytes == 0:
        raise ValueError("no bytes")
    return float(sum(nll_nats)) / (math.log(2) * n_bytes)
'''),
    code(r'''
# tests: non-ASCII text has more bytes than characters
texts = ["hello", "naïve café", "日本語"]                 # 5, 12 and 9 bytes (5, 10 and 3 characters)
nll = [3.0, 10.0, 7.5]
assert_close(bits_per_byte(nll, texts), sum(nll) / (math.log(2) * 26))
# a model that spends exactly 8 bits on every byte has BPB = 8
assert_close(bits_per_byte([8 * math.log(2) * 26], ["".join(texts)]), 8.0)
assert raises(bits_per_byte, [1.0], [""])
print("✅ bits_per_byte")
'''),
    code(r'''
# worked example: token-weighted vs sequence-mean on a skewed batch
lp = torch.full((5, 100), math.log(0.5))                 # 1 long easy document ...
m = torch.zeros(5, 100); m[0] = 1                         # 100 tokens at p = 0.5
lp[1:, :3] = math.log(0.05); m[1:, :3] = 1                # ... and 4 short hard ones (3 tokens at p = 0.05)
print(f"token-weighted ppl = {perplexity(lp, m, 'token'):.2f}, sequence-mean ppl = {perplexity(lp, m, 'sequence'):.2f}")
'''),
    md(r'''
### ⚠️ Common pitfalls
- No shift: scoring `logits[:, t]` against `ids[:, t]` gives a near-perfect (and meaningless) perplexity.
- Mask not shifted along with the targets (`attention_mask[:, :-1]` instead of `[:, 1:]`): the last real token is skipped and the first pad token is scored.
- Prompt tokens included in a "completion perplexity".
- Dividing by `B * T` (padded length) or by the batch size instead of the number of scored tokens.
- Averaging per-batch perplexities across batches of different sizes: average **NLL sums and token counts**, then exponentiate once.
- Comparing perplexities across tokenizers: use bits per byte (and count bytes with `len(s.encode("utf-8"))`, not `len(s)`).
- Multiplying `logp * mask` when masked logp may be `-inf` or NaN (`0 * -inf = nan`): use `where`.
'''),

    # ------------------------------------------------------------------ 3. UNCERTAINTY
    md(r'''
## 3 · Confidence intervals and significance: bootstrap, paired bootstrap, McNemar

**Interviewer:** *"Model A scores 71.2% and model B 70.4% on the same 1,000 questions. Is A better?"*

### What the bootstrap approximates
**Setting.** Item scores $x_1,\dots,x_N$ are **i.i.d.** draws from an unknown distribution $F$ (the population of questions we could have asked). We report $\hat\theta = \bar x$ and want the sampling distribution of $\hat\theta-\theta$, where $\theta=\mathbb E_F[x]$.

**Bootstrap principle.**
1. Replace the unknown $F$ by the empirical distribution $\hat F_N$ (mass $1/N$ on each observed item).
2. Sampling $N$ items from $\hat F_N$ = resampling the items **with replacement**. Each resample gives $\hat\theta^{*}$.
3. The distribution of $\hat\theta^{*}-\hat\theta$ (under $\hat F_N$) approximates that of $\hat\theta-\theta$ (under $F$). For the mean this is accurate when $N$ is moderately large (it is justified by the central limit theorem).
4. The **percentile interval** takes the $\alpha/2$ and $1-\alpha/2$ quantiles of $\hat\theta^{*}$ over $B$ replicates.

**Assumptions that matter in practice.** (a) The resampled units must be independent: resample **questions/problems**, never tokens, and never the $n$ samples of one problem as if they were separate items. If questions come in clusters (several questions per passage), resample clusters. (b) $N$ must not be tiny, and the metric not dominated by a few rare items. (c) $B$ Monte-Carlo replicates add their own noise, which is small for a 95% interval with $B\approx 1000$–$2000$.

**Sanity check.** For accuracy $\hat p$ on $N$ items the bootstrap interval is close to the normal interval $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/N}$: about ±2.8 points at $N=1000$, $\hat p=0.7$. A 0.8-point gap looks hopeless, unless we use the fact that both models saw **the same items**.

### Why pairing reduces variance
Let $a_i, b_i$ be the two models' scores on item $i$, with variances $\sigma_a^2,\sigma_b^2$ and covariance $\sigma_{ab}$ across items.
1. $\bar a - \bar b = \frac1N\sum_i (a_i-b_i)$ is a mean of i.i.d. **differences** $d_i = a_i-b_i$.
2. $\operatorname{Var}(\bar a-\bar b) = \frac1N\operatorname{Var}(d_i) = \frac1N\big(\sigma_a^2+\sigma_b^2-2\sigma_{ab}\big)$.
3. Treating the two evaluations as independent (two separate intervals, or resampling $a$ and $b$ with different indices) uses $\frac1N(\sigma_a^2+\sigma_b^2)$ instead, i.e. it drops the $-2\sigma_{ab}$ term.
4. Two models usually find the same questions easy or hard, so $\sigma_{ab}>0$ and often large. Example: if B equals A except on 4% of the items, then $\operatorname{Var}(d_i)\le 0.04$, while $\sigma_a^2+\sigma_b^2 \approx 2\cdot0.21 = 0.42$, a ~10x smaller variance, ~3x narrower interval.

The **paired bootstrap** implements this: each replicate draws one set of item indices and applies it to both models (equivalently, it bootstraps the mean of $d_i$).

### McNemar / exact sign test
For 0/1 scores, split items into four cells: both right, both wrong, $b$ = A right & B wrong, $c$ = A wrong & B right.
1. $\bar a-\bar b = (b-c)/N$: concordant items contribute nothing to the difference.
2. $H_0$: the two models have equal accuracy, i.e. $P(\text{A right, B wrong}) = P(\text{A wrong, B right})$.
3. Conditional on the number of discordant items $m=b+c$, each discordant item is independently of type "$b$" with probability $\tfrac12$ under $H_0$, so $b\sim\text{Binomial}(m,\tfrac12)$.
4. Exact two-sided p-value (the distribution is symmetric, so double the smaller tail): $p=\min\big(1,\,2\,P[\text{Bin}(m,\tfrac12)\le\min(b,c)]\big)$; $p=1$ if $m=0$.

🗣️ **How to say it in the interview**
> "Both models were evaluated on the same questions, so I won't compare two independent confidence intervals; overlapping intervals don't mean no difference. I'll do a paired bootstrap over questions, resampling the same indices for both models, which keeps the covariance term and cancels the shared question difficulty. As a cross-check I'd run McNemar's exact test on the discordant pairs, since for 0/1 outcomes those are the only items that carry information about the difference."
'''),
    ex(r'''
def bootstrap_ci(values, n_boot=2000, alpha=0.05, rng=None):
    """Percentile bootstrap confidence interval for the MEAN of per-item scores.

    values: 1-D array-like of per-item scores (e.g. 0/1 correctness), length N >= 1.
    Draw n_boot resamples of the N items WITH replacement, compute each resample's mean,
    and return (point, lo, hi): point = mean(values); lo, hi = the alpha/2 and 1 - alpha/2
    quantiles of the n_boot resampled means (any standard quantile interpolation is fine).
    rng: numpy.random.Generator used for ALL randomness (None -> np.random.default_rng(0)),
    so the same seed gives the same result; which random calls you make is up to you."""
    # TODO
    raise NotImplementedError
''', r'''
def bootstrap_ci(values, n_boot=2000, alpha=0.05, rng=None):
    """Percentile bootstrap CI of the mean (see stub docstring)."""
    rng = np.random.default_rng(0) if rng is None else rng
    x = np.asarray(values, dtype=float).reshape(-1)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(x.mean()), float(lo), float(hi)
'''),
    code(r'''
# tests: reproducibility, ordering, width vs the normal approximation, coverage, degenerate data
rng0 = np.random.default_rng(1)
acc = (rng0.random(1000) < 0.7).astype(float)
r1 = bootstrap_ci(acc, 2000, 0.05, np.random.default_rng(123))
r2 = bootstrap_ci(acc, 2000, 0.05, np.random.default_rng(123))
assert same_values(list(r1), list(r2)), "same seed must give the same interval"
point, lo, hi = r1
assert_close(point, acc.mean())
assert lo < point < hi
p = acc.mean(); normal_width = 2 * 1.96 * math.sqrt(p * (1 - p) / len(acc))
assert abs((hi - lo) / normal_width - 1) < 0.15, f"width {hi - lo:.4f} vs normal {normal_width:.4f}"
# 90% interval is narrower than 99% interval
_, l90, h90 = bootstrap_ci(acc, 2000, 0.10, np.random.default_rng(0))
_, l99, h99 = bootstrap_ci(acc, 2000, 0.01, np.random.default_rng(0))
assert h90 - l90 < h99 - l99
# coverage: over many simulated benchmarks the 95% interval should contain the truth ~95% of the time
rng_cov = np.random.default_rng(7)
hits = 0
for trial in range(200):
    data = (rng_cov.random(100) < 0.7).astype(float)
    _, l, h = bootstrap_ci(data, 500, 0.05, np.random.default_rng(trial))
    hits += l <= 0.7 <= h
assert 0.87 <= hits / 200 <= 0.99, f"coverage {hits / 200:.3f}"
assert_close(list(bootstrap_ci(np.ones(50), 200, 0.05, np.random.default_rng(0))), [1.0, 1.0, 1.0])
print(f"✅ bootstrap_ci  (coverage {hits / 200:.3f})")
'''),
    ex(r'''
def paired_bootstrap_diff(scores_a, scores_b, n_boot=2000, alpha=0.05, rng=None):
    """Paired percentile bootstrap for mean(scores_a) - mean(scores_b) on the SAME items.

    scores_a, scores_b: 1-D array-likes of equal length N (item i scored by both models).
    Each replicate resamples item indices with replacement and applies the SAME indices to
    both models. Returns (diff, lo, hi): diff = mean(a) - mean(b); lo, hi = alpha/2 and
    1 - alpha/2 quantiles of the replicate differences. Raise ValueError if lengths differ.
    rng: numpy.random.Generator for all randomness (None -> np.random.default_rng(0))."""
    # TODO
    raise NotImplementedError
''', r'''
def paired_bootstrap_diff(scores_a, scores_b, n_boot=2000, alpha=0.05, rng=None):
    """Paired bootstrap CI of a mean difference (see stub docstring)."""
    a = np.asarray(scores_a, dtype=float).reshape(-1)
    b = np.asarray(scores_b, dtype=float).reshape(-1)
    if a.shape != b.shape:
        raise ValueError("scores must be paired (same length)")
    _, lo, hi = bootstrap_ci(a - b, n_boot, alpha, rng)   # resampling items of the difference = paired
    return float(a.mean() - b.mean()), lo, hi
'''),
    code(r'''
# tests: paired interval is much narrower than an unpaired one when the models share difficulty
rng0 = np.random.default_rng(3)
N = 1000
difficulty = rng0.random(N)
a = (difficulty < 0.712).astype(float)                    # A solves the easiest 71.2% ...
b = a.copy()
flip = rng0.choice(N, size=40, replace=False)             # ... B differs on 40 items
b[flip] = 1 - b[flip]
diff, lo, hi = paired_bootstrap_diff(a, b, 2000, 0.05, np.random.default_rng(0))
assert_close(diff, a.mean() - b.mean())
assert lo <= diff <= hi
again = paired_bootstrap_diff(a, b, 2000, 0.05, np.random.default_rng(0))
assert same_values(list(again), [diff, lo, hi])
# unpaired reference: resample the two models independently
r = np.random.default_rng(1)
ua = a[r.integers(0, N, (2000, N))].mean(1); ub = b[r.integers(0, N, (2000, N))].mean(1)
ulo, uhi = np.quantile(ua - ub, [0.025, 0.975])
print(f"paired width {hi - lo:.4f} vs unpaired width {uhi - ulo:.4f}")
assert hi - lo < 0.5 * (uhi - ulo), "resample the SAME indices for both models"
sd = np.std(a - b, ddof=1) / math.sqrt(N)
assert abs((hi - lo) / (2 * 1.96 * sd) - 1) < 0.2
assert same_values(list(paired_bootstrap_diff(a, a, 300, 0.05, np.random.default_rng(0))), [0.0, 0.0, 0.0])
assert raises(paired_bootstrap_diff, a, b[:-1])
print("✅ paired_bootstrap_diff")
'''),
    ex(r'''
def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar (sign) test for two classifiers on the same items.

    correct_a, correct_b: 1-D 0/1 or bool array-likes of equal length.
    b = number of items with A correct and B wrong; c = number with A wrong and B correct.
    p_value = min(1, 2 * P[Binomial(b + c, 1/2) <= min(b, c)]), and 1.0 if b + c == 0.
    Returns (b, c, p_value) with b, c ints and p_value a float."""
    # TODO
    raise NotImplementedError
''', r'''
def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test (see stub docstring)."""
    a = np.asarray(correct_a).astype(bool).reshape(-1)
    bb = np.asarray(correct_b).astype(bool).reshape(-1)
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    if b + c == 0:
        return b, c, 1.0
    p = 2 * stats.binom.cdf(min(b, c), b + c, 0.5)
    return b, c, float(min(1.0, p))
'''),
    code(r'''
# tests: scipy's exact binomial test is the reference
b_, c_, p_ = mcnemar_exact(a, b)
assert (b_, c_) == (int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum()))
assert_close(p_, stats.binomtest(b_, b_ + c_, 0.5).pvalue)
for bb, cc in [(10, 2), (2, 10), (5, 5), (0, 7), (30, 12), (1, 0)]:
    xa = np.array([1] * bb + [0] * cc + [1] * 20 + [0] * 9)
    xb = np.array([0] * bb + [1] * cc + [1] * 20 + [0] * 9)
    got = mcnemar_exact(xa, xb)
    assert got[0] == bb and got[1] == cc
    assert_close(got[2], stats.binomtest(bb, bb + cc, 0.5).pvalue)
assert_close(mcnemar_exact([1, 0, 1], [1, 0, 1])[2], 1.0)
assert_close(mcnemar_exact(np.array([True, False]), np.array([False, False]))[2], 1.0)
print(f"✅ mcnemar_exact  (A vs B above: b={b_}, c={c_}, p={p_:.3f})")
'''),
    md(r'''
### ⚠️ Common pitfalls
- Resampling the wrong unit: tokens, or the n samples of each problem, instead of problems. Clustered data (several questions per passage) needs a **cluster bootstrap** over passages.
- Comparing two independent CIs ("they overlap, so no difference") when the data are paired.
- Using a global `np.random` state inside a metric: results change when unrelated code draws random numbers. Pass a generator in.
- Too few replicates for the tail you report: 1,000 is fine for a 95% interval, not for a p-value of 0.001.
- Running many comparisons and reporting the one that is significant (no multiple-comparison correction).
- McNemar on a tiny number of discordant pairs with the chi-square approximation: use the exact binomial version.
'''),

    # ------------------------------------------------------------------ 4. CALIBRATION
    md(r'''
## 4 · Calibration: ECE, reliability diagrams, temperature scaling

**Interviewer:** *"Our classifier says 95% confident but is right 80% of the time. Measure it and fix it without changing the accuracy."*

### Definitions
- Logits $z\in\mathbb R^C$, probabilities $p=\operatorname{softmax}(z)$, prediction $\hat y=\arg\max_c p_c$, **confidence** $\hat q=\max_c p_c$, correctness $Y=\mathbb 1[\hat y = y]$.
- **Perfect (top-label) calibration**: $P(Y=1 \mid \hat q = q) = q$ for every $q$: among all predictions made with confidence 0.8, exactly 80% are correct.
- Population calibration error: $\text{CE} = \mathbb E\big[\,|P(Y=1\mid\hat q)-\hat q|\,\big]$. We cannot condition on an exact real value with finite data, so we **bin**.

**Binned estimator (ECE).** Partition the $N$ predictions into bins $B_1..B_M$ by confidence, and define $\operatorname{acc}(B_m)=\frac1{|B_m|}\sum_{i\in B_m}Y_i$, $\operatorname{conf}(B_m)=\frac1{|B_m|}\sum_{i\in B_m}\hat q_i$:

$$\text{ECE} = \sum_{m:\,|B_m|>0} \frac{|B_m|}{N}\,\big|\operatorname{acc}(B_m)-\operatorname{conf}(B_m)\big|.$$

- **Equal-width** bins $[0,\tfrac1M], (\tfrac1M,\tfrac2M],\dots,(\tfrac{M-1}M,1]$: easy to read, but a modern network puts most predictions in the last one or two bins, and nearly-empty bins are pure noise.
- **Equal-mass** bins: sort by confidence and cut into $M$ groups of (nearly) equal size, so every bin's accuracy estimate has similar variance.
- Properties: $0\le\text{ECE}\le1$; it depends on $M$ and the scheme; it is biased **upward** at small $N$ (even a calibrated model gets $|{\rm noise}|>0$ in every bin). A **reliability diagram** plots $\operatorname{acc}(B_m)$ against $\operatorname{conf}(B_m)$; calibration = the diagonal.

**Worked example** ($M=10$, equal width). Confidences $(0.95, 0.85, 0.75, 0.35, 0.92)$, correct $(1,0,1,0,1)$. Bins: $\{0.95,0.92\}$: acc 1, conf 0.935, gap 0.065, weight 2/5; $\{0.85\}$: gap 0.85; $\{0.75\}$: gap 0.25; $\{0.35\}$: gap 0.35. ECE $=(2\cdot0.065+0.85+0.25+0.35)/5=0.316$.

### Temperature scaling
Fit one scalar $T>0$ on a held-out **calibration** split by minimising the negative log-likelihood (Guo et al., 2017):

$$T^* = \arg\min_{T>0}\ \mathcal N(T),\qquad \mathcal N(T) = \frac1N\sum_i\Big[-\frac{z_{i,y_i}}{T} + \log\sum_c e^{z_{i,c}/T}\Big].$$

**Claim 1: accuracy is unchanged.** For $T>0$ and any classes $a,b$: $z_a>z_b \iff z_a/T>z_b/T$, and $p_c \propto e^{z_c/T}$ with $e^{x}$ strictly increasing, so $\arg\max_c \operatorname{softmax}(z/T)_c = \arg\max_c z_c$. The predictions, hence the accuracy, are identical for every $T>0$; only the confidences change ($T>1$ flattens, $T<1$ sharpens).

**Claim 2: the 1-D problem is well behaved.** Substitute $\beta = 1/T$. Each term $-\beta z_{i,y_i} + \log\sum_c e^{\beta z_{i,c}}$ is a linear function plus a log-sum-exp of linear functions of $\beta$, hence **convex** in $\beta$. So $\mathcal N$ has no spurious local minima in $\beta$, and any reasonable 1-D method (LBFGS, golden section, bisection on the derivative) finds the global minimum. The derivative $\frac{d}{d\beta}\mathcal N = \frac1N\sum_i\big(\mathbb E_{c\sim p_\beta(\cdot|z_i)}[z_{i,c}] - z_{i,y_i}\big)$ vanishes when the model's expected logit matches the true-class logit on average.

**Why minimise NLL and not ECE?** NLL is a proper scoring rule: it is smooth in $T$ and minimised in expectation by the true probabilities. ECE is piecewise constant in $T$ (it changes only when points cross bin edges) and depends on the binning.

Parametrise as $T=e^{u}$ and optimise over $u\in\mathbb R$: it enforces $T>0$ without constraints.

🗣️ **How to say it in the interview**
> "I'll measure top-label ECE with 15 equal-width bins and also report the equal-mass version, since with an over-confident network most points land in the top bin. To fix it I fit a single temperature on a held-out calibration split by minimising NLL, parametrised as log T so it stays positive; the NLL is convex in 1/T, so a 1-D search is safe. It can't change the accuracy because dividing all logits by the same positive number keeps the argmax, and I report ECE and NLL on the test split, not on the data I fitted T on."
'''),
    ex(r'''
def expected_calibration_error(confidences, correct, n_bins=15, strategy="uniform"):
    """Top-label Expected Calibration Error.

    confidences: (N,) floats in [0, 1]; correct: (N,) 0/1 or bool.
    strategy="uniform":  M = n_bins equal-width bins [0, 1/M], (1/M, 2/M], ..., ((M-1)/M, 1].
                         (A confidence exactly on an inner bin edge may go to either
                         neighbouring bin; the tests avoid such values.)
    strategy="quantile": sort by confidence and split into M contiguous groups whose sizes
                         differ by at most one (as np.array_split does).
    ECE = sum over NON-EMPTY bins of (|bin| / N) * |mean(correct in bin) - mean(conf in bin)|.
    Returns a float. Raise ValueError for an unknown strategy."""
    # TODO
    raise NotImplementedError
''', r'''
def expected_calibration_error(confidences, correct, n_bins=15, strategy="uniform"):
    """Equal-width or equal-mass ECE (see stub docstring)."""
    conf = np.asarray(confidences, dtype=float).reshape(-1)
    y = np.asarray(correct, dtype=float).reshape(-1)
    N = len(conf)
    if strategy == "uniform":
        bin_id = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
        groups = [np.flatnonzero(bin_id == m) for m in range(n_bins)]
    elif strategy == "quantile":
        groups = np.array_split(np.argsort(conf, kind="stable"), n_bins)
    else:
        raise ValueError(f"unknown strategy {strategy!r}")
    return float(sum(len(g) / N * abs(y[g].mean() - conf[g].mean()) for g in groups if len(g)))
'''),
    code(r'''
# tests: hand-computed example, both strategies, a calibrated sample, permutation invariance
conf = [0.95, 0.85, 0.75, 0.35, 0.92]
corr = [1, 0, 1, 0, 1]
# bins (M=10): {0.95, 0.92} acc 1 conf .935 | {0.85} acc 0 | {0.75} acc 1 | {0.35} acc 0
assert_close(expected_calibration_error(conf, corr, 10), (2 * 0.065 + 0.85 + 0.25 + 0.35) / 5)
# quantile, M=2: groups {.35,.75,.85} (acc 1/3, conf .65) and {.92,.95} (acc 1, conf .935)
assert_close(expected_calibration_error(conf, corr, 2, "quantile"), 3 / 5 * abs(1 / 3 - 0.65) + 2 / 5 * 0.065)
assert_close(expected_calibration_error([0.0, 1.0], [0, 1], 10), 0.0)   # the end points are inside bins
assert_close(expected_calibration_error([0.9] * 10, [1] * 9 + [0], 15), 0.0)

def _ece_ref(conf, correct, M, strategy):
    conf = np.asarray(conf, float); correct = np.asarray(correct, float)
    if strategy == "uniform":
        idx = np.minimum((conf * M).astype(int), M - 1)          # other edge convention, same on generic data
        groups = [np.flatnonzero(idx == m) for m in range(M)]
    else:
        groups = np.array_split(np.argsort(conf), M)
    return sum(len(g) / len(conf) * abs(correct[g].mean() - conf[g].mean()) for g in groups if len(g))

rng0 = np.random.default_rng(0)
cf = rng0.uniform(0.3, 1.0, 3000); yy = (rng0.random(3000) < cf ** 2).astype(int)   # over-confident
for M in (5, 10, 15):
    for s in ("uniform", "quantile"):
        assert_close(expected_calibration_error(cf, yy, M, s), _ece_ref(cf, yy, M, s))
perm = rng0.permutation(3000)
assert_close(expected_calibration_error(cf[perm], yy[perm], 15), expected_calibration_error(cf, yy, 15))
cal_conf = rng0.uniform(0.5, 1.0, 50000); cal_y = rng0.random(50000) < cal_conf      # calibrated by construction
assert expected_calibration_error(cal_conf, cal_y, 15) < 0.02
assert expected_calibration_error(cf, yy, 15) > 0.1
assert raises(expected_calibration_error, cf, yy, 10, "log")
print("✅ expected_calibration_error")
'''),
    ex(r'''
def reliability_diagram_data(confidences, correct, n_bins=10):
    """Per-bin statistics for a reliability diagram with M = n_bins equal-width bins
    (same bins as expected_calibration_error(strategy="uniform")).

    Returns a dict of five arrays of length M:
        "lower", "upper": bin edges m/M and (m+1)/M
        "count":          number of predictions in the bin
        "confidence":     mean confidence in the bin (NaN for an empty bin)
        "accuracy":       mean correctness in the bin (NaN for an empty bin)"""
    # TODO
    raise NotImplementedError
''', r'''
def reliability_diagram_data(confidences, correct, n_bins=10):
    """Per-bin counts, mean confidence and accuracy (see stub docstring)."""
    conf = np.asarray(confidences, dtype=float).reshape(-1)
    y = np.asarray(correct, dtype=float).reshape(-1)
    bin_id = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    count = np.bincount(bin_id, minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(bin_id, weights=conf, minlength=n_bins) / count
        acc = np.bincount(bin_id, weights=y, minlength=n_bins) / count
    edges = np.arange(n_bins + 1) / n_bins
    return {"lower": edges[:-1], "upper": edges[1:], "count": count,
            "confidence": np.where(count > 0, mean_conf, np.nan), "accuracy": np.where(count > 0, acc, np.nan)}
'''),
    code(r'''
# tests
d = reliability_diagram_data(conf, corr, 10)
assert set(d) == {"lower", "upper", "count", "confidence", "accuracy"}
assert_close(d["lower"], np.arange(10) / 10); assert_close(d["upper"], np.arange(1, 11) / 10)
assert same_values(d["count"], [0, 0, 0, 1, 0, 0, 0, 1, 1, 2])
nan = float("nan")
assert_close(d["confidence"], [nan, nan, nan, 0.35, nan, nan, nan, 0.75, 0.85, 0.935])
assert_close(d["accuracy"], [nan, nan, nan, 0.0, nan, nan, nan, 1.0, 0.0, 1.0])
d = reliability_diagram_data(cf, yy, 15)
assert int(np.sum(d["count"])) == len(cf)
ok = np.asarray(d["count"]) > 0
ece_from_diagram = np.sum(np.asarray(d["count"])[ok] / len(cf) *
                          np.abs(np.asarray(d["accuracy"])[ok] - np.asarray(d["confidence"])[ok]))
assert_close(ece_from_diagram, expected_calibration_error(cf, yy, 15))
print("✅ reliability_diagram_data")
'''),
    code(r'''
# synthetic over-confident classifier: labels come from softmax(z), the model outputs scale * z
def make_logits(N=5000, C=10, scale=3.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(N, C, generator=g, dtype=torch.float64) * 1.5
    labels = torch.multinomial(torch.softmax(z, -1), 1, generator=g).squeeze(1)
    return z * scale, labels

def calib_report(logits, labels, T=1.0):
    p = torch.softmax(logits / T, -1)
    conf, pred = p.max(-1)
    return {"nll": F.cross_entropy(logits / T, labels).item(),
            "ece": expected_calibration_error(conf, (pred == labels).double(), 15),
            "acc": (pred == labels).double().mean().item()}

val_logits, val_labels = make_logits(seed=0)
print("before temperature scaling:", {k: round(v, 4) for k, v in calib_report(val_logits, val_labels).items()})
'''),
    ex(r'''
def fit_temperature(logits, labels):
    """Temperature scaling: return the scalar T > 0 minimising
        mean cross-entropy(logits / T, labels)
    logits: (N, C) float tensor (any float dtype); labels: (N,) long tensor.
    Any optimiser is fine (LBFGS on log T, bounded 1-D search, ...) as long as the result
    is within 1% of the true minimiser, which is guaranteed to lie in [0.05, 20].
    Returns a Python float."""
    # TODO
    raise NotImplementedError
''', r'''
def fit_temperature(logits, labels):
    """Fit one temperature by minimising NLL over log T with LBFGS (see stub docstring)."""
    logits = torch.as_tensor(logits).detach().double()
    labels = torch.as_tensor(labels).long()
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=1.0, max_iter=200, tolerance_grad=1e-12,
                            tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())
'''),
    code(r'''
# tests: matches a bounded scalar search; recovers the true temperature; lowers NLL and ECE; keeps accuracy
def _T_ref(logits, labels):
    lg = logits.double()
    f = lambda lt: F.cross_entropy(lg / math.exp(lt), labels).item()
    r = optimize.minimize_scalar(f, bounds=(math.log(0.05), math.log(20)), method="bounded", options={"xatol": 1e-9})
    return math.exp(r.x)

T = fit_temperature(val_logits, val_labels)
assert isinstance(T, float) and T > 0
assert abs(T / _T_ref(val_logits, val_labels) - 1) < 0.01, (T, _T_ref(val_logits, val_labels))
assert abs(T / 3.0 - 1) < 0.1, f"true temperature is 3, got {T:.3f}"
test_logits, test_labels = make_logits(seed=1)                       # evaluate on a different split
before, after = calib_report(test_logits, test_labels), calib_report(test_logits, test_labels, T)
assert after["nll"] < before["nll"] and after["ece"] < 0.5 * before["ece"]
assert_close(after["acc"], before["acc"])
# under-confident model -> T < 1; float32 input works too
lo_logits, lo_labels = make_logits(N=3000, scale=0.5, seed=2)
T_lo = fit_temperature(lo_logits.float(), lo_labels)
assert abs(T_lo / _T_ref(lo_logits, lo_labels) - 1) < 0.01 and T_lo < 1
print(f"✅ fit_temperature  T={T:.3f}; test NLL {before['nll']:.3f} -> {after['nll']:.3f}, "
      f"ECE {before['ece']:.3f} -> {after['ece']:.3f}, acc unchanged {after['acc']:.3f}")
'''),
    code(r'''
# reliability diagram before / after temperature scaling (saved figure is not needed; we just draw it)
fig, ax = plt.subplots(1, 2, figsize=(8, 3.5))
for a_, (title, Tv) in zip(ax, [("before", 1.0), ("after", T)]):
    p = torch.softmax(test_logits / Tv, -1); c_, pr = p.max(-1)
    d = reliability_diagram_data(c_.numpy(), (pr == test_labels).numpy(), 10)
    a_.bar(d["lower"], np.nan_to_num(d["accuracy"]), width=0.1, align="edge", edgecolor="k", alpha=0.7)
    a_.plot([0, 1], [0, 1], "k--"); a_.set_title(f"{title} (T={Tv:.2f})"); a_.set_xlabel("confidence")
ax[0].set_ylabel("accuracy"); plt.tight_layout(); plt.close(fig)
print("reliability diagrams drawn")
'''),
    md(r'''
### ⚠️ Common pitfalls
- Fitting $T$ on the test set and reporting test ECE (leakage). Use a separate calibration split.
- Optimising $T$ directly with gradient steps: it can go negative or to zero. Use $\log T$.
- Fitting $T$ by minimising **ECE**: ECE is piecewise constant in $T$ and depends on the bins. Minimise NLL.
- Comparing ECE values computed with different numbers of bins or schemes.
- Forgetting that ECE can be small for a useless model (always predict the base rate with that confidence). Report accuracy/NLL alongside it.
- Equal-width bins where one bin has 3 samples: its term is pure noise. Equal-mass bins avoid this.
'''),

    # ------------------------------------------------------------------ 5. PREFERENCES
    md(r'''
## 5 · Pairwise preferences: win rate, Bradley–Terry, Elo

**Interviewer:** *"Raters compared outputs of 6 models head to head. Turn the votes into a ranking."*

### Win rate
For A vs B with $W$ wins, $L$ losses and $T$ ties: counting a tie as half a win gives $(W+\tfrac12T)/(W+L+T)$; excluding ties gives $W/(W+L)$. They differ whenever $T>0$ and $W\neq L$; state the convention. Raw win rates are not comparable across models that met **different opponents**, which motivates a model-based rating.

### Bradley–Terry: model and likelihood
**Model.** Each model $i$ has a strength $\theta_i\in\mathbb R$ (equivalently $p_i=e^{\theta_i}>0$) and, independently for every comparison,
$$P(i\succ j) = \frac{p_i}{p_i+p_j} = \sigma(\theta_i-\theta_j),\qquad \sigma(x)=\frac1{1+e^{-x}}.$$
**Data.** Comparisons $(i,j,s)$ with $s=1$ ($i$ won), $0$ ($j$ won), $\tfrac12$ (tie, half a win each).

**Log-likelihood.**
1. One comparison contributes $s\log\sigma(\theta_i-\theta_j)+(1-s)\log\sigma(\theta_j-\theta_i)$.
2. Using $\log\sigma(\theta_i-\theta_j) = \log p_i-\log(p_i+p_j)$ and summing:
$$\mathcal L(p) = \sum_i W_i\log p_i \;-\; \sum_{\{i,j\}} n_{ij}\log(p_i+p_j),$$
where $W_i$ = total (fractional) wins of $i$ and $n_{ij}$ = number of comparisons between $i$ and $j$.
3. In $\theta$, $\mathcal L$ is **concave** (each term is $\log\sigma$ of a linear function, and $\log\sigma$ is concave).
4. $\mathcal L$ is unchanged by $\theta\mapsto\theta+\text{const}$ (only differences matter), so we fix $\sum_i\theta_i=0$.
5. **Existence/uniqueness** (Zermelo, Ford): a finite maximiser exists and is unique (up to the shift) iff for every split of the models into two non-empty groups, some model in each group has a positive (fractional) win against the other group. A model that never lost has $\hat\theta=+\infty$.

Note: treating a tie as half a win is a convention, not the generative model; it pulls the two strengths together. Models with an explicit tie parameter (Rao–Kupper, Davidson) exist.

### The MM algorithm (minorise–maximise, Hunter 2004)
Goal: increase $\mathcal L$ monotonically with a closed-form update.
1. The tangent line of the concave function $\log$ at $y>0$ lies above it: $\log x \le \log y + \frac{x-y}{y}$. Hence $-\log x \ge -\log y + 1 - \frac{x}{y}$.
2. Apply it with $x = p_i+p_j$, $y = p_i^{(t)}+p_j^{(t)}$ (current iterate). This gives a **minoriser**
$$Q(p\mid p^{(t)}) = \sum_i W_i\log p_i - \sum_{\{i,j\}} n_{ij}\frac{p_i+p_j}{p_i^{(t)}+p_j^{(t)}} + \text{const},$$
with $Q(p\mid p^{(t)})\le\mathcal L(p)$ for all $p$ and equality at $p=p^{(t)}$.
3. $Q$ separates over the $p_i$. Setting $\partial Q/\partial p_i = W_i/p_i - \sum_{j\ne i} n_{ij}/(p_i^{(t)}+p_j^{(t)}) = 0$:
$$p_i^{(t+1)} = \frac{W_i}{\sum_{j\ne i} n_{ij}\,/\,(p_i^{(t)}+p_j^{(t)})}.$$
4. Ascent: $\mathcal L(p^{(t+1)}) \ge Q(p^{(t+1)}\mid p^{(t)}) \ge Q(p^{(t)}\mid p^{(t)}) = \mathcal L(p^{(t)})$.
5. Then rescale $p$ so the geometric mean is 1 ($\sum\theta_i=0$); this does not change $\mathcal L$. With $K$ models, one iteration costs $O(K^2)$ using a pair-count matrix.

### Elo as online gradient ascent
1. For one comparison, $\partial/\partial\theta_i$ of $s\log\sigma(\theta_i-\theta_j)+(1-s)\log\sigma(\theta_j-\theta_i)$ equals $s-\sigma(\theta_i-\theta_j)$, and the gradient w.r.t. $\theta_j$ is its negative.
2. Rescale to Elo units $R = \frac{400}{\ln 10}\theta$, so $\sigma(\theta_i-\theta_j) = 1/(1+10^{(R_j-R_i)/400}) = E_i$.
3. One SGD step with step size $K$ (in rating units) is exactly the Elo update $R_i \leftarrow R_i + K(s-E_i)$, $R_j\leftarrow R_j - K(s-E_i)$. The total rating is conserved.

Consequences: Elo processes one game at a time with a constant step, so it never converges to the MLE, it **depends on the order** of the games, and the most recent games weigh most. For a fixed set of votes, the batch Bradley–Terry fit is order-independent; bootstrap the votes for intervals.

🗣️ **How to say it in the interview**
> "Raw win rates are not comparable when models faced different opponents, so I'd fit a Bradley–Terry model: one strength per model, the probability of winning is a sigmoid of the strength difference, and ties count as half a win. The log-likelihood is concave, so I can fit it with the MM update, which increases the likelihood every step, or with any convex optimiser, and I pin the mean strength to zero because only differences are identifiable. Elo is a single SGD step on the same likelihood per game; it depends on the order of the votes, so for a fixed leaderboard I'd use the batch fit and bootstrap the votes for intervals."
'''),
    ex(r'''
def win_rate(outcomes, ties="half"):
    """Win rate of model A from a list of outcomes, each "A", "B" or "tie".

    ties="half":    (wins + 0.5 * ties) / total
    ties="exclude": wins / (wins + losses); NaN if there are no decisive outcomes.
    Raise ValueError for an unknown outcome label, an unknown `ties` mode, or (for "half")
    an empty list. Returns a float."""
    # TODO
    raise NotImplementedError
''', r'''
def win_rate(outcomes, ties="half"):
    """Win rate with explicit tie handling (see stub docstring)."""
    cnt = Counter(outcomes)
    if set(cnt) - {"A", "B", "tie"}:
        raise ValueError(f"unknown outcomes {set(cnt) - {'A', 'B', 'tie'}}")
    w, l, t = cnt["A"], cnt["B"], cnt["tie"]
    if ties == "half":
        if w + l + t == 0:
            raise ValueError("no outcomes")
        return (w + 0.5 * t) / (w + l + t)
    if ties == "exclude":
        return w / (w + l) if w + l else float("nan")
    raise ValueError(f"unknown ties mode {ties!r}")
'''),
    code(r'''
# tests
o = ["A"] * 6 + ["B"] * 2 + ["tie"] * 2
assert_close(win_rate(o), 0.7)
assert_close(win_rate(o, "exclude"), 0.75)
assert_close(win_rate(["tie"] * 3), 0.5)
assert math.isnan(win_rate(["tie"] * 3, ties="exclude"))
assert raises(win_rate, ["A", "draw"]) and raises(win_rate, o, "ignore") and raises(win_rate, [])
print("✅ win_rate")
'''),
    ex(r'''
def bradley_terry(n_models, comparisons, max_iter=10000, tol=1e-10):
    """Maximum-likelihood Bradley-Terry log-strengths.

    comparisons: list of (i, j, s) with model indices 0 <= i, j < n_models, i != j, and
      s = 1 if i won, 0 if j won, 0.5 for a tie (half a win for each).
    Model: P(i beats j) = sigmoid(theta_i - theta_j). Return theta, a length-n_models array
    maximising sum[ s*log sigmoid(theta_i - theta_j) + (1-s)*log sigmoid(theta_j - theta_i) ],
    normalised so that mean(theta) == 0. The data are guaranteed to have a unique finite MLE
    (no regularisation needed). Any method (MM, Newton, gradient ascent) is fine if it
    converges to within ~1e-4 of the MLE."""
    # TODO
    raise NotImplementedError
''', r'''
def bradley_terry(n_models, comparisons, max_iter=10000, tol=1e-10):
    """Bradley-Terry MLE via the MM algorithm (see stub docstring)."""
    wins = np.zeros(n_models)
    n_pair = np.zeros((n_models, n_models))
    for i, j, s in comparisons:
        wins[i] += s
        wins[j] += 1 - s
        n_pair[i, j] += 1
        n_pair[j, i] += 1
    p = np.ones(n_models)
    for _ in range(max_iter):
        denom = (n_pair / (p[:, None] + p[None, :])).sum(axis=1)
        new_p = wins / denom
        new_p /= np.exp(np.mean(np.log(new_p)))           # geometric mean 1  <=>  mean(theta) = 0
        done = np.max(np.abs(np.log(new_p) - np.log(p))) < tol
        p = new_p
        if done:
            break
    theta = np.log(p)
    return theta - theta.mean()
'''),
    code(r'''
# tests: closed form for two models, an independent scipy fit, recovery on simulated data
assert_close(bradley_terry(2, [(0, 1, 1)] * 3 + [(0, 1, 0)]), [math.log(3) / 2, -math.log(3) / 2], atol=1e-6)
assert_close(bradley_terry(2, [(1, 0, 0)] * 3 + [(1, 0, 1)]), [math.log(3) / 2, -math.log(3) / 2], atol=1e-6)
assert_close(bradley_terry(2, [(0, 1, 1), (0, 1, 0.5), (0, 1, 0)]), [0.0, 0.0], atol=1e-6)

def _bt_ref(n, comps):
    comps = np.asarray(comps, dtype=float)
    i, j, s = comps[:, 0].astype(int), comps[:, 1].astype(int), comps[:, 2]
    def f(th):
        d = th[i] - th[j]
        ll = -(s * np.logaddexp(0, -d) + (1 - s) * np.logaddexp(0, d)).sum()
        r = s - special.expit(d)
        g = np.zeros(n); np.add.at(g, i, r); np.add.at(g, j, -r)
        return -ll, -g
    th = optimize.minimize(f, np.zeros(n), jac=True, method="L-BFGS-B",
                           options={"gtol": 1e-11, "ftol": 1e-16, "maxiter": 10000}).x
    return th - th.mean()

rng0 = np.random.default_rng(0)
true_theta = np.array([0.8, -1.2, 0.0, 1.5, -0.4, -0.7])
comps = []
for _ in range(3000):
    i, j = rng0.choice(6, size=2, replace=False)
    p_i = special.expit(true_theta[i] - true_theta[j])
    comps.append((int(i), int(j), float(rng0.random() < p_i)))  # votes drawn from the BT model
theta = bradley_terry(6, comps)
assert_shape(theta, (6,))
assert_close(np.mean(theta), 0.0, atol=1e-8)
assert_close(theta, _bt_ref(6, comps), atol=2e-4)
with_ties = comps + [(int(i), int(j), 0.5) for i, j in rng0.integers(0, 6, (400, 2)) if i != j]
assert_close(bradley_terry(6, with_ties), _bt_ref(6, with_ties), atol=2e-4)   # ties pull strengths together
assert same_values(np.argsort(theta), np.argsort(true_theta)), "ordering of the true strengths not recovered"
assert np.max(np.abs(np.asarray(theta) - (true_theta - true_theta.mean()))) < 0.2
print("✅ bradley_terry  fitted:", np.round(np.asarray(theta), 3), "| true:", np.round(true_theta - true_theta.mean(), 3))
'''),
    ex(r'''
def elo_update(r_a, r_b, score_a, k=32.0):
    """One Elo update for a game between A and B.
    score_a: 1 if A won, 0 if B won, 0.5 for a draw.
    expected_a = 1 / (1 + 10 ** ((r_b - r_a) / 400));  expected_b = 1 - expected_a
    new_a = r_a + k * (score_a - expected_a);  new_b = r_b + k * ((1 - score_a) - expected_b)
    Returns (new_a, new_b) as floats."""
    # TODO
    raise NotImplementedError
''', r'''
def elo_update(r_a, r_b, score_a, k=32.0):
    """One Elo update (see stub docstring)."""
    e_a = 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400.0))
    return r_a + k * (score_a - e_a), r_b + k * ((1 - score_a) - (1 - e_a))
'''),
    code(r'''
# tests
assert_close(list(elo_update(1000, 1000, 1)), [1016.0, 984.0])
assert_close(list(elo_update(1000, 1000, 0.5)), [1000.0, 1000.0])
e = 1 / (1 + 10 ** (200 / 400))                         # A is 200 points weaker
assert_close(list(elo_update(1000, 1200, 1, k=20)), [1000 + 20 * (1 - e), 1200 - 20 * (1 - e)])
na, nb = elo_update(1500, 1320, 0)
assert_close(na + nb, 2820.0)                           # zero-sum
print("✅ elo_update")
'''),
    ex(r'''
def elo_ratings(n_models, comparisons, k=32.0, init=1000.0):
    """Sequential Elo over comparisons (i, j, s) in the given order (same format as
    bradley_terry: s = 1 if i won, 0 if j won, 0.5 tie). All models start at `init`.
    Returns a length-n_models array of final ratings."""
    # TODO
    raise NotImplementedError
''', r'''
def elo_ratings(n_models, comparisons, k=32.0, init=1000.0):
    """Sequential Elo (see stub docstring)."""
    r = np.full(n_models, float(init))
    for i, j, s in comparisons:
        r[i], r[j] = elo_update(r[i], r[j], s, k)
    return r
'''),
    code(r'''
# tests: sequential reference, conservation of total rating, ordering on the simulated votes
def _elo_ref(n, comps, k, init):
    r = [float(init)] * n
    for i, j, s in comps:
        ea = 1 / (1 + 10 ** ((r[j] - r[i]) / 400))
        r[i], r[j] = r[i] + k * (s - ea), r[j] - k * (s - ea)
    return r
small = [(0, 1, 1), (1, 2, 0.5), (2, 0, 0), (0, 2, 1), (1, 0, 1)]
assert_close(elo_ratings(3, small), _elo_ref(3, small, 32.0, 1000.0))
assert_close(elo_ratings(3, small, k=10, init=1500), _elo_ref(3, small, 10, 1500))
r = elo_ratings(6, comps, k=4)
assert_close(np.sum(r), 6000.0)
rho = stats.spearmanr(r, true_theta)[0]
assert rho > 0.9, rho
# order dependence: the same votes in a different order give different Elo ratings, but the same BT fit
perm = rng0.permutation(len(comps)); comps_shuffled = [comps[t] for t in perm]
print("Elo (original order):", np.round(r, 1))
print("Elo (shuffled order):", np.round(elo_ratings(6, comps_shuffled, k=4), 1))
assert_close(bradley_terry(6, comps_shuffled), theta, atol=1e-6)
print("✅ elo_ratings  (Spearman with truth: %.3f)" % rho)
'''),
    md(r'''
### ⚠️ Common pitfalls
- Ranking by raw win rate when models met different opponents (a weak model that only played weaker ones looks strong).
- Dropping ties silently, or counting them as losses.
- Forgetting that BT strengths are only identified up to a constant (fix the mean or one model).
- A model that won every comparison: the MLE is $+\infty$; MM diverges slowly. Add a prior / pseudo-count or report it separately.
- Reporting Elo with a large K as if it were a stable estimate: the last few games dominate, and the order matters.
- Confidence intervals for rankings: bootstrap the **votes** and refit, do not treat the fitted strengths as exact.
'''),

    # ------------------------------------------------------------------ 6. AGREEMENT
    md(r'''
## 6 · Agreement: Cohen's kappa

**Interviewer:** *"Two annotators labelled the same 500 items. They agree 90% of the time. Is that good?"*

### Definition and derivation
Labels from annotators A and B on the same $N$ items; $f_A(\ell)$, $f_B(\ell)$ are the fractions of items each annotator labels $\ell$.
1. **Observed agreement** $p_o = \frac1N\sum_i \mathbb 1[a_i=b_i]$.
2. **Chance agreement**: if the two annotators labelled **independently**, each with their own label frequencies, then $P(\text{both say }\ell) = f_A(\ell)f_B(\ell)$, so $p_e = \sum_\ell f_A(\ell)\,f_B(\ell)$.
3. **Kappa** rescales the improvement over chance by the maximum possible improvement: $\kappa = \dfrac{p_o-p_e}{1-p_e}$.

So $\kappa=1$ means perfect agreement, $\kappa=0$ chance level, $\kappa<0$ worse than chance. ($\kappa$ is undefined when $p_e=1$, i.e. both annotators use one and the same label for every item; we return 1 by convention, since they agree perfectly.)

**Why percent agreement misleads.** If 90% of items are "safe" and both annotators say "safe" 90% of the time independently of the item, $p_e = 0.9^2+0.1^2 = 0.82$: they agree 82% of the time while ignoring the content. An observed 90% is then $\kappa = (0.90-0.82)/(1-0.82) \approx 0.44$, moderate at best.

**Worked example** (2×2 table, 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15). $p_o = 35/50 = 0.7$; $f_A(\text{yes})=0.5$, $f_B(\text{yes})=0.6$, so $p_e = 0.5\cdot0.6+0.5\cdot0.4 = 0.5$; $\kappa = 0.2/0.5 = 0.4$.

The same statistic is useful between a model-as-judge and human raters.

🗣️ **How to say it in the interview**
> "Percent agreement is inflated when one label dominates, so I'd report Cohen's kappa: observed agreement minus the agreement expected if the two annotators labelled independently with their own label frequencies, normalised by the maximum possible improvement over chance."
'''),
    ex(r'''
def cohens_kappa(labels_a, labels_b):
    """Cohen's kappa between two annotators on the same items.
    labels_a, labels_b: equal-length sequences of hashable labels (strings, ints, ...).
    p_o = fraction of items with equal labels; p_e = sum over labels l of
    freq_a(l) * freq_b(l); kappa = (p_o - p_e) / (1 - p_e).
    If p_e == 1 (both annotators always use the same single label) return 1.0.
    Raise ValueError for different lengths or empty input. Returns a float."""
    # TODO
    raise NotImplementedError
''', r'''
def cohens_kappa(labels_a, labels_b):
    """Cohen's kappa (see stub docstring)."""
    a, b = list(labels_a), list(labels_b)
    if len(a) != len(b) or not a:
        raise ValueError("need two non-empty label lists of equal length")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[l] * cb[l] for l in ca) / n ** 2
    if p_e == 1:
        return 1.0
    return (p_o - p_e) / (1 - p_e)
'''),
    code(r'''
# tests: a textbook 2x2 table computed by hand
#              B=yes  B=no
#   A=yes        20     5
#   A=no         10    15      p_o = 35/50 = 0.7, p_e = 0.5*0.6 + 0.5*0.4 = 0.5, kappa = 0.4
A = ["yes"] * 25 + ["no"] * 25
B = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
assert_close(cohens_kappa(A, B), 0.4)
assert_close(cohens_kappa(B, A), 0.4)
assert_close(cohens_kappa([1, 2, 3, 1], [1, 2, 3, 1]), 1.0)
assert_close(cohens_kappa(["x"] * 5, ["x"] * 5), 1.0)
assert_close(cohens_kappa(["a", "b"], ["b", "a"]), -1.0)
# 3 classes: compare with the confusion-matrix formula
rng0 = np.random.default_rng(0)
la = rng0.integers(0, 3, 400); lb = np.where(rng0.random(400) < 0.6, la, rng0.integers(0, 3, 400))
cm = np.zeros((3, 3)); np.add.at(cm, (la, lb), 1); cm /= cm.sum()
po, pe = np.trace(cm), cm.sum(1) @ cm.sum(0)
assert_close(cohens_kappa(la.tolist(), lb.tolist()), (po - pe) / (1 - pe))
indep = cohens_kappa(rng0.integers(0, 3, 20000).tolist(), rng0.integers(0, 3, 20000).tolist())
assert abs(indep) < 0.03
assert raises(cohens_kappa, [1, 2], [1]) and raises(cohens_kappa, [], [])
print("✅ cohens_kappa")
'''),

    # ------------------------------------------------------------------ 7. DATA HYGIENE
    md(r'''
## 7 · Data hygiene: normalisation, deduplication, contamination

**Interviewer:** *"Our model scores suspiciously well on a new benchmark. Check whether the test set leaked into the training data, and deduplicate the test set while you're at it."*

### Normalisation
Two strings should count as "the same text" when they differ only in formatting. A canonical form $\nu(s)$ makes this precise: $s\sim s' \iff \nu(s)=\nu(s')$. We use, in order: Unicode NFKC (maps full-width letters, ligatures, and decomposed accents to canonical code points), case folding (`"Straße".casefold() == "strasse"`, which `lower()` does not do), every non-alphanumeric character → space, collapse whitespace. Apply **the same** $\nu$ to train and eval.

### Exact dedup by hashing
1. Keep a set of $h(\nu(s))$ for a cryptographic hash $h$ (e.g. SHA-1, 20 bytes). Memory is $O(1)$ per item regardless of text length, membership tests are $O(1)$ expected.
2. Scan the texts in order and keep index $i$ iff its hash has not been seen: this keeps the **first** occurrence, so the output is deterministic.
3. Collisions: with a 160-bit hash the probability of any collision among $10^{9}$ texts is about $10^{18}/2^{161}\approx 10^{-31}$, negligible.
4. Near-duplicates (a changed word) need MinHash/LSH: the same idea with many hashes of n-gram sets.

### n-gram contamination
Let $\tau(s) = \nu(s).\text{split}()$ be the word tokens.
1. Training set of n-grams: $G = \bigcup_{d\in\text{train}} \{(\tau_i,\dots,\tau_{i+n-1}) : 0\le i\le |\tau(d)|-n\}$, built **per document**, so no n-gram spans two documents.
2. For an eval item $e$ with $m=|\tau(e)|\ge n$: $\text{score}(e) = \frac{1}{m-n+1}\sum_{i=0}^{m-n}\mathbb 1[(\tau_i..\tau_{i+n-1})\in G]$, the fraction of its n-gram **positions** found in training data. Items shorter than $n$ get 0.
3. Cost: building $G$ is $O(\sum_d |\tau(d)|\cdot n)$ time and memory (store hashes of n-grams to cut memory); scoring is $O(m\cdot n)$ per item.
4. Typical choices are $n = 8\ldots13$ words. Flag items above a threshold and report the score on the **clean** subset too: a large drop is evidence that contamination inflated the result.

🗣️ **How to say it in the interview**
> "I'd normalise both sides the same way, Unicode NFKC, case-fold, strip punctuation, collapse whitespace, then build a set of word n-grams from the training documents, one document at a time so n-grams don't cross document boundaries. For each test item I report the fraction of its n-grams that appear in training data, flag anything above a threshold, and re-evaluate on the clean subset; if the score drops a lot on the clean part, that's evidence of contamination."
'''),
    ex(r'''
def normalize_text(s):
    """Canonical form used for dedup and contamination checks, in this order:
    1. unicodedata.normalize("NFKC", s)
    2. str.casefold()
    3. replace every character that is not alphanumeric (str.isalnum() is False) by a space
    4. collapse runs of whitespace into single spaces and strip both ends
    Returns the normalised string ("" if nothing is left)."""
    # TODO
    raise NotImplementedError
''', r'''
def normalize_text(s):
    """NFKC + casefold + punctuation->space + whitespace collapse (see stub docstring)."""
    s = unicodedata.normalize("NFKC", s).casefold()
    s = "".join(ch if ch.isalnum() else " " for ch in s)
    return " ".join(s.split())
'''),
    code(r'''
# tests
assert normalize_text("Hello,   WORLD!!") == "hello world"
assert normalize_text("Ｆｕｌｌ-width ＡＢＣ") == "full width abc"       # full-width forms -> ASCII
assert normalize_text("Straße") == "strasse"                              # casefold, not lower
assert normalize_text("café au lait") == normalize_text("café au lait") == "café au lait"
assert normalize_text("x=1;\ty=2\n") == "x 1 y 2"
assert normalize_text(" ... ") == "" and normalize_text("") == ""
print("✅ normalize_text")
'''),
    ex(r'''
def dedup_indices(texts):
    """Indices of the texts to KEEP after exact deduplication on normalize_text(text):
    the first occurrence of every distinct normalised text, in increasing index order.
    (Texts that normalise to "" are duplicates of each other.) Use hashing of the normalised
    text so memory per item is constant. Returns a list of ints."""
    # TODO
    raise NotImplementedError
''', r'''
def dedup_indices(texts):
    """First occurrence of each distinct normalised text (see stub docstring)."""
    seen, keep = set(), []
    for i, t in enumerate(texts):
        h = hashlib.sha1(normalize_text(t).encode("utf-8")).digest()
        if h not in seen:
            seen.add(h)
            keep.append(i)
    return keep
'''),
    code(r'''
# tests
docs = ["Hello world", "hello, world!", "Other", "HELLO   WORLD", "other.", "", " ", "Hello worlds"]
assert list(dedup_indices(docs)) == [0, 2, 5, 7]
assert list(dedup_indices([])) == []
assert list(dedup_indices(["a", "b", "c"])) == [0, 1, 2]
print("✅ dedup_indices")
'''),
    ex(r'''
def ngram_contamination(eval_texts, train_texts, n=8):
    """For each eval text, the fraction of its word n-grams that occur in the training data.

    Tokens = normalize_text(text).split(). The training n-gram set contains every n
    consecutive tokens WITHIN each training text (n-grams never span two texts).
    For an eval text with m >= n tokens there are m - n + 1 n-gram positions; its score is
    (number of positions whose n-gram is in the training set) / (m - n + 1).
    An eval text with fewer than n tokens gets score 0.0.
    Returns a list of floats, one per eval text."""
    # TODO
    raise NotImplementedError
''', r'''
def ngram_contamination(eval_texts, train_texts, n=8):
    """Fraction of n-gram positions found in the training n-gram set (see stub docstring)."""
    train = set()
    for t in train_texts:
        toks = normalize_text(t).split()
        train.update(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))
    scores = []
    for t in eval_texts:
        toks = normalize_text(t).split()
        grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
        scores.append(sum(g in train for g in grams) / len(grams) if grams else 0.0)
    return scores
'''),
    code(r'''
# tests
train = ["The quick brown fox jumps over the lazy dog.", "Lorem ipsum dolor sit amet"]
evals = ["A quick brown fox jumps high", "completely unrelated text here", "lazy dog",
         "The QUICK brown, fox!", "dog lorem ipsum"]
# e0 trigrams: (a quick brown) no, (quick brown fox) yes, (brown fox jumps) yes, (fox jumps high) no -> 0.5
assert_close(ngram_contamination(evals, train, n=3), [0.5, 0.0, 0.0, 1.0, 0.0])   # e4 spans two train texts
assert_close(ngram_contamination(["x y x y x"], ["x y x"], n=3), [2 / 3])           # repeated n-grams count per position
assert_close(ngram_contamination(evals[:2], train, n=1), [4 / 6, 0.0])   # "a" and "high" unseen
assert list(ngram_contamination([], train, 3)) == []
print("✅ ngram_contamination")
'''),
    md(r'''
### ⚠️ Common pitfalls
- Normalising train and eval differently (or not at all).
- Concatenating all training documents into one token stream: n-grams that cross document boundaries create false matches.
- Python's built-in `hash()` for persistent dedup: it is salted per process for strings. Use `hashlib`.
- Deduplicating with a `set` of texts and then iterating over the set: the order (and which copy is kept) becomes arbitrary.
- Too small $n$: common phrases ("in the united states of") flag everything; too large: paraphrased leaks pass.
- Deduplicating the eval set but forgetting to deduplicate **between** the train and eval splits.
'''),

    # ------------------------------------------------------------------ 8. SEEDS
    md(r'''
## 8 · Multiple seeds: mean ± std, standard error, t-interval

**Interviewer:** *"Your new regulariser improves accuracy from 76.1 to 76.4. Convince me."*

### Setting and derivations
Training randomness (initialisation, data order, dropout, non-deterministic kernels) makes the final metric a random variable $X$ with mean $\mu$ and std $\sigma$. With $n$ independent seeds $x_1..x_n$:
1. Sample mean $\bar x$ and sample std $s=\sqrt{\frac1{n-1}\sum(x_i-\bar x)^2}$ (the $n-1$ makes $s^2$ unbiased for $\sigma^2$). $s$ answers "how different would my next single run be?"
2. $\operatorname{Var}(\bar x)=\sigma^2/n$ because the runs are independent, so the **standard error** of the mean is $\text{SE}=s/\sqrt n$. It answers "how precisely do I know $\mu$?"
3. If the $x_i$ are roughly normal, $(\bar x-\mu)/(s/\sqrt n)$ follows Student's $t$ with $n-1$ degrees of freedom (using $s$ instead of $\sigma$ adds uncertainty). The 95% interval is $\bar x \pm t_{0.975,\,n-1}\,\text{SE}$; with 3 seeds $t_{0.975,2}\approx4.30$, not 1.96.

### Why a single run is not enough
Compare methods A and B with one run each. The observed difference is $\Delta = (\mu_B-\mu_A) + (\varepsilon_B-\varepsilon_A)$ with noise std $\sigma\sqrt2$. If the true gain is $\delta=0.3$ and $\sigma=0.3$, then $P(\Delta<0) = \Phi(-\delta/(\sigma\sqrt2)) = \Phi(-0.71)\approx 24\%$: one run in four picks the wrong winner. With $n$ seeds per method the noise std is $\sigma\sqrt{2/n}$; pairing seeds (same seed, same data order for both methods) can shrink it further by the same covariance argument as in §3.

🗣️ **How to say it in the interview**
> "One run can't distinguish a 0.3-point improvement from seed noise, so I'd run both methods with, say, five seeds each, ideally the same seeds, and report mean plus or minus standard error with n. With so few runs the interval should use the t distribution, and I'd look at the per-seed paired differences rather than two overlapping error bars."
'''),
    ex(r'''
def seed_summary(values):
    """Summary of one metric across n >= 2 independent runs (seeds).
    Returns a dict with float values:
        "n": number of runs, "mean": sample mean, "std": sample standard deviation (ddof=1),
        "sem": std / sqrt(n),
        "ci_low", "ci_high": mean -/+ t_{0.975, n-1} * sem  (Student-t 95% interval,
                             scipy.stats.t.ppf(0.975, n - 1)).
    Raise ValueError if n < 2."""
    # TODO
    raise NotImplementedError
''', r'''
def seed_summary(values):
    """Mean, std, standard error and t-interval across seeds (see stub docstring)."""
    x = np.asarray(values, dtype=float).reshape(-1)
    n = len(x)
    if n < 2:
        raise ValueError("need at least two runs")
    mean, std = x.mean(), x.std(ddof=1)
    sem = std / math.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * sem
    return {"n": float(n), "mean": float(mean), "std": float(std), "sem": float(sem),
            "ci_low": float(mean - h), "ci_high": float(mean + h)}
'''),
    code(r'''
# tests
s = seed_summary([76.1, 76.5, 75.9])
assert set(s) == {"n", "mean", "std", "sem", "ci_low", "ci_high"}
assert_close(s["n"], 3); assert_close(s["mean"], 76.16666666666667)
assert_close(s["std"], np.std([76.1, 76.5, 75.9], ddof=1))
assert_close(s["sem"], s["std"] / math.sqrt(3))
assert_close(s["ci_high"] - s["mean"], 4.302652729911275 * s["sem"])
assert_close(s["mean"] - s["ci_low"], s["ci_high"] - s["mean"])
ref = stats.t.interval(0.95, 4, loc=np.mean([1, 2, 3, 4, 10]), scale=stats.sem([1, 2, 3, 4, 10]))
s5 = seed_summary(np.array([1, 2, 3, 4, 10]))
assert_close([s5["ci_low"], s5["ci_high"]], list(ref))
assert raises(seed_summary, [1.0])
print("✅ seed_summary")
'''),
    code(r'''
# worked example: how often does ONE run per method pick the wrong winner?
rng0 = np.random.default_rng(0)
true_a, true_b, seed_sd = 76.1, 76.4, 0.3                 # B is truly better by 0.3
single = rng0.normal(true_a, seed_sd, 10000) > rng0.normal(true_b, seed_sd, 10000)
print(f"one run each: wrong winner {single.mean():.1%} of the time")
for n in (3, 5, 10):
    wrong = (rng0.normal(true_a, seed_sd, (10000, n)).mean(1) > rng0.normal(true_b, seed_sd, (10000, n)).mean(1)).mean()
    print(f"{n:2d} seeds each: wrong winner {wrong:.1%} of the time")
'''),
    md(r'''
### ⚠️ Common pitfalls
- Reporting the best seed (or the best checkpoint chosen on the test set).
- Using `np.std` default ddof=0 for a handful of runs (underestimates the spread), or quoting std when you mean standard error (or vice versa) without saying which.
- 1.96 instead of the t quantile for $n=3$.
- Tuning the new method's hyper-parameters more than the baseline's, then comparing single runs.
- Different seeds for different methods when the seeds could be shared (losing the pairing).
'''),

    # ------------------------------------------------------------------ 9. STAGED
    md(r'''
## 9 · Staged interview: pass@k → with confidence intervals → compare two models fairly

**Interviewer:** *"Compute pass@10 for this code model."* (you write §1)

**Follow-up 1:** *"Now give me a 95% confidence interval."*
The independent unit is the **problem**. Compute each problem's unbiased pass@k estimate once, then bootstrap the mean over problems. (Resampling the n samples within a problem as well is possible, a two-level bootstrap, but the problem-level variance usually dominates.)

**Follow-up 2:** *"Model B gets 2 points more. Is it better? Compare them fairly."*
Fair means: same problems, same n, same sampling settings (temperature, top-p, max tokens, stop sequences, prompt template), same test harness and timeouts, and a **paired** analysis: resample the problem indices once per replicate and compute the difference of the two pass@k means on the same resample.

🗣️ **How to say it in the interview**
> "For the interval I treat problems as the sampling unit: I compute the unbiased pass@k per problem once and bootstrap the mean over problems, which is cheap because the expensive part isn't redone. To compare two models I make sure they ran on the same problems with the same number of samples and the same decoding settings, and then do a paired bootstrap: the same resampled problem indices for both models, so the shared problem difficulty cancels. If the interval of the difference excludes zero, I'd call it a real improvement, and I'd mention the effect size, not just significance."
'''),
    ex(r'''
def pass_at_k_bootstrap(n, c, k, n_boot=2000, alpha=0.05, rng=None):
    """pass@k over a benchmark with a percentile bootstrap CI over PROBLEMS.

    n: int or per-problem array of sample counts; c: per-problem correct counts; k: int.
    point = mean over problems of pass_at_k(n_i, c_i, k) (as mean_pass_at_k).
    Each bootstrap replicate resamples problems with replacement; lo, hi are the alpha/2
    and 1 - alpha/2 quantiles of the replicate means.
    Hint: compute each problem's estimate once, then bootstrap those numbers.
    rng: numpy.random.Generator for all randomness (None -> np.random.default_rng(0)).
    Returns (point, lo, hi)."""
    # TODO
    raise NotImplementedError
''', r'''
def pass_at_k_bootstrap(n, c, k, n_boot=2000, alpha=0.05, rng=None):
    """Problem-level bootstrap CI for pass@k (see stub docstring)."""
    c = np.asarray(c, dtype=int).reshape(-1)
    n = np.broadcast_to(np.asarray(n, dtype=int), c.shape)
    per_problem = np.array([pass_at_k(int(ni), int(ci), k) for ni, ci in zip(n, c)])
    return bootstrap_ci(per_problem, n_boot, alpha, rng)
'''),
    code(r'''
# tests: point estimate, reproducibility, width ~ 1/sqrt(#problems)
def simulate_code_model(n_problems, n_samples, shift=0.0, seed=0, base_logit=None):
    r = np.random.default_rng(seed)
    if base_logit is None:
        base_logit = r.normal(-1.0, 2.0, n_problems)           # per-problem difficulty
    p = special.expit(base_logit + shift)
    return r.binomial(n_samples, p), base_logit

c_small, _ = simulate_code_model(100, 50, seed=1)
c_big, _ = simulate_code_model(400, 50, seed=2)
pt, lo, hi = pass_at_k_bootstrap(50, c_small, 10, 2000, 0.05, np.random.default_rng(0))
assert_close(pt, mean_pass_at_k(50, c_small, 10))
assert lo < pt < hi
assert same_values(list(pass_at_k_bootstrap(50, c_small, 10, 2000, 0.05, np.random.default_rng(0))), [pt, lo, hi])
_, lo4, hi4 = pass_at_k_bootstrap(50, c_big, 10, 2000, 0.05, np.random.default_rng(0))
ratio = (hi - lo) / (hi4 - lo4)
assert 1.5 < ratio < 2.7, f"4x more problems should roughly halve the width, ratio={ratio:.2f}"
pt_var, _, _ = pass_at_k_bootstrap(np.full(100, 50), c_small, 10, 200, 0.05, np.random.default_rng(0))
assert_close(pt_var, pt)
print(f"✅ pass_at_k_bootstrap  pass@10 = {pt:.3f} [{lo:.3f}, {hi:.3f}] on 100 problems")
'''),
    ex(r'''
def paired_pass_at_k_diff(n, c_a, c_b, k, n_boot=2000, alpha=0.05, rng=None):
    """Paired comparison of pass@k for models A and B evaluated on the SAME problems with
    the same per-problem sample counts n (int or per-problem array).
    diff = mean_i pass_at_k(n_i, c_a[i], k) - mean_i pass_at_k(n_i, c_b[i], k).
    Each bootstrap replicate resamples problem indices with replacement and uses the SAME
    indices for both models; lo, hi are the alpha/2 and 1 - alpha/2 quantiles of the
    replicate differences. Raise ValueError if c_a and c_b have different lengths.
    rng: numpy.random.Generator for all randomness (None -> np.random.default_rng(0)).
    Returns (diff, lo, hi)."""
    # TODO
    raise NotImplementedError
''', r'''
def paired_pass_at_k_diff(n, c_a, c_b, k, n_boot=2000, alpha=0.05, rng=None):
    """Paired problem-level bootstrap of a pass@k difference (see stub docstring)."""
    c_a = np.asarray(c_a, dtype=int).reshape(-1)
    c_b = np.asarray(c_b, dtype=int).reshape(-1)
    if c_a.shape != c_b.shape:
        raise ValueError("models must be evaluated on the same problems")
    n = np.broadcast_to(np.asarray(n, dtype=int), c_a.shape)
    pa = np.array([pass_at_k(int(ni), int(ci), k) for ni, ci in zip(n, c_a)])
    pb = np.array([pass_at_k(int(ni), int(ci), k) for ni, ci in zip(n, c_b)])
    return paired_bootstrap_diff(pa, pb, n_boot, alpha, rng)
'''),
    code(r'''
# tests: B is a slightly better model on the same problems (shared difficulty)
n_prob, n_samp, k = 300, 40, 5
c_A, difficulty = simulate_code_model(n_prob, n_samp, shift=0.0, seed=10)
c_B, _ = simulate_code_model(n_prob, n_samp, shift=0.4, seed=11, base_logit=difficulty)
d, lo, hi = paired_pass_at_k_diff(n_samp, c_B, c_A, k, 2000, 0.05, np.random.default_rng(0))
assert_close(d, mean_pass_at_k(n_samp, c_B, k) - mean_pass_at_k(n_samp, c_A, k))
assert lo <= d <= hi and lo > 0, "B should be significantly better on this simulated benchmark"
assert same_values(list(paired_pass_at_k_diff(n_samp, c_B, c_A, k, 2000, 0.05, np.random.default_rng(0))), [d, lo, hi])
# the unpaired view (two independent intervals) is far wider and would not detect the gain
_, la, ha = pass_at_k_bootstrap(n_samp, c_A, k, 2000, 0.05, np.random.default_rng(1))
_, lb, hb = pass_at_k_bootstrap(n_samp, c_B, k, 2000, 0.05, np.random.default_rng(2))
print(f"A: [{la:.3f}, {ha:.3f}]  B: [{lb:.3f}, {hb:.3f}]  overlap: {hb > la and ha > lb}")
print(f"paired difference B - A = {d:.3f} [{lo:.3f}, {hi:.3f}]")
assert hi - lo < 0.6 * ((ha - la) + (hb - lb)) / 2 * math.sqrt(2)
d0 = paired_pass_at_k_diff(n_samp, c_A, c_A, k, 500, 0.05, np.random.default_rng(0))
assert same_values(list(d0), [0.0, 0.0, 0.0])
assert raises(paired_pass_at_k_diff, n_samp, c_A, c_B[:-1], k)
print("✅ paired_pass_at_k_diff")
'''),
    md(r'''
### Summary: what to check before you trust an evaluation number

| Question | Check |
|---|---|
| Is the metric computed on the right tokens/items? | shift, prompt/padding masks, denominators = scored units |
| Is the aggregation stated? | token-weighted vs sequence mean, micro vs macro average |
| Is the estimator unbiased / stable? | pass@k product form, log-space, no huge binomials |
| How noisy is it? | bootstrap over the independent unit; report n |
| Is a difference real? | paired bootstrap / McNemar on the same items; several seeds |
| Is the model's confidence meaningful? | ECE with stated bins, NLL, reliability diagram, temperature on a held-out split |
| Is the test set clean? | normalised dedup, n-gram overlap with training data, clean-subset score |
'''),
    md(r'''
## Interview follow-up Q&A

<details><summary>1. Why not estimate pass@k by drawing exactly k samples per problem?</summary>

It is unbiased, but each problem contributes a single Bernoulli outcome, so the variance is large; and you need a separate set of samples for every k. Drawing $n \gg k$ samples once and using $1-\binom{n-c}{k}/\binom{n}{k}$ gives an unbiased estimate for every $k \le n$ from the same samples with much lower variance (it averages over all $\binom{n}{k}$ subsets).
</details>

<details><summary>2. pass@1 with temperature 0.8 and n = 20 vs pass@1 with greedy decoding: which should I report?</summary>

They measure different things. Greedy pass@1 is a single deterministic sample (no sampling variance within a problem, but it reflects one decoding mode). Sampled pass@1 $= \bar c/n$ estimates the expected success of one random sample at that temperature. Large-k numbers need sampling (and usually a higher temperature for diversity). Report the decoding settings with the number and keep them identical across models.
</details>

<details><summary>3. A batch has sequences of length 10 and 1000. Which perplexity do you report and how do you aggregate across batches?</summary>

Usually the token-weighted (corpus) perplexity: accumulate the **sum of NLL** and the **number of scored tokens** over all batches and exponentiate once at the end. Averaging per-batch perplexities (or per-sequence ones) weights short sequences or small batches too much, and averaging exponentiated values is also not the same as exponentiating the average NLL.
</details>

<details><summary>4. Why do overlapping confidence intervals not imply "no significant difference"?</summary>

Two separate intervals ignore the correlation between the two models' per-item scores. On the same items, $\operatorname{Var}(\bar a - \bar b) = \operatorname{Var}\bar a + \operatorname{Var}\bar b - 2\operatorname{Cov}$, and the covariance is large because both models find the same items easy or hard. A paired bootstrap or McNemar test uses that and can detect differences much smaller than the width of either interval. (Even for independent samples, two 95% intervals can overlap while the difference is significant at 5%.)
</details>

<details><summary>5. When is the percentile bootstrap unreliable?</summary>

With very few independent units (e.g. 20 problems), for statistics dominated by rare events (accuracy near 0 or 1, extreme quantiles), and with dependent data resampled at the wrong level (questions sharing a passage, multiple turns of one dialogue). Fixes: resample clusters, use BCa intervals, or exact methods (Clopper–Pearson for a proportion, McNemar for paired 0/1).
</details>

<details><summary>6. Does temperature scaling help with distribution shift?</summary>

Only partially. $T$ is fitted on the calibration distribution; under shift, models typically become more over-confident and the fitted $T$ is too small. Temperature scaling also cannot fix per-class or per-input miscalibration because it has one parameter. Alternatives: vector/matrix scaling, ensembles, fitting $T$ on data closer to the target distribution, or label-smoothing-style training changes.
</details>

<details><summary>7. What are the weaknesses of ECE?</summary>

It depends on the number and type of bins; it is biased upward for small samples (even a calibrated model has ECE > 0 from noise); it only looks at the top-label confidence; and it can be small for a useless model. Report it with NLL or the Brier score (proper scoring rules), the reliability diagram, and preferably the equal-mass variant or a debiased estimator.
</details>

<details><summary>8. How does Elo relate to Bradley–Terry, and why do leaderboards prefer a batch BT fit?</summary>

Elo's expected score $1/(1+10^{(R_B-R_A)/400})$ is the BT win probability with $\theta = R \ln 10/400$, and the Elo update is one stochastic gradient step of the BT log-likelihood with step size $K$. Online Elo depends on the order of games and keeps fluctuating with constant $K$; with a fixed set of votes the batch MLE (plus bootstrap intervals over votes) is order-independent and statistically efficient.
</details>

<details><summary>9. Kappa is low although agreement is 95%. How is that possible?</summary>

If one label is very common, chance agreement $p_e$ is already close to 0.95, so the improvement over chance is small (the "kappa paradox"). Report the confusion matrix and per-class agreement, or statistics like Gwet's AC1 / Krippendorff's alpha, and consider whether the task actually has enough positive examples to measure agreement on them.
</details>

<details><summary>10. How many seeds are enough?</summary>

Enough that the standard error of the difference you claim is small compared with the difference itself. Estimate the seed-to-seed std $s$ from a pilot (3–5 runs); to detect a difference $\delta$ with paired seeds you need roughly $n \gtrsim (2.8\,s_d/\delta)^2$ where $s_d$ is the std of per-seed differences (about 80% power at 5% level). For expensive models, use the same seeds for both methods and also report evaluation-set bootstrap intervals, since both sources of noise matter.
</details>
'''),
]
