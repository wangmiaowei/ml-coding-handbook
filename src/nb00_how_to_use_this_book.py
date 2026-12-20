from build import md, code, ex

CELLS = [
    md(r'''
# 00 · How to Use This Book

**ML Coding Handbook** is a hands-on textbook for the *ML coding* rounds used by research labs and ML teams: a 45–60 minute live session where you implement a familiar ML operation (or a small practical system) from first principles, test it, explain it out loud, and adapt it when the interviewer changes the constraints.

Every chapter is a Jupyter notebook in two versions:
- `notebooks/XX_name.ipynb` — the **practice** version: explanations, worked examples, and exercises whose bodies are `raise NotImplementedError`, each followed by a test cell.
- `solutions/XX_name_solutions.ipynb` — the **reference** version: same notebook with every exercise solved (every test passes).

**Learning goals of this chapter**
1. Understand what these rounds measure and how a typical question escalates.
2. Learn a repeatable answer framework (clarify → plan → simple correct code → tests → follow-ups).
3. Know how the tests in this book work, and pick a study track.

**Estimated time:** 30 minutes.
'''),
    md(r'''
## 1. What the ML coding round measures

| What they look for | What it means in practice | Where it is trained |
|---|---|---|
| Structured problem solving | restate the task, confirm shapes and assumptions, propose a plan before coding | every chapter, 🗣️ blocks |
| Correct, readable code | small functions, shape comments, no premature optimisation | every chapter |
| Tensor fluency | broadcasting, reductions with `keepdim`, `reshape` vs `permute`, `gather`/`scatter`, `einsum` | 01, 02 |
| Numerical behaviour | stable softmax/logsumexp, variance, eps, fp16 overflow, fully-masked rows | 03, 07, 10 |
| Building blocks from first principles | BatchNorm/LayerNorm, attention, conv, backward passes, optimizers | 04, 07–10, 14 |
| Testing your own code | hand-computed tiny cases, reference comparisons, property tests, edge cases | every test cell |
| Responding to changing constraints | "now make it masked / batched / causal / streaming / distributed / differentiable" | escalation ladders (§4), 29 |
| Practical engineering | stateful systems with growing specs, concurrency, iterators, parsers | 25–27 |
| Communication | narrate while coding, keep talking when stuck | 🗣️ blocks, 29 |

It is **not** a LeetCode contest: the problems are ML-flavoured and judged on reasoning, correctness and communication.
'''),
    md(r'''
## 2. The 30 chapters

| Part | Chapter | Topic |
|---|---|---|
| **I. Tensors & numerics** | 01 | Tensor fundamentals: broadcasting, reductions, views, indexing, einsum |
| | 02 | Tensor puzzles (broadcasting-only drills) |
| | 03 | Numerics, softmax & losses |
| **II. Learning machinery** | 04 | Backprop, autograd & training loops |
| | 05 | Classic ML from scratch |
| | 06 | ML-flavoured algorithms (k-means, NMS, AUC, beam search, …) |
| **III. Core layers** | 07 | BatchNorm deep dive (forward, running stats, backward, variants) |
| | 08 | Normalization family (LayerNorm, GroupNorm, RMSNorm, AdaLN) |
| | 09 | Convolution, pooling & video tensors |
| **IV. Attention & language models** | 10 | Attention & Transformer |
| | 11 | Vision & video transformers (ViT, MAE, Swin, DiT, space-time attention) |
| | 12 | Sequence models, state-space models & retrieval |
| | 13 | Build a GPT from scratch |
| | 14 | Autograd engine, quantization & decoding primitives |
| | 15 | LLM serving systems (continuous batching, paged KV cache, prefix caching) |
| **V. Vision & geometry** | 16 | Vision ops (sampling, warping, ROI Align, filters, metrics) |
| | 17 | Image rotation & geometric transforms |
| | 18 | Geometry, 3D/4D & physics coding |
| | 19 | From histograms to differentiable distribution losses |
| **VI. Generative models** | 20 | Diffusion, flow matching & video world models |
| | 21 | Generative model building blocks (VAE, VQ, GAN, FID) |
| | 22 | Project: train a diffusion model, inpaint, and score-distil |
| **VII. Scale & evaluation** | 23 | Training engineering & post-training losses |
| | 24 | Evaluation & experiment code |
| **VIII. Practical engineering** | 25 | Stateful systems with progressive specs |
| | 26 | Concurrency, batching & rate limiting |
| | 27 | Iterators, parsers & dependency graphs |
| **IX. Practice** | 28 | Debugging drills |
| | 29 | Mock interviews (timed, with a scoring rubric) |

`STUDY_PLANS.md` has 3-day, 1-week and 3-week tracks; `COVERAGE.md` maps commonly reported question types to chapters.
'''),
    md(r'''
## 3. The answer framework (memorise this)

1. **Restate & clarify** (2–4 min): input/output shapes and dtypes, train vs eval, which libraries are allowed, whether a backward pass is needed, edge cases the interviewer cares about.
2. **Plan** (2–3 min): the algorithm, the axes you reduce over, complexity, the tricky parts.
3. **Simple correct code first**: the most direct version (loops are fine), with shapes in comments.
4. **Test**: a hand-computed 2×2 example → a reference implementation → property tests (invariances, sums to zero, causality) → edge cases.
5. **Improve / follow-ups**: vectorise, stabilise numerically, reduce memory, handle the new constraint.

🗣️ *"Let me restate the problem and confirm shapes first. My plan is X; the tricky parts are A and B. I'll write a simple correct version, test it on a tiny example, and then handle edge cases."*
'''),
    md(r'''
## 4. Questions escalate: learn the ladders

Interviewers start simple and keep adding constraints. Each time, say what changed, what that means for the statistics / indices / memory, then make the smallest code change and add a test.

| Starting point | Typical escalation | Chapter |
|---|---|---|
| BatchNorm forward | `(N,C,*)` → running stats / eval → **backward by hand** → masked inputs → multi-GPU statistics → fold into conv → fp16 | 07 |
| Softmax / cross-entropy | stable → hand-written gradient → `ignore_index` → label smoothing → train a classifier | 03, 29 |
| Attention | causal mask → padding mask (fully-masked rows) → multi-head → KV cache → frame-causal (video) → sliding window → online softmax | 10, 29 |
| Rotate an image by θ | nearest with inverse mapping → bilinear → expanded canvas → per-sample angles in a batch → differentiable in θ → rotate boxes | 17 |
| Probability histogram | joint histogram / mutual information → "can it be a loss?" (no: zero gradient) → Gaussian soft histogram → KDE → Wasserstein / MMD → train a model | 19 |
| Conv2d | stride/padding/dilation → im2col → backward → causal 3D conv for video | 09, 29 |
| Optical-flow warp | bilinear gather by hand → occlusion mask → flow upsampling | 16, 29 |
| Diffusion forward process | loss → sampling → classifier-free guidance → inpainting → score distillation → few-step | 20–22 |
| k-means | vectorised → empty clusters → k-means++ → data that does not fit in memory | 06, 29 |
| Key-value store | get/set → TTL → point-in-time reads → transactions → backups | 25 |
| Web crawler | sequential → threads → asyncio → rate limit → retries | 26 |
| GPT | forward → training loop → sampling → KV cache → batched left-padded generation | 13 |
'''),
    md(r'''
## 5. How the tests work (and why your style does not matter)

The second cell of every chapter defines a few helpers:

| Helper | Use |
|---|---|
| `assert_close(actual, expected, rtol=None, atol=None)` | values within tolerance |
| `is_close(...)` | the same check as a boolean |
| `same_values(actual, expected)` | exact equality of values |
| `assert_shape(x, shape)` | shape check |

They compare **values only**: a torch tensor, a NumPy array, a list or a Python number all work; float32 vs float64 does not matter (tolerances follow the least precise dtype); loops vs vectorised code does not matter. Tests never inspect your source code or depend on private details such as how you structure a cache. When a test fails, the message tells you where and by how much.

**How to work through a chapter:** read the explanation → implement the stub → run the test cell right after it → only open `solutions/` after being stuck for ~15 minutes → the next day, rewrite the core exercises from a blank cell with a timer.
'''),
    code(r'''
# Environment check: torch is all you need (CPU is enough; every chapter runs in seconds to a few minutes)
import sys, torch, numpy as np
print("python", sys.version.split()[0], "| torch", torch.__version__, "| numpy", np.__version__)
print("CUDA available:", torch.cuda.is_available())
'''),
    md(r'''
## 6. Warm-up: a numerically stable softmax in 5 minutes (say it out loud)

🗣️ *"I'll subtract the row-wise max before exponentiating. Softmax is invariant to adding a constant per row, so the result is unchanged, but now the largest exponent is exp(0) = 1 and nothing overflows. I keep the reduced dimension so it broadcasts back."*
'''),
    ex(r'''
def softmax(x, dim=-1):
    """Numerically stable softmax along `dim`. x: tensor of any shape."""
    # TODO
    raise NotImplementedError
''', r'''
def softmax(x, dim=-1):
    """Numerically stable softmax along `dim`. x: tensor of any shape."""
    z = x - x.amax(dim=dim, keepdim=True)
    e = z.exp()
    return e / e.sum(dim=dim, keepdim=True)
'''),
    code(r'''
x = torch.tensor([[1000.0, 1001.0, 1002.0], [-5.0, 0.0, 5.0]])
assert_close(softmax(x), torch.softmax(x, -1))
assert_close(softmax(x, dim=0), torch.softmax(x, 0))
assert torch.isfinite(torch.as_tensor(softmax(x))).all(), "overflow: subtract the max first"
print("✅ warm-up done — continue with 01_tensor_fundamentals")
'''),
    md(r'''
## 7. Further practice outside this book

- Tensor Puzzles (Sasha Rush): https://github.com/srush/Tensor-Puzzles
- Neural Networks: Zero to Hero (Andrej Karpathy), especially the BatchNorm and "backprop ninja" lectures: https://github.com/karpathy/nn-zero-to-hero
- CS231n assignments (BatchNorm/LayerNorm forward and backward): https://cs231n.github.io/
- Deep-ML problem sets (browser-graded): https://www.deep-ml.com/problems — see `EXTERNAL_PRACTICE.md` for a chapter mapping
- The Annotated Transformer: http://nlp.seas.harvard.edu/annotated-transformer/
- nanoGPT: https://github.com/karpathy/nanoGPT
'''),
]
