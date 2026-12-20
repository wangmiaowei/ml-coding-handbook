from build import md, code, ex

CELLS = [
    md(r'''
# 28 · Debugging Drills ("find the bug" training)

**Learning goals**
- A common interview format hands you a piece of PyTorch code that **runs but gives wrong results** and asks you to locate and fix the bug. What is tested: shape / broadcasting / reduction axis / numerical stability / autograd / train-vs-eval / data handling
- Build a fixed debugging routine, rather than just staring at the code

**Estimated time**: 2 hours (15 drills, 5–8 minutes each; try to find the bug yourself first, then expand `<details>`)

**Structure of each drill**
1. 📋 Describe the intended behavior
2. 🐛 A buggy implementation that **runs** + a demo (prints `❌ bug visible: ...`)
3. ✍️ Practice cell: `# TODO: fix the function below` — modify it
4. ✅ Test cell: fails until you fix it. The tests check behaviour, so any correct fix passes, not only the reference one
5. 💡 `<details>`: explanation of the bug + how to spot it quickly

## 🔍 General debugging checklist (do it while narrating in the interview)
1. **Print shapes** at every step — especially after reductions and broadcasting
2. Use **non-square, small** inputs (B≠C≠T); square inputs hide axis mistakes
3. Check **invariants**: probability rows sum to 1, normalized output has mean≈0/var≈1, causal output does not depend on the future
4. Cross-check against a **reference** (`F.*` / `nn.*` / naive loop); for gradients use float64 + autograd / gradcheck
5. Check **mode & state**: `train()/eval()`, `zero_grad`, `no_grad`, in-place ops, `.item()/.detach()`
6. Check **dtype**: integer division, uint8 overflow, fp16 range

> 🗣️ **How to say it in the interview**: "Before reading the code line by line, let me write a tiny check that exposes the wrong behavior, so I know when I've fixed it. I'll use non-square shapes so that any axis mix-up shows up as a shape error or a failed invariant."
'''),
    code(r'''
import math
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
print("torch", torch.__version__)

def report(ok, what):
    print(("✅ looks fine: " if ok else "❌ bug visible: ") + what)
'''),

    # ================================================================== D1
    md(r'''
## Drill 1 · Softmax over the wrong dim

📋 **Intended**: `predict_proba(logits)`, `logits: (B, C)` → each **row** is a probability distribution (row sums to 1), and it must not overflow for large logits (e.g. 1000).
'''),
    code(r'''
# 🐛 buggy version + demo
def predict_proba(logits):
    """logits: (B, C) -> probs (B, C); each ROW sums to 1; numerically stable for large logits."""
    e = torch.exp(logits)
    return e / e.sum(dim=0, keepdim=True)

logits = torch.randn(4, 3)
p = predict_proba(logits)
report(torch.allclose(p.sum(-1), torch.ones(4)), f"row sums = {p.sum(-1).tolist()}")
report(not torch.isnan(predict_proba(torch.tensor([[1000.0, 0.0], [0.0, 1.0]]))).any(), "large logits -> NaN?")
'''),
    ex(r'''
# TODO: fix the function below
def predict_proba(logits):
    """logits: (B, C) -> probs (B, C); each ROW sums to 1; numerically stable for large logits."""
    e = torch.exp(logits)
    return e / e.sum(dim=0, keepdim=True)
''', r'''
def predict_proba(logits):
    """logits: (B, C) -> probs (B, C); each ROW sums to 1; numerically stable for large logits."""
    z = logits - logits.amax(dim=-1, keepdim=True)     # max-subtraction: exp never overflows
    e = torch.exp(z)
    return e / e.sum(dim=-1, keepdim=True)
'''),
    code(r'''
# tests
x = torch.randn(5, 7)
assert_close(predict_proba(x), F.softmax(x, dim=-1))
assert_close(predict_proba(x).sum(-1), torch.ones(5))
big = torch.tensor([[1000.0, 0.0, -1000.0], [5.0, 5.0, 5.0]])
assert_close(predict_proba(big), F.softmax(big, -1))
assert_close(predict_proba(torch.randn(1, 4)).sum(), 1.0)     # B = 1
print("✅ Drill 1 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Bug 1 (mechanism)**: with `dim=0` the code computes $p_{bc} = e^{z_{bc}}/\sum_{b'} e^{z_{b'c}}$: each **column** (one class across the batch) sums to 1, and a row sum $\sum_c p_{bc}$ is an arbitrary positive number. Nothing fails because both $(B, C)$ and the broadcast `(1, C)` are valid shapes. The class dimension for classification is the last one → `dim=-1`. (With $B = C$, or $B = 1$ where every entry becomes 1, the bug is even harder to see.)
- **Bug 2 (mechanism)**: float32 can represent numbers up to $\approx 3.4\times10^{38}$, so `exp(z)` overflows to `inf` for $z > \ln(3.4\times10^{38}) \approx 88.7$. Then `inf / inf = NaN` for the overflowing entry and `finite / inf = 0` for the others. In the demo the logit 1000 sits in a column with a 0, so that column becomes `[NaN, 0]`.
- **Why subtracting the row max is exact and safe.** For any constant $m$, $\frac{e^{z_i-m}}{\sum_j e^{z_j-m}} = \frac{e^{-m}e^{z_i}}{e^{-m}\sum_j e^{z_j}} = \frac{e^{z_i}}{\sum_j e^{z_j}}$, so the result is mathematically unchanged. With $m = \max_j z_j$ every exponent is $\le 0$, so no term overflows, and the largest term is exactly $e^0 = 1$, so the denominator is $\ge 1$ (no division by 0). Terms that underflow to 0 are smaller than $10^{-38}$ relative to the max term and could not change the rounded result anyway.
- **How to spot it quickly**: check the invariant `p.sum(-1) == 1`; use inputs with B≠C; feed in one very large logit.
- Habit: always write `dim=-1` rather than relying on the default; `F.softmax` without `dim` emits a deprecation warning precisely because of this pitfall.
</details>
'''),

    # ================================================================== D2
    md(r'''
## Drill 2 · BatchNorm2d: wrong reduction axis + unbiased variance

📋 **Intended**: `batchnorm2d_train(x, gamma, beta)`, `x: (N, C, H, W)`, **per-channel** statistics (mean / **biased** var over `(N, H, W)`); the result should match `F.batch_norm(..., training=True)`.
'''),
    code(r'''
# 🐛 buggy version + demo
def batchnorm2d_train(x, gamma, beta, eps=1e-5):
    """x: (N, C, H, W); gamma, beta: (C,). Per-channel stats over (N, H, W), biased variance."""
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, keepdim=True)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return gamma.view(1, -1, 1, 1) * x_hat + beta.view(1, -1, 1, 1)

x = torch.randn(4, 3, 5, 6) * 3 + 2
gamma, beta = torch.rand(3) + 0.5, torch.randn(3)
ref = F.batch_norm(x, None, None, gamma, beta, training=True, eps=1e-5)
out = batchnorm2d_train(x, gamma, beta)
report(torch.allclose(out, ref, atol=1e-5), f"max |out - ref| = {(out - ref).abs().max():.3f}")
xh = (out - beta.view(1, -1, 1, 1)) / gamma.view(1, -1, 1, 1)
report(torch.allclose(xh.mean((0, 2, 3)), torch.zeros(3), atol=1e-5), f"per-channel mean of x_hat = {xh.mean((0, 2, 3)).tolist()}")
'''),
    ex(r'''
# TODO: fix the function below
def batchnorm2d_train(x, gamma, beta, eps=1e-5):
    """x: (N, C, H, W); gamma, beta: (C,). Per-channel stats over (N, H, W), biased variance."""
    mean = x.mean(dim=1, keepdim=True)
    var = x.var(dim=1, keepdim=True)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return gamma.view(1, -1, 1, 1) * x_hat + beta.view(1, -1, 1, 1)
''', r'''
def batchnorm2d_train(x, gamma, beta, eps=1e-5):
    """x: (N, C, H, W); gamma, beta: (C,). Per-channel stats over (N, H, W), biased variance."""
    mean = x.mean(dim=(0, 2, 3), keepdim=True)                    # (1, C, 1, 1)
    var = x.var(dim=(0, 2, 3), keepdim=True, unbiased=False)      # biased, as BN uses for normalization
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return gamma.view(1, -1, 1, 1) * x_hat + beta.view(1, -1, 1, 1)
'''),
    code(r'''
# tests
for shape in [(4, 3, 5, 6), (2, 5, 1, 1), (8, 2, 3, 3)]:
    x = torch.randn(*shape, dtype=torch.float64) * 3 + 2
    C = shape[1]; gamma = torch.rand(C, dtype=torch.float64) + 0.5; beta = torch.randn(C, dtype=torch.float64)
    ref = F.batch_norm(x, None, None, gamma, beta, training=True, eps=1e-5)
    assert_close(batchnorm2d_train(x, gamma, beta), ref), shape
print("✅ Drill 2 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Bug 1 (mechanism)**: `x.mean(dim=1, keepdim=True)` has shape `(N, 1, H, W)`: one mean **per pixel, across channels**. Broadcasting it against `(N, C, H, W)` raises no error, so each pixel's channel vector is standardized (a per-position normalization over channels, close to a LayerNorm over C), not each channel. Hence the $C$ values at any one pixel have mean 0 after normalization, but a single channel over $(N,H,W)$ does not, which is exactly what the second demo line shows. BN wants **one** statistic per channel, $\mu_c = \frac1m\sum_{n,h,w}x_{nchw}$ with $m = NHW$, i.e. reduce over `(0, 2, 3)`, giving shape `(1, C, 1, 1)`.
- **Bug 2 (mechanism)**: `torch.var` defaults to the unbiased estimator $\frac{1}{m-1}\sum(x-\mu)^2$. BN normalizes with the biased one, $\frac1m\sum(x-\mu)^2$ (it is the exact variance of the values being normalized, so the output has variance exactly $\frac{\sigma^2}{\sigma^2+\varepsilon}\approx 1$); only the **running_var update** uses the unbiased one (an estimate of the population variance for eval mode). The two differ by the factor $\frac{m}{m-1}$, so the output is too small by $\sqrt{(m-1)/m}$: negligible for $m = 1000$, but a factor $1/\sqrt 2$ in std (2 in variance) at $m = 2$. In the buggy code $m = C = 3$, i.e. a 1.5x variance error on top of Bug 1.
- **How to spot it quickly**: check the shapes of `mean`/`var` — they should be `(1, C, 1, 1)`, whereas the buggy version gives `(N, 1, H, W)`; check that each output channel has mean≈β and std≈γ.
- Memory aid: BN reduces over `(N,H,W)`; LayerNorm reduces over the last few dims; InstanceNorm reduces over `(H,W)`; GroupNorm reduces over `(C/G, H, W)`.
</details>
'''),

    # ================================================================== D3
    md(r'''
## Drill 3 · Forgetting `model.eval()` at inference

📋 **Intended**: `predict(model, x)` does **deterministic inference**: the same input gives the same output; one sample's prediction **does not depend on the other samples in the batch**; BN running stats are not modified; and the model's original train/eval mode is restored afterwards.
'''),
    code(r'''
# 🐛 buggy version + demo
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(4, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Dropout(0.5), nn.Linear(16, 3))

    def forward(self, x):
        return self.body(x)

def predict(model, x):
    """Deterministic inference; per-sample outputs independent of batch; restores previous mode."""
    with torch.no_grad():
        return model(x)

torch.manual_seed(0)
net = Net()                          # freshly constructed modules are in train mode
for _ in range(20):                  # pretend we trained: populate running stats
    net(torch.randn(32, 4) * 2 + 1)
x = torch.randn(10, 4)
a, b = predict(net, x), predict(net, x)
report(torch.allclose(a, b), "same input twice -> same output?")
report(torch.allclose(predict(net, x[:5])[0], predict(net, x)[0], atol=1e-6), "row 0 independent of the rest of the batch?")
'''),
    ex(r'''
# TODO: fix the function below
def predict(model, x):
    """Deterministic inference; per-sample outputs independent of batch; restores previous mode."""
    with torch.no_grad():
        return model(x)
''', r'''
def predict(model, x):
    """Deterministic inference; per-sample outputs independent of batch; restores previous mode."""
    was_training = model.training
    model.eval()                      # BN uses running stats, Dropout becomes identity
    try:
        with torch.no_grad():
            return model(x)
    finally:
        model.train(was_training)
'''),
    code(r'''
# tests
torch.manual_seed(1)
net = Net()
for _ in range(20):
    net(torch.randn(32, 4) * 2 + 1)
net.train()
rm_before = net.body[1].running_mean.clone()
x = torch.randn(10, 4)
assert same_values(predict(net, x), predict(net, x)), "same input twice must give the same output"
assert_close(predict(net, x[:1]), predict(net, x)[:1])        # batch of 1 works too
assert net.training, "previous mode must be restored"
assert same_values(net.body[1].running_mean, rm_before), "inference must not update running stats"
net.eval(); predict(net, x); assert not net.training
print("✅ Drill 3 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- `torch.no_grad()` **only** turns off gradient recording; it does **not** switch the behavior of BN/Dropout, which is controlled by the module flag `self.training` (set by `train()` / `eval()`). In train mode:
  - **BN** computes $\hat x_i = (x_i - \mu_B)/\sqrt{\sigma_B^2+\varepsilon}$ with $\mu_B, \sigma_B^2$ the statistics of the **current batch**, so sample $i$'s output depends on every other sample in the batch (second demo line). It also executes `running_mean ← (1-m)·running_mean + m·μ_B` (momentum $m = 0.1$) on every forward call. This is an in-place buffer update, not an autograd operation, so `no_grad` does not prevent it: each "inference" call silently overwrites the statistics learned in training with the statistics of the inference batches.
  - **Dropout** ($p=0.5$) samples a fresh Bernoulli mask on every call and multiplies the kept units by $1/(1-p) = 2$, so two calls on the same input differ (first demo line).
- Also, in train mode `BatchNorm1d` raises an error outright for batch size 1 ("Expected more than 1 value per channel when training"): with $m=1$ the batch variance is 0 (every output would be $\beta$) and the unbiased running-variance update would divide by $m-1 = 0$.
- **How to spot it quickly**: running the same input twice gives different results → there is randomness (Dropout); single sample vs the whole batch gives different results → BN is using batch stats.
- Good habit: `model.eval()` + `torch.inference_mode()`; call `model.train()` after evaluation ends. The reverse bug is also common: forgetting to switch back to `train()` after eval, which disables Dropout in subsequent training.
</details>
'''),

    # ================================================================== D4
    md(r'''
## Drill 4 · Missing `optimizer.zero_grad()` (gradient accumulation)

📋 **Intended**: `train_step(model, opt, x, y)` performs one MSE training step; the gradient used for the parameter update **comes only from this batch** (where you place the zeroing is up to you, as long as every update is right).
'''),
    code(r'''
# 🐛 buggy version + demo
def train_step(model, opt, x, y):
    """One optimizer step on MSE(model(x), y); each update must use ONLY this batch's gradient. Returns loss float."""
    loss = F.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    return loss.item()

def two_steps_match_reference(step_fn):
    """Run two steps; the final weights must equal plain SGD that uses each batch's own gradient."""
    torch.manual_seed(0)
    model = nn.Linear(3, 1); opt = torch.optim.SGD(model.parameters(), lr=0.1)
    ref = copy.deepcopy(model)
    x1, y1, x2, y2 = torch.randn(8, 3), torch.randn(8, 1), torch.randn(8, 3), torch.randn(8, 1)
    step_fn(model, opt, x1, y1); step_fn(model, opt, x2, y2)
    for x, y in ((x1, y1), (x2, y2)):                       # reference: manual SGD, fresh grads each step
        ref.zero_grad(); F.mse_loss(ref(x), y).backward()
        with torch.no_grad():
            for p in ref.parameters():
                p -= 0.1 * p.grad
    return torch.allclose(model.weight, ref.weight, atol=1e-6) and torch.allclose(model.bias, ref.bias, atol=1e-6)

report(two_steps_match_reference(train_step), "weights after 2 steps == SGD with per-batch gradients?")
'''),
    ex(r'''
# TODO: fix the function below
def train_step(model, opt, x, y):
    """One optimizer step on MSE(model(x), y); each update must use ONLY this batch's gradient. Returns loss float."""
    loss = F.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    return loss.item()
''', r'''
def train_step(model, opt, x, y):
    """One optimizer step on MSE(model(x), y); each update must use ONLY this batch's gradient. Returns loss float."""
    opt.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    return loss.item()
'''),
    code(r'''
# tests
assert two_steps_match_reference(train_step), "each step must use only its own batch's gradient"
torch.manual_seed(0)
w_true = torch.randn(3, 1); X = torch.randn(256, 3); Y = X @ w_true
model = nn.Linear(3, 1); opt = torch.optim.SGD(model.parameters(), lr=0.1)
for _ in range(300):
    loss = train_step(model, opt, X, Y)
assert loss < 1e-6, loss
print("✅ Drill 4 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism.** `backward()` **adds** into `.grad` (`p.grad += ∂L/∂p`), by design, to support gradient accumulation. Without zeroing, after step $t$ the stored gradient is $\sum_{s\le t} g_s$, where $g_s$ is the gradient of batch $s$ evaluated at the parameters $\theta_s$ of that step. The SGD update becomes $\theta_{t+1} = \theta_t - \eta\sum_{s\le t} g_s$, which is heavy-ball momentum with momentum coefficient $\beta = 1$ (no decay): old gradients are never forgotten, the step size grows with $t$, and directions that were correct many steps ago keep pushing → overshooting, oscillation, divergence. The first step is still correct (`.grad` starts as `None`), which is why the demo compares **two** steps.
- **How to spot it quickly**: print `p.grad.norm()` and see it grow monotonically with the step; or cross-check against the "single-batch gradient" as above.
- Legitimate gradient accumulation: only `step()` + `zero_grad()` every `k` micro-batches, and divide the loss by `k`.
- `set_to_none=True` (now the default) saves more memory, and for parameters that did not participate in the computation `.grad is None`, which makes it easy to spot a "broken graph".
</details>
'''),

    # ================================================================== D5
    md(r'''
## Drill 5 · `view` / `reshape` vs `transpose`: the data gets scrambled

📋 **Intended**: `split_heads` for multi-head attention: `(B, T, C) → (B, H, T, D)`, where head h owns channels `[h*D, (h+1)*D)`; `merge_heads` is its exact inverse.
'''),
    code(r'''
# 🐛 buggy version + demo
def split_heads(x, n_heads):
    """(B, T, C) -> (B, n_heads, T, C // n_heads); head h holds channels [h*D, (h+1)*D)."""
    B, T, C = x.shape
    return x.view(B, n_heads, T, C // n_heads)

def merge_heads(x):
    """(B, H, T, D) -> (B, T, H*D); exact inverse of split_heads."""
    B, H, T, D = x.shape
    return x.reshape(B, T, H * D)

x = torch.randn(2, 5, 12)
h = split_heads(x, 3)
report(torch.equal(merge_heads(h), x), "round trip merge(split(x)) == x   <- passes, yet...")
report(torch.equal(h[:, 1], x[:, :, 4:8]), "head 1 == channels 4:8 for every token?")
try:
    x.view(2, 5, 3, 4).transpose(1, 2).view(2, 5, 12)
except RuntimeError as e:
    print("(fyi) transpose(...).view(...) raises:", str(e)[:70], "...")
'''),
    ex(r'''
# TODO: fix the function below
def split_heads(x, n_heads):
    """(B, T, C) -> (B, n_heads, T, C // n_heads); head h holds channels [h*D, (h+1)*D)."""
    B, T, C = x.shape
    return x.view(B, n_heads, T, C // n_heads)

def merge_heads(x):
    """(B, H, T, D) -> (B, T, H*D); exact inverse of split_heads."""
    B, H, T, D = x.shape
    return x.reshape(B, T, H * D)
''', r'''
def split_heads(x, n_heads):
    """(B, T, C) -> (B, n_heads, T, C // n_heads); head h holds channels [h*D, (h+1)*D)."""
    B, T, C = x.shape
    return x.view(B, T, n_heads, C // n_heads).transpose(1, 2)

def merge_heads(x):
    """(B, H, T, D) -> (B, T, H*D); exact inverse of split_heads."""
    B, H, T, D = x.shape
    return x.transpose(1, 2).reshape(B, T, H * D)      # or .contiguous().view(...)
'''),
    code(r'''
# tests
x = torch.randn(2, 5, 12)
h = split_heads(x, 3)
assert h.shape == (2, 3, 5, 4)
for i in range(3):
    assert same_values(h[:, i], x[:, :, 4 * i: 4 * (i + 1)])
assert same_values(merge_heads(h), x)
y = torch.randn(2, 3, 5, 4)
assert same_values(merge_heads(y)[:, :, 4:8], y[:, 1])
print("✅ Drill 5 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- `view/reshape` **only change the interpretation and do not move data** (they re-split in row-major order). `(B, T, C) → (B, H, T, D)` first requires splitting C into `(H, D)` to get `(B, T, H, D)`, and then **transposing/permuting** the axis order. A direct `view(B, H, T, D)` mixes the data of different tokens into the same head.
- **Mechanism, by index arithmetic** ($C = HD$, one batch element, row-major offsets). In `x` of shape `(T, C)` the element $(t, c)$ sits at offset $tC + c$. The buggy `view(H, T, D)` reads offset $o = hTD + t'D + d$ as element $(h, t', d)$. Solving $o = tC + c$: $t = \lfloor (hT+t')/H\rfloor$ and $c = \big((hT+t') \bmod H\big)D + d$. So "head" $h$ holds tokens $hT/H, \dots, (h+1)T/H - 1$ (when $H \mid T$) with **all** $H$ channel blocks of each, instead of channel block $h$ of **all** tokens: heads now partition the sequence, not the channels. Attention computed per "head" then only mixes a contiguous slice of tokens.
- Why the round trip still passes: `merge_heads`' `reshape(B, T, H*D)` is also a pure reinterpretation of the same contiguous buffer, so `merge(split(x))` returns the original buffer read with the original shape, i.e. exactly `x`. The two mistakes are inverses of each other.
- `x.transpose(1,2).view(...)` raises an error (non-contiguous), and many people "fix" it by switching to a plain `reshape` while **dropping the transpose** — it runs but the data is scrambled.
- **Note**: a round-trip test will **mask** this bug (the two errors cancel each other)! Test the **semantics** (a given head equals a given range of channels).
- Rule: **changing the order of axes = permute/transpose; merging/splitting adjacent axes = view/reshape**.
</details>
'''),

    # ================================================================== D6
    md(r'''
## Drill 6 · Broadcasting: `(N, 1) - (N,)` → `(N, N)`

📋 **Intended**: `mse_loss(pred, target)`, where `pred` is the model output `(N, 1)` and `target` is `(N,)`; return the scalar MSE (paired per sample).
'''),
    code(r'''
# 🐛 buggy version + demo
def mse_loss(pred, target):
    """pred: (N, 1) or (N,), target: (N,). Element-wise paired mean squared error -> scalar."""
    return ((pred - target) ** 2).mean()

pred = torch.randn(6, 1); target = torch.randn(6)
print("shape of (pred - target):", tuple((pred - target).shape))
ref = ((pred[:, 0] - target) ** 2).mean()
report(torch.allclose(mse_loss(pred, target), ref), f"loss {mse_loss(pred, target):.3f} vs correct {ref:.3f}")
'''),
    ex(r'''
# TODO: fix the function below
def mse_loss(pred, target):
    """pred: (N, 1) or (N,), target: (N,). Element-wise paired mean squared error -> scalar."""
    return ((pred - target) ** 2).mean()
''', r'''
def mse_loss(pred, target):
    """pred: (N, 1) or (N,), target: (N,). Element-wise paired mean squared error -> scalar."""
    pred = pred.reshape(-1)
    target = target.reshape(-1)
    assert pred.shape == target.shape, (pred.shape, target.shape)
    return ((pred - target) ** 2).mean()
'''),
    code(r'''
# tests
pred = torch.randn(6, 1); target = torch.randn(6)
assert_close(mse_loss(pred, target), F.mse_loss(pred.squeeze(1), target))
assert_close(mse_loss(pred.squeeze(1), target), F.mse_loss(pred.squeeze(1), target))
p = torch.zeros(4, 1); t = torch.tensor([0., 1., 2., 3.])
assert_close(mse_loss(p, t), 14 / 4)
print("✅ Drill 6 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism.** Broadcasting aligns shapes from the right and pads missing leading dims with 1: `(N, 1)` vs `(N,)` = `(N, 1)` vs `(1, N)` → `(N, N)`, with entry $[i, j] = p_i - t_j$. The function therefore returns
  $$\tilde L = \frac{1}{N^2}\sum_{i}\sum_{j}(p_i - t_j)^2 = \frac1N\sum_i (p_i - \bar t)^2 + \frac1N\sum_j (t_j - \bar t)^2,$$
  (expand $(p_i - \bar t + \bar t - t_j)^2$; the cross term vanishes because $\sum_j (\bar t - t_j) = 0$). Its gradient is $\partial\tilde L/\partial p_i = \frac{2}{N}(p_i - \bar t)$, so training drives **every** prediction to the batch mean $\bar t$, regardless of the input: the loss goes down to the target variance, and the model learns nothing about how $t$ depends on $x$.
- `nn.MSELoss` emits a UserWarning for this ("Using a target size that is different to the input size") — **do not ignore warnings**.
- **How to spot it quickly**: print the intermediate tensor shapes; `assert pred.shape == target.shape` inside the loss function.
- Similar pitfalls: multiplying a `(B,)` mask with `(B, T)` (you wanted `(B, 1)`); `x - x.mean(1)` with `keepdim=True` forgotten.
</details>
'''),

    # ================================================================== D7
    md(r'''
## Drill 7 · Masked softmax: fully masked rows → NaN; the "large negative number" in fp16

📋 **Intended**: `masked_softmax(scores, mask)`, where positions with `mask` True are kept. Masked positions get probability 0; when **an entire row is masked**, return all 0 (not NaN); it must support both float32 and **float16**, and the gradients must stay finite.
'''),
    code(r'''
# 🐛 buggy version + demo
def masked_softmax(scores, mask):
    """scores: (..., T) float32/float16; mask: bool (..., T), True = keep.
    Masked positions -> 0; fully-masked rows -> all zeros (no NaN). Must work in float16."""
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1)

s = torch.randn(3, 4)
m = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
p = masked_softmax(s, m)
report(not torch.isnan(p).any(), f"fully-masked row -> {p[1].tolist()}")
# the usual "quick fix" of a large negative constant breaks in fp16:
try:
    s.half().masked_fill(~m, -1e9)
    report(True, "-1e9 in fp16")
except RuntimeError as e:
    report(False, f"-1e9 in fp16 raises: {str(e)[:60]}")
'''),
    ex(r'''
# TODO: fix the function below
def masked_softmax(scores, mask):
    """scores: (..., T) float32/float16; mask: bool (..., T), True = keep.
    Masked positions -> 0; fully-masked rows -> all zeros (no NaN). Must work in float16."""
    scores = scores.masked_fill(~mask, float("-inf"))
    return torch.softmax(scores, dim=-1)
''', r'''
def masked_softmax(scores, mask):
    """scores: (..., T) float32/float16; mask: bool (..., T), True = keep.
    Masked positions -> 0; fully-masked rows -> all zeros (no NaN). Must work in float16."""
    neg = torch.finfo(scores.dtype).min          # most negative FINITE value of this dtype
    scores = scores.masked_fill(~mask, neg)
    p = torch.softmax(scores, dim=-1)
    return p.masked_fill(~mask, 0.0)             # fully-masked rows (uniform) -> zeros
'''),
    code(r'''
# tests
torch.manual_seed(0)
s = torch.randn(3, 4)
m = torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
for dtype, atol in ((torch.float32, 1e-6), (torch.float16, 2e-3)):
    p = masked_softmax(s.to(dtype), m)
    assert not torch.isnan(p).any()
    assert same_values(p[1], torch.zeros(4))
    assert same_values(p[0, 2:], torch.zeros(2))
    ref0 = torch.softmax(s[0, :2].double(), -1)
    assert_close(p[0, :2].double(), ref0, atol=atol, rtol=0)
    assert_close(p[2].double(), torch.softmax(s[2].double(), -1), atol=atol, rtol=0)
sg = s.clone().requires_grad_(True)
(masked_softmax(sg, m) * torch.randn(3, 4)).sum().backward()
assert torch.isfinite(sg.grad).all(), "gradients must be finite too"
print("✅ Drill 7 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism of the NaN.** A stable softmax computes $m = \max_j s_j$ and then $e^{s_j - m}$. For a row that is entirely `-inf`, $m = -\infty$ and $s_j - m = -\infty - (-\infty)$, which IEEE 754 defines as `NaN`. (Without the max subtraction it would be $e^{-\infty}/\sum e^{-\infty} = 0/0$, also `NaN`.) So the whole row is NaN. In backward, NaN propagates through every product it touches, including multiplications by 0 ($\text{NaN}\cdot 0 = \text{NaN}$), so one NaN row reaches the gradients of all parameters upstream of it. Scenarios: padded query rows, a wrongly written causal mask, a sample in cross-attention with no valid key at all.
- **Mechanism of the fp16 error.** "Switch to -1e9" works in fp32 (range $\pm 3.4\times 10^{38}$), but the largest finite fp16 value is 65504. `masked_fill` checks that the fill value is representable in the tensor's dtype and raises "value cannot be converted to type ... without overflow" (other code paths silently turn it into `-inf`, bringing the NaN back). bf16 has the fp32 range but only 8 significant bits. **Use `torch.finfo(dtype).min`**, the most negative *finite* value of the dtype.
- **Why finfo.min works.** If a row has at least one kept entry with score $s^\ast$, each masked entry gives $e^{\text{finfo.min} - m}$ with $m \ge s^\ast$, an exponent of about $-65504$ (fp16) or $-3.4\times10^{38}$ (fp32), which underflows to exactly 0. If the row is fully masked, all entries are equal, $s_j - m = 0$, and softmax returns the uniform distribution $1/T$ (finite, with finite gradients). Semantically a row with no valid key should usually output 0, so apply `masked_fill(~mask, 0)` at the end; the gradient through `masked_fill` is 0 at the filled positions, so it stays finite.
- **How to spot it quickly**: `torch.isnan(x).any()` / `torch.autograd.set_detect_anomaly(True)`; deliberately construct a fully masked row for testing; run it once in fp16.
</details>
'''),

    # ================================================================== D8
    md(r'''
## Drill 8 · Loss cut off by `.item()` / detach: gradients do not flow

📋 **Intended**: `compute_loss(model, x, y)` returns a scalar loss tensor that **can backprop to the model parameters**.
'''),
    code(r'''
# 🐛 buggy version + demo
def compute_loss(model, x, y):
    """Return scalar cross-entropy loss tensor connected to the model's parameters (for loss.backward())."""
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    return torch.tensor(loss, requires_grad=True)

torch.manual_seed(0)
model = nn.Linear(5, 3)
x, y = torch.randn(8, 5), torch.randint(0, 3, (8,))
loss = compute_loss(model, x, y)
loss.backward()                                   # runs without error...
report(model.weight.grad is not None, f"model.weight.grad = {model.weight.grad}")
'''),
    ex(r'''
# TODO: fix the function below
def compute_loss(model, x, y):
    """Return scalar cross-entropy loss tensor connected to the model's parameters (for loss.backward())."""
    logits = model(x)
    loss = F.cross_entropy(logits, y).item()
    return torch.tensor(loss, requires_grad=True)
''', r'''
def compute_loss(model, x, y):
    """Return scalar cross-entropy loss tensor connected to the model's parameters (for loss.backward())."""
    logits = model(x)
    return F.cross_entropy(logits, y)          # log loss.item() separately, never backprop through it
'''),
    code(r'''
# tests
torch.manual_seed(0)
model = nn.Linear(5, 3); x, y = torch.randn(8, 5), torch.randint(0, 3, (8,))
loss = compute_loss(model, x, y)
assert loss.grad_fn is not None and loss.dim() == 0
loss.backward()
ref = copy.deepcopy(model); ref.zero_grad(); F.cross_entropy(ref(x), y).backward()
assert model.weight.grad is not None
assert_close(model.weight.grad, ref.weight.grad)
print("✅ Drill 8 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism.** Autograd differentiates by walking the graph of `grad_fn` nodes recorded during the forward pass. `.item()` returns a Python `float`, which carries no graph. `torch.tensor(loss, requires_grad=True)` then creates a brand-new **leaf** tensor with `grad_fn = None` and no connection to `logits` or the parameters. `loss.backward()` is valid (it differentiates the leaf with respect to itself, setting `loss.grad = 1`) and stops there, so no parameter's `.grad` is ever written: they stay `None`, `opt.step()` skips parameters without gradients, and the training loss never changes.
- Similar cases: `.detach()`, `.numpy()`, `.data`, computing the loss inside `torch.no_grad()`, implementing an intermediate step with numpy.
- **How to spot it quickly**: is `loss.grad_fn is None`? After backward, check `[p.grad is None for p in model.parameters()]`; the loss curve is completely flat.
- `.item()` also triggers a GPU→CPU sync; calling it frequently in a training loop slows things down — use it only for logging.
</details>
'''),

    # ================================================================== D9
    md(r'''
## Drill 9 · In-place operations break autograd

📋 **Intended**: `silu(x) = x * sigmoid(x)`, differentiable, with correct gradients.
'''),
    code(r'''
# 🐛 buggy version + demo
def silu(x):
    """x * sigmoid(x), differentiable."""
    s = torch.sigmoid(x)
    s *= x
    return s

x = torch.randn(5, requires_grad=True)
report(torch.allclose(silu(x), F.silu(x)), "forward matches F.silu")
try:
    silu(x).sum().backward()
    report(True, "backward ran")
except RuntimeError as e:
    report(False, f"backward raises: {str(e)[:75]}...")
'''),
    ex(r'''
# TODO: fix the function below
def silu(x):
    """x * sigmoid(x), differentiable."""
    s = torch.sigmoid(x)
    s *= x
    return s
''', r'''
def silu(x):
    """x * sigmoid(x), differentiable."""
    return x * torch.sigmoid(x)            # out-of-place: sigmoid's saved output stays intact
'''),
    code(r'''
# tests
x = torch.randn(6, dtype=torch.float64, requires_grad=True)
assert_close(silu(x), F.silu(x))
assert torch.autograd.gradcheck(silu, (x,))
silu(x).sum().backward()
s = torch.sigmoid(x.detach())
assert_close(x.grad, s * (1 + x.detach() * (1 - s)))
print("✅ Drill 9 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism.** The backward of $s = \sigma(x)$ is $\partial L/\partial x = \partial L/\partial s\cdot s(1-s)$, so autograd saves a reference to the **output** tensor $s$ (cheaper than recomputing $\sigma$). Every tensor has a version counter that each in-place operation increments; autograd stores the version at save time. `s *= x` overwrites the memory of $s$ with $s\cdot x$ and bumps the version from 0 to 1. At backward time the saved-tensor check finds version 1 ≠ 0 and raises "one of the variables needed for gradient computation has been modified by an inplace operation". Without that check the gradient would be computed silently with $sx(1-sx)$ in place of $s(1-s)$: wrong, with no error.
- Other things that cause the same problem: in-place modification of the outputs of `exp`, `tanh`, `sigmoid`, `softmax`; `relu_` in some graphs; in-place ops on a leaf tensor (a different kind of error).
- A subtler version: in-place modification of an **input that is used later** (e.g. `x += 1` and then using `x` in a computation) — it may not raise an error but the values are wrong.
- **How to spot it quickly**: read the tensor shape and version number in the error message; replace `*=`, `+=`, and `_()` methods with out-of-place versions; use `torch.autograd.set_detect_anomaly(True)` to locate the place in the forward pass.
</details>
'''),

    # ================================================================== D10
    md(r'''
## Drill 10 · `CrossEntropyLoss` receives softmax probabilities instead of logits

📋 **Intended**: `classification_loss(logits, y)`: standard cross-entropy (mean), where `logits` are **unnormalized** scores.
'''),
    code(r'''
# 🐛 buggy version + demo
def classification_loss(logits, y):
    """logits: (B, C) raw scores; y: (B,) class ids. Mean cross-entropy = mean(-log softmax(logits)[y])."""
    probs = torch.softmax(logits, dim=-1)
    return F.cross_entropy(probs, y)

logits = torch.tensor([[20.0, 0.0, 0.0]]); y = torch.tensor([0])
print("perfectly confident & correct prediction, loss =", round(classification_loss(logits, y).item(), 4))
lg = torch.randn(4, 5); yy = torch.randint(0, 5, (4,))
ref = -torch.log_softmax(lg, -1)[torch.arange(4), yy].mean()
report(torch.allclose(classification_loss(lg, yy), ref), "matches -log_softmax[y].mean()")
'''),
    ex(r'''
# TODO: fix the function below
def classification_loss(logits, y):
    """logits: (B, C) raw scores; y: (B,) class ids. Mean cross-entropy = mean(-log softmax(logits)[y])."""
    probs = torch.softmax(logits, dim=-1)
    return F.cross_entropy(probs, y)
''', r'''
def classification_loss(logits, y):
    """logits: (B, C) raw scores; y: (B,) class ids. Mean cross-entropy = mean(-log softmax(logits)[y])."""
    return F.cross_entropy(logits, y)       # it applies log_softmax internally (stable log-sum-exp)
'''),
    code(r'''
# tests
lg = torch.randn(4, 5, dtype=torch.float64); yy = torch.randint(0, 5, (4,))
assert_close(classification_loss(lg, yy), -torch.log_softmax(lg, -1)[torch.arange(4), yy].mean())
assert float(classification_loss(torch.tensor([[20.0, 0.0, 0.0]]), torch.tensor([0]))) < 1e-6
lg.requires_grad_(True); classification_loss(lg, yy).backward()
expected = (torch.softmax(lg.detach(), -1) - F.one_hot(yy, 5).double()) / 4
assert_close(lg.grad, expected)
print("✅ Drill 10 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- `F.cross_entropy` = `log_softmax` + `nll_loss` and **expects logits**. Passing probabilities $p = \text{softmax}(z)$ computes $L = -\log\text{softmax}(p)_y$, i.e. softmax applied twice.
- **Mechanism 1: a floor on the loss.** Since $p \in [0,1]^C$, the second softmax sees inputs that differ by at most 1, so it is close to uniform. The best case is $p = \text{onehot}(y)$: $\text{softmax}(p)_y = \frac{e}{e + (C-1)}$, so $L \ge \ln\big(1 + \frac{C-1}{e}\big)$, which is $\ln(1 + 2/e) \approx 0.551$ for $C=3$ (the demo's value) and grows toward $\ln C - 1$ for large $C$. The loss can never approach 0.
- **Mechanism 2: vanishing gradients.** By the chain rule $\frac{\partial L}{\partial z} = J_{\text{softmax}}(z)^\top\big(\text{softmax}(p) - \text{onehot}(y)\big)$ with $J_{ij} = p_i(\delta_{ij} - p_j)$. When the first softmax saturates ($p$ close to a one-hot vector, whether correct **or wrong**), every entry of $J$ is close to 0, so the gradient vanishes even for a confidently wrong prediction. For logits $(10, 0, 0)$ and label 1 the correct gradient has entries of size $\approx 1$, the buggy one $\approx 10^{-4}$: training stalls exactly on the examples it most needs to fix.
- **How to spot it quickly**: with perfect predictions the loss should be ≈0; at initialization the loss should be ≈$\log C$; check whether the end of the model's `forward` has a `softmax`.
- Related: `BCEWithLogitsLoss` takes logits, `BCELoss` takes probabilities (less stable); `NLLLoss` takes **log**-probs. If you need probabilities at inference, apply softmax separately.
- Gradient formula (frequently asked in interviews): $\partial L/\partial z = \text{softmax}(z) - \text{onehot}(y)$ (then divided by the batch size for the mean). Derivation: $L = -z_y + \log\sum_k e^{z_k}$, and $\partial/\partial z_j$ of the log-sum-exp is $e^{z_j}/\sum_k e^{z_k} = p_j$, so $\partial L/\partial z_j = p_j - \mathbb 1[j=y]$.
</details>
'''),

    # ================================================================== D11
    md(r'''
## Drill 11 · Causal mask off-by-one (`triu` / `tril` / diagonal)

📋 **Intended**: `causal_attention(q, k, v)`: position $t$ can only attend to positions $\le t$ (**including itself**), consistent with `F.scaled_dot_product_attention(is_causal=True)`.
'''),
    code(r'''
# 🐛 buggy version + demo
def causal_attention(q, k, v):
    """q, k, v: (B, T, D). Position t attends to positions <= t (including itself)."""
    T, D = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)
    blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=0)
    scores = scores.masked_fill(blocked, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v

q, k, v = torch.randn(3, 2, 5, 8).unbind(0)
out = causal_attention(q, k, v)
ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
report(not torch.isnan(out).any(), f"NaN rows at t = {torch.isnan(out[0, :, 0]).nonzero().flatten().tolist()}")
report(torch.allclose(out[:, 1:], ref[:, 1:], atol=1e-5), "matches SDPA(is_causal=True) for t >= 1")
'''),
    ex(r'''
# TODO: fix the function below
def causal_attention(q, k, v):
    """q, k, v: (B, T, D). Position t attends to positions <= t (including itself)."""
    T, D = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)
    blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=0)
    scores = scores.masked_fill(blocked, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v
''', r'''
def causal_attention(q, k, v):
    """q, k, v: (B, T, D). Position t attends to positions <= t (including itself)."""
    T, D = q.shape[-2], q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(D)
    blocked = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)   # strictly future
    scores = scores.masked_fill(blocked, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v
'''),
    code(r'''
# tests
torch.manual_seed(0)
q, k, v = torch.randn(3, 2, 6, 8, dtype=torch.float64).unbind(0)
out = causal_attention(q, k, v)
assert_close(out, F.scaled_dot_product_attention(q, k, v, is_causal=True))
assert_close(out[:, 0], v[:, 0])                     # first token can only see itself
k2, v2 = k.clone(), v.clone(); k2[:, 4:] += 1.0; v2[:, 4:] -= 2.0
assert_close(causal_attention(q, k2, v2)[:, :4], out[:, :4])   # future does not leak
print("✅ Drill 11 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism.** `torch.triu(M, diagonal=k)` keeps entries $(i, j)$ with $j - i \ge k$. With $k = 0$ the blocked set is $\{j \ge i\}$, which includes the diagonal: query $t$ may attend only to keys $0..t-1$. Two symptoms follow: (1) row 0 has no allowed key, so it is all `-inf` → NaN (Drill 7); (2) every row $t\ge1$ is a valid softmax, but over the strictly-past keys, so the output differs from the reference everywhere (the second demo line). The correct "blocked" mask is `triu(diagonal=1)`, i.e. $\{j > i\}$ (strictly future); equivalently, the "allowed" mask is `tril(diagonal=0)`, $\{j \le i\}$.
- Two other common mistakes: (1) mask semantics reversed (`masked_fill` fills the True positions; whereas the bool `attn_mask` of `F.scaled_dot_product_attention` means **True = allowed**); (2) using `tril` as the blocked mask → becomes anti-causal (sees only the future), and the loss is suspiciously low ("cheating").
- **How to spot it quickly**: print the mask matrix for T=4 and eyeball it; output 0 should equal `v[:, 0]`; perturb future tokens and check that the output is unchanged; a ridiculously low training loss → suspect information leakage.
</details>
'''),

    # ================================================================== D12
    md(r'''
## Drill 12 · Data pipeline: only X is shuffled + standardizing with full-data statistics (leakage)

📋 **Intended**: `make_splits(X, y, n_train, seed)`: use `perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(seed))` to shuffle X and y **together**; the first `n_train` are train and the rest are test; standardize train and test using the mean/std of **train only**.
'''),
    code(r'''
# 🐛 buggy version + demo
def make_splits(X, y, n_train, seed=0):
    """Jointly shuffle (X, y) with perm = randperm(len(X), generator=Generator().manual_seed(seed)); first
    n_train -> train, rest -> test; standardize BOTH with TRAIN mean/std. Returns X_tr, y_tr, X_te, y_te."""
    g = torch.Generator().manual_seed(seed)
    X = X[torch.randperm(len(X), generator=g)]
    mean, std = X.mean(0), X.std(0)
    X = (X - mean) / std
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]

torch.manual_seed(0)
X = torch.randn(200, 3, dtype=torch.float64) * 4 + 10
y = 2 * X[:, 0] + 0.01 * torch.randn(200, dtype=torch.float64)          # y is (almost) a function of X[:, 0]
Xtr, ytr, Xte, yte = make_splits(X, y, 150)
corr = torch.corrcoef(torch.stack([Xtr[:, 0], ytr]))[0, 1].item()
report(corr > 0.99, f"corr(X_tr[:,0], y_tr) = {corr:.3f}  (features and labels still aligned?)")
report(torch.allclose(Xtr.mean(0), torch.zeros(3, dtype=torch.float64), atol=1e-10), f"train mean = {Xtr.mean(0).tolist()}")
'''),
    ex(r'''
# TODO: fix the function below
def make_splits(X, y, n_train, seed=0):
    """Jointly shuffle (X, y) with perm = randperm(len(X), generator=Generator().manual_seed(seed)); first
    n_train -> train, rest -> test; standardize BOTH with TRAIN mean/std. Returns X_tr, y_tr, X_te, y_te."""
    g = torch.Generator().manual_seed(seed)
    X = X[torch.randperm(len(X), generator=g)]
    mean, std = X.mean(0), X.std(0)
    X = (X - mean) / std
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]
''', r'''
def make_splits(X, y, n_train, seed=0):
    """Jointly shuffle (X, y) with perm = randperm(len(X), generator=Generator().manual_seed(seed)); first
    n_train -> train, rest -> test; standardize BOTH with TRAIN mean/std. Returns X_tr, y_tr, X_te, y_te."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(X), generator=g)
    X, y = X[perm], y[perm]                               # same permutation for both
    X_tr, X_te = X[:n_train], X[n_train:]
    mean, std = X_tr.mean(0), X_tr.std(0)                 # statistics from TRAIN only
    return (X_tr - mean) / std, y[:n_train], (X_te - mean) / std, y[n_train:]
'''),
    code(r'''
# tests
torch.manual_seed(0)
X = torch.randn(200, 3, dtype=torch.float64) * 4 + 10
y = 2 * X[:, 0] + 0.01 * torch.randn(200, dtype=torch.float64)
Xtr, ytr, Xte, yte = make_splits(X, y, 150, seed=3)
perm = torch.randperm(200, generator=torch.Generator().manual_seed(3))
assert same_values(ytr, y[perm[:150]]) and same_values(yte, y[perm[150:]]), "labels must follow the same permutation as X"
assert torch.corrcoef(torch.stack([Xtr[:, 0], ytr]))[0, 1] > 0.99
assert torch.corrcoef(torch.stack([Xte[:, 0], yte]))[0, 1] > 0.99
assert_close(Xtr.mean(0), torch.zeros(3), atol=1e-9)
assert_close(Xtr.std(0), torch.ones(3), atol=0.01)          # unbiased or biased std (differ by ~0.3% here) both accepted
# leakage check: changing TEST rows must not change the transformed TRAIN data
X2 = X.clone(); X2[perm[150:]] += 100.0
Xtr2, _, _, _ = make_splits(X2, y, 150, seed=3)
assert_close(Xtr, Xtr2)
print("✅ Drill 12 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Bug 1 (label mismatch), mechanism**: after `X = X[perm]` the $i$-th training row is $X_{\pi(i)}$ but its label is still $y_i$. For a uniformly random permutation the pairs $(X_{\pi(i)}, y_i)$ are, in effect, independent draws of a feature row and a label, so the true relation is destroyed: the correlation in the demo drops from $\approx 1$ to $\approx 0$, and a model can only memorize noise (test accuracy ≈ chance, or the label mean for regression). Fix: index X and y with **the same** `perm` (or shuffle indices and use `Subset`).
- **Bug 2 (data leakage), mechanism**: the standardization statistics are $\mu = \frac{1}{n}\sum_{i\in\text{all}}x_i$, so every transformed **training** row depends on the test rows (the leakage test in the cell changes only test rows and observes the training data change). The model and its preprocessing are then fitted partly on test information, so the test score no longer estimates performance on unseen data: it is biased toward optimism. Here the effect on the numbers is small (a mean over 200 vs 150 rows), but with fitted transforms of high capacity (PCA, target encoding, vocabularies, feature selection) it can be large. A visible side effect in the demo: the training features no longer have mean exactly 0. All "fitted" preprocessing (standardization, PCA, vocab, category encoding) must be fit on train only, and then used to transform train/val/test.
- **How to spot it quickly**: after shuffling, check the feature–label correlation / use a simple baseline to see whether accuracy drops to chance; leakage test: change the test data, and the train output must not change.
- Leakage is subtler in video/time series: randomly splitting adjacent frames of the same video into train/test → split by video/time instead.
</details>
'''),

    # ================================================================== D13
    md(r'''
## Drill 13 · dtype traps: integer division & uint8 overflow

📋 **Intended**:
- `accuracy(pred, y)`: `pred, y` are `(N,)` long; return the accuracy (a Python float, e.g. 0.75)
- `brighten(img, delta)`: `img` is uint8 `(H, W, 3)`; add `delta` (may be negative), **saturate** to [0, 255], and return uint8
'''),
    code(r'''
# 🐛 buggy version + demo
def accuracy(pred, y):
    """pred, y: (N,) long -> fraction correct as python float."""
    return ((pred == y).sum() // len(y)).item()

def brighten(img, delta):
    """img: uint8 (H, W, 3); add int delta (may be negative), saturate to [0, 255]; return uint8."""
    return (img + delta).clamp(0, 255).to(torch.uint8)

report(accuracy(torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 0])) == 0.75,
       f"accuracy = {accuracy(torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 0]))}")
img = torch.tensor([[[250, 10, 128]]], dtype=torch.uint8)
report(brighten(img, 20).tolist() == [[[255, 30, 148]]], f"brighten(+20) = {brighten(img, 20).tolist()}")
report(brighten(img, -20).tolist() == [[[230, 0, 108]]], f"brighten(-20) = {brighten(img, -20).tolist()}")
try:
    torch.tensor([1, 2, 3]).mean()
except RuntimeError as e:
    print("(fyi) long tensor .mean() raises:", str(e)[:60], "...")
'''),
    ex(r'''
# TODO: fix the function below
def accuracy(pred, y):
    """pred, y: (N,) long -> fraction correct as python float."""
    return ((pred == y).sum() // len(y)).item()

def brighten(img, delta):
    """img: uint8 (H, W, 3); add int delta (may be negative), saturate to [0, 255]; return uint8."""
    return (img + delta).clamp(0, 255).to(torch.uint8)
''', r'''
def accuracy(pred, y):
    """pred, y: (N,) long -> fraction correct as python float."""
    return (pred == y).float().mean().item()

def brighten(img, delta):
    """img: uint8 (H, W, 3); add int delta (may be negative), saturate to [0, 255]; return uint8."""
    return (img.to(torch.int16) + delta).clamp(0, 255).to(torch.uint8)
'''),
    code(r'''
# tests
assert accuracy(torch.tensor([1, 2, 3, 4]), torch.tensor([1, 2, 3, 0])) == 0.75
assert accuracy(torch.tensor([0, 0]), torch.tensor([0, 0])) == 1.0
img = torch.tensor([[[250, 10, 128]]], dtype=torch.uint8)
assert brighten(img, 20).tolist() == [[[255, 30, 148]]]
assert brighten(img, -20).tolist() == [[[230, 0, 108]]]
assert brighten(img, 0).dtype == torch.uint8
print("✅ Drill 13 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Accuracy, mechanism**: `(pred == y).sum()` is an int64 tensor (3 in the demo) and `//` is floor division on integers, so `3 // 4 = 0`; any accuracy below 100% becomes 0. `.mean()` on an int tensor raises an error directly, and `/` in PyTorch is true division (returns float), but `//`, `torch.div(..., rounding_mode='floor')`, or Python 2-style code still give integers. Fix: convert to float before averaging.
- **brighten, mechanism**: PyTorch's type promotion keeps the tensor's dtype when the other operand is a Python scalar of the same category (an `int` with an integer tensor), so `img + delta` is computed **in uint8**, i.e. modulo 256: $250+20 = 270 \equiv 14$, and $10-20 = -10 \equiv 246$. The wrap-around happens **before** `clamp`, which then sees the in-range values 14 and 246 and does nothing. First promote to a wider type (int16/int32/float) so that the true values 270 and -10 exist, then clamp, then convert back.
- Related dtype pitfalls: `torch.tensor([1, 2])` is int64, so a matmul with float weights raises an error; labels must be long for `cross_entropy`; confirm the dtype before `img / 255`; accumulating large sums in fp16 overflows (use an fp32 accumulator).
- **How to spot it quickly**: `print(x.dtype)`; test with boundary values (0, 255, values close to overflow).
</details>
'''),

    # ================================================================== D14
    md(r'''
## Drill 14 · LR schedule off-by-one (warmup + cosine)

📋 **Intended**: `lr_at(step, base_lr, warmup, total)`, `step ∈ [0, total)`:
- `step < warmup`: `base_lr * (step + 1) / warmup` (the first step already has a nonzero lr; `lr(warmup-1) == base_lr`)
- `step >= warmup`: `progress = (step - warmup) / (total - warmup - 1)`, `lr = 0.5 * base_lr * (1 + cos(pi * progress))` (`lr(warmup) == base_lr`, `lr(total-1) == 0`)
'''),
    code(r'''
# 🐛 buggy version + demo
def lr_at(step, base_lr, warmup, total):
    """Linear warmup (base*(step+1)/warmup) then cosine to exactly 0 at step total-1 (see spec above)."""
    if step < warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))

lrs = [lr_at(s, 1.0, 5, 20) for s in range(20)]
print([round(v, 3) for v in lrs])
report(lrs[0] > 0, f"lr at step 0 = {lrs[0]} (first update wasted?)")
report(abs(lrs[-1]) < 1e-12, f"lr at last step = {lrs[-1]:.4f} (should be 0)")
'''),
    ex(r'''
# TODO: fix the function below
def lr_at(step, base_lr, warmup, total):
    """Linear warmup (base*(step+1)/warmup) then cosine to exactly 0 at step total-1 (see spec above)."""
    if step < warmup:
        return base_lr * step / warmup
    progress = (step - warmup) / (total - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))
''', r'''
def lr_at(step, base_lr, warmup, total):
    """Linear warmup (base*(step+1)/warmup) then cosine to exactly 0 at step total-1 (see spec above)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return 0.5 * base_lr * (1 + math.cos(math.pi * progress))
'''),
    code(r'''
# tests
base, W, T = 0.1, 5, 20
lrs = [lr_at(s, base, W, T) for s in range(T)]
assert lrs[0] == base / W and abs(lrs[W - 1] - base) < 1e-15 and abs(lrs[W] - base) < 1e-15
assert abs(lrs[-1]) < 1e-15
assert all(a <= b + 1e-15 for a, b in zip(lrs[:W], lrs[1:W])) and all(a >= b - 1e-15 for a, b in zip(lrs[W:], lrs[W + 1:]))
# usage with LambdaLR: the lr used by optimizer step t must be lr_at(t)  (call opt.step() BEFORE sched.step())
p = nn.Parameter(torch.zeros(1)); opt = torch.optim.SGD([p], lr=base)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_at(s, base, W, T) / base)
used = []
for t in range(T):
    used.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()
assert all(abs(a - b) < 1e-12 for a, b in zip(used, lrs))
print("✅ Drill 14 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Warmup, mechanism**: `step / warmup` gives lr = 0 at step 0, so the first update is a no-op for SGD. For Adam it is worse than a no-op: the moment estimates $m, v$ and the step counter used for bias correction are still updated with that batch's gradient, so the optimizer state no longer corresponds to the updates actually applied. With the spec's `(step + 1) / warmup` the ramp is $\frac{1}{W}, \frac{2}{W}, \dots, 1$ over steps $0..W-1$.
- **Cosine, mechanism (off by one)**: the steps after warmup are $W, \dots, T-1$, i.e. $n = T - W$ steps, whose progress should run from 0 to 1 in $n-1$ intervals, so the denominator is $n - 1 = T - W - 1$. With denominator $n$ the last step has progress $\frac{n-1}{n} < 1$ and
  $$\text{lr}_{\text{last}} = \tfrac12\,\text{base}\,\big(1 + \cos(\pi - \tfrac{\pi}{n})\big) = \tfrac12\,\text{base}\,\big(1 - \cos\tfrac{\pi}{n}\big) \approx \text{base}\cdot\frac{\pi^2}{4n^2},$$
  about $0.011\cdot$base for $n = 15$ (the demo): small but not 0. Guard against $n - 1 = 0$ (the `max(1, …)`).
- Off-by-one in usage: calling `scheduler.step()` **before** `optimizer.step()` (PyTorch warns) skips the first lr value; confusing per-epoch with per-iteration stepping is also a frequent bug.
- **How to spot it quickly**: print / plot the entire schedule and check the start, the end, and the inflection point (`lr[0]`, `lr[warmup-1]`, `lr[warmup]`, `lr[-1]`).
</details>
'''),

    # ================================================================== D15
    md(r'''
## Drill 15 · EMA update missing `torch.no_grad()` (and missing buffers)

📋 **Intended**: `ema_update(ema_model, model, decay)`: for each parameter, perform `ema = decay * ema + (1 - decay) * param` in place; **buffers** (e.g. BN running stats) are copied directly; no computation graph is built. `ema_model` is `copy.deepcopy(model)` (parameters with `requires_grad=True`).
'''),
    code(r'''
# 🐛 buggy version + demo
def ema_update(ema_model, model, decay):
    """In-place EMA of parameters (ema = decay*ema + (1-decay)*param); copy buffers; no autograd graph."""
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_((1 - decay) * p)

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
ema_model = copy.deepcopy(model)
try:
    ema_update(ema_model, model, 0.99)
    report(True, "update ran")
except RuntimeError as e:
    report(False, f"raises: {str(e)[:70]}")
'''),
    ex(r'''
# TODO: fix the function below
def ema_update(ema_model, model, decay):
    """In-place EMA of parameters (ema = decay*ema + (1-decay)*param); copy buffers; no autograd graph."""
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_((1 - decay) * p)
''', r'''
@torch.no_grad()
def ema_update(ema_model, model, decay):
    """In-place EMA of parameters (ema = decay*ema + (1-decay)*param); copy buffers; no autograd graph."""
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.mul_(decay).add_(p, alpha=1 - decay)          # equivalently e.lerp_(p, 1 - decay)
    for eb, b in zip(ema_model.buffers(), model.buffers()):
        eb.copy_(b)
'''),
    code(r'''
# tests
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(3, 4), nn.BatchNorm1d(4))
ema_model = copy.deepcopy(model)
old = [e.detach().clone() for e in ema_model.parameters()]
with torch.no_grad():
    for p in model.parameters():
        p.add_(torch.randn_like(p))
model(torch.randn(16, 3) + 5)                       # changes BN running stats of the online model
ema_update(ema_model, model, 0.9)
for o, e, p in zip(old, ema_model.parameters(), model.parameters()):
    assert_close(e, 0.9 * o + 0.1 * p.detach())
    assert e.grad_fn is None and e.is_leaf
assert same_values(ema_model[1].running_mean, model[1].running_mean)
assert same_values(ema_model[1].num_batches_tracked, model[1].num_batches_tracked)
print("✅ Drill 15 fixed")
'''),
    md(r'''
<details><summary>💡 Explanation & how to spot it quickly</summary>

- **Mechanism of the error.** `e` is a leaf tensor with `requires_grad=True`, and grad mode is on. Autograd forbids in-place modification of such a leaf ("a leaf Variable that requires grad is being used in an in-place operation"): a leaf's `.grad` is defined as the gradient w.r.t. its stored value, and an in-place op would have to record an operation that overwrites that value, so the graph would no longer describe a function of the leaf. Under `torch.no_grad()` nothing is recorded and the in-place update is just a memory write, which is what an EMA is.
- Other formulations fail silently instead: `e = decay * e + ...` merely **rebinds a local variable**, so the EMA model is never updated; and if the EMA weights are kept as ordinary tensors updated out of place with grad mode on, each new value has a `grad_fn` pointing to the previous one and to `p`, so after $t$ steps a chain of $t$ graph nodes (and their saved tensors) is kept alive → memory grows linearly with the number of steps.
- **Buffers, mechanism**: BN's `running_mean`, `running_var` and `num_batches_tracked` are registered **buffers**, returned by `buffers()`, not by `parameters()`. Zipping over parameters only leaves the EMA model with the buffers copied at `deepcopy` time (the initialization: mean 0, variance 1), so in eval mode it normalizes with the wrong statistics → poor eval results. Common practice: copy the buffers directly (or EMA them as well).
- **How to spot it quickly**: check `ema_param.grad_fn is None`; when the EMA model's eval accuracy is abnormally low, check the buffers; confirm the EMA parameters are actually changing.
- Extension: diffusion / world model training almost always samples with EMA weights; a commonly used decay warmup: `decay = min(decay, (1 + step) / (10 + step))`.
</details>
'''),

    # ================================================================== wrap-up
    md(r'''
## ⚠️ Bug type cheat sheet (by "symptom → suspect")

| Symptom | First suspect |
|---|---|
| Probability/normalization invariant fails | wrong reduction `dim`; forgot `keepdim=True` |
| NaN in the output | fully masked row / `-inf - -inf`; `exp` overflow; `log(0)`; `sqrt(negative)`; fp16 overflow |
| Loss doesn't decrease, completely flat | broken graph (`.item()`/`detach`/`no_grad`); lr=0; forgot `opt.step()` |
| Loss oscillates / diverges | forgot `zero_grad`; lr too large; broadcasting producing an `(N,N)` loss |
| Good in training, bad at inference | forgot `model.eval()`; EMA didn't copy buffers; inconsistent train/test preprocessing |
| Suspiciously good validation | data leakage (normalization statistics, adjacent frames); causal mask reversed |
| accuracy≈chance | X/y shuffled out of sync; label encoding misaligned |
| Results are "scrambled" but the shape is correct | `view/reshape` used in place of `permute/transpose` |
| backward raises an in-place error | `*=`, `+=`, `xxx_()` modified a tensor saved by autograd |
| Result is 0 or a strange integer | int division, uint8 wrap-around |

## Interview follow-up Q&A

**Q1. You are handed code that "doesn't converge in training"; what is your debugging order?**
<details><summary>Answer</summary>

(1) **Overfit** a tiny batch (the loss should be able to go to ≈0); (2) check whether the initial loss is ≈$\log C$; (3) check the data: visualize samples and verify they correspond to the labels, and check the normalization range; (4) check the gradients: whether they are None, whether the norm is reasonable, whether they are NaN; (5) check the call order of `zero_grad / step / scheduler` and the lr values; (6) check the train/eval mode. At each step, verify quickly with a small example instead of guessing by reading the code.
</details>

**Q2. How do you systematically check whether the backward of a hand-written layer is correct?**
<details><summary>Answer</summary>

`torch.autograd.gradcheck` (float64, finite differences vs the analytic gradient); or cross-check against the autograd gradients of a PyTorch reference implementation; use a random upstream gradient `G` and compare the results of `(y * G).sum().backward()`. Note that finite-difference error is too large in float32, so float64 is required.
</details>

**Q3. What are the differences among `view`, `reshape`, `contiguous`, and `permute`?**
<details><summary>Answer</summary>

`view` requires a compatible memory layout (usually contiguous) and never copies; `reshape` views if it can and copies otherwise; `permute/transpose` only change the strides, do not copy, and the result is usually non-contiguous; `contiguous()` copies out a contiguous block of memory in the current logical order. `view/reshape` always reinterpret the elements in **logical row-major order** — they cannot change the order of axes.
</details>

**Q4. Why does BatchNorm perform poorly when the batch size is very small? What are the alternatives?**
<details><summary>Answer</summary>

The mean/var estimates of a small batch are noisy, and train (batch stats) is inconsistent with eval (running stats). Alternatives: GroupNorm / LayerNorm (independent of the batch, commonly used in video/generative models), SyncBN (cross-device statistics), Batch Renorm. Also avoid the BN1d error at batch=1 (`drop_last=True`).
</details>

**Q5. What are the most common numerical problems in fp16 / bf16 training?**
<details><summary>Answer</summary>

fp16 has a small dynamic range (max 65504, min normal≈6e-5): gradient underflow → use loss scaling (`GradScaler`); large constants (-1e9) overflow → use `finfo.min`; reductions in softmax / layernorm / loss should be computed in fp32 (autocast does this automatically). bf16 has the same range as fp32 but only 8 significant bits (7 stored mantissa bits, relative spacing $2^{-7}\approx 0.008$ near 1), so when a running sum grows large, adding a small number changes it by less than half a unit in the last place and the addition is rounded away entirely (e.g. in bf16, $256 + 1 = 256$) → use an fp32 accumulator.
</details>

**Q6. How do you detect unexpected breaks or leaks in the autograd graph?**
<details><summary>Answer</summary>

After backward, check whether each parameter's `.grad is None`; whether `loss.grad_fn` exists; use `torch.autograd.set_detect_anomaly(True)` to locate NaN / in-place problems; memory that keeps growing with steps → you may be accumulating tensors that carry the graph (e.g. `total_loss += loss` instead of `loss.item()`).
</details>

**Q7. How do you write a unit test that catches "causal leakage"?**
<details><summary>Answer</summary>

Perturb the inputs at times $\ge t_0$ (random replacement), and assert that the outputs at times $< t_0$ are exactly unchanged (`torch.equal` or a very tight allclose), repeating for several $t_0$; also assert that the output at $t_0$ does change (to avoid trivially passing because "it depends on nothing"). You can also use gradients: $\partial y_t / \partial x_{t'}$ must be 0 for $t' > t$.
</details>

**Q8. Why is a round-trip test (`decode(encode(x)) == x`) not enough?**
<details><summary>Answer</summary>

Two symmetric errors can cancel each other (split/merge heads in Drill 5). You also need **semantic tests**: cross-check against an independent reference, check the position mapping of specific elements, or check the known output for a known input.
</details>
'''),
]
