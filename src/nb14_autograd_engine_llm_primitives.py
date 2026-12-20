from build import md, code, ex

CELLS = [
    md(r'''
# 14 · Autograd Engine & LLM / Inference Primitives

**Learning goals**
- Write a **reverse-mode autograd engine** from scratch (built on torch tensors, but without `torch.autograd`): broadcasting-aware gradient reduction `unbroadcast`, topological sort, gradient accumulation, `zero_grad`; check against `torch.autograd` (float64) and train a 2-layer MLP whose loss trajectory matches torch exactly
- **Quantization**: symmetric / asymmetric (affine) int8, per-tensor / per-channel, error analysis, the outlier problem and its remedies (per-channel, percentile clipping, SmoothQuant), int8 GEMM + int32 accumulation
- **Sampling without `torch.topk` / `sort`**: top-k (`kthvalue` + deterministic tie-break, quickselect), sort-free top-p, min-p, repetition penalty
- **Greedy / beam search returning the sequence log-prob**: length normalization, EOS handling, batched beams; check against exhaustive search
- **Speculative decoding** acceptance rule, and a statistical test showing the output distribution = the target distribution
- **BPE tokenizer** (deterministic tie-break), **MoE layer** (top-k routing, capacity, load-balancing loss), **sliding-window KV cache ring buffer**
- **Back-of-envelope**: KV cache memory, parameter count, FLOPs, roofline (decode memory-bound vs prefill compute-bound), and fps estimates for frame-by-frame world-model generation

**Estimated time**: 4-5 hours (can be split into three sessions: §1 autograd → §2 quant + §3 sampling → §4-9)

> These are all question types that come up repeatedly in publicly shared interview reports (a minimal autograd engine; FP32→int8 quantization; top-k without topk; beam search with sentence probability; BPE tie-breaks; MoE; sliding-window KV cache). Material already covered in Chapter 10 (attention / KV cache / RoPE), Chapter 20 (basic temperature / top-k / top-p sampling), Chapter 06 (basic beam search), and Chapter 04 (optimizers) is not repeated here.

> Interview rhythm: (1) restate shapes and semantics (2) name the edge cases (3) write the simplest correct version (4) check it on a small example / against a reference (5) then discuss complexity and numerical behavior.
'''),
    code(r'''
import math
import random
import itertools
from collections import Counter
import torch
import torch.nn.functional as F

torch.manual_seed(0)
random.seed(0)
torch.set_default_dtype(torch.float32)
print("torch", torch.__version__)
'''),

    # =================================================================== 1. autograd
    md(r'''
## 1. Minimal reverse-mode autograd engine

### 1.1 Core idea
Each node `V` stores: `.data` (a torch tensor), `.grad` (a tensor of the same shape, or `None`), `_parents` (the input nodes), and `_backward` (a closure: reads `out.grad` and **accumulates** the vector-Jacobian product into the parents' `.grad`).

**Notation.** The computation is a directed acyclic graph (DAG): node $v$ holds a tensor; an edge $u\to v$ means $u$ is an input of $v$, i.e. $v=f_v(\dots,u,\dots)$. The final node $L$ is a scalar. The **adjoint** of a node is $\bar v=\partial L/\partial v$ (same shape as $v$); this is what `.grad` stores. For a node $v=f_v(u_1,\dots,u_m)$ and an input $u_i$, the local Jacobian is $J_{v,u_i}=\partial v/\partial u_i$, and the **vector-Jacobian product** (VJP) is $J_{v,u_i}^\top\bar v$, computed by the closure without ever forming $J$ (e.g. for $v=u_1\odot u_2$ it is $\bar v\odot u_2$).

**Accumulation rule (multivariate chain rule).** $L$ depends on $u$ only through the nodes that consume $u$, $\mathrm{cons}(u)=\{v: u\to v\}$, so
$$\bar u=\sum_{v\in\mathrm{cons}(u)}J_{v,u}^\top\,\bar v .$$
Each consumer adds its own term, which is why `_accum` must **add** and never overwrite.

**Order.** `loss.backward()`:
1. Run a DFS from `loss` to get the **topological order** (each node comes after all of its inputs)
2. `loss.grad = 1` (seed: $\bar L=\partial L/\partial L=1$)
3. Call each node's `_backward` in **reverse topological order**

*Why reverse topological order is correct.* When $u$'s closure runs, it pushes $J^\top\bar u$ into $u$'s parents, so $\bar u$ must already be complete, i.e. every consumer $v$ of $u$ must have run before. In topological order every consumer $v$ of $u$ comes **after** $u$ (because $u$ is an input of $v$); reversing the order puts every consumer **before** $u$. By induction along the reversed order, each node's sum above is complete when it is used. Each closure runs exactly once, so backward costs a constant multiple of the forward (each VJP costs about as much as its forward op).

### 1.2 Classic bug: gradients under broadcasting
Forward `z = a + b`, `a: (3, 1)`, `b: (2, 3, 4)` → `z: (2, 3, 4)`. `a` has been "copied" along the broadcast dimensions, so in the backward pass you **must sum over those dimensions**:
- First `sum(dim=0)` away the extra leading dimensions of grad (broadcasting pads with 1s on the left)
- Then `sum(dim, keepdim=True)` over every dimension that has size 1 in the original shape but size > 1 in grad

$$\frac{\partial L}{\partial a_{i,0}} = \sum_{n}\sum_{j} \frac{\partial L}{\partial z_{n,i,j}}$$

**Derivation from the chain rule.** Broadcasting is itself a linear "copy" operator $\mathcal B$: $\tilde a=\mathcal B(a)$ with $\tilde a_{n,i,j}=a_{i,0}$ for all $n,j$ (broadcasting first left-pads the shape with 1s, $(3,1)\to(1,3,1)$, then stretches every size-1 axis). The op is $z=\tilde a+\tilde b$, and $\partial\tilde a_{n,i',j}/\partial a_{i,0}=\delta_{ii'}$. By the chain rule
$$\bar a_{i,0}=\sum_{n,i',j}\bar z_{n,i',j}\,\frac{\partial z_{n,i',j}}{\partial a_{i,0}}=\sum_{n,i',j}\bar z_{n,i',j}\,\delta_{ii'}=\sum_{n,j}\bar z_{n,i,j}.$$
In operator terms: the adjoint (transpose) of "copy along an axis" is "sum along that axis", $\bar a=\mathcal B^\top(\bar{\tilde a})$. So every op first computes the VJP w.r.t. its broadcast operand $\tilde a$ (e.g. $\bar z\odot\tilde b$ for multiplication) and then applies $\mathcal B^\top$ = `unbroadcast`: sum away the left-padded axes, then sum with `keepdim` over the stretched size-1 axes. Dually, the backward of `sum` is a broadcast (`expand`).

Symptoms of forgetting unbroadcast: `a.grad.shape != a.shape`, or, more subtly, the gradient shape happens to match (e.g. a `(1,)` that was added via in-place broadcasting) while the values are wrong.

> 🗣️ **How to say it in the interview**: "Every elementwise op can broadcast, so in backward the upstream gradient has the output's shape, not the input's. A broadcast dimension means the input was implicitly copied, and the adjoint of copying is summing. So I first sum away the leading dimensions that broadcasting prepended, then sum with keepdim over every axis where the input had size one. I'll test it on a shape like (3, 1) against (2, 3, 4)."
'''),
    ex(r'''
def unbroadcast(grad, shape):
    """Reduce `grad` (shape = broadcast result) back to `shape` by summing over broadcast dims.
    grad: torch tensor of shape S_out; shape: tuple, broadcastable to S_out.
    Returns a tensor of exactly `shape` (may be () for scalars)."""
    # TODO: 1) sum away extra leading dims  2) sum keepdim over dims where shape has 1 but grad doesn't
    raise NotImplementedError
''', r'''
def unbroadcast(grad, shape):
    """Reduce `grad` (shape = broadcast result) back to `shape` by summing over broadcast dims.
    grad: torch tensor of shape S_out; shape: tuple, broadcastable to S_out.
    Returns a tensor of exactly `shape` (may be () for scalars)."""
    shape = tuple(shape)
    while grad.dim() > len(shape):            # dims prepended by broadcasting
        grad = grad.sum(dim=0)
    for i, s in enumerate(shape):             # dims stretched from size 1
        if s == 1 and grad.shape[i] != 1:
            grad = grad.sum(dim=i, keepdim=True)
    assert tuple(grad.shape) == shape, (tuple(grad.shape), shape)
    return grad
'''),
    code(r'''
# tests: unbroadcast (the classic bug)
g = torch.ones(2, 3, 4)
r = unbroadcast(g, (3, 1))
assert r.shape == (3, 1) and torch.all(r == 8.0)              # summed over n (2) and j (4)
assert unbroadcast(g, (4,)).shape == (4,) and torch.all(unbroadcast(g, (4,)) == 6.0)
assert unbroadcast(g, ()).shape == () and unbroadcast(g, ()).item() == 24.0
assert unbroadcast(g, (1, 3, 1)).shape == (1, 3, 1)
assert same_values(unbroadcast(g, (2, 3, 4)), g)              # no-op when shapes match
# vs torch.autograd
gen = torch.Generator().manual_seed(0)
a = torch.randn(3, 1, dtype=torch.float64, generator=gen, requires_grad=True)
b = torch.randn(2, 3, 4, dtype=torch.float64, generator=gen, requires_grad=True)
up = torch.randn(2, 3, 4, dtype=torch.float64, generator=gen)
((a * b) * up).sum().backward()
assert is_close(unbroadcast(up * b.detach(), a.shape), a.grad)
assert is_close(unbroadcast(up * a.detach(), b.shape), b.grad)
print("✅ unbroadcast")
'''),
    md(r'''
### 1.3 The node class `V`
Local VJP of each op ($g$ = upstream grad, same shape as the output):

| op | forward | backward (w.r.t. inputs) |
|---|---|---|
| `a + b` | $a+b$ | $g$, $g$ (each unbroadcast) |
| `a * b` | $ab$ | $g\,b$, $g\,a$ (unbroadcast) |
| `a ** p` (scalar p) | $a^p$ | $g\,p\,a^{p-1}$ |
| `a @ b` | $AB$ | $G B^\top$, $A^\top G$ (batch dims must also be unbroadcast) |
| `exp` | $e^a$ | $g\,e^a$ (reuse the output) |
| `log` | $\log a$ | $g / a$ |
| `relu` | $\max(a,0)$ | $g\,\mathbb{1}[a>0]$ |
| `tanh` | $\tanh a$ | $g\,(1-\tanh^2 a)$ |
| `sum(dim, keepdim)` | | `unsqueeze` $g$ back along the reduced dimensions, then `expand` |
| `reshape` / `transpose` | | `g.reshape(in_shape)` / transpose the same pair of dimensions back |

`neg`, `sub`, `div`, `mean` are implemented by composition (`-a = a * -1`, `a/b = a * b**-1`, `mean = sum * (1/n)`) and are automatically correct.

**Gradient accumulation**: if a node is used twice (`x * x + x`), each consumer **adds** into `x.grad`, so `_accum` must have `+=` semantics and must not overwrite.

> 🗣️ **How to say it in the interview**: "Each op creates an output node and a closure that knows the local vector-Jacobian product. backward does a DFS to get a topological order, seeds the root gradient with ones, and walks the order in reverse, so each node's gradient is complete before it's propagated. Gradients are accumulated, never overwritten, because a node can feed several consumers. I'll write the DFS iteratively so deep graphs don't hit Python's recursion limit."
'''),
    ex(r'''
class V:
    """Reverse-mode autodiff node wrapping a torch tensor (torch.autograd is NOT used).
    .data: torch tensor; .grad: tensor of same shape or None; _parents: tuple of V; _backward: closure."""

    def __init__(self, data, _parents=(), _op=""):
        self.data = data if torch.is_tensor(data) else torch.tensor(data, dtype=torch.float64)
        self.grad = None
        self._parents = _parents
        self._backward = lambda: None
        self._op = _op

    @property
    def shape(self):
        return tuple(self.data.shape)

    def __repr__(self):
        return f"V(shape={self.shape}, op={self._op!r})"

    def _lift(self, other):
        return other if isinstance(other, V) else V(torch.as_tensor(other, dtype=self.data.dtype))

    def _accum(self, g):
        self.grad = g.clone() if self.grad is None else self.grad + g

    def zero_grad(self):
        self.grad = None

    # ---- given as a worked example ----
    def __add__(self, other):
        other = self._lift(other)
        out = V(self.data + other.data, (self, other), "+")
        def _bw():
            self._accum(unbroadcast(out.grad, self.shape))
            other._accum(unbroadcast(out.grad, other.shape))
        out._backward = _bw
        return out

    # ---- sugar built from primitives (given) ----
    def __radd__(self, other): return self + other
    def __neg__(self): return self * -1.0
    def __sub__(self, other): return self + (-self._lift(other))
    def __rsub__(self, other): return self._lift(other) - self
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * self._lift(other) ** -1.0
    def __rtruediv__(self, other): return self._lift(other) * self ** -1.0

    # ---- TODO: primitives ----
    def __mul__(self, other):
        raise NotImplementedError  # TODO (broadcast-aware)

    def __pow__(self, p):
        raise NotImplementedError  # TODO (p is a python int/float)

    def __matmul__(self, other):
        raise NotImplementedError  # TODO (both >= 2-D, batch dims may broadcast)

    def exp(self):
        raise NotImplementedError  # TODO

    def log(self):
        raise NotImplementedError  # TODO

    def relu(self):
        raise NotImplementedError  # TODO

    def tanh(self):
        raise NotImplementedError  # TODO

    def sum(self, dim=None, keepdim=False):
        raise NotImplementedError  # TODO (dim: None, int or tuple of ints)

    def mean(self, dim=None, keepdim=False):
        raise NotImplementedError  # TODO (compose from sum)

    def reshape(self, *shape):
        raise NotImplementedError  # TODO

    def transpose(self, d0, d1):
        raise NotImplementedError  # TODO

    def backward(self, grad=None):
        """Topologically sort the graph reachable from self, seed self.grad (ones if grad is None),
        call _backward in reverse topological order. Use an iterative DFS."""
        raise NotImplementedError  # TODO


def zero_grad(params):
    for p in params:
        p.zero_grad()
''', r'''
class V:
    """Reverse-mode autodiff node wrapping a torch tensor (torch.autograd is NOT used).
    .data: torch tensor; .grad: tensor of same shape or None; _parents: tuple of V; _backward: closure."""

    def __init__(self, data, _parents=(), _op=""):
        self.data = data if torch.is_tensor(data) else torch.tensor(data, dtype=torch.float64)
        self.grad = None
        self._parents = _parents
        self._backward = lambda: None
        self._op = _op

    @property
    def shape(self):
        return tuple(self.data.shape)

    def __repr__(self):
        return f"V(shape={self.shape}, op={self._op!r})"

    def _lift(self, other):
        return other if isinstance(other, V) else V(torch.as_tensor(other, dtype=self.data.dtype))

    def _accum(self, g):
        self.grad = g.clone() if self.grad is None else self.grad + g

    def zero_grad(self):
        self.grad = None

    def __add__(self, other):
        other = self._lift(other)
        out = V(self.data + other.data, (self, other), "+")
        def _bw():
            self._accum(unbroadcast(out.grad, self.shape))
            other._accum(unbroadcast(out.grad, other.shape))
        out._backward = _bw
        return out

    def __radd__(self, other): return self + other
    def __neg__(self): return self * -1.0
    def __sub__(self, other): return self + (-self._lift(other))
    def __rsub__(self, other): return self._lift(other) - self
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * self._lift(other) ** -1.0
    def __rtruediv__(self, other): return self._lift(other) * self ** -1.0

    def __mul__(self, other):
        other = self._lift(other)
        out = V(self.data * other.data, (self, other), "*")
        def _bw():
            self._accum(unbroadcast(out.grad * other.data, self.shape))
            other._accum(unbroadcast(out.grad * self.data, other.shape))
        out._backward = _bw
        return out

    def __pow__(self, p):
        assert isinstance(p, (int, float)), "only scalar exponents"
        out = V(self.data ** p, (self,), f"**{p}")
        def _bw():
            self._accum(out.grad * p * self.data ** (p - 1))
        out._backward = _bw
        return out

    def __matmul__(self, other):
        other = self._lift(other)
        assert self.data.dim() >= 2 and other.data.dim() >= 2, "matmul needs >= 2-D operands"
        out = V(self.data @ other.data, (self, other), "@")
        def _bw():
            g = out.grad
            self._accum(unbroadcast(g @ other.data.transpose(-2, -1), self.shape))
            other._accum(unbroadcast(self.data.transpose(-2, -1) @ g, other.shape))
        out._backward = _bw
        return out

    def exp(self):
        out = V(self.data.exp(), (self,), "exp")
        def _bw():
            self._accum(out.grad * out.data)
        out._backward = _bw
        return out

    def log(self):
        out = V(self.data.log(), (self,), "log")
        def _bw():
            self._accum(out.grad / self.data)
        out._backward = _bw
        return out

    def relu(self):
        out = V(self.data.clamp(min=0), (self,), "relu")
        def _bw():
            self._accum(out.grad * (self.data > 0).to(self.data.dtype))
        out._backward = _bw
        return out

    def tanh(self):
        out = V(self.data.tanh(), (self,), "tanh")
        def _bw():
            self._accum(out.grad * (1 - out.data ** 2))
        out._backward = _bw
        return out

    def sum(self, dim=None, keepdim=False):
        res = self.data.sum() if dim is None else self.data.sum(dim=dim, keepdim=keepdim)
        out = V(res, (self,), "sum")
        def _bw():
            g = out.grad
            if dim is not None and not keepdim:
                dims = (dim,) if isinstance(dim, int) else tuple(dim)
                for d in sorted(d % self.data.dim() for d in dims):
                    g = g.unsqueeze(d)                 # put reduced dims back as size 1
            self._accum(g.expand(self.shape))
        out._backward = _bw
        return out

    def mean(self, dim=None, keepdim=False):
        s = self.sum(dim, keepdim)
        return s * (s.data.numel() / self.data.numel())

    def reshape(self, *shape):
        out = V(self.data.reshape(*shape), (self,), "reshape")
        def _bw():
            self._accum(out.grad.reshape(self.shape))
        out._backward = _bw
        return out

    def transpose(self, d0, d1):
        out = V(self.data.transpose(d0, d1), (self,), "transpose")
        def _bw():
            self._accum(out.grad.transpose(d0, d1))
        out._backward = _bw
        return out

    def backward(self, grad=None):
        """Topologically sort the graph reachable from self, seed self.grad (ones if grad is None),
        call _backward in reverse topological order. Use an iterative DFS."""
        topo, visited = [], set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:                       # all parents already emitted -> post-order
                topo.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in visited:
                    stack.append((p, False))
        self.grad = torch.ones_like(self.data) if grad is None else grad
        for node in reversed(topo):
            node._backward()


def zero_grad(params):
    for p in params:
        p.zero_grad()
'''),
    md(r'''
### 1.4 softmax / log_softmax composed from primitives
Numerically stable: subtract the row max $m$. Treating $m$ as a **constant** (keeping it out of the graph) is legitimate. Proof: let $\sigma(x)=\mathrm{softmax}(x)$ and $\mathbf 1$ the all-ones vector. Shift invariance $\sigma(x-c\mathbf 1)=\sigma(x)$ for all $c$ means the derivative along $\mathbf 1$ vanishes: $J_\sigma\mathbf 1=0$. The full derivative of $\sigma(x-m(x)\mathbf 1)$ is $J_\sigma\,(I-\mathbf 1\nabla m^\top)=J_\sigma-(J_\sigma\mathbf 1)\nabla m^\top=J_\sigma$, the same as with $m$ held constant. (The same argument works for log-softmax, which is also shift invariant.) Exactness of the forward was shown in Chapter 10: the factor $e^{-m}$ cancels.

$$\log\mathrm{softmax}(x)_i = (x_i - m) - \log\sum_j e^{x_j - m}$$
'''),
    ex(r'''
def v_softmax(x, dim=-1):
    """x: V -> V of same shape; softmax along dim built ONLY from V primitives (max-shift as constant)."""
    # TODO
    raise NotImplementedError


def v_log_softmax(x, dim=-1):
    """x: V -> V; numerically stable log-softmax along dim from V primitives."""
    # TODO
    raise NotImplementedError
''', r'''
def v_softmax(x, dim=-1):
    """x: V -> V of same shape; softmax along dim built ONLY from V primitives (max-shift as constant)."""
    m = V(x.data.amax(dim=dim, keepdim=True))          # constant: softmax is shift-invariant
    e = (x - m).exp()
    return e / e.sum(dim=dim, keepdim=True)


def v_log_softmax(x, dim=-1):
    """x: V -> V; numerically stable log-softmax along dim from V primitives."""
    z = x - V(x.data.amax(dim=dim, keepdim=True))
    return z - z.exp().sum(dim=dim, keepdim=True).log()
'''),
    code(r'''
# tests: every op vs torch.autograd in float64, random shapes incl. broadcasting
gen = torch.Generator().manual_seed(1)
def rnd(*s):  return torch.randn(s, dtype=torch.float64, generator=gen)
def pos(*s):  return torch.rand(s, dtype=torch.float64, generator=gen) + 0.5

def check(f_ours, f_torch, inputs, name):
    vs = [V(x.clone()) for x in inputs]
    out = f_ours(*vs)
    w = torch.randn(tuple(out.data.shape), dtype=torch.float64, generator=gen)   # random upstream grad
    (out * V(w)).sum().backward()
    ts = [x.clone().requires_grad_(True) for x in inputs]
    out_t = f_torch(*ts)
    assert tuple(out_t.shape) == tuple(out.data.shape), f"{name}: shape {tuple(out.data.shape)} vs {tuple(out_t.shape)}"
    assert is_close(out.data, out_t.detach(), atol=1e-10), f"{name}: forward mismatch"
    (out_t * w).sum().backward()
    for i, (v, t) in enumerate(zip(vs, ts)):
        assert v.grad is not None and v.grad.shape == t.grad.shape, f"{name}: grad shape input {i}"
        assert is_close(v.grad, t.grad, atol=1e-9, rtol=1e-7), f"{name}: grad mismatch input {i}"

cases = [
    ("add_bcast",   lambda a, b: a + b,          lambda a, b: a + b,          [rnd(3, 1, 4), rnd(5, 4)]),
    ("add_scalar",  lambda a: a + 2.5,           lambda a: a + 2.5,           [rnd(3, 4)]),
    ("sub_bcast",   lambda a, b: a - b,          lambda a, b: a - b,          [rnd(2, 3), rnd(3)]),
    ("rsub",        lambda a: 2.0 - a,           lambda a: 2.0 - a,           [rnd(4)]),
    ("neg",         lambda a: -a,                lambda a: -a,                [rnd(2, 5)]),
    ("mul_bcast",   lambda a, b: a * b,          lambda a, b: a * b,          [rnd(4, 1), rnd(1, 5)]),
    ("mul_0d",      lambda a, b: a * b,          lambda a, b: a * b,          [rnd(3, 2), rnd()]),
    ("div_bcast",   lambda a, b: a / b,          lambda a, b: a / b,          [rnd(3, 4), pos(4)]),
    ("rdiv",        lambda a: 1.0 / a,           lambda a: 1.0 / a,           [pos(6)]),
    ("pow3",        lambda a: a ** 3,            lambda a: a ** 3,            [rnd(3, 3)]),
    ("pow_frac",    lambda a: a ** -0.5,         lambda a: a ** -0.5,         [pos(3, 3)]),
    ("matmul",      lambda a, b: a @ b,          lambda a, b: a @ b,          [rnd(3, 4), rnd(4, 2)]),
    ("bmm_bcast",   lambda a, b: a @ b,          lambda a, b: a @ b,          [rnd(2, 3, 4), rnd(4, 5)]),
    ("bmm_bcast2",  lambda a, b: a @ b,          lambda a, b: a @ b,          [rnd(2, 1, 3, 4), rnd(5, 4, 2)]),
    ("exp",         lambda a: a.exp(),           lambda a: a.exp(),           [rnd(4, 3)]),
    ("log",         lambda a: a.log(),           lambda a: a.log(),           [pos(4, 3)]),
    ("relu",        lambda a: a.relu(),          lambda a: a.relu(),          [rnd(5, 5)]),
    ("tanh",        lambda a: a.tanh(),          lambda a: a.tanh(),          [rnd(5, 5)]),
    ("sum_all",     lambda a: a.sum(),           lambda a: a.sum(),           [rnd(2, 3, 4)]),
    ("sum_d1",      lambda a: a.sum(1),          lambda a: a.sum(1),          [rnd(2, 3, 4)]),
    ("sum_neg_kd",  lambda a: a.sum(-1, True),   lambda a: a.sum(-1, True),   [rnd(2, 3, 4)]),
    ("sum_tuple",   lambda a: a.sum((0, 2)),     lambda a: a.sum((0, 2)),     [rnd(2, 3, 4)]),
    ("mean_all",    lambda a: a.mean(),          lambda a: a.mean(),          [rnd(3, 4)]),
    ("mean_d",      lambda a: a.mean(0, True),   lambda a: a.mean(0, True),   [rnd(3, 4)]),
    ("reshape",     lambda a: a.reshape(4, 6),   lambda a: a.reshape(4, 6),   [rnd(2, 3, 4)]),
    ("transpose",   lambda a: a.transpose(0, 2), lambda a: a.transpose(0, 2), [rnd(2, 3, 4)]),
    ("softmax",     lambda a: v_softmax(a, -1),  lambda a: torch.softmax(a, -1),     [rnd(3, 7) * 5]),
    ("softmax_d0",  lambda a: v_softmax(a, 0),   lambda a: torch.softmax(a, 0),      [rnd(4, 3)]),
    ("log_softmax", lambda a: v_log_softmax(a),  lambda a: torch.log_softmax(a, -1), [rnd(3, 7) * 50]),
    ("mlp_block",   lambda x, W, b: (x @ W + b).tanh().sum(-1),
                    lambda x, W, b: torch.tanh(x @ W + b).sum(-1),                   [rnd(5, 3), rnd(3, 4), rnd(4)]),
]
for name, fo, ft, ins in cases:
    check(fo, ft, ins, name)

# gradient accumulation: node used twice  f = x*x + x  ->  df/dx = 2x + 1
x = V(rnd(4)); (x * x + x).sum().backward()
assert is_close(x.grad, 2 * x.data + 1)
# diamond: y = exp(x); z = y*y + y  -> dz/dx = (2y + 1) * y
x = V(rnd(3)); y = x.exp(); (y * y + y).sum().backward()
assert is_close(x.grad, (2 * y.data + 1) * y.data)
# leaf grads accumulate across backward calls until zero_grad (torch semantics)
x = V(rnd(3)); (x * 3.0).sum().backward(); (x * 3.0).sum().backward()
assert is_close(x.grad, torch.full((3,), 6.0, dtype=torch.float64))
zero_grad([x]); assert x.grad is None
# deep chain: iterative DFS must not hit recursion limit
x = V(torch.tensor(0.5, dtype=torch.float64)); y = x
for _ in range(3000):
    y = y * 1.0001
y.backward()
assert abs(x.grad.item() - 1.0001 ** 3000) < 1e-8
print(f"✅ autograd: {len(cases)} op cases match torch.autograd (float64), accumulation + deep chain ok")
'''),
    md(r'''
### 1.5 Train a 2-layer MLP with our own engine
Model: $\text{logits} = \tanh(XW_1 + b_1)W_2 + b_2$, loss = mean cross-entropy (`v_log_softmax` + one-hot), plain SGD. The loss trajectory must match torch (`F.cross_entropy` + autograd) step by step (float64, `atol=1e-10`).

> 🗣️ **How to say it in the interview**: "To validate the engine end to end I'll run the same initialization through my engine and through PyTorch and compare the loss at every step. If the gradients were even slightly wrong the trajectories would diverge within a few steps, so this is a strong test."
'''),
    ex(r'''
def train_mlp_ours(X, y, params, lr, steps):
    """X: (N, D) float64; y: (N,) long in [0, C). params: dict of float64 tensors
    W1 (D, H), b1 (H,), W2 (H, C), b2 (C,) -- copy them, do not modify.
    Each step: zero grads, forward, loss = mean CE, backward (our engine), SGD p <- p - lr * grad.
    Returns list of `steps` python floats: the loss BEFORE each update."""
    # TODO
    raise NotImplementedError
''', r'''
def train_mlp_ours(X, y, params, lr, steps):
    """X: (N, D) float64; y: (N,) long in [0, C). params: dict of float64 tensors
    W1 (D, H), b1 (H,), W2 (H, C), b2 (C,) -- copy them, do not modify.
    Each step: zero grads, forward, loss = mean CE, backward (our engine), SGD p <- p - lr * grad.
    Returns list of `steps` python floats: the loss BEFORE each update."""
    P = {k: V(v.clone()) for k, v in params.items()}
    onehot = V(F.one_hot(y, num_classes=params["W2"].shape[1]).to(X.dtype))
    Xv = V(X)
    losses = []
    for _ in range(steps):
        zero_grad(P.values())
        h = (Xv @ P["W1"] + P["b1"]).tanh()
        logits = h @ P["W2"] + P["b2"]
        loss = -(v_log_softmax(logits, -1) * onehot).sum() * (1.0 / X.shape[0])
        loss.backward()
        losses.append(loss.data.item())
        for p in P.values():
            p.data = p.data - lr * p.grad
    return losses
'''),
    code(r'''
# tests: loss trajectory identical to torch
gen = torch.Generator().manual_seed(0)
N, D, H, C = 128, 2, 16, 2
X = torch.randn(N, D, dtype=torch.float64, generator=gen)
y = ((X[:, 0] * X[:, 1]) > 0).long()                   # XOR-like: needs the hidden layer
params = {
    "W1": torch.randn(D, H, dtype=torch.float64, generator=gen) * 0.8,
    "b1": torch.zeros(H, dtype=torch.float64),
    "W2": torch.randn(H, C, dtype=torch.float64, generator=gen) * 0.5,
    "b2": torch.zeros(C, dtype=torch.float64),
}

def train_mlp_torch(X, y, params, lr, steps):
    P = {k: v.clone().requires_grad_(True) for k, v in params.items()}
    losses = []
    for _ in range(steps):
        logits = torch.tanh(X @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]
        loss = F.cross_entropy(logits, y)
        for p in P.values():
            p.grad = None
        loss.backward()
        losses.append(loss.item())
        with torch.no_grad():
            for p in P.values():
                p -= lr * p.grad
    return losses

ours = train_mlp_ours(X, y, params, lr=0.5, steps=150)
ref = train_mlp_torch(X, y, params, lr=0.5, steps=150)
assert max(abs(a - b) for a, b in zip(ours, ref)) < 1e-10, "trajectory diverged"
assert ours[-1] < 0.5 * ours[0], "should learn the XOR-ish task"
print(f"✅ MLP: loss {ours[0]:.4f} -> {ours[-1]:.4f}, max |ours - torch| = {max(abs(a-b) for a,b in zip(ours, ref)):.1e}")
'''),

    # =================================================================== 2. quantization
    md(r'''
## 2. Quantization: FP32 → int8

### 2.1 Symmetric vs asymmetric (affine)
**Symmetric** (commonly used for weights): $q = \mathrm{clamp}(\mathrm{round}(x/s), -128, 127)$, $s = \max|x| / 127$, $\hat x = s\,q$. Zero point = 0, which makes the int8 GEMM simplest. Using 127 rather than 128 → a symmetric range; $-128$ is effectively never used ("restricted range").

**Asymmetric / affine** (commonly used for post-ReLU/GELU activations, whose distribution is asymmetric):
$$s = \frac{x_{\max}' - x_{\min}'}{q_{\max} - q_{\min}},\quad z = q_{\min} - \mathrm{round}(x_{\min}'/s),\quad q = \mathrm{clamp}(\mathrm{round}(x/s) + z,\ q_{\min}, q_{\max}),\quad \hat x = s(q - z)$$
where $x_{\min}' = \min(x_{\min}, 0)$, $x_{\max}' = \max(x_{\max}, 0)$: **the range must contain 0**, so that real 0 is represented exactly (zero padding and the many zeros in ReLU outputs then incur no error). uint8: $[0, 255]$.

**Per-tensor vs per-channel**: per-channel uses a separate scale for each output channel (row of the weight). For the GEMM $y = x W^\top$, both the per-output-channel weight scale and the per-token / per-tensor activation scale can be **pulled outside the summation**, so the int8 kernel is unaffected.

**Rounding**: `torch.round` is **round-half-to-even** (banker's rounding): `round(0.5)=0, round(1.5)=2, round(2.5)=2`, which avoids systematic bias. C's `nearbyint` does the same by default.

**Why the affine zero point is $z=q_{\min}-\mathrm{round}(x'_{\min}/s)$.** We want the lower end of the range to land on the lowest code: $\mathrm{round}(x'_{\min}/s)+z=q_{\min}$. Real zero then maps to $q=\mathrm{round}(0)+z=z$ and dequantizes to $s(z-z)=0$ exactly; since $x'_{\min}\le0\le x'_{\max}$, $z$ lies in $[q_{\min},q_{\max}]$.

**Error model** (step size $\Delta=s$, values inside the range, no clipping).
1. *Deterministic bound.* $\hat x=s\,\mathrm{round}(x/s)$ and $|t-\mathrm{round}(t)|\le\tfrac12$ for every real $t$, so $|x-\hat x|=s\,|x/s-\mathrm{round}(x/s)|\le s/2$ (the affine case is the same after shifting by the integer $z$).
2. *Statistical model.* **Assume** the error $e=x-\hat x$ is uniform on $[-\Delta/2,\Delta/2]$. This is exact if $x$ is uniform over a whole number of bins, and a good approximation whenever the density of $x$ is roughly constant across one bin (step small compared with the spread of the data). Then
$$E[e]=0,\qquad E[e^2]=\frac1\Delta\int_{-\Delta/2}^{\Delta/2}e^2\,de=\frac1\Delta\cdot\frac{e^3}{3}\Big|_{-\Delta/2}^{\Delta/2}=\frac1\Delta\cdot\frac{2(\Delta/2)^3}{3}=\frac{\Delta^2}{12}.$$
3. *Consequence (6 dB per bit).* For a signal uniform on $[-A,A]$ quantized with $b$ bits over that range, $\Delta=2A/2^b$, signal power $A^2/3$, so $\mathrm{SQNR}=\frac{A^2/3}{\Delta^2/12}=\frac{4A^2}{\Delta^2}=2^{2b}$, i.e. $10\log_{10}2^{2b}\approx6.02\,b$ dB: every extra bit divides the MSE by 4. The test below checks $\mathrm{MSE}/(s^2/12)\approx1$ on uniform data.
4. Values outside the range are **clipped** (saturated), and their error $|x|-c$ is unbounded; the range choice trades clipping error against rounding error $\propto s^2$ (Section 2.2).

> 🗣️ **How to say it in the interview**: "For weights I'd use symmetric per-output-channel int8: the scale is the channel's absolute max over 127, the zero point is zero, so the integer GEMM has no cross terms. For activations that are mostly positive I'd use affine uint8 with the range extended to include zero so that zero is exactly representable. Within range the error is at most half a step, so MSE is about scale squared over twelve."
'''),
    ex(r'''
def _bshape(x, dim):
    """Shape that broadcasts a per-channel vector along `dim` of x."""
    s = [1] * x.dim(); s[dim] = -1
    return s


def quantize_symmetric(x, dim=None, qmax=127):
    """Symmetric int8 quantization.
    dim=None: per-tensor, scale is 0-d. dim=d: per-channel, one scale per index along dim d -> scale (x.shape[d],).
    scale = amax(|x|) / qmax (amax over all other dims), clamped to >= 1e-12 (all-zero channel).
    q = clamp(round(x / scale), -qmax - 1, qmax) as torch.int8.  Returns (q, scale)."""
    # TODO
    raise NotImplementedError


def dequantize_symmetric(q, scale, dim=None):
    """Inverse: q.to(scale.dtype) * scale (broadcast along dim if per-channel)."""
    # TODO
    raise NotImplementedError
''', r'''
def _bshape(x, dim):
    """Shape that broadcasts a per-channel vector along `dim` of x."""
    s = [1] * x.dim(); s[dim] = -1
    return s


def quantize_symmetric(x, dim=None, qmax=127):
    """Symmetric int8 quantization.
    dim=None: per-tensor, scale is 0-d. dim=d: per-channel, one scale per index along dim d -> scale (x.shape[d],).
    scale = amax(|x|) / qmax (amax over all other dims), clamped to >= 1e-12 (all-zero channel).
    q = clamp(round(x / scale), -qmax - 1, qmax) as torch.int8.  Returns (q, scale)."""
    if dim is None:
        scale = (x.abs().amax() / qmax).clamp(min=1e-12)
        sb = scale
    else:
        dim = dim % x.dim()
        amax = x.abs().movedim(dim, 0).reshape(x.shape[dim], -1).amax(dim=1)
        scale = (amax / qmax).clamp(min=1e-12)
        sb = scale.view(_bshape(x, dim))
    q = torch.round(x / sb).clamp(-qmax - 1, qmax).to(torch.int8)
    return q, scale


def dequantize_symmetric(q, scale, dim=None):
    """Inverse: q.to(scale.dtype) * scale (broadcast along dim if per-channel)."""
    sb = scale if dim is None else scale.view(_bshape(q, dim % q.dim()))
    return q.to(scale.dtype) * sb
'''),
    ex(r'''
def quantize_affine(x, dim=None, qmin=0, qmax=255):
    """Asymmetric (affine) uint8 quantization, per-tensor (dim=None) or per-channel along dim.
    lo = min(x.min, 0), hi = max(x.max, 0)  (over all dims except `dim`)
    scale = (hi - lo) / (qmax - qmin), clamped >= 1e-12
    zero_point = clamp(qmin - round(lo / scale), qmin, qmax)  (int64 tensor, 0-d or (C,))
    q = clamp(round(x / scale) + zero_point, qmin, qmax) as torch.uint8.
    Returns (q, scale, zero_point)."""
    # TODO
    raise NotImplementedError


def dequantize_affine(q, scale, zero_point, dim=None):
    """x_hat = (q - zero_point) * scale."""
    # TODO
    raise NotImplementedError
''', r'''
def quantize_affine(x, dim=None, qmin=0, qmax=255):
    """Asymmetric (affine) uint8 quantization, per-tensor (dim=None) or per-channel along dim.
    lo = min(x.min, 0), hi = max(x.max, 0)  (over all dims except `dim`)
    scale = (hi - lo) / (qmax - qmin), clamped >= 1e-12
    zero_point = clamp(qmin - round(lo / scale), qmin, qmax)  (int64 tensor, 0-d or (C,))
    q = clamp(round(x / scale) + zero_point, qmin, qmax) as torch.uint8.
    Returns (q, scale, zero_point)."""
    if dim is None:
        lo, hi = x.min().clamp(max=0), x.max().clamp(min=0)
        view = lambda t: t
    else:
        dim = dim % x.dim()
        flat = x.movedim(dim, 0).reshape(x.shape[dim], -1)
        lo, hi = flat.amin(1).clamp(max=0), flat.amax(1).clamp(min=0)
        view = lambda t: t.view(_bshape(x, dim))
    scale = ((hi - lo) / (qmax - qmin)).clamp(min=1e-12)
    zp = (qmin - torch.round(lo / scale)).clamp(qmin, qmax).to(torch.int64)
    q = (torch.round(x / view(scale)) + view(zp)).clamp(qmin, qmax).to(torch.uint8)
    return q, scale, zp


def dequantize_affine(q, scale, zero_point, dim=None):
    """x_hat = (q - zero_point) * scale."""
    if dim is None:
        return (q.to(torch.int64) - zero_point).to(scale.dtype) * scale
    sh = _bshape(q, dim % q.dim())
    return (q.to(torch.int64) - zero_point.view(sh)).to(scale.dtype) * scale.view(sh)
'''),
    code(r'''
# tests: quantization basics + error analysis + compare with torch's quantized tensors
assert same_values(torch.round(torch.tensor([0.5, 1.5, 2.5, -0.5, -2.5])), torch.tensor([0., 2., 2., -0., -2.]))  # half-to-even

gen = torch.Generator().manual_seed(0)
x = torch.randn(16, 64, dtype=torch.float64, generator=gen) * torch.linspace(0.1, 5, 16, dtype=torch.float64)[:, None]

# symmetric per-tensor: within range error <= s/2
q, s = quantize_symmetric(x)
assert q.dtype == torch.int8 and s.dim() == 0
xh = dequantize_symmetric(q, s)
assert ((x - xh).abs() <= s / 2 + 1e-12).all()
assert q.abs().max().item() == 127                        # the amax element maps to +-127

# per-channel along dim 0 (rows have very different ranges) -> much smaller error
qc, sc = quantize_symmetric(x, dim=0)
assert sc.shape == (16,)
xhc = dequantize_symmetric(qc, sc, dim=0)
assert ((x - xhc).abs() <= sc[:, None] / 2 + 1e-12).all()
mse_t, mse_c = ((x - xh) ** 2).mean().item(), ((x - xhc) ** 2).mean().item()
assert mse_c < 0.5 * mse_t, (mse_t, mse_c)

# all-zero channel must not produce NaN
z = torch.zeros(3, 4, dtype=torch.float64); z[1] = 1.0
qz, sz = quantize_symmetric(z, dim=0)
assert torch.isfinite(dequantize_symmetric(qz, sz, dim=0)).all()

# MSE ~ s^2 / 12 for uniform data (uniform quantization-noise model)
u = torch.rand(200_000, dtype=torch.float64, generator=gen) * 2 - 1
qu, su = quantize_symmetric(u)
ratio = ((u - dequantize_symmetric(qu, su)) ** 2).mean().item() / (su.item() ** 2 / 12)
assert 0.95 < ratio < 1.05, ratio

# affine: zero exactly representable, error <= s/2, full uint8 range used
xa = torch.cat([torch.rand(1000, dtype=torch.float64, generator=gen) * 6.0, torch.zeros(5, dtype=torch.float64)])  # post-ReLU-like
qa, sa, za = quantize_affine(xa)
assert qa.dtype == torch.uint8
xha = dequantize_affine(qa, sa, za)
assert (xha[-5:] == 0).all(), "zero must be exact"
assert ((xa - xha).abs() <= sa / 2 + 1e-12).all()
# for all-positive data affine uses all 256 levels; symmetric wastes the negative half -> ~4x MSE
mse_aff = ((xa - xha) ** 2).mean()
mse_sym = ((xa - dequantize_symmetric(*quantize_symmetric(xa))) ** 2).mean()
assert mse_aff < 0.35 * mse_sym, (mse_aff, mse_sym)
# negative-only and mixed ranges
xm = torch.randn(4, 50, dtype=torch.float64, generator=gen) - 2.0
qm, sm, zm = quantize_affine(xm, dim=0)
assert zm.shape == (4,) and ((xm - dequantize_affine(qm, sm, zm, dim=0)).abs() <= sm[:, None] / 2 + 1e-12).all()

# compare with torch's quantized tensors (guarded: backend availability varies)
try:
    xf = x.float()
    q1, s1, z1 = quantize_affine(xf)
    tq = torch.quantize_per_tensor(xf, float(s1), int(z1), torch.quint8).int_repr()
    d = (tq.int() - q1.int()).abs()
    assert d.max() <= 1 and (d == 0).float().mean() > 0.999       # off-by-one only at exact .5 ties (x*inv_s vs x/s)
    q2, s2 = quantize_symmetric(xf, dim=0)
    tq2 = torch.quantize_per_channel(xf, s2.double(), torch.zeros(16, dtype=torch.long), 0, torch.qint8).int_repr()
    d2 = (tq2.int() - q2.int()).abs()
    assert d2.max() <= 1 and (d2 == 0).float().mean() > 0.999
    print("   matches torch.quantize_per_tensor / quantize_per_channel")
except (RuntimeError, NotImplementedError) as e:
    print("   torch quantized backend unavailable, skipped:", type(e).__name__)
print(f"✅ quantization: per-tensor MSE {mse_t:.2e} vs per-channel {mse_c:.2e}; uniform-noise ratio {ratio:.3f}")
'''),
    md(r'''
### 2.2 Outliers: one huge value ruins the per-tensor scale
LLM activations contain a few **outlier channels** (magnitude ~100× the other channels). The per-tensor scale $s = \max|x|/127$ is inflated by the outliers → almost all other values get quantized to 0.

Remedies:
1. **Per-channel / per-token** scales (per-output-channel for weights; per-token for activations)
2. **Clipping**: use a percentile (e.g. 99.9%), or search for the clip value $c$ that minimizes MSE, with $s = c/127$; values beyond $c$ saturate. The error on normal values drops substantially, at the cost of a huge error on the outliers themselves (a trade-off)
3. **LLM.int8()**: compute the outlier channels separately in fp16 (mixed-precision decomposition)
4. **SmoothQuant**: activation outliers are **per-input-channel**, but a per-input-channel scale cannot be pulled out of the GEMM summation. So apply a mathematically equivalent transformation that migrates the difficulty from the activations to the weights:
$$Y = XW^\top = (X\,\mathrm{diag}(s)^{-1})(W\,\mathrm{diag}(s))^\top,\qquad s_j = \frac{\max|X_{:,j}|^{\alpha}}{\max|W_{:,j}|^{1-\alpha}}$$
Exactness: $(X\mathrm{diag}(s)^{-1})(W\mathrm{diag}(s))^\top=X\,\mathrm{diag}(s)^{-1}\mathrm{diag}(s)\,W^\top=XW^\top$. Effect on ranges: after smoothing, channel $j$ has $\max|X_{:,j}|/s_j=\max|X_{:,j}|^{1-\alpha}\max|W_{:,j}|^{1-\alpha}$ and $\max|W_{:,j}|\,s_j=\max|X_{:,j}|^{\alpha}\max|W_{:,j}|^{\alpha}$; at $\alpha=0.5$ **both** equal $\sqrt{\max|X_{:,j}|\max|W_{:,j}|}$, so an activation outlier of size $a$ is reduced to $\sqrt{a\cdot\max|W_{:,j}|}$ and the weight side absorbs the rest. $s$ can be fused offline into the preceding LayerNorm's weight, giving zero inference overhead.

> 🗣️ **How to say it in the interview**: "One outlier sets the per-tensor scale, so the step size becomes huge and every normal value rounds to zero. Clipping trades a big error on a few saturated values for a much smaller step for everything else. SmoothQuant is different: it's an exact reparameterization that divides activation channel j by s_j and multiplies weight column j by s_j, so the product is unchanged but the activation outliers are flattened."
'''),
    ex(r'''
def quantize_symmetric_clipped(x, pct=0.999, qmax=127):
    """Per-tensor symmetric int8 with percentile clipping.
    c = quantile(|x|, pct) (compute in float64 on the flattened tensor); scale = max(c, 1e-12) / qmax;
    q = clamp(round(x / scale), -qmax - 1, qmax) -> values beyond +-c saturate. Returns (q int8, scale 0-d)."""
    # TODO
    raise NotImplementedError


def smoothquant_scales(X, W, alpha=0.5):
    """X: (N, K) activations, W: (M, K) weights, Y = X @ W.T.
    Per input channel j: s_j = max|X[:, j]|^alpha / max|W[:, j]|^(1 - alpha)  (clamp amax >= 1e-8).
    Returns s (K,). Smoothed: X / s, W * s  (exactly the same product)."""
    # TODO
    raise NotImplementedError
''', r'''
def quantize_symmetric_clipped(x, pct=0.999, qmax=127):
    """Per-tensor symmetric int8 with percentile clipping.
    c = quantile(|x|, pct) (compute in float64 on the flattened tensor); scale = max(c, 1e-12) / qmax;
    q = clamp(round(x / scale), -qmax - 1, qmax) -> values beyond +-c saturate. Returns (q int8, scale 0-d)."""
    c = torch.quantile(x.abs().flatten().to(torch.float64), pct).to(x.dtype)
    scale = c.clamp(min=1e-12) / qmax
    q = torch.round(x / scale).clamp(-qmax - 1, qmax).to(torch.int8)
    return q, scale


def smoothquant_scales(X, W, alpha=0.5):
    """X: (N, K) activations, W: (M, K) weights, Y = X @ W.T.
    Per input channel j: s_j = max|X[:, j]|^alpha / max|W[:, j]|^(1 - alpha)  (clamp amax >= 1e-8).
    Returns s (K,). Smoothed: X / s, W * s  (exactly the same product)."""
    ax = X.abs().amax(dim=0).clamp(min=1e-8)
    aw = W.abs().amax(dim=0).clamp(min=1e-8)
    return ax ** alpha / aw ** (1 - alpha)
'''),
    code(r'''
# tests: outlier effect, clipping trade-off, SmoothQuant
gen = torch.Generator().manual_seed(0)
x = torch.randn(4096, dtype=torch.float64, generator=gen)
x[0] = 1000.0                                                   # one huge outlier
qt, st = quantize_symmetric(x)
qk, sk = quantize_symmetric_clipped(x, pct=0.999)
err_t = x - dequantize_symmetric(qt, st)
err_k = x - dequantize_symmetric(qk, sk)
frac_zero = (qt[1:] == 0).float().mean().item()
assert frac_zero > 0.9, frac_zero                               # almost all normal values collapse to 0
mse_norm_t, mse_norm_k = (err_t[1:] ** 2).mean().item(), (err_k[1:] ** 2).mean().item()
assert mse_norm_k < mse_norm_t / 100, (mse_norm_t, mse_norm_k)  # clipping: normal values way better
assert err_k[0].abs() > 900                                     # ... but the outlier is destroyed
print(f"   outlier: {100*frac_zero:.0f}% normals -> 0 with per-tensor; normal MSE {mse_norm_t:.1e} -> {mse_norm_k:.1e} with clipping")

# SmoothQuant on a toy linear layer with activation outlier channels
N, K, M = 256, 64, 32
X = torch.randn(N, K, dtype=torch.float64, generator=gen)
X[:, [3, 17, 40]] *= 50.0                                       # outlier input channels
W = torch.randn(M, K, dtype=torch.float64, generator=gen) * 0.1
Y = X @ W.T
s = smoothquant_scales(X, W, alpha=0.5)
assert s.shape == (K,)
Xs, Ws = X / s, W * s
assert is_close(Xs @ Ws.T, Y, atol=1e-9)                   # exact reparameterization

def fake_quant_linear(X, W):
    qx, sx = quantize_symmetric(X)                              # per-tensor activations
    qw, sw = quantize_symmetric(W, dim=0)                       # per-output-channel weights
    return dequantize_symmetric(qx, sx) @ dequantize_symmetric(qw, sw, dim=0).T

rel = lambda A: ((A - Y).norm() / Y.norm()).item()
e_plain, e_smooth = rel(fake_quant_linear(X, W)), rel(fake_quant_linear(Xs, Ws))
assert e_smooth < 0.5 * e_plain, (e_plain, e_smooth)
# per-channel max of smoothed activations is much flatter
spread = lambda A: (A.abs().amax(0).max() / A.abs().amax(0).median()).item()
assert spread(Xs) < spread(X) / 3
print(f"✅ outliers / SmoothQuant: W8A8 rel err {e_plain:.3%} -> {e_smooth:.3%}; act channel spread {spread(X):.0f}x -> {spread(Xs):.1f}x")
'''),
    md(r'''
### 2.3 int8 GEMM with int32 accumulation
$y_{nm} = \sum_k x_{nk} w_{mk} \approx \sum_k (s_x q^x_{nk})(s^w_m q^w_{mk}) = s_x s^w_m \underbrace{\sum_k q^x_{nk} q^w_{mk}}_{\text{int32 accumulate}}$

Notation: $x\in\mathbb R^{N\times K}$ activations (row $n$ = token), $w\in\mathbb R^{M\times K}$ weights (row $m$ = output channel), $y=xw^\top\in\mathbb R^{N\times M}$; $s_x$ a scalar, $s^w_m$ one scale per output channel.

- **Accumulation bound.** An int8 value lies in $[-128,127]$, so each product satisfies $|q^x q^w| \le 128^2 = 2^{14}$ and a sum of $K$ products satisfies $|\sum_k q^xq^w|\le K\cdot2^{14}$. It fits in int32 (max $2^{31}-1$) for every input iff $K\cdot 2^{14}\le 2^{31}-1$, i.e. $K \le \lfloor(2^{31}-1)/2^{14}\rfloor = 131071$ (with the restricted range $[-127,127]$ slightly more). int16 (max 32767) can already overflow at $K=2$, which is why int8 kernels always accumulate in int32.
- **Which scales factor out.** $\sum_k (s_x q^x_{nk})(s^w_m q^w_{mk})=s_xs^w_m\sum_kq^x_{nk}q^w_{mk}$ only because neither scale depends on $k$. Per-tensor / per-token (index $n$) for activations and per-output-channel (index $m$) for weights are allowed; a per-input-channel scale $s_k$ would stay inside the sum.
- **Error bound, derived** (no clipping). Write $x=\hat x+e^x$, $w=\hat w+e^w$ with $|e^x|\le s_x/2$, $|e^w_{mk}|\le s^w_m/2$ (Section 2.1). Then
$$xw-\hat x\hat w=x w-(x-e^x)(w-e^w)=x\,e^w+e^x\,w-e^xe^w,$$
and by the triangle inequality, summing over $k$:
$$|\hat y_{nm} - y_{nm}| \le \tfrac{s^w_m}{2}\sum_k|x_{nk}| + \tfrac{s_x}{2}\sum_k|w_{mk}| + K\tfrac{s_x s^w_m}{4}.$$
The typical error is far below this worst case: if the $K$ error terms are roughly independent with mean zero, their sum has standard deviation $\propto\sqrt K$, while the bound grows like $K$ (tested: mean error/bound $<0.1$).
- When converting the int32 result to float32, integers above $2^{24}$ lose precision (usually irrelevant: after multiplying by the scale the relative error is $\sim 10^{-7}$)

> 🗣️ **How to say it in the interview**: "The inner product runs entirely in integers with int32 accumulation, and the scales factor out of the sum because one depends only on the row and the other only on the output column. Each product is at most 2 to the 14, so int32 can't overflow until K exceeds about 131 thousand. For the test I'll check the error against the analytic worst-case bound elementwise, and also check that the typical relative error is around a percent."
'''),
    ex(r'''
def int8_linear(qx, sx, qw, sw):
    """qx: (N, K) int8 activations with per-tensor scale sx (0-d float tensor);
    qw: (M, K) int8 weights with per-output-channel scale sw (M,).
    acc = qx @ qw.T computed in torch.int32 (no float inside the dot product!), then
    y = acc * sx * sw[None, :] in sw's dtype. Returns (N, M)."""
    # TODO
    raise NotImplementedError
''', r'''
def int8_linear(qx, sx, qw, sw):
    """qx: (N, K) int8 activations with per-tensor scale sx (0-d float tensor);
    qw: (M, K) int8 weights with per-output-channel scale sw (M,).
    acc = qx @ qw.T computed in torch.int32 (no float inside the dot product!), then
    y = acc * sx * sw[None, :] in sw's dtype. Returns (N, M)."""
    acc = qx.to(torch.int32) @ qw.to(torch.int32).T          # (N, M) int32, exact
    return acc.to(sw.dtype) * (sx * sw)[None, :]
'''),
    code(r'''
# tests: int8 GEMM vs float GEMM, analytic bound, overflow limit
gen = torch.Generator().manual_seed(0)
N, K, M = 32, 512, 48
x = torch.randn(N, K, dtype=torch.float64, generator=gen)
w = torch.randn(M, K, dtype=torch.float64, generator=gen) * 0.05
qx, sx = quantize_symmetric(x)
qw, sw = quantize_symmetric(w, dim=0)
y8 = int8_linear(qx, sx, qw, sw)
y = x @ w.T
# integer path == dequantize-then-float-matmul (exact up to float64 rounding)
assert is_close(y8, dequantize_symmetric(qx, sx) @ dequantize_symmetric(qw, sw, dim=0).T, atol=1e-9)
bound = (sw[None, :] / 2) * x.abs().sum(1, keepdim=True) + (sx / 2) * w.abs().sum(1)[None, :] + K * sx * sw[None, :] / 4
assert ((y8 - y).abs() <= bound + 1e-12).all()
rel = ((y8 - y).norm() / y.norm()).item()
assert rel < 0.03, rel
typical_over_bound = ((y8 - y).abs() / bound).mean().item()
assert typical_over_bound < 0.1                                   # random-sign errors: ~sqrt(K), not K
max_safe_K = (2 ** 31 - 1) // (128 * 128)
assert max_safe_K == 131071
# worst case accumulation actually fits in int32 at that K
assert 128 * 128 * max_safe_K <= 2 ** 31 - 1 < 128 * 128 * (max_safe_K + 1)
print(f"✅ int8 GEMM: rel err {rel:.3%}, mean |err|/bound {typical_over_bound:.3f}, int32 safe up to K={max_safe_K}")
'''),

    # =================================================================== 3. sampling
    md(r'''
## 3. Sampling without `torch.topk` / `torch.sort`

### 3.1 Top-k via `torch.kthvalue`
**Definition.** For logits $\ell\in\mathbb R^V$ and $1\le k\le V$, top-k sampling draws from $\mathrm{softmax}(\ell/T)$ restricted to a set $S_k$ of $k$ indices with the largest values and renormalized: $\pi(i)=e^{\ell_i/T}/\sum_{j\in S_k}e^{\ell_j/T}$ for $i\in S_k$, else 0. Temperature $T>0$ does not change the order, so $S_k$ is the same before or after dividing by $T$. If values tie at the boundary, "the $k$ largest" is not unique, so a tie-break rule is part of the definition.

`torch.kthvalue(x, k)` returns the k-th **smallest** (O(V) selection), so the k-th largest = `kthvalue(x, V-k+1)`. With the threshold $\tau$ = the k-th largest value (counting multiplicity):
- $c=\#\{i:x_i>\tau\}\le k-1$ (otherwise $\tau$ would be at most the $(k{+}1)$-th largest) and $\#\{i:x_i\ge\tau\}\ge k$ (by definition), so the number needed from the ties, $k-c$, satisfies $1\le k-c\le\#\{i:x_i=\tau\}$
- **Deterministic tie-break**: among the elements with `x == τ`, take $k-c$ of them in increasing index order (counting with `cumsum`), which therefore gives **exactly k** elements, all $\ge$ every dropped element

When there are ties, which index `torch.topk` returns is undefined (it may differ between CPU and GPU), which is exactly the point the interviewer wants you to discuss when asking "without topk".

Complexity: sort is $O(V\log V)$; selection (quickselect / introselect) is $O(V)$ on average. For $V \approx 10^5$ the difference is noticeable; radix select is commonly used on GPU.

> 🗣️ **How to say it in the interview**: "I'll find the k-th largest value with a selection primitive, which is linear time, then keep everything strictly above it, and among values equal to the threshold I keep the lowest indices until I have exactly k. That makes the result deterministic under ties, which topk doesn't guarantee."
'''),
    ex(r'''
def topk_mask(logits, k):
    """logits (..., V) -> bool mask (..., V) with EXACTLY k True per row: the k largest values;
    ties at the threshold broken by LOWER index first. No torch.topk / sort / argsort.
    Hint: torch.kthvalue(x, k) is the k-th SMALLEST."""
    # TODO
    raise NotImplementedError


def quickselect_kth_largest(xs, k):
    """Pure-Python reference: k-th largest value (1-indexed, counting multiplicity) of list xs.
    Deterministic pivot = middle element; three-way partition so duplicates terminate. Average O(n)."""
    # TODO
    raise NotImplementedError
''', r'''
def topk_mask(logits, k):
    """logits (..., V) -> bool mask (..., V) with EXACTLY k True per row: the k largest values;
    ties at the threshold broken by LOWER index first. No torch.topk / sort / argsort.
    Hint: torch.kthvalue(x, k) is the k-th SMALLEST."""
    V_ = logits.shape[-1]
    assert 1 <= k <= V_
    thr = torch.kthvalue(logits, V_ - k + 1, dim=-1, keepdim=True).values   # k-th largest
    gt = logits > thr
    need = k - gt.sum(-1, keepdim=True)                                     # >= 1
    eq = logits == thr
    return gt | (eq & (eq.long().cumsum(-1) <= need))


def quickselect_kth_largest(xs, k):
    """Pure-Python reference: k-th largest value (1-indexed, counting multiplicity) of list xs.
    Deterministic pivot = middle element; three-way partition so duplicates terminate. Average O(n)."""
    a = list(xs)
    assert 1 <= k <= len(a)
    while True:
        pivot = a[len(a) // 2]
        hi = [v for v in a if v > pivot]
        n_eq = sum(1 for v in a if v == pivot)
        if k <= len(hi):
            a = hi
        elif k <= len(hi) + n_eq:
            return pivot
        else:
            k -= len(hi) + n_eq
            a = [v for v in a if v < pivot]
'''),
    code(r'''
# tests: top-k mask without topk; ties deterministic; quickselect reference
gen = torch.Generator().manual_seed(0)
L = torch.randn(6, 50, generator=gen)
for k in [1, 5, 50]:
    m = topk_mask(L, k)
    ref = torch.zeros_like(m).scatter_(1, L.topk(k, dim=-1).indices, True)    # topk only in the test
    assert same_values(m, ref) and (m.sum(-1) == k).all()
ties = torch.tensor([[1., 3., 3., 3., 0.], [2., 2., 2., 2., 2.]])
assert same_values(topk_mask(ties, 2), [[False, True, True, False, False], [True, True, False, False, False]])
assert same_values(topk_mask(ties, 4)[0], [True, True, True, True, False])
Li = torch.randint(0, 4, (3, 20), generator=gen).float()                    # heavy ties
for k in [1, 3, 7, 20]:
    m = topk_mask(Li, k)
    assert (m.sum(-1) == k).all()
    for r in range(3):                                                      # kept values >= dropped values
        if k < 20:
            assert Li[r][m[r]].min() >= Li[r][~m[r]].max()
# quickselect vs sorted() on random lists with duplicates
rng = random.Random(0)
for _ in range(200):
    xs = [rng.randint(-5, 5) for _ in range(rng.randint(1, 30))]
    k = rng.randint(1, len(xs))
    assert quickselect_kth_largest(xs, k) == sorted(xs, reverse=True)[k - 1]
row = L[0].tolist()
assert quickselect_kth_largest(row, 7) == torch.kthvalue(L[0], 50 - 7 + 1).values.item()
print("✅ topk_mask (kthvalue, deterministic ties) + quickselect")
'''),
    md(r'''
### 3.2 Top-k / min-p sampling, sort-free top-p, repetition penalty

Notation: $p=\mathrm{softmax}(\ell)\in\Delta^{V}$; every filter below returns a keep-set $S$, and sampling is from $p$ restricted to $S$ and renormalized.
- **min-p** (Nguyen et al. 2024): $S=\{i: p_i \ge p_{\min}\cdot \max_j p_j\}$. The threshold adapts to model confidence: when the model is very sure only a few tokens survive, and when it is uncertain many are kept. Equivalent in log space to $\ell_i \ge \ell_{\max} + \log p_{\min}$ (no softmax needed): with $Z=\sum_je^{\ell_j}$, $p_i\ge p_{\min}p_{\max}\iff \ell_i-\log Z\ge\log p_{\min}+\ell_{\max}-\log Z$, and $\log Z$ cancels. The argmax always satisfies it because $p_{\min}\le1$.
- **Top-p (nucleus), definition.** Order tokens by decreasing probability (ties: lower index first), $p_{(1)}\ge p_{(2)}\ge\dots$, with cumulative sums $c_n=\sum_{r\le n}p_{(r)}$. The nucleus is the **smallest prefix** whose mass reaches $p$: $S=\{(1),\dots,(n^*)\}$ with $n^*=\min\{n: c_n\ge p\}$.
- **Top-p without sort**: token $i$ is kept ⇔ "the total probability of the tokens ranked ahead of it" $< p$. "Ranked ahead" = larger probability, or equal probability and smaller index. Compute it directly with a pairwise comparison matrix $(V\times V)$:
$$\text{mass\_before}_i = \sum_j p_j\,\mathbb 1[p_j > p_i \lor (p_j = p_i \land j < i)],\qquad \text{keep}_i = \text{mass\_before}_i < p$$
Why this equals the definition: the token at rank $r$ has $\text{mass\_before}=c_{r-1}$ ($c_0=0$). For $r\le n^*$, $r-1<n^*$ so $c_{r-1}<p$ (kept); for $r>n^*$, $c_{r-1}\ge c_{n^*}\ge p$ because the $c_n$ are nondecreasing (dropped). The token that *crosses* the threshold is kept, and the top-1 token is always kept ($c_0=0<p$).
$O(V^2)$ memory, so it only suits small V / explaining the idea; in production use sort, or truncate with top-k first and then sort. The reference uses `sort(stable=True)` for checking.
- **Repetition penalty** (CTRL): for tokens that have already appeared, **divide** the logit by $\theta$ when `logit > 0` and **multiply** it by $\theta$ when `logit < 0` ($\theta>1$). Being **sign-aware** is crucial: dividing a negative logit by $\theta$ makes it **larger** → the token becomes more likely to be sampled (a classic bug). Each token is penalized only once (regardless of how many times it appeared); frequency / presence penalty (as exposed by common LLM APIs) instead does `logit -= α·count + β·[count>0]`.

> 🗣️ **How to say it in the interview**: "For top-p without sorting I don't need the order itself, only for each token the mass of tokens ranked ahead of it. A pairwise comparison gives that in one vectorized expression; it's quadratic in vocab size, so in production I'd first truncate with top-k and then sort a small set. For repetition penalty I have to be sign-aware: dividing a negative logit by the penalty would actually increase its probability."
'''),
    ex(r'''
def sample_top_k(logits, k, temperature=1.0, generator=None):
    """logits (B, V) -> (B,) long. Sample from softmax(logits / temperature) restricted to topk_mask (renormalized)."""
    # TODO
    raise NotImplementedError


def min_p_filter(logits, min_p):
    """logits (B, V) -> filtered logits (B, V): keep tokens with prob >= min_p * max prob, others -inf.
    The argmax is always kept."""
    # TODO
    raise NotImplementedError


def top_p_mask_nosort(logits, p):
    """logits (B, V) -> bool keep-mask (B, V) for nucleus sampling WITHOUT sort.
    Order = prob descending, ties by lower index. Keep token i iff (total prob of tokens before i) < p.
    (So the top-1 token is always kept.)"""
    # TODO
    raise NotImplementedError


def apply_repetition_penalty(logits, prev_ids, penalty):
    """logits (B, V) float; prev_ids (B, T) long (previously generated tokens, may repeat).
    For each distinct previous token: logit > 0 -> logit / penalty; else logit * penalty.
    Returns a NEW tensor; input unchanged."""
    # TODO
    raise NotImplementedError
''', r'''
def sample_top_k(logits, k, temperature=1.0, generator=None):
    """logits (B, V) -> (B,) long. Sample from softmax(logits / temperature) restricted to topk_mask (renormalized)."""
    z = logits / temperature
    z = z.masked_fill(~topk_mask(z, k), float("-inf"))
    probs = torch.softmax(z, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def min_p_filter(logits, min_p):
    """logits (B, V) -> filtered logits (B, V): keep tokens with prob >= min_p * max prob, others -inf.
    The argmax is always kept."""
    probs = torch.softmax(logits, dim=-1)
    keep = probs >= min_p * probs.amax(dim=-1, keepdim=True)
    return logits.masked_fill(~keep, float("-inf"))


def top_p_mask_nosort(logits, p):
    """logits (B, V) -> bool keep-mask (B, V) for nucleus sampling WITHOUT sort.
    Order = prob descending, ties by lower index. Keep token i iff (total prob of tokens before i) < p.
    (So the top-1 token is always kept.)"""
    probs = torch.softmax(logits, dim=-1)                     # (B, V)
    pi = probs.unsqueeze(-1)                                  # (B, V_i, 1)
    pj = probs.unsqueeze(-2)                                  # (B, 1, V_j)
    idx = torch.arange(probs.shape[-1])
    before = (pj > pi) | ((pj == pi) & (idx[None, :] < idx[:, None]))   # (B, V_i, V_j): j ranked before i
    mass_before = (before.to(probs.dtype) * pj).sum(-1)
    return mass_before < p


def apply_repetition_penalty(logits, prev_ids, penalty):
    """logits (B, V) float; prev_ids (B, T) long (previously generated tokens, may repeat).
    For each distinct previous token: logit > 0 -> logit / penalty; else logit * penalty.
    Returns a NEW tensor; input unchanged."""
    vals = logits.gather(-1, prev_ids)                        # duplicates read the same ORIGINAL value
    vals = torch.where(vals > 0, vals / penalty, vals * penalty)
    return logits.scatter(-1, prev_ids, vals)                 # duplicates write identical values -> applied once
'''),
    code(r'''
# tests: seeded distribution checks + references
gen = torch.Generator().manual_seed(0)
Vv, k, T, n = 10, 4, 0.7, 40_000
logits = torch.randn(Vv, generator=gen, dtype=torch.float64) * 1.5
samples = sample_top_k(logits.expand(n, Vv), k, T, generator=gen)
counts = torch.bincount(samples, minlength=Vv).double()
z = logits / T
kept_ref = torch.zeros(Vv, dtype=torch.bool); kept_ref[z.topk(k).indices] = True   # reference mask (continuous logits: no ties)
expected = torch.softmax(z.masked_fill(~kept_ref, float("-inf")), -1)
assert (counts[~kept_ref] == 0).all(), "sampled outside top-k"
freq = counts / n
tol = 5 * torch.sqrt(expected * (1 - expected) / n) + 1e-4                 # 5-sigma binomial band
assert ((freq - expected).abs() <= tol).all(), (freq, expected)

# min-p: equivalent log-space rule; extremes; sampling only from kept set
L = torch.randn(4, 30, generator=gen, dtype=torch.float64) * 2
for mp in [0.0, 0.05, 0.3, 1.0]:
    f = min_p_filter(L, mp)
    keep = torch.isfinite(f)
    if 0 < mp:
        assert same_values(keep, L >= L.amax(-1, keepdim=True) + math.log(mp) - 1e-12)
    assert keep.gather(1, L.argmax(-1, keepdim=True)).all()
assert torch.isfinite(min_p_filter(L, 0.0)).all() and (torch.isfinite(min_p_filter(L, 1.0)).sum(-1) == 1).all()
s = torch.multinomial(torch.softmax(min_p_filter(L[:1], 0.1), -1).expand(5000, -1), 1, generator=gen).squeeze(1)
assert torch.isfinite(min_p_filter(L[:1], 0.1)[0, s]).all()

# top-p without sort vs sort-based reference (stable sort -> same tie order)
def top_p_mask_ref(logits, p):
    probs = torch.softmax(logits, -1)
    sp, si = probs.sort(dim=-1, descending=True, stable=True)
    keep_sorted = (sp.cumsum(-1) - sp) < p
    return torch.zeros_like(keep_sorted).scatter(-1, si, keep_sorted)
L = torch.randn(8, 40, generator=gen, dtype=torch.float64) * 2
for p in [0.1, 0.5, 0.9, 0.99]:
    assert same_values(top_p_mask_nosort(L, p), top_p_mask_ref(L, p))
tie = torch.log(torch.tensor([[0.4, 0.2, 0.2, 0.1, 0.1]], dtype=torch.float64))
assert same_values(top_p_mask_nosort(tie, 0.5), [[True, True, False, False, False]])   # tie -> lower index wins
assert same_values(top_p_mask_nosort(tie, 0.7), [[True, True, True, False, False]])
assert top_p_mask_nosort(tie, 1e-9).sum() == 1                                        # top-1 always kept

# repetition penalty: sign-aware, applied once per distinct token, vs loop reference
lg = torch.tensor([[2.0, -1.0, 0.5, -3.0, 1.0]], dtype=torch.float64)
prev = torch.tensor([[0, 1, 1, 1, 3]])
out = apply_repetition_penalty(lg, prev, 2.0)
assert same_values(out, [[1.0, -2.0, 0.5, -6.0, 1.0]]) and lg[0, 0] == 2.0          # input untouched
pr = lambda t: torch.softmax(t, -1)
assert (pr(out)[0, [0, 1, 3]] < pr(lg)[0, [0, 1, 3]]).all()                        # penalized tokens less likely
naive = lg.clone(); naive[0, [0, 1, 3]] /= 2.0                                     # the classic bug
assert pr(naive)[0, 1] > pr(lg)[0, 1]                                              # bug: negative logit gets MORE likely
B_, V_ = 3, 12
Lr = torch.randn(B_, V_, generator=gen, dtype=torch.float64)
Pr = torch.randint(0, V_, (B_, 7), generator=gen)
ref = Lr.clone()
for b in range(B_):
    for t in set(Pr[b].tolist()):
        ref[b, t] = Lr[b, t] / 1.3 if Lr[b, t] > 0 else Lr[b, t] * 1.3
assert is_close(apply_repetition_penalty(Lr, Pr, 1.3), ref)
print("✅ top-k sampling distribution, min-p, top-p without sort, repetition penalty")
'''),

    # =================================================================== 4. greedy / beam
    md(r'''
## 4. Greedy & beam search returning the sequence log-probability

Toy "model": `step_fn(seqs: (N, t) long) -> (N, V) log-probs`, a deterministic function of the prefix (a bigram matrix + a prefix-sum term), so that we can check against **exhaustive search**.

**Objective.** Given a prompt $x$, a continuation $y=(y_1,\dots,y_n)$ is *complete* if $y_n=\text{EOS}$ or $n=$ `max_new`. Its log-probability is $\log p(y\mid x)=\sum_{t=1}^{n}\log p(y_t \mid x,y_{<t})$, including the EOS step. Decoding seeks
$$y^\star=\arg\max_{y\ \text{complete}}\ \frac{\log p(y\mid x)}{|y|^{\alpha}}.$$
Exhaustive search costs $O(V^{\text{max\_new}})$ model calls. **Beam search is a heuristic**: at each length it keeps only the `beam` best partial hypotheses by accumulated log-prob, so it can miss $y^\star$ (a prefix that looks bad early may have the best completion). Greedy is beam = 1. The tests compare against exhaustive search, where a beam at least as large as the number of alive prefixes is exact.

**Conventions**:
- The generated token sequence includes EOS
- **Length normalization**: $\text{score} = \log p / |y|^{\alpha}$ ($\alpha=0$: raw log-prob; $\alpha=1$: mean per-token log-prob; GNMT uses $((5+|y|)/6)^\alpha$). **Why it is needed**: every term $\log p(y_t\mid\cdot)\le0$, so extending a hypothesis can only lower its raw score; with $\alpha=0$ the search is biased toward short outputs (stopping early is "free").
  *Fact (tested):* the $\alpha=1$ optimum is never shorter than the $\alpha=0$ optimum. Proof: let $y_0$ be the $\alpha=0$ optimum, length $l_0$, log-prob $L_0\le0$. Any shorter complete $y$ (length $l<l_0$) has $L\le L_0$, hence $L/l\le L_0/l\le L_0/l_0$ (the last step: $L_0\le0$ and $l<l_0$). So no shorter sequence beats $y_0$ under $\alpha=1$.
- **Finished hypotheses**: when a candidate picks EOS → move it into that example's finished pool (only EOS candidates with rank < beam are accepted, the HF rule), and the alive beams continue; at `max_new`, the alive ones are also added to the pool; finally pick the best by normalized score
- Take **2·beam** candidates per step. Why that suffices: each of the `beam` parents has exactly one EOS extension, so at most `beam` of all `beam·V` candidates end in EOS; among the top `2·beam` at least `beam` are therefore non-EOS, enough to refill every alive slot
- **Initialization** `scores = [0, -inf, -inf, ...]`: at the start all beams are the same prompt; without this you get beam copies of duplicate candidates
- **Batched**: store alive sequences as `(B*beam, t)` and call `step_fn` only once per step; after `view(B, beam*V)` run topk independently per example; `parent = idx // V`, `token = idx % V`

> 🗣️ **How to say it in the interview**: "I keep alive sequences flattened as B times beam rows so the model runs once per step. Scores start at zero for beam zero and minus infinity for the rest, otherwise the first step yields beam identical copies. I take the top two-times-beam candidates per example, route EOS candidates to a finished pool and the rest to the next beam. The final answer is the best finished hypothesis by length-normalized log probability. To test, I'll compare against exhaustive enumeration on a tiny vocabulary."
'''),
    code(r'''
def make_toy_model(V, seed=0):
    """Deterministic toy LM: next-token log-probs depend on the last token and on sum(prefix) % V."""
    g = torch.Generator().manual_seed(seed)
    A = torch.randn(V, V, generator=g, dtype=torch.float64) * 2.0
    Cm = torch.randn(V, V, generator=g, dtype=torch.float64)
    def step_fn(seqs):                         # (N, t) long -> (N, V) float64 log-probs
        return torch.log_softmax(A[seqs[:, -1]] + Cm[seqs.sum(-1) % V], dim=-1)
    return step_fn

def sequence_logprob(step_fn, prompt, tokens):
    """Score a continuation: sum of log p(token_t | prompt + tokens_<t)."""
    seq, total = prompt.clone(), 0.0
    for t in tokens:
        total += step_fn(seq[None])[0, t].item()
        seq = torch.cat([seq, torch.tensor([t])])
    return total

def exhaustive_best(step_fn, prompt, V, max_new, eos, alpha=0.0):
    """Enumerate every continuation (ends at EOS or at max_new tokens); best by logp / len**alpha."""
    best = None
    def rec(seq, gen, lp):
        nonlocal best
        if gen and (gen[-1] == eos or len(gen) == max_new):
            sc = lp / len(gen) ** alpha
            if best is None or sc > best[2]:
                best = (gen, lp, sc)
            return
        lps = step_fn(seq[None])[0]
        for v in range(V):
            rec(torch.cat([seq, torch.tensor([v])]), gen + [v], lp + lps[v].item())
    rec(prompt.clone(), [], 0.0)
    return best
print("toy model + exhaustive reference ready")
'''),
    ex(r'''
def greedy_decode(step_fn, prompts, max_new, eos):
    """prompts (B, t0) long. Batched greedy decoding; a row stops after emitting EOS (later steps pad with EOS
    and add 0 log-prob). Returns list of B tuples (tokens: list[int] incl. EOS if emitted, logprob: float)."""
    # TODO
    raise NotImplementedError
''', r'''
def greedy_decode(step_fn, prompts, max_new, eos):
    """prompts (B, t0) long. Batched greedy decoding; a row stops after emitting EOS (later steps pad with EOS
    and add 0 log-prob). Returns list of B tuples (tokens: list[int] incl. EOS if emitted, logprob: float)."""
    B, t0 = prompts.shape
    seqs = prompts.clone()
    logp = torch.zeros(B, dtype=torch.float64)
    done = torch.zeros(B, dtype=torch.bool)
    length = torch.zeros(B, dtype=torch.long)
    for _ in range(max_new):
        lp = step_fn(seqs)                                           # (B, V)
        tok = torch.where(done, torch.full((B,), eos), lp.argmax(-1))
        logp += torch.where(done, torch.zeros(B, dtype=lp.dtype), lp.gather(1, tok[:, None]).squeeze(1))
        length += (~done).long()
        seqs = torch.cat([seqs, tok[:, None]], dim=1)
        done |= tok == eos
        if done.all():
            break
    return [(seqs[b, t0:t0 + length[b]].tolist(), logp[b].item()) for b in range(B)]
'''),
    ex(r'''
def beam_search(step_fn, prompts, beam, max_new, eos, alpha=0.0):
    """prompts (B, t0) long. Batched beam search with alive sequences stored as (B*beam, t).
    Init scores (B, beam) = [0, -inf, ...]. Each step: candidates (B, beam*V) = scores + logprobs;
    take top min(2*beam, beam*V); EOS candidates with rank < beam -> finished pool (tokens incl. EOS, logp);
    other finite candidates fill the next beam slots in rank order (unfilled slots: score -inf).
    After max_new steps add finite alive beams to the pool.
    Returns list of B tuples (tokens list[int], logprob float, score = logprob / len(tokens)**alpha) -- the best by score."""
    # TODO
    raise NotImplementedError
''', r'''
def beam_search(step_fn, prompts, beam, max_new, eos, alpha=0.0):
    """prompts (B, t0) long. Batched beam search with alive sequences stored as (B*beam, t).
    Init scores (B, beam) = [0, -inf, ...]. Each step: candidates (B, beam*V) = scores + logprobs;
    take top min(2*beam, beam*V); EOS candidates with rank < beam -> finished pool (tokens incl. EOS, logp);
    other finite candidates fill the next beam slots in rank order (unfilled slots: score -inf).
    After max_new steps add finite alive beams to the pool.
    Returns list of B tuples (tokens list[int], logprob float, score = logprob / len(tokens)**alpha) -- the best by score."""
    B, t0 = prompts.shape
    NEG = float("-inf")
    seqs = prompts.repeat_interleave(beam, dim=0)                       # (B*beam, t0)
    scores = torch.full((B, beam), NEG, dtype=torch.float64)
    scores[:, 0] = 0.0                                                  # avoid beam identical copies
    finished = [[] for _ in range(B)]
    for _ in range(max_new):
        lp = step_fn(seqs)                                              # (B*beam, V)
        V_ = lp.shape[-1]
        cand = (scores.unsqueeze(-1) + lp.view(B, beam, V_)).view(B, beam * V_)
        n_cand = min(2 * beam, beam * V_)
        top_s, top_i = cand.topk(n_cand, dim=-1)
        parent, token = top_i // V_, top_i % V_
        new_seqs = torch.full((B * beam, seqs.shape[1] + 1), eos, dtype=torch.long)
        new_scores = torch.full((B, beam), NEG, dtype=torch.float64)
        for b in range(B):
            j = 0
            for c in range(n_cand):
                s = top_s[b, c].item()
                if s == NEG or j == beam:
                    break
                src = seqs[b * beam + parent[b, c].item()]
                tok = token[b, c].item()
                if tok == eos:
                    if c < beam:
                        finished[b].append((src[t0:].tolist() + [eos], s))
                else:
                    new_seqs[b * beam + j, :-1] = src
                    new_seqs[b * beam + j, -1] = tok
                    new_scores[b, j] = s
                    j += 1
        seqs, scores = new_seqs, new_scores
        if torch.isinf(scores).all():
            break
    for b in range(B):
        for j in range(beam):
            if scores[b, j].item() > NEG:
                finished[b].append((seqs[b * beam + j, t0:].tolist(), scores[b, j].item()))
    out = []
    for b in range(B):
        toks, lp_ = max(finished[b], key=lambda h: h[1] / len(h[0]) ** alpha)
        out.append((toks, lp_, lp_ / len(toks) ** alpha))
    return out
'''),
    code(r'''
# tests: greedy / beam vs exhaustive on a tiny vocab
def ref_beam(step_fn, prompts, beam, max_new, eos, alpha):
    """Unbatched reference that follows the beam_search docstring literally (one example at a time)."""
    out = []
    for prompt in prompts:
        alive, fin = [(0.0, [])], []
        for _ in range(max_new):
            if not alive:
                break
            lp = step_fn(torch.stack([torch.cat([prompt, torch.tensor(t, dtype=torch.long)]) for _, t in alive]))
            cands = sorted(((sc + lp[i, v].item(), i, v) for i, (sc, _) in enumerate(alive) for v in range(lp.shape[1])),
                           key=lambda c: -c[0])[:2 * beam]
            nxt = []
            for rank, (sc, i, v) in enumerate(cands):
                toks = alive[i][1] + [v]
                if v == eos:
                    if rank < beam:
                        fin.append((toks, sc))
                elif len(nxt) < beam:
                    nxt.append((sc, toks))
            alive = nxt
        fin += [(toks, sc) for sc, toks in alive]
        toks, lp_ = max(fin, key=lambda h: h[1] / len(h[0]) ** alpha)
        out.append((toks, lp_, lp_ / len(toks) ** alpha))
    return out

V4, EOS, MAXN = 4, 0, 4
for seed in range(3):
    step_fn = make_toy_model(V4, seed)
    prompts = torch.tensor([[1], [2], [3]])
    gres = greedy_decode(step_fn, prompts, MAXN, EOS)
    for b in range(3):
        toks, lp = gres[b]
        assert abs(lp - sequence_logprob(step_fn, prompts[b], toks)) < 1e-10
        assert (toks[-1] == EOS) or len(toks) == MAXN
    for alpha in [0.0, 1.0]:
        b1 = beam_search(step_fn, prompts, beam=1, max_new=MAXN, eos=EOS, alpha=alpha)
        if alpha == 0.0:                      # beam=1 + no normalization == greedy
            assert [r[0] for r in b1] == [g[0] for g in gres]
        big = beam_search(step_fn, prompts, beam=128, max_new=MAXN, eos=EOS, alpha=alpha)   # >= #alive -> exact
        mid = beam_search(step_fn, prompts, beam=3, max_new=MAXN, eos=EOS, alpha=alpha)
        for b in range(3):
            ex_toks, ex_lp, ex_sc = exhaustive_best(step_fn, prompts[b], V4, MAXN, EOS, alpha)
            assert big[b][0] == ex_toks and abs(big[b][1] - ex_lp) < 1e-10, (seed, alpha, b)
            for toks, lp, sc in (big[b], mid[b], b1[b]):
                assert abs(lp - sequence_logprob(step_fn, prompts[b], toks)) < 1e-10   # reported logp is real
                assert sc <= ex_sc + 1e-12                                              # nothing beats exhaustive
        for w_ in (2, 3):                     # same result as a literal one-example-at-a-time reference
            got = beam_search(step_fn, prompts, beam=w_, max_new=MAXN, eos=EOS, alpha=alpha)
            want = ref_beam(step_fn, prompts, w_, MAXN, EOS, alpha)
            for b in range(3):
                assert got[b][0] == want[b][0] and abs(got[b][1] - want[b][1]) < 1e-10, (seed, alpha, w_, b)
        # batched == one example at a time
        for b in range(3):
            single = beam_search(step_fn, prompts[b:b + 1], beam=3, max_new=MAXN, eos=EOS, alpha=alpha)[0]
            assert single[0] == mid[b][0] and abs(single[1] - mid[b][1]) < 1e-12
    # length normalization never picks a SHORTER optimum than alpha=0 (log-probs are negative)
    for b in range(3):
        l0 = len(exhaustive_best(step_fn, prompts[b], V4, MAXN, EOS, 0.0)[0])
        l1 = len(exhaustive_best(step_fn, prompts[b], V4, MAXN, EOS, 1.0)[0])
        assert l1 >= l0
print("✅ greedy + beam search: exact vs exhaustive, beam=1 == greedy, batched == single, logp verified")
'''),

    # =================================================================== 5. speculative decoding
    md(r'''
## 5. Speculative decoding acceptance rule

**Notation.** Vocabulary $\mathcal V$; for the current prefix the draft model gives the distribution $q$ and the target model gives $p$ (both over $\mathcal V$). $u\sim U(0,1)$ independent of everything.
1. Sample $x$ from $q$
2. **Accept** $x$ if $u<\min(1, p(x)/q(x))$, i.e. with probability $\min(1, p(x)/q(x))$
3. If rejected, sample from the **residual** $r(x) = \max(0, p(x) - q(x))\big/\sum_y\max(0,p(y)-q(y))$

**Theorem.** The emitted token is distributed exactly as $p$.

**Proof.** Fix a token $x$. Two disjoint ways produce $x$:
- *Accepted draft:* $P(\text{draft}=x,\ \text{accept})=q(x)\min\!\big(1,\tfrac{p(x)}{q(x)}\big)=\min(q(x),p(x))$. (If $q(x)=0$ this event has probability 0, also equal to $\min(q(x),p(x))=0$.)
- *Rejection then residual:* $P(\text{reject})=\sum_y\big(q(y)-\min(q(y),p(y))\big)=1-\sum_y\min(p(y),q(y))$, and the residual draw is independent of how we got there.

Use $\max(0,a-b)=a-\min(a,b)$ to get $\sum_y\max(0,p(y)-q(y))=\sum_y p(y)-\sum_y\min(p,q)=1-\sum_y\min(p,q)=P(\text{reject})$. Hence
$$P(\text{out}=x) = \min(p(x),q(x)) + P(\text{reject})\cdot\frac{\max(0, p(x)-q(x))}{P(\text{reject})}=\min(p(x),q(x))+\max(0,p(x)-q(x))=p(x).$$
(If $P(\text{reject})=0$ then $p=q$, the second route never happens and the first already gives $p$.) $\square$

**Several draft tokens.** The draft proposes $x_1,\dots,x_\gamma$ autoregressively; one target forward on the extended prefix yields $p(\cdot\mid\text{prefix},x_{<i})$ for every $i$ at once. Verify $i=1,2,\dots$ in order with the rule above, stop at the first rejection (emit the residual sample there), and if all $\gamma$ are accepted emit one bonus token from the next target distribution. By the theorem, the token emitted at each position is distributed as the target's conditional given the tokens emitted before it, so by the chain rule of probability the whole emitted sequence has exactly the target model's joint distribution: speculative decoding changes the speed, never the output distribution.

- Acceptance rate $\alpha = \sum_x \min(p,q) = 1 - \mathrm{TV}(p,q)$, because $\min(a,b)=\tfrac12(a+b-|a-b|)$ gives $\sum\min(p,q)=1-\tfrac12\sum|p-q|$.
- **Expected tokens per target call.** Simplifying assumption: each draft token is accepted independently with the same probability $\alpha$. Let $N\in\{0,\dots,\gamma\}$ be the number of accepted draft tokens; the call emits $N+1$ tokens (the correction or the bonus). $P(N\ge i)=\alpha^i$ for $i\le\gamma$, and for a nonnegative integer variable $E[N+1]=\sum_{i\ge0}P(N+1>i)=\sum_{i=0}^{\gamma}P(N\ge i)$, so
$$\mathbb E[\#\text{tokens}] = \sum_{i=0}^{\gamma}\alpha^i = \frac{1-\alpha^{\gamma+1}}{1-\alpha}\quad(\alpha<1;\ \text{it is }\gamma+1\text{ at }\alpha=1).$$
- Classic bug: after a rejection, sampling directly from $p$ → the distribution is biased toward tokens that $q$ already covers (double counting)

> 🗣️ **How to say it in the interview**: "The acceptance step contributes min(p, q) for each token, and the rejection mass exactly equals the total positive part of p minus q, so sampling the residual from the normalized positive part fills in the rest and the output is distributed exactly as the target. I'll verify that with a chi-square test on a few hundred thousand seeded samples, and show that the naive version that resamples from p on reject fails the same test."
'''),
    ex(r'''
def speculative_sample(p, q, n, generator=None):
    """p: (V,) target probs; q: (V,) draft probs. Simulate n independent single-token speculative steps:
    x ~ q; u ~ U(0,1); accept iff u < min(1, p[x] / q[x]); on reject sample from r = max(p - q, 0) / sum(...).
    (If p == q the residual is empty: never reject.) Returns (tokens (n,) long, accepted (n,) bool)."""
    # TODO
    raise NotImplementedError


def expected_tokens_per_target_call(alpha, gamma):
    """Expected tokens produced per target forward with gamma draft tokens, iid acceptance prob alpha
    (accepted prefix + 1 token from target: correction on reject, bonus if all accepted)."""
    # TODO
    raise NotImplementedError
''', r'''
def speculative_sample(p, q, n, generator=None):
    """p: (V,) target probs; q: (V,) draft probs. Simulate n independent single-token speculative steps:
    x ~ q; u ~ U(0,1); accept iff u < min(1, p[x] / q[x]); on reject sample from r = max(p - q, 0) / sum(...).
    (If p == q the residual is empty: never reject.) Returns (tokens (n,) long, accepted (n,) bool)."""
    x = torch.multinomial(q, n, replacement=True, generator=generator)
    u = torch.rand(n, generator=generator, dtype=p.dtype)
    accept = u < (p[x] / q[x]).clamp(max=1.0)
    r = (p - q).clamp(min=0)
    if r.sum() <= 0:
        return x, torch.ones(n, dtype=torch.bool)
    y = torch.multinomial(r / r.sum(), n, replacement=True, generator=generator)
    return torch.where(accept, x, y), accept


def expected_tokens_per_target_call(alpha, gamma):
    """Expected tokens produced per target forward with gamma draft tokens, iid acceptance prob alpha
    (accepted prefix + 1 token from target: correction on reject, bonus if all accepted)."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)
'''),
    code(r'''
# tests: output distribution == target (chi-square), acceptance rate, naive bug fails, expected tokens
gen = torch.Generator().manual_seed(0)
Vs, n = 10, 300_000
p = torch.softmax(torch.randn(Vs, generator=gen, dtype=torch.float64), -1)
q = torch.softmax(torch.randn(Vs, generator=gen, dtype=torch.float64) * 1.5, -1)
tok, acc = speculative_sample(p, q, n, generator=gen)
counts = torch.bincount(tok, minlength=Vs).double()
chi2 = ((counts - n * p) ** 2 / (n * p)).sum().item()
df = Vs - 1
assert chi2 < df + 8 * math.sqrt(2 * df), chi2                   # mean df, sd sqrt(2 df): very loose 8-sigma
alpha_true = torch.minimum(p, q).sum().item()
assert abs(acc.double().mean().item() - alpha_true) < 5 * math.sqrt(alpha_true * (1 - alpha_true) / n)

# naive bug: on reject sample from p instead of the residual -> biased
x = torch.multinomial(q, n, replacement=True, generator=gen)
u = torch.rand(n, generator=gen, dtype=torch.float64)
ok = u < (p[x] / q[x]).clamp(max=1)
bad = torch.where(ok, x, torch.multinomial(p, n, replacement=True, generator=gen))
cb = torch.bincount(bad, minlength=Vs).double()
chi2_bad = ((cb - n * p) ** 2 / (n * p)).sum().item()
assert chi2_bad > 20 * (df + 8 * math.sqrt(2 * df)), chi2_bad

# identical draft and target: always accept
t2, a2 = speculative_sample(p, p.clone(), 1000, generator=gen)
assert a2.all()

# expected tokens per target call: formula + seeded simulation
assert abs(expected_tokens_per_target_call(0.8, 4) - 3.3616) < 1e-12
assert expected_tokens_per_target_call(0.0, 4) == 1.0 and expected_tokens_per_target_call(1.0, 4) == 5.0
a_, g_ = 0.7, 4
trials = torch.rand(200_000, g_, generator=gen) < a_
n_acc = torch.cumprod(trials.long(), dim=1).sum(1)                # accepted prefix length
sim = (n_acc + 1).double().mean().item()
assert abs(sim - expected_tokens_per_target_call(a_, g_)) < 0.02, sim
print(f"✅ speculative decoding: chi2 {chi2:.1f} (df {df}), naive chi2 {chi2_bad:.0f}, accept {acc.double().mean():.3f} vs {alpha_true:.3f}")
'''),

    # =================================================================== 6. BPE
    md(r'''
## 6. BPE tokenizer (deterministic tie-break)

Training (Sennrich et al. 2016):
1. Split each word into characters + an end-of-word marker `</w>`, with word frequencies `{word: count}`
2. Repeat `num_merges` times: count the **frequency-weighted** counts of all adjacent pairs; pick the pair with the largest count, **breaking ties by the lexicographically smallest pair** (`min(key=(-count, pair))`), which does not depend on dict iteration order; stop if there are no pairs left
3. In all words, merge that pair into a new symbol **left to right, without overlap**, and record it in `merges`

Encoding: for a new word, repeatedly find the current adjacent pair with the **smallest merge rank** (learned earliest) and merge all its occurrences, until no mergeable pair remains. Decoding: simply concatenate, and replace `</w>` with a space.

**What BPE optimizes (and what it does not).** Each word is a sequence of symbols; the corpus "length" is $\sum_w \text{count}(w)\cdot|\text{symbols}(w)|$. Merging pair $(a,b)$ replaces each non-overlapping occurrence by one symbol, so the corpus shrinks by exactly the number of occurrences merged; for $a\ne b$ occurrences cannot overlap and that number equals the weighted pair count. So each round greedily picks the merge that shortens the corpus the most (for $(a,a)$ the pair count over-counts runs like `aaa`). It is a **greedy compression heuristic**: it is not guaranteed to find the vocabulary of a given size that minimizes total length. Every merge adds one symbol, so vocabulary size = initial characters + number of merges.
- Decoding is lossless: merges only concatenate strings, so concatenating the tokens restores the characters, and the `</w>` markers restore word boundaries.
- Cost: each round recounts all pairs, $O(\text{total symbols})$, so naive training is $O(\text{num\_merges}\times\text{corpus symbols})$; real implementations update pair counts incrementally.

Worked example (classic corpus `low:5, lower:2, newest:6, widest:3`):
- `(e,s)`, `(s,t)`, `(t,</w>)` are all 9 → the lexicographically smallest is `('e','s')`
- Then `('es','t')`:9 → `('est','</w>')`:9 → `('l','o')`:7 (tied with `('o','w')`, `'l'<'o'`) → `('lo','w')`:7
- Then `('e','w')`, `('n','e')`, `('w','est</w>')` are all 6 → `('e','w')`; next `('ew','est</w>')` (`'ew' < 'n'`) → `('n','ewest</w>')` → `('low','</w>')`:5

> 🗣️ **How to say it in the interview**: "Pair counts are weighted by word frequency, and I break ties by the lexicographically smallest pair, so the result doesn't depend on dictionary iteration order. Merging scans left to right without overlap, so 'a a a' with pair (a, a) becomes 'aa a'. At encode time I apply merges by rank, earliest learned first, which reproduces the training segmentation."
'''),
    ex(r'''
def merge_word(symbols, pair):
    """symbols: tuple[str]; replace every non-overlapping occurrence of `pair` (left to right) by pair[0]+pair[1]."""
    # TODO
    raise NotImplementedError


def bpe_train(word_freqs, num_merges):
    """word_freqs: dict {word: count}. Words -> tuple(chars) + ('</w>',).
    Each round: weighted adjacent-pair counts; best = max count, ties -> lexicographically smallest pair;
    stop early if there are no pairs. Returns merges: list of (a, b) in learned order."""
    # TODO
    raise NotImplementedError


def bpe_encode(text, merges):
    """Whitespace-split text; each word -> tuple(chars) + ('</w>',), then repeatedly merge the adjacent pair with
    the lowest merge rank until none applies. Returns flat list of token strings."""
    # TODO
    raise NotImplementedError


def bpe_decode(tokens):
    """Concatenate tokens, '</w>' -> ' ', strip trailing space."""
    # TODO
    raise NotImplementedError
''', r'''
def merge_word(symbols, pair):
    """symbols: tuple[str]; replace every non-overlapping occurrence of `pair` (left to right) by pair[0]+pair[1]."""
    out, i = [], 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
            out.append(pair[0] + pair[1]); i += 2
        else:
            out.append(symbols[i]); i += 1
    return tuple(out)


def bpe_train(word_freqs, num_merges):
    """word_freqs: dict {word: count}. Words -> tuple(chars) + ('</w>',).
    Each round: weighted adjacent-pair counts; best = max count, ties -> lexicographically smallest pair;
    stop early if there are no pairs. Returns merges: list of (a, b) in learned order."""
    vocab = {tuple(w) + ("</w>",): c for w, c in word_freqs.items()}
    merges = []
    for _ in range(num_merges):
        counts = Counter()
        for sym, c in vocab.items():
            for a, b in zip(sym, sym[1:]):
                counts[(a, b)] += c
        if not counts:
            break
        best = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        merges.append(best)
        new_vocab = Counter()
        for sym, c in vocab.items():
            new_vocab[merge_word(sym, best)] += c
        vocab = dict(new_vocab)
    return merges


def bpe_encode(text, merges):
    """Whitespace-split text; each word -> tuple(chars) + ('</w>',), then repeatedly merge the adjacent pair with
    the lowest merge rank until none applies. Returns flat list of token strings."""
    rank = {p: i for i, p in enumerate(merges)}
    out = []
    for word in text.split():
        sym = tuple(word) + ("</w>",)
        while len(sym) > 1:
            pairs = [(rank[pr], pr) for pr in zip(sym, sym[1:]) if pr in rank]
            if not pairs:
                break
            sym = merge_word(sym, min(pairs)[1])
        out.extend(sym)
    return out


def bpe_decode(tokens):
    """Concatenate tokens, '</w>' -> ' ', strip trailing space."""
    return "".join(tokens).replace("</w>", " ").rstrip(" ")
'''),
    code(r'''
# tests: hand-computed merges, determinism, round trip
corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = bpe_train(corpus, 9)
hand = [("e", "s"), ("es", "t"), ("est", "</w>"), ("l", "o"), ("lo", "w"),
        ("e", "w"), ("ew", "est</w>"), ("n", "ewest</w>"), ("low", "</w>")]
assert merges == hand, merges
assert bpe_train(dict(reversed(list(corpus.items()))), 9) == hand        # insertion order irrelevant
assert merge_word(("a", "a", "a"), ("a", "a")) == ("aa", "a")             # non-overlapping, left to right
assert bpe_train({"ab": 1, "ba": 1}, 1) == [("a", "</w>")]               # all ties -> lexicographic ('<' < 'b')
assert bpe_train({"a": 3}, 5) == [("a", "</w>")]                         # stops when no pairs left

assert bpe_encode("newest", merges) == ["newest</w>"]
assert bpe_encode("lower", merges) == ["low", "e", "r", "</w>"]
assert bpe_encode("slowest", merges) == ["s", "low", "est</w>"]          # unseen word
for text in ["low lower newest widest", "slowest lowest wider", "xyz q"]:
    assert bpe_decode(bpe_encode(text, merges)) == text
# encoding training words reproduces the training-time segmentation
big = bpe_train(corpus, 100)
vocab_final = {tuple(w) + ("</w>",): c for w, c in corpus.items()}
for m in big:
    vocab_final = {merge_word(s, m): c for s, c in vocab_final.items()}
assert sorted(tuple(bpe_encode(w, big)) for w in corpus) == sorted(vocab_final)
print(f"✅ BPE: {len(merges)} hand-checked merges, round trip ok, {len(big)} merges until no pairs")
'''),

    # =================================================================== 7. MoE
    md(r'''
## 7. Mixture of Experts layer

**Notation.** $T$ tokens $x\in\mathbb R^{T\times D}$, $E$ experts $f_e:\mathbb R^D\to\mathbb R^D$, router weights $W_r\in\mathbb R^{D\times E}$, $k$ experts per token, $S_t$ = the set of $k$ experts chosen for token $t$. Output $y_t=\sum_{e\in S_t}g_{t,e}\,f_e(x_t)$.

1. **Router**: $\ell = xW_r \in \mathbb R^{T\times E}$; take the top-k experts; gate weights = **softmax over the k selected logits**, which equals a full softmax renormalized over the selected set: with $Z=\sum_{j=1}^Ee^{\ell_{t,j}}$,
$$\frac{e^{\ell_{t,e}}}{\sum_{j\in S_t}e^{\ell_{t,j}}}=\frac{e^{\ell_{t,e}}/Z}{\sum_{j\in S_t}e^{\ell_{t,j}}/Z}\qquad(Z\text{ cancels}).$$
(Switch uses k=1 with the full-softmax probability directly; Mixtral uses top-2 renormalized.) The gate weights are differentiable in $\ell$ (the selection itself is not), which is how the router learns.
2. **Dispatch**: for each expert $e$, `tok, slot = (idx == e).nonzero(as_tuple=True)`, `out = expert(x[tok]) * w[tok, slot, None]`, `y.index_add_(0, tok, out)`. The cost is $\propto T\cdot k$ expert-token evaluations, not $T\cdot E$.
3. **Capacity factor**: there are $Tk$ assignments in total, so a perfectly balanced expert gets $Tk/E$; each expert processes at most $C = \lceil \text{cf}\cdot T k / E\rceil$ assignments, i.e. cf is the slack over perfect balance (static shape, convenient for the all-to-all in expert parallelism). Assignments are queued **slot-first** (every token's 1st choice before any 2nd choice), and in token order within the same slot; overflowing assignments are **dropped** (they contribute 0, and the token passes straight through via the residual).
4. **Load-balancing loss** (Switch Transformer):
$$\mathcal L_{\text{aux}} = E\sum_{i=1}^{E} f_i\,P_i,\quad f_i = \frac{\#\text{assignments to } i}{Tk},\quad P_i = \frac1T\sum_t \mathrm{softmax}(\ell_t)_i$$
**Rationale.** Without it, routing tends to collapse: an expert that gets more tokens gets more gradient, improves, and attracts even more tokens. The ideal is $f_i=1/E$ (equal load, so no expert overflows its capacity and no compute is idle). The hard counts $f$ are what we care about but have zero gradient (they come from an argmax), so the loss multiplies them by the differentiable mean router probability $P_i$:
1. *Values.* With $f_i=1/E$ for all $i$: $\mathcal L_{\text{aux}}=E\sum_i\frac1EP_i=\sum_iP_i=1$, whatever $P$ is. Under total collapse ($f=P=$ one-hot on one expert): $\mathcal L_{\text{aux}}=E$. The factor $E$ makes the balanced value 1 independent of the number of experts.
2. *Gradient* ($f$ treated as constant). $\partial\mathcal L_{\text{aux}}/\partial P_i=Ef_i$; through the softmax Jacobian $\partial p_{t,i}/\partial\ell_{t,j}=p_{t,i}(\delta_{ij}-p_{t,j})$ (Chapter 10, Section 11):
$$\frac{\partial\mathcal L_{\text{aux}}}{\partial\ell_{t,j}}=\frac ET\,p_{t,j}\Big(f_j-\sum_ip_{t,i}f_i\Big).$$
A gradient-descent step lowers token $t$'s logit for expert $j$ exactly when $f_j$ exceeds the token's $p$-weighted average load: probability mass moves from overloaded to underloaded experts, and the argmax counts $f$ follow.
It is a regularizer added with a small coefficient (Switch uses $10^{-2}$), so it trades a little task loss for balance.

> 🗣️ **How to say it in the interview**: "I loop over experts rather than tokens: for each expert I gather the tokens routed to it, run the expert once on that batch, scale by the gate weight, and scatter-add back with index_add. To test I'll build a dense reference that runs every expert on every token and multiplies by a gate matrix that's zero outside the top-k; the outputs must match exactly. Capacity is a static per-expert buffer; overflow tokens are dropped and ride the residual connection."
'''),
    code(r'''
def make_experts(E, D, Hd, seed=0):
    g = torch.Generator().manual_seed(seed)
    Ws = [(torch.randn(D, Hd, generator=g, dtype=torch.float64) / D ** 0.5,
           torch.randn(Hd, D, generator=g, dtype=torch.float64) / Hd ** 0.5) for _ in range(E)]
    return [(lambda z, W1=W1, W2=W2: torch.relu(z @ W1) @ W2) for W1, W2 in Ws]
print("experts factory ready")
'''),
    ex(r'''
def router_topk(logits, k):
    """logits (T, E) -> (weights (T, k), idx (T, k) long). weights = softmax over the k selected logits
    (rows sum to 1). topk IS allowed here."""
    # TODO
    raise NotImplementedError


def moe_forward(x, router_w, experts, k):
    """x (T, D); router_w (D, E); experts: list of E callables (n, D) -> (n, D).
    Returns (y (T, D), router_logits (T, E), idx (T, k)).
    Loop over experts: gather routed tokens, run expert once, multiply by gate weight, index_add_ into y."""
    # TODO
    raise NotImplementedError
''', r'''
def router_topk(logits, k):
    """logits (T, E) -> (weights (T, k), idx (T, k) long). weights = softmax over the k selected logits
    (rows sum to 1). topk IS allowed here."""
    top_v, top_i = logits.topk(k, dim=-1)
    return torch.softmax(top_v, dim=-1), top_i


def moe_forward(x, router_w, experts, k):
    """x (T, D); router_w (D, E); experts: list of E callables (n, D) -> (n, D).
    Returns (y (T, D), router_logits (T, E), idx (T, k)).
    Loop over experts: gather routed tokens, run expert once, multiply by gate weight, index_add_ into y."""
    logits = x @ router_w
    w, idx = router_topk(logits, k)
    y = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        tok, slot = (idx == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        y.index_add_(0, tok, expert(x[tok]) * w[tok, slot, None])
    return y, logits, idx
'''),
    ex(r'''
def moe_forward_capacity(x, router_w, experts, k, capacity_factor):
    """Like moe_forward, but expert e processes at most C = ceil(capacity_factor * T * k / E) assignments.
    Queue order: slot-major (all tokens' 1st choice, then 2nd choice, ...), token index within a slot.
    Overflowing assignments are dropped (contribute 0; gate weights are NOT renormalized).
    Returns (y (T, D), kept (T, k) bool)."""
    # TODO
    raise NotImplementedError


def load_balancing_loss(router_logits, idx, E):
    """Switch-Transformer auxiliary loss: E * sum_i f_i * P_i.
    f_i = fraction of the T*k assignments routed to expert i (counts, no grad);
    P_i = mean over tokens of softmax(router_logits)[:, i] (differentiable). Returns 0-d tensor."""
    # TODO
    raise NotImplementedError
''', r'''
def moe_forward_capacity(x, router_w, experts, k, capacity_factor):
    """Like moe_forward, but expert e processes at most C = ceil(capacity_factor * T * k / E) assignments.
    Queue order: slot-major (all tokens' 1st choice, then 2nd choice, ...), token index within a slot.
    Overflowing assignments are dropped (contribute 0; gate weights are NOT renormalized).
    Returns (y (T, D), kept (T, k) bool)."""
    T, E = x.shape[0], len(experts)
    C = math.ceil(capacity_factor * T * k / E)
    logits = x @ router_w
    w, idx = router_topk(logits, k)
    flat = idx.t().reshape(-1)                               # (k*T,) slot-major queue order
    oh = F.one_hot(flat, E)                                  # (k*T, E)
    pos = (oh.cumsum(0) * oh).sum(-1)                        # 1-based position in its expert's queue
    kept = (pos <= C).view(k, T).t()                         # (T, k)
    y = torch.zeros_like(x)
    for e, expert in enumerate(experts):
        tok, slot = ((idx == e) & kept).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        y.index_add_(0, tok, expert(x[tok]) * w[tok, slot, None])
    return y, kept


def load_balancing_loss(router_logits, idx, E):
    """Switch-Transformer auxiliary loss: E * sum_i f_i * P_i.
    f_i = fraction of the T*k assignments routed to expert i (counts, no grad);
    P_i = mean over tokens of softmax(router_logits)[:, i] (differentiable). Returns 0-d tensor."""
    T, k = idx.shape
    f = torch.bincount(idx.reshape(-1), minlength=E).to(router_logits.dtype) / (T * k)
    P = torch.softmax(router_logits, dim=-1).mean(dim=0)
    return E * (f * P).sum()
'''),
    code(r'''
# tests: MoE vs dense reference, capacity vs loop reference, aux loss
gen = torch.Generator().manual_seed(0)
T, D, E, Hd = 40, 8, 6, 16
x = torch.randn(T, D, dtype=torch.float64, generator=gen)
Wr = torch.randn(D, E, dtype=torch.float64, generator=gen)
experts = make_experts(E, D, Hd)
logits = x @ Wr
for k in [1, 2, 3]:
    w, idx = router_topk(logits, k)
    assert is_close(w.sum(-1), torch.ones(T, dtype=torch.float64))
    full = torch.softmax(logits, -1).gather(1, idx)
    assert is_close(w, full / full.sum(-1, keepdim=True))          # == renormalized full softmax
    y, _, idx2 = moe_forward(x, Wr, experts, k)
    all_out = torch.stack([e(x) for e in experts], dim=1)               # (T, E, D) dense: every expert, every token
    gate = torch.zeros(T, E, dtype=torch.float64).scatter(1, idx, w)     # zero outside top-k
    y_ref = (gate[..., None] * all_out).sum(1)
    assert is_close(y, y_ref, atol=1e-12)

# capacity: huge capacity == no dropping; small capacity vs explicit python queue
k = 2
y_nocap, _, _ = moe_forward(x, Wr, experts, k)
y_big, kept_big = moe_forward_capacity(x, Wr, experts, k, capacity_factor=100.0)
assert kept_big.all() and is_close(y_big, y_nocap)
cf = 0.75
y_c, kept = moe_forward_capacity(x, Wr, experts, k, cf)
C = math.ceil(cf * T * k / E)
w, idx = router_topk(logits, k)
load = [0] * E
kept_ref = torch.zeros(T, k, dtype=torch.bool)
for s in range(k):                    # slot-major queue
    for t in range(T):
        e = idx[t, s].item()
        if load[e] < C:
            load[e] += 1; kept_ref[t, s] = True
assert same_values(kept, kept_ref)
for e in range(E):
    assert ((idx == e) & kept).sum() <= C
gate = torch.zeros(T, E, dtype=torch.float64).scatter(1, idx, w * kept)
assert is_close(y_c, (gate[..., None] * all_out).sum(1), atol=1e-12)
drop_rate = 1 - kept.double().mean().item()
assert drop_rate > 0                     # with cf < 1 something must drop

# load-balancing loss
Tn, En = 64, 8
uni = load_balancing_loss(torch.zeros(Tn, En), torch.arange(Tn * 2).view(Tn, 2) % En, En)
assert abs(uni.item() - 1.0) < 1e-6
col = torch.zeros(Tn, En); col[:, 0] = 20.0
collapsed = load_balancing_loss(col, torch.zeros(Tn, 1, dtype=torch.long), En)
assert abs(collapsed.item() - En) < 1e-3
lg = (x @ Wr).clone().requires_grad_(True)
_, idx1 = router_topk(lg.detach(), 1)
aux = load_balancing_loss(lg, idx1, E)
aux.backward()
assert lg.grad is not None and lg.grad.abs().sum() > 0                   # gradient flows through P only
print(f"✅ MoE: dense-equivalent for k=1..3, capacity C={C} drops {drop_rate:.1%}, aux loss uniform=1 collapsed={collapsed.item():.2f}")
'''),

    # =================================================================== 8. sliding window ring buffer
    md(r'''
## 8. Sliding-window KV cache as a ring buffer

Sliding-window attention (local attention as in Longformer, sliding-window LLMs, the temporal window of many video world models): position $i$ only sees $j \in [i-W+1,\ i]$. The KV cache only needs to keep the most recent $W$ tokens → memory is $O(W)$ rather than $O(T)$.

**Ring buffer layout**: `k_buf, v_buf: (H, W, Dh)`, and `pos_buf: (W,)` records the **absolute position** of each slot; the $t$-th token is written to `slot = t % W` (overwriting the oldest).
- **Chronological order** when reading: after $t\ge W$ tokens have been written, the buffer holds positions $t-W,\dots,t-1$, and position $j$ lives in slot $j\bmod W$. The oldest, $t-W$, is in slot $(t-W)\bmod W=t\bmod W$ (the next slot to be written), and position $t-W+i$ is in slot $(t+i)\bmod W$, hence `order = (arange(W) + t) % W`
- For a single query's attention, the output $\sum_j\mathrm{softmax}_j(s)\,v_j$ is a sum over (key, value) pairs, so it is **invariant** to permuting the pairs jointly; not sorting is actually fine; but **RoPE must rotate the key using its absolute position at write time** (or store `pos_buf` and rotate later); the slot index must not be used as the position, which is the most common bug
- Stacking layers: the effective receptive field of layer $L$ is $\approx L\cdot W$
- StreamingLLM: additionally keep the first few "attention sink" tokens permanently, otherwise quality collapses once the window slides past them

> 🗣️ **How to say it in the interview**: "The cache is a fixed W-slot buffer; token t goes to slot t mod W, overwriting the oldest entry, and I store each slot's absolute position. Attention over a set of keys doesn't depend on their order, but positional encoding does, so keys are rotated with their absolute position at write time. I'll test that step-by-step decoding with the ring buffer equals full attention with a banded causal mask."
'''),
    ex(r'''
def sliding_window_causal_mask(T, W):
    """(T, T) bool, True = may attend: j <= i and i - j < W."""
    # TODO
    raise NotImplementedError


class RingKVCache:
    """Fixed-size cache of the last W tokens for one layer.
    k_buf, v_buf: (H, W, Dh) zeros; pos_buf: (W,) long, -1 = empty; self.t = number of tokens written.
    append(k, v): k, v (H, Dh) for ONE token at absolute position self.t -> slot self.t % W; t += 1.
    get(): (k (H, n, Dh), v (H, n, Dh), pos (n,)) in chronological order (oldest first), n = min(t, W)."""

    def __init__(self, W, H, Dh, dtype=torch.float64):
        # TODO
        raise NotImplementedError

    def append(self, k, v):
        raise NotImplementedError  # TODO

    def get(self):
        raise NotImplementedError  # TODO


def sliding_window_decode(q, k, v, W):
    """q, k, v: (H, T, Dh). Feed tokens one at a time through a RingKVCache(W); token t attends with scaled
    dot-product to the cached keys (positions max(0, t-W+1)..t). Returns (H, T, Dh)."""
    # TODO
    raise NotImplementedError
''', r'''
def sliding_window_causal_mask(T, W):
    """(T, T) bool, True = may attend: j <= i and i - j < W."""
    i = torch.arange(T)[:, None]
    j = torch.arange(T)[None, :]
    return (j <= i) & (i - j < W)


class RingKVCache:
    """Fixed-size cache of the last W tokens for one layer.
    k_buf, v_buf: (H, W, Dh) zeros; pos_buf: (W,) long, -1 = empty; self.t = number of tokens written.
    append(k, v): k, v (H, Dh) for ONE token at absolute position self.t -> slot self.t % W; t += 1.
    get(): (k (H, n, Dh), v (H, n, Dh), pos (n,)) in chronological order (oldest first), n = min(t, W)."""

    def __init__(self, W, H, Dh, dtype=torch.float64):
        self.W = W
        self.k_buf = torch.zeros(H, W, Dh, dtype=dtype)
        self.v_buf = torch.zeros(H, W, Dh, dtype=dtype)
        self.pos_buf = torch.full((W,), -1, dtype=torch.long)
        self.t = 0

    def append(self, k, v):
        slot = self.t % self.W
        self.k_buf[:, slot] = k
        self.v_buf[:, slot] = v
        self.pos_buf[slot] = self.t
        self.t += 1

    def get(self):
        if self.t < self.W:
            order = torch.arange(self.t)
        else:
            order = (torch.arange(self.W) + self.t) % self.W     # oldest slot = next write slot
        return self.k_buf[:, order], self.v_buf[:, order], self.pos_buf[order]


def sliding_window_decode(q, k, v, W):
    """q, k, v: (H, T, Dh). Feed tokens one at a time through a RingKVCache(W); token t attends with scaled
    dot-product to the cached keys (positions max(0, t-W+1)..t). Returns (H, T, Dh)."""
    H, T, Dh = q.shape
    cache = RingKVCache(W, H, Dh, dtype=q.dtype)
    outs = []
    for t in range(T):
        cache.append(k[:, t], v[:, t])
        kc, vc, _ = cache.get()                                   # (H, n, Dh)
        att = (q[:, t:t + 1] @ kc.transpose(-1, -2)) / math.sqrt(Dh)   # (H, 1, n)
        outs.append(torch.softmax(att, dim=-1) @ vc)
    return torch.cat(outs, dim=1)
'''),
    code(r'''
# tests: ring buffer == full attention with banded causal mask
m = sliding_window_causal_mask(5, 2)
assert same_values(m[3], [False, False, True, True, False])
assert same_values(sliding_window_causal_mask(6, 100), torch.ones(6, 6, dtype=torch.bool).tril())

gen = torch.Generator().manual_seed(0)
H, T, Dh = 3, 17, 8
q, k, v = (torch.randn(H, T, Dh, dtype=torch.float64, generator=gen) for _ in range(3))
def full_attention_masked(q, k, v, mask):
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    return torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1) @ v
for W in [1, 2, 5, 16, 17, 40]:
    out = sliding_window_decode(q, k, v, W)
    ref = full_attention_masked(q, k, v, sliding_window_causal_mask(T, W))
    assert is_close(out, ref, atol=1e-12), W
assert is_close(sliding_window_decode(q, k, v, 1), v)          # W=1: attend only to self

# positions / ordering after wrap-around
c = RingKVCache(4, 1, 2)
for t in range(10):
    c.append(torch.full((1, 2), float(t), dtype=torch.float64), torch.zeros(1, 2, dtype=torch.float64))
kc, _, pos = c.get()
assert same_values(pos, [6, 7, 8, 9]) and same_values(kc[0, :, 0], [6.0, 7.0, 8.0, 9.0])
assert c.k_buf.shape == (1, 4, 2)                                      # memory stays O(W)
c2 = RingKVCache(4, 1, 2)
c2.append(torch.ones(1, 2, dtype=torch.float64), torch.ones(1, 2, dtype=torch.float64))
assert same_values(c2.get()[2], [0])
print("✅ sliding-window ring-buffer KV cache == banded causal attention for W in {1,2,5,16,17,40}")
'''),

    # =================================================================== 9. back-of-envelope
    md(r'''
## 9. Memory / FLOPs back-of-envelope & roofline

| Quantity | Formula |
|---|---|
| KV cache bytes | $2 \cdot L \cdot B \cdot T \cdot n_{kv} \cdot d_h \cdot \text{bytes}$ (2 = K and V) |
| Parameters (dense) | $\approx 12 L d^2$ (attention $QKVO = 4d^2$ + MLP with 4× expansion $8d^2$) + embedding $V d$ (×2 if untied) |
| Forward FLOPs | $\approx 2 \cdot N_{\text{params}} \cdot \text{tokens}$ (one multiply-add per parameter; training ≈ 6N·tokens) |
| Attention FLOPs | $4 \cdot L \cdot T_q \cdot T_{kv} \cdot d$ ($QK^\top$ and $AV$ each $2T_qT_{kv}d$; causal prefill is actually about half) |
| Roofline time | $t \approx \max(\text{FLOPs}/\text{peak},\ \text{bytes}/\text{BW})$ |
| Arithmetic intensity | FLOPs / bytes; compare with the ridge point $=\text{peak}/\text{BW}$ |

**Where the formulas come from.**
- *Parameters.* Per layer: $W_Q,W_K,W_V,W_O\in\mathbb R^{d\times d}$ give $4d^2$; the MLP $d\to4d\to d$ gives $2\cdot4d^2=8d^2$; total $12d^2$ per layer (GQA shrinks $W_K,W_V$; gated MLPs change the 8).
- *Forward FLOPs $\approx2N$ per token.* A matrix-vector product with a $d_{in}\times d_{out}$ weight does $d_{in}d_{out}$ multiply-adds = $2d_{in}d_{out}$ FLOPs, i.e. 2 FLOPs per weight per token. Backward costs about twice the forward (one product for the input gradient, one for the weight gradient), hence training $\approx6N$ per token.
- *Roofline.* A kernel that does $F$ FLOPs and moves $Q$ bytes between HBM and the chip needs at least $F/\text{peak}$ seconds of compute and $Q/\text{BW}$ seconds of memory traffic; with perfect overlap $t\approx\max(F/\text{peak},Q/\text{BW})$ (a lower bound in practice). It is compute-bound iff $F/Q>\text{peak}/\text{BW}$: the **arithmetic intensity** $I=F/Q$ exceeds the **ridge point**.

**Arithmetic intensity of a linear layer, derived.** Weight $d_{in}\times d_{out}$ in 2-byte precision, applied to $n$ tokens at once: $F=2n\,d_{in}d_{out}$, $Q=2d_{in}d_{out}$ (weights) $+\,2n(d_{in}+d_{out})$ (activations in and out). For $n\ll d$ the weight bytes dominate and
$$I=\frac{2n\,d_{in}d_{out}}{2d_{in}d_{out}+2n(d_{in}+d_{out})}\approx n\ \ \text{FLOP/byte}.$$
**Decode** (1 new token per sequence, batch $B$): $n=B$, so $I\approx B$. A100 ridge $=312\cdot10^{12}/2.039\cdot10^{12}\approx153$ FLOP/byte → with $B$ below ~150 decode is **memory-bound**, every step must stream all $2N$ weight bytes, and the tokens/s upper bound per sequence is BW / (2N).
**Prefill** (processing $T$ prompt tokens at once): $n=BT$, so $I$ is in the hundreds or thousands → **compute-bound**.
**KV-cache reads do not batch.** In decode, each sequence reads its own cache: per layer and token, attention does $\approx4T_{kv}d$ FLOPs and reads $2\cdot T_{kv}\cdot n_{kv}d_h\cdot2$ bytes, i.e. $I\approx d/(n_{kv}d_h)=H/n_{kv}$ FLOP/byte (1 for MHA, $g$ for GQA) regardless of batch size. So at long context or large batch the KV bytes dominate and decode stays memory-bound (tested below).

**Autoregressive video world model**: frame-by-frame autoregression + several denoising steps per frame. Each step processes the $n_f$ tokens of a whole frame at once (e.g. 1024) → **compute-bound**, like prefill; the frame rate is determined by FLOPs/frame × steps. Reducing steps (distillation / consistency), reducing $n_f$ (a VAE with a higher compression ratio), reusing the KV cache of past frames, and limiting the temporal window all convert directly into fps.

> 🗣️ **How to say it in the interview**: "For decode, each step streams every weight from HBM but does only two FLOPs per parameter per sequence, so the arithmetic intensity is about the batch size, far below the ridge point: it's memory-bound and tokens per second is roughly bandwidth over model bytes. Prefill or a diffusion step over a whole frame processes hundreds of tokens per weight read, so it's compute-bound and the lever is FLOPs: fewer denoising steps, fewer tokens per frame, or a smaller model."
'''),
    ex(r'''
def kv_cache_bytes(n_layers, batch, seq_len, n_kv_heads, head_dim, bytes_per_elem=2):
    """Total K+V cache bytes."""
    raise NotImplementedError  # TODO


def transformer_params(n_layers, d_model, vocab=0, tied=True):
    """12 * L * d^2 + vocab * d * (1 if tied else 2). Ignores norms / biases."""
    raise NotImplementedError  # TODO


def forward_flops(n_params, n_tokens):
    """~2 FLOPs per parameter per token (matmul multiply-adds), excluding attention scores."""
    raise NotImplementedError  # TODO


def attention_flops(n_layers, q_len, kv_len, d_model):
    """QK^T + AV: 4 * L * q_len * kv_len * d_model (no causal halving)."""
    raise NotImplementedError  # TODO


def roofline(flops, bytes_moved, peak_flops, mem_bw):
    """Returns (time_s, bound, intensity): time = max(flops/peak, bytes/bw); bound = 'compute' or 'memory';
    intensity = flops / bytes."""
    raise NotImplementedError  # TODO
''', r'''
def kv_cache_bytes(n_layers, batch, seq_len, n_kv_heads, head_dim, bytes_per_elem=2):
    """Total K+V cache bytes."""
    return 2 * n_layers * batch * seq_len * n_kv_heads * head_dim * bytes_per_elem


def transformer_params(n_layers, d_model, vocab=0, tied=True):
    """12 * L * d^2 + vocab * d * (1 if tied else 2). Ignores norms / biases."""
    return 12 * n_layers * d_model ** 2 + vocab * d_model * (1 if tied else 2)


def forward_flops(n_params, n_tokens):
    """~2 FLOPs per parameter per token (matmul multiply-adds), excluding attention scores."""
    return 2 * n_params * n_tokens


def attention_flops(n_layers, q_len, kv_len, d_model):
    """QK^T + AV: 4 * L * q_len * kv_len * d_model (no causal halving)."""
    return 4 * n_layers * q_len * kv_len * d_model


def roofline(flops, bytes_moved, peak_flops, mem_bw):
    """Returns (time_s, bound, intensity): time = max(flops/peak, bytes/bw); bound = 'compute' or 'memory';
    intensity = flops / bytes."""
    t_c, t_m = flops / peak_flops, bytes_moved / mem_bw
    return max(t_c, t_m), ("compute" if t_c >= t_m else "memory"), flops / bytes_moved
'''),
    code(r'''
# exercises with asserted numbers
# Llama-2-7B-like: L=32, d=4096, 32 heads x 128, vocab 32000 (untied), fp16
L7, d7 = 32, 4096
kv = kv_cache_bytes(L7, batch=1, seq_len=4096, n_kv_heads=32, head_dim=128)
assert kv == 2 * 1024 ** 3                                              # 2 GiB for one 4k sequence (MHA)
assert kv_cache_bytes(L7, 1, 4096, 8, 128) == kv // 4                  # GQA with 8 KV heads: 4x smaller
assert kv_cache_bytes(80, 1, 1, 8, 128) == 320 * 1024                   # 70B-like (L=80, GQA 8): 320 KiB / token
N7 = transformer_params(L7, d7, vocab=32000, tied=False)
assert N7 == 6_704_594_944 and abs(N7 - 6.74e9) / 6.74e9 < 0.01        # within 1% of the real 6.74B
assert forward_flops(7e9, 1) == 1.4e10                                  # ~14 GFLOP per token

# attention share at 4k context during decode
att = attention_flops(L7, 1, 4096, d7)
assert att == 2 ** 31 and 0.1 < att / forward_flops(N7, 1) < 0.2       # ~16% extra at 4k; grows linearly with context

# A100: 312 TFLOP/s bf16 dense, 2.039 TB/s HBM
PEAK, BW = 312e12, 2.039e12
ridge = PEAK / BW
assert 150 < ridge < 156
t, bound, ai = roofline(forward_flops(N7, 1), 2 * N7, PEAK, BW)         # decode, batch 1, fp16 weights
assert bound == "memory" and abs(ai - 1.0) < 1e-12 and 140 < 1 / t < 160   # ~152 tokens/s upper bound
t, bound, ai = roofline(forward_flops(N7, 256), 2 * N7 + kv_cache_bytes(L7, 256, 128, 8, 128), PEAK, BW)
assert bound == "compute" and ai > ridge                                # batch 256, short ctx, GQA: crosses the ridge
t, bound, ai = roofline(forward_flops(N7, 256), 2 * N7 + kv_cache_bytes(L7, 256, 512, 32, 128), PEAK, BW)
assert bound == "memory" and ai < 50                                    # same batch, MHA @512: KV reads (69 GB) dominate
t, bound, ai = roofline(forward_flops(N7, 16), 2 * N7 + kv_cache_bytes(L7, 16, 4096, 32, 128), PEAK, BW)
assert bound == "memory" and ai < 5                                     # long-context decode: KV bytes >> weight bytes
t_pf, bound, ai = roofline(forward_flops(N7, 2048), 2 * N7, PEAK, BW)   # prefill 2048 tokens
assert bound == "compute" and abs(ai - 2048) < 1e-9 and 0.08 < t_pf < 0.1
# int8 weight-only quantization halves bytes -> ~2x decode speed when memory-bound
t16 = roofline(forward_flops(N7, 1), 2 * N7, PEAK, BW)[0]
t8 = roofline(forward_flops(N7, 1), 1 * N7, PEAK, BW)[0]
assert abs(t16 / t8 - 2.0) < 1e-9

# world model: autoregressive frame generation with few-step diffusion, H100 (989 TFLOP/s bf16 dense, 3.35 TB/s)
def frame_flops(n_params, tokens_per_frame, steps, n_layers, d_model, context_frames):
    """FLOPs to generate one frame: `steps` denoising passes over the frame's tokens,
    each attending to (context_frames + 1) frames of cached keys."""
    lin = forward_flops(n_params, tokens_per_frame)
    attn = attention_flops(n_layers, tokens_per_frame, (context_frames + 1) * tokens_per_frame, d_model)
    return steps * (lin + attn)
Lw, dw, nf = 24, 2048, 1024
Nw = transformer_params(Lw, dw)                                         # ~1.2B
ff = frame_flops(Nw, nf, steps=4, n_layers=Lw, d_model=dw, context_frames=15)
t_frame, bound, ai = roofline(ff / 4, 2 * Nw + kv_cache_bytes(Lw, 1, 16 * nf, 16, 128), 989e12, 3.35e12)  # one step
assert bound == "compute"                                               # whole-frame steps are compute-bound
mfu = 0.4
fps = 1.0 / (ff / (989e12 * mfu))
attn_share = attention_flops(Lw, nf, 16 * nf, dw) / (forward_flops(Nw, nf) + attention_flops(Lw, nf, 16 * nf, dw))
assert 12 < fps < 25 and 0.5 < attn_share < 0.65, (fps, attn_share)   # 4 steps, 16-frame context: NOT real-time
fps_fast = 1.0 / (frame_flops(Nw, nf, steps=2, n_layers=Lw, d_model=dw, context_frames=7) / (989e12 * mfu))
assert fps_fast > 30, fps_fast                                          # 2 steps + 8-frame window: real-time
fps_8 = 1.0 / (frame_flops(Nw, nf, 8, Lw, dw, 15) / (989e12 * mfu))
assert abs(fps / fps_8 - 2.0) < 1e-9                                    # fps inversely proportional to steps
print(f"✅ back-of-envelope: 7B KV@4k = {kv/2**30:.0f} GiB, params {N7/1e9:.2f}B, ridge {ridge:.0f} FLOP/B, "
      f"decode <= {1/t16:.0f} tok/s, world-model {fps:.0f} -> {fps_fast:.0f} fps @40% MFU (attn {attn_share:.0%} of FLOPs)")
'''),

    # =================================================================== wrap-up
    md(r'''
## ⚠️ Common pitfalls
1. **Autograd**: forgetting `unbroadcast`; writing `_accum` as overwrite (`=`) instead of accumulate; recursive DFS blowing the stack on deep graphs; `backward` not following reverse topo order (propagating a node's grad before it has collected everything); the subgradient convention of `relu` at 0 differing from torch; forgetting `unsqueeze` before `expand` in the backward of `sum(dim)` (dimensions misaligned)
2. **Softmax**: not subtracting the max → `exp` overflows; putting the max into the graph is also fine, but know that its gradient contribution is 0
3. **Quantization**: scale of 0 (an all-zero channel) → NaN; an affine range that does not contain 0 → the padding zeros have error; truncating with `floor`/`int()` instead of round-half-even (systematic bias); accumulating int8 products in int8/int16 overflows; a per-input-channel activation scale cannot be pulled out of the GEMM (which is why SmoothQuant exists)
4. **Sampling**: `topk` is nondeterministic under ties; top-p keeps one token too few, missing "the token that crosses the threshold" (should be `cumsum - p_i < p`); repetition penalty using division on negative logits; temperature=0 divides by zero (should take the greedy branch)
5. **Beam search**: initial scores all 0 → beam copies of duplicates; beams that already emitted EOS keep accumulating log-prob; taking only beam candidates lets EOS crowd out the alive ones; wrong length penalty (ranking alive vs ranking finished)
6. **Speculative**: sampling from $p$ instead of the residual after a rejection; division by zero when $q(x)=0$ (the draft never samples a token with probability 0, but the implementation should clamp)
7. **BPE**: tie-break depending on dict order → not reproducible; overlapping matches when merging (`aaa`); merging by pair frequency instead of merge rank at encode time
8. **MoE**: gate weights not renormalized (the weights sum to < 1 after top-k); replacing `index_add_` with `y[tok] += ...` (accumulation is lost with duplicate indices); the aux loss using a gradient through $f$ (not differentiable)
9. **Ring buffer**: using the slot index as the RoPE position; wrong order after wrap-around; including empty slots (all-zero keys) in attention when $t<W$
10. **Roofline**: forgetting that KV cache reads are also bytes; using the sparse number for the bf16 peak; computing decode tokens/s from FLOPs (should use bandwidth)

## Interview follow-up Q&A

**Q1. How does your autograd engine support `x[idx]` (indexing / gather)? What is the backward?**
<details><summary>Answer</summary>

Forward `out = x.data[idx]`; backward is a **scatter-add**: `g = zeros_like(x.data); g.index_put_((idx,), out.grad, accumulate=True)`. `accumulate=True` is required because idx may contain duplicates (the same element gathered twice, so the gradients must be added), which is the same duality as forward broadcast → backward sum (the adjoint of copy is sum). The embedding-lookup gradient is exactly this, which is why embedding gradients are sparse.
</details>

**Q2. Why is reverse-mode suited to training? When is forward-mode better? Where does the memory overhead come from?**
<details><summary>Answer</summary>

One reverse-mode backward pass yields the gradient of a scalar loss w.r.t. **all** parameters, at a cost of roughly a constant multiple of the forward pass (for functions $\mathbb R^n \to \mathbb R$); forward-mode yields only one directional derivative (JVP) at a time, which suits few inputs and many outputs ($\mathbb R \to \mathbb R^m$) or Hessian-vector products (forward-over-reverse). The cost of reverse-mode is that **intermediate forward activations must be stored** (the `self.data` and `out.data` referenced in the closures) until backward, which is the main source of training memory; gradient checkpointing trades recomputation for memory ($O(\sqrt{L})$ storage).
</details>

**Q3. When do you use symmetric vs asymmetric quantization? Why per-channel for weights and usually per-token for activations?**
<details><summary>Answer</summary>

Weights are roughly zero-mean and symmetric → symmetric (zero point=0, so the int GEMM has no cross terms such as $z_x\sum w$). Activations after ReLU/GELU skew positive → affine gains one extra bit of effective precision (all 256 levels are used). The scale must be pullable out of $\sum_k$: the weight's per-**output**-channel scale depends on $m$ and the activation's per-token scale depends on $n$, both outside $k$ ✔; per-**input**-channel (depending on $k$) does not work → activation channel outliers need SmoothQuant to migrate them to the weight side, or the mixed precision of LLM.int8().
</details>

**Q4. How do you choose the clipping threshold? What is there besides round-to-nearest?**
<details><summary>Answer</summary>

Methods: percentile (99.9% / 99.99%), MSE minimization (grid-search $c$ to minimize $\|x-\hat x\|^2$), KL divergence (TensorRT calibration: minimize the KL between the original and quantized histograms). Advanced weight quantization: GPTQ (uses second-order information / the Hessian to quantize column by column and compensates the error onto the not-yet-quantized columns), AWQ (protects salient weight channels according to activation magnitude, similar in spirit to SmoothQuant), QAT (fake-quant during training + straight-through estimator).
</details>

**Q5. What is the complexity of top-k without sort? How is it done on GPU? Why do ties matter?**
<details><summary>Answer</summary>

Sort is $O(V\log V)$; quickselect is $O(V)$ on average and $O(V^2)$ in the worst case (introselect / median-of-medians guarantees $O(V)$); a heap is $O(V\log k)$. On GPU, **radix select** is commonly used (determine the k-th largest value bit by bit, one histogram per round), or blockwise top-k followed by a merge. Ties affect **reproducibility**: the same logits selecting different tokens on different kernels / devices breaks seeded tests and distributed consistency (every rank must sample the same token); so an explicit tie-break rule is needed (e.g. lower index wins).
</details>

**Q6. Why does beam search need 2·beam candidates? Why is beam search usually not used for open-ended generation?**
<details><summary>Answer</summary>

At each step at most beam candidates end in EOS and are moved to finished; taking 2·beam guarantees that the remaining non-EOS candidates can still fill beam alive slots. In open-ended generation, beam search approximates the model's mode, and the mode is often repetitive, bland text ("beam search curse", degeneration), with severe length bias as well; the output of sampling (top-p / min-p) is closer to the statistics of human text. Beam search remains effective for tasks with a clear "correct answer" such as translation / ASR.
</details>

**Q7. What determines the speedup of speculative decoding? Can it be used when the draft and target do not share a tokenizer? Is there an analogue for diffusion world models?**
<details><summary>Answer</summary>

Speedup ≈ $\mathbb E[\#\text{tokens}]/(1 + \gamma c)$, where $c$ = the ratio of the draft's to the target's per-step time, and $\mathbb E = (1-\alpha^{\gamma+1})/(1-\alpha)$. A higher $\alpha$ (a draft closer to the target) is better; $\gamma$ has an optimum. Because decode is memory-bound, the target verifying $\gamma+1$ tokens at once takes about as long as verifying 1 → a free win. The acceptance rule needs **distributions over the same vocabulary**; different tokenizers require extra alignment methods. Variants: Medusa / EAGLE (the model's own extra heads act as the draft), lookahead decoding. Diffusion analogue: a few-step distilled / consistency model generates a draft, which the large model then refines in a few steps; but there is no exact per-token accept/reject guarantee.
</details>

**Q8. How do you choose the MoE capacity factor? How does token dropping affect inference?**
<details><summary>Answer</summary>

Large cf → fewer drops but padding wastes compute and communication (the all-to-all buffer is a static $E\times C$); small cf → more tokens are dropped (they only take the residual) and quality degrades. Training commonly uses 1.0-1.25; at evaluation use a larger cf or dropless (MegaBlocks' block-sparse GEMM, or grouped GEMM by actual token counts). At inference, dropping makes outputs depend on **other requests in the same batch** (nondeterministic, different results for different batches), so inference is generally dropless. Load balancing can also use the router z-loss (stabilizing logits), expert choice routing (experts pick tokens, naturally balanced), and DeepSeek's aux-loss-free bias adjustment.
</details>

**Q9. How does the sliding-window ring buffer work with chunked prefill, RoPE, and attention sinks?**
<details><summary>Answer</summary>

Chunked prefill: the $c$ queries of a chunk need to see "the most recent $W$ entries in the cache + the causal part within the chunk", so during attention first concatenate `[cache(W), chunk(c)]` and use a banded mask, and after computing, write the last $\min(c, W)$ tokens of the chunk into the ring buffer (the buffer needs at least $W$ entries; to avoid a temporary concatenation you can allocate $W + c$). RoPE: rotate the key with its **absolute position** before writing (RoPE depends only on relative position differences, so consistent absolute positions suffice); or store the unrotated key and `pos_buf` and rotate at read time. Attention sink: additionally keep the KV of the first few tokens (never overwritten), otherwise softmax loses its place to "dump attention" and long-sequence generation collapses (StreamingLLM).
</details>

**Q10. A real-time world model must generate 30 frames per second; how would you estimate feasibility and what would you optimize?**
<details><summary>Answer</summary>

Budget: 33 ms/frame. FLOPs/frame = steps × (2N·$n_f$ + attention $4L n_f T_{kv} d$); divide by (peak × MFU) to get compute time. A whole-frame denoising step is compute-bound (intensity ≈ $n_f$), so the lever is **reducing FLOPs**: fewer denoising steps (distillation, consistency / shortcut models), fewer tokens per frame (a video VAE with a higher compression ratio, larger patches), a limited temporal context (sliding-window KV cache, so attention FLOPs do not grow over time), a smaller model / MoE (activating only some of the parameters). At the system level: FP8 / int8 GEMM, CUDA graphs to remove launch overhead, KV cache reuse of past frames (compute only the new frame), pipelining VAE decode in parallel with the next frame's generation. Also look at latency (the delay from interactive input to the picture), not just throughput.
</details>
'''),
]
