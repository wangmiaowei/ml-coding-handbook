from build import md, code, ex

CELLS = [
    md(r'''
# 02 · Tensor Puzzles (extreme broadcasting training)

Inspiration and rules come from Sasha Rush's **Tensor Puzzles** (MIT License): https://github.com/srush/Tensor-Puzzles .
The original has visualizations and property-based tests (`hypothesis`) in Colab; **we strongly recommend going through the original after finishing this notebook**. This chapter is a version with explanations, built-in tests, and an optional style hint; the problems correspond to the original 21 puzzles (the implementations and tests were rewritten here).

**Why this helps**: tensor-heavy interviews and everyday ML code both lean on dimensions, broadcasting, and reductions. These puzzles force you to think in **broadcasting + indexing only**; after finishing them, writing masks, gather, scatter, one-hot, cumsum and the like becomes very fast, and you stop making `(N,)` vs `(N,1)` mistakes.

## The original rules (a suggested constraint, not a requirement)
The puzzles are most instructive if you follow the original rules. The tests below only check that your function returns the correct values, so any correct solution passes; an optional style hint at the end of each run suggests how to stay within the original rules.

1. Each puzzle is **one line** of code (`return ...`), at most 80 columns.
2. Allowed only: `@`, arithmetic, comparisons, `.shape`, indexing (`a[:j]`, `a[:, None]`, `a[arange(10)]`), and **functions you wrote yourself in earlier puzzles**.
3. Only two helper functions are provided: `arange(i)` (replaces a for loop) and `where(q, a, b)` (replaces an if).
4. Not allowed: `view`, `sum`, `take`, `squeeze`, `tensor`, other `torch.*` functions…

Inputs are **int64** tensors by default (same as the original); `@` needs both sides to have the same dtype. Your result may be an integer or floating-point tensor (or even a NumPy array); only the values and shape are compared.

**Estimated time**: 2–3 hours. For each puzzle, draw the shapes on paper first, then write.
'''),
    code(r'''
import ast, inspect, textwrap
import torch
import numpy as np

torch.manual_seed(0)
print("torch", torch.__version__)

def arange(i: int):
    "Use this function to replace a for-loop."
    return torch.arange(i)

def where(q, a, b):
    "Use this function to replace an if-statement."
    return (q * a) + (~q) * b

ALLOWED_CALLS = {"arange", "where"}
DONE = []   # puzzle functions solved so far (may be used by later puzzles)

def check_rules(fn):
    """Optional style hint. Prints suggestions about the ORIGINAL puzzle rules
    (one line, <= 80 columns, only allowed calls). It never raises and never affects
    whether a puzzle counts as solved."""
    try:
        src = inspect.getsource(fn)
        if not src.lstrip().startswith(f"def {fn.__name__}("):
            return "no hint (source not found)"
        tree = ast.parse(textwrap.dedent(src))
        body = tree.body[0].body
        body = [b for b in body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]  # drop docstring
        tips = []
        if not (len(body) == 1 and isinstance(body[0], ast.Return)):
            tips.append("the original puzzle allows only a single `return` line")
        else:
            line = ast.get_source_segment(textwrap.dedent(src), body[0])
            if line and len(line) > 80:
                tips.append(f"the original puzzle keeps the line under 80 columns (yours: {len(line)})")
        allowed = ALLOWED_CALLS | {f.__name__ for f in DONE}
        names = set()
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    names.add(node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "?"))
        extra = sorted(names - allowed)
        if extra:
            tips.append("the original puzzle allows only arange, where and your earlier solutions, not " + ", ".join(f"`{n}`" for n in extra))
        return "tip: " + "; ".join(tips) if tips else "within the original rules"
    except Exception:
        return "no hint available"

def run(fn, test_fn, n_trials=50):
    """Run randomized value tests. The style hint is printed afterwards and never fails the puzzle."""
    g = torch.Generator().manual_seed(0)
    for _ in range(n_trials):
        test_fn(fn, g)
    hint = check_rules(fn)
    if fn not in DONE:
        DONE.append(fn)
    print(f"✅ {fn.__name__}: tests passed | {hint}")

def ri(g, *shape, lo=-5, hi=6):
    return torch.randint(lo, hi, shape, generator=g)

def rn(g, lo=1, hi=8):
    return int(torch.randint(lo, hi, (1,), generator=g))
'''),
    md(r'''
### Two facts every puzzle uses

**Fact 1: `where` as arithmetic.** The helper is $\text{where}(q,a,b)=q\cdot a+(1-q)\cdot b$ with $q\in\{0,1\}$ (a boolean tensor, promoted to an integer in the arithmetic), broadcast by the rules of Chapter 01. For $q=1$ this is $a$, for $q=0$ it is $b$. Two differences from `torch.where`: (1) the result dtype follows ordinary type promotion, so `where(q, 1, 0)` is an int64 tensor; (2) if the unselected value is `inf` or `nan`, then $0\cdot\infty=\text{NaN}$ leaks through. The puzzles use integers, so (2) never arises here, but Chapter 03 shows the same effect in gradients.

**Fact 2: every linear map is a matrix product (aggregation by `@`).** Let $f:\mathbb R^n\to\mathbb R^m$ be linear and let $e_k$ be the $k$-th standard basis vector. Define $M\in\mathbb R^{n\times m}$ by $M[k,\cdot\,]=f(e_k)$. Then for any $v=\sum_k v_ke_k$,

$$f(v)=\sum_k v_k f(e_k)\quad\Longrightarrow\quad f(v)_j=\sum_{k} v_k\,M[k,j]=(v\,@\,M)_j .$$

Read $M[k,j]$ as "how much of input $k$ flows into output $j$". When $M$ is a 0/1 matrix, $(v@M)_j$ is simply the sum of the inputs routed to output $j$. Several puzzles below are this one idea with a cleverly chosen $M$ (the recap at the end lists them, so you are not spoiled now). The price of this style: building an $n\times m$ matrix costs $O(nm)$ time and memory, whereas dedicated kernels such as `torch.cumsum`, `index_add_` or `bincount` are $O(n)$ or $O(n+m)$. The puzzles train the reasoning; in production code you call the dedicated kernel.

Each puzzle has a collapsed **"Why it works"** note with a short proof of the reference construction. Open it only after you have solved the puzzle.

### First, an example (style-hint demo)
'''),
    code(r'''
def example_double(a):
    return a + a
print(check_rules(example_double))
def bad_example(a):
    return torch.sum(a)
print(check_rules(bad_example))   # prints a tip; the hint never raises
'''),
    md(r'''
## Puzzle 1 · `ones(i)` — all-ones vector of length i
Hint: every element of `arange(i)` is ≥ 0.

The test accepts any correct values, but later puzzles combine `ones` with int64 inputs through `@`, so returning an int64 tensor keeps your own later solutions simple.

<details><summary>Why it works (open after solving)</summary>

For every $k$, `arange(i)[k]` $=k\ge0$, so the condition is the all-True vector and $\text{where}(1,1,0)=1\cdot1+0\cdot0=1$ in every position. The scalars $1$ and $0$ broadcast to the condition's shape `(i,)`.
</details>
'''),
    ex(r'''
def ones(i: int):
    # TODO
    raise NotImplementedError
''', r'''
def ones(i: int):
    return where(arange(i) >= 0, 1, 0)
'''),
    code(r'''
def t_ones(fn, g):
    i = rn(g); assert same_values(fn(i), torch.ones(i, dtype=torch.long))
run(ones, t_ones)
'''),
    md(r'''
## Puzzle 2 · `sum(a)` — return the sum with shape `(1,)`
Hint: dot product = sum. `a[None]` is `(1, n)`.

<details><summary>Why it works (open after solving)</summary>

`a[None]` has shape $(1,n)$ and `ones(n)` has shape $(n,)$, so `@` is a (row vector) $\times$ (vector) product with shape $(1,)$: $\;(a[\text{None}]\,@\,\mathbf 1)_0=\sum_{k} a_k\cdot 1=\sum_k a_k$. In the language of Fact 2, $M$ is the single all-ones column.
</details>
'''),
    ex(r'''
def sum(a):
    # TODO
    raise NotImplementedError
''', r'''
def sum(a):
    return a[None] @ ones(a.shape[0])
'''),
    code(r'''
def t_sum(fn, g):
    a = ri(g, rn(g)); assert same_values(fn(a), a.sum(0, keepdim=True))
run(sum, t_sum)
'''),
    md(r'''
## Puzzle 3 · `outer(a, b)` — outer product `out[i, j] = a[i] * b[j]`

<details><summary>Why it works (open after solving)</summary>

`a[:, None]` has shape $(n,1)$ and `b[None, :]` has shape $(1,m)$. By the broadcasting rule (Chapter 01) the product has shape $(n,m)$ and entry $(i,j)$ reads $a[i,0]$ and $b[0,j]$, so $\text{out}[i,j]=a_i b_j$. No sum is involved, so no `@` is needed.
</details>
'''),
    ex(r'''
def outer(a, b):
    # TODO
    raise NotImplementedError
''', r'''
def outer(a, b):
    return a[:, None] * b[None, :]
'''),
    code(r'''
def t_outer(fn, g):
    a, b = ri(g, rn(g)), ri(g, rn(g)); assert same_values(fn(a, b), torch.outer(a, b))
run(outer, t_outer)
'''),
    md(r'''
## Puzzle 4 · `diag(a)` — the diagonal of a square matrix

<details><summary>Why it works (open after solving)</summary>

Indexing with two integer tensors of the same shape $(n,)$ picks the element pairs $(r_k, c_k)$: $\text{out}[k]=a[r_k, c_k]$. With $r=c=\text{arange}(n)$ this is $a[k,k]$.
</details>
'''),
    ex(r'''
def diag(a):
    # TODO
    raise NotImplementedError
''', r'''
def diag(a):
    return a[arange(a.shape[0]), arange(a.shape[0])]
'''),
    code(r'''
def t_diag(fn, g):
    n = rn(g); a = ri(g, n, n); assert same_values(fn(a), torch.diagonal(a))
run(diag, t_diag)
'''),
    md(r'''
## Puzzle 5 · `eye(j)` — identity matrix

<details><summary>Why it works (open after solving)</summary>

`arange(j)[:, None] == arange(j)` compares a $(j,1)$ column with a $(1,j)$ row, giving the $(j,j)$ boolean matrix with entry $[r=c]$, which is the Kronecker delta $\delta_{rc}$; `where` turns it into $0/1$ integers.
</details>
'''),
    ex(r'''
def eye(j: int):
    # TODO
    raise NotImplementedError
''', r'''
def eye(j: int):
    return where(arange(j)[:, None] == arange(j), 1, 0)
'''),
    code(r'''
def t_eye(fn, g):
    j = rn(g); assert same_values(fn(j), torch.eye(j, dtype=torch.long))
run(eye, t_eye)
'''),
    md(r'''
## Puzzle 6 · `triu(j)` — upper-triangular (including diagonal) all-ones matrix
💡 This is the same thing as the attention causal mask (up to a transpose).

<details><summary>Why it works (open after solving)</summary>

Same broadcasting as `eye`, with the comparison $[r\le c]$: entry $(r,c)$ is 1 exactly on and above the diagonal. The causal mask of Chapter 01 is $[c\le r]$ (key index $\le$ query index), i.e. the transpose.
</details>
'''),
    ex(r'''
def triu(j: int):
    # TODO
    raise NotImplementedError
''', r'''
def triu(j: int):
    return where(arange(j)[:, None] <= arange(j), 1, 0)
'''),
    code(r'''
def t_triu(fn, g):
    j = rn(g); assert same_values(fn(j), torch.triu(torch.ones(j, j, dtype=torch.long)))
run(triu, t_triu)
'''),
    md(r'''
## Puzzle 7 · `cumsum(a)` — prefix sum
Hint: use one matrix multiplication. `out[j] = Σ_{i ≤ j} a[i]`; which matrix has `[i, j]` equal to 1 when `i ≤ j`?

<details><summary>Why it works (open after solving)</summary>

Let $T=\text{triu}(n)$, so $T[i,j]=[i\le j]$. Then
$$(a\,@\,T)_j=\sum_{i=0}^{n-1}a_i\,[i\le j]=\sum_{i\le j}a_i ,$$
which is the inclusive prefix sum. This is Fact 2 with $M=T$: input $i$ flows into every output $j\ge i$. Cost $O(n^2)$, versus $O(n)$ for `torch.cumsum`.
</details>
'''),
    ex(r'''
def cumsum(a):
    # TODO
    raise NotImplementedError
''', r'''
def cumsum(a):
    return a @ triu(a.shape[0])
'''),
    code(r'''
def t_cumsum(fn, g):
    a = ri(g, rn(g)); assert same_values(fn(a), torch.cumsum(a, 0))
run(cumsum, t_cumsum)
'''),
    md(r'''
## Puzzle 8 · `diff(a, i)` — `out[0] = a[0]`, `out[k] = a[k] - a[k-1]` (k ≥ 1), `i = len(a)`
⚠️ Note that `a[-1]` is legal in PyTorch (it takes the last element), so use `where` to handle the k=0 case.

<details><summary>Why it works (open after solving)</summary>

For $k\ge1$ the second term is $a[k-1]$, so $\text{out}_k=a_k-a_{k-1}$. For $k=0$ the index $k-1=-1$ is still *legal* (it reads the last element), so both branches are computed, but the condition $k\ne0$ is false and `where` selects $0$, giving $\text{out}_0=a_0$. This is the inverse of `cumsum`: $\sum_{k\le j}\text{out}_k$ telescopes to $a_j$.
</details>
'''),
    ex(r'''
def diff(a, i: int):
    # TODO
    raise NotImplementedError
''', r'''
def diff(a, i: int):
    return a[arange(i)] - where(arange(i) != 0, a[arange(i) - 1], 0)
'''),
    code(r'''
def t_diff(fn, g):
    a = ri(g, rn(g)); ref = torch.cat([a[:1], a[1:] - a[:-1]])
    assert same_values(fn(a, a.shape[0]), ref)
run(diff, t_diff)
'''),
    md(r'''
## Puzzle 9 · `vstack(a, b)` — stack two length-i vectors into `(2, i)`

<details><summary>Why it works (open after solving)</summary>

The condition `arange(2)[:, None] == 0` has shape $(2,1)$ and is $[r=0]$; $a$ and $b$ have shape $(n,)$, i.e. $(1,n)$ after right-alignment. So the result has shape $(2,n)$ with row $0$ equal to $a$ and row $1$ equal to $b$.
</details>
'''),
    ex(r'''
def vstack(a, b):
    # TODO
    raise NotImplementedError
''', r'''
def vstack(a, b):
    return where(arange(2)[:, None] == 0, a, b)
'''),
    code(r'''
def t_vstack(fn, g):
    n = rn(g); a, b = ri(g, n), ri(g, n); assert same_values(fn(a, b), torch.stack([a, b]))
run(vstack, t_vstack)
'''),
    md(r'''
## Puzzle 10 · `roll(a, i)` — circular left shift by one: `out[k] = a[(k + 1) % i]`

<details><summary>Why it works (open after solving)</summary>

Gathering with the index vector $\pi(k)=(k+1)\bmod n$ gives $\text{out}_k=a_{\pi(k)}$. The map $\pi$ is a bijection on $\{0,\dots,n-1\}$ (its inverse is $k\mapsto(k-1)\bmod n$), so every element appears exactly once; the modulo handles the wrap-around $n-1\mapsto0$.
</details>
'''),
    ex(r'''
def roll(a, i: int):
    # TODO
    raise NotImplementedError
''', r'''
def roll(a, i: int):
    return a[(arange(i) + 1) % i]
'''),
    code(r'''
def t_roll(fn, g):
    a = ri(g, rn(g)); assert same_values(fn(a, a.shape[0]), torch.roll(a, -1))
run(roll, t_roll)
'''),
    md(r'''
## Puzzle 11 · `flip(a, i)` — reverse

<details><summary>Why it works (open after solving)</summary>

The index map $k\mapsto n-1-k$ sends $0\mapsto n-1$ and $n-1\mapsto0$ and is its own inverse, so it is a bijection that reverses the order: $\text{out}_k=a_{n-1-k}$.
</details>
'''),
    ex(r'''
def flip(a, i: int):
    # TODO
    raise NotImplementedError
''', r'''
def flip(a, i: int):
    return a[i - arange(i) - 1]
'''),
    code(r'''
def t_flip(fn, g):
    a = ri(g, rn(g)); assert same_values(fn(a, a.shape[0]), torch.flip(a, (0,)))
run(flip, t_flip)
'''),
    md(r'''
## Puzzle 12 · `compress(g, v, i)` — **pack** the elements of `v` where `g` is True to the front, pad the rest with 0 (length i)
Example: `g=[T,F,T]`, `v=[5,6,7]` → `[5,7,0]`.
Hint: the destination of a kept element k is `cumsum(g)[k] - 1`; build an `(i, i)` "routing matrix" and then use `v @ M`.
(This is stream compaction — the core of `nonzero` on GPU / MoE token dispatch.)

<details><summary>Why it works (open after solving)</summary>

Let $g_k\in\{0,1\}$, $c_k=\sum_{l\le k}g_l$ (the inclusive cumsum) and $K=\sum_k g_k$, the number of kept elements. Define the routing matrix $M[k,j]=g_k\,[j=c_k-1]$ and output $\text{out}=v@M$, i.e. $\text{out}_j=\sum_k v_k\,g_k\,[c_k-1=j]$.
1. **Each kept element has exactly one destination**: row $k$ of $M$ has a single 1, in column $c_k-1$, when $g_k=1$, and is all zero when $g_k=0$.
2. **Destinations are distinct and fill $0,\dots,K-1$ in order**: $c$ is non-decreasing and increases by exactly one at every kept position, so the kept positions $k_1<k_2<\dots<k_K$ have $c_{k_m}=m$, i.e. destination $m-1$.
3. Hence for $j<K$ exactly one term of the sum survives, $\text{out}_j=v_{k_{j+1}}$ (the $(j+1)$-th kept value, in the original order), and for $j\ge K$ no term survives, so $\text{out}_j=0$.

In code, `where(g[:, None], arange(i) == (c - 1)[:, None], 0)` builds exactly this $M$: the inner comparison is $[j=c_k-1]$ with shape $(n,n)$, and the outer `where` zeroes the rows with $g_k=0$.
</details>
'''),
    ex(r'''
def compress(g, v, i: int):
    # TODO
    raise NotImplementedError
''', r'''
def compress(g, v, i: int):
    return v @ where(g[:, None], arange(i) == (cumsum(1 * g) - 1)[:, None], 0)
'''),
    code(r'''
def t_compress(fn, g):
    n = rn(g); v = ri(g, n); gg = torch.rand(n, generator=g) < 0.5
    ref = torch.zeros(n, dtype=torch.long); kept = v[gg]; ref[: len(kept)] = kept
    assert same_values(fn(gg, v, n), ref)
run(compress, t_compress)
'''),
    md(r'''
## Puzzle 13 · `pad_to(a, i, j)` — truncate or zero-pad a length-i vector to length j

<details><summary>Why it works (open after solving)</summary>

The rectangular identity $M[k,c]=[k=c]$ with shape $(i,j)$ gives $(a@M)_c=\sum_{k<i}a_k[k=c]$. If $c<i$ the single term $k=c$ survives, so $\text{out}_c=a_c$; if $c\ge i$ no $k$ matches, so $\text{out}_c=0$. Truncation ($j<i$) and padding ($j>i$) are the same formula.
</details>
'''),
    ex(r'''
def pad_to(a, i: int, j: int):
    # TODO
    raise NotImplementedError
''', r'''
def pad_to(a, i: int, j: int):
    return a @ where(arange(i)[:, None] == arange(j), 1, 0)
'''),
    code(r'''
def t_pad_to(fn, g):
    i, j = rn(g), rn(g); a = ri(g, i)
    ref = torch.zeros(j, dtype=torch.long); m = min(i, j); ref[:m] = a[:m]
    assert same_values(fn(a, i, j), ref)
run(pad_to, t_pad_to)
'''),
    md(r'''
## Puzzle 14 · `sequence_mask(values, length)` — `values: (B, T)`, `length: (B,)`; keep only the first `length[b]` entries of each row, set the rest to 0
💡 The padding mask, used every day in transformers.

<details><summary>Why it works (open after solving)</summary>

`length[:, None] > arange(T)` compares a $(B,1)$ column with a $(1,T)$ row, so entry $(b,t)$ is $[t<\text{length}_b]$; `where` keeps `values[b, t]` there and writes 0 elsewhere. It is the padding mask of Chapter 01 applied by selection.
</details>
'''),
    ex(r'''
def sequence_mask(values, length):
    # TODO
    raise NotImplementedError
''', r'''
def sequence_mask(values, length):
    return where(length[:, None] > arange(values.shape[1]), values, 0)
'''),
    code(r'''
def t_seqmask(fn, g):
    B, Tn = rn(g), rn(g); v = ri(g, B, Tn); L = torch.randint(0, Tn + 1, (B,), generator=g)
    ref = v * (torch.arange(Tn)[None, :] < L[:, None])
    assert same_values(fn(v, L), ref)
run(sequence_mask, t_seqmask)
'''),
    md(r'''
## Puzzle 15 · `bincount(a, j)` — count how many times each value in `0..j-1` appears
Hint: `eye(j)[a]` is exactly one-hot!

<details><summary>Why it works (open after solving)</summary>

`eye(j)[a]` selects rows of the identity: row $k$ is $e_{a_k}^\top$, so the $(n,j)$ matrix is $O[k,c]=[a_k=c]$ (one-hot). Then $(\mathbf 1@O)_c=\sum_k[a_k=c]=\#\{k:a_k=c\}$, the count of value $c$. Cost $O(nj)$ versus $O(n+j)$ for `torch.bincount`.
</details>
'''),
    ex(r'''
def bincount(a, j: int):
    # TODO
    raise NotImplementedError
''', r'''
def bincount(a, j: int):
    return ones(a.shape[0]) @ eye(j)[a]
'''),
    code(r'''
def t_bincount(fn, g):
    j = rn(g); a = torch.randint(0, j, (rn(g),), generator=g)
    assert same_values(fn(a, j), torch.bincount(a, minlength=j))
run(bincount, t_bincount)
'''),
    md(r'''
## Puzzle 16 · `scatter_add(values, link, j)` — `out[link[k]] += values[k]`, output length j
💡 Equivalent to `torch.zeros(j).index_add_(0, link, values)`; GNN message aggregation, MoE combine, and segment sum are all this.

<details><summary>Why it works (open after solving)</summary>

With the one-hot matrix $O[k,c]=[\text{link}_k=c]$ from the previous puzzle, $(\text{values}@O)_c=\sum_k \text{values}_k[\text{link}_k=c]=\sum_{k:\,\text{link}_k=c}\text{values}_k$. Repeated destinations add up automatically because `@` sums over $k$; this is exactly the accumulation semantics of `index_add_` (and `bincount` is the special case $\text{values}=\mathbf 1$).
</details>
'''),
    ex(r'''
def scatter_add(values, link, j: int):
    # TODO
    raise NotImplementedError
''', r'''
def scatter_add(values, link, j: int):
    return values @ eye(j)[link]
'''),
    code(r'''
def t_scatter(fn, g):
    j, n = rn(g), rn(g); values = ri(g, n); link = torch.randint(0, j, (n,), generator=g)
    ref = torch.zeros(j, dtype=torch.long).index_add_(0, link, values)
    assert same_values(fn(values, link, j), ref)
run(scatter_add, t_scatter)
'''),
    md(r'''
## Puzzle 17 · `flatten(a, i, j)` — `(i, j)` → `(i*j,)` (row-major)

<details><summary>Why it works (open after solving)</summary>

Row-major flattening sends $(r,c)$ to $t=rj+c$ with $0\le c<j$. By the division algorithm every $t\in\{0,\dots,ij-1\}$ has exactly one such representation, namely $r=\lfloor t/j\rfloor$ and $c=t\bmod j$, so $\text{out}_t=a[t\,//\,j,\ t\,\%\,j]$ visits every element once, in row-major order.
</details>
'''),
    ex(r'''
def flatten(a, i: int, j: int):
    # TODO
    raise NotImplementedError
''', r'''
def flatten(a, i: int, j: int):
    return a[arange(i * j) // j, arange(i * j) % j]
'''),
    code(r'''
def t_flatten(fn, g):
    i, j = rn(g), rn(g); a = ri(g, i, j); assert same_values(fn(a, i, j), a.reshape(-1))
run(flatten, t_flatten)
'''),
    md(r'''
## Puzzle 18 · `linspace(i, j, n)` — n evenly spaced points from i to j (float). When n = 1, return `[i]`.
Hint: avoid dividing by 0 — think about `(n - 1) + (n == 1)`.

<details><summary>Why it works (open after solving)</summary>

The target is $x_k=i+(j-i)\,\frac{k}{n-1}$ for $k=0,\dots,n-1$, so $x_0=i$ and $x_{n-1}=j$ with equal steps $\frac{j-i}{n-1}$. For $n=1$ the denominator would be 0; `(n - 1) + (n == 1)` equals $n-1$ for $n\ge2$ and $1$ for $n=1$, which gives $x_0=i$. Dividing an integer tensor by an int with `/` is true division, so the result is a float tensor.
</details>
'''),
    ex(r'''
def linspace(i, j, n: int):
    # TODO
    raise NotImplementedError
''', r'''
def linspace(i, j, n: int):
    return i + (j - i) * arange(n) / ((n - 1) + (n == 1))
'''),
    code(r'''
def t_linspace(fn, g):
    i, j, n = float(rn(g, -5, 5)), float(rn(g, -5, 5)), rn(g)
    assert_close(fn(i, j, n), torch.linspace(i, j, n))
run(linspace, t_linspace)
'''),
    md(r'''
## Puzzle 19 · `heaviside(a, b)` — `a < 0 → 0`, `a == 0 → b`, `a > 0 → 1`

<details><summary>Why it works (open after solving)</summary>

The outer `where` handles $a=0\mapsto b$; for $a\ne0$ the inner `where` gives $[a>0]$, i.e. $1$ for $a>0$ and $0$ for $a<0$. The three cases are disjoint and cover every value of $a$.
</details>
'''),
    ex(r'''
def heaviside(a, b):
    # TODO
    raise NotImplementedError
''', r'''
def heaviside(a, b):
    return where(a == 0, b, where(a > 0, 1, 0))
'''),
    code(r'''
def t_heaviside(fn, g):
    n = rn(g); a, b = ri(g, n, lo=-2, hi=3), ri(g, n)
    assert same_values(fn(a, b), torch.heaviside(a, b))
run(heaviside, t_heaviside)
'''),
    md(r'''
## Puzzle 20 · `repeat(a, d)` — `(i,)` → `(d, i)`, every row is a

<details><summary>Why it works (open after solving)</summary>

`a[None, :]` is $(1,n)$ and `ones(d)[:, None]` is $(d,1)$; the broadcast product has shape $(d,n)$ with entry $(r,c)=a_c\cdot1$. (A pure `expand` would give the same values without copying; the multiplication materialises the $(d,n)$ result.)
</details>
'''),
    ex(r'''
def repeat(a, d: int):
    # TODO
    raise NotImplementedError
''', r'''
def repeat(a, d: int):
    return a[None, :] * ones(d)[:, None]
'''),
    code(r'''
def t_repeat(fn, g):
    a, d = ri(g, rn(g)), rn(g); assert same_values(fn(a, d), a.repeat(d, 1))
run(repeat, t_repeat)
'''),
    md(r'''
## Puzzle 21 · `bucketize(v, boundaries)` — for each `v[k]`, return the number of boundaries strictly less than it (boundaries ascending)
Equivalent to `torch.bucketize(v, boundaries, right=False)`. 💡 Used in quantization, histograms, and mapping continuous time t to a discrete timestep bin.

<details><summary>Why it works (open after solving)</summary>

`v[:, None] > boundaries` is the $(N,m)$ matrix $[\beta_l<v_k]$; multiplying by `ones(m)` sums each row, so $\text{out}_k=\#\{l:\beta_l<v_k\}$. If the boundaries are sorted ascending, the set $\{l:\beta_l<v_k\}$ is a prefix $\{0,\dots,r-1\}$ (once $\beta_l\ge v_k$, all later $\beta$'s are too), so $r$ is the index with $\beta_{r-1}<v_k\le\beta_r$, which is exactly the definition of `torch.bucketize(v, boundaries, right=False)`. (Without sorting, the count is still well defined but is no longer an insertion index.)
</details>
'''),
    ex(r'''
def bucketize(v, boundaries):
    # TODO
    raise NotImplementedError
''', r'''
def bucketize(v, boundaries):
    return (1 * (v[:, None] > boundaries)) @ ones(boundaries.shape[0])
'''),
    code(r'''
def t_bucketize(fn, g):
    b = torch.sort(torch.unique(ri(g, rn(g), lo=-6, hi=7))).values; v = ri(g, rn(g), lo=-8, hi=9)
    assert same_values(fn(v, b), torch.bucketize(v, b, right=False))
run(bucketize, t_bucketize)
'''),
    md(r'''
---
## Bonus · interview-style broadcasting problems (any torch function is allowed here, but **no Python loops**)

<details><summary>Why the reference solutions work (open after solving)</summary>

- `batched_diag_embed`: with $x\in\mathbb R^{B\times n}$, `x[:, :, None] * eye(n)` broadcasts $(B,n,1)$ against $(n,n)$ to $(B,n,n)$ with entry $x_{b,i}\,\delta_{ij}$: $x_{b,i}$ on the diagonal, 0 elsewhere. $O(Bn^2)$ time and memory, the size of the output.
- `onehot_argmax`: `argmax` returns the index of the **first** maximal value, so comparing a $(1,K)$ `arange` with the $(B,1)$ argmax column gives exactly one True per row, even with ties.
- `segment_max`: the membership matrix $\text{member}[s,k]=[\text{seg}_k=s]$ has shape $(S,N)$; filling non-members with $-\infty$ and taking `amax` over $k$ gives $\max\{v_k:\text{seg}_k=s\}$, and $\max\emptyset=-\infty$ for an empty segment ($-\infty$ is the identity element of max). Cost $O(SN)$ time and memory, versus $O(N)$ for `scatter_reduce(..., reduce="amax")`. Max is not linear, so it cannot be written as a matrix product; masking with the identity element of the reduction ($-\infty$ for max, $0$ for sum, $1$ for product) is the general replacement.
</details>
'''),
    ex(r'''
def batched_diag_embed(x):
    """x: (B, n) -> (B, n, n) with x on each diagonal. No torch.diag_embed, no loops."""
    # TODO
    raise NotImplementedError

def onehot_argmax(logits):
    """logits: (B, K) float -> (B, K) float one-hot of the argmax (first max on ties)."""
    # TODO
    raise NotImplementedError

def segment_max(values, seg, num_segments):
    """values: (N,) float, seg: (N,) long in [0, num_segments). Return (num_segments,) max per
    segment, -inf for empty segments. No loops (hint: broadcast to (num_segments, N) + masked fill)."""
    # TODO
    raise NotImplementedError
''', r'''
def batched_diag_embed(x):
    """x: (B, n) -> (B, n, n) with x on each diagonal. No torch.diag_embed, no loops."""
    n = x.shape[1]
    return x[:, :, None] * torch.eye(n, dtype=x.dtype, device=x.device)

def onehot_argmax(logits):
    """logits: (B, K) float -> (B, K) float one-hot of the argmax (first max on ties)."""
    idx = logits.argmax(dim=1)
    return (torch.arange(logits.shape[1], device=logits.device)[None, :] == idx[:, None]).to(logits.dtype)

def segment_max(values, seg, num_segments):
    """values: (N,) float, seg: (N,) long in [0, num_segments). Return (num_segments,) max per
    segment, -inf for empty segments. No loops (hint: broadcast to (num_segments, N) + masked fill)."""
    member = seg[None, :] == torch.arange(num_segments, device=values.device)[:, None]   # (S, N)
    return values[None, :].masked_fill(~member, float("-inf")).amax(dim=1)
'''),
    code(r'''
x = torch.randn(3, 4)
assert_close(batched_diag_embed(x), torch.diag_embed(x))
l = torch.tensor([[1., 3., 3.], [0., -1., 2.]])
assert same_values(onehot_argmax(l), torch.tensor([[0., 1., 0.], [0., 0., 1.]]))
vals = torch.tensor([1., 5., -2., 3., 4.]); seg = torch.tensor([0, 0, 2, 2, 0])
out = segment_max(vals, seg, 4)
assert same_values(out[[0, 2]], torch.tensor([5., 3.])) and np.isneginf(np.asarray(out)[[1, 3]]).all()
ref = torch.full((4,), float("-inf")).scatter_reduce(0, seg, vals, reduce="amax")
assert_close(out, ref)
print("✅ bonus puzzles")
'''),
    md(r'''
## Recap: the 4 patterns behind these puzzles
1. **Compare `arange`s to build masks**: `arange(n)[:, None] <= arange(n)` → triu / causal mask / sequence mask / pad.
2. **`eye(j)[idx]` = one-hot**, then aggregate with `@` → bincount, scatter_add, segment sum, MoE combine.
3. **Matrix multiplication = weighted sum**: sum, cumsum, compress, pad_to are all "build a 0/1 matrix, then multiply".
4. **Integer index arithmetic**: `//` and `%` for flatten/unflatten, `(k+1) % n` for roll, `n-1-k` for flip.

Patterns 2 and 3 are the same theorem (Fact 2 at the top): a linear map $f$ is $v\mapsto v@M$ with $M[k,j]=f(e_k)_j$, "how much of input $k$ flows into output $j$". The matrices used in this chapter:

| Puzzle | $M[k,j]$ | Output $(v@M)_j$ |
|---|---|---|
| `sum` | $1$ (a single column) | $\sum_k v_k$ |
| `cumsum` | $[k\le j]$ | $\sum_{k\le j}v_k$ |
| `pad_to` | $[k=j]$ | $v_j$ if $j<n$, else $0$ |
| `compress` | $g_k\,[j=c_k-1]$, $c=\text{cumsum}(g)$ | the $(j+1)$-th kept value, or $0$ |
| `bincount` (with $v=\mathbf 1$) | $[a_k=j]$ | $\#\{k: a_k=j\}$ |
| `scatter_add` | $[\text{link}_k=j]$ | $\sum_{k:\,\text{link}_k=j}v_k$ |

Patterns 1 and 4 are about indices rather than values: index maps that are **bijections** (roll, flip, flatten) permute elements, and comparisons of broadcast `arange`s (pattern 1) produce the Iverson-bracket matrices $[\,\cdot\,]$ that the table uses. Every $M$ above costs $O(nm)$ memory, which is why production code uses the $O(n)$ kernels (`cumsum`, `index_add_`, `bincount`, `nonzero`) instead.

After finishing, go through the original https://github.com/srush/Tensor-Puzzles (one-click open in Colab, with visualizations) again, and pay special attention to the fact that the original uses `hypothesis` for random-shape testing, which can uncover your edge-case bugs.
'''),
]
