from build import md, code, ex

CELLS = [
    md(r'''
# 27 · Practical Coding III: Iterators, Parsers & Dependency Graphs

The second family of practical engineering questions is about **state and structure** rather than concurrency:
a data loader that can be checkpointed and resumed, a spreadsheet that recomputes formulas, a path resolver, a
profiler post-processor, a job scheduler. Each is a small, precise spec with many edge cases, and each is usually
asked in levels ("now support X", "now detect Y").

**Learning goals**
- Design **resumable iterators** whose `get_state()` fully determines the remaining stream: over a list, over many
  files, over a weighted mixture of datasets, and across epochs with per-epoch seeded shuffling
- Write a **tokenizer** and a **recursive-descent parser** with correct precedence, associativity and unary minus,
  and reject malformed input with a clear error
- Build a **spreadsheet engine**: dependency graph, recomputation in topological order, and cycle detection
- Resolve file-system paths (`.`, `..`, `~`, absolute paths, symlinks with loop detection)
- Convert periodic **profiler stack samples** into start/end trace events, including recursion
- Schedule jobs with **Kahn's algorithm + a heap**, compute earliest finish times and the **critical path**
- Solve the interval problems common in infrastructure questions (merge, minimum number of GPUs, common free time)
  and a **trie** autocomplete with top-k by frequency

**Estimated time**: 3–3.5 hours (priority: resumable iterators → spreadsheet (needs the parser) → scheduling → profiler
events → intervals → paths → trie)

> Practical-round rhythm for spec-heavy problems: (1) restate the spec as precise rules and write two or three tiny
> examples *before* coding, (2) agree on the error behaviour, (3) implement the simplest version, (4) test the edge
> cases you listed, (5) state complexity. Interviewers grade the clarity of the spec as much as the code.
'''),
    code(r'''
import heapq
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict, deque

print("python", sys.version.split()[0])


class CycleError(ValueError):
    """Raised when a dependency graph would contain a cycle."""
'''),

    # ------------------------------------------------------------------ 1. resumable iterators
    md(r'''
## 1. Resumable iterators

Training jobs are pre-empted and restarted. To resume *exactly* where it stopped (same next sample, same order,
no sample seen twice or skipped within the epoch), the data pipeline must be checkpointable.

**Interface.** An iterator object with `__iter__`, `__next__`, plus
- `get_state()` → a small, **JSON-serialisable** value (dicts, lists, ints, floats, strings), so it can be written
  to the checkpoint file next to the model weights;
- `set_state(state)` → restores it.

**The resumable-iterator invariant.** Fix the constructor arguments $A$. Let $X_A = (x_0, x_1, \dots)$ be the stream an
uninterrupted iterator built from $A$ produces. Then for every $k$:
> if `it` was built from $A$ and has yielded $x_0..x_{k-1}$, and `s = it.get_state()`, then a **fresh** iterator
> built from $A$, after `set_state(s)`, yields exactly $x_k, x_{k+1}, \dots$.

In words: *the state, together with the constructor arguments, fully determines the remaining stream.* Two
consequences you must design for:
1. **The state is a snapshot.** Advancing `it` after `get_state()` must not change `s` (return copies, not
   references to internal mutable lists).
2. **Everything that influences future output must be in the state or derivable from it**: positions, the epoch
   number, and the random-number generator. The constructor arguments (data, seed, weights) need not be stored.

**Randomness, two designs.**
- *Stateful RNG*: keep a `random.Random` and store `rng.getstate()` in the state (convert its tuple to lists for JSON
  and back to tuples in `set_state`). The state is ~2.5 KB.
- *Counter-based RNG*: derive the randomness for step $t$ (or epoch $e$) from `(seed, t)` alone, e.g.
  `random.Random(f"{seed}:{t}")`. The state is then just counters. This is the idea behind counter-based generators
  (Philox, used by GPU frameworks) and makes "jump to step $t$" $O(1)$.

**How the tests check the invariant.** For every checkpoint position $k$ (including 0 and the end), take $k$ items,
serialise the state through `json.dumps`/`json.loads`, restore into a fresh iterator, and compare the rest to the
uninterrupted stream. They never look at the *format* of your state.

> 🗣️ **How to say it in the interview**: "The contract I'll guarantee is that the state plus the constructor arguments fully determine the remaining stream. So the state must contain the position in every source and enough to reproduce the randomness; I'll make the randomness a pure function of the seed and a step counter, so the state is just a few integers."
'''),
    code(r'''
def take(it, n):
    """Next n items of iterator `it` (fewer if it is exhausted)."""
    out = []
    for _ in range(n):
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


def check_resumable(make_iter, total, checkpoints=None):
    """Test the resumable-iterator invariant: for each checkpoint k, (first k items) + (resume from a
    JSON round-tripped state in a FRESH iterator) == the uninterrupted stream (first `total` items)."""
    reference = take(make_iter(), total)
    for k in (checkpoints if checkpoints is not None else range(len(reference) + 1)):
        it = make_iter()
        head = take(it, k)
        raw = it.get_state()
        take(it, 3)                                       # advancing the original must not change the snapshot...
        state = json.loads(json.dumps(raw))               # ...which must survive a round trip through a checkpoint file
        fresh = make_iter()
        fresh.set_state(state)
        tail = take(fresh, total - k)
        assert head + tail == reference, f"resume at {k}: got {head + tail[:5]}..., expected {reference[k:k+5]}..."
    return reference
'''),
    ex(r'''
class ListIterator:
    """Iterates over the list `data` in order. get_state() returns a JSON-serialisable snapshot;
    set_state(state) restores it (on this or on a fresh ListIterator(data))."""
    def __init__(self, data):
        # TODO
        raise NotImplementedError

    def __iter__(self):
        return self

    def __next__(self):
        # TODO
        raise NotImplementedError

    def get_state(self):
        # TODO
        raise NotImplementedError

    def set_state(self, state):
        # TODO
        raise NotImplementedError
''', r'''
class ListIterator:
    """Iterates over the list `data` in order. get_state() returns a JSON-serialisable snapshot;
    set_state(state) restores it (on this or on a fresh ListIterator(data))."""
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.pos >= len(self.data):
            raise StopIteration
        x = self.data[self.pos]
        self.pos += 1
        return x

    def get_state(self):
        return {"pos": self.pos}

    def set_state(self, state):
        self.pos = state["pos"]
'''),
    code(r'''
# tests
data = list("abcdefg")
assert list(ListIterator(data)) == data and list(ListIterator([])) == []
check_resumable(lambda: ListIterator(data), 7)
it = ListIterator(data); take(it, 2); s = it.get_state(); take(it, 3)
it.set_state(s); assert take(it, 2) == ["c", "d"]            # rewind on the same object
print("✅ ListIterator")
'''),
    md(r'''
### Many files, some empty

A dataset is usually sharded into files. Here a "file" is a list of records. The stream is the concatenation of
all files in order; empty files contribute nothing.

**State design.** $(i, j)$ = (index of the current file, offset inside it) is enough: the remaining stream is
`files[i][j:] + files[i+1] + ...`. Normalise it so that it always points at the next record to return (skip empty
files and exhausted files eagerly or lazily, but consistently).

⚠️ **Common pitfalls**
- Recursion to skip empty files (`return next(self)`): thousands of consecutive empty shards overflow the stack; use a loop.
- Storing the *count* of records consumed instead of $(i, j)$: correct, but resuming costs $O(\text{files})$ instead of $O(1)$, and breaks if files are lazily loaded.
- A state that points *past* an empty file in one code path and *at* it in another: harmless only if both resume identically; test resumption at every position.
'''),
    ex(r'''
class MultiFileIterator:
    """files: list of lists (each inner list is one file's records, possibly empty).
    Yields every record of files[0], then files[1], ... ; empty files are skipped.
    Resumable: get_state() -> JSON-serialisable snapshot, set_state(state)."""
    def __init__(self, files):
        # TODO
        raise NotImplementedError

    def __iter__(self):
        return self

    def __next__(self):
        # TODO
        raise NotImplementedError

    def get_state(self):
        # TODO
        raise NotImplementedError

    def set_state(self, state):
        # TODO
        raise NotImplementedError
''', r'''
class MultiFileIterator:
    """files: list of lists (each inner list is one file's records, possibly empty).
    Yields every record of files[0], then files[1], ... ; empty files are skipped.
    Resumable: get_state() -> JSON-serialisable snapshot, set_state(state)."""
    def __init__(self, files):
        self.files = files
        self.i, self.j = 0, 0

    def __iter__(self):
        return self

    def __next__(self):
        while self.i < len(self.files) and self.j >= len(self.files[self.i]):
            self.i, self.j = self.i + 1, 0          # loop, not recursion: many empty files are fine
        if self.i >= len(self.files):
            raise StopIteration
        x = self.files[self.i][self.j]
        self.j += 1
        return x

    def get_state(self):
        return [self.i, self.j]

    def set_state(self, state):
        self.i, self.j = state
'''),
    code(r'''
# tests
files = [[], [1, 2], [], [], [3], [4, 5, 6], []]
assert list(MultiFileIterator(files)) == [1, 2, 3, 4, 5, 6]
check_resumable(lambda: MultiFileIterator(files), 6)
assert list(MultiFileIterator([])) == [] and list(MultiFileIterator([[], []])) == []
many_empty = [[]] * 5000 + [["x"]] + [[]] * 5000
assert list(MultiFileIterator(many_empty)) == ["x"]               # no recursion-depth problems
rng = random.Random(0)
for trial in range(20):
    fs = [[(f, r) for r in range(rng.choice([0, 0, 1, 3]))] for f in range(rng.randint(0, 8))]
    flat = [x for f in fs for x in f]
    assert check_resumable(lambda: MultiFileIterator(fs), len(flat)) == flat
print("✅ MultiFileIterator")
'''),
    md(r'''
### Multi-epoch iteration with per-epoch shuffling

**Spec.** For epochs $e = 0, 1, \dots, E-1$, yield a permutation $\pi_e$ of the data. $\pi_e$ must be a deterministic
function of `(seed, e)` only, and different epochs should use different permutations.

**Why "a function of (seed, e)" and not "one RNG that keeps running".** With one running RNG, $\pi_3$ depends on how
many random numbers epochs 0–2 consumed, so resuming in epoch 3 requires the RNG state. With
`random.Random(f"{seed}:{e}").shuffle(...)`, the state is just `(e, position)`: on resume we regenerate $\pi_e$ in
$O(n)$ and jump to the position. (The same trick is what distributed samplers do with `set_epoch(e)`.)

**State:** `(epoch, position within the epoch)`. Complexity: $O(n)$ per epoch to build the permutation, $O(1)$ per item.
'''),
    ex(r'''
class EpochShuffleIterator:
    """Yields num_epochs passes over `data`; each pass is a permutation of data (every element exactly once).
    The permutation of epoch e must be a deterministic function of (seed, e) only (so the same seed gives the
    same stream, and different epochs generally give different orders).
    Resumable: get_state() -> JSON-serialisable snapshot, set_state(state)."""
    def __init__(self, data, seed, num_epochs):
        # TODO
        raise NotImplementedError

    def __iter__(self):
        return self

    def __next__(self):
        # TODO
        raise NotImplementedError

    def get_state(self):
        # TODO
        raise NotImplementedError

    def set_state(self, state):
        # TODO
        raise NotImplementedError
''', r'''
class EpochShuffleIterator:
    """Yields num_epochs passes over `data`; each pass is a permutation of data (every element exactly once).
    The permutation of epoch e must be a deterministic function of (seed, e) only (so the same seed gives the
    same stream, and different epochs generally give different orders).
    Resumable: get_state() -> JSON-serialisable snapshot, set_state(state)."""
    def __init__(self, data, seed, num_epochs):
        self.data, self.seed, self.num_epochs = data, seed, num_epochs
        self.epoch, self.pos = 0, 0
        self._perm_epoch, self._perm = None, None    # cache: derived from (seed, epoch), never part of the state

    def _order(self):
        if self._perm_epoch != self.epoch:
            perm = list(range(len(self.data)))
            random.Random(f"{self.seed}:{self.epoch}").shuffle(perm)
            self._perm_epoch, self._perm = self.epoch, perm
        return self._perm

    def __iter__(self):
        return self

    def __next__(self):
        while self.epoch < self.num_epochs and self.pos >= len(self.data):
            self.epoch, self.pos = self.epoch + 1, 0
        if self.epoch >= self.num_epochs:
            raise StopIteration
        x = self.data[self._order()[self.pos]]
        self.pos += 1
        return x

    def get_state(self):
        return {"epoch": self.epoch, "pos": self.pos}

    def set_state(self, state):
        self.epoch, self.pos = state["epoch"], state["pos"]
'''),
    code(r'''
# tests: properties, not a specific shuffle
data = list(range(20))
stream = check_resumable(lambda: EpochShuffleIterator(data, seed=7, num_epochs=3), 60)
assert len(stream) == 60 and len(list(EpochShuffleIterator(data, 7, 3))) == 60
epochs = [stream[i * 20:(i + 1) * 20] for i in range(3)]
assert all(sorted(e) == data for e in epochs), "each epoch must be a permutation"
assert epochs[0] != epochs[1] and epochs[1] != epochs[2], "epochs should be shuffled differently"
assert epochs[0] != data, "not shuffled"
assert list(EpochShuffleIterator(data, 7, 3)) == stream, "same seed must give the same stream"
assert list(EpochShuffleIterator(data, 8, 3)) != stream, "different seed should give a different stream"
assert list(EpochShuffleIterator([], 0, 5)) == [] and list(EpochShuffleIterator(data, 0, 0)) == []
# epoch 2 does not depend on how epochs 0-1 were consumed: resuming straight into epoch 2 works
check_resumable(lambda: EpochShuffleIterator(list("abcde"), seed=1, num_epochs=4), 20)
print("✅ EpochShuffleIterator")
'''),
    md(r'''
### Weighted mixture of datasets

Pre-training mixes sources (web, code, books, ...) with fixed sampling weights.

**Spec.** `datasets` is a list of non-empty lists, `weights` a list of positive numbers. The stream is infinite. At each
step, choose source $i$ with probability $w_i / \sum_j w_j$, independently of the past, and yield the next element of
source $i$; when a source is exhausted it restarts from its beginning (cycling). Randomness must be a deterministic
function of `seed`.

**State:** the step counter $t$ (or the RNG state) and the position $p_i$ in every source. With counter-based randomness
the choice at step $t$ is `random.Random(f"{seed}:{t}").random()` mapped through the cumulative weights, so the full
state is $(t, p_1, \dots, p_m)$: $O(m)$ integers.

**What the tests check** (any correct implementation passes): resumption at every point; within each source, elements
appear in that source's order, cyclically; empirical frequencies are close to the weights; same seed ⇒ same stream.
'''),
    ex(r'''
class MixtureIterator:
    """Infinite stream. At each step pick source i with probability weights[i] / sum(weights) (independently of
    the past; randomness a deterministic function of `seed`), and yield the next element of datasets[i];
    an exhausted source restarts from its first element. datasets: list of non-empty lists.
    Resumable: get_state() -> JSON-serialisable snapshot, set_state(state)."""
    def __init__(self, datasets, weights, seed):
        # TODO
        raise NotImplementedError

    def __iter__(self):
        return self

    def __next__(self):
        # TODO
        raise NotImplementedError

    def get_state(self):
        # TODO
        raise NotImplementedError

    def set_state(self, state):
        # TODO
        raise NotImplementedError
''', r'''
class MixtureIterator:
    """Infinite stream. At each step pick source i with probability weights[i] / sum(weights) (independently of
    the past; randomness a deterministic function of `seed`), and yield the next element of datasets[i];
    an exhausted source restarts from its first element. datasets: list of non-empty lists.
    Resumable: get_state() -> JSON-serialisable snapshot, set_state(state)."""
    def __init__(self, datasets, weights, seed):
        self.datasets, self.seed = datasets, seed
        total = float(sum(weights))
        self.cum, acc = [], 0.0
        for w in weights:
            acc += w / total
            self.cum.append(acc)
        self.step = 0
        self.pos = [0] * len(datasets)

    def __iter__(self):
        return self

    def __next__(self):
        u = random.Random(f"{self.seed}:{self.step}").random()      # counter-based: depends only on (seed, step)
        i = next((k for k, c in enumerate(self.cum) if u < c), len(self.cum) - 1)
        ds = self.datasets[i]
        x = ds[self.pos[i] % len(ds)]
        self.pos[i] += 1
        self.step += 1
        return x

    def get_state(self):
        return {"step": self.step, "pos": list(self.pos)}

    def set_state(self, state):
        self.step, self.pos = state["step"], list(state["pos"])
'''),
    code(r'''
# tests
srcs = [[("web", i) for i in range(7)], [("code", i) for i in range(3)], [("book", i) for i in range(5)]]
make = lambda: MixtureIterator(srcs, [5, 3, 2], seed=11)
stream = check_resumable(make, 300, checkpoints=list(range(0, 41)) + [77, 150, 299, 300])
# per-source order is preserved, cyclically
for name, src in zip(["web", "code", "book"], srcs):
    sub = [x for x in stream if x[0] == name]
    assert sub == [src[k % len(src)] for k in range(len(sub))], name
# frequencies follow the weights
big = take(make(), 6000)
freq = Counter(x[0] for x in big)
for name, w in [("web", 0.5), ("code", 0.3), ("book", 0.2)]:
    assert abs(freq[name] / 6000 - w) < 0.03, (name, freq[name] / 6000)
assert take(make(), 50) == stream[:50], "same seed, same stream"
assert take(MixtureIterator(srcs, [5, 3, 2], seed=12), 50) != stream[:50]
one = take(MixtureIterator([[1, 2]], [1.0], seed=0), 5); assert one == [1, 2, 1, 2, 1]
print("✅ MixtureIterator")
'''),
    md(r'''
⚠️ **Common pitfalls (resumable iterators)**
- Returning a reference to internal mutable state from `get_state()` (the "snapshot" then keeps moving).
- Forgetting the RNG: resuming re-seeds and replays the epoch's first samples, so the model sees duplicates.
- Seeding each epoch with `seed + epoch`: seeds 1/epoch 2 and seeds 2/epoch 1 coincide; prefer a combined key such as a string `f"{seed}:{epoch}"` or `hash((seed, epoch))` with a fixed hash.
- Multi-worker loaders: each worker has its own position; the checkpoint must contain all of them (or the loader must be deterministic given the global step).

**Interviewer:** "Write an iterator over these files that we can checkpoint." → **Follow-up 1**: "Some files are empty." → **Follow-up 2**: "Shuffle each epoch, reproducibly." → **Follow-up 3**: "Mix three datasets 50/30/20 and resume exactly." → **Follow-up 4**: "Files are on remote storage and are loaded lazily: what changes?" (state stays $(i, j)$; prefetch the next file in a background thread; never put file contents in the state).
'''),

    # ------------------------------------------------------------------ 2. expressions
    md(r'''
## 2. Expression evaluation: tokenizer + recursive-descent parser

**Tokenizer.** Turns a string into a list of tokens, skipping whitespace:
- number: `\d+(\.\d*)?` or `\.\d+` (e.g. `12`, `3.5`, `.5`);
- cell reference: letters followed by digits, `[A-Za-z]+\d+` (e.g. `A1`, `BC12`);
- operator or parenthesis: one of `+ - * / ( )`;
- anything else → `ValueError` (report the position).

**Grammar** (EBNF; `{...}` = zero or more repetitions):
```
expr   := term   { ("+" | "-") term }
term   := factor { ("*" | "/") factor }
factor := ("+" | "-") factor  |  NUMBER  |  REF  |  "(" expr ")"
```
Why this grammar gives the right semantics:
1. **Precedence.** A `term` is a product of factors, and `expr` only adds/subtracts *whole terms*, so in `1+2*3` the
   `2*3` is grouped first: `*` and `/` bind tighter than `+` and `-`.
2. **Left associativity.** The loops `term { "-" term }` fold left to right: `8-3-2` = `(8-3)-2` = 3, and
   `8/4/2` = `(8/4)/2` = 1. (A right-recursive rule `expr := term "-" expr` would give `8-(3-2)` = 7: a classic bug.)
3. **Unary minus** is handled in `factor`, so it binds tighter than `*`: `-2*3` = `(-2)*3`, `2*-3` = `2*(-3)`, and it
   can repeat: `--4` = 4. This matches Python.
4. **Errors.** The input is valid iff `expr` consumes *all* tokens. Leftover tokens (`1 2`, `1)`) or a missing token
   (`1+`, `(1`, `()`) raise `ValueError`.

**Recursive descent**: one function per grammar rule; each consumes tokens from a shared position and returns a value.
Each token is examined a constant number of times, so evaluation is $O(n)$ for $n$ tokens; the recursion depth is the
parenthesis-nesting depth (plus repeated unary signs). The alternative is Dijkstra's **shunting-yard** algorithm (two
stacks: operators and operands), which is iterative and equally $O(n)$.

> 🗣️ **How to say it in the interview**: "I'll write the grammar first: expression is terms separated by plus or minus, term is factors separated by times or divide, and factor handles unary signs, numbers, references and parentheses. Precedence falls out of the nesting, left-associativity out of the loops, and the input is valid only if the top-level call consumes every token."
'''),
    ex(r'''
def tokenize(s):
    """Split expression string s into a list of token strings (see the rules above: numbers, cell references
    like "A1", and the single characters + - * / ( ) ), skipping whitespace.
    Raise ValueError on any other character. Example: tokenize(" 3.5*(A1 -2)") == ["3.5","*","(","A1","-","2",")"]"""
    # TODO
    raise NotImplementedError
''', r'''
_TOKEN_RE = re.compile(r"\s*(?:(\d+(?:\.\d*)?|\.\d+)|([A-Za-z]+\d+)|([-+*/()]))")

def tokenize(s):
    """Split expression string s into a list of token strings (see the rules above: numbers, cell references
    like "A1", and the single characters + - * / ( ) ), skipping whitespace.
    Raise ValueError on any other character. Example: tokenize(" 3.5*(A1 -2)") == ["3.5","*","(","A1","-","2",")"]"""
    tokens, pos = [], 0
    s = s.rstrip()
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m or m.end() == pos:
            raise ValueError(f"unexpected character {s[pos:pos+1]!r} at position {pos}")
        tokens.append(m.group(m.lastindex))
        pos = m.end()
    return tokens
'''),
    code(r'''
# tests
assert tokenize(" 3.5*(A1 -2)") == ["3.5", "*", "(", "A1", "-", "2", ")"]
assert tokenize("12+.5") == ["12", "+", ".5"]
assert tokenize("--AB12/ 7.") == ["-", "-", "AB12", "/", "7."]
assert tokenize("") == [] and tokenize("   ") == []
for bad in ["3 $ 4", "2^3", "a+1", "1,5", "x"]:
    try:
        tokenize(bad); raise AssertionError(f"tokenize({bad!r}) should raise ValueError")
    except ValueError:
        pass
print("✅ tokenize")
'''),
    ex(r'''
def evaluate(expr, lookup=None):
    """Evaluate an arithmetic expression string with the grammar above (+ - * / parentheses, unary +/-,
    left-associative binary operators, the usual precedence). Returns a float.
    Cell references (e.g. "A1") are resolved with lookup(name) -> number; if lookup is None, a reference is an error.
    Raise ValueError for malformed input (including empty input). Division by zero raises ZeroDivisionError."""
    # TODO
    raise NotImplementedError
''', r'''
def evaluate(expr, lookup=None):
    """Evaluate an arithmetic expression string with the grammar above (+ - * / parentheses, unary +/-,
    left-associative binary operators, the usual precedence). Returns a float.
    Cell references (e.g. "A1") are resolved with lookup(name) -> number; if lookup is None, a reference is an error.
    Raise ValueError for malformed input (including empty input). Division by zero raises ZeroDivisionError."""
    tokens = tokenize(expr)
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def advance():
        nonlocal pos
        tok = peek()
        if tok is None:
            raise ValueError("unexpected end of expression")
        pos += 1
        return tok

    def parse_expr():
        value = parse_term()
        while peek() in ("+", "-"):
            op = advance()
            rhs = parse_term()
            value = value + rhs if op == "+" else value - rhs
        return value

    def parse_term():
        value = parse_factor()
        while peek() in ("*", "/"):
            op = advance()
            rhs = parse_factor()
            value = value * rhs if op == "*" else value / rhs
        return value

    def parse_factor():
        tok = advance()
        if tok == "-":
            return -parse_factor()
        if tok == "+":
            return parse_factor()
        if tok == "(":
            value = parse_expr()
            if advance() != ")":
                raise ValueError("expected ')'")
            return value
        if tok[0].isdigit() or tok[0] == ".":
            return float(tok)
        if tok[0].isalpha():
            if lookup is None:
                raise ValueError(f"reference {tok} without a lookup")
            return float(lookup(tok.upper()))
        raise ValueError(f"unexpected token {tok!r}")

    value = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"unexpected token {tokens[pos]!r} at index {pos}")
    return value
'''),
    code(r'''
# tests: hand-made cases + random expressions compared with Python's own evaluator
cases = {"1+2*3": 7, "(1+2)*3": 9, "8-3-2": 3, "8/4/2": 1, "-2*3": -6, "2*-3": -6, "--4": 4, "-(2+3)*2": -10,
         "+5": 5, "1.5*4": 6, ".5+.25": 0.75, "2*(3+(4-1))/3": 4, " 7 ": 7}
for e, v in cases.items():
    assert is_close(evaluate(e), v), (e, evaluate(e), v)
assert is_close(evaluate("A1*2+b2", lambda n: {"A1": 3, "B2": 4}[n]), 10)

for bad in ["", "1+", "(1", "1)", "1 2", "*3", "1+*2", "()", "3 $ 4", "A1", "(1+2))", "2(3)"]:
    try:
        evaluate(bad); raise AssertionError(f"evaluate({bad!r}) should raise ValueError")
    except ValueError:
        pass
try:
    evaluate("1/(2-2)"); raise AssertionError("expected ZeroDivisionError")
except ZeroDivisionError:
    pass

def random_expr(rng, depth=0):
    r = rng.random()
    if depth > 3 or r < 0.3:
        return rng.choice(["1", "2", "3", "7", "0.5", "10", "4.25"])
    if r < 0.45:
        return "-" + random_expr(rng, depth + 1)
    if r < 0.6:
        return "(" + random_expr(rng, depth + 1) + ")"
    op = rng.choice(["+", "-", "*", "/"])
    sp = rng.choice(["", " "])
    return random_expr(rng, depth + 1) + sp + op + sp + random_expr(rng, depth + 1)

rng = random.Random(0)
for _ in range(400):
    e = random_expr(rng)
    try:
        want = float(eval(e))
    except ZeroDivisionError:
        try:
            evaluate(e); raise AssertionError(f"{e}: expected ZeroDivisionError")
        except ZeroDivisionError:
            continue
    assert is_close(evaluate(e), want, rtol=1e-9, atol=1e-9), (e, evaluate(e), want)
print("✅ evaluate")
'''),
    md(r'''
⚠️ **Common pitfalls (parsing)**
- Right recursion for binary operators (`expr := term "-" expr`) → wrong associativity: `8-3-2` evaluates to 7.
- Treating every `-` as binary: `2*-3` and a leading `-` then fail.
- Not checking that all tokens were consumed: `1 2` silently evaluates to 1.
- Using Python's `eval` in the interview: unsafe on untrusted input and not what is being assessed.
- Tokenising `3-2` as `3` and `-2` (a "negative number" token) breaks `3-2`; leave signs to the parser.
'''),

    # ------------------------------------------------------------------ 3. spreadsheet
    md(r'''
## 3. Spreadsheet engine: dependency graph, topological recomputation, cycle detection

**Spec.**
- Cells are named like `A1`. `set(cell, value)`: `value` is a number, or a formula string starting with `=`
  (e.g. `"=A1+B2*3"`, grammar of Section 2). `get(cell)` returns the cell's current numeric value; a cell that was never set
  is 0. A formula whose evaluation divides by zero has value `nan`.
- After every `set`, all values are up to date (eager recomputation).
- If the new formula is malformed (`ValueError`) or would create a **cycle** (`CycleError`, a `ValueError`), `set`
  raises and the sheet is left **exactly as before**.

**Graph.** Draw an edge $u \to v$ when the formula of $v$ references $u$ ("$v$ depends on $u$"). Keep both directions:
`refs[v]` (what $v$ reads) and `dependents[u]` (who reads $u$).

**Cycle detection when setting $c$ with references $R$.** Assume the current graph is acyclic (an invariant we maintain).
The new edges are $r \to c$ for $r \in R$. A new cycle must use a new edge $r \to c$, so it exists **iff $r$ is reachable
from $c$** in the current graph for some $r \in R$ (follow `dependents` from $c$), including the self-reference $r = c$.
One DFS/BFS from $c$: $O(V + E)$ worst case, usually only the cells downstream of $c$.

**Recomputation in topological order.** Let $A$ = $\{c\}$ ∪ (all cells reachable from $c$ via `dependents`).
1. *Only cells in $A$ can change*: a cell outside $A$ has no path from $c$, so nothing it reads (transitively) changed.
2. *Order matters*: in a **topological order** of the subgraph on $A$ (every cell after all cells it reads), when we
   recompute $v$, each cell it reads is either outside $A$ (unchanged, hence correct) or in $A$ and earlier (already
   recomputed). By induction along the order every cell in $A$ gets its correct value, each evaluated **once**.
3. A plain BFS order is *not* enough. Example: `B1 = A1`, `C1 = B1`, `D1 = A1 + C1`. BFS from `A1` visits `B1, D1, C1`,
   so `D1` is computed with the old `C1`. The topological order `B1, C1, D1` is correct.

**Kahn's algorithm** on $A$: count, for each $v \in A$, its in-degree = number of its references inside $A$; start with
in-degree-0 cells (just $c$); pop one, append to the order, decrement the in-degree of its dependents, push those that
reach 0. Cost $O(|A| + E_A)$ plus the formula evaluations.

**Complexity per `set`**: tokenizing/parsing $O(|\text{formula}|)$, cycle check $O(|A| + E_A)$, recomputation
$O(|A| + E_A)$ graph work + $\sum_{v\in A} O(|\text{formula}_v|)$. `get` is $O(1)$.

> 🗣️ **How to say it in the interview**: "I keep a dependents map. Setting a cell can only affect its transitive dependents, so I collect that set, topologically sort it with Kahn's algorithm, and evaluate each cell once in that order, so every cell sees fresh inputs. Before committing, I check that none of the new references is reachable from the cell itself; that is exactly the condition for the new edges to close a cycle."
'''),
    ex(r'''
def cell_refs(expr):
    """Set of cell names (upper-case) referenced by the expression string expr (without the leading "=").
    Example: cell_refs("A1 + b2*A1") == {"A1", "B2"}. Raise ValueError on characters tokenize rejects."""
    # TODO
    raise NotImplementedError
''', r'''
def cell_refs(expr):
    """Set of cell names (upper-case) referenced by the expression string expr (without the leading "=").
    Example: cell_refs("A1 + b2*A1") == {"A1", "B2"}. Raise ValueError on characters tokenize rejects."""
    return {tok.upper() for tok in tokenize(expr) if tok[0].isalpha()}
'''),
    code(r'''
# tests
assert cell_refs("A1 + b2*A1") == {"A1", "B2"}
assert cell_refs("1+2") == set() and cell_refs("(AA10)") == {"AA10"}
try:
    cell_refs("A1 # 2"); raise AssertionError("should raise ValueError")
except ValueError:
    pass
print("✅ cell_refs")
'''),
    ex(r'''
class Spreadsheet:
    """set(cell, value): value is a number or a formula string "=<expr>" (grammar of Section 2, cell references
    like "A1"). get(cell) -> float: current value (0.0 for a cell never set; nan if its formula divides by zero).
    Values are always up to date after set(). Dependents are recomputed in topological order, each once.
    set() raises ValueError for a malformed formula and CycleError (a ValueError) if the formula would create a
    dependency cycle (including a self-reference); in both cases the sheet is left unchanged."""
    def __init__(self):
        # TODO
        raise NotImplementedError

    def set(self, cell, value):
        # TODO
        raise NotImplementedError

    def get(self, cell):
        # TODO
        raise NotImplementedError
''', r'''
class Spreadsheet:
    """set(cell, value): value is a number or a formula string "=<expr>" (grammar of Section 2, cell references
    like "A1"). get(cell) -> float: current value (0.0 for a cell never set; nan if its formula divides by zero).
    Values are always up to date after set(). Dependents are recomputed in topological order, each once.
    set() raises ValueError for a malformed formula and CycleError (a ValueError) if the formula would create a
    dependency cycle (including a self-reference); in both cases the sheet is left unchanged."""
    def __init__(self):
        self.formulas = {}                     # cell -> expression string (formula cells only)
        self.values = {}                       # cell -> float
        self.refs = defaultdict(set)           # cell -> cells it reads
        self.dependents = defaultdict(set)     # cell -> cells that read it

    def _downstream(self, cell):
        """cell plus everything reachable from it via `dependents` (iterative DFS)."""
        seen, stack = {cell}, [cell]
        while stack:
            for d in self.dependents[stack.pop()]:
                if d not in seen:
                    seen.add(d)
                    stack.append(d)
        return seen

    def _compute(self, cell):
        if cell not in self.formulas:
            return
        try:
            self.values[cell] = evaluate(self.formulas[cell], lambda name: self.values.get(name, 0.0))
        except ZeroDivisionError:
            self.values[cell] = float("nan")

    def set(self, cell, value):
        cell = cell.upper()
        if isinstance(value, str):
            if not value.startswith("="):
                raise ValueError("formulas must start with '='")
            expr = value[1:]
            new_refs = cell_refs(expr)
            try:
                evaluate(expr, lambda name: 1.0)          # syntax check only
            except ZeroDivisionError:
                pass
        else:
            expr, new_refs = None, set()
        # cycle check: a new edge r -> cell closes a cycle iff r is reachable from cell (graph is acyclic now)
        if new_refs & self._downstream(cell):
            raise CycleError(f"setting {cell} would create a dependency cycle")
        # commit: update the graph
        for r in self.refs[cell]:
            self.dependents[r].discard(cell)
        self.refs[cell] = set(new_refs)
        for r in new_refs:
            self.dependents[r].add(cell)
        if expr is None:
            self.formulas.pop(cell, None)
            self.values[cell] = float(value)
        else:
            self.formulas[cell] = expr
        # recompute cell and its transitive dependents in topological order (Kahn on the affected subgraph)
        affected = self._downstream(cell)
        indeg = {v: len(self.refs[v] & affected) for v in affected}
        ready = deque(v for v in affected if indeg[v] == 0)
        while ready:
            v = ready.popleft()
            self._compute(v)
            for d in self.dependents[v]:
                indeg[d] -= 1
                if indeg[d] == 0:
                    ready.append(d)

    def get(self, cell):
        return self.values.get(cell.upper(), 0.0)
'''),
    code(r'''
# tests through the public interface only
s = Spreadsheet()
assert s.get("Z9") == 0
s.set("A1", 2); s.set("B1", "=A1*3"); s.set("C1", "=B1+A1")
assert (s.get("A1"), s.get("B1"), s.get("C1")) == (2, 6, 8)
s.set("A1", 5); assert (s.get("B1"), s.get("C1")) == (15, 20)            # propagation
s.set("E1", "=D1+1"); assert s.get("E1") == 1                              # unset cell reads as 0
s.set("D1", 41); assert s.get("E1") == 42                                  # ...and updates later

# diamond with unequal path lengths: requires topological (not BFS) order
d = Spreadsheet()
d.set("A1", 1); d.set("B1", "=A1"); d.set("C1", "=B1"); d.set("D1", "=A1+C1")
d.set("A1", 10); assert d.get("D1") == 20, d.get("D1")

# overwriting a formula removes its old dependencies
d.set("B1", 7); assert (d.get("C1"), d.get("D1")) == (7, 17)
d.set("A1", 100); assert (d.get("B1"), d.get("C1"), d.get("D1")) == (7, 7, 107)

# cycles are rejected and leave the sheet unchanged
c = Spreadsheet()
c.set("A1", "=B1+1"); c.set("B1", 2)
for cell, formula in [("B1", "=A1"), ("A1", "=A1+1"), ("B1", "=C1"), ("B1", "=2*A1-1")]:
    if cell == "B1" and formula == "=C1":
        c.set("C1", "=A1")                     # C1 depends on A1, which depends on B1
    try:
        c.set(cell, formula); raise AssertionError(f"{cell}{formula}: cycle not detected")
    except CycleError:
        pass
    assert (c.get("A1"), c.get("B1")) == (3, 2), "sheet changed after a rejected set"
c.set("B1", 5); assert (c.get("A1"), c.get("C1")) == (6, 6)              # graph is still consistent
assert issubclass(CycleError, ValueError)

# malformed formulas are rejected, sheet unchanged
for bad in ["=1+", "=(A1", "=A1 $ 2", "A1+1"]:
    try:
        c.set("B1", bad); raise AssertionError(f"{bad!r} accepted")
    except ValueError:
        pass
    assert c.get("B1") == 5 and c.get("A1") == 6

# division by zero -> nan, recovers when the input changes
z = Spreadsheet(); z.set("B1", "=1/A1"); assert math.isnan(z.get("B1")); z.set("A1", 4); assert z.get("B1") == 0.25

# long chain + randomized comparison with a from-scratch evaluator
ch = Spreadsheet(); ch.set("A1", 0)
for i in range(2, 101):                     # moderate depth: recursive (lazy) designs stay under Python's recursion limit
    ch.set(f"A{i}", f"=A{i-1}+1")
ch.set("A1", 1000); assert ch.get("A100") == 1099

def recompute_all(formulas):
    vals, done = {}, set()
    def val(c):
        if c in vals: return vals[c]
        f = formulas.get(c, 0)
        vals[c] = float(f) if not isinstance(f, str) else evaluate(f[1:], val)
        return vals[c]
    return {c: val(c) for c in formulas}

rng = random.Random(3)
names = [f"{col}{row}" for col in "ABC" for row in range(1, 5)]
for trial in range(20):
    sheet, formulas = Spreadsheet(), {}
    for step in range(40):
        cell = rng.choice(names)
        if rng.random() < 0.4:
            value = rng.randint(-5, 5)
        else:
            a, b = rng.sample(names, 2)
            value = f"={a}{rng.choice('+-*')}{b}{rng.choice(['', '+1', '*2'])}"
        try:
            sheet.set(cell, value)
            formulas[cell] = value
        except CycleError:
            pass
        want = recompute_all(formulas)
        assert all(is_close(sheet.get(c), want.get(c, 0.0), rtol=1e-9) for c in names), (trial, step)
print("✅ Spreadsheet")
'''),
    md(r'''
⚠️ **Common pitfalls (spreadsheet)**
- Recomputing dependents in BFS/DFS discovery order instead of topological order (stale reads in diamonds).
- Mutating the graph *before* the cycle check, then failing to roll back: the sheet is corrupted after a rejected `set`.
- Forgetting to remove the old formula's edges when a cell is overwritten: phantom dependencies keep recomputing it.
- Recursive DFS over long chains: Python's recursion limit (~1000) is a real constraint; iterative DFS is safer.
- Re-evaluating the whole sheet on every update: correct but $O(\text{sheet})$ per edit.

**Interviewer:** "Implement `set` and `get` with formulas." → **Follow-up 1**: "Make updates propagate." → **Follow-up 2**: "Each cell should be recomputed at most once per update." (topological order) → **Follow-up 3**: "Detect cycles." → **Follow-up 4**: "Support `SUM(A1:A100)`." (a range adds 100 edges; compress with interval indexes, or make ranges lazy) → **Follow-up 5**: "Make `set` cheap and `get` lazy instead." (mark dependents dirty; compute on `get` with memoization).
'''),

    # ------------------------------------------------------------------ 4. paths
    md(r'''
## 4. Path resolution: `cd`

**Spec (no symlinks).** Paths use `/`. `current` is an absolute, normalised path (`"/"` or `"/a/b"`, no trailing slash).
`cd(current, path, home)` returns the new absolute normalised path:
1. **Starting point**: if `path` starts with `/`, start at the root; if `path` is `~` or starts with `~/`, start at `home`
   (and drop the `~`); otherwise start at `current`.
2. Split the rest on `/`. Empty components (from `//` or a trailing `/`) and `.` do nothing; `..` removes the last
   component, and `..` at the root stays at the root (as in POSIX); any other component is appended.
3. Join: `"/" + "/".join(components)`.
Examples: `cd("/a/b", "../c")` → `/a/c`; `cd("/a", "//x/./y/")` → `/x/y`; `cd("/", "..")` → `/`; `cd("/a", "~/d")` →
`/home/user/d`; `cd("/a", "")` → `/a`. Using a stack of components, it runs in $O(|\text{current}| + |\text{path}|)$.

**With symlinks** (`symlinks`: a dict from an absolute normalised path to a target path; a relative target is resolved
relative to the link's parent directory). We resolve **physically**, like `cd -P` or `realpath`: walk the components left
to right; after appending a component, if the path so far is a link, replace it by the *fully resolved* target, then
continue. So `..` after a link goes to the parent of the link's *target*.

**Loop detection.** A link can point (directly or through other links) back to a path that leads to itself
(`/a → /b`, `/b → /a`). Keep the set of links currently being expanded; meeting one of them again means a loop →
`ValueError`. (Operating systems instead cap the number of link expansions, e.g. 40, and fail with `ELOOP`; that is
also acceptable for the tests below, which never chain more than 10 links.)
'''),
    ex(r'''
def cd(current, path, home="/home/user"):
    """Return the absolute normalised path after `cd path` from `current` (absolute, normalised).
    Rules: leading "/" -> from root; "~" or "~/..." -> from home; else relative to current.
    Empty components and "." are ignored, ".." goes to the parent ("/.." is "/"). No trailing slash except "/"."""
    # TODO
    raise NotImplementedError
''', r'''
def cd(current, path, home="/home/user"):
    """Return the absolute normalised path after `cd path` from `current` (absolute, normalised).
    Rules: leading "/" -> from root; "~" or "~/..." -> from home; else relative to current.
    Empty components and "." are ignored, ".." goes to the parent ("/.." is "/"). No trailing slash except "/"."""
    if path.startswith("/"):
        base = ""
    elif path == "~" or path.startswith("~/"):
        base, path = home, path[1:]
    else:
        base = current
    stack = [p for p in base.split("/") if p]
    for part in path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if stack:
                stack.pop()
        else:
            stack.append(part)
    return "/" + "/".join(stack)
'''),
    code(r'''
# tests
cases = [("/a/b", "../c", "/a/c"), ("/a", "//x/./y/", "/x/y"), ("/", "..", "/"), ("/a", "~/d", "/home/user/d"),
         ("/a", "~", "/home/user"), ("/a", "", "/a"), ("/a/b/c", "../../..", "/"), ("/a/b", "../../../../x", "/x"),
         ("/", "a/b/./../c", "/a/c"), ("/a", "./", "/a"), ("/a", "~x", "/a/~x"), ("/a", "/", "/"),
         ("/a", "b//c///d", "/a/b/c/d"), ("/x", "~/../root", "/home/root")]
for cur, p, want in cases:
    assert cd(cur, p) == want, (cur, p, cd(cur, p), want)
assert cd("/a", "~/z", home="/h") == "/h/z"
print("✅ cd")
'''),
    ex(r'''
def cd_with_symlinks(current, path, symlinks, home="/home/user"):
    """Like cd, but resolves symlinks physically. symlinks: {absolute normalised link path: target}, where
    target is absolute, or relative to the link's parent directory (it may contain "." and ".."; no "~").
    Walk the components left to right; whenever the path built so far is a link, replace it with its fully
    resolved target before continuing (so ".." after a link applies to the target). `current` and `home`
    contain no links. Raise ValueError if resolution loops forever."""
    # TODO
    raise NotImplementedError
''', r'''
def cd_with_symlinks(current, path, symlinks, home="/home/user"):
    """Like cd, but resolves symlinks physically. symlinks: {absolute normalised link path: target}, where
    target is absolute, or relative to the link's parent directory (it may contain "." and ".."; no "~").
    Walk the components left to right; whenever the path built so far is a link, replace it with its fully
    resolved target before continuing (so ".." after a link applies to the target). `current` and `home`
    contain no links. Raise ValueError if resolution loops forever."""
    def walk(base_parts, rel, active):
        stack = list(base_parts)
        for part in rel.split("/"):
            if part in ("", "."):
                continue
            if part == "..":
                if stack:
                    stack.pop()
                continue
            stack.append(part)
            p = "/" + "/".join(stack)
            if p in symlinks:
                if p in active:
                    raise ValueError(f"symlink loop at {p}")
                target = symlinks[p]
                parent = [] if target.startswith("/") else stack[:-1]
                stack = walk(parent, target, active | {p})
        return stack

    if path.startswith("/"):
        base = []
    elif path == "~" or path.startswith("~/"):
        base, path = [q for q in home.split("/") if q], path[1:]
    else:
        base = [q for q in current.split("/") if q]
    return "/" + "/".join(walk(base, path, frozenset()))
'''),
    code(r'''
# tests
links = {"/a": "/b",                 # absolute target
         "/b/c": "d",                # relative to /b -> /b/d
         "/x/up": "../y",            # relative with .. -> /y
         "/p": "/q", "/q": "/r/s",   # chain
         "/loop1": "/loop2", "/loop2": "/loop1",
         "/self": "self/inner"}      # resolves through itself -> loop
assert cd_with_symlinks("/", "a", links) == "/b"
assert cd_with_symlinks("/", "a/c", links) == "/b/d"               # link inside a link's target
assert cd_with_symlinks("/", "a/c/..", links) == "/b"               # physical: parent of /b/d
assert cd_with_symlinks("/x", "up/z", links) == "/y/z"
assert cd_with_symlinks("/", "p/t", links) == "/r/s/t"
assert cd_with_symlinks("/", "p/..", links) == "/r"
assert cd_with_symlinks("/a", "..", links) == "/"                    # current itself is physical (no links)
assert cd_with_symlinks("/m", "../n/./o", {}) == "/n/o"              # no links: same as cd
assert cd_with_symlinks("/", "~/k", {"/home/user/k": "/kk"}) == "/kk"
for bad in ["loop1", "/loop2/x", "self"]:
    try:
        cd_with_symlinks("/", bad, links); raise AssertionError(f"{bad}: loop not detected")
    except ValueError:
        pass
chain = {f"/l{i}": f"/l{i+1}" for i in range(10)}
assert cd_with_symlinks("/", "l0/f", chain) == "/l10/f"
rng = random.Random(0)
for _ in range(200):                                                  # without links it must agree with cd
    p = "/".join(rng.choice(["a", "b", "..", ".", ""]) for _ in range(rng.randint(0, 6)))
    assert cd_with_symlinks("/u/v", p, {}) == cd("/u/v", p), p
print("✅ cd_with_symlinks")
'''),

    # ------------------------------------------------------------------ 5. profiler samples
    md(r'''
## 5. Profiler samples → trace events

A **sampling profiler** records, every few milliseconds, the current call stack: a list of frames from the outermost
function to the innermost, e.g. `["main", "train", "forward"]`. Trace viewers want **events** instead: "`forward` started
at $t_1$", "`forward` ended at $t_2$".

**Model and spec.** Input: samples $(t_k, S_k)$ with strictly increasing $t_k$. Two consecutive samples are assumed to
show the *same call* at depth $i$ iff their stacks agree on positions $0..i$ (the whole prefix, not just the name at
$i$). Hence, between samples $S_{k-1}$ and $S_k$, with $p$ = length of their longest common prefix:
1. frames of $S_{k-1}$ at depths $\ge p$ ended: emit `("end", t_k, name)` from the **innermost outwards** (a callee
   ends before its caller);
2. frames of $S_k$ at depths $\ge p$ started: emit `("start", t_k, name)` from the **outermost inwards**;
3. ends are emitted before starts at the same timestamp; identical consecutive stacks produce no events;
4. after the last sample, every open frame ends at the last timestamp (innermost first).

**Recursion** works automatically because frames are matched by position: `[f, g, f]` → `[f, g]` ends only the inner `f`.
**Limitation (say it in the interview):** a call that starts and ends between two samples is invisible, and a function
that returns and is called again between samples looks like one long call. The events are an *estimate* at sampling
resolution.

*Worked example*: samples `(0,[a]) (1,[a,b]) (2,[a,b]) (3,[a,c]) (4,[])` give
`start a@0, start b@1, end b@3, start c@3, end c@4, end a@4`. The output is a well-nested sequence (every end matches the
most recent unmatched start), and it has $O(\sum_k |S_k|)$ length and cost.
'''),
    ex(r'''
def samples_to_events(samples):
    """samples: list of (timestamp, stack) with strictly increasing timestamps; stack = list of function names,
    outermost first. Returns a list of events (kind, timestamp, name), kind in {"start", "end"}, following the
    rules above: compare each stack with the previous one by longest common prefix; at that timestamp emit "end"
    for the previous stack's frames beyond the prefix (innermost first), then "start" for the new stack's frames
    beyond the prefix (outermost first); after the last sample end all open frames (innermost first) at the
    last timestamp. Empty input -> []."""
    # TODO
    raise NotImplementedError
''', r'''
def samples_to_events(samples):
    """samples: list of (timestamp, stack) with strictly increasing timestamps; stack = list of function names,
    outermost first. Returns a list of events (kind, timestamp, name), kind in {"start", "end"}, following the
    rules above: compare each stack with the previous one by longest common prefix; at that timestamp emit "end"
    for the previous stack's frames beyond the prefix (innermost first), then "start" for the new stack's frames
    beyond the prefix (outermost first); after the last sample end all open frames (innermost first) at the
    last timestamp. Empty input -> []."""
    events, prev = [], []
    for ts, stack in samples:
        p = 0
        while p < min(len(prev), len(stack)) and prev[p] == stack[p]:
            p += 1
        for name in reversed(prev[p:]):
            events.append(("end", ts, name))
        for name in stack[p:]:
            events.append(("start", ts, name))
        prev = list(stack)
    if samples:
        last = samples[-1][0]
        for name in reversed(prev):
            events.append(("end", last, name))
    return events
'''),
    code(r'''
# tests on hand-made examples
ev = lambda s: [tuple(e) for e in samples_to_events(s)]
assert ev([]) == []
assert ev([(0, ["a"]), (1, ["a", "b"]), (2, ["a", "b"]), (3, ["a", "c"]), (4, [])]) == [
    ("start", 0, "a"), ("start", 1, "b"), ("end", 3, "b"), ("start", 3, "c"), ("end", 4, "c"), ("end", 4, "a")]
# recursion: frames are matched by position
assert ev([(0, ["f"]), (1, ["f", "g", "f"]), (2, ["f", "g"]), (3, ["f", "g", "f"])]) == [
    ("start", 0, "f"), ("start", 1, "g"), ("start", 1, "f"), ("end", 2, "f"), ("start", 3, "f"),
    ("end", 3, "f"), ("end", 3, "g"), ("end", 3, "f")]
# same name at the same depth but a different caller is a different call
assert ev([(0, ["a", "x"]), (5, ["b", "x"])]) == [
    ("start", 0, "a"), ("start", 0, "x"), ("end", 5, "x"), ("end", 5, "a"), ("start", 5, "b"), ("start", 5, "x"),
    ("end", 5, "x"), ("end", 5, "b")]
# identical stacks -> no events in between; single sample -> zero-length frames
assert ev([(0, ["m"]), (1, ["m"]), (2, ["m"])]) == [("start", 0, "m"), ("end", 2, "m")]
assert ev([(7, ["a", "b"])]) == [("start", 7, "a"), ("start", 7, "b"), ("end", 7, "b"), ("end", 7, "a")]

# property: events are well nested and starts/ends balance, on random stacks
rng = random.Random(0)
for _ in range(100):
    samples, stack = [], []
    for t in range(rng.randint(1, 15)):
        stack = stack[: rng.randint(0, len(stack))] + [rng.choice("abc") for _ in range(rng.randint(0, 3))]
        samples.append((t, list(stack)))
    open_frames = []
    for kind, t, name in samples_to_events(samples):
        if kind == "start":
            open_frames.append(name)
        else:
            assert open_frames and open_frames.pop() == name, "events are not well nested"
    assert open_frames == []
print("✅ samples_to_events")
'''),
    md(r'''
### Follow-up: inclusive time per function

**Inclusive time** of function $f$ = total time during which at least one call of $f$ is on the stack. With recursion,
nested calls of the same function must not be double-counted: count only the **outermost** active call. Keep, per name,
the number of currently open frames and the start time of the outermost one; add `end - start` when the count returns
to 0. Single pass, $O(\#\text{events})$.
'''),
    ex(r'''
def inclusive_time(events):
    """events: well-nested list of (kind, timestamp, name) as produced by samples_to_events.
    Returns {name: total time during which at least one frame of `name` is open} for every name that occurs.
    Nested (recursive) frames of the same name are not double-counted."""
    # TODO
    raise NotImplementedError
''', r'''
def inclusive_time(events):
    """events: well-nested list of (kind, timestamp, name) as produced by samples_to_events.
    Returns {name: total time during which at least one frame of `name` is open} for every name that occurs.
    Nested (recursive) frames of the same name are not double-counted."""
    depth, began, total = Counter(), {}, defaultdict(float)
    for kind, t, name in events:
        total[name] += 0.0
        if kind == "start":
            if depth[name] == 0:
                began[name] = t
            depth[name] += 1
        else:
            depth[name] -= 1
            if depth[name] == 0:
                total[name] += t - began[name]
    return dict(total)
'''),
    code(r'''
# tests
e1 = samples_to_events([(0, ["a"]), (1, ["a", "b"]), (2, ["a", "b"]), (3, ["a", "c"]), (4, [])])
assert_close(inclusive_time(e1), {"a": 4.0, "b": 2.0, "c": 1.0})
e2 = samples_to_events([(0, ["f"]), (2, ["f", "g", "f"]), (5, ["f", "g"]), (6, ["h"])])
assert_close(inclusive_time(e2), {"f": 6.0, "g": 4.0, "h": 0.0})         # recursive f counted once
assert inclusive_time([]) == {}
print("✅ inclusive_time")
'''),

    # ------------------------------------------------------------------ 6. scheduling
    md(r'''
## 6. Job scheduling: topological order with priorities, cycles, critical path

**Definitions.** Jobs are vertices; a dependency `(a, b)` is an edge $a \to b$ meaning "$a$ must finish before $b$ starts".
A **topological order** lists every job after all its prerequisites; one exists iff the graph is a DAG (has no
directed cycle).

**Kahn's algorithm.** In-degree of $v$ = number of unfinished prerequisites. Repeatedly remove a job with in-degree 0
("ready"), append it, and decrement the in-degree of its successors.
1. *Validity:* a job is output only when all its prerequisites have been output (its in-degree reached 0).
2. *Completeness on a DAG:* if jobs remain, some remaining job has in-degree 0; otherwise every remaining job has a
   remaining predecessor, and walking predecessors backwards from any of them must eventually repeat a job (finitely
   many), which is a cycle.
3. *Cycle detection:* conversely, no job on a cycle can ever reach in-degree 0 (its predecessor on the cycle is never
   output first). So **the output has fewer than $n$ jobs iff there is a cycle**; raise `CycleError`.
4. *Priorities:* among the ready jobs we may pick any; using a min-heap keyed by `(priority, name)` picks the most
   urgent one deterministically. Cost $O((V + E)\log V)$ with the heap, $O(V+E)$ with a plain queue.

The alternative cycle detector is **DFS with three colours**: white (unvisited), grey (on the current DFS path),
black (finished). An edge to a grey vertex closes a cycle (it points back into the current path); if a DFS finishes
without seeing one, reversing the black-finishing order is a topological order. Same $O(V+E)$.

**Earliest finish times** (unlimited workers, durations $d_v$): $\text{EF}(v) = d_v + \max_{u \to v} \text{EF}(u)$
(max over the empty set = 0). Computed in topological order, every $\text{EF}(u)$ is known when $v$ is processed.
The **makespan** is $\max_v \text{EF}(v)$.

**Critical path.** The **latest finish** $\text{LF}(v)$ is the latest time $v$ may finish without delaying the makespan
$M$: $\text{LF}(v) = M$ if $v$ has no successors, else $\min_{v \to w} (\text{LF}(w) - d_w)$, computed in reverse
topological order. **Slack** $= \text{LF}(v) - \text{EF}(v) \ge 0$. A job is **critical** iff its slack is 0, equivalently
iff it lies on a longest path, equivalently (for integer durations) iff lengthening it by 1 increases the makespan.
Critical jobs are where speed-ups pay off; non-critical jobs can slip by their slack for free.

*Worked example:* `A(3) → C(2)`, `B(1) → C`, `C → D(4)`. EF: A=3, B=1, C=5, D=9; M = 9. LF: D=9, C=5, A=3, B=3.
Slack: B has 2, all others 0, so the critical jobs are {A, C, D}.

> 🗣️ **How to say it in the interview**: "Kahn's algorithm gives me the order and the cycle check for free: if I output fewer jobs than exist, the leftovers all have an unfinished prerequisite among themselves, which means a cycle. A heap over the ready set gives priority order. For timing, a forward pass in topological order gives earliest finish times, a backward pass gives latest finish times, and zero slack marks the critical path."
'''),
    ex(r'''
def schedule_order(priorities, deps):
    """priorities: {job: int}, smaller = more urgent. deps: list of (before, after) pairs (both jobs appear in
    priorities; duplicates allowed). Return a list of all jobs in a valid topological order where, at each step,
    among the jobs whose prerequisites are all done, the one with the smallest (priority, job name) comes next.
    Raise CycleError if the dependencies contain a cycle."""
    # TODO
    raise NotImplementedError
''', r'''
def schedule_order(priorities, deps):
    """priorities: {job: int}, smaller = more urgent. deps: list of (before, after) pairs (both jobs appear in
    priorities; duplicates allowed). Return a list of all jobs in a valid topological order where, at each step,
    among the jobs whose prerequisites are all done, the one with the smallest (priority, job name) comes next.
    Raise CycleError if the dependencies contain a cycle."""
    succ = defaultdict(set)
    indeg = {j: 0 for j in priorities}
    for a, b in set(deps):
        succ[a].add(b)
        indeg[b] += 1
    heap = [(priorities[j], j) for j in priorities if indeg[j] == 0]
    heapq.heapify(heap)
    order = []
    while heap:
        _, j = heapq.heappop(heap)
        order.append(j)
        for k in succ[j]:
            indeg[k] -= 1
            if indeg[k] == 0:
                heapq.heappush(heap, (priorities[k], k))
    if len(order) != len(priorities):
        raise CycleError("dependency cycle among: " + ", ".join(sorted(j for j in priorities if indeg[j] > 0)))
    return order
'''),
    code(r'''
# tests: hand-made + randomized comparison with an O(n^2) reference that follows the spec literally
pr = {"load": 2, "tokenize": 1, "train": 0, "eval": 1, "report": 5, "lint": 3}
deps = [("load", "tokenize"), ("tokenize", "train"), ("train", "eval"), ("eval", "report"), ("load", "eval")]
assert schedule_order(pr, deps) == ["load", "tokenize", "train", "eval", "lint", "report"]
assert schedule_order({"b": 1, "a": 1, "c": 0}, []) == ["c", "a", "b"]      # tie on priority -> name
assert schedule_order({}, []) == []

def reference_order(pr, deps):
    done, order = set(), []
    while len(order) < len(pr):
        ready = [j for j in pr if j not in done and all(a in done for a, b in deps if b == j)]
        if not ready:
            raise CycleError
        j = min(ready, key=lambda j: (pr[j], j))
        done.add(j); order.append(j)
    return order

rng = random.Random(0)
for trial in range(60):
    n = rng.randint(1, 12)
    jobs = [f"j{i}" for i in range(n)]
    pr = {j: rng.randint(0, 3) for j in jobs}
    deps = [(jobs[i], jobs[k]) for i in range(n) for k in range(i + 1, n) if rng.random() < 0.2]
    rng.shuffle(deps)
    assert schedule_order(pr, deps) == reference_order(pr, deps), trial
for cyc in [[("a", "b"), ("b", "a")], [("a", "a")], [("a", "b"), ("b", "c"), ("c", "a"), ("x", "a")]]:
    jobs = {j for e in cyc for j in e}
    try:
        schedule_order({j: 0 for j in jobs}, cyc); raise AssertionError(f"cycle not detected: {cyc}")
    except CycleError:
        pass
print("✅ schedule_order")
'''),
    ex(r'''
def earliest_finish(durations, deps):
    """durations: {job: non-negative number}; deps: list of (before, after). Unlimited parallel workers; a job
    starts as soon as all its prerequisites have finished (at time 0 if it has none).
    Returns {job: earliest finish time}. Raise CycleError on a cycle."""
    # TODO
    raise NotImplementedError
''', r'''
def earliest_finish(durations, deps):
    """durations: {job: non-negative number}; deps: list of (before, after). Unlimited parallel workers; a job
    starts as soon as all its prerequisites have finished (at time 0 if it has none).
    Returns {job: earliest finish time}. Raise CycleError on a cycle."""
    order = schedule_order({j: 0 for j in durations}, deps)        # any topological order works
    preds = defaultdict(set)
    for a, b in deps:
        preds[b].add(a)
    ef = {}
    for j in order:
        ef[j] = durations[j] + max((ef[p] for p in preds[j]), default=0)
    return ef
'''),
    code(r'''
# tests
dur = {"A": 3, "B": 1, "C": 2, "D": 4}
dps = [("A", "C"), ("B", "C"), ("C", "D")]
assert_close(earliest_finish(dur, dps), {"A": 3, "B": 1, "C": 5, "D": 9})
assert_close(earliest_finish({"x": 2.5}, []), {"x": 2.5})

def longest_path_reference(durations, deps):
    preds = defaultdict(list)
    for a, b in deps: preds[b].append(a)
    memo = {}
    def ef(j):
        if j not in memo:
            memo[j] = durations[j] + max([ef(p) for p in preds[j]], default=0)
        return memo[j]
    return {j: ef(j) for j in durations}

rng = random.Random(1)
random_dags = []
for trial in range(40):
    n = rng.randint(1, 10)
    jobs = [f"t{i}" for i in range(n)]
    durations = {j: rng.randint(0, 6) for j in jobs}
    deps = [(jobs[i], jobs[k]) for i in range(n) for k in range(i + 1, n) if rng.random() < 0.3]
    random_dags.append((durations, deps))
    assert_close(earliest_finish(durations, deps), longest_path_reference(durations, deps))
try:
    earliest_finish({"a": 1, "b": 1}, [("a", "b"), ("b", "a")]); raise AssertionError("cycle not detected")
except CycleError:
    pass
print("✅ earliest_finish")
'''),
    ex(r'''
def critical_jobs(durations, deps):
    """Set of jobs with zero slack: delaying any of them delays the makespan (max earliest finish).
    Same inputs as earliest_finish; durations are non-negative. Raise CycleError on a cycle. Empty input -> set()."""
    # TODO
    raise NotImplementedError
''', r'''
def critical_jobs(durations, deps):
    """Set of jobs with zero slack: delaying any of them delays the makespan (max earliest finish).
    Same inputs as earliest_finish; durations are non-negative. Raise CycleError on a cycle. Empty input -> set()."""
    if not durations:
        return set()
    order = schedule_order({j: 0 for j in durations}, deps)
    ef = earliest_finish(durations, deps)
    makespan = max(ef.values())
    succ = defaultdict(set)
    for a, b in deps:
        succ[a].add(b)
    lf = {}
    for j in reversed(order):
        lf[j] = min((lf[k] - durations[k] for k in succ[j]), default=makespan)
    return {j for j in durations if abs(lf[j] - ef[j]) < 1e-9}
'''),
    code(r'''
# tests: worked example + brute-force definition ("lengthening the job by 1 increases the makespan")
assert critical_jobs(dur, dps) == {"A", "C", "D"}
assert critical_jobs({}, []) == set()
assert critical_jobs({"a": 1, "b": 1}, []) == {"a", "b"}                     # two parallel critical jobs
for durations, deps in random_dags:
    base = max(longest_path_reference(durations, deps).values())
    want = {j for j in durations
            if max(longest_path_reference({**durations, j: durations[j] + 1}, deps).values()) > base}
    assert set(critical_jobs(durations, deps)) == want, (durations, deps)
print("✅ critical_jobs")
'''),
    md(r'''
⚠️ **Common pitfalls (scheduling)**
- Detecting cycles with a plain "visited" set in DFS: a vertex reached twice through a diamond is not a cycle; you need the grey/black distinction.
- Kahn's algorithm without counting outputs: silently returns a partial order when there is a cycle.
- Using `max(EF of predecessors)` before all predecessors are computed (iterating jobs in input order rather than topological order).
- Re-sorting the whole ready list each step: $O(V^2 \log V)$; use a heap.

**Interviewer:** "Given tasks and dependencies, give me an execution order." → **Follow-up 1**: "Run urgent tasks first when possible." (heap) → **Follow-up 2**: "Tell me if the config is invalid." (cycle) → **Follow-up 3**: "With unlimited machines, when does everything finish, and which tasks should we optimise?" (earliest finish, critical path) → **Follow-up 4**: "Now only $k$ machines." (NP-hard in general; list scheduling: when a machine frees up, start the ready job with the longest remaining critical path; a 2-approximation).
'''),

    # ------------------------------------------------------------------ 7. intervals
    md(r'''
## 7. Interval problems

**Conventions.** State whether intervals are closed $[s, e]$ or half-open $[s, e)$; it decides whether touching intervals
overlap. Half-open is the natural model for time (a job ending at 10 frees its GPU for a job starting at 10).

**Merge intervals** (closed, so `[1,3]` and `[3,5]` touch and merge). Sort by start; scan, keeping the current merged
interval $[S, E]$: if the next starts at $s \le E$, extend $E \leftarrow \max(E, e)$; else emit and start a new one.
*Correctness:* after sorting, any interval overlapping the current group starts at most at $E$, and once some $s > E$,
every later interval also starts after $E$ (starts are sorted), so the group is final. $O(n \log n)$.

**Minimum number of GPUs** (jobs $[s, e)$ on a timeline, one job per GPU at a time). *Lower bound:* at the time of
maximum overlap $k$, $k$ jobs need $k$ distinct GPUs. *Upper bound (greedy):* process jobs by start time; keep a
min-heap of (end time, GPU) of busy GPUs; if the earliest-ending GPU is free (`end <= s`), reuse it, else open a new GPU.
A new GPU is opened only when all open GPUs are busy at time $s$, i.e. at that moment $>$ (open GPUs) jobs overlap, so the
greedy never exceeds the maximum overlap: it is optimal. $O(n \log n)$.

**Common free time.** Given each person's busy intervals (half-open, possibly overlapping/unsorted), the free windows
within `[day_start, day_end)` are the gaps of the **union** of all busy intervals. Merge everything (half-open: touching
busy intervals leave no gap), then report gaps of length $\ge$ `min_length`. $O(N \log N)$ for $N$ intervals in total.
'''),
    ex(r'''
def merge_intervals(intervals):
    """intervals: list of closed intervals (s, e) with s <= e, in any order. Merge overlapping or touching ones
    (s2 <= e1). Return the merged intervals as a list of (s, e) sorted by start. Empty input -> []."""
    # TODO
    raise NotImplementedError
''', r'''
def merge_intervals(intervals):
    """intervals: list of closed intervals (s, e) with s <= e, in any order. Merge overlapping or touching ones
    (s2 <= e1). Return the merged intervals as a list of (s, e) sorted by start. Empty input -> []."""
    out = []
    for s, e in sorted(intervals):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [tuple(x) for x in out]
'''),
    code(r'''
# tests
norm = lambda xs: [tuple(x) for x in xs]
assert norm(merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)])) == [(1, 6), (8, 10), (15, 18)]
assert norm(merge_intervals([(3, 5), (1, 3)])) == [(1, 5)]                  # touching merge
assert norm(merge_intervals([(1, 10), (2, 3), (4, 5)])) == [(1, 10)]        # containment
assert norm(merge_intervals([(5, 5)])) == [(5, 5)] and merge_intervals([]) == []
rng = random.Random(0)
for _ in range(200):
    iv = [(s, s + rng.randint(0, 4)) for s in (rng.randint(0, 30) for _ in range(rng.randint(1, 8)))]
    covered = {x for s, e in iv for x in range(2 * s, 2 * e + 1)}          # doubled grid: closed points
    got = norm(merge_intervals(iv))
    assert {x for s, e in got for x in range(2 * s, 2 * e + 1)} == covered
    assert all(got[i][1] < got[i + 1][0] for i in range(len(got) - 1)), "merged intervals must be disjoint, sorted"
print("✅ merge_intervals")
'''),
    ex(r'''
def assign_gpus(jobs):
    """jobs: list of half-open intervals (start, end), start < end. Assign each job a GPU id (any hashable)
    such that jobs on the same GPU do not overlap (a job may start exactly when another ends) and the number of
    distinct GPUs is the minimum possible. Returns a list of GPU ids aligned with `jobs`."""
    # TODO
    raise NotImplementedError
''', r'''
def assign_gpus(jobs):
    """jobs: list of half-open intervals (start, end), start < end. Assign each job a GPU id (any hashable)
    such that jobs on the same GPU do not overlap (a job may start exactly when another ends) and the number of
    distinct GPUs is the minimum possible. Returns a list of GPU ids aligned with `jobs`."""
    assignment = [None] * len(jobs)
    busy = []                                   # min-heap of (end time, gpu id)
    n_gpus = 0
    for i in sorted(range(len(jobs)), key=lambda i: jobs[i][0]):
        start, end = jobs[i]
        if busy and busy[0][0] <= start:
            _, gpu = heapq.heappop(busy)        # reuse the GPU that frees up earliest
        else:
            gpu, n_gpus = n_gpus, n_gpus + 1
        assignment[i] = gpu
        heapq.heappush(busy, (end, gpu))
    return assignment
'''),
    code(r'''
# tests: validity + optimality (number of GPUs == maximum overlap, computed by a sweep)
def max_overlap(jobs):
    events = sorted([(s, 1) for s, _ in jobs] + [(e, -1) for _, e in jobs])   # at equal times ends (-1) come first
    cur = best = 0
    for _, d in events:
        cur += d; best = max(best, cur)
    return best

def check_assignment(jobs, ids):
    assert len(ids) == len(jobs)
    by_gpu = defaultdict(list)
    for (s, e), g in zip(jobs, ids):
        by_gpu[g].append((s, e))
    for g, iv in by_gpu.items():
        iv.sort()
        assert all(iv[k][1] <= iv[k + 1][0] for k in range(len(iv) - 1)), f"overlap on GPU {g}: {iv}"
    assert len(by_gpu) == max_overlap(jobs), (len(by_gpu), max_overlap(jobs))

check_assignment([(0, 10), (10, 20), (5, 15)], assign_gpus([(0, 10), (10, 20), (5, 15)]))   # 2 GPUs
assert len(set(assign_gpus([(0, 10), (10, 20), (20, 30)]))) == 1
assert assign_gpus([]) == []
rng = random.Random(0)
for _ in range(200):
    jobs = [(s, s + rng.randint(1, 6)) for s in (rng.randint(0, 20) for _ in range(rng.randint(1, 12)))]
    check_assignment(jobs, assign_gpus(jobs))
print("✅ assign_gpus")
'''),
    ex(r'''
def free_windows(busy, day_start, day_end, min_length=1):
    """busy: list (one entry per person) of lists of half-open busy intervals (s, e), unsorted, possibly
    overlapping or extending outside the day. Return the sorted list of maximal half-open windows (s, e) with
    day_start <= s < e <= day_end during which nobody is busy and e - s >= min_length."""
    # TODO
    raise NotImplementedError
''', r'''
def free_windows(busy, day_start, day_end, min_length=1):
    """busy: list (one entry per person) of lists of half-open busy intervals (s, e), unsorted, possibly
    overlapping or extending outside the day. Return the sorted list of maximal half-open windows (s, e) with
    day_start <= s < e <= day_end during which nobody is busy and e - s >= min_length."""
    intervals = sorted((s, e) for person in busy for s, e in person if s < e)
    out, cursor = [], day_start             # cursor = end of the busy union so far
    for s, e in intervals:
        if s > cursor:
            lo, hi = cursor, min(s, day_end)
            if hi - lo >= min_length and hi > lo:
                out.append((lo, hi))
        cursor = max(cursor, e)
        if cursor >= day_end:
            break
    if day_end - cursor >= min_length and day_end > cursor:
        out.append((cursor, day_end))
    return out
'''),
    code(r'''
# tests: hand-made + brute force on an integer grid
fw = lambda *a, **k: [tuple(x) for x in free_windows(*a, **k)]
alice = [(9, 10), (12, 13), (16, 18)]
bob = [(9, 11), (13, 14), (15, 16)]
assert fw([alice, bob], 8, 18) == [(8, 9), (11, 12), (14, 15)]
assert fw([alice, bob], 8, 18, min_length=2) == []
assert fw([[(0, 5)]], 0, 5) == [] and fw([], 3, 7) == [(3, 7)]
assert fw([[(1, 3)], [(3, 4)]], 0, 6) == [(0, 1), (4, 6)]               # touching busy intervals: no gap

def brute_free(busy, lo, hi, min_length):
    free = [all(not (s <= t < e) for p in busy for s, e in p) for t in range(lo, hi)]
    out, t = [], 0
    while t < len(free):
        if free[t]:
            u = t
            while u < len(free) and free[u]:
                u += 1
            if u - t >= min_length:
                out.append((lo + t, lo + u))
            t = u
        else:
            t += 1
    return out

rng = random.Random(0)
for _ in range(300):
    busy = [[(s, s + rng.randint(1, 4)) for s in (rng.randint(-3, 25) for _ in range(rng.randint(0, 4)))]
            for _ in range(rng.randint(0, 3))]
    lo, hi, ml = rng.randint(0, 5), rng.randint(10, 24), rng.randint(1, 3)
    assert fw(busy, lo, hi, min_length=ml) == brute_free(busy, lo, hi, ml), (busy, lo, hi, ml)
print("✅ free_windows")
'''),

    # ------------------------------------------------------------------ 8. trie
    md(r'''
## 8. Trie autocomplete with top-k by frequency

A **trie** (prefix tree) stores strings character by character: each node is a prefix, each edge one character, and a
node carries a count if a word ends there. All words with prefix $p$ are exactly the words in the subtree of the node for
$p$.

**Spec.** `add(word, count=1)` adds `count` to the word's frequency. `top_k(prefix, k)` returns up to $k$ words that start
with `prefix`, sorted by **frequency descending, ties broken by the word in ascending lexicographic order** (a total
order, so the answer is unique and testable). The empty prefix matches every word.

**Complexity.** `add`: $O(|w|)$. `top_k` by subtree scan: $O(|p| + T_p + m \log k)$ where $T_p$ is the subtree size and
$m$ the number of words in it (a size-$k$ heap, or `heapq.nsmallest`). For a production autocomplete with hot prefixes,
store at each node a cached top-$k$ list and update it along the path on `add` ($O(|w| \cdot k)$ per add, $O(|p| + k)$ per
query): trading write cost for read latency, since queries vastly outnumber updates.

> 🗣️ **How to say it in the interview**: "I'll walk the trie to the prefix node and collect the words in its subtree; a bounded heap keyed on negative frequency then word gives the top k with a deterministic tie-break. If queries dominate, I'd cache a top-k list at every node and update the caches along the path on insert."
'''),
    ex(r'''
class Autocomplete:
    """add(word, count=1): increase word's frequency by count (count >= 1).
    top_k(prefix, k): list of at most k distinct words starting with prefix (prefix "" matches all), sorted by
    frequency descending, then word ascending. k <= 0 -> []."""
    def __init__(self):
        # TODO
        raise NotImplementedError

    def add(self, word, count=1):
        # TODO
        raise NotImplementedError

    def top_k(self, prefix, k):
        # TODO
        raise NotImplementedError
''', r'''
class Autocomplete:
    """add(word, count=1): increase word's frequency by count (count >= 1).
    top_k(prefix, k): list of at most k distinct words starting with prefix (prefix "" matches all), sorted by
    frequency descending, then word ascending. k <= 0 -> []."""
    def __init__(self):
        self.root = {}            # node: dict char -> child node; key "$" holds the count of a word ending here

    def add(self, word, count=1):
        node = self.root
        for ch in word:
            node = node.setdefault(ch, {})
        node["$"] = node.get("$", 0) + count

    def top_k(self, prefix, k):
        if k <= 0:
            return []
        node = self.root
        for ch in prefix:
            if ch not in node:
                return []
            node = node[ch]
        found, stack = [], [(node, prefix)]
        while stack:
            cur, word = stack.pop()
            for ch, child in cur.items():
                if ch == "$":
                    found.append((-child, word))
                else:
                    stack.append((child, word + ch))
        return [w for _, w in heapq.nsmallest(k, found)]
'''),
    code(r'''
# tests: hand-made + brute force
ac = Autocomplete()
for w, c in [("model", 5), ("mode", 5), ("modal", 2), ("moe", 7), ("mlp", 1), ("attention", 9)]:
    ac.add(w, c)
assert ac.top_k("mo", 3) == ["moe", "mode", "model"]          # 7, then the 5-5 tie broken alphabetically
assert ac.top_k("m", 10) == ["moe", "mode", "model", "modal", "mlp"]
assert ac.top_k("", 1) == ["attention"] and ac.top_k("x", 3) == [] and ac.top_k("mo", 0) == []
assert ac.top_k("model", 5) == ["model"] and ac.top_k("models", 5) == []
ac.add("mlp", 10); assert ac.top_k("m", 2) == ["mlp", "moe"]   # counts accumulate

rng = random.Random(0)
for trial in range(30):
    ac, freq = Autocomplete(), Counter()
    for _ in range(80):
        w = "".join(rng.choice("abc") for _ in range(rng.randint(1, 4)))
        c = rng.randint(1, 3)
        ac.add(w, c); freq[w] += c
    for _ in range(20):
        p = "".join(rng.choice("abc") for _ in range(rng.randint(0, 2)))
        k = rng.randint(0, 6)
        want = sorted((w for w in freq if w.startswith(p)), key=lambda w: (-freq[w], w))[:max(k, 0)]
        assert list(ac.top_k(p, k)) == want, (p, k)
print("✅ Autocomplete")
'''),

    # ------------------------------------------------------------------ Q&A
    md(r'''
## Interview follow-up Q&A

**Q1. Why should `get_state()` return JSON-serialisable data rather than, say, a pickled iterator?**
<details><summary>Answer</summary>

The checkpoint must survive code changes, restarts on other machines and inspection by humans. A small explicit state
(positions, epoch, step) is versionable and can be validated on load; a pickled object ties the checkpoint to class
internals and library versions. Explicit state also makes the invariant reviewable: you can see that nothing that
influences the future is missing.
</details>

**Q2. How do you make a multi-worker, multi-node data loader resumable?**
<details><summary>Answer</summary>

Make the global stream a deterministic function of (seed, epoch, global sample index), then shard it: worker $w$ of $W$
takes indices $\equiv w \pmod W$. The checkpoint then only needs the global step (plus the epoch), because every worker
can recompute its position. If workers have independent state (e.g. streaming from different shards), save every
worker's state, and when the world size changes on resume, re-shard from the global position.
</details>

**Q3. Recursive descent vs shunting-yard vs Pratt parsing?**
<details><summary>Answer</summary>

Recursive descent mirrors the grammar (one function per precedence level): easiest to read and to extend with function
calls or error messages; recursion depth equals nesting depth. Shunting-yard is iterative with an operator stack and
precedence table: compact and immune to deep nesting. Pratt parsing (precedence climbing) is recursive descent driven by a
precedence table, avoiding one function per level when there are many operators. All are $O(n)$.
</details>

**Q4. How would you add exponentiation `^` (right-associative, binds tighter than unary minus)?**
<details><summary>Answer</summary>

Add a level: `factor := ("+"|"-") factor | power`, `power := atom ["^" factor]`. Right associativity comes from recursing
on the right (`2^3^2` = `2^(3^2)`), and putting unary minus above `power` makes `-2^2` = `-(2^2)` = -4, as in mathematics
and Python. The general rule: left-associative operators loop, right-associative ones recurse.
</details>

**Q5. The spreadsheet has a million cells and a column `=SUM(A1:A100000)`. What breaks?**
<details><summary>Answer</summary>

Range references create 100k edges per formula, and editing any cell in the range triggers recomputing the sum from
scratch ($O(\text{range})$). Remedies: represent ranges as interval nodes in the dependency index (an interval tree from
ranges to formulas) instead of individual edges; incremental aggregates (a SUM can be updated by the delta of the edited
cell); lazy evaluation with dirty flags so only cells actually displayed are recomputed; and batching edits into one
topological recomputation.
</details>

**Q6. Eager vs lazy recomputation in a spreadsheet?**
<details><summary>Answer</summary>

Eager (this chapter): each `set` recomputes all transitive dependents in topological order; `get` is $O(1)$; good when
reads dominate. Lazy: `set` marks dependents dirty ($O(\text{affected})$ graph walk, no evaluation); `get` evaluates dirty
cells recursively with memoisation; good when many edits happen between reads. Both need the same cycle check, done when
the formula is set.
</details>

**Q7. DFS-colour vs Kahn for cycle detection: when would you pick each?**
<details><summary>Answer</summary>

Both are $O(V+E)$. Kahn gives a topological order directly, extends naturally to priorities (heap over the ready set) and
to "level" scheduling, and is iterative. DFS with colours can report the actual cycle (the grey path from the target
vertex back to itself), which is a much better error message, and is convenient for incremental checks ("is $u$
reachable from $v$?"). Recursive DFS needs care with Python's recursion limit.
</details>

**Q8. Why is the greedy GPU assignment optimal, and what changes with heterogeneous GPUs or preemption?**
<details><summary>Answer</summary>

Lower bound: the maximum number of simultaneously running jobs. The greedy opens a new GPU only when every open GPU is busy
at the new job's start, so the number of GPUs equals that maximum overlap at some moment: it meets the lower bound. With
heterogeneous GPUs or memory requirements it becomes bin packing / interval scheduling with resources (NP-hard in
general; first-fit decreasing and similar heuristics are used). With preemption and priorities you also need a policy for
which job to evict and how to checkpoint it.
</details>

**Q9. What can go wrong when converting profiler samples to trace events?**
<details><summary>Answer</summary>

Sampling resolution: calls shorter than the sampling interval are missed or merged, and two consecutive calls of the same
function with no sample in between appear as one long call. Timestamps of starts/ends are only known to within one
interval (we place them at the sample that first shows the change). Matching frames by name alone (instead of by prefix
position) mis-handles recursion and identical callees under different callers. Mitigations: higher sample rates,
instrumentation (exact enter/exit hooks) for critical regions, and statistical aggregation across many samples.
</details>

**Q10. How do you test a spec-heavy component like these in an interview?**
<details><summary>Answer</summary>

Start with the worked examples from the spec (they double as documentation), then edge cases (empty input, single element,
boundaries such as touching intervals, root `..`), then a randomized comparison against a brute-force reference that
follows the definition literally (e.g. "lengthening the job increases the makespan" for critical jobs, a grid scan for free
time). For stateful components add invariant checks: resume equals uninterrupted stream, the sheet is unchanged after a
rejected update.
</details>
'''),
]
