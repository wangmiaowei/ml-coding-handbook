from build import md, code, ex

CELLS = [
    md(r'''
# 15 · LLM Serving Systems

> Serving questions appear in ML-systems and inference-team rounds in two forms: a **design discussion** ("how would you serve a 70B model to thousands of users?") and a **coding exercise** on one component ("write the KV-cache block allocator", "write a continuous-batching scheduler"). This chapter builds every component as small, testable Python, so you can do both: write the code, and justify the design with numbers.

## Learning goals
- Compute the **KV-cache memory** of a model exactly, the **maximum number of concurrent sequences** on an accelerator, and explain with an **arithmetic-intensity** calculation why **decode is memory-bound** and prefill is compute-bound
- Build a **paged KV cache**: a block allocator with a free list and reference counts, per-sequence block tables, append-with-allocation-on-boundary, free-on-finish, **out-of-memory handling by preemption**, and fragmentation statistics with a proven bound
- Implement **attention over a paged cache** (gather through the block table) and show it equals attention over a contiguous cache
- Share memory between sequences: **copy-on-write** forking for parallel sampling, and **prefix caching** with chained block hashes, hit-rate accounting and **LRU eviction** of unreferenced blocks
- Simulate **static vs continuous batching** with an injected cost model, measure **TTFT, time-per-output-token, end-to-end latency and throughput**, and prove the utilisation argument for why continuous batching wins
- **Chunked prefill**: show output equivalence, and show that it bounds the decode stall caused by long prompts

## Estimated time
About 3.5–4 hours on a first pass (16 exercises); about 80 minutes as a timed re-run.

## Prerequisites
KV caching and its exactness argument: **Chapter 10** and **Chapter 13** (§5.3). Roofline basics, quantisation and speculative decoding: **Chapter 14**. We do not re-derive attention here.

## The staged interview this chapter follows
1. **Interviewer:** "Design the KV-cache allocator for an inference server." → §1 (memory budget), §2 (paged allocator, preemption, paged attention)
2. **Follow-up 1:** "Many requests share a system prompt, and users ask for several samples per prompt. Share memory." → §3 (copy-on-write, prefix caching)
3. **Follow-up 2:** "Now schedule requests: maximise throughput without destroying latency." → §4 (static vs continuous batching, chunked prefill)

**Conventions.** $L$ layers, $H_{kv}$ key/value heads, $D_h$ head dimension, $b$ bytes per stored element, $N$ model parameters, $B$ batch size (number of sequences in one engine step), $T$ context length. All times in the simulators are in milliseconds of a **simulated** clock: nothing depends on the wall clock, so every test is deterministic.
'''),
    code(r'''
import math
import random
from collections import deque, OrderedDict, namedtuple
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
random.seed(0)
print("torch", torch.__version__)


class OutOfBlocks(Exception):
    """Raised when the KV-cache allocator has no block left to give."""
'''),

    # ================================================================== 1. memory
    md(r'''
## 1. The memory budget

### 1.1 KV-cache size — a derivation
For every token that a sequence has processed, every layer stores that token's **key** and **value** for every KV head (so future tokens can attend to it):
1. one layer, one KV head, one token: a key vector and a value vector of $D_h$ elements each → $2D_h$ elements;
2. all $H_{kv}$ heads → $2 H_{kv} D_h$; all $L$ layers → $2 L H_{kv} D_h$ elements per token;
3. at $b$ bytes per element: $\boxed{\text{KV bytes per token} = 2\,L\,H_{kv}\,D_h\,b}$, and a sequence of $T$ tokens needs $T$ times that.

**Worked example** (a 7B-class model: $L=32$, $H_{kv}=32$, $D_h=128$, fp16 $b=2$): $2\cdot32\cdot32\cdot128\cdot2 = 524{,}288$ bytes $= 0.5$ MiB **per token**; a 4096-token sequence needs $2$ GiB. With grouped-query attention ($H_{kv}=8$), $128$ KiB per token — 4× less, which is the main reason GQA exists. (Compare: the weights are $N b = 14$ GB, read once per decode step no matter how many sequences are in the batch.)

### 1.2 How many sequences fit
Usable memory is a fraction $u$ of the device memory $M$ (frameworks keep a margin for the allocator and fragmentation), minus the weights $W$, minus a reserve $R$ for activations of the largest step. If every sequence may grow to $T$ tokens,
$$S_{\max} = \max\!\Big(0,\ \Big\lfloor \frac{uM - W - R}{T\cdot 2LH_{kv}D_hb}\Big\rfloor\Big).$$
**Worked example**: $M = 80\cdot10^9$, $u = 0.9$, $W = 14\cdot10^9$, $R=0$, $T=4096$, per-token $524{,}288$ B: $(72-14)\cdot10^9 / (4096\cdot524{,}288) = 58\cdot10^9/2.147\cdot10^9 = 27.0 \Rightarrow 27$ sequences. With $H_{kv}=8$: $108$.
'''),
    ex(r'''
def kv_cache_bytes(n_layers, n_kv_heads, head_dim, n_tokens, bytes_per_elem=2):
    """Bytes of K and V for n_tokens tokens: 2 * n_layers * n_kv_heads * head_dim * n_tokens * bytes_per_elem."""
    # TODO
    raise NotImplementedError


def max_concurrent_seqs(gpu_bytes, weight_bytes, n_layers, n_kv_heads, head_dim, seq_len,
                        bytes_per_elem=2, utilization=0.9, reserve_bytes=0):
    """Largest integer S >= 0 such that S full-length (seq_len) KV caches fit in
    utilization * gpu_bytes - weight_bytes - reserve_bytes. Returns 0 if nothing fits."""
    # TODO
    raise NotImplementedError
''', r'''
def kv_cache_bytes(n_layers, n_kv_heads, head_dim, n_tokens, bytes_per_elem=2):
    """Bytes of K and V for n_tokens tokens: 2 * n_layers * n_kv_heads * head_dim * n_tokens * bytes_per_elem."""
    return 2 * n_layers * n_kv_heads * head_dim * n_tokens * bytes_per_elem


def max_concurrent_seqs(gpu_bytes, weight_bytes, n_layers, n_kv_heads, head_dim, seq_len,
                        bytes_per_elem=2, utilization=0.9, reserve_bytes=0):
    """Largest integer S >= 0 such that S full-length (seq_len) KV caches fit in
    utilization * gpu_bytes - weight_bytes - reserve_bytes. Returns 0 if nothing fits."""
    free = utilization * gpu_bytes - weight_bytes - reserve_bytes
    per_seq = kv_cache_bytes(n_layers, n_kv_heads, head_dim, seq_len, bytes_per_elem)
    return max(0, int(free // per_seq))
'''),
    code(r'''
# tests: KV memory
assert kv_cache_bytes(32, 32, 128, 1) == 524_288
assert kv_cache_bytes(32, 8, 128, 4096) == 4096 * 131_072
assert kv_cache_bytes(2, 1, 4, 10, bytes_per_elem=4) == 640
assert max_concurrent_seqs(80e9, 14e9, 32, 32, 128, 4096) == 27
assert max_concurrent_seqs(80e9, 14e9, 32, 8, 128, 4096) == 108
assert max_concurrent_seqs(16e9, 14e9, 32, 32, 128, 4096) == 0          # weights alone exceed the budget
assert max_concurrent_seqs(80e9, 14e9, 32, 32, 128, 4096, reserve_bytes=2.2e9) == 25
print("✅ kv_cache_bytes / max_concurrent_seqs")
'''),
    md(r'''
### 1.3 Why decode is memory-bound — the arithmetic-intensity argument
**Roofline model.** A step that performs $F$ FLOPs and moves $Q$ bytes between memory and the compute units takes at least
$$t \ge \max\Big(\frac{F}{\pi},\ \frac{Q}{\beta}\Big)$$
for peak compute $\pi$ (FLOP/s) and memory bandwidth $\beta$ (B/s). Define the **arithmetic intensity** $I = F/Q$ and the **ridge point** $I^* = \pi/\beta$. If $I < I^*$ the step is memory-bound ($t = Q/\beta$); otherwise compute-bound.

**One decode step for a batch of $B$ sequences** (each generates one token):
1. *FLOPs.* Each token passes through every weight once: $2N$ FLOPs per token (Chapter 13 §7.1), so $F = 2NB$ (attention FLOPs are small for moderate $T$ and are ignored here).
2. *Bytes.* All weights must be read once per step — they are shared by the $B$ tokens — plus each sequence's KV cache: $Q = Nb + B\,T\,k$ with $k$ = KV bytes per token.
3. *Intensity.* $I = \dfrac{2NB}{Nb + BTk} \le \dfrac{2NB}{Nb} = \dfrac{2B}{b}$. In fp16 ($b=2$): $I \le B$ FLOP/byte.
4. *Compare with the ridge.* A current datacenter accelerator has $\pi \approx 10^{15}$ FLOP/s and $\beta \approx 3.35\cdot10^{12}$ B/s, so $I^* \approx 300$. With $B=1$, $I \le 1 \ll 300$: the compute units are idle more than 99% of the time. Decode stays memory-bound until $B$ is in the hundreds — and the KV term $BTk$ pushes the threshold even higher, because it grows with $B$ just as fast as $F$.

**Prefill** of a $T_p$-token prompt reads the weights once for $T_p$ tokens: $I \approx T_p$, so prompts of a few hundred tokens are already compute-bound.

**Consequences for serving.** (i) Batching decode is almost free until the ridge: the step time is dominated by the weight read, so tokens/s grows almost linearly with $B$ — *the* reason for batching. (ii) The batch size is limited by KV memory (§1.2), so memory management *is* throughput. (iii) Prefill and decode have opposite bottlenecks, which is what chunked prefill exploits (§4.4).
'''),
    ex(r'''
def decode_step_time(batch, context_len, n_params, kv_bytes_per_token, peak_flops, mem_bw, bytes_per_param=2):
    """Roofline lower bound (seconds) for one decode step of `batch` sequences, each with `context_len` cached tokens:
      flops = 2 * n_params * batch
      bytes = n_params * bytes_per_param + batch * context_len * kv_bytes_per_token
      time  = max(flops / peak_flops, bytes / mem_bw)"""
    # TODO
    raise NotImplementedError
''', r'''
def decode_step_time(batch, context_len, n_params, kv_bytes_per_token, peak_flops, mem_bw, bytes_per_param=2):
    """Roofline lower bound (seconds) for one decode step of `batch` sequences, each with `context_len` cached tokens:
      flops = 2 * n_params * batch
      bytes = n_params * bytes_per_param + batch * context_len * kv_bytes_per_token
      time  = max(flops / peak_flops, bytes / mem_bw)"""
    flops = 2 * n_params * batch
    bytes_moved = n_params * bytes_per_param + batch * context_len * kv_bytes_per_token
    return max(flops / peak_flops, bytes_moved / mem_bw)
'''),
    code(r'''
# tests: decode roofline
N, PI, BW = 7e9, 1e15, 3.35e12
k_tok = kv_cache_bytes(32, 8, 128, 1)
t1 = decode_step_time(1, 1000, N, k_tok, PI, BW)
assert_close(t1, (14e9 + 1000 * k_tok) / BW)                      # batch 1: memory-bound
print(f"batch 1: {t1 * 1e3:.2f} ms/step -> {1 / t1:.0f} tokens/s")
assert_close(decode_step_time(2000, 0, N, k_tok, PI, BW), 2 * N * 2000 / PI)   # huge batch, no KV: compute-bound
tps = [b / decode_step_time(b, 1000, N, k_tok, PI, BW) for b in [1, 2, 4, 8, 16, 32, 64]]
assert all(a < b for a, b in zip(tps, tps[1:])), "throughput must grow with batch size"
assert tps[1] / tps[0] > 1.9, "while memory-bound and weight-dominated, doubling the batch nearly doubles tokens/s"
for b, t in zip([1, 2, 4, 8, 16, 32, 64], tps):
    print(f"batch {b:3d}: {t:8.0f} tokens/s")
print("✅ decode_step_time")
'''),
    md(r'''
> 🗣️ **How to say it in the interview**: "Each token stores a key and a value per layer per KV head, so the cache is two times layers times KV heads times head dimension times bytes per token — half a megabyte for a 7B model in fp16. Decode does two FLOPs per weight per token but has to read every weight each step, so its arithmetic intensity is about the batch size, far below the few hundred the hardware needs. That means decode is memory-bound and batching is nearly free throughput, and since the batch is limited by KV memory, the allocator directly determines throughput."
'''),

    # ================================================================== 2. paged allocator
    md(r'''
## 2. "Design the KV-cache allocator": the paged KV cache

**Interviewer:** *"Sequences arrive and grow one token at a time to unknown final lengths. Design the KV-cache memory manager."*

### 2.1 Why not one contiguous buffer per sequence
Reserving `max_len` slots per sequence wastes $\text{max\_len} - \ell$ slots for a sequence that ends at length $\ell$; if lengths are spread out, most of the memory is reserved but empty, and the batch size (hence throughput, §1.3) collapses. Allocating exactly and growing by reallocation instead causes **external fragmentation** (free memory exists but not contiguously) and expensive copies.

### 2.2 Paging
Split the cache into fixed-size **blocks** of $s$ token slots (like OS pages):
- a **free list** of physical block ids; a per-sequence **block table** mapping logical block $i$ (tokens $is..is+s-1$) to a physical block;
- token $t$ of a sequence lives at physical **slot** $\text{table}[\lfloor t/s\rfloor]\cdot s + (t \bmod s)$;
- appending token $t$ allocates a new block **only when $t \bmod s = 0$**; finishing a sequence returns its blocks to the free list;
- each block has a **reference count** (how many block tables point to it); it returns to the free list when the count reaches 0. (Counts > 1 appear in §3.)

**Fragmentation bound.** Blocks are interchangeable, so there is no external fragmentation: any free block can serve any request. Internal fragmentation is confined to the *last* block of each sequence: a sequence of length $\ell \ge 1$ occupies $\lceil \ell/s\rceil$ blocks, wasting
$$w(\ell) = s\lceil \ell/s\rceil - \ell \in \{0,\dots,s-1\}.$$
So with $S$ live sequences the waste is at most $S(s-1)$ slots, **independent of the lengths**; and if $\ell \bmod s$ is uniformly distributed, $\mathbb E[w] = \frac{1}{s}\sum_{r=0}^{s-1} r = \frac{s-1}{2}$. Contiguous pre-allocation wastes $\sum_i(\text{max\_len}-\ell_i)$, which is unbounded in the spread of lengths. **Choosing $s$**: small $s$ → less waste but longer block tables and more gather overhead in the attention kernel; $s = 16$ is a common choice.
'''),
    ex(r'''
class BlockAllocator:
    """Physical block allocator with reference counts.
    __init__(num_blocks): blocks 0..num_blocks-1, all free (refcount 0).
    allocate() -> int: take a free block, set its refcount to 1, return its id; raise OutOfBlocks if none is free.
    incref(b): refcount += 1 (raise ValueError if b is free).
    decref(b): refcount -= 1; when it reaches 0 the block becomes free again (raise ValueError if b is already free).
    refcount(b) -> int.   num_free: property, number of free blocks.
    (Which free block allocate() returns is unspecified.)"""
    def __init__(self, num_blocks):
        # TODO
        raise NotImplementedError

    def allocate(self):
        raise NotImplementedError  # TODO

    def incref(self, b):
        raise NotImplementedError  # TODO

    def decref(self, b):
        raise NotImplementedError  # TODO

    def refcount(self, b):
        raise NotImplementedError  # TODO

    @property
    def num_free(self):
        raise NotImplementedError  # TODO
''', r'''
class BlockAllocator:
    """Physical block allocator with reference counts.
    __init__(num_blocks): blocks 0..num_blocks-1, all free (refcount 0).
    allocate() -> int: take a free block, set its refcount to 1, return its id; raise OutOfBlocks if none is free.
    incref(b): refcount += 1 (raise ValueError if b is free).
    decref(b): refcount -= 1; when it reaches 0 the block becomes free again (raise ValueError if b is already free).
    refcount(b) -> int.   num_free: property, number of free blocks.
    (Which free block allocate() returns is unspecified.)"""
    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self._free = deque(range(num_blocks))
        self._ref = [0] * num_blocks

    def allocate(self):
        if not self._free:
            raise OutOfBlocks("no free KV-cache block")
        b = self._free.popleft()
        self._ref[b] = 1
        return b

    def incref(self, b):
        if self._ref[b] == 0:
            raise ValueError(f"block {b} is free")
        self._ref[b] += 1

    def decref(self, b):
        if self._ref[b] == 0:
            raise ValueError(f"block {b} is already free (double free)")
        self._ref[b] -= 1
        if self._ref[b] == 0:
            self._free.append(b)

    def refcount(self, b):
        return self._ref[b]

    @property
    def num_free(self):
        return len(self._free)
'''),
    code(r'''
# tests: BlockAllocator
def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False

al = BlockAllocator(4)
got = [al.allocate() for _ in range(4)]
assert sorted(got) == [0, 1, 2, 3] and al.num_free == 0
assert _raises(OutOfBlocks, al.allocate)
al.incref(got[0]); assert al.refcount(got[0]) == 2
al.decref(got[0]); assert al.num_free == 0 and al.refcount(got[0]) == 1
al.decref(got[0]); assert al.num_free == 1 and al.refcount(got[0]) == 0
assert _raises(ValueError, al.decref, got[0]), "double free must be detected"
assert _raises(ValueError, al.incref, got[0])
assert al.allocate() == got[0] and al.num_free == 0              # the only free block is reused
print("✅ BlockAllocator")
'''),
    ex(r'''
class PagedKVCache:
    """Block-table bookkeeping for a paged KV cache (metadata only; tensors come in 2.5).
    __init__(num_blocks, block_size). Public: block_size, allocator (a BlockAllocator).
    add_sequence(seq_id): register an empty sequence.
    append_token(seq_id) -> (slot, copy): reserve the slot of the sequence's next token. If its length is a
        multiple of block_size, first allocate a new block (OutOfBlocks propagates; the state is then unchanged).
        slot = block_id * block_size + offset. `copy` is always None here (used by copy-on-write in 3.1).
    can_append(seq_id) -> bool: True iff append_token would not raise.
    free_sequence(seq_id): decref every block of the sequence and forget it.
    block_table(seq_id) -> list[int] (a copy); seq_len(seq_id) -> int; num_free_blocks() -> int.
    stats() -> {"used_slots": total tokens of all sequences, "allocated_slots": allocated blocks * block_size,
                "wasted_slots": allocated_slots - used_slots}   (meaningful when no blocks are shared)"""
    def __init__(self, num_blocks, block_size):
        # TODO
        raise NotImplementedError

    def add_sequence(self, seq_id):
        raise NotImplementedError  # TODO

    def append_token(self, seq_id):
        raise NotImplementedError  # TODO

    def can_append(self, seq_id):
        raise NotImplementedError  # TODO

    def free_sequence(self, seq_id):
        raise NotImplementedError  # TODO

    def block_table(self, seq_id):
        raise NotImplementedError  # TODO

    def seq_len(self, seq_id):
        raise NotImplementedError  # TODO

    def num_free_blocks(self):
        raise NotImplementedError  # TODO

    def stats(self):
        raise NotImplementedError  # TODO
''', r'''
class PagedKVCache:
    """Block-table bookkeeping for a paged KV cache (metadata only; tensors come in 2.5).
    __init__(num_blocks, block_size). Public: block_size, allocator (a BlockAllocator).
    add_sequence(seq_id): register an empty sequence.
    append_token(seq_id) -> (slot, copy): reserve the slot of the sequence's next token. If its length is a
        multiple of block_size, first allocate a new block (OutOfBlocks propagates; the state is then unchanged).
        slot = block_id * block_size + offset. `copy` is always None here (used by copy-on-write in 3.1).
    can_append(seq_id) -> bool: True iff append_token would not raise.
    free_sequence(seq_id): decref every block of the sequence and forget it.
    block_table(seq_id) -> list[int] (a copy); seq_len(seq_id) -> int; num_free_blocks() -> int.
    stats() -> {"used_slots": total tokens of all sequences, "allocated_slots": allocated blocks * block_size,
                "wasted_slots": allocated_slots - used_slots}   (meaningful when no blocks are shared)"""
    def __init__(self, num_blocks, block_size):
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self._tables = {}
        self._lens = {}

    def add_sequence(self, seq_id):
        assert seq_id not in self._tables, f"sequence {seq_id!r} already exists"
        self._tables[seq_id] = []
        self._lens[seq_id] = 0

    def append_token(self, seq_id):
        n = self._lens[seq_id]
        if n % self.block_size == 0:
            self._tables[seq_id].append(self.allocator.allocate())   # raises before any mutation
        block = self._tables[seq_id][-1]
        self._lens[seq_id] = n + 1
        return block * self.block_size + n % self.block_size, None

    def can_append(self, seq_id):
        return self._lens[seq_id] % self.block_size != 0 or self.allocator.num_free > 0

    def free_sequence(self, seq_id):
        for b in self._tables.pop(seq_id):
            self.allocator.decref(b)
        del self._lens[seq_id]

    def block_table(self, seq_id):
        return list(self._tables[seq_id])

    def seq_len(self, seq_id):
        return self._lens[seq_id]

    def num_free_blocks(self):
        return self.allocator.num_free

    def stats(self):
        allocated = (self.allocator.num_blocks - self.allocator.num_free) * self.block_size
        used = sum(self._lens.values())
        return {"used_slots": used, "allocated_slots": allocated, "wasted_slots": allocated - used}
'''),
    code(r'''
# tests: PagedKVCache
c = PagedKVCache(num_blocks=5, block_size=4)
c.add_sequence("a"); c.add_sequence("b")
assert c.num_free_blocks() == 5 and c.block_table("a") == [], "an empty sequence holds no block"
slots_a = [c.append_token("a")[0] for _ in range(6)]                 # 6 tokens -> 2 blocks
ta = c.block_table("a")
assert len(ta) == 2 and slots_a == [ta[0] * 4 + i for i in range(4)] + [ta[1] * 4, ta[1] * 4 + 1]
assert c.append_token("a")[1] is None
slots_b = [c.append_token("b")[0] for _ in range(9)]                  # 9 tokens -> 3 blocks
assert len(set(slots_a) | set(slots_b)) == 15, "slots of different sequences must never collide"
assert c.num_free_blocks() == 0 and c.seq_len("b") == 9
assert c.stats() == {"used_slots": 16, "allocated_slots": 20, "wasted_slots": 4}
assert c.can_append("a")                                               # a has 7 tokens: room in its block
c.append_token("a")
assert not c.can_append("a") and _raises(OutOfBlocks, c.append_token, "a")
assert c.seq_len("a") == 8 and len(c.block_table("a")) == 2, "a failed append must not change the state"
c.free_sequence("b")
assert c.num_free_blocks() == 3 and c.can_append("a")
c.append_token("a"); assert len(c.block_table("a")) == 3
print("✅ PagedKVCache")
'''),
    ex(r'''
def allocation_waste(lengths, max_len, block_size):
    """Reserved-but-unused token slots for sequences of the given final lengths (1 <= l <= max_len):
    {"contiguous": sum(max_len - l)  (one max_len buffer per sequence),
     "paged":      sum(block_size * ceil(l / block_size) - l)}"""
    # TODO
    raise NotImplementedError
''', r'''
def allocation_waste(lengths, max_len, block_size):
    """Reserved-but-unused token slots for sequences of the given final lengths (1 <= l <= max_len):
    {"contiguous": sum(max_len - l)  (one max_len buffer per sequence),
     "paged":      sum(block_size * ceil(l / block_size) - l)}"""
    contiguous = sum(max_len - l for l in lengths)
    paged = sum(block_size * (-(-l // block_size)) - l for l in lengths)
    return {"contiguous": contiguous, "paged": paged}
'''),
    code(r'''
# tests: allocation_waste and the fragmentation bound
assert allocation_waste([1, 16, 17], 32, 16) == {"contiguous": 31 + 16 + 15, "paged": 15 + 0 + 15}
rng = random.Random(0)
lengths = [rng.randint(1, 2048) for _ in range(1000)]
w = allocation_waste(lengths, 2048, 16)
assert w["paged"] <= len(lengths) * 15, "paged waste is at most (block_size - 1) per sequence"
used = sum(lengths)
print(f"contiguous: {w['contiguous'] / (used + w['contiguous']):.1%} of reserved memory wasted | "
      f"paged: {w['paged'] / (used + w['paged']):.2%} (mean waste {w['paged'] / len(lengths):.2f} slots, theory (s-1)/2 = 7.5)")
assert abs(w["paged"] / len(lengths) - 7.5) < 1.0
print("✅ allocation_waste")
'''),
    md(r'''
### 2.4 Out of memory during decode: preemption
Admission control (§4) decides how many sequences start, but sequences then *grow*, and a decode step may need a new block when none is free. Options:
1. **Refuse / queue new requests** — prevents the problem at admission, but cannot help sequences already running.
2. **Preempt by recomputation**: pick a victim, free all its blocks, and put it back in the waiting queue; when re-admitted, its prompt *and the tokens generated so far* are prefilled again (prefill is compute-bound and fast, §1.3).
3. **Preempt by swapping**: copy the victim's blocks to host memory and back later (costs PCIe bandwidth).

**Victim choice.** Preempt the **most recently admitted** sequence: it has the least work invested (least to recompute), and it keeps FCFS fairness — older requests are never starved by newer ones. Processing sequences oldest-first and taking victims from the newest end guarantees that a victim has not yet been extended in the current step (or is the current sequence itself).

**Progress argument.** Each preemption frees at least one block (a running sequence holds $\ge 1$ block), so the loop terminates; and the oldest sequence can always make progress unless it alone exceeds the whole cache.
'''),
    ex(r'''
def decode_step_with_preemption(cache, running):
    """One decode step: every sequence in `running` (list of seq_ids, OLDEST first) gets one new slot.
    Process sequences oldest-first. When cache.append_token raises OutOfBlocks, preempt the NEWEST sequence still in
    the running list (free it with cache.free_sequence) and retry; if the newest is the current sequence itself,
    preempt it and move on.
    Returns (kept, preempted, slots): kept = seq_ids that received a slot (oldest first), preempted = seq_ids in the
    order they were preempted, slots = {seq_id: slot} for the kept sequences."""
    # TODO
    raise NotImplementedError
''', r'''
def decode_step_with_preemption(cache, running):
    """One decode step: every sequence in `running` (list of seq_ids, OLDEST first) gets one new slot.
    Process sequences oldest-first. When cache.append_token raises OutOfBlocks, preempt the NEWEST sequence still in
    the running list (free it with cache.free_sequence) and retry; if the newest is the current sequence itself,
    preempt it and move on.
    Returns (kept, preempted, slots): kept = seq_ids that received a slot (oldest first), preempted = seq_ids in the
    order they were preempted, slots = {seq_id: slot} for the kept sequences."""
    queue = list(running)
    kept, preempted, slots = [], [], {}
    i = 0
    while i < len(queue):
        seq = queue[i]
        while True:
            try:
                slots[seq] = cache.append_token(seq)[0]
                kept.append(seq)
                break
            except OutOfBlocks:
                victim = queue.pop()                      # newest
                cache.free_sequence(victim)
                preempted.append(victim)
                if victim == seq:
                    break
        i += 1
    return kept, preempted, slots
'''),
    code(r'''
# tests: preemption
c = PagedKVCache(num_blocks=4, block_size=2)
for s in "abc":
    c.add_sequence(s)
    c.append_token(s); c.append_token(s)                    # each sequence: 2 tokens = 1 full block
kept, pre, slots = decode_step_with_preemption(c, ["a", "b", "c"])
assert kept == ["a", "b"] and pre == ["c"]                   # a takes the last free block; b preempts c
assert c.seq_len("a") == 3 and c.seq_len("b") == 3 and set(slots) == {"a", "b"}
kept, pre, slots = decode_step_with_preemption(c, ["a", "b"])
assert kept == ["a", "b"] and pre == []                      # both still have room in their last block
kept, pre, slots = decode_step_with_preemption(c, ["a", "b"])
assert kept == ["a"] and pre == ["b"] and c.seq_len("a") == 5
assert c.num_free_blocks() == 1
# a lone sequence that cannot grow preempts itself
c2 = PagedKVCache(1, 1); c2.add_sequence("x"); c2.append_token("x")
assert decode_step_with_preemption(c2, ["x"]) == ([], ["x"], {}) and c2.num_free_blocks() == 1
# invariants on a random workload: kept grow by one, preempted are a newest-first suffix, blocks conserved
rng = random.Random(1)
c3 = PagedKVCache(16, 4)
run = []
for sid in range(8):
    c3.add_sequence(sid); run.append(sid)
    for _ in range(rng.randint(1, 5)):
        c3.append_token(sid)
for _ in range(10):
    before = {s: c3.seq_len(s) for s in run}
    kept, pre, slots = decode_step_with_preemption(c3, run)
    assert kept + pre[::-1] == run, "victims must be taken from the newest end"
    assert all(c3.seq_len(s) == before[s] + 1 for s in kept)
    assert len(set(slots.values())) == len(slots)
    run = kept
    assert sum(len(c3.block_table(s)) for s in run) + c3.num_free_blocks() == 16
print("✅ decode_step_with_preemption")
'''),
    md(r'''
### 2.5 Attention over a paged cache
Physical storage: `k_cache, v_cache` of shape $(\text{num\_blocks}, s, H, D_h)$; viewed as $(\text{num\_blocks}\cdot s, H, D_h)$, row `slot` holds one token. Writing a step's new keys/values is a scatter to the slots returned by `append_token`. Attention for a decode query of sequence $b$ with context length $n_b$:
1. build the slot list $\sigma_t = \text{table}_b[\lfloor t/s\rfloor]\cdot s + (t \bmod s)$ for $t = 0..n_b-1$;
2. **gather** $K_b = \text{k\_flat}[\sigma]$, $V_b = \text{v\_flat}[\sigma]$ (shape $(n_b, H, D_h)$);
3. ordinary attention of $q_b$ over $K_b, V_b$.

**Why it equals contiguous attention.** Step 2 reconstructs, row for row, exactly the matrix a contiguous cache would hold (the slot map is a bijection from logical positions to the slots written for them), and attention is a function of that matrix only. The decode query is the *last* position, so no causal mask is needed. Real kernels fuse the gather into the attention loop (reading block by block) instead of materialising $K_b$.
'''),
    ex(r'''
def write_kv(k_cache, v_cache, slots, k, v):
    """In-place scatter. k_cache, v_cache: (num_blocks, block_size, H, Dh); slots: (n,) long flat slot ids
    (block * block_size + offset); k, v: (n, H, Dh). After the call, the token for slots[i] holds k[i], v[i]."""
    # TODO
    raise NotImplementedError


def paged_attention(q, k_cache, v_cache, block_tables, context_lens):
    """Single-query (decode) attention over a paged cache.
    q: (B, H, Dh); block_tables: list of B lists of physical block ids; context_lens: list of B ints (>= 1).
    Sequence b attends to its tokens 0..context_lens[b]-1 (token t is in block block_tables[b][t // block_size]
    at offset t % block_size), with scale 1/sqrt(Dh). Returns (B, H, Dh)."""
    # TODO
    raise NotImplementedError
''', r'''
def write_kv(k_cache, v_cache, slots, k, v):
    """In-place scatter. k_cache, v_cache: (num_blocks, block_size, H, Dh); slots: (n,) long flat slot ids
    (block * block_size + offset); k, v: (n, H, Dh). After the call, the token for slots[i] holds k[i], v[i]."""
    nb, bs, H, Dh = k_cache.shape
    k_cache.view(nb * bs, H, Dh)[slots] = k
    v_cache.view(nb * bs, H, Dh)[slots] = v


def paged_attention(q, k_cache, v_cache, block_tables, context_lens):
    """Single-query (decode) attention over a paged cache.
    q: (B, H, Dh); block_tables: list of B lists of physical block ids; context_lens: list of B ints (>= 1).
    Sequence b attends to its tokens 0..context_lens[b]-1 (token t is in block block_tables[b][t // block_size]
    at offset t % block_size), with scale 1/sqrt(Dh). Returns (B, H, Dh)."""
    nb, bs, H, Dh = k_cache.shape
    k_flat = k_cache.reshape(nb * bs, H, Dh)
    v_flat = v_cache.reshape(nb * bs, H, Dh)
    out = torch.empty_like(q)
    for b in range(q.shape[0]):
        t = torch.arange(int(context_lens[b]))
        table = torch.as_tensor(block_tables[b], dtype=torch.long)
        slots = table[t // bs] * bs + t % bs
        K, Vv = k_flat[slots], v_flat[slots]                          # (n, H, Dh)
        scores = torch.einsum("hd,nhd->hn", q[b], K) / math.sqrt(Dh)
        out[b] = torch.einsum("hn,nhd->hd", torch.softmax(scores, dim=-1), Vv)
    return out
'''),
    code(r'''
# tests: paged attention == contiguous attention (block placement chosen independently of PagedKVCache)
g = torch.Generator().manual_seed(0)
H, Dh, bs, nblocks = 2, 8, 4, 12
lens = [5, 9, 1]
Ks = [torch.randn(n, H, Dh, generator=g, dtype=torch.float64) for n in lens]
Vs = [torch.randn(n, H, Dh, generator=g, dtype=torch.float64) for n in lens]
q = torch.randn(3, H, Dh, generator=g, dtype=torch.float64)
kc = torch.zeros(nblocks, bs, H, Dh, dtype=torch.float64); vc = torch.zeros_like(kc)
perm = torch.randperm(nblocks, generator=g).tolist()            # scattered physical blocks
tables, nxt = [], 0
for n, K, Vv in zip(lens, Ks, Vs):
    nb_ = -(-n // bs)
    tables.append(perm[nxt:nxt + nb_]); nxt += nb_
    t = torch.arange(n)
    write_kv(kc, vc, torch.tensor(tables[-1])[t // bs] * bs + t % bs, K, Vv)
assert_close(kc.view(-1, H, Dh)[tables[1][2] * bs], Ks[1][8])    # token 8 of seq 1 is at offset 0 of its 3rd block
out = paged_attention(q, kc, vc, tables, lens)
for b in range(3):
    ref = F.scaled_dot_product_attention(q[b][:, None], Ks[b].transpose(0, 1), Vs[b].transpose(0, 1))[:, 0]
    assert_close(out[b], ref)
# garbage in unused slots must not matter
kc2 = kc.clone(); used = torch.zeros(nblocks * bs, dtype=torch.bool)
for n, tb in zip(lens, tables):
    t = torch.arange(n); used[torch.tensor(tb)[t // bs] * bs + t % bs] = True
kc2.view(-1, H, Dh)[~used] = 1e6
assert_close(paged_attention(q, kc2, vc, tables, lens), out)
print("✅ write_kv / paged_attention")
'''),
    md(r'''
### ⚠️ Common pitfalls (allocator)
- Allocating on `len % block_size == 1` (off by one) or allocating before checking whether the last block has room.
- Mutating the block table *before* the allocation that may fail (a failed append leaves a half-updated sequence).
- Returning blocks to the free list while another sequence still references them (no reference counts) → two sequences silently overwrite each other's KV.
- Preempting the oldest sequence (starvation: long requests never finish) or preempting a sequence that was already extended this step.
- In the kernel, computing slots with the *logical* block index instead of looking it up in the block table.

> 🗣️ **How to say it in the interview**: "I'd manage the cache like virtual memory: fixed-size blocks of, say, sixteen tokens, a free list, and a block table per sequence. A sequence allocates a block only when it crosses a block boundary, so the waste is at most one partially filled block per sequence — on average half a block — and there's no external fragmentation because blocks are interchangeable. If a decode step runs out of blocks, I preempt the most recently admitted sequence, free its blocks and requeue it for recomputation. The attention kernel gathers keys and values through the block table, which gives exactly the same result as a contiguous cache."
'''),

    # ================================================================== 3. sharing
    md(r'''
## 3. "Now share memory": copy-on-write and prefix caching

**Follow-up 1:** *"Users often request n samples for the same prompt, and most requests start with the same long system prompt. Avoid storing the same KV twice."*

### 3.1 Copy-on-write forking (parallel sampling, beam search)
**Observation.** Two sequences with the same token prefix have identical KV for that prefix (KV at position $t$ depends only on tokens $\le t$; Chapter 13 §5.3). So $n$ samples of one prompt can share the prompt's blocks.

**Fork.** The child copies the parent's block table and increments the refcount of every block. No KV is copied.

**Write rule.** Before writing token $t$ into block $\beta$:
1. if $t \bmod s = 0$, a fresh block is allocated anyway — no sharing issue;
2. else if $\text{refcount}(\beta) = 1$, write in place;
3. else ($\beta$ is shared and partially filled): allocate $\beta'$, **copy** the $t \bmod s$ existing token slots of $\beta$ into $\beta'$, replace $\beta$ by $\beta'$ in *this* sequence's table, decref $\beta$, then write into $\beta'$.
Full blocks are never written again, so they stay shared forever. **Memory for $n$ samples** of a $P$-token prompt that each generate $G$ tokens: about $\lceil P/s\rceil + n\lceil G/s\rceil$ blocks (plus at most $n$ copied partial blocks), versus $n\lceil (P+G)/s\rceil$ without sharing.

The `copy` returned by `append_token` is the pair `(src_block, dst_block)` that the engine must apply to the physical tensors (`k_cache[dst] = k_cache[src]`) before the attention kernel writes the new token.
'''),
    ex(r'''
class ForkablePagedKVCache(PagedKVCache):
    """PagedKVCache with copy-on-write sharing.
    fork(parent_id, child_id): the child gets the parent's length and a copy of its block table; every block's
        refcount is incremented (no data copied).
    append_token(seq_id) -> (slot, copy): as in the base class, except when the sequence's last block is shared
        (refcount > 1) and not full: allocate a new block, decref the old one, replace it in THIS sequence's table,
        and return copy = (old_block, new_block) (the engine copies the old block's contents). Otherwise copy is None.
        On OutOfBlocks the state is unchanged.
    can_append(seq_id): must account for a copy-on-write allocation."""
    def fork(self, parent_id, child_id):
        # TODO
        raise NotImplementedError

    def append_token(self, seq_id):
        raise NotImplementedError  # TODO

    def can_append(self, seq_id):
        raise NotImplementedError  # TODO
''', r'''
class ForkablePagedKVCache(PagedKVCache):
    """PagedKVCache with copy-on-write sharing.
    fork(parent_id, child_id): the child gets the parent's length and a copy of its block table; every block's
        refcount is incremented (no data copied).
    append_token(seq_id) -> (slot, copy): as in the base class, except when the sequence's last block is shared
        (refcount > 1) and not full: allocate a new block, decref the old one, replace it in THIS sequence's table,
        and return copy = (old_block, new_block) (the engine copies the old block's contents). Otherwise copy is None.
        On OutOfBlocks the state is unchanged.
    can_append(seq_id): must account for a copy-on-write allocation."""
    def fork(self, parent_id, child_id):
        assert child_id not in self._tables
        table = list(self._tables[parent_id])
        for b in table:
            self.allocator.incref(b)
        self._tables[child_id] = table
        self._lens[child_id] = self._lens[parent_id]

    def _needs_cow(self, seq_id):
        n = self._lens[seq_id]
        return n % self.block_size != 0 and self.allocator.refcount(self._tables[seq_id][-1]) > 1

    def append_token(self, seq_id):
        if not self._needs_cow(seq_id):
            return super().append_token(seq_id)
        n = self._lens[seq_id]
        old = self._tables[seq_id][-1]
        new = self.allocator.allocate()                  # may raise; nothing changed yet
        self.allocator.decref(old)
        self._tables[seq_id][-1] = new
        self._lens[seq_id] = n + 1
        return new * self.block_size + n % self.block_size, (old, new)

    def can_append(self, seq_id):
        if self._needs_cow(seq_id):
            return self.allocator.num_free > 0
        return super().can_append(seq_id)
'''),
    code(r'''
# tests: copy-on-write (metadata)
c = ForkablePagedKVCache(num_blocks=8, block_size=4)
c.add_sequence("p")
for _ in range(6):
    c.append_token("p")                                     # blocks: [full, half-full]
c.fork("p", "c1"); c.fork("p", "c2")
assert c.block_table("c1") == c.block_table("p") and c.seq_len("c2") == 6
assert c.num_free_blocks() == 6, "fork must not allocate"
full, half = c.block_table("p")
assert c.allocator.refcount(full) == 3 and c.allocator.refcount(half) == 3
slot, cp = c.append_token("c1")
assert cp is not None and cp[0] == half and cp[1] != half and slot == cp[1] * 4 + 2
assert c.block_table("c1")[0] == full and c.allocator.refcount(half) == 2
slot, cp = c.append_token("c1"); assert cp is None          # c1 now owns its last block
slot, cp = c.append_token("c2"); assert cp is not None and cp[0] == half
slot, cp = c.append_token("p"); assert cp is None and slot == half * 4 + 2   # p is now the only owner of `half`
assert c.allocator.refcount(full) == 3 and c.num_free_blocks() == 4
for s in ["p", "c1", "c2"]:
    c.free_sequence(s)
assert c.num_free_blocks() == 8
# out of blocks during a copy-on-write leaves the state unchanged
c = ForkablePagedKVCache(2, 4); c.add_sequence("p"); c.append_token("p"); c.fork("p", "q"); c.add_sequence("r"); c.append_token("r")
assert not c.can_append("q") and _raises(OutOfBlocks, c.append_token, "q")
assert c.seq_len("q") == 1 and c.block_table("q") == c.block_table("p")
print("✅ ForkablePagedKVCache (metadata)")
'''),
    code(r'''
# tests: copy-on-write end to end with real tensors -- parallel sampling of 3 continuations of one prompt
g = torch.Generator().manual_seed(3)
H, Dh, bs = 2, 4, 4
kc = torch.zeros(10, bs, H, Dh, dtype=torch.float64); vc = torch.zeros_like(kc)
cache = ForkablePagedKVCache(10, bs)
logical = {}                                                  # contiguous reference per sequence


def append(seq, k, v):
    slot, cp = cache.append_token(seq)
    if cp is not None:                                        # the engine applies the copy first
        kc[cp[1]] = kc[cp[0]]; vc[cp[1]] = vc[cp[0]]
    write_kv(kc, vc, torch.tensor([slot]), k[None], v[None])
    K, Vv = logical[seq]
    logical[seq] = (torch.cat([K, k[None]]), torch.cat([Vv, v[None]]))

cache.add_sequence("p"); logical["p"] = (torch.zeros(0, H, Dh, dtype=torch.float64),) * 2
for _ in range(6):
    append("p", torch.randn(H, Dh, generator=g, dtype=torch.float64), torch.randn(H, Dh, generator=g, dtype=torch.float64))
for child in ["s1", "s2", "s3"]:
    cache.fork("p", child); logical[child] = logical["p"]
for step in range(5):
    for child in ["s1", "s2", "s3"]:                          # each sample appends different tokens
        append(child, torch.randn(H, Dh, generator=g, dtype=torch.float64), torch.randn(H, Dh, generator=g, dtype=torch.float64))
seqs = ["p", "s1", "s2", "s3"]
q = torch.randn(4, H, Dh, generator=g, dtype=torch.float64)
out = paged_attention(q, kc, vc, [cache.block_table(s) for s in seqs], [cache.seq_len(s) for s in seqs])
for i, s in enumerate(seqs):
    K, Vv = logical[s]
    ref = F.scaled_dot_product_attention(q[i][:, None], K.transpose(0, 1), Vv.transpose(0, 1))[:, 0]
    assert_close(out[i], ref, msg=s)
print("blocks used with sharing:", 10 - cache.num_free_blocks(), "| without sharing:", 1 * 2 + 3 * 3)
print("✅ copy-on-write end to end")
'''),
    md(r'''
### 3.2 Prefix caching with chained block hashes
Across *different requests*, we want to find out whether a prompt's KV has already been computed. Index cached blocks by content:

$$h_0 = \mathrm{hash}(\varnothing,\ \text{tokens}_{0..s-1}),\qquad h_i = \mathrm{hash}(h_{i-1},\ \text{tokens}_{is..is+s-1}).$$

1. **Why chain the previous hash.** KV at position $t$ depends on *all* tokens $\le t$, not only on the tokens in its block. Two prompts can contain the same 16 tokens in block 3 but differ in block 0; their block-3 KV differs. Including $h_{i-1}$ makes $h_i$ a fingerprint of the **whole prefix** $\text{tokens}_{0..(i+1)s-1}$, so equal hashes ⇔ equal prefixes (up to hash collisions; production systems use a cryptographic hash).
2. **Only full blocks are hashed**: a partial block's contents will still change.
3. **Lookup** walks $h_0, h_1, \dots$ and stops at the first miss: by (1), if $h_i$ is missing, no $h_j$ with $j>i$ can be a valid hit for this prompt.
4. **Hit rate** $=\dfrac{\text{prompt tokens served from cache}}{\text{prompt tokens requested}}$. Every hit token is prefill compute (and time-to-first-token) saved.

### 3.3 Keeping freed blocks: LRU eviction
When a request finishes, its full, hashed blocks need not be discarded: keep them, with refcount 0, in an **evictable** set, still findable by hash. A new allocation takes a truly free block if one exists, and otherwise **evicts** the least-recently-used evictable block (removing its hash entry). A hit on an evictable block revives it (refcount 1, removed from the evictable set). When a sequence is freed, push its blocks **tail first** (last block first): the tail of a prefix is then evicted before its head, which keeps shorter, more widely shared prefixes alive (a tail is useless without its head, by point 3 above).

**Capacity check before mutating.** A request needing $n$ blocks of which $h$ are hits can proceed iff $n - h \le |\text{free}| + |\text{evictable}| - |\text{evictable hits}|$: reviving an evictable hit removes it from the pool we could evict from.
'''),
    ex(r'''
def block_hashes(tokens, block_size):
    """Chained hashes of the FULL blocks of `tokens` (list of ints): h_i = hash((h_{i-1}, tuple(block_i))),
    with h_{-1} = None. Returns a list of len(tokens) // block_size hashable values.
    (Tests only check equality/inequality properties, not the exact hash values.)"""
    # TODO
    raise NotImplementedError
''', r'''
def block_hashes(tokens, block_size):
    """Chained hashes of the FULL blocks of `tokens` (list of ints): h_i = hash((h_{i-1}, tuple(block_i))),
    with h_{-1} = None. Returns a list of len(tokens) // block_size hashable values.
    (Tests only check equality/inequality properties, not the exact hash values.)"""
    out, prev = [], None
    for i in range(len(tokens) // block_size):
        prev = hash((prev, tuple(tokens[i * block_size:(i + 1) * block_size])))
        out.append(prev)
    return out
'''),
    code(r'''
# tests: block_hashes
a = list(range(10))
ha = block_hashes(a, 4)
assert len(ha) == 2 and len(block_hashes(a[:3], 4)) == 0               # partial blocks are not hashed
assert block_hashes(a + [77], 4) == ha                                   # extending a partial block changes nothing
b = a.copy(); b[5] = 99
hb = block_hashes(b, 4)
assert hb[0] == ha[0] and hb[1] != ha[1]                                 # only blocks at/after the change differ
c_ = [42] + a[1:]
hc = block_hashes(c_, 4)
assert hc[0] != ha[0] and hc[1] != ha[1], "same block-1 tokens after a different prefix must hash differently"
assert block_hashes([1, 2, 3, 4, 1, 2, 3, 4], 4)[0] != block_hashes([1, 2, 3, 4, 1, 2, 3, 4], 4)[1]
print("✅ block_hashes")
'''),
    ex(r'''
class PrefixCache:
    """Prompt-block manager with prefix caching and LRU eviction.
    __init__(num_blocks, block_size).
    allocate(seq_id, tokens) -> int: give the prompt `tokens` a block table of ceil(len/block_size) blocks.
        Walk block_hashes(tokens) in order and reuse cached blocks until the first miss (incref; a reused block with
        refcount 0 leaves the evictable set). Every other block comes from the free blocks, or, if none is free, by
        evicting the least-recently-used evictable block (its hash entry is removed). Newly filled FULL blocks are
        registered under their hash. Returns the number of cached tokens reused (= block_size * number of hits).
        If free + evictable (excluding reused ones) blocks are insufficient, raise OutOfBlocks with NO state change.
    free(seq_id): decref the sequence's blocks, visiting its table from LAST to FIRST; a block reaching refcount 0
        becomes evictable (most recently used) if it has a hash, otherwise free.
    block_table(seq_id) -> list[int];  num_available_blocks() -> free + evictable count;
    hit_rate() -> reused prompt tokens / all prompt tokens passed to successful allocate calls (0.0 if none)."""
    def __init__(self, num_blocks, block_size):
        # TODO
        raise NotImplementedError

    def allocate(self, seq_id, tokens):
        raise NotImplementedError  # TODO

    def free(self, seq_id):
        raise NotImplementedError  # TODO

    def block_table(self, seq_id):
        raise NotImplementedError  # TODO

    def num_available_blocks(self):
        raise NotImplementedError  # TODO

    def hit_rate(self):
        raise NotImplementedError  # TODO
''', r'''
class PrefixCache:
    """Prompt-block manager with prefix caching and LRU eviction.
    __init__(num_blocks, block_size).
    allocate(seq_id, tokens) -> int: give the prompt `tokens` a block table of ceil(len/block_size) blocks.
        Walk block_hashes(tokens) in order and reuse cached blocks until the first miss (incref; a reused block with
        refcount 0 leaves the evictable set). Every other block comes from the free blocks, or, if none is free, by
        evicting the least-recently-used evictable block (its hash entry is removed). Newly filled FULL blocks are
        registered under their hash. Returns the number of cached tokens reused (= block_size * number of hits).
        If free + evictable (excluding reused ones) blocks are insufficient, raise OutOfBlocks with NO state change.
    free(seq_id): decref the sequence's blocks, visiting its table from LAST to FIRST; a block reaching refcount 0
        becomes evictable (most recently used) if it has a hash, otherwise free.
    block_table(seq_id) -> list[int];  num_available_blocks() -> free + evictable count;
    hit_rate() -> reused prompt tokens / all prompt tokens passed to successful allocate calls (0.0 if none)."""
    def __init__(self, num_blocks, block_size):
        self.block_size = block_size
        self._free = deque(range(num_blocks))
        self._ref = [0] * num_blocks
        self._by_hash = {}                    # hash -> block
        self._hash_of = {}                    # block -> hash
        self._evictable = OrderedDict()       # block -> None, least recently used first
        self._tables = {}
        self._hit_tokens = 0
        self._prompt_tokens = 0

    def _take_block(self):
        if self._free:
            return self._free.popleft()
        b, _ = self._evictable.popitem(last=False)          # evict LRU
        del self._by_hash[self._hash_of.pop(b)]
        return b

    def allocate(self, seq_id, tokens):
        assert seq_id not in self._tables
        hashes = block_hashes(tokens, self.block_size)
        n_blocks = -(-len(tokens) // self.block_size)
        hits = []
        for h in hashes:
            b = self._by_hash.get(h)
            if b is None:
                break
            hits.append(b)
        revived = sum(1 for b in hits if b in self._evictable)
        if n_blocks - len(hits) > len(self._free) + len(self._evictable) - revived:
            raise OutOfBlocks("not enough KV blocks for this prompt")
        table = []
        for b in hits:
            if self._ref[b] == 0:
                del self._evictable[b]
            self._ref[b] += 1
            table.append(b)
        for i in range(len(hits), n_blocks):
            b = self._take_block()
            self._ref[b] = 1
            table.append(b)
            if i < len(hashes) and hashes[i] not in self._by_hash:
                self._by_hash[hashes[i]] = b
                self._hash_of[b] = hashes[i]
        self._tables[seq_id] = table
        self._hit_tokens += len(hits) * self.block_size
        self._prompt_tokens += len(tokens)
        return len(hits) * self.block_size

    def free(self, seq_id):
        for b in reversed(self._tables.pop(seq_id)):
            self._ref[b] -= 1
            if self._ref[b] == 0:
                if b in self._hash_of:
                    self._evictable[b] = None
                else:
                    self._free.append(b)

    def block_table(self, seq_id):
        return list(self._tables[seq_id])

    def num_available_blocks(self):
        return len(self._free) + len(self._evictable)

    def hit_rate(self):
        return self._hit_tokens / self._prompt_tokens if self._prompt_tokens else 0.0
'''),
    code(r'''
# tests: PrefixCache
pc = PrefixCache(num_blocks=6, block_size=4)
A = list(range(10))                                         # 2 full blocks + 1 partial
assert pc.allocate("a", A) == 0
assert pc.allocate("b", A[:8] + [99, 98]) == 8              # shares the two full blocks
ta, tb = pc.block_table("a"), pc.block_table("b")
assert ta[:2] == tb[:2] and ta[2] != tb[2] and pc.num_available_blocks() == 2
assert_close(pc.hit_rate(), 8 / 20)
pc.free("a"); pc.free("b")
assert pc.num_available_blocks() == 6
assert pc.allocate("c", A) == 8 and pc.block_table("c")[:2] == ta[:2]   # cached blocks survive their owners
pc.free("c")
# LRU eviction, tail first: 6 blocks total, 2 evictable (A's blocks); a 5-block prompt forces one eviction
assert pc.allocate("d", list(range(100, 120))) == 0
pc.free("d")
assert pc.allocate("e", A) == 4, "the tail block of A must be evicted before its head"
pc.free("e")
# OutOfBlocks leaves the state unchanged
before = pc.num_available_blocks()
assert _raises(OutOfBlocks, pc.allocate, "big", list(range(1000, 1100)))
assert pc.num_available_blocks() == before and pc.allocate("f", A[:8]) == 8
# a workload with a shared system prompt: hit rate approaches (system prompt / total prompt) length
pc = PrefixCache(num_blocks=200, block_size=16)
rng = random.Random(0)
system = [rng.randrange(1000) for _ in range(96)]
for i in range(20):
    user = [rng.randrange(1000) for _ in range(32)]
    pc.allocate(i, system + user)
    pc.free(i)
print(f"hit rate with a shared 96-token system prompt: {pc.hit_rate():.4f} (expected 19*96/(20*128) = {19 * 96 / (20 * 128):.4f})")
assert_close(pc.hit_rate(), 19 * 96 / (20 * 128))
print("✅ PrefixCache")
'''),
    md(r'''
### ⚠️ Common pitfalls (sharing)
- Hashing a block's tokens without the previous block's hash: two prompts with the same block contents at the same position but different earlier tokens would share (wrong) KV.
- Hashing the partial last block, then appending to it: the cached content no longer matches its hash.
- Continuing the lookup after the first miss (a "hit" later in the chain cannot be used without the blocks before it).
- Freeing cached blocks immediately (no reuse across requests), or evicting a block that still has references.
- Copy-on-write that copies the whole sequence instead of only the shared, partially filled last block; or that forgets to decref the old block (leak).

> 🗣️ **How to say it in the interview**: "KV at a position depends on the whole prefix, so I key cached blocks by a chained hash — each block's hash includes the previous block's hash — and only full blocks are cached. A new prompt walks its hashes and reuses blocks until the first miss, which skips that part of the prefill. Finished requests leave their blocks in an LRU pool with refcount zero; I evict from that pool only when the free list is empty, tail blocks first. For parallel sampling, children share the prompt's blocks by reference count and only copy the partially filled last block when they first write to it."
'''),

    # ================================================================== 4. scheduling
    md(r'''
## 4. "Now schedule requests": batching policies and their metrics

**Follow-up 2:** *"Requests arrive over time with different prompt and output lengths. Write the scheduler, and tell me how you'd measure it."*

### 4.1 Model, metrics and notation
A request $r$ has an arrival time $a_r$, a prompt of $P_r$ tokens and an output of $O_r \ge 1$ tokens. The engine runs **steps**. In one step, a request is either **prefilled** (its prompt — or a chunk of it, §4.4 — is processed; when the prompt completes, the step produces its **first** output token) or **decoded** (it produces one more token). A step's duration comes from an injected **cost model** $c(p, d)$, where $p$ = prefill tokens and $d$ = decode sequences in the step. Our default reflects §1.3: a fixed cost for reading the weights, plus a per-prefill-token cost (compute-bound), plus a small per-sequence cost (KV reads):
$$c(p, d) = 5 + 0.02\,p + 0.05\,d \ \text{ms}.$$
Tokens produced in a step become available at the step's **end**. Per request, with $f_r$ = time of the first token and $e_r$ = time of the last:
- **TTFT** (time to first token) $= f_r - a_r$;
- **TPOT** (time per output token) $= (e_r - f_r)/(O_r - 1)$, defined for $O_r > 1$;
- **E2E latency** $= e_r - a_r$;
- **Throughput** $= \sum_r O_r \big/ (\max_r e_r - \min_r a_r)$ output tokens per ms.
'''),
    code(r'''
Request = namedtuple("Request", "rid arrival prompt_len output_len")


def step_cost(prefill_tokens, num_decode):
    """Simulated duration (ms) of one engine step."""
    return 5.0 + 0.02 * prefill_tokens + 0.05 * num_decode


def make_workload(n, seed=0, mean_gap=2.0):
    """Deterministic mixed workload: Poisson-like arrivals, prompts 16..256 tokens,
    80% short outputs (1..32 tokens) and 20% long outputs (100..300 tokens)."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for i in range(n):
        t += rng.expovariate(1.0 / mean_gap)
        o = rng.randint(1, 32) if rng.random() < 0.8 else rng.randint(100, 300)
        out.append(Request(i, round(t, 3), rng.randint(16, 256), o))
    return out


workload = make_workload(120, seed=0, mean_gap=20.0)   # offered load close to the engine's capacity
print(workload[:3])
'''),
    ex(r'''
def compute_metrics(requests, records):
    """requests: list of Request; records: {rid: (first_token_time, finish_time)}.
    Returns {"throughput": sum(output_len) / (max finish - min arrival),
             "mean_ttft": mean(first - arrival), "mean_tpot": mean over requests with output_len > 1 of
             (finish - first) / (output_len - 1)  (0.0 if there are none), "mean_e2e": mean(finish - arrival)}."""
    # TODO
    raise NotImplementedError
''', r'''
def compute_metrics(requests, records):
    """requests: list of Request; records: {rid: (first_token_time, finish_time)}.
    Returns {"throughput": sum(output_len) / (max finish - min arrival),
             "mean_ttft": mean(first - arrival), "mean_tpot": mean over requests with output_len > 1 of
             (finish - first) / (output_len - 1)  (0.0 if there are none), "mean_e2e": mean(finish - arrival)}."""
    n = len(requests)
    total = sum(r.output_len for r in requests)
    span = max(records[r.rid][1] for r in requests) - min(r.arrival for r in requests)
    ttft = sum(records[r.rid][0] - r.arrival for r in requests) / n
    e2e = sum(records[r.rid][1] - r.arrival for r in requests) / n
    multi = [r for r in requests if r.output_len > 1]
    tpot = (sum((records[r.rid][1] - records[r.rid][0]) / (r.output_len - 1) for r in multi) / len(multi)
            if multi else 0.0)
    return {"throughput": total / span, "mean_ttft": ttft, "mean_tpot": tpot, "mean_e2e": e2e}
'''),
    code(r'''
# tests: compute_metrics
reqs = [Request(0, 0.0, 4, 3), Request(1, 0.0, 4, 1), Request(2, 1.0, 2, 2)]
recs = {0: (1.0, 3.0), 1: (1.0, 1.0), 2: (2.0, 3.0)}
m = compute_metrics(reqs, recs)
assert_close(m, {"throughput": 6 / 3.0, "mean_ttft": (1 + 1 + 1) / 3, "mean_tpot": (1.0 + 1.0) / 2,
                 "mean_e2e": (3 + 1 + 2) / 3})
assert compute_metrics([Request(0, 2.0, 1, 1)], {0: (3.0, 3.0)})["mean_tpot"] == 0.0
print("✅ compute_metrics")
'''),
    md(r'''
### 4.2 Static batching
**Policy.** When the engine is idle, take up to $B$ already-arrived requests in arrival order (if none has arrived, jump the clock to the next arrival; never wait to fill the batch). Run **one prefill step** for all of them, then **decode steps until the longest finishes**; only then start the next batch. A static batch is a fixed rectangle: finished members are padding but still computed, so every decode step is charged $d = $ batch size.

**Specification (exact).** Steps are recorded as tuples `(start, end, prefill_tokens, num_decode, num_prefill_seqs)`.
- Prefill step: `prefill_tokens` $= \sum P_r$ over the batch, `num_decode` $=0$, `num_prefill_seqs` = batch size; every member gets its first token at the step's end (members with $O_r = 1$ finish there).
- Decode steps: `prefill_tokens` $=0$, `num_decode` = batch size, `num_prefill_seqs` $=0$; every unfinished member gets one token at the step's end.

**The utilisation argument (why this wastes throughput).** A batch with output lengths $O_1..O_B$ runs $\max_i O_i - 1$ decode steps of $B$ slots each, of which only $\sum_i (O_i - 1)$ slot-steps are useful:
$$U_{\text{static}} = \frac{\sum_i (O_i-1)}{B(\max_i O_i - 1)} \approx \frac{\overline{O}}{O_{\max}}.$$
For our workload (80% of outputs average 16.5 tokens, 20% average 200), a batch of 16 almost surely contains a long request, so $\overline O \approx 0.8\cdot16.5 + 0.2\cdot200 = 53$ against $O_{\max} \approx 250$: about **20%** of decode slots do useful work. Since a decode step's cost is dominated by the fixed weight read (§1.3), throughput is proportional to useful slots per step — static batching throws away ~80% of it. Requests that arrive during a batch also wait for the whole batch to finish (head-of-line blocking), inflating TTFT.
'''),
    ex(r'''
def simulate_static(requests, batch_size, cost=step_cost):
    """Static batching simulator (spec in 4.2). Clock starts at 0.0. Requests are taken in (arrival, rid) order.
    Returns {"records": {rid: (first_token_time, finish_time)},
             "steps": [(start, end, prefill_tokens, num_decode, num_prefill_seqs), ...]}."""
    # TODO
    raise NotImplementedError
''', r'''
def simulate_static(requests, batch_size, cost=step_cost):
    """Static batching simulator (spec in 4.2). Clock starts at 0.0. Requests are taken in (arrival, rid) order.
    Returns {"records": {rid: (first_token_time, finish_time)},
             "steps": [(start, end, prefill_tokens, num_decode, num_prefill_seqs), ...]}."""
    waiting = deque(sorted(requests, key=lambda r: (r.arrival, r.rid)))
    records, steps, t = {}, [], 0.0
    while waiting:
        if waiting[0].arrival > t:
            t = waiting[0].arrival
        batch = []
        while waiting and waiting[0].arrival <= t and len(batch) < batch_size:
            batch.append(waiting.popleft())
        p = sum(r.prompt_len for r in batch)
        end = t + cost(p, 0)
        steps.append((t, end, p, 0, len(batch)))
        made = {r.rid: 1 for r in batch}
        first = {r.rid: end for r in batch}
        for r in batch:
            if r.output_len == 1:
                records[r.rid] = (end, end)
        t = end
        while any(made[r.rid] < r.output_len for r in batch):
            end = t + cost(0, len(batch))
            steps.append((t, end, 0, len(batch), 0))
            for r in batch:
                if made[r.rid] < r.output_len:
                    made[r.rid] += 1
                    if made[r.rid] == r.output_len:
                        records[r.rid] = (first[r.rid], end)
            t = end
    return {"records": records, "steps": steps}
'''),
    code(r'''
# tests: simulate_static (hand example with unit-cost steps)
unit = lambda p, d: 1.0
reqs = [Request("A", 0.0, 4, 3), Request("B", 0.0, 4, 1), Request("C", 1.0, 2, 2)]
res = simulate_static(reqs, batch_size=2, cost=unit)
assert_close(res["records"], {"A": (1.0, 3.0), "B": (1.0, 1.0), "C": (4.0, 5.0)})
assert same_values(res["steps"], [(0.0, 1.0, 8, 0, 2), (1.0, 2.0, 0, 2, 0), (2.0, 3.0, 0, 2, 0),
                                  (3.0, 4.0, 2, 0, 1), (4.0, 5.0, 0, 1, 0)])
# idle engine jumps to the next arrival; cost model is used
res = simulate_static([Request(0, 10.0, 100, 2)], 4)
assert_close(res["records"][0], (10.0 + step_cost(100, 0), 10.0 + step_cost(100, 0) + step_cost(0, 1)))
static_res = simulate_static(workload, batch_size=16)
assert set(static_res["records"]) == {r.rid for r in workload}
static_m = compute_metrics(workload, static_res["records"])
print("static:", {k: round(v, 3) for k, v in static_m.items()})
print("✅ simulate_static")
'''),
    md(r'''
### 4.3 Continuous (iteration-level) batching
**Policy.** Scheduling decisions are made **every step**, not every batch:
1. every running request decodes one token (it uses 1 token of the step's budget);
2. then waiting, already-arrived requests are admitted in strict FCFS order while (a) running + admitted $<$ `max_running` and (b) used tokens $+ P_r \le$ `max_tokens_per_step`; admission stops at the first request that does not fit (no skipping ahead — this keeps FCFS fairness and prevents starvation of long prompts);
3. admitted requests are prefilled in this step and produce their first token at its end;
4. a request that produces its last token is **retired at the end of the step**; its slot is reused in the very next step.
If nothing is running and nothing has arrived, the clock jumps to the next arrival. Each step is recorded as `(start, end, prefill_tokens, num_decode, num_prefill_seqs)`. We require every $P_r \le$ `max_tokens_per_step` (§4.4 removes this restriction) and `max_tokens_per_step` $\ge$ `max_running`.

**Why it wins — utilisation.** While the queue is non-empty, a finished request's slot is refilled at the next step, so (up to the admission step itself) every running slot produces a useful token: $U_{\text{cont}} \to 1$ versus $U_{\text{static}} \approx \overline O/O_{\max}$. With step cost $\approx$ constant + small per-sequence term, throughput $\approx \frac{\text{useful tokens per step}}{\text{step time}}$, so the ratio of throughputs approaches $U_{\text{cont}}/U_{\text{static}}$. TTFT also drops: a new request waits for one *step*, not for a whole *batch*. The price is that decode steps that include a prefill are longer, which raises TPOT for the running requests (the "prefill stall") — the motivation for §4.4.

**Termination.** Each step either produces at least one token for a running request or admits the head request (when nothing runs, the head fits because $P_r \le$ budget and `max_running` $\ge 1$), and every request needs finitely many tokens, so the simulation ends with all requests finished.
'''),
    ex(r'''
def simulate_continuous(requests, max_running, max_tokens_per_step, cost=step_cost):
    """Continuous batching simulator (spec in 4.3). Clock starts at 0.0; FCFS order = (arrival, rid).
    Raises ValueError if some prompt_len > max_tokens_per_step or max_tokens_per_step < max_running.
    Returns {"records": {rid: (first_token_time, finish_time)},
             "steps": [(start, end, prefill_tokens, num_decode, num_prefill_seqs), ...]}."""
    # TODO
    raise NotImplementedError
''', r'''
def simulate_continuous(requests, max_running, max_tokens_per_step, cost=step_cost):
    """Continuous batching simulator (spec in 4.3). Clock starts at 0.0; FCFS order = (arrival, rid).
    Raises ValueError if some prompt_len > max_tokens_per_step or max_tokens_per_step < max_running.
    Returns {"records": {rid: (first_token_time, finish_time)},
             "steps": [(start, end, prefill_tokens, num_decode, num_prefill_seqs), ...]}."""
    if max_tokens_per_step < max_running or any(r.prompt_len > max_tokens_per_step for r in requests):
        raise ValueError("every prompt must fit in one step's token budget")
    waiting = deque(sorted(requests, key=lambda r: (r.arrival, r.rid)))
    running = []                                   # [request, tokens produced, first-token time]
    records, steps, t = {}, [], 0.0
    while waiting or running:
        if not running and waiting[0].arrival > t:
            t = waiting[0].arrival
        budget = max_tokens_per_step - len(running)
        admitted = []
        while (waiting and waiting[0].arrival <= t and len(running) + len(admitted) < max_running
               and waiting[0].prompt_len <= budget):
            r = waiting.popleft()
            admitted.append(r)
            budget -= r.prompt_len
        p = sum(r.prompt_len for r in admitted)
        end = t + cost(p, len(running))
        steps.append((t, end, p, len(running), len(admitted)))
        still = []
        for item in running:
            item[1] += 1
            if item[1] == item[0].output_len:
                records[item[0].rid] = (item[2], end)
            else:
                still.append(item)
        for r in admitted:
            if r.output_len == 1:
                records[r.rid] = (end, end)
            else:
                still.append([r, 1, end])
        running = still
        t = end
    return {"records": records, "steps": steps}
'''),
    code(r'''
# tests: simulate_continuous -- hand example, invariants, comparison with static
res = simulate_continuous([Request("A", 0.0, 4, 3), Request("B", 0.0, 4, 1), Request("C", 1.0, 2, 2)],
                          max_running=2, max_tokens_per_step=100, cost=unit)
assert_close(res["records"], {"A": (1.0, 3.0), "B": (1.0, 1.0), "C": (2.0, 3.0)})   # C starts as soon as B retires
assert same_values(res["steps"], [(0.0, 1.0, 8, 0, 2), (1.0, 2.0, 2, 1, 1), (2.0, 3.0, 0, 2, 0)])
assert _raises(ValueError, simulate_continuous, [Request(0, 0.0, 50, 1)], 2, 40)


def check_invariants(reqs, res, max_running, budget):
    recs, steps = res["records"], res["steps"]
    assert set(recs) == {r.rid for r in reqs}, "every request must finish"
    by = {r.rid: r for r in reqs}
    for rid, (first, fin) in recs.items():
        assert by[rid].arrival <= first <= fin
    for (s, e, p, d, npf) in steps:
        assert p + d <= budget, "token budget exceeded"
        assert d + npf <= max_running, "too many running requests"
        assert e > s
    # every request's decode tokens: exactly output_len - 1 steps end in (first, finish]
    for rid, (first, fin) in recs.items():
        n = sum(1 for (s, e, *_ ) in steps if first < e <= fin)
        assert n == by[rid].output_len - 1, (rid, n)
    for a, b in zip(steps, steps[1:]):
        assert b[0] >= a[1] - 1e-9, "steps must not overlap"

cont_res = simulate_continuous(workload, max_running=16, max_tokens_per_step=512)
check_invariants(workload, cont_res, 16, 512)
admit_order = sorted(workload, key=lambda r: cont_res["records"][r.rid][0])
assert [r.rid for r in admit_order] == sorted(r.rid for r in workload), "strict FCFS admission"
cont_m = compute_metrics(workload, cont_res["records"])
print("static    :", {k: round(v, 3) for k, v in static_m.items()})
print("continuous:", {k: round(v, 3) for k, v in cont_m.items()})
assert cont_m["throughput"] >= static_m["throughput"]
assert cont_m["mean_ttft"] < static_m["mean_ttft"] and cont_m["mean_e2e"] < static_m["mean_e2e"]
# a heavier load makes the utilisation gap visible
heavy = make_workload(200, seed=1, mean_gap=0.5)
s_h = compute_metrics(heavy, simulate_static(heavy, 16)["records"])
c_h = compute_metrics(heavy, simulate_continuous(heavy, 16, 512)["records"])
print(f"heavy load throughput: static {s_h['throughput']:.3f} vs continuous {c_h['throughput']:.3f} tokens/ms "
      f"({c_h['throughput'] / s_h['throughput']:.2f}x)")
assert c_h["throughput"] > 1.5 * s_h["throughput"]
print("✅ simulate_continuous")
'''),
    md(r'''
### 4.4 Chunked prefill
**Problem.** With §4.3, a step that admits a 4000-token prompt costs $c(4000, d) = 85$ ms instead of $\approx 6$ ms, and every running request waits that long for its next token: a TPOT spike for everyone, proportional to the longest prompt. And prompts longer than the step budget cannot be admitted at all.

**Idea.** Split prompts into chunks so that every step processes at most `token_budget` tokens: decodes first (1 token each), then the remaining budget is filled with prefill chunks — continuing partially prefilled requests first (admission order), then admitting new ones (FCFS, while running $<$ `max_running`), each taking $\min(\text{remaining prompt}, \text{remaining budget})$ tokens.

**Output equivalence.** Prefilling tokens $[0, C)$, then $[C, 2C)$ with the cache of the first chunk, etc., produces exactly the KV and logits of a one-shot prefill: by the causality lemma (Chapter 13 §5.3), the hidden state at position $t$ depends only on tokens $\le t$, all of which are either in the current chunk (handled by the causal mask *with offset*, queries at absolute positions $C_0..C_0+C-1$) or in the cache. The only requirement is that each chunk uses the correct **absolute positions** and attends to all earlier keys.

**Latency bound.** Every step has $p + d \le$ `token_budget`, so its duration is at most $\max_{p+d\le \text{budget}} c(p, d)$; for our linear cost, $\le 5 + 0.02\cdot\text{budget}$. Hence the gap between consecutive tokens of any decoding request is bounded *independently of prompt lengths*. The cost: a long prompt's TTFT grows (it is spread over several steps), and each chunk re-reads the cached KV of earlier chunks.
'''),
    code(r'''
class TinyCausalLM(nn.Module):
    """A 1-layer causal LM with a KV-cache interface (used to test chunked prefill).
    forward(ids (T,) long, past=None or (k, v) each (H, P, Dh), start_pos=int) -> (logits (T, V), (k, v) each (H, P+T, Dh)).
    start_pos must equal the cached length P (it is the absolute position of ids[0])."""
    def __init__(self, vocab=40, d=32, heads=4, max_len=128):
        super().__init__()
        self.h = heads
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.qkv, self.out, self.head = nn.Linear(d, 3 * d), nn.Linear(d, d), nn.Linear(d, vocab)

    def forward(self, ids, past=None, start_pos=0):
        P = 0 if past is None else past[0].shape[1]
        assert start_pos == P, f"start_pos ({start_pos}) must equal the cached length ({P})"
        T, d = ids.shape[0], self.emb.embedding_dim
        x = self.emb(ids) + self.pos(torch.arange(start_pos, start_pos + T))
        q, k, v = (t.view(T, self.h, d // self.h).transpose(0, 1) for t in self.qkv(x).split(d, -1))
        if past is not None:
            k, v = torch.cat([past[0], k], 1), torch.cat([past[1], v], 1)
        allowed = torch.arange(P + T)[None, :] <= torch.arange(P, P + T)[:, None]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.out(y.transpose(0, 1).reshape(T, d))
        return self.head(x), (k, v)
'''),
    ex(r'''
def chunked_prefill_logits(model, ids, chunk_size):
    """Prefill `ids` (1-D long tensor) through `model` (TinyCausalLM interface) in consecutive chunks of at most
    chunk_size tokens, carrying the KV cache and the correct start_pos.
    Returns (logits (T, V), cache) equal to model(ids) up to floating-point error."""
    # TODO
    raise NotImplementedError
''', r'''
def chunked_prefill_logits(model, ids, chunk_size):
    """Prefill `ids` (1-D long tensor) through `model` (TinyCausalLM interface) in consecutive chunks of at most
    chunk_size tokens, carrying the KV cache and the correct start_pos.
    Returns (logits (T, V), cache) equal to model(ids) up to floating-point error."""
    cache, outs = None, []
    for start in range(0, ids.shape[0], chunk_size):
        logits, cache = model(ids[start:start + chunk_size], past=cache, start_pos=start)
        outs.append(logits)
    return torch.cat(outs, dim=0), cache
'''),
    code(r'''
# tests: chunked prefill == one-shot prefill (logits, cache, and the next decode step)
torch.manual_seed(0)
tiny = TinyCausalLM().double()
ids = torch.randint(0, 40, (23,), generator=torch.Generator().manual_seed(1))
with torch.no_grad():
    full_logits, (fk, fv) = tiny(ids)
    for cs in [1, 3, 7, 23, 50]:
        lg, (ck, cv) = chunked_prefill_logits(tiny, ids, cs)
        assert_close(lg, full_logits, msg=f"chunk {cs}"); assert_close(ck, fk); assert_close(cv, fv)
    nxt = torch.tensor([5])
    a, _ = tiny(nxt, past=(fk, fv), start_pos=23)
    b, _ = tiny(nxt, past=chunked_prefill_logits(tiny, ids, 4)[1], start_pos=23)
    assert_close(a, b)
print("✅ chunked_prefill_logits")
'''),
    md(r'''
**Scheduler specification (exact).** Like §4.3, with these changes. Each running request is either *prefilling* (has processed $c_r < P_r$ prompt tokens) or *decoding*. In each step:
1. every decoding request uses 1 token of the budget;
2. budget left $= $ `token_budget` $-$ #decoding; prefilling requests (in admission order) each take $\min(P_r - c_r, \text{left})$ tokens while left $> 0$;
3. then, while left $> 0$ and running $<$ `max_running`, admit the next arrived request (FCFS) with a chunk of $\min(P_r, \text{left})$ tokens;
4. at the step's end: decoding requests get a token (retire if done); a request whose prompt completes in this step gets its **first** token (retire if $O_r = 1$, otherwise it decodes from the next step).
The step tuple is `(start, end, prefill_tokens, num_decode, num_prefill_seqs)` with `num_prefill_seqs` = number of requests that processed a chunk in this step. Requires `token_budget` $\ge$ `max_running`; prompts may be longer than the budget.
'''),
    ex(r'''
def simulate_chunked(requests, max_running, token_budget, cost=step_cost):
    """Continuous batching with chunked prefill (spec above). Clock starts at 0.0; FCFS order = (arrival, rid).
    Raises ValueError if token_budget < max_running.
    Returns {"records": {rid: (first_token_time, finish_time)},
             "steps": [(start, end, prefill_tokens, num_decode, num_prefill_seqs), ...]}."""
    # TODO
    raise NotImplementedError
''', r'''
def simulate_chunked(requests, max_running, token_budget, cost=step_cost):
    """Continuous batching with chunked prefill (spec above). Clock starts at 0.0; FCFS order = (arrival, rid).
    Raises ValueError if token_budget < max_running.
    Returns {"records": {rid: (first_token_time, finish_time)},
             "steps": [(start, end, prefill_tokens, num_decode, num_prefill_seqs), ...]}."""
    if token_budget < max_running:
        raise ValueError("token_budget must be >= max_running")
    waiting = deque(sorted(requests, key=lambda r: (r.arrival, r.rid)))
    running = []          # dicts: req, done (prompt tokens processed), made (tokens produced), first
    records, steps, t = {}, [], 0.0
    while waiting or running:
        if not running and waiting[0].arrival > t:
            t = waiting[0].arrival
        decoding = [s for s in running if s["done"] == s["req"].prompt_len]
        left = token_budget - len(decoding)
        chunks = []
        for s in running:
            if s["done"] < s["req"].prompt_len and left > 0:
                n = min(s["req"].prompt_len - s["done"], left)
                chunks.append((s, n)); left -= n
        while left > 0 and waiting and waiting[0].arrival <= t and len(running) < max_running:
            s = {"req": waiting.popleft(), "done": 0, "made": 0, "first": None}
            running.append(s)
            n = min(s["req"].prompt_len, left)
            chunks.append((s, n)); left -= n
        p = sum(n for _, n in chunks)
        end = t + cost(p, len(decoding))
        steps.append((t, end, p, len(decoding), len(chunks)))
        for s in decoding:
            s["made"] += 1
        for s, n in chunks:
            s["done"] += n
            if s["done"] == s["req"].prompt_len:
                s["made"], s["first"] = 1, end
        still = []
        for s in running:
            if s["made"] == s["req"].output_len:
                records[s["req"].rid] = (s["first"], end)
            else:
                still.append(s)
        running = still
        t = end
    return {"records": records, "steps": steps}
'''),
    code(r'''
# tests: simulate_chunked
# hand example: budget 4, a 6-token prompt is split 4 + 2 while B decodes
res = simulate_chunked([Request("B", 0.0, 2, 3), Request("L", 0.0, 6, 2)], max_running=2, token_budget=4, cost=unit)
# step0: B prefill 2 + L chunk 2 | step1: B decode + L chunk 3 | step2: B decode + L chunk 1 -> L first | step3: L decode
assert same_values(res["steps"], [(0.0, 1.0, 4, 0, 2), (1.0, 2.0, 3, 1, 1), (2.0, 3.0, 1, 1, 1), (3.0, 4.0, 0, 1, 0)])
assert_close(res["records"], {"B": (1.0, 3.0), "L": (3.0, 4.0)})
assert _raises(ValueError, simulate_chunked, [Request(0, 0.0, 5, 1)], 8, 4)
# with a budget that never splits anything, chunked == continuous
big = simulate_chunked(workload, 16, 10_000)
assert_close(big["records"], simulate_continuous(workload, 16, 10_000)["records"])
# invariants on a workload with some very long prompts (longer than the budget)
rng = random.Random(5)
longp = [Request(r.rid, r.arrival, r.prompt_len if rng.random() < 0.85 else rng.randint(2000, 4000), r.output_len)
         for r in workload]
ch = simulate_chunked(longp, max_running=16, token_budget=512)
check_invariants(longp, ch, 16, 512)
# the decode stall is bounded by the budget; without chunking a long prefill stalls everyone
nochunk = simulate_continuous(longp, max_running=16, max_tokens_per_step=4096)
stall = lambda res: max(e - s for (s, e, p, d, n) in res["steps"] if d > 0)
print(f"worst gap between decode tokens: chunked {stall(ch):.2f} ms vs unchunked {stall(nochunk):.2f} ms")
assert stall(ch) <= step_cost(512 - 16, 16) + 1e-9 < stall(nochunk)   # max cost with p + d <= 512, d <= 16
mc, mn = compute_metrics(longp, ch["records"]), compute_metrics(longp, nochunk["records"])
print(f"mean TPOT: chunked {mc['mean_tpot']:.3f} ms vs unchunked {mn['mean_tpot']:.3f} ms")
print("✅ simulate_chunked")
'''),
    md(r'''
### ⚠️ Common pitfalls (scheduling)
- Measuring throughput as requests/s for workloads with very different output lengths (use tokens/s and report the latency distribution alongside).
- Letting a finished request occupy its slot for one more step, or retiring it before its last token is counted.
- Admission that skips a large head-of-queue prompt in favour of smaller ones: higher utilisation, but the large request can starve (unless you add aging).
- Ignoring KV memory in admission: a scheduler must also check that the cache can hold the admitted prompts (§2) and preempt when decode growth overflows it.
- Chunked prefill with wrong positions or a causal mask without the cache offset (§4.4) — outputs silently change.
- Reporting means only: tail latency (p99 TTFT/TPOT) is what service-level objectives are written against.

> 🗣️ **How to say it in the interview**: "A static batch runs until its longest request finishes, so the useful fraction of decode slots is about mean over max output length — around twenty percent for a long-tailed workload. Continuous batching makes the decision every step: finished requests leave immediately and waiting ones are admitted under a running-request cap and a per-step token budget, so slots stay full and time to first token drops. Long prompts would still stall all decodes for one long step, so I chunk prefills to fit the token budget, which bounds the gap between output tokens; the outputs are unchanged because each chunk attends to the cache with the right absolute positions."
'''),

    # ================================================================== wrap-up
    md(r'''
## 5. Putting it together

A production engine runs this loop every step:
1. **Schedule** (§4): pick decodes, prefill chunks and new admissions under `max_running` and the token budget, *and* under KV memory (§2) — admission asks the allocator whether the prompt's blocks (after prefix-cache hits, §3.2) fit; decode growth that overflows triggers preemption (§2.4).
2. **Prepare metadata**: slot mapping for every new token (from `append_token`), block tables and context lengths for every sequence, copy-on-write copies to apply (§3.1).
3. **Run the model** once on the flattened batch: prefill chunks and decode tokens together; attention reads through block tables (§2.5).
4. **Sample**, append tokens, retire finished sequences (free or cache their blocks), and stream tokens to clients.

### The staged interview, recapped
- **Interviewer:** "Design the KV-cache allocator." → memory formula and budget; blocks, free list, block tables, refcounts; waste $\le s-1$ per sequence; preemption of the newest; paged attention equals contiguous attention.
- **Follow-up 1:** "Share prefixes." → copy-on-write fork for parallel sampling; chained block hashes; lookup until first miss; LRU pool of unreferenced blocks, tail first; hit rate.
- **Follow-up 2:** "Schedule requests." → TTFT/TPOT/E2E/throughput; static vs continuous (utilisation $\overline O/O_{\max}$ vs $\approx 1$); chunked prefill bounds the decode stall.
'''),
    md(r'''
## Interview follow-up Q&A

**Q1. Your 70B model (fp16, $L=80$, $H_{kv}=8$, $D_h=128$) runs on 8 accelerators with 80 GB each. How many 8k-token sequences fit?**
<details><summary>Answer</summary>
KV per token: $2\cdot80\cdot8\cdot128\cdot2 = 327{,}680$ B $= 320$ KiB; per 8192-token sequence $\approx 2.68$ GB. Weights: $140$ GB. Usable at 90%: $576$ GB; minus weights: $436$ GB; divided by $2.68$ GB: $\approx 162$ sequences (with tensor parallelism the KV heads are split across devices, but the total is the same). Without GQA ($H_{kv}=64$) it would be 8× fewer: about 20.
</details>

**Q2. Why is decode memory-bound even with a batch of 64?**
<details><summary>Answer</summary>
Arithmetic intensity $I = 2NB/(Nb + BTk) \le 2B/b = 64$ FLOP/byte in fp16, below a ridge point of ~300. Moreover the KV term grows with $B$: at long contexts $BTk$ can exceed the weight bytes, and then $I \to 2N/(Tk)$, independent of the batch size — batching stops helping and attention over the KV cache dominates. This is why KV compression (GQA/MLA, quantised KV) improves throughput, not just capacity.
</details>

**Q3. What block size would you choose, and what are the trade-offs?**
<details><summary>Answer</summary>
Waste is at most $s-1$ (on average $(s-1)/2$) slots per sequence, so smaller is better for memory; but smaller blocks mean longer block tables, more indirection and smaller contiguous reads in the attention kernel, and finer-grained prefix caching hashes (more hash entries, more lookups). Larger blocks improve kernel efficiency but waste more and make prefix-cache hits coarser (a hit needs a whole block to match). 16 tokens is a common compromise.
</details>

**Q4. Preemption by recomputation or by swapping?**
<details><summary>Answer</summary>
Recompute cost: prefill of $P + G$ tokens, compute-bound and fast (thousands of tokens per ms on large accelerators). Swap cost: moving $(P+G)\cdot k$ bytes over a host link both ways (tens of GB/s, much slower than device memory) plus host memory. For short-to-medium sequences recomputation is usually cheaper and simpler; for very long contexts, or when compute is the bottleneck, swapping can win. With prefix caching, recomputation may even hit the cache for the prompt part.
</details>

**Q5. Can prefix caching change model outputs?**
<details><summary>Answer</summary>
Not if implemented correctly: a hit reuses KV that is mathematically identical to what prefill would compute, because KV at a position depends only on the prefix (and the chained hash identifies the prefix). Pitfalls that *do* change outputs: hashing without the parent hash, hash collisions with a weak hash, reusing KV computed under a different model/adapter/configuration (include those in the hash key), or numerical differences between kernels used for prefill and for cached blocks (tiny, but can flip greedy ties).
</details>

**Q6. Continuous batching raised throughput but users complain about stuttering. Why, and what do you do?**
<details><summary>Answer</summary>
Each admission puts a prefill into a decode step, and a long prompt makes that step much longer: every running request's next token is delayed (TPOT spikes). Fixes: chunked prefill with a token budget (bounds every step, §4.4); prioritise decodes; or disaggregate prefill and decode onto different workers and transfer the KV cache. Choose the budget from the TPOT target: step time $\le c(\text{budget})$.
</details>

**Q7. How does parallel sampling with $n=8$ change memory use?**
<details><summary>Answer</summary>
Without sharing: $8\lceil (P+G)/s\rceil$ blocks. With copy-on-write: $\lceil P/s\rceil$ shared prompt blocks + $8\lceil G/s\rceil$ private blocks + at most 8 copied partial blocks. For $P = 2000$, $G = 200$, $s = 16$: $8\cdot138 = 1104$ vs $125 + 8\cdot13 + 8 = 237$ blocks — 4.7× less.
</details>

**Q8. Which metrics would you put on a serving dashboard, and why not only throughput?**
<details><summary>Answer</summary>
Output tokens/s (cost efficiency), TTFT and TPOT distributions (p50/p90/p99 — user-perceived latency: TTFT for responsiveness, TPOT for streaming smoothness), E2E latency, queue length and waiting time, KV-cache utilisation, preemption rate, prefix-cache hit rate, and batch size per step. Throughput alone can be maximised by huge batches that violate latency targets; the operating point is "maximum throughput subject to latency SLOs".
</details>

**Q9. Where does speculative decoding fit into this picture?**
<details><summary>Answer</summary>
Decode is memory-bound, so verifying $k$ draft tokens in one target forward costs about the same as one token (Chapter 14): it converts idle compute into fewer steps. It helps most at small batch sizes; at large batches decode is closer to compute-bound and the extra verification FLOPs are no longer free. In the KV cache, rejected draft tokens must be rolled back (truncate the sequence length and free blocks beyond it).
</details>

**Q10. How would you schedule if requests have different priorities or deadlines?**
<details><summary>Answer</summary>
Replace strict FCFS with a priority queue (priority class, then arrival), allow preemption of lower-priority running requests when memory is short, and add aging so low-priority requests cannot starve. With deadlines, an earliest-deadline-first admission plus admission control (reject or downgrade requests that cannot meet their deadline given current load) keeps the system from overload collapse.
</details>
'''),
]
