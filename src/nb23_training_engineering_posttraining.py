from build import md, code, ex

CELLS = [
    md(r'''
# 23 · Training Engineering & Post-training Losses

Training a **large-scale video generative model** (for example an autoregressive diffusion transformer) means hundreds of GPUs, multi-level model parallelism and real-time inference. Frequently asked ML coding questions in this area include: custom Dataset/DataLoader, mixed precision, gradient checkpointing, FSDP/DDP, **"debug a GRPO training loop"**, DPO loss, PPO.
This notebook organizes these "training engineering + post-training" questions along the escalating (easy → deep) ladder of an interview; every section follows: **Interviewer opener → concept → you write it → test → follow-ups**.

| § | Topic | Typical opener | Key points tested |
|---|---|---|---|
| 1 | Data pipeline | "Write a Dataset that samples clips from videos." | clip sampling, loop/pad+mask for short videos, collate, worker sharding, seeding, bucketing |
| 2 | Mixed precision | "Why do we need a loss scaler?" | fp16/bf16 range, dynamic loss scaling, master weights, autocast white/black lists |
| 3 | Gradient checkpointing | "We're OOM on activations." | `checkpoint` correctness, hand-written recompute, $\sqrt N$, RNG |
| 4 | Data parallel | "Simulate DDP's all-reduce." | averaged gradient = large-batch gradient, unequal shard, SyncBN, bucketing |
| 5 | FSDP / ZeRO | "Shard the optimizer state." | all-gather / reduce-scatter, sharded Adam, memory formula |
| 6 | Tensor parallel | "Megatron MLP." | column → row parallel, where the all-reduce goes |
| 7 | Pipeline parallel | "What's the bubble?" | $(p-1)/(m+p-1)$ |
| 8 | Post-training | "Implement DPO / PPO / debug GRPO." | sequence log-prob, DPO, PPO clip, GRPO group-relative advantage, length bias, k3 KL |
| 9 | Benchmarking | "Which version is faster? Prove it." | `torch.utils.benchmark`, warm-up, synchronize, throughput |

> Already covered elsewhere, not repeated here: optimizer implementations, grad clipping, grad accumulation, LR warmup bug, EMA (Chapters 04, 20 and 28).

**Learning goals**
- Be able to write from scratch on a whiteboard/in an editor: clip sampler, collate, worker sharding, dynamic loss scaler, recompute-in-backward, single-process simulations of DDP/ZeRO-3/TP, DPO/PPO/GRPO loss.
- Be able to state the **shape, edge cases, and numerical behavior** of every operation, and verify them on the spot with a small example (allclose / by hand / against the official implementation).
- Be able to explain the trade-offs in English (🗣️ blocks).

**Estimated time**: 4-5 hours (can be split up by section).
'''),
    code(r'''
import math
import copy
import random
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, IterableDataset, DataLoader, get_worker_info
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint
import torch.utils.benchmark as benchmark

torch.manual_seed(0)
np.random.seed(0)
random.seed(0)
torch.set_printoptions(precision=4, sci_mode=False)
print("torch", torch.__version__, "| numpy", np.__version__, "| cuda available:", torch.cuda.is_available())
'''),

    # ------------------------------------------------------------------ 1. DATA
    md(r'''
## 1 · Data pipeline: video clip sampling, collate, worker sharding, bucketing

**Interviewer:** *"We have a big set of videos of varying length. Write a map-style `Dataset` that returns a clip of `L` frames with temporal stride `s`."*

**Follow-ups (escalating, easy → deep)**:
1. What are the valid start frames? How do you write random (training) vs uniform (evaluation, multi-clip) sampling?
2. What if the video is shorter than $(L-1)s+1$? → **loop** (take frames cyclically) or **pad + mask** (make the loss/attention ignore the pad frames).
3. How do you batch variable-length sequences? → a custom `collate_fn`: pad, lengths, mask.
4. Why does an `IterableDataset` (streaming shard files) produce **duplicate data** with multiple workers? How do you shard by `get_worker_info()`? Then add the DDP rank on top?
5. How do you make each worker's randomness both **reproducible** and **different from the others**?
6. Too much padding with variable-length data wastes compute → **length bucketing**, and quantify the padding fraction.

### Concept: a clip's temporal span and valid start points
The number of frames a clip covers (span) is $\text{span} = (L-1)\,s + 1$, and the frame indices are $t_0 + s\cdot[0,1,\dots,L-1]$.
The valid start points are $t_0 \in \{0,\dots,T-\text{span}\}$, a total of $n_\text{valid} = T - \text{span} + 1$ ($\le 0$ means the video is too short).

- **random**: $t_0 \sim \mathcal U\{0,\dots,n_\text{valid}-1\}$ (temporal jitter at training time).
- **uniform**: at evaluation take `num_clips` evenly spaced clips: $t_0^{(k)} = \lfloor k (n_\text{valid}-1)/(\text{num\_clips}-1)\rfloor$; with just 1 clip take the middle one.
- **too short**: `loop` → indices `(arange(L)*s) % T`, mask all 1; `pad` → indices beyond the end are clamped to the last frame, mask=0 (frame content set to 0).

🗣️ **How to say it in the interview**
> "A clip spans (L−1)·s+1 frames, so the valid start indices are 0 through T minus the span. For training I sample the start uniformly at random; for evaluation I take evenly spaced clips. If the video is shorter than the span I either loop the video — fine for periodic motion but it creates a fake temporal discontinuity — or pad and return a mask, so the loss and attention ignore padded frames. I'll return the mask in both cases so downstream code has one interface."
'''),
    ex(r'''
def clip_indices(T, L, stride, mode="random", clip_id=0, num_clips=1, short="loop", generator=None):
    """Frame indices for one clip of a video with T frames.
    span = (L-1)*stride + 1 ; n_valid = T - span + 1 valid start positions (0 .. n_valid-1).
    If n_valid >= 1:
        mode="random":  start = torch.randint(n_valid, (1,), generator=generator)
        mode="uniform": num_clips == 1 -> start = (n_valid-1)//2 ;
                        else start = clip_id*(n_valid-1)//(num_clips-1)
        idx = start + arange(L)*stride ; mask all True
    Else (video too short):
        short="loop": idx = (arange(L)*stride) % T ; mask all True
        short="pad":  raw = arange(L)*stride ; mask = raw < T ; idx = raw.clamp(max=T-1)
    Return (idx (L,) long, mask (L,) bool)."""
    # TODO
    raise NotImplementedError
''', r'''
def clip_indices(T, L, stride, mode="random", clip_id=0, num_clips=1, short="loop", generator=None):
    """Frame indices for one clip of a video with T frames (see stub docstring)."""
    span = (L - 1) * stride + 1
    n_valid = T - span + 1
    offs = torch.arange(L) * stride
    if n_valid >= 1:
        if mode == "random":
            start = int(torch.randint(n_valid, (1,), generator=generator))
        elif mode == "uniform":
            start = (n_valid - 1) // 2 if num_clips == 1 else clip_id * (n_valid - 1) // (num_clips - 1)
        else:
            raise ValueError(mode)
        return start + offs, torch.ones(L, dtype=torch.bool)
    if short == "loop":
        return offs % T, torch.ones(L, dtype=torch.bool)
    if short == "pad":
        return offs.clamp(max=T - 1), offs < T
    raise ValueError(short)
'''),
    code(r'''
# tests: valid range for random, uniform positions, short videos
g = torch.Generator().manual_seed(0)
T, L, s = 20, 4, 3                      # span = 10, n_valid = 11 -> starts 0..10
starts = set()
for _ in range(500):
    idx, m = clip_indices(T, L, s, "random", generator=g)
    assert idx.shape == (L,) and m.all()
    assert idx.max() < T and (idx.diff() == s).all()
    starts.add(int(idx[0]))
assert starts == set(range(11)), "random sampling must cover all valid starts"
assert [int(clip_indices(T, L, s, "uniform", k, 3)[0][0]) for k in range(3)] == [0, 5, 10]
assert int(clip_indices(T, L, s, "uniform")[0][0]) == 5                 # single centre clip
# exact fit: T == span -> only start 0
assert clip_indices(10, 4, 3, "random", generator=g)[0].tolist() == [0, 3, 6, 9]
# too short: T=7 < span=10
idx, m = clip_indices(7, 4, 3, short="loop")
assert idx.tolist() == [0, 3, 6, 2] and m.all()
idx, m = clip_indices(7, 4, 3, short="pad")
assert idx.tolist() == [0, 3, 6, 6] and m.tolist() == [True, True, True, False]
idx, m = clip_indices(1, 4, 3, short="pad")                           # single-frame video
assert idx.tolist() == [0, 0, 0, 0] and m.tolist() == [True, False, False, False]
print("✅ clip_indices")
'''),
    md(r'''
### Put the sampler into a `Dataset`
Synthetic videos: all pixel values of frame $t$ of the $i$-th video $= 1000\,i + t$, so that from the returned tensor you can **recover the frame index** for testing.

**The key to reproducibility**: do the random sampling with a **per-sample `torch.Generator`**, with the seed determined by `(seed, epoch, index)` -- so the result is independent of `num_workers`, worker assignment, and which process fetches the sample; `set_epoch(e)` makes each epoch sample different clips (the same idea as `DistributedSampler.set_epoch`).
'''),
    ex(r'''
class SyntheticVideoClips(Dataset):
    """Video i has lengths[i] frames; frame t of video i is a (C,H,W) tensor filled with 1000*i + t.
    __getitem__(i) -> dict(
        frames    (L, C, H, W) float32 ; padded frames (mask False) are all zeros,
        mask      (L,) bool,
        frame_idx (L,) long  (from clip_indices),
        video_id  int)
    Random sampling uses torch.Generator().manual_seed(seed*1_000_003 + epoch*10_007 + i)
    so it is deterministic given (seed, epoch, i) and independent of worker assignment."""
    def __init__(self, lengths, L, stride, C=1, H=2, W=2, mode="random", short="pad", seed=0):
        # TODO
        raise NotImplementedError

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, i):
        raise NotImplementedError
''', r'''
class SyntheticVideoClips(Dataset):
    """Video i has lengths[i] frames; frame t of video i is filled with 1000*i + t (see stub)."""
    def __init__(self, lengths, L, stride, C=1, H=2, W=2, mode="random", short="pad", seed=0):
        self.lengths, self.L, self.stride = list(lengths), L, stride
        self.C, self.H, self.W = C, H, W
        self.mode, self.short, self.seed, self.epoch = mode, short, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return len(self.lengths)

    def _video(self, i):                        # stands in for decoding a file
        T = self.lengths[i]
        t = torch.arange(T, dtype=torch.float32) + 1000 * i
        return t[:, None, None, None].expand(T, self.C, self.H, self.W)

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch * 10_007 + i)
        idx, mask = clip_indices(self.lengths[i], self.L, self.stride, self.mode,
                                 short=self.short, generator=g)
        frames = self._video(i)[idx] * mask[:, None, None, None]   # zero out padded frames
        return {"frames": frames, "mask": mask, "frame_idx": idx, "video_id": i}
'''),
    code(r'''
lengths = [30, 12, 5, 40, 9, 25]
ds = SyntheticVideoClips(lengths, L=4, stride=3, mode="random", short="pad", seed=1)
for i in range(len(ds)):
    item = ds[i]
    f, m, idx = item["frames"], item["mask"], item["frame_idx"]
    assert f.shape == (4, 1, 2, 2) and f.dtype == torch.float32
    expected = torch.where(m, 1000.0 * i + idx.float(), torch.zeros(()))
    assert_close(f[:, 0, 0, 0], expected)
assert ds[2]["mask"].tolist() == [True, True, False, False]      # T=5 < span=10
# deterministic per (seed, epoch, index); epoch changes the clip
a = ds[3]["frame_idx"]; b = ds[3]["frame_idx"]
assert same_values(a, b)
starts_by_epoch = []
for e in range(10):
    ds.set_epoch(e); starts_by_epoch.append(int(ds[3]["frame_idx"][0]))
assert len(set(starts_by_epoch)) > 1, "different epochs should give different clips"
# works with a DataLoader (num_workers=0) and default collate
ds.set_epoch(0)
batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False, num_workers=0)))
assert batch["frames"].shape == (3, 4, 1, 2, 2) and batch["mask"].shape == (3, 4)
print("✅ SyntheticVideoClips; epoch starts for video 3:", starts_by_epoch)
'''),
    md(r'''
### `collate_fn`: variable-length sequences → padded batch + lengths + mask
The default `default_collate` requires identical shapes; variable-length data (token sequences, latents with a variable number of frames) must be padded by hand. Return `lengths` and a **bool mask (True = valid)**, which downstream attention / loss both need.

🗣️ *"The collate function pads to the longest sequence in the batch, not a global max length, and returns lengths plus a boolean validity mask. I'll double-check the mask convention with whoever consumes it — PyTorch's `key_padding_mask` uses True for positions to IGNORE, the opposite of mine."*
'''),
    ex(r'''
def pad_collate(batch, pad_value=0.0):
    """batch: list of (seq, label) with seq (T_i, D) float tensor, label int.
    Return dict(x (B, T_max, D) padded with pad_value at the end,
                lengths (B,) long, mask (B, T_max) bool True = valid, y (B,) long)."""
    # TODO
    raise NotImplementedError
''', r'''
def pad_collate(batch, pad_value=0.0):
    """batch: list of (seq (T_i, D), label) -> dict(x, lengths, mask, y)."""
    seqs, ys = zip(*batch)
    lengths = torch.tensor([s.shape[0] for s in seqs], dtype=torch.long)
    B, T_max, D = len(seqs), int(lengths.max()), seqs[0].shape[1]
    x = seqs[0].new_full((B, T_max, D), pad_value)
    for b, s in enumerate(seqs):
        x[b, : s.shape[0]] = s
    mask = torch.arange(T_max)[None, :] < lengths[:, None]
    return {"x": x, "lengths": lengths, "mask": mask, "y": torch.tensor(ys, dtype=torch.long)}
'''),
    code(r'''
torch.manual_seed(0)
items = [(torch.randn(t, 3), k) for k, t in enumerate([5, 2, 7, 1])]
out = pad_collate(items, pad_value=-1.0)
ref = pad_sequence([s for s, _ in items], batch_first=True, padding_value=-1.0)
assert out["x"].shape == (4, 7, 3)
assert_close(out["x"], ref)
assert out["lengths"].tolist() == [5, 2, 7, 1] and out["y"].tolist() == [0, 1, 2, 3]
assert out["mask"].sum(1).tolist() == [5, 2, 7, 1] and out["mask"][1].tolist() == [True, True] + [False] * 5
assert (out["x"][~out["mask"]] == -1).all()
# use inside a DataLoader
dl = DataLoader(items, batch_size=2, collate_fn=pad_collate, num_workers=0)
shapes = [b["x"].shape for b in dl]
assert shapes == [(2, 5, 3), (2, 7, 3)], "pad to the per-batch max, not a global max"
print("✅ pad_collate matches pad_sequence")
'''),
    md(r'''
### Worker sharding and seeding for `IterableDataset`
`DataLoader(num_workers=W)` copies the **same** dataset object into W processes. A map-style dataset is fine because the sampler assigns the indices; but an `IterableDataset`'s `__iter__` runs **from the start** in every worker → every item appears W times!
The fix: inside `__iter__`, use `get_worker_info()` (returns `None` in the main process) to get `id / num_workers`, then layer DDP's `rank / world_size` on top: global shard id $= \text{rank}\cdot W + \text{worker\_id}$, total number of shards $= \text{world\_size}\cdot W$, and take items by stride.
(Real systems usually shard by **file/shard** rather than by sample; the idea is the same.)

**Seeding**:
- PyTorch sets each worker's `torch` seed = `base_seed + worker_id`, but **numpy / random are not handled automatically** (in old versions, after fork the numpy state was identical everywhere → all workers produced the same augmentation, a classic bug). The standard fix is to derive numpy/random seeds from `torch.initial_seed()` in `worker_init_fn`, or to pass `generator=`.
- When deriving seeds across rank / epoch yourself, use a **hash-style** combination such as `np.random.SeedSequence([base, epoch, rank, worker])`, which is safer than `base + rank + worker` (with the latter, `(rank=0,w=1)` and `(rank=1,w=0)` collide).

Here we **do not launch real multiprocessing**; instead we make `get_worker_info` an injectable function and simulate it with `SimpleNamespace(id=..., num_workers=...)`.
'''),
    ex(r'''
class ShardedRange(IterableDataset):
    """Streams integers 0..n-1 (stand-in for records in shard files).
    Global shard id = rank * num_workers + worker_id ; total shards = world_size * num_workers;
    yield i for i in range(shard_id, n, total_shards).
    worker_info_fn defaults to torch.utils.data.get_worker_info (returns None in the main process,
    which means num_workers = 1, worker_id = 0)."""
    def __init__(self, n, rank=0, world_size=1, worker_info_fn=None):
        # TODO
        raise NotImplementedError

    def __iter__(self):
        raise NotImplementedError


def make_worker_seed(base_seed, epoch, rank, worker_id):
    """Deterministic, collision-resistant 32-bit seed from the 4-tuple.
    Use np.random.SeedSequence([base_seed, epoch, rank, worker_id]).generate_state(1)[0]; return a Python int."""
    # TODO
    raise NotImplementedError
''', r'''
class ShardedRange(IterableDataset):
    """Streams 0..n-1, sharded over (rank, worker)."""
    def __init__(self, n, rank=0, world_size=1, worker_info_fn=None):
        self.n, self.rank, self.world_size = n, rank, world_size
        self.worker_info_fn = worker_info_fn or get_worker_info

    def __iter__(self):
        info = self.worker_info_fn()
        wid, nw = (0, 1) if info is None else (info.id, info.num_workers)
        shard = self.rank * nw + wid
        total = self.world_size * nw
        return iter(range(shard, self.n, total))


def make_worker_seed(base_seed, epoch, rank, worker_id):
    """Deterministic, collision-resistant 32-bit seed."""
    return int(np.random.SeedSequence([base_seed, epoch, rank, worker_id]).generate_state(1)[0])


def seed_worker(worker_id):
    """Typical worker_init_fn: derive numpy / random seeds from the per-worker torch seed."""
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)
'''),
    code(r'''
n, world, W = 103, 2, 3
seen = []
for rank in range(world):
    for wid in range(W):
        info = SimpleNamespace(id=wid, num_workers=W)
        seen.append(list(ShardedRange(n, rank, world, worker_info_fn=lambda info=info: info)))
flat = [i for s in seen for i in s]
assert sorted(flat) == list(range(n)), "union must cover everything exactly once"
assert len(flat) == len(set(flat)), "shards must be disjoint"
assert max(len(s) for s in seen) - min(len(s) for s in seen) <= 1
# main process (worker info None) -> whole range for a single rank
assert list(ShardedRange(10)) == list(range(10))
assert list(DataLoader(ShardedRange(5), batch_size=None, num_workers=0)) == [0, 1, 2, 3, 4]
# the bug: no sharding -> each worker replays all data
naive = [i for _ in range(W) for i in range(n)]
print(f"naive iterable with {W} workers yields {len(naive)} items for n={n} (duplicates!)")
# seeds
seeds = {make_worker_seed(42, e, r, w) for e in range(3) for r in range(4) for w in range(8)}
assert len(seeds) == 3 * 4 * 8 and all(0 <= s < 2**32 for s in seeds)
assert make_worker_seed(42, 1, 0, 1) == make_worker_seed(42, 1, 0, 1)
assert make_worker_seed(42, 0, 0, 1) != make_worker_seed(42, 0, 1, 0)   # naive base+rank+worker collides here
print("✅ ShardedRange disjoint coverage + make_worker_seed")
'''),
    md(r'''
### Length bucketing: reducing padding
When batches are formed randomly, a batch's padded length = the maximum length in the batch → the wider the length distribution, the more is wasted.
**Bucketing**: first shuffle globally, then cut into large chunks (`batch_size * bucket_mult` samples), **sort by length within each chunk** and then cut into batches, and finally shuffle the order of the batches (preserving randomness and avoiding the short-then-long curriculum bias in every epoch).

$$\text{padding fraction} = 1 - \frac{\sum_i \ell_i}{\sum_{\text{batch } b} |b|\cdot \max_{i\in b}\ell_i}$$

(For video you can also bucket by `(T, H, W)` -- the aspect-ratio bucketing commonly used in multi-resolution/multi-duration training; another approach is **sequence packing**: concatenate multiple sequences into one and use a block-diagonal attention mask.)
'''),
    ex(r'''
def bucket_batches(lengths, batch_size, bucket_mult=50, generator=None):
    """Shuffle indices with torch.randperm(N, generator=generator); split into chunks of
    batch_size*bucket_mult; sort each chunk by length; cut into batches of batch_size (last may be smaller);
    finally shuffle the order of batches (again with generator). Return list of lists of indices."""
    # TODO
    raise NotImplementedError

def padding_fraction(batches, lengths):
    """Fraction of padded slots when each batch is padded to its own max length."""
    # TODO
    raise NotImplementedError
''', r'''
def bucket_batches(lengths, batch_size, bucket_mult=50, generator=None):
    """Shuffle -> chunk -> sort chunk by length -> cut -> shuffle batch order."""
    N = len(lengths)
    perm = torch.randperm(N, generator=generator).tolist()
    chunk = batch_size * bucket_mult
    batches = []
    for s in range(0, N, chunk):
        idx = sorted(perm[s:s + chunk], key=lambda i: lengths[i])
        batches += [idx[j:j + batch_size] for j in range(0, len(idx), batch_size)]
    order = torch.randperm(len(batches), generator=generator).tolist()
    return [batches[o] for o in order]

def padding_fraction(batches, lengths):
    """1 - real tokens / padded slots."""
    real = sum(lengths[i] for b in batches for i in b)
    slots = sum(len(b) * max(lengths[i] for i in b) for b in batches)
    return 1.0 - real / slots
'''),
    code(r'''
g = torch.Generator().manual_seed(0)
lengths = torch.randint(5, 500, (4000,), generator=g).tolist()
B = 32
perm = torch.randperm(len(lengths), generator=g).tolist()
random_batches = [perm[i:i + B] for i in range(0, len(perm), B)]
bucketed = bucket_batches(lengths, B, bucket_mult=50, generator=g)
flat = sorted(i for b in bucketed for i in b)
assert flat == list(range(len(lengths))), "every sample exactly once"
assert all(1 <= len(b) <= B for b in bucketed)
pf_rand, pf_buck = padding_fraction(random_batches, lengths), padding_fraction(bucketed, lengths)
print(f"padding fraction: random {pf_rand:.3f}  vs  bucketed {pf_buck:.3f}")
assert pf_rand > 0.3 and pf_buck < 0.05
assert padding_fraction([[0, 1]], [3, 3]) == 0.0 and abs(padding_fraction([[0, 1]], [1, 3]) - 1 / 3) < 1e-12
print("✅ bucketing")
'''),

    # ------------------------------------------------------------------ 2. MIXED PRECISION
    md(r'''
## 2 · Mixed precision: fp16 vs bf16, dynamic loss scaling, master weights

**Interviewer:** *"Our fp16 run's loss goes flat after a few hundred steps, bf16 is fine. What's going on, and implement a loss scaler."*

**Follow-ups**: Why does bf16 generally not need a loss scaler? How does the scaler know the scale is too large? What effect does a skipped step have on the LR scheduler/optimizer state? Why are fp32 master weights needed? Which ops stay in fp32 under autocast?

### fp16 vs bf16

| dtype | exponent bits | mantissa bits | max | smallest normal | eps (relative precision near 1) |
|---|---|---|---|---|---|
| fp32 | 8 | 23 | 3.4e38 | 1.2e-38 | 1.2e-7 |
| fp16 | 5 | 10 | **65504** | **6.1e-5** (smallest subnormal 6e-8) | 9.8e-4 |
| bf16 | 8 | 7 | 3.4e38 | 1.2e-38 | **7.8e-3** |

- **fp16**: narrow range → small gradients **underflow to 0**, large values **overflow to inf**. Needs loss scaling.
- **bf16**: same range as fp32, lower precision → generally **no scaler needed**, but accumulations (sum, norm statistics, the softmax denominator) should still be fp32.

**Where the numbers come from.** A normal binary float with $e$ exponent bits (bias $2^{e-1}-1$) and $m$ mantissa bits represents $x = (1.f)_2\cdot 2^{E}$ with $E\in[E_\min, E_\max]$, $E_\max = 2^{e-1}-1$, $E_\min = 2-2^{e-1}$. For fp16 ($e=5$, $m=10$):
1. largest finite value: $(2-2^{-10})\cdot 2^{15} = 65504$;
2. smallest normal: $2^{E_\min} = 2^{-14}\approx 6.1\times10^{-5}$;
3. below that come **subnormals** $0.f\cdot 2^{-14}$ with a *fixed absolute* spacing $2^{-24}\approx 5.96\times10^{-8}$: the smallest positive value is $2^{-24}$, anything below $2^{-25}$ rounds to 0, and in the subnormal range the relative precision degrades (a value near $10^{-7}$ keeps only 1–2 significant bits);
4. machine epsilon (spacing just above 1): $2^{-m}$, i.e. $2^{-10}\approx 9.8\times10^{-4}$ for fp16 and $2^{-7}\approx 7.8\times10^{-3}$ for bf16 ($e=8$, $m=7$, so bf16 has the fp32 exponent range).

So the two failure modes are different in kind: fp16 fails by **range** (gradients of size $10^{-8}$ are common in deep nets and become exactly 0), bf16 fails by **precision** (an update $10^{-4}$ added to a weight of size 1 is lost; see "master weights" below).
'''),
    code(r'''
for dt in (torch.float16, torch.bfloat16, torch.float32):
    fi = torch.finfo(dt)
    print(f"{str(dt):15s} max={fi.max:.3e} tiny(normal)={fi.tiny:.3e} eps={fi.eps:.3e}")
assert torch.finfo(torch.float16).max == 65504
print("1e-8 in fp16 ->", torch.tensor(1e-8).half().item(), "| 7e4 in fp16 ->", torch.tensor(7e4).half().item(),
      "| 7e4 in bf16 ->", torch.tensor(7e4).bfloat16().item())
print("1 + 1e-3 in fp16:", (torch.tensor(1.0).half() + 1e-3).item(), "| in bf16:", (torch.tensor(1.0).bfloat16() + 1e-3).item())
assert torch.tensor(1e-8).half().item() == 0.0 and torch.isinf(torch.tensor(7e4).half())
'''),
    md(r'''
### Dynamic loss scaling (hand-written)
Idea: multiply the loss by $S$ → all gradients in backprop get multiplied by $S$, pushing small gradients into the range representable in fp16; divide $S$ back out before the update.

**Notation.** $L(\theta)$ is the scalar loss, $g=\nabla_\theta L$ the true gradient, $S>0$ the loss scale (always a power of two, $S=2^k$), $\mathrm{fl}_{16}(\cdot)$ rounding to fp16.

**Why scaling is exact (up to the rounding you would have anyway).**
1. *Linearity of backprop.* Backprop multiplies the upstream gradient by local Jacobians: $\nabla_\theta (S L) = S\,\nabla_\theta L$, and every intermediate tensor in the backward pass (activation gradients $\partial(SL)/\partial h_\ell = S\,\partial L/\partial h_\ell$) is scaled by the same $S$. Nothing nonlinear acts on gradients, so scaling commutes with the whole backward pass.
2. *Power-of-two scaling commutes with rounding.* Multiplying a binary float by $2^k$ only changes its exponent, so $\mathrm{fl}(2^k x) = 2^k\,\mathrm{fl}(x)$ **as long as neither side leaves the normal range**. Hence the fp16 backward pass at scale $S$ produces bit-for-bit $S$ times what an fp16 format with an unbounded exponent would produce.
3. *Unscaling is exact.* $g \leftarrow g/S$ is done in fp32 (where $g$ is far from the range limits) and is again a pure exponent shift.

So loss scaling changes **only which values fall outside fp16's exponent range**: small gradients are shifted up out of the underflow/subnormal zone (point 3 of the table above), at the risk of large ones being shifted above 65504.

**Choosing $S$.** We want the largest $S$ with $S\cdot\max_i|g_i| < 65504$ (no overflow) – this pushes as many small gradients as possible above $2^{-14}$. But $\max_i|g_i|$ is unknown and drifts during training, so $S$ is *estimated online*:

The algorithm (same semantics as `torch.amp.GradScaler`):
1. `scaled_loss = loss * S`, backward.
2. **unscale**: `g /= S`; check for `inf/nan`.
3. If there is inf/nan → **skip this step**, $S \leftarrow S\cdot \text{backoff}$ (0.5), and reset the good-step counter to zero.
4. Otherwise do the normal `optimizer.step()`; good-step counter +1, and after `growth_interval` consecutive good steps → $S \leftarrow S\cdot\text{growth}$ (2), counter reset to zero.

Why each rule:
1. *Skip on inf/nan:* an overflowed gradient contains no usable direction (inf/nan would poison the weights and Adam's $m, v$ forever), so the only safe action is to discard the step. Detecting overflow is free: it shows up as non-finite values.
2. *Back off multiplicatively:* halving guarantees that after at most $\lceil\log_2(S\max|g|/65504)\rceil$ consecutive skips the scale is small enough again (test (c) below).
3. *Grow periodically:* without growth $S$ could only decrease, and a transient spike would leave it permanently too small (underflow returns). Doubling every `growth_interval` good steps probes whether a larger scale is now safe.
4. *Cost:* in steady state each probe that overflows costs one skipped step, so at most about $1/\text{growth\_interval}$ of steps are skipped ($\approx 0.05\%$ for 2000).

(Why not a fixed $S$? Too large overflows periodically, too small underflows; the dynamic strategy keeps $S$ within a factor of 2 of the "largest value that doesn't overflow".)

We **simulate** fp16 gradients on CPU: after backward, pass every `p.grad` through `.half().float()` (simulating the rounding when gradients are stored/communicated in fp16).

🗣️ *"With fp16, gradients smaller than about 6e-8 flush to zero, so I multiply the loss by a large scale, unscale before the optimizer step, and if any gradient became inf or NaN I skip the step and halve the scale. After N consecutive good steps I double it again. Note the optimizer — and ideally the LR scheduler — should not advance on skipped steps."*
'''),
    ex(r'''
class DynamicLossScaler:
    """Same semantics as torch.amp.GradScaler.
    self.scale (float) holds the current loss scale (tests read it)
    scale_loss(loss) -> loss * scale
    unscale_(params) -> bool found_inf : divides every p.grad by scale (in place) and checks non-finite
    update(found_inf): if found_inf: scale *= backoff_factor, good_steps = 0
                       else: good_steps += 1; if good_steps == growth_interval: scale *= growth_factor, good_steps = 0
    step(optimizer, params) -> bool stepped : unscale_, call optimizer.step() only if all grads finite, then update()."""
    def __init__(self, init_scale=2.0**16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000):
        # TODO
        raise NotImplementedError

    def scale_loss(self, loss):
        raise NotImplementedError

    def unscale_(self, params):
        raise NotImplementedError

    def update(self, found_inf):
        raise NotImplementedError

    def step(self, optimizer, params):
        raise NotImplementedError
''', r'''
class DynamicLossScaler:
    """Same semantics as torch.amp.GradScaler (see stub docstring)."""
    def __init__(self, init_scale=2.0**16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000):
        self.scale = float(init_scale)
        self.growth_factor, self.backoff_factor = growth_factor, backoff_factor
        self.growth_interval, self.good_steps = growth_interval, 0

    def scale_loss(self, loss):
        return loss * self.scale

    def unscale_(self, params):
        found_inf = False
        inv = 1.0 / self.scale
        for p in params:
            if p.grad is None:
                continue
            p.grad.mul_(inv)
            found_inf |= not bool(torch.isfinite(p.grad).all())
        return found_inf

    def update(self, found_inf):
        if found_inf:
            self.scale *= self.backoff_factor
            self.good_steps = 0
        else:
            self.good_steps += 1
            if self.good_steps == self.growth_interval:
                self.scale *= self.growth_factor
                self.good_steps = 0

    def step(self, optimizer, params):
        params = list(params)
        found_inf = self.unscale_(params)
        if not found_inf:
            optimizer.step()
        self.update(found_inf)
        return not found_inf
'''),
    code(r'''
# (a) scale trajectory + skipped steps identical to torch.amp.GradScaler (on CPU)
pattern = [False, False, False, True, False, False, False, False, True, True, False, False, False]
p_ref = nn.Parameter(torch.ones(3)); opt_ref = torch.optim.SGD([p_ref], lr=0.1)
ref = torch.amp.GradScaler("cpu", init_scale=2.0**10, growth_interval=3)
p_my = nn.Parameter(torch.ones(3)); opt_my = torch.optim.SGD([p_my], lr=0.1)
mine = DynamicLossScaler(init_scale=2.0**10, growth_interval=3)
traj_ref, traj_my = [], []
for bad in pattern:
    ref.scale((p_ref * 1.0).sum())                       # GradScaler needs scale() each iteration
    p_ref.grad = torch.full((3,), float("inf")) if bad else torch.full((3,), ref.get_scale())
    ref.step(opt_ref); ref.update(); traj_ref.append(ref.get_scale())
    p_my.grad = torch.full((3,), float("inf")) if bad else torch.full((3,), mine.scale)
    mine.step(opt_my, [p_my]); traj_my.append(mine.scale)
assert traj_ref == traj_my, (traj_ref, traj_my)
assert_close(p_my.data, p_ref.data)     # same number of real steps (unscaled grad = 1)
print("scale trajectory:", traj_my)

# (b) underflow without scaling vs preserved with scaling (simulated fp16 grads)
def backward_fp16_grads(loss, params):
    loss.backward()
    for p in params:
        p.grad = p.grad.half().float()                   # gradients stored in fp16

torch.manual_seed(0)
x = torch.randn(256) * 1e-4
w = nn.Parameter(torch.randn(256))
true_grad = 1e-4 * x                                     # ~1e-8: below fp16 subnormal range
backward_fp16_grads(1e-4 * (w * x).sum(), [w])
frac_zero = (w.grad == 0).float().mean().item()
w.grad = None
sc = DynamicLossScaler(init_scale=2.0**16)
backward_fp16_grads(sc.scale_loss(1e-4 * (w * x).sum()), [w])
found = sc.unscale_([w])
rel_err = ((w.grad - true_grad).norm() / true_grad.norm()).item()
print(f"no scaling: {frac_zero:.1%} of grads flushed to 0 | with 2^16 scaling: rel err {rel_err:.2e}")
assert frac_zero > 0.9 and not found and rel_err < 1e-3

# (c) overflow -> skip + halve until finite
w2 = nn.Parameter(torch.randn(64)); x2 = torch.randn(64)
opt2 = torch.optim.SGD([w2], lr=1e-3)
sc2, w_before, skipped = DynamicLossScaler(init_scale=2.0**16), w2.detach().clone(), 0
while True:
    w2.grad = None
    backward_fp16_grads(sc2.scale_loss(1e3 * (w2 * x2).sum()), [w2])   # grads ~ 1e3 * scale -> inf
    if sc2.step(opt2, [w2]):
        break
    skipped += 1
    assert same_values(w2.detach(), w_before), "skipped step must not touch params"
gmax = 1e3 * x2.abs().max().item()
assert skipped > 0 and gmax * sc2.scale < 65520 and gmax * sc2.scale * 2 >= 65504
print(f"overflow: skipped {skipped} steps, final scale {sc2.scale}")
print("✅ DynamicLossScaler")
'''),
    code(r'''
# Worked check of "power-of-two scaling commutes with rounding" (fp32 -> fp16)
torch.manual_seed(0)
g = torch.randn(10_000).sign() * 10 ** (torch.rand(10_000) * 4 - 3)   # |g| in [1e-3, 10]: normal in fp16
S = 2.0 ** 10                                      # S * |g| <= 10240 < 65504: still normal after scaling
assert torch.equal((g * S).half(), g.half() * S)   # fl(S g) == S fl(g): bit-for-bit
S_bad = 1000.0                                     # not a power of two: rounding no longer commutes
n_diff = int(((g * S_bad).half() != (g.half().float() * S_bad).half()).sum())
print(f"power-of-two scale: identical bits | scale 1000: {n_diff} of {g.numel()} values round differently")
assert n_diff > 0
# a tiny gradient: lost without scaling, recovered with scaling
tiny = torch.tensor([2e-8, 1e-7, 3e-6])
print("fp16(tiny)           =", tiny.half().float().tolist())
print("fp16(tiny*2^16)/2^16 =", ((tiny * 2 ** 16).half().float() / 2 ** 16).tolist())
assert tiny.half()[0] == 0 and (((tiny * 2 ** 16).half().float() / 2 ** 16 - tiny) / tiny).abs().max() < 1e-3
'''),
    md(r'''
### fp32 master weights
Even when the gradients are fine, the **update** can be swallowed by fp16: near 1.0 the fp16 spacing is $2^{-10}\approx 9.8\times10^{-4}$ (below 1 it is $2^{-11}\approx4.9\times10^{-4}$), so `w - 1e-4` **rounds back to w** in fp16.

Precisely: round-to-nearest maps $w+\delta$ back to $w$ whenever $|\delta| < \tfrac12\,\mathrm{ulp}(w)$, where $\mathrm{ulp}(w)\approx |w|\cdot 2^{-m}$ is the spacing of representable numbers at $w$. Here $\tfrac12\cdot 2^{-11}\approx 2.4\times10^{-4} > 10^{-4}$, so the update is lost **every step, deterministically** – it is not noise that averages out. The criterion is relative: an update is lost when $|\delta|/|w| \lesssim 2^{-m-1}$, i.e. $\approx 4.9\times10^{-4}$ for fp16 and $\approx 3.9\times10^{-3}$ for bf16. With $\text{lr}=10^{-4}$ and Adam (whose normalised step has size $\approx\text{lr}$), almost every update of an $O(1)$ weight falls below this threshold.
The fix: the optimizer holds an **fp32 master copy** (and fp32 Adam m, v), updates in fp32 at each step, then casts to fp16/bf16 for the forward pass. bf16 has a larger eps ($7.8\times10^{-3}$), so this problem is **even worse** -- which is why bf16 training must also keep fp32 master weights (or use stochastic rounding / Kahan summation).
'''),
    ex(r'''
def fp16_vs_master_sgd(w0, grad, lr, steps, low=torch.float16):
    """Constant-gradient SGD for `steps` steps, starting at w0 (float32 tensor).
    low-only:  w_low = (w_low - lr*grad) computed and stored in `low` dtype each step.
    master:    w_master (float32) -= lr*grad ; the model would use w_master.to(low).
    Return (w_low (low dtype), w_master (float32))."""
    # TODO
    raise NotImplementedError
''', r'''
def fp16_vs_master_sgd(w0, grad, lr, steps, low=torch.float16):
    """Return (w_low, w_master)."""
    w_low = w0.to(low)
    w_master = w0.clone().float()
    g_low = grad.to(low)
    for _ in range(steps):
        w_low = w_low - lr * g_low                  # result stays in low precision
        w_master = w_master - lr * grad.float()
    return w_low, w_master
'''),
    code(r'''
w0, g = torch.ones(4), torch.ones(4)
for dt in (torch.float16, torch.bfloat16):
    w_low, w_master = fp16_vs_master_sgd(w0, g, lr=1e-4, steps=100, low=dt)
    print(f"{str(dt):15s} low-only: {w_low[0].item():.4f}  master: {w_master[0].item():.4f}")
    assert w_low.dtype == dt and (w_low == 1).all(), "updates vanish in low precision"
    assert_close(w_master, torch.full((4,), 0.99), rtol=0, atol=1e-5)
print("✅ fp32 master weights keep small updates")
'''),
    md(r'''
### Autocast: which ops run in low precision and which stay in fp32 (CUDA rules; recite this table in the interview)

| Category | Representative ops | Under autocast | Reason |
|---|---|---|---|
| low-precision whitelist | `matmul`, `linear`, `conv*`, `bmm`, `baddbmm`, `addmm`, SDPA | fp16 / bf16 | Tensor Core throughput, error acceptable |
| fp32 list | `softmax`, `log_softmax`, `layer_norm`, `group_norm`, `norm`, `exp`, `log`, `pow`, `sum`/`cumsum`, `cross_entropy`, `nll_loss`, `mse_loss`, `binary_cross_entropy_with_logits` | **fp32** | exponentials / large dynamic range, long accumulations |
| unsafe | `binary_cross_entropy` (takes the log of probabilities) | raises an error | use `*_with_logits` |
| others | `relu`, `add`, `cat`, indexing | follow the input (promote to the widest type when there are multiple inputs) | elementwise, no accumulation |

Key points:
- autocast only changes the **compute dtype of ops**; the parameters stay fp32 (this is the master weights); `backward` does not need to be inside autocast.
- In your own attention, `q @ k.T` will be fp16, so it is best to `.float()` before the softmax; compute the statistics of RMSNorm/LayerNorm in fp32.
- **The CPU autocast lists differ** (e.g. on CPU softmax/layer_norm still output bf16 under bf16), which the code below shows -- don't infer GPU behavior from CPU behavior.
'''),
    code(r'''
x = torch.randn(4, 8); w = torch.randn(8, 8); ln = nn.LayerNorm(8)
with torch.autocast("cpu", dtype=torch.bfloat16):
    y = x @ w
    res = {"matmul": y.dtype, "softmax": F.softmax(y, -1).dtype, "layer_norm": ln(y).dtype,
           "cross_entropy": F.cross_entropy(y, torch.zeros(4, dtype=torch.long)).dtype}
print("CPU autocast(bf16) output dtypes:", res)
assert res["matmul"] == torch.bfloat16 and res["cross_entropy"] == torch.float32
assert ln.weight.dtype == torch.float32, "params stay fp32 under autocast"
'''),

    # ------------------------------------------------------------------ 3. CHECKPOINTING
    md(r'''
## 3 · Gradient checkpointing (activation recomputation)

**Interviewer:** *"Our video DiT runs out of memory on activations at long context. What can we do without changing the model? Show that it doesn't change the gradients."*

**Follow-ups**: hand-write an `autograd.Function` that "stores no intermediate activations in forward and recomputes them in backward"; how many checkpoints is cheapest to store? How much extra compute does it cost? What about dropout? What is the difference between `use_reentrant=True/False`?

### Concept
Normal training stores every layer's intermediate activations until backward. Checkpointing: in forward store only the **segment-boundary** inputs (run the segment interior under `no_grad`); when backward reaches that segment, **run the segment's forward again** (this time building the graph), then backward through it.
- Correctness: backward needs, for each op, the tensors it saved in forward (e.g. the input $X$ of $Y=XW$ to form $\partial L/\partial W = X^\top\,\partial L/\partial Y$). If the segment's forward is a **deterministic function** of its input and parameters, recomputing it from the stored segment input reproduces those saved tensors bit-for-bit → the gradients are **exactly the same** (not just close). Assumptions: same RNG state (dropout, see below), same parameters (no in-place update between forward and backward), deterministic kernels.
- Cost: roughly one extra forward. Why forward : backward ≈ 1 : 2: for a linear layer $Y = XW$ with $X\in\mathbb R^{B\times D}$, $W\in\mathbb R^{D\times H}$, forward is one matmul ($2BDH$ FLOPs), backward is two matmuls of the same size ($\partial L/\partial X = \partial L/\partial Y\,W^\top$ and $\partial L/\partial W = X^\top\partial L/\partial Y$). Matmuls dominate a transformer, so total compute goes from $F+2F=3F$ to $F+F+2F=4F$, about **+33%**.
- `use_reentrant=False` (recommended): based on saved-tensor hooks, supports kwargs, inputs that don't need grad, `torch.autograd.grad`, nesting, etc.; `True` is the old implementation with many pitfalls (e.g. when none of the inputs require grad, the gradient is None).

🗣️ *"Checkpointing trades compute for memory: inside each checkpointed segment we run forward without saving activations, keep only the segment input, and recompute the segment during backward. Gradients are identical as long as the recomputation is deterministic — which is why the RNG state is stashed and restored for dropout. It costs roughly one extra forward pass, so about 30 percent more compute."*
'''),
    ex(r'''
def run_blocks(blocks, x, ckpt_every=0):
    """Apply blocks (list of nn.Module) sequentially to x.
    ckpt_every = 0 -> plain forward.
    ckpt_every = k > 0 -> group consecutive blocks into segments of k (last may be shorter) and run each
    segment through torch.utils.checkpoint.checkpoint(segment_fn, h, use_reentrant=False)."""
    # TODO
    raise NotImplementedError
''', r'''
def run_blocks(blocks, x, ckpt_every=0):
    """Sequential forward with optional segment-wise checkpointing."""
    if ckpt_every <= 0:
        for b in blocks:
            x = b(x)
        return x
    for s in range(0, len(blocks), ckpt_every):
        seg = blocks[s:s + ckpt_every]
        def segment_fn(h, seg=seg):
            for b in seg:
                h = b(h)
            return h
        x = checkpoint(segment_fn, x, use_reentrant=False)
    return x
'''),
    code(r'''
torch.manual_seed(0)
D = 16
blocks = [nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.LayerNorm(D)).double() for _ in range(7)]
calls = {"n": 0}
for b in blocks:
    b.register_forward_pre_hook(lambda m, i: calls.__setitem__("n", calls["n"] + 1))
x = torch.randn(5, D, dtype=torch.float64, requires_grad=True)
params = [p for b in blocks for p in b.parameters()]

def grads_of(ckpt_every):
    for p in params:
        p.grad = None
    x.grad = None
    calls["n"] = 0
    out = run_blocks(blocks, x, ckpt_every)
    fwd_calls = calls["n"]
    out.pow(2).sum().backward()
    return out.detach(), [p.grad.clone() for p in params] + [x.grad.clone()], fwd_calls, calls["n"]

out0, g0, f0, t0 = grads_of(0)
for k in (1, 3, 7):
    out1, g1, f1, t1 = grads_of(k)
    assert_close(out1, out0)
    for a, b in zip(g1, g0):
        assert_close(a, b, rtol=0, atol=1e-12)
    assert f1 == 7 and t1 == 14, (f1, t1)   # every block is recomputed once in backward
assert t0 == 7
print("✅ checkpointed gradients identical; blocks run 7 times plain, 14 times with checkpointing")
'''),
    md(r'''
### Hand-written "recompute in backward"
The `autograd.Function` version:
- `forward(ctx, fn, x, *params)`: compute `fn(x)` under `torch.no_grad()` and **save only x** (not the intermediate results). Note that `params` must also be passed as inputs to `apply`, so that autograd sends gradients back to the parameters.
- `backward(ctx, grad_out)`: under `torch.enable_grad()` rerun `fn` on `x.detach().requires_grad_()`, then `torch.autograd.grad(out, [x, *params], grad_out)`; the number of return values must match the number of forward inputs one-to-one (`None` for `fn`).
'''),
    ex(r'''
class RecomputeFn(torch.autograd.Function):
    """out = fn(x) where fn is a module whose parameters are passed as *params.
    forward: run fn under no_grad, save only x (ctx.save_for_backward(x)); keep fn and params on ctx.
    backward: recompute fn(x_detached_requiring_grad) with grad enabled and return
              (None, grad_x or None if x does not require grad, *grad_params)."""
    @staticmethod
    def forward(ctx, fn, x, *params):
        # TODO
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad_out):
        # TODO
        raise NotImplementedError

def checkpoint_block(block, x):
    return RecomputeFn.apply(block, x, *block.parameters())
''', r'''
class RecomputeFn(torch.autograd.Function):
    """out = fn(x); stores only x, recomputes fn in backward."""
    @staticmethod
    def forward(ctx, fn, x, *params):
        ctx.fn, ctx.params = fn, params
        ctx.save_for_backward(x)
        with torch.no_grad():
            return fn(x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        need_x = ctx.needs_input_grad[1]
        with torch.enable_grad():
            x_ = x.detach().requires_grad_(need_x)
            out = ctx.fn(x_)
        inputs = ([x_] if need_x else []) + list(ctx.params)
        grads = torch.autograd.grad(out, inputs, grad_out, allow_unused=True)
        gx = grads[0] if need_x else None
        gparams = grads[1:] if need_x else grads
        return (None, gx, *gparams)

def checkpoint_block(block, x):
    return RecomputeFn.apply(block, x, *block.parameters())
'''),
    code(r'''
torch.manual_seed(1)
blk = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 8)).double()
head = nn.Linear(8, 1).double()
x = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)

def all_grads():
    return [p.grad.clone() for p in list(blk.parameters()) + list(head.parameters())] + [x.grad.clone()]

head(blk(x)).sum().backward(); g_ref = all_grads()
for p in list(blk.parameters()) + list(head.parameters()):
    p.grad = None
x.grad = None
y = checkpoint_block(blk, x)
assert y.grad_fn is not None and type(y.grad_fn).__name__.startswith("RecomputeFn")
head(y).sum().backward(); g_ck = all_grads()
for a, b in zip(g_ck, g_ref):
    assert_close(a, b, rtol=0, atol=1e-12)
# input that does not require grad (e.g. the first block's input)
x_ng = torch.randn(6, 8, dtype=torch.float64)
for p in blk.parameters():
    p.grad = None
checkpoint_block(blk, x_ng).sum().backward()
assert all(p.grad is not None for p in blk.parameters())
assert torch.autograd.gradcheck(lambda inp: RecomputeFn.apply(blk, inp, *blk.parameters()),
                                (torch.randn(3, 8, dtype=torch.float64, requires_grad=True),))
print("✅ RecomputeFn: same grads as normal backward, gradcheck passes")
'''),
    md(r'''
### How many checkpoints to store? The $\sqrt N$ rule
**Model and assumptions.** $N$ layers in a chain, each layer's saved activations counted as 1 unit (equal-size layers), split into $k$ contiguous segments of $\lceil N/k\rceil$ layers. Backward processes segments from last to first and frees a segment's recomputed activations before moving on.
- always stored: the $k$ segment-boundary inputs → $k$ units for the whole backward pass;
- when backward reaches a segment, that segment is temporarily recomputed with its graph → at most $\lceil N/k \rceil$ units at a time.

**Derivation.** Peak memory $M(k) = k + \lceil N/k\rceil$. Ignoring the ceiling, $M(k)=k+N/k$ and
$$M'(k) = 1 - \frac{N}{k^2} = 0 \;\Rightarrow\; k^\star=\sqrt N,\qquad M(k^\star)=2\sqrt N,$$
and it is a minimum because $M''(k)=2N/k^3>0$. Equivalently, by AM–GM, $k + N/k \ge 2\sqrt{k\cdot N/k} = 2\sqrt N$ with equality iff $k = N/k$. Without checkpointing the peak is $N$, so memory drops from $O(N)$ to $O(\sqrt N)$.

Worked numbers: $N=100$: $k=1$ gives $1+100=101$ (store the input, recompute everything at once – no saving), $k=100$ gives $100+1=101$ (store every layer input – no saving either), $k=10$ gives $10+10=20$.

**Compute.** Every layer's forward runs twice (once without graph, once during backward), so the overhead is one extra forward regardless of $k$: $\approx +33\%$ with the 1 : 2 ratio above. (Recursively checkpointing inside segments brings memory down to $O(\log N)$ at $O(N\log N)$ compute; nobody does this for transformers because the $\sqrt N$ point is already cheap.)
In practice (Megatron / FSDP) it is usually **one checkpoint per transformer block**, or **selective checkpointing** (recompute only the cheap but memory-heavy parts, such as attention's softmax/dropout, and keep the matmul outputs).
'''),
    ex(r'''
def ckpt_peak_activation(N, k):
    """N layers (1 unit of activation each) split into k segments of ceil(N/k) layers.
    Peak activation units = k + ceil(N/k)   (k = N means one layer per segment)."""
    # TODO
    raise NotImplementedError

def best_num_segments(N):
    """Return (k*, peak) minimising ckpt_peak_activation over k in 1..N (smallest k on ties)."""
    # TODO
    raise NotImplementedError
''', r'''
def ckpt_peak_activation(N, k):
    """k stored segment inputs + one recomputed segment."""
    return k + math.ceil(N / k)

def best_num_segments(N):
    """argmin over k (smallest k on ties)."""
    best = min(range(1, N + 1), key=lambda k: (ckpt_peak_activation(N, k), k))
    return best, ckpt_peak_activation(N, best)
'''),
    code(r'''
assert same_values(best_num_segments(100), (10, 20))
assert same_values(best_num_segments(64), (8, 16))
assert ckpt_peak_activation(100, 1) == 101 and ckpt_peak_activation(100, 100) == 101
for N in (16, 48, 100, 1000):
    k, peak = best_num_segments(N)
    assert peak == math.ceil(2 * math.sqrt(N)), (N, k, peak)     # optimum ~ 2 sqrt(N) at k ~ sqrt(N)
    assert 0.5 * math.sqrt(N) <= k <= 1.5 * math.sqrt(N)
fwd, bwd = 1.0, 2.0
print(f"extra compute with full recompute: {(fwd + bwd + fwd) / (fwd + bwd) - 1:.0%}")
print("✅ sqrt(N) checkpointing math")
'''),
    md(r'''
### RNG pitfall: dropout + checkpoint
On recomputation dropout must use the **same mask**, otherwise the forward output and the computation graph used by backward are inconsistent → the gradients are wrong (and **no error is raised**).
`checkpoint(..., preserve_rng_state=True)` (the default) saves the CPU/CUDA RNG state during forward and restores it on recomputation. Turning it off saves a tiny bit of overhead, but is only safe when the segment has no randomness.
(In diffusion models the same applies if the segment contains sampled noise `torch.randn`.)
'''),
    code(r'''
torch.manual_seed(0)
net = nn.Sequential(nn.Linear(16, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 1)).double().train()
xin = torch.randn(32, 16, dtype=torch.float64)

def grads_with(mode):
    net.zero_grad()
    torch.manual_seed(123)
    if mode == "plain":
        out = net(xin)
    else:
        out = checkpoint(net, xin, use_reentrant=False, preserve_rng_state=(mode == "preserve"))
    out.sum().backward()
    return torch.cat([p.grad.flatten() for p in net.parameters()])

g_plain, g_keep, g_lose = grads_with("plain"), grads_with("preserve"), grads_with("no_preserve")
assert_close(g_keep, g_plain, rtol=0, atol=1e-12)
assert not torch.allclose(g_lose, g_plain), "different dropout mask in recompute -> wrong grads"
print(f"preserve_rng_state=False: rel grad error {((g_lose - g_plain).norm() / g_plain.norm()).item():.2f} (silently wrong)")
print("✅ RNG state caveat")
'''),

    # ------------------------------------------------------------------ 4. DDP
    md(r'''
## 4 · Data parallel: simulating DDP in a single process

**Interviewer:** *"Simulate data-parallel training with K workers on one process. Show that it's equivalent to big-batch training. When is it NOT equivalent?"*

### Concept
**Notation.** $K$ ranks; rank $k$ holds shard $\mathcal B_k$ with $n_k=|\mathcal B_k|$ samples, $N=\sum_k n_k$; $\ell_i(\theta)$ is the per-sample loss; all ranks hold identical $\theta$. Rank $k$ computes the gradient of its local **mean** loss, $g_k = \frac1{n_k}\sum_{i\in\mathcal B_k}\nabla\ell_i$. The target is the large-batch gradient $g^\star = \frac1N\sum_{i=1}^N\nabla\ell_i$. During backward DDP **all-reduces to average** the gradients: $\bar g = \frac1K\sum_k g_k$.

**Derivation.** Substitute $g_k$:
$$\bar g = \frac1K\sum_{k=1}^K \frac{1}{n_k}\sum_{i\in\mathcal B_k}\nabla\ell_i = \sum_{k}\sum_{i\in\mathcal B_k}\underbrace{\frac{1}{K\,n_k}}_{\text{weight of sample } i}\nabla\ell_i .$$
- When **every shard has the same size** $n_k = N/K$: each weight is $\frac{1}{K\cdot N/K}=\frac1N$, so $\bar g = g^\star$ exactly ✅ (gradients are linear in the loss, so the sum over samples can be split across ranks in any way).
- **Shards of different sizes** (a last partial batch, `drop_last=False`, a per-token loss where each rank has a different token count): the weight $\frac{1}{Kn_k}$ is larger for small shards, i.e. simple averaging **over-weights samples in small shards**. Worked example ($N=10$, $K=3$, shards $4,3,3$): weights $\frac1{12}$ vs $\frac19$ vs the correct $\frac1{10}$. The fix is to weight by count, $\sum_k n_k g_k / \sum_k n_k = \frac1N\sum_k\sum_{i\in\mathcal B_k}\nabla\ell_i = g^\star$; in implementation, use a **local sum-loss** $\sum_{i\in\mathcal B_k}\ell_i$, all-reduce with **sum**, and divide by the global count $N$ (which must itself be all-reduced, since no rank knows the other $n_k$).
- **Mean vs sum reduction:** DDP always divides by $K$. If each rank uses a sum-loss and you forget the rescaling, you get $\frac1K\sum_i\nabla\ell_i = \frac{N}{K}g^\star$ – the right direction but an effective learning rate $N/K$ times too large (it also changes when you change the batch size).
- **BatchNorm**: each rank uses only local batch statistics → not equivalent to the large batch (more noticeable when the local batch is small). `SyncBatchNorm` all-reduces `(count, sum, sumsq)` to obtain the global mean and variance.
- **Gradient bucketing**: DDP does not wait for all of backward to finish before communicating; instead it packs parameters into ~25MB buckets in **reverse order**, and as soon as all gradients in a bucket are ready it launches an async all-reduce, **overlapping** with the rest of backward.

🗣️ *"All-reduce averaging gives exactly the big-batch gradient only if every rank's loss is a mean over the same number of samples. With uneven shards — or token-level losses where sequence lengths differ — I'd reduce with a sum locally and divide by the globally all-reduced count."*
'''),
    ex(r'''
def ddp_simulated_grads(model, loss_fn, X, Y, K, weighted=False):
    """Split (X, Y) into K shards with torch.tensor_split along dim 0 (sizes may differ by 1).
    Each rank uses copy.deepcopy(model), computes loss_fn(replica(X_k), Y_k) (mean-reduced) and backward.
    All-reduce:  weighted=False -> plain average over ranks (what DDP does);
                 weighted=True  -> sum_k n_k * g_k / sum_k n_k.
    Return list of tensors (one per parameter of model, same order)."""
    # TODO
    raise NotImplementedError
''', r'''
def ddp_simulated_grads(model, loss_fn, X, Y, K, weighted=False):
    """Per-rank grads on shards, then (weighted) average."""
    per_rank, counts = [], []
    for Xk, Yk in zip(torch.tensor_split(X, K), torch.tensor_split(Y, K)):
        replica = copy.deepcopy(model)
        replica.zero_grad()
        loss_fn(replica(Xk), Yk).backward()
        per_rank.append([p.grad.detach().clone() for p in replica.parameters()])
        counts.append(Xk.shape[0])
    w = torch.tensor(counts, dtype=X.dtype) / sum(counts) if weighted else torch.full((K,), 1.0 / K, dtype=X.dtype)
    return [sum(w[k] * per_rank[k][j] for k in range(K)) for j in range(len(per_rank[0]))]
'''),
    code(r'''
torch.manual_seed(0)
model = nn.Sequential(nn.Linear(6, 16), nn.Tanh(), nn.Linear(16, 2)).double()
loss_fn = nn.MSELoss()

def full_batch_grads(X, Y):
    model.zero_grad(); loss_fn(model(X), Y).backward()
    return [p.grad.clone() for p in model.parameters()]

X, Y = torch.randn(12, 6, dtype=torch.float64), torch.randn(12, 2, dtype=torch.float64)
for a, b in zip(ddp_simulated_grads(model, loss_fn, X, Y, K=4), full_batch_grads(X, Y)):
    assert_close(a, b, rtol=0, atol=1e-12)
# uneven shards: N=10, K=3 -> 4,3,3
X, Y = X[:10], Y[:10]
ref = full_batch_grads(X, Y)
plain = ddp_simulated_grads(model, loss_fn, X, Y, K=3)
wtd = ddp_simulated_grads(model, loss_fn, X, Y, K=3, weighted=True)
err_plain = max((a - b).abs().max().item() for a, b in zip(plain, ref))
for a, b in zip(wtd, ref):
    assert_close(a, b, rtol=0, atol=1e-12)
assert err_plain > 1e-6
print(f"uneven shards: plain-average max err {err_plain:.2e}, count-weighted exact")
print("✅ DDP simulation")
'''),
    md(r'''
### SyncBatchNorm statistics
Each rank computes $(n_k, \sum x, \sum x^2)$ locally; after an all-reduce (sum):
$\mu = \frac{\sum_k S_k}{\sum_k n_k}$, $\sigma^2 = \frac{\sum_k Q_k}{\sum_k n_k} - \mu^2$ (BN uses the biased var in training).
Numerically, $E[x^2]-\mu^2$ risks cancellation; real implementations use Welford / parallel merging of $(n,\mu,M_2)$; float64 is enough here.
'''),
    ex(r'''
def sync_bn_stats(shards):
    """shards: list of (n_k, C) tensors (one per rank, n_k may differ).
    Each rank computes (count, sum over batch, sum of squares); 'all-reduce' = sum across ranks.
    Return (mean (C,), biased var (C,)) of the concatenated batch."""
    # TODO
    raise NotImplementedError
''', r'''
def sync_bn_stats(shards):
    """Global BN statistics from per-rank (count, sum, sumsq)."""
    n = sum(s.shape[0] for s in shards)
    S = sum(s.sum(0) for s in shards)
    Q = sum((s * s).sum(0) for s in shards)
    mean = S / n
    return mean, Q / n - mean * mean
'''),
    code(r'''
torch.manual_seed(0)
shards = [torch.randn(n, 4, dtype=torch.float64) * 3 + 1 for n in (5, 8, 2)]
full = torch.cat(shards)
mean, var = sync_bn_stats(shards)
assert_close(mean, full.mean(0)); assert_close(var, full.var(0, unbiased=False))
# local BN (no sync) normalises differently from big-batch BN
bn = nn.BatchNorm1d(4, affine=False).double().train()
local = torch.cat([bn(s) for s in shards])
global_ = bn(full)
synced = (full - mean) / torch.sqrt(var + bn.eps)
assert_close(synced, global_)
print(f"local-BN vs global-BN max diff: {(local - global_).abs().max().item():.3f}")
assert (local - global_).abs().max() > 0.05
print("✅ sync_bn_stats")
'''),
    ex(r'''
def make_grad_buckets(param_numels, bucket_cap):
    """Params are given in registration (forward) order; grads become ready roughly in REVERSE order.
    Walk params in reverse; start a new bucket when adding the next param would exceed bucket_cap
    (a param larger than the cap gets its own bucket). Return list of lists of param indices,
    in the order buckets are launched."""
    # TODO
    raise NotImplementedError
''', r'''
def make_grad_buckets(param_numels, bucket_cap):
    """Greedy reverse-order bucketing (DDP-style)."""
    buckets, cur, cur_size = [], [], 0
    for i in reversed(range(len(param_numels))):
        n = param_numels[i]
        if cur and cur_size + n > bucket_cap:
            buckets.append(cur)
            cur, cur_size = [], 0
        cur.append(i)
        cur_size += n
    if cur:
        buckets.append(cur)
    return buckets
'''),
    code(r'''
assert make_grad_buckets([10, 20, 30, 40, 100], 60) == [[4], [3], [2, 1, 0]]
assert make_grad_buckets([5, 5, 5], 100) == [[2, 1, 0]]
assert make_grad_buckets([], 10) == []
b = make_grad_buckets([3] * 10, 7)
assert sorted(i for bb in b for i in bb) == list(range(10)) and all(len(bb) == 2 for bb in b)
print("✅ make_grad_buckets (reverse order, cap respected)")
'''),

    # ------------------------------------------------------------------ 5. FSDP / ZeRO
    md(r'''
## 5 · FSDP / ZeRO: sharding parameters, gradients, optimizer state

**Interviewer:** *"A 7B model with Adam doesn't fit on one 80GB GPU even with DDP. Explain ZeRO stages and simulate ZeRO-3 for a flat parameter vector. Prove it matches unsharded Adam."*

### Concept
Three collective-communication primitives ($K$ ranks, vector length $N$):
- **all-gather**: each rank has one piece → every rank gets the full vector.
- **reduce-scatter**: each rank has the full vector → after summing (averaging), **each rank keeps only its own piece**.
- **all-reduce** = reduce-scatter + all-gather (this is how ring all-reduce is implemented, with communication volume $\approx 2N$).

One ZeRO-3 / FSDP step:
1. Before forward: **all-gather** the parameters (layer by layer, discarded after use);
2. During backward all-gather the parameters once more, compute the full gradient, then **reduce-scatter**;
3. Each rank updates **its own parameter shard** using only **its own gradient shard**, and Adam's $m, v$ are also stored for that shard only.

Because Adam is **elementwise**, the sharded update is **exactly equivalent** to the unsharded one. Proof sketch: Adam's update for coordinate $j$ is
$$m_j\leftarrow\beta_1 m_j+(1-\beta_1)g_j,\quad v_j\leftarrow\beta_2 v_j+(1-\beta_2)g_j^2,\quad \theta_j\leftarrow\theta_j-\eta\,\frac{m_j/(1-\beta_1^t)}{\sqrt{v_j/(1-\beta_2^t)}+\epsilon},$$
which reads only $(\theta_j, m_j, v_j, g_j)$ and the global step count $t$. Partitioning the index set $\{1,\dots,\Psi\}$ into $K$ disjoint shards therefore partitions the computation; rank $k$ needs only $g_j$ for $j$ in its shard, which is exactly what reduce-scatter delivers (the averaged gradient, as in DDP). (Operations that need global information: grad-norm clipping must first all-reduce the per-shard sums of squares; LAMB/LARS's per-layer trust ratio and matrix optimizers such as Shampoo need extra handling.)
When the size is not divisible, **pad** to a multiple of $K$ (this is what FSDP's `FlatParameter` does); the padded part has zero gradient and does not affect the result.

🗣️ *"Since Adam is elementwise, each rank can own a contiguous slice of the flattened parameters and the corresponding optimizer state. We all-gather parameters just in time for forward and backward, reduce-scatter gradients so each rank only receives the averaged gradient for its own slice, and step locally. The result is bit-for-bit the same update as unsharded Adam, up to floating-point reduction order."*
'''),
    ex(r'''
def shard_flat(flat, K):
    """Pad 1-D `flat` with zeros to a multiple of K, return list of K equal-size shards (clones)."""
    # TODO
    raise NotImplementedError

def all_gather(shards, numel):
    """Concatenate shards and drop the padding -> (numel,)."""
    # TODO
    raise NotImplementedError

def reduce_scatter(full_grads, K):
    """full_grads: list of K unpadded (numel,) gradients (one per rank).
    Average across ranks, then return the K shards (padded like shard_flat)."""
    # TODO
    raise NotImplementedError
''', r'''
def shard_flat(flat, K):
    """Pad to a multiple of K and split into K equal shards."""
    pad = (-flat.numel()) % K
    padded = torch.cat([flat, flat.new_zeros(pad)])
    return [c.clone() for c in padded.chunk(K)]

def all_gather(shards, numel):
    """Concatenate and strip padding."""
    return torch.cat(list(shards))[:numel]

def reduce_scatter(full_grads, K):
    """Average over ranks then shard."""
    return shard_flat(torch.stack(full_grads).mean(0), K)
'''),
    code(r'''
v = torch.arange(10.0)
sh = shard_flat(v, 4)
assert [s.numel() for s in sh] == [3, 3, 3, 3] and sh[3].tolist() == [9.0, 0.0, 0.0]
assert_close(all_gather(sh, 10), v)
gs = [torch.full((10,), float(k)) for k in range(4)]
rs = reduce_scatter(gs, 4)
assert rs[0].tolist() == [1.5] * 3 and rs[3].tolist() == [1.5, 0.0, 0.0]
assert len(shard_flat(torch.arange(8.0), 4)[0]) == 2
print("✅ shard_flat / all_gather / reduce_scatter")
'''),
    ex(r'''
def zero3_train(flat0, loss_fn, data_shards, steps, lr=1e-2):
    """Simulate ZeRO-3 with K = len(data_shards) ranks.
    flat0: (numel,) float64 initial params. loss_fn(flat_params, X, Y) -> scalar mean loss.
    Each rank k owns shard k of the padded params as an nn.Parameter with its OWN torch.optim.Adam(lr=lr).
    Each step: all-gather full params -> every rank computes grad of its loss on data_shards[k]
    w.r.t. a fresh copy of the full params -> reduce_scatter (average) -> each rank sets its shard .grad
    and steps its own optimizer.
    Return (final full params (numel,), list of K optimizers)."""
    # TODO
    raise NotImplementedError
''', r'''
def zero3_train(flat0, loss_fn, data_shards, steps, lr=1e-2):
    """ZeRO-3 simulation; see stub docstring."""
    K, numel = len(data_shards), flat0.numel()
    params = [nn.Parameter(s) for s in shard_flat(flat0.detach(), K)]
    opts = [torch.optim.Adam([p], lr=lr) for p in params]
    for _ in range(steps):
        full = all_gather([p.detach() for p in params], numel)          # every rank sees the same full params
        grads = []
        for X, Y in data_shards:                                         # rank k's forward/backward
            w = full.clone().requires_grad_(True)
            loss_fn(w, X, Y).backward()
            grads.append(w.grad)
        for p, g, opt in zip(params, reduce_scatter(grads, K), opts):    # local update of own shard only
            p.grad = g
            opt.step()
            p.grad = None
    return all_gather([p.detach() for p in params], numel), opts
'''),
    code(r'''
torch.manual_seed(0)
D_in, D_out, K = 5, 3, 4
numel = D_out * D_in + D_out          # 18 -> padded to 20, shard size 5

def lin_loss(w, X, Y):
    W, b = w[: D_out * D_in].view(D_out, D_in), w[D_out * D_in:]
    return ((X @ W.T + b - Y) ** 2).mean()

flat0 = torch.randn(numel, dtype=torch.float64)
data = [(torch.randn(8, D_in, dtype=torch.float64), torch.randn(8, D_out, dtype=torch.float64)) for _ in range(K)]
final, opts = zero3_train(flat0, lin_loss, data, steps=25, lr=0.05)

# reference: unsharded Adam on the full-batch loss (equal shard sizes -> mean of rank grads)
p_ref = nn.Parameter(flat0.clone()); opt_ref = torch.optim.Adam([p_ref], lr=0.05)
X_all, Y_all = torch.cat([d[0] for d in data]), torch.cat([d[1] for d in data])
for _ in range(25):
    opt_ref.zero_grad(); lin_loss(p_ref, X_all, Y_all).backward(); opt_ref.step()
assert_close(final, p_ref.detach(), rtol=0, atol=1e-12)
state_sizes = [o.state[o.param_groups[0]["params"][0]]["exp_avg"].numel() for o in opts]
assert state_sizes == [5, 5, 5, 5], "each rank stores Adam state only for its shard"
print("✅ ZeRO-3 simulation == unsharded Adam (float64); per-rank Adam state numel:", state_sizes)
'''),
    md(r'''
### Memory ledger (mixed-precision Adam, $\Psi$ parameters, $K$ ranks)
**Bytes per parameter** (the "model states"; $K=N_d$ is the data-parallel degree):

| Tensor | dtype | bytes/param | why it exists |
|---|---|---|---|
| working parameter | fp16/bf16 | 2 | used by forward/backward matmuls |
| gradient | fp16/bf16 | 2 | produced by backward |
| master parameter | fp32 | 4 | small updates survive (see §2) |
| Adam $m$ | fp32 | 4 | first moment |
| Adam $v$ | fp32 | 4 | second moment |
| **total** | | **16** | $2+2+(4+4+4)$; the last 12 B are the "optimizer state" |

Each ZeRO stage moves one more group from "replicated" (cost $b\Psi$ on every rank) to "sharded" (cost $b\Psi/K$ per rank):

| Stage | What is sharded | Memory per rank |
|---|---|---|
| DDP (0) | nothing | $(2+2+12)\Psi = 16\Psi$ |
| ZeRO-1 | optimizer state | $(2+2)\Psi + 12\Psi/K = 4\Psi + 12\Psi/K$ |
| ZeRO-2 | + gradients | $2\Psi + (2+12)\Psi/K = 2\Psi + 14\Psi/K$ |
| ZeRO-3 / FSDP full-shard | + parameters | $(2+2+12)\Psi/K = 16\Psi/K$ |

As $K\to\infty$ the per-rank memory tends to $4\Psi$, $2\Psi$, $0$ for stages 1, 2, 3: only ZeRO-3 removes the replicated floor.
7B model: $16\times 7\cdot10^9 = 112$ GB in total (does not fit on a single 80GB card, and DDP replicates all of it); with $K=64$: ZeRO-1 $28 + 84/64 = 29.3$ GB, ZeRO-2 $14 + 98/64 = 15.5$ GB, ZeRO-3 $112/64 = 1.75$ GB per card (**excluding activations, temporary all-gather buffers, and fragmentation**).

Communication (elements sent per rank per step, ignoring the factor $(K-1)/K$ of ring algorithms): a ring all-reduce of $\Psi$ elements = reduce-scatter ($\Psi$) + all-gather ($\Psi$) = $2\Psi$. ZeRO-1/2 is the same as DDP at $\approx 2\Psi$ (reduce-scatter the gradients, update the own shard, all-gather the updated parameters); ZeRO-3 is $\approx 3\Psi$ (one parameter all-gather each in forward and backward, because parameters are freed after use, + a gradient reduce-scatter), i.e. 1.5× DDP.
'''),
    ex(r'''
def zero_bytes_per_rank(num_params, K, stage):
    """Mixed-precision Adam: 2 B params + 2 B grads + 12 B optimizer state per parameter.
    stage 0: 16P ; 1: 4P + 12P/K ; 2: 2P + 14P/K ; 3: 16P/K. Return bytes (float)."""
    # TODO
    raise NotImplementedError
''', r'''
def zero_bytes_per_rank(num_params, K, stage):
    """Per-rank model-state memory in bytes."""
    P = float(num_params)
    params, grads, optim = 2 * P, 2 * P, 12 * P
    if stage == 0:
        return params + grads + optim
    if stage == 1:
        return params + grads + optim / K
    if stage == 2:
        return params + (grads + optim) / K
    if stage == 3:
        return (params + grads + optim) / K
    raise ValueError(stage)
'''),
    code(r'''
GB = 1e9
P7 = 7e9
assert math.isclose(zero_bytes_per_rank(P7, 64, 0) / GB, 112.0)          # 16 bytes/param
assert math.isclose(zero_bytes_per_rank(P7, 64, 1) / GB, 29.3125)        # 28 + 84/64
assert math.isclose(zero_bytes_per_rank(P7, 64, 2) / GB, 15.53125)       # 14 + 98/64
assert math.isclose(zero_bytes_per_rank(P7, 64, 3) / GB, 1.75)
# ZeRO paper (7.5B, 64 GPUs): 120, 31.4, 16.6, 1.9 GB
paper = [round(zero_bytes_per_rank(7.5e9, 64, s) / GB, 1) for s in range(4)]
assert paper == [120.0, 31.4, 16.6, 1.9], paper
for s in range(4):
    print(f"ZeRO-{s}: 7B on 64 ranks -> {zero_bytes_per_rank(P7, 64, s) / GB:8.3f} GB/rank")
print("✅ ZeRO memory accounting")
'''),

    # ------------------------------------------------------------------ 6. TP
    md(r'''
## 6 · Tensor parallel: Megatron MLP

**Interviewer:** *"Split a transformer MLP across K GPUs with only one all-reduce in the forward pass."*

MLP: $y = \text{GELU}(xW_1^\top + b_1)\,W_2^\top + b_2$, $W_1\in\mathbb R^{H\times D}$, $W_2\in\mathbb R^{D\times H}$.
- **First layer column-parallel**: split $W_1$ (and $b_1$) along the **output dim H** → each rank gets one slice $h_k$ of the hidden. GELU is **elementwise**, so each rank can apply it independently with no communication.
- **Second layer row-parallel**: split $W_2$ along the **input dim H** → each rank computes a **partial sum** $y_k = h_k W_{2,k}^\top$, and $y=\sum_k y_k + b_2$.
- Communication: forward has 1 **all-reduce** after the row-parallel layer (Megatron's $g$ operator); backward has 1 all-reduce at the input of the column-parallel layer (the $f$ operator: identity in forward / all-reduce in backward, because $\partial L/\partial x = \sum_k \partial L_k/\partial x$). $b_2$ may only be added once (after the all-reduce).
- The reverse (row first, then column) does not work: if the first layer is split along the input dim, what you get is a **partial sum**, which must be communicated before passing through GELU ($\text{GELU}(a+b)\ne\text{GELU}(a)+\text{GELU}(b)$).

**Correctness proof (block matrix multiplication).** Notation: $x\in\mathbb R^{B\times D}$ (rows = tokens), $H$ divisible by $K$, $H_k = H/K$. Split $W_1$ into $K$ row blocks and $W_2$ into $K$ column blocks:
$$W_1=\begin{bmatrix}W_1^{(1)}\\ \vdots\\ W_1^{(K)}\end{bmatrix},\ W_1^{(k)}\in\mathbb R^{H_k\times D},\qquad W_2=\big[W_2^{(1)}\ \cdots\ W_2^{(K)}\big],\ W_2^{(k)}\in\mathbb R^{D\times H_k},$$
and $b_1 = [b_1^{(1)},\dots,b_1^{(K)}]$ accordingly.
1. *First matmul.* $xW_1^\top = \big[xW_1^{(1)\top}\ \cdots\ xW_1^{(K)\top}\big]$ (transposing a row-block matrix gives a column-block matrix), so rank $k$ computes the $k$-th block of columns $a_k = xW_1^{(k)\top}+b_1^{(k)}\in\mathbb R^{B\times H_k}$ with **no communication** (every rank has the full $x$).
2. *Nonlinearity.* GELU acts elementwise, so $\text{GELU}([a_1\ \cdots\ a_K]) = [\text{GELU}(a_1)\ \cdots\ \text{GELU}(a_K)] = [h_1\ \cdots\ h_K]$. Any elementwise op (bias, activation, dropout with independent masks) commutes with a column split.
3. *Second matmul.* Block inner product: $h W_2^\top = [h_1\ \cdots\ h_K]\begin{bmatrix}W_2^{(1)\top}\\ \vdots\\ W_2^{(K)\top}\end{bmatrix} = \sum_{k=1}^K h_k W_2^{(k)\top}$. Each term $y_k\in\mathbb R^{B\times D}$ lives on rank $k$; the sum is **one all-reduce**. $b_2$ is not split by this sum, so it is added once, after it.
4. *Backward.* $x$ feeds all $K$ branches, $y = \sum_k y_k(x) + b_2$. By the multivariate chain rule, $\frac{\partial L}{\partial x} = \sum_k \big(\frac{\partial y_k}{\partial x}\big)^{\!\top}\frac{\partial L}{\partial y}$: each rank computes its own term locally (it has $\partial L/\partial y$, which the forward all-reduce made identical on all ranks), and **one all-reduce** sums them. The weight gradients $\partial L/\partial W_1^{(k)}$, $\partial L/\partial W_2^{(k)}$ need no communication.

Cost per MLP: weights $2HD/K$ per rank; communication one all-reduce of $B\times D$ activations in forward and one in backward.

🗣️ *"Column-parallel first so each rank owns a slice of the hidden units and can apply GELU locally; row-parallel second so each rank produces a partial sum of the output. One all-reduce after the second matmul in forward, and one all-reduce on the input gradient in backward. Attention is split the same way, by heads."*
'''),
    ex(r'''
def tp_mlp(x, W1, b1, W2, b2, K):
    """x (B, D), W1 (H, D), b1 (H,), W2 (D, H), b2 (D,); H divisible by K.
    Rank k holds W1[k-th chunk of rows], b1[k-th chunk], W2[:, k-th chunk of columns].
    partial_k = gelu(x @ W1_k.T + b1_k) @ W2_k.T ; y = sum_k partial_k + b2 (all-reduce, bias added once).
    Return (y (B, D), list of K partials)."""
    # TODO
    raise NotImplementedError
''', r'''
def tp_mlp(x, W1, b1, W2, b2, K):
    """Megatron column->row parallel MLP, simulated."""
    partials = []
    for W1_k, b1_k, W2_k in zip(W1.chunk(K, 0), b1.chunk(K, 0), W2.chunk(K, 1)):
        h_k = F.gelu(x @ W1_k.T + b1_k)              # column parallel: local hidden slice
        partials.append(h_k @ W2_k.T)                 # row parallel: partial sum of output
    y = torch.stack(partials).sum(0) + b2             # all-reduce, then bias once
    return y, partials
'''),
    code(r'''
torch.manual_seed(0)
B, D, H, K = 4, 6, 16, 4
x = torch.randn(B, D, dtype=torch.float64)
W1, b1 = torch.randn(H, D, dtype=torch.float64), torch.randn(H, dtype=torch.float64)
W2, b2 = torch.randn(D, H, dtype=torch.float64), torch.randn(D, dtype=torch.float64)
y_full = F.gelu(x @ W1.T + b1) @ W2.T + b2
y_tp, parts = tp_mlp(x, W1, b1, W2, b2, K)
assert_close(y_tp, y_full)
assert len(parts) == K and parts[0].shape == (B, D)
# wrong split: row-parallel first layer -> GELU of partial sums != GELU of sum
partial_pre = [x[:, c] @ W1[:, c].T for c in torch.arange(D).chunk(2)]
assert not torch.allclose(sum(F.gelu(p) for p in partial_pre), F.gelu(sum(partial_pre)))
# backward all-reduce (f operator): input grad = sum of per-rank input grads
gy = torch.randn(B, D, dtype=torch.float64)
xg = x.clone().requires_grad_(True)
(F.gelu(xg @ W1.T + b1) @ W2.T).backward(gy)
gx_sum = 0
for W1_k, b1_k, W2_k in zip(W1.chunk(K, 0), b1.chunk(K, 0), W2.chunk(K, 1)):
    xk = x.clone().requires_grad_(True)
    (F.gelu(xk @ W1_k.T + b1_k) @ W2_k.T).backward(gy)
    gx_sum = gx_sum + xk.grad
assert_close(gx_sum, xg.grad)
print("✅ tensor-parallel MLP (forward all-reduce + backward all-reduce)")
'''),

    # ------------------------------------------------------------------ 7. PP
    md(r'''
## 7 · Pipeline parallel: the GPipe bubble

$p$ stages, with the batch split into $m$ micro-batches. GPipe (all forwards first, then all backwards) takes $m+p-1$ time steps, in which each stage idles for $p-1$ steps, so

$$\text{bubble fraction} = \frac{p-1}{m+p-1}$$

**Derivation.** Assumptions: every stage takes time $t_f$ for the forward of one micro-batch and $t_b$ for its backward (balanced stages), communication time is ignored, and a stage processes one micro-batch at a time.
1. *Forward phase.* Micro-batch $j\in\{0,\dots,m-1\}$ can enter stage $s\in\{0,\dots,p-1\}$ only after stage $s-1$ finished it and after stage $s$ finished micro-batch $j-1$. By induction the forward of $(s,j)$ occupies the time slot $[(s+j)t_f,\ (s+j+1)t_f]$. The last one, $(p-1, m-1)$, ends at $(m+p-1)t_f$.
2. *Backward phase.* Symmetric, starting at the last stage: it lasts $(m+p-1)t_b$.
3. *Total time* $=(m+p-1)(t_f+t_b)$. Each stage does **useful** work $m(t_f+t_b)$, so its idle time is $(p-1)(t_f+t_b)$: stage $s$ waits $s$ slots before its first forward and $p-1-s$ slots after its last one (fill and drain).
4. *Bubble fraction* $=\dfrac{\text{idle}}{\text{total}} = \dfrac{(p-1)(t_f+t_b)}{(m+p-1)(t_f+t_b)} = \dfrac{p-1}{m+p-1}$, independent of $t_f, t_b$.

(Some papers instead report bubble time **relative to the ideal time** $m(t_f+t_b)$, which gives $(p-1)/m$; same schedule, different denominator.)

To get a bubble $\le \beta$: $\frac{p-1}{m+p-1}\le\beta \iff p-1 \le \beta(m+p-1) \iff m \ge \frac{(p-1)(1-\beta)}{\beta} = (p-1)(1/\beta - 1)$. Example: $p=8$, $\beta=0.1$ → $m\ge 63$.
- The bubble is small only when $m \gg p$, but GPipe has to cache the activations of $m$ micro-batches → **1F1B** (PipeDream-Flush) has the same bubble with peak activations of only $p$ micro-batches; **interleaved 1F1B** ($v$ virtual stages per device) reduces the bubble to about $\frac{p-1}{v\cdot m + p - 1}$, at the cost of more communication.
- Large models in practice usually use **3D parallelism**: TP (within a node, NVLink) × PP (across nodes) × DP/FSDP (outermost).

🗣️ *"With p stages and m micro-batches the pipeline takes m+p−1 steps, p−1 of which are fill and drain, so the bubble is (p−1)/(m+p−1). We want m at least about 4p, and 1F1B keeps activation memory bounded by p micro-batches instead of m."*
'''),
    ex(r'''
def gpipe_bubble(p, m):
    """Idle fraction of a GPipe schedule with p stages and m micro-batches."""
    # TODO
    raise NotImplementedError

def min_microbatches(p, target):
    """Smallest integer m with gpipe_bubble(p, m) <= target (0 < target < 1)."""
    # TODO
    raise NotImplementedError
''', r'''
def gpipe_bubble(p, m):
    """(p-1)/(m+p-1)."""
    return (p - 1) / (m + p - 1)

def min_microbatches(p, target):
    """m >= (p-1)(1/target - 1)."""
    m = max(1, math.ceil((p - 1) * (1 / target - 1) - 1e-9))
    while gpipe_bubble(p, m) > target:
        m += 1
    return m
'''),
    code(r'''
assert abs(gpipe_bubble(4, 1) - 0.75) < 1e-12
assert abs(gpipe_bubble(4, 4) - 3 / 7) < 1e-12 and abs(gpipe_bubble(4, 32) - 3 / 35) < 1e-12
assert abs(gpipe_bubble(1, 8)) < 1e-12
assert min_microbatches(8, 0.1) == 63 and min_microbatches(4, 0.5) == 3
for p in (2, 4, 8):
    print(f"p={p}: bubble with m=p {gpipe_bubble(p, p):.2f}, m=4p {gpipe_bubble(p, 4 * p):.2f}")
print("✅ pipeline bubble")
'''),
    code(r'''
# Worked check of the derivation: simulate the GPipe schedule from its dependencies alone.
def simulate_gpipe_makespan(p, m, tf, tb):
    """Forward (s, j) needs (s-1, j) and (s, j-1); backward starts at the last stage after all forwards (flush)."""
    F_end = [[0.0] * m for _ in range(p)]
    for s in range(p):
        for j in range(m):
            start = max(F_end[s - 1][j] if s > 0 else 0.0, F_end[s][j - 1] if j > 0 else 0.0)
            F_end[s][j] = start + tf
    B_end = [[0.0] * m for _ in range(p)]
    for s in reversed(range(p)):
        for j in range(m):
            dep_stage = B_end[s + 1][j] if s < p - 1 else F_end[p - 1][m - 1]
            dep_prev = B_end[s][j - 1] if j > 0 else F_end[s][m - 1]
            B_end[s][j] = max(dep_stage, dep_prev) + tb
    return B_end[0][m - 1]

for p, m, tf, tb in [(4, 1, 1.0, 2.0), (4, 8, 1.0, 2.0), (8, 32, 1.0, 1.0), (3, 5, 0.7, 1.9)]:
    total = simulate_gpipe_makespan(p, m, tf, tb)
    assert math.isclose(total, (m + p - 1) * (tf + tb))
    bubble = 1 - m * (tf + tb) / total          # per-stage idle fraction
    assert math.isclose(bubble, gpipe_bubble(p, m))
    print(f"p={p} m={m:2d}: makespan {total:6.1f} = (m+p-1)(tf+tb), bubble {bubble:.3f}")
'''),

    # ------------------------------------------------------------------ 8. POST-TRAINING
    md(r'''
## 8 · Post-training losses: sequence log-prob, DPO, PPO, GRPO

**Interviewer:** *"Given a policy model and a reference model, implement the DPO loss. Then PPO's clipped objective. Then here's our GRPO loop — the reward goes up but the model gets worse. Find the bugs."*

### 8.1 Sequence log-prob (the foundation of all preference/RL losses)
For an autoregressive model: `logits[:, t]` predicts `input_ids[:, t+1]` (**shift by one**).
Notation: a row of `input_ids` is $s = (s_0,\dots,s_{T-1})$ = prompt $x$ followed by response $y$ (then padding); $\text{logits}_t\in\mathbb R^V$ is the model output after reading $s_{\le t}$. By the chain rule of probability, $\pi(y\mid x) = \prod_{t\in\text{response}}\pi(s_t\mid s_{<t})$, and taking logs turns the product into a sum.
The sequence log-prob sums only over **response tokens**: prompt and padding positions must be masked out.
$$\log\pi(y\mid x) = \sum_{t\in\text{response}} \log\text{softmax}(\text{logits}_{t-1})[s_t]$$

Common bugs: forgetting the shift (each token predicts itself → it's very easy to "learn"); mask not aligned with the shift; using `softmax().log()` (numerically unstable) instead of `log_softmax`; with a very large vocab, doing `log_softmax` first and then gather uses a lot of memory (you can use `logits.gather - logsumexp`).
'''),
    ex(r'''
def sequence_logprob(logits, input_ids, loss_mask):
    """logits (B, T, V) where logits[:, t] predicts input_ids[:, t+1].
    loss_mask (B, T) {0,1}, aligned with input_ids: 1 for response tokens to score (0 for prompt/padding).
    Return (B,) = sum_{t=1}^{T-1} log p(input_ids[:, t] | input_ids[:, :t]) * loss_mask[:, t]."""
    # TODO
    raise NotImplementedError
''', r'''
def sequence_logprob(logits, input_ids, loss_mask):
    """Masked sum of next-token log-probs."""
    logp = logits[:, :-1].log_softmax(-1)                                   # (B, T-1, V)
    tok = logp.gather(-1, input_ids[:, 1:, None]).squeeze(-1)               # (B, T-1)
    return (tok * loss_mask[:, 1:].to(tok.dtype)).sum(-1)
'''),
    code(r'''
torch.manual_seed(0)
B, T, V = 3, 7, 11
logits = torch.randn(B, T, V, dtype=torch.float64)
ids = torch.randint(V, (B, T))
prompt_len, total_len = [2, 3, 1], [7, 5, 6]               # positions >= total_len are padding
mask = torch.zeros(B, T)
for b in range(B):
    mask[b, prompt_len[b]:total_len[b]] = 1
out = sequence_logprob(logits, ids, mask)
manual = torch.zeros(B, dtype=torch.float64)
for b in range(B):
    for t in range(prompt_len[b], total_len[b]):
        manual[b] += torch.log(torch.softmax(logits[b, t - 1], -1)[ids[b, t]])
assert_close(out, manual)
# padding logits must not matter
logits2 = logits.clone(); logits2[1, 5:] = 1e3 * torch.randn(2, V, dtype=torch.float64)
assert_close(sequence_logprob(logits2, ids, mask), out)
print("✅ sequence_logprob (shifted, prompt/pad masked)")
'''),
    md(r'''
### 8.2 DPO
Bradley–Terry preference model + implicit reward $r(x,y)=\beta\log\frac{\pi_\theta(y|x)}{\pi_\text{ref}(y|x)}$:
$$\mathcal L_\text{DPO} = -\log\sigma\Big(\beta\big[(\log\pi_\theta(y_w)-\log\pi_\text{ref}(y_w)) - (\log\pi_\theta(y_l)-\log\pi_\text{ref}(y_l))\big]\Big)$$

**Derivation from the KL-regularised RL objective.** Notation: prompt $x$, response $y$ from a finite set $\mathcal Y$, reward $r(x,y)$, reference policy $\pi_\text{ref}$ with full support, $\beta>0$; preference data are triples $(x, y_w, y_l)$ with $y_w$ preferred.
1. *Objective* (per prompt; the expectation over $x$ separates):
$$\max_\pi\ J(\pi) = \mathbb E_{y\sim\pi}[r(x,y)] - \beta\,\mathrm{KL}\big(\pi(\cdot|x)\,\|\,\pi_\text{ref}(\cdot|x)\big) = \sum_y \pi(y)\Big[r(y) - \beta\log\frac{\pi(y)}{\pi_\text{ref}(y)}\Big].$$
2. *Complete the KL* (Gibbs variational principle). Define $Z(x) = \sum_y\pi_\text{ref}(y)\,e^{r(y)/\beta}$ and $\pi^\star(y) = \pi_\text{ref}(y)e^{r(y)/\beta}/Z(x)$, a valid distribution. Since $r(y) = \beta\log\frac{\pi^\star(y)}{\pi_\text{ref}(y)} + \beta\log Z$,
$$J(\pi) = \sum_y\pi(y)\Big[\beta\log\frac{\pi^\star(y)}{\pi_\text{ref}(y)} + \beta\log Z - \beta\log\frac{\pi(y)}{\pi_\text{ref}(y)}\Big] = \beta\log Z - \beta\,\mathrm{KL}(\pi\,\|\,\pi^\star).$$
Because $\mathrm{KL}\ge0$ with equality iff $\pi=\pi^\star$, the **unique maximiser is $\pi^\star\propto\pi_\text{ref}\,e^{r/\beta}$**, with optimal value $\beta\log Z$.
3. *Invert:* any reward is determined by its optimal policy up to a prompt-only term: $r(x,y) = \beta\log\frac{\pi^\star(y|x)}{\pi_\text{ref}(y|x)} + \beta\log Z(x)$. $Z(x)$ sums over all responses and is intractable.
4. *Bradley–Terry:* $P(y_w\succ y_l\mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$. Substituting step 3, the $\beta\log Z(x)$ terms **cancel in the difference**:
$$P(y_w\succ y_l\mid x) = \sigma\Big(\beta\log\frac{\pi^\star(y_w|x)}{\pi_\text{ref}(y_w|x)} - \beta\log\frac{\pi^\star(y_l|x)}{\pi_\text{ref}(y_l|x)}\Big).$$
5. *Parameterise* $\pi^\star$ by $\pi_\theta$ and maximise the likelihood of the observed preferences: the negative log-likelihood is exactly $\mathcal L_\text{DPO}$. So DPO fits the reward model and solves the RL problem in one step, without sampling and without a reward network; assumptions: BT is the right preference model, and the reward class is rich enough that every $\pi_\theta$ corresponds to some reward.

**Gradient.** With $z$ the bracket times $\beta$ and $\frac{d}{dz}[-\log\sigma(z)] = -\sigma(-z)$:
$$\nabla_\theta\mathcal L = -\beta\,\sigma(-z)\big[\nabla_\theta\log\pi_\theta(y_w) - \nabla_\theta\log\pi_\theta(y_l)\big],$$
where $\sigma(-z)$ is the probability the implicit reward model assigns to the **wrong** ordering: misranked pairs get large weight, well-separated pairs almost none.

- Use `F.logsigmoid` (= $-\text{softplus}(-z)$) rather than `log(sigmoid(z))`: when the margin is very negative the latter gives `log(0) = -inf`.
- At init policy = reference → $z=0$ → loss $=\log 2$ (a good sanity check).
- The reference log-probs should be computed under `torch.no_grad()` (or cached in advance); gradients flow only to the policy.
- $\partial\mathcal L/\partial \log\pi_\theta(y_w) = -\beta\,\sigma(-z)$: pairs that are already well separated automatically get smaller gradients.

🗣️ *"DPO is a logistic loss on the difference of implicit rewards, beta times the policy-to-reference log-ratio. I compute it with logsigmoid for stability; at initialization the loss should be exactly log 2, which is a cheap sanity check. The reference log-probs are computed without gradients."*
'''),
    ex(r'''
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    """All (B,) sequence log-probs -> scalar mean loss.
    loss = mean(-logsigmoid(beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))))"""
    # TODO
    raise NotImplementedError
''', r'''
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta=0.1):
    """All (B,) sequence log-probs -> scalar mean loss."""
    z = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    return -F.logsigmoid(z).mean()
'''),
    code(r'''
torch.manual_seed(0)
pc, pr = torch.randn(5, dtype=torch.float64, requires_grad=True), torch.randn(5, dtype=torch.float64, requires_grad=True)
rc, rr = torch.randn(5, dtype=torch.float64), torch.randn(5, dtype=torch.float64)
beta = 0.5
loss = dpo_loss(pc, pr, rc, rr, beta)
z = beta * ((pc - rc) - (pr - rr))
assert_close(loss, torch.log1p(torch.exp(-z)).mean())
loss.backward()
assert_close(pc.grad, -beta * torch.sigmoid(-z.detach()) / 5)
assert (pc.grad < 0).all() and (pr.grad > 0).all(), "descent raises chosen, lowers rejected"
same = torch.randn(4, dtype=torch.float64)
assert_close(dpo_loss(same, same + 1, same, same + 1), torch.tensor(math.log(2), dtype=torch.float64))
big = dpo_loss(torch.tensor([-5000.0]), torch.tensor([0.0]), torch.tensor([0.0]), torch.tensor([0.0]), beta=1.0)
assert math.isfinite(float(big)) and abs(float(big) - 5000) < 1e-3, "logsigmoid must be stable"
print("✅ dpo_loss")
'''),
    code(r'''
# Worked check of the Gibbs variational principle behind DPO (5 possible responses)
torch.manual_seed(0)
beta_ = 0.5
pi_ref = torch.softmax(torch.randn(5, dtype=torch.float64), 0)
r = torch.randn(5, dtype=torch.float64)
J = lambda pi: (pi * r).sum() - beta_ * (pi * (pi / pi_ref).log()).sum()   # E[r] - beta KL(pi || ref)
Z = (pi_ref * torch.exp(r / beta_)).sum()
pi_star = pi_ref * torch.exp(r / beta_) / Z
assert math.isclose(J(pi_star), beta_ * math.log(Z))                       # optimal value = beta log Z
for _ in range(200):                                                         # no other policy does better
    pi = torch.softmax(torch.randn(5, dtype=torch.float64) * 2, 0)
    gap = beta_ * (pi * (pi / pi_star).log()).sum()                          # = beta KL(pi || pi*)
    assert J(pi) <= J(pi_star) and math.isclose(J(pi_star) - J(pi), gap, abs_tol=1e-12)
# inversion: beta log(pi*/ref) differs from r only by the constant beta log Z
assert torch.allclose(beta_ * (pi_star / pi_ref).log() + beta_ * Z.log(), r)
print(f"J(pi*) = beta log Z = {J(pi_star):.4f}; J(ref) = {J(pi_ref):.4f}")
'''),
    md(r'''
### 8.3 PPO clipped objective
Token level: $r_t = \exp(\log\pi_\theta(a_t) - \log\pi_\text{old}(a_t))$,
$$L^\text{clip} = -\min\big(r_t A_t,\ \text{clip}(r_t, 1-\epsilon, 1+\epsilon)\,A_t\big)$$
$$L = L^\text{clip} + c_v\cdot\tfrac12(V-R)^2 - c_e\cdot H$$
All terms are averaged over valid tokens.

**Notation.** $a_t$ is the token sampled at position $t$ by $\pi_\text{old}$ (the policy that generated the rollouts, frozen during the PPO epochs), $A_t$ its advantage estimate (computed once, under $\pi_\text{old}$), $V$ the value head, $R$ the return target, $H$ the per-token entropy, $\epsilon$ the clip range (e.g. 0.2).

**Why a ratio (importance sampling).** We want to improve $\eta(\theta) = \mathbb E_{\pi_\theta}[\cdot]$ but only have samples from $\pi_\text{old}$. The surrogate $L^\text{CPI}(\theta) = \mathbb E_{\pi_\text{old}}[r_t(\theta)A_t]$ uses $\mathbb E_{\pi_\text{old}}\big[\frac{\pi_\theta}{\pi_\text{old}}f\big] = \mathbb E_{\pi_\theta}[f]$ per token. Since $\nabla_\theta r_t = r_t\nabla_\theta\log\pi_\theta(a_t)$, at $\theta=\theta_\text{old}$ ($r_t=1$) its gradient is exactly the policy gradient $\mathbb E[A_t\nabla\log\pi_\theta(a_t)]$. Away from $\theta_\text{old}$ it is only a first-order approximation: the advantages and the state (prefix) distribution are those of $\pi_\text{old}$, and the importance weights' variance grows. Maximising $L^\text{CPI}$ without restraint over several epochs on the same batch pushes $r_t$ arbitrarily far – TRPO bounds the KL; PPO clips.

**Why clip and min.** Per token, $\min(r_tA_t,\ \text{clip}(r_t,1-\epsilon,1+\epsilon)A_t) \le r_tA_t$ always, so the clipped objective is a **pessimistic lower bound** on $L^\text{CPI}$; it equals $L^\text{CPI}$ while $r_t\in[1-\epsilon,1+\epsilon]$. The min removes the incentive to move a ratio further in the direction that *improves* the objective once it is outside the trust interval, but keeps the full (unclipped) penalty when the ratio moved in the direction that makes the objective *worse* – so a bad step can always be undone. Case by case:

| | $r>1+\epsilon$ | $r<1-\epsilon$ |
|---|---|---|
| $A>0$ | clip is active, **gradient 0** (already enough, don't push it up further) | no clip, gradient as usual (pulls the probability back) |
| $A<0$ | no clip, gradient as usual | clip is active, **gradient 0** |

Derivation of the table for $A>0$: the two candidates are $rA$ and $\text{clip}(r)A$; since $A>0$ the min picks the smaller ratio, $\min(r,\text{clip}(r))\cdot A$. If $r>1+\epsilon$ the smaller one is the constant $1+\epsilon$ → gradient 0; if $r<1-\epsilon$ the smaller one is $r$ itself → gradient $A\nabla r$. For $A<0$ the min picks the **larger** ratio, which mirrors the cases. Per token, $\partial L^\text{clip}_t/\partial\log\pi_\theta(a_t) = -r_tA_t$ on the unclipped branch and 0 on the clipped one (the test below checks exactly this).

`old_logp` comes from the policy at rollout time (a constant, no gradient); at the first minibatch of the first PPO epoch $r\equiv1$, but the gradient $=-A\nabla\log\pi$ is still nonzero. Monitor `clip_frac` (here: fraction of valid tokens with $|r-1|>\epsilon$, an upper bound on the fraction whose gradient is actually zeroed) and approx-KL to judge whether the steps are too large.
'''),
    ex(r'''
def ppo_loss(logp, old_logp, adv, mask, values, returns, entropy, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01):
    """All inputs (B, T); mask (B, T) {0,1} float. Averages are token-means over valid tokens.
    ratio = exp(logp - old_logp)
    pg    = -min(ratio*adv, clamp(ratio, 1-eps, 1+eps)*adv)
    vf    = 0.5 * (values - returns)**2
    loss  = mean(pg) + vf_coef*mean(vf) - ent_coef*mean(entropy)
    clip_frac = mean(|ratio - 1| > eps) over valid tokens.
    Return dict(loss, pg_loss, vf_loss, entropy, clip_frac) of scalars."""
    # TODO
    raise NotImplementedError
''', r'''
def ppo_loss(logp, old_logp, adv, mask, values, returns, entropy, clip_eps=0.2, vf_coef=0.5, ent_coef=0.01):
    """PPO clipped surrogate + value loss - entropy bonus, token-mean over valid tokens."""
    m = mask.to(logp.dtype)
    denom = m.sum().clamp_min(1)
    mmean = lambda t: (t * m).sum() / denom
    ratio = torch.exp(logp - old_logp)
    pg = -torch.min(ratio * adv, ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv)
    vf = 0.5 * (values - returns) ** 2
    pg_loss, vf_loss, ent = mmean(pg), mmean(vf), mmean(entropy)
    clip_frac = mmean(((ratio - 1).abs() > clip_eps).to(logp.dtype))
    return {"loss": pg_loss + vf_coef * vf_loss - ent_coef * ent, "pg_loss": pg_loss,
            "vf_loss": vf_loss, "entropy": ent, "clip_frac": clip_frac.detach()}
'''),
    code(r'''
# 5 tokens: (A>0, r=1.5) (A>0, r=0.5) (A<0, r=0.5) (A<0, r=1.5) + 1 padded token
ratios = torch.tensor([[1.5, 0.5, 0.5, 1.5, 9.0]], dtype=torch.float64)
adv = torch.tensor([[1.0, 1.0, -1.0, -1.0, 100.0]], dtype=torch.float64)
mask = torch.tensor([[1, 1, 1, 1, 0]], dtype=torch.float64)
old = torch.zeros(1, 5, dtype=torch.float64)
logp = ratios.log().clone().requires_grad_(True)
zeros = torch.zeros(1, 5, dtype=torch.float64)
out = ppo_loss(logp, old, adv, mask, zeros, zeros, zeros, clip_eps=0.2)
# per-token objective: -min(rA, clip(r)A) -> [-1.2, -0.5, 0.8, 1.5]
assert_close(out["pg_loss"], torch.tensor((-1.2 - 0.5 + 0.8 + 1.5) / 4, dtype=torch.float64))
out["loss"].backward()
# d/dlogp of -r*A/4 = -r*A/4 where unclipped, 0 where clipped, 0 on padding
expected = torch.tensor([[0.0, -0.5 / 4, 0.0, 1.5 / 4, 0.0]], dtype=torch.float64)
assert_close(logp.grad, expected)
assert abs(float(out["clip_frac"]) - 1.0) < 1e-12           # all 4 valid tokens have |r-1| > 0.2
# value loss + entropy terms
v, R, H = torch.tensor([[1.0, 2.0]]), torch.tensor([[0.0, 0.0]]), torch.tensor([[0.3, 0.5]])
o2 = ppo_loss(torch.zeros(1, 2), torch.zeros(1, 2), torch.zeros(1, 2), torch.ones(1, 2), v, R, H)
assert_close(o2["vf_loss"], torch.tensor(1.25))
assert_close(o2["loss"], torch.tensor(0.5 * 1.25 - 0.01 * 0.4))
print("✅ ppo_loss clipping cases")
'''),
    md(r'''
### 8.4 GRPO: group-relative advantage, token aggregation, k3 KL
GRPO (DeepSeekMath) drops the value model: for each prompt sample a group of $G$ responses, and use the **group-normalized** reward as the advantage of all tokens of that response:
$$A_i = \frac{r_i - \text{mean}(r_{1..G})}{\text{std}(r_{1..G}) + \varepsilon}$$
Here $r_i$ is the scalar reward of response $i$ of one prompt's group, mean and std (unbiased, as `torch.std`) are over the $G$ responses of **that** group, and $\varepsilon$ only guards the division.

Why this works and what it implies:
1. *Baseline.* The policy gradient $\mathbb E[(r - b)\nabla\log\pi]$ is unchanged by any baseline $b$ that does not depend on the sampled response, because $\mathbb E_{y\sim\pi}[\nabla\log\pi(y)] = \sum_y\nabla\pi(y) = \nabla 1 = 0$; a good baseline (≈ expected reward of the prompt) reduces variance. The group mean is a Monte Carlo estimate of the prompt's expected reward, replacing PPO's learned value function. (Strictly, the mean includes $r_i$ itself, which introduces a small bias of order $1/G$; the leave-one-out mean of RLOO removes it.)
2. *Properties.* Within a group $\sum_i A_i = 0$ (zero-mean by construction) and the sample std of the $A_i$ is $\approx 1$. $A_i$ is invariant to per-group affine maps $r\mapsto ar+b$ with $a>0$, so groups whose rewards live on different scales contribute comparably.
3. *Worked example.* Group rewards $(1,1,0,0)$: mean $0.5$, unbiased std $\sqrt{(4\cdot 0.25)/3}=0.577$, so $A=(+0.866,+0.866,-0.866,-0.866)$.

- You must normalize **per group**: normalizing across the batch mixes "easy prompts (all correct)" and "hard prompts (all wrong)", so the advantage becomes "how hard is this prompt" rather than "is this response better than its peers".
- If all rewards in a group are identical → $A=0$, no learning signal (DAPO's dynamic sampling filters out such groups).

**Token aggregation and length bias**:
- **sequence-mean** (original GRPO): $\frac1N\sum_i \frac{1}{|o_i|}\sum_t \ell_{i,t}$ → each token has weight $\frac{1}{N|o_i|}$. For long responses with negative advantage each token is penalized more lightly → the model tends to make wrong answers longer.
- **token-mean** (DAPO): $\frac{\sum_{i,t}\ell_{i,t}}{\sum_i|o_i|}$ → every token has the same weight.

**KL to the reference (the k3 estimator, Schulman)**: on samples from $\pi_\theta$, let $d=\log\pi_\text{ref}-\log\pi_\theta$,
$$k_3 = e^{d} - d - 1 \ \ge 0,\qquad \mathbb E_{\pi_\theta}[k_3] = \text{KL}(\pi_\theta\,\|\,\pi_\text{ref})$$
Write $\rho = e^d = \pi_\text{ref}(a)/\pi_\theta(a)$ for a token $a\sim\pi_\theta$, so $k_3 = \rho - 1 - \log\rho$. Assumption: $\pi_\text{ref}$ puts no mass outside the support of $\pi_\theta$ (true for softmax policies, which have full support).
1. *Unbiased.* $\mathbb E_{\pi_\theta}[\rho] = \sum_a \pi_\theta(a)\frac{\pi_\text{ref}(a)}{\pi_\theta(a)} = \sum_a\pi_\text{ref}(a) = 1$, and $\mathbb E_{\pi_\theta}[-\log\rho] = \sum_a\pi_\theta(a)\log\frac{\pi_\theta(a)}{\pi_\text{ref}(a)} = \mathrm{KL}(\pi_\theta\|\pi_\text{ref})$. Hence $\mathbb E[k_3] = 1 - 1 + \mathrm{KL}$. In words: $k_3 = k_1 + (\rho - 1)$ adds to the naive estimator $k_1=-d$ a **control variate** with mean zero.
2. *Non-negative per sample.* $\log\rho\le\rho-1$ for all $\rho>0$ (the concave $\log$ lies below its tangent at $\rho=1$), so $k_3\ge0$, with equality iff $\rho=1$. $k_1$ by contrast is negative whenever $\pi_\text{ref}(a)>\pi_\theta(a)$.
3. *Low variance when the policies are close.* Taylor expansion: $k_3 = \tfrac12 d^2 + O(d^3)$, whereas $k_1 = -d$. For small $|d|$ the per-sample values of $k_1$ are $O(|d|)$ with a mean of only $O(d^2)$ (heavy cancellation), while $k_3$ is $O(d^2)$ itself, so its standard deviation is far smaller (worked check in the test cell below).
'''),
    ex(r'''
def grpo_advantages(rewards, group_size, eps=1e-6):
    """rewards (N,) with N = num_prompts * group_size; consecutive rows belong to the same prompt.
    Return (N,) (r - group mean) / (group std + eps), std unbiased (torch.std default)."""
    # TODO
    raise NotImplementedError

def masked_token_agg(per_token, mask, mode):
    """per_token, mask (N, T). mode="seq_mean": mean over sequences of (masked mean over tokens of each seq);
    mode="token_mean": masked sum / number of valid tokens. Return scalar."""
    # TODO
    raise NotImplementedError

def k3_kl(logp, ref_logp):
    """Per-token k3 estimator of KL(pi || ref) from samples of pi: d = ref_logp - logp ; exp(d) - d - 1."""
    # TODO
    raise NotImplementedError
''', r'''
def grpo_advantages(rewards, group_size, eps=1e-6):
    """Group-normalised advantages."""
    r = rewards.view(-1, group_size)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)).view(-1)

def masked_token_agg(per_token, mask, mode):
    """Sequence-mean vs token-mean aggregation."""
    m = mask.to(per_token.dtype)
    if mode == "seq_mean":
        return ((per_token * m).sum(1) / m.sum(1).clamp_min(1)).mean()
    if mode == "token_mean":
        return (per_token * m).sum() / m.sum().clamp_min(1)
    raise ValueError(mode)

def k3_kl(logp, ref_logp):
    """exp(d) - d - 1 with d = ref_logp - logp (>= 0)."""
    d = ref_logp - logp
    return torch.exp(d) - d - 1
'''),
    code(r'''
# advantages are per group
r = torch.tensor([1.0, 1.0, 0.0, 0.0,   0.0, 0.0, 0.0, 1.0,   1.0, 1.0, 1.0, 1.0])
A = grpo_advantages(r, 4)
g0 = torch.tensor([1.0, 1.0, 0.0, 0.0])
assert_close(A[:4], (g0 - 0.5) / (g0.std() + 1e-6))
assert is_close(A[8:], torch.zeros(4)), "all-equal group -> zero advantage"
assert_close(A.view(3, 4)[:2].mean(1), torch.zeros(2), atol=1e-6, rtol=0)
A_wrong = (r - r.mean()) / (r.std() + 1e-6)
assert (A_wrong[8:] > 0).all(), "batch-normalised: an all-correct easy prompt still gets positive advantage"

# length bias: two responses, both advantage -1, lengths 2 and 8
mask = torch.zeros(2, 8); mask[0, :2] = 1; mask[1, :] = 1
w = torch.zeros(2, 8, requires_grad=True)          # per-token loss = -A * logp, take d/dlogp
for mode, exp_short, exp_long in [("seq_mean", 1 / (2 * 2), 1 / (2 * 8)), ("token_mean", 1 / 10, 1 / 10)]:
    w.grad = None
    masked_token_agg(1.0 * w, mask, mode).backward()     # A = -1: loss = -A*logp = logp
    assert abs(w.grad[0, 0].item() - exp_short) < 1e-7 and abs(w.grad[1, 0].item() - exp_long) < 1e-7
    assert w.grad[0, 2:].abs().sum() == 0
print("per-token weight short vs long: seq_mean 1/4 vs 1/16 (long wrong answers penalised less), token_mean equal")

# k3: non-negative, zero iff equal, exact expectation = KL(p||q)
lp = torch.randn(1000, dtype=torch.float64); lq = torch.randn(1000, dtype=torch.float64)
assert (k3_kl(lp, lq) >= 0).all() and is_close(k3_kl(lp, lp), torch.zeros(1000, dtype=torch.float64))
p = torch.softmax(torch.randn(7, dtype=torch.float64), 0); q = torch.softmax(torch.randn(7, dtype=torch.float64), 0)
kl_exact = (p * (p.log() - q.log())).sum()
assert_close((p * k3_kl(p.log(), q.log())).sum(), kl_exact)
# Monte Carlo: k1 and k3 have the same mean (KL) but very different spread when pi ~ ref
gk = torch.Generator().manual_seed(0)
z_ = torch.randn(50, dtype=torch.float64, generator=gk)
pi_cat = torch.softmax(z_, 0); ref_cat = torch.softmax(z_ + 0.1 * torch.randn(50, dtype=torch.float64, generator=gk), 0)
a = torch.multinomial(pi_cat, 200_000, replacement=True, generator=gk)
k1 = pi_cat.log()[a] - ref_cat.log()[a]
k3 = k3_kl(pi_cat.log()[a], ref_cat.log()[a])
kl_true = float((pi_cat * (pi_cat / ref_cat).log()).sum())
print(f"KL={kl_true:.5f} | k1 mean {k1.mean():.5f} std {k1.std():.4f} | k3 mean {k3.mean():.5f} std {k3.std():.4f}")
assert abs(float(k3.mean()) - kl_true) < 0.1 * kl_true and k3.std() < 0.2 * k1.std() and (k1 < 0).any()
print("✅ grpo_advantages / masked_token_agg / k3_kl")
'''),
    md(r'''
### 8.5 🐞 Drill: debug this GRPO loop
**Interviewer:** *"Here's our GRPO loss. Reward curves look weird and the policy barely moves. Find and fix the bugs, and explain each one."*

The practice version below gives a **buggy implementation**. Read it yourself first and list all the problems (**5** in total), then fix them. Spec:

- `logp` (N,T): the current policy's token log-prob (requires grad); `old_logp`: the policy at rollout time (constant); `ref_logp`: the reference model;
- `rewards` (N,), `N = num_prompts * G`, consecutive G rows belong to the same prompt; `mask` (N,T) valid response token = 1;
- loss = **token-mean** over valid tokens of $\;-\min(rA,\ \text{clip}(r)A) + \beta\,k_3$.

🗣️ Debugging routine in the interview: *"Let me first restate what each tensor means and its shape, then check the four usual suspects for policy-gradient code: (1) what is normalized over — group vs batch, (2) where gradients flow — anything detached that shouldn't be, (3) signs — are we minimizing the negative objective, and (4) masking and reduction — padding, prompt tokens, sequence- vs token-mean. Then I'd verify with a tiny example where I can compute the answer by hand."*
'''),
    ex(r'''
def grpo_loss(logp, old_logp, ref_logp, rewards, mask, group_size, clip_eps=0.2, beta=0.04):
    """BUGGY -- find and fix 5 bugs. See the spec in the markdown above."""
    A = (rewards - rewards.mean()) / (rewards.std() + 1e-6)
    ratio = torch.exp(logp.detach() - old_logp)
    A = A[:, None]
    surr = torch.min(ratio * A, ratio.clamp(1 - clip_eps, 1 + clip_eps) * A)
    d = logp - ref_logp
    kl = torch.exp(d) - d - 1
    per_token = surr + beta * kl
    return per_token.mean()
''', r'''
def grpo_loss(logp, old_logp, ref_logp, rewards, mask, group_size, clip_eps=0.2, beta=0.04):
    """Fixed GRPO loss (token-mean over valid tokens)."""
    # BUG 1: advantages must be normalised within each prompt's group, not across the batch
    A = grpo_advantages(rewards, group_size)[:, None]
    # BUG 2: new logp must NOT be detached -- otherwise no policy gradient flows through the ratio
    ratio = torch.exp(logp - old_logp)
    # BUG 3: sign -- we maximise the clipped surrogate, so the loss is its negative
    surr = -torch.min(ratio * A, ratio.clamp(1 - clip_eps, 1 + clip_eps) * A)
    # BUG 4: k3 for KL(pi || ref) uses d = ref_logp - logp (the other direction is not an unbiased estimator)
    kl = k3_kl(logp, ref_logp)
    per_token = surr + beta * kl
    # BUG 5: padding / prompt tokens must be masked out of the average
    m = mask.to(per_token.dtype)
    return (per_token * m).sum() / m.sum().clamp_min(1)
'''),
    code(r'''
def grpo_loss_reference(logp, old_logp, ref_logp, rewards, mask, G, clip_eps=0.2, beta=0.04):
    """Slow, loop-based reference written straight from the spec."""
    total, count = 0.0, 0
    N, T = logp.shape
    for n in range(N):
        grp = rewards[(n // G) * G:(n // G + 1) * G]
        A = (rewards[n] - grp.mean()) / (grp.std() + 1e-6)
        for t in range(T):
            if mask[n, t]:
                r = torch.exp(logp[n, t] - old_logp[n, t])
                surr = torch.min(r * A, r.clamp(1 - clip_eps, 1 + clip_eps) * A)
                d = ref_logp[n, t] - logp[n, t]
                total = total + (-surr + beta * (torch.exp(d) - d - 1))
                count += 1
    return total / count

torch.manual_seed(0)
P, G, T = 3, 4, 6
N = P * G
old = -torch.rand(N, T, dtype=torch.float64) * 3
cur0 = old + 0.3 * torch.randn(N, T, dtype=torch.float64)
ref = old + 0.3 * torch.randn(N, T, dtype=torch.float64)
rewards = torch.tensor([1., 0, 0, 0,  1, 1, 1, 0,  5, 6, 5, 6], dtype=torch.float64)   # groups on different scales
lens = torch.randint(2, T + 1, (N,))
mask = (torch.arange(T)[None] < lens[:, None]).double()

cur = cur0.clone().requires_grad_(True)
loss = grpo_loss(cur, old, ref, rewards, mask, G)
loss.backward(); g = cur.grad.clone()
cur_r = cur0.clone().requires_grad_(True)
loss_r = grpo_loss_reference(cur_r, old, ref, rewards, mask, G)
loss_r.backward()
assert_close(loss, loss_r)
assert_close(g, cur_r.grad)
assert (g[mask == 0] == 0).all(), "no gradient on padding"
# policy gradient flows even when ratio == 1 (first inner step: logp == old_logp), beta = 0
cur1 = old.clone().requires_grad_(True)
grpo_loss(cur1, old, ref, rewards, mask, G, beta=0.0).backward()
gr = rewards.view(P, G)
A = ((gr - gr.mean(1, keepdim=True)) / (gr.std(1, keepdim=True) + 1e-6)).flatten()   # reference advantages
expected = -A[:, None] * mask / mask.sum()
assert_close(cur1.grad, expected)
assert cur1.grad[0, 0] < 0, "positive-advantage sample: gradient descent should raise its logp"
# padded positions do not change the loss
cur2 = cur0.clone(); cur2[mask == 0] = 123.0
assert_close(grpo_loss(cur2, old, ref, rewards, mask, G), loss.detach())
print("✅ grpo_loss fixed: matches loop reference (value + grad), masks padding, correct sign")
'''),
    md(r'''
<details><summary>Explanation of the 5 bugs (try to find them yourself first!)</summary>

1. **Normalizing the advantage across the batch**: the third group's reward is 5/6 while the others are 0/1 → every response in the third group gets a positive advantage, and almost all in the first two groups are negative. Within-group normalization is what gives "how much better than peers for the same prompt".
2. **`logp.detach()`**: the ratio becomes a constant → the policy-gradient term has zero gradient, only the KL term pulls back toward the reference, and the policy "barely moves".
3. **Sign**: `torch.min(...)` is an objective to be **maximized**; as a loss it must be negated, otherwise you are doing the opposite of gradient ascent -- the reward will go down.
4. **KL direction**: $k_3$ estimating $\text{KL}(\pi_\theta\|\pi_\text{ref})$ requires $d=\log\pi_\text{ref}-\log\pi_\theta$; the reversed version, under $\pi_\theta$ samples, has an expectation that equals neither KL ($\mathbb E_\pi[\pi/\pi_\text{ref}]\ne1$). Exactly: with $d'=\log\pi_\theta-\log\pi_\text{ref}$, $\mathbb E_{\pi_\theta}[e^{d'}] = \sum_a \pi_\theta^2/\pi_\text{ref} = 1+\chi^2(\pi_\theta\|\pi_\text{ref})$ and $\mathbb E[-d'] = -\mathrm{KL}$, so the buggy term estimates $\chi^2(\pi_\theta\|\pi_\text{ref}) - \mathrm{KL}(\pi_\theta\|\pi_\text{ref})$ – still non-negative per sample, so the bug is invisible in the logs, but it is a different penalty, one that blows up (through $\pi_\theta^2/\pi_\text{ref}$) wherever $\pi_\theta$ puts mass on tokens to which $\pi_\text{ref}$ assigns little.
5. **No mask**: `.mean()` averages in the padding (and prompt) tokens too → padding positions also receive gradients, and the loss scale varies with the amount of padding.
</details>
'''),

    # ------------------------------------------------------------------ 9. BENCHMARK
    md(r'''
## 9 · Benchmarking & profiling

**Interviewer:** *"You claim the vectorized version is faster. Measure it properly."*

Correct timing:
- Use `torch.utils.benchmark.Timer`: it automatically handles warm-up, repeated runs, and thread count (`num_threads`), and reports the median / IQR; more reliable than a single `time.time()`.
- **Warm up first** (the first call has lazy init, the allocator, cuDNN autotune, `torch.compile` compilation).
- **The GPU is asynchronous**: you must call `torch.cuda.synchronize()` before and after `time.time()`, otherwise you are only measuring kernel launch time; or use `torch.cuda.Event(enable_timing=True)`. `benchmark.Timer` synchronizes automatically.
- Report **throughput** (samples/s or tokens/s) and **MFU** (achieved FLOP/s ÷ peak), not just milliseconds.
- Use `torch.profiler.profile(activities=[CPU, CUDA], record_shapes=True)` to see which op takes the time and whether there are host-device syncs (`.item()`, `.cpu()`, printing the loss).
'''),
    ex(r'''
def pairwise_sqdist_loop(X, Y):
    """(N, D), (M, D) -> (N, M) squared distances, one row at a time (slow baseline)."""
    # TODO
    raise NotImplementedError

def pairwise_sqdist_vec(X, Y):
    """Vectorised: |x|^2 + |y|^2 - 2 x.y, clamped at 0."""
    # TODO
    raise NotImplementedError

def throughput(fn, args, n_samples, min_run_time=0.05):
    """Samples per second of fn(*args) measured with torch.utils.benchmark.Timer(...).blocked_autorange
    (call fn a few times first as warm-up). Use the median time."""
    # TODO
    raise NotImplementedError
''', r'''
def pairwise_sqdist_loop(X, Y):
    """Row-by-row baseline."""
    return torch.stack([((x[None, :] - Y) ** 2).sum(-1) for x in X])

def pairwise_sqdist_vec(X, Y):
    """|x|^2 + |y|^2 - 2 x.y."""
    return ((X * X).sum(1)[:, None] + (Y * Y).sum(1)[None, :] - 2 * X @ Y.T).clamp_min(0)

def throughput(fn, args, n_samples, min_run_time=0.05):
    """samples / median seconds."""
    for _ in range(3):
        fn(*args)                                        # warm-up
    t = benchmark.Timer(stmt="fn(*args)", globals={"fn": fn, "args": args}, num_threads=1)
    m = t.blocked_autorange(min_run_time=min_run_time)
    return n_samples / m.median
'''),
    code(r'''
torch.manual_seed(0)
Xb, Yb = torch.randn(256, 32, dtype=torch.float64), torch.randn(128, 32, dtype=torch.float64)
assert_close(pairwise_sqdist_vec(Xb, Yb), pairwise_sqdist_loop(Xb, Yb))
assert_close(pairwise_sqdist_vec(Xb, Yb), torch.cdist(Xb, Yb) ** 2)
tp_loop = throughput(pairwise_sqdist_loop, (Xb, Yb), n_samples=256)
tp_vec = throughput(pairwise_sqdist_vec, (Xb, Yb), n_samples=256)
print(f"loop: {tp_loop:,.0f} rows/s | vectorised: {tp_vec:,.0f} rows/s | speed-up x{tp_vec / tp_loop:.1f}")
assert tp_vec > tp_loop
if torch.cuda.is_available():
    print("on GPU: wrap manual timings with torch.cuda.synchronize() (benchmark.Timer does it for you)")
print("✅ benchmarking")
'''),
    md(r'''
### `torch.compile` (just talk about it; not actually compiled in verify)
- `model = torch.compile(model, mode="max-autotune")`: TorchDynamo captures the graph + Inductor generates fused kernels (Triton). The gains come mainly from **elementwise/normalization fusion**, fewer kernel launches, and CUDA graphs (`mode="reduce-overhead"`, very useful for real-time inference).
- Pitfalls: the first call must compile (tens of seconds to minutes) → you must warm up before benchmarking; **graph breaks** (`.item()`, data-dependent Python control flow, print) → inspect with `torch._dynamo.explain`; **recompiles** (shape changes) → `dynamic=True` or fixed/bucketed shapes (back to the bucketing of §1).
- When combining with FSDP/checkpointing, mind version support (FSDP2 + compile is the recommended path).
'''),
    code(r'''
# Guarded: show how you would compile, but do not trigger compilation here (slow, needs a C++ toolchain on CPU).
RUN_COMPILE = False      # set True on a GPU box to try it
if hasattr(torch, "compile") and RUN_COMPILE:
    compiled_fn = torch.compile(pairwise_sqdist_vec, dynamic=False)
    for _ in range(3):
        compiled_fn(Xb, Yb)                     # first calls compile -> always warm up before timing
    print("compiled:", f"{throughput(compiled_fn, (Xb, Yb), n_samples=256):,.0f} rows/s")
elif hasattr(torch, "compile"):
    print("torch.compile available; skipped here (RUN_COMPILE=False)")
else:
    print("torch.compile not available in this torch version")
'''),

    # ------------------------------------------------------------------ PITFALLS + Q&A
    md(r'''
## ⚠️ Pitfalls cheat sheet

| Topic | Pitfall | Correct approach |
|---|---|---|
| clip sampling | writing the valid start as `T - L*s` (off-by-one); a short video indexes out of bounds | `n_valid = T - (L-1)s`; loop or pad + mask |
| DataLoader | `IterableDataset` duplicates data with multiple workers; numpy seeds identical across workers | shard with `get_worker_info`; `worker_init_fn` / SeedSequence |
| collate | padding to the global max; mask direction opposite to downstream `key_padding_mask` | pad to the batch max; confirm what True means |
| fp16 | small gradients underflow, large activations overflow | dynamic loss scaling; don't advance the scheduler on a skipped step either |
| bf16 | assuming fp32 isn't needed: updates get swallowed by rounding | fp32 master weights / optimizer states; fp32 accumulation |
| grad clipping + scaler | clipping the scaled gradients | call `scaler.unscale_(opt)` first, then clip |
| checkpoint | dropout inside a segment without saved RNG → silently wrong gradients; `use_reentrant=True` drops gradients when inputs don't need grad | `preserve_rng_state=True`, `use_reentrant=False` |
| DDP | each rank's loss is a mean but sample/token counts differ; BN uses local statistics | sum + global count; SyncBN / GroupNorm |
| ZeRO / FSDP | grad-norm clipping uses only the local shard's norm | all-reduce the sums of squares, then take the square root |
| TP | $b_2$ added on every rank | add it once after the all-reduce |
| sequence log-prob | no shift; mask not aligned with the shift; prompt tokens counted | `logits[:, :-1]` against `ids[:, 1:]`, with the mask also `[:, 1:]` |
| DPO | `log(sigmoid)` overflows; reference has gradients | `logsigmoid`; `no_grad` |
| PPO/GRPO | new logp detached; sign flipped; advantage normalized across the batch; padding not masked; seq-mean length bias | see §8.5 |
| timing | no warm-up, no synchronize, measuring the first compilation | `benchmark.Timer`, throughput |
'''),
    md(r'''
## Interview follow-up Q&A

<details><summary>1. Why does bf16 usually not need loss scaling but still need fp32 master weights?</summary>

bf16 has 8 exponent bits, the same range as fp32, so gradients don't underflow/overflow and no scaler is needed. But it has only 7 mantissa bits (eps ≈ 7.8e-3), so in `w + lr*update` an update that is small relative to w gets rounded away and long-run training stalls → the optimizer must update on fp32 master weights, and the statistics (Adam's m and v, the mean/variance of norms, the softmax denominator) are also accumulated in fp32.
</details>

<details><summary>2. When GradScaler skips a step, what happens to the learning-rate scheduler and the Adam state?</summary>

When `scaler.step(opt)` finds an inf it does not call `opt.step()` at all, so Adam's m, v, and step count are all unchanged. But if you call `scheduler.step()` unconditionally in the loop, the LR advances as usual -- the first few steps where the scale searches downward from 2^16 cost warmup a few steps (usually harmless, and PyTorch emits a warning). The strict approach: check whether `scaler.get_scale()` decreased to determine whether a step was skipped. Also, gradient clipping must happen after `scaler.unscale_(opt)`.
</details>

<details><summary>3. For an L-layer transformer, how do activation memory and compute change with gradient checkpointing? What other ways save activation memory?</summary>

With one checkpoint per layer, you store only each layer's input ($L\cdot B\cdot T\cdot d$) + the full intermediate activations of one layer; compute is about +33% (one extra forward). Other methods: selective recomputation (recompute only the large-but-cheap parts such as attention's softmax/dropout), FlashAttention (does not store the $T\times T$ attention matrix, recomputes in backward), sequence parallel (split the LayerNorm/dropout activations along the sequence across TP ranks), activation offload to CPU, smaller micro-batches + grad accumulation.
</details>

<details><summary>4. What is the communication volume of DDP and FSDP? When is FSDP slower than DDP?</summary>

DDP: one gradient all-reduce per step ≈ $2\Psi$ (ring: reduce-scatter + all-gather). FSDP full-shard: forward all-gather of parameters $\Psi$ + backward all-gather $\Psi$ + reduce-scatter of gradients $\Psi$ ≈ $3\Psi$, 50% more. When the model fits on a single card, or when cross-node bandwidth is poor, FSDP is slower; you can compromise with `SHARD_GRAD_OP` (ZeRO-2, parameters are not freed after forward) or HYBRID_SHARD (shard within a node, replicate across nodes). All of the communication can be overlapped with compute through prefetching.
</details>

<details><summary>5. Why is TP generally limited to a single node, with PP across nodes?</summary>

TP has all-reduces in every layer's forward/backward (activation size $B\cdot T\cdot d$), which are latency-sensitive and need NVLink-class bandwidth; PP only passes activations point-to-point at stage boundaries, with small communication volume, so it can cross nodes (InfiniBand), but has a bubble. DP/FSDP gradient communication can overlap with backward and sits at the outermost level. For long video sequences, add context/sequence parallelism (Ring Attention, Ulysses).
</details>

<details><summary>6. What does DPO's β do? What are the known problems with DPO?</summary>

β is the strength of the implicit KL constraint: large β → stay closer to the reference, and the preference margin saturates faster; small β → allows drifting farther from the reference. Known problems: the log-probs of chosen and rejected can **both decrease** (only the difference is optimized); sensitivity to length (long responses have more negative log-prob), sometimes requiring length normalization (SimPO uses average log-prob + margin); off-policy data distribution shift. IPO uses a squared loss to avoid overfitting to deterministic preferences.
</details>

<details><summary>7. Why does PPO need a clip instead of directly maximizing ratio·A? What is value loss clipping?</summary>

The same batch of rollouts is used for several epochs of updates, and ratio·A is a good approximation only when $\pi\approx\pi_\text{old}$ (the variance of importance sampling blows up as the policy drifts). clip + min forms a pessimistic lower bound, so once the policy has moved beyond ε there is no more incentive to push further (effectively a soft trust region, a simplification of TRPO). Value clipping: $\max\big((V-R)^2, (V_\text{old}+\text{clip}(V-V_\text{old},\pm\epsilon)-R)^2\big)$, which limits how much the critic changes per update; empirically it does not necessarily help.
</details>

<details><summary>8. What are the main differences between GRPO and PPO? When does GRPO's signal vanish?</summary>

GRPO does not train a value model; it uses the rewards of the G samples for the same prompt as the baseline (within-group normalization), which saves memory and suits outcome rewards (verifiable math/code). When all responses in a group have the same reward (all correct or all wrong), std=0 → the advantage is 0 and there is no gradient -- DAPO filters such groups with dynamic sampling; dividing by std also amplifies the noise of "almost all correct" groups, and Dr. GRPO recommends dropping the std normalization and the per-length normalization (length bias).
</details>

<details><summary>9. How do the three KL estimators k1, k2, k3 differ? Should KL go in the reward or in the loss?</summary>

On samples from $\pi$, with $d=\log\pi_\text{ref}-\log\pi$: $k_1=-d$ (unbiased but can be negative and has high variance); $k_2=\tfrac12 d^2$ (biased, low variance, nonnegative; its bias is $O(d^3)$, since $\mathrm{KL}$ and $\mathbb E[k_2]$ agree to second order); $k_3=e^d-d-1$ (unbiased, nonnegative, low variance when $\pi\approx\pi_\text{ref}$; it can have heavy tails when $\pi_\text{ref}/\pi$ is large on some sampled token). PPO-RLHF (InstructGPT) adds $-\beta k_1$ to each token's reward; GRPO directly uses $\beta k_3$ as a loss term. Note that when k3 is used as a loss and differentiated, its gradient is not equal to the gradient of the true KL (some work has pointed this out), though in practice it is still commonly used.
</details>

<details><summary>10. Where is the throughput bottleneck usually in video DiT training? How do you locate it?</summary>

It may be data (video decoding/resizing can't keep up → GPU utilization periodically drops to 0; use the profiler to look at DataLoader wait time; fixes: pre-encode to latents, more workers, pin_memory + non_blocking), communication (TP all-reduce, FSDP all-gather not overlapped with compute), attention (long sequences $O(T^2)$ → FlashAttention, window/causal block attention), and host synchronization (logging with `.item()` every step). Quantitative metrics: samples/s, tokens/s, MFU; measure on a single card first and then look at scaling efficiency (weak scaling).
</details>
'''),
]
