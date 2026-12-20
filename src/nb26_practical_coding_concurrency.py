from build import md, code, ex

CELLS = [
    md(r'''
# 26 · Practical Coding II: Concurrency, Batching & Rate Limiting

Many research labs pair the ML coding round with a **practical engineering round**: a small, realistic
system built live in plain Python, usually with several levels of escalating requirements
("now make it concurrent", "now add retries", "now it must not exceed N requests per second").
This chapter drills the concurrency side of those rounds.

**Learning goals**
- Explain threads vs processes vs `asyncio` and what the GIL does and does not protect; pick the right tool for I/O-bound vs CPU-bound work
- Reproduce a race condition and fix it with a `Lock`; build producer–consumer pipelines with bounded queues (back-pressure) and poison-pill shutdown
- Build a **web crawler** in four levels: sequential BFS → thread pool → `asyncio` + `Semaphore` → depth limit + retries with exponential backoff and jitter
- Build a **token-bucket** and a **sliding-window** rate limiter with an injected clock, and a **dynamic request batcher** for model inference that routes results back through `Future`s
- Write a thread-safe LRU cache, avoid deadlocks by lock ordering, and put timeouts on blocking calls
- Test concurrent code **deterministically**: inject clocks, RNGs and `sleep`, instrument fakes, and only assert wall-clock speedups with generous margins

**Estimated time**: 3–3.5 hours (priority: crawler levels 1–4 → dynamic batcher → token bucket → producer–consumer → the rest)

> Practical-round rhythm: (1) clarify the interface and the failure modes, (2) write the simplest correct sequential version and test it, (3) add concurrency without changing the interface, (4) re-run the same tests, then add tests for the new property (concurrency cap, rate, latency). Keep the earlier levels working: interviewers often ask you to compare them.
'''),
    code(r'''
import asyncio
import concurrent.futures as cf
import heapq
import queue
import random
import sys
import threading
import time
from collections import Counter, OrderedDict, deque
from urllib.parse import urldefrag, urlsplit

print("python", sys.version.split()[0])


def run_async(coro):
    """Run a coroutine to completion from synchronous code.
    Plain scripts: asyncio.run. Inside Jupyter (an event loop is already running):
    run it on a fresh loop in a helper thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with cf.ThreadPoolExecutor(1) as pool:
        return pool.submit(asyncio.run, coro).result()


def run_with_deadline(target, timeout, *args):
    """Run target(*args) in a daemon thread; return True if it finished within `timeout` seconds.
    Used by the tests so a deadlocked or hanging solution fails instead of freezing the notebook."""
    err = []
    def wrapper():
        try:
            target(*args)
        except BaseException as e:  # surface exceptions to the caller
            err.append(e)
    t = threading.Thread(target=wrapper, daemon=True)
    t.start()
    t.join(timeout)
    if err:
        raise err[0]
    return not t.is_alive()
'''),

    # ------------------------------------------------------------------ 1. threads / processes / asyncio
    md(r'''
## 1. Threads, processes, `asyncio` and the GIL

| | threads (`threading`, `ThreadPoolExecutor`) | processes (`multiprocessing`, `ProcessPoolExecutor`) | `asyncio` |
|---|---|---|---|
| scheduling | pre-emptive, by the OS | pre-emptive, by the OS | cooperative: switches only at `await` |
| memory | shared | separate (pickle to communicate) | shared, single thread |
| good for | blocking I/O, C extensions that release the GIL (NumPy, PyTorch ops, file/socket I/O) | CPU-bound pure Python | many (thousands) concurrent I/O waits |
| cost | ~MBs of stack per thread | process startup + pickling | very cheap tasks |

### Definitions

- A **process** is a running program with its own address space. A **thread** is an independent flow of
  control *inside* a process; all threads of a process share its memory (objects, globals).
- A task is **CPU-bound** if its running time is dominated by computation on the CPU, and **I/O-bound** if it is
  dominated by *waiting*: for the network, the disk, a timer, another service. A waiting thread uses no CPU.
- **Concurrency** means several tasks are in progress at once (their lifetimes overlap); **parallelism** means
  several instructions execute at the same instant on different cores. Waiting overlaps without parallelism.
- A **race condition** is a bug whose outcome depends on how the operations of concurrent threads interleave.
  A **critical section** is code that must not interleave with another thread's critical section on the same
  data; a **lock** (mutex) enforces this: at most one thread holds it at a time, others block in `acquire`.

### What the GIL does and does not protect

The **GIL** (global interpreter lock) is one mutex inside CPython; a thread must hold it to execute Python bytecode.
Precisely:

1. **At most one thread executes Python bytecode at any instant.** The interpreter asks the running thread to hand
   the GIL over every `sys.getswitchinterval()` seconds (5 ms by default). A thread also releases it whenever it
   enters a blocking system call (`time.sleep`, socket `recv`, file `read`, a `Lock.acquire` that has to wait) or a C
   extension that releases it explicitly (most large NumPy/PyTorch kernels).
2. **Consequence for CPU-bound pure Python:** by (1), $k$ threads do the work of one thread plus switching overhead.
   No speedup; use processes (separate interpreters, separate GILs) or move the hot loop into native code.
3. **Consequence for I/O-bound work:** a thread that is waiting has released the GIL, so other threads run meanwhile.
   $N$ waits of $t_\text{io}$ seconds overlap; with $W$ workers
   $$T_\text{seq} = N\, t_\text{io}, \qquad T_\text{threads} \approx \left\lceil \tfrac{N}{W} \right\rceil t_\text{io}
   \quad(\text{assuming CPU time per task} \ll t_\text{io}).$$
4. **What it does NOT protect: your multi-step operations.** The GIL makes each *single bytecode* atomic, not a
   Python statement. `self.value += 1` compiles to separate instructions: load the attribute (read), add (modify),
   store the attribute (write); see the `dis` output below. A switch between them loses an update:

   | step | thread A | thread B | `value` in memory |
   |---|---|---|---|
   | 1 | reads 5 | | 5 |
   | 2 | | reads 5 | 5 |
   | 3 | writes 6 | | 6 |
   | 4 | | writes 6 | 6 (one increment lost) |

   The same holds for every **check-then-act** sequence, e.g. `if url not in seen: seen.add(url)`: two threads can
   both pass the check before either adds.

### Ordering and visibility: "happens-before"

Atomicity is half the story; the other half is *visibility*: when thread B reads data written by thread A, is B
guaranteed to see A's write? A **happens-before** relation answers this: if event X happens-before event Y, every
effect of X is visible to Y. The synchronisation primitives create these edges:
- **Lock**: a `release()` happens-before the next `acquire()` of the same lock. So whatever a thread wrote inside a
  critical section is visible to the next thread entering it.
- **Queue**: `q.put(item)` happens-before the `q.get()` that returns that item (the queue locks internally). Data handed
  over through a queue is safely published: the consumer needs no extra lock to read it.
- **Threads and futures**: `t.start()` happens-before everything `t` does; everything `t` does happens-before
  `t.join()` returns; `fut.set_result(v)` happens-before `fut.result()` returns `v`.

In CPython the GIL happens to provide visibility for free, but code written against these rules stays correct on
free-threaded builds and in any other language the interviewer may switch to.

> 🗣️ **How to say it in the interview**: "This workload is I/O-bound, so threads or asyncio are the right tool: a thread blocked on the network releases the GIL. If it were CPU-bound pure Python, I would use a process pool, or push the hot loop into NumPy or PyTorch, which release the GIL internally."
'''),
    code(r'''
# Worked example: the GIL in action (timings are printed, never asserted).
def cpu_task(n=150_000):
    s = 0
    for i in range(n):
        s += i * i
    return s

def io_task(_=None):
    time.sleep(0.02)      # releases the GIL, like a network call

for name, fn in [("CPU-bound", cpu_task), ("I/O-bound", io_task)]:
    t0 = time.perf_counter()
    for _ in range(8):
        fn()
    seq = time.perf_counter() - t0
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: fn(), range(8)))
    par = time.perf_counter() - t0
    print(f"{name:9s}: sequential {seq*1e3:6.1f} ms | 8 threads {par*1e3:6.1f} ms | speedup {seq/par:4.1f}x")

# Worked example: `self.value += 1` is several bytecodes (read, modify, write); a switch can occur between them
import dis
class _Demo:
    def inc(self):
        self.value += 1
print("bytecode of `self.value += 1`:", [ins.opname for ins in dis.get_instructions(_Demo.inc)])
'''),
    md(r'''
### A race condition, reproduced

Below, `UnsafeCounter.increment` reads the value, yields (`time.sleep(0)` stands in for "anything that
lets another thread run"), then writes. Two threads read the same old value and one increment is lost.
The number of lost updates varies from run to run, which is exactly why we **print** it rather than
assert on it.
'''),
    code(r'''
class UnsafeCounter:
    def __init__(self):
        self.value = 0
    def increment(self):
        v = self.value
        time.sleep(0)          # a thread switch here loses updates
        self.value = v + 1

def hammer(counter, n_threads=4, per_thread=300):
    def work():
        for _ in range(per_thread):
            counter.increment()
    ts = [threading.Thread(target=work) for _ in range(n_threads)]
    for t in ts: t.start()
    for t in ts: t.join()
    return n_threads * per_thread

c = UnsafeCounter()
expected = hammer(c)
print(f"UnsafeCounter: expected {expected}, got {c.value} -> lost {expected - c.value} updates (varies per run)")
'''),
    ex(r'''
class SafeCounter:
    """Thread-safe counter.
    increment(n=1): add n atomically. value: property returning the current count.
    Many threads may call increment concurrently; no update may be lost."""
    def __init__(self):
        # TODO
        raise NotImplementedError

    def increment(self, n=1):
        # TODO
        raise NotImplementedError

    @property
    def value(self):
        # TODO
        raise NotImplementedError
''', r'''
class SafeCounter:
    """Thread-safe counter.
    increment(n=1): add n atomically. value: property returning the current count.
    Many threads may call increment concurrently; no update may be lost."""
    def __init__(self):
        self._lock = threading.Lock()
        self._value = 0

    def increment(self, n=1):
        with self._lock:
            self._value += n

    @property
    def value(self):
        with self._lock:
            return self._value
'''),
    code(r'''
# tests: a tiny switch interval makes thread switches (and thus races) far more frequent
old = sys.getswitchinterval()
sys.setswitchinterval(1e-6)
try:
    c = SafeCounter()
    def work():
        for _ in range(3000):
            c.increment()
        c.increment(5)
    ts = [threading.Thread(target=work) for _ in range(8)]
    for t in ts: t.start()
    for t in ts: t.join()
finally:
    sys.setswitchinterval(old)
assert c.value == 8 * 3000 + 8 * 5, c.value
assert SafeCounter().value == 0
print("✅ SafeCounter")
'''),
    md(r'''
### Thread pools: an order-preserving parallel map

`ThreadPoolExecutor.map` already preserves input order; in an interview you may be asked to build it from
`submit` + futures (or from raw threads) to show you understand what it does: at most `max_workers` calls
in flight, results placed by **index** (not by completion order), and the first exception re-raised.

⚠️ **Common pitfalls**
- Appending results in completion order (`as_completed`) and returning them as if they were in input order.
- Swallowing exceptions: `future.result()` re-raises the worker's exception; if you never call it, errors vanish silently.
- Creating one thread per item for 100k items: use a bounded pool.
'''),
    ex(r'''
def parallel_map(fn, items, max_workers):
    """Apply fn to every element of the list `items` using at most `max_workers` concurrent calls.
    Returns a list of results in the SAME order as `items`.
    If any call raises, re-raise that exception (after the calls in flight have finished is fine).
    """
    # TODO
    raise NotImplementedError
''', r'''
def parallel_map(fn, items, max_workers):
    """Apply fn to every element of the list `items` using at most `max_workers` concurrent calls.
    Returns a list of results in the SAME order as `items`.
    If any call raises, re-raise that exception (after the calls in flight have finished is fine).
    """
    results = [None] * len(items)
    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fn, x): i for i, x in enumerate(items)}
        for fut in cf.as_completed(futures):
            results[futures[fut]] = fut.result()   # re-raises the worker's exception
    return results
'''),
    code(r'''
# tests: instrumented sleep-based function
class Instrumented:
    def __init__(self, latency):
        self.latency, self.lock, self.inflight, self.peak = latency, threading.Lock(), 0, 0
    def __call__(self, x):
        with self.lock:
            self.inflight += 1; self.peak = max(self.peak, self.inflight)
        try:
            time.sleep(self.latency * (1 + (x % 3)))   # uneven latencies: completion order != input order
            return x * x
        finally:
            with self.lock:
                self.inflight -= 1

f = Instrumented(0.01)
xs = list(range(24))
t0 = time.perf_counter(); out = parallel_map(f, xs, max_workers=6); dt_par = time.perf_counter() - t0
assert out == [x * x for x in xs], out
assert f.peak <= 6, f"concurrency limit exceeded: {f.peak}"
assert f.peak >= 2, "no concurrency observed"
t0 = time.perf_counter(); [f(x) for x in xs]; dt_seq = time.perf_counter() - t0
assert dt_par < dt_seq / 2, (dt_par, dt_seq)          # ideal is ~6x; we only ask for 2x
assert parallel_map(f, [], 3) == []

def boom(x):
    if x == 3:
        raise ValueError("bad item")
    return x
try:
    parallel_map(boom, list(range(6)), 2); raise AssertionError("exception was swallowed")
except ValueError:
    pass
print(f"✅ parallel_map (sequential {dt_seq*1e3:.0f} ms, parallel {dt_par*1e3:.0f} ms)")
'''),
    md(r'''
### `asyncio`: bounded concurrency with a `Semaphore`

**Model.** An *event loop* runs on one thread and repeatedly resumes whichever **coroutine** (an `async def`
function in progress) is ready. A coroutine runs uninterrupted until it reaches an `await` on something that is not
ready yet (a timer, a socket), at which point it is suspended and the loop resumes another one. Consequences:
1. Code between two `await`s is atomic with respect to other coroutines: no locks are needed for a check-then-act
   that contains no `await`.
2. A blocking call (`time.sleep`, a synchronous HTTP client, a long CPU loop) never yields, so it freezes *every*
   coroutine for its duration.
3. Concurrency costs one small object per task (no thread stack), so 10k concurrent waits are cheap.

**Semaphore.** A semaphore holds a counter initialised to `limit`; `acquire` decrements it, waiting while it is 0,
and `release` increments it. Invariant: (number of holders) = `limit` − counter ≤ `limit`. Wrapping the awaited work
in `async with sem:` therefore guarantees at most `limit` of them are in progress at any time.

⚠️ **Common pitfalls**
- Calling `time.sleep` instead of `await asyncio.sleep` inside a coroutine (blocks the event loop).
- Creating the coroutine objects all at once is fine, but they must not *start* their I/O before acquiring the semaphore.
- `asyncio.run` cannot be called from inside a running loop (e.g. Jupyter): this notebook's `run_async` helper handles that.

> 🗣️ **How to say it in the interview**: "I'll create one task per job but gate the actual I/O with a semaphore, so at most `limit` requests are in flight; `gather` returns results in submission order, which keeps the output deterministic."
'''),
    ex(r'''
async def gather_limited(factories, limit):
    """factories: list of zero-argument async callables (calling one returns a coroutine).
    Run them concurrently with at most `limit` running at any time.
    Returns their results as a list in the same order as `factories`.
    """
    # TODO
    raise NotImplementedError
''', r'''
async def gather_limited(factories, limit):
    """factories: list of zero-argument async callables (calling one returns a coroutine).
    Run them concurrently with at most `limit` running at any time.
    Returns their results as a list in the same order as `factories`.
    """
    sem = asyncio.Semaphore(limit)

    async def run(factory):
        async with sem:
            return await factory()

    return await asyncio.gather(*(run(f) for f in factories))
'''),
    code(r'''
# tests
def make_factories(n, latency=0.01):
    state = {"inflight": 0, "peak": 0}
    def factory_for(i):
        async def job():
            state["inflight"] += 1; state["peak"] = max(state["peak"], state["inflight"])
            await asyncio.sleep(latency * (1 + (i % 3)))
            state["inflight"] -= 1
            return 10 * i
        return job
    return [factory_for(i) for i in range(n)], state

for n, limit in [(20, 5), (3, 8), (1, 1), (12, 1)]:
    facs, st = make_factories(n)
    out = run_async(gather_limited(facs, limit))
    assert list(out) == [10 * i for i in range(n)], out
    assert st["peak"] == min(limit, n), (n, limit, st["peak"])   # never above the limit, and actually concurrent
assert list(run_async(gather_limited([], 3))) == []
print("✅ gather_limited")
'''),

    # ------------------------------------------------------------------ 2. producer-consumer
    md(r'''
## 2. Producer–consumer with a bounded queue

`queue.Queue` is a thread-safe FIFO. The classic pipeline:

```
producer ──put──▶ [ bounded Queue(maxsize) ] ──get──▶ worker 1..W ──▶ results
```

**Back-pressure** means a slow consumer automatically slows the producer down. With `maxsize > 0`, `put` blocks
while the queue holds `maxsize` items. **Claim:** while the $W$ workers are busy, the producer has pulled at most
`maxsize` $+\,W + 1$ items from its input that are not yet finished. *Argument:* every pulled, unfinished item is in
exactly one of three places: (1) inside the queue, at most `maxsize`; (2) held by a worker, at most one per worker, so
at most $W$; (3) in the producer's hand, blocked in `put`, at most 1. Memory is therefore $O(\text{maxsize} + W)$ items
regardless of the input size. (The test below checks exactly this bound.)

**Shutdown with poison pills.** After the last item, the producer puts one sentinel per worker; a worker that `get`s a
sentinel exits. *Why this is correct:* (1) the queue is FIFO and the sentinels are put after every real item, so each
worker sees a sentinel only after all real items have been taken; (2) a worker exits after consuming exactly one
sentinel, and there are exactly $W$ sentinels, so every worker exits and none blocks forever in `get`; (3) `join()` on
all workers therefore returns, and by the happens-before edge of `join` all results they stored are visible.
Use a unique object (`STOP = object()`) compared with `is`, never `None` if `None` could be data.

**Ordering.** Workers finish out of order; tag each item with its input index and assemble the output by index.

⚠️ **Common pitfalls**
- One sentinel for W workers: only one worker exits, `join()` hangs forever.
- `list(items)` before producing: defeats back-pressure on a huge or infinite iterator.
- Daemon threads that are never joined: the main thread returns while work is still in flight.

**Interviewer:** "Process a stream of records with 4 workers." → **Follow-up 1**: "The input is 100 GB; memory must stay bounded." (bounded queue) → **Follow-up 2**: "Shut down cleanly and return results in input order." (poison pills + index tags) → **Follow-up 3**: "A worker raises; what happens?" (catch, record, keep draining so the producer never blocks forever, re-raise at the end).
'''),
    ex(r'''
def run_pipeline(items, worker_fn, num_workers=4, maxsize=8):
    """Producer-consumer pipeline.
    items: any iterable (possibly huge): pull from it lazily, one item at a time, and put the items
           into a queue.Queue(maxsize) so that a full queue blocks the producer (back-pressure).
    worker_fn: called as worker_fn(item) in one of `num_workers` worker threads (assume it does not raise).
    Shut workers down with poison pills; join all threads before returning.
    Returns [worker_fn(x) for x in items] in input order.
    """
    # TODO
    raise NotImplementedError
''', r'''
def run_pipeline(items, worker_fn, num_workers=4, maxsize=8):
    """Producer-consumer pipeline.
    items: any iterable (possibly huge): pull from it lazily, one item at a time, and put the items
           into a queue.Queue(maxsize) so that a full queue blocks the producer (back-pressure).
    worker_fn: called as worker_fn(item) in one of `num_workers` worker threads (assume it does not raise).
    Shut workers down with poison pills; join all threads before returning.
    Returns [worker_fn(x) for x in items] in input order.
    """
    STOP = object()
    q = queue.Queue(maxsize=maxsize)
    results = {}
    results_lock = threading.Lock()

    def worker():
        while True:
            task = q.get()
            if task is STOP:
                return
            i, x = task
            y = worker_fn(x)
            with results_lock:
                results[i] = y

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(num_workers)]
    for w in workers:
        w.start()
    n = 0
    for n, x in enumerate(items, start=1):      # producer runs in the calling thread
        q.put((n - 1, x))                        # blocks while the queue is full
    for _ in workers:
        q.put(STOP)
    for w in workers:
        w.join()
    return [results[i] for i in range(n)]
'''),
    code(r'''
# tests
assert run_pipeline(range(50), lambda x: x * 3, num_workers=4, maxsize=5) == [3 * x for x in range(50)]
assert run_pipeline([], lambda x: x, 3, 2) == []
assert run_pipeline(iter([7]), lambda x: -x, num_workers=5, maxsize=1) == [-7]

# back-pressure: workers are blocked on a gate; count how many items the producer pulled meanwhile
gate = threading.Event()
pulled = [0]
def source(n=1000):
    for i in range(n):
        pulled[0] += 1
        yield i
def gated(x):
    gate.wait(5.0)
    return x + 1
box = {}
t = threading.Thread(target=lambda: box.setdefault("out", run_pipeline(source(), gated, num_workers=3, maxsize=4)), daemon=True)
t.start()
time.sleep(0.3)
pulled_while_blocked = pulled[0]
gate.set()
t.join(10)
assert not t.is_alive(), "pipeline did not shut down (missing poison pills?)"
assert pulled_while_blocked <= 4 + 3 + 1, f"producer pulled {pulled_while_blocked} items: queue is not bounded"
assert box["out"] == [i + 1 for i in range(1000)]
print(f"✅ run_pipeline (producer pulled {pulled_while_blocked} items while workers were blocked)")
'''),

    # ------------------------------------------------------------------ 3. web crawler
    md(r'''
## 3. Web crawler in four levels

A frequently reported practical question: *"Given `fetch(url) -> list of links`, crawl every page reachable
from `start_url` on the same host."* It escalates: make it concurrent, cap concurrency, add a depth limit,
handle flaky servers. We use an **in-memory fake web** so the tests are fast, offline and instrumented.

The fake web below records how many fetches are in flight at once (`max_inflight`) and how often each URL
was fetched (`fetch_count`), so tests can verify the concurrency cap and the "fetch each page once" rule
without looking at your code.

**Rules for every level**
- Only follow links whose host (`host_of(url)`) equals the start URL's host.
- Compare URLs after `normalize_url` (drops a `#fragment`).
- Fetch each URL at most once (dedup on discovery, not on fetch, or concurrent workers race to the same page).
- A dead link (`PageNotFound`) is still part of the visited set, it just has no out-links.

**Model.** Pages are vertices of a directed graph $G$; a link from page $u$ to page $v$ is an edge $u \to v$.
Restrict $G$ to same-host URLs (after normalisation). The **specification** of every level is: return the set $R$ of
vertices reachable from the start vertex $s$. This is a *set*, so it does not depend on the order in which pages are
fetched; that is exactly what lets us test the concurrent versions against the sequential one.
'''),
    code(r'''
class PageNotFound(Exception):
    pass

class TransientError(Exception):
    pass

def host_of(url):
    return urlsplit(url).netloc

def normalize_url(url):
    return urldefrag(url)[0]


class FakeWeb:
    """pages: {url: (links, latency_seconds)}. flaky: {url: number of TransientErrors before success}.
    fetch(url) -> list of links (blocking); afetch(url) -> same, as a coroutine.
    Unknown URLs raise PageNotFound. Instrumented: fetch_count[url], max_inflight."""
    def __init__(self, pages, flaky=None):
        self.pages = pages
        self.flaky = dict(flaky or {})
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0
        self.fetch_count = Counter()

    def _enter(self, url):
        with self.lock:
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            self.fetch_count[url] += 1
            fail = self.flaky.get(url, 0) > 0
            if fail:
                self.flaky[url] -= 1
            return fail

    def _exit(self):
        with self.lock:
            self.inflight -= 1

    def _result(self, url, fail):
        if url not in self.pages:
            raise PageNotFound(url)
        if fail:
            raise TransientError(url)
        return list(self.pages[url][0])

    def fetch(self, url):
        fail = self._enter(url)
        try:
            time.sleep(self.pages.get(url, ((), 0.0))[1])
            return self._result(url, fail)
        finally:
            self._exit()

    async def afetch(self, url):
        fail = self._enter(url)
        try:
            await asyncio.sleep(self.pages.get(url, ((), 0.0))[1])
            return self._result(url, fail)
        finally:
            self._exit()


def make_web(n=40, links_per_page=4, latency=0.0, seed=0, host="site.test"):
    """Random site: page 0 links to pages 1..8 (a wide first level), other pages link to random pages,
    plus external links, #fragment links and a few dead links."""
    rng = random.Random(seed)
    url = lambda i: f"http://{host}/p{i}"
    pages = {}
    for i in range(n):
        targets = list(range(1, min(9, n))) if i == 0 else [rng.randrange(n) for _ in range(links_per_page)]
        links = [url(j) for j in targets]
        if rng.random() < 0.3: links.append(url(rng.randrange(n)) + "#section")
        if rng.random() < 0.3: links.append(f"http://other.test/p{rng.randrange(5)}")
        if rng.random() < 0.15: links.append(f"http://{host}/missing{rng.randrange(3)}")
        pages[url(i)] = (links, latency)
    for k in range(5):  # the external site exists, but a correct crawler never fetches it
        pages[f"http://other.test/p{k}"] = ([url(0)], latency)
    return pages


def reference_reachable(pages, start, max_depth=None, dead=()):
    """Reference BFS: {url: depth} of same-host pages reachable from start. Pages in `dead` have no out-links."""
    host, start = host_of(start), normalize_url(start)
    depth, frontier = {start: 0}, deque([start])
    while frontier:
        u = frontier.popleft()
        if (max_depth is not None and depth[u] >= max_depth) or u not in pages or u in dead:
            continue
        for v in pages[u][0]:
            v = normalize_url(v)
            if host_of(v) == host and v not in depth:
                depth[v] = depth[u] + 1
                frontier.append(v)
    return depth

demo = make_web(10)
print("example page:", next(iter(demo.items())))
print("reachable from p0:", len(reference_reachable(demo, "http://site.test/p0")), "pages")
'''),
    md(r'''
### Level 1: sequential BFS

BFS with a `deque` frontier and a `seen` set. Mark a URL as seen **when it is enqueued**, not when it is fetched.

**Invariant:** `seen` = (URLs already fetched) ∪ (URLs in the frontier), and every URL in `seen` is in $R$.
*Correctness argument:*
1. *Each URL is fetched at most once:* a URL enters the frontier only in the same step that adds it to `seen`, and
   only if it was not in `seen` before, so it is enqueued at most once; it is fetched once per dequeue.
2. *Nothing unreachable is visited:* by induction, the start is reachable, and a URL is added only as a same-host link
   of a fetched (hence reachable) page.
3. *Everything reachable is visited:* take a path $s = v_0 \to v_1 \to \dots \to v_k$. If $v_i$ is fetched, all its links
   are added to `seen`, including $v_{i+1}$; the loop stops only when the frontier is empty, so every URL in `seen` gets
   fetched. Induction on $i$ gives $v_k \in$ `seen`.
4. *Termination:* each iteration removes one URL from the frontier and the frontier receives each URL at most once,
   so there are at most $|R|$ iterations.

**Complexity:** $|R|$ fetches and $O(|R| + E_R)$ set operations, where $E_R$ is the number of links on visited pages.
Memory $O(|R|)$. In BFS order, URLs are also fetched in non-decreasing distance from $s$, which Level 4 relies on.

> 🗣️ **How to say it in the interview**: "I'll start with a sequential BFS: a deque frontier, a seen set that I update when I enqueue, and a same-host filter on normalized URLs. That gives me a correct baseline whose visited set I can reuse as the oracle when I add concurrency."
'''),
    ex(r'''
def crawl_bfs(start_url, fetch):
    """Sequential BFS crawl.
    fetch(url) -> list of link URLs, or raises PageNotFound.
    Follow only links on the same host as start_url, compared after normalize_url.
    Fetch every URL at most once. Returns the set of visited (normalized) URLs, including start_url
    and dead links (pages whose fetch raised PageNotFound).
    """
    # TODO
    raise NotImplementedError
''', r'''
def crawl_bfs(start_url, fetch):
    """Sequential BFS crawl.
    fetch(url) -> list of link URLs, or raises PageNotFound.
    Follow only links on the same host as start_url, compared after normalize_url.
    Fetch every URL at most once. Returns the set of visited (normalized) URLs, including start_url
    and dead links (pages whose fetch raised PageNotFound).
    """
    start = normalize_url(start_url)
    host = host_of(start)
    seen = {start}
    frontier = deque([start])
    while frontier:
        url = frontier.popleft()
        try:
            links = fetch(url)
        except PageNotFound:
            continue
        for link in links:
            link = normalize_url(link)
            if host_of(link) == host and link not in seen:
                seen.add(link)
                frontier.append(link)
    return seen
'''),
    code(r'''
# tests
for seed in range(5):
    pages = make_web(40, seed=seed)
    web = FakeWeb(pages)
    got = crawl_bfs("http://site.test/p0", web.fetch)
    assert set(got) == set(reference_reachable(pages, "http://site.test/p0")), seed
    assert max(web.fetch_count.values()) == 1, "a URL was fetched twice"
    assert all(host_of(u) == "site.test" for u in web.fetch_count), "fetched an external host"
# tiny hand-made web: cycle, fragment, external link, dead link
tiny = {"http://a.test/": (["http://a.test/x", "http://b.test/", "http://a.test/x#top"], 0),
        "http://a.test/x": (["http://a.test/", "http://a.test/dead"], 0)}
assert set(crawl_bfs("http://a.test/", FakeWeb(tiny).fetch)) == {"http://a.test/", "http://a.test/x", "http://a.test/dead"}
assert set(crawl_bfs("http://a.test/nothing", FakeWeb(tiny).fetch)) == {"http://a.test/nothing"}
print("✅ crawl_bfs")
'''),
    md(r'''
### Level 2: thread-pool crawler with a concurrency cap

The visited set and the frontier are touched by one **coordinator** thread only (the caller); workers only run
`fetch`. The coordinator keeps up to `max_workers` fetches in flight and reacts to whichever finishes first
(`cf.wait(..., return_when=FIRST_COMPLETED)`). This avoids locks on the shared state entirely.

*Why it is still correct:* the Level 1 argument never used the order in which frontier URLs are fetched, only that
(a) a URL is added to `seen` in the same step it is scheduled, and (b) every scheduled URL is eventually fetched and its
links processed. Both still hold, and since only the coordinator touches `seen`, (a) needs no lock.
*Concurrency cap:* the coordinator submits only while `len(inflight) < max_workers`, and a future leaves `inflight`
only after it completed, so at most `max_workers` fetches run at once.
*Termination:* stop when `pending` is empty **and** `inflight` is empty. Stopping when only `pending` is empty is wrong:
an in-flight fetch can still return new links.

Alternative designs (also fine): workers pull from a `queue.Queue` and use `q.task_done()` / `q.join()` for
termination, with a `Lock` around the `seen` set; or a level-synchronous BFS (`pool.map` over each frontier),
which is simpler but waits for the slowest page of each level.

⚠️ **Common pitfalls**
- Check-then-add on a shared `seen` set from many threads without a lock: two workers both see "not seen" and fetch the page twice.
- Termination by "queue is empty": the queue can be empty while workers are still about to add links.
- `ThreadPoolExecutor(max_workers=...)` caps threads, but if you also call `fetch` in the coordinator, the cap is exceeded.
'''),
    ex(r'''
def crawl_threaded(start_url, fetch, max_workers=8):
    """Same contract as crawl_bfs, but fetches run concurrently in threads, with at most
    `max_workers` fetches in flight at any time. Returns the set of visited URLs."""
    # TODO
    raise NotImplementedError
''', r'''
def crawl_threaded(start_url, fetch, max_workers=8):
    """Same contract as crawl_bfs, but fetches run concurrently in threads, with at most
    `max_workers` fetches in flight at any time. Returns the set of visited URLs."""
    start = normalize_url(start_url)
    host = host_of(start)
    seen = {start}
    pending = deque([start])
    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        inflight = set()
        while pending or inflight:
            while pending and len(inflight) < max_workers:
                inflight.add(pool.submit(fetch, pending.popleft()))
            done, inflight = cf.wait(inflight, return_when=cf.FIRST_COMPLETED)
            for fut in done:
                try:
                    links = fut.result()
                except PageNotFound:
                    continue
                for link in links:
                    link = normalize_url(link)
                    if host_of(link) == host and link not in seen:
                        seen.add(link)
                        pending.append(link)
    return seen
'''),
    code(r'''
# tests: identical visited sets, cap respected, each URL fetched once, real speedup
for seed in range(3):
    pages = make_web(40, seed=seed)
    web = FakeWeb(pages)
    assert set(crawl_threaded("http://site.test/p0", web.fetch, max_workers=4)) == set(crawl_bfs("http://site.test/p0", FakeWeb(pages).fetch))
    assert max(web.fetch_count.values()) == 1

slow = make_web(60, latency=0.01, seed=7)
web_seq, web_par = FakeWeb(slow), FakeWeb(slow)
t0 = time.perf_counter(); seq = crawl_bfs("http://site.test/p0", web_seq.fetch); t_seq = time.perf_counter() - t0
t0 = time.perf_counter(); par = crawl_threaded("http://site.test/p0", web_par.fetch, max_workers=6); t_par = time.perf_counter() - t0
assert set(par) == set(seq)
assert web_par.max_inflight <= 6, f"concurrency cap exceeded: {web_par.max_inflight}"
assert web_par.max_inflight >= 2, "no concurrency observed"
assert max(web_par.fetch_count.values()) == 1
assert t_par < t_seq / 1.5, (t_seq, t_par)        # typically 4-6x; generous margin
assert set(crawl_threaded("http://a.test/", FakeWeb(tiny).fetch, 3)) == {"http://a.test/", "http://a.test/x", "http://a.test/dead"}
print(f"✅ crawl_threaded (sequential {t_seq*1e3:.0f} ms, threaded {t_par*1e3:.0f} ms, peak in-flight {web_par.max_inflight})")
'''),
    md(r'''
### Level 3: `asyncio` crawler with a `Semaphore`

Same algorithm, one thread. Because there is no pre-emption, `if url not in seen: seen.add(url)` with no `await`
in between is atomic: no lock needed. A clean structure is a fixed set of `max_concurrency` worker tasks
consuming an `asyncio.Queue`, with `await q.join()` for termination; or one task per URL gated by a `Semaphore`.

> 🗣️ **How to say it in the interview**: "With asyncio the shared seen set needs no lock, since nothing can interleave between my membership check and the insert; there is no await there. The semaphore caps in-flight requests, which is what the server cares about, independently of how many tasks exist."
'''),
    ex(r'''
async def crawl_async(start_url, afetch, max_concurrency=8):
    """Async version of crawl_bfs. afetch(url) is a coroutine function returning the list of links
    (or raising PageNotFound). At most `max_concurrency` afetch calls may be in flight at once.
    Returns the set of visited URLs."""
    # TODO
    raise NotImplementedError
''', r'''
async def crawl_async(start_url, afetch, max_concurrency=8):
    """Async version of crawl_bfs. afetch(url) is a coroutine function returning the list of links
    (or raising PageNotFound). At most `max_concurrency` afetch calls may be in flight at once.
    Returns the set of visited URLs."""
    start = normalize_url(start_url)
    host = host_of(start)
    seen = {start}
    sem = asyncio.Semaphore(max_concurrency)

    async def visit(url):
        async with sem:
            try:
                links = await afetch(url)
            except PageNotFound:
                return
        children = []
        for link in links:
            link = normalize_url(link)
            if host_of(link) == host and link not in seen:
                seen.add(link)                      # no await between check and add: atomic
                children.append(visit(link))
        await asyncio.gather(*children)

    await visit(start)
    return seen
'''),
    code(r'''
# tests
for seed in range(3):
    pages = make_web(40, seed=seed)
    web = FakeWeb(pages)
    got = run_async(crawl_async("http://site.test/p0", web.afetch, max_concurrency=5))
    assert set(got) == set(reference_reachable(pages, "http://site.test/p0")), seed
    assert max(web.fetch_count.values()) == 1
web_a = FakeWeb(slow)
t0 = time.perf_counter(); got = run_async(crawl_async("http://site.test/p0", web_a.afetch, max_concurrency=6)); t_a = time.perf_counter() - t0
assert set(got) == set(seq)
assert 2 <= web_a.max_inflight <= 6, web_a.max_inflight
assert t_a < t_seq / 1.5, (t_seq, t_a)
assert set(run_async(crawl_async("http://a.test/", FakeWeb(tiny).afetch, 1))) == {"http://a.test/", "http://a.test/x", "http://a.test/dead"}
print(f"✅ crawl_async ({t_a*1e3:.0f} ms, peak in-flight {web_a.max_inflight})")
'''),
    md(r'''
### Level 4a: retries with exponential backoff and jitter

Transient failures (timeouts, HTTP 429/503) should be retried; permanent ones (404 → `PageNotFound`) should not.
**Exponential backoff with full jitter**: before retry $k = 0, 1, 2, \dots$ sleep
$$d_k \sim \mathcal{U}\!\left(0,\ \min(d_\max,\ d_0 \cdot 2^k)\right).$$
Here $d_0$ = `base_delay`, $d_\max$ = `max_delay`, and $\mathcal{U}(0, c)$ is the uniform distribution on $[0, c]$.

1. **Backoff** (the cap $c_k = \min(d_\max, d_0 2^k)$ doubles per retry) reduces the retry rate geometrically, giving an
   overloaded server room to recover. A constant delay keeps the offered load constant.
2. **Jitter** de-synchronises clients. Suppose 1000 clients fail at the same instant. Without jitter they all retry at
   exactly $t + d_0$, recreating the spike that caused the failure (a "thundering herd"). With full jitter their retries
   are spread uniformly over $[t, t + c_k]$, so the peak rate drops by a factor of order $c_k / (\text{request time})$.
3. **Bounded total wait:** the worst case of all sleeps is $\sum_{k=0}^{R-1} c_k \le \min(R\, d_\max,\ d_0 (2^R - 1))$ for
   $R$ = `max_retries`; the expected value is half that. For $d_0 = 0.1$ s, $R = 3$: at most 0.7 s, on average 0.35 s.

To test this deterministically we **inject** both the random generator (`rng.uniform`) and the `sleep` function:
the test passes a fake `sleep` that records the requested delays instead of waiting.

⚠️ **Common pitfalls**
- Retrying non-retryable errors (404, auth errors, bad requests).
- Off-by-one: `max_retries=3` means up to 4 attempts in total.
- Sleeping after the final failed attempt (wasted time) or swallowing the final exception.
- No cap on the delay ($2^{20} d_0$ is days).
'''),
    ex(r'''
def fetch_with_retry(fetch, url, *, max_retries=3, base_delay=0.1, max_delay=2.0, rng=None, sleep=time.sleep):
    """Call fetch(url); on TransientError retry up to `max_retries` more times (max_retries + 1 attempts in total).
    Before retry k (k = 0, 1, ...) call sleep(d) with d = rng.uniform(0, min(max_delay, base_delay * 2**k))
    ("full jitter"). rng: a random.Random (default: a fresh random.Random()). Never sleep after the last attempt.
    PageNotFound (and any other exception) propagates immediately without retrying.
    If every attempt raises TransientError, re-raise the last one. Returns fetch's result on success.
    """
    # TODO
    raise NotImplementedError
''', r'''
def fetch_with_retry(fetch, url, *, max_retries=3, base_delay=0.1, max_delay=2.0, rng=None, sleep=time.sleep):
    """Call fetch(url); on TransientError retry up to `max_retries` more times (max_retries + 1 attempts in total).
    Before retry k (k = 0, 1, ...) call sleep(d) with d = rng.uniform(0, min(max_delay, base_delay * 2**k))
    ("full jitter"). rng: a random.Random (default: a fresh random.Random()). Never sleep after the last attempt.
    PageNotFound (and any other exception) propagates immediately without retrying.
    If every attempt raises TransientError, re-raise the last one. Returns fetch's result on success.
    """
    rng = rng or random.Random()
    for attempt in range(max_retries + 1):
        try:
            return fetch(url)
        except TransientError:
            if attempt == max_retries:
                raise
            sleep(rng.uniform(0, min(max_delay, base_delay * 2 ** attempt)))
'''),
    code(r'''
# tests: fake sleep records delays; nothing actually waits
def flaky_fetch(n_failures, result=("ok",)):
    calls = [0]
    def fetch(url):
        calls[0] += 1
        if calls[0] <= n_failures:
            raise TransientError(url)
        return list(result)
    return fetch, calls

for n_fail in range(4):
    delays = []
    f, calls = flaky_fetch(n_fail)
    assert fetch_with_retry(f, "u", max_retries=3, base_delay=0.5, max_delay=3.0, rng=random.Random(0), sleep=delays.append) == ["ok"]
    assert calls[0] == n_fail + 1 and len(delays) == n_fail, (n_fail, calls, delays)
    for k, d in enumerate(delays):
        assert 0 <= d <= min(3.0, 0.5 * 2 ** k), (k, d)

# exhausted: 4 attempts, 3 sleeps, last TransientError re-raised
delays = []; f, calls = flaky_fetch(10)
try:
    fetch_with_retry(f, "u", max_retries=3, rng=random.Random(1), sleep=delays.append); raise AssertionError("should raise")
except TransientError:
    pass
assert calls[0] == 4 and len(delays) == 3

# permanent errors are not retried
def notfound(url):
    notfound.calls += 1; raise PageNotFound(url)
notfound.calls = 0; delays = []
try:
    fetch_with_retry(notfound, "u", rng=random.Random(0), sleep=delays.append); raise AssertionError("should raise")
except PageNotFound:
    pass
assert notfound.calls == 1 and delays == []

# deterministic given the injected rng; delays are jittered and grow up to the cap
def all_delays(seed, trials=60):
    out = []
    for _ in range(trials):
        d = []; f, _c = flaky_fetch(5)
        try:
            fetch_with_retry(f, "u", max_retries=4, base_delay=1.0, max_delay=6.0, rng=random.Random(seed + _), sleep=d.append)
        except TransientError:
            pass
        out.append(d)
    return out
A, B = all_delays(0), all_delays(0)
assert A == B, "same seeds must give the same delays"
assert all(len(d) == 4 for d in A)
caps = [1.0, 2.0, 4.0, 6.0]
assert all(0 <= d[k] <= caps[k] for d in A for k in range(4))
assert max(d[3] for d in A) > 4.0, "no exponential growth (delay at retry 3 never exceeded 4x base)"
assert len({round(d[0], 9) for d in A}) > 10, "no jitter"
print("✅ fetch_with_retry")
'''),
    md(r'''
### Level 4b: depth limit + retries, concurrently

**Spec.** $\text{dist}(v)$ is the length of the shortest link path from $s$ to $v$ (pages that finally fail count as
having no out-links). Return $\{v : \text{dist}(v) \le D\}$ with their distances, where $D$ = `max_depth`.

**Level-synchronous BFS** fetches the whole frontier $F_d$ (all URLs at distance exactly $d$) concurrently, waits for all
of it, then builds $F_{d+1}$ = (new same-host links of pages in $F_d$). *Claim:* every URL first discovered while
expanding $F_d$ has distance exactly $d+1$. *Argument by induction on $d$:* all URLs at distance $\le d$ are already in
`depth` before $F_d$ is expanded (induction hypothesis), so a URL that is new now has distance $> d$; it is a link of a
page at distance $d$, so its distance is $\le d+1$. Hence exactly $d+1$.

⚠️ **Subtle bug in the non-synchronous version.** A pool crawler that carries `(url, depth)` pairs and records the depth
at first discovery is *not* guaranteed to produce shortest depths: if a slow page at depth 1 and a fast page at depth 2
both link to $v$, and the depth-2 page finishes first, $v$ is recorded at depth 3 instead of 2, and may even be dropped by
the depth limit. Sequential BFS avoids this because it processes pages in non-decreasing depth; concurrency breaks that
order. Fixes: level-synchronous rounds (used here), or allow a later, smaller depth to overwrite and re-expand.

*Cost of the barrier:* each level waits for its slowest page, so the total time is $\sum_d \max_{u \in F_d} t(u)$ rather
than the busy-pool optimum; usually acceptable, and worth stating as a trade-off.

**Interviewer:** "Crawl the site." → **Follow-up 1**: "It is slow, make it concurrent, but never more than 8 connections." → **Follow-up 2**: "Only go 3 clicks deep." → **Follow-up 3**: "Some servers return 503 now and then." → **Follow-up 4**: "How would you distribute this over 100 machines?" (partition URLs by hash of host to a shard owner; shared frontier/seen set in a key-value store or a Bloom filter; per-host politeness rate limits).
'''),
    ex(r'''
def crawl_with_depth(start_url, fetch, max_depth, *, max_workers=8, max_retries=3, base_delay=0.1,
                     rng=None, sleep=time.sleep):
    """Concurrent crawl with a depth limit and retries.
    Returns {url: depth}: the shortest click distance from start_url (depth 0) for every same-host,
    normalized URL with depth <= max_depth. Every returned URL is fetched (pages at depth == max_depth
    are fetched, but their links are not followed); no other URL is fetched.
    Each fetch goes through fetch_with_retry(fetch, url, max_retries=..., base_delay=..., rng=rng, sleep=sleep).
    A page whose fetch finally fails (PageNotFound or retries exhausted) stays in the result with no out-links.
    At most `max_workers` fetches in flight.
    """
    # TODO
    raise NotImplementedError
''', r'''
def crawl_with_depth(start_url, fetch, max_depth, *, max_workers=8, max_retries=3, base_delay=0.1,
                     rng=None, sleep=time.sleep):
    """Concurrent crawl with a depth limit and retries.
    Returns {url: depth}: the shortest click distance from start_url (depth 0) for every same-host,
    normalized URL with depth <= max_depth. Every returned URL is fetched (pages at depth == max_depth
    are fetched, but their links are not followed); no other URL is fetched.
    Each fetch goes through fetch_with_retry(fetch, url, max_retries=..., base_delay=..., rng=rng, sleep=sleep).
    A page whose fetch finally fails (PageNotFound or retries exhausted) stays in the result with no out-links.
    At most `max_workers` fetches in flight.
    """
    rng = rng or random.Random()
    start = normalize_url(start_url)
    host = host_of(start)
    depth = {start: 0}

    def safe_fetch(url):
        try:
            return fetch_with_retry(fetch, url, max_retries=max_retries, base_delay=base_delay, rng=rng, sleep=sleep)
        except (PageNotFound, TransientError):
            return []

    frontier = [start]
    with cf.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for d in range(max_depth + 1):
            if not frontier:
                break
            results = list(pool.map(safe_fetch, frontier))
            if d == max_depth:
                break
            nxt = []
            for links in results:
                for link in links:
                    link = normalize_url(link)
                    if host_of(link) == host and link not in depth:
                        depth[link] = d + 1
                        nxt.append(link)
            frontier = nxt
    return depth
'''),
    code(r'''
# tests: compare with a reference BFS on the same graph; flaky pages recover, very flaky pages are dead ends
pages = make_web(50, seed=3)
start = "http://site.test/p0"
flaky = {"http://site.test/p1": 2, "http://site.test/p2": 3, "http://site.test/p3": 9}   # p3 exceeds 3 retries
for max_depth in [0, 1, 2, 3, 10]:
    web = FakeWeb(pages, flaky=flaky)
    delays = []
    got = crawl_with_depth(start, web.fetch, max_depth, max_workers=4, max_retries=3,
                           rng=random.Random(0), sleep=delays.append)
    ref = reference_reachable(pages, start, max_depth=max_depth, dead={"http://site.test/p3"})
    assert dict(got) == ref, (max_depth, sorted(set(got) ^ set(ref)))
    assert set(web.fetch_count) == set(ref), "fetched a page outside the depth limit (or skipped one)"
    assert web.max_inflight <= 4
    if max_depth >= 1:
        assert web.fetch_count["http://site.test/p1"] == 3 and web.fetch_count["http://site.test/p3"] == 4
        assert len(delays) == 2 + 3 + 3
assert crawl_with_depth(start, FakeWeb(pages).fetch, 0, sleep=lambda s: None) == {start: 0}
print("✅ crawl_with_depth")
'''),

    # ------------------------------------------------------------------ 4. rate limiting
    md(r'''
## 4. Rate limiting with an injected clock

A **rate limiter** decides, for each request at time $t$, whether to accept it, so that accepted traffic obeys a
stated rate guarantee. Each request has a **cost** $c > 0$ (1 for "one request"; tokens or bytes otherwise).

### Token bucket

Parameters: refill rate $r$ (tokens per second) and capacity $C$. State: a real number $b$ (tokens) and the time
$t_\text{last}$ it was last updated. Rules:
1. Initially $b = C$ (the bucket starts full).
2. **Lazy refill** on every call at time $t$: $\;b \leftarrow \min\big(C,\ b + r\,(t - t_\text{last})\big)$, $\;t_\text{last} \leftarrow t$.
   This gives the same $b$ as a background thread adding tokens continuously, without the thread.
3. A request of cost $c$ is accepted iff $b \ge c$; then $b \leftarrow b - c$. A rejected request changes nothing.

**Invariant:** $0 \le b \le C$ at all times (refill is capped at $C$; we subtract only when $b \ge c$).

**Guarantee (burst + throughput).** For every time interval $[t_1, t_2]$, the total cost accepted in it is at most
$$C + r\,(t_2 - t_1).$$
*Argument:* $b(t_2) = b(t_1) + (\text{tokens added in } [t_1,t_2]) - (\text{cost accepted in } [t_1,t_2])$. Tokens added
are at most $r(t_2 - t_1)$ (the cap can only discard tokens), $b(t_1) \le C$ and $b(t_2) \ge 0$; rearrange.
So bursts are limited to $C$ (take $t_2 \to t_1$), and the long-run average to $r$. Conversely, a client that sends at
rate $\le r$ is never rejected once the bucket is full: the bucket is not a penalty for steady traffic.

*Worked example* ($r = 4$/s, $C = 3$): at $t=0$ three requests pass ($b$: 3→0), the fourth is rejected; at $t = 0.25$
one token has refilled, so one passes; after a long idle period $b$ is back to 3, not more.

`time_until(c)` follows from rule 2: the deficit $c - b$ refills in $(c - b)/r$ seconds (0 if $b \ge c$); for $c > C$ it
would be infinite, so the API rejects it with an error.

### Sliding-window log

Parameters: limit $L$ and window length $W$. State: a deque of timestamps of **accepted** requests. At time $t$: drop
timestamps $\le t - W$, then accept iff fewer than $L$ remain (and append $t$).
**Guarantee:** every half-open window $(t - W, t]$ contains at most $L$ accepted requests; exact, unlike the token
bucket, which permits $C + rW$ in a window. Cost: $O(L)$ memory per key; amortised $O(1)$ time per call (each timestamp
is appended once and popped at most once). The *sliding-window counter* approximation keeps only two fixed-window
counts and weights the previous one by its overlap with the sliding window: $O(1)$ memory, approximately exact.

**Why inject the clock?** Tests with `time.sleep` are slow and flaky. With `clock=FakeClock()` the test controls
time exactly: `clock.advance(0.25)` and assert. In production pass `time.monotonic` (never `time.time`, which can
jump backwards when the system clock is adjusted).

> 🗣️ **How to say it in the interview**: "I'll inject the clock as a callable so tests are deterministic, and I'll refill lazily from the elapsed time on each call, so there is no background thread and the state is just two numbers per key: tokens and last-update time."
'''),
    code(r'''
class FakeClock:
    """A controllable clock: call it to read the time; advance(dt) moves time forward."""
    def __init__(self, t=0.0):
        self.t = t
    def __call__(self):
        return self.t
    def advance(self, dt):
        self.t += dt

clk = FakeClock(); clk.advance(1.5); print("fake time:", clk())
'''),
    ex(r'''
class TokenBucket:
    """Token-bucket rate limiter.
    rate: tokens added per second; capacity: maximum tokens; clock: zero-arg callable returning seconds.
    The bucket starts full. Tokens refill continuously (lazily computed from elapsed time), capped at capacity.
    allow(cost=1) -> bool: if at least `cost` tokens are available, consume them and return True; else False
                           (a rejected request consumes nothing).
    time_until(cost=1) -> float: seconds until allow(cost) would succeed (0.0 if it would succeed now);
                                 does not consume tokens.
    Both raise ValueError if cost > capacity (it could never succeed).
    """
    def __init__(self, rate, capacity, clock=time.monotonic):
        # TODO
        raise NotImplementedError

    def allow(self, cost=1):
        # TODO
        raise NotImplementedError

    def time_until(self, cost=1):
        # TODO
        raise NotImplementedError
''', r'''
class TokenBucket:
    """Token-bucket rate limiter.
    rate: tokens added per second; capacity: maximum tokens; clock: zero-arg callable returning seconds.
    The bucket starts full. Tokens refill continuously (lazily computed from elapsed time), capped at capacity.
    allow(cost=1) -> bool: if at least `cost` tokens are available, consume them and return True; else False
                           (a rejected request consumes nothing).
    time_until(cost=1) -> float: seconds until allow(cost) would succeed (0.0 if it would succeed now);
                                 does not consume tokens.
    Both raise ValueError if cost > capacity (it could never succeed).
    """
    def __init__(self, rate, capacity, clock=time.monotonic):
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.tokens = float(capacity)
        self.last = clock()
        self.lock = threading.Lock()

    def _refill(self):
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now

    def allow(self, cost=1):
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        with self.lock:
            self._refill()
            if self.tokens >= cost:
                self.tokens -= cost
                return True
            return False

    def time_until(self, cost=1):
        if cost > self.capacity:
            raise ValueError("cost exceeds capacity")
        with self.lock:
            self._refill()
            return max(0.0, (cost - self.tokens) / self.rate)
'''),
    code(r'''
# tests (all times are exact binary fractions, so no float-boundary flakiness)
clk = FakeClock(100.0)
tb = TokenBucket(rate=4, capacity=3, clock=clk)
assert [tb.allow() for _ in range(4)] == [True, True, True, False]      # burst of `capacity`, then empty
assert is_close(tb.time_until(), 0.25)
clk.advance(0.25); assert tb.allow() and not tb.allow()                  # one token per 1/rate seconds
clk.advance(10.0)                                                        # refill is capped at capacity
assert [tb.allow() for _ in range(4)] == [True, True, True, False]
clk.advance(0.5)                                                         # 2 tokens
assert not tb.allow(3) and tb.allow(2) and not tb.allow(1)               # rejected request consumes nothing
assert is_close(tb.time_until(3), 0.75) and is_close(tb.time_until(1), 0.25)
clk.advance(0.75); assert tb.time_until(3) == 0.0 and tb.allow(3)
for bad in (tb.allow, tb.time_until):
    try:
        bad(4); raise AssertionError("cost > capacity must raise ValueError")
    except ValueError:
        pass

# long-run rate: over 10 s at 50 requests/s offered, about rate*T + capacity get through
clk = FakeClock(); tb = TokenBucket(rate=8, capacity=4, clock=clk)
accepted = 0
for _ in range(500):
    accepted += tb.allow(); clk.advance(0.02)
assert abs(accepted - (4 + 8 * 10)) <= 1, accepted   # capacity burst + rate * T
# fractional costs
clk = FakeClock(); tb = TokenBucket(rate=1, capacity=1, clock=clk)
assert tb.allow(0.5) and tb.allow(0.5) and not tb.allow(0.5)
print("✅ TokenBucket")
'''),
    ex(r'''
class SlidingWindowLimiter:
    """Sliding-window-log limiter: allow() returns True iff fewer than `limit` requests were ACCEPTED in the
    half-open window (now - window, now]; an accepted request is recorded at time now, a rejected one is not.
    (So a request accepted at time t stops counting at exactly t + window.)
    clock: zero-arg callable returning seconds (non-decreasing)."""
    def __init__(self, limit, window, clock=time.monotonic):
        # TODO
        raise NotImplementedError

    def allow(self):
        # TODO
        raise NotImplementedError
''', r'''
class SlidingWindowLimiter:
    """Sliding-window-log limiter: allow() returns True iff fewer than `limit` requests were ACCEPTED in the
    half-open window (now - window, now]; an accepted request is recorded at time now, a rejected one is not.
    (So a request accepted at time t stops counting at exactly t + window.)
    clock: zero-arg callable returning seconds (non-decreasing)."""
    def __init__(self, limit, window, clock=time.monotonic):
        self.limit, self.window, self.clock = limit, window, clock
        self.log = deque()
        self.lock = threading.Lock()

    def allow(self):
        with self.lock:
            now = self.clock()
            while self.log and self.log[0] <= now - self.window:
                self.log.popleft()
            if len(self.log) < self.limit:
                self.log.append(now)
                return True
            return False
'''),
    code(r'''
# tests: hand-made boundary case + randomized comparison with a brute-force reference
clk = FakeClock()
sw = SlidingWindowLimiter(limit=2, window=1.0, clock=clk)
assert sw.allow() and sw.allow() and not sw.allow()     # t = 0
clk.advance(0.5); assert not sw.allow()                  # t = 0.5: two in (-0.5, 0.5]
clk.advance(0.5); assert sw.allow() and sw.allow()       # t = 1.0: requests at 0 expired exactly now
assert not sw.allow()

def brute_force(times, limit, window):
    accepted, out = [], []
    for t in times:
        ok = sum(1 for a in accepted if t - window < a <= t) < limit
        out.append(ok)
        if ok:
            accepted.append(t)
    return out

rng = random.Random(0)
for trial in range(30):
    limit, window = rng.randint(1, 5), rng.choice([0.5, 1.0, 2.0])
    times = sorted(rng.randrange(0, 64) * 0.125 for _ in range(60))   # exact binary fractions, many ties
    clk = FakeClock(); sw = SlidingWindowLimiter(limit, window, clock=clk)
    got = []
    for t in times:
        clk.t = t; got.append(sw.allow())
    assert got == brute_force(times, limit, window), trial
print("✅ SlidingWindowLimiter")
'''),
    md(r'''
### Per-key limiting

Real APIs limit per user / API key / host (the crawler's "politeness" limit is per host). The simplest version is a
dict of buckets created on demand. In production you also need eviction of idle keys (an idle bucket is full anyway,
so it can be dropped and recreated) and a lock around the dict.
'''),
    ex(r'''
class PerKeyLimiter:
    """Independent token bucket per key: allow(key, cost=1) -> bool behaves exactly like
    TokenBucket(rate, capacity, clock).allow(cost) for that key alone (each new key starts with a full bucket).
    Safe to call from several threads."""
    def __init__(self, rate, capacity, clock=time.monotonic):
        # TODO
        raise NotImplementedError

    def allow(self, key, cost=1):
        # TODO
        raise NotImplementedError
''', r'''
class PerKeyLimiter:
    """Independent token bucket per key: allow(key, cost=1) -> bool behaves exactly like
    TokenBucket(rate, capacity, clock).allow(cost) for that key alone (each new key starts with a full bucket).
    Safe to call from several threads."""
    def __init__(self, rate, capacity, clock=time.monotonic):
        self.rate, self.capacity, self.clock = rate, capacity, clock
        self.buckets = {}
        self.lock = threading.Lock()

    def allow(self, key, cost=1):
        with self.lock:
            bucket = self.buckets.get(key)
            if bucket is None:
                bucket = self.buckets[key] = TokenBucket(self.rate, self.capacity, self.clock)
        return bucket.allow(cost)
'''),
    code(r'''
# tests: compare against one reference bucket per key on a random interleaving
clk = FakeClock()
pk = PerKeyLimiter(rate=2, capacity=2, clock=clk)
refs = {}
rng = random.Random(5)
for step in range(300):
    clk.advance(rng.choice([0.0, 0.125, 0.25]))
    key = rng.choice("abc")
    ref = refs.setdefault(key, TokenBucket(2, 2, clk))
    assert pk.allow(key) == ref.allow(), step
clk = FakeClock(); pk = PerKeyLimiter(1, 1, clk)
assert pk.allow("x") and not pk.allow("x") and pk.allow("y")      # keys are independent
print("✅ PerKeyLimiter")
'''),

    # ------------------------------------------------------------------ 5. dynamic batching
    md(r'''
## 5. Dynamic request batching for model inference

A GPU forward pass on a batch of 32 costs little more than on a batch of 1, so inference servers **batch
requests dynamically**: callers submit one input each and get a `Future`; a single worker thread collects
requests until it has `max_batch_size` of them **or** `max_wait` seconds have passed since it took the first one,
runs the model once, and resolves each future with *its own* output.

```
client threads ── submit(x) ──▶ Queue ──▶ batching thread: take 1, then up to B-1 more until deadline
      ▲                                              │ model_fn([x1..xk]) -> [y1..yk]
      └──────── future_i.set_result(y_i) ◀───────────┘
```

**Why batching pays.** Let one model call on a batch of size $k$ take $t(k) = \alpha + \beta k$, where the fixed
overhead $\alpha$ (kernel launches, weight reads from memory) dominates for small $k$ on a GPU. Throughput is
$k / t(k)$, which grows with $k$ until $\beta k$ dominates. With $\alpha = 10$ ms and $\beta = 0.5$ ms: batch 1 serves
95 req/s, batch 16 serves 889 req/s.

**Why `max_wait` bounds the latency.** Define the batching rule exactly: the worker blocks until it takes a first
request at time $t_0$; it then takes more requests until it has $B$ = `max_batch_size` or the clock reaches
$t_0 + w$ ($w$ = `max_wait`); then it calls the model. Consider a request $q$ that arrives when the worker is idle:
1. It is either the first request of the next batch ($t_0$ = its arrival) or arrives during collection (after $t_0$).
2. In both cases the batch closes no later than $t_0 + w \le \text{arrival} + w$.
3. The model call finishes at most $t(B)$ later. So its latency is at most $w + t(B)$.
If the worker is busy with a previous batch when $q$ arrives, add that batch's remaining compute time. At sustained
overload the queue grows without bound, which is why production batchers also bound the queue (see the Q&A).
The deadline must be measured from $t_0$: restarting the wait after every new arrival lets a steady trickle stretch one
batch to $B \cdot w$.

**Why routing is correct.** The worker keeps each input paired with its own future, `(x_i, f_i)`, and the model contract
is "output $i$ corresponds to input $i$". Resolving $f_i$ with $y_i$ is then correct no matter how requests were
grouped or interleaved, and `set_result` happens-before the client's `result()` returns.

Trade-off: larger $w$ → larger batches at low load → higher throughput but higher latency for a lone request.

⚠️ **Common pitfalls**
- Resolving futures in the wrong order (e.g. iterating a set, or a model that reorders): keep `(x, future)` pairs together.
- Measuring the deadline from "now" on every `get` instead of from the first request of the batch (the wait can stretch to `B · max_wait`).
- If `model_fn` raises, every future of the batch must get the exception; otherwise clients hang forever.
- Race between `close()` and `submit()`: check the closed flag and enqueue under the same lock, so no request is enqueued after the stop sentinel.

**Interviewer:** "Batch incoming inference requests." → **Follow-up 1**: "Cap the latency." (`max_wait`) → **Follow-up 2**: "Inputs have different lengths." (bucket by length or pad and pass a mask; cap batch by total tokens instead of count) → **Follow-up 3**: "Shut down without dropping requests." (sentinel after the last request, drain, then join).
'''),
    ex(r'''
class DynamicBatcher:
    """Groups single requests into batches for model_fn.
    model_fn(list_of_inputs) -> list_of_outputs (same length, same order).
    submit(x) -> concurrent.futures.Future that resolves to the output for x.
    A single background worker thread forms batches: it waits for a first request, then keeps collecting until
    it has max_batch_size requests or max_wait seconds have passed since it took that first request; then it
    calls model_fn once. If model_fn raises, every future in that batch receives the exception.
    close(): stop accepting requests (later submit raises RuntimeError), finish all requests already submitted,
    and join the worker thread. Also usable as a context manager (close on exit).
    """
    def __init__(self, model_fn, max_batch_size=8, max_wait=0.01):
        # TODO
        raise NotImplementedError

    def submit(self, x):
        # TODO
        raise NotImplementedError

    def close(self):
        # TODO
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
''', r'''
class DynamicBatcher:
    """Groups single requests into batches for model_fn.
    model_fn(list_of_inputs) -> list_of_outputs (same length, same order).
    submit(x) -> concurrent.futures.Future that resolves to the output for x.
    A single background worker thread forms batches: it waits for a first request, then keeps collecting until
    it has max_batch_size requests or max_wait seconds have passed since it took that first request; then it
    calls model_fn once. If model_fn raises, every future in that batch receives the exception.
    close(): stop accepting requests (later submit raises RuntimeError), finish all requests already submitted,
    and join the worker thread. Also usable as a context manager (close on exit).
    """
    _STOP = object()

    def __init__(self, model_fn, max_batch_size=8, max_wait=0.01):
        self.model_fn, self.max_batch_size, self.max_wait = model_fn, max_batch_size, max_wait
        self.q = queue.Queue()
        self.lock = threading.Lock()
        self.closed = False
        self.worker = threading.Thread(target=self._loop, daemon=True)
        self.worker.start()

    def submit(self, x):
        fut = cf.Future()
        with self.lock:                      # closed-check and put are atomic w.r.t. close()
            if self.closed:
                raise RuntimeError("batcher is closed")
            self.q.put((x, fut))
        return fut

    def _run(self, batch):
        xs = [x for x, _ in batch]
        try:
            ys = self.model_fn(xs)
            if len(ys) != len(xs):
                raise RuntimeError(f"model_fn returned {len(ys)} outputs for {len(xs)} inputs")
        except Exception as e:
            for _, fut in batch:
                fut.set_exception(e)
            return
        for (_, fut), y in zip(batch, ys):
            fut.set_result(y)

    def _loop(self):
        stopping = False
        while not stopping:
            item = self.q.get()
            if item is self._STOP:
                return
            batch = [item]
            deadline = time.monotonic() + self.max_wait
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = self.q.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is self._STOP:
                    stopping = True
                    break
                batch.append(item)
            self._run(batch)

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.q.put(self._STOP)
        self.worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
'''),
    code(r'''
# tests
class RecordingModel:
    """Squares its inputs; records batch sizes; slightly slow so requests pile up."""
    def __init__(self, delay=0.005):
        self.sizes, self.delay, self.lock = [], delay, threading.Lock()
    def __call__(self, xs):
        with self.lock:
            self.sizes.append(len(xs))
        time.sleep(self.delay)
        return [x * x for x in xs]

# 1) many concurrent clients: each future gets its own result; caps respected; batching actually happens
model = RecordingModel()
inputs = list(range(-40, 40)); random.Random(0).shuffle(inputs)
futures = {}
def client(chunk):
    for x in chunk:
        futures[x] = batcher.submit(x)
batcher = DynamicBatcher(model, max_batch_size=6, max_wait=0.05)
ts = [threading.Thread(target=client, args=(inputs[i::8],)) for i in range(8)]
for t in ts: t.start()
for t in ts: t.join()
for x, fut in futures.items():
    assert fut.result(timeout=5) == x * x, x
batcher.close()
assert sum(model.sizes) == len(inputs), "every request must be processed exactly once"
assert max(model.sizes) <= 6, model.sizes
assert max(model.sizes) > 1, f"no batching happened: {model.sizes}"

# 2) a lone request is served after about max_wait, not stuck waiting for a full batch
model = RecordingModel(0.0)
with DynamicBatcher(model, max_batch_size=64, max_wait=0.05) as b:
    t0 = time.perf_counter(); assert b.submit(3).result(timeout=2) == 9; dt = time.perf_counter() - t0
assert dt < 1.0, dt

# 3) results are routed by request, whatever the batch composition: tag outputs with the input
with DynamicBatcher(lambda xs: [("out", x) for x in xs], max_batch_size=4, max_wait=0.02) as b:
    fs = [(x, b.submit(x)) for x in random.Random(1).sample(range(1000), 50)]
    assert all(f.result(timeout=5) == ("out", x) for x, f in fs)

# 4) model errors reach every future of the failing batch; other batches are unaffected
def picky(xs):
    if any(x < 0 for x in xs):
        raise ValueError("negative input")
    return [x + 1 for x in xs]
with DynamicBatcher(picky, max_batch_size=1, max_wait=0.0) as b:
    good, bad = b.submit(1), b.submit(-1)
    assert good.result(timeout=5) == 2
    try:
        bad.result(timeout=5); raise AssertionError("exception not propagated")
    except ValueError:
        pass

# 5) close(): drains pending requests, then refuses new ones
model = RecordingModel(0.01)
b = DynamicBatcher(model, max_batch_size=3, max_wait=0.01)
fs = [b.submit(i) for i in range(10)]
assert run_with_deadline(b.close, 10), "close() hung"
assert all(f.done() for f in fs) and [f.result() for f in fs] == [i * i for i in range(10)]
try:
    b.submit(1); raise AssertionError("submit after close must raise RuntimeError")
except RuntimeError:
    pass
print(f"✅ DynamicBatcher")
'''),
    md(r'''
> 🗣️ **How to say it in the interview**: "Each request carries its own future, and I keep the input and the future paired through the whole batch, so routing is correct no matter how requests are grouped. The worker blocks for the first request and then waits at most `max_wait` measured from that first request, which bounds the extra latency; a sentinel on close lets it drain everything that was already accepted."
'''),

    # ------------------------------------------------------------------ 6. LRU, deadlock, timeouts
    md(r'''
## 6. Thread-safe LRU, deadlock avoidance, timeouts

**Thread-safe LRU.** An LRU cache of capacity $K$ keeps the $K$ most recently *used* keys (a `get` hit or a `put`
counts as a use). An `OrderedDict` (hash map + doubly linked list) gives $O(1)$ lookup, `move_to_end` and
`popitem(last=False)`, so both operations are $O(1)$. Correctness under concurrency: each operation is a multi-step
read-modify-write of the map *and* the recency list (even a `get` mutates the list!), so each must run as one critical
section; holding one lock for the whole operation makes the operations **linearizable**: every concurrent history
behaves as if the operations ran one at a time in some order consistent with real time. One coarse lock is the right
first answer; sharding ($N$ independent LRUs selected by `hash(key) % N`) is the scaling follow-up, at the price of
approximate global recency. Even read-only helpers like `__len__` must take the lock: inside `put` the size is briefly
`capacity + 1` (insert, then evict), and an unlocked reader can observe that intermediate state.

**Deadlock.** A set of threads is deadlocked if each waits for a lock held by another thread in the set. It requires four
conditions together (Coffman): (1) mutual exclusion, (2) hold-and-wait (holding one lock while waiting for another),
(3) no pre-emption (a lock cannot be taken away), (4) **circular wait**. Model it as a *wait-for graph*: an edge
$T_i \to T_j$ if $T_i$ waits for a lock that $T_j$ holds; deadlock ⇔ a cycle.

**Lock ordering prevents it.** Fix a total order on locks (e.g. by account id) and always acquire in increasing order.
*Proof:* suppose there were a cycle $T_1 \to T_2 \to \dots \to T_k \to T_1$. Let $\ell_i$ be the lock $T_i$ waits for; it is
held by $T_{i+1}$. $T_{i+1}$ holds $\ell_i$ and waits for $\ell_{i+1}$, so by the ordering rule $\ell_i < \ell_{i+1}$. Around
the cycle this gives $\ell_1 < \ell_2 < \dots < \ell_k < \ell_1$, a contradiction. ∎
Alternatives: `acquire(timeout=...)` and back off (breaks hold-and-wait, but can livelock without random backoff), or one
coarser lock (no second lock, no cycle).

**Timeouts.** Every blocking call in a service needs one: `Future.result(timeout)`, `Queue.get(timeout)`,
`Lock.acquire(timeout)`, `Thread.join(timeout)`. Python cannot kill a thread, so a timed-out call keeps running in
the background; for true cancellation use a process, or cooperative cancellation (a flag or `Event` the work checks).

⚠️ **Common pitfalls**
- `with ThreadPoolExecutor() as pool: pool.submit(slow).result(timeout=1)`: the `TimeoutError` fires, but leaving the `with` block calls `shutdown(wait=True)` and waits for `slow` anyway.
- In Python 3.10, `concurrent.futures.TimeoutError` is **not** the built-in `TimeoutError` (they were unified in 3.11).
- Holding a lock while calling user code (callbacks, `model_fn`): it can call back into your object and self-deadlock, or simply serialise everything.
'''),
    ex(r'''
class ThreadSafeLRU:
    """LRU cache safe for concurrent use.
    get(key, default=None): value if present (and mark key as most recently used), else default.
    put(key, value): insert/update and mark most recently used; if size exceeds capacity, evict the
                     least recently used key. len(cache): number of keys."""
    def __init__(self, capacity):
        # TODO
        raise NotImplementedError

    def get(self, key, default=None):
        # TODO
        raise NotImplementedError

    def put(self, key, value):
        # TODO
        raise NotImplementedError

    def __len__(self):
        # TODO
        raise NotImplementedError
''', r'''
class ThreadSafeLRU:
    """LRU cache safe for concurrent use.
    get(key, default=None): value if present (and mark key as most recently used), else default.
    put(key, value): insert/update and mark most recently used; if size exceeds capacity, evict the
                     least recently used key. len(cache): number of keys."""
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key, default=None):
        with self.lock:
            if key not in self.data:
                return default
            self.data.move_to_end(key)
            return self.data[key]

    def put(self, key, value):
        with self.lock:
            self.data[key] = value
            self.data.move_to_end(key)
            if len(self.data) > self.capacity:
                self.data.popitem(last=False)

    def __len__(self):
        with self.lock:
            return len(self.data)
'''),
    code(r'''
# tests: (1) single-threaded semantics vs a simple reference, (2) concurrent hammering keeps invariants
class RefLRU:
    def __init__(self, cap): self.cap, self.keys, self.d = cap, [], {}
    def get(self, k, default=None):
        if k not in self.d: return default
        self.keys.remove(k); self.keys.append(k); return self.d[k]
    def put(self, k, v):
        if k in self.d: self.keys.remove(k)
        self.keys.append(k); self.d[k] = v
        if len(self.keys) > self.cap: del self.d[self.keys.pop(0)]

rng = random.Random(0)
for cap in [1, 2, 5]:
    a, r = ThreadSafeLRU(cap), RefLRU(cap)
    for step in range(400):
        k = rng.randrange(8)
        if rng.random() < 0.5:
            v = rng.randrange(100); a.put(k, v); r.put(k, v)
        else:
            assert a.get(k, "miss") == r.get(k, "miss"), (cap, step)
        assert len(a) == len(r.keys)

cache = ThreadSafeLRU(16)
errors = []
def hammer_lru(seed):
    rng = random.Random(seed)
    try:
        for _ in range(4000):
            k = rng.randrange(40)
            if rng.random() < 0.5:
                cache.put(k, k * 10)
            else:
                v = cache.get(k)
                assert v is None or v == k * 10, (k, v)
            assert len(cache) <= 16
    except Exception as e:
        errors.append(e)
old = sys.getswitchinterval(); sys.setswitchinterval(1e-5)
try:
    ts = [threading.Thread(target=hammer_lru, args=(s,)) for s in range(8)]
    for t in ts: t.start()
    for t in ts: t.join()
finally:
    sys.setswitchinterval(old)
assert not errors, errors[:1]
assert len(cache) == 16
print("✅ ThreadSafeLRU")
'''),
    md(r'''
### Deadlock avoidance by lock ordering

Bank transfers are the textbook case: `transfer(a, b)` and `transfer(b, a)` running concurrently, each locking
"source then destination", deadlock as soon as each grabs its first lock. Fix: lock the two accounts in a **fixed
global order** (by `account.id`), regardless of transfer direction.

> 🗣️ **How to say it in the interview**: "A deadlock needs a cycle in the wait-for graph. If every thread acquires locks in the same global order, here by account id, a cycle is impossible, because a thread only ever waits for a lock that is larger than every lock it holds."
'''),
    code(r'''
class Account:
    def __init__(self, id, balance):
        self.id, self.balance, self.lock = id, balance, threading.Lock()
'''),
    ex(r'''
def transfer(src, dst, amount):
    """Atomically move `amount` from Account src to Account dst, holding both accounts' locks.
    Returns True if src.balance >= amount (transfer done), else False (nothing changes).
    Must never deadlock, even when transfers in opposite directions run concurrently.
    src is dst -> raise ValueError."""
    # TODO
    raise NotImplementedError
''', r'''
def transfer(src, dst, amount):
    """Atomically move `amount` from Account src to Account dst, holding both accounts' locks.
    Returns True if src.balance >= amount (transfer done), else False (nothing changes).
    Must never deadlock, even when transfers in opposite directions run concurrently.
    src is dst -> raise ValueError."""
    if src is dst:
        raise ValueError("cannot transfer to the same account")
    first, second = sorted((src, dst), key=lambda a: a.id)   # global lock order
    with first.lock:
        with second.lock:
            if src.balance < amount:
                return False
            src.balance -= amount
            dst.balance += amount
            return True
'''),
    code(r'''
# tests: opposite-direction transfers under frequent thread switches must finish (deadline) and conserve money
a, b, c = Account(1, 1000), Account(2, 1000), Account(3, 1000)
assert transfer(a, b, 300) and (a.balance, b.balance) == (700, 1300)
assert not transfer(a, b, 701) and (a.balance, b.balance) == (700, 1300)
try:
    transfer(a, a, 1); raise AssertionError("src is dst must raise ValueError")
except ValueError:
    pass

def stress():
    accts = [Account(i, 500) for i in range(3)]
    def worker(seed):
        rng = random.Random(seed)
        for _ in range(3000):
            i, j = rng.sample(range(3), 2)
            transfer(accts[i], accts[j], rng.randint(1, 50))
    ts = [threading.Thread(target=worker, args=(s,), daemon=True) for s in range(6)]
    for t in ts: t.start()
    for t in ts: t.join()
    assert sum(x.balance for x in accts) == 1500 and all(x.balance >= 0 for x in accts)

old = sys.getswitchinterval(); sys.setswitchinterval(1e-5)
try:
    finished = run_with_deadline(stress, 20)
finally:
    sys.setswitchinterval(old)
assert finished, "transfers did not finish: deadlock?"
print("✅ transfer")
'''),
    ex(r'''
def call_with_timeout(fn, timeout, *args, **kwargs):
    """Run fn(*args, **kwargs) and return its result, or raise the BUILT-IN TimeoutError if it has not
    finished within `timeout` seconds. Must return/raise within about `timeout` seconds even if fn keeps
    running (fn cannot be killed; it may continue in the background). Exceptions raised by fn propagate."""
    # TODO
    raise NotImplementedError
''', r'''
def call_with_timeout(fn, timeout, *args, **kwargs):
    """Run fn(*args, **kwargs) and return its result, or raise the BUILT-IN TimeoutError if it has not
    finished within `timeout` seconds. Must return/raise within about `timeout` seconds even if fn keeps
    running (fn cannot be killed; it may continue in the background). Exceptions raised by fn propagate."""
    fut = cf.Future()

    def runner():
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as e:
            fut.set_exception(e)

    threading.Thread(target=runner, daemon=True).start()   # daemon: never blocks interpreter exit
    try:
        return fut.result(timeout=timeout)
    except cf.TimeoutError:
        raise TimeoutError(f"call did not finish within {timeout} s") from None
'''),
    code(r'''
# tests
assert call_with_timeout(lambda x, y=1: x + y, 1.0, 2, y=5) == 7
t0 = time.perf_counter()
try:
    call_with_timeout(time.sleep, 0.1, 1.5); raise AssertionError("expected TimeoutError")
except TimeoutError:
    pass
dt = time.perf_counter() - t0
assert dt < 1.0, f"returned after {dt:.2f}s: the caller waited for the slow function"
try:
    call_with_timeout(lambda: 1 / 0, 1.0); raise AssertionError("exception not propagated")
except ZeroDivisionError:
    pass
print(f"✅ call_with_timeout (timed out after {dt*1e3:.0f} ms)")
'''),

    # ------------------------------------------------------------------ Q&A
    md(r'''
> 🗣️ **How to say it in the interview** (testing concurrent code): "I never assert on timing directly except with a large margin. Instead I inject the clock, the sleep and the RNG, and I instrument the fake dependency so the test can check the real invariants: each URL fetched once, never more than N in flight, every future resolved with its own result."

## Interview follow-up Q&A

**Q1. Threads, processes or asyncio for: (a) downloading 10k URLs, (b) tokenizing 10 GB of text in pure Python, (c) running a PyTorch model on CPU?**
<details><summary>Answer</summary>

(a) I/O-bound: asyncio (cheap tasks, thousands in flight) or a thread pool of a few dozen threads. (b) CPU-bound pure Python: a process pool (or a tokenizer implemented in Rust/C that releases the GIL), with chunks large enough to amortise pickling. (c) PyTorch ops release the GIL and use intra-op threads already (`torch.set_num_threads`); extra Python threads mostly add contention, so use batching first, and multiple processes only for independent model replicas.
</details>

**Q2. If the GIL exists, why do we still need locks?**
<details><summary>Answer</summary>

The GIL makes individual bytecodes (and some C-level operations like `list.append`) atomic, not your multi-step invariants. `x += 1` is load, add, store; a thread switch between them loses an update. "Check then act" sequences (`if k not in seen: seen.add(k)`) are the same. Also, free-threaded CPython builds (no GIL) exist now, so code that relies on the GIL accidentally will break.
</details>

**Q3. How does your crawler know it is finished?**
<details><summary>Answer</summary>

It is done when there is no pending URL **and** no fetch in flight, because an in-flight fetch may still discover new URLs. In the coordinator design that is `while pending or inflight`. In the queue design it is `queue.join()`, which returns when every `put` has a matching `task_done()`, and workers call `task_done()` only after enqueueing the page's children. Checking only `queue.empty()` is the classic bug.
</details>

**Q4. Why exponential backoff with jitter rather than a fixed retry delay?**
<details><summary>Answer</summary>

Exponential growth reduces load on a struggling server geometrically; a fixed delay keeps hammering it. Without jitter, all clients that failed at the same moment retry at the same moments again (a thundering herd that re-creates the overload); full jitter spreads retries uniformly. Cap the delay and the number of attempts, honour `Retry-After` headers, and only retry idempotent requests (or use idempotency keys).
</details>

**Q5. Token bucket vs leaky bucket vs fixed window vs sliding window?**
<details><summary>Answer</summary>

Token bucket: allows bursts up to capacity, average rate $r$, O(1) state. Leaky bucket (as a queue): smooths output to a constant rate, adds queueing delay. Fixed window counter: O(1) but allows 2x the limit across a window boundary. Sliding-window log: exact, O(limit) memory per key. Sliding-window counter: weighted mix of the current and previous fixed windows, O(1) and approximately exact. For a distributed limiter, keep the state in a shared store with atomic scripts, or give each node a share of the rate.
</details>

**Q6. How do you choose `max_batch_size` and `max_wait` for a dynamic batcher?**
<details><summary>Answer</summary>

`max_batch_size` from the memory budget and the point where throughput stops improving (measure throughput vs batch size). `max_wait` from the latency SLO: p99 latency is roughly queueing + `max_wait` + one forward pass, so `max_wait` must fit in the SLO minus the batch's compute time. At high load batches fill before the deadline anyway, so `max_wait` mostly affects low-load latency. For LLMs, continuous (iteration-level) batching replaces request-level batching, since sequences finish at different steps.
</details>

**Q7. How would you add backpressure to the dynamic batcher?**
<details><summary>Answer</summary>

Bound the request queue (`queue.Queue(maxsize)`) and either block in `submit` (with a timeout) or fail fast with a "server busy" error (HTTP 429/503) so clients back off. Unbounded queues turn overload into unbounded latency and memory: every request eventually times out while still consuming compute. Also drop requests whose caller has already given up (cancelled futures) before running them.
</details>

**Q8. What are the ways to prevent deadlocks, and how do you debug one?**
<details><summary>Answer</summary>

Prevention: a global lock order; acquire with a timeout and back off; hold at most one lock at a time (finer-grained design, or copy data out and release); never call unknown code while holding a lock; prefer message passing (queues) over shared state. Debugging: dump all thread stacks (`faulthandler.dump_traceback_later`, `py-spy dump`), look for threads blocked in `acquire`, and build the wait-for graph. `RLock` only solves re-entrance by the same thread, not cross-thread cycles.
</details>

**Q9. How do you test concurrent code without flaky tests?**
<details><summary>Answer</summary>

Inject time (fake clock), sleep and randomness; instrument fakes to record invariants (max in-flight, call counts) and assert those rather than timings; add join deadlines so a deadlock fails instead of hanging; increase interleavings with `sys.setswitchinterval` and many repetitions; for logic-heavy cases, use a deterministic scheduler that explores interleavings. Wall-clock speedup assertions only with large margins (e.g. "at least 1.5x" when 5x is expected).
</details>

**Q10. In the asyncio crawler, what happens if one `afetch` hangs forever?**
<details><summary>Answer</summary>

It holds a semaphore slot forever and `gather` never returns. Wrap each fetch in `asyncio.wait_for(afetch(url), timeout)` (or `asyncio.timeout` in 3.11+), treat a timeout as a transient failure for the retry logic, and put an overall deadline on the crawl. Unlike threads, asyncio tasks can actually be cancelled: the `CancelledError` is raised at the next `await`.
</details>
'''),
]
