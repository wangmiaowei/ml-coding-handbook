from build import md, code, ex

CELLS = [
    md(r'''
# 25 · Practical Coding I: Stateful Systems with Progressive Specs

Many research labs and ML teams run a **practical coding round** that looks nothing like a puzzle: you get a small system (an in-memory database, a bank, a cache) and a spec with **3–4 levels**. Each level adds requirements to the same code, usually revealed only after the previous level's tests pass, and the whole thing takes about 60 minutes. Nothing is algorithmically hard. What is graded is whether your code is **correct on every documented edge case**, whether it is **easy to extend** when the next level arrives, and whether you **test as you go**.

| § | System | Levels | Key points tested |
|---|---|---|---|
| 0 | How to work | | small classes, explicit invariants, test each level before moving on |
| 1 | In-memory database | L1 set/get/delete → L2 scans → L3 TTL with timestamps → L4 point-in-time reads + backup/restore | precise semantics, sorted output, half-open TTL intervals, history + bisect |
| 2 | Transactions | begin/commit/rollback with nesting → O(1) `count` | overlay stack vs undo log, tombstones |
| 3 | Caches | LRU (OrderedDict) → LRU (doubly-linked list) → TTL with injected clock → LFU | O(1) invariants, capacity 0, lazy expiry |
| 4 | Bank system | accounts/transfers → top spenders → scheduled payments → merge → balance history | tie-breaking, event processing order, history |
| 5 | Testing under time pressure | differential testing against a slow reference model | finding a minimal failing sequence |

**Learning goals**
- Turn an informal spec into **precise semantics** (what is returned, when, on which edge case) and write them in the docstring before coding.
- Choose a representation that makes every operation's **invariant** obvious, and state the complexity of each operation.
- Extend a working level without breaking it: re-run the previous level's tests after every change.
- Narrate design decisions in English while you code (🗣️ blocks).

**Estimated time**: 4–5 hours (17 exercises). For realistic practice, time yourself: one system (all levels) in 60 minutes.

**How the tests work.** Each level is a separate class (`DBLevel1`, `DBLevel2`, ...). You may subclass the previous level or copy and edit it, and any internal design is fine: the tests call **only the public methods documented in the docstrings**, with explicit integer timestamps or an injected fake clock, so they are deterministic and never depend on your private attributes.
'''),
    code(r'''
import bisect
import heapq
import itertools
from collections import OrderedDict, defaultdict, Counter

import numpy as np

print("numpy", np.__version__)


def raises(fn, *args, exc=ValueError, **kwargs):
    """True if fn(*args, **kwargs) raises exc (used by the tests)."""
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


def yes(x):
    """x is a documented boolean True (None or other truthy values are rejected)."""
    return x == True and x is not None  # noqa: E712


def no(x):
    """x is a documented boolean False (None is rejected)."""
    return x == False and x is not None  # noqa: E712


def pairs(x):
    """Normalise a list of (field, value) pairs (tuples or lists) for comparison."""
    return [tuple(p) for p in x]


class FakeClock:
    """Injected clock for time-dependent code: clock() returns the current time."""
    def __init__(self, t=0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt
'''),

    # ------------------------------------------------------------------ 0. HOW TO WORK
    md(r'''
## 0 · How to work in a progressive-spec round

A progressive round rewards a specific working style. The steps below take about two minutes per level and save far more than that.

1. **Restate the semantics as a docstring before coding.** For every method: arguments, return value (including the "not found" value), and each edge case. Ask about anything ambiguous (what does `delete` return for a missing key? is a TTL interval closed or half-open?). Writing it down catches misreadings before they become code.
2. **Choose the representation from the operations.** List the operations and their required cost, then pick the data structure that makes each one simple. Example: "get by key" → dict; "sorted scan" → sort on demand ($O(F\log F)$) or keep a sorted structure; "value at time $t$" → per-key history + binary search.
3. **Write the invariant down** as a comment next to the data structure, e.g. *"`self._data[key]` is never an empty dict"* or *"the linked list contains exactly the keys of the dict, most recent at the head"*. Every method must preserve it; most bugs are a method that forgets to.
4. **Keep classes small and private helpers explicit**: one place that decides whether a value is alive, one place that processes due events. When Level 3 adds TTL, you change one helper instead of five methods.
5. **Test each level before moving on**: run the given examples, then 3–5 edge cases of your own (empty, missing, boundary timestamp, capacity 0). When the next level arrives, **re-run the previous level's tests**: regressions are the most common way to lose points.
6. **Narrate**: say which invariant you rely on and what the complexity is. Interviewers grade communication too.

🗣️ **How to say it in the interview**
> "Before I write code I'll pin down the semantics in the docstring: what each method returns when the key is missing, and whether a TTL interval includes its end point. I'll keep the state in one dict of dicts with the invariant that no record is ever empty, so scans and deletes don't have to special-case it. After each level I'll run the earlier tests again, so I know the extension didn't break anything."
'''),

    # ------------------------------------------------------------------ 1. DATABASE
    md(r'''
## 1 · In-memory database

**Interviewer:** *"Implement a simple in-memory database of records. Each record is identified by a key and has fields with string values."*
→ **Level 2:** *"Add scans of a record, sorted by field, and scans by field prefix."*
→ **Level 3:** *"Every operation now carries a timestamp, and `set` can take a TTL."*
→ **Level 4:** *"Support reads of the past (`get_at`) and backup/restore."*

### Level 1: semantics and invariants
State: a map **key → (field → value)**. Values are strings (the empty string `""` is a valid value; `None` means "absent").

| method | effect | returns |
|---|---|---|
| `set(key, field, value)` | insert or overwrite the field | `None` |
| `get(key, field)` | — | the value, or `None` if the record or field does not exist |
| `delete(key, field)` | remove the field if it exists | `True` if it existed, else `False` |
| `compare_and_set(key, field, expected, new_value)` | if the field exists **and** its value equals `expected`, set it to `new_value` | `True` if the write happened, else `False` |

**Invariant (I1):** a record exists iff it has at least one field; i.e. deleting the last field removes the record. With a dict of dicts this means: `data[key]` is never an empty dict. Every method is $O(1)$ expected (hash lookups).

🗣️ **How to say it in the interview**
> "I'll store a dict from key to a dict of fields. The one invariant I'll maintain is that a record never maps to an empty dict, so 'record exists' and 'record has fields' mean the same thing, and Level 2's scans can't return a ghost record. Every Level 1 operation is a couple of hash lookups, so O(1) expected."
'''),
    ex(r'''
class DBLevel1:
    """In-memory database, Level 1. Records: key -> {field: value}; keys, fields, values are str.

    set(key, field, value) -> None
        Insert or overwrite `field` of record `key` (creating the record if needed).
    get(key, field) -> str | None
        The value, or None if the record or the field does not exist.
    delete(key, field) -> bool
        Remove the field; True if it existed, False otherwise. A record whose last field
        is deleted no longer exists.
    compare_and_set(key, field, expected, new_value) -> bool
        If the field exists and its current value == expected, set it to new_value and
        return True; otherwise change nothing and return False.
    """

    def __init__(self):
        # TODO
        pass

    def set(self, key, field, value):
        raise NotImplementedError

    def get(self, key, field):
        raise NotImplementedError

    def delete(self, key, field):
        raise NotImplementedError

    def compare_and_set(self, key, field, expected, new_value):
        raise NotImplementedError
''', r'''
class DBLevel1:
    """In-memory database, Level 1 (see stub docstring)."""

    def __init__(self):
        self._data = {}          # key -> {field: value}; invariant: no empty inner dict

    def set(self, key, field, value):
        self._data.setdefault(key, {})[field] = value

    def get(self, key, field):
        return self._data.get(key, {}).get(field)

    def delete(self, key, field):
        record = self._data.get(key)
        if record is None or field not in record:
            return False
        del record[field]
        if not record:
            del self._data[key]
        return True

    def compare_and_set(self, key, field, expected, new_value):
        record = self._data.get(key)
        if record is None or field not in record or record[field] != expected:
            return False
        record[field] = new_value
        return True
'''),
    code(r'''
# tests (a function, so later levels can re-run them)
def check_db_level1(cls):
    db = cls()
    assert db.get("u1", "name") is None
    assert db.set("u1", "name", "ada") is None
    db.set("u1", "age", "36")
    assert db.get("u1", "name") == "ada" and db.get("u1", "age") == "36"
    db.set("u1", "name", "grace")                                   # overwrite
    assert db.get("u1", "name") == "grace"
    assert db.get("u2", "name") is None and db.get("u1", "email") is None
    assert yes(db.delete("u1", "name")) and no(db.delete("u1", "name"))
    assert db.get("u1", "name") is None and db.get("u1", "age") == "36"
    assert no(db.delete("nobody", "x"))
    assert no(db.compare_and_set("u1", "age", "35", "37")) and db.get("u1", "age") == "36"
    assert yes(db.compare_and_set("u1", "age", "36", "37")) and db.get("u1", "age") == "37"
    assert no(db.compare_and_set("u1", "missing", "x", "y")) and db.get("u1", "missing") is None
    assert no(db.compare_and_set("ghost", "f", "x", "y")) and db.get("ghost", "f") is None
    db.set("u2", "note", "")                                        # "" is a real value
    assert db.get("u2", "note") == "" and yes(db.delete("u2", "note"))
    assert cls().get("u1", "age") is None                           # no state shared between instances

check_db_level1(DBLevel1)
print("✅ DBLevel1")
'''),
    md(r'''
### Level 2: scans
| method | returns |
|---|---|
| `scan(key)` | list of `(field, value)` pairs of the record, sorted by field (lexicographic string order); `[]` if no record |
| `scan_by_prefix(key, prefix)` | the same, restricted to fields that start with `prefix` (`""` matches every field) |

Lexicographic means `"a10" < "a2"` (string comparison, not numeric). Complexity with sort-on-demand: $O(F\log F)$ for a record with $F$ fields, $O(1)$ for the Level 1 operations. A sorted container would make scans $O(F)$ but every `set` $O(\log F)$ or $O(F)$; with scans rarer than writes, sorting on demand is the simpler and usually better choice. Say this trade-off out loud.

⚠️ Return a **new list**, not a view of internal state; callers may mutate it.
'''),
    ex(r'''
class DBLevel2(DBLevel1):
    """Level 2 = Level 1 plus (subclass DBLevel1 or copy it; Level 1 tests must still pass):

    scan(key) -> list[tuple[str, str]]
        All (field, value) pairs of the record sorted by field (Python string order);
        [] if the record does not exist.
    scan_by_prefix(key, prefix) -> list[tuple[str, str]]
        Same, but only fields with field.startswith(prefix).
    """

    def scan(self, key):
        raise NotImplementedError

    def scan_by_prefix(self, key, prefix):
        raise NotImplementedError
''', r'''
class DBLevel2(DBLevel1):
    """Level 2: sorted scans (see stub docstring)."""

    def scan(self, key):
        return sorted(self._data.get(key, {}).items())

    def scan_by_prefix(self, key, prefix):
        return [(f, v) for f, v in self.scan(key) if f.startswith(prefix)]
'''),
    code(r'''
# tests
def check_db_level2(cls):
    check_db_level1(cls)                                            # regression: Level 1 still works
    db = cls()
    assert pairs(db.scan("A")) == [] and pairs(db.scan_by_prefix("A", "a")) == []
    for f, v in [("b", "2"), ("a10", "x"), ("a2", "y"), ("c", "3"), ("a", "1")]:
        db.set("A", f, v)
    db.set("B", "a", "other")
    assert pairs(db.scan("A")) == [("a", "1"), ("a10", "x"), ("a2", "y"), ("b", "2"), ("c", "3")]
    assert pairs(db.scan_by_prefix("A", "a")) == [("a", "1"), ("a10", "x"), ("a2", "y")]
    assert pairs(db.scan_by_prefix("A", "a1")) == [("a10", "x")]
    assert pairs(db.scan_by_prefix("A", "")) == pairs(db.scan("A"))
    assert pairs(db.scan_by_prefix("A", "z")) == []
    out = db.scan("A"); out.clear()                                 # caller mutates the result ...
    assert len(db.scan("A")) == 5                                   # ... the database is unaffected
    for f in ["a", "a10", "a2", "b", "c"]:
        db.delete("A", f)
    assert pairs(db.scan("A")) == [] and pairs(db.scan("B")) == [("a", "other")]

check_db_level2(DBLevel2)
print("✅ DBLevel2")
'''),
    md(r'''
### A query dispatcher
Practical rounds often feed the system a list of string commands and compare a list of string outputs. Keep the parsing in **one thin function** that calls the class's methods, so the class stays testable on its own and the formatting rules live in one place.
'''),
    ex(r'''
def execute(db, queries):
    """Run string queries against a DBLevel2 instance and return one output string per query.

    queries: list of lists of strings. Commands and outputs:
      ["SET", key, field, value]                    -> ""
      ["GET", key, field]                           -> the value, or "" if absent
      ["DELETE", key, field]                        -> "true" / "false"
      ["COMPARE_AND_SET", key, field, expected, new] -> "true" / "false"
      ["SCAN", key]                                 -> "f1(v1), f2(v2), ..." sorted by field ("" if none)
      ["SCAN_BY_PREFIX", key, prefix]               -> same format
    Raise ValueError for an unknown command."""
    # TODO
    raise NotImplementedError
''', r'''
def execute(db, queries):
    """String-command front end for DBLevel2 (see stub docstring)."""
    def fmt(items):
        return ", ".join(f"{f}({v})" for f, v in items)

    def boolean(x):
        return "true" if x else "false"

    handlers = {
        "SET": lambda k, f, v: (db.set(k, f, v), "")[1],
        "GET": lambda k, f: db.get(k, f) or "",
        "DELETE": lambda k, f: boolean(db.delete(k, f)),
        "COMPARE_AND_SET": lambda k, f, e, n: boolean(db.compare_and_set(k, f, e, n)),
        "SCAN": lambda k: fmt(db.scan(k)),
        "SCAN_BY_PREFIX": lambda k, p: fmt(db.scan_by_prefix(k, p)),
    }
    out = []
    for cmd, *args in queries:
        if cmd not in handlers:
            raise ValueError(f"unknown command {cmd!r}")
        out.append(handlers[cmd](*args))
    return out
'''),
    code(r'''
# tests
queries = [["SET", "A", "b", "2"], ["SET", "A", "a", "1"], ["GET", "A", "a"], ["GET", "A", "zz"],
           ["SCAN", "A"], ["SCAN_BY_PREFIX", "A", "b"], ["DELETE", "A", "a"], ["DELETE", "A", "a"],
           ["COMPARE_AND_SET", "A", "b", "2", "5"], ["COMPARE_AND_SET", "A", "b", "2", "6"],
           ["SCAN", "A"], ["SCAN", "nobody"]]
assert list(execute(DBLevel2(), queries)) == ["", "", "1", "", "a(1), b(2)", "b(2)", "true", "false",
                                              "true", "false", "b(5)", ""]
assert raises(execute, DBLevel2(), [["DROP", "A"]])
print("✅ execute")
'''),
    md(r'''
### Level 3: timestamps and TTL
From now on every operation receives an integer timestamp `ts` as its first argument. **Assumption (A1):** timestamps of successive calls are strictly increasing (the caller guarantees it; you need not check).

**TTL semantics (half-open interval).** `set_at(ts, key, field, value, ttl)` with a positive integer `ttl` makes the field **alive exactly at times $t$ with $ts \le t < ts + ttl$**, the interval $[ts,\ ts+ttl)$. With `ttl=None` it is alive on $[ts, \infty)$. So a field set at 10 with ttl 5 is visible at 14 and gone at 15. Writing the interval down as half-open avoids the classic off-by-one, and it composes: consecutive intervals $[a,b)$, $[b,c)$ never overlap.

**Definition.** "The field is alive at time $t$" ⇔ the latest write to it at or before $t$ is a `set_at` (not a delete) whose interval contains $t$. An expired field behaves **exactly** as if it had been deleted at time $ts+ttl$: invisible to `fetch_at` and scans, and `delete_at` returns `False`.

| method | returns |
|---|---|
| `set_at(ts, key, field, value, ttl=None)` | `None`; overwrites value **and** TTL (an overwrite without TTL makes the field permanent). `ValueError` if `ttl` is not `None` and `ttl <= 0` |
| `fetch_at(ts, key, field)` | value if alive at `ts`, else `None` |
| `delete_at(ts, key, field)` | `True` iff the field was alive at `ts` (it is then removed) |
| `scan_at(ts, key)`, `scan_by_prefix_at(ts, key, prefix)` | sorted `(field, value)` pairs of fields alive at `ts` |

(We call the "read now" method `fetch_at` so that Level 4 can use `get_at` for reads of the past.)

**Representation.** Store `(value, expiry)` with `expiry = ts + ttl` or `None`; alive at $t$ ⇔ `expiry is None or t < expiry`. One helper `_alive(entry, t)` decides it, used by every method. Expired entries can be removed lazily (when touched) since, by A1, time never goes backwards: once dead, an entry stays dead. Complexity is unchanged from Level 2.
'''),
    ex(r'''
class TimedDB:
    """Level 3 database: every call carries an integer timestamp ts; timestamps of successive
    calls are strictly increasing. A field set at ts with ttl is alive at times t with
    ts <= t < ts + ttl (ttl=None: alive forever). Expired fields behave as deleted.

    set_at(ts, key, field, value, ttl=None) -> None
        Insert/overwrite value AND ttl. Raise ValueError if ttl is not None and ttl <= 0.
    fetch_at(ts, key, field) -> str | None     value if alive at ts, else None
    delete_at(ts, key, field) -> bool          True iff the field was alive at ts (then removed)
    scan_at(ts, key) -> list[tuple[str, str]]  alive (field, value) pairs sorted by field
    scan_by_prefix_at(ts, key, prefix) -> list[tuple[str, str]]   same, fields starting with prefix
    """

    def __init__(self):
        # TODO
        pass

    def set_at(self, ts, key, field, value, ttl=None):
        raise NotImplementedError

    def fetch_at(self, ts, key, field):
        raise NotImplementedError

    def delete_at(self, ts, key, field):
        raise NotImplementedError

    def scan_at(self, ts, key):
        raise NotImplementedError

    def scan_by_prefix_at(self, ts, key, prefix):
        raise NotImplementedError
''', r'''
class TimedDB:
    """Level 3: timestamps and TTL (see stub docstring)."""

    def __init__(self):
        self._data = {}          # key -> {field: (value, expiry or None)}; no empty inner dict

    @staticmethod
    def _alive(entry, ts):
        return entry is not None and (entry[1] is None or ts < entry[1])

    def set_at(self, ts, key, field, value, ttl=None):
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be a positive integer or None")
        self._data.setdefault(key, {})[field] = (value, None if ttl is None else ts + ttl)

    def fetch_at(self, ts, key, field):
        entry = self._data.get(key, {}).get(field)
        return entry[0] if self._alive(entry, ts) else None

    def delete_at(self, ts, key, field):
        record = self._data.get(key)
        if record is None or field not in record:
            return False
        alive = self._alive(record.pop(field), ts)    # dead entries are dropped either way
        if not record:
            del self._data[key]
        return alive

    def scan_at(self, ts, key):
        record = self._data.get(key, {})
        return sorted((f, e[0]) for f, e in record.items() if self._alive(e, ts))

    def scan_by_prefix_at(self, ts, key, prefix):
        return [(f, v) for f, v in self.scan_at(ts, key) if f.startswith(prefix)]
'''),
    code(r'''
# tests
def check_db_level3(cls):
    db = cls()
    db.set_at(1, "k", "a", "x", ttl=5)                      # alive on [1, 6)
    db.set_at(2, "k", "b", "y")                             # alive forever
    assert db.fetch_at(3, "k", "a") == "x"
    assert db.fetch_at(5, "k", "a") == "x"                  # last alive instant
    assert db.fetch_at(6, "k", "a") is None                 # expired exactly at start + ttl
    assert pairs(db.scan_at(7, "k")) == [("b", "y")]
    db.set_at(8, "k", "a", "z", ttl=2)                      # re-set after expiry: [8, 10)
    assert db.fetch_at(9, "k", "a") == "z" and db.fetch_at(10, "k", "a") is None
    db.set_at(11, "k", "c", "1", ttl=3)                     # [11, 14) ...
    db.set_at(12, "k", "c", "2")                            # ... overwritten without ttl: permanent
    db.set_at(13, "k", "b", "y2", ttl=1)                    # permanent field gets a ttl: [13, 14)
    assert pairs(db.scan_at(14, "k")) == [("c", "2")]
    db.set_at(15, "d", "f", "v", ttl=1)
    assert no(db.delete_at(16, "d", "f"))                   # expired -> nothing to delete
    assert pairs(db.scan_at(17, "d")) == []
    db.set_at(18, "d", "f1", "v1"); db.set_at(19, "d", "f2", "v2", ttl=10); db.set_at(20, "d", "g", "w")
    assert pairs(db.scan_by_prefix_at(21, "d", "f")) == [("f1", "v1"), ("f2", "v2")]
    assert yes(db.delete_at(22, "d", "f1")) and db.fetch_at(23, "d", "f1") is None
    assert pairs(db.scan_by_prefix_at(29, "d", "f")) == []  # f2 alive on [19, 29)
    assert no(db.delete_at(30, "nobody", "f"))
    assert raises(db.set_at, 31, "k", "z", "v", ttl=0) and raises(db.set_at, 32, "k", "z", "v", ttl=-3)

check_db_level3(TimedDB)
print("✅ TimedDB")
'''),
    md(r'''
### Level 4: point-in-time reads and backup/restore
New methods (all Level 3 methods keep their semantics):

**`get_at(key, field, at_ts)`: read of the past.** Returns what `fetch_at(at_ts, key, field)` would have returned if it had been called at time `at_ts`, i.e. **after** all operations with timestamp $\le$ `at_ts` and before any later ones (TTL evaluated at `at_ts`). Requires `at_ts` $\le$ the latest timestamp seen. It is a pure read: it does not advance time and may be called with any `at_ts`, in any order.

**`backup(ts)`** stores a snapshot of all fields alive at `ts`, each with its **remaining TTL** $r = \text{expiry} - ts$ (or `None`), and returns the number of records that have at least one alive field.

**`restore(ts, backup_ts)`** finds the latest backup taken at a time $\le$ `backup_ts` (one is guaranteed to exist) and makes the database contain **exactly** that snapshot from time `ts` on. TTLs are **re-computed**: a field saved with remaining TTL $r$ is alive on $[ts,\ ts+r)$, as if the clock had been paused while it sat in the backup. Fields not in the snapshot are gone. For `get_at`, the restore is a write at time `ts`: reads of times before `ts` are unaffected.

**Why the representation must change.** A current-state dict forgets the past. Keep, per (key, field), a **history**: a list of writes `(t, value_or_tombstone, expiry)` appended in time order (by A1 they arrive sorted).
1. *Invariant (H1):* each history's timestamps are non-decreasing. A1 guarantees it for appends at the current time.
2. *State at time $t$:* the last write with timestamp $\le t$, found by `bisect_right(times, t) - 1` in $O(\log h)$ for a history of length $h$; the field is alive iff that write is not a tombstone and $t <$ its expiry.
3. Then `fetch_at(ts, …)` is "state at `ts`" (the last write, $O(1)$ or $O(\log h)$), `get_at(…, at_ts)` is "state at `at_ts`", and `delete_at` appends a tombstone.
4. `restore` appends, at time `ts`, one write per field that changes: a tombstone for every currently alive field not in the snapshot, and `(value, ts + r)` for every snapshot field. Cost $O(\text{fields})$.

Complexity: `set_at`/`delete_at` $O(1)$ amortised (+ $O(\log h)$ for the alive check), `get_at` $O(\log h)$, `scan_at` $O(F\log h + F\log F)$, `backup` $O(\text{alive fields})$, `restore` $O(\text{fields} + \log B)$ for $B$ backups. Memory grows with the number of writes; a real system would compact histories older than any time that can still be queried.

**Worked example.** `set_at(1, "a", "x", "1", ttl=10)` (alive $[1,11)$); `backup(4)` saves `x` with $r=7$; `restore(20, 5)` uses the backup from time 4, so `x` is alive on $[20, 27)$; `get_at("a", "x", 15)` is `None` (expired at 11 in the original timeline) and `get_at("a", "x", 26)` is `"1"`.

🗣️ **How to say it in the interview**
> "Level 4 needs the past, so I'll switch from storing the current value to storing a history per field: an append-only list of timestamped writes, with deletes and restores recorded as writes too. Since timestamps only increase, each history stays sorted, so a point-in-time read is a bisect: O(log h). Backups store the remaining TTL rather than the absolute expiry, so on restore I add it to the restore time."
'''),
    ex(r'''
class TimedDBWithHistory(TimedDB):
    """Level 4 = Level 3 (all methods and semantics unchanged; Level 3 tests must pass) plus:

    get_at(key, field, at_ts) -> str | None
        The value fetch_at(at_ts, key, field) would have returned if called at time at_ts,
        i.e. after all operations with timestamp <= at_ts (TTL evaluated at at_ts).
        at_ts <= latest timestamp seen. Pure read: does not advance time.
    backup(ts) -> int
        Snapshot all fields alive at ts with their remaining ttl (expiry - ts, or None).
        Returns the number of records with at least one alive field.
    restore(ts, backup_ts) -> None
        Take the latest backup with backup time <= backup_ts (guaranteed to exist). From ts on,
        the database holds exactly that snapshot; a field saved with remaining ttl r is alive
        on [ts, ts + r). For get_at, restore is a write at time ts (earlier times unaffected).
    Hint: keep a per-(key, field) history of writes and use bisect.
    """

    def get_at(self, key, field, at_ts):
        raise NotImplementedError

    def backup(self, ts):
        raise NotImplementedError

    def restore(self, ts, backup_ts):
        raise NotImplementedError
''', r'''
class TimedDBWithHistory(TimedDB):
    """Level 4: per-field history, point-in-time reads, backup/restore (see stub docstring)."""

    def __init__(self):
        super().__init__()
        self._hist = {}          # key -> {field: (times list, entries list)}; times non-decreasing
        self._backups = []       # [(backup_ts, snapshot)] in increasing backup_ts
        # entries are (value, expiry) for a write, or None for a tombstone

    def _write(self, ts, key, field, entry):
        times, entries = self._hist.setdefault(key, {}).setdefault(field, ([], []))
        times.append(ts)
        entries.append(entry)

    def _entry_at(self, key, field, t):
        """(value, expiry) alive at time t, else None."""
        h = self._hist.get(key, {}).get(field)
        if h is None:
            return None
        i = bisect.bisect_right(h[0], t) - 1
        entry = h[1][i] if i >= 0 else None
        return entry if self._alive(entry, t) else None

    def set_at(self, ts, key, field, value, ttl=None):
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be a positive integer or None")
        self._write(ts, key, field, (value, None if ttl is None else ts + ttl))

    def fetch_at(self, ts, key, field):
        entry = self._entry_at(key, field, ts)
        return None if entry is None else entry[0]

    def delete_at(self, ts, key, field):
        if self._entry_at(key, field, ts) is None:
            return False
        self._write(ts, key, field, None)
        return True

    def scan_at(self, ts, key):
        out = []
        for field in self._hist.get(key, {}):
            entry = self._entry_at(key, field, ts)
            if entry is not None:
                out.append((field, entry[0]))
        return sorted(out)

    def get_at(self, key, field, at_ts):
        return self.fetch_at(at_ts, key, field)          # fetch_at is a pure function of history

    def backup(self, ts):
        snapshot = {}
        for key, fields in self._hist.items():
            for field in fields:
                entry = self._entry_at(key, field, ts)
                if entry is not None:
                    value, expiry = entry
                    snapshot.setdefault(key, {})[field] = (value, None if expiry is None else expiry - ts)
        self._backups.append((ts, snapshot))
        return len(snapshot)

    def restore(self, ts, backup_ts):
        i = bisect.bisect_right([b for b, _ in self._backups], backup_ts) - 1
        if i < 0:
            raise ValueError("no backup at or before backup_ts")
        snapshot = self._backups[i][1]
        for key, fields in self._hist.items():
            for field in fields:
                if field not in snapshot.get(key, {}) and self._entry_at(key, field, ts) is not None:
                    self._write(ts, key, field, None)
        for key, fields in snapshot.items():
            for field, (value, remaining) in fields.items():
                self._write(ts, key, field, (value, None if remaining is None else ts + remaining))
'''),
    code(r'''
# tests
check_db_level3(TimedDBWithHistory)                         # regression
db = TimedDBWithHistory()
db.set_at(1, "a", "x", "1", ttl=10)                         # [1, 11)
db.set_at(2, "a", "y", "2")
db.set_at(3, "b", "z", "3", ttl=2)                          # [3, 5)
assert db.backup(4) == 2                                    # a{x (r=7), y}, b{z (r=1)}
db.set_at(6, "c", "w", "9")
db.set_at(7, "a", "y", "2b")
assert yes(db.delete_at(8, "a", "y"))
assert db.backup(9) == 2                                    # a{x (r=2)}, c{w}
# point-in-time reads
assert db.get_at("a", "x", 0) is None                       # before the first write
assert db.get_at("a", "x", 1) == "1" and db.get_at("a", "x", 10) == "1" and db.get_at("a", "x", 11) is None
assert db.get_at("a", "y", 6) == "2" and db.get_at("a", "y", 7) == "2b" and db.get_at("a", "y", 8) is None
assert db.get_at("b", "z", 4) == "3" and db.get_at("b", "z", 5) is None
assert db.get_at("c", "w", 5) is None and db.get_at("c", "w", 9) == "9"
# restore the backup taken at 4 (latest one <= 5), TTLs re-computed from the restore time
db.restore(20, 5)
assert db.get_at("b", "z", 20) == "3"                       # alive on [20, 21)
assert db.fetch_at(21, "b", "z") is None
assert pairs(db.scan_at(22, "a")) == [("x", "1"), ("y", "2")]
assert db.fetch_at(23, "c", "w") is None                    # not in that backup
assert db.fetch_at(26, "a", "x") == "1" and db.fetch_at(27, "a", "x") is None   # alive on [20, 27)
assert db.get_at("c", "w", 19) == "9" and db.get_at("a", "y", 19) is None       # the past is unchanged
assert db.get_at("a", "y", 20) == "2"
# restore the backup taken at 9
db.restore(30, 100)
assert pairs(db.scan_at(31, "a")) == [("x", "1")]           # x alive on [30, 32), y gone
assert db.fetch_at(32, "a", "x") is None
assert db.fetch_at(33, "c", "w") == "9" and db.fetch_at(34, "b", "z") is None
assert db.backup(35) == 1                                   # only c{w} is alive now
print("✅ TimedDBWithHistory")
'''),
    md(r'''
### ⚠️ Common pitfalls (database)
- TTL boundary off by one: `t <= start + ttl` instead of `t < start + ttl`. Decide the interval once ($[ts, ts+ttl)$) and implement it in one helper.
- Leaving an empty record behind after deleting its last field, so a later "does the record exist?" is wrong.
- `delete_at` returning `True` for an expired field.
- Overwrite keeps the old TTL. The spec says `set_at` replaces the value **and** the TTL.
- Returning internal lists/dicts from scans (callers mutate them).
- Backups storing absolute expiry times: after restore everything is already expired. Store the remaining TTL.
- `get_at` implemented by replaying all operations from scratch: correct but $O(\text{all writes})$ per call; use per-field histories + bisect.
- Not re-running Level 3 tests after the Level 4 refactor.
'''),

    # ------------------------------------------------------------------ 2. TRANSACTIONS
    md(r'''
## 2 · Transactions with nesting

**Interviewer:** *"Add `begin`, `commit` and `rollback` to a key-value store. Transactions can be nested, and reads inside a transaction must see its uncommitted writes."*
→ **Follow-up:** *"Add `count(value)`, the number of keys currently holding that value, in O(1)."*

### Semantics
Let $S_0$ be the committed store and $\Delta_1,\dots,\Delta_d$ the open transactions, $\Delta_d$ the innermost. Each $\Delta_i$ is a map key → value or **tombstone** (a marker for "deleted in this transaction"; we cannot just remove the key from $\Delta_i$, because then an outer value would show through).
- **Visible state** $V = S_0 \oplus \Delta_1 \oplus \dots \oplus \Delta_d$, where $\oplus$ means "later layers override earlier ones; a tombstone removes the key". `get(key)` returns $V(\text{key})$.
- `set`/`delete` write into $\Delta_d$ (or $S_0$ when no transaction is open).
- `begin()` pushes an empty $\Delta_{d+1}$.
- `rollback()` pops $\Delta_d$: $V$ becomes $S_0\oplus\dots\oplus\Delta_{d-1}$, exactly the state at the matching `begin`. Returns `False` if no transaction is open.
- `commit()` pops $\Delta_d$ and merges it into its **parent** ($\Delta_{d-1}$, or $S_0$ if $d=1$). Because $\oplus$ is associative, $(\Delta_{d-1}\oplus\Delta_d)$ in one layer gives the same $V$, so **commit never changes what `get` returns**; it only makes the writes survive a later rollback of the parent. Returns `False` if no transaction is open.

(Some specs say "commit closes **all** open transactions". Ask; here commit applies to the innermost one only.)

### Two designs and their costs
1. **Overlay stack** (above): `set`/`delete` $O(1)$; `get` $O(d)$ (walk the layers from the top); `begin`/`rollback` $O(1)$; `commit` $O(|\Delta_d|)$.
2. **Undo log**: apply writes directly to one live dict and, per transaction, remember the **previous value** of each key the first time it is written in that transaction. `get` $O(1)$; `rollback` $O(|\text{log}|)$ (restore old values); `commit` merges the child's log into the parent's, keeping the parent's entry for keys already in it (the parent must be able to restore its own starting state). Because the live dict *is* the visible state, a counter value → count can be updated on every write, giving `count` in $O(1)$.

🗣️ **How to say it in the interview**
> "I'll keep a stack of overlay dicts on top of the committed store. Reads walk the stack from the top, so they see uncommitted writes; deletes write a tombstone so an outer value doesn't show through. Rollback pops the top layer; commit merges it into the parent, which doesn't change any read, only durability. For the O(1) count follow-up I'd switch to an undo-log design where the live dict is always the visible state, so I can maintain a value counter on every write."
'''),
    ex(r'''
class TransactionalKV:
    """Key-value store with nested transactions. Values are never None.

    set(key, value) -> None          write in the innermost open transaction (or directly if none)
    get(key) -> value | None         the visible value: innermost uncommitted writes win
    delete(key) -> bool              True iff the key was visible (it then becomes invisible)
    begin() -> None                  open a (nested) transaction
    rollback() -> bool               discard the innermost transaction; False if none is open
    commit() -> bool                 merge the innermost transaction into its parent (or into the
                                     committed store if it is the outermost); False if none is open
    """

    def __init__(self):
        # TODO
        pass

    def set(self, key, value):
        raise NotImplementedError

    def get(self, key):
        raise NotImplementedError

    def delete(self, key):
        raise NotImplementedError

    def begin(self):
        raise NotImplementedError

    def rollback(self):
        raise NotImplementedError

    def commit(self):
        raise NotImplementedError
''', r'''
_TOMBSTONE = object()


class TransactionalKV:
    """Overlay-stack transactions (see stub docstring)."""

    def __init__(self):
        self._base = {}          # committed store
        self._layers = []        # open transactions, innermost last; values may be _TOMBSTONE

    def get(self, key):
        for layer in reversed(self._layers):
            if key in layer:
                v = layer[key]
                return None if v is _TOMBSTONE else v
        return self._base.get(key)

    def set(self, key, value):
        (self._layers[-1] if self._layers else self._base)[key] = value

    def delete(self, key):
        if self.get(key) is None:
            return False
        if self._layers:
            self._layers[-1][key] = _TOMBSTONE
        else:
            del self._base[key]
        return True

    def begin(self):
        self._layers.append({})

    def rollback(self):
        if not self._layers:
            return False
        self._layers.pop()
        return True

    def commit(self):
        if not self._layers:
            return False
        top = self._layers.pop()
        if self._layers:
            self._layers[-1].update(top)               # tombstones carry over to the parent
        else:
            for k, v in top.items():
                if v is _TOMBSTONE:
                    self._base.pop(k, None)
                else:
                    self._base[k] = v
        return True
'''),
    code(r'''
# tests: hand-written scenario + random operations against an obviously-correct model
class SnapshotKVModel:
    """Reference model: a stack of FULL copies of the visible state (slow, obviously correct)."""
    def __init__(self):
        self.stack = [{}]
    def get(self, k):
        return self.stack[-1].get(k)
    def set(self, k, v):
        self.stack[-1][k] = v
    def delete(self, k):
        return self.stack[-1].pop(k, None) is not None
    def begin(self):
        self.stack.append(dict(self.stack[-1]))
    def rollback(self):
        if len(self.stack) == 1: return False
        self.stack.pop(); return True
    def commit(self):
        if len(self.stack) == 1: return False
        top = self.stack.pop(); self.stack[-1] = top; return True
    def count(self, v):
        return sum(1 for x in self.stack[-1].values() if x == v)

def check_transactions(cls, ops=3000, seed=0, with_count=False):
    kv = cls()
    kv.set("a", 10); assert kv.get("a") == 10
    assert no(kv.commit()) and no(kv.rollback())
    kv.begin(); kv.set("a", 20); assert kv.get("a") == 20
    kv.begin(); kv.set("a", 30); assert kv.get("a") == 30
    assert yes(kv.rollback()) and kv.get("a") == 20
    assert yes(kv.commit()) and kv.get("a") == 20 and no(kv.rollback())
    kv.begin(); assert yes(kv.delete("a")) and kv.get("a") is None and no(kv.delete("a"))
    assert yes(kv.rollback()) and kv.get("a") == 20                 # delete undone
    kv.begin(); kv.set("b", 1)
    kv.begin(); kv.set("c", 2); kv.delete("a")
    assert yes(kv.commit())                                         # inner merged into outer ...
    assert kv.get("c") == 2 and kv.get("a") is None and kv.get("b") == 1
    assert yes(kv.rollback())                                       # ... and discarded with it
    assert kv.get("b") is None and kv.get("c") is None and kv.get("a") == 20
    kv.begin(); kv.delete("a"); kv.set("a", 5); assert kv.get("a") == 5   # set after delete
    assert yes(kv.commit()) and kv.get("a") == 5
    # random differential test
    rng = np.random.default_rng(seed)
    impl, ref = cls(), SnapshotKVModel()
    for step in range(ops):
        op = rng.choice(["get", "set", "set", "delete", "begin", "commit", "rollback"] + (["count"] if with_count else []))
        k = f"k{rng.integers(5)}"; v = int(rng.integers(3))
        if op == "set":
            impl.set(k, v); ref.set(k, v)
        elif op == "get":
            assert impl.get(k) == ref.get(k), (step, op, k)
        elif op == "count":
            assert impl.count(v) == ref.count(v), (step, op, v)
        elif op == "delete":
            got = impl.delete(k); exp = ref.delete(k)
            assert (yes(got) if exp else no(got)), (step, op, k)
        else:
            got = getattr(impl, op)(); exp = getattr(ref, op)()
            if op != "begin":
                assert (yes(got) if exp else no(got)), (step, op)
        for kk in ("k0", "k1", "k2", "k3", "k4"):
            assert impl.get(kk) == ref.get(kk), (step, op, kk)

check_transactions(TransactionalKV)
print("✅ TransactionalKV")
'''),
    ex(r'''
class TransactionalKVWithCount:
    """Same interface and semantics as TransactionalKV, plus

    count(value) -> int    number of keys whose VISIBLE value == value.

    Practice goal: make get and count O(1) with an undo-log design (apply writes to one live
    dict; each open transaction remembers the previous value of every key it changed, the
    first time it changes it; maintain a Counter of live values). Tests check behaviour only.
    """

    def __init__(self):
        # TODO
        pass

    def set(self, key, value):
        raise NotImplementedError

    def get(self, key):
        raise NotImplementedError

    def delete(self, key):
        raise NotImplementedError

    def count(self, value):
        raise NotImplementedError

    def begin(self):
        raise NotImplementedError

    def rollback(self):
        raise NotImplementedError

    def commit(self):
        raise NotImplementedError
''', r'''
_MISSING = object()


class TransactionalKVWithCount:
    """Undo-log transactions with O(1) get and count (see stub docstring)."""

    def __init__(self):
        self._live = {}                  # the visible state
        self._counts = Counter()         # value -> number of keys holding it in _live
        self._undo = []                  # per open transaction: {key: previous value or _MISSING}

    def _assign(self, key, value):
        """Set key to value (or remove it if value is _MISSING), keeping _counts in sync."""
        old = self._live.get(key, _MISSING)
        if old is not _MISSING:
            self._counts[old] -= 1
        if value is _MISSING:
            self._live.pop(key, None)
        else:
            self._live[key] = value
            self._counts[value] += 1

    def _remember(self, key):
        if self._undo and key not in self._undo[-1]:
            self._undo[-1][key] = self._live.get(key, _MISSING)

    def set(self, key, value):
        self._remember(key)
        self._assign(key, value)

    def get(self, key):
        return self._live.get(key)

    def delete(self, key):
        if key not in self._live:
            return False
        self._remember(key)
        self._assign(key, _MISSING)
        return True

    def count(self, value):
        return self._counts[value]

    def begin(self):
        self._undo.append({})

    def rollback(self):
        if not self._undo:
            return False
        for key, old in self._undo.pop().items():
            self._assign(key, old)
        return True

    def commit(self):
        if not self._undo:
            return False
        child = self._undo.pop()
        if self._undo:
            parent = self._undo[-1]
            for key, old in child.items():
                parent.setdefault(key, old)      # the parent keeps ITS starting value
        return True
'''),
    code(r'''
# tests: same scenario and random test as TransactionalKV, plus count
check_transactions(TransactionalKVWithCount, seed=1)
check_transactions(TransactionalKVWithCount, seed=2, with_count=True)
kv = TransactionalKVWithCount()
kv.set("a", "x"); kv.set("b", "x"); kv.set("c", "y")
assert kv.count("x") == 2 and kv.count("y") == 1 and kv.count("z") == 0
kv.begin(); kv.set("a", "y"); kv.delete("b")
assert kv.count("x") == 0 and kv.count("y") == 2
kv.begin(); kv.set("d", "x"); assert kv.count("x") == 1
assert yes(kv.commit()) and kv.count("x") == 1
assert yes(kv.rollback()) and kv.count("x") == 2 and kv.count("y") == 1 and kv.get("d") is None
print("✅ TransactionalKVWithCount")
'''),
    md(r'''
### ⚠️ Common pitfalls (transactions)
- Implementing delete inside a transaction by removing the key from the top layer: the outer value reappears. Use a tombstone (overlay design) or log the old value (undo design).
- `commit` writing straight to the committed store even when it is nested: a later rollback of the outer transaction can then no longer undo it.
- Undo log recording the previous value on **every** write instead of the first write per transaction: rollback then restores an intermediate value. (Restoring in reverse order also works, but "first write wins" is simpler.)
- On nested commit, overwriting the parent's undo entries with the child's: the parent can no longer restore its own starting state.
- `count` scanning only the committed store, or double counting keys overridden in a layer.
'''),

    # ------------------------------------------------------------------ 3. CACHES
    md(r'''
## 3 · Caches: LRU, LRU with TTL, LFU

**Interviewer:** *"Implement an LRU cache with O(1) get and put."* → *"Now without OrderedDict."* → *"Entries can have a TTL; the clock is injected."* → *"What about LFU?"*

### LRU semantics
Capacity $C\ge0$ (negative → `ValueError`). Values are never `None`.
- `get(key)`: the value, or `None`; a hit makes the key the **most recently used** (MRU).
- `put(key, value)`: insert or update; the key becomes MRU. If an insertion makes the size exceed $C$, evict the **least recently used** (LRU) key. With $C=0$, `put` does nothing.
- `len(cache)`: number of stored keys, always $\le C$.

**Invariant (L1):** the keys are totally ordered by the time of their last use (`get` hit or `put`), and the eviction victim is the minimum.

**O(1) design.** A dict gives $O(1)$ lookup but no order; a list gives order but $O(n)$ removal from the middle. Combine them: a **doubly-linked list** in recency order (MRU at the head) plus a dict key → list node.
1. `get` hit: dict lookup $O(1)$, unlink the node (it knows both neighbours) $O(1)$, insert at the head $O(1)$.
2. `put` insert: new node at the head; if over capacity, remove the tail node and its dict entry, both $O(1)$.
3. **Sentinel** head and tail nodes remove all "is the list empty / is this the first node" branches: every real node always has two real neighbours.
4. *Invariant (L2):* the dict's keys and the list's nodes are the same set, and `len(dict) <= C`.

`OrderedDict` is exactly this structure (a dict plus a doubly-linked list): `move_to_end(key)` marks MRU, `popitem(last=False)` pops LRU.

🗣️ **How to say it in the interview**
> "I need O(1) lookup and O(1) reordering, so I'll combine a hash map with a doubly-linked list ordered by recency. The map points to list nodes, so on a hit I can unlink the node and move it to the front in constant time, and the eviction victim is always the node before the tail sentinel. The invariant is that the map and the list hold exactly the same keys; I'll check that capacity zero means put is a no-op."
'''),
    code(r'''
# an obviously-correct O(n) reference model used by the tests (and in §5)
class ListLRU:
    """LRU cache as a Python list of [key, value] in LRU -> MRU order. O(n) per operation."""
    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity, self.items = capacity, []
    def _find(self, key):
        for i, (k, _) in enumerate(self.items):
            if k == key:
                return i
        return -1
    def get(self, key):
        i = self._find(key)
        if i < 0:
            return None
        item = self.items.pop(i); self.items.append(item)
        return item[1]
    def put(self, key, value):
        if self.capacity == 0:
            return
        i = self._find(key)
        if i >= 0:
            self.items.pop(i)
        elif len(self.items) == self.capacity:
            self.items.pop(0)
        self.items.append([key, value])
    def __len__(self):
        return len(self.items)


def check_lru(cls, seed=0):
    c = cls(2)
    c.put(1, "a"); c.put(2, "b")
    assert c.get(1) == "a"                                  # 1 becomes MRU
    c.put(3, "c")                                           # evicts 2
    assert c.get(2) is None and c.get(3) == "c" and c.get(1) == "a" and len(c) == 2
    c.put(3, "C")                                           # update: 3 becomes MRU, nothing evicted
    assert len(c) == 2 and c.get(1) == "a"                  # order now: 3, 1 (MRU)
    c.put(4, "d")                                           # evicts 3
    assert c.get(3) is None and c.get(1) == "a" and c.get(4) == "d"
    z = cls(0); z.put(1, "x")
    assert z.get(1) is None and len(z) == 0                 # capacity 0
    one = cls(1); one.put("k", 1); one.put("j", 2)
    assert one.get("k") is None and one.get("j") == 2 and len(one) == 1
    assert raises(cls, -1)
    rng = np.random.default_rng(seed)                       # random differential test
    for cap in (1, 2, 3, 5):
        impl, ref = cls(cap), ListLRU(cap)
        for step in range(1500):
            k = int(rng.integers(8))
            if rng.random() < 0.5:
                v = int(rng.integers(100)); impl.put(k, v); ref.put(k, v)
            else:
                assert impl.get(k) == ref.get(k), (cap, step)
            assert len(impl) == len(ref), (cap, step)
'''),
    ex(r'''
class LRUCacheOD:
    """LRU cache built on collections.OrderedDict. Values are never None.

    LRUCacheOD(capacity)   capacity >= 0, else ValueError
    get(key) -> value | None     a hit makes key the most recently used
    put(key, value) -> None      insert/update, key becomes most recently used; if the size would
                                 exceed capacity, evict the least recently used key first.
                                 capacity 0: do nothing.
    len(cache) -> int            number of stored keys
    """

    def __init__(self, capacity):
        # TODO
        pass

    def get(self, key):
        raise NotImplementedError

    def put(self, key, value):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
''', r'''
class LRUCacheOD:
    """LRU cache with OrderedDict (see stub docstring)."""

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self._d = OrderedDict()          # LRU first ... MRU last

    def get(self, key):
        if key not in self._d:
            return None
        self._d.move_to_end(key)
        return self._d[key]

    def put(self, key, value):
        if self.capacity == 0:
            return
        if key in self._d:
            self._d.move_to_end(key)
        self._d[key] = value
        if len(self._d) > self.capacity:
            self._d.popitem(last=False)

    def __len__(self):
        return len(self._d)
'''),
    code(r'''
check_lru(LRUCacheOD)
print("✅ LRUCacheOD")
'''),
    ex(r'''
class LRUCache:
    """Same interface and semantics as LRUCacheOD, implemented with a dict + a hand-written
    doubly-linked list (practice goal: no OrderedDict). All operations O(1).
    Hint: sentinel head/tail nodes; helpers _unlink(node) and _push_front(node)."""

    def __init__(self, capacity):
        # TODO
        pass

    def get(self, key):
        raise NotImplementedError

    def put(self, key, value):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
''', r'''
class _Node:
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key, self.value, self.prev, self.next = key, value, None, None


class LRUCache:
    """dict + doubly-linked list LRU (see stub docstring)."""

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self._map = {}                                   # key -> node; same keys as the list
        self._head, self._tail = _Node(), _Node()        # sentinels: head.next is MRU, tail.prev is LRU
        self._head.next, self._tail.prev = self._tail, self._head

    def _unlink(self, node):
        node.prev.next, node.next.prev = node.next, node.prev

    def _push_front(self, node):
        node.prev, node.next = self._head, self._head.next
        self._head.next.prev = node
        self._head.next = node

    def get(self, key):
        node = self._map.get(key)
        if node is None:
            return None
        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key, value):
        if self.capacity == 0:
            return
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._unlink(node)
            self._push_front(node)
            return
        if len(self._map) == self.capacity:
            lru = self._tail.prev
            self._unlink(lru)
            del self._map[lru.key]
        node = _Node(key, value)
        self._map[key] = node
        self._push_front(node)

    def __len__(self):
        return len(self._map)
'''),
    code(r'''
check_lru(LRUCache, seed=1)
print("✅ LRUCache  (practice goal: no OrderedDict; the tests only check behaviour)")
'''),
    md(r'''
### LRU with per-entry TTL and an injected clock
The cache receives `clock`, a zero-argument callable returning the current time; tests pass a fake clock and advance it explicitly, so no test ever sleeps.

**Semantics.** `put(key, value, ttl=None)` at time $t_0$ = `clock()` makes the entry alive while `clock()` $< t_0 + ttl$ (half-open again; `ttl=None` never expires). An expired entry is **treated as absent everywhere**: `get` returns `None`, `len` does not count it, and it never causes a live entry to be evicted (when a new key is inserted and the number of **live** entries equals the capacity, the LRU live entry is evicted). `get` does **not** extend the TTL; `put` on an existing live key replaces value and TTL and makes it MRU.

**Lazy expiry with a heap.** Scanning all entries on every call is $O(n)$. Instead keep a min-heap of `(expiry, seq, key)`; before every operation pop entries whose expiry $\le$ now and delete them if they are still current (`seq` identifies the current version of a key; an updated key leaves a stale heap entry that is ignored). Each pushed entry is popped at most once, so the purge is amortised $O(\log n)$ per operation.
'''),
    ex(r'''
class TTLLRUCache:
    """LRU cache with optional per-entry TTL and an injected clock (clock() -> current time).

    TTLLRUCache(capacity, clock)   capacity >= 0 (else ValueError)
    put(key, value, ttl=None)      at time t0 = clock(): insert/update; the entry is alive while
                                   clock() < t0 + ttl (ttl=None: forever); key becomes MRU.
                                   Inserting a new key when the number of LIVE entries equals
                                   capacity evicts the least recently used live entry.
                                   capacity 0: do nothing.
    get(key) -> value | None       value if the entry is alive (it becomes MRU; ttl NOT extended)
    len(cache) -> int              number of live entries
    Expired entries behave exactly as if they were absent. Values are never None.
    """

    def __init__(self, capacity, clock):
        # TODO
        pass

    def put(self, key, value, ttl=None):
        raise NotImplementedError

    def get(self, key):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
''', r'''
class TTLLRUCache:
    """LRU + TTL with lazy expiry via a heap (see stub docstring)."""

    def __init__(self, capacity, clock):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity, self.clock = capacity, clock
        self._d = OrderedDict()          # key -> (value, expiry or None, seq); LRU first
        self._heap = []                  # (expiry, seq, key) for entries with a ttl
        self._seq = itertools.count()

    def _purge(self):
        now = self.clock()
        while self._heap and self._heap[0][0] <= now:
            _, seq, key = heapq.heappop(self._heap)
            entry = self._d.get(key)
            if entry is not None and entry[2] == seq:     # still the current version of key
                del self._d[key]

    def put(self, key, value, ttl=None):
        if self.capacity == 0:
            return
        self._purge()
        if key in self._d:
            self._d.move_to_end(key)
        elif len(self._d) == self.capacity:
            self._d.popitem(last=False)
        seq = next(self._seq)
        expiry = None if ttl is None else self.clock() + ttl
        self._d[key] = (value, expiry, seq)
        if expiry is not None:
            heapq.heappush(self._heap, (expiry, seq, key))

    def get(self, key):
        self._purge()
        if key not in self._d:
            return None
        self._d.move_to_end(key)
        return self._d[key][0]

    def __len__(self):
        self._purge()
        return len(self._d)
'''),
    code(r'''
# tests: a scripted timeline + random differential test against a list model
clk = FakeClock(0)
c = TTLLRUCache(2, clk)
c.put("a", 1, ttl=5)                                        # alive while t < 5
c.put("b", 2)
clk.advance(4); assert c.get("a") == 1                      # t=4
clk.advance(1); assert c.get("a") is None                   # t=5: expired
assert len(c) == 1
c.put("c", 3)                                               # only 1 live entry -> no eviction
assert c.get("b") == 2 and c.get("c") == 3 and len(c) == 2  # recency: b, c (MRU)
c.put("d", 4, ttl=1)                                        # full: evicts b (LRU live)
assert c.get("b") is None and c.get("d") == 4               # recency: c, d
clk.advance(1)                                              # t=6: d expired
c.put("e", 5)                                               # live: c only -> no eviction
assert c.get("c") == 3 and c.get("e") == 5 and len(c) == 2  # recency: c, e
c.put("f", 6, ttl=3)                                        # full: evicts c; f alive while t < 9
assert c.get("c") is None
clk.advance(2); assert c.get("f") == 6                      # t=8, get does not extend the ttl
clk.advance(1); assert c.get("f") is None                   # t=9
c.put("e", 50, ttl=2)                                       # update replaces value and ttl
assert c.get("e") == 50
clk.advance(2); assert c.get("e") is None and len(c) == 0
z = TTLLRUCache(0, clk); z.put("x", 1); assert z.get("x") is None and len(z) == 0
assert raises(TTLLRUCache, -1, clk)

class ListTTLLRU:
    def __init__(self, cap, clock):
        self.cap, self.clock, self.items = cap, clock, []          # [key, value, expiry]
    def _purge(self):
        now = self.clock()
        self.items = [it for it in self.items if it[2] is None or now < it[2]]
    def get(self, k):
        self._purge()
        for i, it in enumerate(self.items):
            if it[0] == k:
                self.items.append(self.items.pop(i)); return it[1]
        return None
    def put(self, k, v, ttl=None):
        if self.cap == 0: return
        self._purge()
        idx = [i for i, it in enumerate(self.items) if it[0] == k]
        if idx: self.items.pop(idx[0])
        elif len(self.items) == self.cap: self.items.pop(0)
        self.items.append([k, v, None if ttl is None else self.clock() + ttl])
    def __len__(self):
        self._purge(); return len(self.items)

rng = np.random.default_rng(0)
for cap in (1, 2, 4):
    clk = FakeClock(0)
    impl, ref = TTLLRUCache(cap, clk), ListTTLLRU(cap, clk)
    for step in range(2000):
        r = rng.random(); k = int(rng.integers(6))
        if r < 0.2:
            clk.advance(int(rng.integers(0, 3)))
        elif r < 0.6:
            ttl = None if rng.random() < 0.4 else int(rng.integers(1, 5))
            v = int(rng.integers(100)); impl.put(k, v, ttl); ref.put(k, v, ttl)
        else:
            assert impl.get(k) == ref.get(k), (cap, step)
        assert len(impl) == len(ref), (cap, step)
print("✅ TTLLRUCache")
'''),
    md(r'''
### LFU (least frequently used)
**Semantics.** Each key has a use count: 1 when inserted, +1 on every `get` hit and every `put` that updates it. When an insertion exceeds the capacity, evict the key with the **smallest count**; among equal counts, the **least recently used** one.

**O(1) design.** Group keys by count: `buckets[f]` is an ordered set (an `OrderedDict`) of keys with count $f$, in recency order; keep `min_f`, the smallest non-empty count.
1. Touch (hit or update): move the key from `buckets[f]` to the end of `buckets[f+1]`; if `buckets[f]` became empty and `f == min_f`, then `min_f = f+1`. $O(1)$.
2. Insert: if full, pop the first key of `buckets[min_f]` (smallest count, least recent). Then add the new key to `buckets[1]` and set `min_f = 1`. $O(1)$.
Why is `min_f` correct after a touch? Before the touch, `min_f` $\le f$. If `buckets[f]` is still non-empty or `f > min_f`, the minimum is unchanged; otherwise the touched key now has count $f+1$ and nothing has a count below $f+1$.
'''),
    ex(r'''
class LFUCache:
    """Least-frequently-used cache. Values are never None.

    LFUCache(capacity)       capacity >= 0, else ValueError
    get(key) -> value | None a hit increments the key's use count and marks it most recent
    put(key, value) -> None  update: replace value, increment count, mark most recent.
                             insert: if the cache is full, first evict the key with the smallest
                             count, ties broken by least recent use; the new key has count 1.
                             capacity 0: do nothing.
    len(cache) -> int
    Target: O(1) per operation (count buckets of ordered keys + the current minimum count).
    """

    def __init__(self, capacity):
        # TODO
        pass

    def get(self, key):
        raise NotImplementedError

    def put(self, key, value):
        raise NotImplementedError

    def __len__(self):
        raise NotImplementedError
''', r'''
class LFUCache:
    """O(1) LFU with per-count recency buckets (see stub docstring)."""

    def __init__(self, capacity):
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = capacity
        self._value, self._count = {}, {}
        self._buckets = defaultdict(OrderedDict)    # count -> keys in recency order (LRU first)
        self._min = 0

    def _touch(self, key):
        f = self._count[key]
        bucket = self._buckets[f]
        del bucket[key]
        if not bucket:
            del self._buckets[f]
            if self._min == f:
                self._min = f + 1
        self._count[key] = f + 1
        self._buckets[f + 1][key] = None

    def get(self, key):
        if key not in self._value:
            return None
        self._touch(key)
        return self._value[key]

    def put(self, key, value):
        if self.capacity == 0:
            return
        if key in self._value:
            self._value[key] = value
            self._touch(key)
            return
        if len(self._value) == self.capacity:
            victim, _ = self._buckets[self._min].popitem(last=False)
            if not self._buckets[self._min]:
                del self._buckets[self._min]
            del self._value[victim], self._count[victim]
        self._value[key], self._count[key] = value, 1
        self._buckets[1][key] = None
        self._min = 1

    def __len__(self):
        return len(self._value)
'''),
    code(r'''
# tests: classic example, then random differential test against an O(n) model
c = LFUCache(2)
c.put(1, 1); c.put(2, 2)
assert c.get(1) == 1                         # counts: 1->2, 2->1
c.put(3, 3)                                  # evicts 2 (smallest count)
assert c.get(2) is None and c.get(3) == 3    # counts: 1->2, 3->2
c.put(4, 4)                                  # tie at count 2: evicts 1 (least recently used)
assert c.get(1) is None and c.get(3) == 3 and c.get(4) == 4 and len(c) == 2
z = LFUCache(0); z.put(1, 1); assert z.get(1) is None and len(z) == 0
assert raises(LFUCache, -2)

class ListLFU:
    def __init__(self, cap):
        self.cap, self.t, self.d = cap, 0, {}            # key -> [value, count, last_use]
    def get(self, k):
        if k not in self.d: return None
        self.t += 1; e = self.d[k]; e[1] += 1; e[2] = self.t; return e[0]
    def put(self, k, v):
        if self.cap == 0: return
        self.t += 1
        if k in self.d:
            e = self.d[k]; e[0] = v; e[1] += 1; e[2] = self.t; return
        if len(self.d) == self.cap:
            victim = min(self.d, key=lambda q: (self.d[q][1], self.d[q][2])); del self.d[victim]
        self.d[k] = [v, 1, self.t]
    def __len__(self):
        return len(self.d)

rng = np.random.default_rng(0)
for cap in (1, 2, 3, 5):
    impl, ref = LFUCache(cap), ListLFU(cap)
    for step in range(2000):
        k = int(rng.integers(8))
        if rng.random() < 0.5:
            v = int(rng.integers(100)); impl.put(k, v); ref.put(k, v)
        else:
            assert impl.get(k) == ref.get(k), (cap, step)
        assert len(impl) == len(ref)
print("✅ LFUCache")
'''),
    md(r'''
### ⚠️ Common pitfalls (caches)
- `get` that does not refresh recency, or `put`-update that does not.
- Evicting **before** checking whether the key already exists (an update evicts an innocent key).
- Capacity 0: `put` inserts and then evicts something that is not there, or crashes on an empty list.
- Doubly-linked list: forgetting one of the four pointer updates, or not deleting the evicted key from the dict (invariant L2 broken; the dict grows forever).
- TTL: counting expired entries in `len`, or evicting a live entry while an expired one occupies a slot.
- TTL: calling `time.time()` inside the class: the tests become slow and flaky. Inject the clock.
- LFU: forgetting to reset `min_f = 1` after an insertion, or not updating it when the minimum bucket empties.
'''),

    # ------------------------------------------------------------------ 4. BANK
    md(r'''
## 4 · Bank system (progressive)

**Interviewer:** *"Build a simple banking system: accounts, deposits, transfers."*
→ **Level 2:** *"Report the top-k accounts by outgoing money."*
→ **Level 3:** *"Support scheduled payments that execute when time advances, and cancellation."*
→ **Level 4:** *"Merge two accounts."* → **Bonus:** *"Balance of an account at a past time."*

### Level 1 semantics
Every method takes an integer timestamp `ts` first; timestamps of successive calls are strictly increasing. Amounts are positive integers.

| method | returns |
|---|---|
| `create_account(ts, id)` | `True`, or `False` if the id already exists |
| `deposit(ts, id, amount)` | the new balance, or `None` if the account does not exist |
| `transfer(ts, source, target, amount)` | the **source's** new balance, or `None` if either account is missing, `source == target`, or the source's balance $<$ amount (a balance equal to the amount is enough) |

**Invariant (B1):** money is conserved by transfers: $\sum$ balances changes only by deposits (and, later, executed payments). A failed operation changes **nothing**: validate everything first, then mutate.

### Level 2: top spenders
`top_spenders(ts, n)` returns up to $n$ pairs `(id, outgoing)` where *outgoing* is the total amount the account has sent by **successful** transfers (and, from Level 3, executed payments). Order: outgoing **descending**, ties by id **ascending**. Every existing account is included, even with outgoing 0. Complexity: $O(A\log A)$ by sorting $A$ accounts, or $O(A\log n)$ with `heapq.nsmallest(n, ..., key=lambda x: (-out, id))`. The tie-break must be written down, otherwise two correct implementations disagree.

### Level 3: scheduled payments
`schedule_payment(ts, id, amount, delay)` (delay $\ge 1$) registers a payment **due at** $ts+\text{delay}$ and returns its id `"payment1"`, `"payment2"`, ... (a bank-wide counter incremented by each **successful** call), or `None` if the account does not exist. `cancel_payment(ts, id, payment_id)` returns `True` iff that payment is still pending **and** belongs to that account.

**Processing rule (event order).** At the **start** of every operation with timestamp $t$, all pending payments with due time $\le t$ are executed, in order of (due time, creation order). Executing a payment withdraws the amount if the balance is sufficient (it then counts as outgoing); otherwise the payment is **skipped** and discarded. Consequences worth stating:
1. A payment due at $t$ executes **before** the operation at $t$: `cancel_payment` at its due time returns `False`.
2. Two payments due at the same time execute in creation order; the first can make the second fail.
3. With a min-heap keyed by `(due, creation_seq)`, processing $m$ due payments costs $O(m\log P)$; cancellation marks the payment cancelled in a dict ($O(1)$) and the heap entry is skipped when popped (lazy deletion).

### Level 4: merge
`merge_accounts(ts, id1, id2)` merges account 2 into account 1 and returns `True` (`False` if the ids are equal or either is missing). Afterwards: balance$_1$ += balance$_2$; outgoing$_1$ += outgoing$_2$; account 2's pending payments now belong to account 1 (same ids and due times; cancel them via account 1); account 2 no longer exists (operations on it fail), and the id may be created again as a brand-new account with zero balance and zero outgoing.

### Bonus: balance history
`get_balance(ts, id, time_at)` (with `time_at` $\le$ `ts`) returns the account's balance at time `time_at`, i.e. after all operations with timestamp $\le$ `time_at` **and all scheduled payments with due time $\le$ `time_at`**, or `None` if the account did not exist then (not created yet, or merged away). Note the subtlety: a payment is processed lazily at the next operation, but semantically it happens at its **due time**, so the history entry is recorded at the due time. By the processing rule all due times processed at operation $t$ lie in (previous operation's timestamp, $t$], so histories stay sorted and `bisect` works: $O(\log h)$ per query.

🗣️ **How to say it in the interview**
> "Every public method starts by processing the payments that are due at or before its timestamp, in due-time then creation order, so there's exactly one place where time advances. Failed operations validate everything before mutating, so they never leave partial state. For top spenders the tie-break is by id ascending; I'll sort by the key (minus outgoing, id). For the balance history I record each change at the time it semantically happens, which for a scheduled payment is its due time, so a bisect over each account's history answers point-in-time queries."
'''),
    ex(r'''
class BankL1:
    """Bank, Level 1. Every call takes an int timestamp ts (strictly increasing across calls).
    Amounts are positive ints. Failed operations change nothing.

    create_account(ts, account_id) -> bool        False if the id already exists
    deposit(ts, account_id, amount) -> int | None new balance; None if the account does not exist
    transfer(ts, source_id, target_id, amount) -> int | None
        Move money; return the SOURCE's new balance. None if either account is missing,
        source_id == target_id, or the source balance < amount.
    """

    def __init__(self):
        # TODO
        pass

    def create_account(self, ts, account_id):
        raise NotImplementedError

    def deposit(self, ts, account_id, amount):
        raise NotImplementedError

    def transfer(self, ts, source_id, target_id, amount):
        raise NotImplementedError
''', r'''
class BankL1:
    """Bank Level 1 (see stub docstring). `_before(ts)` and `_set_balance` are extension hooks."""

    def __init__(self):
        self._balance = {}

    def _before(self, ts):
        """Called at the start of every public operation (Level 3 processes payments here)."""

    def _set_balance(self, account_id, value, t):
        """Single place where balances change (the history bonus records them here)."""
        if value is None:
            del self._balance[account_id]
        else:
            self._balance[account_id] = value

    def create_account(self, ts, account_id):
        self._before(ts)
        if account_id in self._balance:
            return False
        self._set_balance(account_id, 0, ts)
        return True

    def deposit(self, ts, account_id, amount):
        self._before(ts)
        if account_id not in self._balance:
            return None
        self._set_balance(account_id, self._balance[account_id] + amount, ts)
        return self._balance[account_id]

    def _do_transfer(self, ts, source_id, target_id, amount):
        if (source_id == target_id or source_id not in self._balance
                or target_id not in self._balance or self._balance[source_id] < amount):
            return None
        self._set_balance(source_id, self._balance[source_id] - amount, ts)
        self._set_balance(target_id, self._balance[target_id] + amount, ts)
        return self._balance[source_id]

    def transfer(self, ts, source_id, target_id, amount):
        self._before(ts)
        return self._do_transfer(ts, source_id, target_id, amount)
'''),
    code(r'''
# tests
def check_bank_l1(cls):
    b = cls()
    assert yes(b.create_account(1, "alice")) and no(b.create_account(2, "alice"))
    assert yes(b.create_account(3, "bob"))
    assert b.deposit(4, "alice", 100) == 100 and b.deposit(5, "alice", 50) == 150
    assert b.deposit(6, "carol", 10) is None
    assert b.transfer(7, "alice", "bob", 40) == 110
    assert b.transfer(8, "bob", "alice", 41) is None             # insufficient funds
    assert b.transfer(9, "bob", "alice", 40) == 0                # exactly the balance is allowed
    assert b.transfer(10, "alice", "alice", 1) is None           # same account
    assert b.transfer(11, "alice", "zed", 1) is None and b.transfer(12, "zed", "alice", 1) is None
    assert b.deposit(13, "bob", 5) == 5 and b.deposit(14, "alice", 1) == 151   # failed ops changed nothing
    assert cls().deposit(1, "alice", 1) is None

check_bank_l1(BankL1)
print("✅ BankL1")
'''),
    ex(r'''
class BankL2(BankL1):
    """Level 2 = Level 1 plus:

    top_spenders(ts, n) -> list[tuple[str, int]]
        Up to n pairs (account_id, outgoing) over ALL existing accounts, where outgoing is the
        total amount sent by successful transfers. Sorted by outgoing descending, then
        account_id ascending.
    """

    def top_spenders(self, ts, n):
        raise NotImplementedError
''', r'''
class BankL2(BankL1):
    """Level 2: outgoing totals and top spenders (see stub docstring)."""

    def __init__(self):
        super().__init__()
        self._outgoing = defaultdict(int)

    def _do_transfer(self, ts, source_id, target_id, amount):
        result = super()._do_transfer(ts, source_id, target_id, amount)
        if result is not None:
            self._outgoing[source_id] += amount
        return result

    def top_spenders(self, ts, n):
        self._before(ts)
        rows = [(acc, self._outgoing.get(acc, 0)) for acc in self._balance]
        return heapq.nsmallest(n, rows, key=lambda r: (-r[1], r[0]))
'''),
    code(r'''
# tests
def check_bank_l2(cls):
    check_bank_l1(cls)
    b = cls()
    for t, acc in enumerate(["d", "a", "c", "b"], start=1):
        b.create_account(t, acc)
    b.deposit(5, "a", 100); b.deposit(6, "c", 100)
    b.transfer(7, "a", "b", 30); b.transfer(8, "c", "a", 50); b.transfer(9, "b", "c", 30)
    b.transfer(10, "b", "c", 1000)                                 # failed: not counted
    assert pairs(b.top_spenders(11, 3)) == [("c", 50), ("a", 30), ("b", 30)]   # tie a/b by id
    assert pairs(b.top_spenders(12, 10)) == [("c", 50), ("a", 30), ("b", 30), ("d", 0)]
    assert pairs(b.top_spenders(13, 0)) == []
    assert pairs(cls().top_spenders(1, 5)) == []

check_bank_l2(BankL2)
print("✅ BankL2")
'''),
    ex(r'''
class BankL3(BankL2):
    """Level 3 = Level 2 plus scheduled payments.

    schedule_payment(ts, account_id, amount, delay) -> str | None
        delay >= 1. Registers a payment due at ts + delay; returns "payment1", "payment2", ...
        (bank-wide counter, incremented only by successful calls); None if no such account.
    cancel_payment(ts, account_id, payment_id) -> bool
        True iff the payment is still pending and belongs to account_id (it is then cancelled).
    Processing rule: at the START of EVERY operation with timestamp t (all methods, including
    top_spenders and cancel_payment), all pending payments with due time <= t are executed in
    order of (due time, creation order). A payment executes if the balance >= amount (the amount
    is withdrawn and counts as outgoing for top_spenders); otherwise it is skipped and discarded.
    """

    def schedule_payment(self, ts, account_id, amount, delay):
        raise NotImplementedError

    def cancel_payment(self, ts, account_id, payment_id):
        raise NotImplementedError
''', r'''
class BankL3(BankL2):
    """Level 3: scheduled payments with lazy, ordered processing (see stub docstring)."""

    def __init__(self):
        super().__init__()
        self._pending = {}       # payment_id -> [account_id, amount]
        self._heap = []          # (due, creation_seq, payment_id)
        self._n_payments = 0

    def _before(self, ts):
        while self._heap and self._heap[0][0] <= ts:
            due, _, pid = heapq.heappop(self._heap)
            payment = self._pending.pop(pid, None)
            if payment is None:                       # cancelled
                continue
            acc, amount = payment
            if acc in self._balance and self._balance[acc] >= amount:
                self._set_balance(acc, self._balance[acc] - amount, due)
                self._outgoing[acc] += amount

    def schedule_payment(self, ts, account_id, amount, delay):
        self._before(ts)
        if account_id not in self._balance:
            return None
        self._n_payments += 1
        pid = f"payment{self._n_payments}"
        self._pending[pid] = [account_id, amount]
        heapq.heappush(self._heap, (ts + delay, self._n_payments, pid))
        return pid

    def cancel_payment(self, ts, account_id, payment_id):
        self._before(ts)
        payment = self._pending.get(payment_id)
        if payment is None or payment[0] != account_id:
            return False
        del self._pending[payment_id]
        return True
'''),
    code(r'''
# tests
def check_bank_l3(cls):
    check_bank_l2(cls)
    b = cls()
    b.create_account(1, "a"); b.deposit(2, "a", 100); b.create_account(3, "b")
    assert b.schedule_payment(4, "a", 30, 3) == "payment1"        # due 7
    assert b.schedule_payment(5, "a", 200, 1) == "payment2"       # due 6, will be skipped
    assert b.schedule_payment(6, "zz", 1, 1) is None              # no counter increment
    assert b.deposit(7, "b", 1) == 1                              # payment1 runs first (due 7)
    assert pairs(b.top_spenders(8, 2)) == [("a", 30), ("b", 0)]
    assert b.deposit(9, "a", 1) == 71
    assert b.schedule_payment(10, "a", 10, 5) == "payment3"       # due 15
    assert no(b.cancel_payment(11, "b", "payment3"))              # wrong account
    assert yes(b.cancel_payment(12, "a", "payment3"))
    assert no(b.cancel_payment(13, "a", "payment3"))              # already cancelled
    assert no(b.cancel_payment(14, "a", "payment1"))              # already executed
    assert no(b.cancel_payment(15, "a", "payment2"))            # skipped
    assert b.deposit(16, "a", 1) == 72                            # payment3 did not run
    assert b.schedule_payment(17, "a", 50, 3) == "payment4"       # due 20
    assert b.schedule_payment(18, "a", 30, 2) == "payment5"       # due 20, created later
    assert b.deposit(21, "a", 1) == 23                            # 72-50 = 22 < 30: payment5 skipped
    assert pairs(b.top_spenders(22, 1)) == [("a", 80)]
    assert b.schedule_payment(23, "a", 5, 2) == "payment6"        # due 25
    assert no(b.cancel_payment(25, "a", "payment6"))              # executed at 25 before the cancel
    assert b.deposit(26, "a", 1) == 19
    b.schedule_payment(27, "a", 19, 1)                            # due 28 ...
    assert b.transfer(28, "a", "b", 1) is None                    # ... runs before the transfer

check_bank_l3(BankL3)
print("✅ BankL3")
'''),
    ex(r'''
class BankL4(BankL3):
    """Level 4 = Level 3 plus:

    merge_accounts(ts, account_id_1, account_id_2) -> bool
        Merge account 2 into account 1. False if the ids are equal or either account is missing.
        balance_1 += balance_2; outgoing_1 += outgoing_2; account 2's pending payments now belong
        to account 1 (same ids and due times); account 2 stops existing (operations on it fail),
        and its id can later be created again as a new account with zero balance and outgoing.
    (Due payments are processed first, as for every operation.)
    """

    def merge_accounts(self, ts, account_id_1, account_id_2):
        raise NotImplementedError
''', r'''
class BankL4(BankL3):
    """Level 4: account merge (see stub docstring)."""

    def merge_accounts(self, ts, account_id_1, account_id_2):
        self._before(ts)
        if (account_id_1 == account_id_2 or account_id_1 not in self._balance
                or account_id_2 not in self._balance):
            return False
        merged = self._balance[account_id_1] + self._balance[account_id_2]
        self._set_balance(account_id_1, merged, ts)
        self._set_balance(account_id_2, None, ts)
        self._outgoing[account_id_1] += self._outgoing.pop(account_id_2, 0)
        for payment in self._pending.values():
            if payment[0] == account_id_2:
                payment[0] = account_id_1
        return True
'''),
    code(r'''
# tests
def check_bank_l4(cls):
    check_bank_l3(cls)
    b = cls()
    for t, acc in enumerate(["a", "b", "c"], start=1):
        b.create_account(t, acc)
    b.deposit(4, "a", 100); b.deposit(5, "b", 50)
    b.transfer(6, "b", "c", 20); b.transfer(7, "a", "c", 10)       # out: a 10, b 20
    assert b.schedule_payment(8, "b", 5, 10) == "payment1"         # due 18
    assert b.schedule_payment(9, "b", 7, 20) == "payment2"         # due 29
    assert no(b.merge_accounts(10, "a", "a")) and no(b.merge_accounts(11, "a", "zz"))
    assert no(b.merge_accounts(12, "zz", "a"))
    assert yes(b.merge_accounts(13, "a", "b"))
    assert pairs(b.top_spenders(14, 5)) == [("a", 30), ("c", 0)]   # balances: a 120, c 30
    assert b.deposit(15, "b", 1) is None and b.transfer(16, "c", "b", 1) is None
    assert no(b.cancel_payment(17, "b", "payment1"))               # b no longer exists
    assert b.deposit(19, "a", 1) == 116                            # payment1 ran from a at 18
    assert yes(b.cancel_payment(20, "a", "payment2"))              # moved to a
    assert yes(b.create_account(21, "b")) and b.deposit(22, "b", 7) == 7
    assert pairs(b.top_spenders(23, 5)) == [("a", 35), ("b", 0), ("c", 0)]
    assert b.deposit(30, "a", 1) == 117                            # payment2 was cancelled

check_bank_l4(BankL4)
print("✅ BankL4")
'''),
    ex(r'''
class BankWithHistory(BankL4):
    """Bonus level = Level 4 plus:

    get_balance(ts, account_id, time_at) -> int | None      (time_at <= ts)
        The balance at time time_at: after all operations with timestamp <= time_at AND all
        scheduled payments with due time <= time_at (a payment happens at its DUE time, even
        though it is processed at the next operation). None if the account did not exist at
        time_at (not yet created, or merged away and not re-created by then).
        Like every operation, it first processes payments due at or before ts.
    """

    def get_balance(self, ts, account_id, time_at):
        raise NotImplementedError
''', r'''
class BankWithHistory(BankL4):
    """Balance history per account id, queried with bisect (see stub docstring)."""

    def __init__(self):
        super().__init__()
        self._hist = defaultdict(lambda: ([], []))     # id -> (times, balances or None)

    def _set_balance(self, account_id, value, t):
        super()._set_balance(account_id, value, t)
        times, values = self._hist[account_id]
        times.append(t)
        values.append(value)

    def get_balance(self, ts, account_id, time_at):
        self._before(ts)
        if account_id not in self._hist:
            return None
        times, values = self._hist[account_id]
        i = bisect.bisect_right(times, time_at) - 1
        return values[i] if i >= 0 else None
'''),
    code(r'''
# tests
check_bank_l4(BankWithHistory)                                    # regression
b = BankWithHistory()
b.create_account(1, "a"); b.deposit(2, "a", 100)
b.schedule_payment(3, "a", 30, 4)                                 # due 7
b.create_account(5, "b"); b.transfer(6, "a", "b", 10)              # a: 90
assert b.get_balance(10, "a", 0) is None                          # before creation
assert b.get_balance(11, "a", 1) == 0 and b.get_balance(12, "a", 2) == 100
assert b.get_balance(13, "a", 6) == 90
assert b.get_balance(14, "a", 7) == 60                            # payment at its due time 7
assert b.get_balance(15, "b", 4) is None and b.get_balance(16, "b", 5) == 0
assert b.get_balance(17, "b", 16) == 10
assert yes(b.merge_accounts(18, "a", "b"))
assert b.get_balance(19, "b", 17) == 10 and b.get_balance(20, "b", 18) is None
assert b.get_balance(21, "a", 18) == 70 and b.get_balance(22, "a", 17) == 60
assert yes(b.create_account(23, "b"))
assert b.get_balance(24, "b", 23) == 0 and b.get_balance(25, "b", 20) is None
b.schedule_payment(26, "a", 5, 2)                                 # due 28, processed by the next call
assert b.get_balance(30, "a", 27) == 70 and b.get_balance(31, "a", 28) == 65
assert b.get_balance(32, "zz", 5) is None
print("✅ BankWithHistory")
'''),
    md(r'''
### ⚠️ Common pitfalls (bank)
- Mutating before validating: a transfer that debits the source and then finds the target missing.
- `balance <= amount` vs `balance < amount` for "insufficient funds" (equal is enough).
- Counting deposits or failed transfers as outgoing; forgetting executed payments.
- Unstated tie-breaking in `top_spenders` (dict order is insertion order, not id order).
- Processing payments only in some methods (e.g. not in `top_spenders` or `cancel_payment`), so results depend on which method happens to be called.
- Executing due payments in heap order without the creation sequence as tie-breaker (two payments with the same due time).
- After a merge: forgetting the merged account's pending payments or outgoing total, or keeping its outgoing when the id is re-created.
- Balance history recorded at the processing time instead of the due time of a payment.
'''),

    # ------------------------------------------------------------------ 5. TESTING
    md(r'''
## 5 · Testing under time pressure: differential testing

**Interviewer:** *"How do you know your LRU cache is correct?"*

Hand-written examples catch the cases you thought of. **Differential testing** catches the ones you did not:
1. Write a **reference model** that is obviously correct and slow (a list instead of a linked list, a full copy instead of an overlay, a linear scan instead of a heap). It takes two minutes because performance does not matter.
2. Generate random sequences of operations from a **small domain** (5–8 keys, capacities 0–3, small time steps), so collisions, evictions and boundaries happen constantly.
3. Run each sequence on both and compare **every** observable result. On the first mismatch, return the sequence: a reproducible counterexample.
4. Shrink it (the shortest failing prefix is already a big help) and turn it into a hand-written regression test.

Why small domains? With 5 keys and capacity 2, almost every operation is a hit, a miss after eviction, or an update, which is exactly where bugs live. With 10⁶ keys almost every `get` misses and nothing interesting is tested.

The random tests in §2–§3 used this idea. Now write the harness yourself.

🗣️ **How to say it in the interview**
> "Besides the examples, I'll write a ten-line list-based LRU that's obviously correct and compare it with the fast one on a few thousand random operations over five keys, checking every return value and the size after every step. If they disagree I get the exact failing sequence, which I'll keep as a regression test."
'''),
    ex(r'''
def find_counterexample(make_impl, make_ref, n_trials=300, max_ops=25, rng=None):
    """Differential tester for objects with the LRU interface get(key) / put(key, value) / len().

    For each of n_trials trials: pick a capacity in {0, 1, 2, 3}, create impl = make_impl(capacity)
    and ref = make_ref(capacity), then apply up to max_ops random operations, each either
    ("put", key, value) or ("get", key), with keys from range(5) and int values.
    After every operation compare the observation: the return value of get, and len() of both
    objects after every operation. On the first mismatch return (capacity, ops) where ops is the
    list of operations of that trial up to and including the failing one (as tuples above).
    Return None if no mismatch is found.
    rng: numpy.random.Generator for all randomness (None -> np.random.default_rng(0))."""
    # TODO
    raise NotImplementedError
''', r'''
def find_counterexample(make_impl, make_ref, n_trials=300, max_ops=25, rng=None):
    """Random differential testing with the failing prefix returned (see stub docstring)."""
    rng = np.random.default_rng(0) if rng is None else rng
    for _ in range(n_trials):
        capacity = int(rng.integers(0, 4))
        impl, ref = make_impl(capacity), make_ref(capacity)
        ops = []
        for _ in range(max_ops):
            key = int(rng.integers(5))
            if rng.random() < 0.5:
                op = ("put", key, int(rng.integers(100)))
                impl.put(key, op[2]); ref.put(key, op[2])
                same = True
            else:
                op = ("get", key)
                same = impl.get(key) == ref.get(key)
            ops.append(op)
            if not same or len(impl) != len(ref):
                return capacity, ops
    return None
'''),
    code(r'''
# tests: correct implementations give None; buggy ones give a counterexample that really fails
def replay_differs(make_impl, make_ref, capacity, ops):
    impl, ref = make_impl(capacity), make_ref(capacity)
    for op in ops:
        if op[0] == "put":
            impl.put(op[1], op[2]); ref.put(op[1], op[2]); same = True
        else:
            same = impl.get(op[1]) == ref.get(op[1])
        if not same or len(impl) != len(ref):
            return True
    return False

class GoodODLRU:                                   # correct; base for the buggy variants
    def __init__(self, capacity):
        self.capacity, self.d = capacity, OrderedDict()
    def get(self, key):
        if key in self.d:
            self.d.move_to_end(key); return self.d[key]
        return None
    def put(self, key, value):
        if self.capacity == 0: return
        if key not in self.d and len(self.d) == self.capacity:
            self.d.popitem(last=False)
        self.d[key] = value; self.d.move_to_end(key)
    def __len__(self):
        return len(self.d)

class NoRefreshLRU(GoodODLRU):                     # bug: get does not update recency
    def get(self, key):
        return self.d.get(key)

class StaleLRU(GoodODLRU):                         # bug: evicts the MOST recently used key
    def put(self, key, value):
        if self.capacity == 0: return
        if key not in self.d and len(self.d) == self.capacity:
            self.d.popitem(last=True)
        self.d[key] = value; self.d.move_to_end(key)

class OffByOneLRU(GoodODLRU):                      # bug: allows capacity + 1 entries
    def put(self, key, value):
        if self.capacity == 0: return
        self.d[key] = value; self.d.move_to_end(key)
        if len(self.d) > self.capacity + 1:
            self.d.popitem(last=False)

assert find_counterexample(LRUCache, ListLRU, rng=np.random.default_rng(0)) is None
assert find_counterexample(LRUCacheOD, ListLRU, rng=np.random.default_rng(1)) is None
assert find_counterexample(GoodODLRU, ListLRU, rng=np.random.default_rng(2)) is None
for bug in (NoRefreshLRU, StaleLRU, OffByOneLRU):
    found = find_counterexample(bug, ListLRU, rng=np.random.default_rng(0))
    assert found is not None, f"{bug.__name__} not caught"
    cap, ops = found
    assert 1 <= len(ops) <= 25 and replay_differs(bug, ListLRU, cap, ops)
    assert not replay_differs(bug, ListLRU, cap, ops[:-1]), "return the prefix up to the FIRST mismatch"
print("✅ find_counterexample  (OffByOneLRU caught at capacity %d after %d ops)" % (cap, len(ops)))
'''),
    md(r'''
### Summary: semantics, invariants and costs

| System | Key invariant | Costs |
|---|---|---|
| DB L1–L2 | no empty record dict | set/get/delete $O(1)$; scan $O(F\log F)$ |
| DB L3 (TTL) | alive at $t$ ⇔ $t < $ expiry (half-open $[ts, ts+ttl)$) | as L2 |
| DB L4 (history) | per-field write history sorted by time | writes $O(1)$; `get_at` $O(\log h)$; restore $O(\text{fields})$ |
| Transactions (overlay) | visible = base ⊕ layers, tombstones for deletes | get $O(d)$, commit $O(\lvert\Delta\rvert)$ |
| Transactions (undo log) | live dict = visible state; first write per txn logged | get, count $O(1)$; rollback $O(\lvert\text{log}\rvert)$ |
| LRU | dict keys = list nodes, MRU at head | $O(1)$ |
| TTL-LRU | expired = absent; heap of (expiry, seq, key) | amortised $O(\log n)$ |
| LFU | buckets by count, `min_f` = smallest non-empty | $O(1)$ |
| Bank | one `_before(ts)` processes due payments in (due, seq) order; validate then mutate | ops $O(1)$ + payments $O(m\log P)$; top-k $O(A\log n)$ |
'''),
    md(r'''
## Interview follow-up Q&A

<details><summary>1. Why half-open TTL intervals [ts, ts+ttl)?</summary>

They make the expiry time the first instant the value is gone, so "alive" is a single comparison `t < expiry`, consecutive intervals never overlap, and the length of the interval is exactly `ttl`. With a closed interval, a value set at 10 with ttl 5 would be alive for 6 integer instants, and re-setting it at its expiry time would create an instant where two versions are both "alive". Whatever you choose, state it in the docstring and test the boundary instant.
</details>

<details><summary>2. Lazy expiry vs an eager background sweep: trade-offs?</summary>

Lazy expiry (check on access, purge on touch or from a heap) costs nothing when nobody looks, needs no thread, and is deterministic under an injected clock. Its downside is memory: expired entries stay until touched, so many systems combine it with a periodic sampled sweep. An eager sweep needs a timer thread and locking, and makes tests depend on wall-clock time.
</details>

<details><summary>3. How would you make the database thread-safe?</summary>

Simplest: one lock around every public method (coarse-grained; correct, and the methods are short). Finer: a lock per key (striped locks), with a fixed lock order for multi-key operations to avoid deadlock. Readers-writer locks help when reads dominate. For the history design, appends to different keys are independent, and point-in-time reads of the past do not conflict with new writes at all (the past is immutable), which is the idea behind MVCC.
</details>

<details><summary>4. Overlay stack or undo log for transactions?</summary>

Overlays make `begin`/`rollback` O(1) and keep the committed store untouched until the outermost commit, but reads cost O(depth). The undo log makes reads O(1) and supports O(1) aggregate queries (count) because the live dict is always the visible state, but rollback costs O(changes). Real databases use logs (write-ahead logs for durability, undo logs for rollback) and MVCC snapshots for isolation.
</details>

<details><summary>5. Why does an LRU cache need a doubly-linked list and not a singly-linked one?</summary>

To unlink a node found through the dict you must update its predecessor's `next` pointer; a singly-linked list only lets you find the predecessor by walking from the head, O(n). (A trick stores the predecessor in the dict instead, but it complicates every update.) `OrderedDict` is a dict plus a doubly-linked list for exactly this reason.
</details>

<details><summary>6. LRU vs LFU: when is each better?</summary>

LRU adapts quickly to changes in the working set but is polluted by one-off scans (a large scan evicts everything hot). LFU protects frequently used items but adapts slowly and keeps once-popular items forever unless counts decay. Practical caches use hybrids: segmented LRU, ARC, TinyLFU (admission by approximate frequency, eviction by LRU).
</details>

<details><summary>7. How would `top_spenders` scale to millions of accounts queried often?</summary>

Sorting is O(A log A) per query. Keep the accounts in an ordered structure keyed by (−outgoing, id) (a balanced tree or skip list, e.g. `sortedcontainers.SortedList`): each transfer removes and re-inserts one key in O(log A), and top-n is O(n). If n is fixed and small and outgoing only grows, a bounded heap with lazy invalidation also works.
</details>

<details><summary>8. What changes if operations can arrive out of timestamp order?</summary>

Assumption A1 breaks: histories are no longer append-only (insert with `bisect.insort`, O(h)), a late write may change the result of a read that was already answered, and lazy payment processing can no longer assume that all due payments come before the current operation. Real systems either buffer and reorder within a watermark (stream processing) or attach logical timestamps and resolve conflicts explicitly. In an interview, ask; if the answer is "in order", say that you rely on it.
</details>

<details><summary>9. How do you structure 60 minutes for a 4-level problem?</summary>

About 5 minutes reading and writing the semantics of Level 1–2 into docstrings; 10 minutes Level 1 + tests; 10 minutes Level 2; 15 minutes Level 3; 15 minutes Level 4; 5 minutes buffer. Commit to a representation that Level 3–4 will need if it is cheap (e.g. a single `_alive` helper, a single `_before(ts)` hook). Never move on with failing tests; a correct Level 3 beats a broken Level 4.
</details>

<details><summary>10. What makes code "clean" in this round?</summary>

Small methods that each validate, then mutate, then return; one helper per concept (alive check, event processing, balance change); invariants written next to the data structure; no duplicated parsing or formatting logic (a single dispatcher); explicit return values for every failure case; and tests that call only the public interface, so a refactor (e.g. current state → history in Level 4) does not require rewriting them.
</details>
'''),
]
