"""Run every code cell of the SOLUTIONS version of each chapter, in order, in a fresh
namespace per chapter, and stop at the first failure. Also checks that every exercise
stub compiles. Run it from the repository root.

Usage:
    python verify.py          # all chapters
    python verify.py nb07     # only chapters whose source name starts with nb07
"""
import contextlib
import io
import os
import sys
import time
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")
for _s in (sys.stdout, sys.stderr):  # some Windows consoles cannot print emoji
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from build import load_cells, sources  # noqa: E402


def run(path):
    cells = load_cells(path)
    ns = {"__name__": "__main__"}
    buf = io.StringIO()
    t0 = time.time()
    cwd = os.getcwd()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "notebooks"))  # same cwd as Jupyter
    try:
        for i, c in enumerate(cells):
            if c["kind"] == "md":
                continue
            if c["kind"] == "ex":
                compile(c["stub"], f"{path.stem}:cell{i}:stub", "exec")
            src = c["text"] if c["kind"] == "code" else c["solution"]
            src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("%", "!")))
            try:
                with contextlib.redirect_stdout(buf):
                    exec(compile(src, f"{path.stem}:cell{i}", "exec"), ns)
            except Exception:
                print(f"FAIL {path.stem} cell {i}\n----- source -----\n{src}\n----- stdout tail -----\n{buf.getvalue()[-2000:]}")
                traceback.print_exc()
                return False
    finally:
        os.chdir(cwd)
    print(f"PASS {path.stem}  ({time.time() - t0:.1f}s)")
    return True


if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else None
    results = [run(f) for f in sources(prefix)]
    sys.exit(0 if all(results) else 1)
