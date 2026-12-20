"""Build the practice and solutions notebooks from the chapter sources in src/.

Each chapter source `src/nbXX_name.py` defines CELLS, built with:
    md(text)            markdown cell (same in both versions)
    code(src)           code cell (same in both versions)
    ex(stub, solution)  exercise: the practice notebook gets `stub`, the solutions notebook gets `solution`

The shared test helpers in src/_helpers.py are inserted as a code cell right after each
chapter's title cell, so every notebook is self-contained.

Usage:
    python build.py          # build every chapter
    python build.py nb07     # build only chapters whose source name starts with nb07
Outputs:
    notebooks/XX_name.ipynb            practice version (stubs + tests)
    solutions/XX_name_solutions.ipynb  reference solutions (all tests pass)

Your own work is safe: if you have edited a practice notebook since it was generated,
the fresh version is written next to it as XX_name_NEW.ipynb instead of overwriting it.
"""
import importlib.util
import json
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
NB = ROOT / "notebooks"
SOL = ROOT / "solutions"
HELPERS = (SRC / "_helpers.py").read_text(encoding="utf-8")


def _clean(s: str) -> str:
    s = textwrap.dedent(s)
    return s.strip("\n") + "\n" if s.strip() else ""


def md(text):
    return {"kind": "md", "text": _clean(text)}


def code(src):
    return {"kind": "code", "text": _clean(src)}


def ex(stub, solution):
    return {"kind": "ex", "stub": _clean(stub), "solution": _clean(solution)}


def _lines(s):
    s = s.rstrip("\n")
    parts = s.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def _cell(cell_type, text, idx):
    c = {"cell_type": cell_type, "id": f"c{idx:03d}", "metadata": {}, "source": _lines(text)}
    if cell_type == "code":
        c["execution_count"] = None
        c["outputs"] = []
    return c


def _notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def load_cells(path: Path):
    """Chapter cells with the shared helper cell inserted after the title cell."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("build", sys.modules[__name__])
    spec.loader.exec_module(mod)
    cells = list(mod.CELLS)
    insert_at = 1 if cells and cells[0]["kind"] == "md" else 0
    cells.insert(insert_at, code(HELPERS))
    return cells


def build_one(path: Path):
    cells = load_cells(path)
    ex_cells, sol_cells = [], []
    for i, c in enumerate(cells):
        if c["kind"] == "md":
            ex_cells.append(_cell("markdown", c["text"], i))
            sol_cells.append(_cell("markdown", c["text"], i))
        elif c["kind"] == "code":
            ex_cells.append(_cell("code", c["text"], i))
            sol_cells.append(_cell("code", c["text"], i))
        else:
            ex_cells.append(_cell("code", c["stub"], i))
            sol_cells.append(_cell("code", c["solution"], i))
    name = path.stem[2:]  # nb07_batchnorm_deep_dive -> 07_batchnorm_deep_dive
    NB.mkdir(exist_ok=True)
    SOL.mkdir(exist_ok=True)
    practice = NB / f"{name}.ipynb"
    solution = SOL / f"{name}_solutions.ipynb"
    if practice.exists() and solution.exists() and practice.stat().st_mtime > solution.stat().st_mtime + 5:
        practice = NB / f"{name}_NEW.ipynb"
        print(f"  ! notebooks/{name}.ipynb was edited by you - kept it; wrote the new version to {practice.name}")
    practice.write_text(json.dumps(_notebook(ex_cells), ensure_ascii=False, indent=1), encoding="utf-8")
    solution.write_text(json.dumps(_notebook(sol_cells), ensure_ascii=False, indent=1), encoding="utf-8")
    if practice.name == f"{name}.ipynb":
        t = solution.stat().st_mtime
        os.utime(practice, (t, t))  # same timestamp = "unedited" baseline for the check above
    print(f"built notebooks/{practice.name} + solutions/{solution.name} ({len(cells)} cells)")


def sources(prefix=None):
    files = sorted(SRC.glob("nb*.py"))
    if prefix:
        files = [f for f in files if f.stem.startswith(prefix)]
    return files


if __name__ == "__main__":
    prefix = sys.argv[1] if len(sys.argv) > 1 else None
    for f in sources(prefix):
        build_one(f)
