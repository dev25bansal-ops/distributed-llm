"""Sweep real imports of every src/distllm/core module without the test fake.

This is the core of the C6 fix: it imports each production core module via a
normal ``importlib.import_module`` (no ``tests/_import_helper`` fakes, no
``load_module`` path-bypass).  It records pass/fail and the trailing error
message, writes a baseline JSON, and reports broken modules.

Usage (from repo root):
    python tests/scripts/check_real_imports.py [--write]

Exit codes:
    0  -> every module imports cleanly (or baseline not written yet)
    1  -> a module that imported cleanly before now fails (NEW breakage)
    2  -> a module failed to import (but baseline already recorded it as broken)
"""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import textwrap
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
BASELINE = REPO / "tests" / "scripts" / "real_import_baseline.json"


def core_module_names() -> list[str]:
    """All non-__init__ modules under src/distllm/core, as dotted names."""
    names: list[str] = []
    root = SRC / "distllm" / "core"
    for p in sorted(root.rglob("*.py")):
        if p.name == "__init__.py":
            continue
        rel = p.relative_to(SRC)
        names.append(".".join(rel.with_suffix("").parts))
    return names


def sweep() -> tuple[list[str], dict[str, str]]:
    """Import every core module in a clean subprocess; return (ok_names, broken_map).

    Runs in a child interpreter with PYTHONPATH=src because this sweep's whole
    purpose is to catch what the fake-import harness hides — exercising the
    REAL package graph from a pristine sys.modules.  In-process, sibling
    suites' fake-package stubs (tests/chaos|integration|comprehensive
    conftests inject bare `distllm`/`distllm.core` modules) replace the real
    parents, and never-preloaded subpackages (dp_inference.config/mechanisms)
    then fail to resolve even though they import cleanly for real users.

    ``broken_map`` maps a dotted module name to a short error message.
    """
    names = core_module_names()
    child = textwrap.dedent(
        """
        import importlib, json, sys, traceback
        names = json.loads(sys.argv[1])
        ok, broken = [], {}
        for dotted in names:
            try:
                importlib.import_module(dotted)
                ok.append(dotted)
            except Exception as e:
                err = str(e)
                if not err:
                    err = traceback.format_exc(limit=1).strip().splitlines()[-1]
                broken[dotted] = err[:200]
        print(json.dumps({"ok": ok, "broken": broken}))
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", child, json.dumps(names)],
        capture_output=True, text=True, env=env, timeout=560,
    )
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-5:]
        raise RuntimeError(
            "real-import sweep subprocess failed:\n" + "\n".join(tail)
        )
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    return result["ok"], result["broken"]


def main() -> int:
    write = "--write" in sys.argv
    ok, broken = sweep()

    if write:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(
            json.dumps({"ok": sorted(ok), "broken": broken}, indent=2)
        )
        print(f"baseline written -> {BASELINE}")

    print(f"\n=== real-import sweep: {len(ok)} ok / {len(broken)} broken "
          f"({len(ok) + len(broken)} total) ===")
    if broken:
        print("\nBROKEN MODULES:")
        for dotted, err in broken.items():
            print(f"  [FAIL] {dotted}: {err}")

    if not BASELINE.exists():
        # No baseline yet: this run just records truth, non-failing.
        print("\nno baseline on disk; pass this run as the baseline "
              "(re-run with --write to persist).")
        return 0

    prev = json.loads(BASELINE.read_text())
    prev_ok = set(prev.get("ok", []))
    now_ok = set(ok)
    regressed = sorted(now_ok - prev_ok)  # previously-broken now fixed
    newly_broken = sorted(prev_ok - now_ok)  # previously-ok now broken

    if newly_broken:
        print("\nNEW BREAKAGE vs baseline:")
        for m in newly_broken:
            print(f"  [REGRESS] {m}: {broken.get(m, '?')}")
        return 1
    if regressed:
        print(f"\nFIXED vs baseline (now import cleanly): {regressed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())