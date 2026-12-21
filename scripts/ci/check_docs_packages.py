"""Verify package references in repo markdown name real `src/distllm` packages.

The §7.2 docs-honesty backlog found docs claiming a package the tree does not
contain: docs/MARKETING.md said the billing data model's "actual
implementation is in src/distllm/billing/" — and there has never been a
src/distllm/billing/ directory (usage metering lives in
src/distllm/core/usage_meter.py + src/distllm/core/metering.py instead). This
script parses repo markdown, extracts the package a reference names, and fails
when src/distllm/<pkg> does not exist as a directory, a .py module, or a .pyi
stub.

Three reference forms are extracted:

1. Path references ``src/distllm/<pkg>`` (backslashes accepted too), anywhere
   in the doc — fenced code, inline code, or prose.
2. Dotted import-style references ``distllm.<pkg>`` (and longer chains such
   as ``distllm.core.metering``). Only the first segment is checked. Tokens
   whose first segment is not a lowercase snake_case identifier are python
   attributes/types or settings names, not package claims, and are skipped by
   shape: dunders (``distllm.__file__``), camelCase VS Code setting keys and
   command ids (``distllm.apiUrl``), Go SDK type names (``distllm.ChatRequest``).
3. Backticked package-root-relative paths `` `distllm/<pkg>/...` `` (inline
   spans only; fenced blocks also hold Docker image names like
   ``distllm/worker-agent:latest`` and Helm chart refs like ``distllm/distllm``,
   which are not package claims).

Only package-level existence is checked — the backlog item is a
"package-existence check for src/distllm/<pkg> references". Deep paths are
deliberately not resolved: honest docs cite deleted files (docs/api-versioning.md
documents that src/distllm/api/api_versioning.py was deleted in 6cec124) and
CONTRIBUTING.md shows placeholder modules (src/distllm/backends/my_backend.py)
that are instructions, not claims about the tree.

Legit non-package uses of the `distllm.` prefix (the distllm.dev domain, the
distllm.exe console script, VS Code setting keys) are listed with reasons in
ALLOWLIST. References that are genuinely stale but live in files outside the
§7.2 change's scope are pinned per-doc in KNOWN_STALE so the gate starts green
and shows the debt; --strict promotes them to failures once the docs are fixed.
website/ is out of scope for the gate; `--website` prints a non-blocking
report of the same checks over website HTML.

Usage: python scripts/ci/check_docs_packages.py [--docs FILE ...] [--root DIR]
                                                  [--website] [--strict]
"""

from __future__ import annotations

import argparse
import io
import re
import sys
from pathlib import Path

# Trees that describe past audits, future plans, or historical changes —
# their references name a state that never existed or no longer does.
# Kept identical to check_docs_commands.py so the two docs gates agree on
# which trees are in scope.
EXCLUDE_PARTS = (
    "docs/_map/",
    "docs/archive/",
    "CHANGELOG.md",
    "TASKS.md",
    "TASKS-",
    "CLI-ANALYSIS.md",
)

# Form 1: `src/distllm/<pkg>` (also `src\distllm\<pkg>`). Only the first path
# segment is captured — that is the package claim. The lookbehind stops
# mid-identifier matches (`mysrc/distllm`); a `/` before `src` is fine.
SRC_PKG_RE = re.compile(r"(?<![A-Za-z0-9_-])src[/\\]distllm[/\\]([A-Za-z_][A-Za-z0-9_]*)")

# Form 2: `distllm.<pkg>` / `distllm.<pkg>.<sub>...`. Capture the whole dotted
# chain so the finding shows what the doc wrote; only the first segment is
# checked. The lookbehind keeps URL hosts (`cloud.distllm.ai`), email domains
# (`security@distllm.ai`) and path fragments out: there the char before
# `distllm` is `.`, `/` or `@`, and it also cannot be part of a longer
# identifier.
DOTTED_RE = re.compile(r"(?<![A-Za-z0-9_@./\\-])distllm((?:\.[A-Za-z_][A-Za-z0-9_]*)+)")

# Form 3: inline-code package-root-relative paths: `distllm/<pkg>/...`.
INLINE_RE = re.compile(r"`([^`\n]+)`")

_SNAKE_PKG = re.compile(r"^[a-z_][a-z0-9_]*$")
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Tokens that use the `distllm.` prefix for something that is not an
# importable package. Keep this list short; every entry needs a reason.
ALLOWLIST = {
    "distllm.dev": "documentation/website domain (https://distllm.dev), not an importable package",
    "distllm.local": (
        "certificate DNS name in a `distllm security cert create` example "
        "(docs/MIGRATION_v0.3_to_v0.4.md), not a package"
    ),
    "distllm.example.com": (
        "Kubernetes Ingress example host in DEPLOYMENT.md (a hostname, not a package)"
    ),
    "distllm.exe": (
        "installed Windows console-script executable name (READY-FOR-JUPYTER.md), "
        "not an import path"
    ),
    "distllm.model": (
        "VS Code extension setting key (extensions/vscode/package.json "
        "contributes.configuration), not a Python package"
    ),
    "distllm.temperature": (
        "VS Code extension setting key (extensions/vscode/package.json "
        "contributes.configuration), not a Python package"
    ),
}

# Real stale references this checker finds on the current tree, in files a
# §7.2 change may not edit. Keyed by (doc path, token) so each acceptance is
# pinned to one doc; fix the doc and delete the entry rather than adding new
# ones here. Under --strict these count as failures.
KNOWN_STALE = {
    ("FRONTENDS_CLAUDE.md", "src/distllm/ui"): (
        "src/distllm/ui/ was deleted in 50711b1c (retire the standalone UI); "
        "FRONTENDS_CLAUDE.md still lists it as owned frontend code"
    ),
    ("CONTRIBUTING.md", "src/distllm/communication"): (
        "protobuf is generated into src/distllm/dist/ (Makefile `proto` target); "
        "CONTRIBUTING.md's protobuf section still points at src/distllm/communication/"
    ),
}


def _package_exists(src_root: Path, pkg: str) -> bool:
    """True when src/distllm/<pkg> is a package dir, module, or stub file."""
    if (src_root / pkg).is_dir():
        return True
    return (src_root / (pkg + ".py")).is_file() or (src_root / (pkg + ".pyi")).is_file()


def _dotted_pkg(suffix: str) -> str | None:
    """Return the package segment a `distllm.<...>` token claims, if any.

    `suffix` is the captured dotted chain including its leading dot. Shape
    filters drop attribute/type/constant uses that can never be package
    claims: dunder attributes (`distllm.__file__`), camelCase VS Code setting
    keys and command ids (`distllm.apiUrl`, `distllm.refreshStatus`), and Go
    SDK type/constructor names (`distllm.ChatRequest`, `distllm.NewClient`) —
    none of those starts with a lowercase snake_case segment.
    """
    first = suffix.lstrip(".").split(".", 1)[0]
    if first.startswith("__"):
        return None
    if not _SNAKE_PKG.match(first):
        return None
    return first


def _span_pkg(span: str) -> str | None:
    """Return the package a backticked `distllm/<pkg>...` path claims, if any."""
    s = span.strip()
    if not s or "://" in s or any(ch.isspace() for ch in s):
        return None
    if "::" in s:
        s = s.split("::", 1)[0]
    s = re.sub(r":\d+(?:[-,]\d+)*$", "", s)  # drop a trailing :line or :12,34
    if not s.startswith("distllm/"):
        return None
    seg = s[len("distllm/"):].split("/", 1)[0]
    if not _IDENT.match(seg):
        return None
    return seg


def _scan_files(
    files: list[Path],
    src_root: Path,
    exclude_parts: tuple[str, ...],
) -> tuple[int, list[str]]:
    """Return (references_checked, findings) for the given markdown files.

    Each finding is `path:line: `token` (message)`. ALLOWLIST and KNOWN_STALE
    are honoured; the caller decides how to weigh KNOWN_STALE.
    """
    checked = 0
    findings: list[str] = []
    seen: set[tuple[str, int, str]] = set()

    def report(posix: str, line_no: int, token: str, pkg: str, kind: str) -> None:
        if _package_exists(src_root, pkg):
            return
        key = (posix, line_no, token)
        if key in seen:
            return
        seen.add(key)
        if token in ALLOWLIST:
            return
        if (posix, token) in KNOWN_STALE:
            findings.append(f"{posix}:{line_no}: `{token}` (known-stale: {KNOWN_STALE[(posix, token)]})")
            return
        findings.append(f"{posix}:{line_no}: `{token}` (no such {kind} under src/distllm)")

    for f in files:
        posix = f.as_posix()
        if any(part in posix for part in exclude_parts):
            continue
        try:
            text = io.open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        for line_no, line in enumerate(text.splitlines(), 1):
            for m in SRC_PKG_RE.finditer(line):
                checked += 1
                report(posix, line_no, "src/distllm/" + m.group(1), m.group(1), "package")
            for m in DOTTED_RE.finditer(line):
                pkg = _dotted_pkg(m.group(1))
                if pkg is None:
                    continue
                checked += 1
                report(posix, line_no, "distllm." + m.group(1).lstrip("."), pkg, "package")
            for m in INLINE_RE.finditer(line):
                pkg = _span_pkg(m.group(1))
                if pkg is None:
                    continue
                checked += 1
                report(posix, line_no, "distllm/" + pkg, pkg, "package")

    return checked, findings


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docs", nargs="*", default=None)
    ap.add_argument("--root", default=".")
    ap.add_argument(
        "--website",
        action="store_true",
        help="also scan website/**/*.html and print a report (never affects the exit code)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="treat pinned KNOWN_STALE references as failures so the gate can tighten",
    )
    args = ap.parse_args()

    root = Path(args.root)
    src_root = root / "src" / "distllm"
    if not src_root.is_dir():
        print(f"[docs-packages] cannot find src/distllm under {root.resolve()}")
        return 2

    if args.docs:
        doc_files = [Path(p) for p in args.docs]
    else:
        doc_files = sorted(root.glob("docs/**/*.md")) + sorted(root.glob("*.md"))

    checked, findings = _scan_files(doc_files, src_root, EXCLUDE_PARTS)

    if args.strict:
        unresolved = findings
        stale = []
    else:
        stale = [f for f in findings if "(known-stale:" in f]
        unresolved = [f for f in findings if "(known-stale:" not in f]

    summary = f"[docs-packages] checked {checked} references, {len(unresolved)} unresolved"
    if stale:
        summary += f" ({len(stale)} known-stale pinned outside scope)"
    print(summary)
    for u in unresolved:
        print("  " + u)
    for s in stale:
        print("  [pinned] " + s)

    if args.website:
        site_files = sorted(root.glob("website/**/*.html"))
        w_checked, w_findings = _scan_files(site_files, src_root, ())
        w_unresolved = [f for f in w_findings if "(known-stale:" not in f]
        print(
            f"[docs-packages] website report (non-blocking): checked {w_checked} "
            f"references in {len(site_files)} html files, {len(w_unresolved)} findings"
        )
        for f in w_findings:
            print("  [website] " + f)

    return 1 if unresolved else 0


if __name__ == "__main__":
    sys.exit(main())
