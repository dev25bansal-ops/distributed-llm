"""Regression guard: no ``X.py`` module may be shadowed by an ``X/`` package.

Python's import machinery gives a package directory (``X/__init__.py``)
priority over a sibling module file (``X.py``) on the same search path.  The
``X.py`` file still sits in the tree, still gets edited, still gets linted and
type-checked -- and never runs.  That is how the ``distllm/core/dp_inference.py``
monolith (1,018 lines) diverged from the live ``dp_inference/`` package and how
``distllm/dist/privacy.py`` lingered next to ``distllm/dist/privacy/`` after the
package absorbed it.

This guard walks ``src/`` (and the standalone SDK tree at ``sdk/src/``) and
fails if any ``X.py`` has a same-named sibling directory containing
``__init__.py``.  Either delete the shadowed module or move its content into
the package.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Package roots to scan.  ``integrations/`` is deliberately excluded: those
# are independent sub-projects with their own src/ layouts, several of which
# vendor their own package trees and are not on the distllm import path.
PACKAGE_ROOTS = [
    REPO_ROOT / "src",
    REPO_ROOT / "sdk" / "src",
]


def find_shadowed_modules(root: Path) -> list[tuple[Path, Path]]:
    """Return (module_file, package_dir) pairs where X.py meets X/__init__.py."""
    collisions: list[tuple[Path, Path]] = []
    if not root.exists():
        return collisions
    for py_file in sorted(root.rglob("*.py")):
        if py_file.name == "__init__.py":
            continue
        package_dir = py_file.with_suffix("")
        if package_dir.is_dir() and (package_dir / "__init__.py").exists():
            collisions.append((py_file, package_dir))
    return collisions


def test_no_module_shadowed_by_package_under_src():
    """``X.py`` must never coexist with ``X/__init__.py`` under a package root."""
    offenders: list[str] = []
    for root in PACKAGE_ROOTS:
        for py_file, package_dir in find_shadowed_modules(root):
            offenders.append(
                f"{py_file.relative_to(REPO_ROOT)} is shadowed by "
                f"{package_dir.relative_to(REPO_ROOT)}/__init__.py"
            )
    assert not offenders, (
        "A module file is shadowed by a same-named package directory "
        "(python imports the package; the .py file is dead code that still "
        "drifts):\n  " + "\n  ".join(offenders) + "\n"
        "Fix: delete the shadowed .py file, or move its content into the package."
    )


def test_guard_itself_detects_a_collision(tmp_path):
    """Self-test: the scanner reports a planted X.py + X/__init__.py pair."""
    (tmp_path / "widget").mkdir()
    (tmp_path / "widget" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "widget.py").write_text("", encoding="utf-8")
    (tmp_path / "ok_module.py").write_text("", encoding="utf-8")
    (tmp_path / "ok_pkg").mkdir()
    (tmp_path / "ok_pkg" / "__init__.py").write_text("", encoding="utf-8")

    hits = find_shadowed_modules(tmp_path)
    assert [p.name for p, _ in hits] == ["widget.py"]


def test_guard_ignores_module_without_package_init(tmp_path):
    """A same-named directory without __init__.py is not an import shadow."""
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes.py").write_text("", encoding="utf-8")
    assert find_shadowed_modules(tmp_path) == []
