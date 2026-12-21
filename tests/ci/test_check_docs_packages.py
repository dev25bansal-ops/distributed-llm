"""Tests for scripts/ci/check_docs_packages.py — the docs package-existence gate.

The §7.2 docs-honesty gate fails when repo markdown names a
``src/distllm/<pkg>`` package (or a ``distllm.<pkg>`` / backticked
``distllm/<pkg>/...`` reference) that does not exist. These tests follow the
repo convention for script tests (see tests/regression_high/test_n8_flaky_ratchet.py):
the script is loaded via importlib for unit-level checks and invoked as a
subprocess for exit-code checks. Synthetic trees are built in ``tmp_path`` and
run with cwd set there (the same way CI runs the script from the repo root),
so no repo state is touched.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKER = REPO_ROOT / "scripts" / "ci" / "check_docs_packages.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_docs_packages", CHECKER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cp = _load_module()


# ---------------------------------------------------------------------------
# Synthetic tree
# ---------------------------------------------------------------------------
@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    """A minimal repo-shaped tree with a few real packages/modules."""
    src = tmp_path / "src" / "distllm"
    (src / "core").mkdir(parents=True)
    (src / "core" / "__init__.py").write_text("", encoding="utf-8")
    (src / "core" / "metering.py").write_text("", encoding="utf-8")
    (src / "api").mkdir()
    (src / "api" / "server.py").write_text("", encoding="utf-8")
    (src / "constants.py").write_text("", encoding="utf-8")
    (src / "sdk.pyi").write_text("", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    return tmp_path


def _write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def _run(root: Path, *extra: str) -> subprocess.CompletedProcess:
    """Run the checker as CI does: as a subprocess from the tree root."""
    return subprocess.run(
        [sys.executable, str(CHECKER), *extra],
        cwd=str(root),
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# Unit-level: package / token resolution helpers
# ---------------------------------------------------------------------------
def test_package_exists_accepts_dir_module_and_stub(fake_root: Path):
    src = fake_root / "src" / "distllm"
    assert cp._package_exists(src, "core") is True
    assert cp._package_exists(src, "constants") is True
    assert cp._package_exists(src, "sdk") is True  # .pyi stub
    assert cp._package_exists(src, "billing") is False


def test_dotted_pkg_shape_filters():
    # real package claims pass through
    assert cp._dotted_pkg(".core") == "core"
    assert cp._dotted_pkg(".core.metering") == "core"
    # attribute / settings / SDK-type shapes are not package claims
    assert cp._dotted_pkg(".__file__") is None
    assert cp._dotted_pkg(".apiUrl") is None
    assert cp._dotted_pkg(".refreshStatus") is None
    assert cp._dotted_pkg(".ChatRequest") is None
    assert cp._dotted_pkg(".NewClient") is None


def test_span_pkg_strips_linenos_and_rejects_non_identifiers():
    assert cp._span_pkg("distllm/core/metering.py") == "core"
    assert cp._span_pkg("distllm/core/metering.py:12") == "core"
    assert cp._span_pkg("distllm/core/metering.py:12,34") == "core"
    assert cp._span_pkg("distllm/worker-agent:latest") is None
    assert cp._span_pkg("https://distllm.dev/docs") is None
    assert cp._span_pkg("src/distllm/core") is None  # form 1, not form 3


# ---------------------------------------------------------------------------
# Exit codes: red on phantom packages
# ---------------------------------------------------------------------------
def test_phantom_src_path_fails(fake_root: Path):
    _write(
        fake_root,
        "docs/MARKETING.md",
        "# Marketing\n\n```python\n# actual implementation is in src/distllm/billing/\n```\n",
    )
    r = _run(fake_root)
    assert r.returncode == 1
    assert "docs/MARKETING.md:4: `src/distllm/billing`" in r.stdout
    assert "no such package under src/distllm" in r.stdout


def test_phantom_dotted_import_fails(fake_root: Path):
    _write(fake_root, "docs/guide.md", "Use `from distllm.billing import Invoice` and `distllm.billing.Invoice`.\n")
    r = _run(fake_root)
    assert r.returncode == 1
    assert "`distllm.billing`" in r.stdout
    assert "`distllm.billing.Invoice`" in r.stdout


def test_phantom_backticked_path_fails(fake_root: Path):
    _write(fake_root, "docs/guide.md", "See `distllm/ghost/foo.py` for details.\n")
    r = _run(fake_root)
    assert r.returncode == 1
    assert "`distllm/ghost`" in r.stdout


def test_backslash_path_form_fails(fake_root: Path):
    _write(fake_root, "docs/guide.md", "Windows: src\\distllm\\billing\\x.py\n")
    r = _run(fake_root)
    assert r.returncode == 1
    assert "src/distllm/billing" in r.stdout


# ---------------------------------------------------------------------------
# Exit codes: green on valid refs and filtered shapes
# ---------------------------------------------------------------------------
def test_valid_references_pass(fake_root: Path):
    _write(
        fake_root,
        "docs/good.md",
        "\n".join(
            [
                "Real path: `src/distllm/core/metering.py`",
                "Real dir: `src/distllm/core/`",
                "Real dotted: `distllm.core.metering`, `distllm.api.server`",
                "Real backticked path: `distllm/api/server.py:10`",
                "Domain: https://cloud.distllm.ai and distllm.dev",
                "Dunder: `distllm.__file__`",
                "VS Code keys: `distllm.apiUrl`, `distllm.maxTokens`",
                "Go SDK types: `distllm.ChatRequest`, `distllm.NewClient`",
                "Hostname example: distllm.example.com",
            ]
        ),
    )
    r = _run(fake_root)
    assert r.returncode == 0, r.stdout
    assert "0 unresolved" in r.stdout


def test_excluded_trees_are_skipped(fake_root: Path):
    _write(fake_root, "docs/_map/Audit.md", "phantom: src/distllm/billing/\n")
    _write(fake_root, "CHANGELOG.md", "phantom: distllm.billing\n")
    _write(fake_root, "docs/archive/old.md", "`distllm/ghost/x.py`\n")
    r = _run(fake_root)
    assert r.returncode == 0, r.stdout


def test_missing_src_tree_exits_2(tmp_path: Path):
    r = _run(tmp_path)
    assert r.returncode == 2


# ---------------------------------------------------------------------------
# KNOWN_STALE pinning and --strict
# ---------------------------------------------------------------------------
def test_known_stale_pin_and_strict_promotion(fake_root: Path, monkeypatch, capsys):
    _write(fake_root, "docs/x.md", "see `src/distllm/ui/` for templates\n")
    monkeypatch.chdir(fake_root)
    monkeypatch.setattr(cp, "KNOWN_STALE", {("docs/x.md", "src/distllm/ui"): "deleted in 50711b1c"})
    monkeypatch.setattr(sys, "argv", ["check_docs_packages.py"])
    assert cp.main() == 0
    out = capsys.readouterr().out
    assert "[pinned]" in out and "known-stale" in out

    monkeypatch.setattr(sys, "argv", ["check_docs_packages.py", "--strict"])
    assert cp.main() == 1
    out = capsys.readouterr().out
    assert "src/distllm/ui" in out


# ---------------------------------------------------------------------------
# Website report (non-blocking)
# ---------------------------------------------------------------------------
def test_website_report_is_non_blocking(fake_root: Path):
    _write(fake_root, "website/js/app.js", "const x = distllm.phantomweb;\n")
    _write(fake_root, "website/index.html", "<p>distllm.core.metering</p>\n")
    r = _run(fake_root, "--website")
    assert r.returncode == 0, r.stdout  # never affects the exit code
    assert "website report (non-blocking)" in r.stdout
    assert "[website]" in r.stdout and "distllm.phantomweb" in r.stdout


# ---------------------------------------------------------------------------
# Real tree: the gate is green as committed
# ---------------------------------------------------------------------------
def test_real_tree_is_green():
    r = subprocess.run(
        [sys.executable, str(CHECKER)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 unresolved" in r.stdout


def test_real_tree_strict_is_green():
    r = subprocess.run(
        [sys.executable, str(CHECKER), "--strict"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stdout + r.stderr
