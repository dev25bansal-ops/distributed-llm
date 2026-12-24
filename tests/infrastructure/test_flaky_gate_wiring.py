"""Decision pin for the N8 flaky gate: manual-only, NOT wired into CI.

Background (evidence gathered 2026-12-21):
  * ``scripts/ci/flaky_test_collector.py`` writes its JSON at
    ``pytest_sessionfinish`` — one report per pytest process.  CI runs the
    suite CHUNKED per directory (ci.yml / quality-gates.yml / release.yml),
    so no single process's session covers the suite and per-process reports
    would overwrite each other.
  * No ``flaky_baseline.json`` is committed (root or scripts/ci), so the
    ratchet would compare any report against a zeroed baseline.
  * ``pytest.ini`` sets no global ``--reruns``: pytest-rerunfailures only
    retries tests explicitly marked ``@pytest.mark.flaky(...)`` — today just
    the demo test in tests/regression_high/test_n8_flaky_ratchet.py.  So a
    real unmarked flake is a failure, never classified "flaky".
  * No workflow in ``.github/workflows/`` references run_flaky_check.sh,
    flaky_test_ratchet.py, flaky_test_collector.py, --flaky-report, or
    flaky_report.json.

Decision: keep the script as a documented MANUAL-ONLY tool, fix its stale
header (it claimed pytest.ini had ``addopts: --reruns 2`` — false), and pin
that decision here so wiring or un-wiring forces a deliberate test update.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest
import yaml

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
WORKFLOWS_DIR = os.path.join(REPO_ROOT, ".github", "workflows")
RUN_FLAKY = os.path.join(REPO_ROOT, "scripts", "ci", "run_flaky_check.sh")
PYTEST_INI = os.path.join(REPO_ROOT, "pytest.ini")
CI_YML = os.path.join(WORKFLOWS_DIR, "ci.yml")

# Any of these strings anywhere in a workflow means the gate got wired.
_WIRING_MARKERS = (
    "run_flaky_check",
    "flaky_test_ratchet",
    "flaky_test_collector",
    "--flaky-report",
    "flaky_report",
)


def test_no_workflow_wires_the_flaky_gate():
    """Pins the decision: the flaky collector/ratchet is manual-only.

    If a workflow starts invoking it, this test fails — update the decision
    record in scripts/ci/run_flaky_check.sh's header and this test together.
    """
    offenders = []
    for name in sorted(os.listdir(WORKFLOWS_DIR)):
        if not (name.endswith(".yml") or name.endswith(".yaml")):
            continue
        path = os.path.join(WORKFLOWS_DIR, name)
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for marker in _WIRING_MARKERS:
            if marker in text:
                offenders.append((name, marker))
    assert not offenders, (
        "flaky gate was wired into a workflow; the manual-only decision in "
        f"scripts/ci/run_flaky_check.sh and this test must be updated: {offenders}"
    )


def test_run_flaky_check_header_declares_manual_only():
    with open(RUN_FLAKY, encoding="utf-8") as f:
        head = "".join(f.readlines()[:40])
    assert "MANUAL-ONLY" in head
    assert "NOT wired into CI" in head


def test_header_does_not_claim_pytest_ini_reruns():
    """The stale claim is gone: pytest.ini has no ``addopts: --reruns 2``."""
    with open(RUN_FLAKY, encoding="utf-8") as f:
        text = f.read()
    assert "--reruns 2" not in text
    with open(PYTEST_INI, encoding="utf-8") as f:
        ini = f.read()
    assert "addopts" not in ini
    assert "--reruns" not in ini


def test_no_flaky_baseline_is_committed():
    """Part of the decision: the ratchet has no committed baseline to compare
    against (a report would be checked against a zeroed baseline)."""
    assert not os.path.exists(os.path.join(REPO_ROOT, "flaky_baseline.json"))
    assert not os.path.exists(
        os.path.join(REPO_ROOT, "scripts", "ci", "flaky_baseline.json")
    )


def test_ci_runs_chunked_not_one_session():
    """The collector emits one report per pytest session; CI is chunked per
    directory, so a whole-suite report cannot come from CI as it stands."""
    with open(CI_YML, encoding="utf-8") as f:
        text = f.read()
    assert "run_chunk" in text, "ci.yml chunked-run helper expected"
    assert "tests/regression_high/test_*.py" in text, "per-file chunking expected"


def _find_bash():
    """Locate a real bash; skip the Windows System32 WSL stub.

    On windows-latest ``shutil.which("bash")`` can resolve to
    ``C:\\Windows\\System32\\bash.exe`` (the WSL launcher), which has no
    distribution installed and prints a UTF-16 "Windows Subsystem for Linux
    has no installed distributions" message and exits 1 -- the test then
    failed on a valid script. Prefer Git for Windows' bash when present.
    """
    if os.name == "nt":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
            r"C:\Program Files (x86)\Git\bin\bash.exe",
        ):
            if os.path.exists(candidate):
                return candidate
    found = shutil.which("bash")
    if found and "system32" in found.lower():
        return None
    return found


@pytest.mark.skipif(_find_bash() is None, reason="needs bash")
def test_run_flaky_check_is_valid_bash():
    # Relative path + cwd: Git Bash on Windows mounts drives in a way that
    # varies by installation (/d vs /mnt/d), so absolute POSIX paths are not
    # portable inside subprocess argv.
    r = subprocess.run(
        [_find_bash(), "-n", "scripts/ci/run_flaky_check.sh"],
        capture_output=True, text=True, timeout=30, cwd=REPO_ROOT,
    )
    assert r.returncode == 0, r.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
