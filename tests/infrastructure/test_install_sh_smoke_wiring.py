"""Drift test for the install-sh smoke workflow (install-sh-smoke.yml).

Pins the wiring of the standalone smoke workflow that guards the canonical
installer (scripts/install.sh) and its root shim (install.sh). Follows
tests/regression_high/test_e1_ci_gates_blocking.py conventions: parse the
workflow with PyYAML (normalising YAML 1.1's boolean ``True`` for ``on:``),
assert structure, and assert the referenced script/test paths actually exist.

What is asserted:
  * triggers include push + pull_request on main/master, paths-filtered to
    the two scripts and the tests, plus workflow_dispatch;
  * the job runs on ubuntu-latest and is not fail-open (no
    continue-on-error, no ``|| true`` padding);
  * shellcheck runs on BOTH scripts (``scripts/install.sh`` and ``install.sh``);
  * syntax checks: ``bash -n`` and ``sh -n`` cover the script(s);
  * ``--help`` is exercised for both scripts;
  * all three dry-run entry shapes are present:
      - sh install.sh --dry-run                (shim, docker mode)
      - bash scripts/install.sh --dry-run      (pip mode)
      - bash scripts/install.sh --dry-run --docker (docker mode direct)
    and each sets DISTLLM_DIR via env so nothing is created in $HOME;
  * pytest runs both test files (test_install_sh_cuda_ptr.py and
    test_devops.py -k install);
  * the scripts, tests, and workflow file named by the workflow exist on disk.
"""

from __future__ import annotations

import os
import re

import pytest
import yaml

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
WORKFLOWS = os.path.join(REPO_ROOT, ".github", "workflows")
WORKFLOW_PATH = os.path.join(WORKFLOWS, "install-sh-smoke.yml")

INSTALL_SH = os.path.join(REPO_ROOT, "install.sh")
CANONICAL_SH = os.path.join(REPO_ROOT, "scripts", "install.sh")
CUDA_TESTS = os.path.join(
    REPO_ROOT, "tests", "infrastructure", "test_install_sh_cuda_ptr.py"
)
DEVOPS_TESTS = os.path.join(
    REPO_ROOT, "tests", "infrastructure", "test_devops.py"
)


def _load(path):
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    # PyYAML 1.1 parses the YAML ``on:`` key as the boolean True.
    on = data.get("on", data.get(True))
    return data, on


def _job(data, name="install-sh-smoke"):
    job = data.get("jobs", {}).get(name)
    assert job is not None, f"job {name!r} missing from install-sh-smoke.yml"
    return job


def _combined_run_text(job):
    return "\n".join(
        s.get("run", "") for s in job.get("steps", []) if isinstance(s, dict)
    )


def _all_steps(job):
    return [s for s in job.get("steps", []) if isinstance(s, dict)]


# ---------------------------------------------------------------------------
# File existence — the workflow references paths that must exist
# ---------------------------------------------------------------------------

def test_workflow_file_exists():
    assert os.path.exists(WORKFLOW_PATH), "install-sh-smoke.yml missing"


def test_referenced_scripts_and_tests_exist():
    for path in (INSTALL_SH, CANONICAL_SH, CUDA_TESTS, DEVOPS_TESTS):
        assert os.path.exists(path), f"referenced path missing: {path}"


# ---------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------

def test_triggers_push_and_pr_on_main_master():
    data, on = _load(WORKFLOW_PATH)
    assert isinstance(on, dict), f"unexpected on: section: {on!r}"
    for trigger in ("push", "pull_request"):
        assert trigger in on, f"install-sh-smoke.yml missing {trigger} trigger"
        cfg = on[trigger]
        branches = cfg.get("branches") if isinstance(cfg, dict) else None
        assert branches, f"{trigger} must be branch-filtered"
        assert "main" in branches and "master" in branches, (
            f"{trigger} branches should include main and master, got {branches!r}"
        )
        # paths filter must cover both scripts and the tests
        paths = cfg.get("paths") if isinstance(cfg, dict) else None
        assert paths, f"{trigger} must be paths-filtered"
        joined = "\n".join(paths)
        for needle in (
            "install.sh",
            "scripts/install.sh",
            "tests/infrastructure/test_install_sh_cuda_ptr.py",
            "tests/infrastructure/test_devops.py",
        ):
            assert needle in joined, f"{trigger} paths missing {needle!r}"
    assert "workflow_dispatch" in on, "workflow_dispatch trigger missing"


# ---------------------------------------------------------------------------
# Job shape
# ---------------------------------------------------------------------------

def test_job_runs_on_ubuntu_and_is_fail_closed():
    data, _ = _load(WORKFLOW_PATH)
    job = _job(data)
    assert job.get("runs-on") == "ubuntu-latest"
    for step in _all_steps(job):
        assert step.get("continue-on-error") is not True, (
            f"step {step.get('name')!r} must not be continue-on-error"
        )
        run = step.get("run", "")
        assert "|| true" not in run, (
            f"step {step.get('name')!r} is padded with `|| true` (silent pass)"
        )


# ---------------------------------------------------------------------------
# Required commands
# ---------------------------------------------------------------------------

def test_shellcheck_runs_on_both_scripts():
    data, _ = _load(WORKFLOW_PATH)
    text = _combined_run_text(_job(data))
    assert re.search(r"shellcheck\b.*scripts/install\.sh", text), (
        "shellcheck on scripts/install.sh missing"
    )
    assert re.search(r"shellcheck\b.*\binstall\.sh\b", text), (
        "shellcheck on install.sh missing"
    )
    # shellcheck must be installed first (the runner image has it, but the
    # workflow explicitly installs it — keep that step)
    assert "apt-get install" in text and "shellcheck" in text


def test_syntax_checks_bash_and_sh():
    data, _ = _load(WORKFLOW_PATH)
    text = _combined_run_text(_job(data))
    assert re.search(r"bash\s+-n\s+scripts/install\.sh", text), "bash -n missing"
    assert re.search(r"sh\s+-n\s+scripts/install\.sh", text), "sh -n on canonical missing"
    assert re.search(r"sh\s+-n\s+install\.sh", text), "sh -n on shim missing"


def test_help_on_both_scripts():
    data, _ = _load(WORKFLOW_PATH)
    text = _combined_run_text(_job(data))
    assert re.search(r"bash\s+scripts/install\.sh\s+--help", text), (
        "scripts/install.sh --help missing"
    )
    assert re.search(r"sh\s+install\.sh\s+--help", text), (
        "install.sh --help missing"
    )


def test_three_dry_run_shapes_present():
    data, _ = _load(WORKFLOW_PATH)
    job = _job(data)
    steps = _all_steps(job)
    runs = [s.get("run", "").strip() for s in steps]

    def _has(cmd_substr):
        return any(cmd_substr in r for r in runs)

    assert _has("sh install.sh --dry-run"), "shim docker dry-run missing"
    assert _has("bash scripts/install.sh --dry-run"), "pip dry-run missing"
    assert _has("bash scripts/install.sh --dry-run --docker"), (
        "direct docker dry-run missing"
    )
    # every dry-run step sets DISTLLM_DIR so nothing lands in $HOME
    for step in steps:
        run = step.get("run", "")
        if "--dry-run" in run:
            env = step.get("env", {}) or {}
            assert "DISTLLM_DIR" in env, (
                f"dry-run step {step.get('name')!r} must set DISTLLM_DIR env"
            )


def test_pytest_runs_both_test_files():
    data, _ = _load(WORKFLOW_PATH)
    text = _combined_run_text(_job(data))
    assert "test_install_sh_cuda_ptr.py" in text, "CUDA test file not run"
    assert "test_devops.py" in text, "test_devops.py not run"
    assert "test_install_sh_smoke_wiring.py" in text, (
        "drift test itself not run by the workflow"
    )
    assert re.search(r"test_devops\.py.*-k\s+install", text) or (
        re.search(r"-k\s+install.*test_devops\.py", text)
    ), "test_devops.py should be filtered to install tests"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
