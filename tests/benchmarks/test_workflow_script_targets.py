"""Workflow script-target audit tests for the benchmark workflows.

Regression pins for the 2026-12-22 audit of every workflow step that
invokes a benchmark script:

- ``benchmarks/run_cpu_benchmarks.py`` (ci.yml benchmark job) never existed
  in any commit; the CPU step now calls ``benchmarks/run.py --device cpu``
  with valid ``--benchmark`` names from ``BENCHMARK_REGISTRY``.
- The always-skipped CPU regression-check step (``hashFiles`` on the
  gitignored, untracked ``benchmarks/baseline.json``) is gone.
- ``nightly-benchmark.yml`` passes a valid ``--models`` key to
  ``benchmarks.cluster_benchmark`` (``tiny`` is not in MODEL_REGISTRY).
- Every ``benchmarks/<script>.py`` path referenced from any workflow
  exists on disk.
- ``benchmarks/run.py``'s ``_enable_gpu_optimizations()`` is a no-op when
  torch is missing (so the torch-free CPU benchmarks can run from the
  ``.[dev,testing]``/``.[dev]`` install).
"""

from __future__ import annotations

import builtins
import importlib.util
import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"
CI_PATH = WORKFLOWS_DIR / "ci.yml"
NIGHTLY_PATH = WORKFLOWS_DIR / "nightly-benchmark.yml"
RUN_PY = REPO_ROOT / "benchmarks" / "run.py"
CLUSTER_BENCH = REPO_ROOT / "benchmarks" / "cluster_benchmark.py"


def _load_yaml(path: Path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _all_workflow_paths():
    paths = sorted(WORKFLOWS_DIR.glob("*.yml")) + sorted(WORKFLOWS_DIR.glob("*.yaml"))
    ray_ci = REPO_ROOT / "deploy" / "ray" / "ci-workflow.yml"
    if ray_ci.exists():
        paths.append(ray_ci)
    return paths


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _benchmark_job_run_text() -> str:
    ci = _load_yaml(CI_PATH)
    job = ci["jobs"]["benchmark"]
    return "\n".join(str(s.get("run", "")) for s in job["steps"])


def _benchmark_job_cpu_step() -> dict:
    ci = _load_yaml(CI_PATH)
    for step in ci["jobs"]["benchmark"]["steps"]:
        name = str(step.get("name", ""))
        if "CPU-compatible benchmarks" in name:
            return step
    raise AssertionError("CPU-compatible benchmarks step missing from ci.yml")


# ---------------------------------------------------------------------------
# All workflow YAML parses
# ---------------------------------------------------------------------------


def test_all_workflow_yaml_parse():
    for path in _all_workflow_paths():
        data = _load_yaml(path)
        assert isinstance(data, dict) and "jobs" in data, path


# ---------------------------------------------------------------------------
# Every benchmarks/*.py path referenced by a workflow exists
# ---------------------------------------------------------------------------


def test_workflow_benchmark_script_paths_exist():
    missing = []
    for path in _all_workflow_paths():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("#"):
                continue
            for rel in re.findall(r"benchmarks/[A-Za-z0-9_]+\.py", line):
                if not (REPO_ROOT / rel).is_file():
                    missing.append(f"{path.name}: {rel}")
    assert not missing, f"workflow references nonexistent benchmark scripts: {missing}"


# ---------------------------------------------------------------------------
# ci.yml benchmark job — CPU path points at the real script
# ---------------------------------------------------------------------------


def test_ci_benchmark_job_has_no_run_cpu_benchmarks_reference():
    text = _benchmark_job_run_text()
    # The comment explaining the history may name the dead file; no step may
    # execute it.
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert "run_cpu_benchmarks" not in stripped, stripped


def test_ci_cpu_benchmark_step_invokes_real_run_py_with_valid_benchmark_names():
    step = _benchmark_job_cpu_step()
    run = str(step.get("run", ""))
    assert "benchmarks/run.py" in run
    assert "--device cpu" in run
    names = re.findall(r"--benchmark\s+([A-Za-z0-9_-]+)", run)
    assert names, "CPU step must pass at least one --benchmark name"
    run_mod = _load_module(RUN_PY, "run_py_under_test")
    valid = set(run_mod.BENCHMARK_REGISTRY) | {"all"}
    bad = [n for n in names if n not in valid]
    assert not bad, f"invalid --benchmark names in ci.yml: {bad}"
    # The step used to run the four CPU-compatible benchmarks from the inline
    # script (before 2c3a99c9): prefix cache, spec decode, network util, dist.
    assert {"kv-cache-hit-rate", "spec-accept-rate", "network-util", "throughput-dist"} <= set(
        names
    )


def test_ci_cpu_benchmark_install_includes_torch_for_spec_accept_rate():
    """spec-accept-rate imports torch; the dev extra does not install it."""
    ci = _load_yaml(CI_PATH)
    installs = [
        str(s.get("run", ""))
        for s in ci["jobs"]["benchmark"]["steps"]
        if "pip install" in str(s.get("run", ""))
    ]
    assert any("testing" in line for line in installs), installs


def test_ci_benchmark_job_has_no_dead_hashfiles_untracked_baseline_step():
    """benchmarks/baseline.json is gitignored and untracked, so a fresh
    checkout never has it: hashFiles(...) is always '' and the step never ran."""
    ci = _load_yaml(CI_PATH)
    for step in ci["jobs"]["benchmark"]["steps"]:
        cond = str(step.get("if", ""))
        assert "hashFiles" not in cond, f"dead hashFiles condition: {cond}"


def test_ci_benchmark_upload_includes_cpu_results_directory():
    ci = _load_yaml(CI_PATH)
    for step in ci["jobs"]["benchmark"]["steps"]:
        uses = str(step.get("uses", ""))
        if "upload-artifact" in uses:
            paths = str(step.get("with", {}).get("path", ""))
            assert "benchmarks/results/" in paths, paths
            return
    raise AssertionError("upload-artifact step missing")


# ---------------------------------------------------------------------------
# nightly-benchmark.yml — valid cluster_benchmark --models value
# ---------------------------------------------------------------------------


def _nightly_pipeline_step_run() -> str:
    data = _load_yaml(NIGHTLY_PATH)
    for step in data["jobs"]["pipeline"]["steps"]:
        run = str(step.get("run", ""))
        if "benchmarks.cluster_benchmark" in run:
            return run
    raise AssertionError("cluster_benchmark step missing from nightly-benchmark.yml")


def _non_comment_lines(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.strip().startswith("#"))


def test_nightly_benchmark_cluster_models_are_valid_registry_keys():
    run = _non_comment_lines(_nightly_pipeline_step_run())
    m = re.search(r"--models\s+([^\\\n]+)", run)
    assert m, run
    models = m.group(1).split()
    assert "tiny" not in models
    cb = _load_module(CLUSTER_BENCH, "cluster_benchmark_under_test")
    bad = [x for x in models if x not in cb.MODEL_REGISTRY]
    assert not bad, f"invalid --models in nightly-benchmark.yml: {bad}"


def test_nightly_benchmark_compare_uses_threshold_fraction_not_tolerance():
    """--tolerance 0.15 means 0.15 percent; --threshold 0.15 means 15%."""
    data = _load_yaml(NIGHTLY_PATH)
    for step in data["jobs"]["throughput"]["steps"]:
        run = str(step.get("run", ""))
        if "benchmarks.regression_check" in run:
            code = _non_comment_lines(run)
            assert "--threshold 0.15" in code
            assert "--tolerance" not in code
            # The report file read by the "Post regression report" step must
            # actually be written by this step.
            assert "regression_${{ github.run_id }}.md" in code
            assert "set -o pipefail" in code
            return
    raise AssertionError("regression_check step missing from nightly-benchmark.yml")


# ---------------------------------------------------------------------------
# benchmarks/run.py — GPU optimizations are a no-op without torch
# ---------------------------------------------------------------------------


def test_enable_gpu_optimizations_noop_without_torch(monkeypatch):
    run_mod = _load_module(RUN_PY, "run_py_no_torch_test")
    real_import = builtins.__import__

    def blocked_import(name, *args, **kwargs):
        if name == "torch" or name.startswith("torch."):
            raise ImportError("No module named 'torch' (simulated)")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)
    # Must not raise ImportError.
    assert run_mod._enable_gpu_optimizations() is None


def test_run_py_accepts_cpu_device_choice():
    run_mod = _load_module(RUN_PY, "run_py_registry_test")
    assert "device" in RUN_PY.read_text(encoding="utf-8")
    assert "kv-cache-hit-rate" in run_mod.BENCHMARK_REGISTRY
    assert "network-util" in run_mod.BENCHMARK_REGISTRY
    assert "throughput-dist" in run_mod.BENCHMARK_REGISTRY
    assert "spec-accept-rate" in run_mod.BENCHMARK_REGISTRY
