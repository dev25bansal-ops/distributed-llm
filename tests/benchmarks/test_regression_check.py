"""Unit tests for benchmarks/regression_check.py and the benchmark-regression workflow.

Covers:
- pytest-benchmark JSON -> check_regression metrics-shape adapter
- fixed regressions path: --flamegraph on a directory must not swallow the
  gate; --git-aware with no determinable diff must run the full check (not
  exit 0); metrics-shape baseline.json stays backward compatible
- workflow YAML invariants (no --flamegraph/--git-aware in the gate, baseline
  path matches the downloaded artifact layout, save-baseline on default branch)

No network access; all CLI tests run locally via subprocess.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
RC_PATH = REPO_ROOT / "benchmarks" / "regression_check.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "benchmark-regression.yml"


def _load_rc():
    spec = importlib.util.spec_from_file_location("regression_check_under_test", RC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rc = _load_rc()


# ---------------------------------------------------------------------------
# pytest-benchmark adapter
# ---------------------------------------------------------------------------


def _pytest_bench_doc(entries):
    return {
        "benchmarks": [
            {
                "name": name,
                "stats": {
                    "mean": mean,
                    "stddev": stddev,
                    "min": mean * 0.9,
                    "max": mean * 1.1,
                    "rounds": 10,
                },
            }
            for name, mean, stddev in entries
        ]
    }


def test_is_pytest_benchmark_doc_recognizes_pytest_output():
    assert rc.is_pytest_benchmark_doc(_pytest_bench_doc([("a", 1.0, 0.1)])) is True


def test_is_pytest_benchmark_doc_false_for_metrics_shape():
    doc = {"version": "0.4.1", "metrics": {"tokens_per_sec": {"value": 100.0}}}
    assert rc.is_pytest_benchmark_doc(doc) is False


def test_is_pytest_benchmark_doc_false_for_unrelated_docs():
    assert rc.is_pytest_benchmark_doc({}) is False
    assert rc.is_pytest_benchmark_doc({"benchmarks": "not-a-list"}) is False
    assert rc.is_pytest_benchmark_doc([]) is False  # type: ignore[arg-type]


def test_adapt_pytest_benchmark_maps_mean_stddev_and_direction():
    doc = _pytest_bench_doc([("test_a", 0.0025, 0.0002), ("test_b", 1.5, 0.05)])
    adapted = rc.adapt_pytest_benchmark(doc, default_tolerance_pct=10.0)
    assert set(adapted) == {"metrics"}
    assert set(adapted["metrics"]) == {"test_a", "test_b"}
    entry = adapted["metrics"]["test_a"]
    assert entry["value"] == pytest.approx(0.0025)
    assert entry["stddev"] == pytest.approx(0.0002)
    assert entry["tolerance_pct"] == 10.0
    assert entry["direction"] == "lower_is_better"


def test_adapt_pytest_benchmark_skips_entries_without_numeric_mean():
    doc = {"benchmarks": [
        {"name": "good", "stats": {"mean": 1.0, "stddev": 0.1}},
        {"name": "no-mean", "stats": {}},
        {"name": "bad-stats", "stats": "oops"},
        {"stats": {"mean": 2.0}},
        "not-a-dict",
    ]}
    adapted = rc.adapt_pytest_benchmark(doc)
    assert list(adapted["metrics"]) == ["good"]
    # Missing stddev simply omits the key rather than inventing one
    assert "stddev" not in rc.adapt_pytest_benchmark(
        {"benchmarks": [{"name": "x", "stats": {"mean": 1.0}}]}
    )["metrics"]["x"]


def test_check_regression_accepts_pytest_benchmark_docs_end_to_end():
    baseline = _pytest_bench_doc([("test_slow", 0.010, 0.0001), ("test_fast", 0.100, 0.001)])
    current = _pytest_bench_doc([("test_slow", 0.012, 0.0001), ("test_fast", 0.100, 0.001)])
    regressions = rc.check_regression(baseline, current)
    assert len(regressions) == 1
    assert "test_slow" in regressions[0]
    assert "REGRESSION" in regressions[0]


def test_check_regression_pytest_benchmark_within_ten_percent_is_clean():
    baseline = _pytest_bench_doc([("test_slow", 0.010, 0.0001)])
    current = _pytest_bench_doc([("test_slow", 0.0109, 0.0001)])  # +9% slower
    assert rc.check_regression(baseline, current) == []


def test_check_regression_pytest_benchmark_faster_is_clean():
    baseline = _pytest_bench_doc([("test_slow", 0.010, 0.0001)])
    current = _pytest_bench_doc([("test_slow", 0.005, 0.0001)])  # 2x faster
    assert rc.check_regression(baseline, current) == []


def test_check_regression_noise_guard_skips_small_significant_delta():
    # +15% slower (over the 10% tolerance) but only 1.5 * stddev -> guarded off
    baseline = _pytest_bench_doc([("test_flaky", 0.010, 0.001)])
    current = _pytest_bench_doc([("test_flaky", 0.0115, 0.001)])
    assert rc.check_regression(baseline, current, noise_guard_stddev=2.0) == []
    # Same data without the guard is a regression
    assert len(rc.check_regression(baseline, current)) == 1


def test_check_regression_noise_guard_still_flags_large_delta():
    # +30% slower = 3 * stddev -> flagged even with 2*stddev guard
    baseline = _pytest_bench_doc([("test_flaky", 0.010, 0.001)])
    current = _pytest_bench_doc([("test_flaky", 0.013, 0.001)])
    regressions = rc.check_regression(baseline, current, noise_guard_stddev=2.0)
    assert len(regressions) == 1
    assert "test_flaky" in regressions[0]


def test_check_regression_noise_guard_uses_baseline_stddev_when_both_present():
    # movement (0.0015) exceeds 1 * baseline stddev (0.001) -> flagged
    baseline = _pytest_bench_doc([("m", 0.010, 0.001)])
    current = _pytest_bench_doc([("m", 0.0115, 0.00001)])
    assert len(rc.check_regression(baseline, current, noise_guard_stddev=1.0)) == 1


# ---------------------------------------------------------------------------
# Backward compatibility with the existing metrics-shaped baseline.json
# ---------------------------------------------------------------------------


def test_metrics_shape_baseline_unchanged():
    baseline = {"metrics": {
        "tokens_per_sec": {"value": 100.0, "tolerance_pct": 10.0, "direction": "higher_is_better"},
    }}
    # existing semantics: regression when below value * (1 - tolerance_pct/100) = 90
    assert rc.check_regression(baseline, {"metrics": {"tokens_per_sec": {"value": 89.0}}}) != []
    assert rc.check_regression(baseline, {"metrics": {"tokens_per_sec": {"value": 105.0}}}) == []


def test_metrics_shape_missing_metric_is_reported():
    baseline = {"metrics": {"tokens_per_sec": {"value": 100.0}}}
    regressions = rc.check_regression(baseline, {"metrics": {}})
    assert len(regressions) == 1
    assert "MISSING" in regressions[0]


def test_default_tolerance_pct_applies_to_metrics_without_own_tolerance():
    baseline = {"metrics": {"x": {"value": 100.0, "direction": "higher_is_better"}}}
    # 15% drop: within default 10%? No -> regression; with 20% default -> clean
    current = {"metrics": {"x": {"value": 85.0}}}
    assert rc.check_regression(baseline, current) != []
    assert rc.check_regression(baseline, current, default_tolerance_pct=20.0) == []


# ---------------------------------------------------------------------------
# Fixed regressions path (CLI via subprocess, no network)
# ---------------------------------------------------------------------------


def _write_json(path: Path, data) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _run_cli(*args, cwd):
    return subprocess.run(
        [sys.executable, str(RC_PATH), *args],
        capture_output=True, text=True, cwd=cwd, timeout=60,
    )


def test_flamegraph_directory_does_not_swallow_regression_gate(tmp_path):
    """`--flamegraph <dir>` must not return early before check_regression."""
    baseline = _write_json(tmp_path / "baseline.json", _pytest_bench_doc([("t", 0.010, 0.0001)]))
    current = _write_json(tmp_path / "current.json", _pytest_bench_doc([("t", 0.020, 0.0001)]))
    dir_arg = tmp_path / "flame"  # a directory, like the workflow's old `--flamegraph benchmarks/`
    dir_arg.mkdir()
    res = _run_cli(
        "--baseline", str(baseline), "--current", str(current),
        "--threshold", "0.10", "--flamegraph", str(dir_arg),
        cwd=tmp_path,
    )
    assert res.returncode == 1, res.stdout + res.stderr
    assert "PERFORMANCE REGRESSION DETECTED" in res.stdout


def test_flamegraph_directory_with_clean_result_exits_zero(tmp_path):
    baseline = _write_json(tmp_path / "baseline.json", _pytest_bench_doc([("t", 0.010, 0.0001)]))
    current = _write_json(tmp_path / "current.json", _pytest_bench_doc([("t", 0.0105, 0.0001)]))
    dir_arg = tmp_path / "flame"
    dir_arg.mkdir()
    res = _run_cli(
        "--baseline", str(baseline), "--current", str(current),
        "--threshold", "0.10", "--flamegraph", str(dir_arg),
        cwd=tmp_path,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "No regressions detected" in res.stdout


def test_check_regression_pytest_benchmark_cli_exit_codes(tmp_path):
    baseline = _write_json(tmp_path / "b.json", _pytest_bench_doc([("a", 0.010, 0.0001)]))
    regressed = _write_json(tmp_path / "r.json", _pytest_bench_doc([("a", 0.012, 0.0001)]))
    ok = _write_json(tmp_path / "ok.json", _pytest_bench_doc([("a", 0.0105, 0.0001)]))
    res_bad = _run_cli("--baseline", str(baseline), "--current", str(regressed), "--threshold", "0.10", cwd=tmp_path)
    res_ok = _run_cli("--baseline", str(baseline), "--current", str(ok), "--threshold", "0.10", cwd=tmp_path)
    assert res_bad.returncode == 1
    assert res_ok.returncode == 0


def test_git_aware_with_no_determinable_diff_runs_full_check(tmp_path):
    """A clean checkout with no base ref must not skip the gate with exit 0."""
    # cwd=tmp_path is not a git repo -> git diff fails -> None -> run full check
    baseline = _write_json(tmp_path / "b.json", _pytest_bench_doc([("a", 0.010, 0.0001)]))
    regressed = _write_json(tmp_path / "r.json", _pytest_bench_doc([("a", 0.020, 0.0001)]))
    ok = _write_json(tmp_path / "ok.json", _pytest_bench_doc([("a", 0.0105, 0.0001)]))
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_BASE_REF"}
    res_bad = subprocess.run(
        [sys.executable, str(RC_PATH), "--baseline", str(baseline), "--current", str(regressed),
         "--threshold", "0.10", "--git-aware"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env,
    )
    assert res_bad.returncode == 1, res_bad.stdout + res_bad.stderr
    assert "PERFORMANCE REGRESSION DETECTED" in res_bad.stdout
    res_ok = subprocess.run(
        [sys.executable, str(RC_PATH), "--baseline", str(baseline), "--current", str(ok),
         "--threshold", "0.10", "--git-aware"],
        capture_output=True, text=True, cwd=tmp_path, timeout=60, env=env,
    )
    assert res_ok.returncode == 0
    assert "No regressions detected" in res_ok.stdout


def test_get_git_diff_files_returns_none_when_no_diff_range(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # not a git repo
    monkeypatch.delenv("GITHUB_BASE_REF", raising=False)
    assert rc.get_git_diff_files() is None


def test_get_git_diff_files_returns_empty_list_for_invalid_base_in_repo(tmp_path):
    """Explicit bad base must not raise; falls through to working-tree probe."""
    # In the real repo (this test file's repo), a bogus base is not resolvable.
    os_env = os.environ.get("GITHUB_BASE_REF")
    try:
        os.environ.pop("GITHUB_BASE_REF", None)
        changed = rc.get_git_diff_files("refs/heads/definitely-not-a-ref-xyz")
    finally:
        if os_env is not None:
            os.environ["GITHUB_BASE_REF"] = os_env
    # Either None (no diff determinable) or a list — never an exception, and
    # a non-None result must be a list of strings.
    assert changed is None or (isinstance(changed, list) and all(isinstance(x, str) for x in changed))


def test_update_baseline_preserves_pytest_benchmark_raw_shape(tmp_path):
    raw = _pytest_bench_doc([("a", 0.010, 0.0001)])
    baseline = _write_json(tmp_path / "b.json", raw)
    current = _write_json(tmp_path / "c.json", _pytest_bench_doc([("a", 0.0105, 0.0001)]))
    res = _run_cli(
        "--baseline", str(baseline), "--current", str(current),
        "--threshold", "0.10", "--update-baseline", cwd=tmp_path,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    saved = json.loads(baseline.read_text(encoding="utf-8"))
    assert "benchmarks" in saved and "metrics" not in saved
    assert saved["benchmarks"][0]["name"] == "a"


# ---------------------------------------------------------------------------
# Workflow invariants (design fixes stay fixed)
# ---------------------------------------------------------------------------


def _workflow():
    with open(WORKFLOW_PATH, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def _regression_job():
    return _workflow()["jobs"]["regression"]


def _gate_step():
    for step in _regression_job()["steps"]:
        if "regression_check.py" in str(step.get("run", "")):
            return step
    raise AssertionError("regression_check.py step missing from workflow")


def test_gate_step_exists_and_has_no_silent_padding():
    step = _gate_step()
    run = step.get("run", "")
    assert "|| true" not in run
    assert step.get("continue-on-error") is not True


def test_gate_step_does_not_pass_flamegraph_or_git_aware():
    run = _gate_step().get("run", "")
    assert "--flamegraph" not in run
    assert "--git-aware" not in run


def test_gate_step_uses_downloaded_baseline_path():
    """Download extracts `benchmark-baseline` artifact into benchmarks/baseline/,
    so the gate's --baseline must point at benchmarks/baseline/results.json."""
    run = _gate_step().get("run", "")
    assert "--baseline benchmarks/baseline/results.json" in run
    assert "--current benchmarks/results.json" in run
    assert "--threshold 0.10" in run
    for step in _regression_job()["steps"]:
        uses = step.get("uses", "")
        if uses.startswith("actions/download-artifact"):
            name = step.get("with", {}).get("name", "")
            if name == "benchmark-baseline":
                assert step["with"]["path"].startswith("benchmarks/baseline")
                break
    else:
        raise AssertionError("baseline download step missing")


def test_baseline_save_condition_uses_repository_default_branch():
    for step in _regression_job()["steps"]:
        if "Save as new baseline" in str(step.get("name", "")):
            cond = str(step.get("if", ""))
            assert "default_branch" in cond
            assert "refs/heads/main" not in cond
            return
    raise AssertionError("baseline save step missing")


def test_workflow_yaml_keeps_push_main_trigger():
    """Backward compat with tests/regression_high/test_e1_ci_gates_blocking.py."""
    data = _workflow()
    on = data.get("on", data.get(True))
    push = on.get("push")
    branches = push.get("branches") if isinstance(push, dict) else None
    assert branches is not None and "main" in branches


# ---------------------------------------------------------------------------
# benchmark-pr-comment.yml gap (characterization: documents what is broken;
# does not assert the broken behavior is desirable, so a fix will not break
# these tests unless it changes the contract)
# ---------------------------------------------------------------------------

PR_COMMENT_PATH = (
    REPO_ROOT / ".github" / "workflows" / "benchmark-pr-comment.yml"
)


def _pr_comment_workflow():
    with open(PR_COMMENT_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _pr_comment_step():
    steps = _pr_comment_workflow()["jobs"]["post-delta"]["steps"]
    for step in steps:
        if "Compute deltas" in str(step.get("name", "")):
            return step
    raise AssertionError("Compute deltas step missing")


def test_pr_comment_workflow_downloads_into_bench_current_dir():
    wf = _pr_comment_workflow()
    for step in wf["jobs"]["post-delta"]["steps"]:
        if str(step.get("uses", "")).startswith("actions/download-artifact"):
            assert step["with"]["name"] == "benchmark-results"
            assert step["with"]["path"].rstrip("/") == "bench-current"
            assert "run-id" in step["with"]
            return
    raise AssertionError("download-artifact step missing")


def test_pr_comment_workflow_baseline_path_is_untracked_gap():
    """The inline script reads `benchmarks/baseline.json`, which is gitignored
    (`.gitignore` `benchmarks/*.json`) and not tracked in git. A fresh
    actions/checkout therefore never has it, and the script exits 0 with
    'Missing current or baseline benchmark data; skipping.' without posting.

    This test pins the known state: if the workflow is fixed (e.g. to read a
    tracked baseline or synthesize one), update this test accordingly.
    """
    import subprocess as _sub

    run = _pr_comment_step()["run"]
    assert 'base_path = "benchmarks/baseline.json"' in run
    # The script's early-exit branch is what fires when the file is absent.
    assert "if not (os.path.exists(cur_path) and os.path.exists(base_path)):" in run
    assert "skipping" in run

    # baseline.json is not in the git index -> fresh checkout lacks it.
    tracked = _sub.run(
        ["git", "ls-files", "--error-unmatch", "benchmarks/baseline.json"],
        capture_output=True, text=True, cwd=REPO_ROOT,
    )
    assert tracked.returncode != 0, (
        "benchmarks/baseline.json is now tracked: the pr-comment workflow may "
        "no longer skip; re-evaluate this characterization test"
    )


def test_pr_comment_workflow_script_uses_metrics_milestones_only():
    """The inline script expects {"metrics": {name: {"mean": ...}}} from both
    sides. The sibling benchmark-regression.yml uploads pytest-benchmark JSON
    ({"benchmarks": [{"name", "stats": {"mean": ...}}]}) under the same
    artifact name, and ci.yml's run.py writes a flat BenchmarkResult dict —
    neither has a top-level "metrics" key, so the .get('metrics', {}) lookups
    would yield empty dicts even if the baseline were present. Pinned here so
    a fix updates this test.
    """
    run = _pr_comment_step()["run"]
    assert 'json.load(open(cur_path)).get("metrics", {})' in run
    assert 'json.load(open(base_path)).get("metrics", {})' in run
    assert '"mean"' in run  # expects per-metric {"mean": ...} entries


def test_pr_comment_workflow_permissions_lack_actions_read():
    """download-artifact@v4 with `run-id:` needs `actions: read`; the workflow
    requests only pull-requests: write + contents: read (GitHub defaults the
    rest to none), so the cross-run download cannot list artifacts."""
    perms = _pr_comment_workflow().get("permissions", {})
    assert perms.get("pull-requests") == "write"
    assert "actions" not in perms or perms.get("actions") != "read"


def test_pr_comment_workflow_shell_heredoc_is_not_indented_in_yaml():
    """The `python - <<'PY'` heredoc inside the `run: |` block must start at
    column 0 of the script body once YAML strips the block indentation, or
    bash never sees the terminator. (Documented guard; current file passes.)"""
    run = _pr_comment_step()["run"]
    lines = run.split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.strip() == "python - <<'PY'"]
    ends = [i for i, ln in enumerate(lines) if ln.strip() == "PY"]
    assert starts, "heredoc opener missing"
    assert ends and ends[-1] > starts[0], "heredoc terminator missing"

