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
# benchmark-pr-comment.yml — fixed state
#
# Triggered by the "Benchmark Regression" workflow (pytest-benchmark JSON
# artifacts), permissions include actions: read for cross-run downloads,
# baseline comes from the latest successful default-branch run's
# `benchmark-baseline` artifact (no tracked baseline file exists), the inline
# script imports benchmarks/regression_check.py's shared adapter instead of
# duplicating schema logic, and missing data is visible (step summary + PR
# comment note) instead of silently exiting 0.
# ---------------------------------------------------------------------------

PR_COMMENT_PATH = (
    REPO_ROOT / ".github" / "workflows" / "benchmark-pr-comment.yml"
)


def _pr_comment_workflow():
    with open(PR_COMMENT_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _pr_comment_job():
    return _pr_comment_workflow()["jobs"]["post-delta"]


def _pr_comment_step():
    for step in _pr_comment_job()["steps"]:
        if "Compute deltas" in str(step.get("name", "")):
            return step
    raise AssertionError("Compute deltas step missing")


def _pr_comment_script() -> str:
    """Extract the inline python heredoc body from the workflow run step."""
    run = _pr_comment_step()["run"]
    lines = run.split("\n")
    start = lines.index("python - <<'PY'") + 1
    end = lines.index("PY", start)
    return "\n".join(lines[start:end])


def test_pr_comment_triggers_on_benchmark_regression_workflow():
    wf = _pr_comment_workflow()
    on = wf.get("on", wf.get(True))
    wrun = on["workflow_run"]
    assert "Benchmark Regression" in wrun["workflows"]
    assert "completed" in wrun["types"]


def test_pr_comment_permissions_include_actions_read():
    perms = _pr_comment_workflow()["permissions"]
    assert perms.get("actions") == "read"
    assert perms.get("pull-requests") == "write"
    assert perms.get("contents") == "read"


def test_pr_comment_downloads_current_artifact_from_triggering_run():
    steps = _pr_comment_job()["steps"]
    cur = [
        s for s in steps
        if str(s.get("uses", "")).startswith("actions/download-artifact")
        and "pattern" in (s.get("with") or {})
    ]
    assert cur, "current-artifact download step missing"
    w = cur[0]["with"]
    assert w["run-id"] == "${{ github.event.workflow_run.id }}"
    assert w["github-token"] == "${{ github.token }}"
    assert w["pattern"].startswith("benchmark-results")
    assert w["path"].rstrip("/") == "bench-current"


def test_pr_comment_resolves_and_downloads_baseline_from_default_branch():
    steps = _pr_comment_job()["steps"]
    resolve = [s for s in steps if s.get("id") == "baseline"]
    assert resolve, "baseline resolve step missing"
    run = resolve[0]["run"]
    assert "gh run list" in run
    assert "--workflow benchmark-regression.yml" in run
    assert "--branch" in run and "default_branch" in run
    assert "--status success" in run
    assert "GITHUB_OUTPUT" in run
    assert "databaseId" in run

    base = [
        s for s in steps
        if str(s.get("uses", "")).startswith("actions/download-artifact")
        and (s.get("with") or {}).get("name") == "benchmark-baseline"
    ]
    assert base, "baseline download step missing"
    w = base[0]["with"]
    assert w["run-id"] == "${{ steps.baseline.outputs.run_id }}"
    assert w["github-token"] == "${{ github.token }}"
    assert w["path"].rstrip("/") == "bench-baseline"
    assert "outputs.run_id" in str(base[0].get("if", ""))


def test_pr_comment_script_imports_shared_adapter():
    src = _pr_comment_script()
    assert "from benchmarks.regression_check import" in src
    assert "adapt_pytest_benchmark" in src
    assert "check_regression" in src
    assert "is_pytest_benchmark_doc" in src
    # No longer depends on the untracked, gitignored benchmarks/baseline.json
    assert "benchmarks/baseline.json" not in src
    # Old one-liner `json.load(open(cur_path)).get("metrics", {})` lookup is gone
    assert 'json.load(open(cur_path)).get("metrics", {})' not in src
    assert 'json.load(open(base_path)).get("metrics", {})' not in src


def test_pr_comment_script_enables_noise_guard():
    """Microsecond pytest-benchmark timings on shared runners are noisy
    (test_broadcast_bandwidth[1024] baseline stddev was 22x its mean), so the
    gate must pass noise_guard_stddev rather than flagging a 100% 'regression'
    that is within timer noise."""
    step = _pr_comment_step()
    assert "NOISE_GUARD_STDDEV" in step["env"]
    src = _pr_comment_script()
    assert "noise_guard_stddev" in src


def test_pr_comment_script_ignores_noise_within_stddev_guard(tmp_path, monkeypatch):
    # baseline mean 0.01 with huge stddev 0.5: current 0.02 is +100% but well
    # within 2 * stddev -> not a regression.
    base = _pytest_bench_doc([("noisy_metric", 0.01, 0.5)])
    cur = _pytest_bench_doc([("noisy_metric", 0.02, 0.5)])
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=cur, base=base)
    assert out["exit"] == 0
    assert "REGRESSION" not in out["stdout"]


def test_pr_comment_inline_script_compiles():
    compile(_pr_comment_script(), "benchmark-pr-comment", "exec")


def test_pr_comment_script_has_no_untracked_baseline_dependency():
    """The script's baseline path must be the downloaded artifact dir, not a
    tracked file. benchmarks/baseline.json has never been tracked."""
    src = _pr_comment_script()
    assert "bench-baseline" in src
    assert "bench-current" in src
    assert "benchmarks/baseline.json" not in src


# -- behavior tests: exec the inline script with a stubbed `gh` -------------


def _exec_pr_comment_script(
    tmp_path, monkeypatch, *, cur=None, base=None, pr="42", threshold="10",
):
    """Run the workflow's inline script in-process; returns dict with exit,
    stdout, summary (step-summary contents), and recorded subprocess calls."""
    import contextlib
    import io
    from unittest import mock

    script = _pr_comment_script()
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)

    def _write(rel, doc):
        p = work / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc), encoding="utf-8")

    if cur is not None:
        # matches download-artifact `pattern:` layout (artifact-name dir)
        _write("bench-current/benchmark-results-abc123/results.json", cur)
    if base is not None:
        _write("bench-baseline/results.json", base)

    summary = tmp_path / "summary.md"
    monkeypatch.chdir(work)
    monkeypatch.setenv("GITHUB_WORKSPACE", str(REPO_ROOT))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("PR_NUMBER", pr)
    monkeypatch.setenv("THRESHOLD_PCT", threshold)

    calls = []

    class _Ok:
        returncode = 0

    def fake_run(cmd, **kw):
        calls.append(list(cmd))
        return _Ok()

    buf = io.StringIO()
    exit_code = 0
    with mock.patch("subprocess.run", side_effect=fake_run):
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(script, "<benchmark-pr-comment>", "exec"), {"__name__": "__main__"})
        except SystemExit as e:
            exit_code = e.code if e.code is not None else 0
    return {
        "exit": exit_code,
        "calls": calls,
        "stdout": buf.getvalue(),
        "summary": summary.read_text(encoding="utf-8") if summary.exists() else "",
    }


_PB_BASELINE = _pytest_bench_doc([("test_a", 0.010, 0.0005), ("test_b", 0.020, 0.001)])


def test_pr_comment_script_reports_regression_and_exits_1(tmp_path, monkeypatch):
    cur = _pytest_bench_doc([("test_a", 0.015, 0.0005), ("test_b", 0.0205, 0.001)])  # +50%
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=cur, base=_PB_BASELINE)
    assert out["exit"] == 1
    assert "Benchmark delta vs baseline" in out["stdout"]
    assert "test_a" in out["stdout"]
    assert "REGRESSION" in out["stdout"]
    assert "Benchmark delta vs baseline" in out["summary"]
    # Posted as a PR comment via gh
    assert any(c[:3] == ["gh", "pr", "comment"] for c in out["calls"])


def test_pr_comment_script_clean_run_exits_0(tmp_path, monkeypatch):
    cur = _pytest_bench_doc([("test_a", 0.0105, 0.0005), ("test_b", 0.020, 0.001)])  # +5%
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=cur, base=_PB_BASELINE)
    assert out["exit"] == 0
    assert "Within 10% threshold" in out["stdout"]
    assert "REGRESSION" not in out["stdout"]


def test_pr_comment_script_missing_baseline_is_visible_not_silent(tmp_path, monkeypatch):
    cur = _pytest_bench_doc([("test_a", 0.010, 0.0005)])
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=cur, base=None)
    assert out["exit"] == 0
    assert "benchmark-baseline" in out["stdout"]
    assert out["summary"]  # visible in step summary
    assert any(c[:3] == ["gh", "pr", "comment"] for c in out["calls"])  # note posted


def test_pr_comment_script_missing_current_is_visible_not_silent(tmp_path, monkeypatch):
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=None, base=_PB_BASELINE)
    assert out["exit"] == 0
    assert "benchmark-results" in out["stdout"]
    assert out["summary"]


def test_pr_comment_script_no_pr_number_skips(tmp_path, monkeypatch):
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=None, base=None, pr="")
    assert out["exit"] == 0
    assert out["calls"] == []
    assert "No PR associated with this run" in out["stdout"]


def test_pr_comment_script_accepts_metrics_shape_docs(tmp_path, monkeypatch):
    base = {"metrics": {"tokens_per_sec": {
        "value": 100.0, "tolerance_pct": 10.0, "direction": "higher_is_better",
    }}}
    cur = {"metrics": {"tokens_per_sec": {"value": 80.0}}}
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=cur, base=base)
    assert out["exit"] == 1
    assert "tokens_per_sec" in out["stdout"]
    assert "REGRESSION" in out["stdout"]
    # direction was read from the metrics-shape baseline: 80 < 90 floor -> red
    assert "\U0001f534" in out["stdout"]  # 🔴


def test_pr_comment_script_handles_flat_run_py_dict_gracefully(tmp_path, monkeypatch):
    """A flat BenchmarkResult dict (benchmarks/run.py output) has no metrics
    table; the script must not crash — just report no comparable metrics."""
    flat = {"name": "throughput-small", "tokens_per_sec": 169.7, "mode": "cpu"}
    out = _exec_pr_comment_script(tmp_path, monkeypatch, cur=flat, base=_PB_BASELINE)
    assert out["exit"] == 0
    assert "no comparable benchmark metrics" in out["stdout"] or "n/a" in out["stdout"]


