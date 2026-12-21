#!/usr/bin/env bash
# MANUAL-ONLY: run the test suite and produce BOTH a junit XML report and a
# flaky/skip/xfail JSON report, then gate on the flaky ratchet.
#
# NOT wired into CI.  No workflow in .github/workflows/ invokes this script
# (or flaky_test_ratchet.py / flaky_test_collector.py directly).  Reasons:
#   * flaky_test_collector.py writes its JSON at pytest_sessionfinish -- one
#     report per pytest process.  CI runs the suite CHUNKED per directory
#     (ci.yml / quality-gates.yml / release.yml), so no single process's
#     session covers the suite and the per-process reports would overwrite
#     each other.
#   * No flaky_baseline.json is committed; the ratchet would compare any
#     report against a zeroed baseline and fail on ordinary skip/xfail counts.
#   * pytest.ini sets NO global `--reruns`: pytest-rerunfailures (from the
#     `testing` extra) only retries tests explicitly marked
#     `@pytest.mark.flaky(reruns=...)` -- today that is just the demo test in
#     tests/regression_high/test_n8_flaky_ratchet.py.
#
# N8 (T5-02): flaky-test detection.
#   * pytest-rerunfailures transparently retries marked transient failures so
#     a single flake doesn't fail the run.
#   * flaky_test_collector.py records which tests NEEDED a rerun (this is NOT
#     available from junit XML alone, so we need the collector plugin).
#   * flaky_test_ratchet.py RATCHETS the flaky/skip/xfail counts vs baseline
#     (flaky_baseline.json) so the flaky set can only shrink over time.
#
# Manual usage (full checkout, pytest-rerunfailures installed):
#   scripts/ci/run_flaky_check.sh [pytest-args...]
# First time: seed the baseline from the report the run leaves behind:
#   PYTHONPATH=scripts/ci python scripts/ci/flaky_test_ratchet.py \
#       --report flaky_report.json --update
#
# Examples:
#   scripts/ci/run_flaky_check.sh tests/regression_high
#   scripts/ci/run_flaky_check.sh -m "not integration"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PYTHON:-python}"
# Prefer the project venv if present.
if [ -x .venv311/Scripts/python.exe ]; then
  PY=.venv311/Scripts/python.exe
elif [ -x .venv311/bin/python ]; then
  PY=.venv311/bin/python
fi

JUNIT="${JUNITXML:-junit.xml}"
REPORT="${FLAKY_REPORT:-flaky_report.json}"

# Ensure the collector plugin is importable.
# On MSYS/Git Bash for Windows the repo path is POSIX-style (/c/...), which
# Windows Python cannot import; translate it when cygpath is available.
if command -v cygpath >/dev/null 2>&1; then
  _ci_dir="$(cygpath -w "$REPO_ROOT/scripts/ci")"
  export PYTHONPATH="$_ci_dir"
else
  export PYTHONPATH="${REPO_ROOT}/scripts/ci${PYTHONPATH:+:$PYTHONPATH}"
fi

echo "[run_flaky_check] pytest -> junit=$JUNIT flaky_report=$REPORT"
"$PY" -m pytest "$@" \
  -p no:cacheprovider -p flaky_test_collector \
  --flaky-report "$REPORT" \
  --junitxml "$JUNIT"

echo "[run_flaky_check] flaky ratchet gate"
"$PY" scripts/ci/flaky_test_ratchet.py --report "$REPORT" --emit-md
