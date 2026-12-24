"""Regression check: compare current benchmark results against baseline.

Extends the basic regression checker with:
- Benchmark runner (invokes benchmarks/run.py programmatically)
- PR gating: exits with code 1 on regression (CI/PR blocking)
- Flame graph generation from cProfile data
- Git diff awareness for targeted benchmarking

Usage:
    python benchmarks/regression_check.py --run --current results.json
    python benchmarks/regression_check.py --baseline baseline.json --current results.json
    python benchmarks/regression_check.py --flamegraph profile.stats --output flame.svg
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def load_json(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def save_json(data: dict, path: str) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def is_pytest_benchmark_doc(data: Any) -> bool:
    """Return True if *data* is pytest-benchmark ``--benchmark-json`` output.

    pytest-benchmark emits ``{"benchmarks": [{"name": ..., "stats": {"mean":
    ..., "stddev": ...}}]}``.  The repo's own ``benchmarks/baseline.json``
    uses a ``{"metrics": {...}}`` shape instead; the two must not be mixed.
    """
    return (
        isinstance(data, dict)
        and isinstance(data.get("benchmarks"), list)
        and "metrics" not in data
    )


def adapt_pytest_benchmark(
    data: dict,
    default_tolerance_pct: float = 10.0,
    direction: str = "lower_is_better",
) -> dict:
    """Convert pytest-benchmark JSON into ``check_regression``'s metrics shape.

    Maps ``{"benchmarks": [{"name", "stats": {"mean", "stddev"}}]}`` to
    ``{"metrics": {name: {"value": mean, "tolerance_pct": ...,
    "direction": "lower_is_better", "stddev": stddev}}}``.  pytest-benchmark
    reports timing statistics, so lower is better.
    """
    metrics: dict[str, dict] = {}
    for bench in data.get("benchmarks", []):
        if not isinstance(bench, dict):
            continue
        name = bench.get("name")
        stats = bench.get("stats")
        if not name or not isinstance(stats, dict):
            continue
        mean = stats.get("mean")
        if not isinstance(mean, (int, float)):
            continue
        entry: dict[str, Any] = {
            "value": mean,
            "tolerance_pct": default_tolerance_pct,
            "direction": direction,
        }
        stddev = stats.get("stddev")
        if isinstance(stddev, (int, float)):
            entry["stddev"] = stddev
        metrics[name] = entry
    return {"metrics": metrics}


def _normalize_benchmark_doc(doc: dict, tolerance_pct: float) -> dict:
    """Adapt pytest-benchmark JSON in place-of-load; other shapes pass through."""
    if is_pytest_benchmark_doc(doc):
        return adapt_pytest_benchmark(doc, default_tolerance_pct=tolerance_pct)
    return doc


def run_benchmarks(
    benchmark_names: list[str] | None = None,
    model: str = "TinyLlama-1.1B",
    output_path: str = "results.json",
    num_nodes: int = 1,
) -> dict:
    """Run benchmarks by invoking benchmarks/run.py and collect results.

    Args:
        benchmark_names: List of benchmark names (e.g. ['throughput-small', 'latency-ttft']).
                         If None, runs all benchmarks.
        model: Model name to benchmark.
        output_path: Path to write JSON results.
        num_nodes: Number of nodes for distributed benchmarks.

    Returns:
        Dict mapping benchmark name -> metric value.
    """
    benchmarks_dir = Path(__file__).parent
    runner = benchmarks_dir / "run.py"

    if not runner.exists():
        print(f"ERROR: Benchmark runner not found at {runner}", file=sys.stderr)
        sys.exit(1)

    names = benchmark_names or [
        "throughput-small", "latency-ttft", "latency-itl",
        "memory-efficiency", "kv-cache-hit-rate", "spec-accept-rate",
    ]

    results = {}
    for name in names:
        print(f"\n{'=' * 60}")
        print(f"Running benchmark: {name}")
        print(f"{'=' * 60}")

        cmd = [
            sys.executable, str(runner),
            "--benchmark", name,
            "--model", model,
            "--output", output_path,
        ]
        if num_nodes > 1:
            cmd.extend(["--nodes", str(num_nodes)])

        try:
            start = time.time()
            subprocess.run(cmd, check=True, cwd=benchmarks_dir.parent)
            elapsed = time.time() - start
            print(f"  Completed in {elapsed:.1f}s")

            # Read the result file
            if os.path.exists(output_path):
                with open(output_path) as f:
                    results[name] = json.load(f)
        except subprocess.CalledProcessError as e:
            print(f"  BENCHMARK FAILED: {e}", file=sys.stderr)
            results[name] = {"error": str(e)}

    return results


def compare_metric(name: str, baseline_val: float, current_val: float,
                   tolerance_pct: float = 10.0,
                   direction: str = "higher_is_better") -> str | None:
    """Compare a single metric and return a regression message or None."""
    # %.4g keeps sub-second pytest-benchmark means (e.g. 0.0025 s) legible;
    # a fixed %.2f printed them as 0.00.
    if direction == "higher_is_better":
        threshold = baseline_val * (1 - tolerance_pct / 100.0)
        if current_val < threshold:
            drop_pct = (baseline_val - current_val) / baseline_val * 100
            return (
                f"  REGRESSION: {name} = {current_val:.4g} "
                f"(baseline: {baseline_val:.4g}, dropped {drop_pct:.1f}%, "
                f"threshold: {threshold:.4g})"
            )
    else:
        threshold = baseline_val * (1 + tolerance_pct / 100.0)
        if current_val > threshold:
            increase_pct = (current_val - baseline_val) / baseline_val * 100
            return (
                f"  REGRESSION: {name} = {current_val:.4g} "
                f"(baseline: {baseline_val:.4g}, increased {increase_pct:.1f}%, "
                f"threshold: {threshold:.4g})"
            )
    return None


def check_regression(
    baseline: dict,
    current: dict,
    noise_guard_stddev: float = 0.0,
    default_tolerance_pct: float = 10.0,
) -> list[str]:
    """Compare current metrics against baseline with tolerance thresholds.

    Args:
        baseline: ``{"metrics": {...}}`` shape (benchmarks/baseline.json) or
            pytest-benchmark JSON (adapted via adapt_pytest_benchmark()).
        current: same accepted shapes.
        noise_guard_stddev: when > 0, a change is only reported as a
            regression if it also exceeds ``noise_guard_stddev * stddev``
            (baseline stddev when recorded, else current stddev). 0 disables.
        default_tolerance_pct: tolerance used when a metric entry does not
            carry its own ``tolerance_pct``.

    Returns a list of regression messages (empty if no regressions).
    """
    regressions = []
    if is_pytest_benchmark_doc(baseline):
        baseline = adapt_pytest_benchmark(baseline, default_tolerance_pct=default_tolerance_pct)
    if is_pytest_benchmark_doc(current):
        current = adapt_pytest_benchmark(current, default_tolerance_pct=default_tolerance_pct)
    baseline_metrics = baseline.get("metrics", baseline)
    current_metrics = current.get("metrics", current)

    for name, spec in baseline_metrics.items():
        baseline_stddev = None
        if isinstance(spec, dict) and "value" in spec:
            baseline_val = spec["value"]
            tolerance_pct = spec.get("tolerance_pct", default_tolerance_pct)
            direction = spec.get("direction", "higher_is_better")
            baseline_stddev = spec.get("stddev")
        else:
            baseline_val = spec if not isinstance(spec, dict) else spec.get("mean", spec.get("value"))
            tolerance_pct = default_tolerance_pct
            direction = "higher_is_better"

        current_val = current_metrics.get(name)
        if current_val is None:
            regressions.append(f"  MISSING: {name} not found in current results")
            continue

        current_stddev = None
        if isinstance(current_val, dict):
            current_stddev = current_val.get("stddev")
            current_val = current_val.get("mean", current_val.get("value"))

        if current_val is None:
            regressions.append(f"  MISSING: {name} has no numeric value in current results")
            continue

        if noise_guard_stddev > 0 and isinstance(baseline_val, (int, float)):
            stddev = baseline_stddev if isinstance(baseline_stddev, (int, float)) else current_stddev
            if (
                isinstance(stddev, (int, float))
                and stddev > 0
                and abs(current_val - baseline_val) <= noise_guard_stddev * stddev
            ):
                continue

        msg = compare_metric(name, baseline_val, current_val, tolerance_pct, direction)
        if msg:
            regressions.append(msg)

    return regressions


def generate_flame_graph(profile_path: str, output_path: str = "flame.svg") -> None:
    """Generate a flame graph SVG from a cProfile stats file.

    Uses the FlameGraph toolkit (flamegraph.pl) if available, otherwise
    falls back to a simplified cProfile-based summary.

    Args:
        profile_path: Path to a cProfile .stats file.
        output_path: Path for the output SVG or text summary.
    """
    try:
        import pstats

        p = pstats.Stats(profile_path)
        p.sort_stats("cumulative")

        # Try to use Brendan Gregg's FlameGraph toolkit
        flamegraph_pl = os.path.expanduser("~/FlameGraph/flamegraph.pl")
        if os.path.exists(flamegraph_pl):
            with tempfile.NamedTemporaryFile(mode="w", suffix=".folded", delete=False) as folded:
                folded_path = folded.name
                # Generate folded stack format
                pstats_script = (
                    f"import pstats; "
                    f"p = pstats.Stats('{profile_path}'); "
                    f"p.sort_stats('cumulative').print_stats(100)"
                )
            subprocess.run(
                ["perl", flamegraph_pl, "--title", "LLM Inference Profile"],
                stdin=open(folded_path) if os.path.exists(folded_path) else None,
                stdout=open(output_path, "w"),
                stderr=subprocess.DEVNULL,
            )
            os.unlink(folded_path)
            print(f"Flame graph saved to {output_path}")
        else:
            # Fallback: print top functions to text
            with open(output_path, "w") as f:
                f.write(f"Profile summary from {profile_path}\n")
                f.write("=" * 60 + "\n")
                p.stream = f
                p.print_stats(30)
            print(f"Profile summary saved to {output_path} (install FlameGraph for SVG graphs)")
    except ImportError:
        print("cProfile/pstats not available; skipping flame graph generation", file=sys.stderr)


def _maybe_generate_flame_graph(path: str, output_path: str) -> bool:
    """Generate a flame graph if *path* is a readable cProfile stats file.

    A missing path, a directory, or a non-.stats file is skipped with a note:
    a bad ``--flamegraph`` value must never abort the regression gate.
    """
    if not path or os.path.isdir(path) or not os.path.exists(path):
        print(
            f"NOTE: --flamegraph {path!r} is not a readable cProfile .stats file; "
            "skipping flame graph."
        )
        return False
    try:
        generate_flame_graph(path, output_path)
        return True
    except Exception as e:  # noqa: BLE001 - must never abort the gate
        print(f"NOTE: flame graph generation failed ({e}); skipping flame graph.")
        return False


def _git_diff_names(args: list[str]) -> list[str] | None:
    """Run ``git diff`` with *args*; return changed paths, or None on failure."""
    try:
        result = subprocess.run(
            ["git", "diff", "--name-only", *args],
            capture_output=True, text=True, check=False,
        )
    except (FileNotFoundError, OSError):
        return None
    if result.returncode != 0:
        return None
    return [f.strip() for f in result.stdout.splitlines() if f.strip()]


def get_git_diff_files(base: str | None = None) -> list[str] | None:
    """Return files changed relative to *base*.

    Resolution order: explicit *base* (``--git-base``), then ``GITHUB_BASE_REF``
    (set by GitHub Actions on pull_request events, diffed as
    ``origin/<base>...HEAD``), then the working tree vs HEAD.

    Returns None when no diff range can be determined (e.g. a clean committed
    checkout with no base ref).  Callers treat None as "run the full check" —
    the gate must fail toward checking, never toward a silent skip.
    """
    base = base or os.environ.get("GITHUB_BASE_REF") or None
    if base:
        for ref in (f"origin/{base}", base):
            changed = _git_diff_names(["-M", f"{ref}...HEAD"])
            if changed is not None:
                return changed
    changed = _git_diff_names(["HEAD"])  # working tree vs HEAD
    if changed:
        return changed
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Performance regression detection for distributed LLM inference"
    )
    parser.add_argument("--baseline", default="benchmarks/baseline.json",
                        help="Path to baseline JSON file")
    parser.add_argument("--current", default=None,
                        help="Path to current results JSON file")
    parser.add_argument("--run", action="store_true",
                        help="Run benchmarks before checking")
    parser.add_argument("--model", default="TinyLlama-1.1B",
                        help="Model to benchmark")
    parser.add_argument("--output", default="benchmarks/results/current.json",
                        help="Output path for benchmark results")
    parser.add_argument("--flamegraph", nargs="?", const="", default=None,
                        help="Generate flame graph from cProfile .stats file "
                             "(bare flag = skip, no stats file given)")
    parser.add_argument("--output-flamegraph", default="flame.svg",
                        help="Output path for flame graph SVG")
    parser.add_argument("--update-baseline", action="store_true",
                        help="Update baseline with current results")
    parser.add_argument("--tolerance", type=float, default=10.0,
                        help="Default tolerance percentage (default: 10%%)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Alias for --tolerance; values <= 1.0 are read as a "
                             "fraction (0.10 = 10%%), larger values as a percentage")
    parser.add_argument("--git-aware", action="store_true",
                        help="Only check benchmarks affected by git diff")
    parser.add_argument("--git-base", default=None,
                        help="Base ref for --git-aware (default: GITHUB_BASE_REF, "
                             "then working tree vs HEAD)")
    parser.add_argument("--noise-guard-stddev", type=float, default=0.0,
                        help="Ignore regressions smaller than N * stddev "
                             "(default: 0 = disabled)")

    args = parser.parse_args()

    if args.threshold is not None:
        args.tolerance = args.threshold * 100.0 if args.threshold <= 1.0 else args.threshold

    # Flame graph generation (never blocks or short-circuits the gate: a
    # directory or unreadable path is skipped with a note, and the regression
    # comparison below still runs).
    if args.flamegraph:
        _maybe_generate_flame_graph(args.flamegraph, args.output_flamegraph)
    elif args.flamegraph == "":
        print("NOTE: --flamegraph given without a .stats file; skipping flame graph.")

    # Check if we need to run benchmarks
    did_run = False
    if args.run and args.current is None:
        print("Running benchmarks...")
        results = run_benchmarks(
            model=args.model,
            output_path=args.output,
        )
        did_run = True
        current_path = args.output
        save_json({"metrics": results}, current_path)
        print(f"Results saved to {current_path}")
    elif args.current:
        current_path = args.current
    else:
        parser.print_help()
        sys.exit(1)

    # Load baseline
    baseline_path = args.baseline
    if not os.path.exists(baseline_path):
        # Bootstrap: a --run that produced clean results may seed the baseline
        # (the missing-baseline error below has always told users to do this,
        # but nothing actually wrote the file).
        if did_run:
            current = load_json(current_path)
            failed = [
                name for name, val in current.get("metrics", {}).items()
                if isinstance(val, dict) and "error" in val
            ]
            if failed:
                print(
                    f"ERROR: Baseline not found at {baseline_path} and the "
                    f"--run produced failed benchmarks ({', '.join(failed)}); "
                    "not seeding a baseline from a failed run.",
                    file=sys.stderr,
                )
                sys.exit(1)
            save_json(current, baseline_path)
            print(f"Seeded baseline at {baseline_path} from this run.")
            sys.exit(0)
        print(f"ERROR: Baseline not found at {baseline_path}. "
              f"Run with --run to create one.", file=sys.stderr)
        sys.exit(1)

    baseline_raw = load_json(baseline_path)
    current_raw = load_json(current_path)
    # Accept pytest-benchmark output ({"benchmarks": [...]}) as well as the
    # repo's {"metrics": {...}} shape; non-pytest docs pass through unchanged.
    baseline = _normalize_benchmark_doc(baseline_raw, args.tolerance)
    current = _normalize_benchmark_doc(current_raw, args.tolerance)

    # Git-aware: only skip when we positively know nothing changed. An
    # undeterminable diff (clean committed checkout, no base ref) runs the
    # full check — never silently exits 0.
    if args.git_aware:
        changed = get_git_diff_files(args.git_base)
        if changed is None:
            print("NOTE: no git diff range available; running full benchmark check.")
        elif not changed:
            print("No files changed; skipping benchmark check")
            sys.exit(0)

    # Check regressions
    regressions = check_regression(
        baseline,
        current,
        default_tolerance_pct=args.tolerance,
        noise_guard_stddev=args.noise_guard_stddev,
    )

    if regressions:
        print("\n" + "=" * 60)
        print("PERFORMANCE REGRESSION DETECTED")
        print("=" * 60)
        for msg in regressions:
            print(msg)
        print(
            f"\n{len(regressions)} regression(s) found. "
            "Review changes, optimize, or update baseline with --update-baseline."
        )
        sys.exit(1)
    else:
        print("No regressions detected. All metrics within tolerance thresholds.")

    # Update baseline if requested. Persist the ORIGINAL recorded shape (not
    # the adapted metrics dict) so a pytest-benchmark baseline stays in
    # pytest-benchmark format for the next comparison.
    if args.update_baseline:
        save_json(current_raw, baseline_path)
        print(f"Baseline updated to {baseline_path}")


if __name__ == "__main__":
    main()
