"""Performance SLO gate for CI pipeline.

Reads Locust CSV results and fails CI if SLO thresholds are exceeded.
"""

import argparse
import csv
import sys


# Host-appropriate p95 limits for .github/workflows/load-testing.yml, which
# runs on a shared, CPU-only GitHub-hosted runner. These are CI regression
# limits, not production SLOs. Run 51255340498 measured 18s streaming p95 at
# 512 tokens and 15s mixed p95 at 256 tokens; CI now caps both at 64 tokens.
# The 10s/15s limits allow for CPU contention while still failing substantial
# regressions. Chat retains its tighter 5s limit, and every scenario also has
# a 1% error-rate limit. Other gates pass their own CLI thresholds.
CI_CPU_P95_THRESHOLDS_MS = {
    "chat": 5000,
    "streaming": 10000,
    "mixed": 15000,
}


def _col(row: dict, *names: str) -> str:
    """First present column among *names* (Locust 1.x and 2.x use different
    header names for the same numbers: '95%' vs 'Average 95% Response Time',
    'Request Count' vs 'Num Requests', 'Failure Count' vs 'Num Failures').
    Locust writes 'N/A' for percentile cells when a run logged zero requests;
    those are treated as absent so the caller reports instead of crashing."""
    for name in names:
        if name in row and row[name] not in (None, "", "N/A"):
            return row[name]
    return "0"


def _percentile(row: dict, *names: str) -> float | None:
    """Numeric percentile value, or None when absent/'N/A'/non-numeric."""
    for name in names:
        raw = row.get(name)
        if raw in (None, "", "N/A"):
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
    return None


def check_slo(csv_path: str, p95_ms: float, p99_ms: float, error_rate: float) -> bool:
    """Check if Locust results meet SLO thresholds."""
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Name") == "Aggregated":
                total = int(_col(row, "Request Count", "Num Requests"))
                failures = int(_col(row, "Failure Count", "Num Failures"))
                p95_actual = _percentile(row, "95%", "Average 95% Response Time")
                p99_actual = _percentile(row, "99%", "Average 99% Response Time")
                if total == 0 or p95_actual is None or p99_actual is None:
                    # Zero requests or 'N/A' percentiles: the gate cannot judge
                    # the run, so it fails closed instead of passing vacuously.
                    print(f"SLO Check Results: FAIL — no usable latency data in {csv_path}")
                    return False
                actual_error_rate = failures / max(total, 1)

                print(f"SLO Check Results:")
                print(f"  p95 latency: {p95_actual:.0f}ms (threshold: {p95_ms:.0f}ms) {'PASS' if p95_actual <= p95_ms else 'FAIL'}")
                print(f"  p99 latency: {p99_actual:.0f}ms (threshold: {p99_ms:.0f}ms) {'PASS' if p99_actual <= p99_ms else 'FAIL'}")
                print(f"  error rate: {actual_error_rate:.4f} (threshold: {error_rate:.4f}) {'PASS' if actual_error_rate <= error_rate else 'FAIL'}")

                failures_list = []
                if p95_actual > p95_ms:
                    failures_list.append(f"p95 latency {p95_actual:.0f}ms > {p95_ms:.0f}ms")
                if p99_actual > p99_ms:
                    failures_list.append(f"p99 latency {p99_actual:.0f}ms > {p99_ms:.0f}ms")
                if actual_error_rate > error_rate:
                    failures_list.append(f"error rate {actual_error_rate:.4f} > {error_rate:.4f}")

                if failures_list:
                    print(f"\nSLO violations:")
                    for f_msg in failures_list:
                        print(f"  - {f_msg}")
                    return False
                return True

    print("No aggregated row found in CSV")
    return False


def main():
    parser = argparse.ArgumentParser(description="Check Locust results against SLO thresholds")
    parser.add_argument("--csv", required=True, help="Path to Locust CSV stats file")
    parser.add_argument("--p95-latency-ms", type=float, default=5000, help="p95 latency threshold (ms)")
    parser.add_argument("--p99-latency-ms", type=float, default=10000, help="p99 latency threshold (ms)")
    parser.add_argument("--error-rate", type=float, default=0.01,
                        help="Maximum error rate (0.01 = 1%%)")
    args = parser.parse_args()

    passed = check_slo(args.csv, args.p95_latency_ms, args.p99_latency_ms, args.error_rate)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
