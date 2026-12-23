"""Regression tests for the Locust SLO gate (tests/load/locust/slo_check.py).

Two defects fixed 2026-12-24:
1. ``--error-rate`` help string contained a literal ``%`` — argparse
   %-formats help text, so ``slo_check.py --help`` (and every invocation)
   crashed on Python 3.12+ with ``ValueError: unsupported format character``.
2. ``check_slo`` read Locust 1.x column names (``Average 95% Response Time``,
   ``Num Requests``, ``Num Failures``) while Locust 2.x writes ``95%``,
   ``Request Count``, ``Failure Count`` — every modern CSV parsed as
   p95=0 / 0 requests / 0 failures and passed vacuously, even at a 99%
   failure rate.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tests.load.locust.slo_check import check_slo

_SCRIPT = Path(__file__).resolve().parent / "locust" / "slo_check.py"


def _write_csv(tmp_path: Path, header: str, row: str) -> Path:
    p = tmp_path / "stats.csv"
    p.write_text(header + "\n" + row + "\n", encoding="utf-8")
    return p


MODERN_HEADER = "Type,Name,Request Count,Failure Count,50%,95%,99%"
OLD_HEADER = (
    "Type,Name,Average Median Response Time,Average 95% Response Time,"
    "Average 99% Response Time,Num Requests,Num Failures"
)


class TestCheckSloColumns:
    def test_modern_locust_csv_failing_is_rejected(self, tmp_path):
        csv_path = _write_csv(
            tmp_path, MODERN_HEADER, ",Aggregated,100,99,100,12000,15000"
        )
        assert check_slo(str(csv_path), 5000, 10000, 0.01) is False

    def test_modern_locust_csv_passing_is_accepted(self, tmp_path):
        csv_path = _write_csv(
            tmp_path, MODERN_HEADER, ",Aggregated,100,0,100,200,300"
        )
        assert check_slo(str(csv_path), 5000, 10000, 0.01) is True

    def test_old_locust_csv_still_accepted(self, tmp_path):
        csv_path = _write_csv(
            tmp_path, OLD_HEADER, ",Aggregated,100,200,300,100,0"
        )
        assert check_slo(str(csv_path), 5000, 10000, 0.01) is True

    def test_missing_aggregated_row_fails(self, tmp_path):
        csv_path = _write_csv(tmp_path, MODERN_HEADER, "POST,/x,1,0,1,2,3")
        assert check_slo(str(csv_path), 5000, 10000, 0.01) is False


class TestCliStarts:
    def test_help_does_not_crash_on_percent_in_help_text(self):
        """argparse help strings with a bare % crash on Python 3.12+."""
        proc = subprocess.run(
            [sys.executable, str(_SCRIPT), "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert "--error-rate" in proc.stdout
