"""Shared completion checks for evaluation API and command responses."""

from __future__ import annotations

from math import isfinite
from typing import Any


def reports_completed(reports: Any, requested: list[str]) -> bool:
    if not isinstance(reports, dict) or not reports or set(reports) != set(requested):
        return False
    for report in reports.values():
        if not isinstance(report, dict) or report.get("status") != "completed":
            return False
        metrics = report.get("metrics")
        if not isinstance(metrics, dict):
            return False
        total, errors, score = (
            metrics.get(key) for key in ("total_samples", "error_samples", "mean_score")
        )
        if type(total) is not int or total < 1 or type(errors) is not int or errors != 0:
            return False
        if type(score) not in (int, float) or not isfinite(score) or not 0 <= score <= 1:
            return False
    return True
