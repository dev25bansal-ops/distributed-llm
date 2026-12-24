"""Compatibility shim — canonical module: ``distllm.observability.exporter_datadog``.

This file used to be a standalone, stale copy of the Datadog / New Relic
exporter.  It drifted from the live implementation (missing the HTTP retry /
backoff and the OTLP span-id helpers).  The canonical implementation now
lives in ``distllm.observability.exporter_datadog``; this module only
re-exports it so legacy ``from integrations.datadog_monitoring import ...``
imports keep working and get the fixed code.

Environment variables, configuration and usage are documented in the
canonical module.
"""

from __future__ import annotations

from distllm.observability.exporter_datadog import (
    DatadogMetricsExporter,
    _dd_type,
    _format_tag,
    _LogEntry,
    _MetricPoint,
    _nr_type,
    _percentile,
    _sorted_tags,
    _TraceBatch,
)

__all__ = ["DatadogMetricsExporter"]
