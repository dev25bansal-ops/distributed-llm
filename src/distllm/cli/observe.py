"""distllm system observe — Observability-as-a-product CLI.

Launches a complete distributed inference debugging stack:
- Prometheus metrics endpoint
- Grafana dashboards (auto-provisioned)
- Loki log aggregation
- Real-time WebSocket dashboard

Usage::

    distllm system observe                          # Start full stack
    distllm system observe --metrics-only           # Just Prometheus metrics
    distllm system observe --dashboard-port 3000    # Custom Grafana port
    distllm system observe --loki-url http://loki:3100  # External Loki
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from distllm.cli.http_client import make_console


def _find_project_root() -> Path:
    """Find the project root (contains deploy/ directory).

    ``src/distllm/deploy/`` is an installed package, not the repo root, so the
    search skips it and keeps walking.  Only a *real* checkout's root — which
    also has ``src/`` and ``pyproject.toml`` — is accepted.
    """
    cur = Path(__file__).resolve()
    for parent in cur.parents:
        deploy = parent / "deploy"
        if not deploy.is_dir():
            continue
        # The package's own deploy/ dir is not the project root.
        if (parent / "src" / "distllm" / "deploy").is_dir():
            continue
        return parent
    return cur.parent.parent


def _observability_output_dir() -> Path:
    """Directory that generated observability configs are written to.

    Never a source directory: output goes under the user's state directory
    (``~/.distllm/observability``) so a running ``system observe`` cannot pollute
    the installed package or the working tree.  ``DISTLLM_OBSERVE_DIR``
    overrides the location for operators who pin it elsewhere.
    """
    override = os.environ.get("DISTLLM_OBSERVE_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".distllm" / "observability"


def _check_port(port: int) -> bool:
    """Check if a port is already in use."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("localhost", port)) == 0


def _generate_grafana_dashboard() -> dict:
    """Generate a Grafana dashboard JSON for distributed inference."""
    return {
        "dashboard": {
            "title": "DistLLM — Distributed Inference",
            "tags": ["distllm", "llm", "inference"],
            "timezone": "browser",
            "panels": [
                {
                    "id": 1,
                    "title": "Request Throughput (tok/s)",
                    "type": "timeseries",
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 0},
                    "targets": [{"expr": "rate(distllm_tokens_generated_total[5m])"}],
                },
                {
                    "id": 2,
                    "title": "Request Latency (p50/p95/p99)",
                    "type": "timeseries",
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 0},
                    "targets": [
                        {"expr": "histogram_quantile(0.5, rate(distllm_request_duration_seconds_bucket[5m]))"},
                        {"expr": "histogram_quantile(0.95, rate(distllm_request_duration_seconds_bucket[5m]))"},
                        {"expr": "histogram_quantile(0.99, rate(distllm_request_duration_seconds_bucket[5m]))"},
                    ],
                },
                {
                    "id": 3,
                    "title": "Active Requests",
                    "type": "gauge",
                    "gridPos": {"h": 8, "w": 6, "x": 0, "y": 8},
                    "targets": [{"expr": "distllm_active_requests"}],
                },
                {
                    "id": 4,
                    "title": "GPU Utilization (%)",
                    "type": "gauge",
                    "gridPos": {"h": 8, "w": 6, "x": 6, "y": 8},
                    "targets": [{"expr": "distllm_gpu_utilization_percent"}],
                },
                {
                    "id": 5,
                    "title": "KV Cache Hit Rate",
                    "type": "gauge",
                    "gridPos": {"h": 8, "w": 6, "x": 12, "y": 8},
                    "targets": [{"expr": "distllm_kv_cache_hit_rate"}],
                },
                {
                    "id": 6,
                    "title": "Pipeline Strategy Distribution",
                    "type": "piechart",
                    "gridPos": {"h": 8, "w": 6, "x": 18, "y": 8},
                    "targets": [{"expr": "distllm_pipeline_strategy_total"}],
                },
                {
                    "id": 7,
                    "title": "Node Health",
                    "type": "table",
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 16},
                    "targets": [{"expr": "distllm_node_health"}],
                },
                {
                    "id": 8,
                    "title": "Federation Peers",
                    "type": "table",
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 16},
                    "targets": [{"expr": "distllm_federation_peers_total"}],
                },
                {
                    "id": 9,
                    "title": "Carbon Intensity (gCO2/kWh)",
                    "type": "timeseries",
                    "gridPos": {"h": 8, "w": 12, "x": 0, "y": 24},
                    "targets": [{"expr": "distllm_carbon_intensity_gco2_kwh"}],
                },
                {
                    "id": 10,
                    "title": "AutoML Strategy Selection",
                    "type": "timeseries",
                    "gridPos": {"h": 8, "w": 12, "x": 12, "y": 24},
                    "targets": [
                        {"expr": "rate(distllm_automl_strategy_sequential_total[5m])"},
                        {"expr": "rate(distllm_automl_strategy_overlap_total[5m])"},
                        {"expr": "rate(distllm_automl_strategy_staged_total[5m])"},
                        {"expr": "rate(distllm_automl_strategy_async_1f1b_total[5m])"},
                    ],
                },
            ],
            "refresh": "10s",
            "time": {"from": "now-1h", "to": "now"},
        },
        "overwrite": True,
    }


def _generate_grafana_datasources(loki_url: str, prometheus_url: str) -> dict:
    """Generate Grafana datasource provisioning config."""
    return {
        "apiVersion": 1,
        "datasources": [
            {
                "name": "Prometheus",
                "type": "prometheus",
                "access": "proxy",
                "url": prometheus_url,
                "isDefault": True,
                "editable": False,
            },
            {
                "name": "Loki",
                "type": "loki",
                "access": "proxy",
                "url": loki_url,
                "editable": False,
            },
        ],
    }


def _safe_print(console: Console, *args, **kwargs) -> None:
    """Print cosmetically: a console that cannot encode the glyphs (cp1252
    Windows without ``main.py``'s ``_force_utf8_output()``) must degrade to
    silence, never crash a command that already did its real work."""
    try:
        console.print(*args, **kwargs)
    except Exception:
        pass


def run_observe(
    coordinator_url: str = "http://localhost:8000",
    metrics_port: int = 9090,
    dashboard_port: int = 3000,
    loki_url: str = "http://localhost:3100",
    prometheus_url: str = "http://localhost:9090",
    metrics_only: bool = False,
    console: Console | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Launch the DistLLM observability stack.

    Blocks until interrupted (Ctrl+C) or until ``stop_event`` is set
    (tests only) — in both modes the metrics endpoint stays serving for
    the whole run.  Returns a process exit code: 0 after a graceful stop,
    1 when the metrics endpoint cannot bind.

    Args:
        coordinator_url: URL of the DistLLM coordinator API.
        metrics_port: Port for Prometheus metrics scraping.
        dashboard_port: Port for Grafana dashboard.
        loki_url: URL of Loki log aggregation.
        prometheus_url: URL of Prometheus server.
        metrics_only: Only expose metrics endpoint (no Grafana/Loki).
        console: Rich console for output.
        stop_event: Optional stop seam for tests; when unset, Ctrl+C is
            the only stop condition.
    """
    if console is None:
        console = make_console()
    _safe_print(console, "\n[bold cyan]DistLLM Observability Stack[/bold cyan]")
    _safe_print(console, "=" * 50)

    # 1. Start metrics endpoint.  Bind first — only claim success once the
    # socket is actually listening, otherwise the command used to print ✓
    # and exit 0 with the port dead.
    try:
        metrics_server = _start_metrics_server(coordinator_url, metrics_port)
    except OSError as exc:
        console.print(
            f"\n[red]✗ Metrics endpoint failed to bind on port {metrics_port}: {exc}[/red]"
        )
        console.print(
            "[red]Is another process already using this port? "
            "Pick a different --metrics-port.[/red]"
        )
        return 1
    # Cosmetic prints after a successful bind must never tear the live
    # server down (_safe_print): on a cp1252 console the ✓ glyph crashes
    # Rich's legacy Windows renderer when this module is used without
    # main.py's _force_utf8_output() having run (tests, library use), and
    # that crash used to shut the just-bound endpoint down in the finally.
    _safe_print(console, f"\n[green]✓[/green] Metrics endpoint: http://localhost:{metrics_port}/metrics")

    try:
        if metrics_only:
            _safe_print(console, "\n[dim]Metrics-only mode. Use --dashboard-port to enable Grafana.[/dim]")
            _safe_print(console, "\n[bold]Prometheus scrape config:[/bold]")
            _safe_print(console, "  scrape_configs:")
            _safe_print(console, "    - job_name: 'distllm'")
            _safe_print(console, "      static_configs:")
            _safe_print(console, f"        - targets: ['localhost:{metrics_port}']")
        else:
            _provision_grafana(
                console=console,
                metrics_port=metrics_port,
                dashboard_port=dashboard_port,
                loki_url=loki_url,
                prometheus_url=prometheus_url,
            )

        _safe_print(console, "\n[dim]Press Ctrl+C to stop the metrics server.[/dim]")
        _serve_until_stopped(stop_event)
    finally:
        # _start_metrics_server may return None (the port was busy, or a test
        # stubs it out); shutting down unconditionally turned that into an
        # AttributeError raised from a finally block, masking whatever the
        # body was actually doing.
        if metrics_server is not None:
            metrics_server.shutdown()
            metrics_server.server_close()

    _safe_print(console, "\n[yellow]Observability stack stopped.[/yellow]")
    return 0


def _provision_grafana(
    console: Console,
    metrics_port: int,
    dashboard_port: int,
    loki_url: str,
    prometheus_url: str,
) -> None:
    """Write Grafana provisioning files and print the stack summary."""
    # Write under the runtime state dir — never inside the installed package
    # or the source tree.
    grafana_dir = _observability_output_dir() / "grafana"
    grafana_dir.mkdir(parents=True, exist_ok=True)

    dashboard_json = _generate_grafana_dashboard()
    dashboard_path = grafana_dir / "distllm-dashboard.json"
    dashboard_path.write_text(json.dumps(dashboard_json, indent=2))

    datasources = _generate_grafana_datasources(loki_url, prometheus_url)
    ds_path = grafana_dir / "datasources.yaml"
    ds_path.write_text(json.dumps(datasources, indent=2))

    provisioning_dir = grafana_dir / "provisioning"
    provisioning_dir.mkdir(exist_ok=True)
    (provisioning_dir / "dashboards.yaml").write_text(json.dumps({
        "apiVersion": 1,
        "providers": [{
            "name": "DistLLM",
            "orgId": 1,
            "folder": "DistLLM",
            "type": "file",
            "disableDeletion": False,
            "updateIntervalSeconds": 30,
            "options": {"path": str(grafana_dir)},
        }],
    }, indent=2))

    console.print(f"[green]✓[/green] Grafana dashboard: {dashboard_path}")
    console.print(f"[green]✓[/green] Datasources: {ds_path}")

    # 3. Print summary
    console.print("\n[bold]Observability Stack Summary:[/bold]")
    console.print(f"  Metrics:   http://localhost:{metrics_port}/metrics")
    console.print(f"  Dashboard: http://localhost:{dashboard_port}")
    console.print(f"  Loki:      {loki_url}")
    console.print(f"  Prometheus: {prometheus_url}")

    console.print("\n[bold]Quick Start:[/bold]")
    console.print("  1. Start Prometheus:  prometheus --config.file=prometheus.yml")
    console.print("  2. Start Loki:        loki -config.file=loki.yaml")
    console.print("  3. Start Grafana:     grafana-server --homepath=/usr/share/grafana \\")
    console.print(f"                         cfg:paths.provisioning={provisioning_dir}")


def _serve_until_stopped(stop_event: threading.Event | None) -> None:
    """Block until Ctrl+C or ``stop_event`` is set.

    A 0.5 s poll keeps the wait responsive to Ctrl+C on Windows, where a
    bare ``Event.wait()`` without timeout can swallow interrupts.
    """
    ev = stop_event if stop_event is not None else threading.Event()
    try:
        while not ev.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass


def _start_metrics_server(coordinator_url: str, port: int):
    """Start a Prometheus-compatible metrics endpoint.

    Binds synchronously so callers learn immediately whether the port is
    available (OSError propagates), then serves in a daemon thread.
    A port already served on localhost is rejected up front: binding
    0.0.0.0 does not conflict with a foreign 127.0.0.1 listener on Windows,
    and the advertised localhost URL would then reach that listener instead
    of this server.
    Returns the live :class:`http.server.HTTPServer` so the caller can
    shut it down.
    """
    from http.server import BaseHTTPRequestHandler, HTTPServer

    # Uptime is seconds since this endpoint started serving — never a unix
    # epoch, which would make rate()/restart detection meaningless.
    started_at = time.monotonic()

    class MetricsHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/metrics":
                metrics = _collect_metrics(coordinator_url, started_at)
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.end_headers()
                self.wfile.write(metrics.encode())
            elif self.path == "/health":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"status": "healthy"}).encode())
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format, *args):
            pass  # Suppress request logging

    # A foreign listener on 127.0.0.1:<port> does not make the 0.0.0.0 bind
    # below fail (Windows allows it), but it shadows the advertised
    # localhost URL — refuse instead of claiming a dead endpoint.
    if _check_port(port):
        raise OSError(
            f"port {port} is already in use on localhost by another process"
        )

    server = HTTPServer(("0.0.0.0", port), MetricsHandler)
    thread = threading.Thread(
        target=server.serve_forever,
        daemon=True,
        name="distllm-metrics-server",
    )
    thread.start()
    return server


# ── metrics collection cache ────────────────────────────────────────────────
# A scrape must answer instantly even when the coordinator is unreachable:
# the upstream probe costs seconds per address family on Windows, so the
# handler serves the last probed metrics dict while it is younger than
# the TTL. The uptime line is always rendered fresh (see _render_metrics),
# so a cache hit still reports a current distllm_uptime_seconds.
_METRICS_CACHE_TTL = 5.0
_METRICS_CACHE: dict[str, tuple[float, dict]] = {}


def _render_metrics(metrics: dict, started_at: float | None) -> str:
    """Render one metrics payload as Prometheus text exposition format."""
    lines: list[str] = []
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            metric_name = f"distllm_{key}"
            lines.append(f"# TYPE {metric_name} gauge")
            lines.append(f"{metric_name} {value}")
    lines.append("# TYPE distllm_up gauge")
    lines.append("distllm_up 1")
    lines.append("# TYPE distllm_uptime_seconds gauge")
    uptime = time.monotonic() - started_at if started_at is not None else 0.0
    lines.append(f"distllm_uptime_seconds {uptime:.3f}")
    return "\n".join(lines) + "\n"


def _collect_metrics(coordinator_url: str, started_at: float | None = None) -> str:
    """Collect metrics from the coordinator and format as Prometheus text.

    ``started_at`` is a :func:`time.monotonic` timestamp marking when the
    metrics endpoint began serving; ``distllm_uptime_seconds`` is the time
    elapsed since then (not the wall clock).

    Scrapes must never block on the upstream probe: httpx against a dead
    coordinator costs a full connect timeout per address family (seconds
    on Windows), which blows past typical scraper deadlines. Cache the
    last body for a few seconds and refresh inline only when stale; the
    very first scrape after a start may still pay one probe.
    """
    import httpx

    now = time.monotonic()
    cache = _METRICS_CACHE.get(coordinator_url)
    if cache is not None and now - cache[0] < _METRICS_CACHE_TTL:
        return _render_metrics(cache[1], started_at)

    metrics: dict = {}
    try:
        # A tight connect budget: httpx applies the connect timeout per
        # address family, and on Windows "localhost" resolves to both ::1 and
        # 127.0.0.1, so a dead coordinator could otherwise hold the first
        # scrape for ~4x the nominal timeout and blow a scraper's deadline.
        resp = httpx.get(
            f"{coordinator_url}/v1/pipeline/metrics",
            timeout=httpx.Timeout(2.0, connect=0.5),
        )
        if resp.status_code == 200:
            metrics = resp.json()
    except Exception:
        # best-effort: failure is non-fatal (coordinator may be down).
        pass

    _METRICS_CACHE[coordinator_url] = (now, metrics)
    return _render_metrics(metrics, started_at)
