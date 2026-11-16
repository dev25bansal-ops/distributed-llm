"""``distllm autopsy`` — post-mortem analysis tool for DistLLM clusters.

Collects logs, metrics, configuration, and system state into a single
diagnostic report for troubleshooting failures.

Usage::

    distllm autopsy                          # Full autopsy report
    distllm autopsy --since 1h               # Last hour only
    distllm autopsy --output report.zip      # Custom output path
    distllm autopsy --quick                  # Quick health check only
    distllm autopsy --nodes node1,node2      # Specific nodes

The report includes:
  - Coordinator logs (last N lines)
  - Worker node health check history
  - gRPC connection states
  - System metrics (CPU, memory, GPU)
  - Configuration files
  - Recent error traces
  - KV cache statistics
  - Request latency histograms
  - Node topology snapshot
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from distllm.cli.http_client import resolve_api_key

# The admin routes every full autopsy depends on. When all of these come back
# 401 the report is empty of real data, so the run must not be reported as a
# success (a zip full of {"code": 401} bodies used to print "Health: healthy"
# and exit 0).
_AUTH_CORE_SECTIONS = ("nodes", "scheduler", "cache", "recent_requests")


def _looks_like_auth_failure(value: Any) -> bool:
    """True if a collected section is an auth-error envelope, not data.

    The API's error path is ``{"error": {"message": "Unauthorized: invalid API
    key", "code": "401"}}`` (``code`` is a string on the standard path, an int
    on some routes); the debug routes raise FastAPI's ``{"detail": "Invalid
    admin key"}``. Only the envelope is inspected -- NOT arbitrary nested
    payloads -- because ``/v1/debug/recent`` legitimately lists past requests
    that themselves returned 401, and those must not flag the whole report.
    """
    if not isinstance(value, dict):
        return False

    objects = [value]
    err = value.get("error")
    if isinstance(err, dict):
        objects.append(err)
    detail = value.get("detail")
    if isinstance(detail, dict):
        objects.append(detail)

    for obj in objects:
        code = obj.get("code")
        if code == 401 or str(code) == "401":
            return True
        message = obj.get("message") or obj.get("detail") or ""
        if isinstance(message, str):
            lowered = message.lower()
            if "unauthorized" in lowered:
                return True
            # api/routes/debug.py raises HTTPException(401, "Invalid admin key")
            # / "Missing authorization" -- 401s without the word "unauthorized".
            if obj is value and lowered in ("invalid admin key", "missing authorization"):
                return True
    return False


def _collection_error(value: Any) -> str:
    """Error text if *value* is a bare ``{"error": ...}`` stub, else "".

    ``_fetch_json`` and the metrics fetch record transport failures
    (connection refused, timeout, non-JSON body) as ``{"error": "..."}`` in
    place of the payload. A report whose coordinator sections are all such
    stubs contains no cluster data at all.
    """
    if not isinstance(value, dict) or set(value) != {"error"}:
        return ""
    err = value["error"]
    if isinstance(err, dict):
        return str(err.get("message") or err.get("detail") or err)
    return str(err)


def _looks_like_collection_error(value: Any) -> bool:
    """True if *value* is an ``{"error": ...}`` stub rather than data."""
    return bool(_collection_error(value))


def _finish_report(
    data: dict,
    output_path: str,
    rejected_sections: set[str],
) -> str:
    """Write the report, surface auth/transport failures, fail hard when total.

    A 401 from one admin route still leaves a partially useful report, so it
    only produces a warning; when every core admin section was rejected the
    report contains nothing diagnostic and the command exits non-zero. Same
    rule for an unreachable coordinator: the local data (system, GPU, configs)
    is still written, but a run that collected nothing from the coordinator
    must not exit 0 with a bare "Health: unknown".
    """
    failed: list[str] = []
    unreachable: list[str] = []
    coordinator_sections = ("health", "metrics", *_AUTH_CORE_SECTIONS)
    for section in coordinator_sections:
        if section not in data:
            continue
        if section in rejected_sections or _looks_like_auth_failure(data.get(section)):
            failed.append(section)
        elif _looks_like_collection_error(data.get(section)):
            unreachable.append(section)
    if failed:
        data["auth_failures"] = failed
    if unreachable:
        data["unreachable_sections"] = unreachable

    path = _write_report(data, output_path)

    if unreachable:
        coordinator = data.get("coordinator", "the coordinator")
        print(
            f"WARNING: {len(unreachable)} section(s) could not be collected "
            f"from {coordinator}: {', '.join(unreachable)}",
            file=sys.stderr,
        )
        present = [s for s in coordinator_sections if s in data]
        if len(unreachable) == len(present):
            print(
                f"Error: the coordinator at {coordinator} returned no usable "
                "data; the report contains only locally collected diagnostics "
                "(system, GPU, config files) and must not be read as a cluster "
                "health report.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    if failed:
        print(
            f"WARNING: {len(failed)} admin section(s) were rejected with 401 "
            f"Unauthorized: {', '.join(failed)}",
            file=sys.stderr,
        )
        print(
            "The report is incomplete: those sections contain only the auth error. "
            "autopsy authenticates with resolve_api_key() -- set API_KEY or "
            "DISTLLM_API_KEY, or run from a directory containing .distllm/api_key.",
            file=sys.stderr,
        )
        core_present = [s for s in _AUTH_CORE_SECTIONS if s in data]
        all_core_rejected = bool(core_present) and all(s in failed for s in core_present)
        quick_health_rejected = bool(data.get("quick")) and "health" in failed
        if all_core_rejected or quick_health_rejected:
            print(
                "Error: the coordinator rejected this CLI's API key; the report "
                "contains no usable cluster data.",
                file=sys.stderr,
            )
            raise SystemExit(1)

    return path


def collect_autopsy(
    coordinator_host: str = "localhost",
    coordinator_port: int = 8000,
    since_minutes: int = 60,
    output_path: str = "",
    quick: bool = False,
    nodes: list[str] | None = None,
) -> str:
    """Collect all diagnostic data into a zip report.

    Args:
        coordinator_host: Coordinator API host.
        coordinator_port: Coordinator API port.
        since_minutes: How far back to look for logs.
        output_path: Output zip path (auto-generated if empty).
        quick: If True, only collect health and basic metrics.
        nodes: Specific node IDs to collect data from.

    Returns:
        Path to the generated report zip.
    """
    if not output_path:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"distllm-autopsy-{timestamp}.zip"

    data: dict[str, Any] = {
        "timestamp": time.time(),
        "collector": "distllm cluster autopsy",
        "since_minutes": since_minutes,
        "quick": quick,
        "coordinator": f"{coordinator_host}:{coordinator_port}",
    }

    base_url = f"http://{coordinator_host}:{coordinator_port}"

    # Every other CLI command authenticates through the shared resolver; the
    # autopsy fetches admin routes (/api/cluster/nodes, /v1/scheduler/stats,
    # /api/metrics/cache, /v1/debug/recent) and used to send no key at all, so
    # a report against a running cluster was a zip full of 401s.
    api_key = resolve_api_key()
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    rejected_sections: set[str] = set()

    def _fetch_json(section: str, url: str) -> Any:
        """GET *url* as JSON; record and survive failures like before."""
        try:
            resp = httpx.get(url, timeout=5, headers=headers)
            if resp.status_code == 401:
                rejected_sections.add(section)
            return resp.json()
        except Exception as e:
            # CQ-08: failure is recorded in the output value (visible to the caller); not propagated.
            return {"error": str(e)}

    # 1. Health check
    data["health"] = _fetch_json("health", f"{base_url}/health")

    if quick:
        return _finish_report(data, output_path, rejected_sections)

    # 2. Metrics
    try:
        resp = httpx.get(f"{base_url}/metrics", timeout=5, headers=headers)
        if resp.status_code == 401:
            rejected_sections.add("metrics")
        data["metrics"] = resp.text[:100000]
    except Exception as e:
        # CQ-08: failure is recorded in the output value (visible to the caller); not propagated.
        data["metrics"] = {"error": str(e)}

    # 3. Node list (filtered to --nodes when the caller asked for specific
    #    nodes; the flag used to be parsed at the argparse entry point and
    #    then silently dropped)
    if nodes:
        data["requested_nodes"] = list(nodes)
    node_data = _fetch_json("nodes", f"{base_url}/api/cluster/nodes")
    if nodes:
        node_list = node_data.get("nodes") if isinstance(node_data, dict) else node_data
        if isinstance(node_list, list):
            wanted = set(nodes)
            filtered = [
                n for n in node_list
                if isinstance(n, dict) and str(n.get("node_id")) in wanted
            ]
            if isinstance(node_data, dict):
                node_data = {**node_data, "nodes": filtered}
            else:
                node_data = filtered
    data["nodes"] = node_data

    # 4. Scheduler stats
    data["scheduler"] = _fetch_json("scheduler", f"{base_url}/v1/scheduler/stats")

    # 5. KV cache stats
    data["cache"] = _fetch_json("cache", f"{base_url}/api/metrics/cache")

    # 6. Recent errors
    data["recent_requests"] = _fetch_json(
        "recent_requests", f"{base_url}/v1/debug/recent?limit=50"
    )

    # 7. Configuration files
    config_files = [
        "config.yaml",
        os.path.expanduser("~/.config/distllm/config.yaml"),
        ".env",
    ]
    configs = {}
    for cf in config_files:
        if os.path.exists(cf):
            try:
                with open(cf) as f:
                    configs[cf] = f.read()[:10000]
            except Exception:
                # CQ-08: best-effort: failure is non-fatal (optional capability / telemetry / cleanup).
                pass
    data["config_files"] = configs

    # 8. System info
    try:
        import psutil
        data["system"] = {
            "cpu_percent": psutil.cpu_percent(interval=1),
            "cpu_count": psutil.cpu_count(),
            "memory": {
                "total_gb": round(psutil.virtual_memory().total / 1e9, 2),
                "used_gb": round(psutil.virtual_memory().used / 1e9, 2),
                "percent": psutil.virtual_memory().percent,
            },
            "disk": {
                "total_gb": round(psutil.disk_usage("/").total / 1e9, 2),
                "free_gb": round(psutil.disk_usage("/").free / 1e9, 2),
                "percent": psutil.disk_usage("/").percent,
            },
        }
    except ImportError:
        data["system"] = {"error": "psutil not installed"}
    except Exception as e:
        # psutil is a diagnostic probe, not a dependency of the thing being
        # diagnosed. On some kernels cpu_percent raises (observed on CI:
        # "TypeError: scputimes.__new__() missing 10 required positional
        # arguments"), and letting that escape killed the whole autopsy command
        # -- the report a user runs precisely when something is already wrong.
        # Record the probe's failure and carry on.
        data["system"] = {"error": f"psutil probe failed: {e}"}

    # 9. GPU info
    try:
        import torch
        gpu_info = []
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpu_info.append({
                    "id": i,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / 1e9, 2),
                    "allocated_gb": round(torch.cuda.memory_allocated(i) / 1e9, 2),
                    "reserved_gb": round(torch.cuda.memory_reserved(i) / 1e9, 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                })
        data["gpu"] = gpu_info
    except Exception:
        # CQ-08: intentional fail-open: empty-container fallback assigned on failure.
        data["gpu"] = []

    # 10. Log tail from journal/systemd
    try:
        log_lines = subprocess.run(
            ["journalctl", "-u", "distllm*", "--since", f"{since_minutes} min ago",
             "--no-pager", "-n", "1000"],
            capture_output=True, text=True, timeout=10,
        )
        if log_lines.stdout:
            data["systemd_logs"] = log_lines.stdout[-100000:]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # 11. Docker container status (if applicable)
    try:
        docker_ps = subprocess.run(
            ["docker", "ps", "--filter", "name=distllm", "--format",
             "{{.Names}}\t{{.Status}}\t{{.Ports}}"],
            capture_output=True, text=True, timeout=10,
        )
        if docker_ps.stdout:
            data["docker_containers"] = docker_ps.stdout.strip().split("\n")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return _finish_report(data, output_path, rejected_sections)


def _write_report(data: dict, output_path: str) -> str:
    """Write the autopsy data to a zip file."""
    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("report.json", json.dumps(data, indent=2, default=str))

        # Separate files for easy reading
        if "systemd_logs" in data:
            zf.writestr("logs/systemd.log", data["systemd_logs"][:100000])
        if "metrics" in data and isinstance(data["metrics"], str):
            zf.writestr("metrics/prometheus.txt", data["metrics"][:100000])
        if "config_files" in data:
            for path, content in data["config_files"].items():
                zf.writestr(f"config/{os.path.basename(path)}", content)

    print(f"Autopsy report saved to {output_path}")
    health = data.get("health", {})
    if _looks_like_auth_failure(health):
        print("  Health: unknown (health endpoint rejected the request with 401)")
    elif _looks_like_collection_error(health):
        coordinator = data.get("coordinator", "the coordinator")
        print(
            f"  Health: unknown (could not reach {coordinator}: "
            f"{health.get('error')})"
        )
    elif data.get("auth_failures"):
        # A status from a partial report must not be read as "everything is
        # fine" -- the admin sections that would confirm it were rejected.
        print(
            "  Health: not verified (admin route(s) rejected the API key; "
            "report is incomplete)"
        )
    else:
        status = health.get("status", "unknown") if isinstance(health, dict) else "unknown"
        print(f"  Health: {status}")
    nodes_data = data.get("nodes", {})
    if _looks_like_collection_error(nodes_data):
        print("  Nodes: unknown (node list could not be collected)")
    elif _looks_like_auth_failure(nodes_data):
        print("  Nodes: unknown (node list was rejected with 401)")
    elif isinstance(nodes_data, dict):
        node_list = nodes_data.get("nodes", [])
        node_count = len(node_list) if isinstance(node_list, (list, dict)) else "unknown"
        print(f"  Nodes: {node_count}")
    elif isinstance(nodes_data, int):
        print(f"  Nodes: {nodes_data}")
    else:
        print("  Nodes: unknown")
    print(f"  GPU: {len(data.get('gpu', []))} devices")
    return output_path


def main() -> None:
    """CLI entry point for distllm autopsy."""
    import argparse

    parser = argparse.ArgumentParser(
        description="DistLLM post-mortem analysis tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  distllm autopsy                          # Full report
  distllm autopsy --since 1h               # Last hour
  distllm autopsy --quick                  # Health check only
  distllm autopsy --output report.zip      # Custom output
  distllm autopsy --host coord --port 8000  # Remote coordinator
        """,
    )
    parser.add_argument("--host", default="localhost", help="Coordinator host")
    parser.add_argument("--port", type=int, default=8000, help="Coordinator port")
    parser.add_argument("--since", default="1h", help="Time window (e.g., 1h, 30m, 2d)")
    parser.add_argument("--output", "-o", default="", help="Output zip path")
    parser.add_argument("--quick", action="store_true", help="Quick health check only")
    parser.add_argument("--nodes", default="", help="Comma-separated node IDs")

    args = parser.parse_args()

    # Parse time window
    since_minutes = _parse_duration(args.since)
    nodes = [n.strip() for n in args.nodes.split(",") if n.strip()] if args.nodes else None

    print(f"DistLLM Autopsy — Collecting diagnostics (last {since_minutes} minutes)")
    print(f"Coordinator: {args.host}:{args.port}")
    if args.quick:
        print("Mode: Quick (health only)")
    print()

    try:
        report_path = collect_autopsy(
            coordinator_host=args.host,
            coordinator_port=args.port,
            since_minutes=since_minutes,
            output_path=args.output,
            quick=args.quick,
            nodes=nodes,
        )
        print(f"\nReport: {report_path}")
    except Exception as e:
        # CQ-08: failure is surfaced via console output; not propagated.
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


def _parse_duration(s: str) -> int:
    """Parse a duration string like '1h', '30m', '2d' into minutes."""
    s = s.strip().lower()
    if s.endswith("h"):
        return int(s[:-1]) * 60
    if s.endswith("m"):
        return int(s[:-1])
    if s.endswith("d"):
        return int(s[:-1]) * 1440
    return int(s)  # Default to minutes


if __name__ == "__main__":
    main()
