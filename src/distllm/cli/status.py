"""Cluster status command for DistLLM CLI.

`fetch_one_line_summary()` — single JSON payload with a one-line summary; used
by the top-level ``distllm status`` for shell prompts and cron jobs.

``distllm cluster status`` is a different command (in cli/cluster.py) that
renders the full Rich table. This module used to carry a second, unreferenced
copy of that table (show_status) whose docstring claimed cluster.py used it and
whose node-roster parsing had the envelope bug cluster.py already fixes; it was
deleted rather than maintained in parallel.

The top-level command emits a single colored line::

    OK    coordinator=localhost:8000  nodes=3  healthy=3  models=1  load=42%

Exit codes:
  0  cluster reachable and healthy
  1  cluster unreachable
  2  cluster reachable but degraded
"""

import json
from typing import Any

import httpx
import typer
from rich.console import Console

from distllm.cli.http_client import client_for, make_console


# ── One-line summary ──────────────────────────────────────────────


def fetch_one_line_summary(host: str, port: int, timeout: float = 3.0) -> str:
    """Hit ``/health`` and ``/v1/cluster/nodes``, return a JSON one-liner.

    Pure function — no console output. Returned JSON has fields
    ``status`` (``ok``/``degraded``/``unreachable``), ``coordinator``,
    ``nodes``, ``models``, ``load`` and the formatted ``line`` itself.
    """
    # `localhost` resolves to both ::1 and 127.0.0.1; httpx tries each in turn,
    # so a refused probe pays the connect budget once per family. Pin the IPv4
    # loopback for the common local case — that is where a local server listens.
    probe_host = "127.0.0.1" if host == "localhost" else host
    base_url = f"http://{probe_host}:{port}"
    summary: dict[str, Any] = {
        "status": "unreachable",
        "coordinator": f"{host}:{port}",
        "nodes": 0,
        "models": 0,
        "load": 0.0,
        "line": "",
    }

    try:
        with client_for(host, port, timeout=timeout, connect_timeout=0.75) as client:
            # /health — coordinator liveness
            try:
                health_resp = client.get(f"{base_url}/health")
                health_resp.raise_for_status()
                health = health_resp.json()
            except Exception:
                # CQ-08: failure is recorded in the output value (visible to the caller); not propagated.
                summary["line"] = (
                    f"DOWN  coordinator={host}:{port}  (health endpoint unreachable)"
                )
                # The coordinator is unreachable; do not spend two more connect
                # timeouts probing the node roster. On Windows each refused
                # connect costs ~1s, and `status` is documented for shell
                # prompts where that latency is the difference between usable
                # and not.
                return json.dumps(summary)

            # Node roster. /api/cluster/nodes is the live route; /admin/v1/nodes
            # is the admin alias. /v1/cluster/nodes and /v1/nodes never existed.
            nodes: list[dict[str, Any]] = []
            for path in ("/api/cluster/nodes", "/admin/v1/nodes"):
                try:
                    nodes_resp = client.get(f"{base_url}{path}")
                    if nodes_resp.status_code == 200:
                        data = nodes_resp.json()
                        if isinstance(data, dict):
                            nodes = list(data.get("nodes", []))
                        elif isinstance(data, list):
                            nodes = data
                        break
                except Exception:
                    # CQ-08: skip this item and continue with the rest (partial results are acceptable).
                    continue
            # Both roster routes are admin-gated: without an admin key they
            # 401 and `nodes` stays empty, which made a healthy 2-node cluster
            # read as DEGRADED (exit 2). /health already embeds the same roster
            # for any authenticated caller — use it when the admin routes fail.
            if not nodes and isinstance(health, dict):
                embedded = health.get("node_health")
                if isinstance(embedded, dict):
                    roster = embedded.get("nodes")
                    if isinstance(roster, dict):
                        nodes = list(roster.values())
                    elif isinstance(roster, list):
                        nodes = roster

            # /v1/models — model count. /health is unauthenticated, so a bad
            # API key still passes the liveness check while /v1/models answers
            # 401; swallowing that reported OK with models=0 under an invalid
            # credential. A rejected key (or an unreadable models payload)
            # means the count is unknown — say so instead of inventing 0.
            models: list[dict[str, Any]] = []
            models_known = True
            auth_rejected = False
            try:
                models_resp = client.get(f"{base_url}/v1/models")
                if models_resp.status_code == 200:
                    models_data = models_resp.json()
                    if isinstance(models_data, dict):
                        models = list(models_data.get("data", []))
                else:
                    models_known = False
                    auth_rejected = models_resp.status_code in (401, 403)
            except Exception:
                # CQ-08: best-effort: the count stays unknown (models=unknown) rather than 0.
                models_known = False

            healthy_nodes = sum(
                1
                for n in nodes
                if n.get("healthy") is True or n.get("status") == "ready"
            )
            total_nodes = len(nodes)

            # Aggregate memory pressure across reported nodes
            mem_used = 0.0
            mem_total = 0.0
            for n in nodes:
                mu = n.get("memory_used") or n.get("mem_used") or 0
                mt = n.get("memory_total") or n.get("mem_total") or 0
                if mt > 0:
                    mem_used += float(mu)
                    mem_total += float(mt)
            load = (mem_used / mem_total) if mem_total > 0 else 0.0

            overall = health.get("status", "unknown")
            if auth_rejected:
                # The liveness endpoint answered but the credential was
                # rejected: the health picture is unverified, not OK.
                status = "degraded"
            elif overall not in ("ok", "healthy"):
                status = "degraded"
            elif total_nodes > 0 and healthy_nodes < total_nodes:
                status = "degraded"
            else:
                status = "ok"

            summary.update(
                {
                    "status": status,
                    "nodes": total_nodes,
                    "models": len(models) if models_known else None,
                    "load": round(load, 3),
                }
            )

            models_field = str(len(models)) if models_known else "unknown"
            line = (
                f"{status.upper():4}  coordinator={host}:{port}  "
                f"nodes={total_nodes}  healthy={healthy_nodes}  "
                f"models={models_field}  load={load:.0%}"
            )
            if auth_rejected:
                line += "  (API key rejected: set DISTLLM_API_KEY or API_KEY)"
            summary["line"] = line
            return json.dumps(summary)

    except httpx.ConnectError:
        summary["line"] = f"DOWN  coordinator={host}:{port}  (connection refused)"
        return json.dumps(summary)
    except Exception as e:
        # CQ-08: failure is recorded in the output value (visible to the caller); not propagated.
        summary["line"] = f"DOWN  coordinator={host}:{port}  ({e})"
        return json.dumps(summary)


def parse_status_payload(payload: str) -> dict[str, Any]:
    """Parse the JSON payload returned by ``fetch_one_line_summary``."""
    try:
        return json.loads(payload)
    except (json.JSONDecodeError, TypeError):
        return {"status": "unreachable", "line": payload}


def render_status_line(line: str, status: str, console: Console) -> None:
    """Print a one-line status with color. Pure side effect."""
    style_map = {
        "ok": "green",
        "degraded": "yellow",
        "unreachable": "red",
    }
    style = style_map.get(status, "white")
    console.print(line, style=style)


def register(app: typer.Typer) -> None:
    """Attach the top-level ``status`` command."""

    @app.command("status")
    def status_command(
        host: str = typer.Option("localhost", "--host", help="API host"),
        port: int = typer.Option(8000, "--port", "-p", help="API port"),
        json_output: bool = typer.Option(False, "--json", help="Output JSON instead of colored line"),
    ) -> None:
        """One-line cluster health summary."""
        console = make_console()
        payload = fetch_one_line_summary(host, port)
        info = parse_status_payload(payload)

        if json_output:
            console.print_json(data=info)
        else:
            render_status_line(info["line"], info["status"], console)

        # Exit code for shell scripts
        code = {"ok": 0, "degraded": 2, "unreachable": 1}.get(info["status"], 1)
        if code != 0:
            raise typer.Exit(code)
