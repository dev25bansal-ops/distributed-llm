"""Scheduler visualisation command (``distllm system schedule-viz``)."""

from __future__ import annotations

import time

import typer
from loguru import logger

from distllm.cli.http_client import auth_headers as _cli_auth_headers
from distllm.cli.http_client import make_console

console = make_console()


def system_schedule_viz(
    host: str = typer.Option("localhost", help="Coordinator host"),
    port: int = typer.Option(8000, help="Coordinator API port"),
    output: str | None = typer.Option(None, "--output", "-o", help="HTML output file path"),
    last_n: int = typer.Option(20, "--last", "-n", help="Number of recent iterations to show"),
    api_key: str | None = typer.Option(None, "--api-key", help="[DEPRECATED] Use API_KEY env var instead. API key for authentication"),
):
    """Visualize scheduling decisions as ASCII timeline or HTML."""
    if api_key:
        logger.warning("--api-key is deprecated. Set API_KEY env var instead.")
    import httpx

    base_url = f"http://{host}:{port}"
    # The flag is deprecated in favour of the env var, so the env var must
    # actually be read: building headers only from --api-key meant the
    # recommended invocation was the one that got a 401.
    headers = _cli_auth_headers()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = httpx.get(f"{base_url}/v1/scheduler/stats", headers=headers, timeout=5.0)
        resp.raise_for_status()
        stats = resp.json()
    except Exception as e:
        console.print(f"[red]Error connecting to coordinator: {e}[/red]")
        raise typer.Exit(1)

    # Display current stats
    console.print("[bold]Scheduler Status[/bold]")
    console.print(f"  Active: {stats.get('active_requests', 0)}")
    console.print(f"  Pending: {stats.get('pending_requests', 0)}")
    console.print(f"  Preempted: {stats.get('preempted_requests', 0)}")
    console.print(f"  Iteration: {stats.get('iteration', 0)}")
    console.print(f"  Batch size: {stats.get('max_batch_size', 0)}")
    console.print(f"  Tokens/batch: {stats.get('max_tokens_per_batch', 0)}")
    console.print(f"  Prefill tokens: {stats.get('total_prefill_tokens', 0)}")
    console.print(f"  Decode tokens: {stats.get('total_decode_tokens', 0)}")

    advanced = stats.get("advanced", {})
    if advanced:
        console.print("\n[bold]Advanced Features[/bold]")
        for key, val in advanced.items():
            console.print(f"  {key}: {val}")

    if output:
        # The coordinator API only exposes current counters, not the
        # per-iteration history the visualizer's timeline needs — so a bare
        # visualizer rendered an empty "No scheduling history captured."
        # placeholder. Emit the live stats as the report instead: real
        # numbers now, rather than a truthful-but-empty page.
        rows = "".join(
            f"<tr><td>{key.replace('_', ' ')}</td><td>{val}</td></tr>"
            for key, val in stats.items()
            if not isinstance(val, (dict, list))
        )
        html = (
            "<!DOCTYPE html><html><head><title>DistLLM Scheduler Stats</title>"
            "<style>body{font-family:monospace;background:#1a1a2e;color:#e0e0e0;"
            "padding:20px}table{border-collapse:collapse}td{border:1px solid #333;"
            "padding:6px 10px}th{background:#16213e;color:#00d4ff;padding:6px 10px}"
            "</style></head><body><h1>DistLLM Scheduler Stats</h1>"
            f"<table><tr><th>Metric</th><th>Value</th></tr>{rows}</table>"
            f"<p style='color:#666;font-size:11px;'>Source: {base_url}/v1/scheduler/stats"
            f" — {time.strftime('%Y-%m-%d %H:%M:%S')}</p></body></html>"
        )
        with open(output, "w", encoding="utf-8") as f:
            f.write(html)
        console.print(f"\n[green]HTML written to {output}[/green]")




def register(system_app: typer.Typer) -> None:
    system_app.command("schedule-viz")(system_schedule_viz)
