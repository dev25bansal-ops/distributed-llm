"""Commands for the `draft` group.

Extracted from cli/main.py (F-20): a self-contained command group that never
needed to live in the assembly module. Behaviour is unchanged.
"""

from __future__ import annotations

import typer

from distllm.cli.http_client import auth_headers as _cli_auth_headers
from distllm.cli.http_client import make_console

from rich.table import Table

console = make_console()


draft_app = typer.Typer(help="Manage draft model fleet: fleet-status, migration-status")


@draft_app.command("fleet-status")
def draft_fleet_status(
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="Coordinator API port"),
):
    """Show status of the heterogeneous draft model fleet."""
    import httpx

    try:
        with httpx.Client(timeout=5.0, headers=_cli_auth_headers()) as client:
            resp = client.get(f"http://{host}:{port}/v1/speculative/fleet")
            resp.raise_for_status()
            data = resp.json()

            console.print("\n[bold]Draft Model Fleet[/bold]")
            console.print(f"  Total endpoints: {data.get('total_endpoints', 0)}")
            console.print(f"  Healthy: {data.get('healthy_endpoints', 0)}")
            console.print(f"  Total calls: {data.get('total_calls', 0)}")
            console.print(f"  Avg latency: {data.get('avg_latency_ms', 0):.1f}ms")
            console.print(f"  Error rate: {data.get('error_rate', 0):.1%}")

            endpoints = data.get("endpoints", [])
            if endpoints:
                table = Table(title="Draft Endpoints")
                table.add_column("Model")
                table.add_column("Hardware")
                table.add_column("Cost/hr")
                table.add_column("Latency")
                table.add_column("Calls")
                table.add_column("Healthy")
                for ep in endpoints:
                    table.add_row(
                        ep.get("model", "N/A"),
                        ep.get("hardware", "N/A"),
                        f"${ep.get('cost_per_hour', 0):.2f}",
                        f"{ep.get('avg_latency_ms', 0):.1f}ms",
                        str(ep.get("calls", 0)),
                        "✓" if ep.get("healthy") else "✗",
                    )
                console.print(table)
    except httpx.ConnectError:
        console.print(f"[red]Could not connect to coordinator at {host}:{port}[/red]")
        raise typer.Exit(1)
    except httpx.HTTPStatusError as e:
        # The route may be absent on a coordinator older than this CLI, or
        # the key may lack inference-admin. Report which, not a raw traceback.
        if e.response.status_code == 404:
            console.print(
                "[yellow]This coordinator does not expose the draft fleet "
                "API (upgrade the coordinator).[/yellow]"
            )
        elif e.response.status_code in (401, 403):
            console.print(
                "[yellow]Not authorized to read the draft fleet "
                "(needs an inference-admin key).[/yellow]"
            )
        else:
            console.print(f"[red]Draft fleet status failed: HTTP {e.response.status_code}[/red]")
        # Nothing was read: a script must not see exit 0 for a 404/401.
        raise typer.Exit(1)


@draft_app.command("migration-status")
def draft_migration_status(
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="Coordinator API port"),
):
    """Show auto-migration status (CPU↔GPU draft model placement)."""
    import httpx

    try:
        with httpx.Client(timeout=5.0, headers=_cli_auth_headers()) as client:
            resp = client.get(f"http://{host}:{port}/v1/speculative/migration")
            resp.raise_for_status()
            data = resp.json()

            console.print("\n[bold]Draft Migration Status[/bold]")
            console.print(f"  Enabled: {data.get('enabled', False)}")
            console.print(f"  Active: {data.get('active_endpoint', 'N/A')} ({data.get('active_hardware', 'N/A')})")
            console.print(f"  CPU endpoints: {data.get('cpu_endpoints', 0)}")
            console.print(f"  GPU endpoints: {data.get('gpu_endpoints', 0)}")
            console.print(f"  Total migrations: {data.get('total_migrations', 0)}")
            config = data.get("config", {})
            if config:
                console.print(f"  GPU high threshold: {config.get('gpu_high_threshold', 80)}%")
                console.print(f"  GPU low threshold: {config.get('gpu_low_threshold', 40)}%")
    except httpx.ConnectError:
        console.print(f"[red]Could not connect to coordinator at {host}:{port}[/red]")
        raise typer.Exit(1)
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            console.print(
                "[yellow]This coordinator does not expose the draft migration "
                "API (upgrade the coordinator).[/yellow]"
            )
        elif e.response.status_code in (401, 403):
            console.print(
                "[yellow]Not authorized to read draft migration status "
                "(needs an inference-admin key).[/yellow]"
            )
        else:
            console.print(f"[red]Draft migration status failed: HTTP {e.response.status_code}[/red]")
        # Nothing was read: a script must not see exit 0 for a 404/401.
        raise typer.Exit(1)


def register(app: typer.Typer) -> None:
    """Attach this group to the parent app."""
    app.add_typer(draft_app, name="draft")
