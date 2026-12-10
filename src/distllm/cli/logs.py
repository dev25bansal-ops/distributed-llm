"""Logs command: distllm logs.

The server exposes recent log entries at ``GET /admin/v1/logs`` (a JSON
document with a ``logs`` array — there is no streaming endpoint).  Failed
fetches must exit nonzero: the old implementation caught
``httpx.ConnectError`` and merely printed it, so ``distllm system logs
--port 9`` printed "Could not connect" and exited 0, and ``--follow``
parsed the whole JSON body as a single log entry, printed a bare "INFO"
line, and exited 0 — both silently hid the failure from scripts.

``--follow`` falls back to polling the same endpoint and printing entries
it has not seen before.  A follow session that cannot produce a single
real log line (dead server, empty buffer) is treated as a failure and
exits nonzero instead of printing noise.
"""

from __future__ import annotations

import time

import httpx
import typer
from rich.console import Console

from distllm.cli.http_client import client_for, format_http_error, make_console

console = make_console()

LOGS_PATH = "/admin/v1/logs"
_POLL_INTERVAL_S = 2.0

# Levels the admin logs route understands.  It silently coerces anything else
# to INFO (``LEVEL_ORDER.get(level.upper(), 2)``), so an unknown level must be
# rejected here — otherwise a typo'd ``-l BOGUSLEVEL`` is indistinguishable
# from a legitimately empty log buffer.
_VALID_LEVELS: tuple[str, ...] = ("TRACE", "DEBUG", "INFO", "WARNING", "ERROR")


def _entry_key(entry: dict) -> tuple[str, str, str, str]:
    """Identity of one log entry, used to dedupe follow polls."""
    return (
        str(entry.get("timestamp", "")),
        str(entry.get("level", "")),
        str(entry.get("component") or entry.get("module") or ""),
        str(entry.get("message", "")),
    )


def _fetch_logs(client: httpx.Client, params: dict) -> list[dict]:
    """Fetch one snapshot of recent log entries from the server.

    Raises ``httpx`` errors for transport/status failures and ``ValueError``
    when the payload is not the expected ``{"logs": [...]}`` document.
    """
    resp = client.get(LOGS_PATH, params=params)
    resp.raise_for_status()
    data = resp.json()
    logs = data.get("logs") if isinstance(data, dict) else None
    if not isinstance(logs, list):
        raise ValueError(
            "server returned a malformed logs payload (expected {'logs': [...]})"
        )
    return [entry for entry in logs if isinstance(entry, dict)]


def _stream_logs(
    host: str,
    port: int,
    follow: bool = False,
    lines: int = 50,
    level: str | None = None,
    component: str | None = None,
    search: str | None = None,
    poll_interval: float = _POLL_INTERVAL_S,
    max_polls: int | None = None,
):
    """Fetch (or poll-follow) logs from the server.

    Every failure path — unreachable server, non-2xx response, malformed
    payload, or a ``--follow`` session that yields no log entries at all —
    prints the error and raises ``typer.Exit(code=1)`` so the CLI exits
    nonzero.

    Args:
        host: API server host.
        port: API server port.
        follow: Keep polling for new entries instead of returning after one
            snapshot.  There is no server-side streaming endpoint, so this
            polls ``GET /admin/v1/logs`` and prints unseen entries.
        lines: Number of recent entries to request.
        level: Minimum log level filter (server-side).
        component: Component/module substring filter (client-side).
        search: Message text filter (server-side).
        poll_interval: Seconds between follow polls.
        max_polls: Stop after this many polls (used by tests; None = follow
            until interrupted).
    """
    # The admin route silently maps an unknown level to INFO, so a typo here
    # would look exactly like an empty log buffer.  Reject it client-side.
    if level is not None and level.strip().upper() not in _VALID_LEVELS:
        console.print(
            f"[red]Error:[/red] invalid log level {level!r} — "
            f"choose one of: {', '.join(_VALID_LEVELS)}"
        )
        raise typer.Exit(code=1)

    # The admin route caps ``limit`` at 1000 (422 above that) — clamp here so
    # ``--lines 5000`` degrades instead of failing the request.
    params: dict[str, object] = {"lines": lines, "limit": max(1, min(lines, 1000))}
    if level:
        params["level"] = level.strip().upper()
    if search:
        params["search"] = search

    def _wanted(entry: dict) -> bool:
        if component:
            comp = str(entry.get("component") or entry.get("module") or "")
            if component.lower() not in comp.lower():
                return False
        return True

    try:
        with client_for(host, port) as client:
            if not follow:
                entries = [e for e in _fetch_logs(client, params) if _wanted(e)]
                if not entries:
                    console.print("[yellow]No log entries found[/yellow]")
                    return
                for entry in entries:
                    _print_log_entry(entry)
                return

            seen: set[tuple[str, str, str, str]] = set()
            polls = 0
            while True:
                entries = [e for e in _fetch_logs(client, params) if _wanted(e)]
                polls += 1
                new_entries = [e for e in entries if _entry_key(e) not in seen]
                # The server returns newest-first; print unseen entries
                # oldest-first so a poll reads chronologically.
                for entry in reversed(new_entries):
                    seen.add(_entry_key(entry))
                    _print_log_entry(entry)

                if polls == 1 and not entries:
                    console.print(
                        f"[red]Error:[/red] {host}:{port} returned no log entries "
                        "to follow (the server has no in-memory log buffer "
                        "entries; log streaming is not supported)"
                    )
                    raise typer.Exit(code=1)
                if max_polls is not None and polls >= max_polls:
                    return
                time.sleep(poll_interval)
    except KeyboardInterrupt:
        # Operator stopped the follow stream — a clean stop, exit 0.
        return
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error:[/red] {format_http_error(e)}")
        raise typer.Exit(code=1) from None
    except httpx.RequestError:
        console.print(f"[red]Error:[/red] Could not connect to {host}:{port}")
        raise typer.Exit(code=1) from None
    except ValueError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1) from None


def _print_log_entry(entry: dict):
    """Print a single log entry with color formatting."""
    level = entry.get("level", "INFO").upper()
    timestamp = entry.get("timestamp", "")
    component = entry.get("component") or entry.get("module", "")
    message = entry.get("message", "")

    level_colors = {
        "DEBUG": "blue",
        "INFO": "green",
        "WARNING": "yellow",
        "ERROR": "red",
        "CRITICAL": "bold red",
    }
    color = level_colors.get(level, "white")

    parts = []
    if timestamp:
        parts.append(f"[dim]{timestamp}[/dim]")
    parts.append(f"[{color}]{level}[/{color}]")
    if component:
        parts.append(f"[cyan]{component}[/cyan]")
    parts.append(message)

    console.print(" ".join(parts))
