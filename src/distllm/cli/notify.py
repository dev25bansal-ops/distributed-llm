"""CLI commands for notification system.

Owns the ``notify_app`` Typer group registered by :mod:`distllm.cli.main`
on the ``system notify`` sub-group (``distllm system notify ...``).
"""

import datetime

import typer
from rich.console import Console
from rich.table import Table

from distllm.core.notification_manager import (
    Notification,
    NotificationChannel,
    NotificationManager,
    NotificationSeverity,
)

notify_app = typer.Typer(help="Notifications and alerts")
from distllm.cli.http_client import make_console

console = make_console()


@notify_app.command("send")
def notify_send(
    title: str = typer.Option(..., "--title", "-t", help="Notification title"),
    message: str = typer.Option(..., "--message", "-m", help="Notification message"),
    severity: str = typer.Option("info", "--severity", "-s", help="Severity"),
    channel: str = typer.Option("console", "--channel", "-c", help="Channel"),
    webhook_url: str = typer.Option("", "--webhook-url", help="Webhook URL"),
) -> None:
    """Send a test notification."""
    nm = NotificationManager()

    try:
        sev = NotificationSeverity(severity)
    except ValueError:
        valid = ", ".join(s.value for s in NotificationSeverity)
        raise typer.BadParameter(
            f"{severity!r} is not a valid NotificationSeverity (choose from: {valid})",
            param_hint="--severity",
        )

    try:
        ch = NotificationChannel(channel)
    except ValueError:
        valid = ", ".join(c.value for c in NotificationChannel)
        raise typer.BadParameter(
            f"{channel!r} is not a valid NotificationChannel (choose from: {valid})",
            param_hint="--channel",
        )

    if ch == NotificationChannel.SLACK and webhook_url:
        nm.configure_slack(webhook_url)
    elif ch == NotificationChannel.DISCORD and webhook_url:
        nm.configure_discord(webhook_url)
    elif ch == NotificationChannel.HTTP and webhook_url:
        nm.configure_http(webhook_url)

    # NotificationManager.send() appends to the history file *before*
    # dispatching; a failed delivery must not be recorded as if it was
    # sent, so hold the persist back and only write it on success.
    buffered: list[Notification] = []
    persist = nm._persist
    setattr(nm, "_persist", buffered.append)
    try:
        ok = nm.send(Notification(
            title=title, message=message, severity=sev, channel=ch,
        ))
    finally:
        setattr(nm, "_persist", persist)
    if ok:
        for notification in buffered:
            persist(notification)
        console.print(f"[green]Notification sent via {ch.value}[/]")
    else:
        console.print(f"[red]Failed to send notification via {ch.value}[/]")
        raise typer.Exit(1)


@notify_app.command("history")
def notify_history(
    limit: int = typer.Option(20, "--limit", "-n", help="Number of recent notifications"),
    severity: str = typer.Option("", "--severity", "-s", help="Filter by severity"),
) -> None:
    """Show recent notification history."""
    if limit < 0:
        raise typer.BadParameter(f"--limit must be >= 0 (got {limit})")
    nm = NotificationManager()
    sev = NotificationSeverity(severity) if severity else None
    recent = nm.recent(limit=limit, severity=sev)

    if not recent:
        console.print("[yellow]No notifications found[/]")
        return

    table = Table(title=f"Recent Notifications ({len(recent)})")
    table.add_column("Time", style="cyan")
    table.add_column("Severity", style="green")
    table.add_column("Channel")
    table.add_column("Title")
    table.add_column("Message")

    for n in recent:
        time_str = datetime.datetime.fromtimestamp(n.timestamp).strftime("%H:%M:%S")
        sev_color = {
            "debug": "dim", "info": "blue", "warning": "yellow",
            "error": "red", "critical": "magenta",
        }.get(n.severity.value, "")
        table.add_row(
            time_str,
            f"[{sev_color}]{n.severity.value}[/{sev_color}]" if sev_color else n.severity.value,
            n.channel.value,
            n.title[:40],
            n.message[:60],
        )
    console.print(table)
