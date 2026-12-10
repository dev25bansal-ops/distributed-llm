"""CLI commands for webhook management.

Owns the ``webhook_app`` Typer group registered by :mod:`distllm.cli.main`
on the ``config webhook`` sub-group (``distllm config webhook ...``).

Every command uses a persistent :class:`WebhookManager` so a registration
survives process exit and is visible to ``list`` in a later invocation — and
to the server's ``/v1/webhooks`` route, which reads the same SQLite store.
"""

import typer
from rich.console import Console
from rich.table import Table

from distllm.core.webhook_manager import (
    WebhookEvent,
    WebhookManager,
    WebhookTarget,
    is_safe_webhook_url,
)

webhook_app = typer.Typer(help="Manage webhook endpoints")
from distllm.cli.http_client import make_console

console = make_console()


def _manager() -> WebhookManager:
    """Persistent manager bound to the store shared with /v1/webhooks."""
    return WebhookManager(persist=True)


@webhook_app.command("register")
def webhook_register(
    url: str = typer.Argument(..., help="Webhook URL"),
    events: list[str] = typer.Option([], "--event", "-e", help="Events to subscribe to"),
    secret: str = typer.Option("", "--secret", "-s", help="HMAC signing secret"),
    label: str = typer.Option("", "--label", "-l", help="Human-readable label"),
) -> None:
    """Register a new webhook endpoint."""
    mgr = _manager()
    ok = mgr.register(url=url, events=events or None, secret=secret, label=label)
    if ok:
        console.print(f"[green]Webhook registered:[/] {url}")
    else:
        console.print(f"[red]Failed to register webhook:[/] {url}")
        raise typer.Exit(1)


@webhook_app.command("list")
def webhook_list() -> None:
    """List registered webhook endpoints."""
    mgr = _manager()
    mgr.reload()  # pick up server-side registrations too
    targets = mgr.list_targets()

    if not targets:
        console.print("[yellow]No webhook targets registered[/]")
        return

    table = Table(title="Webhook Targets")
    table.add_column("URL", style="cyan")
    table.add_column("Events", style="green")
    table.add_column("Status")
    table.add_column("Success Rate")
    table.add_column("Label")

    for t in targets:
        status = "[green]Active[/]" if t.active else "[red]Inactive[/]"
        # Per-target honesty: a one-shot CLI process has no delivery log, so
        # manager-level success_rate() would report a fabricated 100% for
        # every target.  Show "n/a" until the store records a delivery.
        if not t.last_success and not t.last_failure:
            rate = "[dim]n/a[/]"
        elif t.consecutive_failures:
            rate = f"[red]failing[/] ({t.consecutive_failures}x)"
        else:
            rate = "[green]ok[/]"
        events_str = f"{len(t.events)} event(s)"
        table.add_row(t.url, events_str, status, rate, t.label or "")
    console.print(table)


@webhook_app.command("unregister")
def webhook_unregister(
    url: str = typer.Argument(..., help="Webhook URL to remove"),
) -> None:
    """Unregister a webhook endpoint."""
    mgr = _manager()
    if mgr.unregister(url):
        console.print(f"[green]Unregistered:[/] {url}")
    else:
        console.print(f"[red]Not found:[/] {url}")
        raise typer.Exit(1)


@webhook_app.command("test")
def webhook_test(
    url: str = typer.Argument(..., help="Webhook URL to test"),
    event: str = typer.Option(
        "node.joined", "--event", "-e",
        help="Event type to send (defaults to a real event so the delivery path is exercised)",
    ),
) -> None:
    """Send a test webhook event and report the real HTTP result.

    Delivers synchronously against the registered target when the URL is
    already registered, or against a transient in-memory target otherwise —
    testing a URL must not register it, so a failed test never leaves a
    phantom target behind in ``webhook list`` or the server's /v1/webhooks.
    """
    try:
        event_enum = WebhookEvent(event)
    except ValueError:
        valid = ", ".join(e.value for e in WebhookEvent)
        console.print(
            f"[red]Unknown event:[/red] {event!r}. Valid events: {valid}"
        )
        raise typer.Exit(2)

    mgr = _manager()
    mgr.reload()  # honor an existing persisted registration
    target = next((t for t in mgr.list_targets() if t.url == url), None)
    if target is None:
        if not is_safe_webhook_url(url):
            console.print(
                f"[red]Refused:[/red] {url} is not an allowed webhook target "
                "(private/loopback addresses are blocked unless DISTLLM_WEBHOOK_ALLOWLIST permits them)."
            )
            raise typer.Exit(1)
        # Transient target: the test must not persist a registration.
        target = WebhookTarget(url=url, events=["*"])

    payload = {"test": True, "message": "Test webhook from CLI", "event": event}
    delivery = mgr._deliver(target, event_enum, payload)

    if delivery.success:
        console.print(
            f"[green]Delivered[/green] {event} to {url} "
            f"(HTTP {delivery.status_code}, {delivery.duration_ms:.0f} ms)"
        )
    else:
        console.print(
            f"[red]Delivery failed[/red] to {url} "
            f"(HTTP {delivery.status_code}): {delivery.error or 'no response'}"
        )
        raise typer.Exit(1)
