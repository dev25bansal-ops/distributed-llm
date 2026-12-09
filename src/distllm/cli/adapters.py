"""Adapters command group: `distllm model adapters ...`.

There is no /v1/adapters route on the server, so adapter management is not
available from this CLI. Each command prints that plainly and exits 2 rather
than letting a user believe an adapter was loaded, set, or unloaded.

This module previously carried ~90 lines of HTTP implementation below an
`_unsupported()` first line, so none of it could ever run. The unreachable
bodies were removed; what remains is the message and the exit code, which is
the whole behaviour today.
"""

from __future__ import annotations

import typer
from rich.console import Console

from distllm.cli.http_client import make_console

console = make_console()

_ADAPTERS_UNSUPPORTED = (
    "Adapter management is not supported by this server build: there is no "
    "/v1/adapters route.\n"
    "Per-request adapters still work -- pass `adapter` in a chat request "
    "(e.g. via the API / SDK) to apply a loaded LoRA.\n"
    "This command is a placeholder until an adapter registry exists."
)


def _unsupported() -> None:
    """Report adapter management as unsupported instead of a bare 404."""
    console.print(f"[yellow]{_ADAPTERS_UNSUPPORTED}[/yellow]")
    raise typer.Exit(2)


def _list_adapters(host: str, port: int):
    """List loaded adapters (unsupported in this build)."""
    _unsupported()


def _load_adapter(host: str, port: int, adapter_id: str, source: str, adapter_type: str = "lora"):
    """Load an adapter (unsupported in this build)."""
    _unsupported()


def _set_adapter(host: str, port: int, adapter_id: str):
    """Set an adapter as the active adapter (unsupported in this build)."""
    _unsupported()


def _unload_adapter(host: str, port: int, adapter_id: str):
    """Unload an adapter (unsupported in this build)."""
    _unsupported()
