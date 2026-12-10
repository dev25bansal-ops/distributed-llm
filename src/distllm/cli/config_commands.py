"""Configuration CLI commands for distllm.

Extracted from :mod:`distllm.cli.main`.

This module is the authoritative implementation for ``distllm config
validate``; ``cli.main`` delegates here so there is exactly one copy of the
logic (WAVE2 item 42: the command previously validated nothing — it never
read config.yaml).
"""

from __future__ import annotations

import json
import os
import sys

import typer
from rich.console import Console

from distllm.cli.http_client import make_console

console = make_console()


def resolve_config_file(config_path: str | None = None) -> str | None:
    """Resolve the config file to validate, mirroring resolver auto-discovery.

    Precedence: explicit *config_path* (expanded; must exist) > cwd
    ``config.yaml`` > standard locations from
    :attr:`ConfigResolver.COMMON_CONFIG_CANDIDATES`.

    Returns:
        Absolute-ish path to an existing file, or ``None`` when nothing was
        found and no explicit path was given.
    """
    from distllm.config.resolver import ConfigResolver, _find_config

    if config_path:
        expanded = os.path.expanduser(os.path.expandvars(config_path))
        if not os.path.exists(expanded):
            return None
        return expanded
    # Same discovery order the runtime entry points use.
    return _find_config(list(ConfigResolver.COMMON_CONFIG_CANDIDATES))


def run_config_validate(config_path: str | None = None, out: Console | None = None) -> None:
    """Validate the resolved configuration file and exit non-zero on failure.

    Loads config.yaml through :meth:`DistLLMSettings.validate_startup`, which
    applies the full precedence chain (env vars over YAML over defaults) and
    reports parse/validation errors with the offending file path.
    """
    from distllm.config.settings import DistLLMSettings

    c = out or console

    resolved: str | None
    if config_path:
        resolved = resolve_config_file(config_path)
        if resolved is None:
            c.print(
                f"[red]Config file not found:[/red] "
                f"{os.path.expanduser(os.path.expandvars(config_path))}"
            )
            raise typer.Exit(1)
    else:
        resolved = resolve_config_file()
        if resolved is None:
            c.print(
                "[yellow]No configuration file found[/yellow] "
                "(looked in cwd and standard locations) — "
                "validating defaults and environment variables"
            )

    try:
        settings = DistLLMSettings.validate_startup(config_path=resolved)
    except SystemExit:
        # validate_startup already printed path-named errors to stdout.
        raise typer.Exit(1) from None

    source = resolved or "defaults/environment"
    c.print(f"[green]Config validation passed[/green] [dim]({source})[/dim]")
    model_name = getattr(getattr(settings, "model", None), "name", "") or "(default)"
    c.print(f"  Model: {model_name}")
    c.print(f"  Nodes configured: {len(getattr(settings, 'nodes', []) or [])}")


# `config_reference` and `config_openapi` were moved here as the "authoritative
# implementation", but the Typer-registered callbacks live in cli/main.py and
# always have — this module was never imported for them. They drifted (this copy
# still hard-coded x-distllm-version 0.4.0 while main.py reports the real
# version), so anyone "fixing" them here changed nothing. The live
# implementations are cli.main.config_reference and cli.main.config_openapi.
