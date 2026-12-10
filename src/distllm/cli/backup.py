"""CLI commands for backup & restore.

Owns the ``backup_app`` Typer group registered by :mod:`distllm.cli.main`
on the ``config backup`` sub-group (``distllm config backup ...``).
"""

import typer
from rich.console import Console
from rich.table import Table

from distllm.core.backup_manager import (
    BackupAmbiguousError,
    BackupError,
    BackupManager,
    BackupNotFoundError,
)

backup_app = typer.Typer(help="Backup and restore cluster state")
from distllm.cli.http_client import make_console

console = make_console()


def _format_ambiguous(exc: BackupAmbiguousError) -> str:
    return (
        f"Backup ID {exc.backup_id!r} is ambiguous; it matches: "
        + ", ".join(exc.matches)
    )


@backup_app.command("create")
def backup_create(
    backup_dir: str = typer.Option("./backups", "--dir", "-d", help="Backup directory"),
    cluster_name: str = typer.Option("default", "--cluster", "-c", help="Cluster name"),
    config_path: str = typer.Option("config.yaml", "--config", help="Config file path"),
) -> None:
    """Create a full backup of cluster state."""
    import yaml

    mgr = BackupManager(backup_dir=backup_dir)

    config_data = {}
    try:
        with open(config_path) as f:
            raw = f.read()
        # Parse only real text — a non-text stream (binary file, weird wrapper)
        # must not reach the YAML reader, which would block reading it in chunks.
        config_data = yaml.safe_load(raw) or {} if isinstance(raw, str) else {
            "_note": "config file is not readable as text"
        }
    except Exception:
        # CQ-08: failure is recorded in the output value (visible to the caller); not propagated.
        config_data = {"_note": "config file not found"}

    manifest = mgr.create_full(
        cluster_name=cluster_name,
        coordinator_config=config_data,
        node_registrations=[],
        model_assignments=[],
        custom_data={"cli_backup": True},
    )
    console.print(f"[green]Backup created:[/] {manifest.backup_id}")
    console.print(f"  Size: {manifest.size_bytes} bytes")
    console.print(f"  Entries: {manifest.entries}")
    console.print(f"  Type: {manifest.backup_type}")


@backup_app.command("list")
def backup_list(
    backup_dir: str = typer.Option("./backups", "--dir", "-d", help="Backup directory"),
) -> None:
    """List available backups."""
    mgr = BackupManager(backup_dir=backup_dir)
    backups = mgr.list_backups()

    if not backups:
        console.print("[yellow]No backups found[/]")
        return

    table = Table(title="Available Backups", show_lines=True)
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Type", style="green")
    table.add_column("Created")
    table.add_column("Size")
    table.add_column("Entries")
    table.add_column("Cluster")

    for b in backups:
        created = b.created_at
        import datetime
        time_str = datetime.datetime.fromtimestamp(created).strftime("%Y-%m-%d %H:%M")
        table.add_row(
            b.backup_id,
            b.backup_type,
            time_str,
            f"{b.size_bytes} B",
            str(b.entries),
            b.cluster_name,
        )
    console.print(table)


@backup_app.command("restore")
def backup_restore(
    backup_id: str = typer.Argument(..., help="Backup ID (or unique prefix) to extract"),
    backup_dir: str = typer.Option("./backups", "--dir", "-d", help="Backup directory"),
    output: str = typer.Option("", "--output", "-o", help="Output file"),
) -> None:
    """Extract a backup's contents to JSON.

    This does NOT apply anything live: no config file, coordinator state, or
    cluster is modified. It only extracts the archived entries and writes
    them as JSON (to --output if given, else stdout).
    """
    mgr = BackupManager(backup_dir=backup_dir)
    try:
        data = mgr.load_backup(backup_id)
    except BackupNotFoundError:
        console.print(f"[red]Backup not found:[/] {backup_id}")
        raise typer.Exit(1)
    except BackupAmbiguousError as e:
        console.print(f"[red]{_format_ambiguous(e)}[/]")
        raise typer.Exit(2)
    except BackupError as e:
        console.print(f"[red]Backup is corrupt or unreadable:[/] {e}")
        raise typer.Exit(1)

    import json
    output_str = json.dumps(data, indent=2, default=str)
    if output:
        with open(output, "w") as f:
            f.write(output_str)
        console.print(f"[green]Extracted backup to:[/] {output}")
        console.print(
            "[yellow]Note:[/] contents were extracted only; no coordinator, "
            "config file, or cluster state was modified."
        )
    else:
        console.print(output_str)


@backup_app.command("delete")
def backup_delete(
    backup_id: str = typer.Argument(..., help="Backup ID (or unique prefix) to delete"),
    backup_dir: str = typer.Option("./backups", "--dir", "-d", help="Backup directory"),
) -> None:
    """Delete a backup and its manifest."""
    mgr = BackupManager(backup_dir=backup_dir)
    try:
        deleted = mgr.delete_backup(backup_id)
    except BackupNotFoundError:
        console.print(f"[red]Backup not found:[/] {backup_id}")
        raise typer.Exit(1)
    except BackupAmbiguousError as e:
        console.print(f"[red]{_format_ambiguous(e)}[/]")
        raise typer.Exit(2)
    except BackupError as e:
        console.print(f"[red]Failed to delete backup:[/] {e}")
        raise typer.Exit(1)

    if not deleted:
        console.print(f"[red]Backup not deleted (no files removed):[/] {backup_id}")
        raise typer.Exit(1)
    console.print(f"[green]Deleted:[/] {backup_id}")
