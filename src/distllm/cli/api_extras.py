"""CLI surface for already-mounted API routes (ADD-01/02/03/07/08/09/10).

Every command here targets a route verified live in ``api/server.py``:

- ``router``   -> ``/v1/router/{capabilities,test,rules,stats}``
- ``batch``    -> ``/v1/batch/{submit,<id>/status,<id>/cancel}``
- ``files``    -> ``/v1/files`` (multipart upload, list, content, delete)
- ``embeddings``/``rerank`` -> ``/v1/embeddings``, ``/v1/rerank``, ``/v1/rerank/hybrid``
- ``security api-key`` -> ``/v1/api-keys`` (POST/GET/DELETE)
- ``system scheduler`` -> ``/v1/scheduler/{config,stats}``
- ``cluster undrain/offline/recover`` -> ``/admin/v1/nodes/<id>/...``

Exit-code rule of this repo: anything that did not happen exits nonzero and
says why. Output is the real server payload; nothing is synthesized.
"""

from __future__ import annotations

import json
import sys

import httpx
import typer
from rich.table import Table

from distllm.cli.http_client import admin_headers, client_for, format_http_error, make_console

console = make_console()


def _fail(exc: httpx.HTTPStatusError) -> None:
    console.print(f"[red]Error:[/red] {format_http_error(exc)}")


def _conn_fail(host: str, port: int) -> None:
    console.print(
        f"[red]Error:[/red] Could not connect to {host}:{port}. "
        "Start the server with [cyan]distllm cluster start[/cyan]."
    )


# ── distllm router (ADD-01) ────────────────────────────────────────────────


def _router_show(host: str, port: int, as_json: bool) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.get("/v1/router/capabilities", headers=admin_headers())
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False

    if as_json:
        console.print_json(json.dumps(data))
        return True
    table = Table(title="Model Router")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Default model", str(data.get("default_model", "")))
    table.add_row("Rules", str(len(data.get("rules", []))))
    table.add_row("Hybrid models", str(len(data.get("hybrid_models", []))))
    stats = data.get("stats", {})
    table.add_row("Requests routed", str(stats.get("total_routed", stats)))
    console.print(table)
    if data.get("rules"):
        rules = Table(title="Rules")
        rules.add_column("Name", style="cyan")
        rules.add_column("Match")
        rules.add_column("Pattern")
        rules.add_column("Target")
        for r in data["rules"]:
            rules.add_row(
                str(r.get("name", "")),
                str(r.get("match_type", "")),
                str(r.get("pattern", "")),
                str(r.get("target_model", "")),
            )
        console.print(rules)
    return True


def _router_test(host: str, port: int, query: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.post("/v1/router/test", json={"query": query}, headers=admin_headers())
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(
        f"Query would route to [green]{data.get('model')}[/green] "
        f"(rule: {data.get('rule_name')}, confidence: {data.get('confidence')}, "
        f"{data.get('latency_ms')} ms)"
    )
    return True


def _router_rules(host: str, port: int) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.get("/v1/router/rules", headers=admin_headers())
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    rules = data.get("rules", [])
    if not rules:
        console.print("[yellow]No routing rules configured.[/yellow]")
        return True
    table = Table(title="Routing Rules")
    table.add_column("Name", style="cyan")
    table.add_column("Match")
    table.add_column("Pattern")
    table.add_column("Target")
    table.add_column("Priority", justify="right")
    for r in rules:
        table.add_row(
            str(r.get("name", "")),
            str(r.get("match_type", "")),
            str(r.get("pattern", "")),
            str(r.get("target_model", "")),
            str(r.get("priority", "")),
        )
    console.print(table)
    return True


def _router_add_rule(
    host: str, port: int, name: str, match_type: str, pattern: str,
    target_model: str, priority: int,
) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.post(
                "/v1/router/rules",
                json={
                    "name": name,
                    "match_type": match_type,
                    "pattern": pattern,
                    "target_model": target_model,
                    "priority": priority,
                },
                headers=admin_headers(),
            )
            resp.raise_for_status()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Rule added:[/green] {name} -> {target_model}")
    return True


def _router_rm_rule(host: str, port: int, name: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.delete(f"/v1/router/rules/{name}", headers=admin_headers())
            resp.raise_for_status()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Rule removed:[/green] {name}")
    return True


def _router_stats(host: str, port: int) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.get("/v1/router/stats", headers=admin_headers())
            resp.raise_for_status()
            data = resp.json().get("stats", {})
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print_json(json.dumps(data))
    return True


# ── distllm batch (ADD-02) ─────────────────────────────────────────────────


def _parse_batch_input(path: str, prompt_field: str) -> list[dict]:
    """Read JSONL (one request per line) or a JSON array of items."""
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    stripped = raw.lstrip()
    if stripped.startswith("["):
        rows = json.loads(raw)
    else:
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    items = []
    for i, row in enumerate(rows):
        if isinstance(row, str):
            items.append({"prompt": row})
            continue
        prompt = row.get(prompt_field) or row.get("prompt")
        if not prompt:
            raise ValueError(f"item {i} has no '{prompt_field}'/'prompt' field")
        item = {"prompt": prompt}
        for k in ("request_id", "max_tokens", "temperature"):
            if k in row:
                item[k] = row[k]
        items.append(item)
    return items


def _batch_submit(
    host: str, port: int, file: str, prompt_field: str,
    webhook_url: str | None, item_timeout: float,
) -> bool:
    try:
        items = _parse_batch_input(file, prompt_field)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        console.print(f"[red]Could not read batch input {file}:[/red] {exc}")
        return False
    if not items:
        console.print("[red]Batch input is empty.[/red]")
        return False
    body: dict = {"items": items, "item_timeout": item_timeout}
    if webhook_url:
        body["webhook_url"] = webhook_url
    try:
        with client_for(host, port, timeout=60.0) as client:
            resp = client.post("/v1/batch/submit", json=body)
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(
        f"[green]Batch submitted:[/green] {data.get('batch_id')} "
        f"({len(items)} items) — poll with: "
        f"[cyan]distllm batch status {data.get('batch_id')}[/cyan]"
    )
    return True


def _batch_status(host: str, port: int, batch_id: str, wait: bool, as_json: bool) -> bool:
    import time

    url = f"/v1/batch/{batch_id}/status"
    try:
        with client_for(host, port, timeout=30.0) as client:
            while True:
                resp = client.get(url)
                resp.raise_for_status()
                data = resp.json()
                state = str(data.get("status", ""))
                if not wait or state.lower() in {"completed", "failed", "cancelled", "canceled"}:
                    break
                time.sleep(2.0)
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    if as_json:
        console.print_json(json.dumps(data))
        return True
    table = Table(title=f"Batch {batch_id}")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    for key in ("status", "total", "completed", "failed", "created_at", "finished_at"):
        if key in data:
            table.add_row(key, str(data[key]))
    console.print(table)
    return True


def _batch_cancel(host: str, port: int, batch_id: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.post(f"/v1/batch/{batch_id}/cancel")
            resp.raise_for_status()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Batch cancelled:[/green] {batch_id}")
    return True


# ── distllm files (ADD-03) ─────────────────────────────────────────────────


def _files_list(host: str, port: int, purpose: str | None) -> bool:
    try:
        with client_for(host, port) as client:
            params = {"purpose": purpose} if purpose else None
            resp = client.get("/v1/files", params=params)
            resp.raise_for_status()
            data = resp.json().get("data", [])
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    if not data:
        console.print("[yellow]No files uploaded.[/yellow]")
        return True
    table = Table(title="Files")
    table.add_column("ID", style="cyan")
    table.add_column("Filename")
    table.add_column("Purpose")
    table.add_column("Bytes", justify="right")
    for f in data:
        table.add_row(
            str(f.get("id", "")), str(f.get("filename", "")),
            str(f.get("purpose", "")), str(f.get("bytes", f.get("size", ""))),
        )
    console.print(table)
    return True


def _files_upload(host: str, port: int, path: str, purpose: str) -> bool:
    import os as _os

    if not _os.path.isfile(path):
        console.print(f"[red]No such file:[/red] {path}")
        return False
    try:
        with open(path, "rb") as fh, client_for(host, port, timeout=300.0) as client:
            resp = client.post(
                "/v1/files",
                files={"file": (_os.path.basename(path), fh, "application/octet-stream")},
                data={"purpose": purpose},
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Uploaded:[/green] {data.get('id')} ({data.get('filename')})")
    return True


def _files_download(host: str, port: int, file_id: str, output: str | None) -> bool:
    try:
        with client_for(host, port, timeout=300.0) as client:
            resp = client.get(f"/v1/files/{file_id}/content")
            resp.raise_for_status()
            content = resp.content
            name = output or file_id
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    with open(name, "wb") as fh:
        fh.write(content)
    console.print(f"[green]Saved {len(content)} bytes to[/green] {name}")
    return True


def _files_show(host: str, port: int, file_id: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.get(f"/v1/files/{file_id}")
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print_json(json.dumps(data))
    return True


def _files_delete(host: str, port: int, file_id: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.delete(f"/v1/files/{file_id}")
            resp.raise_for_status()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Deleted:[/green] {file_id}")
    return True


# ── distllm embeddings / rerank (ADD-07) ───────────────────────────────────


def _embeddings(host: str, port: int, model: str, inputs: list[str]) -> bool:
    try:
        with client_for(host, port, timeout=120.0) as client:
            resp = client.post("/v1/embeddings", json={"model": model, "input": inputs})
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    rows = data.get("data", [])
    table = Table(title=f"Embeddings ({len(rows)})")
    table.add_column("Index", justify="right")
    table.add_column("Dimensions", justify="right")
    table.add_column("Preview", style="dim")
    for row in rows:
        emb = row.get("embedding", [])
        preview = ", ".join(f"{v:.4f}" for v in emb[:4]) if isinstance(emb, list) else str(emb)[:40]
        table.add_row(str(row.get("index", "")), str(len(emb) if isinstance(emb, list) else "?"), preview + " ...")
    console.print(table)
    return True


def _rerank(
    host: str, port: int, model: str, query: str, documents: list[str],
    top_n: int | None, hybrid: bool,
) -> bool:
    path = "/v1/rerank/hybrid" if hybrid else "/v1/rerank"
    body: dict = {"model": model, "query": query, "documents": documents}
    if top_n:
        body["top_n"] = top_n
    try:
        with client_for(host, port, timeout=120.0) as client:
            resp = client.post(path, json=body)
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    results = data.get("results", data.get("data", []))
    table = Table(title="Rerank Results")
    table.add_column("Rank", justify="right")
    table.add_column("Index", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Document", style="dim")
    for rank, r in enumerate(results, 1):
        idx = r.get("index", "")
        doc = documents[idx] if isinstance(idx, int) and 0 <= idx < len(documents) else ""
        table.add_row(str(rank), str(idx), f"{r.get('relevance_score', r.get('score', 0)):.4f}", doc[:60])
    console.print(table)
    return True


# ── distllm security api-key (ADD-08) ──────────────────────────────────────


def _api_key_create(host: str, port: int, label: str, role: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.post(
                "/v1/api-keys", json={"label": label, "role": role},
                headers=admin_headers(),
            )
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    key = data.get("key") or data.get("api_key") or ""
    console.print(f"[green]API key created:[/green] {data.get('key_id', data.get('id', ''))} ({label}, {role})")
    if key:
        console.print(f"  [bold]{key}[/bold]")
        console.print("  [yellow]Shown once — store it now.[/yellow]")
    return True


def _api_key_list(host: str, port: int) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.get("/v1/api-keys", headers=admin_headers())
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    items = data.get("keys", data.get("data", []))
    if not items:
        console.print("[yellow]No API keys.[/yellow]")
        return True
    table = Table(title="API Keys")
    table.add_column("ID", style="cyan")
    table.add_column("Label")
    table.add_column("Role")
    table.add_column("Created")
    for k in items:
        table.add_row(
            str(k.get("key_id", k.get("id", ""))), str(k.get("label", "")),
            str(k.get("role", "")), str(k.get("created_at", "")),
        )
    console.print(table)
    return True


def _api_key_revoke(host: str, port: int, key_id: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.delete(f"/v1/api-keys/{key_id}", headers=admin_headers())
            resp.raise_for_status()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]API key revoked:[/green] {key_id}")
    return True


# ── distllm system scheduler (ADD-10) ──────────────────────────────────────


def _scheduler_show(host: str, port: int) -> bool:
    try:
        with client_for(host, port) as client:
            cfg = client.get("/v1/scheduler/config", headers=admin_headers())
            cfg.raise_for_status()
            stats = client.get("/v1/scheduler/stats", headers=admin_headers())
            stats.raise_for_status()
            cfg_data = cfg.json()
            stats_data = stats.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    table = Table(title="Scheduler")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", justify="right")
    for k, v in sorted(cfg_data.items()):
        table.add_row(k, str(v))
    for k, v in sorted(stats_data.items()):
        table.add_row(f"[dim]{k}[/dim]", str(v))
    console.print(table)
    return True


def _scheduler_set(host: str, port: int, updates: dict) -> bool:
    body = {k: v for k, v in updates.items() if v is not None}
    if not body:
        console.print("[red]Nothing to set — pass at least one scheduler option.[/red]")
        return False
    try:
        with client_for(host, port) as client:
            resp = client.patch("/v1/scheduler/config", json=body, headers=admin_headers())
            resp.raise_for_status()
            data = resp.json()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Scheduler updated:[/green] {json.dumps(data)}")
    return True


# ── cluster node lifecycle (ADD-09) ───────────────────────────────────────


def _node_action(host: str, port: int, node_id: str, action: str) -> bool:
    try:
        with client_for(host, port) as client:
            resp = client.post(f"/admin/v1/nodes/{node_id}/{action}", headers=admin_headers())
            resp.raise_for_status()
    except httpx.ConnectError:
        _conn_fail(host, port)
        return False
    except httpx.HTTPStatusError as exc:
        _fail(exc)
        return False
    console.print(f"[green]Node {node_id}: {action} ok[/green]")
    return True


# ── Registration ───────────────────────────────────────────────────────────


def register(
    app: typer.Typer,
    cluster_app: typer.Typer,
    security_app: typer.Typer,
    system_app: typer.Typer,
    router_app: typer.Typer,
) -> None:
    """Wire every group/command onto the existing top-level apps.

    ``router_app`` is the group ``main.py`` already added under the name
    "router"; it starts empty (its help used to say "no subcommands yet"),
    so the router commands attach to it rather than re-adding a second app
    under the same name.
    """

    @router_app.command("show")
    def router_show(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
        as_json: bool = typer.Option(False, "--json"),
    ):
        """Show router capabilities, rules, and stats."""
        if not _router_show(host, port, as_json):
            raise typer.Exit(1)

    @router_app.command("test")
    def router_test(
        query: str = typer.Argument(..., help="Query text to route"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Show which model a query would be routed to."""
        if not _router_test(host, port, query):
            raise typer.Exit(1)

    @router_app.command("rules")
    def router_rules(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """List routing rules."""
        if not _router_rules(host, port):
            raise typer.Exit(1)

    @router_app.command("add-rule")
    def router_add(
        name: str = typer.Argument(...),
        pattern: str = typer.Argument(..., help="Regex/pattern to match"),
        target_model: str = typer.Argument(..., help="Model to route matches to"),
        match_type: str = typer.Option("regex", "--match-type"),
        priority: int = typer.Option(0, "--priority"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Add a routing rule."""
        if not _router_add_rule(host, port, name, match_type, pattern, target_model, priority):
            raise typer.Exit(1)

    @router_app.command("rm-rule")
    def router_rm(
        name: str = typer.Argument(...),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Remove a routing rule."""
        if not _router_rm_rule(host, port, name):
            raise typer.Exit(1)

    @router_app.command("stats")
    def router_stats(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Show router statistics."""
        if not _router_stats(host, port):
            raise typer.Exit(1)

    batch_app = typer.Typer(help="Background batch inference: submit, status, cancel", no_args_is_help=True)
    app.add_typer(batch_app, name="batch")

    @batch_app.command("submit")
    def batch_submit(
        file: str = typer.Argument(..., help="JSONL file (one request per line) or JSON array"),
        prompt_field: str = typer.Option("prompt", "--field"),
        webhook_url: str | None = typer.Option(None, "--webhook"),
        item_timeout: float = typer.Option(30.0, "--item-timeout"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Submit a batch from JSONL/JSON."""
        if not _batch_submit(host, port, file, prompt_field, webhook_url, item_timeout):
            raise typer.Exit(1)

    @batch_app.command("status")
    def batch_status(
        batch_id: str = typer.Argument(...),
        wait: bool = typer.Option(False, "--wait", "-w", help="Poll until finished"),
        as_json: bool = typer.Option(False, "--json"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Show batch status."""
        if not _batch_status(host, port, batch_id, wait, as_json):
            raise typer.Exit(1)

    @batch_app.command("cancel")
    def batch_cancel(
        batch_id: str = typer.Argument(...),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Cancel a running batch."""
        if not _batch_cancel(host, port, batch_id):
            raise typer.Exit(1)

    files_app = typer.Typer(help="Upload/list/download/delete API files", no_args_is_help=True)
    app.add_typer(files_app, name="files")

    @files_app.command("list")
    def files_list(
        purpose: str | None = typer.Option(None, "--purpose"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """List uploaded files."""
        if not _files_list(host, port, purpose):
            raise typer.Exit(1)

    @files_app.command("upload")
    def files_upload(
        path: str = typer.Argument(..., help="Local file to upload"),
        purpose: str = typer.Option("batch", "--purpose"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Upload a file."""
        if not _files_upload(host, port, path, purpose):
            raise typer.Exit(1)

    @files_app.command("download")
    def files_download(
        file_id: str = typer.Argument(...),
        output: str | None = typer.Option(None, "--output", "-o"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Download a file's content."""
        if not _files_download(host, port, file_id, output):
            raise typer.Exit(1)

    @files_app.command("show")
    def files_show(
        file_id: str = typer.Argument(...),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Show file metadata."""
        if not _files_show(host, port, file_id):
            raise typer.Exit(1)

    @files_app.command("delete")
    def files_delete(
        file_id: str = typer.Argument(...),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Delete a file."""
        if not _files_delete(host, port, file_id):
            raise typer.Exit(1)

    @app.command("embeddings")
    def embeddings_cmd(
        inputs: list[str] = typer.Argument(..., help="Text(s) to embed"),
        model: str = typer.Option("distributed-llm", "--model", "-m"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Embed text via /v1/embeddings."""
        if not _embeddings(host, port, model, inputs):
            raise typer.Exit(1)

    @app.command("rerank")
    def rerank_cmd(
        query: str = typer.Argument(...),
        documents: list[str] = typer.Argument(..., help="Documents to rank"),
        model: str = typer.Option("distributed-llm", "--model", "-m"),
        top_n: int | None = typer.Option(None, "--top-n"),
        hybrid: bool = typer.Option(False, "--hybrid", help="Use /v1/rerank/hybrid"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Rerank documents by relevance to a query."""
        if not _rerank(host, port, model, query, documents, top_n, hybrid):
            raise typer.Exit(1)

    api_key_app = typer.Typer(help="Manage API keys (create/list/revoke)", no_args_is_help=True)
    security_app.add_typer(api_key_app, name="api-key")

    @api_key_app.command("create")
    def api_key_create(
        label: str = typer.Argument(...),
        role: str = typer.Option("inference-only", "--role",
                                 help="admin, user-admin, model-admin, inference-only, read-only, auditor"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Create an API key (shown once)."""
        if not _api_key_create(host, port, label, role):
            raise typer.Exit(1)

    @api_key_app.command("list")
    def api_key_list(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """List API keys."""
        if not _api_key_list(host, port):
            raise typer.Exit(1)

    @api_key_app.command("revoke")
    def api_key_revoke(
        key_id: str = typer.Argument(...),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Revoke an API key."""
        if not _api_key_revoke(host, port, key_id):
            raise typer.Exit(1)

    scheduler_app = typer.Typer(help="Live scheduler tuning", no_args_is_help=True)
    system_app.add_typer(scheduler_app, name="scheduler")

    @scheduler_app.command("show")
    def scheduler_show(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Show scheduler config and live stats."""
        if not _scheduler_show(host, port):
            raise typer.Exit(1)

    @scheduler_app.command("set")
    def scheduler_set(
        max_batch_size: int | None = typer.Option(None, "--max-batch-size"),
        max_tokens_per_batch: int | None = typer.Option(None, "--max-tokens-per-batch"),
        prefill_slack_ratio: float | None = typer.Option(None, "--prefill-slack-ratio"),
        aging_interval_s: float | None = typer.Option(None, "--aging-interval"),
        aging_max_boost: int | None = typer.Option(None, "--aging-max-boost"),
        aging_enabled: bool | None = typer.Option(None, "--aging-enabled/--no-aging"),
        max_preempted: int | None = typer.Option(None, "--max-preempted"),
        starvation_threshold_s: float | None = typer.Option(None, "--starvation-threshold"),
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Update scheduler configuration live."""
        updates = {
            "max_batch_size": max_batch_size,
            "max_tokens_per_batch": max_tokens_per_batch,
            "prefill_slack_ratio": prefill_slack_ratio,
            "aging_interval_s": aging_interval_s,
            "aging_max_boost": aging_max_boost,
            "aging_enabled": aging_enabled,
            "max_preempted": max_preempted,
            "starvation_threshold_s": starvation_threshold_s,
        }
        if not _scheduler_set(host, port, updates):
            raise typer.Exit(1)

    for action, verb in (("undrain", "Undrain"), ("offline", "Take offline"), ("recover", "Recover")):
        def _mk(action=action, verb=verb):
            def cmd(
                node_id: str = typer.Argument(...),
                host: str = typer.Option("localhost", "--host"),
                port: int = typer.Option(8000, "--port", "-p"),
            ):
                if not _node_action(host, port, node_id, action):
                    raise typer.Exit(1)

            cmd.__doc__ = f"{verb} a node ({action})."
            return cmd

        cluster_app.command(action)(_mk())