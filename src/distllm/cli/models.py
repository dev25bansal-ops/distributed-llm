"""Pydantic models for CLI argument validation + models command helpers.

Provides structured validation for the argparse-based CLI commands.
Each model mirrors a CLI command's arguments with type coercion,
range validation, and default values.

Also implements the HTTP helpers behind ``distllm model list/info/load/unload``
(registered in ``distllm.cli.main`` as the ``model`` group subcommands).
"""

from __future__ import annotations

from typing import Any

import httpx
import typer
from pydantic import BaseModel, Field, field_validator, model_validator
from rich.console import Console
from rich.table import Table

from distllm.cli.http_client import client_for, format_http_error, resolve_api_key

console = Console()


def _report_connect_error(host: str, port: int) -> None:
    """Explain an unreachable API server the way `cluster status` does.

    The bare "Could not connect to host:port" left users to work out why on
    their own; the cluster commands already tell them what to run instead.
    """
    console.print(
        f"[red]Error:[/red] Could not connect to {host}:{port}.\n"
        "Is the API server running? Start one with:\n"
        "  [cyan]distllm cluster start --model <model>[/cyan]   "
        "(REST API on port 8000)\n"
        "or point at another host/port with [cyan]--host/--port[/cyan]."
    )


class CoordinatorArgs(BaseModel):
    """Validated arguments for distllm-coordinator."""
    model_name: str = Field(..., description="Model name or path")
    port: int = Field(default=50050, ge=1024, le=65535)
    dtype: str = Field(default="float16", pattern=r"^(float16|float32|bfloat16)$")
    local: bool = Field(default=False)
    chat_mode: bool = Field(default=False)
    trust_remote_code: bool = Field(default=False)
    debug: bool = Field(default=False)

    @field_validator("model_name")
    @classmethod
    def model_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("model_name must not be empty")
        return v.strip()


class ApiServerArgs(BaseModel):
    """Validated arguments for distllm-api."""
    model_name: str = Field(..., description="Model name or path")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1024, le=65535)
    dtype: str = Field(default="float16", pattern=r"^(float16|float32|bfloat16)$")
    local: bool = Field(default=False)
    debug: bool = Field(default=False)
    no_auth: bool = Field(default=False)


class WorkerArgs(BaseModel):
    """Validated arguments for distllm-node."""
    node_id: str = Field(..., description="Unique worker node ID")
    model_name: str = Field(..., description="Model name")
    start_layer: int = Field(..., ge=0, description="First layer index")
    end_layer: int = Field(..., ge=0, description="Last layer index")
    total_layers: int = Field(..., ge=1, description="Total model layers")
    coordinator_host: str = Field(default="localhost")
    coordinator_port: int = Field(default=50050, ge=1024, le=65535)
    port: int = Field(default=50051, ge=1024, le=65535)
    dtype: str = Field(default="float16", pattern=r"^(float16|float32|bfloat16)$")

    @field_validator("end_layer")
    @classmethod
    def end_gte_start(cls, v: int, info: Any) -> int:
        if "start_layer" in info.data and v < info.data["start_layer"]:
            raise ValueError(f"end_layer ({v}) must be >= start_layer ({info.data['start_layer']})")
        return v

    @model_validator(mode="after")
    def _validate_layer_bounds(self) -> WorkerArgs:
        """Ensure the worker covers at least one layer (no zero-layer workers)."""
        if self.start_layer >= self.total_layers:
            raise ValueError(
                f"start_layer ({self.start_layer}) must be < total_layers ({self.total_layers})"
            )
        if self.end_layer >= self.total_layers:
            raise ValueError(
                f"end_layer ({self.end_layer}) must be < total_layers ({self.total_layers})"
            )
        return self


# ── ``distllm model`` group helpers ─────────────────────────────────────────


def _resolve_api_key() -> str | None:
    """Backwards-compatible alias for the shared resolver."""
    return resolve_api_key()


def _get_client(host: str, port: int) -> httpx.Client:
    return client_for(host, port)


def _format_bytes(n: float) -> str:
    """Byte count as GiB/MiB/KiB for weight and KV-cache estimates."""
    if n >= 1024**3:
        return f"{n / (1024**3):.2f} GiB"
    if n >= 1024**2:
        return f"{n / (1024**2):.1f} MiB"
    return f"{n / 1024:.1f} KiB"


def _local_downloads() -> list[dict[str, str]]:
    """Models already downloaded to a HuggingFace cache on this machine.

    `model list` used to show only what the running server had loaded, so a
    user who had downloaded several models saw one row and could not tell
    where the rest went. These are read straight off disk.
    """
    import os
    from pathlib import Path

    seen: dict[str, dict[str, str]] = {}

    # Prefer huggingface_hub's own cache scanner: it reads the cache metadata
    # rather than stat-ing every blob, so it stays fast on a workstation with
    # hundreds of cached models (the hand-rolled os.walk below took 0.54s on 13
    # models and scales with file count). It only knows the default cache, so
    # fall back to the directory walk for any other root.
    default_root = None
    try:
        from huggingface_hub import scan_cache_dir

        info = scan_cache_dir()
        default_root = str(info.cache_dir)
        for repo in info.repos:
            size_gb = getattr(repo, "size_on_disk", 0) / 1e9
            seen[repo.repo_id] = {
                "id": repo.repo_id,
                "path": str(repo.repo_path),
                "size": f"{size_gb:.2f} GB",
            }
    except Exception:
        default_root = None

    try:
        from distllm.cli.tune import _hub_cache_dirs
        roots = _hub_cache_dirs()
    except Exception:
        roots = [Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"]

    for root in roots:
        try:
            if not root.is_dir():
                continue
            # Already enumerated by scan_cache_dir above.
            if default_root and os.path.normcase(str(root)) == os.path.normcase(default_root):
                continue
        except OSError:
            continue
        for entry in root.iterdir():
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            repo = entry.name[len("models--"):].replace("--", "/")
            if repo in seen:
                continue
            size_gb = 0.0
            try:
                for dirpath, _dirnames, files in os.walk(entry):
                    for f in files:
                        try:
                            size_gb += os.path.getsize(os.path.join(dirpath, f))
                        except OSError:
                            pass
                size_gb /= 1e9
            except OSError:
                pass
            seen[repo] = {"id": repo, "path": str(entry), "size": f"{size_gb:.2f} GB"}
    return list(seen.values())


def _list_models(host: str, port: int):
    """List loaded models and models already downloaded on this machine."""
    loaded: list[dict] = []
    server_reachable = True
    try:
        with _get_client(host, port) as client:
            resp = client.get("/v1/models")
            resp.raise_for_status()
            loaded = resp.json().get("data", [])
    except httpx.ConnectError:
        server_reachable = False
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error:[/red] {format_http_error(e)}")
        return False

    local = _local_downloads()
    loaded_ids = {m.get("id", "") for m in loaded}

    if not loaded and not local:
        if server_reachable:
            console.print("[yellow]No models available[/yellow]")
        else:
            _report_connect_error(host, port)
        return server_reachable

    if not server_reachable:
        console.print(
            f"[yellow]Server at {host}:{port} unreachable — "
            f"showing models downloaded on this machine only.[/yellow]"
        )

    if loaded:
        table = Table(title="Models")
        table.add_column("ID", style="cyan")
        table.add_column("Object", style="dim")
        table.add_column("Owned By", style="dim")
        for m in loaded:
            table.add_row(m.get("id", ""), m.get("object", ""), m.get("owned_by", ""))
        console.print(table)

    if local:
        t2 = Table(title="Downloaded on this machine")
        t2.add_column("ID", style="cyan")
        t2.add_column("Size", style="green", justify="right")
        t2.add_column("Status", style="dim")
        t2.add_column("Cache path", style="dim")
        for m in sorted(local, key=lambda x: x["id"]):
            status = "loaded" if m["id"] in loaded_ids else ""
            t2.add_row(m["id"], m["size"], status, m["path"])
        console.print(t2)

    return True


def _print_geometry(model_id: str) -> None:
    """Append measured geometry and memory estimates to ``model info``.

    ``docs/TROUBLESHOOTING.md`` sends users to ``distllm model info`` for
    "estimated memory per node", and ``tune`` points here when geometry
    cannot be resolved, so this shows the same real config.json-derived
    numbers ``tune`` uses. When the model is absent from the local
    HuggingFace cache, say so — never invent dimensions.
    """
    from distllm.cli.tune import ModelGeometryError, resolve_model_geometry

    try:
        geometry = resolve_model_geometry(model_id)
    except ModelGeometryError:
        console.print(
            f"[yellow]Geometry unavailable[/yellow] for '{model_id}': no "
            "config.json in the local HuggingFace cache, so weight and memory "
            f"estimates need the model cached locally (e.g. "
            f"[cyan]distllm model load {model_id}[/cyan])."
        )
        return

    weights_fp16 = geometry.size_bytes("float16")
    kv_per_token = geometry.kv_bytes_per_token("float16")

    table = Table(title=f"Geometry: {model_id}")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    table.add_row(
        "Parameters",
        f"{geometry.num_params:,} "
        + (
            "(exact, from safetensors headers)"
            if geometry.params_exact
            else "(estimated from config)"
        ),
    )
    table.add_row("Layers", str(geometry.num_hidden_layers))
    table.add_row("Hidden size", str(geometry.hidden_size))
    table.add_row(
        "Attention heads",
        f"{geometry.num_attention_heads} "
        f"(kv: {geometry.num_key_value_heads}, head_dim: {geometry.head_dim})",
    )
    table.add_row("Checkpoint dtype", geometry.native_dtype or "unknown")
    table.add_row("Weights (fp16)", _format_bytes(weights_fp16))
    table.add_row("KV cache", f"{_format_bytes(kv_per_token)} per token (fp16)")
    table.add_row("Config", str(geometry.config_path))
    console.print(table)

    per_node = Table(title="Estimated memory per node (fp16, layers split evenly)")
    per_node.add_column("Nodes", style="cyan", justify="right")
    per_node.add_column("Weights per node", justify="right")
    per_node.add_column("KV cache per token", justify="right")
    for nodes in (1, 2, 4, 8):
        per_node.add_row(
            str(nodes),
            _format_bytes(weights_fp16 / nodes),
            _format_bytes(kv_per_token / nodes),
        )
    console.print(per_node)


def _model_info(host: str, port: int, model_id: str):
    """Show detailed model information."""
    try:
        with _get_client(host, port) as client:
            resp = client.get("/v1/models")
            resp.raise_for_status()
            data = resp.json()

        models = data.get("data", [])
        target = next((m for m in models if m.get("id") == model_id), None)

        if not target:
            console.print(f"[red]Model '{model_id}' not found[/red]")
            # A missing model is a failed lookup: the command exits nonzero so
            # scripts can detect it instead of reading exit 0 as "found".
            return False

        table = Table(title=f"Model: {model_id}")
        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        for key, value in target.items():
            table.add_row(key, str(value))

        console.print(table)
        _print_geometry(model_id)
        return True
    except httpx.ConnectError:
        _report_connect_error(host, port)
        return False
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error:[/red] {format_http_error(e)}")
        return False


def _load_model(host: str, port: int, model: str, dtype: str = "float16") -> bool:
    """Load a model into the server. Returns False when the load failed."""
    try:
        with _get_client(host, port) as client:
            resp = client.post("/api/models/load", json={
                "model": model,
                "dtype": dtype,
            })
            resp.raise_for_status()
            data = resp.json()

        console.print(f"[green]Model loaded:[/green] {data.get('model', model)}")
        return True
    except httpx.ConnectError:
        _report_connect_error(host, port)
        return False
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error:[/red] {format_http_error(e)}")
        return False


def _unload_model(host: str, port: int, model_id: str) -> bool:
    """Unload a model from the server. Returns False when nothing was unloaded."""
    try:
        with _get_client(host, port) as client:
            resp = client.post("/api/models/unload", json={"model": model_id})
            resp.raise_for_status()

        console.print(f"[green]Model unloaded:[/green] {model_id}")
        return True
    except httpx.ConnectError:
        _report_connect_error(host, port)
        return False
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error:[/red] {format_http_error(e)}")
        return False
