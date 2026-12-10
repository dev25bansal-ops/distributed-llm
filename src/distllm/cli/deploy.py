"""Deploy command for DistLLM CLI.

Deploys a model to the distributed cluster with layer partitioning
across nodes. Supports one-line HuggingFace deployment.
"""

import time

import httpx
import typer
from loguru import logger
from rich.console import Console
from rich.panel import Panel

from distllm.cli.http_client import auth_headers, make_console

console = make_console()


def run_deploy(
    model: str,
    nodes: int,
    dtype: str,
    quantization: str,
    gpu_type: str | None,
    dry_run: bool,
    wait: bool,
    host: str,
    port: int,
    console: Console,
    hf_token: str | None = None,
    auto_partition: bool = True,
) -> None:
    """Deploy a model to the distributed cluster.

    Supports one-line HuggingFace deployment:
        distllm cluster deploy meta-llama/Llama-2-7b --nodes 2

    Args:
        model: Model name or HuggingFace model ID.
        nodes: Number of worker nodes.
        dtype: Data type (float16, bfloat16, float32).
        quantization: Quantization method.
        gpu_type: Target GPU type for VRAM estimation.
        dry_run: If True, show plan without deploying.
        wait: If True, wait for deployment to complete.
        host: Coordinator host.
        port: API server port.
        console: Rich console for output.
        hf_token: HuggingFace API token for gated models.
        auto_partition: If True, auto-calculate optimal layer partitioning.
    """
    # One-line HuggingFace deploy: estimate model parameters
    if "/" in model:
        console.print(Panel(
            f"[bold green]HuggingFace Model Detected[/bold green]\n"
            f"Model: {model}\n"
            f"Nodes: {nodes} | Dtype: {dtype} | Quantization: {quantization}",
            title="DistLLM Deploy",
        ))

    console.print(f"[bold]Deploying model:[/bold] {model}")
    console.print(f"  Nodes: {nodes}")
    console.print(f"  Dtype: {dtype}")
    console.print(f"  Quantization: {quantization}")
    if gpu_type:
        console.print(f"  GPU type: {gpu_type}")
    console.print()

    # Geometry from the model's real config.json; None when it cannot be resolved.
    estimated_layers = _estimate_layers(model)
    estimated_params = _estimate_params(model)

    # Show deployment plan. Never present a guessed size as if it were measured.
    if estimated_layers is not None and estimated_params is not None:
        layers_per_node = max(1, estimated_layers // nodes) if auto_partition else max(1, 32 // nodes)
        total_layers = estimated_layers
        console.print(
            f"[bold]Model geometry:[/bold] {estimated_params:.3g}B parameters, "
            f"{estimated_layers} layers (from config.json)"
        )
    else:
        # Without a real layer count there is no honest range to print. Showing
        # a placeholder "0-15 / 16-31" is exactly the invented plan this
        # command used to emit for a 30-layer model.
        layers_per_node = 0
        total_layers = 0
        console.print(
            "[yellow]Model geometry unknown[/yellow] — the model's config.json was "
            "not found in the local HuggingFace cache, so the layer split cannot be "
            "computed. Cache the model (or pass a local path) for a real plan; the "
            "server picks the actual split when the deployment runs."
        )
    console.print()

    from rich.table import Table
    table = Table(title="Deployment Plan")
    table.add_column("Node", style="cyan")
    table.add_column("Host", style="green")
    table.add_column("Port", style="green")
    table.add_column("Layer Range", style="yellow")
    table.add_column("Est. VRAM", style="magenta")

    vram_per_layer = (
        _estimate_vram_per_layer(estimated_params, dtype, quantization, total_layers)
        if estimated_params is not None and total_layers else 0.0
    )
    for i in range(nodes):
        start_layer = i * layers_per_node
        end_layer = min((i + 1) * layers_per_node, total_layers) - 1
        vram_gb = layers_per_node * vram_per_layer
        layer_range = f"{start_layer}-{end_layer}" if layers_per_node else "server-assigned"
        table.add_row(
            f"node_{i}",
            "localhost",
            str(50051 + i),
            layer_range,
            f"~{vram_gb:.1f} GB" if vram_per_layer else "unknown",
        )

    console.print(table)
    console.print()

    if dry_run:
        console.print("[yellow]Dry run — no changes made.[/yellow]")
        return

    # Build request headers. The HF token is not a DistLLM credential -- the
    # API key comes from auth_headers(), or every deploy was a 401.
    headers = {"Content-Type": "application/json", **auth_headers()}

    # Send deployment request to coordinator
    console.print("[bold]Sending deployment request...[/bold]")
    try:
        with httpx.Client(timeout=30.0, headers=headers) as client:
            response = client.post(
                # /api/models/load, not /v1/models/{model}/load -- the latter
                # is not a route the server has ever served.
                f"http://{host}:{port}/api/models/load",
                json={
                    "model": model,
                    "dtype": dtype,
                    "quantization": quantization,
                    "num_nodes": nodes,
                    "auto_partition": auto_partition,
                },
            )
            response.raise_for_status()
            console.print("[green]Deployment request accepted.[/green]")
    except httpx.ConnectError:
        console.print(f"[yellow]Could not reach API at {host}:{port}. Starting local mode...[/yellow]")
        _deploy_local(model, dtype, quantization, nodes, console)
        # The cluster deploy never happened. The guidance above is still
        # useful, but a script chaining `cluster deploy ... && next-step`
        # must not read exit 0 as "deployed". Distinct code 7 keeps this
        # separable from a server-rejected deploy (1).
        raise typer.Exit(7)
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Deployment failed: {e.response.text}[/red]")
        raise typer.Exit(1)

    if wait:
        console.print("[bold]Waiting for deployment to complete...[/bold]")
        max_wait = 300  # 5 minutes
        start = time.time()
        while time.time() - start < max_wait:
            try:
                with httpx.Client(timeout=10.0, headers=auth_headers()) as client:
                    resp = client.get(f"http://{host}:{port}/health")
                    resp.raise_for_status()
                    data = resp.json()
                    node_count = data.get("nodes", 0)
                    if node_count >= nodes:
                        console.print(f"[green]Deployment complete: {node_count}/{nodes} nodes ready.[/green]")
                        _print_usage_example(host, port, model)
                        return
                    console.print(f"  Waiting... {node_count}/{nodes} nodes registered")
            except Exception:
                logger.debug("Deploy operation failed (non-fatal)")
            time.sleep(5)

        console.print("[red]Deployment timed out after 5 minutes.[/red]")
        # A deployment that never became ready is a failure; exiting 0 made
        # `cluster deploy ... && next-step` continue as if it had.
        raise typer.Exit(1)
    else:
        _print_usage_example(host, port, model)


def _estimate_layers(model_name: str) -> int | None:
    """Real transformer layer count from the model's config.json.

    Returns ``None`` when the geometry cannot be resolved. Name-pattern
    guessing used to live here and produced "~32 layers, 16-31" for a
    30-layer SmolLM-135M; callers must render "unknown" rather than a guess.
    """
    try:
        from distllm.cli.tune import ModelGeometryError, resolve_model_geometry

        return resolve_model_geometry(model_name).num_hidden_layers
    except Exception:
        # Deliberately broad: an unresolved model (offline, not cached, no
        # config) is a normal "unknown", never a reason to abort a deploy.
        return None


def _estimate_params(model_name: str) -> float | None:
    """Real parameter count (billions) from the model's config.json.

    Returns ``None`` when it cannot be resolved — see ``_estimate_layers``.
    """
    try:
        from distllm.cli.tune import resolve_model_geometry

        return resolve_model_geometry(model_name).num_params / 1e9
    except Exception:
        return None


def _estimate_vram_per_layer(params_b: float, dtype: str, quantization: str,
                             layers: int | None = None) -> float:
    """Estimate VRAM per layer in GB from a real parameter count and layer count."""
    bytes_per_param = 2 if dtype == "float16" else 4
    if "4bit" in quantization:
        bytes_per_param = 0.5
    elif "8bit" in quantization:
        bytes_per_param = 1
    total_bytes = params_b * 1e9 * bytes_per_param
    return (total_bytes / max(layers or 1, 1)) / 1e9


def _deploy_local(model: str, dtype: str, quantization: str, nodes: int, console: Console) -> None:
    """Guide local-mode deployment without a running coordinator.

    Deliberately does NOT spawn the blocking inference server from inside
    ``deploy`` — that would wedge the CLI until Ctrl-C. Print the exact
    command instead.
    """
    console.print("[bold]Local mode instructions:[/bold]")
    console.print("  Run in another terminal:")
    console.print(
        f"    [cyan]distllm system run --model {model} --local --dtype {dtype}"
        f"{' --quantization ' + quantization if quantization != 'none' else ''}[/cyan]"
    )
    console.print("  The API server comes up on http://localhost:8000")


def _print_usage_example(host: str, port: int, model: str) -> None:
    """Print usage examples after successful deployment."""
    console.print()
    console.print(Panel(
        f"[bold]Model deployed![/bold]\n\n"
        f"[dim]Try it:[/dim]\n"
        f"  curl http://{host}:{port}/v1/chat/completions \\\n"
        f"    -H 'Content-Type: application/json' \\\n"
        f"    -d '{{\"model\": \"{model}\", \"messages\": [{{\"role\": \"user\", \"content\": \"Hello!\"}}]}}'\n\n"
        f"[dim]Or use the SDK:[/dim]\n"
        f"  from distllm_sdk import DistLLMClient\n"
        f"  client = DistLLMClient(base_url='http://{host}:{port}')\n"
        f"  response = client.chat_completions('{model}', [{{'role': 'user', 'content': 'Hello!'}}])'",
        title="Quick Start",
    ))
