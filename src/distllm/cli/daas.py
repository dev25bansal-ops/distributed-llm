"""Commands for the `daas` group.

Extracted from cli/main.py (F-20): a self-contained command group that never
needed to live in the assembly module. Behaviour is unchanged.
"""

from __future__ import annotations

import time
import typer

from distllm.cli.http_client import auth_headers as _cli_auth_headers
from distllm.cli.http_client import make_console

console = make_console()


daas_app = typer.Typer(help="Draft-as-a-Service: deploy and manage draft model endpoints")


@daas_app.command("serve")
def daas_serve(
    model: str = typer.Option(
        "HuggingFaceTB/SmolLM-135M",
        "--model",
        "-m",
        help="Draft model name (a bare 'SmolLM-135M' is not a resolvable id)",
    ),
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host (loopback by default; use 0.0.0.0 to expose)"),
    port: int = typer.Option(9000, "--port", "-p", help="Bind port"),
    api_key: str = typer.Option("", "--api-key", help="API key for authentication"),
    max_concurrent: int = typer.Option(10, "--max-concurrent", help="Max concurrent requests"),
    rate_limit: int = typer.Option(60, "--rate-limit", help="Requests per minute per key"),
    cost_per_hour: float = typer.Option(0.05, "--cost", help="Cost per hour"),
    hardware: str = typer.Option("cpu", "--hardware", help="Hardware type (cpu, cuda:0, mps)"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
):
    """Start a Draft-as-a-Service inference server.

    Exposes an OpenAI-compatible /v1/completions endpoint that serves
    draft tokens for speculative decoding from any CPU/edge device.

    Example:

        distllm daas serve --model HuggingFaceTB/SmolLM-135M --port 9000
    """
    from distllm.dist.daas_server import DaaSConfig, DaaSServer

    # Fail closed on an exposed bind without a key. The completions handler only
    # checks the key when one is configured, so binding 0.0.0.0 with the old
    # empty-key default left /v1/completions open to anyone on the network.
    _loopback = {"127.0.0.1", "::1", "localhost"}
    if host not in _loopback and not api_key:
        console.print(
            f"[red]Refusing to bind {host} without an API key.[/red]\n"
            "  An exposed DaaS endpoint with no key accepts anonymous completions.\n"
            "  Pass --api-key <key>, or bind loopback (--host 127.0.0.1)."
        )
        raise typer.Exit(2)

    console.print(
        f"Binding {host}:{port}  "
        f"auth={'api-key' if api_key else 'none (loopback only)'}"
    )

    config = DaaSConfig(
        model_name=model,
        host=host,
        port=port,
        api_key=api_key,
        max_concurrent=max_concurrent,
        rate_limit_per_minute=rate_limit,
        cost_per_hour=cost_per_hour,
        hardware=hardware,
        dtype=dtype,
    )
    server = DaaSServer(config)
    server.run()


@daas_app.command("status")
def daas_status(
    host: str = typer.Option("localhost", "--host", help="DaaS server host"),
    port: int = typer.Option(9000, "--port", "-p", help="DaaS server port"),
    api_key: str = typer.Option(
        "", "--api-key", help="API key for a key-protected DaaS server"
    ),
):
    """Show DaaS server status and metrics."""
    import httpx

    # /metrics is admin-gated on a key-protected server; the env-resolved
    # headers alone cannot reach one that was started with a different key.
    headers = _cli_auth_headers()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        with httpx.Client(timeout=5.0, headers=headers) as client:
            resp = client.get(f"http://{host}:{port}/metrics")
            resp.raise_for_status()
            metrics = resp.json()

            console.print("\n[bold]Draft-as-a-Service Status[/bold]")
            console.print(f"  Model: {metrics.get('model', 'N/A')}")
            console.print(f"  Hardware: {metrics.get('hardware', 'N/A')}")
            console.print(f"  Total requests: {metrics.get('total_requests', 0)}")
            console.print(f"  Total tokens: {metrics.get('total_tokens_generated', 0)}")
            console.print(f"  Avg latency: {metrics.get('avg_latency_ms', 0):.1f}ms")
            console.print(f"  Tokens/sec: {metrics.get('tokens_per_second', 0):.1f}")
            console.print(f"  Active: {metrics.get('active_requests', 0)}")
            console.print(f"  Errors: {metrics.get('errors', 0)}")
            console.print(f"  Uptime: {metrics.get('uptime_s', 0):.0f}s")
            console.print(f"  Cost: ${metrics.get('cost_per_hour', 0):.2f}/hr")
    except httpx.ConnectError:
        console.print(f"[red]Could not connect to DaaS server at {host}:{port}[/red]")
        raise typer.Exit(1)
    except httpx.HTTPStatusError as e:
        console.print(f"[red]DaaS server error: {e}[/red]")
        raise typer.Exit(1)


@daas_app.command("benchmark")
def daas_benchmark(
    host: str = typer.Option("localhost", "--host", help="DaaS server host"),
    port: int = typer.Option(9000, "--port", "-p", help="DaaS server port"),
    requests: int = typer.Option(100, "--requests", "-n", help="Number of requests"),
    tokens: int = typer.Option(16, "--tokens", "-t", help="Tokens per request"),
    concurrent: int = typer.Option(4, "--concurrent", "-c", help="Concurrent requests"),
    api_key: str = typer.Option(
        "", "--api-key", help="API key for a key-protected DaaS server"
    ),
):
    """Benchmark a DaaS server's throughput and latency."""
    import asyncio

    import httpx

    # The async client used to be built bare, so it could never benchmark a
    # key-protected DaaS server -- the only kind whose /metrics daas status
    # can read. Send credentials like the synchronous siblings do.
    headers = _cli_auth_headers()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Semaphore(0) never admits a waiter, so `-c 0` hung forever on the
    # gather with no output. Reject it up front instead.
    if requests < 1 or tokens < 1 or concurrent < 1:
        console.print(
            "[red]Invalid benchmark parameters:[/red] "
            f"--requests={requests}, --tokens={tokens}, --concurrent={concurrent} "
            "must all be at least 1."
        )
        raise typer.Exit(2)

    async def _bench():
        url = f"http://{host}:{port}/v1/completions"
        payload = {"prompt": [1, 2, 3], "max_tokens": tokens}
        latencies: list[float] = []
        errors = 0

        semaphore = asyncio.Semaphore(concurrent)

        async def _single_request(client: httpx.AsyncClient) -> None:
            nonlocal errors
            async with semaphore:
                start = time.monotonic()
                try:
                    resp = await client.post(url, json=payload, timeout=30.0)
                    resp.raise_for_status()
                    latencies.append(time.monotonic() - start)
                except Exception:
                    # CQ-08: count the failure and continue (reported at the end); do not abort the batch.
                    errors += 1

        async with httpx.AsyncClient(headers=headers) as client:
            tasks = [_single_request(client) for _ in range(requests)]
            total_start = time.monotonic()
            await asyncio.gather(*tasks)
            total_time = time.monotonic() - total_start

        if latencies:
            latencies.sort()
            console.print("\n[bold]DaaS Benchmark Results[/bold]")
            console.print(f"  Requests: {requests} ({errors} errors)")
            console.print(f"  Total time: {total_time:.2f}s")
            console.print(f"  Throughput: {len(latencies) / total_time:.1f} req/s")
            console.print(f"  Tokens/sec: {len(latencies) * tokens / total_time:.0f}")
            console.print(f"  Latency p50: {latencies[len(latencies) // 2] * 1000:.1f}ms")
            console.print(f"  Latency p95: {latencies[int(len(latencies) * 0.95)] * 1000:.1f}ms")
            console.print(f"  Latency p99: {latencies[int(len(latencies) * 0.99)] * 1000:.1f}ms")
        else:
            console.print("[red]All requests failed[/red]")
            return 1
        return 0

    raise typer.Exit(code=asyncio.run(_bench()))


# --- Draft fleet management ---
# The help used to promise `list, status, migrate` — three subcommands that
# do not exist, so `draft list` and friends exited 2 "No such command". Name
# the two commands that are actually registered.



def register(app: typer.Typer) -> None:
    """Attach this group to the parent app."""
    app.add_typer(daas_app, name="daas")
