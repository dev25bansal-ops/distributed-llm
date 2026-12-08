"""Cluster command group: distllm cluster."""

import os
import signal
import subprocess
import sys
import time
import uuid

import httpx
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

from distllm.cli.http_client import client_for, format_http_error, resolve_api_key

console = Console()


def _get_client(host: str, port: int) -> httpx.Client:
    return client_for(host, port)


def _admin_headers() -> dict[str, str]:
    """Authorization headers for admin-only endpoints.

    The ``/admin/v1/*`` routes require an admin-role API key; resolution goes
    through the one shared precedence every CLI command uses
    (``API_KEY`` > ``DISTLLM_API_KEY`` > key file), so the key sent here is
    always the same key ``cluster list-nodes``, ``model list``, etc. send.
    """
    api_key = resolve_api_key()
    if api_key:
        return {"Authorization": f"Bearer {api_key}"}
    return {}


def _connect_error(host: str, port: int) -> None:
    """Print a friendly message when the coordinator cannot be reached."""
    console.print(
        f"[red]Error:[/red] Could not connect to coordinator at {host}:{port}. "
        f"Is it running? Start it with [bold]distllm cluster start --model <model>[/bold] "
        f"(REST API on port {port}) or check --host/--port."
    )


def _fmt_gib(value) -> str:
    """Format a byte count as GiB, tolerating missing/non-numeric values."""
    try:
        return f"{int(value) / (1024 ** 3):.1f}GB"
    except (TypeError, ValueError):
        return "?"


def _cluster_status(host: str, port: int) -> None:
    """Show cluster status and node health (GET /v1/health).

    An unreachable coordinator raises ``typer.Exit(1)``: a monitoring script
    running ``distllm cluster status || alert`` must not read a dead
    coordinator as success.
    """
    try:
        with _get_client(host, port) as client:
            resp = client.get("/v1/health")
            resp.raise_for_status()
            data = resp.json()

        table = Table(title="Cluster Status")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        table.add_row("Status", str(data.get("status", "unknown")))
        table.add_row("Model", str(data.get("model", "")))
        table.add_row("Nodes", str(data.get("nodes", 0)))
        console.print(table)

        node_health = data.get("node_health") or {}
        # /v1/health wraps the roster as node_health.nodes = {id: {...}};
        # iterating the envelope directly printed its own keys (num_nodes,
        # total_layers, ...) as if they were node IDs and hid the real nodes.
        # Fall back to the flat {id: info} shape older payloads/doubles use.
        roster = None
        if isinstance(node_health, dict):
            inner = node_health.get("nodes")
            if isinstance(inner, dict) and inner:
                roster = inner
            elif all(isinstance(v, dict) for v in node_health.values()) and node_health:
                roster = node_health
        if roster:
            nodes_table = Table(title="Node Health")
            nodes_table.add_column("Node ID", style="cyan")
            nodes_table.add_column("Healthy", style="green")
            for node_id, info in roster.items():
                healthy = info.get("healthy", False) if isinstance(info, dict) else bool(info)
                nodes_table.add_row(str(node_id), "yes" if healthy else "no")
            console.print(nodes_table)
    except httpx.ConnectError:
        _connect_error(host, port)
        raise typer.Exit(code=1)
    except httpx.TransportError as e:
        console.print(f"[red]Error:[/red] Could not reach coordinator at {host}:{port} ({type(e).__name__})")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 503:
            console.print("[yellow]Coordinator reachable but no model is loaded.[/yellow]")
            console.print("Start one with: distllm system api --model <model>")
        else:
            console.print(f"[red]Error:[/red] {format_http_error(e)}")


def _cluster_scale(host: str, port: int, nodes: int, gpu_type: str | None = None):
    """Scale cluster to target node count."""
    # The server has no scale endpoint: /v1/cluster/scale never existed and
    # there is no /admin equivalent. Sending the request produced a bare 404
    # that read like a transient fault.
    console.print(
        "[yellow]Cluster scaling is not supported by this server build.[/yellow]\n"
        "Start or stop worker nodes directly:  distllm cluster join / cluster leave"
    )
    raise typer.Exit(2)


def _cluster_drain(host: str, port: int, node_id: str):
    """Drain a node (gracefully remove from service)."""
    try:
        with _get_client(host, port) as client:
            # The drain route lives in the admin router, addressed by node id.
            resp = client.post(f"/admin/v1/nodes/{node_id}/drain")
            resp.raise_for_status()
            data = resp.json()

        console.print(f"[green]Node drain initiated:[/green] {node_id}")
        console.print(f"Status: {data.get('status', 'pending')}")
    except httpx.ConnectError:
        console.print(f"[red]Error:[/red] Could not connect to {host}:{port}")
        # Nothing was drained: exit nonzero so `cluster drain X && ...` and
        # scripts see the failure instead of reading exit 0 as success.
        raise typer.Exit(code=1)
    except httpx.HTTPStatusError as e:
        console.print(f"[red]Error:[/red] {format_http_error(e)}")
        raise typer.Exit(code=1)


def _cluster_rebalance(host: str, port: int, strategy: str = "balanced"):
    """Rebalance load across cluster nodes."""
    # Documented in dist/api_docs.py but never implemented by any handler.
    console.print(
        "[yellow]Cluster rebalancing is not implemented by this server build.[/yellow]\n"
        "Pipeline layers are assigned at join time; rebalance requires a restart."
    )
    raise typer.Exit(2)


def _validate_model_or_exit(model: str) -> None:
    """Fail fast on a model id that cannot be loaded.

    ``cluster start`` spawns the coordinator and API server as subprocesses, so
    a bad model id produced a raw transformers traceback from the child process
    before this check existed:

        OSError: definitely/not-a-real-model is not a local folder and is not a
        valid model identifier listed on 'https://huggingface.co/models'

    Checking here turns that into one sentence with a next step, before either
    subprocess is spawned.
    """
    import os
    from pathlib import Path

    candidate = Path(model).expanduser()
    if candidate.exists():
        return  # local directory or file: transformers will handle it

    try:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
        )
    except ImportError:
        return  # hub not installed; the server will surface any problem

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        HfApi().model_info(model, token=token, timeout=10)
    except GatedRepoError:
        console.print(
            f"[red]Model is gated:[/red] {model}\n"
            "Accept its license on huggingface.co, then set [cyan]HF_TOKEN[/cyan]."
        )
        raise SystemExit(1) from None
    except RepositoryNotFoundError:
        console.print(
            f"[red]Model not found:[/red] {model}\n"
            "Hugging Face has no repository by that name.\n"
            "Find one that fits this machine:\n"
            "  [cyan]distllm model search[/cyan]"
        )
        raise SystemExit(1) from None
    except (HfHubHTTPError, httpx.HTTPError, OSError):
        # Network trouble, rate limit, offline: do not block the start. The
        # server will report the real problem if the model genuinely fails.
        # Deliberately narrow: an unexpected error here should surface rather
        # than silently skip validation.
        return


def _stop_child(proc: subprocess.Popen | None) -> None:
    """Terminate a launcher-spawned child, escalating to kill.

    Called for every child on every exit path: the launcher used to clean up
    only on Ctrl+C, so whenever the coordinator exited on its own the API
    server stayed behind, holding port 8000 (the next `cluster start` then
    looked like it did nothing).
    """
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    except OSError:
        pass


def _cluster_start(model: str, port: int, api_port: int, local: bool, dtype: str,
                   debug: bool, qr: bool = False):
    """Start the cluster; block until stopped.

    One process serves everything: ``distllm.api.server`` hosts the REST API
    on ``api_port`` AND the coordinator's NodeService gRPC listener on
    ``port`` (the port workers join) — the same shape the integration
    docker-compose documents.  The launcher used to also spawn the bare
    coordinator module, which loaded a second copy of the model in local mode
    (2x VRAM on a single-GPU box) and raced the API server for the gRPC port.
    Every spawned child is terminated on all paths — no orphans on 8000/50050.
    """
    from distllm.cli.main import _display_qr

    _validate_model_or_exit(model)

    console.print("[bold]Starting cluster...[/bold]")
    console.print(f"  Model: {model}")
    console.print(f"  gRPC port: {port}")
    console.print(f"  API port: {api_port}")
    console.print(f"  Mode: {'local' if local else 'distributed'}")

    args = [
        sys.executable, "-m", "distllm.api.server",
        "--model", model,
        "--port", str(api_port),
        "--coordinator-port", str(port),
        "--dtype", dtype,
    ]
    if local:
        args.append("--local")
    if debug:
        args.append("--debug")

    proc: subprocess.Popen | None = None
    try:
        proc = subprocess.Popen(args)
        console.print(f"[green]Server started[/green] (PID: {proc.pid})")

        # Readiness = the REST API answers /health AND the gRPC port accepts
        # TCP (the socket workers connect to). Probing the gRPC port with an
        # HTTP GET never worked — it speaks gRPC — so that check is a plain
        # TCP connect.
        import socket
        api_ready = grpc_ready = False
        for _ in range(60):
            time.sleep(0.5)
            if proc.poll() is not None:
                console.print(
                    f"[red]Server exited during startup[/red] "
                    f"(code {proc.returncode})"
                )
                # Never came up: exit with the child's own nonzero code so
                # `distllm cluster start && ...` does not treat a dead
                # cluster as a success.
                raise typer.Exit(code=proc.returncode or 1)
            if not api_ready:
                try:
                    r = httpx.get(f"http://localhost:{api_port}/health", timeout=2.0)
                    api_ready = r.status_code < 500
                except (httpx.ConnectError, httpx.TimeoutException):
                    pass
            if not grpc_ready:
                try:
                    socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
                    grpc_ready = True
                except OSError:
                    pass
            if api_ready and grpc_ready:
                break
        if api_ready:
            console.print(f"[green]API ready[/green] on port {api_port}")
        else:
            console.print("[yellow]API server may not be ready[/yellow] (timeout)")
        if grpc_ready:
            console.print(f"[green]Worker port open[/green] on {port}")
        else:
            console.print(
                f"[yellow]gRPC worker port {port} is not accepting "
                f"connections yet[/yellow]"
            )

        console.print()
        console.print(f"Workers join: distllm cluster join --coordinator localhost:{port}")
        console.print(f"API: http://localhost:{api_port}/v1/chat/completions")
        # QR goes out now, at startup: the launcher blocks below, so
        # displaying it after _cluster_start returns would never run.
        if qr:
            _display_qr(port)
        console.print("Press Ctrl+C to stop")

        try:
            proc.wait()
        except KeyboardInterrupt:
            console.print("[yellow]Stopping cluster...[/yellow]")
    except FileNotFoundError:
        console.print("[red]Error:[/red] distllm modules not found")
    finally:
        _stop_child(proc)


def _cluster_join(
    coordinator_host: str, coordinator_port: int,
    node_id: str | None, start_layer: int | None,
    end_layer: int | None, total_layers: int | None,
    listen_port: int, device: str,
    cluster_key: str | None = None,
    discover: bool = False,
    model: str | None = None,
    api_port: int | None = None,
):
    """Start a worker node and connect to an existing coordinator."""
    if node_id is None:
        node_id = f"node_{uuid.uuid4().hex[:8]}"

    # Auto-discovery via mDNS
    if discover or coordinator_host == "localhost":
        console.print("[bold]Scanning LAN for coordinators...[/bold]")
        from distllm.dist.discovery import DiscoveryClient
        client = DiscoveryClient(timeout=3.0)
        found = client.discover()
        if found:
            svc = found[0]
            coordinator_host = svc["host"]
            coordinator_port = svc["port"]
            console.print(f"  [green]Discovered:[/green] {svc['name']} at {coordinator_host}:{coordinator_port}")
            if svc.get("properties", {}).get("model"):
                console.print(f"  Model: {svc['properties']['model']}")
        elif not discover:
            pass  # use default localhost
        else:
            console.print("[yellow]No coordinators found on LAN[/yellow]")
            return

    console.print(f"[bold]Joining cluster at {coordinator_host}:{coordinator_port}...[/bold]")
    console.print(f"  Node ID: {node_id}  Listen port: {listen_port}")
    if start_layer is not None and end_layer is not None:
        console.print(f"  Layers: {start_layer}-{end_layer} of {total_layers or '?'}")

    # Get model name from coordinator or use provided model
    model_name = model or "unknown"
    if model_name == "unknown":
        try:
            import httpx
            # The coordinator's REST API listens on 8000 (api_port), not
            # coordinator_port+1 — that arithmetic dated from a design where
            # REST sat beside gRPC, so the probe always hit a dead port and
            # join without --model failed to find the model name.
            api_probe_port = int(
                api_port if api_port is not None
                else os.environ.get("DISTLLM_API_PORT", "8000")
            )
            for probe_port in (api_probe_port, coordinator_port + 1):
                try:
                    resp = httpx.get(
                        f"http://{coordinator_host}:{probe_port}/health",
                        timeout=5.0,
                    )
                except Exception:
                    continue
                if resp.status_code == 200:
                    data = resp.json()
                    model_name = data.get("model", "unknown")
                if model_name == "unknown":
                    # Try to get from /v1/models
                    try:
                        resp2 = httpx.get(f"http://{coordinator_host}:{probe_port}/v1/models", timeout=5.0)
                        if resp2.status_code == 200:
                            models = resp2.json().get("data", [])
                            if models:
                                model_name = models[0].get("id", "unknown")
                    except Exception:
                        pass
                if model_name != "unknown":
                    break
        except Exception:
            # CQ-08: best-effort: failure is non-fatal (optional capability / telemetry / cleanup).
            pass

    if model_name == "unknown":
        console.print("[red]Error:[/red] Could not determine model name. Use --model option.")
        # Nothing was joined: exit nonzero so `cluster join && ...` scripts
        # do not read this as a successful join.
        raise typer.Exit(code=1)

    # Get actual IP address of this machine before spawning worker
    import socket
    worker_host = socket.gethostbyname(socket.gethostname())

    # Pre-flight: the coordinator's gRPC port must accept TCP before a worker
    # is spawned. The worker process itself tolerates an unreachable
    # coordinator (it retries forever), so without this check `cluster join`
    # against a dead port printed "Connected to <host>:<port>" for a port
    # nothing was listening on, never failed, and leaked an orphan worker
    # when the user Ctrl+C'd. Refuse to start instead.
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(3.0)
    try:
        reachable = probe.connect_ex((coordinator_host, coordinator_port)) == 0
    except OSError:
        # Unresolvable hostname / invalid address: equally not reachable.
        reachable = False
    finally:
        probe.close()
    if not reachable:
        console.print(
            f"[red]Error:[/red] Could not connect to coordinator at "
            f"{coordinator_host}:{coordinator_port} (gRPC port not open)."
        )
        raise typer.Exit(code=1)

    args = [
        sys.executable, "-m", "distllm.dist.worker",
        "--node-id", node_id,
        "--model", model_name,
        "--start-layer", str(start_layer or 0),
        "--end-layer", str(end_layer or 0),
        "--total-layers", str(total_layers or 1),
        "--port", str(listen_port),
        "--coordinator-host", coordinator_host,
        "--coordinator-port", str(coordinator_port),
        "--device", device,
    ]
    env = os.environ.copy()
    if cluster_key:
        env["DISTLLM_CLUSTER_KEY"] = cluster_key
    try:
        # errors="replace": the child's log lines carry non-ASCII (box-drawing
        # in tables, progress bars). Decoding with the Windows console
        # codepage (cp1252) raised UnicodeDecodeError on the first such line
        # and killed the join command after a successful worker start.
        proc = subprocess.Popen(
            args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        console.print(f"[green]Worker started[/green] (PID: {proc.pid})")
        console.print(f"[dim]Connected to {coordinator_host}:{coordinator_port}[/dim]")

        # Register with coordinator — wait for worker gRPC port to be ready.
        # The REST port is the coordinator's api_port: an explicit --api-port
        # wins, then DISTLLM_API_PORT, then 8000.
        api_port = int(
            api_port if api_port is not None
            else os.environ.get("DISTLLM_API_PORT", "8000")
        )
        try:
            import socket as _sock
            import time
            # Poll until the worker's gRPC port is open (model loading takes ~30s)
            console.print("[dim]Waiting for worker to finish loading model...[/dim]")
            worker_ready = False
            for attempt in range(60):
                s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
                s.settimeout(2)
                result = s.connect_ex((worker_host, listen_port))
                s.close()
                if result == 0:
                    worker_ready = True
                    break
                time.sleep(1)
            else:
                console.print("[yellow]Worker port not open after 60s, registering anyway...[/yellow]")

            import httpx
            reg_headers = {}
            # The coordinator mints an admin key into its key file when none is
            # configured, and every other CLI command picks it up from there.
            # This registration path only looked at the environment (and in the
            # opposite order from every other command), so it could send no
            # Authorization header at all — the coordinator answered 401 and
            # the node was told nothing. Resolve through the one shared
            # precedence (API_KEY > DISTLLM_API_KEY > key file) that the rest
            # of the CLI uses.
            api_key = resolve_api_key()
            if api_key:
                reg_headers["Authorization"] = f"Bearer {api_key}"
            resp = httpx.post(
                f"http://{coordinator_host}:{api_port}/admin/v1/nodes/register",
                json={
                    "node_id": node_id,
                    "host": worker_host,
                    "port": listen_port,
                    "start_layer": start_layer or 0,
                    "end_layer": end_layer or 0,
                    "total_layers": total_layers or 1,
                    "device": device,
                    # The coordinator defaults `ready` to False and marks the
                    # node unhealthy when it is missing — so every `cluster
                    # join` produced a node the serving path filtered out
                    # (is_healthy=False) until a later health probe happened
                    # to restore it. Send what the port poll actually found.
                    "ready": worker_ready,
                },
                headers=reg_headers or None,
                timeout=60.0,
            )
            if resp.status_code in (200, 201):
                console.print(f"[green]Node registered with coordinator at {coordinator_host}:{api_port}[/green]")
            elif resp.status_code == 401:
                console.print(
                    "[yellow]Registration requires API key. Set the "
                    "[bold]API_KEY[/bold] or [bold]DISTLLM_API_KEY[/bold] "
                    "environment variable, or run from the directory holding "
                    "the coordinator's .distllm/api_key file.[/yellow]"
                )
            elif resp.status_code == 409:
                console.print("[green]Node already registered[/green]")
            else:
                console.print(f"[yellow]Registration: {resp.status_code} {resp.text[:100]}[/yellow]")
        except Exception as e:
            # CQ-08: failure is surfaced via console output; not propagated.
            console.print(f"[yellow]Registration: {e}[/yellow]")
        try:
            for line in iter(proc.stdout.readline, ''):
                print(line, end='')
        except KeyboardInterrupt:
            proc.terminate()
            console.print(f"[yellow]Worker {node_id} stopped[/yellow]")
        finally:
            proc.stdout.close()
    except FileNotFoundError:
        console.print("[red]Error:[/red] distllm modules not found")


def _cluster_leave(node_id: str, coordinator_host: str, coordinator_port: int):
    """Gracefully remove a worker node from the cluster."""
    console.print(f"Removing node [cyan]{node_id}[/cyan] from cluster...")
    try:
        # Admin router, addressed by node id, and authenticated -- the old
        # bare httpx.Client sent no key, so this was always a 401.
        #
        # Drain first so in-flight requests finish, then deregister: drain on
        # its own is not "leave". It only sets a flag, and the node stayed in
        # GET /admin/v1/nodes as `draining` forever.
        with _get_client(coordinator_host, coordinator_port) as client:
            resp = client.post(f"/admin/v1/nodes/{node_id}/drain", headers=_admin_headers())
            if resp.status_code == 200:
                console.print(f"[green]Node {node_id} drained[/green]")
            elif resp.status_code in (401, 403):
                console.print(
                    "[red]Unauthorized:[/red] draining a node requires an admin API key. "
                    "Set the [bold]DISTLLM_API_KEY[/bold] environment variable and retry."
                )
                # The node was not drained or deregistered: exit nonzero so
                # a refused leave is not read as success by scripts.
                raise typer.Exit(code=1)
            elif resp.status_code == 404:
                console.print(f"[yellow]Node {node_id} is not registered[/yellow]")
                # Nothing was removed: exit nonzero so `cluster leave X && ...`
                # does not proceed as if the node left the cluster.
                raise typer.Exit(code=1)
            else:
                console.print(f"[yellow]Drain returned: {resp.status_code}[/yellow]")
                raise typer.Exit(code=1)

            removed = client.delete(f"/admin/v1/nodes/{node_id}", headers=_admin_headers())
            if removed.status_code == 200:
                console.print(f"[green]Node {node_id} left the cluster[/green]")
            else:
                console.print(
                    f"[red]Deregister returned {removed.status_code}[/red]; the node is "
                    "still listed as draining and will need manual removal"
                )
                # The drain succeeded but the removal did not: the node is
                # still in the cluster, so a script must not read success.
                raise typer.Exit(code=1)
    except httpx.ConnectError:
        console.print(f"[red]Could not connect to {coordinator_host}:{coordinator_port}[/red]")
        # The node was not drained or deregistered: exit nonzero so a failed
        # `cluster leave` is not read as success by scripts.
        raise typer.Exit(code=1)


def _cluster_list_nodes(coordinator_host: str, coordinator_port: int):
    """List registered worker nodes (GET /admin/v1/nodes)."""
    try:
        with _get_client(coordinator_host, coordinator_port) as client:
            resp = client.get("/admin/v1/nodes", headers=_admin_headers())
            if resp.status_code in (401, 403):
                console.print(
                    "[red]Unauthorized:[/red] /admin/v1/nodes requires an admin API key. "
                    "Set the [bold]DISTLLM_API_KEY[/bold] environment variable and retry."
                )
                # The roster was not read: exit nonzero so a 401 is not
                # mistaken for an empty/successful listing by scripts.
                raise typer.Exit(code=1)
            resp.raise_for_status()
            data = resp.json()

        nodes = data.get("nodes", [])
        if not nodes:
            console.print("[yellow]No nodes registered[/yellow]")
            console.print("Workers join with: distllm cluster join --coordinator <host>:<port>")
            return

        table = Table(title=f"Cluster Nodes ({data.get('total_nodes', len(nodes))} total)")
        table.add_column("Node ID", style="cyan")
        table.add_column("Endpoint", style="white")
        table.add_column("State", style="green")
        table.add_column("Layers", style="blue")
        table.add_column("GPU", style="dim")
        table.add_column("VRAM Free", style="magenta")

        for node in nodes:
            state = "draining" if node.get("draining") else node.get("state") or (
                "healthy" if node.get("healthy") else "unhealthy"
            )
            endpoint = f"{node.get('host', '?')}:{node.get('port', '?')}"
            gpu = node.get("gpu_name") or "unknown"
            table.add_row(
                node.get("node_id", "?"),
                endpoint,
                state,
                f"{node.get('start_layer', '?')}-{node.get('end_layer', '?')}",
                gpu,
                _fmt_gib(node.get("gpu_memory_free", 0)),
            )
        console.print(table)

        summary = (
            f"[bold]{data.get('total_nodes', len(nodes))}[/bold] nodes · "
            f"[green]{data.get('healthy_count', '?')} healthy[/green] · "
            f"[yellow]{data.get('draining_count', 0)} draining[/yellow]"
        )
        console.print(summary)
    except httpx.ConnectError:
        _connect_error(coordinator_host, coordinator_port)
        # The roster was not read: exit nonzero so a monitoring script does
        # not read an unreachable coordinator as a successful listing.
        raise typer.Exit(code=1)
    except httpx.TransportError as e:
        console.print(
            f"[red]Error:[/red] Could not reach coordinator at "
            f"{coordinator_host}:{coordinator_port} ({type(e).__name__}). "
            "Note: this command talks to the REST API port (default 8000), not the gRPC port."
        )
