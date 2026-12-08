"""DistLLM CLI - Unified command-line interface for Distributed LLM."""

import os
import sys
import time

# typer/rich are in the [cli] extra, not core deps (pyproject: "Core should be
# CLI-free so headless/library users don't pull unnecessary dependencies").
# The console script is installed for every user regardless, so a bare
# `pip install distributed-llm` followed by `distllm` used to die with a raw
# ModuleNotFoundError traceback -- a stranger's first command. Fail with the
# install line instead.
try:
    import typer
    from rich.console import Console
    from rich.table import Table
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the install gate
    if exc.name in {"typer", "rich"}:
        sys.stderr.write(
            "distllm: the CLI needs extra dependencies that this install lacks "
            f"({exc.name}).\n"
            "Install them with:\n\n"
            '    pip install "distributed-llm[cli]"\n\n'
            "Library users can ignore this: importing `distllm` does not need them.\n"
        )
        raise SystemExit(1) from None
    raise

from loguru import logger


def _force_utf8_output() -> None:
    """Reconfigure stdout/stderr to UTF-8 before any command writes.

    The CLI prints box drawing, ≥/≤, arrows and check marks. On a console whose
    encoding cannot represent them (Windows cp1252, a C/POSIX locale) every
    such command died with UnicodeEncodeError *after* doing its work, so the
    output was lost and the exit code was still 0 -- e.g. `distllm cli-doctor`.
    Reconfiguring is a no-op where the stream is already UTF-8.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            # Detached or already-closed stream (pytest capture, pipes).
            pass


_force_utf8_output()


def _cli_auth_headers() -> dict[str, str]:
    """Authorization headers for commands implemented inline in main.py.

    Several subcommands here build a bare httpx request instead of going
    through client_for(), so they sent no credentials and every call was a 401
    against a key-protected server. Resolve once, here, so they all agree.
    """
    from distllm.cli.http_client import auth_headers

    return auth_headers()


def _display_qr(port: int = 50050) -> None:
    """Display a QR code for joining the cluster."""
    import socket
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    join_cmd = f"distllm cluster join --coordinator {local_ip}:{port}"
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(join_cmd)
        qr.print_ascii(invert=False)
    except ImportError:
        pass
    print(f"\n   Join this cluster: {join_cmd}")


app = typer.Typer(
    name="distllm",
    help="Distributed LLM Inference System - Run large language models across multiple GPU-equipped machines",
    add_completion=True,
    rich_markup_mode="rich",
)
console = Console()


def _distllm_version() -> str:
    """Installed package version, falling back to the source constant."""
    try:
        from importlib.metadata import version as _pkg_version

        return _pkg_version("distributed-llm")
    except Exception:
        try:
            from distllm import __version__

            return __version__
        except Exception:
            return "unknown"


def _version_callback(value: bool) -> None:
    """Print the package version and exit."""
    if not value:
        return
    console.print(f"distllm {_distllm_version()}")
    raise typer.Exit()


@app.callback()
def _app_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        help="Show the distllm version and exit.",
        callback=_version_callback,
        is_eager=True,
    ),
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Show full tracebacks instead of short error messages.",
    ),
    quiet: bool = typer.Option(
        False,
        "--quiet",
        "-q",
        help="Suppress informational output; errors only.",
    ),
) -> None:
    """Distributed LLM Inference System."""
    # Store the flags where the error handler and command bodies can read them.
    import os

    # Only write when the flag was actually supplied. Assigning unconditionally
    # erased a DISTLLM_CLI_VERBOSE=1 the user exported, so the env switch that
    # _friendly_error documents could never take effect.
    if verbose:
        os.environ["DISTLLM_CLI_VERBOSE"] = "1"
    if quiet:
        os.environ["DISTLLM_CLI_QUIET"] = "1"


def _friendly_error(exc: BaseException) -> None:
    """Render an uncaught command error without a raw traceback.

    A user who mistypes a model id should see one sentence and a next step, not
    a 30-frame traceback from inside transformers. The full traceback is still
    available with --verbose, and DISTLLM_CLI_VERBOSE=1.
    """
    import os
    import traceback

    if os.environ.get("DISTLLM_CLI_VERBOSE"):
        traceback.print_exc()
        return

    message = str(exc).strip() or exc.__class__.__name__

    # Pull the useful sentence out of the common library errors rather than
    # printing the whole multi-line blob.
    if "is not a local folder and is not a valid model identifier" in message:
        model = message.split(" is not a local folder")[0].strip()
        console.print(
            f"[red]Model not found:[/red] {model}\n"
            "It is not a local path and Hugging Face does not have it.\n"
            "Find one that fits this machine with:\n"
            "  [cyan]distllm model search[/cyan]"
        )
        return
    if "Expecting value" in message or "JSONDecodeError" in exc.__class__.__name__:
        console.print(
            f"[red]Could not parse a server response:[/red] {message}\n"
            "Check that the API server is the version you expect."
        )
        return
    if isinstance(exc, (ConnectionError, TimeoutError)) or "Connection" in exc.__class__.__name__:
        console.print(
            f"[red]Connection failed:[/red] {message}\n"
            "Is the server running? Start one with "
            "[cyan]distllm cluster start --model <model>[/cyan]"
        )
        return

    console.print(f"[red]Error:[/red] {message.splitlines()[0]}")
    if len(message.splitlines()) > 1:
        console.print("[dim]Run again with --verbose for the full traceback.[/dim]")
    else:
        console.print("[dim]Run again with --verbose for the full traceback.[/dim]")


def main() -> None:
    """Entry point for the distllm CLI.

    Wraps ``app()`` so an unexpected exception prints a short message instead of
    a traceback. Ctrl-C exits quietly.
    """
    try:
        app()
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except SystemExit:
        raise
    except typer.Exit:
        raise
    except BaseException as exc:  # noqa: BLE001 - last-resort handler
        _friendly_error(exc)
        raise SystemExit(1) from None


@app.command("shell")
def shell(
    model: str = typer.Option(
        "distributed-llm", "--model", "-m", help="Model to chat with"
    ),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    temperature: float = typer.Option(0.7, "--temp", help="Sampling temperature"),
    max_tokens: int = typer.Option(1024, "--max-tokens", help="Max tokens per reply"),
    session: str = typer.Option(
        "", "--session", "-s", help="Resume a saved session by name"
    ),
):
    """Interactive shell: slash commands, @file context, saved sessions.

    The full-screen counterpart to `distllm chat`: /help lists the commands,
    @path attaches a file to the next message, and every session is saved to
    .distllm/sessions so it can be resumed with --session.
    """
    from distllm.cli.shell import load_session, run_shell

    if session:
        try:
            restored = load_session(session)
        except FileNotFoundError as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(1) from exc
        model = restored.model or model
        temperature = restored.temperature
        max_tokens = restored.max_tokens

    raise typer.Exit(
        run_shell(
            model=model,
            base_url=f"http://{host}:{port}",
            temperature=temperature,
            max_tokens=max_tokens,
            session_name=session,
        )
    )


@app.command("quickstart")
def quickstart(
    model: str = typer.Option(
        None, "--model", "-m", help="Model to run (default: largest that fits this machine)"
    ),
    query: str = typer.Option(
        "", "--search", help="Bias the automatic model choice, e.g. 'code' or 'qwen'"
    ),
    port: int = typer.Option(50050, "--port", "-p", help="Coordinator gRPC port"),
    api_port: int = typer.Option(8000, "--api-port", help="REST API port"),
    no_start: bool = typer.Option(
        False, "--no-start", help="Pick a model and show the command, do not start"
    ),
):
    """Detect hardware, pick a model, start a cluster, verify it works.

    The single command to run first. Equivalent to working out what fits, then
    `cluster start --model … --local`, then polling /health by hand.
    """
    from distllm.cli.quickstart import run_quickstart

    raise typer.Exit(
        run_quickstart(
            model=model,
            query=query,
            port=port,
            api_port=api_port,
            no_start=no_start,
        )
    )


@app.command("selftest")
def selftest(
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output (for CI)"),
    strict: bool = typer.Option(
        False, "--strict", help="Treat warnings as failures"
    ),
):
    """Verify this installation: entry points, imports, catalog, API.

    Where `cli-doctor` inspects the machine (CUDA, ports, disk), this checks the
    package itself — that every console script resolves, the modules import,
    Hugging Face is reachable, and a real /health request succeeds.
    """
    from distllm.cli.selftest import run_selftest

    raise typer.Exit(run_selftest(as_json=as_json, strict=strict))


@app.command("completion")
def completion_command(
    shell: str = typer.Argument(
        ...,
        help="Shell to generate completion for (bash, zsh, fish, powershell)",
    ),
) -> None:
    """Generate shell autocomplete scripts for distllm CLI.

    For one-step installation in your current shell, prefer:

        distllm --install-completion

    Usage:
        distllm completion bash >> ~/.bashrc
        distllm completion zsh >> ~/.zshrc
        distllm completion fish > ~/.config/fish/completions/distllm.fish
        distllm completion powershell >> $PROFILE

    Then restart your shell or source the file.
    """
    import subprocess
    import sys

    shell_map = {
        "bash": "bash",
        "zsh": "zsh",
        "fish": "fish",
        "powershell": "powershell",
    }

    if shell not in shell_map:
        console.print(f"[red]Unsupported shell: {shell}[/red]")
        console.print(f"Supported: {', '.join(shell_map.keys())}")
        raise typer.Exit(1)

    # Typer provides built-in completion via the --show-completion flag
    if shell == "bash":
        script = """
# DistLLM CLI autocomplete for bash
_evalcache() { eval "$1"; }
_distllm_bash_complete() {
    local IFS=$'\\n'
    COMPREPLY=( $(compgen -W "$(distllm --show-completion bash)" -- "${COMP_WORDS[COMP_CWORD]}") )
}
complete -F _distllm_bash_complete distllm
"""
    elif shell == "zsh":
        script = """# DistLLM CLI autocomplete for zsh
#compdef distllm
_distllm() {
    compadd $(distllm --show-completion zsh)
}
_distllm
"""
    elif shell == "fish":
        script = """# DistLLM CLI autocomplete for fish
complete -c distllm -f
complete -c distllm -a '(distllm --show-completion fish)'
"""
    elif shell == "powershell":
        script = """# DistLLM CLI autocomplete for PowerShell
Register-ArgumentCompleter -Native -CommandName distllm -ScriptBlock {
    param($commandName, $wordToComplete, $cursorPosition)
    distllm --show-completion powershell | ForEach-Object {
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
    }
}
"""
    else:
        script = ""

    # `distllm completion bash >> ~/.bashrc` is the documented install. When
    # stdout is redirected, emit only the script: the banner and footer are
    # not shell syntax, and writing them into an rc file made every new shell
    # print "Generated: command not found".
    if not sys.stdout.isatty():
        sys.stdout.write(script)
        sys.stdout.flush()
        return

    console.print(f"[green]Generated {shell} completion script:[/green]")
    console.print()
    console.print(script)
    console.print("[dim]Add this to your shell config file to enable autocomplete.[/dim]")

# ── Command groups ──────────────────────────────────────────────────────
#
#   cluster    — cluster management (start, join, status, scale, deploy)
#   model      — model lifecycle (list, load, compress, adapters)
#   config     — configuration (setup, validate, webhook, quota, backup)
#   benchmark  — benchmarking (run, compare, profile, verify)
#   security   — TLS certificates and keys
#   system     — daemons, diagnostics, logs, notifications
#

# no_args_is_help makes a bare `distllm model` print its subcommands instead of
# "Missing command." -- what every other CLI does, and what a user typing a
# group name is asking for.
cluster_app = typer.Typer(help="Manage cluster: start, join, status, list-nodes, scale, drain, deploy", no_args_is_help=True)
model_app = typer.Typer(help="Manage models: list, load, info, compress, adapters", no_args_is_help=True)
benchmark_app = typer.Typer(help="Run benchmarks, compare results, profile inference", no_args_is_help=True)
config_app = typer.Typer(help="Configuration, setup, webhooks, quotas, backups", no_args_is_help=True)
security_app = typer.Typer(help="TLS certificates and cryptographic keys", no_args_is_help=True)
system_app = typer.Typer(help="Daemons, diagnostics, logs, notifications, cost analysis", no_args_is_help=True)
router_app = typer.Typer(
    help="Model router (no subcommands yet — rules/test/stats/patterns are not implemented)"
)

# Nested groups
model_adapters_app = typer.Typer(help="Manage LoRA/QLoRA adapters")
system_logs_app = typer.Typer(help="Stream and filter logs")

# Module-owned groups (each module owns its Typer app; see the module files)
from distllm.cli.backup import backup_app
from distllm.cli.cert import cert_app
from distllm.cli.notify import notify_app
from distllm.cli.profile_presets import profile_app
from distllm.cli.quota import quota_app
from distllm.cli.verify import verify_app
from distllm.cli.webhook import webhook_app

app.add_typer(cluster_app, name="cluster")
app.add_typer(model_app, name="model")
app.add_typer(benchmark_app, name="benchmark")
app.add_typer(config_app, name="config")
app.add_typer(security_app, name="security")
app.add_typer(system_app, name="system")
app.add_typer(router_app, name="router")

from distllm.cli.prompts import prompt_app

# Nested group registrations
model_app.add_typer(model_adapters_app, name="adapters")
model_app.add_typer(prompt_app, name="prompt")
benchmark_app.add_typer(verify_app, name="verify")
config_app.add_typer(webhook_app, name="webhook")
config_app.add_typer(quota_app, name="quota")
config_app.add_typer(backup_app, name="backup")
config_app.add_typer(profile_app, name="profile")
security_app.add_typer(cert_app, name="cert")
system_app.add_typer(system_logs_app, name="logs")
system_app.add_typer(notify_app, name="notify")
defrag_app = typer.Typer(help="GPU memory defragmentation: status, run, stats")
system_app.add_typer(defrag_app, name="defrag")


@defrag_app.command("status")
def defrag_status(
    host: str = typer.Option("localhost", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Show defragmentation status and fragmentation ratio."""
    import httpx

    base_url = f"http://{host}:{port}"
    try:
        resp = httpx.get(f"{base_url}/v1/defrag/status", timeout=5.0, headers=_cli_auth_headers())
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    if not data.get("enabled"):
        console.print("[yellow]Defragmentation is disabled[/yellow]")
        return

    from rich.table import Table
    t = Table(title="Defragmentation Status")
    t.add_column("Metric", style="cyan")
    t.add_column("Value", style="green")
    t.add_row("Policy", data.get("policy", "N/A"))
    t.add_row("Fragmentation Ratio", f"{data.get('fragmentation_ratio', 0):.2%}")
    t.add_row("Predictive (5 steps)", f"{data.get('predictive_fragmentation', 0):.2%}")
    stats = data.get("stats", {})
    t.add_row("Total Passes", str(stats.get("defrag_count", 0)))
    t.add_row("Blocks Moved", str(stats.get("blocks_moved", 0)))
    t.add_row("Bytes Compacted", f"{stats.get('bytes_compacted', 0) / 1024 / 1024:.1f} MB")
    t.add_row("Total Time", f"{stats.get('total_time_ms', 0):.1f} ms")
    t.add_row("Peak Fragmentation", f"{stats.get('peak_fragmentation_ratio', 0):.2%}")
    console.print(t)

    config = data.get("config", {})
    if config:
        ct = Table(title="Configuration")
        ct.add_column("Setting", style="cyan")
        ct.add_column("Value", style="green")
        ct.add_row("Interval", f"{config.get('interval_seconds', 0)}s")
        ct.add_row("Max Blocks/Pass", str(config.get("max_blocks_per_pass", 0) or "unlimited"))
        ct.add_row("Tiered Compaction", str(config.get("tiered_compaction", False)))
        ct.add_row("Predictive", str(config.get("enable_predictive", False)))
        console.print(ct)


@defrag_app.command("run")
def defrag_run(
    host: str = typer.Option("localhost", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Trigger an immediate defragmentation pass."""
    import httpx

    base_url = f"http://{host}:{port}"
    try:
        resp = httpx.post(f"{base_url}/v1/defrag/run", timeout=120.0, headers=_cli_auth_headers())
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    if "error" in data:
        console.print(f"[red]{data['error']}[/red]")
        raise typer.Exit(1)

    from rich.table import Table
    for backend_key, result in data.items():
        t = Table(title=f"Defrag Result — {backend_key}")
        t.add_column("Metric", style="cyan")
        t.add_column("Value", style="green")
        t.add_row("Blocks Moved", str(result.get("blocks_moved", 0)))
        t.add_row("Bytes Compacted", f"{result.get('bytes_compacted', 0) / 1024 / 1024:.1f} MB")
        t.add_row("Duration", f"{result.get('time_ms', 0):.1f} ms")
        t.add_row("Frag Before", f"{result.get('fragmentation_before', 0):.2%}")
        t.add_row("Frag After", f"{result.get('fragmentation_after', 0):.2%}")
        t.add_row("Tier", result.get("tier_used", "N/A"))
        console.print(t)


@defrag_app.command("stats")
def defrag_stats(
    host: str = typer.Option("localhost", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Show historical defragmentation statistics."""
    import httpx

    base_url = f"http://{host}:{port}"
    try:
        resp = httpx.get(f"{base_url}/v1/defrag/stats", timeout=5.0, headers=_cli_auth_headers())
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        console.print(f"[red]Error: {e}[/red]")
        raise typer.Exit(1)

    if not data.get("enabled"):
        console.print("[yellow]Defragmentation is disabled[/yellow]")
        return

    stats = data.get("stats", {})
    from rich.table import Table
    t = Table(title="Defragmentation Statistics")
    t.add_column("Metric", style="cyan")
    t.add_column("Value", style="green")
    t.add_row("Total Passes", str(stats.get("defrag_count", 0)))
    t.add_row("Blocks Moved", str(stats.get("blocks_moved", 0)))
    t.add_row("Bytes Compacted", f"{stats.get('bytes_compacted', 0) / 1024 / 1024:.1f} MB")
    t.add_row("Total Time", f"{stats.get('total_time_ms', 0):.1f} ms")
    t.add_row("Avg Time/Pass", f"{stats.get('total_time_ms', 0) / max(stats.get('defrag_count', 1), 1):.1f} ms")
    t.add_row("L1 (Hot) Passes", str(stats.get("l1_count", 0)))
    t.add_row("L2 (Warm) Passes", str(stats.get("l2_count", 0)))
    t.add_row("L3 (Cold) Passes", str(stats.get("l3_count", 0)))
    t.add_row("Peak Fragmentation", f"{stats.get('peak_fragmentation_ratio', 0):.2%}")
    t.add_row("Current Fragmentation", f"{stats.get('last_fragmentation_ratio', 0):.2%}")
    console.print(t)

    history = data.get("fragmentation_history", [])
    if history:
        console.print(f"\n[bold]Fragmentation History[/bold] (last {len(history)} samples)")
        console.print(f"  Min: {min(history):.2%}, Max: {max(history):.2%}, Avg: {sum(history)/len(history):.2%}")


@system_app.command("schedule-viz")
def system_schedule_viz(
    host: str = typer.Option("localhost", help="Coordinator host"),
    port: int = typer.Option(8000, help="Coordinator API port"),
    output: str | None = typer.Option(None, "--output", "-o", help="HTML output file path"),
    last_n: int = typer.Option(20, "--last", "-n", help="Number of recent iterations to show"),
    api_key: str | None = typer.Option(None, "--api-key", help="[DEPRECATED] Use API_KEY env var instead. API key for authentication"),
):
    """Visualize scheduling decisions as ASCII timeline or HTML."""
    if api_key:
        logger.warning("--api-key is deprecated. Set API_KEY env var instead.")
    import httpx

    base_url = f"http://{host}:{port}"
    # The flag is deprecated in favour of the env var, so the env var must
    # actually be read: building headers only from --api-key meant the
    # recommended invocation was the one that got a 401.
    headers = _cli_auth_headers()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = httpx.get(f"{base_url}/v1/scheduler/stats", headers=headers, timeout=5.0)
        resp.raise_for_status()
        stats = resp.json()
    except Exception as e:
        console.print(f"[red]Error connecting to coordinator: {e}[/red]")
        raise typer.Exit(1)

    # Display current stats
    console.print("[bold]Scheduler Status[/bold]")
    console.print(f"  Active: {stats.get('active_requests', 0)}")
    console.print(f"  Pending: {stats.get('pending_requests', 0)}")
    console.print(f"  Preempted: {stats.get('preempted_requests', 0)}")
    console.print(f"  Iteration: {stats.get('iteration', 0)}")
    console.print(f"  Batch size: {stats.get('max_batch_size', 0)}")
    console.print(f"  Tokens/batch: {stats.get('max_tokens_per_batch', 0)}")
    console.print(f"  Prefill tokens: {stats.get('total_prefill_tokens', 0)}")
    console.print(f"  Decode tokens: {stats.get('total_decode_tokens', 0)}")

    advanced = stats.get("advanced", {})
    if advanced:
        console.print("\n[bold]Advanced Features[/bold]")
        for key, val in advanced.items():
            console.print(f"  {key}: {val}")

    if output:
        # The coordinator API only exposes current counters, not the
        # per-iteration history the visualizer's timeline needs — so a bare
        # visualizer rendered an empty "No scheduling history captured."
        # placeholder. Emit the live stats as the report instead: real
        # numbers now, rather than a truthful-but-empty page.
        rows = "".join(
            f"<tr><td>{key.replace('_', ' ')}</td><td>{val}</td></tr>"
            for key, val in stats.items()
            if not isinstance(val, (dict, list))
        )
        html = (
            "<!DOCTYPE html><html><head><title>DistLLM Scheduler Stats</title>"
            "<style>body{font-family:monospace;background:#1a1a2e;color:#e0e0e0;"
            "padding:20px}table{border-collapse:collapse}td{border:1px solid #333;"
            "padding:6px 10px}th{background:#16213e;color:#00d4ff;padding:6px 10px}"
            "</style></head><body><h1>DistLLM Scheduler Stats</h1>"
            f"<table><tr><th>Metric</th><th>Value</th></tr>{rows}</table>"
            f"<p style='color:#666;font-size:11px;'>Source: {base_url}/v1/scheduler/stats"
            f" — {time.strftime('%Y-%m-%d %H:%M:%S')}</p></body></html>"
        )
        with open(output, "w", encoding="utf-8") as f:
            f.write(html)
        console.print(f"\n[green]HTML written to {output}[/green]")


@config_app.command("setup")
def config_setup(
    config_path: str = typer.Option("config.yaml", "--config", "-c", help="Output config file path"),
):
    """Interactive setup wizard for cluster configuration."""
    from distllm.cli.setup import run_setup
    run_setup(config_path, console)


@system_app.command("run")
def system_run(
    model: str = typer.Option(..., "--model", "-m", help="Model name or path"),
    local: bool = typer.Option(False, "--local", "-l", help="Run in single-node local mode"),
    config: str | None = typer.Option(None, "--config", "-c", help="Config file path"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type (float16, float32, bfloat16)",),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens to generate"),
    temperature: float = typer.Option(0.7, "--temperature", help="Sampling temperature"),
    prompt: str | None = typer.Option(None, "--prompt", help="Single prompt (non-interactive)"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug mode with tensor shape logging"),
    download_dir: str | None = typer.Option(
        None, "--download-dir",
        help="Directory to download model weights into (default: HuggingFace cache)",
    ),
):
    """Run the distributed LLM system."""
    from distllm.cli.run import run_inference
    run_inference(
        model=model,
        local=local,
        config=config,
        port=port,
        dtype=dtype,
        max_tokens=max_tokens,
        temperature=temperature,
        prompt=prompt,
        console=console,
        debug=debug,
        download_dir=download_dir,
    )


@config_app.command("validate")
def config_validate(
    config: str | None = typer.Option(
        None, "--config", "-c", help="Path to config.yaml (default: auto-discover)"
    ),
):
    """Validate configuration (config.yaml + env vars) and exit."""
    from distllm.cli.config_commands import run_config_validate
    run_config_validate(config_path=config, out=console)


@config_app.command("reference")
def config_reference(
    output: str = typer.Option("", "--output", "-o", help="Output file (default: stdout)"),
):
    """Generate configuration reference documentation from Pydantic models."""
    from distllm.config.reference import generate_config_reference
    from distllm.config.settings import DistLLMSettings

    doc = generate_config_reference(DistLLMSettings)
    if output:
        with open(output, "w") as f:
            f.write(doc)
        console.print(f"[green]Config reference written to {output}[/green]")
    else:
        console.print(doc)


@config_app.command("openapi")
def config_openapi(
    output: str = typer.Option("", "--output", "-o", help="Output file (default: stdout)"),
    format: str = typer.Option("json", "--format", "-f", help="Output format: json or yaml"),
):
    """Export the OpenAPI specification for code generation and documentation.

    Generates a standalone OpenAPI 3.1 spec from the FastAPI application
    that can be used with code generators (openapi-generator, swagger-codegen),
    API gateways, and documentation tools.
    """
    import json

    # Reject unknown formats instead of silently emitting JSON: the help
    # documents json or yaml only, and writing JSON into e.g. a .xml path
    # while printing a success banner claims a format that was never produced.
    fmt = (format or "json").strip().lower()
    if fmt not in ("json", "yaml"):
        console.print(
            f"[red]Unsupported format:[/red] {format!r} (expected 'json' or 'yaml')"
        )
        raise typer.Exit(2)

    # Build the FastAPI app to extract the schema
    from distllm.api.server import app as fastapi_app

    schema = fastapi_app.openapi()

    # Add DistLLM-specific metadata
    schema["info"]["x-distllm-version"] = _distllm_version()
    schema["info"]["x-sdk-version"] = "1.0.0"

    if fmt == "yaml":
        try:
            import yaml
            content = yaml.dump(schema, default_flow_style=False, sort_keys=False)
        except ImportError:
            # --format yaml was explicitly requested; a silent JSON fallback
            # would hand the caller a format it did not ask for.
            console.print(
                "[red]PyYAML is required for --format yaml but is not installed[/red]"
            )
            raise typer.Exit(1) from None
    else:
        content = json.dumps(schema, indent=2)

    if output:
        with open(output, "w") as f:
            f.write(content)
        console.print(f"[green]OpenAPI spec written to {output}[/green]")
    else:
        # write() rather than console.print(): Rich wraps long lines at the
        # terminal width, inserting raw newlines inside JSON/YAML scalars and
        # making stdout unparseable (json.loads: "Invalid control character").
        sys.stdout.write(content + "\n")
        sys.stdout.flush()


# --- model group ---
@model_app.command("list")
def model_list(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """List available and loaded models."""
    from distllm.cli.models import _list_models
    if _list_models(host, port) is False:
        # Unreachable server / HTTP error already printed: exit nonzero so a
        # script sees the failure instead of reading exit 0 as success.
        raise typer.Exit(code=1)


@model_app.command("info")
def model_info(
    model_id: str = typer.Argument(..., help="Model identifier"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Show detailed model information."""
    from distllm.cli.models import _model_info
    if _model_info(host, port, model_id) is False:
        raise typer.Exit(code=1)


@model_app.command("search")
def model_search(
    query: str = typer.Argument("", help="Search term, e.g. 'qwen' or 'code'"),
    limit: int = typer.Option(15, "--limit", "-n", help="Max results to show"),
    all_models: bool = typer.Option(
        False, "--all", help="Show everything found, not just what fits this machine"
    ),
    dtype: str = typer.Option("float16", "--dtype", help="Assume this dtype for sizing"),
    context: int = typer.Option(4096, "--context", help="Assume this context length"),
    source: str = typer.Option(
        "all", "--source", help="Catalog to search: hf, ollama, or all"
    ),
):
    """Search public model catalogs and show what this machine can run.

    Queries Hugging Face (and Ollama when available) for real models with real
    parameter counts, then reports which fit the detected hardware, which do
    not, and what quantization would make the latter fit.
    """
    from distllm.cli.onboard import _detect_hardware, _hardware_profile
    from distllm.models.catalog import search_all, search_huggingface, search_ollama
    from distllm.models.recommend import rank

    hw = _hardware_profile(_detect_hardware())
    if hw.is_cpu_only:
        console.print(
            "[yellow]No CUDA GPU detected — sizing against system RAM. "
            "CPU inference is much slower.[/yellow]"
        )
    else:
        console.print(
            f"[dim]Target: {hw.gpu_name or 'GPU'} — "
            f"{hw.total_vram_gb:.1f} GB VRAM across {hw.gpu_count} device(s)[/dim]"
        )

    # An unknown --source used to fall through to the all-catalog search and
    # exit 0, so a typo produced a full results table for a catalog the user
    # did not ask for. Reject anything but the documented values.
    if source not in ("hf", "ollama", "all"):
        console.print(
            f"[red]Invalid --source '{source}':[/red] choose hf, ollama, or all."
        )
        raise typer.Exit(1)

    if source == "hf":
        found = search_huggingface(query, limit=max(limit * 3, 30))
    elif source == "ollama":
        found = search_ollama(query, limit=max(limit * 3, 30))
    else:
        found = search_all(query, limit=max(limit * 3, 30))

    if not found:
        console.print(
            "[red]No models found.[/red] Check your connection, or try a "
            "different search term."
        )
        raise typer.Exit(1)

    pairs = [(c.model_id, c.params) for c in found if c.params]
    by_id = {c.model_id: c for c in found}

    if all_models:
        table = Table(title=f"Search results for {query or '(all)'}")
        table.add_column("Model", style="cyan")
        table.add_column("Size", justify="right")
        table.add_column("Downloads", justify="right")
        table.add_column("Source")
        for cand in found[:limit]:
            table.add_row(
                cand.model_id, cand.size_label, f"{cand.downloads:,}", cand.source
            )
        console.print(table)
        return

    fits, too_big = rank(
        pairs, hw, dtype=dtype, context_tokens=context, max_results=limit
    )

    if fits:
        table = Table(title="Runs on this machine — " + (query if query else "all " + str(len(found)) + " models"))
        table.add_column("Model", style="green")
        table.add_column("Params", justify="right")
        table.add_column("Needs", justify="right")
        table.add_column("VRAM", justify="right")
        table.add_column("Notes", style="dim")
        for fit in fits:
            note = "; ".join(by_id[fit.model_id].notes) if fit.model_id in by_id else ""
            table.add_row(
                fit.model_id,
                f"{fit.params / 1e9:.1f}B",
                f"{fit.total_gb:.1f} GB",
                f"{fit.utilisation * 100:.0f}%",
                note or "; ".join(fit.notes),
            )
        console.print(table)
    else:
        console.print("[yellow]Nothing found fits this machine as-is.[/yellow]")

    if too_big:
        console.print()
        table = Table(title="Too large — but these would fit quantized")
        table.add_column("Model", style="yellow")
        table.add_column("Needs", justify="right")
        table.add_column("Options", style="dim")
        for fit in too_big[:5]:
            hint = next(
                (n for n in fit.notes if "quantization" in n), "requires a bigger GPU"
            )
            table.add_row(fit.model_id, f"{fit.total_gb:.1f} GB", hint)
        console.print(table)

    console.print(
        f"\n[dim]{len(fits)} fit / {len(too_big)} too large, from {len(found)} "
        f"candidates. Load one with: distllm model load <id>[/dim]"
    )


@model_app.command("load")
def model_load(
    model: str = typer.Argument(..., help="Model name or path"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
):
    """Load a model into the server."""
    from distllm.cli.models import _load_model
    if not _load_model(host, port, model, dtype):
        raise typer.Exit(code=1)


@model_app.command("unload")
def model_unload(
    model_id: str = typer.Argument(..., help="Model identifier"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Unload a model from the server."""
    from distllm.cli.models import _unload_model
    if not _unload_model(host, port, model_id):
        raise typer.Exit(code=1)


# --- cluster group ---
@cluster_app.command("status")
def cluster_status(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Show cluster status and node health (reads /v1/health)."""
    from distllm.cli.cluster import _cluster_status
    _cluster_status(host, port)


@cluster_app.command("scale")
def cluster_scale(
    nodes: int = typer.Argument(..., help="Target number of nodes"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    gpu_type: str | None = typer.Option(None, "--gpu-type", help="Filter by GPU type"),
):
    """Scale cluster to target node count."""
    from distllm.cli.cluster import _cluster_scale
    _cluster_scale(host, port, nodes, gpu_type)


@cluster_app.command("drain")
def cluster_drain(
    node_id: str = typer.Argument(..., help="Node ID to drain"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Drain a node (gracefully remove from service)."""
    from distllm.cli.cluster import _cluster_drain
    _cluster_drain(host, port, node_id)


@cluster_app.command("rebalance")
def cluster_rebalance(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    strategy: str = typer.Option("balanced", "--strategy", help="Rebalancing strategy"),
):
    """Rebalance load across cluster nodes."""
    from distllm.cli.cluster import _cluster_rebalance
    _cluster_rebalance(host, port, strategy)


@cluster_app.command("start")
def cluster_start(
    model: str = typer.Option(..., "--model", "-m", help="Model name or path"),
    port: int = typer.Option(50050, "--port", "-p", help="Coordinator gRPC port"),
    api_port: int = typer.Option(8000, "--api-port", help="REST API port"),
    local: bool = typer.Option(False, "--local", "-l", help="Run full model locally"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug logging"),
    qr: bool = typer.Option(False, "--qr", help="Display QR code for easy worker join"),
):
    """Start a coordinator node and begin accepting workers."""
    from distllm.cli.cluster import _cluster_start
    # qr is handled inside the launcher: it blocks until the cluster stops,
    # so displaying the code here would only run after shutdown.
    _cluster_start(model, port, api_port, local, dtype, debug, qr=qr)


@cluster_app.command("join")
def cluster_join(
    coordinator_host: str = typer.Option("localhost", "--coordinator", "-c", help="Coordinator hostname or IP (omit for auto-discovery)"),
    coordinator_port: int = typer.Option(50050, "--port", "-p", help="Coordinator gRPC port"),
    discover: bool = typer.Option(False, "--discover", "-d", help="Auto-discover coordinators on LAN via mDNS"),
    node_id: str = typer.Option(None, "--node-id", help="Unique node ID (auto-generated if omitted)"),
    model: str = typer.Option(None, "--model", "-m", help="Model name (auto-detected from coordinator if omitted)"),
    start_layer: int = typer.Option(None, "--start-layer", help="First layer to serve"),
    end_layer: int = typer.Option(None, "--end-layer", help="Last layer to serve"),
    total_layers: int = typer.Option(None, "--total-layers", help="Total model layers"),
    port: int = typer.Option(50051, "--listen-port", help="This node's gRPC port"),
    device: str = typer.Option("auto", "--device", help="Device (auto, cuda, cpu)"),
    cluster_key: str = typer.Option(None, "--cluster-key", help="[DEPRECATED] Use DISTLLM_CLUSTER_KEY env var instead. Shared cluster authentication key"),
    api_port: int = typer.Option(
        None, "--api-port",
        help="Coordinator REST API port for registration/model discovery "
             "(default: DISTLLM_API_PORT or 8000). Must match `cluster start --api-port`.",
    ),
):
    """Join an existing cluster as a worker node."""
    if cluster_key:
        console.print("[yellow]Warning:[/yellow] --cluster-key is deprecated. Set DISTLLM_CLUSTER_KEY env var instead.")
    # `--coordinator host:port` is the form every error message and docstring
    # advertises, so accept it as one value: leaving "50050" inside the host
    # built registration URLs like http://localhost:50050:8000/... , which
    # httpx rejects with "Invalid port: '50050:8000'". The split must happen
    # before discovery/defaults so an explicit port wins.
    if coordinator_host and ":" in coordinator_host:
        _host, _, _port = coordinator_host.rpartition(":")
        if _port.isdigit():
            coordinator_host = _host
            coordinator_port = int(_port)
    resolved_key = cluster_key or os.environ.get("DISTLLM_CLUSTER_KEY", "")
    if not resolved_key:
        key_path = os.path.expanduser("~/.distllm/cluster_key")
        if os.path.isfile(key_path):
            with open(key_path) as kf:
                resolved_key = kf.read().strip()
    from distllm.cli.cluster import _cluster_join
    _cluster_join(
        coordinator_host, coordinator_port, node_id,
        start_layer, end_layer, total_layers, port, device, resolved_key or None,
        discover=discover,
        model=model,
        api_port=api_port,
    )


@cluster_app.command("leave")
def cluster_leave(
    node_id: str = typer.Argument(..., help="Node ID to remove from cluster"),
    coordinator_host: str = typer.Option("localhost", "--coordinator", "-c", help="Coordinator hostname"),
    coordinator_port: int = typer.Option(8000, "--port", "-p", help="Coordinator REST API port (admin endpoints; default 8000)"),
):
    """Gracefully leave the cluster and shut down worker."""
    from distllm.cli.cluster import _cluster_leave
    _cluster_leave(node_id, coordinator_host, coordinator_port)


@cluster_app.command("list-nodes")
def cluster_list_nodes(
    coordinator_host: str = typer.Option("localhost", "--coordinator", "-c", help="Coordinator hostname"),
    coordinator_port: int = typer.Option(8000, "--port", "-p", help="Coordinator REST API port (admin endpoints; default 8000)"),
):
    """List registered worker nodes in the cluster (reads /admin/v1/nodes)."""
    from distllm.cli.cluster import _cluster_list_nodes
    _cluster_list_nodes(coordinator_host, coordinator_port)


# --- model adapters group ---
@model_adapters_app.command("list")
def adapters_list(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """List loaded adapters."""
    from distllm.cli.adapters import _list_adapters
    _list_adapters(host, port)


@model_adapters_app.command("load")
def adapters_load(
    adapter_id: str = typer.Argument(..., help="Adapter identifier"),
    source: str = typer.Argument(..., help="Adapter source path or URL"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    type: str = typer.Option("lora", "--type", help="Adapter type (lora, qlora)"),
):
    """Load an adapter (LoRA, etc.)."""
    from distllm.cli.adapters import _load_adapter
    _load_adapter(host, port, adapter_id, source, type)


@model_adapters_app.command("set")
def adapters_set(
    adapter_id: str = typer.Argument(..., help="Adapter identifier"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Set an adapter as the active adapter."""
    from distllm.cli.adapters import _set_adapter
    _set_adapter(host, port, adapter_id)


@model_adapters_app.command("unload")
def adapters_unload(
    adapter_id: str = typer.Argument(..., help="Adapter identifier"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Unload an adapter."""
    from distllm.cli.adapters import _unload_adapter
    _unload_adapter(host, port, adapter_id)


# --- system logs group ---
@system_logs_app.command("stream")
def logs_stream(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    lines: int = typer.Option(50, "--lines", "-n", help="Number of log lines"),
    level: str | None = typer.Option(None, "--level", "-l", help="Filter by log level"),
    component: str | None = typer.Option(None, "--component", "-c", help="Filter by component"),
    search: str | None = typer.Option(None, "--search", "-s", help="Search text in logs"),
    follow: bool = typer.Option(False, "--follow", "-f", help="Follow log output"),
):
    """Stream or fetch logs from the server."""
    from distllm.cli.logs import _stream_logs
    _stream_logs(host, port, follow, lines, level, component, search)


@model_app.command("compress")
def model_compress(
    model: str = typer.Option(..., "--model", "-m", help="Model name or HuggingFace path"),
    target: str = typer.Option("int4", "--target", "-t", help="Target precision: fp16, fp32 (dtype cast). int8/int4/int4-awq/int4-gptq are rejected — no quantization pipeline in this build"),
    output: str = typer.Option("./compressed", "--output", "-o", help="Output directory for the converted model"),
    tokenizer: str | None = typer.Option(None, "--tokenizer", help="Tokenizer name/path (defaults to model)"),
    prune_ratio: float = typer.Option(0.0, "--prune", "-p", help="Ignored — pruning is not available in this build"),
    calibration_samples: int = typer.Option(128, "--calibration-samples", help="Ignored — casting needs no calibration"),
    method: str = typer.Option("none", "--method", help="Quantization method (awq, gptq). Both are rejected — no quantization pipeline in this build"),
    local: bool = typer.Option(True, "--local", "-l", help="Run in local mode (no cluster)"),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Allow loading remote code from HuggingFace models (security risk)"),
):
    """Cast a model to fp16/fp32 and save it to disk.

    Quantized targets (int8, int4, int4-awq, int4-gptq) and AWQ/GPTQ methods
    exit non-zero before downloading anything: the compression pipeline does
    not exist in this build.
    """
    from distllm.cli.compress import run_compress
    run_compress(
        model_name=model,
        target=target,
        output_dir=output,
        tokenizer_name=tokenizer,
        prune_ratio=prune_ratio,
        calibration_samples=calibration_samples,
        method=method,
        local=local,
        console=console,
        trust_remote_code=trust_remote_code,
    )


# --- federated training group ---
# merge runs inside `train` (POST /v1/federated/rounds/merge); there is no
# separate `merge` subcommand, so advertising one sent users to a command
# that exits 2 "No such command 'merge'".
federate_app = typer.Typer(help="Federated fine-tuning: train, status")
model_app.add_typer(federate_app, name="federate")


@federate_app.command("train")
def federate_train(
    model: str = typer.Option(..., "--model", "-m", help="Base model name"),
    adapter: str = typer.Option(..., "--adapter", "-a", help="Adapter ID to fine-tune"),
    data: str = typer.Option(..., "--data", "-d", help="Path to local training data (JSONL)"),
    epochs: int = typer.Option(3, "--epochs", help="Training epochs per round"),
    lr: float = typer.Option(2e-4, "--lr", help="Learning rate"),
    rounds: int = typer.Option(1, "--rounds", help="Number of federated rounds"),
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Run federated fine-tuning: train LoRA locally, submit to coordinator for merging."""
    import httpx

    console.print("\n[bold blue]Federated Fine-Tuning[/bold blue]")
    console.print(f"Model: {model}")
    console.print(f"Adapter: {adapter}")
    console.print(f"Data: {data}")
    console.print(f"Epochs: {epochs}, LR: {lr}, Rounds: {rounds}")
    console.print()

    base_url = f"http://{host}:{port}"

    for round_num in range(1, rounds + 1):
        console.print(f"[bold]Round {round_num}/{rounds}[/bold]")

        # 1. Start local training
        console.print("  Training locally...")
        try:
            from distllm.models.adapter import AdapterManager
            from distllm.models.partitioner import ModelPartitioner

            # Load model and adapter
            partitioner = ModelPartitioner(model_name=model)
            partitioner.load_full_model()

            mgr = AdapterManager()
            mgr.set_base_model(partitioner.full_model, partitioner.tokenizer)
            mgr.load_adapter(adapter, adapter)

            # Train
            result = mgr.start_federated_training(
                adapter_id=adapter,
                local_data_path=data,
                epochs=epochs,
                learning_rate=lr,
            )

            if "error" in result:
                console.print(f"  [red]Training failed:[/red] {result['error']}")
                raise typer.Exit(1)

            console.print(f"  Loss: {result['avg_loss']:.4f}, Steps: {result['steps']}")

        except Exception as e:
            console.print(f"  [red]Error:[/red] {e}")
            raise typer.Exit(1)

        # 2. Persist the trained weights where we submit them
        # start_federated_training returns the weights in memory; the submit
        # call below references a path, so write it or the coordinator is told
        # to read a file that does not exist.
        import torch

        weights = result.get("weights") or {}
        import tempfile as _tempfile

        adapter_dir = os.path.join(_tempfile.gettempdir(), "distllm-federated")
        os.makedirs(adapter_dir, exist_ok=True)
        adapter_path = os.path.join(adapter_dir, f"{adapter}.pt")
        if weights:
            torch.save(weights, adapter_path)
            console.print(f"  Saved adapter: {adapter_path}")
        else:
            console.print("  [yellow]No adapter weights produced[/yellow]")

        # 3. Submit to coordinator for merging
        console.print("  Submitting to coordinator...")
        round_ok = False
        try:
            with httpx.Client(timeout=30.0, headers=_cli_auth_headers()) as client:
                resp = client.post(
                    f"{base_url}/v1/federated/rounds/submit",
                    json={
                        "node_id": f"cli-{adapter}",
                        "adapter_path": adapter_path,
                        "loss": result["avg_loss"],
                        "dataset_size": result["steps"],
                    },
                )
                if resp.status_code == 200:
                    console.print("  [green]Submitted successfully[/green]")
                    round_ok = True
                else:
                    console.print(
                        f"  [yellow]Submission returned {resp.status_code}: "
                        f"{resp.text[:120]}[/yellow]"
                    )
        except httpx.ConnectError:
            console.print("  [yellow]Coordinator not reachable[/yellow]")
        except httpx.HTTPStatusError as e:
            console.print(f"  [yellow]Submission failed: {e}[/yellow]")

        # 4. Trigger merge. A failure here must be reported — the previous
        # version swallowed it in a bare `pass` and then declared success.
        if round_ok:
            try:
                with httpx.Client(timeout=30.0, headers=_cli_auth_headers()) as client:
                    resp = client.post(f"{base_url}/v1/federated/rounds/merge")
                    if resp.status_code == 200:
                        data = resp.json()
                        console.print(f"  [green]Merged:[/green] {data.get('path', 'OK')}")
                    else:
                        console.print(
                            f"  [red]Merge failed ({resp.status_code}):[/red] "
                            f"{resp.text[:160]}"
                        )
                        round_ok = False
            except httpx.ConnectError:
                console.print("  [red]Merge failed:[/red] coordinator unreachable")
                round_ok = False
            except Exception as e:
                console.print(f"  [red]Merge failed:[/red] {e}")
                round_ok = False

        if not round_ok:
            succeeded_rounds = round_num - 1
            console.print(
                f"\n[red]Federated round {round_num} did not complete.[/red]"
            )
            if succeeded_rounds == 0:
                console.print(
                    "[red]No federated round completed — no adapter was merged.[/red]"
                )
                raise typer.Exit(1)
            console.print(
                f"[yellow]{succeeded_rounds}/{rounds} round(s) completed.[/yellow]"
            )
            raise typer.Exit(1)

    console.print(f"\n[green]Federated training complete[/green] ({rounds} round(s))")


@federate_app.command("status")
def federate_status(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Show federated training status."""
    import httpx

    try:
        with httpx.Client(timeout=10.0, headers=_cli_auth_headers()) as client:
            resp = client.get(f"http://{host}:{port}/v1/federated/stats")
            resp.raise_for_status()
            stats = resp.json()

            console.print("\n[bold]Federated Training Status[/bold]")
            console.print(f"  Total rounds: {stats.get('total_rounds', 0)}")
            console.print(f"  Registered nodes: {stats.get('registered_nodes', 0)}")
            console.print(f"  Active nodes: {stats.get('active_nodes', 0)}")
            console.print(f"  Total versions: {stats.get('total_versions', 0)}")
            console.print(f"  Strategy: {stats.get('merge_strategy', 'N/A')}")
            if stats.get('current_round'):
                console.print(f"  Current round: {stats['current_round']} ({stats.get('current_round_status', '')})")
            if stats.get('avg_loss_last_round') is not None:
                console.print(f"  Avg loss (last round): {stats['avg_loss_last_round']:.4f}")
    except httpx.ConnectError:
        console.print("[red]Could not connect to coordinator[/red]")
        # Unreachable is a failed read: a script must not read exit 0 as success.
        raise typer.Exit(1)


# --- benchmark group ---
@benchmark_app.command("run")
def benchmark_run(
    model: str = typer.Option(..., "--model", "-m", help="Model to benchmark"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    prompts: int = typer.Option(5, "--prompts", help="Number of test prompts"),
    max_tokens: int = typer.Option(50, "--max-tokens", help="Max tokens per prompt"),
    local: bool = typer.Option(False, "--local", help="Benchmark local mode"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON (for CI)"),
):
    """Run benchmarks against the API server."""
    if json_output:
        import json as _json
        import sys as _sys

        from distllm.cli.benchmark import run_benchmark_json_result

        # Result and success flag together: a dead server used to print
        # "No successful benchmarks" and exit 0, so a CI job recorded a
        # passing benchmark with zero data. Diagnostics go to stderr; the
        # JSON document is the only thing on stdout.
        data, ok = run_benchmark_json_result(
            model=model,
            host=host,
            port=port,
            num_prompts=prompts,
            max_tokens=max_tokens,
            local=local,
        )
        # write() rather than console.print(): Rich wraps long lines at the
        # terminal width, which turned the document into invalid JSON.
        _sys.stdout.write(_json.dumps(data, indent=2) + "\n")
        _sys.stdout.flush()
        if not ok:
            raise typer.Exit(2)
    else:
        # /v1/completions echoes whatever model id it is given, so a typo
        # used to produce a full results table attributed to a model that
        # exists nowhere. Check the server's registry first; the
        # "distributed-llm" alias and an empty model are accepted by the
        # API without appearing in the list.
        import httpx

        available: list[str] = []
        try:
            models_resp = httpx.get(
                f"http://{host}:{port}/v1/models",
                timeout=5.0,
                headers=_cli_auth_headers(),
            )
            models_resp.raise_for_status()
            payload = models_resp.json()
            if isinstance(payload, dict):
                available = [
                    m.get("id", "")
                    for m in payload.get("data", [])
                    if isinstance(m, dict)
                ]
        except Exception:
            # Unreachable or unauthorised server: let the benchmark itself
            # surface that failure (it exits nonzero when no request works).
            available = []
        if available and model and model != "distributed-llm" and model not in available:
            console.print(
                f"[red]Model '{model}' not found.[/red] Available: {available}"
            )
            raise typer.Exit(1)

        from distllm.cli.benchmark import run_benchmark
        run_benchmark(
            model=model,
            host=host,
            port=port,
            num_prompts=prompts,
            max_tokens=max_tokens,
            local=local,
            console=console,
        )


@benchmark_app.command("compare")
def benchmark_compare(
    model: str = typer.Option(..., "--model", "-m", help="Model to benchmark"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    prompts: int = typer.Option(5, "--prompts", help="Number of test prompts"),
    max_tokens: int = typer.Option(50, "--max-tokens", help="Max tokens per prompt"),
    baseline: str | None = typer.Option(None, "--baseline", "-b", help="Path to baseline JSON file"),
    save_baseline: bool = typer.Option(False, "--save-baseline", help="Save current results as baseline"),
):
    """Compare current benchmark against a saved baseline."""
    from distllm.cli.benchmark import run_benchmark_compare
    run_benchmark_compare(
        model=model,
        host=host,
        port=port,
        num_prompts=prompts,
        max_tokens=max_tokens,
        baseline_path=baseline,
        save_baseline=save_baseline,
        console=console,
    )


# ── Top-level registrations ────────────────────────────────────────────────

from distllm.cli.bench_live import register as _register_bench_live
from distllm.cli.cli_doctor import main as _cli_doctor_main
from distllm.cli.pool import register as _register_pool
from distllm.cli.status import register as _register_status

_register_bench_live(benchmark_app)
_register_pool(app)
_register_status(app)


@app.command("cli-doctor")
def cli_doctor_command(
    fix: bool = typer.Option(False, "--fix", help="Auto-install missing packages and clean caches"),
    json_output: bool = typer.Option(False, "--json", help="Output machine-parseable JSON"),
) -> None:
    """Local environment health check (Python, PyTorch, CUDA, ports, disk).

    Companion to "distllm system doctor" (full system diagnostics: CUDA,
    GPU capabilities, network latency, model fit). This checks the local
    environment in which the CLI runs.

    Use --fix to auto-install missing optional packages and clean
    the HuggingFace cache when disk is tight.
    """
    argv: list[str] = []
    if fix:
        argv.append("--fix")
    if json_output:
        argv.append("--json")
    sys.exit(_cli_doctor_main(argv))


# ── eval ─────────────────────────────────────────────────────────────────
@benchmark_app.command("eval")
def benchmark_eval(
    model: str = typer.Argument(..., help="Model identifier to evaluate"),
    benchmarks: str = typer.Option(
        "mmlu,gsm8k",
        "--benchmarks",
        "-b",
        help="Comma-separated benchmarks: mmlu, gsm8k, humaneval, mt_bench, arena",
    ),
    coordinator_url: str = typer.Option(
        "",
        "--url",
        "-u",
        help="Coordinator API URL (default: http://localhost:8000)",
    ),
    max_tokens: int = typer.Option(256, "--max-tokens", "-t", help="Max generation tokens"),
    temperature: float = typer.Option(0.0, "--temperature", help="Sampling temperature"),
    num_samples: int = typer.Option(20, "--samples", "-n", help="Samples per benchmark"),
    model_b: str = typer.Option("", "--model-b", help="Second model for arena comparison"),
    coordinator_url_b: str = typer.Option("", "--url-b", help="URL for model B"),
    output_json: str = typer.Option("", "--json", "-j", help="Output JSON file path"),
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    api_key: str = typer.Option("", "--api-key", help="API key"),
):
    """Run evaluation benchmarks (MMLU, GSM8K, HumanEval, MT-Bench, Arena).

    Examples:

        distllm benchmark eval my-model
        distllm benchmark eval my-model --benchmarks mmlu,gsm8k,humaneval
        distllm benchmark eval my-model --benchmarks arena --model-b other-model
    """
    from distllm.cli.eval import eval_run as _eval_run
    _eval_run(
        model=model,
        benchmarks=benchmarks,
        coordinator_url=coordinator_url,
        max_tokens=max_tokens,
        temperature=temperature,
        num_samples=num_samples,
        model_b=model_b,
        coordinator_url_b=coordinator_url_b,
        output_json=output_json,
        host=host,
        port=port,
        api_key=api_key,
    )


@app.command()
def chat(
    model: str = typer.Option("distributed-llm", "--model", "-m", help="Model identifier"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens to generate"),
    temperature: float = typer.Option(0.7, "--temperature", help="Sampling temperature"),
    stream: bool = typer.Option(False, "--stream", "-s", help="Use token-by-token streaming with Rich Live display"),
):
    """Interactive chat with the model via the API."""
    if stream:
        from distllm.cli.chat_stream import run_chat_stream
        run_chat_stream(
            model=model,
            host=host,
            port=port,
            max_tokens=max_tokens,
            temperature=temperature,
            console=console,
        )
    else:
        from distllm.cli.chat import run_chat
        run_chat(
            model=model,
            host=host,
            port=port,
            max_tokens=max_tokens,
            temperature=temperature,
            console=console,
        )


@app.command("devices")
def devices_command(
    json_output: bool = typer.Option(False, "--json", "-j", help="Output as JSON instead of tables"),
):
    """Discover local node hardware topology: GPUs, CPUs, memory, network, PCIe/NVLink.

    Useful before joining a cluster to confirm the worker can see its GPUs,
    NUMA layout, and link topology. Works on Linux and Windows hosts; the
    network section requires psutil if installed (falls back to
    hostname-only otherwise).
    """
    from distllm.cli.devices import print_devices, run_devices

    result = run_devices()
    if json_output:
        import json as _json

        console.print(_json.dumps(result, indent=2))
        return
    print_devices(result, console)


cache_app = typer.Typer(help="Inspect and manage the local KV cache")


@cache_app.command("inspect")
def cache_inspect(
    token_hash: str = typer.Argument(..., help="Prefix-hash (token hash) to look up"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    json_output: bool = typer.Option(False, "--json", "-j", help="Output as JSON instead of tables"),
):
    """Look up a token_hash in the running server's KV cache and report its metadata.

    Queries GET /v1/cache/inspect/{token_hash} on the server at
    --host/--port, falling back to in-process caches (coordinator /
    registered managers) when the server has no such entry or is not running.

    Returns model_id, layer_index, sequence_id, block_count,
    and last_access_ts.  Useful for diagnosing cache hit rates or
    verifying that a specific prompt-prefix is being cached.
    """
    from distllm.cli.cache import print_cache_inspect, run_cache_inspect

    entry = run_cache_inspect(token_hash, host=host, port=port)
    if json_output:
        import json as _json

        result = {"token_hash": token_hash, "entry": entry}
        console.print(_json.dumps(result, indent=2))
        return
    print_cache_inspect(token_hash, entry, console)


app.add_typer(cache_app, name="cache")


@app.command("chat-stream")
def chat_stream_command(
    model: str = typer.Option("distributed-llm", "--model", "-m", help="Model identifier"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    max_tokens: int = typer.Option(256, "--max-tokens", help="Max tokens to generate"),
    temperature: float = typer.Option(0.7, "--temperature", help="Sampling temperature"),
):
    """Streaming interactive chat with token-by-token Rich Live display.

    Supports multi-line input (Enter=newline, Meta+Enter=submit),
    persistent history (~/.distllm/chat_history), and slash commands
    (/help for details).
    """
    from distllm.cli.chat_stream import run_chat_stream
    run_chat_stream(
        model=model,
        host=host,
        port=port,
        max_tokens=max_tokens,
        temperature=temperature,
        console=console,
    )


@system_app.command("coordinator")
def system_coordinator(
    model: str = typer.Option(..., "--model", "-m", help="Model name"),
    port: int = typer.Option(50050, "--port", help="Coordinator port"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
    local: bool = typer.Option(False, "--local", "-l", help="Run full model locally"),
    chat_mode: bool = typer.Option(False, "--chat", help="Interactive chat mode (requires --local)"),
    trust_remote_code: bool = typer.Option(False, "--trust-remote-code", help="Trust remote code"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug mode"),
):
    """Start the coordinator facade for distributed inference."""
    from loguru import logger

    from distllm.cli.coordinator_serve import serve_coordinator
    from distllm.core.coordinator import Coordinator
    from distllm.core.debug import set_debug_mode

    if debug:
        set_debug_mode(True)
        logger.info("Debug mode enabled: tensor shape logging active")

    c = Coordinator(
        model_name=model,
        port=port,
        dtype=dtype,
        trust_remote_code=trust_remote_code or None,
    )

    if local:
        c.load_local_model()
        if chat_mode:
            print(f"Model loaded: {model}")
            while True:
                prompt = input("\nPrompt (or 'quit' to exit): ")
                if prompt.lower() in ('quit', 'exit'):
                    break
                result = c.generate(prompt, max_new_tokens=128)
                print(f"\nResult: {result}")
        else:
            raise typer.Exit(serve_coordinator(c))
    else:
        raise typer.Exit(serve_coordinator(c))


@system_app.command("api")
def system_api(
    model: str = typer.Option(..., "--model", "-m", help="Model name"),
    host: str = typer.Option("127.0.0.1", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
    local: bool = typer.Option(False, "--local", "-l", help="Load model locally"),
    debug: bool = typer.Option(False, "--debug", help="Enable debug mode"),
    no_auth: bool = typer.Option(False, "--no-auth", help="Disable API key authentication (development only)"),
):
    """Start the OpenAI-compatible REST API server."""
    import os

    import uvicorn
    from loguru import logger

    from distllm.api.server import app, create_coordinator
    from distllm.core.debug import set_debug_mode

    if debug:
        set_debug_mode(True)
        logger.info("Debug mode enabled: tensor shape logging active")

    if no_auth:
        # SECURITY: --no-auth is intentionally not functional.
        # Authentication is always required.  The env var is no longer
        # checked by AuthMiddleware.  Keeping the flag with this warning
        # prevents confusion for users who expect it to work.
        logger.warning(
            "SECURITY: --no-auth is deprecated and has no effect. "
            "Authentication is always required. Use a valid API key."
        )

    create_coordinator(model_name=model, dtype=dtype, local=local)
    logger.info(f"Starting API server on {host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


@app.command()
def dashboard(
    host: str = typer.Option("127.0.0.1", "--host", help="Dashboard host (ignored — dashboard is embedded in API server)"),
    port: int = typer.Option(8500, "--port", "-p", help="Dashboard port (ignored — dashboard is embedded in API server)"),
    api_url: str | None = typer.Option(None, "--api-url", help="DistLLM API server URL"),
):
    """Open the dashboard in the default browser.

    The standalone dashboard was removed in v0.4.0.  The dashboard is now
    embedded in the API server at /dashboard (default port 8000).
    Use "distllm system api --port <port>" to run the API server.
    """
    import webbrowser

    from loguru import logger
    base_url = api_url or "http://localhost:8000"
    dashboard_url = f"{base_url.rstrip('/')}/dashboard"
    logger.info(f"Dashboard is embedded in the API server. Opening {dashboard_url}")
    webbrowser.open(dashboard_url)


@cluster_app.command("deploy")
def cluster_deploy(
    model: str = typer.Argument(..., help="Model name or HuggingFace path"),
    nodes: int = typer.Option(2, "--nodes", "-n", help="Number of nodes"),
    dtype: str = typer.Option("float16", "--dtype", help="Data type"),
    quantization: str = typer.Option("none", "--quantization", help="Quantization method"),
    gpu_type: str | None = typer.Option(None, "--gpu-type", help="Target GPU type"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show plan without deploying"),
    wait: bool = typer.Option(True, "--wait/--no-wait", help="Wait for deployment to complete"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Deploy a model to the distributed cluster."""
    from distllm.cli.deploy import run_deploy
    run_deploy(model, nodes, dtype, quantization, gpu_type, dry_run, wait, host, port, console)


@system_app.command("slo-report")
def system_slo_report(
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
):
    """Display SLO compliance report (latency, throughput, error rates)."""
    import httpx
    from rich.table import Table
    try:
        resp = httpx.get(f"http://{host}:{port}/api/cluster/reputation", timeout=5, headers=_cli_auth_headers())
        resp.raise_for_status()
        data = resp.json()
        table = Table(title="Cluster SLO Report")
        table.add_column("Metric")
        table.add_column("Value")
        if isinstance(data, dict):
            for key, val in list(data.items())[:15]:
                table.add_row(key.replace("_", " ").title(), str(val))
        console = Console()
        console.print(table)
    except Exception as e:
        # A dead port or 401 rendered the error as a table row and still
        # exited 0, so scripts read a failed report as success. Print the
        # failure and exit nonzero instead of inventing a report.
        console = Console()
        console.print(f"[red]Failed to fetch SLO data: {e}[/red]")
        raise typer.Exit(1)


@benchmark_app.command("profile")
def benchmark_profile(
    model: str = typer.Argument(..., help="Model name"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    prompt_len: int = typer.Option(128, "--prompt-len", help="Prompt length in tokens"),
    gen_len: int = typer.Option(64, "--gen-len", help="Generated tokens"),
    num_iterations: int = typer.Option(10, "--iterations", "-n", help="Number of iterations"),
    output: str | None = typer.Option(None, "--output", "-o", help="Save to JSON file"),
):
    """Profile model inference (latency, throughput, memory)."""
    from distllm.cli.profile import run_profile
    run_profile(model, host, port, prompt_len, gen_len, num_iterations, output, console)


@system_app.command("cost-avoid")
def system_cost_avoid(
    model: str = typer.Option("meta-llama/Llama-3.1-70B", "--model", "-m", help="Model name"),
    requests_per_day: int = typer.Option(10000, "--requests-per-day", "-r", help="Daily request volume"),
    gpu_type: str = typer.Option("RTX 4090", "--gpu-type", help="Your GPU type"),
    cloud_api: str = typer.Option("llama-3.1-70b-deepinfra", "--cloud-api", help="Cloud API for comparison"),
):
    """Calculate monthly savings from self-hosted inference."""
    from distllm.cli.cost_avoid import calculate_cost_avoidance
    result = calculate_cost_avoidance(
        model_name=model, requests_per_day=requests_per_day,
        gpu_type=gpu_type, cloud_api=cloud_api,
    )
    from rich.console import Console
    from rich.table import Table
    console = Console()
    table = Table(title="Cost Avoidance Analysis", show_header=False)
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("Model", result["model"])
    table.add_row("Monthly API Cost", f"${result['monthly_api_cost']:,.2f}")
    table.add_row("Monthly Self-Hosted", f"${result['monthly_self_hosted_cost']:,.2f}")
    table.add_row("Monthly Savings", f"${result['monthly_savings']:,.2f} ({result['savings_percent']}%)")
    console.print(table)


@system_app.command("doctor")
def system_doctor(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed output"),
    gpu: bool = typer.Option(False, "--gpu", help="GPU checks only"),
    network: bool = typer.Option(False, "--network", help="Network checks only"),
    model: str | None = typer.Option(None, "--model", help="Check model compatibility"),
    nodes: list[str] | None = typer.Option(None, "--nodes", help="Node hosts for network latency check"),
    json_out: bool = typer.Option(False, "--json", help="Output machine-parseable JSON"),
    terse: bool = typer.Option(False, "--terse", help="Condensed one-line-per-check output"),
):
    """Run system diagnostics (CUDA, ports, config, disk)."""
    from distllm.cli.doctor import main as doctor_main

    # Declare the options on the Typer command and forward them as a structured
    # argv. Re-parsing sys.argv meant Typer rejected every doctor option before
    # this wrapper ever ran (`system doctor --json` -> "No such option"), and
    # global flags placed before the command poisoned the pass-through.
    doctor_argv: list[str] = []
    if verbose:
        doctor_argv.append("--verbose")
    if gpu:
        doctor_argv.append("--gpu")
    if network:
        doctor_argv.append("--network")
    if model:
        doctor_argv.extend(["--model", model])
    if nodes:
        doctor_argv.append("--nodes")
        doctor_argv.extend(nodes)
    if json_out:
        doctor_argv.append("--json")
    if terse:
        doctor_argv.append("--terse")
    doctor_main(doctor_argv)


# --- Draft-as-a-Service (DaaS) group ---
daas_app = typer.Typer(help="Draft-as-a-Service: deploy and manage draft model endpoints")
app.add_typer(daas_app, name="daas")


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
draft_app = typer.Typer(help="Manage draft model fleet: fleet-status, migration-status")
app.add_typer(draft_app, name="draft")


@draft_app.command("fleet-status")
def draft_fleet_status(
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="Coordinator API port"),
):
    """Show status of the heterogeneous draft model fleet."""
    import httpx

    try:
        with httpx.Client(timeout=5.0, headers=_cli_auth_headers()) as client:
            resp = client.get(f"http://{host}:{port}/v1/speculative/fleet")
            resp.raise_for_status()
            data = resp.json()

            console.print("\n[bold]Draft Model Fleet[/bold]")
            console.print(f"  Total endpoints: {data.get('total_endpoints', 0)}")
            console.print(f"  Healthy: {data.get('healthy_endpoints', 0)}")
            console.print(f"  Total calls: {data.get('total_calls', 0)}")
            console.print(f"  Avg latency: {data.get('avg_latency_ms', 0):.1f}ms")
            console.print(f"  Error rate: {data.get('error_rate', 0):.1%}")

            endpoints = data.get("endpoints", [])
            if endpoints:
                table = Table(title="Draft Endpoints")
                table.add_column("Model")
                table.add_column("Hardware")
                table.add_column("Cost/hr")
                table.add_column("Latency")
                table.add_column("Calls")
                table.add_column("Healthy")
                for ep in endpoints:
                    table.add_row(
                        ep.get("model", "N/A"),
                        ep.get("hardware", "N/A"),
                        f"${ep.get('cost_per_hour', 0):.2f}",
                        f"{ep.get('avg_latency_ms', 0):.1f}ms",
                        str(ep.get("calls", 0)),
                        "✓" if ep.get("healthy") else "✗",
                    )
                console.print(table)
    except httpx.ConnectError:
        console.print(f"[red]Could not connect to coordinator at {host}:{port}[/red]")
        raise typer.Exit(1)
    except httpx.HTTPStatusError as e:
        # The route may be absent on a coordinator older than this CLI, or
        # the key may lack inference-admin. Report which, not a raw traceback.
        if e.response.status_code == 404:
            console.print(
                "[yellow]This coordinator does not expose the draft fleet "
                "API (upgrade the coordinator).[/yellow]"
            )
        elif e.response.status_code in (401, 403):
            console.print(
                "[yellow]Not authorized to read the draft fleet "
                "(needs an inference-admin key).[/yellow]"
            )
        else:
            console.print(f"[red]Draft fleet status failed: HTTP {e.response.status_code}[/red]")
        # Nothing was read: a script must not see exit 0 for a 404/401.
        raise typer.Exit(1)


@draft_app.command("migration-status")
def draft_migration_status(
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="Coordinator API port"),
):
    """Show auto-migration status (CPU↔GPU draft model placement)."""
    import httpx

    try:
        with httpx.Client(timeout=5.0, headers=_cli_auth_headers()) as client:
            resp = client.get(f"http://{host}:{port}/v1/speculative/migration")
            resp.raise_for_status()
            data = resp.json()

            console.print("\n[bold]Draft Migration Status[/bold]")
            console.print(f"  Enabled: {data.get('enabled', False)}")
            console.print(f"  Active: {data.get('active_endpoint', 'N/A')} ({data.get('active_hardware', 'N/A')})")
            console.print(f"  CPU endpoints: {data.get('cpu_endpoints', 0)}")
            console.print(f"  GPU endpoints: {data.get('gpu_endpoints', 0)}")
            console.print(f"  Total migrations: {data.get('total_migrations', 0)}")
            config = data.get("config", {})
            if config:
                console.print(f"  GPU high threshold: {config.get('gpu_high_threshold', 80)}%")
                console.print(f"  GPU low threshold: {config.get('gpu_low_threshold', 40)}%")
    except httpx.ConnectError:
        console.print(f"[red]Could not connect to coordinator at {host}:{port}[/red]")
        raise typer.Exit(1)
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            console.print(
                "[yellow]This coordinator does not expose the draft migration "
                "API (upgrade the coordinator).[/yellow]"
            )
        elif e.response.status_code in (401, 403):
            console.print(
                "[yellow]Not authorized to read draft migration status "
                "(needs an inference-admin key).[/yellow]"
            )
        else:
            console.print(f"[red]Draft migration status failed: HTTP {e.response.status_code}[/red]")
        # Nothing was read: a script must not see exit 0 for a 404/401.
        raise typer.Exit(1)


@app.command()
def tutorial():
    """Interactive guided setup for first-time users."""
    from distllm.cli.tutorial import main as tutorial_main
    tutorial_main()


@app.command()
def onboard(
    config_path: str = typer.Option(
        "",
        "--config", "-c",
        help="Path to write generated config YAML (default: ~/.distllm/config.yaml)",
    ),
):
    """Interactive first-run wizard — detect hardware, choose a model, generate config."""
    from distllm.cli.onboard import run_onboard
    run_onboard(config_path=config_path or None, console=console)


@cluster_app.command("autopsy")
def cluster_autopsy(
    host: str = typer.Option("localhost", "--host", help="Coordinator host"),
    port: int = typer.Option(8000, "--port", "-p", help="Coordinator API port"),
    since: str = typer.Option("60m", "--since", help="Look back this far for logs (e.g. 30m, 1h, 2d)"),
    output: str = typer.Option("", "--output", "-o", help="Output zip path"),
    quick: bool = typer.Option(False, "--quick", help="Skip slow collection steps"),
    nodes: list[str] | None = typer.Option(None, "--nodes", help="Specific node hosts to collect from"),
):
    """Collect diagnostic data into a report after a failure."""
    from distllm.cli.autopsy import _parse_duration, collect_autopsy

    # --since accepts duration strings (1h/30m/2d) as the module documents;
    # it used to be a bare int, so the advertised `--since 1h` failed to parse.
    # --quick and --nodes were implemented in collect_autopsy but never surfaced.
    try:
        since_minutes = _parse_duration(since)
    except (ValueError, AttributeError):
        console.print(
            f"[red]Invalid --since value:[/red] {since!r} "
            "(use an integer of minutes, or 30m / 1h / 2d)"
        )
        raise typer.Exit(2)

    collect_autopsy(
        coordinator_host=host,
        coordinator_port=port,
        since_minutes=since_minutes,
        output_path=output,
        quick=quick,
        nodes=nodes,
    )


@system_app.command("observe")
def system_observe(
    coordinator_url: str = typer.Option("http://localhost:8000", "--coordinator", help="Coordinator API URL"),
    metrics_port: int = typer.Option(9090, "--metrics-port", help="Prometheus metrics port"),
    dashboard_port: int = typer.Option(3000, "--dashboard-port", help="Grafana dashboard port"),
    loki_url: str = typer.Option("http://localhost:3100", "--loki-url", help="Loki URL"),
    prometheus_url: str = typer.Option("http://localhost:9090", "--prometheus-url", help="Prometheus URL"),
    metrics_only: bool = typer.Option(False, "--metrics-only", help="Only expose metrics endpoint"),
):
    """Launch the DistLLM observability stack (metrics, dashboards, logs).

    Starts a Prometheus-compatible metrics endpoint and generates Grafana
    dashboard provisioning for distributed inference monitoring.

    Examples:

        distllm system observe                          # Full stack
        distllm system observe --metrics-only           # Just metrics
        distllm system observe --dashboard-port 3000    # Custom port
    """
    from distllm.cli.observe import run_observe
    raise typer.Exit(run_observe(
        coordinator_url=coordinator_url,
        metrics_port=metrics_port,
        dashboard_port=dashboard_port,
        loki_url=loki_url,
        prometheus_url=prometheus_url,
        metrics_only=metrics_only,
        console=console,
    ))


# ── Tune command group ──────────────────────────────────────────────────

tune_app = typer.Typer(help="Auto-tuning: quantization, batch sizing, cache sizing")
app.add_typer(tune_app, name="tune")


@tune_app.command("quantize")
def tune_quantize(
    model: str = typer.Option(..., "--model", "-m", help="Model name or path"),
    nodes: int = typer.Option(1, "--nodes", "-n", help="Number of nodes"),
    max_quality_loss: float = typer.Option(0.05, "--max-quality-loss", "-q", help="Max acceptable quality loss (0.0-1.0)"),
    prefer_speed: bool = typer.Option(False, "--prefer-speed", "-s", help="Prefer faster methods over smaller models"),
    require_calibration: bool = typer.Option(False, "--no-calibration", help="Only use methods that don't need calibration data"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output file path (JSON)"),
    benchmark: bool = typer.Option(False, "--benchmark", "-b", help="Run live hardware benchmarks instead of using static profiles"),
    json_output: bool = typer.Option(False, "--json", help="Output as JSON instead of human-readable text"),
):
    """Run Adaptive Precision Optimizer to select optimal quantization per device."""
    from distllm.cli.tune import run_tune_quantize
    run_tune_quantize(
        model=model,
        nodes=nodes,
        max_quality_loss=max_quality_loss,
        prefer_speed=prefer_speed,
        require_calibration=require_calibration,
        output=output,
        benchmark=benchmark,
        json_output=json_output,
        console=console,
    )


@tune_app.command("batch")
def tune_batch(
    model: str = typer.Option(..., "--model", "-m", help="Model name or path"),
    gpu_count: int = typer.Option(1, "--gpus", "-g", help="Number of GPUs"),
    target_latency_ms: float = typer.Option(500, "--latency", "-l", help="Target latency in ms"),
    host: str = typer.Option("localhost", "--host", help="API server host"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port"),
    max_batch: int = typer.Option(64, "--max-batch", help="Max batch size to probe"),
    max_tokens: int = typer.Option(8192, "--max-tokens", help="Max tokens budget per batch"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output file path (JSON)"),
):
    """Profile different batch sizes and recommend optimal batch configuration."""
    # /v1/completions echoes whatever model id it is given, so a typo used to
    # yield a success table attributed to a model that exists nowhere. Check
    # the server's registry first, like benchmark run: the "distributed-llm"
    # alias and an empty model are accepted by the API without being listed.
    import httpx

    available: list[str] = []
    try:
        models_resp = httpx.get(
            f"http://{host}:{port}/v1/models",
            timeout=5.0,
            headers=_cli_auth_headers(),
        )
        models_resp.raise_for_status()
        payload = models_resp.json()
        if isinstance(payload, dict):
            available = [
                m.get("id", "")
                for m in payload.get("data", [])
                if isinstance(m, dict)
            ]
    except Exception:
        # Unreachable or unauthorised server: let run_tune_batch surface
        # that failure (it exits nonzero when every probe fails).
        available = []
    # A local model directory / config.json path is a documented --model form
    # (it never appears in the server's registry), so only reject plain ids.
    is_local_path = os.path.isdir(model) or os.path.isfile(model)
    if (
        available
        and model
        and not is_local_path
        and model != "distributed-llm"
        and model not in available
    ):
        console.print(f"[red]Model '{model}' not found.[/red] Available: {available}")
        raise typer.Exit(1)

    from distllm.cli.tune import run_tune_batch
    run_tune_batch(
        model=model,
        gpu_count=gpu_count,
        target_latency_ms=target_latency_ms,
        host=host,
        port=port,
        max_batch=max_batch,
        max_tokens=max_tokens,
        output=output,
        console=console,
    )


@tune_app.command("cache")
def tune_cache(
    model: str = typer.Option(..., "--model", "-m", help="Model name or path"),
    gpu_memory_gb: float = typer.Option(24.0, "--gpu-memory", "-g", help="GPU memory in GB"),
    concurrency: int = typer.Option(10, "--concurrency", "-c", help="Expected concurrent requests"),
    output: str | None = typer.Option(None, "--output", "-o", help="Output file path (JSON)"),
):
    """Calculate optimal KV cache sizing for expected concurrency."""
    from distllm.cli.tune import run_tune_cache
    run_tune_cache(
        model=model,
        gpu_memory_gb=gpu_memory_gb,
        concurrency=concurrency,
        output=output,
        console=console,
    )


@app.command()
def audit(
    json_output: bool = typer.Option(False, "--json", help="Output as JSON (for CI)"),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero on any WARN or FAIL"),
):
    """Run a compliance / security posture check.

    Reports pass/fail for each of nine checks (TLS, auth, rate limit,
    CORS, CSRF, API key store, quota, DHT, pipeline TLS).  Designed to
    be wired into CI to catch misconfigured production deployments.

    Examples:

        distllm audit             # human-readable table
        distllm audit --json      # JSON output for CI
        distllm audit --strict    # exit non-zero on any WARN
    """
    from distllm.cli.audit import main as audit_main
    argv: list[str] = []
    if json_output:
        argv.append("--json")
    if strict:
        argv.append("--strict")
    raise typer.Exit(audit_main(argv))


if __name__ == "__main__":
    # Route through the same wrapper the console script uses, so running
    # `python -m distllm.cli.main` behaves identically to `distllm`.
    main()
