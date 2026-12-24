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
    from distllm.cli.http_client import auth_headers, make_console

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

from distllm.cli.daas import register as _register_daas
_register_daas(app)

from distllm.cli.draft import register as _register_draft
_register_draft(app)

from distllm.cli.http_client import make_console

console = make_console()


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
        # The consoles were built at import time, before this callback ran, so
        # setting the env var alone could not suppress anything — which is why
        # --quiet used to be a documented no-op. Apply it to the live consoles
        # now. Rich's `quiet` suppresses console.print; errors raised via
        # typer.Exit and printed by _friendly_error still appear.
        import sys as _sys

        for _mod in list(_sys.modules.values()):
            _c = getattr(_mod, "console", None)
            if _c is not None and hasattr(_c, "quiet"):
                try:
                    _c.quiet = True
                except Exception:
                    pass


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
    console.print("[dim]Run again with --verbose for the full traceback.[/dim]")


def _warn_on_version_mismatch() -> None:
    """Warn when the installed distribution does not match this source tree.

    Compares importlib.metadata against ``distllm._SOURCE_VERSION`` (the
    literal pyproject copy), not ``distllm.__version__`` — __version__ is
    itself read from the same metadata call, so the two could never differ
    when both reads succeeded and the warning could never fire.
    """
    try:
        from importlib.metadata import version as _pkg_version

        from distllm import _SOURCE_VERSION as source_version

        installed_version = _pkg_version("distributed-llm")
    except Exception:
        # Source checkouts and unusual environments may have no usable metadata.
        # A diagnostic guard must never prevent the CLI from starting.
        return
    if installed_version == source_version:
        return
    sys.stderr.write(
        "distllm: WARNING: this entry point resolves to a different installed version.\n"
        f'  importlib.metadata.version("distributed-llm") = {installed_version}\n'
        f"  this source tree = {source_version}\n"
        "You may be running a stale or shadowing CLI. Use distllm.cli.main:main,\n"
        "or reinstall this source tree with `pip install -e .`.\n"
    )


def main() -> None:
    """Entry point for the distllm CLI.

    Wraps ``app()`` so an unexpected exception prints a short message instead of
    a traceback. Ctrl-C exits quietly.
    """
    _warn_on_version_mismatch()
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

from distllm.cli.federate import register as _register_federate
_register_federate(model_app)

from distllm.cli.model_ops import register_model_ops as _register_model_ops, register_tokenize as _register_tokenize
_register_model_ops(model_app)
_register_tokenize(app)

config_app = typer.Typer(help="Configuration, setup, webhooks, quotas, backups", no_args_is_help=True)
security_app = typer.Typer(help="TLS certificates and cryptographic keys", no_args_is_help=True)
system_app = typer.Typer(help="Daemons, diagnostics, logs, notifications, cost analysis", no_args_is_help=True)
router_app = typer.Typer(
    help="Model router: rules, test, stats, capabilities"
)

# Must run after the group objects exist: it attaches router/batch/files/
# embeddings/rerank/api-key/scheduler/node-lifecycle commands to them.
from distllm.cli.api_extras import register as _register_api_extras
_register_api_extras(app, cluster_app, security_app, system_app, router_app)

from distllm.cli.trust import register as _register_trust
_register_trust(app)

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

from distllm.cli.eval import register as _register_eval
_register_eval(benchmark_app)
config_app.add_typer(webhook_app, name="webhook")
config_app.add_typer(quota_app, name="quota")
config_app.add_typer(backup_app, name="backup")
config_app.add_typer(profile_app, name="profile")
security_app.add_typer(cert_app, name="cert")
system_app.add_typer(system_logs_app, name="logs")
system_app.add_typer(notify_app, name="notify")

from distllm.cli.defrag import register as _register_defrag
_register_defrag(system_app)

from distllm.cli.schedule_viz import register as _register_schedule_viz
_register_schedule_viz(system_app)
from distllm.cli.system_ops import register as _register_system_ops
_register_system_ops(system_app)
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
        console = make_console()
        console.print(table)
    except Exception as e:
        # A dead port or 401 rendered the error as a table row and still
        # exited 0, so scripts read a failed report as success. Print the
        # failure and exit nonzero instead of inventing a report.
        console = make_console()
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
    console = make_console()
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


# --- Draft-as-a-Service (DaaS) group ---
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
