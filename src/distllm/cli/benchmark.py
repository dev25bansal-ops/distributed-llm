"""Benchmark command for DistLLM CLI."""

import json
import os
import time
from pathlib import Path

import httpx
import typer
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from distllm.cli.http_client import client_for, registered_model_ids_from_payload, require_registered_model

TEST_PROMPTS = [
    "Once upon a time in a distant galaxy,",
    "The quick brown fox jumps over",
    "In the beginning, there was",
    "Artificial intelligence is transforming",
    "Distributed computing allows us to",
    "Machine learning models can be",
    "The future of technology depends on",
    "Cloud computing has revolutionized how we",
    "Neural networks are designed to",
    "Natural language processing enables computers to",
]

DEFAULT_BASELINE_PATH = Path.home() / ".distllm" / "benchmarks" / "baseline.json"


def _stderr_console() -> Console:
    """A console that writes to stderr.

    Used on the ``--json`` path: a CI pipeline parses stdout with
    ``json.load``, so the spinner and every diagnostic must go somewhere
    else. This is the same stream Rich uses for its own progress output
    when stdout is a pipe.
    """
    return Console(stderr=True)


def _run_benchmarks(
    model: str,
    host: str,
    port: int,
    num_prompts: int,
    max_tokens: int,
    console: Console,
    progress_console: Console | None = None,
) -> list:
    """Run benchmark and return results list.

    Args:
        console: Destination for diagnostics (failed requests, errors).
        progress_console: Destination for the progress spinner. Defaults to
            *console*; the ``--json`` path passes a stderr console so stdout
            carries nothing but the JSON document.
    """
    base_url = f"http://{host}:{port}"
    results = []

    if progress_console is None:
        progress_console = console

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TimeElapsedColumn(),
        console=progress_console,
    ) as progress:
        task = progress.add_task("Running benchmarks...", total=num_prompts)

        try:
            with client_for(host, port, timeout=120.0) as client:
                # The completions endpoint echoes any model id it is given, so
                # a typo otherwise produced a full "successful" benchmark
                # against whatever model is loaded. Use the shared registry
                # precheck when /v1/models is readable; fall through to the
                # real requests when it is not.
                try:
                    registry_resp = client.get("/v1/models", timeout=10.0)
                    available = (
                        registered_model_ids_from_payload(registry_resp.json())
                        if registry_resp.status_code == 200
                        else None
                    )
                except Exception:
                    available = None
                if not require_registered_model(available, model):
                    console.print(
                        f"[red]Model '{model}' not found.[/red] Available: {available}"
                    )
                    return []
                for i in range(num_prompts):
                    prompt = TEST_PROMPTS[i % len(TEST_PROMPTS)]

                    start_time = time.time()
                    response = client.post(
                        "/v1/completions",
                        json={
                            "model": model,
                            "prompt": prompt,
                            "max_tokens": max_tokens,
                            "temperature": 0.7,
                        },
                    )
                    elapsed = time.time() - start_time

                    if response.status_code == 200:
                        data = response.json()
                        generated_text = data["choices"][0]["text"]
                        token_count = data.get("usage", {}).get("completion_tokens")
                        if token_count is None:
                            token_count = len(generated_text.split())

                        results.append({
                            "prompt": prompt,
                            "elapsed": elapsed,
                            "tokens": token_count,
                            "tokens_per_sec": token_count / elapsed if elapsed > 0 else 0,
                        })
                    else:
                        # A multi-line Rich diagnostic would corrupt the
                        # human-readable table (and the surrounding markup),
                        # so keep the reason on one line.
                        console.print(
                            f"[red]Request {i+1} failed:[/red] "
                            f"HTTP {response.status_code}"
                        )

                    progress.advance(task)

        except httpx.ConnectError:
            console.print(f"[red]Error:[/red] Could not connect to {base_url}")
            return []
        except Exception as e:
            # CQ-08: failure is surfaced via console output; not propagated.
            console.print(f"[red]Error:[/red] {e}")
            return []

    return results


def _print_results(results: list, console: Console, label: str = "Results"):
    """Print benchmark results as a table."""
    if not results:
        console.print("[yellow]No successful benchmarks[/yellow]")
        return

    avg_time = sum(r["elapsed"] for r in results) / len(results)
    avg_tokens = sum(r["tokens"] for r in results) / len(results)
    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results)

    console.print(f"\n[bold green]{label}[/bold green]\n")

    table = Table(title=f"Performance Summary ({len(results)} runs)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Avg Latency", f"{avg_time:.2f}s")
    table.add_row("Avg Tokens", f"{avg_tokens:.1f}")
    table.add_row("Avg Throughput", f"{avg_tps:.2f} tokens/sec")

    console.print(table)
    return avg_time, avg_tokens, avg_tps


def run_benchmark(
    model: str,
    host: str,
    port: int,
    num_prompts: int,
    max_tokens: int,
    local: bool,
    console: Console,
):
    """Run benchmarks against the API server."""
    console.print("\n[bold blue]DistLLM Benchmark[/bold blue]\n")
    console.print(f"Model: {model}")
    console.print(f"Prompts: {num_prompts}")
    console.print(f"Max tokens: {max_tokens}\n")

    results = _run_benchmarks(model, host, port, num_prompts, max_tokens, console)
    _print_results(results, console, "Benchmark Results")
    if not results:
        # Zero successful requests is a failed benchmark, not a pass. The
        # --json path already exits nonzero here (a dead server or a rejected
        # key used to look like a green CI run); the human-readable path must
        # not report success on the same failure.
        raise typer.Exit(2)
    return results


def run_benchmark_json(
    model: str,
    host: str,
    port: int,
    num_prompts: int,
    max_tokens: int,
    local: bool,
) -> str:
    """Run benchmarks and return JSON output (for CI).

    Everything the run prints (spinner, per-request failures, connection
    errors) goes to stderr: stdout carries exactly one JSON document, so a
    CI step can pipe it straight into ``json.load``. When no request
    succeeded the document is ``{"ok": false, "error": ..., "results": []}``
    and :func:`run_benchmark_json_result` reports the failure so the caller
    can exit nonzero.
    """
    data, _ = run_benchmark_json_result(
        model=model,
        host=host,
        port=port,
        num_prompts=num_prompts,
        max_tokens=max_tokens,
        local=local,
    )
    return json.dumps(data, indent=2)


def run_benchmark_json_result(
    model: str,
    host: str,
    port: int,
    num_prompts: int,
    max_tokens: int,
    local: bool,
) -> tuple[dict, bool]:
    """Run benchmarks and return ``(document, succeeded)``.

    ``succeeded`` is False when zero requests completed, which the CLI
    maps to a nonzero exit so a dead server cannot look like a pass.
    """
    stderr_console = _stderr_console()
    results = _run_benchmarks(
        model, host, port, num_prompts, max_tokens,
        stderr_console, progress_console=stderr_console,
    )
    if not results:
        return {
            "ok": False,
            "error": (
                f"No successful benchmark requests: every request to "
                f"http://{host}:{port} failed (server unreachable or "
                f"rejecting requests)"
            ),
            "results": [],
        }, False
    avg_time = sum(r["elapsed"] for r in results) / len(results)
    avg_tokens = sum(r["tokens"] for r in results) / len(results)
    avg_tps = sum(r["tokens_per_sec"] for r in results) / len(results)
    return {
        "ok": True,
        "model": model,
        "prompts": num_prompts,
        "max_tokens": max_tokens,
        "num_runs": len(results),
        "avg_latency_seconds": round(avg_time, 3),
        "avg_tokens": round(avg_tokens, 1),
        "avg_throughput_tps": round(avg_tps, 2),
        "results": results,
    }, True


def run_benchmark_compare(
    model: str,
    host: str,
    port: int,
    num_prompts: int,
    max_tokens: int,
    baseline_path: str | None,
    save_baseline: bool,
    console: Console,
):
    """Run benchmark and compare against saved baseline."""
    console.print("\n[bold blue]DistLLM Benchmark Compare[/bold blue]\n")
    console.print(f"Model: {model}")
    console.print(f"Prompts: {num_prompts}")
    console.print(f"Max tokens: {max_tokens}\n")

    # Run current benchmark
    results = _run_benchmarks(model, host, port, num_prompts, max_tokens, console)
    if not results:
        # No measurement means no comparison and no baseline: exit nonzero
        # so a dead server or a rejected key cannot look like a pass.
        raise typer.Exit(2)

    cur_avg_time, cur_avg_tokens, cur_avg_tps = _print_results(results, console, "Current Results")

    # Load or save baseline
    baseline_file = Path(baseline_path) if baseline_path else DEFAULT_BASELINE_PATH

    if save_baseline:
        baseline_file.parent.mkdir(parents=True, exist_ok=True)
        baseline_data = {
            "model": model,
            "num_prompts": num_prompts,
            "max_tokens": max_tokens,
            "avg_latency": cur_avg_time,
            "avg_tokens": cur_avg_tokens,
            "avg_throughput": cur_avg_tps,
            "timestamp": time.time(),
        }
        baseline_file.write_text(json.dumps(baseline_data, indent=2))
        console.print(f"\n[green]Baseline saved to:[/green] {baseline_file}")
        return

    if not baseline_file.exists():
        console.print(f"[yellow]No baseline found at {baseline_file}[/yellow]")
        console.print("Run with --save-baseline to create one first.")
        # The command's entire purpose is the comparison; without a baseline
        # nothing was compared, so this is a failure, not a success.
        raise typer.Exit(2)

    try:
        baseline = json.loads(baseline_file.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        # The local baseline file is what failed to parse. Letting the
        # exception escape made the CLI's generic handler blame "a server
        # response"; name the real culprit instead.
        console.print(f"[red]Could not read baseline {baseline_file}:[/red] {exc}")
        console.print("Fix or delete the file, then rerun (or use --save-baseline).")
        raise typer.Exit(1) from exc
    bl_avg_time = baseline.get("avg_latency", 0)
    bl_avg_tokens = baseline.get("avg_tokens", 0)
    bl_avg_tps = baseline.get("avg_throughput", 0)

    # Comparison table
    console.print(f"\n[bold]Comparison[/bold]  (baseline from {time.strftime('%Y-%m-%d', time.localtime(baseline.get('timestamp', 0)))})\n")

    table = Table(title="Baseline vs Current")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline", style="dim")
    table.add_column("Current", style="green")
    table.add_column("Delta", style="yellow")

    latency_delta = cur_avg_time - bl_avg_time
    latency_sign = "+" if latency_delta > 0 else ""
    table.add_row("Avg Latency", f"{bl_avg_time:.2f}s", f"{cur_avg_time:.2f}s", f"{latency_sign}{latency_delta:.2f}s")

    tokens_delta = cur_avg_tokens - bl_avg_tokens
    tokens_sign = "+" if tokens_delta > 0 else ""
    table.add_row("Avg Tokens", f"{bl_avg_tokens:.1f}", f"{cur_avg_tokens:.1f}", f"{tokens_sign}{tokens_delta:.1f}")

    tps_delta = cur_avg_tps - bl_avg_tps
    tps_sign = "+" if tps_delta > 0 else ""
    tps_pct = (tps_delta / bl_avg_tps * 100) if bl_avg_tps > 0 else 0
    table.add_row("Avg Throughput", f"{bl_avg_tps:.2f} tok/s", f"{cur_avg_tps:.2f} tok/s", f"{tps_sign}{tps_delta:.2f} tok/s ({tps_pct:+.1f}%)")

    console.print(table)
