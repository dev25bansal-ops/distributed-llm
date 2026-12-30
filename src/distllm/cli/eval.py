"""CLI command for running model evaluation benchmarks.

Imported by :mod:`distllm.cli.main` which registers the ``eval`` sub-command
on the ``benchmark`` group.
"""

from __future__ import annotations

import ipaddress
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import typer
from rich.console import Console
from rich.table import Table

from distllm.cli.client import DistLLMClient
from distllm.cli.http_client import (
    make_console,
    registered_model_ids_from_payload,
    require_registered_model,
)
from distllm.core.evaluation.validation import reports_completed

console = make_console()


def _load_samples(path: str) -> list[dict[str, str]]:
    source = Path(path)
    if source.stat().st_size > 16 * 1024 * 1024:
        raise ValueError("Workload file exceeds 16 MiB")
    samples = []
    for line_number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) - {"question", "answer", "category"}:
            raise ValueError(f"Line {line_number}: expected question, answer and optional category")
        row.setdefault("category", "general")
        for key, limit in (("question", 16000), ("answer", 16000), ("category", 128)):
            value = row.get(key)
            if not isinstance(value, str) or not value.strip() or len(value) > limit:
                raise ValueError(f"Line {line_number}: {key} must contain 1 to {limit} characters")
        samples.append(row)
        if len(samples) > 500:
            raise ValueError("Custom workloads support at most 500 samples")
    if not samples:
        raise ValueError("Workload contains no samples")
    return samples


def _url_targets_local_network(url: str) -> bool:
    """True when *url* points at loopback or a private/link-local network.

    Mirrors the coordinator's server-side SSRF classification
    (``distllm.api.routes.eval._is_safe_coordinator_url``) so the CLI can
    recognise URLs that belong to the operator's own machine or LAN.  Plain
    hostnames return False: they are not statically classifiable and the
    server-side guard is the authority for them.
    """
    if not url:
        return False
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        return False
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    )


def _registered_model_ids(client: DistLLMClient) -> list[str] | None:
    """Return the model IDs the target server advertises, or None.

    ``None`` means the registry could not be read (unreachable server,
    non-JSON body, unexpected shape); callers then skip the existence
    check and let the evaluation request itself surface the failure.
    """
    try:
        response = client.get("/v1/models", timeout=10.0)
    except Exception:
        return None
    return registered_model_ids_from_payload(response)


def eval_run(
    model: str = typer.Argument(..., help="Model identifier to evaluate"),
    benchmarks: str = typer.Option(
        "",
        "--benchmarks",
        "-b",
        help="Comma-separated: custom, mmlu, gsm8k. Default: custom with --samples-file, otherwise mmlu,gsm8k. Legacy humaneval/mt_bench/arena return unavailable.",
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
    coordinator_url_b: str = typer.Option(
        "",
        "--url-b",
        help="URL for model B (defaults to --url)",
    ),
    output_json: str = typer.Option("", "--json", "-j", help="Output JSON file path"),
    samples_file: str = typer.Option(
        "",
        "--samples-file",
        help="UTF-8 JSONL workload with question, answer and optional category; all rows run",
    ),
    workload_name: str = typer.Option(
        "customer-workload", "--workload-name", help="Name recorded in custom workload evidence"
    ),
    min_score: float | None = typer.Option(
        None,
        "--min-score",
        min=0.0,
        max=1.0,
        help="Fail if any completed report's mean score is below this threshold",
    ),
    host: str = typer.Option("localhost", "--host", help="Coordinator host (legacy)"),
    port: int = typer.Option(8000, "--port", "-p", help="API server port (legacy)"),
    api_key: str = typer.Option("", "--api-key", help="API key for authentication"),
) -> None:
    """Run evaluation benchmarks against a model.

    Supports custom expected-answer workloads and pinned MMLU/GSM8K subsets.
    HumanEval, MT-Bench and Arena return explicit unavailable reports.

    Examples::

        # Run MMLU and GSM8K (default)
        distllm benchmark eval my-model

        # Run a customer workload and require every answer to match
        distllm benchmark eval my-model --samples-file workload.jsonl --min-score 1

        # Output as JSON
        distllm benchmark eval my-model --benchmarks mmlu --json results.json
    """
    # Resolve coordinator URL
    if not coordinator_url:
        coordinator_url = f"http://{host}:{port}"

    api_key_resolved = api_key or ""

    # Parse benchmark list
    benchmarks = benchmarks or ("custom" if samples_file else "mmlu,gsm8k")
    benchmark_list = [b.strip() for b in benchmarks.split(",") if b.strip()]
    valid = {"custom", "mmlu", "gsm8k", "humaneval", "mt_bench", "arena"}
    if not benchmark_list or len(benchmark_list) != len(set(benchmark_list)):
        console.print("[red]Choose at least one benchmark without duplicate names.[/red]")
        raise typer.Exit(1)
    for b in benchmark_list:
        if b not in valid:
            console.print(f"[red]Unknown benchmark: {b}[/red]")
            console.print(f"[yellow]Valid: {', '.join(sorted(valid))}[/yellow]")
            raise typer.Exit(1)
    if ("custom" in benchmark_list) != bool(samples_file):
        console.print(
            "[red]Custom evaluation requires --samples-file; that file requires the custom benchmark.[/red]"
        )
        raise typer.Exit(1)
    try:
        samples = _load_samples(samples_file) if samples_file else None
    except (OSError, ValueError) as exc:
        console.print(f"[red]Invalid workload: {exc}[/red]", markup=False)
        raise typer.Exit(1) from exc

    console.print("\n[bold blue]DistLLM Evaluation Harness[/bold blue]\n")
    console.print(f"Model:         {model}")
    console.print(f"Benchmarks:    {', '.join(benchmark_list)}")
    console.print(f"Coordinator:   {coordinator_url}")
    console.print(f"Samples:       {len(samples) if samples else num_samples}")
    console.print(f"Max tokens:    {max_tokens}")
    console.print(f"Temperature:   {temperature}")
    if "arena" in benchmark_list and model_b:
        console.print(f"Model B:       {model_b}")
    if _url_targets_local_network(coordinator_url):
        console.print(
            "[dim]Note: local coordinator URL — the server will evaluate "
            "using its own coordinator instance.[/dim]"
        )
    console.print()

    # --url selects the API handling the evaluation. That server already owns
    # the coordinator; asking it to fetch itself loses request authentication.
    server_fetch_url = ""
    server_fetch_url_b = (
        coordinator_url_b
        if coordinator_url_b and not _url_targets_local_network(coordinator_url_b)
        else ""
    )
    payload = {
        "model_id": model,
        "benchmarks": benchmark_list,
        "coordinator_url": server_fetch_url,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "num_samples": num_samples,
        "model_b": model_b,
        "coordinator_url_b": server_fetch_url_b,
    }
    if samples is not None:
        payload["samples"] = samples
        payload["workload_name"] = workload_name

    client = DistLLMClient(base_url=coordinator_url, api_key=api_key_resolved)
    try:

        # A nonexistent model used to produce a full, "successful" result
        # table: the API evaluates its own loaded model and stamps whatever
        # model_id it is handed onto the report. Verify the requested model
        # against the server's registry first, exactly like ``benchmark run``
        # does; only when the registry is readable and non-empty. The
        # "distributed-llm" alias and an empty model are accepted by the API
        # without appearing in the list.
        available = _registered_model_ids(client)
        if not require_registered_model(available, model):
            console.print(f"[red]Model '{model}' not found.[/red] Available: {available}")
            raise typer.Exit(1)

        response = client.post("/v1/eval/run", json=payload, timeout=600.0)
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Error connecting to coordinator: {exc}[/red]")
        raise typer.Exit(1)
    finally:
        client.close()

    if min_score is not None:
        candidate_reports = response.get("reports", {})
        response["quality_gate"] = {
            "minimum_score": min_score,
            "passed": reports_completed(candidate_reports, benchmark_list)
            and all(
                isinstance(report, dict)
                and report.get("status") == "completed"
                and isinstance(report.get("metrics", {}).get("mean_score"), (int, float))
                and report["metrics"]["mean_score"] >= min_score
                for report in candidate_reports.values()
            ),
        }

    # Write JSON even when execution or the requested quality gate fails.
    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(response, indent=2, default=str), encoding="utf-8")
        console.print(f"\n[green]Results written to: {output_path}[/green]")

    reports = response.get("reports", {})
    complete = reports_completed(reports, benchmark_list)
    if not response.get("success") or not complete:
        error = response.get("error") or "Missing, failed or invalid evaluation reports"
        console.print(f"Evaluation failed: {error}", markup=False)
        for name, report in reports.items() if isinstance(reports, dict) else []:
            reason = (
                report.get("config", {}).get("failure_reason") if isinstance(report, dict) else None
            )
            if reason:
                console.print(f"{name}: {reason}", markup=False)
        raise typer.Exit(1)

    for benchmark_name, report in reports.items():
        metrics = report.get("metrics", {})
        config = report.get("config", {})

        table = Table(
            title=f"{benchmark_name.upper()} Results — {report.get('report_id', '')[:8]}",
        )
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        if benchmark_name == "arena":
            table.add_row("Win Rate", f"{metrics.get('win_rate', 0):.1%}")
            table.add_row("Tie Rate", f"{metrics.get('tie_rate', 0):.1%}")
            table.add_row("Loss Rate", f"{metrics.get('loss_rate', 0):.1%}")
        elif benchmark_name == "mt_bench":
            table.add_row("Mean Score", f"{metrics.get('mean_score', 0):.4f}")
        else:
            accuracy = metrics.get("accuracy", 0)
            table.add_row("Accuracy", f"{accuracy:.2%}")

        table.add_row("Samples", str(metrics.get("total_samples", 0)))
        table.add_row("Errors", str(metrics.get("error_samples", 0)))
        table.add_row("Avg Latency", f"{metrics.get('avg_latency_ms', 0):.1f} ms")
        table.add_row("Duration", f"{metrics.get('duration_s', 0):.1f}s")
        table.add_row("Data source", str(config.get("dataset_source", "unreported")))
        table.add_row("Scoring", str(config.get("scoring_method", "unreported")))
        if config.get("dataset_sha256"):
            table.add_row("Workload SHA-256", config["dataset_sha256"])
        if config.get("dataset_revision"):
            table.add_row("Dataset revision", config["dataset_revision"])

        # Per-category breakdown
        for key, value in sorted(metrics.items()):
            if key.endswith("_accuracy") and key != "accuracy":
                cat = key.replace("_accuracy", "")
                table.add_row(f"  {cat} accuracy", f"{value:.2%}")

        console.print()
        console.print(table)
        if config.get("scope"):
            console.print(str(config["scope"]), markup=False)

    console.print()
    if min_score is not None and not response["quality_gate"]["passed"]:
        console.print(f"[red]Quality gate failed: minimum mean score {min_score:.4f}.[/red]")
        raise typer.Exit(1)
    console.print("[green]Evaluation complete.[/green]")


def register(benchmark_app: typer.Typer) -> None:
    """Register the eval command on the benchmark group."""
    benchmark_app.command("eval")(eval_run)
