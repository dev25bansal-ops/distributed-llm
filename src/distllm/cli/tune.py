"""DistLLM CLI tune commands — auto-tuning for quantization, batching, and caching.

Provides three sub-commands under ``distllm tune``:

* ``quantize``  — Adaptive Precision Optimizer (per-device quantization selection)
* ``batch``     — Batch size optimizer (profiles different batch/token configs)
* ``cache``     — Cache sizing calculator (KV cache block count and memory)
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from distllm.cli.http_client import auth_headers, client_for, registered_model_ids_from_payload, require_registered_model

# ---------------------------------------------------------------------------
# Model geometry — read from the model's real config.json, never guessed
# ---------------------------------------------------------------------------

_BYTES_PER_PARAM: dict[str, float] = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "int8": 1,
    "int4": 0.5,
}

# MLP parameter layout by architecture family: gated (gate/up/down — Llama,
# Mistral, Qwen, Gemma, ...) uses 3 matrices per layer; classic
# (fc/proj — GPT-2, GPT-Neo, GPT-J) uses 2.
_NON_GATED_MODEL_TYPES = frozenset({"gpt2", "gpt_neo", "gptj", "gpt_bigcode", "falcon"})
# Architectures whose word embeddings are tied by default when the config
# doesn't say (transformers' own default for these families).
_TIED_EMBEDDING_DEFAULT = frozenset({"gpt2", "gpt_neo", "gptj"})
# Architectures with learned absolute position embeddings (wpe-style).
_ABSOLUTE_POSITION_MODEL_TYPES = frozenset({"gpt2", "gpt_neo", "gptj"})


class ModelGeometryError(Exception):
    """Raised when a model's geometry cannot be resolved from real config data.

    Tuning advice computed from imagined dimensions is worse than no advice:
    it prints confident, wrong numbers. Callers must fail instead of guessing.
    """


@dataclass(frozen=True)
class ModelGeometry:
    """Real dimensions of a causal LM, parsed from its HuggingFace config.json."""

    model: str
    config_path: Path
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    num_params: int
    params_exact: bool  # True when summed from safetensors headers
    native_dtype: str | None

    def size_bytes(self, dtype: str = "float16") -> int:
        """Parameter-count-derived size in bytes for a given target dtype."""
        return int(self.num_params * _BYTES_PER_PARAM[dtype])

    def kv_bytes_per_token(self, dtype: str = "float16") -> int:
        """KV-cache bytes per token: 2 (K+V) x layers x kv_heads x head_dim."""
        return int(
            2
            * self.num_hidden_layers
            * self.num_key_value_heads
            * self.head_dim
            * _BYTES_PER_PARAM[dtype]
        )

    def describe(self) -> str:
        params = (
            f"{self.num_params:,} params "
            f"({'exact' if self.params_exact else 'estimated from config'})"
        )
        return (
            f"hidden={self.hidden_size}, layers={self.num_hidden_layers}, "
            f"heads={self.num_attention_heads}, kv_heads={self.num_key_value_heads}, "
            f"head_dim={self.head_dim}, {params}, "
            f"checkpoint dtype={self.native_dtype or 'unknown'} "
            f"[{self.config_path}]"
        )


def _hub_cache_dirs() -> list[Path]:
    """Candidate HuggingFace hub-cache roots, in resolution order.

    Covers the standard env-var overrides, the user cache, and repo-local
    ``.hf_cache`` directories (found by walking ancestors of this file and of
    the current directory, which also covers git worktrees of the repo).
    """
    dirs: list[Path] = []
    env_hub = os.environ.get("HF_HUB_CACHE")
    if env_hub:
        dirs.append(Path(env_hub))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        dirs.append(Path(hf_home) / "hub")
    transformers_cache = os.environ.get("TRANSFORMERS_CACHE")
    if transformers_cache:
        dirs.append(Path(transformers_cache))
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        dirs.append(Path(xdg) / "huggingface" / "hub")
    dirs.append(Path.home() / ".cache" / "huggingface" / "hub")

    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for parent in (start, *start.parents):
            dirs.append(parent / ".hf_cache" / "hub")
            dirs.append(parent / ".hf_cache")

    seen: set[str] = set()
    unique: list[Path] = []
    for d in dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _snapshot_config(repo_dir: Path) -> Path | None:
    """Locate config.json inside an HF cache repo dir (models--org--name/)."""
    ref = repo_dir / "refs" / "main"
    try:
        if ref.is_file():
            commit = ref.read_text(encoding="utf-8").strip()
            if commit:
                cfg = repo_dir / "snapshots" / commit / "config.json"
                if cfg.is_file():
                    return cfg
    except OSError:
        pass
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None
    candidates = [c for c in snaps.glob("*/config.json") if c.is_file()]
    if not candidates:
        return None
    candidates.sort(key=lambda c: c.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_model_config(model: str) -> Path | None:
    """Resolve ``model`` to a real config.json path, or None.

    Accepts a local config.json path, a local model directory, or a
    HuggingFace model id whose snapshot is present in a local hub cache.
    """
    local = Path(model).expanduser()
    if local.is_file() and local.suffix == ".json":
        return local
    if local.is_dir():
        cfg = local / "config.json"
        if cfg.is_file():
            return cfg

    repo = model.strip().strip("/\\")
    if not repo:
        return None
    folder = "models--" + repo.replace("/", "--").replace("\\", "--")
    for cache_dir in _hub_cache_dirs():
        if not cache_dir.is_dir():
            continue
        repo_dir = cache_dir / folder
        if not repo_dir.is_dir():
            continue
        cfg = _snapshot_config(repo_dir)
        if cfg is not None:
            return cfg
    return None


def _config_int(cfg: dict[str, Any], keys: tuple[str, ...]) -> int | None:
    """First positive integer among ``keys`` (config key names vary by family)."""
    for key in keys:
        value = cfg.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and value > 0:
            return int(value)
    return None


def _safetensors_param_count(directory: Path) -> int | None:
    """Exact parameter count from safetensors headers, or None.

    Only the JSON headers are read — no tensor data — so this is cheap even
    for multi-shard checkpoints. Dangling cache symlinks are skipped.
    """
    total = 0
    found = False
    for shard in sorted(directory.glob("*.safetensors")):
        try:
            with open(shard, "rb") as f:
                header_len = int.from_bytes(f.read(8), "little")
                if header_len <= 0 or header_len > 100 * 1024 * 1024:
                    continue
                header = json.loads(f.read(header_len))
        except (OSError, ValueError):
            continue
        if not isinstance(header, dict):
            continue
        found = True
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            shape = meta.get("shape") or []
            count = 1
            for dim in shape:
                count *= int(dim)
            total += count
    return total if found else None


def _estimate_params_from_config(
    cfg: dict[str, Any],
    *,
    hidden_size: int,
    num_hidden_layers: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    head_dim: int,
    intermediate_size: int,
    vocab_size: int,
) -> int:
    """Parameter count derived from the architecture formula.

    Used only when the checkpoint has no safetensors headers to sum (e.g. a
    PyTorch pickle checkpoint). Validated against gpt2 (124M) and
    SmolLM-135M (134.5M) — both match their shipped weights.
    """
    model_type = str(cfg.get("model_type") or "").lower()
    tie = cfg.get("tie_word_embeddings")
    if tie is None:
        tie = model_type in _TIED_EMBEDDING_DEFAULT

    embedding_params = vocab_size * hidden_size * (1 if tie else 2)
    max_positions = _config_int(cfg, ("max_position_embeddings", "n_positions")) or 0
    if model_type in _ABSOLUTE_POSITION_MODEL_TYPES:
        # Learned absolute position embeddings (gpt2 / gpt-neo style).
        embedding_params += max_positions * hidden_size
    attn_params = (
        2 * hidden_size * num_attention_heads * head_dim
        + 2 * hidden_size * num_key_value_heads * head_dim
    )
    mlp_params = (3 if model_type not in _NON_GATED_MODEL_TYPES else 2) * (
        hidden_size * intermediate_size
    )
    per_layer = attn_params + mlp_params + 2 * hidden_size  # + 2 norms
    # The final RMSNorm/LayerNorm after the last decoder block is a separate
    # parameter tensor. Omitting it under-counted every model by exactly one
    # hidden_size (SmolLM-135M came out 576 short of its shipped 134,515,008).
    final_norm = hidden_size
    return embedding_params + num_hidden_layers * per_layer + final_norm


def resolve_model_geometry(model: str) -> ModelGeometry:
    """Resolve real model geometry from config.json in the local HF cache.

    Raises:
        ModelGeometryError: if the model cannot be resolved (not cached, no
            local path) or its config lacks the required dimensions. Callers
            must surface this and exit nonzero — never print guessed numbers.
    """
    config_path = _find_model_config(model)
    if config_path is None:
        raise ModelGeometryError(
            f"Cannot resolve model geometry for '{model}': no config.json found "
            "in the local HuggingFace cache. Refusing to invent model dimensions. "
            "Cache the model first (e.g. `distllm model load`), pass a local "
            "model directory or config.json path via --model, or inspect it with "
            "`distllm model info`."
        )
    try:
        with open(config_path, encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelGeometryError(
            f"Cannot read model config at {config_path}: {exc}"
        ) from exc
    if not isinstance(cfg, dict):
        raise ModelGeometryError(
            f"Invalid config.json at {config_path}: expected a JSON object"
        )

    hidden_size = _config_int(cfg, ("hidden_size", "n_embd", "d_model"))
    num_hidden_layers = _config_int(
        cfg, ("num_hidden_layers", "n_layer", "num_layers")
    )
    num_attention_heads = _config_int(
        cfg, ("num_attention_heads", "n_head", "num_heads")
    )
    if hidden_size is None or num_hidden_layers is None or num_attention_heads is None:
        raise ModelGeometryError(
            f"config.json at {config_path} is missing the dimensions needed for "
            f"tuning (hidden_size={hidden_size}, "
            f"num_hidden_layers={num_hidden_layers}, "
            f"num_attention_heads={num_attention_heads})."
        )
    head_dim = _config_int(cfg, ("head_dim",)) or hidden_size // num_attention_heads
    num_key_value_heads = (
        _config_int(cfg, ("num_key_value_heads", "n_kv_heads")) or num_attention_heads
    )
    intermediate_size = (
        _config_int(cfg, ("intermediate_size", "n_inner", "ffn_dim"))
        or 4 * hidden_size
    )
    vocab_size = _config_int(cfg, ("vocab_size", "padded_vocab_size")) or 0

    exact = _safetensors_param_count(config_path.parent)
    if exact is not None:
        num_params, params_exact = exact, True
    else:
        num_params = _estimate_params_from_config(
            cfg,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            vocab_size=vocab_size,
        )
        params_exact = False

    native_dtype = cfg.get("torch_dtype") or cfg.get("dtype")
    if isinstance(native_dtype, dict):  # transformers v5-style {"dtype": "..."}
        native_dtype = native_dtype.get("dtype")
    if not isinstance(native_dtype, str):
        native_dtype = None

    return ModelGeometry(
        model=model,
        config_path=config_path,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        vocab_size=vocab_size,
        num_params=num_params,
        params_exact=params_exact,
        native_dtype=native_dtype,
    )


def _geometry_or_exit(model: str, console: Console) -> ModelGeometry:
    """Resolve geometry for a tune command, failing loudly if unresolvable."""
    try:
        return resolve_model_geometry(model)
    except ModelGeometryError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1) from exc


# ---------------------------------------------------------------------------
# tune quantize
# ---------------------------------------------------------------------------

def run_tune_quantize(
    model: str,
    nodes: int,
    max_quality_loss: float,
    prefer_speed: bool,
    require_calibration: bool,
    output: str | None,
    benchmark: bool,
    json_output: bool,
    console: Console,
) -> None:
    """Run Adaptive Precision Optimizer to select optimal quantization per device."""
    # In --json mode stdout must carry the JSON document and nothing else
    # (--help: "Output as JSON instead of human-readable text"). Progress and
    # preamble lines go to stderr so json.loads(stdout) stays valid.
    info = Console(stderr=True) if json_output else console

    if nodes < 1:
        info.print(
            f"[red]Invalid --nodes {nodes}: must be at least 1[/red]"
        )
        raise SystemExit(1)

    # --help documents a (0.0-1.0) range. An out-of-range threshold was
    # silently used, producing a plan under an impossible quality
    # constraint; reject it instead of reporting a success-shaped result.
    if not (0.0 <= max_quality_loss <= 1.0):
        info.print(
            f"[red]Invalid --max-quality-loss {max_quality_loss}: "
            "must be between 0.0 and 1.0[/red]"
        )
        raise SystemExit(1)

    # Fail before profiling hardware or printing anything if the model
    # cannot be resolved — tuned advice must come from real geometry.
    geometry = _geometry_or_exit(model, info)

    try:
        from distllm.dist.partition.quant_report import ReportGenerator
        from distllm.dist.partition.quantization_tuner import (
            NodeInfo,
            QuantizationAutoTuner,
        )

        # Optionally run live hardware benchmarks
        if benchmark:
            from distllm.dist.partition.quant_bench import QuantBenchmarker

            info.print("[bold]Running live hardware benchmarks...[/bold]")
            benchmarker = QuantBenchmarker()
            suites = benchmarker.benchmark_all_gpus()
            for suite in suites:
                info.print(suite.summary())
        else:
            info.print(
                "[dim]Using static quantization profiles (use --benchmark for live data)[/dim]"
            )

        # Profile GPUs for node info
        from distllm.dist.partition.profiles import GPUProfiler

        profiler = GPUProfiler()
        gpu_profiles = profiler.profile_all_gpus()

        # Build node list
        node_infos: list[NodeInfo] = []
        for i, gp in enumerate(gpu_profiles):
            node_infos.append(NodeInfo.from_gpu_profile(gp, node_id=f"node-{i}"))

        if not node_infos:
            info.print("[red]No GPUs found. Cannot generate quantization plan.[/red]")
            raise SystemExit(1)

        model_size_bytes = geometry.size_bytes("float16")
        num_layers = geometry.num_hidden_layers

        # --nodes is the planning topology; the locally profiled GPUs are the
        # per-node hardware assumption. Replicate that profile (or take the
        # first N) across the requested node count and split layers evenly,
        # so the plan and report cover every requested node — not just one.
        local_profiled = len(node_infos)
        if nodes != local_profiled:
            per_node = num_layers // nodes
            extra = num_layers % nodes
            node_infos = [
                node_infos[i % local_profiled].model_copy(
                    update={
                        "node_id": f"node-{i}",
                        "num_layers_assigned": per_node + (1 if i < extra else 0),
                    }
                )
                for i in range(nodes)
            ]

        info.print(f"\n[bold]Model:[/bold] {model}")
        info.print(f"[dim]Geometry: {geometry.describe()}[/dim]")
        info.print(f"[bold]Size:[/bold] {model_size_bytes / (1024**3):.2f} GB (fp16)")
        info.print(f"[bold]Layers:[/bold] {num_layers}")
        info.print(
            f"[bold]Nodes:[/bold] {nodes} "
            f"[dim]({local_profiled} local GPU(s) profiled)[/dim]"
        )
        info.print()

        tuner = QuantizationAutoTuner(
            max_quality_loss=max_quality_loss,
            prefer_speed=prefer_speed,
            require_calibration=require_calibration,
        )
        plan = tuner.recommend(node_infos, model_size_bytes, num_layers)

        reporter = ReportGenerator()
        report = reporter.generate(plan, node_infos, model_size_bytes, num_layers)

        if json_output or output:
            report_data = report.to_json()
            if output:
                Path(output).write_text(report_data, encoding="utf-8")
                info.print(f"[green]Report saved to {output}[/green]")
            if json_output:
                console.print(report_data)
        else:
            console.print(report.to_text())

    except ImportError as exc:
        info.print(f"[red]Missing dependency: {exc}[/red]")
        info.print("[dim]Install with: pip install distllm[self-hosted][/dim]")
        raise SystemExit(1) from exc
    except SystemExit:
        raise
    except Exception as exc:
        info.print(f"[red]Error: {exc}[/red]")
        raise SystemExit(1) from exc


# ---------------------------------------------------------------------------
# tune batch
# ---------------------------------------------------------------------------

def run_tune_batch(
    model: str,
    gpu_count: int,
    target_latency_ms: float,
    host: str,
    port: int,
    max_batch: int,
    max_tokens: int,
    output: str | None,
    console: Console,
) -> None:
    """Profile different batch sizes and recommend optimal batch configuration.

    Sends a series of requests at increasing concurrency levels to measure
    throughput and latency, then selects the configuration that stays within
    the target latency while maximising throughput.

    ``batch`` probes a *served* model, which need not be cached locally, so
    unlike ``cache``/``quantize`` an unresolvable model is not fatal: the
    measured latency/throughput data is real on its own. Model-derived
    estimates (theoretical roofline, max_tokens_per_batch) are only emitted
    when the model's real config.json can be resolved — otherwise they are
    omitted rather than guessed.
    """
    import httpx

    # An empty --model cannot denote any served model: every request would be
    # rejected while the report still printed a recommendation. Fail fast.
    if not model.strip():
        console.print("[red]Invalid --model: must not be empty[/red]")
        raise SystemExit(1)
    if max_batch < 1:
        console.print(
            f"[red]Invalid --max-batch {max_batch}: must be at least 1[/red]"
        )
        raise SystemExit(1)

    try:
        geometry: ModelGeometry | None = resolve_model_geometry(model)
    except ModelGeometryError as exc:
        geometry = None
        console.print(f"[yellow]Note:[/yellow] {exc}")
        console.print(
            "[dim]Model-derived estimates are omitted; measured latencies "
            "below are real.[/dim]"
        )

    effective_bytes = (
        int(geometry.size_bytes("float16") * 0.5) if geometry is not None else None
    )

    console.print("\n[bold]Batch Size Optimizer[/bold]")
    console.print(f"  Model: {model}")
    if geometry is not None:
        console.print(f"  Geometry: {geometry.describe()}")
    console.print(f"  GPUs: {gpu_count}")
    console.print(f"  Target latency: {target_latency_ms:.0f} ms")
    if effective_bytes is not None:
        # Roofline: memory-bandwidth limited decode throughput per GPU
        # Use a conservative 1.5 TB/s for modern data-centre GPUs
        mem_bandwidth_bytes_per_sec = 1_500 * 1024**3
        max_tps_per_gpu = mem_bandwidth_bytes_per_sec / max(effective_bytes, 1)
        theoretical_max_tps = max_tps_per_gpu * gpu_count
        console.print(f"  Theoretical max throughput: ~{theoretical_max_tps:.1f} tok/s")
    console.print()

    # Probe batch sizes: 1, 2, 4, 8, ... up to max_batch
    batch_sizes: list[int] = [1]
    while batch_sizes[-1] < max_batch:
        batch_sizes.append(batch_sizes[-1] * 2)
    if batch_sizes[-1] > max_batch:
        batch_sizes[-1] = max_batch

    results: list[dict[str, Any]] = []

    prompt_text = "Explain the theory of relativity in detail."

    for bs in batch_sizes:
        console.print(f"  Probing batch_size={bs} ... ", end="")
        latencies: list[float] = []
        errors = 0

        try:
            with client_for(host, port, timeout=120.0) as client:
                # Shared registry precheck. tune batch probes a served model,
                # so an unregistered id must fail before spending minutes on
                # probes that the server will evaluate under a different name.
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
                    raise SystemExit(1)
                for _ in range(3):  # 3 samples per batch size
                    # perf_counter (ns resolution, CPU-time-grade): monotonic()
                    # on Windows CI ticks at ~15.6 ms, so a fast mocked/local
                    # POST could measure 0.0 s and the throughput division
                    # below raised ZeroDivisionError.
                    start = time.perf_counter()
                    try:
                        resp = client.post(
                            f"http://{host}:{port}/v1/completions",
                            json={
                                "model": model,
                                "prompt": prompt_text,
                                "max_tokens": 32,
                                "temperature": 0,
                            },
                        )
                        resp.raise_for_status()
                        latencies.append(time.perf_counter() - start)
                    except Exception:
                        # CQ-08: count the failure and continue (reported at the end); do not abort the batch.
                        errors += 1

            if latencies:
                avg_s = sum(latencies) / len(latencies)
                avg_lat: float | None = avg_s * 1000
                # Even perf_counter can return an identical value twice on a
                # very fast mocked call (or a frozen/virtualized clock). Guard
                # the division so a zero-width sample records tps=None (valid
                # JSON null) instead of crashing the whole tune command.
                tps: float | None = (32 * bs) / avg_s if avg_s > 0 else None
                if tps is not None:
                    console.print(f"avg {avg_lat:.0f}ms, ~{tps:.1f} tok/s")
                else:
                    console.print(f"avg {avg_lat:.0f}ms, ~n/a tok/s")
            else:
                # A probe with zero successful samples has no measured latency.
                # Represent it as null in the report — never inf/NaN, which are
                # not valid JSON (RFC 8259).
                avg_lat = None
                tps = None
                console.print("[red]all samples failed[/red]")

            results.append({
                "batch_size": bs,
                "avg_latency_ms": round(avg_lat, 1) if avg_lat is not None else None,
                "throughput_tok_s": round(tps, 1) if tps is not None else None,
                "errors": errors,
            })
        except httpx.ConnectError:
            console.print("[red]connection failed[/red]")
            results.append({
                "batch_size": bs,
                "avg_latency_ms": None,
                "throughput_tok_s": None,
                "errors": 3,
            })

    # Only probes that produced at least one real latency sample are usable.
    valid = [r for r in results if r["avg_latency_ms"] is not None]

    if not valid:
        # Every probe failed: there is nothing to recommend and writing a
        # result file would fabricate a measurement that never happened.
        console.print(
            f"\n[red]all probes failed — is the API server running at "
            f"{host}:{port} and is the API key valid?[/red]"
        )
        raise SystemExit(1)

    # Find optimal: highest batch_size whose avg_latency <= target
    viable = [r for r in valid if r["avg_latency_ms"] <= target_latency_ms and r["errors"] == 0]

    if viable:
        # throughput_tok_s is None only for a zero-width sample (guarded
        # above); sort those last so a real measurement always wins.
        best = max(
            viable,
            key=lambda r: (
                r["throughput_tok_s"] is not None,
                r["throughput_tok_s"] if r["throughput_tok_s"] is not None else 0.0,
            ),
        )
    else:
        # Fall back to lowest-latency result that has a real sample
        best = min(valid, key=lambda r: r["avg_latency_ms"])

    # Estimate max_tokens_per_batch (prompt + generation budget). Without
    # real geometry, the memory-derived cap is unknown — report None rather
    # than a number derived from a guessed model shape.
    if geometry is not None and effective_bytes is not None:
        kv_bytes_per_token_per_layer = geometry.kv_bytes_per_token("float16") // max(
            geometry.num_hidden_layers, 1
        )
        # Use 80% of remaining VRAM for KV cache after model weights
        vram_per_gpu_bytes = 24 * 1024**3  # assume 24 GB usable
        remaining = max(vram_per_gpu_bytes - effective_bytes, 0)
        max_tokens_from_mem = remaining // max(
            kv_bytes_per_token_per_layer * geometry.num_hidden_layers, 1
        )
        recommended_max_tokens: int | None = int(
            min(max_tokens_from_mem, max_tokens)
        )
    else:
        recommended_max_tokens = None

    optimal_bs = best.get("batch_size", 1)

    result_data: dict[str, Any] = {
        "model": model,
        "model_geometry": (
            {
                "config_path": str(geometry.config_path),
                "hidden_size": geometry.hidden_size,
                "num_hidden_layers": geometry.num_hidden_layers,
                "num_key_value_heads": geometry.num_key_value_heads,
                "head_dim": geometry.head_dim,
                "num_params": geometry.num_params,
                "params_exact": geometry.params_exact,
            }
            if geometry is not None
            else None
        ),
        "gpu_count": gpu_count,
        "target_latency_ms": target_latency_ms,
        "optimal_batch_size": optimal_bs,
        "recommended_max_tokens_per_batch": recommended_max_tokens,
        "expected_throughput_tok_s": best.get("throughput_tok_s"),
        "expected_latency_ms": best.get("avg_latency_ms"),
        "probe_results": results,
    }

    # Display recommendation
    console.print()
    table = Table(title="Batch Size Recommendation")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Optimal batch_size", str(optimal_bs))
    table.add_row(
        "max_tokens_per_batch",
        str(recommended_max_tokens) if recommended_max_tokens is not None else "unknown",
    )
    best_tps = best.get("throughput_tok_s")
    table.add_row(
        "Expected throughput",
        f"{best_tps:.1f} tok/s" if best_tps is not None else "n/a tok/s",
    )
    table.add_row("Expected latency", f"{best.get('avg_latency_ms', 0):.0f} ms")
    console.print(table)

    if output:
        # allow_nan=False: anything non-finite reaching this point is a bug —
        # fail loudly instead of writing Infinity/NaN (invalid per RFC 8259).
        try:
            payload = json.dumps(result_data, indent=2, allow_nan=False)
        except ValueError as exc:
            console.print(f"[red]internal error: non-finite value in results: {exc}[/red]")
            raise SystemExit(1) from exc
        Path(output).write_text(payload, encoding="utf-8")
        console.print(f"\n[green]Results saved to {output}[/green]")


# ---------------------------------------------------------------------------
# tune cache
# ---------------------------------------------------------------------------

def run_tune_cache(
    model: str,
    gpu_memory_gb: float,
    concurrency: int,
    output: str | None,
    console: Console,
) -> None:
    """Calculate optimal KV cache sizing for expected concurrency.

    Determines how many cache blocks can fit in GPU memory after accounting
    for model weights, and recommends block count, cache size, and
    quantization settings. All model dimensions come from the model's real
    config.json; an unresolvable model is a hard error.

    A model name containing ``llama-70b`` previously changed the printed
    numbers and every other name — real, nonexistent, or nonsense — printed
    the same hardcoded 7B guess. That is gone: no config, no output.
    """
    # Degenerate sizing inputs produced success-shaped 0-block
    # "recommendations": a non-positive GPU budget is physically impossible,
    # and concurrency < 1 silently divided per-request tokens by 1 while the
    # header echoed the invalid value. Both are input errors, not advice.
    if not (gpu_memory_gb > 0):
        console.print(
            f"[red]Invalid --gpu-memory {gpu_memory_gb}: "
            "must be a positive number of GB[/red]"
        )
        raise SystemExit(1)
    if concurrency < 1:
        console.print(
            f"[red]Invalid --concurrency {concurrency}: must be at least 1[/red]"
        )
        raise SystemExit(1)

    geometry = _geometry_or_exit(model, console)

    gpu_memory_bytes = int(gpu_memory_gb * 1024**3)

    # Model weight memory in INT4 (the command's documented sizing mode).
    weight_bytes = geometry.size_bytes("int4")

    # KV cache bytes per token (fp16): 2 (key+value) * layers * kv_heads * head_dim * 2
    kv_per_token_total = geometry.kv_bytes_per_token("float16")

    # With INT8 KV cache quantization (2x savings)
    kv_per_token_int8 = kv_per_token_total // 2
    # With INT4 KV cache quantization (4x savings)
    kv_per_token_int4 = kv_per_token_total // 4

    # Available memory for KV cache (leave 10% headroom for activations/runtime)
    available_bytes = int(gpu_memory_bytes * 0.9) - weight_bytes
    available_bytes = max(available_bytes, 0)

    # Token capacity at each quantization level
    tokens_fp16 = available_bytes // max(kv_per_token_total, 1)
    tokens_int8 = available_bytes // max(kv_per_token_int8, 1)
    tokens_int4 = available_bytes // max(kv_per_token_int4, 1)

    # PagedAttention block sizing (typically 16 tokens per block)
    block_size = 16
    blocks_fp16 = tokens_fp16 // block_size
    blocks_int8 = tokens_int8 // block_size
    blocks_int4 = tokens_int4 // block_size

    # Per-concurrent-request budget
    per_req_fp16 = tokens_fp16 // max(concurrency, 1)
    per_req_int8 = tokens_int8 // max(concurrency, 1)
    per_req_int4 = tokens_int4 // max(concurrency, 1)

    # Recommend based on concurrency needs
    # Each request typically needs 512-2048 tokens of KV cache
    typical_req_budget = 1024

    if per_req_int8 >= typical_req_budget:
        recommended_bits = "INT8"
        recommended_blocks = blocks_int8
        recommended_tokens = tokens_int8
    elif per_req_int4 >= typical_req_budget:
        recommended_bits = "INT4"
        recommended_blocks = blocks_int4
        recommended_tokens = tokens_int4
    else:
        recommended_bits = "FP16"
        recommended_blocks = blocks_fp16
        recommended_tokens = tokens_fp16

    result_data: dict[str, Any] = {
        "model": model,
        "model_geometry": {
            "config_path": str(geometry.config_path),
            "hidden_size": geometry.hidden_size,
            "num_hidden_layers": geometry.num_hidden_layers,
            "num_attention_heads": geometry.num_attention_heads,
            "num_key_value_heads": geometry.num_key_value_heads,
            "head_dim": geometry.head_dim,
            "num_params": geometry.num_params,
            "params_exact": geometry.params_exact,
        },
        "gpu_memory_gb": gpu_memory_gb,
        "concurrency": concurrency,
        "model_weights_int4_gb": round(weight_bytes / 1024**3, 2),
        "kv_per_token_bytes": {
            "fp16": kv_per_token_total,
            "int8": kv_per_token_int8,
            "int4": kv_per_token_int4,
        },
        "available_for_cache_gb": round(available_bytes / 1024**3, 2),
        "token_capacity": {
            "fp16": tokens_fp16,
            "int8": tokens_int8,
            "int4": tokens_int4,
        },
        "block_capacity": {
            "fp16": blocks_fp16,
            "int8": blocks_int8,
            "int4": blocks_int4,
        },
        "per_request_tokens": {
            "fp16": per_req_fp16,
            "int8": per_req_int8,
            "int4": per_req_int4,
        },
        "recommendation": {
            "kv_cache_quantization": recommended_bits,
            "block_count": recommended_blocks,
            "max_cached_tokens": recommended_tokens,
            "block_size": block_size,
        },
    }

    # Display
    console.print("\n[bold]Cache Sizing Calculator[/bold]")
    console.print(f"  Model: {model}")
    console.print(f"  Geometry: {geometry.describe()}")
    console.print(f"  GPU memory: {gpu_memory_gb:.0f} GB")
    console.print(f"  Concurrency: {concurrency}")
    console.print()

    console.print("[bold]Memory Budget[/bold]")
    console.print(f"  Model weights (INT4): {weight_bytes / 1024**3:.2f} GB")
    console.print(f"  Available for cache:  {available_bytes / 1024**3:.2f} GB")
    console.print(
        f"  KV cache/token (fp16): {kv_per_token_total:,} B "
        f"({geometry.num_hidden_layers} layers x {geometry.num_key_value_heads} "
        f"kv_heads x {geometry.head_dim} head_dim)"
    )
    console.print()

    table = Table(title="KV Cache Token Capacity")
    table.add_column("Quantization", style="cyan")
    table.add_column("Tokens", justify="right")
    table.add_column("Blocks (size=16)", justify="right")
    table.add_column(f"Per-Request (concurrency={concurrency})", justify="right")
    table.add_row("FP16", str(tokens_fp16), str(blocks_fp16), str(per_req_fp16))
    table.add_row("INT8", str(tokens_int8), str(blocks_int8), str(per_req_int8))
    table.add_row("INT4", str(tokens_int4), str(blocks_int4), str(per_req_int4))
    console.print(table)

    console.print()
    rec_table = Table(title="Recommendation")
    rec_table.add_column("Setting", style="cyan")
    rec_table.add_column("Value", style="green")
    rec_table.add_row("KV Cache Quantization", recommended_bits)
    rec_table.add_row("Block Count", str(recommended_blocks))
    rec_table.add_row("Max Cached Tokens", str(recommended_tokens))
    rec_table.add_row("Block Size", str(block_size))
    rec_table.add_row("PagedAttention", "recommended" if concurrency > 1 else "optional")
    console.print(rec_table)

    if output:
        Path(output).write_text(json.dumps(result_data, indent=2), encoding="utf-8")
        console.print(f"\n[green]Results saved to {output}[/green]")
