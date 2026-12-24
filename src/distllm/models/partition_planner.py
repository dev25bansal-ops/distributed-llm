"""Partition calculation and optimization for distributed LLM inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger

from distllm.security import hf_revision

if TYPE_CHECKING:
    from transformers import AutoConfig


# transformers is an optional ([self-hosted]) dependency. Importing AutoConfig
# at module scope made every import of this module load all of transformers
# (and torch) even when only the pure-python helpers were used. Resolution is
# deferred to first call via `_get_auto_config()`; a torch-free install gets
# an ImportError at the call site that would have imported transformers.
def _get_auto_config():
    """Resolve ``transformers.AutoConfig`` on first use (torch-free import).

    A module-level ``AutoConfig`` attribute (e.g. installed by a test via
    ``monkeypatch.setattr(..., "AutoConfig", Fake)``) takes precedence, so the
    pre-existing patch points keep working after the import was deferred.
    """
    patched = globals().get("AutoConfig")
    if patched is not None:
        return patched
    import importlib

    return importlib.import_module("transformers").AutoConfig


def __getattr__(name: str) -> Any:
    """PEP 562: expose ``AutoConfig`` lazily for module-attribute access."""
    if name == "AutoConfig":
        return _get_auto_config()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "partition_model_across_nodes",
    "partition_model_gpu_aware",
    "get_model_info",
    "find_optimal_partition",
    "profile_partition_throughput",
    "PartitionProfile",
]


def _should_trust_remote_code(model_name: str, trust_remote_code: bool | None = None) -> bool:
    """Determine whether to trust remote code for a model.

    Args:
        model_name: HuggingFace model identifier
        trust_remote_code: Explicit override. If None, uses allowlist logic.

    Returns:
        True if remote code should be trusted, False otherwise.
    """
    if trust_remote_code is not None:
        return trust_remote_code

    # Import here to avoid circular dependency
    from distllm.models.partitioner import TRUSTED_MODELS_ALLOWLIST

    # Extract the model name part (last segment of HF repo path)
    model_lower = model_name.lower().split("/")[-1]

    # Extract model family (prefix before first - or . separator)
    # e.g., "qwen2-7b" -> "qwen2", "my-qwen-exploit" -> "my"
    family = model_lower.split("-")[0].split(".")[0]

    # Match model family against allowlist to prevent false positives
    # (e.g., "my-qwen-exploit" has family "my" which won't match "qwen")
    return any(
        model_lower == trusted or family == trusted
        for trusted in TRUSTED_MODELS_ALLOWLIST
    )


def _allocate_layer_counts(total_layers: int, weights: list[float]) -> list[int]:
    """Split ``total_layers`` layer counts across nodes proportional to ``weights``.

    Uses the largest-remainder (Hamilton) method, matching
    ``distllm.core.topology_registry.compute_vram_weighted_split``: each
    node's ideal share is ``total_layers * weight / total_weight``, floors
    are assigned, and leftover layers go to the largest fractional parts.
    Every active node is guaranteed at least one layer (a zero-throughput
    node still runs a layer; a donor with the most layers gives one up).
    Zero, negative, or non-finite weights are treated as 0; if every
    weight is 0 the split falls back to an equal split (earlier nodes
    absorb the remainder). Deterministic: ties break by node order.
    When there are fewer layers than nodes only ``total_layers`` ranges are
    returned (zero-layer nodes are omitted, not given inverted ranges -
    the same convention as ``Rebalancer.compute_new_partition``).
    """
    if total_layers <= 0 or not weights:
        return []
    active = min(len(weights), total_layers)
    w = [x if math.isfinite(x) and x > 0 else 0.0 for x in weights[:active]]
    total_w = sum(w)
    if total_w <= 0:
        w = [1.0] * active
        total_w = float(active)

    # Hamilton / largest-remainder on the full total.
    shares = [total_layers * x / total_w for x in w]
    counts = [int(s) for s in shares]
    leftovers = total_layers - sum(counts)
    if leftovers > 0:
        order = sorted(
            range(active),
            key=lambda i: (shares[i] - int(shares[i]), -i),
            reverse=True,
        )
        for i in order[:leftovers]:
            counts[i] += 1

    # Floor of one layer per active node: take from the node with the
    # most layers (never dropping any node below 1).
    for i in range(active):
        if counts[i] == 0:
            donor = max(range(active), key=lambda j: (counts[j], -j))
            if counts[donor] > 1:
                counts[donor] -= 1
                counts[i] = 1
    return counts


def _ranges_from_counts(counts: list[int]) -> list[tuple[int, int]]:
    """Turn per-node layer counts into contiguous inclusive ``(start, end)`` ranges."""
    ranges: list[tuple[int, int]] = []
    start = 0
    for count in counts:
        end = start + count - 1
        ranges.append((start, end))
        start = end + 1
    return ranges


def partition_model_across_nodes(model_name: str, num_nodes: int, trust_remote_code: bool | None = None) -> list[tuple[int, int]]:
    """Calculate layer assignments for each node using equal split.

    Returns one inclusive ``(start, end)`` range per node, in node order,
    using the shared largest-remainder allocator (``_allocate_layer_counts``
    with equal weights, so the remainder goes to the earliest nodes and an
    equal split matches ``topology_registry.compute_even_split``).

    Degenerate inputs return ``[]``: ``num_nodes <= 0`` (without reading the
    model config), a model with zero layers, or a config without
    ``num_hidden_layers``. When there are fewer layers than nodes, only
    ``num_layers`` single-layer ranges are returned (zero-layer nodes are
    omitted rather than emitted as an inverted range - the same convention
    as ``Rebalancer.compute_new_partition``).
    """
    if num_nodes <= 0:
        return []
    trust = _should_trust_remote_code(model_name, trust_remote_code)
    config = _get_auto_config().from_pretrained(
        model_name,
        trust_remote_code=trust,
        revision=hf_revision(),
    )
    total_layers = config.num_hidden_layers or 0
    counts = _allocate_layer_counts(total_layers, [1.0] * num_nodes)
    return _ranges_from_counts(counts)


def partition_model_gpu_aware(
    node_gpus: dict[str, list],
    model_name: str,
    total_layers: int,
    trust_remote_code: bool | None = None,
    safety_margin: float = 0.1,
) -> dict[str, tuple[int, int]]:
    """Calculate VRAM-aware layer assignments for each node.

    Uses the GPUProfiler to estimate per-layer memory usage for the given
    model, then assigns layers proportionally to each node's available VRAM
    using the shared largest-remainder (Hamilton) allocator
    (``_allocate_layer_counts``). The returned ranges are valid: contiguous,
    non-overlapping, covering ``0..total_layers-1`` exactly, with
    ``start <= end`` for every entry, and every node receives at least one
    layer when ``total_layers >= len(node_gpus)``. When there are fewer
    layers than nodes, only the ``total_layers`` nodes with the most VRAM
    receive a (single-layer) range; zero-layer nodes are omitted from the
    returned dict rather than given an inverted range - the same convention
    as ``Rebalancer.compute_new_partition``.

    Degenerate inputs return ``{}``: empty ``node_gpus`` or
    ``total_layers <= 0``.

    Args:
        node_gpus: dict mapping node_id to list of objects with
            ``free_memory_bytes`` and ``total_memory_bytes`` attributes.
            If empty, returns an empty mapping.
        model_name: HuggingFace model identifier.
        total_layers: total number of transformer layers.
        trust_remote_code: whether to trust remote code.
        safety_margin: fraction of VRAM to leave free (default 0.1 = 10%).

    Returns:
        dict mapping node_id to (start_layer, end_layer) tuple, keyed in
        sorted node_id order.
    """
    if not node_gpus or total_layers <= 0:
        logger.warning(
            "No GPU info or non-positive layer count; returning no assignments"
        )
        return {}

    try:
        from distllm.dist.partition.profiles import GPUProfiler

        # Get model config for layer memory estimation
        trust = _should_trust_remote_code(model_name, trust_remote_code)
        config = _get_auto_config().from_pretrained(
            model_name,
            trust_remote_code=trust,
            revision=hf_revision(),
        )

        profiler = GPUProfiler()
        layer_estimates = profiler.estimate_layer_weights(
            hidden_size=getattr(config, "hidden_size", 4096),
            intermediate_size=getattr(config, "intermediate_size", 11008),
            num_layers=total_layers,
            num_heads=getattr(config, "num_attention_heads", 32),
            head_dim=getattr(config, "hidden_size", 4096) // getattr(config, "num_attention_heads", 32),
            vocab_size=getattr(config, "vocab_size", 32000),
        )

        # Estimate per-transformer-layer memory (average of all layers)
        transformer_layers = [layer for layer in layer_estimates if layer.layer_type == "transformer"]
        if transformer_layers:
            per_layer_weight = sum(layer.weight_memory_bytes for layer in transformer_layers) // len(transformer_layers)
        else:
            per_layer_weight = 1024 * 1024 * 100  # 100MB fallback

    except Exception as e:
        logger.warning(f"GPU-aware profiling failed ({e}), falling back to equal partitioning")
        # total_layers is already known from the caller, so the fallback never
        # re-reads the model config (which just failed).
        return _fallback_equal(node_gpus, total_layers)

    # Calculate available VRAM per node (apply safety margin)
    node_vram: dict[str, int] = {}
    for node_id, gpus in node_gpus.items():
        total_free = sum(
            getattr(g, "free_memory_bytes", getattr(g, "free_memory", 0))
            for g in (gpus if isinstance(gpus, list) else [gpus])
        )
        available = int(total_free * (1 - safety_margin))
        node_vram[node_id] = available

    total_available = sum(node_vram.values())
    if total_available <= 0:
        logger.warning("No available VRAM, falling back to equal partitioning")
        return _fallback_equal(node_gpus, total_layers)

    node_ids = sorted(node_gpus.keys())

    # With fewer layers than nodes, only the top-VRAM nodes receive layers;
    # zero-layer nodes are omitted instead of emitting an inverted range.
    if total_layers < len(node_ids):
        ranked = sorted(node_ids, key=lambda nid: (-node_vram[nid], nid))
        chosen = set(ranked[:total_layers])
        node_ids = [nid for nid in node_ids if nid in chosen]

    # VRAM-proportional weights (in units of layers that fit), fed to the
    # shared Hamilton allocator. Non-positive weights are treated as 0 inside
    # _allocate_layer_counts (all-zero weights fall back to an equal split).
    weights = [
        node_vram[nid] / per_layer_weight if per_layer_weight > 0 else float(node_vram[nid])
        for nid in node_ids
    ]
    counts = _allocate_layer_counts(total_layers, weights)
    result = dict(zip(node_ids, _ranges_from_counts(counts), strict=True))

    logger.info(
        f"GPU-aware partitioning for {model_name}: "
        f"{ {n: f'{s}-{e}' for n, (s, e) in result.items()} }"
    )
    return result


def _fallback_equal(
    node_gpus: dict[str, list],
    total_layers: int,
) -> dict[str, tuple[int, int]]:
    """Fallback: assign layers equally across all nodes.

    Uses the caller-supplied ``total_layers`` and never re-reads the model
    config, so a profiling/AutoConfig failure is logged once and falls back
    cleanly instead of raising a second time.
    """
    node_ids = sorted(node_gpus.keys())
    # Fewer layers than nodes: only the first nodes get a layer (equal split
    # has no VRAM signal to rank by); zero-layer nodes are omitted.
    if total_layers < len(node_ids):
        node_ids = node_ids[:max(total_layers, 0)]
    counts = _allocate_layer_counts(total_layers, [1.0] * len(node_ids))
    return dict(zip(node_ids, _ranges_from_counts(counts), strict=True))


def get_model_info(model_name: str, trust_remote_code: bool | None = None) -> dict:
    """Get model configuration info."""
    trust = _should_trust_remote_code(model_name, trust_remote_code)
    config = _get_auto_config().from_pretrained(
        model_name,
        trust_remote_code=trust,
        revision=hf_revision(),
    )
    return {
        "model_type": config.model_type,
        "num_layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "num_attention_heads": config.num_attention_heads,
        "num_key_value_heads": getattr(config, 'num_key_value_heads', config.num_attention_heads),
        "vocab_size": config.vocab_size,
        "rope_scaling": getattr(config, 'rope_scaling', None),
        "max_position_embeddings": getattr(config, 'max_position_embeddings', 2048),
        "head_dim": getattr(config, 'hidden_size', 4096) // getattr(config, 'num_attention_heads', 32),
    }


# --- Auto-Partitioning Optimizer ---

@dataclass
class PartitionProfile:
    """Profiling results for a single layer assignment."""
    node_id: str
    start_layer: int
    end_layer: int
    vram_mb: float = 0.0
    compute_ms: float = 0.0
    communication_ms: float = 0.0
    throughput: float = 0.0  # tokens/second


def profile_partition_throughput(
    model_name: str,
    num_nodes: int,
    batch_size: int = 1,
    seq_len: int = 2048,
    trust_remote_code: bool | None = None,
    gpu_info: dict[str, list] | None = None,
) -> list[tuple[int, int, float, float, float, float]]:
    """Profile and find the optimal layer partition for max throughput.

    Estimates each partition's throughput by considering:
    - VRAM capacity per node (or equal split if not provided)
    - Compute cost proportional to layers assigned
    - Communication cost (proportional to activations sent between nodes)

    Args:
        model_name: HuggingFace model identifier.
        num_nodes: Number of pipeline nodes.
        batch_size: Micro-batch size for profiling.
        seq_len: Sequence length for profiling.
        trust_remote_code: Whether to trust remote HF code.
        gpu_info: Optional dict of node_id -> list of GPUInfo objects.

    Returns:
        List of 6-tuples
        ``(start_layer, end_layer, estimated_throughput, estimated_vram_mb,
        compute_cost, comm_cost)`` sorted by throughput descending. One entry
        per (strategy, node) pair. Note: this tuple shape intentionally
        differs from the ``PartitionProfile`` dataclass.
    """
    trust = _should_trust_remote_code(model_name, trust_remote_code)
    config = _get_auto_config().from_pretrained(
        model_name,
        trust_remote_code=trust,
        revision=hf_revision(),
    )
    total_layers = config.num_hidden_layers or 32
    hidden_size = config.hidden_size or 4096
    num_heads = config.num_attention_heads or 32
    head_dim = hidden_size // num_heads

    # Estimate per-layer compute cost (relative)
    per_layer_flops = (
        4 * batch_size * seq_len * hidden_size * hidden_size  # MLP
        + 2 * batch_size * seq_len * hidden_size * (num_heads * head_dim)  # Attention
        + 4 * batch_size * seq_len * hidden_size  # LayerNorm + residual
    )

    # Activation size sent between nodes (bytes per step)
    activation_bytes = batch_size * seq_len * hidden_size * 2  # fp16

    results: list[tuple[int, int, float, float, float, float]] = []

    # Try multiple partition strategies and evaluate
    strategies = [
        ("equal", None),
    ]

    if gpu_info:
        strategies.append(("gpu_aware", gpu_info))

    for strategy_name, gpus in strategies:
        if strategy_name == "equal":
            partitions = partition_model_across_nodes(model_name, num_nodes, trust)
        else:
            result_dict = partition_model_gpu_aware(gpus, model_name, total_layers, trust)
            partitions = [result_dict[nid] for nid in sorted(result_dict.keys())]

        for start, end in partitions:
            num_assigned_layers = end - start + 1

            # Compute cost (proportional to FLOPs)
            compute_cost = num_assigned_layers * per_layer_flops

            # Communication cost (activation transfer)
            comm_cost = activation_bytes  # one send per step

            # Throughput = 1 / (compute + communication)
            total_cost = compute_cost + comm_cost
            throughput = 1.0 / max(total_cost, 1)

            # VRAM estimate
            vram_per_layer_mb = (
                hidden_size * head_dim * 2 * 2  # K/V cache per layer (fp16)
                + hidden_size * hidden_size * 4 * 2 / (1024 ** 2)  # weights (fp16)
            )
            estimated_vram_mb = num_assigned_layers * vram_per_layer_mb

            results.append((
                start, end, throughput, estimated_vram_mb, compute_cost, comm_cost
            ))

    # Sort by throughput descending
    results.sort(key=lambda r: r[2], reverse=True)
    return results


def find_optimal_partition(
    model_name: str,
    num_nodes: int,
    batch_size: int = 1,
    seq_len: int = 2048,
    trust_remote_code: bool | None = None,
    gpu_info: dict[str, list] | None = None,
) -> list[tuple[int, int]]:
    """Find the optimal layer partition maximizing throughput.

    Profiles multiple partition strategies, then splits the model's layers
    across nodes proportionally to each node's profiled throughput (a node
    with a higher profiled throughput receives more layers). The returned
    ranges are valid, contiguous, and non-overlapping: ``start <= end``,
    they cover layers ``0..num_layers-1`` exactly, and every node gets at
    least one layer when ``num_layers >= num_nodes``. When there are fewer
    layers than nodes, only ``num_layers`` ranges are returned (zero-layer
    nodes are omitted rather than emitted as an inverted range, matching
    ``Rebalancer.compute_new_partition``).

    Args:
        Same as profile_partition_throughput.

    Returns:
        List of (start_layer, end_layer) tuples for the optimal partition.
    """
    if num_nodes <= 0:
        return []
    profiles = profile_partition_throughput(
        model_name, num_nodes, batch_size, seq_len,
        trust_remote_code, gpu_info,
    )
    if not profiles:
        return partition_model_across_nodes(model_name, num_nodes, trust_remote_code)

    total_layers = _get_auto_config().from_pretrained(
        model_name,
        trust_remote_code=_should_trust_remote_code(model_name, trust_remote_code),
        revision=hf_revision(),
    ).num_hidden_layers or 32
    if total_layers <= 0:
        return []

    # Weight each node by the profiled throughput of its range. `profiles` is
    # sorted by throughput descending and holds one entry per node per
    # profiled strategy, so the first `num_nodes` entries are the best
    # per-node scores found across strategies.
    weights = [p[2] for p in profiles[:num_nodes]]
    if len(weights) < num_nodes:
        weights.extend([0.0] * (num_nodes - len(weights)))

    counts = _allocate_layer_counts(total_layers, weights)

    result: list[tuple[int, int]] = []
    start = 0
    for count in counts:
        end = start + count - 1
        result.append((start, end))
        start = end + 1
    return result
