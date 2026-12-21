"""Regression tests for the models/ ruff-backlog cleanup (2026-12-22).

Each test pins the *behavior* behind one behavior-preserving lint fix:

* ``cache.py`` UP024 — corrupt metadata still falls back to a fresh default.
* ``partition_planner.py`` SIM110 — ``_should_trust_remote_code`` allowlist
  semantics unchanged (family match, no false positives).
* ``partition_planner.py`` E741 — GPU-aware sizing still averages the
  transformer layers' weight memory.
* ``partition_planner.py`` F841 — ``find_optimal_partition``: the dead
  ``best_start, best_end`` assignment was genuine dead computation. The
  F-106 bug it hinted at is now fixed: ``find_optimal_partition`` splits
  layers proportionally to profiled throughput with largest-remainder and
  always returns valid contiguous ranges (see ``TestFindOptimalPartition``).
* ``partitioner.py`` SIM110 — same allowlist semantics as partition_planner.
* ``partitioner.py`` SIM118 — the safetensors loaders still enumerate every
  tensor key (``safe_open`` is not iterable, so the keys list must be kept).
* ``partitioner.py`` F841 — ``forward()`` unchanged by dropping the dead
  ``batch_size`` local.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from distllm.models.cache import ModelCache
from distllm.models.partition_planner import (
    _allocate_layer_counts,
    find_optimal_partition,
    partition_model_gpu_aware,
)
from distllm.models.partition_planner import (
    _should_trust_remote_code as planner_should_trust,
)
from distllm.models.partitioner import (
    ModelPartitioner,
)
from distllm.models.partitioner import (
    _should_trust_remote_code as partitioner_should_trust,
)

# ---------------------------------------------------------------------------
# cache.py UP024
# ---------------------------------------------------------------------------

class TestCacheCorruptMetadata:
    def test_corrupt_metadata_json_falls_back_to_default(self, tmp_path):
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        (cache_dir / ModelCache.METADATA_FILE).write_text("{not json")
        cache = ModelCache(cache_dir=str(cache_dir))
        assert cache.list_entries() == []
        assert cache.get_disk_usage() == 0

    def test_unreadable_metadata_oserror_falls_back_to_default(self, tmp_path, monkeypatch):
        """OSError path (the UP024-renamed branch) also recovers."""
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        (cache_dir / ModelCache.METADATA_FILE).write_text("{}")

        def boom(*a, **k):
            raise PermissionError("denied")

        monkeypatch.setattr("builtins.open", boom)
        try:
            cache = ModelCache(cache_dir=str(cache_dir))
        finally:
            monkeypatch.undo()
        assert cache.list_entries() == []


# ---------------------------------------------------------------------------
# SIM110 allowlist semantics (two near-identical copies)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fn", [planner_should_trust, partitioner_should_trust])
class TestTrustRemoteCodeAllowlist:
    def test_allowlisted_family_matches(self, fn):
        # "internlm2" is in the allowlist; family "internlm2" matches.
        assert fn("org/internlm2-7b") is True

    def test_explicit_override_is_honoured(self, fn):
        assert fn("org/anything", True) is True
        assert fn("org/anything", False) is False

    def test_non_allowlisted_family_does_not_match(self, fn):
        # "my-qwen-exploit" must not match family "qwen" or any allowlist entry
        assert fn("org/my-qwen-exploit") is False

    def test_unknown_model_not_trusted(self, fn):
        assert fn("org/totally-unknown-model") is False


# ---------------------------------------------------------------------------
# E741 — GPU-aware per-layer weight sizing
# ---------------------------------------------------------------------------

class TestGpuAwarePartitionSizing:
    def _fake_config(self, num_layers):
        return SimpleNamespace(
            num_hidden_layers=num_layers,
            hidden_size=64,
            intermediate_size=128,
            num_attention_heads=4,
            vocab_size=100,
        )

    def test_uses_average_transformer_layer_weight_memory(self, monkeypatch):
        cfg = self._fake_config(4)

        class FakeAutoConfig:
            @staticmethod
            def from_pretrained(*a, **k):
                return cfg

        monkeypatch.setattr("distllm.models.partition_planner.AutoConfig", FakeAutoConfig)

        # Every transformer layer reports 1000 bytes; the average must be 1000,
        # so each node's available VRAM (both equal) splits evenly.
        class FakeProfiler:
            def estimate_layer_weights(self, **kwargs):
                return [
                    SimpleNamespace(layer_type="transformer", weight_memory_bytes=1000)
                    for _ in range(4)
                ]

        monkeypatch.setattr(
            "distllm.dist.partition.profiles.GPUProfiler", FakeProfiler
        )

        class GPU:
            free_memory_bytes = 10_000
            total_memory_bytes = 10_000

        result = partition_model_gpu_aware({"n1": [GPU()], "n2": [GPU()]}, "org/m", 4)
        assert result == {"n1": (0, 1), "n2": (2, 3)}


# ---------------------------------------------------------------------------
# find_optimal_partition (F-106 fixed: throughput-weighted, valid ranges)
# ---------------------------------------------------------------------------

class TestFindOptimalPartition:
    def _patch(self, monkeypatch, num_layers, profiles):
        class Cfg:
            num_hidden_layers = num_layers

        class FakeAutoConfig:
            @staticmethod
            def from_pretrained(*a, **k):
                return Cfg()

        monkeypatch.setattr("distllm.models.partition_planner.AutoConfig", FakeAutoConfig)
        monkeypatch.setattr(
            "distllm.models.partition_planner.profile_partition_throughput",
            lambda *a, **k: profiles,
        )

    @staticmethod
    def _assert_valid_partition(result, num_layers):
        assert result, "expected at least one range"
        assert result[0][0] == 0
        cursor = 0
        for start, end in result:
            assert start == cursor, f"gap/overlap before {start}-{end}"
            assert 0 <= start <= end < num_layers, f"invalid range {start}-{end}"
            cursor = end + 1
        assert cursor == num_layers, "ranges must cover every layer"

    def test_divisible_layers_equal_split(self, monkeypatch):
        self._patch(
            monkeypatch, 32,
            [(0, 15, 3.0e-13), (16, 31, 3.0e-13)],
        )
        assert find_optimal_partition("org/m", 2) == [(0, 15), (16, 31)]

    def test_returns_one_range_per_node(self, monkeypatch):
        self._patch(
            monkeypatch, 12,
            [(0, 3, 1.0), (4, 7, 1.0), (8, 11, 1.0)],
        )
        result = find_optimal_partition("org/m", 3)
        assert len(result) == 3
        assert result == [(0, 3), (4, 7), (8, 11)]

    def test_non_divisible_layers_returns_valid_ranges(self, monkeypatch):
        """F-106 fixed: 11 layers / 4 nodes yields valid contiguous ranges."""
        self._patch(
            monkeypatch, 11,
            [(9, 10, 2.4e-12), (0, 2, 1.6e-12), (3, 5, 1.6e-12), (6, 8, 1.6e-12)],
        )
        result = find_optimal_partition("org/m", 4)
        self._assert_valid_partition(result, 11)
        assert len(result) == 4
        # every node gets at least one layer when layers >= nodes
        for start, end in result:
            assert start <= end
        # Hamilton: shares 11*[2.4,1.6,1.6,1.6]/7.2 = [3.67,2.44,2.44,2.44]
        # floors [3,2,2,2] + 2 leftovers to largest fractions -> [4,3,2,2]
        assert result == [(0, 3), (4, 6), (7, 8), (9, 10)]

    def test_weights_follow_profiled_throughput(self, monkeypatch):
        """Higher profiled throughput -> more layers (not an equal split)."""
        self._patch(
            monkeypatch, 10,
            [(0, 0, 8.0), (0, 0, 2.0)],
        )
        result = find_optimal_partition("org/m", 2)
        self._assert_valid_partition(result, 10)
        (s0, e0), (s1, e1) = result
        assert (e0 - s0 + 1) > (e1 - s1 + 1), f"weight ignored: {result}"
        # exact 8:2 proportional split
        assert result == [(0, 7), (8, 9)]

    def test_partial_zero_weight_node_still_gets_one_layer(self, monkeypatch):
        """One node with zero throughput still runs >=1 layer when layers >= nodes."""
        self._patch(
            monkeypatch, 6,
            [(0, 0, 5.0), (0, 0, 0.0)],
        )
        result = find_optimal_partition("org/m", 2)
        self._assert_valid_partition(result, 6)
        assert result == [(0, 4), (5, 5)]

    def test_layers_fewer_than_nodes_returns_fewer_ranges(self, monkeypatch):
        """Graceful: 2 layers / 4 nodes -> one range per layer, no inverted range."""
        self._patch(
            monkeypatch, 2,
            [(0, 0, 1.0), (1, 1, 1.0), (1, 1, 1.0), (1, 1, 1.0)],
        )
        result = find_optimal_partition("org/m", 4)
        self._assert_valid_partition(result, 2)
        assert result == [(0, 0), (1, 1)]

    def test_single_node_gets_every_layer(self, monkeypatch):
        self._patch(monkeypatch, 11, [(0, 10, 0.5)])
        assert find_optimal_partition("org/m", 1) == [(0, 10)]

    def test_zero_throughputs_fall_back_to_equal_split(self, monkeypatch):
        self._patch(
            monkeypatch, 11,
            [(0, 2, 0.0), (3, 5, 0.0), (6, 8, 0.0), (9, 10, 0.0)],
        )
        result = find_optimal_partition("org/m", 4)
        self._assert_valid_partition(result, 11)
        # equal split with earlier nodes absorbing the remainder
        assert result == [(0, 2), (3, 5), (6, 8), (9, 10)]

    def test_negative_or_nan_throughputs_treated_as_zero(self, monkeypatch):
        self._patch(
            monkeypatch, 12,
            [(0, 5, float("nan")), (6, 11, -3.0)],
        )
        result = find_optimal_partition("org/m", 2)
        self._assert_valid_partition(result, 12)
        assert result == [(0, 5), (6, 11)]

    def test_deterministic_across_calls(self, monkeypatch):
        self._patch(
            monkeypatch, 11,
            [(9, 10, 2.4e-12), (0, 2, 1.6e-12), (3, 5, 1.6e-12), (6, 8, 1.6e-12)],
        )
        assert find_optimal_partition("org/m", 4) == find_optimal_partition("org/m", 4)

    def test_zero_nodes_returns_empty(self, monkeypatch):
        self._patch(monkeypatch, 8, [(0, 7, 1.0)])
        assert find_optimal_partition("org/m", 0) == []


class TestAllocateLayerCounts:
    """Direct invariants of the Hamilton allocator used by find_optimal_partition."""

    def test_equal_weights_match_even_split(self):
        from distllm.core.topology_registry import compute_even_split

        even = compute_even_split(10, ["n0", "n1", "n2"])
        assert [r.size for r in even] == [4, 3, 3]
        assert _allocate_layer_counts(10, [1.0, 1.0, 1.0]) == [r.size for r in even]

    def test_dominant_weight_gets_proportional_share(self):
        assert _allocate_layer_counts(24, [24.0, 8.0]) == [18, 6]

    def test_min_one_floor_applies_to_every_active_node(self):
        counts = _allocate_layer_counts(4, [10.0, 0.1, 0.1])
        assert counts == [2, 1, 1]
        assert all(c >= 1 for c in counts)
        assert sum(counts) == 4

    def test_ties_go_to_earlier_nodes(self):
        assert _allocate_layer_counts(7, [1.0, 1.0]) == [4, 3]

    def test_non_finite_and_negative_weights_treated_as_zero(self):
        assert _allocate_layer_counts(11, [float("nan"), -1.0, float("inf"), 0.0]) == [
            3, 3, 3, 2,
        ]

    def test_fewer_layers_than_nodes_allocates_only_available(self):
        assert _allocate_layer_counts(2, [1.0, 1.0, 1.0, 1.0]) == [1, 1]
        assert _allocate_layer_counts(3, [5.0, 1.0, 1.0, 1.0]) == [1, 1, 1]

    def test_empty_inputs_return_empty(self):
        assert _allocate_layer_counts(0, [1.0, 1.0]) == []
        assert _allocate_layer_counts(-5, [1.0]) == []
        assert _allocate_layer_counts(10, []) == []

    def test_counts_always_sum_to_total(self):
        for total in (1, 2, 7, 11, 32, 80):
            for weights in (
                [1.0, 1.0, 1.0, 1.0],
                [2.4e-12, 1.6e-12, 1.6e-12, 1.6e-12],
                [8.0, 2.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ):
                counts = _allocate_layer_counts(total, weights)
                assert sum(counts) == total
                active = min(len(weights), total)
                assert len(counts) == active
                if total >= active:
                    assert all(c >= 1 for c in counts)


# ---------------------------------------------------------------------------
# SIM118 — safetensors key iteration still loads every needed tensor
# ---------------------------------------------------------------------------

def _write_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    from safetensors.torch import save_file
    save_file(tensors, str(path))


class TestSafetensorsLoadersKeepTensorKeys:
    def test_try_load_single_safetensors_loads_requested_keys(self, monkeypatch, tmp_path):
        st_path = tmp_path / "model.safetensors"
        _write_safetensors(st_path, {"a": torch.ones(2), "b": torch.full((3,), 2.0)})

        model = torch.nn.Module()
        model.a = torch.nn.Parameter(torch.zeros(2))
        model.b = torch.nn.Parameter(torch.zeros(3))

        import accelerate
        import huggingface_hub
        import transformers

        monkeypatch.setattr(accelerate, "init_empty_weights", contextlib.nullcontext)
        monkeypatch.setattr(
            huggingface_hub, "hf_hub_download", lambda *a, **k: str(st_path)
        )

        class FakeBuilder:
            @staticmethod
            def from_config(*a, **k):
                return model

        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", FakeBuilder.from_config)

        part = ModelPartitioner("org/model")
        part.config = object()
        ok = part._try_load_single_safetensors(
            model, {"a"}, "cpu", torch.device("cpu"), torch.float32
        )
        assert ok is True
        assert torch.equal(model.a.detach(), torch.ones(2))

    def test_try_load_selective_loads_needed_shard_keys(self, monkeypatch, tmp_path):
        shard = tmp_path / "model-00001-of-00001.safetensors"
        _write_safetensors(
            shard, {"model.layers.0.self_attn.q_proj.weight": torch.ones(2)}
        )

        import accelerate
        import transformers

        monkeypatch.setattr(accelerate, "init_empty_weights", contextlib.nullcontext)

        model = torch.nn.Module()
        model.layer_w = torch.nn.Parameter(torch.zeros(2))

        class FakeBuilder:
            @staticmethod
            def from_config(*a, **k):
                return model

        monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_config", FakeBuilder.from_config)

        class FakeIndex:
            def get_keys_for_layer_range(self, s, e):
                return {"model.layers.0.self_attn.q_proj.weight"}

            def get_shards_for_layer_range(self, s, e):
                return {"model-00001-of-00001.safetensors", "model.safetensors.index.json"}

        import distllm.models.safetensors_index as si
        monkeypatch.setattr(si.SafetensorsIndex, "from_hub", classmethod(lambda cls, *a, **k: FakeIndex()))

        class FakeHub:
            def download_layer_subset(self, *a, **k):
                return str(tmp_path)

        import distllm.models.model_hub as mh
        monkeypatch.setattr(mh, "ModelHub", FakeHub)

        part = ModelPartitioner("org/model")
        part.config = object()
        part._extract_subset = lambda *a, **k: None
        ok = part._try_load_selective(0, 1, 4, "cpu", torch.float32, True)
        assert ok is True
        assert model.state_dict()["layer_w"].shape == (2,)


# ---------------------------------------------------------------------------
# F841 — forward() behavior unchanged without the dead batch_size local
# ---------------------------------------------------------------------------

class TestForwardUnchanged:
    def test_forward_returns_logits_for_single_layer(self):
        class IdentityLayer(torch.nn.Module):
            def forward(self, hidden_states, **kwargs):
                return hidden_states

        part = ModelPartitioner("org/model")
        part.layers = torch.nn.ModuleList([IdentityLayer()])
        part._layer_params = [{"hidden_states"}]
        part.embed_tokens = None
        part.position_embeds = None
        part.final_norm = None
        part.lm_head = None
        part.rotary_emb = None

        hs = torch.zeros(1, 2, 4)
        hidden, new_past = part.forward(hs)
        assert hidden.shape == (1, 2, 4)
        assert new_past == []
