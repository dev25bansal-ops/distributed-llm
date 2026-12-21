"""Regression tests for the production layer allocators in partition_planner.

``partition_model_gpu_aware`` (called from ``node_registrar.auto_setup`` when
nodes report GPU info) previously used a ``max(1, raw_layers)`` floor plus a
scale-and-remainder-normalize block that could over-assign layers: e.g. 4
layers over 3 nodes with VRAM ``[1, 1, 8] GB`` produced ranges ending at
layer 4 on a 4-layer model (``n2: (2, 4)``), and 2 layers / 3 nodes gave
``(0,0), (1,1), (2,2)``. ``partition_model_across_nodes`` had the F-142
inverted-range bug when ``num_nodes > total_layers`` and raised
ZeroDivisionError at ``num_nodes == 0``. The fallback path re-read the model
config a second time when ``AutoConfig.from_pretrained`` failed.

These tests pin: valid contiguous non-overlapping coverage of
``0..total_layers-1``, ``start <= end`` everywhere, min 1 layer per node when
``layers >= nodes``, top-VRAM selection when ``layers < nodes``, the
degenerate-input guards, the single-AutoConfig-call fallback, and the seeded
816-case 7B fuzz the audit asked for.
"""

from __future__ import annotations

import itertools
import random
from types import SimpleNamespace

import pytest

from distllm.models.partition_planner import (
    partition_model_across_nodes,
    partition_model_gpu_aware,
    profile_partition_throughput,
)


def _gpu(gb: float) -> SimpleNamespace:
    free = int(gb * 1024 * 1024 * 1024)
    return SimpleNamespace(free_memory_bytes=free, total_memory_bytes=free)


def _fake_config(num_layers: int = 32):
    return SimpleNamespace(
        num_hidden_layers=num_layers,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        vocab_size=32000,
    )


def _install_config(monkeypatch, cfg) -> list[int]:
    """Install a fake AutoConfig and return a call-counter list."""
    calls: list[int] = []

    class FakeAutoConfig:
        @staticmethod
        def from_pretrained(*a, **k):
            calls.append(1)
            return cfg

    monkeypatch.setattr("distllm.models.partition_planner.AutoConfig", FakeAutoConfig)
    return calls


def _assert_valid_ranges(result: dict[str, tuple[int, int]], total_layers: int, num_nodes: int) -> None:
    assert result, "expected at least one assignment"
    ordered = [result[k] for k in sorted(result)]
    assert ordered[0][0] == 0
    cursor = 0
    for start, end in ordered:
        assert start == cursor, f"gap/overlap before {start}-{end}"
        assert 0 <= start <= end < total_layers, f"invalid range {start}-{end}"
        cursor = end + 1
    assert cursor == total_layers, "ranges must cover every layer"
    if total_layers >= num_nodes:
        assert len(result) == num_nodes
        assert all(end - start + 1 >= 1 for start, end in ordered)
    else:
        assert len(result) == total_layers


# ---------------------------------------------------------------------------
# partition_model_gpu_aware
# ---------------------------------------------------------------------------

class TestGpuAwareAllocator:
    def test_4_layers_3_nodes_vram_1_1_8(self, monkeypatch):
        """Regression: was {'n0': (0,0), 'n1': (1,1), 'n2': (2,4)} (end==4 past total)."""
        _install_config(monkeypatch, _fake_config(4))
        result = partition_model_gpu_aware(
            {"n0": [_gpu(1)], "n1": [_gpu(1)], "n2": [_gpu(8)]},
            "org/m",
            total_layers=4,
        )
        _assert_valid_ranges(result, 4, 3)
        assert result == {"n0": (0, 0), "n1": (1, 1), "n2": (2, 3)}

    def test_2_layers_3_nodes_returns_two_single_layer_ranges(self, monkeypatch):
        """Regression: was {'n0': (0,0), 'n1': (1,1), 'n2': (2,2)} (3 ranges for 2 layers)."""
        _install_config(monkeypatch, _fake_config(2))
        result = partition_model_gpu_aware(
            {"n0": [_gpu(1)], "n1": [_gpu(1)], "n2": [_gpu(1)]},
            "org/m",
            total_layers=2,
        )
        _assert_valid_ranges(result, 2, 3)
        assert len(result) == 2
        assert sorted(result.values()) == [(0, 0), (1, 1)]

    def test_layers_fewer_than_nodes_picks_top_vram_nodes(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(2))
        result = partition_model_gpu_aware(
            {"n0": [_gpu(1)], "n1": [_gpu(8)], "n2": [_gpu(1)]},
            "org/m",
            total_layers=2,
        )
        _assert_valid_ranges(result, 2, 3)
        assert set(result) == {"n1", "n0"}
        assert "n2" not in result
        assert sorted(result.values()) == [(0, 0), (1, 1)]

    def test_high_vram_node_gets_more_layers(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(8))
        result = partition_model_gpu_aware(
            {"a": [_gpu(24)], "b": [_gpu(8)]},
            "org/m",
            total_layers=8,
        )
        _assert_valid_ranges(result, 8, 2)
        size_a = result["a"][1] - result["a"][0] + 1
        size_b = result["b"][1] - result["b"][0] + 1
        assert size_a > size_b
        assert result == {"a": (0, 5), "b": (6, 7)}

    def test_multi_gpu_node_sums_free_memory(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(8))
        result = partition_model_gpu_aware(
            {"a": [_gpu(4), _gpu(4)], "b": [_gpu(2)]},
            "org/m",
            total_layers=8,
        )
        _assert_valid_ranges(result, 8, 2)
        assert result["a"][1] - result["a"][0] + 1 > result["b"][1] - result["b"][0] + 1

    def test_zero_vram_falls_back_to_equal_split(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(4))
        result = partition_model_gpu_aware(
            {"n0": [_gpu(0)], "n1": [_gpu(0)]},
            "org/m",
            total_layers=4,
        )
        _assert_valid_ranges(result, 4, 2)
        assert result == {"n0": (0, 1), "n1": (2, 3)}

    def test_zero_vram_layers_fewer_than_nodes_does_not_raise(self, monkeypatch):
        """Fallback path with layers < nodes must omit nodes, not raise."""
        _install_config(monkeypatch, _fake_config(2))
        result = partition_model_gpu_aware(
            {"n0": [_gpu(0)], "n1": [_gpu(0)], "n2": [_gpu(0)]},
            "org/m",
            total_layers=2,
        )
        _assert_valid_ranges(result, 2, 3)
        assert len(result) == 2

    def test_empty_node_gpus_returns_empty(self, monkeypatch):
        calls = _install_config(monkeypatch, _fake_config(4))
        assert partition_model_gpu_aware({}, "org/m", total_layers=4) == {}
        assert calls == [], "empty node_gpus must not read the model config"

    def test_zero_layers_returns_empty(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(0))
        assert partition_model_gpu_aware({"n0": [_gpu(4)]}, "org/m", total_layers=0) == {}

    def test_autoconfig_failure_falls_back_without_second_fetch(self, monkeypatch):
        """Regression: AutoConfig was called twice (try + _fallback_equal) and the
        second failure propagated raw instead of the logged equal split."""
        calls = {"n": 0}

        class BoomAutoConfig:
            @staticmethod
            def from_pretrained(*a, **k):
                calls["n"] += 1
                raise RuntimeError("config unavailable")

        monkeypatch.setattr("distllm.models.partition_planner.AutoConfig", BoomAutoConfig)
        result = partition_model_gpu_aware(
            {"n0": [_gpu(1)], "n1": [_gpu(8)]},
            "org/m",
            total_layers=4,
        )
        assert calls["n"] == 1, f"AutoConfig fetched {calls['n']} times"
        assert result == {"n0": (0, 1), "n1": (2, 3)}

    def test_profiler_failure_falls_back_to_equal_split(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(4))

        class FailingProfiler:
            def estimate_layer_weights(self, **kwargs):
                raise RuntimeError("profiler boom")

        monkeypatch.setattr("distllm.dist.partition.profiles.GPUProfiler", FailingProfiler)
        result = partition_model_gpu_aware(
            {"n0": [_gpu(1)], "n1": [_gpu(8)]},
            "org/m",
            total_layers=4,
        )
        assert result == {"n0": (0, 1), "n1": (2, 3)}

    def test_deterministic_across_calls(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(16))
        gpus = {"n0": [_gpu(4)], "n1": [_gpu(8)], "n2": [_gpu(24)]}
        first = partition_model_gpu_aware(gpus, "org/m", total_layers=16)
        second = partition_model_gpu_aware(gpus, "org/m", total_layers=16)
        assert first == second

    @pytest.mark.parametrize("seed", [0])
    def test_seeded_fuzz_7b_realistic(self, monkeypatch, seed):
        """32/40/80 layers x 2-8 nodes x VRAM 4-80 GB: all 816 cases valid."""
        _install_config(monkeypatch, _fake_config(32))
        rng = random.Random(seed)
        tiers = (4096, 8192, 24576, 81920)  # MB: 4, 8, 24, 80 GB
        cases = 0
        for total_layers in (32, 40, 80):
            for num_nodes in (2, 3, 4, 6, 8):
                for combo in itertools.product(tiers, repeat=min(num_nodes, 3)):
                    vram_mb = list(combo) + [81920] * (num_nodes - len(combo))
                    rng.shuffle(vram_mb)
                    node_gpus = {f"n{i}": [_gpu(mb / 1024)] for i, mb in enumerate(vram_mb)}
                    result = partition_model_gpu_aware(
                        node_gpus, "org/m", total_layers=total_layers,
                    )
                    _assert_valid_ranges(result, total_layers, num_nodes)
                    cases += 1
        assert cases == 816


# ---------------------------------------------------------------------------
# partition_model_across_nodes
# ---------------------------------------------------------------------------

class TestAcrossNodesAllocator:
    def test_zero_nodes_returns_empty_without_config_read(self, monkeypatch):
        calls = _install_config(monkeypatch, _fake_config(32))
        assert partition_model_across_nodes("org/m", 0) == []
        assert calls == []

    def test_negative_nodes_returns_empty(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(32))
        assert partition_model_across_nodes("org/m", -3) == []

    def test_zero_layers_returns_empty(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(0))
        assert partition_model_across_nodes("org/m", 2) == []

    def test_layers_fewer_than_nodes_omits_zero_layer_nodes(self, monkeypatch):
        """F-142: was [(0,0),(1,1),(2,1),(2,1)] (inverted ranges)."""
        _install_config(monkeypatch, _fake_config(2))
        assert partition_model_across_nodes("org/m", 4) == [(0, 0), (1, 1)]

    def test_divisible_even_split(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(32))
        assert partition_model_across_nodes("org/m", 2) == [(0, 15), (16, 31)]

    def test_non_divisible_remainder_goes_to_earliest_nodes(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(11))
        assert partition_model_across_nodes("org/m", 4) == [
            (0, 2), (3, 5), (6, 8), (9, 10),
        ]

    def test_matches_compute_even_split_sizes(self, monkeypatch):
        from distllm.core.topology_registry import compute_even_split

        _install_config(monkeypatch, _fake_config(10))
        result = partition_model_across_nodes("org/m", 3)
        even = compute_even_split(10, ["a", "b", "c"])
        assert result == [(r.start_layer, r.end_layer) for r in even]

    def test_single_node_gets_all_layers(self, monkeypatch):
        _install_config(monkeypatch, _fake_config(11))
        assert partition_model_across_nodes("org/m", 1) == [(0, 10)]


# ---------------------------------------------------------------------------
# profile_partition_throughput
# ---------------------------------------------------------------------------

class TestProfileThroughputShape:
    def test_returns_six_tuple_entries(self, monkeypatch):
        """Docstring/annotation must match the real 6-tuple return shape."""
        _install_config(monkeypatch, _fake_config(32))
        monkeypatch.setattr(
            "distllm.models.partition_planner.partition_model_across_nodes",
            lambda name, n, trust: [(0, 15), (16, 31)],
        )
        result = profile_partition_throughput("org/m", 2)
        assert len(result) == 2
        for entry in result:
            assert len(entry) == 6
            start, end, throughput, vram_mb, compute_cost, comm_cost = entry
            assert 0 <= start <= end < 32
            assert throughput > 0
        # sorted by throughput descending
        assert result == sorted(result, key=lambda r: r[2], reverse=True)
