"""Geometry-integrity tests for ``distllm tune cache`` / ``tune quantize``.

Defect: sizing was a hardcoded name-pattern guess. SmolLM-135M, gpt2, a
nonexistent model, and the string "bar" all printed identical numbers
(3.5 GB INT4 weights, 524,288 B/token, 37,068 tokens); only a name containing
"llama-70b" changed anything. ``tune quantize`` reported "Size: 14.0 GB
(fp16) / Layers: 32" for the same inputs and exited 0 even for fake names.

Pinned contract:

* geometry is parsed from the model's real config.json in the local HF cache;
* an unresolvable model exits nonzero with a clear message — never invented
  numbers;
* a local model directory or config.json path works via ``--model``;
* cached SmolLM-135M reports hidden_size=576, num_hidden_layers=30,
  kv_heads=3, head_dim=64 (its actual HF config).

No network access: the synthetic-cache tests build an HF cache tree in
tmp_path; the real-model tests skip when the repo cache is absent.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from distllm.cli.tune import (
    ModelGeometryError,
    resolve_model_geometry,
    run_tune_cache,
    run_tune_quantize,
)


def _make_cache_entry(root: Path, repo: str, config: dict, *, safetensors=None):
    """Create <root>/hub/models--org--name/snapshots/<sha>/config.json."""
    repo_dir = root / "hub" / ("models--" + repo.replace("/", "--"))
    snap = repo_dir / "snapshots" / "deadbeef"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text("deadbeef", encoding="utf-8")
    if safetensors is not None:
        # Minimal safetensors file: 8-byte little-endian header length,
        # JSON header mapping tensor name -> {dtype, shape, data_offsets}.
        header = {
            name: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]}
            for name, shape in safetensors.items()
        }
        blob = json.dumps(header).encode()
        (snap / "model.safetensors").write_bytes(
            struct.pack("<Q", len(blob)) + blob
        )
    return snap


TINY_CONFIG = {
    "model_type": "llama",
    "hidden_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "intermediate_size": 352,
    "vocab_size": 1000,
    "torch_dtype": "bfloat16",
}


class TestUnknownModelFails:
    def test_fake_model_name_raises(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HOME", str(tmp_path))  # empty cache
        with pytest.raises(ModelGeometryError):
            resolve_model_geometry("definitely-not-a-real-model-xyz/foo")

    def test_tune_cache_fake_model_exits_nonzero(self, monkeypatch):
        console = MagicMock()
        with pytest.raises(SystemExit) as exc:
            run_tune_cache(
                model="definitely-not-a-real-model-xyz/foo",
                gpu_memory_gb=24.0,
                concurrency=10,
                output=None,
                console=console,
            )
        assert exc.value.code == 1
        printed = " ".join(
            str(c.args[0]) for c in console.print.call_args_list if c.args
        )
        assert "Cannot resolve model geometry" in printed
        # The old behavior printed invented numbers; the fixed path must not.
        assert "524,288" not in printed
        assert "37,068" not in printed
        assert "Model weights" not in printed

    def test_tune_cache_nonsense_name_exits_nonzero(self):
        console = MagicMock()
        with pytest.raises(SystemExit) as exc:
            run_tune_cache(
                model="bar", gpu_memory_gb=24.0, concurrency=4,
                output=None, console=console,
            )
        assert exc.value.code == 1

    def test_tune_quantize_fake_model_exits_nonzero(self):
        # Geometry is resolved before GPU profiling, so this fails the same
        # way on GPU-less machines.
        console = MagicMock()
        with pytest.raises(SystemExit) as exc:
            run_tune_quantize(
                model="definitely-not-a-real-model-xyz/foo",
                nodes=2,
                max_quality_loss=0.05,
                prefer_speed=False,
                require_calibration=False,
                output=None,
                benchmark=False,
                json_output=False,
                console=console,
            )
        assert exc.value.code == 1
        printed = " ".join(
            str(c.args[0]) for c in console.print.call_args_list if c.args
        )
        assert "Cannot resolve model geometry" in printed
        assert "14.0 GB" not in printed


class TestSyntheticCache:
    """Hermetic: a fake HF cache tree built in tmp_path, no network."""

    def test_geometry_from_config_and_exact_params(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        _make_cache_entry(
            tmp_path, "acme/tinyllm", TINY_CONFIG,
            safetensors={
                "model.embed_tokens.weight": [1000, 128],
                "model.layers.0.mlp.down_proj.weight": [128, 352],
            },
        )
        g = resolve_model_geometry("acme/tinyllm")
        assert g.hidden_size == 128
        assert g.num_hidden_layers == 4
        assert g.num_attention_heads == 8
        assert g.num_key_value_heads == 2
        assert g.head_dim == 16
        assert g.params_exact is True
        assert g.num_params == 1000 * 128 + 128 * 352
        # KV per token = 2 * 4 layers * 2 kv_heads * 16 head_dim * 2 bytes
        assert g.kv_bytes_per_token("float16") == 512

    def test_geometry_estimates_params_without_safetensors(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        _make_cache_entry(tmp_path, "acme/tinyllm", TINY_CONFIG)
        g = resolve_model_geometry("acme/tinyllm")
        assert g.params_exact is False
        # llama layout, tie_word_embeddings unset -> untied:
        # emb 2*1000*128; per layer:
        #   attn q+o: 2*128*8*16, attn k+v: 2*128*2*16, norms 2*128,
        #   mlp 3*128*352
        # plus the final norm after the last block (one hidden_size), which the
        # formula used to omit — it under-counted every model by exactly that.
        attn = 2 * 128 * 8 * 16 + 2 * 128 * 2 * 16
        expected = 2 * 1000 * 128 + 4 * (attn + 2 * 128 + 3 * 128 * 352) + 128
        assert g.num_params == expected

    def test_tune_cache_uses_synthetic_geometry(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        _make_cache_entry(tmp_path, "acme/tinyllm", TINY_CONFIG)
        out = tmp_path / "cache.json"
        console = MagicMock()
        run_tune_cache(
            model="acme/tinyllm", gpu_memory_gb=24.0, concurrency=4,
            output=str(out), console=console,
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        geo = data["model_geometry"]
        assert geo["hidden_size"] == 128
        assert geo["num_hidden_layers"] == 4
        assert geo["num_key_value_heads"] == 2
        assert data["kv_per_token_bytes"]["fp16"] == 512
        assert data["kv_per_token_bytes"]["int8"] == 256
        assert data["kv_per_token_bytes"]["int4"] == 128
        # INT4 weights = params * 0.5 bytes
        assert data["model_weights_int4_gb"] == round(
            geo["num_params"] * 0.5 / 1024**3, 2
        )

    def test_local_model_directory_escape_hatch(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
        model_dir = tmp_path / "my-model"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps(TINY_CONFIG), encoding="utf-8"
        )
        g = resolve_model_geometry(str(model_dir))
        assert g.hidden_size == 128

    def test_local_config_json_path_escape_hatch(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HF_HOME", str(tmp_path / "empty"))
        cfg_path = tmp_path / "somewhere" / "config.json"
        cfg_path.parent.mkdir()
        cfg_path.write_text(json.dumps(TINY_CONFIG), encoding="utf-8")
        g = resolve_model_geometry(str(cfg_path))
        assert g.num_hidden_layers == 4

    def test_config_missing_dimensions_fails(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.setenv("HF_HOME", str(tmp_path))
        _make_cache_entry(tmp_path, "acme/broken", {"model_type": "llama"})
        with pytest.raises(ModelGeometryError, match="missing the dimensions"):
            resolve_model_geometry("acme/broken")


def _repo_smollm_config() -> Path | None:
    """Find SmolLM-135M's config.json in an ancestor repo-local .hf_cache.

    Mirrors the resolver's ancestor walk: in a git worktree the cache lives
    under the main checkout (e.g. D:/distributed-llm/.hf_cache).
    """
    here = Path(__file__).resolve()
    for parent in (here.parent, *here.parents):
        snaps = (
            parent / ".hf_cache" / "hub"
            / "models--HuggingFaceTB--SmolLM-135M" / "snapshots"
        )
        if snaps.is_dir():
            found = sorted(snaps.glob("*/config.json"))
            if found:
                return found[0]
    return None


@pytest.mark.skipif(
    _repo_smollm_config() is None,
    reason="SmolLM-135M is not present in the repo .hf_cache (offline/CI)",
)
class TestRealCachedSmolLM:
    """Assert against the model's actual shipped config.json values."""

    def test_geometry_matches_shipped_config(self, monkeypatch):
        # Force resolution through the repo-local cache: clear env overrides
        # so the ancestor .hf_cache walk finds D:/distributed-llm/.hf_cache.
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        cfg = json.loads(_repo_smollm_config().read_text(encoding="utf-8"))
        g = resolve_model_geometry("HuggingFaceTB/SmolLM-135M")
        assert g.hidden_size == cfg["hidden_size"] == 576
        assert g.num_hidden_layers == cfg["num_hidden_layers"] == 30
        assert g.num_key_value_heads == cfg["num_key_value_heads"] == 3
        assert g.head_dim == cfg["hidden_size"] // cfg["num_attention_heads"] == 64
        # KV per token: 2 * 30 * 3 * 64 * 2 bytes = 23,040
        assert g.kv_bytes_per_token("float16") == 23040

    def test_tune_cache_reports_real_numbers(self, monkeypatch, tmp_path):
        monkeypatch.delenv("HF_HUB_CACHE", raising=False)
        monkeypatch.delenv("HF_HOME", raising=False)
        out = tmp_path / "smollm-cache.json"
        console = MagicMock()
        run_tune_cache(
            model="HuggingFaceTB/SmolLM-135M", gpu_memory_gb=24.0,
            concurrency=10, output=str(out), console=console,
        )
        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["model_geometry"]["hidden_size"] == 576
        assert data["model_geometry"]["num_hidden_layers"] == 30
        assert data["kv_per_token_bytes"]["fp16"] == 23040
        # 134,515,008 params (safetensors header sum) at INT4 = 0.06 GB
        assert data["model_geometry"]["num_params"] == 134_515_008
        assert data["model_weights_int4_gb"] == 0.06
