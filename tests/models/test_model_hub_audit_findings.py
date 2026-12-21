"""Audit findings after F-033/BUG-2: ModelHub cache-layout consistency.

Follow-up audit of ``src/distllm/models/model_hub.py`` found that the F-033
reclassification ("full snapshots now correctly use cache_dir ... no
behavior change expected") only covered the download call shape.  The
consumer-side methods were never updated to the Hugging Face snapshot
layout that ``snapshot_download(cache_dir=...)`` actually writes:

    {cache_dir}/models--{org}--{name}/snapshots/{commit}/

while ``ModelHub`` cache-hit / lookup / listing / removal all looked at the
legacy path:

    {cache_dir}/{model_name}/{revision}/.manifest

These tests were written red against the defect and are the regression
guards for its fix (``ModelHub._cached_model_path`` recognises both
layouts; ``list_cached``/``remove`` handle the HF snapshot layout;
``_layer_files_present`` rejects zero-byte shards):

* ``test_full_snapshot_download_is_visible_to_is_available_and_resolve``
* ``test_full_snapshot_download_cache_hit_avoids_second_download``
* ``test_list_cached_and_remove_see_full_snapshot``
* ``test_layer_cache_hit_rejects_zero_byte_shard`` (secondary: the
  cache-hit completeness check accepted 0-byte shards, unlike the
  download-time check)

The passing boundary test documents that the shard-set computation is
correct when a layer spans shard boundaries.

The fake ``snapshot_download`` mirrors real ``huggingface_hub`` semantics:
it accepts ``cache_dir`` (not ``local_dir``), stores files under
``models--{org}--{name}/snapshots/<sha>`` and returns that snapshot path.
"""

import json
from pathlib import Path

from distllm.models.model_hub import ModelHub
from distllm.models.safetensors_index import SafetensorsIndex

MODEL = "org/model"
INDX = "model.safetensors.index.json"
SHARD_A = "model-00001-of-00002.safetensors"
SHARD_B = "model-00002-of-00002.safetensors"

WEIGHT_MAP = {
    "model.embed_tokens.weight": SHARD_A,
    "model.layers.0.self_attn.q_proj.weight": SHARD_A,
    "model.layers.5.self_attn.q_proj.weight": SHARD_B,
}


def _install_hf_snapshot_download(monkeypatch):
    """Patch snapshot_download with the real HF cache_dir layout."""
    calls: list[dict] = []

    def fake_snapshot_download(
        repo_id,
        revision=None,
        token=None,
        cache_dir=None,
        allow_patterns=None,
        resume_download=True,
        **kwargs,
    ):
        calls.append(
            {
                "repo_id": repo_id,
                "revision": revision,
                "cache_dir": cache_dir,
                "allow_patterns": allow_patterns,
            }
        )
        # HuggingFace stores snapshots under models--org--name/snapshots/<sha>
        # and returns the snapshot directory path.
        commit = "a" * 40
        snapshot_dir = (
            Path(cache_dir)
            / ("models--" + repo_id.replace("/", "--"))
            / "snapshots"
            / commit
        )
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        (snapshot_dir / "config.json").write_text("{}")
        return str(snapshot_dir)

    monkeypatch.setattr(
        "distllm.models.model_hub.snapshot_download", fake_snapshot_download
    )
    monkeypatch.setattr("distllm.models.model_hub.HAS_HF_HUB", True)
    return calls


def _install_layer_downloads(monkeypatch, weight_map):
    """Patch the sharded-download boundary (index lookup + hf_hub_download)."""
    calls: list[str] = []

    def fake_hf_hub_download(
        repo_id, filename, revision=None, token=None, local_dir=None, **kwargs
    ):
        assert local_dir is not None
        calls.append(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename == INDX:
            target.write_text(
                json.dumps(
                    {"weight_map": weight_map, "metadata": {"total_size": 4096}}
                )
            )
        else:
            target.write_bytes(b"fake-safetensors-payload")
        return str(target)

    index = SafetensorsIndex(
        {"weight_map": dict(weight_map), "metadata": {"total_size": 4096}}
    )
    monkeypatch.setattr(
        "distllm.models.safetensors_index.SafetensorsIndex.from_hub",
        lambda *a, **k: index,
    )
    monkeypatch.setattr(
        "distllm.models.model_hub.hf_hub_download", fake_hf_hub_download
    )
    monkeypatch.setattr("distllm.models.model_hub.HAS_HF_HUB", True)
    return calls


def test_full_snapshot_download_is_visible_to_is_available_and_resolve(
    tmp_path, monkeypatch
):
    """F-033 live: download() writes HF layout, is_available/resolve look elsewhere."""
    _install_hf_snapshot_download(monkeypatch)
    hub = ModelHub(cache_dir=str(tmp_path / "cache"))

    path = hub.download(MODEL)

    assert Path(path).is_dir()
    assert hub.is_available(MODEL) is True, (
        "download() wrote a HF snapshot, but is_available() checks the legacy "
        "{cache_dir}/{model_name}/{revision}/.manifest path"
    )
    assert hub.resolve(MODEL, offline_mode=True) == path


def test_full_snapshot_download_cache_hit_avoids_second_download(
    tmp_path, monkeypatch
):
    """F-033 live: repeated download() never hits the cache for real HF layout."""
    calls = _install_hf_snapshot_download(monkeypatch)
    hub = ModelHub(cache_dir=str(tmp_path / "cache"))

    hub.download(MODEL)
    assert len(calls) == 1

    hub.download(MODEL)

    assert len(calls) == 1, (
        "second download() re-ran snapshot_download because the cache-hit "
        "check does not look at models--org--name/snapshots/<sha>"
    )


def test_list_cached_and_remove_see_full_snapshot(tmp_path, monkeypatch):
    """F-033 live: list_cached() cannot see snapshots and remove() cannot delete."""
    _install_hf_snapshot_download(monkeypatch)
    hub = ModelHub(cache_dir=str(tmp_path / "cache"))

    path = hub.download(MODEL)

    assert [m.model_id for m in hub.list_cached()] == [MODEL]
    assert hub.remove(MODEL) is True
    assert not Path(path).exists()


def test_layer_cache_hit_rejects_zero_byte_shard(tmp_path, monkeypatch):
    """Secondary bug: _layer_files_present() accepts a 0-byte shard as cached.

    download_layer_subset()'s completeness verification treats a zero-byte
    shard as missing (lines 238-243), but the cache-hit helper only checks
    is_file() (lines 315-329), so a truncated cache is returned as valid.
    """
    calls = _install_layer_downloads(monkeypatch, WEIGHT_MAP)
    hub = ModelHub(cache_dir=str(tmp_path / "cache"))

    path = hub.download_layer_subset(MODEL, 0, 1)
    shard = Path(path) / SHARD_A
    assert shard.stat().st_size > 0

    shard.write_bytes(b"")  # corrupt the cached shard after the manifest exists
    calls.clear()

    hub.download_layer_subset(MODEL, 0, 1)

    assert SHARD_A in calls, (
        "download_layer_subset() returned a cache directory whose shard is "
        "0 bytes; cache-hit validation does not check file size"
    )
    assert shard.stat().st_size > 0


BOUNDARY_WEIGHT_MAP = {
    "model.embed_tokens.weight": "model-00001-of-00003.safetensors",
    "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
    # layer 1 is split across two shard files (attention in 1, mlp in 2)
    "model.layers.1.self_attn.q_proj.weight": "model-00001-of-00003.safetensors",
    "model.layers.1.mlp.down_proj.weight": "model-00002-of-00003.safetensors",
    "model.layers.5.mlp.down_proj.weight": "model-00003-of-00003.safetensors",
}


def test_layer_spanning_shard_boundary_downloads_all_contributing_shards(
    tmp_path, monkeypatch
):
    """Positive check: all shards contributing to a layer range are fetched."""
    calls = _install_layer_downloads(monkeypatch, BOUNDARY_WEIGHT_MAP)
    hub = ModelHub(cache_dir=str(tmp_path / "cache"))

    path = hub.download_layer_subset(MODEL, 0, 1)

    assert set(calls) == {
        INDX,
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
    }
    assert (Path(path) / "model-00001-of-00003.safetensors").is_file()
    assert (Path(path) / "model-00002-of-00003.safetensors").is_file()
    assert not (Path(path) / "model-00003-of-00003.safetensors").exists()
