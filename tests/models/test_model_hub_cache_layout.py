"""F-033: prove the sharded layer-subset path resolves from ``local_dir``.

Register item F-033 ("ModelHub cache-layout mismatch") conflated two
deliberate Hugging Face download shapes in ``distllm.models.model_hub``:

* full-model downloads pass ``cache_dir=str(self.cache_dir)`` to
  ``snapshot_download`` -- the standard HF cache layout
  (``models--{org}--{name}/snapshots/{rev}/...``), resumable and shared;
* layer-subset downloads pass ``local_dir=str(layer_subdir)`` to
  ``hf_hub_download`` -- so the subset lands at the exact directory the
  method returns.

This test pins the second half of that split (complementing
``test_model_hub_layer_subset_f-054.py``, which pins the returned
directory's contents): ``download_layer_subset`` must request every
file (index + needed shards) with ``local_dir`` equal to the layer
subdir -- never a ``cache_dir`` snapshot path -- the returned path must
be that same subdir, and the files must physically resolve there and
via ``SafetensorsIndex.from_cache`` after the mocked download.

Boundary notes: ``hf_hub_download`` is patched at
``distllm.models.model_hub.hf_hub_download`` (the name imported at module
top), and ``SafetensorsIndex.from_hub`` is stubbed with a real parsed
index so no network is touched. The stub mirrors HF's ``local_dir``
semantics: it writes ``Path(local_dir) / filename``.
"""

import json
from pathlib import Path

import pytest

from distllm.models.model_hub import ModelHub
from distllm.models.safetensors_index import SafetensorsIndex

MODEL = "org/model"
INDX = "model.safetensors.index.json"
SHARD_A = "model-00001-of-00002.safetensors"
SHARD_B = "model-00002-of-00002.safetensors"

# Shard A: embeddings + layer 0. Shard B: layer 5 only (must not download).
WEIGHT_MAP = {
    "model.embed_tokens.weight": SHARD_A,
    "model.layers.0.self_attn.q_proj.weight": SHARD_A,
    "model.layers.5.self_attn.q_proj.weight": SHARD_B,
}
PAYLOAD = b"fake-safetensors-payload"


def test_layer_subset_resolves_from_local_dir(tmp_path, monkeypatch):
    recorded: list[dict] = []

    def fake_hf_hub_download(repo_id, filename, revision=None, token=None,
                             local_dir=None, cache_dir=None):
        recorded.append({
            "repo_id": repo_id, "filename": filename,
            "revision": revision, "token": token,
            "local_dir": local_dir, "cache_dir": cache_dir,
        })
        # F-033 contract under test: layer downloads use local_dir, not
        # the shared HF cache (which has no stable path to return).
        assert local_dir is not None, (
            f"{filename!r} requested without local_dir; it would land in "
            f"the HF cache, not the returned layer dir"
        )
        assert cache_dir is None
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if filename == INDX:
            # Real JSON so SafetensorsIndex.from_cache can re-parse it.
            target.write_text(json.dumps(
                {"weight_map": dict(WEIGHT_MAP),
                 "metadata": {"total_size": 4096}}))
        else:
            target.write_bytes(PAYLOAD)
        return str(target)

    index = SafetensorsIndex(
        {"weight_map": dict(WEIGHT_MAP), "metadata": {"total_size": 4096}}
    )
    monkeypatch.setattr(
        "distllm.models.safetensors_index.SafetensorsIndex.from_hub",
        classmethod(lambda cls, *a, **k: index),
    )
    monkeypatch.setattr(
        "distllm.models.model_hub.hf_hub_download", fake_hf_hub_download
    )
    monkeypatch.setattr("distllm.models.model_hub.HAS_HF_HUB", True)

    hub = ModelHub(cache_dir=str(tmp_path / "cache"))
    layer_subdir = hub.cache_dir / MODEL / "main" / "layers_0_1"

    returned = hub.download_layer_subset(MODEL, 0, 1)

    # The returned path IS the local_dir requested for every file.
    assert returned == str(layer_subdir)
    requested = {c["filename"]: c for c in recorded}
    assert set(requested) == {INDX, SHARD_A}
    for call in recorded:
        assert call["repo_id"] == MODEL
        assert call["local_dir"] == str(layer_subdir)

    # The returned/local path logic resolves from local_dir afterwards.
    assert (layer_subdir / INDX).is_file()
    assert (layer_subdir / SHARD_A).is_file()
    assert (layer_subdir / SHARD_A).stat().st_size > 0
    assert not (layer_subdir / SHARD_B).exists()
    resolved = SafetensorsIndex.from_cache(returned)
    assert resolved is not None
    assert resolved.get_shards_for_layer_range(0, 1) == {INDX, SHARD_A}

    # And it stays resolvable on the cache-hit path (manifest + files).
    assert hub.resolve_layer_subset(MODEL, 0, 1) == str(layer_subdir)
    assert (layer_subdir / ".layer_manifest").is_file()
    manifest = json.loads((layer_subdir / ".layer_manifest").read_text())
    assert manifest["shard_files"] == sorted([INDX, SHARD_A])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
