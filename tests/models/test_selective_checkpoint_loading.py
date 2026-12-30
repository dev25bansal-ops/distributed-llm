"""Use real tiny checkpoints to check layer extraction without a full weight load."""
from __future__ import annotations

import pytest
import safetensors
import torch
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from distllm.models.partitioner import ModelPartitioner


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("hub", [False, True])
def test_selective_checkpoint_preserves_weights_dtype_and_logits(monkeypatch, tmp_path, sharded, tied, hub):
    torch.manual_seed(12)
    config = Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied,
    )
    model = Qwen2ForCausalLM(config).half().eval()
    model.save_pretrained(tmp_path, safe_serialization=True, max_shard_size="1KB" if sharded else "1GB")
    revision = "a" * 40
    cache = str(tmp_path / "hub-cache")
    monkeypatch.setenv("DISTLLM_MODEL_REVISION", revision)
    downloads = []

    def download(*, repo_id, filename, revision, cache_dir):
        from huggingface_hub.errors import EntryNotFoundError

        assert repo_id == "org/model"
        assert revision == "a" * 40
        assert cache_dir == cache
        downloads.append(filename)
        path = tmp_path / filename
        if not path.is_file():
            raise EntryNotFoundError(filename)
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    if hub:
        monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    loaded_keys = []
    real_safe_open = safetensors.safe_open

    class TrackedFile:
        def __init__(self, *args, **kwargs):
            self.file = real_safe_open(*args, **kwargs)

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def keys(self):
            return self.file.keys()

        def get_tensor(self, key):
            loaded_keys.append(key)
            return self.file.get_tensor(key)

    monkeypatch.setattr(safetensors, "safe_open", TrackedFile)

    def refuse_full_load(*args, **kwargs):
        pytest.fail("A safetensors layer subset must not materialize the full checkpoint")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", refuse_full_load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    stages = []
    for start, end in ((0, 1), (2, 3)):
        from distllm.models.safetensors_index import SafetensorsIndex

        loaded_keys.clear()
        downloads.clear()
        part = ModelPartitioner("org/model" if hub else str(tmp_path), device="cpu", dtype="float32", cache_dir=cache)
        part.load_layer_subset(start, end, 4)
        assert loaded_keys
        assert all(
            (index := SafetensorsIndex.get_layer_number(key)) is None or start <= index <= end
            for key in loaded_keys
        )
        assert {SafetensorsIndex.get_layer_number(key) for key in loaded_keys} - {None} == {start, end}
        if hub and sharded:
            index = SafetensorsIndex.from_cache(tmp_path)
            assert set(downloads) == index.get_shards_for_layer_range(start, end)
        if not hub:
            assert downloads == []
        assert part.assigned_layers == list(range(start, end + 1))
        assert len(part.layers) == 2
        for index, layer in enumerate(part.layers, start):
            expected = model.model.layers[index].state_dict()
            for name, value in layer.state_dict().items():
                assert value.dtype == torch.float32
                assert torch.equal(value, expected[name].float())
        assert (part.embed_tokens is not None) == (start == 0)
        assert (part.lm_head is not None) == (end == 3)
        stages.append(part)
    model.float()
    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        expected = model(ids).logits
        hidden = stages[0].embed_input(ids)
        hidden, _ = stages[0].forward(hidden)
        hidden, _ = stages[1].forward(hidden)
        actual = stages[1].get_logits(hidden)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)


def test_incomplete_selected_weights_cannot_report_success(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    config = Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False,
    )
    model = Qwen2ForCausalLM(config)
    weights = dict(model.state_dict())
    del weights["model.layers.0.self_attn.q_proj.weight"]
    save_file(weights, str(tmp_path / "model.safetensors"))
    part = ModelPartitioner(str(tmp_path), device="cpu", dtype="float32")
    part.config = config
    assert part._try_load_selective(0, 1, 4, "cpu", torch.float32, False) is False


def test_quantized_request_uses_quantization_aware_loader(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from distllm.models import partitioner

    config = Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2,
    )
    model = Qwen2ForCausalLM(config)
    monkeypatch.setattr(AutoConfig, "from_pretrained", lambda *args, **kwargs: config)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: object())
    quantization = object()
    monkeypatch.setattr(partitioner, "build_quantization_config", lambda config: quantization)
    calls = []

    def load(*args, **kwargs):
        calls.append(kwargs)
        return model

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", load)
    part = ModelPartitioner(str(tmp_path), device="cpu", quantization_config=SimpleNamespace(method="bnb_8bit"))
    monkeypatch.setattr(part, "_try_load_selective", lambda *args: pytest.fail("Dense loader bypassed requested quantization"))
    part.load_layer_subset(0, 1, 4)
    assert calls[0]["quantization_config"] is quantization
    assert part.assigned_layers == [0, 1]
