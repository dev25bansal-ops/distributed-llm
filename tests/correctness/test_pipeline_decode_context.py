"""A decode step must retain the prompt when a stage returns no KV state."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from distllm.core.inference_engine import InferenceEngine
from distllm.core.strategies.distributed import DistributedStrategy
from distllm.core.token_generator import TokenGenerator
from distllm.dist.pipeline.decode import pipeline_decode_input


class PrefixTokenizer:
    eos_token_id = 99

    def encode(self, prompt, **kwargs):
        return torch.tensor([[1, 2]])

    def decode(self, ids, **kwargs):
        if isinstance(ids, int):
            ids = [ids]
        return "".join(chr(64 + int(token)) for token in ids)


class PrefixPipeline:
    """Context-sensitive stage that deliberately returns no reusable cache."""

    def __init__(self):
        self.inputs = []

    def create_node_kv_caches(self):
        return {"first": None, "last": None}

    def run_pipeline(self, input_ids, node_kv_caches, request_id):
        self.inputs.append(input_ids.clone())
        # Correct prefix [1,2] -> 3, [1,2,3] -> 4, ... . A decode with
        # only the latest token would instead predict 2 and lose context.
        logits = torch.full((1, input_ids.shape[1], 16), -100.0)
        logits[:, -1, input_ids.shape[1] + 1] = 100.0
        return logits


@pytest.fixture
def engine():
    tokenizer, pipeline = PrefixTokenizer(), PrefixPipeline()
    return SimpleNamespace(
        tokenizer=tokenizer, _pipeline=pipeline, _node_order=["first", "last"],
        _token_gen=TokenGenerator(tokenizer), _reputation=None,
        _recovery_manager=None, _straggler_detector=None,
    )


def assert_full_prefixes(pipeline):
    assert [ids.tolist() for ids in pipeline.inputs] == [
        [[1, 2]], [[1, 2, 3]], [[1, 2, 3, 4]],
    ]


def test_non_streaming_decode_without_cache_keeps_context(engine):
    result = InferenceEngine._generate_distributed(engine, "prompt", 3, 0, 1, 0)
    assert result == "CDE"
    assert_full_prefixes(engine._pipeline)


def test_strategy_stream_without_cache_keeps_context(engine):
    with ThreadPoolExecutor(max_workers=1) as pool:
        engine._stream_pool = pool
        result = "".join(DistributedStrategy(engine).generate_stream("prompt", 3, 0, 1, 0))
    assert result == "CDE"
    assert_full_prefixes(engine._pipeline)


@pytest.mark.asyncio
async def test_api_stream_without_cache_keeps_context(engine, monkeypatch):
    from distllm.api import streaming
    coord = SimpleNamespace(
        tokenizer=engine.tokenizer, local_partitioner=None,
        node_order=engine._node_order, _pipeline=engine._pipeline,
    )
    monkeypatch.setattr(streaming.g, "coordinator", coord)
    monkeypatch.setattr(streaming, "_get_token_gen", lambda: engine._token_gen)
    result = "".join([text async for text, _, _ in streaming._generate_tokens(
        "prompt", "test-context", 3, 0, 1, 0,
    )])
    assert result == "CDE"
    assert_full_prefixes(engine._pipeline)


def test_partial_cache_recomputes_all_stages_consistently():
    prefix = torch.tensor([[1, 2, 3]])
    caches = {"first": [("key", "value")], "last": None}
    assert pipeline_decode_input(prefix, caches) is prefix
    assert caches == {"first": None, "last": None}


def test_complete_cache_allows_single_token_decode():
    prefix = torch.tensor([[1, 2, 3]])
    caches = {"first": [("key", "value")], "last": [("key", "value")]}
    assert pipeline_decode_input(prefix, caches).tolist() == [[3]]
    assert all(caches.values())
