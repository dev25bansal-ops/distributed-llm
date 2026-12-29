"""Missing model stages must fail before any partial-model inference."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

from distllm.api.api_state import g
from distllm.api.routes import health
from distllm.api.server import app
from distllm.core.api_key_store import reset_api_key_store
from distllm.dist.pipeline.orchestrator import PipelineOrchestrator


@pytest.fixture
def pipeline():
    pipeline = PipelineOrchestrator(total_layers=8)
    for name, start, end in [("entry", 0, 1), ("middle", 2, 5), ("tail", 6, 7)]:
        pipeline.register_node(name, "127.0.0.1", 50051, start, end)
        pipeline.get_node(name).client = MagicMock()
    return pipeline


@pytest.mark.parametrize("missing", ["entry", "middle", "tail"])
@pytest.mark.parametrize("redundancy", [1, 2])
def test_missing_stage_rejected_before_forward(pipeline, missing, redundancy):
    pipeline._redundancy = redundancy
    pipeline.mark_node_unhealthy(missing)
    with pytest.raises(RuntimeError, match="not serving|missing model layers"):
        pipeline.run_pipeline(torch.tensor([[1, 2]]), {}, "request")
    for node in pipeline.nodes.values():
        node.client.forward.assert_not_called()


@pytest.mark.asyncio
async def test_microbatch_rejects_missing_tail(pipeline):
    pipeline.mark_node_unhealthy("tail")
    with pytest.raises(RuntimeError, match="missing model layers 6-7"):
        await pipeline.run_pipeline_microbatched(torch.tensor([[1, 2]]), {}, "request")
    for node in pipeline.nodes.values():
        node.client.forward.assert_not_called()


def test_unregister_tail_retains_model_extent(pipeline):
    pipeline.unregister_node("tail")
    assert pipeline.total_layers == 8
    with pytest.raises(RuntimeError, match="missing model layers 6-7"):
        pipeline.validate_serving_topology()


def test_declared_extent_known_from_first_worker():
    pipeline = PipelineOrchestrator()
    pipeline.register_node("entry", "127.0.0.1", 50051, 0, 3, total_layers=8)
    with pytest.raises(RuntimeError, match="missing model layers 4-7"):
        pipeline.validate_serving_topology()


def test_drained_stage_unavailable_then_recovers(pipeline):
    resource = MagicMock()
    resource.get_draining_nodes.return_value = ["middle"]
    pipeline._resource_mgr = resource
    with pytest.raises(RuntimeError, match="missing model layers 2-5"):
        pipeline.validate_serving_topology()
    resource.get_draining_nodes.return_value = []
    assert len(pipeline.validate_serving_topology()) == 3


def test_same_range_replica_keeps_coverage(pipeline):
    pipeline.register_node("backup", "127.0.0.1", 50052, 6, 7)
    pipeline.mark_node_unhealthy("tail")
    assert {n.node_id for n in pipeline.validate_serving_topology()} == {"entry", "middle", "backup"}


@pytest.fixture
def unavailable_api(monkeypatch, pipeline):
    monkeypatch.setenv("API_KEY", "topology-regression-key")
    reset_api_key_store()
    coord = SimpleNamespace(
        _pipeline=pipeline, local_partitioner=None, _shutting_down=False,
        nodes={}, health_check=lambda: {}, scheduler=None,
    )
    original = g.coordinator
    g.coordinator = coord
    monkeypatch.setattr(health, "_get_health_plugin", lambda: None)
    pipeline.mark_node_unhealthy("tail")
    yield TestClient(app, headers={"Authorization": "Bearer topology-regression-key"}), coord
    g.coordinator = original
    reset_api_key_store()


@pytest.mark.parametrize("path", ["/ready", "/v1/health/readiness", "/readyz"])
def test_readiness_requires_full_coverage(unavailable_api, path):
    client, coord = unavailable_api
    response = client.get(path)
    assert response.status_code == 503
    assert "missing model layers 6-7" in response.text
    coord._pipeline.mark_node_healthy("tail")
    assert client.get(path).status_code == 200


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_generation_returns_503_before_headers(unavailable_api, path, stream):
    client, _ = unavailable_api
    payload = {"messages": [{"role": "user", "content": "hi"}]} if "/chat/" in path else {"prompt": "hi"}
    response = client.post(path, json={**payload, "stream": stream})
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")
    assert "missing model layers 6-7" in response.text


def test_empty_distributed_cluster_unready(unavailable_api):
    client, coord = unavailable_api
    coord._pipeline = PipelineOrchestrator()
    assert client.get("/ready").status_code == 503
    coord.local_partitioner = object()
    assert client.get("/ready").status_code == 200


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_startup_refusals_do_not_block_cluster_recovery(unavailable_api, path):
    from distllm.api.circuit_breaker_middleware import CircuitState, get_circuit_breaker

    client, coord = unavailable_api
    breaker = get_circuit_breaker()
    payload = {"messages": [{"role": "user", "content": "hi"}]} if "/chat/" in path else {"prompt": "hi"}
    for _ in range(breaker._threshold + 1):
        for stream in (False, True):
            response = client.post(path, json={**payload, "stream": stream})
            assert response.status_code == 503
            assert "missing model layers 6-7" in response.text
        for probe in ("/ready", "/readyz", "/v1/health/readiness"):
            assert client.get(probe).status_code == 503
    assert breaker.state == CircuitState.CLOSED
    assert breaker.stats()["failures"] == 0
    coord._pipeline.mark_node_healthy("tail")
    assert client.get("/ready").status_code == 200


def test_plugin_cannot_override_missing_stage(unavailable_api, monkeypatch):
    client, coord = unavailable_api
    plugin = MagicMock()
    plugin.readiness.return_value = ({"status": "ready"}, 200)
    monkeypatch.setattr(health, "_get_health_plugin", lambda: plugin)
    assert client.get("/readyz").status_code == 503
    plugin.readiness.assert_not_called()
    coord._pipeline.mark_node_healthy("tail")
    assert client.get("/readyz").status_code == 200
