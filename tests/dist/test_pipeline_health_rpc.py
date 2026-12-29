"""Exercise pipeline health authentication over a real loopback gRPC channel."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import grpc
import pytest

from distllm.dist import node_pb2, node_pb2_grpc
from distllm.dist.node_service import NodeServicer
from distllm.dist.pipeline.orchestrator import PipelineOrchestrator


@pytest.mark.parametrize("source", ["argument", "environment", "node_override"])
def test_registered_node_health_inherits_cluster_credentials(monkeypatch, source):
    key = "health-rpc-test-secret"
    monkeypatch.delenv("DISTLLM_CLUSTER_KEY", raising=False)
    # A CPU worker must stay healthy even on a host with a broken GPU
    # driver. Its health and profile must not query that unrelated device.
    monkeypatch.setattr("distllm.dist.node_service.torch.cuda.is_available", lambda: True)
    def broken_gpu(*args, **kwargs):
        raise AssertionError("CPU worker queried CUDA properties")
    monkeypatch.setattr("distllm.dist.node_service.torch.cuda.get_device_properties", broken_gpu)
    worker = SimpleNamespace(
        node_id="health-worker", start_layer=0, end_layer=1,
        total_layers=2, partitioner=None, device="cpu",
    )
    server = grpc.server(ThreadPoolExecutor(max_workers=1))
    node_pb2_grpc.add_NodeServiceServicer_to_server(
        NodeServicer(worker, cluster_key=key), server,
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        if source == "environment":
            monkeypatch.setenv("DISTLLM_CLUSTER_KEY", key)
        pipeline = PipelineOrchestrator(
            cluster_key=key if source == "argument" else None,
        )
        node_options = {"cluster_key": key} if source == "node_override" else {}
        # The registrar explicitly passes None when there is no per-node key.
        pipeline.register_node(
            worker.node_id, "127.0.0.1", port, 0, 1,
            **{"cluster_key": None, **node_options},
        )
        node = pipeline.nodes[worker.node_id]
        with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
            grpc.channel_ready_future(channel).result(timeout=5)
            node.client = SimpleNamespace(stub=node_pb2_grpc.NodeServiceStub(channel))
            assert node.health_check() is True
            assert node.is_healthy is True
            assert node.last_health_time > 0
            profile = node.client.stub.Profile(node_pb2.ProfileRequest(cluster_key=key), timeout=5)
            assert profile.node_id == worker.node_id
            assert profile.gpu_name == "cpu"
            for invalid_key in (None, "incorrect-secret"):
                node.cluster_key = invalid_key
                assert node.health_check() is False
                assert node.is_healthy is False
    finally:
        server.stop(0).wait(timeout=5)


def test_health_failure_returns_valid_unhealthy_proto(monkeypatch):
    worker = SimpleNamespace(device="cpu")  # no node metadata: simulate a broken worker
    servicer = NodeServicer(worker, cluster_key="test-secret")
    response = servicer.HealthCheck(node_pb2.HealthCheckRequest(cluster_key="test-secret"), None)
    assert response.healthy is False


def test_optional_gpu_utilization_does_not_fail_health(monkeypatch):
    worker = SimpleNamespace(
        node_id="gpu-worker", start_layer=0, end_layer=1,
        total_layers=2, partitioner=None, device="cuda:1",
    )
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 32)
    observed_devices = []
    def properties(device):
        observed_devices.append(device)
        return SimpleNamespace(total_memory=1024)
    def unavailable(device):
        raise RuntimeError("NVML unavailable")
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "test GPU")
    monkeypatch.setattr(torch.cuda, "utilization", unavailable)
    servicer = NodeServicer(worker, cluster_key="test-secret")
    response = servicer.HealthCheck(node_pb2.HealthCheckRequest(cluster_key="test-secret"), None)
    assert response.healthy is True
    assert response.gpu_name == "test GPU"
    assert response.memory_total_bytes == 1024
    assert observed_devices == [torch.device("cuda:1")]
