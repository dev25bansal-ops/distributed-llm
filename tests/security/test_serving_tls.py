"""Real TLS trust, registration and listener checks for the serving path."""

import json
import secrets
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import grpc
import pytest

from distllm.api.server_config import _build_uvicorn_config
from distllm.config.settings import TLSSettings
from distllm.dist import node_pb2, node_pb2_grpc
from distllm.dist.node_service import NodeServer
from distllm.dist.worker import WorkerNode
from distllm.errors import ConfigError
from scripts.launch_tls import create_test_pki


@pytest.fixture(scope="module")
def pki(tmp_path_factory):
    return create_test_pki(tmp_path_factory.mktemp("serving-tls"))


def _port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def _worker(**kwargs):
    return WorkerNode("tls-worker", "test-model", 0, 1, 2, _port(), device="cpu", **kwargs)


def test_https_config_loads_real_certificate_and_honors_client_auth(pki):
    tls = TLSSettings(enabled=True, cert_file=str(pki["server"]),
                      key_file=str(pki["server_key"]), ca_cert_file=str(pki["ca"]),
                      require_client_cert=True)
    config = _build_uvicorn_config(None, "127.0.0.1", _port(), tls=tls)
    assert config.is_ssl
    assert config.ssl_cert_reqs == ssl.CERT_REQUIRED
    assert config.ssl_ca_certs == str(pki["ca"])


def test_https_missing_certificate_fails_before_startup():
    with pytest.raises(ConfigError, match="HTTPS requires"):
        _build_uvicorn_config(None, "127.0.0.1", _port(), tls=TLSSettings(enabled=True))


@pytest.mark.parametrize("client_auth", (False, True))
def test_real_grpc_trust_authentication_and_plaintext_refusal(pki, client_auth):
    worker = SimpleNamespace(node_id="tls-worker", device="cpu", start_layer=0,
                             end_layer=1, total_layers=2, partitioner=None)
    port, cluster_key = _port(), secrets.token_urlsafe(32)
    server = NodeServer(worker, port, cluster_key=cluster_key, host="127.0.0.1")
    server.start(use_tls=True, cert_file=str(pki["server"]), key_file=str(pki["server_key"]),
                 ca_cert=str(pki["ca"]), require_client_auth=client_auth)
    target = f"127.0.0.1:{port}"
    cert_kwargs = ({"private_key": pki["client_key"].read_bytes(),
                    "certificate_chain": pki["client"].read_bytes()} if client_auth else {})
    try:
        credentials = grpc.ssl_channel_credentials(pki["ca"].read_bytes(), **cert_kwargs)
        with grpc.secure_channel(target, credentials) as channel:
            stub = node_pb2_grpc.NodeServiceStub(channel)
            health = stub.HealthCheck(node_pb2.HealthCheckRequest(cluster_key=cluster_key), timeout=5)
            assert health.healthy and health.node_id == worker.node_id
            denied = stub.HealthCheck(node_pb2.HealthCheckRequest(cluster_key="wrong"), timeout=5)
            assert not denied.healthy
        invalid_channels = [grpc.insecure_channel(target),
                            grpc.secure_channel(target, grpc.ssl_channel_credentials()),
                            grpc.secure_channel(target, credentials,
                                options=[("grpc.ssl_target_name_override", "wrong.invalid")])]
        if client_auth:
            invalid_channels.append(grpc.secure_channel(target,
                                    grpc.ssl_channel_credentials(pki["ca"].read_bytes())))
        for channel in invalid_channels:
            with channel, pytest.raises(grpc.RpcError):
                node_pb2_grpc.NodeServiceStub(channel).HealthCheck(
                    node_pb2.HealthCheckRequest(cluster_key=cluster_key), timeout=0.7)
    finally:
        server.stop(grace=0.1)


def test_worker_registers_and_notifies_ready_over_verified_https(pki, monkeypatch):
    received, api_key = [], secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append((self.path, self.headers.get("Authorization"),
                             json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{}')

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pki["server"], pki["server_key"])
    http.socket = context.wrap_socket(http.socket, server_side=True)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("API_KEY", api_key)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    worker = _worker(host="127.0.0.1", coordinator_api_url=f"https://127.0.0.1:{http.server_port}")
    worker._coordinator_ca_cert = str(pki["ca"])
    try:
        worker._register_with_coordinator()
        worker._notify_coordinator_ready()
        assert [r[0] for r in received] == ["/admin/v1/nodes/register", "/admin/v1/nodes/tls-worker/ready"]
        assert all(r[1] == f"Bearer {api_key}" for r in received)
        assert received[0][2]["host"] == "127.0.0.1"
        # Wrong trust roots must prevent either credential-bearing POST.
        worker._coordinator_ca_cert = None
        worker._register_with_coordinator()
        worker._notify_coordinator_ready()
        assert len(received) == 2
    finally:
        http.shutdown()
        http.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("origin", ("http://user:secret@localhost", "file:///tmp/worker",
                                    "https://localhost/path", "http://localhost?token=x"))
def test_worker_rejects_invalid_coordinator_origin(origin):
    with pytest.raises(ValueError, match="Coordinator API URL"):
        _worker(coordinator_api_url=origin)._coordinator_api_origin()


def test_worker_https_and_grpc_can_use_different_schemes():
    worker = _worker(coordinator_api_url="http://127.0.0.1:8000/")
    worker.use_tls = True
    assert worker._coordinator_api_origin() == "http://127.0.0.1:8000"


def test_coordinator_config_keeps_pipeline_tls_and_ca(pki):
    from distllm.config.settings import DistLLMSettings
    from distllm.core.coordinator_config import CoordinatorConfig

    settings = DistLLMSettings(tls=TLSSettings(
        enabled=True, cert_file=str(pki["server"]), key_file=str(pki["server_key"]),
        ca_cert_file=str(pki["ca"]),
    ))
    config = CoordinatorConfig.from_settings(settings)
    assert config.pipeline_tls
    assert config.tls_ca_cert == str(pki["ca"])


def test_health_manager_uses_pipeline_tls_policy(pki):
    from distllm.core.health_manager import HealthManager
    from distllm.core.resource_manager import ResourceManager
    from distllm.dist.pipeline import PipelineOrchestrator

    worker = SimpleNamespace(node_id="probe-worker", device="cpu", start_layer=0,
                             end_layer=1, total_layers=2, partitioner=None)
    port, key = _port(), secrets.token_urlsafe(32)
    server = NodeServer(worker, port, cluster_key=key, host="127.0.0.1")
    server.start(use_tls=True, cert_file=str(pki["server"]), key_file=str(pki["server_key"]))
    pipeline = PipelineOrchestrator(use_tls=True, ca_cert=str(pki["ca"]), cluster_key=key)
    pipeline.register_node(worker.node_id, "127.0.0.1", port, 0, 1, total_layers=2)
    manager = HealthManager(pipeline, ResourceManager(), cluster_key=key)
    node = pipeline.get_node(worker.node_id)
    try:
        manager._try_attach_client(worker.node_id, node)
        assert node.client is not None
        assert node.health_check()
    finally:
        if node.client is not None:
            node.client.close()
        manager.stop()
        server.stop(grace=0.1)
