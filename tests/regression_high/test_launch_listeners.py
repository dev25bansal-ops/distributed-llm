"""The launch verifier must recognize gRPC's mapped loopback on Linux."""

import os
import socket
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import grpc
import pytest

from scripts.verify_launch import Verification, free_port
from distllm.dist.node_service import NodeServer


def test_node_server_defaults_to_a_live_loopback_listener(tmp_path):
    with socket.socket() as api:
        api.bind(("127.0.0.1", 0))
        api.listen()
        worker = NodeServer(
            SimpleNamespace(node_id="default-listener"), port=free_port()
        )
        worker.start(use_tls=False)
        try:
            check = Verification(SimpleNamespace(), "default-listener", tmp_path)
            check.api_port, check.grpc_port = api.getsockname()[1], worker._port
            check.processes = [SimpleNamespace(pid=os.getpid())]
            check.check_loopback_listeners()
        finally:
            worker.stop()


@pytest.mark.parametrize("rpc_host", ("127.0.0.1", "0.0.0.0"))
def test_live_listener_check_accepts_loopback_and_rejects_wildcard(rpc_host, tmp_path):
    with socket.socket() as api:
        api.bind(("127.0.0.1", 0))
        api.listen()
        server = grpc.server(ThreadPoolExecutor(1))
        port = server.add_insecure_port(f"{rpc_host}:0")
        server.start()
        try:
            check = Verification(SimpleNamespace(), "listener-test", tmp_path)
            check.api_port, check.grpc_port = api.getsockname()[1], port
            check.processes = [SimpleNamespace(pid=os.getpid())]
            if rpc_host == "127.0.0.1":
                check.check_loopback_listeners()
            else:
                with pytest.raises(AssertionError, match="bound to loopback"):
                    check.check_loopback_listeners()
        finally:
            server.stop(0).wait()
