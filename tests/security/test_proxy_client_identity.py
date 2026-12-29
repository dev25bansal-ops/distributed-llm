"""Resolve request and streaming identities behind a real Uvicorn socket."""

import json
import socket
import threading
import time
import urllib.request
from contextlib import contextmanager

import pytest
import uvicorn
from fastapi import FastAPI, Request

from distllm.api.ip_utils import get_client_ip
from distllm.api.server_config import _build_uvicorn_config
from distllm.api.streaming import _get_client_id


@contextmanager
def identity_server():
    app = FastAPI()

    @app.get("/identity")
    def identity(request: Request):
        return {"peer": request.client.host, "request": get_client_ip(request),
                "stream": _get_client_id(request)}

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    server = uvicorn.Server(_build_uvicorn_config(app, "127.0.0.1", port))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert server.started, "Identity server did not start"
        yield f"http://127.0.0.1:{port}/identity"
    finally:
        server.should_exit = True
        thread.join(10)
        listener.close()
        assert not thread.is_alive(), "Identity server did not stop"


@pytest.mark.parametrize("enabled,proxies,expected", [
    ("0", "127.0.0.1", "127.0.0.1"),
    ("1", "", "127.0.0.1"),
    ("true", "192.0.2.10", "127.0.0.1"),
    ("true", "127.0.0.1", "203.0.113.20"),
])
def test_forwarded_identity_uses_one_policy(monkeypatch, enabled, proxies, expected):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setenv("DISTLLM_TRUST_PROXY_HEADERS", enabled)
    monkeypatch.setenv("DISTLLM_TRUSTED_PROXIES", proxies)
    # Even an inherited Uvicorn wildcard must not bypass application policy.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    headers = {"X-Forwarded-For": "198.51.100.99, 203.0.113.20, 127.0.0.1",
               "X-Real-IP": "198.51.100.88", "X-Forwarded-Proto": "https"}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with identity_server() as url, opener.open(urllib.request.Request(url, headers=headers), timeout=5) as response:
        result = json.load(response)
    assert result == {"peer": "127.0.0.1", "request": expected, "stream": expected}


def test_untrusted_stream_peer_cannot_select_its_identity(monkeypatch):
    monkeypatch.setenv("DISTLLM_TRUST_PROXY_HEADERS", "1")
    monkeypatch.setenv("DISTLLM_TRUSTED_PROXIES", "127.0.0.1")
    for claimed in ("198.51.100.10", "198.51.100.11"):
        request = Request({"type": "http", "client": ("203.0.113.9", 1234),
                           "headers": [(b"x-forwarded-for", claimed.encode())]})
        assert _get_client_id(request) == "203.0.113.9"
