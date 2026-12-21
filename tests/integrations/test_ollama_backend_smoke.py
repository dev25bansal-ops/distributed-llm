"""CI smoke test for the Ollama backend adapter (NEW-3 / §1 O-3).

Runs entirely offline: a stdlib ``ThreadingHTTPServer`` bound to
``127.0.0.1:0`` plays the role of an Ollama server, speaking only the two
endpoints the adapter uses — ``GET /api/tags`` and ``POST /api/generate``.
No real Ollama install, no external network.

What is pinned (matches ``docs/OLLAMA.md``):

1. Registry registration + metadata/capability flags.
2. ``load_model()`` probes ``GET /api/tags`` and returns True on 200.
3. ``generate()`` sends the documented payload and parses ``{text, tokens}``.
4. ``generate_stream()`` sends the same payload shape (incl. ``keep_alive``)
   and parses NDJSON ``response`` fields.
5. ``forward()`` raises ``NotImplementedError`` (generate-only backend).
6. Error paths: unreachable server -> ``load_model() is False``; a non-2xx
   from ``/api/generate`` -> ``httpx.HTTPStatusError``.
7. Registry selection: a generate-only backend is filtered unless the caller
   passes ``require_forward=False``.
8. A trailing slash in ``base_url`` is normalised (no ``//api/...`` target).
"""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from distllm.backends import (
    get_backend,
    list_available_backends,
    select_backend,
)
from distllm.backends.ollama_backend import OllamaBackendAdapter, OllamaBackendConfig
from distllm.backends.registry import BackendRegistry

# ── Stub Ollama server ─────────────────────────────────────────────────


class _StubState:
    """Mutable state shared between a test and the stub handler."""

    def __init__(self) -> None:
        # (method, raw request target, parsed JSON body or None)
        self.requests: list[tuple[str, str, dict | None]] = []
        self.tags_status = 200
        self.generate_status = 200
        self.generate_json: dict = {"response": "ok", "eval_count": 1}
        self.stream_lines: list[str] = [
            '{"response": "o"}',
            '{"response": "k"}',
            '{"response": ""}',
        ]


class _StubOllamaHandler(BaseHTTPRequestHandler):
    """Speaks the two Ollama endpoints the adapter calls."""

    def log_message(self, format, *args):  # noqa: A002 - stdlib signature
        pass

    def _raw_target(self) -> str:
        # requestline is e.g. "GET /api/tags HTTP/1.1". Use it instead of
        # self.path because some Python versions normalise leading slashes in
        # self.path, which would hide a "//api/tags" regression.
        return self.requestline.split()[1]

    def _record(self, method: str, payload: dict | None = None) -> None:
        state: _StubState = self.server.state  # type: ignore[attr-defined]
        state.requests.append((method, self._raw_target(), payload))

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/json",
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        state: _StubState = self.server.state  # type: ignore[attr-defined]
        self._record("GET")
        if self._raw_target() == "/api/tags":
            body = {"models": [{"name": "llama3.2"}]}
            self._send(state.tags_status, json.dumps(body).encode())
        else:
            self._send(404, b'{"error": "not found"}')

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        state: _StubState = self.server.state  # type: ignore[attr-defined]
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length) or b"null")
        self._record("POST", payload)
        if self._raw_target() != "/api/generate":
            self._send(404, b'{"error": "not found"}')
            return
        if state.generate_status != 200:
            self._send(
                state.generate_status,
                json.dumps({"error": "model 'nope' not found"}).encode(),
            )
            return
        if payload.get("stream"):
            body = ("\n".join(state.stream_lines) + "\n").encode()
            self._send(200, body, content_type="application/x-ndjson")
        else:
            self._send(200, json.dumps(state.generate_json).encode())


@pytest.fixture(autouse=True)
def _ensure_builtin_registrations():
    """Restore built-in registrations if an earlier test module reset them.

    Several suites call ``BackendRegistry.reset()`` and leave the global
    registry empty; re-running built-in registration is idempotent (already
    registered names raise KeyError, which ``_register_builtins`` ignores).
    """
    if BackendRegistry.get("ollama") is None:
        import distllm.backends as backends_pkg

        backends_pkg._register_builtins()
    yield


@pytest.fixture
def ollama_stub():
    """A stdlib HTTP server on 127.0.0.1:0 standing in for Ollama."""
    state = _StubState()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubOllamaHandler)
    server.state = state  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield SimpleNamespace(base_url=f"http://{host}:{port}", port=port, state=state)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ── 1. Registration + metadata ─────────────────────────────────────────


def test_backend_is_registered_with_expected_metadata():
    cls = get_backend("ollama")
    assert cls is not None
    assert cls is OllamaBackendAdapter
    assert cls.display_name() == "Ollama"
    assert cls.supports_forward() is False
    assert cls.priority_for("cuda") == 4
    assert cls.priority_for("rocm") == 4
    assert cls.priority_for("mps") == 4
    assert cls.priority_for("xpu") == 4
    assert cls.priority_for("cpu") == 2
    assert "ollama" in {p.name for p in list_available_backends()}


# ── 2. load_model() probe ──────────────────────────────────────────────


def test_load_model_probes_api_tags(ollama_stub):
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=ollama_stub.base_url, timeout_s=2.0)
    )
    assert adapter.load_model() is True
    assert ollama_stub.state.requests == [("GET", "/api/tags", None)]


# ── 3. generate() ──────────────────────────────────────────────────────


async def test_generate_sends_documented_payload_and_parses_result(ollama_stub):
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=ollama_stub.base_url, timeout_s=2.0)
    )
    result = await adapter.generate(
        "hi", max_new_tokens=5, temperature=0.0, model="llama3.2"
    )
    assert result == {"text": "ok", "tokens": 1}
    method, target, payload = ollama_stub.state.requests[-1]
    assert (method, target) == ("POST", "/api/generate")
    assert payload == {
        "model": "llama3.2",
        "prompt": "hi",
        "stream": False,
        "options": {"num_predict": 5, "temperature": 0.0},
        "keep_alive": "5m",
    }


async def test_generate_defaults(ollama_stub):
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=ollama_stub.base_url, timeout_s=2.0)
    )
    result = await adapter.generate("hi")
    assert result == {"text": "ok", "tokens": 1}
    _, _, payload = ollama_stub.state.requests[-1]
    assert payload == {
        "model": "llama3.2",
        "prompt": "hi",
        "stream": False,
        "options": {"num_predict": 256, "temperature": 0.7},
        "keep_alive": "5m",
    }


# ── 4. generate_stream() ───────────────────────────────────────────────


async def test_generate_stream_sends_same_payload_shape_and_parses_ndjson(ollama_stub):
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=ollama_stub.base_url, timeout_s=2.0)
    )
    tokens = [
        token
        async for token in adapter.generate_stream(
            "hi", max_new_tokens=5, temperature=0.0, model="llama3.2"
        )
    ]
    assert tokens == ["o", "k"]
    method, target, payload = ollama_stub.state.requests[-1]
    assert (method, target) == ("POST", "/api/generate")
    # Payload parity with generate(): only the stream flag differs.
    assert payload == {
        "model": "llama3.2",
        "prompt": "hi",
        "stream": True,
        "options": {"num_predict": 5, "temperature": 0.0},
        "keep_alive": "5m",
    }


# ── 5. forward() is generate-only ──────────────────────────────────────


def test_forward_is_not_supported():
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url="http://127.0.0.1:1", timeout_s=1.0)
    )
    with pytest.raises(NotImplementedError, match="generate-only"):
        adapter.forward()


# ── 6. Error paths ─────────────────────────────────────────────────────


def test_load_model_returns_false_when_server_unreachable():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=f"http://127.0.0.1:{port}", timeout_s=1.0)
    )
    assert adapter.load_model() is False


async def test_generate_raises_on_non_2xx(ollama_stub):
    ollama_stub.state.generate_status = 404
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=ollama_stub.base_url, timeout_s=2.0)
    )
    with pytest.raises(httpx.HTTPStatusError):
        await adapter.generate("hi", model="nope")


# ── 7. Registry selection ──────────────────────────────────────────────


def test_select_backend_filters_generate_only_unless_require_forward_false():
    assert (
        select_backend(preferred_backend="ollama", require_forward=False)
        is OllamaBackendAdapter
    )
    assert select_backend(preferred_backend="ollama") is not OllamaBackendAdapter
    assert select_backend(device_type="cpu") is not OllamaBackendAdapter


# ── 8. base_url trailing-slash normalisation ───────────────────────────


async def test_trailing_slash_in_base_url_is_normalised(ollama_stub):
    adapter = OllamaBackendAdapter(
        OllamaBackendConfig(base_url=ollama_stub.base_url + "/", timeout_s=2.0)
    )
    assert adapter.config.base_url == ollama_stub.base_url
    assert adapter.load_model() is True
    result = await adapter.generate("hi")
    assert result["text"] == "ok"
    targets = [target for _, target, _ in ollama_stub.state.requests]
    assert targets == ["/api/tags", "/api/generate"]
    assert all("//" not in target for target in targets)
