"""Tests for EdgeFederationManager's HTTP edge transport.

The ``transport="websocket"`` node label is legacy: ``_send_via_websocket``
actually POSTed over plain ``http://`` and built an unused ``ws://`` URL.
The method is now truthfully named ``_send_via_http``, the endpoint scheme is
honoured (``https://`` / ``wss://`` endpoints stay HTTPS — never silently
downgraded to ``http://``), and TLS verification is explicitly enabled.

Uses ``httpx.MockTransport`` so no real network I/O occurs.
"""

from __future__ import annotations

import json

import httpx
import pytest

from distllm.dist.edge_federation import EdgeFederationManager, EdgeNodeProfile

_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _install_mock_httpx(monkeypatch, handler, kwargs_seen=None):
    """Patch httpx.AsyncClient to a real client backed by MockTransport."""

    def factory(**kwargs):
        if kwargs_seen is not None:
            kwargs_seen.append(kwargs)
        return _REAL_ASYNC_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)


def _ok_handler(response_text: str = "edge-ok"):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": response_text}}]},
        )

    return handler, seen


class TestEdgeHttpBaseUrl:
    """Scheme resolution for edge node endpoints."""

    def test_bare_host_port_defaults_to_http(self) -> None:
        assert (
            EdgeFederationManager._edge_http_base_url("10.0.0.5:8080")
            == "http://10.0.0.5:8080"
        )

    def test_explicit_http_preserved(self) -> None:
        assert (
            EdgeFederationManager._edge_http_base_url("http://10.0.0.5:8080/")
            == "http://10.0.0.5:8080"
        )

    def test_https_is_never_downgraded(self) -> None:
        assert (
            EdgeFederationManager._edge_http_base_url("https://edge.example:8443")
            == "https://edge.example:8443"
        )

    def test_wss_maps_to_https(self) -> None:
        assert (
            EdgeFederationManager._edge_http_base_url("wss://edge.example:8443")
            == "https://edge.example:8443"
        )

    def test_ws_maps_to_http(self) -> None:
        assert (
            EdgeFederationManager._edge_http_base_url("ws://edge.example:8080")
            == "http://edge.example:8080"
        )

    def test_unsupported_scheme_rejected(self) -> None:
        with pytest.raises(ValueError, match="scheme"):
            EdgeFederationManager._edge_http_base_url("ftp://edge.example")


class TestSendViaHttp:
    """_send_via_http POSTs to /v1/chat/completions over verified HTTP(S)."""

    def test_posts_json_and_returns_content(self, monkeypatch) -> None:
        handler, seen = _ok_handler("hello from edge")
        kwargs_seen: list[dict] = []
        _install_mock_httpx(monkeypatch, handler, kwargs_seen)

        mgr = EdgeFederationManager()
        node = EdgeNodeProfile(node_id="10.0.0.5:8080")
        result = mgr._send_via_http(node, "hi", 16)

        assert result == "hello from edge"
        assert len(seen) == 1
        req = seen[0]
        assert req.method == "POST"
        assert str(req.url) == "http://10.0.0.5:8080/v1/chat/completions"
        body = json.loads(req.content)
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["max_tokens"] == 16

    def test_tls_verification_enabled_and_redirects_off(self, monkeypatch) -> None:
        handler, _ = _ok_handler()
        kwargs_seen: list[dict] = []
        _install_mock_httpx(monkeypatch, handler, kwargs_seen)

        mgr = EdgeFederationManager()
        mgr._send_via_http(EdgeNodeProfile(node_id="10.0.0.5:8080"), "hi", 4)

        assert kwargs_seen, "AsyncClient was not constructed"
        assert kwargs_seen[0]["verify"] is True
        assert kwargs_seen[0]["follow_redirects"] is False

    def test_https_endpoint_stays_https(self, monkeypatch) -> None:
        handler, seen = _ok_handler()
        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        node = EdgeNodeProfile(node_id="https://edge.example:8443")
        assert mgr._send_via_http(node, "hi", 4) == "edge-ok"
        assert seen[0].url.scheme == "https"
        assert str(seen[0].url) == "https://edge.example:8443/v1/chat/completions"

    def test_wss_endpoint_uses_https(self, monkeypatch) -> None:
        handler, seen = _ok_handler()
        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        node = EdgeNodeProfile(node_id="wss://edge.example:8443")
        assert mgr._send_via_http(node, "hi", 4) == "edge-ok"
        assert seen[0].url.scheme == "https"

    def test_non_200_raises_connection_error(self, monkeypatch) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, text="overloaded")

        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        with pytest.raises(ConnectionError, match="503"):
            mgr._send_via_http(EdgeNodeProfile(node_id="10.0.0.5:8080"), "hi", 4)

    def test_websocket_transport_label_routes_to_http(self, monkeypatch) -> None:
        """The legacy transport='websocket' label dispatches to _send_via_http."""
        handler, seen = _ok_handler()
        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        node = mgr.register_node("10.0.0.5:8080", transport="websocket")
        assert mgr._send_to_edge_node(node, "hi", 4) == "edge-ok"
        assert str(seen[0].url) == "http://10.0.0.5:8080/v1/chat/completions"

    def test_route_inference_success_over_http(self, monkeypatch) -> None:
        handler, _ = _ok_handler("routed")
        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        mgr.register_node("10.0.0.5:8080", transport="websocket")
        assert mgr.route_inference("hi", "m", fallback_fn=lambda p, m, t: "fb") == "routed"
        assert mgr.get_node("10.0.0.5:8080").total_errors == 0


class TestWebrtcDefaultTransport:
    """The default transport='webrtc' label falls back to HTTP loudly."""

    def test_default_transport_sends_over_http_not_broken_coroutine(
        self, monkeypatch
    ) -> None:
        """Default (webrtc) transport works via HTTP; never raises RuntimeError
        ("no current event loop") or returns a coroutine."""
        handler, seen = _ok_handler("webrtc-fallback-ok")
        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        node = mgr.register_node("10.0.0.5:8080")  # default transport="webrtc"
        assert node.transport == "webrtc"
        result = mgr._send_to_edge_node(node, "hi", 8)
        assert result == "webrtc-fallback-ok"
        assert not isinstance(result, type(None))
        assert str(seen[0].url) == "http://10.0.0.5:8080/v1/chat/completions"

    def test_webrtc_fallback_is_logged_as_warning(self, monkeypatch) -> None:
        handler, _ = _ok_handler()
        _install_mock_httpx(monkeypatch, handler)

        from loguru import logger as loguru_logger

        records: list[dict] = []

        def _sink(message) -> None:
            records.append(message.record)

        handler_id = loguru_logger.add(_sink, level="WARNING")
        try:
            mgr = EdgeFederationManager()
            node = mgr.register_node("10.0.0.5:8080")
            mgr._send_to_edge_node(node, "hi", 4)
        finally:
            loguru_logger.remove(handler_id)

        assert any(
            "WebRTC transport not implemented" in r["message"]
            and "falling back to HTTP" in r["message"]
            for r in records
        ), records

    def test_route_inference_default_transport_end_to_end(self, monkeypatch) -> None:
        handler, _ = _ok_handler("default-routed")
        _install_mock_httpx(monkeypatch, handler)

        mgr = EdgeFederationManager()
        mgr.register_node("10.0.0.5:8080")  # default transport="webrtc"
        assert mgr.route_inference("hi", "m", fallback_fn=lambda p, m, t: "fb") == "default-routed"
        assert mgr.get_node("10.0.0.5:8080").total_errors == 0
        assert mgr.get_node("10.0.0.5:8080").is_online is True


class TestUnsupportedTransportLabels:
    @pytest.mark.parametrize("label", ["mqtt", "bluetooth", "", "grpc"])
    def test_unsupported_transport_raises_actionable_error(self, label) -> None:
        mgr = EdgeFederationManager()
        node = mgr.register_node("10.0.0.5:8080", transport=label)
        with pytest.raises(ValueError) as exc:
            mgr._send_to_edge_node(node, "hi", 4)
        msg = str(exc.value)
        assert label in msg
        assert "webrtc" in msg and "websocket" in msg
