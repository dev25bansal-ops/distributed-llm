"""Tests for scheme/TLS hardening in transport-shaped edge paths.

Covers the audit fixes:
1. ``WanDisaggOrchestrator._endpoint_url`` honours an explicit endpoint scheme
   instead of blindly prefixing ``http://`` (https/wss stay HTTPS), and its
   httpx clients pin ``verify=True`` + ``follow_redirects=False``.
2. ``distllm.dist.multimodal._http_get_no_downgrade`` refuses an
   HTTPS→HTTP redirect downgrade while loading image URLs.
3. ``ChaosTemplate.pod_kill_template`` no longer emits ``insecureSkipVerify``.
"""

from __future__ import annotations

import json

import httpx
import pytest

from distllm.dist.chaos.fault_injector import ChaosTemplate
from distllm.dist.multimodal import _http_get_no_downgrade
from distllm.dist.pipeline.wan_disagg_orchestrator import (
    WanDisaggConfig,
    WanDisaggOrchestrator,
)

# ---------------------------------------------------------------------------
# 1. WanDisaggOrchestrator endpoint scheme handling
# ---------------------------------------------------------------------------


class TestWanEndpointUrl:
    def test_bare_host_port_defaults_http(self) -> None:
        assert (
            WanDisaggOrchestrator._endpoint_url("10.0.0.5:8001", "prefill")
            == "http://10.0.0.5:8001/prefill"
        )

    def test_explicit_http_preserved(self) -> None:
        assert (
            WanDisaggOrchestrator._endpoint_url("http://10.0.0.5:8001/", "/ping")
            == "http://10.0.0.5:8001/ping"
        )

    def test_https_never_downgraded(self) -> None:
        assert (
            WanDisaggOrchestrator._endpoint_url("https://wan.example:8443", "kv")
            == "https://wan.example:8443/kv"
        )

    def test_wss_maps_to_https(self) -> None:
        assert (
            WanDisaggOrchestrator._endpoint_url("wss://wan.example:8443", "decode")
            == "https://wan.example:8443/decode"
        )

    def test_ws_maps_to_http(self) -> None:
        assert (
            WanDisaggOrchestrator._endpoint_url("ws://wan.example:8001", "decode")
            == "http://wan.example:8001/decode"
        )

    def test_unsupported_scheme_rejected(self) -> None:
        with pytest.raises(ValueError, match="scheme"):
            WanDisaggOrchestrator._endpoint_url("ftp://wan.example/x", "ping")


class _FakeResp:
    def __init__(self, payload: dict, status: int = 200) -> None:
        self._payload = payload
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"status {self.status_code}", request=None, response=None
            )

    def json(self) -> dict:
        return self._payload


def _patch_async_client(monkeypatch, responses, seen_kwargs, seen_urls):
    """Replace httpx.AsyncClient with a capture-only async context manager."""
    it = iter(responses)

    class _Client:
        def __init__(self, **kwargs):
            seen_kwargs.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, **kwargs):
            seen_urls.append(str(url))
            return next(it)

        async def get(self, url, **kwargs):
            seen_urls.append(str(url))
            return next(it)

    monkeypatch.setattr(httpx, "AsyncClient", _Client)


class TestWanDisaggHttpClientHardening:
    @pytest.mark.asyncio
    async def test_measure_rtt_uses_verified_client_and_https_endpoint(
        self, monkeypatch
    ) -> None:
        seen_kwargs: list[dict] = []
        seen_urls: list[str] = []
        _patch_async_client(monkeypatch, [_FakeResp({})], seen_kwargs, seen_urls)

        cfg = WanDisaggConfig(
            prefill_endpoints=("node-a:8001",),
            decode_endpoints=("https://node-b:8443",),
        )
        orch = WanDisaggOrchestrator(cfg)
        prefill = orch._prefill_nodes["node-a:8001"]
        decode = orch._decode_nodes["https://node-b:8443"]

        await orch._measure_wan_rtt(prefill, decode)

        assert seen_urls == ["https://node-b:8443/ping"]
        assert seen_kwargs[0]["verify"] is True
        assert seen_kwargs[0]["follow_redirects"] is False

    @pytest.mark.asyncio
    async def test_run_disaggregated_urls_and_client_kwargs(self, monkeypatch) -> None:
        seen_kwargs: list[dict] = []
        seen_urls: list[str] = []
        _patch_async_client(
            monkeypatch,
            [
                _FakeResp({"request_id": "r1", "kv_cache": {}}),  # prefill
                _FakeResp({}),  # kv
                _FakeResp({"tokens": ["hi"], "done": True}),  # decode
            ],
            seen_kwargs,
            seen_urls,
        )

        cfg = WanDisaggConfig(
            prefill_endpoints=("https://prefill.example:8443",),
            decode_endpoints=("node-b:8002",),
        )
        orch = WanDisaggOrchestrator(cfg)
        # Seed the accumulator with one token so the first should_flush check
        # flushes via a single decode POST (adaptive_min is 32 at 50ms).
        orch.accumulator.add(1)
        # Force flush immediately after adding: set min batch threshold low.
        orch.accumulator._min_batch_size = 1
        prefill = orch._prefill_nodes["https://prefill.example:8443"]
        decode = orch._decode_nodes["node-b:8002"]

        result = await orch._run_disaggregated("hi", "m", prefill, decode, 50.0)

        assert result["output"] == "hi"
        assert seen_urls[0] == "https://prefill.example:8443/prefill"
        assert seen_urls[1] == "http://node-b:8002/kv"
        assert seen_urls[2] == "http://node-b:8002/decode"
        for kw in seen_kwargs:
            assert kw["verify"] is True
            assert kw["follow_redirects"] is False

    @pytest.mark.asyncio
    async def test_run_local_uses_https_when_configured(self, monkeypatch) -> None:
        seen_kwargs: list[dict] = []
        seen_urls: list[str] = []
        _patch_async_client(
            monkeypatch, [_FakeResp({"output": "ok"})], seen_kwargs, seen_urls
        )
        cfg = WanDisaggConfig(prefill_endpoints=("node-a:8001",))
        orch = WanDisaggOrchestrator(cfg)
        node = orch._prefill_nodes["node-a:8001"]
        node.endpoint = "https://node-a:8443"

        result = await orch._run_local("hi", "m", node)
        assert result["output"] == "ok"
        assert seen_urls == ["https://node-a:8443/infer"]
        assert seen_kwargs[0]["verify"] is True
        assert seen_kwargs[0]["follow_redirects"] is False


# ---------------------------------------------------------------------------
# 2. multimodal._http_get_no_downgrade
# ---------------------------------------------------------------------------


class TestMultimodalNoDowngrade:
    def _client_factory(self, responses):
        """Return a fake httpx.Client whose get() walks *responses* by URL."""
        by_url = {r[0]: r[1] for r in responses}
        seen: list[str] = []

        class _Client:
            def __init__(self, **kwargs):
                self._kwargs = kwargs
                assert kwargs.get("verify") is True
                assert kwargs.get("follow_redirects") is False

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, url):
                seen.append(url)
                status, headers, content = by_url[url]
                return httpx.Response(
                    status, headers=headers, content=content, request=httpx.Request("GET", url)
                )

        return _Client, seen

    def test_refuses_https_to_http_redirect(self, monkeypatch) -> None:
        responses = [
            ("https://img.example/a.png", (302, {"location": "http://img.example/a.png"}, b"")),
        ]
        cls, seen = self._client_factory(responses)
        monkeypatch.setattr(httpx, "Client", cls)

        with pytest.raises(ValueError, match="downgrade"):
            _http_get_no_downgrade("https://img.example/a.png")

        # Only the original HTTPS URL was requested; the downgrade was never
        # followed.
        assert seen == ["https://img.example/a.png"]

    def test_follows_same_scheme_redirect(self, monkeypatch) -> None:
        responses = [
            ("https://img.example/a.png", (302, {"location": "https://img.example/b.png"}, b"")),
            ("https://img.example/b.png", (200, {}, b"PNGDATA")),
        ]
        cls, seen = self._client_factory(responses)
        monkeypatch.setattr(httpx, "Client", cls)

        resp = _http_get_no_downgrade("https://img.example/a.png")
        assert resp.status_code == 200
        assert resp.content == b"PNGDATA"
        assert seen == ["https://img.example/a.png", "https://img.example/b.png"]

    def test_returns_direct_response_without_redirect(self, monkeypatch) -> None:
        responses = [("https://img.example/a.png", (200, {}, b"X"))]
        cls, seen = self._client_factory(responses)
        monkeypatch.setattr(httpx, "Client", cls)
        resp = _http_get_no_downgrade("https://img.example/a.png")
        assert resp.content == b"X"
        assert seen == ["https://img.example/a.png"]

    def test_redirect_loop_capped(self, monkeypatch) -> None:
        # Self-referential redirect should hit the cap and raise.
        url = "https://img.example/loop.png"

        class _Client:
            def __init__(self, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def get(self, u):
                return httpx.Response(
                    302, headers={"location": url}, request=httpx.Request("GET", u)
                )

        monkeypatch.setattr(httpx, "Client", _Client)
        with pytest.raises(ValueError, match="redirects"):
            _http_get_no_downgrade(url)


# ---------------------------------------------------------------------------
# 3. chaos template probe no longer disables TLS verification
# ---------------------------------------------------------------------------


def test_pod_kill_template_does_not_disable_tls_verify() -> None:
    yaml_text = ChaosTemplate.pod_kill_template(target_node="node-0")
    assert "insecureSkipVerify" not in yaml_text
    assert "httpProbe" in yaml_text
