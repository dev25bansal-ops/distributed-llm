"""Tests for dead-label / half-wired transport honesty fixes.

Covers:
1. ``edge_cloud.select_transport`` is documented as advisory metadata only.
2. ``EdgeAwareExecutionPlanner.execute`` dispatches ``transport='http'`` to
   the edge inference path (and the ``ExecutionPlan`` doc matches).
3. ``WideAreaPipeline._auto_init_quic`` does not claim QUIC is active when
   the legacy client is attached but never connected (gRPC fallback is loud).
4. ``GossipTransport`` now has an opt-in HTTPS scheme and warns when
   credentials travel over plain HTTP.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from distllm.dist.config import WideAreaConfig
from distllm.dist.edge_cloud import EdgeCloudContinuum, select_transport
from distllm.dist.execution_planner import (
    EdgeAwareExecutionPlanner,
    ExecPlannerProtocol,
    ExecutionPlan,
)
from distllm.dist.p2p.transport import GossipTransport

# ---------------------------------------------------------------------------
# 1. edge_cloud.select_transport is advisory only
# ---------------------------------------------------------------------------


class TestEdgeCloudAdvisory:
    def test_select_transport_docstring_says_advisory(self) -> None:
        doc = (select_transport.__doc__ or "").lower()
        assert "advisory" in doc
        assert "no send" in doc or "never actually opens" in doc or "does not open" in doc

    def test_edge_cloud_module_has_no_send_dispatch(self) -> None:
        """The continuum model only plans/metadata — no send/forward method."""
        for name in ("send", "forward", "dispatch", "send_tensor", "_send_via"):
            assert not hasattr(EdgeCloudContinuum, name)


# ---------------------------------------------------------------------------
# 2. ExecutionPlan transport='http' dispatches to edge
# ---------------------------------------------------------------------------


class _FakeEdgeManager:
    def __init__(self, nodes):
        self._nodes = nodes

    def get_online_nodes(self):
        return self._nodes

    def route_inference(self, prompt, model_name):
        return {"result": "edge_result", "prompt": prompt, "model": model_name}


class _FakeNode:
    def __init__(self, node_id):
        self.node_id = node_id


class _FakeCluster(ExecPlannerProtocol):
    def plan_execution(self, request, available_nodes):
        return ExecutionPlan(route=[n.node_id for n in available_nodes], transport="grpc")

    def execute(self, plan):
        return {"result": "cluster_result"}


class TestExecutionPlanHttpDispatch:
    def test_execute_http_dispatches_to_edge(self) -> None:
        planner = EdgeAwareExecutionPlanner(
            edge_manager=_FakeEdgeManager([_FakeNode("edge1")])
        )
        plan = ExecutionPlan(transport="http")
        plan.prompt = "hello"
        plan.model_name = "m"
        assert planner.execute(plan) == {
            "result": "edge_result",
            "prompt": "hello",
            "model": "m",
        }

    def test_execute_http_without_edge_falls_to_cluster(self) -> None:
        planner = EdgeAwareExecutionPlanner(cluster_planner=_FakeCluster())
        assert planner.execute(ExecutionPlan(transport="http")) == {
            "result": "cluster_result"
        }

    def test_execute_grpc_still_dispatches_to_cluster(self) -> None:
        planner = EdgeAwareExecutionPlanner(
            edge_manager=_FakeEdgeManager([_FakeNode("edge1")]),
            cluster_planner=_FakeCluster(),
        )
        assert planner.execute(ExecutionPlan(transport="grpc")) == {
            "result": "cluster_result"
        }

    def test_execution_plan_doc_mentions_http_dispatch(self) -> None:
        doc = ExecutionPlan.__doc__ or ""
        assert "http" in doc.lower()
        assert "webrtc" in doc.lower()


# ---------------------------------------------------------------------------
# 3. WideAreaPipeline legacy QUIC init is honest (warn + gRPC fallback)
# ---------------------------------------------------------------------------


class TestWideAreaQuicHonesty:
    def test_auto_init_quic_logs_warning_and_not_active(self, monkeypatch) -> None:
        from loguru import logger as loguru_logger

        import distllm.dist.quic_transport as qt

        monkeypatch.setattr(qt, "_AIOQUIC_AVAILABLE", True)
        records: list[dict] = []
        handler_id = loguru_logger.add(
            lambda m: records.append(m.record), level="WARNING"
        )
        try:
            from distllm.dist.wide_area import WideAreaPipeline

            pipe = WideAreaPipeline(
                wan_config=WideAreaConfig(enabled=True, transport="quic")
            )
        finally:
            loguru_logger.remove(handler_id)

        assert pipe.quic_transport is not None
        # Legacy client attached by auto-init is never connected.
        assert pipe._use_quic() is False  # noqa: SLF001
        assert any(
            "NOT connected" in r["message"] or "not connected" in r["message"]
            for r in records
        ), records

    def test_use_quic_true_only_for_injected_connected_double(self) -> None:
        from distllm.dist.wide_area import WideAreaPipeline

        class _Connected:
            is_connected = True

        pipe = WideAreaPipeline(quic_transport=_Connected())
        assert pipe._use_quic() is True  # noqa: SLF001


# ---------------------------------------------------------------------------
# 4. GossipTransport opt-in HTTPS scheme + plaintext warning
# ---------------------------------------------------------------------------


class TestGossipTransportScheme:
    def _make(self, **kwargs):
        return GossipTransport(
            node_id="t-node",
            peer_resolver=lambda pid: ("127.0.0.1", 50052),
            **kwargs,
        )

    def test_default_scheme_is_http(self, monkeypatch) -> None:
        monkeypatch.delenv("DISTLLM_GOSSIP_SCHEME", raising=False)
        gt = self._make()
        assert gt._scheme == "http"  # noqa: SLF001
        assert gt._peer_url("h", 1, "/p") == "http://h:1/p"  # noqa: SLF001
        gt.close()

    def test_explicit_https_scheme(self, monkeypatch) -> None:
        monkeypatch.delenv("DISTLLM_GOSSIP_SCHEME", raising=False)
        gt = self._make(scheme="https")
        assert gt._scheme == "https"  # noqa: SLF001
        assert gt._peer_url("h", 1, "/api/v1/gossip/exchange") == (  # noqa: SLF001
            "https://h:1/api/v1/gossip/exchange"
        )
        gt.close()

    def test_env_https_scheme(self, monkeypatch) -> None:
        monkeypatch.setenv("DISTLLM_GOSSIP_SCHEME", "HTTPS")
        gt = self._make()
        assert gt._scheme == "https"  # noqa: SLF001
        gt.close()

    def test_invalid_scheme_raises(self) -> None:
        with pytest.raises(ValueError, match="scheme"):
            self._make(scheme="ftp")

    def test_https_scheme_used_in_request_url(self, monkeypatch) -> None:
        monkeypatch.delenv("DISTLLM_GOSSIP_SCHEME", raising=False)
        gt = self._make(scheme="https", hmac_key="k")
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.text = json.dumps({"ok": True})
        session = MagicMock()
        session.post.return_value = fake_resp
        gt._session = session  # noqa: SLF001
        gt.exchange_advertisements("peer-1", {"a": 1})
        url = session.post.call_args[0][0]
        assert url == "https://127.0.0.1:50052/api/v1/gossip/exchange"
        gt.close()

    def test_plaintext_credentials_warning(self, monkeypatch) -> None:
        monkeypatch.delenv("DISTLLM_GOSSIP_SCHEME", raising=False)
        from loguru import logger as loguru_logger

        records: list[dict] = []
        handler_id = loguru_logger.add(
            lambda m: records.append(m.record), level="WARNING"
        )
        try:
            gt = self._make(hmac_key="secret")
        finally:
            loguru_logger.remove(handler_id)
        assert any("plain HTTP" in r["message"] for r in records), records
        gt.close()


# ---------------------------------------------------------------------------
# 5. legacy dist.quic_transport deprecated (doc-truth only)
# ---------------------------------------------------------------------------


class TestLegacyQuicDeprecated:
    def test_module_and_classes_have_deprecation_notes(self) -> None:
        import distllm.dist.quic_transport as legacy

        for obj in (
            legacy,
            legacy.QuicTransportClient,
            legacy.QuicTransportServer,
            legacy.TcpFallbackTransport,
        ):
            doc = (obj.__doc__ or "").lower()
            assert "deprecated" in doc, obj
            assert "p2p.quic_transport.quictransport" in doc, obj
