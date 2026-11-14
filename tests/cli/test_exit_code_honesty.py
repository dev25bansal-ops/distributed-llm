"""Exit-code honesty for the CLI commands that previously reported success on failure.

Every case here was a reproduced defect from the 2026-11-14 CLI regression
ledger: the command printed an error (or nothing at all) and still exited 0,
so `distllm ... && next-step` scripts proceeded as if the work had happened.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from distllm.cli.main import app

runner = CliRunner()


class TestDaasStatusExitCode:
    """`daas status` on an unreachable server must exit nonzero."""

    def test_unreachable_server_exits_nonzero(self):
        result = runner.invoke(app, ["daas", "status", "--port", "9"])
        assert result.exit_code == 1, result.output
        assert "Could not connect" in result.output


class TestDaasBenchmarkExitCode:
    """`daas benchmark` with every request failing must exit nonzero."""

    def test_all_requests_failed_exits_nonzero(self):
        result = runner.invoke(
            app, ["daas", "benchmark", "-n", "1", "-t", "1", "-c", "1", "--port", "9"]
        )
        assert result.exit_code == 1, result.output
        assert "All requests failed" in result.output


class TestModelLoadUnloadExitCodes:
    """The API rejects these with 409; the CLI must not call that success."""

    def test_load_unknown_model_exits_nonzero(self):
        # The model-load endpoint answers 409 for a model it cannot load; the
        # CLI's own _load_model returns False, and the wrapper must exit 1.
        with patch("distllm.cli.models._load_model", return_value=False):
            result = runner.invoke(app, ["model", "load", "no-such-model-xyz"])
        assert result.exit_code == 1, result.output

    def test_unload_unknown_model_exits_nonzero(self):
        with patch("distllm.cli.models._unload_model", return_value=False):
            result = runner.invoke(app, ["model", "unload", "no-such-model-xyz"])
        assert result.exit_code == 1, result.output

    def test_successful_load_exits_zero(self):
        with patch("distllm.cli.models._load_model", return_value=True):
            result = runner.invoke(app, ["model", "load", "some-model"])
        assert result.exit_code == 0, result.output


class TestWebhookTestReportsClientErrors:
    """A 4xx from the endpoint is a failed delivery, not a success.

    ``WebhookManager._deliver`` used to treat every response below 500 as
    success, so a 405 from the target was reported as green "Delivered".
    """

    def _target(self) -> MagicMock:
        target = MagicMock()
        target.url = "https://example.com/hook"
        target.retry_count = 0
        target.timeout_s = 5.0
        target.secret = ""
        target.active = True
        target.consecutive_failures = 0
        target.formatter = None
        return target

    def test_4xx_is_not_reported_as_delivered(self):
        from distllm.core.webhook_manager import WebhookManager

        mgr = WebhookManager()
        target = self._target()

        response = MagicMock()
        response.status_code = 405

        # httpx is imported inside _deliver, so it lives on the httpx module.
        with patch("httpx.post", return_value=response):
            delivery = mgr._deliver(target, MagicMock(value="node.joined"), {"x": 1})

        assert delivery.success is False
        assert delivery.status_code == 405
        assert target.consecutive_failures == 1

    def test_2xx_is_reported_as_delivered(self):
        from distllm.core.webhook_manager import WebhookManager

        mgr = WebhookManager()
        target = self._target()
        target.consecutive_failures = 3

        response = MagicMock()
        response.status_code = 204

        with patch("httpx.post", return_value=response):
            delivery = mgr._deliver(target, MagicMock(value="node.joined"), {"x": 1})

        assert delivery.success is True
        assert target.consecutive_failures == 0


class TestWebhookUnregisterExitCode:
    def test_unregister_unknown_exits_nonzero(self):
        mgr = MagicMock()
        mgr.unregister.return_value = False
        with patch("distllm.cli.webhook.WebhookManager", return_value=mgr):
            result = runner.invoke(
                app, ["config", "webhook", "unregister", "https://example.com/missing"]
            )
        assert result.exit_code == 1, result.output
        assert "Not found" in result.output


class TestCertInfoSelfSigned:
    """A certificate whose issuer is its own subject is self-signed."""

    def test_created_certificate_reports_self_signed_true(self, tmp_path):
        from distllm.core.certificate_manager import CertificateManager

        mgr = CertificateManager(cert_dir=tmp_path)
        mgr.ensure_certificate("testhost", alt_names=[])
        info = mgr.get_certificate_info("testhost")

        assert info is not None
        assert info.is_self_signed is True
        assert info.issuer is not None and "testhost" in info.issuer


class TestDefragRunExitCode:
    """A server-side "not initialized" error must not exit 0."""

    def test_defrag_error_payload_exits_nonzero(self):
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"error": "Defragmenter not initialized"}

        with patch("httpx.post", return_value=response):
            result = runner.invoke(app, ["system", "defrag", "run"])

        assert result.exit_code == 1, result.output
        assert "Defragmenter not initialized" in result.output


class TestPromptShowHint:
    """The not-found hint must name a command that actually exists."""

    def test_hint_points_at_a_real_command(self):
        result = runner.invoke(app, ["model", "prompt", "show", "not-a-real-prompt-id"])
        assert result.exit_code == 1, result.output
        assert "distllm model prompt list" in result.output
        assert "distllm prompt list" not in result.output

    def test_hinted_command_exists(self):
        result = runner.invoke(app, ["model", "prompt", "list"])
        assert result.exit_code == 0, result.output


class TestScheduleVizDefaultPort:
    """schedule-viz talks HTTP to the coordinator API, not the 50050 gRPC port."""

    def test_default_port_is_the_http_api(self):
        result = runner.invoke(app, ["system", "schedule-viz", "--help"])
        assert "50050" not in result.output, result.output
        assert "8000" in result.output


class TestDeployGeometryIsNotInvented:
    """The plan must come from the model's config.json, never a name guess."""

    def test_unknown_model_does_not_claim_7b_32_layers(self):
        result = runner.invoke(
            app,
            ["cluster", "deploy", "totally-unresolvable-model-xyz", "--dry-run"],
        )
        out = result.output
        assert "~7.0B" not in out, out
        assert "16-31" not in out, out
        assert "geometry unknown" in out.lower(), out

    def test_known_model_uses_real_layer_count(self):
        # SmolLM-135M has 30 layers; the old name-pattern guess said 32.
        from distllm.cli.deploy import _estimate_layers

        try:
            layers = _estimate_layers("HuggingFaceTB/SmolLM-135M")
        except Exception:  # model not cached in this environment
            pytest.skip("SmolLM-135M config not present in the local HF cache")
        if layers is None:
            pytest.skip("SmolLM-135M config not present in the local HF cache")
        assert layers == 30
