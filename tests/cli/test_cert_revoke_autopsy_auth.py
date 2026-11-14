"""Regression tests: honest cert revoke and honest cluster autopsy.

Defects pinned here (verified by driving the real commands):

1. ``distllm security cert revoke <host> --dir <emptydir>`` printed
   "Revoked: <host>" and exited 0 while nothing was revoked. With a real
   certificate present it deleted the .crt/.key but wrote no revocation
   record anywhere, so a revoked certificate left no durable evidence.

2. ``distllm cluster autopsy`` exited 0 and printed "Health: healthy" while
   every admin section of the generated report was
   ``{"error": {"message": "Unauthorized: invalid API key", "code": "401"}}``
   -- the autopsy fetched admin routes without the API key every other CLI
   command sends via ``resolve_api_key``, and a report full of 401s was
   zipped and reported as success.
"""

from __future__ import annotations

import json
import zipfile
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

runner = CliRunner()

UNAUTHORIZED_BODY = {"error": {"message": "Unauthorized: invalid API key", "code": "401"}}


def _write_dummy_cert(cert_dir, common_name="node1.example.com"):
    """Real files on disk; contents need not be a parseable X.509.

    ``revoke`` needs only the .crt/.key to exist; the serial is best-effort
    (``_cert_serial`` returns None for unparseable PEM).
    """
    cert = cert_dir / f"{common_name}.crt"
    key = cert_dir / f"{common_name}.key"
    cert.write_text("-----BEGIN CERTIFICATE-----\nnot-a-real-cert\n-----END CERTIFICATE-----\n")
    key.write_text("-----BEGIN RSA PRIVATE KEY-----\nnot-a-real-key\n-----END RSA PRIVATE KEY-----\n")
    return cert, key


# ===========================================================================
# security cert revoke
# ===========================================================================


class TestCertRevokeLeavesEvidence:
    def test_revoke_missing_cert_exits_nonzero(self, tmp_path):
        """Old behavior: printed "Revoked" and exited 0 on an empty dir."""
        from distllm.cli.cert import cert_app

        result = runner.invoke(
            cert_app, ["revoke", "ghost.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 1
        assert "Revoked" not in result.output.replace("Nothing was revoked", "")
        assert "not found" in result.output.lower()
        # Nothing was written on a failed revoke.
        assert not (tmp_path / "revocations.json").exists()

    def test_revoke_real_cert_writes_revocation_record(self, tmp_path):
        from distllm.cli.cert import cert_app

        cert, key = _write_dummy_cert(tmp_path)
        result = runner.invoke(
            cert_app, ["revoke", "node1.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        assert "Revoked" in result.output

        ledger_path = tmp_path / "revocations.json"
        assert ledger_path.exists(), "revoke deleted the cert but left no record"
        entries = json.loads(ledger_path.read_text(encoding="utf-8"))["revoked"]
        assert "node1.example.com" in entries
        record = entries["node1.example.com"]
        assert record["host"] == "node1.example.com"
        assert record["revoked_at"]  # non-empty ISO timestamp

        # Files are still removed.
        assert not cert.exists()
        assert not key.exists()

    def test_second_revoke_reports_already_revoked(self, tmp_path):
        from distllm.cli.cert import cert_app

        _write_dummy_cert(tmp_path)
        first = runner.invoke(
            cert_app, ["revoke", "node1.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )
        assert first.exit_code == 0

        second = runner.invoke(
            cert_app, ["revoke", "node1.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )
        # Not a fresh success and not a bare "not found": the durable record
        # proves the revocation already happened.
        assert second.exit_code == 1
        assert "already revoked" in second.output.lower()

    def test_info_reflects_revocation(self, tmp_path):
        from distllm.cli.cert import cert_app

        _write_dummy_cert(tmp_path)
        runner.invoke(
            cert_app, ["revoke", "node1.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )

        info = runner.invoke(
            cert_app, ["info", "node1.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )
        assert info.exit_code == 1
        assert "revoked" in info.output.lower()

    def test_revocation_ledger_survives_other_revocations(self, tmp_path):
        from distllm.cli.cert import cert_app

        _write_dummy_cert(tmp_path, "a.example.com")
        _write_dummy_cert(tmp_path, "b.example.com")
        for host in ("a.example.com", "b.example.com"):
            result = runner.invoke(
                cert_app, ["revoke", host, "--dir", str(tmp_path)],
                catch_exceptions=False,
            )
            assert result.exit_code == 0

        entries = json.loads(
            (tmp_path / "revocations.json").read_text(encoding="utf-8")
        )["revoked"]
        assert set(entries) == {"a.example.com", "b.example.com"}

    def test_real_cert_serial_is_recorded(self, tmp_path):
        """A parseable certificate's serial lands in the ledger."""
        pytest.importorskip("cryptography")
        from cryptography import x509

        from distllm.cli.cert import cert_app
        from distllm.core.certificate_manager import CertificateManager

        mgr = CertificateManager(cert_dir=str(tmp_path))
        info = mgr.ensure_certificate("real.example.com")
        with open(info.cert_path, "rb") as fh:
            serial = str(x509.load_pem_x509_certificate(fh.read()).serial_number)

        result = runner.invoke(
            cert_app, ["revoke", "real.example.com", "--dir", str(tmp_path)],
            catch_exceptions=False,
        )
        assert result.exit_code == 0
        entries = json.loads(
            (tmp_path / "revocations.json").read_text(encoding="utf-8")
        )["revoked"]
        assert entries["real.example.com"]["serial"] == serial


# ===========================================================================
# cluster autopsy auth
# ===========================================================================


def _route_aware_get(admin_status=401):
    """Fake httpx.get: /health is open, admin routes answer with *admin_status*."""

    def fake_get(url, timeout=None, headers=None):
        resp = MagicMock()
        if str(url).endswith("/health"):
            resp.status_code = 200
            resp.json.return_value = {"status": "healthy", "nodes": 2}
            resp.text = '{"status": "healthy"}'
        elif str(url).endswith("/metrics"):
            resp.status_code = 200
            resp.text = "distllm_requests_total 10\n"
        else:
            resp.status_code = admin_status
            if admin_status == 401:
                resp.json.return_value = UNAUTHORIZED_BODY
                resp.text = json.dumps(UNAUTHORIZED_BODY)
            else:
                resp.json.return_value = {"ok": True}
                resp.text = '{"ok": true}'
        resp.headers = headers or {}
        return resp

    return fake_get


class TestAutopsySurfacesAuthFailures:
    @patch("distllm.cli.autopsy.resolve_api_key", return_value="sk-test-key")
    @patch("distllm.cli.autopsy.httpx.get")
    def test_all_admin_sections_401_exits_nonzero_with_warning(
        self, mock_get, mock_key, tmp_path, capsys
    ):
        """Old behavior: exit 0, "Health: healthy", zip full of 401 bodies."""
        from distllm.cli.autopsy import collect_autopsy

        mock_get.side_effect = _route_aware_get(admin_status=401)
        out_zip = tmp_path / "report.zip"

        with pytest.raises(SystemExit) as exc:
            collect_autopsy(
                "localhost", 8000, 60, str(out_zip),
                quick=False,
            )
        assert exc.value.code == 1

        captured = capsys.readouterr()
        combined = captured.out + captured.err
        assert "401" in combined and "rejected" in combined
        # The misleading "healthy" line must not be the takeaway when the
        # admin sections were all rejected.
        assert "Health: healthy" not in captured.out

        # The report was still written (post-mortem tool: never lose data),
        # and it marks the auth failures.
        assert out_zip.exists()
        with zipfile.ZipFile(out_zip) as zf:
            report = json.loads(zf.read("report.json"))
        assert set(report["auth_failures"]) >= {
            "nodes", "scheduler", "cache", "recent_requests"
        }

    @patch("distllm.cli.autopsy.resolve_api_key", return_value="sk-test-key")
    @patch("distllm.cli.autopsy.httpx.get")
    def test_single_section_401_warns_but_succeeds(
        self, mock_get, mock_key, tmp_path, capsys
    ):
        """Partial failure: report is still useful, so warn and exit 0."""
        from distllm.cli.autopsy import collect_autopsy

        good = _route_aware_get(admin_status=200)

        def selective(url, timeout=None, headers=None):
            if "/v1/debug/recent" in str(url):
                resp = MagicMock()
                resp.status_code = 401
                resp.json.return_value = {
                    "detail": "Invalid admin key"
                }
                resp.text = '{"detail": "Invalid admin key"}'
                return resp
            return good(url, timeout=timeout, headers=headers)

        mock_get.side_effect = selective
        out_zip = tmp_path / "partial.zip"
        result = collect_autopsy("localhost", 8000, 60, str(out_zip))

        assert result == str(out_zip)
        captured = capsys.readouterr()
        assert "recent_requests" in captured.err
        assert "401" in captured.err

    @patch("distllm.cli.autopsy.resolve_api_key", return_value="sk-test-key")
    @patch("distllm.cli.autopsy.httpx.get")
    def test_api_key_is_sent_as_bearer_on_admin_fetches(
        self, mock_get, mock_key, tmp_path
    ):
        """The defect: autopsy sent no key at all on its admin fetches."""
        from distllm.cli.autopsy import collect_autopsy

        mock_get.side_effect = _route_aware_get(admin_status=200)
        collect_autopsy("localhost", 8000, 60, str(tmp_path / "r.zip"))

        assert mock_get.call_count >= 5
        for call in mock_get.call_args_list:
            headers = call.kwargs.get("headers") or {}
            assert headers.get("Authorization") == "Bearer sk-test-key", (
                f"missing bearer on {call.args[0]}"
            )

    @patch("distllm.cli.autopsy.resolve_api_key", return_value=None)
    @patch("distllm.cli.autopsy.httpx.get")
    def test_no_key_available_sends_no_header(self, mock_get, mock_key, tmp_path):
        from distllm.cli.autopsy import collect_autopsy

        mock_get.side_effect = _route_aware_get(admin_status=200)
        collect_autopsy("localhost", 8000, 60, str(tmp_path / "r.zip"))

        for call in mock_get.call_args_list:
            headers = call.kwargs.get("headers") or {}
            assert "Authorization" not in headers

    @patch("distllm.cli.autopsy.resolve_api_key", return_value="sk-test-key")
    @patch("distllm.cli.autopsy.httpx.get")
    def test_health_401_in_quick_mode_is_not_healthy(
        self, mock_get, mock_key, tmp_path, capsys
    ):
        from distllm.cli.autopsy import collect_autopsy

        def fake_get(url, timeout=None, headers=None):
            resp = MagicMock()
            resp.status_code = 401
            resp.json.return_value = UNAUTHORIZED_BODY
            resp.text = json.dumps(UNAUTHORIZED_BODY)
            return resp

        mock_get.side_effect = fake_get
        with pytest.raises(SystemExit) as exc:
            collect_autopsy("localhost", 8000, 60, str(tmp_path / "q.zip"), quick=True)
        assert exc.value.code == 1
        captured = capsys.readouterr()
        assert "401" in (captured.out + captured.err)
        assert "Health: healthy" not in captured.out

    def test_auth_failure_detector_does_not_flag_debug_history(self):
        """A past request that returned 401 inside /v1/debug/recent is data."""
        from distllm.cli.autopsy import _looks_like_auth_failure

        section = {
            "requests": [
                {"path": "/v1/chat", "status_code": 401,
                 "error": {"message": "Unauthorized: invalid API key", "code": "401"}},
                {"path": "/health", "status_code": 200},
            ]
        }
        assert _looks_like_auth_failure(section) is False
        # But a top-level auth envelope is detected (string and int codes).
        assert _looks_like_auth_failure(UNAUTHORIZED_BODY) is True
        assert _looks_like_auth_failure(
            {"error": {"message": "nope", "code": 401}}
        ) is True
        assert _looks_like_auth_failure({"detail": "Invalid admin key"}) is True
