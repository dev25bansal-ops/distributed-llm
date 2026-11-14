"""Tests for ``distllm system logs`` exit codes and follow behaviour.

Regression coverage for the verified defect: ``system logs --port 9``
printed "Could not connect" and still exited 0, and ``--follow`` printed a
bare "INFO" line (the whole JSON body parsed as one entry) and exited 0.
A failed log fetch must exit nonzero.
"""

from __future__ import annotations

import socket

import pytest
import typer
from typer.testing import CliRunner

from distllm.cli.main import app

runner = CliRunner()


def _dead_port() -> int:
    """A localhost port with nothing listening on it (bind, then release)."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


class TestLogsExitCodes:
    def test_dead_port_exits_nonzero(self):
        port = _dead_port()
        result = runner.invoke(app, ["system", "logs", "stream", "--port", str(port)])
        assert result.exit_code != 0, result.output
        assert "Could not connect" in result.output

    def test_dead_port_follow_exits_nonzero(self):
        port = _dead_port()
        result = runner.invoke(
            app, ["system", "logs", "stream", "--port", str(port), "--follow"]
        )
        assert result.exit_code != 0, result.output
        assert "Could not connect" in result.output

    def test_follow_cannot_connect_raises_typer_exit(self):
        from distllm.cli.logs import _stream_logs

        with pytest.raises(typer.Exit) as excinfo:
            _stream_logs("127.0.0.1", _dead_port(), follow=True, lines=5)
        assert excinfo.value.exit_code == 1


class TestLogsServerResponses:
    """Server reachable but answering badly must also exit nonzero."""

    @pytest.fixture
    def server(self):
        """Tiny HTTP server on a loopback port; response comes from `respond`."""
        import http.server
        import threading

        state = {"status": 200, "body": ""}

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                payload = state["body"].encode()
                self.send_response(state["status"])
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        state["port"] = httpd.server_address[1]
        yield state
        httpd.shutdown()
        httpd.server_close()

    def test_non_200_exits_nonzero(self, server):
        from distllm.cli.logs import _stream_logs

        server["status"] = 500
        server["body"] = '{"error": {"message": "boom"}}'
        with pytest.raises(typer.Exit) as excinfo:
            _stream_logs("127.0.0.1", server["port"])
        assert excinfo.value.exit_code == 1

    def test_malformed_payload_exits_nonzero(self, server):
        from distllm.cli.logs import _stream_logs

        server["body"] = '{"not_logs": true}'
        with pytest.raises(typer.Exit) as excinfo:
            _stream_logs("127.0.0.1", server["port"])
        assert excinfo.value.exit_code == 1

    def test_follow_with_no_entries_exits_nonzero(self, server):
        from distllm.cli.logs import _stream_logs

        server["body"] = '{"logs": []}'
        with pytest.raises(typer.Exit) as excinfo:
            _stream_logs("127.0.0.1", server["port"], follow=True)
        assert excinfo.value.exit_code == 1

    def test_follow_prints_real_entries_then_stops(self, server):
        from rich.console import Console

        import distllm.cli.logs as logs_mod

        server["body"] = (
            '{"logs": ['
            '{"timestamp": "t2", "level": "ERROR", "module": "worker", "message": "boom"},'
            '{"timestamp": "t1", "level": "INFO", "module": "coordinator", "message": "started"}'
            "]}"
        )
        console = Console(record=True, width=200)
        original = logs_mod.console
        logs_mod.console = console
        try:
            # One poll only: entry count > 0, so follow returns cleanly.
            logs_mod._stream_logs(
                "127.0.0.1", server["port"], follow=True, max_polls=1,
                poll_interval=0.01,
            )
        finally:
            logs_mod.console = original
        out = console.export_text()
        assert "started" in out
        assert "boom" in out
        assert "ERROR" in out
        # Oldest-first within the poll even though the server is newest-first.
        assert out.index("started") < out.index("boom")

    def test_non_follow_lists_entries(self, server):
        from rich.console import Console

        import distllm.cli.logs as logs_mod

        server["body"] = (
            '{"logs": [{"timestamp": "t1", "level": "INFO", "message": "hello"}]}'
        )
        console = Console(record=True, width=200)
        original = logs_mod.console
        logs_mod.console = console
        try:
            logs_mod._stream_logs("127.0.0.1", server["port"])
        finally:
            logs_mod.console = original
        assert "hello" in console.export_text()

    def test_component_filter_is_client_side(self, server):
        from rich.console import Console

        import distllm.cli.logs as logs_mod

        server["body"] = (
            '{"logs": ['
            '{"timestamp": "t1", "level": "INFO", "module": "coordinator", "message": "keep"},'
            '{"timestamp": "t2", "level": "INFO", "module": "worker", "message": "drop"}'
            "]}"
        )
        console = Console(record=True, width=200)
        original = logs_mod.console
        logs_mod.console = console
        try:
            logs_mod._stream_logs("127.0.0.1", server["port"], component="coordinator")
        finally:
            logs_mod.console = original
        out = console.export_text()
        assert "keep" in out
        assert "drop" not in out
