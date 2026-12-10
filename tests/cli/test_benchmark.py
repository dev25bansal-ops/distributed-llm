"""Tests: CLI benchmark command — run, JSON output, compare."""

import json
from unittest.mock import MagicMock, patch

import httpx
import pytest
from typer.testing import CliRunner

from rich.console import Console


class TestRunBenchmarks:
    def test_run_benchmarks_success(self):
        from distllm.cli.benchmark import _run_benchmarks

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": "Hello world test output"}],
            "usage": {"completion_tokens": 5},
        }

        console = Console(quiet=True)

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_resp
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            results = _run_benchmarks("model", "localhost", 8000, 3, 64, console)

            assert len(results) == 3
            for r in results:
                assert "prompt" in r
                assert "elapsed" in r
                assert "tokens" in r
                assert "tokens_per_sec" in r
                assert r["tokens"] == 5

    def test_run_benchmarks_connection_error(self):
        from distllm.cli.benchmark import _run_benchmarks

        console = Console(quiet=True)

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.ConnectError("refused")
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            results = _run_benchmarks("model", "localhost", 8000, 3, 64, console)
            assert results == []

    def test_run_benchmarks_http_error(self):
        from distllm.cli.benchmark import _run_benchmarks

        mock_resp = MagicMock()
        mock_resp.status_code = 500

        console = Console(quiet=True)

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_resp
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            results = _run_benchmarks("model", "localhost", 8000, 2, 64, console)
            assert results == []


class TestPrintResults:
    def test_print_results_empty(self):
        from distllm.cli.benchmark import _print_results

        console = Console(quiet=True)
        _print_results([], console)

    def test_print_results_valid(self):
        from distllm.cli.benchmark import _print_results

        console = Console(quiet=True)
        results = [
            {"prompt": "test", "elapsed": 1.0, "tokens": 10, "tokens_per_sec": 10.0},
            {"prompt": "test2", "elapsed": 2.0, "tokens": 20, "tokens_per_sec": 10.0},
        ]
        avg = _print_results(results, console)
        assert avg is not None
        assert len(avg) == 3


class TestBenchmarkJson:
    def test_run_benchmark_json_success(self):
        from distllm.cli.benchmark import run_benchmark_json

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": "output text here"}],
            "usage": {"completion_tokens": 3},
        }

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_resp
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result_json = run_benchmark_json("model", "localhost", 8000, 2, 64, False)
            data = json.loads(result_json)
            assert "avg_latency_seconds" in data
            assert "avg_throughput_tps" in data
            assert data["num_runs"] == 2

    def test_run_benchmark_json_no_results(self):
        from distllm.cli.benchmark import run_benchmark_json

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.side_effect = httpx.ConnectError("refused")
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result_json = run_benchmark_json("model", "localhost", 8000, 2, 64, False)
            data = json.loads(result_json)
            assert "error" in data
            assert data["ok"] is False


class TestBenchmarkJsonCI:
    """Regression tests: `benchmark run --json` must be CI-parseable.

    Before the fix a Rich spinner line ("⠧ Running benchmarks...") was
    printed to stdout ahead of the JSON, so json.load failed on line 1; and
    a dead server printed an error and exited 0 -- a false CI pass with
    zero data.
    """

    def _invoke(self, *args):
        from distllm.cli.main import app

        return CliRunner().invoke(app, list(args))

    def test_json_output_stdout_is_only_json_on_dead_port(self):
        result = self._invoke(
            "benchmark", "run", "--model", "m", "--port", "59998",
            "--prompts", "1", "--max-tokens", "2", "--json",
        )
        # The whole stdout document must parse; no spinner, no Rich table.
        data = json.loads(result.stdout)
        assert data["ok"] is False
        assert "error" in data
        assert data["results"] == []

    def test_json_dead_port_exits_nonzero(self):
        result = self._invoke(
            "benchmark", "run", "--model", "m", "--port", "59998",
            "--prompts", "1", "--max-tokens", "2", "--json",
        )
        assert result.exit_code != 0

    def test_json_spinner_goes_to_stderr_not_stdout(self):
        result = self._invoke(
            "benchmark", "run", "--model", "m", "--port", "59998",
            "--prompts", "1", "--max-tokens", "2", "--json",
        )
        assert "Running benchmarks" not in result.stdout
        # Diagnostics are still surfaced, just on stderr.
        assert "Running benchmarks" in (result.stderr or "")

    def test_json_success_exits_zero_and_parses(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": "output text"}],
            "usage": {"completion_tokens": 3},
        }

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_resp
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            result = self._invoke(
                "benchmark", "run", "--model", "m", "--port", "8000",
                "--prompts", "2", "--max-tokens", "4", "--json",
            )

        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["ok"] is True
        assert data["num_runs"] == 2

    def test_json_success_preserves_long_prompts_unwrapped(self):
        """Rich wrapping at terminal width used to corrupt long JSON lines."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": "x"}],
            "usage": {"completion_tokens": 1},
        }

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_resp
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            from distllm.cli.benchmark import run_benchmark_json

            payload = json.loads(
                run_benchmark_json("m", "localhost", 8000, 10, 4, False)
            )

        # TEST_PROMPTS entries are long; every prompt must round-trip intact.
        for entry in payload["results"]:
            assert entry["prompt"] in [
                "Once upon a time in a distant galaxy,",
                "The quick brown fox jumps over",
                "In the beginning, there was",
                "Artificial intelligence is transforming",
                "Distributed computing allows us to",
                "Machine learning models can be",
                "The future of technology depends on",
                "Cloud computing has revolutionized how we",
                "Neural networks are designed to",
                "Natural language processing enables computers to",
            ]


class TestBenchmarkCompare:
    def test_compare_with_baseline(self, tmp_path):
        from distllm.cli.benchmark import run_benchmark_compare

        baseline = {
            "model": "model",
            "avg_latency_seconds": 1.0,
            "avg_throughput_tps": 10.0,
            "avg_tokens": 10.0,
        }
        baseline_path = tmp_path / "baseline.json"
        baseline_path.write_text(json.dumps(baseline))

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"text": "output"}],
            "usage": {"completion_tokens": 5},
        }

        console = Console(quiet=True)

        with patch("distllm.cli.benchmark.httpx.Client") as mock_client_cls:
            mock_client = MagicMock()
            mock_client.post.return_value = mock_resp
            mock_client.__enter__ = MagicMock(return_value=mock_client)
            mock_client.__exit__ = MagicMock(return_value=False)
            mock_client_cls.return_value = mock_client

            run_benchmark_compare(
                "model", "localhost", 8000, 2, 64,
                str(baseline_path), False, console,
            )
