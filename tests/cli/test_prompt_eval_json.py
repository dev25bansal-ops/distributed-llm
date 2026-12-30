"""Regression tests for the prompt ``--json`` output and ``benchmark eval``.

Two verified defects are pinned here:

1. ``distllm model prompt list --json`` emitted invalid JSON: the document was
   produced by ``json.dumps`` (correctly escaped) and then printed through
   Rich, whose soft-wrapping inserted real newlines inside string values at
   narrow terminal widths. The output is asserted to ``json.load`` at
   ``COLUMNS`` values that force wrapping.

2. ``distllm benchmark eval <model> --benchmarks mmlu`` against the operator's
   own local coordinator failed server-side SSRF validation ("Invalid
   coordinator_url ... host is loopback/private"). The CLI forwarded its own
   loopback base URL as a *server-side fetch target*; it must instead send the
   API's documented "empty = use local coordinator" value for local URLs and
   pass remote URLs through unchanged. Tests exercise the real Typer command
   with the HTTP client mocked, asserting the payload reaches the request
   stage.
"""

from __future__ import annotations

import json
import os
import re

import pytest
from typer.testing import CliRunner

runner = CliRunner()


# ---------------------------------------------------------------------------
# prompts.py -- --json must be parseable at any terminal width
# ---------------------------------------------------------------------------


class RecordingConsole:
    """Stand-in for ``rich.console.Console`` that captures ``print`` calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple, dict]] = []

    def print(self, *args, **kwargs) -> None:  # noqa: D401 - simple recorder
        self.calls.append((args, kwargs))

    @property
    def text(self) -> str:
        return "\n".join(str(a[0]) for a in (c[0] for c in self.calls) if a)


def _prompt_library_stub():
    from unittest.mock import MagicMock

    p = MagicMock()
    p.id = "long-prompt"
    p.category = "general"
    p.name = "Long Prompt"
    # One long, unbroken description: the exact shape Rich soft-wraps mid-token.
    p.description = "A" * 400
    p.tags = ["one", "two", "three", "four", "five"]
    p.prompt = "You are a [bold]test[/bold] assistant. " + "B" * 300
    p.version = "1.0"
    return p


@pytest.mark.parametrize("columns", ["20", "40", "80", "200"])
def test_prompt_list_json_parses_at_any_width(columns):
    """The printed document json.loads at widths that force soft-wrapping."""
    from unittest.mock import patch

    from distllm.cli.prompts import prompt_app

    stub = _prompt_library_stub()
    with (
        patch.dict(os.environ, {"COLUMNS": columns}),
        patch("distllm.cli.prompts.SYSTEM_PROMPTS") as mock_prompts,
    ):
        mock_prompts.values.return_value = [stub]
        result = runner.invoke(prompt_app, ["list", "--json"], catch_exceptions=False)

    assert result.exit_code == 0
    data = json.loads(result.output)  # the defect: JSONDecodeError on control char
    assert data[0]["id"] == "long-prompt"
    assert data[0]["description"] == "A" * 400


def test_prompt_json_printed_without_rich_rewrapping():
    """The JSON path must print verbatim: soft_wrap on, markup/highlight off."""
    from unittest.mock import patch

    from distllm.cli import prompts as prompts_mod

    recorder = RecordingConsole()
    stub = _prompt_library_stub()
    with (
        patch.object(prompts_mod, "_console", recorder),
        patch.object(prompts_mod, "SYSTEM_PROMPTS") as mock_prompts,
    ):
        mock_prompts.values.return_value = [stub]
        prompts_mod.prompt_list(category=None, search=None, json=True)

    assert recorder.calls, "JSON mode printed nothing"
    _, kwargs = recorder.calls[-1]
    assert kwargs.get("soft_wrap") is True
    assert kwargs.get("markup") is False
    assert kwargs.get("highlight") is False
    payload = json.loads(recorder.calls[-1][0][0])
    assert payload[0]["tags"] == ["one", "two", "three", "four", "five"]


def test_prompt_show_json_with_markup_like_content_parses():
    """Prompt text containing Rich markup syntax must survive as JSON text."""
    from unittest.mock import patch

    from distllm.cli.prompts import prompt_app

    with (
        patch.dict(os.environ, {"COLUMNS": "30"}),
        patch("distllm.cli.prompts.get_prompt", return_value=_prompt_library_stub()),
    ):
        result = runner.invoke(
            prompt_app, ["show", "long-prompt", "--json"], catch_exceptions=False
        )

    assert result.exit_code == 0
    data = json.loads(result.output)
    assert data["prompt"].startswith("You are a [bold]test[/bold] assistant.")


# ---------------------------------------------------------------------------
# eval.py -- operator-supplied local coordinator URLs must pass validation
# ---------------------------------------------------------------------------


def _invoke_eval(args: list[str]):
    """Invoke the real ``benchmark eval`` command with the HTTP client mocked.

    Returns ``(result, mock_client_class)``. The mock POSTs a successful
    response so the command proceeds past validation into result rendering.
    """
    from unittest.mock import MagicMock, patch

    from distllm.cli.main import app

    fake_client = MagicMock()
    names = (
        args[args.index("--benchmarks") + 1].split(",")
        if "--benchmarks" in args
        else ["mmlu", "gsm8k"]
    )
    fake_client.post.return_value = {
        "success": True,
        "reports": {
            name: {
                "status": "completed",
                "metrics": {"mean_score": 1.0, "total_samples": 1, "error_samples": 0},
            }
            for name in names
        },
    }

    with patch("distllm.cli.eval.DistLLMClient", return_value=fake_client) as mock_cls:
        result = runner.invoke(app, ["benchmark", "eval", *args], catch_exceptions=False)
    return result, mock_cls, fake_client


def _posted_payload(fake_client) -> dict:
    assert fake_client.post.called, "eval never reached the request stage"
    path, kwargs = fake_client.post.call_args[0][0], fake_client.post.call_args[1]
    assert path == "/v1/eval/run"
    return kwargs["json"]


@pytest.mark.parametrize(
    "args,expected_base",
    [
        # The documented default invocation: localhost:8000.
        (["my-model", "--benchmarks", "mmlu"], "http://localhost:8000"),
        # Explicit --url with a loopback literal.
        (
            ["my-model", "--benchmarks", "mmlu", "--url", "http://127.0.0.1:8000"],
            "http://127.0.0.1:8000",
        ),
        # Legacy --host form.
        (
            ["my-model", "--benchmarks", "mmlu", "--host", "127.0.0.1", "--port", "8000"],
            "http://127.0.0.1:8000",
        ),
        # Private LAN address of the operator's own coordinator.
        (
            ["my-model", "--benchmarks", "mmlu", "--url", "http://192.168.1.20:8000"],
            "http://192.168.1.20:8000",
        ),
    ],
)
def test_eval_local_coordinator_passes_validation_and_reaches_request(args, expected_base):
    """A local operator URL is reached via the client, not fetched server-side."""
    result, mock_cls, fake_client = _invoke_eval(args)

    assert result.exit_code == 0, result.output
    assert "SSRF" not in result.output
    # The CLI still talks to the operator's URL directly...
    assert mock_cls.call_args.kwargs["base_url"] == expected_base
    # ...and does not ask the server to re-fetch its own loopback coordinator.
    payload = _posted_payload(fake_client)
    assert payload["coordinator_url"] == ""
    assert payload["coordinator_url_b"] == ""
    assert payload["model_id"] == "my-model"
    assert payload["benchmarks"] == ["mmlu"]


def test_eval_remote_api_uses_its_own_coordinator_without_a_self_fetch():
    """The target API already owns the model; self-fetch would lose credentials."""
    result, mock_cls, fake_client = _invoke_eval(
        ["my-model", "--benchmarks", "mmlu", "--url", "https://gpu-box.example.com"]
    )

    assert result.exit_code == 0, result.output
    assert mock_cls.call_args.kwargs["base_url"] == "https://gpu-box.example.com"
    payload = _posted_payload(fake_client)
    assert payload["coordinator_url"] == ""
    assert payload["coordinator_url_b"] == ""


def test_eval_local_payload_passes_the_real_server_guard():
    """The payload the CLI builds is accepted by the server's own route.

    Drives the real ``eval_run`` route function with a stubbed service so no
    model work happens: the point is that the SSRF gate no longer rejects the
    operator's own local coordinator.
    """
    import asyncio
    from unittest.mock import MagicMock, patch

    pytest.importorskip("fastapi")
    from distllm.api.routes import eval as server_eval

    _, _, fake_client = _invoke_eval(["my-model", "--benchmarks", "mmlu"])
    payload = _posted_payload(fake_client)

    service = MagicMock()
    service.run_benchmarks.return_value = {
        "mmlu": {
            "status": "completed",
            "metrics": {"mean_score": 1, "total_samples": 1, "error_samples": 0},
        }
    }
    request = server_eval.EvalRunRequest(
        model_id=payload["model_id"],
        benchmarks=payload["benchmarks"],
        coordinator_url=payload["coordinator_url"],
        coordinator_url_b=payload["coordinator_url_b"],
    )
    with patch.object(server_eval, "_get_service", return_value=service):
        response = asyncio.run(server_eval.eval_run(request))

    assert response.success is True, response.error
    assert "SSRF" not in (response.error or "")
    service.run_benchmarks.assert_called_once()

    # The guard itself is untouched: the raw loopback URL is still rejected.
    assert not server_eval._is_safe_coordinator_url("http://localhost:8000")
    assert not server_eval._is_safe_coordinator_url("http://127.0.0.1:8000")


def test_eval_arena_local_url_b_mirrors_url():
    """Arena with only a local --url: both fetch targets fall back to empty."""
    _, _, fake_client = _invoke_eval(["my-model", "--benchmarks", "arena", "--model-b", "other"])
    payload = _posted_payload(fake_client)
    assert payload["coordinator_url"] == ""
    assert payload["coordinator_url_b"] == ""


def test_eval_mixed_local_a_remote_b():
    """Arena with a remote model-B URL forwards only the remote target."""
    _, _, fake_client = _invoke_eval(
        [
            "my-model",
            "--benchmarks",
            "arena",
            "--model-b",
            "other",
            "--url-b",
            "https://gpu-box.example.com",
        ]
    )
    payload = _posted_payload(fake_client)
    assert payload["coordinator_url"] == ""
    assert payload["coordinator_url_b"] == "https://gpu-box.example.com"


def test_eval_local_classifier():
    """Direct coverage of the local-network URL classifier."""
    from distllm.cli.eval import _url_targets_local_network

    for local in (
        "http://localhost:8000",
        "http://LOCALHOST:8000",
        "http://foo.localhost:8000",
        "http://127.0.0.1:8000",
        "http://0.0.0.0:8000",
        "http://192.168.10.5:8000",
        "http://10.0.0.4:9000",
        "http://172.16.5.5:8000",
        "http://169.254.1.1:8000",
        "http://[::1]:8000",
    ):
        assert _url_targets_local_network(local), local

    for remote in (
        "",
        "https://gpu-box.example.com",
        "https://api.example.com/v1",
        "http://8.8.8.8:8000",
    ):
        assert not _url_targets_local_network(remote), remote


def test_eval_rejects_unknown_benchmark_before_request():
    """Validation still exists: an unknown benchmark exits before any request."""
    result, mock_cls, fake_client = _invoke_eval(["my-model", "--benchmarks", "nope"])

    assert result.exit_code == 1
    assert re.search(r"Unknown benchmark", result.output)
    assert not fake_client.post.called


def test_failed_evaluation_retains_json_evidence(tmp_path):
    from unittest.mock import MagicMock, patch

    from distllm.cli.main import app

    output = tmp_path / "failed-evaluation.json"
    payload = {
        "success": False,
        "error": "Inference failed",
        "reports": {"mmlu": {"status": "failed", "metrics": {"error_samples": 1}}},
    }
    client = MagicMock()
    client.post.return_value = payload
    with patch("distllm.cli.eval.DistLLMClient", return_value=client):
        result = runner.invoke(
            app, ["benchmark", "eval", "loaded", "--benchmarks", "mmlu", "--json", str(output)]
        )
    assert result.exit_code == 1
    assert json.loads(output.read_text(encoding="utf-8")) == payload
    assert "Evaluation complete" not in result.output


@pytest.mark.parametrize(
    "reports", [{}, {"mmlu": {"status": "failed"}}, {"gsm8k": {"status": "completed"}}]
)
def test_cli_rejects_incomplete_reports_even_if_server_says_success(tmp_path, reports):
    from unittest.mock import MagicMock, patch

    from distllm.cli.main import app

    client = MagicMock()
    client.post.return_value = {"success": True, "reports": reports}
    output = tmp_path / "incomplete.json"
    with patch("distllm.cli.eval.DistLLMClient", return_value=client):
        result = runner.invoke(
            app, ["benchmark", "eval", "loaded", "--benchmarks", "mmlu", "--json", str(output)]
        )
    assert result.exit_code == 1
    assert json.loads(output.read_text(encoding="utf-8"))["reports"] == reports


@pytest.mark.parametrize("score,exit_code", [(0.5, 1), (1.0, 0)])
def test_custom_jsonl_payload_and_quality_gate(tmp_path, score, exit_code):
    from unittest.mock import MagicMock, patch

    from distllm.cli.main import app

    samples = [{"question": "Return café", "answer": "café", "category": "unicode"}]
    source, output = tmp_path / "workload.jsonl", tmp_path / "report.json"
    source.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples), encoding="utf-8"
    )
    client = MagicMock()
    client.post.return_value = {
        "success": True,
        "reports": {
            "custom": {
                "status": "completed",
                "metrics": {"mean_score": score, "total_samples": 1, "error_samples": 0},
            }
        },
    }
    with patch("distllm.cli.eval.DistLLMClient", return_value=client):
        result = runner.invoke(
            app,
            [
                "benchmark",
                "eval",
                "loaded",
                "--samples-file",
                str(source),
                "--min-score",
                "1",
                "--json",
                str(output),
            ],
        )
    assert result.exit_code == exit_code, result.output
    payload = _posted_payload(client)
    assert payload["benchmarks"] == ["custom"]
    assert payload["samples"] == samples
    evidence = json.loads(output.read_text(encoding="utf-8"))
    assert evidence["quality_gate"] == {"minimum_score": 1.0, "passed": exit_code == 0}


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{}",
        '{"question":"q"}',
        '{"question":"q","answer":" "}',
        '{"question":"q","answer":4}',
        "[1,2]",
        "not-json",
    ],
)
def test_invalid_custom_jsonl_never_reaches_the_api(tmp_path, text):
    from unittest.mock import patch

    from distllm.cli.main import app

    source = tmp_path / "invalid.jsonl"
    source.write_text(text, encoding="utf-8")
    with patch("distllm.cli.eval.DistLLMClient") as client:
        result = runner.invoke(app, ["benchmark", "eval", "loaded", "--samples-file", str(source)])
    assert result.exit_code == 1
    client.assert_not_called()
