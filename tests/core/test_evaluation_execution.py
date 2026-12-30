"""Exercise the public evaluation engine, including failed inference and reports."""

from __future__ import annotations

import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from distllm.api.services.eval_service import EvalService
from distllm.core import evaluation as engine
from distllm.core import evaluation_harness as public
from distllm.core.evaluation.loaders import (
    _ArenaLoader,
    _GSM8KLoader,
    _HumanEvalLoader,
    _MMLULoader,
    _MTBenchLoader,
)
from distllm.core.evaluation.scorers import _ArenaScorer, _ExactMatchScorer, _MTBenchScorer


def test_public_evaluation_uses_the_shared_engine():
    assert public.EvalRunner is engine.EvalRunner
    assert public.EvalSample is engine.EvalSample
    assert public.EvalStatus is engine.EvalStatus


@pytest.mark.parametrize("failed", [1, 2])
def test_inference_errors_fail_the_report_and_reduce_the_score(failed):
    results = [public.EvalResult(public.EvalSample(question="q"), "answer", score=1, latency_ms=10)]
    results += [
        public.EvalResult(public.EvalSample(question="q"), "", error="HTTP 503")
        for _ in range(failed)
    ]
    report = public.ReportGenerator().generate("loaded", "workload", {}, results, 1)
    assert report.status == public.EvalStatus.FAILED
    assert report.metrics["accuracy"] == round(1 / (1 + failed), 4)
    assert report.metrics["error_samples"] == failed


def test_no_samples_cannot_produce_a_completed_evaluation():
    report = public.ReportGenerator().generate("loaded", "workload", {}, [], 0)
    assert report.status == public.EvalStatus.FAILED


def test_single_success_has_measured_tail_latency():
    result = public.EvalResult(public.EvalSample(question="q"), "answer", score=1, latency_ms=37)
    report = public.ReportGenerator().generate("loaded", "workload", {}, [result], 1)
    assert report.status == public.EvalStatus.COMPLETED
    assert report.metrics["p95_latency_ms"] == 37
    assert report.metrics["p99_latency_ms"] == 37


def test_a_different_model_cannot_be_stamped_onto_local_results(tmp_path):
    class Coordinator:
        model_name = "loaded"

        def generate(self, **kwargs):
            pytest.fail("wrong model must be refused before generation")

    runner = public.EvalRunner(coordinator=Coordinator(), db_path=tmp_path / "eval.db")
    try:
        with pytest.raises(ValueError, match="model"):
            runner._generate("q", model_id="different")
    finally:
        runner.close()


def test_configured_judge_reaches_the_actual_scorer(tmp_path):
    runner = public.EvalRunner(
        db_path=tmp_path / "eval.db",
        api_key="test-judge-only",
        judge_model="test-judge",
        judge_api_base="https://judge.example/v1",
    )
    try:
        scorer = runner._get_scorer("mt_bench")
        assert scorer._judge_model == "test-judge"
        assert scorer._api_base == "https://judge.example/v1"
        assert scorer._api_key.get() == "test-judge-only"
    finally:
        runner.close()


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.1, 1.1])
def test_invalid_scorer_output_fails_instead_of_polluting_json(score):
    result = public.EvalResult(public.EvalSample(question="q"), "a", score=score)
    report = public.ReportGenerator().generate("m", "custom", {}, [result], 0)
    assert report.status == public.EvalStatus.FAILED
    assert report.metrics["accuracy"] == 0
    json.dumps(report.metrics, allow_nan=False)
    assert result.error


def test_failed_samples_reduce_category_accuracy_and_median_is_arithmetic():
    results = [
        public.EvalResult(public.EvalSample("q", category="math"), "a", score=score)
        for score in (0.2, 0.8)
    ]
    results.append(
        public.EvalResult(public.EvalSample("q", category="math"), "", error="unavailable")
    )
    report = public.ReportGenerator().generate("m", "custom", {}, results, 0)
    assert report.metrics["median_score"] == 0.5
    assert report.metrics["math_accuracy"] == 0.3333


@pytest.mark.parametrize("loader", [_MMLULoader, _GSM8KLoader])
@pytest.mark.parametrize("missing", [True, False])
def test_no_toy_questions_when_dataset_dependency_or_download_fails(monkeypatch, loader, missing):
    def unavailable(*args, **kwargs):
        raise OSError("offline fixture")

    monkeypatch.setitem(
        sys.modules,
        "datasets",
        None if missing else types.SimpleNamespace(load_dataset=unavailable),
    )
    with pytest.raises(RuntimeError, match="requires|no substitute"):
        loader(num_samples=2).load()


@pytest.mark.parametrize("loader", [_HumanEvalLoader, _MTBenchLoader, _ArenaLoader])
def test_unimplemented_protocols_do_not_emit_benchmark_scores(loader):
    with pytest.raises(NotImplementedError, match="unavailable"):
        loader().load()


def test_mmlu_choices_and_reference_survive_loading_formatting_and_scoring(monkeypatch, tmp_path):
    calls = []

    class Dataset(list):
        def shuffle(self, seed):
            assert seed == 42
            return self

        def select(self, indices):
            return [self[i] for i in indices]

    def load(*args, **kwargs):
        calls.append((args, kwargs))
        return Dataset(
            [
                {
                    "question": "Select the second option",
                    "choices": ["one", "two", "three", "four"],
                    "answer": 1,
                    "subject": "fixture",
                }
            ]
        )

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load))

    class Coordinator:
        model_name = "loaded"

        def generate(self, prompt, **kwargs):
            assert "B. two" in prompt and "D. four" in prompt
            return "B"

    runner = public.EvalRunner(coordinator=Coordinator(), db_path=tmp_path / "eval.db")
    try:
        report = runner.run_heim("mmlu", model_id="loaded", num_samples=1)
        assert report.status == public.EvalStatus.COMPLETED
        assert report.metrics["accuracy"] == 1
        assert report.results[0].sample.answer == "B"
        assert calls[0][0] == ("cais/mmlu", "all")
        assert calls[0][1]["revision"] == report.config["dataset_revision"]
        assert len(report.config["dataset_revision"]) == 40
    finally:
        runner.close()


@pytest.mark.parametrize(
    "prediction,expected", [("42", 1), ("reasoning then #### 42", 1), ("142", 0), ("no answer", 0)]
)
def test_gsm8k_uses_final_reference_answer(prediction, expected):
    sample = public.EvalSample("q", "Compute 6*7 = 42.\n#### 42")
    assert _ExactMatchScorer("gsm8k").score(sample, prediction) == expected


@pytest.mark.parametrize(
    "prediction,expected",
    [("A", 1), ("A.", 1), ("Paris", 0), ("A B C D", 0), ("The answer is B", 0)],
)
def test_mmlu_cannot_pass_by_substring(prediction, expected):
    assert _ExactMatchScorer("mmlu").score(public.EvalSample("q", "A"), prediction) == expected


@pytest.mark.parametrize("scorer", [_MTBenchScorer, _ArenaScorer])
def test_missing_judge_fails_without_a_length_score(monkeypatch, scorer):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="no heuristic"):
        scorer().score(public.EvalSample('{"turns": ["q"]}'), "answer" * 100)


def test_custom_workload_runs_every_row_and_persists_failure_evidence(tmp_path):
    class Coordinator:
        model_name = "loaded"

        def generate(self, prompt, **kwargs):
            assert kwargs["temperature"] == 0
            if prompt == "user: fail":
                raise RuntimeError("inference fixture failure")
            return " Paris \n" if prompt == "user: capital" else "not Paris"

    runner = public.EvalRunner(coordinator=Coordinator(), db_path=tmp_path / "eval.db")
    samples = [
        public.EvalSample(q, "Paris", category="fixture") for q in ("capital", "wrong", "fail")
    ]
    try:
        report = runner.run_custom(samples, model_id="loaded", workload_name="fixture")
        assert report.status == public.EvalStatus.FAILED
        assert report.metrics["accuracy"] == 0.3333
        assert report.metrics["fixture_accuracy"] == 0.3333
        assert report.metrics["error_samples"] == 1
        assert [r.prediction for r in report.results] == [" Paris \n", "not Paris", ""]
        assert report.config["dataset_source"] == "user_supplied"
        assert report.config["scoring_method"] == "normalized_exact_match_v1"
        assert len(report.config["dataset_sha256"]) == 64
        assert len(runner.get_report_results(report.report_id)) == 3
        again = runner.run_custom(samples, model_id="loaded")
        assert again.config["dataset_sha256"] == report.config["dataset_sha256"]
        changed = runner.run_custom([public.EvalSample("capital", "London")], model_id="loaded")
        assert changed.config["dataset_sha256"] != report.config["dataset_sha256"]
    finally:
        runner.close()


def test_service_keeps_completed_workload_when_another_benchmark_is_unavailable(tmp_path):
    class Coordinator:
        model_name = "loaded"

        def generate(self, **kwargs):
            return "yes"

    service = EvalService(Coordinator())
    service._runner = public.EvalRunner(
        coordinator=service._coordinator, db_path=tmp_path / "eval.db"
    )
    try:
        reports = service.run_benchmarks(
            "loaded",
            ["humaneval", "custom"],
            samples=[{"question": "q", "answer": "yes"}],
        )
        assert reports["humaneval"]["status"] == "failed"
        assert "unavailable" in reports["humaneval"]["config"]["failure_reason"]
        assert reports["custom"]["status"] == "completed"
        assert len(service.list_reports()) == 2
    finally:
        service.close()
    assert service._runner is None


def test_remote_target_takes_priority_and_uses_only_explicit_credentials(monkeypatch, tmp_path):
    import httpx

    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), payload))
            if self.headers.get("Authorization") != "Bearer fixture-key":
                self.send_response(401)
                self.end_headers()
                return
            body = json.dumps(
                {
                    "choices": [{"message": {"content": "remote"}}],
                    "usage": {"prompt_tokens": 7, "completion_tokens": 2},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class Coordinator:
        model_name = "local"

        def generate(self, **kwargs):
            pytest.fail("An explicit remote target must not evaluate the local model")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("DISTLLM_API_KEY", "do-not-forward")
    monkeypatch.setenv("API_KEY", "do-not-forward-either")
    runner = public.EvalRunner(
        coordinator=Coordinator(), db_path=tmp_path / "eval.db", coordinator_api_key="fixture-key"
    )
    anonymous = public.EvalRunner(db_path=tmp_path / "anonymous.db")
    try:
        text, _, prompt_tokens, generated_tokens = runner._generate("q", coordinator_url=url)
        assert (text, prompt_tokens, generated_tokens) == ("remote", 7, 2)
        assert requests[0] == (
            "/v1/chat/completions",
            "Bearer fixture-key",
            {
                "model": "distributed-llm",
                "messages": [{"role": "user", "content": "q"}],
                "max_tokens": 256,
                "temperature": 0.0,
            },
        )
        with pytest.raises(httpx.HTTPStatusError):
            anonymous._generate("q", coordinator_url=url)
        assert requests[1][1] is None
    finally:
        runner.close()
        anonymous.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize(
    "metrics",
    [
        {},
        {"total_samples": 0, "error_samples": 0, "mean_score": 1},
        {"total_samples": 2, "error_samples": 1, "mean_score": 1},
        {"total_samples": 1, "error_samples": 0, "mean_score": float("inf")},
        {"total_samples": 1, "error_samples": 0, "mean_score": 1.1},
    ],
)
def test_invalid_completed_looking_metrics_are_refused(metrics):
    from distllm.core.evaluation.validation import reports_completed

    assert not reports_completed(
        {"custom": {"status": "completed", "metrics": metrics}}, ["custom"]
    )


def test_local_evaluation_uses_the_chat_template_and_records_revision(tmp_path):
    class Tokenizer:
        name_or_path = "fixture"
        chat_template = "fixture"

        def apply_chat_template(self, messages, tokenize, add_generation_prompt):
            assert messages == [{"role": "user", "content": "q"}]
            assert tokenize is False and add_generation_prompt is True
            return "<user>q</user><assistant>"

    class Coordinator:
        model_name, model_revision = "fixture", "revision-fixture"
        tokenizer = Tokenizer()

        def generate(self, prompt, **kwargs):
            assert prompt == "<user>q</user><assistant>"
            return "yes"

    runner = public.EvalRunner(coordinator=Coordinator(), db_path=tmp_path / "eval.db")
    try:
        report = runner.run_custom([public.EvalSample("q", "yes")], model_id="fixture")
        assert report.metrics["accuracy"] == 1
        assert report.config["model_revision"] == "revision-fixture"
    finally:
        runner.close()


def test_database_respects_the_server_data_directory(monkeypatch, tmp_path):
    from distllm.core.evaluation.db import EvalDB

    monkeypatch.setenv("DISTLLM_DATA_DIR", str(tmp_path))
    db = EvalDB()
    try:
        db.initialize()
        assert (tmp_path / "eval_results.db").is_file()
    finally:
        db.close()


def test_worker_does_not_drop_a_sample_when_a_future_exits_without_a_result():
    from distllm.core.evaluation.worker import _WorkerPool

    def generate(prompt):
        if prompt == "exit":
            raise SystemExit("fixture")
        return "answer", 1.0, 1, 1

    results = _WorkerPool(max_workers=1).run(
        [public.EvalSample("ok"), public.EvalSample("exit")], generate
    )
    assert len(results) == 2
    assert results[0].prediction == "answer"
    assert results[1].error


@pytest.mark.parametrize("scorer", [_MTBenchScorer, _ArenaScorer])
def test_failing_judge_never_becomes_a_heuristic_score(monkeypatch, scorer):
    import httpx

    def unavailable(*args, **kwargs):
        raise httpx.ConnectError("fixture offline")

    monkeypatch.setattr(httpx, "post", unavailable)
    with pytest.raises((httpx.ConnectError, RuntimeError)):
        scorer(api_key="fixture-judge").score(public.EvalSample('{"turns":["q"]}'), "answer" * 100)
