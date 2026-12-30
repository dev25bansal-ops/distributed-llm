"""Main evaluation runner — EvalRunner class and run_all_heim convenience function."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from distllm.core.evaluation.constants import (
    _EVAL_TIMEOUT_S,
    _MAX_WORKERS,
    _SecretStr,
)
from distllm.core.evaluation.db import EvalDB
from distllm.core.evaluation.formatters import (
    PromptFormatter,
    _ArenaPromptFormatter,
    _HeimPromptFormatter,
    _MTBenchPromptFormatter,
)
from distllm.core.evaluation.loaders import (
    DatasetLoader,
    _ArenaLoader,
    _GSM8KLoader,
    _HumanEvalLoader,
    _MMLULoader,
    _MTBenchLoader,
)
from distllm.core.evaluation.models import EvalReport, EvalResult, EvalSample
from distllm.core.evaluation.report import ReportGenerator
from distllm.core.evaluation.scorers import (
    Scorer,
    _ArenaScorer,
    _ExactMatchScorer,
    _MTBenchScorer,
)
from distllm.core.evaluation.worker import _count_tokens, _WorkerPool

# ---------------------------------------------------------------------------
# EvalRunner — public API
# ---------------------------------------------------------------------------


class EvalRunner:
    """Main evaluation runner.

    Coordinates dataset loading, prompt formatting, model inference,
    scoring, and report generation.

    Args:
        coordinator: Optional coordinator instance for local inference.
            If not set, ``generate_fn`` must be provided to ``run()``.
        db_path: Path to SQLite database for persisting results.
        max_workers: Number of parallel evaluation workers.
        api_key: OpenAI API key for judge-based evaluations (MT-Bench, Arena).
            Falls back to ``OPENAI_API_KEY`` env var.
    """

    def __init__(
        self,
        coordinator: Any = None,
        db_path: str | Path = "",
        max_workers: int = _MAX_WORKERS,
        api_key: str = "",
        judge_model: str = "gpt-4",
        judge_api_base: str = "https://api.openai.com/v1",
        coordinator_api_key: str = "",
    ) -> None:
        self._coordinator = coordinator
        self._pool = _WorkerPool(max_workers=max_workers)
        self._db = EvalDB(db_path=db_path)
        self._report_gen = ReportGenerator()
        raw_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._api_key = _SecretStr(raw_key) if raw_key else _SecretStr("")
        self._coordinator_api_key = _SecretStr(coordinator_api_key)
        self._judge_model = judge_model
        self._judge_api_base = judge_api_base.rstrip("/")
        self._db.initialize()

    # ── Dataset loaders ───────────────────────────────────────────────────

    def _get_loader(self, benchmark: str) -> DatasetLoader:
        mapping: dict[str, type[DatasetLoader]] = {
            "mmlu": _MMLULoader,
            "gsm8k": _GSM8KLoader,
            "humaneval": _HumanEvalLoader,
            "mt_bench": _MTBenchLoader,
            "arena": _ArenaLoader,
        }
        cls = mapping.get(benchmark)
        if cls is None:
            raise ValueError(f"Unknown benchmark: {benchmark}. Choose from {list(mapping.keys())}")
        return cls()

    # ── Prompt formatters ─────────────────────────────────────────────────

    def _get_formatter(self, benchmark: str) -> PromptFormatter:
        mapping: dict[str, Callable[[], PromptFormatter]] = {
            "mmlu": lambda: _HeimPromptFormatter("mmlu"),
            "gsm8k": lambda: _HeimPromptFormatter("gsm8k"),
            "humaneval": lambda: _HeimPromptFormatter("humaneval"),
            "mt_bench": lambda: _MTBenchPromptFormatter(),
            "arena": lambda: _ArenaPromptFormatter(),
        }
        factory = mapping.get(benchmark)
        if factory is None:
            raise ValueError(f"Unknown benchmark: {benchmark}")
        return factory()

    # ── Scorers ───────────────────────────────────────────────────────────

    def _get_scorer(self, benchmark: str) -> Scorer:
        mapping: dict[str, Callable[[], Scorer]] = {
            "mmlu": lambda: _ExactMatchScorer("mmlu"),
            "gsm8k": lambda: _ExactMatchScorer("gsm8k"),
            "humaneval": lambda: _ExactMatchScorer("humaneval"),
            "mt_bench": lambda: _MTBenchScorer(
                api_key=self._api_key.get(),
                judge_model=self._judge_model,
                api_base=self._judge_api_base,
            ),
            "arena": lambda: _ArenaScorer(
                api_key=self._api_key.get(),
                judge_model=self._judge_model,
                api_base=self._judge_api_base,
            ),
        }
        factory = mapping.get(benchmark)
        if factory is None:
            raise ValueError(f"Unknown benchmark: {benchmark}")
        return factory()

    # ── Model inference ──────────────────────────────────────────────────

    def _generate(
        self,
        prompt: str,
        model_id: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
        coordinator_url: str = "",
    ) -> tuple[str, float, int, int]:
        """Run model inference via coordinator or API URL.

        Returns:
            ``(prediction_text, latency_ms, prompt_tokens, generated_tokens)``
        """
        if coordinator_url:
            return self._generate_remote(prompt, coordinator_url, model_id, max_tokens, temperature)
        if self._coordinator is not None:
            loaded_model = getattr(self._coordinator, "model_name", "")
            if loaded_model and model_id not in ("", "distributed-llm", loaded_model):
                raise ValueError(
                    f"Requested model {model_id!r} differs from loaded model {loaded_model!r}"
                )
            return self._generate_local(prompt, max_tokens, temperature)
        raise RuntimeError(
            "No coordinator or API URL provided. Pass ``coordinator`` or set ``coordinator_url``."
        )

    def _generate_local(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> tuple[str, float, int, int]:
        """Generate using the local coordinator."""
        if self._coordinator is None:
            raise RuntimeError("Coordinator not set")
        from distllm.prompts.engine import TemplateEngine

        prompt = TemplateEngine(tokenizer=getattr(self._coordinator, "tokenizer", None)).apply(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
        )

        start = time.monotonic()
        prediction = self._coordinator.generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            temperature=temperature,
        )
        elapsed_ms = (time.monotonic() - start) * 1000
        ptokens = _count_tokens(prompt)
        gtokens = _count_tokens(prediction)
        return prediction, elapsed_ms, ptokens, gtokens

    def _generate_remote(
        self,
        prompt: str,
        url: str,
        model_id: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> tuple[str, float, int, int]:
        """Generate via a remote API endpoint."""
        import httpx

        base_url = url.rstrip("/")
        start = time.monotonic()
        resp = httpx.post(
            f"{base_url}/v1/chat/completions",
            json={
                "model": model_id or "distributed-llm",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            headers=(
                {"Authorization": f"Bearer {self._coordinator_api_key.get()}"}
                if self._coordinator_api_key.get()
                else {}
            ),
            timeout=_EVAL_TIMEOUT_S,
        )
        resp.raise_for_status()
        elapsed_ms = (time.monotonic() - start) * 1000
        data = resp.json()
        prediction = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        ptokens = usage.get("prompt_tokens", _count_tokens(prompt))
        gtokens = usage.get("completion_tokens", _count_tokens(prediction))
        return prediction, elapsed_ms, ptokens, gtokens

    # ── Public run methods ────────────────────────────────────────────────

    def run_heim(
        self,
        benchmark: str,
        model_id: str = "",
        max_tokens: int = 256,
        temperature: float = 0.0,
        coordinator_url: str = "",
        num_samples: int = 20,
    ) -> EvalReport:
        """Run a HEIM-style benchmark (MMLU, GSM8K, HumanEval).

        Args:
            benchmark: One of ``"mmlu"``, ``"gsm8k"``, ``"humaneval"``.
            model_id: Identifier for the model being evaluated.
            max_tokens: Maximum generation tokens per sample.
            temperature: Sampling temperature (0.0 for deterministic).
            coordinator_url: Remote API URL. If empty, uses local coordinator.
            num_samples: Number of samples to evaluate.

        Returns:
            An ``EvalReport`` with aggregated metrics.
        """
        if benchmark not in ("mmlu", "gsm8k", "humaneval"):
            raise ValueError(
                f"HEIM benchmark must be one of: mmlu, gsm8k, humaneval, got {benchmark}"
            )
        if not 1 <= num_samples <= 500:
            raise ValueError("num_samples must be between 1 and 500")

        logger.info("Starting HEIM benchmark: {} (model={})", benchmark, model_id)

        loader = self._get_loader(benchmark)
        formatter = self._get_formatter(benchmark)
        scorer = self._get_scorer(benchmark)

        # Override num_samples for loaders that accept it
        if hasattr(loader, "_num_samples"):
            loader._num_samples = num_samples  # type: ignore[assignment]

        samples = loader.load()
        config = {
            "benchmark": benchmark,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "num_samples": len(samples),
            "requested_samples": num_samples,
            "dataset_source": getattr(loader, "dataset_id", benchmark),
            "dataset_revision": getattr(loader, "revision", ""),
            "split": "test",
            "shuffle_seed": 42,
            "scoring_method": (
                "single_letter_exact_v1" if benchmark == "mmlu" else "final_number_exact_v1"
            ),
            "token_counts": "api_usage_or_estimate" if coordinator_url else "estimated",
            "scope": "sampled benchmark; not an official full-suite result",
            **self._generation_provenance(coordinator_url),
        }

        start_time = time.monotonic()

        def _progress(done: int, total: int) -> None:
            if done % max(1, total // 10) == 0 or done == total:
                logger.info("HEIM {} [{}/{}] - {:.0%}", benchmark, done, total, done / total)

        results = self._pool.run(
            samples=samples,
            generate_fn=lambda q: self._generate(
                q,
                model_id=model_id,
                max_tokens=max_tokens,
                temperature=temperature,
                coordinator_url=coordinator_url,
            ),
            progress_cb=_progress,
            format_fn=formatter.format,
        )

        # Score results
        self._score_results(results, scorer)

        duration_s = time.monotonic() - start_time
        report = self._report_gen.generate(model_id, benchmark, config, results, duration_s)

        self._db.save_report(report)
        logger.info("HEIM {} complete: accuracy={}", benchmark, report.metrics.get("accuracy"))
        return report

    @staticmethod
    def _score_results(results: list[EvalResult], scorer: Scorer) -> None:
        for result in results:
            if result.error is None:
                try:
                    result.score = scorer.score(result.sample, result.prediction)
                except Exception as exc:
                    result.error = f"Scoring failed: {exc}"
                    result.score = 0.0

    def run_custom(
        self,
        samples: list[EvalSample],
        model_id: str = "",
        workload_name: str = "customer-workload",
        max_tokens: int = 256,
        temperature: float = 0.0,
        coordinator_url: str = "",
    ) -> EvalReport:
        """Evaluate explicit expected answers, sending each question as one user message.

        All supplied rows run once. Exact matching ignores case and whitespace;
        it does not judge open-ended answers or claim a public benchmark score.
        """
        if not 1 <= len(samples) <= 500:
            raise ValueError("Custom workloads require between 1 and 500 samples")
        if not workload_name.strip() or len(workload_name) > 128:
            raise ValueError("workload_name must have 1 to 128 characters")
        for sample in samples:
            if not sample.question.strip() or sample.answer is None or not sample.answer.strip():
                raise ValueError(
                    "Every custom sample requires a nonempty question and expected answer"
                )
        rows = [
            {"question": s.question, "answer": s.answer, "category": s.category} for s in samples
        ]
        digest = hashlib.sha256(
            json.dumps(
                rows,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        config = {
            "benchmark": "custom",
            "workload_name": workload_name,
            "dataset_source": "user_supplied",
            "dataset_sha256": digest,
            "num_samples": len(samples),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "scoring_method": "normalized_exact_match_v1",
            "token_counts": "api_usage_or_estimate" if coordinator_url else "estimated",
            "scope": "custom expected-answer workload; not a public benchmark",
            **self._generation_provenance(coordinator_url),
        }
        start = time.monotonic()
        results = self._pool.run(
            samples=samples,
            generate_fn=lambda prompt: self._generate(
                prompt,
                model_id=model_id,
                max_tokens=max_tokens,
                temperature=temperature,
                coordinator_url=coordinator_url,
            ),
        )
        self._score_results(results, _ExactMatchScorer("custom"))
        report = self._report_gen.generate(
            model_id,
            "custom",
            config,
            results,
            time.monotonic() - start,
        )
        self._db.save_report(report)
        return report

    def _generation_provenance(self, coordinator_url: str) -> dict[str, Any]:
        return {
            "input_format": "single_user_chat",
            "inference_target": "remote_api" if coordinator_url else "local_coordinator",
            "loaded_model_id": (
                getattr(self._coordinator, "model_name", None) if not coordinator_url else None
            ),
            "model_revision": (
                getattr(self._coordinator, "model_revision", None) if not coordinator_url else None
            ),
        }

    def record_failure(
        self,
        model_id: str,
        benchmark: str,
        error: str,
        config: dict[str, Any],
    ) -> EvalReport:
        """Persist an unavailable run so a mixed request cannot hide its failure."""
        report = self._report_gen.generate(
            model_id,
            benchmark,
            {**config, "failure_reason": error},
            [],
            0.0,
        )
        self._db.save_report(report)
        return report

    def run_mt_bench(
        self,
        model_id: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        coordinator_url: str = "",
        num_categories: int = 8,
    ) -> EvalReport:
        """Retained compatibility entry point; the official protocol is unavailable."""
        _MTBenchLoader(num_samples=num_categories).load()
        raise NotImplementedError("MT-Bench evaluation is unavailable")

    def run_arena(
        self,
        model_a: str = "",
        model_b: str = "",
        max_tokens: int = 512,
        temperature: float = 0.7,
        coordinator_url_a: str = "",
        coordinator_url_b: str = "",
        num_samples: int = 10,
    ) -> EvalReport:
        """Retained compatibility entry point; validated pairwise scoring is unavailable."""
        _ArenaLoader(num_samples=num_samples).load()
        raise NotImplementedError("Arena evaluation is unavailable")

    # ── Report access ─────────────────────────────────────────────────────

    def list_reports(
        self,
        model_id: str | None = None,
        dataset: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List evaluation reports with optional filtering."""
        return self._db.list_reports(
            model_id=model_id,
            dataset=dataset,
            limit=limit,
            offset=offset,
        )

    def get_report(self, report_id: str) -> dict[str, Any] | None:
        """Get a single report by ID."""
        return self._db.get_report(report_id)

    def get_report_results(self, report_id: str) -> list[dict[str, Any]]:
        """Get detailed results for a report."""
        return self._db.get_report_results(report_id)

    def delete_report(self, report_id: str) -> bool:
        """Delete a report and its results."""
        return self._db.delete_report(report_id)

    def close(self) -> None:
        """Close database connection."""
        self._db.close()


# ---------------------------------------------------------------------------
# Convenience: run all HEIM benchmarks
# ---------------------------------------------------------------------------


def run_all_heim(
    model_id: str = "",
    coordinator_url: str = "",
    num_samples: int = 20,
    runner: EvalRunner | None = None,
) -> dict[str, EvalReport]:
    """Run all three HEIM benchmarks (MMLU, GSM8K, HumanEval).

    Args:
        model_id: Model identifier.
        coordinator_url: Remote API URL.
        num_samples: Samples per benchmark.
        runner: Reusable EvalRunner instance. Creates one if not provided.

    Returns:
        Dict mapping benchmark name to EvalReport.
    """
    close_runner = runner is None
    runner = runner or EvalRunner()
    try:
        reports: dict[str, EvalReport] = {}
        for benchmark in ("mmlu", "gsm8k", "humaneval"):
            try:
                reports[benchmark] = runner.run_heim(
                    benchmark=benchmark,
                    model_id=model_id,
                    coordinator_url=coordinator_url,
                    num_samples=num_samples,
                )
            except Exception as exc:
                reports[benchmark] = runner.record_failure(
                    model_id,
                    benchmark,
                    str(exc),
                    {"benchmark": benchmark, "requested_samples": num_samples},
                )
        return reports
    finally:
        if close_runner:
            runner.close()


__all__ = [
    "EvalRunner",
    "run_all_heim",
]
