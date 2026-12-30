"""Scorer classes for the LLM Evaluation Harness.

Extracted from :mod:`distllm.core.evaluation_harness`.
"""

from __future__ import annotations

import abc
import json
import os
import re
from decimal import Decimal, InvalidOperation

import httpx
from loguru import logger

from distllm.core.evaluation.constants import (
    _ARENA_SYSTEM_PROMPT,
    _MTBENCH_SYSTEM_PROMPT,
    _SecretStr,
)
from distllm.core.evaluation.models import EvalSample

# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------


class Scorer(abc.ABC):
    """Abstract base for scoring model predictions."""

    @abc.abstractmethod
    def score(self, sample: EvalSample, prediction: str) -> float:
        """Return a score between 0.0 and 1.0."""
        ...


class _ExactMatchScorer(Scorer):
    """Exact match scorer for deterministic benchmarks.

    For math (GSM8K), extracts the numeric answer from the prediction
    and compares it to the final reference answer. MMLU requires one letter;
    custom workloads use casefolded, whitespace-normalized exact matching.
    """

    def __init__(self, benchmark: str) -> None:
        self._benchmark = benchmark

    def score(self, sample: EvalSample, prediction: str) -> float:
        if sample.answer is None:
            raise ValueError("A reference answer is required")

        reference = sample.answer.strip().lower()

        if self._benchmark == "gsm8k":
            # Extract the final numeric answer (last number in prediction)
            reference = reference.rsplit("####", 1)[-1].strip().replace(",", "")
            try:
                expected = Decimal(reference)
            except InvalidOperation as exc:
                raise ValueError("Invalid GSM8K reference answer") from exc
            if not expected.is_finite():
                raise ValueError("Invalid GSM8K reference answer")
            final = prediction.rsplit("####", 1)[-1].replace(",", "")
            numbers = re.findall(r"-?\d+(?:\.\d+)?", final)
            return float(bool(numbers) and Decimal(numbers[-1]) == expected)

        if self._benchmark == "humaneval":
            raise NotImplementedError(
                "HumanEval requires isolated execution of official test cases"
            )

        if self._benchmark == "mmlu":
            # Deliberately strict: listing choices or mentioning a letter in prose
            # must not count as answering correctly. The prompt requests one letter.
            answer = prediction.strip().upper()
            return float(
                bool(re.fullmatch(r"[ABCD][.)]?", answer)) and answer[0] == reference.upper()
            )

        # Custom expected-answer workload: casefold and collapse whitespace only.
        return float(
            " ".join(sample.answer.split()).casefold() == " ".join(prediction.split()).casefold()
        )


class _MTBenchScorer(Scorer):
    """MT-Bench scorer that uses an LLM-as-judge via API.

    Supports any OpenAI-compatible API endpoint (including self-hosted
    judges, Claude, local models).

    Missing credentials, API errors, and malformed verdicts fail scoring.

    Args:
        api_key: API key for the judge model. Supports ``_SecretStr`` for masking.
        judge_model: Model name (default "gpt-4", supports "gpt-4o", "claude-3-opus", etc.).
        api_base: OpenAI-compatible base URL. Defaults to ``https://api.openai.com/v1``.
            Override for self-hosted judges.
    """

    def __init__(
        self,
        api_key: str = "",
        judge_model: str = "gpt-4",
        api_base: str = "https://api.openai.com/v1",
    ) -> None:
        raw_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._api_key = _SecretStr(raw_key) if raw_key else _SecretStr("")
        self._judge_model = judge_model
        self._api_base = api_base.rstrip("/")

    def score(self, sample: EvalSample, prediction: str) -> float:
        if not self._api_key:
            raise RuntimeError("Judge credentials are required; no heuristic score was used")
        return self._judge_via_api(sample, prediction)

    def _judge_via_api(self, sample: EvalSample, prediction: str) -> float:
        """Score via LLM-as-judge API.

        Uses ``_api_base`` for the endpoint and ``_judge_model`` for the model,
        making it compatible with any OpenAI-API proxy or self-hosted judge.
        """
        data = json.loads(sample.question)
        category = data.get("category", "general")
        turns = data.get("turns", [])

        conversation = ""
        for i, turn in enumerate(turns):
            conversation += f"User: {turn}\n"
        conversation += f"\nAssistant: {prediction[:2000]}"

        messages = [
            {"role": "system", "content": _MTBENCH_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Category: {category}\n\n"
                    f"Conversation:\n{conversation}\n\n"
                    f"Please rate this response on a scale of 1 to 10. "
                    f"Return only a number."
                ),
            },
        ]

        resp = httpx.post(
            f"{self._api_base}/chat/completions",
            headers={
                "Authorization": f"Bearer {self._api_key.get()}",
                "Content-Type": "application/json",
            },
            json={
                "model": self._judge_model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 10,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        result = resp.json()
        resp_content = result["choices"][0]["message"]["content"].strip()

        # Parse numeric score (1-10)
        if not re.fullmatch(r"(?:10|[1-9])", resp_content):
            raise ValueError("Judge did not return an integer from 1 to 10")
        return int(resp_content) / 10.0


class _ArenaScorer(Scorer):
    """Scorer for Chatbot Arena pairwise comparisons.

    Uses LLM-as-judge to determine which response is better.
    Supports any OpenAI-compatible API endpoint.

    API errors and missing or malformed verdicts fail scoring.
    """

    def __init__(
        self,
        api_key: str = "",
        judge_model: str = "gpt-4",
        api_base: str = "https://api.openai.com/v1",
    ) -> None:
        raw_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._api_key = _SecretStr(raw_key) if raw_key else _SecretStr("")
        self._judge_model = judge_model
        self._api_base = api_base.rstrip("/")

    def score(self, sample: EvalSample, prediction: str) -> float:
        """Score is 1.0 if model_a wins, 0.0 if model_b wins, 0.5 if tie.

        For Arena, ``prediction`` is expected to be the concatenated
        responses from both models in the format:
        ``"MODEL_A: ...\n---\nMODEL_B: ..."``
        """
        return self._compare_via_api(sample, prediction)

    def _compare_via_api(self, sample: EvalSample, combined: str) -> float:
        """Use LLM judge to pick the better response."""
        if not self._api_key.get():
            raise RuntimeError("Judge credentials are required; no heuristic score was used")

        # Split combined into model_a and model_b responses
        parts = combined.split("\n---\n")
        response_a = parts[0] if len(parts) > 0 else ""
        response_b = parts[1] if len(parts) > 1 else ""

        messages = [
            {"role": "system", "content": _ARENA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Prompt: {sample.question}\n\n"
                    f"Response A:\n{response_a[:2000]}\n\n"
                    f"Response B:\n{response_b[:2000]}\n\n"
                    f"Which response is better? Reply with 'A', 'B', or 'Tie'."
                ),
            },
        ]

        try:
            resp = httpx.post(
                f"{self._api_base}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self._api_key.get()}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self._judge_model,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": 10,
                },
                timeout=30.0,
            )
            resp.raise_for_status()
            result = resp.json()
            verdict = result["choices"][0]["message"]["content"].strip().upper()

            if verdict == "A":
                return 1.0  # model_a wins
            if verdict == "B":
                return 0.0  # model_b wins
            if verdict == "TIE":
                return 0.5
            raise ValueError("Judge did not return A, B, or Tie")
        except Exception as exc:
            raise RuntimeError("Arena judge failed; no heuristic score was used") from exc


__all__ = [
    "Scorer",
    "_ExactMatchScorer",
    "_MTBenchScorer",
    "_ArenaScorer",
]
