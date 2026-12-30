"""LLM Evaluation API routes.

Provides custom expected-answer workloads and pinned MMLU/GSM8K subsets
via POST /v1/eval/run and GET /v1/eval/results.
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool

from distllm.core.evaluation.validation import reports_completed
from distllm.core.evaluation_harness import EvalReport, EvalRunner

from ..api_state import g
from ..auth_deps import require_role
from ..services.eval_service import EvalService

router = APIRouter(prefix="/v1/eval", tags=["evaluation"])


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class EvalSampleRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=16000)
    answer: str = Field(min_length=1, max_length=16000)
    category: str = Field(default="general", min_length=1, max_length=128)

    @field_validator("question", "answer", "category")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Value must contain non-whitespace text")
        return value


class EvalRunRequest(BaseModel):
    """Request to run an evaluation benchmark."""

    model_id: str = Field(..., description="Model identifier to evaluate")
    benchmarks: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Supported: custom, mmlu, gsm8k. Other legacy benchmark names return unavailable reports.",
    )
    coordinator_url: str = Field(
        default="",
        description="Remote coordinator URL. Uses local coordinator if empty.",
    )
    max_tokens: int = Field(default=256, ge=1, le=4096, description="Max generation tokens")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, description="Sampling temperature")
    num_samples: int = Field(default=20, ge=1, le=500, description="Samples per benchmark")
    samples: list[EvalSampleRequest] | None = Field(default=None, min_length=1, max_length=500)
    workload_name: str = Field(default="customer-workload", min_length=1, max_length=128)

    # Arena-specific
    model_b: str = Field(default="", description="Second model for arena comparison")
    coordinator_url_b: str = Field(default="", description="URL for model B")


class EvalRunResponse(BaseModel):
    """Response from a benchmark run."""

    success: bool
    reports: dict[str, Any] = Field(
        default_factory=dict, description="Benchmark results keyed by name"
    )
    error: str | None = None


class EvalResultsQuery(BaseModel):
    """Query parameters for listing evaluation reports."""

    model_id: str | None = None
    dataset: str | None = None
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class EvalResultsResponse(BaseModel):
    """Response listing evaluation reports."""

    success: bool
    reports: list[dict[str, Any]] = Field(default_factory=list)
    total: int = 0


# ---------------------------------------------------------------------------
# SSRF protection
# ---------------------------------------------------------------------------


def _is_safe_coordinator_url(url: str) -> bool:
    """True when *url* does not target loopback/private/link-local networks."""
    import ipaddress as _ip
    from urllib.parse import urlparse as _urlparse

    try:
        parsed = _urlparse(url)
        host = parsed.hostname or ""
    except ValueError:
        return False
    if not host or parsed.scheme not in ("http", "https") or parsed.username or parsed.password:
        return False
    if host in ("localhost",) or host.endswith(".localhost"):
        return False
    try:
        ip = _ip.ip_address(host)
    except ValueError:
        # Server-side targets must be public literals; accepting arbitrary DNS
        # names here allows DNS rebinding between validation and connection.
        return False
    return not (
        ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast
    )


# ---------------------------------------------------------------------------
# Service access
# ---------------------------------------------------------------------------


def _get_service() -> EvalService:
    """Build an EvalService for this request.

    Constructed per call (cheap — the runner is lazy) so test suites can
    swap the module-level ``EvalService`` symbol for a stub subclass.
    """
    return EvalService(coordinator=g.coordinator)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post(
    "/run",
    dependencies=[Depends(require_role("inference-only"))],
    summary="Run evaluation benchmarks",
    description="Evaluate custom expected-answer samples or pinned MMLU/GSM8K subsets. "
    "Results are persisted in the evaluation database.",
    responses={
        200: {"description": "Benchmark results"},
        400: {"description": "Invalid benchmark name"},
        503: {"description": "Coordinator not available"},
    },
)
async def eval_run(request: EvalRunRequest) -> EvalRunResponse:
    """Run evaluation benchmarks for the specified model."""
    valid_benchmarks = {"custom", "mmlu", "gsm8k", "humaneval", "mt_bench", "arena"}
    for b in request.benchmarks:
        if b not in valid_benchmarks:
            return EvalRunResponse(
                success=False,
                error=f"Unknown benchmark '{b}'. Valid: {sorted(valid_benchmarks)}",
            )
    if ("custom" in request.benchmarks) != (request.samples is not None):
        return EvalRunResponse(
            success=False,
            error="Custom evaluation requires samples; samples require the custom benchmark.",
        )
    if len(request.benchmarks) != len(set(request.benchmarks)):
        return EvalRunResponse(success=False, error="Duplicate benchmark names are not allowed")

    # SSRF guard: coordinator URLs are fetched server-side, so loopback /
    # private-network targets must be rejected before any request is made.
    for label, url in (
        ("coordinator_url", request.coordinator_url),
        ("coordinator_url_b", request.coordinator_url_b),
    ):
        if url and not _is_safe_coordinator_url(url):
            return EvalRunResponse(
                success=False,
                error=(
                    f"Invalid {label} '{url}': host is loopback/private or "
                    "not a public HTTP(S) IP literal — SSRF protection. Use the local coordinator by omitting the URL."
                ),
            )

    service = _get_service()
    try:
        results = await run_in_threadpool(
            service.run_benchmarks,
            model_id=request.model_id,
            benchmarks=request.benchmarks,
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            num_samples=request.num_samples,
            coordinator_url=request.coordinator_url,
            model_b=request.model_b or "",
            coordinator_url_b=request.coordinator_url_b,
            samples=(
                [sample.model_dump() for sample in request.samples] if request.samples else None
            ),
            workload_name=request.workload_name,
        )
        reports = {b: r for b, r in (results or {}).items()}
        complete = reports_completed(reports, request.benchmarks)
        return EvalRunResponse(
            success=complete,
            reports=reports,
            error=(
                None
                if complete
                else "Evaluation did not complete every requested benchmark and sample; inspect report errors and config.failure_reason."
            ),
        )

    except Exception as exc:
        logger.error("Evaluation run failed: {}", exc)
        return EvalRunResponse(success=False, error=str(exc))
    finally:
        service.close()


@router.get(
    "/results",
    summary="List evaluation results",
    description="List previously run evaluation reports with optional filtering by model and dataset.",
)
def eval_results(
    model_id: str | None = Query(None, description="Filter by model ID"),
    dataset: str | None = Query(None, description="Filter by dataset name"),
    limit: int = Query(50, ge=1, le=500, description="Max results"),
    offset: int = Query(0, ge=0, description="Result offset"),
) -> EvalResultsResponse:
    """List evaluation reports."""
    service = _get_service()
    try:
        reports = service.list_reports(
            model_id=model_id,
            dataset=dataset,
            limit=limit,
            offset=offset,
        )
    finally:
        service.close()
    return EvalResultsResponse(success=True, reports=reports, total=len(reports))


@router.get(
    "/results/{report_id}",
    summary="Get evaluation report details",
    description="Retrieve a specific evaluation report with its metrics and results.",
)
def eval_result_detail(report_id: str) -> dict[str, Any]:
    """Get detailed evaluation report by ID."""
    service = _get_service()
    try:
        report = service.get_report(report_id)
        if report is None:
            raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
        results = service.get_report_results(report_id)
    finally:
        service.close()
    return {
        "success": True,
        "report": dict(report),
        "results": results,
    }


@router.delete(
    "/results/{report_id}",
    summary="Delete evaluation report",
    description="Delete an evaluation report and its results.",
    dependencies=[Depends(require_role("admin"))],
)
def eval_result_delete(report_id: str) -> dict[str, Any]:
    """Delete an evaluation report."""
    service = _get_service()
    try:
        deleted = service.delete_report(report_id)
    finally:
        service.close()
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Report {report_id} not found")
    return {"success": True, "deleted": report_id}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _report_to_dict(report: EvalReport) -> dict[str, Any]:
    """Convert an EvalReport to a JSON-serializable dict."""
    return {
        "report_id": report.report_id,
        "model_id": report.model_id,
        "dataset": report.dataset,
        "status": report.status.value,
        "metrics": report.metrics,
        "config": report.config,
        "num_results": len(report.results),
        "created_at": report.created_at,
        "duration_s": report.duration_s,
    }
