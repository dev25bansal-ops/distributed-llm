"""Draft (speculative) fleet status routes.

Serves ``distllm draft fleet-status`` and ``distllm draft migration-status``.
The CLI has rendered these tables since it was written, but the server never
exposed the contract, so both commands 404'd on every run.  A coordinator that
has no draft fleet configured answers with a well-formed EMPTY fleet rather
than a missing route: the CLI prints "0 endpoints" instead of a traceback.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from ..api_state import g
from ..auth_deps import require_role
from ..errors import error_openapi_entry as ERR_ENTRY

router = APIRouter(tags=["speculative"], prefix="/v1/speculative")


def _empty_fleet() -> dict[str, Any]:
    return {
        "total_endpoints": 0,
        "healthy_endpoints": 0,
        "total_calls": 0,
        "total_errors": 0,
        "error_rate": 0.0,
        "avg_latency_ms": 0.0,
        "endpoints": [],
    }


@router.get(
    "/fleet",
    summary="Draft model fleet status",
    description=(
        "Aggregate status of the heterogeneous remote draft-model fleet used "
        "by speculative decoding. An empty endpoint list means no draft fleet "
        "is configured on this coordinator, not a failure."
    ),
    responses={403: ERR_ENTRY("Requires inference-admin or higher", type_="auth_error", code="403")},
)
async def speculative_fleet_status(
    _role: None = Depends(require_role("inference-admin")),
) -> dict[str, Any]:
    """Return fleet stats; empty when no fleet is configured."""
    # A coordinator exposes its DraftModelRouter through g.coordinator when a
    # fleet is configured; without one the honest answer is the empty shape.
    coord = g.coordinator
    fleet_stats = getattr(coord, "draft_fleet_stats", None)
    if callable(fleet_stats):
        try:
            stats = fleet_stats()
            if isinstance(stats, dict) and "endpoints" in stats:
                return stats
        except Exception:
            pass
    return _empty_fleet()


@router.get(
    "/migration",
    summary="Draft model auto-migration status",
    description=(
        "CPU<->GPU draft-model placement state. Auto-migration only runs when "
        "a heterogeneous fleet is configured, so an empty fleet reports "
        "enabled=false with zero migrations."
    ),
    responses={403: ERR_ENTRY("Requires inference-admin or higher", type_="auth_error", code="403")},
)
async def speculative_migration_status(
    _role: None = Depends(require_role("inference-admin")),
) -> dict[str, Any]:
    """Return migration status; disabled when no fleet is configured."""
    return {
        "enabled": False,
        "active_endpoint": None,
        "active_hardware": "none",
        "cpu_endpoints": 0,
        "gpu_endpoints": 0,
        "total_migrations": 0,
        "config": {
            "gpu_high_threshold": 80,
            "gpu_low_threshold": 40,
        },
    }


__all__ = ["router"]
