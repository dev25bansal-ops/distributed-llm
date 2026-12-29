"""Health, readiness, liveness, metrics, and model management routes."""

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from distllm.api.auth_deps import require_role
from distllm.api.errors import error_openapi_entry, error_response_from_request
from distllm.core.serving_readiness import serving_unavailable_reason

from ..api_state import g

router = APIRouter(tags=["system"])

PROMETHEUS_MEDIA_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _merge_expositions(*expositions: str) -> str:
    """Concatenate Prometheus text expositions, keeping ONE copy per family.

    A metric family's block is its ``# HELP``/``# TYPE`` header lines plus
    every following sample/comment line up to the next header. The first
    occurrence of a family wins and later duplicates are dropped wholesale,
    so strict parsers never see repeated TYPE declarations and lenient
    scrapers cannot double-count samples.

    This guards against the /metrics duplication bug (area-analysis B-C1):
    the coordinator shares the API layer's exporter instance
    (``create_coordinator`` passes ``state.metrics_exporter`` through), and
    naively concatenating two renders of the same registry duplicated every
    HELP/TYPE header and sample in the response.
    """
    merged_lines: list[str] = []
    seen_families: set[str] = set()

    for exposition in expositions:
        if not exposition:
            continue
        # State for the family block currently being read within THIS
        # exposition. A block spans its ``# HELP``/``# TYPE`` header lines
        # (same family name on both) and all trailing sample lines.
        current_family: str | None = None
        block_is_duplicate = False

        for line in exposition.splitlines():
            stripped = line.strip()
            is_header = stripped.startswith("# HELP ") or stripped.startswith("# TYPE ")
            if is_header:
                parts = stripped.split(maxsplit=3)  # ["#", "HELP"|"TYPE", family, ...]
                family = parts[2] if len(parts) > 2 else None
                if family != current_family:
                    # New family block begins.
                    current_family = family
                    block_is_duplicate = family is not None and family in seen_families
                    if family is not None and not block_is_duplicate:
                        seen_families.add(family)
                # else: continuation header (HELP followed by TYPE) of the
                # same block — keep/drop with the block, decided above.
            elif stripped.startswith("#"):
                pass  # other comments belong to the current block too
            # Sample and comment lines are kept iff their block survives.
            if not block_is_duplicate:
                merged_lines.append(line)

    return "\n".join(merged_lines)

# Shorthand used in route ``responses={...}`` dicts so Swagger UI renders the
# concrete error envelope every failure path returns.
ERR_ENTRY = error_openapi_entry


class ModelInfo(BaseModel):
    id: str = Field(..., description="Model identifier")
    object: str = "model"
    created: int = Field(..., description="Unix timestamp of model creation")
    owned_by: str = "distributed-llm"
    root: str | None = Field(default=None, description="Root model for fine-tuned models")
    archived: bool = Field(default=False, description="Whether the model is archived")


class ModelList(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


class ParamUpdateRequest(BaseModel):
    """Request to update generation parameters mid-stream."""
    temperature: float | None = Field(default=None, ge=0, le=2.0, description="New sampling temperature")
    top_p: float | None = Field(default=None, ge=0, le=1.0, description="New nucleus sampling threshold")
    top_k: int | None = Field(default=None, ge=0, description="New top-k sampling value")


# ── Docs-only response schemas ────────────────────────────────────────────────
# Referenced from ``responses={...}`` to document probe payloads in Swagger UI
# without enforcing them at runtime (handlers return heterogeneous dicts that
# may carry extra monitor keys). ``extra="allow"`` keeps those keys visible.


class HealthStatusResponse(BaseModel):
    """Health check payload."""
    model_config = ConfigDict(extra="allow")
    status: str = Field(default="healthy", description='"healthy" when a coordinator is loaded')
    model: str = Field(default="", description="Name of the loaded model")
    nodes: int = Field(default=0, description="Number of connected worker nodes")
    node_health: dict = Field(default_factory=dict, description="Per-node health details")


class ReadinessResponse(BaseModel):
    """Successful readiness payload."""
    status: str = Field(default="ready", description='"ready" when the service accepts traffic')


class LivenessResponse(BaseModel):
    """Liveness probe payload."""
    status: str = Field(default="alive", description='"alive" while the process is responsive')
    uptime_seconds: float = Field(default=0.0, description="Seconds since server start")


class PluginReadinessResponse(BaseModel):
    """Plugin-based readiness payload (adds diagnostic reasons on failure)."""
    model_config = ConfigDict(extra="allow")
    status: str = Field(default="ready", description='"ready" or "not_ready"')
    reasons: list[str] = Field(default_factory=list, description="Present on 503: why the service is not ready")


@router.get(
    "/v1/models",
    summary="List available models",
    description=(
        "Return all registered and available models with metadata including model ID "
        "and creation timestamp. Returns an empty list if no coordinator is loaded. "
        "Requires API-key authentication.\n\n"
        "Pagination and filtering:\n"
        "  * `limit` -- 1..500 (default 100). Caps the number of items in `data`.\n"
        "  * `offset` -- >= 0 (default 0). Skips the first N matching items.\n"
        "  * `family` -- exact match on the model ID's first `/`-separated segment "
        "(e.g. `meta-llama`, `mistralai`). Filters to that family only.\n"
        "  * `q` -- case-insensitive substring filter on the model ID.\n\n"
        "When `family` / `q` are supplied, pagination applies to the *filtered* "
        "result set, not the unfiltered catalogue. This keeps the response stable "
        "as long as the underlying model list does not change."
    ),
    response_description="List of model identifiers and metadata",
    response_model=ModelList,
    responses={
        400: ERR_ENTRY(
            "Invalid query parameter (e.g. limit out of range, non-integer offset)",
            type_="invalid_request", code="invalid_request",
        ),
        401: ERR_ENTRY("Missing or invalid API key (`Authorization: Bearer <key>`)", type_="auth_error", code="authentication_error"),
        429: ERR_ENTRY("Rate limit or auth-failure limit exceeded; retry after the interval in the error body", type_="rate_limit_error", code="rate_limit_exceeded"),
    },
)
async def list_models(
    limit: int = Query(
        100, ge=1, le=500,
        description="Maximum number of items to return (1..500).",
    ),
    offset: int = Query(
        0, ge=0,
        description="Number of matching items to skip before returning results.",
    ),
    family: str | None = Query(
        None,
        description=(
            "Filter to a specific model family. Matches the first "
            "`/`-separated segment of the model ID (e.g. `meta-llama`, "
            "`mistralai`). Empty string is rejected."
        ),
    ),
    q: str | None = Query(
        None,
        description="Case-insensitive substring filter on the model ID.",
    ),
):
    """List available models with pagination and filtering.

    Validation rules:
      * ``limit`` -- integer in [1, 500]. Values outside this range are rejected
        with 400 by FastAPI's query validator (``Query(ge=1, le=500)``).
      * ``offset`` -- non-negative integer.
      * ``family`` -- exact match on the model ID's first segment. Empty string
        is treated as not-set (no filter).
      * ``q`` -- case-insensitive substring on the model ID. Empty string is
        treated as not-set.
    """
    # Treat empty-string filters as "not set" so a stray ``?family=`` doesn't
    # silently filter to an empty list.
    family_filter = family or None
    q_filter = (q or "").strip() or None

    coord = g.coordinator
    if coord is None:
        # Still honour the pagination/filter contract: an empty catalogue
        # yields an empty page with the requested shape.
        return ModelList(data=[])

    if hasattr(coord, 'list_models'):
        model_names = coord.list_models()
    else:
        model_names = [coord.model_name]

    # Apply filters before pagination so the page is stable across requests.
    filtered: list[str] = []
    for name in model_names:
        if family_filter is not None:
            # Family = first segment of the model ID.
            first_segment = name.split("/", 1)[0]
            if first_segment != family_filter:
                continue
        if q_filter is not None and q_filter.lower() not in name.lower():
            continue
        filtered.append(name)

    page = filtered[offset: offset + limit]
    return ModelList(
        data=[
            ModelInfo(id=name, created=int(time.time()))
            for name in page
        ]
    )


@router.get(
    "/v1/health",
    summary="Health check (OpenAI-compatible)",
    description="OpenAI-compatible health check endpoint. Returns the current health status of the service, including model name, connected nodes, per-node health, and optional monitor metrics. Returns 503 if no model is loaded. Unauthenticated (safe for load balancers).",
    response_description="Health status with node and model information",
    responses={
        200: {"model": HealthStatusResponse},
        503: ERR_ENTRY("No model loaded or coordinator not initialized", type_="health_error", code="503"),
    },
)
@router.get(
    "/health",
    summary="Health check (legacy)",
    include_in_schema=False,
)
async def health_check(request: Request):
    """Health check endpoint (supports /health and /v1/health)."""
    coord = g.coordinator
    if coord is None:
        return error_response_from_request(503, "Service Unavailable", "No model loaded", "health_error", request)

    node_health = coord.health_check() if coord.nodes else {}
    health = {
        "status": "healthy",
        "model": coord.model_name,
        "nodes": len(coord.nodes),
        "node_health": node_health,
    }

    # NEW-3: surface the remote backend adapter and its liveness probe so a
    # remote-backed coordinator is not reported as unconditionally healthy.
    remote_backend = _remote_backend_of(coord)
    remote_backend_reachable: bool | None = None
    if remote_backend is not None:
        reachable = await _probe_remote_backend(remote_backend)
        remote_backend_reachable = reachable
        health["remote_backend"] = {
            "type": type(remote_backend).__name__,
            "reachable": reachable,
        }
        if not reachable:
            health["status"] = "degraded"

    mon = g.monitor
    if mon and coord.scheduler:
        # The monitor's envelope carries its own "status"; merge it first so
        # a degraded remote-backend verdict computed above is not overwritten.
        mon_health = mon.health_check(coord.scheduler)
        health = {**mon_health, **health}
        if remote_backend_reachable is False:
            health["status"] = "degraded"

    return health


@router.get(
    "/v1/health/readiness",
    summary="Kubernetes readiness probe (versioned alias of /ready)",
    include_in_schema=False,
)
async def readiness_check_v1(request: Request):
    """Versioned alias of :func:`readiness_check`."""
    return await readiness_check(request)


@router.get(
    "/v1/health/liveness",
    summary="Kubernetes liveness probe (versioned alias of /live)",
    include_in_schema=False,
)
async def liveness_check_v1():
    """Versioned alias of :func:`liveness_check`."""
    return await liveness_check()


@router.get(
    "/ready",
    summary="Kubernetes readiness probe",
    description="Kubernetes readiness probe. Returns 200 only when the service can accept traffic (model loaded, not shutting down, healthy nodes available). Designed for container orchestration health checks.",
    response_description="Readiness status with 'ready' or 503 error",
    responses={
        200: {"model": ReadinessResponse},
        503: ERR_ENTRY("No model loaded, service shutting down, or no healthy nodes available", type_="health_error", code="503"),
    },
)
async def readiness_check(request: Request):
    """Kubernetes readiness probe.

    Returns 200 only when the service can accept traffic.
    """
    coord = g.coordinator
    reason = serving_unavailable_reason(coord)
    if reason:
        return error_response_from_request(503, "Service Unavailable", reason, "health_error", request)

    # NEW-3: a generate-only remote backend (e.g. Ollama) is ready only when
    # its server answers the adapter's load_model() probe (/api/tags).  A
    # False probe means the serving path cannot produce tokens, so report
    # not-ready instead of unconditionally healthy.
    remote_backend = _remote_backend_of(coord)
    if remote_backend is not None and not await _probe_remote_backend(remote_backend):
        return error_response_from_request(
            503,
            "Service Unavailable",
            f"Remote backend '{type(remote_backend).__name__}' is not reachable",
            "health_error",
            request,
        )

    # Check if at least one node is healthy (for distributed mode)
    if coord.nodes:
        # health_check() returns a status envelope, not a node_id -> status
        # map: {"status", "num_nodes", ..., "nodes": {node_id: {...}}}. Calling
        # .get("healthy") on its top-level values raised AttributeError as soon
        # as any node was registered, making /ready a 500.
        node_health = coord.health_check()
        nodes = node_health.get("nodes", {}) if isinstance(node_health, dict) else {}
        healthy_nodes = sum(
            1 for h in nodes.values() if isinstance(h, dict) and h.get("healthy")
        )
        if nodes and healthy_nodes == 0:
            return error_response_from_request(503, "Service Unavailable", "No healthy nodes available", "health_error", request)

    return {"status": "ready"}


@router.get(
    "/live",
    summary="Kubernetes liveness probe",
    description="Kubernetes liveness probe. Returns 200 with uptime in seconds if the process is alive and not deadlocked. Designed for container orchestration health checks.",
    response_description="Liveness status with uptime",
    responses={200: {"model": LivenessResponse}},
)
async def liveness_check():
    """Kubernetes liveness probe.

    Returns 200 if the process is alive and not deadlocked.
    """
    return {"status": "alive", "uptime_seconds": time.time() - g.startup_time}


@router.get(
    "/healthz",
    summary="Plugin-based liveness probe",
    description="Liveness probe powered by HealthPlugin. Returns 200 when the process is responsive. "
                "Kubernetes restarts the pod only when this endpoint fails. Falls back to a basic "
                "alive response if the HealthPlugin is not enabled.",
    response_description="Liveness status",
    responses={200: {"model": LivenessResponse}},
)
async def healthz():
    """Plugin-based liveness probe (/healthz).

    Delegates to HealthPlugin.liveness() when available.
    Always returns 200 — Kubernetes restarts the pod only on failure.
    """
    plugin = _get_health_plugin()
    if plugin is not None:
        return plugin.liveness()
    # Fallback: basic alive check when plugin is not loaded
    return {"status": "alive", "uptime_seconds": time.time() - g.startup_time}


@router.get(
    "/readyz",
    summary="Plugin-based readiness probe",
    description="Readiness probe powered by HealthPlugin. Returns 200 only when the service can "
                "accept traffic: model loaded, error rate below threshold, GPU and system memory "
                "within limits, and circuit breaker not open. Returns 503 with reasons otherwise.",
    response_description="Readiness status with diagnostic details",
    responses={
        200: {"model": PluginReadinessResponse},
        503: {
            "description": "Service not ready — body lists the failing checks",
            "content": {
                "application/json": {
                    "example": {"status": "not_ready", "reasons": ["no_coordinator"]},
                },
            },
        },
    },
)
async def readyz():
    """Plugin-based readiness probe (/readyz).

    Delegates to HealthPlugin.readiness() which checks:
    - Coordinator is loaded
    - Error rate is below threshold
    - GPU memory is within limits
    - System memory is within limits
    - Circuit breaker is not open
    """
    reason = serving_unavailable_reason(g.coordinator)
    if reason:
        return JSONResponse(
            status_code=503, content={"status": "not_ready", "reasons": [reason]},
        )
    plugin = _get_health_plugin()
    if plugin is not None:
        # Offload to a thread: HealthPlugin.readiness() may call a remote
        # backend's synchronous load_model() probe (httpx.get, up to 5 s) —
        # blocking the event loop for that long stalls every other request.
        import asyncio

        body, status_code = await asyncio.to_thread(plugin.readiness)
        if status_code != 200:
            return JSONResponse(status_code=status_code, content=body)
        return body
    # Fallback: basic readiness when plugin is not loaded
    coord = g.coordinator
    if coord is None:
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reasons": ["no_coordinator"]},
        )
    remote_backend = _remote_backend_of(coord)
    if remote_backend is not None and not await _probe_remote_backend(remote_backend):
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "reasons": [
                    f"remote_backend_unreachable ({type(remote_backend).__name__})"
                ],
            },
        )
    return {"status": "ready"}


def _get_health_plugin():
    """Resolve HealthPlugin from the plugin system, if loaded."""
    try:
        # Imported lazily: server.py imports distllm.api.routes at module scope,
        # so a module-level `from distllm.api import server` here formed a
        # circular import that only worked when distllm.api was already
        # initialized (its eager __init__ imported server first). With the
        # package __init__ now lazy, importing distllm.api.routes directly
        # must not require server to be mid-import.
        from distllm.api import server as _server_state

        ps = getattr(_server_state, "state", None)
        if ps is None:
            return None
        plugin_sys = getattr(ps, "plugin_system", None)
        if plugin_sys is None:
            return None
        inst = plugin_sys.get_plugin("health")
        if inst and inst.instance is not None:
            return inst.instance
    except (AttributeError, Exception):
        # CQ-08: fail-open: optional health plugin absent -> treated as no health data.
        pass
    return None


def _remote_backend_of(coord: Any) -> Any:
    """Return *coord*'s remote backend adapter, or None (mock-safe)."""
    from distllm.core.strategies.remote_http import get_remote_backend

    return get_remote_backend(coord)


async def _probe_remote_backend(adapter: Any) -> bool:
    """Run the adapter's ``load_model()`` liveness probe off the event loop.

    ``OllamaBackendAdapter.load_model()`` is a synchronous ``httpx.get`` (5 s
    hard timeout) — run it in a thread so a dead backend cannot stall every
    other request on the server's event loop.  ``False`` (non-200/unreachable)
    or any exception is treated as not-ready.
    """
    import asyncio

    def _probe() -> bool:
        load = getattr(adapter, "load_model", None)
        if not callable(load):
            return False
        try:
            return bool(load())
        except Exception:
            return False

    return await asyncio.to_thread(_probe)


# `{model_id:path}` lets the id contain "/" -- every real HuggingFace id is
# "org/name", and a plain {model_id} matched only the first segment, so the
# route 404'd for every model this server actually loads.
@router.post(
    "/v1/models/{model_id:path}/warmup",
    summary="Warm up a model (CUDA graphs, caches)",
    description="Send dummy tokens through the model to warm CUDA graphs, kernel caches, and memory pools before production traffic arrives."
                " This reduces first-token latency (TTFT) for subsequent requests. Restricted to model-admin or higher.",
    response_description="Warmup status",
    responses={503: {"description": "Model not loaded or coordinator not initialized"}},
    dependencies=[Depends(require_role("model-admin"))],
)
async def warmup_model(model_id: str, request: Request):
    """Warm up a model by running a dummy forward pass."""
    coord = g.coordinator
    if coord is None:
        return error_response_from_request(503, "Service Unavailable", "No coordinator", "warmup_error", request)
    if coord.tokenizer is None:
        return error_response_from_request(503, "Service Unavailable", "Tokenizer not loaded", "warmup_error", request)

    dummy_prompt = "Hello"
    warmup_tokens = 16
    try:
        import asyncio
        result = await asyncio.to_thread(
            coord.generate, dummy_prompt,
            max_new_tokens=warmup_tokens, temperature=0.0,
        )
        return {"status": "ok", "model": model_id, "warmup_tokens": warmup_tokens, "length": len(result)}
    except Exception as e:
        # CQ-08: failure is returned to the caller as a 503 with str(e); nothing is swallowed.
        return error_response_from_request(503, "Warmup Failed", str(e), "warmup_error", request)


@router.get(
    "/metrics",
    summary="Prometheus metrics",
    description="Expose Prometheus-compatible metrics including service status, coordinator state, scheduler stats, prefix cache performance, GPU utilization, and system health. Returns plaintext in Prometheus exposition format. Unauthenticated (safe for Prometheus scrapers).",
    response_description="Prometheus-formatted metrics text",
    responses={
        200: {
            "description": "Prometheus text exposition format (version=0.0.4)",
            "content": {
                "text/plain": {
                    "schema": {"type": "string"},
                    "example": (
                        "# TYPE distllm_service_up gauge\n"
                        "distllm_service_up 1\n"
                        "# TYPE distllm_active_requests gauge\n"
                        "distllm_active_requests 3\n"
                    ),
                },
            },
        },
    },
)
async def metrics():
    """Prometheus-compatible metrics endpoint."""
    try:
        from prometheus_client import generate_latest
    except ImportError:
        # prometheus_client is the [observability] extra. Only the API-registry
        # exposition below needs it -- every coordinator gauge on this route is
        # formatted by hand -- so the route still serves, just without the
        # request-layer RED families.
        generate_latest = None

    coord = g.coordinator
    mon = g.monitor

    def _render_api_registry() -> str:
        # Include the API request-layer RED metrics recorded by
        # ObservabilityMiddleware into the shared exporter registry, so
        # /metrics reflects request rate/errors/duration in addition to
        # coordinator gauges. NOTE: production wiring gives the coordinator
        # this *same* exporter instance; _merge_expositions guarantees the
        # combined response exposes each family exactly once regardless.
        if generate_latest is None:
            return ""
        api_exporter = getattr(g, "metrics_exporter", None)
        api_registry = getattr(api_exporter, "registry", None)
        return generate_latest(api_registry).decode("utf-8") if api_registry is not None else ""

    if coord is None:
        # Return service status even when not initialized
        lines = [
            "# TYPE distllm_service_up gauge",
            "distllm_service_up 0",
            "# TYPE distllm_coordinator_loaded gauge",
            "distllm_coordinator_loaded 0",
        ]
        body = _merge_expositions(_render_api_registry(), "\n".join(lines))
        # Response(...) rather than a bare str: FastAPI would otherwise
        # JSON-encode the text and send application/json.
        return Response(content=body, media_type=PROMETHEUS_MEDIA_TYPE)

    # Use Prometheus exporter if available. The server always wires an
    # exporter into the coordinator (server.py sets state.metrics_exporter),
    # but without the [observability] extra it is a stub whose
    # generate_metrics() returns b"" -- so gating on the object alone would
    # serve an empty body instead of the hand-formatted gauges below.
    from distllm.observability import exporter as _exporter_mod

    if coord.metrics_exporter and _exporter_mod._PROMETHEUS_AVAILABLE:
        coord.metrics_exporter.populate_gauges(coordinator=coord)
        # Render the API registry AFTER populate_gauges: the shared-instance
        # wiring means this render already includes the refreshed coordinator
        # gauges, so the dedup below cannot keep a stale pre-population copy.
        sections = [_render_api_registry()]
        data = coord.metrics_exporter.generate_metrics()
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        sections.append(data)
        return Response(
            content=_merge_expositions(*sections),
            media_type=PROMETHEUS_MEDIA_TYPE,
        )

    # Fallback: dict-based text format
    m = coord.get_metrics()
    lines = []

    # Add service status
    lines.append("# TYPE distllm_service_up gauge")
    lines.append("distllm_service_up 1")
    lines.append("# TYPE distllm_coordinator_loaded gauge")
    lines.append("distllm_coordinator_loaded 1")

    for name, value in m.items():
        if isinstance(value, (int, float)):
            lines.append(f"# TYPE {name} gauge")
            lines.append(f"{name} {value}")
        else:
            lines.append(f"# {name} {value}")

    # Add scheduler metrics
    if coord.scheduler:
        stats = coord.scheduler.stats()
        lines.append("# TYPE distllm_active_requests gauge")
        lines.append(f"distllm_active_requests {stats['active_requests']}")
        lines.append("# TYPE distllm_pending_requests gauge")
        lines.append(f"distllm_pending_requests {stats['pending_requests']}")

    # Add prefix cache metrics
    if coord.prefix_cache:
        pc_stats = coord.prefix_cache.stats()
        for name, value in pc_stats.items():
            if isinstance(value, (int, float)):
                lines.append(f"# TYPE distllm_{name} gauge")
                lines.append(f"distllm_{name} {value}")

    # Add system metrics
    if mon:
        sys_metrics = mon.collect()
        if "cpu" in sys_metrics:
            lines.append("# TYPE distllm_cpu_percent gauge")
            lines.append(f"distllm_cpu_percent {sys_metrics['cpu']['percent']}")
        if "gpu" in sys_metrics:
            gpu = sys_metrics["gpu"]
            if "memory_percent" in gpu:
                lines.append("# TYPE distllm_gpu_memory_percent gauge")
                lines.append(f"distllm_gpu_memory_percent {gpu['memory_percent']}")
            if "temperature_c" in gpu:
                lines.append("# TYPE distllm_gpu_temperature_c gauge")
                lines.append(f"distllm_gpu_temperature_c {gpu['temperature_c']}")

    # Add readiness status
    lines.append("# TYPE distllm_ready gauge")
    lines.append(f"distllm_ready {1 if not getattr(coord, '_shutting_down', False) else 0}")

    body = _merge_expositions(_render_api_registry(), "\n".join(lines))
    return Response(content=body, media_type=PROMETHEUS_MEDIA_TYPE)


@router.post(
    "/v1/update-params/{request_id}",
    summary="Update generation parameters",
    description="Dynamically update generation parameters (temperature, top_p, top_k) for an in-progress streaming request. Enables real-time steering of model output without restarting generation.",
    response_description="Updated parameter values for the request",
    responses={
        404: {"description": "Request ID not found or already completed"},
        503: {"description": "Coordinator not initialized"},
    },
    dependencies=[Depends(require_role("inference-only"))],
)
async def update_generation_params(request_id: str, params: ParamUpdateRequest):
    """Update generation parameters for an in-progress request.

    Allows changing temperature, top_p, and top_k mid-generation for streaming requests.
    """
    coord = g.coordinator
    if coord is None:
        raise HTTPException(status_code=503, detail="Coordinator not initialized")

    puc = getattr(coord, '_param_update_channel', None)
    if puc is None:
        raise HTTPException(
            status_code=503, detail="param_update_channel not available"
        )
    # Only forward the fields the caller actually set. Passing None for unset
    # fields used to overwrite the live params (GenerationParams.update does a
    # bare setattr), so the next sampling step compared None against int/float
    # and the stream died mid-flight (token_generator.py top_k/top_p checks).
    updates = {
        name: value
        for name, value in (
            ("temperature", params.temperature),
            ("top_p", params.top_p),
            ("top_k", params.top_k),
        )
        if value is not None
    }
    # ParamUpdateChannel.update() returns None; it is not a status signal.
    # Look the params up directly to distinguish "unknown request" (404) from
    # "updated" (200).
    if puc.get(request_id) is None:
        raise HTTPException(status_code=404, detail=f"Request {request_id} not found or already completed")
    puc.update(request_id, **updates)
    updated = puc.get(request_id)
    if updated is None:
        # Unregistered between the lookup and the update: the stream ended.
        raise HTTPException(status_code=404, detail=f"Request {request_id} not found or already completed")

    return {
        "request_id": request_id,
        "temperature": updated.temperature,
        "top_p": updated.top_p,
        "top_k": updated.top_k,
    }
