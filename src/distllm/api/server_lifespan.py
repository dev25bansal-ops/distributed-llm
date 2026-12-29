"""Lifespan management for the DistLLM API server.

Extracted from ``server.py`` to reduce module size and clarify lifecycle
boundaries.  Exports ``create_lifespan()`` which returns the async
generator function that FastAPI expects for its ``lifespan`` parameter.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import threading
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, nullcontext, suppress

from fastapi import FastAPI
from loguru import logger

from distllm.api.server_state import state
from distllm.config.settings import DistLLMSettings
from distllm.core.api_key_store import get_api_key_store
from distllm.core.plugin_system import PluginSystem
from distllm.dashboard.ws_handler import metrics_broadcaster
from distllm.observability.exporter import DistLLMPrometheusExporter
from distllm.observability.logging import setup_logging
from distllm.observability.tracing import setup_tracing
from distllm.plugins.builtin import (
    AuditLogPlugin,
    AuthPlugin,
    MetricsPlugin,
    RateLimitPlugin,
)
from distllm.plugins.health_plugin import HealthPlugin


def _init_observability() -> None:
    """Initialize tracing, logging, metrics exporter."""
    setup_logging(level="INFO", json_format=True)

    from distllm.security.log_redaction import install_global_redaction
    install_global_redaction()  # redact secrets/PII in loguru + stdlib output

    # Tracing sampling: default to 10% (head-based) in production.
    # Set DISTLLM_TRACE_SAMPLE_RATE=1.0 for full traces during debugging.
    import os as _os

    _trace_sample_rate = float(_os.environ.get("DISTLLM_TRACE_SAMPLE_RATE", "0.1"))
    try:
        setup_tracing(
            service_name="distllm-api",
            sampling_strategy="head",
            sampling_ratio=min(1.0, max(0.0, _trace_sample_rate)),
        )
    except RuntimeError as exc:
        # Tracing is optional: the SDK lives in the [observability] extra. A
        # deployment that did not install it must still serve requests -- the
        # old unconditional call made the server fail to start at all.
        logger.info(f"Tracing disabled: {exc}")

    # Reuse the exporter the module already built (server.py:409) and handed
    # to ObservabilityMiddleware. Creating a second DistLLMPrometheusExporter
    # here — which this line used to do — left the middleware recording every
    # request-layer RED metric into an orphaned registry: /metrics renders
    # state.metrics_exporter (the new one), so requests_total,
    # request_latency_seconds and errors_total were all invisible.
    # When the state has been reset (test harnesses), restore the exact
    # instance the middleware references rather than building a fresh one.
    if state.metrics_exporter is None:
        from distllm.api.server import _METRICS_EXPORTER

        state.metrics_exporter = _METRICS_EXPORTER

    # OpenTelemetry metrics: only meaningful with an OTLP endpoint. Without
    # this call the whole DistLLMMetrics surface (node latency, generation
    # duration, draft acceptance) stayed unregistered -- setup_metrics was
    # never invoked anywhere in production and the OTel instruments were
    # decoration. A deployment without the observability extra keeps serving.
    _otlp_metrics_endpoint = _os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
    if _otlp_metrics_endpoint:
        try:
            from distllm.observability.metrics import setup_metrics

            setup_metrics(service_name="distllm-api", endpoint=_otlp_metrics_endpoint)
        except RuntimeError as exc:
            logger.info(f"OTel metrics disabled: {exc}")


def _init_plugins(ps: PluginSystem) -> None:
    """Register + load + init + start built-in plugins."""
    for cls in (RateLimitPlugin, AuditLogPlugin, MetricsPlugin, HealthPlugin, AuthPlugin):
        ps.register(cls)
    ps.load_all()
    ps.init_all()
    ps.start_all()
    logger.info(f"Plugin system ready: {len(ps.list_plugins())} plugins active")


def _start_ws_broadcaster() -> None:
    """Start the WebSocket metrics broadcaster background task."""
    if state.coordinator is not None:
        state.ws_broadcast_task = asyncio.create_task(metrics_broadcaster(state.coordinator))


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan: initialize on startup, clean up on shutdown."""
    import signal

    _init_observability()

    # DISTLLM_DEBUG_MIDDLEWARE=1: log the effective middleware chain at startup.
    # The import-time call in server.py runs before setup_logging() reconfigures
    # loguru (logger.remove() drops the default stderr sink); repeating it here
    # guarantees the line lands in the configured JSON/loki sink.
    if os.environ.get("DISTLLM_DEBUG_MIDDLEWARE") == "1":
        from distllm.api.server import log_middleware_chain

        log_middleware_chain()

    # Initialize plugin system and register built-in plugins
    plugin_config = {"verify_plugins": getattr(state, "verify_plugins", False)}
    state.plugin_system = PluginSystem(config=plugin_config)
    _init_plugins(state.plugin_system)

    # Register SIGHUP handler for configuration hot-reload (Unix only)
    if hasattr(signal, "SIGHUP"):
        _reload_queue: list[dict] = []
        _reload_lock = threading.Lock()

        def _reload_config(signum, frame):
            """Reload configuration on SIGHUP via event loop.

            Signal handlers must not modify shared state directly.
            Instead, enqueue the reload request and let the event loop
            process it asynchronously to avoid race conditions.
            """
            try:
                config_path = os.environ.get("DISTLLM_CONFIG", "config.yaml")
                if os.path.exists(config_path):
                    new_settings = DistLLMSettings.from_yaml(config_path=config_path)
                    with _reload_lock:
                        _reload_queue.append({"settings": new_settings, "path": config_path})
                    logger.info(f"Config hot-reload queued from {config_path}")
                else:
                    logger.warning(f"Config file not found: {config_path}")
            except Exception as e:
                logger.error(f"Config reload failed: {e}")

        async def _process_reload_queue():
            """Process queued config reload requests on the event loop.

            Wrapped with a top-level try/except so that any unexpected error
            does not silently kill the task and permanently break SIGHUP
            config reload until the process is restarted.
            """
            while True:
                try:
                    await asyncio.sleep(1.0)
                    with _reload_lock:
                        if not _reload_queue:
                            continue
                        items = _reload_queue[:]
                        _reload_queue.clear()

                    for item in items:
                        new_settings = item["settings"]
                        config_path = item["path"]
                        coord = getattr(state, "coordinator", None)
                        if coord is not None:
                            logger.info(f"Config reloaded from {config_path}")
                            scheduler = getattr(coord, "scheduler", None)
                            if scheduler is not None:
                                if hasattr(new_settings, "batching"):
                                    with (
                                        scheduler._lock
                                        if hasattr(scheduler, "_lock")
                                        else nullcontext()
                                    ):
                                        scheduler.max_batch_size = new_settings.batching.max_batch_size
                                        scheduler.max_tokens_per_batch = new_settings.batching.max_tokens_per_batch
                        else:
                            logger.info("Config reloaded (no coordinator to update)")
                except Exception:
                    logger.exception(
                        "Config reload queue processor error -- continuing (SIGHUP reloads remain available)"
                    )
                    continue

        # signal.signal only works in the main thread. Lifespan runs there
        # under uvicorn, but TestClient/embedding hosts run it elsewhere and
        # the ValueError used to crash server startup outright (measured
        # remotely: test_real_app_records_metrics_on_request). Skip hot-reload
        # registration there instead of failing the app.
        try:
            signal.signal(signal.SIGHUP, _reload_config)
            logger.info("SIGHUP handler registered for config hot-reload")
        except (ValueError, OSError) as exc:
            logger.warning(
                "SIGHUP config hot-reload unavailable (%s) — not in main thread; "
                "restart to apply config changes", exc,
            )

        # Start background processor on the event loop
        asyncio.ensure_future(_process_reload_queue())

    # Security warning when TLS is disabled
    if not os.environ.get("DISTLLM_TLS_ENABLED", "").lower() in ("1", "true"):
        logger.warning(
            "TLS is DISABLED. API keys and data are transmitted in plaintext. "
            "Set DISTLLM_TLS_ENABLED=true for production deployments."
        )

    # Log API key presence (never log the raw key)
    store = get_api_key_store()
    display_key = store.get_display_key()
    if display_key:
        fingerprint = hashlib.sha256(display_key.encode()).hexdigest()[:12]
        logger.info("API key configured (fingerprint: %s...)", fingerprint)
        logger.info("Use 'distllm config keys' to view or rotate keys.")
    else:
        logger.info("API keys loaded from config file. Use 'distllm config keys' to manage.")

    _start_ws_broadcaster()
    try:
        yield
    finally:
        try:
            if state.ws_broadcast_task:
                state.ws_broadcast_task.cancel()
                with suppress(asyncio.CancelledError):
                    await state.ws_broadcast_task
                state.ws_broadcast_task = None
        finally:
            if state.plugin_system:
                state.plugin_system.stop_all()


def create_lifespan():
    """Create the lifespan async generator function for FastAPI.

    Returns the ``@asynccontextmanager`` async generator that FastAPI
    calls on startup and shutdown.
    """
    return _lifespan
