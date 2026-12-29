"""Coordinator creation and gRPC node wrapper for the distributed LLM API server."""
from __future__ import annotations

import os
from typing import Any

from loguru import logger

from distllm.api.server_config import _grpc_max_workers
from distllm.api.server_state import state
from distllm.config.settings import DistLLMSettings
from distllm.core.coordinator import Coordinator
from distllm.core.monitor import SystemMonitor
from distllm.errors import ConfigError

__all__ = [
    "create_coordinator",
    "_CoordinatorNode",
    "_build_remote_backend",
]


def _configured_preferred_backend(settings: Any) -> str:
    """Read ``settings.hardware.preferred_backend`` with stub tolerance.

    Duck-typed settings stand-ins without a ``hardware`` section keep the
    default ``"auto"``; non-string values (e.g. a test MagicMock) are ignored
    the same way.  This is the single runtime reader of the setting.
    """
    try:
        preferred = settings.hardware.preferred_backend
    except AttributeError:
        return "auto"
    if isinstance(preferred, str):
        return preferred
    return "auto"


def _build_remote_backend(settings: DistLLMSettings) -> Any | None:
    """Build the generate-only remote backend adapter named by *settings*.

    NEW-3: when ``settings.hardware.preferred_backend`` names a generate-only
    backend (``ollama`` today), the coordinator serves through that adapter
    (``RemoteHttpStrategy``) instead of a local model/pipeline workers.  The
    backend is resolved through the registry with ``require_forward=False``
    — ``select_backend()``'s default ``require_forward=True`` filters
    generate-only adapters out (see ``backends/registry.py``).

    Returns ``None`` when no remote backend is selected:
      * ``preferred_backend == "auto"`` (the default), or
      * the preferred backend is a forward-capable local engine
        (``vllm``/``pytorch``/``llamacpp``) — those keep the existing
        in-process ``ModelPartitioner`` / worker-pipeline paths.

    Raises :class:`ConfigError` when the operator explicitly asked for a
    generate-only backend (e.g. ``ollama``) but it cannot be selected
    (e.g. its client dependency is missing): silently falling back to a
    different engine would hide the misconfiguration.
    """
    preferred = _configured_preferred_backend(settings)
    if preferred in ("", "auto"):
        return None

    # Imported lazily so the default (``auto``) startup path never pays the
    # registry's built-in probing cost (~15 s on a cold import).
    import distllm.backends as backends_pkg
    from distllm.backends import get_backend, select_backend
    from distllm.backends.ollama_backend import (
        OllamaBackendAdapter,
        OllamaBackendConfig,
    )

    preferred_cls = get_backend(preferred)
    if preferred_cls is None:
        # A test (or embedder) may have called BackendRegistry.reset(); the
        # built-in registration is idempotent, so restore it and re-check.
        backends_pkg._register_builtins()
        preferred_cls = get_backend(preferred)
    if preferred_cls is None:
        logger.warning(
            f"preferred_backend '{preferred}' is not a registered backend; "
            "keeping the default serving path"
        )
        return None
    if preferred_cls.supports_forward() is not False:
        # Forward-capable local engines are not routed through this seam.
        return None

    adapter_cls = select_backend(preferred_backend=preferred, require_forward=False)
    if adapter_cls is not preferred_cls:
        # select_backend() falls back to auto-selection when the preferred
        # backend is unavailable; for an explicit generate-only request that
        # would silently serve from a different engine.
        raise ConfigError(
            f"preferred_backend '{preferred}' is not available",
            context={"preferred_backend": preferred},
            user_message=(
                f"The configured backend '{preferred}' is not available "
                f"({preferred_cls.display_name()} requires its client "
                "dependency, e.g. httpx for Ollama)."
            ),
            remediation_hint=(
                "Install the backend's dependency or set "
                "hardware.preferred_backend: auto."
            ),
        )

    if preferred == "ollama":
        return OllamaBackendAdapter(OllamaBackendConfig.from_settings(settings))

    # Other generate-only adapters (TGI/...) have their own config classes;
    # only Ollama is wired from settings today.
    raise ConfigError(
        f"preferred_backend '{preferred}' is generate-only and has no "
        "settings-to-adapter wiring yet",
        context={"preferred_backend": preferred},
        remediation_hint=(
            "Use hardware.preferred_backend: ollama, or construct the "
            "adapter directly and pass remote_backend= to Coordinator()."
        ),
    )



def _resolve_cluster_key() -> str | None:
    """Resolve the shared cluster key the same way `cluster join` does.

    Resolution order: ``DISTLLM_CLUSTER_KEY`` env var, then
    ``~/.distllm/cluster_key``.  Without this the API server always built its
    coordinator with ``cluster_key=None``, so the NodeService gRPC servicer
    fail-closed rejected every worker RPC — `cluster join` on a fresh machine
    could never register a node against a server started by `cluster start`.
    """
    key = os.environ.get("DISTLLM_CLUSTER_KEY", "")
    if key:
        return key
    key_path = os.path.expanduser("~/.distllm/cluster_key")
    if os.path.isfile(key_path):
        try:
            with open(key_path) as f:
                return f.read().strip() or None
        except OSError:
            return None
    return None


def create_coordinator(
    model_name: str,
    dtype: str = "float16",
    local: bool = False,
    max_batch_size: int = 1,
    max_tokens_per_batch: int = 4096,
    settings: DistLLMSettings | None = None,
    download_dir: str | None = None,
) -> Coordinator:
    """Create and configure the coordinator."""
    if settings:
        max_batch_size = settings.batching.max_batch_size
        max_tokens_per_batch = settings.batching.max_tokens_per_batch

    try:
        from distllm.dist.config import WideAreaConfig
    except ImportError:
        WideAreaConfig = None

    wide_area_config = None
    if settings and settings.wide_area.enabled:
        wa = settings.wide_area
        wide_area_config = WideAreaConfig(
            enabled=wa.enabled,
            p2p_forwarding=wa.p2p_forwarding,
            tokens_before_forward=wa.tokens_before_forward,
            wan_timeout_seconds=wa.wan_timeout_seconds,
            max_retries=wa.max_retries,
            backoff_base_seconds=wa.backoff_base_seconds,
        )

    # NEW-3: a generate-only remote backend (hardware.preferred_backend:
    # ollama) turns the coordinator into a single-node HTTP client of that
    # server via RemoteHttpStrategy.  None keeps the existing paths.
    remote_backend = _build_remote_backend(settings) if settings else None

    coord = Coordinator(
        model_name=model_name,
        dtype=dtype,
        max_batch_size=max_batch_size,
        max_tokens_per_batch=max_tokens_per_batch,
        metrics_exporter=state.metrics_exporter,
        wide_area_config=wide_area_config,
        plugin_system=getattr(state, "plugin_system", None),
        cluster_key=(
            getattr(settings.coordinator, "cluster_key", None) if settings else None
        ) or _resolve_cluster_key(),
        model_cache_dir=download_dir,
        remote_backend=remote_backend,
        pipeline_tls=bool(settings and settings.tls.enabled),
        tls_ca_cert=settings.tls.ca_cert_file if settings else None,
    )

    if remote_backend is not None:
        # Readiness probe: load_model() hits the server's /api/tags.  A False
        # result is not fatal at startup (the server may come up later); the
        # /ready endpoint re-probes and reports not-ready until it is.
        ready = remote_backend.load_model()
        logger.info(
            f"Coordinator using remote backend '{type(remote_backend).__name__}' "
            f"for model: {model_name} (reachable={ready})"
        )
    elif local:
        coord.load_local_model()
        logger.info(f"Coordinator loaded model locally: {model_name}")
    else:
        logger.info(f"Coordinator ready for distributed mode: {model_name}")

    # Start the coordinator's background services (health probing, failover
    # state machine, discovery, batch scheduler wiring, ...).  Nothing in the
    # API-server path used to call this: the server only loaded the model and
    # started the gRPC listener, so `subsystems` stayed empty and a worker
    # that crashed remained healthy=True forever (the health loop that would
    # have flipped it never ran).  blocking=False keeps the call returning;
    # the lifespan owns shutdown via coord.stop().
    try:
        coord.start(blocking=False)
        logger.info("Coordinator background services started")
    except Exception as e:
        logger.warning(f"Coordinator background services failed to start: {e}")

    # Start gRPC server for worker connections
    # Create a minimal node-like object for the gRPC server
    # The port is configurable (DISTLLM_COORDINATOR__PORT / config.yaml
    # coordinator.port): `distllm cluster start --port N` passes it through,
    # and a launcher that advertises one port while the server binds another
    # leaves every worker's join attempt hitting a dead port.
    coord_port = 50050  # Default coordinator gRPC port
    if settings is not None:
        coord_port = int(getattr(settings.coordinator, "port", 50050) or 50050)
    try:
        from distllm.dist.node_service import NodeServer

        # Determine TLS config from settings
        coord_tls = False
        coord_cert_file: str | None = None
        coord_key_file: str | None = None
        coord_ca_cert: str | None = None
        if settings and settings.tls.enabled:
            coord_tls = True
            coord_cert_file = settings.tls.cert_file
            coord_key_file = settings.tls.key_file
            coord_ca_cert = settings.tls.ca_cert_file

        # Create a wrapper that provides the interface NodeServer expects
        class _CoordinatorNode:
            def __init__(self, coordinator: Coordinator) -> None:
                self._coord = coordinator
                self.node_id = "coordinator"
                self.host = settings.coordinator.host if settings else "0.0.0.0"
                self.port = coord_port
                self.start_layer = 0
                self.end_layer = 0
                self.total_layers = 0
                self.healthy = True
                self.partitioner = None

            def forward_fn(self, **kwargs: Any) -> Any:
                return self._coord.generate(**kwargs)

            def health_check(self) -> bool:
                return True

        coord._node_wrapper = _CoordinatorNode(coord)
        coord._node_server = NodeServer(
            coord._node_wrapper,
            port=coord_port,
            max_workers=_grpc_max_workers(),
            cluster_key=getattr(coord.config, "cluster_key", None),
            host=coord._node_wrapper.host,
        )
        coord._node_server.start(
            use_tls=coord_tls,
            cert_file=coord_cert_file,
            key_file=coord_key_file,
            ca_cert=coord_ca_cert,
            require_client_auth=bool(settings and settings.tls.require_client_cert),
        )
        if coord_tls:
            logger.info(f"Coordinator gRPC server started on port {coord_port} with TLS for worker connections")
        else:
            logger.info(f"Coordinator gRPC server started on port {coord_port} for worker connections (no TLS)")
    except Exception as e:
        logger.warning(f"Could not start gRPC server on port {coord_port}: {e}")
        logger.warning("Workers will not be able to connect. Run 'system coordinator' separately.")

    monitor_inst = SystemMonitor()
    state.coordinator = coord
    state.monitor = monitor_inst

    # Federated merge coordinator. Every /v1/federated route reads
    # g.get("federated_merge") and answers 503 when it is absent — and nothing
    # in the codebase ever assigned it, so the whole federated group was dead
    # while `model federate train` still printed success. Wire it here.
    # min_nodes_per_round is 1: a single node must be able to run a round, which
    # is what a laptop testing the feature expects.
    try:
        from distllm.dist.federated_merge import FederatedMergeCoordinator

        state.federated_merge = FederatedMergeCoordinator(min_nodes_per_round=1)
        logger.info("Federated merge coordinator registered")
    except Exception as e:
        logger.warning(f"Federated merge coordinator unavailable: {e}")

    return coord
