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

__all__ = [
    "create_coordinator",
    "_CoordinatorNode",
]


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
    )

    if local:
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
                self.host = "0.0.0.0"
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
        )
        coord._node_server.start(
            use_tls=coord_tls,
            cert_file=coord_cert_file,
            key_file=coord_key_file,
            ca_cert=coord_ca_cert,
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
