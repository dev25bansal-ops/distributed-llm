"""Worker node for distributed LLM inference.

Each worker loads a subset of the model layers and serves them via
gRPC for remote forward passes. The coordinator sends input through
all workers in pipeline order.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import dataclass

from loguru import logger

# Optional dependency detection for torch
_TORCH_AVAILABLE: bool
try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError:
    _TORCH_AVAILABLE = False


def _require_torch() -> None:
    """Raise a helpful ImportError if torch is not installed."""
    if not _TORCH_AVAILABLE:
        raise ImportError(
            "torch is required for worker node; "
            "install with pip install distributed-llm[self-hosted]"
        )


@dataclass
class _SimpleCompressionConfig:
    """Minimal compression config for CLI-driven worker startup.

    Defined at module level so it is importable/visible to introspection
    tools and avoids defining a dataclass inside a function body.
    """

    method: str
    enabled: bool
    target_bits: int
    pruning_ratio: float
    distillation_teacher: str | None
    calibration_samples: int
    pruning_targets: list

def _validate_state_dict_keys(model, state_dict: dict) -> None:
    """Log warnings for unexpected keys in *state_dict* before loading.

    Raises no exception — the caller still uses ``strict=False`` because
    the state dict contains a layer subset, so missing model keys are
    expected.  Unexpected keys (e.g. from a different architecture) are
    reported so silent corruption is avoided.
    """

    model_keys = set(model.state_dict().keys())
    state_keys = set(state_dict.keys())
    unexpected = state_keys - model_keys
    if unexpected:
        logger.warning(
            f"State dict contains {len(unexpected)} key(s) not found in "
            f"the model — possible architecture mismatch: {list(unexpected)[:5]}..."
        )

from distllm.config.loader import QuantizationConfig
from distllm.config.settings import DistLLMSettings
from distllm.core.debug import set_debug_mode
from distllm.dist.node_service import NodeServer
from distllm.dist.privacy import PrivacySplitConfig
from distllm.models.partitioner import ModelPartitioner

class WorkerNode:
    """A worker node that runs a subset of model layers in the pipeline."""

    def __init__(
        self,
        node_id: str,
        model_name: str,
        start_layer: int,
        end_layer: int,
        total_layers: int,
        port: int,
        coordinator_host: str = "localhost",
        coordinator_port: int = 50050,
        device: str = "auto",
        dtype: str = "float16",
        quantization_config=None,
        expert_ids: list[int] | None = None,
        compression_config=None,
        privacy_config: PrivacySplitConfig | None = None,
        vram_gb: float | None = None,
        host: str = "127.0.0.1",
        coordinator_api_url: str | None = None,
    ):
        self.node_id = node_id
        self.model_name = model_name
        self.start_layer = start_layer
        self.end_layer = end_layer
        self.total_layers = total_layers
        self.port = port
        self.host = host
        self.coordinator_api_url = coordinator_api_url
        self._coordinator_ca_cert = None
        self.coordinator_host = coordinator_host
        self.coordinator_port = coordinator_port
        self.device = device
        self.dtype = dtype
        self.quantization_config = quantization_config
        self.expert_ids = expert_ids or []
        self.compression_config = compression_config
        self.privacy_config = privacy_config or PrivacySplitConfig()
        # Per-worker GPU memory cap (see _apply_vram_cap). None = unlimited.
        self.vram_gb = vram_gb

        self.partitioner: ModelPartitioner | None = None
        self.is_first = (start_layer == 0)
        self.is_last = (end_layer >= total_layers - 1)
        self.is_privacy_node = self.privacy_config.enabled
        self._ready = False  # Set to True only after load_model() succeeds

    def load_model(self, model_cache_dir: str | None = None,
                   weight_source: str | None = None) -> None:
        """Load assigned model layers. Supports P2P weight transfer.

        Priority:
          1. Local model cache (model_cache_dir)
          2. P2P weight transfer from another node (weight_source)
          3. HuggingFace download (default)

        Args:
            model_cache_dir: Shared cache directory for model layers.
            weight_source: ``host:port`` of a peer node that can serve weights.
        """

        _require_torch()
        target_device = self._get_device()

        # Per-worker VRAM cap.  Two workers on one physical GPU (e.g. Windows
        # and WSL Ubuntu sharing a single card) otherwise race for the whole
        # card and the second OOMs.  torch's per-process memory fraction makes
        # the allocator refuse allocations past the budget, so each worker
        # stays inside its share.  Set via --vram-gb or DISTLLM_VRAM_GB.
        self._apply_vram_cap(target_device)

        # Priority 1: Local model cache
        if model_cache_dir:
            from distllm.dist.model_store import ModelStore
            store = ModelStore(cache_dir=model_cache_dir)
            cached_path = store.get_layer_path(
                self.model_name, self.start_layer, self.end_layer,
            )
            if cached_path:
                logger.info(f"Loading layers from cache: {cached_path}")
                self.partitioner = ModelPartitioner(
                    model_name=self.model_name,
                    device=self.device,
                    dtype=self.dtype,
                )
                state_dict = torch.load(cached_path, map_location=target_device, weights_only=True)
                self.partitioner.load_layer_subset(
                    self.start_layer, self.end_layer, self.total_layers,
                )
                _validate_state_dict_keys(self.partitioner.full_model, state_dict)
                self.partitioner.full_model.load_state_dict(state_dict, strict=False)
                logger.info(f"[{self.node_id}] Cached layers {self.start_layer}-{self.end_layer} loaded")
                return

        # Priority 2: P2P weight transfer from another node
        if weight_source:
            host, port_str = weight_source.rsplit(":", 1)
            port = int(port_str)
            from distllm.dist.node_client import request_layer_weights
            logger.info(f"Requesting weights from {weight_source} "
                         f"(layers {self.start_layer}-{self.end_layer})")
            weights_bytes = request_layer_weights(
                host, port,
                self.model_name, self.start_layer, self.end_layer,
                cluster_key=self.cluster_key if hasattr(self, 'cluster_key') else None,
            )
            if weights_bytes:
                import io
                state_dict = torch.load(io.BytesIO(weights_bytes), map_location=target_device, weights_only=True)
                self.partitioner = ModelPartitioner(
                    model_name=self.model_name,
                    device=self.device,
                    dtype=self.dtype,
                )
                self.partitioner.load_layer_subset(
                    self.start_layer, self.end_layer, self.total_layers,
                )
                _validate_state_dict_keys(self.partitioner.full_model, state_dict)
                self.partitioner.full_model.load_state_dict(state_dict, strict=False)
                logger.info(f"[{self.node_id}] P2P layers {self.start_layer}-{self.end_layer} loaded")

                if model_cache_dir:
                    from distllm.dist.model_store import ModelStore
                    store = ModelStore(cache_dir=model_cache_dir)
                    save_path = store.save_layer_weights(
                        self.model_name, self.start_layer, self.end_layer,
                    )
                    store.save_layer_manifest(self.model_name, self.total_layers)
                    torch.save(self.partitioner.full_model.state_dict(), save_path)
                    logger.info(f"[{self.node_id}] Layers cached to {save_path}")
                return
            logger.warning(f"P2P weight transfer from {weight_source} failed, "
                           f"falling back to HuggingFace")

        # Priority 3: the partitioner owns selective Hugging Face loading and
        # the pinned revision. A separate ModelHub prefetch used a different
        # cache and defaulted to main, so an offline worker failed even when
        # its exact checkpoint was already in the Transformers cache.
        self.partitioner = ModelPartitioner(
            model_name=self.model_name,
            device=self.device,
            dtype=self.dtype,
            quantization_config=self.quantization_config,
            compression_config=self.compression_config,
        )

        self.partitioner.load_layer_subset(
            self.start_layer, self.end_layer, self.total_layers, device=target_device
        )

        if model_cache_dir:
            from distllm.dist.model_store import ModelStore
            store = ModelStore(cache_dir=model_cache_dir)
            save_path = store.save_layer_weights(
                self.model_name, self.start_layer, self.end_layer,
            )
            store.save_layer_manifest(self.model_name, self.total_layers)
            if hasattr(self, 'partitioner') and self.partitioner and hasattr(self.partitioner, 'full_model'):
                torch.save(self.partitioner.full_model.state_dict(), save_path)
                logger.info(f"[{self.node_id}] Layers cached to {save_path}")

        logger.info(f"[{self.node_id}] Model loaded: layers {self.start_layer}-{self.end_layer}")
        logger.info(f"[{self.node_id}] Role: first={self.is_first}, last={self.is_last}")
        logger.info(f"[{self.node_id}] Device: {target_device}")

    def _get_device(self) -> str:
        """Determine the best device to use (cross-platform)."""

        if self.device == "auto":
            from distllm.core.device_registry import detect_platform
            return detect_platform()
        return self.device

    def verify_model_integrity(self, expected_checksum: str | None = None) -> str:
        """Verify the integrity of loaded model weights.

        Computes SHA-256 of the loaded state dict and optionally compares
        against an expected checksum.

        Args:
            expected_checksum: Optional hex SHA-256 to compare against.

        Returns:
            Hex SHA-256 checksum of the loaded weights.

        Raises:
            RuntimeError: If model is not loaded.
            ValueError: If checksum doesn't match.
        """

        _require_torch()
        if self.partitioner is None or not hasattr(self.partitioner, "full_model"):
            raise RuntimeError("Model not loaded. Call load_model() first.")

        state_dict = self.partitioner.full_model.state_dict()
        # Sort keys for deterministic hashing
        sorted_keys = sorted(state_dict.keys())
        hasher = hashlib.sha256()
        for key in sorted_keys:
            hasher.update(key.encode("utf-8"))
            tensor = state_dict[key]
            hasher.update(tensor.cpu().numpy().tobytes())

        checksum = hasher.hexdigest()
        logger.info(f"[{self.node_id}] Model integrity: SHA-256={checksum[:16]}...")

        if expected_checksum and checksum != expected_checksum:
            raise ValueError(
                f"Model integrity check failed! "
                f"Expected {expected_checksum[:16]}..., got {checksum[:16]}..."
            )

        return checksum

    def reconnect_to_coordinator(
        self,
        new_coordinator_host: str,
        new_coordinator_port: int,
        cluster_key: str | None = None,
    ) -> bool:
        """Reconnect to a new coordinator after failover.

        Stops the current gRPC server and restarts it, registering with
        the new coordinator.

        Args:
            new_coordinator_host: New coordinator hostname.
            new_coordinator_port: New coordinator gRPC port.
            cluster_key: Optional shared secret for authentication.

        Returns:
            True if reconnection succeeded.
        """

        logger.info(
            f"[{self.node_id}] Reconnecting to coordinator at "
            f"{new_coordinator_host}:{new_coordinator_port}"
        )

        # Stop existing server
        self.stop()

        # Update coordinator address
        self.coordinator_host = new_coordinator_host
        self.coordinator_port = new_coordinator_port

        # Restart server (model is already loaded, no need to reload)
        try:
            from distllm.dist.node_service import NodeServer

            self._server = NodeServer(
                self, port=self.port, cluster_key=cluster_key,
                host=self.host,
            )
            self._server.start(**getattr(self, "_server_tls_options", {"use_tls": True}))
            logger.info(f"[{self.node_id}] Reconnected to new coordinator")
            return True
        except Exception as e:
            logger.error(f"[{self.node_id}] Reconnection failed: {e}")
            return False

    def forward_fn(
        self,
        hidden_states: torch.Tensor | None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass through assigned layers with KV cache support.

        When privacy mode is enabled (self.is_privacy_node), this node is part of
        a privacy-preserving split. Prefix and suffix layers stay on the requester
        device; only trunk (middle) layers are routed to peers. Peers never see
        the raw input embeddings or the final logits.
        """

        _require_torch()
        if self.partitioner is None:
            raise RuntimeError("Model not loaded. Call load_model() before starting the node.")

        # Entry-role input contract.  The entry node (layers starting at 0)
        # owns the embedding layer and expects token IDs; every other node
        # expects float hidden states.  Two failure modes are handled here:
        #   1. Older coordinators serialized the entry hop's token IDs into
        #      the `hidden_states` proto field.  Feeding those integer IDs
        #      straight into layer 0 crashed with
        #      "The size of tensor a (576) must match the size of tensor b
        #      (4) at non-singleton dimension 1" (RMSNorm weight (hidden,)
        #      vs IDs (1, seq_len)).  On a node with an embedding layer we
        #      recover by treating integer input as token IDs.
        #   2. Token IDs arriving at a node without an embedding layer can
        #      never be processed; fail with a clear message instead of an
        #      obscure tensor-shape error.
        has_embedding = getattr(self.partitioner, "embed_tokens", None) is not None
        if input_ids is not None and hidden_states is not None:
            logger.warning(
                f"[{self.node_id}] ForwardPass carried both input_ids and "
                f"hidden_states — using input_ids and ignoring hidden_states"
            )
            hidden_states = None
        if input_ids is None and hidden_states is not None \
                and not hidden_states.is_floating_point():
            if has_embedding:
                logger.warning(
                    f"[{self.node_id}] ForwardPass sent integer tensor via "
                    f"hidden_states (legacy protocol) — treating it as input_ids"
                )
                input_ids = hidden_states.to(torch.long)
                hidden_states = None
            else:
                raise RuntimeError(
                    f"[{self.node_id}] ForwardPass sent token IDs to a node "
                    f"without an embedding layer (layers {self.start_layer}-"
                    f"{self.end_layer}), but received a "
                    f"{hidden_states.dtype} tensor. The pipeline entry node "
                    f"must embed; send float hidden states to this node."
                )

        if input_ids is not None:
            if not has_embedding:
                raise RuntimeError(
                    f"[{self.node_id}] ForwardPass sent input_ids to a node "
                    f"without an embedding layer (layers {self.start_layer}-"
                    f"{self.end_layer}). The pipeline entry node "
                    f"(layers starting at 0) must run the embedding."
                )
            if input_ids.dim() == 1:
                input_ids = input_ids.unsqueeze(0)
            position_offset = 0
            if past_key_values and len(past_key_values) > 0:
                position_offset = past_key_values[0][0].shape[-2]
            hidden_states = self.partitioner.embed_input(input_ids, position_offset=position_offset)
        elif hidden_states is None:
            raise RuntimeError(
                f"[{self.node_id}] ForwardPass carried neither input_ids nor "
                f"hidden_states — nothing to forward."
            )

        result = self.partitioner.forward(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
        )

        if result is None:
            raise RuntimeError(
                "Model forward pass returned None — model may not be properly loaded"
            )

        output, new_kv = result

        if self.is_last:
            output = self.partitioner.get_logits(output)

        return output, new_kv

    def start(self, use_tls: bool = False, cert_file: str | None = None,
              key_file: str | None = None, ca_cert: str | None = None,
              cluster_key: str | None = None,
              model_cache_dir: str | None = None,
              max_workers: int = 16,
              weight_source: str | None = None,
              require_client_auth: bool = False) -> None:
        """Start the worker node gRPC server.

        Loads model layers, then starts a gRPC server that serves
        ForwardPass, HealthCheck, and Profile RPCs to the coordinator.

        Args:
            use_tls: Enable TLS for gRPC.
            cert_file: TLS certificate path.
            key_file: TLS key path.
            ca_cert: CA for coordinator HTTPS and optional mTLS verification.
            cluster_key: Optional shared secret for node authentication.
            model_cache_dir: Optional shared model cache directory.
            max_workers: Max gRPC server thread pool workers.
            weight_source: ``host:port`` of a peer to pull weights from.
        """

        self.cluster_key = cluster_key  # store for load_model() P2P weight transfer
        self.use_tls = (use_tls if use_tls is not None else
                        os.environ.get("DISTLLM_TLS_ENABLED", "").strip().lower() not in
                        ("0", "false", "no", "off"))
        self._coordinator_ca_cert = ca_cert
        self._server_tls_options = dict(
            use_tls=self.use_tls, cert_file=cert_file, key_file=key_file,
            ca_cert=ca_cert, require_client_auth=require_client_auth,
        )
        self._coordinator_api_origin()  # Reject invalid origins before loading weights.
        self.load_model(model_cache_dir=model_cache_dir, weight_source=weight_source)
        self._ready = True  # Model loaded successfully — safe to accept work
        self._server = NodeServer(self, port=self.port, cluster_key=cluster_key,
                                  max_workers=max_workers, host=self.host)
        self._server.start(
            use_tls=use_tls,
            cert_file=cert_file,
            key_file=key_file,
            ca_cert=ca_cert,
            require_client_auth=require_client_auth,
        )
        logger.info(f"[{self.node_id}] Worker node serving on port {self.port}")
        logger.info(f"[{self.node_id}] Layers {self.start_layer}-{self.end_layer} of {self.total_layers}")

        # ARCHITECTURE: Register with coordinator AFTER model loading and server start.
        # This prevents the registration race where a coordinator would try to route
        # requests to this worker before it's ready to serve.
        self._register_with_coordinator(cluster_key)
        self._notify_coordinator_ready(cluster_key)

        self._server.wait()

    def _coordinator_auth_headers(self, cluster_key: str | None = None) -> dict[str, str]:
        """Authorization headers for the coordinator's HTTP admin API.

        Registration and the ready notification used to send
        ``Bearer <cluster_key>`` (a gRPC cluster secret the API key store
        does not accept) or nothing at all when no env var was set — so a
        worker joining a default deployment (key only in the coordinator's
        ``.distllm/api_key`` file) always 401'd and its ready signal never
        landed. Resolve through the one shared precedence the CLI uses
        (``API_KEY`` > ``DISTLLM_API_KEY`` > key file); the cluster key is
        only a last-resort fallback for deployments that deliberately reuse
        one secret for both.
        """
        from distllm.core.api_key_store import resolve_api_key

        api_key = resolve_api_key() or cluster_key
        if api_key:
            return {"Authorization": f"Bearer {api_key}"}
        return {}

    def _coordinator_api_origin(self) -> str:
        from urllib.parse import urlsplit

        origin = self.coordinator_api_url or os.environ.get("DISTLLM_COORDINATOR_API_URL")
        if origin is None:
            scheme = "https" if getattr(self, "use_tls", False) else "http"
            host = self.coordinator_host
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            origin = f"{scheme}://{host}:{int(os.environ.get('DISTLLM_API_PORT', 8000))}"
        parsed = urlsplit(origin)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname
                or parsed.username is not None or parsed.password is not None
                or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
            raise ValueError("Coordinator API URL must be an HTTP(S) origin without credentials or a path")
        parsed.port  # Validate the port before any credential-bearing request.
        return origin.rstrip("/")

    def _coordinator_request_options(self) -> dict:
        if self._coordinator_ca_cert:
            import ssl

            return {"verify": ssl.create_default_context(cafile=self._coordinator_ca_cert)}
        return {}

    def _register_with_coordinator(self, cluster_key: str | None = None) -> None:
        """Register this worker with the coordinator's HTTP API.

        Sends a POST request to the coordinator with node details
        so the coordinator knows about this worker.
        """

        url = f"{self._coordinator_api_origin()}/admin/v1/nodes/register"
        payload = {
            "node_id": self.node_id,
            "host": self._get_host_ip(),
            "port": self.port,
            "start_layer": self.start_layer,
            "end_layer": self.end_layer,
            "total_layers": self.total_layers,
            "device": self.device,
            "gpu_name": self._get_gpu_name(),
            "ready": self._ready,  # Reflects actual model-load state, not a hardcoded assumption
        }
        headers = {"Content-Type": "application/json"}
        headers.update(self._coordinator_auth_headers(cluster_key))

        try:
            import httpx
            resp = httpx.post(url, json=payload, headers=headers, timeout=10.0,
                              **self._coordinator_request_options())
            if resp.status_code == 200:
                logger.info(f"[{self.node_id}] Registered with coordinator at {url}")
            else:
                logger.warning(f"[{self.node_id}] Registration returned {resp.status_code}: {resp.text}")
        except Exception as e:
            logger.warning(f"[{self.node_id}] Could not register with coordinator: {e}")
            logger.info("Worker will run standalone. Use 'distllm cluster list-nodes' to check.")

    def _notify_coordinator_ready(self, cluster_key: str | None = None) -> None:
        """Send a ready status update to the coordinator after model loading.

        This is a second signal — after the initial registration — that
        explicitly tells the coordinator the worker has finished loading
        its model layers and is safe to receive inference requests.
        """

        url = f"{self._coordinator_api_origin()}/admin/v1/nodes/{self.node_id}/ready"
        payload = {"ready": True}
        headers = {"Content-Type": "application/json"}
        headers.update(self._coordinator_auth_headers(cluster_key))

        try:
            import httpx
            resp = httpx.post(url, json=payload, headers=headers, timeout=10.0,
                              **self._coordinator_request_options())
            if resp.status_code == 200:
                logger.info(f"[{self.node_id}] Notified coordinator: worker is ready")
            else:
                logger.warning(
                    f"[{self.node_id}] Ready notification returned "
                    f"{resp.status_code}: {resp.text}"
                )
        except Exception as e:
            logger.warning(f"[{self.node_id}] Could not send ready notification: {e}")

    def _get_host_ip(self) -> str:
        """Return the address the coordinator should dial to reach this worker.

        ``gethostbyname(gethostname())`` is wrong on any host whose hostname
        maps to loopback — WSL Ubuntu resolves it to ``127.0.1.1``, so an
        Ubuntu worker registered itself under an address the Windows
        coordinator can never reach and was judged unhealthy forever even
        while serving. The reliable answer is the local address the OS picks
        for a route to the coordinator: open a UDP socket toward it and read
        the bound address. Fall back to the hostname resolution, then the
        coordinator host.
        """
        import socket
        # Recognizing a wildcard value here does not bind a listening socket.
        if self.host not in ("0.0.0.0", "::", ""):  # nosec B104
            return self.host

        def _is_bad(ip: str) -> bool:
            # Loopback and link-local (169.254.x APIPA) addresses are not
            # dialable from another host: advertising one makes the
            # coordinator probe a dead address (a Windows laptop fell back to
            # its 169.254 link-local address and the worker read unhealthy
            # even though it served on 127.0.0.1).
            return (not ip) or ip.startswith("127.") or ip.startswith("169.254.")

        # When the coordinator is on this same machine (localhost/loopback),
        # the worker should advertise loopback — that IS reachable to it — and
        # must not leak a link-local address the route probe may pick.
        coord_host = (self.coordinator_host or "").strip().lower()
        if coord_host in ("localhost", "127.0.0.1", "::1", ""):
            return "127.0.0.1"

        # UDP connect() sends nothing; it only asks the routing table which
        # source address would reach the coordinator.
        try:
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                probe.connect((self.coordinator_host, 9))
                ip = probe.getsockname()[0]
                if not _is_bad(ip):
                    return ip
            finally:
                probe.close()
        except OSError:
            pass

        try:
            ip = socket.gethostbyname(socket.gethostname())
            if not _is_bad(ip):
                return ip
        except OSError:
            pass
        return self.coordinator_host

    def _apply_vram_cap(self, target_device: str) -> None:
        """Cap this process's share of GPU memory before loading weights.

        Several workers can share one physical GPU (a Windows worker and a
        WSL Ubuntu worker on a single laptop card). Without a cap each
        allocator believes the whole card is free and the second worker OOMs.
        ``torch.cuda.set_per_process_memory_fraction`` makes this process's
        allocator refuse allocations past the budget, so workers coexist.

        Budget comes from ``--vram-gb`` (``self.vram_gb``) or the
        ``DISTLLM_VRAM_GB`` env var, expressed as a fraction of total GPU
        memory. A ``none``/``0``/absent value leaves the default (unlimited)
        behaviour untouched.
        """
        if not str(target_device).startswith("cuda"):
            return
        raw = getattr(self, "vram_gb", None)
        if raw is None:
            raw = os.environ.get("DISTLLM_VRAM_GB")
        if raw in (None, "", "none", "None"):
            return
        try:
            budget_gb = float(raw)
        except (TypeError, ValueError):
            logger.warning(f"[{self.node_id}] Ignoring invalid VRAM cap {raw!r}")
            return
        if budget_gb <= 0:
            return
        try:
            import torch
            if not torch.cuda.is_available():
                return
            total = torch.cuda.get_device_properties(0).total_memory
            fraction = min(1.0, budget_gb * (1024 ** 3) / total)
            torch.cuda.set_per_process_memory_fraction(fraction, 0)
            logger.info(
                f"[{self.node_id}] VRAM cap: {budget_gb:.1f} GB "
                f"({fraction:.0%} of {total / 1024**3:.1f} GB)"
            )
        except Exception as e:
            logger.warning(f"[{self.node_id}] Could not set VRAM cap: {e}")

    def _get_gpu_name(self) -> str:
        """Get GPU name for registration."""

        try:
            import torch
            if torch.cuda.is_available():
                return torch.cuda.get_device_name(0)
        except Exception:
            # CQ-08: best-effort: failure is non-fatal (optional capability / telemetry / cleanup).
            pass
        return "cpu"

    def stop(self) -> None:
        """Stop the worker node gRPC server."""

        if hasattr(self, '_server') and self._server:
            self._server.stop()
        logger.info(f"[{self.node_id}] Stopped")

def main():
    from distllm.config.resolver import ConfigResolver

    parser = argparse.ArgumentParser(description="DistLLM Worker Node")
    ConfigResolver._register_args(parser, ConfigResolver.COMMON_ARGS + ConfigResolver.WORKER_ARGS)
    args = parser.parse_args()

    # Discover config file for shared settings (model name, TLS, cluster key)
    config_path = ConfigResolver._resolve_config_path("worker", args)
    settings = DistLLMSettings.from_yaml(config_path=config_path) if config_path else None

    # Merge settings with CLI args (CLI wins)
    model_name = args.model
    dtype = args.dtype
    tls_cert = args.tls_cert
    tls_key = args.tls_key
    tls_ca = args.tls_ca
    cluster_key = args.cluster_key
    model_cache_dir = args.model_cache_dir
    insecure = args.insecure
    # Tri-state TLS intent (the contract of NodeServer.start): --insecure
    # forces off, config tls.enabled forces on, otherwise None lets the
    # server consult DISTLLM_TLS_ENABLED at start time (default: off).
    # The old `use_tls = not insecure` made TLS ON for every worker whose
    # operator had not passed --insecure; the O-04 fail-closed check then
    # refused to start for lack of certs, so NO worker could ever join a
    # cluster from a stock config.
    tls_requested: bool | None = None
    if insecure:
        tls_requested = False
    elif args.tls_cert and args.tls_key:
        # Cert material on the command line is explicit intent.
        tls_requested = True

    if settings is not None:
        if not args.model:
            model_name = settings.model.name
        if not args.dtype:
            dtype = settings.model.dtype
        if settings.tls.enabled:
            tls_requested = True
            if not args.tls_cert and settings.tls.cert_file:
                tls_cert = str(settings.tls.cert_file)
            if not args.tls_key and settings.tls.key_file:
                tls_key = str(settings.tls.key_file)
            if not args.tls_ca and settings.tls.ca_cert_file:
                tls_ca = str(settings.tls.ca_cert_file)
        if not args.cluster_key:
            # NetworkSettings has no cluster_key field, so this attribute
            # access raised AttributeError on every startup that loaded a
            # config.yaml — the worker died before registering and `cluster
            # join` then waited out its 60s poll and misreported success.
            # Read it defensively and fall back to the env var the rest of
            # the stack uses.
            cluster_key = getattr(settings.network, "cluster_key", None)
        if not args.model_cache_dir:
            model_cache_dir = settings.model_hub.cache_dir or None

    # The env-var fallback must also run when NO config file was found (e.g.
    # a container started with env only). Previously it lived inside the
    # `settings is not None` block, so DISTLLM_CLUSTER_KEY was ignored and
    # the worker's gRPC servicer fail-closed rejected every RPC — the
    # coordinator's health probes then evicted both workers and every
    # generate() raised "No nodes registered in the pipeline".
    if not cluster_key:
        cluster_key = (
            os.environ.get("DISTLLM_CLUSTER_KEY")
            or os.environ.get("CLUSTER_KEY")
            or None
        )

    if model_cache_dir:
        from distllm.dist.model_store import ModelStore
        store = ModelStore(cache_dir=model_cache_dir)
        logger.info(f"Model cache: {model_cache_dir}")

    if args.validate_config:
        DistLLMSettings.validate_startup()
        print("Config validation passed")
        return

    if args.debug:
        set_debug_mode(True)
        logger.info("Debug mode enabled: tensor shape logging active")

    if args.quantization_method != "none":
        quant_config = QuantizationConfig(method=args.quantization_method)
    else:
        quant_config = None

    if args.compression_method != "none":
        comp_config = _SimpleCompressionConfig(
            method=args.compression_method,
            enabled=True,
            target_bits=8,
            pruning_ratio=args.pruning_ratio,
            distillation_teacher=args.distillation_teacher,
            calibration_samples=128,
            pruning_targets=["q_proj", "v_proj"],
        )
    else:
        comp_config = None

    privacy_config = PrivacySplitConfig(
        enabled=args.privacy_split,
        prefix_layers=args.privacy_prefix_layers,
        suffix_layers=args.privacy_suffix_layers,
    )

    node = WorkerNode(
        node_id=args.node_id,
        model_name=model_name,
        start_layer=args.start_layer,
        end_layer=args.end_layer,
        total_layers=args.total_layers,
        port=args.port,
        coordinator_host=args.coordinator_host,
        coordinator_port=args.coordinator_port,
        device=args.device,
        dtype=dtype,
        quantization_config=quant_config,
        expert_ids=args.expert_ids or None,
        compression_config=comp_config,
        privacy_config=privacy_config,
        vram_gb=getattr(args, "vram_gb", None),
        host=args.host,
        coordinator_api_url=args.coordinator_api_url,
    )

    if insecure:
        logger.warning(
            "TLS DISABLED via --insecure flag. "
            "gRPC communication will be unencrypted. "
            "Only use this in isolated development environments."
        )

    try:
        node.start(
            use_tls=tls_requested,
            cert_file=tls_cert,
            key_file=tls_key,
            ca_cert=tls_ca,
            cluster_key=cluster_key,
            model_cache_dir=model_cache_dir,
            max_workers=args.max_workers,
            weight_source=args.weight_source,
            require_client_auth=bool(settings and settings.tls.require_client_cert),
        )
    except OverflowError as e:
        logger.error(f"OverflowError: {e}")
        logger.error("This is likely a gRPC configuration issue. Reinstall the latest distllm wheel.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Worker failed to start: {e}")
        logger.debug("Exception details", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
