"""Configuration for the distributed coordinator.

Uses Pydantic BaseModel for validation, consistent with the rest
of the config system in ``distllm.config.settings``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from distllm.config.settings import DistLLMSettings


class CoordinatorConfig(BaseModel):
    """Configuration for the distributed coordinator.

    Use :meth:`from_settings` to create from a :class:`DistLLMSettings`
    instance, which extracts all values from the Pydantic settings model.

    Example::

        config = CoordinatorConfig(model_name="meta-llama/Llama-2-7b")
        config = CoordinatorConfig.from_settings(settings)
    """

    model_name: str = Field(
        default="",
        description="HuggingFace model name or local path.",
    )
    port: int = Field(
        default=50050,
        ge=1,
        le=65535,
        description="gRPC port for the coordinator.",
    )
    dtype: str = Field(
        default="float16",
        description="Model dtype: float16, float32, or bfloat16.",
    )
    trust_remote_code: bool | None = Field(
        default=None,
        description="Trust remote code when loading models from HuggingFace.",
    )
    max_batch_size: int = Field(
        default=4,
        ge=1,
        description="Maximum number of sequences per batch.",
    )
    max_tokens_per_batch: int = Field(
        default=1024,
        ge=1,
        description="Maximum total tokens per batch iteration.",
    )
    max_context_length: int = Field(
        default=4096,
        ge=1,
        description=(
            "Model context window in tokens.  The distributed generation path "
            "clamps prompt + generation to this value."
        ),
    )
    pipeline_timeout: float = Field(
        default=30.0,
        gt=0,
        description="Timeout in seconds for a single pipeline forward pass.",
    )
    cluster_key: str | None = Field(
        default=None,
        description="Shared secret for cluster authentication.",
    )
    pipeline_tls: bool = False
    tls_ca_cert: str | None = None
    model_cache_dir: str | None = Field(
        default=None,
        description="Directory for caching downloaded models.",
    )
    metrics_exporter: Any = Field(
        default=None,
        description="Optional metrics exporter instance.",
    )
    discovery_mode: str | None = Field(
        default=None,
        description="Service discovery mode (e.g. 'mdns').",
    )
    wide_area_config: Any = Field(
        default=None,
        description="WideAreaConfig for WAN inference.",
    )
    redundancy: int = Field(
        default=1,
        ge=1,
        description="Number of redundant copies for fault-tolerant execution.",
    )
    ha_enabled: bool = Field(
        default=False,
        description="Enable HA leader election + state replication across "
                    "multiple coordinators.",
    )
    ha_peer_coordinators: list[tuple[str, str, int]] | None = Field(
        default=None,
        description="HA peers as (coordinator_id, host, port) tuples.",
    )
    ha_replication_peers: list[str] | None = Field(
        default=None,
        description="Peer API base URLs for HA state replication "
                    "(e.g. ['http://10.0.0.2:8000']).",
    )
    ha_heartbeat_interval_s: float = Field(default=2.0, gt=0,
        description="Seconds between coordinator election heartbeats.")
    ha_election_timeout_s: float = Field(default=10.0, gt=0,
        description="Seconds without a heartbeat before a peer is dead.")
    federation_config: Any = Field(
        default=None,
        description="FederationConfig for cross-cluster federation.",
    )
    plugin_system: Any = Field(
        default=None,
        description="PluginSystem instance for hook dispatch.",
    )
    min_reputation: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum reputation score for node participation.",
    )
    prefix_cache_enabled: bool = Field(
        default=False,
        description="Enable prefix caching for common prompt prefixes.",
    )
    prefix_cache_max_entries: int = Field(
        default=256,
        ge=1,
        description="Maximum number of prefix cache entries.",
    )
    prefix_cache_min_prefix_len: int = Field(
        default=4,
        ge=1,
        description="Minimum prefix length to cache.",
    )
    radix_tree_cache_enabled: bool = Field(
        default=False,
        description="Enable radix tree cache for prefix sharing.",
    )
    chunked_prefill_enabled: bool = Field(
        default=False,
        description="Enable chunked prefill for long prompts.",
    )
    chunked_prefill_chunk_size: int = Field(
        default=512,
        ge=1,
        description="Chunk size for chunked prefill.",
    )
    enable_pipeline_overlap: bool = Field(
        default=False,
        description="Enable overlapping communication with compute.",
    )
    preferred_backend: str = Field(
        default="auto",
        description=(
            "Backend selected from ``settings.hardware.preferred_backend``. "
            "``ollama`` routes single-node serving through the generate-only "
            "remote-HTTP adapter (RemoteHttpStrategy) instead of "
            "load_local_model()/pipeline workers. ``auto`` keeps the "
            "in-process / distributed paths."
        ),
    )
    ollama: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Ollama backend settings copied from the ``ollama:`` settings "
            "section (base_url, timeout_s, keep_alive). Empty when unset."
        ),
    )

    @field_validator("dtype")
    @classmethod
    def validate_dtype(cls, v: str) -> str:
        allowed = {"float16", "float32", "bfloat16"}
        if v not in allowed:
            raise ValueError(f"dtype must be one of {allowed}, got '{v}'")
        return v

    model_config = {"arbitrary_types_allowed": True}

    @classmethod
    def from_settings(
        cls, settings: DistLLMSettings, **overrides: Any
    ) -> CoordinatorConfig:
        """Create a CoordinatorConfig from a DistLLMSettings instance.

        Args:
            settings: The application settings.
            **overrides: Additional keyword arguments to override settings values.

        Returns:
            A validated CoordinatorConfig instance.

        Raises:
            TypeError: If an override names no CoordinatorConfig field
                (typo'd overrides used to be silently ignored).
            pydantic.ValidationError: If a value violates a field
                constraint. Overrides are passed through the normal
                constructor, so ``port=99999`` or ``dtype="int4"`` are
                rejected exactly like they are by ``CoordinatorConfig(...)``.
        """
        unknown = sorted(set(overrides) - set(cls.model_fields))
        if unknown:
            raise TypeError(
                f"Unknown CoordinatorConfig override(s): {', '.join(unknown)}. "
                f"Valid fields: {', '.join(sorted(cls.model_fields))}"
            )

        wa = settings.wide_area
        wide_area_config = None
        if wa.enabled:
            from distllm.dist.config import WideAreaConfig

            wide_area_config = WideAreaConfig(
                enabled=wa.enabled,
                p2p_forwarding=wa.p2p_forwarding,
                tokens_before_forward=wa.tokens_before_forward,
                wan_timeout_seconds=wa.wan_timeout_seconds,
                max_retries=wa.max_retries,
                backoff_base_seconds=wa.backoff_base_seconds,
            )

        # Copy EVERY field that has a DistLLMSettings counterpart.  Only
        # copying a subset silently replaced explicitly configured values
        # (e.g. prefix_cache.enabled=True) with CoordinatorConfig defaults
        # (False/256) — no error, no warning.
        values: dict[str, Any] = dict(
            model_name=settings.model.name,
            port=settings.coordinator.port,
            dtype=settings.model.dtype,
            trust_remote_code=settings.model.trust_remote_code or None,
            max_batch_size=settings.batching.max_batch_size,
            max_tokens_per_batch=settings.batching.max_tokens_per_batch,
            pipeline_timeout=settings.network.grpc_timeout,
            model_cache_dir=settings.model_hub.cache_dir,
            wide_area_config=wide_area_config,
        )
        tls = getattr(settings, "tls", None)
        if tls is not None and isinstance(getattr(tls, "enabled", None), bool):
            values["pipeline_tls"] = tls.enabled
            if isinstance(getattr(tls, "ca_cert_file", None), str):
                values["tls_ca_cert"] = tls.ca_cert_file

        # Prefix cache + chunked prefill settings.  Read defensively so
        # duck-typed settings stand-ins without these sections keep their
        # CoordinatorConfig defaults rather than receiving mock values.
        _pc = getattr(settings, "prefix_cache", None)
        if _pc is not None:
            if isinstance(getattr(_pc, "enabled", None), bool):
                values["prefix_cache_enabled"] = _pc.enabled
            if isinstance(getattr(_pc, "max_entries", None), int):
                values["prefix_cache_max_entries"] = _pc.max_entries
            if isinstance(getattr(_pc, "min_prefix_len", None), int):
                values["prefix_cache_min_prefix_len"] = _pc.min_prefix_len
            if isinstance(getattr(_pc, "radix_tree_enabled", None), bool):
                values["radix_tree_cache_enabled"] = _pc.radix_tree_enabled
        _cp = getattr(settings, "chunked_prefill", None)
        if _cp is not None:
            if isinstance(getattr(_cp, "enabled", None), bool):
                values["chunked_prefill_enabled"] = _cp.enabled
            if isinstance(getattr(_cp, "chunk_size", None), int):
                values["chunked_prefill_chunk_size"] = _cp.chunk_size

        # Backend selection (NEW-3).  Defensive reads, as above: a
        # duck-typed settings stub or MagicMock without hardware/ollama
        # sections keeps the defaults ("auto", empty dict) instead of
        # receiving mock values.
        _hw = getattr(settings, "hardware", None)
        if _hw is not None:
            _preferred = getattr(_hw, "preferred_backend", None)
            if isinstance(_preferred, str) and _preferred:
                values["preferred_backend"] = _preferred
        _ol = getattr(settings, "ollama", None)
        if _ol is not None:
            ollama_values: dict[str, Any] = {}
            for _field in ("base_url", "timeout_s", "keep_alive"):
                _val = getattr(_ol, _field, None)
                # bool is an int subclass; exclude it for numeric fields.
                if isinstance(_val, str) or (
                    isinstance(_val, (int, float)) and not isinstance(_val, bool)
                ):
                    ollama_values[_field] = _val
            if ollama_values:
                values["ollama"] = ollama_values

        # Overrides go through the constructor so pydantic validates them —
        # setattr after construction bypassed every Field constraint and
        # custom validator (port le=65535, dtype allow-list, ge=1, ...).
        values.update(overrides)
        return cls(**values)
