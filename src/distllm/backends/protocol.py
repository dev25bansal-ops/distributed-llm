"""Abstract base class and protocol for all inference backend adapters.

Every inference backend (PyTorch, vLLM, llama.cpp, ExLlamaV2, ONNX, etc.)
must implement ``BackendAdapter`` to be usable by the distributed pipeline.

Usage:
    class MyBackend(BackendAdapter):
        name = "mybackend"
        ...
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Any

from distllm._optional_deps import optional_import

torch = optional_import("torch")
class BackendState(Enum):
    """Lifecycle state of a backend adapter.

    Adapters start ``UNINITIALIZED``, move to ``LOADING`` while
    ``load_model()`` runs, then ``READY`` on success or ``ERROR`` on
    failure, and ``SHUTDOWN`` once ``shutdown()`` has run.
    """

    UNINITIALIZED = "uninitialized"
    LOADING = "loading"
    READY = "ready"
    ERROR = "error"
    SHUTDOWN = "shutdown"


@dataclass(frozen=True)
class ForwardInput:
    """Bundle of all parameters for a single forward pass.

    Using this dataclass reduces the parameter count of ``forward()`` and
    makes it easier to store, log, or replay requests.  It is fully
    backward-compatible — the existing ``forward()`` signature still works.
    """

    hidden_states: torch.Tensor | None = None
    attention_mask: torch.Tensor | None = None
    position_ids: torch.Tensor | None = None
    past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    input_ids: torch.Tensor | None = None


class BackendAdapter(ABC):
    """Interface that all inference backends must implement.

    Each backend provides:
      - ``load_model()`` — initialize the engine and load weights
      - ``forward()`` — run a forward pass through assigned layers
      - ``shutdown()`` — release GPU memory and resources

    Plus metadata ``@classmethod`` methods for auto-detection and selection.

    Capability split (B-09/CQ-009): every adapter exposes
    ``supports_forward()`` (a classmethod with a sensible default).  The
    registry's ``select()`` filters candidates by it, so generate-only
    (remote HTTP) backends are never handed to pipeline nodes that call
    ``forward()``:

      - :class:`ForwardCapable` — the default (backward-compatible):
        a local engine that can do a layer-level ``forward()``.
      - :class:`GenerateOnly` — a remote HTTP server (Ollama/TGI/NIM-style)
        whose ``forward()`` raises ``NotImplementedError``; only
        ``generate()`` is real.  Subclasses override ``supports_forward()``
        to return ``False``.
    """

    # ── Lifecycle state ───────────────────────────────────────────────
    # Class-level default so every adapter instance reports the documented
    # initial state (BackendState docstring: "Adapters start UNINITIALIZED")
    # without each subclass having to set it in __init__.  Adapters that
    # track transitions assign ``self.state`` (see vllm/llamacpp, or the
    # load_model()/shutdown() transitions in the others).
    state: BackendState = BackendState.UNINITIALIZED

    # ── Capability ───────────────────────────────────────────────────
    # ``supports_forward`` is deliberately *not* abstract: third-party
    # adapters written before this split must keep working (they do
    # forward passes, so the default ``True`` is right for them).
    @classmethod
    def supports_forward(cls) -> bool:
        """Return whether this backend can serve a layer-level ``forward()``.

        Local engines (PyTorch, vLLM, llama.cpp, ONNX, TensorRT, Triton,
        ExLlama, MLX) return ``True``.  Remote generate-only adapters
        (Ollama, TGI) return ``False`` — their ``forward()`` raises
        ``NotImplementedError`` and they must only be selected for
        single-shot generation, never for pipeline parallelism.

        The registry filters on this in ``select()``; a ``True`` default
        keeps pre-split third-party adapters working.
        """
        return True

    # ── Required instance methods ──────────────────────────────────────

    @abstractmethod
    def load_model(self) -> None:
        """Initialize the inference engine and load model weights.

        Must be called once before any call to ``forward()``.
        """

    # NOTE: ``forward()`` currently takes 5 optional parameters, making it
    # a fat interface (ISP violation).  It is kept as-is for backward
    # compatibility, but new code should consider splitting it into narrower
    # sub-interfaces:
    #
    #   ``EncoderForward`` — pure encoder (hidden_states + mask)
    #   ``DecoderForward`` — decoder (hidden_states + mask + kv-cache)
    #   ``PreFillForward`` — first-token prefill (input_ids + position_ids)
    #
    # Alternatively, callers can bundle parameters via the ``ForwardInput``
    # dataclass defined at module level.
    @abstractmethod
    def forward(
        self,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run a forward pass through the assigned layers.

        Args:
            hidden_states: Activations from the previous pipeline node.
            attention_mask: Causal + padding mask.
            position_ids: Position indices for RoPE.
            past_key_values: KV cache tuples from previous iterations.
            input_ids: Token IDs (first node only).

        Returns:
            Tuple of (output_tensor, new_kv_cache_list).
        """

    @abstractmethod
    def shutdown(self) -> None:
        """Release all resources (GPU memory, threads, files)."""

    # ── Optional instance methods ──────────────────────────────────────

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """Single-shot text generation (useful for single-node mode).

        The default implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement generate()"
        )

    def get_tokenizer(self) -> Any:
        """Return the backend's tokenizer, if available."""
        return None

    # ── Required metadata classmethods ─────────────────────────────────

    @classmethod
    @abstractmethod
    def display_name(cls) -> str:
        """Human-readable backend name (e.g. \"PyTorch / HF Transformers\")."""

    @classmethod
    @abstractmethod
    def is_available(cls) -> bool:
        """Check whether the required dependencies are installed."""

    @classmethod
    @abstractmethod
    def priority_for(cls, device_type: str) -> int:
        """Return a priority score for the given device type.

        Args:
            device_type: ``"cuda"``, ``"cpu"``, ``"mps"``, ``"rocm"``, etc.

        Returns:
            Priority score where:
              - ``0`` = not supported on this device
              - ``1`` = fallback (works but not optimal)
              - ``5`` = good support
              - ``10`` = best-in-class for this device
        """

    # ── Optional health / load methods ──────────────────────────────────

    @classmethod
    def probe_health(cls) -> bool:
        """Class-level health probe: report whether the adapter itself is
        usable without constructing an instance.

        Distinct from ``is_available()`` (which checks the third-party
        runtime): a probe answers "is this adapter class coherent and
        importable" — which it is, by definition, when this method runs.
        Subclasses may override with a real health check.  Fail-closed:
        any error returns ``False``.
        """
        try:
            return True
        except Exception:
            # CQ-08: intentional fail-open: return False on failure; callers treat False as 'not available/enabled'.
            return False

    def health_check(self) -> bool:
        """Return ``True`` if the backend is healthy and ready to serve.

        Override in subclasses to perform actual health probes (e.g. ping
        the inference server, verify GPU memory).  The default
        implementation always returns ``True``.
        """
        return True

    def current_load(self) -> float:
        """Return the current load factor in ``[0.0, 1.0]``.

        ``0.0`` means idle, ``1.0`` means fully saturated.  Used by
        health-aware selection to prefer less-loaded backends.  The
        default implementation always returns ``0.0``.
        """
        return 0.0

    # ── Optional metadata classmethods ─────────────────────────────────

    @classmethod
    def description(cls) -> str:
        return cls.__doc__.strip().split("\n")[0] if cls.__doc__ else ""

    @classmethod
    def version(cls) -> str:
        return "1.0.0"


class ForwardCapable(BackendAdapter):
    """Marker for local engines that serve layer-level ``forward()``.

    This is the default capability of :class:`BackendAdapter`; the mixin
    exists so intent is explicit at the class definition and so
    ``isinstance``/subclass checks are self-documenting.  It changes no
    behaviour — ``supports_forward()`` already returns ``True``.
    """


class GenerateOnly(BackendAdapter):
    """Marker for remote generate-only backends (Ollama/TGI/NIM-style).

    Subclasses inherit ``supports_forward() == False`` and must only be
    selected for single-shot ``generate()`` calls.  The registry filters
    them out of ``forward()``-oriented selection (``select()`` default).
    Their concrete ``forward()`` raises ``NotImplementedError``.
    """

    # ── Generate-only ────────────────────────────────────────────────
    # Remote HTTP adapters cannot run a layer-level forward pass: the
    # server owns its weights and only exposes token generation.
    @classmethod
    def supports_forward(cls) -> bool:
        return False

    # ``forward()`` is abstract on the base class; give generate-only
    # adapters a concrete, loudly-failing implementation so the class
    # stays instantiable without every subclass repeating the raise.
    def forward(
        self,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        raise NotImplementedError(
            f"{type(self).__name__} is generate-only and does not support "
            "layer-level forward()"
        )


class InferenceBackend(BackendAdapter):
    """Backward compatibility alias for BackendAdapter."""

    def load(self, *args: Any, **kwargs: Any) -> None:
        """Alias for load_model()."""
        return self.load_model(*args, **kwargs)

    def unload(self) -> None:
        """Alias for shutdown()."""
        return self.shutdown()

    @classmethod
    def health_check(cls) -> bool:
        """Alias for is_available()."""
        return cls.is_available()

