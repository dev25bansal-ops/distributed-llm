"""vLLM backend adapter for per-node distributed inference.

Replaces the legacy per-node forward_fn with vLLM's production-quality
inference engine. Provides PagedAttention, continuous batching,
FlashAttention, AWQ/GPTQ quantization, and CUDA graphs for free.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any

from distllm._optional_deps import optional_import

torch = optional_import("torch")
from loguru import logger

from distllm.backends.model_validation import validate_model_name as _shared_validate_model_name
from distllm.backends.protocol import BackendAdapter, BackendState
from distllm.errors import ModelLoadError, NodeUnreachableError, OOMError


def _is_oom(exc: Exception) -> bool:
    """True for CUDA/MPS/XPU out-of-memory signals (torch raises these)."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    for attr in ("mps", "xpu"):
        mod = getattr(torch, attr, None)
        err = getattr(mod, "OutOfMemoryError", None) if mod is not None else None
        if err is not None and isinstance(exc, err):
            return True
    return "out of memory" in str(exc).lower() or "oom" in type(exc).__name__.lower()


def _raise_load_or_oom(model_name: str, exc: Exception, *, kind: str) -> None:
    if _is_oom(exc):
        raise OOMError(model_name, detail=str(exc)) from exc
    if kind == "load":
        raise ModelLoadError(model_name, str(exc)) from exc
    raise RuntimeError(str(exc)) from exc


def _validate_model_name(model_name: str) -> None:
    """Backward-compatible wrapper around the shared validator (B-01 sec).

    vLLM loads from the HuggingFace hub, so the strict ``org/name`` form is
    retained here (backward-compatible with the historical inline check)
    even though the shared validator accepts bare local names by default.
    """
    _shared_validate_model_name(model_name)
    if isinstance(model_name, str) and "/" not in model_name:
        raise ValueError(
            f"Model name {model_name!r} does not match expected 'org/name' "
            f"format — rejected"
        )


class VLLMNodeAdapter(BackendAdapter):
    """Wraps vLLM to serve as a per-node inference engine.

    Maps between vLLM's generation API and the distributed pipeline's
    forward() contract. Supports both full-model (single-node) and
    per-layer-subset (multi-node pipeline) usage.

    Args:
        model_name: HuggingFace model name or path.
        vllm_config: Keyword arguments forwarded to vLLM.LLM().
            Typical keys: tensor_parallel_size, max_num_seqs,
            gpu_memory_utilization, dtype, quantization, etc.
        layer_start: First layer index (inclusive) for pipeline parallelism.
        layer_end: Last layer index (exclusive) for pipeline parallelism.
            When None, all layers are used (single-node mode).
        trust_remote_code: Whether to trust HuggingFace remote code.
    """

    def __init__(
        self,
        model_name: str = "default/model",
        vllm_config: dict | None = None,
        layer_start: int | None = None,
        layer_end: int | None = None,
        trust_remote_code: bool | None = None,
    ):
        # SECURITY: Validate model name before any loading attempt.
        # See _validate_model_name for the full check.
        if model_name:
            _validate_model_name(model_name)
        self.model_name = model_name
        self.layer_start = layer_start
        self.layer_end = layer_end
        self._trust_remote_code = bool(trust_remote_code) if trust_remote_code is not None else False

        self._config = dict(vllm_config or {})
        self._config.setdefault("trust_remote_code", self._trust_remote_code)

        self._llm = None
        self._tokenizer = None
        self._is_pipeline_mode = layer_start is not None or layer_end is not None
        self._model = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.state = BackendState.UNINITIALIZED

    def load_model(self):
        """Initialize the vLLM engine. Must be called before any forward pass.

        Raises ``ModelLoadError`` when the ``vllm`` package is not installed
        or when the engine fails to initialise (``OOMError`` on OOM signals).
        """
        self.state = BackendState.LOADING

        logger.info(
            f"[VLLM] Loading model {self.model_name} "
            f"{f'(layers {self.layer_start}-{self.layer_end})' if self._is_pipeline_mode else '(full model)'}"
        )

        # Import inside the load path: a missing optional SDK is a load
        # failure like any other and must surface as the documented
        # ModelLoadError, not as a bare ModuleNotFoundError escaping the
        # adapter contract.
        try:
            from vllm import LLM
        except ImportError as e:
            self._llm = None
            self._tokenizer = None
            self.state = BackendState.ERROR
            logger.error(f"[VLLM] vllm package not installed: {e}")
            raise ModelLoadError(
                self.model_name,
                "vllm package is not installed — install the vllm extra "
                f"(pip install 'distllm[vllm]') to use the vLLM backend: {e}",
            ) from e

        try:
            self._llm = LLM(model=self.model_name, **self._config)
            self._tokenizer = self._llm.get_tokenizer()
        except Exception as e:
            self._llm = None
            self._tokenizer = None
            self.state = BackendState.ERROR
            logger.error(f"[VLLM] Failed to load model {self.model_name}: {e}")
            _raise_load_or_oom(self.model_name, e, kind="load")

        self.state = BackendState.READY
        logger.info(f"[VLLM] Model loaded: {self.model_name}")

    def forward(
        self,
        hidden_states: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass compatible with NodeService.forward_fn contract.

        For single-node mode (full model), uses vLLM's generation loop.
        For pipeline mode, uses raw model forward with KV cache.
        """
        # getattr default: adapters built via object.__new__ in tests (and
        # any partially-initialized instance) have no state attr — treat as
        # READY only when the engine handle below proves it. The engine
        # check inside _forward_with_input_ids is the real guard.
        if getattr(self, "state", None) is not None and self.state is not BackendState.READY:
            raise RuntimeError(
                "Cannot forward: model not loaded (state "
                f"{self.state.value}). Call load_model() first."
            )
        if input_ids is not None:
            return self._forward_with_input_ids(input_ids)
        if hidden_states is not None:
            return self._forward_hidden_states(hidden_states, attention_mask, position_ids, past_key_values)
        raise ValueError("Either input_ids or hidden_states must be provided")

    @staticmethod
    def _extract_inner_model(llm):
        """Extract the inner PyTorch model from a vLLM LLM instance.

        Tries multiple API paths to support different vLLM versions.
        Falls back to the internal path if public APIs are unavailable.
        """
        # vLLM 0.7+ public API: llm.llm_engine.model_executor.driver_worker.model_runner.model
        # vLLM 0.6 and earlier: different internal paths
        paths = [
            # vLLM 0.7+ (current)
            lambda m: m.llm_engine.model_executor.driver_worker.model_runner.model,
            # vLLM 0.6.x
            lambda m: m.llm_engine.model_executor.driver_worker.model_runner.model_runner.model,
            # vLLM 0.5.x
            lambda m: m.llm_engine.executor.driver_worker.model_runner.model,
            # Fallback: try to find the model via public attributes
            lambda m: getattr(m.llm_engine, 'model', None) or m.llm_engine.model_executor.driver_worker.model_runner.model,
        ]
        for i, path_fn in enumerate(paths):
            try:
                model = path_fn(llm)
                if model is not None:
                    return model
            except (AttributeError, TypeError):
                continue
        raise RuntimeError(
            "Failed to extract inner model from vLLM. "
            "The vLLM version may be incompatible. "
            "Supported versions: vLLM 0.5.x - 0.7.x. "
            f"Installed version: {getattr(llm, '__version__', 'unknown')}"
        )

    def _decode_prompt(self, input_ids: torch.Tensor) -> str:
        """token ids -> text. decode() owns the lossy round-trip: detokenize
        drop bytes not in the model vocab and normalize whitespace, so ids
        that do not survive tokenize(decode(ids)) (special tokens, chat
        template markers, non-UTF8 bytes) silently become a DIFFERENT prompt
        for the engine. That is exactly the re-encode loss PERF-BE-2 calls
        out, and it is also why this adapter has no native logit path:
        vLLM's public LLM.generate() API is text-in/text-out; the
        token-level Request/prompt_logprobs surface lives behind
        llm_engine internals that vary across vLLM 0.5-0.13 (see
        _extract_inner_model). vLLM V1 (0.9+) has no in-process engine
        handle at all — the model runs in a separate EngineCore process —
        so there is no stable inner-model object either. Two honest
        contracts follow:

        * single-node ``forward(input_ids)`` must go through the public
          text API (generate), and must say so via PERF_BE2_NATIVE_FORWARD
          = False (no honest native logit/KV forward exists here);
        * pipeline ``forward(hidden_states)`` reaches the inner model only
          when one exists (V0 in-process worker); otherwise it raises
          instead of falling back to a decode->generate->re-encode round
          trip that discards logits and KV.
        """
        if self._tokenizer is not None:
            return self._tokenizer.decode(
                input_ids[0].tolist(), skip_special_tokens=True
            )
        return ""

    # PERF-BE-2: vLLM has no supported native token->logit forward (public
    # API is text-in/text-out; V1 runs the model out-of-process). This
    # adapter therefore does NOT pretend _forward_with_input_ids is a native
    # forward: it is a text-API generate of exactly one token that returns
    # the sampled next-token id — logits/KV are unavailable and [] is the
    # honest carry-over. Callers needing real logits use pipeline
    # _forward_hidden_states (inner model, V0) or the PyTorch backend.
    PERF_BE2_NATIVE_FORWARD = False

    def _forward_with_input_ids(
        self, input_ids: torch.Tensor
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Single-node forward via the public text API (see note above).

        Returns (next_token_id, []): never fabricated logits.
        """
        if self._llm is None:
            raise ModelLoadError("vllm", "vLLM not loaded. Call load_model() first.")

        if self._is_pipeline_mode:
            raise NotImplementedError(
                "vLLM pipeline mode does not support input_ids-based forward. "
                "Use hidden_states and past_key_values for pipeline stages."
            )

        prompt = self._decode_prompt(input_ids)

        from vllm import SamplingParams
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            skip_special_tokens=True,
        )

        try:
            outputs = self._llm.generate([prompt], sampling_params)
            result = outputs[0]
            token_ids = result.outputs[0].token_ids
            next_token = torch.tensor([[token_ids[0]]]) if token_ids else torch.tensor([[0]])
        except Exception as e:
            if _is_oom(e):
                raise OOMError(self.model_name, detail=str(e)) from e
            raise RuntimeError(f"vLLM forward failed for input_ids: {e}") from e

        return next_token, []

    def _forward_hidden_states(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Pipeline mode: run assigned layers on hidden states."""
        if self._model is None:
            if self._llm is not None:
                self._model = self._extract_inner_model(self._llm)
            else:
                raise ModelLoadError("vllm", "vLLM not loaded. Call load_model() first.")

        with torch.no_grad():
            try:
                output = self._model(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            except Exception as e:
                if _is_oom(e):
                    raise OOMError(self.model_name, detail=str(e)) from e
                raise
        if isinstance(output, tuple):
            logits, new_kv = output
        else:
            logits = output.logits if hasattr(output, "logits") else output[0]
            new_kv = output.past_key_values if hasattr(output, "past_key_values") else []

        return logits, new_kv

    def generate(
        self,
        prompt: str | list[str],
        max_tokens: int | Any = 256,
        temperature: float = 0.7,
        sampling_params: Any | None = None,
        **kwargs: Any,
    ) -> str | list[Any]:
        """Generate text — supports the protocol single-prompt shape and the legacy batch shape.

        Protocol shape (protocol.py:144-157)::

            generate(prompt: str, max_tokens: int = 256, temperature: float = 0.7) -> str

        A single ``str`` prompt builds a ``SamplingParams(temperature=...,
        max_tokens=...)`` internally and returns the generated text.

        Legacy batch shape (kept for existing callers)::

            generate(prompts: list[str], sampling_params=None) -> list[RequestOutput]

        The second positional argument keeps the historical ``sampling_params``
        meaning: a non-int value there (e.g. a ``SamplingParams`` instance) is
        treated as ``sampling_params``, not as ``max_tokens``.

        Args:
            prompt: A single prompt string (protocol shape), or a list of
                prompts (batch shape).
            max_tokens: Protocol shape: max tokens to generate.
            temperature: Protocol shape: sampling temperature.
            sampling_params: vLLM SamplingParams object (batch shape or override).
            **kwargs: Forwarded to ``SamplingParams`` when built internally.

        Returns:
            ``str`` for a single-prompt call; a list of vLLM RequestOutput
            objects for a list-of-prompts call.
        """
        if self._llm is None:
            raise ModelLoadError("vllm", "vLLM not loaded. Call load_model() first.")

        # Historical positional form: generate(prompts, sampling_params).
        if max_tokens is not None and not isinstance(max_tokens, int):
            if sampling_params is not None:
                raise TypeError(
                    "generate() got sampling_params twice: the second positional "
                    "argument is not an int (looks like a SamplingParams object) "
                    "and sampling_params= was also given"
                )
            sampling_params = max_tokens
            max_tokens = 256
        if max_tokens is None:
            max_tokens = 256

        from vllm import SamplingParams
        if sampling_params is None:
            sampling_params = SamplingParams(
                temperature=temperature, max_tokens=max_tokens, **kwargs
            )

        single = isinstance(prompt, str)
        prompts = [prompt] if single else list(prompt)
        outputs = self._llm.generate(prompts, sampling_params)
        if single:
            return outputs[0].outputs[0].text
        return outputs

    async def async_generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """Single-shot generation using asyncio.to_thread() for vLLM."""
        from vllm import SamplingParams

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_new_tokens,
        )

        outputs = await asyncio.to_thread(
            self._llm.generate, [prompt], sampling_params
        )
        return outputs[0].outputs[0].text

    def get_tokenizer(self):
        return self._tokenizer or (self._llm.get_tokenizer() if self._llm else None)

    def shutdown(self):
        """Release vLLM resources."""
        if self._llm is not None:
            del self._llm
            self._llm = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("[VLLM] Engine shut down")
        if self.state is not BackendState.ERROR:
            self.state = BackendState.SHUTDOWN

    @classmethod
    def display_name(cls) -> str:
        return "vLLM"

    @classmethod
    def is_available(cls) -> bool:
        try:
            import vllm
            return True
        except ImportError:
            return False

    @classmethod
    def priority_for(cls, device_type: str) -> int:
        return 10 if device_type in ("cuda", "rocm") else 0

    # ── Production features ──────────────────────────────────────────

    def generate_stream(
        self,
        prompt: str | list[str],
        max_tokens: int | Any = 256,
        temperature: float = 0.7,
        sampling_params: Any | None = None,
        **kwargs: Any,
    ):
        """Streaming generation using vLLM's stream API.

        Accepts the protocol single-prompt shape
        ``generate_stream(prompt, max_tokens=..., temperature=...)`` as well as
        the legacy ``generate_stream(prompts: list[str], sampling_params)``
        batch shape (a non-int second positional argument is treated as
        ``sampling_params``).

        Args:
            prompt: A single prompt string, or a list of prompts.
            max_tokens: Protocol shape: max tokens to generate.
            temperature: Protocol shape: sampling temperature.
            sampling_params: vLLM SamplingParams object.
            **kwargs: Forwarded to ``SamplingParams`` when built internally.

        Yields:
            vLLM RequestOutput objects as tokens are generated.
        """
        if self._llm is None:
            raise ModelLoadError("vllm", "vLLM not loaded. Call load_model() first.")

        # Historical positional form: generate_stream(prompts, sampling_params).
        if max_tokens is not None and not isinstance(max_tokens, int):
            if sampling_params is not None:
                raise TypeError(
                    "generate_stream() got sampling_params twice: the second "
                    "positional argument is not an int and sampling_params= "
                    "was also given"
                )
            sampling_params = max_tokens
            max_tokens = 256
        if max_tokens is None:
            max_tokens = 256

        from vllm import SamplingParams
        if sampling_params is None:
            sampling_params = SamplingParams(
                temperature=temperature, max_tokens=max_tokens, **kwargs
            )

        prompts = [prompt] if isinstance(prompt, str) else list(prompt)
        for output in self._llm.generate(prompts, sampling_params, stream=True):
            yield output

    def load_lora_adapter(
        self,
        adapter_name: str,
        adapter_path: str,
    ) -> None:
        """Load a LoRA/QLoRA adapter for dynamic adapter switching.

        Enables serving multiple LoRA adapters with a single base model,
        reducing memory usage and enabling per-request adapter selection.

        Args:
            adapter_name: Unique name for the adapter.
            adapter_path: Path to the LoRA adapter weights.
        """
        if self._llm is None:
            raise ModelLoadError("vllm", "vLLM not loaded. Call load_model() first.")

        try:
            from vllm.lora.request import LoRARequest
            self._lora_adapter = LoRARequest(
                adapter_name=adapter_name,
                adapter_int_id=int.from_bytes(
                    hashlib.sha256(adapter_name.encode()).digest()[:4],
                    "little", signed=False,
                ),
                adapter_local_path=adapter_path,
            )
            logger.info(f"[VLLM] LoRA adapter loaded: {adapter_name} from {adapter_path}")
        except Exception as e:
            logger.error(f"[VLLM] Failed to load LoRA adapter {adapter_name}: {e}")
            raise

    def generate_with_lora(
        self,
        prompts: list[str],
        adapter_name: str = "",
        sampling_params: Any | None = None,
    ) -> list[Any]:
        """Generate with a specific LoRA adapter applied.

        Args:
            prompts: List of text prompts.
            adapter_name: Name of the LoRA adapter to use.
            sampling_params: vLLM SamplingParams object.

        Returns:
            List of vLLM RequestOutput objects.
        """
        if self._llm is None:
            raise ModelLoadError("vllm", "vLLM not loaded. Call load_model() first.")

        from vllm import SamplingParams
        if sampling_params is None:
            sampling_params = SamplingParams(temperature=0.7, max_tokens=256)

        lora_request = getattr(self, '_lora_adapter', None)
        if lora_request is None:
            logger.warning("[VLLM] No LoRA adapter loaded, generating without adapter")
            return self._llm.generate(prompts, sampling_params)

        return self._llm.generate(
            prompts, sampling_params, lora_request=lora_request,
        )

    def get_model_info(self) -> dict[str, Any]:
        """Get model metadata and configuration.

        Returns:
            Dict with model name, dtype, device, max seq len, etc.
        """
        info = {
            "backend": "vllm",
            "model_name": self.model_name,
            "is_pipeline_mode": self._is_pipeline_mode,
            "layer_range": f"{self.layer_start}-{self.layer_end}" if self._is_pipeline_mode else "full",
        }

        if self._llm is not None:
            try:
                info["max_num_seqs"] = getattr(self._llm, 'max_num_seqs', None)
                info["dtype"] = str(getattr(self._llm, 'dtype', 'unknown'))
            except Exception:
                # CQ-08: best-effort: failure is non-fatal (optional capability / telemetry / cleanup).
                pass

        if self._tokenizer is not None:
            try:
                info["vocab_size"] = self._tokenizer.vocab_size
                info["model_max_length"] = getattr(self._tokenizer, 'model_max_length', None)
            except Exception:
                # CQ-08: best-effort: failure is non-fatal (optional capability / telemetry / cleanup).
                pass

        return info


# Backward compatibility alias
VLLMBackend = VLLMNodeAdapter

