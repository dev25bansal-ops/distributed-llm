"""TGI BackendAdapter — connects DistLLM to HuggingFace TGI servers.

HuggingFace `Text Generation Inference` (TGI) exposes an HTTP API for
token generation. This adapter talks to a running TGI server over
``httpx``. It is *registered* unconditionally and reports
``is_available() == True`` whenever its HTTP client stack (``httpx``) is
installed; server reachability is ``load_model()``'s job.
"""
from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from distllm.backends.protocol import BackendState, GenerateOnly

# httpx is imported lazily inside the methods that make HTTP calls so that
# ``import distllm.backends`` does not touch it.


@dataclass
class TGIBackendConfig:
    base_url: str = "http://localhost:8080"
    api_key: str = ""
    timeout_s: float = 60.0
    max_concurrent_requests: int = 64


class TGIBackendAdapter(GenerateOnly):
    """Wraps a HuggingFace Text Generation Inference (TGI) server.

    Generate-only: ``forward()`` raises ``NotImplementedError`` (inherited
    from :class:`GenerateOnly`); ``supports_forward()`` is ``False`` so the
    registry never selects this adapter for pipeline ``forward()`` calls.
    """

    def __init__(self, config: TGIBackendConfig | None = None):
        self.config = config or TGIBackendConfig()
        self._headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            self._headers["Authorization"] = f"Bearer {self.config.api_key}"

    # ── Required metadata classmethods ───────────────────────────────

    @classmethod
    def display_name(cls) -> str:
        return "TGI"

    @classmethod
    def version(cls) -> str:
        return "0.1.0"

    @classmethod
    def is_available(cls) -> bool:
        """True when the adapter's HTTP client stack (``httpx``) is importable.

        The adapter talks to TGI over ``httpx`` directly (imported lazily
        inside the HTTP methods) — it never imports the optional
        ``text_generation`` client, so that package must not gate
        availability.  Mirrors the Ollama adapter convention: availability
        means "client stack installed"; server reachability is
        ``load_model()``/``health_check()``'s job.  Import failures are
        caught so merely importing/registering this backend never crashes.
        """
        try:
            import importlib.util as _util

            return _util.find_spec("httpx") is not None
        except Exception:
            # CQ-08: intentional fail-open: return False on failure; callers treat False as 'not available/enabled'.
            return False

    @classmethod
    def priority_for(cls, device_type: str) -> int:
        """TGI is a remote server, usable from any device with network access.

        It is not a local GPU engine, so it sits below the local engines
        (PyTorch/vLLM) but above pure-CPU fallbacks.
        """
        device_type = (device_type or "cpu").lower()
        if device_type in ("cuda", "rocm", "mps", "xpu"):
            return 4
        return 2

    # ── Required instance methods ────────────────────────────────────

    def load_model(self, model_name: str | None = None) -> bool:
        """Probe the TGI server's ``/info`` endpoint.

        ``model_name`` is accepted for API compatibility but unused (the TGI
        server serves its configured model); it defaults to None so the call
        matches the protocol's zero-arg ``load_model()`` signature.
        """
        self.state = BackendState.LOADING
        try:
            import httpx

            resp = httpx.get(f"{self.config.base_url}/info", timeout=5.0)
        except Exception:
            # CQ-08: intentional fail-open: return False on failure; callers treat False as 'not available/enabled'.
            self.state = BackendState.ERROR
            return False
        if resp.status_code == 200:
            self.state = BackendState.READY
            return True
        self.state = BackendState.ERROR
        return False

    def shutdown(self) -> None:
        """Nothing to release for a remote HTTP client."""
        self._headers = {}
        if self.state is not BackendState.ERROR:
            self.state = BackendState.SHUTDOWN

    # ``forward()`` is inherited from GenerateOnly: it raises
    # NotImplementedError and supports_forward() returns False.
    # (The previous local stub raised the same error; the mixin now
    # centralises it so every generate-only adapter fails identically.)

    # ── Generation ───────────────────────────────────────────────────

    async def generate(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7, top_p: float = 0.9, top_k: int = 40, repetition_penalty: float = 1.0, stop_sequences: list[str] | None = None, max_tokens: int | None = None, **kwargs: Any) -> dict[str, Any]:
        """Single-shot generation.

        ``max_tokens`` is the protocol parameter name (protocol.py:144-157)
        and aliases ``max_new_tokens``; when given it overrides it.  Appended
        after the existing parameters so positional callers are unaffected.
        """
        import httpx

        if max_tokens is not None:
            max_new_tokens = max_tokens
        payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p, "top_k": top_k, "repetition_penalty": repetition_penalty}}
        if stop_sequences:
            payload["parameters"]["stop"] = stop_sequences
        if kwargs:
            payload["parameters"].update(kwargs)
        async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
            resp = await client.post(f"{self.config.base_url}/generate", json=payload, headers=self._headers)
            resp.raise_for_status()
            data = resp.json()
            return {"text": data.get("generated_text", ""), "tokens": data.get("details", {}).get("generated_tokens", 0)}

    async def generate_stream(self, prompt: str, max_new_tokens: int = 256, temperature: float = 0.7, max_tokens: int | None = None, **kwargs: Any) -> AsyncIterator[str]:
        """Streaming generation; ``max_tokens`` aliases ``max_new_tokens``."""
        import httpx

        if max_tokens is not None:
            max_new_tokens = max_tokens
        payload = {"inputs": prompt, "parameters": {"max_new_tokens": max_new_tokens, "temperature": temperature}}
        if kwargs:
            payload["parameters"].update(kwargs)
        async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
            async with client.stream("POST", f"{self.config.base_url}/generate_stream", json=payload, headers=self._headers) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        token_data = json.loads(line[5:].strip())
                        token = token_data.get("token", {}).get("text", "")
                        if token:
                            yield token
