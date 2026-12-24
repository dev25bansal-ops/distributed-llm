"""Ollama BackendAdapter - connects DistLLM to Ollama servers."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

from distllm.backends.protocol import BackendState, GenerateOnly

# httpx (a core dependency, but still an import cost on the package import
# path) is imported lazily inside the methods that make HTTP calls, so
# ``import distllm.backends`` never touches it.


@dataclass
class OllamaBackendConfig:
    base_url: str = "http://localhost:11434"
    timeout_s: float = 120.0
    keep_alive: str = "5m"

    @classmethod
    def from_settings(cls, settings: Any) -> OllamaBackendConfig:
        """Build from a ``DistLLMSettings`` instance (its ``ollama`` section).

        The section is populated from YAML (``ollama:`` in config.yaml) and
        environment variables (``DISTLLM_OLLAMA__BASE_URL``,
        ``DISTLLM_OLLAMA__TIMEOUT_S``, ``DISTLLM_OLLAMA__KEEP_ALIVE``).
        Falls back to defaults when the section is absent.
        """
        section = getattr(settings, "ollama", None)
        if section is None:
            return cls()
        defaults = cls()
        return cls(
            base_url=getattr(section, "base_url", defaults.base_url),
            timeout_s=getattr(section, "timeout_s", defaults.timeout_s),
            keep_alive=getattr(section, "keep_alive", defaults.keep_alive),
        )

class OllamaBackendAdapter(GenerateOnly):
    """Remote-HTTP adapter for an Ollama inference server.

    Generate-only: ``forward()`` raises ``NotImplementedError`` (inherited
    from :class:`GenerateOnly`); ``supports_forward()`` is ``False`` so the
    registry never selects this adapter for pipeline ``forward()`` calls.
    """

    def __init__(self, config: OllamaBackendConfig | None = None):
        config = config or OllamaBackendConfig()
        # Normalise so a trailing slash (``http://host:11434/``) does not
        # produce ``//api/tags`` request targets (httpx sends the path
        # verbatim). ``replace`` leaves a caller-owned config untouched.
        self.config = replace(config, base_url=config.base_url.rstrip("/"))

    # ── Required metadata classmethods ───────────────────────────────

    @classmethod
    def display_name(cls) -> str:
        return "Ollama"

    @classmethod
    def version(cls) -> str:
        return "0.1.0"

    @classmethod
    def is_available(cls) -> bool:
        """True only if the HTTP client dependency is importable.

        Server reachability is ``load_model()``/``health_check()``'s job;
        availability here just means the adapter's client stack is
        installed, mirroring the TGI adapter convention.
        """
        try:
            import importlib.util as _util

            return _util.find_spec("httpx") is not None
        except Exception:
            # CQ-08: intentional fail-open: return False on failure; callers treat False as 'not available/enabled'.
            return False

    @classmethod
    def priority_for(cls, device_type: str) -> int:
        """Ollama is a remote server, usable from any device with network access.

        It is not a local GPU engine, so it sits below the local engines
        (PyTorch/vLLM) but above pure-CPU fallbacks.
        """
        device_type = (device_type or "cpu").lower()
        if device_type in ("cuda", "rocm", "mps", "xpu"):
            return 4
        return 2

    # ── Required instance methods ────────────────────────────────────

    def load_model(self, model_name: str | None = None) -> bool:
        """Probe the Ollama server (list installed models) before serving."""
        self.state = BackendState.LOADING
        try:
            import httpx

            resp = httpx.get(f"{self.config.base_url}/api/tags", timeout=5.0)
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
        if self.state is not BackendState.ERROR:
            self.state = BackendState.SHUTDOWN

    # ``forward()`` is inherited from GenerateOnly: it raises
    # NotImplementedError and supports_forward() returns False.
    # (The previous local stub raised the same error; the mixin now
    # centralises it so every generate-only adapter fails identically.)

    # ── Generation ───────────────────────────────────────────────────

    def _build_payload(
        self, prompt, max_new_tokens, temperature, stream: bool, kwargs
    ) -> dict:
        """Shared request body for ``generate`` and ``generate_stream``.

        ``generate()`` and ``generate_stream()`` send the same payload shape;
        only the ``stream`` flag differs.
        """
        return {
            "model": kwargs.get("model", "llama3.2"),
            "prompt": prompt,
            "stream": stream,
            "options": {"num_predict": max_new_tokens, "temperature": temperature},
            "keep_alive": self.config.keep_alive,
        }

    async def generate(self, prompt, max_new_tokens=256, temperature=0.7, max_tokens=None, **kwargs):
        """Single-shot generation.

        ``max_tokens`` is the protocol parameter name (protocol.py:144-157)
        and aliases ``max_new_tokens``; when given it overrides it.  Positional
        compatibility is preserved: ``generate(prompt, max_new_tokens, temperature)``.
        """
        import httpx

        if max_tokens is not None:
            max_new_tokens = max_tokens
        payload = self._build_payload(prompt, max_new_tokens, temperature, False, kwargs)
        async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
            resp = await client.post(f"{self.config.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
            return {"text": data.get("response", ""), "tokens": data.get("eval_count", 0)}
    async def generate_stream(self, prompt, max_new_tokens=256, temperature=0.7, max_tokens=None, **kwargs):
        """Streaming generation; ``max_tokens`` aliases ``max_new_tokens``."""
        import httpx

        if max_tokens is not None:
            max_new_tokens = max_tokens
        payload = self._build_payload(prompt, max_new_tokens, temperature, True, kwargs)
        async with httpx.AsyncClient(timeout=self.config.timeout_s) as client:
            async with client.stream("POST", f"{self.config.base_url}/api/generate", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.strip():
                        data = json.loads(line)
                        token = data.get("response", "")
                        if token:
                            yield token
