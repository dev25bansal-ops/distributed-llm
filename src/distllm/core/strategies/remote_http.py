"""Remote-HTTP generation strategy (NEW-3 / §1 O-3).

Bridges a generate-only ``BackendAdapter`` (``supports_forward() is False``,
async ``generate()`` / ``generate_stream()`` — e.g. ``OllamaBackendAdapter``)
to the synchronous :class:`GenerationStrategy` protocol the
:class:`InferenceEngine` dispatches through.

The strategy is a thin caller of the adapter: it owns no HTTP client and no
model state.  Its only job is the async→sync boundary:

* :meth:`RemoteHttpStrategy.generate` runs the adapter's coroutine on a
  private event loop in a worker thread and returns the generated text.
  ``asyncio.run`` is used directly when the calling thread has no running
  loop; when the caller *is* inside a running loop (a sync method invoked
  from async code), the coroutine runs on a fresh loop in a dedicated thread
  instead of failing with ``RuntimeError: asyncio.run() cannot be called
  from a running event loop``.
* :meth:`RemoteHttpStrategy.generate_stream` iterates the adapter's async
  generator on such a private loop in a worker thread and re-yields each
  chunk on the calling thread.  Chunks are handed over through a bounded
  queue, so the producer is drained on every iteration and is released even
  if the consumer stops early (or raises).
* :meth:`RemoteHttpStrategy.generate_stream_nowait`, :meth:`health` and
  :meth:`aclose` are async callers for code that already runs on an event
  loop (the API streaming layer and readiness probes); those call the
  adapter directly and never touch a second loop.

See ``docs/arch/ollama_registry_integration_design.md`` for the seam.
"""

from __future__ import annotations

import asyncio
import inspect
import queue
import threading
from collections.abc import AsyncIterator, Generator
from typing import Any

from loguru import logger

from distllm.errors import ConfigError, NetworkError

__all__ = ["RemoteHttpStrategy", "get_remote_backend", "resolve_remote_backend"]

_END = object()


def get_remote_backend(obj: Any) -> Any:
    """Return the remote backend adapter attached to *obj*, or ``None``.

    Looks at ``obj._remote_backend`` first (Coordinator, InferenceEngine
    both store it there), then ``obj._inference_engine._remote_backend``.

    ``object.__getattribute__`` is used deliberately: unittest.mock objects
    fabricate any attribute on plain ``getattr`` and would otherwise read as
    a truthy "remote backend", breaking MagicMock-coordinator tests in the
    streaming/health layers.
    """
    if obj is None:
        return None
    try:
        backend = object.__getattribute__(obj, "_remote_backend")
    except AttributeError:
        backend = None
    if backend is not None:
        return backend
    try:
        engine = object.__getattribute__(obj, "_inference_engine")
    except AttributeError:
        return None
    if engine is None:
        return None
    try:
        return object.__getattribute__(engine, "_remote_backend")
    except AttributeError:
        return None


def resolve_remote_backend(obj: Any) -> Any:
    """Return the adapter behind *obj*'s :class:`RemoteHttpStrategy`, if any.

    Checks :func:`get_remote_backend` first, then a
    ``_remote_strategy`` / ``_inference_engine._remote_strategy`` instance
    (covers stand-ins that hold only the strategy).
    """
    backend = get_remote_backend(obj)
    if backend is not None:
        return backend
    try:
        engine = object.__getattribute__(obj, "_inference_engine")
    except AttributeError:
        engine = None
    for holder in (obj, engine):
        if holder is None:
            continue
        try:
            strategy = object.__getattribute__(holder, "_remote_strategy")
        except AttributeError:
            continue
        if isinstance(strategy, RemoteHttpStrategy):
            try:
                return object.__getattribute__(strategy._engine, "_remote_backend")
            except AttributeError:
                return None
    return None


def _extract_text(result: Any) -> str:
    """Return the generated text from an adapter ``generate()`` result.

    Generate-only adapters return ``{"text": ..., "tokens": ...}`` (Ollama,
    TGI) or a bare string (legacy adapters); both are accepted.
    """
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return str(result.get("text", "") or "")
    return str(result)


class RemoteHttpStrategy:
    """Synchronous strategy backed by an async generate-only adapter."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    # ── Adapter access ─────────────────────────────────────────────────

    @property
    def _adapter(self) -> Any:
        # Mock-safe lookup: plain getattr on a MagicMock engine would
        # fabricate a truthy adapter instead of raising the ConfigError.
        adapter = get_remote_backend(self._engine)
        if adapter is None:
            raise ConfigError(
                "No remote backend configured",
                context={"action": "remote_generate"},
            )
        return adapter

    def _model_kwargs(self) -> dict[str, Any]:
        """Optional Ollama model tag from the engine's configured model name.

        ``OllamaBackendAdapter`` posts ``model`` in its request payload when a
        ``model`` kwarg is supplied (else its own default ``llama3.2``).  The
        engine's ``model_name`` is the operator's configured model, so pass it
        through.  Only ``**kwargs``-accepting adapters receive it; a legacy
        positional-only adapter is called without it.
        """
        model_name = getattr(self._engine, "model_name", None)
        if not isinstance(model_name, str) or not model_name:
            return {}
        adapter = self._adapter
        try:
            sig = inspect.signature(adapter.generate)
        except (TypeError, ValueError):
            return {}
        accepts_var_kw = any(
            p.kind is inspect.Parameter.VAR_KEYWORD
            for p in sig.parameters.values()
        )
        if accepts_var_kw or "model" in sig.parameters:
            return {"model": model_name}
        return {}

    # ── Sync GenerationStrategy protocol ───────────────────────────────

    def generate(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        **kwargs: Any,
    ) -> str:
        """Run the adapter's async ``generate()`` and return the text.

        ``top_p``, ``top_k`` and the remaining engine kwargs (``constraint``,
        ``logit_bias``, ``stop_tokens``, ...) are not used by the Ollama
        adapter and are not forwarded — its request body only carries
        ``max_new_tokens`` and ``temperature``.
        """
        adapter = self._adapter
        coro = adapter.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            **self._model_kwargs(),
        )
        result = self._run_sync(self._await_value(coro, prompt))
        return _extract_text(result)

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        **kwargs: Any,
    ) -> Generator[str, None, None]:
        """Yield the adapter's async ``generate_stream()`` chunks in order."""
        adapter = self._adapter
        agen = adapter.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            **self._model_kwargs(),
        )
        return self._iterate_sync(agen, prompt)

    # ── Async callers (they already run on an event loop) ──────────────

    async def generate_stream_nowait(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Async generator form for event-loop callers (API streaming)."""
        adapter = self._adapter
        async for chunk in adapter.generate_stream(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            **self._model_kwargs(),
        ):
            yield chunk

    async def health(self) -> bool:
        """Adapter liveness probe (``load_model()`` on the private loop).

        ``OllamaBackendAdapter.load_model()`` is a synchronous ``httpx.get``
        (up to 5 s); running it on the event loop directly would block every
        other request on the loop while the server is slow/unreachable.
        """
        return await asyncio.to_thread(self.probe_health)

    def probe_health(self) -> bool:
        """Synchronous adapter liveness probe (``load_model()``).

        A ``False`` result (server unreachable / non-200) or any exception
        is treated as not-ready.  Only called by :meth:`health` and readiness
        code paths.
        """
        adapter = self._adapter
        load = getattr(adapter, "load_model", None)
        if not callable(load):
            return False
        try:
            return bool(load())
        except Exception as exc:  # noqa: BLE001 - probe failure == not ready
            logger.warning(f"Remote backend health probe failed: {exc}")
            return False

    async def aclose(self) -> None:
        """Ask the adapter to release resources (no-op for HTTP adapters)."""
        adapter = self._adapter
        shutdown = getattr(adapter, "shutdown", None)
        if callable(shutdown):
            result = shutdown()
            if inspect.isawaitable(result):
                await result

    # ── Async→sync bridge ──────────────────────────────────────────────

    async def _await_value(self, coro: Any, prompt: str) -> Any:
        """Await an adapter coroutine, mapping failures to typed errors."""
        try:
            result = await coro
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            raise self._wrap_error(exc, prompt) from exc
        return result

    @staticmethod
    def _wrap_error(exc: Exception, prompt: str) -> Exception:
        """Give transport/HTTP failures a typed, actionable error."""
        if isinstance(exc, ConfigError):
            return exc
        # Imported lazily: httpx is a core dependency, but the strategy must
        # stay importable in minimal installs.
        try:
            import httpx
        except ImportError:  # pragma: no cover - httpx is a core dep
            return NetworkError(
                f"Remote backend request failed: {exc}",
                context={"prompt_length": len(prompt)},
            )
        if isinstance(exc, httpx.HTTPError):
            return NetworkError(
                f"Remote backend request failed: {exc}",
                context={"prompt_length": len(prompt), "error_type": type(exc).__name__},
                user_message=(
                    "The configured remote backend request failed. Check that "
                    "the backend service is running and reachable, and that "
                    "the configured model is available."
                ),
                remediation_hint=(
                    "Verify ollama.base_url and that the model name configured "
                    "in model.name is installed on the server (ollama list)."
                ),
            )
        return exc

    def _run_sync(self, coro: Any) -> Any:
        """Run *coro* to completion from synchronous code.

        Uses ``asyncio.run`` when this thread has no running event loop.  If
        it does (sync method called from async code / a server event loop),
        the coroutine runs on a fresh private loop in a daemon thread so the
        caller's loop is never re-entered.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        box: dict[str, Any] = {}

        def _runner() -> None:
            try:
                box["value"] = asyncio.run(coro)
            except BaseException as exc:  # noqa: BLE001 - re-raised in caller
                box["error"] = exc

        thread = threading.Thread(
            target=_runner, daemon=True, name="remote-http-strategy",
        )
        thread.start()
        thread.join()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _iterate_sync(self, agen: Any, prompt: str) -> Generator[str, None, None]:
        """Drive an async generator on a private loop; yield chunks on this thread."""
        # Unbounded queue: the producer must never block on a full queue, or
        # an abandoned/early-broken consumer could deadlock the producer
        # thread (and the daemon thread would leak).  Ollama chunks are
        # small; the whole stream is bounded by ``max_new_tokens``.
        q: queue.Queue[Any] = queue.Queue()

        async def _pump() -> None:
            try:
                async for item in agen:
                    q.put(item)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                q.put(self._wrap_error(exc, prompt))
            finally:
                q.put(_END)

        def _runner() -> None:
            try:
                asyncio.run(_pump())
            except BaseException as exc:  # noqa: BLE001 - surfaced in caller
                q.put(exc if isinstance(exc, Exception) else RuntimeError(str(exc)))
                q.put(_END)

        thread = threading.Thread(
            target=_runner, daemon=True, name="remote-http-stream",
        )
        thread.start()
        try:
            while True:
                item = q.get()
                if item is _END:
                    break
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            # Unblock the producer's final put(_END) if this generator is
            # closed early (consumer broke out / raised): drain whatever is
            # queued, then join briefly so normal completion has finished.
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass
            thread.join(timeout=5.0)

