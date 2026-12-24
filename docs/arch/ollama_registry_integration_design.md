# Ollama / Backend-Registry Integration Design (RemoteHttpStrategy)

**Date:** 2026-12-22
**Status:** Implemented (NEW-3) — the seam exists for generate-only remote
backends; `ollama` is wired end-to-end (coordinator generate, streaming,
`/v1/completions`, `/v1/chat/completions`, readiness).  Remaining gaps are
listed in §6.
**Scope:** how a generate-only HTTP backend (`OllamaBackendAdapter`, registry
name `ollama`) plugs into coordinator serving, and the exact seam that was
built.

Pinned by: [`tests/lint/test_backend_registry_separation.py`](../../tests/lint/test_backend_registry_separation.py)
(asserts the seam shape: one registry consumer in the serving layers, the
engine parameter is exactly `remote_backend`, `hardware.preferred_backend` is
read only by the coordinator factory).

## 1. Original finding (before implementation)

Every serving entry point goes through `InferenceEngine`, which chose
between five in-process strategies — never the backend registry.  There was
no `backend`/`preferred_backend` parameter on the engine, no strategy that
was a `BackendAdapter`, streaming and batch paths branched on
`local_partitioner` / `node_order` only, and `CoordinatorConfig.from_settings`
dropped `hardware.preferred_backend` / `ollama`.  Wiring it therefore needed a
new seam (this design) rather than a one-line change.

## 2. The seam as implemented

1. **Strategy (new).** `core/strategies/remote_http.py::RemoteHttpStrategy`
   implements the sync `GenerationStrategy` protocol
   (`core/inference_engine.py:52`) over an async generate-only adapter:
   - `generate(...)` runs the adapter coroutine with `asyncio.run` when the
     caller has no running event loop, and on a private event loop in a worker
     thread when the caller is inside one (`RuntimeError: asyncio.run() cannot
     be called from a running event loop` is avoided).
   - `generate_stream(...)` pumps the adapter's async generator on a private
     loop in a daemon thread and re-yields chunks on the calling thread via a
     queue; early consumer close drains the queue so the producer exits.
   - `generate_stream_nowait(...)` / `health()` / `probe_health()` /
     `aclose()` are async/sync callers for code that already has an event
     loop (API streaming, readiness).
   - Adapter results may be `{"text", "tokens"}` (Ollama/TGI) or a bare
     string.  `httpx.HTTPError`s are wrapped in `NetworkError` with an
     actionable message; the engine's `top_p`/`top_k`/`constraint`/
     `logit_bias`/`stop_tokens` kwargs are not forwarded (the Ollama request
     body carries only `num_predict`/`temperature`/`model`/`keep_alive`).
   - The engine's `model_name` is passed to the adapter as its `model` kwarg
     (the Ollama tag), so `model.name: mistral` serves Mistral rather than the
     adapter's `llama3.2` default.
2. **Engine seam.** `InferenceEngine.__init__(..., remote_backend=None)`
   stores the adapter and builds `self._remote_strategy = RemoteHttpStrategy(self)`.
   `_select_strategy()` returns it whenever `remote_backend is not None` —
   **highest precedence**: above per-request `spec_method` overrides and
   above `local_partitioner` / draft / remote-draft / distributed defaults.  A
   `spec_method` override on a remote backend is ignored with a debug log (a
   generate-only HTTP server cannot run speculative decoding).
3. **Coordinator config.** `CoordinatorConfig` gained
   `preferred_backend: str = "auto"` and `ollama: dict[str, Any] = {}`;
   `from_settings()` copies `settings.hardware.preferred_backend` and the
   `ollama:` section (`base_url`, `timeout_s`, `keep_alive`) defensively
   (duck-typed / MagicMock settings keep the defaults).
   `Coordinator(..., remote_backend=adapter)` passes the adapter to the
   engine and exposes `coordinator.remote_backend` (get/set property delegating
   to the engine).
4. **Coordinator factory.** `api/server_coordinator.py::create_coordinator()`
   is the **only** serving-layer module that consults the backend registry:
   - `_build_remote_backend(settings)` reads `settings.hardware.preferred_backend`
     (the only runtime reader of that setting); `auto` and the forward-capable
     local engines (`vllm`/`pytorch`/`llamacpp`) return `None` (existing
     paths unchanged).
   - For a generate-only backend (`ollama`) it resolves the adapter class via
     `get_backend(name)` (calling `_register_builtins()` if a test reset the
     registry) and then `select_backend(preferred_backend=name, require_forward=False)`
     — the default `require_forward=True` filters generate-only adapters out.
     If the adapter is unavailable it raises `ConfigError` instead of silently
     auto-selecting another engine.
   - It constructs `OllamaBackendAdapter(OllamaBackendConfig.from_settings(settings))`,
     calls `adapter.load_model()` (the `/api/tags` probe; logged, non-fatal at
     startup), and passes `remote_backend=adapter` to `Coordinator`.  The
     remote path skips `coord.load_local_model()`.  Precedence: when a remote
     backend is selected it wins over `local=True` (the local model load is
     not attempted) and over any registered pipeline nodes.
   - `Coordinator.start()` skips the HF `AutoTokenizer.from_pretrained(...)`
     download when a remote backend is configured (an Ollama tag is not a HF
     repo; `start()` runs from `create_coordinator`).
5. **Streaming.** `api/streaming.py`:
   - `ensure_streaming_available(coord)` accepts a coordinator with a remote
     backend (mock-safe lookup via `get_remote_backend`, which uses
     `object.__getattribute__` so MagicMock coordinators do not fabricate one).
   - `_generate_tokens()` has a first branch for the remote backend: async
     iterates `RemoteHttpStrategy.generate_stream_nowait(...)`, yielding
     `(token_text, None, ttft)` tuples; the local/distributed branches are
     unchanged for non-remote coordinators.  `_stream_response` therefore
     serves SSE for `/v1/completions` and `/v1/chat/completions` from the
     adapter without a tokenizer (prompt token usage is 0 / estimated).
   - `api/routes/chat.py` no longer returns 503 "Tokenizer not loaded" on a
     remote-backend coordinator: token counts for the usage object use the
     existing conservative char heuristic (`estimate_tokens_without_tokenizer`).
6. **Batch scheduler.** `core/request_pipeline.py` cannot drive a remote
   adapter (no local tokenizer to decode tokens, no `local_partitioner.full_model`).
   `RequestPipeline.generate_async()` / `generate_batch()` raise `BatchError`
   with a clear message when the coordinator has a remote backend, so the
   dispatch at `:599` never falls through to the distributed pipeline.
   `coordinator_request.RequestHandler.generate_async()` detects the remote
   backend and takes the background-thread path (which calls `generate()` →
   `RemoteHttpStrategy`), so `Coordinator.generate_async()` / `wait_for_result()`
   work against Ollama.
7. **Readiness / health.**
   - `/ready` (`api/routes/health.py::readiness_check`), `/v1/health/readiness`
     and the `/readyz` fallback probe the adapter's `load_model()` in a
     worker thread (`asyncio.to_thread`, so the 5 s sync HTTP probe never
     blocks the event loop) and return **503** when it is `False`
     (unreachable / non-200).  The `HealthPlugin.readiness()` used by
     `/readyz` applies the same probe when the plugin is loaded.
   - `/health` adds `"remote_backend": {"type": ..., "reachable": bool}` and
     reports `status: "degraded"` when the probe is `False` (the monitor
     envelope's own status no longer overwrites that verdict).

## 3. Interface notes

- **GenerateOnly adapter contract** (`backends/protocol.py`): async
  `generate()` returning `{"text", "tokens"}`, async `generate_stream()`;
  `supports_forward() is False` ⇒ never handed to a worker
  (`select_backend()`'s default `require_forward=True` still filters it:
  `backends/registry.py:489-511`).
- **No layer-forward:** Ollama is generate-only, so it is a coordinator-side
  single-node backend (peer of `--local` mode), never a pipeline worker.
- **`get_remote_backend(obj)`** (`core/strategies/remote_http.py`) is the
  read-side helper for `api/streaming.py`, `api/routes/health.py`,
  `plugins/health_plugin.py` and `core/request_pipeline.py`; it returns
  `obj._remote_backend`, else `obj._inference_engine._remote_backend`, and is
  deliberately MagicMock-safe.

## 4. Tests that prove it

- `tests/core/test_remote_http_strategy.py` — strategy selection precedence
  (remote wins over `local_partitioner` and `spec_method`), loop-safety
  (generate inside a running loop, stream inside a loop context, early stream
  close), error wrapping (`NetworkError`), health probe; end-to-end through
  `InferenceEngine.generate`/`generate_stream` against the stdlib stub Ollama
  server; unreachable stub → `probe_health() is False` and `NetworkError`.
- `tests/integrations/test_ollama_serving_e2e.py` — offline E2E through
  `create_coordinator(settings=...)` with `preferred_backend: ollama`:
  `coordinator.generate`, `generate_async`, `/v1/completions` (non-stream and
  SSE), `/v1/chat/completions` (non-stream and SSE, estimated usage), direct
  `_generate_tokens`/`ensure_streaming_available`, `/ready` 200 vs 503,
  `/health` healthy/degraded, `/readyz` fallback, `start()` tokenizer skip,
  and `BatchError` on the scheduler path.
- `tests/core/test_coordinator_config.py` — `from_settings()` copies
  `preferred_backend` + `ollama` and keeps defaults for duck-typed settings.
- `tests/lint/test_backend_registry_separation.py` — flipped pin:
  `api/server_coordinator.py` is the only serving registry consumer and the
  only reader of `hardware.preferred_backend`; `InferenceEngine`'s backend
  parameter is exactly `remote_backend`; default strategy stays in-process.
- `tests/backends/test_capability_split.py` — generate-only adapters are
  never auto-selected by `select_backend()` defaults (unchanged).

## 5. Explicitly out of scope (unchanged)

- Worker-node (layer-parallel) use of Ollama — impossible with a generate-only
  adapter (`supports_forward() is False`).
- Changing `select_backend()`'s default `require_forward=True` filter.
- Non-Ollama generate-only adapters from settings: TGI registers as
  generate-only, but only `ollama` has a settings section and adapter wiring;
  `_build_remote_backend` raises `ConfigError` for other generate-only
  preferences rather than guessing their config.  They can still be passed
  directly as `Coordinator(remote_backend=TGI...)` through the same
  `RemoteHttpStrategy` seam.

## 6. Remaining gaps after this change

- **`cli/run.py` / `cli/system_ops.py` and `distllm-coordinator`
  (`core/coordinator_cli.py`) do not load `DistLLMSettings` into
  `create_coordinator`** in the same way the API server does, so
  `preferred_backend: ollama` from `config.yaml`/env is honoured by
  `distllm-api --config config.yaml` / `python -m distllm.api.server` (`create_coordinator(..., settings=settings)`)
  only — other entry points keep their existing call signatures.  They still
  accept `remote_backend=` on `Coordinator` directly.
- **Token counts on the remote path are estimated** (char heuristic) in
  `/v1/chat/completions` usage and streaming `include_usage`; the Ollama
  adapter does not return a tokenizer.
- **Structured output / `response_format` constraints and logprobs** are not
  applied on the remote path (the adapter does not accept token-level
  constraints, and streaming yields no logprobs).
- **Multi-model / LoRA / tool calling** are not wired to the remote backend.
- **Streaming tool-call detection** still scans the full text (unchanged), but
  remote streams have no tokenizer-backed token counts.
