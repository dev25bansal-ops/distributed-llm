# Ollama / Backend-Registry Integration Design (NOT YET WIRED)

**Date:** 2026-12-22
**Status:** Design only — no serving-path code calls the backend registry.
**Scope:** how a generate-only HTTP backend (`OllamaBackendAdapter`, registry
name `ollama`) would plug into coordinator serving, and why that is a new seam
rather than a contained wiring change.

Pinned by: [`tests/lint/test_backend_registry_separation.py`](../../tests/lint/test_backend_registry_separation.py)
(asserts the separation until this design is implemented).

## 1. Finding: there is no backend-selection seam in the serving path

Every serving entry point goes through `InferenceEngine`, which chooses
between five in-process strategies — never the backend registry.

| Hop | Where | What it does |
|---|---|---|
| Coordinator → engine | `core/coordinator.py:230` | Constructs `InferenceEngine(...)` with a fixed parameter list (`core/inference_engine.py:101`); no `backend`/`preferred_backend` parameter exists. |
| Request → engine | `core/coordinator.py:807` → `core/coordinator_request.py:29,67` | `Coordinator.generate` → `RequestHandler.generate` → `InferenceEngine.generate` (`core/inference_engine.py:423`). |
| Engine → strategy | `core/inference_engine.py:375-422` | `_select_strategy()` picks `PromptLookupStrategy` when `local_partitioner` is set, else speculative/distributed variants, else `DistributedStrategy`. No strategy is a `BackendAdapter` and none consults `BackendRegistry`. |
| Local single-node | `core/inference_engine.py:195-215`, `core/coordinator.py:844`, `api/server_coordinator.py:88-89` | `load_local_model()` builds a `ModelPartitioner` directly (not `select_backend`/`get_backend`). |
| Streaming | `api/streaming.py:247-448`, `api/streaming.py:139-168` | `_generate_tokens()` branches on `local_partitioner` / `node_order` only and raises `ConfigError("No nodes registered in the pipeline")` otherwise; `ensure_streaming_available()` mirrors that check. |
| Batch/async | `core/request_pipeline.py:599,602` | Branches on `c.local_partitioner` vs distributed pipeline only. |
| Worker | `dist/worker.py:121-247` | `WorkerNode.load_model()` builds `ModelPartitioner` layer subsets directly (gRPC layer-forward); it cannot use a generate-only adapter (`supports_forward() is False`). |
| Config | `core/coordinator_config.py:169` | `CoordinatorConfig.from_settings()` has no backend/ollama field (`CoordinatorConfig.model_fields` contains neither `ollama` nor anything containing `backend`). |
| Settings | `config/_hardware.py:17,36-42`; `config/settings.py:238`; `config/_backends.py:84-107` | `hardware.preferred_backend: ollama` validates and `ollama:` / `DISTLLM_OLLAMA__*` parse — but **no runtime code reads either**. |

The only consumers of the backend registry (`distllm.backends.registry`)
outside the `backends/` package are:

- `cli/verify.py:102-115` — `benchmark verify list-backends` prints the list.
- `cloud/worker_agent.py:197-199` — reports registered backend names as worker
  capability metadata (no routing).
- `verification/runner.py:74-91` — `select_backend()` result is stored in
  `_backend_name` for logging only; `AccuracyVerifier` always executes through
  `ModelPartitioner`.

(`dist/backends/*` — `VLLMPipelineEngine`, `LlamacppPipelineEngine`,
`BackendProfileManager` — is a separate, currently unused engine profile
layer; nothing outside `dist/backends/` imports it.)

**Conclusion:** wiring `settings.hardware.preferred_backend` /
`settings.ollama` into serving is **not** a contained change — there is no
call site to plug into. It requires a new generation strategy, engine
plumbing, streaming support and readiness semantics. That is the NEW-3
product gap; this document specifies it.

## 2. Where it would plug in (smallest honest seam)

1. **Adapter (exists).** `OllamaBackendAdapter` (`backends/ollama_backend.py:38`)
   is async: `generate(prompt, max_new_tokens, temperature, **kwargs)` →
   `{"text", "tokens"}` (`:129`), `generate_stream(...)` async generator
   (`:136`). `OllamaBackendConfig.from_settings(settings)` (`:19-36`) already
   builds its config from the `ollama:` section.
2. **New strategy:** `core/strategies/remote_http.py` —
   `RemoteHttpStrategy` implementing the existing sync `GenerationStrategy`
   protocol (`core/inference_engine.py:52`: `generate(...) -> str`,
   `generate_stream(...) -> Generator[str, None, None]`). It bridges
   async→sync (run the adapter's coroutine on a dedicated loop / worker
   thread, mirroring the engine's existing thread-pool streaming model).
3. **Engine seam:** add an optional `remote_backend` (adapter instance) to
   `InferenceEngine.__init__` (`:101`); in `_select_strategy()` return
   `RemoteHttpStrategy` when it is set (after per-request `spec_method`
   overrides, before the `local_partitioner` / pipeline defaults).
4. **Coordinator wiring:** `create_coordinator()` (`api/server_coordinator.py:43`,
   called from `api/server.py:1914`, `cli/run.py:59,83`, `cli/system_ops.py:87`)
   and `CoordinatorConfig.from_settings()` (`core/coordinator_config.py:169`)
   carry `hardware.preferred_backend` + the `ollama:` section. When the
   preferred backend is generate-only, construct via
   `select_backend(preferred_backend=name, require_forward=False)` and
   `OllamaBackendConfig.from_settings(settings)`, call `adapter.load_model()`
   (its `/api/tags` probe — `backends/ollama_backend.py:93`), and pass it to
   the engine instead of `load_local_model()`.
5. **Streaming:** add a third branch in `api/streaming.py:_generate_tokens`
   (and accept it in `ensure_streaming_available`) so a remote-only
   coordinator streams `adapter.generate_stream(...)` tokens instead of
   raising `ConfigError("No nodes registered in the pipeline")`.
6. **Batch scheduler:** `core/request_pipeline.py` assumes
   `local_partitioner.full_model` — either bypass it for the remote backend
   or add the same branch there.

## 3. What interface it needs

- **`GenerateOnly` adapter contract** (`backends/protocol.py`): async
  `generate()` returning `{"text", "tokens"}`, async `generate_stream()`;
  `supports_forward() is False` ⇒ the worker layer path must never receive it
  (`select_backend()`'s default `require_forward=True` already filters it:
  `backends/registry.py:489-511`).
- **`GenerationStrategy` protocol** (`core/inference_engine.py:52`): synchronous
  `generate` / `generate_stream`. The async→sync bridge is the new code.
- **Readiness/health:** `OllamaBackendAdapter.health_check()` is inherited
  (`backends/protocol.py:210-217`, always `True`); a real `load_model()` /
  `/api/tags` probe would have to feed `/health` and the serving readiness
  gate.
- **No layer-forward:** Ollama is generate-only, so it can only be a
  coordinator-side single-node backend (peer of `--local` mode), never a
  pipeline worker.

## 4. What tests would prove it (acceptance)

- **Unit:** `InferenceEngine` constructed with a fake `remote_backend` selects
  `RemoteHttpStrategy` for `generate()` and `generate_stream()` regardless of
  `local_partitioner`/`node_order`; without it, selection is unchanged.
- **End-to-end (offline):** reuse the stdlib `ThreadingHTTPServer` stub from
  `tests/integrations/test_ollama_backend_smoke.py`; build the coordinator
  with `settings.hardware.preferred_backend = "ollama"` and
  `ollama.base_url` pointing at the stub; assert `coordinator.generate("hi")`
  returns the stub text, streaming yields its tokens, and the `/v1/completions`
  and `/v1/chat/completions` routes (TestClient) reach the stub.
- **Readiness:** stub unreachable → the ready probe reports not-ready (no
  longer unconditionally healthy) and `generate()` fails with a clear error
  rather than an empty string.
- **Flip the pin:** `tests/lint/test_backend_registry_separation.py` fails the
  moment a serving-layer consumer of the registry appears. Its allowlist and
  this document are updated together — that failure is the reminder.
- **Regression:** `tests/backends/test_capability_split.py` (generate-only
  never auto-selected by `select_backend()` defaults) stays green.

## 5. Deliberately out of scope

- Worker-node (layer-parallel) use of Ollama — impossible with a generate-only
  adapter (`supports_forward() is False`).
- Changing `select_backend()`'s default `require_forward=True` filter.
- Non-Ollama generate-only adapters (TGI/NIM) — they would share the same
  `RemoteHttpStrategy` seam once it exists.
