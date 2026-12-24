# Ollama Backend

> **Status: wired as a single-node coordinator backend (NEW-3).**
> `OllamaBackendAdapter` is a registered DistLLM backend under the name `ollama`.
> Setting `hardware.preferred_backend: ollama` in `config.yaml` (or
> `DISTLLM_HARDWARE__PREFERRED_BACKEND=ollama`) makes the API server
> (`distllm-api --config config.yaml` / `python -m distllm.api.server --config config.yaml` → `create_coordinator`) serve coordinator
> requests through that Ollama server via `RemoteHttpStrategy`:
> `coordinator.generate()`, `generate_async()`, SSE streaming,
> `/v1/completions`, `/v1/chat/completions`, and the readiness probes all
> reach the Ollama `/api/generate` endpoint. What is **not** wired: Ollama is
> generate-only so it can never be a layer-parallel cluster **worker**
> (`distllm cluster join`); there is no CLI command to add an Ollama node;
> `distllm system run` / `distllm-coordinator` / `distllm system api` do not load `DistLLMSettings` into `create_coordinator`, so they do not honour `preferred_backend`;
> and token counts/usage and `response_format` constraints on the remote path
> are estimated/not applied. See [NOT YET SUPPORTED](#not-yet-supported) for
> the exact gaps. Design: [`docs/arch/ollama_registry_integration_design.md`](arch/ollama_registry_integration_design.md).
> Every claim below is taken from source; line references are in
> [Source references](#source-references).

## 1. What the Ollama backend is

`OllamaBackendAdapter` ([`src/distllm/backends/ollama_backend.py`](../src/distllm/backends/ollama_backend.py))
is a **generate-only, remote-HTTP adapter** that connects to an
[Ollama](https://ollama.com) inference server.

- **Registry name:** `ollama`, auto-registered when `distllm.backends` is
  imported. Display name `Ollama`, version `0.1.0`.
- **HTTP-only, no client library:** it talks to Ollama over plain `httpx`
  (core dependency, `httpx>=0.27`). It does not import or require the `ollama`
  Python package or the Ollama CLI.
- **Generate-only:** it subclasses `GenerateOnly`, so
  `supports_forward()` is `False` and `forward()` raises
  `NotImplementedError("OllamaBackendAdapter is generate-only and does not
  support layer-level forward()")`. It can never serve a pipeline-parallel
  layer forward pass.
- **Server surface it uses:** the Ollama native API:
  - `GET  {base_url}/api/tags` — `load_model()` reachability probe.
  - `POST {base_url}/api/generate` — `generate()` (non-streaming) and
    `generate_stream()` (NDJSON streaming).
- **Priority for selection:** `4` on `cuda`/`rocm`/`mps`/`xpu`, `2` on
  anything else (including `cpu`). It sits below the local engines, above
  pure-CPU fallbacks.

### Configuration surface

`OllamaBackendConfig` is a dataclass with exactly three fields:

| Field | Default | Meaning | Source |
|---|---|---|---|
| `base_url` | `http://localhost:11434` | Ollama server origin. A trailing `/` is stripped when the adapter is constructed, so `http://host:11434/` works the same as `http://host:11434`. | `ollama_backend.py:15,51` |
| `timeout_s` | `120.0` | Timeout passed to `httpx.AsyncClient` for `generate()` / `generate_stream()`. | `ollama_backend.py:16,131,138` |
| `keep_alive` | `"5m"` | Value sent as the `keep_alive` field of the `/api/generate` request body (both streaming and non-streaming). | `ollama_backend.py:17,126` |

The same three fields are also available as a config section, `ollama:` in
`config.yaml` / `DISTLLM_OLLAMA__*` env vars (`OllamaSettings`,
`config/_backends.py:84-107`; wired into `DistLLMSettings` at
`config/settings.py:238`):

| config key | env var | default |
|---|---|---|
| `ollama.base_url` | `DISTLLM_OLLAMA__BASE_URL` | `http://localhost:11434` |
| `ollama.timeout_s` | `DISTLLM_OLLAMA__TIMEOUT_S` | `120.0` |
| `ollama.keep_alive` | `DISTLLM_OLLAMA__KEEP_ALIVE` | `5m` |

`OllamaBackendAdapter.__init__(config: OllamaBackendConfig | None = None)`
takes one optional config object; with no argument it uses the defaults above.
To build the adapter config from loaded settings, use
`OllamaBackendConfig.from_settings(settings)` (`ollama_backend.py:19-36`):

```python
from distllm.config.settings import DistLLMSettings
from distllm.backends.ollama_backend import OllamaBackendAdapter, OllamaBackendConfig

settings = DistLLMSettings.from_yaml()          # or DistLLMSettings()
adapter = OllamaBackendAdapter(OllamaBackendConfig.from_settings(settings))
```

(`BackendConfig(ollama={...}).to_backend_kwargs("ollama")` also carries the
per-backend dict, `backends/config.py:46`.)

### Request shapes actually sent

`generate(prompt, max_new_tokens=256, temperature=0.7, **kwargs)` — async:

```json
{
  "model": "<kwargs['model'], default 'llama3.2'>",
  "prompt": "<prompt>",
  "stream": false,
  "options": {"num_predict": 256, "temperature": 0.7},
  "keep_alive": "5m"
}
```

Returns `{"text": <response field>, "tokens": <eval_count>}` (each defaulting
to `""` / `0` if absent). `httpx.raise_for_status()` is called, so a non-2xx
from Ollama raises `httpx.HTTPStatusError`.

`generate_stream(prompt, max_new_tokens=256, temperature=0.7, **kwargs)` —
async generator. Same body with `"stream": true` (including the same
`keep_alive`; both methods share one payload builder). Reads NDJSON lines from
the response and yields `data.get("response", "")` for each line that has a
non-empty `response`.

## 2. Prerequisites

- **Machine B (Ollama host):** Ollama installed and running, with at least one
  model pulled (the adapter's default model name is `llama3.2`).
- **Machine A (where DistLLM runs):**
  - DistLLM installed (`httpx` is a core dependency, so
    `OllamaBackendAdapter.is_available()` is `True` in any normal install —
    `is_available()` only checks that `httpx` is importable; it does **not**
    check that a server is reachable).
  - Network access from A to B on the Ollama port (default `11434`).
- No GPU is required on machine A — the adapter is HTTP-only.
- No `ollama` Python package or Ollama CLI is needed on machine A.

## 3. Step-by-step

### Step 1 — Start Ollama on machine B (Ollama-side commands)

These are Ollama's own commands, not DistLLM flags. Run them on machine B.

```bash
# Start the Ollama server bound so machine A can reach it
# (default bind is 127.0.0.1:11434, which is not reachable from another host).
OLLAMA_HOST=0.0.0.0:11434 ollama serve

# In another shell on machine B: pull the model the adapter defaults to.
ollama pull llama3.2
```

Again: `ollama serve`, `ollama pull`, and `OLLAMA_HOST` belong to Ollama. Check
Ollama's documentation for your OS (on Linux a packaged install usually runs
`ollama serve` as a service already; on Windows/macOS it runs as a background
app). Ensure the host firewall allows TCP `11434` from machine A.

### Step 2 — Verify Ollama answers (from machine A)

This is the same call the adapter's `load_model()` makes
(`GET {base_url}/api/tags`, 5-second timeout):

```bash
curl http://MACHINE_B:11434/api/tags
```

Expected: HTTP 200 with a JSON `models` array that includes `llama3.2` (or
whatever model you pulled). Also confirm generation works directly:

```bash
curl http://MACHINE_B:11434/api/generate \
  -H "Content-Type: application/json" \
  -d '{"model":"llama3.2","prompt":"Say hello","stream":false}'
```

Expected: JSON with a non-empty `response` field (and `eval_count`).

### Step 3 — Load the backend adapter (Python API)

The adapter is already registered on import; there is no separate registration
step. You can point it at machine B either from `config.yaml` / environment
variables (preferred) or by constructing the config directly.

**Option A — from `config.yaml` or env vars** (same three fields):

```yaml
# config.yaml
model:
  name: "HuggingFaceTB/SmolLM-135M"
ollama:
  base_url: http://MACHINE_B:11434
  timeout_s: 120.0
  keep_alive: 5m
hardware:
  preferred_backend: ollama
```

or the equivalent environment variables:

```bash
export DISTLLM_OLLAMA__BASE_URL=http://MACHINE_B:11434
export DISTLLM_OLLAMA__TIMEOUT_S=120.0
export DISTLLM_OLLAMA__KEEP_ALIVE=5m
export DISTLLM_HARDWARE__PREFERRED_BACKEND=ollama
```

```python
from distllm.config.settings import DistLLMSettings
from distllm.backends import get_backend
from distllm.backends.ollama_backend import OllamaBackendConfig

settings = DistLLMSettings.from_yaml(config_path="config.yaml")  # or from_yaml() for env only
adapter_cls = get_backend("ollama")          # -> OllamaBackendAdapter
assert adapter_cls is not None
assert adapter_cls.display_name() == "Ollama"
assert adapter_cls.supports_forward() is False   # generate-only

adapter = adapter_cls(OllamaBackendConfig.from_settings(settings))
assert adapter.config.base_url == "http://MACHINE_B:11434"
```

**Option B — construct the config directly:**

```python
from distllm.backends import get_backend
from distllm.backends.ollama_backend import OllamaBackendConfig

adapter_cls = get_backend("ollama")
config = OllamaBackendConfig(
    base_url="http://MACHINE_B:11434",       # a trailing "/" is stripped for you
    timeout_s=120.0,                          # optional
    keep_alive="5m",                          # optional
)
adapter = adapter_cls(config)
```

> Wiring: `hardware.preferred_backend: ollama` **is read at runtime** by
> `create_coordinator()` (`api/server_coordinator.py::_build_remote_backend`).
> It resolves the adapter via `select_backend(preferred_backend="ollama",
> require_forward=False)`, constructs `OllamaBackendAdapter(
> OllamaBackendConfig.from_settings(settings))`, probes it with
> `load_model()`, and passes it to `Coordinator(remote_backend=...)` — the
> engine then selects `RemoteHttpStrategy` for every request. Starting the API
> server with `preferred_backend: ollama` in `config.yaml`/env is therefore
> enough to route completions to the Ollama server at `ollama.base_url`. See
> [Step 7](#step-7--serve-through-coordinator-with-preferred_backend-ollama)
> and the gaps below.

To confirm the adapter is visible to the registry from the CLI, you can list
available backends (this checks only that `httpx` is installed, **not** that a
server is reachable):

```bash
distllm benchmark verify list-backends
```

It prints a line such as
`- ollama: Ollama v0.1.0 — Remote-HTTP adapter for an Ollama inference server.`

> Note: `distllm benchmark verify list-backends` / `distllm benchmark verify run`
> are the only CLI commands that touch the backend registry. The
> `--backend/-b` option on `benchmark verify run` does **not** make that command
> run through Ollama (see [NOT YET SUPPORTED](#not-yet-supported)).

### Step 4 — Probe the server with `load_model()`

```python
ok = adapter.load_model()          # model_name argument is ignored
assert ok is True
```

`load_model()` performs `GET {base_url}/api/tags` with a hard-coded 5-second
timeout and returns `True` if and only if the HTTP status is 200. Any exception
(connection refused, DNS failure, timeout) is swallowed and returns `False`.
It does **not** check that a specific model is installed — a typo in the model
name is only discovered at `generate()` time.

### Step 5 — Send a first completion

`generate()` is `async` and takes the Ollama model tag through the `model`
keyword argument (default `"llama3.2"`):

```python
import asyncio

result = asyncio.run(
    adapter.generate(
        "Why is the sky blue?",
        max_new_tokens=64,
        temperature=0.2,
        model="llama3.2",
    )
)
print(result["text"])
print(result["tokens"])   # Ollama's eval_count
```

Result shape: `{"text": str, "tokens": int}`. `max_new_tokens` maps to
Ollama's `options.num_predict`, `temperature` maps to `options.temperature`.

Streaming variant (sends `"stream": true` with the same payload shape as
`generate()`, including `keep_alive`):

```python
async def stream():
    async for token in adapter.generate_stream("Why is the sky blue?",
                                                max_new_tokens=64,
                                                model="llama3.2"):
        print(token, end="", flush=True)

asyncio.run(stream())
```

### Step 6 — Verify it routed to Ollama

Because the adapter has no other transport, a successful call proves the
request left through the Ollama native API. Concrete checks:

1. **Response content:** `result["text"]` is non-empty and `result["tokens"]`
   (`eval_count`) is > 0. If the server returned 200 without a `response`
   field, you would get `{"text": "", "tokens": 0}`.
2. **Server access log:** machine B's Ollama log shows `POST /api/generate`
   for your prompt (and `GET /api/tags` from `load_model()`).
3. **Negative test:** point `base_url` at an unreachable port and
   `load_model()` returns `False`; a model tag the server does not serve makes
   `generate()` raise `httpx.HTTPStatusError` (the adapter calls
   `resp.raise_for_status()`).
4. **Direct comparison:** repeat the curl from Step 2 with the same model tag;
   the model that answers there is the one the adapter is calling.

### Step 7 — Serve through the coordinator with `preferred_backend: ollama`

If `config.yaml` (or the env vars) carries `hardware.preferred_backend: ollama`
and `ollama.base_url` (Step 3), starting the API server wires the adapter into
the coordinator automatically:

```bash
# config.yaml has hardware.preferred_backend: ollama + ollama.base_url: http://MACHINE_B:11434
distllm-api --config config.yaml --host 0.0.0.0 --port 8000
# (equivalently: python -m distllm.api.server --config config.yaml --host 0.0.0.0 --port 8000)
```

Then every request path reaches the Ollama server:

```bash
curl -s http://localhost:8000/v1/completions -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2","prompt":"Say hello","max_tokens":32}'
# -> {"choices":[{"text":"<Ollama response>",...}]}  (POST /api/generate on MACHINE_B)

curl -s http://localhost:8000/v1/chat/completions -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2","messages":[{"role":"user","content":"hi"}],"max_tokens":32}'

curl -sN http://localhost:8000/v1/completions -H "Authorization: Bearer $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3.2","prompt":"hi","max_tokens":32,"stream":true}'
# SSE chunks delimited from Ollama's NDJSON stream
```

`model.name` (or `--model`) is the Ollama model tag that is sent to the
server — set it to the pulled tag (e.g. `llama3.2`); `create_coordinator`
passes `model_name` to the engine and `RemoteHttpStrategy` forwards it as the
adapter's `model` kwarg.

Under the hood (`api/server_coordinator.py`):

1. `_build_remote_backend(settings)` reads `settings.hardware.preferred_backend`.
   `auto` and forward-capable engines (`vllm`/`pytorch`/`llamacpp`) return
   `None` — the existing local/distributed paths are untouched.
2. For `ollama` it calls `select_backend(preferred_backend="ollama",
   require_forward=False)` and builds `OllamaBackendAdapter(
   OllamaBackendConfig.from_settings(settings))`. If the adapter cannot be
   selected it raises `ConfigError` (no silent fallback to another engine).
3. It probes `adapter.load_model()` (`GET /api/tags`) once at startup and logs
   reachability (not fatal — the server may start later).
4. `Coordinator(..., remote_backend=adapter)` → `InferenceEngine(remote_backend=adapter)`.
   `_select_strategy()` returns `RemoteHttpStrategy` for every request (above
   `local_partitioner` and any `spec_method` override). `Coordinator.start()`
   skips the HuggingFace tokenizer download for the remote path.
5. **Batch scheduler:** `RequestPipeline.generate_batch/generate_async` cannot
   drive a generate-only adapter and raise `BatchError`; `Coordinator.generate_async()`
   detects the remote backend and uses its background-thread path instead.
6. **Streaming:** `api/streaming.py::_generate_tokens` streams the adapter's
   NDJSON `generate_stream()` through the same SSE envelope as local serving.
7. **Readiness:** `/ready` (and `/v1/health/readiness`, `/readyz`) call the
   adapter's `load_model()` (in a worker thread) and return `503` when it is
   `False` (server unreachable / non-200). `/health` adds
   `"remote_backend": {"type": "OllamaBackendAdapter", "reachable": bool}` and
   reports `"degraded"` while unreachable.

To drive the coordinator from Python instead of config, pass the adapter
directly:

```python
from distllm.backends.ollama_backend import OllamaBackendAdapter, OllamaBackendConfig
from distllm.core.coordinator import Coordinator

adapter = OllamaBackendAdapter(OllamaBackendConfig(base_url="http://MACHINE_B:11434"))
coord = Coordinator(model_name="llama3.2", remote_backend=adapter)
print(coord.generate("Why is the sky blue?", max_new_tokens=64))
```

<a id="not-yet-supported"></a>
## Capability status (gaps)

Status of each "use Ollama" capability. Rows marked **SUPPORTED** are wired
in the code; **NOT YET SUPPORTED** rows do not exist — listed here so the
document does not invent them.

| Capability | Status | Evidence |
|---|---|---|
| Set `ollama.base_url` / `timeout_s` / `keep_alive` via `config.yaml` or env var | **SUPPORTED.** `OllamaSettings` section `ollama:` in `config.yaml` / `DISTLLM_OLLAMA__BASE_URL`, `DISTLLM_OLLAMA__TIMEOUT_S`, `DISTLLM_OLLAMA__KEEP_ALIVE`; build the adapter with `OllamaBackendConfig.from_settings(settings)`. | `config/_backends.py:84-107`; `config/settings.py:238`; `backends/ollama_backend.py:19-36` |
| `hardware.preferred_backend: ollama` accepted and honoured by the API server coordinator | **SUPPORTED.** `create_coordinator()` reads it, selects the adapter with `select_backend(preferred_backend="ollama", require_forward=False)`, builds it from `settings.ollama` and passes `remote_backend=` to `Coordinator`; the engine serves through `RemoteHttpStrategy`. (`distllm system run` / `distllm-coordinator` / `distllm system api` do not load settings into `create_coordinator`, so only the `distllm-api` / `python -m distllm.api.server` entry point honours it.) | `api/server_coordinator.py::_configured_preferred_backend`, `_build_remote_backend`; `core/coordinator_config.py` (`preferred_backend`, `ollama` fields); `core/inference_engine.py::_select_strategy` |
| CLI command to add an Ollama node / select it as a cluster backend | **NOT YET SUPPORTED.** No CLI command references `ollama` (the only CLI hit is `distllm model search --source ollama`, which searches the online ollama.com library catalogue and does not contact any Ollama server). `distllm-api --config config.yaml` (or `python -m distllm.api.server --config config.yaml`) with `preferred_backend: ollama` in config/env is the supported entry point. | `cli/main.py:653-702`; `models/catalog.py:189-233` |
| Coordinator routing completions to Ollama (single-node serving) | **SUPPORTED.** `api/server_coordinator.py::create_coordinator()` resolves the registry adapter when `hardware.preferred_backend == "ollama"` and passes it as `Coordinator(remote_backend=...)`; `InferenceEngine._select_strategy()` returns `RemoteHttpStrategy`, which bridges the async adapter to sync generate/stream. Streaming (`api/streaming.py`), `/v1/completions`, `/v1/chat/completions`, `/health`, `/ready` all handle the remote path. Pinned by [`tests/lint/test_backend_registry_separation.py`](../tests/lint/test_backend_registry_separation.py) (the coordinator factory is the only serving registry consumer). Integration design: [`docs/arch/ollama_registry_integration_design.md`](arch/ollama_registry_integration_design.md). | `api/server_coordinator.py::_build_remote_backend`; `core/strategies/remote_http.py`; `core/inference_engine.py::__init__/_select_strategy`; `api/streaming.py::_generate_tokens`; `api/routes/health.py::readiness_check` |
| Cluster **worker** layer-parallel use of Ollama (`distllm cluster join` / `forward()`) | **NOT YET SUPPORTED (and impossible as designed).** Ollama is generate-only (`supports_forward() is False`); `WorkerNode.load_model()` builds a `ModelPartitioner` directly and `select_backend()` never returns Ollama for the pipeline forward path. | `dist/worker.py:75,121-135,223`; `backends/protocol.py:261-279`; `backends/registry.py:489-511` |
| `distllm benchmark verify run --backend ollama` running through Ollama | **NOT YET SUPPORTED / ignored.** `select_backend(preferred_backend="ollama")` uses the default `require_forward=True`, which filters out generate-only backends and auto-selects another backend; `AccuracyVerifier` always uses `ModelPartitioner` and never reads `_backend_name`. | `cli/verify.py:41`; `verification/runner.py:74-91`; `backends/registry.py:489-511` |
| `select_backend()` auto-selecting Ollama with default args | **Never** — generate-only backends are filtered unless the caller passes `require_forward=False`. Explicitly requesting it with `require_forward=True` logs a warning and falls back to auto-select. | `backends/registry.py:489-511,627-643` |
| Health/readiness reporting while the server is down | **SUPPORTED at the coordinator level.** `/ready` and `/readyz` probe `adapter.load_model()` (in a worker thread) and return 503 when False; `/health` reports `status: "degraded"` and `remote_backend.reachable: false`. The adapter's own `health_check()` is still the base-class `True` (not overridden). | `api/routes/health.py::readiness_check`/`health_check`/`readyz`; `plugins/health_plugin.py::readiness`; `backends/protocol.py:210-217` |

## 4. Troubleshooting

All failure behavior below is the adapter's actual error handling.

| Symptom | Likely cause | What the code does | Fix |
|---|---|---|---|
| `load_model()` returns `False` | Ollama not running, wrong host/port, firewall, or non-200 response. | `httpx.get(f"{base_url}/api/tags", timeout=5.0)`; any exception caught → `False`; status ≠ 200 → `False`. Exception detail is swallowed. | From the DistLLM host run `curl http://MACHINE_B:11434/api/tags`. Check Ollama is bound to `0.0.0.0` (not only `127.0.0.1`), the port, and the firewall. Note `load_model()` timeout is hard-coded to 5 s and not configurable. |
| `load_model()` returns `False` but `curl` works | `base_url` includes a path prefix the server does not serve (e.g. `http://host:11434/ollama`), or points at the wrong scheme/port. (A trailing `/` is normalised away at construction, so it is not the cause.) | `base_url` is used as-is after `rstrip("/")`; paths are appended by f-string. | Use `base_url="http://MACHINE_B:11434"`. |
| `is_available()` is `False` | `httpx` is not importable. | `importlib.util.find_spec("httpx") is not None`. | `httpx>=0.27` is a core dependency — reinstall DistLLM in the same interpreter that runs your code. |
| `generate()` raises `httpx.HTTPStatusError` | Ollama answered non-2xx — e.g. the model tag is not installed (typo, or never pulled). `load_model()` does not validate the model name. | `resp.raise_for_status()` on the `model` you passed (default `llama3.2`). | On machine B run `ollama pull <tag>`; pass the exact tag via `model=...`. Check the response body with `curl` to read Ollama's error text. |
| `generate()` raises `httpx.HTTPStatusError` (any other non-2xx) or a connection error | Ollama server error or network drop mid-request. | `raise_for_status()` propagates; connection errors propagate (only `load_model()` swallows them). | Check machine B's Ollama log; re-run Step 2 curl. |
| `generate()` hangs then raises a timeout | Prompt too long / cold model load exceeds `timeout_s` (default 120 s). | `httpx.AsyncClient(timeout=config.timeout_s)` on the request. | Raise `timeout_s` in `OllamaBackendConfig`, or pre-warm the model (the `keep_alive` default `"5m"` keeps it resident between calls). |
| `generate_stream()` raises `json.JSONDecodeError` | The endpoint returned a non-JSON line (proxy HTML error page, wrong URL, or a non-Ollama server). | Each non-empty line is passed to `json.loads` with no guard. | Confirm `curl` Step 2 returns Ollama NDJSON with `"stream": true`; verify `base_url`. |
| Streaming answers are empty | The server's NDJSON lines do not contain a `response` field, or the call fell back to a non-streaming response. | `generate_stream` yields only `data.get("response", "")` when non-empty; a single non-streamed JSON object still yields its `response` once if present. | Compare with `curl ... "stream":true` on the same model. |
| `generate()` returns `{"text": "", "tokens": 0}` | Server returned 200 but the JSON lacked `response` / `eval_count`. | `.get(..., "")` / `.get(..., 0)` defaults. | Inspect the raw response with Step 2 curl; check you are talking to Ollama, not a proxy. |
| `forward()` raises `NotImplementedError: OllamaBackendAdapter is generate-only and does not support layer-level forward()` | You tried to use the Ollama adapter as a pipeline worker (`forward()` path). | `GenerateOnly.forward()` always raises; `supports_forward() is False`. | Expected — Ollama cannot do layer-level forward. Use `generate()` / `generate_stream()` only. |
| `select_backend(preferred_backend="ollama")` does not return Ollama | Default `require_forward=True` filters generate-only backends; a warning is logged and auto-select returns another backend. | `registry.py:489-511`. | Call `select_backend(preferred_backend="ollama", require_forward=False)` or `get_backend("ollama")` directly. |
| `distllm benchmark verify run --backend ollama` still runs on PyTorch | The verify runner ignores the backend for execution and uses `ModelPartitioner`. | `verification/runner.py:74-91`, `_backend_name` is never read. | Not supported — see [NOT YET SUPPORTED](#not-yet-supported). |
| `preferred_backend: ollama` in config/env does not change what runs | You started `distllm system run`, `distllm system api`, or `distllm-coordinator` (none loads `DistLLMSettings` into `create_coordinator`), or `local=True` was passed together with a non-remote path. | Only `create_coordinator(settings=...)` — used by `distllm-api` / `python -m distllm.api.server --config ...` — reads `settings.hardware.preferred_backend`. | Start the API server with the config (`distllm-api --config config.yaml`), or pass `Coordinator(model_name=..., remote_backend=adapter)` directly (Step 7). |
| `/ready` returns 503 `Remote backend 'OllamaBackendAdapter' is not reachable` | `load_model()` (`GET {base_url}/api/tags`) returned False — server down / wrong `ollama.base_url`. | `api/routes/health.py::readiness_check` probes `adapter.load_model()` in a thread; False → 503. | Fix connectivity (`curl http://MACHINE_B:11434/api/tags`), then retry — no restart needed. |
| `coordinator.generate()` raises `NetworkError: Remote backend request failed: ...` | The adapter raised an `httpx.HTTPError` (non-2xx from `/api/generate`, connection refused, timeout). | `RemoteHttpStrategy._wrap_error` wraps `httpx.HTTPError` as `NetworkError` with a remediation hint; the API renders it as a 500 with the message. | Check the model tag (`ollama pull <tag>`) and `ollama.base_url` / `timeout_s`. |
| `generate_batch()` / `RequestPipeline.generate_async()` raises `BatchError: ... not supported with a remote backend adapter` | The scheduler batch path decodes token ids with the local tokenizer and cannot drive a generate-only adapter. | `RequestPipeline._reject_remote_backend` raises `BatchError`. | Use `coordinator.generate()` (or `coordinator.generate_async()`, which falls back to the background-thread path). |
| Non-streaming `/v1/chat/completions` used to 503 `Tokenizer not loaded` on an Ollama coordinator | There is no local tokenizer (the model name is an Ollama tag). | Route now estimates prompt/completion token counts with `estimate_tokens_without_tokenizer` when a remote backend is configured. | Fixed; token counts in `usage` are approximations. |
| `distllm model search --source ollama` shows models but nothing works | That command reads the ollama.com library HTML page, not your local server. | `models/catalog.py:189-233` fetches `https://ollama.com/library`. | It is a catalogue search only; use Step 2 curl to check the real server. |

## 5. Limitations

- **Generate-only.** No `forward()`, no layer-level pipeline placement, no KV
  hand-off. `supports_forward()` is `False`.
- **Single-node coordinator backend only.** The API server honours
  `hardware.preferred_backend: ollama` (Step 7), but Ollama can never be a
  layer-parallel **worker** (`distllm cluster join`), and `distllm system run` /
  `distllm-coordinator` / `distllm system api` do not wire settings into the coordinator yet. Token
  counts/usage on the remote path are estimated (no local tokenizer), and
  `response_format` constraints / logprobs / structured-output masks are not
  applied to remote generations (the Ollama adapter does not accept token-level
  constraints).
- **No auth support.** `OllamaBackendConfig` has no API key / headers field;
  requests are sent without authentication.
- **`load_model()` ignores its `model_name` argument** and does not verify the
  model is installed; it only checks that `/api/tags` answers 200 (5 s
  hard-coded timeout). A missing model surfaces later as a non-2xx from
  `generate()`.
- **`health_check()` always reports healthy.** It is not overridden; the
  base-class default returns `True` regardless of server reachability.
- **Errors are swallowed in `load_model()`.** Any exception → `False`; no
  detail is logged, so the operator must use `curl` / logs to diagnose.
- **No retries, no concurrency limit, no batching.** Each `generate()` /
  `generate_stream()` opens a fresh `httpx.AsyncClient`; a non-2xx raises
  immediately.
- **Synchronous probe in an async world.** `load_model()` calls the blocking
  `httpx.get`; call it before starting an event loop or via a thread if that
  matters.
- **`shutdown()` is a no-op** (nothing to release for an HTTP client).
- **Default model tag is `llama3.2`** and must be installed on the Ollama
  server; pass `model=` to use a different tag.
- **`ollama` is not in the registry's protected built-in name set**
  (`registry.py:_BUILTIN_BACKEND_NAMES` omits `ollama` and `tgi`), so unlike
  the other built-ins its name is not reserved against plugin registration.
  (Not relevant to normal use; noted for completeness.)

## Source references

- Adapter: [`src/distllm/backends/ollama_backend.py`](../src/distllm/backends/ollama_backend.py)
  - `OllamaBackendConfig`: lines 13–17 (`base_url` 15, `timeout_s` 16, `keep_alive` 17);
    `from_settings` 19–36
  - `OllamaBackendAdapter(GenerateOnly)`: lines 38–44 (docstring), `__init__` 46–51
    (trailing-slash normalisation at 51)
  - `display_name` 55–57, `version` 59–61, `is_available` 63–77, `priority_for` 79–89
  - `load_model` 93–100, `shutdown` 102–104
  - `_build_payload` 113–127, `generate` 129–135, `generate_stream` 136–146
- Config surface: [`src/distllm/config/_backends.py`](../src/distllm/config/_backends.py)
  `OllamaSettings` 84–107; [`src/distllm/config/_hardware.py`](../src/distllm/config/_hardware.py)
  17, 36–42; [`src/distllm/config/settings.py`](../src/distllm/config/settings.py) 238;
  [`src/distllm/backends/config.py`](../src/distllm/backends/config.py) 46 (`ollama` dict)
- Capability split: [`src/distllm/backends/protocol.py`](../src/distllm/backends/protocol.py)
  - `supports_forward` default 81–94; `health_check` default 210–217;
    `GenerateOnly.supports_forward` 261–263; `GenerateOnly.forward` 268–279
- Registration: [`src/distllm/backends/__init__.py`](../src/distllm/backends/__init__.py)
  - `_OPTIONAL_ENGINE_SDKS["ollama"] = ""` 106; `("ollama_backend", "OllamaBackendAdapter", "ollama")` 171;
    `_register_builtins()` 178–226
- Registry / selection: [`src/distllm/backends/registry.py`](../src/distllm/backends/registry.py)
  - `_BUILTIN_BACKEND_NAMES` 68–81; `select` 463–540 (preferred-backend path 489–504,
    `require_forward` filter 510–511); `get_backend` 622–624; `select_backend` 627–643
- Config: [`src/distllm/config/_hardware.py`](../src/distllm/config/_hardware.py) 17, 36–42;
  [`src/distllm/config/_backends.py`](../src/distllm/config/_backends.py) 84–107 (`OllamaSettings`);
  [`src/distllm/config/settings.py`](../src/distllm/config/settings.py) 15, 238;
  [`src/distllm/backends/config.py`](../src/distllm/backends/config.py) 46
- CLI: [`src/distllm/cli/verify.py`](../src/distllm/cli/verify.py) 41, 99–115;
  [`src/distllm/cli/main.py`](../src/distllm/cli/main.py) 469, 480, 653–702
- Verification runner: [`src/distllm/verification/runner.py`](../src/distllm/verification/runner.py) 65, 72–91
- Worker (no registry usage): [`src/distllm/dist/worker.py`](../src/distllm/dist/worker.py) 75, 121–135, 223
- Model catalogue search: [`src/distllm/models/catalog.py`](../src/distllm/models/catalog.py) 26, 189–233
- httpx as core dependency: [`pyproject.toml`](../pyproject.toml) 57
- Existing tests: [`tests/backends/test_ollama_backend.py`](../tests/backends/test_ollama_backend.py),
  [`tests/backends/test_capability_split.py`](../tests/backends/test_capability_split.py) 96–108,
  [`tests/integrations/test_ollama_backend_smoke.py`](../tests/integrations/test_ollama_backend_smoke.py)
  (offline stub-server CI smoke test),
  [`tests/config/test_ollama_settings.py`](../tests/config/test_ollama_settings.py)
  (config section + `from_settings` wiring),
  [`tests/core/test_remote_http_strategy.py`](../tests/core/test_remote_http_strategy.py)
  (strategy seam unit tests + stub-server engine tests),
  [`tests/integrations/test_ollama_serving_e2e.py`](../tests/integrations/test_ollama_serving_e2e.py)
  (offline serving E2E: create_coordinator, /v1/completions, /v1/chat/completions,
  streaming, /ready, /health),
  [`tests/lint/test_backend_registry_separation.py`](../tests/lint/test_backend_registry_separation.py)
  (pins the NEW-3 seam: one serving registry consumer; see the design doc)
- Serving seam: [`src/distllm/core/strategies/remote_http.py`](../src/distllm/core/strategies/remote_http.py)
  (`RemoteHttpStrategy`, `get_remote_backend`); [`src/distllm/api/server_coordinator.py`](../src/distllm/api/server_coordinator.py)
  (`_configured_preferred_backend`, `_build_remote_backend`); [`src/distllm/core/coordinator_config.py`](../src/distllm/core/coordinator_config.py)
  (`preferred_backend`, `ollama`); [`src/distllm/api/streaming.py`](../src/distllm/api/streaming.py)
  (`_generate_tokens` remote branch); [`src/distllm/api/routes/health.py`](../src/distllm/api/routes/health.py)
  (`readiness_check`, `health_check`, `readyz`); [`src/distllm/core/request_pipeline.py`](../src/distllm/core/request_pipeline.py)
  (`_reject_remote_backend`)
- Integration design: [`docs/arch/ollama_registry_integration_design.md`](arch/ollama_registry_integration_design.md)
