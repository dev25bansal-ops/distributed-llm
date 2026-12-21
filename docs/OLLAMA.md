# Ollama Backend

> **Status: adapter-only (not wired into cluster request routing).**
> `OllamaBackendAdapter` is a registered DistLLM backend under the name `ollama`,
> but in the current tree it is reachable only from Python code
> (`distllm.backends.get_backend("ollama")`). There is no CLI command, no
> configuration key, and no environment variable that selects it, and neither
> the coordinator nor the cluster worker consults the backend registry yet.
> See [NOT YET SUPPORTED](#not-yet-supported) for the exact gaps. Every claim
> below is taken from source; line references are in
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
| `base_url` | `http://localhost:11434` | Ollama server origin. A trailing `/` is stripped when the adapter is constructed, so `http://host:11434/` works the same as `http://host:11434`. | `ollama_backend.py:15,32` |
| `timeout_s` | `120.0` | Timeout passed to `httpx.AsyncClient` for `generate()` / `generate_stream()`. | `ollama_backend.py:16,112,119` |
| `keep_alive` | `"5m"` | Value sent as the `keep_alive` field of the `/api/generate` request body (both streaming and non-streaming). | `ollama_backend.py:17,107` |

`OllamaBackendAdapter.__init__(config: OllamaBackendConfig | None = None)`
takes one optional config object; with no argument it uses the defaults above.
There is no environment variable, YAML key, or config-file entry for any of
these fields — `DistLLMSettings` has no `ollama` section (its only backend
sections are `vllm`, `llamacpp`, and `hardware.preferred_backend`).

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

There is no CLI/config step to register the adapter — it is already
registered on import. Select it by name and point it at machine B:

```python
from distllm.backends import get_backend
from distllm.backends.ollama_backend import OllamaBackendConfig

adapter_cls = get_backend("ollama")          # -> OllamaBackendAdapter
assert adapter_cls is not None
assert adapter_cls.display_name() == "Ollama"
assert adapter_cls.supports_forward() is False   # generate-only

config = OllamaBackendConfig(
    base_url="http://MACHINE_B:11434",       # a trailing "/" is stripped for you
    timeout_s=120.0,                          # optional
    keep_alive="5m",                          # optional
)
adapter = adapter_cls(config)
```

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

## NOT YET SUPPORTED

These are the steps a "use Ollama as a cluster worker backend" workflow would
need. None of them exist in the code today — they are listed here so the
document does not invent them.

| Capability | Status | Evidence |
|---|---|---|
| Select `ollama` via `config.yaml` / `DISTLLM_*` env var | **NOT YET SUPPORTED.** `HardwareSettings.preferred_backend` only accepts `{"auto", "vllm", "pytorch", "llamacpp"}`; setting it to `ollama` fails validation. `DistLLMSettings` has no `ollama` section. | `config/_hardware.py:17,36-42`; `config/settings.py:183-238` |
| Set Ollama `base_url` / `timeout_s` / `keep_alive` via env var or config file | **NOT YET SUPPORTED.** Only the Python `OllamaBackendConfig` dataclass carries them. | `backends/ollama_backend.py:13-17` |
| CLI command to add an Ollama node / select it as a cluster backend | **NOT YET SUPPORTED.** No CLI command references `ollama` (the only CLI hit is `distllm model search --source ollama`, which searches the online ollama.com library catalogue and does not contact any Ollama server). | `cli/main.py:653-702`; `models/catalog.py:189-233` |
| Coordinator / worker routing completions to Ollama | **NOT YET SUPPORTED.** No module in `dist/` or `core/` calls `get_backend`/`BackendRegistry`; `WorkerNode.load_model()` builds a `ModelPartitioner` directly. (The cloud scaffold `distllm.cloud.worker_agent.collect_capabilities()` lists registered backend names, including `ollama`, as worker metadata only — it does not route completions.) | `dist/worker.py:75,121-135,223`; `cloud/worker_agent.py:195-201` |
| `distllm benchmark verify run --backend ollama` running through Ollama | **NOT YET SUPPORTED / ignored.** `select_backend(preferred_backend="ollama")` uses the default `require_forward=True`, which filters out generate-only backends and auto-selects another backend; `AccuracyVerifier` always uses `ModelPartitioner` and never reads `_backend_name`. | `cli/verify.py:41`; `verification/runner.py:74-91`; `backends/registry.py:489-511` |
| `select_backend()` auto-selecting Ollama with default args | **Never** — generate-only backends are filtered unless the caller passes `require_forward=False`. Explicitly requesting it with `require_forward=True` logs a warning and falls back to auto-select. | `backends/registry.py:489-511,627-643` |
| Health reporting while the server is down | **NOT SUPPORTED.** `health_check()` is not overridden, so the inherited implementation always returns `True`. Use `load_model()` as the real probe. | `backends/protocol.py:210-217` (no override in `ollama_backend.py`) |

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
| `hardware.preferred_backend: ollama` rejected at config validation | Validator only allows `auto`, `vllm`, `pytorch`, `llamacpp`. | `config/_hardware.py:36-42` raises `ValueError`. | Not supported — configure the adapter in Python (Step 3). |
| `distllm model search --source ollama` shows models but nothing works | That command reads the ollama.com library HTML page, not your local server. | `models/catalog.py:189-233` fetches `https://ollama.com/library`. | It is a catalogue search only; use Step 2 curl to check the real server. |

## 5. Limitations

- **Generate-only.** No `forward()`, no layer-level pipeline placement, no KV
  hand-off. `supports_forward()` is `False`.
- **Not connected to cluster routing.** The registry adapter exists, but the
  coordinator/worker path (`distllm cluster start/join`, API server) does not
  use the backend registry; there is no configuration, CLI, or environment
  variable that makes an Ollama server serve DistLLM cluster requests.
- **No configuration-file support.** `base_url`, `timeout_s`, `keep_alive` are
  Python-only (`OllamaBackendConfig`); `hardware.preferred_backend` rejects
  `ollama`; `BackendConfig` (`backends/config.py`) has no `ollama` field.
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
  - `OllamaBackendConfig`: lines 13–17 (`base_url` 15, `timeout_s` 16, `keep_alive` 17)
  - `OllamaBackendAdapter(GenerateOnly)`: lines 19–25 (docstring), `__init__` 27–32
    (trailing-slash normalisation at 32)
  - `display_name` 36–38, `version` 40–42, `is_available` 44–58, `priority_for` 60–70
  - `load_model` 74–81, `shutdown` 83–85
  - `_build_payload` 94–108, `generate` 110–116, `generate_stream` 117–127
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
  [`src/distllm/config/settings.py`](../src/distllm/config/settings.py) 183–238;
  [`src/distllm/backends/config.py`](../src/distllm/backends/config.py) 40–44
- CLI: [`src/distllm/cli/verify.py`](../src/distllm/cli/verify.py) 41, 99–115;
  [`src/distllm/cli/main.py`](../src/distllm/cli/main.py) 469, 480, 653–702
- Verification runner: [`src/distllm/verification/runner.py`](../src/distllm/verification/runner.py) 65, 72–91
- Worker (no registry usage): [`src/distllm/dist/worker.py`](../src/distllm/dist/worker.py) 75, 121–135, 223
- Model catalogue search: [`src/distllm/models/catalog.py`](../src/distllm/models/catalog.py) 26, 189–233
- httpx as core dependency: [`pyproject.toml`](../pyproject.toml) 57
- Existing tests: [`tests/backends/test_ollama_backend.py`](../tests/backends/test_ollama_backend.py),
  [`tests/backends/test_capability_split.py`](../tests/backends/test_capability_split.py) 96–108,
  [`tests/integrations/test_ollama_backend_smoke.py`](../tests/integrations/test_ollama_backend_smoke.py)
  (offline stub-server CI smoke test)
