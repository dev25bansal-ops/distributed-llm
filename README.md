# DistLLM

Run language model inference on your own hardware, with an HTTP coordinator
and workers that execute assigned model layers. Applications use a shared
chat-completions endpoint while DistLLM routes computation through the workers.

DistLLM is an early engineering project. The launch branch is being validated
against real checkpoint inference, installable packages and independent worker
processes. See [launch readiness](docs/LAUNCH_READINESS.md) for the evidence and
remaining work before a public launch.

The intended product combines laptop GPUs for jobs that exceed one device,
with private conversations, explicit shared chats and API access. See the
[product roadmap](docs/PRODUCT_ROADMAP.md) for the proposed scope and
[privacy model](docs/PRIVACY_MODEL.md) for trust boundaries. The current
preview uses one physical computer; ordinary worker execution requires
trust in the administrators of participating machines.
Admin-managed [API keys](docs/API_KEYS.md) now use durable verification
storage by default in the server, with optional expiry and restart-safe
revocation. Invite-only [team accounts](docs/TEAM_ACCOUNTS.md) add personal
server histories and explicit viewer/editor sharing. Identity administrators
control replacement invitations and must also be trusted. Member-owned keys,
workspace/model scopes and encrypted history storage remain open work.

## Start with a reproducible check

Use Python 3.11 in a virtual environment. From this checkout:

```sh
python -m pip install -e ".[cli,self-hosted]"
python scripts/verify_launch.py --reliability --access-control --revision 77f1b168e219585646439073245fe87e56b3023e
```

The runner loads the small, ungated `roneneldan/TinyStories-1M` checkpoint. It
starts a local API, then an API with two independent CPU workers holding layers
0–3 and 4–7. It checks authentication, readiness, JSON and streaming responses,
and agreement of greedy output across both modes and the bundled Python SDK.
It checks unavailable responses for missing workers and recovery after a
worker restart, the six API roles, concurrent request isolation and early
stream-disconnect cleanup. It saves logs and a machine
readable report in `.distllm/validation/launch/`, and stops its processes on exit.

The first run downloads model files. Set `HF_HOME` to a cache and add `--offline`
for subsequent runs without network access. The self-hosted dependencies include
PyTorch and Transformers; allow space for their installation.

To reproduce the CPU runtime used for launch validation, install
torch==2.16.0 from the PyTorch CPU wheel index first, then install this
checkout with transformers==5.13.1. The complete commands are in the runbook.

TinyStories is a story-completion model. Use this flow to check installation and
inference correctness. Chat quality, large-model capacity, multiple physical
devices, GPU configurations and production concurrency have separate validation
gates.

## Try the instruction-model demo

After installing the Python extras above and Node.js 24:

```sh
npm ci --prefix tauri
python scripts/build_demo_ui.py
python scripts/run_demo.py --built-ui tauri/dist
```

This starts SmolLM2-135M-Instruct, a coordinator, two CPU layer workers and the
browser frontend on one computer. Open the browser URL printed by the launcher
(normally http://127.0.0.1:8000/app/). Copy the temporary
credential from `.distllm/demo/api-key` into Settings and leave API Endpoint
empty. Save Settings to connect. In Chat's generation settings, clear System
Prompt, set Temperature to 0 and Max Tokens to 32. Ask: What is the capital of
France? Answer in one sentence.

The launcher waits for inference readiness and keeps its processes running
until Ctrl+C, then stops them and removes the temporary credential. Add
`--offline` after the model has been cached, or `--local` to run one complete
model process. The runbook describes the validated CUDA environment and demo
limits. This small instruction model is an integration example; it is not a
general assistant quality benchmark.
The built client is served by Python; Node.js is needed to build it. The
development frontend remains available with `python scripts/run_demo.py --ui`.

To demonstrate personal and shared conversations, follow the
[team walkthrough](docs/TEAM_ACCOUNTS.md) with two browser profiles. Create
your first person as an Admin before personal sign-in clears the saved
service key. Demo accounts and histories are temporary and removed at shutdown.

## Keep a local API running

Create API and cluster keys, pin the checkpoint, and start the server. In Bash:

```sh
export API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DISTLLM_CLUSTER_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DISTLLM_MODEL_REVISION=77f1b168e219585646439073245fe87e56b3023e
distllm-api --model roneneldan/TinyStories-1M --local --dtype float32 --host 127.0.0.1 --port 8000
```

In PowerShell, set the same environment variables with `$env:NAME = 'value'`
or use the [demo runbook](docs/LAUNCH_DEMO.md). Keep your generated keys private.
The API binds to loopback in this example.

From a second terminal with the same `API_KEY`:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"roneneldan/TinyStories-1M","messages":[{"role":"user","content":"Once upon a time"}],"max_tokens":32,"temperature":0}'
```

Set `"stream": true` in the request body for server-sent events. Use
`/health` for liveness and `/ready` for inference readiness. The
`/v1/models` endpoint lists models and requires API credentials.

## Architecture

```text
Application → HTTP API → Coordinator → Worker 1 → Worker 2 → … → Final logits
                                          │          │
                                      Layers 0–3  Layers 4–7
```

The coordinator tokenizes requests, routes activations in layer order, and
samples generated tokens. Workers load their assigned layers and expose gRPC
forward-pass and health endpoints. A local execution path loads the whole model
in the API process.

Layer partitioning is intended to make larger models fit across devices.
Available memory, model architecture, checkpoint format and network latency
affect feasibility. A loader can fall back to loading a full checkpoint before
extracting a subset, so startup memory can exceed the retained layer footprint.
Pipeline execution needs a complete, healthy layer assignment.

Decode retains the full prefix when any stage lacks reusable KV state. This
preserves context but recomputes earlier tokens, so latency grows with context.
The current synchronous worker transport does not retain returned KV state;
incremental distributed decoding remains a performance gate for launch.

## Project scope

The code contains discovery, partitioning, recovery, scheduling, backend adapters
and observability components. Their presence does not establish that every
combination is supported for launch. A deployment should use a configuration
with recorded runtime evidence.

The initial validation target is Python 3.11, authenticated HTTP, authenticated
worker RPCs, a pinned checkpoint, and CPU processes on one host. The launch
checklist tracks GPU tests, independent machines, TLS, load, failure recovery,
supported clients and a user-facing demo. Performance and capacity claims need
measurements for the hardware and model being presented.

## Development

```sh
python -m pip install -e ".[dev,cli,self-hosted]"
python -m pytest tests/api/test_server_entrypoint_lifecycle.py tests/api/test_streaming_cost_leak.py tests/dist/test_pipeline_health_rpc.py -q
```

Generated gRPC modules are committed, so a fresh checkout imports without
running a code generator. After changing `proto/node.proto`:

```sh
python -m pip install grpcio-tools==1.85.1
python scripts/generate_proto.py
python scripts/generate_proto.py --check
```

CI also builds a wheel through the source distribution and exercises real
inference from the installed package. Check the workflow results for the exact
revision before relying on them.

## Documentation

- [Launch readiness](docs/LAUNCH_READINESS.md)
- [Demo runbook](docs/LAUNCH_DEMO.md)
- [Team accounts and sharing](docs/TEAM_ACCOUNTS.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Deployment](DEPLOYMENT.md)
- [API reference](docs/api.md)
- [Contributing](CONTRIBUTING.md)

## License

[Apache 2.0](LICENSE). Model checkpoints have their own licenses.
