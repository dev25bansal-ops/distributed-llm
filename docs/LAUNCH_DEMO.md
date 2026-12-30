# Reproducible engineering demo

This runbook covers a small instruction-model demo and a TinyStories
correctness check. Both use multiple processes on one computer. Independent
hardware validation, workload quality and pilot-user evidence remain tracked
in LAUNCH_READINESS.md.

## Prerequisites

Use Python 3.11, a virtual environment, and this checkout. Install:

~~~sh
python -m pip install -e ".[cli,self-hosted]"
~~~

The recorded Windows CPU validation uses Torch 2.16.0+cpu and Transformers
5.13.1. To select those dependencies explicitly in a fresh environment:

~~~sh
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[cli,self-hosted]" transformers==5.13.1 torch==2.16.0
python -m pip check
~~~

The first inference run downloads the ungated checkpoint. For an offline
presentation, run the check online first, keep the same HF_HOME, and add
--offline to the verification command. Do not change the checkpoint revision
between recording evidence and presenting it.

## Start the instruction-model demo

With Node.js 24 installed, run from the checkout:

~~~sh
npm ci --prefix tauri
python scripts/build_demo_ui.py
python scripts/run_demo.py --built-ui tauri/dist
~~~

The launcher uses SmolLM2-135M-Instruct at revision
12fd25f77366fa6b3b4b768ec3050bf629380bac. Its two CPU workers own layers 0–14
and 15–29. It waits for complete inference readiness, then prints the API and
browser addresses. The built client uses /app/ on the API's port; no Vite
process runs during the demo. Node.js is needed for the build step. Keep the
build directory and Python installation to run it later.
Copy the credential from .distllm/demo/api-key into browser
Settings and leave API Endpoint empty. Keep that credential out of recordings.
Click Save Settings and wait for Connected to coordinator. A wrong key shows
a connection error; correct it and save again to reconnect immediately.
The key is removed when the launcher stops.

In Chat, clear System Prompt, set Temperature to 0 and Max Tokens to 32, and
send: What is the capital of France? Answer in one sentence.
The expected answer is: The capital of France is Paris.

For a personal/shared-chat walkthrough, use [Team accounts](TEAM_ACCOUNTS.md).
Create an initial admin person in Settings, sign in with its invitation, and
create an owner-only conversation in Chat. Use a second browser profile for
a member, then demonstrate explicit viewer/editor sharing. Demo accounts and
histories are deleted when the launcher stops. Ordinary service-key chat stays
in tab memory; old unowned localStorage history is not imported.

Stop with Ctrl+C. Add --offline after caching the checkpoint. Use --local to
run one full model process, or --api-port 0 if another application uses port
8000. Use --ui for the development frontend on port 1420 instead of --built-ui;
that mode requires Node.js, installed frontend dependencies and an available
port 1420. Process logs and a
session.json status record are saved under .distllm/demo/. An existing
credential file blocks reuse of that output directory; choose a fresh
--output directory after an interrupted session.

Use the [workload evaluation guide](EVALUATION.md) to run JSONL examples,
save per-question predictions and apply an explicit acceptance threshold.
The included support-triage rows are fictional; a customer workload still
requires representative data and agreed criteria.

The launcher binds its API and RPC
listeners to loopback and uses random cluster keys. Its gRPC connections are
unencrypted. [TLS verification and configuration](TLS_DEPLOYMENT.md) cover a
separate HTTPS and worker-TLS path. Dense safetensors workers selectively load
their assigned layers from single-file and sharded checkpoints. Nonlayer
tensors are included to preserve tied weights. Unsupported formats and
quantized requests use the full-loader fallback. This demo does not establish
larger-model capacity.

The launcher opens a focused demo navigation with Chat, Cluster and Settings.
Cluster shows each worker ID, layer range and reported health. The regular
frontend navigation remains available when running npm run dev directly.

To verify built assets, fresh API-key entry, authentication recovery and real
instruction-model streaming through the API listener:

~~~sh
python scripts/verify_launch_ui.py --built-ui --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --layers 30 --max-tokens 32 --prompt "What is the capital of France? Answer in one sentence." --expected-text "The capital of France is Paris."
~~~

The optional API flag --ui-dir points to a trusted build directory and serves
it publicly at /app/. Build assets with base /app/ and configure
DISTLLM_CSRF_ALLOWED_ORIGINS with the API's exact browser origin when running
the API directly; the demo launcher sets its loopback origin. Model and admin
requests continue to require API keys. Network hosting and reverse-proxy
deployment have separate validation gates.

## Extended CPU load probe

After the short correctness check passes, run:

~~~sh
python scripts/verify_launch_load.py --offline --tls --revision 77f1b168e219585646439073245fe87e56b3023e --output .distllm/validation/load
~~~

This runs four clients mixing JSON and SSE for three minutes in each mode,
using distinct seeds to bypass response deduplication. It checks greedy
output, response IDs, readiness and a fresh request afterward. It samples
each owned process and its descendants once per second and fails if an
owned tree's sampled RSS grows more than 256 MiB from its warmed baseline.
RSS sums can count shared pages more than once and miss short allocation
peaks. The probe does not enforce a runtime memory limit or establish
long-term leak absence, large-model capacity or production throughput.
See extended-load.json in each mode's output directory.

To sample the owned coordinator/worker process trees from startup through
the same probe, evaluation, restart and shutdown, use:

~~~sh
python scripts/verify_launch_resources.py --mode distributed --device cuda:0 --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --layers 24 --max-tokens 32 --prompt "What is the capital of France? Answer in one sentence." --offline --tls --evaluation --evaluation-workload examples/evaluation/support-triage.jsonl --output .distllm/validation/gpu-resources
~~~

This requires a CUDA environment and cached weights. The additional
whole-run-memory.json samples owned server RSS every 0.2 seconds; the
verifier/client process is excluded. Shared pages may be counted repeatedly
and sampling can miss brief simultaneous peaks. Observed OS peaks for
individual processes occur at different times and must not be added as
a simultaneous peak. See [the installed Qwen probe](validation/launch-gpu-resources.json).

## Single-GPU validation

The clean Windows CUDA check uses Torch 2.14.1+cu130, Transformers 5.13.1 and
an RTX 5060 Laptop GPU. In a separate virtual environment:

~~~sh
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -e ".[cli,self-hosted]" transformers==5.13.1
python -m pip check
python scripts/verify_launch.py --device cuda:0 --reliability --access-control --revision 77f1b168e219585646439073245fe87e56b3023e
~~~

Both workers share the first visible physical GPU. The runner uses float32
and a tiny checkpoint to establish correctness. CPU and CUDA greedy output
agree in the recorded run. A later installed-wheel check also passes
SmolLM2-135M-Instruct locally and through two workers sharing that GPU,
with HTTPS/worker TLS, JSON/SSE/SDK equivalence and restart. Its greedy
answer matches CPU. See [the instruction GPU record](validation/launch-gpu-instruction.json).
The browser UI was not part of that GPU check.

## Observe stage-loading memory

Run each stage in a fresh process and save its whole-process peak resident
memory, retained tensor storage and loading duration:

~~~sh
python scripts/verify_model_loading.py --model Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --layers 24 --offline --output .distllm/validation/model-loading
~~~

Use the same cache as the demo. Omit --offline for the initial download or
provide --cache-dir for an existing Hub cache. The verifier refuses to report
a successful selective measurement if the loader falls back. Add
--compare-full-extraction to also measure the legacy complete-checkpoint
loading path; that option requires enough memory for the full model.

Cases run sequentially on one computer. OS peak RSS includes imports.
Single observations do not establish concurrent capacity or a memory bound,
and timings depend on cache state and run order. See
[the loading record](validation/launch-selective-loading.json) for results.

## Verify the complete path

~~~sh
python scripts/verify_launch.py --reliability --access-control --revision 77f1b168e219585646439073245fe87e56b3023e
~~~

Require exit code zero and review .distllm/validation/launch/report.json.
The check uses a local API, followed by a coordinator with two independent
workers. It verifies authentication, readiness, text generation, SSE framing,
bundled Python SDK responses and matching greedy output between local and
distributed execution. It checks HTTP 503 during empty/partial startup and
worker loss, then verifies identical output after the worker restarts. Logs
identify the assigned layers and loaded checkpoint. The runner stops its
processes after the check, releasing the ports. Worker RPCs reject missing
and incorrect cluster keys. The --reliability option also checks eight mixed
JSON/SSE requests with four clients, distinct response IDs, six early stream
disconnects and a successful fresh request after cleanup. This is a short
reliability smoke, with resource snapshots, rather than a capacity benchmark.
The --access-control option checks all six API roles against model listing,
node listing and both completion routes, including JSON and SSE. Admin,
model-admin and inference-only keys can request inference; user-admin,
auditor and read-only keys receive 403 before a stream opens.

Record the Git commit, Python and dependency versions, checkpoint SHA, hardware,
worker topology and report with any demonstration. The report records CPU
processes on one host as its scope. Treat its timings as measurements of that
run, not comparative performance claims.

## Run a cluster for an interactive client

From the repository root, create a session key for HTTP and a separate key
for worker RPCs. In PowerShell:

~~~powershell
$env:API_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:DISTLLM_CLUSTER_KEY = python -c "import secrets; print(secrets.token_urlsafe(32))"
$env:DISTLLM_MODEL_REVISION = '77f1b168e219585646439073245fe87e56b3023e'
$env:DISTLLM_API_PORT = '8000'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
~~~

Use the same environment values in each terminal below. Generated keys are
private credentials; keep them out of recordings, Git and shared reports.
On Bash, use export NAME=value for these environment variables, as shown
in README.md. Keep the ports available or change them consistently.

Terminal 1 starts the coordinator:

~~~sh
distllm-api --config examples/launch/config.yaml --host 127.0.0.1 --port 8000 --coordinator-port 50050
~~~

Terminal 2 starts the first worker:

~~~sh
python -m distllm.dist.worker --config examples/launch/config.yaml --node-id demo-0 --model roneneldan/TinyStories-1M --start-layer 0 --end-layer 3 --total-layers 8 --device cpu --dtype float32 --port 50051 --coordinator-host 127.0.0.1 --coordinator-port 50050 --insecure
~~~

Terminal 3 starts the second worker:

~~~sh
python -m distllm.dist.worker --config examples/launch/config.yaml --node-id demo-1 --model roneneldan/TinyStories-1M --start-layer 4 --end-layer 7 --total-layers 8 --device cpu --dtype float32 --port 50052 --coordinator-host 127.0.0.1 --coordinator-port 50050 --insecure
~~~

The loopback-only demonstration uses unencrypted gRPC via --insecure. Workers
bind to 127.0.0.1 by default. For remote peers, explicitly set --host to the
intended reachable interface and configure and verify TLS.

In a client terminal, check readiness and send a request. PowerShell:

~~~powershell
$headers = @{ Authorization = "Bearer $env:API_KEY" }
Invoke-RestMethod http://127.0.0.1:8000/ready -Headers $headers
Invoke-RestMethod http://127.0.0.1:8000/admin/v1/nodes -Headers $headers
$body = @{
    model = 'roneneldan/TinyStories-1M'
    messages = @(@{ role = 'user'; content = 'Once upon a time' })
    max_tokens = 32
    temperature = 0
} | ConvertTo-Json -Depth 4
Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -Headers $headers -ContentType application/json -Body $body
~~~

Wait for both workers to be healthy and /ready to return ready before sending
inference. The model continues stories; it is not trained as an assistant.
The README contains an equivalent curl request and streaming instructions.

For a Python client, keep the same API_KEY and run:

~~~sh
python examples/launch/client.py
~~~

This uses the bundled DistLLMClientSync and prints real streamed text. The
verification runner also compares SDK JSON and streaming responses with raw
HTTP output. The standalone distllm-sdk distribution has a separate release
and validation path.

Stop the workers and API with Ctrl+C when finished. Never leave a demo cluster
running with credentials copied into shared terminals.

## Verify the browser demo

Install Node.js 24 and the frontend's locked dependencies from the repository
root:

~~~sh
npm ci --prefix tauri
npm exec --prefix tauri -- playwright install chromium
python scripts/verify_launch_ui.py
~~~

This builds the UI, starts an isolated coordinator and two CPU workers, opens
a headless browser, and sends a real streamed request. It checks the model,
zero temperature, an omitted empty system prompt, exact UI/HTTP output equality,
and a two-worker cluster display. It saves chat.png, cluster.png and report.json
under .distllm/validation/ui and stops its processes. Port 1420 must be free.
Use --offline with the cached checkpoint, or --browser-channel chrome to use
an installed Chrome instead of the Playwright-managed browser.

For an interactive presentation, leave the cluster from the preceding section
running and start the browser frontend:

~~~sh
npm run dev --prefix tauri
~~~

Open http://localhost:1420. In Settings, enter the same HTTP API key and leave
the API endpoint empty to use the local development proxy. Select Chat, open
its settings, clear System Prompt, set Temperature to 0 and Max Tokens to 16,
then send Once upon a time. The recorded continuation is:

~~~text
, there was a little girl named Lily. She loved to play outside and explore
~~~

The browser check covers this development-proxy flow. A production web
deployment, the desktop binary and the other navigation features need their
own validation before presentation as supported product features.

## Presentation boundaries

Show an actual request, the generated continuation, both worker assignments,
and the saved validation report. Explain the layer flow and the intended user
problem. Keep supported behavior separate from the roadmap: this demonstration
does not measure GPU pooling, maximum model size, internet latency, automatic
recovery or production throughput. Use the launch checklist to decide the next
evidence to collect before making those claims.
Use the [three-minute presentation script](demo-script.md) for a narrative
that matches the available single-computer setup.
