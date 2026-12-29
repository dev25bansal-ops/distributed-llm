# Reproducible engineering demo

This runbook uses a pinned TinyStories checkpoint to demonstrate real layer
execution and the HTTP API. It is a correctness demonstration using multiple
processes on one computer. An investor presentation also needs an independently
reproduced hardware demonstration, a useful instruction model and pilot-user
evidence; those remain tracked in LAUNCH_READINESS.md.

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

## Verify the complete path

~~~sh
python scripts/verify_launch.py --revision 77f1b168e219585646439073245fe87e56b3023e
~~~

Require exit code zero and review .distllm/validation/launch/report.json.
The check uses a local API, followed by a coordinator with two independent
workers. It verifies authentication, readiness, text generation, SSE framing,
bundled Python SDK responses and matching greedy output between local and
distributed execution. It checks HTTP 503 during empty/partial startup and
worker loss, then verifies identical output after the worker restarts. Logs
identify the assigned layers and loaded checkpoint. The runner stops its
processes after the check, releasing the ports.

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

The loopback-only demonstration uses unencrypted gRPC via --insecure. The
worker listener binds all interfaces, so use an isolated development machine
or firewall its ports. Configure and verify TLS before a network deployment.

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
