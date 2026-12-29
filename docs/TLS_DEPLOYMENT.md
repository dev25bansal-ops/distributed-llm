# TLS for the serving path

The browser demo runs on loopback. For a network pilot, configure HTTPS for
the API and TLS for worker RPCs. The instructions below describe server
authentication with an organization-managed CA and separate HTTP and cluster
keys. Certificate hostnames must cover the addresses the clients actually use.

## Repeat the automated check

From the launch checkout, with the CLI and self-hosted extras installed:

~~~sh
python -m pip install "cryptography>=41.0"
python scripts/verify_launch.py --tls --reliability --access-control --revision 77f1b168e219585646439073245fe87e56b3023e
~~~

This creates a one-day test CA and certificates in a temporary directory,
runs real local and two-worker inference, and removes the private material
on exit. It checks HTTPS trust and hostname validation, authenticated worker
TLS, rejection of plaintext and untrusted worker connections, JSON/SSE/SDK
equivalence, permissions, disconnect cleanup and restart. It also inspects
the owned listeners to require loopback binding. The generated PKI is only
for this check. Use your organization's certificate management for a pilot.

Add --offline after caching the checkpoint. Read report.json and the process
logs under .distllm/validation/launch/. A failed assertion or process produces
a nonzero exit status. The committed validation record states the tested
hardware, package hashes and limits.

## Configure the API and workers

Provide API_KEY and DISTLLM_CLUSTER_KEY through the environment of the API
and worker processes. Pin the model through DISTLLM_MODEL_REVISION. See the
[demo runbook](LAUNCH_DEMO.md) for key generation and checkpoint selection.

Create a configuration file using existing certificate files:

~~~yaml
nodes: []
coordinator:
  host: 127.0.0.1
  api_port: 8000
  port: 50050
tls:
  enabled: true
  cert_file: /absolute/path/api-cert.pem
  key_file: /absolute/path/api-key.pem
  ca_cert_file: /absolute/path/cluster-ca.pem
~~~

The API validates its certificate/key before loading a model or starting
coordinator services. The same configuration enables worker-pipeline TLS and
CA verification for forward RPCs and health probes. Start the API:

~~~sh
python -m distllm.api.server --config cluster-tls.yaml --model HuggingFaceTB/SmolLM2-135M-Instruct --dtype float32
~~~

Start each worker with its own server certificate and the same cluster CA:

~~~sh
python -m distllm.dist.worker --node-id worker-0 --model HuggingFaceTB/SmolLM2-135M-Instruct --start-layer 0 --end-layer 14 --total-layers 30 --device cpu --dtype float32 --host 127.0.0.1 --port 50051 --coordinator-host 127.0.0.1 --coordinator-api-url https://127.0.0.1:8000 --tls-cert /absolute/path/worker-cert.pem --tls-key /absolute/path/worker-key.pem --tls-ca /absolute/path/cluster-ca.pem
~~~

Use another port and layers 15–29 for worker-1. The explicit coordinator API
origin separates its HTTP(S) address from the worker's gRPC TLS setting.
DISTLLM_COORDINATOR_API_URL supplies the same value through the environment.
It accepts an origin with an optional port, without credentials or a path.

For a network pilot, replace loopback addresses with the intended private
interfaces and matching certificate names. Workers bind to 127.0.0.1 by
default; set --host explicitly to an interface the coordinator can reach.
Each worker advertises that address. An explicitly selected wildcard bind
discovers an address toward the coordinator. Restrict the API and RPC ports
to intended clients. Multi-machine
routing and certificate distribution still require an independent pilot.

The Python client can use the private CA through its transport:

~~~python
import os
import ssl
import httpx
from distllm.sdk import DistLLMClientSync

context = ssl.create_default_context(cafile="/absolute/path/cluster-ca.pem")
with DistLLMClientSync(
    base_url="https://127.0.0.1:8000",
    api_key=os.environ["API_KEY"],
    transport=httpx.HTTPTransport(verify=context),
) as client:
    answer = client.chat_completions(
        model="HuggingFaceTB/SmolLM2-135M-Instruct",
        messages=[{"role": "user", "content": "What is the capital of France?"}],
        temperature=0, max_tokens=32,
    )
    print(answer.choices[0].message.content)
~~~

## Validation boundary

The model check uses server-authenticated TLS plus shared keys. Both HTTP and
gRPC listeners enforce require_client_cert when configured; transport tests
exercise gRPC client-certificate acceptance and refusal. End-to-end worker and
pipeline client-certificate provisioning remains unverified. Certificate
rotation, revocation and independent network deployment remain launch gates.
The separate loopback reverse-proxy check below covers an additional serving
path; it does not certify public hosting or certificate lifecycle operations.

## Verify a real HTTPS reverse proxy

Provide an existing Caddy 2.10.2 executable from its official release. The
verification runner does not download or install it. The installed-package
workflow pins the archive and checks its SHA-256 before running it.

~~~sh
python scripts/verify_launch_proxy.py --caddy /absolute/path/to/caddy --offline --access-control --revision 77f1b168e219585646439073245fe87e56b3023e --output .distllm/validation/proxy
~~~

This runs the direct TLS checks, then real authenticated JSON/SSE requests,
four-client mixed traffic and six early disconnects through Caddy in each
mode. Browser-to-proxy traffic uses HTTPS, the upstream API certificate is
verified against the test CA, and workers use TLS. It checks absent and
incorrect keys, accepted and refused Origin headers, certificate trust and
name refusal, and proxy listener closure. Temporary Caddy storage stays in
the test directory; the admin endpoint, config persistence, automatic HTTPS
and HTTP/3 are disabled. Only loopback TCP listeners are required.

For the built browser flow, first create a demo build with the browser
verification dependencies installed, as described in the demo runbook:

~~~sh
python scripts/verify_launch_ui.py --built-ui --offline --output .distllm/validation/proxy-ui
python scripts/verify_launch_proxy.py --caddy /absolute/path/to/caddy --ui-dir .distllm/validation/proxy-ui/web --frontend-dir tauri --offline --access-control --revision 77f1b168e219585646439073245fe87e56b3023e --output .distllm/validation/proxy-browser
~~~

The distributed phase enters and corrects credentials through Settings,
reloads the page, streams a real answer and displays both worker ranges.
Add --record-video to save a silent walkthrough or --browser-channel chrome
to use an installed Chrome. The frontend directory supplies installed
Playwright dependencies; the UI directory supplies built assets using /app/.

Chromium's ephemeral certificate exception is restricted to the generated
server public key in that isolated browser. The browser check verifies
functionality with this explicit exception; strict CA and certificate name
verification are checked separately by Python. The Node API client trusts
the generated CA only in its child process. No operating-system trust store
is modified.

## Resolve client identity behind a proxy

Forwarded-header trust is disabled outside tests unless enabled through
DISTLLM_TRUST_PROXY_HEADERS=1 (or true). When enabled, set
DISTLLM_TRUSTED_PROXIES to the exact socket peer addresses of the proxies,
separated by commas. An explicitly empty list trusts no peers. This setting
accepts exact addresses, not CIDR ranges. Prevent clients from reaching the
upstream listener directly, and configure each trusted proxy to overwrite
or sanitize incoming forwarding headers.

The application's shared resolver keeps the actual socket peer and uses
the rightmost non-proxy address in X-Forwarded-For, falling back to X-Real-IP
when no non-proxy entry survives. Streaming and HTTP middleware use this
same policy. FORWARDED_ALLOW_IPS does not override it. The loopback verifier
trusts only its loopback proxy and uses TLS on the upstream connection.
