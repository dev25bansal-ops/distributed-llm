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
rotation, revocation, external reverse proxies and independent network
deployment also remain launch gates. This check does not certify those paths.
