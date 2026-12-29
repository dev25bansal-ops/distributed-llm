# Quick Start Guide — 5 Minutes to Distributed LLM Inference

## Prerequisites

- Docker and Docker Compose
- NVIDIA GPU with CUDA 12+ (or CPU-only mode)
- 8GB+ RAM per node

---

## Option 1: Docker Compose (Recommended)

### Step 1: Clone and Configure

```bash
git clone https://github.com/dev25bansal-ops/distributed-llm.git
cd distributed-llm
```

That is all the configuration you need: `config.yaml` ships with working local
defaults (a small model, coordinator on 127.0.0.1:50050, API on :8000). To
customise it, edit that file or run the interactive wizard:

```bash
distllm config setup
```

### Step 2: Start the Cluster

```bash
# Start coordinator + 2 workers
docker compose up -d

# Check status
docker compose ps
```

### Step 3: Download a Model

```bash
# Download a small model for testing
docker compose exec coordinator distllm model load meta-llama/Llama-3.2-1B
```

### Step 4: Chat!

```bash
# Interactive chat
docker compose exec coordinator distllm chat

# Or via API
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-llama/Llama-3.2-1B",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

---

## Option 2: Python Package

### Step 1: Install

```bash
# The distribution is "distributed-llm". A separate unrelated project owns the
# name "distllm" on PyPI, so `pip install distllm` installs the wrong thing.
# The cli extra brings typer/rich; self-hosted brings torch and transformers.
pip install "distributed-llm[cli,self-hosted]"
```

### Step 2: Start Coordinator

```bash
# Auth is always required (see the Authentication section below) -- set a key
# first, or every request to this server is rejected.
export API_KEY="choose-a-secret-value"
distllm system api --model meta-llama/Llama-3.2-1B --local
```

### Step 3: Chat

```bash
distllm chat
```

---

## Option 3: Desktop App

### Step 1: Download

Download the desktop app from [releases](https://github.com/dev25bansal-ops/distributed-llm/releases).

### Step 2: Install and Run

1. Open the app
2. Click "Download Model"
3. Select a model (e.g., Llama-3.2-1B)
4. Click "Start Chat"

---

## Authentication

There is no bypass. `--no-auth`, `DISTLLM_NO_AUTH` and `DISABLE_AUTH` are all no
longer functional: passing any of them logs a warning and changes nothing.
Earlier versions of this page told you to use `--no-auth` and said "no API key
is needed" — both were wrong, and every request after that was rejected.

Set a key before starting the server. `API_KEY` seeds a single admin-role key:

```bash
export API_KEY="choose-a-secret-value"
distllm system api --model meta-llama/Llama-3.2-1B --local
```

Send it as a bearer token:

```bash
curl -H "Authorization: Bearer $API_KEY" http://localhost:8000/v1/models
```

The key is whatever you set — it is not generated or printed for you. For
multiple keys with per-key roles, use `API_KEYS` (inline JSON) or `API_KEYS_FILE`
(path to JSON/YAML).

### Connecting External Tools

| Tool | Configuration |
|------|--------------|
| **OpenAI SDK** | `OpenAI(base_url="http://localhost:8000/v1", api_key="your-key")` |
| **OpenCode** | Set `base_url: http://localhost:8000/v1` |
| **Cursor** | Set `openai.baseUrl` in settings |
| **curl** | `curl -H "Authorization: Bearer your-key" http://localhost:8000/v1/...` |

---

## Multi-Node Setup

### Same Network (LAN)

```bash
# Node 1 (Coordinator)
$env:API_KEY = "my-cluster-key"
distllm system api --model meta-llama/Llama-3.2-70B --local --host 0.0.0.0 --port 8000

# Node 2 (Worker)
$env:API_KEY = "my-cluster-key"
distllm cluster join --coordinator 192.168.1.100 --port 50050

# Node 3 (Worker)
# --port is the COORDINATOR's gRPC port, so it must match Node 2. Each worker's
# own port is --listen-port (not needed here; it defaults to 50051).
$env:API_KEY = "my-cluster-key"
distllm cluster join --coordinator 192.168.1.100 --port 50050
```

**Important**: All nodes must use the same `API_KEY`.

### Different Locations (WAN)

```bash
# Enable WAN mode
export WIDE_AREA_ENABLED=true
export WIDE_AREA_TRANSPORT=quic

# Start coordinator
distllm system coordinator --model meta-llama/Llama-3.2-70B

# Workers connect from anywhere
distllm-node --node-id wan-worker --model roneneldan/TinyStories-1M \
  --start-layer 0 --end-layer 7 --total-layers 8 \
  --host 192.0.2.10 --coordinator-host your-server.com --port 50051
```

---

## Using the API

Workers bind to 127.0.0.1 by default. Replace the example --host address with
the worker interface reachable by your coordinator. Configure HTTPS and
worker TLS using [TLS deployment](TLS_DEPLOYMENT.md) before a network pilot.

### Python SDK

```python
from distllm_sdk import DistLLMClient

client = DistLLMClient(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["API_KEY"],  # required -- there is no no-auth mode
)

# Chat completion
response = client.chat.completions.create(
    model="meta-llama/Llama-3.2-1B",
    messages=[{"role": "user", "content": "Explain distributed computing"}],
)
print(response.choices[0].message.content)
```

### OpenAI SDK (Drop-in Replacement)

```python
import openai

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key=os.environ["API_KEY"],  # required -- there is no no-auth mode
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.2-1B",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

### cURL

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-api-key" \
  -d '{
    "model": "meta-llama/Llama-3.2-1B",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "max_tokens": 128
  }'
```

---

## Next Steps

- **Add more nodes**: See [Scaling Guide](SCALING.md)
- **Optimize performance**: See [Performance Tuning](PERFORMANCE_TUNING.md)
- **Secure your cluster**: See [Security Hardening](SECURITY_HARDENING.md)
- **Deploy to production**: See [Deployment Guide](../DEPLOYMENT.md)
- **Write plugins**: See [Plugin Development](PLUGIN_DEVELOPMENT.md)

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `CUDA out of memory` | Use a smaller model or enable quantization |
| `Connection refused` | Check firewall, verify coordinator is running |
| `Model not found` | Run `distllm model load <model-name>` first |
| `Unauthorized` | Set the `API_KEY` env var and send it as a bearer token. `--no-auth` no longer exists. |
| Slow inference | Check GPU utilization with `nvidia-smi` |

See [Troubleshooting Guide](TROUBLESHOOTING.md) for more.
