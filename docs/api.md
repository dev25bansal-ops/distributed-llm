# API Reference

DistLLM provides an OpenAI-compatible REST API. All existing OpenAI SDKs and clients work with DistLLM by changing the base URL.

## Base URL

```
http://localhost:8000/v1
```

## Authentication

All requests require an `Authorization: Bearer <api-key>` header.

### Authentication is always required

There is no no-auth mode (`--no-auth` was removed and now logs a warning and
changes nothing). Set a key before starting:

```bash
export API_KEY="choose-a-secret-value"
distllm system api --model <model> --local
```

No API key needed — anyone on localhost can connect.

### With API Key

```bash
export API_KEY="your-secret-key"
distllm system api --model <model> --local
```

The API key is shown on startup. Use it in requests:

```bash
curl -H "Authorization: Bearer your-secret-key" http://localhost:8000/v1/models
```

### Request pipeline and error precedence

Every user middleware is mounted from the single ordered `MIDDLEWARE_ORDER`
table in `src/distllm/api/server.py`; the effective execution order
(outermost → innermost, default env) is:

```
Sso -> Observability -> Tracing -> SecurityHeaders -> CORS -> BodyCache
-> CostTracking -> CircuitBreaker -> Backpressure -> RequestSizeLimit
-> RequestID -> CSRF -> Auth -> RequestRateLimit -> PromptInjection
-> DocsAuth -> Quota -> PluginHook -> Dedup -> Timeout
```

(`ContentModeration` sits between `PromptInjection` and `DocsAuth` when
`DISTLLM_MODERATION=1`; `SemanticCache` sits between `Quota` and
`PluginHook` when `DISTLLM_SEMANTIC_CACHE=1`; `Quota` can be disabled with
`DISTLLM_QUOTA_ENABLED=0`. Set `DISTLLM_DEBUG_MIDDLEWARE=1` to log the
effective chain at startup.)

Because `AuthMiddleware` runs before the rate limiter, the injection
classifier and the dedup cache, an unauthenticated request — regardless of
its body — is rejected with **401 `auth_error`** first. The **403
`prompt_injection_detected`** response is only reachable by an authenticated
caller. Every rejection (401/403/413/429/503) carries the security headers
(`Content-Security-Policy`, `X-Frame-Options: DENY`), CORS headers, and the
`X-Request-ID` echo.

## Endpoints

### Chat Completions

```
POST /v1/chat/completions
```

OpenAI-compatible chat endpoint for distributed inference.

**Request body:**
```json
{
  "model": "gpt-4o-mini",
  "messages": [{"role": "user", "content": "Hello!"}],
  "max_tokens": 256,
  "temperature": 0.7,
  "stream": false
}
```

### Completions

```
POST /v1/completions
```

Standard text completion. Supports the same distributed pipeline execution as chat.

### Models

```
GET /v1/models
```

List all available models loaded in the distributed cluster.

### Embeddings

```
POST /v1/embeddings
```

Generate embeddings using the distributed pipeline's embedding model.

### Health

```
GET /health
GET /v1/health/readiness
GET /v1/health/liveness
```

### Metrics

```
GET /metrics
```

Prometheus-format metrics.

## SDK Usage

### Python (OpenAI SDK)

```python
import openai

client = openai.Client(
    base_url="http://localhost:8000/v1",
    api_key="sk-your-master-key",
)

response = client.chat.completions.create(
    model="meta-llama/Llama-3.2-7B",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

### TypeScript (OpenAI SDK)

```typescript
import OpenAI from 'openai';

const client = new OpenAI({
  baseURL: 'http://localhost:8000/v1',
  apiKey: 'sk-your-master-key',
});

const response = await client.chat.completions.create({
  model: 'gpt-4o-mini',
  messages: [{ role: 'user', content: 'Hello!' }],
});
```

## Error Codes

| Status | Code | Description |
|--------|------|-------------|
| 401 | auth_error | Invalid or missing API key (checked before rate limiting, prompt-injection scanning and dedup: unauthenticated requests always get 401) |
| 403 | prompt_injection_detected | Authenticated request blocked by `PromptInjectionMiddleware` (score ≥ 0.9) |
| 413 | request_too_large | Request body exceeds the size limit (default 32 MB) |
| 429 | auth_rate_limit | Too many failed auth attempts |
| 429 | rate_limit | Rate limit exceeded (per `ip\|api_key_id`) |
| 429 | quota_exceeded | Per-tenant quota exceeded |
| 504 | timeout_error | Request exceeded timeout |
| 503 | node_unavailable | Worker node unavailable or unreachable |

## Additional Endpoints (v0.4.1+)

### Marketplace API

- `GET  /v1/marketplace/listings` — List GPU marketplace listings
- `POST /v1/marketplace/listings` — Create a GPU listing (admin)
- `POST /v1/marketplace/jobs` — Create a marketplace job (admin)

### Federation API

The federation API covers **federated fine-tuning rounds**, not peer heartbeats.
There is no /v1/federation/heartbeat endpoint (or any heartbeat route) in the
app; an earlier revision of this page listed one that never existed.

- `POST /v1/federated/nodes` — Enrol a participating node
- `POST /v1/federated/rounds` — Open a federated training round
- `POST /v1/federated/rounds/submit` — Submit a node's local update
- `POST /v1/federated/rounds/merge` — Merge submitted updates (FedAvg/FedProx)
- `GET  /v1/federated/stats` — Aggregation statistics
- `GET  /v1/federated/versions` — Advertise supported round versions

### WebRTC API

- `POST /v1/webrtc/offer` — Exchange SDP offer/answer for WebRTC
- `POST /v1/webrtc/ice` — Exchange ICE candidates
- `GET  /v1/webrtc/status` — Get signaling server status

### Defrag API

- `GET  /v1/defrag/status` — Get defragmentation status
- `GET  /v1/defrag/stats` — Get historical defrag stats
- `POST /v1/defrag/run` — Trigger immediate defragmentation

### Batch API

- `POST /v1/batch` — Submit batch inference requests

### Gossip API

- `POST /api/v1/gossip/exchange` — Exchange gossip advertisements (HMAC-signed)
- `POST /api/v1/gossip/fetch` — Fetch gossip cache entries (HMAC-signed)

### Admin API

- `POST /admin/v1/nodes/register` — Register a worker node
- `GET  /admin/v1/nodes` — List all nodes
- `POST /admin/v1/compress` — Start model compression
