# DistLLM: founder and organization review draft

Engineering status checked December 30, 2026 (Asia/Kolkata).
This document replaces the earlier speculative application package. Its market
sizes, customer claims, revenue plans and competitor comparisons were not
validated. The PowerPoint deck has now been replaced by a measured preview
and proposed product roadmap. Financial planning files remain historical
material and need separate review before external use.

## One sentence

DistLLM aims to combine a team's laptop GPUs into a model service for chat,
coding and other jobs that exceed one laptop's capacity, with private
conversations, explicit collaboration and API access. The working preview
splits a real model between two layer workers on one physical computer.

Read the [product roadmap and 52-idea opportunity map](PRODUCT_ROADMAP.md)
and [privacy boundaries](PRIVACY_MODEL.md). The recommended first product is
a trusted team pool. GPU contribution must grant no application access to
other users' histories. Ordinary laptop execution still requires trust in
the coordinator and GPU-host administrators; it does not hide computation
from them. Confidential execution is a separate unvalidated deployment track.

## The problem to validate

Our starting hypothesis is that some developers and organizations want to use
existing hardware for private inference, and need a practical way to operate
model execution across machines. We need customer interviews and a representative
workload to establish which part of this problem is urgent enough to pay for.

The intended destination is model capacity across independent machines. The
current demonstration establishes execution correctness on one computer.
It does not yet establish that a model too large for one device can run across
a pool, that a pool is faster, or that it costs less than another service.

## What can be demonstrated today

Follow [the runbook](LAUNCH_DEMO.md) and [three-minute script](demo-script.md).
The browser demo uses pinned SmolLM2-135M-Instruct with two CPU workers owning
layers 0–14 and 15–29. The coordinator serves built browser assets at /app/.
Enter the generated credential, stream a real answer, then inspect worker IDs,
layer ranges and health. Shutdown stops the owned processes and removes the
credential. Keep credentials out of recordings.

The recorded prompt is "What is the capital of France? Answer in one sentence."
and the recorded answer is "The capital of France is Paris."
This is an integration demonstration with a small model. It is not evidence of
general assistant quality or a customer workflow succeeding.

| Evidence | Scope |
| --- | --- |
| Installed-package CI on Windows and Ubuntu | Real local and two-worker inference; both pinned checkpoints; HTTPS and worker TLS; browser streaming |
| JSON, SSE and bundled Python SDK comparisons | Matching greedy output; authenticated requests; six API roles |
| Missing layers and stopped worker | HTTP 503 before streaming begins; restart restores matching output |
| Four-client CPU load probe | Three minutes per mode; mixed JSON/SSE; unique IDs; sampled RSS for owned process trees |
| Windows CUDA checks | One RTX 5060 Laptop GPU; two worker processes share the same adapter |
| Portable engineering bundle | Wheel, built client, launcher and evidence; excludes model weights and credentials |
| Custom JSONL evaluator | Real local/two-worker execution, workload hash, saved predictions and failure exits; fictional triage scores 0/6 with SmolLM2 and 3/6 with Qwen, both failing the illustrative gate |
| Selective stage loading | Common dense safetensors checkpoints avoid full model loading; isolated Qwen CPU observations show about 2.17 GiB peak process RSS versus 3.17 GiB full extraction |
| Bounded Qwen GPU probe | Four clients, 175 accepted short requests in 183.359 s; p95 4.734 s; one shared GPU, not a production throughput result |
| Durable admin-managed API keys | Salted verification records, optional expiry and real API-process restart/revocation checks; account/workspace/model scopes remain planned |
| Personal and shared conversations | Invite-only accounts, server history and explicit viewer/editor sharing; real two-user browser inference, removal, disconnect and API restart on one computer |

Read [launch readiness](LAUNCH_READINESS.md) and its linked JSON records for
exact tested commits, artifact hashes, dependency versions and remaining gates.
Use [the account walkthrough](TEAM_ACCOUNTS.md) to demonstrate personal chats
and deliberate collaboration. State that machine administrators remain trusted.
Team admins also control replacement account invitations and must be trusted
as identity administrators. Do not present ordinary user ACLs as protection
from an identity administrator who impersonates an account through recovery.
The preview lives in draft PR #36 on launch/readiness; it is not a new published
release. Use the specific run status for the commit you present.

## A short presentation

Use the updated [13-slide PowerPoint](DistLLM-Pitch-Deck.pptx) or
[PDF](DistLLM-Pitch-Deck.pdf). The generator is
`scripts/make_pitch_deck.py`; measurements and qualifications are retained
in speaker notes and the linked validation records.
The current deck includes the account/sharing milestone and distinguishes
ordinary user permissions from trust in identity and machine administrators.
The [delivery record](validation/launch-team-delivery.json) identifies the
rendered files, visual review and extracted snapshot checks.

1. **Problem hypothesis:** Teams with existing hardware may need more control
   over model inference and a simpler way to operate multiple workers.
2. **Working product:** Show the actual browser request and layer table.
   Explain that all workers are on this computer.
3. **Reliability evidence:** Show the readiness, authentication, failure and
   recovery records for the tested revision.
4. **Next proof:** Reproduce a representative workload on independent machines,
   with measured memory, latency, output quality and operating cost.
5. **Pilot request:** Ask an organization to supply a concrete workload and
   access to suitable test machines, then agree on pass/fail criteria together.

The longer ambition can be described as a goal. Present customer adoption,
revenue, model capacity, performance and cost only when supporting records exist.

## A scoped pilot proposal

Start with one organization, one model and one workload. Record its current
baseline, hardware, model revision, request sizes and concurrency. Agree which
outcomes matter before running the pilot: valid responses, workflow quality,
latency, memory and recovery behavior. Compare the same workload and settings.
Use the [workload evaluator](EVALUATION.md) to retain expected answers,
predictions and an explicit quality threshold. The included examples are
fictional and have not established customer suitability.

The first independent-machine milestone must check model-loading peaks.
Selective dense safetensors loading now passes real-checkpoint tests;
nonlayer tensors remain loaded, and unsupported formats/architectures or
explicit quantization can use the full-checkpoint fallback.
Synchronous distributed decode currently recomputes prefixes when worker KV
state is unavailable, which adds a performance cost.

Use the existing loopback preview for a local presentation. A network pilot
requires its own transport configuration and validation. The installed wheel
and built browser pass a loopback HTTPS reverse-proxy check; public hosting,
certificate lifecycle operations, sustained capacity and
independent pilot reproduction remain open gates.

## Founder information needed for an application

These answers must come from the founders and actual customer evidence:

- Founder names, roles, relevant experience, incorporation and ownership.
- A first customer segment, interviews, current alternative and buying trigger.
- Active users, retention, deployments, pilots, revenue and customer permission
  for any named references.
- Business model and pricing hypotheses, with willingness-to-pay evidence.
- Current competitor research using primary sources and comparable workloads.
- Market sizing method, cited inputs, fundraising ask and use of funds.

There are no verified customer, revenue, market-size or endorsement numbers in
this engineering package. Code volume and test counts describe engineering
activity; they do not establish demand.

## Review links

- [Reproducible demo](LAUNCH_DEMO.md)
- [Presentation script](demo-script.md)
- [Current evidence and launch gates](LAUNCH_READINESS.md)
- [HTTPS and worker-TLS configuration](TLS_DEPLOYMENT.md)
- [Draft PR #36](https://github.com/dev25bansal-ops/distributed-llm/pull/36)
