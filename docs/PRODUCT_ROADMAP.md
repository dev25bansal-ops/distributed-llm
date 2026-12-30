# DistLLM product direction and opportunity map

Product planning draft, December 30, 2026. The founder's stated goal is to
combine GPUs from several laptops to run models and jobs that exceed one
laptop's capacity, with chat, coding, collaboration and API access. This
document distinguishes that goal from the validated implementation.

## Recommended first product

Build a **trusted team GPU pool**: a small team joins machines it controls,
loads one supported model, and uses one application and API. Start on a
controlled wired network. Give machine owners clear resource controls and
users private conversations by default. Sharing a GPU must never itself grant
access to another user's conversation history.

For the first pilot, the organization must trust the administrators of the
coordinator and participating workers. Ordinary laptop execution does not
provide confidentiality against those administrators. The stronger goal of
using strangers' GPUs while hiding computation from their owners requires a
separately validated execution boundary; see [the privacy design](PRIVACY_MODEL.md).

Potential first customers are small development teams with idle machines,
university labs with uneven hardware access, and organizations wanting control
over inference infrastructure. These are hypotheses. None is a verified
customer segment, and pursuing all three sales motions together would dilute
the first pilot. Prefer a team that can supply two suitable machines and one
real coding or document task; choose the segment from observed use and demand.

The proposed positioning is: **Turn a team's available GPUs into a managed
model service, with explicit trust controls and access through chat and APIs.**
Demand, savings, performance and willingness to pay still need evidence.

## What the current project establishes

| Area | Observed implementation or evidence | Remaining product gap |
| --- | --- | --- |
| Layer execution | Real local and two-worker inference; CPU and two workers sharing one RTX 5060 Laptop GPU | No independent physical-machine or larger-than-one-device capacity proof |
| Checkpoint loading | Selective dense safetensors loading tested with local/Hub and single/sharded tiny Qwen checkpoints | Nonlayer tensors remain; unsupported formats/architectures and explicit quantization use full-loader fallback |
| Reliability | Authenticated JSON/SSE/SDK agreement, readiness refusal, disconnect cleanup, worker restart | Long sessions, saturation, network loss and operational recovery across machines |
| Performance | A bounded Qwen GPU probe completed 175 accepted requests in 183.359 s, four clients, fixed short question | This is one observation on one GPU, not production throughput or pooling speedup |
| Client history | Invite-only personal accounts; server-owned history; service-key chat in tab memory | Local SQLite content is plaintext; retention, encrypted backups and migration of old unowned history remain |
| Shared chats | Owner-controlled viewer/editor membership; full-history acknowledgement; real two-user browser inference and API restart | Workspace identity, attachments, exports/search, live refresh and independent-machine validation remain |
| API keys | Admin create/list/revoke in Settings and HTTP; durable salted verification records, optional expiry, transactional rotation and restart/revocation checks | User ownership, workspace/model scopes, quotas and full multi-user application integration |
| Training | Fine-tuning API, adapter training CLI, federated orchestration and merge components exist | No retained complete training-to-evaluation-to-serving proof for this launch |
| Model usefulness | Transport and evaluator correctness are tested | The fictional example is not customer validation; SmolLM2 scores 0/6 and Qwen 3/6 against its illustrative threshold |

The initial audit at 806d2e32 found in-memory-only key changes. The newer
implementation makes the server's local key database authoritative after
first bootstrap. API creation accepts a future timezone-aware expiry;
rotation preserves it. Source tests and a three-start real API probe cover
persistence and revocation. The browser workflow also checks masked one-time
display, real inference with the issued key and confirmed revocation.
See [key operations](API_KEYS.md) for configuration
and recovery. This does not yet establish user/workspace/model scopes.

Evidence: [readiness](LAUNCH_READINESS.md),
[team account operations](TEAM_ACCOUNTS.md),
[team verification](validation/launch-team-accounts.json),
[selective loading](validation/launch-selective-loading.json),
[GPU probe](validation/launch-gpu-resources.json),
`src/distllm/api/routes/api_keys.py`, `src/distllm/core/api_key_store.py`,
`src/distllm/api/routes/fine_tuning.py`, `src/distllm/cli/federate.py`,
`src/distllm/core/federated_finetuner.py`,
`src/distllm/dist/federated_merge.py`. This is a targeted product audit, not a
whole-project security certification.

## How pooling should work

There are two different benefits to offer and measure separately:

- **More model capacity:** place different model stages on different devices.
  A request traverses the stages. Network transfers, the slowest stage, KV
  cache, startup RAM and runtime headroom affect feasibility. A bigger pool
  does not automatically make an individual response faster.
- **More job capacity:** dispatch independent requests, evaluations or batch
  shards to separate full-model replicas. This can be simpler when a model
  fits on each device, but does not solve a single oversized model.

Treat memory as a placement constraint, not a single combined allocation.
Three nominal 8 GB GPUs are not a guaranteed 24 GB model device: every stage
needs room for its tensors, KV state, activations, runtime and temporary
buffers, and some tensors may be replicated. Admission must check both startup
and steady execution, chosen context length and concurrency.

PyTorch documents cross-host pipeline parallelism for slower interconnects [1].
The recommended design is to retain DistLLM's stage-serving boundary, finish
per-request KV state and lifecycle controls, and measure it against established
backends before expanding custom runtime work. Backend integration is a
product choice to benchmark; rewriting every inference engine is unnecessary.

## A broad idea list, in delivery order

All entries below are **proposals**, unless established in the audit table.
**P0** is required for the first trusted pilot; **P1** is an expansion after
the pilot; **R** needs substantial feasibility or security validation. These
labels express priority, not promised dates or current support.

### Pool and runtime

| # | Idea | Priority and useful result |
| --- | --- | --- |
| 1 | Invite a laptop into a private pool | P0: short-lived enrollment, visible identity, explicit owner approval |
| 2 | Hardware and network check | P0: report usable VRAM/RAM, supported backend and measured connectivity |
| 3 | Model-fit planner | P0: explain whether a pinned model, context and concurrency fit, including startup peaks |
| 4 | Capacity-first stage placement | P0: run one supported checkpoint across independently measured devices |
| 5 | Model session controls | P0: load, warm up, stop and show a truthful readiness state |
| 6 | Per-request KV state | P0: bounded caches, isolation, cancellation cleanup and context parity |
| 7 | Laptop-owner resource controls | P0: VRAM reserve, participation windows, pause and graceful drain |
| 8 | Heterogeneous placement | P1: account for slower GPUs and links rather than assigning equal layers |
| 9 | Replica routing and batch queue | P1: send independent jobs to full-model replicas when that is preferable |
| 10 | Thermal, battery and sleep policy | P1: reduce disruption to the owner; recover safely after disconnects |
| 11 | Spare stages and planned failover | P1: measured recovery with explicit limits for in-flight requests |
| 12 | Multi-site or Internet pooling | R: assess latency, identity, NAT traversal, reliability and exposure |

### Privacy and access

| # | Idea | Priority and useful result |
| --- | --- | --- |
| 13 | Private conversations by default | P0: owner checks on every list/read/write/export operation |
| 14 | Separate compute and conversation roles | P0: contributing GPU capacity grants no app access to chats |
| 15 | Visible execution trust policy | P0: show trusted pools; reject incompatible routing without silent fallback |
| 16 | No-history mode and retention controls | P0: explicit client persistence choice and documented deletion boundaries |
| 17 | Protected saved history and credentials | P0: platform secret storage or supported storage design; key lifecycle documented |
| 18 | Prompt-free operational telemetry | P0: measure availability and usage without copying chat content into dashboards |
| 19 | Scoped user-owned API keys | P0: create once, revoke, expire and limit by workspace/model/operation |
| 20 | Per-key quotas and spending limits | P1: enforce token/concurrency limits and fair access |
| 21 | Enterprise identity and audit export | P1: reviewed SSO integration and content-minimizing audit records |
| 22 | Host-admin-resistant execution | R: supported confidential CPU/GPU stack, attestation and secret-release policy |

### Chat, coding and collaboration

| # | Idea | Priority and useful result |
| --- | --- | --- |
| 23 | Personal chat library | P0: named conversations, search, streaming and export with ownership enforcement |
| 24 | Explicit shared chats | P1: invite members as viewer/editor; show membership before sharing history |
| 25 | Branches, comments and prompt comparison | P1: collaborate without overwriting another person's messages |
| 26 | Coding assistant through existing clients | P0: test one editor/client against the authenticated API on a real repository |
| 27 | Permissioned project context | P1: select files and repositories; retain source citations and access rules |
| 28 | Sandboxed code execution | P1: isolated jobs, bounded resources and explicit approval for external actions |
| 29 | Private document Q&A | P1: index selected documents and preserve source permissions at retrieval time |
| 30 | Team prompt templates | P1: reusable prompts with version history and access controls |
| 31 | Side-by-side model comparison | P1: compare actual answers, latency and workflow scores |
| 32 | Voice, images and accessibility | P1: add separately supported models after text flows pass |

### Developer platform and model operations

| # | Idea | Priority and useful result |
| --- | --- | --- |
| 33 | API playground and copyable examples | P0: issue a limited key and make a successful request without terminal setup |
| 34 | Supported client compatibility matrix | P0: pin and test the exact API subset each client needs |
| 35 | Model registry and license information | P0: pin revisions, verify artifacts and surface deployment constraints |
| 36 | Pool health and job dashboard | P0: explain queueing, missing workers, placement and recoverable errors |
| 37 | Reproducible workload evaluation | P0: retained inputs, hashes, predictions and explicit pass/fail criteria |
| 38 | Embedding and reranking services | P1: reusable endpoints for document applications, separately validated |
| 39 | Batch transformations | P1: summarization, classification and extraction with resumable job output |
| 40 | Experiment and usage export | P1: reproducible model/configuration records and content-minimizing usage |
| 41 | Measured energy and cost comparison | P1: include electricity, utilization, setup and operator time |
| 42 | Backend adapters | P1: evaluate llama.cpp/vLLM/other suitable engines behind the same product controls |

### Training and longer-term businesses

| # | Idea | Priority and useful result |
| --- | --- | --- |
| 43 | Single-device LoRA job workflow | P1: curated data, train, held-out evaluation, checkpoint and serve adapter |
| 44 | Training-job distribution | P1: independent adapters or hyperparameter trials on separate suitable devices |
| 45 | Dataset review and versioning | P1: ownership, deduplication, train/test separation and deletion policy |
| 46 | Adapter registry and rollback | P1: base revision, lineage, metrics and reproducible serving |
| 47 | Distillation and synthetic-data jobs | P1: allowed teacher outputs, quality review and license/provenance checks |
| 48 | Model-parallel fine-tuning | R: backward communication, activation/optimizer memory and resumable checkpoints |
| 49 | Federated adaptation across organizations | R: local data workflows plus separately reviewed privacy and poisoning controls |
| 50 | Managed organization appliance | P1: installation, identity integration, support and observable upgrades |
| 51 | University teaching and lab pools | P1: classes, reservations and reproducible experiments; validate purchasing demand |
| 52 | Public GPU lending marketplace | R: host trust, result integrity, abuse, availability, accounting and payments |

## Training is several different products

Start with **single-device LoRA**, then independent jobs across the pool. LoRA
freezes base weights and trains a smaller set of parameters [2]; this reduces
trainable state but still requires the base model and runtime memory. It is
not proof that a large model can train across small laptops.

Model-parallel training requires forward and backward execution across
devices, gradient synchronization, optimizer state, activation lifetimes and
checkpoint recovery. PyTorch FSDP2 documents parameter all-gathers and gradient
reduce-scatters [3]. The inference forward-pass RPC is not a distributed
training engine. Full pretraining should remain outside the first launch.

Federated training solves a different problem: participants keep source
datasets local and exchange updates. It does not automatically pool memory
for one oversized model or guarantee dataset privacy. The existing merge
module explicitly says local training is external and the coordinator sees
submitted adapter weights. The CLI currently submits an adapter path; transfer
and accessible storage need independent-machine validation. Audit local
training, transfer, merge, held-out quality and resume behavior before exposing
the workflow as working in the application.

## Differentiation to test

Pooling alone is not a unique capability. Petals documents distributed model
inference/fine-tuning and recommends trusted private swarms for sensitive
data [4]. exo documents discovery, topology-aware partitioning and APIs, with
specific platform constraints [5]. llama.cpp exposes remote devices through
RPC and explicitly labels that backend proof of concept and insecure [6].
vLLM documents security boundaries for its distributed deployment [7].
These are capabilities and limitations stated by those projects, not a
comparative benchmark.

Test whether DistLLM can differentiate through dependable onboarding on the
chosen hardware, honest fit planning, private user/workspace controls,
resource-owner controls and useful application workflows. Do not claim it is
first, fastest, cheapest or more secure without comparable evidence.

## Delivery gates

| Stage | Deliverable | Evidence required to move on |
| --- | --- | --- |
| A: presentable engineering preview | Current single-computer demo, clear evidence, accurate deck | Exact package/revision identified; install, real inference and cleanup pass |
| B: useful trusted pool | One supported model across two physical machines | Same task fails to fit the declared single-device configuration but fits the pool; startup/steady VRAM and RAM recorded; greedy baseline parity and link conditions retained |
| C: private pilot application | Identity, personal conversations, scoped durable keys and resource controls | Cross-user negative tests, persistence/restart/revocation tests, prompt-free logs, routing policy and one useful real workflow |
| D: collaborative pilot | Shared chats, permissions, batch workflows | Explicit invitations; read/write/export and removal checks; known limits for copied history |
| E: training preview | LoRA train/evaluate/serve workflow | Real saved/reloaded adapter, held-out baseline comparison, cancel/resume and bounded resources |
| F: commercial delivery | Supported installer, update/rollback, operating guide and support policy | Independent pilot reproduction, license review, published supported configurations and agreed customer acceptance |

Only one physical computer is currently available. Stage B is an explicit
hardware evidence dependency; multiple local workers and simulated links must
remain labeled as such. Continue software work without claiming that dependency
has been resolved.

The first capacity experiment should declare GPU-only versus CPU-offload
baseline, precision, model revision, maximum context and concurrency before
running. Record failures as well as successful pooled inference. Compare
against the same quality and configuration, and avoid presenting a weaker
single-device setup as a universal impossibility result.

Suggested pilot questions: How often is a job blocked by memory? What hardware
is idle at the same time? Who administers it? What data may leave each device?
Which coding/document tasks are useful enough to repeat? What setup time and
latency are acceptable? These guide interviews, not assumptions about demand.

## Primary research sources

Reviewed December 30, 2026. These sources establish general mechanisms and
other projects' published scope; they do not validate DistLLM.

1. [PyTorch pipeline parallelism, 2.16](https://docs.pytorch.org/docs/2.16/distributed/pipelining.html).
2. [Hugging Face PEFT LoRA](https://huggingface.co/docs/peft/package_reference/lora).
3. [PyTorch FSDP2 tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html).
4. [Petals project and privacy guidance](https://github.com/bigscience-workshop/petals).
5. [exo project README](https://github.com/exo-explore/exo/blob/main/README.md).
6. [llama.cpp RPC documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md).
7. [vLLM security documentation](https://docs.vllm.ai/en/latest/usage/security/).
8. [NVIDIA confidential VM trust and threat model](https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model).
9. [NVIDIA supported confidential-computing platforms](https://docs.nvidia.com/confidential-computing/virtual-machines/v1.0.0/supported-platforms).
