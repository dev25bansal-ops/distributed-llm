# Launch readiness

The launch goal is a reliable product and reproducible demonstration for
prospective users and organizations. Completion requires evidence for the
gates below. This is an active engineering checklist, not a launch approval.

The founder has clarified the destination: pooled laptop GPUs for jobs that
exceed one laptop, personal and explicitly shared chats, user-issued API
access and eventual training workflows. The [product roadmap](PRODUCT_ROADMAP.md)
records 52 prioritized proposals; the [privacy design](PRIVACY_MODEL.md)
separates app-user isolation from trust in machine administrators. These
product capabilities require their own validation and are not implied by
the existing serving checks. The [review deck](DistLLM-Pitch-Deck.pdf) now
uses measured scope and replaces the historical unsupported claims.

The current source also adds [durable admin-managed keys](API_KEYS.md):
default local verification storage, optional expiry, atomic rotation,
cross-store cache invalidation, last-admin protection and explicit storage
failure responses. Settings now offers creation, masked one-time display,
expiry, listing and confirmed revocation. Source and installed-wheel
regressions, real three-start API-process probes and real-model inference
checks pass; see [the key record](validation/launch-api-keys.json) for exact
scope and browser results. Hosted confirmation of this new change is
recorded for f4fd9120: installed-package Windows/Ubuntu, website, quality and
container integration passed. Broad CI at that revision failed one regression
fixture that bypassed the API-key constructor; the fixture now constructs an
isolated in-memory store and retains its authentication assertions.

The next preview adds [team accounts and conversations](TEAM_ACCOUNTS.md):
personal identities, explicit viewer/editor sharing, owned server context,
atomic turns, streaming permission/session checks and tab-session UI.
Verification is retained in [the team record](validation/launch-team-accounts.json).
Hosted results must be checked against this feature's own commit. Workspace/model
key scopes, external-machine capacity, training, customer workload quality and
a market launch remain incomplete.

## Implementation baseline

Work starts from release commit 6e41f34a (0.7.0), on branch launch/readiness.
The older, modified checkout is preserved at F:/distributed-llm; changes in
that checkout still need reconciliation before they can be included in a
release. Published release tags must remain fixed. Changes go through PRs.

## Current verified snapshot

General CI run 52720243254 at 6f964093 passed all 35 jobs, including the
final load test. Installed-package run 52720243015 passed on Windows and
Ubuntu, container API run 52720242982 passed, and website run 52720243037
passed 69 unit tests, six native generated examples and 82 browser cases.
See [the final hosted record](validation/launch-hosted-6f964093.json).
These runs precede the evaluator and selective-loader commits.

The selective loader at 1e1092b0 passes 48 focused cases against both source
and installed wheel, plus 158 import, packaging and workflow checks. Real
Qwen GPU workers and installed SmolLM2 CPU workers report selective loading;
JSON, SSE, SDK, evaluator and restart checks pass. Isolated installed-wheel
Qwen stage-loading runs observed about 2.17 GiB peak process RSS with selective
loading versus 3.17 GiB with full extraction, retaining the same stage storage.
These sequential observations are not concurrent capacity or memory bounds.
See [the loading record](validation/launch-selective-loading.json).
At e55a9112, installed-package run 52734036137 passes both Windows and Ubuntu,
including the newer evaluator/loader regressions and real-model inference.
Container API run 52734035992 also passes. Broad CI run 52734036054 now
passes all 35 jobs, including the CUDA builds/scans and dependent load test.
The [hosted record](validation/launch-hosted-e55a9112.json) retains those
results; they precede the durable-key change.

Earlier retained evidence follows.

On December 30, 2026, general CI run 52641286537 at eb0fde33 passed all
35 jobs, including the Windows/Linux Python matrix, real two-worker Compose
integration, benchmark, three CUDA image builds/scans and dependent load test.
Installed-package run 52641286513 passed on Windows and Ubuntu: 353 serving
regressions, 25 isolated rate-limit cases and one process-ownership regression
per platform. Both checkpoints preserve local/distributed greedy output.
The full instruction-model HTTPS proxy stress and recording scenario passes
on both platforms, including video finalization and browser shutdown.
See [CI results](validation/launch-hosted-ci.json) and
[hosted lifecycle evidence](validation/launch-hosted-lifecycle.json).

The separate container API run 52641286492 exceeded its 30-minute build-job
limit while uploading the image; its API tests did not run. The follow-up
builds and tests on one runner, removing the multi-gigabyte image transfer,
and waits for authenticated inference readiness. Its name now describes
its actual local-API scope. Run 52709394858 at eca7cdbe now passes the built
image's local API, authenticated readiness, health, models, JSON, streaming
and invalid-model refusal. Installed-package run 52709394818 also passes on
Windows and Ubuntu at that commit. Broad CI run
52709394795 at eca7cdbe also passes all 35 jobs, including the real
two-worker Compose integration, all three CUDA image builds/scans and the
dependent load check. Later website-only changes require their own hosted checks.

These results establish the recorded engineering scope. Independent hardware,
representative customer workload quality, production capacity and the other
launch gates below still require evidence.

## Required evidence

| Gate | Evidence needed | State |
| --- | --- | --- |
| Installation | Fresh checkout, sdist and wheel install; entry points import; declared extras work | Wheel built through sdist and checked in isolated CPU and core/CLI environments on Windows/Python 3.11; hosted Ubuntu 24.04 and Windows installed-package workflow passed |
| Local inference | Pinned real checkpoint; authenticated HTTP; JSON and SSE; equivalent greedy output | Installed wheel verified with TinyStories-1M and SmolLM2-135M-Instruct; see validation records below |
| Distributed inference | Independent layer workers; authenticated gRPC; complete layer coverage; output equivalent to local | Both checkpoints pass with two CPU workers and with two workers sharing one GPU. JSON, SSE and bundled Python SDK output agree with local inference |
| Hardware support | Repeatable CPU and GPU tests on each advertised launch configuration; measured startup and peak memory | CPU verified on Windows and Ubuntu CI; clean Windows CUDA environment passed on RTX 5060 Laptop. Isolated Windows stage-loading OS peaks and full-run server-tree RSS samples recorded; independent physical devices and production capacity pending |
| Reliability | Concurrent requests, cancellation, disconnects, restart, worker failure and incomplete topology; clear errors and bounded resource use | Empty/partial cluster and stopped-worker HTTP 503 checked; restart restores identical output. Four-client mixed traffic passes three minutes per mode with owned-tree RSS sampling; long-term load, saturation and runtime capacity limits pending |
| Access control | Live key/role matrix, negative worker-auth checks, TLS configuration, secrets absent from logs/artifacts | Six-role matrix and negative worker keys pass over HTTPS/worker TLS on one computer. End-to-end client-certificate provisioning, rotation and other API surfaces pending |
| Client experience | Supported Python client and chosen demo UI work against the real server, including streaming and errors | Bundled Python SDK JSON/streaming checked against real HTTP. Built browser client passes fresh key entry, invalid-key recovery, reload and real instruction streaming through the Python API; broader UI/error flows and standalone SDK distributions pending |
| Workload evaluation | Representative expected answers, explicit acceptance thresholds, provenance and retained failures | Custom JSONL evaluation and CLI quality gates work through the shared engine; local and two-worker real-model transport checks pass. Customer data, agreed thresholds and independent quality validation remain pending; see [evaluation](EVALUATION.md) |
| Demo | One documented, repeatable install-to-answer flow with recorded output, topology, model, version and timings | Built-client launcher passes real browser inference and cleanup; silent automated walkthrough recorded. A narrated investor presentation remains pending |
| Product claims | README, deployed website, UI and SDK agree on supported features and known limits | Homepage, preview docs, API/learning pages, benchmark/comparison/budget pages and founder brief aligned to recorded scope; remaining pages/translations and historical collateral pending; website not deployed |
| Delivery | Focused regressions and required CI pass; reviewed PR; release artifacts match tested source; rollback instructions | Pending |
| External validation | A pilot user can follow the instructions and reproduce the intended use case on independent hardware | Pending |

## Findings and current validation

The shared evaluator at 0692b111 passes 126 focused cases against the source
and installed wheel (the same cases, not 252 distinct tests), plus 108 import,
packaging and listener regressions. All 745 packaged files match the wheel,
sdist and checkout after Python/protocol newline normalization. Real
SmolLM2 evaluation runs pass locally and through two CPU workers, including
chat-template parity, stored reports, wrong-model refusal and both CLI
quality-gate exits. The fictional six-row support-triage workload scores
0/6 in both modes with this tiny model. That is a failed workload threshold,
even though the evaluator executes successfully. No customer-quality gate
has passed. See [the evaluation record](validation/launch-evaluation.json).

An additional pinned Qwen2.5-0.5B-Instruct check passes through the installed
wheel locally and with two layer workers sharing the RTX 5060 Laptop GPU.
Both modes produce identical greedy output and identical per-row predictions
for the fictional workload. Its 3/6 score matches the direct Transformers
baseline and still fails the illustrative threshold. Worker logs show the
full-checkpoint loading fallback in that earlier snapshot; those runs do not establish larger-model
capacity, speedup or peak-memory bounds. See [the Qwen record](validation/launch-evaluation-qwen.json).
The later selective-loader check preserves its Paris answer and 3/6 workload
score. The quality threshold remains failed.

A subsequent installed-wheel Qwen check uses HTTPS and two TLS workers on
the same GPU. Its four-client mixed JSON/SSE probe completed 175 requests
over 183.359 seconds with no rate-limit responses, preserving greedy output.
Disconnect cleanup, evaluator gates and worker restart pass. Whole-run
coordinator/worker RSS sampling from startup through shutdown observed a
3.64 GiB maximum sum at 0.2-second intervals. Shared pages can be counted
more than once and brief simultaneous peaks can be missed. This is a
bounded observation, not saturation or long-term capacity evidence. See
[the resource record](validation/launch-gpu-resources.json).

Benchmark loading no longer substitutes toy data, and judge failures no
longer become answer-length scores. MMLU choices/reference labels and GSM8K
final-answer parsing are preserved. HumanEval, MT-Bench and Arena return
explicit unavailable reports pending their actual protocols. The new
evaluation workflow checks passed the later installed-package hosted run
52734036137 at e55a9112.

The first implementation pass reproduced and fixed these integration failures:

- Generated protocol modules were absent from fresh checkouts. They are now
  committed and checked against a pinned generator.
- The API command replaced the application lifespan and skipped plugin and
  observability startup. It now composes startup and releases coordinator,
  gRPC and broadcaster resources on exit.
- Workers prefetched weights through a separate cache without the requested
  revision, breaking an otherwise cached offline load. The partitioner now
  owns checkpoint loading.
- Streaming replaced temperature zero with defaults, including defaults from
  the live parameter channel. Request values are now preserved and the
  parameter registration is released on cancellation.
- Pipeline node records could omit the cluster key required by worker health
  probes. They now inherit the orchestrator key unless overridden.
- CPU workers queried unrelated CUDA hardware during health checks. Health
  and profile now use the configured device; missing utilization telemetry
  does not fail health. Errors return a valid unhealthy protocol response.
- Distributed decode sent only the newest token when no stage cache was
  retained, discarding prompt context after prefill. All ordinary generation
  paths now recompute the prefix when a complete cache is unavailable.
  This is a correctness fallback with a performance cost. The synchronous
  worker transport still discards returned KV state; incremental distributed
  decoding must be implemented and measured before claiming its benefits.
- Readiness accepted empty and incomplete worker topologies, and inference
  could skip a missing middle or final stage. A shared coverage guard now
  rejects these states before dispatch. Readiness aliases and both completion
  routes return HTTP 503 before opening SSE responses. The expected layer
  count survives worker removal. Restart recovery is checked with a real
  checkpoint, in addition to regressions for draining and redundant workers.
- The Linux installed-wheel run exposed a recovery deadlock: readiness and
  admission refusals opened the inference circuit breaker, which then blocked
  worker registration. Health aliases and worker-management routes now bypass
  that breaker while retaining authentication. Topology admission refusals
  leave its downstream failure history unchanged. Regressions cover repeated
  startup refusals, registration during an outage, and drain with a replica.
- Clearing the browser chat system prompt still sent an empty system message,
  changing the model input. Empty prompts are now omitted. The navigation
  version comes from the frontend package instead of a stale hardcoded value.
- The live role matrix found that user-admin, auditor and read-only keys could
  invoke chat and text completions. Both routes now require inference
  permission before backend admission, including zero-token requests and SSE.
  Regressions exercise all six roles with an unavailable backend, and the live
  installed-wheel check verifies permitted roles against the real checkpoint.
- Manual worker registration loaded the tokenizer at main instead of the
  pinned revision and did not explicitly update the inference engine. This
  failed offline with the instruction checkpoint. Registration now propagates
  the revision and shares the loaded tokenizer. A complete layer topology
  without a tokenizer remains unavailable instead of accepting a request
  that would fail during encoding.

On December 29, 2026, 118 focused tests passed across worker RPCs, cluster-key
propagation, streaming, lifecycle, child cleanup and packaging. One existing
input-size test attempted to allocate over five gigabytes before reaching its
assertion; its fixture now exercises the same rejection with a smaller limit.

The installed-wheel check at .distllm/validation/final-release/report.json passed
actual HTTP/gRPC generation through two independent CPU workers. Greedy local,
distributed, JSON, SSE, Python SDK JSON and Python SDK streaming output match.
The runner also verifies empty/partial startup, worker loss and restart. A
combined regression run passed 349 tests; a separate admission and packaging
run passed 52 tests. These groups overlap and must not be added together.
The completion/streaming API run passed 105 tests; 17 existing non-strict
expected-failure markers also passed and are recorded as XPASS.
Committed, sanitized evidence is in [validation](validation/launch-cpu.json).
This is one host with TinyStories-1M, not multi-device capacity or performance
certification.

The initial ML checks reused dependencies from an existing environment. That
environment has inconsistent CUDA detection and a Torch 2.11/setuptools
metadata conflict. It is not the reproducible release environment. A clean
core/CLI wheel installation imports without Torch. A clean CPU environment
with Torch 2.16.0+cpu and Transformers 5.13.1 passes dependency validation and
the source and installed-wheel inference checks.
A timeout is a failed check even when slow imports appear to explain it.

An installed-package workflow, .github/workflows/launch-smoke.yml, builds a
wheel through the source distribution, checks imports without the ML extra,
then installs CPU inference dependencies and runs the real checkpoint check
on Windows and Linux. The complete workflow passed on both platforms at
commit 62d73107. The interactive commands and presentation scope
are documented in [the demo runbook](LAUNCH_DEMO.md).

Hosted run 52582141242 passed installed-wheel inference, 214 serving
regressions and the real browser check on Windows and Ubuntu 24.04. An earlier
Linux browser setup failed on the Ubuntu 26.04 image selected by ubuntu-latest;
pinning the supported Ubuntu 24.04 image resolved it. The 214-test selection
includes the 76-test readiness, circuit-breaker and drain group. Counts overlap.
The browser UI production build and real streaming were checked on the same
Windows host with Chrome, including exact agreement with HTTP output.
The repeatable UI runner below is included in the installed-wheel CI workflow.
Sanitized browser evidence is in [validation/launch-ui.json](validation/launch-ui.json).
Hosted run metadata is in [validation/launch-hosted.json](validation/launch-hosted.json).

The later installed-wheel reliability run passed eight requests, with four
concurrent clients mixing JSON and SSE, in both local and distributed modes.
Distinct seeds bypass response deduplication while greedy output remains
identical. Six streams per mode were closed after two content chunks; their
live parameter channels disappeared within 32 milliseconds of the cleanup
probe. A fresh completion and readiness check then passed. The runner also
checked that both workers reject missing and incorrect cluster keys for
health and forward RPCs. [Sanitized evidence](validation/launch-reliability.json)
includes process RSS before and after. This is a short smoke check; it does
not establish sustained throughput, cancellation of all computation, or the
absence of memory leaks.

A fresh Windows CUDA environment with Torch 2.14.1+cu130 and Transformers
5.13.1 passes dependency validation and installed-wheel TinyStories inference.
Local execution and two worker processes on the single RTX 5060 Laptop GPU
produce identical JSON/SSE/SDK output. The six-role and short reliability
checks pass in both modes, including worker restart. [GPU evidence](validation/launch-gpu.json)
records the environment and package hashes. This is one 8 GB GPU;
it establishes neither pooling across adapters nor a speedup.

SmolLM2-135M-Instruct at revision 12fd25f77366fa6b3b4b768ec3050bf629380bac
passes installed-wheel local and two-worker CPU execution, with layers 0–14
and 15–29. HTTP JSON, SSE and the Python client return the same greedy answer
to the demo question. Restart recovery also passes. The interactive launcher
starts the API, two workers and Vite, waits for inference readiness and
removes its temporary credential on exit. Browser output matches HTTP.
This small model provides an instruction-model integration example; broad
answer quality and customer workload suitability remain unmeasured.
[Instruction inference](validation/launch-instruction.json),
[browser](validation/launch-ui-instruction.json) and
[launcher](validation/launch-demo.json) records capture their individual scope.
The focused browser navigation and real worker-layer table pass the live
instruction-model check.
The final rebuilt wheel passes the expanded 269-test serving selection,
including the role and tokenizer regressions. This selection overlaps the
earlier test groups. The current changes still require hosted CI at their
own revision; the older hosted pass does not validate them.

The next installed wheel passes local and two-worker TinyStories inference
over HTTPS and server-authenticated gRPC TLS, including the role matrix,
mixed JSON/SSE clients, disconnect cleanup and restart. Trust and hostname
verification reject untrusted peers, and workers reject plaintext gRPC.
The runner inspects owned sockets to require loopback bindings for the API,
coordinator RPC and workers. The interactive launcher uses those same bind
controls. The installed serving selection passes 281 tests, including real
TLS transport and worker-registration tests. A separate transport test checks
gRPC client-certificate acceptance and refusal; full worker/pipeline client
certificate provisioning remains unverified. See
[TLS evidence](validation/launch-tls.json) and
[configuration instructions](TLS_DEPLOYMENT.md). The record identifies this
wheel separately from the earlier CPU/GPU artifacts.

Hosted run 52595882070 at b83efdd1 passed on Windows. Ubuntu passed the real
inference, regressions and first browser check, then its immediately repeated
browser check failed to bind port 1420. The preflight now uses POSIX address
reuse so closed connections do not prevent a new run; Windows retains its
exclusive preflight. Hosted confirmation of this follow-up remains required.

The first TLS workflow at c4e27b64 exposed another verifier portability issue:
Linux reports gRPC's loopback bind as ::ffff:127.0.0.1. The listener check now
normalizes mapped IPv4 addresses and records observed sockets for diagnosis.
A live Linux/WSL probe accepts that loopback socket and rejects a wildcard
gRPC listener. The same regression runs in the installed-package workflow.

The instruction checkpoint also passes on the single RTX 5060 Laptop GPU,
locally and through two worker processes, using the TLS-capable installed
wheel. JSON, SSE and SDK output match the recorded CPU answer, and restart
restores it. The six-role matrix passes over HTTPS. This run did not include
the browser, sustained load or peak-memory profiling. See
[the GPU instruction record](validation/launch-gpu-instruction.json).

Hosted run 52603871686 at c9bd5032 passes on Windows and Ubuntu 24.04:
the installed wheel runs HTTPS/worker TLS, the role and short reliability
checks, restart recovery, both checkpoints and consecutive browser checks.
Each platform passes 283 serving regressions. This confirms both the POSIX
port-reuse and mapped-loopback verifier fixes. The hosted record above now
identifies this run; general repository CI remains a separate delivery gate.

The browser checks now begin without a saved credential. Entering a wrong
key through Settings shows a connection error and no running cluster;
correcting it reconnects immediately, survives a reload and produces the
expected streamed answer. Public health alone no longer marks a browser
connection authenticated. The demo offers a connection prompt and limits
Settings to browser-supported controls. The updated UI records capture
Windows checks with both checkpoints; hosted confirmation of this UI change
remains required. The desktop onboarding tour is bypassed by these checks.
Hosted run 52607220071 at 1f3a6e50 now confirms fresh Settings credential
entry, invalid-key refusal and correction, persistence and both real-model
browser scenarios on Windows and Ubuntu. It passes 283 serving tests per
platform. The committed hosted record identifies this newer run.

The next wheel adds optional built-client serving at /app/ through --ui-dir.
Static assets are public, while API routes retain their authentication and
middleware. A regression checks the API lifecycle, path traversal refusal,
missing assets and API authentication. The installed wheel passes 290 serving
tests and core imports without Torch; all 730 Python/protocol files match
the wheel. The Windows real-browser check passes production assets served
directly by Python, without Vite, including same-origin requests with Origin
intact. This is local browser delivery evidence; public hosting and reverse
proxies remain unverified. See [the built-client record](validation/launch-web.json).
The new commands in the runbook build once with Node.js, then run the browser
client with the Python API. Hosted run 52622339410 at 528aeb19 confirms the
built-client flow on Windows and Ubuntu, with 294 serving tests per platform.
Workers now default to 127.0.0.1 in the CLI and runtime. Container recipes
select their network bind explicitly; cluster join passes the address it
registers. A live-socket regression checks the default bind. The broader CI
at 1f3a6e50 failed two telemetry fixtures in each test matrix leg because
they omitted credentials after inference permission enforcement; those
fixtures now authenticate through the middleware. Focused source checks
pass 136 tests, cluster CLI checks pass 21, and Helm/Kustomize structural
checks pass 52. These groups overlap the serving selection. Bandit reports
no new medium/high findings. Confirmation in general CI remains required.
The built-client launcher also passes the real browser flow, timed shutdown,
credential removal and exit of all three owned processes. A silent automated
walkthrough captures Settings entry, actual inference and the worker table;
its hash and single-run cached startup timing are in the updated launcher
record. It is engineering evidence, not a narrated investor presentation.

The extended CPU probe passes three minutes of mixed JSON/SSE traffic with
four clients in each mode: 455 local completions and 317 distributed
completions. Every answer matches the greedy baseline. One-second sampling
includes each owned launcher and all its descendants; sampled RSS growth
stays below 32 MiB per owned tree in this run, within a declared 256 MiB
test envelope. Readiness, a fresh completion and worker restart pass afterward.
This does not enforce an allocation cap or establish transient peak memory,
long-term leak absence, saturation capacity or larger-model behavior. The repository runner itself was rerun successfully at 528aeb19. See
[load evidence](validation/launch-load.json) and scripts/verify_launch_load.py.

General CI at a2ed77ea found that the separate integration Compose recipe
still used worker loopback defaults. Its worker commands now select a network
bind, and four recipe regressions cover the regular and integration Compose
stacks. Integration workflows wait for authenticated /ready instead of public
health before testing inference. The installed serving selection now passes
294 tests locally and on each hosted platform. The repaired integration
Compose job 162840646740 passes 35 tests (3 skipped, 1 xpassed) at 528aeb19;
the general Python matrix remains a separate CI gate.

## Reproduce the correctness smoke test

From a checkout with Python 3.11 and the CLI/self-hosted extras installed:

~~~sh
python -m pip install -e ".[cli,self-hosted]"
python scripts/verify_launch.py --reliability --access-control --revision 77f1b168e219585646439073245fe87e56b3023e
~~~

The runner uses roneneldan/TinyStories-1M, first as a local model, then split
across two independent CPU worker processes. It checks HTTP authentication,
readiness, model listing, actual text generation and SSE framing. It checks
greedy agreement across HTTP, bundled Python SDK, streaming, local and
distributed execution. Empty and partial clusters reject requests; stopping
a worker makes the cluster unavailable; restarting it restores identical
output. Missing and incorrect worker keys are rejected. With --reliability,
the runner adds four-client request isolation and early stream-disconnect
cleanup probes. It exits nonzero on failure and retains
logs and report.json under .distllm/validation/launch/. Processes and scratch
state are cleaned up. Generated test credentials are never printed.

Set HF_HOME to an existing cache and add --offline to avoid downloads.
Use --mode local or --mode distributed to investigate one scenario. The
default --mode all also checks equivalence between the two scenarios.

This test uses multiple processes on one machine. TinyStories is a small
story-completion checkpoint. Passing this test establishes transport and
inference correctness for that configuration. Instruction-following quality,
GPU pooling across physical devices, speedups, large-model capacity and
production concurrency require separate measurements.

## Protocol maintenance

The generated node protocol is committed so fresh checkouts and source
builds include the modules imported by the server. After editing
proto/node.proto:

~~~sh
python -m pip install grpcio-tools==1.85.1
python scripts/generate_proto.py
python scripts/generate_proto.py --check
~~~

Commit the generated files and packaged node.proto together. CI checks for
drift with the same pinned generator on every platform.

## Presentation claims

The homepage now presents the verified two-worker preview and its scope.
The previous large-model fit and cloud-savings calculators were removed;
physical pooling, 70B capacity, mixed GPU support, automatic placement and
uninterrupted failover are not established by the available evidence.
The visible FAQ and search metadata agree. The revised social preview uses
the same scope. This website change is under review and has not been deployed.

The [founder review draft](YC_STARTUP_PACKAGE.md) replaces the earlier
speculative application package. Founder details, customer evidence, demand,
pricing and market research still need real inputs. The existing PowerPoint
and financial plans are historical material pending separate review.

The documentation landing page now follows the pinned, tested install-to-answer
flow and distinguishes the preview branch from the published package. Model
capacity recommendations, automatic discovery instructions and the model
optimizer were replaced with the verified setup and explicit evaluation scope.
Benchmark and comparison pages now present recorded correctness/load evidence
and evaluation criteria; the budget page accounts for hardware, energy, labor
and infrastructure without predicting a savings figure. The unsupported GPU
and provider cost calculators were removed from these pages.

Eight local browser scenarios cover these four pages at 1440px and 375px,
including local links/anchors, metadata, no page overflow and keyboard scrolling
of tables and code. Rendered captures were inspected and mobile navigation/CTA
overlap on the comparison page was corrected. Exact page hashes and scope are in
[content validation](validation/launch-website-content.json). Other pages,
translations and historical financial/presentation material remain outside
this review. The website is not deployed.

The public request builder also now uses its range input for streaming and
preserves zero values. Editing a field no longer dereferences a missing label.
Python and JavaScript examples use their standard HTTP facilities and print
raw JSON/SSE; credentials are supplied from the terminal environment. Curl
sends its JSON body on standard input to preserve Unicode on Windows. Six
generated examples execute against an authenticated loopback HTTP fixture,
covering both streaming modes, quotes, Unicode and literal shell-substitution
text. Five focused regressions are included in 69 passing unit checks. The
preview browser selection passes 74 cases; the four builder scenarios pass
again after its final keyboard-scrolling edit. Hosted execution of the new
native-example CI step remains pending. See
[request-builder evidence](validation/launch-request-builder.json).

Homepage validation passes 64 website unit checks and 70 targeted browser
checks in Chromium desktop and Pixel 5 emulation. Eight Windows homepage
snapshot baselines were intentionally refreshed; desktop and 320px captures
were inspected. These checks do not establish full accessibility compliance
or cover every website page. The test harness now starts an owned loopback
server and refuses to reuse an occupied port. A dedicated website workflow
was added; hosted run 52625919943 passed at 51be0efb with the same counts.
See [website evidence](validation/launch-website.json).

## Reverse-proxy follow-up

Streaming client identity now delegates to the shared proxy policy. Uvicorn
preserves the actual socket peer so an inherited FORWARDED_ALLOW_IPS wildcard
cannot rewrite the peer before the application's allowlist check. XFF uses
the documented rightmost non-proxy rule before X-Real-IP. Real socket
regressions exercise disabled trust, an empty list, untrusted peers and a
trusted multi-hop chain.

The new [proxy verification runner](../scripts/verify_launch_proxy.py) uses
Caddy with HTTPS at the frontend and a verified HTTPS upstream, plus worker
TLS. It can exercise built browser streaming and retain a silent recording.
The [transport runbook](TLS_DEPLOYMENT.md) describes reproduction and the
explicit ephemeral browser certificate exception. The rebuilt installed wheel
passes local and two-worker proxy inference, mixed JSON/SSE clients, disconnect
cleanup, worker restart and the built browser check on Windows. The serving
selection passes 353 tests; a separate process passes 25 rate-limit integration
tests. These 378 cases include the former 294-test selection and must not be
added to it. [Proxy evidence](validation/launch-proxy.json) records package
hashes and scope. Hosted confirmation of this follow-up remains required.

General CI run 52625919852 at 51be0efb failed its workflow-path audit:
the audit ignored the website job's inherited working directory. The audit
now applies step, job and workflow precedence, with four regression cases.
All 42 workflow-audit checks pass locally. Glob existence checks stop at the
first match so local caches do not force a full recursive traversal. Hosted
confirmation remains a delivery gate.

Installed-package run 52632205494 at dc289d09 now passes on Windows and
Ubuntu: 353 serving tests plus 25 isolated rate-limit integration cases on
each platform, both pinned checkpoints, browser flows and the real HTTPS
proxy scenario. [Hosted proxy evidence](validation/launch-hosted-proxy.json)
records the platform-specific reports. The general CI result is separate.

An instruction-model proxy recording attempt reached the expected answer
and worker table but failed the browser deadline. Phase diagnostics localized
the stall to recording-context teardown. Recording now closes its page and
writes success only after the browser closes. Both runners retain ownership
of Node until teardown, and process cleanup covers descendants on Linux as
well as Windows. A real parent/child/sentinel regression checks that cleanup
preserves an unrelated process and is safe to repeat. Cleanup failures no
longer overwrite the primary verification error.

The revised built-client recording passes with TinyStories on Windows,
including actual inference and browser exit. The deadline remains 150
seconds. At that point, the full instruction-model proxy stress/recording
scenario was unverified: a further local attempt hit an HTTP read timeout after disconnect
probes, before the browser opened. A later resource sample showed 506 MiB
free out of 16,092 MiB with substantial memory compression; that observation
does not prove the cause of every timeout. Unrelated workloads were preserved.
[Lifecycle evidence](validation/launch-browser-lifecycle.json) retains the
failed cases and exact successful scope. CI now includes a recording and
the process-ownership regression. It also exercises the full instruction-model
HTTPS proxy scenario with recording, using the same deadlines. Hosted
confirmation later passed at eb0fde33 on both platforms, as recorded in
the current snapshot above. The earlier local failures remain failures.

The preview API reference now uses the same authenticated request generator
as the terminal request builder. The legacy browser sender, which omitted a
credential, and the duplicate SDK generator have been removed from public
entry points. The learning page follows the pinned instruction-model demo,
credential recovery, both layer ranges and shutdown, and removes illustrative
large-model logs and nonfunctional video cards. Twelve Chromium desktop/mobile
cases pass across the reference pages and builder, including local links,
anchors, copy/refusal behavior and viewport/header checks. These overlap the
previous builder cases. Forty-two workflow target checks and actionlint pass.
See [the page record](validation/launch-preview-reference.json). These static
checks do not add model or performance evidence; hosted website confirmation
and deployment remain separate.
