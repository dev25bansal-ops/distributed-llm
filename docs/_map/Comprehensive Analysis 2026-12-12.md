# Comprehensive Analysis — 2026-12-12

> **Scope:** full-tree refresh of the August 2026 audit registers (`Action Plan 01–07`,
> `Action Plan 2026-08-11.md`, `CLI-ANALYSIS.md`) against the tree on
> `worktree-bubbly-pondering-whisper` @ `894f7e59` (master tip `c7e3ee1e`).
> **Method:** deterministic signals first — test runs, ruff/bandit ratchets, CI/release
> run history, file inventory — then targeted code reads at the exact pins the signals
> named. Anything not verified against today's tree is marked **UNKNOWN**, never
> invented. Effort estimates are engineering hours for a single competent developer
> including tests, not elapsed calendar time.
>
> **How to read this document:** §1 is strategy. §2 is the actionable issue catalog
> with severity/priority/effort/dependencies/timeline per item. §3–§5 are
> enhancements, advanced features, and new additions (deliberately separated: §3
> improves what exists, §4 adds sophisticated capability, §5 adds new modules/
> integrations). §6 is the verification strategy. §7 goes beyond the requested
> categories (release engineering, docs honesty, monetization/compliance, repo
> hygiene). Appendix A is the closed-items ledger so nothing is re-litigated.

---

## 0. Measured baseline (today, 2026-12-12)

| Signal | Value | Source |
|---|---|---|
| Tracked `.py` files | 1,860 | `git ls-files` |
| Test files | 979 | `git ls-files tests/` |
| CLI commands | 168, all `--help` exit 0 | measured locally |
| `tests/cli` | 621/621 passed | local run |
| Full-tree tests | 12,146 passed / 0 failed (remote, 2026-12-10) | run log |
| Ruff ratchet | **GREEN 396/396** after `894f7e59` (merged via PR #22) | local run |
| Ruff `src/` F821 | 0 (clean) | `ruff check src/` |
| Bandit ratchet | **RED** — 2 new MEDIUM findings | local run |
| Coverage baseline | `0.0` bootstrap — **never recorded** | `.coverage-baseline.json` |
| Version | source `0.7.0`, PyPI serves `0.6.2.2` | `pyproject.toml:12`, PyPI |
| Release | 13 runs; `build-test` green runs 11–13, **0 publishes** (publish jobs code-fixed PRs #23–#25; `PYPI_API_TOKEN`/`VSCE_PAT` secrets unset) | run history §2.1 (runs 48991271583, 49000258757, 49005802566) |
| Largest files | `dist/ice_transport.py` 2,973 · `observability/capacity_planning.py` 2,871 · `dist/byzantine.py` 2,216 · `api/server.py` 1,983 · `core/coordinator.py` 1,911 lines | line counts |

The single most important fact about this project today: **the code is in far better
shape than the release pipeline.** The test suite is green locally and was green
end-to-end remotely; the release has run thirteen times with **zero publishes** —
runs 1–10 each failed on a different layer of the *gate* (never product tests),
run 10 exposed the soft/hard rlimit refinement (§2.1.1), and runs 11–13 passed
`build-test` three straight, peeling the publish layer instead (now code-fixed;
what remains is unset PyPI/VSCE secrets). §2.1 is therefore the
highest-priority section in this document.

---

## 1. Project Analysis & Strategic Opportunities

### 1.1 What the product actually is (honest positioning)

DistLLM is a distributed LLM inference runtime: one coordinator, N workers, pipeline
parallelism, speculative decoding, paged KV cache, OpenAI-compatible API, a 168-command
CLI, and integrations (LangChain, CrewAI, LlamaIndex, Dify, gRPC client). Its honest
competitive position — unchanged from August and still correct — is **not** raw speed.
vLLM/SGLang/TGI will win any single-GPU throughput benchmark. DistLLM wins where they
cannot play:

1. **Models too large for one device**, split across heterogeneous machines
   (the AMD-host run proved real inference over a real cluster).
2. **Household/second-machine capacity** — a spare GPU or a friend's PC becomes
   inference capacity (`OllamaBackendAdapter` exists at `backends/__init__.py:58,171`;
   the Ollama on-ramp is code-complete, see §1.3).
3. **Privacy-sensitive/local deployments** where a cloud API is not an option.

Every strategic recommendation below flows from those three. Anything aimed at
"fastest tok/s on one H100" is a losing fight and should not be funded (see §7.4
flag/delete list).

### 1.2 The five strategic moves from August — status today

| # | August move | Status 2026-12-12 |
|---|---|---|
| 1 | Close the perf/evidence gap: honest TTFT/ITL/throughput, fill empty benchmark tables, concede raw speed, win on "models you can't otherwise run" | **PARTIAL.** Benchmark harness exists (`benchmarks/run.py`, `engine_bench.py`, `run_competitive.py`, `results/spec-accept-rate.json`, `results/throughput-small.json`) but tables are still sparse — 2 result artifacts for a 1,860-file project. No published competitive table with methodology. |
| 2 | First-run win: one-command install (3 OSes), HF Spaces demo, 2-machine quickstart, fix cross-model KV contamination + dead RED metrics | **MOSTLY DONE except demo.** `install.sh` exists (two copies — root and `scripts/`; consolidate, §3.2). Cross-model KV contamination fixed (`cross_model_prefix_sharing.py:191-197` now skips `token_ids` mismatch). RED metrics fixed (`observability_middleware.py:122` records; mounted `server.py:994`). **No HF Spaces demo found** — still the single highest-leverage adoption item (§1.3). |
| 3 | Ollama multi-device on-ramp | **CODE COMPLETE, NOT PRODUCTIZED.** `OllamaBackendAdapter` registered (`backends/__init__.py:171`), HTTP-only, no client dep. What is missing is the *story*: docs/quickstart that takes an Ollama user to a 2-machine cluster in <10 minutes. |
| 4 | Monetize enterprise license + marketplace before managed cloud | **NOT STARTED, DOCS AHEAD OF CODE.** `docs/MARKETING.md` references a `billing` package; `src/distllm/billing/` **does not exist** (verified). This is now a docs-honesty defect (§7.2) before it is a revenue opportunity. |
| 5 | OpenAPI single-source-of-truth + SDK parity gating + flag/delete moonshots + backend conformance suite | **PARTIAL.** SDK parity tests exist; conformance is ad-hoc per backend. Moonshot modules (`dist/byzantine.py` 2,216 lines, DaaS marketplace, federated/DP, WebGPU, cloud spot arbitrage) still ship unflagged — see §7.4. |

### 1.3 Highest-leverage opportunities (ranked)

**O-1. Ship the release (v0.7.0) — P0.** Thirteen runs have left PyPI at 0.6.2.2
while source is 0.7.0. `build-test` has now passed three straight (runs 11–13);
the remaining blockers are unset `PYPI_API_TOKEN`/`VSCE_PAT` secrets (PyPI
uploads 403 in runs 11–13) plus a transient cosign `expired_token` in run 13.
No further code is expected on the critical path. Effort:
~1h to set secrets + rerun/move tag + verify. This is not a feature; it is the precondition for everything.

**O-2. HF Spaces demo — P1, effort 1–2 days.** A hosted, zero-install demo ("paste a
prompt, watch it run split across two workers") is the cheapest credible proof of the
"runs models you can't otherwise run" claim. Nothing comparable exists today. The
website already has the savings calculator and tabs; a demo link is a banner + a
Spaces deployment, not new product code.

**O-3. Ollama → cluster quickstart — P1, effort 4–8h docs + 1 test.** `ollama_backend`
is registered and HTTP-only. A tested quickstart doc (`OLLAMA.md` at repo root or
`docs/`) that walks: install Ollama on machine B → `distllm cluster join` → point the
coordinator at it → first completion. Add a CI smoke test that the backend registers
and answers the conformance probe (§6.3). This converts move #3 from code-complete to
user-complete.

**O-4. Honest benchmark tables — P1, effort 1 day + a GPU host.** Two JSON artifacts
is not evidence. Run `benchmarks/run_competitive.py` on one documented host, publish
TTFT/ITL/throughput vs vLLM on the *same* hardware with methodology, and concede the
single-GPU gap explicitly while showing the multi-device rows vLLM cannot produce.
The August plan had this right; it is still undone. `BENCHMARKS.md` does not exist at
repo root (verified) — create it as the single evidence page.

**O-5. Record the coverage baseline — P1, effort 30 min once O-1 lands.** The coverage
ratchet has been inert since bootstrap because no full green chunked run has completed
(`.coverage-baseline.json` = `0.0`). The first green release run records it by design.
Until then the project's ~43% whole-tree coverage is unguarded against regression.

**O-6. Consolidate `install.sh` — P2, effort 1h.** Two copies (root + `scripts/`)
will diverge. Keep `scripts/install.sh`, make root a symlink or delete it, and verify
the `distllm.ai/install.sh` URL in the header resolves to the maintained copy
(currently the header advertises a domain with no verified hosting).

**O-7. Enterprise/billing honesty-or-code decision — P2, effort 2h decision, code
1–2 weeks if chosen.** Either build the minimal `billing` package the marketing doc
promises (usage metering already exists — `usage_meter.py` was fixed F-024; this is
packaging, not invention) or correct `docs/MARKETING.md`. Do not leave a nonexistent
package in customer-facing docs (§7.2).

### 1.4 Competitive differentiation — what to say and what not to say

- **Say:** "Run a 70B model across the GPUs you already own." (Proven on the AMD host.)
- **Say:** "Privacy mode: prompts never leave your machines; encrypted-activation
  lending exists" — **only after ADV-06 ships** (§4.2). Today it is an open item, not
  a claim.
- **Do not say:** throughput leadership, "faster than vLLM", or benchmark numbers
  without a methodology page. The two stored result JSONs must not be cherry-picked
  into marketing copy.

---

## 2. Issues & Required Fixes

Severity: **C** Critical (blocks release / data loss / exploitable), **H** High
(user-visible wrong behavior or security exposure), **M** Medium (degraded quality,
maintainability risk), **L** Low (cosmetic/hygiene). Priority P0 = do now, P1 = this
release cycle, P2 = next cycle, P3 = backlog.

### 2.1 Release engineering (the thirteen-run saga — read this first)

**Context.** Every `v*` tag triggers `release.yml`; `build-test` gates all publish
jobs. Thirteen runs, **zero publishes** — PyPI still serves
0.6.2.2. Runs 1–10 each peeled exactly one `build-test` gate layer; runs 11–13
passed `build-test` and peeled the publish layer instead:

| Run | Failure layer | Fix |
|---|---|---|
| 1 | Bare `ruff check src/` in release.yml (367 findings incl. 5 real F821 crashes) diverged from CI ratchet policy | PR #14: mirror CI ratchet; baseline 396; fix F821 imports |
| 2 | Pytest collection: no protobuf generation, no `cli` extra, single-process whole tree OOM-killed, unreachable `--cov-fail-under=80` | PR #15: mirror CI test job (chunked, generated protos) |
| 3 | 20 FAILED: missing `observability` extra, aiortc assumption, Fernet private-attr assertion, outlines-flag demand, help-text scraping, `TimeoutError` mishandling, timing ratio | PR #16 |
| 4 | 8 failures: protobuf floor drift (7.35 vs required 7.35.1), undeclared `jsonschema` + `pytest-rerunfailures`, platform-gated test, stale TODO-inversion test, timing 309× | PR #17 |
| 5 | 1 failure: `test_mutation_floor` vs global 60s pytest timeout | PR #18 (600s budget) |
| 6 | **Zero test failures**, still failed: coverage `MemoryError` in `flush_data` at save | PR #19: per-chunk `COVERAGE_FILE` + single combine |
| 7 | Compression race failure + MemoryError **persisted** (append theory disproven) | PR #20: deterministic compression test |
| 8 | Zero test failures; MemoryError persisted (thread-concurrency theory disproven, config reverted) | Root cause found: §2.1.1 |
| 9 | Died at **ruff ratchet before tests**: PR #21's own `try/except: pass` introduced SIM105 61 > baseline 60 | `894f7e59`, merged via PR #22: `contextlib.suppress`, import order fixed; ratchet green 396/396 |
| 10 | `build-test` failed: a3/e4 chunks passed all tests, then coverage `flush_data` `MemoryError` persisted | Root cause refined: PR #21's restore failed silently (soft/hard limit — §2.1.1). PR #23: soft-only lowering, `try/finally` around post-apply body, restore failures log ERROR |
| 11 | **`build-test` PASSED first time**; publish jobs failed: SBOM CLI, docker 12.1 base tag, vscode types + SVG icon, 6 integration READMEs, twine 403 ×5 | PR #24 fixed the code-side publish defects |
| 12 | `build-test` green again; SBOM + helm pass; all 10 integrations build; docker 12.1 then failed on `python3.12` missing from ubuntu22.04 | PR #25: deadsnakes PPA in the 12.1 image |
| 13 | `build-test` green 3rd straight; docker 12.6 image **built + pushed**, failed only at cosign (Fulcio `expired_token` — transient); vscode packaged (publish needs `VSCE_PAT`); PyPI uploads still 403 | `PYPI_API_TOKEN` + `VSCE_PAT` secrets unset (`gh secret list` empty) — the only remaining blocker |

#### 2.1.1 Root cause (run 8) — a real product bug, not a CI bug

`src/distllm/core/plugin_sandbox.py` `run_isolated()` applies `RLIMIT_AS` (512 MB)
in-process via `resource.setrlimit` and — before PR #21 — **never restored it**. In any
long-lived process past 512 MB virtual address space (i.e. any process that has
imported torch), the lowered cap silently blocks all later large allocations. In CI
the first victim was coverage.py's `flush_data` copy at save time (`MemoryError`,
pytest INTERNALERROR, exit 3) even though every test had passed. Locally it never
fires: Windows has no `resource` module, so the rlimit path is skipped. **In
production this meant any caller of `run_isolated` permanently poisoned its own
process limit.** Fixed by PR #21 (restore in `finally` + POSIX regression test
`test_run_isolated_restores_rlimits_after_return`); run 9 then caught the fix's own
lint slip, fixed locally in `894f7e59` (merged via PR #22). Run 10 then showed the
first fix was still incomplete: `_apply_rlimits` lowered **both** the soft and hard
limits (`(limit, limit)`), and an unprivileged process cannot re-raise a lowered hard
limit — so the restore failed with EPERM and `contextlib.suppress` hid it. PR #23
fixed this properly: lower the **soft limit only**, wrap the whole post-apply body in
`try/finally`, and log restore failures at ERROR instead of suppressing them.
Run 11 — the first green `build-test` — proved it.

Lessons recorded so they are not re-paid: (a) read the implicated code before
theorizing about coverage internals; (b) two wrong theories (append-mode accumulation,
thread arcs) were each disproven by a full CI run — expensive; (c) a gate that has
never passed end-to-end will keep finding one new layer per run, so budget for
iteration, don't promise a date after the first failure. (d) The soft/hard lesson
from run 10: lowering the hard rlimit is a one-way door for an unprivileged process —
restore can fail EPERM, and a suppressed failure is worse than a loud one. Lower soft
only, restore in `finally`, log at ERROR (PR #23).

**Run 14 checklist.** Set the `PYPI_API_TOKEN` and `VSCE_PAT` repository secrets
(both unset today — `gh secret list` is empty), then either rerun the failed publish
jobs on run 13 (49005802566) or move the `v0.7.0` tag to the current master tip and
trigger a fresh run — legitimate only while PyPI still lacks 0.7.0 (probed absent
after runs 11, 12 and 13; once a publish succeeds, REL-4 freezes the tag forever).
Then verify PyPI serves 0.7.0 and the GitHub Release exists. The cosign
`expired_token` failure in run 13 was transient (Fulcio) and needs no code change.

**Open items (this section):**

| ID | Issue | Sev | Pri | Effort | Depends on | Timeline |
|---|---|---|---|---|---|---|
| REL-1 | Land `894f7e59` (SIM105 suppress fix): push branch → PR → merge to master — **DONE (PR #22)** | C | P0 | 30 min | — | done |
| REL-2 | Move `v0.7.0` tag to new master tip (valid **only** because runs 1–13 published nothing; PyPI probed after runs 11/12/13: 0.7.0 absent every time, so the tag remains movable) | C | P0 | 15 min | REL-1 | done for runs 10–13; re-check before any future move |
| REL-3 | Release run: monitor `build-test` → all publish jobs → verify GitHub Release + PyPI serves 0.7.0. `build-test` green runs 11–13; remaining: set `PYPI_API_TOKEN` + `VSCE_PAT` (both unset), rerun failed jobs or move tag, verify PyPI | C | P0 | 1–2h (mostly wait) | REL-2 | now |
| REL-4 | **After first successful publish: never move the tag again.** Any later fix is a new version (0.7.1). | C | P0 | — | REL-3 | permanent rule |
| REL-5 | Record real coverage baseline on first green run (ratchet design intent; bootstrap `0.0` since project start) | H | P1 | 30 min | REL-3 | this cycle |
| REL-6 | Master CI reds outside the release path remain uninvestigated: `test-macos`, `docker-compose-integration`, `security-container`, Windows legs | H | P1 | 2–4h triage | REL-1 | this cycle |

### 2.2 Security — still-open and partial items

The August P0 security set is largely closed (Appendix A). What remains is
**opt-in enforcement** (SEC-1, SEC-3; SEC-2 is fail-closed by default — see its
row): the protections exist but only activate when the operator
opts in. Each item below names the exact code path so the fix is a default flip plus
tests, not new cryptography.

| ID | Issue | Sev | Pri | Effort | Evidence today | Fix |
|---|---|---|---|---|---|---|
| SEC-1 | QUIC transport: client falls back to `CERT_NONE` without a configured CA (`dist/p2p/quic_transport.py:637-647`); server never verifies clients at TLS layer. On-path impersonation possible in default P2P mode. | H (CVSS 8.1 class, mitigated) | P1 | 4–8h | `config.verify_mode = ssl.CERT_NONE` at :642 when `DISTLLM_QUIC_CA` unset; loud warning at construction | Default to `CERT_REQUIRED` with a bundled/generated CA pinning story, or fail closed with an explicit `--insecure-quic` escape hatch that logs at ERROR. Add MITM regression test (fake peer cert rejected). |
| SEC-2 | Kademlia DHT STORE: **re-verified 2026-12-22 — default is fail-closed.** Unsigned STORE is rejected unless `shared_secret` is set or `allow_unauthenticated=True` is passed explicitly (legacy open mode is opt-in and loud, `kademlia_dht.py:577-619,973-975`); `DISTLLM_DHT_REQUIRE_SECRET=1` refuses construction without a secret (`:590-598`). The earlier description ("legacy loud-warning mode otherwise") is stale — it predates `5bb1b086` (2026-08-25). Treat as closed, or narrow to the opt-in legacy path | H (CVSS 8.8 class, opt-in) | P1 | 2–4h | `kademlia_dht.py:577-619,973-975,1017-1030` read 2026-12-22; tests `tests/dist/test_kademlia_dht.py::TestFailClosedDefault` + `TestLegacyOptIn` | Remaining ask only: deprecation warning + removal date for `allow_unauthenticated`. |
| SEC-3 | Federated LoRA merge: cap + Ed25519 enforced only once a node key is registered; unkeyed nodes backward-compatible (`federated_merge.py:193` area) | H (CVSS 8.8 class, opt-in) | P1 | 4h | Partial closure recorded | SEC-2 has landed (shared-secret plumbing exists); now require key registration for merge participation. Test: unkeyed adapter rejected. |
| SEC-4 | Pipeline gRPC TLS default — **verify, likely closed.** `create_node_client(use_tls=True)` at `node_client.py:202`; Dec-10 register claims "C5 TLS-by-default fixed". Scout flagged ambiguity between registers. | M | P1 | 1h verify + test | `use_tls: bool = True` at :202, :273 | Add a regression test asserting plaintext construction is impossible without explicit `use_tls=False`; close the register ambiguity in writing. |
| SEC-5 | Aether secure aggregation: round-mixing fixed (F-018, `_received_rounds` at `federated_finetuner.py:161-165,376-382`); single-seed mask cancellation claimed ("masks actually cancel") but not independently re-verified this pass | M | P2 | 4h verify | PROD register | Property test: sum of masked updates == sum of plain updates for n≥3 parties including a dropout. Publish the test; close or reopen on evidence. |
| SEC-6 | Bandit ratchet RED: B615 `cli/model_ops.py:72` (bandit misreads `snapshot_download(**kwargs)`) + B310 `core/plugin_marketplace.py:98` (`urlopen`, existing `# noqa: S310` not honored by ratchet) | M | P1 | 1h | Both sites read this pass — benign class | Triage deliberately: `# nosec` with justification comments (not bare noqa), then `bandit_ratchet.py --update`. Never `--update` without reading the finding. Note: bandit gate is **not** in the release `build-test` path (verified) — it does not block REL-1..3. |

Reproduction sketches (expected vs actual):

- **SEC-1:** configure two QUIC peers with no `DISTLLM_QUIC_CA`; interpose a third
  party presenting any self-signed cert → handshake succeeds (actual) vs "certificate
  required" rejection (expected).
- **SEC-2:** with no `shared_secret` and default construction, send an unsigned DHT STORE for another node's key → **rejected** with `invalid or expired store token` (actual today: fail-closed since `5bb1b086`, `kademlia_dht.py:1017-1030`; test `tests/dist/test_kademlia_dht.py::TestFailClosedDefault::test_unsigned_store_rejected_by_default`). Only `KademliaDHT(allow_unauthenticated=True)` restores the legacy stored-with-a-warning path (`TestLegacyOptIn`). The original "stored with a warning (actual)" sketch is stale.
- **SEC-3:** submit a federated LoRA adapter from an unkeyed node with an oversized
  `dataset_size` → merged (actual, backward-compat mode) vs rejected (expected).
- **SEC-6:** `python scripts/ci/bandit_ratchet.py` → exit 1 listing the two findings
  above (actual today) vs exit 0 after triage (expected).

### 2.3 Correctness bugs — open

| ID | Issue | Sev | Pri | Effort | Evidence | Fix |
|---|---|---|---|---|---|---|
| BUG-1 | gRPC client integration imports a proto that was never shipped: `integrations/grpc_client/src/distllm_grpc/client.py:91-96` imports `distllm_grpc.proto`; JSON fallback at :206 masks it. 3 grpc_client test failures noted as "not related" in the September register and still present. | H | P1 | 4–8h | Scout-verified still open today | Ship the `.proto` + generated stubs in the package (mirror the main tree's `generate-protobuf` action), or delete the import and make JSON the explicit contract. Either way remove the silent fallback. |
| BUG-2 | ModelHub cache layout — **reclassified**: full snapshots now correctly use `cache_dir` (`model_hub.py:362-366`); sharded downloads deliberately use `local_dir` (:203, :216) to lay out layer subsets. The September "F-033 still remaining" note predates this shape. | L | P2 | 1h docs | Code read this pass | Close F-033 with a comment at :362 explaining cache_dir-vs-local_dir; add one test asserting a sharded model resolves from `local_dir` after download. No behavior change expected. |
| BUG-3 | Tree speculative verifier off-by-one — **CLOSED, verified in code today.** Was UNKNOWN in the scout pass; read directly: `pos = prefix.shape[1] - 1 + j` at `tree_speculative_decoder.py:354` with the alignment comment at :349-353 matching `speculative_decoder.py` convention. | — | — | — | Code read 2026-12-12 | None. Listed here so the register stops carrying it as open. |
| BUG-4 | Live-cluster model-load probe never completed end-to-end: `/api/models/load` located (needs `model-admin` role), health/auth verified live, but no real inference over the HTTP model API was ever proven (AMD host destroyed first). `distllm model load/unload` 404'd on 2026-11-10; CLI register says fixed since — **unverified against a live host.** | H | P1 | 2–4h on any GPU host | Memory registers | On next available GPU host: `POST /api/models/load` → completion → unload, plus the CLI equivalents; record the transcript in the register. Until then this is the project's largest unverified surface. |
| BUG-5 | Live multi-node health eviction still open as of 2026-11-14 ("health manager never started" was fixed; eviction of a dead node from a live cluster was not proven). No Dec counter-evidence. | M | P1 | 4h | Memory register | Two-node live test: kill worker mid-traffic, assert coordinator stops routing within the probe interval and re-admits on return. |

### 2.4 Performance bottlenecks (measured)

| ID | Bottleneck | Sev | Pri | Effort | Metric |
|---|---|---|---|---|---|
| PERF-1 | `observe` metrics scrape was synchronous per request: 5.4–5.6s against a dead coordinator, blowing client timeouts. **Fixed** (`c1efd79e`): `_safe_print` guards + 5s-TTL per-URL cache in `cli/observe.py`. | — (closed) | — | — | 5.38s → cache-served; `tests/cli` 621/621 |
| PERF-2 | Import weight: `import distllm.core.differential_privacy` → 524 MB RSS, torch loaded transitively; `distllm.security.tee` → 529 MB. Lazy `__getattr__` exists in `distllm/__init__.py` and `core/__init__.py` but heavy submodules still pull torch at import. | M | P2 | 1–2 days audit | RSS probes, this pass |
| PERF-3 | Whole-tree coverage ≈43.4% measured; the historical `--cov-fail-under=80` gate was unreachable and has been removed in favor of the ratchet. Risk is now the opposite: with baseline `0.0`, any regression passes until REL-5 records reality. | M | P1 | see REL-5 | Coverage runs 6–8 logs |
| PERF-4 | No published latency/throughput evidence (O-4). `benchmarks/results/` holds exactly 2 artifacts (`spec-accept-rate.json`, `throughput-small.json`). | H (credibility) | P1 | 1 day + host | Directory listing, this pass |

Fix for PERF-2: audit the import graph for `core/__init__.py` lazy map completeness —
every heavy submodule (torch, transformers) must be behind `__getattr__`, with a CI
test asserting `import distllm` does not load torch (`sys.modules` check). transformers
is already not loaded by the DP import; torch is the offender via DP/tee chains.

### 2.5 Code quality

Measured ruff totals (`src/` + `tests/`): I001 556, SIM105 88, SIM117 82, W292 69,
F841 59, F821 58, F811 51, SIM102 49, F541 38, E741 36, SIM108 32, N806 32, UP006 32,
UP035 27, E702 18… The ratchet (396 findings, per-rule counts, fails only on growth)
is the control; the raw totals are backlog, not blockers. Two structural defects
manufacture findings and should be fixed at the root:

| ID | Issue | Sev | Pri | Effort | Fix |
|---|---|---|---|---|---|
| CQ-1 | Ruff `target-version = "py310"` (`pyproject.toml:385,389`) while `requires-python = ">=3.11,<3.15"` (:22). Manufactures false F821s (`BaseExceptionGroup` ×2 and future py311+ names). | M | P1 | 15 min | Set `py311` in both places; re-run ratchet; expect a small baseline *decrease* — review the diff line by line before `--update`. |
| CQ-2 | Genuine test F821s: `Any` ×29, `SchemaConverter` ×17, `Request` ×3, `GBNFGrammar` ×2, singletons ×5 — all in `tests/`; `src/` is F821-clean. Mostly annotation-only under `from __future__ import annotations` (runtime-safe, still defects; one `Any` at runtime would be a NameError). | M | P1 | 2–3h | Add missing imports; for `SchemaConverter` decide per-file whether the test or the import is stale. Then baseline update in the same PR, with the ratchet diff attached to the PR description. |
| CQ-3 | Largest files exceed reviewable size: `dist/ice_transport.py` 2,973, `observability/capacity_planning.py` 2,871, `dist/byzantine.py` 2,216, `api/server.py` 1,983, `core/coordinator.py` 1,911 lines. | M | P2 | days, incremental | Split along existing seams (server.py already has route modules; coordinator split is PROD O-06, status UNKNOWN — verify before scheduling). Rule going forward: no new file >800 lines without a note in the PR. |
| CQ-4 | `src/distllm/cli/main.py` slimming (F-20): 2,293 lines at the CLI-ANALYSIS base `df1404c3` (now 1,652 after the 2026-12-09 split `5dd1472f`), aspiration ~600 via assembly+implementation split. Blocks F-08/F-09/F-12/F-17/F-19-class cleanups per CLI-ANALYSIS. | M | P2 | 2–3 days | Do the split mechanically (move command bodies out, keep registration), behavior-identical, full CLI suite after each move. |
| CQ-5 | TODO/FIXME debt is *low*: only 5 markers in tracked `.py`. The debt lives in registers instead — open items scattered across `docs/_map/`, `CLI-ANALYSIS.md`, and memory files with no single tracker. | L | P2 | 2h | This report's §2 tables are the consolidation; link them from a `docs/_map/00` index entry and stop adding parallel registers. |

### 2.6 Architectural problems

| ID | Problem | Sev | Pri | Effort | Notes |
|---|---|---|---|---|---|
| ARCH-1 | Middleware ordering is implicit: 21 `app.add_middleware()` calls in `api/server.py` (17 unconditional + 4 conditional on env/ImportError) execute in reverse registration order with no single ordered constant. The August claim "Dedup executes outside Auth/RateLimit/PromptInjection" is **stale — re-verified 2026-12-22**: reorder `2c3a99c9` (2026-08-23) registered Dedup BEFORE Auth, so it now runs AFTER auth (`server.py:608-615` comment + registration; `tests/api/test_dedup_middleware.py:588-590` "dedup runs AFTER auth"; fingerprint tenant-scoping at `dedup.py:36-45,143-145` verified 2026-12-22). The *structural* hazard remains: any future reordering silently re-breaks accounting. `tests/api/test_middleware_order_assertion.py` exists and asserts RateLimit/Auth, Auth/Quota, Quota/PluginHook, Auth/DocsAuth, CSRF/Auth, CSRF/SecurityHeaders — but has no Dedup assertion. `ObservabilityMiddleware` is now mounted (`server.py:994`) — that half is closed. | H | P1 | 4–8h | Introduce `MIDDLEWARE_ORDER` constant + startup chain dump behind env flag + probe tests (August AP03 design, still sound; extend the existing `test_middleware_order_assertion.py` with a Dedup-inside-Auth assertion). Dedup tenant fix: keep, and add the regression test that would have caught the original leak (exists as `test_unauthenticated_replay_does_not_hit_authenticated_cache`). |
| ARCH-2 | Moonshot modules ship unflagged alongside the core path (Byzantine 2,216 lines, DaaS marketplace, federated/DP, WebGPU, cloud spot arbitrage). Unclear to users (and verifiers) what is production vs exploratory. | M | P2 | 1 day | Add `EXPERIMENTAL` markers in module docstrings + docs index tiering; gate imports behind extras where they already are optional; see §7.4 for the flag/delete criteria. |
| ARCH-3 | Plugin sandbox runs **in-process** on the RLIMIT path (the REL root cause). In-process isolation is fundamentally fragile: rlimits restored (PR #21/#23) but netns/seccomp paths are process-wide and irreversible by design — the "documented in code" qualifier is **UNKNOWN — re-verify** (re-read 2026-12-22: `plugin_sandbox.py:426-510` documents what `unshare(CLONE_NEWNET)` and the seccomp filter do, but not that they are irreversible; only the rlimit hard-limit path is called irreversible, `:357`). | H | P2 | 1–2 weeks | Move plugin execution to a subprocess boundary (multiprocessing/forkserver on POSIX, subprocess elsewhere) so isolation failures die in the child. Keep the in-process path only behind an explicit `level=INPROCESS` opt-in (note: `INPROCESS` is not a current `IsolationLevel` member — `:231-243` has FULL/NETNS/RLIMIT/OFF — so this is a new level to add). The restored-rlimit regression test stays either way. |
| ARCH-4 | Dependency-split confusion: PyPI `distllm 0.6.2.2/1.0.2` on PATH shadows this repo's CLI from a bare `distllm` invocation (verified repeatedly). Users installing from source still hit the stale script. | M | P2 | 4h | Docs: install via `pip install -e .` in a venv / verify entry point is `distllm.cli.main:main`. Code: consider a startup version-vs-metadata check in `main.py` (`importlib.metadata` version vs `__version__`) with a warning on mismatch. |

### 2.7 Technical debt summary

| Item | Effort to clear | Business impact if not cleared |
|---|---|---|
| Release gate never green end-to-end (REL-1..5) | ~1h secrets + rerun + verify (build-test green runs 11–13) | No PyPI releases; 0.7.0 stranded; coverage baseline never recorded |
| Ruff backlog beyond ratchet (1,227 findings in the top 15 rules alone; full total higher) | weeks of opportunistic cleanup | Review noise; ratchet prevents growth but not rot |
| Test F821s (CQ-2) | 2–3h | Latent NameErrors in test code; one runtime `Any` away from a red suite |
| Coverage baseline 0.0 (PERF-3) | 30 min post-release | Silent coverage regression |
| Two `install.sh` copies (O-6) | 1h | Divergent install paths; support burden |
| grpc_client proto missing (BUG-1) | 4–8h | Integration silently on JSON fallback; 3 red tests normalized |
| Master CI non-release reds (REL-6) | 2–4h triage | macOS/Windows/docker legs unproven; release gate masks them |

---

## 3. Enhancements & Modifications

Improvements to components that exist. August Action Plan 03 items marked CLOSED in
Appendix A are not repeated here; what follows is what remains against today's tree,
plus refinements discovered during the release saga.

### 3.1 API server

| ID | Enhancement | Effort | Benefit / trade-off |
|---|---|---|---|
| ENH-1 | `MIDDLEWARE_ORDER` constant + startup chain dump + probe tests (ARCH-1). The August AP03 design stands: one ordered list, `DISTLLM_DEBUG_MIDDLEWARE=1` prints the effective chain at startup, `test_middleware_order.py` asserts Auth wraps Dedup and Observability is outermost. | 4–8h | Kills a class of silent accounting/auth bypasses. Trade-off: refactor touches the hottest file in the repo (`server.py`, 1,983 lines) — do it as its own PR with the probe tests first. |
| ENH-2 | Dedup accounting re-entry: cache hits currently return before accounting (the August design). Tenant-scoped fingerprints fixed the leak (`dedup.py:36-45`); hits should still increment usage counters and emit `X-Dedup-Cache: hit`. | 2–4h | Correct billing/metering on dedup hits. Depends on ENH-1 ordering probe. |
| ENH-3 | `RequestLatencyInfo` freeze-on-complete was fixed (F-022, PROD register) — regression-guard it with a property test that reads `elapsed_ms` twice 1s apart on a completed record and asserts equality. The August bug (live clock on completed records corrupting SLA percentiles) is exactly the kind that returns silently. | 1h | Cheap insurance on a metric customers are quoted against. |

### 3.2 CLI & onboarding

| ID | Enhancement | Effort | Benefit / trade-off |
|---|---|---|---|
| ENH-4 | Consolidate `install.sh` (O-6): keep `scripts/install.sh` as the single source, root copy becomes a 3-line shim or is deleted. Verify the advertised `distllm.ai/install.sh` URL actually serves it — if the domain isn't wired, the header comment is a broken promise; fix the comment or wire the URL. | 1h | One install path to maintain and test. Smoke-test in CI on ubuntu (shellcheck + dry-run) so it can't rot silently. |
| ENH-5 | `main.py` assembly/implementation split (CQ-4/F-20): move command bodies into per-group modules, keep registration in `main.py`. Mechanical, behavior-identical. | 2–3 days | Unblocks the F-08/F-09/F-12/F-17/F-19 cleanup class and cuts review size per PR. Trade-off: large diff; do group-by-group with suite runs between. |
| ENH-6 | Version-shadowing guard (ARCH-4): at CLI startup, compare `importlib.metadata.version("distllm")` against the source `__version__`; warn on mismatch. Directly addresses the stale-PyPI-script trap hit repeatedly this session. | 2h | Turns a silent wrong-binary failure into an actionable message. |

### 3.3 Core engine

| ID | Enhancement | Effort | Benefit / trade-off |
|---|---|---|---|
| ENH-7 | Lazy-import completeness (PERF-2): extend the PEP 562 maps in `distllm/__init__.py` / `core/__init__.py` so torch-backed submodules load on attribute access; CI test asserts `import distllm` leaves `torch` and `transformers` out of `sys.modules`. | 1–2 days | CLI help, config validation, and tooling stop paying a ~500 MB import tax. Trade-off: lazy attribute errors surface later — mitigated by the CI test plus `distllm doctor` import probe. |
| ENH-8 | Plugin sandbox subprocess boundary (ARCH-3). Keep `run_isolated` API stable; change the RLIMIT-level implementation to forkserver/subprocess with the same result/error contract. | 1–2 weeks | Isolation failures stop being process-fatal. This is the structural fix behind the thirteen-run saga's root cause (runs 11–13 proved the soft-only rlimit restore, PR #23; a subprocess boundary removes the class entirely); the rlimit-restore fix remains as defense in depth for the in-process fallback. |
| ENH-9 | Publish benchmark evidence (O-4/PERF-4): `BENCHMARKS.md` at repo root, generated by `benchmarks/run_competitive.py` on a documented host, with methodology inline (hardware, versions, seeds). CI job `benchmark-regression.yml` already exists — wire it to fail on >10% regression so the table stays honest. | 1 day + host time | The credibility gap closes with data instead of adjectives. Trade-off: publishing honest numbers includes unfavorable rows — that's the point. |

### 3.4 Distributed layer

| ID | Enhancement | Effort | Benefit / trade-off |
|---|---|---|---|
| ENH-10 | QUIC/DHT/merge default flips (SEC-1/2/3) as one "secure by default" release slice, with migration notes and env escape hatches that warn loudly and carry a removal version. **Re-verified 2026-12-22: the DHT half (SEC-2) already landed** (`5bb1b086`, fail-closed default + `DISTLLM_DHT_SECRET`/`DISTLLM_DHT_REQUIRE_SECRET`); remaining flips are SEC-1 and SEC-3. | 1–2 days total | Defaults stop being the vulnerability. SEC-2's landed plumbing is the template for the other two. |
| ENH-11 | Ship the gRPC proto (BUG-1): add `distllm_grpc.proto` generation to the integrations build (reuse `.github/actions/generate-protobuf` pattern), delete the JSON fallback silent path, assert stub presence in the integration's test suite. | 4–8h | The integration works as documented instead of degrading invisibly. |

---

## 4. Advanced Features

Sophisticated capabilities that would materially change the product's position.
Each is gated on the §2 release work — none of these should start while the
release remains unpublished (thirteen runs, 0 publishes; runs 11–13 green in
`build-test`, blocked only on unset secrets), because none can ship until the gate passes anyway.

### 4.1 ADV-03 — ICE/STUN/TURN internet joins (OPEN)

**What:** `cluster join` over the public internet via ICE negotiation with STUN/TURN
relay fallback (`dist/ice_transport.py`, 2,973 lines, exists). **Why it matters:**
removes the "same LAN or VPN" constraint — the difference between a household tool
and an internet-scale lending pool. **Effort:** 3–5 days. **Dependencies:** ICE
transport tests on real NAT types (needs two hosts behind different NATs — the
destroyed AMD host is gone; any VPS pair works); TURN credentials handling in config.
**Risk:** NAT matrices are environment-dependent; ship with a `distllm doctor --net`
probe that reports the user's NAT type and whether direct/relayed ICE is expected.

### 4.2 ADV-06 — Encrypted activations for lent capacity (OPEN)

**What:** `cluster join --lend --privacy`: a lender contributes compute without
seeing prompts/activations (homomorphic-style masking or TEE-backed execution;
`security/tee.py` exists; whether it is import-guarded is **UNKNOWN — re-verify** (no top-level import guard found: `cryptography` is imported unconditionally at `security/tee.py:46-51`, and no module in `src/` imports it; the module is a self-described SCAFFOLD software simulation, header lines 1-33). **Why it matters:** unlocks the
"borrow a stranger's GPU" story — the strongest moat candidate in the August plan.
**Effort:** 2–4 weeks (research-grade). **Dependencies:** SEC-1/2/3 default flips
(encrypted activations over an unauthenticated channel is theater); a threat model
document before code. **Honesty gate:** do not market this until the threat model is
written and the crypto is reviewed — the August DP-inference episode (budget charged,
no noise applied, CVSS 6.5) is the cautionary tale, now closed by fail-closed rewrite.

### 4.3 ADV-07 — Merkle-tree P2P model distribution (OPEN)

**What:** `model share`: content-addressed, verifiable model blob distribution over
the existing gossip/DHT layer (Merkle roots pinned in DHT records). **Why it
matters:** multi-GB model pulls are the worst part of the two-machine quickstart;
peer distribution with integrity proof fixes both speed and trust. **Effort:** 1–2
weeks. **Dependencies:** SEC-2 (authenticated DHT STORE — unverified distribution
over an unauthenticated DHT is a poisoning vector).

### 4.4 ADV-08 — Household federation (OPEN)

**What:** `cluster federate`: multiple independent coordinators (two homes, a home +
a VPS) federating capacity under one logical endpoint. **Why it matters:** the
natural product shape for the Ollama on-ramp audience. **Effort:** 2–3 weeks.
**Dependencies:** ADV-03 (cross-NAT), BUG-5 (proven health eviction — federation
before eviction is how you get silent empty clusters).

### 4.5 ADD-11 — `benchmark submit` + public leaderboard (OPEN)

**What:** users submit `run_competitive.py` results; a static leaderboard page
(GitHub Pages, matching the website deploy path) ranks hardware/model configs.
**Why it matters:** converts O-4's one-off evidence into a living asset and gives
the community a reason to contribute hardware diversity the project can't buy.
**Effort:** 3–5 days. **Dependencies:** ENH-9 (methodology + regression gate first —
a leaderboard without methodology is a marketing liability).

**Sequencing:** ADV-03 → ADV-07 → ADV-08, with ADV-06 as a parallel research track
gated on its threat model. ADD-11 lands after ENH-9. None before REL-1..3.

---

## 5. New Additions

New modules, components, and integrations. Kept deliberately small and practical;
the repo's problem is unshipped evidence, not missing surface area.

| ID | Addition | Effort | Value |
|---|---|---|---|
| NEW-1 | **HF Spaces demo** (O-2): a Gradio/Chainlit Space that runs a small model split across two CPU/GPU workers, linked from the website hero. | 1–2 days | First zero-install proof of the core claim. Highest adoption leverage per hour in this document. |
| NEW-2 | **`billing` package OR marketing correction** (O-7): minimal package wrapping `usage_meter` (already fixed, F-024) with per-tenant quota/invoice export — or strike the references from `docs/MARKETING.md`. Decide, don't drift. | Decision 2h; code 1–2 weeks | Closes a docs-honesty defect; if built, opens the enterprise motion August move #4 wanted. |
| NEW-3 | **Ollama quickstart doc + smoke test** (O-3): `docs/OLLAMA.md` tested by a CI job that registers the backend and runs the conformance probe against a stub HTTP server. | 4–8h docs + 2h test | Converts code-complete backend into a user-visible on-ramp. |
| NEW-4 | **Backend conformance suite**: one parametrized contract test consumed by every `BackendAdapter` (vLLM, llama.cpp, ONNX, Triton, NIM, MLX, WebGPU, Ollama, TGI + builtins) — generate, stream, error shape, capability flags. | 2–3 days | August move #5's missing half. New backends become one-file additions with a green contract. |
| NEW-5 | **`distllm doctor --net`** probe (supports ADV-03): NAT type, UDP reachability, TURN config check, printed as pass/fail lines like the rest of doctor. | 4h | Turns "internet join doesn't work" from a support thread into a self-diagnosis. |
| NEW-6 | **Release-candidate dry-run workflow**: on every PR to master, run `release.yml`'s `build-test` job (not publish) against the merge result, so gate regressions surface on merge day — not on tag day, thirteen runs later. | 2–4h YAML | The thirteen-run saga cost ~2 months of wall-clock because the gate only ran on tags (runs 1–10 all red; runs 11–13 green in `build-test`). This is the single cheapest insurance in the document. |
| NEW-7 | **CodeGraph index** (`.codegraph/` absent — verified): `codegraph init` once, then structural queries (call chains, blast radius) replace ad-hoc grep during audits. | 15 min | Faster, more reliable impact analysis for the next audit; the August audit's manual call-chain work is the cost baseline. |

---

## 6. Verification & Testing Strategy

### 6.1 What exists (measured)

979 test files; full tree 12,146 passed / 0 failed on the remote host (2026-12-10,
`-m 'not slow and not benchmark'`, two hypothesis-mmap files ignored);
`tests/cli` 621/621; `tests/dist` 6,407 passed after the mock-removal batch.
Chunked per-directory CI with per-chunk coverage files; ruff + bandit + coverage
ratchets; mutation floor (`tests/mutation`, FLOOR=70 on `cache/crdt.py`).

### 6.2 Gaps and the strategy to close them

| ID | Gap | Strategy | Effort |
|---|---|---|---|
| TEST-1 | Release gate never ran green pre-tag (runs 1–10 red in `build-test`; runs 11–13 green) | NEW-6 dry-run on PR merges; keep chunked recipe as the single source of truth shared by ci.yml and release.yml (already mirrored — add a CI assertion that the two test steps are identical) | 2–4h |
| TEST-2 | Coverage baseline `0.0` — ratchet inert | Record on first green run (REL-5); thereafter per-module floors in `coverage-ratchet.json` bite. Track trend in the release notes. | 30 min |
| TEST-3 | `test_a3_confidential_computing.py` unverified on a normal host (hypothesis-mmap failures on the remote container; e4 sibling later passed in PR #16, a3 did not get the same proof) | Run a3 on a plain Linux VM/laptop-class host; if hypothesis storage is the blocker, point `hypothesis` at a tmp profile in the test. Close with the green log pasted in the register. | 1–2h |
| TEST-4 | Benchmark suite excluded from the green run (`-m 'not benchmark'`); Nov benchmark-exit-0 critical was fixed in the 154 batch but has no Dec green evidence | Nightly `benchmark-regression.yml` on a GPU runner; publish trend table (ENH-9). Until then, do not cite benchmark numbers anywhere. | host-dependent |
| TEST-5 | Slow load tests (30-min / 24-h) deselected by design | Keep deselected in PR CI; run weekly on schedule with results attached to a tracking issue; assert memory-growth bounds, not just completion. | 2h wiring |
| TEST-6 | No live-host proof for model-load API + CLI (BUG-4) or multi-node eviction (BUG-5) | Add both to the acceptance runbook (§6.4); they are release-blocking checklist items for 0.7.1, not PR-CI items (need real GPUs). | 2–4h on host |
| TEST-7 | Backend coverage is per-backend ad-hoc | NEW-4 conformance suite; onboarding a backend = green contract. | 2–3 days |
| TEST-8 | Security defaults untested (SEC-1..4 are opt-in today) | Negative tests: QUIC MITM cert rejected, DHT STORE without token rejected, unkeyed LoRA merge rejected, plaintext gRPC constructor refused. Land with each default flip (ENH-10). | included in SEC efforts |
| TEST-9 | Flake surface: compression race (PR #20), defrag `TimeoutError` (PR #16), timing ratio (PR #17) all had to be made deterministic. Pattern: any test with wall-clock thresholds or thread races will eventually red the release gate. | Rule: timing tests use absolute budgets with warmup (never ratios); concurrency tests use Events/Barriers (never sleeps). Add both two-line rules to `tests/CLAUDE.md` (the file's own `--cov-fail-under=80` command is itself stale — fix it to the ratchet invocation while there). | 30 min |
| TEST-10 | Mutation floor covers one module (`cache/crdt.py`) | Extend floor list opportunistically: `auth_plugin`, `dedup`, `usage_meter` next (security/billing paths where a surviving mutant is a revenue or auth bug). | 2h per module |

### 6.3 Security testing

- Bandit ratchet triage now (SEC-6); then quarterly dependency audit
  (`pip-audit` job exists in CI — keep it blocking on HIGH).
- The fail-closed contract (commits `18929467`, `e20c31ca`) needs a standing
  regression: a test that greps `src/` for fabrication patterns (`[42]*`, stub
  generators returning constant tensors) — crude but effective against reintroduction.
  Better: the existing `tests/regression_high` pattern of one file per August defect;
  keep that convention for SEC-1..3.

### 6.4 Acceptance runbook (per release, on a real GPU host)

1. `install.sh` clean-room run (fresh venv + script copy) → first completion <10 min.
2. Two-machine cluster: join, eviction drill (BUG-5), model load via API **and** CLI
   (BUG-4), unload.
3. Ollama backend smoke (NEW-3) against a real Ollama instance.
4. `benchmarks/run_competitive.py` → `BENCHMARKS.md` refresh (ENH-9).
5. `distllm doctor` incl. `--net` (NEW-5) output attached to the release notes.
6. Record coverage baseline delta (TEST-2); ruff/bandit ratchet outputs attached.

---

## 7. Beyond the Requested Categories

### 7.1 Release engineering is the product's critical path

Thirteen release runs — runs 1–10 failing in `build-test`, runs 11–13 passing it
and failing in publish — is not bad luck — it is the
expected behavior of a gate that has never passed end-to-end: it finds defects in
fail-fast order. The structural fixes: NEW-6 (dry-run the release gate on merges),
one shared test recipe for ci.yml/release.yml (drift between them caused runs 1–3),
and the REL-4 rule (tag immutability after first publish). Also note master CI has
independent reds (`test-macos`, `docker-compose-integration`, `security-container`,
Windows legs — REL-6) that the release gate's failures have been masking; green
release ≠ green master until REL-6 is triaged.

### 7.2 Documentation honesty

Three verified instances where docs claim things the tree doesn't contain:
`docs/MARKETING.md` → nonexistent `billing` package (verified absent);
`install.sh` header → `distllm.ai` URL with no verified hosting; August-era claims
repeating the "17 open items" register state that this report supersedes. Rule:
every customer-facing claim names a file that exists; the docs checker
(`scripts/ci/check_docs_commands.py`, already in CI lint) should grow a
package-existence check for `src/distllm/<pkg>` references. Effort 2h.

### 7.3 Observability & operator experience

The RED-metrics and latency-freeze fixes (Appendix A) mean the API now *can* be
operated. What is missing is the operator loop: no alert templates ship with the
Prometheus metrics, and `distllm observe` needed a cache fix to survive a dead
coordinator (PERF-1). Cheap additions: `deploy/prometheus/alerts.yml` with
burn-rate alerts on the existing RED metrics (4h), and a `doctor` check that the
metrics endpoint returns fresh values (1h, rides NEW-5).

### 7.4 Scope discipline: flag or delete the moonshots

Per August move #5, still unexecuted: `dist/byzantine.py` (2,216 lines),
`cloud/spot_orchestrator.py` (1,652), DaaS marketplace, federated/DP (now fail-closed
stubs — honest, but should they ship?), WebGPU. Criteria: a module is production if
it has (a) a conformance/acceptance test on a real path, (b) a docs page with a
working example, (c) an owner. Failing two of three → `EXPERIMENTAL` banner +
excluded from the default install extras. Failing all three for two releases →
delete. Effort: 1 day to tier, ongoing savings in review surface. This is not about
deleting exploration — it's about stopping exploratory code from consuming the same
verification budget as the serving path (it did: the rlimit bug lived in the plugin
sandbox, adjacent to exactly this tier).

### 7.5 Monetization & compliance (brief)

August move #4 stands: enterprise license + marketplace before managed cloud.
Prerequisites in order: (1) ship 0.7.0 (REL), (2) decide NEW-2, (3) the
`compliance/` evidence packs (SOC2/ISO/GDPR/HIPAA exporters exist per the module
index) need one real export run against a live cluster to be sellable artifacts
rather than generators. No code estimates here beyond NEW-2 — this is a business
decision the user owns; the engineering precondition is only that the release gate
works.

### 7.6 Repo hygiene

Done and verified: 2,910 untracked scratch files (~836 MB) deleted (2026-12-12
session), `.claude/` 836 MB → 1.9 MB, gitignore hardened. Remaining untracked by
intent: `.claude/fleet/*.json` (audit evidence — either commit or move to the
memory dir; currently neither), `.claude/launch.json` local edit uncommitted.
`website/` is 267 MB and `sdk/` 670 MB on disk (build artifacts) — confirm both are
fully gitignored so a fresh clone stays light; the tracked tree is fine.

---

## Addendum 2026-12-22 — fleet remediation status

> Placed at the end of the report body (immediately before Appendix A) so the
> 2026-12-12 analysis stays intact; wherever the two conflict, this addendum is
> authoritative. Commit refs marked `[verify commit refs at integration]` are
> placeholders filled during the integration pass.

| Item | What changed (2026-12-13 → 2026-12-22) | Proof | Ref |
|---|---|---|---|
| REL-1..4 | PRs #22–#25 merged; `build-test` green runs 11–13; run 13: docker 12.6 image built + pushed, failed only at cosign (Fulcio `expired_token`, transient), vscode packaged; PyPI/VSCE still blocked on unset `PYPI_API_TOKEN` + `VSCE_PAT` | PR #22–#25; runs 48991271583 / 49000258757 / 49005802566 | [verify commit refs at integration] |
| SEC-1 | QUIC peer verification now the default (fail-closed) + explicit `allow_insecure` opt-out; caller migration; WebRTC loud HTTP fallback; transport-adjacent URL/scheme handling hardened | tests + suite green | [verify commit refs at integration] |
| SEC-2 | fail-closed default confirmed; DHT token parser fail-closed on hostile JSON; gossip HMAC now signs the whole message (closes `_body` re-wrap spoof) | tests + suite green | [verify commit refs at integration] |
| SEC-3 | credit-ledger hardenings; merge path fails the round on any adapter load failure + loss-cap guard; opt-in signed submissions (API route + CLI signing helper, `require_signed_submissions`); route RBAC fixes | tests + suite green | [verify commit refs at integration] |
| SEC-4 | gRPC channel pool keyed by transport security mode | test + suite green | [verify commit refs at integration] |
| SEC-5 | mask-cancellation property tests confirmed; SecureAggregator input-validation hardening; wired into FederatedFineTuner/Aether (real secure aggregation, unknown-peer rejection, pairwise mask fix) | tests + suite green | [verify commit refs at integration] |
| SEC-6 | bandit ratchet triaged — `# nosec` with justification at both sites; ratchet green | `bandit_ratchet.py` exit 0 | [verify commit refs at integration] |
| BUG-1 | JSON-over-gRPC made the explicit contract; dead proto import + silent fallback removed; fabricated fallback catalogue removed | 13 tests + suite green | [verify commit refs at integration] |
| BUG-2 | F-033 consumer-side snapshot-layout mismatch fixed (resolve / is_available / resolve_layer_subset / list_cached / remove) + layout tests; zero-byte shard rejection | layout tests + suite green | [verify commit refs at integration] |
| CQ-1 | ruff `target-version` py311 + autofix (UP017/UP041); StrEnum conversion + `ErrorCode` literal fix | ratchet green | [verify commit refs at integration] |
| CQ-2 | genuine F821 imports fixed across 10 test files; stale dead test file deleted | suite green | [verify commit refs at integration] |
| ARCH-1 | single `MIDDLEWARE_ORDER` table; 4 ordering defects fixed; order snapshot + behavioral probes | tests + suite green | [verify commit refs at integration] |
| PERF-2 | import tax cut: `distllm.core.differential_privacy` 498→29 MB (deferred torch imports; lazy security package map; `__dir__`) | import-isolation subprocess tests | [verify commit refs at integration] |
| NEW-4 | backend conformance suite — 12 adapters × contract checks; gap fixes | suite green | [verify commit refs at integration] |
| NEW-6 | release dry-run workflow mirroring `build-test` on master + parity drift guard | workflow + guard test | [verify commit refs at integration] |
| ENH-9 | `BENCHMARKS.md` evidence index with methodology requirements; benchmark regression-gate repairs | gate tests + suite green | [verify commit refs at integration] |
| Docs honesty | `check_docs_packages.py` gate wired into lint; `MARKETING.md` billing claim fixed; `OLLAMA.md` added | gate + lint green | [verify commit refs at integration] |
| install.sh | single canonical `scripts/install.sh` (root becomes shim); CUDA detection from nvidia-smi header + driver compat table; honest dry-run; CI smoke workflow | 28 install tests + smoke | [verify commit refs at integration] |
| REL-6 | master CI non-release reds triaged + fixes | CI runs green | [verify commit refs at integration] |
| Pool isolation | `mock.patch` hoisted out of worker threads (grpc mock leak); env/singleton leaks between test files closed | suite green | [verify commit refs at integration] |

---

## Appendix A — Closed-items ledger (do not re-litigate)

**August P0s (12):** CLOSED — JWT HS256 fallback (CVSS 9.1), cross-model KV
contamination, cache tenant scoping (CVSS 7.5), HA heartbeat fail-open (CVSS 8.6),
ApiKeyRotator retirement, RED metrics never recorded, DP inference no-noise (now
fail-closed), pipeline gRPC TLS default (per Dec register; verify via SEC-4 test).
PARTIAL (opt-in enforcement — see SEC-1/3) — QUIC CERT_NONE,
federated LoRA merge keying. CLOSED (re-verified 2026-12-22, fail-closed default
since `5bb1b086`; legacy `allow_unauthenticated` opt-in remains) — Kademlia DHT
STORE (SEC-2). PARTIAL — Aether aggregation (round-mixing closed;
mask-cancellation claim pending SEC-5 verification).

**August P1s (34):** 30 CLOSED including PagedAttention block leak, int8/int4 KV raw
serve, ZSTD double-compress, ZeroCopy fabrication, pipelined-speculative missing
inputs, tree-spec off-by-one (verified in code 2026-12-12, §2.3 BUG-3), JSONSchema
FSM truncation, AudioPipeline/Hydra stuck states, latency-clock, telemetry deadlock,
HA standby serving, GPU snapshot swap, FedProx sign, Aether LoRA training, MLX KV,
NIM/Azure fabrication & fail-open, autoscaler inert, dedup waiters, usage-meter
under-report, PartitionValidator no-op, gossip HMAC rotation, E2E ratchet,
langchain/crewai/llamaindex streaming, bind_tools, Dify double-`/v1`, SDK
dict-vs-str streaming, `system doctor` argv, CLI exit-0 class (154-defect batch),
CI collection errors (11,845 collected / 0 errors in September; chunked recipe
since). STILL OPEN — grpc_client proto (BUG-1). RECLASSIFIED — ModelHub layout
(BUG-2). CLOSED-BY-REWRITE — DP `generate()` NameError.

**CLI-ANALYSIS:** F-01…F-19, F-21 implemented; F-20 partial (CQ-4). ADD-01…10, 12
done. ADV-01/02/04/05/09 foundations done. Open: ADV-03/06/07/08, ADD-11 (§4).

**This session (Dec 2026):** mock/fabrication removal (`18929467`, `e20c31ca`),
observe banner+cache defects (`c1efd79e`: 5.38s scrape → TTL cache; cp1252 `✓`
crash on direct-import path), website FAQ/menu+a11y (PR #13, live-verified),
release-gate layers 1–13 (PRs #14–#25; `build-test` green runs 11–13, publish
blocked only on unset secrets).

**Not re-verified this pass (UNKNOWN, owned by named items):** P2/P3 August issues
(43, not classified), PROD O-05…O-14 (O-04 default-flip superseded by SEC-4 note;
O-06/O-07 splits referenced in CQ-3; O-09/O-14 untouched), master-CI non-release
reds (REL-6), Vercel account block (environmental, ignore).

## Appendix B — Evidence index

| Claim | Evidence |
|---|---|
| 13 release runs, 0 publishes (`build-test` green runs 11–13) | GitHub Actions run history: runs 48974890428 (10), 48991271583 (11), 49000258757 (12), 49005802566 (13) |
| rlimit root cause + soft/hard refinement | `plugin_sandbox.py` pre-PR #21 read; restore + POSIX test in PR #21; soft-only lowering + `try/finally` + ERROR-logged restore in PR #23 |
| Publish-layer code fixes | PR #24 (SBOM CLI, docker 12.1 base tag, vscode types/SVG icon, 6 integration READMEs); PR #25 (deadsnakes PPA for python3.12 in CUDA 12.1 image) |
| Cosign transient failure (run 13) | Run 49005802566 log: Fulcio `expired_token`; docker 12.6 image built + pushed before the failure |
| Secrets unset → PyPI/VSCE 403 | `gh secret list` empty; `PYPI_API_TOKEN` and `VSCE_PAT` unset; PyPI probed after runs 11/12/13 — 0.7.0 absent every time (tag still movable, REL-4) |
| Ratchet green 396/396 | Local `ruff_ratchet.py` exit 0 after `894f7e59` (merged via PR #22) |
| Bandit RED (2 findings) | Local `bandit_ratchet.py` output; sites read (`model_ops.py:72`, `plugin_marketplace.py:98`) |
| Tree-spec off-by-one closed | `tree_speculative_decoder.py:349-354` read 2026-12-12 |
| ModelHub cache_dir | `model_hub.py:203,216,362` grep 2026-12-12 |
| Pipeline TLS default | `node_client.py:202,273` grep 2026-12-12 |
| QUIC CERT_NONE fallback | `dist/p2p/quic_transport.py:632-647` read 2026-12-12 (re-verified 2026-12-22; note `dist/quic_transport.py` is a separate client, no CERT_NONE there) |
| Dedup tenant scoping | `dedup.py:36-45,143-145` grep 2026-12-12 (re-verified 2026-12-22; note reorder `2c3a99c9` 2026-08-23 moved Dedup inside Auth — report row ARCH-1 corrected) |
| DHT STORE fail-closed default | `kademlia_dht.py:577-619,973-975,1017-1030` read 2026-12-22; flip `5bb1b086` 2026-08-25; tests `tests/dist/test_kademlia_dht.py::TestFailClosedDefault`/`TestLegacyOptIn` (report rows SEC-2 + Appendix A corrected) |
| RED metrics mounted | `observability_middleware.py:122`, `server.py:994` grep 2026-12-12 |
| Ollama backend registered | `backends/__init__.py:58,106,171` grep 2026-12-12 |
| billing package absent | `src/distllm/billing/` missing; `docs/MARKETING.md` references it |
| Benchmark artifacts = 2 | `benchmarks/results/` listing 2026-12-12 |
| Coverage baseline 0.0 | `.coverage-baseline.json` read |
| Version 0.7.0 vs PyPI 0.6.2.2 | `pyproject.toml:22` (requires-python), version field; PyPI index |
| Scale counts | `git ls-files` (.py 1,860 · tests 979); per-package lines from `00 Module Index.md` |

*End of report. Companion action: set `PYPI_API_TOKEN` + `VSCE_PAT`, rerun run 13's
failed publish jobs or move the tag + rerun, and verify PyPI serves 0.7.0 (run 14
checklist, §2.1.1) — the only P0 engineering item; everything else sequences behind it.*
...[truncated 20887 chars]