# DistLLM CLI — Analysis Catalog

**Scope:** `src/distllm/cli/` — 44 modules, 14,948 lines, 99 leaf commands.
**Date:** 2026-12-08 · **Base commit:** `df1404c3`
**Method:** 4 analysis agents reading the source, 5 independent verifiers checking
every claim against the code. 54 findings, 54 checked, **50 verified, 0 refuted**
(6 corrected in detail). Items marked ✎ were additionally re-verified by hand.

---

## 0. Measured baseline

These are the numbers the rest of the document reasons from.

| Metric | Value |
|---|---|
| Modules / lines / leaf commands | 44 / 14,948 / 99 |
| `main.py` alone | **2,293 lines**, 63 command registrations |
| Functions | 426 (17 exceed 100 lines, 75 undocumented) |
| Largest function | `run_onboard` — **293 lines** |
| Widest signature | `verify_run` — **14 parameters** |
| `--version` wall time | **5.55 s** |
| `status` wall time | **12.28 s** |
| Import cost: bare python | 0.50 s |
| + typer & rich | 1.06 s |
| + 3 CLI groups | 2.04 s |
| + `profile_presets` | **4.05 s** |
| Full `distllm.cli.main` import | 5.49 s |
| Swallow-exception markers (`CQ-08`) | **38 across 19 files** |
| Bare `pass` excepts | 9 |
| Duplicated function names | 9 |

**Startup is the single largest measurable defect:** 3 of the 5.5 seconds are spent
loading a config stack that `--version` never touches. Chain:
`main.py:421 → profile_presets → config.profiles → config → loader → resolver →
settings → pydantic_settings` (0.88 s of it inside `pydantic_settings.sources.utils`).

---

> **Status update (2026-12-08):** F-01, F-02, F-03 fixed in `bd65d488`.
> F-04 through F-13 fixed below (except F-20, architectural, tracked as TODO).
> Remaining open: F-14 to F-19, F-21 (Low, 8 items).

> **Status update (2026-12-09, remote MI300X verification):** the Low items
> F-14…F-19/F-21 and the ENH set were implemented in the working tree
> (shared doctor probes, lazy `profile_presets`, `client_for` migration,
> extractions of `daas`/`defrag`/`draft`/`federate`/`schedule_viz`/
> `system_ops`/`eval` out of `main.py`: 2,293 → ~1,650 lines, still above
> the ~600-line aspiration — F-20 remains partly open). **All ADD-01…10 are
> implemented** (`router`, `batch`, `files`, `model pull/warmup`,
> `tokenize`, `embeddings`, `rerank`, `security api-key`,
> `cluster undrain/offline/recover`, `system scheduler`), plus foundations
> for ADV-01 (Ed25519 trust + signed invites), ADV-02 (`plan`), ADV-04
> (`credits` ledger), ADV-05 (challenge-response), ADV-09 (`rehearse`
> preflight), and ADD-12 (`mcp serve`, needs the optional `mcp` SDK).
> New mocked tests: `tests/cli/test_cli_additions.py` (23 tests).
> Three further defects found by the remote run were fixed:
> `Doctor.console` never initialised (crashed `system doctor` outright),
> invoices with an explicit `period_start=0.0` returned zero rows
> (`or` treated `0.0` as unset), and the SIGHUP handler crashed server
> startup when lifespan ran off the main thread.
> **Still open (protocol-level, not faked):** ADV-03 ICE/STUN/TURN joins,
> ADV-06 encrypted activations, ADV-07 Merkle P2P distribution, ADV-08
> household federation, and ADV-11-style `benchmark submit`/leaderboard
> (ADD-11 was not in this batch). F-20 full `main.py` slimming.

## 1. Issues & Required Fixes

21 findings. **Total estimated remediation: 85 hours.**

### Critical
None. No data-loss, no remote-code-execution, no credential-exposure defect was
found in the CLI layer.

### High (3)

#### F-01 ✎ — Onboard wizard writes config to a path nothing reads
- **Where:** `cli/onboard.py:497`
- **Severity:** High · **Effort:** 3 h · **Depends on:** —
- **Problem:** `run_onboard()` defaults to `~/.distllm/config.yaml` and its final card
  tells the user to edit that file. `ConfigResolver.COMMON_CONFIG_CANDIDATES` is
  `["config.yaml", "~/.config/distllm/config.yaml", "/etc/distllm/config.yaml"]`.
  `~/.distllm/config.yaml` is in neither.
- **Evidence (verified):** repo-wide grep finds only help text and the wizard itself
  referencing that path — no loader. `config validate` in the worktree reports
  "Config validation passed (config.yaml)", i.e. it only ever finds the cwd file.
- **Impact:** a user completes the flagship first-run wizard, follows its own
  instructions, and **nothing changes**. `config validate` ignores the file; servers
  start on defaults. The failure is silent.
- **Fix:** make one path canonical — add `~/.distllm/config.yaml` to
  `COMMON_CONFIG_CANDIDATES`, or change the wizard to write `~/.config/distllm/`.
  Regression test: save to a temp `HOME`, assert the resolver finds it.
- **Timeline:** this sprint (day 1-2).

#### F-02 ✎ — `model federate train` reports success when nothing happened
- **Where:** `cli/main.py:1174-1263`
- **Severity:** High · **Effort:** 20 h · **Depends on:** API wiring, adapter persistence
- **Problem:** three independent faults guarantee the green "Federated training
  complete" at line 1263 is false:
  1. the merge call's entire `except` block is a bare `pass` (1253-1261, CQ-08);
  2. the submission posts a hard-coded `/tmp/distllm-federated/{adapter}.pt` that the
     training flow never writes (weights are returned in memory);
  3. `FederatedMergeCoordinator` is **never instantiated anywhere** — every server
     route answers 503 "Federated training not available".
- **Evidence (verified):** grep for `FederatedMergeCoordinator(` returns zero
  constructor calls outside the class definition itself. The 503 is printed yellow,
  then success is declared regardless.
- **Impact:** operators are told a training round succeeded; no adapter exists.
  Same false-success class as the 154 defects fixed in `aa58a833`.
- **Fix:** wire the coordinator at server startup, save weights to the path actually
  submitted, fail nonzero on any non-2xx — **or remove the `federate` group.** A
  registered headline command that cannot work is worse than an absent one.
- **Timeline:** decide this sprint; implement next sprint if kept.

#### F-03 ✎ — `cluster join` cannot reach a non-default REST port
- **Where:** `cli/cluster.py:376, 465`
- **Severity:** High · **Effort:** 4 h · **Depends on:** —
- **Problem:** join registers against `DISTLLM_API_PORT` defaulting to `8000`, and has
  **no `--api-port` flag** (verified: `cluster join --help` contains zero matches).
  `cluster start --api-port` neither exports the variable nor mentions it.
- **Impact:** anyone running the API on a non-default port — a normal thing to do —
  gets a cluster that silently never registers a worker.
- **Fix:** add `--api-port` to `cluster join`, have `cluster start` print and export
  the chosen port.
- **Timeline:** this sprint.

### Medium (10)

| ID | Issue | Effort | Notes |
|---|---|---|---|
| F-04 ✅ FIXED | Every invocation eagerly imports 7 module groups + `profile_presets` | 8 h | Root cause of the 5.5 s startup; lazy-import the groups |
| F-05 ✅ FIXED | `status` takes 5-12 s against a dead localhost on Windows | 2 h | Add a short connect timeout; it defeats its purpose as a health check |
| F-06 ✅ FIXED | `daas serve` binds `0.0.0.0:9000` with **no API key** | 3 h | Unauthenticated completions endpoint exposed to the LAN |
| F-07 ✅ FIXED | Root callback clobbers documented `DISTLLM_CLI_VERBOSE` | 1 h | Sets rather than honours it |
| F-08 ✅ FIXED | `system doctor` re-parses `sys.argv`, so Typer rejects its own options | 3 h | Verified: options never reach the implementation |
| F-09 ✅ FIXED | `cluster autopsy` drops the documented `--quick`/`--nodes` surface | 3 h | Documented flags unreachable |
| F-10 ✅ FIXED | Next-step guidance points at `distllm doctor` / `distllm run` (neither exists) | 1 h | 4 modules |
| F-11 ✅ FIXED | `quickstart --port` ignored while claiming to use it | 2 h | False claim in output |
| F-12 ✅ FIXED | `config_openapi`/`config_reference` duplicated; `main.py`'s copy shipped, carries a stale version string | 2 h | The duplicate that cost a fix round in November |
| F-13 ✅ FIXED | `model list` recursively walks every HF cache file before printing | 3 h | Now more visible after the download-listing change; use directory sizes |
| F-20 | `main.py` is an assembly *and* implementation module | 24 h | Architectural; blocks F-08, F-09, F-12, F-17, F-19 |

### Low (8)

| ID | Issue | Effort |
|---|---|---|
| F-14 | `--quiet` is a no-op (parsed, never read) | 1.5 h |
| F-15 | Autopsy's KV-cache section targets an unmounted route | 2 h |
| F-16 | `status.show_status` dead code with a false docstring | 0.5 h |
| F-17 | Unused Pydantic arg models in `models.py` | 0.5 h |
| F-18 | Doctor checks implemented twice with diverging severity | 6 h |
| F-19 | `model adapters` is a ~90-line unreachable placeholder | 1 h |
| F-21 | `pool add` rents **billable** cloud GPUs with no confirmation | 1 h |

**Recommended timeline**

- **Week 1 (16 h):** F-01, F-03, F-07, F-10, F-16, F-21 — cheap, high-trust wins.
- **Week 2 (13 h):** F-05, F-06, F-08, F-09, F-11, F-12 — correctness and exposure.
- **Week 3 (24 h):** F-04, F-13, F-20 — performance and the architectural root.
- **Backlog:** F-02 (implement or delete), F-14…F-19.

---

## 2. Enhancements & Modifications

12 items. These work but are poor; each is a rewrite candidate, not a patch.

**ENH-01 — Split `main.py`.** 2,293 lines holding 63 registrations. Move each command
into its owning module; keep `main.py` as assembly only. *Benefit:* removes the class
of bug behind F-08/F-09/F-12. *Trade-off:* large diff, needs careful ordering; 24 h.

**ENH-02 — Lazy-load command groups.** Replace the 9 eager imports at `main.py:418-434`
with lazy registration. *Benefit:* **3 s off every invocation** (measured: 5.49 s → ~2.5 s).
*Trade-off:* Typer needs the group objects at build time; use a `LazyGroup`. 8 h.

**ENH-03 — Delete the duplicated `config_openapi`/`config_reference`** and make the
module function the single implementation. *Benefit:* eliminates an unreachable-code
trap that already caused one wasted fix round. 2 h.

**ENH-04 — Merge `doctor.py` and `cli_doctor.py`.** Same three checks, diverging
severities, two `--json` shapes. *Benefit:* one health surface users can trust. 6 h.

**ENH-05 — Replace the argparse `main(argv)` bridge** with proper Typer callbacks.
*Benefit:* F-08, F-09 and several silent option drops disappear. 6 h.

**ENH-06 — One HTTP client abstraction.** Three exist and **26 raw `httpx`
construction sites bypass them** (29 hits total, 3 of which are inside the
abstractions themselves). *Benefit:* consistent timeouts, auth headers, and error
formatting — F-05 is a symptom. 8 h.

**ENH-07** — De-duplicate the server model-registry precheck copied between
`benchmark run` and `tune batch`. **ENH-08** — one `_get_client`, one `_format_bytes`.
**ENH-09** — delete `status.show_status`. **ENH-10** — split the seven 168-293 line
multi-phase functions. **ENH-11** — remove the dead `--quiet` and the identical
if/else in `_friendly_error`. **ENH-12** — `eval.py` declares 14 Typer options but
registers no app: a shadow CLI surface.

---

## 3. Advanced Features

Nine proposals that would differentiate rather than polish. Ranked by strategic fit
with the product thesis (*combine the GPUs you and the people you trust own*).

**ADV-01 — `distllm trust`: per-peer identity and signed invites.** Ed25519 node
identity, invite files that carry a signed permission set, and a graduated policy
(lend idle only → lend when plugged in → dedicated). *Why it differentiates:* research
confirmed **neither exo nor Petals has any trust model** — this is the unsolved problem
in pooled inference. *Effort:* 40 h. *Risk:* needs a key-management story non-experts
can follow.

**ADV-02 — `distllm plan`: pooled-capacity planner.** "What can we run together, and
what happens if Bob closes his laptop?" Simulates a cluster from the members' actual
VRAM and network before anyone installs anything. *Why:* converts a social decision
into a concrete answer, which is the actual adoption blocker. 24 h.

**ADV-03 — `cluster join --invite` over ICE/STUN/TURN.** Join across the internet
without port forwarding. *Why:* today joining requires being on the same network or
having router access; this removes the single biggest setup obstacle. 40 h. *Risk:*
NAT traversal reliability.

**ADV-04 — `distllm credits`: reciprocity ledger.** Persisted record of what each peer
contributed and consumed, with a policy that enforces fairness. *Why:* the research
found every precedent for GPU sharing is **cash-incentivized**; reciprocity is the
non-monetary equivalent. 20 h.

**ADV-05 — `trust verify <node>` challenge-response attestation.** Detect a peer
returning corrupted output — the 2026 literature's open problem, demonstrated feasible
with canary inputs. 30 h.

**ADV-06 — `cluster join --lend --privacy`.** Borrow a peer's GPU without exposing
prompts: encrypted activations at layer boundaries. *Why:* "my prompts go through his
machine" is the objection that kills friend-sharing for anything real. 60 h.
*Risk:* encryption at every hop costs throughput.

**ADV-07 — `model share`.** Merkle-verified P2P weight distribution so a new member
pulls pieces from existing peers instead of HuggingFace. 30 h.

**ADV-08 — `cluster federate`.** Bridge two households' pools into one virtual cluster
(each keeps its own coordinator). 40 h.

**ADV-09 — `distllm rehearse`.** Blast-radius-controlled failure drills for
home-grade hardware: kill a node mid-generation, verify recovery. *Why:* home
hardware fails constantly; proving recovery is a trust feature. 16 h.

---

## 4. New Additions

12 concrete commands/groups, each naming the user problem and the dependency risk.

| ID | Addition | Problem solved | Effort |
|---|---|---|---|
| ADD-01 | Fill the empty `distllm router` group (rules/test/stats) | The group exists but does nothing; multi-model routing is unreachable from the CLI | 12 h |
| ADD-02 | `distllm batch` (submit/poll/cancel, JSONL) | Every script today must hand-roll batching | 16 h |
| ADD-03 | `distllm files` (upload/list/download/delete) | OpenAI Files API is mounted but has no CLI | 8 h |
| ADD-04 | `distllm model pull` | Non-interactive pre-download — `model load` requires a running server | 4 h |
| ADD-05 | `distllm model warmup <id>` | Cold-start latency without touching the API | 6 h |
| ADD-06 | `distllm tokenize` (stdin-friendly) | Token counting from the shell | 3 h |
| ADD-07 | `distllm embeddings` / `rerank` | Mounted RAG endpoints have no CLI | 6 h |
| ADD-08 | `distllm security api-key` (create/list/revoke) | Key management is web-only today | 8 h |
| ADD-09 | `cluster undrain/offline/recover` | Node lifecycle is half-implemented (drain exists, undrain does not) | 6 h |
| ADD-10 | `system scheduler show/set` | Scheduler tuning requires hand-written curl | 8 h |
| ADD-11 | `benchmark submit` + `leaderboard` | Results can't be published or compared | 16 h |
| ADD-12 | `distllm mcp serve` | Exposes the cluster as MCP tools for Claude/other agents | 20 h |

**Dependency note:** ADD-12 pulls the `mcp` SDK (MIT, actively maintained). Absent →
the command must say so and exit nonzero, per this project's exit-code rule. ADD-03
and ADD-07 depend only on routes already mounted; verify each really exists before
implementing (the autopsy section in F-15 is the cautionary example of a CLI targeting
a route that was never mounted).

---

## 5. Cross-cutting observation

**Five of the twenty-one defects are the same shape:** the CLI reports success while
doing nothing (F-02), ignores an option it documents (F-07, F-11), or points at
something that does not exist (F-10, F-12). That class — *false success* — is the one
already responsible for 154 earlier fixes. The structural cause is that these commands
are long inline functions with bare `except: pass` blocks (38 of them) and no shared
verification of "did the thing actually happen". A single shared postcondition helper
(`assert_effect(...)`) used by the mutating commands would prevent recurrence more
cheaply than fixing each instance.

---

*All file:line references were read and verified. Six claims were corrected in detail
by the verifier pass; none were refuted outright.*