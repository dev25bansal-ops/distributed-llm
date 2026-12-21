# DistLLM Benchmarks

This document is the evidence index for DistLLM performance claims.

- **Strategic position:** DistLLM concedes single-GPU raw throughput and competes on
  multi-device / distributed serving.
- **Evidence rule:** no benchmark number is publishable without the methodology fields
  in §1. Where an artifact does not record a field, this document says **not recorded**;
  nothing is inferred or invented.
- **Traceability rule:** every measured number in this document is quoted from a JSON
  artifact field, and the artifact + key are named beside it.

Two benchmark result artifacts exist for this document:
`benchmarks/results/spec-accept-rate.json` and `benchmarks/results/throughput-small.json`.
Both are local, untracked files: `benchmarks/results/` and `benchmarks/*.json` are
gitignored (see §6).

---

## 1. Methodology template (REQUIRED fields)

Every published result must record every **REQUIRED** row below. A result missing any
REQUIRED row is descriptive local evidence only and must not be presented as a
reproducible benchmark claim.

| Required methodology field | `spec-accept-rate.json` | `throughput-small.json` |
|---|---|---|
| **REQUIRED:** Hardware — CPU model / cores / RAM | not recorded | not recorded |
| **REQUIRED:** Hardware — GPU model / VRAM / driver | not recorded | not recorded |
| **REQUIRED:** OS / kernel | not recorded | not recorded |
| **REQUIRED:** Python version | not recorded | not recorded |
| **REQUIRED:** PyTorch / CUDA / transformers versions | not recorded | not recorded |
| **REQUIRED:** DistLLM version / git commit | not recorded | not recorded |
| **REQUIRED:** Model (repo id + revision) | not recorded (`model` is the empty string `""`) | `roneneldan/TinyStories-1M` (revision not recorded) |
| **REQUIRED:** Precision / dtype | not recorded | not recorded |
| **REQUIRED:** Seeds / sampling settings | not recorded | not recorded |
| **REQUIRED:** Warmup | not recorded | not recorded |
| **REQUIRED:** Device / node topology | `mode: "local"`, `nodes: 1` | `mode: "cpu"`, `nodes: 1`; also `scope_label: "cpu (scope=cuda)"` — ambiguous, see §2.3 |
| **REQUIRED:** Run date / time | not recorded | not recorded |
| **REQUIRED:** Samples / repeats / variance | `samples: 8`; repeats/variance not recorded | `samples: 8`; repeats/variance not recorded |
| **REQUIRED:** Prompt set / output length | not recorded | not recorded |

Runner code context is **not** a substitute for recorded methodology. The current
scripts have warmup, deterministic decode settings, and defaults (see §3), but because
those values are absent from the artifacts they remain **not recorded** here.

---

## 2. Measured results (quoted from the two artifacts)

### 2.1 `benchmarks/results/spec-accept-rate.json`

Non-default fields exactly as recorded:

| Artifact field | Recorded value | Unit / meaning as recorded |
|---|---|---|
| `name` | `"spec-accept-rate"` | benchmark name |
| `model` | `""` | empty string (no model recorded) |
| `mode` | `"local"` | mode string |
| `nodes` | `1` | nodes |
| `acceptance_rate_pct` | `47.5` | percent (field suffix `_pct`) |
| `acceptance_method` | `"ngram=48%, eagle=78%"` | verbatim string; contains two percentages |
| `samples` | `8` | samples |
| `target_value` | `60.0` | threshold on the same percentage scale as `acceptance_rate_pct` |
| `target_met` | `false` | boolean comparison of `acceptance_rate_pct` against `target_value` |

All remaining numeric fields in this artifact are recorded as `0.0` (the dataclass
default for this schema; the benchmark does not populate them):
`tokens_per_sec`, `ttft_ms`, `itl_ms`, `total_tokens`, `total_time_sec`,
`latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`, `memory_peak_mb`,
`concurrent_requests_per_gpu`, `cache_hit_rate_pct`, `network_util_pct`.

### 2.2 `benchmarks/results/throughput-small.json`

Non-default fields exactly as recorded:

| Artifact field | Recorded value | Unit / meaning as recorded |
|---|---|---|
| `name` | `"throughput-small"` | benchmark name |
| `model` | `"roneneldan/TinyStories-1M"` | model repo id (revision not recorded) |
| `mode` | `"cpu"` | mode string |
| `nodes` | `1` | nodes |
| `tokens_per_sec` | `169.77047516823725` | tokens/second |
| `total_tokens` | `420` | tokens |
| `total_time_sec` | `2.47392839999884` | seconds |
| `speedup` | `0.0` | field not defined by the current `BenchmarkResult` schema — meaning not recorded, see §2.3 |
| `samples` | `8` | samples |
| `target_met` | `true` | boolean comparison of `tokens_per_sec` against `target_value` |
| `target_value` | `10.0` | numeric threshold; unit not recorded separately (paired with `tokens_per_sec`) |
| `scope_label` | `"cpu (scope=cuda)"` | verbatim string; schema not defined — see §2.3 |

The recorded `tokens_per_sec` equals `total_tokens / total_time_sec` (to floating-point
precision). All remaining numeric fields in this artifact are recorded as `0.0`:
`ttft_ms`, `itl_ms`, `latency_p50_ms`, `latency_p95_ms`, `latency_p99_ms`,
`memory_peak_mb`, `concurrent_requests_per_gpu`, `cache_hit_rate_pct`,
`acceptance_rate_pct`, `network_util_pct`. `acceptance_method` is recorded as `""`.

### 2.3 Schema notes and ambiguities (no guessing)

1. **`throughput-small.json` does not match the current `benchmarks/run.py` schema.**
   - It contains `speedup` and `scope_label` keys; the `BenchmarkResult` dataclass in the
     current `benchmarks/run.py` defines neither field.
   - Its `target_value` is `10.0`, while the current
     `BENCHMARK_TARGETS["throughput-small"]["target"]` is a different value, and the
     current `benchmark_throughput_small()` does not write `mode` from `--device` (it
     leaves the `local` default).
   - Therefore this artifact was produced by a different harness revision whose
     identity/provenance is not recorded in the artifact. Its fields are quoted verbatim;
     no semantics are assigned to `scope_label` or `speedup`.
   - `mode: "cpu"` and `scope_label: "cpu (scope=cuda)"` conflict. Both are quoted as
     recorded; which scope applied cannot be determined from the artifact.

2. **`spec-accept-rate.json` is a synthetic-logit verifier microbenchmark, not a real-model
   acceptance measurement.** Per the current `benchmarks/run.py`
   (`benchmark_spec_accept_rate`), the benchmark creates synthetic `torch.randn` logits
   rather than loading a model, calls `SpeculativeDecoder.verify_and_accept`, and sets
   `acceptance_method` to the formatted string
   `f"ngram={rate:.0%}, eagle={eagle_rate:.0%}"` when the EAGLE probe completes. That
   explains `model: ""` (never set) and why `acceptance_rate_pct` is `47.5` while the
   string shows `ngram=48%` (percent formatting rounds the same value). The number
   `eagle=78%` exists only inside the `acceptance_method` string; there is no separate
   numeric field for it and no recorded methodology for how it was produced.

3. **Zero means "not populated", not "measured zero".** Both artifacts share one
   `BenchmarkResult` schema in which metrics a given benchmark does not compute stay at
   the dataclass default `0.0`. This applies to all latency, memory, cache, acceptance,
   and network fields listed above as `0.0`. No measured zero should be read from them.

---

## 3. How to reproduce (commands from the scripts)

All commands run from the repository root. None of the commands below carries a recorded
hardware/version/seed manifest; until such a manifest is produced and stored with the
output, any fresh output has the same "not recorded" methodology gaps shown in §1.

### 3.1 `benchmarks/run.py` — built-in benchmark suite

CLI options (`argparse`): `--benchmark` (one of `throughput-small`, `throughput-dist`,
`latency-ttft`, `latency-itl`, `memory-efficiency`, `kv-cache-hit-rate`,
`spec-accept-rate`, `network-util`, or `all`), `--model` (default
`roneneldan/TinyStories-1M`), `--nodes` (default `1`), `--num-prompts` (default `8`),
`--max-tokens` (default `50`), `--output` (default `benchmarks/results/<name>.json`),
`--device` (`cuda` or `cpu`, default `cuda`).

Commands from the script docstring:

```bash
python benchmarks/run.py --benchmark throughput-small --model TinyLlama-1.1B
python benchmarks/run.py --benchmark throughput-dist --model llama-3-70b --nodes 4
python benchmarks/run.py --benchmark all
python benchmarks/run.py --benchmark latency-ttft --model meta-llama/Llama-3.2-1B-Instruct
python benchmarks/run.py --benchmark memory-efficiency --model TinyLlama-1.1B
python benchmarks/run.py --benchmark kv-cache-hit-rate
python benchmarks/run.py --benchmark spec-accept-rate
python benchmarks/run.py --benchmark network-util
```

Invocations selecting the two artifacts' recorded inputs with the current CLI:

```bash
python benchmarks/run.py --benchmark spec-accept-rate \
  --num-prompts 8 \
  --output benchmarks/results/spec-accept-rate.json

python benchmarks/run.py --benchmark throughput-small \
  --model roneneldan/TinyStories-1M --device cpu --num-prompts 8 \
  --output benchmarks/results/throughput-small.json
```

Note: because the `throughput-small.json` schema does not match the current script
(§2.3), a fresh run is not expected to reproduce that file's exact field set or
`scope_label`/`speedup` values.

### 3.2 `benchmarks/engine_bench.py` — InferenceEngine path

CLI options (`argparse`): `--model` (default `roneneldan/TinyStories-1M`), `--device`
(`cuda` or `cpu`, default `cuda`), `--max-new-tokens` (default `64`), `--num-prompts`
(default `8`), `--temperature` (default `0.7`), `--output` (default `""`).

Commands from the script docstring:

```bash
python benchmarks/engine_bench.py --device cuda
python benchmarks/engine_bench.py --device cpu --output engine-cpu.json
```

No artifact covered by this document is `engine_bench.py` output.

### 3.3 `benchmarks/run_competitive.py` — competitive comparison

Commands from the script docstring:

```bash
python benchmarks/run_competitive.py --engines distllm,vllm,llama.cpp
python benchmarks/run_competitive.py --model meta-llama/Llama-3.1-8B --hardware "1x A100-80GB"
python benchmarks/run_competitive.py --output results/report.json
```

Optional flags from `argparse`: `--gpu-cost`, `--compare`, `--workloads`.

**Implementation warning:** `CompetitiveBenchmark._run_workload()` currently returns a
placeholder `BenchmarkResult` without issuing any HTTP request to any engine
(the source comment says "In production, this would make real HTTP requests to the
engine / For now, return a placeholder that demonstrates the structure"). Its report is
therefore zero-filled and is **not** a competitive measurement. Do not publish a
vLLM/TGI/llama.cpp comparison from this script until the workload runner is implemented.

### 3.4 `benchmarks/regression_check.py` — baseline comparison / gate

Commands from the script docstring:

```bash
python benchmarks/regression_check.py --run --current results.json
python benchmarks/regression_check.py --baseline baseline.json --current results.json
python benchmarks/regression_check.py --flamegraph profile.stats --output flame.svg
```

CLI flag note: in the current `argparse` definition the flame-graph output flag is
`--output-flamegraph` (default `flame.svg`); `--output` sets the benchmark results output
path for `--run`. Tolerance flags: `--tolerance` (default `10.0` percent) and
`--threshold` (alias; values `<= 1.0` are read as a fraction, so `0.10` means 10%).
`--git-aware` restricts the check to files changed in the working tree.

CI invocation as written in `.github/workflows/benchmark-regression.yml`:

```bash
python benchmarks/regression_check.py \
  --baseline benchmarks/baseline.json \
  --current benchmarks/results.json \
  --threshold 0.10 \
  --flamegraph benchmarks/ \
  --git-aware
```

That workflow does **not** consume `benchmarks/results/spec-accept-rate.json` or
`benchmarks/results/throughput-small.json` (see §5, CI gap).

### 3.5 Other harness entry points present in `benchmarks/`

These exist but produced none of the two artifacts (commands from their docstrings):

```bash
# benchmarks/cluster_benchmark.py
python benchmarks/cluster_benchmark.py
python benchmarks/cluster_benchmark.py --live --api-url http://localhost:8000
python benchmarks/cluster_benchmark.py --models llama8b --clusters 1 2
python benchmarks/cluster_benchmark.py --save results.json

# benchmarks/scaling_tests.py
python benchmarks/scaling_tests.py --test all
python benchmarks/scaling_tests.py --test 100b-model
python benchmarks/scaling_tests.py --test node-scaling --nodes 2 4 8
python benchmarks/scaling_tests.py --test long-running --duration 86400

# benchmarks/ray_vs_grpc.py
python benchmarks/ray_vs_grpc.py
python benchmarks/ray_vs_grpc.py --num-trials 200 --num-runs 10
```

---

## 4. What the current evidence supports — and does not support

### Supported (descriptive only; methodology incomplete)

| Claim | Artifact + exact fields | Caveat |
|---|---|---|
| A local CPU-mode run of `roneneldan/TinyStories-1M` recorded `169.77047516823725` tok/s from `420` tokens in `2.47392839999884` s over `8` samples, with `target_met: true` against recorded `target_value: 10.0` | `throughput-small.json`: `tokens_per_sec`, `total_tokens`, `total_time_sec`, `samples`, `target_met`, `target_value`, `model`, `mode`, `nodes` | Hardware, versions, precision, seeds, warmup, date not recorded; `scope_label` conflicts with `mode`; schema is from an unidentified harness revision (§2.3) |
| A speculative-decoding verifier microbenchmark recorded `acceptance_rate_pct: 47.5` over `samples: 8`, with `acceptance_method: "ngram=48%, eagle=78%"`, `target_met: false` against `target_value: 60.0` | `spec-accept-rate.json`: `acceptance_rate_pct`, `acceptance_method`, `samples`, `target_met`, `target_value` | Synthetic random logits (per runner code), not a real model; `model` is `""`; `eagle=78%` exists only inside a display string; no methodology recorded |

### Not supported by these artifacts (do not claim)

- Any GPU performance number: neither artifact records GPU execution
  (`throughput-small.json` has `mode: "cpu"`; `spec-accept-rate.json` has `mode: "local"`
  with no model). No single-GPU raw-speed claim is supported; this matches the strategic
  concession, not a win.
- Any 1.5B-class / 7B-class / 70B model result: the only recorded model is
  `roneneldan/TinyStories-1M` in one artifact and `""` in the other.
- Any real-model speculative-decoding acceptance rate: the spec benchmark is a
  synthetic-logit verifier test.
- Any multi-device / multi-node claim: both artifacts record `nodes: 1`; there are no
  rows with `nodes > 1` and no distributed throughput artifact. The "win on multi-device"
  claim currently has zero measured evidence.
- Any TTFT / ITL / p50 / p95 / p99 latency claim: all latency fields in both artifacts
  are `0.0` (unpopulated defaults).
- Any competitive comparison against vLLM / TGI / llama.cpp: no such artifact exists,
  and `run_competitive.py` returns placeholder zeros (§3.3).
- Reproducibility of either number: required methodology fields are missing in both
  artifacts (§1), and `throughput-small.json`'s schema cannot be produced by the current
  `run.py` (§2.3).

---

## 5. Honest gaps

1. **Methodology is absent.** Hardware, GPU driver, OS, Python/PyTorch/CUDA/transformers
   versions, DistLLM commit, model revision, precision, seeds, warmup, and run date are
   **not recorded** in either artifact. Only `mode`, `nodes`, `samples`, and (for one
   artifact) `model` are recorded.
2. **No TTFT / ITL percentiles.** Both artifacts record `ttft_ms: 0.0`, `itl_ms: 0.0`,
   `latency_p50_ms: 0.0`, `latency_p95_ms: 0.0`, `latency_p99_ms: 0.0`. The current
   `run.py` latency benchmark computes only a median for TTFT/ITL; no p50/p95/p99
   distribution is ever recorded.
3. **No competitive table vs vLLM (or TGI / llama.cpp).** There is no artifact from
   `run_competitive.py`, and the script's `_run_workload()` is a placeholder that
   returns default-valued `BenchmarkResult` objects without making HTTP calls. A real
   competitive table cannot be published until that runner is implemented and executed
   on documented hardware with the same model/workload for every engine.
4. **No multi-device rows.** Both artifacts are single-device (`nodes: 1`); there is no
   multi-node, multi-GPU, or distributed-throughput measurement. The strategic
   multi-device differentiator has no measured evidence yet. (`run.py`'s
   `throughput-dist` and `network-util` paths also contain analytical-estimate fallbacks
   when no server is reachable, so any future row from them must be labeled as measured
   vs estimated.)
5. **No real-model or larger-model throughput.** Only `roneneldan/TinyStories-1M` on CPU
   is recorded; no GPU, no 1.5B/7B/70B, no batch/concurrency sweep. The recorded
   `target_value` of `10.0` in the throughput artifact also does not correspond to the
   current 1.5B-class target table in `run.py`.
6. **Speculative-decoding evidence is synthetic and unmethodical.** `model` is empty,
   the benchmark uses synthetic logits, `eagle=78%` is embedded in a display string
   without a numeric field, and no seeds/warmup/repeats are recorded.
7. **Schema / provenance ambiguity on `throughput-small.json`.** Fields `speedup` and
   `scope_label` are not in the current `BenchmarkResult` dataclass, `target_value`
   differs from the current target constant, and `scope_label: "cpu (scope=cuda)"`
   conflicts with `mode: "cpu"`. The producing harness revision cannot be identified
   from the repository. Reported values are quoted verbatim without interpretation.
8. **No variance or statistical confidence.** `samples: 8` is recorded, but there are
   no repeats, standard deviation, confidence interval, or per-sample values, so no
   significance or run-to-run stability claim is possible.
9. **CI does not consume these artifacts.** `.github/workflows/benchmark-regression.yml`
   reads pytest-benchmark output `benchmarks/results.json` against
   `benchmarks/baseline.json` (neither is one of the two artifacts in this document;
   `benchmarks/*.json` is gitignored, so the baseline is not tracked in the tree).
   The workflow's gate also has structural problems: the `--flamegraph benchmarks/`
   argument makes `regression_check.py` enter flame-graph mode and return before the
   regression comparison (on a directory, `pstats.Stats` raises `PermissionError` or a
   decode error instead of producing a graph), and `--git-aware` compares
   `git diff --name-only HEAD` (working tree vs HEAD), which is empty on a clean
   committed PR checkout, so the gate would print "No files changed; skipping benchmark
   check" and exit 0. These are design gaps to fix, not evidence of passing
   performance.

---

## 6. Provenance and availability

- Artifact paths: `benchmarks/results/spec-accept-rate.json` and
  `benchmarks/results/throughput-small.json`.
- Both files are present on disk in the main checkout's `benchmarks/results/` directory
  and are **gitignored**: `.gitignore` lists `benchmarks/results/` and
  `benchmarks/*.json` (lines 55-57). A fresh worktree does not contain them, which is
  why this document does not treat them as version-pinned repository evidence.
- Other local result JSON files also exist in that ignored directory; only the two files
  named above are in scope for this document. No values from other files are quoted here.
- To make a number publishable, re-run the relevant command from §3 on a documented
  host, save the artifact together with a methodology manifest covering every REQUIRED
  row in §1, and update this document with the recorded values and the manifest path.
