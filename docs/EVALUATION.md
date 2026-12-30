# Evaluate a workload

Start the [single-computer demo](LAUNCH_DEMO.md), then run evaluation from a
second terminal using the same Python environment. Each JSONL row contains a
question, expected answer, and optional category. The question is sent as one
user message using the same chat formatter as the API. All supplied rows run
once; `--samples` applies to downloaded benchmark subsets.

```json
{"question":"Reply with the word ready.","answer":"ready","category":"smoke"}
```

For the default demo address, use PowerShell:

```powershell
$env:DISTLLM_API_KEY = (Get-Content .distllm/demo/api-key -Raw).Trim()
distllm benchmark eval HuggingFaceTB/SmolLM2-135M-Instruct --url http://127.0.0.1:8000 --samples-file examples/evaluation/support-triage.jsonl --workload-name support-triage-example --max-tokens 32 --min-score 1 --json .distllm/evaluation/support-triage.json
Remove-Item Env:DISTLLM_API_KEY
```

Use the address printed by the launcher if you selected another port. The
six support requests are fictional examples. They are not customer data or
evidence that the small demo model is suitable for support automation. Replace
them with representative examples and agree on a threshold before evaluating
a prospective customer's workload. The threshold of 1 above is an example.

`--min-score` makes the command exit with code 1 if any report falls below
the specified mean score. Inference failures, missing reports, unavailable
benchmarks and invalid result metrics also fail the command. Requested JSON
is written before reporting an execution or quality failure. A completed
evaluation means execution finished; the separate quality gate determines
whether the chosen acceptance threshold passed.

Custom scoring is exact equality after casefolding and collapsing whitespace.
It does not accept an expected answer merely because it appears in a longer
response. It does not grade open-ended usefulness. Each report includes the
canonical workload SHA-256, scoring method, model identity/revision when
available, generation parameters, predictions, errors and categories. Token
counts from the local coordinator are estimates. Failed samples contribute
zero to overall and category accuracy. Score median and standard deviation
describe scored samples; latency metrics include measured failed attempts.

The authenticated API accepts the same rows as `samples` with
`benchmarks: ["custom"]` at `POST /v1/eval/run`. Inference roles are required.
Reports and their samples persist under `DISTLLM_DATA_DIR/eval_results.db`,
or `~/.distllm/eval_results.db` without that setting. Query them through
`GET /v1/eval/results` and `GET /v1/eval/results/{report_id}`. Reports contain
submitted text and model responses; use data appropriate for that server.

`--url` selects the server running the evaluation. That server uses its own
coordinator. The standalone Python runner can instead use an explicit remote
URL and `coordinator_api_key`; it does not forward server environment
credentials. API-level server-fetch URLs accept only public HTTP(S) IP
literals; omit those fields to use the server's own coordinator.

## Downloaded benchmark subsets

Install the optional data dependency into the **server's** environment:

```sh
python -m pip install -e '.[cli,self-hosted,evaluation]'
distllm benchmark eval HuggingFaceTB/SmolLM2-135M-Instruct --benchmarks mmlu,gsm8k --samples 20 --max-tokens 256 --json .distllm/evaluation/benchmarks.json
```

The first run downloads data and needs network access. Missing dependencies,
download errors and empty datasets produce failed reports. No toy data is
substituted. Current dataset inputs and scoring are:

| Input | Pinned revision | Method |
| --- | --- | --- |
| `cais/mmlu`, `all`, test split | `c30699e8356da336a370243923dbaf21066bb9fe` | Four choices; response must be A/B/C/D, optionally followed by a period or closing parenthesis |
| `openai/gsm8k`, `main`, test split | `740312add88f781978c0658806c59bc2815b9866` | Compare final numeric prediction with the reference following `####` |

These use shuffled subsets with seed 42 and the recorded prompt/scorer. They
are not official full-suite results or directly comparable leaderboard scores.
HumanEval is unavailable pending isolated execution of official test cases.
MT-Bench and Arena are unavailable pending their validated conversation and
comparison protocols. The legacy names return explicit failures. Missing or
failed judges never produce length-based substitute scores.

## Reproduce the evaluator integration check

```sh
python scripts/verify_launch.py --model HuggingFaceTB/SmolLM2-135M-Instruct --revision 12fd25f77366fa6b3b4b768ec3050bf629380bac --layers 30 --max-tokens 32 --prompt 'What is the capital of France? Answer in one sentence.' --evaluation --output .distllm/validation/evaluation
```

This checks local inference and two CPU workers on one computer, report
persistence, authentication, wrong-model refusal, unavailable benchmarks and
both CLI quality-gate exits. Its transport test uses a response as its own
reference to verify execution consistency. That check provides no independent
model-quality or customer-acceptance evidence.
Add `--evaluation-workload examples/evaluation/support-triage.jsonl` to
also record the fictional workload. Its illustrative quality threshold is
reported separately from whether the integration check executes correctly.
