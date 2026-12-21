"""
NEW-6 follow-up — workflow recipe parity with ci.yml's test job.

Several workflows duplicate ci.yml's test recipe (pip install extras,
``pip install -e sdk/``, ``./.github/actions/generate-protobuf``, the chunked
per-directory pytest script with per-chunk ``COVERAGE_FILE`` + ``coverage
combine``, and the ``scripts/ci/coverage_ratchet.py`` gate) or its lint
commands.  This module pins those duplicated recipes to ci.yml so they cannot
drift again:

  (1) The chunked pytest recipe carriers — release.yml ``build-test``,
      release-dryrun.yml ``build-test`` and quality-gates.yml
      ``coverage-ratchet`` — run the SAME script as ci.yml ``test`` job's step
      "Run tests (chunked per directory)": compared line-by-line with comment
      lines stripped (comment wording may differ; executable lines may not).
  (2) Those carrier jobs install the same extras + SDK, run the
      generate-protobuf action (preconditions for whole-tree collection), and
      end with the same ``coverage_ratchet.py --coverage-xml coverage.xml
      --emit-delta`` gate command as ci.yml's test job.
  (3) NO workflow runs pytest with ``--cov-append`` in an executable line —
      the pre-2026-12-10 stale pattern that raised MemoryError in flush_data
      at chunk ~93 (release run 48554623559) — comments may mention it.
  (4) No mirror workflow passes a hard ``--cov-fail-under`` to pytest (E2: the
      ratchet is the only coverage gate).  reusable-ci.yml is an
      external-consumer template (``workflow_call`` only, no in-repo callers,
      matrix/inputs structure) and is asserted as such rather than compared
      against ci.yml's recipe.
  (5) The blocking lint command mirrored from ci.yml's lint job — the ruff
      ratchet ``python scripts/ci/ruff_ratchet.py`` — is identical in
      release.yml / release-dryrun.yml build-test.

Conventions follow tests/regression_high/test_e1_ci_gates_blocking.py
(PyYAML parse; ``data.get("on", data.get(True))`` for the YAML 1.1 ``on:``
key).
"""

import os

import pytest
import yaml

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
WORKFLOWS = os.path.join(REPO_ROOT, ".github", "workflows")

# The canonical recipe lives in ci.yml's `test` job.
CI_YML = os.path.join(WORKFLOWS, "ci.yml")
CHUNKED_STEP_NAME = "Run tests (chunked per directory)"
RATCHET_CMD = (
    "python scripts/ci/coverage_ratchet.py --coverage-xml coverage.xml --emit-delta"
)
RUFF_RATCHET_RUN = "python scripts/ci/ruff_ratchet.py"

# Workflow/job pairs that mirror ci.yml's chunked test recipe.
CHUNKED_MIRRORS = [
    ("release.yml", "build-test"),
    ("release-dryrun.yml", "build-test"),
    ("quality-gates.yml", "coverage-ratchet"),
]


def _load(path):
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data


def _job(data, job_name):
    job = (data.get("jobs") or {}).get(job_name)
    assert isinstance(job, dict), "job %r missing" % job_name
    return job


def _step_named(job, name):
    for step in job.get("steps", []):
        if isinstance(step, dict) and step.get("name") == name:
            return step
    assert False, "step %r missing from job" % name


def _code_lines(script):
    """Executable lines only: strip full-line comments and blanks, strip edges."""
    out = []
    for ln in script.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def _ci_chunked_step():
    ci = _load(CI_YML)
    return _step_named(_job(ci, "test"), CHUNKED_STEP_NAME)


# --------------------------------------------------------------------------
# (1) Chunked recipe mirrors == ci.yml test job step (executable lines)
# --------------------------------------------------------------------------
@pytest.mark.parametrize("wf,job_name", CHUNKED_MIRRORS)
def test_chunked_recipe_code_lines_match_ci_test_job(wf, job_name):
    ref_step = _ci_chunked_step()
    mirror = _step_named(_job(_load(os.path.join(WORKFLOWS, wf)), job_name), CHUNKED_STEP_NAME)

    # Same shell requirement (Windows runner default shell is PowerShell).
    assert mirror.get("shell") == ref_step.get("shell") == "bash"

    ref_code = _code_lines(ref_step["run"])
    mirror_code = _code_lines(mirror["run"])
    assert mirror_code == ref_code, (
        "%s:%s chunked test script DRIFTED from ci.yml's test job "
        "(executable lines differ; mirror the ci.yml step verbatim)" % (wf, job_name)
    )


@pytest.mark.parametrize("wf,job_name", CHUNKED_MIRRORS)
def test_chunked_recipe_key_tokens_present(wf, job_name):
    """Documented invariant: the pytest flags / coverage recipe lines."""
    script = _step_named(_job(_load(os.path.join(WORKFLOWS, wf)), job_name), CHUNKED_STEP_NAME)["run"]
    code = "\n".join(_code_lines(script))
    required = [
        # per-chunk coverage file (NOT --cov-append)
        'COVERAGE_FILE=".coverage.chunk$chunk_n" pytest "$@" -q -p no:cacheprovider',
        # marker filter
        '-m "not e2e and not slow and not chaos and not benchmark"',
        # coverage options: no per-chunk report, no hard floor
        "--cov=distllm --cov-report=",
        "--continue-on-collection-errors",
        # exit 5 ("no tests collected") is not a failure
        'if [ "$rc" -ne 0 ] && [ "$rc" -ne 5 ]; then',
        # regression_high is split per file (OOM on the 7 GB runner)
        "for f in tests/regression_high/test_*.py; do",
        # root-level tests/*.py explicitly, not --ignore-glob
        "run_chunk tests/*.py",
        # chunk merging
        "coverage combine || true",
        "coverage xml || true",
        "exit $failed",
    ]
    for tok in required:
        assert tok in code, "%s:%s chunked recipe missing token: %r" % (wf, job_name, tok)

    # The stale patterns must not be executable lines.
    for stale in ("--cov-append", "--cov-fail-under"):
        assert stale not in code, (
            "%s:%s still executes %r in the chunked test recipe"
            % (wf, job_name, stale)
        )


# --------------------------------------------------------------------------
# (2) Carrier jobs: same installs / protobuf action / ratchet gate as ci.yml
# --------------------------------------------------------------------------
@pytest.mark.parametrize("wf,job_name", CHUNKED_MIRRORS)
def test_carrier_job_installs_same_extras_and_sdk_as_ci(wf, job_name):
    ci_test = _job(_load(CI_YML), "test")
    ci_installs = [
        s.get("run") for s in ci_test.get("steps", [])
        if isinstance(s, dict) and (s.get("run") or "").startswith("pip install")
    ]
    mirror_job = _job(_load(os.path.join(WORKFLOWS, wf)), job_name)
    mirror_installs = [
        s.get("run") for s in mirror_job.get("steps", [])
        if isinstance(s, dict) and (s.get("run") or "").startswith("pip install")
    ]
    assert ci_installs == [
        'pip install -e ".[dev,testing,cli,observability]"',
        "pip install -e sdk/",
    ]
    assert mirror_installs == ci_installs, (
        "%s:%s pip installs drifted from ci.yml test job: %r" % (wf, job_name, mirror_installs)
    )

    uses = [
        s.get("uses") for s in mirror_job.get("steps", [])
        if isinstance(s, dict) and s.get("uses")
    ]
    assert "./.github/actions/generate-protobuf" in uses, (
        "%s:%s missing generate-protobuf action (dist-importing tests die at "
        "collection without node_pb2)" % (wf, job_name)
    )


@pytest.mark.parametrize("wf,job_name", CHUNKED_MIRRORS)
def test_carrier_job_runs_coverage_ratchet_gate_like_ci(wf, job_name):
    ci_runs = [
        s.get("run") for s in _job(_load(CI_YML), "test").get("steps", [])
        if isinstance(s, dict) and s.get("run")
    ]
    assert RATCHET_CMD in ci_runs
    mirror_runs = [
        s.get("run") for s in _job(_load(os.path.join(WORKFLOWS, wf)), job_name).get("steps", [])
        if isinstance(s, dict) and s.get("run")
    ]
    assert RATCHET_CMD in mirror_runs, (
        "%s:%s missing the ci.yml coverage ratchet gate command" % (wf, job_name)
    )


# --------------------------------------------------------------------------
# (3) No workflow executes --cov-append anywhere (stale recipe detector)
# --------------------------------------------------------------------------
def test_no_workflow_executes_cov_append():
    offenders = []
    ymls = sorted(f for f in os.listdir(WORKFLOWS) if f.endswith(".yml"))
    assert ymls, "no workflows found"
    for fn in ymls:
        data = _load(os.path.join(WORKFLOWS, fn))
        for jn, job in (data.get("jobs") or {}).items():
            if not isinstance(job, dict):
                continue
            for step in job.get("steps", []) or []:
                run = step.get("run") if isinstance(step, dict) else None
                if not isinstance(run, str):
                    continue
                for ln in _code_lines(run):
                    if "--cov-append" in ln:
                        offenders.append("%s:%s: %s" % (fn, jn, ln[:110]))
    assert not offenders, (
        "stale --cov-append coverage recipe still executed (use per-chunk "
        "COVERAGE_FILE + coverage combine):\n" + "\n".join(offenders)
    )


# --------------------------------------------------------------------------
# (4) No hard --cov-fail-under in mirror recipes (E2: ratchet is the gate)
# --------------------------------------------------------------------------
def test_no_cov_fail_under_in_mirror_recipe_code():
    """reusable-ci.yml is excluded: it is an external-consumer template whose
    `coverage-threshold` input defaults to 80 (workflow_call only, no
    in-repo callers — see test_reusable_ci_is_external_template)."""
    offenders = []
    carriers = [("ci.yml", "test")] + CHUNKED_MIRRORS
    for fn, jn in carriers:
        data = _load(os.path.join(WORKFLOWS, fn))
        for step in _job(data, jn).get("steps", []) or []:
            run = step.get("run") if isinstance(step, dict) else None
            if not isinstance(run, str):
                continue
            for ln in _code_lines(run):
                if "--cov-fail-under" in ln:
                    offenders.append("%s:%s: %s" % (fn, jn, ln[:110]))
    assert not offenders, (
        "hard --cov-fail-under floor reintroduced (E2: the coverage ratchet is "
        "the only coverage gate):\n" + "\n".join(offenders)
    )


def test_reusable_ci_is_external_template_not_invoked_internally():
    """Documented boundary: reusable-ci.yml has a matrix/inputs structure
    (not a mirror of ci.yml's recipe) and no in-repo workflow calls it."""
    data = _load(os.path.join(WORKFLOWS, "reusable-ci.yml"))
    on = data.get("on", data.get(True))
    assert isinstance(on, dict) and "workflow_call" in on, (
        "reusable-ci.yml must be a workflow_call template"
    )
    callers = []
    for fn in sorted(os.listdir(WORKFLOWS)):
        if not fn.endswith(".yml") or fn == "reusable-ci.yml":
            continue
        raw = open(os.path.join(WORKFLOWS, fn), encoding="utf-8").read()
        # job-level `uses:` (not comments)
        for ln in raw.splitlines():
            if ln.lstrip().startswith("#"):
                continue
            if "uses:" in ln and "reusable-ci.yml" in ln:
                callers.append("%s: %s" % (fn, ln.strip()))
    assert not callers, (
        "reusable-ci.yml gained in-repo callers — it must then be pinned to "
        "ci.yml's recipe like the other mirrors:\n" + "\n".join(callers)
    )


# --------------------------------------------------------------------------
# (5) Lint-command mirrors: ruff ratchet command identical to ci.yml lint
# --------------------------------------------------------------------------
def test_ruff_ratchet_command_identical_across_mirrors():
    ci_lint = _job(_load(CI_YML), "lint")
    ci_runs = [
        s.get("run") for s in ci_lint.get("steps", [])
        if isinstance(s, dict) and s.get("run")
    ]
    assert RUFF_RATCHET_RUN in ci_runs

    for wf, job_name in (
        ("release.yml", "build-test"),
        ("release-dryrun.yml", "build-test"),
    ):
        runs = [
            s.get("run")
            for s in _job(_load(os.path.join(WORKFLOWS, wf)), job_name).get("steps", [])
            if isinstance(s, dict) and s.get("run")
        ]
        assert RUFF_RATCHET_RUN in runs, (
            "%s:%s must run the ci.yml lint ratchet command %r"
            % (wf, job_name, RUFF_RATCHET_RUN)
        )
        # must not fall back to a blocking bare ruff check
        assert not any(
            r.strip().startswith("ruff check") and "|| true" not in r
            for r in runs
        ), "%s:%s runs a blocking bare `ruff check`" % (wf, job_name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
