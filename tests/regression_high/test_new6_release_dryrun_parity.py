"""
NEW-6 regression test — release-dryrun.yml must mirror release.yml's build-test.

The release gate (`build-test` in release.yml) only ran on tags, so gate
regressions surfaced on release day instead of merge day. release-dryrun.yml
runs the same build-test on every push to master (and workflow_dispatch).

This test asserts, by parsing the workflow YAML (PyYAML):
  (1) release-dryrun.yml's `build-test` job is EQUAL (parsed dict equality,
      covering step order, run: bodies, uses:, with:, runs-on) to
      release.yml's `build-test` job — drift fails here,
  (2) release-dryrun.yml triggers on push: branches: [master] and has
      workflow_dispatch,
  (3) release-dryrun.yml permissions are exactly {"contents": "read"}
      (no write scopes — it must never be able to publish),
  (4) release-dryrun.yml has NO publish jobs: the only jobs allowed are
      build-test and the parity drift-guard itself,
  (5) the parity job exists and its inline parsed-YAML comparison passes
      when executed.
"""

import os
import re
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
WORKFLOWS = os.path.join(REPO_ROOT, ".github", "workflows")
RELEASE_YML = os.path.join(WORKFLOWS, "release.yml")
DRYRUN_YML = os.path.join(WORKFLOWS, "release-dryrun.yml")

# Jobs in release.yml that publish/build artifacts. None of these may appear
# in release-dryrun.yml.
RELEASE_PUBLISH_JOBS = {
    "build-docker",
    "publish-pypi",
    "publish-integrations",
    "publish-helm",
    "generate-sbom",
    "publish-vscode",
    "create-release",
}


def _load(path):
    with open(path) as f:
        data = yaml.safe_load(f)
    # PyYAML 1.1 parses the YAML `on:` key as the boolean True.
    # Normalise so we can look it up as either "on" or True.
    on = data.get("on", data.get(True))
    return data, on


def _push_branches(on):
    if not isinstance(on, dict):
        return None
    push = on.get("push")
    if not isinstance(push, dict):
        return None
    return push.get("branches")


# --------------------------------------------------------------------------
# (1) build-test parity — the core drift assertion
# --------------------------------------------------------------------------
def test_build_test_job_matches_release_yml_parsed():
    assert os.path.exists(RELEASE_YML), "release.yml missing"
    assert os.path.exists(DRYRUN_YML), "release-dryrun.yml missing"
    rel, _ = _load(RELEASE_YML)
    dry, _ = _load(DRYRUN_YML)

    ref_job = rel["jobs"]["build-test"]
    dry_job = dry["jobs"]["build-test"]

    # Exact parsed equality: step order, run: bodies, uses:, with:, runs-on.
    assert dry_job == ref_job, (
        "release-dryrun.yml build-test has DRIFTED from release.yml build-test; "
        "mirror the change identically (see the sync header in release-dryrun.yml)"
    )

    # Redundant structural sanity so a failure message is legible even if
    # the equality assertion is changed later.
    assert dry_job["runs-on"] == "ubuntu-latest"
    assert len(dry_job["steps"]) == len(ref_job["steps"]) == 10
    assert dry_job["steps"][0] == {"uses": "actions/checkout@v4"}
    assert dry_job["steps"][-1]["name"] == "Coverage ratchet gate"


def test_build_test_header_says_keep_in_sync():
    """The file must keep its sync warning header (human-readable guard)."""
    raw = open(DRYRUN_YML, encoding="utf-8").read()
    assert "mirror of release.yml build-test; keep in sync" in raw.splitlines()[0]


# --------------------------------------------------------------------------
# (2) triggers — push to master + workflow_dispatch
# --------------------------------------------------------------------------
def test_dryrun_triggers_on_push_master_and_dispatch():
    data, on = _load(DRYRUN_YML)
    assert isinstance(on, dict), "release-dryrun.yml must have an `on:` block"
    assert _push_branches(on) == ["master"], (
        "release-dryrun.yml must trigger on push: branches: [master], got %r"
        % (_push_branches(on),)
    )
    assert "workflow_dispatch" in on, "workflow_dispatch trigger missing"


# --------------------------------------------------------------------------
# (3) permissions — read-only, exactly
# --------------------------------------------------------------------------
def test_dryrun_permissions_are_read_only_contents():
    data, _ = _load(DRYRUN_YML)
    assert data.get("permissions") == {"contents": "read"}, (
        "release-dryrun.yml permissions must be exactly {'contents': 'read'}, "
        "got %r" % (data.get("permissions"),)
    )


# --------------------------------------------------------------------------
# (4) no publish jobs — only build-test + the parity drift guard
# --------------------------------------------------------------------------
def test_dryrun_has_no_publish_jobs():
    data, _ = _load(DRYRUN_YML)
    jobs = set(data.get("jobs", {}).keys())
    assert jobs == {"build-test", "parity"}, (
        "release-dryrun.yml must contain only the build-test mirror and the "
        "parity drift guard, got %r" % sorted(jobs)
    )
    leaked = jobs & RELEASE_PUBLISH_JOBS
    assert not leaked, "publish/build jobs leaked into release-dryrun.yml: %r" % (
        sorted(leaked)
    )
    for name in jobs:
        assert "publish" not in name.lower(), (
            "release-dryrun.yml must not define publish jobs: %r" % name
        )


# --------------------------------------------------------------------------
# (5) parity job — exists and its inline parsed-YAML comparison passes
# --------------------------------------------------------------------------
def test_parity_job_runs_inline_sync_check():
    data, _ = _load(DRYRUN_YML)
    parity = data["jobs"].get("parity")
    assert parity is not None, "parity job missing from release-dryrun.yml"
    assert parity.get("runs-on") == "ubuntu-latest"

    runs = [s.get("run", "") for s in parity.get("steps", []) if isinstance(s, dict)]
    combined = "\n".join(runs)
    assert "yaml.safe_load" in combined, "parity job must parse YAML via yaml.safe_load"
    assert "['jobs']['build-test']" in combined, (
        "parity job must compare the build-test jobs"
    )
    assert "release.yml" in combined and "release-dryrun.yml" in combined

    # Execute the parity script for real (extract the `python -c "..."` code
    # from the step and run it with this interpreter from the repo root).
    m = re.search(r'python\s+-c\s+"([^"]+)"', combined)
    assert m, "parity job step must be a `python -c \"...\"` one-liner"
    code = m.group(1)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, (
        "parity one-liner failed (drift or broken script):\n"
        "stdout: %s\nstderr: %s" % (proc.stdout, proc.stderr)
    )
    assert "build-test in sync: True" in proc.stdout


# --------------------------------------------------------------------------
# Raw-text fallback (mirrors test_e1's grep-based belt-and-braces style)
# --------------------------------------------------------------------------
def test_no_publish_or_write_permission_raw():
    raw = open(DRYRUN_YML, encoding="utf-8").read()
    text = "\n".join(
        ln for ln in raw.splitlines() if not ln.lstrip().startswith("#")
    )
    # No write permission anywhere in real YAML.
    assert "contents: write" not in text
    assert "packages: write" not in text
    # No publish job names as real job keys.
    for job in RELEASE_PUBLISH_JOBS:
        assert not re.search(r"^  %s:\s*$" % re.escape(job), text, re.M), (
            "publish job %r present in release-dryrun.yml" % job
        )
    # No secret usage anywhere (dry run must not need publishing creds).
    assert "secrets." not in text, "release-dryrun.yml must not reference secrets"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
