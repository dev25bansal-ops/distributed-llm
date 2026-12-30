"""Packaging-artifact regressions (2026-11-13 packaging audit).

Every failure here is one an installed user hits *after* pip install — the
repo checkout can be entirely healthy while the wheel/sdist drop the files or
declare floors that the shipped code cannot run under:

* pyproject floors for grpcio/protobuf were below the gencode the wheel ships
  (node_pb2_grpc.py raises RuntimeError below grpcio 1.80.0; node_pb2.py
  raises VersionError below protobuf 6.31.1), so a resolver whose pick
  satisfied the declaration still produced an unimportable install.
* Dashboard static assets and the correctness registry were not declared as
  package data, so setuptools dropped them from wheel and sdist.
* The `distllm.dist` package-data glob promised "*.proto" but no .proto
  existed there.
* integrations/docker/docker-compose.gpu.yml had two YAML merge keys in one
  mapping (a construct error for docker compose's Go parser).
* The kustomize overlays pointed a single `patches` entry with `target:` at a
  two-document file, which kustomize v5 rejects.
* The Helm chart's poddisruptionbudget.yaml template called an undefined
  helper and was ungated; the chart could not render at all.

These tests re-derive each requirement from the artifacts (the gencode, the
compose file, the kustomize sources) rather than restating constants, so a
future regeneration that bumps the gencode fails here until the floors move
with it.
"""

from __future__ import annotations

import configparser
import re
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"
MANIFEST = REPO_ROOT / "MANIFEST.in"
GENCODE_GRPC = REPO_ROOT / "src" / "distllm" / "dist" / "node_pb2_grpc.py"
GENCODE_PB2 = REPO_ROOT / "src" / "distllm" / "dist" / "node_pb2.py"
PROTO_ROOT = REPO_ROOT / "proto" / "node.proto"
PROTO_PKG = REPO_ROOT / "src" / "distllm" / "dist" / "node.proto"
COMPOSE_GPU = REPO_ROOT / "integrations" / "docker" / "docker-compose.gpu.yml"
KUSTOMIZE = REPO_ROOT / "integrations" / "kubernetes" / "kustomize"
HELM_TEMPLATES = REPO_ROOT / "integrations" / "kubernetes" / "helm" / "distllm" / "templates"


def _pyproject() -> dict:
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def _deps() -> list[str]:
    return _pyproject()["project"]["dependencies"]


def _dep_floor(name: str) -> tuple[int, ...]:
    """Parse the declared floor of `name` out of [project].dependencies."""
    for dep in _deps():
        m = re.match(rf"{re.escape(name)}>=([0-9][0-9.]*)", dep)
        if m:
            return tuple(int(part) for part in m.group(1).split("."))
    raise AssertionError(f"no floor declared for {name!r} in dependencies: {_deps()}")


def _geq(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """Version-tuple >= that treats (7, 35) == (7, 35, 0)."""
    width = max(len(a), len(b))
    return a + (0,) * (width - len(a)) >= b + (0,) * (width - len(b))


# ===========================================================================
# grpcio / protobuf floors must cover the shipped gencode
# ===========================================================================


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_grpcio_floor_covers_shipped_gencode():
    # The shipped node_pb2_grpc.py hard-requires its generator's grpcio.
    text = GENCODE_GRPC.read_text(encoding="utf-8")
    m = re.search(r"GRPC_GENERATED_VERSION = '([0-9.]+)'", text)
    assert m, "GRPC_GENERATED_VERSION not found in node_pb2_grpc.py"
    required = tuple(int(p) for p in m.group(1).split("."))
    floor = _dep_floor("grpcio")
    assert _geq(floor, required), (
        f"pyproject declares grpcio>={'.'.join(map(str, floor))} but the shipped "
        f"gencode raises RuntimeError below grpcio>={m.group(1)}"
    )


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_protobuf_floor_covers_shipped_gencode():
    # node_pb2.py validates the runtime against the generator's 3-tuple.
    text = GENCODE_PB2.read_text(encoding="utf-8")
    m = re.search(
        r"ValidateProtobufRuntimeVersion\(\s*_runtime_version\.Domain\.PUBLIC,\s*"
        r"(\d+),\s*(\d+),\s*(\d+),",
        text,
    )
    assert m, "ValidateProtobufRuntimeVersion tuple not found in node_pb2.py"
    required = tuple(int(g) for g in m.groups())
    floor = _dep_floor("protobuf")
    assert _geq(floor, required), (
        f"pyproject declares protobuf>={'.'.join(map(str, floor))} but the shipped "
        f"gencode raises VersionError below {'.'.join(map(str, required))}"
    )


# ===========================================================================
# package data: dashboard assets, proto, correctness registry
# ===========================================================================


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_dashboard_assets_declared_as_package_data():
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert "distllm.dashboard" in data, (
        "dashboard static assets are not declared as package data; installed "
        "builds serve 'Dashboard not found'"
    )
    globs = " ".join(data["distllm.dashboard"])
    assert "static/" in globs and "static_v2/" in globs


def test_manifest_covers_dashboard_assets():
    text = MANIFEST.read_text(encoding="utf-8")
    assert "distllm/dashboard/static" in text
    assert "distllm/dashboard/static_v2" in text


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_proto_ships_as_package_data_with_content():
    # The declared glob must match a real file, byte-identical to the root
    # proto (the old promise pointed at a nonexistent src/distllm/dist/*.proto).
    assert PROTO_PKG.exists(), (
        "src/distllm/dist/node.proto is missing; the distllm.dist '*.proto' "
        "package-data declaration matches nothing"
    )
    assert (
        PROTO_PKG.read_bytes() == PROTO_ROOT.read_bytes()
    ), "packaged node.proto drifted from proto/node.proto"
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert "*.proto" in data["distllm.dist"]


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_correctness_registry_shipped_as_package_data():
    data = _pyproject()["tool"]["setuptools"]["package-data"]
    assert "correctness_registry.jsonl" in data.get("distllm.core", []), (
        "the committed determinism evidence is not shipped; an installed copy "
        "reports replay_from_seed(1234, 8, 128) as matches=False"
    )
    # And the file it points at must exist with at least one record.
    registry = REPO_ROOT / "src" / "distllm" / "core" / "correctness_registry.jsonl"
    assert registry.exists()
    assert len(registry.read_text(encoding="utf-8").strip().splitlines()) >= 1


def test_correctness_registry_default_write_is_not_site_packages():
    import sys

    sys.path.insert(0, str(REPO_ROOT / "src"))
    from distllm.core import correctness_harness as ch

    reg = ch.DeterminismRegistry()
    # Recording must never target the package directory (read-only in
    # site-packages); reads still consult the shipped baseline.
    assert reg.path != ch.DEFAULT_REGISTRY_PATH
    assert ch.DEFAULT_REGISTRY_PATH in reg.read_paths


# ===========================================================================
# docker compose: no duplicate merge keys
# ===========================================================================


def _duplicate_merge_key_paths(path: Path) -> list[str]:
    """Paths of mappings containing more than one `<<` key."""
    node = yaml.compose(path.read_text(encoding="utf-8"))
    bad: list[str] = []

    def walk(n, chain: str) -> None:
        if isinstance(n, yaml.MappingNode):
            merges = [k for k, _ in n.value if getattr(k, "value", None) == "<<"]
            if len(merges) > 1:
                bad.append(chain)
            for k, v in n.value:
                walk(v, f"{chain}/{getattr(k, 'value', '?')}")
        elif isinstance(n, yaml.SequenceNode):
            for i, v in enumerate(n.value):
                walk(v, f"{chain}[{i}]")

    walk(node, "")
    return bad


def test_compose_gpu_has_no_duplicate_merge_keys():
    # Two `<<:` keys in one mapping is a construct error for docker compose's
    # Go parser ("mapping key \"<<\" already defined"), rejecting the file.
    assert _duplicate_merge_key_paths(COMPOSE_GPU) == []


def test_compose_gpu_merges_resolve_to_image_and_gpu():
    doc = yaml.safe_load(COMPOSE_GPU.read_text(encoding="utf-8"))
    for name in ("coordinator", "worker-1", "worker-2"):
        svc = doc["services"][name]
        assert svc.get("image", "").startswith("distllm:"), name
        devices = svc["deploy"]["resources"]["reservations"]["devices"]
        assert any(d.get("driver") == "nvidia" for d in devices), name


@pytest.mark.parametrize("relative", [
    "docker-compose.yml",
    "docker-compose.gpu.yml",
    "docker-compose.pro.yml",
    "tests/dist/integration/docker-compose.yml",
])
def test_container_workers_select_a_reachable_bind(relative):
    """Host loopback defaults cannot connect workers in separate containers."""
    import ipaddress
    import shlex

    document = yaml.safe_load((REPO_ROOT / relative).read_text(encoding="utf-8"))
    workers = 0
    for name, service in document["services"].items():
        command = service.get("command", [])
        args = shlex.split(command) if isinstance(command, str) else command
        if not args or args[0] != "distllm-node":
            continue
        workers += 1
        assert "--host" in args, f"{relative}: {name} needs an explicit network bind"
        host = args[args.index("--host") + 1]
        assert not ipaddress.ip_address(host).is_loopback, f"{relative}: {name} binds loopback"
    assert workers, f"{relative}: no worker commands checked"


# ===========================================================================
# kustomize: patches entries point at single-document files
# ===========================================================================


@pytest.mark.parametrize("overlay", ["dev", "staging", "prod"])
def test_overlay_patches_are_single_document_and_match_target(overlay: str):
    kdir = KUSTOMIZE / "overlays" / overlay
    kustomization = yaml.safe_load((kdir / "kustomization.yaml").read_text(encoding="utf-8"))
    checked = 0
    for entry in kustomization.get("patches", []):
        if "path" not in entry or "target" not in entry:
            continue  # inline patches with target are fine
        docs = [
            d for d in yaml.safe_load_all((kdir / entry["path"]).read_text(encoding="utf-8")) if d
        ]
        assert len(docs) == 1, (
            f"{overlay}: patches entry targets {entry['target']} but "
            f"{entry['path']} has {len(docs)} documents; kustomize v5 rejects "
            "a targeted multi-document patch"
        )
        assert docs[0]["kind"] == entry["target"]["kind"], (
            f"{overlay}: {entry['path']} is a {docs[0]['kind']}, target says "
            f"{entry['target']['kind']}"
        )
        assert docs[0]["metadata"]["name"] == entry["target"]["name"], (
            f"{overlay}: {entry['path']} patches "
            f"{docs[0]['metadata']['name']!r}, target says {entry['target']['name']!r}"
        )
        checked += 1
    assert checked >= 2, f"{overlay}: expected coordinator+worker patch entries"


@pytest.mark.parametrize("overlay", ["dev", "staging", "prod"])
def test_overlay_declares_worker_patch_file(overlay: str):
    kdir = KUSTOMIZE / "overlays" / overlay
    assert (kdir / "worker-patch.yaml").exists()
    assert (kdir / "coordinator-patch.yaml").exists()
    # Both files must exist AND be referenced by name, not by accident.
    text = (kdir / "kustomization.yaml").read_text(encoding="utf-8")
    assert "path: worker-patch.yaml" in text
    assert "path: coordinator-patch.yaml" in text


# ===========================================================================
# Helm chart: every include resolves to a defined template
# ===========================================================================


def test_helm_templates_have_no_undefined_includes():
    defined: set[str] = set()
    includes: dict[str, set[str]] = {}
    for tpl in HELM_TEMPLATES.glob("*"):
        text = tpl.read_text(encoding="utf-8")
        for m in re.finditer(r'\{\{-?\s*define\s+"([^"]+)"', text):
            defined.add(m.group(1))
        found = set(re.findall(r'\{\{-?\s*include\s+"([^"]+)"', text))
        if found:
            includes[tpl.name] = found
    missing = {name: sorted(inc - defined) for name, inc in includes.items() if inc - defined}
    assert not missing, f"includes without define: {missing}"


def test_helm_chart_has_single_gated_pdb_template():
    pdbs = sorted(p.name for p in HELM_TEMPLATES.glob("*pdb*"))
    assert pdbs == ["pdb.yaml"], (
        f"expected exactly one PDB template, found {pdbs} — duplicate PDB "
        "templates render two PodDisruptionBudgets for one workload"
    )
    text = (HELM_TEMPLATES / "pdb.yaml").read_text(encoding="utf-8")
    # Gated: values can disable it, and the sibling gate value exists.
    assert "{{- if .Values.podDisruptionBudget.enabled }}" in text
    values = yaml.safe_load(
        (REPO_ROOT / "integrations" / "kubernetes" / "helm" / "distllm" / "values.yaml").read_text(
            encoding="utf-8"
        )
    )
    assert "enabled" in values["podDisruptionBudget"]


# ===========================================================================
# requirements.lock must cover every core dependency (and its transitives)
# ===========================================================================

LOCK = REPO_ROOT / "requirements.lock"
LOCK_CHECKER = REPO_ROOT / "scripts" / "ci" / "check_lock_completeness.py"


def _norm(name: str) -> str:
    return name.lower().replace("_", "-")


def _lock_specs() -> dict[str, str]:
    """Map normalised project name -> locked pin from requirements.lock."""
    specs: dict[str, str] = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)\s*(?:==|>=|<=|~=|!=)\s*(\S+)", line)
        if m:
            specs[_norm(m.group(1))] = m.group(2)
    return specs


def _lock_via_edges() -> dict[str, set[str]]:
    """Return {package: {packages it is 'via'}} from requirements.lock blocks."""
    lines = LOCK.read_text(encoding="utf-8").splitlines()
    via: dict[str, set[str]] = {}
    current: str | None = None
    for line in lines:
        if not line.strip():
            current = None
            continue
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)\s*(?:==|>=|<=|~=|!=)", line)
        if m:
            current = _norm(m.group(1))
            via.setdefault(current, set())
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("#"):
            body = stripped.lstrip("#").strip()
            if body.startswith("via"):
                body = body[len("via"):].strip()
            if not body or body.startswith("distllm"):
                continue
            token = body.split()[0]
            # Only treat real package names as edges; comments such as
            # "0.0.33 requires Python >=3.11 ..." are not parents.
            if re.match(r"^[A-Za-z][A-Za-z0-9_.-]*$", token):
                via[current].add(_norm(token))
    return via


def _installed_requires(name: str) -> list[str]:
    """Return the non-extra Requires-Dist of an installed dist, or []."""
    import importlib.metadata as md

    try:
        dist = md.distribution(name)
    except md.PackageNotFoundError:
        return []
    out = []
    for raw in dist.requires or []:
        try:
            from packaging.requirements import Requirement

            req = Requirement(raw)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            out.append(req.name)
        except Exception:
            # packaging unavailable or unparseable marker: fall back to the
            # name prefix before any version/marker operator.
            name_only = re.split(r"[<>=!~\[; ]", raw.strip(), maxsplit=1)[0]
            if name_only and "; extra" not in raw:
                out.append(name_only)
    return out


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_requirements_lock_covers_every_core_dependency_closure():
    """The lock must contain every *transitive* dependency of the core set,
    not just the direct names.

    Walk the real Requires-Dist metadata of the installed core distribution
    closure (what `pip install .` produces in CI) and require every reachable
    package to be pinned in requirements.lock. A lock that only adds the new
    direct dependency (e.g. jsonschema without attrs/referencing/rpds-py/
    jsonschema-specifications) passes the direct-name checker
    (check_lock_completeness.py) but still breaks the Docker image, which
    installs ONLY the lock.

    When a root is not installed (minimal runner), fall back to the lock's own
    `# via` provenance edges so the test still runs rather than silently
    passing.
    """
    specs = _lock_specs()
    installed_roots = set()
    roots: set[str] = set()
    for dep in _deps():
        name = re.split(r"[<>=!~\[; ]", dep.strip(), maxsplit=1)[0]
        if not name or _norm(name) == "setuptools":
            continue
        norm = _norm(name)
        roots.add(norm)
        try:
            import importlib.metadata as md

            md.distribution(name)
            installed_roots.add(norm)
        except Exception:
            pass

    closure: set[str] = set()
    if installed_roots:
        # Metadata walk from every core root available in this environment.
        stack = list(installed_roots)
        while stack:
            node = stack.pop()
            if node in closure:
                continue
            closure.add(node)
            for child in _installed_requires(node):
                child_norm = _norm(child)
                if child_norm != "setuptools" and child_norm not in closure:
                    stack.append(child_norm)
        # Roots that were not installed can't be walked; still require the
        # direct name itself.
        for r in roots:
            closure.add(r)
    else:
        via = _lock_via_edges()
        children: dict[str, set[str]] = {}
        for pkg, parents in via.items():
            for parent in parents:
                children.setdefault(parent, set()).add(pkg)
        stack = list(roots)
        while stack:
            node = stack.pop()
            if node in closure:
                continue
            closure.add(node)
            stack.extend(children.get(node, ()))

    missing = sorted(name for name in closure if name not in specs)
    assert not missing, (
        "requirements.lock is missing transitive dependencies required by core "
        f"deps: {missing}. The Docker image installs the lock (not pyproject), "
        "so the build succeeds and the runtime hits ModuleNotFoundError on "
        "first import."
    )


@pytest.mark.skipif(tomllib is None, reason="tomllib unavailable")
def test_requirements_lock_lists_every_pyproject_core_dependency():
    # Mirrors scripts/ci/check_lock_completeness.py without the subprocess so
    # the gate is exercised even on runners without an importable repo root.
    specs = _lock_specs()
    missing = []
    for dep in _deps():
        name = re.split(r"[<>=!~\[; ]", dep.strip(), maxsplit=1)[0]
        if name and _norm(name) != "setuptools" and _norm(name) not in specs:
            missing.append(dep)
    assert not missing, f"core deps absent from requirements.lock: {missing}"


def test_lock_completeness_checker_script_is_green():
    """The exact command the dependency-scan workflow runs must exit 0."""
    import subprocess
    import sys

    proc = subprocess.run(
        [sys.executable, str(LOCK_CHECKER)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        "check_lock_completeness.py failed (the dependency-scan workflow red):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
