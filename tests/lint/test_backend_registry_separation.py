"""PIN: the serving path does not consult the backend registry (NEW-3 gap).

``OllamaBackendAdapter`` (registry name ``ollama``) is registered, and its
settings load from ``ollama:`` / ``DISTLLM_OLLAMA__*`` config — but nothing in
the serving path (coordinator, inference engine, API, worker) selects or
calls a backend adapter. Coordination/serving runs entirely through
``InferenceEngine`` + its five in-process strategies and ``ModelPartitioner``.

There is no backend-selection seam to plug into, so the integration is a
design, not a wiring change: see
``docs/arch/ollama_registry_integration_design.md``.

This test pins the *current separation* so that:

* the accidental arrival of a registry consumer in a serving layer is caught
  and reviewed against that design, and
* when the design IS implemented, these assertions fail on purpose and are
  updated together with the design doc and the allowlist below.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "distllm"
DESIGN_DOC = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "arch"
    / "ollama_registry_integration_design.md"
)

# Registry entry points. Importing any of these from ``distllm.backends`` /
# ``distllm.backends.registry`` (or calling the bare name) counts as
# consulting the backend registry.
REGISTRY_SYMBOLS = frozenset(
    {
        "select_backend",
        "get_backend",
        "BackendRegistry",
        "BackendPlugin",
        "list_backends",
        "list_available_backends",
    }
)

# The ONLY modules outside ``distllm/backends/`` that touch the registry
# today. Each is non-serving:
#   cli/verify.py          -> `benchmark verify list-backends` prints the list
#   cloud/worker_agent.py  -> advertises backend names as worker metadata only
#   verification/runner.py -> stores the selected name in ``_backend_name``
#                             for logging; execution still uses ModelPartitioner
ALLOWED_REGISTRY_CONSUMERS = frozenset(
    {
        "cli/verify.py",
        "cloud/worker_agent.py",
        "verification/runner.py",
    }
)


def _registry_consumers() -> dict[str, list[int]]:
    """Map relative path -> line numbers of registry imports/calls.

    Scans every module under ``src/distllm`` except the ``backends/`` package
    itself (where the registry lives).
    """
    consumers: dict[str, list[int]] = {}
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel.startswith("backends/"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        lines: list[int] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "distllm.backends.registry" or (
                    node.module == "distllm.backends"
                    and any(alias.name in REGISTRY_SYMBOLS for alias in node.names)
                ):
                    lines.append(node.lineno)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("distllm.backends.registry"):
                        lines.append(node.lineno)
            elif isinstance(node, ast.Call):
                fn = node.func
                name = (
                    fn.attr
                    if isinstance(fn, ast.Attribute)
                    else (fn.id if isinstance(fn, ast.Name) else None)
                )
                if name in REGISTRY_SYMBOLS:
                    lines.append(node.lineno)
        if lines:
            consumers[rel] = sorted(set(lines))
    return consumers


def test_design_doc_exists():
    """The comment pointers in this file must resolve to a real design doc."""
    assert DESIGN_DOC.is_file(), f"missing design doc: {DESIGN_DOC}"


def test_only_allowlisted_modules_consult_the_backend_registry():
    """No new registry consumer may appear without revisiting the design.

    If this fails: a module now imports/calls the backend registry. If that
    is the intended NEW-3 wiring, implement it per
    ``docs/arch/ollama_registry_integration_design.md`` and update
    ``ALLOWED_REGISTRY_CONSUMERS`` here in the same change. Otherwise route
    the code through ``InferenceEngine`` instead.
    """
    consumers = _registry_consumers()
    unexpected = sorted(set(consumers) - ALLOWED_REGISTRY_CONSUMERS)
    assert not unexpected, (
        "New backend-registry consumer(s) outside distllm/backends/: "
        + ", ".join(f"{m} (lines {consumers[m]})" for m in unexpected)
        + ". See docs/arch/ollama_registry_integration_design.md before wiring "
        "a generate-only backend into serving."
    )
    missing = sorted(ALLOWED_REGISTRY_CONSUMERS - set(consumers))
    assert not missing, (
        "Allowlisted registry consumer(s) no longer consult the registry: "
        + ", ".join(missing)
        + ". Update ALLOWED_REGISTRY_CONSUMERS in this test."
    )


def test_serving_layers_core_dist_api_have_no_registry_consumer():
    """core/, dist/ and api/ (the serving path) must not consult the registry."""
    consumers = _registry_consumers()
    serving = sorted(
        m for m in consumers if m.startswith(("core/", "dist/", "api/"))
    )
    assert serving == [], (
        "Serving-layer module(s) now consult the backend registry: "
        + ", ".join(f"{m}:{consumers[m]}" for m in serving)
        + ". Serving is still InferenceEngine + in-process strategies; see "
        "docs/arch/ollama_registry_integration_design.md."
    )


def test_inference_engine_has_no_backend_selection_parameter():
    """The engine constructor takes no backend/preferred_backend parameter."""
    from distllm.core.inference_engine import InferenceEngine

    params = list(inspect.signature(InferenceEngine.__init__).parameters)
    backend_params = [p for p in params if "backend" in p.lower()]
    assert backend_params == [], (
        f"InferenceEngine.__init__ gained backend-selection parameter(s) "
        f"{backend_params}; wire them via the design doc's RemoteHttpStrategy "
        "seam or remove them."
    )


def test_default_strategy_is_in_process_not_a_backend_adapter():
    """Strategy selection stays inside distllm.core.strategies (no adapters)."""
    from distllm.backends.protocol import BackendAdapter
    from distllm.core.inference_engine import InferenceEngine

    engine = InferenceEngine(model_name="pin/tiny")
    default_strategy = engine._select_strategy()
    assert type(default_strategy).__module__.startswith("distllm.core.strategies."), (
        f"default strategy is {type(default_strategy).__module__}."
        f"{type(default_strategy).__name__}, expected an in-process strategy"
    )
    assert not isinstance(default_strategy, BackendAdapter)

    # The single-node (local_partitioner) branch is also in-process.
    engine.local_partitioner = object()
    local_strategy = engine._select_strategy()
    assert type(local_strategy).__module__.startswith("distllm.core.strategies.")
    assert not isinstance(local_strategy, BackendAdapter)


def test_coordinator_config_ignores_ollama_and_preferred_backend():
    """CoordinatorConfig.from_settings drops ollama/preferred_backend today."""
    from distllm.config._backends import OllamaSettings
    from distllm.config.settings import DistLLMSettings, HardwareSettings
    from distllm.core.coordinator_config import CoordinatorConfig

    settings = DistLLMSettings(
        model={"name": "pin/tiny"},
        hardware=HardwareSettings(preferred_backend="ollama"),
        ollama=OllamaSettings(base_url="http://127.0.0.1:11434"),
    )
    config = CoordinatorConfig.from_settings(settings)
    dumped = config.model_dump()
    leaky_keys = [
        k
        for k in dumped
        if "ollama" in k.lower() or "backend" in k.lower() or "base_url" in k.lower()
    ]
    assert leaky_keys == [], (
        "CoordinatorConfig now carries backend selection fields "
        f"{leaky_keys}; if intentional, update this pin and "
        "docs/arch/ollama_registry_integration_design.md."
    )
    backend_fields = [
        f for f in CoordinatorConfig.model_fields if "backend" in f.lower()
    ]
    assert backend_fields == []


def test_settings_preferred_backend_is_not_read_at_runtime():
    """No module reads ``<x>.hardware.preferred_backend`` outside config.

    ``hardware.preferred_backend`` validates (accepts ``ollama``) but no
    runtime consumer reads it yet.
    """
    hits: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*.py")):
        rel = path.relative_to(SRC_ROOT).as_posix()
        if rel.startswith("config/"):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "preferred_backend"
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "hardware"
            ):
                hits.append(f"{rel}:{node.lineno}")
    assert hits == [], (
        "Runtime now reads hardware.preferred_backend at "
        + ", ".join(hits)
        + " — update the separation pin and the design doc."
    )
