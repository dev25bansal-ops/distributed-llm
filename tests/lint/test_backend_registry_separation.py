"""PIN: the NEW-3 remote-backend seam (Ollama via RemoteHttpStrategy).

Before NEW-3 the serving path never consulted the backend registry.  The
integration design (``docs/arch/ollama_registry_integration_design.md``) is
now implemented as the smallest honest seam:

* ``core/strategies/remote_http.py::RemoteHttpStrategy`` bridges a
  generate-only adapter (async ``generate``/``generate_stream``) to the sync
  ``GenerationStrategy`` protocol.
* ``InferenceEngine(remote_backend=<adapter>)`` selects that strategy —
  winning over ``local_partitioner`` and per-request ``spec_method``.
* ``CoordinatorConfig.from_settings()`` carries ``hardware.preferred_backend``
  and the ``ollama:`` section.
* ``api/server_coordinator.py::create_coordinator()`` is the ONLY serving
  module that consults the backend registry: when
  ``hardware.preferred_backend`` names a generate-only backend it resolves it
  through ``select_backend(preferred_backend=..., require_forward=False)`` and
  passes the adapter to ``Coordinator(..., remote_backend=...)``.
* ``api/streaming.py``, ``api/routes/health.py``, ``plugins/health_plugin.py``
  and ``core/request_pipeline.py`` read the adapter ALREADY attached to the
  coordinator/engine (``get_remote_backend``) — none of them import or call
  the registry.

This file pins that shape so drift is caught in review:

* new registry consumers outside the allowlist fail the first test,
* serving-layer registry consumers are limited to the one allowlisted
  coordinator factory,
* the engine's backend parameter is exactly ``remote_backend``,
* ``hardware.preferred_backend`` is read at runtime by exactly one module.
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

# The ONLY modules outside ``distllm/backends/`` that touch the registry.
# Three are non-serving (pre-existing); the fourth is the NEW-3 seam:
#   cli/verify.py                -> `benchmark verify list-backends` prints the list
#   cloud/worker_agent.py        -> advertises backend names as worker metadata only
#   verification/runner.py       -> stores the selected name in ``_backend_name``
#                                   for logging; execution still uses ModelPartitioner
#   api/server_coordinator.py    -> NEW-3: create_coordinator() resolves a
#                                   generate-only preferred_backend (ollama) via
#                                   select_backend(require_forward=False) and
#                                   hands the adapter to Coordinator(remote_backend=)
ALLOWED_REGISTRY_CONSUMERS = frozenset(
    {
        "cli/verify.py",
        "cloud/worker_agent.py",
        "verification/runner.py",
        "api/server_coordinator.py",
    }
)

# Serving layers (``core/``, ``dist/``, ``api/``): the design's single seam is
# the coordinator factory; every other serving module receives the adapter
# instance through ``remote_backend`` instead of consulting the registry.
ALLOWED_SERVING_REGISTRY_CONSUMERS = frozenset({"api/server_coordinator.py"})

# Runtime modules allowed to read ``<x>.hardware.preferred_backend``.
ALLOWED_PREFERRED_BACKEND_READERS = frozenset({"api/server_coordinator.py"})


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


def _preferred_backend_readers() -> list[str]:
    """Modules reading ``<x>.hardware.preferred_backend`` outside config/."""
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
    return hits


def test_design_doc_exists():
    """The comment pointers in this file must resolve to a real design doc."""
    assert DESIGN_DOC.is_file(), f"missing design doc: {DESIGN_DOC}"


def test_only_allowlisted_modules_consult_the_backend_registry():
    """No new registry consumer may appear without revisiting the design.

    If this fails: a module now imports/calls the backend registry. If that
    is an intended extension of the NEW-3 wiring, update
    ``docs/arch/ollama_registry_integration_design.md`` and
    ``ALLOWED_REGISTRY_CONSUMERS`` here in the same change. Otherwise route
    the code through ``InferenceEngine(remote_backend=...)`` instead.
    """
    consumers = _registry_consumers()
    unexpected = sorted(set(consumers) - ALLOWED_REGISTRY_CONSUMERS)
    assert not unexpected, (
        "New backend-registry consumer(s) outside distllm/backends/: "
        + ", ".join(f"{m} (lines {consumers[m]})" for m in unexpected)
        + ". See docs/arch/ollama_registry_integration_design.md before wiring "
        "another generate-only backend into serving."
    )
    missing = sorted(ALLOWED_REGISTRY_CONSUMERS - set(consumers))
    assert not missing, (
        "Allowlisted registry consumer(s) no longer consult the registry: "
        + ", ".join(missing)
        + ". Update ALLOWED_REGISTRY_CONSUMERS in this test."
    )


def test_serving_layers_consult_registry_only_at_the_coordinator_factory():
    """core/, dist/ and api/ may consult the registry ONLY in create_coordinator."""
    consumers = _registry_consumers()
    serving = sorted(
        m for m in consumers if m.startswith(("core/", "dist/", "api/"))
    )
    assert serving == sorted(ALLOWED_SERVING_REGISTRY_CONSUMERS), (
        "Serving-layer registry consumers changed: "
        + ", ".join(f"{m}:{consumers[m]}" for m in serving)
        + ". The designed seam is api/server_coordinator.py only; every other "
        "serving module receives the adapter via remote_backend= / "
        "get_remote_backend(). See docs/arch/ollama_registry_integration_design.md."
    )


def test_inference_engine_backend_parameter_is_exactly_remote_backend():
    """The engine accepts an adapter instance — the only backend parameter."""
    from distllm.core.inference_engine import InferenceEngine

    params = list(inspect.signature(InferenceEngine.__init__).parameters)
    backend_params = [p for p in params if "backend" in p.lower()]
    assert backend_params == ["remote_backend"], (
        f"InferenceEngine.__init__ backend parameter(s) {backend_params}; the "
        "NEW-3 seam is exactly `remote_backend` (adapter instance), and it "
        "must stay last with default None so existing callers are unaffected."
    )
    sig = inspect.signature(InferenceEngine.__init__)
    assert sig.parameters["remote_backend"].default is None


def test_default_strategy_is_in_process_and_remote_selects_remote_strategy():
    """Without remote_backend the default stays in-process; with one, remote wins."""
    from distllm.backends.protocol import BackendAdapter
    from distllm.core.inference_engine import InferenceEngine
    from distllm.core.strategies import RemoteHttpStrategy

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

    # With a remote backend, RemoteHttpStrategy wins over local_partitioner
    # and over per-request spec_method overrides.
    fake_adapter = object()
    remote_engine = InferenceEngine(
        model_name="llama3.2", remote_backend=fake_adapter
    )
    remote_engine.local_partitioner = object()
    assert isinstance(remote_engine._select_strategy(), RemoteHttpStrategy)
    assert isinstance(
        remote_engine._select_strategy(spec_method="greedy"), RemoteHttpStrategy
    )
    assert remote_engine._remote_backend is fake_adapter


def test_coordinator_config_carries_preferred_backend_and_ollama():
    """CoordinatorConfig.from_settings() copies the backend selection fields."""
    from distllm.config._backends import OllamaSettings
    from distllm.config.settings import DistLLMSettings, HardwareSettings
    from distllm.core.coordinator_config import CoordinatorConfig

    settings = DistLLMSettings(
        model={"name": "llama3.2"},
        hardware=HardwareSettings(preferred_backend="ollama"),
        ollama=OllamaSettings(
            base_url="http://127.0.0.1:11434", timeout_s=12.5, keep_alive="10m"
        ),
    )
    config = CoordinatorConfig.from_settings(settings)
    assert config.preferred_backend == "ollama"
    assert config.ollama == {
        "base_url": "http://127.0.0.1:11434",
        "timeout_s": 12.5,
        "keep_alive": "10m",
    }
    dumped = config.model_dump()
    assert dumped["preferred_backend"] == "ollama"
    assert dumped["ollama"]["base_url"] == "http://127.0.0.1:11434"

    # Defaults stay neutral and duck-typed settings without the sections are
    # tolerated (from_settings copies defensively).
    default_cfg = CoordinatorConfig(model_name="pin/tiny")
    assert default_cfg.preferred_backend == "auto"
    assert default_cfg.ollama == {}


def test_settings_preferred_backend_read_only_in_coordinator_factory():
    """Runtime reads of ``settings.hardware.preferred_backend`` are allowlisted."""
    hits = [h for h in _preferred_backend_readers()]
    modules = sorted({h.split(":", 1)[0] for h in hits})
    assert modules == sorted(ALLOWED_PREFERRED_BACKEND_READERS), (
        "Runtime reads of hardware.preferred_backend at "
        + ", ".join(hits)
        + " — expected only "
        + ", ".join(sorted(ALLOWED_PREFERRED_BACKEND_READERS))
        + ". Update the pin and docs/arch/ollama_registry_integration_design.md."
    )
