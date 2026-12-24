"""PIN: cross-cluster federation (``distllm.dist.federation``) is a scaffold.

``FederationCoordinator`` / ``FederationConfig`` / the heartbeat loop exist and
are unit-tested in isolation, but nothing in the serving path wires them in.
This pin (same pattern as ``tests/lint/test_backend_registry_separation.py``
and ``core/request_pipeline.PREFIX_CACHE_KV_REUSE_WIRED``) records the
measured separation so an accidental — or intentional — wiring change is
caught and reviewed, and so the docstring/spec claims cannot drift back to
claiming the endpoints exist.

Evidence pinned here (measured on the assembled FastAPI app and AST over
``src/distllm``):

1. ``FederationCoordinator.start()`` is never called by production code.
   ``Coordinator.start()`` *constructs* the object via ``_start_subsystem``
   when ``config.federation_config.enabled`` — but ``_start_subsystem`` never
   calls ``start()`` and the call passes no ``post_init``.
2. The API server path can never set ``federation_config``:
   - ``api/server.py`` argparse has no ``--federate`` flag,
   - ``api/server_coordinator.py`` passes no ``federation_config``,
   - ``DistLLMSettings`` has no federation section,
   - ``Coordinator(**kwargs)`` silently drops a ``federation_config`` kwarg,
   - ``api/server_lifespan.py`` has no federation reference at all.
   Only the ``distllm-coordinator --federate`` CLI (``core/coordinator_cli.py``)
   builds a ``FederationConfig``.
3. API routes: ``POST /v1/federation/heartbeat`` is the ONLY federation
   path registered on the app (``include_in_schema=False``, so it is absent
   from ``app.openapi()``).  ``GET /v1/federation/health``,
   ``GET /v1/federation/peers``, ``POST /v1/federation/gossip`` and
   ``/api/v1/federation/{register,peers}`` are NOT registered.
4. No in-tree consumer calls the forwarding / routing / discovery methods.
5. The static ``api_docs`` spec still advertises the unserved paths (it is a
   hand-built dict, not derived from the app) — pinned with a "NOT served yet"
   marker so the docs stop reading as if the routes existed.

When federation is genuinely wired, ``FEDERATION_WIRED`` flips to True and
these assertions fail on purpose; update them together with the wiring.
"""

from __future__ import annotations

import ast
import inspect
import unittest.mock as mock
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "distllm"
FEDERATION_REL = "dist/federation.py"

# The four unserved federation endpoints the module header / api_docs describe.
UNSERVED_PATHS = (
    "/v1/federation/health",
    "/v1/federation/peers",
    "/v1/federation/gossip",
)
# The discovery endpoints FederationPeerDiscovery calls (also unserved).
DISCOVERY_PATHS = (
    "/api/v1/federation/register",
    "/api/v1/federation/peers",
)
SERVED_PATH = "/v1/federation/heartbeat"

# Federation-specific methods that have no production caller today.
UNWIRED_METHODS = frozenset(
    {
        "forward_request_streaming",
        "forward_with_cache_affinity",
        "get_best_peer",
        "get_peers_with_cache",
        "select_peer_for_sla",
        "should_spillover",
        "get_peer_slo_status",
        "check_peer_health",
        "get_all_peers_health",
        "update_cache_digest",
        "_forward_with_retry",
        "_require_tls",
        "_gossip_once",
        "_exchange_heartbeats",
        "_discover_peers",
        "extract_incoming_trace_context",
    }
)

# Modules allowed to reference ``federation_config`` / construct
# ``FederationConfig``: the config schema, the coordinator (subsystem block),
# the coordinator CLI (the one --federate path), the module itself, and the
# lazy-import registry ``dist/__init__.py`` (a string entry, not a consumer).
ALLOWED_FEDERATION_CONFIG_MODULES = frozenset(
    {
        "core/coordinator_config.py",
        "core/coordinator.py",
        "core/coordinator_subsystem.py",
        "core/coordinator_cli.py",
        "dist/federation.py",
        "dist/__init__.py",
    }
)


# ── helpers ───────────────────────────────────────────────────────────


def _iter_src_files():
    for path in sorted(SRC_ROOT.rglob("*.py")):
        yield path.relative_to(SRC_ROOT).as_posix(), path


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return None


def _call_name(node: ast.Call) -> str | None:
    fn = node.func
    if isinstance(fn, ast.Attribute):
        return fn.attr
    if isinstance(fn, ast.Name):
        return fn.id
    return None


# ── 1. the pin flag ───────────────────────────────────────────────────


def test_federation_wired_flag_is_false():
    """The module-level wiring switch must stay False until real wiring lands."""
    from distllm.dist.federation import FEDERATION_WIRED

    assert FEDERATION_WIRED is False


def test_module_docstring_marks_scaffold_and_not_wired():
    import distllm.dist.federation as fed_mod

    doc = fed_mod.__doc__ or ""
    assert "SCAFFOLD" in doc
    assert "NOT WIRED" in doc
    assert "NOT served" in doc
    assert "no in-tree caller" in doc
    assert "FEDERATION_WIRED" in doc
    # The intended -federate CLI invocation is still documented, but must no
    # longer read as if a plain `distllm-coordinator --federate` works
    # end-to-end.
    assert "currently non-functional end-to-end" in doc
    assert "FEDERATION_HEARTBEAT_INTERVAL_S" in (fed_mod.FederationConfig.__doc__ or "")
    assert "FEDERATION_HEARTBEAT_INTERVAL=" not in (fed_mod.FederationConfig.__doc__ or "")


# ── 2. start() is never called by production code ─────────────────────


def test_no_production_code_calls_federation_start():
    """No module under src/distllm calls ``*_federation.start()``."""
    hits: list[str] = []
    for rel, path in _iter_src_files():
        if rel == FEDERATION_REL:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                value = node.func.value
                # self._federation.start() / coord._federation.start() /
                # x._federation.start()
                if (
                    node.func.attr == "start"
                    and isinstance(value, ast.Attribute)
                    and value.attr == "_federation"
                ):
                    hits.append(f"{rel}:{node.lineno}")
    assert hits == [], (
        "production code now calls FederationCoordinator.start(): "
        + ", ".join(hits)
        + ". This is the first half of real federation wiring — flip "
        "FEDERATION_WIRED and update this pin."
    )


def test_coordinator_federation_subsystem_has_no_post_init():
    """The ``_start_subsystem("federation", ...)`` call passes no post_init.

    ``_start_subsystem`` only constructs the object; it does not call
    ``start()``. Without a ``post_init`` the heartbeat/gossip threads never
    run even when the object is built.
    """
    path = SRC_ROOT / "core" / "coordinator.py"
    tree = _parse(path)
    assert tree is not None
    calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and _call_name(node) == "_start_subsystem"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "federation"
        ):
            calls.append(node)
    assert len(calls) == 1, f"expected exactly one federation _start_subsystem call, got {len(calls)}"
    call = calls[0]
    kw = {k.arg for k in call.keywords if k.arg is not None}
    assert "post_init" not in kw, (
        "federation _start_subsystem call gained a post_init (likely "
        "``lambda fc: fc.start()``); real wiring is arriving — update this pin."
    )


def test_subsystem_manager_federation_block_is_dead_code():
    """The duplicate federation block in ``coordinator_subsystem.py`` is dead.

    ``SubsystemManager.start`` is never called anywhere in src (Coordinator
    carries its own self-contained ``start``). Pin that so the duplicate
    doesn't get mistaken for a live wiring path.
    """
    hits: list[str] = []
    for rel, path in _iter_src_files():
        if rel == "core/coordinator_subsystem.py":
            continue
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "start"
                and isinstance(node.func.value, ast.Attribute)
                and node.func.value.attr == "_subsystem_mgr"
            ):
                hits.append(f"{rel}:{node.lineno}")
    assert hits == [], (
        "SubsystemManager.start is now called from " + ", ".join(hits)
        + " — the duplicate federation block in core/coordinator_subsystem.py "
        "became live; update this pin."
    )


# ── 3. API server path can never set federation_config ────────────────


def test_api_server_has_no_federation_config_or_federate_flag():
    for rel in ("api/server.py", "api/server_coordinator.py", "api/server_lifespan.py"):
        text = (SRC_ROOT / rel).read_text(encoding="utf-8", errors="ignore")
        assert "federation_config" not in text, f"{rel} now references federation_config"
    server_text = (SRC_ROOT / "api" / "server.py").read_text(encoding="utf-8", errors="ignore")
    assert "--federate" not in server_text


def test_server_lifespan_has_no_federation_reference():
    """There is no federation wiring in the FastAPI lifespan."""
    text = (SRC_ROOT / "api" / "server_lifespan.py").read_text(encoding="utf-8", errors="ignore")
    lowered = text.lower()
    assert "federation" not in lowered
    assert "federation_config" not in text


def test_settings_have_no_federation_section():
    from distllm.config.settings import DistLLMSettings
    from distllm.core.coordinator_config import CoordinatorConfig

    fields = [n for n in DistLLMSettings.model_fields if "federat" in n.lower()]
    assert fields == [], f"DistLLMSettings gained federation field(s) {fields}"

    cfg = CoordinatorConfig.from_settings(DistLLMSettings())
    assert cfg.federation_config is None
    assert "federation_config" in CoordinatorConfig.model_fields


def test_coordinator_kwargs_path_drops_federation_config(monkeypatch, tmp_path):
    """``Coordinator(model_name=..., federation_config=cfg)`` silently drops it.

    The API server constructs ``Coordinator`` with kwargs (no config object),
    and that constructor path does not forward ``federation_config``.
    This pins the current (dropping) behaviour — when the kwargs path is
    fixed, this test fails on purpose.
    """
    monkeypatch.setenv("DISTLLM_DATA_DIR", str(tmp_path))
    from distllm.core.coordinator import Coordinator
    from distllm.dist.federation import FederationConfig

    cfg = FederationConfig(enabled=True, cluster_id="pin-cluster")
    coord = Coordinator(model_name="pin-tiny", federation_config=cfg)
    try:
        assert coord.config.federation_config is None, (
            "Coordinator kwargs path now forwards federation_config — the "
            "API server could construct a FederationCoordinator; update pin."
        )
        assert getattr(coord, "_federation", None) is None
    finally:
        coord.stop()


def test_only_component_that_builds_federation_config_is_the_cli():
    """``FederationConfig(...)`` is constructed in only one src module today."""
    builders: list[str] = []
    for rel, path in _iter_src_files():
        if rel == FEDERATION_REL:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _call_name(node) == "FederationConfig":
                builders.append(rel)
    assert sorted(set(builders)) == ["core/coordinator_cli.py"], (
        "FederationConfig is now constructed in " + ", ".join(sorted(set(builders)))
    )


def test_federation_config_references_are_confined():
    """No serving module outside the allowlist references federation_config."""
    offenders: list[str] = []
    for rel, path in _iter_src_files():
        if rel in ALLOWED_FEDERATION_CONFIG_MODULES:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if "federation_config" in text or "FederationConfig" in text:
            offenders.append(rel)
    assert offenders == [], (
        "module(s) outside the federation allowlist reference "
        f"federation_config/FederationConfig: {offenders}"
    )


# ── 4. API routes: only POST /v1/federation/heartbeat exists ──────────


def _app_route_paths() -> tuple[set[str], object]:
    """Import the real FastAPI app (torch mocked like tests/api) and list paths."""
    with mock.patch.dict(
        "sys.modules", {"torch": mock.MagicMock(), "torch.cuda": mock.MagicMock()}
    ):
        from distllm.api.server import app  # noqa: PLC0415
    from tests.api._route_helpers import route_paths

    return route_paths(app), app


def test_only_heartbeat_federation_route_is_registered():
    """Only ``POST /v1/federation/heartbeat`` is mounted; the rest are 404."""
    paths, app = _app_route_paths()

    assert SERVED_PATH in paths, "POST /v1/federation/heartbeat route disappeared"
    for missing in UNSERVED_PATHS + DISCOVERY_PATHS:
        assert missing not in paths, (
            f"{missing} is now mounted on the API app — federation endpoints "
            "are being wired; update FEDERATION_WIRED and this pin."
        )

    # No other path in the app mentions "federation" (the /v1/federated/*
    # LoRA routes are a different feature and excluded by prefix).
    federation_like = sorted(
        p for p in paths
        if "federation" in p.lower() and not p.startswith("/v1/federated/")
    )
    assert federation_like == [SERVED_PATH], federation_like

    # The heartbeat route is include_in_schema=False, so it is absent from the
    # generated OpenAPI schema (which is why api_docs advertises it by hand).
    assert SERVED_PATH not in app.openapi()["paths"]

    # And there is no GET handler for the heartbeat path.
    from tests.api._route_helpers import routes_matching

    heartbeat_routes = routes_matching(app, SERVED_PATH)
    assert len(heartbeat_routes) == 1
    assert getattr(heartbeat_routes[0], "methods", set()) == {"POST"}


# ── 5. no in-tree caller of forwarding/routing methods ────────────────


def test_no_in_tree_caller_of_federation_forwarding_methods():
    hits: list[tuple[str, str, int]] = []
    for rel, path in _iter_src_files():
        if rel == FEDERATION_REL:
            continue
        tree = _parse(path)
        if tree is None:
            continue
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
            ):
                continue
            attr = node.func.attr
            if attr in UNWIRED_METHODS:
                # ``start``-style generic names are not in the set; the names
                # above are federation-specific.
                hits.append((attr, rel, node.lineno))
            elif attr == "forward_request":
                # dist/cross_cluster.py also has a forward_request method;
                # only flag federation-flavoured receivers.
                receiver = ast.unparse(node.func.value).lower()
                if "federat" in receiver or "peer" in receiver:
                    hits.append((attr, rel, node.lineno))
    assert hits == [], (
        "federation method(s) now have an in-tree caller: "
        + ", ".join(f"{a}<-{r}:{ln}" for a, r, ln in hits)
        + ". Real wiring is arriving; update FEDERATION_WIRED and this pin."
    )


def test_federation_router_and_forwarder_components_are_unused():
    """``self._router`` / ``self._forwarder`` are constructed but never used."""
    tree = _parse(SRC_ROOT / "dist" / "federation.py")
    assert tree is not None
    stores: dict[str, int] = {"_router": 0, "_forwarder": 0}
    loads: dict[str, int] = {"_router": 0, "_forwarder": 0}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in stores
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            if isinstance(node.ctx, ast.Store):
                stores[node.attr] += 1
            else:
                loads[node.attr] += 1
    assert stores == {"_router": 1, "_forwarder": 1}, stores
    assert loads == {"_router": 0, "_forwarder": 0}, (
        f"FederationCoordinator now reads self._router/self._forwarder: {loads}"
    )


# ── 6. api_docs static spec caveat ────────────────────────────────────


def test_api_docs_marks_unserved_federation_paths():
    """The hand-built api_docs spec must label the unserved paths."""
    from distllm.dist.api_docs import build_distributed_spec

    spec = build_distributed_spec()
    paths = spec["paths"]
    for p in UNSERVED_PATHS:
        assert p in paths, "api_docs schema entry removed — update this pin"
        for op in paths[p].values():
            assert "NOT served" in op.get("description", ""), (
                f"api_docs entry for {p} stopped marking it as not served"
            )


def test_admin_cli_federation_commands_document_404():
    from distllm.dist.admin_cli import cmd_fed_peers, cmd_fed_status

    for fn in (cmd_fed_peers, cmd_fed_status):
        assert "not served" in (fn.__doc__ or "").lower()
        assert "404" in (fn.__doc__ or "")


# ── 7. docstrings that previously over-claimed ────────────────────────


def test_forward_request_retry_helper_docstring_is_honest():
    """``forward_request`` says single attempt; retry helper says unused.

    Also pins the corrected backoff description: with max_retries=3 the
    helper sleeps twice (0.5s, 1.0s) — there is no 2s sleep before the final
    attempt.
    """
    from distllm.dist.federation import FederationCoordinator

    doc = FederationCoordinator.forward_request.__doc__ or ""
    assert "no retry" in doc
    assert "not called" in doc

    retry_doc = FederationCoordinator._forward_with_retry.__doc__ or ""
    assert "not called" in retry_doc.lower()
    assert "two sleeps" in retry_doc
    assert "0.5s, 1s, 2s" not in retry_doc


def test_forward_with_retry_backoff_schedule_matches_docstring(monkeypatch):
    """Empirical check of the backoff sleeps for the default max_retries=3."""
    import asyncio

    import httpx

    from distllm.dist.federation import FederationConfig, FederationCoordinator

    coord = FederationCoordinator(FederationConfig(), "local", "127.0.0.1", 1)
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    async def failing_forward(peer, request, timeout_s=120.0):
        raise httpx.ConnectError("boom")

    monkeypatch.setattr("distllm.dist.federation.asyncio.sleep", fake_sleep)
    monkeypatch.setattr(coord, "forward_request", failing_forward)

    with pytest.raises(httpx.ConnectError):
        asyncio.run(
            coord._forward_with_retry(
                {"cluster_id": "peer-1"}, {"model": "x"}, max_retries=3
            )
        )
    assert len(sleeps) == 2, sleeps
    # 0.5 * 2**0 and 0.5 * 2**1, each jittered ±25%.
    assert 0.5 * 0.75 <= sleeps[0] <= 0.5 * 1.25
    assert 1.0 * 0.75 <= sleeps[1] <= 1.0 * 1.25


def test_start_docstring_marks_never_called():
    from distllm.dist.federation import FederationCoordinator

    doc = FederationCoordinator.start.__doc__ or ""
    assert "never called by production code" in doc
    cls_doc = FederationCoordinator.__doc__ or ""
    assert "FEDERATION_WIRED is False" in cls_doc


def test_spillover_docstring_marks_unwired():
    from distllm.dist.federation import FederationCoordinator

    doc = FederationCoordinator.should_spillover.__doc__ or ""
    assert "not wired" in doc.lower()
    assert "no in-tree caller" in doc


def test_federation_config_env_example_matches_pydantic_field(monkeypatch):
    """The docstring example env var must be the one pydantic actually reads."""
    from distllm.dist.federation import FederationConfig

    doc = FederationConfig.__doc__ or ""
    assert "FEDERATION_HEARTBEAT_INTERVAL_S=30" in doc

    monkeypatch.setenv("FEDERATION_HEARTBEAT_INTERVAL_S", "30")
    cfg = FederationConfig()
    assert cfg.heartbeat_interval_s == 30.0


def test_select_peer_for_sla_signature_still_takes_ignored_args():
    """The documented-ignored args stay on the signature (API compat)."""
    from distllm.dist.federation import FederationCoordinator

    sig = inspect.signature(FederationCoordinator.select_peer_for_sla)
    params = list(sig.parameters)
    assert params == ["self", "quality_tier", "max_latency_ms", "min_capacity"]
    doc = FederationCoordinator.select_peer_for_sla.__doc__ or ""
    assert "ignored" in doc.lower()


def test_get_peer_slo_status_docstring_does_not_claim_latency_tracking():
    from distllm.dist.federation import FederationCoordinator

    doc = FederationCoordinator.get_peer_slo_status.__doc__ or ""
    assert "NOT tracked" in doc
    assert "Tracks latency, throughput, and error rate" not in doc
