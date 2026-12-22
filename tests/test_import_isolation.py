"""Import-isolation regression tests for the lazy package facades (PERF-2).

``docs/_map/Comprehensive Analysis 2026-12-12.md`` §2.4 measures that
``import distllm.core.differential_privacy`` pulls ~500 MB of torch into the
process, and requires a CI check that ``import distllm`` leaves ``torch`` and
``transformers`` out of ``sys.modules``.

The top-level package, ``distllm.core`` and ``distllm.security`` use PEP 562
``__getattr__`` lazy maps.  These tests pin that:

* plain ``import distllm`` / ``import distllm.core`` stay torch-free and do not
  eagerly import any submodules;
* lazy attribute access for the torch-free public symbols stays torch-free;
* the ``distllm.core`` lazy map exports the symbols its target modules
  declare in ``__all__`` (``DifferentialPrivacy`` and friends were missing,
  so ``from distllm.core import DifferentialPrivacy`` raised AttributeError);
* direct submodule imports that used to pull torch at module scope
  (``core.differential_privacy``, ``core.kv_cache``, any ``security.*`` via
  the eager package init) stay torch-free, because torch is now resolved
  lazily inside the tensor-touching methods;
* every name previously importable from ``distllm.security`` still resolves
  through its lazy map, and the package keeps working on torch-free installs
  (tensor paths raise the ``self-hosted`` install hint).

Every probe runs in a FRESH interpreter (``sys.executable -c``) with this
worktree's ``src/`` prepended to ``sys.path``, so ``sys.modules`` reflects only
what the probed import pulled in.  Membership of ``torch``/``transformers`` in
``sys.modules`` is the hard assertion; the RSS delta is a coarse secondary
signal and is skipped when psutil is unavailable in the probe interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
_MARKER = "IMPORT_ISOLATION_PROBE:"

# Runs ``code`` (argv[2]) in a clean interpreter after putting this worktree's
# src/ first on sys.path, then reports module membership and RSS delta as JSON.
_PROBE = r"""
import sys, json
src = sys.argv[1]
code = sys.argv[2]
sys.path.insert(0, src)

_proc = None
_rss_before = 0
try:
    import psutil
    _proc = psutil.Process()
    _rss_before = _proc.memory_info().rss
except Exception:
    _proc = None

_result = {
    "ok": True,
    "error": "",
    "torch": False,
    "transformers": False,
    "rss_delta_mb": None,
    "distllm_file": "",
}
try:
    exec(code, {"__name__": "__main__"})
except Exception as exc:
    _result["ok"] = False
    _result["error"] = "%s: %s" % (type(exc).__name__, exc)

_result["torch"] = "torch" in sys.modules
_result["transformers"] = "transformers" in sys.modules
if _proc is not None:
    _result["rss_delta_mb"] = round(
        (_proc.memory_info().rss - _rss_before) / 1048576.0, 1
    )
try:
    import distllm
    _result["distllm_file"] = getattr(distllm, "__file__", "") or ""
except Exception:
    pass
print("IMPORT_ISOLATION_PROBE:" + json.dumps(_result))
"""


def _run_import(code: str, timeout: int = 120) -> dict:
    """Execute ``code`` in a fresh interpreter and return the probe result."""
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + existing if existing else "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(SRC), code],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
        cwd=str(SRC.parent),
    )
    assert proc.returncode == 0, f"probe interpreter crashed (rc={proc.returncode}):\n{proc.stderr}"
    for line in proc.stdout.splitlines():
        if line.startswith(_MARKER):
            return json.loads(line[len(_MARKER) :])
    raise AssertionError(
        f"probe produced no result line:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )


def _assert_distllm_is_worktree_local(result: dict) -> None:
    path = result["distllm_file"]
    assert path, "distllm did not resolve in the probe interpreter"
    assert Path(path).resolve().is_relative_to(SRC.resolve()), (
        f"distllm resolved to {path}, outside {SRC} — an installed/editable copy "
        "shadowed this worktree's src/"
    )


# ── Hard assertions: plain imports stay torch-free ──────────────────────────


def test_import_distllm_does_not_load_torch():
    r = _run_import("import distllm")
    assert r["ok"], r["error"]
    _assert_distllm_is_worktree_local(r)
    assert r["torch"] is False, "import distllm pulled torch into sys.modules"
    assert r["transformers"] is False, "import distllm pulled transformers into sys.modules"


def test_import_distllm_core_does_not_load_torch():
    r = _run_import("import distllm.core")
    assert r["ok"], r["error"]
    assert r["torch"] is False, "import distllm.core pulled torch into sys.modules"
    assert r["transformers"] is False


def test_import_distllm_loads_no_submodules_eagerly():
    code = (
        "import sys, distllm\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('distllm.'))\n"
        "assert not loaded, loaded\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_import_distllm_core_loads_no_submodules_eagerly():
    code = (
        "import sys, distllm.core\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('distllm.core.'))\n"
        "assert not loaded, loaded\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


# ── Lazy attribute access for torch-free symbols stays torch-free ───────────

TORCH_FREE_TOP_LEVEL = [
    "BatchScheduler",
    "Sequence",
    "SequenceStatus",
    "ScheduledBatch",
    "SystemMonitor",
    "NodeRegistration",
    "ModelHotSwapManager",
]

TORCH_FREE_CORE = [
    "BatchScheduler",
    "Sequence",
    "SequenceStatus",
    "ScheduledBatch",
    "SystemMonitor",
    "NodeRegistration",
    "ResourceManager",
    "CircuitBreakerConfig",
]


@pytest.mark.parametrize("name", TORCH_FREE_TOP_LEVEL)
def test_from_distllm_lazy_name_does_not_load_torch(name):
    r = _run_import(f"from distllm import {name}")
    assert r["ok"], r["error"]
    assert r["torch"] is False, f"`from distllm import {name}` pulled torch into sys.modules"


@pytest.mark.parametrize("name", TORCH_FREE_CORE)
def test_from_distllm_core_lazy_name_does_not_load_torch(name):
    r = _run_import(f"from distllm.core import {name}")
    assert r["ok"], r["error"]
    assert r["torch"] is False, f"`from distllm.core import {name}` pulled torch into sys.modules"


# ── Lazy map completeness (the fixed gap) ───────────────────────────────────


def test_core_lazy_map_exports_differential_privacy_symbols():
    """The DP classes were registered only as symbols-less modules before.

    ``distllm.core.__init__`` registered ``dp_inference`` but never the
    ``differential_privacy`` module, so ``from distllm.core import
    DifferentialPrivacy`` raised AttributeError.
    """
    code = (
        "import distllm.core as core\n"
        "expected = (\n"
        "    ('DifferentialPrivacy', 'DifferentialPrivacy'),\n"
        "    ('DifferentialPrivacyConfig', 'DifferentialPrivacyConfig'),\n"
        "    ('InputAnonymizer', 'InputAnonymizer'),\n"
        ")\n"
        "for public, attr in expected:\n"
        "    assert public in core.__all__, public\n"
        "    assert public in dir(core), public\n"
        "    assert core._LAZY_IMPORTS[public] == ('distllm.core.differential_privacy', attr), public\n"
        "from distllm.core import DifferentialPrivacy, DifferentialPrivacyConfig, InputAnonymizer\n"
        "import distllm.core.differential_privacy as dpmod\n"
        "assert DifferentialPrivacy is dpmod.DifferentialPrivacy\n"
        "assert DifferentialPrivacyConfig is dpmod.DifferentialPrivacyConfig\n"
        "assert InputAnonymizer is dpmod.InputAnonymizer\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_core_lazy_map_covers_registered_modules_public_exports():
    """Every ``__all__`` symbol of the fixed target modules is in the map."""
    code = (
        "import importlib, distllm.core as core\n"
        "modules = [\n"
        "    'distllm.core.kv_cache',\n"
        "    'distllm.core.evaluation_harness',\n"
        "    'distllm.core.prompt_library',\n"
        "    'distllm.core.dp_inference',\n"
        "]\n"
        "for m in modules:\n"
        "    mod = importlib.import_module(m)\n"
        "    for sym in mod.__all__:\n"
        "        if sym.startswith('_'):\n"
        "            continue\n"
        "        entry = core._LAZY_IMPORTS.get(sym)\n"
        "        assert entry is not None, f'{m}.{sym} missing from core._LAZY_IMPORTS'\n"
        "        assert entry == (m, sym), (m, sym, entry)\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_core_dunder_all_and_dir_match_lazy_map():
    code = (
        "import distllm.core as core\n"
        "assert core.__all__ == list(core._LAZY_IMPORTS.keys())\n"
        "assert set(dir(core)) == set(core.__all__)\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


# ── RSS secondary signal (skipped when psutil is unavailable) ───────────────


@pytest.mark.parametrize("code", ["import distllm", "import distllm.core"])
def test_package_import_is_lightweight(code):
    r = _run_import(code)
    assert r["ok"], r["error"]
    if r["rss_delta_mb"] is None:
        pytest.skip("psutil unavailable in probe interpreter — RSS check skipped")
    # torch alone costs ~350-500 MB; the torch-free package import is 5-20 MB.
    assert r["rss_delta_mb"] < 150, (
        f"`{code}` grew RSS by {r['rss_delta_mb']} MB — did it start importing torch?"
    )


# ── Previously-leaking direct submodule imports (fixed by deferred torch) ───


def test_direct_differential_privacy_submodule_does_not_load_torch():
    """differential_privacy.py used to call optional_import('torch') at module
    scope; torch is now resolved inside the tensor methods only."""
    r = _run_import("import distllm.core.differential_privacy")
    assert r["ok"], r["error"]
    assert r["torch"] is False


def test_distllm_security_tee_submodule_does_not_load_torch():
    """security/__init__ used to eagerly import .watermark (whose module body
    imported torch), so importing any security submodule paid the tax. The
    package init is now a PEP 562 lazy map and watermark resolves torch lazily."""
    r = _run_import("import distllm.security.tee")
    assert r["ok"], r["error"]
    assert r["torch"] is False


def test_lazy_attribute_kvcache_does_not_load_torch():
    """kv_cache.py module scope used to `try: import torch`; it now resolves
    torch inside the tensor-touching methods."""
    r = _run_import("from distllm import KVCache")
    assert r["ok"], r["error"]
    assert r["torch"] is False


def test_import_distllm_security_package_does_not_load_torch():
    r = _run_import("import distllm.security")
    assert r["ok"], r["error"]
    assert r["torch"] is False


def test_distllm_security_lazy_map_resolves_all_public_names_torch_free():
    """Every name previously importable from ``distllm.security`` must still
    resolve (PEP 562 lazy map) and none of them may pull torch themselves."""
    code = (
        "import sys\n"
        "import distllm.security as sec\n"
        "names = list(sec.__all__)\n"
        "assert 'ModelWatermark' in names and 'E2EEncryption' in names\n"
        "assert set(dir(sec)) == set(names)\n"
        "for n in names:\n"
        "    v = getattr(sec, n)\n"
        "    assert v is not None, n\n"
        "assert 'torch' not in sys.modules, 'resolving __all__ pulled torch'\n"
        "from distllm.security import ModelWatermark, WatermarkConfig, run_cli\n"
        "from distllm.security import E2EEncryption, SessionKeys, hf_revision\n"
        "assert 'torch' not in sys.modules\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]
    assert r["torch"] is False


def test_distllm_security_submodule_from_imports_still_work():
    """Attribute-type from-imports of submodules must keep working now that
    the package init no longer binds the submodules eagerly."""
    code = (
        "from distllm.security import quantum_safe_tls as qst\n"
        "from distllm.security import edge_attestation\n"
        "assert qst.__name__ == 'distllm.security.quantum_safe_tls'\n"
        "assert edge_attestation.__name__ == 'distllm.security.edge_attestation'\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_deferred_torch_still_raises_helpful_error_when_absent():
    """Torch remains optional: with torch absent, the tensor paths must raise
    the install-hint error rather than AttributeError."""
    code = (
        "import sys\n"
        "sys.modules['torch'] = None  # torch-free-install semantics\n"
        "import distllm.core.differential_privacy as dp\n"
        "import distllm.core.kv_cache as kvc\n"
        "import distllm.security.watermark as wm\n"
        "for mod, attr in ((dp, '_torch'), (kvc, '_get_torch'), (wm, '_get_torch')):\n"
        "    t = getattr(mod, attr)()\n"
        "    try:\n"
        "        t.zeros(1)\n"
        "    except RuntimeError as e:\n"
        "        assert 'self-hosted' in str(e), e\n"
        "    else:\n"
        "        raise AssertionError('torch access did not raise')\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


# ── distllm.api package init is a PEP 562 lazy map (PERF-2) ─────────────────


def test_import_distllm_api_does_not_load_torch_or_transformers():
    """distllm/api/__init__.py used to import middleware + server eagerly,
    executing the whole server stack (coordinator -> torch + transformers,
    ~650 MB RSS).  The package init is now a lazy map, so a bare
    `import distllm.api` must stay torch/transformers-free."""
    r = _run_import("import distllm.api")
    assert r["ok"], r["error"]
    assert r["torch"] is False, "import distllm.api pulled torch into sys.modules"
    assert r["transformers"] is False, (
        "import distllm.api pulled transformers into sys.modules"
    )


def test_import_distllm_api_loads_no_submodules_eagerly():
    code = (
        "import sys, distllm.api\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('distllm.api.'))\n"
        "assert not loaded, loaded\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_distllm_api_lazy_map_matches_original_public_api():
    code = (
        "import distllm.api as api\n"
        "expected = {'app', 'create_coordinator', 'main', 'AuthMiddleware'}\n"
        "assert set(api.__all__) == expected, api.__all__\n"
        "assert set(dir(api)) == expected, dir(api)\n"
        "assert set(api._LAZY_IMPORTS) == expected\n"
        "for name, (mod, attr) in api._LAZY_IMPORTS.items():\n"
        "    assert name == attr, (name, attr)\n"
        "    assert mod in ('distllm.api.middleware', 'distllm.api.server'), mod\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_from_distllm_api_auth_middleware_is_torch_free():
    """AuthMiddleware lives in api.middleware (no torch); resolving it through
    the package lazy map must not drag in the server stack."""
    r = _run_import("from distllm.api import AuthMiddleware")
    assert r["ok"], r["error"]
    assert r["torch"] is False
    assert r["transformers"] is False


def test_distllm_api_middleware_import_is_torch_free():
    r = _run_import("import distllm.api.middleware")
    assert r["ok"], r["error"]
    assert r["torch"] is False
    assert r["transformers"] is False


def test_distllm_api_submodule_from_imports_still_work():
    """Attribute-style `from distllm.api import <submodule>` imports must keep
    working with the lazy package init (PEP 562 falls through to submodules)."""
    code = (
        "from distllm.api import ip_utils as _ipu\n"
        "from distllm.api import errors as _errors\n"
        "assert _ipu.__name__ == 'distllm.api.ip_utils'\n"
        "assert _errors.__name__ == 'distllm.api.errors'\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_distllm_api_submodules_import_directly_after_lazy_init():
    """A lazy package init must not break direct submodule imports (the eager
    init used to hide the routes/health.py -> server.py circular import)."""
    for mod in (
        "distllm.api.routes",
        "distllm.api.routes.health",
        "distllm.api.routes.chat",
        "distllm.api.routes.completion",
        "distllm.api.middleware",
        "distllm.api.server",
    ):
        r = _run_import(f"import {mod}")
        assert r["ok"], f"import {mod} failed: {r['error']}"


# ── Deferred torch in modules behind lazy package facades (PERF-2) ──────────


@pytest.mark.parametrize(
    "code",
    [
        "import distllm.core.structured_output",
        "from distllm import JSONSchemaConstraint",
        "import distllm.core.token_generator",
        "from distllm.core import TokenGenerator",
        "import distllm.models.adapter",
        "from distllm import AdapterManager",
        "import distllm.core.protocols",
        "from distllm.core import INodeClient",
    ],
)
def test_deferred_torch_modules_are_torch_free(code):
    """structured_output / token_generator / adapter / protocols used to
    import torch (or call optional_import('torch'), which imports the real
    module when installed) at module scope; torch is now resolved on first
    use only."""
    r = _run_import(code)
    assert r["ok"], r["error"]
    assert r["torch"] is False, f"`{code}` pulled torch into sys.modules"
    assert r["transformers"] is False


def test_deferred_torch_still_resolves_at_call_time():
    """Deferral must not break the tensor paths: exercise the runtime lookups."""
    code = (
        "import torch\n"
        "from distllm.core.structured_output import JSONSchemaConstraint\n"
        "from distllm.core.token_generator import TokenGenerator\n"
        "from distllm.models.adapter import AdapterManager\n"
        "from distllm.core import protocols\n"
        "assert protocols.torch is torch\n"
        "logits = torch.zeros(1, 8)\n"
        "tg = TokenGenerator()\n"
        "tokens, _ = tg.sample(logits, temperature=0.0)\n"
        "assert tokens.shape == (1,)\n"
        "assert hasattr(AdapterManager, 'quantize_adapter')\n"
        "import torch as _t\n"
        "assert _t is torch\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]





# ── Partitioner cluster (partitioner / partition_planner / fsdp) ────────────


@pytest.mark.parametrize(
    "code",
    [
        "import distllm.models.partitioner",
        "from distllm import ModelPartitioner",
        "from distllm.models import partition_model_across_nodes",
        "import distllm.models.partition_planner",
        "import distllm.dist.fsdp",
        "from distllm.dist import FSDPShard",
    ],
)
def test_partitioner_cluster_modules_are_torch_free(code):
    """partitioner.py / partition_planner.py / fsdp.py used to import torch and
    transformers (or call optional_import('torch')) at module scope; all three
    now resolve them on first use only."""
    r = _run_import(code)
    assert r["ok"], r["error"]
    assert r["torch"] is False, f"`{code}` pulled torch into sys.modules"
    assert r["transformers"] is False, f"`{code}` pulled transformers into sys.modules"


def test_partitioner_cluster_resolves_at_call_time():
    """Deferral must not break the ML paths: exercise the runtime lookups."""
    code = (
        "import torch\n"
        "from distllm.models import partitioner as p\n"
        "assert p.torch is torch and p.nn is torch.nn\n"
        "from distllm.models import partition_planner as pp\n"
        "assert pp._get_auto_config() is not None\n"
        "from distllm.dist import fsdp\n"
        "t, dist, nn = fsdp._get_torch()\n"
        "assert t is torch and nn is torch.nn\n"
        "assert hasattr(dist, 'all_reduce')\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


# ── Coordinator import closure (PERF-2: ~600 MB -> torch-free) ──────────────


@pytest.mark.parametrize(
    "code",
    [
        "import distllm.core.coordinator",
        "from distllm import Coordinator",
        "import distllm.core.inference_engine",
        "from distllm.core.inference_engine import InferenceEngine",
        "import distllm.core.coordinator_subsystem",
        "import distllm.core.cache_manager",
        "import distllm.core.cluster_manager",
        "import distllm.core.debug",
        "import distllm.core.memory_defragmenter",
        "import distllm.core.request_replay",
        "import distllm.core.spec_verify",
        "import distllm.core.strategies",
        "import distllm.core.strategies.distributed",
        "import distllm.core.strategies.distributed_spec",
        "import distllm.core.strategies.local",
        "import distllm.core.strategies.prompt_lookup",
        "import distllm.core.strategies.speculative",
        "import distllm.dist.pipeline.orchestrator",
        "import distllm.dist.recovery",
    ],
)
def test_coordinator_closure_modules_are_torch_free(code):
    """The coordinator import closure used to pull torch (and via
    cluster_manager / coordinator, transformers) at module scope — ~600 MB
    RSS. Every module in the closure now resolves the ML stack on first use."""
    r = _run_import(code)
    assert r["ok"], r["error"]
    assert r["torch"] is False, f"`{code}` pulled torch into sys.modules"
    assert r["transformers"] is False, f"`{code}` pulled transformers into sys.modules"


def test_coordinator_closure_resolves_at_call_time():
    """Deferral must not break the runtime paths, including the module-level
    attribute access tests and callers rely on (coordinator.AutoTokenizer,
    _TORCH_AVAILABLE, torch proxies)."""
    code = (
        "import torch\n"
        "from distllm.core import coordinator as co\n"
        "assert co.torch is torch\n"
        "assert co.AutoTokenizer is not None\n"
        "from distllm.core import inference_engine as ie\n"
        "assert ie.torch is torch and ie.AutoTokenizer is not None\n"
        "from distllm.core import coordinator_subsystem as cs\n"
        "assert cs._get_torch() is torch and cs._get_auto_tokenizer() is not None\n"
        "from distllm.core import cache_manager as cm\n"
        "assert cm._get_torch() is torch\n"
        "from distllm.core import cluster_manager as cl\n"
        "assert cl._get_auto_tokenizer() is not None\n"
        "from distllm.core import debug as db\n"
        "assert db._get_torch() is torch\n"
        "from distllm.core import memory_defragmenter as md\n"
        "assert md._get_torch() is torch\n"
        "from distllm.core import request_replay as rr\n"
        "assert rr._get_torch() is torch\n"
        "from distllm.core import spec_verify as sv\n"
        "assert sv._get_torch() is torch and sv._get_functional() is torch.nn.functional\n"
        "assert sv.prefix_len(torch.zeros(1, 5)) == 4\n"
        "from distllm.dist import recovery as rec\n"
        "assert rec._TORCH_AVAILABLE is True\n"
        "assert rec._tensor_size_bytes({'a': [torch.randn(3)]}) == 12\n"
        "from distllm.dist.pipeline import orchestrator as orch\n"
        "assert orch._TORCH_AVAILABLE is True and orch.torch is torch\n"
        "from distllm.core.strategies import distributed as sd, local as sl, speculative as ss\n"
        "assert sd._get_torch() is torch and sl._get_torch() is torch and ss._get_torch() is torch\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_coordinator_starts_torch_free_and_raises_install_hint_when_torch_absent():
    """With torch/transformers absent (torch-free install semantics), the
    coordinator and its closure must still import, and tensor paths must
    raise the install hint rather than AttributeError."""
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['transformers'] = None\n"
        "from distllm.core.coordinator import Coordinator\n"
        "c = Coordinator(model_name='test-model')\n"
        "from distllm.dist import recovery as rec\n"
        "assert rec._TORCH_AVAILABLE is False\n"
        "try:\n"
        "    rec._require_torch()\n"
        "except ImportError as e:\n"
        "    assert 'self-hosted' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('_require_torch did not raise')\n"
        "from distllm.core import spec_verify as sv\n"
        "try:\n"
        "    sv._get_torch().zeros(1)\n"
        "except RuntimeError as e:\n"
        "    assert 'self-hosted' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('torch access did not raise')\n"
        "from distllm.core import debug as db\n"
        "try:\n"
        "    db._parse_forward_request(type('R', (), {'input_ids': [1, 2]})(), 'cpu')\n"
        "except RuntimeError as e:\n"
        "    assert 'self-hosted' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('torch debug path did not raise')\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


# ── API server stack (PERF-2: `from distllm.api import app` torch-free) ─────


def test_from_distllm_api_app_is_torch_free():
    """`from distllm.api import app` used to execute the whole server stack
    (routes -> chat -> streaming, embeddings, dashboard) and pay ~650 MB of
    torch.  After the lazy api package init + deferred torch in streaming /
    embeddings / dashboard.verification_history, building the app is
    torch-free."""
    r = _run_import("from distllm.api import app\nassert app is not None\n")
    assert r["ok"], r["error"]
    assert r["torch"] is False, "`from distllm.api import app` pulled torch into sys.modules"
    assert r["transformers"] is False


@pytest.mark.parametrize(
    "code",
    [
        "import distllm.api.streaming",
        "import distllm.api.routes.embeddings",
        "import distllm.dashboard.verification_history",
    ],
)
def test_api_stack_modules_are_torch_free(code):
    """api/streaming.py, api/routes/embeddings.py and
    dashboard/verification_history.py called `import torch` /
    optional_import('torch') at module scope on the API startup path; they
    now resolve torch on first use only."""
    r = _run_import(code)
    assert r["ok"], r["error"]
    assert r["torch"] is False, f"`{code}` pulled torch into sys.modules"
    assert r["transformers"] is False


def test_api_stack_torch_resolution_at_call_time():
    """Deferral must not break the runtime lookups for the API stack."""
    code = (
        "import torch\n"
        "from distllm.api import streaming\n"
        "assert streaming.torch is torch\n"
        "from distllm.api.routes import embeddings as emb\n"
        "assert emb.torch is torch\n"
        "from distllm.dashboard import verification_history as vh\n"
        "assert vh.torch is torch and vh.F is torch.nn.functional\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]


def test_api_stack_torch_absent_raises_install_hint():
    """With torch absent, the API stack still imports and the tensor paths
    raise the install-hint error."""
    code = (
        "import sys\n"
        "sys.modules['torch'] = None\n"
        "sys.modules['transformers'] = None\n"
        "from distllm.api import streaming\n"
        "from distllm.api.routes import embeddings as emb\n"
        "from distllm.dashboard import verification_history as vh\n"
        "try:\n"
        "    streaming._get_torch().no_grad()\n"
        "except RuntimeError as e:\n"
        "    assert 'self-hosted' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('streaming torch access did not raise')\n"
        "try:\n"
        "    vh._get_functional().cosine_similarity\n"
        "except RuntimeError as e:\n"
        "    assert 'self-hosted' in str(e), e\n"
        "else:\n"
        "    raise AssertionError('verification_history torch access did not raise')\n"
    )
    r = _run_import(code)
    assert r["ok"], r["error"]
