"""BackendAdapter conformance suite (comprehensive-analysis §5 NEW-4).

One parametrized contract suite over every built-in backend registered in
``distllm.backends``.  It asserts the contract documented in
``backends/protocol.py`` without GPU or network access:

1. Discovery — each built-in name is registered, ``get_backend()`` and
   ``list_backends()`` agree, and ``import distllm.backends`` does not
   eagerly import the optional engine SDKs.
2. Capability surface — the protocol's classmethods/instance methods exist,
   metadata classmethods return the documented types, and the safe defaults
   (``get_tokenizer`` / ``health_check`` / ``current_load`` / ``shutdown``)
   behave on an unloaded instance.
3. Error behaviour — calling ``forward()`` before ``load_model()``, calling
   ``load_model()`` with an absent SDK, or calling ``load_model()`` against
   an unreachable HTTP endpoint raises the documented error (``ModelLoadError``
   / ``RuntimeError`` / ``NotImplementedError``), never a bare
   ``AttributeError`` from a half-initialised object.
4. Signatures — ``generate()`` (and ``generate_stream()`` when the adapter
   exposes one) are inspected with ``inspect.signature().bind`` against the
   call shape documented on ``BackendAdapter``.

Environment rule: checks that genuinely need an optional SDK that is not
installed on this host are SKIPPED with a clear reason (the
``backends._OPTIONAL_ENGINE_SDKS`` table is the source of truth).  Static
checks (discovery, capability surface, signature inspection) always run,
because none of them require the SDK to be importable.

Known contract gaps discovered while building this suite stay visible as
``pytest.xfail`` calls (same convention as ``tests/core/test_vllm_backend.py``:
a gap is reported without turning the suite red).  Each xfail message names
the offending file:line so the gap can be closed in the adapter.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import socket
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest

import distllm.backends as backends_pkg
from distllm.backends.config import BackendConfig
from distllm.backends.protocol import BackendAdapter, BackendState
from distllm.backends.registry import BackendRegistry, get_backend
from distllm.errors import ModelLoadError

# ── Static backend catalog ──────────────────────────────────────────────

ROOT = Path(__file__).resolve().parents[2]

# (module, class, registration name) triples shipped by distllm itself.
BACKEND_MODULES = list(backends_pkg._BACKEND_MODULES)
ALL_BACKENDS = [reg_name for _mod, _cls, reg_name in BACKEND_MODULES]
CLASS_FOR_BACKEND = {reg_name: cls_name for _mod, cls_name, reg_name in BACKEND_MODULES}

# Adapters that talk to a remote endpoint ("unreachable endpoint" is a
# meaningful check for these only).
NETWORK_BACKENDS = [n for n in ALL_BACKENDS if n in {"nim", "triton", "ollama", "tgi"}]

# Modules each adapter needs at import/construct/call time BEYOND the entries
# in ``backends._OPTIONAL_ENGINE_SDKS``.  Several of these are conformance
# gaps in that table (pytorch has no entry; triton maps only tritonclient
# while importing numpy at module scope; ollama/tgi map to '' while importing
# httpx at module scope).  The skip logic uses the union, so a missing
# environment dependency can never fail a test.
_EXTRA_REQUIRED_MODULES = {
    "pytorch": ("torch", "transformers"),
    "triton": ("numpy", "torch"),
    "onnx": ("torch",),
    "nim": ("httpx",),
    "ollama": ("httpx",),
    "tgi": ("httpx",),
}

# Sentinels — never resolved on the network (tests disable DNS).
_UNREACHABLE_URL = "http://distllm-conformance.invalid:9"


def _required_modules(name: str) -> tuple[str, ...]:
    """Modules whose absence makes the adapter unusable on this host."""
    sdk = backends_pkg._OPTIONAL_ENGINE_SDKS.get(name, "")
    mods: list[str] = [sdk] if sdk else []
    mods.extend(_EXTRA_REQUIRED_MODULES.get(name, ()))
    return tuple(dict.fromkeys(mods))


def _missing_modules(name: str) -> list[str]:
    missing: list[str] = []
    for mod in _required_modules(name):
        try:
            if importlib.util.find_spec(mod) is None:
                missing.append(mod)
        except (ImportError, ValueError):
            missing.append(mod)
    return missing


def _ensure_builtins_registered() -> None:
    """Repopulate the shared registry if another test module reset it.

    ``BackendRegistry`` is a process-wide singleton and several backend test
    modules call ``BackendRegistry.reset()`` in teardown, leaving it empty for
    whichever file runs next.  ``_register_builtins`` is idempotent for
    already-registered names (duplicate KeyErrors are swallowed), so calling
    it only when something is missing is cheap and safe.
    """
    if not all(get_backend(n) is not None for n in ALL_BACKENDS):
        backends_pkg._register_builtins()


@pytest.fixture(autouse=True)
def _canonical_builtin_registry():
    _ensure_builtins_registered()
    yield


# ── Fixtures ────────────────────────────────────────────────────────────


@pytest.fixture(params=ALL_BACKENDS)
def backend(request):
    """``(registration_name, adapter_class)`` for one built-in backend.

    Always runs where the class registered: a missing optional SDK must not
    hide discovery/capability/signature checks (none of them import the SDK).
    On hosts where the SDK absence prevented registration altogether (e.g. the
    torch/transformers stack for ``pytorch``), SKIP with the environment
    reason — never fail for the environment.
    """
    name = request.param
    cls = get_backend(name)
    if cls is None:
        missing = _missing_modules(name)
        if missing:
            pytest.skip(
                f"{name}: optional SDK(s) {', '.join(missing)} not installed on "
                "this host, so the backend is not registered — environment skip"
            )
        pytest.fail(
            f"builtin backend {name!r} is not registered (registry: "
            f"{BackendRegistry.list()}); expected {CLASS_FOR_BACKEND[name]}"
        )
    return name, cls


@pytest.fixture(params=NETWORK_BACKENDS)
def network_backend(request):
    """A remote-HTTP adapter whose SDK is importable on this host."""
    name = request.param
    missing = _missing_modules(name)
    if missing:
        pytest.skip(
            f"{name}: cannot exercise the HTTP adapter because "
            f"{', '.join(missing)} not installed on this host"
        )
    cls = get_backend(name)
    if cls is None:
        pytest.fail(f"builtin backend {name!r} is not registered")
    return name, cls


def _instance(name: str, cls, *, unreachable: bool = False):
    """Construct a fresh (unloaded) adapter with inert, local-only args."""
    if name == "ollama":
        from distllm.backends.ollama_backend import OllamaBackendConfig

        url = _UNREACHABLE_URL if unreachable else "http://localhost:11434"
        return cls(OllamaBackendConfig(base_url=url, timeout_s=0.25))
    if name == "tgi":
        from distllm.backends.tgi_backend import TGIBackendConfig

        url = _UNREACHABLE_URL if unreachable else "http://localhost:8080"
        return cls(TGIBackendConfig(base_url=url, timeout_s=0.25))
    if name == "nim":
        url = (_UNREACHABLE_URL + "/v1") if unreachable else "http://localhost:8000/v1"
        return cls(model_name="org/model", api_url=url, timeout=0.25, max_retries=1)
    if name == "triton":
        url = "distllm-conformance.invalid:8000" if unreachable else "localhost:8000"
        return cls(model_name="org/model", triton_url=url, timeout=0.25)
    if name == "pytorch":
        return cls(model_name="org/model", device="cpu")
    if name == "vllm":
        return cls(model_name="org/model")
    if name == "llamacpp":
        return cls(model_path="conformance-model.gguf")
    if name == "exllama":
        return cls(model_name="org/model")
    if name == "onnx":
        return cls(model_name="org/model")
    if name == "tensorrt":
        return cls(model_name="org/model")
    if name == "mlx":
        return cls(model_name="org/model")
    if name == "webgpu":
        return cls(model_name="org/model")
    raise AssertionError(f"no conformance constructor recipe for backend {name!r}")


def _invoke_load_model(name: str, inst):
    """Call ``load_model()`` in the documented no-arg form where possible.

    Falls back to passing a model name for adapters whose signature currently
    requires one — that signature gap is reported separately by
    ``test_load_model_signature_accepts_no_arguments``.
    """
    sig = inspect.signature(type(inst).load_model)
    params = list(sig.parameters.values())[1:]
    required_pos = [
        p for p in params
        if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
    ]
    required_kw = [
        p for p in params
        if p.default is p.empty and p.kind is p.KEYWORD_ONLY
    ]
    args = ["org/model"] * len(required_pos)
    kwargs = {p.name: "org/model" for p in required_kw}
    return inst.load_model(*args, **kwargs)


@pytest.fixture
def no_dns(monkeypatch):
    """Make every DNS lookup fail instantly (offline, deterministic)."""

    def _fail(*_args, **_kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "conformance suite: DNS disabled")

    monkeypatch.setattr(socket, "getaddrinfo", _fail)
    return _fail


# ── 1. Discovery ────────────────────────────────────────────────────────


def test_registry_discovery(backend):
    """Built-in is discoverable through the registry with coherent metadata."""
    name, cls = backend
    plugins = {p.name: p for p in backends_pkg.list_backends()}

    assert get_backend(name) is cls
    assert name in plugins, f"{name!r} missing from list_backends()"
    plugin = plugins[name]
    assert plugin.name == name
    assert plugin.adapter_class is cls
    assert isinstance(plugin.description, str) and plugin.description.strip()
    assert isinstance(plugin.version, str) and plugin.version.strip()

    assert issubclass(cls, BackendAdapter)
    assert not inspect.isabstract(cls), f"{cls.__name__} is left abstract"
    assert cls.__module__.startswith("distllm.backends.")
    assert cls.__name__ == CLASS_FOR_BACKEND[name]


def test_all_builtin_backends_discoverable():
    """Every built-in shipped by distllm is in ``list_backends()``."""
    registered = {p.name for p in backends_pkg.list_backends()}
    missing = [n for n in ALL_BACKENDS if n not in registered]
    if missing:
        missing_here = {n: _missing_modules(n) for n in missing}
        env_missing = {n: mods for n, mods in missing_here.items() if mods}
        if env_missing:
            pytest.skip(
                "optional SDK absent on this host for: "
                + ", ".join(f"{n} ({','.join(m)})" for n, m in sorted(env_missing.items()))
            )
        pytest.fail(f"built-in(s) {missing} failed to register unexpectedly")


# ── 2. Capability / config surface ──────────────────────────────────────


def test_capability_surface(backend):
    """Every method/classmethod named by the protocol exists and is callable."""
    name, cls = backend
    instance_methods = (
        "load_model",
        "forward",
        "shutdown",
        "generate",
        "get_tokenizer",
        "health_check",
        "current_load",
    )
    class_methods = (
        "display_name",
        "is_available",
        "priority_for",
        "supports_forward",
        "probe_health",
        "description",
        "version",
    )
    for meth in instance_methods:
        attr = getattr(cls, meth, None)
        assert callable(attr), f"{cls.__name__}.{meth} missing or not callable"
    for meth in class_methods:
        attr = getattr(cls, meth, None)
        assert callable(attr), f"{cls.__name__}.{meth} missing or not callable"


def test_metadata_classmethods(backend):
    """Metadata classmethods return the documented types and ranges."""
    name, cls = backend

    display = cls.display_name()
    assert isinstance(display, str) and display.strip()

    version = cls.version()
    assert isinstance(version, str) and version.strip()

    desc = cls.description()
    assert isinstance(desc, str)

    assert isinstance(cls.supports_forward(), bool)
    assert isinstance(cls.is_available(), bool)
    assert isinstance(cls.probe_health(), bool)

    for device in ("cuda", "rocm", "cpu", "mps", "xpu", "webgpu"):
        priority = cls.priority_for(device)
        assert isinstance(priority, int) and not isinstance(priority, bool)
        assert priority >= 0, (
            f"{cls.__name__}.priority_for({device!r}) returned {priority}; "
            "protocol says 0 = unsupported, never negative"
        )


def test_unloaded_instance_safe_defaults(backend):
    """An unloaded adapter tolerates the optional/safe protocol calls.

    Construction itself needs no SDK on any of the 12 adapters (all heavy
    imports are lazy or guarded), so this runs for every backend.
    """
    name, cls = backend
    inst = _instance(name, cls)

    # get_tokenizer may return None before load; must not raise.
    inst.get_tokenizer()
    # Unloaded health: either False (server-backed) or the documented default
    # True — the contract is only that it is a bool and does not raise.
    assert isinstance(inst.health_check(), bool)

    load = inst.current_load()
    assert isinstance(load, (int, float)) and 0.0 <= float(load) <= 1.0

    # shutdown on an unloaded adapter must be safe and idempotent.
    inst.shutdown()
    inst.shutdown()


def test_load_model_signature_accepts_no_arguments(backend):
    """Protocol: ``load_model(self) -> None`` takes no required arguments."""
    name, cls = backend
    try:
        inspect.signature(cls.load_model).bind(None)
    except TypeError as exc:
        pytest.xfail(
            f"contract gap: {cls.__name__}.load_model cannot be called as "
            f"load_model() ({exc}); protocol.py:98-103 documents a zero-arg "
            f"abstract method (current: {inspect.signature(cls.load_model)})"
        )


def test_backend_config_constructor_kwargs(backend):
    """``BackendConfig.to_backend_kwargs(name)`` should construct the adapter.

    ``BackendConfig`` is documented as the unified configuration that
    "standardises the constructor kwargs passed to BackendAdapter subclasses"
    (backends/config.py:1-6), yet several adapters reject the common kwargs
    it emits.
    """
    name, cls = backend
    kwargs = BackendConfig(
        model_name="org/model",
        layer_start=0,
        layer_end=1,
        total_layers=2,
    ).to_backend_kwargs(name)
    try:
        cls(**kwargs)
    except (TypeError, ValueError) as exc:
        pytest.xfail(
            f"contract gap: BackendConfig.to_backend_kwargs({name!r}) emits "
            f"common kwargs {cls.__name__}.__init__ does not accept: "
            f"{type(exc).__name__}: {exc}"
        )


def test_is_available_reflects_runtime_dependencies(backend):
    """``is_available()`` must be True when the adapter's runtime deps exist."""
    name, cls = backend
    missing = _missing_modules(name)
    if missing:
        pytest.skip(
            f"{name}: optional SDK(s) {', '.join(missing)} not installed on "
            "this host; is_available() is expected False and is not asserted"
        )
    if not cls.is_available():
        pytest.xfail(
            f"contract gap: {cls.__name__}.is_available() is False even though "
            f"its runtime module(s) {_required_modules(name)} are installed — "
            "availability checks a dependency the adapter does not use "
            "(tgi_backend.py:55-70 tests 'text_generation' while the adapter "
            "actually imports httpx at :17)"
            if name == "tgi"
            else f"contract gap: {cls.__name__}.is_available() is False although "
            f"{_required_modules(name)} are importable"
        )


def test_lifecycle_state_attribute_documented_by_protocol():
    """Protocol's ``BackendState`` docstring says adapters start UNINITIALIZED.

    protocol.py:22-35: "Adapters start UNINITIALIZED, move to LOADING while
    load_model() runs, then READY ... and SHUTDOWN once shutdown() has run."
    Only vllm and llamacpp actually expose ``.state``.
    """
    lacking: list[str] = []
    wrong: list[tuple[str, object]] = []
    for name in ALL_BACKENDS:
        if _missing_modules(name):
            continue
        cls = get_backend(name)
        if cls is None:
            continue
        inst = _instance(name, cls)
        if not hasattr(inst, "state"):
            lacking.append(name)
        elif getattr(inst, "state") is not BackendState.UNINITIALIZED:
            wrong.append((name, getattr(inst, "state")))
    if lacking or wrong:
        pytest.xfail(
            "contract gap: BackendState (protocol.py:22-35) documents adapters "
            f"start UNINITIALIZED, but no `.state` attribute on {lacking} "
            f"(only vllm_backend.py:103 / llamacpp_backend.py:73 set it); "
            f"wrong initial state: {wrong}"
        )


# ── 3. Error behaviour ──────────────────────────────────────────────────


def test_forward_before_load_raises_documented_error(backend):
    """``forward()`` on an unloaded adapter must raise a documented error.

    Protocol: "``load_model()`` ... Must be called once before any call to
    ``forward()``" (protocol.py:99-103).  Accepted documented failures:
    ``ModelLoadError`` / ``RuntimeError`` (not loaded) and, for generate-only
    adapters, ``NotImplementedError``.  A bare ``AttributeError`` (missing
    attribute from a half-initialised object) is a contract gap.
    """
    name, cls = backend
    inst = _instance(name, cls)
    supports = cls.supports_forward()
    assert isinstance(supports, bool)

    if not supports:
        with pytest.raises(NotImplementedError):
            inst.forward(input_ids=object())
        return

    try:
        inst.forward(input_ids=object())
    except AttributeError as exc:
        pytest.xfail(
            f"contract gap: {cls.__name__}.forward() before load_model() raised "
            f"AttributeError ({exc}) — half-initialised state; must raise a "
            "documented error such as ModelLoadError"
        )
    except NotImplementedError as exc:
        if name == "nim":
            reason = (
                f"contract gap: {cls.__name__}.supports_forward() is True but "
                f"forward() raises NotImplementedError ({str(exc)[:120]}) — "
                "nim_backend.py:159 inherits BackendAdapter (not GenerateOnly) "
                "while forward() refuses without local_model (:390,:410)"
            )
        else:
            reason = (
                f"contract gap: {cls.__name__}.supports_forward() is True but "
                f"forward() raises NotImplementedError: {exc}"
            )
        pytest.xfail(reason)
    except (ModelLoadError, RuntimeError):
        return
    except Exception as exc:  # noqa: BLE001 - asserting on unexpected type
        pytest.fail(
            f"{cls.__name__}.forward() before load_model() raised undocumented "
            f"{type(exc).__name__}: {exc}"
        )
    else:
        pytest.fail(f"{cls.__name__}.forward() on an unloaded adapter returned without error")


def test_load_model_with_absent_sdk_raises_model_load_error(backend):
    """With its engine SDK absent, ``load_model()`` must raise ModelLoadError.

    That is the documented error contract (all adapters wrap failed loads in
    ``distllm.errors.ModelLoadError``), not a bare ``ModuleNotFoundError``.
    This check only runs for backends whose SDK really is absent on this
    host; the other backends are SKIPPED (environment).
    """
    name, cls = backend
    sdk = backends_pkg._OPTIONAL_ENGINE_SDKS.get(name, "")
    if not sdk or importlib.util.find_spec(sdk) is not None:
        pytest.skip(
            f"{name}: engine SDK {sdk!r} is installed (or the adapter is "
            "HTTP-only); absent-SDK behaviour is not applicable here"
        )
    inst = _instance(name, cls)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # EXPERIMENTAL banners from load_model
            _invoke_load_model(name, inst)
    except ModelLoadError:
        return
    except ImportError as exc:
        # Includes bare ModuleNotFoundError from a top-of-function import that
        # bypasses the adapter's try/except ModelLoadError wrapper.
        pytest.xfail(
            f"contract gap: {cls.__name__}.load_model() with absent SDK "
            f"{sdk!r} raised bare {type(exc).__name__} ({exc}) instead of the "
            "documented distllm.errors.ModelLoadError — e.g. "
            "vllm_backend.py:107 imports vllm before the try/except that "
            "wraps failures (vllm_backend.py:116-124)"
        )
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"{cls.__name__}.load_model() with absent SDK {sdk!r} raised "
            f"{type(exc).__name__}: {exc} — expected ModelLoadError"
        )
    else:
        pytest.xfail(
            f"contract gap: {cls.__name__}.load_model() with absent SDK "
            f"{sdk!r} returned without raising — absent-SDK loads should "
            "raise ModelLoadError (or return False for bool-annotated "
            "HTTP adapters); silent no-op hides the missing dependency"
        )


def test_load_model_unreachable_endpoint(network_backend, no_dns):
    """Unreachable endpoint -> the adapter's documented failure mode.

    HTTP adapters document either a ``False`` return (bool-annotated
    ``load_model``: ollama_backend.py:70-77, tgi_backend.py:86-92) or a
    ``ModelLoadError`` (nim_backend.py:215-270 docstring, triton_backend.py:
    202-256).  Any bare AttributeError/KeyError/TypeError is a contract gap.
    """
    name, cls = network_backend
    # Step 1: constructing with an unreachable endpoint must not raise.
    inst = _instance(name, cls, unreachable=True)

    # Step 2: the call must report the documented error type.
    if name in ("nim", "triton"):
        with pytest.raises(ModelLoadError):
            _invoke_load_model(name, inst)
    else:  # ollama / tgi
        result = _invoke_load_model(name, inst)
        assert result is False, (
            f"{cls.__name__}.load_model() with unreachable endpoint returned "
            f"{result!r}; ollama/tgi document a bool False on failure"
        )


# ── 4. Signatures (generate / generate_stream) ──────────────────────────


def test_generate_signature_matches_protocol(backend):
    """``generate`` must accept the protocol's documented call shape.

    Protocol (protocol.py:144-157):
        generate(self, prompt: str, max_tokens: int = 256,
                 temperature: float = 0.7, **kwargs) -> str
    """
    name, cls = backend
    sig = inspect.signature(cls.generate)
    try:
        sig.bind(None, prompt="hello", max_tokens=8, temperature=0.0)
    except TypeError as exc:
        pytest.xfail(
            f"contract gap: {cls.__name__}.generate {sig} does not accept the "
            f"protocol call shape generate(prompt=..., max_tokens=..., "
            f"temperature=...): {exc} (vllm_backend.py:300-305 and "
            "tensorrt_backend.py:305-309 take (prompts: list[str], "
            "sampling_params) instead)"
        )

    params = sig.parameters
    if "max_tokens" not in params:
        has_var_kw = any(p.kind is p.VAR_KEYWORD for p in params.values())
        pytest.xfail(
            f"contract gap: {cls.__name__}.generate {sig} has no 'max_tokens' "
            "parameter (uses max_new_tokens); protocol callers passing "
            "max_tokens=... are silently "
            + ("swallowed by **kwargs" if has_var_kw else "rejected (TypeError)")
            + " (ollama_backend.py:90, tgi_backend.py:105)"
        )


def test_generate_is_synchronous_returning_text(backend):
    """Protocol documents a synchronous ``-> str`` generate, not a coroutine."""
    name, cls = backend
    if cls.generate is BackendAdapter.generate:
        pytest.skip(
            f"{cls.__name__} inherits BackendAdapter.generate (optional method; "
            "default raises NotImplementedError)"
        )
    if inspect.iscoroutinefunction(cls.generate) or inspect.isasyncgenfunction(cls.generate):
        pytest.xfail(
            f"contract gap: {cls.__name__}.generate is async and returns a dict, "
            "while protocol.py:144-157 documents synchronous `-> str` "
            "(ollama_backend.py:90, tgi_backend.py:105)"
        )


def test_generate_stream_contract_if_present(backend):
    """If a streaming method exists, it must accept the single-prompt shape.

    ``BackendAdapter`` does not define ``generate_stream`` (so its absence is
    SKIP, not failure), but the adapters that expose one conventionally take
    a single ``prompt`` — except vLLM, which takes ``prompts: list[str]``.
    """
    name, cls = backend
    gs = getattr(cls, "generate_stream", None)
    if gs is None:
        pytest.skip(f"{cls.__name__} does not expose optional generate_stream")
    assert inspect.isgeneratorfunction(gs) or inspect.isasyncgenfunction(gs), (
        f"{cls.__name__}.generate_stream is not a (async) generator function"
    )
    sig = inspect.signature(gs)
    try:
        sig.bind(None, prompt="hello", max_tokens=8, temperature=0.0)
    except TypeError as exc:
        pytest.xfail(
            f"contract gap: {cls.__name__}.generate_stream {sig} does not "
            f"accept single-prompt call shape prompt=...: {exc} "
            "(vllm_backend.py:376-380 takes prompts: list[str], unlike "
            "triton_backend.py:737 / nim_backend.py:495 / ollama_backend.py:99 "
            "/ tgi_backend.py:117)"
        )


# ── Cross-cutting registration / laziness checks ────────────────────────


def test_optional_engine_sdk_table_covers_every_builtin_backend():
    """Every built-in registration name has an ``_OPTIONAL_ENGINE_SDKS`` row."""
    missing = [
        n for n in ALL_BACKENDS
        if n not in backends_pkg._OPTIONAL_ENGINE_SDKS
    ]
    if missing:
        pytest.xfail(
            f"contract gap: backends/__init__.py:_OPTIONAL_ENGINE_SDKS has no "
            f"entry for {missing}; a missing SDK for those backends is treated "
            "as a WARNING-level registration bug instead of an expected "
            "optional-SDK absence (backends/__init__.py:131-135, :213-222)"
        )


def test_registry_protection_covers_every_builtin_backend():
    """Built-in names must not be overwritable via register(force=True)."""
    from distllm.backends.registry import _PROTECTED_BACKEND_NAMES

    unprotected = [n for n in ALL_BACKENDS if n not in _PROTECTED_BACKEND_NAMES]
    if unprotected:
        pytest.xfail(
            f"contract gap: registry._BUILTIN_BACKEND_NAMES (registry.py:68-81) "
            f"/ _PROTECTED_BACKEND_NAMES omits built-ins {unprotected} — they "
            "can be overwritten by register(name=..., force=True) or an "
            "allowlisted entry point (registry.py:367-371 only checks the "
            "protected set)"
        )


def test_all_adapters_that_claim_forward_are_not_placeholders():
    """Adapters selected for forward() must actually be able to serve it.

    Static guard against the WebGPU situation: ``is_available()`` is True and
    ``priority_for('webgpu') == 10`` (webgpu_backend.py:243-257), so
    ``select(device_type='webgpu')`` returns ``WebGPUNodeAdapter`` on this
    host, yet ``forward()``/``generate()`` always raise NotImplementedError
    (webgpu_backend.py:202-206, :219-224 "placeholder").
    """
    offenders = []
    for name in ALL_BACKENDS:
        if _missing_modules(name):
            continue
        cls = get_backend(name)
        if cls is None or not cls.is_available() or not cls.supports_forward():
            continue
        try:
            src = inspect.getsource(cls._forward_via_workers)  # type: ignore[attr-defined]
        except (AttributeError, TypeError, OSError):
            continue
        if "NotImplementedError" in src and "placeholder" in src.lower():
            offenders.append(name)
    if offenders:
        pytest.xfail(
            f"contract gap: available forward-capable backend(s) {offenders} "
            "only implement a NotImplementedError placeholder dispatch "
            "(webgpu_backend.py:190-224), yet advertise is_available()=True "
            "and high priority_for(), so registry.select() can pick them"
        )


# ── Clean-subprocess import / laziness checks ───────────────────────────


_CONFORMANCE_IMPORT_SCRIPT = textwrap.dedent(
    """
    import builtins
    import importlib.util
    import json

    BLOCKED = sorted(
        {v for v in __MAP__.values() if v}
        | {"torch", "transformers", "httpx", "numpy", "text_generation"}
    )
    attempted = []
    _real_import = builtins.__import__

    def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] in BLOCKED:
            attempted.append(name.split(".")[0])
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return _real_import(name, globals, locals, fromlist, level)

    builtins.__import__ = _guarded_import

    _real_find_spec = importlib.util.find_spec

    def _find_spec(name, package=None):
        if name.split(".")[0] in BLOCKED:
            return None
        return _real_find_spec(name, package)

    importlib.util.find_spec = _find_spec

    import distllm.backends as _backends

    print(
        "CONFORMANCE_JSON="
        + json.dumps(
            {
                "registered": [p.name for p in _backends.list_backends()],
                "attempted": sorted(set(attempted)),
            }
        )
    )
    """
).lstrip()


@pytest.fixture(scope="session")
def import_attempt_report():
    """Import ``distllm.backends`` in a fresh interpreter with every optional
    SDK blocked; report which modules the import path tried to touch anyway.

    Fast (~1 s): blocking the heavy SDKs means torch/transformers never load.
    """
    script = _CONFORMANCE_IMPORT_SCRIPT.replace(
        "__MAP__", repr(dict(backends_pkg._OPTIONAL_ENGINE_SDKS))
    )
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONWARNINGS"] = "ignore"
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    line = next(
        (ln for ln in proc.stdout.splitlines() if ln.startswith("CONFORMANCE_JSON=")),
        None,
    )
    assert proc.returncode == 0 and line, (
        "clean subprocess import of distllm.backends failed with every optional "
        f"SDK blocked (rc={proc.returncode}):\n{proc.stderr[-2000:]}"
    )
    data = json.loads(line.split("=", 1)[1])
    data["returncode"] = proc.returncode
    return data


def test_import_succeeds_without_optional_sdks(import_attempt_report):
    """``import distllm.backends`` must not hard-require any optional SDK."""
    assert import_attempt_report["returncode"] == 0
    unknown = set(import_attempt_report["registered"]) - set(ALL_BACKENDS)
    assert not unknown, f"unexpected backend name(s) registered: {unknown}"


def test_import_emits_optional_sdk_imports_failopen(import_attempt_report):
    """With every optional SDK absent, all built-ins should still register.

    Observed gaps (fail-open import succeeds rc=0, but backends vanish):
      - pytorch missing from ``_OPTIONAL_ENGINE_SDKS`` (backends/__init__.py:96-108)
      - triton maps only ``tritonclient``; numpy is imported at
        triton_backend.py:28
      - ollama / tgi map to ``""`` ("HTTP-only; no client required") yet import
        httpx at module scope (ollama_backend.py:8, tgi_backend.py:17)
    """
    registered = set(import_attempt_report["registered"])
    lost = [n for n in ALL_BACKENDS if n not in registered]
    if lost:
        pytest.xfail(
            f"contract gap: with every optional SDK absent, import exits 0 but "
            f"built-ins {lost} fail to register (WARNING 'failed to register') "
            "because backends/__init__.py:_OPTIONAL_ENGINE_SDKS lacks "
            "'pytorch', maps triton→'tritonclient' only (numpy imported at "
            "triton_backend.py:28) and maps ollama/tgi to '' although both "
            "import httpx at module scope (ollama_backend.py:8, tgi_backend.py:17)"
        )


def test_import_does_not_eagerly_import_optional_engine_sdks(import_attempt_report):
    """Importing the package must not import optional engine SDKs eagerly.

    The engine SDKs whose imports are truly deferred (vllm, llama_cpp,
    tensorrt_llm, tritonclient, mlx, aiortc) pass this check; the failures
    are the two module-scope guarded imports onnx_backend.py:42-47 and
    exllama_backend.py:39-46.
    """
    mapped = {m for m in backends_pkg._OPTIONAL_ENGINE_SDKS.values() if m}
    attempted = set(import_attempt_report["attempted"])
    offenders = sorted(mapped & attempted)
    if offenders:
        pytest.xfail(
            f"contract gap: `import distllm.backends` eagerly imports optional "
            f"engine SDK(s) {offenders} despite lazy registration "
            "(backends/__init__.py:178-194) — module-scope guarded imports at "
            "onnx_backend.py:42-47 and exllama_backend.py:39-46"
        )
    # Everything else stays deferred.
    deferred = {"vllm", "llama_cpp", "tensorrt_llm", "tritonclient", "mlx", "aiortc"}
    assert not (deferred & attempted), (
        f"optional engine SDK(s) imported eagerly at package import: "
        f"{sorted(deferred & attempted)}"
    )


def test_import_does_not_eagerly_import_ml_stack(import_attempt_report):
    """Heavy ML/HTTP deps should not load just from ``import distllm.backends``.

    Observed eagerly-attempted: torch/transformers (via pytorch_backend.py:15
    → models.partitioner.py:33-44 → partition_planner.py:9), numpy
    (triton_backend.py:28), httpx (ollama_backend.py:8, tgi_backend.py:17).
    """
    heavy = {"torch", "transformers", "numpy", "httpx"}
    offenders = sorted(heavy & set(import_attempt_report["attempted"]))
    if offenders:
        pytest.xfail(
            f"contract gap: `import distllm.backends` eagerly imports {offenders} "
            "— pytorch_backend.py:15 imports models.partitioner which imports "
            "torch (partitioner.py:33) and transformers (partitioner.py:44, "
            "partition_planner.py:9); triton_backend.py:28 imports numpy; "
            "ollama_backend.py:8 / tgi_backend.py:17 import httpx"
        )
