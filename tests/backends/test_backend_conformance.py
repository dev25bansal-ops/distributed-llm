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
import types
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
# in ``backends._OPTIONAL_ENGINE_SDKS`` (e.g. pytorch's partitioner needs torch
# even though the registration-time blocking dependency is transformers;
# nim's HTTP path needs httpx but imports it lazily).  The skip logic uses the
# union, so a missing environment dependency can never fail a test.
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


def _sdk_modules(name: str) -> tuple[str, ...]:
    """Normalise an ``_OPTIONAL_ENGINE_SDKS`` row to a tuple of module names.

    Values are tuples of module paths (a backend may import more than one
    optional dependency at module scope).  The normaliser also tolerates a
    plain string (including ``""``) so an older/simpler table still works.
    """
    value = backends_pkg._OPTIONAL_ENGINE_SDKS.get(name, ())
    if isinstance(value, str):
        return (value,) if value else ()
    return tuple(value)


def _required_modules(name: str) -> tuple[str, ...]:
    """Modules whose absence makes the adapter unusable on this host."""
    mods: list[str] = list(_sdk_modules(name))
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
        assert 0 <= priority <= 10, (
            f"{cls.__name__}.priority_for({device!r}) returned {priority}; "
            "protocol.py:177-187 documents 0 = unsupported, 1 = fallback, "
            "5 = good, 10 = best-in-class — priority must stay in 0..10"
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
        # A backend that deliberately reports unavailable despite all of its
        # runtime modules being importable must say so in its docstring, and
        # must not claim availability for forwarding (the WebGPU placeholder
        # is the one legitimate case: is_available() is False until real
        # worker dispatch exists).
        if name == "webgpu":
            doc = inspect.getdoc(cls.is_available) or ""
            assert "placeholder" in doc.lower() or "not implemented" in doc.lower(), (
                "WebGPUNodeAdapter.is_available() is False but its docstring "
                "does not explain that it is a deliberate placeholder gate"
            )
            return
        pytest.xfail(
            f"contract gap: {cls.__name__}.is_available() is False although "
            f"{_required_modules(name)} are importable"
        )


def test_lifecycle_state_attribute_documented_by_protocol():
    """Protocol's ``BackendState`` docstring says adapters start UNINITIALIZED.

    protocol.py:22-35: "Adapters start UNINITIALIZED, move to LOADING while
    load_model() runs, then READY ... and SHUTDOWN once shutdown() has run."
    ``BackendAdapter`` now defines a class-level ``state`` default and every
    adapter assigns transitions in load_model()/shutdown().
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
    sdk_modules = _sdk_modules(name)
    if not sdk_modules or all(
        importlib.util.find_spec(m) is not None for m in sdk_modules
    ):
        pytest.skip(
            f"{name}: engine SDK(s) {sdk_modules!r} are installed (or the "
            "adapter is HTTP-only); absent-SDK behaviour is not applicable here"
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
            f"{sdk_modules!r} raised bare {type(exc).__name__} ({exc}) instead "
            "of the documented distllm.errors.ModelLoadError"
        )
    except Exception as exc:  # noqa: BLE001
        pytest.fail(
            f"{cls.__name__}.load_model() with absent SDK {sdk_modules!r} raised "
            f"{type(exc).__name__}: {exc} — expected ModelLoadError"
        )
    else:
        pytest.xfail(
            f"contract gap: {cls.__name__}.load_model() with absent SDK "
            f"{sdk_modules!r} returned without raising — absent-SDK loads "
            "should raise ModelLoadError (or return False for bool-annotated "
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
    """Protocol documents a synchronous ``-> str`` generate, not a coroutine.

    Ollama and TGI are async HTTP adapters that return ``{"text", "tokens"}``
    (kept for caller compatibility) — the two documented exceptions that
    remain xfailed.
    """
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


def _make_fake_sampling_params(captured):
    class _SamplingParams:
        def __init__(self, **kwargs):
            captured.append(kwargs)
            self.kwargs = kwargs

    return _SamplingParams


def _make_fake_outputs():
    from types import SimpleNamespace

    return [
        SimpleNamespace(outputs=[SimpleNamespace(text="generated text")]),
        SimpleNamespace(outputs=[SimpleNamespace(text="second")]),
    ]


def _fake_engine(captured_outputs):
    class _FakeLLM:
        def __init__(self, outputs):
            self.outputs = outputs
            self.calls = []

        def generate(self, prompts, sampling_params, **kwargs):
            self.calls.append((prompts, sampling_params, kwargs))
            if kwargs.get("stream"):
                return iter(self.outputs)
            return self.outputs[: len(prompts)]

    return _FakeLLM(captured_outputs)


@pytest.mark.parametrize(
    "name,module_name,engine_attr",
    [("vllm", "vllm", "_llm"), ("tensorrt", "tensorrt_llm", "_engine")],
)
def test_generate_protocol_single_prompt_overload(name, module_name, engine_attr, monkeypatch):
    """vLLM/TensorRT ``generate()`` accept the protocol's single-prompt shape.

    The native engines are list-batched (``LLM.generate(prompts,
    sampling_params)``), but the adapter API is not fundamentally list-only:
    a str prompt + int max_tokens/float temperature builds a SamplingParams
    internally and returns the generated text (protocol.py:144-157).
    """
    cls = get_backend(name)
    if cls is None:
        pytest.skip(f"{name} not registered")
    captured: list[dict] = []
    fake_mod = types.ModuleType(module_name)
    fake_mod.SamplingParams = _make_fake_sampling_params(captured)
    monkeypatch.setitem(sys.modules, module_name, fake_mod)

    inst = _instance(name, cls)
    engine = _fake_engine(_make_fake_outputs())
    setattr(inst, engine_attr, engine)

    result = inst.generate("hello", max_tokens=16, temperature=0.2, top_p=0.9)
    assert result == "generated text"
    assert captured == [{"temperature": 0.2, "max_tokens": 16, "top_p": 0.9}]
    assert engine.calls[0][0] == ["hello"], "single prompt must be wrapped in a list"


@pytest.mark.parametrize(
    "name,module_name,engine_attr",
    [("vllm", "vllm", "_llm"), ("tensorrt", "tensorrt_llm", "_engine")],
)
def test_generate_legacy_batch_shape_still_works(name, module_name, engine_attr, monkeypatch):
    """Legacy ``generate(prompts: list[str], sampling_params)`` stays intact."""
    cls = get_backend(name)
    if cls is None:
        pytest.skip(f"{name} not registered")
    captured: list[dict] = []
    fake_mod = types.ModuleType(module_name)
    fake_mod.SamplingParams = _make_fake_sampling_params(captured)
    monkeypatch.setitem(sys.modules, module_name, fake_mod)

    inst = _instance(name, cls)
    engine = _fake_engine(_make_fake_outputs())
    setattr(inst, engine_attr, engine)

    sentinel_sp = object()
    outputs = inst.generate(["a", "b"], sentinel_sp)
    assert isinstance(outputs, list) and len(outputs) == 2
    assert engine.calls[0][0] == ["a", "b"]
    assert engine.calls[0][1] is sentinel_sp
    assert captured == [], "explicit sampling_params must not build a new one"


def test_vllm_generate_protocol_overload_rejects_double_sampling_params(monkeypatch):
    """Non-int second positional (legacy SamplingParams) + sampling_params= is a TypeError."""
    from distllm.backends.vllm_backend import VLLMNodeAdapter

    inst = VLLMNodeAdapter(model_name="org/model")
    inst._llm = _fake_engine(_make_fake_outputs())
    fake_mod = types.ModuleType("vllm")
    fake_mod.SamplingParams = _make_fake_sampling_params([])
    monkeypatch.setitem(sys.modules, "vllm", fake_mod)

    with pytest.raises(TypeError, match="sampling_params twice"):
        inst.generate(["a"], object(), sampling_params=object())


def test_vllm_generate_stream_accepts_single_prompt_shape(monkeypatch):
    """vLLM ``generate_stream(prompt, max_tokens=..., temperature=...)`` yields outputs."""
    from distllm.backends.vllm_backend import VLLMNodeAdapter

    captured: list[dict] = []
    fake_mod = types.ModuleType("vllm")
    fake_mod.SamplingParams = _make_fake_sampling_params(captured)
    monkeypatch.setitem(sys.modules, "vllm", fake_mod)

    inst = VLLMNodeAdapter(model_name="org/model")
    engine = _fake_engine(_make_fake_outputs())
    inst._llm = engine

    streamed = list(inst.generate_stream("hello", max_tokens=4, temperature=0.0))
    assert len(streamed) == 2
    assert captured == [{"temperature": 0.0, "max_tokens": 4}]
    assert engine.calls[0][0] == ["hello"]
    assert engine.calls[0][2] == {"stream": True}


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

    Static guard against the WebGPU situation: ``WebGPUNodeAdapter`` forwards
    through ``_forward_via_workers()`` / ``generate()`` which always raise
    NotImplementedError ("placeholder"), so it must not advertise
    ``is_available() == True`` — otherwise ``select(device_type='webgpu')``
    could hand a pipeline node an adapter that can only fail.  WebGPU now
    reports ``is_available() == False`` until real worker dispatch exists.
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
    assert not offenders, (
        f"available forward-capable backend(s) {offenders} only implement a "
        "NotImplementedError placeholder dispatch, so registry.select() can "
        "pick an adapter whose forward() always fails"
    )


def test_webgpu_placeholder_is_not_selectable():
    """WebGPU's stub dispatch must keep it out of ``select()``.

    Until ``_forward_via_workers()``/``generate()`` are real, the adapter
    must report unavailable and a webgpu-device ``select()`` must not return
    it.  Runs only where aiortc is installed (the formerly misleading case).
    """
    webgpu_cls = get_backend("webgpu")
    assert webgpu_cls is not None, "webgpu builtin failed to register"
    if importlib.util.find_spec("aiortc") is None:
        # On hosts without aiortc availability was always False; still assert
        # the adapter can never be chosen.
        assert webgpu_cls.is_available() is False
        return
    assert webgpu_cls.is_available() is False, (
        "WebGPUNodeAdapter.is_available() must be False while its worker "
        "dispatch is a NotImplementedError placeholder"
    )
    assert BackendRegistry.select(device_type="webgpu") is not webgpu_cls


def test_webgpu_not_returned_as_preferred_backend():
    """``preferred_backend='webgpu'`` must also refuse (is_available False)."""
    webgpu_cls = get_backend("webgpu")
    assert webgpu_cls is not None
    assert BackendRegistry.select(
        device_type="webgpu", preferred_backend="webgpu"
    ) is not webgpu_cls


def test_nim_supports_forward_reflects_remote_api_reality():
    """NIM's class-level capability is False (remote HTTP, no layer access)."""
    nim_cls = get_backend("nim")
    assert nim_cls is not None
    assert nim_cls.supports_forward() is False
    # select(require_forward=True) therefore never picks NIM, even with a
    # preferred_backend override... the preferred path falls back to
    # auto-select when the preferred one is generate-only.
    chosen = BackendRegistry.select(
        device_type="cuda", preferred_backend="nim", require_forward=True
    )
    assert chosen is not nim_cls


def test_nim_load_model_failure_releases_session(monkeypatch):
    """A failed load_model() must not leak the partially-built httpx.Client."""
    nim_cls = get_backend("nim")
    if nim_cls is None or _missing_modules("nim"):
        pytest.skip("nim (httpx) unavailable on this host")
    closed = []

    class _FakeClient:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def close(self):
            closed.append(True)

        def request(self, *args, **kwargs):  # pragma: no cover - not reached
            raise AssertionError("request should not be used by this stub")

    import httpx

    monkeypatch.setattr(httpx, "Client", _FakeClient)
    # Both health probes report not-ready/not-live so load_model raises
    # ModelLoadError; _verify_model_available is never reached.
    monkeypatch.setattr(nim_cls, "_check_endpoint", lambda self, kind: False)
    inst = nim_cls(
        model_name="org/model",
        api_url=_UNREACHABLE_URL + "/v1",
        timeout=0.25,
        max_retries=1,
    )
    assert inst._session is None
    with pytest.raises(ModelLoadError):
        inst.load_model()
    assert inst._session is None, (
        "NimNodeAdapter.load_model() raised ModelLoadError but left "
        "self._session pointing at a client that was never connected"
    )
    assert closed == [True], (
        "the failed-load path must close the httpx.Client it created"
    )


def test_nim_shutdown_closes_session(monkeypatch):
    """shutdown() closes an existing session and is idempotent."""
    nim_cls = get_backend("nim")
    if nim_cls is None or _missing_modules("nim"):
        pytest.skip("nim (httpx) unavailable on this host")
    closed = []

    class _FakeSession:
        def close(self):
            closed.append(True)

    inst = nim_cls(model_name="org/model", api_url="http://localhost:8000/v1")
    inst._session = _FakeSession()
    inst.shutdown()
    inst.shutdown()
    assert closed == [True]
    assert inst._session is None


def test_onnx_forward_before_load_uses_model_load_error():
    """ONNX's __init__ initialises _session so unloaded forward() is clean."""
    from distllm.backends.onnx_backend import ONNXNodeAdapter
    from distllm.errors import ModelLoadError as _MLE

    inst = ONNXNodeAdapter(model_name="org/model")
    assert hasattr(inst, "_session") and inst._session is None
    with pytest.raises(_MLE):
        inst.forward(input_ids=object())
    with pytest.raises(_MLE):
        inst.generate("hello")


def test_tgi_load_model_accepts_zero_args_and_tracks_httpx(monkeypatch):
    """TGI's load_model() is callable with no args; is_available() tracks httpx."""
    import httpx

    from distllm.backends.tgi_backend import TGIBackendAdapter, TGIBackendConfig

    sig = inspect.signature(TGIBackendAdapter.load_model)
    sig.bind(None)  # raises TypeError if a required arg remains
    expected = importlib.util.find_spec("httpx") is not None
    assert TGIBackendAdapter.is_available() is expected
    # And with httpx "absent" (real lookup mocked) availability flips False.
    real_find_spec = importlib.util.find_spec
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            importlib.util,
            "find_spec",
            lambda n, package=None: None
            if n.split(".")[0] == "httpx"
            else real_find_spec(n, package),
        )
        assert TGIBackendAdapter.is_available() is False

    inst = TGIBackendAdapter(
        TGIBackendConfig(base_url=_UNREACHABLE_URL, timeout_s=0.25)
    )

    class _Refuse:
        status_code = 599

    # Never touch the real network: a non-200 response maps to bool False.
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _Refuse())
    assert inst.load_model() is False
    assert inst.load_model("org/model") is False
    assert inst.load_model(model_name="org/model") is False

    # Transport failure (connection refused) maps to False, not an exception.
    def _boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", _boom)
    assert inst.load_model() is False


def test_registry_register_rejects_overwriting_ollama_and_tgi():
    """Protected built-in names include the HTTP adapters ollama and tgi."""
    from distllm.backends.registry import _PROTECTED_BACKEND_NAMES

    for name in ("ollama", "tgi"):
        assert name in _PROTECTED_BACKEND_NAMES, (
            f"built-in backend name {name!r} is not in _PROTECTED_BACKEND_NAMES"
        )
        with pytest.raises(ValueError):
            BackendRegistry.register(BackendAdapter, name=name, force=True)


# ── Clean-subprocess import / laziness checks ───────────────────────────


_CONFORMANCE_IMPORT_SCRIPT = textwrap.dedent(
    """
    import builtins
    import importlib.util
    import json

    BLOCKED = sorted(
        {
            m
            for v in __MAP__.values()
            for m in ((v,) if isinstance(v, str) else v)
            if m
        }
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
            f"built-ins {lost} fail to register: their adapter modules import "
            "an optional dependency at module scope, so `import "
            "distllm.backends` silently drops them (the missing-SDK error is "
            "now classified as expected via _OPTIONAL_ENGINE_SDKS, but the "
            "registration itself is still lost) — ollama_backend.py:8 / "
            "tgi_backend.py:17 (httpx), triton_backend.py:28 (numpy), "
            "pytorch_backend.py:15→partition_planner.py:9 (transformers)"
        )


def test_import_does_not_eagerly_import_optional_engine_sdks(import_attempt_report):
    """Importing the package must not import optional engine SDKs eagerly.

    The engine SDKs whose imports are truly deferred (vllm, llama_cpp,
    tensorrt_llm, tritonclient, mlx, aiortc) pass this check; the failures
    are the two module-scope guarded imports onnx_backend.py:42-47 and
    exllama_backend.py:39-46.
    """
    mapped = {m for n in ALL_BACKENDS for m in _sdk_modules(n)}
    attempted = set(import_attempt_report["attempted"])
    offenders = sorted(mapped & attempted)
    if offenders:
        pytest.xfail(
            f"contract gap: `import distllm.backends` eagerly imports optional "
            f"dependency module(s) {offenders} despite lazy registration "
            "(backends/__init__.py:184-230) — module-scope imports at "
            "onnx_backend.py:42-47, exllama_backend.py:39-46, "
            "pytorch_backend.py:15→partition_planner.py:9, "
            "triton_backend.py:28, ollama_backend.py:8, tgi_backend.py:17"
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
