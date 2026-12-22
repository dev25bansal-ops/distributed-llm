"""Parity between the two DistLLM SDK trees.

``distllm.sdk`` (bundled with the server wheel, ``src/distllm/sdk/``) and
``distllm_sdk`` (standalone package, ``sdk/src/distllm_sdk/``) ship the same
client surface.  They drifted once (Retry-After honouring, typed error
mapping, batch item types, endpoint support) — these tests pin the public
surface and the shared behaviour so they cannot drift silently again.
"""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest

pytestmark = pytest.mark.sdk

REPO = Path(__file__).resolve().parents[2]
BUNDLED_DIR = REPO / "src" / "distllm" / "sdk"
STANDALONE_DIR = REPO / "sdk" / "src" / "distllm_sdk"

# ``distllm_sdk`` is installed in CI (pip install -e sdk/).  If a developer
# runs tests/sdk without it, skip rather than fail on an import error.
pytest.importorskip("distllm_sdk")

import distllm_sdk as standalone  # noqa: E402
from distllm_sdk import client as standalone_client  # noqa: E402
from distllm_sdk import streaming as standalone_streaming  # noqa: E402
from distllm_sdk import transport as standalone_transport
from distllm_sdk import types as standalone_types  # noqa: E402

import distllm.sdk as bundled  # noqa: E402
from distllm.sdk import client as bundled_client  # noqa: E402
from distllm.sdk import streaming as bundled_streaming  # noqa: E402
from distllm.sdk import transport as bundled_transport
from distllm.sdk import types as bundled_types  # noqa: E402

# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def _public_methods(cls: type) -> dict[str, inspect.Signature]:
    return {
        name: inspect.signature(fn)
        for name, fn in inspect.getmembers(cls, inspect.isfunction)
        if not name.startswith("_")
    }


def _shape(sig: inspect.Signature) -> list[tuple[str, str, str]]:
    """(name, kind, default-repr) per parameter — annotations differ by module path."""
    return [
        (
            p.name,
            p.kind.name,
            "<required>" if p.default is inspect.Parameter.empty else repr(p.default),
        )
        for p in sig.parameters.values()
    ]


class TestPublicMethodParity:
    @pytest.mark.parametrize("cls_name", ["DistLLMClient", "DistLLMClientSync"])
    def test_same_public_methods(self, cls_name):
        b = _public_methods(getattr(bundled_client, cls_name))
        s = _public_methods(getattr(standalone_client, cls_name))
        assert set(b) == set(s), (
            f"{cls_name}: bundled-only={sorted(set(b) - set(s))} "
            f"standalone-only={sorted(set(s) - set(b))}"
        )

    @pytest.mark.parametrize("cls_name", ["DistLLMClient", "DistLLMClientSync"])
    def test_same_public_signatures(self, cls_name):
        b = _public_methods(getattr(bundled_client, cls_name))
        s = _public_methods(getattr(standalone_client, cls_name))
        diffs = [
            f"{cls_name}.{name}: bundled={_shape(b[name])} standalone={_shape(s[name])}"
            for name in sorted(set(b) & set(s))
            if _shape(b[name]) != _shape(s[name])
        ]
        assert not diffs, "signature drift:\n  " + "\n  ".join(diffs)

    def test_same_base_client_private_helpers(self):
        b = {
            n for n, _ in inspect.getmembers(bundled_client._BaseClient, inspect.isfunction)
        }
        s = {
            n for n, _ in inspect.getmembers(standalone_client._BaseClient, inspect.isfunction)
        }
        assert b == s, f"bundled-only={sorted(b - s)} standalone-only={sorted(s - b)}"

    def test_same_constructor_signatures(self):
        for cls_name in ("DistLLMClient", "DistLLMClientSync"):
            b = inspect.signature(getattr(bundled_client, cls_name).__init__)
            s = inspect.signature(getattr(standalone_client, cls_name).__init__)
            assert _shape(b) == _shape(s), cls_name


class TestPackageExportParity:
    def test_every_standalone_export_exists_in_bundled(self):
        missing = set(standalone.__all__) - set(bundled.__all__)
        assert not missing, f"bundled distllm.sdk is missing standalone exports: {sorted(missing)}"

    def test_bundled_only_extras_are_documented_aliases(self):
        # Bundled keeps ``TimeoutError_`` (pre-rename spelling) for backwards
        # compatibility; every other name is shared with distllm_sdk.
        extras = set(bundled.__all__) - set(standalone.__all__)
        assert extras == {"TimeoutError_"}, f"unexpected bundled-only exports: {sorted(extras)}"
        # ``TimeoutError`` and ``TimeoutError_`` are the same class in the
        # bundled tree; cross-tree classes cannot be identical objects but
        # must carry the same name/status/error_type.
        assert bundled_types.TimeoutError is bundled_types.TimeoutError_
        b = bundled_types.TimeoutError()
        s = standalone_types.TimeoutError()
        assert (b.status_code, b.error_type) == (s.status_code, s.error_type) == (504, "timeout_error")

    def test_all_public_names_importable(self):
        for name in standalone.__all__:
            assert hasattr(bundled, name), f"bundled missing {name}"
            assert hasattr(standalone, name), f"standalone missing {name}"


# ---------------------------------------------------------------------------
# Types / dataclass field parity
# ---------------------------------------------------------------------------


def _dataclasses_in(module) -> dict[str, type]:
    import dataclasses

    return {
        n: o
        for n, o in vars(module).items()
        if dataclasses.is_dataclass(o) and o.__module__ == module.__name__
    }


def _field_shapes(cls) -> list[tuple[str, str]]:
    import dataclasses

    out = []
    for f in dataclasses.fields(cls):
        default = "<required>" if f.default is dataclasses.MISSING else repr(f.default)
        out.append((f.name, default))
    return out


class TestTypeParity:
    def test_same_dataclasses(self):
        b = set(_dataclasses_in(bundled_types))
        s = set(_dataclasses_in(standalone_types))
        assert b == s, f"bundled-only={sorted(b - s)} standalone-only={sorted(s - b)}"

    def test_same_dataclass_fields(self):
        b = _dataclasses_in(bundled_types)
        s = _dataclasses_in(standalone_types)
        diffs = [
            f"{name}: bundled={_field_shapes(b[name])} standalone={_field_shapes(s[name])}"
            for name in sorted(set(b) & set(s))
            if _field_shapes(b[name]) != _field_shapes(s[name])
        ]
        assert not diffs, "dataclass field drift:\n  " + "\n  ".join(diffs)

    def test_same_error_hierarchy(self):
        errors = [
            "ApiError",
            "AuthenticationError",
            "RateLimitError",
            "TimeoutError",
            "ModelNotFoundError",
            "ServiceUnavailableError",
            "InvalidRequestError",
            "UnsupportedEndpointError",
        ]
        for name in errors:
            bcls = getattr(bundled_types, name)
            scls = getattr(standalone_types, name)
            b_base = bcls.__mro__[1].__name__
            s_base = scls.__mro__[1].__name__
            assert b_base == s_base, f"{name}: base bundled={b_base} standalone={s_base}"
            # Same constructor parameter names.
            bp = list(inspect.signature(bcls.__init__).parameters)
            sp = list(inspect.signature(scls.__init__).parameters)
            assert bp == sp, f"{name}: init params bundled={bp} standalone={sp}"

    def test_same_error_status_codes(self):
        for name in ("AuthenticationError", "RateLimitError", "ModelNotFoundError", "ServiceUnavailableError", "InvalidRequestError"):
            b = getattr(bundled_types, name)("x") if name == "ModelNotFoundError" else getattr(bundled_types, name)()
            s = getattr(standalone_types, name)("x") if name == "ModelNotFoundError" else getattr(standalone_types, name)()
            assert b.status_code == s.status_code, name
            assert b.error_type == s.error_type, name

    def test_unsupported_endpoint_error_shape(self):
        b = bundled_types.UnsupportedEndpointError("moderations", "/v1/moderations", "because")
        s = standalone_types.UnsupportedEndpointError("moderations", "/v1/moderations", "because")
        assert b.status_code == s.status_code == 501
        assert b.endpoint == s.endpoint == "/v1/moderations"
        assert b.message == s.message


# ---------------------------------------------------------------------------
# Behaviour parity — the pieces that had drifted
# ---------------------------------------------------------------------------


class TestRetryAfterParity:
    def test_compute_delay_honours_retry_after_header_same_range(self):
        bcfg = bundled_transport.RetryConfig(initial_delay=1.0, max_delay=10.0)
        scfg = standalone_transport.RetryConfig(initial_delay=1.0, max_delay=10.0)
        b_samples = [bundled_transport._compute_delay(0, bcfg, {"retry-after": "2"}) for _ in range(20)]
        s_samples = [standalone_transport._compute_delay(0, scfg, {"retry-after": "2"}) for _ in range(20)]
        assert all(1.0 <= d <= 2.0 for d in b_samples), b_samples
        assert all(1.0 <= d <= 2.0 for d in s_samples), s_samples

    def test_retry_after_floor_same(self):
        b = [bundled_transport._compute_delay(0, bundled_transport.RetryConfig(), {"retry-after": "0.01"}) for _ in range(20)]
        s = [standalone_transport._compute_delay(0, standalone_transport.RetryConfig(), {"retry-after": "0.01"}) for _ in range(20)]
        assert all(0.25 <= d <= 0.5 for d in b), b
        assert all(0.25 <= d <= 0.5 for d in s), s

    def test_invalid_retry_after_falls_back(self):
        bcfg = bundled_transport.RetryConfig(initial_delay=1.0, max_delay=10.0)
        scfg = standalone_transport.RetryConfig(initial_delay=1.0, max_delay=10.0)
        for mod, cfg in ((bundled_transport, bcfg), (standalone_transport, scfg)):
            d = mod._compute_delay(0, cfg, {"retry-after": "not-a-number"})
            assert 0.5 <= d <= 1.0

    def test_retry_after_header_case_insensitive(self):
        # httpx lowercases headers; a plain dict may use the canonical casing.
        for mod in (bundled_transport, standalone_transport):
            cfg = mod.RetryConfig(initial_delay=1.0, max_delay=10.0)
            d = mod._compute_delay(0, cfg, {"Retry-After": "2"})
            assert 1.0 <= d <= 2.0


class TestHttpErrorMappingParity:
    @pytest.mark.parametrize(
        "status,expected_type,expected_code",
        [
            (401, "AuthenticationError", 401),
            (429, "RateLimitError", 429),
            (404, "ApiError", 404),
            (503, "ApiError", 503),
            (500, "ApiError", 500),
        ],
    )
    def test_same_exception_class_and_status(self, status, expected_type, expected_code):
        body = {"error": {"message": "boom"}}
        b = bundled_transport._map_http_error(status, body)
        s = standalone_transport._map_http_error(status, body)
        assert type(b).__name__ == type(s).__name__ == expected_type
        assert b.status_code == s.status_code == expected_code
        assert b.message == s.message == "boom"

    def test_rate_limit_retry_after_extracted(self):
        body = {"error": {"message": "slow down", "retry_after": 7}}
        b = bundled_transport._map_http_error(429, body)
        s = standalone_transport._map_http_error(429, body)
        assert b.retry_after == s.retry_after == 7


class TestCostHeaderParity:
    def test_parse_cost_headers_same(self):
        headers = {
            "x-distllm-cost": "0.12",
            "x-distllm-gpu-time": "3.5",
            "x-distllm-tokens-per-second": "42",
            "x-distllm-savings": "0.3",
            "x-distllm-savings-pct": "10",
            "x-distllm-ttft": "120",
            "x-distllm-latency": "800",
        }
        assert (
            bundled_transport._parse_cost_headers(headers)
            == standalone_transport._parse_cost_headers(headers)
            == {
                "cost_usd": 0.12,
                "gpu_time": 3.5,
                "tokens_per_second": 42.0,
                "savings_usd": 0.3,
                "savings_pct": 10.0,
                "ttft_ms": 120.0,
                "latency_ms": 800.0,
            }
        )

    def test_parse_cost_headers_ignores_garbage(self):
        h = {"x-distllm-cost": "not-a-number", "x-distllm-ttft": "5"}
        assert bundled_transport._parse_cost_headers(h) == standalone_transport._parse_cost_headers(h) == {"ttft_ms": 5.0}


class TestEnumValueParity:
    def test_enum_value_same(self):
        from enum import Enum

        class S(Enum):
            OK = "ok"

        assert bundled_client._enum_value(S.OK) == standalone_client._enum_value(S.OK) == "ok"
        assert bundled_client._enum_value("plain") == standalone_client._enum_value("plain") == "plain"


class TestBatchParsingParity:
    PAYLOAD = {
        "batch_id": "b-1",
        "status": "running",
        "total_items": 2,
        "pending": 0,
        "running": 1,
        "completed": 1,
        "failed": 0,
        "timed_out": 0,
        "cancelled": 0,
        "total_cost": 0.5,
        "created_at": 1000.0,
        "items": [
            {
                "request_id": "r1",
                "prompt": "hi",
                "max_tokens": 10,
                "temperature": 0.7,
                "status": "completed",
                "result": "hello",
                "cost": 0.25,
            }
        ],
    }

    def test_parse_batch_same(self):
        b = bundled_client._BaseClient._parse_batch(self.PAYLOAD)
        s = standalone_client._BaseClient._parse_batch(self.PAYLOAD)
        assert b.id == s.id == "b-1"
        assert b.status == s.status == "running"
        assert b.total_items == s.total_items == 2
        assert b.total_cost == s.total_cost == 0.5
        assert len(b.items) == len(s.items) == 1
        assert b.items[0].request_id == s.items[0].request_id == "r1"
        assert b.items[0].status == s.items[0].status == "completed"
        assert b.created_at == s.created_at == 1000

    def test_parse_batch_rejects_missing_id(self):
        with pytest.raises(ValueError):
            bundled_client._BaseClient._parse_batch({"status": "running"})
        with pytest.raises(ValueError):
            standalone_client._BaseClient._parse_batch({"status": "running"})

    def test_parse_batch_openai_shape_accepted(self):
        payload = {
            "id": "batch_abc",
            "status": "completed",
            "input_file_id": "file-1",
            "created_at": 123,
            "request_counts": {"completed": 1},
        }
        b = bundled_client._BaseClient._parse_batch(payload)
        s = standalone_client._BaseClient._parse_batch(payload)
        assert b.id == s.id == "batch_abc"
        assert b.input_file_id == s.input_file_id == "file-1"
        assert b.request_counts == s.request_counts == {"completed": 1}

    def test_parse_batch_cancel_exists_both(self):
        payload = {"batch_id": "b-1", "status": "cancelled", "cancelled_items": 2, "message": "done"}
        b = bundled_client._BaseClient._parse_batch_cancel(payload)
        s = standalone_client._BaseClient._parse_batch_cancel(payload)
        assert b.batch_id == s.batch_id == "b-1"
        assert b.cancelled_items == s.cancelled_items == 2
        assert b.status == s.status == "cancelled"

    def test_batch_item_normalisation_same(self):
        item = {"prompt": "hi", "request_id": "r1", "max_tokens": 5, "temperature": 0.2}
        assert (
            bundled_client._BaseClient._batch_item(item)
            == standalone_client._BaseClient._batch_item(item)
            == item
        )


class TestUnsupportedEndpointBehaviourParity:
    """The server does not mount moderations/audio/images routes; both trees say so."""

    @pytest.mark.asyncio
    async def test_moderations_raise_unsupported_both(self):
        bc = bundled_client.DistLLMClient(base_url="http://unused")
        sc = standalone_client.DistLLMClient(base_url="http://unused")
        try:
            with pytest.raises(bundled_types.UnsupportedEndpointError) as be:
                await bc.moderations("hello")
            with pytest.raises(standalone_types.UnsupportedEndpointError) as se:
                await sc.moderations("hello")
            assert be.value.endpoint == se.value.endpoint == "/v1/moderations"
            assert be.value.status_code == se.value.status_code == 501
        finally:
            await bc.close()
            await sc.close()

    @pytest.mark.asyncio
    async def test_get_batch_without_id_raises_unsupported_both(self):
        bc = bundled_client.DistLLMClient(base_url="http://unused")
        sc = standalone_client.DistLLMClient(base_url="http://unused")
        try:
            with pytest.raises(bundled_types.UnsupportedEndpointError) as be:
                await bc.get_batch()
            with pytest.raises(standalone_types.UnsupportedEndpointError) as se:
                await sc.get_batch()
            assert be.value.endpoint == se.value.endpoint == "/v1/batch"
        finally:
            await bc.close()
            await sc.close()


class TestUsageAndParseParity:
    def test_parse_usage_same(self):
        data = {
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 20,
                "total_tokens": 30,
                "cost_usd": 0.01,
                "gpu_time_seconds": 2.0,
                "savings_vs_cloud_usd": 0.02,
                "ttft_ms": 50.0,
            },
            "generation_time": 2.0,
        }
        import dataclasses

        b = bundled_client._parse_usage(data)
        s = standalone_client._parse_usage(data)
        # dataclass __eq__ requires the same class, so compare fields.
        assert dataclasses.astuple(b) == dataclasses.astuple(s)
        assert b.tokens_per_second == s.tokens_per_second == 10.0
        assert b.cost_usd == s.cost_usd == 0.01
        assert b.ttft_ms == s.ttft_ms == 50.0

    def test_build_chat_payload_same(self):
        kwargs = dict(
            messages=[{"role": "user", "content": "hi"}],
            model="m",
            temperature=0.5,
            top_p=0.8,
            max_tokens=100,
            stream=False,
            response_format={"type": "json_object"},
            logprobs={"top_n": 3},
            include_usage=True,
        )
        b = bundled_client._BaseClient._build_chat_payload(**kwargs)
        s = standalone_client._BaseClient._build_chat_payload(**kwargs)
        assert b == s


class TestStreamingParity:
    def test_same_streaming_helpers_and_websocket_client(self):
        b = {
            n for n, _ in inspect.getmembers(bundled_streaming, inspect.isfunction)
        } | {n for n, _ in inspect.getmembers(bundled_streaming, inspect.isclass)}
        s = {
            n for n, _ in inspect.getmembers(standalone_streaming, inspect.isfunction)
        } | {n for n, _ in inspect.getmembers(standalone_streaming, inspect.isclass)}
        ignore = {"json", "asyncio", "Any", "AsyncIterator", "Iterator", "Callable", "logger"}
        b -= ignore
        s -= ignore
        assert b == s, f"bundled-only={sorted(b - s)} standalone-only={sorted(s - b)}"
        assert hasattr(standalone_streaming, "WebSocketStreamClient")
        assert hasattr(bundled_streaming, "WebSocketStreamClient")

    @pytest.mark.asyncio
    async def test_parse_sse_async_same(self):
        lines = [
            'data: {"choices": [{"delta": {"content": "Hi"}}]}',
            "data: [DONE]",
        ]

        class _Resp:
            async def aiter_lines(self):
                for line in lines:
                    yield line

        b_out = [e async for e in bundled_streaming.parse_sse_stream_async(_Resp())]
        s_out = [e async for e in standalone_streaming.parse_sse_stream_async(_Resp())]
        assert b_out == s_out == [{"choices": [{"delta": {"content": "Hi"}}]}]


# ---------------------------------------------------------------------------
# Source-tree structural guard: the shared modules are mirrors
# ---------------------------------------------------------------------------


class TestSharedModuleMirrorGuard:
    """The shared SDK modules must stay function-for-function identical.

    Module-level imports may legitimately differ (the standalone package
    cannot import ``distllm.constants``; the bundled package may add typing
    aliases), so the guard compares every function and method body with
    docstrings stripped and the package name normalised.
    """

    MIRRORS = ["client.py", "types.py", "transport.py", "circuit_breaker.py", "streaming.py"]

    @pytest.mark.parametrize("filename", MIRRORS)
    def test_mirror_function_bodies_identical(self, filename):
        b = _function_skeleton(BUNDLED_DIR / filename, "distllm.sdk")
        s = _function_skeleton(STANDALONE_DIR / filename, "distllm_sdk")
        # types.py spells the timeout class TimeoutError_ in the bundled tree
        # (standalone's module-level TimeoutError shadows no builtin there);
        # normalise the class name for that comparison only.
        if filename == "types.py":
            b = {k.replace("TimeoutError_", "TimeoutError"): v for k, v in b.items()}
        only_b = sorted(set(b) - set(s))
        only_s = sorted(set(s) - set(b))
        assert not only_b and not only_s, (
            f"{filename} member mismatch: bundled-only={only_b} standalone-only={only_s}"
        )
        drifted = [name for name in sorted(b) if b[name] != s[name]]
        assert not drifted, (
            f"{filename} drifted between src/distllm/sdk and sdk/src/distllm_sdk: {drifted}"
        )


def _function_skeleton(path: Path, package: str) -> dict[str, str]:
    """Map function/method name -> docstring-stripped AST text, package-normalised."""
    tree = ast.parse(path.read_text(encoding="utf-8"))

    class _Strip(ast.NodeTransformer):
        def _strip(self, n):
            self.generic_visit(n)
            if (
                n.body
                and isinstance(n.body[0], ast.Expr)
                and isinstance(n.body[0].value, ast.Constant)
                and isinstance(n.body[0].value.value, str)
            ):
                n.body = n.body[1:] or [ast.Pass()]
            return n

        visit_FunctionDef = _strip
        visit_AsyncFunctionDef = _strip

    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out[node.name] = ast.unparse(_Strip().visit(node))
        elif isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    out[f"{node.name}.{member.name}"] = ast.unparse(_Strip().visit(member))
    return {
        k: v.replace(package + ".", "PKG.").replace(package, "PKG")
        for k, v in out.items()
    }
