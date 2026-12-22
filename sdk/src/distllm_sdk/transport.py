"""HTTP transport layer with retry and circuit-breaker support.

Mirrored by ``src/distllm/sdk/transport.py`` for the bundled ``distllm.sdk``
package.  Keep the retry, Retry-After and error-mapping behaviour identical so
the standalone ``distllm_sdk`` client and the bundled ``distllm.sdk`` client
stay at parity (pinned by ``tests/sdk/test_sdk_parity.py``).
"""
from __future__ import annotations

import contextlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from distllm_sdk.circuit_breaker import CircuitBreaker, CircuitBreakerError
from distllm_sdk.constants import DEFAULT_HTTP_TIMEOUT, MAX_RETRIES, RETRY_AFTER_FLOOR, RETRY_DELAY
from distllm_sdk.types import (
    ApiError,
    AuthenticationError,
    RateLimitError,
    TimeoutError,
)


@dataclass
class RetryConfig:
    """Configuration for automatic retries."""

    max_retries: int = MAX_RETRIES
    initial_delay: float = RETRY_DELAY
    max_delay: float = 60.0
    exponential_base: float = 2.0
    retryable_status_codes: tuple = (429, 500, 502, 503, 504)


def _enum_value(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _compute_delay(attempt: int, cfg: RetryConfig, headers: dict | None = None) -> float:
    """Compute the delay before retry ``attempt``.

    Honours a server-provided ``Retry-After`` header (with a floor so a zero
    value cannot cause a tight retry loop); otherwise exponential backoff with
    jitter.
    """
    if headers:
        raw = headers.get("retry-after")
        if raw is None:
            raw = headers.get("Retry-After")
        if raw is not None:
            try:
                return max(float(raw), RETRY_AFTER_FLOOR) * (0.5 + random.random() * 0.5)
            except (ValueError, TypeError):
                pass
    delay = min(cfg.initial_delay * (cfg.exponential_base ** attempt), cfg.max_delay)
    return delay * (0.5 + random.random() * 0.5)  # noqa: S311 - retry jitter


def _parse_cost_headers(headers: dict[str, str]) -> dict[str, float]:
    """Extract X-DistLLM-Cost headers from a response."""
    cost: dict[str, float] = {}
    for key, header_key in [
        ("cost_usd", "x-distllm-cost"),
        ("gpu_time", "x-distllm-gpu-time"),
        ("tokens_per_second", "x-distllm-tokens-per-second"),
        ("savings_usd", "x-distllm-savings"),
        ("savings_pct", "x-distllm-savings-pct"),
        ("ttft_ms", "x-distllm-ttft"),
        ("latency_ms", "x-distllm-latency"),
    ]:
        val = headers.get(header_key)
        if val:
            try:
                cost[key] = float(val)
            except (ValueError, TypeError):
                continue
    return cost


def _map_http_error(status_code: int, body: dict, request_id: str | None = None) -> ApiError:
    """Map an HTTP error response to the typed SDK exception hierarchy."""
    err = body.get("error")
    if isinstance(err, dict):
        msg = err.get("message", "")
    else:
        msg = body.get("message", httpx.codes.get_reason_phrase(status_code))
    if status_code == 401:
        return AuthenticationError(msg or "Authentication failed", request_id=request_id)
    if status_code == 429:
        retry_after = err.get("retry_after") if isinstance(err, dict) else None
        return RateLimitError(msg or "Rate limit exceeded", retry_after=retry_after, request_id=request_id)
    if status_code == 404:
        return ApiError(msg or "Not found", status_code=status_code, error_type="not_found", request_id=request_id)
    if status_code == 503:
        retry_after = err.get("retry_after") if isinstance(err, dict) else None
        return ApiError(msg or "Service unavailable", status_code=status_code, error_type="service_unavailable", request_id=request_id)
    return ApiError(msg or "API error", status_code=status_code, error_type="api_error", request_id=request_id)


def _parse_error_body(response: httpx.Response) -> dict:
    body: dict = {}
    try:
        parsed = response.json()
    except (json.JSONDecodeError, httpx.DecodingError, ValueError, httpx.ResponseNotRead, RuntimeError):
        # ResponseNotRead: an async stream's body is not buffered, so the
        # non-streaming error path cannot read it (best-effort body parse).
        return body
    if isinstance(parsed, dict):
        body = parsed
    return body


def _check_circuit_breaker(circuit_breaker: CircuitBreaker | None) -> None:
    """Check if the circuit breaker allows execution; raise if open."""
    if circuit_breaker and not circuit_breaker.can_execute():
        raise CircuitBreakerError("Request rejected: circuit breaker is open")


# ---------------------------------------------------------------------------
# _request  -- return parsed JSON dict
# ---------------------------------------------------------------------------


async def _async_request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    circuit_breaker: CircuitBreaker | None,
    retry: RetryConfig,
    sleep_fn: Callable[[float], Any],
    **kwargs: Any,
) -> dict:
    """Async HTTP request with retry and circuit breaker, returning parsed JSON."""
    _check_circuit_breaker(circuit_breaker)

    last_exc: BaseException | None = None
    for attempt in range(retry.max_retries + 1):
        try:
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            if circuit_breaker:
                circuit_breaker.record_success()
            return response.json()
        except httpx.HTTPStatusError as e:
            if (
                e.response.status_code in retry.retryable_status_codes
                and attempt < retry.max_retries
            ):
                await sleep_fn(_compute_delay(attempt, retry, dict(e.response.headers)))
                last_exc = e
                continue
            if circuit_breaker:
                circuit_breaker.record_failure()
            raise _map_http_error(e.response.status_code, _parse_error_body(e.response)) from e
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as e:
            if attempt < retry.max_retries:
                await sleep_fn(_compute_delay(attempt, retry))
                last_exc = e
                continue
            if circuit_breaker:
                circuit_breaker.record_failure()
            if isinstance(e, httpx.TimeoutException):
                raise TimeoutError(str(e)) from e
            raise
    if circuit_breaker:
        circuit_breaker.record_failure()
    raise last_exc  # type: ignore[misc]


def _sync_request_with_retry(
    client: httpx.Client,
    method: str,
    path: str,
    circuit_breaker: CircuitBreaker | None,
    retry: RetryConfig,
    sleep_fn: Callable[[float], Any],
    **kwargs: Any,
) -> dict:
    """Sync HTTP request with retry and circuit breaker, returning parsed JSON."""
    _check_circuit_breaker(circuit_breaker)

    last_exc: BaseException | None = None
    for attempt in range(retry.max_retries + 1):
        try:
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            if circuit_breaker:
                circuit_breaker.record_success()
            return response.json()
        except httpx.HTTPStatusError as e:
            if (
                e.response.status_code in retry.retryable_status_codes
                and attempt < retry.max_retries
            ):
                sleep_fn(_compute_delay(attempt, retry, dict(e.response.headers)))
                last_exc = e
                continue
            if circuit_breaker:
                circuit_breaker.record_failure()
            raise _map_http_error(e.response.status_code, _parse_error_body(e.response)) from e
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as e:
            if attempt < retry.max_retries:
                sleep_fn(_compute_delay(attempt, retry))
                last_exc = e
                continue
            if circuit_breaker:
                circuit_breaker.record_failure()
            if isinstance(e, httpx.TimeoutException):
                raise TimeoutError(str(e)) from e
            raise
    if circuit_breaker:
        circuit_breaker.record_failure()
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# _request_raw  -- return raw httpx.Response (for binary endpoints)
# ---------------------------------------------------------------------------


async def _async_request_raw_with_retry(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    circuit_breaker: CircuitBreaker | None,
    retry: RetryConfig,
    sleep_fn: Callable[[float], Any],
    **kwargs: Any,
) -> httpx.Response:
    """Async raw HTTP request with retry and circuit breaker, returning the response object."""
    _check_circuit_breaker(circuit_breaker)

    last_exc: BaseException | None = None
    for attempt in range(retry.max_retries + 1):
        try:
            response = await client.request(method, path, **kwargs)
            response.raise_for_status()
            if circuit_breaker:
                circuit_breaker.record_success()
            return response
        except (
            httpx.HTTPStatusError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        ) as e:
            if attempt < retry.max_retries:
                retry_headers = dict(e.response.headers) if isinstance(e, httpx.HTTPStatusError) else None
                await sleep_fn(_compute_delay(attempt, retry, retry_headers))
                last_exc = e
                continue
            if circuit_breaker:
                circuit_breaker.record_failure()
            if isinstance(e, httpx.HTTPStatusError):
                raise _map_http_error(e.response.status_code, _parse_error_body(e.response)) from e
            if isinstance(e, httpx.TimeoutException):
                raise TimeoutError(str(e)) from e
            raise
    if circuit_breaker:
        circuit_breaker.record_failure()
    raise last_exc  # type: ignore[misc]


def _sync_request_raw_with_retry(
    client: httpx.Client,
    method: str,
    path: str,
    circuit_breaker: CircuitBreaker | None,
    retry: RetryConfig,
    sleep_fn: Callable[[float], Any],
    **kwargs: Any,
) -> httpx.Response:
    """Sync raw HTTP request with retry and circuit breaker, returning the response object."""
    _check_circuit_breaker(circuit_breaker)

    last_exc: BaseException | None = None
    for attempt in range(retry.max_retries + 1):
        try:
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            if circuit_breaker:
                circuit_breaker.record_success()
            return response
        except (
            httpx.HTTPStatusError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
        ) as e:
            if attempt < retry.max_retries:
                retry_headers = dict(e.response.headers) if isinstance(e, httpx.HTTPStatusError) else None
                sleep_fn(_compute_delay(attempt, retry, retry_headers))
                last_exc = e
                continue
            if circuit_breaker:
                circuit_breaker.record_failure()
            if isinstance(e, httpx.HTTPStatusError):
                raise _map_http_error(e.response.status_code, _parse_error_body(e.response)) from e
            if isinstance(e, httpx.TimeoutException):
                raise TimeoutError(str(e)) from e
            raise
    if circuit_breaker:
        circuit_breaker.record_failure()
    raise last_exc  # type: ignore[misc]


def _raise_stream_error(response: httpx.Response) -> None:
    """Raise the typed SDK error for a non-2xx streaming response.

    Non-streaming calls map HTTP failures through ``_map_http_error`` (typed
    ApiError hierarchy); the streaming methods previously called
    ``response.raise_for_status()`` directly, so callers catching
    ``ApiError`` missed streaming failures (httpx.HTTPStatusError leaked).
    For an async stream use :func:`_araise_stream_error` instead — the body
    of an ``async with client.stream(...)`` response is async-only.
    """
    status = getattr(response, "status_code", None)
    if not isinstance(status, int) or status < 400:
        return
    with contextlib.suppress(Exception):
        response.read()
    raise _map_http_error(status, _parse_error_body(response))


async def _araise_stream_error(response: httpx.Response) -> None:
    """Async twin of :func:`_raise_stream_error` — awaits the error body."""
    status = getattr(response, "status_code", None)
    if not isinstance(status, int) or status < 400:
        return
    with contextlib.suppress(Exception):
        await response.aread()
    raise _map_http_error(status, _parse_error_body(response))


__all__ = [
    "RetryConfig",
    "_compute_delay",
    "_enum_value",
    "_parse_cost_headers",
    "_map_http_error",
    "_check_circuit_breaker",
    "_async_request_with_retry",
    "_sync_request_with_retry",
    "_async_request_raw_with_retry",
    "_sync_request_raw_with_retry",
    "_raise_stream_error",
    "_araise_stream_error",
]
