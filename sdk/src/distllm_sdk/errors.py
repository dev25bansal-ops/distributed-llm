"""Exception hierarchy for the standalone ``distllm_sdk`` package.

The classes are defined in :mod:`distllm_sdk.types` — the same module that
holds :class:`ApiError` and the response dataclasses — so that ``distllm_sdk``
mirrors ``distllm.sdk.types`` (bundled).  This module re-exports them for
backwards compatibility with code that does ``from distllm_sdk.errors import
AuthenticationError``.
"""

from distllm_sdk.types import (
    ApiError,
    AuthenticationError,
    InvalidRequestError,
    ModelNotFoundError,
    RateLimitError,
    ServiceUnavailableError,
    TimeoutError,
    UnsupportedEndpointError,
)

__all__ = [
    "ApiError",
    "AuthenticationError",
    "InvalidRequestError",
    "ModelNotFoundError",
    "RateLimitError",
    "ServiceUnavailableError",
    "TimeoutError",
    "UnsupportedEndpointError",
]
