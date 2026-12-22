"""DistLLM SDK - Python client for Distributed LLM API.

Mirrors the standalone ``distllm_sdk`` package (``sdk/src/distllm_sdk``):
both trees must export the same public surface.  ``timeout`` is exposed as
``TimeoutError`` (parity with distllm_sdk) and ``TimeoutError_`` (kept for
backwards compatibility with the earlier bundled-only spelling).
"""

from distllm import __version__ as __version__
from distllm.sdk.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitBreakerError,
    CircuitState,
)
from distllm.sdk.client import DistLLMClient, DistLLMClientSync, PoolConfig, RetryConfig
from distllm.sdk.types import (
    ApiError,
    AuthenticationError,
    BatchCancelResult,
    BatchItem,
    BatchItemResult,
    BatchJob,
    BatchList,
    CallStats,
    ChatChoice,
    ChatCompletionResponse,
    ChatMessage,
    ClientStats,
    CompletionChoice,
    CompletionResponse,
    EmbeddingObject,
    EmbeddingResponse,
    FileInfo,
    FineTuningJob,
    ImageGenerationResponse,
    ImageObject,
    InvalidRequestError,
    ModelInfo,
    ModelList,
    ModelNotFoundError,
    ModerationResponse,
    ModerationResult,
    RateLimitError,
    ServiceUnavailableError,
    SpeechResponse,
    TimeoutError,
    TimeoutError_,
    TranscriptionResponse,
    UnsupportedEndpointError,
    UsageInfo,
)

__all__ = [
    "__version__",
    # Clients
    "DistLLMClient",
    "DistLLMClientSync",
    "RetryConfig",
    "PoolConfig",
    # Circuit breaker
    "CircuitBreaker",
    "CircuitBreakerConfig",
    "CircuitBreakerError",
    "CircuitState",
    # Chat / Completion
    "ChatCompletionResponse",
    "ChatMessage",
    "ChatChoice",
    "CompletionResponse",
    "CompletionChoice",
    # Models
    "ModelInfo",
    "ModelList",
    # Embeddings
    "EmbeddingResponse",
    "EmbeddingObject",
    # Batch
    "BatchItem",
    "BatchItemResult",
    "BatchJob",
    "BatchCancelResult",
    "BatchList",
    # Audio
    "TranscriptionResponse",
    "SpeechResponse",
    # Images
    "ImageGenerationResponse",
    "ImageObject",
    # Moderations
    "ModerationResponse",
    "ModerationResult",
    # Files
    "FileInfo",
    # Fine-tuning
    "FineTuningJob",
    # Usage tracking
    "UsageInfo",
    "ClientStats",
    "CallStats",
    # Error types
    "ApiError",
    "AuthenticationError",
    "RateLimitError",
    "TimeoutError",
    "TimeoutError_",
    "ModelNotFoundError",
    "ServiceUnavailableError",
    "InvalidRequestError",
    "UnsupportedEndpointError",
]
