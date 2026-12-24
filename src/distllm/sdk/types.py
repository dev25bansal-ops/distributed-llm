"""Type definitions for the DistLLM SDK.

This module and the standalone ``sdk/src/distllm_sdk/types.py`` mirror each
other: ``distllm.sdk`` (bundled with the server wheel) and ``distllm_sdk``
(the standalone package under ``sdk/``) must stay at feature parity.  Keep
dataclass fields and error classes in sync across the two trees;
``tests/sdk/test_sdk_parity.py`` pins the shared surface.
"""

from dataclasses import dataclass, field
from typing import Any

# --- Response dataclasses (typed, lightweight) ---

@dataclass
class UsageInfo:
    """Token usage and timing information."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    tokens_per_second: float = 0.0
    estimated_cost: float = 0.0  # USD
    cost_usd: float = 0.0
    gpu_time_seconds: float = 0.0
    savings_vs_cloud_usd: float = 0.0
    ttft_ms: float = 0.0


@dataclass
class ChatMessage:
    role: str
    content: str


@dataclass
class ChatCompletionRequest:
    messages: list[ChatMessage]
    model: str = "distributed-llm"
    temperature: float = 0.7
    top_p: float = 1.0
    n: int = 1
    max_tokens: int = 256
    stream: bool = False
    stop: list[str] | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict[int, float] | None = None
    user: str | None = None
    response_format: dict | None = None
    adapter: str | None = None


@dataclass
class CompletionRequest:
    prompt: str | list[str]
    model: str = "distributed-llm"
    temperature: float = 0.7
    top_p: float = 1.0
    n: int = 1
    max_tokens: int = 256
    stream: bool = False
    stop: list[str] | None = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    logit_bias: dict[int, float] | None = None
    user: str | None = None


@dataclass
class ChatChoice:
    index: int = 0
    message: ChatMessage | None = None
    delta: str | None = None
    finish_reason: str | None = None


@dataclass
class ChatCompletionResponse:
    id: str
    model: str
    choices: list[ChatChoice]
    created: int = 0
    object: str = "chat.completion"
    usage: UsageInfo | None = None
    generation_time: float | None = None


@dataclass
class CompletionChoice:
    index: int = 0
    text: str = ""
    finish_reason: str | None = None
    tool_calls: list[dict] | None = None


@dataclass
class CompletionResponse:
    id: str
    model: str
    choices: list[CompletionChoice]
    created: int = 0
    object: str = "text_completion"
    usage: UsageInfo | None = None
    generation_time: float | None = None


@dataclass
class EmbeddingObject:
    index: int
    embedding: list[float]


@dataclass
class EmbeddingResponse:
    model: str
    data: list[EmbeddingObject]
    usage: UsageInfo | None = None


@dataclass
class ModelInfo:
    id: str
    owned_by: str = "distributed-llm"
    created: int = 0
    object: str = "model"


@dataclass
class ModelList:
    data: list[ModelInfo]
    object: str = "list"


# --- Batch API types ---
#
# Two shapes exist on the server: the OpenAI file-based shape (id, input_file_id,
# request_counts) and the DistLLM in-memory batch route's shape (batch_id,
# total_items, items, ...).  BatchJob carries the union so both routes parse.

@dataclass
class BatchItem:
    """An inline batch submission item."""
    prompt: str
    request_id: str = ""
    max_tokens: int = 128
    temperature: float = 0.7


@dataclass
class BatchItemResult:
    """Result of a single item within a background batch."""
    request_id: str = ""
    prompt: str = ""
    max_tokens: int = 0
    temperature: float = 0.0
    status: str = ""
    result: Any = None
    error: str | None = None
    cost: float = 0.0
    started_at: float | None = None
    completed_at: float | None = None


@dataclass
class BatchJob:
    id: str
    status: str  # validating, in_progress, finalizing, completed, failed, cancelled, pending, running, partially_completed
    input_file_id: str = ""
    created_at: int | float = 0
    completed_at: int | float | None = None
    output_file_id: str | None = None
    error_file_id: str | None = None
    request_counts: dict[str, int] | None = None
    total_items: int = 0
    message: str = ""
    pending: int = 0
    running: int = 0
    completed: int = 0
    failed: int = 0
    timed_out: int = 0
    cancelled: int = 0
    total_cost: float = 0.0
    items: list[BatchItemResult] = field(default_factory=list)

    @property
    def batch_id(self) -> str:
        return self.id


@dataclass
class BatchCancelResult:
    batch_id: str
    status: str
    cancelled_items: int = 0
    message: str = ""


@dataclass
class BatchList:
    data: list[BatchJob]


# --- Audio types ---

@dataclass
class TranscriptionResponse:
    text: str
    language: str | None = None
    duration: float | None = None
    words: list[dict[str, Any]] | None = None


@dataclass
class SpeechResponse:
    content: bytes
    content_type: str = "audio/mpeg"


# --- Image types ---

@dataclass
class ImageObject:
    url: str | None = None
    b64_json: str | None = None
    revised_prompt: str | None = None


@dataclass
class ImageGenerationResponse:
    created: int
    data: list[ImageObject]


# --- Moderation types ---

@dataclass
class ModerationResult:
    flagged: bool
    categories: dict[str, bool]
    category_scores: dict[str, float]


@dataclass
class ModerationResponse:
    id: str
    model: str
    results: list[ModerationResult]


# --- File types ---

@dataclass
class FileInfo:
    id: str
    filename: str
    purpose: str
    bytes: int
    created_at: int


# --- Fine-tuning types ---

@dataclass
class FineTuningJob:
    id: str
    status: str
    model: str
    training_file: str
    created_at: int
    finished_at: int | None = None
    result_file: str | None = None
    error: str | None = None


# --- SDK Exception Classes ---

class ApiError(Exception):
    """Base exception for API errors."""
    def __init__(self, message: str, status_code: int = 500, error_type: str = "api_error", request_id: str | None = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_type = error_type
        self.request_id = request_id


class AuthenticationError(ApiError):
    """Raised when API key is invalid or missing."""
    def __init__(self, message: str = "Authentication failed", request_id: str | None = None):
        super().__init__(message, status_code=401, error_type="authentication_error", request_id=request_id)


class RateLimitError(ApiError):
    """Raised when rate limit is exceeded."""
    def __init__(self, message: str = "Rate limit exceeded", retry_after: float | None = None, request_id: str | None = None):
        super().__init__(message, status_code=429, error_type="rate_limit_error", request_id=request_id)
        self.retry_after = retry_after


class TimeoutError_(ApiError):
    """Raised when a request times out."""
    def __init__(self, message: str = "Request timed out", request_id: str | None = None):
        super().__init__(message, status_code=504, error_type="timeout_error", request_id=request_id)


# The standalone distllm_sdk package exposes this class as ``TimeoutError``
# (its module does not shadow the builtin because it is re-exported from
# ``distllm_sdk.errors``).  Bundled ``distllm.sdk`` exposes the same class
# under both names so the two trees share one error vocabulary.
TimeoutError = TimeoutError_


class ModelNotFoundError(ApiError):
    """Raised when the requested model does not exist."""
    def __init__(self, model: str, request_id: str | None = None):
        super().__init__(
            f"Model '{model}' not found",
            status_code=404,
            error_type="model_not_found",
            request_id=request_id,
        )
        self.model = model


class ServiceUnavailableError(ApiError):
    """Raised when the cluster is temporarily unavailable."""
    def __init__(self, message: str = "Service unavailable", retry_after: float | None = None, request_id: str | None = None):
        super().__init__(message, status_code=503, error_type="service_unavailable", request_id=request_id)
        self.retry_after = retry_after


class InvalidRequestError(ApiError):
    """Raised for malformed or rejected requests."""
    def __init__(self, message: str = "Invalid request", param: str | None = None, request_id: str | None = None):
        super().__init__(message, status_code=400, error_type="invalid_request_error", request_id=request_id)
        self.param = param


class UnsupportedEndpointError(ApiError):
    """Raised by SDK methods whose endpoint this server does not serve.

    The client mirrors the OpenAI surface, which includes audio, image and
    moderation routes. A DistLLM cluster does not expose all of them:
    moderation is enforced inline by ContentModerationMiddleware rather than at
    /v1/moderations, and there is no audio or image subsystem. Calling those
    methods used to send the request and surface a bare 404; this makes the
    reason explicit before the round trip.
    """
    def __init__(self, method: str, endpoint: str, reason: str = "", request_id: str | None = None):
        detail = f"{method}() targets {endpoint}, which this server does not expose"
        if reason:
            detail += f": {reason}"
        super().__init__(detail, status_code=501, error_type="unsupported_endpoint", request_id=request_id)
        self.endpoint = endpoint


# --- Usage tracking ---

@dataclass
class CallStats:
    """Per-call statistics."""
    endpoint: str
    latency: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    status_code: int = 200


@dataclass
class ClientStats:
    """Aggregate client statistics."""
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency: float = 0.0
    errors: int = 0
    call_log: list[CallStats] = field(default_factory=list)

    @property
    def tokens_per_second(self) -> float:
        if self.total_latency > 0:
            return self.total_completion_tokens / self.total_latency
        return 0.0

    @property
    def avg_latency(self) -> float:
        if self.total_calls > 0:
            return self.total_latency / self.total_calls
        return 0.0

    def estimate_cost(
        self,
        price_per_million_input: float = 0.50,
        price_per_million_output: float = 1.50,
    ) -> float:
        """Estimate cost in USD based on token usage."""
        input_cost = (self.total_prompt_tokens / 1_000_000) * price_per_million_input
        output_cost = (self.total_completion_tokens / 1_000_000) * price_per_million_output
        return input_cost + output_cost
