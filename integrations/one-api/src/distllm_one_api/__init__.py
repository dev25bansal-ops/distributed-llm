"""DistLLM one-api provider — register DistLLM as a provider in one-api.

Usage::

    from distllm_one_api import DistLLMProviderConfig

    config = DistLLMProviderConfig(
        base_url="http://localhost:8000/v1",
        api_key="sk-...",
    )
    config.apply()

``apply()`` has two explicit modes:

* **Auto-register** — when ``DISTLLM_ONEAPI_ADMIN_URL`` is set (or
  ``admin_url`` is passed), the config is POSTed to one-api's
  ``/api/channel`` admin endpoint.  An HTTP error or non-2xx status raises
  :class:`OneApiRegistrationError`; failures are never swallowed.
* **Manual** — when no admin URL is configured, the config JSON is printed
  for manual application in one-api's UI.  This is the only path that prints
  instead of registering.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DistLLMProviderConfig",
    "OneApiRegistrationError",
    "apply_config",
]


class OneApiRegistrationError(RuntimeError):
    """Raised when auto-registration with one-api fails.

    Covers transport errors (connection refused, timeout), missing ``httpx``,
    and non-2xx responses from the one-api admin API.
    """


@dataclass
class DistLLMProviderConfig:
    """Configuration for the DistLLM one-api provider.

    Args:
        name: Provider name as registered in one-api.
        base_url: DistLLM API base URL.
        api_key: API key for authentication.
        models: List of model names to advertise. Auto-detects if empty.
        priority: Provider priority (lower = preferred).
        retry_count: Number of retries on failure.
        cooldown_seconds: Cooldown after failure before retrying.
        admin_url: one-api admin base URL (defaults to the
            ``DISTLLM_ONEAPI_ADMIN_URL`` environment variable). When empty,
            ``apply()`` prints the config for manual setup instead of
            registering.
        admin_token: one-api admin access token, sent as
            ``Authorization: Bearer <token>`` (defaults to
            ``DISTLLM_ONEAPI_ADMIN_TOKEN``).
    """

    name: str = "distllm"
    base_url: str = ""
    api_key: str = ""
    models: list[str] = field(default_factory=lambda: ["distributed-llm"])
    priority: int = 10
    retry_count: int = 2
    cooldown_seconds: int = 30
    admin_url: str = ""
    admin_token: str = ""

    def __post_init__(self) -> None:
        self.base_url = self.base_url or os.environ.get(
            "DISTLLM_ONEAPI_BASE_URL", "http://localhost:8000/v1"
        )
        self.api_key = self.api_key or os.environ.get("DISTLLM_ONEAPI_API_KEY", "")
        self.admin_url = self.admin_url or os.environ.get("DISTLLM_ONEAPI_ADMIN_URL", "")
        self.admin_token = self.admin_token or os.environ.get(
            "DISTLLM_ONEAPI_ADMIN_TOKEN", ""
        )

        models_env = os.environ.get("DISTLLM_ONEAPI_MODELS", "")
        if models_env and not self.models:
            self.models = [m.strip() for m in models_env.split(",") if m.strip()]

    def to_oneapi_config(self) -> dict[str, Any]:
        """Convert to a one-api channel configuration dict.

        Returns a dict that can be applied to one-api's provider/channel config.
        Admin credentials (``admin_token``) are deliberately not included.
        """
        return {
            "name": self.name,
            "base_url": self.base_url,
            "api_key": self.api_key,
            "models": self.models,
            "priority": self.priority,
            "retry_count": self.retry_count,
            "cooldown_seconds": self.cooldown_seconds,
        }

    def apply(self) -> None:
        """Apply this config to one-api.

        With an admin URL configured, POSTs the channel config to
        ``{admin_url}/api/channel`` and raises :class:`OneApiRegistrationError`
        on any HTTP failure or non-2xx response.

        Without an admin URL, prints the config JSON for manual setup in
        one-api's UI and returns.
        """
        import json

        config = self.to_oneapi_config()

        if not self.admin_url:
            # Documented manual mode: no admin URL configured.
            print("No DISTLLM_ONEAPI_ADMIN_URL configured; apply this configuration to one-api manually:")
            print(json.dumps(config, indent=2))
            print("\nOr set DISTLLM_ONEAPI_ADMIN_URL (and DISTLLM_ONEAPI_ADMIN_TOKEN) to auto-register.")
            return

        try:
            import httpx
        except ImportError as exc:
            raise OneApiRegistrationError(
                "httpx is required for one-api auto-registration. "
                "Install it with: pip install httpx"
            ) from exc

        headers: dict[str, str] = {}
        if self.admin_token:
            headers["Authorization"] = f"Bearer {self.admin_token}"

        url = f"{self.admin_url.rstrip('/')}/api/channel"
        try:
            resp = httpx.post(
                url,
                json=config,
                headers=headers,
                timeout=10.0,
            )
        except httpx.HTTPError as exc:
            raise OneApiRegistrationError(
                f"one-api registration to {url} failed: {exc}"
            ) from exc

        if resp.status_code not in (200, 201):
            raise OneApiRegistrationError(
                f"one-api registration returned HTTP {resp.status_code}: {resp.text}"
            )


def apply_config(**kwargs: Any) -> None:
    """Convenience: create and apply a provider config in one call.

    Usage::

        from distllm_one_api import apply_config

        apply_config(base_url="http://localhost:8000/v1", api_key="sk-...")
    """
    config = DistLLMProviderConfig(**kwargs)
    config.apply()
