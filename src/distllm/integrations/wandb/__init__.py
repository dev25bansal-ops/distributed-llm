"""Re-export shim for the merged WandBIntegration.

This module provides a thin re-export of :class:`WandBIntegration` from the
standalone ``distllm-wandb`` package.  If the package is not installed,
construction raises :class:`ImportError` instead of silently swallowing
telemetry: a caller asking to log to Weights & Biases must know the
integration is absent.

Usage::

    from distllm.integrations.wandb import WandBIntegration

    tracker = WandBIntegration(project="distllm-experiment")
"""

from __future__ import annotations

from typing import Any

try:
    from distllm_wandb import WandBIntegration
except ImportError:

    class WandBIntegration:  # type: ignore[no-redef]
        """Raises ImportError on construction when distllm-wandb is absent."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
            raise ImportError(
                "distllm-wandb package is not installed. "
                "Install it with: pip install distllm-wandb"
            )


__all__ = ["WandBIntegration"]
