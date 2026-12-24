"""API layer for distributed LLM inference.

Public names are resolved on first attribute access via PEP 562
``__getattr__`` (the same pattern as :mod:`distllm.core` and
:mod:`distllm.security`).  Eagerly importing ``middleware`` and ``server``
here meant that even a bare ``import distllm.api`` executed the full server
stack — the coordinator module and its torch/transformers dependencies
(~650 MB RSS) — before any route or app was actually needed.
"""

from __future__ import annotations

import importlib

# Public name -> (module path, attribute name).
_LAZY_IMPORTS: dict[str, tuple[str, str]] = {
    "AuthMiddleware": ("distllm.api.middleware", "AuthMiddleware"),
    "app": ("distllm.api.server", "app"),
    "create_coordinator": ("distllm.api.server", "create_coordinator"),
    "main": ("distllm.api.server", "main"),
}

__all__ = list(_LAZY_IMPORTS.keys())


def __getattr__(name: str):
    if name in _LAZY_IMPORTS:
        module_path, attr_name = _LAZY_IMPORTS[name]
        module = importlib.import_module(module_path)
        attr = getattr(module, attr_name)
        # Cache on the module so subsequent access is fast.
        globals()[name] = attr
        return attr
    raise AttributeError(f"module 'distllm.api' has no attribute {name!r}")


def __dir__():
    return list(__all__)
