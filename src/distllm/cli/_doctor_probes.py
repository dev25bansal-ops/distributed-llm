"""Shared low-level probes for the two doctor entry points.

``distllm system doctor`` (``doctor.py``) and ``distllm-cli doctor``
(``cli_doctor.py``) are intentionally different reports: the system doctor
is the richer, per-GPU/per-port diagnostic, while the CLI doctor is a
compact local-environment checklist. What they genuinely share is the
handful of primitives underneath — importing torch without assuming it
exists, asking whether CUDA is visible, probing a TCP port, measuring
free disk, and reading a distribution version without importing the
package. Those primitives live here so a fix (timeouts, exception
handling, socket cleanup) lands once instead of twice.

Callers keep their own thresholds, messages, and status mapping. This
module returns raw facts only and renders nothing.
"""

from __future__ import annotations

import shutil
import socket
from typing import Any


def try_import_torch() -> Any | None:
    """Return the imported ``torch`` module, or ``None`` if unavailable."""
    try:
        import torch

        return torch
    except ImportError:
        return None


def torch_cuda_available(torch: Any) -> bool:
    """Whether an imported torch module reports a visible CUDA device."""
    return bool(torch.cuda.is_available())


def cuda_device_count(torch: Any) -> int:
    """Number of CUDA devices visible to an imported torch module."""
    return int(torch.cuda.device_count())


def is_cpu_only_build(torch_version: str) -> bool:
    """Whether a torch version string denotes the CPU-only wheel (``+cpu``)."""
    return "+cpu" in torch_version


def mps_available(torch: Any) -> bool:
    """Whether an imported torch module reports a Metal (MPS) device."""
    return hasattr(torch.backends, "mps") and bool(torch.backends.mps.is_available())


def max_free_gpu_memory_gb(torch: Any) -> float:
    """Largest free memory (GB) across CUDA devices, via ``mem_get_info``."""
    free_gb = 0.0
    for i in range(cuda_device_count(torch)):
        free, _total = torch.cuda.mem_get_info(i)
        free_gb = max(free_gb, free / 1e9)
    return free_gb


def total_gpu_memory_gb(torch: Any) -> float:
    """Summed total memory (GB) across CUDA devices, via device properties."""
    return sum(
        torch.cuda.get_device_properties(i).total_memory / 1e9
        for i in range(cuda_device_count(torch))
    )


def port_is_listening(
    port: int, host: str = "127.0.0.1", timeout: float = 0.5
) -> bool:
    """Whether a TCP connection to ``host:port`` succeeds within ``timeout``."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        return sock.connect_ex((host, port)) == 0
    finally:
        sock.close()


def free_disk_gb(path: str = ".") -> float:
    """Free disk space in GB (decimal) at ``path``."""
    return shutil.disk_usage(path).free / 1e9


def installed_version(pkg: str) -> str | None:
    """Installed distribution version, without importing the package.

    A cold ``import transformers`` / ``import bitsandbytes`` loads native
    CUDA libraries and costs 30-120s under load. Checks that only ask
    whether a package is installed can read the distribution metadata
    instead — faster, and safely inside any timeout budget.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def version_at_least(installed: str, minimum: str) -> bool | None:
    """Whether ``installed`` >= ``minimum``; ``None`` if either is unparseable."""
    from packaging.version import InvalidVersion, Version

    try:
        return Version(installed) >= Version(minimum)
    except InvalidVersion:
        return None
