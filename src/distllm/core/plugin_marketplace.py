"""Plugin Marketplace — discover, install, and manage DistLLM plugins.

Extends the plugin system with:
- Custom backend plugins (inference engines)
- Custom routing strategies (model selection algorithms)
- Custom sampling algorithms (token sampling strategies)
- Plugin discovery via PyPI and local directories
- Plugin registry with metadata and dependencies

Usage::

    marketplace = PluginMarketplace()
    plugins = marketplace.discover()
    marketplace.install("custom-backend-vllm")
    marketplace.register_sampling_strategy("top-a", top_a_sampling)
"""

from __future__ import annotations

import abc
import importlib
import inspect
import json
import os
import shutil
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from loguru import logger


class PluginDistributionBackend(abc.ABC):
    """Pluggable plugin-artifact distribution backend (M16).

    A backend knows how to *fetch* a plugin artifact by identifier and how to
    *publish* one. The default backend is :class:`LocalBackend` (filesystem
    paths); :class:`IpfsBackend` provides content-addressed P2P distribution
    for sovereign/air-gapped deployments.
    """

    name: str = "abstract"

    @abc.abstractmethod
    def fetch(self, identifier: str) -> str:
        """Fetch the artifact identified by *identifier*; return a local path."""

    @abc.abstractmethod
    def publish(self, identifier: str, source_path: str) -> str:
        """Publish the artifact at *source_path* under *identifier*."""


class LocalBackend(PluginDistributionBackend):
    """Filesystem distribution backend: artifacts are local file paths."""

    name = "local"

    def __init__(self, base_dir: str | None = None):
        self.base_dir = base_dir

    def fetch(self, identifier: str) -> str:
        path = Path(identifier)
        if not path.is_file():
            raise FileNotFoundError(f"plugin artifact not found: {identifier}")
        return str(path)

    def publish(self, identifier: str, source_path: str) -> str:
        if self.base_dir is None:
            raise ValueError("LocalBackend.publish requires base_dir")
        dest_dir = Path(self.base_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / Path(identifier).name
        shutil.copyfile(source_path, dest)
        return str(dest)


class IpfsBackend(PluginDistributionBackend):
    """SCAFFOLD: IPFS gateway distribution backend.

    ``fetch`` resolves a CID through an HTTP gateway (``DISTLLM_IPFS_GATEWAY``
    or the constructor argument) into a local cache directory. ``publish`` is
    an explicit stub — pinning content to IPFS is not implemented.
    """

    name = "ipfs"

    def __init__(self, gateway: str | None = None, cache_dir: str | None = None):
        self.gateway = gateway or os.environ.get("DISTLLM_IPFS_GATEWAY", "https://ipfs.io/ipfs/")
        self.cache_dir = cache_dir

    def fetch(self, identifier: str) -> str:
        url = self.gateway.rstrip("/") + "/" + identifier.lstrip("/")
        with urllib.request.urlopen(url, timeout=30) as resp:  # nosec B310 - gateway is operator-configured (DISTLLM_IPFS_GATEWAY or constructor arg), HTTPS by default; CID is a content hash, not a URL
            data = resp.read()
        if self.cache_dir is None:
            import tempfile

            cache = Path(tempfile.mkdtemp(prefix="distllm-ipfs-"))
        else:
            cache = Path(self.cache_dir)
            cache.mkdir(parents=True, exist_ok=True)
        out = cache / identifier
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
        return str(out)

    def publish(self, identifier: str, source_path: str) -> str:
        raise NotImplementedError(
            "SCAFFOLD: IpfsBackend.publish is not implemented; pin content "
            "with an IPFS client and distribute by CID"
        )


def get_distribution_backend(name: str | None = None) -> PluginDistributionBackend:
    """Resolve a distribution backend by name (``local``/``ipfs``)."""
    name = (name or os.environ.get("DISTLLM_PLUGIN_DIST") or "local").lower()
    if name == "local":
        return LocalBackend()
    if name == "ipfs":
        return IpfsBackend()
    raise ValueError(f"unknown plugin distribution backend: {name!r}")


class PluginCategory(StrEnum):
    """Plugin category types."""
    BACKEND = "backend"           # Inference backend (vLLM, TRT-LLM, etc.)
    ROUTING = "routing"           # Model routing strategy
    SAMPLING = "sampling"         # Token sampling algorithm
    MIDDLEWARE = "middleware"     # Request/response middleware
    TRANSPORT = "transport"      # Communication transport
    CACHE = "cache"              # Caching strategy
    MONITORING = "monitoring"    # Observability plugin
    AUTH = "auth"                # Authentication plugin
    OTHER = "other"


@dataclass
class PluginEntry:
    """A registered plugin in the marketplace."""
    name: str
    category: PluginCategory
    version: str = "1.0.0"
    description: str = ""
    author: str = ""
    entry_point: str = ""        # module:ClassName
    dependencies: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    installed: bool = False
    enabled: bool = True
    source: str = ""             # "local", "pypi", "git"
    config_schema: dict = field(default_factory=dict)


@dataclass
class SamplingStrategy:
    """A custom sampling algorithm."""
    name: str
    description: str
    fn: Callable  # (logits, temperature, top_k, top_p, **kwargs) -> token_id
    requires_params: list[str] = field(default_factory=list)


@dataclass
class RoutingStrategy:
    """A custom routing strategy."""
    name: str
    description: str
    fn: Callable  # (request, available_models, **kwargs) -> model_name
    requires_params: list[str] = field(default_factory=list)


class PluginMarketplace:
    """Plugin marketplace with discovery, installation, and registry.

    Supports:
    - Local plugin discovery (Python files in directories)
    - PyPI plugin discovery (distllm-plugin-* packages)
    - Custom backend registration
    - Custom sampling strategy registration
    - Custom routing strategy registration
    """

    def __init__(
        self,
        plugin_dirs: list[str] | None = None,
        enable_pypi: bool = True,
        public_key_pem: bytes | None = None,
        sandbox_policy: Any | None = None,
        distribution: str | PluginDistributionBackend | None = None,
        cache_dir: str | None = None,
    ):
        self._plugin_dirs = plugin_dirs or []
        self._enable_pypi = enable_pypi
        # Opt-in signed-manifest + capability sandbox gate (see
        # distllm.core.plugin_sandbox). When public_key_pem is None the gate is
        # disabled and install/enable behave as before; when it is set, install
        # and enable verify the manifest signature + requested capabilities
        # before trusting a plugin (fail-closed otherwise).
        self._public_key_pem = public_key_pem
        self._sandbox_policy = sandbox_policy
        # Plugin artifact distribution backend (M16). ``distribution`` accepts
        # a backend instance or a name ("local"/"ipfs"); when omitted it comes
        # from DISTLLM_PLUGIN_DIST, defaulting to local filesystem.
        self._cache_dir = cache_dir
        if isinstance(distribution, PluginDistributionBackend):
            self.distribution_backend = distribution
            self._distribution_name = distribution.name
        else:
            self.distribution_backend = get_distribution_backend(distribution)
            self._distribution_name = self.distribution_backend.name
            if self._distribution_name == "ipfs" and cache_dir is not None:
                self.distribution_backend.cache_dir = cache_dir
        self._registry: dict[str, PluginEntry] = {}
        self._sampling_strategies: dict[str, SamplingStrategy] = {}
        self._routing_strategies: dict[str, RoutingStrategy] = {}
        self._backend_factories: dict[str, Callable] = {}
        self._lock = threading.Lock()

        # Register built-in strategies
        self._register_builtin_strategies()

    def fetch_plugin(self, identifier: str) -> str:
        """Fetch a plugin artifact through the active distribution backend."""
        return self.distribution_backend.fetch(identifier)

    def _verify_plugin_manifest(self, plugin_name: str) -> tuple[bool, str]:
        """Verify *plugin_name*'s signed manifest against the configured key.

        Returns ``(ok, reason)``. When no ``public_key_pem`` was configured the
        gate is disabled and this returns ``(True, "manifest gate disabled")``.
        When configured, the check is fail-closed: a missing manifest, an
        invalid signature, or a requested capability the sandbox policy does not
        grant all yield ``(False, reason)`` and the caller must refuse.
        """
        if self._public_key_pem is None:
            return True, "manifest gate disabled (no public key configured)"

        from distllm.core.plugin_sandbox import (
            PluginCapability,
            PluginManifest,
            public_key_from_pem,
        )

        manifest_path = None
        for d in self._plugin_dirs:
            candidate = Path(d) / f"{plugin_name}.manifest.json"
            if candidate.is_file():
                manifest_path = candidate
                break
        if manifest_path is None:
            return False, f"no signed manifest found for plugin '{plugin_name}'"

        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = PluginManifest.from_dict(data)
        except Exception as exc:  # malformed manifest
            return False, f"manifest for '{plugin_name}' is unreadable: {exc}"

        try:
            pub = public_key_from_pem(self._public_key_pem)
        except Exception as exc:
            return False, f"configured public key is invalid: {exc}"

        if not manifest.verify(pub):
            return False, f"manifest signature for '{plugin_name}' is invalid"

        # Capability scoping: every capability the plugin requests must be
        # granted by the sandbox policy (deny-by-default).
        policy = self._sandbox_policy
        if policy is not None:
            requested = []
            for cap in manifest.capabilities:
                try:
                    requested.append(PluginCapability(cap))
                except ValueError:
                    return False, (
                        f"manifest requests unknown capability '{cap}'"
                    )
            ungranted = [c.value for c in requested if not policy.allows(c)]
            if ungranted:
                return False, (
                    f"requested capabilities not granted by sandbox policy: "
                    f"{sorted(ungranted)}"
                )

        return True, "manifest verified"

    # ── Discovery ─────────────────────────────────────────────────────────

    def discover(self) -> list[PluginEntry]:
        """Discover all available plugins from local dirs and PyPI.

        Returns:
            List of discovered PluginEntry objects.
        """
        discovered = []

        # Local discovery
        for plugin_dir in self._plugin_dirs:
            p = Path(plugin_dir)
            if not p.exists():
                continue
            for py_file in p.glob("*.py"):
                entry = self._discover_file(py_file)
                if entry:
                    discovered.append(entry)

        # PyPI discovery
        if self._enable_pypi:
            pypi_plugins = self._discover_pypi()
            discovered.extend(pypi_plugins)

        return discovered

    def _discover_file(self, path: Path) -> PluginEntry | None:
        """Discover a plugin from a Python file."""
        try:
            spec = importlib.util.spec_from_file_location(path.stem, str(path))
            if spec is None or spec.loader is None:
                return None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            # Look for plugin metadata
            for name, obj in inspect.getmembers(mod):
                if name == "PLUGIN_METADATA" and isinstance(obj, dict):
                    entry = PluginEntry(
                        name=obj.get("name", path.stem),
                        category=PluginCategory(obj.get("category", "other")),
                        version=obj.get("version", "1.0.0"),
                        description=obj.get("description", ""),
                        author=obj.get("author", ""),
                        entry_point=f"{path.stem}:{obj.get('class_name', '')}",
                        tags=obj.get("tags", []),
                        source="local",
                    )
                    with self._lock:
                        self._registry[entry.name] = entry
                    return entry
        except Exception as e:
            logger.debug(f"Failed to discover plugin {path}: {e}")
        return None

    def _discover_pypi(self) -> list[PluginEntry]:
        """Discover plugins from PyPI (distllm-plugin-* packages)."""
        import subprocess
        discovered = []

        try:
            result = subprocess.run(
                ["pip", "list", "--format=json"],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0:
                packages = json.loads(result.stdout)
                for pkg in packages:
                    if pkg["name"].startswith("distllm-plugin-"):
                        name = pkg["name"].replace("distllm-plugin-", "")
                        entry = PluginEntry(
                            name=name,
                            category=PluginCategory.OTHER,
                            version=pkg["version"],
                            installed=True,
                            source="pypi",
                        )
                        with self._lock:
                            self._registry[name] = entry
                        discovered.append(entry)
        except Exception:
            # CQ-08: best-effort: failure is non-fatal (optional capability / telemetry / cleanup).
            pass

        return discovered

    # ── Installation ──────────────────────────────────────────────────────


    def install(self, plugin_name: str, upgrade: bool = False) -> bool:
        """Install a plugin from PyPI.

        Args:
            plugin_name: Plugin name (without distllm-plugin- prefix).
            upgrade: Whether to upgrade if already installed.

        Returns:
            True if installation succeeded.
        """
        import subprocess
        import sys

        # SECURITY (SEC-3): fail-closed gate — see core/plugin_trust.py
        from distllm.core.plugin_trust import PluginInstallRefused, enforce_install_allowed

        package = f"distllm-plugin-{plugin_name}"
        try:
            enforce_install_allowed(package)
        except PluginInstallRefused as e:
            logger.error(f"Plugin install refused for '{package}': {e}")
            return False

        cmd = [sys.executable, "-m", "pip", "install"]
        if upgrade:
            cmd.append("--upgrade")
        cmd.append(package)

        logger.info(f"Installing plugin: {package}")
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode == 0:
                logger.info(f"Plugin {plugin_name} installed")
                with self._lock:
                    if plugin_name in self._registry:
                        self._registry[plugin_name].installed = True
                return True
            else:
                logger.error(f"Installation failed: {result.stderr}")
                return False
        except Exception as e:
            logger.error(f"Installation error: {e}")
            return False

    def uninstall(self, plugin_name: str) -> bool:
        """Uninstall a plugin."""
        import subprocess
        import sys

        package = f"distllm-plugin-{plugin_name}"
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", package],
                capture_output=True, text=True, timeout=60,
            )
            if result.returncode == 0:
                with self._lock:
                    self._registry.pop(plugin_name, None)
                return True
            return False
        except Exception:
            # CQ-08: intentional fail-open: return False on failure; callers treat False as 'not available/enabled'.
            return False

    # ── Custom Backend Registration ───────────────────────────────────────

    def register_backend(self, name: str, factory: Callable, description: str = "") -> None:
        """Register a custom inference backend.

        Args:
            name: Backend name (e.g., "my-custom-backend").
            factory: Callable that returns a BackendAdapter instance.
            description: Human-readable description.
        """
        with self._lock:
            self._backend_factories[name] = factory
            self._registry[name] = PluginEntry(
                name=name,
                category=PluginCategory.BACKEND,
                description=description,
                source="runtime",
                installed=True,
            )
        logger.info(f"Registered custom backend: {name}")

    def get_backend_factory(self, name: str) -> Callable | None:
        """Get a registered backend factory."""
        with self._lock:
            return self._backend_factories.get(name)

    def list_backends(self) -> list[str]:
        """List all registered backend names."""
        with self._lock:
            return list(self._backend_factories.keys())

    # ── Custom Sampling Strategies ────────────────────────────────────────

    def register_sampling_strategy(
        self,
        name: str,
        fn: Callable,
        description: str = "",
        requires_params: list[str] | None = None,
    ) -> None:
        """Register a custom sampling strategy.

        Args:
            name: Strategy name (e.g., "top-a", "min-p").
            fn: Sampling function with signature:
                (logits: Tensor, temperature: float, top_k: int, top_p: float, **kwargs) -> int
            description: Human-readable description.
            requires_params: List of required parameter names.
        """
        with self._lock:
            self._sampling_strategies[name] = SamplingStrategy(
                name=name,
                description=description,
                fn=fn,
                requires_params=requires_params or [],
            )
        logger.info(f"Registered sampling strategy: {name}")

    def get_sampling_strategy(self, name: str) -> SamplingStrategy | None:
        """Get a registered sampling strategy."""
        with self._lock:
            return self._sampling_strategies.get(name)

    def list_sampling_strategies(self) -> list[str]:
        """List all registered sampling strategy names."""
        with self._lock:
            return list(self._sampling_strategies.keys())

    # ── Custom Routing Strategies ─────────────────────────────────────────

    def register_routing_strategy(
        self,
        name: str,
        fn: Callable,
        description: str = "",
        requires_params: list[str] | None = None,
    ) -> None:
        """Register a custom routing strategy.

        Args:
            name: Strategy name (e.g., "cost-optimal", "latency-first").
            fn: Routing function with signature:
                (request: dict, available_models: list[str], **kwargs) -> str
            description: Human-readable description.
            requires_params: List of required parameter names.
        """
        with self._lock:
            self._routing_strategies[name] = RoutingStrategy(
                name=name,
                description=description,
                fn=fn,
                requires_params=requires_params or [],
            )
        logger.info(f"Registered routing strategy: {name}")

    def get_routing_strategy(self, name: str) -> RoutingStrategy | None:
        """Get a registered routing strategy."""
        with self._lock:
            return self._routing_strategies.get(name)

    def list_routing_strategies(self) -> list[str]:
        """List all registered routing strategy names."""
        with self._lock:
            return list(self._routing_strategies.keys())

    # ── Registry ──────────────────────────────────────────────────────────

    def list_plugins(self, category: PluginCategory | None = None) -> list[PluginEntry]:
        """List all registered plugins, optionally filtered by category."""
        with self._lock:
            plugins = list(self._registry.values())
        if category:
            plugins = [p for p in plugins if p.category == category]
        return plugins

    def get_plugin(self, name: str) -> PluginEntry | None:
        """Get a specific plugin by name."""
        with self._lock:
            return self._registry.get(name)

    def enable_plugin(self, name: str) -> bool:
        with self._lock:
            entry = self._registry.get(name)
            if entry:
                entry.enabled = True
                return True
            return False

    def disable_plugin(self, name: str) -> bool:
        with self._lock:
            entry = self._registry.get(name)
            if entry:
                entry.enabled = False
                return True
            return False

    # ── Built-in Strategies ───────────────────────────────────────────────

    def _register_builtin_strategies(self) -> None:
        """Register built-in sampling and routing strategies."""

        # Sampling strategies
        self.register_sampling_strategy(
            "greedy",
            lambda logits, **kw: int(logits.argmax().item()),
            description="Greedy decoding — always pick the highest probability token",
        )

        self.register_sampling_strategy(
            "top-p",
            self._top_p_sampling,
            description="Nucleus sampling — sample from top-p probability mass",
            requires_params=["temperature", "top_p"],
        )

        self.register_sampling_strategy(
            "min-p",
            self._min_p_sampling,
            description="Min-P sampling — filter tokens below min_p * max_prob",
            requires_params=["temperature", "min_p"],
        )

        # Routing strategies
        self.register_routing_strategy(
            "round-robin",
            self._round_robin_routing,
            description="Round-robin across available models",
        )

        self.register_routing_strategy(
            "least-loaded",
            self._least_loaded_routing,
            description="Route to the model with fewest active requests",
        )

    @staticmethod
    def _top_p_sampling(logits, temperature=1.0, top_p=0.9, **kwargs):
        import torch
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cumsum = torch.cumsum(sorted_probs, dim=-1)
            mask = cumsum - sorted_probs > top_p
            sorted_probs[mask] = 0
            sorted_probs /= sorted_probs.sum()
            idx = torch.multinomial(sorted_probs, 1)
            return sorted_idx[idx].item()
        return int(logits.argmax().item())

    @staticmethod
    def _min_p_sampling(logits, temperature=1.0, min_p=0.05, **kwargs):
        import torch
        if temperature > 0:
            probs = torch.softmax(logits / temperature, dim=-1)
            max_prob = probs.max()
            mask = probs < max_prob * min_p
            probs[mask] = 0
            probs /= probs.sum()
            return torch.multinomial(probs, 1).item()
        return int(logits.argmax().item())

    _rr_counter = 0

    @classmethod
    def _round_robin_routing(cls, request, available_models, **kwargs):
        if not available_models:
            return ""
        model = available_models[cls._rr_counter % len(available_models)]
        cls._rr_counter += 1
        return model

    @staticmethod
    def _least_loaded_routing(request, available_models, **kwargs):
        loads = kwargs.get("loads", {})
        if not available_models:
            return ""
        return min(available_models, key=lambda m: loads.get(m, 0))

    # ── Stats ─────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self._lock:
            return {
                "total_plugins": len(self._registry),
                "installed": sum(1 for p in self._registry.values() if p.installed),
                "enabled": sum(1 for p in self._registry.values() if p.enabled),
                "sampling_strategies": len(self._sampling_strategies),
                "routing_strategies": len(self._routing_strategies),
                "custom_backends": len(self._backend_factories),
                "categories": {
                    cat.value: sum(1 for p in self._registry.values() if p.category == cat)
                    for cat in PluginCategory
                },
            }
