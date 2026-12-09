"""Multi-node E2E test fixtures.

Provides:
- A ``LocalCluster`` fixture that runs the coordinator in-process with the
  full TinyStories-1M model on CPU (no subprocesses).
- A FastAPI TestClient backed by that coordinator.

This tests the full stack (tokenizer, coordinator, API, middleware) without
the overhead of subprocess gRPC worker nodes.  The coordinator runs its
internal ``_generate_local_sync`` path.
"""
import gc
import os
import time
from pathlib import Path

import pytest
import torch

# Pin a deterministic API key for multi-node E2E requests (DISABLE_AUTH is refused).
os.environ.setdefault("API_KEY", "test-e2e-api-key")
os.environ["DISTLLM_DEV_MODE"] = "1"

TINYSTORIES = "roneneldan/TinyStories-1M"
MODEL_LOAD_TIMEOUT = 300  # seconds for first-time HF download + CPU materialize


class LocalCluster:
    """In-process coordinator backed by a real model loaded on CPU.

    Usage::

        cluster = LocalCluster()
        cluster.start()
        cluster.coordinator.generate("Hello", max_new_tokens=10)
        cluster.make_api_client().get("/health")
        cluster.stop()
    """

    def __init__(self, model_name: str = TINYSTORIES):
        self.model_name = model_name
        self.coordinator = None
        self._saved = None

    def start(self):
        """Load the model and create the coordinator."""
        from distllm.core.coordinator import Coordinator

        # CoordinatorConfig.port requires >= 1 (a real gRPC port). This
        # harness never binds it (in-process coordinator), so allocate a
        # currently-free port instead of the old port=0 sentinel, which
        # the stricter validation now rejects.
        import socket

        with socket.socket() as _s:
            _s.bind(("127.0.0.1", 0))
            free_port = _s.getsockname()[1]

        self.coordinator = Coordinator(
            model_name=self.model_name,
            dtype="float32",
            port=free_port,
        )
        self.coordinator.load_local_model()
        # Override the tokenizer decode for consistent test output
        if self.coordinator.tokenizer is None:
            from transformers import AutoTokenizer
            self.coordinator.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=False,
            )

    def stop(self):
        if self.coordinator is not None:
            try:
                self.coordinator.stop()
            except Exception:
                pass
            self.coordinator = None
        gc.collect()

    def make_api_client(self):
        """Return a FastAPI TestClient with coordinator injected.

        ``restore_coordinator()`` should be called after the test.
        """
        # The live coordinator lives on api_state._state; server-module
        # globals no longer exist, so patching them was a silent no-op that
        # then raised AttributeError (measured remotely).
        import distllm.api.api_state as api_state_module
        from distllm.core.api_key_store import reset_api_key_store
        self._saved = api_state_module._state.coordinator
        api_state_module._state.coordinator = self.coordinator
        os.environ.setdefault("API_KEY", "test-e2e-api-key")
        reset_api_key_store()
        from fastapi.testclient import TestClient
        from distllm.api.server import app
        return TestClient(
            app,
            raise_server_exceptions=False,
            headers={"Authorization": f"Bearer {os.environ.get('API_KEY', 'test-e2e-api-key')}"},
        )

    def restore_coordinator(self):
        import distllm.api.api_state as api_state_module
        from distllm.core.api_key_store import reset_api_key_store
        if self._saved is not None:
            api_state_module._state.coordinator = self._saved
            self._saved = None
        reset_api_key_store()


# ------------------------------------------------------------------
# Pytest fixtures
# ------------------------------------------------------------------


@pytest.fixture(scope="module")
def cluster():
    """Module-scoped local cluster (one model load per module)."""
    c = LocalCluster()
    try:
        c.start()
        yield c
    finally:
        c.stop()


@pytest.fixture
def api_client(cluster):
    """Per-test FastAPI TestClient backed by the live coordinator."""
    client = cluster.make_api_client()
    yield client
    cluster.restore_coordinator()
