"""E2E test fixtures.

Provides fixtures that spin up a fully mocked API server:
- Mock coordinator with working generate() method
- FastAPI test client hitting the real API server with middleware
"""

import os

import pytest
import torch
from unittest.mock import MagicMock

# Set a stable API key before the app module loads (prevents random key generation)
os.environ.setdefault("API_KEY", "test-e2e-api-key")


@pytest.fixture
def e2e_coordinator():
    """Create a fully mocked coordinator for E2E API tests.

    Unlike the integration fixtures, this uses a pure MagicMock
    so that API requests complete immediately without real model inference.
    """
    coord = MagicMock()
    coord.model_name = "test-model"
    coord.nodes = {}
    coord.node_order = []
    coord.scheduler = None
    coord.prefix_cache = None
    coord.metrics_exporter = None
    coord._vlm_pipeline = None
    coord._spec_decoder = None
    coord.adapter_manager = None
    coord.model_info = None

    def encode_fn(text, **kwargs):
        tokens = list(range(1, len(text.split()) + 1))
        if kwargs.get("return_tensors") == "pt":
            return torch.tensor([tokens])
        return tokens

    coord.tokenizer = MagicMock()
    coord.tokenizer.encode.side_effect = encode_fn
    coord.tokenizer.decode.side_effect = lambda tokens, **kwargs: " ".join(
        f"tok-{t}" for t in (
            [tokens] if isinstance(tokens, int)
            else (tokens if isinstance(tokens, list) else tokens.tolist())
        )
    )
    coord.tokenizer.eos_token_id = 0
    coord.tokenizer.bos_token_id = 1
    coord.generate.return_value = "Hello! This is a test response."

    # Mock local_partitioner.full_model for streaming support
    mock_model = MagicMock()
    mock_model.parameters.side_effect = lambda: iter([torch.randn(10, 10)])
    mock_output = MagicMock()
    mock_output.logits = torch.randn(1, 5, 1000)
    mock_output.past_key_values = MagicMock()
    mock_model.return_value = mock_output
    coord.local_partitioner = MagicMock()
    coord.local_partitioner.full_model = mock_model

    coord.list_models.return_value = ["distributed-llm"]
    coord._shutting_down = False

    # Mock _model_router.resolve() to return the model name as a string
    coord._model_router = MagicMock()
    coord._model_router.resolve.return_value = "distributed-llm"

    return coord


@pytest.fixture
def e2e_api_client(e2e_coordinator, monkeypatch):
    """FastAPI TestClient with E2E coordinator injected.

    Hits the real API server middleware stack (auth, rate limiting, etc.).
    """
    from fastapi.testclient import TestClient

    from distllm.api.server import app
    from distllm.core.api_key_store import reset_api_key_store
    import distllm.api.api_state as api_state_module

    monkeypatch.delenv("API_KEY_WAS_SET", raising=False)
    monkeypatch.delenv("API_KEYS", raising=False)
    monkeypatch.setenv("API_KEY", os.environ.get("API_KEY", "test-e2e-api-key"))
    reset_api_key_store()

    original_coordinator = api_state_module._state.coordinator
    api_state_module._state.coordinator = e2e_coordinator

    # The API key auth path is mandatory (DISABLE_AUTH is no longer honored),
    # so every request through this client must carry the key this module
    # pinned at import time.
    client = TestClient(
        app,
        raise_server_exceptions=False,
        headers={"Authorization": f"Bearer {os.environ.get('API_KEY', 'test-e2e-api-key')}"},
    )
    yield client

    api_state_module._state.coordinator = original_coordinator
    reset_api_key_store()


@pytest.fixture
def e2e_auth_headers():
    """Authorization headers for E2E API requests."""
    api_key = os.environ.get("API_KEY", "test-e2e-api-key")
    return {"Authorization": f"Bearer {api_key}"}
