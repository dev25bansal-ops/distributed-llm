"""Worker registration must use the same pinned tokenizer as inference."""

from types import SimpleNamespace

import pytest

from distllm.core.coordinator_config_wiring import CoordinatorConfigurator


@pytest.mark.parametrize("method", ("manual", "auto"))
def test_registration_preserves_revision_and_shares_loaded_tokenizer(method):
    revision = "a" * 40
    tokenizer = object()
    manager = SimpleNamespace(model_revision="main", tokenizer=None)

    def load(*args, **kwargs):
        assert manager.model_revision == revision
        manager.tokenizer = tokenizer

    manager.manual_register = load
    manager.auto_setup = load
    coord = SimpleNamespace(model_revision=revision, _cluster_mgr=manager, tokenizer=None,
                            _inference_engine=SimpleNamespace(tokenizer=None))
    configurator = CoordinatorConfigurator(coord)
    if method == "manual":
        configurator.manual_register("worker", "127.0.0.1", 50051, 0, 7, total_layers=8)
    else:
        configurator.auto_setup([])
    assert coord.tokenizer is tokenizer
    assert coord._inference_engine.tokenizer is tokenizer
