"""Serving prerequisites for admission, without model or network work."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from distllm.core.serving_readiness import serving_unavailable_reason


def test_missing_or_stopping_coordinator_rejects_work():
    assert serving_unavailable_reason(None) == "No model loaded"
    coord = SimpleNamespace(_shutting_down=True, local_partitioner=object())
    assert serving_unavailable_reason(coord) == "Service is shutting down"


@pytest.mark.parametrize("backend", ["local", "remote", "engine_remote"])
def test_non_pipeline_backends_need_no_workers(backend):
    validate = MagicMock(side_effect=AssertionError("must not inspect workers"))
    coord = SimpleNamespace(_pipeline=SimpleNamespace(validate_serving_topology=validate))
    if backend == "local":
        coord.local_partitioner = object()
    elif backend == "remote":
        coord._remote_backend = object()
    else:
        coord._inference_engine = SimpleNamespace(_remote_backend=object())
    assert serving_unavailable_reason(coord) is None
    validate.assert_not_called()


def test_distributed_backend_reports_validation_failure_and_recovery():
    validate = MagicMock(side_effect=RuntimeError("missing model layers 4-7"))
    coord = SimpleNamespace(_pipeline=SimpleNamespace(validate_serving_topology=validate))
    assert serving_unavailable_reason(coord) == "missing model layers 4-7"
    validate.side_effect = None
    validate.return_value = [object()]
    assert serving_unavailable_reason(coord) is None


def test_optional_pipeline_is_not_fabricated_on_proxy():
    coord = MagicMock()
    coord.local_partitioner = None
    assert serving_unavailable_reason(coord) is None
    assert "_pipeline" not in coord._mock_children


def test_complete_pipeline_requires_a_loaded_tokenizer():
    validate = MagicMock(return_value=[object()])
    coord = SimpleNamespace(tokenizer=None, _pipeline=SimpleNamespace(validate_serving_topology=validate))
    assert serving_unavailable_reason(coord) == "Tokenizer is not loaded"
    coord.tokenizer = object()
    assert serving_unavailable_reason(coord) is None
