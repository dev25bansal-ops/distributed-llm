"""Cheap serving prerequisites shared by probes and HTTP admission."""

from typing import Any

from distllm.core.strategies.remote_http import get_remote_backend


def serving_unavailable_reason(coord: Any) -> str | None:
    """Explain known unavailability without network probes or model imports.

    Remote backend reachability is probed separately by health routes. Local
    models need no workers; distributed models need every serving stage.
    """
    if coord is None:
        return "No model loaded"
    if getattr(coord, "_shutting_down", False) is True:
        return "Service is shutting down"
    if get_remote_backend(coord) is not None:
        return None
    if getattr(coord, "local_partitioner", None) is not None:
        return None
    # Do not synthesize optional attributes on proxy objects or test doubles.
    try:
        pipeline = object.__getattribute__(coord, "_pipeline")
        validate = object.__getattribute__(pipeline, "validate_serving_topology")
    except AttributeError:
        return None
    try:
        validate()
    except RuntimeError as exc:
        return str(exc)
    try:
        tokenizer = object.__getattribute__(coord, "tokenizer")
    except AttributeError:
        pass
    else:
        if tokenizer is None:
            return "Tokenizer is not loaded"
    return None
