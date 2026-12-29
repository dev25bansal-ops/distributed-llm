"""Choose a correct decode input when workers cannot return a reusable cache."""

from __future__ import annotations

from typing import Any


def pipeline_decode_input(generated_ids: Any, node_kv_caches: dict[str, Any]) -> Any:
    """Use a one-token decode only when every stage has retained past context.

    Some model layers and transports return no KV state. Sending only the
    newest token in that case silently discards the prompt and resets its
    position. Recompute the full prefix instead. Partial caches are cleared
    so a stage cannot apply cached context twice to that full prefix.
    """
    def has_cache(cache: Any) -> bool:
        if cache is None:
            return False
        layers = getattr(cache, "cache", cache)
        try:
            return len(layers) > 0
        except TypeError:
            return False

    if node_kv_caches and all(has_cache(cache) for cache in node_kv_caches.values()):
        return generated_ids[:, -1:]
    for node_id in node_kv_caches:
        node_kv_caches[node_id] = None
    return generated_ids
