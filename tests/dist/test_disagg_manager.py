"""Tests for DisaggManager (distllm.dist.disagg).

Covers the fail-closed decode contract: without a decode_fn the manager
must abort and release reservations instead of returning fabricated
tokens; with one it returns exactly what the callback produced.
"""

from __future__ import annotations

import pytest

from distllm.dist.disagg import DisaggManager


def _manager(decode_fn=None, transfer_fn=None) -> DisaggManager:
    mgr = DisaggManager(transfer_fn=transfer_fn, decode_fn=decode_fn)
    mgr.prefill_pool.register_node("prefill-1", "10.0.0.1:50051")
    mgr.decode_pool.register_node("decode-1", "10.0.0.2:50051")
    return mgr


async def _ok_transfer(handle, src, dst) -> bool:
    return True


@pytest.mark.asyncio
async def test_decode_without_decode_fn_aborts_and_releases() -> None:
    mgr = _manager(decode_fn=None, transfer_fn=_ok_transfer)
    handle = await mgr.prefill([1, 2, 3], request_id="req-no-decode")
    assert handle is not None

    output = await mgr.decode([1, 2, 3], handle)
    assert output is None  # never fabricated tokens

    # Reservations must be released on both pools.
    assert mgr.prefill_pool._nodes["prefill-1"].active_requests == 0
    assert mgr.decode_pool._nodes["decode-1"].active_requests == 0


@pytest.mark.asyncio
async def test_decode_with_sync_fn_returns_its_tokens() -> None:
    seen = {}

    def decode_fn(input_ids, handle, decode_node):
        seen["input_ids"] = input_ids
        seen["decode_node"] = decode_node.node_id
        return [10, 11, 12]

    mgr = _manager(decode_fn=decode_fn, transfer_fn=_ok_transfer)
    handle = await mgr.prefill([1, 2], request_id="req-sync")
    output = await mgr.decode([1, 2], handle)
    assert output == [10, 11, 12]
    assert seen == {"input_ids": [1, 2], "decode_node": "decode-1"}
    assert mgr.prefill_pool._nodes["prefill-1"].active_requests == 0
    assert mgr.decode_pool._nodes["decode-1"].active_requests == 0


@pytest.mark.asyncio
async def test_decode_with_async_fn_is_awaited() -> None:
    async def decode_fn(input_ids, handle, decode_node):
        return [42]

    mgr = _manager(decode_fn=decode_fn, transfer_fn=_ok_transfer)
    handle = await mgr.prefill([5], request_id="req-async")
    assert await mgr.decode([5], handle) == [42]


@pytest.mark.asyncio
async def test_decode_fn_failure_returns_none_and_releases() -> None:
    def decode_fn(input_ids, handle, decode_node):
        raise RuntimeError("node unreachable")

    mgr = _manager(decode_fn=decode_fn, transfer_fn=_ok_transfer)
    handle = await mgr.prefill([1], request_id="req-fail")
    assert await mgr.decode([1], handle) is None
    assert mgr.prefill_pool._nodes["prefill-1"].active_requests == 0
    assert mgr.decode_pool._nodes["decode-1"].active_requests == 0
