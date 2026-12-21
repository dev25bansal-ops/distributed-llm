"""Deterministic regressions for coarse-clock ties (Windows CI family).

Windows' ``time.time()`` / ``time.monotonic()`` ticks at ~15.6 ms on the hosted
runners, so two operations in quick succession can observe the *same* clock
reading.  Each test here pins one of those tie cases with a monkeypatched
clock (no sleeps, no real timing) so the bug reproduces identically on Linux,
macOS and Windows.

Covers:
* gossip ``store_local`` tie (local write in the same tick lost the LWW tie)
* gossip delta advertisement cutoff tie (a write in the same tick as the last
  exchange was dropped from every later delta)
* TTL boundary semantics (``>=``) in prompt cache, request fingerprinting,
  pricing staleness, async connection pool age and cross-model prefix TTL
* LRU ordering ties in the cross-model prefix sharing cache and the radix
  tree cache (an entry stored in the same tick as the victim candidate)
* node_service ``processing_time_ms`` rounding floor (0.001 -> 0.0 at 2 dp)
"""

from __future__ import annotations

import json
import threading

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _Clock:
    """A fake ``time`` module exposing ``time()`` with a controllable value."""

    def __init__(self, value: float = 1_000_000.0):
        self.value = value

    def time(self) -> float:
        return self.value

    def monotonic(self) -> float:
        return self.value

    def perf_counter(self) -> float:
        return self.value


# ===========================================================================
# Gossip: store_local tie + delta cutoff tie
# ===========================================================================

pytest.importorskip("distllm.dist.p2p.gossip")


@pytest.fixture
def gossip_env(monkeypatch):
    """Two GossipProtocol nodes sharing an HMAC key, on a controllable clock."""
    monkeypatch.setenv("DISTLLM_GOSSIP_HMAC_KEY", "timing-tie-test-key")
    from distllm.dist.p2p import gossip

    clock = _Clock()
    monkeypatch.setattr(gossip.time, "time", clock.time)
    yield gossip, clock


def _signed(proto, ad):
    return proto.sign_message(ad)


def test_gossip_store_local_same_tick_overwrite_wins(gossip_env):
    """A local write in the same clock tick as the previous write must win.

    Windows CI: node A writes k=v1, node B observes it, then B writes
    k=value-from-B in the SAME tick.  With the old strict `now > reg.timestamp`
    B's newer local write was dropped and the cluster kept A's stale value.
    """
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("A")
    b = gossip.GossipProtocol("B")

    a.store_local("k", "value-from-A")
    b.process_advertisement(_signed(a, a.advertise(delta_only=False)))
    b.store_local("k", "value-from-B")  # same tick: time does not advance

    assert b.state.entry_metadata["k"].value == "value-from-B"


def test_gossip_store_local_older_timestamp_still_rejected(gossip_env):
    """`>=` must not let a clock rollback overwrite: strictly older loses."""
    gossip, clock = gossip_env
    gp = gossip.GossipProtocol("A")
    clock.value = 1_000_000.0
    gp.store_local("h1", "v1")
    clock.value = 999_999.0  # time travel backwards
    gp.store_local("h1", "v2")
    assert gp.state.entry_metadata["h1"].value == "v1"


def test_gossip_delta_after_write_in_same_tick(gossip_env):
    """A write in the same tick as the previous advertise() must appear in the
    next delta advertisement.

    Old code compared `meta.timestamp > cutoff` where cutoff was the wall
    clock recorded at the previous advertise; on a coarse clock the new
    entry's timestamp equalled cutoff and it was dropped forever.
    """
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("A")
    a.store_local("k1", "r1")
    a.advertise(delta_only=False)  # full exchange at tick T
    a.store_local("k2", "r2")  # same tick T
    ad = a.advertise(delta_only=True)
    assert "k2" in ad["cache_prefixes"]
    assert "k1" not in ad["cache_prefixes"]


def test_gossip_delta_empty_when_no_changes_same_tick(gossip_env):
    """No new writes in the same tick -> delta is still empty (no false churn)."""
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("A")
    a.store_local("h1", "r1")
    a.advertise(delta_only=True)
    ad = a.advertise(delta_only=True)
    assert ad["cache_prefixes"] == []


def test_gossip_delta_repeats_changes_not_resent_after_advertised(gossip_env):
    """Once a change has been advertised in a delta it is not resent forever."""
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("A")
    a.store_local("k1", "r1")
    a.advertise(delta_only=False)
    a.store_local("k2", "r2")
    a.advertise(delta_only=True)  # delta carries k2, advances the sequence cursor
    ad2 = a.advertise(delta_only=True)
    assert "k2" not in ad2["cache_prefixes"]


def test_gossip_delta_is_included_after_merge_from_peer(gossip_env):
    """Metadata merged from a peer is re-advertised in this node's next delta
    (multi-hop propagation): merges bump the change sequence too."""
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("A")
    b = gossip.GossipProtocol("B")
    b.store_local("base", "r0")
    b.advertise(delta_only=False)  # establish b's delta cursor
    a.store_local("far", "r-far")
    # b merges A's full state (far arrives via merge)
    b.process_advertisement(_signed(a, a.advertise(delta_only=False)))
    ad = b.advertise(delta_only=True)
    assert "far" in ad["cache_prefixes"]


def test_gossip_delta_tombstone_same_tick(gossip_env):
    """A tombstone created in the same tick as the last advertise is in the next delta."""
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("A")
    a.store_local("h1", "r1")
    a.advertise(delta_only=False)
    a.tombstone_entry("h1")  # same tick
    ad = a.advertise(delta_only=True)
    assert "h1" in ad["tombstones"]


def test_gossip_has_changes_since_tie_included(gossip_env):
    """has_changes_since must report a change made in the same tick (>=)."""
    gossip, clock = gossip_env
    gp = gossip.GossipProtocol("A")
    gp.store_local("h1", "r1")
    assert gp.has_changes_since(clock.value) is True
    # And an empty state has no changes even at since == 0.0.
    fresh = gossip.GossipProtocol("B")
    assert fresh.has_changes_since(0.0) is False


def test_gossip_delta_propagation_repro_two_nodes_same_tick(gossip_env):
    """The exact test_p2p_network_chaos delta-propagation scenario, with the
    clock frozen so every call shares one tick."""
    gossip, _clock = gossip_env
    a = gossip.GossipProtocol("node-a")
    b = gossip.GossipProtocol("node-b")
    a.store_local("k1", "r1")
    a.store_local("k2", "r2")
    b.process_advertisement(_signed(a, a.advertise(delta_only=False)))
    a.store_local("k3", "r3")
    delta_ad = _signed(a, a.advertise(delta_only=True))
    prefixes = delta_ad["cache_prefixes"]
    assert "k1" not in prefixes
    assert "k2" not in prefixes
    assert "k3" in prefixes
    assert delta_ad["is_delta"] is True
    b.process_advertisement(delta_ad)
    assert b.state.entry_metadata["k3"].value == "r3"


# ===========================================================================
# TTL boundary semantics (>=)
# ===========================================================================


def test_prompt_cache_ttl_boundary_inclusive(monkeypatch):
    """An entry whose age == ttl_seconds is expired (>= not >)."""
    from distllm.core import prompt_caching_service as pcs

    clock = _Clock(1000.0)
    monkeypatch.setattr(pcs.time, "time", clock.time)

    svc = pcs.PromptCachingService(redis_url="", default_ttl_s=10.0, min_prompt_len=1)
    svc.store("hello", "resp", model="m")
    # Advance to exactly the TTL boundary: expired.
    clock.value = 1010.0
    assert svc.lookup("hello", model="m") is None
    # Just inside the TTL is still a hit.
    clock.value = 1009.999
    svc.store("hello2", "resp2", model="m")
    clock.value = 1019.0
    assert svc.lookup("hello2", model="m") is not None


def test_prompt_cache_zero_ttl_expires_same_tick(monkeypatch):
    """TTL 0 expires even when lookup happens in the SAME tick as store."""
    from distllm.core import prompt_caching_service as pcs

    clock = _Clock(1000.0)
    monkeypatch.setattr(pcs.time, "time", clock.time)

    svc = pcs.PromptCachingService(redis_url="", default_ttl_s=0.0, min_prompt_len=1)
    svc.store("hello", "resp", model="m")
    assert svc.lookup("hello", model="m") is None


def test_fingerprinter_ttl_boundary_inclusive(monkeypatch):
    """age == ttl -> expired; age < ttl -> hit."""
    from distllm.core import request_fingerprinting as rf

    clock = _Clock(2000.0)
    monkeypatch.setattr(rf.time, "time", clock.time)

    fp = rf.RequestFingerprinter(cache_ttl_s=10.0)
    h = fp.fingerprint("hello")
    fp.store(h, "r1", "world")
    clock.value = 2010.0  # exactly the boundary
    assert fp.lookup(h) is None

    h2 = fp.fingerprint("hello2")
    fp.store(h2, "r2", "world2")
    clock.value = 2019.999
    assert fp.lookup(h2) is not None


def test_fingerprinter_zero_ttl_expires_same_tick(monkeypatch):
    from distllm.core import request_fingerprinting as rf

    clock = _Clock(2000.0)
    monkeypatch.setattr(rf.time, "time", clock.time)
    fp = rf.RequestFingerprinter(cache_ttl_s=0.0)
    h = fp.fingerprint("hello")
    fp.store(h, "r1", "world")
    assert fp.lookup(h) is None


class _StubPricingProvider:
    """Offline PricingProvider stand-in (the real ones call AWS/GCP/Azure)."""

    def fetch_pricing(self, regions=None):  # noqa: ANN001, ARG002
        from distllm.core.pricing_providers import InstancePricing

        return [
            InstancePricing(
                provider="stub",
                instance_type="stub-gpu",
                region="us-east-1",
                gpu_type="A100",
                gpu_count=1,
                gpu_memory_gb=80.0,
                on_demand_price=1.0,
            )
        ]

    def provider_name(self) -> str:
        return "stub"


def test_pricing_staleness_boundary_inclusive(monkeypatch):
    """age == cache_ttl -> stale; age < ttl -> fresh."""
    from distllm.core import pricing_providers as pp

    clock = _Clock(3000.0)
    monkeypatch.setattr(pp.time, "time", clock.time)

    mgr = pp.PricingManager(cache_ttl=10)
    mgr._providers = [_StubPricingProvider()]
    mgr.refresh()
    clock.value = 3009.999
    assert mgr.is_stale is False
    clock.value = 3010.0
    assert mgr.is_stale is True

    # Zero TTL: stale in the same tick.
    mgr0 = pp.PricingManager(cache_ttl=0)
    mgr0._providers = [_StubPricingProvider()]
    mgr0.refresh()
    assert mgr0.is_stale is True


def test_async_pool_max_age_boundary_inclusive(monkeypatch):
    """age == max_age_s -> invalid; age < max_age_s -> valid."""
    from distllm.core import async_connection_pool as acp

    clock = _Clock(4000.0)
    monkeypatch.setattr(acp.time, "time", clock.time)

    class _Writer:
        def is_closing(self):
            return False

    class _Reader:
        pass

    pool = acp.AsyncConnectionPool(max_age_s=10.0)
    conn = acp.AsyncPooledConnection(
        reader=_Reader(), writer=_Writer(), created_at=4000.0, last_used=4000.0
    )
    assert pool._is_valid(conn, now=4009.999) is True
    assert pool._is_valid(conn, now=4010.0) is False


def test_cross_model_prefix_ttl_boundary_inclusive(monkeypatch):
    """created_at + ttl == now -> expired (>= not >)."""
    from distllm.core import cross_model_prefix_sharing as cmps

    clock = _Clock(5000.0)
    monkeypatch.setattr(cmps.time, "time", clock.time)

    sharing = cmps.CrossModelPrefixSharing(max_entries=10, default_ttl=10.0)
    sharing.register_model("m", shared_layers=4, total_layers=4)
    sharing.store("m", [1, 2], "kv")
    # default_factory captured the real time.time at class creation; stamp the
    # stored entry with the fake clock so the TTL boundary is exact.
    entry = list(sharing._cache.values())[-1]
    entry.created_at = clock.value
    clock.value = 5009.999
    assert sharing.lookup("m", [1, 2]) is not None
    clock.value = 5010.0
    assert sharing.lookup("m", [1, 2]) is None


# ===========================================================================
# LRU ordering ties
# ===========================================================================


def test_cross_model_lru_tie_evicts_oldest_access(monkeypatch):
    """With every access in the same clock tick, LRU must still evict the
    least-recently-accessed entry (test_lru_evicts_oldest_access froze the
    clock on Windows and the timestamp-only min() picked the wrong victim)."""
    from distllm.core import cross_model_prefix_sharing as cmps

    clock = _Clock(6000.0)
    monkeypatch.setattr(cmps.time, "time", clock.time)

    s = cmps.CrossModelPrefixSharing(max_entries=2, default_ttl=3600)
    s.register_model("m1", shared_layers=10, total_layers=10)
    s.store("m1", [1], "first")
    s.store("m1", [2], "second")
    # default_factory=time.time captured the real clock at class creation;
    # stamp both entries to the SAME fake tick to model the coarse clock.
    for e in s._cache.values():
        e.created_at = clock.value
        e.last_accessed = clock.value
    s.lookup("m1", [1])  # touch first in the same tick -> second is the LRU
    s.store("m1", [3], "third")  # must evict second
    assert s.lookup("m1", [2]) is None
    assert s.lookup("m1", [1]) is not None
    assert s.lookup("m1", [3]) is not None


def test_radix_cache_lru_tie_evicts_insertion_order(monkeypatch):
    """Entries stored in the same tick: LRU eviction takes the oldest insert."""
    from distllm.core import radix_tree_cache as rtc

    clock = _Clock(7000.0)
    monkeypatch.setattr(rtc.time, "time", clock.time)

    cache = rtc.RadixTreeCache(max_entries=2, min_prefix_len=1, memory_budget_bytes=10**9)
    cache.store([1], "v1")
    cache.store([2], "v2")
    cache.store([3], "v3")  # must evict [1], the oldest insertion
    assert cache.lookup([1])[0] == 0
    assert cache.lookup([2])[0] == 1
    assert cache.lookup([3])[0] == 1


def test_radix_cache_lookup_touch_breaks_tie(monkeypatch):
    """A lookup in the same tick protects the touched entry over an untouched one."""
    from distllm.core import radix_tree_cache as rtc

    clock = _Clock(7100.0)
    monkeypatch.setattr(rtc.time, "time", clock.time)

    cache = rtc.RadixTreeCache(max_entries=0, min_prefix_len=1, memory_budget_bytes=10**9)
    for tok in (1, 2, 3):
        cache.store([tok], f"v{tok}")
    cache.lookup([1])  # same tick as stores; 2 is now the oldest untouched
    cache._max_entries = 2
    cache._evict_until_fit()
    assert cache.lookup([2])[0] == 0
    assert cache.lookup([1])[0] == 1
    assert cache.lookup([1])[0] == 1


# ===========================================================================
# node_service processing_time_ms rounding floor
# ===========================================================================


def test_node_service_processing_time_nonzero_when_clock_ties(monkeypatch):
    """Two perf_counter() reads in the same tick -> elapsed 0 -> the positive
    floor must survive rounding (0.001 rounded to 2 dp was 0.0)."""
    torch = pytest.importorskip("torch")
    from distllm.dist import node_pb2
    from distllm.dist import node_service as ns
    from tests.dist.test_node_service import (  # type: ignore[attr-defined]
        _fake_forward,
        _FakeContext,
        _make_worker,
    )

    # A frozen perf_counter: both reads return the same value -> difference 0.0.
    clock = _Clock(1234.0)
    monkeypatch.setattr(ns.time, "perf_counter", clock.perf_counter)

    node = _make_worker()
    node.forward_fn = _fake_forward
    servicer = ns.NodeServicer(node, cluster_key="secret")
    t = torch.randn(1, 10)
    req = node_pb2.ForwardPassRequest(
        hidden_states=ns.tensor_to_proto(t), request_id="fp-tie", cluster_key="secret"
    )
    resp = servicer.ForwardPass(req, _FakeContext())
    assert resp.success
    assert resp.processing_time_ms > 0, (
        "a zero-width elapsed measurement must still report a positive "
        "processing_time_ms (floored at 0.001 ms)"
    )


# ===========================================================================
# telemetry: concurrent flushes must not lose events (same-second file names)
# ===========================================================================


def test_telemetry_concurrent_flush_same_tick_no_lost_events(tmp_path, monkeypatch):
    """All flushes observe the same time.time() value -> each must still get a
    distinct file (or serialised write) and no event may be lost."""
    from distllm.core import telemetry as tel

    clock = _Clock(8000.0)
    monkeypatch.setattr(tel.time, "time", clock.time)
    collector = tel.TelemetryCollector(enabled=True, data_dir=str(tmp_path))

    barriers = threading.Barrier(8)

    def worker(i: int) -> None:
        barriers.wait()
        collector._add_event(
            tel.TelemetryEvent(event_type="request", timestamp=clock.value, data={"i": i})
        )

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    collector.flush()

    lines = []
    for f in tmp_path.glob("events_*.jsonl"):
        lines.extend(json.loads(ln) for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip())
    assert len(lines) == 8, f"lost events under same-tick concurrent flush: {len(lines)}"
    assert sorted(ln["data"]["i"] for ln in lines) == list(range(8))
