"""Regression tests for the distributed forward path's entry-hop contract.

Live-cluster failure this pins (2026-11-14, SmolLM-135M, Windows coordinator
+ Windows worker 0-14 + WSL worker 15-29)::

    ERROR distllm.dist.node_service:ForwardPass - ForwardPass failed:
    The size of tensor a (576) must match the size of tensor b (4)
    at non-singleton dimension 1

Root cause: the pipeline sent the caller's *token IDs* ``(1, seq_len)`` in
the ``hidden_states`` proto field and never populated ``input_ids``, so the
entry worker skipped ``embed_input`` and fed raw IDs into layer 0.  Layer 0's
RMSNorm multiplies its ``(hidden_size,)`` weight by a ``(input, hidden)``
activation; with IDs of shape ``(1, 4)`` the broadcast error names exactly
the two observed numbers: 576 (SmolLM hidden size) vs 4 (seq_len).

Behind that crash sat a second one: ``_extract_subset`` never loaded the
RoPE module, and transformers >= 5 layer subsets receive
``position_embeddings=None`` -> ``TypeError: cannot unpack non-iterable
NoneType object`` on the first attention call.

These tests run the real servicer + real WorkerNode.forward_fn +
real ModelPartitioner two-hop split on CPU against the locally cached
SmolLM-135M, and compare to a single-process full-model reference.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path

import pytest
import torch

from distllm.dist import node_pb2
from distllm.dist.node_service import NodeServicer, tensor_from_proto
from distllm.dist.worker import WorkerNode
from distllm.dist.privacy import PrivacySplitConfig

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

try:
    from distllm.dist.node_client import _build_forward_request
except ImportError:  # pre-fix code: the helper does not exist
    _build_forward_request = None  # type: ignore[assignment]


def _serialize(t: torch.Tensor) -> node_pb2.TensorProto:
    from distllm.dist.pipeline.serialization import to_proto_tensor
    return to_proto_tensor(t)


def _entry_request(request_id: str, ids: torch.Tensor, kv_cache=None,
                   cluster_key: str | None = "k") -> node_pb2.ForwardPassRequest:
    """Build the entry-hop ForwardPassRequest the pipeline client sends.

    Uses the shipped client helper.  On pre-fix code the helper is absent,
    so this falls back to the *old* wire format — token IDs packed into the
    ``hidden_states`` field with ``input_ids`` left empty — which is exactly
    the request that crashed the live cluster.
    """
    if _build_forward_request is not None:
        return _build_forward_request(
            request_id=request_id, hidden_states=None, input_ids=ids,
            kv_cache=kv_cache, cluster_key=cluster_key,
        )
    kv_pb = node_pb2.KVCacheProto()
    if kv_cache:
        from distllm.dist.pipeline.serialization import set_kv_cache_proto
        set_kv_cache_proto(kv_pb, kv_cache)
    return node_pb2.ForwardPassRequest(
        request_id=request_id,
        hidden_states=_serialize(ids),  # <-- the pre-fix defect
        kv_cache=kv_pb,
        use_cache=kv_cache is not None,
        cluster_key=cluster_key or "",
    )


def _mid_request(request_id: str, hidden: torch.Tensor, kv_cache=None,
                 cluster_key: str | None = "k") -> node_pb2.ForwardPassRequest:
    kv_pb = node_pb2.KVCacheProto()
    if kv_cache:
        from distllm.dist.pipeline.serialization import set_kv_cache_proto
        set_kv_cache_proto(kv_pb, kv_cache)
    return node_pb2.ForwardPassRequest(
        request_id=request_id,
        hidden_states=_serialize(hidden),
        kv_cache=kv_pb,
        use_cache=kv_cache is not None,
        cluster_key=cluster_key or "",
    )

# ---------------------------------------------------------------------------
# Model discovery (offline, cached snapshots only)
# ---------------------------------------------------------------------------

_SMOL_REPO = "models--HuggingFaceTB--SmolLM-135M"

_CACHE_ROOTS = [
    os.environ.get("HF_HUB_CACHE", ""),
    os.environ.get("HUGGINGFACE_HUB_CACHE", ""),
    os.environ.get("TRANSFORMERS_CACHE", ""),
    str(Path(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))) / "hub"),
    # Repo-local caches used by CI and by the cluster bring-up logs.
    "D:/distributed-llm/.hf_cache/hub",
    str(Path(__file__).resolve().parents[2] / ".hf_cache" / "hub"),
]


def _find_smollm_snapshot() -> str | None:
    for root in _CACHE_ROOTS:
        if not root:
            continue
        snaps = sorted(glob.glob(os.path.join(root, _SMOL_REPO, "snapshots", "*")))
        for snap in snaps:
            if os.path.isfile(os.path.join(snap, "config.json")):
                return snap
    return None


SMOLLM_SNAPSHOT = _find_smollm_snapshot()
requires_smollm = pytest.mark.skipif(
    SMOLLM_SNAPSHOT is None,
    reason="SmolLM-135M snapshot not present in any local HF cache",
)

# SmolLM-135M geometry (asserted, not assumed, in the model-level test)
HIDDEN = 576
NUM_LAYERS = 30
SPLIT_LAYER = 15  # first node 0-14, second node 15-29


# ---------------------------------------------------------------------------
# Protocol-level regression (no model needed): the entry hop must send IDs
# in `input_ids`, never as float/etc tensors in `hidden_states`.
# ---------------------------------------------------------------------------


class TestEntryHopRequestShape:
    def test_token_ids_go_to_input_ids_field(self) -> None:
        if _build_forward_request is None:
            pytest.skip("pre-fix code has no request builder")
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        req = _build_forward_request(
            request_id="r1", hidden_states=None, input_ids=ids,
            kv_cache=None, cluster_key="k",
        )
        assert list(req.input_ids) == [1, 2, 3, 4]
        assert not req.hidden_states.raw_data, (
            "entry hop must not serialize token IDs into hidden_states — "
            "workers would skip embedding and crash in layer 0"
        )
        assert req.batch_size == 1
        assert req.seq_len == 4
        assert req.cluster_key == "k"

    def test_hidden_states_go_to_hidden_states_field(self) -> None:
        if _build_forward_request is None:
            pytest.skip("pre-fix code has no request builder")
        h = torch.randn(1, 4, HIDDEN)
        req = _build_forward_request(
            request_id="r2", hidden_states=h, input_ids=None,
            kv_cache=None, cluster_key=None,
        )
        assert list(req.hidden_states.shape) == [1, 4, HIDDEN]
        assert not req.input_ids

    def test_float_tensor_rejected_as_input_ids(self) -> None:
        if _build_forward_request is None:
            pytest.skip("pre-fix code has no request builder")
        with pytest.raises(ValueError, match="input_ids must be an integer"):
            _build_forward_request(
                request_id="r3", hidden_states=None,
                input_ids=torch.randn(1, 4), kv_cache=None, cluster_key=None,
            )

    def test_missing_both_rejected(self) -> None:
        if _build_forward_request is None:
            pytest.skip("pre-fix code has no request builder")
        with pytest.raises(ValueError, match="needs input_ids or hidden_states"):
            _build_forward_request(
                request_id="r4", hidden_states=None, input_ids=None,
                kv_cache=None, cluster_key=None,
            )


# ---------------------------------------------------------------------------
# Role enforcement in WorkerNode.forward_fn (stub partitioner, no model)
# ---------------------------------------------------------------------------


class _RecordingPartitioner:
    """Stands in for ModelPartitioner; records what forward() receives."""

    def __init__(self, *, has_embedding: bool, hidden: int = HIDDEN) -> None:
        self.embed_tokens = object() if has_embedding else None
        self.forward_calls: list[tuple[int, ...]] = []
        self.embed_calls: list[tuple[int, ...]] = []
        self._hidden = hidden

    def embed_input(self, input_ids, position_offset: int = 0):
        self.embed_calls.append(tuple(input_ids.shape))
        return torch.randn(input_ids.shape[0], input_ids.shape[1], self._hidden)

    def forward(self, hidden_states, attention_mask=None, position_ids=None,
                past_key_values=None):
        self.forward_calls.append(tuple(hidden_states.shape))
        return hidden_states, []

    def get_logits(self, hidden_states):
        return hidden_states


def _make_worker(start_layer: int, end_layer: int) -> WorkerNode:
    return WorkerNode(
        node_id=f"n{start_layer}-{end_layer}",
        model_name="stub",
        start_layer=start_layer,
        end_layer=end_layer,
        total_layers=NUM_LAYERS,
        port=0,
        device="cpu",
        privacy_config=PrivacySplitConfig(),
    )


def _servicer_with(worker: WorkerNode, partitioner: _RecordingPartitioner,
                   cluster_key: str = "k") -> NodeServicer:
    worker.partitioner = partitioner  # type: ignore[assignment]
    return NodeServicer(worker, cluster_key=cluster_key)


class TestWorkerRoleEnforcement:
    def test_entry_node_embeds_token_ids(self) -> None:
        part = _RecordingPartitioner(has_embedding=True)
        servicer = _servicer_with(_make_worker(0, SPLIT_LAYER - 1), part)
        req = _entry_request("e1", torch.tensor([[1, 2, 3, 4]]))
        resp = servicer.ForwardPass(req, None)
        assert resp.success, resp.error_message
        assert part.embed_calls == [(1, 4)]
        # Layer forward must receive (batch, seq, hidden) — never (1, 4).
        assert part.forward_calls == [(1, 4, HIDDEN)]

    def test_entry_node_recovers_legacy_ids_in_hidden_states(self) -> None:
        """An old coordinator packs IDs into hidden_states — repair, not crash."""
        part = _RecordingPartitioner(has_embedding=True)
        servicer = _servicer_with(_make_worker(0, SPLIT_LAYER - 1), part)
        req = node_pb2.ForwardPassRequest(
            request_id="legacy",
            hidden_states=_int64_proto(torch.tensor([[1, 2, 3, 4]])),
            cluster_key="k",
        )
        resp = servicer.ForwardPass(req, None)
        assert resp.success, resp.error_message
        assert part.embed_calls == [(1, 4)]
        assert part.forward_calls == [(1, 4, HIDDEN)]

    def test_mid_node_rejects_token_ids(self) -> None:
        part = _RecordingPartitioner(has_embedding=False)
        servicer = _servicer_with(
            _make_worker(SPLIT_LAYER, NUM_LAYERS - 1), part,
        )
        req = _entry_request("m1", torch.tensor([[1, 2, 3, 4]]))
        resp = servicer.ForwardPass(req, None)
        assert not resp.success
        assert "without an embedding layer" in resp.error_message
        assert part.forward_calls == []

    def test_mid_node_rejects_legacy_integer_hidden_states(self) -> None:
        part = _RecordingPartitioner(has_embedding=False)
        servicer = _servicer_with(
            _make_worker(SPLIT_LAYER, NUM_LAYERS - 1), part,
        )
        req = node_pb2.ForwardPassRequest(
            request_id="m2",
            hidden_states=_int64_proto(torch.tensor([[1, 2, 3, 4]])),
            cluster_key="k",
        )
        resp = servicer.ForwardPass(req, None)
        assert not resp.success
        assert part.forward_calls == []

    def test_mid_node_forwards_hidden_states(self) -> None:
        part = _RecordingPartitioner(has_embedding=False)
        servicer = _servicer_with(
            _make_worker(SPLIT_LAYER, NUM_LAYERS - 1), part,
        )
        req = _mid_request("m3", torch.randn(1, 4, HIDDEN))
        resp = servicer.ForwardPass(req, None)
        assert resp.success, resp.error_message
        assert part.forward_calls == [(1, 4, HIDDEN)]
        assert part.embed_calls == []


def _int64_proto(t: torch.Tensor) -> node_pb2.TensorProto:
    return node_pb2.TensorProto(
        shape=list(t.shape),
        dtype="torch.int64",
        raw_data=bytes(memoryview(t.contiguous().view(torch.uint8).numpy())),
    )


# ---------------------------------------------------------------------------
# End-to-end two-hop forward on the real SmolLM-135M (CPU, offline)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def smollm_partitioned():
    """Two real WorkerNodes (0-14, 15-29) plus a single-process reference."""
    if SMOLLM_SNAPSHOT is None:  # pragma: no cover - guarded by marker
        pytest.skip("SmolLM snapshot unavailable")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    from distllm.models.partitioner import ModelPartitioner

    ref = ModelPartitioner(model_name=SMOLLM_SNAPSHOT, device="cpu", dtype="float32")
    ref.load_full_model()

    entry = _make_worker(0, SPLIT_LAYER - 1)
    entry.partitioner = ModelPartitioner(
        model_name=SMOLLM_SNAPSHOT, device="cpu", dtype="float32",
    )
    entry.partitioner.load_layer_subset(0, SPLIT_LAYER - 1, NUM_LAYERS, device="cpu")

    tail = _make_worker(SPLIT_LAYER, NUM_LAYERS - 1)
    tail.partitioner = ModelPartitioner(
        model_name=SMOLLM_SNAPSHOT, device="cpu", dtype="float32",
    )
    tail.partitioner.load_layer_subset(
        SPLIT_LAYER, NUM_LAYERS - 1, NUM_LAYERS, device="cpu",
    )
    yield ref, entry, tail


@requires_smollm
class TestTwoHopForwardMatchesReference:
    def test_geometry_and_rotary_loaded(self, smollm_partitioned) -> None:
        ref, entry, tail = smollm_partitioned
        assert ref.config.hidden_size == HIDDEN
        assert ref.config.num_hidden_layers == NUM_LAYERS
        # transformers >= 5 layers require position_embeddings; a subset
        # without the rotary module dies with "cannot unpack non-iterable
        # NoneType object" on the first attention call.
        assert "position_embeddings" in entry.partitioner._layer_params[0]
        assert entry.partitioner.rotary_emb is not None
        assert tail.partitioner.rotary_emb is not None

    def test_two_hop_logits_match_single_process(self, smollm_partitioned) -> None:
        ref, entry, tail = smollm_partitioned
        ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)

        with torch.no_grad():
            expected = ref.full_model(ids).logits

        entry_servicer = NodeServicer(entry, cluster_key="k")
        tail_servicer = NodeServicer(tail, cluster_key="k")

        # Hop 1: the exact proto the pipeline client builds for the entry
        # stage — token IDs in `input_ids`, nothing in `hidden_states`.
        # (On pre-fix code this builds the legacy wire format, which must
        # crash below exactly like the live cluster did.)
        req1 = _entry_request("two-hop", ids)
        resp1 = entry_servicer.ForwardPass(req1, None)
        assert resp1.success, (
            f"entry hop failed: {resp1.error_message} — this is the "
            f"576-vs-4 crash if the token IDs reached layer 0 unembedded"
        )
        hidden = tensor_from_proto(resp1.output)
        assert hidden.shape == (1, 4, HIDDEN)

        # Hop 2: hidden states, exactly as the orchestrator forwards them.
        req2 = _mid_request(
            "two-hop", hidden,
            kv_cache=resp1.kv_cache if resp1.kv_cache.layers else None,
        )
        resp2 = tail_servicer.ForwardPass(req2, None)
        assert resp2.success, f"tail hop failed: {resp2.error_message}"
        logits = tensor_from_proto(resp2.output)
        assert logits.shape == expected.shape

        max_diff = (logits - expected).abs().max().item()
        assert max_diff < 1e-3, f"two-hop logits diverge from reference: {max_diff}"
