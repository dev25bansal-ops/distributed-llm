"""High-availability coordinator with Raft-like leader election.

Provides fault-tolerant coordinator leadership using a heartbeat-based
election protocol with Raft-like term tracking and state replication.

Features:
- Term-based leader election (prevents stale leaders)
- Quorum-based split-brain prevention
- State replication to standby coordinators
- Automatic failover on leader death

Usage::

    election = RayFaultTolerance("coordinator-1")
    election.add_peer("coordinator-2", "10.0.0.2", 50051)
    election.start()

    if election.is_leader():
        # This coordinator is the leader
        handle_requests()
    else:
        # Forward to leader
        leader = election.get_leader()

    election.stop()
"""

from __future__ import annotations

import enum
import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from distllm.cache.crdt import HybridLogicalClock, Timestamp


def _default_heartbeat_transport(
    peer_id: str,
    host: str,
    port: int,
    payload: dict[str, Any],
    timeout: float = 2.0,
) -> dict[str, Any]:
    """POST an election heartbeat to a peer coordinator's HA endpoint.

    Returns the peer's response dict (its term / leader view). Raises on any
    network or non-2xx error so the caller treats the peer as unreachable.
    The peer coordinator must expose ``POST /api/v1/ha/heartbeat`` and route
    it to :meth:`RayFaultTolerance.handle_heartbeat_request`.
    """
    import httpx

    url = f"http://{host}:{port}/api/v1/ha/heartbeat"
    headers: dict[str, str] = {}
    secret = os.environ.get("DISTLLM_HA_SECRET")
    if secret:
        headers["X-HA-Secret"] = secret
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()


class CoordinatorState(enum.Enum):
    """State of a coordinator in the leader election protocol."""

    FOLLOWER = "follower"
    CANDIDATE = "candidate"
    LEADER = "leader"


class RayFaultTolerance:
    """Heartbeat-based leader election for coordinator HA.

    Each coordinator instance runs a background heartbeat loop
    that exchanges state with peers. The coordinator with the
    lowest ID (lexicographic) that is alive becomes the leader.

    Implements Raft-like features:
    - Monotonically increasing term numbers
    - State replication to standby coordinators
    - Quorum-based election (prevents split-brain)

    Args:
        coordinator_id: Unique identifier for this coordinator.
        heartbeat_interval_s: Seconds between heartbeat rounds.
        election_timeout_s: Seconds without heartbeat before declaring leader dead.
    """

    def __init__(
        self,
        coordinator_id: str,
        heartbeat_interval_s: float = 2.0,
        election_timeout_s: float = 10.0,
        heartbeat_transport: Callable[..., dict] | None = None,
    ) -> None:
        self._id = coordinator_id
        self._heartbeat_interval_s = heartbeat_interval_s
        self._election_timeout_s = election_timeout_s

        self._state = CoordinatorState.FOLLOWER
        self._leader_id: str | None = None
        self._peers: dict[str, dict[str, Any]] = {}  # id -> {host, port, last_seen}
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._initial_cluster_size: int = 1  # Updated when peers are added

        # Raft-like term tracking
        self._current_term: int = 0
        self._voted_for: str | None = None

        # State replication — HLC-stamped so replicated writes order by hybrid
        # logical time, not wall clock; merge is per-key LWW on the HLC stamp.
        self._replicated_state: dict[str, Any] = {}
        self._replicated_ts: dict[str, Timestamp] = {}
        self._hlc = HybridLogicalClock(coordinator_id)
        self._on_state_change: Callable[[dict], None] | None = None
        # Optional external quorum authority; see set_split_brain_detector().
        self._split_brain_detector: Any | None = None

        # Heartbeat transport used to actively probe peer liveness. Defaults
        # to an HTTP POST to each peer's ``/api/v1/ha/heartbeat`` endpoint.
        # Without a working transport a peer is only considered alive while it
        # has recently sent us an inbound heartbeat.
        self._heartbeat_transport = heartbeat_transport or _default_heartbeat_transport

    @property
    def current_term(self) -> int:
        """Return the current election term."""
        with self._lock:
            return self._current_term

    def start(self) -> None:
        """Start the heartbeat election loop."""
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._election_loop,
                daemon=True,
                name=f"ha-{self._id[:8]}",
            )
            self._thread.start()
            logger.debug(f"HA election started for {self._id} (term={self._current_term})")

    def stop(self) -> None:
        """Stop the heartbeat election loop."""
        with self._lock:
            self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=self._heartbeat_interval_s * 2)
        with self._lock:
            self._state = CoordinatorState.FOLLOWER
            self._leader_id = None

    def add_peer(self, peer_id: str, host: str, port: int) -> None:
        """Register a peer coordinator.

        The peer starts *unconfirmed* (``online=False``, ``last_seen=0``):
        seeding it alive meant a freshly started coordinator counted every
        configured peer as reachable for a full election window without a
        single heartbeat, so a node restarting inside a partition could see
        a phantom majority, self-elect, and accept writes while the real
        leader was still serving — two leaders, both taking writes. The
        election round probes peers *before* counting quorum, so a genuinely
        reachable peer is confirmed in the first round; a never-contacted
        one no longer counts.
        """
        with self._lock:
            self._peers[peer_id] = {
                "host": host,
                "port": port,
                "last_seen": 0.0,
                "online": False,
            }
            # Track initial cluster size for quorum computation
            self._initial_cluster_size = max(self._initial_cluster_size, len(self._peers) + 1)

    def remove_peer(self, peer_id: str) -> None:
        """Remove a peer coordinator."""
        with self._lock:
            self._peers.pop(peer_id, None)

    def set_heartbeat_transport(self, transport: Callable[..., dict]) -> None:
        """Override the transport used to probe peer liveness.

        The transport is a callable ``(peer_id, host, port, payload) -> dict``
        that raises on failure and returns the peer's heartbeat response dict
        on success. Primarily used for tests and non-HTTP deployments.
        """
        self._heartbeat_transport = transport

    def get_state(self) -> CoordinatorState:
        """Return the current election state."""
        with self._lock:
            return self._state

    def is_leader(self) -> bool:
        """Return True if this coordinator is the leader."""
        with self._lock:
            return self._state == CoordinatorState.LEADER

    def get_leader(self) -> str | None:
        """Return the leader's coordinator ID, or None if unknown."""
        with self._lock:
            return self._leader_id

    def has_quorum(self) -> bool:
        """Return True when this node can see a majority of the initial cluster.

        Uses the *fixed* initial membership, not the current peer set, for the
        same reason the election does: a partitioned minority must not be able
        to shrink the denominator until it is a majority of itself.
        """
        with self._lock:
            return self._has_quorum_unlocked()

    def _has_quorum_unlocked(self) -> bool:
        """Quorum check for callers already holding ``self._lock``."""
        alive = 1 + sum(
            1 for info in self._peers.values() if info.get("online", False)
        )
        quorum = (self._initial_cluster_size // 2) + 1
        if self._split_brain_detector is not None:
            try:
                # An explicit detector (e.g. an external lease/lock authority)
                # can veto even when our own peer view says we have quorum.
                if not self._split_brain_detector.quorum_check():
                    return False
            except Exception:
                return False
        return alive >= quorum

    def set_split_brain_detector(self, detector: Any | None) -> None:
        """Install an external quorum authority (any object with quorum_check())."""
        self._split_brain_detector = detector

    def can_accept_writes(self) -> bool:
        """True when this node may accept writes without risking split-brain."""
        return self.is_leader() and self.has_quorum()

    def replicate_state(self, key: str, value: Any) -> None:
        """Replicate a state value to standby coordinators.

        Called by the leader to replicate state changes. Standbys receive state
        via handle_heartbeat_request.

        Refuses and steps down when this leader can no longer see a quorum.
        Without this fence the election path protects against two leaders while
        the write path does not, so a leader that lost contact with its peers
        kept accepting writes -- and a healed partition could then hold two
        divergent state histories, which is the split brain the election logic
        exists to prevent.
        """
        with self._lock:
            # The fence applies to every node, not only deployments that
            # installed an external detector, and not only leaders: with no
            # split_brain_detector set (nothing in the production wiring sets
            # one), a leader that had lost contact with its quorum still
            # stored writes — and so did any non-leader asked to replicate.
            # A node that cannot see a quorum must not diverge its state
            # history, and a leader in that position must step down. A
            # detector, when present, still gets its veto inside
            # _has_quorum_unlocked().
            if not self._has_quorum_unlocked():
                if self._state == CoordinatorState.LEADER:
                    logger.warning(
                        f"{self._id}: refusing state write, quorum lost — "
                        "stepping down to avoid split-brain"
                    )
                    self._state = CoordinatorState.FOLLOWER
                    self._leader_id = None
                else:
                    logger.warning(
                        f"{self._id}: refusing state write, no quorum "
                        "(not leader and cannot confirm a majority)"
                    )
                return
            self._replicated_state[key] = value
            self._replicated_ts[key] = self._hlc.tick()

    def get_replicated_state(self) -> dict[str, Any]:
        """Return the current replicated state."""
        with self._lock:
            return dict(self._replicated_state)

    def on_state_change(self, callback: Callable[[dict], None]) -> None:
        """Register a callback for state replication events."""
        self._on_state_change = callback

    def handle_heartbeat_request(self, sender_id: str, term: int, state: dict | None = None) -> dict:
        """Handle an incoming heartbeat from a peer.

        Args:
            sender_id: The ID of the coordinator sending the heartbeat.
            term: The election term of the sender.
            state: Optional replicated state from the leader.

        Returns:
            A response dict with this coordinator's state.
        """
        with self._lock:
            # Update the sender's last-seen time and (re)admit it. A peer
            # marked offline after a transient timeout — or not yet registered
            # — must re-enter the quorum on its next inbound heartbeat,
            # otherwise a single network blip permanently removes it (B11).
            peer_info = self._peers.get(sender_id)
            if peer_info is None:
                self._peers[sender_id] = {
                    "host": "",
                    "port": 0,
                    "last_seen": time.monotonic(),
                    "online": True,
                }
            else:
                peer_info["last_seen"] = time.monotonic()
                peer_info["online"] = True

            # Raft: if sender has higher term, update our term and become follower
            term_advanced = term > self._current_term
            if term_advanced:
                self._current_term = term
                self._voted_for = None
                if self._state == CoordinatorState.LEADER:
                    logger.info(f"{self._id}: Stepping down, {sender_id} has higher term {term}")
                self._state = CoordinatorState.FOLLOWER

            # Leadership belief used to gate replicated state below. A
            # heartbeat carrying a *new* term can only come from a node that
            # participated in that election, so it identifies the sender as
            # the leader for the new term; at equal terms the lowest-ID
            # tie-break applies. An equal-term probe from a plain follower (or
            # a stale probe from a demoted ex-leader at an old term) never
            # changes the belief.
            if term_advanced or (sender_id < self._id and term >= self._current_term):
                if self._state == CoordinatorState.LEADER:
                    logger.info(
                        f"{self._id}: Stepping down, {sender_id} has lower ID"
                    )
                    self._state = CoordinatorState.FOLLOWER
                self._leader_id = sender_id

            # Apply replicated state from the *recognized leader only*. The
            # old code applied any sender's state whenever this node was a
            # FOLLOWER — no leader check, no term check, plain dict.update —
            # so a demoted ex-leader (or a follower whose copy was stale)
            # regressed standbys' state with its old copy on its next probe.
            # State is accepted only from the node this heartbeat establishes
            # as the leader (recorded above when its ID is lower at an
            # equal-or-higher term, or already on record), and never from a
            # sender behind the current term. HLC-wrapped entries converge
            # by timestamp regardless of which leader proof applies (two
            # former leaders exchanging snapshots must still converge), so
            # wrapped entries are merged whenever this node is a follower.
            if state and self._state == CoordinatorState.FOLLOWER and term >= self._current_term:
                is_recognized_leader = sender_id == self._leader_id
                applied: dict[str, Any] = {}
                for key, raw in state.items():
                    # HLC-wrapped entry: converge by stamp, not arrival. Two
                    # wire shapes are supported: the transport shape
                    # {"_hlc_value": v, "_hlc_ts": wire} and the snapshot
                    # shape (value, wire) from direct heartbeat callers. A
                    # 2-tuple only counts as a snapshot when its second
                    # element is a valid HLC wire triple — plain replicated
                    # values (e.g. ["llama", "mistral"]) must not be treated
                    # as stamps.
                    remote_ts: Timestamp | None = None
                    value: Any = raw
                    is_wrapped = False
                    if isinstance(raw, dict) and "_hlc_value" in raw:
                        value = raw["_hlc_value"]
                        wire = raw.get("_hlc_ts")
                        remote_ts = Timestamp.from_wire(wire) if wire is not None else None
                        is_wrapped = True
                    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
                        try:
                            remote_ts = Timestamp.from_wire(raw[1])
                        except Exception:
                            remote_ts = None
                        else:
                            value = raw[0]
                            is_wrapped = True
                    if is_wrapped:
                        # HLC-wrapped entry: converge by stamp, not arrival.
                        if remote_ts is not None:
                            self._hlc.observe(remote_ts)
                        local_ts = self._replicated_ts.get(key)
                        if remote_ts is None or local_ts is None or remote_ts > local_ts:
                            self._replicated_state[key] = value
                            if remote_ts is not None:
                                self._replicated_ts[key] = remote_ts
                            applied[key] = value
                    else:
                        if not is_recognized_leader:
                            continue
                        # Legacy plain payload (pre-HLC peer): apply as before.
                        self._replicated_state[key] = raw
                        self._replicated_ts.setdefault(key, self._hlc.tick())
                        applied[key] = raw
                if applied and self._on_state_change:
                    try:
                        self._on_state_change(applied)
                    except Exception as e:
                        logger.warning(f"State change callback error: {e}")

            return {
                "coordinator_id": self._id,
                "state": self._state.value,
                "term": self._current_term,
                "leader_id": self._leader_id,
            }

    def save_election_state(self, path: str = ".distllm_election.json") -> None:
        """Persist election state to survive restarts."""
        with self._lock:
            data = {
                "coordinator_id": self._id,
                "current_term": self._current_term,
                "voted_for": self._voted_for,
                "leader_id": self._leader_id,
                "initial_cluster_size": self._initial_cluster_size,
            }
        try:
            Path(path).write_text(json.dumps(data, indent=2))
        except OSError as e:
            logger.warning(f"Failed to save election state: {e}")

    def load_election_state(self, path: str = ".distllm_election.json") -> None:
        """Restore election state after restart."""
        try:
            data = json.loads(Path(path).read_text())
            with self._lock:
                self._current_term = data.get("current_term", 0)
                self._voted_for = data.get("voted_for")
                self._initial_cluster_size = data.get("initial_cluster_size", 1)
            logger.info(f"Loaded election state: term={self._current_term}")
        except (FileNotFoundError, json.JSONDecodeError):
            pass

    def stats(self) -> dict:
        """Return election statistics."""
        with self._lock:
            return {
                "coordinator_id": self._id,
                "state": self._state.value,
                "leader_id": self._leader_id,
                "current_term": self._current_term,
                "peers": len(self._peers),
                "peer_list": list(self._peers.keys()),
                "replicated_keys": len(self._replicated_state),
            }

    def _election_loop(self) -> None:
        """Background loop that runs heartbeats and elects leaders."""
        while self._running:
            try:
                time.sleep(self._heartbeat_interval_s)
                if not self._running:
                    break
                self._run_election_round()
            except Exception as e:
                logger.warning(f"HA election error: {e}")

    def _probe_peer(self, peer_id: str, info: dict[str, Any]) -> bool:
        """Send an outbound heartbeat to a peer and refresh its liveness.

        The peer is only treated as alive when the transport succeeds. On
        success its ``last_seen`` is refreshed (mirroring an inbound
        heartbeat) and a higher term reported by the peer is adopted so a
        low-term node cannot believe it is the leader.

        Returns:
            ``True`` if the peer responded, ``False`` otherwise.
        """
        if self._heartbeat_transport is None:
            return False
        try:
            with self._lock:
                payload = {
                    "coordinator_id": self._id,
                    "term": self._current_term,
                    # Only a leader has authoritative state to offer. Attaching
                    # it on every node let follower-to-follower probes carry
                    # stale copies of cluster state around the ring, which any
                    # receiving standby would apply (see handle_heartbeat_request).
                    "state": (
                        {
                            k: (
                                {"_hlc_value": v, "_hlc_ts": self._replicated_ts[k].to_wire()}
                                if k in self._replicated_ts
                                else v
                            )
                            for k, v in self._replicated_state.items()
                        }
                        if self._state == CoordinatorState.LEADER
                        else {}
                    ),
                }
            resp = self._heartbeat_transport(peer_id, info["host"], info["port"], payload)
            with self._lock:
                if peer_id not in self._peers:
                    return False
                self._peers[peer_id]["last_seen"] = time.monotonic()
                self._peers[peer_id]["online"] = True
                if isinstance(resp, dict):
                    peer_term = resp.get("term", 0)
                    if peer_term > self._current_term:
                        self._current_term = peer_term
                        self._voted_for = None
                        if self._state == CoordinatorState.LEADER:
                            logger.info(
                                f"{self._id}: Stepping down, {peer_id} reports term {peer_term}"
                            )
                        self._state = CoordinatorState.FOLLOWER
                    # Learn the current leader from the peer's response so a
                    # follower can recognize leader-pushed state even when the
                    # leader's ID is higher than its own (the lower-ID rule
                    # alone cannot establish that belief). A demoted node must
                    # not overwrite it with its own stale view.
                    resp_leader = resp.get("leader_id")
                    if not resp_leader and resp.get("state") == "leader":
                        resp_leader = peer_id
                    if (
                        resp_leader
                        and resp_leader != self._id
                        and resp.get("term", 0) >= self._current_term
                        and self._state != CoordinatorState.LEADER
                    ):
                        self._leader_id = resp_leader
            return True
        except Exception as e:  # noqa: BLE001 - transport failures are expected
            logger.debug(f"{self._id}: heartbeat probe to {peer_id} failed: {e}")
            return False

    def _run_election_round(self) -> None:
        """Run one round of the election protocol.

        Implements a simple leader election:
        1. Actively probe peers for liveness (outbound heartbeats)
        2. Mark peers offline that haven't been heard from within timeout
           (they are kept in membership and re-admitted on any heartbeat)
        3. Among alive peers (including self), lowest ID becomes leader
        4. Fail closed: never self-elect without a confirmed majority
        """
        # Probe peers outside the lock — network I/O must not block election
        # bookkeeping for concurrent callers.
        with self._lock:
            peers_snapshot = {pid: dict(info) for pid, info in self._peers.items()}
        for pid, info in peers_snapshot.items():
            self._probe_peer(pid, info)

        with self._lock:
            now = time.monotonic()

            # Mark stale peers offline rather than evicting them (B11). A node
            # that missed one election timeout must remain recoverable via its
            # next inbound heartbeat or a successful outbound probe; deleting
            # it here would let a transient network blip permanently remove it
            # from the quorum.
            for pid, info in self._peers.items():
                if now - info["last_seen"] > self._election_timeout_s:
                    if info.get("online", False):
                        logger.info(f"{self._id}: Peer {pid} timed out, marking offline")
                    info["online"] = False

            # Count alive nodes (including self). Offline peers stay in
            # membership but are excluded from the liveness quorum.
            alive_ids = sorted(
                [self._id]
                + [
                    pid
                    for pid, info in self._peers.items()
                    if info.get("online", False)
                ]
            )
            total_alive = len(alive_ids)

            # Split-brain prevention: require a quorum of the *fixed* initial
            # cluster membership. A coordinator must never self-elect without
            # a confirmed majority — even if every peer has been evicted,
            # ``_initial_cluster_size`` (and therefore the quorum) does not
            # shrink, so a partitioned minority stays FOLLOWER.
            quorum = (self._initial_cluster_size // 2) + 1
            if total_alive < quorum:
                logger.warning(
                    f"{self._id}: No quorum ({total_alive} alive, need {quorum} "
                    f"of {self._initial_cluster_size} initial). "
                    f"Staying as FOLLOWER to prevent split-brain."
                )
                if self._state == CoordinatorState.LEADER:
                    logger.info(f"{self._id}: Stepping down — lost quorum")
                    self._state = CoordinatorState.FOLLOWER
                    self._leader_id = None
                return

            # Simple election: lowest ID among alive peers is leader
            new_leader = alive_ids[0] if alive_ids else self._id

            old_state = self._state
            if new_leader == self._id:
                if self._state != CoordinatorState.LEADER:
                    self._current_term += 1
                    self._voted_for = self._id
                    logger.info(f"{self._id}: Elected as leader (term={self._current_term})")
                self._state = CoordinatorState.LEADER
            else:
                if self._state == CoordinatorState.LEADER:
                    logger.info(f"{self._id}: Stepping down, {new_leader} is leader")
                self._state = CoordinatorState.FOLLOWER

            self._leader_id = new_leader

            # Log state transitions
            if old_state != self._state:
                logger.info(
                    f"{self._id}: State transition {old_state.value} → {self._state.value} "
                    f"(leader={new_leader}, term={self._current_term}, peers={len(self._peers)})"
                )
