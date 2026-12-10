"""Regression tests: UsageMeter lost updates across processes.

The verified defect (CLI regression ledger 2026-11-14, CRITICAL):
``distllm config quota list`` read each process's in-memory ``TenantUsage``
cache, while every write upserted the WHOLE tenant row with absolute values
(``_sqlite_upsert_tenant``).  The live server and short-lived CLI processes
therefore overwrote each other's increments — ``config quota list`` reported
25913 requests / $4.5900 while ``config quota invoice`` billed 28376 /
$5.0009 (~8.7% silent understatement), and ``check_quota`` (daily-token and
monthly-budget enforcement) read the same stale cache.

These tests pin the fixed contract:

* concurrent increments from independent ``UsageMeter`` instances are never
  lost (total == sum of all increments),
* ``quota list`` (``all_tenants``/``tenant_usage``) agrees with
  ``quota invoice``/export for the same tenant,
* quota enforcement sees increments written by *other* processes,
* databases left under-counted by the pre-fix build are healed at startup,
* record ids are process-unique so concurrent INSERTs never collide.
"""

from __future__ import annotations

import sqlite3
import threading

import pytest

from distllm.core.usage_meter import (
    SQLITE_SCHEMA,
    QuotaLimit,
    UsageMeter,
)


@pytest.fixture()
def db_path(tmp_path):
    return str(tmp_path / "usage.db")


def test_concurrent_increments_from_two_instances_not_lost(db_path):
    """Instance A adds N, instance B adds M; the total must be N+M.

    Each instance is a separate ``UsageMeter`` (a separate SQLite connection),
    which is exactly the server/CLI overlap that lost updates before.
    """
    meter_a = UsageMeter(storage_path=db_path)
    meter_b = UsageMeter(storage_path=db_path)

    n_requests, m_requests = 7, 5
    for _ in range(n_requests):
        meter_a.record_request("tenant-1", "model-x", input_tokens=100, output_tokens=10)
    for _ in range(m_requests):
        meter_b.record_request("tenant-1", "model-x", input_tokens=50, output_tokens=5)

    # A third, fresh instance reads like a CLI invocation would.
    reader = UsageMeter(storage_path=db_path)
    usage = reader.tenant_usage("tenant-1")

    assert usage is not None
    assert usage.total_requests == n_requests + m_requests
    assert usage.total_input_tokens == n_requests * 100 + m_requests * 50
    assert usage.total_output_tokens == n_requests * 10 + m_requests * 5
    expected_cost = (
        n_requests * (100 / 1000 * reader._input_price + 10 / 1000 * reader._output_price)
        + m_requests * (50 / 1000 * reader._input_price + 5 / 1000 * reader._output_price)
    )
    assert usage.total_cost == pytest.approx(expected_cost, abs=1e-6)
    assert usage.daily_tokens.get(
        __import__("datetime").datetime.now().strftime("%Y-%m-%d")
    ) == n_requests * 110 + m_requests * 55


def test_concurrent_threads_on_separate_instances_not_lost(db_path):
    """Interleaved writes from threads on independent connections lose nothing.

    ``busy_timeout`` serializes the writers; the atomic ``col = col + ?``
    upsert is what makes the result exact.
    """
    writers = 4
    per_writer = 10
    errors: list[BaseException] = []

    def _write(meter: UsageMeter) -> None:
        try:
            for _ in range(per_writer):
                meter.record_request("tenant-t", "m", input_tokens=10, output_tokens=1)
        except BaseException as exc:  # noqa: BLE001 - surfaced below
            errors.append(exc)

    meters = [UsageMeter(storage_path=db_path) for _ in range(writers)]
    threads = [threading.Thread(target=_write, args=(m,)) for m in meters]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    usage = UsageMeter(storage_path=db_path).tenant_usage("tenant-t")
    assert usage is not None
    assert usage.total_requests == writers * per_writer
    assert usage.total_input_tokens == writers * per_writer * 10


def test_quota_list_matches_invoice(db_path):
    """Acceptance check: list/show numbers == invoice numbers (same tenant)."""
    meter_a = UsageMeter(storage_path=db_path)
    meter_b = UsageMeter(storage_path=db_path)
    meter_a.record_request("tenant-bill", "m", input_tokens=1000, output_tokens=200)
    meter_b.record_request("tenant-bill", "m", input_tokens=300, output_tokens=40)
    meter_a.record_request("tenant-bill", "m", input_tokens=7, output_tokens=3)

    meter = UsageMeter(storage_path=db_path)
    listed = {t.tenant_id: t for t in meter.all_tenants()}["tenant-bill"]
    shown = meter.tenant_usage("tenant-bill")
    invoice = meter.generate_invoice("tenant-bill", period_start=0.0)
    report = meter.generate_report(tenant_id="tenant-bill", period_start=0.0)

    for view in (listed, shown):
        assert view is not None
        assert view.total_requests == invoice["total_requests"] == report["total_requests"]
        assert view.total_input_tokens == invoice["total_input_tokens"]
        assert view.total_output_tokens == invoice["total_output_tokens"]
        assert view.total_cost == pytest.approx(invoice["total_cost"], abs=1e-4)


def test_quota_list_matches_export_csv(db_path):
    """Export CSV covers every record list counts — no phantom/omitted rows."""
    a = UsageMeter(storage_path=db_path)
    b = UsageMeter(storage_path=db_path)
    a.record_request("tenant-exp", "m", input_tokens=5, output_tokens=5)
    b.record_request("tenant-exp", "m", input_tokens=6, output_tokens=6)

    meter = UsageMeter(storage_path=db_path)
    listed = meter.tenant_usage("tenant-exp")
    csv_text = meter.export_csv(tenant_id="tenant-exp", period_start=0.0)
    rows = [line for line in csv_text.splitlines()[1:] if line]
    assert listed is not None
    assert listed.total_requests == len(rows) == 2


def test_check_quota_daily_tokens_sees_other_process_increments(db_path):
    """Daily-token enforcement must count increments from other processes."""
    burner = UsageMeter(storage_path=db_path)
    for _ in range(3):
        burner.record_request("tenant-d", "m", input_tokens=100, output_tokens=0)

    enforcer = UsageMeter(storage_path=db_path)
    enforcer.set_quota("tenant-d", QuotaLimit(tenant_id="tenant-d", max_tokens_per_day=250))
    allowed, reason = enforcer.check_quota("tenant-d")
    assert allowed is False
    assert "daily token limit" in reason


def test_check_quota_monthly_budget_sees_other_process_increments(db_path):
    """Monthly-budget enforcement must count spend from other processes."""
    burner = UsageMeter(storage_path=db_path)
    burner.record_request("tenant-m", "m", input_tokens=100_000, output_tokens=10_000)

    enforcer = UsageMeter(storage_path=db_path)
    enforcer.set_quota(
        "tenant-m", QuotaLimit(tenant_id="tenant-m", cost_budget_per_month=0.01)
    )
    allowed, reason = enforcer.check_quota("tenant-m")
    assert allowed is False
    assert "monthly budget" in reason


def test_legacy_under_counted_db_is_healed_at_startup(db_path):
    """A DB written by the pre-fix build (lost updates) is repaired on open."""
    conn = sqlite3.connect(db_path)
    conn.executescript(SQLITE_SCHEMA)
    conn.execute(
        "INSERT INTO usage_records (record_id, tenant_id, input_tokens, output_tokens, "
        "total_tokens, cost, timestamp) VALUES ('r1','legacy',100,20,120,0.5,1794670000.0)"
    )
    conn.execute(
        "INSERT INTO usage_records (record_id, tenant_id, input_tokens, output_tokens, "
        "total_tokens, cost, timestamp) VALUES ('r2','legacy',10,5,15,0.25,1794670100.0)"
    )
    # The stale cache the old code left behind: only one increment survived.
    conn.execute(
        "INSERT INTO tenant_usage (tenant_id, total_input_tokens, total_output_tokens, "
        "total_requests, total_cost, daily_tokens) "
        "VALUES ('legacy', 5, 5, 1, 0.01, '{}')"
    )
    conn.commit()
    conn.close()

    meter = UsageMeter(storage_path=db_path)
    usage = meter.tenant_usage("legacy")
    invoice = meter.generate_invoice("legacy", period_start=0.0)
    assert usage is not None
    assert (usage.total_requests, usage.total_input_tokens, usage.total_output_tokens) == (
        2, 110, 25,
    )
    assert usage.total_cost == pytest.approx(0.75, abs=1e-9)
    assert invoice["total_requests"] == 2

    # Re-opening must not double-count (heal is idempotent).
    again = UsageMeter(storage_path=db_path).tenant_usage("legacy")
    assert again is not None
    assert (again.total_requests, again.total_input_tokens) == (2, 110)


def test_record_ids_unique_across_independent_instances(db_path):
    """Two processes minting ids in the same second must not collide.

    The old id was ``usage-<unix_ts>-<process_local_counter>``; the second
    process's first INSERT then lost its PRIMARY KEY race, silently dropping
    the record (exception logged and swallowed).
    """
    a = UsageMeter(storage_path=db_path)
    b = UsageMeter(storage_path=db_path)
    ra = a.record_request("tenant-id", "m", input_tokens=1, output_tokens=1)
    rb = b.record_request("tenant-id", "m", input_tokens=2, output_tokens=2)

    assert ra.record_id != rb.record_id
    reader = UsageMeter(storage_path=db_path)
    ids = {r.record_id for r in reader.records(tenant_id="tenant-id", limit=10)}
    assert ids == {ra.record_id, rb.record_id}
    assert reader.tenant_usage("tenant-id").total_requests == 2


def test_record_and_aggregate_commit_together(db_path):
    """A failed aggregate write must not leave an orphan record row."""
    meter = UsageMeter(storage_path=db_path)
    meter.record_request("tenant-ok", "m", input_tokens=1, output_tokens=1)

    # Force the aggregate statement to fail; the record INSERT must roll back.
    original = meter._sqlite_increment_tenant

    def _boom(*args, **kwargs):
        raise sqlite3.OperationalError("synthetic aggregate failure")

    meter._sqlite_increment_tenant = _boom  # type: ignore[method-assign]
    meter.record_request("tenant-crash", "m", input_tokens=5, output_tokens=5)
    meter._sqlite_increment_tenant = original  # type: ignore[method-assign]

    reader = UsageMeter(storage_path=db_path)
    assert reader.tenant_usage("tenant-crash") is None
    assert reader.records(tenant_id="tenant-crash") == []
    # The earlier healthy write is untouched.
    assert reader.tenant_usage("tenant-ok").total_requests == 1
