"""Fine-tuning worker must fail honestly, never fabricate a trained adapter.

The coordinator exposes no ``fine_tune()`` entry point yet, so
``_process_job`` marks jobs ``failed`` with a clear error instead of the
previous behavior: sleep 0.5s, invent an adapter path, report success.
"""

from __future__ import annotations

import pytest

from distllm.api.api_state import g
from distllm.api.persistent_store import PersistentStore
from distllm.api.routes import fine_tuning


@pytest.fixture
def store_with_job(monkeypatch):
    store = PersistentStore(db_path=":memory:")
    monkeypatch.setattr(fine_tuning, "get_store", lambda: store)
    monkeypatch.setattr(g, "coordinator", object())

    store.save_file(
        "file-123",
        {
            "id": "file-123",
            "filename": "train.jsonl",
            "purpose": "fine-tune",
            "bytes": 42,
            "status": "processed",
        },
    )
    store.save_fine_tuning_job(
        "ft-job-1",
        {
            "id": "ft-job-1",
            "owner": "key-a",
            "model": "base-model",
            "status": "queued",
            "training_file": "file-123",
            "validation_file": None,
            "hyperparameters": {},
            "error": None,
            "result_files": [],
            "fine_tuned_model": None,
        },
    )
    yield store


def test_worker_marks_job_failed_without_training_entry_point(store_with_job) -> None:
    store = store_with_job
    job = store.list_fine_tuning_jobs(limit=5)[0]

    fine_tuning._process_job(job)

    updated = store.list_fine_tuning_jobs(limit=5)[0]
    assert updated["status"] == "failed"
    assert "fine_tune" in (updated.get("error") or "")
    # No fabricated success artifacts.
    assert not updated.get("fine_tuned_model")
    assert updated.get("result_files") in ([], None)


def test_worker_fails_when_coordinator_missing(store_with_job, monkeypatch) -> None:
    store = store_with_job
    monkeypatch.setattr(g, "coordinator", None)
    job = store.list_fine_tuning_jobs(limit=5)[0]

    fine_tuning._process_job(job)

    updated = store.list_fine_tuning_jobs(limit=5)[0]
    assert updated["status"] == "failed"
    assert "Coordinator not available" in (updated.get("error") or "")
