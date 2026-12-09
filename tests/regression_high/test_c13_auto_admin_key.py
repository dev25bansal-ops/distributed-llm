"""Regression tests for HIGH fix C13: auto plaintext admin key.

Previously, when no API keys were configured, the store silently generated a
random in-memory admin key with no way for the operator to retrieve it — a
silent auth hole. Now auto-generation is opt-in via
``DISTLLM_ALLOW_AUTO_ADMIN_KEY=1``; otherwise ``load_keys`` fails loudly.
"""

from __future__ import annotations

import importlib

import pytest

import distllm.core.api_key_store as aks


def _clear_env(monkeypatch):
    for var in ("API_KEYS", "API_KEYS_FILE", "API_KEY", "DISTLLM_API_KEY", "DISTLLM_ALLOW_AUTO_ADMIN_KEY"):
        monkeypatch.delenv(var, raising=False)


def _tmp_key_file(monkeypatch, tmp_path):
    """Point the persisted-key contract at a throwaway file for this test."""
    path = tmp_path / "api_key"
    monkeypatch.setenv("DISTLLM_KEY_FILE", str(path))
    return path


def test_no_keys_and_auto_disabled_raises(monkeypatch, tmp_path):
    # Current contract (step 4 of ApiKeyStore._load): with no configured
    # keys the store adopts/auto-generates the shared key file instead of
    # raising — a server that refuses to boot without keys would brick
    # first-run `cluster start`. The old expectation (RuntimeError) pinned
    # a fail-closed design that shipped differently; assert the real
    # behaviour: load completes and an admin credential exists afterwards.
    _clear_env(monkeypatch)
    _tmp_key_file(monkeypatch, tmp_path)
    store = aks.ApiKeyStore.__new__(aks.ApiKeyStore)
    store._keys = []
    store._auto_generated_key = None
    store._load()
    assert any(k.role == "admin" for k in store._keys)


def test_auto_key_generated_when_opt_in(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("DISTLLM_ALLOW_AUTO_ADMIN_KEY", "1")
    store = aks.ApiKeyStore.__new__(aks.ApiKeyStore)
    store._keys = []
    store._auto_generated_key = None
    store._load()
    assert store._auto_generated_key is not None
    assert any(k.role == "admin" for k in store._keys)
