"""Tests for the integrations/gpu_spot_orchestrator.py honest-empty contract.

Audit F-071 (fabricated-data fallback): the top-level integrations copy of the
spot orchestrator used to substitute a hardcoded GPU catalogue with invented
prices whenever the Salad API failed.  It now mirrors the
``distllm.cloud.spot_orchestrator`` contract: a failed provider ``list_*.``
call returns ``[]`` and records ``_last_error``, never invented listings, and
``GPUSpotMarket.list_all`` raises when every requested provider failed.
"""

from __future__ import annotations

import os
import sys
from unittest.mock import patch

import pytest

# Make the repo-root `integrations` namespace package importable independent
# of how pytest was invoked.
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from integrations.gpu_spot_orchestrator import (  # noqa: E402
    GPUSpotMarket,
    _RunPodProvider,
    _SaladProvider,
    _VastProvider,
)


class TestSaladHonestEmpty:
    @patch("integrations.gpu_spot_orchestrator._http_get")
    def test_salad_list_failure_returns_empty_and_records_error(self, mock_get):
        mock_get.side_effect = RuntimeError("API unreachable")
        with patch.dict(os.environ, {"SALAD_ORGANIZATION": "myorg", "SALAD_PROJECT": "myproj"}):
            provider = _SaladProvider(api_key="salad-key")
        instances = provider.list_instances()
        assert instances == []
        assert provider._last_error is not None
        assert "API unreachable" in provider._last_error

    def test_salad_has_no_fabricated_fallback_method(self):
        assert not hasattr(_SaladProvider, "_list_fallback")


class TestOtherProvidersHonestEmpty:
    @patch("integrations.gpu_spot_orchestrator._http_get")
    def test_vast_list_failure_returns_empty_and_records_error(self, mock_get):
        mock_get.side_effect = RuntimeError("API unreachable")
        provider = _VastProvider(api_key="test-key")
        assert provider.list_instances() == []
        assert provider._last_error and "API unreachable" in provider._last_error

    @patch("integrations.gpu_spot_orchestrator._http_get")
    def test_runpod_http_list_failure_returns_empty_and_records_error(self, mock_get):
        mock_get.side_effect = RuntimeError("API unreachable")
        provider = _RunPodProvider(api_key="rp-key")
        provider._use_sdk = False
        assert provider.list_instances() == []
        assert provider._last_error and "API unreachable" in provider._last_error


class TestListAllRaisesWhenAllFail:
    @patch("integrations.gpu_spot_orchestrator._http_get")
    def test_list_all_raises_when_every_provider_fails(self, mock_get):
        mock_get.side_effect = RuntimeError("marketplace down")
        market = GPUSpotMarket()
        for prov in ("runpod", "vast", "salad"):
            p = market._get_provider(prov)
            p._use_sdk = False
        with pytest.raises(RuntimeError, match="All marketplace providers failed"):
            market.list_all()

    @patch("integrations.gpu_spot_orchestrator._http_get")
    def test_list_all_partial_failure_returns_empty_for_failed_only(self, mock_get):
        mock_get.side_effect = RuntimeError("marketplace down")
        market = GPUSpotMarket()
        for prov in ("runpod", "vast"):
            p = market._get_provider(prov)
            p._use_sdk = False
        # Only runpod + vast fail (both requested); salad not requested.
        with pytest.raises(RuntimeError):
            market.list_all(providers=["runpod", "vast"])
        # Asking for just one failing provider still raises.
        with pytest.raises(RuntimeError, match="All marketplace providers failed"):
            market.list_all(providers=["runpod"])
