"""Tests for the distllm-one-api integration (integrations/one-api).

Covers the two explicit ``apply()`` modes:
- No admin URL -> prints config JSON for manual setup (no HTTP call).
- Admin URL set -> POSTs to ``{admin_url}/api/channel`` with optional
  ``Authorization: Bearer <admin_token>``; raises OneApiRegistrationError on
  transport errors or non-2xx responses instead of silently returning.
"""

from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

_SRC = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "integrations",
    "one-api",
    "src",
)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from distllm_one_api import (  # noqa: E402
    DistLLMProviderConfig,
    OneApiRegistrationError,
)


class TestManualMode:
    def test_no_admin_url_prints_config_and_makes_no_http_call(self, capsys, monkeypatch):
        monkeypatch.delenv("DISTLLM_ONEAPI_ADMIN_URL", raising=False)
        monkeypatch.delenv("DISTLLM_ONEAPI_ADMIN_TOKEN", raising=False)

        cfg = DistLLMProviderConfig(base_url="http://localhost:8000/v1", api_key="sk-x")
        with patch("httpx.post") as mock_post:
            cfg.apply()
        assert mock_post.call_count == 0
        out = capsys.readouterr().out
        assert "Apply this configuration" not in out
        assert "apply this configuration to one-api manually" in out.lower()
        # The printed payload is valid JSON matching to_oneapi_config()
        json_start = out.index("{")
        json_end = out.index("\n}", json_start) + 2
        printed = json.loads(out[json_start:json_end])
        assert printed == cfg.to_oneapi_config()

    def test_admin_token_not_leaked_in_config_dict(self):
        cfg = DistLLMProviderConfig(admin_url="http://oneapi", admin_token="secret-tok")
        assert "admin_token" not in cfg.to_oneapi_config()
        assert "secret-tok" not in json.dumps(cfg.to_oneapi_config())


class TestAutoRegister:
    def test_success_posts_with_bearer_token(self, monkeypatch):
        monkeypatch.setenv("DISTLLM_ONEAPI_ADMIN_URL", "http://oneapi:8080")
        monkeypatch.setenv("DISTLLM_ONEAPI_ADMIN_TOKEN", "admin-tok")

        cfg = DistLLMProviderConfig(base_url="http://localhost:8000/v1", api_key="sk-x")
        resp = SimpleNamespace(status_code=200, text="ok")
        with patch("httpx.post", return_value=resp) as mock_post:
            cfg.apply()

        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        assert args[0] == "http://oneapi:8080/api/channel"
        assert kwargs["json"] == cfg.to_oneapi_config()
        assert kwargs["headers"] == {"Authorization": "Bearer admin-tok"}
        assert kwargs["timeout"] == 10.0

    def test_non_2xx_raises_registration_error(self, monkeypatch):
        monkeypatch.setenv("DISTLLM_ONEAPI_ADMIN_URL", "http://oneapi:8080")
        monkeypatch.delenv("DISTLLM_ONEAPI_ADMIN_TOKEN", raising=False)

        cfg = DistLLMProviderConfig()
        resp = SimpleNamespace(status_code=401, text="unauthorized")
        with patch("httpx.post", return_value=resp), pytest.raises(
            OneApiRegistrationError
        ) as excinfo:
            cfg.apply()
        assert "401" in str(excinfo.value)
        assert "unauthorized" in str(excinfo.value)

    def test_transport_error_raises_registration_error(self, monkeypatch):
        import httpx

        monkeypatch.setenv("DISTLLM_ONEAPI_ADMIN_URL", "http://oneapi:8080")
        monkeypatch.delenv("DISTLLM_ONEAPI_ADMIN_TOKEN", raising=False)

        cfg = DistLLMProviderConfig()
        with patch("httpx.post", side_effect=httpx.ConnectError("refused")), pytest.raises(
            OneApiRegistrationError
        ) as excinfo:
            cfg.apply()
        assert "http://oneapi:8080/api/channel" in str(excinfo.value)

    def test_trailing_slash_in_admin_url_normalized(self, monkeypatch):
        monkeypatch.setenv("DISTLLM_ONEAPI_ADMIN_URL", "http://oneapi:8080/")
        cfg = DistLLMProviderConfig()
        resp = SimpleNamespace(status_code=201, text="created")
        with patch("httpx.post", return_value=resp) as mock_post:
            cfg.apply()
        assert mock_post.call_args[0][0] == "http://oneapi:8080/api/channel"
