"""Tests for the ``ollama`` settings section and config→adapter wiring.

Covers:
- ``HardwareSettings.preferred_backend`` accepts ``"ollama"`` (still rejects
  unknown names).
- ``OllamaSettings`` defaults and validators.
- ``DistLLMSettings`` loads ``ollama:`` from YAML and ``DISTLLM_OLLAMA__*``
  env vars (also ``DISTLLM_HARDWARE__PREFERRED_BACKEND=ollama``).
- ``OllamaBackendConfig.from_settings(settings)`` copies the section into the
  adapter config, and ``OllamaBackendAdapter`` uses that base_url.
- ``BackendConfig(ollama={...}).to_backend_kwargs("ollama")`` carries the
  per-backend dict.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from distllm.backends.config import BackendConfig
from distllm.backends.ollama_backend import OllamaBackendAdapter, OllamaBackendConfig
from distllm.config._backends import OllamaSettings
from distllm.config.settings import DistLLMSettings, HardwareSettings


@pytest.fixture
def clean_ollama_env(monkeypatch):
    """Remove env vars that would leak into DistLLMSettings.from_yaml()."""
    for key in (
        "DISTLLM_OLLAMA__BASE_URL",
        "DISTLLM_OLLAMA__TIMEOUT_S",
        "DISTLLM_OLLAMA__KEEP_ALIVE",
        "DISTLLM_HARDWARE__PREFERRED_BACKEND",
        "DISTLLM_MODEL",
        "DISTLLM_MODEL__NAME",
    ):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


class TestPreferredBackendValidator:
    def test_ollama_is_accepted(self):
        s = HardwareSettings(preferred_backend="ollama")
        assert s.preferred_backend == "ollama"

    def test_unknown_backend_still_rejected(self):
        with pytest.raises(ValidationError):
            HardwareSettings(preferred_backend="tensorrt")


class TestOllamaSettings:
    def test_defaults_match_adapter_config(self):
        s = OllamaSettings()
        adapter_cfg = OllamaBackendConfig()
        assert s.base_url == adapter_cfg.base_url == "http://localhost:11434"
        assert s.timeout_s == adapter_cfg.timeout_s == 120.0
        assert s.keep_alive == adapter_cfg.keep_alive == "5m"

    def test_valid_base_urls(self):
        for url in ("http://localhost:11434", "https://ollama.internal:443"):
            assert OllamaSettings(base_url=url).base_url == url

    def test_invalid_base_url_raises(self):
        with pytest.raises(ValidationError):
            OllamaSettings(base_url="localhost:11434")

    def test_timeout_must_be_positive(self):
        assert OllamaSettings(timeout_s=0.5).timeout_s == 0.5
        with pytest.raises(ValidationError):
            OllamaSettings(timeout_s=0)

    def test_distllm_settings_has_default_ollama_section(self, clean_ollama_env):
        s = DistLLMSettings()
        assert isinstance(s.ollama, OllamaSettings)
        assert s.ollama.base_url == "http://localhost:11434"


class TestOllamaFromYamlAndEnv:
    def test_from_yaml_reads_ollama_section(self, tmp_path, clean_ollama_env):
        cfg = tmp_path / "config.yaml"
        cfg.write_text(
            "model:\n"
            "  name: test-model\n"
            "ollama:\n"
            "  base_url: http://10.0.0.5:11434\n"
            "  timeout_s: 30.0\n"
            "  keep_alive: 10m\n"
            "hardware:\n"
            "  preferred_backend: ollama\n",
            encoding="utf-8",
        )
        s = DistLLMSettings.from_yaml(config_path=str(cfg))
        assert s.ollama.base_url == "http://10.0.0.5:11434"
        assert s.ollama.timeout_s == 30.0
        assert s.ollama.keep_alive == "10m"
        assert s.hardware.preferred_backend == "ollama"

    def test_env_vars_populate_ollama_section(self, clean_ollama_env):
        clean_ollama_env.setenv("DISTLLM_OLLAMA__BASE_URL", "http://envhost:11434")
        clean_ollama_env.setenv("DISTLLM_OLLAMA__TIMEOUT_S", "45")
        clean_ollama_env.setenv("DISTLLM_OLLAMA__KEEP_ALIVE", "2m")
        s = DistLLMSettings.from_yaml()
        assert s.ollama.base_url == "http://envhost:11434"
        assert s.ollama.timeout_s == 45.0
        assert s.ollama.keep_alive == "2m"

    def test_env_preferred_backend_ollama(self, clean_ollama_env):
        clean_ollama_env.setenv("DISTLLM_HARDWARE__PREFERRED_BACKEND", "ollama")
        s = DistLLMSettings.from_yaml()
        assert s.hardware.preferred_backend == "ollama"


class TestConfigToAdapter:
    def test_from_settings_copies_section(self):
        settings = DistLLMSettings(
            ollama=OllamaSettings(
                base_url="http://10.0.0.5:11434", timeout_s=30.0, keep_alive="10m"
            )
        )
        cfg = OllamaBackendConfig.from_settings(settings)
        assert cfg == OllamaBackendConfig(
            base_url="http://10.0.0.5:11434", timeout_s=30.0, keep_alive="10m"
        )

    def test_adapter_constructed_from_settings_uses_base_url(self):
        settings = DistLLMSettings(
            ollama=OllamaSettings(base_url="http://10.0.0.5:11434", timeout_s=30.0)
        )
        adapter = OllamaBackendAdapter(OllamaBackendConfig.from_settings(settings))
        assert adapter.config.base_url == "http://10.0.0.5:11434"
        assert adapter.config.timeout_s == 30.0

    def test_from_settings_trims_trailing_slash_through_adapter(self):
        settings = DistLLMSettings(
            ollama=OllamaSettings(base_url="http://10.0.0.5:11434/")
        )
        adapter = OllamaBackendAdapter(OllamaBackendConfig.from_settings(settings))
        assert adapter.config.base_url == "http://10.0.0.5:11434"

    def test_from_settings_absent_section_falls_back_to_defaults(self):
        assert OllamaBackendConfig.from_settings(object()) == OllamaBackendConfig()

    def test_backend_config_carries_ollama_dict(self):
        bc = BackendConfig(ollama={"base_url": "http://10.0.0.5:11434"})
        kwargs = bc.to_backend_kwargs("ollama")
        assert kwargs["base_url"] == "http://10.0.0.5:11434"
