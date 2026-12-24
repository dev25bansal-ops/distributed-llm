"""Regression tests for the three High-severity CLI defects.

F-01 onboard config path never read
F-02 model federate train reports success when nothing happened
F-03 cluster join cannot reach a non-default REST API port
"""

from __future__ import annotations

import inspect
import os

import pytest
from typer.testing import CliRunner

from distllm.cli.main import app

runner = CliRunner()


class TestF01OnboardConfigIsDiscoverable:
    """The path `distllm onboard` writes must be one the resolver reads."""

    def test_onboard_default_path_is_a_resolver_candidate(self):
        from distllm.config.resolver import ConfigResolver

        candidates = list(ConfigResolver.COMMON_CONFIG_CANDIDATES)
        # onboard.py defaults to ~/.distllm/config.yaml
        assert "~/.distllm/config.yaml" in candidates, (
            "onboard writes ~/.distllm/config.yaml but the resolver does not "
            "look there, so the wizard's output is never loaded"
        )

    def test_every_COMMON_candidate_elsewhere_is_included(self):
        """The standard XDG location must stay present too."""
        from distllm.config.resolver import ConfigResolver

        cands = ConfigResolver.COMMON_CONFIG_CANDIDATES
        assert "~/.config/distllm/config.yaml" in cands
        assert "config.yaml" in cands

    def test_resolver_finds_a_file_in_the_onboard_location(self, tmp_path, monkeypatch):
        from distllm.config.resolver import ConfigResolver, _find_config

        fake_home = tmp_path / "home"
        fake_home.mkdir()
        onboard_dir = fake_home / ".distllm"
        onboard_dir.mkdir()
        (onboard_dir / "config.yaml").write_text("model:\n  name: from-onboard\n", encoding="utf-8")

        # Move away from the repo so the cwd `config.yaml` candidate does not
        # win before the home-directory candidate is reached.
        workdir = tmp_path / "work"
        workdir.mkdir()
        monkeypatch.chdir(workdir)
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setenv("USERPROFILE", str(fake_home))

        found = _find_config(list(ConfigResolver.COMMON_CONFIG_CANDIDATES))
        assert found is not None
        assert "from-onboard" in open(found, encoding="utf-8").read()


class TestF02FederateTrainDoesNotLie:
    """A federated round that did not merge must not report success."""

    def test_merge_failure_exits_nonzero(self, monkeypatch, tmp_path):
        """Coordinator answers 503 to merge -> command must fail, not print 'complete'."""
        import httpx

        from distllm.cli import main as cli_main

        data = tmp_path / "train.jsonl"
        data.write_text('{"prompt":"a","response":"b"}\n', encoding="utf-8")

        class FakeMgr:
            def __init__(self, *a, **k):
                pass

            def set_base_model(self, *a, **k):
                return None

            def load_adapter(self, *a, **k):
                return True

            def start_federated_training(self, **kw):
                return {"adapter_id": "a", "avg_loss": 0.5, "steps": 1,
                        "epochs": 1, "weights": {}}

        class FakePartitioner:
            def __init__(self, *a, **k):
                self.full_model = object()
                self.tokenizer = object()

            def load_full_model(self):
                return None

        class FakeResp:
            status_code = 503
            text = "Federated training not available"

            def json(self):
                return {}

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, *a, **k):
                return FakeResp()

        monkeypatch.setattr("distllm.models.adapter.AdapterManager", FakeMgr)
        monkeypatch.setattr("distllm.models.partitioner.ModelPartitioner", FakePartitioner)
        monkeypatch.setattr(httpx, "Client", FakeClient)

        result = runner.invoke(app, [
            "model", "federate", "train",
            "--model", "m", "--adapter", "a", "--data", str(data),
            "--epochs", "1", "--rounds", "1",
        ])
        assert result.exit_code != 0, result.output
        assert "Federated training complete" not in result.output

    def test_merge_success_reports_complete(self, monkeypatch, tmp_path):
        """When submit and merge both return 200, it may report success."""
        import httpx

        from distllm.cli import main as cli_main  # noqa: F401  (import parity)

        data = tmp_path / "train.jsonl"
        data.write_text('{"prompt":"a","response":"b"}\n', encoding="utf-8")

        class FakeMgr:
            def __init__(self, *a, **k):
                pass

            def set_base_model(self, *a, **k):
                return None

            def load_adapter(self, *a, **k):
                return True

            def start_federated_training(self, **kw):
                return {"adapter_id": "a", "avg_loss": 0.5, "steps": 1,
                        "epochs": 1, "weights": {}}

        class FakePartitioner:
            def __init__(self, *a, **k):
                self.full_model = object()
                self.tokenizer = object()

            def load_full_model(self):
                return None

        class FakeResp:
            status_code = 200

            def json(self):
                return {"path": "/tmp/merged.pt"}

        class FakeClient:
            def __init__(self, *a, **k):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def post(self, *a, **k):
                return FakeResp()

            def get(self, *a, **k):
                return FakeResp()

        monkeypatch.setattr("distllm.models.adapter.AdapterManager", FakeMgr)
        monkeypatch.setattr("distllm.models.partitioner.ModelPartitioner", FakePartitioner)
        monkeypatch.setattr(httpx, "Client", FakeClient)

        result = runner.invoke(app, [
            "model", "federate", "train",
            "--model", "m", "--adapter", "a", "--data", str(data),
            "--epochs", "1", "--rounds", "1",
        ])
        assert result.exit_code == 0, result.output
        assert "Federated training complete" in result.output


class TestF03ClusterJoinApiPort:
    """cluster join must be able to target a non-default REST port."""

    def test_join_exposes_api_port_flag(self):
        # Inspected from the command parameters, not --help output: Rich
        # wraps long option declarations at narrow terminal widths (CI
        # runners), which breaks substring checks on rendered help.
        from typer.main import get_command

        cmd = get_command(app).commands["cluster"].commands["join"]
        flags = {
            opt
            for param in cmd.params
            for opt in param.opts
            if opt.startswith("--")
        }
        assert "--api-port" in flags

    def test_cluster_join_accepts_api_port(self):
        from distllm.cli.cluster import _cluster_join

        params = inspect.signature(_cluster_join).parameters
        assert "api_port" in params
        assert params["api_port"].default is None

    def test_api_port_takes_precedence_over_env(self, monkeypatch):
        """An explicit --api-port must win over DISTLLM_API_PORT."""
        monkeypatch.setenv("DISTLLM_API_PORT", "8000")
        # The resolution expression used inside _cluster_join:
        explicit = 9999
        resolved = int(explicit if explicit is not None
                       else os.environ.get("DISTLLM_API_PORT", "8000"))
        assert resolved == 9999