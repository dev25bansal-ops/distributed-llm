"""Startup diagnostics for stale or shadowing CLI installations."""

import importlib.metadata
from pathlib import Path

import distllm
from distllm.cli import main as cli_main


def test_source_version_matches_pyproject():
    """_SOURCE_VERSION is the literal compared against installed metadata;
    it must stay equal to [project].version in pyproject.toml."""
    try:
        import tomllib
    except ModuleNotFoundError:  # Python < 3.11
        import pytest

        pytest.skip("tomllib unavailable")
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert distllm._SOURCE_VERSION == data["project"]["version"]


def test_version_mismatch_warns_without_blocking_dispatch(monkeypatch, capsys):
    """A stale entry point gets both versions and an actionable fix."""
    monkeypatch.setattr(distllm, "_SOURCE_VERSION", "0.7.0")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.6.2.2")
    dispatched = False

    def fake_app():
        nonlocal dispatched
        dispatched = True

    monkeypatch.setattr(cli_main, "app", fake_app)

    cli_main.main()

    assert dispatched
    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert "different installed version" in captured.err
    assert "0.6.2.2" in captured.err
    assert "0.7.0" in captured.err
    assert "distllm.cli.main:main" in captured.err
    assert "pip install -e ." in captured.err


def test_matching_versions_are_silent(monkeypatch, capsys):
    """Normal startup does not add a warning."""
    monkeypatch.setattr(distllm, "_SOURCE_VERSION", "0.7.0")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "0.7.0")
    monkeypatch.setattr(cli_main, "app", lambda: None)

    cli_main.main()

    captured = capsys.readouterr()
    assert "WARNING" not in captured.err
    assert "WARNING" not in captured.out


def test_missing_metadata_is_silent(monkeypatch, capsys):
    """A source checkout without package metadata still starts normally."""
    monkeypatch.setattr(distllm, "_SOURCE_VERSION", "0.7.0")

    def missing_package(name):
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", missing_package)
    monkeypatch.setattr(cli_main, "app", lambda: None)

    cli_main.main()

    captured = capsys.readouterr()
    assert "WARNING" not in captured.err
    assert "WARNING" not in captured.out


def test_mismatch_does_not_change_help_exit_code(monkeypatch):
    """Typer still handles an eager help request after the warning."""
    monkeypatch.setattr(distllm, "_SOURCE_VERSION", "0.7.0")
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "1.0.2")
    monkeypatch.setattr(cli_main.sys, "argv", ["distllm", "--help"])

    try:
        cli_main.main()
    except SystemExit as exc:
        assert exc.code == 0
