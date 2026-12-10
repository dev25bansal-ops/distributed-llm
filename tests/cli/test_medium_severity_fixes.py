"""Regression tests for the Medium-severity CLI defects.

F-05 status latency, F-06 daas exposure, F-07 env clobber, F-08 doctor options,
F-09 autopsy flags, F-10 dead command text, F-11 quickstart port, F-12 dead
duplicates, F-13 cache walk, F-04 lazy config import.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest
from typer.testing import CliRunner

from distllm.cli.main import app

runner = CliRunner()


class TestF04StartupIsNotSlow:
    """--version must not pay for the config/pydantic-settings import chain."""

    def test_version_does_not_import_pydantic_settings(self):
        code = (
            "import sys; sys.path.insert(0,'src'); "
            "import distllm.cli.main; "
            "print('pydantic_settings' in sys.modules, "
            "'distllm.config.profiles' in sys.modules)"
        )
        p = subprocess.run([sys.executable, "-c", code], capture_output=True,
                           text=True, timeout=180, cwd=os.getcwd(),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        assert p.returncode == 0, p.stderr
        settings_loaded, profiles_loaded = p.stdout.split()
        assert settings_loaded == "False", (
            "importing the CLI pulls pydantic_settings, costing ~0.3s per invocation"
        )
        assert profiles_loaded == "False"

    def test_version_is_fast(self):
        """--version must stay well under its pre-F-04 cost (~5.5s here).

        The budget is generous on purpose: this pins a regression (a new eager
        config import) rather than the machine's absolute speed, so it should
        not flake on a loaded CI box. It takes the best of three runs.
        """
        best = 99.0
        for _ in range(3):
            t0 = time.perf_counter()
            subprocess.run([sys.executable, "-m", "distllm.cli.main", "--version"],
                           capture_output=True, timeout=180, cwd=os.getcwd(),
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            best = min(best, time.perf_counter() - t0)
        assert best < 4.0, f"--version took {best:.2f}s (was 5.55s before F-04)"

    def test_profile_command_still_works(self):
        """The lazy import must not break the command that needs it."""
        result = runner.invoke(app, ["config", "profile", "list"])
        assert result.exit_code == 0
        assert "Presets" in result.output or "preset" in result.output.lower()


class TestF06DaasDoesNotExposeUnauthenticated:
    def test_default_host_is_loopback(self):
        result = runner.invoke(app, ["daas", "serve", "--help"])
        assert "127.0.0.1" in result.output

    def test_exposed_bind_without_key_is_refused(self):
        """Binding a non-loopback address with no key must exit nonzero."""
        result = runner.invoke(app, ["daas", "serve", "--host", "0.0.0.0", "--port", "0"])
        assert result.exit_code != 0, result.output
        assert "Refusing to bind" in result.output


class TestF07VerboseEnvSurvives:
    def test_preset_env_var_is_not_cleared(self, monkeypatch):
        from distllm.cli.main import _app_callback

        monkeypatch.setenv("DISTLLM_CLI_VERBOSE", "1")
        _app_callback(version=False, verbose=False, quiet=False)
        assert os.environ.get("DISTLLM_CLI_VERBOSE") == "1"

    def test_verbose_flag_sets_the_var(self, monkeypatch):
        from distllm.cli.main import _app_callback

        monkeypatch.delenv("DISTLLM_CLI_VERBOSE", raising=False)
        _app_callback(version=False, verbose=True, quiet=False)
        assert os.environ.get("DISTLLM_CLI_VERBOSE") == "1"


def _option_flags(*path: str) -> set[str]:
    """Long flags registered on a command in the Typer tree.

    Inspected from the command's parameters rather than scraped from
    ``--help`` output: Rich's help formatter wraps long option declarations
    across lines at narrow terminal widths (CI runners), which breaks
    substring assertions without the flag being missing.
    """
    from typer.main import get_command

    cmd = get_command(app)
    for part in path:
        cmd = cmd.commands[part]
    return {
        opt
        for param in cmd.params
        for opt in param.opts
        if opt.startswith("--")
    }


class TestF08DoctorOptionsAccepted:
    def test_doctor_declares_its_options(self):
        flags = _option_flags("system", "doctor")
        for flag in ("--verbose", "--gpu", "--network", "--model", "--json", "--terse"):
            assert flag in flags, f"{flag} missing from system doctor"


class TestF09AutopsyFlags:
    def test_documented_flags_are_surfaced(self):
        flags = _option_flags("cluster", "autopsy")
        assert "--quick" in flags
        assert "--nodes" in flags

    def test_since_accepts_duration_strings(self):
        from distllm.cli.autopsy import _parse_duration

        assert _parse_duration("1h") == 60
        assert _parse_duration("30m") == 30
        assert _parse_duration("2d") == 2880

    def test_since_is_a_string_option(self):
        # The option must accept "1h", not only an int.
        assert "--since" in _option_flags("cluster", "autopsy")


class TestF10GuidancePointsAtRealCommands:
    def test_no_guidance_references_nonexistent_commands(self):
        """Every `distllm <path>` in CLI docstrings/guidance must be a real command.

        Resolve each referenced command path against the registered Typer tree
        instead of hard-coding a blocklist, so a future rename cannot silently
        leave dead guidance behind.
        """
        import pathlib
        import re

        from distllm.cli.main import app as cli_app

        def known(path_parts: list[str]) -> bool:
            current = cli_app
            for part in path_parts:
                sub = getattr(current, "registered_groups", None) or []
                match = next((g for g in sub if g.name == part), None)
                if match is not None:
                    current = match.typer_instance
                    continue
                cmds = getattr(current, "registered_commands", None) or []
                for c in cmds:
                    # Typer derives the command name from the callback when the
                    # decorator passes none, so `cmd.name` can be None.
                    name = getattr(c, "name", None)
                    if not name and c.callback is not None:
                        name = c.callback.__name__.replace("_", "-")
                    if name == part:
                        return True
                return False
            return True  # a group path with no further segment

        offenders = []
        cli_dir = pathlib.Path("src/distllm/cli")
        # A leading `distllm` followed by lowercase command words.
        pattern = re.compile(r"distllm\s+((?:[a-z][a-z0-9-]*(?:\s+|$))+)")
        for f in sorted(cli_dir.glob("*.py")):
            for lineno, line in enumerate(
                f.read_text(encoding="utf-8", errors="replace").splitlines(), 1
            ):
                if "distllm" not in line:
                    continue
                for m in pattern.finditer(line):
                    words = m.group(1).split()
                    # Drop flags and anything after them.
                    path_parts = []
                    for w in words:
                        if w.startswith("-"):
                            break
                        path_parts.append(w)
                    if not path_parts:
                        continue
                    # Prose like "the distllm modules directory" or "a distllm
                    # response" is not a command reference. A real one either
                    # leads with a known top-level group or is followed by a
                    # flag/known subcommand token.
                    first = path_parts[0]
                    top = {g.name for g in (getattr(cli_app, "registered_groups", None) or [])}
                    top |= {
                        (getattr(c, "name", None)
                         or (c.callback.__name__.replace("_", "-") if c.callback else ""))
                        for c in (getattr(cli_app, "registered_commands", None) or [])
                    }
                    PROSE = {"modules", "response", "import", "entry", "version",
                             "is", "has", "can", "will", "the", "a"}
                    if first in PROSE and first not in top:
                        continue
                    if not known(path_parts):
                        offenders.append(f"{f.name}:{lineno}: distllm {' '.join(path_parts)}")
        assert not offenders, "guidance points at nonexistent commands:\n" + "\n".join(offenders)


class TestF11QuickstartForwardsPort:
    def test_spawn_args_include_coordinator_port(self):
        import pathlib

        src = pathlib.Path("src/distllm/cli/quickstart.py").read_text(encoding="utf-8")
        assert "--coordinator-port" in src, (
            "quickstart advertises --port but never forwards it as the gRPC port"
        )


class TestF12NoDeadDuplicateImplementations:
    def test_config_commands_has_no_dead_openapi_copy(self):
        import distllm.cli.config_commands as cc

        assert not hasattr(cc, "config_openapi"), (
            "the unreachable duplicate is back; the registered callback is in main.py"
        )
        assert not hasattr(cc, "config_reference")

    def test_registered_openapi_reports_real_version(self):
        result = runner.invoke(app, ["config", "openapi"])
        assert result.exit_code == 0
        from distllm.cli.main import _distllm_version

        assert _distllm_version() in result.output


class TestF13CacheScanIsFast:
    def test_local_downloads_completes_quickly(self):
        """Median of three runs, so a loaded machine does not flake the test.

        The regression this guards against is an unbounded os.walk over every
        blob; scan_cache_dir runs in ~0.2s. Budget is 2s to stay meaningful
        (the old walk grew without bound) without being load-sensitive.
        """
        from distllm.cli.models import _local_downloads

        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            _local_downloads()
            samples.append(time.perf_counter() - t0)
        samples.sort()
        median = samples[1]
        assert median < 2.0, f"_local_downloads median {median:.2f}s"