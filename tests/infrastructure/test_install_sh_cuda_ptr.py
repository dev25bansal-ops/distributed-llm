"""Regression tests for scripts/install.sh CUDA detection (driver_version bug).

The docker-mode installer used to run

    CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version ...)
    CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)

and treat the *driver* version as a *CUDA* version: driver 621.47 was reported
as "CUDA 621.47", and the version->Dockerfile ladder mis-selected the image.

The fix reads the CUDA version the way the repo's own
``distllm/cli/devices.py::_nvidia_smi_cuda_version`` does — from plain
``nvidia-smi`` header text (``CUDA UMD Version:`` / ``CUDA Version:``; there is
no ``--query-gpu=cuda_version`` field) — and falls back to the NVIDIA
driver->CUDA compatibility table when the header is unreadable.

These tests exercise the pure shell helpers in ``scripts/install.sh`` directly
(via a source-only hook, no docker, no network) and one end-to-end
``--docker --dry-run`` run against a fake ``nvidia-smi`` on PATH.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_DIR = Path(__file__).resolve().parent.parent.parent
INSTALL_SH = REPO_DIR / "scripts" / "install.sh"

# A POSIX shell is needed for everything here. Git Bash on Windows provides
# sh/bash; plain cmd.exe does not. Skip (not fail) where none exists.
_BASH = shutil.which("bash")
_SH = shutil.which("sh") or _BASH
_POSIX = pytest.mark.skipif(_BASH is None or _SH is None, reason="needs a POSIX sh/bash")


def _posix_path(p: Path) -> str:
    """Path acceptable to MSYS/Git Bash when running on Windows."""
    s = str(p)
    if os.name == "nt" and len(s) > 2 and s[1] == ":":
        drive = s[0].lower()
        rest = s[2:].replace("\\", "/")
        return f"/{drive}{rest}"
    return s


def _run_sh(script: str, env_extra: dict | None = None, timeout: int = 60,
            source_only: bool = True):
    env = dict(os.environ)
    if source_only:
        env["DISTLLM_INSTALL_SOURCE_ONLY"] = "1"
    else:
        env.pop("DISTLLM_INSTALL_SOURCE_ONLY", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [_BASH or _SH, "-c", script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=timeout,
        cwd=str(REPO_DIR),
    )


def _eval_func(func_call: str) -> str:
    """Source the helpers and evaluate one shell expression; return stdout."""
    src = _posix_path(INSTALL_SH)
    script = f'. "{src}"\n{func_call}\n'
    r = _run_sh(script)
    assert r.returncode == 0, f"{func_call!r} failed rc={r.returncode}\n{r.stderr}"
    return r.stdout.strip()


# ---------------------------------------------------------------------------
# cuda_version_from_smi_header — raw nvidia-smi header parsing
# ---------------------------------------------------------------------------

HEADER_CASES = [
    # (raw nvidia-smi output, expected "MAJOR.MINOR", label)
    ("| NVIDIA-SMI 621.47   KMD Version: 621.47   CUDA UMD Version: 13.5 |",
     "13.5", "modern UMD header (driver 621.x)"),
    ("| NVIDIA-SMI 550.54.15   Driver Version: 550.54.15   CUDA Version: 12.4 |",
     "12.4", "legacy CUDA Version header (driver 550.x)"),
    ("| NVIDIA-SMI 535.104.05  Driver Version: 535.104.05  CUDA Version: 12.2 |",
     "12.2", "driver 535 header"),
    ("| NVIDIA-SMI 470.82.01  Driver Version: 470.82.01  CUDA Version: 11.4 |",
     "11.4", "driver 470 header"),
    ("", "", "empty output"),
    ('Field "cuda_version" is not a valid field to query.', "",
     "diagnostic text must not be parsed as a version"),
]


@_POSIX
@pytest.mark.parametrize("raw,expected,label", HEADER_CASES)
def test_cuda_version_from_smi_header(raw, expected, label):
    src = _posix_path(INSTALL_SH)
    script = f'. "{src}"\nprintf \'%s\\n\' "$FAKE_HDR" | cuda_version_from_smi_header\n'
    r = _run_sh(script, env_extra={"FAKE_HDR": raw})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expected, f"{label}: got {r.stdout!r}"


# ---------------------------------------------------------------------------
# cuda_from_driver_major — NVIDIA CUDA compatibility table fallback
# ---------------------------------------------------------------------------

DRIVER_MAJOR_CASES = [
    (621, "13.0"),  # current laptop driver
    (580, "13.0"),
    (579, "12.8"),
    (570, "12.8"),
    (566, "12.6"),
    (560, "12.6"),
    (550, "12.4"),
    (525, "12.0"),
    (470, "11.0"),
    (449, ""),      # below supported floor
    ("", ""),
    ("not-a-number", ""),
]


@_POSIX
@pytest.mark.parametrize("major,expected", DRIVER_MAJOR_CASES)
def test_cuda_from_driver_major(major, expected):
    src = _posix_path(INSTALL_SH)
    script = (
        f'. "{src}"\n'
        'out=$(cuda_from_driver_major "$FAKE_MAJOR")\n'
        'printf "%s" "$out"\n'
    )
    r = _run_sh(script, env_extra={"FAKE_MAJOR": str(major)})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expected, f"driver major {major!r}"


# ---------------------------------------------------------------------------
# select_dockerfile — version -> "TAG DOCKERFILE"
# ---------------------------------------------------------------------------

SELECT_CASES = [
    ("13.5", "12.8.0 Dockerfile"),       # CUDA 13 runtimes are backward
    ("12.8", "12.8.0 Dockerfile"),
    ("12.6", "12.6.0 Dockerfile.cuda12.6"),
    ("12.4", "12.1.0 Dockerfile.cuda12.1"),
    ("12.0", "12.1.0 Dockerfile.cuda12.1"),  # below floor, falls back
    ("11.4", "12.1.0 Dockerfile.cuda12.1"),
]


@_POSIX
@pytest.mark.parametrize("ver,expected", SELECT_CASES)
def test_select_dockerfile(ver, expected):
    src = _posix_path(INSTALL_SH)
    script = f'. "{src}"\nselect_dockerfile "$FAKE_VER" 2>/dev/null\n'
    r = _run_sh(script, env_extra={"FAKE_VER": ver})
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == expected, f"CUDA {ver}"


# ---------------------------------------------------------------------------
# detect_cuda_version — header first, driver compatibility fallback, nvcc
# ---------------------------------------------------------------------------

def _write_fake_bin(dirpath: Path, name: str, body: str) -> None:
    p = dirpath / name
    p.write_text(body, encoding="utf-8", newline="\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _env_with_fake_bin(tmp_path: Path, fakes: dict[str, str]) -> dict:
    bindir = tmp_path / "fakebin"
    bindir.mkdir(exist_ok=True)
    for name, body in fakes.items():
        _write_fake_bin(bindir, name, body)
    # Point PATH at ONLY the fake bin plus the real dirs holding awk/sed/head
    # so a real nvidia-smi on the host cannot leak in.
    env_path = _posix_path(bindir) + os.pathsep + os.environ.get("PATH", "")
    return {"PATH": env_path}


FAKE_SMI_UMD = (
    "#!/bin/sh\n"
    'case "$*" in\n'
    "  *driver_version*) echo 621.47 ;;\n"
    "  *--query-gpu=name*) echo 'NVIDIA GeForce RTX 5060' ;;\n"
    "  *) echo '| NVIDIA-SMI 621.47   KMD Version: 621.47   CUDA UMD Version: 13.5 |' ;;\n"
    "esac\n"
)

FAKE_SMI_NO_HEADER = (
    "#!/bin/sh\n"
    'case "$*" in\n'
    "  *driver_version*) echo 570.86.10 ;;\n"
    '  *) echo "| NVIDIA-SMI 570.86  Driver Version: 570.86 |" ;;\n'
    "esac\n"
)


@_POSIX
def test_detect_cuda_version_reads_header(tmp_path):
    env = _env_with_fake_bin(tmp_path, {"nvidia-smi": FAKE_SMI_UMD})
    src = _posix_path(INSTALL_SH)
    r = _run_sh(f'. "{src}"\ndetect_cuda_version\n', env_extra=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "13.5", "should read header, not driver_version 621.47"


@_POSIX
def test_detect_cuda_version_driver_fallback(tmp_path):
    env = _env_with_fake_bin(tmp_path, {"nvidia-smi": FAKE_SMI_NO_HEADER})
    src = _posix_path(INSTALL_SH)
    r = _run_sh(f'. "{src}"\ndetect_cuda_version\n', env_extra=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "12.8", "driver 570.x -> CUDA 12.8 via compat table"


@_POSIX
def test_detect_cuda_version_nvcc_fallback(tmp_path):
    fake_nvcc = (
        "#!/bin/sh\n"
        "echo 'Cuda compilation tools, release 12.6, V12.6.77'\n"
    )
    # nvidia-smi exists but fails (prints a diagnostic and exits 1): the
    # header and driver probes must fall through to nvcc without leaking the
    # diagnostic or the host's real nvidia-smi.
    fake_smi_broken = "#!/bin/sh\necho 'broken nvidia-smi' >&2\nexit 1\n"
    env = _env_with_fake_bin(tmp_path, {
        "nvidia-smi": fake_smi_broken,
        "nvcc": fake_nvcc,
    })
    src = _posix_path(INSTALL_SH)
    r = _run_sh(f'. "{src}"\ndetect_cuda_version\n', env_extra=env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "12.6", r.stdout


# ---------------------------------------------------------------------------
# End-to-end: sh install.sh --dry-run (docker mode) error column is gone
# ---------------------------------------------------------------------------

@_POSIX
def test_dry_run_docker_reports_real_cuda_not_driver(tmp_path):
    """The bug: summary said ``CUDA: 621.47``. It must say ``CUDA: 13.5``."""
    env = _env_with_fake_bin(tmp_path, {"nvidia-smi": FAKE_SMI_UMD})
    env["DISTLLM_DIR"] = _posix_path(tmp_path / "installroot")
    env["HOME"] = _posix_path(tmp_path / "home")
    shim = _posix_path(REPO_DIR / "install.sh")
    r = _run_sh(f'sh "{shim}" --dry-run', env_extra=env, timeout=90,
                source_only=False)
    assert r.returncode == 0, f"rc={r.returncode}\nstdout={r.stdout}\nstderr={r.stderr}"
    out = r.stdout
    assert "CUDA 13.5 detected" in out or "CUDA detected: 13.5" in out, out
    assert "621.47" not in out, f"driver version leaked into CUDA output:\n{out}"
    # Honesty: dry-run must not claim the stack is running / installed.
    assert "DistLLM is running!" not in out, f"dry-run printed running box:\n{out}"
    assert "DistLLM installed!" not in out, f"dry-run printed installed banner:\n{out}"
    assert "plan complete" in out, out
    # fake docker is not present on most hosts; dry-run tolerates a missing
    # daemon/compose. If docker exists the build line prints CUDA_VERSION.
    if "docker compose build" in out:
        assert "CUDA_VERSION=12.8.0" in out, out
    # nothing was created
    assert not (tmp_path / "installroot").exists()
