"""Stopping a Windows venv launcher must release the real server's socket."""

import socket
import subprocess
import sys
import time

import psutil
import pytest

from distllm.cli.cluster import _stop_child


@pytest.mark.skipif(sys.platform != "win32", reason="Windows venv redirector regression")
def test_stopping_python_child_releases_listener(tmp_path):
    marker = tmp_path / "port.txt"
    code = (
        "import socket,sys,time; from pathlib import Path; "
        "s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); "
        "Path(sys.argv[1]).write_text(str(s.getsockname()[1])); time.sleep(120)"
    )
    proc = subprocess.Popen([sys.executable, "-c", code, str(marker)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    descendants = []
    try:
        deadline = time.monotonic() + 15
        while not marker.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, "test listener exited during startup"
            time.sleep(0.05)
        assert marker.exists(), "test listener never started"
        descendants = psutil.Process(proc.pid).children(recursive=True)
        port = int(marker.read_text())
        _stop_child(proc)
        with socket.socket() as probe:
            probe.settimeout(1)
            assert probe.connect_ex(("127.0.0.1", port)) != 0, "orphan interpreter still owns the server port"
    finally:
        # Clean up even against the broken implementation, so a red test
        # never leaves an orphan on the developer's machine.
        for child in descendants:
            try:
                child.kill()
                child.wait(timeout=5)
            except psutil.NoSuchProcess:
                pass
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
