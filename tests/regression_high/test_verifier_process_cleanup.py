"""A timed-out browser check must stop its tree and preserve other processes."""

import importlib.util
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import psutil


def test_verifier_stops_only_its_owned_process_tree(tmp_path):
    script = Path(__file__).resolve().parents[2] / "scripts/verify_launch.py"
    spec = importlib.util.spec_from_file_location("launch_verifier_cleanup", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    pid_file = tmp_path / "child.pid"
    parent_code = """
import pathlib, subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])
pathlib.Path(sys.argv[1]).write_text(str(child.pid))
time.sleep(600)
"""
    sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    parent = subprocess.Popen([sys.executable, "-c", parent_code, str(pid_file)])
    owned = []
    try:
        deadline = time.monotonic() + 10
        while not pid_file.exists() and parent.poll() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert pid_file.exists(), "Owned child did not start"
        child = psutil.Process(int(pid_file.read_text()))
        owned = [child, psutil.Process(parent.pid)]
        verifier = module.Verification.__new__(module.Verification)
        verifier.stop(parent)
        assert parent.poll() is not None
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
        verifier.stop(parent)  # Completed children are safe to stop again.
        assert sentinel.poll() is None, "Cleanup stopped an unrelated process"
    finally:
        if parent.poll() is None:
            owned.extend(psutil.Process(parent.pid).children(recursive=True))
        for process in owned:
            with suppress(psutil.NoSuchProcess):
                process.kill()
        if parent.poll() is None:
            parent.kill()
        parent.wait(timeout=10)
        sentinel.terminate()
        sentinel.wait(timeout=10)
