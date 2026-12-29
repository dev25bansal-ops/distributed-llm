"""Build and exercise the browser UI with two real, isolated CPU workers."""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import tempfile
from pathlib import Path

from verify_launch import DEFAULT_MODEL, Verification, free_port

REVISION = "77f1b168e219585646439073245fe87e56b3023e"


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--frontend-dir", type=Path, default=root / "tauri")
    parser.add_argument("--browser-channel", help="Use an installed browser, e.g. chrome")
    parser.add_argument("--output", type=Path, default=Path(".distllm/validation/ui"))
    args = parser.parse_args()
    if args.startup_timeout <= 0:
        parser.error("startup-timeout must be positive")
    frontend, output = args.frontend_dir.resolve(), args.output.resolve()
    # Fail before starting anything if another application owns the UI port.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 1420))
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    report_path.write_text(json.dumps({
        "passed": False, "model": DEFAULT_MODEL, "revision": REVISION,
        "error": "Verification has not completed; inspect process logs",
    }, indent=2) + "\n", encoding="utf-8")
    verification = Verification(args, "ui", output)
    workspace = tempfile.TemporaryDirectory(prefix="distllm-ui-")
    env = os.environ.copy()
    env.update({
        "API_KEY": verification.api_key, "DISTLLM_API_KEY": verification.api_key,
        "DISTLLM_CLUSTER_KEY": verification.cluster_key,
        "DISTLLM_API_PORT": str(verification.api_port),
        "DISTLLM_DATA_DIR": str(Path(workspace.name) / "data"),
        "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
        "DISTLLM_MODEL_REVISION": REVISION,
        "DISTLLM_PROXY_TARGET": verification.base,
        "DISTLLM_UI_API_KEY": verification.api_key,
        "DISTLLM_UI_OUTPUT": str(output),
        "DISTLLM_UI_FRONTEND_DIR": str(frontend),
        "DISTLLM_UI_BROWSER_CHANNEL": args.browser_channel or "",
    })
    if args.offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        browser_script = root / "tauri/scripts/verify-live.mjs"
        subprocess.run(["node", "--check", str(browser_script)], check=True, timeout=30)
        vite_script = frontend / "node_modules/vite/bin/vite.js"
        with (output / "build.log").open("w", encoding="utf-8") as build_log:
            subprocess.run(["node", str(vite_script), "build"], cwd=frontend, env=env,
                           stdout=build_log, stderr=subprocess.STDOUT, check=True, timeout=120)
        config = Path(workspace.name) / "config.yaml"
        config.write_text("nodes: []\n", encoding="utf-8")
        verification.spawn("server", "distllm.api.server", [
            "--config", str(config), "--model", DEFAULT_MODEL, "--dtype", "float32",
            "--host", "127.0.0.1", "--port", str(verification.api_port),
            "--coordinator-port", str(verification.grpc_port),
        ], env, workspace.name)
        verification.wait_for("server", lambda: verification.status("/health") == 200)
        for index in range(2):
            node_id = f"ui-{index}"
            verification.spawn(node_id, "distllm.dist.worker", [
                "--node-id", node_id, "--model", DEFAULT_MODEL,
                "--start-layer", str(index * 4), "--end-layer", str(index * 4 + 3),
                "--total-layers", "8", "--device", "cpu", "--dtype", "float32",
                "--port", str(free_port()), "--coordinator-host", "127.0.0.1",
                "--coordinator-port", str(verification.grpc_port), "--insecure",
            ], env, workspace.name)
            verification.wait_for(node_id, lambda: any(
                node["node_id"] == node_id and node.get("healthy")
                for node in verification.get("/admin/v1/nodes")["nodes"]
            ))
        verification.wait_for("readiness", lambda: verification.status("/ready") == 200)
        vite_log = verification.logs.enter_context((output / "vite.log").open("w", encoding="utf-8"))
        vite = subprocess.Popen(["node", str(vite_script), "--host", "127.0.0.1"],
                                cwd=frontend, env=env, stdout=vite_log, stderr=subprocess.STDOUT)
        verification.processes.append(vite)
        verification.wait_for("UI", lambda: verification.http.open("http://127.0.0.1:1420").status == 200)
        subprocess.run(["node", str(browser_script)],
                       env=env, check=True, timeout=150)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report["passed"]:
            raise RuntimeError("Browser verification failed; inspect report.json")
        print(f"UI verification passed. Report: {output / 'report.json'}")
    finally:
        try:
            for proc in reversed(verification.processes):
                verification.stop(proc)
        finally:
            verification.logs.close()
            workspace.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
