"""Keep a real single-computer instruction-model demo running until Ctrl+C."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from verify_launch import Verification, free_port

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"


def main():
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    ui = parser.add_mutually_exclusive_group()
    ui.add_argument("--ui", action="store_true", help="Start the development browser UI on port 1420")
    ui.add_argument("--built-ui", type=Path, help="Serve prebuilt browser assets at the API's /app/ URL")
    parser.add_argument("--frontend-dir", type=Path, default=root / "tauri")
    parser.add_argument("--api-port", type=int, default=8000, help="Use 0 to select an unused port")
    parser.add_argument("--local", action="store_true", help="One model process instead of two layer workers")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--output", type=Path, default=root / ".distllm/demo")
    parser.add_argument("--run-for", type=int, default=0, help="Stop after this many ready seconds; 0 keeps running")
    args = parser.parse_args()
    if not 0 <= args.api_port <= 65535 or args.startup_timeout <= 0 or args.run_for < 0:
        parser.error("Require a valid port, a positive startup timeout and nonnegative run-for")
    frontend = args.frontend_dir.resolve()
    if args.built_ui:
        args.built_ui = args.built_ui.resolve()
        if not (args.built_ui / "index.html").is_file():
            parser.error("built-ui must contain index.html; run scripts/build_demo_ui.py first")
    vite = frontend / "node_modules/vite/bin/vite.js"
    if args.ui:
        if not shutil.which("node") or not vite.is_file():
            parser.error("Install Node.js and run npm ci --prefix tauri before using --ui")
        with socket.socket() as listener:
            if os.name != "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 1420))
    if args.api_port:
        with socket.socket() as listener:
            if os.name != "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", args.api_port))
    if args.device == "cuda:0":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        import torch

        if not torch.cuda.is_available():
            parser.error("cuda:0 requires CUDA-enabled Torch and an available GPU")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    session_path, key_path = output / "session.json", output / "api-key"
    if key_path.exists():
        parser.error(f"A demo credential already exists at {key_path}; choose another --output directory")
    verification = Verification(args, "demo", output)
    if args.api_port:
        verification.api_port = args.api_port
        verification.base = f"http://127.0.0.1:{args.api_port}"
    workspace = tempfile.TemporaryDirectory(prefix="distllm-demo-")
    try:
        env = os.environ.copy()
        for name in ("API_KEYS", "API_KEYS_FILE"):
            env.pop(name, None)
        env.update({
            "API_KEY": verification.api_key, "DISTLLM_API_KEY": verification.api_key,
            "DISTLLM_CLUSTER_KEY": verification.cluster_key,
            "DISTLLM_API_PORT": str(verification.api_port),
            "DISTLLM_DATA_DIR": str(Path(workspace.name) / "data"),
            "DISTLLM_TEAM_DB": str(Path(workspace.name) / "data/team.sqlite3"),
            "DISTLLM_API_KEYS_DB": str(Path(workspace.name) / "data/api-keys.sqlite3"),
            "DISTLLM_MODEL_REVISION": REVISION, "DISTLLM_PROXY_TARGET": verification.base,
            "DISTLLM_CSRF_ALLOWED_ORIGINS": verification.base,
            "DISTLLM_COORDINATOR_API_URL": verification.base, "DISTLLM_PIPELINE_TLS": "0",
            "VITE_DISTLLM_DEMO": "1",
            "CUDA_VISIBLE_DEVICES": "0" if args.device == "cuda:0" else "-1",
            "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
            "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8",
        })
        if args.offline:
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        config = Path(workspace.name) / "config.yaml"
        config.write_text("nodes: []\n", encoding="utf-8")
        server_args = [
            "--config", str(config), "--model", MODEL, "--dtype", "float32",
            "--host", "127.0.0.1", "--port", str(verification.api_port),
            "--coordinator-port", str(verification.grpc_port),
        ]
        if args.local:
            server_args.append("--local")
        if args.built_ui:
            server_args.extend(["--ui-dir", str(args.built_ui)])
        print(f"Loading {MODEL} on {args.device}; process logs: {output}", flush=True)
        verification.spawn("server", "distllm.api.server", server_args, env, workspace.name)
        verification.wait_for("HTTP startup", lambda: verification.status("/health") == 200)
        if not args.local:
            for index in range(2):
                node_id = f"demo-{index}"
                verification.spawn(node_id, "distllm.dist.worker", [
                    "--node-id", node_id, "--model", MODEL, "--start-layer", str(index * 15),
                    "--end-layer", str(index * 15 + 14), "--total-layers", "30",
                    "--device", "cuda" if args.device == "cuda:0" else "cpu",
                    "--host", "127.0.0.1",
                    "--dtype", "float32", "--port", str(free_port()),
                    "--coordinator-host", "127.0.0.1", "--coordinator-port", str(verification.grpc_port),
                    "--insecure",
                ], env, workspace.name)
                verification.wait_for(node_id, lambda: any(
                    node["node_id"] == node_id and node.get("healthy")
                    for node in verification.get("/admin/v1/nodes")["nodes"]
                ))
        verification.wait_for("inference readiness", lambda: verification.status("/ready") == 200)
        if not args.local:
            verification.result["nodes"] = verification.get("/admin/v1/nodes")["nodes"]
        verification.check_loopback_listeners()
        if args.ui:
            log = verification.logs.enter_context((output / "vite.log").open("w", encoding="utf-8"))
            verification.processes.append(subprocess.Popen(
                ["node", str(vite), "--host", "127.0.0.1"], cwd=frontend, env=env,
                stdout=log, stderr=subprocess.STDOUT,
            ))
            verification.wait_for("browser UI", lambda: verification.http.open("http://127.0.0.1:1420").status == 200)
        # The credential is local and ephemeral; it is never printed or put
        # in URLs. Restrict mode bits where supported and remove it on exit.
        with key_path.open("x", encoding="utf-8") as key_file:
            key_file.write(verification.api_key)
        key_path.chmod(0o600)
        ui_url = verification.base + "/app/" if args.built_ui else ("http://127.0.0.1:1420" if args.ui else None)
        if args.built_ui:
            verification.wait_for("built browser UI", lambda: verification.http.open(ui_url).status == 200)
        session = {"ready": True, "api": verification.base, "model": MODEL, "revision": REVISION,
                   "device": args.device, "worker_processes": 0 if args.local else 2,
                   "scope": "One physical computer", "credential_file": str(key_path),
                   "ui": ui_url, "ui_serving": "api" if args.built_ui else ("vite" if args.ui else None),
                   "startup_seconds": round(time.monotonic() - started, 3),
                   "process_ids": [proc.pid for proc in verification.processes]}
        session_path.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
        print(f"Ready: {verification.base} | credential file: {key_path}", flush=True)
        if ui_url:
            print(f"Browser: {ui_url} | enter the credential in Settings; leave API Endpoint empty", flush=True)
        print("Stop with Ctrl+C. This demo uses one physical computer.", flush=True)
        deadline = time.monotonic() + args.run_for if args.run_for else float("inf")
        while time.monotonic() < deadline:
            if any(proc.poll() is not None for proc in verification.processes):
                raise RuntimeError("A demo process exited; inspect its log")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopping demo processes...", flush=True)
    finally:
        cleanup_errors = []
        try:
            for proc in reversed(verification.processes):
                try:
                    verification.stop(proc)
                except Exception as exc:
                    cleanup_errors.append(str(exc))
        finally:
            verification.logs.close()
            if key_path.exists() and key_path.read_text(encoding="utf-8") == verification.api_key:
                key_path.unlink()
            if session_path.exists():
                session = json.loads(session_path.read_text(encoding="utf-8"))
                session["ready"] = False
                session_path.write_text(json.dumps(session, indent=2) + "\n", encoding="utf-8")
            for attempt in range(10):
                try:
                    workspace.cleanup()
                    break
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.2)
        if cleanup_errors:
            raise RuntimeError("Demo cleanup failed: " + "; ".join(cleanup_errors))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
