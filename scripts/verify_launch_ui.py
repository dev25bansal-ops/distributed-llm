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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--expected-text", help="Optional additional exact answer assertion")
    parser.add_argument("--demo-layout", action="store_true")
    parser.add_argument("--built-ui", action="store_true", help="Serve the production build from the API instead of Vite")
    parser.add_argument("--record-video", action="store_true", help="Save a silent browser walkthrough as demo.webm")
    parser.add_argument("--team-accounts", action="store_true", help="Exercise two real users, personal histories and explicit sharing")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--frontend-dir", type=Path, default=root / "tauri")
    parser.add_argument("--browser-channel", help="Use an installed browser, e.g. chrome")
    parser.add_argument("--output", type=Path, default=Path(".distllm/validation/ui"))
    args = parser.parse_args()
    if args.built_ui:
        args.demo_layout = True
    if args.startup_timeout <= 0:
        parser.error("startup-timeout must be positive")
    if args.layers < 2 or not args.prompt.strip() or not 1 <= args.max_tokens <= 8192:
        parser.error("Require at least two layers, a nonempty prompt and 1 <= max-tokens <= 8192")
    frontend, output = args.frontend_dir.resolve(), args.output.resolve()
    # Fail before starting anything if another application owns the UI port.
    if not args.built_ui:
        with socket.socket() as listener:
            if os.name != "nt":
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 1420))
    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "report.json"
    report_path.write_text(json.dumps({
        "passed": False, "model": args.model, "revision": args.revision,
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
        "DISTLLM_TEAM_DB": str(Path(workspace.name) / "data/team.sqlite3"),
        "DISTLLM_API_KEYS_DB": str(Path(workspace.name) / "data/api-keys.sqlite3"),
        "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
        "DISTLLM_MODEL_REVISION": args.revision,
        "DISTLLM_UI_MODEL": args.model, "DISTLLM_UI_REVISION": args.revision,
        "DISTLLM_UI_PROMPT": args.prompt, "DISTLLM_UI_MAX_TOKENS": str(args.max_tokens),
        "DISTLLM_UI_LAYERS": str(args.layers),
        "VITE_DISTLLM_DEMO": "1" if args.demo_layout else "0",
        "DISTLLM_UI_DEMO": "1" if args.demo_layout else "0",
        "DISTLLM_UI_EXPECTED_TEXT": args.expected_text or "",
        "DISTLLM_PROXY_TARGET": verification.base,
        "DISTLLM_COORDINATOR_API_URL": verification.base, "DISTLLM_PIPELINE_TLS": "0",
        "DISTLLM_UI_API_KEY": verification.api_key,
        "DISTLLM_UI_OUTPUT": str(output),
        "DISTLLM_UI_FRONTEND_DIR": str(frontend),
        "DISTLLM_UI_BROWSER_CHANNEL": args.browser_channel or "",
        "DISTLLM_CSRF_ALLOWED_ORIGINS": verification.base,
        "DISTLLM_UI_URL": verification.base + "/app/" if args.built_ui else "http://127.0.0.1:1420",
        "DISTLLM_UI_SERVING": "api" if args.built_ui else "vite",
        "DISTLLM_UI_RECORD_VIDEO": "1" if args.record_video else "0",
    })
    for name in ("API_KEYS", "API_KEYS_FILE"):
        env.pop(name, None)
    if args.offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    try:
        browser_script = root / "tauri/scripts" / ("verify-team.mjs" if args.team_accounts else "verify-live.mjs")
        subprocess.run(["node", "--check", str(browser_script)], check=True, timeout=30)
        vite_script = frontend / "node_modules/vite/bin/vite.js"
        build_dir = output / "web"
        build_command = ["node", str(vite_script), "build"]
        if args.built_ui:
            build_command.extend(["--base", "/app/", "--outDir", str(build_dir)])
        with (output / "build.log").open("w", encoding="utf-8") as build_log:
            subprocess.run(build_command, cwd=frontend, env=env,
                           stdout=build_log, stderr=subprocess.STDOUT, check=True, timeout=120)
        env["DISTLLM_UI_BUILD_VERIFIED"] = "1"
        config = Path(workspace.name) / "config.yaml"
        config.write_text("nodes: []\n", encoding="utf-8")
        server_args = [
            "--config", str(config), "--model", args.model, "--dtype", "float32",
            "--host", "127.0.0.1", "--port", str(verification.api_port),
            "--coordinator-port", str(verification.grpc_port),
        ]
        if args.built_ui:
            server_args.extend(["--ui-dir", str(build_dir)])
        server = verification.spawn("server", "distllm.api.server", server_args, env, workspace.name)
        verification.wait_for("server", lambda: verification.status("/health") == 200)
        for index in range(2):
            node_id = f"ui-{index}"
            verification.spawn(node_id, "distllm.dist.worker", [
                "--node-id", node_id, "--model", args.model,
                "--start-layer", str(index * args.layers // 2),
                "--end-layer", str((index + 1) * args.layers // 2 - 1),
                "--total-layers", str(args.layers), "--device", "cpu", "--dtype", "float32",
                "--host", "127.0.0.1",
                "--port", str(free_port()), "--coordinator-host", "127.0.0.1",
                "--coordinator-port", str(verification.grpc_port), "--insecure",
            ], env, workspace.name)
            verification.wait_for(node_id, lambda: any(
                node["node_id"] == node_id and node.get("healthy")
                for node in verification.get("/admin/v1/nodes")["nodes"]
            ))
        verification.wait_for("readiness", lambda: verification.status("/ready") == 200)
        if not args.built_ui:
            vite_log = verification.logs.enter_context((output / "vite.log").open("w", encoding="utf-8"))
            vite = subprocess.Popen(["node", str(vite_script), "--host", "127.0.0.1"],
                                    cwd=frontend, env=env, stdout=vite_log, stderr=subprocess.STDOUT)
            verification.processes.append(vite)
        verification.wait_for("UI", lambda: verification.http.open(env["DISTLLM_UI_URL"]).status == 200)
        browser = subprocess.Popen(["node", str(browser_script)], env=env)
        verification.processes.append(browser)
        if browser.wait(timeout=150):
            raise subprocess.CalledProcessError(browser.returncode, browser.args)
        verification.processes.remove(browser)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not report["passed"]:
            raise RuntimeError("Browser verification failed; inspect report.json")
        if args.team_accounts:
            from verify_team_persistence import verify_team_restart

            report["browser_passed"] = report["passed"]
            report["passed"] = False
            report["error"] = "Team process-restart verification has not completed"
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            report["restart_verification"] = verify_team_restart(
                verification, server, server_args, env, Path(workspace.name),
            )
            report["passed"] = True
            report.pop("error", None)
            report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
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
