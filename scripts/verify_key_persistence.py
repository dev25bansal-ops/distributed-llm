"""Check key creation/revocation across real API-process restarts.

Owns its temporary database and server processes. No model is loaded and no
inference claim is made here; verify_launch.py covers real checkpoint serving.
Raw credentials stay in memory and are never included in the report.
"""

from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import socket
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from verify_launch import DEFAULT_MODEL, Verification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(".distllm/validation/api-keys"))
    parser.add_argument("--startup-timeout", type=int, default=120)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runner = Verification(args, "key-persistence", output)
    result = runner.result
    result.update(
        observed_at=datetime.datetime.now(datetime.UTC).isoformat(),
        package_location=importlib.util.find_spec("distllm").origin,
        scope="Real HTTP API processes and SQLite; no inference or external-machine claim",
        server_starts=0,
    )
    tokens = {runner.api_key, runner.cluster_key}
    owned = None
    workspace = tempfile.TemporaryDirectory(prefix="distllm-api-keys-")

    def call(method, path, payload=None, token=None):
        data = json.dumps(payload).encode() if payload is not None else None
        request = urllib.request.Request(
            runner.base + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {token or runner.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            response = runner.http.open(request, timeout=30)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            return response.status, json.load(response)

    def create(label, role, expiry=None):
        body = {"label": label, "role": role}
        if expiry is not None:
            body["expires_at"] = datetime.datetime.fromtimestamp(expiry, datetime.UTC).isoformat()
        status, value = call("POST", "/v1/api-keys", body)
        runner.check(f"create {label} durably", status == 201 and value["persistent"] is True)
        tokens.add(value["key"])
        return value

    try:
        root = Path(workspace.name)
        database = root / "data/api-keys.sqlite3"
        config = root / "config.json"
        config.write_text(json.dumps({"nodes": []}), encoding="utf-8")
        env = {
            **os.environ,
            "API_KEYS": json.dumps(
                {"keys": [{"key": runner.api_key, "role": "admin", "key_id": "bootstrap"}]}
            ),
            "API_KEY": runner.api_key,
            "DISTLLM_API_KEY": runner.api_key,
            "DISTLLM_API_KEYS_DB": str(database),
            "DISTLLM_DATA_DIR": str(root / "data"),
            "DISTLLM_TEAM_DB": str(root / "data/team.sqlite3"),
            "DISTLLM_CLUSTER_KEY": runner.cluster_key,
            "CUDA_VISIBLE_DEVICES": "-1",
            "PYTHONIOENCODING": "utf-8",
        }
        env.pop("API_KEYS_FILE", None)
        arguments = [
            "--config",
            str(config),
            "--model",
            DEFAULT_MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(runner.api_port),
            "--coordinator-port",
            str(runner.grpc_port),
        ]

        def start():
            result["server_starts"] += 1
            proc = runner.spawn(
                f"server-{result['server_starts']}", "distllm.api.server", arguments, env, root
            )
            runner.wait_for("API liveness", lambda: runner.status("/health", auth=False) == 200)
            return proc

        def stop(proc):
            runner.stop(proc)
            runner.processes.remove(proc)

        owned = start()
        delegated = create("delegated", "read-only", time.time() + 3600)
        backup = create("backup-admin", "admin")
        expiring = create("short-lived", "read-only", time.time() + 3)
        runner.check(
            "delegated credential authenticates",
            call("GET", "/v1/models", token=delegated["key"])[0] == 200,
        )
        runner.check(
            "delegated credential cannot manage keys",
            call("GET", "/v1/api-keys", token=delegated["key"])[0] == 403,
        )
        runner.check(
            "expiring credential warms authentication cache",
            call("GET", "/v1/models", token=expiring["key"])[0] == 200,
        )
        time.sleep(3.1)
        runner.check(
            "expired credential rejected after cached authentication",
            call("GET", "/v1/models", token=expiring["key"])[0] == 401,
        )
        runner.check(
            "alternate admin revokes bootstrap credential",
            call("DELETE", "/v1/api-keys/bootstrap", token=backup["key"])[0] == 200,
        )
        stop(owned)
        owned = start()
        runner.check(
            "created key survives API process restart",
            call("GET", "/v1/models", token=delegated["key"])[0] == 200,
        )
        runner.check(
            "unchanged bootstrap environment cannot restore revoked key",
            call("GET", "/v1/models")[0] == 401,
        )
        status, listing = call("GET", "/v1/api-keys", token=backup["key"])
        runner.check(
            "list retains expiry metadata after restart",
            status == 200
            and listing["persistent"]
            and any(
                item["id"] == delegated["id"] and item["expires_at"] == delegated["expires_at"]
                for item in listing["data"]
            ),
        )
        runner.check(
            "list never exposes raw credentials",
            not any(token in json.dumps(listing) for token in tokens),
        )
        runner.check(
            "admin revokes delegated key",
            call("DELETE", f"/v1/api-keys/{delegated['id']}", token=backup["key"])[0] == 200,
        )
        stop(owned)
        owned = start()
        runner.check(
            "revoked delegated key stays rejected after another restart",
            call("GET", "/v1/models", token=delegated["key"])[0] == 401,
        )
        runner.check(
            "backup administrator remains available",
            call("GET", "/v1/api-keys", token=backup["key"])[0] == 200,
        )
        stop(owned)
        owned = None
        runner.logs.close()
        files = [*root.rglob("*"), *output.glob("server-*.log")]
        runner.check(
            "database and logs exclude generated raw credentials",
            not any(
                token.encode() in path.read_bytes()
                for path in files
                if path.is_file()
                for token in tokens
            ),
        )
        with socket.socket() as listener:
            listener.settimeout(2)
            runner.check(
                "owned API listener closes",
                listener.connect_ex(("127.0.0.1", runner.api_port)) != 0,
            )
        result["passed"] = True
    except Exception as exc:
        result["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        print(f"Key persistence verification failed: {type(exc).__name__}", file=sys.stderr)
    finally:
        for proc in list(runner.processes):
            runner.stop(proc)
        runner.logs.close()
        workspace.cleanup()
        result["temporary_database_removed"] = not Path(workspace.name).exists()
        (output / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
