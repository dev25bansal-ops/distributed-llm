"""Exercise a real installed server and real model workers before a demo.

No inference is mocked. Local and distributed modes run sequentially. The
distributed mode starts two independent CPU worker processes by default.
Use a small, ungated checkpoint; this is a correctness smoke test, not a
claim about chat quality, pooled GPU capacity, or multi-machine performance.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.metadata
import importlib.util
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil

DEFAULT_MODEL = "roneneldan/TinyStories-1M"


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Verification:
    def __init__(self, args, mode: str, directory: Path):
        self.args, self.mode, self.directory = args, mode, directory
        self.processes = []
        self.logs = contextlib.ExitStack()
        self.api_key, self.cluster_key = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.api_port, self.grpc_port = free_port(), free_port()
        self.base = f"http://127.0.0.1:{self.api_port}"
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.result = {"mode": mode, "passed": False, "checks": []}

    def request(self, path, payload=None, *, auth=True):
        headers = {"Authorization": f"Bearer {self.api_key}"} if auth else {}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode()
        return self.http.open(urllib.request.Request(self.base + path, data=data, headers=headers), timeout=90)

    def get(self, path):
        with self.request(path) as response:
            return json.load(response)

    def status(self, path, payload=None):
        try:
            with self.request(path, payload) as response:
                return response.status
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code

    def check_unavailable(self, label):
        for path in ("/ready", "/v1/health/readiness", "/readyz"):
            self.check(f"{label}: {path} rejects traffic", self.status(path) == 503)
        for stream in (False, True):
            payload = {"messages": [{"role": "user", "content": "hi"}],
                       "max_tokens": 1, "stream": stream}
            self.check(f"{label}: stream={stream} returns HTTP 503",
                       self.status("/v1/chat/completions", payload) == 503)

    def stop(self, proc):
        """Stop only this runner's child and its descendants."""
        try:
            root = psutil.Process(proc.pid)
            owned = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            owned = []
        if proc.poll() is None:
            if sys.platform == "win32":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            else:
                proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        _, alive = psutil.wait_procs(owned, timeout=10)
        if alive:
            raise RuntimeError("An owned process did not exit during cleanup")

    def check(self, name, condition):
        if not condition:
            raise AssertionError(name)
        self.result["checks"].append(name)
        print(f"[{self.mode}] PASS {name}", flush=True)

    def spawn(self, label, module, arguments, env, cwd):
        log = self.logs.enter_context((self.directory / f"{label}.log").open("w", encoding="utf-8"))
        proc = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", "-m", module, *arguments],
            env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
        )
        self.processes.append(proc)
        return proc

    def wait_for(self, label, predicate):
        deadline = time.monotonic() + self.args.startup_timeout
        while time.monotonic() < deadline:
            for proc in self.processes:
                if proc.poll() is not None:
                    raise RuntimeError(f"Process {proc.pid} exited with code {proc.returncode} while waiting for {label}")
            try:
                if predicate():
                    return
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
            time.sleep(1)
        raise TimeoutError(f"Timed out waiting for {label}")

    def run(self):
        started = time.monotonic()
        workspace = None
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            workspace = tempfile.TemporaryDirectory(prefix="distllm-verify-")
            temp = workspace.name
            env = os.environ.copy()
            env.update({
                "API_KEY": self.api_key, "DISTLLM_API_KEY": self.api_key,
                "DISTLLM_CLUSTER_KEY": self.cluster_key,
                "DISTLLM_API_PORT": str(self.api_port),
                "DISTLLM_DATA_DIR": str(Path(temp) / "data"),
                "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
                "PYTHONIOENCODING": "utf-8",
            })
            if self.args.revision:
                env["DISTLLM_MODEL_REVISION"] = self.args.revision
            if self.args.offline:
                env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            # An explicit empty config prevents the repository's example
            # topology (or the caller's working directory) leaking into
            # this isolated correctness run.
            config = Path(temp) / "config.yaml"
            config.write_text("nodes: []\n", encoding="utf-8")
            arguments = [
                "--config", str(config), "--model", self.args.model,
                "--dtype", "float32", "--host", "127.0.0.1",
                "--port", str(self.api_port), "--coordinator-port", str(self.grpc_port),
            ]
            if self.mode == "local":
                arguments.append("--local")
            self.spawn("server", "distllm.api.server", arguments, env, temp)
            self.wait_for("HTTP startup", lambda: self.get("/health").get("status") in ("ok", "healthy"))
            self.check("server starts", True)

            if self.mode == "distributed":
                self.check_unavailable("empty cluster")
                count, layers = self.args.workers, self.args.layers
                for i in range(count):
                    node_id = f"verify-worker-{i}"
                    worker_args = [
                        "--node-id", node_id, "--model", self.args.model,
                        "--start-layer", str(i * layers // count),
                        "--end-layer", str((i + 1) * layers // count - 1),
                        "--total-layers", str(layers), "--device", "cpu",
                        "--dtype", "float32", "--port", str(free_port()),
                        "--coordinator-host", "127.0.0.1",
                        "--coordinator-port", str(self.grpc_port), "--insecure",
                    ]
                    worker = self.spawn(node_id, "distllm.dist.worker", worker_args, env, temp)
                    # Load one worker at a time to limit peak startup load.
                    self.wait_for(node_id, lambda: any(
                        node["node_id"] == node_id and node.get("healthy")
                        for node in self.get("/admin/v1/nodes")["nodes"]
                    ))
                    if i + 1 < count:
                        self.check_unavailable("partial cluster")
                # The health manager promotes new records through its
                # recovery state machine before all peers are serving.
                self.wait_for("all workers healthy", lambda: self.get("/admin/v1/nodes")["healthy_count"] == count)
                nodes = self.get("/admin/v1/nodes")
                self.result["nodes"] = nodes["nodes"]
                self.check("all workers registered and healthy", nodes["healthy_count"] == count)

            self.check("inference readiness", self.get("/ready")["status"] == "ready")
            models = self.get("/v1/models")["data"]
            self.check("requested model listed", any(m["id"] == self.args.model for m in models))
            try:
                with self.request("/v1/models", auth=False):
                    raise AssertionError("unauthenticated model listing was accepted")
            except urllib.error.HTTPError as exc:
                self.check("API rejects missing credentials", exc.code == 401)

            payload = {"model": self.args.model, "messages": [{"role": "user", "content": "Once upon a time"}],
                       "max_tokens": 16, "temperature": 0, "seed": 42}
            before = time.monotonic()
            with self.request("/v1/chat/completions", payload) as response:
                answer = json.load(response)
            self.result["completion_seconds"] = round(time.monotonic() - before, 3)
            text = answer["choices"][0]["message"]["content"]
            self.check("real chat produces text", isinstance(text, str) and bool(text.strip()))
            self.check("OpenAI completion envelope", answer["object"] == "chat.completion" and bool(answer["id"]))
            self.check("token usage recorded", answer["usage"]["completion_tokens"] > 0)
            self.result["completion"] = answer

            chunks, done, streamed, terminal = [], False, "", False
            with self.request("/v1/chat/completions", {**payload, "stream": True}) as response:
                self.check("SSE content type", response.headers.get_content_type() == "text/event-stream")
                for raw in response:
                    line = raw.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        done = True
                        break
                    chunk = json.loads(line[6:])
                    if "error" in chunk:
                        raise AssertionError(f"stream failed: {chunk['error']}")
                    chunks.append(chunk)
                    for choice in chunk.get("choices", []):
                        streamed += choice.get("delta", {}).get("content") or ""
                        terminal |= choice.get("finish_reason") is not None
            self.check("real stream produces text", bool(streamed.strip()))
            self.result["stream_text"] = streamed
            self.check("greedy streaming matches non-streaming", streamed == text)
            self.check("stream has terminal event and DONE", terminal and done)
            self.check("OpenAI stream envelope", bool(chunks) and all(c.get("object") == "chat.completion.chunk" for c in chunks))

            import httpx

            from distllm.sdk import DistLLMClientSync

            with DistLLMClientSync(
                base_url=self.base, api_key=self.api_key, timeout=90,
                transport=httpx.HTTPTransport(trust_env=False),
            ) as client:
                sdk_args = {name: payload[name] for name in ("model", "messages", "temperature", "top_p", "max_tokens") if name in payload}
                sdk_answer = client.chat_completions(**sdk_args)
                self.check("Python SDK completion matches HTTP", sdk_answer.choices[0].message.content == text)
                sdk_text = "".join(client.chat_completions_stream(**sdk_args))
                self.check("Python SDK stream matches HTTP", sdk_text == text)

            if self.mode == "distributed":
                self.stop(worker)
                self.processes.remove(worker)
                self.wait_for("worker loss reflected in readiness", lambda: self.status("/ready") == 503)
                self.check_unavailable("worker stopped")
                self.spawn(f"{node_id}-restarted", "distllm.dist.worker", worker_args, env, temp)
                self.wait_for("worker restart restores readiness", lambda: self.status("/ready") == 200)
                with self.request("/v1/chat/completions", payload) as response:
                    recovered = json.load(response)
                self.check("worker restart restores identical greedy output",
                           recovered["choices"][0]["message"]["content"] == text)
            self.result["passed"] = True
        except Exception as exc:
            self.result["error"] = str(exc).replace(self.api_key, "[REDACTED]").replace(self.cluster_key, "[REDACTED]")
            print(f"[{self.mode}] FAIL {self.result['error']}", file=sys.stderr, flush=True)
        finally:
            for proc in reversed(self.processes):
                try:
                    self.stop(proc)
                except Exception as exc:
                    self.result.update(passed=False, error=str(exc))
            self.logs.close()
            if workspace is not None:
                for attempt in range(10):
                    try:
                        workspace.cleanup()
                        break
                    except PermissionError:
                        # Windows can release SQLite/AV handles just after
                        # process exit. Bound the retry and report failures.
                        if attempt == 9:
                            self.result.update(passed=False, error=f"Scratch state is still locked: {workspace.name}")
                        else:
                            time.sleep(0.2)
            self.result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return self.result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", help="Hugging Face commit SHA (recommended for reproducible runs)")
    parser.add_argument("--mode", choices=("local", "distributed", "all"), default="all")
    parser.add_argument("--layers", type=int, default=8, help="Actual layer count of the chosen model")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--offline", action="store_true", help="Use only the existing Hugging Face cache")
    parser.add_argument("--output", type=Path, default=Path(".distllm/validation/launch"))
    args = parser.parse_args()
    if not 1 <= args.workers <= args.layers or args.startup_timeout <= 0:
        parser.error("Require 1 <= workers <= layers and a positive startup timeout")
    modes = ("local", "distributed") if args.mode == "all" else (args.mode,)
    output = args.output.resolve()
    report = {
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "model": args.model, "revision": args.revision or os.environ.get("DISTLLM_MODEL_REVISION", "main"),
        "python": sys.version, "platform": sys.platform,
        "package_location": importlib.util.find_spec("distllm").origin,
        "versions": {name: importlib.metadata.version(name) for name in ("distributed-llm", "torch", "transformers", "grpcio", "protobuf")},
        "scope": "CPU processes on one host; real HTTP, gRPC and checkpoint inference",
        "results": [],
    }
    for mode in modes:
        result = Verification(args, mode, output / mode).run()
        report["results"].append(result)
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not result["passed"]:
            print(f"See logs and report in {output}", file=sys.stderr)
            return 1
    if len(report["results"]) == 2:
        local, distributed = report["results"]
        equivalent = local["completion"]["choices"][0]["message"]["content"] == distributed["completion"]["choices"][0]["message"]["content"]
        report["local_distributed_greedy_match"] = equivalent
        (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if not equivalent:
            print("FAIL distributed output differs from local greedy output", file=sys.stderr)
            return 1
    print(f"Verification passed. Report: {output / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
