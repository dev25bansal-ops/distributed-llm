"""Exercise a real installed server and real model workers before a demo.

No inference is mocked. Local and distributed modes run sequentially. The
distributed mode starts two independent CPU worker processes by default.
The optional CUDA check places both workers on this host's first GPU.
Use a small, ungated checkpoint; this is a correctness smoke test, not a
claim about chat quality, pooled GPU capacity, or multi-machine performance.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.metadata
import importlib.util
import ipaddress
import json
import os
import secrets
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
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
        self.role_keys = {role: secrets.token_urlsafe(32) for role in
                          ("admin", "user-admin", "model-admin", "auditor", "inference-only", "read-only")}
        self.role_keys["admin"] = self.api_key
        self.api_port, self.grpc_port = free_port(), free_port()
        self.base = f"http://127.0.0.1:{self.api_port}"
        self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.ssl_context = None
        self.tls_paths = None
        self.result = {"mode": mode, "passed": False, "checks": []}

    def request(self, path, payload=None, *, auth=True):
        token = self.api_key if auth is True else auth
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode()
        return self.http.open(urllib.request.Request(self.base + path, data=data, headers=headers), timeout=90)

    def get(self, path):
        with self.request(path) as response:
            return json.load(response)

    def status(self, path, payload=None, *, auth=True):
        try:
            with self.request(path, payload, auth=auth) as response:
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

    def check_worker_authentication(self, nodes):
        import grpc

        from distllm.dist import node_pb2, node_pb2_grpc

        for node in nodes:
            target = f"{node['host']}:{node['port']}"
            if self.tls_paths:
                channel = grpc.secure_channel(target, grpc.ssl_channel_credentials(self.tls_paths["ca"].read_bytes()))
                for name, invalid in (
                    ("plaintext", grpc.insecure_channel(target)),
                    ("untrusted CA", grpc.secure_channel(target, grpc.ssl_channel_credentials())),
                    ("wrong hostname", grpc.secure_channel(target,
                     grpc.ssl_channel_credentials(self.tls_paths["ca"].read_bytes()),
                     options=[("grpc.ssl_target_name_override", "wrong.invalid")])),
                ):
                    with invalid:
                        try:
                            node_pb2_grpc.NodeServiceStub(invalid).HealthCheck(
                                node_pb2.HealthCheckRequest(cluster_key=self.cluster_key), timeout=2)
                        except grpc.RpcError:
                            self.check(f"TLS worker rejects {name}", True)
                        else:
                            raise AssertionError(f"TLS worker accepted {name}")
            else:
                channel = grpc.insecure_channel(target)
            with channel:
                stub = node_pb2_grpc.NodeServiceStub(channel)
                for key in ("", "incorrect-verification-key"):
                    denied = stub.HealthCheck(node_pb2.HealthCheckRequest(cluster_key=key), timeout=10)
                    self.check("worker rejects unauthorized health probe", not denied.healthy and not denied.node_id)
                    denied_forward = stub.ForwardPass(node_pb2.ForwardPassRequest(cluster_key=key), timeout=10)
                    self.check("worker rejects unauthorized forward",
                               not denied_forward.success and denied_forward.error_message == "authentication failed")
                health = stub.HealthCheck(node_pb2.HealthCheckRequest(cluster_key=self.cluster_key), timeout=10)
                self.check("worker accepts authenticated health probe", health.healthy)

    def check_http_tls(self):
        if not self.tls_paths:
            return
        untrusted = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                    urllib.request.HTTPSHandler(context=ssl.create_default_context()))
        try:
            untrusted.open(f"{self.base}/health", timeout=5)
        except urllib.error.URLError as exc:
            self.check("HTTPS rejects an untrusted CA", isinstance(exc.reason, ssl.SSLCertVerificationError))
        else:
            raise AssertionError("HTTPS succeeded without trusting the test CA")
        with socket.create_connection(("127.0.0.1", self.api_port), timeout=5) as sock:
            try:
                self.ssl_context.wrap_socket(sock, server_hostname="wrong.invalid")
            except ssl.SSLCertVerificationError:
                self.check("HTTPS rejects a wrong hostname", True)
            else:
                raise AssertionError("HTTPS accepted a wrong hostname")
        self.result["transport"] = "HTTPS and server-authenticated worker TLS; generated one-day local test CA"

    def check_loopback_listeners(self):
        expected = {self.api_port, self.grpc_port}
        expected.update(node["port"] for node in self.result.get("nodes", []))
        listeners = []
        for proc in self.processes:
            root = psutil.Process(proc.pid)
            for owner in (root, *root.children(recursive=True)):
                listeners.extend(conn.laddr for conn in owner.net_connections(kind="tcp")
                                 if conn.status == psutil.CONN_LISTEN and conn.laddr.port in expected)
        self.result["listener_addresses"] = [{"ip": addr.ip, "port": addr.port} for addr in listeners]
        self.result["expected_listener_ports"] = sorted(expected)

        def is_loopback(address):
            parsed = ipaddress.ip_address(address)
            return (getattr(parsed, "ipv4_mapped", None) or parsed).is_loopback

        self.check("API and RPC listeners are bound to loopback",
                   {addr.port for addr in listeners} == expected and
                   all(is_loopback(addr.ip) for addr in listeners))

    def check_access_control(self, payload):
        """Exercise every configured role against the launch API surface."""
        matrix = {}
        for role, key in self.role_keys.items():
            statuses = {}
            for path in ("/v1/models", "/admin/v1/nodes"):
                statuses[path] = self.status(path, auth=key)
                expected = 200 if path == "/v1/models" or role in ("admin", "model-admin") else 403
                self.check(f"{role}: {path} returns {expected}", statuses[path] == expected)
            expected = 200 if role in ("admin", "model-admin", "inference-only") else 403
            for stream in (False, True):
                for path, body in (
                    ("/v1/chat/completions", {**payload, "max_tokens": 0, "stream": stream}),
                    ("/v1/completions", {"model": self.args.model, "prompt": "hi", "max_tokens": 0, "stream": stream}),
                ):
                    label = f"{path} stream={stream}"
                    statuses[label] = self.status(path, body, auth=key)
                    self.check(f"{role}: {label} returns {expected}", statuses[label] == expected)
            matrix[role] = statuses
        self.result["access_control"] = matrix

    def check_reliability(self, payload, expected, *, seed_offset=0):
        """Small live isolation/disconnect check; no throughput certification."""
        def owned_memory():
            totals = []
            for proc in self.processes:
                parent = psutil.Process(proc.pid)
                totals.append(sum(p.memory_info().rss for p in [parent, *parent.children(recursive=True)]))
            return totals

        def complete(index):
            # Unique payloads bypass response deduplication. Greedy sampling
            # ignores these distinct seeds and must keep the same answer.
            body = {**payload, "seed": seed_offset + 1000 + index, "stream": bool(index % 2)}
            started = time.monotonic()
            with self.request("/v1/chat/completions", body) as response:
                if not body["stream"]:
                    answer = json.load(response)
                    text, request_id = answer["choices"][0]["message"]["content"], answer["id"]
                else:
                    text, request_id, done = "", None, False
                    for raw in response:
                        if not raw.startswith(b"data: "):
                            continue
                        if raw.strip() == b"data: [DONE]":
                            done = True
                            break
                        chunk = json.loads(raw[6:])
                        if "error" in chunk:
                            raise AssertionError(f"Concurrent stream failed: {chunk['error']}")
                        request_id = chunk["id"]
                        text += chunk["choices"][0]["delta"].get("content", "")
                    if not done:
                        raise AssertionError("Concurrent stream ended without DONE")
            return text, request_id, round(time.monotonic() - started, 3)

        before = owned_memory()
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(complete, range(8)))
        self.check("eight mixed requests with four concurrent clients preserve greedy output",
                   all(text == expected for text, _, _ in results))
        self.check("concurrent requests have distinct response IDs", len({rid for _, rid, _ in results}) == 8)
        self.result["reliability"] = {
            "requests": 8, "client_workers": 4, "seed_offset": seed_offset,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "request_seconds": [seconds for _, _, seconds in results],
            "rss_before_bytes": before,
        }
        cleanup_seconds = []
        for index in range(6):
            body = {**payload, "seed": seed_offset + 2000 + index, "max_tokens": 128, "stream": True}
            with self.request("/v1/chat/completions", body) as response:
                count, request_id = 0, None
                for raw in response:
                    if not raw.startswith(b"data: "):
                        continue
                    if raw.strip() == b"data: [DONE]":
                        raise AssertionError("Stream completed before disconnect probe")
                    chunk = json.loads(raw[6:])
                    request_id = chunk["id"]
                    if chunk["choices"][0]["delta"].get("content"):
                        count += 1
                    if count >= 2:
                        break
                if count < 2 or not request_id:
                    raise AssertionError("Stream ended before two content chunks")
                path = f"/v1/update-params/{request_id}"
                self.check("disconnect probe is registered while stream is live",
                           self.status(path, {"temperature": 0}) == 200)
            started = time.monotonic()
            while time.monotonic() - started < 15:
                status = self.status(path, {"temperature": 0})
                if status == 404:
                    break
                if status != 200:
                    raise AssertionError(f"Unexpected cleanup probe status: {status}")
                time.sleep(0.1)
            self.check("disconnected stream releases parameter state", status == 404)
            cleanup_seconds.append(round(time.monotonic() - started, 3))
        self.check("fresh inference after disconnects matches baseline", complete(99)[0] == expected)
        self.check("service remains ready after disconnects", self.status("/ready") == 200)
        self.result["reliability"].update(
            disconnect_requests=6, disconnect_cleanup_seconds=cleanup_seconds, rss_after_bytes=owned_memory(),
        )

    def check_delegated_key(self, payload, expected):
        """A newly issued restricted credential must execute real inference."""
        expiry = (datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)).isoformat()
        with self.request("/v1/api-keys", {
            "label": "launch-inference-check", "role": "inference-only", "expires_at": expiry,
        }) as response:
            created = json.load(response)
        self.check("API issues a durable inference credential", created["persistent"] is True)
        delegated = created["key"]
        try:
            with self.request("/v1/chat/completions", payload, auth=delegated) as response:
                answer = json.load(response)
            self.check("generated inference key returns matching real output",
                       answer["choices"][0]["message"]["content"] == expected)
            self.check("generated inference key cannot manage credentials",
                       self.status("/v1/api-keys", auth=delegated) == 403)
        finally:
            request = urllib.request.Request(
                self.base + f"/v1/api-keys/{created['id']}", method="DELETE",
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            with self.http.open(request, timeout=30) as response:
                self.check("generated inference key is revoked", response.status == 200)
        self.check("revoked generated key cannot invoke inference",
                   self.status("/v1/chat/completions", payload, auth=delegated) == 401)

    def stop(self, proc):
        """Stop only this runner's child and its descendants."""
        if proc.poll() is not None:
            return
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
                for child in reversed(owned[1:]):
                    with contextlib.suppress(psutil.NoSuchProcess):
                        child.terminate()
                proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
        _, alive = psutil.wait_procs(owned, timeout=10)
        for process in alive:
            with contextlib.suppress(psutil.NoSuchProcess):
                process.kill()
        _, alive = psutil.wait_procs(alive, timeout=10)
        if alive:
            raise RuntimeError("An owned process did not exit during cleanup")

    def check(self, name, condition):
        if not condition:
            raise AssertionError(name)
        self.result["checks"].append(name)
        print(f"[{self.mode}] PASS {name}", flush=True)

    def check_evaluation(self, expected_text):
        """Check real evaluator transport/scoring, not independent model quality."""
        samples = [{"question": self.args.prompt, "answer": expected_text, "category": "transport_parity"}]
        payload = {
            "model_id": self.args.model, "benchmarks": ["custom"], "samples": samples,
            "workload_name": "transport-parity-smoke", "max_tokens": self.args.max_tokens,
            "temperature": 0,
        }
        with self.request("/v1/eval/run", payload) as response:
            evaluation = json.load(response)
        report = evaluation["reports"]["custom"]
        (self.directory / "evaluation-transport-parity.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
        self.check("evaluation completes real inference", evaluation["success"] and report["status"] == "completed")
        self.check("evaluation matches chat template and greedy output", report["results"][0]["prediction"] == expected_text and report["metrics"]["mean_score"] == 1)
        self.check("evaluation records checkpoint and input provenance", report["config"]["model_revision"] == self.args.revision and report["config"]["input_format"] == "single_user_chat")
        detail = self.get(f"/v1/eval/results/{report['report_id']}")
        self.check("evaluation detail retains its sample", detail["results"][0]["prediction"] == expected_text)
        self.check("evaluation rejects missing credentials", self.status("/v1/eval/run", payload, auth=False) == 401)
        for name, changes in (("wrong-model", {"model_id": "unregistered-evaluation-fixture"}), ("unavailable-benchmark", {"benchmarks": ["humaneval"], "samples": None})):
            with self.request("/v1/eval/run", {**payload, **changes}) as response:
                failure = json.load(response)
            (self.directory / f"evaluation-{name}.json").write_text(json.dumps(failure, indent=2), encoding="utf-8")
            self.check(f"evaluation refuses {name}", not failure["success"] and all(r["status"] == "failed" for r in failure["reports"].values()))
        source = self.directory / "transport-parity.jsonl"
        source.write_text(json.dumps(samples[0]) + "\n", encoding="utf-8")
        env = os.environ.copy()
        env.update(API_KEY=self.api_key, DISTLLM_API_KEY=self.api_key)
        command = [sys.executable, "-m", "distllm.cli.main", "benchmark", "eval", self.args.model,
                   "--url", self.base, "--samples-file", str(source), "--max-tokens", str(self.args.max_tokens), "--min-score", "1"]
        if self.ssl_context:
            env["SSL_CERT_FILE"] = str(self.tls_paths["ca"])
        for label, expected_code in (("passed", 0), ("failed", 1)):
            if expected_code:
                source.write_text(json.dumps({**samples[0], "answer": "deliberately-incorrect-reference-for-negative-check"}) + "\n", encoding="utf-8")
            output = self.directory / f"evaluation-cli-{label}.json"
            completed = subprocess.run([*command, "--json", str(output)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=150)
            (self.directory / f"evaluation-cli-{label}.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
            self.check(f"evaluation CLI quality gate {label} exit", completed.returncode == expected_code)
            evidence = json.loads(output.read_text(encoding="utf-8"))
            self.check(f"evaluation CLI preserves {label} evidence", evidence["quality_gate"]["passed"] == (expected_code == 0))
        self.result["evaluation"] = {"passed": True, "scope": "One model response used as its own reference to verify transport and scoring; not independent quality evidence.", "dataset_sha256": report["config"]["dataset_sha256"]}
        workload = getattr(self.args, "evaluation_workload", None)
        if workload:
            workload_output = self.directory / "evaluation-workload.json"
            workload_command = [*command]
            workload_command[workload_command.index("--samples-file") + 1] = str(workload.resolve())
            completed = subprocess.run([*workload_command, "--json", str(workload_output)], env=env, capture_output=True, text=True, encoding="utf-8", timeout=300)
            (self.directory / "evaluation-workload.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
            evidence = json.loads(workload_output.read_text(encoding="utf-8"))
            self.check("evaluation executes the example workload", evidence["success"] and completed.returncode in (0, 1))
            workload_report = evidence["reports"]["custom"]
            self.result["evaluation"]["example_workload"] = {
                "source_file": workload.name, "metrics": workload_report["metrics"],
                "dataset_sha256": workload_report["config"]["dataset_sha256"],
                "quality_gate": evidence["quality_gate"],
                "scope": "Fictional example workload; threshold 1 is illustrative, not customer acceptance.",
            }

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
            configuration = {"nodes": []}
            if getattr(self.args, "tls", False):
                from launch_tls import create_test_pki

                self.tls_paths = create_test_pki(Path(temp) / "tls")
                self.ssl_context = ssl.create_default_context(cafile=str(self.tls_paths["ca"]))
                self.base = f"https://127.0.0.1:{self.api_port}"
                self.http = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                            urllib.request.HTTPSHandler(context=self.ssl_context))
                configuration["tls"] = {"enabled": True, "cert_file": str(self.tls_paths["server"]),
                                        "key_file": str(self.tls_paths["server_key"]),
                                        "ca_cert_file": str(self.tls_paths["ca"])}
            env = os.environ.copy()
            env.update({
                "API_KEY": self.api_key, "DISTLLM_API_KEY": self.api_key,
                "DISTLLM_CLUSTER_KEY": self.cluster_key,
                "DISTLLM_API_PORT": str(self.api_port),
                "DISTLLM_COORDINATOR_API_URL": self.base,
                "DISTLLM_PIPELINE_TLS": "1" if self.tls_paths else "0",
                "DISTLLM_DATA_DIR": str(Path(temp) / "data"),
                "DISTLLM_TEAM_DB": str(Path(temp) / "data/team.sqlite3"),
                "DISTLLM_API_KEYS_DB": str(Path(temp) / "data/api-keys.sqlite3"),
                "CUDA_VISIBLE_DEVICES": "0" if getattr(self.args, "device", "cpu") == "cuda:0" else "-1",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "false",
                "PYTHONIOENCODING": "utf-8",
            })
            for name in ("API_KEYS", "API_KEYS_FILE"):
                env.pop(name, None)
            if getattr(self.args, "access_control", False):
                env["API_KEYS"] = json.dumps({"keys": [
                    {"key": key, "role": role, "key_id": f"verify-{role}"}
                    for role, key in self.role_keys.items()
                ]})
            if self.args.revision:
                env["DISTLLM_MODEL_REVISION"] = self.args.revision
            if self.args.offline:
                env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
            # An explicit empty config prevents the repository's example
            # topology (or the caller's working directory) leaking into
            # this isolated correctness run.
            config = Path(temp) / "config.yaml"
            config.write_text(json.dumps(configuration), encoding="utf-8")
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
            self.check_http_tls()

            if self.mode == "distributed":
                self.check_unavailable("empty cluster")
                count, layers = self.args.workers, self.args.layers
                # Worker CLI names a backend; CUDA_VISIBLE_DEVICES selects
                # the physical adapter and exposes it as logical device 0.
                worker_device = "cuda" if getattr(self.args, "device", "cpu") == "cuda:0" else "cpu"
                for i in range(count):
                    node_id = f"verify-worker-{i}"
                    worker_args = [
                        "--node-id", node_id, "--model", self.args.model,
                        "--start-layer", str(i * layers // count),
                        "--end-layer", str((i + 1) * layers // count - 1),
                        "--total-layers", str(layers), "--device", worker_device,
                        "--dtype", "float32", "--port", str(free_port()),
                        "--coordinator-host", "127.0.0.1",
                        "--coordinator-port", str(self.grpc_port), "--host", "127.0.0.1",
                    ]
                    if self.tls_paths:
                        worker_args += ["--tls-cert", str(self.tls_paths["server"]),
                                        "--tls-key", str(self.tls_paths["server_key"]),
                                        "--tls-ca", str(self.tls_paths["ca"])]
                    else:
                        worker_args.append("--insecure")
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
                self.check_worker_authentication(nodes["nodes"])

            self.check("inference readiness", self.get("/ready")["status"] == "ready")
            self.check_loopback_listeners()
            models = self.get("/v1/models")["data"]
            self.check("requested model listed", any(m["id"] == self.args.model for m in models))
            try:
                with self.request("/v1/models", auth=False):
                    raise AssertionError("unauthenticated model listing was accepted")
            except urllib.error.HTTPError as exc:
                self.check("API rejects missing credentials", exc.code == 401)

            payload = {"model": self.args.model, "messages": [{"role": "user", "content": self.args.prompt}],
                       "max_tokens": self.args.max_tokens, "temperature": 0, "seed": 42}
            if getattr(self.args, "access_control", False):
                self.check_access_control(payload)
            before = time.monotonic()
            with self.request("/v1/chat/completions", payload) as response:
                answer = json.load(response)
            self.result["completion_seconds"] = round(time.monotonic() - before, 3)
            text = answer["choices"][0]["message"]["content"]
            self.check("real chat produces text", isinstance(text, str) and bool(text.strip()))
            self.check("OpenAI completion envelope", answer["object"] == "chat.completion" and bool(answer["id"]))
            self.check("token usage recorded", answer["usage"]["completion_tokens"] > 0)
            self.result["completion"] = answer
            if getattr(self.args, "access_control", False):
                self.check_delegated_key(payload, text)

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
                transport=httpx.HTTPTransport(trust_env=False, verify=self.ssl_context or True),
            ) as client:
                sdk_args = {name: payload[name] for name in ("model", "messages", "temperature", "top_p", "max_tokens") if name in payload}
                sdk_answer = client.chat_completions(**sdk_args)
                self.check("Python SDK completion matches HTTP", sdk_answer.choices[0].message.content == text)
                sdk_text = "".join(client.chat_completions_stream(**sdk_args))
                self.check("Python SDK stream matches HTTP", sdk_text == text)

            if self.args.reliability:
                self.check_reliability(payload, text)
            if getattr(self.args, "evaluation", False) or getattr(self.args, "evaluation_workload", None):
                self.check_evaluation(text)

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
                    self.result["passed"] = False
                    self.result.setdefault("error", str(exc))
                    self.result.setdefault("cleanup_errors", []).append(str(exc))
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
                            error = f"Scratch state is still locked: {workspace.name}"
                            self.result["passed"] = False
                            self.result.setdefault("error", error)
                            self.result.setdefault("cleanup_errors", []).append(error)
                        else:
                            time.sleep(0.2)
            self.result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return self.result


def build_parser(*, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--revision", help="Hugging Face commit SHA (recommended for reproducible runs)")
    parser.add_argument("--mode", choices=("local", "distributed", "all"), default="all")
    parser.add_argument("--layers", type=int, default=8, help="Actual layer count of the chosen model")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu",
                        help="CPU by default; cuda:0 uses one physical GPU for every worker")
    parser.add_argument("--startup-timeout", type=int, default=300)
    parser.add_argument("--offline", action="store_true", help="Use only the existing Hugging Face cache")
    parser.add_argument("--tls", action="store_true", help="Verify HTTPS and worker TLS with an ephemeral local test CA")
    parser.add_argument("--reliability", action="store_true", help="Also check mixed concurrency and early client disconnects")
    parser.add_argument("--access-control", action="store_true", help="Also check all six API roles against the launch endpoints")
    parser.add_argument("--evaluation", action="store_true", help="Also verify real custom evaluation, persistence and CLI quality gates")
    parser.add_argument("--evaluation-workload", type=Path, help="Also record a JSONL example workload with an illustrative minimum score of 1")
    parser.add_argument("--output", type=Path, default=Path(".distllm/validation/launch"))
    return parser


def main(args=None):
    parser = build_parser()
    args = parser.parse_args() if args is None else args
    if not 1 <= args.workers <= args.layers or args.startup_timeout <= 0:
        parser.error("Require 1 <= workers <= layers and a positive startup timeout")
    if not args.prompt.strip() or not 1 <= args.max_tokens <= 8192:
        parser.error("Require a nonempty prompt and 1 <= max-tokens <= 8192")
    hardware = {"requested_device": args.device}
    if args.device == "cuda:0":
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        import torch

        if not torch.cuda.is_available():
            parser.error("cuda:0 requires a CUDA-enabled Torch installation and an available GPU")
        hardware.update(gpu_name=torch.cuda.get_device_name(0), cuda_runtime=torch.version.cuda,
                        gpu_memory_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    modes = ("local", "distributed") if args.mode == "all" else (args.mode,)
    output = args.output.resolve()
    report = {
        "created_at": datetime.datetime.now(datetime.UTC).isoformat(),
        "model": args.model, "revision": args.revision or os.environ.get("DISTLLM_MODEL_REVISION", "main"),
        "prompt": args.prompt, "max_tokens": args.max_tokens,
        "python": sys.version, "platform": sys.platform,
        "package_location": importlib.util.find_spec("distllm").origin,
        "versions": {name: importlib.metadata.version(name) for name in ("distributed-llm", "torch", "transformers", "grpcio", "protobuf")},
        "scope": ("CPU processes on one host; real HTTP, gRPC and checkpoint inference" if args.device == "cpu"
                  else "Multiple processes on one host sharing one CUDA GPU; real HTTP, gRPC and checkpoint inference"),
        "hardware": hardware,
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
