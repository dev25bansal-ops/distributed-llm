"""Verify real inference through a loopback Caddy HTTPS reverse proxy.

Provide an existing Caddy executable. This runner never installs software,
uses an ephemeral test CA and binds only to loopback. It accepts the normal
verify_launch.py options and always enables TLS and reliability checks.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

import verify_launch


class ProxyVerification(verify_launch.Verification):
    caddy: Path
    ui_dir: Path | None = None
    frontend_dir: Path | None = None
    browser_channel: str | None = None
    record_video: bool = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.proxy_port = verify_launch.free_port()
        self.proxy_base = f"https://127.0.0.1:{self.proxy_port}"

    def spawn(self, label, module, arguments, env, cwd):
        if module == "distllm.api.server":
            env = {**env, "DISTLLM_CSRF_ALLOWED_ORIGINS": self.proxy_base,
                   "DISTLLM_TRUST_PROXY_HEADERS": "true", "DISTLLM_TRUSTED_PROXIES": "127.0.0.1"}
            if self.ui_dir:
                arguments = [*arguments, "--ui-dir", str(self.ui_dir)]
        return super().spawn(label, module, arguments, env, cwd)

    def check_reliability(self, payload, expected):
        super().check_reliability(payload, expected)
        direct_reliability = self.result["reliability"]
        pki = self.tls_paths
        assert pki is not None, "Reverse proxy verification requires --tls"
        config = pki["ca"].parent / "Caddyfile"
        def quote(path):
            return json.dumps(path.as_posix())
        config.write_text(
            "{\n admin off\n auto_https off\n persist_config off\n servers {\n  protocols h1 h2\n }\n"
            f" storage file_system {{\n  root {quote(pki['ca'].parent / 'caddy-storage')}\n }}\n}}\n"
            f"{self.proxy_base} {{\n bind 127.0.0.1\n"
            f" tls {quote(pki['server'])} {quote(pki['server_key'])}\n"
            f" reverse_proxy {self.base} {{\n"
            "  header_up X-Real-IP {remote_host}\n"
            "  transport http {\n   tls_trust_pool file {\n"
            f"    pem_file {quote(pki['ca'])}\n"
            "   }\n  }\n }\n}\n", encoding="utf-8",
        )
        log = self.logs.enter_context((self.directory / "caddy.log").open("w", encoding="utf-8"))
        proc = subprocess.Popen([str(self.caddy), "run", "--config", str(config), "--adapter", "caddyfile"],
                                stdout=log, stderr=subprocess.STDOUT, cwd=config.parent)
        self.processes.append(proc)
        direct_base = self.base
        start = len(self.result["checks"])
        self.base = self.proxy_base
        try:
            self.wait_for("reverse proxy readiness", lambda: self.status("/ready") == 200)
            self.check("reverse proxy refuses missing API credential", self.status("/v1/models", auth=False) == 401)
            self.check("reverse proxy refuses incorrect API credential", self.status("/v1/models", auth="incorrect-proxy-test-key") == 401)
            with self.request("/v1/chat/completions", {**payload, "seed": 8100, "stream": False}) as response:
                self.check("reverse proxy JSON matches direct greedy output",
                           json.load(response)["choices"][0]["message"]["content"] == expected)
            self._check_origin(payload)
            self._check_trust()
            if self.ui_dir:
                with self.request("/app/", auth=False) as response:
                    self.check("reverse proxy serves built browser assets", b"/app/assets/" in response.read())
            super().check_reliability(payload, expected, seed_offset=10000)
            browser = self._check_browser() if self.frontend_dir and self.mode == "distributed" else None
            self.result["reverse_proxy"] = {
                "software": subprocess.check_output([str(self.caddy), "version"], text=True, timeout=10).strip(),
                "executable_sha256": hashlib.sha256(self.caddy.read_bytes()).hexdigest(),
                "transport": "HTTPS client to Caddy; verified HTTPS upstream; worker TLS",
                "scope": "Local and distributed inference on one computer; all listeners use loopback",
                "checks": self.result["checks"][start:], "reliability": self.result["reliability"],
                "built_ui_assets_checked": self.ui_dir is not None,
                "browser": browser,
            }
        finally:
            self.base = direct_base
            self.result["reliability"] = direct_reliability
            self.stop(proc)
            self.processes.remove(proc)
        with socket.socket() as probe:
            probe.settimeout(2)
            self.check("reverse proxy listener closes after shutdown",
                       probe.connect_ex(("127.0.0.1", self.proxy_port)) != 0)

    def _check_browser(self):
        output = self.directory / "browser"
        output.mkdir(parents=True, exist_ok=True)
        report_path = output / "report.json"
        report_path.write_text(json.dumps({"passed": False, "error": "Browser check has not completed"}) + "\n",
                               encoding="utf-8")
        env = {**os.environ,
               "DISTLLM_UI_FRONTEND_DIR": str(self.frontend_dir),
               "DISTLLM_UI_OUTPUT": str(output), "DISTLLM_UI_API_KEY": self.api_key,
               "DISTLLM_UI_MODEL": self.args.model, "DISTLLM_UI_REVISION": self.args.revision or "",
               "DISTLLM_UI_PROMPT": self.args.prompt, "DISTLLM_UI_MAX_TOKENS": str(self.args.max_tokens),
               "DISTLLM_UI_LAYERS": str(self.args.layers), "DISTLLM_UI_URL": self.base + "/app/",
               "DISTLLM_UI_SERVING": "api", "DISTLLM_UI_DEMO": "1",
               "DISTLLM_UI_BROWSER_CHANNEL": self.browser_channel or "",
               "DISTLLM_UI_RECORD_VIDEO": "1" if self.record_video else "0",
               "DISTLLM_UI_TEST_SERVER_CERT": str(self.tls_paths["server"]),
               # Node's API client trusts this CA only for this child process.
               "NODE_EXTRA_CA_CERTS": str(self.tls_paths["ca"])}
        script = Path(__file__).resolve().parents[1] / "tauri/scripts/verify-live.mjs"
        with (output / "browser.log").open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(["node", str(script)], env=env, stdout=log, stderr=subprocess.STDOUT)
            self.processes.append(proc)
            try:
                if proc.wait(timeout=150):
                    raise subprocess.CalledProcessError(proc.returncode, proc.args)
            finally:
                # Keep the parent alive until we capture/stop its descendants.
                # subprocess.run kills only Node on timeout, which can orphan
                # the browser and video encoder.
                self.stop(proc)
                self.processes.remove(proc)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.check("reverse proxy browser streams real inference and displays both workers", report["passed"])
        return report

    def _check_origin(self, payload):
        for origin, expected_status in ((self.proxy_base, 200), ("https://untrusted.invalid", 403)):
            request = urllib.request.Request(
                self.base + "/v1/chat/completions",
                json.dumps({**payload, "seed": 8200, "stream": False}).encode(),
                {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "Origin": origin},
            )
            try:
                with self.http.open(request, timeout=90) as response:
                    status = response.status
            except urllib.error.HTTPError as error:
                with error:
                    status = error.code
            self.check(f"reverse proxy Origin check returns {expected_status}", status == expected_status)

    def _check_trust(self):
        untrusted = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                        urllib.request.HTTPSHandler(context=ssl.create_default_context()))
        try:
            untrusted.open(self.base + "/health", timeout=5)
        except urllib.error.URLError as error:
            self.check("reverse proxy certificate rejects an untrusted CA",
                       isinstance(error.reason, ssl.SSLCertVerificationError))
        else:
            raise AssertionError("Reverse proxy accepted an untrusted CA")
        with socket.create_connection(("127.0.0.1", self.proxy_port), timeout=5) as sock:
            try:
                # IP literals omit SNI, so the server presents the same
                # certificate as the positive control. The client must reject
                # its mismatched IP SAN rather than accepting a generic
                # server-side SNI rejection as hostname verification.
                with self.ssl_context.wrap_socket(sock, server_hostname="127.0.0.2"):
                    pass
            except ssl.SSLCertVerificationError as error:
                self.check("reverse proxy certificate rejects wrong hostname", error.verify_code == 64)
            else:
                raise AssertionError("Reverse proxy accepted wrong hostname")


def main():
    parser = verify_launch.build_parser(description=__doc__)
    parser.add_argument("--caddy", type=Path, required=True, help="Path to an existing Caddy executable")
    parser.add_argument("--ui-dir", type=Path, help="Optional UI build with base /app/")
    parser.add_argument("--frontend-dir", type=Path, help="Run the browser check using this frontend's installed Playwright")
    parser.add_argument("--browser-channel", help="Optional installed browser channel, e.g. chrome")
    parser.add_argument("--record-video", action="store_true", help="Record the optional browser check")
    options = parser.parse_args()
    caddy = options.caddy.resolve(strict=True)
    if not caddy.is_file():
        parser.error("--caddy must be an executable file")
    ui_dir = options.ui_dir.resolve(strict=True) if options.ui_dir else None
    if ui_dir and not (ui_dir / "index.html").is_file():
        parser.error("--ui-dir must contain index.html")
    if options.frontend_dir and not ui_dir:
        parser.error("--frontend-dir requires --ui-dir")
    frontend_dir = options.frontend_dir.resolve(strict=True) if options.frontend_dir else None
    if frontend_dir and not (frontend_dir / "node_modules/@playwright/test/package.json").is_file():
        parser.error("--frontend-dir must contain installed Playwright dependencies")
    if frontend_dir and options.workers != 2:
        parser.error("The optional browser scenario requires exactly two workers")
    if (options.browser_channel or options.record_video) and not frontend_dir:
        parser.error("--browser-channel and --record-video require --frontend-dir")
    ProxyVerification.caddy, ProxyVerification.ui_dir = caddy, ui_dir
    ProxyVerification.frontend_dir = frontend_dir
    ProxyVerification.browser_channel = options.browser_channel
    ProxyVerification.record_video = options.record_video
    original = verify_launch.Verification
    verify_launch.Verification = ProxyVerification
    options.tls = options.reliability = True
    try:
        return verify_launch.main(options)
    finally:
        verify_launch.Verification = original


if __name__ == "__main__":
    raise SystemExit(main())
