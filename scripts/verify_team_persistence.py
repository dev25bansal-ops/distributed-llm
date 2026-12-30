"""Reusable real-process account, sharing, inference and restart checks.

Called by verify_launch_ui.py --team-accounts with its owned cluster and
temporary data directory. No credentials are written to the report.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


def verify_team_restart(runner, server, server_args, env, root):
    checks, tokens = [], {runner.api_key}

    def check(label, passed):
        if not passed:
            raise AssertionError(label)
        checks.append(label)

    def call(method, path, body=None, token=None):
        request = urllib.request.Request(
            runner.base + "/v1" + path,
            method=method,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": "Bearer " + (token or runner.api_key),
                "Content-Type": "application/json",
            },
        )
        try:
            response = runner.http.open(request, timeout=90)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            raw = response.read()
            value = json.loads(raw) if raw else None
            check(
                "team response is not cacheable",
                response.headers.get("Cache-Control") == "no-store",
            )
            return response.status, value

    def person(name, role="member"):
        status, issued = call("POST", "/team/users", {"name": name, "role": role})
        check("create invited " + name, status == 201)
        tokens.add(issued["invitation"])
        status, session = call("POST", "/auth/invitation", {"invitation": issued["invitation"]})
        check("redeem " + name, status == 200)
        tokens.add(session["access_token"])
        return session

    owner, editor, outsider = (
        person("Restart owner"),
        person("Restart editor"),
        person("Uninvited admin", "admin"),
    )
    owner_token, editor_token = owner["access_token"], editor["access_token"]
    status, conversation = call(
        "POST", "/conversations", {"title": "Persistent private chat"}, owner_token
    )
    check("create personal history before restart", status == 201)
    path = "/conversations/" + conversation["id"]
    status, generated = call(
        "POST",
        path + "/messages",
        {
            "content": "What is the capital of France? Answer in one sentence.",
            "version": 0,
            "max_tokens": 32,
            "temperature": 0,
        },
        owner_token,
    )
    check(
        "real JSON generation saves an owned turn",
        status == 200 and bool(generated["message"]["content"].strip()),
    )
    answer = generated["message"]["content"]
    status, saved = call("GET", path, token=owner_token)
    check(
        "saved pair matches real inference",
        status == 200 and len(saved["messages"]) == 2 and saved["messages"][1]["content"] == answer,
    )
    status, _ = call(
        "PUT",
        path + "/members/" + editor["user"]["id"],
        {"role": "editor", "include_history": True},
        owner_token,
    )
    check("explicit editor membership before restart", status == 200)

    # A real socket disconnect after the first SSE event must release the lease.
    request = urllib.request.Request(
        runner.base + "/v1" + path + "/messages",
        method="POST",
        data=json.dumps(
            {
                "content": "Write a long story about a curious robot.",
                "version": 1,
                "max_tokens": 128,
                "temperature": 0,
                "stream": True,
            }
        ).encode(),
        headers={"Authorization": "Bearer " + editor_token, "Content-Type": "application/json"},
    )
    with runner.http.open(request, timeout=90) as response:
        check("real SSE socket opens", response.status == 200)
        check("real SSE begins with an event", response.readline().startswith(b"data: "))
    deadline = time.monotonic() + 15
    while True:
        status, after_disconnect = call("GET", path, token=owner_token)
        if not after_disconnect["generating"]:
            break
        if time.monotonic() >= deadline:
            raise AssertionError("Disconnected generation did not release its lease")
        time.sleep(0.1)
    check(
        "socket disconnect releases the turn without partial history",
        after_disconnect["version"] == 1 and len(after_disconnect["messages"]) == 2,
    )

    runner.stop(server)
    runner.processes.remove(server)
    restarted = runner.spawn("server-team-restarted", "distllm.api.server", server_args, env, root)
    runner.wait_for("restarted team API", lambda: runner.status("/health", auth=False) == 200)
    for label, session in (("owner", owner), ("editor", editor), ("outsider", outsider)):
        status, account = call("GET", "/account", token=session["access_token"])
        check(
            label + " session survives API restart",
            status == 200 and account["id"] == session["user"]["id"],
        )
    for label, token in (("owner", owner_token), ("editor", editor_token)):
        status, result = call("GET", path, token=token)
        check(
            label + " can read persisted complete history",
            status == 200 and result["messages"] == saved["messages"],
        )
    check(
        "uninvited team admin stays outside history after restart",
        call("GET", path, token=outsider["access_token"])[0] == 404,
    )
    check("service admin stays outside history after restart", call("GET", path)[0] == 403)
    check(
        "persisted sharing can be removed",
        call("DELETE", path + "/members/" + editor["user"]["id"], token=owner_token)[0] == 204,
    )
    check("removed editor rejected after restart", call("GET", path, token=editor_token)[0] == 404)
    check(
        "logout revokes persisted session",
        call("POST", "/account/logout", token=editor_token)[0] == 204
        and call("GET", "/account", token=editor_token)[0] == 401,
    )
    for location in (root / "data/team.sqlite3", *runner.directory.glob("*.log")):
        raw = location.read_bytes()
        check(
            "no raw invitation/session secret in " + location.name,
            not any(token.encode() in raw for token in tokens),
        )
    return {
        "passed": True,
        "scope": "Real HTTP, real model inference, socket disconnect and API-process restart on one computer",
        "checks": checks,
        "completion": answer,
        "server_restart_pid": restarted.pid,
    }
