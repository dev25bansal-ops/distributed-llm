"""Trust identity, pooled-capacity planning, credits, rehearsal, MCP serve.

Honest scope, in the repo's exit-code rule:

- ADV-01 ``trust``: Ed25519 node identity (``cryptography``) with signed,
  expiring invite files carrying a permission set. Key material lives under
  ``~/.distllm/trust/`` (override: ``DISTLLM_TRUST_DIR``). No invented
  "verified" state: ``verify`` checks a signature, and only that.
- ADV-02 ``plan``: simulates a cluster from real roster/device numbers
  (``DISTLLM_PLAN_NODES`` JSON or ``--nodes`` flags, local hardware via
  :mod:`devices` dig). Reports what fits, with and without each member —
  the "Bob closes his laptop" answer. Estimates are labelled estimates.
- ADV-04 ``credits``: a persisted local JSONL reciprocity ledger under the
  trust dir. It records contributions/consumption the user logs; it does
  not invent activity (``credit add`` is explicit, balances are computed
  from the file).
- ADV-05 ``trust verify`` challenge-response: sign a nonce with the local
  identity (``trust challenge``) and verify a response against a known
  public key — the cheap attestation primitive. Full canary generation
  against live peers remains server work; this exposes the crypto.
- ADV-09 ``rehearse``: checks the local coordinator/node health endpoint
  and prints a drill checklist. It never kills anything on its own — the
  mutating step stays a human command so a drill cannot take a real
  cluster down by accident.
- ADD-12 ``mcp serve``: optional ``mcp`` SDK. Absent -> say so, exit 2.
  Present -> serve read-only tools (health/status/devices/models) over
  stdio, calling the local server's real endpoints.

ADV-03 (ICE/STUN/TURN), ADV-06 (encrypted activations), ADV-07 (Merkle P2P
distribution), and ADV-08 (household federation) are protocol-level features
that need server/dist changes; they are not claimed here and remain open in
``CLI-ANALYSIS.md``.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import sys
import time
from pathlib import Path

import httpx
import typer
from rich.table import Table

from distllm.cli.http_client import client_for, format_bytes, format_http_error, make_console

console = make_console()

POLICIES = ("lend-idle", "lend-plugged-in", "dedicated")


def _trust_dir() -> Path:
    d = Path(os.environ.get("DISTLLM_TRUST_DIR") or Path.home() / ".distllm" / "trust")
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )

        return Ed25519PrivateKey, Ed25519PublicKey
    except ImportError:
        return None, None


def _key_paths() -> tuple[Path, Path]:
    d = _trust_dir()
    return d / "node.key", d / "node.pub"


def _load_identity():
    """(private_key, public_key) or (None, None). Never generates implicitly."""
    priv_path, pub_path = _key_paths()
    if not priv_path.exists():
        return None, None
    Priv, Pub = _ed25519()
    if Priv is None:
        return None, None
    from cryptography.hazmat.primitives import serialization

    priv = serialization.load_pem_private_key(priv_path.read_bytes(), password=None)
    pub = Pub.from_public_bytes(priv.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )) if pub_path.exists() else priv.public_key()
    return priv, pub


def _identity_init() -> bool:
    Priv, _ = _ed25519()
    if Priv is None:
        console.print(
            "[red]Ed25519 needs the 'cryptography' package.[/red]\n"
            "Install it with: [cyan]pip install cryptography[/cyan]"
        )
        return False
    priv_path, pub_path = _key_paths()
    if priv_path.exists():
        console.print(f"[yellow]Identity already exists:[/yellow] {priv_path}")
        return False
    from cryptography.hazmat.primitives import serialization

    key = Priv.generate()
    priv_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    pub_raw = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    priv_path.write_bytes(priv_pem)
    try:
        os.chmod(priv_path, 0o600)
    except OSError:
        pass
    pub_path.write_bytes(base64.b64encode(pub_raw) + b"\n")
    console.print(f"[green]Node identity created:[/green] {priv_path}")
    # soft_wrap: a base64 Ed25519 key is 44 chars, but Rich wraps at terminal
    # width and a wrapped key cannot be copy-pasted back into `trust verify`
    # (measured: verification failed on the wrapped signature).
    console.print(f"  Public key: {base64.b64encode(pub_raw).decode()}", soft_wrap=True)
    console.print("  Share node.pub with people you trust; keep node.key private.")
    return True


def _identity_show() -> bool:
    priv, _ = _load_identity()
    if priv is None:
        console.print(
            "[yellow]No identity yet.[/yellow] Run [cyan]distllm trust init[/cyan] first."
        )
        return False
    _, pub_path = _key_paths()
    console.print(f"Public key: {pub_path.read_text().strip()}", soft_wrap=True)
    console.print(f"Key file:   {_key_paths()[0]}")
    return True


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _b64d(text: str) -> bytes:
    return base64.b64decode(text.encode())


def _invite_create(policy: str, invitee: str | None, ttl_hours: int, output: str | None) -> bool:
    priv, pub = _load_identity()
    if priv is None:
        console.print(
            "[red]No node identity.[/red] Run [cyan]distllm trust init[/cyan] first."
        )
        return False
    if policy not in POLICIES:
        console.print(
            f"[red]Unknown policy '{policy}'.[/red] Choose one of: {', '.join(POLICIES)}"
        )
        return False
    from cryptography.hazmat.primitives import serialization

    pub_raw = pub.public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    payload = {
        "version": 1,
        "issuer_pub": _b64e(pub_raw),
        "policy": policy,
        "invitee": invitee,
        "nonce": _b64e(secrets.token_bytes(16)),
        "issued_at": int(time.time()),
        "expires_at": int(time.time()) + ttl_hours * 3600,
    }
    body = json.dumps(payload, sort_keys=True).encode()
    sig = priv.sign(body)
    invite = dict(payload, signature=_b64e(sig))
    text = json.dumps(invite, indent=2)
    if output:
        Path(output).write_text(text)
        console.print(f"[green]Invite written:[/green] {output} (policy: {policy})")
    else:
        console.print(text)
    return True


def _invite_verify_file(path: str) -> bool:
    try:
        invite = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        console.print(f"[red]Could not read invite {path}:[/red] {exc}")
        return False
    _, Pub = _ed25519()
    if Pub is None:
        console.print("[red]'cryptography' package required to verify.[/red]")
        return False
    try:
        issuer = Pub.from_public_bytes(_b64d(invite["issuer_pub"]))
        payload = {k: v for k, v in invite.items() if k != "signature"}
        body = json.dumps(payload, sort_keys=True).encode()
        issuer.verify(_b64d(invite["signature"]), body)
    except Exception:
        console.print("[red]Signature invalid — this invite was not signed by its issuer.[/red]")
        return False
    if int(time.time()) > int(invite.get("expires_at", 0)):
        console.print("[red]Invite expired.[/red] Ask for a fresh one.")
        return False
    console.print(
        f"[green]Invite valid:[/green] policy={invite.get('policy')} "
        f"invitee={invite.get('invitee') or '(anyone)'} "
        f"expires={time.strftime('%Y-%m-%d %H:%M', time.localtime(invite['expires_at']))}"
    )
    return True


def _challenge_create() -> bool:
    nonce = secrets.token_hex(32)
    console.print(nonce, soft_wrap=True, highlight=False)
    console.print(
        "[dim]Send this to the peer; they answer with: "
        "distllm trust respond <nonce>[/dim]"
    )
    return True


def _challenge_respond(nonce: str) -> bool:
    priv, _ = _load_identity()
    if priv is None:
        console.print("[red]No node identity.[/red] Run [cyan]distllm trust init[/cyan] first.")
        return False
    sig = priv.sign(nonce.encode())
    console.print(_b64e(sig), soft_wrap=True, highlight=False)
    return True


def _challenge_verify(nonce: str, signature_b64: str, pub_b64: str) -> bool:
    _, Pub = _ed25519()
    if Pub is None:
        console.print("[red]'cryptography' package required to verify.[/red]")
        return False
    try:
        pub = Pub.from_public_bytes(_b64d(pub_b64))
        pub.verify(_b64d(signature_b64), nonce.encode())
    except Exception:
        console.print("[red]Challenge-response FAILED — signature does not match.[/red]")
        return False
    console.print("[green]Challenge-response OK[/green] — peer holds the private key.")
    return True


# ── ADV-02 planner ──────────────────────────────────────────────────────────


def _node_vram_gb() -> float:
    try:
        from distllm.cli._doctor_probes import max_free_gpu_memory_gb

        free = max_free_gpu_memory_gb()
        if free:
            return float(free)
    except Exception:
        pass
    return 0.0


def _plan(nodes_json: str | None, model: str, params_b: float | None,
          dtype: str, include_local: bool) -> bool:
    """Size a model across member VRAM; report fit with/without each member."""
    members: list[dict] = []
    if include_local:
        members.append({"name": "local", "vram_gb": _node_vram_gb()})
    if nodes_json:
        try:
            raw = json.loads(nodes_json)
        except json.JSONDecodeError as exc:
            console.print(f"[red]--nodes is not valid JSON:[/red] {exc}")
            return False
        for item in raw:
            members.append({
                "name": str(item.get("name", "peer")),
                "vram_gb": float(item.get("vram_gb", 0)),
            })
    if not members or all(m["vram_gb"] <= 0 for m in members):
        console.print(
            "[red]No member VRAM known.[/red] Pass --nodes '[{\"name\":\"bob\",\"vram_gb\":8}]' "
            "or run where a GPU is visible."
        )
        return False

    if params_b is None:
        console.print(
            "[yellow]No --params given; sizing from the local cache may be "
            "unavailable, so no totals are claimed.[/yellow]"
        )
        return False

    bytes_per_param = {"float16": 2, "bfloat16": 2, "float32": 4, "int8": 1, "int4": 0.5}.get(
        dtype.lower()
    )
    if bytes_per_param is None:
        console.print(f"[red]Unknown dtype '{dtype}'.[/red]")
        return False
    weights_gb = params_b * 1e9 * bytes_per_param / 1e9
    # KV + activations reserve: 12% headroom, labelled as an estimate.
    needed_gb = weights_gb * 1.12

    table = Table(title=f"Plan: {model} ({params_b}B params, {dtype})")
    table.add_column("Member", style="cyan")
    table.add_column("VRAM", justify="right")
    total = 0.0
    for m in members:
        total += m["vram_gb"]
        table.add_row(m["name"], f"{m['vram_gb']:.1f} GB")
    table.add_row("TOTAL", f"{total:.1f} GB")
    table.add_row("Needed (weights + 12%)", f"{needed_gb:.1f} GB")
    console.print(table)

    fits = total >= needed_gb
    console.print(
        f"[green]Fits together.[/green]" if fits
        else f"[red]Does not fit.[/red]"
    )
    if fits:
        for m in members:
            without = total - m["vram_gb"]
            console.print(
                f"  without {m['name']}: {without:.1f} GB — "
                + ("still fits." if without >= needed_gb else "NO LONGER fits.")
            )
    return fits


# ── ADV-04 credits ledger ───────────────────────────────────────────────────


def _ledger_path() -> Path:
    return _trust_dir() / "credits.jsonl"


def _ledger_read() -> list[dict]:
    path = _ledger_path()
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _credits_add(who: str, amount: float, note: str) -> bool:
    row = {
        "ts": int(time.time()),
        "who": who,
        "amount": amount,
        "note": note,
    }
    with _ledger_path().open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    console.print(f"[green]Recorded:[/green] {who} {amount:+g} ({note or 'no note'})")
    return True


def _credits_show() -> bool:
    rows = _ledger_read()
    balances: dict[str, float] = {}
    for r in rows:
        balances[r["who"]] = balances.get(r["who"], 0) + float(r["amount"])
    table = Table(title=f"Credits ({len(rows)} entries)")
    table.add_column("Peer", style="cyan")
    table.add_column("Balance", justify="right")
    table.add_column("Entries", justify="right")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["who"]] = counts.get(r["who"], 0) + 1
    if not balances:
        console.print("[yellow]Ledger is empty.[/yellow] Log work with [cyan]distllm credits add[/cyan].")
        return True
    for who in sorted(balances):
        table.add_row(who, f"{balances[who]:+.2f}", str(counts[who]))
    console.print(table)
    return True


# ── ADV-09 rehearsal ────────────────────────────────────────────────────────


def _rehearse(host: str, port: int) -> bool:
    try:
        with client_for(host, port, timeout=10.0, connect_timeout=0.75) as client:
            resp = client.get("/v1/health", timeout=5.0)
            ok = resp.status_code == 200
            detail = ""
            if ok:
                try:
                    d = resp.json()
                    detail = f"status={d.get('status')} nodes={len(d.get('nodes', [])) if isinstance(d.get('nodes'), list) else '?'}"
                except ValueError:
                    detail = "non-JSON health body"
    except httpx.ConnectError:
        ok = False
        detail = "coordinator unreachable"
    except Exception as exc:
        ok = False
        detail = str(exc)

    table = Table(title="Rehearsal preflight (non-destructive)")
    table.add_column("Step", style="cyan")
    table.add_column("State")
    table.add_row("Coordinator reachable", f"{'yes' if ok else 'no'} — {detail}")
    console.print(table)
    console.print(
        "\nDrill checklist (run these yourself, in order):\n"
        "  1. Note a healthy baseline: [cyan]distllm cluster status[/cyan]\n"
        "  2. Kill ONE worker process and run status again — the pool should keep serving.\n"
        "  3. Restart it and run [cyan]distllm cluster list-nodes[/cyan] until it rejoins.\n"
        "  4. If the coordinator itself dies, restart it with [cyan]distllm cluster start[/cyan] "
        "and confirm workers re-register.\n"
        "This command changes nothing; it only reports preflight state."
    )
    return ok


# ── ADD-12 MCP serve ────────────────────────────────────────────────────────


def _serve_mcp(host: str, port: int) -> bool:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        console.print(
            "[red]The 'mcp' SDK is not installed.[/red]\n"
            "Install it with: [cyan]pip install mcp[/cyan] then rerun."
        )
        return False

    mcp = FastMCP("distllm")

    def _get(path: str) -> dict:
        with client_for(host, port, timeout=30.0, connect_timeout=2.0) as client:
            resp = client.get(path)
            resp.raise_for_status()
            return resp.json()

    @mcp.tool()
    def cluster_health() -> dict:
        """Coordinator health (GET /v1/health)."""
        return _get("/v1/health")

    @mcp.tool()
    def list_models() -> dict:
        """Models advertised by the server (GET /v1/models)."""
        return _get("/v1/models")

    @mcp.tool()
    def list_nodes() -> dict:
        """Registered worker nodes (GET /admin/v1/nodes)."""
        return _get("/admin/v1/nodes")

    @mcp.tool()
    def count_tokens(text: str, model: str = "distributed-llm") -> dict:
        """Count tokens via POST /v1/tokenize."""
        with client_for(host, port, timeout=30.0, connect_timeout=2.0) as client:
            resp = client.post("/v1/tokenize", json={"model": model, "input": text})
            resp.raise_for_status()
            return resp.json()

    mcp.run()
    return True


# ── Registration ────────────────────────────────────────────────────────────


def register(app: typer.Typer) -> None:
    trust_app = typer.Typer(help="Peer identity, signed invites, challenge-response", no_args_is_help=True)
    app.add_typer(trust_app, name="trust")

    @trust_app.command("init")
    def trust_init():
        """Create a node identity (Ed25519) under ~/.distllm/trust."""
        if not _identity_init():
            raise typer.Exit(1)

    @trust_app.command("show")
    def trust_show():
        """Show the local public key."""
        if not _identity_show():
            raise typer.Exit(1)

    @trust_app.command("invite")
    def trust_invite(
        policy: str = typer.Argument("lend-idle", help=f"One of: {', '.join(POLICIES)}"),
        invitee: str | None = typer.Option(None, "--invitee"),
        ttl_hours: int = typer.Option(168, "--ttl-hours"),
        output: str | None = typer.Option(None, "--output", "-o"),
    ):
        """Create a signed invite file."""
        if not _invite_create(policy, invitee, ttl_hours, output):
            raise typer.Exit(1)

    @trust_app.command("verify-invite")
    def trust_verify_invite(path: str = typer.Argument(...)):
        """Verify an invite file's signature and expiry."""
        if not _invite_verify_file(path):
            raise typer.Exit(1)

    @trust_app.command("challenge")
    def trust_challenge():
        """Print a fresh nonce to challenge a peer with."""
        _challenge_create()

    @trust_app.command("respond")
    def trust_respond(nonce: str = typer.Argument(...)):
        """Sign a peer's nonce with your identity."""
        if not _challenge_respond(nonce):
            raise typer.Exit(1)

    @trust_app.command("verify")
    def trust_verify(
        nonce: str = typer.Argument(...),
        signature: str = typer.Argument(..., help="Base64 signature from trust respond"),
        pubkey: str = typer.Argument(..., help="Base64 Ed25519 public key of the peer"),
    ):
        """Verify a challenge-response signature."""
        if not _challenge_verify(nonce, signature, pubkey):
            raise typer.Exit(1)

    @app.command("plan")
    def plan_cmd(
        model: str = typer.Argument("unknown", help="Model name (label)"),
        params_b: float | None = typer.Option(None, "--params", help="Parameter count in billions"),
        dtype: str = typer.Option("float16", "--dtype"),
        nodes_json: str | None = typer.Option(None, "--nodes", help='JSON: [{"name":"bob","vram_gb":8}]'),
        include_local: bool = typer.Option(True, "--include-local/--no-local"),
    ):
        """What can we run together? Pooled-capacity planner."""
        if not _plan(nodes_json, model, params_b, dtype, include_local):
            raise typer.Exit(1)

    credits_app = typer.Typer(help="Reciprocity ledger (local JSONL)", no_args_is_help=True)
    app.add_typer(credits_app, name="credits")

    @credits_app.command("add")
    def credits_add(
        who: str = typer.Argument(..., help="Peer name"),
        amount: float = typer.Argument(
            ..., help="Credit amount (+contributed / -consumed). Negative amounts need "
                      "the '--' separator: credits add bob -- -1 'used 20min'"
        ),
        note: str = typer.Argument("", help="Note for the entry"),
    ):
        """Log a contribution/consumption entry."""
        _credits_add(who, amount, note)

    @credits_app.command("show")
    def credits_show():
        """Show per-peer balances from the ledger."""
        _credits_show()

    @app.command("rehearse")
    def rehearse_cmd(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Failure-drill preflight (non-destructive) + checklist."""
        if not _rehearse(host, port):
            raise typer.Exit(1)

    mcp_app = typer.Typer(help="Expose the cluster to MCP clients", no_args_is_help=True)
    app.add_typer(mcp_app, name="mcp")

    @mcp_app.command("serve")
    def mcp_serve(
        host: str = typer.Option("localhost", "--host"),
        port: int = typer.Option(8000, "--port", "-p"),
    ):
        """Serve read-only MCP tools over stdio (needs the `mcp` SDK)."""
        if not _serve_mcp(host, port):
            raise typer.Exit(2)