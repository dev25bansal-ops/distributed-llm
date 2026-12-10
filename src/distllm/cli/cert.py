"""CLI commands for certificate management.

Owns the ``cert_app`` Typer group registered by :mod:`distllm.cli.main`
on the ``security cert`` sub-group (``distllm security cert ...``).
"""

import contextlib
import datetime
import json
import os
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from distllm.core.certificate_manager import CertificateManager

cert_app = typer.Typer(help="Manage TLS certificates")
from distllm.cli.http_client import make_console

console = make_console()

# Durable revocation ledger kept next to the certificates. A full RFC5280 CRL
# is out of scope here; this is the minimal marker that makes a revocation
# survive the deleted .crt/.key files instead of vanishing with them.
REVOCATIONS_FILENAME = "revocations.json"


def _revocations_path(cert_dir: str) -> Path:
    return Path(cert_dir) / REVOCATIONS_FILENAME


def _load_revocations(cert_dir: str, *, strict: bool = False) -> dict[str, dict]:
    """Read the revocation ledger; an unreadable ledger reads as empty.

    ``strict`` is for a caller that is about to rewrite the ledger: a
    missing file is an empty ledger, but an existing file that cannot be
    parsed (or has a foreign shape) raises instead of reading as empty --
    silently rewriting from an empty base discarded every earlier record.
    """
    try:
        payload = json.loads(_revocations_path(cert_dir).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, UnicodeDecodeError):
        if strict:
            raise
        return {}
    entries = payload.get("revoked") if isinstance(payload, dict) else None
    if entries is None:
        if strict and payload:
            raise ValueError("existing ledger has an unrecognised shape")
        return {}
    if not isinstance(entries, dict):
        if strict:
            raise ValueError("existing ledger has an unrecognised shape")
        return {}
    valid = {host: rec for host, rec in entries.items() if isinstance(rec, dict)}
    if strict and len(valid) != len(entries):
        raise ValueError("existing ledger contains malformed records")
    return valid


def _write_revocations(cert_dir: str, entries: dict[str, dict]) -> None:
    """Atomically persist the revocation ledger.

    The temporary file must not survive a failed replace: a leftover
    ``revocations.json.tmp`` next to a ledger that could not be written
    looked like state the command had created.
    """
    path = _revocations_path(cert_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(
            json.dumps({"revoked": entries}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()


def _cert_serial(cert_path: Path | None) -> str | None:
    """Serial number of the certificate about to be revoked, when readable."""
    if cert_path is None:
        return None
    try:
        from cryptography import x509
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        return str(cert.serial_number)
    except Exception:
        return None


def _format_expiry(value) -> str:
    """Render a certificate expiry as a date rather than a raw epoch.

    ``not_after`` is a Unix timestamp; printing 1825626058.49 told the user
    nothing about when the certificate actually expires.
    """
    try:
        return datetime.datetime.fromtimestamp(float(value)).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError, OverflowError):
        return str(value)


@cert_app.command("create")
def cert_create(
    common_name: str = typer.Argument(..., help="Domain name"),
    alt_names: list[str] = typer.Option([], "--alt-name", "-a", help="Subject alternative names"),
    cert_dir: str = typer.Option("./certs", "--dir", "-d", help="Certificate directory"),
    self_signed: bool = typer.Option(True, "--self-signed", help="Self-signed certificate"),
) -> None:
    """Create a TLS certificate."""
    mgr = CertificateManager(cert_dir=cert_dir)
    info = mgr.ensure_certificate(common_name, alt_names=alt_names or [])
    console.print(f"[green]Certificate created:[/] {common_name}")
    console.print(f"  Path: {info.cert_path}")
    console.print(f"  Key:  {info.key_path}")
    console.print(f"  Expires: {_format_expiry(info.not_after)}")
    console.print(f"  SANs: {', '.join(info.subject_alt_names)}")
    if _load_revocations(cert_dir).get(common_name):
        console.print(
            f"[yellow]Note:[/] {common_name} was revoked previously; this new "
            f"certificate is not itself revoked, but the old revocation record "
            f"is still in {REVOCATIONS_FILENAME}."
        )


@cert_app.command("info")
def cert_info(
    common_name: str = typer.Argument(..., help="Certificate common name"),
    cert_dir: str = typer.Option("./certs", "--dir", "-d", help="Certificate directory"),
) -> None:
    """Show certificate details."""
    mgr = CertificateManager(cert_dir=cert_dir)
    info = mgr.get_certificate_info(common_name)
    revoked = _load_revocations(cert_dir).get(common_name)
    if info is None:
        if revoked:
            console.print(
                f"[red]Certificate revoked:[/] {common_name} "
                f"(revoked at {revoked.get('revoked_at', 'unknown')})"
            )
        else:
            console.print(f"[red]Certificate not found:[/] {common_name}")
        raise typer.Exit(1)

    table = Table(title=f"Certificate: {common_name}")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Common Name", info.common_name)
    table.add_row("SANs", ", ".join(info.subject_alt_names))
    table.add_row("Issuer", info.issuer)
    table.add_row("Not Before", datetime.datetime.fromtimestamp(info.not_before).isoformat())
    table.add_row("Not After", datetime.datetime.fromtimestamp(info.not_after).isoformat())
    table.add_row("Fingerprint (SHA256)", info.fingerprint_sha256)
    table.add_row("Self-Signed", str(info.is_self_signed))
    table.add_row("Cert Path", info.cert_path)
    table.add_row("Key Path", info.key_path)
    console.print(table)
    if revoked:
        console.print(
            f"[yellow]Note:[/] {common_name} has a revocation record "
            f"(revoked at {revoked.get('revoked_at', 'unknown')}); this certificate "
            f"was issued after that revocation."
        )


@cert_app.command("renew")
def cert_renew(
    cert_dir: str = typer.Option("./certs", "--dir", "-d", help="Certificate directory"),
) -> None:
    """Renew all certificates nearing expiry."""
    mgr = CertificateManager(cert_dir=cert_dir)
    renewed = mgr.renew_all()
    if renewed:
        for info in renewed:
            console.print(f"[green]Renewed:[/] {info.common_name}")
    else:
        console.print("[yellow]No certificates needed renewal[/]")


@cert_app.command("revoke")
def cert_revoke(
    common_name: str = typer.Argument(..., help="Certificate common name"),
    cert_dir: str = typer.Option("./certs", "--dir", "-d", help="Certificate directory"),
) -> None:
    """Revoke a certificate and record the revocation durably.

    Revocation must leave a marker: deleting the .crt/.key alone made
    ``revoke`` on a host with no certificate print "Revoked" and exit 0
    while nothing had happened, and a real revoke left no record that the
    certificate had ever been trusted. The record is written BEFORE the
    files are deleted so a failed write can never orphan a deletion.
    """
    mgr = CertificateManager(cert_dir=cert_dir)
    cert_path = mgr.cert_path(common_name)
    key_path = mgr.key_path(common_name)
    try:
        existing_entries = _load_revocations(cert_dir, strict=True)
    except (OSError, ValueError) as e:
        console.print(
            f"[red]Revocation ledger could not be read:[/] {_revocations_path(cert_dir)}"
        )
        console.print(f"  {e}")
        console.print(
            "Refusing to revoke: rewriting the ledger from an empty base would "
            "discard the earlier revocation records it still holds."
        )
        console.print("Nothing was revoked.")
        raise typer.Exit(1)
    existing_record = existing_entries.get(common_name)
    if cert_path is None and key_path is None:
        if existing_record:
            console.print(
                f"[yellow]Already revoked:[/] {common_name} "
                f"(revoked at {existing_record.get('revoked_at', 'unknown')})"
            )
        else:
            console.print(f"[red]Certificate not found:[/] {common_name} in {cert_dir}")
            console.print("Nothing was revoked.")
        raise typer.Exit(1)

    serial = _cert_serial(cert_path)
    entries = existing_entries
    entries[common_name] = {
        "host": common_name,
        "serial": serial,
        "revoked_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    try:
        _write_revocations(cert_dir, entries)
    except OSError as e:
        console.print(f"[red]Revocation record could not be written:[/] {e}")
        console.print("Certificate files were left untouched.")
        raise typer.Exit(1)

    try:
        mgr.revoke(common_name)
    except OSError as e:
        console.print(
            f"[red]Revocation recorded, but the certificate files could not be "
            f"removed:[/] {e}"
        )
        console.print(f"  Revocation record: {_revocations_path(cert_dir)}")
        raise typer.Exit(1)

    console.print(f"[green]Revoked:[/] {common_name}")
    if serial:
        console.print(f"  Serial: {serial}")
    console.print(f"  Revocation record: {_revocations_path(cert_dir)}")
