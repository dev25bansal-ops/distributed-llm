"""SEC-1: QUIC peer verification must be on by default.

``QuicTransport`` used to fall back to ``ssl.CERT_NONE`` (MITM-able) for
outgoing connections whenever no CA bundle was configured.  Peer
verification is now the default:

* no CA and no explicit opt-out  -> ``ValueError`` at construction;
* ``allow_insecure=True`` (or ``DISTLLM_QUIC_ALLOW_INSECURE=1``) ->
  ``CERT_NONE`` (backward-compatible escape hatch, logged at ERROR on every
  client config build);
* ``ca_file`` / ``DISTLLM_QUIC_CA`` set -> ``CERT_REQUIRED`` (unchanged).

Requires aioquic (the real transport); skips when it is absent, following
``test_quic_verify.py``.
"""

from __future__ import annotations

import datetime
import ssl

import pytest

aioquic = pytest.importorskip("aioquic")

from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import rsa  # noqa: E402
from cryptography.x509.oid import NameOID  # noqa: E402

from distllm.dist.p2p.quic_transport import QuicTransport  # noqa: E402


@pytest.fixture
def ca_file(tmp_path):
    """A minimal self-signed CA PEM used as the trust anchor."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "distllm-test-ca")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(
            x509.BasicConstraints(ca=True, path_length=None), critical=True
        )
        .sign(key, hashes.SHA256())
    )
    path = tmp_path / "ca.pem"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(path)


@pytest.fixture(autouse=True)
def _clean_quic_env(monkeypatch):
    """Isolate tests from ambient QUIC TLS env vars."""
    for var in (
        "DISTLLM_QUIC_CA",
        "DISTLLM_QUIC_CERT",
        "DISTLLM_QUIC_KEY",
        "DISTLLM_QUIC_ALLOW_INSECURE",
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def error_logs():
    """Capture loguru ERROR records (pytest caplog cannot see loguru)."""
    from loguru import logger as loguru_logger

    records: list[dict] = []

    def _sink(message) -> None:
        records.append(message.record)

    handler_id = loguru_logger.add(_sink, level="ERROR")
    yield records
    loguru_logger.remove(handler_id)


class TestQuicInsecureDefault:
    def test_no_ca_without_opt_in_raises(self):
        with pytest.raises(ValueError) as exc_info:
            QuicTransport()
        msg = str(exc_info.value)
        assert "DISTLLM_QUIC_CA" in msg
        assert "allow_insecure=True" in msg

    def test_allow_insecure_true_permits_and_sets_cert_none(self, error_logs):
        transport = QuicTransport(allow_insecure=True)
        config = transport._build_config(is_client=True)
        assert config.verify_mode == ssl.CERT_NONE

    def test_allow_insecure_logs_error_on_every_client_config_build(self, error_logs):
        transport = QuicTransport(allow_insecure=True)
        assert not any(
            r["level"].name >= "ERROR" for r in error_logs
        ), "no ERROR expected at construction in explicit insecure mode"
        transport._build_config(is_client=True)
        assert any("CERT_NONE" in r["message"] for r in error_logs)
        n_before = len(error_logs)
        transport._build_config(is_client=True)
        assert len(error_logs) > n_before

    def test_ca_configured_verifies_without_opt_in(self, ca_file):
        transport = QuicTransport(ca_file=ca_file)
        assert transport._build_config(is_client=True).verify_mode == ssl.CERT_REQUIRED

    def test_env_allow_insecure_permits_construction(self, monkeypatch):
        monkeypatch.setenv("DISTLLM_QUIC_ALLOW_INSECURE", "1")
        transport = QuicTransport()
        assert transport._build_config(is_client=True).verify_mode == ssl.CERT_NONE

    def test_env_ca_configured_verifies_without_opt_in(self, ca_file, monkeypatch):
        monkeypatch.setenv("DISTLLM_QUIC_CA", ca_file)
        transport = QuicTransport()
        assert transport._build_config(is_client=True).verify_mode == ssl.CERT_REQUIRED

    def test_server_config_unchanged(self, ca_file):
        # Server side never verifies clients at the TLS layer and must keep
        # working both with a CA and with the insecure opt-out.
        transport = QuicTransport(ca_file=ca_file)
        assert transport._build_config(is_client=False).verify_mode == ssl.CERT_NONE
        insecure = QuicTransport(allow_insecure=True)
        assert insecure._build_config(is_client=False).verify_mode == ssl.CERT_NONE
