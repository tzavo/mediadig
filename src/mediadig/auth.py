"""Daemon secret file schema, bearer auth, HMAC liveness proof, and Host/Origin guards."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mediadig import platform_sec

PROTOCOL_VERSION = 1
SECRET_SCHEMA_VERSION = 1

_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,256}$")
_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{16,128}$")
_VALID_MODES = frozenset({"standalone", "gui-managed"})
_FORBIDDEN_ORIGIN_HEADERS = frozenset({
    "origin",
    "sec-fetch-site",
    "sec-fetch-mode",
    "sec-fetch-dest",
})

SECURITY_RESPONSE_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": "default-src 'none'",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class AuthError(ValueError):
    """Base error for daemon authentication and secret-file validation."""


class SecretFileError(AuthError):
    """Secret file is missing, unreadable, insecure, or malformed."""


@dataclass(frozen=True)
class DaemonSecret:
    schema_version: int
    protocol_version: int
    host: str
    port: int
    token: str
    pid: int
    instance_id: str
    data_dir: str
    data_dir_id: str
    started_at: str
    started_mono_ns: int
    mode: str

    @classmethod
    def create(
        cls,
        *,
        port: int,
        data_dir: Path | str,
        data_dir_id: str,
        mode: str = "standalone",
        pid: int | None = None,
    ) -> DaemonSecret:
        """Create a fresh daemon secret with a 256-bit CSPRNG token and UUIDv4 instance ID."""
        secret = cls(
            schema_version=SECRET_SCHEMA_VERSION,
            protocol_version=PROTOCOL_VERSION,
            host="127.0.0.1",
            port=port,
            token=secrets.token_urlsafe(32),
            pid=os.getpid() if pid is None else pid,
            instance_id=uuid.uuid4().hex,
            data_dir=str(data_dir),
            data_dir_id=data_dir_id,
            started_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            started_mono_ns=time.monotonic_ns(),
            mode=mode,
        )
        _validate_secret(secret)
        return secret


def _is_strict_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _validate_secret(secret: DaemonSecret) -> None:
    if not _is_strict_int(secret.schema_version) or secret.schema_version != SECRET_SCHEMA_VERSION:
        raise SecretFileError(f"unsupported secret schema_version: {secret.schema_version!r}")
    if not _is_strict_int(secret.protocol_version) or secret.protocol_version < 1:
        raise SecretFileError(f"invalid protocol_version: {secret.protocol_version!r}")
    if secret.host != "127.0.0.1":
        raise SecretFileError(f"secret host must be 127.0.0.1, got {secret.host!r}")
    if not _is_strict_int(secret.port) or not (1 <= secret.port <= 65535):
        raise SecretFileError(f"invalid port: {secret.port!r}")
    if not isinstance(secret.token, str) or not _TOKEN_RE.fullmatch(secret.token):
        raise SecretFileError("invalid bearer token format")
    if not _is_strict_int(secret.pid) or secret.pid <= 0:
        raise SecretFileError(f"invalid pid: {secret.pid!r}")
    if not isinstance(secret.instance_id, str) or not secret.instance_id.strip():
        raise SecretFileError("missing instance_id")
    if not isinstance(secret.data_dir, str) or not secret.data_dir:
        raise SecretFileError("missing data_dir")
    if not isinstance(secret.data_dir_id, str) or not secret.data_dir_id:
        raise SecretFileError("missing data_dir_id")
    if not isinstance(secret.started_at, str) or not secret.started_at:
        raise SecretFileError("missing started_at")
    if not _is_strict_int(secret.started_mono_ns) or secret.started_mono_ns < 0:
        raise SecretFileError(f"invalid started_mono_ns: {secret.started_mono_ns!r}")
    if secret.mode not in _VALID_MODES:
        raise SecretFileError(f"invalid daemon mode: {secret.mode!r}")


def write_daemon_secret(path: Path, secret: DaemonSecret) -> None:
    """Validate and atomically publish a pretty-printed daemon secret file."""
    _validate_secret(secret)
    platform_sec.ensure_private_dir(path.parent)
    payload = (json.dumps(asdict(secret), indent=2, ensure_ascii=True) + "\n").encode("ascii")
    platform_sec.atomic_write_secret(path, payload)


def read_daemon_secret(path: Path) -> DaemonSecret:
    """Read and verify the secret file via platform_sec, validating schema and loopback host."""
    try:
        raw = platform_sec.read_verified_secret(path, max_bytes=16384)
    except (OSError, ValueError) as exc:
        raise SecretFileError(f"failed to read secret file {path}: {exc}") from exc
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SecretFileError(f"corrupt secret file {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise SecretFileError("secret file root must be a JSON object")

    required = (
        "schema_version",
        "protocol_version",
        "host",
        "port",
        "token",
        "pid",
        "instance_id",
        "data_dir",
        "data_dir_id",
        "started_at",
        "started_mono_ns",
        "mode",
    )
    missing = [k for k in required if k not in data]
    if missing:
        raise SecretFileError(f"secret file missing fields: {', '.join(missing)}")

    secret = DaemonSecret(
        schema_version=data["schema_version"],
        protocol_version=data["protocol_version"],
        host=data["host"],
        port=data["port"],
        token=data["token"],
        pid=data["pid"],
        instance_id=data["instance_id"],
        data_dir=data["data_dir"],
        data_dir_id=data["data_dir_id"],
        started_at=data["started_at"],
        started_mono_ns=data["started_mono_ns"],
        mode=data["mode"],
    )
    _validate_secret(secret)
    return secret


def remove_daemon_secret(path: Path, expected_instance_id: str) -> bool:
    """Unlink the secret file only if it still belongs to expected_instance_id."""
    if not expected_instance_id:
        return False
    try:
        current = read_daemon_secret(path)
    except SecretFileError:
        return False
    if not hmac.compare_digest(current.instance_id, expected_instance_id):
        return False
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return True


def compute_health_proof(token: str, nonce: str, instance_id: str, pid: int, port: int) -> str:
    """Compute HMAC-SHA256 liveness proof binding token, client nonce, and daemon identity."""
    if not isinstance(nonce, str) or not _NONCE_RE.fullmatch(nonce):
        raise ValueError("nonce must be 16 to 128 ASCII URL-safe characters")
    if not isinstance(token, str) or not token:
        raise ValueError("token must be non-empty")
    msg = f"{nonce}:{instance_id}:{pid}:{port}".encode("ascii")
    return hmac.new(token.encode("ascii"), msg, hashlib.sha256).hexdigest()


def verify_health_proof(
    token: str,
    nonce: str,
    instance_id: str,
    pid: int,
    port: int,
    proof: str,
) -> bool:
    """Constant-time verification of the daemon's /v1/health HMAC proof."""
    if not isinstance(proof, str) or not proof:
        return False
    try:
        expected = compute_health_proof(token, nonce, instance_id, pid, port)
        return hmac.compare_digest(proof.encode("ascii"), expected.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        return False


def verify_bearer(auth_header: str | None, expected_token: str) -> bool:
    """Constant-time verification of strict 'Authorization: Bearer <token>' headers."""
    if not isinstance(auth_header, str) or not auth_header.startswith("Bearer "):
        return False
    presented = auth_header[7:]
    if not presented or not expected_token:
        return False
    try:
        return hmac.compare_digest(presented.encode("ascii"), expected_token.encode("ascii"))
    except UnicodeEncodeError:
        return False


def validate_host_header(host_header: str | None, bound_port: int) -> bool:
    """Accept only the exact loopback host:port string to block DNS rebinding."""
    if not isinstance(host_header, str):
        return False
    return host_header == f"127.0.0.1:{bound_port}"


def validate_origin_headers(headers: Mapping[str, str] | Any) -> bool:
    """Reject requests carrying browser Origin or Sec-Fetch-* headers to block CSRF."""
    if headers is None:
        return True
    items = headers.items() if hasattr(headers, "items") else ()
    for key, _val in items:
        if isinstance(key, str) and key.lower() in _FORBIDDEN_ORIGIN_HEADERS:
            return False
    return True
