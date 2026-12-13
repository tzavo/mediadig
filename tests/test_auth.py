"""Tests for daemon secret-file I/O, bearer auth, HMAC liveness proofs, and Host/Origin guards."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pytest

from mediadig import auth


def test_secret_write_read_and_instance_guarded_removal(tmp_path: Path) -> None:
    secret_path = tmp_path / "run" / "daemon.json"
    sec = auth.DaemonSecret.create(
        port=43210,
        data_dir=tmp_path / "data",
        data_dir_id="abcdef123456",
        mode="standalone",
    )
    auth.write_daemon_secret(secret_path, sec)

    raw_text = secret_path.read_text(encoding="ascii")
    # Pretty-printed one key per line so POSIX sed in Noctalia shared.luau parses cleanly
    assert f'  "port": {sec.port},' in raw_text
    assert f'  "token": "{sec.token}",' in raw_text
    if sys.platform != "win32":
        mode = stat.S_IMODE(os.lstat(secret_path).st_mode)
        assert mode == 0o600
        dir_mode = stat.S_IMODE(os.lstat(secret_path.parent).st_mode)
        assert (dir_mode & 0o077) == 0

    loaded = auth.read_daemon_secret(secret_path)
    assert loaded == sec

    # Wrong instance_id must NOT remove another daemon's secret
    assert auth.remove_daemon_secret(secret_path, "different-instance-id") is False
    assert secret_path.exists()

    # Matching instance_id removes cleanly
    assert auth.remove_daemon_secret(secret_path, sec.instance_id) is True
    assert not secret_path.exists()
    assert auth.remove_daemon_secret(secret_path, sec.instance_id) is False


def test_read_secret_rejects_bad_host_bool_port_and_symlink(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir(mode=0o700)
    sec = auth.DaemonSecret.create(port=12345, data_dir=tmp_path, data_dir_id="0123456789ab")

    # Non-loopback host rejected on write
    bad_host = auth.DaemonSecret(**{**sec.__dict__, "host": "0.0.0.0"})
    with pytest.raises(auth.SecretFileError):
        auth.write_daemon_secret(run_dir / "bad.json", bad_host)

    # Boolean port in JSON rejected on read
    bad_file = run_dir / "bool_port.json"
    payload = {**sec.__dict__, "port": True}
    fd = os.open(bad_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(json.dumps(payload).encode("ascii"))
    with pytest.raises(auth.SecretFileError):
        auth.read_daemon_secret(bad_file)

    # Symlink secret file rejected on POSIX
    if sys.platform != "win32":
        real_secret = run_dir / "real.json"
        auth.write_daemon_secret(real_secret, sec)
        link = run_dir / "link.json"
        link.symlink_to(real_secret)
        with pytest.raises(auth.SecretFileError):
            auth.read_daemon_secret(link)


def test_health_proof_hmac_and_bearer_verification() -> None:
    sec = auth.DaemonSecret.create(port=55555, data_dir="/tmp/d", data_dir_id="a1b2c3d4e5f6")
    nonce = "0123456789abcdef0123456789abcdef"
    proof = auth.compute_health_proof(sec.token, nonce, sec.instance_id, sec.pid, sec.port)

    assert auth.verify_health_proof(sec.token, nonce, sec.instance_id, sec.pid, sec.port, proof) is True
    assert auth.verify_health_proof(sec.token, nonce, sec.instance_id, sec.pid, sec.port + 1, proof) is False
    assert auth.verify_health_proof(sec.token, nonce, "other-id", sec.pid, sec.port, proof) is False
    assert auth.verify_health_proof("wrong-token" * 4, nonce, sec.instance_id, sec.pid, sec.port, proof) is False
    assert auth.verify_health_proof(sec.token, "short", sec.instance_id, sec.pid, sec.port, proof) is False

    with pytest.raises(ValueError):
        auth.compute_health_proof(sec.token, "bad nonce!", sec.instance_id, sec.pid, sec.port)

    assert auth.verify_bearer(f"Bearer {sec.token}", sec.token) is True
    assert auth.verify_bearer(None, sec.token) is False
    assert auth.verify_bearer("", sec.token) is False
    assert auth.verify_bearer(f"bearer {sec.token}", sec.token) is False
    assert auth.verify_bearer(f"Bearer  {sec.token}", sec.token) is False
    assert auth.verify_bearer(f"Bearer {sec.token} ", sec.token) is False
    assert auth.verify_bearer("Bearer café", sec.token) is False


def test_host_and_origin_guards() -> None:
    assert auth.validate_host_header("127.0.0.1:49152", 49152) is True
    assert auth.validate_host_header("127.0.0.1:49153", 49152) is False
    assert auth.validate_host_header("localhost:49152", 49152) is False
    assert auth.validate_host_header("evil.example:49152", 49152) is False
    assert auth.validate_host_header("127.0.0.1:49152 ", 49152) is False
    assert auth.validate_host_header(None, 49152) is False

    assert auth.validate_origin_headers({"Host": "127.0.0.1:49152", "Authorization": "Bearer abc"}) is True
    assert auth.validate_origin_headers({"Origin": "http://evil.example"}) is False
    assert auth.validate_origin_headers({"origin": "null"}) is False
    assert auth.validate_origin_headers({"ORIGIN": ""}) is False
    assert auth.validate_origin_headers({"Sec-Fetch-Site": "cross-site"}) is False
    assert auth.validate_origin_headers({"sec-fetch-mode": "cors"}) is False
    assert auth.validate_origin_headers({"Sec-Fetch-Dest": "empty"}) is False
