"""SQLite v3 schema, connections, root/sample-rate rebalancing, and status queries."""

from __future__ import annotations

import os
import sqlite3
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from mediadig import config, sampling

SCHEMA_VERSION = 3

READ_CACHE_KIB = 32000
READ_MMAP_BYTES = 268_435_456  # 256 MiB on POSIX; 0 on Windows

_DROP_STATEMENTS: tuple[str, ...] = (
    "DROP TABLE IF EXISTS segments",
    "DROP TABLE IF EXISTS files",
    "DROP TABLE IF EXISTS sample_rate_rules",
    "DROP TABLE IF EXISTS roots",
    "DROP TABLE IF EXISTS meta",
)

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS meta(
      key TEXT PRIMARY KEY,
      value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS roots(
      id INTEGER PRIMARY KEY,
      path TEXT UNIQUE NOT NULL,
      enabled INTEGER NOT NULL DEFAULT 1 CHECK(enabled IN (0, 1)),
      created_at INTEGER NOT NULL,
      last_scan_at INTEGER,
      last_indexed_at INTEGER,
      last_discovered INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sample_rate_rules(
      id INTEGER PRIMARY KEY,
      root_id INTEGER REFERENCES roots(id) ON DELETE CASCADE,
      ext TEXT,
      step_ms INTEGER NOT NULL CHECK(step_ms >= 250 AND step_ms <= 60000),
      updated_at INTEGER NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS sample_rate_rules_scope
      ON sample_rate_rules(COALESCE(root_id, -1), COALESCE(ext, ''))
    """,
    """
    CREATE TABLE IF NOT EXISTS files(
      id INTEGER PRIMARY KEY,
      path TEXT UNIQUE NOT NULL,
      root_id INTEGER REFERENCES roots(id) ON DELETE SET NULL,
      kind TEXT NOT NULL,
      ext TEXT NOT NULL DEFAULT '',
      size INTEGER NOT NULL,
      mtime_ns INTEGER NOT NULL,
      dev INTEGER NOT NULL,
      ino INTEGER NOT NULL,
      status TEXT NOT NULL CHECK(status IN ('ok', 'pending', 'deferred', 'error', 'skipped')),
      error TEXT,
      thumb TEXT,
      sample_step_ms INTEGER,
      needs_reindex INTEGER NOT NULL DEFAULT 0 CHECK(needs_reindex IN (0, 1, 2)),
      indexed_at INTEGER NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS files_root_status ON files(root_id, status, needs_reindex)",
    "CREATE INDEX IF NOT EXISTS files_reindex ON files(needs_reindex) WHERE needs_reindex > 0",
    """
    CREATE TABLE IF NOT EXISTS segments(
      id INTEGER PRIMARY KEY,
      file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
      kind TEXT NOT NULL,
      t REAL,
      page INTEGER,
      text TEXT NOT NULL DEFAULT '',
      vec BLOB
    )
    """,
    "CREATE INDEX IF NOT EXISTS segments_file_order ON segments(file_id, page, t, id)",
)

SCHEMA = ";\n".join(stmt.strip() for stmt in _SCHEMA_STATEMENTS) + ";\n"

_STATUS_BUCKET_SQL: dict[str, str] = {
    "ok": "(f.status = 'ok' AND f.needs_reindex = 0)",
    "pending": "(f.status = 'pending' OR f.needs_reindex > 0)",
    "deferred": "(f.status = 'deferred' AND f.needs_reindex = 0)",
    "error": "(f.status = 'error' AND f.needs_reindex = 0)",
    "skipped": "(f.status = 'skipped' AND f.needs_reindex = 0)",
}


def _cf_contains(haystack: str | None, needle: str | None) -> int:
    if not needle:
        return 1
    if not haystack:
        return 0
    return 1 if needle.casefold() in haystack.casefold() else 0


def _recreate_v3(con: sqlite3.Connection) -> None:
    now = int(time.time())
    with transaction(con):
        for stmt in _DROP_STATEMENTS:
            con.execute(stmt)
        for stmt in _SCHEMA_STATEMENTS:
            con.execute(stmt)
        con.execute(
            "INSERT INTO sample_rate_rules(root_id, ext, step_ms, updated_at) VALUES(NULL, NULL, ?, ?)",
            (config.DEFAULT_SAMPLE_STEP_MS, now),
        )
        set_meta(con, "fingerprint", config.FINGERPRINT)
        con.execute(f"PRAGMA user_version={SCHEMA_VERSION}")


def connect(path: Path, readonly: bool = False) -> sqlite3.Connection:
    """Open an autocommit SQLite connection; callers wrap writes in transaction(con)."""
    is_win = sys.platform == "win32"
    timeout_s = 15 if is_win else 10
    busy_ms = 15000 if is_win else 10000
    mmap_bytes = 0 if is_win else READ_MMAP_BYTES

    if not readonly:
        path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=timeout_s, isolation_level=None, check_same_thread=False)
    try:
        con.create_function("cf_contains", 2, _cf_contains, deterministic=True)
        con.execute("PRAGMA foreign_keys=ON")
        con.execute(f"PRAGMA busy_timeout={busy_ms}")
        if readonly:
            con.execute("PRAGMA query_only=1")
            con.execute(f"PRAGMA cache_size=-{READ_CACHE_KIB}")
            con.execute(f"PRAGMA mmap_size={mmap_bytes}")
        else:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            if is_win:
                con.execute("PRAGMA mmap_size=0")
            ver = con.execute("PRAGMA user_version").fetchone()[0]
            if ver != SCHEMA_VERSION:
                _recreate_v3(con)
    except BaseException:
        con.close()
        raise
    return con


def reset_if_fingerprint_mismatch(con: sqlite3.Connection, thumbs_dir: Path | None = None) -> bool:
    """Drop and recreate the v3 index if meta.fingerprint differs from config.FINGERPRINT."""
    if get_meta(con, "fingerprint") == config.FINGERPRINT:
        return False
    _recreate_v3(con)
    optimize(con, truncate_wal=True)
    if thumbs_dir is not None and thumbs_dir.is_dir():
        for f in thumbs_dir.glob("*.png"):
            f.unlink(missing_ok=True)
    return True


def optimize(con: sqlite3.Connection, truncate_wal: bool = False) -> None:
    """Run query planner stats optimization and checkpoint the WAL."""
    con.execute("PRAGMA optimize")
    mode = "TRUNCATE" if truncate_wal else "PASSIVE"
    con.execute(f"PRAGMA wal_checkpoint({mode})")


@contextmanager
def transaction(con: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    con.execute("BEGIN IMMEDIATE")
    try:
        yield con
    except BaseException:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    else:
        con.execute("COMMIT")


def get_meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
    return row[0] if row else None


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def _rebalance_in_tx(
    con: sqlite3.Connection,
    rules: sampling.SampleRateRules | None = None,
) -> dict[str, int]:
    enabled_roots = [
        (int(rid), str(rpath))
        for rid, rpath in con.execute("SELECT id, path FROM roots WHERE enabled = 1 ORDER BY id")
    ]
    matcher = sampling.RootMatcher(enabled_roots)
    active_rules = sampling.load_rules_from_db(con) if rules is None else rules

    updates: list[tuple[int | None, int, int]] = []
    reassigned = 0
    queued = 0
    cleared = 0

    rows = con.execute(
        "SELECT id, path, root_id, kind, ext, status, sample_step_ms, needs_reindex FROM files"
    ).fetchall()
    for fid, fpath, old_root_id, kind, ext, status, sample_step_ms, old_needs in rows:
        new_root_id = matcher.match(fpath)
        new_needs = old_needs
        if status == "ok" and kind in config.MEDIA_KINDS and new_root_id is not None:
            norm_ext = (ext or os.path.splitext(fpath)[1]).lower()
            desired = sampling.resolve_sample_step(new_root_id, norm_ext, active_rules)
            if sample_step_ms != desired.step_ms:
                if old_needs == 0:
                    new_needs = 1
                    queued += 1
            elif old_needs == 1:
                new_needs = 0
                cleared += 1
        if new_root_id != old_root_id:
            reassigned += 1
        if new_root_id != old_root_id or new_needs != old_needs:
            updates.append((new_root_id, new_needs, fid))

    if updates:
        con.executemany("UPDATE files SET root_id = ?, needs_reindex = ? WHERE id = ?", updates)

    return {
        "reassigned_files": reassigned,
        "queued_reindex": queued,
        "cleared_reindex": cleared,
    }


def rebalance_roots_and_sample_rates(
    con: sqlite3.Connection,
    rules: sampling.SampleRateRules | None = None,
) -> dict[str, int]:
    """Reassign owning root_id (longest prefix) and update needs_reindex atomically."""
    if con.in_transaction:
        return _rebalance_in_tx(con, rules)
    with transaction(con):
        return _rebalance_in_tx(con, rules)


def upsert_root(
    con: sqlite3.Connection,
    path: Path | str,
    *,
    enabled: bool = True,
    rebalance: bool = True,
) -> tuple[int, dict[str, int]]:
    """Insert or update a root directory and rebalance nested files and sample rates."""
    canon = str(config.canonical_path(path))
    norm = config.normalize_path(canon)
    now = int(time.time())
    en_int = 1 if enabled else 0

    def _op() -> tuple[int, dict[str, int]]:
        existing = None
        for rid, rpath in con.execute("SELECT id, path FROM roots"):
            if config.normalize_path(rpath) == norm:
                existing = int(rid)
                break
        if existing is not None:
            con.execute("UPDATE roots SET path = ?, enabled = ? WHERE id = ?", (canon, en_int, existing))
            rid = existing
        else:
            rid = int(
                con.execute(
                    "INSERT INTO roots(path, enabled, created_at) VALUES(?, ?, ?) RETURNING id",
                    (canon, en_int, now),
                ).fetchone()[0]
            )
        stats = _rebalance_in_tx(con) if rebalance else {"reassigned_files": 0, "queued_reindex": 0, "cleared_reindex": 0}
        return rid, stats

    if con.in_transaction:
        return _op()
    with transaction(con):
        return _op()


def delete_root(con: sqlite3.Connection, root_id: int, purge: bool = True) -> dict[str, int]:
    """Delete a root, reassign files still covered by a parent root, and optionally purge uncovered files."""
    def _op() -> dict[str, int]:
        row = con.execute("SELECT id, path, enabled FROM roots WHERE id = ?", (root_id,)).fetchone()
        if row is None:
            raise KeyError(f"root {root_id} not found")
        _rid, root_path, was_enabled = int(row[0]), str(row[1]), bool(row[2])
        owned_ids = [
            int(r[0]) for r in con.execute("SELECT id FROM files WHERE root_id = ?", (root_id,))
        ]
        if not was_enabled:
            root_matcher = sampling.RootMatcher([(root_id, root_path)])
            for fid, fpath in con.execute("SELECT id, path FROM files WHERE root_id IS NULL"):
                if root_matcher.match(str(fpath)) == root_id:
                    owned_ids.append(int(fid))
        con.execute("DELETE FROM roots WHERE id = ?", (root_id,))
        rebal = _rebalance_in_tx(con)
        purged = 0
        if purge and owned_ids:
            for i in range(0, len(owned_ids), 500):
                chunk = owned_ids[i : i + 500]
                ph = ",".join("?" for _ in chunk)
                cur = con.execute(
                    f"DELETE FROM files WHERE root_id IS NULL AND id IN ({ph})",
                    chunk,
                )
                purged += cur.rowcount
        return {
            "deleted_root_id": root_id,
            "reassigned_files": rebal["reassigned_files"],
            "queued_reindex": rebal["queued_reindex"],
            "purged_files": purged,
        }

    if con.in_transaction:
        return _op()
    with transaction(con):
        return _op()


def sync_config_to_db(
    con: sqlite3.Connection,
    cfg: config.Config,
    *,
    prune_removed_roots: bool = True,
    disable_unlisted_roots: bool = False,
) -> dict[str, int]:
    """Synchronize roots and sample-rate rules from Config into SQLite atomically."""
    now = int(time.time())
    with transaction(con):
        existing_by_norm: dict[str, tuple[int, str]] = {
            config.normalize_path(rpath): (int(rid), str(rpath))
            for rid, rpath in con.execute("SELECT id, path FROM roots")
        }
        desired_norms: set[str] = set()
        path_to_id: dict[str, int] = {}

        for r in cfg.roots:
            canon = str(config.canonical_path(r))
            norm = config.normalize_path(canon)
            desired_norms.add(norm)
            if norm in existing_by_norm:
                rid, _old_path = existing_by_norm[norm]
                con.execute("UPDATE roots SET path = ?, enabled = 1 WHERE id = ?", (canon, rid))
            else:
                rid = int(
                    con.execute(
                        "INSERT INTO roots(path, enabled, created_at) VALUES(?, 1, ?) RETURNING id",
                        (canon, now),
                    ).fetchone()[0]
                )
            path_to_id[canon] = rid

        for r in cfg.disabled_roots:
            canon = str(config.canonical_path(r))
            norm = config.normalize_path(canon)
            if norm in desired_norms:
                continue
            desired_norms.add(norm)
            if norm in existing_by_norm:
                rid, _old_path = existing_by_norm[norm]
                con.execute("UPDATE roots SET path = ?, enabled = 0 WHERE id = ?", (canon, rid))
            else:
                rid = int(
                    con.execute(
                        "INSERT INTO roots(path, enabled, created_at) VALUES(?, 0, ?) RETURNING id",
                        (canon, now),
                    ).fetchone()[0]
                )
            path_to_id[canon] = rid

        if prune_removed_roots:
            for norm, (rid, _old_path) in existing_by_norm.items():
                if norm not in desired_norms:
                    con.execute("DELETE FROM roots WHERE id = ?", (rid,))
        elif disable_unlisted_roots:
            for norm, (rid, old_path) in existing_by_norm.items():
                if norm not in desired_norms:
                    con.execute("UPDATE roots SET enabled = 0 WHERE id = ?", (rid,))
                    path_to_id[old_path] = rid

        rules = sampling.rules_from_config(cfg.sample_rates, path_to_id)
        sampling.save_rules_to_db(con, rules)
        rebal = _rebalance_in_tx(con, rules)
        if get_meta(con, "fingerprint") is None:
            set_meta(con, "fingerprint", config.FINGERPRINT)
        return rebal


def status_counts(con: sqlite3.Connection) -> dict[str, Any]:
    """Compute exact 5-bucket global and per-root counts where discovered == sum of 5 buckets."""
    by_root: dict[int, dict[str, int]] = {}
    for (rid,) in con.execute("SELECT id FROM roots WHERE enabled = 1 ORDER BY id"):
        by_root[int(rid)] = {
            "discovered": 0,
            "indexed": 0,
            "pending": 0,
            "deferred": 0,
            "errors": 0,
            "skipped": 0,
            "segments": 0,
        }

    file_rows = con.execute(
        """
        SELECT
          f.root_id,
          COUNT(*) AS discovered,
          SUM(CASE WHEN f.status = 'ok' AND f.needs_reindex = 0 THEN 1 ELSE 0 END) AS indexed,
          SUM(CASE WHEN f.status = 'pending' OR f.needs_reindex > 0 THEN 1 ELSE 0 END) AS pending,
          SUM(CASE WHEN f.status = 'deferred' AND f.needs_reindex = 0 THEN 1 ELSE 0 END) AS deferred,
          SUM(CASE WHEN f.status = 'error' AND f.needs_reindex = 0 THEN 1 ELSE 0 END) AS errors,
          SUM(CASE WHEN f.status = 'skipped' AND f.needs_reindex = 0 THEN 1 ELSE 0 END) AS skipped
        FROM files f
        JOIN roots r ON r.id = f.root_id
        WHERE r.enabled = 1
        GROUP BY f.root_id
        """
    ).fetchall()
    for rid, disc, idx, pend, defr, errs, skp in file_rows:
        bucket = by_root.setdefault(
            int(rid),
            {"discovered": 0, "indexed": 0, "pending": 0, "deferred": 0, "errors": 0, "skipped": 0, "segments": 0},
        )
        bucket["discovered"] = int(disc or 0)
        bucket["indexed"] = int(idx or 0)
        bucket["pending"] = int(pend or 0)
        bucket["deferred"] = int(defr or 0)
        bucket["errors"] = int(errs or 0)
        bucket["skipped"] = int(skp or 0)

    seg_rows = con.execute(
        """
        SELECT f.root_id, COUNT(s.id)
        FROM segments s
        JOIN files f ON f.id = s.file_id
        JOIN roots r ON r.id = f.root_id
        WHERE r.enabled = 1
        GROUP BY f.root_id
        """
    ).fetchall()
    for rid, seg_count in seg_rows:
        if int(rid) in by_root:
            by_root[int(rid)]["segments"] = int(seg_count or 0)

    totals = {
        "discovered": sum(b["discovered"] for b in by_root.values()),
        "indexed": sum(b["indexed"] for b in by_root.values()),
        "pending": sum(b["pending"] for b in by_root.values()),
        "deferred": sum(b["deferred"] for b in by_root.values()),
        "errors": sum(b["errors"] for b in by_root.values()),
        "skipped": sum(b["skipped"] for b in by_root.values()),
        "segments": sum(b["segments"] for b in by_root.values()),
    }
    return {"totals": totals, "by_root": by_root}


def list_roots(con: sqlite3.Connection) -> list[dict[str, Any]]:
    """List all configured roots with existence flags, 5-bucket stats, and sample-rate overrides."""
    counts = status_counts(con)["by_root"]
    rules = sampling.load_rules_from_db(con)
    out: list[dict[str, Any]] = []
    rows = con.execute(
        "SELECT id, path, enabled, created_at, last_scan_at, last_indexed_at, last_discovered "
        "FROM roots ORDER BY id"
    ).fetchall()
    for rid, rpath, enabled, created_at, last_scan_at, last_indexed_at, last_discovered in rows:
        rid_int = int(rid)
        stats = counts.get(
            rid_int,
            {"discovered": 0, "indexed": 0, "pending": 0, "deferred": 0, "errors": 0, "skipped": 0, "segments": 0},
        )
        rr = rules.by_root.get(rid_int)
        sr_dict = {
            "default": None if (rr is None or rr.default_ms is None) else sampling.step_ms_to_seconds(rr.default_ms),
            "by_ext": {} if rr is None else {k: sampling.step_ms_to_seconds(v) for k, v in sorted(rr.by_ext.items())},
        }
        out.append({
            "id": rid_int,
            "path": str(rpath),
            "enabled": bool(enabled),
            "exists": Path(rpath).is_dir(),
            "created_at": int(created_at),
            "last_scan_at": last_scan_at,
            "last_indexed_at": last_indexed_at,
            "last_discovered": int(last_discovered),
            "sample_rates": sr_dict,
            **stats,
        })
    return out


def query_files(
    con: sqlite3.Connection,
    *,
    statuses: Sequence[str] | None = None,
    root_id: int | None = None,
    kind: str | None = None,
    q: str | None = None,
    limit: int = 100,
    offset: int = 0,
    rules: sampling.SampleRateRules | None = None,
    include_disabled_roots: bool = False,
) -> dict[str, Any]:
    """Paginated file inspector supporting disjoint status buckets, root_id, kind, and substring q."""
    limit = max(1, min(500, int(limit)))
    offset = max(0, int(offset))

    from_sql = "FROM files f" if include_disabled_roots else "FROM files f JOIN roots r ON r.id = f.root_id"
    where: list[str] = [] if include_disabled_roots else ["r.enabled = 1"]
    params: list[Any] = []

    if statuses:
        bucket_clauses: list[str] = []
        for s in statuses:
            key = s.strip().lower()
            if key not in _STATUS_BUCKET_SQL:
                raise ValueError(f"invalid status filter: {s!r}")
            bucket_clauses.append(_STATUS_BUCKET_SQL[key])
        if bucket_clauses:
            where.append("(" + " OR ".join(bucket_clauses) + ")")

    if root_id is not None:
        where.append("f.root_id = ?")
        params.append(int(root_id))

    if kind is not None and kind != "":
        where.append("f.kind = ?")
        params.append(kind.strip().lower())

    if q is not None and q.strip() != "":
        needle = q.strip()
        where.append("(cf_contains(f.path, ?) = 1 OR cf_contains(COALESCE(f.error, ''), ?) = 1)")
        params.extend([needle, needle])

    where_sql = (" WHERE " + " AND ".join(where)) if where else ""
    total = int(con.execute(f"SELECT COUNT(*) {from_sql}{where_sql}", params).fetchone()[0])

    active_rules = sampling.load_rules_from_db(con) if rules is None else rules
    rows = con.execute(
        f"SELECT f.id, f.path, f.root_id, f.kind, f.ext, f.status, f.error, "
        f"f.sample_step_ms, f.needs_reindex, f.size, f.indexed_at "
        f"{from_sql}{where_sql} ORDER BY f.id DESC LIMIT ? OFFSET ?",
        [*params, limit, offset],
    ).fetchall()

    items: list[dict[str, Any]] = []
    for fid, fpath, rid, fkind, ext, status, err, step_ms, needs_reindex, size, indexed_at in rows:
        eff_step: float | None = None
        if fkind in config.MEDIA_KINDS:
            norm_ext = (ext or os.path.splitext(fpath)[1]).lower()
            eff_step = sampling.resolve_sample_step(rid, norm_ext, active_rules).seconds
        items.append({
            "id": int(fid),
            "path": str(fpath),
            "root_id": None if rid is None else int(rid),
            "kind": str(fkind),
            "ext": str(ext),
            "status": str(status),
            "error": err,
            "sample_step": None if step_ms is None else sampling.step_ms_to_seconds(int(step_ms)),
            "effective_sample_step": eff_step,
            "needs_reindex": bool(needs_reindex),
            "size": int(size),
            "indexed_at": int(indexed_at),
        })
    return {"total": total, "items": items}
