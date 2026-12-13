"""Tests for search inverted token index, accuracy calibration, filters, similarity search, and fallback."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from mediadig import cli, config, db, search
from mediadig.llama import EmbedError, EmbedServerDown


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(config.EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _ensure_default_root(con: sqlite3.Connection) -> int:
    row = con.execute("SELECT id FROM roots WHERE enabled = 1 ORDER BY id LIMIT 1").fetchone()
    if row is not None:
        return int(row[0])
    return int(
        con.execute("INSERT INTO roots(path, enabled, created_at) VALUES('/', 1, 0) RETURNING id").fetchone()[0]
    )


def _insert_file(
    con: sqlite3.Connection,
    path: str,
    kind: str,
    segs: list[tuple[str, float | None, int | None, str, bytes | None]],
    *,
    root_id: int | None = None,
    detach: bool = False,
) -> int:
    eff_root_id = None if detach else (_ensure_default_root(con) if root_id is None else root_id)
    fid = int(
        con.execute(
            "INSERT INTO files(path, root_id, kind, ext, size, mtime_ns, dev, ino, status, error, thumb, indexed_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?) RETURNING id",
            (
                path,
                eff_root_id,
                kind,
                Path(path).suffix.lower(),
                1000,
                1000,
                1,
                abs(hash(path)) % 100000,
                "ok",
                None,
                None,
                1000,
            ),
        ).fetchone()[0]
    )
    for skind, t, page, txt, vec in segs:
        con.execute(
            "INSERT INTO segments(file_id, kind, t, page, text, vec) VALUES(?,?,?,?,?,?)",
            (fid, skind, t, page, txt, vec),
        )
    return fid


def test_word_boundaries_and_czech_declension_and_typos(tmp_path: Path) -> None:
    dbp = tmp_path / "acc.sqlite"
    con = db.connect(dbp)
    with db.transaction(con):
        _insert_file(con, "/m/real_cat.jpg", "image", [("image", None, None, "cute orange cats sleeping", None)])
        _insert_file(con, "/m/education.txt", "txt", [("chunk", None, 1, "higher education certificate application", None)])
        _insert_file(con, "/m/pes.jpg", "image", [("image", None, None, "vesely pes v parku", None)])
        _insert_file(con, "/m/types.txt", "txt", [("chunk", None, 1, "various types shapes recipes escapes", None)])
        _insert_file(con, "/m/les.jpg", "image", [("image", None, None, "hluboky lesem a lesy", None)])
        _insert_file(con, "/m/files.txt", "txt", [("chunk", None, 1, "files rules notebooks styles examples", None)])
        _insert_file(con, "/m/kocka.jpg", "image", [("image", None, None, "mala kocka spi na stole", None)])
        _insert_file(con, "/m/python.txt", "txt", [("chunk", None, 1, "learn python programming today", None)])
        _insert_file(con, "/m/invoice.pdf", "pdf", [("chunk", None, 1, "quarterly invoice summary", None)])
        _insert_file(con, "/m/suitable.txt", "txt", [("chunk", None, 1, "this option is suitable and stable", None)])
        _insert_file(con, "/m/table.jpg", "image", [("image", None, None, "cat on the table here", None)])
    con.close()

    st = search.load_state(dbp)
    assert st.seg_text == []

    assert [r["path"] for r in search.search(st, "cat", 10, 0.0, None)["results"]] == ["/m/real_cat.jpg", "/m/table.jpg"]
    assert [r["path"] for r in search.search(st, "pes", 10, 0.0, None)["results"]] == ["/m/pes.jpg"]
    assert [r["path"] for r in search.search(st, "les", 10, 0.0, None)["results"]] == ["/m/les.jpg"]
    assert [r["path"] for r in search.search(st, "don't sleep", 10, 0.0, None)["results"]] == ["/m/real_cat.jpg"]
    assert [r["path"] for r in search.search(st, "kocky", 10, 0.0, None)["results"]] == ["/m/kocka.jpg"]
    assert [r["path"] for r in search.search(st, "pyton", 10, 0.0, None)["results"]] == ["/m/python.txt"]
    assert [r["path"] for r in search.search(st, "pyhton", 10, 0.0, None)["results"]] == ["/m/python.txt"]
    assert [r["path"] for r in search.search(st, "invoce", 10, 0.0, None)["results"]] == ["/m/invoice.pdf"]
    assert [r["path"] for r in search.search(st, "tabke", 10, 0.0, None)["results"]] == ["/m/table.jpg"]
    assert [r["path"] for r in search.search(st, "table", 10, 0.0, None)["results"]] == ["/m/table.jpg"]
    assert search.search(st, "table", 10, 0.0, None)["results"][0]["score"] > search.search(st, "tabke", 10, 0.0, None)["results"][0]["score"]
    assert [r["path"] for r in search.search(st, "invoice pdf", 10, 0.0, None)["results"]] == ["/m/invoice.pdf"]


def test_explicit_filters_result_ids_and_similarity_search(tmp_path: Path) -> None:
    dbp = tmp_path / "sim.sqlite"
    con = db.connect(dbp)
    r1, _ = db.upsert_root(con, tmp_path / "r1")
    r2, _ = db.upsert_root(con, tmp_path / "r2")
    base = _unit(42)
    close = (0.95 * base + 0.05 * _unit(43)).astype(np.float32)
    close /= np.linalg.norm(close)
    far = -base

    with db.transaction(con):
        fid_a = _insert_file(con, str(tmp_path / "r1/cat.jpg"), "image", [("image", None, None, "orange cat", base.astype("<f2").tobytes())], root_id=r1)
        fid_b = _insert_file(con, str(tmp_path / "r2/cat2.jpg"), "image", [("image", None, None, "orange cat", close.astype("<f2").tobytes())], root_id=r2)
        _insert_file(con, str(tmp_path / "r2/dog.mp4"), "video", [("frame", 1.5, None, "dog clip", far.astype("<f2").tobytes())], root_id=r2)
    con.close()

    st = search.load_state(dbp)
    res_r1 = search.search(st, "orange cat", 10, 0.0, None, root_id=r1)
    assert res_r1["total_returned"] == 1
    hit = res_r1["results"][0]
    assert hit["file_id"] == fid_a
    assert hit["root_id"] == r1
    assert hit["segment_id"] is not None
    assert hit["thumb_url"] == f"/v1/files/{fid_a}/thumb"

    sim = search.search_similar(st, fid_a, n=10)
    assert sim["semantic"] is True
    assert [r["file_id"] for r in sim["results"]] == [fid_b]


def test_filename_stem_search_and_centered_snippet(tmp_path: Path) -> None:
    dbp = tmp_path / "stem.sqlite"
    con = db.connect(dbp)
    long_doc = ("introductory boilerplate text " * 15) + "critical quarterly invoice breakdown " + ("trailing notes " * 15)
    with db.transaction(con):
        _insert_file(con, "/docs/2025-danove-priznani.pdf", "pdf", [("page_image", None, 1, "", None)])
        _insert_file(con, "/docs/report.txt", "txt", [("chunk", None, 1, long_doc, None)])
    con.close()

    st = search.load_state(dbp)
    r_stem = search.search(st, "danove priznani", 5, 3.0, None)
    assert [r["path"] for r in r_stem["results"]] == ["/docs/2025-danove-priznani.pdf"]
    assert r_stem["results"][0]["snippet"] == ""

    r_snip = search.search(st, "quarterly invoice", 5, 0.0, None)
    assert len(r_snip["results"]) == 1
    snip = r_snip["results"][0]["snippet"]
    assert "quarterly invoice" in snip.lower()
    assert snip.startswith("...")


def test_joint_segment_scoring_prevents_cross_segment_fusion_and_breaks_ties(tmp_path: Path) -> None:
    dbp = tmp_path / "joint.sqlite"
    con = db.connect(dbp)
    qv = _unit(1)
    with db.transaction(con):
        for i in range(25):
            _insert_file(con, f"/bg/doc_{i}.pdf", "pdf", [
                ("chunk", None, 1, f"background text {i}", _unit(100 + i).astype("<f2").tobytes())
            ])
        _insert_file(con, "/target/tied.pdf", "pdf", [
            ("chunk", None, 1, "quarterly invoice", _unit(901).astype("<f2").tobytes()),
            ("chunk", None, 2, "unrelated content", qv.astype("<f2").tobytes()),
            ("chunk", None, 3, "quarterly invoice", qv.astype("<f2").tobytes()),
        ])
        _insert_file(con, "/target/split.pdf", "pdf", [
            ("chunk", None, 1, "quarterly invoice", _unit(902).astype("<f2").tobytes()),
            ("chunk", None, 20, "totally unrelated", qv.astype("<f2").tobytes()),
        ])
    con.close()

    st = search.load_state(dbp)
    res = search.search(st, "quarterly invoice", 5, 0.0, lambda _q: qv)["results"]
    by_path = {r["path"]: r for r in res}
    assert by_path["/target/tied.pdf"]["page"] == 3
    assert by_path["/target/tied.pdf"]["match"] == "both"
    assert by_path["/target/split.pdf"]["match"] != "both"
    assert by_path["/target/tied.pdf"]["score"] > by_path["/target/split.pdf"]["score"]

    # Match filter "both" returns only tied.pdf
    only_both = search.search(st, "quarterly invoice", 5, 0.0, lambda _q: qv, match="both")["results"]
    assert [r["path"] for r in only_both] == ["/target/tied.pdf"]


def test_small_index_cosine_fallback_and_symbol_queries(tmp_path: Path) -> None:
    dbp = tmp_path / "tiny.sqlite"
    con = db.connect(dbp)
    qv = _unit(5)
    other = -qv
    with db.transaction(con):
        _insert_file(con, "/a.jpg", "image", [("image", None, None, "", qv.astype("<f2").tobytes())])
        _insert_file(con, "/b.jpg", "image", [("image", None, None, "", other.astype("<f2").tobytes())])
    con.close()

    st = search.load_state(dbp)
    res = search.search(st, "sunset beach", 5, 0.0, lambda _q: qv)
    assert [r["path"] for r in res["results"]] == ["/a.jpg"]
    assert [r["path"] for r in search.search(st, "C++", 5, 0.0, lambda _q: qv)["results"]] == ["/a.jpg"]
    assert [r["path"] for r in search.search(st, "😀", 5, 0.0, lambda _q: qv)["results"]] == ["/a.jpg"]
    assert search.search(st, "a", 5, 0.0, lambda _q: qv)["results"] == []


def test_corrupt_vec_blob_and_circuit_breaker(tmp_path: Path, monkeypatch) -> None:
    dbp = tmp_path / "corrupt.sqlite"
    con = db.connect(dbp)
    with db.transaction(con):
        _insert_file(con, "/bad.jpg", "image", [("image", None, None, "valid caption", b"short")])
    con.close()

    st = search.load_state(dbp)
    assert len(st.files) == 1
    assert len(st.V) == 0
    assert [r["path"] for r in search.search(st, "valid caption", 5, 0.0, None)["results"]] == ["/bad.jpg"]

    calls = 0

    class BrokenClient:
        def __init__(self, base_url, timeout=5.0, bearer_token=None):
            pass

        def embed_texts(self, texts):
            nonlocal calls
            calls += 1
            raise EmbedServerDown("timeout")

        def close(self):
            pass

    monkeypatch.setattr(search, "EmbedClient", BrokenClient)
    embed = search.make_embedder("http://127.0.0.1:9999", timeout=0.1, cooldown=10.0)
    try:
        with pytest.raises(EmbedServerDown):
            embed("q1")
        with pytest.raises(EmbedServerDown):
            embed("q2")
        assert calls == 1
    finally:
        embed.close()  # type: ignore[attr-defined]


def test_search_word_fallback_and_edge_states(tmp_path: Path) -> None:
    dbp = tmp_path / "fb.sqlite"
    con = db.connect(dbp)
    with db.transaction(con):
        _insert_file(con, "/doc.txt", "txt", [("chunk", None, 1, "programming invoice", None)])
    con.close()
    st = search.load_state(dbp)

    for exc in (EmbedError("bad"), EmbedServerDown("down")):
        res = search.search(st, "programming invoice", 10, 0.0, lambda _q, e=exc: (_ for _ in ()).throw(e))
        assert res["semantic"] is False
        assert [r["path"] for r in res["results"]] == ["/doc.txt"]

    empty = search.State()
    qv = _unit(9)
    assert search.search(empty, "hello world", 10, 0.0, lambda _q: qv) == {
        "query": "hello world",
        "semantic": True,
        "total_returned": 0,
        "results": [],
    }

    with pytest.raises(ValueError, match="grouped contiguously"):
        search.State(
            files=[("/a.jpg", "image", None), ("/b.jpg", "image", None)],
            V=np.zeros((3, config.EMBED_DIM), np.float32),
            vec_seg=np.asarray([0, 1, 2], np.int64),
            vec_file=np.asarray([0, 1, 0], np.int64),
            vec_group=np.asarray([0, 0, 0], np.int8),
        )


def test_branch_and_bound_pruning_and_cli_local_search(tmp_path: Path, monkeypatch, capsys) -> None:
    data = tmp_path / "data"
    data.mkdir()
    con = db.connect(data / "index.sqlite")
    with db.transaction(con):
        _insert_file(con, "/doc.txt", "txt", [("chunk", None, 1, "programming invoice", None)])
    con.close()

    calls = 0

    def fake_make_embedder(source, timeout=5.0, **kw):
        def _emb(q: str):
            nonlocal calls
            calls += 1
            raise EmbedError("bad response")

        _emb.close = lambda: None  # type: ignore[attr-defined]
        return _emb

    monkeypatch.setattr(search, "make_embedder", fake_make_embedder)
    rc = cli.main(["search", "programming invoice", "--local", "--data-dir", str(data), "--json"])
    assert rc == 0
    assert calls == 1
    out = capsys.readouterr().out
    assert '"semantic": false' in out
    assert "/doc.txt" in out


def test_load_state_excludes_disabled_and_detached_roots(tmp_path: Path) -> None:
    dbp = tmp_path / "roots_filter.sqlite"
    r_on = tmp_path / "enabled_root"
    r_off = tmp_path / "disabled_root"
    r_on.mkdir()
    r_off.mkdir()

    con = db.connect(dbp)
    try:
        id_on, _ = db.upsert_root(con, r_on, enabled=True)
        id_off, _ = db.upsert_root(con, r_off, enabled=False)
        with db.transaction(con):
            _insert_file(con, str(r_on / "visible.txt"), "txt", [("chunk", None, 1, "zebra visible", None)], root_id=id_on)
            _insert_file(con, str(r_off / "hidden_off.txt"), "txt", [("chunk", None, 1, "zebra disabled", None)], root_id=id_off)
            _insert_file(con, str(tmp_path / "kept_detached.txt"), "txt", [("chunk", None, 1, "zebra detached", None)], detach=True)
    finally:
        con.close()

    st = search.load_state(dbp)
    assert [p for p, _k, _t in st.files] == [str(r_on / "visible.txt")]
    res = search.search(st, "zebra", 10, 0.0, None)
    assert [r["path"] for r in res["results"]] == [str(r_on / "visible.txt")]

    # Removing all roots with purge=False leaves detached rows in files with empty roots table -> 0 searchable files
    con = db.connect(dbp)
    try:
        db.delete_root(con, id_on, purge=False)
        db.delete_root(con, id_off, purge=False)
        assert con.execute("SELECT COUNT(*) FROM roots").fetchone()[0] == 0
        assert con.execute("SELECT COUNT(*) FROM files").fetchone()[0] == 3
    finally:
        con.close()

    st_empty = search.load_state(dbp)
    assert st_empty.files == []
    assert search.search(st_empty, "zebra", 10, 0.0, None)["results"] == []
