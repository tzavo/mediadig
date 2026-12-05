"""Tests for search inverted token index, accuracy calibration, snippets, and fallback."""

from __future__ import annotations

from pathlib import Path
import sqlite3

import numpy as np
import pytest

from mediadig import cli, config, db, search
from mediadig.llama import EmbedError, EmbedServerDown


def _unit(seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(config.EMBED_DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _insert_file(con, path: str, kind: str, segs: list[tuple[str, float | None, int | None, str, bytes | None]]) -> None:
    fid = con.execute(
        "INSERT INTO files(path, kind, size, mtime_ns, dev, ino, status, error, thumb, indexed_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?)",
        (path, kind, 1000, 1000, 1, abs(hash(path)) % 100000, "ok", None, None, 1000),
    ).lastrowid
    for skind, t, page, txt, vec in segs:
        con.execute(
            "INSERT INTO segments(file_id, kind, t, page, text, vec) VALUES(?,?,?,?,?,?)",
            (fid, skind, t, page, txt, vec),
        )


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
    assert st.seg_text == []  # full raw segment texts not held in RAM

    # Short terms respect word-start boundaries (no mid-word false positives)
    assert [r["path"] for r in search.search(st, "cat", 10, 0.0, None)["results"]] == ["/m/real_cat.jpg", "/m/table.jpg"]
    assert [r["path"] for r in search.search(st, "pes", 10, 0.0, None)["results"]] == ["/m/pes.jpg"]
    assert [r["path"] for r in search.search(st, "les", 10, 0.0, None)["results"]] == ["/m/les.jpg"]

    # Contraction does not pollute results with stray "t"
    assert [r["path"] for r in search.search(st, "don't sleep", 10, 0.0, None)["results"]] == ["/m/real_cat.jpg"]

    # Czech declensions and 1-edit typos on 5-6 char words match position-independently
    assert [r["path"] for r in search.search(st, "kocky", 10, 0.0, None)["results"]] == ["/m/kocka.jpg"]
    assert [r["path"] for r in search.search(st, "pyton", 10, 0.0, None)["results"]] == ["/m/python.txt"]
    assert [r["path"] for r in search.search(st, "pyhton", 10, 0.0, None)["results"]] == ["/m/python.txt"]
    assert [r["path"] for r in search.search(st, "invoce", 10, 0.0, None)["results"]] == ["/m/invoice.pdf"]
    assert [r["path"] for r in search.search(st, "tabke", 10, 0.0, None)["results"]] == ["/m/table.jpg"]

    # "table" does not falsely match inside "suitable" / "stable", and exact outranks fuzzy
    assert [r["path"] for r in search.search(st, "table", 10, 0.0, None)["results"]] == ["/m/table.jpg"]
    assert search.search(st, "table", 10, 0.0, None)["results"][0]["score"] > search.search(st, "tabke", 10, 0.0, None)["results"][0]["score"]

    # Trailing kind filter works while leading kind word stays a regular query term
    assert [r["path"] for r in search.search(st, "invoice pdf", 10, 0.0, None)["results"]] == ["/m/invoice.pdf"]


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
    # Build 25 background docs so z-score is well-populated
    with db.transaction(con):
        for i in range(25):
            _insert_file(con, f"/bg/doc_{i}.pdf", "pdf", [
                ("chunk", None, 1, f"background text {i}", _unit(100 + i).astype("<f2").tobytes())
            ])
        # Target PDF: page 1 has ONLY word match (unrelated vec), page 2 has ONLY semantic match,
        # page 3 has BOTH word match AND semantic match -> page 3 must win (not page 1!)
        _insert_file(con, "/target/tied.pdf", "pdf", [
            ("chunk", None, 1, "quarterly invoice", _unit(901).astype("<f2").tobytes()),
            ("chunk", None, 2, "unrelated content", qv.astype("<f2").tobytes()),
            ("chunk", None, 3, "quarterly invoice", qv.astype("<f2").tobytes()),
        ])
        # Split PDF: page 1 has word match, page 20 has semantic match -> must NOT sum into "both"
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
    # Only 2 vectors: pure z-score caps at 1.0 < 2.0, cosine fallback must still find /a.jpg
    res = search.search(st, "sunset beach", 5, 0.0, lambda _q: qv)
    assert [r["path"] for r in res["results"]] == ["/a.jpg"]

    # Symbol and emoji queries reach semantic search instead of returning early
    assert [r["path"] for r in search.search(st, "C++", 5, 0.0, lambda _q: qv)["results"]] == ["/a.jpg"]
    assert [r["path"] for r in search.search(st, "😀", 5, 0.0, lambda _q: qv)["results"]] == ["/a.jpg"]
    # Single ASCII letter still returns empty
    assert search.search(st, "a", 5, 0.0, lambda _q: qv)["results"] == []


def test_corrupt_vec_blob_is_skipped_and_circuit_breaker_backs_off(tmp_path: Path, monkeypatch) -> None:
    dbp = tmp_path / "corrupt.sqlite"
    con = db.connect(dbp)
    with db.transaction(con):
        _insert_file(con, "/bad.jpg", "image", [("image", None, None, "valid caption", b"short")])
    con.close()

    st = search.load_state(dbp)
    assert len(st.files) == 1
    assert len(st.V) == 0
    assert [r["path"] for r in search.search(st, "valid caption", 5, 0.0, None)["results"]] == ["/bad.jpg"]

    # Circuit breaker: second call within cooldown fails immediately without hitting EmbedClient again
    calls = 0

    class BrokenClient:
        def __init__(self, sock, timeout):
            pass

        def embed_texts(self, texts):
            nonlocal calls
            calls += 1
            raise EmbedServerDown("timeout")

        def close(self):
            pass

    monkeypatch.setattr(search, "EmbedClient", BrokenClient)
    embed = search.make_embedder(tmp_path / "missing.sock", timeout=0.1, cooldown=10.0)
    try:
        with pytest.raises(EmbedServerDown):
            embed("q1")
        with pytest.raises(EmbedServerDown):
            embed("q2")
        assert calls == 1  # second call short-circuited during cooldown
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

    # Empty state returns empty results cleanly
    empty = search.State()
    qv = _unit(9)
    assert search.search(empty, "hello world", 10, 0.0, lambda _q: qv) == {
        "query": "hello world", "semantic": True, "results": []
    }

    # Non-grouped owner array raises explicitly
    with pytest.raises(ValueError, match="grouped contiguously"):
        search.State(
            files=[("/a.jpg", "image", None), ("/b.jpg", "image", None)],
            V=np.zeros((3, config.EMBED_DIM), np.float32),
            vec_seg=np.asarray([0, 1, 2], np.int64),
            vec_file=np.asarray([0, 1, 0], np.int64),
            vec_group=np.asarray([0, 0, 0], np.int8),
        )


def test_branch_and_bound_pruning_exact_tie_breaking_and_snippet_guard(tmp_path: Path, monkeypatch) -> None:
    dbp = tmp_path / "bnb.sqlite"
    con = db.connect(dbp)
    qv = _unit(3)
    with db.transaction(con):
        # fi=0: single segment with cov=0.5 ("cat" of "cat dog"), exact score = 4 * 0.5**1.5 = 1.414213562...
        _insert_file(con, "/a_winner_fi0.txt", "txt", [("chunk", None, 1, "cat only", None)])
        # fi=1: split PDF where page 1 has cov=0.5 and page 2 has mild semantic match -> higher upper bound,
        # same exact score 1.414213562 -> fi=0 MUST still beat fi=1 when n=1!
        _insert_file(con, "/b_loser_fi1.pdf", "pdf", [
            ("chunk", None, 1, "cat only", _unit(201).astype("<f2").tobytes()),
            ("chunk", None, 2, "unrelated", qv.astype("<f2").tobytes()),
        ])
        for i in range(25):
            _insert_file(con, f"/bg_{i}.pdf", "pdf", [
                ("chunk", None, 1, f"other {i}", _unit(300 + i).astype("<f2").tobytes()),
            ])
    con.close()

    st = search.load_state(dbp)
    r_all = search.search(st, "cat dog", n=10, min_score=0.0, embed=None)["results"]
    r_one = search.search(st, "cat dog", n=1, min_score=0.0, embed=None)["results"]
    assert r_one == r_all[:1]
    assert r_one[0]["path"] == "/a_winner_fi0.txt"

    # Negative min_score must never let an ineligible file slip through
    assert search.search(st, "nonexistent_term_xyz", n=5, min_score=-5.0, embed=None)["results"] == []

    # _make_snippet respects the 5-7 char first-character guard (does not center on "stable" for "table")
    text = ("prefix filler words " * 4) + "stable ground " + ("middle filler words " * 8) + "wooden table here"
    snip = search._make_snippet(text, ["table"])
    assert "wooden table" in snip

    # _fetch_seg_texts degrades gracefully if db.connect fails with OperationalError
    monkeypatch.setattr(db, "connect", lambda *a, **kw: (_ for _ in ()).throw(sqlite3.OperationalError("locked")))
    assert search._fetch_seg_texts(st, [0]) == {}


def test_cli_local_search_embed_error_does_not_retry_or_fake_semantic(tmp_path: Path, monkeypatch, capsys) -> None:
    data = tmp_path / "data"
    data.mkdir()
    con = db.connect(data / "index.sqlite")
    with db.transaction(con):
        _insert_file(con, "/doc.txt", "txt", [("chunk", None, 1, "programming invoice", None)])
    con.close()

    calls = 0

    def fake_make_embedder(sock, timeout=1.0):
        def _emb(q: str):
            nonlocal calls
            calls += 1
            raise EmbedError("bad response")

        _emb.close = lambda: None  # type: ignore[attr-defined]
        return _emb

    monkeypatch.setattr(search, "make_embedder", fake_make_embedder)
    rc = cli.main(["search", "programming invoice", "--local", "--data-dir", str(data), "--json"])
    assert rc == 0
    assert calls == 1  # not retried after probe failed
    out = capsys.readouterr().out
    assert '"semantic": false' in out
    assert "/doc.txt" in out
