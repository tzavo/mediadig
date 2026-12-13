"""In-memory search state, joint text/semantic ranking, filters, and vector similarity search."""

from __future__ import annotations

import bisect
import functools
import heapq
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from rapidfuzz import fuzz, process
from rapidfuzz.distance import DamerauLevenshtein

from mediadig import config, db
from mediadig.llama import EmbedClient, EmbedError, EmbedServerDown, QueryServer, query_prompt
from mediadig.textnorm import normalize, parse_query

Z_GATE = 2.0
STD_FLOOR = 0.02
GROUP_MIN_ROWS = 20
COS_FALLBACK_GATE = 0.67
COS_FALLBACK_SCALE = 25.0
MULTI_SEG_PENALTY = 0.15
WORD_WEIGHT = 4.0
FUZZY_TERM_WEIGHT = 0.9
STEM_WEIGHT = 0.85
COVERAGE_GATE = 0.5
TOP_CUT = 0.5
PHRASE_MIN_LEN = 8
PHRASE_SCORE = 90
SHORT_TERM_LEN = 4
SHORT_PREFIX_EXTRA = 2
SNIPPET_LEN = 100
EMBED_COOLDOWN = 5.0

IMAGE_G, FRAME_G, TEXT_G, PAGE_G = 0, 1, 2, 3
VISUAL, TEXT = IMAGE_G, TEXT_G
_NUM_GROUPS = 4
_GROUP = {"image": IMAGE_G, "frame": FRAME_G, "chunk": TEXT_G, "page_image": PAGE_G}
_KIND_ID = {k: i for i, k in enumerate(config.KIND_ORDER)}
_VEC_CHUNK = 4096
_VEC_BYTES = config.EMBED_DIM * 2
_WORD_SPAN = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")


@dataclass
class _TokenIndex:
    postings: dict[str, np.ndarray]
    vocab: list[str]
    vocab_by_len: dict[int, list[str]]
    vocab_by_len_ch: dict[tuple[int, str], list[str]]


def _build_token_index(texts: list[str]) -> _TokenIndex:
    raw: dict[str, list[int]] = {}
    for idx, text in enumerate(texts):
        if not text:
            continue
        for tok in set(text.split()):
            lst = raw.get(tok)
            if lst is None:
                raw[tok] = [idx]
            else:
                lst.append(idx)
    postings = {tok: np.asarray(idxs, dtype=np.int32) for tok, idxs in raw.items()}
    vocab = sorted(postings)
    vocab_by_len: dict[int, list[str]] = {}
    vocab_by_len_ch: dict[tuple[int, str], list[str]] = {}
    for tok in vocab:
        tl = len(tok)
        vocab_by_len.setdefault(tl, []).append(tok)
        vocab_by_len_ch.setdefault((tl, tok[0]), []).append(tok)
    return _TokenIndex(postings, vocab, vocab_by_len, vocab_by_len_ch)


def _file_ranges(owner: np.ndarray, nf: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build contiguous per-file slice bounds from a monotonically grouped owner array."""
    pos = np.full(nf, -1, np.int64)
    if not len(owner):
        empty = np.zeros(0, np.int64)
        return empty, empty, empty, pos
    changes = np.flatnonzero(owner[1:] != owner[:-1]) + 1
    starts = np.empty(len(changes) + 1, np.int64)
    starts[0] = 0
    starts[1:] = changes
    ends = np.empty_like(starts)
    ends[:-1] = changes
    ends[-1] = len(owner)
    files = owner[starts]
    if len(np.unique(files)) != len(files):
        raise ValueError("owner array must be grouped contiguously by file")
    pos[files] = np.arange(len(files), dtype=np.int64)
    return files, starts, ends, pos


@dataclass
class State:
    files: list[tuple[str, str, str | None]] = field(default_factory=list)  # (path, kind, thumb)
    file_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    file_root: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    V: np.ndarray = field(default_factory=lambda: np.zeros((0, config.EMBED_DIM), np.float32))
    vec_seg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    vec_file: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    vec_group: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    seg_id: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    seg_t: list[float | None] = field(default_factory=list)
    seg_page: list[int | None] = field(default_factory=list)
    seg_text: list[str] = field(default_factory=list)  # empty when loaded from SQLite (fetched on demand)
    corpus: list[str] = field(default_factory=list)
    corpus_seg: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    corpus_file: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    db_path: Path | None = None
    file_kind: np.ndarray = field(init=False)
    vec_files: np.ndarray = field(init=False)
    vec_starts: np.ndarray = field(init=False)
    vec_ends: np.ndarray = field(init=False)
    vec_file_pos: np.ndarray = field(init=False)
    vec_groups: tuple[np.ndarray, ...] = field(init=False)
    vec_weight: np.ndarray = field(init=False)
    vec_file_penalty: np.ndarray = field(init=False)
    corpus_files: np.ndarray = field(init=False)
    corpus_starts: np.ndarray = field(init=False)
    corpus_ends: np.ndarray = field(init=False)
    corpus_file_pos: np.ndarray = field(init=False)
    corpus_index: _TokenIndex = field(init=False)
    stem_index: _TokenIndex = field(init=False)

    def __post_init__(self) -> None:
        nf = len(self.files)
        if len(self.file_id) != nf:
            self.file_id = np.arange(1, nf + 1, dtype=np.int64)
        if len(self.file_root) != nf:
            self.file_root = np.full(nf, -1, dtype=np.int64)
        self.file_kind = np.asarray([_KIND_ID.get(f[1], -1) for f in self.files], np.int8)
        self.vec_files, self.vec_starts, self.vec_ends, self.vec_file_pos = _file_ranges(self.vec_file, nf)
        self.vec_groups = tuple(np.flatnonzero(self.vec_group == g) for g in range(_NUM_GROUPS))
        if len(self.vec_files):
            vec_counts = self.vec_ends - self.vec_starts
            self.vec_weight = np.repeat((1.0 / vec_counts).astype(np.float32), vec_counts)
            self.vec_file_penalty = (MULTI_SEG_PENALTY * np.log(vec_counts)).astype(np.float32)
        else:
            self.vec_weight = np.zeros(0, np.float32)
            self.vec_file_penalty = np.zeros(0, np.float32)
        self.corpus_files, self.corpus_starts, self.corpus_ends, self.corpus_file_pos = _file_ranges(
            self.corpus_file, nf
        )
        self.corpus_index = _build_token_index(self.corpus)
        stems = [normalize(os.path.splitext(os.path.basename(f[0]))[0]) for f in self.files]
        self.stem_index = _build_token_index(stems)


def load_state(
    db_path: Path,
    strict: bool = False,
    con: sqlite3.Connection | None = None,
    load_vecs: bool = True,
) -> State:
    if con is None and not db_path.exists():
        return State()
    own_con = con is None
    if own_con:
        try:
            con = db.connect(db_path, readonly=True)
        except sqlite3.OperationalError:
            if strict:
                raise
            return State()
    assert con is not None
    cur: sqlite3.Cursor | None = None
    try:
        vec_col = "s.vec" if load_vecs else "NULL"
        cur = con.execute(
            f"SELECT f.id, f.root_id, f.path, f.kind, f.thumb, s.id, s.kind, s.t, s.page, s.text, {vec_col} "
            "FROM segments s JOIN files f ON f.id = s.file_id JOIN roots r ON r.id = f.root_id "
            "WHERE f.status = 'ok' AND r.enabled = 1 "
            "ORDER BY f.id, s.page, s.t, s.id"
        )
        files: list[tuple[str, str, str | None]] = []
        file_ids: list[int] = []
        file_roots: list[int] = []
        file_idx: dict[int, int] = {}
        vecs: list[bytes] = []
        vec_seg: list[int] = []
        vec_file: list[int] = []
        vec_group: list[int] = []
        seg_id: list[int] = []
        seg_t: list[float | None] = []
        seg_page: list[int | None] = []
        corpus: list[str] = []
        corpus_seg: list[int] = []
        corpus_file: list[int] = []
        for fid, root_id, path, fkind, thumb, sid, skind, t, page, text, vec in cur:
            fi = file_idx.get(fid)
            if fi is None:
                fi = file_idx[fid] = len(files)
                files.append((path, fkind, thumb))
                file_ids.append(int(fid))
                file_roots.append(-1 if root_id is None else int(root_id))
            si = len(seg_id)
            seg_id.append(sid)
            seg_t.append(t)
            seg_page.append(page)
            if vec is not None and len(vec) == _VEC_BYTES:
                vecs.append(vec)
                vec_seg.append(si)
                vec_file.append(fi)
                vec_group.append(_GROUP.get(skind, IMAGE_G))
            tn = normalize(text)
            if tn:
                corpus.append(tn)
                corpus_seg.append(si)
                corpus_file.append(fi)
    except sqlite3.OperationalError:
        if strict:
            raise
        return State()
    finally:
        if cur is not None:
            cur.close()
        if own_con:
            con.close()
    if vecs:
        V = np.empty((len(vecs), config.EMBED_DIM), np.float32)
        for i in range(0, len(vecs), _VEC_CHUNK):
            chunk = vecs[i : i + _VEC_CHUNK]
            V[i : i + len(chunk)] = np.frombuffer(b"".join(chunk), dtype="<f2").reshape(-1, config.EMBED_DIM)
    else:
        V = np.zeros((0, config.EMBED_DIM), np.float32)
    return State(
        files=files,
        file_id=np.asarray(file_ids, np.int64),
        file_root=np.asarray(file_roots, np.int64),
        V=V,
        vec_seg=np.asarray(vec_seg, np.int64),
        vec_file=np.asarray(vec_file, np.int64),
        vec_group=np.asarray(vec_group, np.int8),
        seg_id=np.asarray(seg_id, np.int64),
        seg_t=seg_t,
        seg_page=seg_page,
        corpus=corpus,
        corpus_seg=np.asarray(corpus_seg, np.int64),
        corpus_file=np.asarray(corpus_file, np.int64),
        db_path=db_path,
    )


def make_embedder(
    source: QueryServer | str | None,
    timeout: float = 5.0,
    cooldown: float = EMBED_COOLDOWN,
    bearer_token: str | None = None,
) -> Callable[[str], np.ndarray]:
    """Create a cached, circuit-broken query embedder backed by QueryServer or loopback HTTP URL."""
    query_server: QueryServer | None = source if isinstance(source, QueryServer) else None
    client: EmbedClient | None = (
        EmbedClient(source, timeout=timeout, bearer_token=bearer_token)
        if isinstance(source, str) and source
        else None
    )
    lock = threading.Lock()
    down_until = 0.0

    @functools.lru_cache(maxsize=128)
    def _cached(q: str) -> np.ndarray:
        nonlocal down_until
        now = time.monotonic()
        with lock:
            if now < down_until:
                raise EmbedServerDown("embed server in cooldown")
        try:
            if query_server is not None:
                vec = query_server.embed_query(q)
            elif client is not None:
                vec = client.embed_texts([query_prompt(q)])[0]
            else:
                raise EmbedServerDown("query embedder disabled")
        except EmbedServerDown:
            with lock:
                down_until = time.monotonic() + cooldown
            raise
        with lock:
            down_until = 0.0
        return vec

    def embed(q: str) -> np.ndarray:
        return _cached(q)

    def _close() -> None:
        if client is not None:
            client.close()
        if query_server is not None:
            query_server.close()

    def _is_available() -> bool:
        with lock:
            if time.monotonic() < down_until:
                return False
        if query_server is not None:
            if query_server.mode == "disabled":
                return False
            if query_server.mode == "external":
                return bool(query_server.cfg.daemon.external_embed_url)
            return query_server.running or query_server.cfg.text_model.is_file()
        return client is not None

    embed.close = _close  # type: ignore[attr-defined]
    embed.is_available = _is_available  # type: ignore[attr-defined]
    embed.clear_cache = _cached.cache_clear  # type: ignore[attr-defined]
    return embed


def _term_hits(index: _TokenIndex, term: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (exact_or_prefix_postings, fuzzy_only_postings) for term."""
    tlen = len(term)
    if not tlen or not index.vocab:
        return [], []
    exact: set[str] = set()
    fuzzy: set[str] = set()
    if tlen <= 2:
        if term in index.postings:
            exact.add(term)
    elif tlen <= SHORT_TERM_LEN:
        lo = bisect.bisect_left(index.vocab, term)
        max_len = tlen + SHORT_PREFIX_EXTRA
        while lo < len(index.vocab):
            tok = index.vocab[lo]
            if not tok.startswith(term):
                break
            if len(tok) <= max_len:
                exact.add(tok)
            lo += 1
    else:
        lo = bisect.bisect_left(index.vocab, term)
        while lo < len(index.vocab):
            tok = index.vocab[lo]
            if not tok.startswith(term):
                break
            exact.add(tok)
            lo += 1
        max_dist = 1 if tlen <= 7 else 2
        cands: list[str] = []
        if max_dist == 1:
            first_chars = {term[0], term[1]}
            for length in range(tlen - 1, tlen + 2):
                for ch in first_chars:
                    bucket = index.vocab_by_len_ch.get((length, ch))
                    if bucket:
                        cands.extend(bucket)
        else:
            for length in range(max(1, tlen - max_dist), tlen + max_dist + 1):
                bucket = index.vocab_by_len.get(length)
                if bucket:
                    cands.extend(bucket)
        if cands:
            dists = process.cdist(
                [term],
                cands,
                scorer=DamerauLevenshtein.distance,
                score_cutoff=max_dist,
                workers=1,
                dtype=np.uint8,
            )[0]
            for idx in np.flatnonzero(dists <= max_dist):
                tok = cands[int(idx)]
                if tok in exact:
                    continue
                if max_dist == 1 and tok[0] != term[0] and tok[:2] != term[1::-1]:
                    continue
                fuzzy.add(tok)
    return [index.postings[tok] for tok in exact], [index.postings[tok] for tok in fuzzy]


def _score_index(
    index: _TokenIndex,
    terms: list[str],
    n: int,
    allowed_mask: np.ndarray | None = None,
) -> np.ndarray:
    cov = np.zeros(n, np.float32)
    if not n or not terms:
        return cov
    exact_mask = np.zeros(n, bool)
    fuzzy_mask = np.zeros(n, bool)
    for term in terms:
        exact_arrs, fuzzy_arrs = _term_hits(index, term)
        if not exact_arrs and not fuzzy_arrs:
            continue
        if not fuzzy_arrs and len(exact_arrs) == 1:
            cov[exact_arrs[0]] += 1.0
            continue
        exact_mask.fill(False)
        for arr in exact_arrs:
            exact_mask[arr] = True
        if exact_arrs:
            cov += exact_mask
        if fuzzy_arrs:
            fuzzy_mask.fill(False)
            for arr in fuzzy_arrs:
                fuzzy_mask[arr] = True
            if exact_arrs:
                fuzzy_mask &= ~exact_mask
            cov += fuzzy_mask * FUZZY_TERM_WEIGHT
    if allowed_mask is not None:
        cov *= allowed_mask
    cov /= len(terms)
    return cov


def _weighted_z(s: np.ndarray, w: np.ndarray, idx: np.ndarray) -> np.ndarray:
    sm = s[idx]
    if len(idx) >= GROUP_MIN_ROWS:
        sub_s, sub_w = sm, w[idx]
    else:
        sub_s, sub_w = s, w
    wsum = float(sub_w.sum())
    mean = float(np.dot(sub_s, sub_w) / wsum) if wsum > 0 else 0.0
    var = float(np.dot((sub_s - mean) ** 2, sub_w) / wsum) if wsum > 0 else 0.0
    std = max(var**0.5, STD_FLOOR)
    return (sm - mean) / std


def _fetch_seg_texts(state: State, seg_indices: list[int]) -> dict[int, str]:
    if not seg_indices:
        return {}
    if state.seg_text:
        return {si: state.seg_text[si] for si in seg_indices if 0 <= si < len(state.seg_text)}
    if state.db_path is None or not len(state.seg_id) or not state.db_path.exists():
        return {}
    sid_to_si = {int(state.seg_id[si]): si for si in seg_indices if 0 <= si < len(state.seg_id)}
    if not sid_to_si:
        return {}
    placeholders = ",".join("?" for _ in sid_to_si)
    try:
        con = db.connect(state.db_path, readonly=True)
    except sqlite3.OperationalError:
        return {}
    try:
        rows = con.execute(
            f"SELECT id, text FROM segments WHERE id IN ({placeholders})",
            tuple(sid_to_si),
        ).fetchall()
    except sqlite3.OperationalError:
        return {}
    finally:
        con.close()
    return {sid_to_si[sid]: txt for sid, txt in rows if sid in sid_to_si}


def _make_snippet(raw_text: str, terms: list[str], max_len: int = SNIPPET_LEN) -> str:
    collapsed = " ".join(raw_text.split())
    if len(collapsed) <= max_len:
        return collapsed
    pos = -1
    if terms:
        for m in _WORD_SPAN.finditer(collapsed):
            tok = normalize(m.group(0))
            if not tok:
                continue
            for term in terms:
                tlen = len(term)
                if tlen <= 2:
                    hit = tok == term
                elif tlen <= SHORT_TERM_LEN:
                    hit = tok.startswith(term) and len(tok) <= tlen + SHORT_PREFIX_EXTRA
                else:
                    max_dist = 1 if tlen <= 7 else 2
                    hit = tok.startswith(term) or (
                        abs(len(tok) - tlen) <= max_dist
                        and (max_dist != 1 or tok[0] == term[0] or tok[:2] == term[1::-1])
                        and DamerauLevenshtein.distance(term, tok, score_cutoff=max_dist) <= max_dist
                    )
                if hit:
                    pos = m.start()
                    break
            if pos >= 0:
                break
    if pos <= 25:
        return collapsed[:max_len]
    start = max(0, pos - 25)
    sp = collapsed.find(" ", start, pos)
    if sp != -1 and sp - start <= 15:
        start = sp + 1
    end = start + max_len
    snippet = collapsed[start:end]
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(collapsed) else ""
    return f"{prefix}{snippet}{suffix}"


def is_searchable_query(q: str) -> bool:
    pq = parse_query(q)
    stripped = pq.text.strip()
    return not (len(pq.norm) < 2 and len(stripped) < 2 and stripped.isascii())


def _build_file_mask(
    state: State,
    kinds: frozenset[str] | None,
    root_id: int | None,
) -> np.ndarray | None:
    mask: np.ndarray | None = None
    if kinds:
        kind_ids = [_KIND_ID[k] for k in kinds if k in _KIND_ID]
        mask = np.isin(state.file_kind, kind_ids)
    if root_id is not None:
        r_mask = state.file_root == int(root_id)
        mask = r_mask if mask is None else (mask & r_mask)
    return mask


def _result_row(
    state: State,
    fi: int,
    seg: int,
    score: float,
    match_label: str,
    snippet: str,
) -> dict[str, Any]:
    path, kind, thumb = state.files[fi]
    fid = int(state.file_id[fi])
    rid_raw = int(state.file_root[fi])
    rid = None if rid_raw < 0 else rid_raw
    sid = int(state.seg_id[seg]) if (seg >= 0 and seg < len(state.seg_id)) else None
    return {
        "file_id": fid,
        "root_id": rid,
        "segment_id": sid,
        "path": path,
        "name": os.path.basename(path),
        "kind": kind,
        "score": round(score, 3),
        "match": match_label,
        "snippet": snippet,
        "t": state.seg_t[seg] if (seg >= 0 and seg < len(state.seg_t)) else None,
        "page": state.seg_page[seg] if (seg >= 0 and seg < len(state.seg_page)) else None,
        "thumb": thumb,
        "thumb_url": f"/v1/files/{fid}/thumb",
    }


def search(
    state: State,
    q: str,
    n: int = 10,
    min_score: float = 0.0,
    embed: Callable[[str], np.ndarray] | None = None,
    *,
    kinds: Sequence[str] | frozenset[str] | None = None,
    root_id: int | None = None,
    match: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"query": q, "semantic": False, "total_returned": 0, "results": []}
    match_filter = (match or "all").strip().lower()
    if match_filter not in ("all", "words", "meaning", "both"):
        raise ValueError(f"invalid match filter: {match!r}")

    pq = parse_query(q)
    stripped = pq.text.strip()
    if len(pq.norm) < 2 and (len(stripped) < 2 and stripped.isascii()):
        return out
    terms = pq.terms if len(pq.norm) >= 2 else []
    nf = len(state.files)
    if not nf:
        if embed is not None:
            try:
                embed(pq.text[:300])
                out["semantic"] = True
            except (EmbedError, EmbedServerDown):
                pass
        return out

    eff_kinds: frozenset[str] | None = None
    explicit_kinds = frozenset(k.strip().lower() for k in kinds if k and k.strip()) if kinds else frozenset()
    if explicit_kinds and pq.kinds:
        eff_kinds = explicit_kinds & pq.kinds
        if not eff_kinds:
            return out
    elif explicit_kinds:
        eff_kinds = explicit_kinds
    elif pq.kinds:
        eff_kinds = pq.kinds

    allowed_mask = _build_file_mask(state, eff_kinds, root_id)

    # Meaning
    fz = np.zeros(nf, np.float64)
    z: np.ndarray | None = None
    if embed is not None:
        try:
            qv = embed(pq.text[:300])
            out["semantic"] = True
        except (EmbedError, EmbedServerDown):
            qv = None
        if qv is not None and len(state.V):
            s = state.V @ qv
            z = np.empty_like(s)
            for idx in state.vec_groups:
                if len(idx):
                    z[idx] = _weighted_z(s, state.vec_weight, idx)
            if len(state.V) < GROUP_MIN_ROWS:
                fb = np.where(
                    s >= COS_FALLBACK_GATE,
                    Z_GATE + (s - COS_FALLBACK_GATE) * COS_FALLBACK_SCALE,
                    -np.inf,
                )
                z = np.maximum(z, fb.astype(np.float32))
            fz[state.vec_files] = (
                np.maximum.reduceat(z, state.vec_starts).astype(np.float64)
                - state.vec_file_penalty.astype(np.float64)
            )

    # Words (corpus tokens + filename stems)
    fc_seg = np.zeros(nf, np.float64)
    cov: np.ndarray | None = None
    if terms and state.corpus:
        corpus_allowed = allowed_mask[state.corpus_file] if allowed_mask is not None else None
        cov = _score_index(state.corpus_index, terms, len(state.corpus), allowed_mask=corpus_allowed)
        if len(terms) > 1 and len(pq.norm) >= PHRASE_MIN_LEN:
            cand_phrase = np.flatnonzero((cov > 0) & (cov < 1.0))
            if len(cand_phrase):
                cand_texts = [state.corpus[int(idx)] for idx in cand_phrase]
                scores = process.cdist(
                    [pq.norm],
                    cand_texts,
                    scorer=fuzz.partial_ratio,
                    score_cutoff=PHRASE_SCORE,
                    workers=1,
                    dtype=np.uint8,
                )[0]
                hit = cand_phrase[scores > 0]
                if len(hit):
                    cov[hit] = 1.0
        fc_seg[state.corpus_files] = np.maximum.reduceat(cov, state.corpus_starts).astype(np.float64)

    fc_stem = (
        _score_index(state.stem_index, terms, nf, allowed_mask=allowed_mask).astype(np.float64) * STEM_WEIGHT
        if terms
        else np.zeros(nf, np.float64)
    )
    fc_upper = np.maximum(fc_seg, fc_stem)

    if match_filter == "words":
        eligible = fc_upper >= COVERAGE_GATE
    elif match_filter == "meaning":
        eligible = fz >= Z_GATE
    elif match_filter == "both":
        eligible = (fz >= Z_GATE) & (fc_upper >= COVERAGE_GATE)
    else:
        eligible = (fz >= Z_GATE) | (fc_upper >= COVERAGE_GATE)

    if allowed_mask is not None:
        eligible &= allowed_mask
    cand_files = np.flatnonzero(eligible)
    if not len(cand_files) or n <= 0:
        return out

    upper = np.maximum(fz[cand_files], 0.0) + WORD_WEIGHT * (fc_upper[cand_files] ** 1.5)
    order = np.argsort(-upper, kind="stable")

    heap: list[tuple[float, int, int, bool, bool, bool]] = []
    top_exact = 0.0
    for pos in order:
        up = float(upper[pos])
        fi = int(cand_files[pos])
        if up < min_score:
            break
        if top_exact > 0.0 and up < TOP_CUT * top_exact:
            break
        if len(heap) >= n and (up < heap[0][0] or (up == heap[0][0] and fi > -heap[0][1])):
            break

        seg_z: dict[int, float] = {}
        if z is not None:
            vp = int(state.vec_file_pos[fi])
            if vp >= 0:
                pen = float(state.vec_file_penalty[vp])
                v0, v1 = int(state.vec_starts[vp]), int(state.vec_ends[vp])
                for k in range(v0, v1):
                    seg_z[int(state.vec_seg[k])] = float(z[k]) - pen

        seg_cov: dict[int, float] = {}
        if cov is not None:
            cp = int(state.corpus_file_pos[fi])
            if cp >= 0:
                c0, c1 = int(state.corpus_starts[cp]), int(state.corpus_ends[cp])
                for k in range(c0, c1):
                    val = float(cov[k])
                    if val > 0.0:
                        seg_cov[int(state.corpus_seg[k])] = val

        stem_c = float(fc_stem[fi])
        best_sc = -1.0
        best_seg = -1
        best_words = False
        best_meaning = False
        best_has_seg_text = False

        all_segs = sorted(seg_z.keys() | seg_cov.keys())
        for si in all_segs:
            sz = seg_z.get(si)
            sc_word = seg_cov.get(si, 0.0)
            eff_word = sc_word if sc_word >= stem_c else stem_c
            s_words = eff_word >= COVERAGE_GATE
            s_meaning = sz is not None and sz >= Z_GATE
            if not (s_words or s_meaning):
                continue
            seg_label = "both" if (s_words and s_meaning) else ("words" if s_words else "meaning")
            if match_filter != "all" and seg_label != match_filter:
                continue
            sc = (sz if (sz is not None and sz > 0.0) else 0.0) + WORD_WEIGHT * (eff_word**1.5)
            if sc > best_sc:
                best_sc = sc
                best_seg = si
                best_words = s_words
                best_meaning = s_meaning
                best_has_seg_text = sc_word >= COVERAGE_GATE

        if best_sc < 0.0 and stem_c >= COVERAGE_GATE and match_filter in ("all", "words"):
            best_sc = WORD_WEIGHT * (stem_c**1.5)
            best_words = True
            best_meaning = False
            best_has_seg_text = False

        if best_sc >= 0.0 and best_sc >= min_score:
            if best_sc > top_exact:
                top_exact = best_sc
            entry = (best_sc, -fi, best_seg, best_words, best_meaning, best_has_seg_text)
            if len(heap) < n:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

    if not heap:
        return out
    scored = sorted(heap, key=lambda r: (-r[0], -r[1]))
    top = scored[0][0]
    chosen = [row for row in scored if row[0] >= TOP_CUT * top and row[0] >= min_score]

    need_texts = [row[2] for row in chosen if row[5] and row[2] >= 0]
    raw_texts = _fetch_seg_texts(state, need_texts)

    results = []
    for sc, neg_fi, seg, words, meaning, has_seg_text in chosen:
        fi = -neg_fi
        raw = raw_texts.get(seg, "") if has_seg_text else ""
        label = "both" if words and meaning else "words" if words else "meaning"
        results.append(_result_row(state, fi, seg, sc, label, _make_snippet(raw, terms) if raw else ""))
    out["results"] = results
    out["total_returned"] = len(results)
    return out


def search_similar(
    state: State,
    file_id: int,
    *,
    segment_id: int | None = None,
    n: int = 30,
    kinds: Sequence[str] | frozenset[str] | None = None,
    root_id: int | None = None,
) -> dict[str, Any]:
    """Find files semantically similar to an indexed file or segment using stored vectors."""
    if not len(state.V):
        raise KeyError(f"no embedding vectors loaded for file {file_id}")

    src_fi_matches = np.flatnonzero(state.file_id == int(file_id))
    if not len(src_fi_matches):
        raise KeyError(f"file {file_id} not in search state")
    src_fi = int(src_fi_matches[0])

    vp = int(state.vec_file_pos[src_fi])
    if vp < 0:
        raise KeyError(f"file {file_id} has no embeddings")
    v0, v1 = int(state.vec_starts[vp]), int(state.vec_ends[vp])

    target_vec: np.ndarray | None = None
    if segment_id is not None:
        for k in range(v0, v1):
            si = int(state.vec_seg[k])
            if si < len(state.seg_id) and int(state.seg_id[si]) == int(segment_id):
                target_vec = state.V[k]
                break
        if target_vec is None:
            raise KeyError(f"segment {segment_id} not found for file {file_id}")
    else:
        sub = state.V[v0:v1]
        if len(sub) == 1:
            target_vec = sub[0]
        else:
            avg = sub.mean(axis=0, dtype=np.float32)
            norm = float(np.linalg.norm(avg))
            if norm <= 0.0:
                raise KeyError(f"degenerate embeddings for file {file_id}")
            target_vec = avg / norm

    eff_kinds = frozenset(k.strip().lower() for k in kinds if k and k.strip()) if kinds else None
    allowed_mask = _build_file_mask(state, eff_kinds, root_id)

    sims = state.V @ target_vec
    best_per_file: list[tuple[float, int, int]] = []
    for pos_idx, fi_val in enumerate(state.vec_files):
        fi = int(fi_val)
        if fi == src_fi:
            continue
        if allowed_mask is not None and not allowed_mask[fi]:
            continue
        s0, s1 = int(state.vec_starts[pos_idx]), int(state.vec_ends[pos_idx])
        rel_best = int(np.argmax(sims[s0:s1]))
        sc = float(sims[s0 + rel_best])
        if sc > 0.0:
            best_per_file.append((sc, fi, int(state.vec_seg[s0 + rel_best])))

    best_per_file.sort(key=lambda r: (-r[0], r[1]))
    chosen = best_per_file[: max(0, int(n))]
    results = [_result_row(state, fi, seg, sc, "meaning", "") for sc, fi, seg in chosen]
    return {
        "query": f"similar:{file_id}",
        "semantic": True,
        "source_file_id": int(file_id),
        "source_segment_id": segment_id,
        "total_returned": len(results),
        "results": results,
    }
