#!/usr/bin/env python
"""memindex — local, lightweight semantic memory over Hermes' own session history.

SQLite (docs + FTS5) + sqlite-vec + a 30 MB int8 ONNX embedding model.
No daemon, no Postgres, no LLM calls, no network at query time.

  memindex.py index [--full] [--limit N] [--roles user,assistant]
  memindex.py search "query" [-k 8] [--role user] [--days 30] [--session ID]
  memindex.py stats
  memindex.py sessions [-n 20]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

HERMES_HOME = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
STATE_DB = HERMES_HOME / "state.db"
INDEX_DB = HERMES_HOME / "memindex" / "index.db"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIM = 384
CHUNK_CHARS = 900
MIN_CHUNK = 40
BATCH = int(os.environ.get("MEMINDEX_BATCH", "32"))
THREADS = int(os.environ.get("MEMINDEX_THREADS", "2"))
MAX_TOKENS = int(os.environ.get("MEMINDEX_MAX_TOKENS", "256"))

_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(MODEL_NAME, threads=THREADS, max_length=MAX_TOKENS)
    return _embedder


def open_index() -> sqlite3.Connection:
    import sqlite_vec

    INDEX_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(INDEX_DB, timeout=30)
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.executescript(
        f"""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE IF NOT EXISTS docs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            msg_id INTEGER NOT NULL,
            session_id TEXT,
            role TEXT,
            ts REAL,
            seq INTEGER NOT NULL DEFAULT 0,
            text TEXT NOT NULL
        );
        CREATE UNIQUE INDEX IF NOT EXISTS docs_msgseq ON docs(msg_id, seq);
        CREATE INDEX IF NOT EXISTS docs_ts ON docs(ts);
        CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(text);
        CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0(embedding float[{DIM}]);
        """
    )
    db.execute("INSERT OR IGNORE INTO meta(key,value) VALUES('model',?)", (MODEL_NAME,))
    db.execute("INSERT OR IGNORE INTO meta(key,value) VALUES('dim',?)", (str(DIM),))
    return db


def open_state() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{STATE_DB}?mode=ro", uri=True)


def session_titles(ids: list[str]) -> dict[str, str]:
    """Titles live in state.db, not in the index."""
    ids = [i for i in dict.fromkeys(ids) if i]
    if not ids:
        return {}
    out: dict[str, str] = {}
    try:
        st = open_state()
        ph = ",".join("?" * len(ids))
        for sid, title, name in st.execute(
            f"SELECT id, title, display_name FROM sessions WHERE id IN ({ph})", ids
        ):
            out[sid] = (title or name or "").strip()
        st.close()
    except sqlite3.Error:
        pass
    return out


def chunk_text(text: str) -> list[str]:
    """Paragraph-aware split; long paragraphs hard-split on sentence boundaries."""
    text = (text or "").strip()
    if len(text) < MIN_CHUNK:
        return []
    out: list[str] = []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    buf = ""
    for para in paras:
        if len(para) > CHUNK_CHARS:
            if buf:
                out.append(buf)
                buf = ""
            # hard split long block on sentence/space boundaries
            rest = para
            while len(rest) > CHUNK_CHARS:
                cut = rest.rfind(". ", 0, CHUNK_CHARS)
                if cut < CHUNK_CHARS // 2:
                    cut = rest.rfind(" ", 0, CHUNK_CHARS)
                if cut < CHUNK_CHARS // 2:
                    cut = CHUNK_CHARS
                out.append(rest[:cut].strip())
                rest = rest[cut:].lstrip()
            if rest.strip():
                buf = rest.strip()
            continue
        if len(buf) + len(para) + 2 <= CHUNK_CHARS:
            buf = f"{buf}\n\n{para}" if buf else para
        else:
            if buf:
                out.append(buf)
            buf = para
    if buf:
        out.append(buf)
    return [c for c in out if len(c) >= MIN_CHUNK]


def cmd_index(args: argparse.Namespace) -> int:
    db = open_index()
    if args.full:
        for t in ("docs", "docs_fts", "vec_chunks"):
            db.execute(f"DELETE FROM {t}")
        db.execute("DELETE FROM meta WHERE key='last_msg_id'")
        db.commit()
        start = 0
    else:
        row = db.execute("SELECT value FROM meta WHERE key='last_msg_id'").fetchone()
        start = int(row[0]) if row else 0

    roles = [r.strip() for r in args.roles.split(",") if r.strip()]
    qmarks = ",".join("?" * len(roles))
    sql = (
        f"SELECT id, session_id, role, content, timestamp FROM messages "
        f"WHERE id > ? AND role IN ({qmarks}) AND content IS NOT NULL AND length(content) >= ? "
        f"ORDER BY id"
    )
    if args.limit:
        sql += f" LIMIT {int(args.limit)}"

    state = open_state()
    rows = state.execute(sql, (start, *roles, MIN_CHUNK)).fetchall()
    total = len(rows)
    if not total:
        print(f"nothing new (last_msg_id={start})")
        return 0
    print(f"indexing {total} messages after msg_id {start} …", flush=True)

    done_msgs = 0
    chunks_done = 0
    t0 = time.time()
    batch_docs: list[tuple] = []
    last_id = start

    def flush() -> None:
        nonlocal chunks_done, batch_docs
        if not batch_docs:
            return
        texts = [d[5] for d in batch_docs]
        vecs = list(embedder().passage_embed(texts))
        from sqlite_vec import serialize_float32

        for doc, vec in zip(batch_docs, vecs):
            cur = db.execute(
                "INSERT OR IGNORE INTO docs(msg_id,session_id,role,ts,seq,text) VALUES(?,?,?,?,?,?)",
                (doc[0], doc[1], doc[2], doc[3], doc[4], doc[5]),
            )
            if cur.rowcount == 0:
                continue
            rid = cur.lastrowid
            db.execute("INSERT INTO docs_fts(rowid,text) VALUES(?,?)", (rid, doc[5]))
            db.execute(
                "INSERT INTO vec_chunks(rowid,embedding) VALUES(?,?)",
                (rid, serialize_float32(vec)),
            )
            chunks_done += 1
        db.commit()
        batch_docs = []

    budget_hit = False
    for msg_id, session_id, role, content, ts in rows:
        if args.budget and done_msgs >= args.budget:
            budget_hit = True
            break
        last_id = max(last_id, msg_id)
        for seq, chunk in enumerate(chunk_text(content)):
            batch_docs.append((msg_id, session_id, role, ts, seq, chunk))
        done_msgs += 1
        if len(batch_docs) >= BATCH:
            flush()
            db.execute(
                "INSERT INTO meta(key,value) VALUES('last_msg_id',?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(last_id),),
            )
            db.commit()
            el = time.time() - t0
            print(
                f"  {done_msgs}/{total} msgs · {chunks_done} chunks · {el:.0f}s "
                f"({chunks_done / el:.0f} chunks/s)",
                flush=True,
            )
    flush()
    db.execute(
        "INSERT INTO meta(key,value) VALUES('last_msg_id',?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(last_id),),
    )
    db.execute(
        "INSERT INTO meta(key,value) VALUES('last_indexed_at',?) "
        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (str(time.time()),),
    )
    db.commit()
    if budget_hit:
        print(f"budget reached: {done_msgs} msgs, {chunks_done} chunks in "
              f"{time.time() - t0:.0f}s (resumable, last_msg_id={last_id})")
    else:
        print(f"done: {done_msgs} msgs, {chunks_done} chunks in {time.time() - t0:.0f}s")
    return 0


def _fts_query(q: str) -> str:
    terms = [t for t in re.findall(r"[\w']+", q) if len(t) > 2]
    if not terms:
        return ""
    return " OR ".join(f'"{t}"' for t in terms[:12])


def cmd_search(args: argparse.Namespace) -> int:
    db = open_index()
    k = args.k
    pool = max(k * 5, 20)
    from sqlite_vec import serialize_float32

    qvec = list(embedder().query_embed([args.query]))[0]

    where = []
    params: list = []
    if args.role:
        where.append("d.role = ?")
        params.append(args.role)
    if args.days:
        where.append("d.ts >= ?")
        params.append(time.time() - args.days * 86400)
    if args.session:
        where.append("d.session_id = ?")
        params.append(args.session)
    filt = (" AND " + " AND ".join(where)) if where else ""

    vec_rows = db.execute(
        f"""SELECT v.rowid, v.distance FROM vec_chunks v
            JOIN docs d ON d.id = v.rowid
            WHERE v.embedding MATCH ? AND k = ?{filt}
            ORDER BY v.distance""",
        (serialize_float32(qvec), pool, *params),
    ).fetchall()

    fts_rows: list[tuple[int, float]] = []
    fq = _fts_query(args.query)
    if fq:
        fts_rows = db.execute(
            f"""SELECT f.rowid, bm25(docs_fts) FROM docs_fts f
                JOIN docs d ON d.id = f.rowid
                WHERE docs_fts MATCH ?{filt}
                ORDER BY 2 LIMIT ?""",
            (fq, *params, pool),
        ).fetchall()

    scores: dict[int, float] = {}
    for rank, (rid, _dist) in enumerate(vec_rows):
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (60 + rank)
    for rank, (rid, _bm) in enumerate(fts_rows):
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (60 + rank)

    top = sorted(scores.items(), key=lambda kv: -kv[1])[:k]
    if not top:
        print("no matches")
        return 1

    ids = [rid for rid, _ in top]
    ph = ",".join("?" * len(ids))
    info = {
        r[0]: r
        for r in db.execute(
            f"""SELECT id, role, ts, session_id, text FROM docs WHERE id IN ({ph})""",
            ids,
        )
    }
    titles = session_titles([info[rid][3] for rid in ids if rid in info])
    for rid, score in top:
        row = info.get(rid)
        if not row:
            continue
        _, role, ts, session_id, text = row
        title = titles.get(session_id, "")
        day = time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "?"
        snippet = re.sub(r"\s+", " ", text)[: args.chars]
        print(f"\n[{score:.4f}] {day} · {role} · {title or session_id[:12]}")
        print(f"  {snippet}")
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    """Machine-readable search for the pre_llm_call auto-recall hook.

    Same hybrid ranking as ``search``, plus the raw vector distance (embeddings are
    unit-norm, so cosine similarity = 1 - d^2/2) so the caller can drop weak hits.
    Emits one JSON object on stdout.
    """
    q = re.sub(r"\s+", " ", args.query).strip()[: args.qchars]
    if not q:
        print(json.dumps({"query": "", "hits": [], "error": "empty query"}))
        return 1
    db = open_index()
    pool = max(args.k * 5, 20)
    from sqlite_vec import serialize_float32

    qvec = list(embedder().query_embed([q]))[0]

    where, params = [], []
    if args.exclude_session:
        where.append("d.session_id != ?")
        params.append(args.exclude_session)
    filt = (" AND " + " AND ".join(where)) if where else ""

    vec_rows = db.execute(
        f"""SELECT v.rowid, v.distance FROM vec_chunks v
            JOIN docs d ON d.id = v.rowid
            WHERE v.embedding MATCH ? AND k = ?{filt}
            ORDER BY v.distance""",
        (serialize_float32(qvec), pool, *params),
    ).fetchall()
    dist = {rid: d for rid, d in vec_rows}

    fts_rows: list[tuple[int, float]] = []
    fq = _fts_query(q)
    if fq:
        fts_rows = db.execute(
            f"""SELECT f.rowid, bm25(docs_fts) FROM docs_fts f
                JOIN docs d ON d.id = f.rowid
                WHERE docs_fts MATCH ?{filt}
                ORDER BY 2 LIMIT ?""",
            (fq, *params, pool),
        ).fetchall()

    scores: dict[int, float] = {}
    for rank, (rid, _d) in enumerate(vec_rows):
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (60 + rank)
    for rank, (rid, _bm) in enumerate(fts_rows):
        scores[rid] = scores.get(rid, 0.0) + 1.0 / (60 + rank)

    kept: list[dict] = []
    dropped_far = 0
    for rid, score in sorted(scores.items(), key=lambda kv: -kv[1]):
        d = dist.get(rid)
        sim = (1.0 - d * d / 2.0) if d is not None else None
        if args.min_sim > 0 and sim is not None and sim < args.min_sim:
            dropped_far += 1
            continue
        kept.append({"id": rid, "score": round(score, 4),
                     "dist": None if d is None else round(d, 4),
                     "sim": None if sim is None else round(sim, 4)})
        if len(kept) >= args.k * 2:
            break

    hits: list[dict] = []
    if kept:
        ids = [k["id"] for k in kept]
        ph = ",".join("?" * len(ids))
        info = {
            r[0]: r
            for r in db.execute(
                f"SELECT id, role, ts, session_id, text FROM docs WHERE id IN ({ph})", ids
            )
        }
        titles = session_titles([info[i][3] for i in ids if i in info])
        seen: set[str] = set()
        for k in kept:
            row = info.get(k["id"])
            if not row:
                continue
            _, role, ts, session_id, text = row
            norm = re.sub(r"\s+", " ", text).strip()
            fingerprint = norm[:150].lower()  # same passage indexed twice (e.g. mirrored sessions)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            k["day"] = time.strftime("%Y-%m-%d", time.localtime(ts)) if ts else "?"
            k["role"] = role
            k["title"] = titles.get(session_id, "")
            k["snippet"] = norm[: args.chars]
            hits.append(k)
            if len(hits) >= args.k:
                break

    print(json.dumps({"query": q, "hits": hits, "dropped_far": dropped_far,
                      "vec": len(vec_rows), "fts": len(fts_rows)}, ensure_ascii=False))
    return 0 if hits else 1


def cmd_autorecall_report(args: argparse.Namespace) -> int:
    """Summarise the auto-recall hook log (one JSON line per turn)."""
    log_path = HERMES_HOME / "memindex" / "autorecall.jsonl"
    if not log_path.exists():
        print("no auto-recall log yet at %s" % log_path)
        return 1
    since = time.time() - args.days * 86400 if args.days else 0.0
    rows: list[dict] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        ts = r.get("ts_epoch")
        if since and (not ts or ts < since):
            continue
        rows.append(r)
    if not rows:
        print("no turns logged in the last %s days" % args.days)
        return 0

    fired = [r for r in rows if r.get("fired")]
    by_gate: dict[str, int] = {}
    for r in rows:
        g = r.get("gate") or "?"
        by_gate[g] = by_gate.get(g, 0) + 1
    mss = sorted(r.get("ms", 0) for r in fired)
    p50 = mss[len(mss) // 2] if mss else 0
    hits_total = sum(len(r.get("hits") or []) for r in fired)
    empty = sum(1 for r in fired if not r.get("hits"))
    chars = [r.get("chars", 0) for r in fired if r.get("chars")]
    dropped = sum(r.get("dropped_far", 0) for r in fired)
    print(f"window      last {args.days:g}d · {rows[0]['ts']} → {rows[-1]['ts']}")
    print(f"turns       {len(rows)}  fired {len(fired)} ({100*len(fired)/len(rows):.0f}%)"
          f" · empty-result fires {empty}")
    print(f"gates       " + ", ".join(f"{k}={v}" for k, v in sorted(by_gate.items(), key=lambda kv: -kv[1])))
    print(f"hits        {hits_total} ({hits_total/max(len(fired),1):.1f}/fire), {dropped} dropped below min-sim")
    print(f"latency     p50 {p50} ms · max {mss[-1] if mss else 0} ms")
    if chars:
        print(f"injected    avg {sum(chars)//len(chars)} chars, max {max(chars)}")
    print(f"log         {log_path} ({log_path.stat().st_size/1024:.0f} KB)")
    if args.list:
        print(f"\n--- last {args.list} fired ---")
        for r in fired[-args.list:]:
            hits = r.get("hits") or []
            print(f"\n{r['ts']} · {r.get('platform','')} · {r.get('session','')} · gate={r.get('gate')} · {r.get('ms','?')}ms")
            print(f"  q: {r.get('prompt','')[:110]}")
            for h in hits:
                print(f"  - {h.get('day')} {h.get('role')} [{h.get('sim')}] {h.get('title','')[:40]}: {h.get('snippet','')[:70]}")
            if not hits:
                print("  (no hits)")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    db = open_index()
    docs = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
    chunks = db.execute("SELECT COUNT(*) FROM docs_fts").fetchone()[0]
    meta = dict(db.execute("SELECT key,value FROM meta").fetchall())
    size = INDEX_DB.stat().st_size / 1e6 if INDEX_DB.exists() else 0
    print(f"index     {INDEX_DB}  ({size:.1f} MB)")
    print(f"docs      {docs}")
    print(f"chunks    {chunks}")
    print(f"model     {meta.get('model')} dim={meta.get('dim')}")
    print(f"last msg  {meta.get('last_msg_id')}")
    last = meta.get("last_indexed_at")
    if last:
        print(f"indexed   {time.strftime('%Y-%m-%d %H:%M', time.localtime(float(last)))}")
    st_size = STATE_DB.stat().st_size / 1e6 if STATE_DB.exists() else 0
    print(f"state.db  {st_size:.0f} MB")
    return 0


def cmd_sessions(args: argparse.Namespace) -> int:
    db = open_index()
    rows = db.execute(
        """SELECT session_id, COUNT(*) chunks, MIN(ts), MAX(ts)
           FROM docs GROUP BY session_id ORDER BY MAX(ts) DESC LIMIT ?""",
        (args.n,),
    ).fetchall()
    titles = session_titles([r[0] for r in rows])
    for sid, chunks, t0, t1 in rows:
        title = titles.get(sid, "")
        day = time.strftime("%Y-%m-%d", time.localtime(t1)) if t1 else "?"
        print(f"{day}  {chunks:5d} chunks  {title or sid[:16]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="local semantic memory over Hermes sessions")
    sub = ap.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="index new messages")
    pi.add_argument("--full", action="store_true", help="wipe and rebuild")
    pi.add_argument("--limit", type=int, default=0)
    pi.add_argument("--budget", type=int, default=0,
                    help="stop after N messages in this process (0 = no cap)")
    pi.add_argument("--roles", default="user,assistant")
    pi.set_defaults(func=cmd_index)

    ps = sub.add_parser("search", help="hybrid vector + keyword search")
    ps.add_argument("query")
    ps.add_argument("-k", type=int, default=8)
    ps.add_argument("--role")
    ps.add_argument("--days", type=float)
    ps.add_argument("--session")
    ps.add_argument("--chars", type=int, default=400,
                    help="snippet width (use 160-200 to keep context lean)")
    ps.set_defaults(func=cmd_search)

    sub.add_parser("stats", help="index size and coverage").set_defaults(func=cmd_stats)
    pr = sub.add_parser("recall", help="JSON search with similarity floor (auto-recall hook)")
    pr.add_argument("query")
    pr.add_argument("--k", type=int, default=3)
    pr.add_argument("--chars", type=int, default=220, help="snippet width")
    pr.add_argument("--qchars", type=int, default=500, help="query truncation")
    pr.add_argument("--min-sim", type=float, default=0.70, help="drop hits below this cosine sim")
    pr.add_argument("--exclude-session", help="skip chunks from this session id")
    pr.add_argument("--json", action="store_true", help="(always JSON; kept for clarity)")
    pr.set_defaults(func=cmd_recall)

    par = sub.add_parser("autorecall-report", help="summarise the auto-recall hook log")
    par.add_argument("--days", type=float, default=7)
    par.add_argument("--list", type=int, default=10, help="show the last N fired turns")
    par.set_defaults(func=cmd_autorecall_report)
    pss = sub.add_parser("sessions", help="sessions in the index")
    pss.add_argument("-n", type=int, default=20)
    pss.set_defaults(func=cmd_sessions)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
