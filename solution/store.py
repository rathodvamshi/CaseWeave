"""SQLite FTS5 + Knowledge Graph persistent storage for 10,000+ ticket scale."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

DEFAULT_DB = Path("index/sources.db")


def save_sqlite(docs: list, graph, db_path: Path = DEFAULT_DB) -> None:
    """Persist documents, FTS5 BM25 index, and KnowledgeGraph edges atomically."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(tmp_path)
    try:
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE sources (
                idx INTEGER PRIMARY KEY,
                id TEXT NOT NULL,
                module TEXT NOT NULL,
                symptom TEXT NOT NULL,
                context TEXT NOT NULL,
                role TEXT NOT NULL,
                summary TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                cause TEXT NOT NULL,
                keys_json TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE VIRTUAL TABLE sources_fts USING fts5(
                symptom, context, cause, content='sources', content_rowid='idx',
                tokenize='porter unicode61'
            )
        """)
        cur.execute("""
            CREATE TABLE graph_edges (
                src TEXT NOT NULL,
                dst TEXT NOT NULL,
                weight REAL NOT NULL,
                PRIMARY KEY (src, dst)
            )
        """)

        cur.executemany(
            "INSERT INTO sources VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    i, d.id, d.module, d.symptom, d.context, d.role,
                    d.summary, json.dumps(d.steps, ensure_ascii=False),
                    d.cause, json.dumps(list(d.keys), ensure_ascii=False),
                )
                for i, d in enumerate(docs)
            ],
        )
        cur.execute("INSERT INTO sources_fts(sources_fts) VALUES('rebuild')")

        edge_rows = [
            (src, dst, float(w))
            for src, neighbors in graph.cooccur.items()
            for dst, w in neighbors.items()
        ]
        cur.executemany("INSERT INTO graph_edges VALUES (?, ?, ?)", edge_rows)
        conn.commit()
    finally:
        conn.close()

    tmp_path.replace(db_path)


def fts_search(tokens: list[str], db_path: Path = DEFAULT_DB, limit: int = 20) -> list[tuple[int, float]]:
    """Query SQLite FTS5 with BM25 ranking in O(log N) without loading full text."""
    clean_tokens = [t for t in tokens if t.isalnum() and len(t) >= 2][:20]
    if not clean_tokens or not db_path.exists():
        return []
    query = " OR ".join(f'"{t}"' for t in dict.fromkeys(clean_tokens))
    conn = sqlite3.connect(db_path)
    try:
        rows = conn.execute(
            "SELECT rowid, bm25(sources_fts) AS rank FROM sources_fts "
            "WHERE sources_fts MATCH ? ORDER BY rank LIMIT ?",
            (query, limit),
        ).fetchall()
        # FTS5 bm25() is negative (more negative = better match); convert to positive score.
        return [(int(rowid), max(0.0, -float(rank))) for rowid, rank in rows]
    finally:
        conn.close()
