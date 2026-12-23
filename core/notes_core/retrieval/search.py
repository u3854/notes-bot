"""Unified hybrid search index: FTS5 BM25 + dense vectors + RRF + filters."""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import struct

from pydantic import BaseModel, Field

from notes_core.db import Database
from notes_core.models import EntityType, format_iso_utc, parse_iso_utc
from notes_core.retrieval.embeddings import EmbeddingProvider, NullEmbeddingProvider

logger = logging.getLogger(__name__)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
RRF_K = 60.0


class SearchResult(BaseModel):
    entity_type: EntityType
    entity_id: str
    pointer: str
    title: str
    snippet: str
    shelf_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    temporal_at: str | None = None
    score: float
    vector_score: float | None = None
    keyword_overlap: float = 0.0
    matched_by: list[str] = Field(default_factory=list)


def _pack_f32(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _unpack_f32(blob: bytes, dim: int) -> list[float]:
    return list(struct.unpack(f"<{dim}f", blob))


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _build_fts_query(raw_query: str) -> str:
    tokens = _FTS_TOKEN_RE.findall(raw_query.strip())
    if not tokens:
        return ""
    # Prefix-enabled OR query keeps recall high while BM25 boosts exact multi-term matches
    return " OR ".join(f'"{tok}"*' for tok in tokens[:16])


def token_jaccard_similarity(text_a: str, text_b: str) -> float:
    """Compute token-set Jaccard overlap in [0.0, 1.0] using alphanumeric lowercase tokens."""
    tokens_a = {t.lower() for t in _FTS_TOKEN_RE.findall(text_a) if len(t) > 1}
    tokens_b = {t.lower() for t in _FTS_TOKEN_RE.findall(text_b) if len(t) > 1}
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


class SearchIndex:
    """Indexes all 4 primitives and executes hybrid FTS5 + dense vector search."""

    def __init__(self, db: Database, embedding_provider: EmbeddingProvider | None = None) -> None:
        self.db = db
        self.embedding_provider: EmbeddingProvider = embedding_provider or NullEmbeddingProvider()

    def set_embedding_provider(self, provider: EmbeddingProvider) -> None:
        self.embedding_provider = provider

    def upsert_document(
        self,
        *,
        entity_type: EntityType,
        entity_id: str,
        pointer: str,
        title: str,
        content: str,
        shelf_id: str | None = None,
        tags: list[str] | None = None,
        temporal_at: str | None = None,
    ) -> None:
        clean_tags = [t.strip().lower() for t in (tags or []) if t.strip()]
        tags_text = " ".join(clean_tags)
        tags_json = json.dumps(clean_tags)

        # Compute embedding before acquiring write lock (provider may do HTTP/ONNX work)
        vector: list[float] | None = None
        emb_model: str | None = None
        if self.embedding_provider.enabled:
            try:
                text_to_embed = f"{title}\n{content}\n{tags_text}".strip()
                vecs = self.embedding_provider.embed([text_to_embed])
                if vecs and vecs[0]:
                    vector = vecs[0]
                    emb_model = self.embedding_provider.model_name
            except Exception as exc:
                logger.warning(
                    "Embedding generation failed for %s (%s); indexing FTS only.", pointer, exc
                )

        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT doc_id, pointer, title, content, tags_json, tags_text FROM search_docs "
                "WHERE entity_type = ? AND entity_id = ?",
                (entity_type, entity_id),
            ).fetchone()
            if existing:
                old_tags = existing["tags_text"] or " ".join(
                    json.loads(existing["tags_json"] or "[]")
                )
                self._fts_delete(
                    conn,
                    existing["doc_id"],
                    existing["pointer"],
                    existing["title"],
                    existing["content"],
                    old_tags,
                )
                conn.execute(
                    """
                    UPDATE search_docs
                    SET pointer = ?, shelf_id = ?, tags_json = ?, tags_text = ?, temporal_at = ?,
                        title = ?, content = ?, embedding_model = ?
                    WHERE doc_id = ?
                    """,
                    (
                        pointer,
                        shelf_id,
                        tags_json,
                        tags_text,
                        temporal_at,
                        title,
                        content,
                        emb_model,
                        existing["doc_id"],
                    ),
                )
                doc_id = int(existing["doc_id"])
            else:
                cur = conn.execute(
                    """
                    INSERT INTO search_docs (
                        entity_type, entity_id, pointer, shelf_id, tags_json, tags_text,
                        temporal_at, title, content, embedding_model
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entity_type,
                        entity_id,
                        pointer,
                        shelf_id,
                        tags_json,
                        tags_text,
                        temporal_at,
                        title,
                        content,
                        emb_model,
                    ),
                )
                assert cur.lastrowid is not None
                doc_id = int(cur.lastrowid)

            self._fts_insert(conn, doc_id, pointer, title, content, tags_text)

            if vector is not None and emb_model is not None:
                blob = _pack_f32(vector)
                conn.execute(
                    """
                    INSERT INTO search_embeddings (doc_id, model, dim, vector)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        model = excluded.model,
                        dim = excluded.dim,
                        vector = excluded.vector
                    """,
                    (doc_id, emb_model, len(vector), blob),
                )
                if self.db.vec_enabled:
                    try:
                        # Ensure vec table outside/inside lock safely
                        self._upsert_vec_row(conn, doc_id, vector)
                    except Exception as exc:
                        logger.warning(
                            "sqlite-vec upsert failed (%s); cosine table stays active.", exc
                        )

    def remove_document(self, entity_type: EntityType, entity_id: str) -> None:
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT doc_id, pointer, title, content, tags_json, tags_text FROM search_docs "
                "WHERE entity_type = ? AND entity_id = ?",
                (entity_type, entity_id),
            ).fetchone()
            if not existing:
                return
            old_tags = existing["tags_text"] or " ".join(
                json.loads(existing["tags_json"] or "[]")
            )
            self._fts_delete(
                conn,
                existing["doc_id"],
                existing["pointer"],
                existing["title"],
                existing["content"],
                old_tags,
            )
            conn.execute("DELETE FROM search_embeddings WHERE doc_id = ?", (existing["doc_id"],))
            if self.db.vec_enabled and self.db.vec_dim is not None:
                try:
                    conn.execute(
                        "DELETE FROM search_docs_vec WHERE doc_id = ?",
                        (existing["doc_id"],),
                    )
                except Exception:
                    pass
            conn.execute("DELETE FROM search_docs WHERE doc_id = ?", (existing["doc_id"],))

    def search(
        self,
        query: str,
        *,
        entity_types: list[EntityType] | None = None,
        shelf_id: str | None = None,
        tags: list[str] | None = None,
        after: str | None = None,
        before: str | None = None,
        limit: int = 10,
        min_vector_score: float = 0.0,
    ) -> list[SearchResult]:
        clean_query = query.strip()
        after_iso = format_iso_utc(parse_iso_utc(after)) if after else None
        before_iso = format_iso_utc(parse_iso_utc(before)) if before else None
        required_tags = {t.strip().lower() for t in (tags or []) if t.strip()}

        candidate_limit = max(limit * 4, 30)
        fts_hits: list[int] = []
        vec_hits: list[int] = []

        # 1. Compute query embedding (if enabled & query present)
        query_vec: list[float] | None = None
        if clean_query and self.embedding_provider.enabled:
            try:
                vecs = self.embedding_provider.embed([clean_query])
                if vecs and vecs[0]:
                    query_vec = vecs[0]
            except Exception as exc:
                logger.warning("Query embedding failed (%s); falling back to FTS5 only.", exc)

        with self.db.connection() as conn:
            # Pure metadata/temporal browse when query is empty
            if not clean_query:
                rows = self._fetch_filtered_docs(
                    conn,
                    entity_types=entity_types,
                    shelf_id=shelf_id,
                    after_iso=after_iso,
                    before_iso=before_iso,
                )
                results: list[SearchResult] = []
                for row in rows:
                    row_tags = json.loads(row["tags_json"] or "[]")
                    if required_tags and not required_tags.issubset(set(row_tags)):
                        continue
                    results.append(
                        self._row_to_result(row, row_tags, score=1.0, matched_by=["filter"])
                    )
                results.sort(key=lambda r: r.temporal_at or "", reverse=True)
                return results[:limit]

            # 2. FTS5 BM25 ranking
            fts_q = _build_fts_query(clean_query)
            if fts_q:
                try:
                    rows = conn.execute(
                        """
                        SELECT rowid AS doc_id, bm25(search_docs_fts, 2.0, 1.5, 1.0, 1.2) AS rank
                        FROM search_docs_fts
                        WHERE search_docs_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT ?
                        """,
                        (fts_q, candidate_limit),
                    ).fetchall()
                    fts_hits = [int(r["doc_id"]) for r in rows]
                except sqlite3.OperationalError as exc:
                    logger.warning("FTS5 query failed for %r: %s", fts_q, exc)

            # 3. Dense vector ranking (sqlite-vec when active, else cosine over search_embeddings)
            if query_vec is not None:
                vec_hits = self._vector_search(
                    conn, query_vec, candidate_limit, min_score=min_vector_score
                )

            # 4. Reciprocal Rank Fusion (RRF)
            rrf_scores: dict[int, float] = {}
            matched_sources: dict[int, list[str]] = {}
            for rank, doc_id in enumerate(fts_hits, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
                matched_sources.setdefault(doc_id, []).append("keyword")
            for rank, doc_id in enumerate(vec_hits, start=1):
                rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (RRF_K + rank)
                matched_sources.setdefault(doc_id, []).append("semantic")

            if not rrf_scores:
                return []

            placeholders = ",".join("?" for _ in rrf_scores)
            doc_rows = conn.execute(
                f"SELECT * FROM search_docs WHERE doc_id IN ({placeholders})",
                list(rrf_scores.keys()),
            ).fetchall()

            # Compute exact cosine similarities for matched docs when embeddings are enabled
            cosine_by_doc: dict[int, float] = {}
            if query_vec is not None and doc_rows:
                dim = len(query_vec)
                emb_rows = conn.execute(
                    f"SELECT doc_id, dim, vector FROM search_embeddings "
                    f"WHERE doc_id IN ({placeholders}) AND dim = ?",
                    [*rrf_scores.keys(), dim],
                ).fetchall()
                for er in emb_rows:
                    vec = _unpack_f32(er["vector"], int(er["dim"]))
                    cosine_by_doc[int(er["doc_id"])] = round(
                        _cosine_similarity(query_vec, vec), 4
                    )

            results = []
            for row in doc_rows:
                if entity_types and row["entity_type"] not in entity_types:
                    continue
                if shelf_id and row["shelf_id"] != shelf_id:
                    continue
                if after_iso and (not row["temporal_at"] or row["temporal_at"] < after_iso):
                    continue
                if before_iso and (not row["temporal_at"] or row["temporal_at"] > before_iso):
                    continue
                row_tags = json.loads(row["tags_json"] or "[]")
                if required_tags and not required_tags.issubset(set(row_tags)):
                    continue
                doc_id = int(row["doc_id"])
                kw_overlap = round(
                    token_jaccard_similarity(
                        clean_query, f"{row['title']} {row['content'] or ''}"
                    ),
                    4,
                )
                results.append(
                    self._row_to_result(
                        row,
                        row_tags,
                        score=round(rrf_scores[doc_id], 6),
                        vector_score=cosine_by_doc.get(doc_id),
                        keyword_overlap=kw_overlap,
                        matched_by=matched_sources[doc_id],
                    )
                )

            results.sort(key=lambda r: r.score, reverse=True)
            return results[:limit]

    def _vector_search(
        self,
        conn: sqlite3.Connection,
        query_vec: list[float],
        limit: int,
        *,
        min_score: float = 0.0,
    ) -> list[int]:
        dim = len(query_vec)
        if self.db.vec_enabled and self.db.vec_dim == dim and min_score <= 0.0:
            try:
                rows = conn.execute(
                    """
                    SELECT doc_id, distance
                    FROM search_docs_vec
                    WHERE embedding MATCH ? AND k = ?
                    ORDER BY distance ASC
                    """,
                    (_pack_f32(query_vec), limit),
                ).fetchall()
                return [int(r["doc_id"]) for r in rows]
            except Exception as exc:
                logger.warning("sqlite-vec query failed (%s); using cosine fallback.", exc)

        # Exact cosine scan over stored float32 blobs (applies min_score floor cleanly)
        rows = conn.execute(
            "SELECT doc_id, dim, vector FROM search_embeddings WHERE dim = ?",
            (dim,),
        ).fetchall()
        scored: list[tuple[float, int]] = []
        floor = min_score if min_score > 0.0 else 0.0
        for r in rows:
            vec = _unpack_f32(r["vector"], int(r["dim"]))
            sim = _cosine_similarity(query_vec, vec)
            if (min_score > 0.0 and sim >= floor) or (min_score <= 0.0 and sim > 0.0):
                scored.append((sim, int(r["doc_id"])))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc_id for _, doc_id in scored[:limit]]

    def _upsert_vec_row(
        self, conn: sqlite3.Connection, doc_id: int, vector: list[float]
    ) -> None:
        dim = len(vector)
        if self.db.vec_dim != dim:
            if self.db.vec_dim is not None:
                conn.execute("DROP TABLE IF EXISTS search_docs_vec")
            conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS search_docs_vec "
                f"USING vec0(doc_id INTEGER PRIMARY KEY, embedding float[{dim}])"
            )
            self.db._vec_dim = dim
        blob = _pack_f32(vector)
        conn.execute("DELETE FROM search_docs_vec WHERE doc_id = ?", (doc_id,))
        conn.execute(
            "INSERT INTO search_docs_vec (doc_id, embedding) VALUES (?, ?)",
            (doc_id, blob),
        )

    @staticmethod
    def _fts_insert(
        conn: sqlite3.Connection,
        doc_id: int,
        pointer: str,
        title: str,
        content: str,
        tags_text: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO search_docs_fts (rowid, pointer, title, content, tags_text)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, pointer, title, content, tags_text),
        )

    @staticmethod
    def _fts_delete(
        conn: sqlite3.Connection,
        doc_id: int,
        pointer: str,
        title: str,
        content: str,
        tags_text: str,
    ) -> None:
        conn.execute(
            """
            INSERT INTO search_docs_fts (
                search_docs_fts, rowid, pointer, title, content, tags_text
            )
            VALUES ('delete', ?, ?, ?, ?, ?)
            """,
            (doc_id, pointer, title, content, tags_text),
        )

    @staticmethod
    def _fetch_filtered_docs(
        conn: sqlite3.Connection,
        *,
        entity_types: list[EntityType] | None,
        shelf_id: str | None,
        after_iso: str | None,
        before_iso: str | None,
    ) -> list[sqlite3.Row]:
        clauses: list[str] = []
        params: list[str] = []
        if entity_types:
            ph = ",".join("?" for _ in entity_types)
            clauses.append(f"entity_type IN ({ph})")
            params.extend(entity_types)
        if shelf_id:
            clauses.append("shelf_id = ?")
            params.append(shelf_id)
        if after_iso:
            clauses.append("temporal_at IS NOT NULL AND temporal_at >= ?")
            params.append(after_iso)
        if before_iso:
            clauses.append("temporal_at IS NOT NULL AND temporal_at <= ?")
            params.append(before_iso)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return conn.execute(f"SELECT * FROM search_docs {where}", params).fetchall()

    @staticmethod
    def _row_to_result(
        row: sqlite3.Row,
        tags: list[str],
        *,
        score: float,
        matched_by: list[str],
        vector_score: float | None = None,
        keyword_overlap: float = 0.0,
    ) -> SearchResult:
        content: str = row["content"] or ""
        snippet = content if len(content) <= 400 else content[:397].rstrip() + "..."
        return SearchResult(
            entity_type=row["entity_type"],
            entity_id=row["entity_id"],
            pointer=row["pointer"],
            title=row["title"],
            snippet=snippet,
            shelf_id=row["shelf_id"],
            tags=tags,
            temporal_at=row["temporal_at"],
            score=score,
            vector_score=vector_score,
            keyword_overlap=keyword_overlap,
            matched_by=matched_by,
        )
