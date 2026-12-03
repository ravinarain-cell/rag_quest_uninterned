"""Optional PostgreSQL + pgvector backend mirroring HybridInvestigationStore semantics."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from src.schemas import IndexChunk, RetrievedChunk

SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS mwi_chunks (
    chunk_id TEXT PRIMARY KEY,
    record_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    granularity TEXT NOT NULL,
    citation TEXT NOT NULL,
    source_name TEXT NOT NULL,
    group_id TEXT NOT NULL,
    timestamp_utc TIMESTAMPTZ,
    text TEXT NOT NULL,
    raw_text TEXT NOT NULL,
    tsv tsvector NOT NULL,
    embedding vector(1024) NOT NULL,
    entities TEXT[] NOT NULL DEFAULT '{}',
    acl_scopes TEXT[] NOT NULL DEFAULT '{*}'
);

CREATE INDEX IF NOT EXISTS mwi_chunks_hnsw ON mwi_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS mwi_chunks_tsv ON mwi_chunks USING gin (tsv);
"""


class PgVectorInvestigationStore:
    """PostgreSQL + pgvector adapter for multi-source Hybrid RRF retrieval."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _connect(self):
        import psycopg
        from pgvector.psycopg import register_vector

        conn = psycopg.connect(self.database_url)
        register_vector(conn)
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA_SQL)
            conn.commit()

    def upsert_chunks(self, chunks: Sequence[IndexChunk], embeddings: np.ndarray) -> None:
        with self._connect() as conn:
            with conn.cursor() as cur:
                for chunk, vec in zip(chunks, embeddings):
                    cur.execute(
                        """
                        INSERT INTO mwi_chunks (
                            chunk_id, record_id, source_type, granularity, citation, source_name,
                            group_id, timestamp_utc, text, raw_text, tsv, embedding, entities, acl_scopes
                        ) VALUES (
                            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s,
                            to_tsvector('english', %s), %s, %s, %s
                        )
                        ON CONFLICT (chunk_id) DO UPDATE SET
                            text = EXCLUDED.text,
                            tsv = EXCLUDED.tsv,
                            embedding = EXCLUDED.embedding
                        """,
                        (
                            chunk.chunk_id,
                            chunk.record_id,
                            chunk.source_type,
                            chunk.granularity,
                            chunk.citation,
                            chunk.source_name,
                            chunk.group_id,
                            chunk.timestamp_utc,
                            chunk.text,
                            chunk.raw_text,
                            chunk.tsv_text,
                            vec.tolist(),
                            chunk.entities,
                            chunk.acl_scopes,
                        ),
                    )
            conn.commit()

    def hybrid_search(
        self,
        query_text: str,
        query_vector: Sequence[float],
        vector_top_k: int = 40,
        keyword_top_k: int = 40,
        fused_top_k: int = 30,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        sql = """
        WITH vec AS (
            SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY embedding <=> %s::vector) AS r
            FROM mwi_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        ),
        kw AS (
            SELECT chunk_id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
            FROM mwi_chunks, websearch_to_tsquery('english', %s) q
            WHERE tsv @@ q
            ORDER BY ts_rank_cd(tsv, q) DESC
            LIMIT %s
        ),
        fused AS (
            SELECT COALESCE(vec.chunk_id, kw.chunk_id) AS chunk_id,
                   vec.r AS vector_rank,
                   kw.r AS keyword_rank,
                   COALESCE(1.0 / (%s + vec.r), 0.0) + COALESCE(1.0 / (%s + kw.r), 0.0) AS rrf_score
            FROM vec FULL JOIN kw ON vec.chunk_id = kw.chunk_id
            ORDER BY rrf_score DESC
            LIMIT %s
        )
        SELECT c.chunk_id, c.record_id, c.source_type, c.granularity, c.citation, c.source_name,
               c.group_id, c.timestamp_utc, c.text, c.raw_text, c.entities,
               f.vector_rank, f.keyword_rank, f.rrf_score
        FROM fused f
        JOIN mwi_chunks c ON c.chunk_id = f.chunk_id
        ORDER BY f.rrf_score DESC;
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql,
                    (list(query_vector), list(query_vector), vector_top_k, query_text, keyword_top_k, rrf_k, rrf_k, fused_top_k),
                )
                rows = cur.fetchall()
        return [
            RetrievedChunk(
                chunk_id=r[0],
                record_id=r[1],
                source_type=r[2],
                granularity=r[3],
                citation=r[4],
                source_name=r[5],
                group_id=r[6],
                timestamp_utc=r[7],
                text=r[8],
                raw_text=r[9],
                entities=r[10] or [],
                vector_rank=r[11],
                keyword_rank=r[12],
                rrf_score=float(r[13]),
            )
            for r in rows
        ]
