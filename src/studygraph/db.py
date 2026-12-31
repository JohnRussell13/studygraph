"""Postgres + pgvector: connection and schema.

One table holds the chunks. Two indexes serve the two halves of hybrid search:
- `embedding` (pgvector) for semantic search,
- `tsv` (generated tsvector + GIN) for keyword search.
"""

import os

import psycopg
from pgvector.psycopg import register_vector

DSN = os.environ.get("SG_DSN", "postgresql://sg:sg@localhost:5432/sg")
DIM = 768  # nomic-embed-text output size
# Each course (a folder under courses/) has its own rows, tagged with its name. The
# command-line tools work on SG_COURSE unless given --course; the app picks per page.
COURSE = os.environ.get("SG_COURSE", "")

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    course    text NOT NULL,
    id        text NOT NULL,
    file      text NOT NULL,
    kind      text NOT NULL,
    chapter   text,
    section   text,
    title     text,
    labels    text[],
    refs      text[],
    text      text NOT NULL,
    latex     text,
    model     text NOT NULL,
    embedding vector({DIM}) NOT NULL,
    tsv       tsvector GENERATED ALWAYS AS (
                  setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                  setweight(to_tsvector('english', text), 'B')
              ) STORED,
    PRIMARY KEY (course, id)
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""
# No ANN index (HNSW) on embedding: at ~700 rows an exact scan is instant and exact.


def connect() -> psycopg.Connection:
    conn = psycopg.connect(DSN)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


# Tables from before courses: tag their rows with the default course.
MIGRATE = f"""
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS course text NOT NULL DEFAULT '{COURSE or "default"}';
ALTER TABLE chunks ALTER COLUMN course DROP DEFAULT;
ALTER TABLE chunks DROP CONSTRAINT IF EXISTS chunks_pkey;
ALTER TABLE chunks ADD PRIMARY KEY (course, id);
"""


def init_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA)
    has_course = conn.execute("SELECT 1 FROM information_schema.columns "
                              "WHERE table_name = 'chunks' AND column_name = 'course'").fetchone()
    if not has_course:
        conn.execute(MIGRATE)
    conn.commit()
