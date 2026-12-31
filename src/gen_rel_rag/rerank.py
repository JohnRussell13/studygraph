"""Reranking with a cross-encoder (bge-reranker-base via fastembed / ONNX, CPU).

The bi-encoder (embedding) search embeds question and chunk separately; the
cross-encoder reads each (question, chunk) pair *together* and outputs one
relevance score. Too slow for the whole corpus, so it only re-sorts the hybrid
search's top candidates:

    hybrid top 20  ->  score 20 pairs  ->  sort by score  ->  top k

Model files are cached in GRR_MODEL_CACHE (default ~/.cache/fastembed); the
first use downloads them (~1 GB) from Hugging Face.
"""

import os
from pathlib import Path

MODEL = os.environ.get("GRR_RERANK_MODEL", "BAAI/bge-reranker-base")
CACHE = os.environ.get("GRR_MODEL_CACHE", str(Path.home() / ".cache" / "fastembed"))

_encoder = None


def encoder():
    """Load the model once (lazy: fastembed is only in the 'rerank' uv group)."""
    global _encoder
    if _encoder is None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _encoder = TextCrossEncoder(MODEL, cache_dir=CACHE)
    return _encoder


def passages(conn, ids: list[str], course: str) -> list[str]:
    """What the reranker reads per chunk: chapter > section, then the text
    (the same context the embedding model gets, minus nomic's prefix)."""
    rows = {r[0]: r[1:] for r in conn.execute(
        "SELECT id, chapter, section, text FROM chunks WHERE course = %s AND id = ANY(%s)",
        (course, ids))}
    out = []
    for i in ids:
        chapter, section, text = rows[i]
        where = " > ".join(p for p in (chapter, section) if p)
        out.append(f"{where}\n{text}")
    return out


def rerank(conn, question: str, ids: list[str], course: str) -> list[str]:
    """Re-sort candidate ids by cross-encoder score, best first."""
    if not ids:
        return ids
    scores = list(encoder().rerank(question, passages(conn, ids, course)))
    return [i for _, i in sorted(zip(scores, ids), key=lambda p: p[0], reverse=True)]
