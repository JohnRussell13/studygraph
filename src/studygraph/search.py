"""Hybrid retrieval: dense (pgvector) + sparse (Postgres full-text), fused with RRF.

sg-search "question" prints the top chunks.
"""

import argparse

import numpy as np

from . import db, embed

RRF_K = 60  # from Cormack et al. 2009; rarely tuned
CANDIDATES = 20  # how many each retriever contributes to fusion

# Filters shared by both retrievers: always the course, and optionally (a NULL
# parameter disables it)   kinds  e.g. {definition, theorem}   source  "notes" or "examples"
FILTER = """
    course = %(course)s
AND (%(kinds)s::text[] IS NULL OR kind = ANY(%(kinds)s))
AND (%(source)s::text IS NULL OR file LIKE %(source)s || '/%%')
"""

DENSE_SQL = f"""
SELECT id FROM chunks
WHERE {FILTER}
ORDER BY embedding <=> %(qvec)s      -- cosine distance, closest first
LIMIT %(n)s
"""

# plainto_tsquery treats the question as plain words joined by AND (&).
# A full question almost never has all its words in one chunk, so we swap
# & for | (OR) and let ts_rank reward chunks that match more / better words.
SPARSE_SQL = f"""
SELECT id FROM chunks,
       (SELECT replace(plainto_tsquery('english', %(question)s)::text, '&', '|')::tsquery AS q) t
WHERE tsv @@ q AND {FILTER}
ORDER BY ts_rank(tsv, q) DESC
LIMIT %(n)s
"""


def _params(kinds, source, course, **kw) -> dict:
    return {"kinds": list(kinds) if kinds else None, "source": source, "course": course, **kw}


def dense(conn, question: str, n: int = CANDIDATES, kinds=None, source=None,
          course: str = db.COURSE) -> list[str]:
    qvec = np.array(embed.embed_query(question), dtype=np.float32)
    return [r[0] for r in conn.execute(DENSE_SQL, _params(kinds, source, course, qvec=qvec, n=n))]


def sparse(conn, question: str, n: int = CANDIDATES, kinds=None, source=None,
           course: str = db.COURSE) -> list[str]:
    params = _params(kinds, source, course, question=question, n=n)
    return [r[0] for r in conn.execute(SPARSE_SQL, params)]


def rrf(ranked_lists: list[list[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion: score(id) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, id_ in enumerate(ranked, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def hybrid(conn, question: str, n: int = CANDIDATES, kinds=None, source=None,
           course: str = db.COURSE) -> list[str]:
    return rrf([dense(conn, question, n, kinds, source, course),
                sparse(conn, question, n, kinds, source, course)])


def reranked(conn, question: str, n: int = CANDIDATES, kinds=None, source=None,
             course: str = db.COURSE) -> list[str]:
    """Hybrid top n, re-sorted by the cross-encoder (needs the 'rerank' uv group)."""
    from . import rerank  # lazy: fastembed is optional

    return rerank.rerank(conn, question, hybrid(conn, question, n, kinds, source, course), course)


EXTRA = 3  # definitions the graph mode adds after the top k


def expanded(conn, question: str, n: int = CANDIDATES, kinds=None, source=None,
             course: str = db.COURSE, top_k: int = 5) -> list[str]:
    """Hybrid top k, then the definitions of the terms those chunks use (term graph in
    Neo4j), then the rest of the hybrid ranking."""
    from . import graph  # lazy: needs the Neo4j container

    ranked = hybrid(conn, question, n, kinds, source, course)
    head = ranked[:top_k]
    extra = graph.expand(head, EXTRA, course)
    return head + extra + [i for i in ranked[top_k:] if i not in extra]


MODES = {"hybrid": hybrid, "dense": dense, "sparse": sparse, "rerank": reranked,
         "graph": expanded}


def search(conn, question: str, top_k: int = 5, mode: str = "hybrid",
           kinds=None, source=None, course: str = db.COURSE) -> list[str]:
    """Top k chunk ids of one course; mode "graph" gives up to EXTRA more (the added
    definitions)."""
    if mode == "graph":
        return expanded(conn, question, kinds=kinds, source=source, course=course,
                        top_k=top_k)[:top_k + EXTRA]
    return MODES[mode](conn, question, kinds=kinds, source=source, course=course)[:top_k]


def main() -> None:
    ap = argparse.ArgumentParser(description="Search the notes.")
    ap.add_argument("question")
    ap.add_argument("-k", "--top-k", type=int, default=5)
    ap.add_argument("-m", "--mode", choices=MODES, default="hybrid")
    ap.add_argument("--kind", action="append", dest="kinds", metavar="KIND",
                    help="only this chunk kind (repeatable), e.g. definition")
    ap.add_argument("--source", choices=["notes", "examples", "history"])
    ap.add_argument("--course", default=db.COURSE, required=not db.COURSE)
    args = ap.parse_args()

    with db.connect() as conn:
        ids = search(conn, args.question, args.top_k, args.mode, args.kinds, args.source,
                     args.course)
        rows = dict(
            (r[0], r[1:])
            for r in conn.execute(
                "SELECT id, kind, left(text, 160) FROM chunks WHERE course = %s AND id = ANY(%s)",
                (args.course, ids),
            )
        )
    for i, id_ in enumerate(ids, start=1):
        kind, preview = rows[id_]
        preview = " ".join(preview.split())
        print(f"{i}. [{kind}] {id_}\n   {preview}")


if __name__ == "__main__":
    main()
