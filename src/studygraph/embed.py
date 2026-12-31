"""Embedding via a local Ollama model.

nomic-embed-text is trained with task prefixes: documents must be embedded
as "search_document: ..." and questions as "search_query: ...". Leaving them
out silently degrades retrieval.
"""

import os

import ollama

MODEL = os.environ.get("SG_EMBED_MODEL", "nomic-embed-text")
DOC_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


def doc_input(chunk: dict) -> str:
    """Text we embed for a chunk: where it lives (chapter > section) + its text.

    The heading gives the vector context that the bare text may lack.
    """
    where = " > ".join(p for p in (chunk.get("chapter"), chunk.get("section")) if p)
    return f"{DOC_PREFIX}{where}\n{chunk['text']}"


def embed_docs(chunks: list[dict], batch: int = 32) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(chunks), batch):
        part = [doc_input(c) for c in chunks[i : i + batch]]
        out.extend(ollama.embed(model=MODEL, input=part).embeddings)
    return out


def embed_query(question: str) -> list[float]:
    return ollama.embed(model=MODEL, input=QUERY_PREFIX + question).embeddings[0]


# For comparing two texts of the same type (e.g. an answer with a reference
# answer) both sides get the same prefix, so neither is treated as the "query".
SYMMETRIC_PREFIX = "clustering: "


def embed_symmetric(texts: list[str]) -> list[list[float]]:
    return ollama.embed(model=MODEL, input=[SYMMETRIC_PREFIX + t for t in texts]).embeddings
