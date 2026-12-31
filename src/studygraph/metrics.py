"""Metric formulas. Pure functions, no I/O, so they can be unit-tested.

Notation: R = ranked list of retrieved ids, R_k = its first k, G = set of gold ids.

Retrieval (per question; Phoenix averages over the in-scope questions)
  hit@k        1 if G ∩ R_k ≠ ∅ else 0                  "found anything?"
  recall@k     |G ∩ R_k| / |G|                          "found how much of the gold?"
  precision@k  |G ∩ R_k| / k                            "how much of the top k is gold?"
  RR           1 / rank of first gold id in R (0 if none); mean over questions = MRR
  nDCG@k       DCG@k / IDCG@k,  DCG@k = Σ_{i≤k, R_i∈G} 1 / log2(i + 1),
               IDCG@k = DCG of a perfect ranking (all gold first)

Answer
  similarity   cos(e(answer), e(golden answer)) = a·b / (|a||b|), e = embedding
  faithfulness supported claims / all claims          (claims from the answer,
               "supported" = backed by the retrieved chunks; Ragas, LLM judge)
  ctx recall   share of the golden answer's statements the chunks support (Ragas)
  refusal acc. (in-scope answered + out-of-scope refused) / all questions
  citations    cites any: ≥1 valid citation; cites gold: cites an id in G;
               invalid: cited ids that were not among the sources given
"""

import math
import re

import numpy as np


def hit_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return float(bool(gold & set(ranked[:k])))


def recall_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / len(gold)


def precision_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    return len(gold & set(ranked[:k])) / k


def reciprocal_rank(ranked: list[str], gold: set[str]) -> float:
    return next((1 / i for i, x in enumerate(ranked, 1) if x in gold), 0.0)


def ndcg_at_k(ranked: list[str], gold: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 1) for i, x in enumerate(ranked[:k], 1) if x in gold)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(gold), k) + 1))
    return dcg / idcg


def cosine(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def mean_pairwise_cosine(vectors: list) -> float:
    """Similarity 'floor': mean cosine between all pairs of different texts."""
    sims = [cosine(vectors[i], vectors[j])
            for i in range(len(vectors)) for j in range(i + 1, len(vectors))]
    return sum(sims) / len(sims)


# --- citations ---


CITATION = re.compile(r"\[([^\[\]]*\.tex#[^\[\]]*)\]")  # [file.tex#label]


def citations(answer: str) -> list[str]:
    """Every chunk-id-looking citation in the answer, in order, deduplicated."""
    return list(dict.fromkeys(CITATION.findall(answer)))


def strip_citations(text: str) -> str:
    return " ".join(CITATION.sub("", text).split())
