import math

import pytest

from studygraph import metrics as m

R = ["a", "g1", "b", "g2", "c"]  # gold at ranks 2 and 4
G = {"g1", "g2", "g3"}


def test_hit_recall_precision():
    assert m.hit_at_k(R, G, 1) == 0 and m.hit_at_k(R, G, 2) == 1
    assert m.recall_at_k(R, G, 5) == pytest.approx(2 / 3)
    assert m.precision_at_k(R, G, 5) == pytest.approx(2 / 5)


def test_reciprocal_rank():
    assert m.reciprocal_rank(R, G) == 0.5
    assert m.reciprocal_rank(["x"], G) == 0


def test_ndcg():
    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # gold at ranks 2, 4
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)  # 3 gold at ranks 1-3
    assert m.ndcg_at_k(R, G, 5) == pytest.approx(dcg / idcg)
    assert m.ndcg_at_k(["g1"], {"g1"}, 5) == 1.0


def test_cosine_and_floor():
    assert m.cosine([1, 0], [2, 0]) == pytest.approx(1)
    assert m.cosine([1, 0], [0, 3]) == pytest.approx(0)
    assert m.mean_pairwise_cosine([[1, 0], [1, 0], [0, 1]]) == pytest.approx(1 / 3)


def test_citations():
    text = "A chart [notes/ch02.tex#def:chart], again [notes/ch02.tex#def:chart], $[X,Y]$."
    assert m.citations(text) == ["notes/ch02.tex#def:chart"]
    assert m.strip_citations(text) == "A chart , again , $[X,Y]$."
