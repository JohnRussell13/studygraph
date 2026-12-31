from gen_rel_rag.search import rrf


def test_rrf_rewards_agreement():
    # "b" is 2nd in both lists; "a" and "c" are 1st in only one each.
    fused = rrf([["a", "b"], ["c", "b"]], k=60)
    assert fused[0] == "b"  # 2/62 > 1/61
    assert set(fused) == {"a", "b", "c"}


def test_rrf_single_list_keeps_order():
    assert rrf([["x", "y", "z"]]) == ["x", "y", "z"]


def test_cited_ids_keeps_only_given_sources_in_order():
    from gen_rel_rag.generate import cited_ids

    answer = "A chart [b]. Also [a] and [b] again, plus [made-up] and $[X,Y]$."
    assert cited_ids(answer, ["a", "b"]) == ["b", "a"]
    assert cited_ids(answer, ["a"]) == ["a"]



def test_rerank_sorts_by_cross_encoder_score(monkeypatch):
    from gen_rel_rag import rerank

    class FakeEncoder:
        def rerank(self, question, docs):  # score = length of the passage
            return [float(len(d)) for d in docs]

    monkeypatch.setattr(rerank, "encoder", lambda: FakeEncoder())
    monkeypatch.setattr(rerank, "passages", lambda conn, ids, course: ids)  # passage text = id
    assert rerank.rerank(None, "q", ["bb", "a", "dddd", "ccc"], "c") == ["dddd", "ccc", "bb", "a"]
    assert rerank.rerank(None, "q", [], "c") == []


def test_graph_mode_inserts_definitions_after_the_top_k(monkeypatch):
    from gen_rel_rag import graph, search
    monkeypatch.setattr(search, "hybrid", lambda *a, **k: ["a", "b", "c", "d"])
    monkeypatch.setattr(graph, "expand", lambda ids, extra, course: ["d", "x"])
    assert search.expanded(None, "q", top_k=2) == ["a", "b", "d", "x", "c"]
    assert search.search(None, "q", top_k=2, mode="graph") == ["a", "b", "d", "x", "c"][:2 + search.EXTRA]
