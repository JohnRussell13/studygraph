import json

from studygraph import agent, generate, search


def test_same_results_threshold():
    assert agent.same_results(["a", "b", "c", "d", "e"], ["a", "b", "c", "d", "x"])  # 4/5
    assert not agent.same_results(["a", "b", "c", "d", "e"], ["a", "b", "c", "x", "y"])  # 3/5


def _run(monkeypatch, searches):
    """Run the graph with fake search results and an LLM grader that always says no."""
    results = iter(searches)
    monkeypatch.setattr(search, "search", lambda *a, **k: next(results))
    monkeypatch.setattr(generate, "fetch", lambda conn, ids, course: [{"id": i, "text": i} for i in ids])
    monkeypatch.setattr(generate, "generate_answer", lambda q, chunks, model, course: "answer")
    monkeypatch.setattr(generate, "build_prompt", lambda q, chunks: q)

    def llm(messages, model, **kw):
        return json.dumps({"relevant": False}) if "format" in kw else "new query"

    monkeypatch.setattr(generate, "llm", llm)
    graph = agent.build(conn=None)
    return [node for u in graph.stream({"question": "q"}, stream_mode="updates") for node in u]


def test_retry_with_same_chunks_skips_the_second_grade(monkeypatch):
    same = ["a", "b", "c", "d", "e"]
    assert _run(monkeypatch, [same, same]) == [
        "condense", "retrieve", "grade", "rewrite", "retrieve", "generate"]


def test_retry_with_new_chunks_is_graded(monkeypatch):
    assert _run(monkeypatch, [["a", "b", "c", "d", "e"], ["v", "w", "x", "y", "z"]]) == [
        "condense", "retrieve", "grade", "rewrite", "retrieve", "grade", "generate"]


def test_pinned_chunk_comes_first_once():
    assert agent.pinned("d", ["a", "d", "b", "c", "e", "f"], 5) == ["d", "a", "b", "c", "e"]
    assert agent.pinned(None, ["a", "b"], 5) == ["a", "b"]
