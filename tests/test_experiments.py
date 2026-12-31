import json

from studygraph import experiments


def test_examples_keep_gold_as_list_and_split_by_scope(tmp_path):
    p = tmp_path / "golden.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in [
        {"n": 1, "question": "q1", "answer": "a1", "gold": ["x#1", "x#2"], "in_scope": True},
        {"n": 2, "question": "q2", "answer": "a2", "gold": [], "in_scope": False}]))
    ex = experiments.examples(p)
    assert ex[0]["output"]["gold"] == ["x#1", "x#2"]
    assert [e["splits"] for e in ex] == [["in_scope"], ["out_of_scope"]]


def test_evaluators_score_ranked_ids_against_gold():
    expected = {"gold": ["b"]}
    ranked = ["a", "b", "c", "d", "e"]
    assert experiments.RETRIEVAL["hit@5"](ranked, expected) == 1.0
    assert experiments.RETRIEVAL["mrr"](ranked, expected) == 0.5
    assert experiments.retrieval_evaluators(1)["hit@1"](ranked, expected) == 0.0


def _steps(*searches_and_grades):
    steps = []
    for ids, relevant in searches_and_grades:
        steps += [{"node": "retrieve", "chunk_ids": ids}, {"node": "grade", "relevant": relevant}]
    return steps


def test_grader_labels_first_grade_against_gold_in_first_search():
    exp = {"gold": ["g"], "in_scope": True}
    assert experiments.grader({"steps": _steps((["g", "x"], True))}, exp) == {"score": 1.0, "label": "tp"}
    assert experiments.grader({"steps": _steps((["x"], True))}, exp) == {"score": 0.0, "label": "fp"}
    assert experiments.grader({"steps": _steps((["g"], False))}, exp) == {"score": 0.0, "label": "fn"}
    out_of_scope = {"gold": [], "in_scope": False}
    assert experiments.grader({"steps": _steps((["x"], False))}, out_of_scope)["label"] == "tn"
    assert experiments.grader({"answer": "plain pipeline"}, exp) == experiments.NA


def test_retries_tell_unneeded_from_rescued():
    exp = {"gold": ["g"], "in_scope": True}
    assert experiments.retries({"steps": _steps((["g"], True))}, exp) == {"score": 0.0, "label": "none"}
    assert experiments.retries({"steps": _steps((["g"], False), (["y"], True))}, exp)["label"] == "unneeded"
    assert experiments.retries({"steps": _steps((["x"], False), (["g"], True))}, exp)["label"] == "rescued"
    assert experiments.retries({"steps": _steps((["x"], False), (["y"], False))}, exp)["label"] == "no help"


def test_answer_evaluators_skip_where_they_do_not_apply():
    refusal = {"answer": "Not in the notes.", "chunk_ids": ["a"]}
    in_scope = {"gold": ["a"], "in_scope": True, "answer": "..."}
    out_of_scope = {"gold": [], "in_scope": False, "answer": ""}
    assert experiments.refusal_ok(refusal, out_of_scope) == 1.0
    assert experiments.refusal_ok(refusal, in_scope) == 0.0
    assert experiments.cites_gold(refusal, in_scope) == experiments.NA
    assert experiments.gold_in_sources(refusal, out_of_scope) == experiments.NA
    answer = {"answer": "It is X [n.tex#a] and Y [n.tex#z].", "chunk_ids": ["n.tex#a"]}
    assert experiments.citations_valid(answer) == 0.0


def test_splits_and_gold_free_questions(tmp_path):
    import json
    from studygraph import experiments as ex
    rows = [{"n": 1, "question": "q", "answer": "a", "gold": ["x"], "in_scope": True, "type": "prereq"},
            {"n": 2, "question": "q", "answer": "a", "gold": [], "in_scope": True, "type": "global"},
            {"n": 3, "question": "q", "answer": "", "gold": [], "in_scope": False, "type": "out-of-scope"}]
    p = tmp_path / "g.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert [e["splits"] for e in ex.examples(p)] == [["in_scope", "prereq"], ["global"],
                                                      ["out_of_scope", "out-of-scope"]]
    expected = {"gold": [], "in_scope": True, "answer": "a"}
    assert ex.gold_in_sources({"chunk_ids": ["chapter:X"]}, expected) == ex.NA
    assert ex.cites_gold({"answer": "x [chapter:X]", "chunk_ids": []}, expected) == ex.NA
