from studygraph import learn, quiz_review as qr

CHOICE = {"type": "choice", "question": "Which is a vector space?", "options": ["a", "b", "c", "d"],
          "answer": 2, "explain": "c is"}


def test_flags_are_stored(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "PROGRESS", tmp_path / "p.db")
    assert learn.flags() == []
    learn.add_flag("d", CHOICE, "a", "wrong", "c is", "a is a vector space too")
    [f] = learn.flags()
    assert (f["item"], f["answer"], f["comment"]) == (CHOICE, "a", "a is a vector space too")


def test_examples_carry_the_correct_option_and_split_by_type():
    rows = [{"id": 1, "def_id": "d", "item": CHOICE, "answer": "a", "verdict": "wrong",
             "feedback": "c is", "comment": "a works too"}]
    [ex] = qr.examples(rows, lambda i: f"material of {i}")
    assert ex["input"]["model_answer"] == "c"
    assert ex["input"]["material"] == "material of d"
    assert ex["splits"] == ["choice"]
    assert "Options:" in qr.prompt(ex["input"])


def test_evaluators():
    assert qr.flag_confirmed({"problem": "wrong model answer"}) == 1.0
    assert qr.flag_confirmed({"problem": "none"}) == 0.0
    assert qr.grader_agrees({"grade": "wrong"}, {"student_right": True}) == 0.0
    assert qr.grader_agrees({"grade": "partly"}, {"student_right": False}) == 1.0
