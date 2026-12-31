from studygraph import quiz


def q(options, answer=0, question="Q?"):
    return {"question": question, "options": options, "answer": answer, "explain": "because"}


def test_valid_choice_needs_four_distinct_options_and_an_answer_index():
    assert quiz.valid_choice(q(["a", "b", "c", "d"]))
    assert not quiz.valid_choice(q(["a", "b", "c"]))
    assert not quiz.valid_choice(q(["a", "a", "c", "d"]))
    assert not quiz.valid_choice(q(["a", "b", "c", "d"], answer=4))


def test_questions_with_options_in_their_text_are_rejected():
    assert not quiz.valid_choice(q(["a", "b", "c", "d"], question="Which?\n\n1. this\n2. that"))
    assert not quiz.valid_open({"question": "Which?\nA) this", "answer": "x"})
    assert quiz.valid_open({"question": "Give an example of a $T_1$ space.", "answer": "x"})


def test_shuffle_keeps_the_right_answer_and_is_repeatable():
    item = q(["right", "w1", "w2", "w3"])
    s = quiz.shuffled(item, "seed")
    assert s["options"][s["answer"]] == "right"
    assert s == quiz.shuffled(item, "seed")


def test_parse_keeps_latex_and_newlines():
    raw = r'{"q": "Is $A \bigcup B$ in $\textbf{O}$, $a \notin b$, $\nu$?\n\nok", "ok": "\\alpha"}'
    assert quiz.parse(raw) == {"q": "Is $A \\bigcup B$ in $\\textbf{O}$, $a \\notin b$, $\\nu$?\n\nok",
                               "ok": r"\alpha"}


def test_sets_are_cached_and_new_adds_one_avoiding_old_questions(tmp_path, monkeypatch):
    calls = []

    def fake(def_id, text, avoid=(), course=""):
        calls.append((text, list(avoid)))
        return [{"type": "open", "question": f"q{len(calls)}", "answer": "a"}]

    monkeypatch.setattr(quiz, "write", fake)
    path = tmp_path / "quiz.json"
    assert quiz.questions("d", "text", path=path)[0] == 0
    assert quiz.questions("d", "text", path=path)[0] == 0  # cached
    n, qs = quiz.questions("d", "text", new=True, path=path)
    assert (n, qs[0]["question"]) == (1, "q2")
    assert calls == [("text", []), ("text", ["q1"])]
    assert quiz.get_set("d", 0, path)[0]["question"] == "q1"
    assert quiz.questions("d", "changed", path=path)[0] == 0  # new text: sets start over


def test_empty_answer_is_wrong_without_a_model_call():
    assert quiz.grade("def", {"question": "q", "answer": "a"}, "  ")["verdict"] == "wrong"


def test_an_empty_set_is_replaced(tmp_path, monkeypatch):
    out = [[], [{"type": "open", "question": "q", "answer": "a"}]]
    monkeypatch.setattr(quiz, "write", lambda d, t, avoid=(), course="": out.pop(0))
    path = tmp_path / "quiz.json"
    assert quiz.questions("d", "text", path=path) == (0, [])
    assert quiz.questions("d", "text", path=path)[0] == 0  # retried in place, not set 1
