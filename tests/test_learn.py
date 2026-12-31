from studygraph import learn


def test_body_splits_paragraphs_and_bullets_and_drops_the_kind_line():
    blocks = learn.body("Definition\nLet $M$ be a manifold.\n\n- first;\n\n- second.\n\nDone.")
    assert blocks == [{"type": "p", "text": "Let $M$ be a manifold."},
                      {"type": "list", "items": ["first;", "second."]},
                      {"type": "p", "text": "Done."}]


def test_macros_keeps_math_commands_with_nested_braces(tmp_path):
    p = tmp_path / "preamble.tex"
    p.write_text(r"\newcommand{\R}{\mathbb{R}}" "\n"
                 r"\newcommand{\inner}[2]{\langle #1, #2\rangle}" "\n"
                 r"\newcommand{\why}[1]{\begin{whybox}#1\end{whybox}}" "\n")
    assert learn.macros.__wrapped__(p) == {r"\R": r"\mathbb{R}", r"\inner": r"\langle #1, #2\rangle"}


def test_chapter_number_from_chunk_id():
    assert learn.chapter_number("notes/ch09-connections.tex#def:gauge potential") == 9
    assert learn.chapter_number("examples/ex01.tex#exm4") is None


def test_entry_name_joins_terms_and_shortens_long_lists():
    assert learn.entry_name(["Hausdorff"]) == "Hausdorff"
    assert learn.entry_name(["subspace topology", "product topology"]) == \
        "Subspace topology and product topology"
    assert learn.entry_name(["a", "b", "c"]) == "A, b and c"
    assert learn.entry_name(["topology", "open set", "closed set", "closure"]) == "Topology +3"


def test_statuses_known_ready_locked():
    defs = {"t": {"needs": []}, "c": {"needs": ["t"]}, "m": {"needs": ["t", "c"]}}
    assert learn.statuses(defs, set()) == {"t": "ready", "c": "locked", "m": "locked"}
    assert learn.statuses(defs, {"t"}) == {"t": "known", "c": "ready", "m": "locked"}


def test_progress_is_stored(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "PROGRESS", tmp_path / "p.db")
    learn.set_known("x", True)
    learn.set_known("x", True)  # idempotent
    learn.set_known("y", True)
    learn.set_known("y", False)
    assert learn.known() == {"x"}


def test_strip_citations_keeps_unknown_brackets():
    text = "A chart is a map [notes/a#def:chart]. See [1] [notes/b#x]."
    assert learn.strip_citations(text, ["notes/a#def:chart", "notes/b#x"]) == "A chart is a map. See [1]."


def test_quiz_answers_count_first_try_only(tmp_path, monkeypatch):
    monkeypatch.setattr(learn, "PROGRESS", tmp_path / "p.db")
    learn.record_answer("a1", "d", 0, "correct", 3)
    learn.record_answer("a1", "d", 0, "wrong", 3)  # a second answer to the same question is ignored
    assert learn.record_answer("a1", "d", 2, "partly", 3) == ["correct", None, "partly"]


def test_graph_edges_go_from_need_to_definition():
    defs = {"t": {"name": "Topology", "terms": ["topology"], "needs": [], "num": 1, "chapter": "Topology", "section": None},
            "c": {"name": "Continuous", "terms": ["continuous"], "needs": ["t"], "num": 1, "chapter": "Topology", "section": "Maps"}}
    g = learn.graph_data(defs, {"t": "known", "c": "ready"})
    assert g["edges"] == [{"from": "t", "to": "c"}]
    assert [n["status"] for n in g["nodes"]] == ["known", "ready"]
    assert [n["group"] for n in g["nodes"]] == ["Topology|", "Topology|Maps"]


def test_break_cycles_leaves_a_dag_alone():
    assert learn.break_cycles({"a": [], "b": ["a"], "c": ["a", "b"]}, {"a": 0, "b": 1, "c": 2}) == set()


def test_break_cycles_drops_the_forward_reference():
    # a needs c (defined later): the cycle a -> c -> b -> a is broken there
    needs = {"a": ["c"], "b": ["a"], "c": ["b"]}
    assert learn.break_cycles(needs, {"a": 0, "b": 1, "c": 2}) == {("c", "a")}
    assert needs == {"a": ["c"], "b": ["a"], "c": ["b"]}  # input not changed


def test_break_cycles_handles_several_cycles():
    needs = {"a": ["b"], "b": ["a"], "c": ["d"], "d": ["c"], "e": ["a", "c"]}
    order = {"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}
    assert learn.break_cycles(needs, order) == {("b", "a"), ("d", "c")}
