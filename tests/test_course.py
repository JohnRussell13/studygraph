from studygraph import agent, course


def test_prompt_uses_the_course_toml(tmp_path, monkeypatch):
    monkeypatch.setattr(course, "ROOT", tmp_path)
    (tmp_path / "gr").mkdir()
    (tmp_path / "gr" / "course.toml").write_text(
        'title = "General relativity"\nsubject = "general relativity and differential geometry"\n'
        'terms = "the precise mathematical and physics terms"\n'
        '[rewrite_example]\nquestion = "why don\'t falling objects feel their weight?"\n'
        'query = "free fall geodesic equivalence principle"\n')
    text = course.prompt(agent.REWRITE, "gr")
    assert text.startswith("A search of lecture notes on general relativity and differential geometry\n")
    assert "using the precise mathematical and physics terms such notes" in text
    assert "Example\nQuestion: why don't falling objects feel their weight?\n" \
           "Query: free fall geodesic equivalence principle\n\nOutput only the query." in text


def test_prompt_defaults_without_a_toml(tmp_path, monkeypatch):
    monkeypatch.setattr(course, "ROOT", tmp_path)
    (tmp_path / "world-geography").mkdir()
    assert course.Course("world-geography", tmp_path / "world-geography").title == "World geography"
    text = course.prompt(agent.REWRITE, "world-geography")
    assert "lecture notes on World geography" in text and "the precise technical terms" in text
    assert "Example" not in text and "{" not in text
