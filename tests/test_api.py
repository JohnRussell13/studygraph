from fastapi.testclient import TestClient

from studygraph import api, db, generate


class FakeConn:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_ask_plain_marks_cited_sources(monkeypatch):
    monkeypatch.setattr(db, "connect", FakeConn)
    monkeypatch.setattr(generate, "answer", lambda conn, q, mode: {
        "answer": "It is X [n.tex#a].", "retrieved": ["n.tex#a", "n.tex#b"]})
    r = TestClient(api.app).post("/ask", json={"question": "q", "pipeline": "plain"})
    assert r.status_code == 200
    body = r.json()
    assert body["sources"] == [{"id": "n.tex#a", "cited": True}, {"id": "n.tex#b", "cited": False}]
    assert body["not_found"] is False and body["thread_id"] is None


def test_ask_rejects_bad_input():
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "q", "pipeline": "x"}).status_code == 422
    assert client.post("/ask", json={"question": "q", "mode": "x"}).status_code == 422
