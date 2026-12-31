"""The learning web app: knowledge map, definition cards, progress, per course.

    uv run sg-app                      # then http://localhost:8000 (pick a course)

Every page of a course is under /learn/<course>/ (courses/<course>/, see course.py).

Server-rendered HTML (Jinja2 templates) with htmx: clicking a term in the map
swaps only the card. Math is rendered in the browser by KaTeX, with the notes'
own macros (\\R, \\Vect, \\Cinf, ...) parsed from the LaTeX preamble.

The chat panel ("Ask the notes") runs the RAG agent about the open definition: its
chunk is always the first source, then the best search hits. Each card gets its own
conversation (a LangGraph thread), so follow-ups ("why is it needed?") work.

Data: the tree, prerequisites ("needs") and what a definition unlocks come from
the term graph in Neo4j; chunk text (definition, comment box, examples) from
Postgres; which definitions you know from a small SQLite file per course
(courses/<course>/data/progress.db).
"""

import graphlib
import json
import re
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import cache
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from langgraph.checkpoint.memory import InMemorySaver

from . import agent, course, db, generate, graph, quiz

HERE = Path(__file__).parent
templates = Jinja2Templates(directory=HERE / "templates")
router = APIRouter()


def _braced(s: str, i: int) -> tuple[str, int]:
    """The {...} group starting at s[i] (nested braces allowed) and the index after it."""
    depth, j = 0, i
    while j < len(s):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def macros(path: Path) -> dict[str, str]:
    """\\newcommand{\\name}[n]{body} and \\DeclareMathOperator{\\name}{text} from a LaTeX
    file, as KaTeX macros (#1.. kept)."""
    if not path.exists():
        return {}
    tex, out = path.read_text(), {}
    for m in re.finditer(r"\\(?:re)?newcommand\{(\\[A-Za-z]+)\}(?:\[\d\])?(?=\{)", tex):
        try:
            body, _ = _braced(tex, m.end())
        except ValueError:
            continue
        if body.strip() and not re.search(r"@|\\(begin|gdef|par|label|hyperref|item|the|xappto|textbf)", body):
            out[m.group(1)] = body  # math macros only; layout/reference commands are skipped
    for m in re.finditer(r"\\DeclareMathOperator\*?\{(\\[A-Za-z]+)\}\{([^{}]*)\}", tex):
        out[m.group(1)] = "\\operatorname{" + m.group(2) + "}"
    return out


@cache
def course_macros(name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for f in course.get(name).macro_files:
        out.update(macros(f))
    return out


def chapter_number(chunk_id: str) -> int | None:
    m = re.search(r"/ch(\d+)-", chunk_id)
    return int(m.group(1)) if m else None


def body(text: str) -> list[dict]:
    """Chunk text -> blocks for the template: paragraphs and bullet lists. The first
    line is the item's kind ("Definition", "Theorem: ..."), shown elsewhere."""
    lines = text.split("\n", 1)
    rest = lines[1] if len(lines) > 1 and re.match(r"^[A-Z][\w ]*(:.*)?$", lines[0]) else text
    blocks: list[dict] = []
    for para in re.split(r"\n\s*\n", rest.strip()):
        if para.lstrip().startswith("- "):
            item = para.lstrip()[2:].strip()
            if blocks and blocks[-1]["type"] == "list":
                blocks[-1]["items"].append(item)
            else:
                blocks.append({"type": "list", "items": [item]})
        else:
            blocks.append({"type": "p", "text": para.strip()})
    return blocks


# --- data: one entry ("definition") per definition box, not per term ---
#
# Terms defined together are learned together (subspace and product topology),
# so the app's unit is the defining chunk. The graph keeps every term; here a
# definition needs another if one of its terms uses one of the other's terms.

DEFINITIONS = """
MATCH (c:Chunk {course: $course}) WHERE size(c.defines) > 0
MATCH (t:Term {course: $course, name: c.defines[0]})<-[:HAS]-(p)
OPTIONAL MATCH (ch:Chapter)-[:HAS*1..2]->(t)
RETURN c.id AS id, c.order AS order, c.kind AS kind, c.defines AS terms,
       ch.name AS chapter, ch.order AS chapter_order,
       CASE WHEN p:Section THEN p.name END AS section, CASE WHEN p:Section THEN p.order END AS section_order,
       [(c)-[:DEFINES]->(:Term)-[:USES]->(u:Term) | u.name] AS uses
ORDER BY c.order
"""


def entry_name(terms: list[str]) -> str:
    """The entry's caption: its terms joined ("Subspace topology and product topology"),
    or the first term +N for 4 or more."""
    if len(terms) >= 4:
        text = f"{terms[0]} +{len(terms) - 1}"
    elif len(terms) == 1:
        text = terms[0]
    else:
        text = ", ".join(terms[:-1]) + " and " + terms[-1]
    return text[:1].upper() + text[1:]


def break_cycles(needs: dict[str, list[str]], order: dict[str, int]) -> set[tuple[str, str]]:
    """Make the needs graph a DAG: while it has a cycle, drop the cycle's arrow that
    points furthest forward in the notes (most likely a forward reference, not a real
    prerequisite). Returns the dropped (need, definition) pairs; needs is not changed.
    With these notes nothing is dropped, but other notes may have cycles."""
    needs = {i: list(ns) for i, ns in needs.items()}
    dropped: set[tuple[str, str]] = set()
    while True:
        try:
            graphlib.TopologicalSorter(needs).prepare()
            return dropped
        except graphlib.CycleError as e:
            cycle = e.args[1]  # [a, b, ..., a]: each node is needed by the next one
            edges = [(cycle[k], cycle[k + 1]) for k in range(len(cycle) - 1)]  # (need, definition)
            need, d = max(edges, key=lambda e: order[e[0]] - order[e[1]])
            needs[d].remove(need)
            dropped.add((need, d))


@cache
def definitions(name: str) -> dict:
    """A course's definitions, with needs/unlocks between them. Cached: the graph
    changes only when the course is built (sg-app clears the cache then)."""
    rows = [dict(r) for r in graph.shared_driver().execute_query(DEFINITIONS, {"course": name}).records]
    by_term = {t: r["id"] for r in rows for t in r["terms"]}
    defs = {r["id"]: r for r in rows}
    for r in rows:
        r["name"] = entry_name(r["terms"])
        r["num"] = chapter_number(r["id"])
        r["needs"] = sorted({by_term[u] for u in r.pop("uses") if u in by_term} - {r["id"]},
                            key=lambda i: defs[i]["order"])
        r["unlocks"] = []
    loops = break_cycles({i: r["needs"] for i, r in defs.items()}, {i: r["order"] for i, r in defs.items()})
    for need, d in loops:  # kept for the graph (dashed), ignored for locking and layout
        defs[d]["needs"].remove(need)
        defs[d].setdefault("loop_needs", []).append(need)
    for r in rows:
        for n in r["needs"]:
            defs[n]["unlocks"].append(r["id"])
    return {"defs": defs, "by_term": by_term}


def statuses(defs: dict, known: set[str]) -> dict[str, str]:
    """known; ready = everything it needs is known; locked otherwise."""
    return {i: "known" if i in known else "ready" if all(n in known for n in d["needs"]) else "locked"
            for i, d in defs.items()}


def tree(defs: dict, status: dict[str, str]) -> list[dict]:
    """chapter > section > definitions, in reading order."""
    chapters: dict[str, dict] = {}
    for d in sorted(defs.values(), key=lambda d: d["order"]):
        ch = chapters.setdefault(d["chapter"], {"chapter": d["chapter"], "num": d["num"],
                                                "order": d["chapter_order"], "groups": {}, "known": 0, "size": 0})
        ch["groups"].setdefault((d["section_order"] or 0, d["section"]), []).append(
            {"id": d["id"], "name": d["name"], "link": d["terms"][0], "status": status[d["id"]]})
        ch["size"] += 1
        ch["known"] += status[d["id"]] == "known"
    out = []
    for ch in sorted(chapters.values(), key=lambda c: c["order"] or 0):
        ch["sections"] = [{"name": se, "defs": ds} for (_, se), ds in sorted(ch.pop("groups").items(),
                                                                              key=lambda kv: kv[0][0])]
        out.append(ch)
    return out


def card(conn, name: str, d: dict, defs: dict, status: dict[str, str], term: str) -> dict:
    text, labels, title = conn.execute("SELECT text, labels, title FROM chunks WHERE course = %s AND id = %s",
                                       (name, d["id"])).fetchone()
    linked = conn.execute(
        "SELECT id, kind, title, text FROM chunks WHERE course = %s AND refs && %s "
        "AND kind IN ('intuition', 'exm') ORDER BY kind, id", (name, labels)).fetchall()
    tag = lambda i: {"name": defs[i]["name"], "link": defs[i]["terms"][0], "status": status[i]}  # noqa: E731
    return {**d, "term": term, "status": status[d["id"]],
            "kind_title": title if title and title != "Aside" else d["kind"].capitalize(),
            "definition": body(text),
            "intuition": [body(r[3]) for r in linked if r[1] == "intuition"][:1],
            "examples": [{"id": r[0], "title": (r[2] or "Example").removeprefix("Concept: ")}
                         for r in linked if r[1] == "exm"][:6],
            "needs_tags": [tag(i) for i in d["needs"]], "unlocks_tags": [tag(i) for i in d["unlocks"]]}


# --- progress: which definitions you know (courses/<course>/data/progress.db, private) ---


def _progress(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS known (def_id TEXT PRIMARY KEY, at TEXT NOT NULL)")
    return con


def known(path: Path) -> set[str]:
    with closing(_progress(path)) as con:
        return {r[0] for r in con.execute("SELECT def_id FROM known")}


def set_known(path: Path, def_id: str, value: bool) -> None:
    with closing(_progress(path)) as con, con:
        if value:
            con.execute("INSERT OR IGNORE INTO known VALUES (?, datetime('now'))", (def_id,))
        else:
            con.execute("DELETE FROM known WHERE def_id = ?", (def_id,))


def record_answer(path: Path, attempt: str, def_id: str, q: int, verdict: str, n: int) -> list[str | None]:
    """Store one answer's verdict (correct / partly / wrong; the first per question
    counts) and return the attempt's verdicts so far, one per question (None = to do)."""
    with closing(_progress(path)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS quiz_answers (attempt TEXT, def_id TEXT, q INTEGER,"
                    " verdict TEXT, at TEXT NOT NULL, PRIMARY KEY (attempt, q))")
        con.execute("INSERT OR IGNORE INTO quiz_answers VALUES (?, ?, ?, ?, datetime('now'))",
                    (attempt, def_id, q, verdict))
        rows = dict(con.execute("SELECT q, verdict FROM quiz_answers WHERE attempt = ?", (attempt,)).fetchall())
    return [rows.get(i) for i in range(n)]


def add_flag(path: Path, def_id: str, item: dict, answer: str, verdict: str, feedback: str,
             comment: str) -> None:
    """A student marks a quiz question as bad; sg-quiz-review judges the flags later."""
    with closing(_progress(path)) as con, con:
        con.execute("CREATE TABLE IF NOT EXISTS flags (id INTEGER PRIMARY KEY, at TEXT NOT NULL, def_id TEXT,"
                    " item TEXT, answer TEXT, verdict TEXT, feedback TEXT, comment TEXT)")
        con.execute("INSERT INTO flags (at, def_id, item, answer, verdict, feedback, comment)"
                    " VALUES (datetime('now'), ?, ?, ?, ?, ?, ?)",
                    (def_id, json.dumps(item, ensure_ascii=False), answer, verdict, feedback, comment))


def flags(path: Path) -> list[dict]:
    with closing(_progress(path)) as con:
        con.row_factory = sqlite3.Row
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'flags'").fetchone():
            return []
        return [{**dict(r), "item": json.loads(r["item"])} for r in con.execute("SELECT * FROM flags ORDER BY id")]


# --- pages ---


def _course(name: str) -> course.Course:
    """The course for /learn/<name>/..., if it is built (404 otherwise)."""
    c = course.Course(name, course.ROOT / name)
    if not c.dir.is_dir() or c.status() != "ready":
        raise HTTPException(404, f"course {name!r} is not built yet")
    return c


def _resolve(name: str | None, data: dict) -> tuple[dict, str]:
    defs, by_term = data["defs"], data["by_term"]
    if name is None:
        first = min(defs.values(), key=lambda d: d["order"])
        return first, first["terms"][0]
    if name not in by_term:
        raise HTTPException(404, f"no term {name!r}")
    return defs[by_term[name]], name


def _page(c: course.Course) -> dict:
    return {"css_v": int((HERE / "static/learn.css").stat().st_mtime),
            "macros": json.dumps(course_macros(c.name)),
            "base": f"/learn/{quote(c.name)}", "course_title": c.title}


def _progress_bar(status: dict[str, str]) -> dict:
    n = sum(s == "known" for s in status.values())
    return {"known": n, "total": len(status), "pct": round(100 * n / max(len(status), 1))}


def _status(c: course.Course, defs: dict) -> dict[str, str]:
    return statuses(defs, known(c.progress) & defs.keys())


@router.get("/", response_class=HTMLResponse)
@router.get("/learn", response_class=HTMLResponse)
def home(request: Request) -> HTMLResponse:
    """The front page: every folder in courses/, built or not, with its progress."""
    rows = []
    for c in course.courses():
        state = course.builds.get(c.name) or c.status()
        row = {"name": c.name, "title": c.title, "state": state, "link": f"/learn/{quote(c.name)}"}
        if state == "ready":
            defs = definitions(c.name)["defs"]
            row["progress"] = _progress_bar(_status(c, defs))
        rows.append(row)
    return templates.TemplateResponse(request, "home.html", {
        "courses": rows, "root": str(course.ROOT), "building": any(r["state"] == "building" for r in rows),
        "css_v": int((HERE / "static/learn.css").stat().st_mtime)})


@router.get("/learn/{cname}", response_class=HTMLResponse)
@router.get("/learn/{cname}/term/{name}", response_class=HTMLResponse)
def learn(request: Request, cname: str, name: str | None = None) -> HTMLResponse:
    c = _course(cname)
    data = definitions(c.name)
    defs = data["defs"]
    d, term = _resolve(name, data)
    status = _status(c, defs)
    with db.connect() as conn:
        card_ = card(conn, c.name, d, defs, status, term)
    prefetch_quiz(c, d)
    ready = sorted((x for x in defs.values() if status[x["id"]] == "ready"), key=lambda x: x["order"])
    ctx = {"term": card_, **_page(c), "view": "learn", "tree": tree(defs, status),
           "progress": _progress_bar(status),
           "next": [{"name": x["name"], "link": x["terms"][0], "chapter": x["chapter"]} for x in ready[:5]]}
    if request.headers.get("HX-Request") and request.headers.get("HX-Target") == "card":
        return templates.TemplateResponse(request, "_card.html", ctx)
    return templates.TemplateResponse(request, "learn.html", ctx)


@router.post("/learn/{cname}/known/{name}")
def mark(cname: str, name: str, value: bool = Form(...)) -> RedirectResponse:
    c = _course(cname)
    d, term = _resolve(name, definitions(c.name))
    set_known(c.progress, d["id"], value)
    return RedirectResponse(f"/learn/{quote(c.name)}/term/{quote(term)}", status_code=303)


# --- chat: questions about the open definition ---

_chats = InMemorySaver()  # conversation per thread (one per opened card); lost on restart


def strip_citations(text: str, ids: list[str]) -> str:
    """Drop the [chunk id] markers; the panel shows the cited sources below the answer."""
    return re.sub(r"\s*\[([^\[\]]+)\]", lambda m: "" if m.group(1) in ids else m.group(0), text).strip()


@router.post("/learn/{cname}/ask/{name}", response_class=HTMLResponse)
def ask(request: Request, cname: str, name: str, question: str = Form(..., min_length=1),
        thread: str = Form(..., min_length=1)) -> HTMLResponse:
    c = _course(cname)
    data = definitions(c.name)
    d, _ = _resolve(name, data)
    with db.connect() as conn:
        s = agent.build(conn, checkpointer=_chats, course=c.name).invoke(
            {"question": f"About {d['name'].lower()}: {question}", "pin": d["id"]},
            {"configurable": {"thread_id": thread}})
    text, ids, defs = s["answer"], s["chunk_ids"], data["defs"]
    cited = [{"id": i, "name": defs[i]["name"] if i in defs else None,
              "link": defs[i]["terms"][0] if i in defs else None} for i in generate.cited_ids(text, ids)]
    return templates.TemplateResponse(request, "_chat_turn.html", {
        "question": question, "answer": strip_citations(text, ids), **_page(c),
        "not_found": generate.is_refusal(text), "cited": cited})


# --- quiz ---


EXAMPLES = 3  # worked examples from the notes given to the quiz model
EXAMPLE_CHARS = 1500


def _material(name: str, d: dict) -> str:
    """What the quiz model writes and grades from: the definition, plus the notes' own
    intuition box and worked examples that refer to it (the same ones the card links)."""
    with db.connect() as conn:
        text, labels = conn.execute("SELECT text, labels FROM chunks WHERE course = %s AND id = %s",
                                    (name, d["id"])).fetchone()
        linked = conn.execute("SELECT kind, text FROM chunks WHERE course = %s AND refs && %s "
                              "AND kind IN ('intuition', 'exm') ORDER BY kind, id", (name, labels)).fetchall()
    parts = [f"DEFINITION\n{text}"]
    parts += [f"INTUITION (from the notes)\n{t}" for k, t in linked if k == "intuition"][:1]
    parts += [f"EXAMPLE (from the notes)\n{t[:EXAMPLE_CHARS]}" for k, t in linked if k == "exm"][:EXAMPLES]
    return "\n\n".join(parts)


# Opening a card starts writing its quiz in the background, so the quiz is usually
# ready by the time it is opened. One writer at a time; a card you have already left
# is skipped, so clicking through the map does not queue up quizzes.
_writer = ThreadPoolExecutor(max_workers=1)
_opened: dict[str, str] = {}  # course -> the definition whose card was opened last


def prefetch_quiz(c: course.Course, d: dict) -> None:
    _opened[c.name] = d["id"]

    def write() -> None:
        if _opened.get(c.name) == d["id"]:
            quiz.questions(d["id"], _material(c.name, d), path=c.quiz, course=c.name)

    _writer.submit(write)


@router.get("/learn/{cname}/quiz/{name}", response_class=HTMLResponse)
def quiz_page(request: Request, cname: str, name: str) -> HTMLResponse:
    """The page; the questions load after it (hx-trigger=load), since writing them
    takes the model a while."""
    c = _course(cname)
    data = definitions(c.name)
    defs = data["defs"]
    d, term = _resolve(name, data)
    status = _status(c, defs)
    with db.connect() as conn:
        card_ = card(conn, c.name, d, defs, status, term)
    return templates.TemplateResponse(request, "quiz.html", {
        "term": card_, **_page(c), "view": "quiz", "progress": _progress_bar(status),
        "n": quiz.QUESTIONS, "pass": quiz.PASS})


@router.get("/learn/{cname}/quiz/{name}/questions", response_class=HTMLResponse)
def quiz_questions(request: Request, cname: str, name: str, new: bool = False) -> HTMLResponse:
    """The newest question set (new=true writes another); each load is a new attempt."""
    c = _course(cname)
    d, term = _resolve(name, definitions(c.name))
    n, qs = quiz.questions(d["id"], _material(c.name, d), new=new, path=c.quiz, course=c.name)
    return templates.TemplateResponse(request, "_quiz_questions.html", {
        "questions": qs, "set": n, "attempt": str(uuid.uuid4()), "term": {"term": term}, **_page(c),
        "n": len(qs), "pass": quiz.PASS, "results": [None] * len(qs)})


@router.post("/learn/{cname}/quiz/{name}/answer", response_class=HTMLResponse)
def quiz_answer(request: Request, cname: str, name: str, attempt: str = Form(...), set: int = Form(...),
                q: int = Form(...), choice: int | None = Form(None), text: str = Form("")) -> HTMLResponse:
    c = _course(cname)
    d, term = _resolve(name, definitions(c.name))
    try:
        qs = quiz.get_set(d["id"], set, c.quiz)
        item = qs[q]
    except (FileNotFoundError, KeyError, IndexError):
        raise HTTPException(422, "no such question")
    if item["type"] == "choice":
        graded = {"verdict": "correct" if choice == item["answer"] else "wrong", "feedback": item["explain"]}
    else:
        graded = quiz.grade(_material(c.name, d), item, text, c.name)
    results = record_answer(c.progress, attempt, d["id"], q, graded["verdict"], len(qs))
    passed = results.count("correct") >= quiz.PASS
    if passed:
        set_known(c.progress, d["id"], True)
    return templates.TemplateResponse(request, "_quiz_answered.html", {
        "i": q, "item": item, "choice": choice, "text": text, **graded, "results": results,
        "passed": passed, "done": None not in results, "n": len(qs), "pass": quiz.PASS,
        "term": {"term": term}, **_page(c)})


@router.post("/learn/{cname}/quiz/{name}/flag", response_class=HTMLResponse)
def quiz_flag(cname: str, name: str, set: int = Form(...), q: int = Form(...), answer: str = Form(""),
              verdict: str = Form(""), feedback: str = Form(""), comment: str = Form("")) -> HTMLResponse:
    c = _course(cname)
    d, _ = _resolve(name, definitions(c.name))
    try:
        item = quiz.get_set(d["id"], set, c.quiz)[q]
    except (FileNotFoundError, KeyError, IndexError):
        raise HTTPException(422, "no such question")
    add_flag(c.progress, d["id"], item, answer, verdict, feedback, comment.strip())
    return HTMLResponse('<div class="flagged">Flagged. Thanks: it will be checked by a stronger model.</div>')


# --- graph ---


def group_key(d: dict) -> str:
    """The graph menu's group of a definition: its chapter and section."""
    return f"{d['chapter']}|{d['section'] or ''}"


def graph_data(defs: dict, status: dict[str, str]) -> dict:
    """vis-network nodes (definitions) and edges (needs -> definition)."""
    return {"nodes": [{"id": i, "label": d["name"], "status": status[i], "link": d["terms"][0],
                       "group": group_key(d),
                       "title": f"{d['num'] or ''} {d['chapter'] or ''}".strip()} for i, d in defs.items()],
            "edges": [{"from": n, "to": i} for i, d in defs.items() for n in d["needs"]]
            + [{"from": n, "to": i, "loop": True} for i, d in defs.items() for n in d.get("loop_needs", [])]}


@router.get("/learn/{cname}/graph", response_class=HTMLResponse)
def graph_page(request: Request, cname: str, term: str | None = None) -> HTMLResponse:
    c = _course(cname)
    data = definitions(c.name)
    defs = data["defs"]
    d, t = _resolve(term, data)
    status = _status(c, defs)
    return templates.TemplateResponse(request, "graph.html", {
        "term": {"term": t, "id": d["id"], "name": d["name"]}, **_page(c), "view": "graph",
        "progress": _progress_bar(status), "graph": json.dumps(graph_data(defs, status)),
        "tree": tree(defs, status)})
