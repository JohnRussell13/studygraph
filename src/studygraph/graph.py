"""sg-graph: the term graph of the notes in Neo4j.

    docker compose up -d graph          # Neo4j Browser at http://localhost:7474
    uv run sg-graph load               # data/chunks.jsonl -> Neo4j (full rebuild)
    uv run sg-graph summarize          # LLM: chunk names, section and chapter summaries

Every node carries `course` (one graph per course, side by side in one database);
load rebuilds only its course. The history chunks are not part of the graph.

Model (Cypher notation):

    (:Chunk {id, name, kind, title, chapter, order, defines})-[:DEFINES]->(:Term {name, chapter})
        order: position in the notes; defines: its terms in the order they appear
    (:Chunk)-[:USES]->(:Term)
    (:Term)-[:USES]->(:Term)     derived: A uses B if the chunk defining A uses B

Topic hierarchy, drilled into with HAS (topic -> subtopic -> term):

    (:Chapter {name, order})-[:HAS]->(:Section {name, order})-[:HAS]->(:Term)
        each term under the section (or chapter intro) that defines it
    (:Chapter)-[:USES {links}]->(:Chapter), (:Section)-[:USES {links}]->(:Section)
        derived: how many term USES links go from one to the other
    (:Chapter)-[:NEXT]->(:Chapter)   reading order

In retrieval (search mode "graph"): expand() adds the definitions of the terms
the top chunks use; summaries() gives the chapter summaries for --global answers.

LLM text (sg-graph summarize, cached in data/graph_llm.json by content hash, so
only new or changed items cost a call; load re-applies the cache):

    Chunk.name        a short title for items the author left untitled (comments,
                      unnamed theorems, ...); titled items and definitions keep the
                      author's title / "Def: <terms>" (chunk_names), which were better
    Section.summary   2-3 sentences from the section's chunks
    Chapter.summary   from its section summaries and its "why this chapter" box

Leiden communities (GraphRAG-style) were tried and dropped: on these notes they
mostly rediscovered the chapters, and their lower levels had no meaningful topic.

Terms come from the notes' own markup, \\defterm (definition) and \\useterm
(use), parsed by sg-chunk. Chunk text and vectors stay in Postgres; the chunk
id links the two databases. `name` is what Neo4j Browser shows on a node:
the term itself, or a readable chunk name (chunk_names).
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from .db import COURSE

URI = os.environ.get("SG_NEO4J_URI", "bolt://localhost:7687")
CACHE = Path("data/graph_llm.json")  # LLM text; sg-course keeps one per course
AUTH = ("neo4j", os.environ.get("SG_NEO4J_PASSWORD", "sg-graph"))  # compose.yaml, local only


def driver():
    from neo4j import GraphDatabase

    return GraphDatabase.driver(URI, auth=AUTH)


_shared = None


def shared_driver():
    """One long-lived driver for per-question queries (expand, summaries)."""
    global _shared
    if _shared is None:
        _shared = driver()
    return _shared


KIND = {"intuition": "Comment", "physics": "Physics", "exm": "Example", "prose": "Text"}


def chunk_names(chunks: list[dict]) -> dict[str, str]:
    """Readable node captions: a titled item by its title, a definition by the terms
    it defines, a comment by the item it explains, anything else by kind + first term."""
    names, by_label = {}, {}
    for c in chunks:
        kind = KIND.get(c["kind"], c["kind"].capitalize())
        if c["kind"] == "why":
            name = f"Why: {c['chapter']}"
        elif c["title"] and c["title"] != "Aside":
            name = c["title"]
        elif c["defines"]:
            name = "Def: " + ", ".join(c["defines"])
        elif c["uses"]:
            name = f"{kind} ({c['uses'][0]})"
        else:
            name = f"{kind} ({c['section'] or c['chapter']})"
        names[c["id"]] = name
        for label in c["labels"]:
            by_label[label] = name
    for c in chunks:  # second pass: a comment box is named after the item it explains
        if c["kind"] == "intuition" and c["refs"] and c["refs"][0] in by_label:
            names[c["id"]] = f"Comment: {by_label[c['refs'][0]]}"
    return names


def graph_rows(chunks: list[dict]) -> dict[str, list[dict]]:
    """Nodes and edges to load, from chunks with defines/uses (history left out)."""
    chunks = [c for c in chunks if c.get("source") != "history"]
    names = chunk_names(chunks)
    defined_in = {k: c for c in chunks for k in c["defines"]}
    term_uses = {(a, b) for c in chunks for a in c["defines"] for b in c["uses"]}
    return {
        "chunks": [{"id": c["id"], "name": names[c["id"]], "kind": c["kind"], "title": c["title"],
                    "chapter": c["chapter"], "order": i, "defines": c["defines"]}
                   for i, c in enumerate(chunks) if c["defines"] or c["uses"]],
        "terms": [{"name": k, "chapter": c["chapter"]} for k, c in defined_in.items()],
        "defines": [{"chunk": c["id"], "term": k} for c in chunks for k in c["defines"]],
        "uses": [{"chunk": c["id"], "term": k} for c in chunks for k in c["uses"]],
        "term_uses": [{"a": a, "b": b} for a, b in sorted(term_uses)],
        **structure(chunks),
    }


def structure(chunks: list[dict]) -> dict[str, list[dict]]:
    """Chapter -> section -> term, in the order of the notes. A term defined outside
    any section (a chapter intro) hangs directly under its chapter."""
    chapters, sections, has = {}, {}, []
    for c in chunks:
        if not c["defines"] or not c["file"].startswith("notes/"):
            continue
        chapters.setdefault(c["chapter"], len(chapters) + 1)
        parent = {"chapter": c["chapter"], "section": c["section"]}
        if c["section"]:
            sections.setdefault((c["chapter"], c["section"]), len(sections) + 1)
        has += [{**parent, "term": k} for k in c["defines"]]
    return {
        "chapters": [{"name": n, "order": o} for n, o in chapters.items()],
        "sections": [{"chapter": ch, "name": se, "order": o} for (ch, se), o in sections.items()],
        "term_parents": has,
    }


# (query, which rows it gets). Every query runs with $course; plain CREATE is fine
# because the first query wipes the course's graph (and untagged nodes from before courses).
LOAD = [
    ("MATCH (n) WHERE n.course = $course OR n.course IS NULL DETACH DELETE n", None),
    ("DROP CONSTRAINT term_key IF EXISTS", None),
    ("DROP CONSTRAINT term_name IF EXISTS", None),
    ("DROP CONSTRAINT chunk_id IF EXISTS", None),
    ("CREATE CONSTRAINT course_term IF NOT EXISTS FOR (t:Term) REQUIRE (t.course, t.name) IS UNIQUE", None),
    ("CREATE CONSTRAINT course_chunk IF NOT EXISTS FOR (c:Chunk) REQUIRE (c.course, c.id) IS UNIQUE", None),
    ("UNWIND $rows AS r CREATE (:Chunk {course: $course, id: r.id, name: r.name, kind: r.kind, "
     "title: r.title, chapter: r.chapter, order: r.order, defines: r.defines})", "chunks"),
    ("UNWIND $rows AS r CREATE (:Term {course: $course, name: r.name, chapter: r.chapter})", "terms"),
    ("UNWIND $rows AS r MATCH (c:Chunk {course: $course, id: r.chunk}), "
     "(t:Term {course: $course, name: r.term}) CREATE (c)-[:DEFINES]->(t)", "defines"),
    ("UNWIND $rows AS r MATCH (c:Chunk {course: $course, id: r.chunk}), "
     "(t:Term {course: $course, name: r.term}) CREATE (c)-[:USES]->(t)", "uses"),
    ("UNWIND $rows AS r MATCH (a:Term {course: $course, name: r.a}), "
     "(b:Term {course: $course, name: r.b}) CREATE (a)-[:USES]->(b)", "term_uses"),
    ("UNWIND $rows AS r CREATE (:Chapter {course: $course, name: r.name, order: r.order})", "chapters"),
    ("UNWIND $rows AS r MATCH (ch:Chapter {course: $course, name: r.chapter}) "
     "CREATE (ch)-[:HAS]->(:Section {course: $course, name: r.name, chapter: r.chapter, "
     "order: r.order})", "sections"),
    ("UNWIND $rows AS r MATCH (t:Term {course: $course, name: r.term}) "
     "OPTIONAL MATCH (se:Section {course: $course, chapter: r.chapter, name: r.section}) "
     "MATCH (ch:Chapter {course: $course, name: r.chapter}) "
     "WITH t, coalesce(se, ch) AS parent CREATE (parent)-[:HAS]->(t)", "term_parents"),
    # derived links: HAS and USES stay inside one course, so only the start needs the tag
    ("MATCH (ca:Chapter {course: $course})-[:HAS*1..2]->(:Term)-[:USES]->(:Term)"
     "<-[:HAS*1..2]-(cb:Chapter) "
     "WHERE ca <> cb WITH ca, cb, count(*) AS n CREATE (ca)-[:USES {links: n}]->(cb)", None),
    ("MATCH (sa:Section {course: $course})-[:HAS]->(:Term)-[:USES]->(:Term)<-[:HAS]-(sb:Section) "
     "WHERE sa <> sb WITH sa, sb, count(*) AS n CREATE (sa)-[:USES {links: n}]->(sb)", None),
    ("MATCH (a:Chapter {course: $course}), (b:Chapter {course: $course, order: a.order + 1}) "
     "CREATE (a)-[:NEXT]->(b)", None),
]


def load(chunks_path: Path, course: str = COURSE, cache: Path = CACHE) -> None:
    rows = graph_rows([json.loads(line) for line in chunks_path.open()])
    with driver() as d:
        for query, key in LOAD:
            d.execute_query(query, {"course": course, **({"rows": rows[key]} if key else {})})
    print(f"loaded {course}: {len(rows['terms'])} terms, {len(rows['chunks'])} chunks, "
          f"{len(rows['defines'])} DEFINES, {len(rows['uses'])} chunk USES, "
          f"{len(rows['term_uses'])} term USES into {URI}")
    if cache.exists():
        apply_llm(json.loads(cache.read_text()), course)


# --- graph in retrieval ---

def expand(ids: list[str], extra: int = 3, course: str = COURSE) -> list[str]:
    """Definitions of the terms the given chunks use, not already among them: the ones
    used by most of the chunks first, then by the best-ranked chunk."""
    recs = shared_driver().execute_query(
        "UNWIND range(0, size($ids) - 1) AS rank "
        "MATCH (c:Chunk {course: $course, id: $ids[rank]})-[:USES]->(:Term)<-[:DEFINES]-(d:Chunk) "
        "WHERE NOT d.id IN $ids "
        "WITH d, count(DISTINCT c) AS used_by, min(rank) AS first "
        "RETURN d.id AS id ORDER BY used_by DESC, first, id LIMIT $extra",
        {"ids": ids, "extra": extra, "course": course}).records
    return [r["id"] for r in recs]


def summaries(course: str = COURSE) -> list[dict]:
    """One source per chapter, in reading order: its LLM summary and its sections.
    Shaped like chunks (id, kind, text), so the normal answer prompt can use them."""
    recs = shared_driver().execute_query(
        "MATCH (c:Chapter {course: $course}) WHERE c.summary IS NOT NULL "
        "OPTIONAL MATCH (c)-[:HAS]->(s:Section) WITH c, s ORDER BY s.order "
        "WITH c, collect(s.name) AS sections ORDER BY c.order "
        "RETURN c.name AS name, c.summary AS summary, sections", {"course": course}).records
    return [{"id": f"chapter:{r['name']}", "kind": "chapter summary",
             "text": r["summary"] + ("\nSections: " + "; ".join(r["sections"]) if r["sections"] else "")}
            for r in recs]


# --- LLM names and summaries ---

# {subject} is the course's (course.prompt)
CHUNK_NAME = """You give titles to items from lecture notes on {subject}. Write a short title for the item below: 2 to 6 words, plain
English, no LaTeX, no quotes, no item number. Output only the title."""

SECTION_SUMMARY = """You summarise lecture notes on {subject}. Summarise the section below in 2 or 3 sentences: what it defines or proves and
what it is used for. Plain English, no LaTeX. Output only the summary."""

CHAPTER_SUMMARY = """You summarise lecture notes on {subject}. From the chapter's motivation and its section summaries below, summarise the
chapter in 3 or 4 sentences: what it builds and why the notes need it. Plain English,
no LaTeX. Output only the summary."""


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _plain(text: str) -> str:
    """Drop inline-math dollar signs the model sometimes writes despite the prompt."""
    return text.replace("$", "").strip()


def _one_line(text: str, limit: int) -> str:
    text = text.strip().splitlines()[0].strip().strip('"*').strip()
    return text[:limit]


def _cached(cache: dict, key: str, source: str, make) -> str:
    """cache[key] if made from the same source text, else make() and remember it."""
    h = _hash(source)
    if cache.get(key, {}).get("hash") != h:
        cache[key] = {"hash": h, "text": make()}
    return cache[key]["text"]


def summarize(chunks_path: Path, model: str, course: str = COURSE, path: Path = CACHE) -> dict:
    from . import generate

    chunks = [c for line in chunks_path.open() if (c := json.loads(line)).get("source") != "history"]
    cache = json.loads(path.read_text()) if path.exists() else {}
    names, sections, chapters = (cache.setdefault(k, {}) for k in ("chunks", "sections", "chapters"))
    from .course import prompt

    def ask(system: str, text: str) -> str:
        msgs = [{"role": "system", "content": prompt(system, course)}, {"role": "user", "content": text}]
        try:
            return generate.llm(msgs, model)
        except Exception as e:  # Ollama restarts its runner when memory runs low: retry once
            print(f"  retrying after {type(e).__name__}", flush=True)
            time.sleep(10)
            return generate.llm(msgs, model)

    def save():
        path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))

    todo = [c for c in chunks if (c["defines"] or c["uses"])
            and not c["defines"] and not (c["title"] and c["title"] != "Aside")]
    for i, c in enumerate(todo, 1):
        source = c["text"][:2000]
        _cached(names, c["id"], source, lambda: _one_line(_plain(ask(CHUNK_NAME, source)), 80))
        if i % 20 == 0:
            save()
            print(f"  chunk names {i}/{len(todo)}", flush=True)

    notes = [c for c in chunks if c["file"].startswith("notes/")]
    by_section: dict[tuple[str, str], list[dict]] = {}
    for c in notes:
        if c["section"]:
            by_section.setdefault((c["chapter"], c["section"]), []).append(c)
    for (chapter, section), cs in by_section.items():
        source = f"Section: {section} (chapter: {chapter})\n\n" + "\n\n".join(
            c["text"][:600] for c in cs)[:10000]
        _cached(sections, f"{chapter} / {section}", source, lambda: _plain(ask(SECTION_SUMMARY, source)))
        save()
    print(f"  section summaries {len(by_section)}", flush=True)

    for chapter in dict.fromkeys(c["chapter"] for c in notes):
        why = next((c["text"] for c in notes if c["chapter"] == chapter and c["kind"] == "why"), "")
        parts = [f"- {se}: {sections[f'{ch} / {se}']['text']}" for ch, se in by_section if ch == chapter]
        if not parts and not why:
            continue
        source = f"Chapter: {chapter}\nMotivation: {why}\n\nSections:\n" + "\n".join(parts)
        _cached(chapters, chapter, source, lambda: _plain(ask(CHAPTER_SUMMARY, source)))
        save()
    print(f"  chapter summaries {len(chapters)}", flush=True)
    apply_llm(cache, course)
    return cache


def apply_llm(cache: dict, course: str = COURSE) -> None:
    """Write cached LLM names and summaries onto the course's graph nodes."""
    rows = lambda part: [{"key": k, "text": v["text"]} for k, v in cache.get(part, {}).items()]  # noqa: E731
    with driver() as d:
        d.execute_query("UNWIND $rows AS r MATCH (c:Chunk {course: $course, id: r.key}) "
                        "SET c.name = r.text", {"rows": rows("chunks"), "course": course})
        d.execute_query("UNWIND $rows AS r MATCH (s:Section {course: $course}) "
                        "WHERE s.chapter + ' / ' + s.name = r.key "
                        "SET s.summary = r.text", {"rows": rows("sections"), "course": course})
        d.execute_query("UNWIND $rows AS r MATCH (c:Chapter {course: $course, name: r.key}) "
                        "SET c.summary = r.text", {"rows": rows("chapters"), "course": course})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("load", help="data/chunks.jsonl -> Neo4j (full rebuild of the course)")
    p.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    p.add_argument("--course", default=COURSE, required=not COURSE)
    p = sub.add_parser("summarize", help="LLM chunk names + section/chapter summaries (cached)")
    p.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    p.add_argument("--course", default=COURSE, required=not COURSE)
    p.add_argument("--model", default=os.environ.get("SG_CHAT_MODEL", "qwen2.5:3b"))
    args = ap.parse_args()
    if args.cmd == "load":
        load(args.chunks, args.course)
    elif args.cmd == "summarize":
        summarize(args.chunks, args.model, args.course)


if __name__ == "__main__":
    main()
