r"""LangGraph agent: condense -> retrieve -> grade -> (rewrite -> retrieve)* -> generate.

    START
      |
   condense        follow-up + chat history -> standalone question (skipped on turn 1)
      |
   retrieve  <-+   hybrid search, top k
      |        |   (a retry that finds the same chunks as before skips to generate)
    grade      |   LLM: do these chunks answer the question? (JSON yes/no)
     /   \     |
   yes   no ---+-> rewrite: LLM rephrases it in the notes' terminology (max MAX_RETRIES)
    |          |
    |    no, out of retries
    |    /
  generate         answer with citations, or "Not in the notes."
      |
     END

The grader only decides whether to retry. It never refuses on its own: a small
model grades too strictly (false negatives), while the generator still sees the
chunks and can refuse by itself.

sg-chat runs it as a multi-turn chat. Each chat is a LangGraph "thread":
a checkpointer stores the state between turns, so history carries over.
"""

import argparse
import json
import operator
import time
import uuid
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import course as prompts, db, generate, search, tracing

MAX_RETRIES = 1  # rewrites after a failed grade; each retry costs 2 LLM calls
SAME_RESULTS = 0.8  # a retry sharing this share of chunks with the last search found nothing new


class State(TypedDict, total=False):
    question: str  # what the user typed this turn
    standalone: str  # question made self-contained using history
    query: str  # what we search with (standalone, or a rewrite)
    chunk_ids: list[str]
    prev_ids: list[str]  # the previous search's chunks, set by rewrite
    relevant: bool
    attempts: int
    answer: str
    history: Annotated[list[dict], operator.add]  # [{q, a}], appended each turn
    pin: str  # optional chunk id always given to the model first (the learn app's open definition)


CONDENSE = """Rewrite the follow-up question so it can be understood without the chat
history: replace pronouns and references ("it", "that tensor", "the previous one") with
what they refer to. If it is already self-contained, return it unchanged.
Output only the rewritten question."""

GRADE = """You check search results for a question about lecture notes on {subject}.
Decide whether the sources contain information that answers the question,
fully or in part. Respond in JSON: {"relevant": true} or {"relevant": false}."""

REWRITE = """A search of lecture notes on {subject}
found nothing relevant for the question below. Rewrite it as a short search query: a few
plain words, using {terms} such notes would use.
Write normal words separated by spaces, not an identifier or a variable name.

{example}Output only the query."""
# {subject}, {terms}, {example}: from the course's course.toml (course.prompt)

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"relevant": {"type": "boolean"}},
    "required": ["relevant"],
}


def pinned(pin: str | None, ids: list[str], k: int) -> list[str]:
    """The pinned chunk first, then the search hits without it again, k in all."""
    return ids if not pin else [pin, *[i for i in ids if i != pin]][:k]


def same_results(prev: list[str], new: list[str]) -> bool:
    return len(set(prev) & set(new)) >= SAME_RESULTS * max(len(new), 1)


def build(conn, model: str = generate.MODEL, top_k: int = 5, checkpointer=None,
          mode: str = "hybrid", course: str = db.COURSE):
    def condense(s: State) -> State:
        base = {"attempts": 0}
        if not s.get("history"):
            return {**base, "standalone": s["question"], "query": s["question"]}
        past = "\n".join(f"Q: {t['q']}\nA: {t['a']}" for t in s["history"][-3:])
        standalone = generate.llm([
            {"role": "system", "content": CONDENSE},
            {"role": "user", "content": f"Chat history:\n{past}\n\nFollow-up: {s['question']}"},
        ], model)
        return {**base, "standalone": standalone, "query": standalone}

    def retrieve(s: State) -> State:
        ids = search.search(conn, s["query"], top_k, mode, course=course)
        return {"chunk_ids": pinned(s.get("pin"), ids, top_k)}

    def grade(s: State) -> State:
        chunks = generate.fetch(conn, s["chunk_ids"], course)
        verdict = json.loads(generate.llm([
            {"role": "system", "content": prompts.prompt(GRADE, course)},
            {"role": "user", "content": generate.build_prompt(s["standalone"], chunks)},
        ], model, format=GRADE_SCHEMA))
        return {"relevant": bool(verdict.get("relevant"))}

    def rewrite(s: State) -> State:
        query = generate.llm([
            {"role": "system", "content": prompts.prompt(REWRITE, course)},
            {"role": "user", "content": s["standalone"]},
        ], model)
        return {"query": query, "attempts": s["attempts"] + 1, "prev_ids": s["chunk_ids"]}

    def answer(s: State) -> State:
        text = generate.generate_answer(s["standalone"], generate.fetch(conn, s["chunk_ids"], course), model,
                                        course)
        return {"answer": text, "history": [{"q": s["standalone"], "a": text}]}

    def after_retrieve(s: State) -> str:
        """Skip grading a retry that found (nearly) the same chunks: nothing new to judge."""
        prev = s.get("prev_ids")
        if s["attempts"] and prev and same_results(prev, s["chunk_ids"]):
            return "generate"
        return "grade"

    def after_grade(s: State) -> str:
        if s["relevant"]:
            return "generate"
        return "rewrite" if s["attempts"] < MAX_RETRIES else "generate"

    g = StateGraph(State)
    for name, fn in [("condense", condense), ("retrieve", retrieve), ("grade", grade),
                     ("rewrite", rewrite), ("generate", answer)]:
        g.add_node(name, fn)
    g.add_edge(START, "condense")
    g.add_edge("condense", "retrieve")
    g.add_conditional_edges("retrieve", after_retrieve, ["grade", "generate"])
    g.add_conditional_edges("grade", after_grade, ["generate", "rewrite"])
    g.add_edge("rewrite", "retrieve")
    g.add_edge("generate", END)
    return g.compile(checkpointer=checkpointer)


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with the notes (empty line or Ctrl-D quits).")
    ap.add_argument("--model", default=generate.MODEL)
    ap.add_argument("-k", "--top-k", type=int, default=5)
    ap.add_argument("--course", default=db.COURSE, required=not db.COURSE)
    args = ap.parse_args()

    tracing.setup()
    with db.connect() as conn:
        graph = build(conn, args.model, args.top_k, checkpointer=InMemorySaver(),
                      course=args.course)
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        while True:
            try:
                q = input("\nyou> ").strip()
            except EOFError:
                break
            if not q:
                break
            t0 = time.perf_counter()
            steps = []  # graph.stream yields {node: its update} as each node finishes
            for update in graph.stream({"question": q}, config, stream_mode="updates"):
                for node, out in update.items():
                    steps.append(node + (f" {out['query']!r}" if node == "rewrite" else "")
                                 + (f" {out['relevant']}" if node == "grade" else ""))
            s = graph.get_state(config).values
            print(f"\n{s['answer']}\n")
            if s["standalone"] != q:
                print(f"  (understood as: {s['standalone']})")
            print(f"  steps: {' -> '.join(steps)}   [{time.perf_counter() - t0:.0f}s]")
            print("  sources:", ", ".join(s["chunk_ids"]))


if __name__ == "__main__":
    main()
