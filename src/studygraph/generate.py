"""Generation: retrieved chunks + question -> answer with citations.

sg-ask "question" retrieves (hybrid by default), then asks a local Ollama
model to answer from those chunks only, citing chunk ids in [brackets], or
to say "Not in the notes." when the chunks don't contain the answer.
"""

import argparse
import contextlib
import os
import re
import time

import ollama

from . import course as prompts, db, search, tracing

MODEL = os.environ.get("SG_CHAT_MODEL", "qwen2.5:3b")
NOT_FOUND = "Not in the notes."

SYSTEM = f"""You answer questions about a set of lecture notes on {{subject}}.
Use ONLY the sources given in the user message, never outside knowledge.
After each claim, cite the id of the source it comes from in square brackets,
e.g. [notes/ch02-manifolds.tex#def:chart].
If the sources do not contain the answer, reply exactly: {NOT_FOUND}
Be concise: a few sentences. Keep LaTeX math as it appears in the sources."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    sources = "\n\n".join(f"[{c['id']}] ({c['kind']})\n{c['text']}" for c in chunks)
    return f"Sources:\n\n{sources}\n\nQuestion: {question}"


def cited_ids(answer: str, allowed: list[str]) -> list[str]:
    """Ids the answer cites, in order, restricted to the sources it was given."""
    found = re.findall(r"\[([^\[\]]+)\]", answer)
    return list(dict.fromkeys(f for f in found if f in allowed))


def fetch(conn, ids: list[str], course: str = db.COURSE) -> list[dict]:
    rows = conn.execute(
        "SELECT id, kind, text FROM chunks WHERE course = %s AND id = ANY(%s)", (course, ids)
    ).fetchall()
    by_id = {r[0]: {"id": r[0], "kind": r[1], "text": r[2]} for r in rows}
    return [by_id[i] for i in ids]  # keep retrieval order


# Running token totals across llm() calls; sg-exp resets it per question.
USAGE = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0}


try:  # tracing is optional (uv --group tracing); without a provider spans are no-ops
    from opentelemetry import trace as _otel

    _tracer = _otel.get_tracer("studygraph")
except ImportError:
    _tracer = None


def llm(messages: list[dict], model: str = MODEL, **kw) -> str:
    """One chat call to the local model: deterministic, room for 5 chunks."""
    if _tracer is None:
        return _llm(messages, model, None, **kw)
    with _tracer.start_as_current_span("ollama.chat") as span:
        return _llm(messages, model, span, **kw)


MAX_TOKENS = 1024  # a small model can repeat itself forever; no answer or summary needs more


def _llm(messages: list[dict], model: str, span, **kw) -> str:
    resp = ollama.chat(model=model, messages=messages,
                       options={"temperature": 0, "num_ctx": 8192, "num_predict": MAX_TOKENS}, **kw)
    text = resp.message.content.strip()
    USAGE["calls"] += 1
    USAGE["prompt_tokens"] += resp.prompt_eval_count or 0
    USAGE["output_tokens"] += resp.eval_count or 0
    if span is not None and span.is_recording():  # OpenInference LLM span attributes
        span.set_attribute("openinference.span.kind", "LLM")
        span.set_attribute("llm.model_name", model)
        for i, m in enumerate(messages):
            span.set_attribute(f"llm.input_messages.{i}.message.role", m["role"])
            span.set_attribute(f"llm.input_messages.{i}.message.content", m["content"])
        span.set_attribute("llm.output_messages.0.message.role", "assistant")
        span.set_attribute("llm.output_messages.0.message.content", text)
        span.set_attribute("input.value", messages[-1]["content"])
        span.set_attribute("output.value", text)
        span.set_attribute("llm.token_count.prompt", resp.prompt_eval_count or 0)
        span.set_attribute("llm.token_count.completion", resp.eval_count or 0)
        span.set_attribute("llm.token_count.total",
                           (resp.prompt_eval_count or 0) + (resp.eval_count or 0))
    return text


def generate_answer(question: str, chunks: list[dict], model: str = MODEL, course: str = db.COURSE) -> str:
    return llm([{"role": "system", "content": prompts.prompt(SYSTEM, course)},
                {"role": "user", "content": build_prompt(question, chunks)}], model)


def is_refusal(text: str) -> bool:
    return text.startswith(NOT_FOUND.rstrip("."))


def answer(conn, question: str, top_k: int = 5, model: str = MODEL, course: str = db.COURSE,
           **search_kw) -> dict:
    t0 = time.perf_counter()
    ids = search.search(conn, question, top_k, course=course, **search_kw)
    t1 = time.perf_counter()
    text = generate_answer(question, fetch(conn, ids, course), model, course)
    t2 = time.perf_counter()
    return {
        "question": question,
        "answer": text,
        "not_found": is_refusal(text),
        "retrieved": ids,
        "cited": cited_ids(text, ids),
        "model": model,
        "retrieve_s": round(t1 - t0, 2),
        "generate_s": round(t2 - t1, 2),
    }


def answer_global(question: str, model: str = MODEL, course: str = db.COURSE) -> dict:
    """--global: answer a broad question from the chapter summaries (term graph), not
    from searched chunks. GraphRAG map-reduces over its summaries because they do not
    fit one prompt; these notes' 17 chapter summaries do, so one call suffices."""
    from . import graph  # lazy: needs the Neo4j container

    t0 = time.perf_counter()
    sources = graph.summaries(course)
    text = generate_answer(question, sources, model, course)
    ids = [s["id"] for s in sources]
    return {"question": question, "answer": text, "not_found": is_refusal(text),
            "retrieved": ids, "cited": cited_ids(text, ids), "model": model,
            "retrieve_s": 0.0, "generate_s": round(time.perf_counter() - t0, 2),
            "contexts": [s["text"] for s in sources]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the notes a question.")
    ap.add_argument("question")
    ap.add_argument("-k", "--top-k", type=int, default=5)
    ap.add_argument("-m", "--mode", choices=search.MODES, default="hybrid")
    ap.add_argument("--kind", action="append", dest="kinds", metavar="KIND")
    ap.add_argument("--source", choices=["notes", "examples", "history"])
    ap.add_argument("--course", default=db.COURSE, required=not db.COURSE)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--global", dest="scope_global", action="store_true",
                    help="broad question: answer from the chapter summaries, not from search")
    args = ap.parse_args()

    tracing.setup()
    # Root span for the whole ask, so Phoenix shows question, sources and answer
    # together, with the LLM span from llm() nested under it.
    root = _tracer.start_as_current_span("sg-ask") if _tracer else contextlib.nullcontext()
    with db.connect() as conn, root as span:
        r = (answer_global(args.question, args.model, args.course) if args.scope_global else
             answer(conn, args.question, args.top_k, args.model, args.course,
                    mode=args.mode, kinds=args.kinds, source=args.source))
        if span is not None and span.is_recording():
            span.set_attribute("openinference.span.kind", "CHAIN")
            span.set_attribute("input.value", args.question)
            span.set_attribute("output.value", r["answer"])
            span.set_attribute("sg.retrieved", r["retrieved"])  # our own key: chunk ids
    print(r["answer"], "\n")
    print("retrieved:", *r["retrieved"], sep="\n  ")
    print(f"\n{r['model']}: retrieve {r['retrieve_s']}s, generate {r['generate_s']}s")


if __name__ == "__main__":
    main()
