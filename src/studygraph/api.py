"""sg-api: the RAG agent over HTTP (FastAPI).

    uv run sg-api                      # http://localhost:8000/docs (interactive)
    curl -s localhost:8000/ask -H 'content-type: application/json' \\
         -d '{"question": "What is a Killing vector field?"}'

POST /ask
  question   the user's question
  pipeline   "agent" (default: condense, retrieve, grade, retry, generate)
             or "plain" (one search, one LLM call)
  mode       search mode: hybrid (default), dense, sparse, rerank, graph
             (graph: hybrid + definitions of the terms the top chunks use)
  scope      "local" (default: answer from searched chunks) or "global"
             (broad question: answer from the chapter summaries)
  thread_id  agent only: send back the id from a previous answer to ask a
             follow-up in the same conversation (history is kept in memory)
GET /health  database reachable, number of chunks
GET /        the learning web app (learn.py): pick a course, then its knowledge
             map, quizzes and graph under /learn/<course>/

sg-app does what sg-api does, after starting the Docker databases and building
(in the background) every course in courses/ that is new or changed.

The handlers are plain `def`, so FastAPI runs them in its thread pool: the
Ollama and Postgres calls block, and each request gets its own connection.
"""

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from . import agent, course, db, generate, learn, search, tracing


@asynccontextmanager
async def lifespan(app: FastAPI):
    tracing.setup()  # with SG_TRACE=1, every request becomes a trace in Phoenix
    yield


app = FastAPI(lifespan=lifespan, title="studygraph",
              description="Questions about LaTeX notes on general relativity, "
                          "answered from the notes with citations.")
_threads = InMemorySaver()  # conversation state per thread_id, for the agent
app.mount("/static", StaticFiles(directory=learn.HERE / "static"), name="static")
app.include_router(learn.router)  # the learning web app: /learn


class AskRequest(BaseModel):
    question: str = Field(min_length=1, examples=["What is a Killing vector field?"])
    pipeline: str = Field("agent", pattern="^(agent|plain)$")
    mode: str = "hybrid"
    scope: str = Field("local", pattern="^(local|global)$")
    thread_id: str | None = None


class Source(BaseModel):
    id: str
    cited: bool


class AskResponse(BaseModel):
    answer: str
    not_found: bool
    sources: list[Source]
    understood_as: str | None = None  # agent: the question made self-contained
    thread_id: str | None = None


@app.get("/health")
def health() -> dict:
    with db.connect() as conn:
        n = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return {"status": "ok", "chunks": n}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    if req.mode not in search.MODES:
        raise HTTPException(422, f"mode must be one of {sorted(search.MODES)}")
    with db.connect() as conn:
        if req.scope == "global":
            r = generate.answer_global(req.question)
            text, ids, understood, thread = r["answer"], r["retrieved"], None, None
        elif req.pipeline == "plain":
            r = generate.answer(conn, req.question, mode=req.mode)
            text, ids, understood, thread = r["answer"], r["retrieved"], None, None
        else:
            thread = req.thread_id or str(uuid.uuid4())
            graph = agent.build(conn, checkpointer=_threads, mode=req.mode)
            s = graph.invoke({"question": req.question}, {"configurable": {"thread_id": thread}})
            text, ids, understood = s["answer"], s["chunk_ids"], s["standalone"]
    cited = set(generate.cited_ids(text, ids))
    return AskResponse(answer=text, not_found=generate.is_refusal(text),
                       sources=[Source(id=i, cited=i in cited) for i in ids],
                       understood_as=understood, thread_id=thread)


def main() -> None:
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)


def app_main() -> None:
    """sg-app: databases up, new or changed courses built in the background, then serve."""
    import subprocess
    import threading

    compose = Path(__file__).resolve().parents[2] / "compose.yaml"
    subprocess.run(["docker", "compose", "-f", str(compose), "up", "-d", "--wait"], check=False)

    def built(c: course.Course) -> None:  # the app caches a course's graph and macros
        learn.definitions.cache_clear()
        learn.course_macros.cache_clear()

    threading.Thread(target=course.build_all, args=(generate.MODEL, built), daemon=True).start()
    main()


if __name__ == "__main__":
    main()
