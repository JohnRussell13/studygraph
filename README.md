# studygraph

Turn LaTeX lecture notes into a study app: a knowledge map of the definitions, a graph of what
needs what, quizzes written and graded from the notes' own examples, and a chat that answers from
the notes with citations. Everything runs locally and free: open models through Ollama,
Postgres + pgvector and Neo4j in Docker, Arize Phoenix for traces and experiments.

It grew out of [gen-rel-rag](https://github.com/JohnRussell13/gen-rel-rag), the retrieval agent
and evaluation suite it is built on; that repository keeps the RAG and evals part on its own.
The first notes it was built for are on general relativity and its mathematical foundations.

Bring your own notes, on any subject: physics, geography, chemistry, linguistics, history. They
need to be LaTeX with the structure described in [Your notes](#your-notes). No notes ship with
this repository; your courses live in a gitignored `courses/` folder.

## Quick start

Needs Docker, [Ollama](https://ollama.com) and [uv](https://docs.astral.sh/uv/).

```bash
ollama pull nomic-embed-text && ollama pull qwen2.5:3b
uv sync
mkdir -p courses/my-course        # put your PDFs and one .zip of their LaTeX source here
uv run sg-app                     # http://localhost:8000
```

`sg-app` starts Postgres and Neo4j in Docker, builds every new or changed course in the
background (unzip, chunk, embed, term graph, LLM summaries) and serves the app. The front page
lists your courses; a course opens once it is built. The first build is the slow part: about
half an hour for 300 chunks on a 4-core CPU without a GPU, mostly the LLM writing summaries.
Later starts skip courses whose zip has not changed.

To stop: Ctrl-C stops the app; the databases keep running in Docker until `docker compose stop`
(their data stays, so the next start is quick).

## Your notes

One folder per course in `courses/`, holding your PDFs (not read, kept for you) and **one zip**
of the LaTeX source. Inside the zip (a single top folder is fine):

| Path | What the app reads |
|---|---|
| `notes/*.tex` | The notes: `\chapter`, `\section`, and numbered environments `definition`, `theorem`, `proposition`, `lemma`, `corollary`, `postulate`, `remark`, plus `intuition` boxes (explain the item before them) and a `\why{...}` box per chapter. Terms are marked where they are defined, `\defterm{key}{text}`, and where they are used later, `\useterm{key}{text}`: these marks are the knowledge map and the prerequisite graph. |
| `examples/ex*.tex` | Worked examples, `\begin{exm}{kind}{label,label}{title}`, linked to the items they illustrate. The quizzes are written from them. |
| `history.tex` | Optional: the story of the subject. Searched by the chat for why/how questions, kept out of the graph. Each `\paragraph` is one chunk. |
| `preamble.tex`, `macros.tex` | Their `\newcommand` and `\DeclareMathOperator` math macros are given to KaTeX, so formulas render with your notation. |

An optional `courses/<name>/course.toml` names the course and tunes the prompts, which say
"lecture notes on {subject}":

```toml
title = "Galois theory"
subject = "Galois theory and the solvability of polynomial equations"
terms = "the precise mathematical terms"          # what rewritten search queries should use
[rewrite_example]                                  # one example for the query rewriter
question = "why can't the quintic be solved like the quartic?"
query = "solvable group radical extension Abel-Ruffini theorem"
```

![Architecture](docs/architecture.png)

*The same three-lane picture a large deployment would have. Solid boxes are built here; dashed
boxes are what scale (many users, many documents) would add.*

## How it works

Numbers in this and the following sections are for the first course, notes on general relativity.

| Stage | What | Code |
|---|---|---|
| Chunk | LaTeX-aware: one chunk per definition, theorem, comment box, worked example, keeping its `\label`s and never splitting an equation. 684 chunks. | `chunk.py` (`sg-chunk`) |
| Index | `nomic-embed-text` embeddings (768-d) in Postgres + pgvector, plus a weighted full-text index. | `ingest.py`, `db.py`, `embed.py` |
| Search | **Hybrid**: dense (cosine) and sparse (Postgres full-text, OR-ed terms) top 20 each, fused with reciprocal rank fusion (k = 60). Optional cross-encoder **rerank** (`bge-reranker-base`). Filters by kind and source. | `search.py`, `rerank.py` |
| Answer | `qwen2.5:3b` answers from the top 5 chunks only, citing chunk ids, or says "Not in the notes." | `generate.py` (`sg-ask`) |
| Agent | LangGraph: condense the follow-up with chat history → retrieve → LLM grade → rewrite and retry once (skipped if the retry finds the same chunks) → generate. The grader only triggers the retry; it never refuses on its own. | `agent.py` (`sg-chat`) |
| API | FastAPI `POST /ask` (agent or plain, `thread_id` for follow-ups), `GET /health`. | `api.py` (`sg-api`) |
| Traces | OpenTelemetry → Phoenix: one span per graph node and per LLM call (prompt, output, tokens). | `tracing.py` |
| Evals | Golden set as a Phoenix dataset; every setup is a Phoenix experiment, scored per question. | `experiments.py` (`sg-exp`) |
| Term graph | The notes mark every defined term (`\defterm`) and every later use (`\useterm`). Neo4j holds the resulting graph (228 terms, 723 "uses" edges) under the chapter → section hierarchy, with chapter-to-chapter dependency edges and LLM-written section and chapter summaries. | `graph.py` (`sg-graph`) |
| Learning app | Web app on the term graph: knowledge map, definition cards, a chat with the agent about the open definition, LLM-written quizzes, a prerequisite graph. See [Learning app](#learning-app). | `learn.py`, `quiz.py`, `quiz_review.py` |
| Graph in retrieval | Search mode `graph`: hybrid top 5, plus up to 3 definitions of the terms those chunks use. `--global`: broad questions are answered from the 17 chapter summaries instead of searched chunks (GraphRAG map-reduces over its summaries; these fit one prompt). | `search.py`, `generate.py` |

## Learning app

The app (FastAPI + Jinja templates + htmx, math rendered by KaTeX with the notes' own macros)
starts at a front page listing the courses; each course's pages are under `/learn/<course>/`. The unit of
learning is a **definition box**: terms defined together (subspace and product topology) are
learned together, so the 228 terms become 120 entries.

| View | What it does |
|---|---|
| Learn | Knowledge map (chapter → section → definition, in reading order) and a card per definition: the definition, the notes' intuition box, what it needs and what it unlocks, worked examples. Each definition is *known*, *ready* (everything it needs is known) or *locked*; progress lives in a SQLite file per course. |
| Chat | "Ask the notes" next to the card: the RAG agent with the open definition pinned as its first source. One LangGraph thread per card, so follow-ups work. |
| Quiz | Per definition, 1 multiple-choice and 2 free-text questions, written by the local model from the definition, its intuition box and its worked examples. Free-text answers are graded by the model against the same material (correct / partly / wrong, with feedback). 2 correct answers mark the definition known. "New questions" writes another set, avoiding earlier ones. |
| Graph | Every definition and what it needs (vis-network), coloured by status, filtered by chapter or section. Left-to-right layout (column = longest chain of prerequisites) or a free network. |

How the pieces are built:

- **Prerequisites come from the term graph.** Definition A needs B when one of A's terms uses one
  of B's. For the general relativity notes the result is a DAG: all 342 arrows point back in the notes. Other notes
  might have cycles, so on load each cycle is broken at its most forward-pointing arrow. That arrow
  stays in Neo4j (graph RAG still sees it) and is drawn dashed in the app, but does not lock
  anything.
- **Quiz output is constrained.** The model fills a JSON schema with exact list sizes; questions
  that list their options in the question text are rejected; LaTeX backslashes are repaired
  before JSON parsing (`\textbf` would otherwise become a tab and "extbf"). Sets are cached by the
  material's hash.
- **Bad questions are flagged, then judged offline.** Under each answered question the student
  can flag it with a comment. `sg-quiz-review` uploads the flags to Phoenix as a dataset and runs
  a judge model as an experiment: `flag_confirmed`, `grader_agrees` (the app's grade against the
  judge) and the kind of problem (bad question, wrong model answer, unfair grade), split by
  question type. It is the small-scale version of logging events to a stream and judging them in
  a batch job with a stronger model.
- **Known limit:** a 3B model writes plausible but sometimes wrong questions and model answers
  (e.g. a multiple-choice question with three correct options). Grounding the questions in the
  notes' own examples helped more than prompt rules; a bigger model is the real fix, and the
  flags measure the difference.

## Evaluation

**Golden set** (private, `data/golden.jsonl`): 35 hand-written questions, each with the ids of
*every* chunk that answers it and a reference answer. 23 lookups, 4 follow-ups (with chat
history), 3 vague questions and 5 that the notes do not cover, which must be refused.

**Metrics** (formulas in `metrics.py`):

| Retrieval (no LLM) | Answers |
|---|---|
| hit@5, recall@5, precision@5, MRR, nDCG@5 against the gold chunk ids | refusal ok, similarity to the reference answer (embeddings), gold in sources, cites gold, citations valid, LLM calls, tokens; **Ragas** faithfulness and context recall (LLM judge); for the agent, grader confusion (tp/fp/fn/tn) and retries (unneeded / rescued / no help) |

**Results** on the 35-question set (`qwen2.5:3b` answering and judging, CPU only):

Retrieval (30 answerable questions; median time per question):

| Search | hit@5 | recall@5 | precision@5 | MRR | nDCG@5 | time |
|---|---|---|---|---|---|---|
| dense (vectors) | **0.93** | **0.81** | **0.33** | 0.71 | 0.67 | 0.03 s |
| sparse (full-text) | 0.67 | 0.52 | 0.23 | 0.54 | 0.46 | <0.01 s |
| hybrid (RRF) | 0.83 | 0.69 | 0.29 | 0.65 | 0.59 | 0.03 s |
| hybrid + rerank | 0.87 | 0.72 | 0.30 | **0.75** | **0.67** | 5.6 s |

Answers (all 35 questions; Ragas metrics over the 30 answerable ones):

| Pipeline | refusal ok | similarity | gold in sources | cites gold | faithfulness | context recall | LLM calls | tokens | time |
|---|---|---|---|---|---|---|---|---|---|
| plain (search + answer) | 1.00 | 0.86 | 0.83 | 0.53 | 0.61 | 0.77 | 1.0 | 990 | 19 s |
| agent | 1.00 | 0.87 | 0.87 | 0.67 | 0.59 | 0.83 | 2.6 | 2253 | 38 s |
| agent + retry fix | 0.97 | 0.87 | 0.87 | 0.66 | — | — | 2.5 | 1989 | 40 s |

Term graph (45-question set: 5 new *prerequisite* questions, whose answer needs the definition
of a term the question does not name, and 5 new *global* questions about the notes as a whole):

| Retrieval, 8 chunks each | recall@8, prerequisite | recall@8, all 35 answerable | hit@8, all |
|---|---|---|---|
| hybrid | 0.17 | **0.71** | **0.86** |
| hybrid top 5 + 3 graph definitions | **0.60** | 0.69 | 0.80 |

| Answers | context recall | faithfulness | similarity | time |
|---|---|---|---|---|
| prerequisite: plain hybrid | 0.38 | 0.37 | 0.88 | 21 s |
| prerequisite: plain graph | **0.75** | 0.34 | 0.90 | 28 s |
| global: plain hybrid | 0.60 | 0.50 | 0.87 | 25 s |
| global: `--global` (chapter summaries) | **0.87** | 0.57 | 0.87 | 7 s |

Five questions per row is a demo, not a benchmark, and the prerequisite gold comes from the
same markup the graph is built from.

Agent components: the grader was right on 30 of 35 questions (24 true positives, 6 true
negatives, 3 false positives, 2 false negatives). 8 questions triggered a retry: 6 found nothing
new and 2 were unneeded. The retry fix skips the second grade when the retry returns the same
chunks, which cut tokens by 12% without changing answer quality (one more refusal is within the
noise of 35 questions). The similarity floor (mean similarity between unrelated golden answers) is 0.70.

## Findings

- **Hybrid search did not beat dense alone** on these notes: the keyword side has no IDF
  (`ts_rank`, not BM25) and pulls in example chunks that share words. Dense alone has the best
  recall; a true BM25 keyword side is the obvious next experiment.
- **The reranker improves ranking, at a price.** On the 35-question set it lifts MRR from 0.65 to
  0.75 (the first answering chunk moves up), but barely recall, and costs 5.6 s per question
  instead of 30 ms. On the first 10 questions the gain was within noise (0.74 → 0.76) and 50
  candidates instead of 20 changed nothing but the time. It stays an optional mode.
- **A 3B judge is the weak link.** Our first hand-written judge and Ragas disagreed by 0.42 on
  average on faithfulness, and Ragas is not deterministic with it. A larger judge would be the
  first upgrade; here the evals are a working pipeline, not a final verdict.
- **The agent beats the plain pipeline where it matters**: it cites a gold chunk in 67% of
  answers vs 53%, and the follow-up questions only work with its condense step, for 2.6× the
  LLM calls.
- **The grader must not refuse.** A strict small grader rejected good chunks; letting it only
  trigger a retry, and letting the generator refuse, fixed refusals of answerable follow-ups.
- **Leiden communities lost to the author's chapters.** GraphRAG groups terms with Leiden
  community detection. On these notes it found 8 top communities (modularity 0.53) that mostly
  rediscovered the chapters, and its lower levels had no meaningful topic. Notes written with
  care already carry their topic hierarchy, so the graph uses chapter → section → term; Leiden
  is for corpora without one.
- **The graph helps the questions it was built for, and only those.** Adding the definitions of
  used terms raises prerequisite recall from 0.17 to 0.60, but on ordinary lookups the 3 added
  chunks push out hybrid's ranks 6–8, which sometimes held the gold (hit@8 0.86 → 0.80). So it is
  a mode, not the default. With 8 sources the 3B model also stopped citing in 4 of 5 answers:
  more context is not free for a small model.
- **Summaries beat search for questions about the whole.** For "what route do the notes take"
  questions, the chapter summaries cover the golden answer far better than 5 searched chunks
  (context recall 0.60 → 0.87), in a third of the time (no embedding or search).
- **Incomplete gold labels look like grader errors.** A "false positive" turned out to be a
  correct chunk missing from the gold list, which is why the golden set lists every answering chunk.

## Command line

The app is all most people need. The command-line tools work on one course at a time: pass
`--course <name>` or set `SG_COURSE`. Examples below use the general relativity course.

```bash
docker compose up -d                                  # Postgres + pgvector, Neo4j
uv run sg-course list                                 # courses and whether they are built
uv run sg-course build gen-rel                        # unzip, chunk, embed, graph, summaries
export SG_COURSE=gen-rel

uv run sg-search "What is a Killing vector field?"    # top chunks
uv run sg-ask "What is a Killing vector field?"       # one answer with citations
uv run sg-chat                                        # multi-turn agent
uv run sg-api                                         # the app without building; API at /docs
```

Traces and experiments (Phoenix UI at http://localhost:6006):

```bash
uv run --group tracing phoenix serve
SG_TRACE=1 uv run --group tracing sg-chat            # every turn becomes a trace

uv run --group tracing sg-exp retrieval               # -m dense|sparse|hybrid|rerank
uv run --group tracing --group ragas sg-exp answers --pipeline agent
uv run --group tracing sg-exp summary                 # the table above
```

Term graph (Neo4j Browser at http://localhost:7474, user `neo4j`, password `sg-graph`; every node
carries its `course`):

```bash
uv run sg-ask -m graph "What is a gauge potential?"   # + definitions of used terms
uv run sg-ask --global "Which physics topics do the notes cover?"
```

```cypher
MATCH (c:Chapter {course: 'gen-rel'}) RETURN c ORDER BY c.order    // double-click to drill down
MATCH p = (:Chapter {course: 'gen-rel'})-[:USES]->(:Chapter) RETURN p   // which chapter builds on which
MATCH p = (:Term {course: 'gen-rel', name: 'geodesic'})-[:USES*]->(:Term) RETURN p   // prerequisites
```

Flagged quiz questions, judged by a (stronger) model as a Phoenix experiment:

```bash
uv run --group tracing sg-quiz-review                 # --model M
```

The reranker needs `--group rerank` (fastembed, about 1 GB model download on first use).
Tests: `uv run --group dev pytest`.

## Layout

```
src/studygraph/
  chunk.py ingest.py db.py embed.py     ingestion and index
  search.py rerank.py                   hybrid search, cross-encoder rerank
  generate.py agent.py api.py           answering: plain, LangGraph agent, FastAPI
  tracing.py                            Phoenix / OpenTelemetry
  experiments.py metrics.py             evals: Phoenix experiments, metric formulas
  graph.py                              term graph in Neo4j
  course.py                             courses/: build status, sg-course, prompt subject
  learn.py quiz.py quiz_review.py       learning app: pages, quizzes, flag review
  templates/ static/                    its Jinja templates and CSS
tests/                                  unit tests (no database or model needed)
docs/architecture.png
```
