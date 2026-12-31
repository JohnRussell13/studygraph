# How StudyGraph works

## Building a course

`sg-app` (or `sg-course build <name>`) turns `courses/<name>/` into a course:

1. **Unzip** the LaTeX source into `courses/<name>/src/`.
2. **Chunk**: one chunk per definition, theorem, comment box, worked example and stretch of prose,
   keeping its `\label`s; `history.tex` is split at its `\paragraph`s.
3. **Embed** the chunks (`nomic-embed-text`) into Postgres + pgvector, with a full-text index.
4. **Term graph** in Neo4j: `\defterm{key}` marks where a term is defined, `\useterm{key}` every
   later use. Chapters, sections, terms and "uses" links; history is left out.
5. **Summaries**: the local model names untitled chunks and summarises sections and chapters
   (cached, so a rebuild only pays for what changed).

Postgres and Neo4j are shared by all courses: every row and node carries its course name. Each
course keeps its progress, quiz cache and LLM cache in `courses/<name>/data/`.
`courses/<name>/course.toml` names the subject, which every prompt uses
("lecture notes on {subject}").

## The app

The unit of learning is a **definition box**: terms defined together are learned together. Each
is *known*, *ready* (everything it needs is known) or *locked*.

- **Chat**: the retrieval agent from [gen-rel-rag](https://github.com/JohnRussell13/gen-rel-rag)
  (hybrid search, then grade, rewrite and retry, then answer with citations), with the open
  definition pinned as its first source. One conversation per card, so follow-ups work.
- **Quiz**: 1 multiple-choice and 2 free-text questions per set, written from the definition, its
  comment box and its worked examples; free-text answers are graded against the same material.
  2 correct answers mark the definition known.
- **Graph**: every definition and what it needs, left to right by depth or as a free network.

## Design notes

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
