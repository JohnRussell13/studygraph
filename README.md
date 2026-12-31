# StudyGraph

Turn your LaTeX lecture notes into a study app: a map of the definitions, a graph of what needs
what, quizzes from the notes' own examples, and a chat that answers from the notes. Runs locally
(Ollama, Docker). The retrieval and evals behind it: [gen-rel-rag](https://github.com/JohnRussell13/gen-rel-rag).

```bash
ollama pull nomic-embed-text && ollama pull qwen2.5:3b
uv sync
mkdir -p courses/my-course       # your PDFs + one .zip of their LaTeX source
uv run sg-app                    # http://localhost:8000; Ctrl-C stops, docker compose stop for the databases
```

The zip holds `notes/*.tex` (terms marked with `\defterm` and `\useterm`), `examples/ex*.tex`
and optionally `history.tex`. An optional `courses/my-course/course.toml` sets `title` and
`subject`. The first build takes about half an hour.
