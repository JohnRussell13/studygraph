# StudyGraph

I write my lecture notes in LaTeX. StudyGraph turns a set of them into a small study website
that runs on your own computer:

- a list of every definition in the notes, and which ones you already know
- for each definition: the notes' explanation, examples, and what you need to know first
- a quiz on it, written by a local AI model from the notes' own examples
- a chat where you can ask about the notes and get answers with references
- a graph showing which definitions build on which

Nothing goes to the internet: the AI model runs on your machine.

## Try it

You need Docker, Ollama and uv installed.

    ollama pull nomic-embed-text && ollama pull qwen2.5:3b
    uv sync
    uv run sg-app

Open http://localhost:8000. Ctrl-C stops it.

## Your own notes

Make a folder `courses/<name>/` with a zip of the notes' LaTeX source. The app reads it the next
time it starts (the first time takes about half an hour). The notes need a fixed LaTeX layout:
`notes/*.tex` with terms marked by `\defterm` and `\useterm`, and `examples/ex*.tex`.

How it works inside: [docs/architecture.md](docs/architecture.md).
