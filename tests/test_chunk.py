from pathlib import Path

from studygraph.chunk import chunk_file, clean

TEX = r"""
\chapter{Manifolds}\label{ch:manifolds}
\why{Charts let us do calculus on curved spaces.}
\section{Charts}
\begin{definition}\label{def:chart}
A \defterm{chart}{chart} on $M$ is a homeomorphism $\varphi\colon U\to\R^n$.
\sources{\cite[Ch.~1]{Lee}}
\end{definition}
\begin{intuition}
A chart is a map of a piece of the \useterm{manifold}{manifold}.
\end{intuition}
\begin{theorem}[Inverse function theorem]\label{thm:ift}
If $\dd f_p$ is invertible, $f$ is a local diffeomorphism. \proofin{ift}
\end{theorem}
"""

EX = r"""
\chapter{Manifolds}
\begin{exm}{Worked}{def:chart,thm:ift}{Stereographic projection}
The sphere minus a point is covered by one chart.
\begin{exfigure}\begin{tikzpicture}\draw (0,0) circle (1);\end{tikzpicture}\end{exfigure}
\end{exm}
"""


def write(tmp: Path, rel: str, text: str) -> Path:
    p = tmp / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return p


def test_items_labels_and_context(tmp_path):
    chunks = chunk_file(write(tmp_path, "notes/ch02.tex", TEX), tmp_path)
    kinds = [c.kind for c in chunks]
    assert kinds == ["why", "definition", "intuition", "theorem"]
    d, i, t = chunks[1], chunks[2], chunks[3]
    assert d.labels == ["def:chart", "def:chart"] or d.labels[0] == "def:chart"
    assert d.chapter == "Manifolds" and d.section == "Charts"
    assert "\\sources" not in d.text and "chart on $M$" in d.text
    assert i.refs and i.refs[0] == "def:chart"          # comment linked to its item
    assert t.title == "Inverse function theorem" and t.labels == ["thm:ift"]


def test_example_refs_and_figures(tmp_path):
    (c,) = chunk_file(write(tmp_path, "examples/ex02.tex", EX), tmp_path)
    assert c.source == "examples" and c.refs == ["def:chart", "thm:ift"]
    assert c.title == "Worked: Stereographic projection"
    assert "tikzpicture" not in c.text and "[figure]" in c.text


def test_clean_keeps_maths():
    assert clean(r"\emph{Let} $x^\mu$ \useterm{k}{be} given.") == r"Let $x^\mu$ be given."


def test_terms_defined_and_used(tmp_path):
    chunks = {c.kind: c for c in chunk_file(write(tmp_path, "notes/ch02.tex", TEX), tmp_path)}
    assert chunks["definition"].defines == ["chart"] and chunks["definition"].uses == []
    assert chunks["intuition"].uses == ["manifold"]
    assert chunks["theorem"].defines == chunks["theorem"].uses == []


HISTORY = r"""
\documentclass{book}
\newcommand{\itm}[1]{Item~\ref{N-#1} of the notes}
\begin{document}
\maketitle
\chapter{Impossibility}
\paragraph{Abel (1824).} Niels Henrik Abel published a six-page proof that the general quintic
is not solvable by radicals \cite{Abel1824}; the modern form is \itm{thm:abelruffini}. It was
printed at his own expense and few read it at the time, which is why the story took so long.
\paragraph{Wantzel (1845).} Pierre Wantzel simplified Abel's proof and made it readable for
a wider audience of mathematicians. \folk{He also settled the classical construction problems
with the same algebra, cube doubling and angle trisection.}
\begin{thebibliography}{9}\bibitem{Abel1824} N. H. Abel, 1824.\end{thebibliography}
\end{document}
"""


def test_history_is_split_at_paragraphs_without_preamble_or_citations(tmp_path):
    chunks = chunk_file(write(tmp_path, "history.tex", HISTORY), tmp_path)
    assert [c.source for c in chunks] == ["history", "history"]
    assert [c.section for c in chunks] == ["Abel (1824).", "Wantzel (1845)."]
    abel, wantzel = chunks
    assert abel.refs == ["thm:abelruffini"]
    assert "an item of the notes" in abel.text
    assert "cite" not in abel.text and "documentclass" not in abel.text
    assert "Folklore: He also settled" in wantzel.text and "bibitem" not in wantzel.text
