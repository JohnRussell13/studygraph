"""Split LaTeX lecture notes into retrieval chunks.

One chunk per numbered item (definition, theorem, ...), comment box, physics preview,
"why this chapter" box and worked example, plus the prose between them. Each chunk keeps
its LaTeX labels, so a golden question can name the exact item that answers it.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

ITEM_ENVS = {
    "definition", "theorem", "proposition", "lemma", "corollary", "postulate",
    "remark", "intuition", "physics", "exm",
}
KIND_NAMES = {"intuition": "Comment", "physics": "Physics preview", "exm": "Example"}
DROP_ENVS = {"exfigure", "tikzpicture", "tikzcd", "appproof"}
MIN_PROSE_CHARS = 200


@dataclass
class Chunk:
    id: str
    source: str            # "notes", "examples" or "history"
    file: str
    kind: str              # definition, theorem, intuition, exm, why, prose, ...
    chapter: str
    section: str
    title: str
    labels: list[str] = field(default_factory=list)   # labels defined in the chunk
    refs: list[str] = field(default_factory=list)     # labels an example illustrates
    defines: list[str] = field(default_factory=list)  # term keys defined here (\defterm)
    uses: list[str] = field(default_factory=list)     # term keys used here (\useterm)
    latex: str = ""        # raw LaTeX of the block
    text: str = ""         # cleaned text used for embedding and keyword search


def read_braced(s: str, i: int) -> tuple[str, int]:
    """Return the content of the {...} group starting at s[i] == '{' and the index after it."""
    assert s[i] == "{", s[i:i + 20]
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == "\\":
            continue
        if c == "{" and s[j - 1] != "\\":
            depth += 1
        elif c == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    raise ValueError("unbalanced braces")


def find_env_end(s: str, name: str, start: int) -> int:
    """Index just after the \\end{name} matching the \\begin{name} that ends at start."""
    pat = re.compile(r"\\(begin|end)\{" + re.escape(name) + r"\}")
    depth = 1
    for m in pat.finditer(s, start):
        depth += 1 if m.group(1) == "begin" else -1
        if depth == 0:
            return m.end()
    raise ValueError(f"unclosed environment {name}")


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def drop_envs(s: str) -> str:
    for name in DROP_ENVS:
        while True:
            m = re.search(r"\\begin\{" + name + r"\}", s)
            if not m:
                break
            end = find_env_end(s, name, m.end())
            s = s[:m.start()] + " [figure] " + s[end:]
    return s


def replace_cmd(s: str, cmd: str, fn) -> str:
    """Replace \\cmd{a}{b}... (nargs from fn's arity) using fn(*args)."""
    nargs = fn.__code__.co_argcount
    out, i = [], 0
    pat = re.compile(r"\\" + cmd + r"(?![a-zA-Z])\s*")
    while True:
        m = pat.search(s, i)
        if not m:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:m.start()])
        j, args = m.end(), []
        try:
            for _ in range(nargs):
                while j < len(s) and s[j] in " \n":
                    j += 1
                if j < len(s) and s[j] == "[":          # skip optional argument
                    j = s.index("]", j) + 1
                arg, j = read_braced(s, j)
                args.append(arg)
        except (ValueError, AssertionError):
            out.append(m.group(0))
            i = m.end()
            continue
        out.append(fn(*args))
        i = j


def clean(latex: str) -> str:
    """LaTeX to readable text: keep the maths, drop the markup."""
    s = drop_envs(strip_comments(latex))
    s = replace_cmd(s, "useterm", lambda k, t: t)
    s = replace_cmd(s, "defterm", lambda k, t: t)
    s = replace_cmd(s, "golink", lambda k, t: t)
    s = replace_cmd(s, "mpitem", lambda k, t: t + ";")
    for c in ("emph", "textbf", "textit", "why", "mustpicture", "goback", "lookahead"):
        s = replace_cmd(s, c, lambda t: t)
    for c in ("sources", "label", "proofin", "sketchin", "asideitem", "figfile", "index"):
        s = replace_cmd(s, c, lambda t: "")
    s = re.sub(r"\\(begin|end)\{(exm|definition|theorem|proposition|lemma|corollary|postulate|"
               r"remark|intuition|physics|enumerate|itemize|center)\}(\[[^\]]*\])?", " ", s)
    s = re.sub(r"\[label=[^\]]*\]", " ", s)
    s = re.sub(r"\\item\b", "\n- ", s)
    s = re.sub(r"~", " ", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()


def env_title(name: str, body_start: str) -> tuple[str, list[str], str]:
    """(title, refs, rest) for the arguments right after \\begin{name}."""
    s = body_start
    if name == "exm":
        kind, i = read_braced(s, 0)
        refs, i = read_braced(s, i)
        title, i = read_braced(s, i)
        return f"{kind}: {title}", [r.strip() for r in refs.split(",") if r.strip()], s[i:]
    m = re.match(r"\s*\[([^\]]*)\]", s)
    if m:
        return m.group(1), [], s[m.end():]
    return "", [], s


DEFTERM = re.compile(r"\\defterm\{([^}]*)\}")
USETERM = re.compile(r"\\useterm\{([^}]*)\}")


def terms(latex: str) -> tuple[list[str], list[str]]:
    """(defined, used) term keys, in order of first appearance. \\defterm{key}{text}
    marks where a term is defined, \\useterm{key}{text} every later use; these are
    the edges of the term graph. A term used in the chunk that defines it is not a use."""
    defines = list(dict.fromkeys(DEFTERM.findall(latex)))
    uses = [k for k in dict.fromkeys(USETERM.findall(latex)) if k not in defines]
    return defines, uses


ITM = re.compile(r"\\itm\{([^}]*)\}")


def history_body(raw: str) -> str:
    """history.tex is a standalone document: keep the text between \\begin{document} and
    \\end{document}, without the bibliography, citations and front-matter commands.
    \\itm{label} ("Item ... of the notes") stays: chunk_file turns it into refs."""
    m = re.search(r"\\begin\{document\}(.*?)(\\end\{document\}|$)", raw, re.S)
    s = m.group(1) if m else raw
    s = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", s, flags=re.S)
    s = re.sub(r"\\(maketitle|tableofcontents|mainmatter|frontmatter|smallskip|small|par)\b", "", s)
    s = replace_cmd(s, "addcontentsline", lambda a, b, c: "")
    s = replace_cmd(s, "cite", lambda k: "")
    s = replace_cmd(s, "folk", lambda t: "Folklore: " + t)
    s = replace_cmd(s, "textsc", lambda t: t)
    return s


def chunk_file(path: Path, root: Path) -> list[Chunk]:
    raw = strip_comments(path.read_text())
    top = path.relative_to(root).parts[0].removesuffix(".tex")
    source = top if top in ("examples", "history") else "notes"
    if source == "history":
        raw = history_body(raw)
    rel = str(path.relative_to(root))
    chunks: list[Chunk] = []
    chapter = section = ""
    prose: list[str] = []
    n = 0

    def flush_prose():
        nonlocal prose, n
        text = clean("\n".join(prose))
        if len(text) >= MIN_PROSE_CHARS:
            n += 1
            latex = "\n".join(prose).strip()
            d, u = terms(latex)
            refs = ITM.findall(latex)              # history: the notes' items it points to
            if refs:
                text = clean(ITM.sub("an item of the notes", "\n".join(prose)))
            chunks.append(Chunk(f"{rel}#p{n}", source, rel, "prose", chapter, section,
                                section if source == "history" else "", refs=refs,
                                defines=d, uses=u, latex=latex, text=text))
        prose = []

    # history has no items, just chapters of prose: each \paragraph{...} is a chunk
    headings = "chapter|section|subsection" + ("|paragraph" if source == "history" else "")
    token = re.compile(r"\\(" + headings + r")\*?\{|\\why\{|\\begin\{(" +
                       "|".join(sorted(ITEM_ENVS)) + r")\}")
    i = 0
    while True:
        m = token.search(raw, i)
        if not m:
            prose.append(raw[i:])
            break
        prose.append(raw[i:m.start()])
        if m.group(1):                                   # chapter / section heading
            title, j = read_braced(raw, m.end() - 1)
            flush_prose()
            if m.group(1) == "chapter":
                chapter, section = clean(title), ""
            else:
                section = clean(title)
            i = j
            continue
        if m.group(0).startswith("\\why"):
            body, j = read_braced(raw, m.end() - 1)
            flush_prose()
            n += 1
            d, u = terms(body)
            chunks.append(Chunk(f"{rel}#why", source, rel, "why", chapter, section,
                                "Why this chapter", defines=d, uses=u, latex=body.strip(),
                                text=clean(body)))
            i = j
            continue
        name = m.group(2)
        end = find_env_end(raw, name, m.end())
        block = raw[m.start():end]
        title, refs, rest = env_title(name, raw[m.end():end])
        labels = re.findall(r"\\label\{([^}]*)\}", block)
        # \defterm{key}{...} also defines the label def:key (used by \mpitem and examples)
        defines, uses = terms(block)
        labels += [f"def:{k}" for k in defines]
        flush_prose()
        if name == "intuition" and chunks and chunks[-1].labels:
            refs = list(chunks[-1].labels)   # a comment box explains the item right before it
        n += 1
        cid = f"{rel}#{labels[0]}" if labels else f"{rel}#{name}{n}"
        head = f"{KIND_NAMES.get(name, name.capitalize())}: {clean(title)}" if title else KIND_NAMES.get(name, name.capitalize())
        chunks.append(Chunk(cid, source, rel, name, chapter, section, clean(title),
                            labels, refs, defines, uses, block.strip(), head + "\n" + clean(rest)))
        i = end
    flush_prose()
    return chunks


def corpus_files(root: Path, include_proofs: bool = False) -> list[Path]:
    """notes/*.tex, examples/ex*.tex and, if there, history.tex (for why/how questions:
    searched like the rest but kept out of the term graph)."""
    files = (sorted((root / "notes").glob("*.tex")) + sorted((root / "examples").glob("ex*.tex"))
             + sorted(root.glob("history.tex")))
    skip = {"references.tex"} | (set() if include_proofs else {"appendix-proofs.tex"})
    return [f for f in files if f.name not in skip]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="folder with notes/, examples/ (and history.tex)")
    ap.add_argument("-o", "--out", type=Path, default=Path("data/chunks.jsonl"))
    ap.add_argument("--include-proofs", action="store_true")
    args = ap.parse_args()
    chunks = [c for f in corpus_files(args.root, args.include_proofs)
              for c in chunk_file(f, args.root)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    kinds: dict[str, int] = {}
    for c in chunks:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    print(f"{len(chunks)} chunks -> {args.out}: {kinds}")


if __name__ == "__main__":
    main()
