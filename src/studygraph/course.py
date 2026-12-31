"""sg-course: a folder of notes -> a searchable course.

A course is a folder courses/<name>/ (gitignored) with your PDFs and one zip of
their LaTeX source: notes/, examples/ and optionally history.tex (searched for
why/how questions, kept out of the term graph). Building it:

    unzip -> chunk -> embed into Postgres -> term graph in Neo4j -> LLM summaries

    uv run sg-course list               # courses and whether they are built
    uv run sg-course build galois       # build one (skipped if the zip is unchanged)
    uv run sg-course build --all        # every new or changed course

Each course keeps its own files in courses/<name>/: src/ (the unzipped LaTeX) and
data/ (chunks, LLM summary cache, and the learning app's progress and quizzes).
Postgres and Neo4j are shared; every row and node is tagged with the course name.

An optional courses/<name>/course.toml names the course and tunes the prompts:

    title = "Galois theory"
    subject = "Galois theory and the solvability of polynomial equations"
    terms = "the precise mathematical terms"     # what search queries should use
    [rewrite_example]                             # one example for the query rewriter
    question = "why can't the quintic be solved like the quartic?"
    query = "solvable group radical extension Abel-Ruffini"

The prompts say "lecture notes on {subject}" (default: the title), so the same
code serves notes on any subject.
"""

import argparse
import hashlib
import json
import os
import shutil
import time
import tomllib
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(os.environ.get("SG_COURSES", "courses"))


@dataclass
class Course:
    name: str
    dir: Path

    @property
    def zip(self) -> Path | None:
        zips = sorted(self.dir.glob("*.zip"))
        return zips[0] if len(zips) == 1 else None

    src = property(lambda self: self.dir / "src")
    data = property(lambda self: self.dir / "data")
    chunks = property(lambda self: self.data / "chunks.jsonl")
    llm_cache = property(lambda self: self.data / "graph_llm.json")
    progress = property(lambda self: self.data / "progress.db")
    quiz = property(lambda self: self.data / "quiz.json")
    stamp = property(lambda self: self.data / "built.json")

    @property
    def root(self) -> Path:
        """The unzipped folder with notes/ in it (a zip often wraps everything in one folder)."""
        found = sorted((p for p in self.src.glob("**/notes") if p.is_dir()), key=lambda p: len(p.parts))
        return found[0].parent if found else self.src

    @property
    def preamble(self) -> Path:
        return self.root / "preamble.tex"

    @property
    def macro_files(self) -> list[Path]:
        """LaTeX files whose \\newcommand math macros the app gives KaTeX."""
        return [p for p in (self.preamble, self.root / "macros.tex") if p.exists()]

    @property
    def info(self) -> dict:
        """title and subject from course.toml; both default to the folder name."""
        toml = self.dir / "course.toml"
        info = tomllib.loads(toml.read_text()) if toml.exists() else {}
        title = info.get("title") or self.name.replace("-", " ").replace("_", " ").capitalize()
        return {**info, "title": title, "subject": info.get("subject") or title}

    @property
    def title(self) -> str:
        return self.info["title"]

    def status(self) -> str:
        """ready, new (never built), changed (zip differs from the last build) or no zip."""
        if self.zip is None:
            return "no zip"
        if not self.stamp.exists() or not in_database(self.name):
            return "new"
        return "ready" if json.loads(self.stamp.read_text())["zip_sha"] == sha(self.zip) else "changed"


def in_database(name: str) -> bool:
    """Postgres has chunks for this course (false after the database volume was reset)."""
    from . import db

    try:
        with db.connect() as conn:
            return conn.execute("SELECT 1 FROM chunks WHERE course = %s LIMIT 1", (name,)).fetchone() is not None
    except Exception:  # no chunks table yet, or no course column (before courses)
        return False


def prompt(text: str, name: str) -> str:
    """A prompt with the course's {subject}, {terms} and {example} filled in."""
    info = Course(name, ROOT / name).info
    ex = info.get("rewrite_example")
    example = f"Example\nQuestion: {ex['question']}\nQuery: {ex['query']}\n\n" if ex else ""
    return (text.replace("{subject}", info["subject"])
            .replace("{terms}", info.get("terms", "the precise technical terms"))
            .replace("{example}", example))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


# The app builds courses in a background thread: name -> "building" or "failed: <error>".
builds: dict[str, str] = {}


def build_all(model: str, on_built=None) -> None:
    """Build every new or changed course, one after another (sg-app runs this at start)."""
    for c in courses():
        if c.status() in ("new", "changed"):
            builds[c.name] = "building"
            try:
                build(c, model)
                builds.pop(c.name)
                if on_built:
                    on_built(c)
            except BaseException as e:  # SystemExit from build() included: keep the app up
                builds[c.name] = f"failed: {e}"
                print(f"{c.name}: build failed: {e}", flush=True)


def courses(root: Path = ROOT) -> list[Course]:
    return [Course(d.name, d) for d in sorted(root.iterdir()) if d.is_dir()] if root.exists() else []


def get(name: str, root: Path = ROOT) -> Course:
    c = Course(name, root / name)
    if not c.dir.is_dir():
        raise SystemExit(f"no course folder {c.dir}")
    return c


def unzip(zip_path: Path, dest: Path) -> None:
    """Fresh copy of the zip's contents in dest; refuses paths that leave dest."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.namelist():
            if not (dest / member).resolve().is_relative_to(dest.resolve()):
                raise SystemExit(f"unsafe path in {zip_path.name}: {member}")
        z.extractall(dest)


def build(c: Course, model: str, force: bool = False) -> None:
    from . import chunk, graph, ingest  # heavy imports only when building

    status = c.status()
    if status == "no zip":
        raise SystemExit(f"{c.dir}: needs exactly one .zip with the LaTeX source")
    if status == "ready" and not force:
        print(f"{c.name}: up to date")
        return
    t0 = time.perf_counter()
    print(f"{c.name}: building ({status})", flush=True)
    unzip(c.zip, c.src)
    chunks = [x for f in chunk.corpus_files(c.root) for x in chunk.chunk_file(f, c.root)]
    if not chunks:
        raise SystemExit(f"{c.name}: no notes/*.tex found in {c.zip.name}")
    c.data.mkdir(exist_ok=True)
    with c.chunks.open("w") as fh:
        fh.writelines(json.dumps(asdict(x), ensure_ascii=False) + "\n" for x in chunks)
    by_source: dict[str, int] = {}
    for x in chunks:
        by_source[x.source] = by_source.get(x.source, 0) + 1
    print(f"  {len(chunks)} chunks {by_source}", flush=True)
    ingest.ingest(c.chunks, c.name)
    graph.load(c.chunks, c.name, c.llm_cache)
    graph.summarize(c.chunks, model, c.name, c.llm_cache)
    c.stamp.write_text(json.dumps({"zip_sha": sha(c.zip), "built": time.strftime("%Y-%m-%d %H:%M")}))
    print(f"{c.name}: ready in {time.perf_counter() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="courses and their build status")
    p = sub.add_parser("build", help="build a course (or --all)")
    p.add_argument("name", nargs="?")
    p.add_argument("--all", action="store_true", help="every course that is new or changed")
    p.add_argument("--force", action="store_true", help="rebuild even if the zip is unchanged")
    p.add_argument("--model", default=os.environ.get("SG_CHAT_MODEL", "qwen2.5:3b"))
    args = ap.parse_args()
    if args.cmd == "list":
        for c in courses():
            print(f"{c.name:20} {c.status()}")
    elif args.all:
        for c in courses():
            if c.status() != "no zip":
                build(c, args.model, args.force)
    elif args.name:
        build(get(args.name), args.model, args.force)
    else:
        ap.error("build needs a course name or --all")


if __name__ == "__main__":
    main()
