"""Quiz questions for the learning app, written and graded by the local model.

Questions are written from the definition plus the notes' own intuition box and
worked examples for it (learn._material), so they ask about concrete objects from
the notes rather than invented counterexamples.

A quiz on one definition chunk is a set of QUESTIONS questions:

    choice  multiple choice: 4 options, one right, a one-sentence reason (graded exactly)
    open    free text: the student writes an answer; the model grades it against the
            definition and a reference answer: correct / partly / wrong, with feedback

Sets are cached in data/quiz.json per chunk (keyed by its content hash). "New
questions" writes another set, told not to repeat the earlier ones; the quiz shows
the newest set.

Multiple-choice options are shuffled (the model tends to put the right one first),
with a fixed seed, so a set always shows the same order.
"""

import hashlib
import json
import random
import re
import threading
from pathlib import Path

from . import course as prompts, db, generate

CACHE = Path("data/quiz.json")
CHOICE, OPEN = 1, 2
QUESTIONS = CHOICE + OPEN
PASS = 2  # correct answers (of QUESTIONS) that mark the definition known
_lock = threading.Lock()  # sg-api serves requests in threads: one read-modify-write of the cache at a time

PROMPT = f"""You write quiz questions for a student learning from lecture notes on {{subject}}.
You get a DEFINITION from the notes and, when the
notes have them, its INTUITION box and worked EXAMPLEs. Write:

- {CHOICE} multiple-choice question: exactly 4 options, exactly one correct; the wrong ones
  are plausible mistakes. "answer" is the index (0-3) of the correct option, "explain" one
  sentence saying why it is correct.
- {OPEN} open questions the student answers in a sentence or two, with a short model answer.

Build the questions on the concrete material: a specific object or example from the EXAMPLEs
(does it satisfy the definition, and why? what does the example show?), or the idea in the
INTUITION. Only without examples, ask about a standard example the definition applies to.
Every model answer must contain the concrete reason or object, taken from the material, and
must not just restate the question. Do not ask the student to pick or restate the definition,
and do not ask "what happens if a condition is dropped".
Put the options only in "options", never in the question text.
Keep LaTeX math in $...$, as in the notes."""

SCHEMA = {
    "type": "object",
    "properties": {
        "choice": {"type": "array", "minItems": CHOICE, "maxItems": CHOICE, "items": {
            "type": "object",
            "properties": {"question": {"type": "string"},
                           "options": {"type": "array", "minItems": 4, "maxItems": 4,
                                       "items": {"type": "string"}},
                           "answer": {"type": "integer"}, "explain": {"type": "string"}},
            "required": ["question", "options", "answer", "explain"]}},
        "open": {"type": "array", "minItems": OPEN, "maxItems": OPEN, "items": {
            "type": "object",
            "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
            "required": ["question", "answer"]}},
    },
    "required": ["choice", "open"],
}

GRADE = """You grade a student's answer to a quiz question about lecture notes on {subject}.
Judge it against the material from the notes and the model answer. The student may use
other words or a different correct example; judge the substance. If the model answer is wrong or does not answer the question, judge by the
material instead and do not penalise the student for disagreeing with it.

verdict: "correct" (right and complete enough), "partly" (on the right track, but something
important is missing or wrong) or "wrong". feedback: one or two sentences to the student
saying what is right and what is missing, addressed to them as "you". Keep LaTeX math in $...$."""

GRADE_SCHEMA = {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["correct", "partly", "wrong"]},
                   "feedback": {"type": "string"}},
    "required": ["verdict", "feedback"],
}


# LaTeX commands starting with "n": after a backslash these are math, not a JSON newline
N_COMMANDS = r"(?:abla|eq|e\b|u\b|otin|ot\b|i\b|orm|onumber|leq|geq|mid|subset|exists|ewline)"


def parse(raw: str) -> dict:
    """json.loads, keeping LaTeX: the model writes \\textbf with one backslash, which JSON
    would read as a tab + "extbf" (\\beta, \\frac likewise). A lone backslash before a
    letter is doubled first, except \\n (a newline) unless a LaTeX "n" command follows."""
    pattern = rf"(?<!\\)\\(?=[A-Za-mo-z]|n{N_COMMANDS})(?!u[0-9a-fA-F]{{4}})"
    return json.loads(re.sub(pattern, r"\\\\", raw))


def _clean(text: str) -> bool:
    """A question with no options listed in its text ("1. ...", "A) ...")."""
    return bool(text.strip()) and not re.search(r"(^|\n)\s*(\d|[A-D])[.)]\s", text)


def valid_choice(q: dict) -> bool:
    opts = [str(o).strip() for o in q.get("options", [])]
    return (_clean(str(q.get("question", ""))) and len(opts) == 4 and all(opts)
            and len(set(opts)) == 4 and q.get("answer") in range(4))


def valid_open(q: dict) -> bool:
    return _clean(str(q.get("question", ""))) and bool(str(q.get("answer", "")).strip())


def shuffled(q: dict, seed: str) -> dict:
    order = list(range(4))
    random.Random(seed).shuffle(order)
    return {**q, "options": [q["options"][i] for i in order], "answer": order.index(q["answer"])}


def write(def_id: str, text: str, avoid: list[str] = (), tries: int = 3, course: str = db.COURSE) -> list[dict]:
    """One new set: CHOICE multiple-choice then OPEN open questions."""
    note = ("\n\nAlready asked (write different questions):\n" + "\n".join(f"- {a}" for a in avoid)
            if avoid else "")
    choice: list[dict] = []
    open_: list[dict] = []
    for _ in range(tries):
        out = parse(generate.llm([{"role": "system", "content": prompts.prompt(PROMPT, course)},
                                  {"role": "user", "content": text + note}], format=SCHEMA))
        choice = (choice + [q for q in out.get("choice", []) if valid_choice(q)])[:CHOICE]
        open_ = (open_ + [q for q in out.get("open", []) if valid_open(q)])[:OPEN]
        if len(choice) == CHOICE and len(open_) == OPEN:
            break
    n = len(avoid)
    return ([{**shuffled(q, f"{def_id}#{n}#{i}"), "type": "choice"} for i, q in enumerate(choice)]
            + [{"type": "open", "question": q["question"], "answer": q["answer"]} for q in open_])


def questions(def_id: str, text: str, new: bool = False, path: Path | None = None,
              course: str = db.COURSE) -> tuple[int, list[dict]]:
    """(set number, questions) of the newest set, writing one if there is none (or new).
    A newest set that came out empty (the model failed) is replaced, not kept."""
    path = path or CACHE
    with _lock:
        cache = json.loads(path.read_text()) if path.exists() else {}
        h = hashlib.sha256(text.encode()).hexdigest()[:12]
        entry = cache.get(def_id, {})
        if entry.get("hash") != h or "sets" not in entry:
            entry = cache[def_id] = {"hash": h, "sets": []}
        if entry["sets"] and not entry["sets"][-1]:
            entry["sets"].pop()
        if new or not entry["sets"]:
            asked = [q["question"] for s in entry["sets"] for q in s]
            entry["sets"].append(write(def_id, text, asked, course=course))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(cache, indent=1, ensure_ascii=False))
        return len(entry["sets"]) - 1, entry["sets"][-1]


def get_set(def_id: str, n: int, path: Path | None = None) -> list[dict]:
    cache = json.loads((path or CACHE).read_text())
    return cache[def_id]["sets"][n]


def grade(definition: str, q: dict, answer: str, course: str = db.COURSE) -> dict:
    """{"verdict": correct | partly | wrong, "feedback": ...} for a free-text answer."""
    if not answer.strip():
        return {"verdict": "wrong", "feedback": "No answer given."}
    out = parse(generate.llm([
        {"role": "system", "content": prompts.prompt(GRADE, course)},
        {"role": "user", "content": f"Material from the notes:\n{definition}\n\nQuestion: {q['question']}\n\n"
                                    f"Model answer: {q['answer']}\n\nStudent answer: {answer}"}],
        format=GRADE_SCHEMA))
    verdict = out.get("verdict") if out.get("verdict") in ("correct", "partly", "wrong") else "wrong"
    return {"verdict": verdict, "feedback": str(out.get("feedback", "")).strip()}
