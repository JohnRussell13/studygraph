"""sg-quiz-review: judge flagged quiz questions offline, as a Phoenix experiment.

In the learning app a student can flag a quiz question ("Flag this question", with
a comment). This script uploads a course's flags (its progress.db) to Phoenix as a dataset,
one version per set of flags, and runs a judge over them: a (preferably stronger)
model reads the notes' material, the question, the model answer, the student's
answer, the grade and the comment, and decides who was right.

    uv run --group tracing sg-quiz-review                  # judge with SG_JUDGE_MODEL
    uv run --group tracing sg-quiz-review --model qwen2.5:7b

Evaluators (Phoenix compares runs, e.g. one judge model against another):
    flag_confirmed   1 if the judge finds a real problem (not "none")
    grader_agrees    1 if the app's grade matches the judge on whether the student
                     was right (partly counts as not right)
    problem          label only: none / bad question / wrong model answer / unfair grade
Splits: the question type (choice, open), so rates can be compared per type.

The small-scale version of a stream-and-batch setup (log events, judge them in a
batch job with a stronger model, report metrics): a table, a script, Phoenix.
"""

import argparse
import hashlib
import os

from . import course, db, generate, learn, quiz, tracing

JUDGE_MODEL = os.environ.get("SG_JUDGE_MODEL", generate.MODEL)
PROBLEMS = ["none", "bad question", "wrong model answer", "unfair grade"]

JUDGE = """You review a flagged quiz question from a learning app built on lecture notes on
{subject}. A student answered it, the app graded the
answer, and the student flagged the question with a comment. Using the material from the
notes, decide:

student_right: was the student's answer right?
problem: "bad question" (trivial, ambiguous, unanswerable or not about the material),
"wrong model answer" (the app's correct option or model answer is wrong), "unfair grade"
(the grade does not match the student's answer), or "none" (the flag is not justified).
reason: one or two sentences."""

SCHEMA = {
    "type": "object",
    "properties": {"student_right": {"type": "boolean"},
                   "problem": {"type": "string", "enum": PROBLEMS},
                   "reason": {"type": "string"}},
    "required": ["student_right", "problem", "reason"],
}


def examples(rows: list[dict], material) -> list[dict]:
    """Flags as Phoenix examples; material(def_id) gives the notes' text."""
    out = []
    for r in rows:
        item = r["item"]
        right = (item["options"][item["answer"]] if item["type"] == "choice" else item["answer"])
        out.append({"input": {"material": material(r["def_id"]), "question": item["question"],
                              "options": item.get("options", []), "model_answer": right,
                              "student_answer": r["answer"], "grade": r["verdict"],
                              "feedback": r["feedback"], "comment": r["comment"]},
                    "output": {},
                    "metadata": {"flag": r["id"], "def_id": r["def_id"], "type": item["type"]},
                    "splits": [item["type"]]})
    return out


def prompt(x: dict) -> str:
    opts = "".join(f"\n- {o}" for o in x["options"])
    return (f"Material from the notes:\n{x['material']}\n\nQuestion: {x['question']}"
            + (f"\nOptions:{opts}" if opts else "")
            + f"\n\nApp's correct answer: {x['model_answer']}\nStudent's answer: {x['student_answer']}"
            f"\nApp's grade: {x['grade']} ({x['feedback']})\nStudent's comment: {x['comment']}")


def judge_task(model: str, course_name: str = db.COURSE):
    def task(input) -> dict:
        out = quiz.parse(generate.llm([{"role": "system", "content": course.prompt(JUDGE, course_name)},
                                       {"role": "user", "content": prompt(input)}], model, format=SCHEMA))
        problem = out.get("problem") if out.get("problem") in PROBLEMS else "none"
        return {"student_right": bool(out.get("student_right")), "problem": problem,
                "reason": str(out.get("reason", "")).strip()}
    return task


def flag_confirmed(output) -> float:
    return float(output["problem"] != "none")


def grader_agrees(input, output) -> float:
    return float((input["grade"] == "correct") == output["student_right"])


def problem(output) -> dict:
    return {"label": output["problem"]}


def dataset_name(rows: list[dict]) -> str:
    ids = ",".join(str(r["id"]) for r in rows)
    return f"quiz-flags-{len(rows)}-{hashlib.sha256(ids.encode()).hexdigest()[:6]}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Judge flagged quiz questions (Phoenix experiment).")
    ap.add_argument("--model", default=JUDGE_MODEL, help="judge model (default: SG_JUDGE_MODEL)")
    ap.add_argument("--dry-run", action="store_true", help="one flag, nothing saved")
    ap.add_argument("--course", default=db.COURSE, required=not db.COURSE)
    args = ap.parse_args()

    c = course.get(args.course)
    rows = learn.flags(c.progress)
    if not rows:
        print("no flags yet: flag a question in the quiz first")
        return
    from phoenix.client import Client  # lazy: only in the tracing uv group

    client = Client(base_url=tracing.BASE_URL)
    defs = learn.definitions(c.name)["defs"]
    name = f"{c.name}-{dataset_name(rows)}"
    if name not in {d["name"] for d in client.datasets.list()}:
        client.datasets.create_dataset(
            name=name, examples=examples(rows, lambda i: learn._material(c.name, defs[i])),
            dataset_description="flagged quiz questions from the learning app")
        print(f"uploaded {len(rows)} flags as dataset {name!r}")
    ds = client.datasets.get_dataset(dataset=name)
    client.experiments.run_experiment(
        dataset=ds, task=judge_task(args.model, c.name),
        evaluators={"flag_confirmed": flag_confirmed, "grader_agrees": grader_agrees, "problem": problem},
        experiment_name=f"judge-{args.model}", experiment_metadata={"judge_model": args.model},
        dry_run=args.dry_run, timeout=600)


if __name__ == "__main__":
    main()
