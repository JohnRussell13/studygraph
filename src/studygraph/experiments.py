"""sg-exp: benchmarks as Phoenix experiments (needs the Phoenix server).

    sg-exp retrieval [-m MODE] [-n CANDIDATES] [-k K]  no LLM, seconds
    sg-exp answers [--pipeline plain|agent|global]     LLM, minutes
                    [-m MODE] [--no-ragas]              (uv groups: tracing, ragas)
    (both: [--split SPLIT], e.g. prereq or global)
    sg-exp summary                                     mean score per experiment

The golden set is uploaded as a Phoenix *dataset* (one per version of the file),
with splits in_scope / out_of_scope / global, plus one per question type (lookup,
follow-up, vague, prereq, ...). Each run is one *experiment*: a task runs
every example, evaluators score each result, and Phoenix stores the rows and
shows experiments side by side: http://localhost:6006 -> Datasets -> Experiments.

Evaluators (formulas in metrics.py). An evaluator returns the label "n/a" and
no score where it does not apply (e.g. faithfulness of a refusal), so averages
leave those rows out.

  retrieval  hit@k, recall@k, precision@k, MRR, nDCG@k (in_scope split by default;
             k = 5, or 8 to compare hybrid with graph mode's 5 + 3 chunks)
  answers    refusal ok      refused exactly when the question is out of scope
             similarity      cosine(answer, golden answer), embeddings
             gold in sources a gold chunk was among the chunks given to the model
             cites gold      the answer cites a gold chunk
             citations valid every cited id was among the chunks given
             llm calls, tokens  cost per answer (latency: Phoenix records it)
             faithfulness    Ragas: share of the answer's claims the chunks support
             context recall  Ragas: share of the golden answer the chunks support
  agent only grader          first grade vs truth (gold among the graded chunks):
                             label tp/fp/fn/tn, score 1 if right
             retries         rewrites; label "unneeded" if the first search had gold,
                             "rescued" if only the retry found gold
"""

import argparse
import hashlib
import json
from pathlib import Path

from . import agent, db, embed, generate, metrics, search, tracing

K = 5  # chunks given to the answering model; the k in hit@k etc.
DEPTH = 20  # ranks kept for MRR


# --- dataset ---


def examples(path: Path) -> list[dict]:
    """Golden set rows as Phoenix examples (plain JSON, so lists stay lists).
    A row may carry "history" ([{q, a}] earlier turns) for follow-up questions."""
    rows = [json.loads(line) for line in path.open()]
    return [{"input": {"question": r["question"], "history": r.get("history", [])},
             "output": {"gold": r["gold"], "answer": r["answer"], "in_scope": r["in_scope"]},
             "metadata": {"n": r["n"], "type": r.get("type", "")},
             "splits": [split(r)] + ([r["type"]] if r.get("type") and r["type"] != split(r) else [])}
            for r in rows]


def split(row: dict) -> str:
    """global: broad questions with no gold chunks (answered from summaries)."""
    if row.get("type") == "global":
        return "global"
    return "in_scope" if row["in_scope"] else "out_of_scope"


def dataset_name(path: Path) -> str:
    """One dataset per version of the golden file, so old experiments stay valid."""
    data = path.read_bytes()
    return f"golden-{data.count(b'\n')}q-{hashlib.sha256(data).hexdigest()[:6]}"


def dataset(client, path: Path, splits=None):
    name = dataset_name(path)
    if name not in {d["name"] for d in client.datasets.list()}:
        client.datasets.create_dataset(name=name, examples=examples(path),
                                       dataset_description=f"studygraph golden set ({path})")
        print(f"uploaded {path} as dataset {name!r}")
    return client.datasets.get_dataset(dataset=name, splits=splits)


NA = {"label": "n/a"}  # "does not apply": a label without a score

# --- retrieval evaluators: output = ranked ids, expected = example output ---


def retrieval_evaluators(k: int = K) -> dict:
    g = lambda expected: set(expected["gold"])  # noqa: E731

    def hit(output, expected) -> float:
        return metrics.hit_at_k(output, g(expected), k)

    def recall(output, expected) -> float:
        return metrics.recall_at_k(output, g(expected), k)

    def precision(output, expected) -> float:
        return metrics.precision_at_k(output, g(expected), k)

    def mrr(output, expected) -> float:
        return metrics.reciprocal_rank(output, g(expected))

    def ndcg(output, expected) -> float:
        return metrics.ndcg_at_k(output, g(expected), k)

    return {f"hit@{k}": hit, f"recall@{k}": recall, f"precision@{k}": precision,
            "mrr": mrr, f"ndcg@{k}": ndcg}


RETRIEVAL = retrieval_evaluators(K)


# --- answer evaluators: output = {answer, chunk_ids, steps} ---


def _answered(output, expected) -> bool:
    return expected["in_scope"] and not generate.is_refusal(output["answer"])


def refusal_ok(output, expected) -> float:
    return float(generate.is_refusal(output["answer"]) != expected["in_scope"])


def similarity(output, expected):
    if not _answered(output, expected):
        return NA
    a, g = embed.embed_symmetric([metrics.strip_citations(output["answer"]), expected["answer"]])
    return round(metrics.cosine(a, g), 3)


def gold_in_sources(output, expected):
    if not expected["in_scope"] or not expected["gold"]:
        return NA
    return float(bool(set(expected["gold"]) & set(output["chunk_ids"])))


def cites_gold(output, expected):
    if not _answered(output, expected) or not expected["gold"]:
        return NA
    return float(bool(set(expected["gold"]) & set(metrics.citations(output["answer"]))))


def citations_valid(output):
    cited = metrics.citations(output["answer"])
    return float(all(c in output["chunk_ids"] for c in cited)) if cited else NA


def grader(output, expected):
    """The agent's first grade vs the truth "a gold chunk is among the graded chunks"."""
    steps = output.get("steps") or []
    first_ids = next((s["chunk_ids"] for s in steps if s["node"] == "retrieve"), None)
    verdict = next((s["relevant"] for s in steps if s["node"] == "grade"), None)
    if first_ids is None or verdict is None:
        return NA
    truth = bool(set(expected["gold"]) & set(first_ids))
    label = {(True, True): "tp", (True, False): "fp", (False, True): "fn",
             (False, False): "tn"}[(verdict, truth)]
    return {"score": float(verdict == truth), "label": label}


def retries(output, expected):
    steps = output.get("steps") or []
    if not steps:
        return NA
    searches = [set(s["chunk_ids"]) for s in steps if s["node"] == "retrieve"]
    n = len(searches) - 1
    gold = set(expected["gold"])
    label = "none"
    if n and gold & searches[0]:
        label = "unneeded"
    elif n and any(gold & s for s in searches[1:]):
        label = "rescued"
    elif n:
        label = "no help"
    return {"score": float(n), "label": label}


def llm_calls(output) -> float:
    return float(output["llm_calls"])


def tokens(output) -> float:
    return float(output["tokens"])


ANSWERS = {"refusal ok": refusal_ok, "similarity": similarity,
           "gold in sources": gold_in_sources, "cites gold": cites_gold,
           "citations valid": citations_valid, "llm calls": llm_calls, "tokens": tokens}
AGENT = {"grader": grader, "retries": retries}


def ragas_evaluators(conn, model: str, course: str) -> dict:
    """Ragas metrics wrapped as Phoenix evaluators (judge: local Ollama model)."""
    from openai import OpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, Faithfulness

    llm = llm_factory(model, provider="openai",
                      client=OpenAI(base_url="http://localhost:11434/v1", api_key="ollama"))
    faith, ctx_recall = Faithfulness(llm=llm), ContextRecall(llm=llm)
    def texts(output) -> list[str]:  # global answers carry their summaries as contexts
        return output.get("contexts") or [c["text"] for c in generate.fetch(conn, output["chunk_ids"], course)]

    def faithfulness(input, output, expected):
        if not _answered(output, expected):
            return NA
        r = faith.score(user_input=input["question"], response=output["answer"],
                        retrieved_contexts=texts(output))
        return r.value

    def context_recall(input, output, expected):
        if not expected["in_scope"]:
            return NA
        r = ctx_recall.score(user_input=input["question"], reference=expected["answer"],
                             retrieved_contexts=texts(output))
        return r.value

    return {"faithfulness": faithfulness, "context recall": context_recall}


# --- tasks ---


def answer_task(conn, pipeline: str, mode: str, model: str, course: str):
    graph = agent.build(conn, model, K, mode=mode, course=course) if pipeline == "agent" else None

    def task(input) -> dict:
        generate.USAGE.update(calls=0, prompt_tokens=0, output_tokens=0)
        out = run(input)
        return {**out, "llm_calls": generate.USAGE["calls"],
                "tokens": generate.USAGE["prompt_tokens"] + generate.USAGE["output_tokens"]}

    def run(input) -> dict:
        if pipeline == "global":  # chapter summaries instead of search; one LLM call
            r = generate.answer_global(input["question"], model, course)
            return {"answer": r["answer"], "chunk_ids": r["retrieved"], "contexts": r["contexts"]}
        if graph is None:  # plain: one search, one LLM call; no chat history
            ids = search.search(conn, input["question"], K, mode, course=course)
            text = generate.generate_answer(input["question"], generate.fetch(conn, ids, course), model, course)
            return {"answer": text, "chunk_ids": ids}
        steps, final = [], {}
        state = {"question": input["question"], "history": input.get("history") or []}
        for update in graph.stream(state, stream_mode="updates"):
            for node, out in update.items():
                final.update(out)
                steps.append({"node": node, **{k: out[k] for k in ("chunk_ids", "relevant", "query")
                                               if k in out}})
        return {"answer": final["answer"], "chunk_ids": final["chunk_ids"], "steps": steps}

    return task


def _split_note(x: dict) -> str:
    meta = x.get("metadata") or {}
    return f", split {meta['split']}" if meta.get("split") else ""


def summary(client, path: Path) -> None:
    """Print the mean of each evaluator per experiment on this golden set ("n/a" rows
    left out), label counts for the agent's grader/retries, and median latency."""
    import statistics
    from collections import Counter, defaultdict
    from datetime import datetime

    name = dataset_name(path)
    ds = next((d for d in client.datasets.list() if d["name"] == name), None)
    if ds is None:
        raise SystemExit(f"no dataset {name!r} yet: run an experiment first")
    print(f"dataset {name}\n")
    for x in sorted(client.experiments.list(dataset_id=ds["id"]), key=lambda x: x["created_at"]):
        e = client.experiments.get_experiment(experiment_id=x["id"])
        scores, labels = defaultdict(list), defaultdict(Counter)
        for r in e["evaluation_runs"]:
            res = r.result or {}
            if res.get("score") is not None:
                scores[r.name].append(res["score"])
            if res.get("label"):
                labels[r.name][res["label"]] += 1
        secs = [(datetime.fromisoformat(t["end_time"]) - datetime.fromisoformat(t["start_time"]))
                .total_seconds() for t in e["task_runs"]]
        runs = f"{len(e['task_runs'])}/{x['example_count']} runs"
        print(f"{x['name']}  ({runs}{_split_note(x)}, median {statistics.median(secs):.2f}s per question)")
        for k, v in scores.items():
            extra = "  " + ", ".join(f"{a} {n}" for a, n in labels[k].most_common()) if labels[k] else ""
            print(f"  {k:<16} {sum(v) / len(v):6.2f}   (n={len(v)}){extra}")
        print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["retrieval", "answers", "summary"])
    ap.add_argument("golden", nargs="?", default="data/golden.jsonl", type=Path)
    ap.add_argument("-m", "--mode", choices=search.MODES, default="hybrid")
    ap.add_argument("-n", "--candidates", type=int, default=search.CANDIDATES,
                    help="retrieval: chunks each retriever returns before fusion (and reranking)")
    ap.add_argument("-k", type=int, default=K,
                    help="retrieval: the k of hit@k etc. (8 = graph mode's 5 + 3)")
    ap.add_argument("--split", help="only this split, e.g. prereq, global, in_scope")
    ap.add_argument("--pipeline", choices=["plain", "agent", "global"], default="plain")
    ap.add_argument("--model", default=generate.MODEL, help="answering model (also the Ragas judge)")
    ap.add_argument("--no-ragas", action="store_true", help="skip the Ragas LLM evaluators")
    ap.add_argument("--name", help="experiment name (default: from the settings)")
    ap.add_argument("--dry-run", action="store_true", help="one example, nothing saved")
    ap.add_argument("--course", default=db.COURSE, required=not db.COURSE)
    args = ap.parse_args()

    from phoenix.client import Client  # lazy: only in the tracing uv group

    client = Client(base_url=tracing.BASE_URL)
    if args.what == "summary":
        return summary(client, args.golden)
    tracing.setup()  # with SG_TRACE=1, the agent's node and LLM spans go to Phoenix too
    with db.connect() as conn:
        if args.what == "retrieval":
            ds = dataset(client, args.golden, splits=[args.split or "in_scope"])
            fn = search.MODES[args.mode]
            task = lambda input: fn(conn, input["question"], args.candidates, course=args.course)[:DEPTH]  # noqa: E731
            evaluators = retrieval_evaluators(args.k)
            name = f"{args.mode}-n{args.candidates}" + (f"-at{args.k}" if args.k != K else "")
            meta = {"mode": args.mode, "k": args.k, "candidates": args.candidates}
        else:
            ds = dataset(client, args.golden, splits=[args.split] if args.split else None)
            task = answer_task(conn, args.pipeline, args.mode, args.model, args.course)
            evaluators = dict(ANSWERS)
            if args.pipeline == "agent":
                evaluators |= AGENT
            if not args.no_ragas:
                evaluators |= ragas_evaluators(conn, args.model, args.course)
            name = "global" if args.pipeline == "global" else f"{args.pipeline}-{args.mode}"
            golden = [e["output"]["answer"] for e in ds.examples if e["output"]["in_scope"]]
            floor = metrics.mean_pairwise_cosine(embed.embed_symmetric(golden))
            meta = {"pipeline": args.pipeline, "mode": args.mode, "model": args.model, "k": K,
                    "similarity_floor": round(floor, 3)}
        if args.split:
            meta["split"] = args.split
        if args.split:
            name += f"-{args.split}"
        client.experiments.run_experiment(dataset=ds, task=task, evaluators=evaluators,
                                          experiment_name=args.name or name, experiment_metadata=meta,
                                          dry_run=args.dry_run, timeout=600)


if __name__ == "__main__":
    main()
