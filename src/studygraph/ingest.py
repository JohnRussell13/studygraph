"""sg-ingest: chunks.jsonl -> embeddings -> Postgres, as one course's rows.

Re-running replaces that course's rows (full rebuild): simplest correct
behaviour, and needed anyway when the embedding model changes.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import db, embed


def ingest(chunks_path: Path, course: str = db.COURSE) -> None:
    chunks = [json.loads(line) for line in chunks_path.open()]
    t0 = time.perf_counter()
    vectors = embed.embed_docs(chunks)
    secs = time.perf_counter() - t0

    with db.connect() as conn:
        db.init_schema(conn)
        conn.execute("DELETE FROM chunks WHERE course = %s", (course,))
        with conn.cursor() as cur:
            cur.executemany(
                """INSERT INTO chunks (course, id, file, kind, chapter, section, title,
                                       labels, refs, text, latex, model, embedding)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                [
                    (course, c["id"], c["file"], c["kind"], c["chapter"], c["section"],
                     c["title"], c["labels"], c["refs"], c["text"], c["latex"],
                     embed.MODEL, np.array(v, dtype=np.float32))
                    for c, v in zip(chunks, vectors)
                ],
            )
        conn.commit()
    print(f"ingested {len(chunks)} chunks of {course} with {embed.MODEL} "
          f"(embedding took {secs:.0f}s)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("chunks", nargs="?", default="data/chunks.jsonl", type=Path)
    ap.add_argument("--course", default=db.COURSE, required=not db.COURSE)
    args = ap.parse_args()
    ingest(args.chunks, args.course)


if __name__ == "__main__":
    main()
