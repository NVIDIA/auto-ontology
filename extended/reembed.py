# ABOUTME: Recomputes every vector in the Verum clone's semantic vector store with the embedding model set in .env.verum,
# ABOUTME: so that stored passages and later query vectors come from the same model (needed after a model retirement).
# SPDX-License-Identifier: Apache-2.0
"""Usage (from nvidia-verum/):

    uv run --project .. --env-file .env --env-file .env.verum python reembed.py [--batch 32]

Back up vdb.semantic_layer first (pg_dump -t vdb.semantic_layer). Rows are updated in place by langchain_id.
"""
from __future__ import annotations

import sys
import time

from map_standards import _pg


def batches(rows: list[tuple[str, str]], size: int) -> list[list[tuple[str, str]]]:
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def main(batch: int) -> None:
    from dataclasses import replace

    from auto_ontology.utils.embedding import embed_texts, get_embed_params

    params = replace(get_embed_params(), inference_batch_size=batch, nim_http_max_concurrent=4)
    with _pg("auto_ontology_verum") as conn:
        rows = conn.execute("select langchain_id::text, content from vdb.semantic_layer order by langchain_id").fetchall()
    print(f"{len(rows)} rows to embed")
    done, t0 = 0, time.time()
    for part in batches(rows, 256):
        vectors = embed_texts([c for _, c in part], params, "passage")
        with _pg("auto_ontology_verum") as conn:
            for (lid, _), v in zip(part, vectors):
                if v is not None:
                    conn.execute("update vdb.semantic_layer set embedding = %s::halfvec where langchain_id = %s::uuid",
                                 ("[" + ",".join(f"{x:.6f}" for x in v) + "]", lid))
            conn.commit()
        done += len(part)
        if done % 2048 < 256:
            print(f"  {done}/{len(rows)} in {time.time() - t0:.0f}s")
    print(f"re-embedded {done} rows in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--batch") + 1]) if "--batch" in sys.argv else 32)
