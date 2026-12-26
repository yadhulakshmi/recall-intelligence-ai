"""Build only the approved Phase 4 indexes, reusing verified baseline vectors."""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plan_phase4 import TARGET
from shared import embeddings
from shared.data_loader import OUT, SNAPSHOT, read, save
from shared.documents import Chunk
from shared.vector_store import fingerprint, persist, restore


def config(size):
    manifest = read(TARGET / "manifest.json")
    if manifest["snapshot"] != read(SNAPSHOT):
        raise ValueError("Unexpected snapshot")
    return dict(fingerprint(size), ids=manifest["ids"][:size], strategy=manifest["strategy"])


def build():
    paths = [TARGET / f"{size}.json" for size in (500, 5000)]
    if any(p.exists() or p.with_suffix(".faiss").exists() for p in paths):
        raise ValueError("Refusing to overwrite existing Phase 4 indexes")
    old, baseline = restore(OUT / "5000.json", fingerprint(5000))
    positions = {c.id: i for i, c in enumerate(baseline)}
    items = [Chunk.model_validate(c) for c in read(TARGET / "chunks.json")]
    manifest = read(TARGET / "manifest.json")
    if list(dict.fromkeys(c.record.record_id for c in items)) != manifest["ids"]:
        raise ValueError("Selection mismatch")
    vectors = np.empty((len(items), embeddings.DIM), dtype="float32")
    missing = []
    for i, c in enumerate(items):
        if c.id in positions:
            pos = positions[c.id]
            if c != baseline[pos]:
                raise ValueError("Changed chunk")
            vectors[i] = old.reconstruct(pos)
        else:
            missing.append(i)
    if len(missing) != manifest["stats"]["5000"]["new"]:
        raise ValueError("Unexpected new embedding count")
    model = embeddings.load()
    started = perf_counter()
    for offset in range(0, len(missing), 128):
        batch = missing[offset:offset + 128]
        vectors[batch] = embeddings.encode(model, ["passage: " + items[i].text for i in batch])
        print("Embedded", offset + len(batch), "of", len(missing), flush=True)
    elapsed = perf_counter() - started
    for size, path in zip((500, 5000), paths):
        count = manifest["stats"][str(size)]["chunks"]
        persist(path, vectors[:count], items[:count], config(size))
        saved, loaded = restore(path, config(size), directory=TARGET)
        if loaded != items[:count] or not np.array_equal(saved.reconstruct_n(), vectors[:count]):
            raise ValueError("Index verification failed")
    save(TARGET / "build.json", dict(seconds=elapsed, reused=len(items)-len(missing),
                                     embedded=len(missing), chunks=len(items)))
    print("Verified both indexes", elapsed, flush=True)


if __name__ == "__main__":
    build()
