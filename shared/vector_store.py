import hashlib
import time

import faiss
import numpy as np

from shared.data_loader import SNAPSHOT, OUT, Record, read, save
from shared.documents import Chunk, identify, document, chunks, LIMIT, OVERLAP
from shared.embeddings import DIM, MODEL, encode, load


def fingerprint(size):
    manifest = read(OUT / "manifest.json")
    snapshot = read(SNAPSHOT)
    if snapshot != manifest["snapshot"] or len(manifest["ids"]) < size:
        raise ValueError("Stale selection. Run prepare and rebuild.")
    return dict(snapshot=snapshot["sha256"], ids=manifest["ids"][:size],
                model=MODEL, limit=LIMIT, overlap=OVERLAP, version=1)


def persist(path, vectors, items, config):
    if vectors.shape != (len(items), DIM) or not np.allclose(np.linalg.norm(vectors, axis=1), 1):
        raise ValueError("Expected normalized vectors matching metadata")
    index = faiss.IndexFlatIP(DIM)
    index.add(vectors)
    data = faiss.serialize_index(index).tobytes()
    path.with_suffix(".faiss").write_bytes(data)
    save(path, dict(config=config, checksum=hashlib.sha256(data).hexdigest(),
                    items=[item.model_dump() for item in items]))


def restore(path, config, *, directory=OUT):
    try:
        saved = read(path)
        data = path.with_suffix(".faiss").read_bytes()
    except FileNotFoundError as error:
        raise ValueError("Missing corpus or index. Run prepare and build.") from error
    if saved["config"] != config or hashlib.sha256(data).hexdigest() != saved["checksum"]:
        raise ValueError("Stale or damaged index. Rebuild it.")
    items = [Chunk.model_validate(item) for item in saved["items"]]
    if "version" in config:
        records = read(directory / "records.json")[:len(config["ids"])]
        expected = {r["record_id"]: Record.model_validate(r) for r in records}
        for chunk in items:
            if expected.get(chunk.record.record_id) != chunk.record:
                raise ValueError("Stale source metadata. Rebuild the index.")
            parent = document(chunk.record)
            if chunk.parent != parent.id or chunk.id != identify(f"{parent.id}:{chunk.spans}:{chunk.text}"):
                raise ValueError("Chunk identity mismatch")
    index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
    if not isinstance(index, faiss.IndexFlatIP) or index.d != DIM or index.ntotal != len(items):
        raise ValueError("Index shape mismatch")
    if list(dict.fromkeys(c.record.record_id for c in items)) != config["ids"]:
        raise ValueError("Record order mismatch")
    if len({c.id for c in items}) != len(items) or any(c.record.sha256 != config["snapshot"] for c in items):
        raise ValueError("Invalid chunk identity or snapshot")
    return index, items


def search(index, items, vector, k):
    if k < 1:
        raise ValueError("Top K must be positive")
    start = time.perf_counter()
    scores, positions = index.search(vector, min(k, len(items)))
    elapsed = (time.perf_counter() - start) * 1000
    return [(items[pos], float(score)) for pos, score in zip(positions[0], scores[0])], elapsed


def build(size):
    config = fingerprint(size)
    model = load()
    records = [Record.model_validate(row) for row in read(OUT / "records.json")[:size]]
    items = [c for r in records for c in chunks(document(r), model.tokenizer)]
    tokens = [c.tokens for c in items]
    print("Documents", len(records), "chunks", len(items), "tokens min mean max",
          min(tokens), np.mean(tokens), max(tokens), flush=True)
    previous = None
    count = 0
    if size == 5000:
        previous, dev = restore(OUT / "500.json", fingerprint(500))
        count = len(dev)
        if [c.id for c in dev] != [c.id for c in items[:count]]:
            raise ValueError("Development corpus changed")
    start = time.perf_counter()
    vectors = encode(model, ["passage: " + c.text for c in items[count:]])
    seconds = time.perf_counter() - start
    if previous is not None:
        vectors = np.vstack((previous.reconstruct_n(), vectors))
    path = OUT / f"{size}.json"
    persist(path, vectors, items, config)
    index, saved = restore(path, config)
    assert np.array_equal(index.reconstruct_n(), vectors)
    result = dict(documents=len(records), chunks=len(items), minimum=min(tokens), mean=float(np.mean(tokens)),
                  maximum=max(tokens), embedded=len(items)-count, seconds=seconds,
                  bytes=path.with_suffix(".faiss").stat().st_size)
    save(OUT / f"stats-{size}.json", result)
    print(result, flush=True)
    print("First record", saved[0].record, flush=True)
