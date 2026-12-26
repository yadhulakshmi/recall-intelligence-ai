"""Read-only source audit and proposed Phase 4 sample. No embedding or index writes."""
import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared import embeddings
from shared.data_loader import (OUT, RAW, SNAPSHOT, read, record, save, schema,
                                select, vehicles)
from shared.documents import chunks, document
from shared.vector_store import fingerprint, restore

TARGET = OUT / "phase4"
SEED = 2027


def digest(*values):
    return hashlib.sha256(json.dumps([SEED, *values]).encode()).digest()


def stratify(groups, limit):
    queues = deque()
    for year in sorted(groups, key=lambda y: digest("year", y)):
        strata = groups[year]
        ordered = {digest("group", year, *key): members for key, members in strata.items()}
        queues.append(deque(select(ordered, limit)))
    ids = []
    while queues and len(ids) < limit:
        queue = queues.popleft()
        ids.append(queue.popleft())
        if queue:
            queues.append(queue)
    if len(set(ids)) != limit:
        raise ValueError("Insufficient distinct records")
    return ids


def source_rows():
    snapshot = read(SNAPSHOT)
    schema((RAW / "RCL.txt").read_text())
    archive = RAW / "FLAT_RCL_POST_2010.zip"
    source = RAW / "FLAT_RCL_POST_2010.txt"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != snapshot["sha256"]:
            raise ValueError("Archive mismatch")
    with zipfile.ZipFile(archive) as bundle, source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").digest() != hashlib.sha256(
                bundle.read(source.name)).digest():
            raise ValueError("Source mismatch")
    groups = defaultdict(lambda: defaultdict(list))
    with source.open(encoding="utf8") as stream:
        for _, row in vehicles(stream):
            year = row["RCDATE"][:4]
            key = (row["MFGTXT"], row["COMPNAME"].split(":")[0])
            rid = row["RECORD_ID"]
            groups[year][key].append((digest("record", rid), rid))
    if set(groups) != {str(y) for y in range(2010, 2027)}:
        raise ValueError("Unexpected report years")
    ids = stratify(groups, 5000)
    wanted = set(ids)
    with source.open(encoding="utf8") as stream:
        records = {row["RECORD_ID"]: record(n, row, snapshot) for n, row in vehicles(stream)
                   if row["RECORD_ID"] in wanted}
    return [records[rid] for rid in ids]


def plan():
    records = source_rows()
    _, baseline = restore(OUT / "5000.json", fingerprint(5000))
    old = {item.id: item for item in baseline}
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        embeddings.MODEL, revision=embeddings.MODEL_REVISION, local_files_only=True)
    items = [item for row in records for item in chunks(document(row), tokenizer)]
    if any(item != old[item.id] for item in items if item.id in old):
        raise ValueError("Chunk identity collision")
    TARGET.mkdir(parents=True, exist_ok=True)
    save(TARGET / "records.json", [r.model_dump() for r in records])
    save(TARGET / "chunks.json", [c.model_dump() for c in items])
    stats = {}
    with (TARGET / "distributions.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["size", "dimension", "value", "count"])
        for size in (500, 5000):
            subset = records[:size]
            counts = {
                "report_year": Counter(r.report_date[:4] for r in subset),
                "manufacturer": Counter(r.manufacturer for r in subset),
                "component": Counter(r.component for r in subset),
                "campaign": Counter(r.campaign for r in subset),
            }
            for key, values in counts.items():
                for label, count in sorted(values.items()):
                    writer.writerow([size, key, label, count])
            subset_ids = {r.record_id for r in subset}
            selected = [c for c in items if c.record.record_id in subset_ids]
            reused = sum(c.id in old for c in selected)
            stats[size] = dict(years=dict(sorted(counts["report_year"].items())),
                               manufacturers=len(counts["manufacturer"]),
                               components=len(counts["component"]),
                               campaigns=len(counts["campaign"]), chunks=len(selected),
                               reused=reused, new=len(selected)-reused,
                               vector_bytes=len(selected)*embeddings.DIM*4)
    save(TARGET / "manifest.json", dict(snapshot=read(SNAPSHOT), seed=SEED,
         strategy="year-group-record-v1", ids=[r.record_id for r in records], stats=stats))
    print(stats)
    print("Current plan bytes", sum(p.stat().st_size for p in TARGET.iterdir() if p.is_file()))
    print("Top manufacturers", Counter(r.manufacturer for r in records).most_common(3))
    print("Top components", Counter(r.component for r in records).most_common(3))


if __name__ == "__main__":
    plan()
