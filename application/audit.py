"""Recheck saved citation occurrences without rerunning retrieval or rewriting benchmarks."""
from collections import Counter
from functools import lru_cache

from application import service
from shared.data_loader import RAW
from shared.evaluation import validate_evidence


def verify(results, chunks, rows):
    counts = Counter()
    for result in results:
        if len(result["chunk_ids"]) != result["citations"]:
            raise ValueError("Benchmark citation count mismatch")
        for chunk_id in result["chunk_ids"]:
            counts["total"] += 1
            item = chunks.get(chunk_id)
            if item is None:
                continue
            if item.record.record_id not in result["records"] or item.record.campaign not in result["campaigns"]:
                continue
            hit = {"citation": "NHTSA-" + chunk_id, "chunk": item.model_dump(mode="json")}
            identifier, source = validate_evidence(hit, chunks, rows)
            counts["identifiers"] += identifier
            counts["sources"] += source
    return counts


@lru_cache(maxsize=1)
def provenance():
    data = service.benchmark()
    _, items = service.index(5000)
    chunks = {c.id: c for c in items}
    lines = {c.record.line for c in items}
    with (RAW / "FLAT_RCL_POST_2010.txt").open(encoding="utf8") as stream:
        rows = {i: line.rstrip("\r\n").split("\t") for i, line in enumerate(stream, 1)
                if i in lines}
    return verify(data["results"], chunks, rows)


def coverage(size):
    rows = service.records(size)
    sample = service.benchmark()["sample"][str(size)]
    counts = dict(records=len(rows), campaigns=len({r.campaign for r in rows}),
                  manufacturers=len({r.manufacturer for r in rows}),
                  components=len({r.component for r in rows}),
                  chunks=len(service.index(size)[1]))
    years = Counter(r.report_date[:4] for r in rows if r.report_date)
    if any(counts[k] != sample[k] for k in counts if k != "records") or years != sample["years"]:
        raise ValueError("Indexed sample and benchmark coverage disagree.")
    return counts, years
