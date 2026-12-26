"""Binary relevance metrics on distinct records or campaigns."""
from math import log2
from statistics import mean, median

from shared.retrieval import normalized


def ranked_ids(evidence, unit="record_id"):
    if unit not in ("record_id", "campaign"):
        raise ValueError("Unknown ranking unit")
    return list(dict.fromkeys(e["chunk"]["record"][unit] for e in evidence))


def metrics(ranking, relevant, k):
    if k < 1:
        raise ValueError("K must be positive")
    relevant = set(relevant)
    if not relevant:
        return None
    top = list(dict.fromkeys(ranking))[:k]
    matches = [i for i, item in enumerate(top, 1) if item in relevant]
    gain = sum(1 / log2(i + 1) for i in matches)
    ideal = sum(1 / log2(i + 1) for i in range(1, min(k, len(relevant)) + 1))
    return dict(precision=len(matches) / k, recall=len(matches) / len(relevant),
                hit=float(bool(matches)), reciprocal_rank=1 / matches[0] if matches else 0,
                ndcg=gain / ideal)


def latency(samples):
    values = sorted(samples)
    if not values:
        return None
    pos = (len(values) - 1) * .95
    lower = int(pos)
    upper = min(lower + 1, len(values) - 1)
    return dict(mean=mean(values), median=median(values),
                p95=values[lower] + (pos - lower) * (values[upper] - values[lower]))


def abstention(decisions):
    """Pairs of (answerable, evidence accepted), only for explicit assessors."""
    positives = [accepted for answerable, accepted in decisions if answerable]
    negatives = [accepted for answerable, accepted in decisions if not answerable]
    if not positives and not negatives:
        return None
    return dict(accuracy=(sum(positives) + negatives.count(False)) /
                (len(positives) + len(negatives)),
                false_acceptance=mean(negatives) if negatives else None,
                false_rejection=1 - mean(positives) if positives else None,
                answerable=len(positives), unanswerable=len(negatives))


def validate_evidence(evidence, chunks, rows):
    """Check the citation separately from the actual source record and field spans."""
    data = evidence["chunk"]
    item = chunks.get(data["id"])
    citation = item is not None and evidence["citation"] == "NHTSA-" + item.id
    if not item or item.model_dump(mode="json") != data:
        return citation, False
    record = item.record
    raw = rows.get(record.line)
    if not raw or raw[:2] != [record.record_id, record.campaign]:
        return citation, False
    if raw[19:22] != list(record.fields.values()):
        return citation, False
    for key, (left, right) in item.spans.items():
        value = record.fields[key]
        if not 0 <= left <= right <= len(value):
            return citation, False
        if normalized(value[left:right]) not in normalized(item.text):
            return citation, False
    return citation, True


def comparable(groups):
    """Check identical question IDs in a shared comparison before aggregation."""
    sets = [set(ids) for ids in groups.values()]
    return bool(sets) and all(ids == sets[0] for ids in sets)




def validate_cases(cases, chunks):
    seen = set()
    for case in cases:
        if case["id"] in seen or not case["question"].strip():
            raise ValueError("Duplicate or empty case")
        seen.add(case["id"])
        if case["answerable"] != bool(case["records"]):
            raise ValueError("Invalid answerability")
        if set(case["records"]) != {r["record_id"] for r in case["references"]}:
            raise ValueError("Invalid references")
        if set(case["campaigns"]) != {r["campaign"] for r in case["references"]}:
            raise ValueError("Invalid campaign labels")
        for ref in case["references"]:
            if not ref["chunk_ids"]:
                raise ValueError("No relevant chunks")
            for key in ref["chunk_ids"]:
                item = chunks.get(key)
                if not item or item.record.record_id != ref["record_id"]:
                    raise ValueError("Unsearchable evidence")
                r = item.record
                if (r.campaign, r.line, r.sha256, r.source) != (
                        ref["campaign"], ref["line"], ref["sha256"], ref["source"]):
                    raise ValueError("Stale evidence provenance")
                if any(field not in item.spans or r.fields[field] != ref["excerpt"]
                       for field in case["fields"]):
                    raise ValueError("Incorrect evidence field")
    return True


def aggregate(results):
    if not results:
        raise ValueError("Empty evaluation group")
    output = dict(questions=len(results), latency_ms=latency([r["ms"] for r in results]),
                  citations=sum(r["citations"] for r in results),
                  valid_ids=sum(r["valid_ids"] for r in results),
                  valid_sources=sum(r["valid_sources"] for r in results))
    for unit in ("record", "campaign"):
        output[unit] = {}
        for k in (1, 3, 5):
            scores = [r[unit][str(k)] for r in results if r[unit][str(k)] is not None]
            if scores:
                output[unit][str(k)] = {key: mean(s[key] for s in scores)
                                       for key in scores[0]}
    if all(r["method"] == "corrective" for r in results):
        output["abstention"] = abstention([(r["answerable"], r["accepted"]) for r in results])
    return output
