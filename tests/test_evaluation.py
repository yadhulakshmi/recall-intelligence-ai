from math import log2

import pytest

from scripts.plan_phase4 import stratify
from shared.evaluation import abstention, comparable, latency, metrics, ranked_ids


def test_stratified_prefix():
    groups = {y: {(y, "A"): [(bytes([n]), f"{y}-{n}") for n in range(10)]}
              for y in ("2010", "2026")}
    portfolio = stratify(groups, 18)
    assert stratify(groups, 5) == portfolio[:5]
    assert len(set(portfolio)) == 18
    assert sum(r.startswith("2010") for r in portfolio) == 9
    assert stratify(dict(reversed(list(groups.items()))), 18) == portfolio


def test_metrics():
    result = metrics(["x", "a", "a", "b"], ["a", "b"], 3)
    assert result["precision"] == pytest.approx(2/3)
    assert result["recall"] == 1 and result["hit"] == 1
    assert result["reciprocal_rank"] == 0.5
    assert result["ndcg"] == pytest.approx((1/log2(3) + 0.5) / (1 + 1/log2(3)))
    assert metrics([], ["a"], 5) == dict.fromkeys(result, 0)
    assert metrics(["a"], [], 1) is None
    with pytest.raises(ValueError):
        metrics([], [], 0)


def test_record_and_campaign_dedup():
    hits = [{"chunk": {"record": {"record_id": r, "campaign": "C"}}} for r in "aab"]
    assert ranked_ids(hits) == ["a", "b"]
    assert ranked_ids(hits, "campaign") == ["C"]


def test_abstention():
    result = abstention([(True, False), (True, True), (False, True), (False, False)])
    assert result["accuracy"] == result["false_rejection"] == result["false_acceptance"] == .5
    assert abstention([]) is None
    assert abstention([(True, True)])["false_acceptance"] is None


def test_comparison_and_latency():
    assert comparable({"dense": ["a", "b"], "hybrid": ["b", "a"]})
    assert not comparable({"dense": ["a", "b"], "hybrid": ["b"]})
    assert latency([1, 2, 3]) == pytest.approx(dict(mean=2, median=2, p95=2.9))
    assert latency([]) is None


def test_validation_and_provenance():
    from shared.data_loader import Record
    from shared.documents import Chunk
    from shared.evaluation import validate_cases, validate_evidence

    record = Record(record_id="1", campaign="C", manufacturer="M", make="X", model="Y",
                    year=None, component="seat", report_date=None, units=None,
                    source="fixture", sha256="test", line=1, fields={"defect": "broken"})
    chunk = Chunk(id="x", parent="p", record=record, text="broken",
                  spans={"defect": (0, 6)}, tokens=1)
    ref = dict(record_id="1", campaign="C", line=1, source="fixture",
               sha256="test", chunk_ids=["x"], excerpt="broken")
    case = dict(id="1", question="test", answerable=True, records=["1"],
                campaigns=["C"], references=[ref], fields=["defect"])
    chunks = {"x": chunk}
    assert validate_cases([case], chunks)
    with pytest.raises(ValueError):
        validate_cases([case, case], chunks)
    with pytest.raises(ValueError):
        validate_cases([case], {})
    hit = dict(chunk=chunk.model_dump(mode="json"), citation="NHTSA-x")
    rows = {1: ["1", "C"] + [""] * 17 + ["broken"]}
    assert validate_evidence(hit, chunks, rows) == (True, True)
    assert validate_evidence(dict(hit, citation="bad"), chunks, rows) == (False, True)
    assert validate_evidence(hit, chunks, {}) == (True, False)


def test_case_partitions():
    from pathlib import Path
    from shared.data_loader import read

    cases = read(Path("09-rag-evaluation/cases.json"))
    development = [c for c in cases if c["split"] == "development"]
    benchmark = [c for c in cases if c["split"] == "benchmark"]
    assert len(development) == 6 and len(benchmark) == 58
    assert len({c["id"] for c in cases}) == len(cases)
    assert not ({v for c in development for v in c["campaigns"]} &
                {v for c in benchmark for v in c["campaigns"]})
    assert sum(not c["answerable"] for c in benchmark) == 8
    assert all(bool(c["references"]) == c["answerable"] for c in cases)
