from unittest.mock import Mock

import numpy as np
import pytest

from shared.documents import Chunk
from shared.retrieval import (Filters, Keywords, Options, Retriever, expand, fuse,
                              rerank, tokens)
from shared.data_loader import Record


@pytest.fixture
def records():
    items = []
    for i, campaign in enumerate(["10V271000", "10V271000", "10V271001"]):
        record = Record(record_id=str(i), campaign=campaign, make="Ford", model="F-150",
                        year=2010 if i else None, manufacturer="Example", component="Seats",
                        report_date="2010-01-01", units=1, source="fixture",
                        sha256="test", line=i + 1, fields={})
        text = f"{campaign} F-150 " + ["VMI/Ricon weld", "seat", "engine"][i]
        items.append(Chunk(id=str(i), parent=str(i), record=record, text=text,
                           tokens=5, spans={}))
    return items


def test_keywords(records):
    assert "f-150" in tokens("F-150")
    assert "vmi/ricon" in tokens("VMI/Ricon")
    engine = Keywords(records)
    assert engine.search("weld", 3, range(3))[0][0] == records[0]
    assert engine.search("unrelated", 3, range(3)) == []


def test_rrf(records):
    a, b, c = records
    hits = fuse([("dense", [(a, 1), (a, 1), (b, 0.9)]),
                 ("sparse", [(b, 4), (c, 3)])], 60)
    assert [h.chunk for h in hits] == [b, a, c]
    assert hits[0].score == pytest.approx(1/62 + 1/61)
    assert hits[0].traces[0]["rank"] == 2
    assert hits[0].result(1)["citation"] == "NHTSA-1"
    assert hits[0].result(1)["chunk"]["record"]["source"] == "fixture"
    assert [h.chunk for h in fuse([("a", [(b, 1)]), ("b", [(a, 1)])], 60)] == [a, b]


def test_filters(records):
    f = Filters(make=" FORD ", model="f-150", report_year=2010, manufacturer="example",
                report_date="2010-01-01", component="seats").resolve("Recall 10v271000?")
    assert [c for c in records if f.matches(c.record)] == records[:2]
    assert Filters(unknown_year=True).matches(records[0].record)
    assert not Filters(year=2010).matches(records[0].record)
    with pytest.raises(ValueError):
        Filters(campaign="10V271001").resolve("10V271000")


def test_missing(records):
    engine = Retriever.__new__(Retriever)
    engine.items = records
    result = engine.retrieve("10V999999", "filtered", Options())
    assert result["status"] == "insufficient_evidence" and not result["evidence"]


def test_rerank(records):
    model = Mock()
    model.predict.return_value = np.array([-1, 2])
    hits = fuse([("dense", [(records[0], 0.9), (records[1], 0.8)])], 60)
    result = rerank("seat", hits, model)
    assert result[0].chunk == records[1]
    assert result[0].traces[-1]["rank"] == 2


def test_multi(records):
    engine = Retriever.__new__(Retriever)
    engine.items = records
    engine.keywords = Keywords(records)
    engine.model = Mock()
    engine.index = Mock()
    engine.index.search.return_value = (np.array([[1, .9, .8]]), np.array([[2, 1, 0]]))
    engine.model.tokenizer.encode.return_value = [1]
    engine.model.max_seq_length = 512
    engine.model.encode.return_value = np.ones((1, 384))
    result = engine.retrieve("weld 10V271000", "multi", Options())
    assert len(result["queries"]) == 3
    assert len(result["evidence"]) == 2
    assert all(e["chunk"]["record"]["campaign"] == "10V271000" for e in result["evidence"])
    assert len(result["evidence"][0]["traces"]) >= 3


def test_mock_expansion():
    model = Mock()
    model.reformulate.return_value = '{"queries":["seat risk","weld repair"]}'
    queries = expand("10V271000", 3, "10V271000", model)
    assert queries == ["10V271000", "seat risk 10V271000", "weld repair 10V271000"]
    model.reformulate.return_value = '{"queries":["10V271001"]}'
    with pytest.raises(ValueError):
        expand("10V271000", 3, "10V271000", model)


@pytest.mark.parametrize("options", [{"constant": 0}, {"queries": 5}, {"top_k": -1},
                                     {"pool": 0}, {"sparse_k": 0}, {"dense_k": 0}])
def test_invalid(options):
    with pytest.raises(ValueError):
        Options(**options)
