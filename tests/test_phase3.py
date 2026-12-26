import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from shared.conversation import Session
from shared.corrective import CorrectionOptions, assess, correct
from shared.data_loader import Record
from shared.documents import Chunk
from shared.graph import GraphOptions, RecallGraph, node
from shared.multilingual import LanguageOptions, multilingual
from shared.retrieval import Filters, Options


@pytest.fixture
def engine():
    items = []
    for i, make in enumerate(["Ford", "Ford", "Honda"]):
        fields = {"DESC_DEFECT": "seat weld", "CONEQUENCE_DEFECT": "injury",
                  "CORRECTIVE_ACTION": "repair"}
        record = Record(record_id=str(i), campaign="10V271000", make=make,
                        model="Example", year=2010, manufacturer=make, component="Seats",
                        report_date="2010-01-01", units=1, source="fixture",
                        sha256="test", line=i + 1, fields=fields)
        items.append(Chunk(id=str(i), parent=str(i), record=record,
                           text="seat weld injury repair", tokens=4,
                           spans={k: (0, len(v)) for k, v in fields.items()}))
    engine = SimpleNamespace(items=items, items_by_id={c.id: c for c in items}, model=Mock())
    engine.model.tokenizer.encode.return_value = [1]

    def retrieve(question, mode, options, filters=None):
        allowed = [c for c in items if not filters or filters.matches(c.record)]
        evidence = [dict(chunk=c.model_dump(), score=1, rank=i,
                         citation="NHTSA-" + c.id) for i, c in enumerate(allowed, 1)]
        return dict(evidence=evidence, queries=[question], status="candidates",
                    filters=(filters or Filters()).model_dump())

    engine.retrieve = Mock(side_effect=retrieve)
    return engine


@pytest.mark.parametrize("language,question", [
    ("en", "What is the risk?"), ("ml", "എന്താണ് അപകടം?"), ("hi", "क्या खतरा है?")])
def test_language(engine, language, question):
    provider = Mock()
    provider.complete.return_value = json.dumps(dict(
        answer="test", citations=["NHTSA-0"], status="supported", limitations="",
        insufficient=False))
    result = multilingual(engine, question, Options(), Filters(make="Ford"),
                          LanguageOptions(language=language), provider)
    assert result["queries"] == [question]
    assert result["evidence"][0]["chunk"]["text"] == "seat weld injury repair"
    assert result["answer"]["citations"] == ["NHTSA-0"]
    assert language == result["language"]
    assert {"en": "English", "ml": "Malayalam", "hi": "Hindi"}[language] in (
        provider.complete.call_args.kwargs["system"])
    provider.complete.return_value = provider.complete.return_value.replace("NHTSA-0", "NHTSA-X")
    assert multilingual(engine, question, Options(), provider=provider)["answer"]["insufficient"]


def test_graph(engine):
    graph = RecallGraph(engine)
    assert graph.stats()["types"]["model"] == 2
    assert graph.stats()["types"]["record"] == 3
    assert graph.graph.nodes[node("record", "0")]["line"] == 1
    with pytest.raises(ValueError, match="Ambiguous"):
        graph.resolve("model", "Example")
    with pytest.raises(ValueError, match="Unknown"):
        graph.resolve("campaign", "missing")
    origin = graph.resolve("campaign", "10v271000")
    paths = list(graph.paths(origin, GraphOptions(candidates=2), Filters()))
    assert len(paths) == 2 and paths[0][1] == [origin, node("record", "0")]
    assert list(graph.paths(node("record", "0"), GraphOptions(depth=1), Filters())) == []
    result = graph.search("10V271000", Options(), Filters(make="Ford"))
    assert len(result["evidence"]) == 2
    assert all(e["paths"] for e in result["evidence"])
    assert all(e["chunk"]["record"]["make"] == "Ford" for e in result["evidence"])


def test_conversation(engine):
    a, b = Session(engine, Options(), 2), Session(engine, Options())
    a.ask("2010 Ford Example campaign 10V271000")
    assert a.ask("What is the remedy?")["filters"]["make"] == "Ford"
    assert a.ask("What is the safety risk?")["filters"]["campaign"] == "10V271000"
    assert len(a.history) == 2
    assert b.ask("What is the remedy?")["filters"]["make"] is None
    assert a.ask("Honda Example")["filters"]["make"] == "Honda"
    assert a.ask("What is the capital of France?")["filters"]["make"] is None
    a.reset()
    assert not a.history and a.context == Filters()


def test_contextualization(engine):
    session = Session(engine, Options())
    session.ask("10V271000")
    provider = Mock()
    provider.contextualize.return_value = '{"query":"repair"}'
    assert session.ask("What is the remedy?", provider=provider)["contextualized"] == "repair 10V271000"
    provider.contextualize.return_value = '{"query":"10V271001"}'
    with pytest.raises(ValueError):
        session.ask("What is the remedy?", provider=provider)


def test_correction(engine):
    result = correct(engine, "What is the remedy for 10V271000?", Options())
    assert result["status"] == "evidence_accepted"
    assert result["evidence"][0]["citation"] == "NHTSA-0"
    for question in ("What is the capital of France?", "What is the remedy for 10V999999?"):
        result = correct(engine, question, Options(), limits=CorrectionOptions(attempts=1))
        assert result["status"] == "insufficient_evidence"
        assert len(result["attempts"]) == 2 and not result["evidence"]


def test_conflict(engine):
    evidence = engine.retrieve("remedy", "dense", Options())["evidence"]
    evidence[0]["chunk"]["record"]["fields"]["CORRECTIVE_ACTION"] = "replace"
    result = assess("remedy for 10V271000", evidence, Filters(campaign="10V271000"))
    assert not result["accepted"] and "different source statements require review" in result["reasons"]


@pytest.mark.parametrize("factory", [
    lambda: GraphOptions(depth=5), lambda: GraphOptions(candidates=0),
    lambda: CorrectionOptions(attempts=4), lambda: LanguageOptions(language="fr")])
def test_invalid_settings(factory):
    with pytest.raises(ValidationError):
        factory()
