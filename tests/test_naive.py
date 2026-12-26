import json
from unittest.mock import Mock

import numpy as np
import pytest

from shared.data_loader import FIELDS, record, schema, select, vehicles
from shared.documents import document, chunks
from shared.llm_provider import answer, context, provider
from shared.vector_store import persist, restore, search


@pytest.fixture
def synthetic():
    row = dict.fromkeys(FIELDS, "")
    row.update(RECORD_ID="1", CAMPNO="TEST", RCLTYPECD="V", YEARTXT="9999",
               DESC_DEFECT="test " * 90, CORRECTIVE_ACTION="repair")
    return record(7, row, dict(sha256="test", downloads=[dict(url="fixture")]))


class SyntheticTokenizer:
    def encode(self, text, **kwargs):
        return text.split()

    def __call__(self, text, **kwargs):
        import re
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


def test_dictionary():
    data = "\n".join(f"{i} {key} CHAR(1)" for i, key in enumerate(FIELDS, 1))
    assert schema(data) == FIELDS
    with pytest.raises(ValueError):
        schema(data.replace("CAMPNO", "BAD"))


def test_filter():
    row = ["1"] * 29
    row[10] = "T"
    tire = "\t".join(row)
    row[10] = "V"
    assert [n for n, _ in vehicles([tire, "\t".join(row)])] == [2]
    with pytest.raises(ValueError):
        list(vehicles(["1\tbad"]))


def test_metadata(synthetic):
    assert synthetic.year is None and synthetic.report_date is None
    assert (synthetic.line, synthetic.source, synthetic.sha256) == (7, "fixture", "test")


def test_selection():
    groups = {"b": [(b"b", "3")], "a": [(b"b", "2"), (b"a", "1")]}
    assert select(groups, 3) == ["1", "3", "2"]
    assert select(groups, 2) == select(groups, 3)[:2]


def test_chunks(synthetic):
    doc = document(synthetic)
    parts = list(chunks(doc, SyntheticTokenizer(), 32, 4))
    assert len(parts) > 1 and max(c.tokens for c in parts) <= 32
    assert doc.id == document(synthetic).id
    assert parts == list(chunks(doc, SyntheticTokenizer(), 32, 4))
    assert all(c.record == synthetic and c.parent == doc.id for c in parts)
    spans = [c.spans["DESC_DEFECT"] for c in parts if "DESC_DEFECT" in c.spans]
    assert spans[0][0] == 0 and spans[-1][1] == len(synthetic.fields["DESC_DEFECT"])
    assert all(a[1] >= b[0] for a, b in zip(spans, spans[1:]))


def test_index(tmp_path, synthetic):
    items = [next(chunks(document(synthetic.model_copy(update={"record_id": rid})), SyntheticTokenizer()))
             for rid in ["1", "2"]]
    vectors = np.eye(2, 384, dtype="float32")
    path = tmp_path / "store.json"
    config = dict(ids=["1", "2"], snapshot="test")
    persist(path, vectors, items, config)
    index, loaded = restore(path, config)
    hits, _ = search(index, loaded, vectors[1:], 2)
    assert hits[0] == (items[1], 1.0)
    with pytest.raises(ValueError):
        restore(path, dict(config, model="different"))
    path.with_suffix(".faiss").write_bytes(b"bad")
    with pytest.raises(ValueError):
        restore(path, config)


def test_missing_key(tmp_path):
    with pytest.raises(ValueError, match="absent"):
        provider(tmp_path / ".env")


@pytest.mark.parametrize("citations,expected", [(["A"], False), (["X"], True), ([], True)])
def test_citations(citations, expected):
    mock = Mock()
    mock.complete.return_value = json.dumps(dict(answer="test", citations=citations,
        status="supported", limitations="", insufficient=False))
    assert answer(mock, "test", {"A"}).insufficient == expected


def test_invalid():
    mock = Mock()
    mock.complete.return_value = "bad json"
    assert answer(mock, "test", {"A"}).insufficient


def test_abstention(synthetic):
    mock = Mock()
    chunk = next(chunks(document(synthetic), SyntheticTokenizer()))
    prompt, labels = context("question", [(chunk, 1)], SyntheticTokenizer(), 1)
    assert answer(mock, prompt, labels).insufficient
    mock.complete.assert_not_called()
    mock.complete.return_value = json.dumps(dict(answer="unrelated", citations=[],
        status="insufficient", limitations="No evidence", insufficient=True))
    assert answer(mock, prompt, {"A"}).insufficient

def test_free_gate(tmp_path, monkeypatch):
    import groq
    client = Mock()
    model = Mock()
    model.id = "synthetic"
    client.models.list.return_value.data = [model]
    monkeypatch.setattr(groq, "Groq", Mock(return_value=client))
    config = tmp_path / ".env"
    config.write_text("GROQ_API_KEY=fixture\nGROQ_MODEL=synthetic\n")
    with pytest.raises(ValueError, match="free usage"):
        provider(config)
    assert provider(config, free_verified=True).model == "synthetic"
    client.chat.completions.create.assert_not_called()



def test_live_abstention_shape():
    mock = Mock()
    mock.complete.return_value = json.dumps(dict(answer="", citations=[], status="insufficient",
        limitations="No matching campaign.", insufficient=True))
    result = answer(mock, "test", {"A"})
    assert result.insufficient and result.limitations == "No matching campaign."
    assert result.answer and not result.citations
    mock.complete.return_value = json.dumps(dict(answer="", citations=["A"], status="supported",
        limitations="", insufficient=False))
    assert answer(mock, "test", {"A"}).insufficient


def test_rate_limit_without_retry():
    import groq
    import httpx
    from shared.llm_provider import GroqProvider
    client = Mock()
    request = httpx.Request("POST", "https://example.invalid")
    response = httpx.Response(429, request=request)
    client.chat.completions.create.side_effect = groq.RateLimitError(
        "synthetic limit", response=response, body=None)
    with pytest.raises(ValueError, match="RateLimitError"):
        GroqProvider(client, "synthetic").complete("test")
    client.chat.completions.create.assert_called_once()
