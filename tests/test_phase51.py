import json
from unittest.mock import Mock

import pytest

from application import audit, service
from application.ui import sections
from shared.retrieval import Filters
from streamlit.testing.v1 import AppTest


def app():
    return AppTest.from_file("../application/app.py", default_timeout=90).run()


def navigate(instance, page):
    instance.sidebar.radio[0].set_value(page).run()
    assert not instance.exception and not instance.error


def test_provenance_and_coverage():
    checks = audit.provenance()
    assert checks["sources"] == checks["identifiers"] == checks["total"] == 991
    for size in (500, 5000):
        counts, years = audit.coverage(size)
        assert sum(years.values()) == counts["records"] == size
        assert counts["chunks"] == len(service.index(size)[1])
    assert audit.verify([dict(chunk_ids=["unknown"], citations=1)], {}, {})["sources"] == 0


def test_field_order_and_duplicate_suppression():
    hit = service.search(500, "24V778000", "bm25", Filters(), 1)["evidence"][0]
    for question, expected in [("What is the remedy?", "Recommended remedy"),
                               ("What is the safety risk?", "Safety consequence"),
                               ("What is the defect?", "Defect")]:
        output = sections([hit, hit], question)
        assert output[0][0] == expected and len(output) == 3
        assert len({text for _, text, _ in output}) == len(output)


@pytest.mark.parametrize("language,reply", [
    ("en", "Dealers will repair the tether anchors."),
    ("ml", "ഡീലർമാർ ആങ്കറുകൾ നന്നാക്കും."),
    ("hi", "डीलर एंकर की मरम्मत करेंगे।")])
def test_grounded_generation(language, reply):
    provider = Mock()
    hit = service.search(500, "24V778000", "filtered", Filters(), 1)["evidence"][0]
    provider.complete.return_value = json.dumps(dict(answer=reply, citations=[hit["citation"]],
        status="supported", limitations="", insufficient=False))
    result = service.search(500, "24V778000", "filtered", Filters(), 1, language, provider)
    assert result["answer"]["answer"] == reply and result["generation_ms"] >= 0
    assert result["evidence"][0]["chunk"]["text"] == hit["chunk"]["text"]
    provider.complete.assert_called_once()


def test_provider_fallback():
    provider = Mock()
    provider.complete.side_effect = ValueError("RateLimitError private")
    result = service.search(500, "24V778000", "filtered", Filters(), 1, provider=provider)
    assert result["evidence"] and "rate limit" in result["generation_status"]
    assert "private" not in result["generation_status"]
    provider.reset_mock()
    service.search(500, "99V999999", "filtered", Filters(), 1, provider=provider)
    provider.complete.assert_not_called()


def test_ui_state(monkeypatch):
    provider = Mock(side_effect=AssertionError)
    monkeypatch.setattr(service.llm_provider, "provider", provider)
    instance = app()
    navigate(instance, "Recall Assistant")
    assert instance.checkbox[0].disabled
    navigate(instance, "Knowledge Graph")
    assert instance.expander and not instance.exception
    navigate(instance, "Dataset Explorer")
    instance.number_input[0].set_value(2).run()
    assert any("Page 2 of" in c.value for c in instance.caption)
    instance.text_input[0].set_value("24V778000").run()
    assert instance.number_input[0].value == 1
    assert any("24V778000" in s.value for s in instance.subheader)
    instance.button[0].click().run()
    assert instance.text_input[0].value == ""
    provider.assert_not_called()
