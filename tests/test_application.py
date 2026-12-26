from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from application import service
from shared.retrieval import Filters


def app():
    return AppTest.from_file("../application/app.py", default_timeout=90).run()


def navigate(instance, page):
    instance.sidebar.radio[0].set_value(page).run()
    assert not instance.exception and not instance.error


def test_resources():
    assert len(service.index(500)[1]) == 508
    assert len(service.index(5000)[1]) == 5060
    assert service.index(5000) is service.index(5000)
    assert service.engine(500) is service.engine(500)
    assert service.graph(500) is service.graph(500)
    assert service.benchmark()["summary"]["common/filtered"]["questions"] == 36


def test_missing_artifacts(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        service.load_benchmark(tmp_path)
    monkeypatch.setattr(service, "TARGET", tmp_path)
    service.index.cache_clear()
    with pytest.raises(ValueError, match="Missing corpus"):
        service.index(500)


def test_filters_and_retrieval(monkeypatch):
    monkeypatch.setattr(service.llm_provider, "provider", Mock(side_effect=AssertionError))
    filters = Filters(campaign="24V778000", make="Ford", year=2024)
    rows = service.browse(5000, "Maverick", filters)
    assert rows and rows[0].record_id == "281497"
    result = service.search(5000, "tether", "bm25", filters, 3)
    assert result["evidence"][0]["chunk"]["record"]["campaign"] == "24V778000"
    assert service.search(500, "risk", "filtered", Filters(campaign="99V999999"), 3)[
        "status"] == "insufficient_evidence"
    with pytest.raises(ValueError):
        service.search(500, "risk", "invalid", Filters(), 3)


def test_generation_and_session_isolation():
    provider = Mock()
    provider.complete.return_value = '{"answer":"test","citations":["missing"],"status":"supported","limitations":"","insufficient":false}'
    result = service.search(500, "24V778000", "filtered", Filters(), 1, provider=provider)
    assert result["answer"]["insufficient"]
    assert service.model() is service.model()
    first, second = service.conversation(500, 1), service.conversation(500, 1)
    first.ask("24V778000")
    assert first.ask("What is the remedy?")["filters"]["campaign"] == "24V778000"
    assert not second.history
    first.reset()
    assert not first.history and first.context == Filters()


def test_pages():
    instance = app()
    assert not instance.exception and not instance.error
    assert instance.metric[0].value == "5,000"
    for page in ("Evaluation Dashboard", "Dataset Explorer", "Knowledge Graph",
                 "Architecture Lab", "Recall Assistant"):
        navigate(instance, page)
    instance.text_area[0].set_value("What is the remedy for 24V778000?")
    instance.button[0].click().run()
    assert not instance.exception and not instance.error
    assert any("281497" in x.value for x in instance.caption)


def test_graph_and_lab():
    instance = app()
    navigate(instance, "Knowledge Graph")
    instance.selectbox[1].set_value('campaign:["24V778000"]').run()
    assert not instance.exception and not instance.error
    assert any("24V778000" in x.label for x in instance.expander)
    navigate(instance, "Architecture Lab")
    instance.text_input[0].set_value("What is the remedy for 24V778000?")
    instance.button[0].click().run()
    assert not instance.exception and not instance.error
    assert len(instance.subheader) == 2


def test_conversation_reset_and_multilingual():
    instance = app()
    navigate(instance, "Recall Assistant")
    instance.toggle[0].set_value(True).run()
    for q in ("What was recalled under 24V778000?", "What is the remedy?"):
        instance.text_area[0].set_value(q)
        next(b for b in instance.button if b.label == "Find evidence").click().run()
        assert not instance.exception and not instance.error
        assert any("281497" in text.value for text in instance.caption)
    next(b for b in instance.button if b.label == "Reset session").click().run()
    assert not instance.exception and not instance.error
    assert not any("281497" in text.value for text in instance.caption)
    instance.radio[0].set_value("hi").run()
    instance.text_area[0].set_value("24V778000 का उपाय क्या है?")
    next(b for b in instance.button if b.label == "Find evidence").click().run()
    assert not instance.exception and not instance.error
    assert any("281497" in text.value for text in instance.caption)


def test_all_architectures():
    for method in service.METHODS:
        result = service.search(500, "What is the remedy for 24V778000?", method, Filters(), 3)
        assert result["evidence"] or result["status"] == "insufficient_evidence"
        for hit in result["evidence"]:
            assert hit["citation"] == "NHTSA-" + hit["chunk"]["id"]
    assert service.reranker() is service.reranker()
