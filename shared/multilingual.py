"""Cross-language retrieval with optional injected, citation-checked generation."""
from typing import Literal

from pydantic import BaseModel

from shared.llm_provider import answer, context
from shared.retrieval import Filters


class LanguageOptions(BaseModel):
    language: Literal["en", "ml", "hi"] = "en"
    method: Literal["dense", "hybrid"] = "dense"


def multilingual(engine, question, options, filters=None, settings=None, provider=None):
    settings = settings or LanguageOptions()
    result = engine.retrieve(question, settings.method, options, filters or Filters())
    result.update(architecture="multilingual", question=question,
                  language=settings.language, method=settings.method)
    if provider:
        hits = [(engine.items_by_id[e["chunk"]["id"]], e["score"])
                for e in result["evidence"]]
        prompt, labels = context(question, hits, engine.model.tokenizer)
        language = {"en": "English", "ml": "Malayalam", "hi": "Hindi"}[settings.language]
        result["answer"] = answer(provider, prompt, labels, language=language).model_dump()
    return result
