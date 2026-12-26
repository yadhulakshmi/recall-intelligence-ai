"""Explicit generation boundary. No provider is initialized during page rendering."""
import re
from time import perf_counter

from shared import llm_provider

LANGUAGE = {"en": "English", "ml": "Malayalam", "hi": "Hindi"}
SCRIPT = {"ml": r"[\u0d00-\u0d7f]", "hi": r"[\u0900-\u097f]"}


def generate(engine, result, provider):
    if not result["evidence"]:
        result["generation_status"] = "No evidence available for generation."
        return
    question = result.get("contextualized") or result["question"]
    language = result.get("language", "en")
    hits = [(engine.items_by_id[e["chunk"]["id"]], e["score"]) for e in result["evidence"]]
    prompt, labels = llm_provider.context(question, hits, engine.model.tokenizer)
    if not labels:
        result["generation_status"] = "No passages fit the context budget."
        return
    start = perf_counter()
    try:
        answer = llm_provider.answer(provider, prompt, labels, language=LANGUAGE[language])
        if not answer.insufficient and language in SCRIPT and not re.search(SCRIPT[language], answer.answer):
            answer = llm_provider.abstain("The answer did not use the requested language.")
        result["answer"] = answer.model_dump()
    except Exception as error:
        # Never display provider payloads, credentials or raw exception strings.
        rate_limited = "RateLimitError" in str(error) or getattr(error, "status_code", None) == 429
        result["generation_status"] = ("Provider rate limit reached." if rate_limited else
                                       "Generation unavailable.") + " Showing source evidence only."
    finally:
        result["generation_ms"] = (perf_counter() - start) * 1000


def approved_provider():
    from dotenv import dotenv_values
    from shared.data_loader import ROOT
    settings = dotenv_values(ROOT / ".env", interpolate=False)
    if settings.get("GROQ_MODEL") != "openai/gpt-oss-20b":
        raise ValueError("Model does not match the approved configuration.")
    return llm_provider.provider(free_verified=True)
