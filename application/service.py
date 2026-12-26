"""Phase 4 resources and retrieval dispatch. No credential or network access."""
from functools import lru_cache
from pathlib import Path

from scripts.build_phase4 import config
from scripts.plan_phase4 import TARGET
from shared import embeddings, llm_provider
from application.generation import generate
from shared.conversation import Session
from shared.corrective import correct
from shared.data_loader import Record, read
from shared.graph import RecallGraph
from shared.multilingual import LanguageOptions, multilingual
from shared.retrieval import Filters, Options, Retriever, RERANKER
from shared.vector_store import restore

METHODS = {
    "filtered": "Metadata-filtered hybrid",
    "dense": "Naive dense",
    "bm25": "BM25",
    "hybrid": "Hybrid RRF",
    "rerank": "Cross-encoder reranking",
    "multi": "Multi-query",
    "graph": "Graph-enhanced",
    "corrective": "Corrective",
}


def load_benchmark(directory=TARGET):
    data = read(Path(directory) / "benchmark.json")
    if not {"summary", "breakdown", "results", "failures", "sample"} <= data.keys():
        raise ValueError("Incomplete benchmark file")
    return data


@lru_cache(maxsize=1)
def benchmark():
    return load_benchmark()


@lru_cache(maxsize=2)
def records(size):
    if size not in (500, 5000):
        raise ValueError("Invalid corpus size")
    rows = read(TARGET / "records.json")[:size]
    if [r["record_id"] for r in rows] != config(size)["ids"]:
        raise ValueError("Phase 4 record order mismatch")
    return tuple(Record.model_validate(r) for r in rows)


@lru_cache(maxsize=2)
def index(size):
    if size not in (500, 5000):
        raise ValueError("Invalid corpus size")
    return restore(TARGET / f"{size}.json", config(size), directory=TARGET)


@lru_cache(maxsize=1)
def model():
    return embeddings.load()


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, revision=embeddings.RERANKER_REVISION, device="cpu", local_files_only=True)


@lru_cache(maxsize=2)
def engine(size):
    return Retriever(size, dense=False, loaded=index(size))


@lru_cache(maxsize=2)
def graph(size):
    return RecallGraph(engine(size))


def search(size, question, method, filters, top_k, language="en", provider=None):
    if method not in METHODS:
        raise ValueError("Unknown architecture")
    if not question.strip():
        raise ValueError("Enter a recall question.")
    options = Options(top_k=top_k)
    current = engine(size)
    if method != "bm25" or provider:
        current.model = model()
    if method == "rerank":
        current.cross = reranker()
    if method == "graph":
        result = graph(size).search(question, options, filters)
    elif method == "corrective":
        result = correct(current, question, options, filters)
    elif language != "en":
        if method not in ("dense", "filtered"):
            raise ValueError("Choose dense or filtered hybrid for multilingual retrieval.")
        settings = LanguageOptions(language=language, method="dense" if method == "dense" else "hybrid")
        result = multilingual(current, question, options, filters, settings)
    else:
        result = current.retrieve(question, method, options, filters)
    result["question"] = question
    result["language"] = language
    if provider:
        generate(current, result, provider)
    return result


def conversation(size, top_k):
    current = engine(size)
    current.model = model()
    return Session(current, Options(top_k=top_k), history=5)


def browse(size, text, filters):
    query = text.strip().casefold()
    return [r for r in records(size) if filters.matches(r) and
            (not query or query in " ".join([r.campaign, r.record_id, r.make, r.model,
                                           r.manufacturer, r.component, *r.fields.values()]).casefold())]
