import json
import re
import time
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator
from rank_bm25 import BM25Okapi

from shared import embeddings
from shared.data_loader import OUT
from shared.documents import Chunk
from shared.vector_store import fingerprint, restore, search

CAMPAIGN = re.compile(r"\b\d{2}[A-Z]\d{6}\b", re.I)
STOP_WORDS = frozenset("what which is was the a an of on for in with and to it that".split())
TOKEN = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def tokens(text):
    for token in TOKEN.findall(text.casefold()):
        if token in STOP_WORDS:
            continue
        yield token
        if re.search(r"[-./]", token):
            yield from re.split(r"[-./]", token)


def normalized(text):
    return " ".join(text.casefold().split())


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    campaign: str | None = None
    manufacturer: str | None = None
    make: str | None = None
    model: str | None = None
    year: int | None = Field(None, ge=1, lt=9999)
    unknown_year: bool = False
    component: str | None = None
    report_year: int | None = Field(None, ge=1, le=9999)
    report_date: date | None = None

    @field_validator("campaign", "manufacturer", "make", "model", "component")
    @classmethod
    def validate_text(cls, value):
        if value is not None and not value:
            raise ValueError("Empty filter")
        if value and CAMPAIGN.fullmatch(value):
            return value.upper()
        return value

    def resolve(self, question):
        ids = {item.upper() for item in CAMPAIGN.findall(question)}
        if len(ids) > 1:
            raise ValueError("Multiple campaigns. Ask about one campaign at a time.")
        if self.campaign and not CAMPAIGN.fullmatch(self.campaign):
            raise ValueError("Invalid campaign ID")
        if self.campaign and ids and self.campaign not in ids:
            raise ValueError("Campaign filter conflicts with question")
        if self.unknown_year and self.year:
            raise ValueError("Choose a model year or unknown year")
        return self.model_copy(update={"campaign": self.campaign or next(iter(ids), None)})

    def matches(self, record):
        for name in ("campaign", "manufacturer", "make", "model", "component"):
            value = getattr(self, name)
            if value and normalized(value) != normalized(getattr(record, name)):
                return False
        if self.unknown_year and record.year is not None:
            return False
        if self.year and record.year != self.year:
            return False
        if self.report_date and record.report_date != self.report_date.isoformat():
            return False
        return not self.report_year or (record.report_date or "")[:4] == str(self.report_year)


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_k: int = Field(3, ge=1, le=100)
    dense_k: int = Field(20, ge=1, le=500)
    sparse_k: int = Field(20, ge=1, le=500)
    constant: int = Field(60, ge=1)
    pool: int = Field(12, ge=1, le=50)
    queries: int = Field(3, ge=1, le=4)


class Keywords:
    def __init__(self, items):
        self.items = items
        self.engine = BM25Okapi([list(tokens(c.text)) for c in items])

    def search(self, question, limit, allowed):
        scores = self.engine.get_scores(list(tokens(question)))
        ranked = sorted((i for i in allowed if scores[i] > 0),
                        key=lambda i: (-scores[i], self.items[i].id))
        return [(self.items[i], float(scores[i])) for i in ranked[:limit]]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    traces: list = field(default_factory=list)

    def result(self, rank):
        return dict(rank=rank, score=self.score, citation="NHTSA-" + self.chunk.id,
                    chunk=self.chunk.model_dump(), traces=self.traces)


def fuse(lists, constant):
    if constant < 1:
        raise ValueError("RRF constant must be positive")
    merged = {}
    for label, ranking in lists:
        seen = set()
        rank = 0
        for chunk, score in ranking:
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            rank += 1
            hit = merged.setdefault(chunk.id, Hit(chunk, 0.0))
            hit.score += 1 / (constant + rank)
            hit.traces.append(dict(method=label, rank=rank, score=score))
    return sorted(merged.values(), key=lambda h: (-h.score, h.chunk.id))


def rerank(question, hits, model):
    if not hits:
        return []
    scores = model.predict([(question, h.chunk.text) for h in hits],
                           batch_size=8, show_progress_bar=False)
    if len(scores) != len(hits) or not np.isfinite(scores).all():
        raise ValueError("Invalid reranker scores")
    for rank, (hit, score) in enumerate(zip(hits, scores), 1):
        hit.traces.append(dict(method="fusion", rank=rank, score=hit.score))
        hit.score = float(score)
    return sorted(hits, key=lambda h: (-h.score, h.chunk.id))


class Reformulations(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    queries: list[str] = Field(min_length=1, max_length=3)


def expand(question, count, campaign=None, provider=None):
    if not 1 <= count <= 4:
        raise ValueError("Use 1–4 queries")
    if count == 1:
        return [question]
    if provider:
        prompt = json.dumps(dict(question=question, maximum=count - 1, campaign=campaign))
        variants = Reformulations.model_validate_json(provider.reformulate(prompt)).queries
        if len(variants) >= count:
            raise ValueError("Too many reformulations")
    else:
        variants = [question + " " + suffix for suffix in (
            "NHTSA recall component defect", "safety consequence injury risk",
            "corrective action remedy repair")]
    result = [question]
    for variant in variants[:count - 1]:
        variant = variant.strip()
        if not variant or len(variant) > 500:
            raise ValueError("Invalid reformulation")
        ids = {v.upper() for v in CAMPAIGN.findall(variant)}
        if ids and ids != {campaign}:
            raise ValueError("Reformulation changed campaign")
        if campaign and not ids:
            variant += " " + campaign
        if normalized(variant) not in {normalized(q) for q in result}:
            result.append(variant)
    return result


class Retriever:
    def __init__(self, size, *, dense=True, sparse=True, cross=False, loaded=None):
        self.index, self.items = loaded if loaded is not None else restore(
            OUT / f"{size}.json", fingerprint(size))
        self.items_by_id = {item.id: item for item in self.items}
        self.keywords = Keywords(self.items) if sparse else None
        self.model = embeddings.load() if dense else None
        self.cross = None
        if cross:
            from sentence_transformers import CrossEncoder
            self.cross = CrossEncoder(RERANKER, revision=embeddings.RERANKER_REVISION, device="cpu", local_files_only=True)

    def retrieve(self, question, mode, options, filters=None, *, provider=None, rescore=False):
        if not question.strip() or mode not in {"dense", "bm25", "hybrid", "rerank",
                                               "multi", "filtered", "filtered-dense"}:
            raise ValueError("Invalid query or architecture")
        if (mode == "rerank" or rescore) and options.pool < options.top_k:
            raise ValueError("Pool must cover top K")
        start = time.perf_counter()
        constraints = filters or Filters()
        if mode in {"multi", "filtered", "filtered-dense"} or filters is not None:
            constraints = constraints.resolve(question)
        allowed = [i for i, chunk in enumerate(self.items) if constraints.matches(chunk.record)]
        permitted = {self.items[i].id for i in allowed}
        queries = [question]
        if mode == "multi" and allowed:
            queries = expand(question, options.queries, constraints.campaign, provider)
        lists = []
        for number, query in enumerate(queries, 1):
            if not allowed:
                break
            if mode != "bm25":
                vector = embeddings.encode(self.model, ["query: " + query])
                dense, _ = search(self.index, self.items, vector, len(self.items))
                dense = sorted((pair for pair in dense if pair[0].id in permitted),
                               key=lambda pair: (-pair[1], pair[0].id))
                lists.append((f"dense:{number}", dense[:options.dense_k]))
            if mode not in {"dense", "filtered-dense"}:
                sparse = self.keywords.search(query, options.sparse_k, allowed)
                lists.append((f"bm25:{number}", sparse))
        hits = fuse(lists, options.constant)
        if mode in {"dense", "filtered-dense", "bm25"}:
            for hit in hits:
                hit.score = hit.traces[0]["score"]
        rerank_ms = 0.0
        if (mode == "rerank" or rescore) and hits:
            before = time.perf_counter()
            hits = rerank(question, hits[:options.pool], self.cross)
            rerank_ms = (time.perf_counter() - before) * 1000
        elapsed = (time.perf_counter() - start) * 1000
        hits = hits[:options.top_k]
        return dict(architecture=mode, expansion=("llm" if provider else "local") if mode == "multi" else None,
                    queries=queries, filters=constraints.model_dump(mode="json"),
                    status="candidates" if hits else "insufficient_evidence",
                    reason=None if hits else ("No metadata match" if not allowed else "No ranked evidence"),
                    retrieval_ms=elapsed, rerank_ms=rerank_ms,
                    evidence=[h.result(i) for i, h in enumerate(hits, 1)])
