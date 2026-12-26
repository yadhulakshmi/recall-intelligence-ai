"""Record-backed graph expansion for the saved NHTSA corpus."""
import json
from collections import Counter, defaultdict, deque
from time import perf_counter

import networkx as nx
from pydantic import BaseModel, Field

from shared.retrieval import Filters, normalized


class GraphOptions(BaseModel):
    depth: int = Field(2, ge=1, le=4)
    candidates: int = Field(12, ge=1, le=50)
    seeds: int = Field(2, ge=1, le=5)


def node(kind, *parts):
    return kind + ":" + json.dumps(parts, ensure_ascii=False, separators=(",", ":"))


class RecallGraph:
    def __init__(self, engine):
        self.engine = engine
        self.graph = nx.Graph()
        self.records = defaultdict(list)
        self.lookup = defaultdict(set)
        for chunk in engine.items:
            record = chunk.record
            source = node("record", record.record_id)
            self.records[source].append(chunk)
            if source in self.graph:
                continue
            self.graph.add_node(source, kind="record", label=record.record_id,
                                source=record.source, line=record.line,
                                sha256=record.sha256, campaign=record.campaign)
            maker = record.manufacturer
            make = record.make
            entities = [
                ("campaign", record.campaign, (record.campaign,)),
                ("manufacturer", maker, (maker,)),
                ("make", make, (maker, make)),
                ("model", record.model, (maker, make, record.model)),
                ("component", record.component, (record.component,)),
            ]
            if record.year is not None:
                entities.append(("year", str(record.year), (record.year,)))
            for kind, label, key in entities:
                if not label:
                    continue
                target = node(kind, *key)
                self.graph.add_node(target, kind=kind, label=label)
                self.lookup[kind, normalized(label)].add(target)
                self.graph.add_edge(source, target, relationship="has_" + kind,
                                    record_id=record.record_id, line=record.line)

    def stats(self):
        return dict(nodes=len(self.graph), edges=self.graph.number_of_edges(),
                    types=dict(Counter(d["kind"] for _, d in self.graph.nodes(data=True))))

    def resolve(self, kind, label):
        matches = self.lookup.get((kind, normalized(label)), set())
        if len(matches) != 1:
            raise ValueError("Ambiguous entity" if matches else "Unknown entity")
        return next(iter(matches))

    def paths(self, origin, limits, filters):
        if origin not in self.graph:
            raise ValueError("Unknown entity")
        queue = deque([[origin]])
        visited = {origin}
        count = 0
        while queue:
            path = queue.popleft()
            if len(path) > limits.depth:
                continue
            for target in self.graph.neighbors(path[-1]):
                if target in visited:
                    continue
                visited.add(target)
                branch = path + [target]
                if target in self.records:
                    if not filters.matches(self.records[target][0].record):
                        continue
                    yield target, branch
                    count += 1
                    if count >= limits.candidates:
                        return
                queue.append(branch)

    def search(self, question, options, filters=None, limits=None):
        start = perf_counter()
        limits = limits or GraphOptions()
        filters = (filters or Filters()).resolve(question)
        initial = self.engine.retrieve(question, "filtered", options, filters)
        ranked = {}
        for evidence in initial["evidence"]:
            ranked[evidence["chunk"]["id"]] = dict(evidence, paths=[])
        expanded = 0
        for seed in initial["evidence"][:limits.seeds]:
            origin = node("record", seed["chunk"]["record"]["record_id"])
            for target, path in self.paths(origin, limits, filters):
                if expanded >= limits.candidates:
                    break
                expanded += 1
                for chunk in self.records[target][:1]:
                    if chunk.id not in ranked:
                        ranked[chunk.id] = dict(
                            chunk=chunk.model_dump(), citation="NHTSA-" + chunk.id,
                            score=0.0, traces=[], paths=[])
                    hit = ranked[chunk.id]
                    hit["paths"].append(path)
                    hit["score"] += 1 / (60 + seed["rank"] + len(path) - 1)
        ordered = sorted(ranked.values(), key=lambda h: (-h["score"], h["citation"]))
        final = ordered[:options.top_k]
        for rank, hit in enumerate(final, 1):
            hit["rank"] = rank
        return dict(initial, architecture="graph-enhanced", stats=self.stats(),
                    expanded_records=expanded, evidence=final,
                    retrieval_ms=(perf_counter() - start) * 1000)
