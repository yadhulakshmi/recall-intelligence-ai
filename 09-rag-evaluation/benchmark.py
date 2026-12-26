"""Run local retrieval benchmark. No provider or network access."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_phase4 import config
from scripts.plan_phase4 import TARGET
from shared import embeddings
from shared.conversation import Session
from shared.corrective import correct
from shared.data_loader import RAW, read, save
from shared.evaluation import (aggregate, comparable, metrics, ranked_ids, validate_cases,
                               validate_evidence)
from shared.graph import RecallGraph
from shared.multilingual import LanguageOptions, multilingual
from shared.retrieval import Filters, Options, Retriever, RERANKER
from shared.vector_store import restore

HERE = Path(__file__).resolve().parent
COMMON = ("dense", "bm25", "hybrid", "rerank", "filtered", "multi")


def timed(load):
    start = perf_counter()
    value = load()
    return value, (perf_counter() - start) * 1000


def initialize():
    times = {}
    loaded, times["index"] = timed(
        lambda: restore(TARGET / "5000.json", config(5000), directory=TARGET))
    engine, times["bm25"] = timed(lambda: Retriever(5000, dense=False, loaded=loaded))
    engine.model, times["embedding_model"] = timed(embeddings.load)
    from sentence_transformers import CrossEncoder
    engine.cross, times["reranker_model"] = timed(
        lambda: CrossEncoder(RERANKER, revision=embeddings.RERANKER_REVISION, device="cpu", local_files_only=True))
    graph, times["graph"] = timed(lambda: RecallGraph(engine))
    return engine, graph, times


def evaluate(case, method, result, engine, source):
    evidence = result["evidence"]
    checks = [validate_evidence(hit, engine.items_by_id, source) for hit in evidence]
    records = ranked_ids(evidence)
    campaigns = ranked_ids(evidence, "campaign")
    row = dict(id=case["id"], category=case["category"], language=case["language"],
               question=case["question"], method=method, answerable=case["answerable"],
               accepted=bool(evidence), ms=result["retrieval_ms"],
               rerank_ms=result.get("rerank_ms", 0), citations=len(checks),
               valid_ids=sum(c[0] for c in checks), valid_sources=sum(c[1] for c in checks),
               records=records, campaigns=campaigns,
               chunk_ids=[e["chunk"]["id"] for e in evidence],
               expected_records=case["records"], expected_campaigns=case["campaigns"],
               record={str(k): metrics(records, case["records"], k) for k in (1, 3, 5)},
               campaign={str(k): metrics(campaigns, case["campaigns"], k) for k in (1, 3, 5)})
    if method == "corrective":
        row["attempts"] = [dict(strategy=a["strategy"], assessment=a["assessment"],
                                 ms=a["retrieval"]["retrieval_ms"]) for a in result["attempts"]]
        row["retry_ms"] = sum(a["ms"] for a in row["attempts"][1:])
    if method == "conversation":
        row["contextualized"] = result["contextualized"]
    return row


def run():
    engine, graph, times = initialize()
    cases = read(HERE / "cases.json")
    validate_cases(cases, engine.items_by_id)
    lines = {c.record.line for c in engine.items}
    with (RAW / "FLAT_RCL_POST_2010.txt").open(encoding="utf8") as stream:
        source = {i: row.rstrip("\r\n").split("\t") for i, row in enumerate(stream, 1)
                  if i in lines}
    options = Options(top_k=5)
    warm = next(c for c in cases if c["split"] == "development")
    engine.retrieve(warm["question"], "rerank", options)
    sessions = {}
    results = []
    groups = defaultdict(list)
    for case in cases:
        if case["split"] != "benchmark":
            continue
        q = case["question"]
        category = case["category"]
        filters = Filters(**case["filters"])

        def add(method, result, group):
            row = evaluate(case, method, result, engine, source)
            results.append(row)
            groups[group, method].append(row)

        if category == "conversation":
            session = sessions.setdefault(case["sequence"], Session(engine, options))
            add("conversation", session.ask(q), "conversation")
        elif category == "graph":
            add("graph", graph.search(q, options), "graph")
            add("filtered", engine.retrieve(q, "filtered", options), "graph")
        elif category == "multilingual":
            for method in ("dense", "hybrid"):
                settings = LanguageOptions(language=case["language"], method=method)
                add("multilingual-" + method,
                    multilingual(engine, q, options, settings=settings), "multilingual")
        else:
            if case["answerable"]:
                for mode in COMMON:
                    explicit = filters if mode in ("filtered", "multi") else None
                    add(mode, engine.retrieve(q, mode, options, explicit), "common")
                add("corrective", correct(engine, q, options, filters), "common")
            else:
                add("corrective", correct(engine, q, options), "negative")
    shared = {m: [r["id"] for r in rows] for (g, m), rows in groups.items() if g == "common"}
    if not comparable(shared):
        raise ValueError("Incompatible question subsets")
    summary = {g + "/" + m: aggregate(rows) for (g, m), rows in groups.items()}
    summary["all/corrective"] = aggregate([r for r in results if r["method"] == "corrective"])
    breakdown = {}
    for (group, method), rows in groups.items():
        for dimension in ("category", "language"):
            for value in sorted({r[dimension] for r in rows}):
                breakdown[f"{group}/{method}/{dimension}/{value}"] = aggregate(
                    [r for r in rows if r[dimension] == value])
    failures = [r for r in results if (r["answerable"] and not r["record"]["5"]["hit"])
                or (not r["answerable"] and r["accepted"])]
    output = dict(startup_ms=times, sample=read(TARGET / "manifest.json")["stats"],
                  summary=summary, breakdown=breakdown, results=results, failures=failures)
    save(TARGET / "benchmark.json", output)
    with (TARGET / "results.csv").open("w", newline="", encoding="utf8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]) + ["attempts", "retry_ms",
                                                                     "contextualized"])
        writer.writeheader()
        for row in results:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict))
                             else v for k, v in row.items()})
    print("Startup", times)
    for label, values in summary.items():
        print(label, values["questions"], values["record"].get("5"), values["latency_ms"],
              values.get("abstention"))
    print("Failures", len(failures), "citations", sum(r["citations"] for r in results),
          "valid", sum(r["valid_sources"] for r in results), sum(r["valid_ids"] for r in results))


if __name__ == "__main__":
    run()
