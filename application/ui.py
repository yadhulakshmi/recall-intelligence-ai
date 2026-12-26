"""Presentation helpers shared by the assistant, lab and record explorer."""
import re
from functools import lru_cache

import streamlit as st

from application import service
from shared.retrieval import Filters

TEAL = "#00796f"
NAVY = "#163753"
LANGUAGES = {"en": "English", "ml": "Malayalam", "hi": "Hindi"}
FIELDS = {"DESC_DEFECT": "Defect", "CONEQUENCE_DEFECT": "Safety consequence",
          "CORRECTIVE_ACTION": "Recommended remedy"}
DESCRIPTIONS = {
    "filtered": "Applies exact constraints before combining semantic and keyword ranks.",
    "dense": "Finds similar passages using multilingual E5 and FAISS.",
    "bm25": "Ranks keyword matches using term frequency and rarity.",
    "hybrid": "Reciprocal rank fusion combines dense and BM25 positions.",
    "rerank": "An English cross-encoder rescores the hybrid candidate pool.",
    "multi": "Fuses the original question and two local query expansions.",
    "graph": "Expands candidates along source-backed record relationships.",
    "corrective": "Experimental assessment retries weak evidence with alternate retrieval.",
}


def header(title, description):
    st.title(title)
    st.caption(description)


def pipeline(stages):
    st.html('<div class="pipeline">' + "".join(f"<span>{s}</span>" for s in stages) + "</div>")


@lru_cache(maxsize=2)
def choices(size):
    rows = service.records(size)
    options = {name: sorted({getattr(r, name) for r in rows if getattr(r, name) is not None})
               for name in ("manufacturer", "make", "model", "component", "year")}
    options["report_year"] = sorted({int(r.report_date[:4]) for r in rows if r.report_date})
    return options


def filters(size, key):
    options = choices(size)
    left, middle, right = st.columns(3)
    values = {}
    for column, name, label in (
        (left, "manufacturer", "Manufacturer"), (middle, "make", "Make"),
        (right, "model", "Model"), (left, "component", "Component"),
        (middle, "year", "Model year"), (right, "report_year", "Report year")
    ):
        values[name] = column.selectbox(label, [None, *options[name]], key=key + name,
                                        format_func=lambda v: "Any" if v is None else str(v))
    values["campaign"] = st.text_input("NHTSA campaign ID", key=key + "campaign",
                                       placeholder="24V778000").strip() or None
    return Filters(**values)


def order(question):
    if re.search(r"remedy|repair|corrective|fix|പരിഹാരം|उपाय|मरम्मत", question, re.I):
        first = "CORRECTIVE_ACTION"
    elif re.search(r"risk|danger|harm|consequence|injur|safety|അപകട|खतर|जोखिम", question, re.I):
        first = "CONEQUENCE_DEFECT"
    else:
        first = "DESC_DEFECT"
    return [first, *(k for k in FIELDS if k != first)]


def sections(hits, question):
    """Only show the retrieved field spans, once per distinct source statement."""
    seen = set()
    output = []
    for key in order(question):
        for number, hit in enumerate(hits, 1):
            chunk = hit["chunk"]
            if key not in chunk["spans"]:
                continue
            start, end = chunk["spans"][key]
            value = chunk["record"]["fields"][key][start:end].strip()
            identity = " ".join(value.split()).casefold()
            if value and identity not in seen:
                seen.add(identity)
                output.append((FIELDS[key], value, number))
    return output


def source(record, *, fields=True):
    st.caption(f"{record['manufacturer']} · {record['component']} · Reported {record['report_date']}")
    if fields:
        for field, title in FIELDS.items():
            st.markdown("**" + title + "**")
            st.text(record["fields"].get(field) or "No text supplied")
    st.caption(f"NHTSA record {record['record_id']} · Source line {record['line']}")
    st.link_button("Original NHTSA archive", record["source"])
    st.caption("Snapshot SHA-256 " + record["sha256"])


def evidence(hit, number):
    chunk = hit["chunk"]
    r = chunk["record"]
    title = f"[{number}] {r['campaign']} · {r['year'] or 'Unknown'} {r['make']} {r['model']}"
    with st.expander(title):
        st.code(hit["citation"], language=None, wrap_lines=True)
        st.caption(f"Rank {hit['rank']} · Retrieval score {hit['score']:.5f}")
        st.text(chunk["text"])
        source(r, fields=False)
        if hit.get("traces"):
            st.dataframe(hit["traces"], hide_index=True, width="stretch")
        for path in hit.get("paths", []):
            st.text(" → ".join(path))


def traces(result):
    if result.get("contextualized"):
        with st.expander("Query context"):
            st.text("Original: " + result["original"])
            st.text("Contextualized: " + result["contextualized"])
    if len(result.get("queries", [])) > 1:
        with st.expander("Query expansions"):
            for query in result["queries"]:
                st.text(query)
    active = {k: v for k, v in result.get("filters", {}).items() if v is not None and v is not False}
    if active:
        st.caption("Filters · " + " · ".join(f"{k} {v}" for k, v in active.items()))
    if result.get("attempts"):
        with st.expander("Evidence assessment and retries"):
            for attempt in result["attempts"]:
                assessment = attempt["assessment"]
                st.write(attempt["strategy"], assessment["reasons"] or ["Accepted"])
                st.caption("Retrieved " + ", ".join(
                    h["chunk"]["record"]["campaign"] for h in attempt["retrieval"]["evidence"]))


def results(result, compact=False):
    hits = result["evidence"]
    time = f"Retrieval {result['retrieval_ms']:.1f} ms · {len(hits)} candidates"
    if result.get("rerank_ms"):
        time += f" · Reranking {result['rerank_ms']:.1f} ms"
    if "generation_ms" in result:
        time += f" · Generation {result['generation_ms']:.1f} ms"
    if not hits:
        st.warning(result.get("reason") or "Insufficient evidence in this sample.")
    if result.get("generation_status"):
        st.warning(result["generation_status"])
    if result.get("answer"):
        answer = result["answer"]
        if answer["insufficient"]:
            st.warning(answer["limitations"])
        else:
            st.markdown("**Generated answer**")
            st.text(answer["answer"])
            numbers = {h["citation"]: i for i, h in enumerate(hits, 1)}
            st.caption("Sources " + " ".join(f"[{numbers[c]}]" for c in answer["citations"]))
            if answer["limitations"]:
                st.caption(answer["limitations"])
    if hits and not compact and (not result.get("answer") or result["answer"]["insufficient"]):
        r = hits[0]["chunk"]["record"]
        st.markdown(f"**{r['campaign']} · {r['year'] or 'Unknown'} {r['make']} {r['model']}**")
        st.caption(f"Record {r['record_id']} · {r['component']} · English source evidence")
        question = result.get("original", result.get("question", ""))
        for title, value, number in sections(hits[:1], question):
            st.markdown(f"**{title} [{number}]**")
            st.text(value)
    st.caption(time)
    traces(result)
    if compact and hits:
        st.dataframe([{"Rank": h["rank"], "Campaign": h["chunk"]["record"]["campaign"],
                       "Record": h["chunk"]["record"]["record_id"], "Score": round(h["score"], 5)}
                      for h in hits], hide_index=True, width="stretch")
    if hits:
        st.caption("Original English evidence · Expand to inspect citations and source details")
        for number, hit in enumerate(hits, 1):
            evidence(hit, number)
