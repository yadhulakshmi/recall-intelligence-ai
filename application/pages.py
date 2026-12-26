"""Interactive Streamlit views."""
import json

import pandas as pd
import streamlit as st

from application import service
from application.generation import generate
from application.ui import (DESCRIPTIONS, LANGUAGES, filters, header, pipeline, results, source)
from shared.graph import GraphOptions
from shared.retrieval import Filters


def reset_conversation():
    for key in ("conversation", "assistant_history", "assistant_question"):
        st.session_state.pop(key, None)


def set_question(text):
    st.session_state.assistant_question = text


def assistant(size, provider_factory=None):
    header("Recall Assistant", "Ask about a US recall, vehicle or component. Review the source before acting.")
    language = st.radio("Question language", list(LANGUAGES), format_func=LANGUAGES.get,
                        horizontal=True, key="assistant_language")
    conversational = st.toggle("Conversation", disabled=language != "en") and language == "en"
    if language != "en":
        st.info("Retrieval returns English source evidence. Generated answers require an approved provider.")
        summary = service.benchmark()["breakdown"]
        scores = [summary[f"multilingual/multilingual-{method}/language/{language}"]["record"]["5"]["recall"]
                  for method in ("dense", "hybrid")]
        st.caption(f"Phase 4 recall@5 · Dense {scores[0]:.0%} · Hybrid {scores[1]:.0%}")
    with st.form("assistant", clear_on_submit=False):
        question = st.text_area("Recall question", key="assistant_question", height=82,
                                placeholder="Ask about a recall, safety risk or remedy…")
        with st.expander("Advanced retrieval settings"):
            left, right = st.columns([3, 1])
            methods = list(service.METHODS) if language == "en" else ["filtered", "dense"]
            method = left.selectbox("Architecture", methods, format_func=service.METHODS.get,
                                    disabled=conversational)
            top = right.selectbox("Top K", [1, 3, 5, 10], index=1)
            st.caption(DESCRIPTIONS[method])
            constraints = filters(size, "assistant_")
        requested = st.checkbox("Generate a grounded answer", disabled=provider_factory is None)
        if provider_factory is None:
            st.caption("Retrieval only · Live generation requires separate approval.")
        submitted = st.form_submit_button("Find evidence", type="primary", icon=":material/search:")
    st.button("Reset session" if conversational else "New conversation",
              on_click=reset_conversation, icon=":material/refresh:")
    if not st.session_state.get("assistant_history") and not submitted:
        record = service.records(size)[1]
        suggestions = {
            "en": (f"What is the remedy for {record.campaign}?",
                   f"What is the safety risk for {record.campaign}?"),
            "ml": (f"{record.campaign} തിരിച്ചുവിളിക്കലിന് പരിഹാരം എന്താണ്?",
                   f"{record.campaign} സുരക്ഷാ അപകടം എന്താണ്?"),
            "hi": (f"{record.campaign} के लिए क्या उपाय है?", f"{record.campaign} में क्या जोखिम है?"),
        }
        for col, text in zip(st.columns(2), suggestions[language]):
            col.button(text, on_click=set_question, args=(text,), width="stretch")
    if submitted:
        if not question.strip():
            st.warning("Enter a question to search.")
            return
        with st.spinner("Searching the saved index…"):
            if conversational:
                if "conversation" not in st.session_state:
                    st.session_state.conversation = service.conversation(size, top)
                session = st.session_state.conversation
                session.options = session.options.model_copy(update={"top_k": top})
                result = session.ask(question, constraints)
                result["language"] = language
            else:
                result = service.search(size, question, method, constraints, top, language)
            if requested and provider_factory and result["evidence"]:
                try:
                    provider = provider_factory()
                    generate(service.engine(size), result, provider)
                except Exception:
                    result["generation_status"] = "Provider unavailable. Showing source evidence only."
            history = st.session_state.get("assistant_history", [])
            st.session_state.assistant_history = (history + [(question, result)])[-5:]
    history = st.session_state.get("assistant_history", [])
    if history:
        st.subheader("Candidate evidence")
        for text, result in reversed(history):
            with st.chat_message("user"):
                st.text(text)
            with st.chat_message("assistant"):
                st.caption(f"{LANGUAGES[result['language']]} · {result['architecture']} · "
                           "Check source relevance before relying on a passage.")
                results(result)


def lab(size):
    header("Architecture Lab", "Compare the same question across retrieval strategies.")
    pipeline(["Question", "Candidate search", "Rank or assess", "Source evidence"])
    with st.expander("How the architectures differ"):
        for key, title in service.METHODS.items():
            st.markdown(f"**{title}** · {DESCRIPTIONS[key]}")
        st.caption("RRF adds 1 / (60 + rank) per retrieval list. Scores are method-specific.")
    with st.form("comparison"):
        question = st.text_input("Question", placeholder="What is the safety risk for 24V778000?")
        left, right = st.columns([4, 1])
        methods = left.multiselect("Compare up to four methods", list(service.METHODS),
                                   default=["filtered", "bm25"], format_func=service.METHODS.get,
                                   max_selections=4)
        top = right.selectbox("Top K", [1, 3, 5], index=1)
        with st.expander("Metadata filters"):
            constraints = filters(size, "lab_")
        submitted = st.form_submit_button("Compare retrieval", type="primary")
    rate = service.benchmark()["summary"]["all/corrective"]["abstention"]["false_rejection"]
    st.warning(f"Experimental corrective retrieval rejected {rate:.1%} of answerable benchmark cases.")
    if submitted:
        st.session_state.pop("lab_results", None)
        if not methods or not question.strip():
            st.warning("Choose at least one method and enter a question.")
            return
        with st.spinner("Comparing local retrieval methods…"):
            st.session_state.lab_results = [
                (m, service.search(size, question, m, constraints, top)) for m in methods]
    saved = st.session_state.get("lab_results", [])
    if saved:
        st.text(saved[0][1]["question"])
        st.caption("Compare ranks and passages. Raw scores use different scales.")
        for offset in range(0, len(saved), 2):
            for column, (method, result) in zip(st.columns(2), saved[offset:offset + 2]):
                with column:
                    st.subheader(service.METHODS[method])
                    results(result, compact=True)


COLORS = {"record": "#b7e6dd", "campaign": "#bad7f7", "model": "#dcd4fa",
          "component": "#fbe1b8", "manufacturer": "#f6ced8", "make": "#c9e4b2",
          "year": "#d8e2ec"}


def explorer(size):
    header("Knowledge Graph", "Trace vehicle associations to individual NHTSA records.")
    with st.spinner("Loading the local graph…"):
        graph = service.graph(size)
    stats = graph.stats()
    for col, (label, value) in zip(st.columns(3), [("Entities", stats["nodes"]),
                                                     ("Relationships", stats["edges"]),
                                                     ("Source records", stats["types"]["record"])]):
        col.metric(label, f"{value:,}", border=True)
    left, center, right = st.columns([1, 3, 1])
    kind = left.selectbox("Entity type", ["campaign", "manufacturer", "make", "model", "component", "year"])
    nodes = sorted((key for key, data in graph.graph.nodes(data=True) if data["kind"] == kind),
                   key=lambda key: graph.graph.nodes[key]["label"])

    def label(key):
        parts = json.loads(key.split(":", 1)[1])
        return " / ".join(map(str, parts))

    default = max(nodes, key=graph.graph.degree) if kind == "campaign" else nodes[0]
    selected = center.selectbox("Search " + kind, nodes, format_func=label,
                                index=nodes.index(default), key="graph_" + kind)
    depth = right.slider("Traversal depth", 1, 3, 1)
    paths = list(graph.paths(selected, GraphOptions(depth=depth, candidates=6), Filters()))
    if not paths:
        st.info("No matching relationships at this depth.")
        return
    edges = set()
    for target, path in paths:
        edges.update(zip(path, path[1:]))
        for neighbor in graph.graph.neighbors(target):
            if graph.graph.nodes[neighbor]["kind"] in {"campaign", "model", "component"}:
                edges.add((target, neighbor))
    keys = sorted({k for pair in edges for k in pair})
    names = {key: "n" + str(i) for i, key in enumerate(keys)}
    dot = ['graph { rankdir=LR; node [shape=box style="rounded,filled" fontname="Arial"];']
    for key in keys:
        kind = graph.graph.nodes[key]["kind"]
        text = json.dumps(kind + "\n" + graph.graph.nodes[key]["label"], ensure_ascii=False)
        dot.append(f'{names[key]} [label={text} fillcolor="{COLORS[kind]}"];')
    for a, b in sorted(edges):
        relationship = graph.graph.edges[a, b]["relationship"].replace("has_", "")
        dot.append(f'{names[a]} -- {names[b]} [label="{relationship}"];')
    st.html('<div class="legend">' + "".join(
        f'<span style="background:{color}">{kind.title()}</span>' for kind, color in COLORS.items()
    ) + "</div>")
    st.graphviz_chart("\n".join(dot + ["}"]), width="stretch")
    st.caption("Up to six records · Each edge represents an attribute recorded in the source.")
    for target, path in paths:
        chunk = graph.records[target][0]
        with st.expander(f"{chunk.record.campaign} · {chunk.record.make} {chunk.record.model}"):
            st.text(" → ".join(f"{graph.graph.nodes[k]['kind']} {label(k)}" for k in path))
            st.code("NHTSA-" + chunk.id, language=None, wrap_lines=True)
            source(chunk.record.model_dump())


def reset_dataset():
    for key in list(st.session_state):
        if key.startswith("data_"):
            del st.session_state[key]


def dataset(size):
    header("Dataset Explorer", "Browse indexed vehicle records from the 2010–2026 report-year sample.")
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    query = left.text_input("Search records", placeholder="Vehicle, campaign, record ID or recall text",
                            key="data_search")
    right.button("Reset filters", on_click=reset_dataset, icon=":material/restart_alt:")
    with st.expander("Record filters"):
        constraints = filters(size, "data_").resolve("")
    rows = service.browse(size, query, constraints)
    if not rows:
        st.info("0 matching records. Adjust your search or reset the filters.")
        return
    pages = (len(rows) + 9) // 10
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    signature = (size, query, constraints.model_dump_json())
    if st.session_state.get("data_signature") != signature:
        st.session_state.data_page = 1
        st.session_state.data_signature = signature
    page = right.number_input("Page", min_value=1, max_value=pages, key="data_page")
    left.caption(f"{len(rows):,} matching records · Page {page} of {pages}")
    visible = rows[(page - 1) * 10:page * 10]
    table = pd.DataFrame([{"Campaign": r.campaign, "Manufacturer": r.manufacturer,
                           "Make": r.make, "Model": r.model, "Year": r.year or "Unknown",
                           "Component": r.component, "Report date": r.report_date}
                          for r in visible])
    event = st.dataframe(table, hide_index=True, width="stretch", on_select="rerun",
                         selection_mode="single-row", key=f"data_table_{page}_{visible[0].record_id}")
    selected = event.selection.rows[0] if event.selection.rows else 0
    if selected >= len(visible):
        selected = 0
    record = visible[selected]
    st.subheader(f"{record.campaign} · {record.make} {record.model}")
    st.caption("Select a table row to inspect its source record.")
    source(record.model_dump())
