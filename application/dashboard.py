"""Phase 4 dashboards. The historical benchmark is read-only."""
from collections import Counter
from html import escape

import pandas as pd
import streamlit as st

from application import service
from application.audit import coverage, provenance
from application.ui import header, pipeline, NAVY, TEAL


def comparison(summary, cutoff=5, unit="record"):
    rows = []
    for name, item in summary.items():
        if not name.startswith("common/"):
            continue
        values = item[unit][str(cutoff)]
        rows.append({"Architecture": service.METHODS[name.split("/")[1]],
                     "Recall@1": item[unit]["1"]["recall"], "Recall@3": item[unit]["3"]["recall"],
                     "Recall@5": item[unit]["5"]["recall"], "Precision": values["precision"],
                     "Hit rate": values["hit"], "MRR": values["reciprocal_rank"],
                     "nDCG": values["ndcg"], "Mean ms": item["latency_ms"]["mean"],
                     "Median ms": item["latency_ms"]["median"], "P95 ms": item["latency_ms"]["p95"]})
    return pd.DataFrame(rows).set_index("Architecture")


def chart_data(table):
    return table.rename(index={"Cross-encoder reranking": "Reranking",
                               "Metadata-filtered hybrid": "Filtered hybrid"})


def verified_citations():
    checks = provenance()
    return f"{checks['sources']:,} / {checks['total']:,}"


def overview(size, navigate, enabled=False):
    header("Recall Intelligence AI", "Explore US vehicle recalls through source-backed search and retrieval benchmarks.")
    data = service.benchmark()
    counts, years = coverage(size)
    summary = data["summary"]
    rows = service.records(size)
    for box, (name, value) in zip(st.columns(4), [
            ("Indexed records", counts["records"]), ("Campaigns", counts["campaigns"]),
            ("Manufacturers", counts["manufacturers"]), ("Components", counts["components"])]):
        box.metric(name, f"{value:,}", border=True)
    st.caption(f"NHTSA ODI · {min(years)}–{max(years)} reports · {counts['chunks']:,} chunks · "
               f"Snapshot {rows[0].sha256[:12]}… · {len(service.METHODS) + 2} retrieval architectures")
    pipeline(["Question", "Metadata", "Dense + BM25", "Rank fusion", "Cited evidence"])
    for col, destination in zip(st.columns(3), ["Recall Assistant", "Architecture Lab", "Dataset Explorer"]):
        col.button(destination, on_click=navigate, args=(destination,), width="stretch",
                   type="primary" if destination == "Recall Assistant" else "secondary")
    st.caption("Local retrieval available · " + ("Generation enabled on request" if enabled else
                                                "Generation requires separate approval"))
    left, right = st.columns(2)
    with left:
        st.subheader("Report-year coverage")
        st.bar_chart(pd.DataFrame({"Records": dict(sorted(years.items()))}), color=TEAL,
                     x_label="Report year", y_label="Records", height=255)
    with right:
        st.subheader("Leading components")
        components = Counter(r.component for r in rows)
        top = components.most_common(7)
        markup = ['<div class="component-list">']
        for label, count in top:
            width = 100 * count / top[0][1]
            markup.append(f'<div><span>{escape(label)}</span><b>{count:,}</b>'
                          f'<i style="width:{width:.1f}%"></i></div>')
        st.html("".join(markup) + "</div>")
    st.caption("Year-balanced sample · Record counts do not estimate national recall rates.")
    st.subheader("Retrieval performance")
    filtered = summary["common/filtered"]
    st.markdown(f"**Recommended · Metadata-filtered hybrid** — {filtered['record']['5']['recall']:.1%} "
                f"recall@5 and {filtered['latency_ms']['median']:.0f} ms median on "
                f"{filtered['questions']} shared portfolio questions.")
    st.caption("Five questions supplied exact metadata. Results depend on filter quality and corpus coverage.")
    st.bar_chart(chart_data(comparison(summary))[["Recall@5"]] * 100, color=NAVY, horizontal=True,
                 x_label="Record recall at 5 (%)", y_label="Architecture", height=245)
    st.success(f"Source provenance rechecked · {verified_citations()} benchmark citations")


def evaluation():
    header("Evaluation Dashboard", "Saved Phase 4 portfolio · Retrieval quality and latency")
    data = service.benchmark()
    summary = data["summary"]
    cases = {r["id"] for r in data["results"]}
    shared = summary["common/filtered"]
    for box, (title, value) in zip(st.columns(4), [
            ("Benchmark cases", len(cases)), ("Shared questions", shared["questions"]),
            ("Retrieval runs", len(data["results"])), ("Verified sources", verified_citations())]):
        box.metric(title, value, border=True)
    st.markdown("**Recommended · Metadata-filtered hybrid**")
    st.caption("Five shared cases supply exact metadata to filtered and multi-query retrieval. "
               "These results measure retrieval, not generated-answer accuracy.")
    a, b = st.columns(2)
    unit = a.selectbox("Ranking unit", ["record", "campaign"])
    cutoff = b.selectbox("Metric cutoff", [1, 3, 5], index=2)
    table = comparison(summary, cutoff, unit)
    left, right = st.columns(2)
    with left:
        st.subheader(f"{unit.title()} recall at {cutoff}")
        st.bar_chart(chart_data(table)[[f"Recall@{cutoff}"]] * 100, color=TEAL, horizontal=True,
                     x_label="Recall (%)", y_label="Architecture", height=270)
    with right:
        st.subheader("Median warm retrieval")
        st.bar_chart(chart_data(table)[["Median ms"]], color=NAVY, horizontal=True,
                     x_label="Latency (ms)", y_label="Architecture", height=270)
    display = table.copy()
    for k in display.columns:
        display[k] = display[k].map(lambda v: f"{v:.1f} ms" if k.endswith("ms") else f"{v:.1%}")
    st.dataframe(display, width="stretch")
    st.subheader("Corrective evidence assessment")
    decisions = summary["all/corrective"]["abstention"]
    for box, key in zip(st.columns(3), ("accuracy", "false_acceptance", "false_rejection")):
        box.metric(key.replace("_", " ").title(), f"{decisions[key]:.1%}", border=True)
    st.warning(f"Experimental · Rejected {decisions['false_rejection']:.1%} of answerable cases. "
               f"Assessed {decisions['answerable']} answerable and {decisions['unanswerable']} negative cases.")
    st.subheader("Specialized subsets")
    rows = []
    for name, item in summary.items():
        group, method = name.split("/")
        if group in ("multilingual", "graph", "conversation"):
            values = item[unit][str(cutoff)]
            rows.append({"Group": group.title(), "Method": service.METHODS.get(method, method.title()),
                         "Cases": item["questions"], "Recall": f"{values['recall']:.1%}",
                         "MRR": f"{values['reciprocal_rank']:.1%}",
                         "Median": f"{item['latency_ms']['median']:.1f} ms"})
    st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander("Category and language breakdown"):
        dimension = st.selectbox("Group by", ["category", "language"])
        rows = []
        for name, item in data["breakdown"].items():
            if f"/{dimension}/" in name and item[unit]:
                group, method, _, label = name.split("/")
                rows.append({"Subset": group.title(), "Method": service.METHODS.get(method, method),
                             "Group": label, "Questions": item["questions"],
                             "Recall": f"{item[unit][str(cutoff)]['recall']:.1%}",
                             "Median": f"{item['latency_ms']['median']:.1f} ms"})
        st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander("Citation and provenance checks"):
        checks = provenance()
        st.write(f"{checks['identifiers']:,} valid IDs · {checks['sources']:,} verified source occurrences")
        st.caption("Read-only recheck against indexed chunks and NHTSA source lines. The historical "
                   "validator compared tuple spans with JSON lists and incorrectly reported zero.")
    with st.expander(f"Failure analysis · {len(data['failures'])} misses"):
        st.dataframe([{"Case": row["id"], "Method": service.METHODS.get(row["method"], row["method"]),
                       "Question": row["question"], "Expected": ", ".join(row["expected_campaigns"]),
                       "Returned": ", ".join(row["campaigns"])} for row in data["failures"]],
                     hide_index=True, width="stretch")
    st.caption("Seed 2027 · Report-year rotation across 2010–2026 · Source-derived and provisional labels.")
