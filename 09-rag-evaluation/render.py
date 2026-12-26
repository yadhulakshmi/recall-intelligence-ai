"""Render reusable local comparison tables and SVG charts from measured results."""
import csv
from html import escape
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plan_phase4 import TARGET
from shared.data_loader import read


def chart(name, values, maximum, suffix):
    height = 65 + 36 * len(values)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="760" height="{height}" '
           f'viewBox="0 0 760 {height}">',
           f'<title>{escape(name)}</title><rect width="100%" height="100%" fill="#fff"/>',
           '<g font-family="Arial,sans-serif" font-size="15" fill="#17344a">',
           f'<text x="18" y="26" font-size="19">{escape(name)}</text>']
    for index, (label, value) in enumerate(values):
        y = 45 + index * 36
        width = 440 * value / maximum
        svg.extend([f'<text x="18" y="{y+17}">{escape(label)}</text>',
                    f'<rect x="174" y="{y}" width="{width:.2f}" height="22" fill="#147b81"/>',
                    f'<text x="{184+width:.2f}" y="{y+17}">{value:.2f}{suffix}</text>'])
    svg.append("</g></svg>")
    return "\n".join(svg)


def render():
    data = read(TARGET / "benchmark.json")
    summary = data["summary"]
    common = {k.split("/")[1]: v for k, v in summary.items() if k.startswith("common/")}
    recalls = [(k, v["record"]["5"]["recall"] * 100) for k, v in common.items()]
    times = [(k, v["latency_ms"]["median"]) for k, v in common.items()]
    for filename, text in [
        ("recall.svg", chart("Record recall at 5 · shared questions", recalls, 100, "%")),
        ("latency.svg", chart("Median warm retrieval · shared questions", times,
                              max(v for _, v in times), " ms"))]:
        (TARGET / filename).write_text(text, encoding="utf8")
    report = ["# Phase 4 retrieval benchmark", "",
              "The 5,000-record year-balanced corpus covers reports from 2010–2026. "
              "Each case ran once after warm-up. Six development cases are excluded. "
              "The common comparison uses 36 answerable questions. The specialized groups "
              "use different questions and should be interpreted separately.", "",
              "## Record results", "",
              "| Group / method | Cases | K | Precision | Recall | Hit rate | MRR | nDCG |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, values in summary.items():
        for k, metrics in values["record"].items():
            numbers = " | ".join(f"{v:.3f}" for v in metrics.values())
            report.append(f"| {name} | {values['questions']} | {k} | {numbers} |")
    report += ["", "## Latency in milliseconds", "",
               "| Group / method | Mean | Median | P95 |",
               "|---|---:|---:|---:|"]
    for name, values in summary.items():
        numbers = " | ".join(f"{v:.2f}" for v in values["latency_ms"].values())
        report.append(f"| {name} | {numbers} |")
    report.extend(["", "## Startup", ""])
    report.extend(f"- {key} {value:.2f} ms" for key, value in data["startup_ms"].items())
    rerank = [r["rerank_ms"] for r in data["results"] if r["method"] == "rerank"]
    retries = [r["retry_ms"] for r in data["results"] if r["method"] == "corrective"]
    report.extend(["", f"Mean cross-encoder overhead {mean(rerank):.2f} ms. "
                   f"Mean corrective retry time including zero-retry cases {mean(retries):.2f} ms. "
                   f"Multi-query minus hybrid mean {common['multi']['latency_ms']['mean'] - common['hybrid']['latency_ms']['mean']:.2f} ms.",
                   "", "## Abstention and provenance", ""])
    decisions = summary["all/corrective"]["abstention"]
    report.extend(f"- {key} {value}" for key, value in decisions.items())
    for key in ("citations", "valid_ids", "valid_sources"):
        report.append(f"- {key} {sum(r[key] for r in data['results'])}")
    report += ["", "## Misses and false acceptances", ""]
    for row in data["failures"]:
        report.append(f"- {row['id']} {row['method']} — {row['question']}")
    report += ["", "## Category and language breakdown", "",
               "| Group | Cases | Record recall at 5 | Median ms |",
               "|---|---:|---:|---:|"]
    for key, values in data["breakdown"].items():
        recall = values["record"].get("5", {}).get("recall")
        label = f"{recall:.3f}" if recall is not None else "—"
        report.append(f"| {key} | {values['questions']} | {label} | {values['latency_ms']['median']:.2f} |")
    report.extend(["", "The JSON includes campaign metrics, all ranked IDs and judgment details. "
                   "The CSV contains per-question results. Labels are source-derived or provisional. "
                   "No human review or live answer generation was performed."])
    (TARGET / "report.md").write_text("\n".join(report) + "\n", encoding="utf8")
    with (TARGET / "summary.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["group", "unit", "k", "questions", "precision", "recall",
                         "hit", "mrr", "ndcg", "mean_ms", "median_ms", "p95_ms"])
        for name, values in {**summary, **data["breakdown"]}.items():
            for unit in ("record", "campaign"):
                for k, scores in values[unit].items():
                    writer.writerow([name, unit, k, values["questions"], *scores.values(),
                                     *values["latency_ms"].values()])


if __name__ == "__main__":
    render()
