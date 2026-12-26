import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.data_loader import OUT, RAW, save
from shared.retrieval import Options, Retriever

QUESTIONS = ["What was recalled on the 2007 All In One Mobility Town & Country?","Which recalls mention VMI/Ricon 6-way power seat bases?","What is the safety risk associated with the defective weld between the pivoting plate and pin?","What is the corrective action for NHTSA campaign 10V271000?","What is the capital of France?"]
MODES = ["dense", "bm25", "hybrid", "rerank", "filtered", "multi"]


def main():
    engine = Retriever(5000, cross=True)
    results = []
    for number, question in enumerate(QUESTIONS, 1):
        for mode in MODES:
            result = engine.retrieve(question, mode, Options())
            result["question_number"] = number
            results.append(result)
    lines = {e["chunk"]["record"]["line"] for result in results for e in result["evidence"]}
    with (RAW / "FLAT_RCL_POST_2010.txt").open(encoding="utf8") as source:
        rows = {i: row.rstrip("\r\n").split("\t") for i, row in enumerate(source, 1) if i in lines}
    for result in results:
        summary = []
        for evidence in result["evidence"]:
            record = evidence["chunk"]["record"]
            row = rows[record["line"]]
            assert row[0] == record["record_id"] and row[1] == record["campaign"]
            assert row[19:22] == list(record["fields"].values())
            text = evidence["chunk"]["text"].upper()
            question = result["question_number"]
            relevant = {
                1: record["record_id"] == "86294" and "POWER SEAT" in text,
                2: "VMI/RICON 6-WAY POWER SEAT" in text,
                3: "PIVOTING PLATE PIN" in text and "OCCUPANT MAY BE INJURED" in text,
                4: record["campaign"] == "10V271000" and "REPAIRED FREE OF CHARGE" in text,
                5: False,
            }[question]
            evidence["relevant"] = relevant
            summary.append(("*" if relevant else "") + record["campaign"] + "/" + record["record_id"])
        result["recovered"] = any(e["relevant"] for e in result["evidence"])
        print(result["question_number"], result["architecture"], round(result["retrieval_ms"], 2),
              round(result["rerank_ms"], 2), *summary)
    save(OUT / "phase2-comparison.json", results)


if __name__ == "__main__":
    main()
