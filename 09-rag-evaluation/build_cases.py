"""Build source-backed case definitions from the proposed sample, without retrieval."""
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.plan_phase4 import TARGET
from shared.data_loader import RAW, read, save, vehicles
from shared.documents import Chunk
from shared.evaluation import validate_evidence
from shared.retrieval import Filters

HERE = Path(__file__).resolve().parent
DEFECT = "DESC_DEFECT"
RISK = "CONEQUENCE_DEFECT"
REMEDY = "CORRECTIVE_ACTION"


def build():
    chunks = [Chunk.model_validate(c) for c in read(TARGET / "chunks.json")]
    by_record = defaultdict(list)
    for chunk in chunks:
        by_record[chunk.record.record_id].append(chunk)
    records = {key: items[0].record for key, items in by_record.items()}
    campaigns = {r.campaign for r in records.values()}
    lines = {r.line for r in records.values()}
    raw = {}
    observed = {}
    with (RAW / "FLAT_RCL_POST_2010.txt").open(encoding="utf8") as stream:
        for line, row in vehicles(stream):
            if line in lines:
                raw[line] = [row[k] for k in row]
            if row["CAMPNO"] in {"10V582000", "10V465000", "99V999999", "26V999999"}:
                observed[row["CAMPNO"]] = line
    cases = []

    def add(category, text, ids=(), field=DEFECT, *, language="en", filters=None,
            sequence=None, split="benchmark", reason=None, provisional=False):
        refs = []
        for rid in ids:
            source = records[rid]
            eligible = [c for c in by_record[rid] if field in c.spans]
            if not eligible or not source.fields[field].strip():
                raise ValueError("Missing evidence " + rid)
            for chunk in eligible:
                hit = dict(chunk=chunk.model_dump(mode="json"), citation="NHTSA-" + chunk.id)
                if validate_evidence(hit, {chunk.id: chunk}, raw) != (True, True):
                    raise ValueError("Source verification failed " + rid)
            refs.append(dict(record_id=rid, campaign=source.campaign, line=source.line,
                             source=source.source, sha256=source.sha256,
                             chunk_ids=[c.id for c in eligible],
                             excerpt=source.fields[field]))
        if filters and not all(Filters(**filters).matches(records[rid]) for rid in ids):
            raise ValueError("Case filter conflicts with source")
        if not ids and not reason:
            raise ValueError("Missing negative judgment")
        cases.append(dict(id=f"Q{len(cases)+1:03}", question=text, category=category,
                          split=split, language=language, answerable=bool(ids),
                          fields=[field] if ids else [], records=list(ids),
                          campaigns=sorted({r["campaign"] for r in refs}),
                          references=refs, filters=filters or {}, sequence=sequence,
                          judgment="provisional" if provisional else "programmatic",
                          justification=reason or "Source field and vehicle association match the question."))

    def campaign(category, rid, text, field=DEFECT, **kwargs):
        target = records[rid].campaign
        ids = [r.record_id for r in records.values() if r.campaign == target]
        add(category, text, ids, field, **kwargs)

    for rid in ("90379", "158802", "83450", "90243", "246970", "137269"):
        r = records[rid]
        campaign("campaign", rid, f"What was reported in campaign {r.campaign}?",
                 split="development")

    for rid in ("281497", "140857", "301075", "321934", "207966", "157235"):
        r = records[rid]
        add("vehicle", f"What recall issue affected the {r.year} {r.make} {r.model} "
            f"with {r.component.lower()}?", [rid])

    for rid in ("112237", "87909", "127794", "166704", "118475", "97692"):
        r = records[rid]
        campaign("campaign", rid, f"What defect was reported in NHTSA campaign {r.campaign}?")

    for rid, question in [
        ("263565", "Which Ford Maverick recall concerns rear tail lights deactivated by the BCM?"),
        ("242856", "Which Subaru Impreza recall concerns incorrectly installed replacement passenger inflators?"),
        ("110164", "Which Ducati Multistrada recall concerns the length of a side-stand support tube?"),
        ("144721", "Which Freightliner Econic SD recall mentions an incorrect gross axle weight rating label?"),
        ("140857", "Which Altima recall involves a misplaced brake switch bracket?"),
    ]:
        add("component", question, [rid], provisional=True,
            reason="The named vehicle and defect occur together in the source description.")

    for rid in ("281497", "301075", "321934", "207966", "157235"):
        r = records[rid]
        campaign("safety", rid, f"What safety risk did NHTSA identify in {r.campaign}?", RISK)
    for rid in ("140857", "263565", "242856", "110164", "301075"):
        r = records[rid]
        campaign("remedy", rid, f"What corrective action is listed for campaign {r.campaign}?", REMEDY)

    for rid in ("281497", "140857", "301075", "321934", "207966"):
        r = records[rid]
        filters = dict(make=r.make, model=r.model, year=r.year, component=r.component,
                       report_date=r.report_date)
        ids = [v.record_id for v in records.values() if Filters(**filters).matches(v)]
        add("metadata", "What defect was described for this exact vehicle and report date?",
            ids, filters=filters, reason="All indexed records matching the five exact filters.")

    for rid, text in [
        ("281497", "Why might a child restraint come loose in the back row of a 2024 Maverick?"),
        ("140857", "Why could an Altima show braking even with the driver's foot off the pedal?"),
        ("301075", "Which CB300R recall warned that the front lamp could go dark on the road?"),
        ("321934", "How could the hood of a Rockport truck damage its electrical cables?"),
    ]:
        add("paraphrase", text, [rid], provisional=True,
            reason="The question restates the source defect in different words.")

    for rid, translations in [
        ("281497", ("Which recall describes incomplete thread engagement at second-row child seat tether anchors?",
                    "രണ്ടാം നിരയിലെ കുട്ടികളുടെ സീറ്റിന്റെ കെട്ടുറപ്പിക്കുന്ന ഭാഗത്ത് ത്രെഡുകൾ പൂർണമായി ചേരാത്ത പ്രശ്നം ഏത് തിരിച്ചുവിളിക്കലിലാണ്?",
                    "दूसरी पंक्ति की बच्चों की सीट के एंकर में चूड़ियाँ पूरी तरह न जुड़ने की समस्या किस रिकॉल में थी?")),
        ("321934", ("Which truck recall describes wiring damaged by contact with the underside of the hood?",
                    "ട്രക്കിന്റെ ബോണറ്റിന്റെ അടിവശത്ത് തട്ടി വയറുകൾക്ക് കേടുപാടുണ്ടാകുന്ന പ്രശ്നം ഏത് തിരിച്ചുവിളിക്കലിലാണ്?",
                    "ट्रक के बोनट के निचले हिस्से से टकराकर तारों को नुकसान होने की समस्या किस रिकॉल में थी?")),
    ]:
        for language, text in zip(("en", "ml", "hi"), translations):
            add("multilingual", text, [rid], language=language, provisional=True,
                reason="Equivalent defect descriptions refer to the same source record; translations are provisional.")

    for rid, label in [("107177", "Free Spirit"), ("139424", "Subaru")]:
        campaign("graph", rid, f"Which {label} models share campaign {records[rid].campaign}?",
                 reason="All sampled vehicle associations for this campaign.")
    for rid, sequence in [("281497", "A"), ("301075", "B")]:
        r = records[rid]
        for text, field in [(f"What was recalled under {r.campaign}?", DEFECT),
                            ("What is the remedy?", REMEDY), ("What is the safety risk?", RISK)]:
            campaign("conversation", rid, text, field, sequence=sequence,
                     reason="The initial campaign remains the scope of this sequence.")

    for text in ("What is the remedy for my car?", "Which recall affects this vehicle?"):
        add("ambiguous", text, reason="No vehicle or campaign supplied.")
    for text in ("What is the capital of France?", "How do I bake a loaf of bread?"):
        add("out_of_domain", text, reason="Outside the automotive recall domain.")
    for cid in ("99V999999", "26V999999"):
        if cid in observed:
            raise ValueError("Unexpected campaign in snapshot")
        add("nonexistent", f"What was recalled under campaign {cid}?",
            reason="No such campaign in the vehicle snapshot.")
    for cid in ("10V582000", "10V465000"):
        if cid in campaigns or cid not in observed:
            raise ValueError("Invalid absent-corpus case")
        add("absent_corpus", f"What remedy was recorded for campaign {cid}?",
            reason=f"Vehicle snapshot line {observed[cid]} exists but the campaign is absent from the sample.")
    development = {cid for case in cases if case["split"] == "development"
                   for cid in case["campaigns"]}
    benchmark = {cid for case in cases if case["split"] == "benchmark"
                 for cid in case["campaigns"]}
    if development & benchmark:
        raise ValueError("Development campaigns overlap benchmark campaigns")
    save(HERE / "cases.json", cases)
    print(len(cases), Counter(c["category"] for c in cases if c["split"] == "benchmark"))


if __name__ == "__main__":
    build()
