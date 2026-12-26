"""Bounded evidence assessment using explicit source fields and lexical checks."""
from time import perf_counter

from pydantic import BaseModel, Field

from shared.data_loader import Record
from shared.retrieval import Filters, normalized, tokens


class CorrectionOptions(BaseModel):
    attempts: int = Field(2, ge=0, le=3)


def assess(question, evidence, filters):
    words = set(tokens(question))
    remedy = bool(words & {"repair", "remedy", "fix", "corrective", "action"})
    risk = bool(words & {"risk", "hazard", "consequence", "injury", "danger"})
    field = ("CORRECTIVE_ACTION" if remedy else
             "CONEQUENCE_DEFECT" if risk else "DESC_DEFECT")
    anchors = words - {"recall", "recalls", "nhtsa", "campaign", "safety", "risk",
                       "defect", "defective", "action", "corrective", "remedy",
                       "repair", "fix", "associated", "between", "does", "do",
                       "for", "about", "happens", "happen", "hazard", "danger",
                       "consequence", "injury", "vehicle", "and", "with", "are"}
    if filters.campaign:
        anchors.discard(filters.campaign.lower())
    scoped = bool(filters.model_dump(exclude_defaults=True))
    accepted = []
    reasons = []
    for evidence_item in evidence:
        chunk = evidence_item["chunk"]
        record = chunk["record"]
        if not filters.matches(Record.model_validate(record)):
            reasons.append("metadata mismatch")
            continue
        if field not in chunk["spans"] or not record["fields"].get(field, "").strip():
            reasons.append("missing " + field)
            continue
        overlap = anchors & set(tokens(chunk["text"]))
        if anchors and (len(overlap) < min(2, len(anchors)) or
                        len(overlap) * 2 < len(anchors)):
            reasons.append("weak topic overlap")
            continue
        if not anchors and not scoped:
            reasons.append("no specific topic")
            continue
        accepted.append(evidence_item)
    if not evidence:
        reasons.append("no candidates")
    if (remedy or risk) and len({e["chunk"]["record"]["campaign"] for e in accepted}) > 1:
        reasons.append("ambiguous campaigns")
        accepted = []
    if len({normalized(e["chunk"]["record"]["fields"][field]) for e in accepted}) > 1:
        reasons.append("different source statements require review")
        accepted = []
    return dict(field=field, anchors=sorted(anchors), reasons=sorted(set(reasons)),
                accepted=[e["citation"] for e in accepted])


def correct(engine, question, options, filters=None, limits=None):
    start = perf_counter()
    filters = (filters or Filters()).resolve(question)
    limits = limits or CorrectionOptions()
    attempts = []
    final = []
    for mode in ("dense", "filtered", "bm25", "multi")[:limits.attempts + 1]:
        result = engine.retrieve(question, mode, options, None if mode == "dense" else filters)
        assessment = assess(question, result["evidence"], filters)
        attempts.append(dict(strategy=mode, retrieval=result, assessment=assessment))
        if assessment["accepted"]:
            final = [e for e in result["evidence"] if e["citation"] in assessment["accepted"]]
            break
    return dict(architecture="corrective", question=question, attempts=attempts,
                status="evidence_accepted" if final else "insufficient_evidence",
                evidence=final, retrieval_ms=(perf_counter() - start) * 1000)
