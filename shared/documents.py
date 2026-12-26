import hashlib

from pydantic import BaseModel

from shared.data_loader import Record

LIMIT = 512
OVERLAP = 24


class Document(BaseModel):
    id: str
    record: Record
    text: str


class Chunk(BaseModel):
    id: str
    parent: str
    record: Record
    text: str
    spans: dict[str, tuple[int, int]]
    tokens: int


def identify(text):
    return hashlib.sha256(text.encode()).hexdigest()


def document(record):
    header = f"{record.manufacturer} {record.make} {record.model} {record.year or 'unknown'} | {record.component} | {record.campaign}"
    body = "\n".join(f"{key}: {' '.join(value.split())}" for key, value in record.fields.items())
    return Document(id=identify(f"{record.sha256}:{record.record_id}"), record=record, text=header + "\n" + body)


def chunks(doc, tokenizer, limit=LIMIT, overlap=OVERLAP):
    def length(text):
        return len(tokenizer.encode("passage: " + text))

    def item(text, spans):
        return Chunk(id=identify(f"{doc.id}:{spans}:{text}"), parent=doc.id,
                     record=doc.record, text=text, spans=spans, tokens=length(text))

    fields = doc.record.fields
    if length(doc.text) <= limit:
        yield item(doc.text, {key: (0, len(value)) for key, value in fields.items()})
        return
    header = doc.text.splitlines()[0]
    for key, value in fields.items():
        prefix = header + "\n" + key + ": "
        budget = limit - length(prefix) - 2
        if budget <= overlap:
            raise ValueError("Insufficient room for field text")
        offsets = tokenizer(value, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        start = 0
        while start < len(offsets):
            end = min(start + budget, len(offsets))
            left = offsets[start][0] if start else 0
            right = offsets[end][0] if end < len(offsets) else len(value)
            text = prefix + " ".join(value[left:right].split())
            if length(text) > limit:
                raise ValueError("Chunk exceeds token budget")
            yield item(text, {key: (left, right)})
            if end == len(offsets):
                break
            start = end - overlap
