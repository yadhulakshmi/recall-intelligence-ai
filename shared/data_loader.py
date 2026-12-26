import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets/raw"
OUT = ROOT / "artifacts"
SNAPSHOT = ROOT / "documentation/snapshot.json"
FIELDS = """RECORD_ID CAMPNO MAKETXT MODELTXT YEARTXT MFGCAMPNO COMPNAME MFGNAME BGMAN ENDMAN
RCLTYPECD POTAFF ODATE INFLUENCED_BY MFGTXT RCDATE DATEA RPNO FMVSS DESC_DEFECT
CONEQUENCE_DEFECT CORRECTIVE_ACTION NOTES RCL_CMPT_ID MFR_COMP_NAME MFR_COMP_DESC MFR_COMP_PTNO
DO_NOT_DRIVE PARK_OUTSIDE""".split()


class Record(BaseModel):
    record_id: str
    campaign: str
    manufacturer: str
    make: str
    model: str
    year: int | None
    component: str
    report_date: str | None
    units: int | None
    source: str
    sha256: str
    line: int
    fields: dict[str, str]


def schema(dictionary):
    pairs = re.findall(r"^(\d+)\s+([A-Z_]+)\s+\w+\(", dictionary, re.M)
    if pairs != [(str(i), field) for i, field in enumerate(FIELDS, 1)]:
        raise ValueError("Unexpected NHTSA dictionary")
    return FIELDS


def vehicles(lines):
    for number, line in enumerate(lines, 1):
        cells = line.rstrip("\r\n").split("\t")
        if len(cells) != 29 or not cells[0].isdigit():
            raise ValueError(f"Invalid source line {number}")
        if cells[10] == "V":
            yield number, dict(zip(FIELDS, cells))


def record(number, row, snapshot):
    date = row["RCDATE"].strip()
    year = row["YEARTXT"].strip()
    return Record(record_id=row["RECORD_ID"], campaign=row["CAMPNO"],
                  manufacturer=row["MFGTXT"], make=row["MAKETXT"], model=row["MODELTXT"],
                  year=int(year) if year and year != "9999" else None,
                  component=row["COMPNAME"], units=int(row["POTAFF"]) if row["POTAFF"].strip() else None,
                  report_date=datetime.strptime(date, "%Y%m%d").date().isoformat() if date else None,
                  source=snapshot["downloads"][0]["url"], sha256=snapshot["sha256"], line=number,
                  fields={k: row[k] for k in ("DESC_DEFECT", "CONEQUENCE_DEFECT", "CORRECTIVE_ACTION")})


def select(groups, limit):
    queues = deque(deque(sorted(groups[key])) for key in sorted(groups))
    result = []
    while queues and len(result) < limit:
        queue = queues.popleft()
        result.append(queue.popleft()[1])
        if queue:
            queues.append(queue)
    return result


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def prepare():
    snapshot = read(SNAPSHOT)
    schema((RAW / "RCL.txt").read_text())
    archive = RAW / "FLAT_RCL_POST_2010.zip"
    with archive.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != snapshot["sha256"]:
            raise ValueError("Snapshot checksum mismatch")
    groups = defaultdict(list)
    source = RAW / "FLAT_RCL_POST_2010.txt"
    with zipfile.ZipFile(archive) as bundle, source.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != hashlib.sha256(bundle.read(source.name)).hexdigest():
            raise ValueError("Extracted source differs from archive")
    with source.open(encoding="utf8") as stream:
        for _, row in vehicles(stream):
            key = (row["RCDATE"][:4], row["MFGTXT"], row["COMPNAME"].split(":")[0])
            rid = row["RECORD_ID"]
            groups[key].append((hashlib.sha256(f"2027:{rid}".encode()).digest(), rid))
    ids = select(groups, 5000)
    if len(set(ids)) != 5000:
        raise ValueError("Expected 5000 distinct records")
    wanted = set(ids)
    with source.open(encoding="utf8") as stream:
        records = {row["RECORD_ID"]: record(n, row, snapshot) for n, row in vehicles(stream)
                   if row["RECORD_ID"] in wanted}
    ordered = [records[rid] for rid in ids]
    save(OUT / "records.json", [r.model_dump() for r in ordered])
    stats = {}
    for size in (500, 5000):
        subset = ordered[:size]
        stats[size] = {key: len({getattr(r, key) for r in subset})
                       for key in ("campaign", "manufacturer", "make", "component")}
        for key in ("year", "report_date"):
            stats[size][key] = dict(sorted(Counter(str(getattr(r, key))[:4] for r in subset).items()))
    save(OUT / "manifest.json", dict(snapshot=snapshot, seed=2027, ids=ids, stats=stats))
    print(stats)
