import json
import hashlib
import re
import sys
import shutil
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from urllib.request import urlopen

root = Path(__file__).resolve().parents[1]
raw = root / "datasets/raw"
raw.mkdir(parents=True, exist_ok=True)
base = "https://static.nhtsa.gov/odi/ffdd/rcl/"
report = ["# NHTSA ODI post-2010 recall snapshot", "",
          "Public download from [NHTSA](https://www.nhtsa.gov/nhtsa-datasets-and-apis). No license inferred.",
          ""]

metadata = root / 'documentation/snapshot.json'
downloads = []
pinned = "--pinned" in sys.argv
offline = "--offline" in sys.argv
if pinned and offline:
    raise SystemExit("Choose either --offline or --pinned.")
if pinned or offline:
    snapshot = json.loads(metadata.read_text(encoding="utf-8-sig"))

def download(name):
    target = raw / name
    partial = target.with_suffix(".part")
    with urlopen(base + name, timeout=60) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output)
        downloads.append(dict(url=base + name, resolved=response.url, utc=datetime.now(timezone.utc).isoformat()))
    if pinned and name.endswith(".zip"):
        with partial.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != snapshot["sha256"]:
            raise SystemExit("Pinned snapshot mismatch. Existing files are unchanged. "
                             "The new download remains in the .part file.")
    partial.replace(target)
    return target

if offline:
    archive = raw / "FLAT_RCL_POST_2010.zip"
    dictionary = raw / "RCL.txt"
    downloads = snapshot['downloads']
else:
    archive = download("FLAT_RCL_POST_2010.zip")
    dictionary = download("RCL.txt")
for entry in downloads:
    report.append('- {url} → {resolved} ({utc})'.format(**entry))
fields = re.findall(r"^(\d+)\s+([A-Z_]+)\s+\w+\(", dictionary.read_text(), re.M)
if [int(n) for n, _ in fields] != list(range(1, 30)):
    raise ValueError("Dictionary changed")
names = [name for _, name in fields]
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
if (pinned or offline) and digest != snapshot['sha256']:
    raise ValueError('Snapshot checksum mismatch')
report.extend([f"- {archive.stat().st_size} bytes, SHA-256 `{digest}`",
               "- Dictionary order: " + ", ".join(names)])
with zipfile.ZipFile(archive) as bundle:
    members = bundle.infolist()
    if len(members) != 1:
        raise ValueError("Unexpected archive layout")
    member = members[0]
    path = PureWindowsPath(member.filename)
    if path.name != member.filename or path.is_reserved() or path.suffix.lower() != ".txt" or path.drive or member.file_size > 500_000_000:
        raise ValueError("Unsafe archive member")
    if bundle.testzip():
        raise ValueError("CRC failure")
    file = raw / path.name
    if offline:
        if file.read_bytes() != bundle.read(member):
            raise ValueError('Extracted snapshot mismatch')
    else:
        with bundle.open(member) as source, tempfile.NamedTemporaryFile(dir=raw, delete=False) as temp:
            shutil.copyfileobj(source, temp)
        Path(temp.name).replace(file)
report.append(f"- CRC verified, extracted {file.name}")
data = file.read_bytes()
encoding = "utf-8"
try:
    text = data.decode(encoding)
except UnicodeDecodeError:
    encoding = "cp1252"
    text = data.decode(encoding)
del data
rows = text.split("\n")
del text
counts = Counter()
missing = Counter()
values = {key: Counter() for key in ("CAMPNO","MFGNAME","MFGTXT","MAKETXT","MODELTXT","YEARTXT","COMPNAME","RCDATE")}
seen = set()
ids = set()
examples = []
for number, line in enumerate(rows, 1):
    line = line.rstrip("\r")
    if not line:
        continue
    cells = line.split("\t")
    if len(cells) != len(names) or not cells[0].isdigit():
        raise ValueError(f"Line {number}: {len(cells)} fields, expected 29")
    record = dict(zip(names, map(str.strip, cells)))
    kind = record["RCLTYPECD"]
    counts[kind] += 1
    ids.add(cells[0])
    seen.add(hashlib.sha256(line.encode()).digest())
    missing.update(key for key, value in record.items() if not value)
    for key in values:
        if record[key]:
            values[key][record[key]] += 1
    if kind == "V" and len(examples) < 3 and record["CAMPNO"] not in examples:
        examples.append(record["CAMPNO"])
        report.append("- " + " | ".join(record[k] for k in ("RECORD_ID","CAMPNO","MAKETXT","MODELTXT","YEARTXT","COMPNAME")))
total = counts.total()
report.extend([f"- {total} rows × 29 fields, headerless TSV, strict {encoding} decoding (inferred)",
               f"- Product types {dict(counts)}",
               f"- Exact duplicates {total-len(seen)}, repeated IDs {total-len(ids)}",
               "- Blank counts " + str({k: missing[k] for k in names})])
for key, items in values.items():
    report.append(f"- {key} distinct {len(items)}, most frequent {items.most_common(5)}")
    if key in ("RCDATE","YEARTXT"):
        valid = sorted(v for v in items if v.isdigit() and v != "9999")
        report.append(f"- {key} range {valid[0]}–{valid[-1]}")
report.append("- YEARTXT 9999 means unknown or inapplicable.")
if not pinned and not offline:
    (root / "documentation/dataset.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    metadata.write_text(json.dumps(dict(sha256=digest, downloads=downloads), indent=2), encoding='utf8')
print(f"Verified {total} records. SHA-256 {digest}")
