# Naive RAG

Naive retrieval-augmented generation finds the closest passages to a question and supplies them as evidence for an optional model answer. Retrieval runs locally without a key.

## Run from the repository root

```powershell
.venv\Scripts\python.exe -X utf8 01-naive-rag/run.py prepare
.venv\Scripts\python.exe -X utf8 01-naive-rag/run.py build --size 500
.venv\Scripts\python.exe -X utf8 01-naive-rag/run.py build --size 5000
.venv\Scripts\python.exe -X utf8 01-naive-rag/run.py ask --top-k 1 'What was recalled on the 2007 All In One Mobility Town & Country?'
.venv\Scripts\python.exe -X utf8 01-naive-rag/run.py ask --size 5000 --top-k 3 'Which recalls mention VMI/Ricon 6-way power seat bases?'
.venv\Scripts\python.exe -m pytest -q --basetemp artifacts/pytest-phase1
```

Run preparation and builds once per corpus. The portfolio build reuses the development vectors. The default size is 500. A missing or stale index requires rebuilding. Keep the working directory at the repository root.

## How it works

- `shared/data_loader.py` validates the 29-column dictionary and archive, filters vehicle rows and saves ordered IDs and year distributions in `artifacts/manifest.json`. It cycles through sorted report year, manufacturer and component groups. SHA-256 of `2027:RECORD_ID` orders each group. The 500 rows are the first part of the 5,000. This favors earlier reports.
- `shared/documents.py` keeps original fields and source lines alongside normalized vehicle and recall text. Short documents stay whole. Long ones split by field and then token windows with 24 tokens of overlap. The 512-token limit includes metadata and the passage prefix. Spans use original character offsets with an exclusive end.
- `shared/embeddings.py` uses cached multilingual E5 Small on CPU with batches of 16. It prefixes passages with `passage: ` and questions with `query: `, checks length and normalizes 384-dimensional float32 vectors.
- `shared/vector_store.py` persists FAISS IndexFlatIP and JSON metadata. Unit vectors make inner product equal cosine similarity. Loading checks snapshot, IDs, model, chunk settings, vector checksum, shape and record mapping.
- `run.py` prints candidate evidence, scores, elapsed time and source references. `shared/llm_provider.py` builds JSON context with stable chunk labels and a default 2,048-token E5 budget. Provider token counts can differ. Retrieved text is untrusted. Structured answers must cite supplied labels or abstain. Citation validation cannot establish factual support.

## Verified development examples

| Question | Top campaign / record | FAISS ms | Query and search ms |
|---|---|---:|---:|
| What was recalled on the 2007 All In One Mobility Town & Country? | 10V271000 / 86294 | 11.351 | 88.240 |
| Which recalls mention VMI/Ricon 6-way power seat bases? | 10V271000 / 86294 | 0.345 | 55.418 |
| Which recall describes a defective weld between the pivoting plate and pin? | 10V271000 / 86303 | 0.106 | 42.600 |
| What is the capital of France? | 10V065000 / 85552 | 0.107 | 63.124 |

Record 86294, source line 4579, describes a possible defective weld between the pivoting plate and pin. Record 86303 covers a 2008 Honda Element under the same campaign. The unrelated question returned a Mitsubishi fuel filler pipe remedy. Nearest matches can be irrelevant. These examples are smoke tests.

## Optional generation

Copy .env.example to .env and configure a project-only Groq key and model. Check [models](https://console.groq.com/docs/models), [limits](https://console.groq.com/docs/rate-limits) and your account before confirming free eligibility. A listed model alone is insufficient. With no key, `--generate` falls back to retrieval. Only after verifying free usage and approving generation use

```powershell
.venv\Scripts\python.exe -X utf8 01-naive-rag/run.py ask --generate --confirm-free 'What is the remedy for campaign 10V271000?'
```

Live verification is partial. See the Phase 1 results in the CLI guide. Verify recalls with [NHTSA](https://www.nhtsa.gov/recalls). This research tool cannot establish VIN eligibility or replace professional safety advice.

## Corpus measurements

| Size | Campaigns | Manufacturers | Makes | Components | Chunks | Tokens min / mean / max | CPU embedding seconds | FAISS bytes |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| 500 | 480 | 197 | 209 | 150 | 534 | 66 / 317.91 / 507 | 91.39 | 820269 |
| 5000 | 4580 | 607 | 663 | 319 | 5105 | 66 / 266.44 / 512 | 768.94 for 4571 new chunks | 7841325 |

Report years span 2010–2011 and 2010–2019 respectively. The manifest contains exact year counts. Both indexes passed vector equality checks after reload.

## Live Groq verification

Five requests used the 5,000-record index, top K 3 and the owner-confirmed Free Plan for openai/gpt-oss-20b. Requests were spaced at least 61 seconds apart. Four returned JSON. One failed with BadRequestError and was not retried. The times below measure the provider call, excluding waiting and retrieval.

| Question | Result | Seconds | Input | Output | Total |
|---|---|---:|---:|---:|---:|
| 2007 Town & Country | Supported, but overstated certainty | 0.648 | 1180 | 338 | 1518 |
| VMI/Ricon seat bases | BadRequestError | unavailable | unavailable | unavailable | unavailable |
| Weld risk | Abstained | 0.719 | 1159 | 139 | 1298 |
| 10V271000 remedy | Abstained | 0.451 | 1162 | 126 | 1288 |
| Capital of France | Abstained | 0.665 | 1003 | 98 | 1101 |

The first response cited NHTSA-169384436f94fc070bd0de93ee43809f4637993a3926b9e91088b1e6e7212326, record 86294, line 4579. The source describes a possible defective weld, while the model stated a defective weld. The second question retrieved 10V271000 and 10V338000. The third and fourth missed the relevant campaign in the top three results. The unrelated question correctly produced no factual answer.

All three abstentions returned empty answer strings and meaningful limitations. The original validator replaced them with a generic error. The revised prompt requests a nonempty answer and preserves the explanation for a valid abstention with an empty answer. This correction was tested locally without further completion requests. The live verification remains partial.
