# Reproduce the local application

The verified environment was Windows x64, Python 3.12.4, an AMD Ryzen 5 7520U and about 7.24 GiB of RAM. The code uses project-relative paths. Run the following PowerShell commands from the clone root. A clean dependency installation was deferred. The existing environment passed the checks below.

## 1. Install CPU dependencies

```powershell
py -3.12 -VV
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt
& $py -m pip check
```

Check that the launcher selected Python 3.12.4. The requirements include the PyTorch CPU wheel index and pin `torch==2.6.0+cpu`. The development file adds pytest. Installation requires network access to package registries. The tested environment has NumPy 2.2.6 and FAISS CPU 1.11.0. FAISS emits a deprecation warning for its use of `numpy.core._multiarray_umath`. The warning did not prevent retrieval or testing.

## 2. Verify the source snapshot

The [NHTSA ODI data page](https://www.nhtsa.gov/nhtsa-datasets-and-apis) provides the [post-2010 ZIP](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip), [dictionary](https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt) and [import instructions](https://static.nhtsa.gov/odi/ffdd/rcl/Import_Instructions_Recalls.pdf). The [government catalog](https://catalog.data.gov/dataset/nhtsas-office-of-defects-investigation-odi-recalls-recalls-flat-file) lists public access. No separate dataset license was identified in that entry.

The URL can serve newer data. The December 26, 2026 snapshot is identified by SHA-256 in [snapshot.json](snapshot.json). A successful HTTP response or matching file name cannot establish byte equality. The pinned option checks the download before replacing the local archive, validates the dictionary and ZIP, and retains historical documentation. It stops on a mismatch. The archive and dictionary are excluded from Git.

```powershell
& $py -X utf8 scripts/verify_data.py --pinned
```

If the public archive has changed, exact reproduction requires the original ZIP. Place it and the dictionary under `datasets/raw/` with their official filenames. The offline check also requires the extracted `FLAT_RCL_POST_2010.txt`. With all three files available, run the offline check.

```powershell
& $py -X utf8 scripts/verify_data.py --offline
```

The offline path verifies existing extracted bytes. If the text is missing, use the following local extraction step first. It checks the pinned hash, single expected member and CRC before writing a fixed path.

```powershell
& $py -X utf8 -c "from pathlib import Path; import hashlib,json,zipfile; p=Path('datasets/raw'); z=p/'FLAT_RCL_POST_2010.zip'; assert hashlib.sha256(z.read_bytes()).hexdigest()==json.loads(Path('documentation/snapshot.json').read_text(encoding='utf-8-sig'))['sha256']; b=zipfile.ZipFile(z); name='FLAT_RCL_POST_2010.txt'; assert b.namelist()==[name] and b.testzip() is None; (p/name).write_bytes(b.read(name))"
& $py -X utf8 scripts/verify_data.py --offline
```

A different source snapshot requires a separate evaluation and new record labels. Do not mix new data with these claims. Running the downloader without a flag refreshes the tracked metadata and dataset audit.

## 3. Acquire the models

```powershell
& $py -X utf8 scripts/smoke.py
```

This first run downloads the two pinned model revisions into `.cache/huggingface` and checks the embedding dimensions, normalization, FAISS ordering and reranker scores. Allow space for the weights and cache copies. Subsequent retrieval uses local files only. To verify a populated cache without downloads, set `$env:HF_HUB_OFFLINE = "1"` for the current PowerShell process before the smoke test.

- [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) · MIT · `614241f622f53c4eeff9890bdc4f31cfecc418b3`
- [MS MARCO MiniLM L6 v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) · Apache 2.0 · `233902d25c440f23af6f7d6e94d2946bac0bee0a`

Third-party licenses apply to their respective assets. The repository has no assigned license.

## 4. Build the indexes in order

The historical index is a prerequisite for the year-balanced build. The latter reuses 942 matching vectors and refuses to overwrite existing Phase 4 indexes. Use a fresh clone for a new run. Do not repeat these build commands in an existing installation.

```powershell
& $py -X utf8 01-naive-rag/run.py prepare
& $py -X utf8 01-naive-rag/run.py build --size 500
& $py -X utf8 01-naive-rag/run.py build --size 5000
& $py -X utf8 scripts/plan_phase4.py
& $py -X utf8 scripts/build_phase4.py
```

The historical portfolio has 5,105 chunks. The application portfolio has 5,060. The first 500 records form each corpus's development prefix. The historical CLI and Phase 4 application use different selections. On the reference laptop the historical embedding passes took about 14 minutes combined and the Phase 4 pass took 754 seconds. These timings exclude startup and downloads.

## 5. Produce local evaluation artifacts

```powershell
& $py -X utf8 09-rag-evaluation/benchmark.py
& $py -X utf8 09-rag-evaluation/render.py
& $py -m pytest -q --basetemp artifacts/pytest-local
& $py -m pip check
```

The application expects `artifacts/phase4/benchmark.json`. The benchmark uses the checked-in cases and verifies their source references. The case builder is optional and rewrites the case file. A new run writes local JSON, CSV, Markdown and SVG outputs. The published [summary](benchmark-summary.json) remains a record of the original run. Latency is hardware dependent. The historical source counter is affected by the [tuple/list issue](evaluation.md#citation-audit). The app independently verifies the saved occurrences.

## 6. Launch

```powershell
& $py -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Open [the local app](http://127.0.0.1:8501). The default is retrieval-only. No account is needed. See the [application guide](../application/README.md) for controls.

## Optional Groq configuration

Copy `.env.example` to `.env` and enter a project-specific key locally. Keep the file private. The application supports the configured `openai/gpt-oss-20b` model. The embedding and reranker entries document the fixed local model names. Confirm [account limits](https://console.groq.com/docs/rate-limits) and authorization before enabling generation. A model-list response does not establish free eligibility.

Only an explicitly authorized launch with the script argument `-- --enable-approved-groq` exposes the generation option. The user must also select generation and submit a question. The standard launch makes no provider calls. The [live verification notes](evaluation.md#live-multilingual-verification) describe the limitations.
