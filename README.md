# Recall Intelligence AI

Advanced RAG-powered automotive recall intelligence platform featuring hybrid search, reranking, multilingual retrieval, knowledge graphs, conversational RAG, corrective retrieval and comparative evaluation.

Planned public repository ? [yadhulakshmi/recall-intelligence-ai](https://github.com/yadhulakshmi/recall-intelligence-ai) ? `main`

Topics ? rag, retrieval-augmented-generation, generative-ai, llm, hybrid-search, faiss, bm25, sentence-transformers, multilingual-rag, knowledge-graph, conversational-ai, corrective-rag, rag-evaluation, streamlit, python, ai-engineering, nhtsa


**Search US automotive recall evidence by vehicle, campaign, defect or remedy.** This CPU-first retrieval-augmented generation project connects NHTSA records to a Streamlit research interface, independent retrieval CLIs and a reproducible evaluation suite.

[Reproduce the project](documentation/reproduction.md) · [Architecture diagrams](documentation/diagrams.md) · [Evaluation](documentation/evaluation.md) · [Application guide](application/README.md) · [Source audit](documentation/dataset.md)

![Recall Intelligence AI overview showing the year-balanced portfolio and component coverage](documentation/assets/overview.png)

## Why this project exists

A recall campaign can cover many makes, models and model years. A component name in a repair query may differ from the wording in the original report. A useful search system must find relevant passages while preserving the exact vehicle association and the wording of the defect, risk and remedy.

This project lets an analyst compare retrieval methods, investigate a campaign, inspect related vehicle records and follow evidence back to the original source line. It is an informational research prototype. For VIN-specific eligibility, use the [official NHTSA recall lookup](https://www.nhtsa.gov/recalls) and seek professional automotive safety advice.

## Application

The default application searches a **5,000-record, year-balanced sample** of US vehicle recalls. A 500-record development subset is also available. The sidebar switches samples and clears session results. The standard launch uses local retrieval and makes no Groq requests.

| View | What to try | Screenshot |
|---|---|---|
| Overview | Inspect coverage, components and retrieval performance | [Overview](documentation/assets/overview.png) |
| Recall Assistant | Ask about the remedy for campaign 24V778000 and inspect citation [1] | [Assistant](documentation/assets/assistant.png) |
| Architecture Lab | Compare up to four methods on the same question | [Lab](documentation/assets/lab.png) |
| Knowledge Graph | Explore campaign, vehicle and component relationships | [Graph](documentation/assets/graph.png) |
| Evaluation Dashboard | Compare record and campaign metrics, latency and failures | [Evaluation](documentation/assets/evaluation.png) |
| Dataset Explorer | Search and filter records, then inspect original fields | [Dataset](documentation/assets/dataset.png) |

These six captures show the local retrieval-only application in Edge. See the [live test results](documentation/evaluation.md#live-multilingual-verification) separately.

## System architecture

```mermaid
flowchart LR
  A["NHTSA source"] --> B["Verified vehicle records"]
  B --> C["Documents and chunks"]
  C --> D["E5 + FAISS"]
  C --> E["BM25"]
  B --> F["NetworkX associations"]
  D --> G["Retrieval and ranking"]
  E --> G
  F --> G
  G --> H["Cited evidence"]
  H --> I["Optional grounded generation"]
  H --> J["Streamlit and CLI"]
  I --> J
  G --> K["Offline evaluation"]
  K --> J
```

The [nine workflow diagrams](documentation/diagrams.md) cover ingestion, indexing, retrieval, graph traversal, session context, correction, multilingual generation and evaluation.

### Data and indexing

The [NHTSA Office of Defects Investigation](https://www.nhtsa.gov/nhtsa-datasets-and-apis) publishes the [recall archive](https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip), [dictionary](https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt) and [import instructions](https://static.nhtsa.gov/odi/ffdd/rcl/Import_Instructions_Recalls.pdf). The [audited snapshot](documentation/snapshot.json) contained 250,320 rows across 29 tab-delimited fields. Of those, 223,417 were vehicle records.

The loader preserves record and campaign IDs, source line, snapshot hash, manufacturer, make, model, year, component, report date and original narrative fields. Year 9999 means unknown or inapplicable. Multiple vehicle associations under one campaign remain searchable.

The historical CLI sample covers reports from 2010–2019. The application and Phase 4 benchmark use a separate seed-2027 sample spanning 2010–2026, with 294–295 records per year. Its 5,000 records represent 4,752 campaigns, 603 manufacturers and 480 components. These balanced counts do not measure national recall prevalence.

Short documents remain intact. Long records split at field boundaries and use token windows with 24-token overlap when needed. The 512-token budget includes metadata and the E5 passage prefix. Stable chunk IDs retain original character spans. The portfolio contains 5,060 chunks.

Multilingual E5 Small embeds `query: ` and `passage: ` inputs as normalized 384-dimensional float32 vectors. FAISS IndexFlatIP then ranks by cosine similarity. The index and JSON metadata are checked on load. BM25 indexes the same chunks in memory.

## Retrieval methods

| Method | Implementation |
|---|---|
| [Naive dense](01-naive-rag/README.md) | Nearest normalized E5 vectors |
| [BM25 and hybrid](02-hybrid-rag/README.md) | Keyword search and reciprocal rank fusion with a default constant of 60 |
| [Reranking](03-reranking-rag/README.md) | English MiniLM cross-encoder scores a hybrid candidate pool |
| [Metadata filtering](metadata-filtered-rag/README.md) | Exact campaign and vehicle constraints before top-K selection |
| [Multi-query](04-multi-query-rag/README.md) | Original question plus bounded variants, with shared constraints |
| [Multilingual](05-multilingual-rag/README.md) | English, Malayalam and Hindi questions retrieve English passages |
| [Graph-enhanced](06-graph-enhanced-rag/README.md) | Bounded NetworkX paths link source records through shared entities |
| [Conversational](07-conversational-rag/README.md) | Session-local follow-ups retain explicit vehicle and campaign context |
| [Corrective](08-corrective-rag/README.md) | Experimental evidence checks and bounded retries |

A hybrid search fuses ranks rather than adding raw BM25 and cosine scores. The graph is a lightweight record-association network. Each method returns candidates with source identifiers. Optional generation uses a bounded evidence context, structured JSON and Pydantic citation checks.

## Evaluation highlights

The [evaluation report](documentation/evaluation.md) contains the full metrics, failure analysis and live multilingual limitations. The [benchmark cases](09-rag-evaluation/cases.json) include six development and 58 evaluation questions. Labels are programmatically derived or provisional.

| Shared method | Record recall@5 | MRR@5 | Median latency |
|---|---:|---:|---:|
| Dense | 38.9% | .389 | 57 ms |
| BM25 | 83.3% | .736 | 32 ms |
| Hybrid RRF | 86.1% | .664 | 79 ms |
| Reranking | 80.6% | .599 | 1,088 ms |
| **Metadata-filtered hybrid** | **100%** | **.979** | **76 ms** |
| Multi-query | 100% | .979 | 244 ms |
| Corrective | 13.9% | .139 | 133 ms |

The 36 shared questions include five cases with extra metadata for filtered and multi-query retrieval. Filtered hybrid recovered all labeled records with less latency than multi-query, making it the default. Corrective retrieval rejected 86.1% of answerable cases. These measurements concern retrieval. They do not measure answer quality.

The historical source validator compared tuples with JSON lists. A separate read-only audit verified **991 of 991 citation occurrences** without regenerating the benchmark. Citation validity does not prove factual faithfulness.

In a three-request live test for campaign 24V778000, English and Hindi produced cited answers. Malayalam generation failed and fell back to English evidence. The Hindi answer overstated certainty and described the remedy less specifically than the source.

## Technology stack

| Layer | Components |
|---|---|
| Runtime | Python 3.12.4, CPU PyTorch, NumPy, pandas |
| Models | Sentence Transformers, Transformers, multilingual E5 Small, MS MARCO MiniLM L6 v2 |
| Retrieval | FAISS CPU, rank-bm25, NetworkX |
| Data and generation | Pydantic, Python standard library, python-dotenv, Groq SDK |
| UI and charts | Streamlit, Altair, Graphviz rendering, local SVG charts |
| Verification | pytest, Streamlit AppTest, source checks, JSON and CSV evaluation |

See [dependency pins](requirements.txt), [development dependencies](requirements-dev.txt) and [third-party attribution](documentation/reproduction.md#3-acquire-the-models). No repository license has been assigned.

## Run locally

Use Windows PowerShell from the repository root. Follow the [reproduction guide](documentation/reproduction.md) for snapshot mismatches, offline verification, model caching and optional Groq configuration. The public archive can change. Exact reproduction requires the pinned bytes. A fresh installation needs package and model downloads and two index builds.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-dev.txt
& $py -X utf8 scripts/verify_data.py --pinned
& $py -X utf8 scripts/smoke.py
& $py -X utf8 01-naive-rag/run.py prepare
& $py -X utf8 01-naive-rag/run.py build --size 500
& $py -X utf8 01-naive-rag/run.py build --size 5000
& $py -X utf8 scripts/plan_phase4.py
& $py -X utf8 scripts/build_phase4.py
& $py -X utf8 09-rag-evaluation/benchmark.py
& $py -X utf8 09-rag-evaluation/render.py
```

For an existing installation, skip the build and benchmark steps. Use the following commands to query the historical CLI corpus, run tests and launch the Phase 4 app.

```powershell
& $py -X utf8 metadata-filtered-rag/run.py "What is the corrective action for NHTSA campaign 10V271000?"
& $py -m pytest -q --basetemp artifacts/pytest-local
& $py -m pip check
& $py -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501). The existing environment passed 62 tests with one FAISS/NumPy deprecation warning. A clean installation was not tested. Keep optional credentials in the ignored local `.env` using [.env.example](.env.example).

## Repository layout

```text
01-naive-rag/ … 08-corrective-rag/   Independently runnable retrieval CLIs
metadata-filtered-rag/                Exact metadata retrieval CLI
09-rag-evaluation/                    Cases, benchmark and reporting code
application/                          Streamlit pages, services and source audit
shared/                               Loading, retrieval, graph and provider modules
scripts/                              Snapshot, model and index preparation
tests/                                Unit, integration and UI checks
documentation/                        Architecture, source audit, results and assets
.streamlit/                           Local application configuration
```

Raw data, cached models, indexes, browser profiles, credentials and generated benchmark files stay local.

## Limitations and next work

The sample omits many campaigns. The small evaluation set needs independent relevance review and broader multilingual coverage. Corrective assessment needs better handling of valid differences between source statements. Future work should measure answer faithfulness separately, preserve uncertainty and investigate the Malayalam provider failure. See the [development record](documentation/development-status.md).
