# Recall Intelligence AI application

Run from the repository root with the existing Python 3.12 virtual environment.

```powershell
.venv\Scripts\python.exe -m streamlit run application/app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true
```

Open http://127.0.0.1:8501. The server binds to loopback. The project configuration disables usage telemetry. The default sample is the verified Phase 4 portfolio. Switch to the 500-record development sample in the sidebar. Switching samples clears saved searches and conversation state.

## Views

- Overview reads the saved benchmark and indexed records for coverage, component counts, citation checks and retrieval performance.
- Recall Assistant uses filtered hybrid retrieval by default. Try “What is the remedy for campaign 24V778000?” Open an evidence card for source text, recall fields, record ID, line and citation. English conversational mode keeps five turns per session. Malayalam and Hindi search English evidence.
- Architecture Lab compares up to four methods at a time. Use the same question and filters. Scores have different scales across methods. Corrective retrieval has a high measured false rejection rate.
- Knowledge Graph displays a bounded set of source-backed relationships. Search a campaign or select a manufacturer, make, vehicle model, component or model year.
- Evaluation Dashboard reads the existing benchmark. It separates the shared comparison from specialized question sets and exposes source checks, failures and breakdowns.
- Dataset Explorer searches the indexed sample in pages of ten records. Counts reflect year-balanced sampling rather than national prevalence.

## Local resources and generation

The app reads artifacts/phase4 and the project-local model cache. It does not build an index or rerun evaluation. Process-local caching shares the verified indexes, BM25 resources and models across reruns. The graph and reranker load on demand. Session history stays in Streamlit session state.

The standard launch is retrieval-only. An injected provider can supply a grounded answer through the existing context and citation validator. The local launch does not instantiate a Groq client, read an API key or request a model list. Future live generation requires separate authorization. Phase 1 generation remains partially verified.

Use the official NHTSA lookup for VIN eligibility. These records support research and do not substitute for professional safety advice.

## Checks

```powershell
.venv\Scripts\python.exe -m pytest -q --basetemp artifacts/pytest-phase5 --tb=short
.venv\Scripts\python.exe -m pip check
```

Streamlit AppTest exercises all six pages, including a real search, a comparison, a graph lookup, conversation reset and Hindi retrieval. The local tests use mocked generation only.

## Phase 5.1

The local application uses the original Phase 4 indexes. Its provenance display independently checks each saved citation occurrence against the indexed chunk, raw record and source spans. The historical benchmark's zero source count came from comparing tuple spans with JSON lists. The read-only recheck found 991 verified occurrences. It does not regenerate evaluation results.

Retrieval-only mode is the default. The application can accept an explicitly enabled provider and requires the user to select generation and submit a question. The local launch does not call Groq. The optional provider path is tested with mocks in English, Malayalam and Hindi. Source excerpts remain in English. No automatic provider request occurs on load, rerun or navigation.

The assistant keeps five recent turns. The first matching passage is displayed with the requested field first. The original excerpt, citation, raw source line and retrieval details remain expandable. The lab compares up to four methods at once. The graph previews a campaign with up to six linked records. The dataset table uses ten records per page.

Verified with 62 passing tests and local Edge desktop navigation. The overview was also checked at 390 × 844. Live generation still requires separate approval.
