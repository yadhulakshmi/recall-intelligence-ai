# Development phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Architecture and environment | Approved |
| 1 | Foundation and Naive RAG | Retrieval verified, live generation partially verified |
| 2 | Advanced retrieval including BM25, hybrid retrieval, RRF, reranking, multi-query and metadata filtering | Retrieval implemented and tested, live generation pending |
| 3 | Multilingual, graph-enhanced, conversational and corrective RAG | Local retrieval verified, provider paths mocked |
| 4 | Evaluation and testing | Local benchmark complete, generation evaluation pending |
| 5 | Unified Streamlit application | Local retrieval verified, generation mocked |
| 6 | Documentation and GitHub publication | Prepared locally, publication pending approval |

Phase 0 had nine untracked files. The source audit now reads snapshot.json and checks the extracted text against the archive offline. The Phase 0 CPU smoke tests measured E5 shape (3, 384), unit norms, FAISS scores 0.87650996 and 0.7343708, and MiniLM scores 3.1155863 and -11.11869 for the brake and radio passages respectively.

Phase 1 passed 13 synthetic tests with mocked Groq calls. Real retrieval examples are in the [CLI guide](../01-naive-rag/README.md). Reserve evaluation questions and campaigns from tuning while keeping their supporting documents searchable.



## Phase 3

All 40 tests passed. Four new CLIs ran on the saved portfolio. No live provider requests were made. The portfolio covers reports from 2010–2019. Representative sampling across report years must be addressed before formal Phase 4 evaluation.


## Phase 4

The separate report-year-balanced sample covers 2010–2026. The 58-case benchmark excludes six development cases. All 47 tests passed. Filtered hybrid recovered all labeled records in the 36 common cases. Corrective retrieval rejected 31 answerable cases and all eight negatives. No live generation was performed. The historical Phase 1–3 results remain available.


## Phase 5

The [application](../application/README.md) uses the Phase 4 indexes and saved measurements. All 55 tests passed. The local server runs on loopback with retrieval-only defaults. Live generation remains disabled.

## Phase 5.1

The six-page application was upgraded and checked in Edge. The source audit revalidated 991 citation occurrences without changing historical benchmark data. All 62 tests passed. Live generation remains disabled pending separate approval.


## Phase 6

The [reproducibility guide](reproduction.md), [architecture diagrams](diagrams.md), [evaluation report](evaluation.md) and [publication checklist](publication.md) accompany the reviewed browser captures. The existing environment passed 62 tests, pip check and offline snapshot and model verification. A clean installation was deferred. The Phase 5.1 live checks succeeded in English and Hindi and fell back to English evidence in Malayalam. No additional provider requests or Git publication actions were made.
