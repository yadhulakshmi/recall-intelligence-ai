# Architecture notes

NHTSA → ingest and normalize → construct documents and split at tokenizer boundaries → preserve metadata → multilingual embeddings → normalized FAISS inner product and BM25 indexes → optional NetworkX graph → selected retrieval → context → LLM → validated structured output → evidence citations → Streamlit and evaluation.

Each numbered architecture will have a root-invokable entry point using shared data, retrieval and provider interfaces. A campaign (CAMPNO) groups many source records. Each vehicle row preserves a specific association. A chunk is a bounded excerpt of a row's defect, consequence or remedy. Cite snapshot SHA-256, RECORD_ID, CAMPNO, field and token span. Preserve original text, source URL, line, manufacturer, make, model, year and component.

## Historical sampling plan

Filter RCLTYPECD to V. Keep unknown years explicit. Group by report year, manufacturer and top-level component. Within each group sort by SHA-256 of seed 2027 and RECORD_ID. Cycle through groups in sorted order, skipping exhausted groups. Take 500 rows for development and extend to 5,000 for the portfolio. Save the ordered IDs and snapshot hash. Keep distinct records sharing a campaign. Reserve evaluation questions and campaigns from tuning while keeping supporting documents in the evaluated index.

## Retrieval

1. Naive uses nearest normalized multilingual E5 vectors. Prefix queries with `query: ` and documents with `passage: ` even across languages. The [MIT model](https://huggingface.co/intfloat/multilingual-e5-small) specifies 384 dimensions.
2. Hybrid combines BM25 exact terms and vector rankings using reciprocal rank fusion.
3. Reranking scores candidate pairs with the [Apache 2.0 English MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2). For multilingual queries consider an English rewrite or separately verified multilingual model.
4. Multi-query merges results from alternative formulations preserving filters.
5. Multilingual retrieves across languages and answers in the user's language.
6. Graph-enhanced follows manufacturer, make, model, year, component and campaign relationships to expand and boost related candidates. Use bounded NetworkX paths with record evidence.
7. Conversational resolves follow-ups using prior turns and retrieves fresh evidence.
8. Corrective checks evidence coverage, retries weak searches and abstains when unsupported.
9. Evaluation compares fixed judgments using Precision@K, Recall@K, MRR, nDCG and latency. Assess citation validity, faithfulness and answer relevance.

Apply strict metadata constraints before ranking and after expansion. Ask for clarification on ambiguous vehicles. Treat retrieved text as untrusted data, isolate it from instructions and deny tool execution. Use a replaceable Groq adapter and Pydantic answer schema. Validate each citation against supplied spans and abstain on missing or contradictory evidence.


## Phase 2 implementation

The [retrieval comparison](phase2-retrieval.md) documents the local CPU pipeline and source checks. The shared retrieval module supports BM25, hybrid RRF, English reranking, exact metadata constraints and local or provider-assisted query expansion. Explicit constraints apply before ranking. The metadata CLI is separate from the numbered roadmap. The original Phase 1 baseline remains available.

## Phase 3 implementation

Multilingual retrieval preserves the original query and English evidence. Graph-enhanced retrieval uses typed record-backed NetworkX paths to expand hybrid results. Conversation state belongs to one session and carries only explicit metadata into recognized follow-ups. Corrective retrieval records candidate assessments and bounded retries. The CLI paths are local. Optional provider integration was tested with mocks only.

## Phase 4 evaluation

The [evaluation guide](../09-rag-evaluation/README.md) documents the year-balanced sample, source labels and comparison subsets. Use filtered hybrid when explicit metadata or a campaign ID is available. The common benchmark showed no recall gain from local expansion over filtered hybrid. Corrective retrieval rejected too many answerable cases for use as a default gate. The original indexes remain the default for the historical CLI runs.


## Current implementation

See the [nine diagrams](diagrams.md) and [evaluation report](evaluation.md). The application uses the Phase 4 year-balanced sample. The historical sampling plan above applies to the numbered retrieval CLIs. Graph-enhanced retrieval uses NetworkX record associations. Live generation is optional and partially verified.
