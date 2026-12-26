# Architecture diagrams

The Streamlit application uses the year-balanced Phase 4 corpus. The numbered retrieval CLIs use the historical corpus unless their code explicitly selects Phase 4. Both share the same Python retrieval modules. See the [setup guide](reproduction.md) for the two build paths.

## 1. Overall system

```mermaid
flowchart LR
  A["NHTSA archive and dictionary"] --> B["Verified vehicle records"]
  B --> C["Chunk metadata and FAISS index"]
  C --> D["Shared retrieval"]
  B --> E["Record explorer"]
  D --> F["CLI or Streamlit evidence"]
  D --> G["Optional provider and citation checks"]
  G --> F
  D --> H["Offline evaluation"]
  H --> I["Saved metrics and charts"]
  I --> J["Evaluation dashboard"]
```

The application caches resources by corpus size. Its default runtime reads saved artifacts and does not contact a provider.

## 2. Ingestion and indexing

```mermaid
flowchart TD
  A["SHA-256, CRC and dictionary checks"] --> B["Headerless TSV with 29 fields"]
  B --> C["Vehicle rows with RCLTYPECD V"]
  C --> D["Retain source lines and campaign associations"]
  D --> E["Seed 2027 sampling"]
  E --> F["500-record prefix and 5,000-record corpus"]
  F --> G["Document header plus defect, consequence and remedy"]
  G --> H{"Fits 512 tokens including prefix?"}
  H -->|Yes| I["Keep whole document"]
  H -->|No| J["Split by field, then windows with 24-token overlap"]
  I --> K["Stable IDs and original spans"]
  J --> K
  K --> L["Reuse identical verified vectors where available"]
  K --> M["E5 passage prefix and normalized float32 vectors"]
  L --> N["FAISS IndexFlatIP and JSON metadata"]
  M --> N
  K --> O["In-memory BM25 when retrieval starts"]
```

The historical selection sorts report-year groups. Phase 4 rotates through report years and hashed manufacturer/component groups. Unknown model year 9999 becomes null.

## 3. Hybrid retrieval and reranking

```mermaid
flowchart LR
  Q["Question"] --> A["E5 query prefix and FAISS cosine search"]
  Q --> B["BM25 token matching"]
  A --> C["Top 20 dense candidates"]
  B --> D["Top 20 sparse candidates"]
  C --> E["RRF by chunk ID, constant 60"]
  D --> E
  E --> F["Hybrid top K"]
  E --> G["Optional top 12 candidates"]
  G --> H["English MiniLM query-passage scoring"]
  H --> I["Reranked top K and original ranks"]
```

RRF sums reciprocal ranks. BM25 and cosine occupy different score scales. Reranking can demote an exact match, so the original ranks remain inspectable.

## 4. Metadata-filtered retrieval

```mermaid
flowchart TD
  A["Question and explicit filters"] --> B["Resolve a single campaign ID"]
  B --> C{"Conflicting or ambiguous IDs?"}
  C -->|Yes| D["Ask for a single consistent scope"]
  C -->|No| E["Match all requested fields"]
  E --> F{"Eligible records?"}
  F -->|No| G["Insufficient evidence"]
  F -->|Yes| H["Restrict ranked candidates before top K"]
  H --> I["Dense or hybrid results with distinct vehicle rows"]
```

The FAISS search scores the full saved index before selecting eligible candidates. BM25 uses the same eligible set. Multi-query retains the original question and adds local or validated provider variants. Each formulation uses the same constraints.

## 5. Graph-enhanced retrieval

```mermaid
flowchart LR
  A["Filtered hybrid seeds"] --> B["Source record nodes"]
  B --> C["Campaign, manufacturer, make, model, year and component"]
  C --> D["Bounded breadth-first paths to records"]
  D --> E["Recheck filters and add path contributions"]
  E --> F["Ranked chunks with paths and provenance"]
```

NetworkX represents typed record associations. Models are scoped by manufacturer and make. The default uses two seeds, two edges and up to twelve record visits. A shared attribute does not prove a shared defect.

## 6. Conversational retrieval

```mermaid
flowchart TD
  A["Session turn"] --> B{"Recognized follow-up?"}
  B -->|Yes| C["Reuse explicit campaign and vehicle context"]
  B -->|No| D["Resolve new subject and constraints"]
  C --> E["Contextualized question"]
  D --> E
  E --> F["Filtered hybrid retrieval"]
  F --> G["Store original query, contextualized query and evidence"]
  G --> H["Keep up to five turns"]
  H --> A
  H --> I["Reset clears session state"]
```

The local rules use explicit context. No generated answer is treated as source evidence.

## 7. Corrective retrieval

```mermaid
flowchart TD
  A["Initial dense candidates"] --> B["Assess filters, source fields, terms and conflicts"]
  B --> C{"Suitable evidence?"}
  C -->|Yes| D["Return accepted passages and trace"]
  C -->|No| E{"Attempts remaining?"}
  E -->|No| F["Insufficient evidence"]
  E -->|Yes| G["Next strategy: filtered hybrid, BM25, multi-query"]
  G --> B
```

The default permits two corrections. This is experimental. The measured false rejection rate was 86.1%.

## 8. Multilingual retrieval and optional generation

```mermaid
flowchart LR
  A["English, Malayalam or Hindi question"] --> B["Multilingual E5"]
  B --> C["Dense or hybrid retrieval"]
  C --> D["Original English evidence"]
  D --> E{"Generation explicitly enabled and requested?"}
  E -->|No| F["Show source passages"]
  E -->|Yes| G["Bounded context and requested answer language"]
  G --> H["Groq JSON response"]
  H --> I["Pydantic and citation validation"]
  I --> J["Answer with numbered references or abstention"]
  H -->|Provider failure| F
```

Language checks and citation membership cannot establish translation quality or faithfulness. See the [live verification](evaluation.md#live-multilingual-verification).

## 9. Evaluation workflow

```mermaid
flowchart LR
  A["Six development cases"] --> B["Warm-up"]
  C["58 benchmark cases"] --> D["Shared and specialized subsets"]
  B --> E["Loaded Phase 4 retrieval resources"]
  D --> E
  E --> F["Distinct record and campaign rankings"]
  F --> G["Metrics at K 1, 3 and 5"]
  E --> H["Corrective acceptance and abstention"]
  G --> I["Saved JSON, CSV and charts"]
  H --> I
  I --> J["Read-only dashboard"]
  I --> K["Independent source recheck by saved chunk ID"]
  K --> J
```

The source recheck reads the historical retrieval outputs. It does not execute new retrieval queries.
