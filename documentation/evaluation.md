# Retrieval evaluation

[Saved aggregate metrics](benchmark-summary.json) · [Case definitions](../09-rag-evaluation/cases.json) · [Evaluation scripts](../09-rag-evaluation/README.md)

The Phase 4 portfolio contains 5,000 vehicle records and 5,060 chunks from 2010–2026 reports. The 500-record prefix contains 508 chunks. The year-balanced design helps cover older and newer reports. It cannot estimate recall prevalence.

Six development cases are separate from the 58 benchmark cases. Their campaigns do not overlap. Supporting evidence stays searchable. The benchmark comprises 36 shared answerable questions, six multilingual questions, six conversational turns, two graph queries and eight negatives.

| Shared questions | Count |
|---|---:|
| Vehicle and campaign | 6 each |
| Component, safety, remedy and metadata | 5 each |
| Paraphrase | 4 |

The eight negative cases cover ambiguity, unrelated questions, nonexistent campaigns and campaigns absent from the sample, two per group. Relevance labels are programmatically derived or provisional. They have no independent human validation. The small, targeted sample favors questions with specific source anchors.

## Shared record-level comparison

Each question ran once after warm-up. Five retrieved chunks are deduplicated by record ID in ranking order. Precision divides by K, recall by labeled records and hit rate counts queries with any match. MRR uses the first relevant rank within K. Binary nDCG discounts lower ranks. Unanswerable cases are excluded from ranking metrics. Campaign-level results are in the JSON.

| Method | Recall@1 | Recall@3 | Recall@5 | Precision@5 | Hit@5 | MRR@5 | nDCG@5 | Mean / median / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | .389 | .389 | .389 | .078 | .389 | .389 | .389 | 80.73 / 56.94 / 135.60 |
| BM25 | .639 | .833 | .833 | .167 | .833 | .736 | .762 | 35.62 / 32.14 / 52.19 |
| Hybrid RRF | .583 | .639 | .861 | .172 | .861 | .664 | .712 | 103.19 / 79.45 / 290.25 |
| Reranking | .500 | .611 | .806 | .161 | .806 | .599 | .649 | 1145.59 / 1087.58 / 1669.39 |
| Metadata-filtered hybrid | .972 | .972 | 1.000 | .200 | 1.000 | .979 | .984 | 86.16 / 76.23 / 138.18 |
| Multi-query | .972 | .972 | 1.000 | .200 | 1.000 | .979 | .984 | 267.48 / 244.01 / 451.77 |
| Corrective | .139 | .139 | .139 | .028 | .139 | .139 | .139 | 157.88 / 132.86 / 244.66 |

![Record recall at five for the shared cases](assets/recall.svg)

![Median retrieval latency in milliseconds](assets/latency.svg)

Filtered hybrid is the default because it recovered every labeled record at five with a 76.23 ms median. Multi-query matched its recall with a 244.01 ms median. Both received additional exact constraints in five metadata questions. Unfiltered hybrid missed all five. On the 15 vehicle, component and paraphrase questions, hybrid, filtered hybrid and multi-query all achieved full recall at five. Reranking improved MRR for that subset but lost relevant records overall. BM25 was the fastest shared method.

The timings exclude startup. Loading the verified index took 421 ms, BM25 construction 1,035 ms, embedding model loading 15.05 s, reranker loading 90 ms and graph construction 233 ms. These are single-machine observations, not service-level guarantees.

## Separate capability checks

| Subset | Outcome |
|---|---|
| Multilingual, six questions | Dense and hybrid both recovered four of six at five. MRR@5 was .400 and .533 respectively. The Malayalam and Hindi truck-wiring questions both missed. |
| Graph, two questions | Graph and filtered hybrid recovered both records per question by rank three. Median latency was 225.75 and 63.25 ms respectively. |
| Conversation, six turns | All six retrieved the relevant record at rank one. Median latency was 59.87 ms. |
| Corrective, 44 decisions | Eight of eight negatives rejected. Only five of 36 answerable questions accepted. False acceptance 0%, false rejection 86.1%, accuracy 29.5%. |

The corrective checks rejected weak lexical overlap and differing source statements even when relevant material was available. A request about the Ford Maverick child-seat anchor was rejected after dense, filtered hybrid and BM25 attempts. Across 282 method-question results, 75 missed the expected evidence or decision. These are repeated method-level outcomes rather than 75 distinct questions.

## Citation audit

The historical benchmark recorded 991 valid citation IDs and zero verified source occurrences. Its validator compared JSON-serialized span lists with Python tuples before checking source rows. Phase 5.1 independently rechecked all **991/991** saved citation occurrences against indexed chunks, raw source lines, field values and spans. The original measurements were preserved without regeneration. The [audit implementation](../application/audit.py) converts each stored chunk to JSON-compatible form for the check. Provenance supports traceability. It does not establish answer faithfulness.

## Live multilingual verification

The Phase 5.1 test sent three requests using the configured Groq model `openai/gpt-oss-20b`. All retrieved campaign **24V778000**, record **281497**, source line **199782**, for the 2024 Ford Maverick. The source says dealers will repair the tether anchorage points free of charge. Two of three completions succeeded.

| Language | Retrieval | Generation | Input / output tokens | Result |
|---|---:|---:|---:|---|
| English | 384 ms | 611 ms | 462 / 182 | Correct remedy and valid citation. The answer text omitted the vehicle and campaign details. |
| Malayalam | 43 ms | 859 ms to failure | Unavailable | Generation failed. The application returned English evidence only. |
| Hindi | 328 ms | 1,020 ms | 460 / 320 | Valid citation and vehicle details. The answer overstated certainty and described the repair less specifically than the source. |

Both successful responses cited `NHTSA-f9bb2a1cebbd07d946be092069c8a74da8a75ed33f48307f9933f30a9daadf75`. These single-campaign checks do not establish general multilingual generation quality. The [Phase 1 report](../01-naive-rag/README.md#live-groq-verification) documents earlier failures. The application screenshots show retrieval-only operation.
