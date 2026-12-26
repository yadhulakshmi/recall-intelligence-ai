# Phase 2 retrieval smoke tests

Run `.venv\Scripts\python.exe -X utf8 scripts/compare_retrieval.py` from the root. The script uses the 5,000-record snapshot and writes full chunk IDs, scores, ranks, provenance and relevance judgments to ignored artifacts/phase2-comparison.json. It checks record and campaign IDs and the three narrative fields against the raw source lines.

1. What was recalled on the 2007 All In One Mobility Town & Country?
2. Which recalls mention VMI/Ricon 6-way power seat bases?
3. What is the safety risk associated with the defective weld between the pivoting plate and pin?
4. What is the corrective action for NHTSA campaign 10V271000?
5. What is the capital of France?

A plus marks a matching passage. The checks look for the exact vehicle record and power seat, the VMI/Ricon seat base, the pivoting pin and injury consequence, or the campaign and free repair respectively. No recall passage answers question 5. These are targeted checks, with no claim of general accuracy. Filtered retrieval uses hybrid with automatic campaign matching on question 4. The other questions have no explicit filter. Multi-query uses three local formulations and preserves the campaign constraint.

| Question | Method | Total ms | Rerank ms | Ranked campaign / record |
|---|---|---:|---:|---|
| 1 | dense | 73.37 | 0.0 | +10V271000/86294, 17V457000/129505, 14V641000/107898 |
| 1 | bm25 | 22.77 | 0.0 | +10V271000/86294, 10V235000/82135, 10V164000/83977 |
| 1 | hybrid | 64.34 | 0.0 | +10V271000/86294, 10V271000/86303, 10V271000/86302 |
| 1 | rerank | 1387.21 | 1304.8 | +10V271000/86294, 10V271000/86303, 10V271000/86302 |
| 1 | filtered | 69.26 | 0.0 | +10V271000/86294, 10V271000/86303, 10V271000/86302 |
| 1 | multi | 269.56 | 0.0 | +10V271000/86294, 10V271000/86303, 10V271000/86302 |
| 2 | dense | 93.17 | 0.0 | +10V271000/86294, +10V338000/84286, +10V271000/86303 |
| 2 | bm25 | 44.14 | 0.0 | +10V270000/86292, +10V338000/84286, +10V271000/86303 |
| 2 | hybrid | 124.08 | 0.0 | +10V338000/84286, +10V270000/86292, +10V271000/86294 |
| 2 | rerank | 963.82 | 853.38 | +10V270000/86292, +10V271000/86303, +10V271000/86294 |
| 2 | filtered | 79.04 | 0.0 | +10V338000/84286, +10V270000/86292, +10V271000/86294 |
| 2 | multi | 270.29 | 0.0 | +10V338000/84286, +10V271000/86303, +10V270000/86292 |
| 3 | dense | 252.64 | 0.0 | 11V230000/89865, 10V072000/85563, 17V502000/127989 |
| 3 | bm25 | 31.2 | 0.0 | +10V338000/84286, +10V271000/86303, +10V271000/86302 |
| 3 | hybrid | 74.27 | 0.0 | +10V271000/86294, +10V271000/86302, +10V271000/86303 |
| 3 | rerank | 818.66 | 743.89 | +10V271000/86303, +10V338000/84286, +10V271000/86294 |
| 3 | filtered | 83.9 | 0.0 | +10V271000/86294, +10V271000/86302, +10V271000/86303 |
| 3 | multi | 268.05 | 0.0 | +10V271000/86294, +10V271000/86302, 10V596000/85149 |
| 4 | dense | 44.6 | 0.0 | 10V110000/83789, 10V095000/83773, 10V103000/85632 |
| 4 | bm25 | 24.71 | 0.0 | +10V271000/86303, +10V271000/86302, +10V271000/86294 |
| 4 | hybrid | 65.8 | 0.0 | 11V411000/88689, 10V110000/83789, +10V271000/86303 |
| 4 | rerank | 911.1 | 844.39 | 10V476000/84560, 10V103000/85632, 10V070000/85561 |
| 4 | filtered | 62.25 | 0.0 | +10V271000/86303, +10V271000/86302, +10V271000/86294 |
| 4 | multi | 196.03 | 0.0 | +10V271000/86303, +10V271000/86302, +10V271000/86294 |
| 5 | dense | 46.68 | 0.0 | 19V880000/141414, 10V065000/85552, 10V148000/86953 |
| 5 | bm25 | 11.66 | 0.0 | 18V897000/136546 |
| 5 | hybrid | 50.14 | 0.0 | 19V880000/141414, 18V897000/136546, 10V065000/85552 |
| 5 | rerank | 772.07 | 718.86 | 18V897000/136546, 16V377000/120726, 16V185000/120017 |
| 5 | filtered | 47.54 | 0.0 | 19V880000/141414, 18V897000/136546, 10V065000/85552 |
| 5 | multi | 165.91 | 0.0 | 18V897000/136546, 16V629000/116449, 15V565000/112028 |

Times include query encoding, ranking and any reranking. They exclude initial model loading, index validation and BM25 construction. CPU inference uses the existing four-thread E5 setup and a rerank batch of eight. The 12-passage rerank pool added 719–1,305 ms and lost the requested campaign on question 4. Multi-query costs more than one hybrid search. The 500-record option reduces the in-memory keyword corpus. The portfolio contains reports from 2010–2019.

Use retrieval alone by default. Only after separate approval and verification of free eligibility use --generate --confirm-free. The existing provider validates answer shape and supplied citation IDs. Phase 2 did not run live generation or LLM expansion. Relevant evidence can be missed, and an unrelated question can still retrieve candidates.
