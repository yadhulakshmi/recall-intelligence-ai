# Multi-query retrieval

The original query is retained. Local expansion appends recall, injury and remedy terms in order. Use --queries 3 for the original and two variants, or up to four total. Each formulation contributes dense and keyword ranks to one RRF calculation. Use --rerank for the English cross-encoder. Optional --llm-expand requires separate approval and --confirm-free. The provider must return a JSON queries list. Invalid shapes, excess queries and conflicting IDs fail. Campaign constraints apply to all variants.

```powershell
.venv\Scripts\python.exe -X utf8 04-multi-query-rag/run.py 'What is the safety risk associated with the defective weld between the pivoting plate and pin?' --queries 3
```

Run from the root. Use --size 500 or 5000 and --top-k 3. JSON includes ranks, scores, source lines, original fields, spans, snapshot hash and NHTSA citation labels. See the [comparison](../documentation/phase2-retrieval.md) for timings, limitations and optional generation requirements.
