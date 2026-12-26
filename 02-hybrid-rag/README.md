# Hybrid and BM25 retrieval

BM25 scores matching terms using frequency, document length and rarity. Tokenization preserves identifiers such as F-150 and VMI/Ricon and indexes their parts. Common question words are excluded. Use --bm25 for keyword retrieval alone. Hybrid combines BM25 and FAISS ranks using reciprocal rank fusion. Each list contributes 1 / (60 + rank). BM25 has a corpus-dependent scale and cosine is bounded, so adding raw scores would give arbitrary weight to the larger scale. Change the constant with --constant. Equal scores use chunk ID order.

```powershell
.venv\Scripts\python.exe -X utf8 02-hybrid-rag/run.py 'What was recalled on the 2007 All In One Mobility Town & Country?' --dense-k 20 --sparse-k 20
```

Run from the root. Use --size 500 or 5000 and --top-k 3. JSON includes ranks, scores, source lines, original fields, spans, snapshot hash and NHTSA citation labels. See the [comparison](../documentation/phase2-retrieval.md) for timings, limitations and optional generation requirements.
