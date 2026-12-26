# Cross-encoder reranking

The cached English-oriented MiniLM cross-encoder scores the original question paired with each hybrid candidate. Use --pool 12 to limit CPU work. The output preserves dense, keyword and fusion ranks and scores. The model can demote exact campaign matches. Apply a campaign constraint when the identifier matters.

```powershell
.venv\Scripts\python.exe -X utf8 03-reranking-rag/run.py 'Which recalls mention VMI/Ricon 6-way power seat bases?' --pool 12
```

Run from the root. Use --size 500 or 5000 and --top-k 3. JSON includes ranks, scores, source lines, original fields, spans, snapshot hash and NHTSA citation labels. See the [comparison](../documentation/phase2-retrieval.md) for timings, limitations and optional generation requirements.
