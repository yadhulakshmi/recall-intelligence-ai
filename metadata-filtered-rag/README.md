# Metadata-filtered retrieval

Use --dense for FAISS alone or omit it for hybrid. A single campaign ID in the question is recognized automatically. Filters combine with AND and apply before candidate selection. Text matches exactly after case and whitespace normalization. Use --campaign, --manufacturer, --make, --model, --year, --unknown-year, --component, --report-date YYYY-MM-DD or --report-year. Missing matches produce an explicit insufficient_evidence result. Distinct vehicle records remain separate.

```powershell
.venv\Scripts\python.exe -X utf8 metadata-filtered-rag/run.py 'What is the corrective action for NHTSA campaign 10V271000?' --top-k 3
```

Run from the root. Use --size 500 or 5000 and --top-k 3. JSON includes ranks, scores, source lines, original fields, spans, snapshot hash and NHTSA citation labels. See the [comparison](../documentation/phase2-retrieval.md) for timings, limitations and optional generation requirements.
