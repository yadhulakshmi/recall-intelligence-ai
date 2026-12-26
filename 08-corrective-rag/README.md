# Corrective RAG

The pipeline first retrieves dense candidates. It evaluates explicit metadata, the appropriate source field and meaningful word overlap. A remedy needs corrective action text and a risk question needs consequence text. Multiple competing campaigns or different statements can trigger rejection. No similarity threshold is treated as a probability.

```powershell
.venv\Scripts\python.exe -X utf8 08-corrective-rag/run.py 'What is the corrective action for NHTSA campaign 10V271000?' 'What is the safety risk associated with the defective weld between the pivoting plate and pin?' 'What is the capital of France?' 'What is the remedy for campaign 10V999999?' --attempts 2
```

The default allows two corrections after initial retrieval. Use --attempts 0 through 3. Strategies run in order: filtered hybrid, BM25, multi-query. The output records all attempts, reasons, evidence and elapsed time. It stops on accepted evidence or returns insufficient_evidence.

| Question | Initial assessment | Correction | Result | ms |
|---|---|---|---|---:|
| Remedy for 10V271000 | Metadata mismatch | Filtered hybrid | 86303, 86302, 86294 | 130.22 |
| Weld risk | Weak topic overlap | Filtered hybrid | 86294, 86302, 86303 | 131.53 |
| Capital of France | Weak topic overlap | Filtered hybrid, BM25 | Insufficient | 104.98 |
| Remedy for 10V999999 | Metadata mismatch | Filtered hybrid, BM25 | Insufficient | 55.47 |

The English lexical checks may accept unrelated text sharing terms or reject synonyms, partial fields and legitimate differences between remedies. The pipeline does not resolve contradictions or establish answer faithfulness. It uses no external search.

## Local execution

Use the existing Windows Python 3.12.4 environment, cached CPU model and saved index. The default corpus is 5,000 records. Use --size 500 for a smaller run, --top-k to adjust results and explicit metadata flags such as --campaign or --year. Timings exclude startup and model loading. The portfolio covers reports from 2010–2019. These checks do not establish VIN eligibility or general accuracy.
