# Multilingual RAG

The cached multilingual E5 model embeds the original question and searches English recall passages. Use --language en, ml or hi to specify the requested answer language. Dense is the default. Hybrid adds English keyword ranks through RRF. No translation service or English reranker is used. The source text, citation labels and campaign numbers remain available in JSON.

```powershell
.venv\Scripts\python.exe -X utf8 05-multilingual-rag/run.py 'Which recalls mention VMI/Ricon 6-way power seat bases?' '--language' 'en'
.venv\Scripts\python.exe -X utf8 05-multilingual-rag/run.py 'VMI/Ricon 6-വേ പവർ സീറ്റ് ബേസുകളെക്കുറിച്ച് ഏത് തിരിച്ചുവിളിക്കലുകളിലാണ് പറയുന്നത്?' '--language' 'ml' '--method' 'hybrid'
.venv\Scripts\python.exe -X utf8 05-multilingual-rag/run.py 'किन रिकॉल में VMI/Ricon 6-वे पावर सीट बेस का उल्लेख है?' '--language' 'hi'
```

The six runs asked about VMI/Ricon 6-way power seat bases. The table lists campaigns in rank order. An asterisk marks a matching passage.

| Language | Method | Ranked campaigns | First relevant rank | ms |
|---|---|---|---:|---:|
| English | Dense | 10V271000*, 10V338000*, 10V271000* | 1 | 75.08 |
| English | Hybrid | 10V338000*, 10V270000*, 10V271000* | 1 | 100.10 |
| Malayalam | Dense | 11V462000, 10V271000*, 10V271000* | 2 | 78.19 |
| Malayalam | Hybrid | 10V338000*, 10V271000*, 11V462000 | 1 | 81.15 |
| Hindi | Dense | 11V462000, 10V271000*, 10V271000* | 2 | 82.55 |
| Hindi | Hybrid | 10V338000*, 10V271000*, 11V462000 | 1 | 83.72 |

The shared Latin product name gives English BM25 a useful match here. Other questions may behave differently. The Python function accepts an injected provider for language-specific grounded answers. Only mocked output and citation validation were tested. The CLI is retrieval-only.

## Local execution

Use the existing Windows Python 3.12.4 environment, cached CPU model and saved index. The default corpus is 5,000 records. Use --size 500 for a smaller run, --top-k to adjust results and explicit metadata flags such as --campaign or --year. Timings exclude startup and model loading. The portfolio covers reports from 2010–2019. These checks do not establish VIN eligibility or general accuracy.
