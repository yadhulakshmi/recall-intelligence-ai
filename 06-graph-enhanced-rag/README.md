# Graph-enhanced RAG

The NetworkX graph links each source record to its campaign, manufacturer, make, model, known year and component. Typed IDs scope makes by manufacturer and models by manufacturer and make. Unknown years have no year node. Record nodes retain the source URL, line and snapshot hash. Label lookup rejects missing or ambiguous entities.

```powershell
.venv\Scripts\python.exe -X utf8 06-graph-enhanced-rag/run.py 'What is the remedy for campaign 10V271000?' --depth 2 --candidates 12 --seeds 2
```

Filtered hybrid results seed breadth-first traversal. Each eligible path adds 1 / (60 + seed rank + path length in edges) to the linked record's first chunk. The default traversal uses two seeds, two edges and at most 12 record visits. Depth is capped at four and candidate visits at 50. A shared attribute indicates a recorded association. It cannot establish that a different vehicle has the same defect.

The portfolio graph has 13,838 nodes and 29,988 edges. It includes 5,000 records, 4,580 campaigns, 607 manufacturers, 800 scoped makes, 2,500 scoped models, 32 known years and 319 components. The example took 114.99 ms after graph construction. Record 86303 (Honda Element, line 4588) linked through campaign 10V271000 to record 86302 (Dodge Grand Caravan, line 4587) and record 86294 (Town & Country, line 4579). The returned records were checked against the source.

## Local execution

Use the existing Windows Python 3.12.4 environment, cached CPU model and saved index. The default corpus is 5,000 records. Use --size 500 for a smaller run, --top-k to adjust results and explicit metadata flags such as --campaign or --year. Timings exclude startup and model loading. The portfolio covers reports from 2010–2019. These checks do not establish VIN eligibility or general accuracy.
