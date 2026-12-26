# Publication checklist

**Application** Recall Intelligence AI

**Proposed repository** [recall-intelligence-ai](https://github.com/yadhulakshmi/recall-intelligence-ai) ? Account `yadhulakshmi` ? Public ? Branch `main`

**Description** Advanced RAG-powered automotive recall intelligence platform featuring hybrid search, reranking, multilingual retrieval, knowledge graphs, conversational RAG, corrective retrieval and comparative evaluation.

**Topics** rag, retrieval-augmented-generation, generative-ai, llm, hybrid-search, faiss, bm25, sentence-transformers, multilingual-rag, knowledge-graph, conversational-ai, corrective-rag, rag-evaluation, streamlit, python, ai-engineering, nhtsa.

## Scope

Publish the root README, environment template, Git exclusions, pinned requirements, Streamlit configuration, retrieval and application source, tests, evaluation code and case definitions, and reviewed documentation. The six PNGs and two SVGs in documentation/assets are curated copies. The original captures and browser profiles stay in ignored artifacts. Do not stage a local environment, key, raw archive, cached weight, FAISS index, generated benchmark directory, browser profile, test cache or log.

The repository has no assigned license. The [reproduction guide](reproduction.md) records source attribution and third-party model licenses. The public NHTSA catalog entry identifies public access. The benchmark case file includes short source excerpts for evidence review. Confirm publication scope before creating a remote.

## Local commit organization and proposed publication commands

Run from the repository root. Review the staged paths and diff before each commit. Keep the generated directories outside the staging scope.

```powershell
git status --short --untracked-files=all
git add -- .gitignore .env.example requirements.txt requirements-dev.txt shared scripts 01-naive-rag 02-hybrid-rag 03-reranking-rag 04-multi-query-rag metadata-filtered-rag 05-multilingual-rag 06-graph-enhanced-rag 07-conversational-rag 08-corrective-rag 09-rag-evaluation tests/test_naive.py tests/test_retrieval.py tests/test_phase3.py tests/test_evaluation.py documentation/snapshot.json
git diff --cached --stat
git diff --cached --check
git commit -m "Implement source-backed recall retrieval and evaluation"
git add -- application .streamlit/config.toml tests/test_application.py tests/test_phase51.py
git diff --cached --stat
git diff --cached --check
git commit -m "Add local Streamlit research and evaluation views"
git add -- README.md documentation
git diff --cached --stat
git diff --cached --check
git commit -m "Document reproducibility, benchmark results and application workflows"
git status --short
```

Remote publication requires separate approval. Confirm the empty repository and its owner before using the planned URL.

```powershell
git remote add origin https://github.com/yadhulakshmi/recall-intelligence-ai.git
git remote -v
git push -u origin main
```

The first three commits are local. Remote creation, configuration and publication require separate approval.
