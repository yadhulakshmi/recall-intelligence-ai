import os
import sys
from pathlib import Path

os.environ["HF_HOME"] = str(Path(".cache/huggingface").resolve())
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared.model_versions import MODEL_REVISION, RERANKER_REVISION

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

query = "What causes brake failure?"
passages = ["A leaking brake line can cause loss of braking.", "The radio display is dim."]
print("Test sentences", query, passages, flush=True)
model = SentenceTransformer("intfloat/multilingual-e5-small", device="cpu",
                            revision=MODEL_REVISION)
vectors = model.encode(["query: " + query] + ["passage: " + p for p in passages],
                       normalize_embeddings=True)
norms = np.linalg.norm(vectors, axis=1)
print("Shape", vectors.shape, "norms", norms)
assert vectors.shape == (3, 384) and np.allclose(norms, 1)
index = faiss.IndexFlatIP(384)
index.add(vectors[1:])
scores, order = index.search(vectors[:1], 2)
print("FAISS", scores, order)
assert order[0, 0] == 0
del model
ranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L6-v2", device="cpu",
                      revision=RERANKER_REVISION)
scores = ranker.predict([(query, p) for p in passages])
print("Reranker", scores)
assert scores[0] > scores[1]
