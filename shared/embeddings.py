import os

from shared.data_loader import ROOT

os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
MODEL = "intfloat/multilingual-e5-small"
from shared.model_versions import MODEL_REVISION, RERANKER_REVISION
DIM = 384


def load():
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(4)
    return SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu", local_files_only=True)


def encode(model, texts, batch=16):
    if any(len(model.tokenizer.encode(text)) > model.max_seq_length for text in texts):
        raise ValueError("Embedding input exceeds model limit")
    return model.encode(texts, batch_size=batch, normalize_embeddings=True,
                        show_progress_bar=False).astype("float32")
