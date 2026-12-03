"""Build the optional dense (semantic) index. Run on a machine with internet access (needs to download the model).

    pip install sentence-transformers faiss-cpu
    python scripts/build_dense.py            # ~10-25 min on CPU for 160k recipes; minutes on a Colab GPU

The Retriever picks it up automatically from data/dense/ and fuses it with BM25 via RRF.
"""
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
df = pd.read_parquet("data/recipes.parquet")
enc = SentenceTransformer(MODEL)
emb = enc.encode(df["index_text"].tolist(), batch_size=256, show_progress_bar=True, normalize_embeddings=True).astype(np.float32)
index = faiss.IndexFlatIP(emb.shape[1])  # inner product == cosine on normalised vectors
index.add(emb)
out = Path("data/dense"); out.mkdir(parents=True, exist_ok=True)
faiss.write_index(index, str(out / "faiss.index"))
(out / "model_name.txt").write_text(MODEL)
print("saved", out, emb.shape)
