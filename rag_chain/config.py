"""Minimal settings — just what this simplified pipeline needs."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
QDRANT_PATH = DATA_DIR / "qdrant_local"      # embedded Qdrant — no server, no Docker
COLLECTION_NAME = "documind_chunks"
REGISTRY_PATH = DATA_DIR / "ingested.json"   # tracks which files are already indexed

# Embeddings — faster CPU-friendly default model for much quicker ingestion.
# This uses a small sentence-transformers model so uploads finish faster
# on laptops and CPU-only environments.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")

# Chunking — plain character-based (no tiktoken dependency needed for this).
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

# Retrieval — hybrid only: dense (Qdrant) + lexical (BM25), fused via
# EnsembleRetriever's built-in Reciprocal Rank Fusion. No reranking stage.
TOP_K = 4
DENSE_TOP_K = 10
BM25_TOP_K = 10
RRF_C = 60  # EnsembleRetriever's RRF smoothing constant
HYBRID_WEIGHTS = [0.5, 0.5]  # [dense, bm25]

# LLM (free tier)
GROQ_MODEL = "openai/gpt-oss-120b"

for d in (DATA_DIR, UPLOAD_DIR, QDRANT_PATH):
    d.mkdir(parents=True, exist_ok=True)
