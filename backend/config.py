"""
config.py
Loads environment variables and exposes project-wide configuration.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
HF_TOKEN = os.getenv("HF_TOKEN", "").strip()

QDRANT_PATH = BASE_DIR / "qdrant_db"
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "heavy_rag").strip()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-m3"
).strip()

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-v2-m3"
).strip()

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    "llama-3.3-70b-versatile"
).strip()

CHUNK_SIZE = int(
    os.getenv("CHUNK_SIZE", 1000)
)

CHUNK_OVERLAP = int(
    os.getenv("CHUNK_OVERLAP", 200)
)

TOP_K = int(
    os.getenv("TOP_K", 20)
)

RERANK_TOP_K = int(
    os.getenv("RERANK_TOP_K", 5)
)

UPLOAD_FOLDER = BASE_DIR / os.getenv(
    "UPLOAD_FOLDER",
    "uploads"
)

UPLOAD_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

ALLOWED_EXTENSIONS = {
    ".pdf"
}

if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing in .env"
    )

if not HF_TOKEN:
    raise ValueError(
        "HF_TOKEN is missing in .env"
    )

def is_allowed_file(filename: str) -> bool:
    """
    Check if uploaded file has an allowed extension.
    """
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS