"""
config.py
---------
Central configuration for FinAssist AI.
Paths, model locations, offline flags, and shared parameters.
"""
import os
from pathlib import Path

# ---------- Offline enforcement ----------
# Must run BEFORE importing transformers/sentence-transformers/huggingface_hub.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# ---------- Paths ----------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVAL_DATA_DIR = DATA_DIR / "eval"
MODELS_DIR = PROJECT_ROOT / "models"

LLM_DIR = MODELS_DIR / "llm"
EMBEDDINGS_DIR = MODELS_DIR / "embeddings"
RERANKER_DIR = MODELS_DIR / "reranker"


# ---------- Model path helpers ----------
def get_llm_path() -> str:
    """Return path to the GGUF LLM file (auto-detected)."""
    ggufs = sorted(LLM_DIR.glob("*.gguf"))
    if not ggufs:
        raise FileNotFoundError(
            f"No GGUF file found in {LLM_DIR}. "
            f"Run: python scripts/download_models.py"
        )
    return str(ggufs[0])


def get_embeddings_path() -> str:
    if not EMBEDDINGS_DIR.exists() or not any(EMBEDDINGS_DIR.iterdir()):
        raise FileNotFoundError(
            f"No embeddings model in {EMBEDDINGS_DIR}. "
            f"Run: python scripts/download_models.py"
        )
    return str(EMBEDDINGS_DIR)


def get_reranker_path() -> str:
    if not RERANKER_DIR.exists() or not any(RERANKER_DIR.iterdir()):
        raise FileNotFoundError(
            f"No reranker model in {RERANKER_DIR}. "
            f"Run: python scripts/download_models.py"
        )
    return str(RERANKER_DIR)


# ---------- LLM parameters ----------
LLM_N_CTX = 4096
LLM_N_THREADS = 8
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 256
LLM_N_GPU_LAYERS = 0  # 0 = pure CPU; -1 = offload all layers to GPU

# ---------- Embeddings parameters ----------
# multilingual-e5-small REQUIRES these prefixes for correct behaviour.
E5_QUERY_PREFIX = "query: "
E5_PASSAGE_PREFIX = "passage: "
EMBEDDING_DIM = 384  # multilingual-e5-small output dimension

# ---------- Retrieval parameters ----------
DEFAULT_TOP_K = 5

# ---------- Retrieval parameters (used by router) ----------
RETRIEVAL_TOP_K = 4
RETRIEVAL_CANDIDATE_K = 10
RETRIEVAL_TOP_K_COMPARISON = 5
RETRIEVAL_CANDIDATE_K_COMPARISON = 12
MIN_RERANK_SCORE = 0.0  # drop candidates with negative cross-encoder score