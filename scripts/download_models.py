"""
download_models.py
------------------
Download all required models (LLM + Embeddings + Reranker) from HuggingFace once.
After the first run, the project works 100% offline via HF_HUB_OFFLINE=1.
"""
from pathlib import Path
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

# ==================== Paths ====================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ==================== Models ====================
LLM_REPO = "Qwen/Qwen2.5-3B-Instruct-GGUF"
LLM_DIR = MODELS_DIR / "llm"

EMB_REPO = "intfloat/multilingual-e5-small"
EMB_DIR = MODELS_DIR / "embeddings"

RRK_REPO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RRK_DIR = MODELS_DIR / "reranker"


# ==================== Helpers ====================
def pick_gguf_file(repo_id: str) -> str:
    """Pick the Q4_K_M GGUF file from the repo automatically."""
    files = list_repo_files(repo_id)
    gguf = [f for f in files if f.lower().endswith(".gguf") and "q4_k_m" in f.lower()]
    if not gguf:
        raise RuntimeError(f"No Q4_K_M GGUF found in {repo_id}. Files: {files}")
    return gguf[0]


# ==================== Downloaders ====================
def download_llm() -> str:
    print(f"\n[1/3] Downloading LLM from {LLM_REPO}")
    LLM_DIR.mkdir(exist_ok=True)

    existing = list(LLM_DIR.glob("*.gguf"))
    if existing:
        print(f"      Already exists: {existing[0].name} (skipping)")
        return str(existing[0])

    filename = pick_gguf_file(LLM_REPO)
    print(f"      File: {filename}")
    print("      ~2GB download (at 1MB/s ~30 min)")

    path = hf_hub_download(
        repo_id=LLM_REPO,
        filename=filename,
        local_dir=str(LLM_DIR),
    )
    print(f"      Done: {path}")
    return path


def download_embeddings() -> str:
    print(f"\n[2/3] Downloading Embeddings from {EMB_REPO}")
    EMB_DIR.mkdir(exist_ok=True)

    if any(EMB_DIR.iterdir()):
        print("      Already exists (skipping)")
        return str(EMB_DIR)

    path = snapshot_download(repo_id=EMB_REPO, local_dir=str(EMB_DIR))
    print(f"      Done: {path}")
    return path


def download_reranker() -> str:
    print(f"\n[3/3] Downloading Reranker from {RRK_REPO}")
    RRK_DIR.mkdir(exist_ok=True)

    if any(RRK_DIR.iterdir()):
        print("      Already exists (skipping)")
        return str(RRK_DIR)

    path = snapshot_download(repo_id=RRK_REPO, local_dir=str(RRK_DIR))
    print(f"      Done: {path}")
    return path


# ==================== Main ====================
def main():
    print("=" * 60)
    print("FinAssist AI - Model Download (one-time)")
    print("=" * 60)

    llm_path = download_llm()
    emb_path = download_embeddings()
    rrk_path = download_reranker()

    print("\n" + "=" * 60)
    print("All models are ready locally.")
    print("=" * 60)
    print(f"LLM        : {llm_path}")
    print(f"Embeddings : {emb_path}")
    print(f"Reranker   : {rrk_path}")
    print("\nFrom now on, run offline with:")
    print('    os.environ["HF_HUB_OFFLINE"] = "1"')
    print('    os.environ["TRANSFORMERS_OFFLINE"] = "1"')


if __name__ == "__main__":
    main()