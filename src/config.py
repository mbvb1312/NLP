# Project-wide configuration
import os
from pathlib import Path

# ========== PATHS ==========
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indices"
MODEL_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "configs"

# ========== RETRIEVAL CONFIG ==========
TFIDF_MAX_FEATURES = 100_000      # Max vocabulary size for TF-IDF
TFIDF_TOP_K = 10                   # Top K documents from TF-IDF
DPR_MODEL_NAME = "facebook/dpr-question_encoder-single-nqa-base"
DPR_CTX_MODEL_NAME = "facebook/dpr-ctx_encoder-single-nqa-base"
DPR_TOP_K = 10                     # Top K documents from DPR
FAISS_INDEX_TYPE = "flat"          # "flat" for exact search, "ivf" for approximate

# ========== EVIDENCE CHAIN CONFIG ==========
MAX_CHAIN_LENGTH = 3               # Maximum hops in evidence chain
CHAIN_SIMILARITY_THRESHOLD = 0.1   # Minimum similarity to extend chain (low = more evidence found)

# ========== VERIFICATION CONFIG ==========
NLI_MODEL_NAME = "roberta-large-mnli"  # Inference fallback (already downloaded, works out-of-box)
TRAINING_BASE_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"  # Best NLI model for fine-tuning
VERDICT_LABELS = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
CONFIDENCE_THRESHOLD = 0.6        # Minimum confidence to assign verdict

# ========== API CONFIG ==========
API_HOST = "0.0.0.0"
API_PORT = 8000

# ========== MLFLOW CONFIG ==========
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "mlruns")
MLFLOW_EXPERIMENT_NAME = "fact-verification"

# ========== DATASET URLS ==========
FEVER_DATASET = "fever/fever"
HOVER_DATASET = "hover/hover"
VITAMINC_DATASET = "tals/vitaminc"

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, INDEX_DIR, MODEL_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
