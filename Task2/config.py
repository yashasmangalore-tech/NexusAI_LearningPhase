import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Paths
DATA_DIR = Path(
    os.getenv("MULTIHOP_DATA_DIR", BASE_DIR / "data" / "MultiHop-RAG")
).expanduser().resolve()
STORAGE_DIR = BASE_DIR / "storage"
VECTOR_DB_DIR = STORAGE_DIR / "chroma"
RESULTS_DIR = BASE_DIR / "results"

# Gemini API
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("LLM_API_KEY")
GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL",
    "https://generativelanguage.googleapis.com/v1beta/openai/",
)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-helium").strip()
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.1"))
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_TOKENS", "3072"))
GEMINI_TIMEOUT = int(os.getenv("GEMINI_TIMEOUT", "90"))
GEMINI_RETRIES = int(os.getenv("GEMINI_RETRIES", "3"))

# Text embeddings run through the existing PyTorch installation.
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "auto").lower()
EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
NORMALIZE_EMBEDDINGS = True

# Document processing
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "multihop_documents")
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid").lower()
TOP_K = int(os.getenv("TOP_K", "8"))
CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "30"))
RRF_C = int(os.getenv("RRF_C", "60"))

# Agent limits keep investigations focused and prevent runaway tool loops.
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "8"))
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "12"))
MAX_DOCUMENTS_IN_CONTEXT = int(os.getenv("MAX_DOCUMENTS_IN_CONTEXT", "12"))
MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", "1200"))

# Streamlit interface palette
APP_TITLE = "Fieldnotes | Investigation Desk"
APP_ICON = "◈"
COLORS = {
    "paper": "#F5F0E7",
    "surface": "#FFFCF7",
    "surface_alt": "#EEE6DA",
    "terracotta": "#B85F45",
    "terracotta_dark": "#874632",
    "ink": "#302B27",
    "muted": "#776E65",
    "line": "#DCD1C3",
    "sage": "#68765F",
}

if SEARCH_MODE not in {"vector", "hybrid"}:
    raise ValueError("SEARCH_MODE must be either 'vector' or 'hybrid'.")

if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

if EMBEDDING_DEVICE not in {"auto", "cpu", "cuda"}:
    raise ValueError("EMBEDDING_DEVICE must be 'auto', 'cpu', or 'cuda'.")
