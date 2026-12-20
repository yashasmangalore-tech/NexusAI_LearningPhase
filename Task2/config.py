import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "1" if default else "0").strip().lower()
    return value not in {"0", "false", "no", "off", ""}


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

# Agent limits
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "8"))
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "12"))
MAX_DOCUMENTS_IN_CONTEXT = int(os.getenv("MAX_DOCUMENTS_IN_CONTEXT", "12"))
MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", "1200"))

# Context budget. These settings reduce the size of tool results sent to Gemini.
COMPACT_CONTEXT = _flag("COMPACT_CONTEXT", True)
AGENT_MAX_PASSAGE_CHARS = int(os.getenv("AGENT_MAX_PASSAGE_CHARS", "700"))
AGENT_MAX_RESULT_CHARS = int(os.getenv("AGENT_MAX_RESULT_CHARS", "6000"))
AGENT_READ_PART_CHARS = int(os.getenv("AGENT_READ_PART_CHARS", "5000"))
GATE_GRAPH_TOOLS = _flag("GATE_GRAPH_TOOLS", True)

# Once Gemini has seen older tool results, shorten them in subsequent requests.
# The two most recent already-seen results remain complete by default.
HISTORY_COMPACTION = _flag("HISTORY_COMPACTION", True)
HISTORY_KEEP_FULL_RESULTS = int(os.getenv("HISTORY_KEEP_FULL_RESULTS", "2"))
HISTORY_OLD_PASSAGE_CHARS = int(os.getenv("HISTORY_OLD_PASSAGE_CHARS", "200"))

# Streamlit interface palette — warm ivory is the dominant canvas colour.
APP_TITLE = "Fieldnotes | Investigation Desk"
APP_ICON = "◈"
COLORS = {
    "paper": "#F1E7D7",          # Dominant warm ivory page background
    "surface": "#F8F2E8",        # Soft cream for cards and controls
    "surface_alt": "#E9DDCC",    # Warm sand for sidebar and secondary panels
    "terracotta": "#A9533A",     # Primary actions; readable with warm-white text
    "terracotta_dark": "#753A29",
    "ink": "#302920",            # Main text
    "muted": "#655A4E",          # Secondary text with strong contrast
    "line": "#D2C3B0",
    "sage": "#52634B",
}

if SEARCH_MODE not in {"vector", "hybrid"}:
    raise ValueError("SEARCH_MODE must be either 'vector' or 'hybrid'.")

if not 0 <= CHUNK_OVERLAP < CHUNK_SIZE:
    raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")

if EMBEDDING_DEVICE not in {"auto", "cpu", "cuda"}:
    raise ValueError("EMBEDDING_DEVICE must be 'auto', 'cpu', or 'cuda'.")

for _name in (
    "MAX_AGENT_STEPS",
    "MAX_TOOL_CALLS",
    "MAX_DOCUMENTS_IN_CONTEXT",
    "TOP_K",
    "AGENT_MAX_PASSAGE_CHARS",
    "AGENT_MAX_RESULT_CHARS",
    "AGENT_READ_PART_CHARS",
):
    if globals()[_name] < 1:
        raise ValueError(f"{_name} must be at least 1.")

if HISTORY_KEEP_FULL_RESULTS < 0 or HISTORY_OLD_PASSAGE_CHARS < 1:
    raise ValueError(
        "HISTORY_KEEP_FULL_RESULTS must be 0 or more and "
        "HISTORY_OLD_PASSAGE_CHARS must be at least 1."
    )
