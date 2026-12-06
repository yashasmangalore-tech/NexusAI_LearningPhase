import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def dataset_dir():
    candidates = []
    if os.environ.get("DATA_DIR"):
        candidates.append(Path(os.environ["DATA_DIR"]))
    candidates += [
        BASE_DIR / "data",
        BASE_DIR / "data" / "NexusAI_Task1_Dataset",
        BASE_DIR / "NexusAI_Task1_Dataset",
        BASE_DIR,
    ]
    for folder in candidates:
        if (folder / "metadata.csv").exists():
            return folder
    raise FileNotFoundError(
        "Could not find metadata.csv. Unzip the dataset so that the folder "
        "'data/NexusAI_Task1_Dataset/' sits next to config.py (or set DATA_DIR)."
    )

# CHUNKING
CHUNK_STRATEGY = "document"   # "recursive" | "paragraph" | "document"
CHUNK_SIZE = 500               # characters (recursive only)
CHUNK_OVERLAP = 50             # characters (recursive only)
TITLE_PREFIX = True            # put the document title in front of each chunk when embedding

#RETRIEVAL
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEARCH_MODE = "hybrid"         # "vector" (semantic only) | "hybrid" (semantic + BM25 with RRF)
TOP_K = 5                      # chunks passed to the LLM
RRF_C = 60                     
CANDIDATES = 20                

# ABSTAIN_BELOW: below this the LLM is not even called ("insufficient evidence").
# The other two only label the evidence-strength indicator in the UI.
ABSTAIN_BELOW = 0.20
STRONG_AT = 0.60
MODERATE_AT = 0.40

#LLM
LLM_API_KEY = os.environ.get("LLM_API_KEY") or os.environ.get("GEMINI_API_KEY")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite")
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "1024"))
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
LLM_REASONING_EFFORT = os.environ.get("LLM_REASONING_EFFORT")   
LLM_RETRIES = 4               
# Seconds to wait between questions (keeps you under rate limits)
EVAL_DELAY = 4.0