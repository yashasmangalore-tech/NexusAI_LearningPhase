# NexusAI — Fieldnotes Investigation Desk

NexusAI is a multi-hop research assistant that investigates questions across the **MultiHop-RAG** document corpus. Its Streamlit interface, **Fieldnotes**, lets a user ask a question, follow connections between information in different articles, and review the documents cited in the final answer.

The system works with the local dataset supplied for the project. It does **not** search the live internet.

## Demo Video

**Google Drive:** [DEMO VIDEO](https://drive.google.com/file/d/1siAYs8iNRgJh1xDEJxlJcJ1bZJOC2jgT/view?usp=sharing)

## Screenshot of the old UI model

(Was uploaded as a temporary backup when I had hit usage limit on my API key and couldn't upload demo video)

[SCREENSHOT](screenshots/SS.png)

## Main Features

- **Multi-hop investigation:** Breaks a question into searches and follow-up steps across multiple documents.
- **Hybrid retrieval:** Combines semantic vector search with BM25 keyword search, using Reciprocal Rank Fusion (RRF) to combine rankings.
- **Relationship exploration:** Uses a NetworkX relationship graph to help trace connections between people, organisations, events, and other entities recorded in the corpus.
- **Evidence-based answers:** Uses Gemini to reason over retrieved information and provide document citations.
- **Source review:** Displays cited documents and investigation activity in the Fieldnotes interface.
- **JSON export:** Allows an investigation report to be exported for later review.
- **Local indexing:** Stores the ChromaDB index locally so it can be reused between runs.

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| User interface | Streamlit |
| LLM and tool calling | Google Gemini API through its OpenAI-compatible endpoint |
| Text embeddings | Sentence Transformers — `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Keyword retrieval | BM25 (`rank-bm25`) |
| Ranking fusion | Reciprocal Rank Fusion (RRF) |
| Relationship graph | NetworkX |
| Configuration | `python-dotenv` |

## How It Works

1. **Load the corpus:** The ingestion module reads and normalises the supplied MultiHop-RAG documents and question set.
2. **Prepare the documents:** Documents are divided into searchable chunks and converted into embeddings using Sentence Transformers.
3. **Retrieve relevant information:** ChromaDB performs semantic vector retrieval, while BM25 finds keyword matches. Hybrid mode combines their rankings using RRF.
4. **Explore relationships:** The agent can use the relationship graph and its investigation tools to follow connections and retrieve additional documents when needed.
5. **Generate the finding:** Gemini calls the available tools over multiple steps, then produces an answer based on the evidence collected.
6. **Review the investigation:** Fieldnotes displays the finding, its sources, and the agent's activity. The report can also be exported as JSON.

## Project Structure

```text
NexusAI-2/
├── agent/                  # Gemini investigation agent, prompts, and tools
├── core/                   # Ingestion, embeddings, retrieval, and relationships
├── data/
│   └── MultiHop-RAG/       # Local dataset files
├── storage/
│   └── chroma/             # Persistent ChromaDB index (generated locally)
├── results/                # Generated outputs, if used
├── app.py                  # Streamlit Fieldnotes interface
├── main.py                 # System setup and command-line entry point
├── config.py               # Paths and model/retrieval settings
├── requirements.txt        # Python dependencies
├── .env.example            # Example environment configuration
└── .env                    # Your local API key and settings (do not commit)
```

## Setup

### 1. Get the dataset in place

Place the supplied MultiHop-RAG dataset in:

```text
data/MultiHop-RAG/
```

The folder should contain the corpus file (`corpus.json`) and question file (`MultiHopRAG.json`). If your dataset is stored elsewhere, update `MULTIHOP_DATA_DIR` in your `.env` file.

### 2. Create and activate a virtual environment

Run these commands in PowerShell from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use the Python executable inside `.venv` directly or adjust the execution policy for your user account according to your institution's guidance.

### 3. Configure the Gemini API key

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your Gemini API key. The following are the main settings; the example file contains additional optional configuration values.

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-4-hydrogen
GEMINI_FALLBACK_MODEL=gemini-helium
MULTIHOP_DATA_DIR=data/MultiHop-RAG
```

Keep the real `.env` file private. **Do not upload it or publish your API key.**

### 4. Check the system

```powershell
python main.py --check
```

This loads the corpus and retrieval index, then reports the number of documents, chunks, and the embedding device.

### 5. Launch Fieldnotes

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal by Streamlit. On the first launch, the embedding model may need to download and the ChromaDB index may need to be created. Later launches can reuse the persistent index.

You can also run an investigation from the command line:

```powershell
python main.py --question "Enter your investigation question here"
```

## Problems Faced and Fixes

| Problem | Fix |
|---|---|
| Missing Python packages caused import errors, including `ModuleNotFoundError` for `dotenv`. | Added the required dependencies to the project requirements and installed them in the active environment. |
| Dataset files were not found when the folder was placed in a different location. | Standardised the dataset location and added the `MULTIHOP_DATA_DIR` setting so the path can be configured. |
| Gemini occasionally returned temporary service errors or became unavailable. | Added retry handling and a fallback model so the agent can attempt another configured Gemini model. |
| Gemini tool calls failed because provider-specific function-call metadata was not preserved. | Preserved the complete assistant tool-call response and matched each tool result to its original tool-call ID. |
| Long investigations could send too much conversation history with repeated requests. | Added history compaction while retaining recent tool results needed for the investigation. |
| Finding and warning panels had poor text/background contrast. | Updated the alert styling to use the Fieldnotes warm-ivory palette with readable charcoal text. |
| The Evidence panel could show zero sources when citations used inconsistent document-ID formatting. | Improved document citation recognition and separated cited sources from other retrieved documents. |
| Multiple tool calls appeared with the same agent step number. | Clarified the activity display: the step number identifies the agent round, so multiple tool calls can legitimately share it. |
| Early answers were repetitive and unnecessarily long. | Refined the agent instructions to favour concise findings, relevant supporting evidence, and citations without repeating the conclusion. |

## Notes and Limitations

- Answers are limited to information available in the local MultiHop-RAG corpus; the application does not browse the live web.
- The Gemini API requires a valid API key and an internet connection.
- Retrieval and citations help make answers traceable, but important conclusions should still be checked against the cited source documents.
- The first run may take longer because the embedding model and local vector index need to be prepared.

## Acknowledgement

This project uses the MultiHop-RAG dataset, Sentence Transformers, ChromaDB, BM25, NetworkX, Streamlit, and Google's Gemini API.
