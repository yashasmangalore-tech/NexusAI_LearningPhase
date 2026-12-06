import csv
import re
from functools import lru_cache
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

HEADER_LINE = re.compile(r"^(Document ID|Title|Document Type|Reference Date):", re.I)
SOURCE_BLOCK = re.compile(r"^Sources?( URLs?)?:", re.I)


def clean_body(raw):
    text = raw.replace("\r\n", "\n").strip()
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]

    while blocks and all(HEADER_LINE.match(line.strip()) for line in blocks[0].splitlines()):
        blocks.pop(0)

    for i, block in enumerate(blocks):
        if SOURCE_BLOCK.match(block):
            blocks = blocks[:i]
            break

    body = "\n\n".join(blocks)
    return re.sub(r"[ \t]+", " ", body).strip()

def _find_file(folder, row):
    path = folder / row["filename"]
    if path.exists():
        return path
    matches = sorted((folder / "documents").glob(row["document_id"] + "_*.txt"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Document file for {row['document_id']} not found")

@lru_cache(maxsize=1)
def load_documents():
    folder = config.dataset_dir()
    docs = []
    with open(folder / "metadata.csv", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            raw = _find_file(folder, row).read_text(encoding="utf-8")
            docs.append({
                "doc_id": row["document_id"],
                "title": row["title"],
                "doc_type": row["document_type"],
                "date": row["reference_date"],
                "urls": [u.strip() for u in row["source_urls"].split("|") if u.strip()],
                "body": clean_body(raw),
            })
    return docs

def split_text(body, strategy, size, overlap):
    if strategy == "document":      # the whole document is one chunk
        return [body]
    if strategy == "paragraph":     # one chunk per paragraph
        return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_text(body)

def make_chunks(docs, strategy=None, size=None, overlap=None, title_prefix=None):
    """Split every document. Each chunk keeps its metadata and gets an ID like doc007_c2.
    'text' is what the user sees; 'embed_text' (title + text) is what gets embedded."""
    strategy = strategy or config.CHUNK_STRATEGY
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    title_prefix = config.TITLE_PREFIX if title_prefix is None else title_prefix

    chunks = []
    for doc in docs:
        for i, piece in enumerate(split_text(doc["body"], strategy, size, overlap)):
            chunks.append({
                "chunk_id": f"{doc['doc_id']}_c{i}",
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "doc_type": doc["doc_type"],
                "date": doc["date"],
                "urls": doc["urls"],
                "chunk_index": i,
                "text": piece,
                "embed_text": f"{doc['title']}. {piece}" if title_prefix else piece,
            })
    return chunks

def load_benchmark():
    """The 33 benchmark questions. 'unanswerable' is True when the expected docs are NONE."""
    path = config.dataset_dir() / "benchmark_questions.csv"
    questions = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            expected = [x.strip() for x in row["expected_document_ids"].split(";")
                        if x.strip() and x.strip().upper() != "NONE"]
            questions.append({
                "question_id": row["question_id"],
                "type": row["question_type"],
                "question": row["question"],
                "expected_docs": expected,
                "unanswerable": not expected,
                "reference_answer": row["reference_answer"],
            })
    return questions

if __name__ == "__main__":
    docs = load_documents()
    chunks = make_chunks(docs)
    lengths = [len(c["text"]) for c in chunks]
    print(f"Documents: {len(docs)}")
    print(f"Chunks:    {len(chunks)}  (strategy={config.CHUNK_STRATEGY}, size={config.CHUNK_SIZE}, "
          f"overlap={config.CHUNK_OVERLAP})")
    print(f"Chunk length (characters): min {min(lengths)}, average {sum(lengths) // len(lengths)}, max {max(lengths)}")
    leftovers = [d["doc_id"] for d in docs if "http" in d["body"] or "Source" in d["body"][:20]]
    print("Documents with leftover URLs or source lines:", leftovers or "none")
    sample = chunks[0]
    print("\nSample chunk:", sample["chunk_id"], "|", sample["title"], "|", sample["date"])
    print(sample["text"])