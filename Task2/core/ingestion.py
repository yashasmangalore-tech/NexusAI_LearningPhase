"""Load and prepare the official MultiHop-RAG corpus and question set."""

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import config

DOCUMENT_FILES = ("corpus.json", "corpus.jsonl", "corpus.ndjson")
QUESTION_FILES = ("MultiHopRAG.json", "MultiHopRAG.jsonl", "questions.json", "questions.jsonl")
TEXT_FIELDS = ("body", "text", "content", "article", "passage")
WRAPPER_KEYS = ("data", "documents", "corpus", "records", "items")


def _read_records(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            return [dict(row) for row in csv.DictReader(file)]

    if suffix in {".jsonl", ".ndjson"}:
        records = []
        with path.open("r", encoding="utf-8-sig") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number} of {path.name}: {exc}") from exc
                if isinstance(record, dict):
                    records.append(record)
        return records

    with path.open("r", encoding="utf-8-sig") as file:
        payload = json.load(file)

    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if isinstance(payload, dict):
        for key in WRAPPER_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]

    raise ValueError(f"Unsupported dataset structure in {path.name}.")


def _find_dataset_file(directory: Path, candidates: Iterable[str], label: str) -> Path:
    for filename in candidates:
        path = directory / filename
        if path.is_file():
            return path

    available = ", ".join(candidates)
    raise FileNotFoundError(
        f"Could not find the {label} file in '{directory}'. Expected one of: {available}. "
        "Download the official MultiHop-RAG files and place them in the configured data directory."
    )


def _first_value(record: dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and str(value).strip():
            return value
    return default


def _stable_document_id(record: dict[str, Any], index: int, title: str, text: str) -> str:
    raw_id = _first_value(record, ("doc_id", "document_id", "id", "_id"))
    if raw_id:
        return str(raw_id).strip()

    fingerprint = hashlib.sha1(f"{title}\n{text}".encode("utf-8")).hexdigest()[:10]
    return f"doc_{index:04d}_{fingerprint}"


def normalise_document(record: dict[str, Any], index: int) -> dict[str, Any]:
    text = _first_value(record, TEXT_FIELDS)
    if isinstance(text, (dict, list)):
        text = json.dumps(text, ensure_ascii=False)
    text = re.sub(r"\s+", " ", str(text)).strip()

    if not text:
        raise ValueError(f"Document at position {index} has no usable text field.")

    title = str(_first_value(record, ("title", "name"), f"Untitled document {index}")).strip()
    doc_id = _stable_document_id(record, index, title, text)

    metadata = {
        "author": str(_first_value(record, ("author",))),
        "source": str(_first_value(record, ("source", "publisher", "publication"))),
        "published_at": str(_first_value(record, ("published_at", "publication_date", "date"))),
        "category": str(_first_value(record, ("category", "section", "topic"))),
        "url": str(_first_value(record, ("url", "source_url", "link"))),
    }

    return {
        "doc_id": doc_id,
        "title": title,
        "text": text,
        "metadata": metadata,
    }


def load_documents(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    directory = Path(data_dir or config.DATA_DIR).expanduser().resolve()
    corpus_path = _find_dataset_file(directory, DOCUMENT_FILES, "corpus")
    records = _read_records(corpus_path)

    documents = []
    seen_ids = set()
    for index, record in enumerate(records, start=1):
        document = normalise_document(record, index)
        if document["doc_id"] in seen_ids:
            raise ValueError(f"Duplicate document ID found: {document['doc_id']}")
        seen_ids.add(document["doc_id"])
        documents.append(document)

    if not documents:
        raise ValueError(f"No usable documents were found in {corpus_path}.")

    return documents


def split_text(text: str, chunk_size: int | None = None, overlap: int | None = None) -> list[str]:
    size = chunk_size or config.CHUNK_SIZE
    overlap_size = config.CHUNK_OVERLAP if overlap is None else overlap

    if size <= 0 or overlap_size < 0 or overlap_size >= size:
        raise ValueError("Chunk size must be positive and overlap must be between 0 and chunk size.")

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + size, text_length)
        if end < text_length:
            minimum_break = start + int(size * 0.65)
            candidates = [
                text.rfind(". ", minimum_break, end),
                text.rfind("; ", minimum_break, end),
                text.rfind(", ", minimum_break, end),
                text.rfind(" ", minimum_break, end),
            ]
            boundary = max(candidates)
            if boundary > start:
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_length:
            break
        start = max(start + 1, end - overlap_size)

    return chunks


def make_chunks(
    documents: list[dict[str, Any]],
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[dict[str, Any]]:
    chunks = []

    for document in documents:
        pieces = split_text(document["text"], chunk_size, overlap)
        for index, piece in enumerate(pieces):
            metadata = dict(document["metadata"])
            chunks.append({
                "chunk_id": f"{document['doc_id']}_c{index}",
                "doc_id": document["doc_id"],
                "title": document["title"],
                "chunk_index": index,
                "text": piece,
                "embed_text": f"{document['title']}. {piece}",
                "metadata": metadata,
                **metadata,
            })

    return chunks


def load_questions(data_dir: str | Path | None = None) -> list[dict[str, Any]]:
    directory = Path(data_dir or config.DATA_DIR).expanduser().resolve()
    questions_path = _find_dataset_file(directory, QUESTION_FILES, "question set")
    records = _read_records(questions_path)
    questions = []

    for index, record in enumerate(records, start=1):
        query = str(_first_value(record, ("query", "question"))).strip()
        if not query:
            continue

        evidence = _first_value(record, ("evidence_list", "evidence", "supporting_documents"), [])
        if isinstance(evidence, str):
            evidence = [evidence]
        elif not isinstance(evidence, list):
            evidence = []

        questions.append({
            "question_id": str(_first_value(record, ("question_id", "id"), f"Q{index:04d}")),
            "question": query,
            "answer": str(_first_value(record, ("answer", "gold_answer"))),
            "question_type": str(_first_value(record, ("question_type", "type"))),
            "evidence_list": [str(item) for item in evidence],
        })

    return questions


def load_dataset(data_dir: str | Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    return load_documents(data_dir), load_questions(data_dir)


if __name__ == "__main__":
    documents = load_documents()
    chunks = make_chunks(documents)
    questions = load_questions()
    print(f"Documents loaded: {len(documents)}")
    print(f"Chunks created:   {len(chunks)}")
    print(f"Questions loaded: {len(questions)}")
    print(f"Data directory:   {Path(config.DATA_DIR).resolve()}")
