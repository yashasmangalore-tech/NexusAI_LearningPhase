"""Application entry point for the Fieldnotes investigation agent."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

import config
from agent.agent import InvestigationAgent
from agent.tools import InvestigationTools
from core.ingestion import load_documents, make_chunks
from core.relationships import RelationshipGraph
from core.retrieval import HybridRetriever


def build_system() -> dict[str, Any]:
    documents = load_documents()
    chunks = make_chunks(documents)
    retriever = HybridRetriever(chunks)
    graph = RelationshipGraph.load()

    return {
        "documents": documents,
        "chunks": chunks,
        "retriever": retriever,
        "graph": graph,
        "embedder": retriever.embedder,
    }


def run_investigation(question: str, system: dict[str, Any]) -> dict[str, Any]:
    tools = InvestigationTools(
        retriever=system["retriever"],
        documents=system["documents"],
        relationship_graph=system["graph"],
    )
    agent = InvestigationAgent(tools)
    result = agent.run(question)

    document_map = {str(doc["doc_id"]): doc for doc in system["documents"]}

    def source_records(doc_ids: list[str]) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": doc_id,
                "title": document_map[doc_id]["title"],
                "metadata": document_map[doc_id].get("metadata", {}),
            }
            for doc_id in doc_ids
            if doc_id in document_map
        ]

    cited_ids = result.get("citations") or []
    retrieved_ids = sorted(tools.citation_source_ids)
    result["sources"] = source_records(cited_ids)
    result["retrieved_sources"] = source_records(
        [doc_id for doc_id in retrieved_ids if doc_id not in set(cited_ids)]
    )
    result["retrieved_source_ids"] = retrieved_ids
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Fieldnotes multi-hop investigation agent")
    parser.add_argument("--question", help="Investigation question to run")
    parser.add_argument("--check", action="store_true", help="Load the dataset and index, then report system details")
    args = parser.parse_args()

    print("Fieldnotes | Investigation Desk")
    print("Loading the corpus and retrieval index...")
    system = build_system()

    device = system["embedder"].device_summary()
    print(f"Documents: {len(system['documents']):,}")
    print(f"Chunks:    {len(system['chunks']):,}")
    print(f"Device:    {device['device']} ({device['cuda_device']})")

    if args.check:
        print("System check completed.")
        return

    question = args.question or input("\nInvestigation question: ").strip()
    if not question:
        parser.error("Provide --question or enter a question when prompted.")

    print("\nInvestigating...")
    result = run_investigation(question, system)
    print("\n" + result["answer"])

    if result.get("sources"):
        print("\nSources")
        for source in result["sources"]:
            print(f"[D:{source['doc_id']}] {source['title']}")

    print(
        f"\nInvestigation: {result['steps']} steps · "
        f"{result['tool_calls']} tool calls · "
        f"{len(result.get('citations', []))} cited documents"
    )
    if result.get("warning"):
        print(f"Warning: {result['warning']}")


if __name__ == "__main__":
    main()
