import json
from pathlib import Path

import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from .retrieve_chunks import retrieve_chunks
    from .rerank_chunks import rerank_chunks
except ImportError:
    from retrieve_chunks import retrieve_chunks
    from rerank_chunks import rerank_chunks


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = PROJECT_ROOT / "data" / "processed" / "chroma"
INFO_PATH = PROJECT_ROOT / "data" / "processed" / "embeddings" / "index_info.json"

COLLECTION_NAME = "ring_spinning_technical_evidence"
TOP_K = 10

TEST_QUERIES = [
    {
        "question": (
            "What causes frequent yarn end breaks on a ring spinning "
            "machine, and which components should be inspected?"
        ),
        "expected_topics": [
            "yarn break", "ring", "traveler", "spindle", "tension"
        ],
    },
    {
        "question": (
            "What causes excessive yarn hairiness in ring spinning, "
            "and what maintenance checks can help?"
        ),
        "expected_topics": [
            "hairiness", "ring", "traveler", "maintenance"
        ],
    },
    {
        "question": (
            "What should be checked when yarn tension varies between "
            "spindles on a ring spinning machine?"
        ),
        "expected_topics": [
            "tension", "spindle", "ring", "traveler"
        ],
    },
]


def retrieve_from_chroma(question, collection, model):
    """Retrieve top-k chunks from Chroma using the existing embedding model."""
    query_embedding = model.encode(
        question.strip(),
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    if query_embedding.shape[0] != 384:
        raise ValueError("Unexpected query embedding dimension.")

    result = collection.query(
        query_embeddings=[query_embedding.tolist()],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    for chunk_id, document, metadata, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        # Chroma cosine distance = 1 - cosine similarity for normalized vectors.
        similarity = 1.0 - float(distance)

        retrieved.append({
            "chunk_id": chunk_id,
            "source_file": metadata.get("source_file", "Unknown"),
            "pdf_page": metadata.get("pdf_page"),
            "chunk_number": metadata.get("chunk_number"),
            "similarity": similarity,
            "text": document,
        })

    return retrieved


def print_results(title, results, expected_topics):
    print(f"\n--- {title} ---")

    for rank, result in enumerate(results, start=1):
        text_lower = result["text"].lower()
        matched_topics = [
            topic for topic in expected_topics
            if topic.lower() in text_lower
        ]

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Source: {result['source_file']}")
        print(f"PDF page: {result['pdf_page']}")
        print(f"Cosine similarity: {result['similarity']:.4f}")

        if "technical_relevance_score" in result:
            print(
                "Technical relevance score: "
                f"{result['technical_relevance_score']}"
            )

        print(f"Keyword matches: {matched_topics}")
        print(f"Text: {result['text'][:500]}")


def main():
    info = json.loads(INFO_PATH.read_text(encoding="utf-8"))
    model = SentenceTransformer(info["model_name"])

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    if collection.count() != info["embedding_count"]:
        raise RuntimeError(
            "Chroma record count does not match the original index."
        )

    print(f"Chroma collection count: {collection.count()}")
    print(f"Embedding model: {info['model_name']}")

    for number, test_case in enumerate(TEST_QUERIES, start=1):
        question = test_case["question"]
        topics = test_case["expected_topics"]

        print("\n" + "=" * 90)
        print(f"TEST {number}: {question}")
        print("=" * 90)

        numpy_results = retrieve_chunks(question, top_k=TOP_K)
        chroma_results = retrieve_from_chroma(question, collection, model)

        print_results("NUMPY: BASELINE", numpy_results, topics)
        print_results("CHROMA: BASELINE", chroma_results, topics)

        numpy_ids = [item["chunk_id"] for item in numpy_results]
        chroma_ids = [item["chunk_id"] for item in chroma_results]

        overlap = len(set(numpy_ids) & set(chroma_ids))

        print("\n--- RETRIEVAL COMPARISON ---")
        print(f"Matching chunk IDs: {overlap}/{TOP_K}")
        print(f"Same ranking: {numpy_ids == chroma_ids}")

        numpy_reranked = rerank_chunks(question, numpy_results)
        chroma_reranked = rerank_chunks(question, chroma_results)

        print_results("NUMPY: TECHNICAL RERANKING", numpy_reranked, topics)
        print_results("CHROMA: TECHNICAL RERANKING", chroma_reranked, topics)

    print("\n" + "=" * 90)
    print("COMPARISON COMPLETE")
    print(f"Questions evaluated: {len(TEST_QUERIES)}")
    print("Keyword matches are basic lexical checks, not diagnostic accuracy.")
    print("Review source relevance before choosing the production retriever.")


if __name__ == "__main__":
    main()
