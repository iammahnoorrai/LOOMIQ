
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHROMA_PATH = PROJECT_ROOT / "data" / "processed" / "chroma"

COLLECTION_NAME = "ring_spinning_technical_evidence"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 5


def main():
    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Connecting to persistent Chroma database...")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection(name=COLLECTION_NAME)

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Stored records: {collection.count()}")

    if collection.count() != 413:
        raise RuntimeError(
            f"Expected 413 records, found {collection.count()}."
        )

    query = (
        "What causes frequent yarn end breaks on a ring spinning "
        "machine, and which components should be inspected?"
    )

    print(f"\nQuery: {query}")
    print(f"\nTop {TOP_K} retrieved results:\n")

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=TOP_K,
        include=["documents", "metadatas", "distances"],
    )

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for rank, (chunk_id, document, metadata, distance) in enumerate(
        zip(ids, documents, metadatas, distances),
        start=1,
    ):
        print("=" * 70)
        print(f"Rank: {rank}")
        print(f"Chunk ID: {chunk_id}")
        print(f"Source: {metadata.get('source_file')}")
        print(f"PDF page: {metadata.get('pdf_page')}")
        print(f"Chunk number: {metadata.get('chunk_number')}")
        print(f"Cosine distance: {distance:.4f}")
        print(f"Text: {document[:700]}")

    print("\nRetrieval test completed.")

    # Basic structural checks
    assert len(ids) == TOP_K, "Unexpected number of results."
    assert len(set(ids)) == len(ids), "Duplicate chunk IDs returned."

    for document, metadata in zip(documents, metadatas):
        assert document and document.strip(), "Empty document returned."
        assert metadata.get("source_file"), "Source filename is missing."
        assert isinstance(metadata.get("pdf_page"), int), (
            "PDF page metadata is missing or invalid."
        )

    print("PASS: Results include text and valid source/page metadata.")


if __name__ == "__main__":
    main()
