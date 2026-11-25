from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# =========================================================
# 1. CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHROMA_PATH = PROJECT_ROOT / "data" / "processed" / "chroma"

COLLECTION_NAME = "ring_spinning_technical_evidence"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5

EXPECTED_RECORDS = 413


# =========================================================
# 2. MAIN FUNCTION
# =========================================================

def main():

    # -----------------------------------------------------
    # Load embedding model
    # -----------------------------------------------------

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    # -----------------------------------------------------
    # Connect to ChromaDB
    # -----------------------------------------------------

    print("\nConnecting to persistent Chroma database...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    record_count = collection.count()

    print(f"Collection: {COLLECTION_NAME}")
    print(f"Stored records: {record_count}")

    if record_count != EXPECTED_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_RECORDS} records, "
            f"but found {record_count}."
        )

    # -----------------------------------------------------
    # Define retrieval query
    # -----------------------------------------------------

    query = (
        "What causes frequent yarn end breaks on a ring "
        "spinning machine, and which components should be inspected?"
    )

    print(f"\nQuery: {query}")
    print(f"\nRetrieving top {TOP_K} results...\n")

    # -----------------------------------------------------
    # Generate query embedding
    # -----------------------------------------------------

    query_embedding = model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    # -----------------------------------------------------
    # Query ChromaDB
    # -----------------------------------------------------

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, record_count),
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    # -----------------------------------------------------
    # Validate ChromaDB response
    # -----------------------------------------------------

    print("\n========== CHROMA DEBUG ==========")

    print("Results type:", type(results))
    print("Results:", repr(results)[:1000])

    print("=================================\n")

    if results is None:
        raise RuntimeError(
            "ChromaDB returned None instead of a query response."
        )

    if not isinstance(results, dict):
        raise TypeError(
            f"Expected a dictionary, received {type(results)}."
        )

    required_keys = [
        "ids",
        "documents",
        "metadatas",
        "distances",
    ]

    for key in required_keys:

        if key not in results:
            raise RuntimeError(
                f"ChromaDB response is missing '{key}'."
            )

        if not isinstance(results[key], list):
            raise TypeError(
                f"Expected '{key}' to contain a list."
            )

        if not results[key]:
            raise RuntimeError(
                f"ChromaDB returned an empty '{key}' result."
            )

    # -----------------------------------------------------
    # Extract retrieved records
    # -----------------------------------------------------

    ids = results["ids"][0]
    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    if not ids:
        raise RuntimeError(
            "No matching records were retrieved."
        )

    if not (
        len(ids)
        == len(documents)
        == len(metadatas)
        == len(distances)
    ):
        raise RuntimeError(
            "The retrieved result fields have different lengths."
        )

    # -----------------------------------------------------
    # Display retrieval results
    # -----------------------------------------------------

    print("\n========== RETRIEVAL RESULTS ==========\n")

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

    # -----------------------------------------------------
    # Structural validation
    # -----------------------------------------------------

    assert len(ids) == min(TOP_K, record_count), (
        "Unexpected number of retrieved results."
    )

    assert len(set(ids)) == len(ids), (
        "Duplicate chunk IDs were returned."
    )

    for document, metadata in zip(documents, metadatas):

        assert isinstance(document, str) and document.strip(), (
            "Empty or invalid document returned."
        )

        assert isinstance(metadata, dict), (
            "Invalid metadata returned."
        )

        assert metadata.get("source_file"), (
            "Source filename is missing."
        )

        assert isinstance(metadata.get("pdf_page"), int), (
            "PDF page metadata is missing or invalid."
        )

    print("\n======================================")
    print("PASS: ChromaDB retrieval test successful.")
    print("PASS: Retrieved documents are not empty.")
    print("PASS: Chunk IDs are unique.")
    print("PASS: Source filenames are available.")
    print("PASS: PDF page metadata is valid.")
    print("======================================")


# =========================================================
# 3. SCRIPT ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
