
import json
from pathlib import Path

import chromadb
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMBEDDINGS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "embeddings" / "embeddings.npy"
)
RECORDS_PATH = (
    PROJECT_ROOT / "data" / "processed" / "embeddings" / "records.json"
)
INFO_PATH = (
    PROJECT_ROOT / "data" / "processed" / "embeddings" / "index_info.json"
)

CHROMA_PATH = PROJECT_ROOT / "data" / "processed" / "chroma"
COLLECTION_NAME = "ring_spinning_technical_evidence"

BATCH_SIZE = 100


def main():
    print("Loading existing embeddings and records...")

    embeddings = np.load(EMBEDDINGS_PATH)
    records = json.loads(RECORDS_PATH.read_text(encoding="utf-8"))
    index_info = json.loads(INFO_PATH.read_text(encoding="utf-8"))

    if len(embeddings) != len(records):
        raise ValueError(
            f"Embedding count ({len(embeddings)}) does not match "
            f"record count ({len(records)})."
        )

    if embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional matrix.")

    if embeddings.shape[1] != index_info["embedding_dimension"]:
        raise ValueError("Embedding dimensions do not match index_info.json.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain non-finite values.")

    if not index_info.get("normalized", False):
        raise ValueError(
            "Expected normalized embeddings; review index configuration."
        )

    if len({record["chunk_id"] for record in records}) != len(records):
        raise ValueError("Duplicate chunk IDs found.")

    required_fields = (
        "chunk_id",
        "source_file",
        "source_path",
        "pdf_page",
        "chunk_number",
        "text",
    )

    for position, record in enumerate(records):
        missing = [
            field
            for field in required_fields
            if field not in record or record[field] is None
        ]

        if missing:
            raise ValueError(
                f"Record {position} is missing fields: {missing}"
            )

        if not isinstance(record["text"], str) or not record["text"].strip():
            raise ValueError(f"Record {position} has empty text.")

    print(f"Validated {len(records)} records.")
    print(f"Embedding shape: {embeddings.shape}")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    # Use a separate collection. Never delete the existing NumPy index.
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_count = collection.count()

    if existing_count:
        raise RuntimeError(
            f"Collection already contains {existing_count} records. "
            "Stopping to avoid accidental duplicate or conflicting data. "
            "Inspect the collection before deciding how to update it."
        )

    for start in range(0, len(records), BATCH_SIZE):
        batch_records = records[start : start + BATCH_SIZE]
        batch_embeddings = embeddings[start : start + BATCH_SIZE]

        collection.add(
            ids=[record["chunk_id"] for record in batch_records],
            documents=[record["text"] for record in batch_records],
            embeddings=batch_embeddings.tolist(),
            metadatas=[
                {
                    "source_file": record["source_file"],
                    "source_path": record["source_path"],
                    "pdf_page": int(record["pdf_page"]),
                    "chunk_number": int(record["chunk_number"]),
                }
                for record in batch_records
            ],
        )

        print(
            f"Added {min(start + BATCH_SIZE, len(records))}"
            f"/{len(records)} records."
        )

    final_count = collection.count()

    if final_count != len(records):
        raise RuntimeError(
            f"Expected {len(records)} records, found {final_count}."
        )

    print("\nChroma index created successfully.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Persistent directory: {CHROMA_PATH}")
    print(f"Verified record count: {final_count}")


if __name__ == "__main__":
    main()
