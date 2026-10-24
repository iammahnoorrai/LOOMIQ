import json
from pathlib import Path

import chromadb
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EMBEDDINGS_DIR = PROJECT_ROOT / "data" / "processed" / "embeddings"
CHROMA_DIR = PROJECT_ROOT / "data" / "processed" / "chroma"

EMBEDDINGS_PATH = EMBEDDINGS_DIR / "embeddings.npy"
RECORDS_PATH = EMBEDDINGS_DIR / "records.json"
INFO_PATH = EMBEDDINGS_DIR / "index_info.json"

COLLECTION_NAME = "ring_spinning_technical_evidence"
BATCH_SIZE = 100
VECTOR_ATOL = 1e-5


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    print("=" * 70)
    print("CHROMADB CONSISTENCY AUDIT - READ ONLY", flush=True)
    print("=" * 70)

    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)

    with RECORDS_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    with INFO_PATH.open("r", encoding="utf-8") as file:
        info = json.load(file)

    require(embeddings.ndim == 2, "FAIL: Embeddings must be a 2D matrix.")
    require(len(records) == embeddings.shape[0],
            "FAIL: Record count does not match embedding count.")
    require(len(records) == info.get("embedding_count"),
            "FAIL: Record count does not match index metadata.")
    require(embeddings.shape[1] == info.get("embedding_dimension"),
            "FAIL: Embedding dimension does not match index metadata.")
    require(bool(np.isfinite(embeddings).all()),
            "FAIL: Embeddings contain NaN or infinite values.")

    expected_ids = [record.get("chunk_id") for record in records]

    require(
        all(isinstance(cid, str) and cid for cid in expected_ids),
        "FAIL: Missing or invalid chunk IDs."
    )
    require(
        len(set(expected_ids)) == len(expected_ids),
        "FAIL: Duplicate chunk IDs in records.json."
    )

    print(f"Embedding matrix: {embeddings.shape}")
    print(f"Expected records: {len(records)}")
    print(f"Embedding model: {info.get('model_name')}")

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    actual_count = collection.count()
    print(f"ChromaDB collection: {COLLECTION_NAME}")
    print(f"Stored records: {actual_count}")

    require(
        actual_count == len(records),
        f"FAIL: ChromaDB has {actual_count} records; "
        f"expected {len(records)}."
    )

    # Fetch every stored ID to detect unexpected as well as missing records.
    all_ids = []
    for offset in range(0, actual_count, BATCH_SIZE):
        result = collection.get(
            limit=BATCH_SIZE,
            offset=offset,
            include=[]
        )
        all_ids.extend(result["ids"])

    require(
        len(all_ids) == actual_count,
        "FAIL: Retrieved ID count differs from collection count."
    )
    require(
        len(set(all_ids)) == len(all_ids),
        "FAIL: Duplicate IDs found while enumerating ChromaDB."
    )

    expected_set = set(expected_ids)
    actual_set = set(all_ids)
    missing_ids = expected_set - actual_set
    unexpected_ids = actual_set - expected_set

    require(
        not missing_ids,
        f"FAIL: Missing IDs: {sorted(missing_ids)[:10]}"
    )
    require(
        not unexpected_ids,
        f"FAIL: Unexpected IDs: {sorted(unexpected_ids)[:10]}"
    )

    print("PASS: ChromaDB IDs match the embedding records.")

    metadata_fields = (
        "source_file",
        "source_path",
        "pdf_page",
        "chunk_number",
    )

    document_mismatches = []
    metadata_mismatches = []
    vector_mismatches = []

    for start in range(0, len(expected_ids), BATCH_SIZE):
        batch_records = records[start:start + BATCH_SIZE]
        batch_ids = expected_ids[start:start + BATCH_SIZE]

        result = collection.get(
            ids=batch_ids,
            include=["documents", "metadatas", "embeddings"],
        )

        stored = {
            chunk_id: {
                "document": result["documents"][i],
                "metadata": result["metadatas"][i],
                "embedding": np.asarray(
                    result["embeddings"][i], dtype=np.float32
                ),
            }
            for i, chunk_id in enumerate(result["ids"])
        }

        for i, record in enumerate(batch_records):
            chunk_id = record["chunk_id"]

            if chunk_id not in stored:
                document_mismatches.append(chunk_id)
                continue

            item = stored[chunk_id]

            if item["document"] != record.get("text"):
                document_mismatches.append(chunk_id)

            for field in metadata_fields:
                if item["metadata"].get(field) != record.get(field):
                    metadata_mismatches.append((chunk_id, field))

            vector = item["embedding"]
            expected_vector = embeddings[start + i]

            if (
                vector.shape != expected_vector.shape
                or not np.allclose(
                    vector, expected_vector, atol=VECTOR_ATOL, rtol=0
                )
            ):
                vector_mismatches.append(chunk_id)

    require(
        not document_mismatches,
        f"FAIL: Document mismatches: {document_mismatches[:10]}"
    )
    print("PASS: ChromaDB documents match records.json.")

    require(
        not metadata_mismatches,
        f"FAIL: Metadata mismatches: {metadata_mismatches[:10]}"
    )
    print("PASS: Source metadata matches records.json.")

    require(
        not vector_mismatches,
        f"FAIL: Vector mismatches: {vector_mismatches[:10]}"
    )
    print("PASS: ChromaDB vectors match embeddings.npy.")

    print("-" * 70)
    print("FINAL STATUS: PASS")
    print("All checked ChromaDB records match the saved embedding artifacts.")
    print("=" * 70)


if __name__ == "__main__":
    main()
