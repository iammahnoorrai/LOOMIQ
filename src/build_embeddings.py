
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "embeddings"

# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 32


def load_chunks():
    """Load and validate chunk records from all processed JSON files."""
    chunk_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))

    if not chunk_files:
        raise FileNotFoundError(
            f"No chunk JSON files found in: {CHUNKS_DIR}"
        )

    records = []
    seen_ids = set()
    skipped_empty = 0

    for file_path in chunk_files:
        with file_path.open("r", encoding="utf-8") as file:
            file_records = json.load(file)

        if not isinstance(file_records, list):
            raise ValueError(
                f"Expected a JSON list in {file_path.name}"
            )

        for record in file_records:
            if not isinstance(record, dict):
                raise ValueError(
                    f"Invalid chunk record in {file_path.name}"
                )

            chunk_id = record.get("chunk_id")
            chunk_text = record.get("text")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise ValueError(
                    f"Missing or invalid chunk_id in {file_path.name}"
                )

            if chunk_id in seen_ids:
                raise ValueError(
                    f"Duplicate chunk ID found: {chunk_id}"
                )

            seen_ids.add(chunk_id)

            if not isinstance(chunk_text, str) or not chunk_text.strip():
                skipped_empty += 1
                continue

            # Preserve original text and source metadata.
            records.append(record)

    if not records:
        raise ValueError("No non-empty chunks are available to embed.")

    print(f"Chunk files found: {len(chunk_files)}")
    print(f"Usable chunks: {len(records)}")
    print(f"Empty chunks skipped: {skipped_empty}")

    return records


def build_embeddings():
    """Generate normalized embeddings and save them with source records."""
    records = load_chunks()

    texts = [record["text"] for record in records]

    print(f"\nLoading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME)

    print("\nGenerating embeddings...")
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2:
        raise ValueError("Expected a two-dimensional embedding matrix.")

    if embeddings.shape[0] != len(records):
        raise ValueError("Embedding count does not match chunk count.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numeric values.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    embeddings_path = OUTPUT_DIR / "embeddings.npy"
    records_path = OUTPUT_DIR / "records.json"
    info_path = OUTPUT_DIR / "index_info.json"

    np.save(embeddings_path, embeddings)

    with records_path.open("w", encoding="utf-8") as file:
        json.dump(records, file, ensure_ascii=False, indent=2)

    index_info = {
        "model_name": MODEL_NAME,
        "embedding_dimension": int(embeddings.shape[1]),
        "embedding_count": int(embeddings.shape[0]),
        "normalized": True,
        "similarity_metric": "cosine_similarity",
    }

    with info_path.open("w", encoding="utf-8") as file:
        json.dump(index_info, file, indent=2)

    print("\nEmbedding index created successfully.")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Embedding file: {embeddings_path}")
    print(f"Records file: {records_path}")
    print(f"Index information: {info_path}")


if __name__ == "__main__":
    build_embeddings()
