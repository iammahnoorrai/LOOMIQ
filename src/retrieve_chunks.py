import argparse
import json
from pathlib import Path
try:
    from .rerank_chunks import rerank_chunks
except ImportError:
    from rerank_chunks import rerank_chunks
import numpy as np
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = PROJECT_ROOT / "data" / "processed" / "embeddings"
EMBEDDINGS_PATH = INDEX_DIR / "embeddings.npy"
RECORDS_PATH = INDEX_DIR / "records.json"
INFO_PATH = INDEX_DIR / "index_info.json"


def load_index():
    """Load and validate the saved embeddings and their source records."""
    required_files = [EMBEDDINGS_PATH, RECORDS_PATH, INFO_PATH]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Required index file not found: {path}\n"
                "Run python src/build_embeddings.py first."
            )

    embeddings = np.load(EMBEDDINGS_PATH, allow_pickle=False)

    with RECORDS_PATH.open("r", encoding="utf-8") as file:
        records = json.load(file)

    with INFO_PATH.open("r", encoding="utf-8") as file:
        index_info = json.load(file)

    if embeddings.ndim != 2:
        raise ValueError("Saved embeddings must be a 2D matrix.")

    if len(records) != embeddings.shape[0]:
        raise ValueError(
            "Embedding count does not match the number of source records."
        )

    if embeddings.shape[1] != index_info.get("embedding_dimension"):
        raise ValueError("Embedding dimensions do not match index_info.json.")

    if not index_info.get("normalized"):
        raise ValueError(
            "Embeddings are not marked as normalized; cosine search "
            "requires normalized vectors in this implementation."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError("Saved embeddings contain invalid numeric values.")

    return embeddings, records, index_info



def retrieve_chunks(query, top_k=5, rerank=False, candidate_k=None):
    """Retrieve semantically similar chunks, with optional technical reranking."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer.")

    if candidate_k is not None:
        if (
            not isinstance(candidate_k, int)
            or isinstance(candidate_k, bool)
            or candidate_k < 1
        ):
            raise ValueError("candidate_k must be a positive integer.")

        if candidate_k < top_k:
            raise ValueError("candidate_k must be at least top_k.")

    embeddings, records, index_info = load_index()

    model = SentenceTransformer(index_info["model_name"])

    query_embedding = model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_embedding = np.asarray(query_embedding[0], dtype=np.float32)

    if query_embedding.shape[0] != embeddings.shape[1]:
        raise ValueError(
            "Query embedding dimension does not match the saved index."
        )

    # Both vectors are normalized, so the dot product is cosine similarity.
    scores = embeddings @ query_embedding

    # Retrieve a broader candidate pool when reranking is enabled.
    if rerank:
        pool_size = candidate_k if candidate_k is not None else max(top_k * 3, 15)
    else:
        pool_size = top_k

    pool_size = min(pool_size, len(records))

    ranked_indices = np.argsort(-scores, kind="stable")[:pool_size]

    results = []

    for index in ranked_indices:
        record = records[int(index)]

        results.append({
            "chunk_id": record["chunk_id"],
            "source_file": record.get("source_file", "Unknown"),
            "pdf_page": record.get("pdf_page", "Unknown"),
            "chunk_number": record.get("chunk_number"),
            "similarity": float(scores[index]),
            "text": record["text"],
        })

    if rerank:
        results = rerank_chunks(query.strip(), results)

    return results[:top_k]


def main():
    parser = argparse.ArgumentParser(
        description="Retrieve source passages from the diagnostic agent index."
    )
    parser.add_argument(
        "query",
        help="A natural-language question or symptom description.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of matching chunks to return (default: 5).",
    )

    args = parser.parse_args()
    results = retrieve_chunks(args.query, args.top_k)

    print(f"\nQuery: {args.query}")
    print(f"Results: {len(results)}")
    print("=" * 80)

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Similarity: {result['similarity']:.4f}")
        print(f"Source: {result['source_file']}")
        print(f"PDF page: {result['pdf_page']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print("-" * 80)
        print(result["text"])
        print("=" * 80)


if __name__ == "__main__":
    main()
