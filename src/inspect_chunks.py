
from pathlib import Path
import json
import statistics


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"


def main():
    chunk_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))

    if not chunk_files:
        print(f"No chunk files found in: {CHUNKS_DIR}")
        return

    all_chunks = []
    empty_chunks = []
    short_chunks = []
    duplicate_ids = []
    seen_ids = set()

    for file_path in chunk_files:
        chunks = json.loads(file_path.read_text(encoding="utf-8"))

        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            text = chunk.get("text", "")

            if not isinstance(text, str) or not text.strip():
                empty_chunks.append(chunk_id or "UNKNOWN")
                continue

            if len(text.strip()) < 100:
                short_chunks.append((chunk_id, len(text.strip())))

            if chunk_id in seen_ids:
                duplicate_ids.append(chunk_id)
            else:
                seen_ids.add(chunk_id)

            all_chunks.append(chunk)

    lengths = [len(chunk["text"].strip()) for chunk in all_chunks]

    print("=" * 60)
    print("DIAGNOSTIC AGENT - CHUNK QUALITY INSPECTION")
    print("=" * 60)

    print(f"Chunk files inspected: {len(chunk_files)}")
    print(f"Non-empty chunks: {len(all_chunks)}")

    if lengths:
        print(f"Shortest chunk: {min(lengths)} characters")
        print(f"Longest chunk: {max(lengths)} characters")
        print(f"Average length: {statistics.mean(lengths):.1f}")
        print(f"Median length: {statistics.median(lengths):.1f}")

    print(f"\nEmpty chunks: {len(empty_chunks)}")
    print(f"Chunks under 100 characters: {len(short_chunks)}")
    print(f"Duplicate chunk IDs: {len(duplicate_ids)}")

    if short_chunks:
        print("\nShort chunk examples:")
        for chunk_id, length in short_chunks[:10]:
            print(f"  {chunk_id}: {length} characters")

    if duplicate_ids:
        print("\nDuplicate ID examples:")
        for chunk_id in duplicate_ids[:10]:
            print(f"  {chunk_id}")

    print("\nInspection complete. No files were modified.")


if __name__ == "__main__":
    main()
