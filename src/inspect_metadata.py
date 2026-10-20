
import json
from pathlib import Path

from metadata import create_metadata, validate_metadata


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

SAMPLES_PER_SOURCE = 3


def main():
    chunk_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))

    if not chunk_files:
        raise FileNotFoundError(
            f"No chunk JSON files found in {CHUNKS_DIR}"
        )

    total_inspected = 0
    total_errors = 0

    for chunk_file in chunk_files:
        with chunk_file.open("r", encoding="utf-8") as file:
            chunks = json.load(file)

        if not isinstance(chunks, list):
            print(f"\nSKIP: {chunk_file.name} is not a JSON list.")
            continue

        # Select the first few chunks from each source.
        samples = chunks[:SAMPLES_PER_SOURCE]

        print("\n" + "=" * 75)
        print(f"Source file: {chunk_file.name}")
        print(f"Total chunks in source: {len(chunks)}")
        print(f"Samples inspected: {len(samples)}")
        print("=" * 75)

        for chunk in samples:
            metadata = create_metadata(chunk)
            errors = validate_metadata(metadata)

            total_inspected += 1
            total_errors += len(errors)

            print(f"\nChunk ID: {metadata.get('chunk_id')}")
            print(f"PDF page: {metadata.get('pdf_page')}")
            print(f"Content type: {metadata['content_type']}")
            print(f"Machine context: {metadata['machine_context']}")
            print(f"Topic: {metadata['topic']}")
            print(f"Evidence type: {metadata['evidence_type']}")
            print(
                "Classification status: "
                f"{metadata['classification_status']}"
            )

            text = metadata.get("text", "")
            preview = " ".join(text.split())[:350]
            print(f"Text preview: {preview}")

            if errors:
                print("Validation: FAIL")
                for error in errors:
                    print(f"  - {error}")
            else:
                print("Validation: PASS")

    print("\n" + "=" * 75)
    print("METADATA INSPECTION SUMMARY")
    print("=" * 75)
    print(f"Chunks inspected: {total_inspected}")
    print(f"Validation errors: {total_errors}")

    if total_errors:
        print("Result: REVIEW REQUIRED")
    else:
        print("Result: ALL SAMPLED RECORDS PASS SCHEMA VALIDATION")


if __name__ == "__main__":
    main()
