

from pathlib import Path
import json


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = PROJECT_ROOT / "data" / "processed" / "extracted_text"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def is_non_informative_text(text: str) -> bool:
    """Identify obvious page-number and punctuation artifacts."""

    normalized_text = " ".join(text.split()).strip()

    if not normalized_text:
        return True

    # Page number only, such as "147".
    if normalized_text.isdigit():
        return True

    # Punctuation-only content, such as ".....".
    if all(not character.isalnum() for character in normalized_text):
        return True

    # Confirmed non-informative fragments from inspected pages.
    known_artifacts = {
        "105 Notes",
        "Notes 146",
        "147 Notes",
        "18 Rieter . Processing Indian Raw Cotton",
        "19 Rieter . Processing Indian Raw Cotton",
        "15Rieter . Processing of Polyester Fibers",
    }

    if normalized_text in known_artifacts:
        return True

    return False


def split_text(text: str) -> list[str]:
    """Split text into overlapping chunks without crossing page boundaries."""

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))

        # Prefer ending at a word boundary.
        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        next_start = end - CHUNK_OVERLAP

        # Ensure the next chunk always moves forward.
        start = max(next_start, start + 1)

    return chunks


def process_file(input_path: Path) -> list[dict]:
    """Convert extracted pages into searchable text chunks."""

    pages = json.loads(input_path.read_text(encoding="utf-8"))
    all_chunks = []

    for page in pages:
        page_text = page.get("text", "")

        if is_non_informative_text(page_text):
            continue

        page_chunks = split_text(page_text)

        for chunk_number, chunk_text in enumerate(page_chunks, start=1):
            all_chunks.append(
                {
                    "chunk_id": (
                        f"{Path(page['source_file']).stem}"
                        f"_page_{page['pdf_page']}"
                        f"_chunk_{chunk_number}"
                    ),
                    "source_file": page["source_file"],
                    "source_path": page["source_path"],
                    "pdf_page": page["pdf_page"],
                    "chunk_number": chunk_number,
                    "text": chunk_text,
                }
            )

    return all_chunks


def main() -> None:
    """Process all extracted JSON files."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_files = sorted(INPUT_DIR.glob("*.json"))

    if not input_files:
        print(f"No extracted JSON files found in: {INPUT_DIR}")
        return

    total_chunks = 0

    for input_path in input_files:
        try:
            chunks = process_file(input_path)

            output_path = OUTPUT_DIR / f"{input_path.stem}_chunks.json"
            output_path.write_text(
                json.dumps(chunks, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            total_chunks += len(chunks)

            print(
                f"Processed: {input_path.name} | "
                f"Chunks: {len(chunks)} | "
                f"Saved: {output_path.relative_to(PROJECT_ROOT)}"
            )

        except Exception as error:
            print(f"ERROR processing {input_path.name}: {error}")

    print(f"\nJSON files discovered: {len(input_files)}")
    print(f"Total chunks created: {total_chunks}")


if __name__ == "__main__":
    main()
