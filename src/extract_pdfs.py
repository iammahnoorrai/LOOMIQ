
from pathlib import Path
import json

from pypdf import PdfReader


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "extracted_text"


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract text from a PDF while preserving page-level source metadata."""

    reader = PdfReader(str(pdf_path))
    extracted_pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if not text.strip():
            continue

        extracted_pages.append(
            {
                "source_file": pdf_path.name,
                "source_path": str(pdf_path.relative_to(PROJECT_ROOT)),
                "pdf_page": page_number,
                "text": text.strip(),
            }
        )

    return extracted_pages


def main() -> None:
    """Extract text from every PDF under data/raw."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(RAW_DATA_DIR.rglob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in: {RAW_DATA_DIR}")
        return

    total_pages = 0

    for pdf_path in pdf_files:
        try:
            pages = extract_pdf(pdf_path)

            output_path = OUTPUT_DIR / f"{pdf_path.stem}.json"
            output_path.write_text(
                json.dumps(pages, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            total_pages += len(pages)

            print(
                f"Processed: {pdf_path.name} | "
                f"Extracted pages: {len(pages)} | "
                f"Saved: {output_path.relative_to(PROJECT_ROOT)}"
            )

        except Exception as error:
            print(f"ERROR processing {pdf_path.name}: {error}")

    print(f"\nPDF files discovered: {len(pdf_files)}")
    print(f"Pages with extractable text: {total_pages}")


if __name__ == "__main__":
    main()
