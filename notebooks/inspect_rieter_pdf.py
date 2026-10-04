from pathlib import Path
from pypdf import PdfReader

file_path = Path(
    r"data/raw/rieter/rieter-special-print-processing-of-micro-polyester-fibers-23480-en.pdf"
)

reader = PdfReader(file_path)

print("File:", file_path.name)
print("Number of pages:", len(reader.pages))

for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text()

    print("\n" + "=" * 70)
    print(f"PAGE {page_number}")
    print("=" * 70)

    if text:
        print(text[:3000])
    else:
        print("[No extractable text found on this page]")

print("\nPDF inspection completed.")
