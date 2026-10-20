
from pathlib import Path
import json


PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = PROJECT_ROOT / "data" / "processed" / "extracted_text"
CHUNKS_DIR = PROJECT_ROOT / "data" / "processed" / "chunks"


def load_json(path: Path):
    """Load a JSON file or return an error message."""
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return None, str(error)


def validate_extracted_pages():
    """Validate extracted-page records and return a source-page index."""
    results = []
    page_index = {}

    if not EXTRACTED_DIR.is_dir():
        return {}, [("Extracted directory", "FAIL", "Directory not found.")]

    files = sorted(EXTRACTED_DIR.glob("*.json"))

    results.append((
        "Extracted directory",
        "PASS" if files else "FAIL",
        f"{len(files)} JSON file(s) found."
    ))

    for path in files:
        records, error = load_json(path)

        if error:
            results.append((path.name, "FAIL", f"Invalid JSON: {error}"))
            continue

        if not isinstance(records, list):
            results.append((path.name, "FAIL", "Expected a JSON list."))
            continue

        file_errors = []
        seen_pages = set()

        for number, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                file_errors.append(f"Record {number} is not an object.")
                continue

            required = {"source_file", "source_path", "pdf_page", "text"}
            missing = required - record.keys()

            if missing:
                file_errors.append(
                    f"Record {number} is missing {sorted(missing)}."
                )
                continue

            source = record["source_file"]
            source_path = record["source_path"]
            page = record["pdf_page"]
            text = record["text"]

            if not isinstance(source, str) or not source.strip():
                file_errors.append(f"Record {number}: invalid source_file.")
                continue

            if not isinstance(source_path, str) or not source_path.strip():
                file_errors.append(f"Record {number}: invalid source_path.")
                continue

            if Path(source).name != path.stem + ".pdf":
                file_errors.append(f"Record {number}: filename mismatch.")
                continue

            if Path(source_path).name != source:
                file_errors.append(f"Record {number}: source path mismatch.")
                continue

            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                file_errors.append(f"Record {number}: invalid page number.")
                continue

            if not isinstance(text, str) or not text.strip():
                file_errors.append(f"Record {number}: empty or invalid text.")
                continue

            key = (source, page)

            if key in page_index or page in seen_pages:
                file_errors.append(f"Record {number}: duplicate source page.")
                continue

            seen_pages.add(page)
            page_index[key] = {
                "source_path": source_path,
                "text": text,
            }

        status = "FAIL" if file_errors else "PASS"
        detail = "; ".join(file_errors) if file_errors else (
            f"{len(records)} valid page record(s)."
        )
        results.append((path.name, status, detail))

    return page_index, results


def validate_chunks(page_index):
    """Validate chunks and check their source-page references."""
    results = []

    if not CHUNKS_DIR.is_dir():
        return [("Chunk directory", "FAIL", "Directory not found.")]

    chunk_files = sorted(CHUNKS_DIR.glob("*_chunks.json"))
    extracted_files = sorted(EXTRACTED_DIR.glob("*.json"))

    expected = {f"{path.stem}_chunks.json" for path in extracted_files}
    actual = {path.name for path in chunk_files}

    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)

    results.append((
        "Chunk files",
        "FAIL" if missing else "PASS",
        f"{len(chunk_files)} file(s) found."
        + (f" Missing: {missing}." if missing else "")
        + (f" Unexpected: {unexpected}." if unexpected else "")
    ))

    if unexpected:
        results[-1] = (
            results[-1][0],
            "WARN" if not missing else "FAIL",
            results[-1][2],
        )

    seen_ids = set()

    for path in chunk_files:
        records, error = load_json(path)

        if error:
            results.append((path.name, "FAIL", f"Invalid JSON: {error}"))
            continue

        if not isinstance(records, list):
            results.append((path.name, "FAIL", "Expected a JSON list."))
            continue

        file_errors = []

        for number, record in enumerate(records, start=1):
            if not isinstance(record, dict):
                file_errors.append(f"Record {number} is not an object.")
                continue

            required = {
                "chunk_id", "source_file", "source_path",
                "pdf_page", "chunk_number", "text"
            }
            missing_fields = required - record.keys()

            if missing_fields:
                file_errors.append(
                    f"Record {number} is missing {sorted(missing_fields)}."
                )
                continue

            chunk_id = record["chunk_id"]
            source = record["source_file"]
            source_path = record["source_path"]
            page = record["pdf_page"]
            chunk_number = record["chunk_number"]
            text = record["text"]

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                file_errors.append(f"Record {number}: invalid chunk ID.")
                continue

            if chunk_id in seen_ids:
                file_errors.append(f"Record {number}: duplicate chunk ID.")
                continue
            seen_ids.add(chunk_id)

            if not isinstance(source, str) or not source.strip():
                file_errors.append(f"Record {number}: invalid source file.")
                continue

            if not isinstance(source_path, str) or not source_path.strip():
                file_errors.append(f"Record {number}: invalid source path.")
                continue

            if isinstance(page, bool) or not isinstance(page, int) or page < 1:
                file_errors.append(f"Record {number}: invalid page number.")
                continue

            if (
                isinstance(chunk_number, bool)
                or not isinstance(chunk_number, int)
                or chunk_number < 1
            ):
                file_errors.append(f"Record {number}: invalid chunk number.")
                continue

            if not isinstance(text, str) or not text.strip():
                file_errors.append(f"Record {number}: empty or invalid text.")
                continue

            key = (source, page)

            if key not in page_index:
                file_errors.append(
                    f"Record {number}: source page not found ({source}, {page})."
                )
            elif page_index[key]["source_path"] != source_path:
                file_errors.append(f"Record {number}: source path mismatch.")

        status = "FAIL" if file_errors else "PASS"
        detail = "; ".join(file_errors) if file_errors else (
            f"{len(records)} valid chunk record(s)."
        )
        results.append((path.name, status, detail))

    return results


def main():
    """Run validation and print individual results."""
    print("=" * 65)
    print("DIAGNOSTIC AGENT - DATA VALIDATION")
    print("=" * 65)

    page_index, page_results = validate_extracted_pages()
    chunk_results = validate_chunks(page_index)
    results = page_results + chunk_results

    print("\nCHECK RESULTS")
    print("-" * 65)

    for name, status, detail in results:
        print(f"[{status}] {name}: {detail}")

    counts = {
        status: sum(result[1] == status for result in results)
        for status in ("PASS", "WARN", "FAIL")
    }

    print("\nSUMMARY")
    print(f"Extracted pages indexed: {len(page_index)}")
    print(f"PASS: {counts['PASS']} | WARN: {counts['WARN']} | FAIL: {counts['FAIL']}")

    if counts["FAIL"]:
        print("FINAL STATUS: FAIL")
    elif counts["WARN"]:
        print("FINAL STATUS: PASS WITH WARNINGS")
    else:
        print("FINAL STATUS: PASS")

    print("=" * 65)


if __name__ == "__main__":
    main()
