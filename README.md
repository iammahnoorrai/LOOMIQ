# Evidence-Driven Multimodal Diagnostic Agent

Evidence-Driven Multimodal Diagnostic Agent for Ring-Spinning Machinery.

## Knowledge-base ingestion and retrieval

The current document pipeline ingests PDF manuals, extracts searchable text,
splits it into source-linked chunks, embeds the chunks, and persists them in
ChromaDB. The raw PDFs remain the source of truth; processed files are created
under `data/processed/`.

### Pipeline

1. **Add source PDFs.** Place PDF files under `data/raw/`. The extractor searches
   this directory recursively, so files may be organized in subdirectories.
2. **Extract page text.** Run `python src/extract_pdfs.py`. The script uses
   `pypdf` to extract text page by page, skips pages with no extractable text,
   and saves one JSON file per PDF under `data/processed/extracted_text/`.
   Each page record preserves the original filename, project-relative source
   path, one-based PDF page number, and text. Scanned pages that contain no
   extractable text are not OCR-processed by this pipeline.
3. **Create chunks.** Run `python src/chunk_text.py`. It normalizes whitespace,
   filters empty and known non-informative page artifacts, then splits each
   page's text into chunks of up to 1,000 characters with a 150-character
   overlap. Chunks are kept within their source page and include a stable
   `chunk_id`, source filename/path, PDF page, chunk number, and text. Chunk
   JSON files are written to `data/processed/chunks/`.
4. **Validate extracted data and chunks.** Run `python src/validate_data.py`.
   This checks JSON structure, required fields, duplicate pages and chunk IDs,
   and whether chunk source-page references resolve to extracted records.
5. **Generate embeddings.** Run `python src/build_embeddings.py`. It loads the
   chunk JSON records, rejects duplicate IDs and invalid data, and embeds each
   chunk using `sentence-transformers/all-MiniLM-L6-v2` in batches of 32.
   Embeddings are normalized for cosine similarity. The script saves:
   - `data/processed/embeddings/embeddings.npy` — the vector matrix
   - `data/processed/embeddings/records.json` — chunk text and provenance,
     in the same order as the vectors
   - `data/processed/embeddings/index_info.json` — model, dimension, count, and
     similarity configuration
6. **Store vectors in ChromaDB.** Run `python src/build_chroma_index.py`.
   It validates the saved vectors and source records, then adds them in batches
   of 100 to the `ring_spinning_technical_evidence` collection using cosine
   distance. ChromaDB persists its database under `data/processed/chroma/`;
   source metadata (filename, path, page, and chunk number) is stored with each
   vector. The script verifies that the final collection count matches the
   number of records.

### Build commands

Run these commands from the repository root, in order:

```bash
python src/extract_pdfs.py
python src/chunk_text.py
python src/validate_data.py
python src/build_embeddings.py
python src/build_chroma_index.py
```

The Python dependencies used by these stages include `pypdf`,
`sentence-transformers`, `numpy`, and `chromadb`. Install the project's
dependencies in the active Python environment before running the pipeline.

The Chroma index builder deliberately stops if the collection already contains
records, to avoid duplicate or conflicting inserts. Review the existing
collection before rebuilding; do not assume that rerunning the builder updates
or replaces it.

### Retrieving evidence

The application and `python src/retrieve_chunks.py "your question"` currently
retrieve from the saved NumPy embedding matrix: the query is embedded with the
same model, normalized, and ranked by dot product (equivalent to cosine
similarity for these normalized vectors). The result includes the chunk text,
similarity, filename, page, and chunk ID. The Python `retrieve_chunks` function
also supports optional technical phrase reranking; the command-line interface
uses the default semantic ranking.

ChromaDB is built as a persistent vector index separately. Its query path is
exercised by `python src/test_chroma_retrieval.py`, which runs a sample query
and checks that results include source and page metadata. The application
retriever does not currently query ChromaDB directly.

Retrieval returns relevant source passages, not proof of a diagnosis or
cause-and-effect relationship. Verify the source passage and its context before
using it as diagnostic evidence.
