
# Knowledge Base Schema

## Purpose

Define the source, claim, and relationship records used by
the Evidence-Driven Multimodal Diagnostic Agent.

The knowledge base must preserve source evidence and must not
invent cause-effect or cause-remedy relationships.

## 1. Source Passage

Required fields:
- passage_id: unique, stable identifier
- source_file: original document filename
- source_path: project-relative path
- pdf_page: one-based PDF page number
- content_type: prose, table, figure, formula, or unknown
- extraction_method: text extraction, table extraction, OCR, or manual review
- text: extracted passage content
- review_status: needs_review, verified, or rejected

Optional fields:
- section_title
- table_id
- extraction_notes

## 2. Diagnostic Claim

Required fields:
- claim_id: unique identifier
- claim_text: concise technical statement
- topic: relevant diagnostic or process topic
- machine_context: ring_spinning, rotor_spinning, general, or unknown
- supporting_passage_ids: one or more source passage IDs
- verification_status: needs_review, verified, or rejected

A claim must retain its supporting source passages.
Generated claims must not automatically be marked verified.

## 3. Diagnostic Relationship

Required fields:
- relationship_id: unique identifier
- relationship_type: cause, contributes_to, associated_with, or corrective_action
- source_claim_ids: claim IDs supporting the relationship
- supporting_passage_ids: source passages that support the relationship
- verification_status: needs_review, verified, or rejected

Optional fields:
- target_claim_ids
- limitations
- reviewer_notes

A corrective-action relationship must not be considered verified
unless the source or qualified review supports that specific action
for the relevant condition.

## 4. Validation Rules

1. Source references must resolve to existing source records.
2. PDF page numbers must be valid for the source document.
3. Empty passages cannot enter the retrieval index.
4. Unknown machine context must remain unknown until supported.
5. Table relationships must not be inferred from text proximity alone.
6. Unverified relationships must not be presented as confirmed facts.
7. Every retrieved technical claim must retain its provenance.
8. Original source files must remain unchanged.

## 5. Retrieval Policy

Semantic similarity is a retrieval signal, not proof of causation.

Retrieve relevant source passages first. Use only verified
relationships for confirmed cause-remedy recommendations.
When evidence is incomplete or ambiguous, report the limitation
and request additional diagnostic information where appropriate.
