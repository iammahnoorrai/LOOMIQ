# Rieter Data Map

## Purpose

This document defines the Rieter technical information selected for the
Evidence-Driven Multimodal Diagnostic Agent.

The purpose is to identify technically relevant content before cleaning,
structuring, chunking, and preparing the information for retrieval.

Only content relevant to ring-spinning processes, yarn quality, process
variables, and useful cause-effect relationships will be retained.

---

## 1. Processing of Indian Raw Cotton

Source file:

`rieter-special-print-processing-indian-raw-cotton-31635-en.pdf`

### Relevant Pages — Indian Raw Cotton

- Pages 7–12
- Page 17

### Information to Retain — Indian Raw Cotton

- Yarn imperfections
- Yarn irregularity (CVm)
- Thin places
- Thick places
- Neps
- Yarn strength
- Yarn hairiness
- Fiber characteristics affecting yarn quality
- Effects of short fibers and fiber properties
- Effects of combing and drafting
- Ring-spinning-related yarn quality relationships

### Project Role — Indian Raw Cotton

Supporting technical knowledge for understanding relationships between
fiber and process characteristics and ring-spun yarn quality.

### Content to Ignore — Indian Raw Cotton

- Mainly rotor-spinning-specific information that does not support
  ring-spinning understanding
- General economic information
- Fabric-related information without diagnostic relevance
- Publication and contact information
- Other content without a useful process or quality relationship

---

## 2. Processing of ALYA Polyester Fibers M and G

Source file:

`rieter-special-print-processing-of-alya-polyester-fibers-m-and-g-15568-en.pdf`

### Relevant Pages — ALYA Polyester

- Pages 5–14

### Information to Retain — ALYA Polyester

- Carding and fiber-processing effects
- Drafting behavior
- Fiber stress
- Roving characteristics
- Roving twist
- Drafting force
- Ring-spinning variables
- Spindle speed
- Yarn irregularity
- Thin places
- Thick places
- Neps
- Yarn strength
- Hairiness
- Relationships between process variables and yarn quality

### Project Role — ALYA Polyester

Supporting knowledge for connecting ring-spinning process parameters with
observable yarn-quality symptoms.

### Content to Ignore — ALYA Polyester

- Less relevant upstream process details without a useful relationship to
  the MVP
- General publication information
- Contact information
- Content without diagnostic or process relevance

---

## 3. Processing of Micro Polyester Fibers

Source file:

`rieter-special-print-processing-of-micro-polyester-fibers-23480-en.pdf`

### Relevant Pages — Micro Polyester

- Pages 8–19

### Information to Retain — Micro Polyester

- Roving twist
- Roving characteristics
- Drafting behavior
- Drafting force
- Fiber bonding
- Spinning triangle
- Spindle speed
- Yarn unevenness
- Thin places
- Thick places
- Neps
- Yarn strength
- Yarn elongation
- Hairiness
- Fiber-binding effects
- Relationships between process variables and yarn-quality characteristics

### Project Role — Micro Polyester

Technical knowledge for developing cause-effect relationships between
spinning-process conditions and yarn-quality symptoms.

### Important Process Relationship — Micro Polyester

Roving characteristics

↓

Drafting behavior

↓

Fiber bonding / spinning triangle

↓

Yarn unevenness

↓

Thin places / thick places / neps

### Content to Ignore — Micro Polyester

- Publication and contact information
- General information without diagnostic relevance
- Content that does not contribute to understanding ring-spinning
  processes or yarn-quality relationships

---

## 4. Overall Selection Criteria

Rieter content will be retained when it contributes to at least one of the
following:

1. Ring-spinning process understanding
2. Machine or process parameter relationships
3. Yarn-quality symptoms
4. Potential causes of yarn-quality problems
5. Cause-effect relationships between process conditions and symptoms
6. Technical evidence that can support a diagnostic response

Content will be excluded when it is unrelated to the MVP, duplicated,
purely administrative, or provides no useful technical evidence.

---

## 5. Processing Destination

The original Rieter PDFs will remain unchanged in:

`data/raw/rieter/`

Selected and cleaned technical information will be prepared under:

`data/processed/rieter/`

The processed information will later be used for:

- Chunking
- Metadata creation
- Embedding generation
- Vector retrieval
- Evidence-supported diagnosis

---

## 6. Data Processing Workflow

The Rieter sources will follow this workflow:

1. Raw PDFs
2. Inspection
3. Relevance selection
4. Cleaning
5. Structuring
6. Validation
7. Chunking
8. Embeddings
9. Vector database
10. Retrieval
11. Evidence-supported diagnosis
