# INTEGRATE PAPERCLIP CONCEPTS INTO QMD

Status: Implemented
Date: 2026-05-04
Deciders: [Human], OpenCode Agent

## Context
We are building a "superbrain" personal knowledge base using `qmd` as the search engine and `llm-wiki` as the orchestration layer. Recent research (GXL blog, 2026-05) demonstrates that `paperclip` successfully indexes abstracts and provides agent-native primitives (`grep`, `cat`, `map`, `sql`).

Our current architecture has gaps:
1. `qmd` lacks a native SQL query primitive, which is useful for agents doing metadata aggregations across the index.
2. `qmd` currently chunks and embeds the entirety of documents indiscriminately, whereas a hierarchical abstract/full-text approach (like Paperclip's) would scale better and improve retrieval context efficiency.

## Decision
We will integrate Paperclip architectural concepts into `qmd`:

1. **Extend `qmd` with SQL Primitives**: Add a `qmd sql` command to the `qmd-cli`. (Note: The `map` primitive belongs in `llm-wiki` using `lambda-RLM`, not in `qmd`).
2. **Hierarchical Document Tiering**: Modify `qmd` to embed a lightweight "Gist" or "Abstract" for semantic search while lazily loading the full text, aligning with ADR-0017 (Hierarchical Memory).

## Consequences

### Positive
- Gives agents powerful metadata processing tools (`sql`) over the local SQLite index.
- Reduces `qmd` vector index bloat and improves retrieval speed.
- Context window efficiency is improved by returning abstracts instead of full texts for initial semantic searches.

### Trade-offs
- Requires modifying the core `qmd` embedding and retrieval pipeline to support the Abstract vs. Full Text hierarchy.

### Non-Goals
- We will NOT implement a `qmd map` command. Map-Reduce over LLM calls requires complex orchestration (concurrency, retries, tree reconstruction) which belongs in `llm-wiki` via `lambda-RLM` and Resonate.
- We will not migrate away from our SQLite FTS5/vector stack in `qmd`; we are augmenting it, not replacing it.
- We will not handle arXiv or biomedical PDF ingestion in `qmd`; that is relegated to the `llm-wiki` pipeline.

## Implementation Plan

MANDATORY: use test driven development

- **Affected paths**: `qmd-cli/src/main.rs`, `qmd-cli/src/sql.rs`, `qmd/src/embed.rs`, `qmd/src/store.rs`
- **Steps**:
  1. Add `sql` subcommand to `qmd-cli`.
  2. Implement `qmd sql` to execute raw queries against the `qmd` SQLite database.
  3. Modify `qmd` embedding pipeline to support abstract-only indexing.

## Verification Criteria
- [ ] `qmd sql` command exists and can query the `llm_cache` or `documents` tables.
- [ ] `qmd` embedding pipeline can index abstracts separate from full text.
- [ ] All new implementation files contain the governed-by ADR link.

## Code ↔ ADR Linking
All files implementing this ADR must have:
```rust
// governed-by: docs/decisions/0002-integrate-paperclip-arxiv-concepts.md
```
