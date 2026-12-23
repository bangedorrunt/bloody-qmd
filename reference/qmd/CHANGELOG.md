# Changelog

All notable changes to this project will be documented in this file.

## [1.3.0] - 2026-11-23

### Performance

- **Scoped GGUF model cache (`qmd::model`, ADR-0003):** added canonical-path `MODEL_CACHE` (`Weak`-by-default + pin-counted `ModelCacheGuard` via `pin_model_cache()` / `clear_model_cache()`), cached loaders (`load_gguf_cached`, `get_cached_{embed,generate,rerank}`), and wired `pin_model_cache()` into `qmd query`, `qmd mcp`, and `qmd mcp --http` so servers and multi-stage queries reuse models across calls while releasing `ggml-metal` allocations cleanly before process exit (preventing `SIGABRT`).
- **Fast index & SQLite read paths (`qmd::store`):** added `Store::has_vectors()` to skip vector/HyDE work on unembedded indexes, checked `PRAGMA journal_mode` before re-setting WAL, applied read performance PRAGMAs (`foreign_keys=ON`, `synchronous=NORMAL`, `temp_store=MEMORY`, `cache_size=-16384`, best-effort `mmap_size=268435456`), and fast-pathed schema init when `user_version >= 2`.
- **Single-context reranking:** reused one `LlamaContext` and `LlamaBatch` (`clear_kv_cache` / `batch.clear`) across candidates in `RerankEngine::rerank`.

### Documentation

- Updated ADR-0003 (`Status: Accepted`) and `README.md` (XDG cache path, preset model names, 768-dim EmbeddingGemma defaults, and scoped caching notes).

## [1.2.1] - 2026-11-23

### Fixed

- **macOS model cache path drift:** `ModelManager::new()` (`qmd pull` and `qmd models *`) now resolves via `config::model_cache_path()` (`$LLM_CACHE_DIR` → `$XDG_CACHE_HOME/qmd/models` → `~/.cache/qmd/models`) instead of `dirs::cache_dir()` (`~/Library/Caches/qmd/models/` on macOS).
- Hardened `config::{cache_dir, config_dir, model_cache_path, model_cache_dir, db_path}` and `qmd snapshot` to treat empty or blank XDG/override environment variables as unset and return a typed `Error::Config` when `$HOME` cannot be resolved.

## [1.2.0] - 2026-11-23

### Added

- **Tier 1 deterministic contextual retrieval:** `prepare_document_chunks`, `DocumentContext`, `PreparedChunk`, and `heading_path_at` in `qmd::chunk` prepend collection/title, document path, collection/folder context, frontmatter `description`/`summary`, and ATX heading breadcrumbs to every chunk (capped at `MAX_CHUNKS_PER_DOC = 256`).
- **Contextual FTS5 schema (v2) and live context sync:** added `documents.context`, upgraded `documents_fts` to `(filepath, title, body, context)` with v1→v2 migration and weighted `bm25(documents_fts, 10.0, 2.0, 1.0, 1.5)`, added `Config::resolve_context`, `Store::refresh_contexts`, and wired `refresh_contexts()` into `ingest_collection` and `qmd context add/remove`.
- **Atomic multi-chunk vector indexing and search:** added `ChunkEmbedding` and `Store::replace_embeddings_for_hash` (validating dimensions inside an `IMMEDIATE` transaction), updated `search_vec` to score all `content_vectors` chunks and deduplicate per `(collection, path)` preserving `chunk_pos`, and wired contextual multi-chunk embedding into `qmd embed`.

### Fixed

- Made `Chunker::split_chars` UTF-8 boundary-safe via `floor_char_boundary` / `ceil_char_boundary` and added `Chunk::char_offset`.
- `Store::cleanup_orphaned_vectors` now deletes orphaned `vectors_vec` entries before pruning `content_vectors`.

## [1.1.1] - 2026-09-08

### Fixed

- **README model table drift:** Rerank model table claimed qwen3-reranker-0.6b-q8_0.gguf
  but actual model is bge-reranker-v2-m3-Q4_K_M.gguf (gpustack/bge-reranker-v2-m3-GGUF).
  Corrected.
- **Model cache path drift on macOS:** qmd pull wrote to ~/Library/Caches/qmd/models/
  but qmd embed looked in ~/.cache/qmd/models/ — models invisible to embed. Unified
  to XDG ~/.cache/qmd/models/ on all platforms (ADR-0019). Already resolved in code
  by XDG_CACHE_HOME=/Users/bangedorrunt/.cache; documentation clarified, no code change.

### Other

- Model cache now consistently at ~/.cache/qmd/models/ on macOS when
  XDG_CACHE_HOME is set (which it is in this environment). No more
  ~/Library/Caches/qmd/models/ vs ~/.cache/qmd/models/ mismatch.

## [1.1.0] - 2026-08-04

### Added

- `qmd index --force` re-inserts every document even when its content hash
  is unchanged, regenerating derived fields (e.g. the gist). Required after
  ingest-logic changes: incremental scans otherwise skip every doc.
  `insert_content` now upserts the gist on hash conflict (`ON CONFLICT(hash)
  DO UPDATE SET abstract`), so a forced re-ingest refreshes gists in place.

- `qmd snapshot [path]` exports a checkpointed, self-contained SQLite snapshot
  of the current index for consumer hosts to atomically swap in. Default path:
  `~/.cache/qmd/index.shared.sqlite`. Runs `PRAGMA wal_checkpoint(TRUNCATE)`
  + SQLite backup API + `PRAGMA integrity_check` verify. See ADR-0004 §5.

- **Backup pruning**: `backup_database` now automatically prunes old `.bak-*`
  files, keeping only the 5 most recent. Prevents unbounded disk accumulation
  from hourly daemon reindexes (~116MB each).

- `qmd embed --timeout <minutes>` overrides the embed session's max duration
  (default 30 min). Use `--timeout 0` to remove the cap. Also configurable via
  `QMD_EMBED_MAX_DURATION_MS` env var (milliseconds). When the cap is reached,
  remaining documents are skipped; re-run `qmd embed` to continue.

### Fixed

- **Gist generation captured YAML frontmatter**: `generate_gist` operated on
  raw file content and only skipped empty/`#` lines, so the first line of
  every frontmatter document (`---`) became the gist. Every OKF wiki doc
  gisted as `"---"`, breaking gist-based relevance triage (ADR-0018 L0/L1).
  The frontmatter block is now stripped; a `description:` frontmatter field
  (OKF) takes precedence, and truncation is char-boundary safe for multibyte
  text. Old gists are refreshed with `qmd index --force`.

- **CLI search results printed no content**: `qmd search`/`query`/`vsearch`
  rendered only `#docid score% path — title`. The human CLI formatter now
  prints each hit's gist plus a query-relevant snippet (~300 chars), and the
  full document body with `--full` (bodies loaded on demand — search only
  attached lightweight fields, so `--full` previously printed nothing).

- **FTS5 dotted version matching**: terms like `2026.4.10` split on dots and
  ANDed together in FTS queries (`"2026"* AND "4"* AND "10"*`), matching the
  `porter unicode61` tokeniser behavior. Previously dots were stripped,
  producing `2026410` which never matched.

- **SQLite busy_timeout**: set `PRAGMA busy_timeout = 120000` (2 min) on every
  connection so concurrent processes queue at batch boundaries instead of
  throwing "database is locked". Override with `QMD_SQLITE_BUSY_TIMEOUT`
  (milliseconds; `0` = fail-fast).

- **FTS trigger setup race**: trigger creation (`documents_ai/ad/au`) is now
  gated behind `PRAGMA user_version` inside a single `IMMEDIATE` transaction.
  Two concurrent opens no longer interleave `DROP` and `CREATE` and crash with
  "trigger already exists".

- **Path verbatim storage**: the Rust port already stores filesystem paths
  verbatim (no `handelize`/slugify step). The original TS bug (mangled paths)
  is pre-emptively absent in the Rust port.

- **BM25 field weights**: confirmed correct — `bm25(documents_fts, 10.0, 1.0, 1.0)`
  correctly weights all 3 FTS columns (filepath 10×, title 1×, body 1×).

- **`qmd get` collection/path resolution**: `qmd get collection/path.md` now
  performs a direct DB lookup before falling back to fuzzy matching. Previously,
  the help text promised `collection/path` support but the code only tried
  hash-prefix lookup (which fails on paths with slashes) and fuzzy match (which
  can't match a superset query against a subset stored path).

### Reference

Ported from [tobi/qmd](https://github.com/tobi/qmd) upstream:
- v2.6.3: dotted version matching, path verbatim storage, busy_timeout,
  concurrent FTS trigger fix, embed maxDuration
- v2.1.0: BM25 field weight corrections (already correct in our port)
- Latest release tag: v2.5.3 (2026-05-29)

## [1.0.8] - 2026-05-05

### Added
- **Suppress llama-cpp stderr spam:** Call `LlamaBackend::void_logs()` after backend init to silence diagnostic output (tensor loads, mmap info, etc.) that pollutes stderr and wastes tokens in agent workflows.

### Changed
- **Dependency updates:** `cargo update` — `h2` 0.4.13→0.4.14, `llama-cpp-2` 0.1.145→0.1.146, `llama-cpp-sys-2` 0.1.145→0.1.146, `rustls` 0.23.39→0.23.40, `tokio` 1.52.1→1.52.2.
- **Fixed `indicatif` version:** `qmd-cli/Cargo.toml` now uses workspace `indicatif` (0.18.3) instead of pinned 0.17.

## [0.1.1] - 2026-05-04

### Added
- **Embedding Progress:** Switched from verbose per-file logging to a compact `indicatif` progress bar for embedding tasks.
- **Hardware-Awareness:** Implemented automatic hardware-based memory estimation to set safe embedding context limits and prevent crashes on resource-constrained devices (e.g., Pi5).
- **Reranker Integration:** Wired `RerankEngine` into the `qmd-cli` search pipeline (`run_deep_search`), enabling cross-encoder reranking for higher quality search results.

### Fixed
- **Memory Regression:** Fixed a critical regression in `qmd embed` that caused `SIGSEGV` when processing large documents. Added token truncation (default: 2048) and attention matrix memory capping to prevent O(N²) allocation errors.
- **Core Stability:** Implemented `LlamaBackend` singleton using `OnceLock` in `qmd/src/model.rs` to prevent segmentation faults caused by multiple initializations.
- **Build & Quality:** Resolved macOS build error (`cstdlib` not found) for `llama-cpp-sys-2` within the Nix development shell by properly exposing the `libcxx` standard library headers. Fixed various `cargo clippy` warnings (`needless_borrow`, `redundant_clone`, `expect_used`, and missing documentation) to ensure a clean build.
- **Engine Architecture:** Updated `EmbeddingEngine`, `GenerationEngine`, and `RerankEngine` to use static backend references, aligning with the new singleton pattern.
- **JSON Output:** Converted various `println!` status and progress messages to `eprintln!` in `qmd-cli/src/main.rs` to ensure `stdout` only contains valid JSON when requested.
