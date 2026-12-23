# CHIE-18 — bloodyqmd Phase 1: SQLite store on bsqlite

## Outcome

`bangedorrunt/bloodyqmd` (`main`) now has the Phase 1 store at commit
`75422a3`:

- **`src/store.blood`** — linear `Store` over `pkg/bsqlite`:
  - schema (`content`, `documents`, `documents_fts`, `llm_cache`,
    `content_vectors`, indexes, `vectors_vec`), WAL/foreign_keys/synchronous/
    cache_size/busy_timeout pragmas, v1→v2 FTS migration with `user_version = 2`
    and three sync triggers (`documents_ai/ad/au`);
  - content/document CRUD (upsert, reactivation clears `deactivated_at`,
    context resolution/refresh, deactivate/purge/delete-inactive, collection
    remove/rename, docid/body reads, `execute_sql`);
  - FTS5/BM25 search: `build_fts5_query` → `qmd.store_fts` parser/renderer,
    `MATCH` for positive phrases, post-filtered negative clauses, BM25 computed
    in Blood from `documents_fts_docsize` varints and per-column token counts
    with FTS5 weight-in-tf semantics and IDF clamp; collection filter and
    context attachment;
  - vectors: `ensure_vector_table`, `insert_embedding`,
    `replace_embeddings_for_hash` (validation + atomic replace),
    `unembedded_docs`, `get_embedding`, `has_vectors`, brute-force cosine
    `search_vec` with per-document dedup, chunk-pos tie-break, deterministic
    sort, `clear_embeddings`, `cleanup_orphaned_vectors`;
  - LLM cache (`cache_get_at`/`cache_set_at`/`cache_key`/`clear_cache`), TTL
    eviction, deterministic ~1% eviction trigger, `vacuum_at` (`VACUUM MAIN`);
  - `stats_with_now`/`stats` (`IndexStats.is_healthy`), `list_collections`,
    `list_files`, `find_similar_files` (`pkg/fuzzy`), `match_files_by_glob`
    (pure glob matcher), `get_document_body`;
  - `snapshot` (WAL checkpoint + file copy), `verify_snapshot`
    (`PRAGMA integrity_check`), `backup_database_at`/`backup_database` (`.bak-`
    timestamp, prune to 5);
  - `scan_directory` (`std.fs_ops.walk_dir`, `EXCLUDE_DIRS`, glob),
    `count_disk_files`, `ingest_collection` (hash skip/update/add, force,
    deactivation guard, context refresh), `drift_needs_reindex`.
- **`src/store_state.blood`** — pure reference state machine and shared helpers:
  `StoreState` transitions (content/documents/vectors/cache/FTS row set),
  `deactivation_skip`, `glob_valid`/`glob_match`, `cosine_similarity`,
  `encode_f32s`/`decode_f32s`, `is_fresh`, `cache_should_evict`, `ingest_scan`,
  `state_consistent`, `NewDocument`.
- **`src/store_fts.blood`** — pure FTS5 support: unicode61
  (`remove_diacritics=1`) + porter tokenizer ported from bsqlite/SQLite,
  `parse_fts_query`/`render_phrase`/`render_positive`/`render_negative_clauses`,
  `count_phrase_hits`, `bm25_magnitude`, `decode_varints`.
- **Tests** — `store_tests.blood` (17 tests), `store_state_tests.blood` (7),
  `store_fts_tests.blood` (5), `verify/store_model_tests.blood` (15). Store
  tests cover CRUD, FTS triggers/migration, porter/diacritics/prefix/phrase/
  negation, BM25 fixture checked against SQLite FTS5 `bm25()` reference values,
  vector replace/dedup/tie-break/validation, snapshot/verify/overwrite, backup
  prune, cache TTL/eviction/vacuum, cleanup/purge/reactivation/shared content,
  stats/list/glob/fuzzy/execute_sql, ingest add/skip/update/force/guard/prune,
  scan exclusions, context refresh, busy timeout, unembedded docs, vector
  cleanup, collection remove/rename, docid/body slice.
- **`src/verify/store_model.blood`** — `pkg/verify` model of the store protocol
  (two docs, two hashes, one vector slot, one cache key, FTS row set) with
  invariants (content referenced, FTS sync, cleanup keeps referenced/removes
  orphans, purge old-only, invalid vector replace preserves, stale cache
  evicted on get/vacuum, ingest guard), conformance SUT over real
  `qmd.store_state`, `BrokenStoreSut` variants (cleanup removes referenced,
  cache get keeps stale, ingest ignores guard), ten planted-bug `verify.breaks`
  checks, and an honest `Survives` check.
- **Deps** — `package.blood` adds `bsqlite` (caps Clock/Fs/Stdio) and `fuzzy`;
  `cli/package.blood` adds `.Clock` to the `qmd` dep; `package.lock` updated.
- **README** — Phase 1 status, 191 tests, module map, store model description,
  store notes/differences from Rust, updated seams.

Gate results (Blood 0.0.19, Mikasa macOS arm64):

- `blood check` — exit 0 (`ok: check`).
- `blood test` — exit 0 (`listed=0 picked=191 executed=85 passed=191 failed=0
  skipped=0 refused=0 cached=106`).
- `blood lint src cli/src` — exit 0 (`0 lint findings`).
- `blood build` — exit 0 (`ok: built qmd.main -> qmd`); `./qmd --version`
  prints `qmd 1.3.0`.

### Documented differences from Rust qmd v1.3.0

- bsqlite FTS5 lacks `bm25()`, `OR`/`NOT`/`NEAR`, parentheses, column filters,
  and special commands (`'integrity-check'`, `'rebuild'`, `'merge'`); BM25 is
  computed in Blood (validated against SQLite FTS5 reference values), negative
  clauses are post-filtered, and `verify_snapshot` uses `PRAGMA integrity_check`.
- FTS triggers use `INSERT ... SELECT ... FROM content c WHERE c.hash =
  new.hash` instead of a scalar subquery (bsqlite rejects the correlated
  subquery in trigger bodies).
- `PRAGMA temp_store = MEMORY` omitted (bsqlite refuses); `mmap_size` accepted
  but effective 0.
- No sqlite-vec: vectors live in regular `vectors_vec` + `content_vectors` and
  `search_vec` is brute-force cosine in Blood.
- `snapshot` is WAL checkpoint + file copy (no SQLite backup API).
- Cache eviction is deterministic SHA-256-based ~1% (not `fastrand`); vacuum
  cutoff is RFC 3339 (Rust's SQL `datetime('now','-1 day')` uses a space
  separator).
- `find_similar_files` uses `pkg/fuzzy`; glob matching is in Blood.
- `scan_directory` does not implement `.gitignore` awareness yet (documented
  gap for CLI/ingest thread).
- `execute_sql` returns `Vec<Map<str, str>>` (stringified cells) instead of
  `serde_json::Value`.
- `ingest_collection` takes `IngestOptions { prune, force }` instead of two
  positional booleans; `insert_document` takes `NewDocument`.
- `structured_search`/`search_with_queries`/`expand_queries`/rerank are not
  ported (Search phase).

## PR

No PR — direct push to `main` per crew rules. Commit `75422a3` on
`bangedorrunt/bloodyqmd` (`git push -u origin HEAD:refs/heads/main`). A
follow-up commit adds this report under `reports/CHIE-18.md`.

## Needs

None. Phase 1 store is complete and green. Next threads can consume
`qmd.store.Store` from the Search phase (hybrid/query expansion/rerank) and
CLI/MCP; `.gitignore`-aware scanning remains a documented gap for the ingest/CLI
thread.

## Cost

One crew thread (deepseek flash), Phase 1 complete. No external spend; no
network model downloads. Local compute: Blood check/test/lint/build plus one
sqlite3 CLI reference query for BM25 validation.

## Lesson

- bsqlite is a capable pure-Blood SQLite, but its FTS5 surface is narrower than
  stock SQLite: content-bearing `porter unicode61` tables, `MATCH` with quoted
  phrases/prefix/AND, and triggers work; `bm25()`, `NOT`/`OR`/`NEAR`, and
  special commands do not. Computing BM25 in Blood from `docsize` varints plus a
  ported tokenizer is viable and matches SQLite exactly once FTS5's
  weight-in-tf formula (`wtf = weight * tf` in both numerator and denominator)
  is used.
- Trigger bodies in bsqlite reject scalar subqueries; `INSERT ... SELECT ...
  FROM content c WHERE c.hash = new.hash` gives the same FTS rows.
- `PRAGMA` reads need `prepare`/`step`/`column`/`finish` (query_params rejects
  them); DML needs `exec_params`; `PRAGMA temp_store = MEMORY` is refused.
- `Store` as a `linear struct` holding `bsqlite.Database` works cleanly with
  `mut store` methods and `defer Store.close(move store)` in tests; read methods
  still need `mut store` because bsqlite queries take `mut db`.
- Blood's lint is strict: avoid silent `try` discards, empty catch arms,
  `let mut`, manual `for` search loops, needless clones, and 6+ consecutive
  `str` parameters (group into a struct such as `NewDocument`/`IngestOptions`).
