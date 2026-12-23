# bloodyqmd

A pure-Blood port of [qmd](https://github.com/bangedorrunt/qmd) v1.3.0 — a
local-first knowledge-base search engine. No Rust, no C, no FFI: the library,
CLI, verification harness, and (planned) GGUF inference engine are all Blood.

**Status: Phase 2 — LLM drivers, engine interfaces, and hybrid search
orchestration.** The pure core, the SQLite-backed store, the remote LLM drivers
(Ollama and OpenAI-compatible embed/chat, plus a llama.cpp-style `/rerank`
client), the embedding/rerank/generation engine interfaces, and the hybrid
search pipeline (query expansion, RRF fusion, score normalization, rerank
blend, limit, context attachment, and the CLI search/embed flows) are ported
and tested. The CLI is still a version/usage stub; GGUF inference, the full
CLI command surface, and the MCP server land in later phases. The offline gates
(`blood check`, `blood test`, `blood lint`, `blood build`) are green.

## Requirements

- Blood 0.0.19 (`export PATH="$HOME/.blood/bin:$PATH"`).
- No other runtime dependencies. `pkg/yaml`, `pkg/verify`, `pkg/bsqlite`,
  `pkg/fuzzy`, and `pkg/http` are resolved from the Blood package registry
  (cached under `.blood/pkgs/`). `http` carries the network/process caps and
  grants declared in `package.blood`.
- The cached GGUF models under `~/.cache/qmd/models/` are only needed by the
  future inference engine; Phase 0 does not load them.

## Build, test, lint

```bash
export PATH="$HOME/.blood/bin:$PATH"

blood check          # type/ownership/effect check
blood test           # 239 tests (unit, property, model conformance, mutation)
blood lint src cli/src   # 0 findings
blood build          # builds ./qmd
./qmd --version      # qmd 1.3.0
```

`blood test` exits 2 when no test matches a filter; use `blood test --list` to
see test names. The binary is ignored by git (`/qmd`).

CI (`.github/workflows/ci.yml`) installs Blood and clang on `ubuntu-latest`,
runs `blood pkg fetch`, then `blood check`, `blood test`,
`blood lint src cli/src`, and `blood build`.

## Reference source

The Rust source is vendored read-only under `reference/qmd/` at commit
`c4b62b2210edc9317b18014fee623749ee6cc73c` of `bangedorrunt/qmd` (v1.3.0).
`reference/qmd/PINNED_COMMIT` records the SHA; `LICENSE-MIT` and
`LICENSE-APACHE` are kept alongside the source and at the repository root.
Behavior, constants, output strings, and tests are ported from this snapshot;
do not invent new behavior.

## Layout

| Path | Contents |
| --- | --- |
| `workspace.blood` | Workspace members: root library package and `cli`. |
| `package.blood` | Root package `qmd` (library): deps `yaml`, `verify`, `bsqlite`, `fuzzy`; batches `qmd` and `tests`. |
| `cli/package.blood` | Binary package `qmd_cli`, entry `qmd.main`, depends on root `qmd` via `.Path { path: ".." }`. |
| `cli/src/main.blood` | Thin `qmd.main` version/usage stub; later phases wire the full CLI here. |
| `src/lib.blood` | Facade: `VERSION`, `version`, `default_chunker`, virtual paths, `chunk_markdown`, `prepare_chunks`, `gist`, `title`, `format_search_results`, `model_specs`. |
| `src/sha256.blood` | Pure SHA-256 (FIPS 180-4 vectors, streaming). |
| `src/error.blood` | `Error` enum and `config_error`; user-facing messages. |
| `src/config.blood` | XDG paths, env overrides, `ModelPin`, `sha256_file`, `LlmConfig` + simple TOML parser + `apply_env`. |
| `src/path.blood` | `should_exclude`, virtual-path parse/build/resolve, docid detection. |
| `src/document.blood` | `Document`, `SearchResult`, `SearchSource`. |
| `src/collections.blood` | `Collection`, `Config`, context resolution, tilde paths, pure config mutations, YAML parse (`pkg/yaml`) and emitter, `ConfigManager` over `Fs` + `Env`. |
| `src/ingest.blood` | Frontmatter split/field, gist generation/truncation, drift check, title extraction, content hash. |
| `src/chunker.blood` | Legacy `SmartChunker` line-based chunker with overlap. |
| `src/chunk.blood` | `Chunker` scored-break-point splitter, `Tokenizer` trait, heading paths, ATX headings, code fences, frontmatter description, `prepare_document_chunks`. |
| `src/search.blood` | `QueryType`/`Query`, LLM output parsing, simple expansion, FTS5 sanitization/query building, BM25 normalization, strong-signal check, RRF, score normalization, snippets, lex/vec validation, line numbers. |
| `src/store_state.blood` | Pure store reference: `StoreState` transitions (content/documents/vectors/cache/FTS row set), deactivation guard, glob matcher, cosine similarity, f32 encoding, cache freshness/eviction, `ingest_scan`, structural invariants. |
| `src/store_fts.blood` | Pure FTS5 support: unicode61 (remove_diacritics=1) + porter tokenizer ported from bsqlite/SQLite, FTS5 query parser/renderer, phrase hit counting, BM25 magnitude with FTS5 weight semantics, docsize varint decoder. |
| `src/store.blood` | `bsqlite`-backed `Store` (linear): schema + FTS triggers/migration, content/document CRUD, FTS5/BM25 search, vector storage + brute-force cosine search, LLM cache, cleanup, vacuum, stats, snapshots, backups, directory scan + hash-based ingest, fuzzy/glob file lookup, raw SQL, and the hybrid search pipeline (`expand_queries`, `apply_reranking`, `execute_search_pipeline`, `structured_search`, `search_with_queries`, `attach_context`). |
| `src/formatter.blood` | `Format` (JSON/CSV/XML/MD/Files/CLI/explain), `FormatOptions`, `ResultRow`, result/document formatting, escaping, hyperlinks, editor URIs, fixed float formatting. |
| `src/generate.blood` | `QueryExpander`/`TextGenerator` traits, expansion prompt, LLM output parsing, `expand_query_with`, `GenerationEngine` service, `RemoteGeneration` and `NoopGeneration` layers. |
| `src/models/engine.blood` | `RemoteDriver` (Ollama/OpenAI-compatible URLs, embed/chat request builders, response parsers, `embed`/`complete`/`expand_query`), `Transport` service + `HttpTransport` layer over `http.Client`, `InferenceEngine` enum, `LlmDriver` service + `RemoteLlm` layer. |
| `src/embed.blood` | `cosine_similarity`, `fmt_document`/`fmt_query`, `EmbeddingEngine` service, `RemoteEmbedding` and `NoopEmbedding` layers. |
| `src/rerank.blood` | `Scored`/`RerankCandidate`, reranker prompt, `softmax_pair`, `candidate_document`, blend weights, `sort_scored`, `RerankEngine` service, `RemoteRerank` (`{base_url}/rerank`) and `NoopRerank` layers. |
| `src/search_flows.blood` | CLI search/embed flows: `SearchRequest`, `SearchFlowResult`, `EmbedOptions`, `EmbedReport`, `search_flow`, `vsearch_flow`, `query_flow`, `embed_flow`. |
| `src/model.blood` | `ModelSpec` (`EMBED`/`RERANK`/`GENERATE`), HF URI parse/URL, cache paths, `ModelCacheState` pin state machine. |
| `src/models/manager.blood` | `MODEL_LIST`, mirror priority, `ModelManager` (paths, list, download URL, remove, clean). |
| `src/hardware.blood` | macOS `sysctl` / Linux `/proc/meminfo` parsers and `total_memory`. |
| `src/doctor.blood` | `Level`, `Check`, `PathForm`, path classification, collection checks, model-pin check. |
| `src/verify/chunk_model.blood` | `pkg/verify` model of `SmartChunker` line chunking: state invariants, conformance SUT, broken SUTs. |
| `src/verify/store_model.blood` | `pkg/verify` model of the store protocol: document/content/vector/cache/FTS invariants, conformance SUT over `qmd.store_state`, broken SUTs. |
| `src/verify/search_model.blood` | `pkg/verify` model of the hybrid search pipeline: expansion, list fusion, normalization, rerank, limit, ordering invariants, conformance SUT over `qmd.search`/`qmd.rerank`, broken SUTs. |
| `docs/gguf-inference-plan.md` | GGUF feasibility study: `pkg/gguf` scope, model inventory, dequant/tokenizer/graph/sampler plan, measured throughput, risks. |

Each `src/*.blood` module has a sibling `*_tests.blood` (and
`src/models/manager_tests.blood`, `src/verify/chunk_model_tests.blood`).

## Verification harness

`src/verify/chunk_model.blood` models the line-based `SmartChunker` as a state
machine and checks the invariants that matter for chunk boundaries:

- chunks are non-empty, starts are 1-based, progress is forward, all lines are
  covered, overlap is honored when configured, max-token limits are respected,
  the chunk count is bounded, and idle state is clean;
- `ChunkSut` conforms the model to the real `qmd.chunker.SmartChunker`;
- `BrokenChunkSut` variants (ignore overlap, drop last chunk, zero-based
  starts) prove conformance catches real defects;
- six planted-bug mutation checks (`verify.breaks`) prove the model catches
  each bug, and an honest `Survives` check proves the mutation gate is not
  vacuous.

`src/verify/store_model.blood` models the store protocol as a bounded state
machine (two documents, two content hashes, one vector slot, one cache key, FTS
row set) and checks:

- every document hash has content, FTS row ids match active documents, cleanup
  keeps referenced content and removes orphans, purge removes only old inactive
  docs, invalid vector replacement leaves vectors untouched, stale cache entries
  are evicted on get/vacuum, and ingest's deactivation guard is honored;
- `StoreSut` conforms the model to the real pure `qmd.store_state` transitions;
- `BrokenStoreSut` variants (cleanup removes referenced content, cache get keeps
  stale, ingest ignores the guard) prove conformance catches real defects;
- ten planted-bug mutation checks (`verify.breaks`) prove the model catches each
  bug, and an honest `Survives` check proves the mutation gate is not vacuous.

`src/verify/search_model.blood` models the hybrid search pipeline (query
expansion -> FTS + vector lists -> RRF fusion -> min-max normalization -> top-N
rerank blend -> limit) over three keys, 0..3 hits per backend, 1..3 limit, and
0..3 LLM queries, and checks:

- expansion is non-empty, a strong FTS signal skips LLM expansion, every
  non-empty list is fused, scores are normalized to [0, 1], rerank runs when
  enabled and keeps all fused results, the limit is respected, results are
  sorted descending with unique keys, and idle state is clean;
- `SearchSut` conforms the model to the real pure `qmd.search` and
  `qmd.rerank` helpers;
- `BrokenSearchSut` variants (ignore strong signal, skip normalization, skip
  limit, skip rerank) prove conformance catches real defects;
- eight planted-bug mutation checks (`verify.breaks`) prove the model catches
  each bug, and an honest `Survives` check proves the mutation gate is not
  vacuous.

`src/verify/chunk_model_tests.blood` contains 11 model tests,
`src/verify/store_model_tests.blood` contains 15, and
`src/verify/search_model_tests.blood` contains 14. Input-shaped logic (parsers,
heuristics, formatting, tokenizers) uses property tests and fixtures in the
sibling test files. `src/store_tests.blood` includes a BM25 fixture whose scores
are checked against SQLite FTS5's `bm25()` reference values.

## GGUF inference plan (summary)

`docs/gguf-inference-plan.md` is the Phase 0 feasibility study for replacing
llama.cpp with pure Blood on the three qmd models:

- `pkg/gguf` gives zero-copy header/KV/tensor-table validation, tensor spans,
  and block geometry, but no dequantization, tokenizers, graphs, or sampling.
- Models: EmbeddingGemma 300M (`gemma-embedding`, Q8_0, SPM tokenizer),
  BGE reranker v2 m3 (`bert`, Q4_K/Q6_K, UGM tokenizer, cls head), Qwen3 1.7B
  (`qwen3`, Q4_K/Q6_K, BPE `qwen2` tokenizer).
- Measured single-thread pure-Blood throughput on Mikasa (M4 Max): 27.1
  GFLOP/s f32 dot with `f32x8`; 17.8 / 14.3 / 10.4 GFLOP/s for Q8_0 / Q4_K /
  Q6_K dequant+dot. Embedding and rerank are feasible with SIMD + row-parallel
  matmul; Qwen3 query expansion needs threading and fused kernels to be
  interactive.
- **Upstream finding:** Rust qmd v1.3.0 `rerank.rs` uses a Qwen3 chat template
  and yes/no logits, but the cached model is a BERT cross-encoder with a
  `cls.*` head. The pure-Blood rerank engine should implement the BERT
  cls-head path and use llama.cpp server `/v1/rerank` (or HF) as the parity
  target.

## Conventions

- Namespaces match paths (`qmd.*`, `qmd.verify.*`); no imports, qualified
  paths.
- No production `unwrap`/`expect`; typed failures/`Result`; user-facing errors
  are sanitized.
- Parameters are read borrows unless declared `mut`/`move`; `let` is mutable;
  `.clone()` for owned `str`, `.to_owned()` for view `str`; prefer `get_view`
  over `get_cloned`.
- Pure modules declare no effects; file/env access takes `std.sys.Fs` /
  `std.sys.Env` via `*_with` / `*_in` helpers or a service.
- Tests live in sibling `*_tests.blood` files; names use
  `"<area>: <behavior>"` or `"<fn> property: <invariant>"`; tests omit `fails`.
- `blood-lint.json` allows `unwired_export` until the CLI wires the library;
  remove it when the command surface is complete.
- Blood traps: `@derive` not `#[...]`; no `/* */`; `///` must attach;
  `blood test` exits 2 on zero matches; `blood lint` exits 1 on warnings;
  `std.os.args()` omits the program name; `parse_f64` fails only on
  `std.Malformed`.

## Store notes and differences from the Rust reference

`qmd.store` persists the same schema and behavior as `qmd/src/store.rs` on
`pkg/bsqlite`, with these documented differences:

- **FTS5/BM25.** bsqlite's FTS5 supports content-bearing tables with
  `tokenize='porter unicode61'`, `MATCH` with quoted phrases, optional `*`
  prefix, bare words, and `AND`, but not `bm25()`, `OR`/`NOT`/`NEAR`,
  parentheses, or column filters. `qmd.store_fts` ports the unicode61+porter
  tokenizer and computes BM25 in Blood from `documents_fts_docsize` varints and
  per-column token counts; negative clauses are post-filtered with separate
  `MATCH` queries. The BM25 fixture in `store_tests.blood` matches SQLite
  FTS5's `bm25()` output (including weight-in-tf semantics and IDF clamp).
  bsqlite also lacks FTS5 special commands (`'integrity-check'`, `'rebuild'`,
  `'merge'`); `Store.verify_snapshot` uses `PRAGMA integrity_check` instead.
- **Triggers.** The FTS triggers use `INSERT ... SELECT ... FROM content c
  WHERE c.hash = new.hash` instead of a scalar subquery (bsqlite rejects the
  correlated subquery in trigger bodies). The resulting FTS rows are identical.
- **Pragmas.** `PRAGMA temp_store = MEMORY` is omitted (bsqlite refuses it);
  `mmap_size` is accepted but effective 0. `journal_mode=WAL`,
  `foreign_keys=ON`, `synchronous=NORMAL`, `cache_size=-16384`, and
  `busy_timeout` are applied.
- **Vectors.** bsqlite has no sqlite-vec; embeddings live in the regular
  `vectors_vec(hash_seq, embedding)` table plus `content_vectors` metadata, and
  `search_vec` computes cosine similarity in Blood with the same dedup,
  tie-break, and sort semantics as Rust. This is brute-force O(rows) per query;
  suitable for local indexes, not large corpora.
- **Snapshots/backups.** `snapshot` runs `PRAGMA wal_checkpoint(TRUNCATE)` and
  copies the database file (no SQLite backup API); `verify_snapshot` opens
  read-only and runs `PRAGMA integrity_check`. `backup_database` copies to
  `{name}.bak-{YYYYMMDDTHHMMSSZ}` and prunes to five by sorted name.
- **Cache/vacuum.** `cache_set` uses a deterministic SHA-256-based ~1% eviction
  trigger instead of `fastrand`; `vacuum` evicts cache older than one day using
  an RFC 3339 cutoff (Rust's SQL `datetime('now','-1 day')` uses a space
  separator, which compares differently on the cutoff day).
- **Fuzzy/glob.** `find_similar_files` uses `pkg/fuzzy` (`Matcher.score_only`)
  instead of `SkimMatcherV2`; `match_files_by_glob` and `scan_directory` use the
  pure glob matcher in `qmd.store_state` (`*`, `?`, `[...]`, `\` escape).
- **Ingest.** `scan_directory` walks with `std.fs_ops.walk_dir` and filters
  `EXCLUDE_DIRS` and the glob; `.gitignore` awareness is not implemented yet
  (gap for the CLI/ingest thread). `ingest_collection` takes
  `IngestOptions { prune, force }` instead of two positional booleans.
- **Raw SQL.** `execute_sql` returns `Vec<Map<str, str>>` with stringified cells
  (`null`, decimal, text, `blob:N bytes`) because Blood has no `serde_json`.
- **Seams.** `Store.open_with` / `open_with_home` take an explicit `Config` and
  `Fs` only (tests); `Store.open` / `open_path` / `with_index` load config and
  home via `Env`. Config is cached at open; `refresh_contexts_with` applies a
  new config. Explicit-timestamp variants (`deactivate_document_at`,
  `cache_get_at`, `cache_set_at`, `vacuum_at`, `stats_with_now`,
  `backup_database_at`) keep tests deterministic; the Clock wrappers call
  `now_rfc3339()`.
- **Search orchestration.** `structured_search`, `search_with_queries`,
  `expand_queries`, `apply_reranking`, and `execute_search_pipeline` are
  ported. Rust takes optional generator/reranker references; Blood services are
  always provided, so `SearchOptions { expand, rerank }` flags select the
  phases and `NoopGeneration`/`NoopRerank` layers cover disabled paths.
  `expand_queries` and `apply_reranking` catch engine errors and fall back to
  simple expansion / unranked results, so they do not raise. `serialize_queries`
  lives in `qmd.search` (private in Rust) for testability. `attach_context`
  resolves context from `store.cfg` via `qmd.collections.resolve_context`.

## Engine and search notes and differences from the Rust reference

- **Engine interfaces are services.** Blood traits are strictly pure (no
  `needs`), so capability-bearing interfaces are `service` + `layer`:
  `EmbeddingEngine`, `RerankEngine`, `GenerationEngine`, `LlmDriver`, and
  `Transport`. The pure `TextGenerator`/`QueryExpander` traits remain for
  expansion. The Phase 3 GGUF engine implements the services as layers; tests
  provide fakes and never hit the network.
- **Remote drivers.** `RemoteDriver` builds Ollama (`/api/embed`, `/api/chat`)
  and OpenAI-compatible (`/v1/embeddings`, `/v1/chat/completions`) requests and
  parses their responses with `std.json.Cursor`. `RemoteGeneration.generate`
  ignores `max_tokens`, matching the Rust remote driver. `RemoteRerank` posts
  to `{base_url}/rerank` (llama.cpp-style); Rust has no remote rerank, so this
  is an added HTTP seam for the BERT cls-head reranker.
- **No-op layers.** `NoopEmbedding`, `NoopGeneration`, and `NoopRerank` return
  empty embeddings, simple expansion, and no rerank scores so disabled phases
  stay explicit.
- **Search flows.** `qmd.search_flows` ports `cmd_search`, `cmd_vsearch`,
  `cmd_query`, and `cmd_embed` as result/note/report-returning functions so the
  Phase 4 CLI only parses flags and formats output. An empty query fails with
  `qmd.error.Error.Config("query is empty")`. `embed_flow` honors the timeout
  deadline and reports cleared/total/embedded/skipped counts and warnings.
- **HTTP dependency.** `package.blood` adds `http` with `.Clock`, `.Fs`,
  `.Net`, `.Process`, `.Random`, `.Scheduler` caps plus grants for
  `http/schedule`, `http/tls`, and `http/tls.io`; `cli/package.blood` expands
  the `qmd` dependency caps to match the CLI's future needs.

## Seams for next threads

- **GGUF engine (Phase 3)**: `docs/gguf-inference-plan.md`; implement
  `EmbeddingEngine`, `RerankEngine`, and `GenerationEngine` as layers over the
  pure GGUF kernels, and `qmd.chunk.Tokenizer` for the tokenizer. The BERT
  cls-head rerank path is the parity target (see the upstream finding above).
- **CLI + MCP (Phase 4)**: `cli/src/main.blood` is the `qmd.main` entry; wire
  flags to `qmd.search_flows.*`, `qmd.store.Store`, `qmd.formatter.*`, and the
  engine layers. The root `qmd` package is a library; `verify` is a regular
  dependency so `src/verify/` stays loadable. The MCP server maps the compact
  tools to the same flows.
- **Parity audit**: differential harness against the Rust qmd binary and live
  tests with the cached models.

## License

MIT OR Apache-2.0, matching the vendored qmd reference. See `LICENSE-MIT` and
`LICENSE-APACHE`.
