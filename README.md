# bloody-qmd

A pure-Blood port of [qmd](https://github.com/bangedorrunt/qmd) v1.3.0 — a
local-first knowledge-base search engine. No Rust, no C, no FFI except the
`blood-metal` `metal` package (`metal/`, `allow_ffi: true`) for Apple Metal GPU
acceleration: the library, CLI, verification harness, and GGUF inference engine
core are all Blood.

**Status: Phase 6 — Metal GPU backend, CHIE-42 parity fixes, and final docs.**
The pure core, the SQLite-backed store, the remote LLM drivers (Ollama and
OpenAI-compatible embed/chat, plus a llama.cpp-style `/rerank` client), the
embedding/rerank/generation engine interfaces, the hybrid search pipeline, the
GGUF engine core (loader, dequantization, compute kernels, tokenizers,
fixtures, property tests, and benchmarks), the pure-Blood EmbeddingGemma
inference graph with its GGUF-backed `EmbeddingEngine` service layer, the
pure-Blood BERT cross-encoder reranker graph with its GGUF-backed
`RerankEngine` service layer, the pure-Blood Qwen3 generation graph with its
KV cache, sampler chain, detokenizer, and GGUF-backed `GenerationEngine`
service layer, the engine facade (`qmd.engine`), the full `qmd` CLI (clap-
compatible flags, help fixtures, errors, output formats, and exit codes), and
the MCP stdio/HTTP server (`qmd mcp`, `qmd serve`) are ported and tested.
The MCP server is built on the `mcp` package (blood-mcp, pinned commit
`e48473ef16a32a9a0170008708982534a6f87d1c`): hand-written `mcp.Tools` layers
for stdio (4 tools) and HTTP (7 tools), `mcp.serve_stdio`, Streamable HTTP
`mcp.serve_http_with` with an `mcp.HttpRoutes` `/health` route, and
serialized store access across blood-mcp's worker pool. Phase 5 hardened
parity: clap parser edge cases (duplicate flags, combined short flags, inline
`=` values, `--` terminator, dynamic usage for supplied options),
collection-scan `.gitignore`/`.ignore`/`.git/info/exclude` filtering (now via
the built-in `pkg/walk` package), CSV output via `pkg/csv`, the
ingest deactivation cliff guard warning, missing-embedding model errors for
HTTP `qmd_query`/`qmd_vsearch`, FTS5 query errors for empty/punctuation/raw MCP searches, and
two `pkg/verify` models (CLI parsing/help dispatch and MCP dispatch/health
routing). The offline gates (`blood check`, `blood test` — 521 tests, plus the
23 `metal` package tests via `cd metal && blood test`, `blood lint`, `blood
build`) are green; the gated real-model parity tests pass. The GGUF models run on the Apple Metal GPU
through the `blood-metal` `metal` package. The engine is the zero-copy mmap
`Infer` service (`src/infer.blood` + `src/infer_msl.blood`): weights stay in
the mapped GGUF file, kernels dequantize on the fly, and Q6_K output/FFN rows
are lazily repacked for decode. The pure-Blood CPU kernels remain for small
or non-Metal shapes. The CHIE-42
parity audit findings are fixed (large-DB snapshot verification, YAML config
round-trip, live context on reads, FTS sanitization, MCP Rust-compatible mode,
etc.). Protocol-level differences between blood-mcp's MCP 2025-11-25/2026-07-28
server and Rust qmd's minimal 2024-11-05 server are documented below; set
`QMD_MCP_MODE=rust` to run a stateless JSON server that matches Rust's wire
behavior.

## Requirements

- Blood 0.0.23 (`export PATH="$HOME/.blood/bin:$PATH"`).
- No other runtime dependencies. `pkg/yaml`, `pkg/verify`, `pkg/bsqlite`,
  `pkg/fuzzy`, `pkg/http`, `pkg/gguf`, `pkg/walk`, `pkg/csv`, `pkg/toml`, the
  `metal` package (blood-metal, pinned Git dependency
  `github:bangedorrunt/bloody-qmd@a72b44bf9a22e4e4fe4b8a815634fd3e10b776d3` path
  `metal`, `allow_ffi: true`, macOS Metal/Foundation shim in `metal/shim/`;
  adds `Device.map_file` for zero-copy GGUF mmap buffers; the package is a Git
  dep so `qmd` itself can be fetched as a dependency, and its 23 tests run in
  its own workspace via `cd metal && blood test`), and the `mcp`
  package (blood-mcp, pinned Git dependency
  `github:bangedorrunt/blood-mcp@e48473ef16a32a9a0170008708982534a6f87d1c`) are
  resolved from the Blood package registry/Git (cached under `.blood/pkgs/`).
  `http` and `mcp` carry the network/process caps and grants declared in
  `package.blood`. `walk` declares caps `[.Env, .Fs]` and one Darwin FFI
  symbol (`getattrlistbulk` inside the package), so its dependency entry sets
  `allow_ffi: true`; `csv` declares no caps.
- The engine-core tests run offline from committed fixtures under `fixtures/`.
  The cached GGUF models under `~/.cache/qmd/models/` are only needed to
  regenerate fixtures or run the gated real-model parity and benchmark tests
  (they return early when the model is absent); see `fixtures/README.md`.

## Build, test, lint

```bash
export PATH="$HOME/.blood/bin:$PATH"

blood check          # type/ownership/effect check
blood test           # 521 tests (unit, property, fixture, model conformance, mutation, CLI/MCP, GPU)
(cd metal && blood test)  # 23 metal package tests (separate workspace)
blood lint src cli/src   # exit 0 (advice only)
blood build          # builds ./qmd
./qmd --version      # qmd 1.4.1
blood bench          # -O3 microbenchmarks (dot, matvec, quant matvec, batch matmul)
blood test --release src/bench_par_tests.blood   # threading benchmark/correctness
QMD_BENCH=1 blood test --release src/bench_embed_tests.blood   # 512-token embedding benchmark
QMD_BENCH=1 blood test --release src/bench_rerank_tests.blood  # 20-candidate rerank benchmark
QMD_BENCH=1 blood test --release src/bench_generate_tests.blood --timeout=600  # 300-token generation benchmark
QMD_BENCH=1 blood test --release src/bench_load_tests.blood --timeout=300  # model load benchmark
python3 scripts/quality_eval.py --blood ./qmd --rust ~/.cargo/bin/qmd  # search/get/rerank quality vs Rust on real index copies
QMD_PARITY_FULL=1 blood test --release src/embed_graph_tests.blood -k 'embed_graph parity: full'   # full real-model parity
QMD_PARITY_FULL=1 blood test --release src/rerank_graph_tests.blood -k 'rerank_graph parity: full' # full rerank parity
QMD_PARITY_REAL=1 blood test --release src/generate_graph_tests.blood -k 'parity: real' --timeout=120  # generation parity subset
QMD_PARITY_FULL=1 blood test --release src/generate_graph_tests.blood -k 'parity: full' --timeout=1200 # full generation parity
QMD_DIFF=1 blood test src/cli/differential_tests.blood   # differential CLI/MCP stdio/HTTP vs Rust qmd (needs ./qmd, qmd on PATH, curl)
QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood --timeout=300  # gated end-to-end CLI + Rust parity with cached models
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
| `package.blood` | Root package `qmd` (library): deps `yaml`, `verify`, `bsqlite`, `fuzzy`, `http`, `gguf`, `metal` (Git path dep `metal` pinned in `package.lock`), and `mcp` (blood-mcp Git dep pinned in `package.lock`); batches `qmd` and `tests`. |
| `cli/package.blood` | Binary package `qmd_cli`, entry `qmd.main`, depends on root `qmd` via `.Path { path: ".." }`, `metal` via a Git path dep, and `mcp`. |
| `cli/src/main.blood` | `qmd.main` entry: provides host/HTTP layers, parses args, runs phase 1, and wires engine layers per command branch. |
| `src/engine.blood` | Engine facade: `EmbedChoice`/`GenerateChoice`/`RerankChoice`, `EnginePlan`, model-name env overrides, availability checks, pure `plan`, remote drivers, `EmbedSource`/`GenerateSource`/`RerankSource`, `build_*_source`, `NoopTransport`, and `FacadeEmbedding`/`FacadeRerank`/`FacadeGeneration` layers. |
| `src/cli/help.blood` | Generated clap-compatible help/usage/version text for all 41 command paths (`help_text`, `usage_line`, `usage_required`, `version_text`). |
| `src/cli/args.blood` | Clap-compatible argument parser: flags, combined short-flag clusters, inline `-n=5`/`--x=v` values, duplicate/missing-value/range errors, positionals, aliases, `--index`, `--` terminator, help/version precedence, dynamic usage lines for supplied options, and Jaro did-you-mean suggestions for subcommands and long flags. |
| `src/cli/commands.blood` | Store-backed CLI commands and output helpers: add, collections, remove, rename, context, reindex, get, multi-get, ls, cleanup, snapshot, status, doctor, sql; prints the ingest deactivation-guard warning. |
| `src/cli/search_cmds.blood` | Search/vsearch/query/embed CLI flows: format/limit selection, request building, result printing, engine-free FTS phases, semantic/vector/query commands, deep notes, embed precheck/run. |
| `src/cli/models_cmds.blood` | `pull` and `models setup/list/clean/pull` commands over `ModelManager`. |
| `src/cli/mcp.blood` | MCP server on the `mcp` package (blood-mcp): `StdioTools` (4 tools) and `HttpTools` (7 tools) `mcp.Tools` layers, `McpEmbed` layers (`LocalMcpEmbed`, `RemoteMcpEmbed`, `NoopMcpEmbed`), `McpGate`/`SerialMcpGate` store serialization, `tool_class`, `run_tool`, pretty/compact payloads, `HealthRoutes` (`/health` GET/HEAD/405), `server`, `print_http_startup`, `bind_local`, and `mcp stop`. |
| `src/cli/main.blood` | Phase-1 command dispatch, engine build helpers, engine-work enum, search/vsearch/query/embed runners, and error/note reporting. |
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
| `src/store.blood` | `bsqlite`-backed `Store` (linear): schema + FTS triggers/migration, content/document CRUD, FTS5/BM25 search, vector storage + brute-force cosine search, LLM cache, cleanup, vacuum, stats, snapshots, backups, `pkg/walk`-backed directory scan + hash-based ingest with deactivation cliff guard, fuzzy/glob file lookup, raw SQL, and the hybrid search pipeline (`expand_queries`, `apply_reranking`, `execute_search_pipeline`, `structured_search`, `search_with_queries`, `attach_context`). |
| `src/formatter.blood` | `Format` (JSON/CSV/XML/MD/Files/CLI/explain), `FormatOptions`, `ResultRow`, result/document formatting, escaping, hyperlinks, editor URIs, fixed float formatting. |
| `src/generate.blood` | `QueryExpander`/`TextGenerator` traits, expansion prompt, LLM output parsing, `expand_query_with`, `GenerationEngine` service, `RemoteGeneration` and `NoopGeneration` layers, `load_default_gguf` (honors `QMD_GENERATE_MODEL`/`QMD_MAX_TOKENS` and the model cache), and the `GgufGeneration` (row-parallel) / `GgufGenerationSeq` (sequential) layers. |
| `src/generate_graph.blood` | Pure-Blood Qwen3 generation graph: GGUF loader (`Qwen3Model`, `load_qwen3_with`), token embedding, per-head Q/K RMSNorm, NEOX RoPE (base 1e6), causal GQA 2:1 attention over an f32 KV cache, SwiGLU FFN, output norm + `output.weight` logits, KV cache append/read, decode loop with EOG stop and context limit, detokenizer. |
| `src/sampler.blood` | Token sampler chain ported from llama.cpp: MT19937 (`std::mt19937`), `std::uniform_real_distribution<double>` (`generate_canonical`), temp 0.7, top_k 40, top_p 0.9, dist seed 42, and greedy argmax. |
| `src/models/engine.blood` | `RemoteDriver` (Ollama/OpenAI-compatible URLs, embed/chat request builders, response parsers, `embed`/`complete`/`expand_query`), `Transport` service + `HttpTransport` layer over `http.Client`, `InferenceEngine` enum, `LlmDriver` service + `RemoteLlm` layer. |
| `src/embed.blood` | `cosine_similarity`, `fmt_document`/`fmt_query`, `EmbeddingEngine` service, `RemoteEmbedding` and `NoopEmbedding` layers, `load_default_gguf` (honors `QMD_EMBED_MODEL`/`QMD_MAX_TOKENS` and the model cache), and the `GgufEmbedding` (row-parallel) / `GgufEmbeddingSeq` (sequential) layers. |
| `src/embed_graph.blood` | Pure-Blood EmbeddingGemma (`gemma-embedding`) graph: GGUF model loader (`GemmaModel`, `load_gemma_with`), token embedding lookup + `sqrt(n_embd)` scaling, per-layer SWA 5:1 pattern and RoPE bases (1e4/1e6), NEOX RoPE table, GQA bidirectional attention with symmetric SWA mask, RMSNorm, GEGLU FFN, mean pool, dense_2/dense_3 head, batched quantized matmul (sequential and row-parallel), document/query embedding helpers. |
| `src/rerank.blood` | `Scored`/`RerankCandidate`, reranker prompt, `softmax_pair`, `candidate_document`, blend weights, `sort_scored`, `RerankEngine` service, `RemoteRerank` (`{base_url}/rerank`) and `NoopRerank` layers, `load_default_gguf` (honors `QMD_RERANK_MODEL`/`QMD_MAX_TOKENS` and the model cache), and the `GgufRerank` (row-parallel) / `GgufRerankSeq` (sequential) BERT layers. |
| `src/rerank_graph.blood` | Pure-Blood BERT cross-encoder reranker graph: GGUF loader (`BertModel`, `load_bert_with`), token/position/token-type embeddings, LayerNorm, 24 bidirectional layers with QKV biases and exact GELU FFN, `cls` head + sigmoid, HF XLM-Roberta pair tokenization, row-parallel quantized matmul (split by output rows), and pair scoring helpers. |
| `src/search_flows.blood` | CLI search/embed flows: `SearchRequest`, `SearchFlowResult`, `EmbedOptions`, `EmbedReport`, `search_flow`, `vsearch_flow`, `query_flow`, `embed_flow`. |
| `src/model.blood` | `ModelSpec` (`EMBED`/`RERANK`/`GENERATE`), HF URI parse/URL, cache paths, `ModelCacheState` pin state machine. |
| `src/models/manager.blood` | `MODEL_LIST`, mirror priority, `ModelManager` (paths, list, download URL, remove, clean). |
| `src/hardware.blood` | macOS `sysctl` / Linux `/proc/meminfo` parsers and `total_memory`. |
| `src/doctor.blood` | `Level`, `Check`, `PathForm`, path classification, collection checks, model-pin check. |
| `src/gguf_loader.blood` | GGUF header/KV/tensor-table parsing, `ModelMeta`, `Header`, `ModelFile`, tensor lookup, whole-file and row-range reads (`load_header_with`, `load_with`, `read_tensor_with`, `read_tensor_rows_with`). |
| `src/dequant.blood` | GGML block/row dequantization for F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q4_K, Q6_K; block layout helpers. |
| `src/compute.blood` | `f32x8` dot (4 accumulators), `axpy_f32`, f32/quant matvec and matmul, vectorized RMSNorm/LayerNorm, GELU (tanh and exact erf)/SiLU/SwiGLU, softmax, NEOX RoPE, GQA attention with causal/SWA masks, mean pool, cls head, sigmoid. |
| `src/compute_par.blood` | Row-parallel quantized matvec/matmul over `std.tasks.par_for_chunks_mut`, plus query-position-parallel `attention_par` with vectorized `axpy`. |
| `src/quant.blood` | Fused quantized kernels: Q8_0 activation quantization (single-pass and two-pass hi/lo), pre-converted Q8_0 f32 scales, Q4_K/Q6_K load-time unpack to int8 + per-group scales/mins (`FastWeight`), `sdot` dots with `f32x4` accumulation and precomputed min terms, row-split and 4-token-tiled token-split matmuls (`matmul_fast_par`/`matmul_fast_seq`), and the `prepare_weight` dispatcher. |
| `src/quant_tests.blood` | Fused-kernel correctness tests (Q8_0 vs dequant, Q4_K/Q6_K unpacked vs dequant) and a gated (`QMD_BENCH=1`) Q8_0 matmul throughput benchmark. |
| `src/tokenizer.blood` | GGUF vocab loading, token attributes (including EOG CONTROL override), special-token partitioning, GPT-2 byte map, detokenize, `qmd.chunk.Tokenizer` adapter. |
| `src/tokenizer/spm.blood` | SentencePiece merge tokenizer (EmbeddingGemma). |
| `src/tokenizer/ugm.blood` | UGM Viterbi tokenizer + XCDA charsmap normalizer (BGE reranker). |
| `src/tokenizer/bpe.blood` | BPE qwen2 pre-tokenizer + merges (Qwen3). |
| `src/bench.blood` | `blood bench` microbenchmarks: dot, f32/Q8_0/Q4_K/Q6_K matvec, Q8_0 batch matmul. |
| `src/bench_par_tests.blood` | Threading benchmark and correctness check for `qmd.compute_par`. |
| `src/embed_graph_tests.blood` | Graph component/property tests, tiny-model fixture parity, gated real-model parity vs Rust qmd (subset by default, full corpus with `QMD_PARITY_FULL=1`), loader/env tests. |
| `src/bench_embed_tests.blood` | Gated (`QMD_BENCH=1`) 512-token document and query latency benchmark (sequential vs row-parallel). |
| `src/rerank_graph_tests.blood` | BERT graph component tests, tiny-model fixture parity, gated real-model parity vs HF (subset by default, full with `QMD_PARITY_FULL=1`), loader/env tests, and GGUF rerank service tests. |
| `src/bench_rerank_tests.blood` | Gated (`QMD_BENCH=1`) 20-candidate rerank latency benchmark (sequential vs row-parallel). |
| `src/generate_graph_tests.blood` | Qwen3 graph component tests (KV cache, causal attention, per-head RMSNorm, RoPE, context limit, EOG stop), tiny-model fixture parity, gated real-model parity vs Rust llama.cpp (`QMD_PARITY_REAL=1` subset, `QMD_PARITY_FULL=1` full corpus), loader/env tests, and GGUF generation service tests. |
| `src/bench_generate_tests.blood` | Gated (`QMD_BENCH=1`) 300-token sequential vs row-parallel timing, end-to-end generation, and decode latency benchmark. |
| `src/bench_load_tests.blood` | Gated (`QMD_BENCH=1`) model load timing for the embed, rerank, and generate GGUF models. |
| `src/bench_run.blood` | Benchmark runner helper used by the gated bench tests. |
| `src/infer.blood` | Zero-copy mmap inference engine (`Infer` service): `Infer.Metal` (47 MSL pipelines, lazy Q6_K repack, fused QKV/gate-up/SwiGLU GEMVs, fused QK-norm+RoPE+KV-write decode attention) and `Infer.Cpu` stub; `InferHost` bundle; Qwen3, Gemma-embedding, and BERT graphs. |
| `src/infer_msl.blood` | Metal Shading Language source for the mmap engine (47 kernels): quantized GEMV/GEMM (Q4_K/Q6_K/Q8_0, f32 MMA), fused decode kernels, tiled multi-row BERT attention, and Gemma bidirectional attention. |
| `src/infer_tests.blood` | Metal inference regression tests over tiny Metal-compatible fixtures: F16 registration rejection and CPU fallback, Gemma/BERT/Qwen3 GPU paths, CPU fallback past `max_tokens` / KV capacity / GPU failure, top-k buffer clamp, `repack_q6k_rows` >128 blocks, concurrent decode reads, `fallback_route` truth table, and max-token clamping. |
| `metal/` | `metal` package (blood-metal, pinned Git dependency `a72b44b` path `metal`): typed Apple Metal compute wrappers (`metal.blood`, `compute.blood`, `sys.blood`) and the Objective-C shim (`shim/metal_shim.{h,m}`); the only FFI exception (`allow_ffi: true`). Adds `Device.map_file` for zero-copy GGUF mmap buffers. Its own workspace (`metal/workspace.blood`) runs the 23 metal tests via `cd metal && blood test`. |
| `src/cli/mcp_compat.blood` | Rust-compatible MCP mode (`QMD_MCP_MODE=rust`): stateless JSON stdio/HTTP servers matching Rust qmd's wire behavior (no session id, GET/DELETE 405, `/health`, exact payloads). |
| `src/cli/mcp_compat_tests.blood` | Tests for the Rust-compatible MCP mode (stdio byte-exact responses, HTTP statuses/headers/bodies, chunked/keep-alive, tools). |
| `src/verify/migration_model.blood` | `pkg/verify` model of the Rust-index migration state machine (backup, row copy, vectors table, version). |
| `scripts/quality_eval.py` | Quality comparison of Blood vs Rust on copies of a real index: search/vsearch/get/ls/status parity and labeled query/rerank MRR. |
| `reports/quality-parity.md` | Recorded quality comparison results (search/vsearch/get/ls/status parity, rerank MRR evidence). |
| `scripts/bench_vs_rust.py` | Interleaved Blood-vs-Rust benchmark suite (CLI commands, embed/rerank/generate engines, model loads) with medians and Markdown/JSON output. |
| `src/engine_tests.blood` | Engine facade tests: model-name overrides, availability, pure plan selection, remote drivers, source builders, noop transport, and facade layers. |
| `src/cli/help_tests.blood` | Fixture test: every `fixtures/cli/help/*.txt` path matches `help_text`, `usage_line`, `usage_required`, and version text. |
| `src/store_tests.blood` | Store tests: CRUD/FTS/vectors/cache/snapshots/backups, `pkg/walk` scan integration (`.gitignore`, `.ignore`, nested ignores, negation, directory rules, `.git/info/exclude`, global git ignore, hidden files, symlinks, `EXCLUDE_DIRS`), and ingest cliff guard. |
| `src/cli/args_tests.blood` | Parser tests: help/version paths, aliases, flags, numeric validation, errors, and clap did-you-mean suggestions. |
| `src/cli/commands_tests.blood` | Store-backed CLI command tests over MemFs/Stdio.Capture: add, collections, ls, status, get, multi-get, context, rename/remove, cleanup, snapshot, sql, reindex, doctor, and errors. |
| `src/cli/search_cmds_tests.blood` | Search/vsearch/query/embed command tests with fake engines: formats, min-score, FTS phases, fallbacks, deep notes, embed precheck/run, and warnings. |
| `src/cli/models_cmds_tests.blood` | Model command tests with `http.Client.Stub`: list/clean, existing skip, unknown model, streaming download, mirror fallback, all-mirror failure, pull/setup. |
| `src/cli/mcp_tests.blood` | MCP tests: stdio/HTTP tool lists (names, descriptions, schemas), tool calls and payloads, missing-model and FTS errors, `/health` GET/HEAD/405/404, stdio `serve_stdio` flow, and HTTP Streamable flow (initialize, session id, tools/list, all 7 tools, SSE on 2025-11-25, JSON on 2026-07-28). |
| `src/cli/differential_tests.blood` | Gated (`QMD_DIFF=1`) differential tests: CLI commands/help/parser/store cases, MCP stdio semantic parity (tool lists, tool calls, errors, plus documented protocol differences), and MCP HTTP semantic parity (health, initialize, tools/list, all 7 tools, errors, plus documented wire differences) compared against Rust `qmd` (curl required for HTTP). |
| `src/cli/real_model_tests.blood` | Gated (`QMD_PARITY_REAL=1`) end-to-end CLI tests with cached GGUF models: Blood behavior plus Rust parity on add, embed, status, search, vsearch, query, and deep search. |
| `fixtures/` | Dequant reference blocks, `tiny.gguf`, tokenizer-only GGUFs and `llama-tokenize` corpora, `fixtures/embed/` (tiny EmbeddingGemma GGUF + reference vectors, real-model parity corpus), `fixtures/rerank/` (tiny BERT GGUF + reference logits, HF/llama.cpp parity corpus), and `fixtures/generate/` (tiny Qwen3 GGUFs + reference logits/greedy tokens, Rust llama.cpp query-expansion parity corpus). |
| `src/verify/chunk_model.blood` | `pkg/verify` model of `SmartChunker` line chunking: state invariants, conformance SUT, broken SUTs. |
| `src/verify/store_model.blood` | `pkg/verify` model of the store protocol: document/content/vector/cache/FTS invariants, conformance SUT over `qmd.store_state`, broken SUTs. |
| `src/verify/search_model.blood` | `pkg/verify` model of the hybrid search pipeline: expansion, list fusion, normalization, rerank, limit, ordering invariants, conformance SUT over `qmd.search`/`qmd.rerank`, broken SUTs. |
| `src/verify/generate_model.blood` | `pkg/verify` model of the generation loop / KV cache state machine: cache length, context limit, EOG stop, sampler state invariants, conformance SUT over `qmd.sampler`/`qmd.generate_graph`/`qmd.tokenizer`, broken SUTs. |
| `src/verify/cli_model.blood` | `pkg/verify` model of CLI parse/dispatch classes over 12 clap edge-case fixtures, conformance SUT over `qmd.cli.args.parse`, 9 planted-bug mutants and broken SUTs. |
| `src/verify/mcp_model.blood` | `pkg/verify` model of blood-mcp tool dispatch classification and `/health` routing over 20 fixtures (stdio/HTTP tools, aliases, unknown tools, health GET/HEAD/POST/unknown), conformance SUT over `qmd.cli.mcp.tool_class` + `qmd.cli.mcp.health_reply`, 14 planted-bug mutants and 5 broken SUTs. |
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

`src/verify/generate_model.blood` models the generation loop and KV cache
state machine (prompt 1..4 tokens, max_tokens 0..4, context 2..6, EOG at step
0..4, greedy or default sampler) and checks:

- the KV cache length equals prompt + generated tokens and positions match the
  cache; the context limit, capacity, and max_tokens are respected; EOG stops
  generation without being counted or appended; the sampler draws once per
  sample and never when greedy; idle state is clean;
- `GenerateSut` conforms the model to the real pure `qmd.sampler`,
  `qmd.generate_graph` KV cache, and `qmd.tokenizer.is_eog` helpers;
- `BrokenGenerateSut` variants (append after EOG, ignore context limit, skip
  EOG stop, greedy draws RNG, cache not grown, over-generate, count EOG, hide
  RNG draws) prove conformance catches real defects;
- eight planted-bug mutation checks (`verify.breaks`) prove the model catches
  each bug, and an honest `Survives` check proves the mutation gate is not
  vacuous.

`src/verify/cli_model.blood` models CLI classification over 12 fixtures
(valid search, missing value, duplicate flag, help before/after a bad flag,
version, `--` terminator, unknown subcommand, missing positional, inline short
value, index override, root unknown flag). The model checks that every parse
lands on the honest class and resets cleanly; `CliSut` conforms it to the real
`qmd.cli.args.parse`; nine planted-bug mutants (duplicate flag accepted,
missing value accepted, help precedence inverted, unknown subcommand accepted,
missing positional accepted, `--` misread, version ignored, `=` kept in short
values, index override rejected) are caught by `verify.breaks`, broken SUTs
prove conformance drift is caught, and the honest proof survives.

`src/verify/mcp_model.blood` models blood-mcp tool dispatch classification
and `/health` routing over 20 fixtures (stdio 4 tools + `qmd_get` alias +
unknown `qmd_vsearch`/`nope`; HTTP 7 tools + `qmd_get` alias + unknown
`nope`; health GET/HEAD/POST/unknown). `McpSut` conforms the model to the
real `qmd.cli.mcp.tool_class` and `qmd.cli.mcp.health_reply`; 14 planted-bug
mutants (wrong stdio/HTTP tool classes, HTTP-only tools exposed on stdio,
alias misrouted, health method misrouted) are caught, five broken SUTs prove
conformance drift is caught, and the honest proof survives.

`src/verify/infer_fallback_model.blood` models the graph fallback router
(`qmd.infer.fallback_route`): configure `has_gpu`, `shape_fits`, `gpu_ok`,
`has_layers`, and `can_load`, then `Run` to pick `Gpu`, `Cpu`, `LoadCpu`, or
`Error`. Invariants require `Gpu` exactly when the GPU path is registered, the
shape fits, and the GPU forward succeeded; existing CPU layers win over a
reload; a reload needs a model path; and `Error` is only for the stuck case.
`InferFallbackSut` conforms the model to the real `fallback_route`; eight
planted-bug mutants (GPU without shape/registration, error when shape misses,
empty CPU layers, reload with layers, error when loadable, error with layers,
reload without a path) are caught, eight broken SUTs prove conformance drift
is caught, and the honest proof survives.

`src/verify/chunk_model_tests.blood` contains 11 model tests,
`src/verify/store_model_tests.blood` contains 15,
`src/verify/search_model_tests.blood` contains 14,
`src/verify/generate_model_tests.blood` contains 18,
`src/verify/cli_model_tests.blood` contains 15,
`src/verify/mcp_model_tests.blood` contains 21, and
`src/verify/infer_fallback_model_tests.blood` contains 18. Input-shaped logic (parsers,
heuristics, formatting, tokenizers) uses property tests and fixtures in the
sibling test files. `src/store_tests.blood` includes a BM25 fixture whose scores
are checked against SQLite FTS5's `bm25()` reference values.

Engine-core verification:

- `src/dequant_tests.blood` checks 46 reference blocks (real model blocks plus
  synthetic edge cases) against `fixtures/dequant.json` within 1e-5, and
  property-tests block layout against `pkg/gguf.block_layout`, random block
  dequantization, concatenation, and row dequantization.
- `src/compute_tests.blood` property-tests `dot_f32`/`matmul_f32` against naive
  loops, quantized matvec against dequantized naive dot, attention-mask
  invariants, softmax normalization, and RoPE pair-norm preservation.
- `src/tokenizer_tests.blood` checks 47 corpus cases × 3 modes (default,
  `no_bos`, `no_parse`) for all three models against `llama-tokenize` output,
  plus GPT-2 byte-map roundtrip, special-token partitioning, detokenization,
  and property tests for determinism, count consistency, and clean-text
  roundtrip.
- `src/gguf_loader_tests.blood` checks metadata, tensor lookup, whole-file and
  row-range reads on `fixtures/tiny.gguf`, and clean failures on invalid input.
- `src/compute_par_tests.blood` checks row-parallel matvec/matmul against the
  sequential kernels; `src/bench_par_tests.blood` is the threading benchmark.
- `src/embed_graph_tests.blood` checks the SWA pattern/per-layer RoPE base/
  attention mask, RoPE table vs `rope_neox_seq`, in-place RMSNorm, GEGLU,
  batched quantized matmul vs `matmul_quant` (property over shapes), embedding
  lookup, dense head, mean pool, token-limit resolution, and the GGUF service
  layers. `fixtures/embed/tiny_embed.gguf` + `tiny_embed.json` give offline
  end-to-end parity (9 cases, min cosine 0.9999998) for a 6-layer synthetic
  `gemma-embedding` model exercising both SWA and global layers. The real-model
  parity test compares against Rust qmd embeddings (cosine > 0.999, dim 768)
  and `qmd vsearch` cosine scores; it runs a 2-doc/2-query subset by default
  and the full 7-doc/9-chunk/5-query corpus with `QMD_PARITY_FULL=1`.

## GGUF engine core (Phase 3a)

`docs/gguf-inference-plan.md` is the Phase 0 feasibility study; Phase 3a
implements its engine core in pure Blood:

- `pkg/gguf` (added as a dependency) validates headers/KV/tensor tables and
  provides block geometry; `qmd.gguf_loader` adds model metadata, tensor
  lookup, whole-file and row-range reads, and a growing 16 MiB header prefix
  for large models.
- `qmd.dequant` ports F32/F16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q4_K/Q6_K block
  and row dequantization; `qmd.compute` provides `f32x8` dot, matvec/matmul,
  RMSNorm/LayerNorm, GELU/SiLU/SwiGLU, softmax, NEOX RoPE, GQA attention with
  causal/SWA masks, mean pooling, and the BERT cls head. `qmd.compute_par`
  adds row-parallel quantized matvec/matmul over
  `std.tasks.par_for_chunks_mut`.
- `qmd.tokenizer` ports SPM (EmbeddingGemma), UGM Viterbi + charsmap
  (BGE reranker), and BPE qwen2 (Qwen3) tokenizers, special-token
  partitioning (including llama.cpp's EOG CONTROL override), GPT-2 byte maps,
  detokenization, and the `qmd.chunk.Tokenizer` adapter.
- Fixtures: `fixtures/dequant.json` (46 reference blocks), `fixtures/tiny.gguf`
  (loader metadata/tensor test), and `fixtures/tokenizers/*.gguf.z` + `*.json`
  (47 corpus cases × 3 modes × 3 models from `llama-tokenize`).
- Measured on Mikasa (M4 Max, Blood 0.0.19, `blood bench` -O3, single thread):
  28.6 GFLOP/s f32 dot (768), 27.5 GFLOP/s f32 matvec (768×768), 13.6 GFLOP/s
  Q8_0 matvec, 11.1 GFLOP/s Q4_K matvec, 9.7 GFLOP/s Q6_K matvec, and
  13.6 GFLOP/s Q8_0 batch-8 matmul. The threading benchmark
  (`src/bench_par_tests.blood`, `std.tasks.PoolTasks`) shows ~3–4× speedup on
  768×768 Q8_0 matvec.
- **Upstream finding:** Rust qmd v1.3.0 `rerank.rs` uses a Qwen3 chat template
  and yes/no logits, but the cached model is a BERT cross-encoder with a
  `cls.*` head. The pure-Blood rerank engine implements the BERT cls-head path
  and uses llama.cpp server `/v1/rerank` (or HF) as the parity target.
- **Intentional divergence (documented):** Blood keeps the correct BERT
  cls-head reranker; Rust's Qwen3-template/yes-no scoring is buggy for this
  model and compresses scores near 0.62. On copies of the real 9,698-doc index
  with 10 labeled concept queries (`scripts/quality_eval.py`,
  `reports/quality-parity.md`), vsearch candidate lists are identical 10/10,
  while `qmd query` MRR@10 is **0.95 (top-1 9/10) for Blood vs 0.65 (top-1
  4/10) for Rust**; Blood's scores separate the target doc (~0.99) from related
  docs, Rust's cluster around 0.625. The reranker algorithm is therefore not
  byte-compatible with Rust by design; ordering differs for arbitrary queries.

## EmbeddingGemma graph + GGUF embedding engine (Phase 3b)

`qmd.embed_graph` implements the `gemma-embedding` graph from llama.cpp
(`src/models/gemma-embedding.cpp`, `src/llama-graph.cpp`) in pure Blood on top
of the Phase 3a kernels:

- **Model loading.** `load_gemma_with(path)` loads the GGUF whole-file, checks
  `general.architecture == "gemma-embedding"`, loads the SPM vocabulary, and
  precomputes tensor spans plus dequantized norm weights. `GemmaModel` holds
  the file, vocab, config, token limit, and per-layer spans.
- **Forward pass.** Token embedding lookup (Q8_0 row dequant) scaled by
  `sqrt(n_embd)`; 24 layers of RMSNorm → QKV (3 query heads / 1 KV head, head
  dim 256, GQA) → per-head Q/K RMSNorm → NEOX RoPE with per-layer base (SWA
  layers `il % 6 < 5` use 1e4, the 6th layer uses 1e6) → bidirectional
  attention with symmetric SWA window 512 on SWA layers (scale `1/sqrt(256)`) →
  `attn_output` → post-attention RMSNorm → residual → FFN RMSNorm → GEGLU
  (`gelu_tanh(gate) * up`) → `ffn_down` → post-FFN RMSNorm → residual; final
  `output_norm`; mean pool over all tokens; `dense_2` (768→3072) then
  `dense_3` (3072→768) with no activation; 768-dim raw output (no L2
  normalization, matching Rust qmd).
- **Kernels.** `matmul_quant_rows` dequantizes each weight row once and dots
  it with every token; `matmul_quant_rows_par` splits tokens into chunks on
  `std.tasks.par_for_chunks_mut`. `build_rope_table`/`apply_rope_table`
  precompute cos/sin per position/base; `rms_norm_in_place` handles per-head
  Q/K norms; `lookup_token_embedding` and `apply_dense_head` are reusable
  component helpers.
- **Service layer.** `qmd.embed.load_default_gguf` resolves the model through
  `qmd.model.get_path` (honoring `QMD_EMBED_MODEL` and the model cache path
  helpers), computes the token limit from `QMD_MAX_TOKENS` / model context /
  hardware-safe context, and returns a `GemmaModel`. `GgufEmbedding` (row-
  parallel, needs `std.tasks.Tasks`) and `GgufEmbeddingSeq` (sequential)
  implement the Phase 2 `EmbeddingEngine` service (`embed_document` via
  `fmt_document`, `embed_query` via `fmt_query`). `RemoteEmbedding` and
  `NoopEmbedding` are unchanged.
- **Parity.** Reference embeddings were generated with the Rust qmd v1.3.0
  binary (`qmd embed` on a 7-doc corpus; `qmd vsearch --json` scores for 5
  queries) and stored in `fixtures/embed/parity.json`. Results on Mikasa:
  - tiny synthetic model: 9 cases, min cosine **0.9999998** (dim 32);
  - real model full corpus: 9 chunks, min cosine **0.9999988** (dim 768);
  - queries: 5 queries, max `vsearch` cosine score diff **6.48e-5**;
  - sequential vs row-parallel: cosine **0.9999999**;
  - default subset test: 2 docs min cosine **0.9999995**, 2 queries max score
    diff **3.44e-5**.
- **Benchmarks** (`QMD_BENCH=1 blood test --release src/bench_embed_tests.blood`,
  Mikasa M4 Max, 14 threads, 512-token document): tokenize 121 ms; graph
  single-thread **5.66 s** (90.5 tok/s); row-parallel **1.24 s** (414 tok/s),
  total **1.36 s** including tokenization; cosine 1.0. Short query: 150 ms
  sequential, 81 ms parallel. This meets the plan's ~1–2 s target for a
  512-token document with threading.
- **Gaps.** The real-model parity and benchmark tests are gated on the cached
  model (they return early when absent); the full parity corpus is gated on
  `QMD_PARITY_FULL=1` to stay under the default 30 s test timeout. The model is
  loaded whole (333 MB) rather than mmap'd; `QMD_MAX_TOKENS` is resolved at
  load time (not per call); `QMD_MAX_TOKENS=0` falls back to the default
  limit; attention is not parallelized (only matmuls); quantized weights are
  dequantized to f32 scratch before the SIMD dot (no fused quantized dot yet).

## BERT reranker graph + GGUF rerank engine (Phase 3c)

`qmd.rerank_graph` implements the `bert` cross-encoder graph from llama.cpp
(`src/models/bert.cpp`, `src/llama-graph.cpp` pooling `RANK`) and HF's
`XLMRobertaForSequenceClassification` in pure Blood on top of the Phase 3a
kernels:

- **Model loading.** `load_bert_with(path)` loads the GGUF whole-file, checks
  `general.architecture == "bert"`, loads the UGM/t5 vocabulary, and
  precomputes tensor spans plus dequantized biases and LayerNorm weights.
  `BertModel` holds the file, vocab, config, token limit, and per-layer spans.
- **Forward pass.** Token embedding + token-type row 0 + position embedding;
  LayerNorm `token_embd_norm`; 24 layers of QKV with biases → bidirectional
  attention (scale `1/sqrt(head_dim)`, no causal mask) → `attn_output` with
  bias → residual → LayerNorm `attn_output_norm` → `ffn_up` with bias → exact
  erf GELU → `ffn_down` with bias → residual → LayerNorm `layer_output_norm`;
  pooling `RANK` takes the [CLS] token (position 0), applies `cls.weight` +
  `cls.bias`, `tanh`, then `cls.output.weight` + `cls.output.bias` → one
  logit. `score_prob` applies `sigmoid` for the relevance probability in
  `[0, 1]` (HF `compute_score(normalize=True)`); the raw logit is exposed for
  parity.
- **Input template.** HF `XLMRobertaTokenizer` pair encoding:
  `[bos] query [eos][eos] doc [eos]` when the document is non-empty, and
  `[bos] query [eos]` when it is empty. Query and document are tokenized
  separately with `add_special=false, parse_special=false`. The pair is
  truncated to `max_tokens` (`min(context_length, MAX_DOC_TOKENS +
  TEMPLATE_OVERHEAD) = 1224` by default; `QMD_MAX_TOKENS` overrides and is
  clamped to the context length).
- **Kernels.** Sequential matmuls reuse `qmd.embed_graph.matmul_quant_rows`;
  `matmul_quant_rows_par` splits output rows across tasks (each weight row is
  dequantized once for the whole batch), which is much better than token-chunk
  parallelization for small rerank batches. `layer_norm_rows`,
  `add_bias_rows`, `lookup_row`, and `cls_head_logit` are reusable helpers.
  `qmd.compute.gelu_exact` adds the erf-based GELU used by HF/XLM-Roberta.
- **Service layer.** `qmd.rerank.load_default_gguf` resolves the model through
  `qmd.model.get_path` (honoring `QMD_RERANK_MODEL` and `QMD_MAX_TOKENS`),
  and `GgufRerank` (row-parallel) / `GgufRerankSeq` (sequential) implement the
  Phase 2 `RerankEngine` service: each candidate's document is
  `candidate_document` (`title\n\ntext` when titled), scored with the BERT
  cls head, converted to a sigmoid probability, and sorted by descending
  score. `RemoteRerank` and `NoopRerank` are unchanged.
- **Parity.** Reference logits were generated with HF
  `XLMRobertaForSequenceClassification` (transformers 5.27.1, torch 2.16.0,
  float32) using the cached GGUF Q4_K_M weights dequantized to f32 and the HF
  tokenizer pair template, stored in `fixtures/rerank/parity.json`. Results on
  Mikasa:
  - tiny synthetic model: 10 cases, max logit diff **1.19e-7**, max
    probability diff **5.96e-8**;
  - real model full corpus: 20 pairs, max logit diff **6.68e-6**, max
    probability diff **2.24e-7**;
  - sequential vs row-parallel: max logit diff **0.0**;
  - default subset test: 2 pairs, max logit diff **5.25e-6**.
- **Divergences documented.**
  - **Rust qmd v1.3.0 rerank mismatch.** `reference/qmd/qmd/src/rerank.rs`
    uses the Qwen3-reranker chat template and extracts `yes`/`no` logits from
    the last token, but the cached model is `bge-reranker-v2-m3`
    (`arch = bert`, `cls.*` head, no chat template). Rust qmd's path is
    incompatible with this model; the pure-Blood engine implements the BERT
    cls-head path.
  - **llama.cpp server vs HF.** llama.cpp server `/v1/rerank` builds a pair
    with a single `</s>` between query and document for this UGM tokenizer
    (`add_sep=false`), uses the tanh GELU approximation (`LLM_FFN_GELU`), and
    its CPU build uses fast exp/f16 GELU/Q8_K activation quantization. The
    recorded llama.cpp F32-dequantized server logits differ from HF by up to
    **1.34** over the 20-pair corpus (subset 0.80); `fixtures/rerank/parity.json`
    keeps both references so the divergence is reproducible. The HF reference
    uses the same dequantized GGUF weights, so weight quantization is not a
    factor.
- **Benchmarks** (`QMD_BENCH=1 blood test --release src/bench_rerank_tests.blood`,
  Mikasa M4 Max, 14 threads, 20 candidates, first pair 50 tokens): sequential
  **32.36 s** (1618 ms/pair); row-parallel **5.54 s** (277 ms/pair), speedup
  **5.84×**, max score diff **0.0**.
- **Gaps.** The real-model parity and benchmark tests are gated on the cached
  model (they return early when absent); the full parity test needs
  `--release` to stay under the default 30 s test timeout. The model is loaded
  whole (438 MB) rather than mmap'd; attention is not parallelized (only
  matmuls); quantized weights are dequantized to f32 scratch before the SIMD
  dot; activations are not quantized to Q8_K, so the engine is not bit-identical
  to llama.cpp's quantized server; only the BERT cls-head path is implemented
  (no Qwen3-reranker dispatch).

## Qwen3 generation graph + GGUF generation engine (Phase 3d)

`qmd.generate_graph` implements the `qwen3` generation graph from llama.cpp
(`src/models/qwen3.cpp`) and qmd's decode loop (`qmd/src/generate.rs`) in pure
Blood on top of the Phase 3a kernels:

- **Model loading.** `load_qwen3_with(path)` loads the GGUF whole-file, checks
  `general.architecture == "qwen3"`, loads the BPE qwen2 vocabulary, and
  precomputes tensor spans plus dequantized norm weights. `Qwen3Model` holds
  the file, vocab, config, context limit, and per-layer spans.
- **Forward pass.** Token embedding lookup (no scaling); per layer: RMSNorm
  `attn_norm` → QKV (GQA 2:1, head dim 128) → per-head Q/K RMSNorm
  `attn_q_norm`/`attn_k_norm` → NEOX RoPE (base 1e6) → causal GQA attention
  over the KV cache (scale `1/sqrt(head_dim)`) → `attn_output` → residual →
  RMSNorm `ffn_norm` → SwiGLU (`silu(ffn_gate) * ffn_up` → `ffn_down`) →
  residual; final RMSNorm `output_norm`; `output.weight` (or
  `token_embd.weight` when absent) → logits.
- **KV cache.** `KvCache` stores f32 K/V as `[layer][pos][kv_head][head_dim]`
  with `kv_cache_new`, `kv_cache_append`, `kv_cache_read_k`/`v`, and
  `attention_decode` (causal GQA over positions `0..=pos`). The decode loop
  sizes the cache to `min(context_length, n_ctx, prompt_len + max_tokens)`
  (default `n_ctx = 4096`, matching qmd) and stops at the context limit.
- **Sampler.** `qmd.sampler` ports llama.cpp's chain: `temp 0.7`, `top_k 40`,
  `top_p 0.9`, `dist seed 42`, plus greedy argmax. The RNG is `std::mt19937`
  seeded with 42 and `std::uniform_real_distribution<double>(0, 1)`
  (`generate_canonical`), matching a C++ reference sequence exactly. Greedy
  sampling does not advance the RNG.
- **Detokenizer / stop.** Each generated token is appended with
  `token_to_piece(vocab, id, special=true)` (lossy UTF-8 per piece, matching
  qmd); generation stops on EOG (`qmd.tokenizer.is_eog`, which covers
  `<|im_end|>` and `<|endoftext|>`) or the context limit.
- **Service layer.** `qmd.generate.load_default_gguf` resolves the model
  through `qmd.model.get_path` (honoring `QMD_GENERATE_MODEL` and
  `QMD_MAX_TOKENS`, clamped to the model context length), and
  `GgufGeneration` (row-parallel) / `GgufGenerationSeq` (sequential) implement
  the Phase 2 `GenerationEngine` service: `generate` returns the generated
  text, and `expand_query` runs the expansion prompt for up to 300 tokens and
  parses the result with `parse_expanded_queries`. `RemoteGeneration` and
  `NoopGeneration` are unchanged.
- **Parity.** Reference outputs were generated with a small Rust harness using
  `llama-cpp-2` 0.1.158 (the same crate as qmd) that mirrors
  `qmd/src/generate.rs` on the cached `qmd-query-expansion-1.7B-q4_k_m.gguf`
  model, stored in `fixtures/generate/parity.json` (8 query-expansion prompts,
  greedy max 64 tokens, default sampler max 300 tokens, top-10 logits).
  Results on Mikasa:
  - tiny synthetic model: 4 cases, max logit diff **1.67e-6**, greedy tokens
    exact; the EOG tiny model stops after 1 sample with 0 tokens;
  - real model full corpus: prompt tokens exact for all 8 queries; greedy
    **426/461 tokens exact (7/8 queries fully exact, min prefix 29)**;
    default sampler **1407/2151 tokens exact (4/8 queries fully exact, min
    prefix 22)**; max top-10 logit diff **0.508**;
  - subset test (query 1): 8 greedy + 8 sampled tokens exact, max top-10
    logit diff **0.328**.
  - **Divergence note.** The pure engine dequantizes weights to f32 and uses
    f32 dot products, while llama.cpp uses quantized dot products (Q4_K/Q6_K
    weights × Q8_K activations). Logits differ by up to ~0.5, so greedy and
    sampled tokens match until a near-tie in the distribution; the first
    divergence is at token 29 (greedy) and token 22 (sampled) on the corpus.
    Structure and semantics (prompt tokens, top-1 logit, generated text
    parsing) match.
- **Benchmarks** (`QMD_BENCH=1 blood test --release src/bench_generate_tests.blood --timeout=900`,
  Mikasa M4 Max, 14 threads, 300 tokens including logits, prompt 55 tokens):
  sequential **315.97 s** (0.95 tok/s); row-parallel **33.88 s** (8.86 tok/s),
  speedup **9.33×**, max logit diff **0.0**; end-to-end `generate_text_par`
  with the default sampler for 300 tokens: **38.86 s**.
- **Gaps.** The real-model parity and benchmark tests are gated on the cached
  model and on env vars (`QMD_PARITY_REAL=1`, `QMD_PARITY_FULL=1`,
  `QMD_BENCH=1`); they need `--release` to stay under the test timeout. The
  model is loaded whole (1.28 GiB) rather than mmap'd; the KV cache is f32
  (≈940 MiB at 4096 context) rather than f16; quantized weights are
  dequantized to f32 scratch before the SIMD dot (no fused quantized dot);
  activations are not quantized to Q8_K, so logits are not bit-identical to
  llama.cpp's quantized path; attention is not parallelized (only matvecs).

## Engine facade, CLI, and MCP server (Phase 4)

The engine facade, full CLI command surface, and MCP server are implemented
and tested in pure Blood:

- **Engine facade** (`src/engine.blood`): `EnginePlan` selects local, remote,
  or no-op embedding/generation/rerank layers from `LlmConfig` plus model
  availability; model filenames honor `QMD_EMBED_MODEL`,
  `QMD_RERANK_MODEL`, and `QMD_GENERATE_MODEL`. `build_*_source` constructs
  local GGUF or remote drivers, `NoopTransport` keeps offline tests network-
  free, and `FacadeEmbedding`/`FacadeRerank`/`FacadeGeneration` adapt the
  selected source to the engine services. A missing embedding model fails
  with `model: embedding model not found`.
- **CLI** (`src/cli/*.blood`, `cli/src/main.blood`): all root commands
  (`add`, `collection`, `collections`, `remove`, `index`, `update`, `context`,
  `search`, `vsearch`, `query`, `embed`, `get`, `multi-get`, `ls`, `cleanup`,
  `status`, `doctor`, `mcp`, `serve`, `pull`, `models`, `sql`, `snapshot`,
  `help`) with clap-compatible flags, aliases, help/version text, exit codes,
  and did-you-mean suggestions. Help text is generated from the Rust fixtures
  by `scripts/gen_cli_help.py` into `src/cli/help.blood` and checked by
  `src/cli/help_tests.blood`. Search/vsearch/query run an engine-free FTS
  phase first; GGUF models load only for semantic/deep/embed paths.
- **MCP** (`src/cli/mcp.blood`): built on the `mcp` package (blood-mcp,
  pinned commit `e48473ef16a32a9a0170008708982534a6f87d1c`). Stdio
  (`qmd mcp`, `qmd serve`) uses `mcp.serve_stdio` with a `StdioTools` layer
  exposing `qmd_search`, `qmd_get_file`, `qmd_collections`, `qmd_status`;
  HTTP (`qmd mcp --http [--port N] [--daemon]`) uses `mcp.serve_http_with`
  with an `HttpTools` layer exposing `qmd_search`, `qmd_vsearch`,
  `qmd_get_file`, `qmd_collections`, `qmd_multi_get`, `qmd_status`,
  `qmd_query`, plus an `mcp.HttpRoutes` `/health` route (GET/HEAD 200,
  other methods 405 `Allow: GET,HEAD`). `McpEmbed` layers provide local
  GGUF, remote, or noop query embeddings; `McpGate`/`SerialMcpGate`
  serialize store access across blood-mcp's worker pool because bsqlite
  holds an exclusive file lease per connection. Tool payload text matches
  Rust qmd; `qmd_get_file` file/title, HTTP `qmd_collections` collections,
  and HTTP `qmd_status` fields are delivered in `structuredContent`.
- **Models** (`src/cli/models_cmds.blood`, `src/models/manager.blood`):
  `pull`/`models setup` stream downloads over `http.Client` to a `.tmp`
  sibling and rename into place, trying `hf-mirror.com` then
  `huggingface.co`; `models list`/`clean` report and remove cached files.
- **Tests**: Phase 4 landed with 407 tests; the Phase 5 tree carries the
  expanded suite (see the Phase 5 section).
- **Differential results**: the original 50-case differential test matched
  Rust `qmd` for help/version, command output, errors, exit codes, and
  stateful collection/context/search/sql/models/doctor flows. Phase 5
  audited and fixed the parser edge cases, MCP parse detail, gitignore
  scanning, cliff-guard warning, MCP HTTP routing and missing-model errors;
  the current divergence list lives in the Phase 5 section below.
- **Gated commands**: `QMD_DIFF=1 blood test src/cli/differential_tests.blood`
  (needs `./qmd` built, `qmd` on `PATH` or `QMD_REF_BIN`/`QMD_BLOOD_BIN`, and
  `curl` for the HTTP differential probe);
  `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood --timeout=300`
  (returns early when the three cached models are absent).

## Phase 5 — parity audit, verification hardening, final docs

The Phase 5 audit compared Blood against the Rust `qmd` v1.3.0 binary across
CLI parsing/help, store/ingest, models, MCP stdio, MCP HTTP, and real-model
runs, then fixed the real behavior gaps it found:

- **Clap-compatible parser hardening** (`src/cli/args.blood`): duplicate flag
  errors for bool/value/multi flags, combined short-flag clusters (`-ff`,
  `-fn5`, `-y=1`), inline short value `=` stripping (`-n=5`), `--help=`/
  `--version=` unexpected-value errors, `-h...`/`-V...` help/version aliases,
  dash values (`-- --x`, `--x` as missing value vs unknown), root `-`
  subcommand handling, numeric empty/range/overflow/negative messages, and
  clap's dynamic usage line for missing required arguments (supplied options
  render in encounter order before required positionals). Differential parser
  probes cover 140+ parse cases plus all 41 help/version fixtures.
- **Collection scanning** (`src/store.blood`): `scan_directory` honors
  `.gitignore`, `.ignore`, nested ignore files, negation, directory rules,
  and `.git/info/exclude`, matching Rust's `ignore` walker on the audit corpus
  and in the repo (`.blood/` is ignored). The hand-written matcher was later
  replaced by the built-in `pkg/walk` package (see the CHIE-27 section).
- **Ingest guard warning** (`src/store.blood`, `src/cli/commands.blood`):
  `ingest_collection_note` reproduces Rust's cliff-guard warning text when a
  scan yields zero files or would deactivate more than 25% of active docs,
  printed by `add` and `reindex` unless `--prune` forces it.
- **MCP on blood-mcp** (`src/cli/mcp.blood`, `cli/src/main.blood`): replaced
  the hand-written JSON-RPC parser/handlers (`src/cli/json_strict.blood`
  removed) with blood-mcp's `mcp.Server`/`mcp.Tools`/`mcp.HttpRoutes`.
  Tool names, descriptions, input schemas, payload text, and tool-level
  errors match Rust qmd; missing-embedding model errors for HTTP
  `qmd_query`/`qmd_vsearch` and FTS5 syntax errors for empty/punctuation
  searches are preserved. Protocol-level differences vs Rust qmd's minimal
  2024-11-05 server are listed under "Remaining documented divergences".
- **Verification hardening**: two new `pkg/verify` models with conformance
  SUTs, broken SUTs, planted-bug mutation checks, and honest `Survives`
  checks — `cli_model` (12 fixtures, 9 mutants, 15 tests) and `mcp_model`
  (20 fixtures, 14 mutants, 5 broken SUTs, 21 tests, pure dispatch/health
  model) — on top of the existing chunk, store, search, and generate models. `blood-lint.json`'s `unwired_export` allowance
  was audited: removing it surfaces 169 warnings across ported pure helpers,
  public library/CLI parity APIs, and benchmark/legacy v1 surfaces that tests
  exercise directly, so the allowance stays with that rationale.
- **Differential coverage** (`src/cli/differential_tests.blood`): four
  `QMD_DIFF=1` tests — 105 CLI help/version/parser/store/flow cases, scan
  ignore-rule parity (global git ignore, nested `.gitignore`/`.ignore`,
  negation, directory rules, `.git/info/exclude`, hidden files, symlinks,
  `EXCLUDE_DIRS`, ancestor ignores, plus the documented `.rgignore`
  divergence), MCP stdio semantic parity (tool lists, all 4 tools, errors,
  plus documented protocol differences), and MCP HTTP semantic parity
  (health, initialize, tools/list, all 7 tools, errors, plus documented wire
  differences) through a generated shell/curl probe.
- **Real-model audit** (`src/cli/real_model_tests.blood`): added a gated
  Rust-parity test over add/embed/status/search/vsearch/query/`--deep`; the
  measured audit found exact stdout/stderr parity on add, embed, status,
  search, vsearch files, query files, and deep files; embed ~0.36s Blood vs
  ~0.31s Rust on two docs; vsearch scores differ slightly (0.593516 vs
  0.593417, ~1e-4); query JSON scores differ more (0.7177/0.0363 vs
  0.625/0.375) while ranking order matches; debug deep search takes ~40s vs
  Rust ~2.8s (release build is the intended comparison target). MCP HTTP
  `qmd_search`, `qmd_vsearch`, and `qmd_query` with real models return the
  same files/docids/order.

**Remaining documented divergences** (none block normal CLI/MCP use):

- bsqlite exposes no SQLite error detail, so `database: not found` replaces
  Rust's `database: no such table: ...`.
- Snapshot size/layout differs (Blood copies the checkpointed DB file; Rust
  uses the SQLite backup API, so sizes differ slightly).
- Last-digit float score formatting can differ
  (`1.6923048284072134e-6` vs `...37e-6`).
- **MCP protocol envelope** (blood-mcp vs Rust qmd's minimal server):
  - blood-mcp implements MCP 2025-11-25 (and 2026-07-28) while Rust qmd
    answers 2024-11-05; `initialize` requires a `protocolVersion` param,
    capabilities include `logging` and `tools.listChanged:false`, and
    `serverInfo` name matches (`qmd`; the fork reports version `1.4.1`, Rust
    `1.3.0`).
  - Stdio notifications (no `id`) get no response; `notifications/initialized`
    with an `id` is an unknown method (`-32601 method not found`). Rust
    replies to every line, including notifications.
  - JSON-RPC error codes/messages differ for malformed requests: missing
    params (`-32600 Missing params` vs `-32602 missing string param "name"`),
    non-object params/arguments, array-form requests, duplicate fields,
    trailing content, and parse-error text (`Parse error: ...` vs
    `parse error: ...`). Unknown methods use `Unknown method: X` vs
    `method not found: X`. Tool-level errors (unknown tool, missing document,
    FTS syntax, missing embedding model) match in code and message.
  - HTTP is Streamable HTTP: `Accept: application/json, text/event-stream`
    and `Content-Type: application/json` are required; `initialize` returns
    `Mcp-Session-Id` and later requests must send it; `tools/call` returns
    SSE on 2025-11-25 and JSON (`resultType: complete`) on 2026-07-28.
    Rust qmd is stateless plain JSON-RPC over POST.
  - HTTP non-JSON-RPC responses differ: `GET /` is 406 (`Accept must list
    text/event-stream`) vs 405 `Allow: POST`; 404 body is `not found` vs
    empty; 405 `Allow` is `GET, POST, DELETE` vs `POST`; 415/400 return
    JSON-RPC error bodies vs plain text; trailing JSON is rejected (400) vs
    ignored (200). `/health` GET/HEAD/405 and the startup banner match.
  - Tool result envelopes: blood-mcp returns `content` plus
    `structuredContent`; Rust HTTP returns top-level `file`/`title` for
    `qmd_get_file`, top-level `collections` for `qmd_collections`, and
    top-level status fields for `qmd_status` (and Rust stdio returns
    top-level `file`/`title`). Payload text and field values match.
  - blood-mcp's stdio worker pool may answer requests out of order; clients
    correlate by `id`.
- Embedding/vector scores differ slightly (~1e-4) from Rust's llama.cpp path
  (vsearch file order is identical 10/10 on the real index copies; BM25 scores
  can differ by up to ~6e-4, and one of 10 search queries flips a near-tie at
  ranks 8-9 where the two scores differ by ~1e-5).
- **Reranker (intentional divergence):** query/deep rerank scores use the pure
  BERT cls-head path (correct for the cached BERT model) instead of Rust's
  Qwen3-template/yes-no scoring; rankings differ for arbitrary queries and
  Blood's are better on the labeled real-index evaluation (MRR@10 0.95 vs
  0.65, top-1 9/10 vs 4/10; see `reports/quality-parity.md`).
- **Equal-BM25 tie-break order:** Blood scans collections with `pkg/walk`
  sorted paths, Rust's `ignore` walker uses readdir order, so documents with
  identical BM25 scores can order differently (scores and result set match).
- **FTS query sanitization:** Blood keeps non-ASCII punctuation and ASCII
  lowercases; Rust keeps `is_alphanumeric() || '\''` and Unicode lowercases
  (e.g. an em dash is kept by Blood, dropped by Rust). Raw queries that
  sanitize to nothing: Rust passes them to FTS5 and errors, Blood tokenizes
  and returns no results with a fallback note.
- **Clap negative-number error text:** `search foo --min-score -0.5` reports
  `unexpected argument '-0.5'` vs Rust's `'-0'`.
- **Error text differences:** snapshot-to-directory, MCP HTTP port-in-use, and
  `update --pull` git spawn failures use Blood's `io:` messages where Rust
  surfaces the OS/SQLite error text; bsqlite SQL errors are generic
  (`database: not found`, `database: SQL syntax error at byte N`) vs Rust's
  detailed SQLite messages.
- **Remote embedding (documented superset):** Blood wires remote embeddings
  (`QMD_EMBED_MODE=remote`/`QMD_LLM_MODE=remote`) for `embed`/`vsearch`/`query`
  and adds `QMD_RERANK_MODEL`/`QMD_GENERATE_MODEL`; Rust v1.3.0 only wires
  remote mode for query expansion and ignores those model overrides.
- **Vacuum cutoff:** Blood deletes `llm_cache` rows older than an exact 24h
  RFC 3339 cutoff; Rust's `datetime('now','-1 day')` uses a space separator and
  keeps ~25h-old entries (Blood is more correct).
- **`QMD_MAX_TOKENS=0`:** both binaries now truncate to zero tokens and fail
  like Rust (the embed tokenizer no longer silently ignores the limit).
- **MCP Rust-compatible mode:** `QMD_MCP_MODE=rust` selects a stateless JSON
  stdio/HTTP server matching Rust's wire behavior (no `Mcp-Session-Id`,
  GET/DELETE `/` 405 with `allow: POST`, `/health` GET/HEAD, 7 HTTP / 4 stdio
  tools with Rust payloads). The default remains blood-mcp's Streamable HTTP
  (2025-11-25/2026-07-28) server. In compat mode, malformed-JSON parse error
  detail text comes from Blood's parser and can differ from `serde_json` for
  some inputs, and score floats can differ in the last digit.
- `multi-get` glob mode returns files in walk order (Blood sorts entries;
  Rust's `ignore` walker uses OS readdir order); CSV list order matches.
- `qmd embed` does not draw a progress bar; `qmd pull` HTTP error text differs
  (`http: HTTP status N for URL`).
- **Scan ignore sources** (`pkg/walk`): `pkg/walk` always reads `.rgignore`
  (ripgrep's private ignore file) in addition to `.gitignore`/`.ignore`;
  Rust's `ignore` crate does not read `.rgignore`. `IgnoreOptions` has no
  switch that disables only `.rgignore` (`no_ignore_dot` disables both
  `.ignore` and `.rgignore`), so a `.rgignore` file in a collection excludes
  matching files in Blood but not in Rust. Global git ignore resolution uses
  `walk.resolve_global_ignore_env()` (`~/.gitconfig` `core.excludesFile`,
  `$XDG_CONFIG_HOME/git/ignore`, `$HOME/.config/git/ignore`); it does not read
  `$XDG_CONFIG_HOME/git/config`, `GIT_CONFIG_GLOBAL`, `GIT_CONFIG_SYSTEM`, or
  `/etc/gitconfig` the way ignore 0.4.33 does.
- **CSV output** (`pkg/csv`): `pkg/csv`'s RFC 4180 writer quotes a bare `\r`,
  while Rust qmd's `escape_csv` quotes only on `,`, `"` or `\n`. A one-line
  guard in `qmd.formatter` keeps Rust's bytes for a field whose only special
  byte is `\r`; all other quoting/escaping goes through `csv.write_field`.
- Rust v1.3.0 uses a plain `vectors_vec` table (no sqlite-vec extension), and
  Blood reads and migrates Rust-created index databases (backing up the
  original as `index.sqlite.rust-backup-<ns>`). Each binary can use its own
  index file; a migrated database works with both.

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
- `blood-lint.json` allows `unwired_export` for library exports that are
  tested but not reached by the CLI (store_state/store_fts reference helpers,
  tokenizer/GGUF helpers, facade functions, legacy v1/benchmark helpers, and
  pure parser/dispatch helpers); the Phase 5 audit confirmed it covers these
  intentional parity surfaces.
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
- **Vectors.** Embeddings live in the regular `vectors_vec(hash_seq, embedding)`
  table plus `content_vectors` metadata (the same layout Rust v1.3.0 uses; no
  sqlite-vec extension), and `search_vec` computes cosine similarity in Blood
  with the same dedup, tie-break, and sort semantics as Rust. This is
  brute-force O(rows) per query; suitable for local indexes, not large corpora.
- **Snapshots/backups.** `snapshot` runs `PRAGMA wal_checkpoint(TRUNCATE)` and
  copies the database file (no SQLite backup API); `verify_snapshot` opens the
  snapshot read-write with a scratch directory and runs `PRAGMA
  integrity_check` (bsqlite's read-only open cannot spool large sorts, so a
  read-only integrity check fails on real-sized indexes). `backup_database`
  copies to `{name}.bak-{YYYYMMDDTHHMMSSZ}` and prunes to five by sorted name.
- **Cache/vacuum.** `cache_set` uses a deterministic SHA-256-based ~1% eviction
  trigger instead of `fastrand`; `vacuum` evicts cache older than one day using
  an RFC 3339 cutoff (Rust's SQL `datetime('now','-1 day')` uses a space
  separator, which compares differently on the cutoff day).
- **Fuzzy/glob.** `find_similar_files` uses `pkg/fuzzy` (`Matcher.score_only`)
  instead of `SkimMatcherV2`; `match_files_by_glob` and `scan_directory` use the
  pure glob matcher in `qmd.store_state` (`*`, `?`, `[...]`, `\` escape).
- **Ingest.** `scan_directory` walks with the built-in `pkg/walk` package
  (`Options { hidden: true, gitignore: RepoOnly, enter_git: false, sorted: true,
  global_ignore: walk.resolve_global_ignore_env() }`), filters `EXCLUDE_DIRS`
  and the glob, and honors `.gitignore`, `.ignore`, nested ignore files,
  negation, directory rules, `.git/info/exclude`, and global git ignore.
  File symlinks are followed for the file check and mtime (matching Rust's
  `path.is_file()`/`fs::metadata`), directory symlinks are not descended.
  `ingest_collection` returns `(added, updated, removed)` and
  `ingest_collection_note` adds Rust's cliff-guard warning; it takes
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
  CLI only parses flags and formats output. An empty query fails with
  `qmd.error.Error.Context("query is empty")`. `embed_flow` honors the timeout
  deadline and reports cleared/total/embedded/skipped counts and warnings.
- **HTTP dependency.** `package.blood` adds `http` with `.Clock`, `.Fs`,
  `.Net`, `.Process`, `.Random`, `.Scheduler` caps plus grants for
  `http/schedule`, `http/tls`, and `http/tls.io`; `cli/package.blood` expands
  the `qmd` dependency caps to match the CLI's future needs.

## GGUF engine core notes and differences

- **Dependency.** `package.blood` adds `Dep { name: "gguf", source: .Blood }`;
  `package.lock` pins it. `pkg/gguf` supplies header/KV/tensor-table validation
  and `block_layout`; `qmd.gguf_loader` adds the model metadata and tensor
  read helpers.
- **Loader.** `load_header_with` grows a 16 MiB prefix until `gguf.inspect`
  succeeds, so large models are not read whole just to parse the header.
  `load_with` reads the whole file for small models; `read_tensor_with` and
  `read_tensor_rows_with` read exact byte ranges for large tensors.
- **Dequant.** Supported types are F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
  Q8_1, Q4_K, and Q6_K. Unsupported types return `None`/`false`; the three
  cached qmd models use only supported types. Row dequantization has fast
  paths for F32/F16/Q8_0/Q4_K/Q6_K and a generic block loop for the rest.
- **Compute.** `dot_f32` uses `std.simd.f32x8`; `matvec_quant` dequantizes one
  row into a reusable f32 scratch buffer and dots it. `compute_par` splits
  output rows into chunks of 16 and runs the same row kernel on
  `std.tasks.par_for_chunks_mut` (the callback's first argument is the chunk
  index, not the row offset).
- **Tokenizers.** `qmd.tokenizer.tokenize` dispatches on `tokenizer.ggml.model`
  (`llama` → SPM, `t5` → UGM, `gpt2` → BPE). `TokenizeOptions` and
  `DetokenizeOptions` group the llama.cpp flags. Special-token partitioning
  mirrors `tokenizer_st_partition`; EOG token texts (including `</s>`) get the
  CONTROL attribute added even when the GGUF type is NORMAL, matching
  llama.cpp. BPE implements the qwen2 pre-tokenizer (sufficient for Qwen3);
  other BPE pre-tokenizers are not ported. UGM uses the precompiled charsmap
  when present and `std.text` Unicode classification for the rest.
- **Benchmarks.** `blood bench` discovers pure `bench_*` functions in
  `src/bench.blood` and reports median ns/iter at `-O3`. The threading
  benchmark lives in `src/bench_par_tests.blood` because `blood bench` does
  not provide `std.tasks.Tasks`; run it with
  `blood test --release src/bench_par_tests.blood`. Kernels are not yet fused
  (Q8_0/Q4_K/Q6_K dequantize to f32 scratch before the dot), and each row
  allocates no heap in the sequential path but the parallel path allocates one
  scratch buffer per chunk.
- **Embedding graph.** `qmd.embed_graph` follows llama.cpp's
  `gemma-embedding` graph: `load_swa_pattern(6)` with `dense_first=false`
  (`il % 6 < 5` SWA, `il % 6 == 5` global), `causal_attn=false`, symmetric SWA
  mask (`|p1 - p0| <= window/2`), per-layer RoPE base, per-head Q/K RMSNorm,
  GEGLU, post-attention/post-FFN RMSNorm before the residual add, mean pool,
  and `dense_2`/`dense_3` with no activation. The graph returns raw pooled
  vectors (no L2 normalization), matching Rust qmd. `GgufEmbedding` uses
  row-parallel matmuls; `GgufEmbeddingSeq` is the sequential path. The
  sequential wrapper provides `std.tasks.Tasks.Deterministic` but never calls
  the task pool (`par=false`).

## Built-in package replacements (CHIE-27)

Two hand-written pieces were replaced by built-in Blood v0.0.19 packages:

- **Directory scan and ignore matching** (`src/store.blood`): the
  hand-written `src/gitignore.blood` matcher and the `std.fs_ops.walk_dir`
  loop in `Store.scan_directory` were removed. `scan_directory` now drives
  `pkg/walk` (`walk.Options.new([root])` with `hidden: true`,
  `gitignore: walk.GitIgnorePolicy.RepoOnly`, `enter_git: false`,
  `sorted: true`, and `global_ignore: walk.resolve_global_ignore_env()`),
  filters `EXCLUDE_DIRS` and the glob, keeps the sorted walk order, follows
  file symlinks for the file check and mtime, and skips directory symlinks
  and broken symlinks. `Store.scan_directory` and `Store.count_disk_files`
  now need `std.sys.Env` (for global git ignore resolution). The
  `pkg/walk` dependency declares `caps: [.Env, .Fs]` and `allow_ffi: true`
  for the package's Darwin `getattrlistbulk` symbol.
- **CSV output** (`src/formatter.blood`): `escape_csv` and `format_csv` now
  write fields through `pkg/csv` (`csv.Options.rfc4180()` +
  `csv.write_field`). A one-line guard preserves Rust qmd's `escape_csv`
  predicate for a field whose only special byte is a bare `\r` (Rust does
  not quote it; `pkg/csv` does). `format_fixed` score formatting is
  unchanged.

Tests: `src/store_tests.blood` covers MemFs scan integration (nested
`.gitignore`/`.ignore`, negation, directory rules, `.git/info/exclude`,
global git ignore via `$XDG_CONFIG_HOME/git/ignore` and `~/.gitconfig`
`core.excludesFile`, hidden files, `EXCLUDE_DIRS`) and real-FS symlink
behavior; `src/ingest_tests.blood` covers non-UTF8 and ignored-file skips;
`src/formatter_tests.blood` covers CSV quoting edge cases and the CR
predicate; `src/cli/differential_tests.blood` adds a `QMD_DIFF=1` scan
parity test against Rust qmd (including the documented `.rgignore`
divergence). `src/gitignore.blood` and `src/gitignore_tests.blood` were
removed.

## Performance: Metal GPU kernels and benchmark suite (CHIE-36)

The pure-Blood GGUF graphs run on the Apple Metal GPU through the
`blood-metal` `metal` package. The engine is the zero-copy mmap `Infer`
service (`src/infer.blood`, `src/infer_msl.blood`): weights stay in the mapped
GGUF file and kernels dequantize on the fly, with a pure-Blood CPU fallback
for non-Apple or unsupported shapes. The CPU path keeps the fused quantized
kernels (`src/quant.blood`): Q8_0 `i8x16.sdot` dots, Q4_K/Q6_K unpacked once
at load into int8 values plus per-group f32 scales, and row-split/token-tiled
matmuls.

Metal kernels:

- **Zero-copy weights**: `Device.map_file` maps the GGUF file and wraps it in
  a `newBufferWithBytesNoCopy` buffer; no weight upload or dequantization at
  load.
- **GEMM**: f32 MMA Q4_K/Q6_K/Q8_0 GEMMs (128x64 and 64x64 tiles for small
  batches) and f32 GEMM for the BERT/Gemma graphs.
- **Decode GEMVs**: fused QKV (`gemv_qkv_4`), gate+up+SwiGLU
  (`gemv_gate_up_swiglu_4`), Q4_K/Q6_K GEMVs, and norm-fused Q6_K GEMVs;
  Q6_K output and all 28 `ffn_down` tensors are lazily repacked
  (`repack_q6k_rows`) for a faster decode GEMV.
- **Attention**: fused QK-norm+RoPE+KV-write decode attention
  (`attention_decode_g2_rope`) with 8-split combine (`attention_combine8`);
  specialized `attention_bert_r4` (head_dim 64, 4 rows per warp) and
  vectorized `attention_bidir_g3` for Gemma.
- **General-shape fallbacks**: `attention_bidir`, `attention_bert`,
  `gemv_q6k_4`, and `gemv_q6k_norm_4` remain for shapes the specialized
  kernels do not cover; the cached models take the specialized paths.
- **Sampler**: the top-k scan is parallelized across the task pool
  (`sample_token_par`); on the decode path `topk_max`/`topk_collect` return
  the logits within 12.0 of the max for the CPU sampler.

`scripts/bench_vs_rust.py` runs the same corpus and cached GGUF models through
both CLIs and the engines, alternating Rust and Blood samples and reporting
medians. On the M4 Max (32-core GPU, 14 CPU cores, shared with other crew
threads), suite v26 interleaved medians were:

| Benchmark | Rust qmd v1.3.0 | Blood | Blood/Rust | Winner |
| --- | ---: | ---: | ---: | --- |
| CLI startup (`--version`) | 3.54 ms | 3.28 ms | 0.93x | Blood |
| CLI `status` | 4.93 ms | 5.19 ms | 1.05x | Rust |
| CLI `get` | 4.29 ms | 4.53 ms | 1.06x | Rust |
| CLI `ls` | 4.57 ms | 4.49 ms | 0.98x | Blood |
| CLI `search` | 4.89 ms | 4.94 ms | 1.01x | Rust |
| CLI `add` (200 docs, fresh index) | 56.03 ms | 41.51 ms | 0.74x | Blood |
| CLI `update` (no-op) | 15.07 ms | 10.83 ms | 0.72x | Blood |
| CLI `index` (no-op) | 13.67 ms | 10.09 ms | 0.74x | Blood |
| CLI `embed` (200 docs) | 4172.55 ms | 3707.79 ms | 0.89x | Blood |
| CLI `vsearch` (200 docs) | 225.65 ms | 114.01 ms | 0.51x | Blood |
| CLI `query` (cached expansion) | 1039.41 ms | 788.53 ms | 0.76x | Blood |

The Rust column is from suite v26 (Rust qmd v1.3.0 binary, since removed), so
it cannot be re-measured. A fresh 15-sample interleaved run of Blood 1.4.0 vs
Blood 1.3.0 measured startup 1.01x, `status` 1.00x, `get` 1.02x, `ls` 1.00x,
`search` 1.02x, `add` 0.98x, `update` 1.01x, `index` 0.99x, `embed` 0.86x,
`vsearch` 0.54x, and `query` 0.77x (new/old); the three CLI rows where Rust
was ahead are within 0–2% noise, not a 1.4.0 regression.

Blood engine medians (current load): embed 512-token doc 23.41 ms, short
query 3.52 ms, rerank 20 candidates 96.04 ms, generate 300 tokens 1392.4 ms
(interleaved A/B against the previous engine: 1383.9 ms vs 1430.0 ms, ~3.2%
faster), model load 109.5 ms (embed) / 71.6 ms (rerank) / 74.7 ms (generate).

## Seams for next threads

- **GGUF graphs (Phase 3d)**: the EmbeddingGemma graph and GGUF
  `EmbeddingEngine` layers, and the BERT reranker graph (`qmd.rerank_graph`)
  with its GGUF `RerankEngine` layers (`GgufRerank`/`GgufRerankSeq`) are in
  place. Reuse `qmd.embed_graph`'s `matmul_quant_rows`/`matmul_quant_rows_par`,
  `build_rope_table`/`apply_rope_table`, `rms_norm_in_place`,
  `lookup_token_embedding`, and `apply_dense_head`, plus
  `qmd.rerank_graph.matmul_quant_rows_par` (row-split parallel matmul) and
  `qmd.compute.gelu_exact` for the Qwen3 generation graph
  (`qmd.generate_graph`, KV cache + sampler). `qmd.embed.load_default_gguf`
  and `qmd.rerank.load_default_gguf` are the pattern for the generation
  service layer. Fused quantized dot and f16 KV cache are the next performance
  steps.
- **Phase 5 parity audit (done)**: differential coverage now spans CLI
  help/parser/store flows, MCP stdio, and MCP HTTP, and the gated real-model
  test compares Blood against Rust on add/embed/status/search/vsearch/query/
  deep. The MCP server runs on blood-mcp with hand-written `mcp.Tools`
  layers; protocol-level differences are listed in the Phase 5 section
  (alongside SQL error detail, snapshot size, float last digit, small
  embedding/rerank score differences, glob order, pull error text, and
  global git excludes). The root `qmd` package is a library; `verify` is a
  regular dependency so `src/verify/` stays loadable.

## License

MIT OR Apache-2.0, matching the vendored qmd reference. See `LICENSE-MIT` and
`LICENSE-APACHE`.
