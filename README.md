# bloodyqmd

A pure-Blood port of [qmd](https://github.com/bangedorrunt/qmd) v1.3.0 — a
local-first knowledge-base search engine. No Rust, no C, no FFI: the library,
CLI, verification harness, and (planned) GGUF inference engine are all Blood.

**Status: Phase 0 — scaffold, pure core, verification harness, and GGUF
feasibility study.** The pure core modules are ported and tested; the CLI is a
version/usage stub; storage, search, GGUF inference, and the MCP server land in
later phases. The offline gates (`blood check`, `blood test`, `blood lint`,
`blood build`) are green.

## Requirements

- Blood 0.0.19 (`export PATH="$HOME/.blood/bin:$PATH"`).
- No other runtime dependencies. `pkg/yaml` and `pkg/verify` are resolved from
  the Blood package registry (cached under `.blood/pkgs/`).
- The cached GGUF models under `~/.cache/qmd/models/` are only needed by the
  future inference engine; Phase 0 does not load them.

## Build, test, lint

```bash
export PATH="$HOME/.blood/bin:$PATH"

blood check          # type/ownership/effect check
blood test           # 146 tests (unit, property, model conformance, mutation)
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
| `package.blood` | Root package `qmd` (library): deps `yaml` + `verify`, batches `qmd` and `tests`. |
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
| `src/formatter.blood` | `Format` (JSON/CSV/XML/MD/Files/CLI/explain), `FormatOptions`, `ResultRow`, result/document formatting, escaping, hyperlinks, editor URIs, fixed float formatting. |
| `src/generate.blood` | `QueryExpander`/`TextGenerator` traits, expansion prompt, LLM output parsing, `expand_query_with`. |
| `src/model.blood` | `ModelSpec` (`EMBED`/`RERANK`/`GENERATE`), HF URI parse/URL, cache paths, `ModelCacheState` pin state machine. |
| `src/models/manager.blood` | `MODEL_LIST`, mirror priority, `ModelManager` (paths, list, download URL, remove, clean). |
| `src/hardware.blood` | macOS `sysctl` / Linux `/proc/meminfo` parsers and `total_memory`. |
| `src/doctor.blood` | `Level`, `Check`, `PathForm`, path classification, collection checks, model-pin check. |
| `src/verify/chunk_model.blood` | `pkg/verify` model of `SmartChunker` line chunking: state invariants, conformance SUT, broken SUTs. |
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

`src/verify/chunk_model_tests.blood` contains 11 model tests. Input-shaped
logic (parsers, heuristics, formatting, tokenizers) uses property tests and
fixtures in the sibling test files.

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

## Seams for next threads

- **Store** (SQLite schema, documents/chunks/vectors, FTS5/BM25, vector
  search): consume `qmd.document.Document`/`SearchResult`/`SearchSource`,
  `qmd.chunk.Chunk`/`PreparedChunk`, `qmd.chunker.SmartChunker`,
  `qmd.collections.Config`/`ConfigManager`, `qmd.config.*`, `qmd.path.*`,
  `qmd.ingest.*`, and `qmd.search.*` (FTS5 sanitization/query building, BM25
  normalization, RRF, score normalization, snippets).
- **Search** (BM25/vector/hybrid/query expansion/rerank): consume
  `qmd.search.Query`/`QueryType`, `qmd.generate.QueryExpander`/`TextGenerator`,
  `qmd.formatter.*`, and `qmd.model.*`.
- **GGUF engine**: `docs/gguf-inference-plan.md`; implement `Tokenizer` for
  `qmd.chunk.Tokenizer`, and `TextGenerator` for `qmd.generate.TextGenerator`.
- **CLI + MCP**: `cli/src/main.blood` is the `qmd.main` entry; the root `qmd`
  package is a library. External consumers load `qmd.*` modules; `verify` is a
  regular dependency so `src/verify/` stays loadable.
- **Parity audit**: differential harness against the Rust qmd binary and live
  tests with the cached models.

## License

MIT OR Apache-2.0, matching the vendored qmd reference. See `LICENSE-MIT` and
`LICENSE-APACHE`.
