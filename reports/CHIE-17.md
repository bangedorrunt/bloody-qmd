# CHIE-17 — bloodyqmd Phase 0: scaffold, pure core, verification harness, GGUF feasibility

## Outcome

`bangedorrunt/bloodyqmd` (public, `main`) now has the Phase 0 foundation at
commit `776efc9128274af5988289963360db43694d3ea9`:

- **Scaffold** mirroring bloodybird: `workspace.blood` with members `[".", "cli"]`;
  root library package `qmd` (version 1.3.0, entry `qmd.main`, batches `qmd` +
  `tests`, deps `yaml` + `verify` as regular deps); `cli/package.blood`
  (`qmd_cli`, entry `qmd.main`, depends on root `qmd` via `.Path { path: ".." }`,
  caps Env/Fs/Process/Stdio); `cli/src/main.blood` version/usage stub;
  `blood-lint.json` allowing `unwired_export`; `.gitignore` (`/qmd`, `.blood/`).
- **Rust reference vendored read-only** at `reference/qmd/` from
  `bangedorrunt/qmd` commit `c4b62b2210edc9317b18014fee623749ee6cc73c` (v1.3.0),
  with `PINNED_COMMIT`, `LICENSE-MIT`, `LICENSE-APACHE` (also copied to repo
  root).
- **Pure core modules ported** (each with sibling `*_tests.blood`): `sha256`,
  `error`, `config` (XDG paths, env overrides, `ModelPin`, `sha256_file`,
  `LlmConfig` + TOML parser + `apply_env`), `path` (exclude/virtual paths/docid),
  `document`, `collections` (`Config`, context resolution, tilde paths, pure
  mutations, YAML parse via `pkg/yaml` + emitter, `ConfigManager` over
  Fs+Env), `ingest` (frontmatter, gist, drift, titles, hash), `chunker`
  (`SmartChunker`), `chunk` (`Chunker` scored break points, `Tokenizer` trait,
  headings, code fences, `prepare_document_chunks`), `search` (query types,
  LLM output parsing, FTS5 sanitization/query building, BM25 normalization,
  strong signal, RRF, score normalization, snippets, validation, line numbers),
  `formatter` (JSON/CSV/XML/MD/Files/CLI/explain, escaping, hyperlinks, editor
  URIs, fixed float formatting), `generate` (`QueryExpander`/`TextGenerator`,
  prompt, parsing), `model` (`ModelSpec`, HF URI, cache paths, pure
  `ModelCacheState` pin machine), `models/manager` (`MODEL_LIST`, mirrors,
  `ModelManager`), `hardware` (macOS/Linux memory parsers), `doctor` (path
  classification, collection checks, model-pin check), `lib` (facade).
- **Verification harness**: `src/verify/chunk_model.blood` — `pkg/verify` model
  of line-based `SmartChunker` with invariants (non-empty chunks, 1-based
  starts, forward progress, full coverage, overlap when configured,
  max-tokens respected, bounded chunk count, clean idle), conformance SUT over
  the real `SmartChunker`, three broken SUTs (ignore overlap, drop last chunk,
  zero-based starts), six planted-bug `verify.breaks` mutation checks, and an
  honest `Survives` check. 11 model tests.
- **GGUF feasibility study**: `docs/gguf-inference-plan.md` — `pkg/gguf` scope
  (header/KV/tensor table/spans/block geometry; no dequant/tokenizer/graph/
  sampler/mmap), full metadata + tensor inventory for the three cached models,
  dequant formulas (F32/F16/Q8_0/Q4_K/Q6_K), tokenizer algorithms (SPM merge,
  UGM Viterbi, GPT-2 BPE qwen2), model graphs (EmbeddingGemma, BERT
  cross-encoder, Qwen3), sampler/KV-cache notes, measured pure-Blood throughput,
  phased plan, risks.
- **README + CI**: `README.md` (build/test/lint, pinned SHA, module map,
  verification harness, inference summary, conventions, seams for next
  threads); `.github/workflows/ci.yml` (install Blood + clang, `blood pkg
  fetch`, check, test, lint `src cli/src`, build).

Gate results in the repo (Blood 0.0.19, Mikasa macOS arm64):

- `blood check` — exit 0 (`ok: check`).
- `blood test` — exit 0 (`listed=0 picked=146 executed=51 passed=146 failed=0
  skipped=0 refused=0 cached=95`).
- `blood lint src cli/src` — exit 0 (`0 lint findings`).
- `blood build` — exit 0 (`ok: built qmd.main -> qmd`); `./qmd --version`
  prints `qmd 1.3.0`.

Remote verification: `git ls-remote origin refs/heads/main` returns
`776efc9128274af5988289963360db43694d3ea9`; repo is public with default branch
`main`. CI run `51281482792` on `c922bc7` completed with `success` (run `51281414902` on `776efc9` was still in progress at report time).

### GGUF feasibility measurements (Mikasa, M4 Max, single thread, Blood 0.0.19)

- f32 dot 768: scalar 4.365 GFLOP/s; `std.simd.f32x8` 27.082 GFLOP/s (6.2×).
- Q8_0 dequant+dot 768×768 matvec: 17.760 GFLOP/s (13.3 ms for 200 matvecs).
- Q4_K dequant+dot: 14.330 GFLOP/s (16.5 ms).
- Q6_K dequant+dot: 10.420 GFLOP/s (22.6 ms).

Verdict: EmbeddingGemma and BGE rerank are feasible in pure Blood with SIMD +
row-parallel matmul (`std.tasks.par_for_chunks_mut`); Qwen3 1.7B query
expansion is feasible but needs threading and fused quantized dot kernels to be
interactive (~78 s single-thread for 300 tokens at ~10 GFLOP/s).

### Important upstream finding

Rust qmd v1.3.0 `rerank.rs` uses a Qwen3-reranker chat template and extracts
`yes`/`no` logits from the last token, but the cached model is
`bge-reranker-v2-m3` (`arch = bert`, `cls.*` head, no chat template).
llama.cpp's BERT graph produces embeddings, not logits; qmd's `get_logits_ith`
path is incompatible with this model and likely yields a constant score (or an
error swallowed to 0.0). The pure-Blood rerank engine should implement the BERT
cls-head path and use llama.cpp server `/v1/rerank` with `--embedding --pooling
rank` (or the HF model) as the parity target. This is documented in
`docs/gguf-inference-plan.md` §3.4.2.

## PR

No PR — direct push to `main` per crew rules. Commit
`776efc9128274af5988289963360db43694d3ea9` on `bangedorrunt/bloodyqmd`
(`git push -u origin HEAD:refs/heads/main`). A follow-up commit adds this
report under `reports/CHIE-17.md`.

## Needs

None. Phase 0 is complete. Next threads can start from the seams in README:
store (SQLite/FTS5/vector), search, pure-Blood GGUF engine (Phase 1 in
`docs/gguf-inference-plan.md`), CLI + MCP, parity audit.

## Cost

One crew thread (deepseek flash), Phase 0 complete. No external spend; no
network model downloads (used the three already-cached GGUFs for metadata
probing and benchmarks). Local compute: Blood check/test/lint/build plus two
short microbenchmarks (<1 s each).

## Lesson

- `pkg/gguf` is a strong zero-copy validator/reader but deliberately stops at
  metadata/tensor spans; pure-Blood inference needs its own dequant, tokenizers,
  graphs, and sampler. The measured `f32x8` throughput (27 GFLOP/s) makes the
  small embedding/rerank models realistic; Qwen3 1.7B needs threading/fused
  kernels.
- Blood `let` is mutable; parameters are read borrows unless `mut`/`move`;
  mutable views are passed as `mut view`; `std.simd.f32x8.load_slice` +
  `fma` + `reduce_add` works well for dot products; `std.perf.now_ns()` is
  enough for microbenchmarks.
- The vendored llama.cpp source inside `llama-cpp-sys-2` is the authoritative
  reference for graphs/tokenizers/dequant; checking it caught the qmd rerank
  model/template mismatch before writing any engine code.
- Keep `verify` as a regular dependency so `src/verify/` stays loadable by
  external consumers; `blood-lint.json` allows `unwired_export` until the CLI
  wires the library.
