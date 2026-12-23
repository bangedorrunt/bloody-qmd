# CHIE-20 — bloodyqmd Phase 3a: GGUF engine core (loader, dequant, kernels, tokenizers)

## Outcome

`bangedorrunt/bloodyqmd` (`main`) now has the Phase 3a GGUF engine core at
commit `7bde2bc` (a follow-up commit adds this report under
`reports/CHIE-20.md`):

- **Dependency** — `package.blood` adds `Dep { name: "gguf", source: .Blood }`;
  `package.lock` updated via `blood pkg lock` (9 verified deps). `pkg/gguf`
  supplies header/KV/tensor-table validation and `block_layout`.
- **`src/gguf_loader.blood`** — `TensorRef`, `ModelMeta`, `Header`,
  `ModelFile`, `arch_key`, `parse_meta`, `parse_tensors`, KV array readers
  (`read_str_array`, `read_f32_array`, `read_i32_array`, `read_u8_array`),
  `header_from_buf`, `load_header_with` (growing 16 MiB prefix),
  `load_with` (whole file), `find_tensor`, `tensor_data`,
  `read_tensor_with`, and `read_tensor_rows_with`.
- **`src/dequant.blood`** — F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1,
  Q4_K, and Q6_K block dequantization, fast row paths for F32/F16/Q8_0/Q4_K/
  Q6_K, generic row fallback, `block_elements`/`block_bytes`/`is_supported`.
- **`src/compute.blood`** — `dot_f32` (`std.simd.f32x8`) + naive reference,
  `matvec_f32`, `matmul_f32`, `matvec_quant`, `matmul_quant`, `rms_norm`,
  `layer_norm`, `sigmoid`, `gelu_tanh`, `silu`, `swiglu`,
  `softmax_in_place`, `rope_neox_at`/`rope_neox_seq`, `SwaType`,
  `AttentionMask`, `mask_allows`, GQA `attention` (causal/SWA), `mean_pool`,
  `cls_head`.
- **`src/compute_par.blood`** — row-parallel `matvec_quant_par` and
  `matmul_quant_par` over `std.tasks.par_for_chunks_mut` (chunk index is the
  callback's first argument; row offset is `chunk_idx * chunk + i`).
- **`src/tokenizer.blood` + `src/tokenizer/{spm,ugm,bpe}.blood`** — GGUF vocab
  loading, token attributes with llama.cpp's EOG CONTROL override (notably
  `</s>`), special-token partitioning, SPM merge tokenizer (EmbeddingGemma),
  UGM Viterbi + XCDA charsmap normalizer (BGE reranker), BPE qwen2
  pre-tokenizer + merges (Qwen3), GPT-2 byte map, `token_to_piece`/
  `detokenize` with `clean_spaces`, `TokenizeOptions`/`DetokenizeOptions`,
  and the `qmd.chunk.Tokenizer` adapter.
- **Fixtures** — `fixtures/dequant.json` (46 reference blocks: real model
  blocks + synthetic edge cases), `fixtures/tiny.gguf` (loader metadata/tensor
  test), and `fixtures/tokenizers/*.gguf.z` + `*.json` (tokenizer-only GGUFs
  zlib-compressed; 47 corpus cases × 3 modes for all three models from
  `llama-tokenize` 0.9.0 build 12110). `fixtures/README.md` records
  provenance and regeneration notes.
- **Tests** — `dequant_tests.blood` (fixture parity + block-layout/random-block
  properties), `compute_tests.blood` (dot/matmul/quant matvec vs naive,
  attention-mask invariants, softmax, RoPE norm), `compute_par_tests.blood`
  (parallel vs sequential), `gguf_loader_tests.blood` (tiny.gguf metadata,
  tensors, row reads, clean failures), `tokenizer_tests.blood` (47 × 3 × 3
  exact parity, byte map, partitioning, detokenization, determinism/count/
  roundtrip properties), `bench_par_tests.blood` (threading benchmark).
  Total suite: 276 tests.
- **Benchmarks** — `src/bench.blood` provides `blood bench` microbenchmarks:
  `bench_dot_f32`, `bench_matvec_f32`, `bench_matvec_q8_0`,
  `bench_matvec_q4_k`, `bench_matvec_q6_k`, `bench_matmul_q8_0` (batch 8).
  `src/bench_par_tests.blood` is the threading benchmark/correctness test.
- **Docs** — README updated to Phase 3a status, 276 tests, module map,
  engine-core verification, measured numbers, engine notes/differences, and
  updated seams. `docs/gguf-inference-plan.md` gains a Phase 3a status section
  and updated benchmark table.

Gate results (Blood 0.0.19, Mikasa macOS arm64):

- `blood check` — exit 0 (`ok: check`).
- `blood test` — exit 0 (`listed=0 picked=276 executed=143 passed=276 failed=0
  skipped=0 refused=0 cached=133`).
- `blood lint src cli/src` — exit 0 (`ok: 0 lint findings`).
- `blood build` — exit 0 (`ok: built qmd.main -> qmd`).
- `blood bench` — exit 0, 6 benchmarks (-O3). Latest run (median ns/iter):
  `bench_dot_f32` 56.08 ns (27.4 GFLOP/s), `bench_matvec_f32` 46,984 ns
  (25.1 GFLOP/s), `bench_matvec_q8_0` 91,268 ns (12.9 GFLOP/s),
  `bench_matvec_q4_k` 109,900 ns (10.7 GFLOP/s), `bench_matvec_q6_k`
  126,229 ns (9.3 GFLOP/s), `bench_matmul_q8_0` 696,479 ns (13.6 GFLOP/s).
  Across runs Q8_0 matvec was 82,467–91,268 ns (12.9–14.3 GFLOP/s), meeting
  the ≥10 GFLOP/s single-thread gate.
- `blood test --release src/bench_par_tests.blood` — exit 0. Release probe on
  768×768 Q8_0 matvec: sequential 5.1–5.9 GFLOP/s, parallel 18.2–21.4 GFLOP/s,
  speedup 3.1–4.2× under the test harness (debug probe: 7.9×).

### Documented differences and limitations

- **Loader** — `load_header_with` grows a 16 MiB prefix until `gguf.inspect`
  succeeds; `load_with` reads the whole file for small models, while
  `read_tensor_with`/`read_tensor_rows_with` read exact ranges for large
  tensors. No mmap.
- **Dequant** — only F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q4_K, and
  Q6_K are supported; other GGML types return `None`/`false`. The three cached
  qmd models use only supported types.
- **Kernels** — `matvec_quant` dequantizes one row into a reusable f32 scratch
  buffer and dots it; kernels are not yet fused (no quantized-activation dot).
  `compute_par` allocates one scratch buffer per chunk. `blood bench` does not
  provide `std.tasks.Tasks`, so the threading benchmark lives in a release
  test rather than a `bench_*` function.
- **Tokenizers** — `TokenizeOptions`/`DetokenizeOptions` group the llama.cpp
  flags. EOG token texts (including `</s>`) get CONTROL added even when the
  GGUF type is NORMAL, matching llama.cpp. BPE implements only the qwen2
  pre-tokenizer (sufficient for Qwen3); other BPE pre-tokenizers are not
  ported. UGM uses the precompiled charsmap when present and `std.text`
  Unicode classification otherwise. `clean_spaces` and UGM normalization mean
  detokenization is not a byte-exact roundtrip for arbitrary whitespace or
  unknown characters; the roundtrip property covers clean text, and fixture
  parity is exact against `llama-tokenize`.

## PR

No PR — direct push to `main` per crew rules. Commit `7bde2bc` on
`bangedorrunt/bloodyqmd` (`git push origin HEAD:refs/heads/main`). A follow-up
commit adds this report under `reports/CHIE-20.md`.

## Needs

None. Phase 3a is complete and green. Next phases: 3b EmbeddingGemma graph
(mean pool + dense head), 3c BGE BERT cls-head rerank, 3d Qwen3 generation
(KV cache + sampler), then engine/CLI/MCP integration. Fused quantized dot and
f16 KV cache are the next performance steps.

## Cost

One crew thread (deepseek flash), no subagents, no external spend, no network
model downloads. Local compute: Blood check/test/lint/build/bench plus fixture
generation from the cached models and `llama-tokenize`; all committed tests
run offline from `fixtures/`.

## Lesson

- Blood's `std.tasks.par_for_chunks_mut` callback receives the **chunk index**,
  not the element offset; compute `chunk_idx * chunk_len + i`. Passing the
  index as an offset silently corrupts rows after the first chunk.
- `blood bench` discovers only pure `bench_*` functions with signature
  `fn <name>(mut b: std.perf.Bencher) -> u64`; a `needs` clause drops it from
  discovery, and `provide { std.tasks.PoolTasks }` is rejected outside an
  entry root. Keep service-bearing benchmarks in release tests.
- llama.cpp's EOG token handling ORs CONTROL onto token attributes even for
  NORMAL tokens such as `</s>`; without that override, special-token
  partitioning and `no_parse` parity diverge on Qwen3 and EmbeddingGemma.
- `blood test --release` and `blood bench` can report different throughput on
  the same kernel; use `blood bench` for the single-thread gate and the
  release test for threading speedup.
