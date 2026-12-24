# CHIE-36 — bloody-qmd performance: fused quantized kernels + benchmark suite

## Outcome

Optimized the pure-Blood GGUF inference engine and CLI, and added an
interleaved Blood-vs-Rust benchmark suite.

**Engine changes**

- New `src/quant.blood`: fused quantized kernels.
  - Q8_0 weights keep packed bytes; f16 block scales pre-converted to f32 at
    load. Activations quantized to Q8_0 blocks and dotted with `i8x16.sdot`;
    two-pass hi/lo activation quantization for ~16-bit precision where parity
    requires it.
  - Q4_K/Q6_K weights unpacked once at load into int8 + per-group f32
    scales/mins (`FastWeight`), so the hot loop is straight `sdot` with
    `f32x4` accumulation and a precomputed min term (`xm`).
  - Row-split matmul for small batches; 4-token-tiled token-split matmul for
    large batches (embedding/rerank) so each weight row is read once per four
    tokens.
  - `matmul_fast_par`/`matmul_fast_seq` dispatchers; fallback to the generic
    dequantizing matmul for F32/legacy types (tiny fixtures unchanged).
- `src/compute.blood`: `dot_f32` with four `f32x8` accumulators, `axpy_f32`,
  vectorized RMSNorm/LayerNorm.
- `src/compute_par.blood`: `attention_par` (query-position split, vectorized
  `axpy`).
- `src/embed_graph.blood`: `FastWeight` fields, `prepare_span`, parallel
  matmuls, parallel RMSNorm/GEGLU/residual, `attention_par`. Document
  embeddings use single-pass Q8_0 activations (cosine parity > 0.999); query
  embeddings keep two-pass for score parity < 1e-4.
- `src/rerank_graph.blood`: `FastWeight` fields, parallel matmuls, parallel
  exact GELU, `attention_par`; two-pass activations (logit parity < 1e-3).
- `src/generate_graph.blood`: `FastWeight` fields, `matvec_fast`; two-pass
  activations (8 greedy + 8 sampled tokens exact).
- `src/store.blood`: `ingest_collection_note` wraps the whole ingest in one
  transaction; fresh databases create the full v2 schema (tables, indexes,
  FTS5 table, triggers, `user_version = 2`) in one transaction; `search_fts`
  uses a streaming single-term counter (`count_single_terms`) that stems into
  a fixed buffer and counts query-term hits without per-token allocations.
- `src/store_fts.blood`: `count_single_terms`, `bm25_single_terms`,
  `fts_porter_stem_bytes`; `src/store_fts_tests.blood` checks exact
  equivalence with `tokenize` + `count_phrase_hits` + `bm25_magnitude`.
- New `src/quant_tests.blood` (correctness + gated Q8_0 matmul benchmark),
  `src/bench_load_tests.blood` (gated model load timing), and
  `scripts/bench_vs_rust.py` (interleaved Blood-vs-Rust suite).

**Benchmark results** (M4 Max, 14 cores, shared with other crew threads, load
average 5-9; interleaved medians from `scripts/bench_vs_rust.py`):

| Benchmark | Rust qmd v1.3.0 | Blood | Blood/Rust | Winner |
| --- | ---: | ---: | ---: | --- |
| CLI startup (`--version`) | 5.00 ms | 2.55 ms | 0.51x | Blood |
| CLI `status` | 6.76 ms | 5.24 ms | 0.78x | Blood |
| CLI `get` | 5.97 ms | 4.86 ms | 0.81x | Blood |
| CLI `ls` | 5.97 ms | 4.87 ms | 0.82x | Blood |
| CLI `search` | 6.40 ms | 7.25 ms | 1.13x | Rust |
| CLI `add` (200 docs, fresh index) | 71.41 ms | 85.99 ms | 1.20x | Rust |
| CLI `update` (no-op) | 11.22 ms | 10.63 ms | 0.95x | Blood |
| CLI `index` (no-op) | 11.36 ms | 10.31 ms | 0.91x | Blood |
| CLI `vsearch` (200 docs) | 241.58 ms | 134.67 ms | 0.56x | Blood |
| CLI `embed` (200 docs) | 7491.97 ms | 53770.35 ms | 7.18x | Rust |
| CLI `query` (cached expansion) | 1290.74 ms | 24352.79 ms | 18.87x | Rust |
| Engine embed, 512-token doc | 38.43 ms | 732.57 ms | 19.06x | Rust |
| Engine embed, short query | 8.00 ms | 32.71 ms | 4.09x | Rust |
| Engine rerank, 20 candidates | 503.87 ms | 4272.29 ms | 8.48x | Rust |
| Engine generate, 300 tokens | 1570.98 ms | 9069.65 ms | 5.77x | Rust |

Improvements over the pre-CHIE-36 Blood baseline: embed 512 tokens
1240 ms → 733 ms (1.7x), query embed 81 ms → 33 ms (2.5x), rerank 20
5540 ms → 4272 ms (1.3x; 3563 ms in a quieter run), generate 300 tokens
33880 ms → 9070 ms (3.7x; 7014 ms in a quieter run), embed 200 docs
62 s → 54 s (51 s in a quieter run), add 200 docs 266 ms → 86 ms (3.1x).

**Gates**

- `blood check` — ok.
- `blood test` — 477 picked, 477 passed, 0 failed, 0 refused.
- `blood lint src cli/src` — exit 0, no warnings/errors (advice only).
- `blood build` — ok (`./qmd --version` → `qmd 1.3.0`).
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood` — 4/4 passed.
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood` — 2/2 passed.
- `QMD_PARITY_REAL=1 blood test --release src/generate_graph_tests.blood -k 'parity: real'` — passed (8 greedy + 8 sampled tokens exact).
- `blood test --release src/rerank_graph_tests.blood -k 'parity: real'` — passed (logit diff < 1e-3).
- `blood test --release src/embed_graph_tests.blood -k 'parity: real'` — passed (doc cosine > 0.999, query score diff < 1e-4).

**Remaining gaps (honest)**

- Rust qmd runs the GGUF models on llama.cpp's Metal GPU; pure Blood is
  CPU-only (`pkg/gpu` has no Metal backend; `blood-metal` is FFI, rejected by
  the no-FFI rule). The CPU `sdot` ceiling is ~181 GFLOP/s per core versus
  several TFLOP/s on the GPU, so embed/rerank/generate and the model-bound
  `embed`/`query` CLI commands cannot be matched on CPU. Closing them would
  require a pure-Blood GPU backend (not available in Blood 0.0.19).
- `add` on a fresh index pays bsqlite's WAL-mode switch (~30-60 ms on a new
  database) versus C SQLite's ~1 ms; per-document ingest is faster than Rust.
- `search` computes BM25 in Blood because bsqlite has no `bm25()` function.
  The streaming single-term counter removes per-token allocations (verified
  by unit test); a clean re-measurement was blocked by machine saturation
  (load average 16 from other crew threads) at the end of the run.
- `query` is dominated by two-pass reranking of ~800-token snippets and Qwen3
  expansion on CPU; Rust does both on the GPU.

## PR

Committed and pushed directly to `bangedorrunt/bloody-qmd` `main` (no PR).

## Needs

None. If the "beat Rust on every benchmark" bar must include the GPU model
benchmarks, a decision is needed on whether a pure-Blood GPU backend is in
scope (Blood 0.0.19 has no Metal backend in `pkg/gpu`).

## Cost

~2.5 hours of agent time; no external spend.

## Lesson

- Two-pass Q8_0 activation quantization (hi/lo residual) is the minimum
  precision that keeps embed query-score, rerank logit, and generate sampled
  token parity; single-pass is ~2x faster but fails all three parity tests.
- 4-token tiling in token-split matmuls cuts weight traffic 4x for
  embedding/rerank batches.
- bsqlite's `PRAGMA journal_mode = WAL` on a fresh database costs ~30-60 ms;
  fresh-schema creation should be one transaction, and `add` on a fresh index
  is dominated by that switch.
- The shared machine was heavily contended by other crew threads (load 5-16);
  interleaved medians are required for any meaningful comparison.
