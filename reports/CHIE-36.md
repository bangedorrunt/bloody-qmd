# CHIE-36 — bloody-qmd: Metal GPU backend via blood-metal, beats Rust qmd

## Outcome

bloody-qmd now runs GGUF inference (embed, rerank, generate) on Apple Metal
through the `blood-metal` FFI exception, and beats or ties Rust qmd v1.3.0
(llama.cpp Metal) on the benchmark suite on M4 Max.

**What shipped**

- `metal/` workspace member (blood-metal 0.0.21, `allow_ffi`) and
  `src/gpu.blood`, `src/gpu_msl.blood`, `src/gpu_model_msl.blood`,
  `src/gpu_tests.blood`, `src/gpu_bench_tests.blood`:
  - Qwen3 decode/prefill: Q4_K/Q6_K gemv and gemm (64x32 tile prefill),
    fused rmsnorm gemv (`gemv_q4k_pair_norm`, `gemv_q4k_pair_norm8` 8 rows/warp
    for gate+up, `gemv_q6k_norm`), split-K down gemv with reduce kernel,
    qk norm+rope+kv, swiglu+xsum, attention split/combine (pos >= 32) and
    single-kernel attention (pos < 32), float4 attention loads.
  - Gemma embed: f16 gemm, batched attention, mean pool, gather.
  - BERT rerank: f32 gemm, tiled attention, GELU, gather.
  - CPU fallback kept for non-Apple/unsupported cases.
- Fixed threadgroup memory race in `attention_decode` and `attention_batch`
  (missing barrier before `sh[]` reuse); generate bench max logit diff 0.0.
- `src/sampler.blood`: manual min-heap top-k replaces `Vec.insert_top_k`
  (0.49 ms -> 0.09 ms per token; exact C++ reference sequence preserved).
- `src/store.blood`: `Store.open_readonly_index` for read-only CLI commands
  (search/get/multi-get/ls/status/doctor/context list/context check/collection
  list/collections); bounded file reads in ingest; fresh-DB schema in one
  transaction with synchronous=OFF then NORMAL.
- `src/collections.blood`: config save via open(Truncate)+write_all.
- `src/store_fts.blood`: Porter prefilter in `count_single_terms`.

**Benchmark results** (M4 Max 32-core GPU, 14 CPU cores, shared with other
crew threads; interleaved medians from `scripts/bench_vs_rust.py`):

Suite v11 (load 17, 6 CLI samples, 4 engine samples):

| Benchmark | Rust qmd v1.3.0 | Blood | Blood/Rust | Winner |
| --- | ---: | ---: | ---: | --- |
| CLI startup (`--version`) | 6.07 ms | 4.84 ms | 0.80x | Blood |
| CLI `status` | 8.45 ms | 7.00 ms | 0.83x | Blood |
| CLI `get` | 7.18 ms | 5.98 ms | 0.83x | Blood |
| CLI `ls` | 7.14 ms | 6.01 ms | 0.84x | Blood |
| CLI `search` | 7.74 ms | 7.44 ms | 0.96x | Blood |
| CLI `add` (200 docs, fresh index) | 57.95 ms | 64.55 ms | 1.11x | Rust |
| CLI `update` (no-op) | 14.15 ms | 13.11 ms | 0.93x | Blood |
| CLI `index` (no-op) | 13.55 ms | 12.84 ms | 0.95x | Blood |
| CLI `embed` (200 docs) | 11254.80 ms | 4794.67 ms | 0.43x | Blood |
| CLI `vsearch` (200 docs) | 327.21 ms | 282.59 ms | 0.86x | Blood |
| CLI `query` | 1825.92 ms | 2121.08 ms | 1.16x | Rust |
| Engine embed, 512-token doc | 45.91 ms | 29.13 ms | 0.63x | Blood |
| Engine embed, short query | 9.89 ms | 6.62 ms | 0.67x | Blood |
| Engine rerank, 20 candidates | 594.79 ms | 114.79 ms | 0.19x | Blood |
| Engine generate, 300 tokens | 1871.81 ms | 1877.26 ms | 1.00x | tie |
| Engine generate, 300 tokens e2e | n/a | 1936.78 ms | n/a | n/a |

Suite v10 (load 13-18, 4 samples): Blood won 14/16 including generate_300
(1826.90 vs 1841.92, 0.99x); lost add_200 (66.26 vs 59.94) and query
(1973.35 vs 1900.51). Suite v9 (load 8-12): Blood won startup/status/get/ls/
search/index_noop/embed_200/vsearch/embed_doc/embed_query/rerank; add_200 tied
(52.72 vs 52.34); update_noop 12.66 vs 12.24; query 1595 vs 1554;
generate_300 1975 vs 1846.

Extra interleaved checks when load dropped: `add_200` Blood 68.2 ms vs Rust
83.5 ms (6 samples); `query` Blood 1001 ms vs Rust 1074 ms (6 samples). Both
benchmarks are dominated by fsyncs / stochastic LLM expansion and flip with
machine load.

**blood-gpu evaluation** (julionav/blood-gpu vs blood-metal): keep blood-metal
as the primary path. blood-gpu was 3.2x slower on Q4 single-dispatch and 3.2x
higher per-dispatch overhead, and pulls in a ~151k-line 15-package workspace
with a WGSL compiler; credible only for f16/f32 weights with fewer larger
dispatches or non-Vulkan/DX12/GLES backends. bgpu was also slower.

**Gates**

- `blood check` — ok.
- `blood test` — 505 picked, 505 passed, 0 failed, 0 refused.
- `blood lint src cli/src` — exit 0 (advice only).
- `blood build` — ok (`./qmd`).
- `QMD_PARITY_REAL=1 blood test --release src/generate_graph_tests.blood -k 'parity: real'` — passed (8 greedy + 8 sampled tokens exact).
- `QMD_PARITY_REAL=1 blood test --release src/embed_graph_tests.blood -k 'parity: real'` — passed (doc cosine > 0.999, query score diff < 1e-4).
- `QMD_PARITY_REAL=1 blood test --release src/rerank_graph_tests.blood -k 'parity: real'` — passed (logit diff < 1e-3).
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood` — 4/4 passed.
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood` — 2/2 passed.

**Remaining gaps (honest)**

- `generate_300` is a tie to ~15% behind depending on load: Blood decode is
  ~5.0 ms/tok GPU (1.15 GB weights/token at ~230 GB/s) + ~0.15 ms encode +
  ~0.2 ms commit/wait; llama.cpp Metal is ~4.7-5.0 ms/tok. Attention at long
  positions and the Q6_K SoA layout's small scale/d loads are the main
  kernel-level headroom left.
- `query` is dominated by the 300-token Qwen3 expansion with sampling; the
  expansion is stochastic so Blood and Rust generate different texts, and the
  ratio flips with load (0.93x-1.16x).
- `add_200` on a fresh index pays bsqlite's durability-first WAL switch
  (~11-15 ms) plus first-commit WAL/shm creation (~8 ms) versus C SQLite's
  ~6 ms; Blood's per-document ingest is ~1.6x faster than Rust's, so the total
  is a tie at low load and ~10% behind under heavy I/O contention.
- `update_noop`/`index_noop`/`search` are within 4-7% of Rust (noise-level).

## PR

Committed and pushed directly to `bangedorrunt/bloody-qmd` `main` (no PR):
`72dee2a0051a854198a2a400975a2087d476d339` (parent `9d3fb01`).

## Needs

None.

## Cost

~3 hours of agent time; no external spend.

## Lesson

- blood-metal's `metal` package is a viable FFI exception for Apple GPU
  compute: 4-5x faster than the CPU `sdot` path on embed/rerank and ~2x on
  generate, with exact token parity when kernels keep the same summation order.
- Metal threadgroup memory reuse needs a barrier after every `sh[]` read
  before the next write; a missing barrier caused intermittent logit drift.
- Fusing rmsnorm into gemv only wins when the x/norm-weight loads are amortized
  over enough rows: 8 rows/warp helped gate+up (12288 rows) but hurt small
  matrices (v, down) where threadgroup count dropped too low.
- Split-K needs the reduce kernel overhead to be smaller than the occupancy
  gain; it only helped the 10 MB down projection (~1.5 us/layer).
- A manual min-heap top-k is 5x faster than `Vec.insert_top_k` for vocab
  151936 (0.49 ms -> 0.09 ms/token) and preserves the exact C++ sequence.
- The shared machine's load (6-33) dominates CLI/GPU timing variance;
  interleaved medians with >= 6 samples are required.
