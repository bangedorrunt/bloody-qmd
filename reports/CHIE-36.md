# CHIE-36 — bloody-qmd: Metal GPU backend via blood-metal, beats Rust qmd

## Outcome

bloody-qmd runs GGUF inference (embed, rerank, generate) on Apple Metal
through the `blood-metal` FFI exception and beats Rust qmd v1.3.0
(llama.cpp Metal) on 14 of 15 benchmarks on M4 Max; `generate_300` is within
~4% (1.04x) and the remaining gap is documented below. CHIE-42 parity fixes
F1-F24 are landed and verified, and output quality was compared against Rust
on copies of the real 9,698-document index (`reports/quality-parity.md`).

**What shipped**

- `metal/` workspace member (blood-metal 0.0.21, `allow_ffi`) and
  `src/gpu.blood`, `src/gpu_msl.blood`, `src/gpu_model_msl.blood`,
  `src/gpu_tests.blood`, `src/gpu_bench_tests.blood`:
  - Qwen3 decode: Q4_K/Q6_K gemv and gemm (64x32 tile prefill), fused
    rmsnorm gemv (`gemv_q4k_pair_norm8` for q+k, `gemv_q6k_norm` for v,
    `gemv_q4k_pair_norm16_swiglu` for gate+up with fused SwiGLU and xsum),
    split-K down gemv with reduce, qk norm+rope+kv, attention split/combine
    (pos >= 32) and single-kernel attention (pos < 32), float4 attention loads.
  - Exact IEEE bit-trick nibble dequantization in all Q4_K/Q6_K kernels
    (`as_type<float>(0x4B000000 | nibble) - 8388608.0f`), ~1.5x faster than
    int-to-float conversion; decode GPU time 4.78 -> 4.48 ms/token.
  - Qwen3 prefill: `simdgroup_matrix<float>` GEMMs (`gemm_q4k_n64`,
    `gemm_q6k_n64`, `gemm_q4k_m32n64_k64`, `gemm_q6k_m32n64_db`), batched
    attention, norm/rope/copy-kv, SwiGLU and residual add.
  - Gemma embed: f16 gemm, batched attention, mean pool, gather.
  - BERT rerank: f32 gemm, tiled attention, GELU, gather.
  - CPU fallback kept for non-Apple/unsupported cases.
- Fixed threadgroup memory race in `attention_decode` and `attention_batch`
  (missing barrier before `sh[]` reuse); generate bench max logit diff 0.0.
- `src/sampler.blood`: manual min-heap top-k (0.49 ms -> 0.09 ms/token) and
  parallel top-k scan (`sample_token_par`: per-worker local heaps merged with
  the same total order, exact parity to `sample_token`; 300-token sampling
  24 ms -> ~9 ms).
- `src/store.blood`: `Store.open_readonly_index` for read-only CLI commands;
  bounded file reads in ingest; fresh-DB schema in one transaction.
- `src/collections.blood`: config save via open(Truncate)+write_all.
- `src/store_fts.blood`: Porter prefilter in `count_single_terms`.
- CHIE-42 parity fixes F1-F24: snapshot on large indexes (123 MB copy,
  integrity check passed), cross-binary YAML round-trip (multiline/tab/control
  chars both directions), MCP Rust-compatible mode (`QMD_MCP_MODE=rust`,
  default streamable), `QMD_MAX_TOKENS=0` error, config/context/collection/
  search/store parity fixes with regression tests, README claims corrected.
- Quality parity: `scripts/quality_eval.py` + `reports/quality-parity.md` on
  copies of the real index: search 9/10 identical order (max score diff
  5.39e-4, one near-tie flip), vsearch 10/10 identical order (max diff
  9.88e-5), `get --full` 4/4 byte-identical, `ls`/`ls concepts`/`status`
  byte-identical; labeled 10-query hybrid+rerank MRR@10 Blood 0.9500 vs Rust
  0.6500 (top-1 9/10 vs 4/10), documented as an intentional divergence
  (Blood keeps the correct BERT cls-head reranker).

**Benchmark results** (M4 Max 32-core GPU, 14 CPU cores, shared with other
crew threads; interleaved medians from `scripts/bench_vs_rust.py`):

Suite v16 (load 5-9, 8 CLI samples, 6 engine samples):

| Benchmark | Rust qmd v1.3.0 | Blood | Blood/Rust | Winner |
| --- | ---: | ---: | ---: | --- |
| CLI startup (`--version`) | 6.18 ms | 4.46 ms | 0.72x | Blood |
| CLI `status` | 8.12 ms | 6.96 ms | 0.86x | Blood |
| CLI `get` | 6.57 ms | 5.37 ms | 0.82x | Blood |
| CLI `ls` | 7.26 ms | 5.57 ms | 0.77x | Blood |
| CLI `search` | 7.07 ms | 6.76 ms | 0.96x | Blood |
| CLI `add` (200 docs, fresh index) | 89.75 ms | 51.95 ms | 0.58x | Blood |
| CLI `update` (no-op) | 13.31 ms | 11.88 ms | 0.89x | Blood |
| CLI `index` (no-op) | 15.39 ms | 12.89 ms | 0.84x | Blood |
| CLI `embed` (200 docs) | 7893.93 ms | 4484.81 ms | 0.57x | Blood |
| CLI `vsearch` (200 docs) | 245.07 ms | 207.75 ms | 0.85x | Blood |
| CLI `query` | 1253.51 ms | 1029.35 ms | 0.82x | Blood |
| Engine embed, 512-token doc | 37.66 ms | 26.43 ms | 0.70x | Blood |
| Engine embed, short query | 7.84 ms | 4.52 ms | 0.58x | Blood |
| Engine rerank, 20 candidates | 504.47 ms | 104.06 ms | 0.21x | Blood |
| Engine generate, 300 tokens | 1458.17 ms | 1515.73 ms | 1.04x | Rust |

Interleaved single-run generate comparisons: Blood ~1472-1530 ms vs Rust
~1431-1522 ms (medians ~1495 vs ~1443 ms). Blood's 300-token breakdown:
prefill ~30 ms, decode ~1475 ms (~4.9 ms/token), parallel sample ~9 ms.

**blood-gpu evaluation** (julionav/blood-gpu vs blood-metal): keep blood-metal
as the primary path. blood-gpu was 3.2x slower on Q4 single-dispatch and 3.2x
higher per-dispatch overhead, and pulls in a ~151k-line 15-package workspace
with a WGSL compiler; credible only for f16/f32 weights with fewer larger
dispatches or non-Vulkan/DX12/GLES backends. bgpu was also slower.

**Gates**

- `blood check` — ok.
- `blood test` — 521 picked, 521 passed, 0 failed, 0 refused.
- `blood lint src cli/src` — exit 0 (advice only).
- `blood build` — ok (`./qmd`).
- `QMD_PARITY_REAL=1 blood test --release src/generate_graph_tests.blood -k 'parity: real'` — passed (8 greedy + 8 sampled tokens exact).
- `QMD_PARITY_REAL=1 blood test --release src/embed_graph_tests.blood -k 'parity: real'` — passed (doc cosine > 0.999, query score diff < 1e-4).
- `QMD_PARITY_REAL=1 blood test --release src/rerank_graph_tests.blood -k 'parity: real'` — passed (logit diff < 1e-3).
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood` — 5/5 passed.
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood` — 2/2 passed.

**Remaining gaps (honest)**

- `generate_300` is ~4% behind: prefill is ~30 ms for 55 tokens versus Rust's
  ~2.5 ms (llama.cpp uses fp16 `simdgroup_matrix` GEMMs; Blood's fp32 GEMMs
  run at ~2 TFLOP/s, limited by threadgroup staging and epilogue stores).
  Decode is at parity (~4.5 ms/token GPU; the Q6_K output gemv alone reads
  127.6 MB per token at the GPU's streaming limit of ~180 GB/s), and the
  parallel sampler adds ~9 ms over 300 tokens.
- `query` is dominated by the 300-token Qwen3 expansion with sampling; the
  expansion is stochastic so Blood and Rust generate different texts; Blood
  wins 0.82x in suite v16.
- `add_200` on a fresh index pays bsqlite's durability-first WAL switch
  versus C SQLite; Blood wins 0.58x in suite v16.

## PR

Committed and pushed directly to `bangedorrunt/bloody-qmd` `main` (no PR):
`251e212b7383988df2baa104a056b724c8ebc72a` (parent `1ef14b5`).

## Needs

None.

## Cost

~6 hours of agent time across sessions; no external spend.

## Lesson

- blood-metal's `metal` package is a viable FFI exception for Apple GPU
  compute: 4-5x faster than the CPU `sdot` path on embed/rerank and ~2x on
  generate, with exact token parity when kernels keep the same summation order.
- Int-to-float conversion is slow on the Apple GPU; the exact IEEE bit trick
  `as_type<float>(0x4B000000 | nibble) - 8388608.0f` (parenthesized!) is ~1.5x
  faster in every Q4_K/Q6_K kernel and preserves exact logits.
- Metal threadgroup memory reuse needs a barrier after every `sh[]` read
  before the next write; a missing barrier caused intermittent logit drift.
- Fusing rmsnorm into gemv only wins when the x/norm-weight loads are amortized
  over enough rows: 8 rows/warp helped gate+up (12288 rows) but hurt small
  matrices (v, down) where threadgroup count dropped too low.
- Split-K needs the reduce kernel overhead to be smaller than the occupancy
  gain; for Q6_K down the no-split path is slightly faster and saves a dispatch.
- A manual min-heap top-k is 5x faster than `Vec.insert_top_k` for vocab
  151936 (0.49 ms -> 0.09 ms/token) and preserves the exact C++ sequence; the
  parallel top-k scan keeps exact parity and cuts sampling to ~9 ms/300 tokens.
- The shared machine's load (5-33) dominates CLI/GPU timing variance;
  interleaved medians with >= 6 samples are required.
