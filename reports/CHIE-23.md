# CHIE-23 — Phase 3d: Qwen3 generation graph + KV cache/sampler + GGUF generation engine

## Outcome

Ported the Qwen3 generation graph, KV cache, sampler chain, detokenizer, and
GGUF-backed `GenerationEngine` service to pure Blood in
`bangedorrunt/bloodyqmd` (main at `66309ed`, parent `c0be982`).

**What shipped**

- `src/generate_graph.blood` — pure-Blood Qwen3 graph and loader:
  - `Qwen3Config` / `Qwen3LayerSpans` / `Qwen3Model` / `load_qwen3_with`
    (`arch == "qwen3"`, BPE qwen2 vocab, tensor spans, dequantized norms,
    optional `output.weight` falling back to `token_embd.weight`).
  - Forward pass: token embedding lookup (no scaling) → per layer RMSNorm
    `attn_norm` → QKV (GQA 2:1, head dim 128) → per-head Q/K RMSNorm
    `attn_q_norm`/`attn_k_norm` → NEOX RoPE (base 1e6) → causal GQA attention
    over the KV cache (scale `1/sqrt(head_dim)`) → `attn_output` → residual →
    RMSNorm `ffn_norm` → SwiGLU (`silu(ffn_gate) * ffn_up` → `ffn_down`) →
    residual → final RMSNorm `output_norm` → `output.weight` logits.
  - `KvCache` (`[layer][pos][kv_head][head_dim]`, f32) with `kv_cache_new`,
    `kv_cache_append`, `kv_cache_read_k`/`v`, `attention_decode`.
  - `apply_rope_table_at`, `rms_norm_heads`, `compute_logits_impl`,
    `forward_token_hidden_impl`, `forward_token_impl`.
  - Decode loop `generate_tokens_impl` / `generate_text_impl` /
    `generate_text` / `generate_text_par` / `generate_greedy`: prefill prompt,
    sample one token per step, stop on EOG (`qmd.tokenizer.is_eog`), detokenize
    each piece with `token_to_piece(special=true)` (lossy UTF-8 per piece),
    stop at the context limit (`min(context_length, n_ctx, prompt+max_tokens)`,
    default `n_ctx = 4096`).
  - Matvecs reuse `qmd.compute.matvec_quant` (sequential) and
    `qmd.compute_par.matvec_quant_par` (row-parallel).
- `src/sampler.blood` — llama.cpp sampler chain ported to Blood:
  - `Mt19937` (`std::mt19937`), `uniform_double` (`std::generate_canonical<
    double, 53>`), `argmax_token`, `sample_token` with `temp 0.7`, `top_k 40`,
    `top_p 0.9`, `dist seed 42`, and greedy (no RNG draw). Matches a C++
    reference sequence exactly.
- `src/generate.blood` — GGUF generation service layer:
  - `load_default_gguf` honors `QMD_GENERATE_MODEL`, `QMD_MAX_TOKENS`
    (context limit, clamped to the model context length), and the model cache
    path helpers.
  - `generate_with_model`, `generate_text_with_model(_par)`,
    `expand_query_with_model(_par)` (expansion prompt + 300-token generation +
    `parse_expanded_queries`), and the `GgufGeneration` (row-parallel) /
    `GgufGenerationSeq` (sequential) layers implementing the Phase 2
    `GenerationEngine` service. `RemoteGeneration` / `NoopGeneration`
    unchanged.
- `src/tokenizer.blood` — added `is_eog` (llama.cpp's special EOG text list,
  covering Qwen3 `<|im_end|>` and `<|endoftext|>`).
- `src/verify/generate_model.blood` + `generate_model_tests.blood` — `pkg/verify`
  model of the generation loop / KV cache state machine (prompt 1..4,
  max_tokens 0..4, context 2..6, EOG at step 0..4, greedy/default sampler):
  cache length, position, context/capacity/max_tokens limits, EOG stop without
  counting/appending, sampler draw accounting, idle state. `GenerateSut` runs
  the real `qmd.sampler`, `qmd.generate_graph.KvCache`, and
  `qmd.tokenizer.is_eog`; 8 planted-bug `verify.breaks` checks, 8
  `BrokenGenerateSut` conformance checks, and an honest `Survives` check.
- Fixtures (`fixtures/generate/`):
  - `tiny_qwen3.gguf` + `tiny_qwen3.json`: 2-layer synthetic Qwen3 (embd 32,
    4 query / 2 KV heads, head dim 8, FFN 64, context 512, RoPE base 1e6,
    Q8_0 matrices, F32 norms, BPE qwen2 vocab 268 with byte tokens,
    `hello`/`Ġworld` merges, and `<|endoftext|>`/`<|im_start|>`/`<|im_end|>`
    specials), 4 reference cases (prompt tokens, full logits, 8 greedy
    tokens) from an independent Python implementation.
  - `tiny_qwen3_eog.gguf` + `tiny_qwen3_eog.json`: deterministic tiny model
    whose output weights make `<|im_end|>` the argmax, for EOG-stop tests.
  - `parity.json`: 8 query-expansion prompts with Rust llama.cpp reference
    (via a small `llama-cpp-2` 0.1.158 harness mirroring
    `qmd/src/generate.rs`): prompt tokens, greedy tokens/text (max 64),
    default-sampler tokens/text (max 300), top-10 logits at the last prompt
    position.
- Tests: `src/sampler_tests.blood` (10), `src/generate_graph_tests.blood`
  (14), `src/verify/generate_model_tests.blood` (18),
  `src/bench_generate_tests.blood` (1 gated). Total **355 tests** (was 312,
  +43), 0 failed.
- Docs: `README.md`, `docs/gguf-inference-plan.md`, `fixtures/README.md`
  updated with Phase 3d status, parity, divergences, benchmarks, and seams.

**Parity results (Mikasa M4 Max)**

- Tiny synthetic model: 4 cases, max logit diff **1.67e-6**, greedy tokens
  exact; EOG model stops after 1 sample with 0 generated tokens.
- Real model full corpus (8 queries, `QMD_PARITY_FULL=1`):
  - prompt tokens exact for all 8 queries;
  - greedy **426/461 tokens exact (7/8 queries fully exact, min prefix 29)**;
  - default sampler **1407/2151 tokens exact (4/8 queries fully exact, min
    prefix 22)**;
  - max top-10 logit diff **0.508**.
- Subset test (`QMD_PARITY_REAL=1`, query 1): 8 greedy + 8 sampled tokens
  exact, max top-10 logit diff **0.328**.
- **Divergence note.** The pure engine dequantizes weights to f32 and uses
  f32 dot products, while llama.cpp uses quantized dot products (Q4_K/Q6_K
  weights × Q8_K activations). Logits differ by up to ~0.5, so greedy and
  sampled tokens match until a near-tie in the distribution; the first
  divergence is at token 29 (greedy) and token 22 (sampled) on the corpus.
  Prompt tokens, top-1 logit, generated text structure/semantics, and the
  sampler chain (MT19937 + uniform double) match.

**Benchmark (release, 14 threads, 300 tokens including logits, prompt 55
tokens)**

- Sequential: **315.97 s** (0.95 tok/s).
- Row-parallel: **33.88 s** (8.86 tok/s), speedup **9.33×**, max logit diff
  **0.0**.
- End-to-end `generate_text_par` with the default sampler for 300 tokens:
  **38.86 s**.

**Tests / gates**

- `blood check` exit 0.
- `blood test` exit 0: **355 tests** (194 executed, 161 cached; 0 failed).
- `blood lint src cli/src` exit 0: 0 findings.
- `blood build` exit 0; `./qmd --version` → `qmd 1.3.0`.

**Seams for next threads**

- **Engine facade / CLI / MCP (Phase 4):** `qmd.generate.load_default_gguf`,
  `qmd.generate.GgufGeneration` / `GgufGenerationSeq` implement the Phase 2
  `GenerationEngine` service (`generate`, `expand_query`); `qmd.embed` and
  `qmd.rerank` layers are ready alongside them. `qmd.generate_graph` exposes
  `generate_text(_par)`, `generate_greedy`, `GenResult`, `Qwen3Model`, and
  `KvCache`; `qmd.sampler.SamplerConfig` configures greedy/default sampling.
  `qmd.generate.expand_query_with_model(_par)` is the direct expansion seam.
- **Parity audit (Phase 5):** `fixtures/generate/parity.json` and the gated
  tests (`QMD_PARITY_REAL=1`, `QMD_PARITY_FULL=1`) are the generation parity
  corpus; the Rust harness lives at `~/.capy/work/phase3d/qmdgenref` (not
  committed; rebuild with `cargo build --release --offline` and feed queries
  on stdin). `qmd.tokenizer.is_eog` is the EOG predicate.

**Gaps / blockers**

- No blockers.
- Real-model parity and benchmark tests are gated on the cached model under
  `~/.cache/qmd/models/` and on env vars (`QMD_PARITY_REAL=1`,
  `QMD_PARITY_FULL=1`, `QMD_BENCH=1`); they need `--release` to stay under the
  test timeout.
- The model is loaded whole (1.28 GiB) rather than mmap'd; the KV cache is f32
  (≈940 MiB at 4096 context) rather than f16; quantized weights are
  dequantized to f32 scratch before the SIMD dot (no fused quantized dot);
  activations are not quantized to Q8_K, so logits are not bit-identical to
  llama.cpp's quantized path; attention is not parallelized (only matvecs).
- Sequential decode is 0.95 tok/s and row-parallel is 8.86 tok/s; fused
  Q4_K/Q6_K × Q8_K kernels are the next optimization if interactive query
  expansion latency is needed.
- `QMD_GENERATE_MODEL` is an added env override (Rust qmd only has
  `QMD_EMBED_MODEL`), consistent with the embed/rerank engines.

## PR

No PR — pushed directly to `bangedorrunt/bloodyqmd` `main` with explicit
refspec `HEAD:refs/heads/main` at commit `66309ed` (parent `c0be982`).

## Needs

None.

## Cost

$0.00 (no-charge route), single thread, no subagents.

## Lesson

The sampler chain's `top_p` cumulative sum must be normalized by the softmax
sum; an unnormalized sum made `top_p` keep only the top token and broke the
reference sequence. Also, llama.cpp's `dist` draws one uniform even when only
one candidate remains, so the RNG stays aligned; porting `mt19937` plus
`generate_canonical` gave exact 300-token sampled parity on the first query.
