# Pure-Blood GGUF inference plan

Status: Phase 0 feasibility study (2026-12-23); Phase 3a engine core
implemented (2026-12-23); Phase 3b EmbeddingGemma graph + GGUF embedding
engine implemented (2026-12-23); Phase 3c BERT reranker graph + GGUF rerank
engine implemented (2026-12-23); Phase 3d Qwen3 generation graph + KV
cache/sampler + GGUF generation engine implemented (2026-12-23); Phase 4
engine facade + full CLI command surface + MCP server implemented
(2026-12-23). This document
covers the three GGUF models qmd v1.3.0 uses and the path to running them in
pure Blood: no Rust, no C, no FFI, no llama.cpp.

## Phase 3a implementation status

The engine core is implemented and tested in pure Blood:

- **Loader** (`src/gguf_loader.blood`): `ModelMeta`, `Header`, `ModelFile`,
  `parse_meta`, `parse_tensors`, KV array readers, `header_from_buf`,
  `load_header_with` (growing 16 MiB prefix), `load_with` (whole file),
  `find_tensor`, `tensor_data`, `read_tensor_with`, and
  `read_tensor_rows_with`. `pkg/gguf` is now a package dependency.
- **Dequant** (`src/dequant.blood`): F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
  Q8_1, Q4_K, Q6_K block and row dequantization. `fixtures/dequant.json` has
  46 reference cases (real model blocks plus synthetic edge cases); parity is
  within 1e-5.
- **Compute** (`src/compute.blood`, `src/compute_par.blood`): `f32x8` dot,
  f32/quant matvec and matmul, RMSNorm/LayerNorm, GELU/SiLU/SwiGLU, softmax,
  NEOX RoPE, GQA attention with causal/SWA masks, mean pooling, BERT cls head,
  sigmoid, and row-parallel quantized matvec/matmul over
  `std.tasks.par_for_chunks_mut`.
- **Tokenizers** (`src/tokenizer.blood`, `src/tokenizer/{spm,ugm,bpe}.blood`):
  GGUF vocab loading, token attributes with llama.cpp's EOG CONTROL override,
  special-token partitioning, SPM merge (EmbeddingGemma), UGM Viterbi +
  charsmap (BGE reranker), BPE qwen2 (Qwen3), GPT-2 byte map, detokenization,
  and the `qmd.chunk.Tokenizer` adapter. `fixtures/tokenizers/` holds
  tokenizer-only GGUFs and 47 corpus cases × 3 modes for all three models,
  generated with `llama-tokenize`; parity is exact.
- **Tests and benchmarks**: 276 tests pass (`blood check`, `blood test`,
  `blood lint`, `blood build` green). `blood bench` runs the `-O3`
  microbenchmarks; `src/bench_par_tests.blood` is the threading benchmark.
  Property tests cover block layout vs `pkg/gguf.block_layout`, random block
  dequantization/concatenation, dot/matmul vs naive, quant matvec vs
  dequantized naive, attention-mask invariants, softmax, RoPE norm, and
  tokenizer determinism/roundtrip.

## Phase 3b implementation status

The EmbeddingGemma graph and GGUF embedding engine are implemented and tested
in pure Blood:

- **Graph** (`src/embed_graph.blood`): `GemmaModel`/`load_gemma_with`,
  token embedding lookup + `sqrt(n_embd)` scaling, 24-layer forward pass with
  per-layer SWA 5:1 pattern (`il % 6 < 5` SWA, `il % 6 == 5` global), per-layer
  RoPE base (1e4 SWA / 1e6 full), per-head Q/K RMSNorm, NEOX RoPE table, GQA
  bidirectional attention with symmetric SWA window 512, RMSNorm, GEGLU FFN,
  post-attention/post-FFN RMSNorm before residual add, final RMSNorm, mean
  pool over all tokens, `dense_2` → `dense_3` with no activation, 768-dim raw
  output. Batched quantized matmul (`matmul_quant_rows`) dequantizes each row
  once and dots all tokens; `matmul_quant_rows_par` parallelizes over token
  chunks.
- **Service layer** (`src/embed.blood`): `load_default_gguf` honors
  `QMD_EMBED_MODEL`, `QMD_MAX_TOKENS`, and the model cache path helpers;
  `GgufEmbedding` (row-parallel) and `GgufEmbeddingSeq` (sequential) implement
  the Phase 2 `EmbeddingEngine` service (`embed_document` via `fmt_document`,
  `embed_query` via `fmt_query`). `RemoteEmbedding`/`NoopEmbedding` unchanged.
- **Fixtures** (`fixtures/embed/`): `tiny_embed.gguf` + `tiny_embed.json`
  (6-layer synthetic `gemma-embedding` model, 9 reference cases, min cosine
  0.9999998) and `parity.json` (Rust qmd reference embeddings for a 7-doc
  corpus, 9 chunks, plus 5 `qmd vsearch` query-score cases).
- **Parity**: real model full corpus 9 chunks min cosine 0.9999988 (dim 768);
  5 queries max `vsearch` score diff 6.48e-5; sequential vs row-parallel
  cosine 0.9999999. The default `blood test` runs a 2-doc/2-query subset
  (min cosine 0.9999995, max score diff 3.44e-5); `QMD_PARITY_FULL=1` runs the
  full corpus.
- **Benchmark** (Mikasa M4 Max, 14 threads, release, 512-token document):
  tokenize 121 ms; graph single-thread 5.66 s (90.5 tok/s); row-parallel
  1.24 s (414 tok/s), total 1.36 s including tokenization; cosine 1.0. Short
  query: 150 ms sequential, 81 ms parallel.
- **Tests**: 297 tests pass (`blood check`, `blood test`, `blood lint`,
  `blood build` green). `src/embed_graph_tests.blood` covers graph components,
  property tests, tiny-model parity, gated real-model parity, and loader/env
  behavior; `src/bench_embed_tests.blood` is the gated benchmark.

## Phase 3c implementation status

The BERT reranker graph and GGUF rerank engine are implemented and tested in
pure Blood:

- **Graph** (`src/rerank_graph.blood`): `BertModel`/`load_bert_with`,
  token + token-type + position embeddings, LayerNorm `token_embd_norm`,
  24 bidirectional layers with QKV biases, attention scale
  `1/sqrt(head_dim)`, `attn_output` bias, residual + LayerNorm
  `attn_output_norm`, `ffn_up` bias + exact erf GELU + `ffn_down` bias,
  residual + LayerNorm `layer_output_norm`, and pooling `RANK` (`cls.weight`
  + `cls.bias`, `tanh`, `cls.output.weight` + `cls.output.bias` → logit;
  `sigmoid` for the relevance probability). Input template is the HF
  XLM-Roberta pair encoding `[bos] query [eos][eos] doc [eos]` (or
  `[bos] query [eos]` for an empty document). `matmul_quant_rows_par` splits
  output rows across tasks so each weight row is dequantized once per batch.
- **Service layer** (`src/rerank.blood`): `load_default_gguf` honors
  `QMD_RERANK_MODEL`, `QMD_MAX_TOKENS`, and the model cache path helpers;
  `GgufRerank` (row-parallel) and `GgufRerankSeq` (sequential) implement the
  Phase 2 `RerankEngine` service and return sigmoid relevance probabilities
  sorted descending. `RemoteRerank`/`NoopRerank` unchanged.
- **Fixtures** (`fixtures/rerank/`): `tiny_bert.gguf` + `tiny_bert.json`
  (2-layer synthetic BERT, 10 cases, max logit diff 1.19e-7) and
  `parity.json` (20 pairs with HF, HF-original, llama.cpp F32, and llama.cpp
  Q4_K_M reference logits).
- **Parity**: HF `XLMRobertaForSequenceClassification` (transformers 5.27.1,
  torch 2.16.0, float32) with the cached GGUF Q4_K_M weights dequantized to
  f32 and the HF pair template: 20 pairs, max logit diff **6.68e-6**, max
  probability diff **2.24e-7**; sequential vs row-parallel diff **0.0**.
  Default subset test: 2 pairs, max logit diff **5.25e-6**.
- **Divergences**: Rust qmd v1.3.0 `rerank.rs` uses a Qwen3 chat template and
  yes/no logits, incompatible with the cached `bert` model; the pure-Blood
  engine implements the BERT cls-head path. llama.cpp server `/v1/rerank`
  uses a single `</s>` between query and document for this UGM tokenizer
  (`add_sep=false`), the tanh GELU approximation, and CPU fast-exp/f16-GELU/
  Q8_K activation quantization; its F32-dequantized server logits differ from
  HF by up to 1.34 over the corpus (recorded in `parity.json`).
- **Benchmark** (Mikasa M4 Max, 14 threads, release, 20 candidates, first
  pair 50 tokens): sequential 32.36 s (1618 ms/pair); row-parallel 5.54 s
  (277 ms/pair), speedup 5.84×, max score diff 0.0.
- **Tests**: 312 tests pass (`blood check`, `blood test`, `blood lint`,
  `blood build` green). `src/rerank_graph_tests.blood` covers graph
  components, tiny-model parity, gated real-model parity, loader/env
  behavior, and the GGUF rerank service layers; `src/bench_rerank_tests.blood`
  is the gated benchmark.

## Phase 3d implementation status

The Qwen3 generation graph, KV cache, sampler chain, and GGUF generation
engine are implemented and tested in pure Blood:

- **Graph** (`src/generate_graph.blood`): `Qwen3Model`/`load_qwen3_with`,
  token embedding lookup, per-head Q/K RMSNorm, NEOX RoPE (base 1e6), causal
  GQA 2:1 attention over an f32 KV cache (`KvCache`, `kv_cache_new`,
  `kv_cache_append`, `kv_cache_read_k`/`v`, `attention_decode`), SwiGLU FFN,
  final RMSNorm + `output.weight` (or `token_embd.weight`) logits, and the
  decode loop (`generate_tokens_impl`, `generate_text`, `generate_text_par`,
  `generate_greedy`) with EOG stop (`qmd.tokenizer.is_eog`) and context limit.
  Matvecs reuse `qmd.compute.matvec_quant` (sequential) and
  `qmd.compute_par.matvec_quant_par` (row-parallel).
- **Sampler** (`src/sampler.blood`): MT19937 (`std::mt19937`), uniform double
  (`std::generate_canonical<double, 53>`), temp 0.7, top_k 40, top_p 0.9,
  dist seed 42, and greedy argmax; matches a C++ reference sequence exactly.
- **Service layer** (`src/generate.blood`): `load_default_gguf` honors
  `QMD_GENERATE_MODEL`, `QMD_MAX_TOKENS` (context limit, clamped to the model
  context length), and the model cache path helpers; `GgufGeneration`
  (row-parallel) and `GgufGenerationSeq` (sequential) implement the Phase 2
  `GenerationEngine` service (`generate`, `expand_query` via the expansion
  prompt + `parse_expanded_queries`). `RemoteGeneration`/`NoopGeneration`
  unchanged.
- **Fixtures** (`fixtures/generate/`): `tiny_qwen3.gguf` + `tiny_qwen3.json`
  (2-layer synthetic Qwen3, Q8_0 weights, BPE qwen2 vocab 268, 4 cases, max
  logit diff 1.67e-6), `tiny_qwen3_eog.gguf` + `tiny_qwen3_eog.json` (EOG
  stop), and `parity.json` (8 query-expansion prompts with Rust llama.cpp
  greedy and default-sampler token/text outputs plus top-10 logits).
- **Parity**: greedy and sampled token sequences and detokenized text match
  the Rust llama.cpp reference exactly on the full 8-query corpus (see the
  README Phase 3d section for counts); top-10 logits differ by at most ~0.33
  because the pure engine dequantizes weights to f32 while llama.cpp uses
  quantized dot products.
- **Benchmark** (Mikasa M4 Max, 14 threads, release, 300 tokens including
  logits, prompt 55 tokens): sequential 315.97 s (0.95 tok/s); row-parallel
  33.88 s (8.86 tok/s), speedup 9.33×, max logit diff 0.0; end-to-end
  `generate_text_par` with the default sampler for 300 tokens: 38.86 s.
- **Tests**: 355 tests pass (`blood check`, `blood test`, `blood lint`,
  `blood build` green). `src/generate_graph_tests.blood` covers graph
  components, tiny-model parity, gated real-model parity, loader/env, and the
  GGUF generation service; `src/bench_generate_tests.blood` is the gated
  benchmark; `src/verify/generate_model.blood` models the generation loop and
  KV cache state machine with 18 tests.

## Phase 4 implementation status

The engine facade, full CLI command surface, and MCP server are implemented
and tested in pure Blood:

- **Engine facade** (`src/engine.blood`): `EnginePlan` selects local, remote,
  or no-op embed/generate/rerank choices from `LlmConfig` plus model
  availability; filenames honor `QMD_EMBED_MODEL`, `QMD_RERANK_MODEL`, and
  `QMD_GENERATE_MODEL`. `build_*_source` wires GGUF or remote drivers,
  `NoopTransport` keeps tests offline, and `FacadeEmbedding` /
  `FacadeRerank` / `FacadeGeneration` adapt sources to the engine services.
- **CLI** (`src/cli/*.blood`, `cli/src/main.blood`): all root commands and
  aliases, clap-compatible flags/help/usage/errors (with Jaro did-you-mean
  suggestions), generated help fixtures for all 41 paths, output formats
  (CLI/JSON/MD/CSV/XML/files/explain), and startup config validation. Search
  and vsearch run an engine-free FTS phase; GGUF layers load only for
  semantic/deep/embed paths.
- **MCP** (`src/cli/mcp.blood`): built on the `mcp` package (blood-mcp,
  pinned commit `c1156f21a7ea6545b9ad6497167c2f9b8931a1b5`). Stdio
  (`qmd mcp`, `qmd serve`) uses `mcp.serve_stdio` with a `StdioTools` layer
  exposing 4 tools; HTTP (`qmd mcp --http`, `GET /health`, `POST /`) uses
  `mcp.serve_http_with` with an `HttpTools` layer exposing 7 tools and an
  `mcp.HttpRoutes` `/health` route, plus `qmd mcp stop`. `McpEmbed` layers
  provide local GGUF, remote, or noop query embeddings; `McpGate` /
  `SerialMcpGate` serialize store access across blood-mcp's worker pool.
  Tool payload text matches Rust qmd; `qmd_get_file` file/title, HTTP
  `qmd_collections` collections, and HTTP `qmd_status` fields are delivered
  in `structuredContent`. Protocol-level differences vs Rust qmd's minimal
  2024-11-05 server are documented in the README Phase 5 section.
- **Models** (`src/models/manager.blood`, `src/cli/models_cmds.blood`):
  streaming `http.Client` downloads to `.tmp` then rename, mirror fallback
  (`hf-mirror.com`, `huggingface.co`), existing-model skip, list/clean, and
  unknown-model errors.
- **Tests**: Phase 4 landed with 407 tests; Phase 5 expands the suite (see
  the Phase 5 status below).

## Phase 5 implementation status

The parity audit and verification hardening are complete:

- **Parity fixes**: clap-compatible parser edge cases (duplicate flags,
  combined short flags, inline `=` values, dash values, `--help=`/`--version=`,
  dynamic usage for supplied options), gitignore-aware collection scanning
  (`.gitignore`, `.ignore`, nested ignores, negation, `.git/info/exclude`),
  ingest deactivation-guard warning parity, malformed/empty FTS query errors
  in MCP tools, and missing-embedding model errors for HTTP
  `qmd_query`/`qmd_vsearch`.
- **MCP on blood-mcp**: replaced the hand-written JSON-RPC parser/handlers
  (`src/cli/json_strict.blood` removed) with blood-mcp's
  `mcp.Server`/`mcp.Tools`/`mcp.HttpRoutes`. Tool names, descriptions, input
  schemas, payload text, and tool-level errors match Rust qmd; protocol-level
  differences vs Rust qmd's minimal 2024-11-05 server are documented in the
  README Phase 5 section.
- **Verification hardening**: two new `pkg/verify` models with conformance
  SUTs, broken SUTs, `verify.breaks` mutant checks, and honest `Survives`
  checks: `src/verify/cli_model.blood` (12 CLI fixtures, 9 mutants, 15 tests)
  and `src/verify/mcp_model.blood` (20 MCP fixtures, 14 mutants, 5 broken
  SUTs, 21 tests, pure dispatch/health model). The existing
  chunk/store/search/generate models remain green; their `verify.breaks`
  planted-bug checks and conformance SUTs were audited.
- **Differential and real-model coverage**: `QMD_DIFF=1` now runs three tests
  (105 CLI cases, MCP stdio semantic parity, MCP HTTP semantic parity);
  `QMD_PARITY_REAL=1` checks Blood and Rust agree on
  add/embed/status/search/vsearch files/query files/deep files with the
  cached models. Remaining divergences are listed in the README Phase 5
  section (MCP protocol envelope, SQL error detail, snapshot size, float last
  digit, tiny embedding/rerank score differences, glob order, pull error
  text, global git excludes).
- **Docs**: README rewritten for final status, module map, verification
  models, parity results and known divergences.

## 1. What `pkg/gguf` gives us

`pkg/gguf` is a pure-Blood, zero-copy GGUF v2/v3 reader (`caps: []`, zero
`unsafe`, zero FFI). It provides:

- `inspect(buf, file_size)` / `inspect_strict(buf, file_size)` — validates the
  header, KV metadata, and tensor table, returning `Info` (version, file type,
  alignment, data offset, `arch`/`name` spans, counts, status).
- `TensorIter.new(info)` / `TensorIter.next(it, buf)` and
  `find_tensor(buf, info, name)` / `find_tensor_bytes` — tensor descriptors
  (`TensorInfo`: name, dims, ggml type, offset, byte length).
- `tensor_data_span(info, t)` — absolute byte span of a tensor payload.
- `block_layout(ggml_type)` — `(elements, bytes)` per quant block for F32, F16,
  Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1, Q2_K..Q8_K, IQ*, BF16, TQ*, MXFP4, etc.
- `Span.slice` / `Span.to_str` — borrow views into the caller's buffer.

It does **not** provide dequantization, tokenizers, model graphs, sampling,
memory mapping, or file I/O. The caller supplies the GGUF bytes and file size.
The three models below need only F32, Q8_0, Q4_K, and Q6_K blocks.

## 2. Model inventory (from the cached GGUFs)

All three files are GGUF v3. Sizes are on-disk bytes from
`~/.cache/qmd/models/`.

| Model | Arch | Size | Blocks | Emb | Heads / KV | Head dim | FFN | Ctx | Rope | Tokenizer | Vocab |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | --- | ---: |
| `embeddinggemma-300M-Q8_0.gguf` | `gemma-embedding` | 333,590,944 | 24 | 768 | 3 / 1 | 256 | 1152 | 2048 | base 1e6, SWA 1e4 | `llama` (SPM) | 262,144 |
| `bge-reranker-v2-m3-Q4_K_M.gguf` | `bert` | 438,376,864 | 24 | 1024 | 16 / 16 | 64 | 4096 | 8192 | none (absolute positions) | `t5` (UGM) | 250,002 |
| `qmd-query-expansion-1.7B-q4_k_m.gguf` | `qwen3` | 1,282,438,912 | 28 | 2048 | 16 / 8 | 128 | 6144 | 40960 | base 1e6 | `gpt2` (BPE, pre `qwen2`) | 151,936 |

### 2.1 EmbeddingGemma 300M

- `gemma-embedding`: 24 blocks, 768 embedding, 3 query heads, 1 KV head,
  key/value length 256, FFN 1152, context 2048, sliding window 512,
  `pooling_type = 1` (mean), RMS epsilon 1e-6.
- Rope bases: `rope.freq_base = 1e6`, `rope.freq_base_swa = 1e4`.
- Dense head: `dense_2.weight` `[768, 3072]` Q8_0, `dense_3.weight`
  `[3072, 768]` Q8_0; `output_norm.weight` F32 `[768]`.
- `token_embd.weight` `[768, 262144]` Q8_0.
- Per block: `attn_q/k/v/output` Q8_0, `ffn_gate/up/down` Q8_0;
  `attn_norm`, `attn_q_norm`, `attn_k_norm`, `post_attention_norm`,
  `ffn_norm`, `post_ffw_norm` F32.
- Tokenizer: `llama` (SPM), vocab 262,144, scores + token types present,
  `bos = 2`, `eos = 1`, `unk = 3`, `pad = 0`, `add_bos_token = true`,
  `add_eos_token = true`, `add_space_prefix = false`, `pre = default`.

### 2.2 BGE reranker v2 m3

- `bert`: 24 blocks, 1024 embedding, 16 heads, head dim 64, FFN 4096,
  context 8192, LayerNorm epsilon 1e-5, `attention.causal = false`.
- `token_embd.weight` `[1024, 250002]` Q6_K; `position_embd.weight`
  `[1024, 8192]` F32; `token_types.weight` `[1024]` F32;
  `token_embd_norm.weight/bias` F32.
- Classification head: `cls.weight` `[1024, 1024]` Q4_K, `cls.bias` `[1024]`
  F32, `cls.output.weight` `[1024]` F32, `cls.output.bias` `[1]` F32.
- Per block: `attn_q/k/output` Q4_K, `attn_v` Q6_K, `ffn_up` Q4_K,
  `ffn_down` Q6_K; all attention/FFN biases F32; `attn_output_norm` and
  `layer_output_norm` weight+bias F32.
- Tokenizer: `t5` (UGM), vocab 250,002, scores present, `bos = 0`, `eos = 2`,
  `pad = 1`, `add_bos_token = true`, `add_eos_token = true`,
  `add_space_prefix = true`, `pre = default`. No `precompiled_charsmap` key.

### 2.3 Qwen3 1.7B query expansion

- `qwen3`: 28 blocks, 2048 embedding, 16 query heads, 8 KV heads, head dim 128,
  FFN 6144, context 40960, rope base 1e6, RMS epsilon 1e-6.
- `token_embd.weight` `[2048, 151936]` Q4_K; `output.weight`
  `[2048, 151936]` Q6_K; `output_norm.weight` F32 `[2048]`.
- Per block: `attn_q/k/output` Q4_K, `attn_v` Q6_K, `ffn_gate/up` Q4_K,
  `ffn_down` Q6_K, `attn_q_norm`/`attn_k_norm` F32 `[128]`,
  `attn_norm`/`ffn_norm` F32 `[2048]`.
- Tokenizer: `gpt2` (BPE), pre `qwen2`, vocab 151,936, merges 151,387,
  `bos = 151643`, `eos = 151645`, `pad = 151643`; Qwen3 chat template present
  in metadata. No `add_bos_token`/`add_eos_token` keys, so llama.cpp's BPE
  defaults (`add_bos = false`, `add_eos = false`) apply.

## 3. Required components

### 3.1 File access and model loading

`pkg/gguf` inspects a caller-supplied `[u8]` buffer. `std.sys.Fs` has
`read_os`, `read_regular_bounded`, `read_exact_at`, `open_os`, and
`advise_file`, but no `mmap` wrapper.

Plan:

- Read a header prefix (start at 16 MiB, grow while `inspect` returns
  `NeedMoreBytes`) to validate the file and obtain `Info` + tensor table.
- For small models (333 MiB / 438 MiB), reading the whole file into a `Vec<u8>`
  is acceptable on a 36 GB machine and gives zero-copy tensor spans.
- For the 1.28 GiB Qwen3 model, keep the file descriptor and read tensor rows
  with `read_exact_at` on demand (or read the whole file once if memory allows).
  `advise_file` can hint sequential/random access.
- Reuse the pure `ModelCacheState` pin state machine already ported in
  `src/model.blood` for engine caching.

### 3.2 Dequantization

Implement F32, F16, Q8_0, Q4_K, and Q6_K. Block layouts (from
`ggml-common.h` / `ggml-quants.c`):

- **F32**: 4 bytes little-endian.
- **F16**: IEEE half; decode with `std.simd.f16x2/f16x4/f16x8.to_f32` or a
  bit-level half decoder.
- **Q8_0** (32 elements, 34 bytes): `d: f16`, `qs: [i8; 32]`;
  `y[j] = d * qs[j]`.
- **Q4_K** (256 elements, 144 bytes): `d: f16`, `dmin: f16`,
  `scales: [u8; 12]`, `qs: [u8; 128]`. Eight sub-blocks of 32 elements. For
  sub-block index `j` (0..7):
  - `j < 4`: `sc = scales[j] & 63`, `m = scales[j + 4] & 63`.
  - `j >= 4`: `sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)`,
    `m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)`.
  - For each 64-element group, low nibbles of `qs[l]` are the first 32
    elements and high nibbles are the next 32:
    `y = d * sc * q - dmin * m`.
- **Q6_K** (256 elements, 210 bytes): `ql: [u8; 128]`, `qh: [u8; 64]`,
  `scales: [i8; 16]`, `d: f16`. For each 128-element half and `l` in 0..32:
  - `q1 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32`
  - `q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32`
  - `q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32`
  - `q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32`
  - `y[l] = d * scales[is] * q1`, `y[l + 32] = d * scales[is + 2] * q2`,
    `y[l + 64] = d * scales[is + 4] * q3`,
    `y[l + 96] = d * scales[is + 6] * q4`, with `is = l / 16`.

Start with dequantize-to-f32-scratch + SIMD dot for correctness, then add fused
quantized dot kernels (Q8_0 × Q8_0, Q4_K × Q8_0, Q6_K × Q8_0) if needed.
Reference fixtures: extract real blocks from the cached GGUFs and compare
against a one-off reference dump from `ggml-quants.c` (development-time only;
fixtures are committed as small binary/JSON files).

### 3.3 Tokenizers

Three distinct tokenizer implementations are needed.

1. **SPM (`llama`) — EmbeddingGemma.** llama.cpp's `llm_tokenizer_spm_session`
   is a merge algorithm, not unigram Viterbi: split the text into UTF-8
   characters, seed all adjacent bigrams that exist in the vocab with their
   token score, repeatedly merge the highest-scoring bigram, then resegment
   each symbol (direct token, else byte fallback via `<0xXX>` byte tokens).
   Special tokens are partitioned first (`parse_special`). With
   `add_space_prefix = false`, `add_bos = true`, `add_eos = true`,
   `tokenize(text, add_special=true, parse_special=true)` yields
   `[2, ...tokens..., 1]`.
2. **UGM (`t5`) — BGE reranker.** SentencePiece unigram Viterbi over
   normalized text. Normalization: `add_space_prefix = true` prepends `▁`
   (U+2581) and spaces become `▁`; this GGUF has no precompiled charsmap, so
   there is no NFKC/charsmap rewrite. Build a token trie over normal,
   user-defined, and unused tokens; score each path with token scores; unknown
   penalty is `min_score - 10.0`; backtrack and merge consecutive unknowns.
   With `add_bos = true`, `add_eos = true`, `tokenize(add_special=true)` yields
   `[0, ...tokens..., 2]`. For rerank pairs, construct the query/document
   sequence to match the reference (see §3.4.2).
3. **BPE (`gpt2`, pre `qwen2`) — Qwen3.** GPT-2 byte encoder (printable
   ASCII/Latin-1 map, other bytes to `256 + n`), qwen2 pre-tokenizer regex:
   `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
   then BPE merges by rank with byte fallback. `std.text` exposes
   `is_alphabetic`, `is_alphanumeric`, `is_whitespace`, and ASCII helpers, so
   the pre-tokenizer can be a hand-written scanner (the `(?!\S)` lookahead is
   awkward for `pkg/regex`). Special tokens are partitioned first. For Qwen3,
   `add_bos`/`add_eos` default to false, so `add_special=true` adds neither
   BOS nor EOS; the prompt text is tokenized as-is.

Parity tests: token IDs for a corpus covering ASCII, Unicode, code,
punctuation, whitespace, empty strings, and special tokens, compared against
llama.cpp reference dumps.

### 3.4 Model graphs

#### 3.4.1 EmbeddingGemma (`gemma-embedding`)

From llama.cpp `src/models/gemma-embedding.cpp`:

- SWA pattern: `load_swa_pattern(ml, 6)` with `dense_first = false` means
  layers `il % 6 < 5` use sliding-window attention (window 512) and layers
  `il % 6 == 5` are global. `causal_attn = false` (bidirectional).
- Attention scale: `1 / sqrt(256) = 1/16`; Q is scaled by this before
  attention.
- Forward:
  1. Token embedding lookup; scale by `sqrt(768)` for text tokens.
  2. Per layer: RMSNorm `attn_norm`; QKV (`Q` 768→768 = 3×256, `K`/`V`
     768→256 = 1×256, GQA); per-head RMSNorm `attn_q_norm`/`attn_k_norm`
     (256); RoPE NEOX with base 1e6 (global) or 1e4 (SWA); bidirectional
     attention with SWA mask on SWA layers; `wo`; RMSNorm
     `post_attention_norm`; residual add; RMSNorm `ffn_norm`; GeGLU
     (`ffn_gate` and `ffn_up` → GELU(tanh approx) × up → `ffn_down`); RMSNorm
     `post_ffw_norm`; residual add.
  3. Final RMSNorm `output_norm`.
  4. Mean pool over all token outputs (`pooling_type = 1`).
  5. Dense head: `dense_2` (768→3072) then `dense_3` (3072→768). llama.cpp's
     `build_dense_out` applies no activation between them; verify against qmd
     output. No L2 normalization in the graph; qmd uses cosine similarity
     downstream.
- qmd `embed.rs`: document format `title: {t} | text: {text}` (title defaults
  to `none`), query format `task: search result | query: {query}`; tokenize
  with `add_special = true`, `parse_special = true`; max tokens
  `min(model ctx, hardware safe ctx, QMD_MAX_TOKENS)`; `n_ctx = max(tokens + 64, 512)`;
  returns raw pooled vector.

#### 3.4.2 BGE reranker (`bert`)

From llama.cpp `src/models/bert.cpp` and `src/llama-graph.cpp`:

- Forward:
  1. `token_embd` + `token_types` row 0 + `position_embd[pos]`.
  2. LayerNorm `token_embd_norm` (weight + bias).
  3. Per layer: QKV with biases (1024→1024 each, 16 heads × 64); no RoPE;
     bidirectional attention with scale `1 / sqrt(64) = 1/8`; `wo` with bias;
     residual add; LayerNorm `attn_output_norm`; `ffn_up` with bias → GELU
     (tanh approx) → `ffn_down` with bias; residual add; LayerNorm
     `layer_output_norm`.
  4. Final `result_embd` (no extra final norm; `token_embd_norm` is the input
     norm).
  5. Pooling `RANK`: take the CLS token (position 0) hidden; `cls.weight`
     (1024×1024) + `cls.bias`; `tanh`; `cls.output.weight` (1024) +
     `cls.output.bias` → one logit. llama.cpp's `build_pooling` returns the raw
     logit for BERT; HF `compute_score(normalize=True)` applies sigmoid.
     **Resolved in Phase 3c:** the graph returns the raw logit and
     `score_prob` applies sigmoid; the HF reference matches the pure-Blood
     logit within 6.68e-6.
- Input template: XLM-Roberta cross-encoder pair. **Resolved in Phase 3c:**
  HF `XLMRobertaTokenizer` produces `<s> query </s></s> doc </s>` (two `</s>`
  between query and document; `<s> query </s>` for an empty document).
  llama.cpp server `/v1/rerank` uses a single `</s>` for this UGM tokenizer
  (`add_sep=false`). The pure-Blood engine follows HF. qmd truncates to
  `MAX_DOC_TOKENS = 1024` plus `TEMPLATE_OVERHEAD = 200` (1224 tokens).
- **GELU:** HF/XLM-Roberta `hidden_act = "gelu"` is the exact erf-based GELU;
  llama.cpp's `LLM_FFN_GELU` uses the tanh approximation. The pure-Blood
  graph uses `qmd.compute.gelu_exact` (erf) to match HF.
- **Upstream mismatch (important):** Rust qmd v1.3.0 `rerank.rs` uses the
  Qwen3-reranker chat template and extracts `yes`/`no` logits from the last
  token. The cached model is `bge-reranker-v2-m3` (`arch = bert`, `cls.*`
  head, no chat template). llama.cpp's BERT graph produces embeddings, not
  logits; qmd's `get_logits_ith` path is incompatible with this model and
  likely yields a constant score (or an error swallowed to 0.0). The
  pure-Blood rerank engine should implement the BERT cls-head path and treat
  llama.cpp server `/v1/rerank` with `--embedding --pooling rank` (or the HF
  model) as the parity target. Optionally dispatch on `general.architecture`
  to keep a Qwen3-reranker path for a Qwen3 reranker GGUF.

#### 3.4.3 Qwen3 1.7B (`qwen3`)

From llama.cpp `src/models/qwen3.cpp`:

- Forward: token embedding lookup; per layer: RMSNorm `attn_norm`; QKV
  (`Q` 2048→2048, `K`/`V` 2048→1024, GQA 2:1); per-head RMSNorm
  `attn_q_norm`/`attn_k_norm` (128); RoPE NEOX base 1e6; causal attention
  scale `1 / sqrt(128)`; `wo`; residual add; RMSNorm `ffn_norm`; SwiGLU
  (`silu(ffn_gate) * ffn_up` → `ffn_down`); residual add. Final RMSNorm
  `output_norm`; `output.weight` (2048×151936 Q6_K) → logits.
- Generation (qmd `generate.rs`): prompt
  `/no_think Expand this search query into different forms for retrieval.\nOutput format (one per line):\nlex: keyword terms for BM25 search\nvec: semantic query for vector search\nhyde: hypothetical document that would answer the query\n\nQuery: {query}\n`,
  max 300 tokens, `n_ctx = 4096`, tokenize `add_special = true`,
  `parse_special = true`; sampler chain temp 0.7, top_k 40, top_p 0.9,
  dist seed 42; stop on EOG; detokenize with `token_to_piece(special=true)`
  and lossy UTF-8 per piece (matching qmd).
- Sampler parity: llama.cpp's `dist` uses `std::mt19937` seeded with 42 and
  `std::uniform_real_distribution<double>(0, 1)`. Exact token-for-token parity
  can depend on the C++ standard library's distribution implementation. Plan:
  implement deterministic greedy/temperature sampling for tests; for qmd
  parity, assert the parsed query structure and semantic validity, and port
  mt19937 + a fixed uniform mapping if exact parity is required.
- KV cache: 28 layers × 2 (K/V) × 4096 ctx × 1024 KV dim × 4 bytes ≈ 939 MiB
  in f32 (≈ 470 MiB in f16). Use incremental decode for generation; use online
  softmax or chunked attention to avoid materializing a 4096×4096 attention
  matrix per head.

### 3.5 Compute kernels and measured feasibility

Measured on Mikasa (Apple M4 Max, 36 GB, Blood 0.0.19, single thread) with
`std.simd.f32x8` and dequantize-to-f32-scratch + SIMD dot:

Phase 0 probe (200k reps / 200 matvecs):

| Kernel | Time | Throughput |
| --- | ---: | ---: |
| f32 dot, 768 elements, scalar | 70.4 ms / 200k reps | 4.365 GFLOP/s |
| f32 dot, 768 elements, `f32x8` | 11.3 ms / 200k reps | 27.082 GFLOP/s |
| Q8_0 dequant + dot, 768×768 matvec × 200 | 13.3 ms | 17.760 GFLOP/s |
| Q4_K dequant + dot, 768×768 matvec × 200 | 16.5 ms | 14.330 GFLOP/s |
| Q6_K dequant + dot, 768×768 matvec × 200 | 22.6 ms | 10.420 GFLOP/s |

Phase 3a `blood bench` (-O3, single thread, median ns/iter; 768×768 matvec):

| Benchmark | Median ns/iter | Throughput |
| --- | ---: | ---: |
| `bench_dot_f32` (768 elements) | 53.7–59.6 | 25.8–28.6 GFLOP/s |
| `bench_matvec_f32` | 42,942–50,202 | 23.5–27.5 GFLOP/s |
| `bench_matvec_q8_0` | 82,467–86,536 | 13.6–14.3 GFLOP/s |
| `bench_matvec_q4_k` | 106,256–117,811 | 10.0–11.1 GFLOP/s |
| `bench_matvec_q6_k` | 122,063–126,904 | 9.3–9.7 GFLOP/s |
| `bench_matmul_q8_0` (batch 8) | 685,542–756,875 | 12.5–13.8 GFLOP/s |

The threading benchmark (`src/bench_par_tests.blood`, `std.tasks.PoolTasks`)
shows ~3–4× speedup on 768×768 Q8_0 matvec (release test harness; `blood
bench` does not provide `std.tasks.Tasks`). The single-thread Q8_0 gate
(≥10 GFLOP/s) is met by `blood bench`.

Rough single-thread estimates (ignoring norms/attention overhead):

- **EmbeddingGemma**: ~120M transformer parameters per token (the 201M
  token-embedding parameters are only a lookup) → ~240 MFLOP/token; at
  ~15 GFLOP/s ≈ 16 ms/token; 512 tokens ≈ 8 s, a short query ≈ 0.3 s.
  Row-parallel matmul with `std.tasks.par_for_chunks_mut` should give a
  multi-core speedup; target ~1–2 s per 512-token document.
- **BGE reranker**: ~302M transformer parameters per token → ~604 MFLOP/token;
  at ~12 GFLOP/s ≈ 50 ms/token; 512 tokens ≈ 25 s single-thread. Parallelize
  across rows and candidates; batch candidates to reuse weights. Target a few
  seconds per pair on multiple cores.
- **Qwen3 1.7B**: ~1.29B transformer parameters per token → ~2.58 GFLOP/token;
  at ~10 GFLOP/s ≈ 0.26 s/token; 300 tokens ≈ 78 s single-thread. With 8–12
  cores and fused kernels, target ~10–20 s. Query expansion is the
  latency-sensitive step; pure Blood is feasible but needs threading and
  fused quantized dot products to be interactive. qmd already supports remote
  LLM configuration as a fallback.

Optimizations to try after correctness:

- Fused quantized dot (Q8_0/Q4_K/Q6_K weights × Q8_0 activations) to avoid
  writing f32 scratch and to halve activation bandwidth.
- Row-parallel matmul with `std.tasks.par_for_chunks_mut`; GGUF tensors are
  row-major `[in, out]`, so each output row is contiguous in the input
  dimension.
- Cache dequantized weights only where memory allows (EmbeddingGemma Q8_0
  ≈ 1.2 GiB f32; BGE ≈ 2.2 GiB; Qwen3 ≈ 6.8 GiB — not recommended for Qwen3).
- Use f16 KV cache for Qwen3 if memory matters; keep f32 for parity first.

### 3.6 Verification strategy

- **Unit/fixture tests**: dequant blocks vs reference dumps; tokenizer IDs vs
  llama.cpp dumps; matmul vs naive; RMSNorm/LayerNorm/GELU/RoPE/softmax;
  sampler determinism.
- **Model parity**: dump Rust qmd embeddings and (for rerank) llama.cpp server
  `/v1/rerank` scores on the cached models; compare pure-Blood outputs within
  tolerance (embedding cosine > 0.999; rerank score diff < 1e-3; generation
  structure/semantics, greedy exact where possible).
- **Property tests**: block layout invariants against `pkg/gguf.block_layout`,
  tokenizer determinism/roundtrip, attention mask invariants, KV cache
  append/read consistency.
- **`pkg/verify` model**: generation loop / KV cache state machine (append,
  context limit, stop on EOG, sampler state) with planted bugs; input-shaped
  tokenizer/dequant logic stays in property + fixture tests per crew rules.
- **Differential harness**: once the CLI exists, compare pure-Blood CLI output
  against the Rust qmd binary for embed/rerank/query.

### 3.7 Phased plan

1. **Phase 1 — engine core (done as Phase 3a)**: GGUF loader (header prefix +
   tensor spans + `read_exact_at`), dequant F32/F16/Q8_0/Q4_K/Q6_K + fixtures,
   matmul/norm/activation/RoPE/attention primitives, tokenizers SPM/UGM/BPE +
   fixtures, microbenchmarks + threading benchmark. Gate: tokenizer parity on
   the fixture corpus, dequant parity ≤ 1e-5, Q8_0 matmul ≥ 10 GFLOP/s
   single-thread. All met; see the Phase 3a status section above.
2. **Phase 2 — embedding (done as Phase 3b)**: EmbeddingGemma graph + mean
   pool + dense head; parity vs qmd embeddings (cosine > 0.999, dim 768);
   benchmark 512-token document. Results: min cosine 0.9999988, dim 768;
   5.66 s single-thread / 1.24 s row-parallel (14 threads) for 512 tokens;
   see the Phase 3b status section above.
3. **Phase 3 — rerank (done as Phase 3c)**: BERT graph + cls head + sigmoid;
   parity vs HF (with the GGUF weights dequantized to f32) within 1e-3;
   document the qmd rerank mismatch and the llama.cpp server template/GELU
   divergence; benchmark 20 candidates. Results: max logit diff 6.68e-6 over
   20 pairs; 32.36 s sequential / 5.54 s row-parallel (5.84×); see the Phase
   3c status section above.
4. **Phase 4 — generation**: Qwen3 graph + KV cache + sampler + detokenizer;
   parity vs qmd query expansion (structure/semantics; greedy exact);
   benchmark 300 tokens.
5. **Phase 5 — integration**: engine facade matching qmd embed/rerank/generate
   traits, model cache, CLI/MCP wiring, differential harness vs Rust qmd.

### 3.8 Risks and open questions

- **Rerank mismatch (resolved in Phase 3c)**: qmd's Qwen3 template/yes-no
  logits are incompatible with the BERT `bge-reranker-v2-m3` model. The
  pure-Blood engine implements the BERT cls-head path and uses HF with the
  GGUF weights as the parity target; the llama.cpp server divergence (single
  `</s>`, tanh GELU, CPU approximations) is documented and recorded in
  `fixtures/rerank/parity.json`.
- **EmbeddingGemma details (resolved in Phase 3b)**: dense_2/dense_3 have no
  activation, mean pooling is over all tokens, input embeddings are scaled by
  `sqrt(n_embd)`, SWA pattern is `il % 6 < 5` with symmetric window 512,
  attention is bidirectional, and per-layer RoPE base is 1e4 (SWA) / 1e6
  (global). Verified against Rust qmd output (min cosine 0.9999988).
- **Tokenizer parity**: SPM merge algorithm (not Viterbi), UGM normalization
  (no charsmap in this GGUF; `add_space_prefix`), BPE qwen2 regex lookahead.
  Generate reference fixtures from llama.cpp.
- **Sampler RNG parity**: mt19937 + uniform distribution may differ across
  C++ standard libraries; test structure/greedy, port RNG if exact parity is
  required.
- **Performance**: Qwen3 1.7B may be too slow for interactive use without
  threading/fused kernels; measure in Phase 1 and keep remote LLM fallback.
- **Memory**: 1.28 GiB file + KV cache; use `read_exact_at`/streaming and f16
  KV cache if needed.
- **No mmap in `std.sys`**: only `read_exact_at`/`advise_file`; per-row file
  reads may be slow, so read small models whole and chunk large ones.
- **`pkg/gguf` header prefix**: `inspect` needs the full tensor table; grow
  the prefix until `Status.Ok`.
- **Special token parsing**: match `tokenizer_st_partition` semantics for
  `parse_special = true/false` and EOG ids.
- **BERT input template and sigmoid**: verify against HF/llama.cpp server.

## 4. Recommendation

Use `pkg/gguf` for validation, metadata, tensor spans, and block geometry;
implement dequantization, tokenizers, graphs, and sampling in pure Blood.
Measured SIMD throughput makes EmbeddingGemma and BGE rerank feasible in pure
Blood; Qwen3 query expansion is feasible but needs threading and fused kernels
to be interactive. Start Phase 1 with dequant/tokenizer/matmul parity fixtures
and a multi-thread benchmark gate; do not block store/search work on the
inference engine.
