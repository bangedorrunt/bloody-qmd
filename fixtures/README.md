# Engine-core fixtures

These fixtures let the GGUF engine-core tests run offline. They are generated
from the cached qmd models under `~/.cache/qmd/models/` and from llama.cpp's
reference tools; the tests never load the cached models.

## `dequant.json`

46 dequantization cases: real blocks sampled from the three cached models plus
synthetic edge cases for every supported GGML type (F32, F16, Q4_0, Q4_1,
Q5_0, Q5_1, Q8_0, Q8_1, Q4_K, Q6_K). Each case records the GGML type, the
block bytes as hex, and the expected f32 output as little-endian hex. The
reference values follow the ggml dequantization formulas; `src/dequant_tests.blood`
checks parity within 1e-5.

## `tiny.gguf`

A small synthetic GGUF v3 file with scalar/string/array metadata, a tokenizer
vocabulary, and tensors of several types. `src/gguf_loader_tests.blood` uses it
to check metadata parsing, tensor lookup, whole-file reads, and row-range
reads.

## `tokenizers/`

- `<model>-tokenizer.gguf.z`: tokenizer-only GGUFs extracted from the cached
  models and zlib-compressed (the tests inflate them with
  `std.compress.deflate.inflate_zlib`).
- `<model>.json`: 47 corpus cases per model. Each case records the input text
  and the token IDs from `llama-tokenize` (llama.cpp build 12110, version
  0.9.0) in three modes: `default` (`add_special=true`,
  `parse_special=true`), `no_bos` (`--no-bos`), and `no_parse`
  (`--no-parse-special`).

Models: `embeddinggemma` (SPM), `bge-reranker` (UGM), and `qwen3` (BPE qwen2).
`src/tokenizer_tests.blood` checks exact parity on all 47 × 3 × 3 cases.

## Regenerating

The fixtures were produced with a small Python reference implementation of the
ggml dequant formulas and `llama-tokenize`; the generation scripts live with
the Phase 3a report artifact. To regenerate, extract the tokenizer keys from
each cached GGUF, run `llama-tokenize -m <model> --stdin --ids` (plus
`--no-bos` / `--no-parse-special`) over the corpus, and re-run the dequant
reference over sampled blocks. Keep the fixtures small and offline; do not
commit the cached models.

## `embed/`

- `tiny_embed.gguf`: synthetic 6-layer `gemma-embedding` model (embd 32,
  4 query heads / 1 KV head, head dim 8, FFN 64, SWA window 4, RoPE bases
  1e4 / 1e3, Q8_0 matrices, F32 norms, SPM vocab 268) used for offline graph
  tests. It exercises both SWA layers (`il % 6 < 5`) and a global layer
  (`il = 5`).
- `tiny_embed.json`: 9 reference cases (text, token IDs, 32-dim vector) from
  an independent Python implementation of the same graph over the dequantized
  weights. `src/embed_graph_tests.blood` checks token IDs and cosine > 0.9999
  (measured min cosine 0.9999998).
- `parity.json`: Rust qmd v1.3.0 reference embeddings for a 7-doc corpus
  (`arch.md`, `code.md`, `hello.md`, `long.md` 3 chunks, `medium.md`,
  `search.md`, `unicode.md`; 9 chunks total, 768-dim) plus 5 `qmd vsearch
  --json` cosine score maps. Generated with the Rust qmd binary (`qmd embed`,
  `qmd vsearch`) on a temporary collection; the tests reconstruct each chunk's
  `embed_text`/`embed_title` with `qmd.chunk.prepare_document_chunks` and
  compare cosine > 0.999, and compare query embeddings against the recorded
  `vsearch` scores within 1e-4.

## `rerank/`

- `tiny_bert.gguf`: synthetic 2-layer `bert` model (embd 16, 2 heads, head
  dim 8, FFN 32, context 32, F32 weights, UGM/t5 vocab 105) used for offline
  graph and service tests. It exercises token/position/token-type embeddings,
  LayerNorm, bidirectional attention, exact GELU FFN, the `cls` head, and the
  HF XLM-Roberta pair template.
- `tiny_bert.json`: 10 reference cases (query, document, token IDs, logit,
  probability) from an independent Python implementation of the same graph
  over the dequantized weights with exact erf GELU. `src/rerank_graph_tests.blood`
  checks token IDs and logit/probability parity within 1e-4 (measured max
  logit diff 1.19e-7).
- `parity.json`: 20 query/document pairs (4 queries × 5 documents) with the
  HF XLM-Roberta pair token IDs and four reference logits:
  - `logit_hf` / `prob_hf`: HF `XLMRobertaForSequenceClassification`
    (transformers 5.27.1, torch 2.16.0, float32) with the cached GGUF
    Q4_K_M weights dequantized to f32 and the HF `XLMRobertaTokenizer` pair
    template (`<s> query </s></s> doc </s>`). This is the primary parity
    target (same weights as the pure-Blood engine, exact erf GELU).
  - `logit_hf_orig`: the same HF model with its original f32 weights (shows
    the Q4_K_M weight-quantization effect).
  - `logit_llama_f32`: llama.cpp server 0.9.0 (build 12110) `/v1/rerank`
    with `--embedding --pooling rank -fa off` on an F32-dequantized copy of
    the GGUF, one document per request. llama.cpp uses a single `</s>`
    between query and document for this UGM tokenizer (`add_sep=false`) and
    the tanh GELU approximation, so these scores diverge from HF.
  - `logit_llama_q4`: the same llama.cpp server on the cached Q4_K_M GGUF
    (also quantizes activations to Q8_K for quantized matmul).
  `src/rerank_graph_tests.blood` checks the pure-Blood logit against
  `logit_hf` within 1e-3 (measured max diff 6.68e-6 over all 20 pairs) and
  records the llama.cpp divergence (max 1.34).

To regenerate the HF reference, load `BAAI/bge-reranker-v2-m3` with
`transformers`, overwrite its state dict with the GGUF tensors dequantized to
f32 (position embeddings shifted by 2 rows; GGUF row 0 equals HF row 2), and
run the HF tokenizer/model on each pair. The llama.cpp references were
generated with `llama-server --embedding --pooling rank --rerank -fa off`
using one document per request (multi-document requests batch sequences and
shift scores slightly). Do not commit the cached models or the F32 copy.

## `generate/`

- `tiny_qwen3.gguf`: synthetic 2-layer `qwen3` model (embd 32, 4 query heads /
  2 KV heads, head dim 8, FFN 64, context 512, RoPE base 1e6, Q8_0 matrices,
  F32 norms, BPE qwen2 vocab 268 with byte tokens, `hello`/`Ġworld` merges,
  and `<|endoftext|>`/`<|im_start|>`/`<|im_end|>` specials) used for offline
  graph and service tests.
- `tiny_qwen3.json`: 4 reference cases (prompt, token IDs, full logits,
  8 greedy tokens) from an independent Python implementation of the same
  graph over the dequantized weights. `src/generate_graph_tests.blood` checks
  token IDs, logits within 1e-3 (measured max diff 1.67e-6), and greedy tokens
  exactly.
- `tiny_qwen3_eog.gguf` + `tiny_qwen3_eog.json`: a deterministic tiny model
  whose output weights make `<|im_end|>` the argmax, used to test EOG stop
  (0 generated tokens, 1 sample step).
- `parity.json`: 8 query-expansion prompts with the Rust llama.cpp reference
  (via a small `llama-cpp-2` 0.1.158 harness mirroring `qmd/src/generate.rs`):
  prompt token IDs, greedy tokens/text (max 64 tokens), default-sampler
  tokens/text (temp 0.7, top_k 40, top_p 0.9, dist seed 42; max 300 tokens),
  and top-10 logits at the last prompt position. The tests compare prompt
  tokens, greedy/sampled tokens and text exactly, and top logits within 1.0
  (measured max diff ~0.33).

## `infer/`

Tiny synthetic GGUF models whose shapes and quantization kinds are accepted by
the Metal inference engine (`src/infer.blood`), generated deterministically by
`scripts/gen_infer_fixtures.py` (run from the repository root). They mirror
the tokenizer metadata of the existing tiny fixtures and let the ungated
`src/infer_tests.blood` regression tests exercise the `InferHost` paths.

- `tiny_gemma_metal.gguf`: 1-layer `gemma-embedding` (embd 64, FFN 64, 1 head,
  head_dim 64, context 64, Q8_0 matrices, F32 norms, SPM vocab 268). Loads as
  a Metal mmap model (`infer_model > 0`, `max_tokens = 64`); sequences longer
  than 64 tokens exercise the CPU reload fallback.
- `tiny_bert_metal.gguf`: 1-layer `bert` (embd 64, FFN 64, 1 head, head_dim
  64, context 8192, position table 1300 rows, F32 weights, UGM vocab 105).
  Loads as a Metal mmap model with `max_tokens = 1224`; 1225-token sequences
  exercise the CPU fallback past the GPU sequence budget.
- `tiny_bert_f16_metal.gguf`: the same BERT shape with F16 weight matrices
  (kind 1), context 64. Metal registration rejects F16, so `load_bert_with`
  falls back to the full CPU model (`infer_model == 0`, `layers.len() == 1`).
- `tiny_qwen3_metal.gguf`: 1-layer `qwen3` (embd 512, FFN 2304, 4 query heads
  / 2 KV heads, head_dim 128, context 4096, vocab 320 with the 268-token
  tokenizer, Q8_0 token embedding, Q4_K attention/FFN matrices, Q6_K output
  and `ffn_down`). Output row 0 is huge positive and all other rows are zero,
  so token 0 (`<|im_end|>`) is the greedy argmax; token rows 1..8 have
  distinct directions so their logits differ by more than 10%. Requests whose
  capacity exceeds the 2048-position GPU KV cache exercise the CPU reload
  fallback, and the Q6_K tensors exercise lazy repacking.
