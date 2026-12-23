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
