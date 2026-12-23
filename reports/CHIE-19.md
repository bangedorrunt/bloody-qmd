# CHIE-19 — bloodyqmd Phase 2: LLM drivers, engine interfaces, hybrid search orchestration

## Outcome

`bangedorrunt/bloodyqmd` (`main`) now has Phase 2 at commit `4ba8aa1`:

- **`src/models/engine.blood`** — `RemoteDriver` for Ollama (`/api/embed`,
  `/api/chat`) and OpenAI-compatible (`/v1/embeddings`,
  `/v1/chat/completions`) endpoints: URL builders, embed/chat request builders,
  `std.json.Cursor` response parsers, `embed`/`complete`/`expand_query`, and
  `build_expansion_prompt` (no `/no_think`, matching Rust `engine.rs`).
  `Transport` service + `HttpTransport` layer over `http.Client`;
  `InferenceEngine` enum + constructors/dispatch; `LlmDriver` service +
  `RemoteLlm` layer; `client_error_text`.
- **`src/embed.blood`** — `cosine_similarity`, `fmt_document`/`fmt_query`,
  `EmbeddingEngine` service, `RemoteEmbedding` and `NoopEmbedding` layers.
- **`src/rerank.blood`** — `Scored`, `RerankCandidate`,
  `format_reranker_prompt`, `softmax_pair`, `candidate_document`,
  `rerank_blend_weight`, `blend_rerank_score`, `sort_scored(move scored)`,
  `RerankEngine` service, `RerankRequest`/`build_rerank_request`/
  `parse_rerank_response`, `RemoteRerank` (`{base_url}/rerank`) and
  `NoopRerank` layers.
- **`src/generate.blood`** — existing `QueryExpander`/`TextGenerator` traits,
  expansion prompt, parse, `expand_query_with`, plus `GenerationEngine`
  service, `RemoteGeneration` and `NoopGeneration` layers.
- **`src/search.blood`** — added `serialize_queries(queries)` (private in Rust
  `store.rs`) for testability.
- **`src/store.blood`** — `SearchOptions { expand, rerank }`,
  `Store.attach_context`, `Store.expand_queries`, `Store.apply_reranking`,
  `Store.execute_search_pipeline`, `Store.structured_search`,
  `Store.search_with_queries`; private `collect_search_results`/
  `find_result_pos`.
- **`src/search_flows.blood`** — `SearchRequest`, `SearchFlowResult`,
  `EmbedOptions`, `EmbedReport`, `search_flow`, `vsearch_flow`, `query_flow`,
  `embed_flow` (ports `cmd_search`, `cmd_vsearch`, `cmd_query`, `cmd_embed`
  from `qmd-cli/src/main.rs`), with private `dedupe_sort_truncate`/
  `finalize_results`/`run_fts`/`embed_deadline`.
- **`src/verify/search_model.blood`** — `pkg/verify` model of the hybrid search
  pipeline (expansion -> FTS + vector lists -> RRF -> min-max normalization ->
  top-N rerank blend -> limit) over three keys, 0..3 hits per backend, 1..3
  limit, 0..3 LLM queries. Invariants: expansion non-empty, strong FTS signal
  skips LLM expansion, every non-empty list fused, scores normalized to
  [0, 1], rerank runs when enabled and keeps all fused results, limit
  respected, sorted descending, unique keys, idle state clean. `SearchSut`
  conforms to real `qmd.search`/`qmd.rerank` helpers; `BrokenSearchSut` bugs
  1..4 (ignore strong signal, skip normalization, skip limit, skip rerank);
  eight planted model bugs (1..8) plus an honest `Survives` check.
- **Tests** — `models/engine_tests.blood` (8), `embed_tests.blood` +
  `rerank_tests.blood` (11), `generate_tests.blood` (7), `search_tests.blood`
  (20), `store_tests.blood` (22), `search_flows_tests.blood` (7),
  `verify/search_model_tests.blood` (14). Total suite: 239 tests.
- **Deps** — `package.blood` adds `http` with caps `.Clock`, `.Fs`, `.Net`,
  `.Process`, `.Random`, `.Scheduler` and grants for `http/schedule`,
  `http/tls`, `http/tls.io`; `cli/package.blood` expands the `qmd` dep caps to
  `[.Clock, .Env, .Fs, .Net, .Process, .Random, .Scheduler, .Stdio]`;
  `package.lock` updated via `blood pkg lock` (8 verified deps).
- **README** — Phase 2 status, 239 tests, module map, search model description,
  engine/search notes and differences, updated seams for Phase 3/4.

Gate results (Blood 0.0.19, Mikasa macOS arm64):

- `blood check` — exit 0 (`ok: check`).
- `blood test` — exit 0 (`listed=0 picked=239 executed=120 passed=239 failed=0
  skipped=0 refused=0 cached=119`).
- `blood lint src cli/src` — exit 0 (`ok: 0 lint findings`).
- `blood build` — exit 0 (`ok: built qmd.main -> qmd`).

### Documented differences from Rust qmd v1.3.0

- **Engine interfaces are services.** Blood traits are strictly pure (no
  `needs`), so capability-bearing interfaces are `service` + `layer`:
  `EmbeddingEngine`, `RerankEngine`, `GenerationEngine`, `LlmDriver`, and
  `Transport`. Pure `TextGenerator`/`QueryExpander` traits remain for
  expansion. Phase 3 GGUF implements the services as layers; tests use fakes
  and never hit the network.
- **Remote drivers.** `RemoteGeneration.generate` ignores `max_tokens`,
  matching the Rust remote driver. `RemoteRerank` posts to
  `{base_url}/rerank` (llama.cpp-style); Rust has no remote rerank, so this is
  an added HTTP seam for the BERT cls-head reranker.
- **No-op layers.** `NoopEmbedding`, `NoopGeneration`, `NoopRerank` cover
  disabled phases; `SearchOptions { expand, rerank }` flags replace Rust's
  optional generator/reranker references.
- **Search orchestration.** `expand_queries` and `apply_reranking` catch engine
  errors and fall back to simple expansion / unranked results, so they do not
  raise; `structured_search`, `search_with_queries`, and
  `execute_search_pipeline` likewise catch store/engine errors and do not
  raise. `attach_context` resolves context from `store.cfg` via
  `qmd.collections.resolve_context`.
- **Search flows.** Empty query fails with
  `qmd.error.Error.Config("query is empty")`. `embed_flow` honors the timeout
  deadline and reports cleared/total/embedded/skipped counts and warnings.

## PR

No PR — direct push to `main` per crew rules. Commit `4ba8aa1` on
`bangedorrunt/bloodyqmd` (`git push origin HEAD:refs/heads/main`). A follow-up
commit adds this report under `reports/CHIE-19.md`.

## Needs

None. Phase 2 is complete and green. Phase 3 (GGUF engine) can implement
`EmbeddingEngine`, `RerankEngine`, `GenerationEngine`, and
`qmd.chunk.Tokenizer`; Phase 4 (CLI/MCP) can wire flags to
`qmd.search_flows.*`, `qmd.store.Store`, `qmd.formatter.*`, and the engine
layers.

## Cost

One crew thread (deepseek flash), no subagents, no external spend, no network
model downloads. Local compute: Blood check/test/lint/build plus model
iteration; all tests run offline with fakes.

## Lesson

- Blood traits cannot declare `needs`, so any interface that calls a
  capability-bearing engine must be a `service` with `layer` implementations;
  keep pure traits for pure seams.
- A planted model bug must remain observable after downstream guards. The
  "rerank drops remaining" bug was masked by the limit truncation, so the model
  now records `rerank_len` before truncation and checks `rerank-keeps-all`.
- `verify.breaks` reports the first failing invariant; order checks and target
  the invariant that actually fires for each mutant.
- `blood lint` flags needless clones and unused `fails` rows; dropping
  `fails` from functions that catch all errors requires removing `?` at
  callers, including tests.
