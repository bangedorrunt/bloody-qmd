# CACHE GGUF MODELS ACROSS INVOCATIONS

Status: Accepted (implemented 2026-11-23)
Date: 2026-05-05
Deciders: [Human]

## Context

Every `qmd` command that interacts with a GGUF model (embed, generate, rerank) loads the model from disk via `LlamaModel::load_from_file()`. Each load reads the GGUF file, parses tensors, and allocates memory — a 100-500ms cost per invocation.

This affects three hot paths:

1. **`qmd query`** — loads embed + generate + rerank models sequentially in `run_deep_search()`. Currently pays the load cost up to 3 times per invocation.
2. **MCP server** (long-lived process) — each search request re-loads models from scratch. No benefit from the process being persistent.
3. **CLI commands** (`vsearch`, `embed`, `get`) — each pays the full load cost on every invocation.

The `LlamaBackend` singleton (ADR-0001) already proves the pattern: once initialized, reused forever. The GGUF model loading has no equivalent caching.

## Decision

Add a path-keyed GGUF model cache (`MODEL_CACHE`) in [`model.rs`](../../qmd/src/model.rs) behind `load_gguf_cached` and typed accessors (`get_cached_embed`, `get_cached_generate`, `get_cached_rerank`), using a **weak-by-default + scoped strong-pin** lifecycle (`ModelCacheGuard`). Modify each engine's `load_default()` to resolve through the cache.

Holding strong `Arc<LlamaModel>` references unconditionally in a process-wide `static` causes macOS `ggml-metal`'s C++ global destructor (`GGML_ASSERT([rsets->data count] == 0)`) to abort with `SIGABRT` (`exit 134`) when the process exits. Therefore:

1. **Default (unpinned, `strong_pins == 0`)**: `MODEL_CACHE` stores only `Weak<LlamaModel>` handles. Any overlapping engines inside the same process share the live `Arc<LlamaModel>`, and when those engines drop before process exit, the Metal allocations free cleanly while Metal is still alive.
2. **Pinned (`pin_model_cache()` → RAII `ModelCacheGuard`)**: Long-lived servers (`qmd mcp`, `qmd mcp --http`, external callers such as `chie mcp` / `chie daemon`) and multi-stage queries (`qmd query`) hold a `ModelCacheGuard` in `main`-scoped frames. While `strong_pins > 0`, `strong` retains `LoadedModel` handles across requests (~0 ms reload); when the last guard drops before process exit (or `clear_model_cache()` is called), `strong` clears and frees all Metal residency sets cleanly.

### Options Considered

1. **Per-engine static engine cache** — Store `GenerationEngine`/`RerankEngine`/`EmbeddingEngine` in `OnceLock`. Rejected because `EmbeddingEngine::embed_*` requires `&mut self` (lazy `dims`), forcing a global `Mutex`.
2. **Unconditional static `OnceLock<LoadedModel>`** — Initially proposed here, but empirically fails with `SIGABRT` on macOS process exit in `ggml-metal`'s C++ teardown when any strong `Arc<LlamaModel>` outlives `main()`.
3. **Two-tier canonical-path cache (`Weak` default + RAII `ModelCacheGuard`)** — Chosen. Avoids any public constructor break while remaining leak-safe for short-lived CLIs/tests and hot-cached for servers and multi-model pipelines.

## Consequences

### Positive
- Long-lived servers (`qmd mcp`, `chie mcp`, `chie daemon`) and `qmd query` keep GGUF models warm across requests and drop them cleanly on shutdown.
- Short-lived CLI invocations and unit tests never trip `ggml-metal`'s exit assertion even without installing top-level cleanup guards.
- Zero breaking API surface change — all existing callers continue using `load_default()`.

### Trade-offs
- Callers that expect repeated sequential `load_default()` calls across disjoint scopes within one long-lived process must hold a `pin_model_cache()` guard for the lifetime of that server/loop.
- Custom model paths loaded directly via `EmbeddingEngine::new(path)` or `GenerationEngine::new(path)` remain uncached unless routed through `load_gguf_cached(path)`.

## Implementation Plan

### Affected Paths
- `qmd/src/model.rs` — `ModelCacheState` (`weak` + `strong` + `strong_pins`), `ModelCacheGuard`, `pin_model_cache()`, `clear_model_cache()`, `load_gguf_cached()`, and `get_cached_{embed,generate,rerank}()`
- `qmd/src/embed.rs` — `EmbeddingEngine::load_default()` uses `get_cached_embed()` / `load_gguf_cached()` (supports `QMD_EMBED_MODEL` overrides)
- `qmd/src/generate.rs` — `GenerationEngine::load_default()` uses `get_cached_generate()`
- `qmd/src/rerank.rs` — `RerankEngine::load_default()` uses `get_cached_rerank()`
- `qmd-cli/src/main.rs` — `cmd_query`, `cmd_serve`, and `cmd_mcp_http` hold `pin_model_cache()`

### Verification

```bash
# 1. First invocation pays load cost
cargo build --release && target/release/qmd query "test" -n 1

# 2. Within MCP server, second request should not reload
target/release/qmd mcp --http --port 8181 &
curl -X POST http://localhost:8181 \
  -H 'Content-Type: application/json' \
  -d '{"jsonrpc":"2.0","method":"tools/call","params":{"name":"qmd_search","arguments":{"query":"test"}}}'
# Should respond without model-loading delay

# 3. clippy + tests
cargo clippy --all-targets
bash tests/integration_test.sh
```

## Verification Criteria
- [ ] First call to `load_default()` per model type loads the GGUF file (no regression).
- [ ] Subsequent calls to `load_default()` within the same process return immediately via `Arc::clone()`.
- [ ] `QMD_EMBED_MODEL` override bypasses cache and uses `load_gguf` as before.
- [ ] `cargo clippy --all-targets` passes (0 errors).
- [ ] All 29 integration tests pass.
- [ ] No public API changes — existing call sites compile without modification.

## Code ↔ ADR Linking
```rust
// governed-by: docs/decisions/0003-cache-gguf-models-across-invocations.md
```
