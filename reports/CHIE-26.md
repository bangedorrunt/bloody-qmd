# CHIE-26 — switch MCP server to blood-mcp with qmd parity

## Outcome

Replaced bloodyqmd's hand-written MCP protocol implementation with the
`mcp` package (blood-mcp, pinned commit
`c1156f21a7ea6545b9ad6497167c2f9b8931a1b5`) while preserving Rust qmd v1.3.0
tool behavior, payloads, errors, and CLI/HTTP flows. Code/docs commit:
`2ebbae1` (`2ebbae1189b4af734d3a7b13caa404b9ae5b6fbd`).

**What shipped**

- **Dependencies** (`package.blood`, `cli/package.blood`, `package.lock`):
  added the `mcp` Git dependency pinned to
  `c1156f21a7ea6545b9ad6497167c2f9b8931a1b5`; `blood pkg lock` verified 12
  deps. Only `mcp -> http.tls` and `mcp -> jose` grants were needed; the
  other listed grants caused duplicate `schedule`/`tls`/`tls.io` errors.
- **MCP server** (`src/cli/mcp.blood`):
  - `StdioTools` (4 tools: `qmd_search`, `qmd_get_file`, `qmd_collections`,
    `qmd_status`) and `HttpTools` (7 tools: adds `qmd_vsearch`,
    `qmd_multi_get`, `qmd_query`) as hand-written `mcp.Tools` layers with
    raw `inputSchema` JSON strings matching Rust qmd exactly.
  - `McpEmbed` shareable service with `LocalMcpEmbed` (GGUF),
    `RemoteMcpEmbed` (remote driver), and `NoopMcpEmbed` layers.
  - `McpGate`/`SerialMcpGate` serialize store access across blood-mcp's
    worker pool because bsqlite holds an exclusive file lease per open
    connection; this also matches Rust HTTP's `store.lock().await` around
    each tool call.
  - `HealthRoutes` (`mcp.HttpRoutes`) serves `/health` GET/HEAD 200
    `application/json`, other methods 405 `Allow: GET,HEAD`.
  - `server()` (`qmd` 1.3.0), `print_http_startup`, `bind_local`,
    `cmd_mcp_stop`; `mcp.serve_stdio(server, 4)` and
    `mcp.serve_http_with(server, HttpConfig { path: "/" }, .None, listener)`.
  - `run_tool` preserves Rust payloads: stdio search includes `context`,
    HTTP search excludes it; `qmd_get_file` body text; stdio collections
    pretty JSON with `last_modified`; HTTP collections/status compact
    `structuredContent`; `qmd_multi_get` body/title/file; `qmd_query` uses
    `expand_simple` + precomputed embeddings + RRF (matching Rust's
    `structured_search` with no generator/reranker); missing embedding model
    returns `model: model not found: <path>`; unknown tool/missing document
    codes and messages match.
  - `fts_query_error` predicts Rust's SQLite FTS5 error text for raw queries
    when `build_fts5_query` returns `None` (empty/whitespace, punctuation,
    all-negative, unterminated quotes, etc.); verified against 612 probe
    queries across 7 corpora with 0 mismatches.
- **CLI wiring** (`src/cli/main.blood`, `cli/src/main.blood`): `McpStdio`
  and `McpHttp` engine work carry `cfg`/`home`/`busy_ms`; stdio and HTTP
  branches provide `SerialMcpGate`, `McpEmbed` (local/remote/noop), and
  `StdioTools`/`HttpTools`; HTTP closes the listener on exit.
- **Store/engine helpers** (`src/store.blood`, `src/models/engine.blood`):
  `Store.open_readonly` (opens an existing DB without schema writes, applies
  busy timeout) and `Store.search_with_embeddings` (hybrid RRF with
  precomputed embeddings, no rerank); `Transport` made `shareable` so
  `RemoteMcpEmbed` can be a shareable layer.
- **Removed hand-written protocol**: deleted `src/cli/json_strict.blood` and
  the old `McpRequest`/`McpHttpApp`/`run_stdio`/`run_http` code.
- **Tests** (`src/cli/mcp_tests.blood`, `src/cli/differential_tests.blood`,
  `src/verify/mcp_model.blood`, `src/verify/mcp_model_tests.blood`):
  - MCP tests cover stdio/HTTP tool lists, tool calls/payloads, missing
    model and FTS errors, `/health`, stdio `serve_stdio` flow, and HTTP
    Streamable flow (initialize, session id, tools/list, all 7 tools, SSE on
    2025-11-25, JSON on 2026-07-28).
  - Differential tests now compare semantic parity for stdio (tool lists,
    all 4 tools, errors, raw FTS5 errors) and HTTP (health, initialize,
    tools/list, all 7 tools, errors) while asserting the documented protocol
    differences.
  - `mcp_model` is now a pure dispatch/health model over 20 fixtures
    (21 states/40 edges, 14 mutants, 5 broken SUTs, 21 tests) conforming
    `qmd.cli.mcp.tool_class` and `qmd.cli.mcp.health_reply`.
- **Docs** (`README.md`, `docs/gguf-inference-plan.md`): updated status,
  dependencies, module map, test counts, verification model description,
  differential coverage, and the protocol-difference list.

**Protocol-level differences vs Rust qmd (documented in README)**

- blood-mcp implements MCP 2025-11-25/2026-07-28; Rust qmd answers
  2024-11-05. `initialize` requires `protocolVersion`; capabilities include
  `logging` and `tools.listChanged:false`; `serverInfo` matches.
- Stdio notifications (no `id`) get no response; `notifications/initialized`
  with an `id` is `-32601 method not found`. Rust replies to every line.
- JSON-RPC error codes/messages differ for malformed requests (missing
  params, non-object params/arguments, array form, duplicate fields, trailing
  content, parse-error text, unknown-method text). Tool-level errors match.
- HTTP is Streamable HTTP: `Accept: application/json, text/event-stream` and
  `Content-Type: application/json` required; `Mcp-Session-Id` after
  initialize; `tools/call` returns SSE on 2025-11-25 and JSON
  (`resultType: complete`) on 2026-07-28. Rust is stateless plain JSON-RPC.
- HTTP non-JSON-RPC responses differ: `GET /` 406 vs 405 `Allow: POST`; 404
  body `not found` vs empty; 405 `Allow: GET, POST, DELETE` vs `POST`;
  415/400 JSON-RPC error bodies vs plain text; trailing JSON rejected vs
  ignored. `/health` GET/HEAD/405 and the startup banner match.
- Tool result envelopes: blood-mcp returns `content` plus
  `structuredContent`; Rust returns top-level `file`/`title` for
  `qmd_get_file`, top-level `collections` for `qmd_collections`, and
  top-level status fields for `qmd_status`. Payload text and field values
  match.
- blood-mcp's stdio worker pool may answer out of order; clients correlate
  by `id`.

**Gates (final tree)**

- `blood check` — ok.
- `blood test` — 453 picked, 453 passed (183 cached), 0 failed, 0 refused
  (gated tests return early without env gates).
- `blood lint src cli/src` — exit 0 (advice only).
- `blood build` — ok; `./qmd --version` -> `qmd 1.3.0`.
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood` — 3/3 passed
  (105 CLI cases, MCP stdio semantic parity, MCP HTTP semantic parity).
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood --timeout=300`
  — 2/2 passed (~94s debug), including Blood vs Rust parity on cached GGUF
  models.
- FTS probe verification: 612 raw queries across 7 corpora matched Rust
  SQLite FTS5 error messages exactly.

## PR

No PR — pushed directly to `bangedorrunt/bloodyqmd` `main` with explicit
refspec `git push origin HEAD:refs/heads/main`; code/docs commit `2ebbae1`
(this report is a follow-up commit on main).

## Needs

None. The MCP server is on blood-mcp with full tool/payload/error parity;
remaining protocol-envelope differences are documented as non-blocking
library/protocol differences.

## Cost

$0.00 (no-charge route), single thread, no subagents.

## Lesson

blood-mcp's worker pool opens concurrent store connections, which bsqlite
rejects with an exclusive file lease; serializing tool calls through a
shareable `McpGate` layer (holding a `Shared<Mutex<u8>>`) fixes it and matches
Rust HTTP's store mutex. For raw FTS5 queries, bsqlite hides SQLite's error
detail, so matching Rust's exact `database: fts5: ...` / `no such column: ...`
messages requires predicting SQLite's parser errors from the raw query; a
byte-level scanner validated against a 612-query probe corpus matched all
cases. Differential tests for a protocol library should compare semantic
results by request id and assert documented wire differences instead of
comparing raw stdout bytes.
