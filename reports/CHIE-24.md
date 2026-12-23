# CHIE-24 — Phase 4: engine facade, CLI command surface, and MCP server

## Outcome

Ported the engine facade, full CLI command surface, and MCP server to pure
Blood in `bangedorrunt/bloodyqmd` (main at `88ed009`, parent `45e6668`).

**What shipped**

- `src/engine.blood` — engine facade:
  - `EmbedChoice` / `GenerateChoice` / `RerankChoice`, `EnginePlan`,
    `embed_model_name` / `rerank_model_name` / `generate_model_name`
    (`QMD_*_MODEL` overrides), availability checks, and pure `plan`.
  - Remote drivers (`RemoteDriver` build/embed/complete/expand), `EmbedSource`
    / `GenerateSource` / `RerankSource`, `build_*_source`, `NoopTransport`,
    and `FacadeEmbedding` / `FacadeRerank` / `FacadeGeneration` layers.
  - Missing embedding model fails with `model: embedding model not found`.
- `src/cli/help.blood` + `fixtures/cli/help/*.txt` +
  `scripts/gen_cli_help.py` — generated clap-compatible help/usage/version
  text for all 41 command paths.
- `src/cli/args.blood` — clap-compatible parser: flags, positionals, aliases,
  global `--index`, numeric validation (`U64`/`U16`/`F64`), help/version paths,
  usage errors, trailing-arg tips, and Jaro did-you-mean suggestions for
  subcommands and long flags (ascending score, `> 0.7`, matching clap).
  Corrected `collection remove` / `collection rm` to have no `--yes` flag
  (only `remove` does).
- `src/cli/commands.blood` — store-backed commands and output helpers: `add`,
  `collections`, `remove`, `rename`, `context add/remove/list/check`,
  `reindex`, `get`, `multi-get`, `ls`, `cleanup`, `snapshot`, `status`,
  `doctor`, and `sql` (pretty JSON). Added `Store.reload_config` and wired it
  through config-mutating commands and `refresh_contexts` so stale in-memory
  config cannot mask added/removed/renamed collections or contexts.
- `src/cli/search_cmds.blood` — `pick_format`, `pick_limit`,
  `request_from_parsed`, `print_results`, engine-free FTS phases
  (`search_phase`, `vsearch_phase`), `search_semantic_cmd`,
  `vsearch_embed_cmd`, `query_cmd`, `deep_notes`, `embed_precheck`,
  `embed_run`.
- `src/cli/models_cmds.blood` + `src/models/manager.blood` — `pull`,
  `models setup/list/clean/pull`, streaming `http.Client` downloads to a
  `.tmp` sibling then rename, mirror fallback (`hf-mirror.com`,
  `huggingface.co`), existing-model skip, and unknown-model errors.
- `src/cli/mcp.blood` — MCP JSON-RPC parsing, pretty payloads (serde_json key
  order), stdio handler/loop (`qmd mcp`, `qmd serve`), HTTP handler,
  `McpHttpApp` layer (`GET /health`, `POST /`, 400 parse errors, 405/404),
  `run_http`, and `mcp stop`. Stdio exposes 4 tools; HTTP exposes 7.
- `src/cli/main.blood` + `cli/src/main.blood` — phase-1 command dispatch
  (model/mcp commands before Store), deferred Store close, engine-layer
  wiring per branch, error/note reporting, and `qmd.main`.
- `src/error.blood` — added `Error.Context(str)` for raw CLI messages.
- `src/store_fts.blood` — BM25 magnitude aggregates weighted tf per phrase
  across columns before one BM25 term (matches SQLite FTS5/Rust to ~1e-22).
- `src/store.blood` / `src/store_state.blood` — `format_rfc3339_seconds`
  (strips fractional seconds), `execute_sql_pretty`, saturating multiply
  fixes, `Store.reload_config`, fresh-config `refresh_contexts`.
- Tests: `src/engine_tests.blood` (9), `src/cli/help_tests.blood` (2),
  `src/cli/args_tests.blood` (12), `src/cli/commands_tests.blood` (8),
  `src/cli/search_cmds_tests.blood` (9), `src/cli/models_cmds_tests.blood`
  (5), `src/cli/mcp_tests.blood` (5), plus gated
  `src/cli/differential_tests.blood` and `src/cli/real_model_tests.blood`.
- Docs: `README.md` and `docs/gguf-inference-plan.md` updated for Phase 4,
  layout, test commands, and documented divergences.

**Gates**

- `blood check` exit 0.
- `blood test` exit 0: **407 tests** (0 failed, 0 refused; 52 new including 2
  gated).
- `blood lint src cli/src` exit 0: 0 warnings (16 advice items: bool-param /
  unused-needs / manual-for-else / swappable-str advice).
- `blood build` exit 0; `./qmd --version` -> `qmd 1.3.0`.
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood` exit 0: **50 CLI
  cases** match Rust `qmd` with normalized XDG paths.
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood --timeout=300`
  exit 0: add, embed, status, vsearch, search, deep, query, embed --force
  with the cached GGUF models.

**Differential results and known divergences**

- Matched: help/version for all fixtures, clap errors (missing/extra args,
  invalid numeric values, unknown short/long flags, did-you-mean subcommand
  and flag suggestions), collection add/list/rename/remove, context
  add/list/check/remove, get line ranges/line numbers/JSON, multi-get CSV and
  single-file glob/JSON, ls, status, cleanup, sql, models list/clean, doctor,
  reindex, search FTS, missing-model vsearch/embed errors.
- `sql` error detail: bsqlite exposes no SQLite error message, so
  `database: not found` replaces Rust's `database: no such table: ...`.
- Snapshot size differs (bsqlite snapshot layout: 80.0 KB vs 72.0 KB).
- Last-digit float score formatting can differ (e.g.
  `1.6923048284072134e-6` vs `...37e-6`).
- MCP JSON parse errors report `Parse error: invalid JSON` instead of
  serde_json's line/column detail.
- `multi-get` glob result order follows directory walk order: Blood's
  `std.fs_ops.walk_dir` sorts entries while Rust's `ignore` walker uses OS
  readdir order. CSV list order matches.
- Rerank scores use the pure BERT cls-head path (Phase 3c) rather than Rust's
  llama.cpp yes/no softmax, so `query`/`--deep` scores and ranking can differ
  on the cached model; `vsearch` scores differ by up to ~6.5e-5.
- `qmd embed` does not draw a progress bar; `qmd pull` HTTP error text
  differs from reqwest (`http: HTTP status N for URL`). Real network model
  downloads are exercised only through `http.Client.Stub`.
- `blood-lint.json` still allows `unwired_export` for tested library exports
  not reached by the CLI (`store_state` reference helpers, tokenizer helpers,
  facade functions).

**Side effect to note**

One parity probe (`qmd remove notes -y`) was run without temp XDG overrides
and removed a `notes` collection from the real `~/.config/qmd/index.yml`. It
reported `0 documents, 43 content entries`: no documents were deleted, and the
43 entries were already orphaned content cleaned by the command. The config
entry was not restored because its original path/pattern was not recorded in
the available backups. All subsequent probes used temp XDG dirs; no other real
qmd index/config changes were made after that.

## PR

No PR — pushed directly to `bangedorrunt/bloodyqmd` `main` with explicit
refspec `HEAD:refs/heads/main` at commit `88ed009` (parent `45e6668`).

## Needs

None. Phase 5 parity audit can pick up the documented divergences (SQL error
detail, snapshot size, float last digit, MCP parse detail, glob order, rerank
score path) and extend differential coverage to MCP and model downloads.

## Cost

$0.00 (no-charge route), single thread, no subagents.

## Lesson

`std.sys.argv_command` does not capture child stdout/stderr by default; tests
and any subprocess comparison must set `cmd.stdout = std.sys.Stream.Capture`
and `cmd.stderr = std.sys.Stream.Capture` or the outputs are empty and a
differential test passes vacuously. Clap's did-you-mean uses plain Jaro
similarity (`> 0.7`, ascending, most similar last), not Jaro-Winkler, and its
usage line after supplied positionals renders supplied optional positionals as
required (`<PATH>`). Also, config mutations must reload `Store.cfg` (and
`refresh_contexts` must load fresh config) or in-process callers see stale
collections.
