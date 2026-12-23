# CHIE-25 — Phase 5: parity audit, verification hardening, final docs

## Outcome

Completed the Phase 5 parity audit of `bangedorrunt/bloodyqmd` (pure-Blood
port of qmd v1.3.0) against the Rust reference, fixed real behavior gaps,
hardened the `pkg/verify` suite with two new models, and rewrote the final
documentation. Main code/docs commit: `7564316` (parent `ea2c416`).

**Fixes shipped**

- **Clap-compatible CLI parser** (`src/cli/args.blood`):
  duplicate-flag errors for bool/value/multi flags; combined short-flag
  clusters (`-ff`, `-fn5`, `-y=1`); inline short `=` stripping (`-n=5`);
  `--help=`/`--version=` unexpected-value errors; `-h...`/`-V...` aliases;
  dash-value handling (`--x` missing value vs unknown, `--` terminator while
  expecting a value); root `-` subcommand; numeric empty/range/overflow/
  negative messages; global `--index` once per command level with subcommand
  override; clap's dynamic usage line for missing required arguments (supplied
  options render in encounter order before required positionals).
- **Collection scanning / ingest** (`src/gitignore.blood`, `src/store.blood`,
  `src/cli/commands.blood`):
  `scan_directory` honors `.gitignore`, `.ignore`, nested ignore files,
  negation, directory rules and `.git/info/exclude`; `ingest_collection_note`
  and `add`/`reindex` emit Rust's exact cliff-guard warning (zero-file scan or
  >25% deactivation, unless `--prune`).
- **MCP stdio/HTTP parity** (`src/cli/json_strict.blood`, `src/cli/mcp.blood`,
  `src/cli/main.blood`, `cli/src/main.blood`):
  strict serde_json-compatible syntax errors with line/column and flat node
  table; `McpRequest` schema parity (required string `jsonrpc`/`method`,
  duplicate-field and invalid-type errors, 4-element array form with len/trailing
  rules); HTTP generic-JSON semantics (any JSON value, `params: null` counts as
  present, trailing content after a valid value accepted like axum); axum-style
  routing for `/health` GET/HEAD and `POST /`; empty 404/405 bodies with
  `Allow: GET,HEAD` / `Allow: POST`; JSON content-type enforcement (415 for
  missing/text-plain, accepting `application/json` and `application/*+json`);
  empty/invalid-body 400 messages; missing-embedding `model: model not found:
  <path>` errors for HTTP `qmd_query`/`qmd_vsearch`; FTS5 syntax errors for
  empty/whitespace/punctuation MCP search queries.
- **Verification models** (`src/verify/cli_model.blood`,
  `src/verify/mcp_model.blood` + tests): CLI parse/dispatch model over 12
  clap edge-case fixtures with 9 planted mutants, conformance SUT over real
  `qmd.cli.args.parse`, broken SUTs and honest `Survives`; MCP request/dispatch
  model over 20 JSON-RPC fixtures with 14 planted mutants, conformance SUT over
  real `qmd.cli.mcp.parse_call` + dispatch classification, broken SUTs and
  honest `Survives`. Existing chunk/store/search/generate models audited: all
  have conformance SUTs, broken SUT checks, `verify.breaks` mutant checks and
  honest `Survives` checks and remain green.
- **Tests and docs**: `src/cli/mcp_tests.blood` expanded for strict parsing,
  HTTP 415/400/404/405/HEAD, preflight params, missing model, FTS errors;
  `src/cli/differential_tests.blood` expanded to three `QMD_DIFF=1` tests
  (105 CLI cases, MCP stdio corpus of 22 lines, MCP HTTP probe of 24
  requests); `src/cli/real_model_tests.blood` adds a Rust-parity test over
  add/embed/status/search/vsearch/query/`--deep`; `README.md` and
  `docs/gguf-inference-plan.md` updated for final status, module map,
  verification models, parity results and remaining divergences.
- **`blood-lint.json` audit**: removing `unwired_export` surfaces 169 warnings
  across intentional tested library/parity helpers, GGUF/tokenizer helpers,
  legacy v1/benchmark helpers and parser/dispatch helpers; allowance stays
  with that documented rationale.

**Gates (final tree, after all edits)**

- `blood check` — ok.
- `blood test` — 451 picked/executed, 451 passed, 0 failed, 0 refused
  (includes new CLI/MCP/gitignore/model tests; 2 gated tests return early
  without env gates).
- `blood lint src cli/src` — exit 0, 0 warnings (advice only).
- `blood build` — ok; `./qmd --version` -> `qmd 1.3.0`.
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood` — 3/3 passed:
  105 CLI help/version/parser/store/flow cases, MCP stdio JSON-RPC corpus,
  and MCP HTTP probe (curl) all match Rust `qmd` with normalized paths.
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood --timeout=300`
  — 2/2 passed (~70s debug), including Blood vs Rust parity on the cached
  GGUF models.
- Real-model manual audit: embed stderr/exit exact (`Loading embedding
  model…\n\nEmbedded 2 documents.\n`; ~0.36s Blood vs ~0.31s Rust on 2 docs);
  status exact; `search`, `vsearch --files`, `query --files`, `search --deep
  --files` exact output/order; `vsearch` scores differ ~1e-4 (0.593516 vs
  0.593417); query JSON scores differ (0.7177/0.0363 vs 0.625/0.375) while
  ranking order matches; MCP HTTP `qmd_search`/`qmd_vsearch`/`qmd_query`
  with real models return same files/docids/order.

**Remaining documented divergences** (all listed in README Phase 5):

- bsqlite has no SQLite error detail (`database: not found` vs `database: no
  such table: ...`).
- Snapshot size/layout differs (80.0 KB vs 72.0 KB).
- Last-digit float formatting can differ (`...2134e-6` vs `...2137e-6`).
- MCP HTTP empty 404/405 responses carry `Content-Type: text/plain;
  charset=utf-8` from `pkg/http` where axum omits the header; status/body/Allow
  match.
- Embedding/vector scores differ ~1e-4; pure BERT cls-head rerank scores
  differ from Rust's llama.cpp yes/no softmax while audit ordering matched.
- `multi-get` glob order follows directory walk order (Blood sorted vs Rust
  readdir); CSV list order matches.
- No embed progress bar; `qmd pull` HTTP error text differs; global git
  excludes (`core.excludesfile`) not read (local ignore sources are).
- A DB created by Rust's SQLite is not readable by bsqlite ("unsupported
  SQLite feature"); each binary uses its own index. (Differential probes use
  separate XDG dirs per binary.)

## PR

No PR — pushed directly to `bangedorrunt/bloodyqmd` `main` with explicit
refspec `git push origin HEAD:refs/heads/main`; code/docs commit `7564316`
(this report is a follow-up commit on main).

## Needs

None. Phase 5 is complete; remaining divergences are documented as
non-blocking platform/library differences.

## Cost

$0.00 (no-charge route), single thread, no subagents.

## Lesson

Differential tests must isolate cwd and per-binary XDG state: indexing the
repository from cwd made output drift with repo edits, and a shared index
written by Rust's SQLite cannot be reopened by bsqlite, so each side needs its
own config/cache. `pkg/http` always writes a content-type (defaulting empty to
`text/plain; charset=utf-8`), so exact axum header parity for empty 404/405
needs a lower-level server or a documented header-only divergence. In Blood,
keeping JSON parser child spans contiguous requires appending object/array
children after nested values finish parsing, and returning mutated structs
from helper functions should construct owned locals rather than relying on
mutating a read parameter.
