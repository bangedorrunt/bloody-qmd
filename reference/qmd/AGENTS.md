# QMD — Developer & Agent Guide

This document describes the project architecture, build instructions, and known
issues for contributors and AI coding agents working on this repository.

---

## Project Overview

`qmd` is a local knowledge-base search engine written in Rust. It provides:

- **BM25 full-text search** via SQLite FTS5
- **Vector semantic search** via sqlite-vec (statically linked)
- **Hybrid search** with RRF (Reciprocal Rank Fusion) score merging, position-aware reranker blending
- **LLM query expansion** (local GGUF model or remote OpenAI-compatible API)
- **Cross-encoder reranking** for result refinement
- **MCP server** for AI agent integration (stdio + HTTP, JSON-RPC 2.0)
- **Context management** — per-path and global context annotations
- **Smart chunking** — scored break points with code fence protection
- **Multiple output formats** — JSON, CSV, XML, Markdown, file list, CLI with OSC 8 hyperlinks

Single binary (~10 MB), no runtime `.so` dependencies beyond glibc 2.17+.

---

## Repository Structure

```
├── Cargo.toml              # Workspace root
├── qmd/                    # Core library
│   └── src/
│       ├── lib.rs          # Public API
│       ├── store.rs        # DB layer — FTS5, vec0, structured_search, LLM cache
│       ├── search.rs       # Query validation, RRF, snippet extraction, normalization
│       ├── embed.rs        # Embedding engine (llama.cpp GGUF)
│       ├── generate.rs     # Generation engine for query expansion
│       ├── rerank.rs       # Cross-encoder reranker
│       ├── chunk.rs        # Smart chunking (scored break points, code fence protection)
│       ├── chunker.rs      # Legacy chunker (SmartChunker, simpler implementation)
│       ├── collections.rs  # Collection + context management
│       ├── config.rs       # Configuration and env var handling
│       ├── document.rs     # Core Document / SearchResult types
│       ├── formatter.rs    # Output formatting (JSON, CSV, XML, MD, CLI, hyperlinks)
│       ├── ingest.rs       # File ingestion pipeline
│       ├── model.rs        # Model definitions (embed, rerank, generation)
│       ├── path.rs         # Virtual path utilities (qmd:// URIs)
│       ├── error.rs        # Error types
│       └── models/         # LLM driver abstractions
│           ├── mod.rs
│           ├── engine.rs   # RemoteDriver, InferenceEngine (OpenAI-compatible API)
│           └── manager.rs  # Model file management
├── qmd-cli/                # CLI binary + MCP server
│   └── src/
│       ├── main.rs         # 20 commands: search, vsearch, query, embed, mcp, …
│       └── mcp.rs          # MCP JSON-RPC types and tool definitions
├── tests/
│   └── integration_test.sh # Shell-based integration tests (29 tests)
├── docs/
│   └── decisions/          # Architecture Decision Records
└── scripts/
    └── build.sh            # Build helper
```

---

## Build

### Requirements

| Component | Version | Notes |
|-----------|---------|-------|
| Rust      | nightly | Required for latest features |
| glibc     | 2.17+   | Runtime only (CentOS 7+, Ubuntu 13.04+) |

Uses `rust-toolchain.toml` — run `rustup update` to sync.

### Standard Build

```bash
export AWS_LC_SYS_NO_PREFIX=1
export CFLAGS="-fno-builtin-memcmp"
cargo build --release
# binary: target/release/qmd
```

`AWS_LC_SYS_NO_PREFIX=1` prevents aws-lc-sys from trying to use a system
prefix; `CFLAGS=-fno-builtin-memcmp` works around a GCC optimisation that
conflicts with sqlite-vec's C code.

### macOS + Nix devShell

If you use a Nix devShell (via `use flake` / `direnv`), the build can fail
with `cstdlib not found` or `math.h` macro conflicts (`isfinite`, `signbit`).
This happens when `CPATH` points to the system SDK or when `CC`/`CXX` resolve
to raw `clang` binaries instead of the Nix compiler wrappers.

Required devShell configuration:
- `CC="cc"` and `CXX="c++"` (Nix wrappers, not raw `clang`/`clang++`)
- `CPATH` must **not** include system SDK paths like
  `/Library/Developer/CommandLineTools/SDKs/.../usr/include`
- `LIBCLANG_PATH` should point to the Nix `libclang` library directory

In `flake.nix` / `devshells.nix`, set these in `shellHook` (not `env.CC`/
`env.CCXX`, because `pkgs.mkShell` overrides them):

```nix
shellHook = ''
  export CC="cc"
  export CXX="c++"
  unset CPATH
'';
```

After changing the flake, run `direnv reload` and `cargo clean` before
rebuilding. `cc-rs` caches the compiler path aggressively.

### Cross-compile for GLIBC 2.17 (optional)

```bash
cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.17
```

### Validation (always run after changes)

```bash
cargo clippy --all-targets   # 0 errors expected
cargo fmt --check            # clean
cargo build --release        # 0 errors
bash tests/integration_test.sh  # 29/29 pass
```

---

## Quick Start

```bash
# Add a collection of markdown files
qmd collection add ~/notes --name notes --mask "**/*.md"

# Generate embeddings (run once, then incrementally)
qmd embed

# BM25 keyword search
qmd search "Rust async"

# Vector semantic search
qmd vsearch "concurrency patterns"

# Hybrid search with LLM query expansion
qmd query "how does the scheduler work"

# Start MCP server (stdio mode, for AI agent integration)
qmd mcp

# Start MCP server (HTTP mode with health endpoint)
qmd mcp --http --port 8181

# Manage context annotations
qmd context add qmd://notes/ "Project notes and documentation"
qmd context list
qmd context check
```

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `search` | Full-text BM25 search |
| `vsearch` | Semantic vector search |
| `query` | Hybrid BM25 + vector + LLM expansion + reranking |
| `embed` | Generate embeddings for un-embedded documents |
| `get` | Retrieve document by path, docid, or `collection/path` |
| `multi-get` | Retrieve multiple documents by glob or CSV list |
| `ls` | List files in a collection |
| `collection add/list/remove/rename` | Manage collections |
| `context add/list/remove/check` | Manage per-path context annotations |
| `status` | Index health and statistics (with Disk column + drift flags) |
| `doctor` | Validate paths, model pin, DB, vectors; nonzero exit on failures |
| `index` | Incrementally re-index (non-destructive; `--prune` to force) |
| `update` | Re-index all collections (`--pull` git, `--prune` to force) |
| `cleanup` | Delete inactive docs + reclaim orphaned content + vacuum |
| `mcp` | Start MCP server (stdio) |
| `mcp --http` | Start MCP server (HTTP with `/health`) |
| `serve` | Alias for `mcp` |
| `pull` | Download AI models |
| `models setup/list/clean/pull` | Manage local model files |

### Common flags

| Flag | Applies to |
|------|------------|
| `--json`, `--csv`, `--xml`, `--md`, `--files` | search, vsearch, query, multi-get |
| `--full` | search, vsearch, query, get |
| `--line-numbers` | search, vsearch, query, get |
| `--all` | search, vsearch, query |
| `--explain` | search, vsearch, query |
| `--min-score` | search, vsearch, query |
| `-n` | search, vsearch, query |
| `-c` (collection filter) | search, vsearch, query |
| `--index` (all commands) | Named index (maps to `~/.cache/qmd/<name>.sqlite`) |

### Environment variables

| Variable | Purpose |
|----------|---------|
| `QMD_LLM_URL` | Base URL for remote LLM API |
| `QMD_EMBED_MODEL` | Override embedding model filename |
| `QMD_EDITOR_URI` | Template for clickable editor links (`{path}`, `{line}`, `{column}`) |
| `NO_COLOR` | Disable ANSI color output |
| `LLM_API_KEY` | API key for remote LLM (also via `QMD_*_API_KEY`) |

---

## Architecture Notes

### sqlite-vec Static Linking

`vec0` is registered as a SQLite auto-extension before any `Connection::open`
call. See `qmd/src/store.rs` — `Store::new` / `Store::open`.

```rust
unsafe {
    let vec_init: RawAutoExtension =
        std::mem::transmute(sqlite_vec::sqlite3_vec_init as *const ());
    register_auto_extension(vec_init)?;
}
```

### Search Pipeline (`structured_search`)

1. Initial FTS5 probe (`search_fts`)
2. Strong signal gate — skip LLM expansion if top FTS score >= 0.85 with sufficient gap
3. Query expansion via LLM (optional; falls back to `expand_simple` if no model, cached in `llm_cache`)
4. Sub-queries: `lex` (FTS, weight 0.8), `vec` (KNN, weight 1.0), `hyde` (weight 1.0)
5. RRF score fusion with positional rank bonuses (+0.08 for ranks 0-2, +0.04 for 3-9, +0.01 for 10-19)
6. Optional cross-encoder reranking with position-aware blend (75/25 ranks 0-2, 60/40 ranks 3-9, 40/60 ranks 10+)
7. Context attachment via `find_context()` on all results

### Score Normalization

- BM25: monotonic `x / (1 + x)` mapping into `(0, 1)`
- Vector: min-max scaling to `[0, 1]`
- RRF: `k=60` with per-list weights and positional bonuses
- Reranker blend: `blend * rerank_score + (1 - blend) * rrf_score` with position-aware weights

### Smart Chunking

`chunk.rs` implements the primary algorithm:
- 15 weighted break point patterns (H1=100, code fences=75, paragraphs=60, sentences=30, etc.)
- Quadratic distance decay: `score × (1 - (distance/window)²)`
- Code fence protection: break points inside ` ``` ` / `~~~ ` blocks are rejected
- Two-pass: character-based first, then token-count verification with re-split
- Tokenizer trait decouples from any specific model (llama.cpp tokenizer via `EmbeddingEngine`)

### Query Validation & Fallback

`validate_lex_query` / `validate_vec_query` in `qmd/src/search.rs` guard
against empty, punctuation-only, or too-short ASCII queries.

`vsearch` fallback chain:
- Short/invalid query → `cmd_search` (keyword/hybrid)
- When falling back, `min_score` is **not** forwarded (different score scale)

`search` fallback chain:
- FTS returns nothing → `structured_search` (semantic fallback)
- Punctuation-only query → skip FTS, go directly to `structured_search`

### MCP Server

**Stdio mode** (`qmd mcp`): JSON-RPC 2.0 over stdin/stdout.
- Tools: `qmd_search`, `qmd_get_file`, `qmd_collections`, `qmd_status`

**HTTP mode** (`qmd mcp --http --port 8181`): Axum-based HTTP server.
- `POST /` — JSON-RPC 2.0 MCP endpoint
- `GET /health` — health check (`{"status":"ok","service":"qmd-mcp","version":"..."}`)
- Tools: `qmd_search`, `qmd_vsearch`, `qmd_get_file`, `qmd_multi_get`, `qmd_collections`, `qmd_status`, `qmd_query`

### LLM Cache

`llm_cache` table in SQLite. Caches raw LLM expansion output with 24h TTL.
Evicted on cache get (stale entries deleted) and on DB vacuum.
Only caches remote API responses (local GGUF models bypass cache).

### Multi-Index Support

`--index` global flag maps to `~/.cache/qmd/<name>.sqlite`.
Default index is `"index"`. Each named index is a fully independent database.

### Multiplatform sync (mikasa ↔ eren)

**Topology: single builder + shared snapshot (ADR-0004 §5).** One host (mikasa)
is the sole compiler + indexer; consumer hosts (eren) never compile or index.
The **live WAL database is never synced** — that corrupts it. Instead, after
each `qmd index` the builder exports a **checkpointed snapshot**
(`index.shared.sqlite`), synced **one-way** (sendonly → receiveonly); consumers
atomically swap it in after `PRAGMA integrity_check`. sqlite-vec blobs are
cross-platform, so consumers read the builder's vectors unchanged and need no
embedding model. Collection config uses **tilde-relative paths** (`~/notes`)
synced one-way (builder → consumer) for a single config writer;
`resolved_path()` re-expands `~` at read time. The optional
`model: { name, sha256 }` pin (verified by `qmd doctor`) matters for the
builder; consumers reuse its vectors.

**Hardening (ADR-0004):** the 2026-07 incident wiped ~3 000 docs via a
`cleanup_orphaned_content` + `ON DELETE CASCADE` interaction (root cause was the
cleanup+cascade, not just the deactivation cliff). Fixed by (1) orphan filters
that consider all docs regardless of active-state, (2) `ON DELETE RESTRICT` FK,
(3) a deactivation cliff guard + 30-day auto-purge window with `--prune` to
force, (4) best-effort backup before reindex. See
`docs/decisions/0004-single-source-per-host-index.md`. Run `qmd doctor` to check
path existence, path form, disk-vs-DB drift, model file, model pin, and vectors.

---

## ADR-0001 Status

See `docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md`.

**~98% complete.** The only remaining unimplemented feature is AST-aware chunking (tree-sitter) for code files.

All 21 `.rs` files have `// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md`
linkage comments. Validate with:

```bash
bash docs/decisions/_scripts/verify-adr-links.sh
```

---

## Testing

```bash
# Run shell integration tests (29 tests, covers full CLI workflow)
bash tests/integration_test.sh

# Quick smoke test after build
qmd search "test" --json -n 1
qmd vsearch "test" --json -n 1
```

---

## Releases

Commits follow [Conventional Commits](https://www.conventionalcommits.org/);
changelog is generated by [git-cliff](https://git-cliff.org) (`cliff.toml`).

```bash
# Bump version (Cargo.toml workspace root), generate changelog, commit + tag
scripts/release.sh [patch|minor|major]

# Preview the changelog without changing anything
scripts/release.sh --dry-run patch

# Release + push + GitHub release (requires gh)
scripts/release.sh --publish minor
```

`v<version>` tags are the git-cliff baseline; the hand-written pre-1.1.0
changelog history is preserved below generated sections (`--prepend` mode).
Version is read from the workspace root `Cargo.toml` only; `qmd/` and
`qmd-cli/` inherit via `version.workspace = true`. Private repo — no
`[github]` remote section in `cliff.toml` (unauthenticated API calls 404).

---

## Known Issues / Gotchas

| Issue | Cause | Status |
|-------|-------|--------|
| Large files fail to embed | llama.cpp context overflow (21 GB alloc) | Files >45k tokens skipped with warning |
| `BackendAlreadyInitialized` in logs | llama.cpp backend init called twice | Cosmetic warning only; search still works |
| `qmd embed` skips some files | Decode error on binary/minified files | Expected; those files only get FTS index |
| `SmartChunker` is legacy | `chunker.rs` superseded by `chunk.rs` | Both exported; consolidation pending |

<!-- br-agent-instructions-v1 -->

---

## Beads Workflow Integration

This project uses [beads_rust](https://github.com/Dicklesworthstone/beads_rust) (`br`/`bd`) for issue tracking. Issues are stored in `.beads/` and tracked in git.

### Essential Commands

```bash
# View ready issues (open, unblocked, not deferred)
br ready              # or: bd ready

# List and search
br list --status=open # All open issues
br show <id>          # Full issue details with dependencies
br search "keyword"   # Full-text search

# Create and update
br create --title="..." --description="..." --type=task --priority=2
br update <id> --status=in_progress
br close <id> --reason="Completed"
br close <id1> <id2>  # Close multiple issues at once

# Sync with git
br sync --flush-only  # Export DB to JSONL
br sync --status      # Check sync status
```

### Workflow Pattern

1. **Start**: Run `br ready` to find actionable work
2. **Claim**: Use `br update <id> --status=in_progress`
3. **Work**: Implement the task
4. **Complete**: Use `br close <id>`
5. **Sync**: Always run `br sync --flush-only` at session end

### Key Concepts

- **Dependencies**: Issues can block other issues. `br ready` shows only open, unblocked work.
- **Priority**: P0=critical, P1=high, P2=medium, P3=low, P4=backlog (use numbers 0-4, not words)
- **Types**: task, bug, feature, epic, chore, docs, question
- **Blocking**: `br dep add <issue> <depends-on>` to add dependencies

### Session Protocol

**Before ending any session, run this checklist:**

```bash
git status              # Check what changed
git add <files>         # Stage code changes
br sync --flush-only    # Export beads changes to JSONL
git commit -m "..."     # Commit everything
git push                # Push to remote
```

### Best Practices

- Check `br ready` at session start to find available work
- Update status as you work (in_progress → closed)
- Create new issues with `br create` when you discover tasks
- Use descriptive titles and set appropriate priority/type
- Always sync before ending session

<!-- end-br-agent-instructions -->
