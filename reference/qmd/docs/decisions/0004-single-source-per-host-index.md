# MULTI-HOST INDEX: SINGLE BUILDER + SHARED SNAPSHOT (NEVER SYNC THE LIVE WAL DB)

Status: Accepted
Date: 2026-07-12
Deciders: [Human], pi Agent

## Context

qmd is run on two hosts (mikasa = macOS, eren = Linux ARM) that share the same
markdown sources over Syncthing. On 2026-07-12 a reindex on one host collapsed a
live index from **3 331 active documents to 21**, destroying ~3 000 indexed docs.

### Root cause — a two-stage kill, not a deactivation cliff

The mass-deletion was **not** caused by the deactivation loop alone. It was the
interaction of three things in `store.rs` / `ingest.rs`:

1. `ingest_collection` deactivates every active doc absent from a fresh scan. A
   scan that returns an empty or unexpectedly-shrunk file set (e.g. a stale
   mount, a renamed root, a glob mismatch) deactivates the whole collection.
2. `do_reindex` unconditionally ran `cleanup_orphaned_content` at the end of
   every `qmd index` / `qmd update`. That query was:
   ```sql
   DELETE FROM content WHERE hash NOT IN
     (SELECT DISTINCT hash FROM documents WHERE active = 1)
   ```
   The `WHERE active = 1` filter treats content referenced **only by inactive
   docs** as orphaned and deletes it.
3. `documents.hash` had `FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE
   CASCADE`. Deleting the content row **cascade-hard-deleted** the inactive
   document rows referencing it.

Net effect: any document inactive at reindex time lost its content and was then
cascade-deleted. 3 331 → 21. A deactivation guard alone does **not** prevent
this — even a legitimate `--prune` deactivation would have cascade-killed the
same docs.

(Recovery was performed separately from backups; ~3 033 docs restored, ~63
re-embeddings pending. Source-only changes here — `~/.cache` / `~/.config` were
not touched by this work.)

## Decision

Four layers of defense, plus a per-host sync discipline.

### 1. Content lifecycle is owned by documents, not active-state

`cleanup_orphaned_content` / `cleanup_orphaned_vectors` drop the `active = 1`
filter. Content/vectors are reclaimed only when referenced by **zero** document
rows (active *or* inactive):

```sql
DELETE FROM content WHERE hash NOT IN (SELECT DISTINCT hash FROM documents)
```

### 2. The content FK is `ON DELETE RESTRICT`, not `CASCADE`

`documents(hash) → content(hash)` is now `ON DELETE RESTRICT`. Documents are the
authoritative side; content referenced by any document can never be deleted.
This is defense-in-depth: even if a future code path tries to delete
still-referenced content, the DB rejects it instead of silently cascade-killing
documents. Existing databases retain `CASCADE` in their table definition
(SQLite cannot alter an FK in place), but layer 1 makes the cascade dormant —
content is only ever deleted when zero documents reference it, so the cascade
never fires. New indexes get `RESTRICT`.

### 3. Deactivation guard + 30-day auto-purge window

- `ingest_collection` gained a `prune: bool` parameter. By default it **refuses
  to mass-deactivate**: if a scan returns zero files while the collection still
  has active docs, or if the would-be-deactivated count exceeds a 25 % cliff
  (`> max(1, pre_active / 4)`), deactivation is skipped with a stderr warning.
  `--prune` bypasses the guard.
- Documents gained a `deactivated_at TEXT` column (idempotent migration).
  `deactivate_document` stamps it; reactivation (`insert_document` upsert)
  clears it to `NULL`.
- `qmd index` / `qmd update` run a **time-based purge** after the ingest loop:
  - default — hard-delete inactive docs older than **30 days**
    (`deactivated_at < now − 30d`), then reclaim now-orphaned content/vectors;
  - `--prune` — purge **all** inactive docs immediately, then reclaim.

The 30-day window is the recovery buffer for false-positive deactivations from
the cliff (a file briefly missing, a renamed root). Auto-purge eliminates
permanent tombstone accumulation. This is structurally safe because of layers 1
and 2: no cascade, and orphan filters consider all docs.

### 4. `do_reindex` backs up the DB before mutating it

`Store::backup_database` copies `{db}.sqlite` to `{db}.sqlite.bak-{UTC ts}`
before the reindex loop (best-effort; a failure warns and continues).

### 5. Multi-host topology: single builder + shared snapshot

The fleet runs qmd on two hosts (mikasa = macOS, eren = Linux ARM). The
**invariant** is: the **live WAL database is never synced** — concurrent
cross-host writes to a WAL database corrupt it, and that corruption is what
made naive index-sharing "work" right up until it destroyed data. The topology
below respects the invariant while still giving every host a current index.

- **One builder, the rest consumers.** Exactly one host (mikasa, the faster
  machine) runs `chie compile` + `qmd index` — the sole compiler *and* the sole
  indexer. LLM extraction is nondeterministic and model-dependent, so two hosts
  compiling the same source produce **different markdown** (split-brain wiki
  fighting over 2-way sync); a single compiler is a **correctness**
  requirement, not just an efficiency one.
- **Consumers read a checkpointed snapshot, never the live DB.** After each
  successful `qmd index`, the builder exports a **checkpointed snapshot** (WAL
  collapsed via `VACUUM INTO` / `.backup`) to a stable file
  (`index.shared.sqlite`), synced **one-way** (Syncthing sendonly →
  receiveonly). Consumers **atomically swap** it into place and run
  `PRAGMA integrity_check` before adopting it; a torn transfer is discarded and
  the previous snapshot is kept. A Unix `mv`-swap is safe for in-flight readers
  (they hold the old inode).
- **Consumers never compile or index.** A consumer's chie daemon runs **no**
  `auto_compile` / `qmd_update`; it only serves search against the swapped-in
  snapshot. Enforced by a daemon role flag (`CHIEBUKURO_ROLE=builder|consumer`)
  — follow-up work in the chiebukuro repo.
- **sqlite-vec blobs are cross-platform.** Both hosts build qmd from the synced
  repo → identical sqlite-vec version → a consumer reads the builder's vectors
  unchanged. A consumer does **not** need the embedding model.
- Collection config uses **tilde-relative paths** (`~/notes`) so
  `~/.config/qmd/<index>.yml` is shareable across hosts with different
  usernames; `resolved_path()` re-expands `~` at read time. The config folder is
  itself synced **one-way** (builder → consumer) for a single config writer.
- The optional `model: { name, sha256 }` pin (checked by `qmd doctor`) is
  **moot for consumers** (they reuse the builder's vectors) but still useful for
  the builder to assert it indexes with the intended model.

> **Per-host build is the alternative, not the default.** Building the index on
> every host is valid (full isolation, no snapshot plumbing) but every host
> re-runs `qmd embed` redundantly and every host that compiles diverges the
> wiki. Offered for single-host or air-gapped deployments. This fleet adopted
> single-builder + shared snapshot on 2026-07-12.

`qmd doctor` surfaces all of this: missing collection paths, absolute/out-of-
`$HOME` path warnings, disk-vs-DB drift (`[needs reindex]`), missing model file,
model-pin verification, DB reachability, and vector population. It exits nonzero
on any missing path or zero-docs-with-files.

## Options considered

1. **Tombstone rows (never delete inactive docs).** Rejected: unbounded cruft
   and stale content/vectors accumulate forever.
2. **Keep `CASCADE`, just fix the cleanup query.** Rejected: leaves the
   data-destroying primitive in place; one future bug reintroduces the incident.
   `RESTRICT` makes the invariant DB-enforced.
3. **Sync the *live* SQLite index across hosts.** Rejected: WAL + concurrent
   cross-host writes corrupt the DB — the anti-pattern that made sharing seem
   to "work" right up until it destroyed data. (Sharing a *checkpointed
   snapshot* from a single writer is a different pattern and is **accepted** —
   see §5.)
4. **Gate all cleanup behind `--prune` only.** Rejected: legitimate space
   reclamation (updated docs' old hashes) should not require a manual flag. The
   purge-then-cleanup ordering makes routine cleanup non-destructive.

## Consequences

- A routine `qmd index` is **non-destructive** for docs inactive < 30 days.
- Inactive docs retain their content and embeddings through the window, so
  re-adding a file within 30 days restores full searchability with no re-embed.
- `--prune` is the explicit "clean slate" (force-deactivate + purge all
  inactive + reclaim). `qmd cleanup` remains the explicit full reclaim + vacuum.
- Content/vectors are only ever deleted when zero documents reference them,
  enforced by `RESTRICT` and the all-docs orphan filter.
- Cross-host vector parity depends on the optional model pin; without it,
  `doctor` warns (results may drift) but does not fail.

## Governance

New/changed source files implementing this ADR carry
`// governed-by: docs/decisions/0004-single-source-per-host-index.md`:
`store.rs` (cleanup filters, `RESTRICT` FK, `deactivated_at`, purge, backup),
`ingest.rs` (deactivation guard, `--prune`), `config.rs` (`ModelPin`,
`sha256_file`), `collections.rs` (config `model` field), `doctor.rs`
(diagnostics), and `qmd-cli/src/main.rs` (`--prune`, `cmd_status` drift,
`cmd_doctor`, lifecycle wiring in `do_reindex`).

> **Numbering note:** this ADR is numbered `0004` because `0002` and `0003`
> were already taken (paperclip integration, GGUF model caching). The original
> brief referred to it as `0002`; the next-free number is used instead.
