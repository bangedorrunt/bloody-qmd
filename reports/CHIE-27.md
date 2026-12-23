# CHIE-27 — replace hand-written gitignore/walk with pkg/walk and CSV with pkg/csv

## Outcome

Replaced both hand-written pieces in bloodyqmd with built-in Blood v0.0.19
packages while keeping Rust qmd v1.3.0 scan and CSV behavior:

- **`pkg/walk`** replaced `src/gitignore.blood` (255 lines) and the
  hand-written ignore/walk logic in `src/store.blood` (`load_ignore_sources`,
  `ignores_path`, `find_git_root`, `read_ignore_text`, and the
  `std.fs_ops.walk_dir` loop in `Store.scan_directory`). `Store.scan_directory`
  now drives `walk.Options.new([root])` with `hidden: true`,
  `gitignore: walk.GitIgnorePolicy.RepoOnly`, `enter_git: false`,
  `sorted: true`, and `global_ignore: walk.resolve_global_ignore_env()`,
  then keeps `EXCLUDE_DIRS` filtering, glob matching, rel-path normalization,
  mtime recording, and ingest behavior unchanged. File symlinks are followed
  for the file check and mtime (matching Rust's `path.is_file()` /
  `fs::metadata`); directory symlinks and broken symlinks are skipped.
  `Store.scan_directory` and `Store.count_disk_files` now need `std.sys.Env`
  for global git ignore resolution. `src/gitignore.blood` and
  `src/gitignore_tests.blood` were removed.
- **`pkg/csv`** replaced the hand-written `escape_csv` and `format_csv` in
  `src/formatter.blood`. Both now write through `csv.Options.rfc4180()` and
  `csv.write_field`; `format_fixed` score formatting is unchanged. A one-line
  guard preserves Rust's `escape_csv` predicate for a field whose only special
  byte is a bare `\r` (Rust does not quote it; `pkg/csv` does).
- **Dependencies** (`package.blood`, `package.lock`): added
  `Dep { name: "walk", source: .Blood, caps: [.Env, .Fs], allow_ffi: true }`
  (the package's own Darwin `getattrlistbulk` symbol) and
  `Dep { name: "csv", source: .Blood }`; `blood pkg add` updated the lock.
- **Tests**:
  - `src/store_tests.blood`: MemFs scan integration for `.gitignore`,
    `.ignore`, nested ignores, negation, directory rules,
    `.git/info/exclude`, global git ignore via `$XDG_CONFIG_HOME/git/ignore`
    and `~/.gitconfig` `core.excludesFile`, hidden files, `EXCLUDE_DIRS`;
    real-FS symlink test (file symlink included, directory symlink not
    followed, broken symlink skipped).
  - `src/ingest_tests.blood`: collection ingest skips non-UTF8 and ignored
    files.
  - `src/formatter_tests.blood`: CSV quoting for commas, quotes, newlines,
    empty fields and bare CR; property test now includes `\r` and checks
    exact Rust bytes.
  - `src/cli/differential_tests.blood`: new `QMD_DIFF=1` test
    `cli differential: scan ignore rules match Rust qmd` covering repo scan
    with `.git/info/exclude`, `.gitignore`, `.ignore`, nested ignores,
    negation, directory rules, hidden files, symlinks, `EXCLUDE_DIRS`;
    non-repo global-ignore non-application; `~/.gitconfig`
    `core.excludesFile`; `$HOME/.config/git/ignore` when
    `XDG_CONFIG_HOME` is unset; ancestor `.gitignore`/`.git/info/exclude`
    with a root inside a repo; and an explicit assertion of the documented
    `.rgignore` divergence.
- **Docs** (`README.md`): updated status, requirements/dependencies, module
  map, test count (457), differential coverage, store notes, and documented
  divergences; added a CHIE-27 section.

Code/docs commit: `d986ba7` (`d986ba7fa501a6d64015b4b77cddfbdcd97aa9a1`).

**Gates**

- `blood check` — ok.
- `blood test` — 457 picked, 457 passed (275 executed, 182 cached), 0 failed,
  0 refused.
- `blood lint src cli/src` — exit 0 (advice only, 384 advice lines, no
  warnings/errors).
- `blood build` — ok; `./qmd --version` -> `qmd 1.3.0`.
- `QMD_DIFF=1 blood test src/cli/differential_tests.blood --timeout=300` —
  4/4 passed (105 CLI cases, scan ignore parity, MCP stdio, MCP HTTP).
- `QMD_PARITY_REAL=1 blood test src/cli/real_model_tests.blood --timeout=300`
  — 2/2 passed (~100s debug), including Blood vs Rust parity on cached GGUF
  models.

**Divergences**

- `pkg/walk` always reads `.rgignore` in addition to `.gitignore`/`.ignore`;
  Rust's `ignore` crate does not. `IgnoreOptions` has no switch that disables
  only `.rgignore` (`no_ignore_dot` disables both `.ignore` and `.rgignore`),
  so a `.rgignore` file excludes matching files in Blood but not in Rust.
  Documented in README and asserted in the differential test.
- Global git ignore resolution uses `walk.resolve_global_ignore_env()`
  (`~/.gitconfig` `core.excludesFile`, `$XDG_CONFIG_HOME/git/ignore`,
  `$HOME/.config/git/ignore`); it does not read `$XDG_CONFIG_HOME/git/config`,
  `GIT_CONFIG_GLOBAL`, `GIT_CONFIG_SYSTEM`, or `/etc/gitconfig` the way
  ignore 0.4.33 does. Documented in README.
- Sorted walk order remains (Blood sorts entries; Rust's `ignore` walker uses
  OS readdir order), already documented.
- CSV output is byte-identical to Rust for the tested edge cases; the CR
  guard is documented in README.

## PR

No PR — pushed directly to `bangedorrunt/bloodyqmd` `main` with explicit
refspec `git push origin HEAD:refs/heads/main`; code/docs commit `d986ba7`
(this report is a follow-up commit on main).

## Needs

None. Both replacements are complete and all gates are green; the remaining
`.rgignore` and global-git-config resolution differences are documented
package limitations.

## Cost

$0.00 (no-charge route), single thread, no subagents.

## Lesson

`pkg/walk`'s `Walk` always loads `.rgignore` and its `IgnoreOptions` cannot
disable that source alone, so a `.rgignore` file is a real behavior
divergence from Rust's `ignore` crate; `walk.resolve_global_ignore_env()` is
also narrower than ignore 0.4.33's git config lookup. `std.sys.Fs.stat`
returns `Symlink` for a symlink entry, so matching Rust's `path.is_file()` and
`fs::metadata` requires resolving the symlink before the file-kind check and
mtime. `pkg/csv`'s RFC 4180 writer quotes a bare `\r` while Rust qmd's
`escape_csv` does not, so a one-line predicate guard is needed to keep CSV
bytes identical.
