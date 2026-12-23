// governed-by: docs/decisions/0002-integrate-paperclip-arxiv-concepts.md

//! File scanning and ingestion pipeline.
//!
//! Provides `.gitignore`-aware directory traversal via the `ignore` crate,
//! incremental update (mtime + hash comparison), and bulk insertion into
//! the [`Store`].

use std::path::{Path, PathBuf};
use std::time::SystemTime;

use ignore::WalkBuilder;

use crate::config;
use crate::error::Result;
use crate::store::Store;

/// A file found during a scan, ready for indexing.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ScannedFile {
    /// Absolute path on disk.
    pub abs_path: PathBuf,
    /// Relative path within the collection root.
    pub rel_path: String,
    /// File modification time (Unix seconds).
    pub mtime: f64,
}

/// Scan a directory for files matching `glob_pattern`, respecting `.gitignore`.
///
/// Uses the [`ignore`] crate which automatically honours `.gitignore`,
/// `.ignore`, `.git/info/exclude`, and global excludes.
///
/// # Errors
///
/// Returns an error if the root path cannot be read.
pub fn scan_directory(root: &Path, glob_pattern: &str) -> Result<Vec<ScannedFile>> {
    let matcher = build_glob_matcher(glob_pattern);

    let mut files = Vec::new();
    let walker = WalkBuilder::new(root)
        .hidden(false) // include dot-files but still respect .gitignore
        .git_ignore(true)
        .git_global(true)
        .git_exclude(true)
        .ignore(true)
        .follow_links(false)
        .build();

    for dir_entry in walker {
        let Ok(entry) = dir_entry else { continue };

        let path = entry.path();
        if !path.is_file() {
            continue;
        }

        // Apply glob pattern filter.
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");

        // Skip files beneath an excluded directory (node_modules, .git,
        // target, …). The `ignore` crate honours `.gitignore` but not qmd's
        // own `EXCLUDE_DIRS` constant, so we filter path components here.
        if rel.components().any(|comp| {
            comp.as_os_str()
                .to_str()
                .is_some_and(|s| config::EXCLUDE_DIRS.contains(&s))
        }) {
            continue;
        }

        if !matches_glob(&matcher, &rel_str, glob_pattern) {
            continue;
        }

        let mtime = file_mtime(path);
        files.push(ScannedFile {
            abs_path: path.to_path_buf(),
            rel_path: rel_str,
            mtime,
        });
    }

    Ok(files)
}

/// Ingest a collection into the store with incremental updates.
///
/// - Scans for files matching `glob_pattern` (`.gitignore`-aware).
/// - Skips files whose content hash is unchanged (unless `force`).
/// - Deactivates files that have been removed from disk.
/// - Returns `(added, updated, removed)` counts.
///
/// # Deactivation guard
///
/// To prevent accidental mass-wipes (the 2026-07 incident wiped ~3 000 docs
/// when a scan returned an empty or unexpectedly-shrunk file set), deactivation
/// is **skipped** unless `prune` is set when either:
/// - the scan returns zero files while the collection still has active docs, or
/// - the number of docs that would be deactivated exceeds a 25 % cliff
///   (`> max(1, pre_active / 4)`).
///
/// Pass `prune = true` to force the legacy unconditional deactivation.
///
/// # Force
///
/// `force = true` re-inserts content even when the hash is unchanged,
/// regenerating derived fields (e.g. the gist). Required after ingest
/// logic changes, because incremental scans otherwise skip every doc.
///
/// # Errors
///
/// Returns an error if the database operations fail.
pub fn ingest_collection(
    store: &Store,
    collection: &str,
    root: &Path,
    glob_pattern: &str,
    prune: bool,
    force: bool,
) -> Result<(usize, usize, usize)> {
    let now = humantime::format_rfc3339_seconds(SystemTime::now()).to_string();
    let scanned = scan_directory(root, glob_pattern)?;

    // Active docs BEFORE the scan loop — the baseline for the deactivation
    // guard. Fetched once and reused for the deactivation pass below.
    let active_paths = store.get_active_document_paths(collection)?;
    let pre_active = active_paths.len();

    let mut added = 0usize;
    let mut updated = 0usize;

    for file in &scanned {
        let Ok(content) = std::fs::read_to_string(&file.abs_path) else {
            continue;
        };

        let hash = Store::hash_content(&content);
        let title = Store::extract_title(&content, &file.rel_path);
        let gist = generate_gist(&content);

        match store.find_active_document(collection, &file.rel_path)? {
            Some(existing) if existing.hash == hash && !force => {
                // Content unchanged — skip.
            }
            Some(existing) => {
                // Content changed — update.
                store.insert_content(&hash, &content, Some(&gist), &now)?;
                store.update_document(existing.id, &title, &hash, &now)?;
                updated += 1;
            }
            None => {
                // New file — insert.
                store.insert_content(&hash, &content, Some(&gist), &now)?;
                store.insert_document(collection, &file.rel_path, &title, &hash, &now, &now)?;
                added += 1;
            }
        }
    }

    // Determine which previously-active docs are no longer present on disk.
    let scanned_set: std::collections::HashSet<&str> =
        scanned.iter().map(|f| f.rel_path.as_str()).collect();
    let to_deactivate: Vec<&String> = active_paths
        .iter()
        .filter(|p| !scanned_set.contains(p.as_str()))
        .collect();
    let would_remove = to_deactivate.len();

    // Guard: refuse to mass-deactivate unless explicitly forced with --prune.
    let skip = if prune {
        false
    } else if scanned.is_empty() && pre_active > 0 {
        eprintln!(
            "collection '{collection}': scan returned 0 files, skipping deactivation of {pre_active} docs (use --prune to force)"
        );
        true
    } else if would_remove > std::cmp::max(1, pre_active / 4) {
        eprintln!(
            "collection '{collection}': would remove {would_remove}/{pre_active} (>25%), skipping; use --prune to force"
        );
        true
    } else {
        false
    };

    let mut removed = 0usize;
    if !skip {
        for path in &to_deactivate {
            store.deactivate_document(collection, path)?;
            removed += 1;
        }
    }

    store.refresh_contexts()?;
    Ok((added, updated, removed))
}

/// Count files on disk for a collection root + glob, honouring
/// `EXCLUDE_DIRS` and `.gitignore`. Lightweight (metadata-only) walk used by
/// `status` drift detection and `doctor`.
///
/// # Errors
///
/// Returns an error if the directory cannot be read.
pub fn count_disk_files(root: &Path, glob_pattern: &str) -> Result<usize> {
    Ok(scan_directory(root, glob_pattern)?.len())
}

/// Whether the on-disk file count has drifted far enough from the DB active
/// count to warrant a reindex.
///
/// Drift when there are files on disk but no active docs, or when active docs
/// fall below 50 % of the disk count.
#[must_use]
pub fn drift_needs_reindex(active: usize, disk: usize) -> bool {
    if disk == 0 {
        return false;
    }
    (active == 0) || ((active as f64) < (disk as f64) * 0.5)
}

/// Generate a lightweight gist/abstract from document content.
/// Paperclip concept: hierarchical indexing.
///
/// Leading YAML frontmatter (`---` … `---`) is skipped so the gist comes
/// from the document body, not the frontmatter delimiters. A
/// `description:` frontmatter field takes precedence when present.
fn generate_gist(content: &str) -> String {
    let (body, frontmatter) = split_frontmatter(content);

    if let Some(fm) = frontmatter {
        if let Some(desc) = frontmatter_field(&fm, "description") {
            let desc = desc.trim().trim_matches('"').trim_matches('\'');
            if !desc.is_empty() {
                return truncate_gist(desc);
            }
        }
    }

    // Heuristic: first non-empty paragraph, up to 350 chars.
    for line in body.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        return truncate_gist(trimmed);
    }

    // Fallback: first 350 chars of the whole body.
    truncate_gist(body.trim())
}

/// Split a leading YAML frontmatter block from the document body.
/// Returns `(body, Some(frontmatter))` when the document starts with a
/// `---` delimiter line; `(content, None)` otherwise. An unclosed block
/// yields an empty body rather than swallowing the document.
fn split_frontmatter(content: &str) -> (String, Option<String>) {
    let mut lines = content.lines();
    let Some(first) = lines.next() else {
        return (content.to_string(), None);
    };
    if first.trim() != "---" {
        return (content.to_string(), None);
    }

    let mut frontmatter = String::new();
    let mut body = String::new();
    let mut in_frontmatter = true;
    for line in lines {
        // A frontmatter closer is a line of three OR MORE dashes; the opening
        // delimiter is exactly three, but the closing one is not required to be.
        // Requiring `---` exactly meant a `------` closer never terminated the
        // block: the entire rest of the document was swallowed into the
        // frontmatter, `body` came back empty, and `generate_gist` then had
        // neither a description nor a first paragraph to fall back on. Measured
        // on the chiebukuro corpus 2026-10-03, 61 of 8,495 pages were indexed
        // with an empty gist for exactly this reason.
        if in_frontmatter && line.trim().len() >= 3 && line.trim().chars().all(|c| c == '-') {
            in_frontmatter = false;
            continue;
        }
        if in_frontmatter {
            frontmatter.push_str(line);
            frontmatter.push('\n');
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }
    (body.trim().to_string(), Some(frontmatter))
}

/// Extract the body of a leading YAML frontmatter block without copying the document.
pub(crate) fn frontmatter_block(content: &str) -> Option<&str> {
    let mut lines = content.split_inclusive('\n');
    let first = lines.next()?;
    if first.trim() != "---" {
        return None;
    }
    let start = first.len();
    let mut offset = start;
    for line in lines {
        let trimmed = line.trim();
        if trimmed.len() >= 3 && trimmed.chars().all(|c| c == '-') {
            return Some(&content[start..offset]);
        }
        offset += line.len();
    }
    None
}

/// Extract the value of a simple `key: value` line from YAML frontmatter.
pub(crate) fn frontmatter_field<'a>(frontmatter: &'a str, key: &str) -> Option<&'a str> {
    frontmatter.lines().find_map(|line| {
        let line = line.trim();
        let rest = line.strip_prefix(key)?;
        let rest = rest.trim_start();
        rest.strip_prefix(':').map(str::trim)
    })
}

/// Truncate a gist to at most 350 chars, char-boundary safe.
fn truncate_gist(s: &str) -> String {
    const MAX_CHARS: usize = 350;
    let count = s.chars().count();
    if count <= MAX_CHARS {
        return s.to_string();
    }
    let mut out: String = s.chars().take(MAX_CHARS - 3).collect();
    out.push_str("...");
    out
}

/// Get file mtime as Unix seconds float (0.0 on error).
fn file_mtime(path: &Path) -> f64 {
    std::fs::metadata(path)
        .and_then(|m| m.modified())
        .and_then(|t| {
            t.duration_since(SystemTime::UNIX_EPOCH)
                .map_err(std::io::Error::other)
        })
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Glob pattern matcher using the `glob` crate.
enum GlobMatcher {
    /// A compiled glob pattern.
    Pattern(glob::Pattern),
    /// Matches everything.
    Any,
}

/// Build a glob matcher from a pattern string. Returns `Any` for wildcard or invalid patterns.
fn build_glob_matcher(pattern: &str) -> GlobMatcher {
    if pattern == "**/*" || pattern.is_empty() {
        return GlobMatcher::Any;
    }
    match glob::Pattern::new(pattern) {
        Ok(p) => GlobMatcher::Pattern(p),
        Err(_) => GlobMatcher::Any,
    }
}

/// Check if a relative path matches a glob matcher.
fn matches_glob(matcher: &GlobMatcher, rel_path: &str, _raw_pattern: &str) -> bool {
    match matcher {
        GlobMatcher::Any => true,
        GlobMatcher::Pattern(p) => {
            // Match against the filename alone OR the full relative path.
            p.matches(rel_path)
                || Path::new(rel_path)
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| p.matches(name))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;
    use crate::collections::ConfigManager;
    use crate::store::Store;

    /// Open an isolated store backed by a temp SQLite file (no ~/.cache /
    /// ~/.config touched). `ingest_collection` never reads the YAML config, so
    /// an unregistered collection name works fine.
    fn open_store() -> (tempfile::TempDir, Store) {
        let dir = tempdir().expect("tempdir");
        let db = dir.path().join("t.sqlite");
        let store = Store::open(&db, ConfigManager::new("test")).expect("open store");
        (dir, store)
    }

    fn write_md(dir: &Path, name: &str, body: &str) {
        fs::write(dir.join(name), body).unwrap();
    }

    #[test]
    fn empty_scan_skips_deactivation() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        write_md(root, "a.md", "# A\nbody a");
        write_md(root, "b.md", "# B\nbody b");

        let (added, _, _) = ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        assert_eq!(added, 2);

        // Re-scan an empty directory: guard must refuse to wipe the 2 docs.
        let empty = tempdir().unwrap();
        let (added, _, removed) =
            ingest_collection(&store, "c", empty.path(), "**/*.md", false, false).unwrap();
        assert_eq!(added, 0);
        assert_eq!(removed, 0, "guard must skip deactivation on empty scan");
        assert_eq!(
            store.get_active_document_paths("c").unwrap().len(),
            2,
            "docs must remain active"
        );
    }

    #[test]
    fn cliff_blocks_mass_deactivation() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        for i in 0..4 {
            write_md(root, &format!("f{i}.md"), &format!("# {i}\nbody {i}"));
        }
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        // Remove 2 of 4 → would_remove=2 > max(1, 4/4)=1 → blocked.
        fs::remove_file(root.join("f0.md")).unwrap();
        fs::remove_file(root.join("f1.md")).unwrap();
        let (_, _, removed) =
            ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        assert_eq!(removed, 0, "25% cliff must block mass deactivation");
        assert_eq!(store.get_active_document_paths("c").unwrap().len(), 4);
    }

    #[test]
    fn prune_forces_deactivation() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        for i in 0..4 {
            write_md(root, &format!("f{i}.md"), &format!("# {i}\nbody {i}"));
        }
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        // Delete every file → scan empty, but --prune forces the wipe.
        for i in 0..4 {
            fs::remove_file(root.join(format!("f{i}.md"))).unwrap();
        }
        let (_, _, removed) = ingest_collection(&store, "c", root, "**/*.md", true, false).unwrap();
        assert_eq!(removed, 4);
        assert_eq!(store.get_active_document_paths("c").unwrap().len(), 0);
    }

    #[test]
    fn normal_incremental_deactivates_removed() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        for i in 0..4 {
            write_md(root, &format!("f{i}.md"), &format!("# {i}\nbody {i}"));
        }
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        // Remove 1 of 4 → would_remove=1, not > max(1,1)=1 → proceeds.
        fs::remove_file(root.join("f0.md")).unwrap();
        let (_, _, removed) =
            ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        assert_eq!(removed, 1);
        assert_eq!(store.get_active_document_paths("c").unwrap().len(), 3);
    }

    #[test]
    fn count_disk_files_excludes_dirs() {
        let coll = tempdir().unwrap();
        let root = coll.path();
        write_md(root, "keep.md", "x");
        fs::create_dir_all(root.join("node_modules")).unwrap();
        write_md(root, "node_modules/skip.md", "y");
        fs::create_dir_all(root.join("target")).unwrap();
        write_md(root, "target/skip2.md", "z");
        let n = count_disk_files(root, "**/*.md").unwrap();
        assert_eq!(n, 1, "EXCLUDE_DIRS must be filtered out");
    }

    #[test]
    fn drift_predicate_boundaries() {
        assert!(!drift_needs_reindex(0, 0), "no files → no drift");
        assert!(drift_needs_reindex(0, 5), "files but 0 active → drift");
        assert!(
            !drift_needs_reindex(10, 0),
            "active but no files → no drift"
        );
        assert!(drift_needs_reindex(2, 10), "2 < 50% of 10 → drift");
        assert!(!drift_needs_reindex(6, 10), "6 >= 50% of 10 → no drift");
        assert!(
            !drift_needs_reindex(5, 10),
            "exactly 50% → no drift (strict <)"
        );
    }

    #[test]
    fn force_reingest_regenerates_gist() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        write_md(root, "a.md", "# A\nbody a");

        let (added, _, _) = ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        assert_eq!(added, 1);

        // Incremental scan skips unchanged docs.
        let (added, updated, _) =
            ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        assert_eq!((added, updated), (0, 0));

        // Force re-inserts and refreshes the gist.
        let (_, updated, _) = ingest_collection(&store, "c", root, "**/*.md", false, true).unwrap();
        assert_eq!(updated, 1);
    }

    #[test]
    fn gist_prefers_description_frontmatter() {
        let doc = "---\ntype: concept\ndescription: \"A task-agnostic paradigm\"\n---\n\n# Title\nbody paragraph";
        assert_eq!(generate_gist(doc), "A task-agnostic paradigm");
    }

    #[test]
    fn gist_skips_frontmatter_without_description() {
        let doc = "---\ntype: note\n---\n\n# Title\nfirst paragraph\nsecond paragraph";
        assert_eq!(generate_gist(doc), "first paragraph");
    }

    #[test]
    fn a_longer_closer_still_ends_the_frontmatter_block() {
        // A closer is three or more dashes. Requiring exactly three meant a
        // `------` closer swallowed the whole document into the frontmatter and
        // left `body` empty, so a page with no `description` got an empty gist.
        for closer in ["---", "----", "------", "----------"] {
            let doc =
                format!("---\ntype: note\n{closer}\n\n# Title\nfirst paragraph\nsecond paragraph");
            assert_eq!(
                generate_gist(&doc),
                "first paragraph",
                "{closer} must end the block"
            );
        }
    }

    #[test]
    fn a_dash_run_inside_a_value_does_not_end_the_block_early() {
        // A description quoting YAML, or prose about a horizontal rule. Ending
        // the block there would truncate the frontmatter and lose the field.
        let doc = "---\ntype: note\ndescription: 'a guide --- with an hrule'\n---\n\nbody";
        let (body, frontmatter) = split_frontmatter(doc);
        assert_eq!(body, "body");
        assert!(
            frontmatter
                .as_deref()
                .is_some_and(|fm| fm.contains("hrule")),
            "frontmatter must survive a dash run inside a value: {frontmatter:?}"
        );
    }

    #[test]
    fn gist_first_paragraph_without_frontmatter() {
        assert_eq!(generate_gist("# Title\n\nbody para\nmore"), "body para");
    }

    #[test]
    fn gist_unclosed_frontmatter_yields_empty() {
        let doc = "---\ntype: note\n# Title\nbody para";
        assert_eq!(generate_gist(doc), "");
    }

    #[test]
    fn gist_truncates_long_ascii() {
        let long = "x".repeat(400);
        let gist = generate_gist(&long);
        assert!(gist.ends_with("..."));
        assert_eq!(gist.chars().count(), 350);
    }

    #[test]
    fn gist_truncates_long_multibyte() {
        let long = "é".repeat(400);
        let gist = generate_gist(&long);
        assert!(gist.ends_with("..."));
        assert_eq!(gist.chars().count(), 350);
    }
}
