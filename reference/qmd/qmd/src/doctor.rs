// governed-by: docs/decisions/0004-single-source-per-host-index.md

//! Health diagnostics for `qmd doctor`.
//!
//! Pure, side-effect-free checks over collection config + counts so they can be
//! unit-tested without a live database. The `cmd_doctor` shim in the CLI does
//! the I/O (existence probes, sha256 reads) and feeds results in here.

use std::path::Path;

use crate::collections::Collection;
use crate::config::ModelPin;
use crate::ingest::drift_needs_reindex;

/// Severity of a single diagnostic check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Level {
    /// Check passed.
    Ok,
    /// Non-fatal problem worth surfacing.
    Warn,
    /// Fatal problem — `doctor` exits nonzero.
    Fail,
}

/// One diagnostic finding.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Check {
    /// Severity.
    pub level: Level,
    /// Human-readable description.
    pub message: String,
}

/// How a collection's stored path relates to `$HOME`. Drives the cross-host
/// sync guidance from ADR-0004.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathForm {
    /// `~/…` tilde-relative — portable across hosts/users.
    TildeRelative,
    /// Absolute but inside `$HOME` — works but won't survive a username change.
    AbsoluteInHome,
    /// Absolute and outside `$HOME` — won't sync via tilde-relative config.
    AbsoluteOutsideHome,
}

/// Classify a stored collection path. `stored` is the raw config string;
/// `resolved` is the `~`-expanded path; `home` is the current `$HOME` (if any).
#[must_use]
pub fn classify_path(stored: &str, resolved: &Path, home: Option<&Path>) -> PathForm {
    if stored.starts_with('~') {
        return PathForm::TildeRelative;
    }
    match home {
        Some(h) if resolved.starts_with(h) => PathForm::AbsoluteInHome,
        Some(_) => PathForm::AbsoluteOutsideHome,
        None => PathForm::AbsoluteInHome,
    }
}

/// Build the diagnostic checks for a single collection.
///
/// Arguments:
/// - `exists`: whether `coll.resolved_path()` is present on disk.
/// - `active`: active document count for the collection from the DB.
/// - `disk`: matching file count on disk (via `count_disk_files`).
/// - `home`: current `$HOME`, for path-form classification.
#[must_use]
pub fn collection_checks(
    name: &str,
    coll: &Collection,
    exists: bool,
    active: usize,
    disk: usize,
    home: Option<&Path>,
) -> Vec<Check> {
    let mut out = Vec::new();
    let resolved = coll.resolved_path();

    if exists {
        out.push(Check {
            level: Level::Ok,
            message: format!("collection '{name}': {}", resolved.display()),
        });
    } else {
        out.push(Check {
            level: Level::Fail,
            message: format!("collection '{name}': path missing: {}", resolved.display()),
        });
    }

    match classify_path(&coll.path, &resolved, home) {
        PathForm::TildeRelative => {}
        PathForm::AbsoluteInHome => out.push(Check {
            level: Level::Warn,
            message: format!(
                "collection '{name}': absolute path; prefer ~/ form for cross-host sync"
            ),
        }),
        PathForm::AbsoluteOutsideHome => out.push(Check {
            level: Level::Warn,
            message: format!(
                "collection '{name}': absolute path outside $HOME (will not sync via tilde-relative config)"
            ),
        }),
    }

    if exists && drift_needs_reindex(active, disk) {
        let (msg, level) = if active == 0 {
            (
                format!(
                    "collection '{name}': drift — 0 active docs but {disk} files on disk (needs reindex)"
                ),
                Level::Fail,
            )
        } else {
            (
                format!(
                    "collection '{name}': drift — {active} active docs < 50% of {disk} disk files (needs reindex)"
                ),
                Level::Warn,
            )
        };
        out.push(Check {
            level,
            message: msg,
        });
    }

    out
}

/// Verify an optional embedding-model pin against a file in `model_dir`.
///
/// - No pin declared → `Warn` (vector results may drift across hosts).
/// - Declared but file missing → `Fail`.
/// - Declared, present, sha256 mismatch → `Fail`.
/// - Declared, present, sha256 matches → `Ok`.
#[must_use]
pub fn model_pin_check(pin: Option<&ModelPin>, model_dir: &Path) -> Check {
    let Some(pin) = pin else {
        return Check {
            level: Level::Warn,
            message:
                "model pin: not declared (vector results may drift across hosts; see ADR-0004)"
                    .to_string(),
        };
    };
    let path = model_dir.join(&pin.name);
    if !path.exists() {
        return Check {
            level: Level::Fail,
            message: format!("model pin: file missing: {}", path.display()),
        };
    }
    match crate::config::sha256_file(&path) {
        Ok(actual) if actual.eq_ignore_ascii_case(&pin.sha256) => Check {
            level: Level::Ok,
            message: format!("model pin: {} sha256 verified", pin.name),
        },
        Ok(actual) => Check {
            level: Level::Fail,
            message: format!(
                "model pin: {} sha256 mismatch (expected {}…, got {}…)",
                pin.name,
                short(&pin.sha256),
                short(&actual)
            ),
        },
        Err(e) => Check {
            level: Level::Fail,
            message: format!("model pin: sha256 read failed for {}: {e}", pin.name),
        },
    }
}

/// First 8 chars of a hex digest, empty-safe.
fn short(s: &str) -> &str {
    s.get(..8).unwrap_or(s)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;
    use crate::collections::Collection;

    fn coll(path: &str, pattern: &str) -> Collection {
        Collection {
            path: path.to_string(),
            pattern: pattern.to_string(),
            context: None,
            update: None,
        }
    }

    fn home_dir() -> std::path::PathBuf {
        // Use a temp dir as a stand-in $HOME so tests are hermetic.
        tempdir().unwrap().keep()
    }

    #[test]
    fn classify_tilde_relative_and_absolute() {
        let home = home_dir();
        let tilde = coll("~/notes", "**/*.md");
        assert_eq!(
            classify_path(&tilde.path, &tilde.resolved_path(), Some(&home)),
            PathForm::TildeRelative
        );

        let inside = coll(home.join("abs").to_str().unwrap(), "**/*.md");
        assert_eq!(
            classify_path(&inside.path, &inside.resolved_path(), Some(&home)),
            PathForm::AbsoluteInHome
        );

        let outside = coll("/etc/notes", "**/*.md");
        assert_eq!(
            classify_path(&outside.path, &outside.resolved_path(), Some(&home)),
            PathForm::AbsoluteOutsideHome
        );
    }

    #[test]
    fn missing_path_is_fatal() {
        let home = home_dir();
        let c = coll("/nonexistent/path/xyz", "**/*.md");
        let checks = collection_checks("notes", &c, false, 0, 0, Some(&home));
        assert!(
            checks
                .iter()
                .any(|c| c.level == Level::Fail && c.message.contains("path missing")),
            "missing path must be Fail: {checks:?}"
        );
    }

    #[test]
    fn zero_docs_with_files_is_fatal_drift() {
        let home = home_dir();
        // Make a real dir with a file so `exists` is true.
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# A").unwrap();
        let c = coll(dir.path().to_str().unwrap(), "**/*.md");
        let checks = collection_checks("notes", &c, true, 0, 3, Some(&home));
        assert!(
            checks
                .iter()
                .any(|c| c.level == Level::Fail && c.message.contains("drift")),
            "0 active + files on disk must be fatal drift: {checks:?}"
        );
    }

    #[test]
    fn moderate_drift_is_warn_not_fail() {
        let home = home_dir();
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("a.md"), "# A").unwrap();
        let c = coll(dir.path().to_str().unwrap(), "**/*.md");
        // active=3, disk=10 → 3 < 5 → drift, but not zero → Warn.
        let checks = collection_checks("notes", &c, true, 3, 10, Some(&home));
        assert!(
            checks
                .iter()
                .any(|c| c.level == Level::Warn && c.message.contains("drift"))
        );
        assert!(checks.iter().all(|c| c.level != Level::Fail));
    }

    #[test]
    fn healthy_collection_is_ok_only() {
        let home = home_dir();
        // Tilde-relative path → no path-form warning; exists + no drift → Ok only.
        let c = coll("~/notes", "**/*.md");
        let checks = collection_checks("notes", &c, true, 10, 10, Some(&home));
        assert!(checks.iter().all(|c| c.level == Level::Ok), "{checks:?}");
    }

    #[test]
    fn model_pin_undeclared_warns() {
        let dir = tempdir().unwrap();
        let check = model_pin_check(None, dir.path());
        assert_eq!(check.level, Level::Warn);
        assert!(check.message.contains("not declared"));
    }

    #[test]
    fn model_pin_declared_and_verified() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("tiny.gguf");
        fs::write(&path, b"hello").unwrap();
        // sha256("hello")
        let pin = ModelPin {
            name: "tiny.gguf".to_string(),
            sha256: "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824".to_string(),
        };
        let check = model_pin_check(Some(&pin), dir.path());
        assert_eq!(check.level, Level::Ok, "{}", check.message);
    }

    #[test]
    fn model_pin_sha256_mismatch_is_fail() {
        let dir = tempdir().unwrap();
        fs::write(dir.path().join("tiny.gguf"), b"hello").unwrap();
        let pin = ModelPin {
            name: "tiny.gguf".to_string(),
            sha256: "0000000000000000000000000000000000000000000000000000000000000000".to_string(),
        };
        let check = model_pin_check(Some(&pin), dir.path());
        assert_eq!(check.level, Level::Fail);
        assert!(check.message.contains("mismatch"));
    }

    #[test]
    fn model_pin_missing_file_is_fail() {
        let dir = tempdir().unwrap();
        let pin = ModelPin {
            name: "absent.gguf".to_string(),
            sha256: "deadbeef".to_string(),
        };
        let check = model_pin_check(Some(&pin), dir.path());
        assert_eq!(check.level, Level::Fail);
        assert!(check.message.contains("missing"));
    }
}
