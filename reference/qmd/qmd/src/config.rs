// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

//! Platform-aware path resolution (XDG-style).
//!
//! All qmd data lives under standard platform directories:
//! - **Database**: `~/.cache/qmd/{index}.sqlite`
//! - **Config**:   `~/.config/qmd/{index}.yml` (override: `$QMD_CONFIG_DIR`)
//! - **Models**:   `~/.cache/qmd/models/`
//! - **LLM config**: `~/.config/qmd/llm.toml`

use std::io::Read;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{Error, Result};

/// Default glob pattern for markdown file discovery.
pub const DEFAULT_GLOB: &str = "**/*.md";

/// Directories always excluded from indexing.
pub const EXCLUDE_DIRS: &[&str] = &[
    "node_modules",
    ".git",
    ".cache",
    "vendor",
    "dist",
    "build",
    "target",
];

/// Optional embedding-model pin declared in an index config
/// (`model: { name, sha256 }`).
///
/// Lets multiple hosts verify they index with a byte-identical model file so
/// vector search results stay consistent. See ADR-0004.
///
/// Backward-compatible: the field is optional, so existing configs without it
/// parse unchanged.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ModelPin {
    /// Expected model filename inside the model cache dir.
    pub name: String,
    /// Expected SHA-256 of the model file (lowercase hex).
    pub sha256: String,
}

/// SHA-256 of a file as lowercase hex. Used by `doctor` to verify a pinned
/// embedding model matches the declared digest.
///
/// # Errors
///
/// Returns an error if the file cannot be opened or read.
pub fn sha256_file(path: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut file = std::fs::File::open(path)?;
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let bytes = hasher.finalize();
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    Ok(out)
}

/// Read an environment variable, treating empty or whitespace-only values as unset.
fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .filter(|val| !val.trim().is_empty())
}

/// Filter out empty or whitespace-only string options.
fn non_empty_opt(value: Option<&str>) -> Option<&str> {
    value.filter(|val| !val.trim().is_empty())
}

/// Join a fallback subdirectory onto `$HOME`, failing closed if `$HOME` is unset.
fn home_subdir(home: Option<&Path>, subdir: &str) -> Result<PathBuf> {
    Ok(home
        .ok_or_else(|| Error::Config("home directory could not be determined".into()))?
        .join(subdir))
}

/// Resolve the qmd cache directory from `XDG_CACHE_HOME` or `<home>/.cache/qmd`.
fn resolve_cache_dir(xdg_cache: Option<&str>, home: Option<&Path>) -> Result<PathBuf> {
    let base = match non_empty_opt(xdg_cache) {
        Some(xdg_dir) => PathBuf::from(xdg_dir),
        None => home_subdir(home, ".cache")?,
    };
    Ok(base.join("qmd"))
}

/// Resolve the qmd config directory from `QMD_CONFIG_DIR`, `XDG_CONFIG_HOME`,
/// or `<home>/.config/qmd`.
fn resolve_config_dir(
    qmd_config: Option<&str>,
    xdg_config: Option<&str>,
    home: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(explicit) = non_empty_opt(qmd_config) {
        return Ok(PathBuf::from(explicit));
    }
    let base = match non_empty_opt(xdg_config) {
        Some(xdg_dir) => PathBuf::from(xdg_dir),
        None => home_subdir(home, ".config")?,
    };
    Ok(base.join("qmd"))
}

/// Resolve the model cache directory from `LLM_CACHE_DIR`, `XDG_CACHE_HOME`,
/// or `<home>/.cache/qmd/models`.
fn resolve_model_cache_dir(
    llm_cache: Option<&str>,
    xdg_cache: Option<&str>,
    home: Option<&Path>,
) -> Result<PathBuf> {
    if let Some(explicit) = non_empty_opt(llm_cache) {
        return Ok(PathBuf::from(explicit));
    }
    Ok(resolve_cache_dir(xdg_cache, home)?.join("models"))
}

/// Resolve the qmd XDG cache directory (`$XDG_CACHE_HOME/qmd` or `~/.cache/qmd`)
/// without creating it on disk.
///
/// # Errors
///
/// Returns an error if `XDG_CACHE_HOME` is unset/blank and the home directory
/// cannot be determined.
pub fn cache_dir() -> Result<PathBuf> {
    resolve_cache_dir(
        non_empty_env("XDG_CACHE_HOME").as_deref(),
        dirs::home_dir().as_deref(),
    )
}

/// Resolve the database path for a named index.
///
/// Returns `~/.cache/qmd/{index_name}.sqlite`, creating parent dirs.
///
/// # Errors
///
/// Returns an error if the cache directory cannot be determined or created.
pub fn db_path(index_name: &str) -> Result<PathBuf> {
    let dir = cache_dir()?;
    std::fs::create_dir_all(&dir)?;
    Ok(dir.join(format!("{index_name}.sqlite")))
}

/// Resolve the config directory.
///
/// Uses `$QMD_CONFIG_DIR` if set, otherwise `$XDG_CONFIG_HOME/qmd` or `~/.config/qmd`.
///
/// # Errors
///
/// Returns an error if the config directory cannot be determined.
pub fn config_dir() -> Result<PathBuf> {
    resolve_config_dir(
        non_empty_env("QMD_CONFIG_DIR").as_deref(),
        non_empty_env("XDG_CONFIG_HOME").as_deref(),
        dirs::home_dir().as_deref(),
    )
}

/// Resolve the config file path for a named index.
///
/// Returns `~/.config/qmd/{index_name}.yml`.
///
/// # Errors
///
/// Returns an error if the config directory cannot be determined.
pub fn config_path(index_name: &str) -> Result<PathBuf> {
    Ok(config_dir()?.join(format!("{index_name}.yml")))
}

/// Resolve the model cache path (`$LLM_CACHE_DIR`, `$XDG_CACHE_HOME/qmd/models`,
/// or `~/.cache/qmd/models`) without creating it on disk.
///
/// # Errors
///
/// Returns an error if `LLM_CACHE_DIR` and `XDG_CACHE_HOME` are unset/blank
/// and the home directory cannot be determined.
pub fn model_cache_path() -> Result<PathBuf> {
    resolve_model_cache_dir(
        non_empty_env("LLM_CACHE_DIR").as_deref(),
        non_empty_env("XDG_CACHE_HOME").as_deref(),
        dirs::home_dir().as_deref(),
    )
}

/// Resolve the model cache directory.
///
/// Returns `~/.cache/qmd/models/` (or `$LLM_CACHE_DIR`), creating it if needed.
///
/// # Errors
///
/// Returns an error if the cache directory cannot be determined or created.
pub fn model_cache_dir() -> Result<PathBuf> {
    let dir = model_cache_path()?;
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

// ─── LLM / Embedding configuration ──────────────────────────────────────────

/// LLM operating mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum LlmMode {
    /// Use a local llama.cpp GGUF model (default).
    #[default]
    Local,
    /// Call an OpenAI-compatible HTTP API (LM Studio, Ollama, etc.).
    Remote,
}

/// LLM configuration loaded from `~/.config/qmd/llm.toml` or environment variables.
///
/// Environment variables take precedence over the config file.
///
/// | Field         | Env var            | Default           |
/// |---------------|--------------------|-------------------|
/// | `mode`        | `QMD_LLM_MODE`     | `"local"`         |
/// | `base_url`    | `QMD_LLM_URL`      | —                 |
/// | `api_key`     | `QMD_LLM_KEY`      | —                 |
/// | `model`       | `QMD_LLM_MODEL`    | `"local-model"`   |
/// | `embed_mode`  | `QMD_EMBED_MODE`   | `"local"`         |
/// | `embed_url`   | `QMD_EMBED_URL`    | same as `base_url`|
/// | `embed_model` | `QMD_EMBED_MODEL`  | `EMBED.filename`  |
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[non_exhaustive]
pub struct LlmConfig {
    /// LLM inference mode.
    #[serde(default)]
    pub mode: LlmMode,
    /// Base URL for the remote API (e.g. `http://192.168.1.111:1234/v1`).
    pub base_url: Option<String>,
    /// API key (`None` = no auth header sent).
    pub api_key: Option<String>,
    /// Model name sent in requests.
    #[serde(default = "default_model")]
    pub model: String,
    /// Embedding inference mode (defaults to same as `mode`).
    pub embed_mode: Option<LlmMode>,
    /// Base URL for the embedding API (defaults to `base_url`).
    pub embed_url: Option<String>,
    /// Custom embedding model filename (overrides default).
    pub embed_model: Option<String>,
}

/// Default model name used when none is configured.
fn default_model() -> String {
    "local-model".to_string()
}

impl LlmConfig {
    /// Load config from file, then overlay environment variables.
    ///
    /// File path: `~/.config/qmd/llm.toml`.
    /// If the file does not exist, starts from defaults.
    pub fn load() -> Self {
        let mut cfg = Self::from_file().unwrap_or_default();
        cfg.apply_env();
        cfg
    }

    /// Parse `~/.config/qmd/llm.toml` if it exists.
    fn from_file() -> Option<Self> {
        let path = config_dir().ok()?.join("llm.toml");
        let text = std::fs::read_to_string(path).ok()?;
        toml::from_str(&text).ok()
    }

    /// Override fields from environment variables.
    fn apply_env(&mut self) {
        if let Ok(v) = std::env::var("QMD_LLM_MODE") {
            self.mode = match v.to_ascii_lowercase().as_str() {
                "remote" => LlmMode::Remote,
                _ => LlmMode::Local,
            };
        }
        if let Ok(v) = std::env::var("QMD_LLM_URL") {
            self.base_url = Some(v);
        }
        if let Ok(v) = std::env::var("QMD_LLM_KEY") {
            self.api_key = Some(v);
        }
        if let Ok(v) = std::env::var("QMD_LLM_MODEL") {
            self.model = v;
        }
        if let Ok(v) = std::env::var("QMD_EMBED_MODE") {
            self.embed_mode = Some(match v.to_ascii_lowercase().as_str() {
                "remote" => LlmMode::Remote,
                _ => LlmMode::Local,
            });
        }
        if let Ok(v) = std::env::var("QMD_EMBED_URL") {
            self.embed_url = Some(v);
        }
        if let Ok(v) = std::env::var("QMD_EMBED_MODEL") {
            self.embed_model = Some(v);
        }
    }

    /// Returns true if LLM is configured for remote mode.
    #[must_use]
    pub fn is_remote(&self) -> bool {
        self.mode == LlmMode::Remote
    }

    /// Returns true if embedding is configured for remote mode.
    #[must_use]
    pub fn embed_is_remote(&self) -> bool {
        self.embed_mode.as_ref().unwrap_or(&self.mode) == &LlmMode::Remote
    }

    /// Effective embedding base URL (falls back to `base_url`).
    #[must_use]
    pub fn effective_embed_url(&self) -> Option<&str> {
        self.embed_url.as_deref().or(self.base_url.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cache dir follows `XDG_CACHE_HOME`, falls back on unset/blank, and errors without home.
    #[test]
    fn resolve_cache_dir_follows_xdg_and_fails_without_home() -> Result<()> {
        let home = Path::new("/users/alice");
        assert_eq!(
            resolve_cache_dir(Some("/tmp/xdg-cache"), Some(home))?,
            PathBuf::from("/tmp/xdg-cache/qmd")
        );
        assert_eq!(
            resolve_cache_dir(None, Some(home))?,
            PathBuf::from("/users/alice/.cache/qmd")
        );
        assert_eq!(
            resolve_cache_dir(Some("   "), Some(home))?,
            PathBuf::from("/users/alice/.cache/qmd")
        );
        assert!(resolve_cache_dir(None, None).is_err());
        assert!(resolve_cache_dir(Some(""), None).is_err());
        Ok(())
    }

    /// Model cache dir honors `LLM_CACHE_DIR` over `XDG_CACHE_HOME` and avoids macOS Library paths.
    #[test]
    fn resolve_model_cache_dir_precedence_and_xdg_fallback() -> Result<()> {
        let home = Path::new("/users/alice");
        let overridden =
            resolve_model_cache_dir(Some("/opt/models"), Some("/tmp/xdg-cache"), Some(home))?;
        assert_eq!(overridden, PathBuf::from("/opt/models"));

        let xdg_fallback = resolve_model_cache_dir(Some("  "), Some("/tmp/xdg-cache"), Some(home))?;
        assert_eq!(xdg_fallback, PathBuf::from("/tmp/xdg-cache/qmd/models"));

        let home_fallback = resolve_model_cache_dir(None, None, Some(home))?;
        assert_eq!(
            home_fallback,
            PathBuf::from("/users/alice/.cache/qmd/models")
        );
        assert!(!home_fallback.to_string_lossy().contains("Library/Caches"));
        Ok(())
    }

    /// Config dir honors `QMD_CONFIG_DIR` over `XDG_CONFIG_HOME` and treats blanks as unset.
    #[test]
    fn resolve_config_dir_precedence_and_fallback() -> Result<()> {
        let home = Path::new("/users/alice");
        assert_eq!(
            resolve_config_dir(Some("/etc/qmd"), Some("/tmp/xdg-cfg"), Some(home))?,
            PathBuf::from("/etc/qmd")
        );
        assert_eq!(
            resolve_config_dir(Some(" "), Some("/tmp/xdg-cfg"), Some(home))?,
            PathBuf::from("/tmp/xdg-cfg/qmd")
        );
        assert_eq!(
            resolve_config_dir(None, Some(""), Some(home))?,
            PathBuf::from("/users/alice/.config/qmd")
        );
        assert!(resolve_config_dir(None, None, None).is_err());
        Ok(())
    }
}
