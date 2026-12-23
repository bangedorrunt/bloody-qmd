// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

//! GGUF model management: download, cache, and resolution.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use indicatif::{ProgressBar, ProgressStyle};

use crate::config;
use crate::error::{Error, Result};

/// A named model with its local filename and remote URI.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ModelSpec {
    /// Local cache filename.
    pub filename: &'static str,
    /// `HuggingFace` download URI (`hf:user/repo/file`).
    pub uri: &'static str,
}

/// Default embedding model.
pub const EMBED: ModelSpec = ModelSpec {
    filename: "embeddinggemma-300M-Q8_0.gguf",
    uri: "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf",
};

/// Default rerank model.
pub const RERANK: ModelSpec = ModelSpec {
    filename: "bge-reranker-v2-m3-Q4_K_M.gguf",
    uri: "hf:gpustack/bge-reranker-v2-m3-GGUF/bge-reranker-v2-m3-Q4_K_M.gguf",
};

/// Default generation model.
pub const GENERATE: ModelSpec = ModelSpec {
    filename: "qmd-query-expansion-1.7B-q4_k_m.gguf",
    uri: "hf:tobil/qmd-query-expansion-1.7B-gguf/qmd-query-expansion-1.7B-q4_k_m.gguf",
};

/// Local path of a cached model. Errors if not found.
///
/// # Errors
///
/// Returns an error if the cache directory cannot be resolved or the model is not found.
pub fn get_path(name: &str) -> Result<PathBuf> {
    let path = config::model_cache_dir()?.join(name);
    if !path.exists() {
        return Err(Error::Model(format!("model not found: {}", path.display())));
    }
    Ok(path)
}

/// Whether a model is cached locally.
///
/// # Errors
///
/// Returns an error if the cache directory cannot be resolved.
pub fn exists(name: &str) -> Result<bool> {
    Ok(config::model_cache_dir()?.join(name).exists())
}

/// List cached `.gguf` model filenames.
///
/// # Errors
///
/// Returns an error if the cache directory cannot be resolved.
pub fn list_cached() -> Result<Vec<String>> {
    let dir = config::model_cache_dir()?;
    if !dir.exists() {
        return Ok(Vec::new());
    }
    Ok(fs::read_dir(&dir)
        .map(|entries| {
            entries
                .filter_map(std::result::Result::ok)
                .filter(|e| e.path().extension().is_some_and(|ext| ext == "gguf"))
                .filter_map(|e| e.file_name().into_string().ok())
                .collect()
        })
        .unwrap_or_default())
}

/// Download or verify a model. Returns `(local_path, freshly_downloaded)`.
///
/// Supports `hf:user/repo/file.gguf` URIs and plain filenames.
///
/// # Errors
///
/// Returns an error if the download fails or the URI is invalid.
pub fn pull(uri: &str, refresh: bool) -> Result<(PathBuf, bool)> {
    let cache_dir = config::model_cache_dir()?;
    fs::create_dir_all(&cache_dir)?;

    let hf_ref = parse_hf_uri(uri);
    let filename = hf_ref
        .as_ref()
        .map_or_else(|| uri.to_string(), |hf| hf.file.clone());

    let local_path = cache_dir.join(&filename);
    let etag_path = cache_dir.join(format!("{filename}.etag"));

    let needs_download = refresh
        || !local_path.exists()
        || hf_ref.as_ref().is_some_and(|hf| {
            let remote = remote_etag(hf);
            let local = fs::read_to_string(&etag_path).ok();
            remote.is_some() && remote != local
        });

    if needs_download {
        let hf = hf_ref
            .as_ref()
            .ok_or_else(|| Error::Model(format!("no HuggingFace URI for: {uri}")))?;
        download(hf, &local_path, &etag_path)?;
    }

    Ok((local_path, needs_download))
}

/// Resolve a model URI to a local path, downloading if needed.
///
/// # Errors
///
/// Returns an error if the model cannot be downloaded or resolved.
pub fn get_llama_backend() -> Result<&'static llama_cpp_2::llama_backend::LlamaBackend> {
    static LLAMA_BACKEND: std::sync::OnceLock<llama_cpp_2::llama_backend::LlamaBackend> =
        std::sync::OnceLock::new();

    if let Some(backend) = LLAMA_BACKEND.get() {
        return Ok(backend);
    }

    // Silence llama/ggml logging BEFORE the backend initializes: metal
    // library compilation and device init log from inside
    // `LlamaBackend::init`, so a post-init `void_logs()` leaves that flood
    // on stderr. Errors surface as typed `Error::Model` values instead.
    // ponytail: all backend logs are dropped, including ggml warnings —
    // upgrade to a filtered callback if a diagnostic needs them.
    llama_cpp_2::send_logs_to_tracing(llama_cpp_2::LogOptions::default().with_logs_enabled(false));

    let backend = llama_cpp_2::llama_backend::LlamaBackend::init()
        .map_err(|e| Error::Model(format!("backend init: {e}")))?;

    let _ = LLAMA_BACKEND.set(backend);
    LLAMA_BACKEND
        .get()
        .ok_or_else(|| Error::Model("backend should be initialized".into()))
}

/// A loaded GGUF model and its associated backend
#[non_exhaustive]
#[allow(missing_debug_implementations)]
pub struct LoadedModel {
    /// The initialized llama.cpp backend
    pub backend: &'static llama_cpp_2::llama_backend::LlamaBackend,
    /// The loaded llama.cpp model
    pub model: std::sync::Arc<llama_cpp_2::model::LlamaModel>,
}

impl Clone for LoadedModel {
    fn clone(&self) -> Self {
        Self {
            backend: self.backend,
            model: std::sync::Arc::clone(&self.model),
        }
    }
}

/// Internal state of the process-wide GGUF model cache.
#[derive(Default)]
struct ModelCacheState {
    /// Weak handles for sharing live models without extending lifetime past drop.
    weak: std::collections::HashMap<PathBuf, std::sync::Weak<llama_cpp_2::model::LlamaModel>>,
    /// Strong handles retained only while at least one [`ModelCacheGuard`] is alive.
    strong: std::collections::HashMap<PathBuf, LoadedModel>,
    /// Active strong-cache pin count.
    strong_pins: usize,
}

/// Process-wide cache of loaded GGUF models keyed by canonical file path.
static MODEL_CACHE: std::sync::OnceLock<std::sync::Mutex<ModelCacheState>> =
    std::sync::OnceLock::new();

/// Access the global GGUF model cache state.
fn model_cache() -> &'static std::sync::Mutex<ModelCacheState> {
    MODEL_CACHE.get_or_init(|| std::sync::Mutex::new(ModelCacheState::default()))
}

/// RAII guard pinning cached GGUF models with strong references for its lifetime.
///
/// Short-lived CLI commands leave strong caching unpinned so `Arc<LlamaModel>` drops
/// eagerly when engines are dropped, preventing `ggml-metal` destructor asserts at exit.
/// Long-lived servers and multi-stage pipelines hold this guard and release it cleanly
/// before returning from `main()`.
#[derive(Debug)]
pub struct ModelCacheGuard {
    /// Prevent external struct-literal construction.
    _private: (),
}

impl ModelCacheGuard {
    /// Increment the pin counter on `state`.
    const fn acquire_on(state: &mut ModelCacheState) {
        state.strong_pins += 1;
    }

    /// Decrement the pin counter on `state` and clear strong handles when it reaches zero.
    fn release_on(state: &mut ModelCacheState) {
        state.strong_pins = state.strong_pins.saturating_sub(1);
        if state.strong_pins == 0 {
            state.strong.clear();
        }
    }
}

impl Drop for ModelCacheGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = model_cache().lock() {
            Self::release_on(&mut guard);
        }
    }
}

/// Pin strong references in the process-wide GGUF model cache until the returned
/// guard drops.
///
/// Nested pins are reference-counted; strong cache entries are cleared when the
/// last active [`ModelCacheGuard`] drops.
pub fn pin_model_cache() -> ModelCacheGuard {
    if let Ok(mut guard) = model_cache().lock() {
        ModelCacheGuard::acquire_on(&mut guard);
    }
    ModelCacheGuard { _private: () }
}

/// Drop all strongly cached GGUF model handles and prune expired weak entries.
pub fn clear_model_cache() {
    if let Ok(mut guard) = model_cache().lock() {
        guard.strong.clear();
        guard.weak.retain(|_, weak_ref| weak_ref.strong_count() > 0);
    }
}

/// Load a GGUF model from a file path
pub fn load_gguf(path: &Path) -> Result<LoadedModel> {
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::model::params::LlamaModelParams;

    let backend = get_llama_backend()?;
    let params = LlamaModelParams::default();
    let model = LlamaModel::load_from_file(backend, path, &params)
        .map_err(|e| Error::Model(format!("load {}: {e}", path.display())))?;
    Ok(LoadedModel {
        backend,
        model: std::sync::Arc::new(model),
    })
}

/// Load a GGUF model from `path`, reusing an in-process cached handle when available.
///
/// Always checks live weak references so concurrent or overlapping engines in the same
/// process share one model instance; only retains strong references across idle periods
/// while a [`ModelCacheGuard`] from [`pin_model_cache`] is alive.
///
/// # Errors
///
/// Returns an error if the model fails to load or the cache lock is poisoned.
pub fn load_gguf_cached(path: &Path) -> Result<LoadedModel> {
    let key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    let upgraded_model = {
        let mut guard = model_cache()
            .lock()
            .map_err(|e| Error::Model(format!("model cache lock poisoned: {e}")))?;
        if let Some(hit) = guard.strong.get(&key) {
            return Ok(hit.clone());
        }
        guard
            .weak
            .get(&key)
            .and_then(std::sync::Weak::upgrade)
            .inspect(|upgraded| {
                if guard.strong_pins > 0
                    && let Ok(backend) = get_llama_backend()
                {
                    guard.strong.insert(
                        key.clone(),
                        LoadedModel {
                            backend,
                            model: std::sync::Arc::clone(upgraded),
                        },
                    );
                }
            })
    };
    if let Some(model) = upgraded_model {
        return Ok(LoadedModel {
            backend: get_llama_backend()?,
            model,
        });
    }

    let loaded = load_gguf(path)?;
    let mut guard = model_cache()
        .lock()
        .map_err(|e| Error::Model(format!("model cache lock poisoned: {e}")))?;
    if let Some(hit) = guard.strong.get(&key) {
        return Ok(hit.clone());
    }
    if let Some(existing) = guard.weak.get(&key).and_then(std::sync::Weak::upgrade) {
        let reused = LoadedModel {
            backend: loaded.backend,
            model: existing,
        };
        if guard.strong_pins > 0 {
            guard.strong.insert(key, reused.clone());
        }
        return Ok(reused);
    }
    guard
        .weak
        .insert(key.clone(), std::sync::Arc::downgrade(&loaded.model));
    if guard.strong_pins > 0 {
        guard.strong.insert(key, loaded.clone());
    }
    Ok(loaded)
}

/// Load and cache the default embedding model (`EMBED`).
///
/// # Errors
///
/// Returns an error if the model file is missing or fails to load.
pub fn get_cached_embed() -> Result<LoadedModel> {
    let path = get_path(EMBED.filename)?;
    load_gguf_cached(&path)
}

/// Load and cache the default generation model (`GENERATE`).
///
/// # Errors
///
/// Returns an error if the model file is missing or fails to load.
pub fn get_cached_generate() -> Result<LoadedModel> {
    let path = get_path(GENERATE.filename)?;
    load_gguf_cached(&path)
}

/// Load and cache the default rerank model (`RERANK`).
///
/// # Errors
///
/// Returns an error if the model file is missing or fails to load.
pub fn get_cached_rerank() -> Result<LoadedModel> {
    let path = get_path(RERANK.filename)?;
    load_gguf_cached(&path)
}

/// Parsed `HuggingFace` model reference.
#[derive(Debug, Clone)]
struct HfRef {
    /// Repository in `user/repo` format.
    repo: String,
    /// Filename within the repository.
    file: String,
}

/// Parse `hf:user/repo/file.gguf` into components.
fn parse_hf_uri(uri: &str) -> Option<HfRef> {
    let rest = uri.strip_prefix("hf:")?;
    let parts: Vec<&str> = rest.splitn(3, '/').collect();
    if parts.len() < 3 {
        return None;
    }
    Some(HfRef {
        repo: format!("{}/{}", parts[0], parts[1]),
        file: parts[2].to_string(),
    })
}

/// Build the `HuggingFace` download URL.
fn hf_url(hf: &HfRef) -> String {
    format!(
        "https://huggingface.co/{}/resolve/main/{}",
        hf.repo, hf.file
    )
}

/// Fetch remote `ETag` for cache validation.
fn remote_etag(hf: &HfRef) -> Option<String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(10))
        .build()
        .ok()?;
    let resp = client.head(hf_url(hf)).send().ok()?;
    if !resp.status().is_success() {
        return None;
    }
    resp.headers()
        .get("etag")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim_matches('"').to_string())
}

/// Download a model file with progress bar.
fn download(hf: &HfRef, local_path: &Path, etag_path: &Path) -> Result<()> {
    let url = hf_url(hf);
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_hours(1))
        .build()?;

    let mut resp = client.get(&url).send()?;
    if !resp.status().is_success() {
        return Err(Error::Model(format!("HTTP {} for {url}", resp.status())));
    }

    let pb = ProgressBar::new(resp.content_length().unwrap_or(0));
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")
            .map_err(|e| Error::Model(format!("progress template: {e}")))?
            .progress_chars("#>-"),
    );
    pb.set_message(format!("Downloading {}", hf.file));

    let mut file = File::create(local_path)?;
    let mut downloaded: u64 = 0;
    let mut buf = [0u8; 8192];

    loop {
        let n = resp.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        pb.set_position(downloaded);
    }

    pb.finish_with_message(format!("Downloaded {}", hf.file));

    if let Some(etag) = resp.headers().get("etag")
        && let Ok(s) = etag.to_str()
    {
        let _ = fs::write(etag_path, s.trim_matches('"'));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_cache_pin_counts_nest_and_release_on_last_drop() {
        let mut state = ModelCacheState::default();
        assert_eq!(state.strong_pins, 0);

        ModelCacheGuard::acquire_on(&mut state);
        assert_eq!(state.strong_pins, 1);

        ModelCacheGuard::acquire_on(&mut state);
        assert_eq!(state.strong_pins, 2);

        ModelCacheGuard::release_on(&mut state);
        assert_eq!(state.strong_pins, 1);

        ModelCacheGuard::release_on(&mut state);
        assert_eq!(state.strong_pins, 0);
        assert!(state.strong.is_empty());

        // Extra release saturates at zero rather than underflowing.
        ModelCacheGuard::release_on(&mut state);
        assert_eq!(state.strong_pins, 0);
    }

    #[test]
    fn pin_model_cache_guard_drops_cleanly_in_nested_scope() {
        clear_model_cache();
        let guard_outer = pin_model_cache();
        {
            let guard_inner = pin_model_cache();
            let pins = model_cache().lock().map_or(0, |g| g.strong_pins);
            assert!(pins >= 2);
            drop(guard_inner);
        }
        let pins_after_inner = model_cache().lock().map_or(0, |g| g.strong_pins);
        assert!(pins_after_inner >= 1);
        drop(guard_outer);
        let pins_after_outer = model_cache().lock().map_or(99, |g| g.strong_pins);
        assert_eq!(pins_after_outer, 0);
    }
}
