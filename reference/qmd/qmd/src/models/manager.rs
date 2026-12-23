// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use futures::stream::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use tokio::fs;
use tokio::io::AsyncWriteExt;

/// Known AI model files with their Hugging Face repositories.
const MODEL_LIST: &[(&str, &str)] = &[
    (
        "embeddinggemma-300M-Q8_0.gguf",
        "ggml-org/embeddinggemma-300M-GGUF",
    ),
    (
        "bge-reranker-v2-m3-Q4_K_M.gguf",
        "gpustack/bge-reranker-v2-m3-GGUF",
    ),
    (
        "qmd-query-expansion-1.7B-q4_k_m.gguf",
        "tobil/qmd-query-expansion-1.7B-gguf",
    ),
];

/// Download mirror priority list (tried in order).
const MIRROR_PRIORITY: &[&str] = &["https://hf-mirror.com", "https://huggingface.co"];

/// Manages local GGUF model files in the cache directory.
#[derive(Debug)]
pub struct ModelManager {
    /// Base directory for cached model files.
    cache_dir: PathBuf,
}

impl ModelManager {
    /// Create a `ModelManager` using the XDG model cache directory
    /// (`$LLM_CACHE_DIR`, `$XDG_CACHE_HOME/qmd/models`, or `~/.cache/qmd/models`).
    pub fn new() -> Result<Self> {
        let cache_dir = crate::config::model_cache_path()?;
        Ok(Self { cache_dir })
    }

    /// Create a `ModelManager` with an explicit base directory.
    pub fn with_dir(cache_dir: &Path) -> Self {
        Self {
            cache_dir: cache_dir.join("models"),
        }
    }

    /// Return the models cache directory.
    pub const fn models_dir(&self) -> &PathBuf {
        &self.cache_dir
    }

    /// Return the expected path for a named model file.
    pub fn get_model_path(&self, model_name: &str) -> PathBuf {
        self.cache_dir.join(model_name)
    }

    /// Check whether a model file is already present on disk.
    pub fn model_exists(&self, model_name: &str) -> bool {
        self.get_model_path(model_name).exists()
    }

    /// List all known models with their repo and download status.
    ///
    /// Returns `(filename, hf_repo, is_downloaded)` tuples.
    pub fn list_models(&self) -> Vec<(String, String, bool)> {
        MODEL_LIST
            .iter()
            .map(|(name, repo)| {
                let exists = self.model_exists(name);
                (name.to_string(), repo.to_string(), exists)
            })
            .collect()
    }

    /// Download a named model, trying each mirror in priority order.
    ///
    /// Skips download if the file is already present.
    #[allow(clippy::print_stderr)]
    pub async fn download_model(&self, model_name: &str) -> Result<PathBuf> {
        let model_path = self.get_model_path(model_name);

        if model_path.exists() {
            return Ok(model_path);
        }

        let repo = MODEL_LIST
            .iter()
            .find(|(name, _)| *name == model_name)
            .map(|(_, repo)| repo)
            .with_context(|| format!("unknown model: {model_name}"))?;

        fs::create_dir_all(&self.cache_dir).await?;

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_mins(5))
            .build()?;

        let mut last_error: Option<anyhow::Error> = None;

        for mirror in MIRROR_PRIORITY {
            let url = format!("{mirror}/{repo}/resolve/main/{model_name}");

            match self.download_from_url(&client, &url, &model_path).await {
                Ok(()) => return Ok(model_path),
                Err(e) => {
                    eprintln!("  mirror {mirror} failed: {e}");
                    last_error = Some(e);
                }
            }
        }

        Err(last_error.unwrap_or_else(|| anyhow::anyhow!("all mirrors failed")))
    }

    /// Download a file from a URL to a local path with a progress bar.
    #[allow(clippy::unwrap_used)]
    async fn download_from_url(
        &self,
        client: &reqwest::Client,
        url: &str,
        dest: &PathBuf,
    ) -> Result<()> {
        let response = client.get(url).send().await?.error_for_status()?;
        let total_size = response.content_length().unwrap_or(0);

        let pb = ProgressBar::new(total_size);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("  {bar:40.cyan/blue} {bytes}/{total_bytes} ({percent}%) {binary_bytes_per_sec} eta {eta}")
                .unwrap()
                .progress_chars("=>-"),
        );

        let temp_path = dest.with_extension("tmp");
        let mut file = fs::File::create(&temp_path).await?;
        let mut downloaded: u64 = 0;
        let mut stream = response.bytes_stream();

        while let Some(chunk_result) = stream.next().await {
            let chunk = chunk_result?;
            downloaded += chunk.len() as u64;
            file.write_all(&chunk).await?;
            pb.set_position(downloaded);
        }

        pb.finish_and_clear();
        fs::rename(&temp_path, dest).await?;

        Ok(())
    }

    /// Ensure a model is present, downloading it if necessary.
    pub async fn ensure_model(&self, model_name: &str) -> Result<PathBuf> {
        if self.model_exists(model_name) {
            return Ok(self.get_model_path(model_name));
        }
        self.download_model(model_name).await
    }

    /// Download all models in the known list.
    pub async fn download_all(&self) -> Result<Vec<PathBuf>> {
        let mut paths = Vec::new();
        for (name, _) in MODEL_LIST {
            let path = self.download_model(name).await?;
            paths.push(path);
        }
        Ok(paths)
    }

    /// Remove a single model file from the cache.
    pub fn remove_model(&self, model_name: &str) -> Result<()> {
        let path = self.get_model_path(model_name);
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        Ok(())
    }

    /// Remove all downloaded models from the cache directory.
    pub fn clean(&self) -> Result<usize> {
        let mut count = 0;
        for (name, _, exists) in self.list_models() {
            if exists {
                self.remove_model(&name)?;
                count += 1;
            }
        }
        Ok(count)
    }
}

impl Default for ModelManager {
    fn default() -> Self {
        Self::new().unwrap_or_else(|_| Self {
            cache_dir: PathBuf::from("/tmp/qmd_models/models"),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::unwrap_used)]
    fn test_model_list() {
        let manager = ModelManager::new().unwrap();
        let models = manager.list_models();
        assert!(!models.is_empty());
        assert_eq!(models[0].0, "embeddinggemma-300M-Q8_0.gguf");
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn test_model_path() {
        let manager = ModelManager::new().unwrap();
        let path = manager.get_model_path("test.gguf");
        assert!(path.to_string_lossy().contains("test.gguf"));
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn test_models_dir_uses_xdg_path() {
        let manager = ModelManager::new().unwrap();
        let expected = crate::config::model_cache_path().unwrap();
        assert_eq!(manager.models_dir(), &expected);
        assert!(
            !manager
                .models_dir()
                .to_string_lossy()
                .contains("Library/Caches")
        );
    }
}
