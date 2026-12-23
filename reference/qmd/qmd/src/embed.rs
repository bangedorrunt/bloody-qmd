// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

//! Embedding engine for generating document vectors.

use std::path::Path;
use std::sync::Arc;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;

use crate::chunk::Tokenizer;
use crate::error::{Error, Result};
use crate::model;

/// Embedding engine backed by a GGUF model.
pub struct EmbeddingEngine {
    /// Llama backend handle.
    backend: &'static LlamaBackend,
    /// Loaded GGUF model.
    model: Arc<LlamaModel>,
    /// Embedding dimensionality (populated after first call).
    dims: Option<usize>,
}

impl std::fmt::Debug for EmbeddingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EmbeddingEngine")
            .field("dims", &self.dims)
            .finish_non_exhaustive()
    }
}

impl EmbeddingEngine {
    /// Load a model from a file path.
    ///
    /// # Errors
    ///
    /// Returns an error if the GGUF model cannot be loaded.
    pub fn new(path: &Path) -> Result<Self> {
        let loaded = model::load_gguf(path)?;
        Ok(Self {
            backend: loaded.backend,
            model: loaded.model,
            dims: None,
        })
    }

    /// Load the default embedding model from cache (reused across calls).
    ///
    /// Supports `QMD_EMBED_MODEL` env var to override the model filename.
    ///
    /// # Errors
    ///
    /// Returns an error if the model path cannot be resolved or the model fails to load.
    pub fn load_default() -> Result<Self> {
        let model_name =
            std::env::var("QMD_EMBED_MODEL").unwrap_or_else(|_| model::EMBED.filename.to_string());
        let loaded = if model_name == model::EMBED.filename {
            model::get_cached_embed()?
        } else {
            let override_path = model::get_path(&model_name)?;
            model::load_gguf_cached(&override_path)?
        };
        Ok(Self {
            backend: loaded.backend,
            model: loaded.model,
            dims: None,
        })
    }

    /// Embed a document with an optional title.
    ///
    /// # Errors
    ///
    /// Returns an error if tokenization or inference fails.
    pub fn embed_document(&mut self, text: &str, title: Option<&str>) -> Result<Vec<f32>> {
        self.embed_formatted(&fmt_document(text, title))
    }

    /// Embed a search query.
    ///
    /// # Errors
    ///
    /// Returns an error if tokenization or inference fails.
    pub fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        self.embed_formatted(&fmt_query(query))
    }

    /// Embedding dimensionality (available after the first call).
    #[must_use]
    pub const fn dims(&self) -> Option<usize> {
        self.dims
    }

    /// Embed pre-formatted text.
    fn embed_formatted(&mut self, text: &str) -> Result<Vec<f32>> {
        // llama-cpp-2 0.1.158 moved tokenization onto `LlamaVocab::tokenize`, which
        // takes `add_special`/`parse_special` as plain bools. The old
        // `str_to_token(_, AddBos::Always)` hardcoded parse_special = true, so both
        // are `true` here to keep tokenization byte-identical.
        let mut tokens = self.model.vocab().tokenize(text.as_bytes(), true, true);

        if tokens.is_empty() {
            return Err(Error::Model("empty token sequence".into()));
        }

        // Determine max tokens based on model limits and hardware capacity.
        let model_limit = self.model.n_ctx_train();
        let hardware_limit = Self::hardware_safe_ctx();

        // Final limit is min(model, hardware) unless overridden by environment.
        let max_tokens = std::env::var("QMD_MAX_TOKENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| {
                // If model says 0 (unknown), assume a safe default like 2048.
                if model_limit > 0 {
                    model_limit.min(hardware_limit)
                } else {
                    2048.min(hardware_limit)
                }
            });

        if tokens.len() > max_tokens as usize {
            tokens.truncate(max_tokens as usize);
        }

        let n_ctx = (tokens.len() + 64).max(512);
        #[allow(clippy::cast_possible_truncation)]
        let ctx_params = LlamaContextParams::default()
            .with_embeddings(true)
            .with_n_ctx(std::num::NonZero::new(n_ctx as u32))
            .with_n_batch(n_ctx as u32)
            .with_n_ubatch(n_ctx as u32);

        let mut ctx = self
            .model
            .new_context(self.backend, ctx_params)
            .map_err(|e| Error::Model(format!("Failed to create context: {e}")))?;

        let mut batch = LlamaBatch::new(tokens.len(), 1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        for (i, token) in tokens.iter().enumerate() {
            batch
                .add(*token, i as i32, &[0], i == tokens.len() - 1)
                .map_err(|e| Error::Model(format!("batch: {e}")))?;
        }

        ctx.decode(&mut batch)
            .map_err(|e| Error::Model(format!("decode: {e}")))?;

        let emb = ctx
            .embeddings_seq_ith(0)
            .map_err(|e| Error::Model(format!("embeddings: {e}")))?;

        if self.dims.is_none() {
            self.dims = Some(emb.len());
        }

        Ok(emb.to_vec())
    }

    /// Estimate a safe context size for current hardware (attention matrix <= 10% RAM).
    fn hardware_safe_ctx() -> u32 {
        let mem = crate::hardware::total_memory();
        // ctx^2 * 4 bytes <= mem * 0.1
        // ctx <= sqrt(mem * 0.025)
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let ctx = (mem as f64 * 0.025).sqrt() as u32;
        ctx
    }
}

impl Tokenizer for EmbeddingEngine {
    fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self
            .model
            .vocab()
            .tokenize(text.as_bytes(), false, true)
            .len())
    }
}

/// Cosine similarity between two vectors.
#[must_use]
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na * nb)
}

/// Format document text for embedding (nomic-style prefix).
pub(crate) fn fmt_document(text: &str, title: Option<&str>) -> String {
    let t = title.unwrap_or("none");
    format!("title: {t} | text: {text}")
}

/// Format a query for embedding.
pub(crate) fn fmt_query(query: &str) -> String {
    format!("task: search result | query: {query}")
}

#[cfg(test)]
mod llama_0158_witness {
    use super::*;

    /// Proves the 0.1.158 migration actually tokenizes against a real GGUF, rather
    /// than merely compiling. `tokenize` is infallible in the new API, so a wrong
    /// `parse_special` or a mis-mapped `add_special` would show up as plausible but
    /// wrong counts — the compiler cannot catch that class.
    #[test]
    #[ignore]
    fn tokenizes_against_the_real_embedding_model() {
        let dir =
            std::path::PathBuf::from(std::env::var("HOME").expect("HOME") + "/.cache/qmd/models");
        let model_path = dir.join("embeddinggemma-300M-Q8_0.gguf");
        assert!(model_path.exists(), "no model at {}", model_path.display());
        let mut engine = EmbeddingEngine::new(&model_path).expect("load model");

        for text in ["hello world", "the quick brown fox", ""] {
            let n = engine.count_tokens(text).expect("count");
            println!("count_tokens({text:?}) = {n}");
        }

        // The engine returns raw (unnormalized) vectors; cosine similarity normalizes
        // downstream, so asserting a unit norm here would be asserting someone else's
        // contract. What matters is that every component is finite and not all zero.
        let v = engine.embed_query("hello world").expect("embed");
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        println!("embed dim={} l2={norm:.4}", v.len());
        assert!(!v.is_empty(), "empty embedding");
        assert!(v.iter().all(|x| x.is_finite()), "non-finite component");
        assert!(norm > 0.0, "all-zero embedding");
    }
}
