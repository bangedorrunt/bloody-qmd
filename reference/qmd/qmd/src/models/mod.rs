// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

/// Remote LLM driver implementations (OpenAI-compatible API).
pub mod engine;
/// Model file download and cache management.
pub mod manager;

pub use engine::{InferenceEngine, LlmDriver, RemoteDriver};
pub use manager::ModelManager;
