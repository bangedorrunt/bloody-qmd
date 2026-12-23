// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

//! QMD — Query Markdown Documents.
//!
//! Local search engine for markdown files combining full-text search (BM25),
//! vector semantic search, and LLM-powered query expansion.
//!
//! # Architecture
//!
//! | Layer | Modules |
//! |-------|---------|
//! | **Foundation** | [`config`] · [`error`] · [`path`] |
//! | **Data**       | [`document`] · [`collections`] · [`store`] |
//! | **ML**         | [`model`] · [`embed`] · [`generate`] · [`rerank`] |
//! | **Search**     | [`search`] · [`chunk`] |
//!
//! # Quick start
//!
//! ```rust,no_run
//! use qmd::Store;
//! use qmd::embed::EmbeddingEngine;
//!
//! let store = Store::new()?;
//! let results = store.search_fts("rust ownership", 10, None)?;
//!
//! let mut engine = EmbeddingEngine::load_default()?;
//! let emb = engine.embed_query("how does borrowing work?")?;
//! let vec_results = store.search_vec(&emb, 10, None)?;
//! # Ok::<(), qmd::Error>(())
//! ```

pub mod chunk;
/// Legacy smart chunker (simple token-count-based).
pub mod chunker;
pub mod collections;
pub mod config;
pub mod doctor;
pub mod document;
pub mod embed;
pub mod error;
pub mod formatter;
pub mod generate;
pub mod hardware;
pub mod ingest;
pub mod model;
/// Remote LLM engine drivers and model file management.
pub mod models;
pub mod path;
pub mod rerank;
pub mod search;
pub mod store;

pub use chunker::{Chunk, SmartChunker};
pub use collections::ConfigManager;
pub use document::{Document, SearchResult, SearchSource};
pub use error::{Error, Result};
pub use formatter::Format;
pub use generate::QueryExpander;
pub use models::ModelManager;
pub use models::{InferenceEngine, LlmDriver, RemoteDriver};
pub use search::{Query, QueryType};
pub use store::Store;
