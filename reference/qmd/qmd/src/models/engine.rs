// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

use anyhow::Result;

use crate::generate::QueryExpander;
use crate::search::Query;

/// Trait for LLM drivers that provide embedding and text completion.
pub trait LlmDriver: Send + Sync {
    /// Generate an embedding vector for the given text.
    fn embed(&self, text: &str) -> Result<Vec<f32>>;
    /// Complete a prompt, returning the generated text.
    fn complete(&self, prompt: &str) -> Result<String>;
    /// Return a human-readable driver name.
    fn driver_name(&self) -> &'static str;
}

/// OpenAI-compatible HTTP API driver.
#[derive(Debug)]
pub struct RemoteDriver {
    /// Shared HTTP client with timeout.
    client: reqwest::blocking::Client,
    /// Base URL for the API (e.g. `http://localhost:1234/v1`).
    base_url: String,
    /// Optional API key for authentication.
    api_key: Option<String>,
    /// Model identifier sent in requests.
    model: String,
}

impl RemoteDriver {
    /// Create a new `RemoteDriver` with explicit parameters.
    pub fn new(base_url: String, api_key: Option<String>, model: String) -> Result<Self> {
        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_mins(2))
            .build()?;

        Ok(Self {
            client,
            base_url,
            api_key,
            model,
        })
    }

    /// Create a driver configured for Ollama.
    pub fn ollama(base_url: &str, model: &str) -> Result<Self> {
        Self::new(base_url.to_string(), None, model.to_string())
    }

    /// Create a driver configured for OpenAI-compatible APIs.
    pub fn openai(base_url: &str, api_key: &str, model: &str) -> Result<Self> {
        Self::new(
            base_url.to_string(),
            Some(api_key.to_string()),
            model.to_string(),
        )
    }
}

impl LlmDriver for RemoteDriver {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        #[derive(serde::Serialize)]
        struct EmbedRequest<'a> {
            model: &'a str,
            input: &'a str,
        }

        let url = format!("{}/embeddings", self.base_url);

        let mut request = self.client.post(&url);

        if let Some(ref key) = self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }

        let response = request
            .json(&EmbedRequest {
                model: &self.model,
                input: text,
            })
            .send()?
            .json::<serde_json::Value>()?;

        #[allow(clippy::cast_possible_truncation)]
        let embedding = response["data"][0]["embedding"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("no embedding in response"))?
            .iter()
            .map(|v| v.as_f64().unwrap_or(0.0) as f32)
            .collect();

        Ok(embedding)
    }

    fn complete(&self, prompt: &str) -> Result<String> {
        #[derive(serde::Serialize)]
        struct Message {
            role: String,
            content: String,
        }

        #[derive(serde::Serialize)]
        struct ChatRequest<'a> {
            model: &'a str,
            messages: Vec<Message>,
        }

        let url = format!("{}/chat/completions", self.base_url);

        let mut request = self.client.post(&url);

        if let Some(ref key) = self.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }

        let response = request
            .json(&ChatRequest {
                model: &self.model,
                messages: vec![Message {
                    role: "user".to_string(),
                    content: prompt.to_string(),
                }],
            })
            .send()?
            .json::<serde_json::Value>()?;

        let content = response["choices"][0]["message"]["content"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("no content in response"))?;

        Ok(content.to_string())
    }

    fn driver_name(&self) -> &'static str {
        "remote-api"
    }
}

/// Aggregate LLM engine type that dispatches to a concrete driver.
#[derive(Debug)]
#[non_exhaustive]
pub enum InferenceEngine {
    /// Remote HTTP API driver.
    Remote(RemoteDriver),
}

impl InferenceEngine {
    /// Create a remote engine with the given URL, optional API key, and model name.
    pub fn remote(base_url: &str, api_key: Option<&str>, model: &str) -> Result<Self> {
        Ok(Self::Remote(RemoteDriver::new(
            base_url.to_string(),
            api_key.map(ToString::to_string),
            model.to_string(),
        )?))
    }

    /// Create an engine configured for Ollama.
    pub fn ollama(base_url: &str, model: &str) -> Result<Self> {
        Ok(Self::Remote(RemoteDriver::ollama(base_url, model)?))
    }

    /// Create an engine configured for OpenAI-compatible APIs.
    pub fn openai(base_url: &str, api_key: &str, model: &str) -> Result<Self> {
        Ok(Self::Remote(RemoteDriver::openai(
            base_url, api_key, model,
        )?))
    }
}

impl LlmDriver for InferenceEngine {
    fn embed(&self, text: &str) -> Result<Vec<f32>> {
        match self {
            Self::Remote(d) => d.embed(text),
        }
    }

    fn complete(&self, prompt: &str) -> Result<String> {
        match self {
            Self::Remote(d) => d.complete(prompt),
        }
    }

    fn driver_name(&self) -> &'static str {
        match self {
            Self::Remote(d) => d.driver_name(),
        }
    }
}

// ─── QueryExpander impl ───────────────────────────────────────────────────────

/// Builds the LLM expansion prompt identical to [`GenerationEngine`].
fn build_expansion_prompt(query: &str) -> String {
    format!(
        "Expand this search query into different forms for retrieval.\n\
         Output format (one per line):\n\
         lex: keyword terms for BM25 search\n\
         vec: semantic query for vector search\n\
         hyde: hypothetical document that would answer the query\n\n\
         Query: {query}\n"
    )
}

impl QueryExpander for RemoteDriver {
    fn expand_query(&self, query: &str, include_lexical: bool) -> crate::error::Result<Vec<Query>> {
        let prompt = build_expansion_prompt(query);
        let text = self
            .complete(&prompt)
            .map_err(|e| crate::error::Error::Model(e.to_string()))?;
        let mut queries = Query::from_llm_output(&text, query);
        if !include_lexical {
            queries.retain(|q| q.kind != crate::search::QueryType::Lex);
        }
        Ok(queries)
    }
}

impl QueryExpander for InferenceEngine {
    fn expand_query(&self, query: &str, include_lexical: bool) -> crate::error::Result<Vec<Query>> {
        match self {
            Self::Remote(d) => d.expand_query(query, include_lexical),
        }
    }
}
