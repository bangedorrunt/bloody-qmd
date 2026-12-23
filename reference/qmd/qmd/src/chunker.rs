// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

use std::path::Path;

/// Default chunk size in tokens.
const DEFAULT_CHUNK_SIZE: usize = 900;
/// Default overlap between chunks in tokens.
const DEFAULT_OVERLAP: usize = 135;

/// A single chunk of a document produced by the chunking algorithm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Chunk {
    /// The chunk text content.
    pub content: String,
    /// Starting line number (1-indexed).
    pub start_line: usize,
    /// Ending line number (exclusive).
    pub end_line: usize,
    /// Hierarchical title path (e.g. `"filename > Section"`).
    pub title_path: String,
    /// The original file path this chunk was extracted from.
    pub file_path: String,
}

/// Simple token-count-based chunker with configurable overlap.
#[derive(Debug, Clone, Copy)]
pub struct SmartChunker {
    /// Maximum tokens per chunk.
    max_tokens: usize,
    /// Overlap token count between consecutive chunks.
    overlap: usize,
}

impl SmartChunker {
    /// Create a new `SmartChunker` with explicit parameters.
    pub const fn new(max_tokens: usize, overlap: usize) -> Self {
        Self {
            max_tokens,
            overlap,
        }
    }

    /// Create a `SmartChunker` with default parameters (900/135).
    #[must_use]
    pub const fn default_config() -> Self {
        Self::new(DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
    }

    /// Chunk a file read from disk, extracting a title path automatically.
    #[must_use]
    pub fn chunk_file(&self, file_path: &Path, content: &str) -> Vec<Chunk> {
        let file_path_str = file_path.to_string_lossy().to_string();
        let title_path = Self::extract_title_path(content, &file_path_str);
        self.chunk_content(content, &file_path_str, &title_path)
    }

    /// Extract a hierarchical title path from the first heading in content.
    fn extract_title_path(content: &str, file_path: &str) -> String {
        let file_name = Path::new(file_path).file_stem().map_or_else(
            || "Unknown".to_string(),
            |s| s.to_string_lossy().to_string(),
        );

        for line in content.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("# ") {
                return format!("{} > {}", file_name, trimmed.trim_start_matches('#').trim());
            }
        }

        file_name
    }

    /// Chunk raw content, returning a list of chunks.
    #[must_use]
    pub fn chunk_content(&self, content: &str, file_path: &str, title_path: &str) -> Vec<Chunk> {
        let lines: Vec<&str> = content.lines().collect();
        if lines.is_empty() {
            return Vec::new();
        }

        let mut chunks = Vec::new();
        let mut start = 0;

        while start < lines.len() {
            let mut end = start;
            let mut token_count = 0;

            while end < lines.len() && token_count < self.max_tokens {
                token_count += Self::estimate_tokens(lines[end]);
                end += 1;
            }

            if end > start {
                let chunk_lines: Vec<&str> = lines[start..end].to_vec();
                chunks.push(Chunk {
                    content: chunk_lines.join("\n"),
                    start_line: start + 1,
                    end_line: end,
                    title_path: title_path.to_string(),
                    file_path: file_path.to_string(),
                });
            }

            let overlap_tokens = self.overlap;
            let mut overlap_count = 0;
            let mut new_start = start;

            for i in (start..end).rev() {
                overlap_count += Self::estimate_tokens(lines[i]);
                new_start = i;
                if overlap_count >= overlap_tokens {
                    break;
                }
            }

            if new_start == start {
                // Guarantee forward progress: advance at least one line, and
                // allow reaching lines.len() so the outer `while start < len`
                // terminates (capping at len-1 pins start at the last line
                // forever — the 2026-07 OOM/hang in test_chunk_content).
                new_start = (start + 1).min(lines.len());
            }

            start = new_start;
        }

        chunks
    }

    /// Estimate token count from character count (chars / 4).
    fn estimate_tokens(text: &str) -> usize {
        text.chars().count() / 4
    }

    /// Find logical split points (heading boundaries) in the content.
    #[must_use]
    pub fn find_split_points(&self, content: &str) -> Vec<usize> {
        let mut points = Vec::new();
        let lines: Vec<&str> = content.lines().collect();

        for (i, line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if i > 0
                && (trimmed.starts_with("# ")
                    || trimmed.starts_with("## ")
                    || trimmed.starts_with("### "))
            {
                points.push(i);
            }
        }

        points.dedup();
        points
    }
}

impl Default for SmartChunker {
    fn default() -> Self {
        Self::new(DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_estimate_tokens() {
        assert_eq!(SmartChunker::estimate_tokens("hello world"), 2);
    }

    #[test]
    fn test_chunk_content() {
        let chunker = SmartChunker::new(10, 3);
        let content = "line1\nline2\nline3\nline4\nline5";
        let chunks = chunker.chunk_content(content, "test.md", "Test");
        assert!(!chunks.is_empty());
    }
}
