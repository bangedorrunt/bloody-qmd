// governed-by: docs/decisions/0001-mirror-tobi-qmd-100-percent-feature-parity.md

//! Smart document chunking for embedding pipelines.
//!
//! Splits documents into overlapping chunks using scored break points,
//! code fence protection, and distance decay — ensuring chunks never
//! split inside fenced code blocks and preferring structural boundaries.
//!
//! # Algorithm
//!
//! 1. Pre-scan the document for all break points (headings, blank lines,
//!    list items, sentences, etc.) and code fence ranges.
//! 2. For each chunk boundary, find the best break point within a search
//!    window using a score × proximity formula.
//! 3. Reject any break point that falls inside a fenced code block.
//!
//! # Examples
//!
//! ```rust,no_run
//! use qmd::chunk::Chunker;
//!
//! let chunks = Chunker::default().split_chars("some long document...");
//! // or with a tokenizer:
//! // let chunks = Chunker::default().split(&engine, "some long document...")?;
//! ```

use crate::error::Result;

/// Default chunk size in tokens.
pub const DEFAULT_CHUNK_TOKENS: usize = 800;

/// Default overlap in tokens (~15 % of chunk size).
pub const DEFAULT_OVERLAP_TOKENS: usize = DEFAULT_CHUNK_TOKENS * 15 / 100;

/// Maximum number of chunks embedded per document to bound worst-case files.
pub const MAX_CHUNKS_PER_DOC: usize = 256;

/// Chars-per-token estimate (prose ≈ 4, code ≈ 2, mixed ≈ 3).
const CHARS_PER_TOKEN: usize = 4;

/// Max character budget for frontmatter summary / folder context in chunk prefixes.
const MAX_PREFIX_FIELD_CHARS: usize = 200;

/// Snap `idx` down to the nearest UTF-8 character boundary within `s`.
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Snap `idx` up to the nearest UTF-8 character boundary within `s`.
fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Truncate `s` to at most `max_chars` Unicode scalar values.
fn truncate_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let keep = max_chars.saturating_sub(3);
    let mut out: String = trimmed.chars().take(keep).collect();
    out.push_str("...");
    out
}

/// A text chunk produced by [`Chunker`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Chunk {
    /// Chunk text.
    pub text: String,
    /// Byte offset in the source document. Use [`Chunk::char_offset`] for char offsets.
    pub pos: usize,
    /// Token count (`Some` when produced by token-aware chunking).
    pub token_count: Option<usize>,
}

impl Chunk {
    /// Convert this chunk's byte offset into a Unicode scalar (`char`) offset in `content`.
    #[must_use]
    pub fn char_offset(&self, content: &str) -> usize {
        let clamped = floor_char_boundary(content, self.pos.min(content.len()));
        content[..clamped].chars().count()
    }
}

/// Structural metadata attached to chunks for deterministic contextual retrieval.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct DocumentContext<'a> {
    /// Collection name (empty if unknown).
    pub collection: &'a str,
    /// Collection-relative file path.
    pub path: &'a str,
    /// Document title (falls back to path when empty).
    pub title: &'a str,
    /// Optional collection or folder context description from `collections.yml`.
    pub folder_context: Option<&'a str>,
}

impl<'a> DocumentContext<'a> {
    /// Construct deterministic structural context for a document.
    #[must_use]
    pub const fn new(
        collection: &'a str,
        path: &'a str,
        title: &'a str,
        folder_context: Option<&'a str>,
    ) -> Self {
        Self {
            collection,
            path,
            title,
            folder_context,
        }
    }
}

/// A document chunk paired with its deterministic contextual embedding payload.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreparedChunk {
    /// 0-based chunk sequence index within the document.
    pub seq: usize,
    /// Unicode scalar (`char`) offset of the chunk start in the source document.
    pub char_pos: usize,
    /// Contextual title passed to `EmbeddingEngine::embed_document`.
    pub embed_title: String,
    /// Contextual text passed to `EmbeddingEngine::embed_document`.
    pub embed_text: String,
}

/// Trait for token counting, decoupling chunking from a specific model.
pub trait Tokenizer {
    /// Count tokens in `text`.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer fails to process the input.
    fn count_tokens(&self, text: &str) -> Result<usize>;
}

/// Configurable document chunker.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Chunker {
    /// Max tokens per chunk.
    pub max_tokens: usize,
    /// Overlap in tokens.
    pub overlap_tokens: usize,
}

impl Default for Chunker {
    fn default() -> Self {
        Self {
            max_tokens: DEFAULT_CHUNK_TOKENS,
            overlap_tokens: DEFAULT_OVERLAP_TOKENS,
        }
    }
}

impl Chunker {
    /// Create a chunker with custom token limits.
    #[must_use]
    pub const fn new(max_tokens: usize, overlap_tokens: usize) -> Self {
        Self {
            max_tokens,
            overlap_tokens,
        }
    }

    /// Split a document into token-aware chunks.
    ///
    /// Uses the same scored-break-point algorithm as [`split_chars`](Self::split_chars),
    /// but verifies each chunk against the tokenizer and re-splits oversized
    /// chunks with a tighter character budget.
    ///
    /// # Errors
    ///
    /// Returns an error if the tokenizer fails to count tokens.
    pub fn split(&self, tok: &impl Tokenizer, content: &str) -> Result<Vec<Chunk>> {
        let total = tok.count_tokens(content)?;
        if total <= self.max_tokens {
            return Ok(vec![Chunk {
                text: content.to_string(),
                pos: 0,
                token_count: Some(total),
            }]);
        }

        // First pass: character-based smart chunking.
        let char_chunks = self.split_chars(content);

        // Second pass: verify token counts, re-split oversized chunks.
        let mut result = Vec::with_capacity(char_chunks.len());
        for chunk in char_chunks {
            let tokens = tok.count_tokens(&chunk.text)?;
            if tokens <= self.max_tokens {
                result.push(Chunk {
                    token_count: Some(tokens),
                    ..chunk
                });
            } else {
                // Re-split with tighter budget based on actual chars/token ratio.
                #[allow(
                    clippy::cast_precision_loss,
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let safe_chars = {
                    let ratio = chunk.text.len() as f64 / tokens as f64;
                    (self.max_tokens as f64 * ratio * 0.95) as usize
                };
                let sub = Self::new(safe_chars / CHARS_PER_TOKEN, self.overlap_tokens / 2);
                for sc in sub.split_chars(&chunk.text) {
                    let t = tok.count_tokens(&sc.text)?;
                    result.push(Chunk {
                        text: sc.text,
                        pos: chunk.pos + sc.pos,
                        token_count: Some(t),
                    });
                }
            }
        }
        Ok(result)
    }

    /// Split a document using smart character-based heuristics.
    ///
    /// Uses scored break points with code fence protection.
    #[must_use]
    pub fn split_chars(&self, content: &str) -> Vec<Chunk> {
        let max_chars = self.max_tokens * CHARS_PER_TOKEN;
        let overlap_chars = self.overlap_tokens * CHARS_PER_TOKEN;
        let window_chars = self.max_tokens; // ~25 % of max_chars

        if content.len() <= max_chars {
            return vec![Chunk {
                text: content.to_string(),
                pos: 0,
                token_count: None,
            }];
        }

        // Pre-scan once for the whole document.
        let breaks = scan_break_points(content);
        let fences = scan_code_fences(content);

        let mut chunks = Vec::new();
        let mut pos = 0;

        while pos < content.len() {
            let target_end =
                floor_char_boundary(content, pos.saturating_add(max_chars).min(content.len()));
            let mut end = target_end;

            // Find best scored break point (only if not at document end).
            if end < content.len()
                && let Some(bp) = find_best_cutoff(&breaks, target_end, window_chars, &fences)
                && bp > pos
                && bp <= target_end
                && content.is_char_boundary(bp)
            {
                end = bp;
            }

            // Guarantee forward progress on a valid UTF-8 boundary.
            if end <= pos || !content.is_char_boundary(end) {
                let fallback = ceil_char_boundary(
                    content,
                    pos.saturating_add(max_chars.max(1)).min(content.len()),
                );
                end = if fallback > pos {
                    fallback
                } else {
                    ceil_char_boundary(content, pos + 1)
                };
            }

            chunks.push(Chunk {
                text: content[pos..end].to_string(),
                pos,
                token_count: None,
            });

            if end >= content.len() {
                break;
            }

            // Advance with overlap on a valid UTF-8 boundary.
            let next = floor_char_boundary(content, end.saturating_sub(overlap_chars));
            pos = if chunks.last().is_some_and(|c| next <= c.pos) {
                end // prevent infinite loop
            } else {
                next
            };
        }

        chunks
    }
}

/// A scored position where the document *may* be cut.
#[derive(Debug, Clone, Copy)]
struct BreakPoint {
    /// Byte offset in the document (cut happens *before* this position).
    pos: usize,
    /// Base score — higher means better cut point.
    score: u32,
}

/// Ranked break-point patterns (descending importance).
const PATTERNS: &[(&str, u32)] = &[
    ("\n# ", 100),   // H1
    ("\n## ", 90),   // H2
    ("\n### ", 85),  // H3
    ("\n#### ", 80), // H4
    ("\n```", 75),   // Code fence boundary
    ("\n---", 70),   // Horizontal rule / front-matter
    ("\n\n", 60),    // Blank line (paragraph break)
    ("\n- ", 45),    // Unordered list item
    ("\n* ", 45),    // Unordered list item (alt)
    ("\n1. ", 45),   // Ordered list item
    (". ", 30),      // Sentence end
    (".\n", 30),     // Sentence end at EOL
    ("? ", 25),      // Question
    ("! ", 25),      // Exclamation
    ("\n", 10),      // Any line break
];

/// Scan the entire document for break points, returning them sorted by position.
fn scan_break_points(content: &str) -> Vec<BreakPoint> {
    let mut points = Vec::new();
    for &(pat, score) in PATTERNS {
        let mut start = 0;
        while let Some(idx) = content[start..].find(pat) {
            let abs = start + idx;
            // Cut position is right after the pattern for line-oriented patterns,
            // or at the pattern start for inline sentence breaks.
            let cut = if pat.starts_with('\n') {
                abs + 1 // cut at the start of the new structural element
            } else {
                abs + pat.len() // cut after ". " etc.
            };
            if cut > 0 && cut < content.len() {
                points.push(BreakPoint { pos: cut, score });
            }
            start = abs + pat.len().max(1);
        }
    }
    points.sort_by_key(|bp| bp.pos);
    points.dedup_by_key(|bp| bp.pos);
    points
}

/// A byte range [start, end) inside a fenced code block.
#[derive(Debug, Clone, Copy)]
struct FenceRange {
    /// Start of the opening fence line.
    start: usize,
    /// End of the closing fence line (exclusive).
    end: usize,
}

/// Scan for fenced code blocks (triple-backtick or triple-tilde).
fn scan_code_fences(content: &str) -> Vec<FenceRange> {
    let mut ranges = Vec::new();
    let mut open: Option<usize> = None;

    for (idx, line) in content.split('\n').scan(0usize, |pos, line| {
        let start = *pos;
        *pos += line.len() + 1; // +1 for the '\n'
        Some((start, line))
    }) {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            if let Some(start) = open {
                ranges.push(FenceRange {
                    start,
                    end: idx + line.len(),
                });
                open = None;
            } else {
                open = Some(idx);
            }
        }
    }
    ranges
}

/// Check if a position falls inside any fenced code block.
fn inside_fence(pos: usize, fences: &[FenceRange]) -> bool {
    fences.iter().any(|f| pos > f.start && pos < f.end)
}

/// Find the best break point near `target` within `±window` chars.
///
/// Uses `score × proximity` ranking and rejects points inside code fences.
fn find_best_cutoff(
    breaks: &[BreakPoint],
    target: usize,
    window: usize,
    fences: &[FenceRange],
) -> Option<usize> {
    let lo = target.saturating_sub(window);
    let hi = target + window / 4; // asymmetric: prefer cutting early

    breaks
        .iter()
        .filter(|bp| bp.pos >= lo && bp.pos <= hi)
        .filter(|bp| !inside_fence(bp.pos, fences))
        .max_by(|a, b| {
            let sa = weighted_score(a, target, window);
            let sb = weighted_score(b, target, window);
            sa.total_cmp(&sb)
        })
        .map(|bp| bp.pos)
}

/// Score a break point factoring in distance decay from `target`.
///
/// `weighted = base_score × (1 - (distance / window)²)`
#[allow(clippy::cast_precision_loss)]
fn weighted_score(bp: &BreakPoint, target: usize, window: usize) -> f64 {
    let dist = bp.pos.abs_diff(target) as f64;
    let w = window as f64;
    let ratio = dist / w;
    let proximity = ratio.mul_add(-ratio, 1.0).max(0.0);
    f64::from(bp.score) * proximity
}

/// Extract a compact frontmatter summary (`description` or `summary`) if present.
fn extract_frontmatter_description(body: &str) -> Option<String> {
    let fm = crate::ingest::frontmatter_block(body)?;
    for key in ["description", "summary"] {
        if let Some(raw) = crate::ingest::frontmatter_field(fm, key) {
            let cleaned = raw
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if !cleaned.is_empty() {
                return Some(truncate_chars(&cleaned, MAX_PREFIX_FIELD_CHARS));
            }
        }
    }
    None
}

/// Parse a markdown ATX heading (`# ` .. `###### `), returning level and cleaned title.
fn parse_atx_heading(line: &str) -> Option<(u8, String)> {
    let trimmed_start = line.trim_start_matches([' ', '\t']);
    let hashes = trimmed_start.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let after_hashes = &trimmed_start[hashes..];
    if !after_hashes.starts_with([' ', '\t']) {
        return None;
    }
    let mut text = after_hashes.trim();
    // Strip optional closing ATX hashes (`## Title ##`) while keeping `## C#`.
    let without_trailing_hashes = text.trim_end_matches('#');
    if without_trailing_hashes.len() < text.len()
        && (without_trailing_hashes.is_empty() || without_trailing_hashes.ends_with([' ', '\t']))
    {
        text = without_trailing_hashes.trim();
    }
    if text.is_empty() {
        return None;
    }
    u8::try_from(hashes).ok().map(|lvl| (lvl, text.to_string()))
}

/// Return the hierarchical ATX heading breadcrumb active at `byte_offset` in `body`.
#[must_use]
pub fn heading_path_at(body: &str, byte_offset: usize) -> Vec<String> {
    let mut stack: Vec<(u8, String)> = Vec::new();
    let mut offset = 0usize;
    let mut in_frontmatter = false;
    let mut active_fence: Option<&str> = None;

    for (line_idx, raw_line) in body.split_inclusive('\n').enumerate() {
        if offset > byte_offset {
            break;
        }
        let line = raw_line.trim_end_matches(['\r', '\n']);
        let trimmed = line.trim();

        if line_idx == 0 && trimmed == "---" {
            in_frontmatter = true;
            offset += raw_line.len();
            continue;
        }
        if in_frontmatter {
            if trimmed.len() >= 3 && trimmed.chars().all(|c| c == '-') {
                in_frontmatter = false;
            }
            offset += raw_line.len();
            continue;
        }

        if let Some(fence) = active_fence {
            if trimmed.starts_with(fence) {
                active_fence = None;
            }
            offset += raw_line.len();
            continue;
        }
        if trimmed.starts_with("```") {
            active_fence = Some("```");
            offset += raw_line.len();
            continue;
        }
        if trimmed.starts_with("~~~") {
            active_fence = Some("~~~");
            offset += raw_line.len();
            continue;
        }

        if let Some((level, heading)) = parse_atx_heading(line) {
            while stack.last().is_some_and(|(l, _)| *l >= level) {
                stack.pop();
            }
            stack.push((level, heading));
        }

        offset += raw_line.len();
    }

    stack.into_iter().map(|(_, title)| title).collect()
}

/// Split `body` into UTF-8-safe chunks and prepend deterministic structural context.
///
/// Chunks are capped at [`MAX_CHUNKS_PER_DOC`] to bound outlier large files.
#[must_use]
pub fn prepare_document_chunks(
    chunker: &Chunker,
    ctx: &DocumentContext<'_>,
    body: &str,
) -> Vec<PreparedChunk> {
    let doc_title = if ctx.title.trim().is_empty() {
        ctx.path
    } else {
        ctx.title.trim()
    };
    let base_title = if ctx.collection.is_empty() {
        doc_title.to_string()
    } else {
        format!("[{}] {doc_title}", ctx.collection)
    };
    let folder_ctx = ctx
        .folder_context
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| truncate_chars(s, MAX_PREFIX_FIELD_CHARS));
    let summary = extract_frontmatter_description(body);

    chunker
        .split_chars(body)
        .into_iter()
        .take(MAX_CHUNKS_PER_DOC)
        .enumerate()
        .map(|(seq, chunk)| {
            let headings = heading_path_at(body, chunk.pos);
            let section_headings: Vec<&str> =
                if headings.len() == 1 && headings[0].eq_ignore_ascii_case(doc_title) {
                    Vec::new()
                } else {
                    headings.iter().map(String::as_str).collect()
                };

            let embed_title = if section_headings.is_empty() {
                base_title.clone()
            } else {
                format!("{base_title} | {}", section_headings.join(" > "))
            };

            let mut header_lines = Vec::new();
            if !ctx.path.is_empty() {
                header_lines.push(format!("Document: {}", ctx.path));
            }
            if let Some(fc) = &folder_ctx {
                header_lines.push(format!("Context: {fc}"));
            }
            if let Some(desc) = &summary {
                header_lines.push(format!("Summary: {desc}"));
            }
            if !section_headings.is_empty() {
                header_lines.push(format!("Section: {}", section_headings.join(" > ")));
            }

            let char_pos = chunk.char_offset(body);
            let embed_text = if header_lines.is_empty() {
                chunk.text
            } else {
                format!("{}\n\n{}", header_lines.join("\n"), chunk.text)
            };

            PreparedChunk {
                seq,
                char_pos,
                embed_title,
                embed_text,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_split_chars_handles_multibyte_boundaries_and_char_offset() {
        // Each emoji/accent sequence mixes 2-byte and 4-byte UTF-8 scalar values.
        let unit = "αβγ🦀🚀 ";
        let doc = unit.repeat(20);
        let chunker = Chunker::new(4, 1); // 16-byte chunks, 4-byte overlap

        let chunks = chunker.split_chars(&doc);
        assert!(chunks.len() > 1);

        for chunk in &chunks {
            assert!(doc.is_char_boundary(chunk.pos));
            assert_eq!(chunk.char_offset(&doc), doc[..chunk.pos].chars().count());
            assert!(!chunk.text.is_empty());
        }
    }

    #[test]
    fn heading_path_at_tracks_hierarchy_and_skips_fences_and_frontmatter() {
        let doc = "\
---
title: Guide
# not a heading
---
# Top Title
Intro text.

```python
# fake python heading inside fence
```

## Architecture
Section body.

### Storage Layer
TARGET_MARKER
More details.

## CLI
Final section.
";
        let marker = doc.find("TARGET_MARKER").unwrap();
        assert_eq!(
            heading_path_at(doc, marker),
            vec![
                "Top Title".to_string(),
                "Architecture".to_string(),
                "Storage Layer".to_string(),
            ]
        );

        let cli_offset = doc.find("Final section.").unwrap();
        assert_eq!(
            heading_path_at(doc, cli_offset),
            vec!["Top Title".to_string(), "CLI".to_string()]
        );
    }

    #[test]
    fn prepare_document_chunks_attaches_context_and_respects_cap() {
        let mut doc = String::from(
            "---\ndescription: \"Core storage architecture overview\"\n---\n# Architecture\n\n## Retrieval\n",
        );
        for i in 0..12 {
            doc.push_str(&format!("\nParagraph {i}: "));
            doc.push_str(&"alpha beta gamma delta ".repeat(15));
        }
        let chunker = Chunker::new(40, 5);
        let ctx = DocumentContext::new(
            "chie",
            "docs/arch.md",
            "Architecture",
            Some("Design docs for Chiebukuro"),
        );

        let prepared = prepare_document_chunks(&chunker, &ctx, &doc);
        assert!(prepared.len() > 2);
        assert!(prepared.len() <= MAX_CHUNKS_PER_DOC);
        assert_eq!(prepared[0].seq, 0);
        assert_eq!(prepared[0].char_pos, 0);

        let last = prepared.last().unwrap();
        assert!(last.embed_title.contains("[chie] Architecture"));
        assert!(last.embed_title.contains("Architecture > Retrieval"));
        assert!(last.embed_text.contains("Document: docs/arch.md"));
        assert!(
            last.embed_text
                .contains("Context: Design docs for Chiebukuro")
        );
        assert!(
            last.embed_text
                .contains("Summary: Core storage architecture overview")
        );
        assert!(
            last.embed_text
                .contains("Section: Architecture > Retrieval")
        );
        assert!(last.char_pos > 0);
    }
}
