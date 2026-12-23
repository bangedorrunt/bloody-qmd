// governed-by: docs/decisions/0002-integrate-paperclip-arxiv-concepts.md

//! Database store for document indexing and retrieval.
//!
//! This module provides all database operations, search functions, and document
//! retrieval for QMD.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use rusqlite::auto_extension::{RawAutoExtension, register_auto_extension};
use rusqlite::{Connection, OptionalExtension, params};
use sha2::{Digest, Sha256};

use crate::collections::ConfigManager;
use crate::config;
use crate::document::{Document, SearchResult, SearchSource};
use crate::error::{Error, Result};
use crate::search;

/// RFC 3339 UTC timestamp from system clock.
fn now_rfc3339() -> String {
    humantime::format_rfc3339_seconds(SystemTime::now()).to_string()
}

/// Collection info from database.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct CollectionInfo {
    /// Collection name.
    pub name: String,
    /// Working directory path.
    pub pwd: String,
    /// Glob pattern.
    pub glob_pattern: String,
    /// Number of active documents.
    pub active_count: usize,
    /// Last modification timestamp.
    pub last_modified: Option<String>,
}

/// Unified index statistics and health.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IndexStats {
    /// Total active documents.
    pub total_docs: usize,
    /// Documents needing embedding.
    pub needs_embedding: usize,
    /// Whether the vector table exists.
    pub has_vectors: bool,
    /// Days since last update (`None` if never indexed).
    pub days_stale: Option<u64>,
    /// Per-collection info.
    pub collections: Vec<CollectionInfo>,
}

impl IndexStats {
    /// Whether the index is considered healthy.
    #[must_use]
    pub fn is_healthy(&self) -> bool {
        #[allow(clippy::cast_precision_loss)]
        let embedding_ok = self.needs_embedding == 0
            || (self.needs_embedding as f64 / self.total_docs.max(1) as f64) < 0.1;
        let fresh = self.days_stale.is_none() || self.days_stale < Some(14);
        embedding_ok && fresh
    }
}

/// A file entry returned by [`Store::list_files`].
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FileEntry {
    /// Relative path within the collection.
    pub path: String,
    /// Document title.
    pub title: String,
    /// Last modification timestamp.
    pub modified_at: String,
    /// Body size in bytes.
    pub size: usize,
}

/// A document that needs embedding.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct UnembeddedDoc {
    /// Content hash.
    pub hash: String,
    /// Collection name.
    pub collection: String,
    /// File path.
    pub path: String,
    /// Document title.
    pub title: String,
    /// Full document body.
    pub body: String,
    /// Document gist/abstract.
    pub gist: Option<String>,
}

/// A fuzzy-matched file.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct FuzzyMatch {
    /// Virtual display path.
    pub display: String,
    /// Raw file path.
    pub path: String,
    /// Match score.
    pub score: i64,
}

/// An active document record (used during indexing).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ActiveDoc {
    /// Database row id.
    pub id: i64,
    /// Content hash.
    pub hash: String,
    /// Document title.
    pub title: String,
}

/// A chunk embedding ready to persist for a content hash.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ChunkEmbedding {
    /// Unicode scalar (`char`) offset of the chunk start in the document.
    pub char_pos: usize,
    /// Dense embedding vector for the chunk.
    pub embedding: Vec<f32>,
}

impl ChunkEmbedding {
    /// Construct a chunk embedding payload.
    #[must_use]
    pub const fn new(char_pos: usize, embedding: Vec<f32>) -> Self {
        Self {
            char_pos,
            embedding,
        }
    }
}

/// The database store.
#[derive(Debug)]
pub struct Store {
    /// Database connection.
    conn: Connection,
    /// Database file path.
    db_path: PathBuf,
    /// Collection configuration manager.
    config: ConfigManager,
}

impl Store {
    /// Create a new store with the default index name (`"index"`).
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be created or initialized.
    pub fn new() -> Result<Self> {
        Self::with_index("index")
    }

    /// Create a store for a named index.
    ///
    /// # Errors
    ///
    /// Returns an error if the database path cannot be resolved or the store cannot be opened.
    pub fn with_index(index_name: &str) -> Result<Self> {
        let db_path = config::db_path(index_name)?;
        Self::open(&db_path, ConfigManager::new(index_name))
    }

    /// Open a store at an explicit path with default configuration.
    ///
    /// Convenient for examples and tests. For production use, prefer
    /// [`Store::open`] with an explicit [`ConfigManager`].
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be opened or initialized.
    pub fn open_path(db_path: &Path) -> Result<Self> {
        Self::open(db_path, ConfigManager::default())
    }

    /// Open a store at an explicit database path with a specific config.
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be opened or the schema cannot be initialized.
    pub fn open(db_path: &Path, config: ConfigManager) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            fs::create_dir_all(parent)?;
        }

        // 静态注册 sqlite-vec 扩展
        #[allow(unsafe_code)]
        unsafe {
            // 将 sqlite_vec_init 转换为 RawAutoExtension 类型
            let vec_init: RawAutoExtension =
                std::mem::transmute(sqlite_vec::sqlite3_vec_init as *const ());
            register_auto_extension(vec_init)?;
        }

        let conn = Connection::open(db_path)?;
        let store = Self {
            conn,
            db_path: db_path.to_path_buf(),
            config,
        };
        store.initialize()?;
        Ok(store)
    }

    /// Get a reference to the underlying `ConfigManager`.
    #[must_use]
    pub const fn config(&self) -> &ConfigManager {
        &self.config
    }

    /// Get the database path.
    #[must_use]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Best-effort: copy `db_path` to `{db_path}.bak-{UTC timestamp}`.
    ///
    /// Used by `do_reindex` before mutating the index so a botched reindex can
    /// be rolled back. A failure should be reported but must not abort the
    /// reindex — the caller decides how to handle [`Error`].
    ///
    /// # Errors
    ///
    /// Returns an error if `db_path` has no file name or the copy fails.
    pub fn backup_database(db_path: &Path) -> Result<PathBuf> {
        let ts = chrono::Utc::now().format("%Y%m%dT%H%M%SZ");
        let Some(fname) = db_path.file_name() else {
            return Err(Error::Config(format!(
                "no file name in {}",
                db_path.display()
            )));
        };
        let backup_name = format!("{}.bak-{ts}", fname.to_string_lossy());
        let backup_path = db_path.with_file_name(backup_name);
        fs::copy(db_path, &backup_path)?;
        Self::prune_old_backups(db_path, 5);
        Ok(backup_path)
    }

    /// Remove old `.bak-*` files, keeping only the `keep` most recent.
    /// Best-effort — failures are silently ignored.
    fn prune_old_backups(db_path: &Path, keep: usize) {
        let Some(parent) = db_path.parent() else {
            return;
        };
        let Some(stem) = db_path.file_name().and_then(|n| n.to_str()) else {
            return;
        };
        let prefix = format!("{stem}.bak-");
        let Ok(entries) = fs::read_dir(parent) else {
            return;
        };

        let mut backups: Vec<(SystemTime, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if name_str.starts_with(&prefix)
                && !name_str.ends_with("-wal")
                && !name_str.ends_with("-shm")
                && let Ok(meta) = entry.metadata()
                && let Ok(modified) = meta.modified()
            {
                backups.push((modified, entry.path()));
            }
        }
        if backups.len() <= keep {
            return;
        }
        backups.sort_by(|a, b| b.0.cmp(&a.0)); // newest first
        for (_time, path) in backups.iter().skip(keep) {
            let _ = fs::remove_file(path);
            // also clean up any orphaned -wal/-shm
            if let Some(s) = path.to_str() {
                let _ = fs::remove_file(format!("{s}-wal"));
                let _ = fs::remove_file(format!("{s}-shm"));
            }
        }
    }

    /// Export a checkpointed, self-contained SQLite snapshot of the current
    /// index suitable for consumer hosts to atomically swap in.
    ///
    /// - Runs `PRAGMA wal_checkpoint(TRUNCATE)` to flush the WAL into the
    ///   main database file.
    /// - Copies the database file to `target_path` via SQLite's backup API.
    ///
    /// The live WAL database is never synced directly — the snapshot is a
    /// point-in-time copy with all pending writes consolidated into one file.
    /// See ADR-0004 §5 for the multi-host topology.
    ///
    /// # Errors
    ///
    /// Returns an error if the checkpoint or file copy fails.
    pub fn snapshot(&self, target_path: &Path) -> Result<()> {
        // Flush WAL into the main DB file.
        self.conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;

        if let Some(parent) = target_path.parent() {
            fs::create_dir_all(parent)?;
        }

        // Use SQLite backup API for a consistent copy.
        let mut target = Connection::open(target_path)?;
        let backup = rusqlite::backup::Backup::new(&self.conn, &mut target)?;
        backup.run_to_completion(1, std::time::Duration::from_millis(0), None)?;

        Ok(())
    }

    /// Check snapshot integrity with `PRAGMA integrity_check`.
    ///
    /// # Errors
    ///
    /// Returns an error if the database cannot be opened or integrity fails.
    pub fn verify_snapshot(path: &Path) -> Result<String> {
        let conn = Connection::open(path)?;
        let result: String = conn.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        Ok(result)
    }

    /// Initialize database schema.
    fn initialize(&self) -> Result<()> {
        // Busy timeout: writers queue at batch boundaries instead of throwing
        // "database is locked" when multiple processes access the same index.
        // Default 120 s; override with QMD_SQLITE_BUSY_TIMEOUT (ms; 0 = fail-fast).
        let busy_ms: u32 = std::env::var("QMD_SQLITE_BUSY_TIMEOUT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(120_000);
        if busy_ms > 0 {
            self.conn
                .busy_timeout(std::time::Duration::from_millis(u64::from(busy_ms)))?;
        }

        let journal_mode: String = self
            .conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap_or_default();
        if !journal_mode.eq_ignore_ascii_case("wal") {
            let _ = self.conn.execute_batch("PRAGMA journal_mode = WAL;");
        }

        self.conn.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA synchronous = NORMAL;
             PRAGMA temp_store = MEMORY;
             PRAGMA cache_size = -16384;",
        )?;
        let _ = self.conn.pragma_update(None, "mmap_size", 268_435_456_i64);

        let user_ver: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap_or(0);
        let has_schema: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='documents'",
                [],
                |_| Ok(true),
            )
            .unwrap_or(false);
        if user_ver >= 2 && has_schema {
            return Ok(());
        }

        self.conn.execute_batch(
            r"

            -- Content-addressable storage
            CREATE TABLE IF NOT EXISTS content (
                hash TEXT PRIMARY KEY,
                doc TEXT NOT NULL,
                abstract TEXT, -- GXL blog (2026-05) Paperclip concept
                created_at TEXT NOT NULL
            );

            -- Documents table
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                collection TEXT NOT NULL,
                path TEXT NOT NULL,
                title TEXT NOT NULL,
                hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                modified_at TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                -- RFC-3339 timestamp when active flipped 1→0 (NULL while active).
                -- Drives the 30-day auto-purge window (ADR-0004).
                deactivated_at TEXT,
                context TEXT,
                -- RESTRICT (not CASCADE): content referenced by any document
                -- must never be deleted. Documents are authoritative; content
                -- deletion must not cascade-kill document rows (the 2026-07
                -- incident root cause). cleanup_orphaned_content only ever
                -- targets content referenced by zero documents, so this rule
                -- never blocks legitimate cleanup but rejects any future code
                -- path that tries to delete still-referenced content.
                FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE RESTRICT,
                UNIQUE(collection, path)
            );

            CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection, active);
            CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(hash);
            CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path, active);

            -- FTS index
            CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
                filepath, title, body, context,
                tokenize='porter unicode61'
            );

            -- LLM cache
            CREATE TABLE IF NOT EXISTS llm_cache (
                hash TEXT PRIMARY KEY,
                result TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            -- Content vectors metadata
            CREATE TABLE IF NOT EXISTS content_vectors (
                hash TEXT NOT NULL,
                seq INTEGER NOT NULL DEFAULT 0,
                pos INTEGER NOT NULL DEFAULT 0,
                model TEXT NOT NULL,
                embedded_at TEXT NOT NULL,
                PRIMARY KEY (hash, seq)
            );
            ",
        )?;

        // Migration: ensure 'abstract' column exists if the table was already created.
        let _ = self
            .conn
            .execute("ALTER TABLE content ADD COLUMN abstract TEXT", []);

        // Migration: ensure documents.deactivated_at exists (lifecycle ADR-0004).
        let _ = self
            .conn
            .execute("ALTER TABLE documents ADD COLUMN deactivated_at TEXT", []);

        // Migration: ensure documents.context exists for contextual FTS5 indexing.
        let _ = self
            .conn
            .execute("ALTER TABLE documents ADD COLUMN context TEXT", []);

        // Create FTS triggers.
        self.create_fts_triggers()?;

        Ok(())
    }

    /// Execute a raw SQL query and return results as JSON-formatted strings.
    ///
    /// # Errors
    ///
    /// Returns an error if the SQL query is invalid or execution fails.
    pub fn execute_sql(&self, sql: &str) -> Result<Vec<serde_json::Value>> {
        let mut stmt = self.conn.prepare(sql)?;
        let col_count = stmt.column_count();
        let col_names: Vec<String> = stmt.column_names().iter().map(|&s| s.to_string()).collect();

        let rows = stmt.query_map([], |row| {
            let mut map = serde_json::Map::new();
            for (i, name) in col_names.iter().enumerate().take(col_count) {
                let val = row.get_ref(i)?;
                let json_val = match val {
                    rusqlite::types::ValueRef::Null => serde_json::Value::Null,
                    rusqlite::types::ValueRef::Integer(integer_val) => {
                        serde_json::Value::Number(integer_val.into())
                    }
                    rusqlite::types::ValueRef::Real(f) => serde_json::Number::from_f64(f)
                        .map_or(serde_json::Value::Null, serde_json::Value::Number),
                    rusqlite::types::ValueRef::Text(t) => {
                        serde_json::Value::String(String::from_utf8_lossy(t).into_owned())
                    }
                    rusqlite::types::ValueRef::Blob(b) => {
                        serde_json::Value::String(format!("blob:{} bytes", b.len()))
                    }
                };
                map.insert(name.clone(), json_val);
            }
            Ok(serde_json::Value::Object(map))
        })?;

        let mut results = Vec::new();
        for row in rows {
            results.push(row?);
        }
        Ok(results)
    }

    /// Create FTS synchronization triggers and upgrade `documents_fts` to v2.
    ///
    /// Gated behind `PRAGMA user_version = 2` inside a single `IMMEDIATE`
    /// transaction so concurrent opens serialise rather than interleaving
    /// `DROP` and `CREATE`.
    fn create_fts_triggers(&self) -> Result<()> {
        let current: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap_or(0);

        if current >= 2 {
            return Ok(());
        }

        self.conn.execute_batch("BEGIN IMMEDIATE")?;

        // Re-read inside the transaction to confirm no concurrent winner.
        let inside: i64 = self
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap_or(0);
        if inside >= 2 {
            self.conn.execute_batch("COMMIT")?;
            return Ok(());
        }

        let res: Result<()> = (|| {
            self.conn
                .execute_batch("DROP TRIGGER IF EXISTS documents_ai")?;
            self.conn
                .execute_batch("DROP TRIGGER IF EXISTS documents_ad")?;
            self.conn
                .execute_batch("DROP TRIGGER IF EXISTS documents_au")?;
            self.conn
                .execute_batch("DROP TABLE IF EXISTS documents_fts")?;

            // Populate documents.context before installing triggers so migration updates
            // do not fire duplicate FTS inserts.
            let cfg = self.config.load()?;
            Self::sync_document_contexts(&self.conn, &cfg)?;

            self.conn.execute_batch(
                r"
                CREATE VIRTUAL TABLE documents_fts USING fts5(
                    filepath, title, body, context,
                    tokenize='porter unicode61'
                );

                INSERT INTO documents_fts(rowid, filepath, title, body, context)
                SELECT
                    d.id,
                    d.collection || '/' || d.path,
                    d.title,
                    c.doc,
                    COALESCE(d.context, '')
                FROM documents d
                JOIN content c ON c.hash = d.hash
                WHERE d.active = 1;

                CREATE TRIGGER documents_ai AFTER INSERT ON documents
                WHEN new.active = 1
                BEGIN
                    INSERT INTO documents_fts(rowid, filepath, title, body, context)
                    SELECT
                        new.id,
                        new.collection || '/' || new.path,
                        new.title,
                        (SELECT doc FROM content WHERE hash = new.hash),
                        COALESCE(new.context, '')
                    WHERE new.active = 1;
                END;

                CREATE TRIGGER documents_ad AFTER DELETE ON documents BEGIN
                    DELETE FROM documents_fts WHERE rowid = old.id;
                END;

                CREATE TRIGGER documents_au
                AFTER UPDATE OF collection, path, title, hash, active, context ON documents
                BEGIN
                    DELETE FROM documents_fts WHERE rowid = old.id;
                    INSERT INTO documents_fts(rowid, filepath, title, body, context)
                    SELECT
                        new.id,
                        new.collection || '/' || new.path,
                        new.title,
                        (SELECT doc FROM content WHERE hash = new.hash),
                        COALESCE(new.context, '')
                    WHERE new.active = 1;
                END;

                PRAGMA user_version = 2;
                ",
            )?;
            Ok(())
        })();

        if let Err(err) = res {
            let _ = self.conn.execute_batch("ROLLBACK");
            return Err(err);
        }

        self.conn.execute_batch("COMMIT")?;
        Ok(())
    }

    /// Populate `documents.context` for all active rows from config.
    fn sync_document_contexts(
        conn: &Connection,
        cfg: &crate::collections::Config,
    ) -> Result<usize> {
        let rows: Vec<(i64, String, String, Option<String>)> = {
            let mut sel = conn
                .prepare("SELECT id, collection, path, context FROM documents WHERE active = 1")?;
            sel.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        if rows.is_empty() {
            return Ok(0);
        }
        let mut updated = 0usize;
        let mut upd =
            conn.prepare("UPDATE documents SET context = ?1 WHERE id = ?2 AND context IS NOT ?1")?;
        for (id, coll, path, old_ctx) in rows {
            let next_ctx = cfg.resolve_context(&coll, &path);
            if old_ctx != next_ctx {
                updated += upd.execute(params![next_ctx, id])?;
            }
        }
        Ok(updated)
    }

    /// Hash content using SHA-256, returning a lowercase hex string.
    #[must_use]
    pub fn hash_content(content: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// Extract a title from document content.
    ///
    /// Supports markdown (`# Heading`, `## Heading`) and Org-mode
    /// (`#+TITLE:`, `* Heading`).  Falls back to a cleaned-up `filename`
    /// (extension stripped, last path component).
    #[must_use]
    pub fn extract_title(content: &str, filename: &str) -> String {
        let ext = filename
            .rfind('.')
            .map_or("", |i| &filename[i..])
            .to_ascii_lowercase();

        let title = match ext.as_str() {
            ".org" => Self::title_from_org(content),
            _ => Self::title_from_markdown(content),
        };

        if let Some(t) = title {
            return t;
        }

        // Fallback: derive title from filename.
        filename
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(filename)
            .rfind('.')
            .map_or_else(
                || filename.to_string(),
                |i| filename.rsplit(['/', '\\']).next().unwrap_or(filename)[..i].to_string(),
            )
    }

    /// Extract title from markdown content (H1 or H2).
    fn title_from_markdown(content: &str) -> Option<String> {
        for line in content.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("# ") {
                let t = rest.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
            if let Some(rest) = trimmed.strip_prefix("## ") {
                let t = rest.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        None
    }

    /// Extract title from Org-mode content (`#+TITLE:` or first heading).
    fn title_from_org(content: &str) -> Option<String> {
        for line in content.lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed
                .strip_prefix("#+TITLE:")
                .or_else(|| trimmed.strip_prefix("#+title:"))
            {
                let t = rest.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        // Fallback to first org heading.
        for line in content.lines() {
            if let Some(rest) = line.trim().strip_prefix("* ") {
                let t = rest.trim();
                if !t.is_empty() {
                    return Some(t.to_string());
                }
            }
        }
        None
    }

    /// Attach folder context descriptions to search results.
    fn attach_context(&self, results: &mut [SearchResult]) {
        for r in results.iter_mut() {
            r.doc.context = self
                .config
                .find_context(&r.doc.collection, &r.doc.path)
                .unwrap_or(None);
        }
    }

    /// Insert content into content-addressable storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn insert_content(
        &self,
        hash: &str,
        content: &str,
        gist: Option<&str>,
        created_at: &str,
    ) -> Result<()> {
        self.conn.execute(
            "INSERT INTO content (hash, doc, abstract, created_at) VALUES (?1, ?2, ?3, ?4) \
             ON CONFLICT(hash) DO UPDATE SET abstract = excluded.abstract",
            params![hash, content, gist, created_at],
        )?;
        Ok(())
    }

    /// Insert a document record.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn insert_document(
        &self,
        collection: &str,
        path: &str,
        title: &str,
        hash: &str,
        created_at: &str,
        modified_at: &str,
    ) -> Result<()> {
        let context = self.config.find_context(collection, path).ok().flatten();
        self.conn.execute(
            r"
            INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active, context)
            VALUES (?1, ?2, ?3, ?4, ?5, ?6, 1, ?7)
            ON CONFLICT(collection, path) DO UPDATE SET
                title = excluded.title,
                hash = excluded.hash,
                modified_at = excluded.modified_at,
                active = 1,
                deactivated_at = NULL,
                context = excluded.context
            ",
            params![collection, path, title, hash, created_at, modified_at, context],
        )?;
        Ok(())
    }

    /// Find an active document by collection and path.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn find_active_document(&self, collection: &str, path: &str) -> Result<Option<ActiveDoc>> {
        let result = self
            .conn
            .query_row(
                "SELECT id, hash, title FROM documents WHERE collection = ?1 AND path = ?2 AND active = 1",
                params![collection, path],
                |row| {
                    Ok(ActiveDoc {
                        id: row.get(0)?,
                        hash: row.get(1)?,
                        title: row.get(2)?,
                    })
                },
            )
            .optional()?;
        Ok(result)
    }

    /// Whether a content row exists for `hash` (regardless of any document's
    /// active state). Used by `doctor` and the deactivation regression test.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn content_exists(&self, hash: &str) -> Result<bool> {
        let exists: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM content WHERE hash = ?1",
                params![hash],
                |_| Ok(true),
            )
            .unwrap_or(false);
        Ok(exists)
    }

    /// Whether a document row exists for `(collection, path)` in ANY active
    /// state. Used by `doctor` and the deactivation regression test.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn document_exists(&self, collection: &str, path: &str) -> Result<bool> {
        let exists: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM documents WHERE collection = ?1 AND path = ?2",
                params![collection, path],
                |_| Ok(true),
            )
            .unwrap_or(false);
        Ok(exists)
    }
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn update_document(
        &self,
        document_id: i64,
        title: &str,
        hash: &str,
        modified_at: &str,
    ) -> Result<()> {
        let context = self
            .conn
            .query_row(
                "SELECT collection, path FROM documents WHERE id = ?1",
                params![document_id],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
            )
            .optional()?
            .and_then(|(coll, path)| self.config.find_context(&coll, &path).ok().flatten());
        self.conn.execute(
            "UPDATE documents SET title = ?1, hash = ?2, modified_at = ?3, context = ?4 WHERE id = ?5",
            params![title, hash, modified_at, context, document_id],
        )?;
        Ok(())
    }

    /// Recompute `documents.context` for all active documents from the collection config.
    ///
    /// Updates only rows whose resolved context changed; FTS5 triggers sync the index.
    ///
    /// # Errors
    ///
    /// Returns an error if the config or database update fails.
    pub fn refresh_contexts(&self) -> Result<usize> {
        let cfg = self.config.load()?;
        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        let updated = Self::sync_document_contexts(&tx, &cfg)?;
        tx.commit()?;
        Ok(updated)
    }

    /// Deactivate a document.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn deactivate_document(&self, collection: &str, path: &str) -> Result<()> {
        self.deactivate_document_at(collection, path, &now_rfc3339())
    }

    /// Deactivate a document and stamp `deactivated_at` with an explicit
    /// RFC-3339 timestamp. Production code uses [`Self::deactivate_document`]
    /// (now); this variant exists for migrations and tests that need to
    /// back-date a deactivation.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn deactivate_document_at(
        &self,
        collection: &str,
        path: &str,
        deactivated_at: &str,
    ) -> Result<()> {
        self.conn.execute(
            "UPDATE documents SET active = 0, deactivated_at = ?3 \
             WHERE collection = ?1 AND path = ?2",
            params![collection, path, deactivated_at],
        )?;
        Ok(())
    }

    /// Time-based purge: hard-delete inactive documents whose `deactivated_at`
    /// is older than `cutoff_rfc3339`. The 30-day recovery buffer that absorbs
    /// false-positive deactivations from the cliff guard (ADR-0004).
    ///
    /// `cutoff_rfc3339` must be in the same RFC-3339 UTC format as
    /// `deactivated_at` so the lexicographic `<` comparison is correct.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn purge_inactive_older_than(&self, cutoff_rfc3339: &str) -> Result<usize> {
        let changes = self.conn.execute(
            "DELETE FROM documents \
             WHERE active = 0 AND deactivated_at IS NOT NULL AND deactivated_at < ?1",
            params![cutoff_rfc3339],
        )?;
        Ok(changes)
    }

    /// Count total active documents across all collections.
    ///
    /// # Errors
    ///
    /// Returns an error if the query fails.
    pub fn count_active_documents(&self) -> Result<usize> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM documents WHERE active = 1", [], |r| {
                r.get(0)
            })
            .unwrap_or(0);
        Ok(count as usize)
    }

    /// Get all active document paths for a collection.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_active_document_paths(&self, collection: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT path FROM documents WHERE collection = ?1 AND active = 1")?;
        let paths = stmt
            .query_map(params![collection], |row| row.get(0))?
            .collect::<std::result::Result<Vec<String>, _>>()?;
        Ok(paths)
    }

    /// Full-text search using FTS5.
    ///
    /// The `query` is parsed through [`search::build_fts5_query`] which
    /// supports quoted phrases, negation (`-term`), and prefix matching.
    ///
    /// # Errors
    ///
    /// Returns an error if the FTS query execution fails.
    pub fn search_fts(
        &self,
        query: &str,
        limit: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let fts_query = search::build_fts5_query(query).unwrap_or_else(|| query.to_string());

        let coll_filter = if collection.is_some() {
            "AND d.collection = ?2"
        } else {
            ""
        };
        let limit_param = if collection.is_some() { "?3" } else { "?2" };

        // Field weights: filepath 10×, title 2×, body 1×, context 1.5×.
        let sql = format!(
            r"SELECT d.collection, d.path, d.title, d.hash, d.modified_at,
                     bm25(documents_fts, 10.0, 2.0, 1.0, 1.5) as score, LENGTH(c.doc), c.abstract
              FROM documents_fts fts
              JOIN documents d ON d.id = fts.rowid
              JOIN content c ON c.hash = d.hash
              WHERE documents_fts MATCH ?1 {coll_filter} AND d.active = 1
              ORDER BY score
              LIMIT {limit_param}"
        );

        let mut stmt = self.conn.prepare(&sql)?;
        let map_row = |row: &rusqlite::Row<'_>| {
            let body_len: i64 = row.get(6)?;
            let raw_bm25: f64 = row.get(5)?;
            Ok(SearchResult {
                doc: Document {
                    collection: row.get(0)?,
                    path: row.get(1)?,
                    title: row.get(2)?,
                    hash: row.get(3)?,
                    modified_at: row.get(4)?,
                    body_len: body_len as usize,
                    body: None,
                    gist: row.get(7)?,
                    context: None,
                },
                score: search::normalize_bm25(-raw_bm25),
                source: SearchSource::Fts,
                chunk_pos: None,
            })
        };

        let mut results: Vec<SearchResult> = if let Some(coll) = collection {
            stmt.query_map(params![&fts_query, coll, limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(params![&fts_query, limit as i64], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };

        self.attach_context(&mut results);
        Ok(results)
    }

    /// Get document by collection and path.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_document(&self, collection: &str, path: &str) -> Result<Option<Document>> {
        let result = self
            .conn
            .query_row(
                r"
                SELECT d.title, d.hash, d.modified_at, c.doc, LENGTH(c.doc), c.abstract
                FROM documents d
                JOIN content c ON c.hash = d.hash
                WHERE d.collection = ?1 AND d.path = ?2 AND d.active = 1
                ",
                params![collection, path],
                |row| {
                    let body: String = row.get(3)?;
                    let body_len: i64 = row.get(4)?;
                    Ok(Document {
                        collection: collection.to_string(),
                        path: path.to_string(),
                        title: row.get(0)?,
                        hash: row.get(1)?,
                        modified_at: row.get(2)?,
                        body_len: body_len as usize,
                        body: Some(body),
                        gist: row.get(5)?,
                        context: None,
                    })
                },
            )
            .optional()?;

        // Attach context.
        Ok(result.map(|mut doc| {
            doc.context = self.config.find_context(collection, path).unwrap_or(None);
            doc
        }))
    }

    /// Get document by docid (first 6 chars of hash).
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn find_document_by_docid(&self, docid: &str) -> Result<Option<(String, String)>> {
        let clean_docid = docid.trim_start_matches('#');
        let result = self
            .conn
            .query_row(
                r"
                SELECT d.collection, d.path
                FROM documents d
                WHERE d.hash LIKE ?1 || '%' AND d.active = 1
                LIMIT 1
                ",
                params![clean_docid],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        Ok(result)
    }

    /// List collections with stats from database.
    ///
    /// # Errors
    ///
    /// Returns an error if the config or database cannot be read.
    pub fn list_collections(&self) -> Result<Vec<CollectionInfo>> {
        let yaml_collections = self.config.list()?;

        let mut collections = Vec::new();

        for (name, coll) in yaml_collections {
            let stats: (i64, Option<String>) = self
                .conn
                .query_row(
                    r"
                    SELECT COUNT(*) as count, MAX(modified_at) as last_modified
                    FROM documents
                    WHERE collection = ?1 AND active = 1
                    ",
                    params![name],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .unwrap_or((0, None));

            collections.push(CollectionInfo {
                name,
                pwd: coll.resolved_path().to_string_lossy().to_string(),
                glob_pattern: coll.pattern,
                active_count: stats.0 as usize,
                last_modified: stats.1,
            });
        }

        Ok(collections)
    }

    /// Unified index statistics and health diagnostics.
    ///
    /// # Errors
    ///
    /// Returns an error if the database queries fail.
    pub fn stats(&self) -> Result<IndexStats> {
        let total_docs = self.conn.query_row(
            "SELECT COUNT(*) FROM documents WHERE active = 1",
            [],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;

        let needs_embedding = self.conn.query_row(
            r"SELECT COUNT(DISTINCT d.hash)
              FROM documents d
              LEFT JOIN content_vectors v ON d.hash = v.hash AND v.seq = 0
              WHERE d.active = 1 AND v.hash IS NULL",
            [],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;

        let has_vectors: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'",
                [],
                |_| Ok(true),
            )
            .unwrap_or(false);

        let days_stale: Option<u64> = self
            .conn
            .query_row(
                r"SELECT CAST(julianday('now') - julianday(MAX(modified_at)) AS INTEGER)
                  FROM documents WHERE active = 1",
                [],
                |row| row.get::<_, Option<i64>>(0),
            )
            .ok()
            .flatten()
            .map(|d| d.max(0) as u64);

        let collections = self.list_collections()?;

        Ok(IndexStats {
            total_docs,
            needs_embedding,
            has_vectors,
            days_stale,
            collections,
        })
    }

    /// Remove a collection and its documents from the database.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operations fail.
    pub fn remove_collection_documents(&self, name: &str) -> Result<(usize, usize)> {
        // Get count before deletion.
        let doc_count = self.conn.query_row(
            "SELECT COUNT(*) FROM documents WHERE collection = ?1",
            params![name],
            |row| row.get::<_, i64>(0).map(|v| v as usize),
        )?;

        // Delete documents.
        self.conn
            .execute("DELETE FROM documents WHERE collection = ?1", params![name])?;

        // Cleanup orphaned content.
        let cleaned = self.cleanup_orphaned_content()?;

        Ok((doc_count, cleaned))
    }

    /// Rename collection in database.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn rename_collection_documents(&self, old_name: &str, new_name: &str) -> Result<()> {
        self.conn.execute(
            "UPDATE documents SET collection = ?1 WHERE collection = ?2",
            params![new_name, old_name],
        )?;
        Ok(())
    }

    /// Cleanup orphaned content (not referenced by ANY document, active or
    /// inactive).
    ///
    /// Content lifecycle is owned by documents, not by active-state. This must
    /// NOT filter on `active = 1`: doing so treats content referenced only by
    /// inactive docs as orphaned and, combined with the `documents → content`
    /// foreign key, cascade-hard-deletes those docs (the 2026-07 incident root
    /// cause that wiped ~3 000 docs).
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn cleanup_orphaned_content(&self) -> Result<usize> {
        let changes = self.conn.execute(
            "DELETE FROM content WHERE hash NOT IN (SELECT DISTINCT hash FROM documents)",
            [],
        )?;
        Ok(changes)
    }

    /// Cleanup orphaned vectors (not referenced by ANY document, active or
    /// inactive). Same rationale as [`Self::cleanup_orphaned_content`]:
    /// filtering on `active = 1` would discard the embeddings of inactive
    /// docs, so reactivating one would require a full re-embed.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn cleanup_orphaned_vectors(&self) -> Result<usize> {
        let has_vec: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'",
                [],
                |_| Ok(true),
            )
            .unwrap_or(false);
        if has_vec {
            self.conn.execute(
                "DELETE FROM vectors_vec WHERE hash_seq IN (\
                    SELECT hash || '_' || seq FROM content_vectors \
                    WHERE hash NOT IN (SELECT DISTINCT hash FROM documents)\
                )",
                [],
            )?;
        }
        let changes = self.conn.execute(
            "DELETE FROM content_vectors WHERE hash NOT IN (SELECT DISTINCT hash FROM documents)",
            [],
        )?;
        Ok(changes)
    }

    /// Delete inactive documents.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn delete_inactive_documents(&self) -> Result<usize> {
        let changes = self
            .conn
            .execute("DELETE FROM documents WHERE active = 0", [])?;
        Ok(changes)
    }

    /// Check if a timestamp is within 24 hours of now.
    fn is_fresh(timestamp: &str) -> bool {
        let Ok(parsed) = humantime::parse_rfc3339(timestamp) else {
            return false;
        };
        let Ok(duration) = SystemTime::now().duration_since(parsed) else {
            return false;
        };
        duration.as_secs() < 86400
    }

    /// Look up a cached LLM result by cache key.
    ///
    /// Returns `None` if the entry does not exist or is older than 24 hours (TTL).
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn cache_get(&self, key: &str) -> Result<Option<String>> {
        let result = self
            .conn
            .query_row(
                "SELECT result, created_at FROM llm_cache WHERE hash = ?1",
                params![key],
                |row| {
                    let result: String = row.get(0)?;
                    let created_at: String = row.get(1)?;
                    Ok((result, created_at))
                },
            )
            .optional()?;

        match result {
            Some((val, ts)) if Self::is_fresh(&ts) => Ok(Some(val)),
            _ => {
                // Evict stale entry.
                let _ = self
                    .conn
                    .execute("DELETE FROM llm_cache WHERE hash = ?1", params![key]);
                Ok(None)
            }
        }
    }

    /// Store an LLM result in the cache.
    ///
    /// Probabilistically evicts old entries (~1 % of writes) to keep
    /// the cache bounded at 1 000 entries.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn cache_set(&self, key: &str, result: &str) -> Result<()> {
        let now = now_rfc3339();
        self.conn.execute(
            "INSERT OR REPLACE INTO llm_cache (hash, result, created_at) VALUES (?1, ?2, ?3)",
            params![key, result, now],
        )?;

        // Probabilistic eviction: ~1 % of writes.
        if fastrand::u8(..) < 3 {
            self.conn.execute(
                "DELETE FROM llm_cache WHERE hash NOT IN \
                 (SELECT hash FROM llm_cache ORDER BY created_at DESC LIMIT 1000)",
                [],
            )?;
        }
        Ok(())
    }

    /// Build a cache key from an operation name and input body.
    #[must_use]
    pub fn cache_key(operation: &str, body: &str) -> String {
        let mut hasher = Sha256::new();
        hasher.update(operation.as_bytes());
        hasher.update(body.as_bytes());
        format!("{:x}", hasher.finalize())
    }

    /// Clear the entire LLM cache.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn clear_cache(&self) -> Result<usize> {
        let changes = self.conn.execute("DELETE FROM llm_cache", [])?;
        Ok(changes)
    }

    /// Vacuum database and evict stale cache entries.
    ///
    /// Removes LLM cache entries older than 24 hours, then VACUUMs.
    ///
    /// # Errors
    ///
    /// Returns an error if the vacuum operation fails.
    pub fn vacuum(&self) -> Result<()> {
        // Evict stale cache entries (older than 24h) before vacuum.
        let _ = self.conn.execute(
            "DELETE FROM llm_cache WHERE created_at < datetime('now', '-1 day')",
            [],
        );
        self.conn.execute("VACUUM", [])?;
        Ok(())
    }

    /// Ensure the vector table exists with the correct dimensions.
    ///
    /// # Errors
    ///
    /// Returns an error if the table creation fails.
    pub fn ensure_vector_table(&self, _dimensions: usize) -> Result<()> {
        // Create vectors_vec table for storing embeddings
        self.conn.execute(
            r"
                CREATE TABLE IF NOT EXISTS vectors_vec (
                    hash_seq TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL
                )
                ",
            [],
        )?;
        Ok(())
    }

    /// Insert an embedding for a content hash.
    ///
    /// # Errors
    ///
    /// Returns an error if the database write fails.
    pub fn insert_embedding(
        &self,
        hash: &str,
        seq: usize,
        pos: usize,
        embedding: &[f32],
        model: &str,
        embedded_at: &str,
    ) -> Result<()> {
        // Insert metadata
        self.conn.execute(
            r"
            INSERT OR REPLACE INTO content_vectors (hash, seq, pos, model, embedded_at)
            VALUES (?1, ?2, ?3, ?4, ?5)
            ",
            params![hash, seq as i64, pos as i64, model, embedded_at],
        )?;

        // Insert vector data
        let hash_seq = format!("{hash}_{seq}");
        let embedding_bytes: Vec<u8> = embedding.iter().flat_map(|f| f.to_le_bytes()).collect();

        self.conn.execute(
            "INSERT OR REPLACE INTO vectors_vec (hash_seq, embedding) VALUES (?1, ?2)",
            params![hash_seq, embedding_bytes],
        )?;

        Ok(())
    }

    /// Atomically replace all chunk embeddings stored for `hash`.
    ///
    /// Deletes any prior `vectors_vec` and `content_vectors` rows for `hash`
    /// inside one transaction, then inserts `(seq, char_pos, embedding)` for each chunk.
    ///
    /// # Errors
    ///
    /// Returns an error if ensuring the vector table or replacing rows fails.
    pub fn replace_embeddings_for_hash(
        &self,
        hash: &str,
        chunks: &[ChunkEmbedding],
        model: &str,
        embedded_at: &str,
    ) -> Result<()> {
        if let Some(first) = chunks.first() {
            let dims = first.embedding.len();
            if dims == 0 {
                return Err(Error::Model("empty chunk embedding vector".into()));
            }
            for chunk in chunks {
                if chunk.embedding.len() != dims {
                    return Err(Error::Model(format!(
                        "mismatched chunk embedding dimensions: expected {dims}, got {}",
                        chunk.embedding.len()
                    )));
                }
            }
            self.ensure_vector_table(dims)?;
        }

        let has_vec: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'",
                [],
                |_| Ok(true),
            )
            .unwrap_or(false);

        let tx = rusqlite::Transaction::new_unchecked(
            &self.conn,
            rusqlite::TransactionBehavior::Immediate,
        )?;
        if has_vec {
            tx.execute(
                "DELETE FROM vectors_vec WHERE hash_seq IN (\
                    SELECT hash || '_' || seq FROM content_vectors WHERE hash = ?1\
                ) OR (length(hash_seq) > length(?1) + 1 AND substr(hash_seq, 1, length(?1) + 1) = ?1 || '_')",
                params![hash],
            )?;
        }
        tx.execute("DELETE FROM content_vectors WHERE hash = ?1", params![hash])?;

        if !chunks.is_empty() {
            let mut cv_stmt = tx.prepare(
                "INSERT INTO content_vectors (hash, seq, pos, model, embedded_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            let mut vec_stmt =
                tx.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?1, ?2)")?;
            for (seq, chunk) in chunks.iter().enumerate() {
                cv_stmt.execute(params![
                    hash,
                    seq as i64,
                    chunk.char_pos as i64,
                    model,
                    embedded_at
                ])?;
                let hash_seq = format!("{hash}_{seq}");
                let embedding_bytes: Vec<u8> = chunk
                    .embedding
                    .iter()
                    .flat_map(|f| f.to_le_bytes())
                    .collect();
                vec_stmt.execute(params![hash_seq, embedding_bytes])?;
            }
        }

        tx.commit()?;
        Ok(())
    }

    /// Documents that need embedding.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn unembedded_docs(&self) -> Result<Vec<UnembeddedDoc>> {
        let mut stmt = self.conn.prepare(
            r"SELECT d.hash, d.collection, d.path, d.title, c.doc, c.abstract
              FROM documents d
              JOIN content c ON c.hash = d.hash
              LEFT JOIN content_vectors v ON d.hash = v.hash AND v.seq = 0
              WHERE d.active = 1 AND v.hash IS NULL
              GROUP BY d.hash
              ORDER BY MIN(d.id)",
        )?;

        let results = stmt
            .query_map([], |row| {
                Ok(UnembeddedDoc {
                    hash: row.get(0)?,
                    collection: row.get(1)?,
                    path: row.get(2)?,
                    title: row.get(3)?,
                    body: row.get(4)?,
                    gist: row.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(results)
    }

    /// Get embedding for a hash.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_embedding(&self, hash: &str, seq: usize) -> Result<Option<Vec<f32>>> {
        let hash_seq = format!("{hash}_{seq}");
        let result: Option<Vec<u8>> = self
            .conn
            .query_row(
                "SELECT embedding FROM vectors_vec WHERE hash_seq = ?1",
                params![hash_seq],
                |row| row.get(0),
            )
            .optional()?;

        Ok(result.map(|bytes| {
            bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect()
        }))
    }

    /// Whether any embedded vectors currently exist in the store.
    ///
    /// Returns `true` only when `vectors_vec` exists and at least one chunk
    /// embedding row is recorded in `content_vectors`, allowing callers to skip
    /// loading the local embedding model on unembedded FTS-only indexes.
    #[must_use]
    pub fn has_vectors(&self) -> bool {
        let has_table: bool = self
            .conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'",
                [],
                |_| Ok(true),
            )
            .unwrap_or(false);
        if !has_table {
            return false;
        }
        self.conn
            .query_row("SELECT 1 FROM content_vectors LIMIT 1", [], |_| Ok(true))
            .unwrap_or(false)
    }

    /// Vector similarity search across all embedded chunks, deduplicated per document.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query or embedding retrieval fails.
    pub fn search_vec(
        &self,
        query_embedding: &[f32],
        limit: usize,
        collection: Option<&str>,
    ) -> Result<Vec<SearchResult>> {
        let coll_filter = if collection.is_some() {
            "AND d.collection = ?1"
        } else {
            ""
        };

        let sql = format!(
            r"SELECT d.collection, d.path, d.title, d.hash,
                     d.modified_at, LENGTH(c.doc), c.abstract, cv.pos, v.embedding
              FROM documents d
              JOIN content c ON c.hash = d.hash
              JOIN content_vectors cv ON cv.hash = d.hash
              JOIN vectors_vec v ON v.hash_seq = d.hash || '_' || cv.seq
              WHERE d.active = 1 {coll_filter}
              ORDER BY cv.seq ASC"
        );

        let mut stmt = self.conn.prepare(&sql)?;
        let map_row = |row: &rusqlite::Row<'_>| {
            let body_len: i64 = row.get(5)?;
            let chunk_pos: i64 = row.get(7)?;
            let emb_bytes: Vec<u8> = row.get(8)?;
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                body_len as usize,
                row.get::<_, Option<String>>(6)?,
                chunk_pos.max(0) as usize,
                emb_bytes,
            ))
        };

        let rows: Vec<_> = if let Some(coll) = collection {
            stmt.query_map(params![coll], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map([], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };

        let mut emb_buf: Vec<f32> = Vec::new();
        let mut best_by_doc: HashMap<(String, String), SearchResult> = HashMap::new();
        for (coll_name, path, title, hash, modified_at, body_len, gist, chunk_pos, emb_bytes) in
            rows
        {
            emb_buf.clear();
            emb_buf.extend(
                emb_bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])),
            );
            let sim = f64::from(crate::embed::cosine_similarity(query_embedding, &emb_buf));
            let key = (coll_name.clone(), path.clone());
            let should_replace = best_by_doc.get(&key).is_none_or(|prev| {
                sim > prev.score
                    || (sim == prev.score && chunk_pos < prev.chunk_pos.unwrap_or(usize::MAX))
            });
            if should_replace {
                best_by_doc.insert(
                    key,
                    SearchResult {
                        doc: Document {
                            collection: coll_name,
                            path,
                            title,
                            hash,
                            modified_at,
                            body_len,
                            body: None,
                            gist,
                            context: None,
                        },
                        score: sim,
                        source: SearchSource::Vec,
                        chunk_pos: Some(chunk_pos),
                    },
                );
            }
        }

        let mut results: Vec<SearchResult> = best_by_doc.into_values().collect();
        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc.collection.cmp(&b.doc.collection))
                .then_with(|| a.doc.path.cmp(&b.doc.path))
        });
        results.truncate(limit);
        self.attach_context(&mut results);
        Ok(results)
    }

    /// Clear all embeddings.
    ///
    /// # Errors
    ///
    /// Returns an error if the database operation fails.
    pub fn clear_embeddings(&self) -> Result<usize> {
        let changes1 = self.conn.execute("DELETE FROM content_vectors", [])?;
        let _ = self.conn.execute("DELETE FROM vectors_vec", []);
        Ok(changes1)
    }

    /// List files in a collection, optionally filtered by path prefix.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn list_files(
        &self,
        collection: &str,
        path_prefix: Option<&str>,
    ) -> Result<Vec<FileEntry>> {
        let prefix_filter = if path_prefix.is_some() {
            "AND d.path LIKE ?2"
        } else {
            ""
        };

        let sql = format!(
            r"SELECT d.path, d.title, d.modified_at, LENGTH(c.doc)
              FROM documents d
              JOIN content c ON d.hash = c.hash
              WHERE d.collection = ?1 {prefix_filter} AND d.active = 1
              ORDER BY d.path"
        );

        let mut stmt = self.conn.prepare(&sql)?;
        let map_row = |row: &rusqlite::Row<'_>| {
            let size: i64 = row.get(3)?;
            Ok(FileEntry {
                path: row.get(0)?,
                title: row.get(1)?,
                modified_at: row.get(2)?,
                size: size as usize,
            })
        };

        let files = if let Some(prefix) = path_prefix {
            let pattern = format!("{prefix}%");
            stmt.query_map(params![collection, pattern], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        } else {
            stmt.query_map(params![collection], map_row)?
                .collect::<std::result::Result<Vec<_>, _>>()?
        };

        Ok(files)
    }

    /// Find files similar to `query` using fuzzy matching.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn find_similar_files(&self, query: &str, limit: usize) -> Result<Vec<FuzzyMatch>> {
        use fuzzy_matcher::FuzzyMatcher;
        use fuzzy_matcher::skim::SkimMatcherV2;

        let matcher = SkimMatcherV2::default();
        let query_lower = query.to_lowercase();

        let mut stmt = self
            .conn
            .prepare("SELECT collection, path FROM documents WHERE active = 1")?;

        let rows: Vec<(String, String)> = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .filter_map(std::result::Result::ok)
            .collect();

        let mut hits: Vec<FuzzyMatch> = rows
            .into_iter()
            .filter_map(|(collection, path)| {
                let display = crate::path::build_virtual(&collection, &path);
                matcher
                    .fuzzy_match(&path.to_lowercase(), &query_lower)
                    .map(|score| FuzzyMatch {
                        display,
                        path,
                        score,
                    })
            })
            .collect();

        hits.sort_by_key(|b| std::cmp::Reverse(b.score));
        hits.truncate(limit);
        Ok(hits)
    }

    /// Match files using a glob pattern.
    ///
    /// # Errors
    ///
    /// Returns an error if the glob pattern is invalid or the database query fails.
    pub fn match_files_by_glob(&self, pattern: &str) -> Result<Vec<Document>> {
        let glob_pattern = glob::Pattern::new(pattern).map_err(|e| Error::Config(e.to_string()))?;

        let mut stmt = self.conn.prepare(
            r"
            SELECT d.collection, d.path, d.title, d.hash, d.modified_at, LENGTH(c.doc), c.abstract
            FROM documents d
            JOIN content c ON d.hash = c.hash
            WHERE d.active = 1
            ",
        )?;

        let results: Vec<Document> = stmt
            .query_map([], |row| {
                let collection: String = row.get(0)?;
                let path: String = row.get(1)?;
                let title: String = row.get(2)?;
                let hash: String = row.get(3)?;
                let modified_at: String = row.get(4)?;
                let body_length: i64 = row.get(5)?;
                let gist: Option<String> = row.get(6)?;
                Ok((
                    collection,
                    path,
                    title,
                    hash,
                    modified_at,
                    body_length,
                    gist,
                ))
            })?
            .filter_map(std::result::Result::ok)
            .filter(|(_, path, _, _, _, _, _)| glob_pattern.matches(path))
            .map(
                |(collection, path, title, hash, modified_at, body_length, gist)| {
                    let context = self.config.find_context(&collection, &path).ok().flatten();

                    Document {
                        collection,
                        path,
                        title,
                        hash,
                        modified_at,
                        body_len: body_length as usize,
                        body: None,
                        gist,
                        context,
                    }
                },
            )
            .collect();

        Ok(results)
    }

    /// Get document body content by hash.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails.
    pub fn get_body_by_hash(&self, hash: &str) -> Result<Option<String>> {
        let result = self
            .conn
            .query_row(
                "SELECT doc FROM content WHERE hash = ?1",
                params![hash],
                |row| row.get(0),
            )
            .optional()?;
        Ok(result)
    }

    /// Get document body with optional line range.
    ///
    /// Returns `(text, total_lines)`.  If `from_line` or `max_lines` are
    /// provided, only that slice is returned.  Lines are 1-indexed.
    ///
    /// # Errors
    ///
    /// Returns an error if the database query fails or the document is not found.
    pub fn get_document_body(
        &self,
        collection: &str,
        path: &str,
        from_line: Option<usize>,
        max_lines: Option<usize>,
    ) -> Result<Option<(String, usize)>> {
        let Some(doc) = self.get_document(collection, path)? else {
            return Ok(None);
        };
        let body = doc.body.as_deref().unwrap_or("");
        let lines: Vec<&str> = body.lines().collect();
        let total = lines.len();

        let start = from_line.unwrap_or(1).saturating_sub(1).min(total);
        let count = max_lines.unwrap_or(total - start);
        let end = (start + count).min(total);

        let text = lines[start..end].join("\n");
        Ok(Some((text, total)))
    }

    /// Serialize expanded queries into a cacheable string format.
    fn serialize_queries(queries: &[search::Query]) -> String {
        queries
            .iter()
            .map(|q| {
                let kind = match q.kind {
                    search::QueryType::Lex => "lex",
                    search::QueryType::Vec => "vec",
                    search::QueryType::Hyde => "hyde",
                };
                format!("{kind}: {}", q.text)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Expand the user query into multiple sub-queries using LLM or cache.
    fn expand_queries(
        &self,
        query: &str,
        fts_scores: &[f64],
        generator: Option<&dyn crate::generate::QueryExpander>,
    ) -> Vec<search::Query> {
        if search::has_strong_signal(fts_scores) || generator.is_none() {
            return search::Query::expand_simple(query);
        }

        let cache_key = Self::cache_key("expand", query);
        if let Ok(Some(cached)) = self.cache_get(&cache_key) {
            return search::Query::from_llm_output(&cached, query);
        }

        // Safety: generator.is_none() is handled by early return above.
        let engine = generator.unwrap_or_else(|| unreachable!());
        let Ok(expanded) = engine.expand_query(query, true) else {
            return search::Query::expand_simple(query);
        };

        // Cache the raw LLM output for next time.
        let raw = Self::serialize_queries(&expanded);
        let _ = self.cache_set(&cache_key, &raw);
        expanded
    }

    /// Apply reranking to the top results using the cross-encoder.
    ///
    /// Instead of sending full document bodies, extracts a focused snippet
    /// around query terms (~4000 chars ≈ 1024 tokens) so the reranker sees
    /// the most relevant portion.  After reranking, blends the reranker
    /// score with the original RRF positional rank to avoid the reranker
    /// completely overriding good fusion results.
    fn apply_reranking(
        &self,
        query: &str,
        results: &mut Vec<SearchResult>,
        limit: usize,
        ranker: &crate::rerank::RerankEngine,
    ) {
        /// Max snippet chars for the reranker (~1024 tokens at 4 chars/token).
        const RERANK_SNIPPET_CHARS: usize = 4000;

        let top_n = results.len().min(limit * 2);
        let candidates: Vec<(String, String, Option<String>)> = results[..top_n]
            .iter()
            .filter_map(|r| {
                let body = self.get_body_by_hash(&r.doc.hash).ok()??;
                // Extract the most relevant snippet instead of full body.
                let snippet =
                    search::extract_snippet(&body, query, RERANK_SNIPPET_CHARS, r.chunk_pos);
                Some((
                    r.doc.display_path(),
                    snippet.text,
                    Some(r.doc.title.clone()),
                ))
            })
            .collect();

        if candidates.is_empty() {
            return;
        }
        let Ok(scored) = ranker.rerank(query, &candidates) else {
            return;
        };

        // Position-aware score blending: merge reranker score with RRF rank.
        let mut ranked_output: Vec<SearchResult> = Vec::with_capacity(scored.len());
        for s in &scored {
            if let Some(pos) = results.iter().position(|r| r.doc.display_path() == s.key) {
                let mut r = results.swap_remove(pos);
                let rrf_score = r.score;
                let rerank_score = f64::from(s.score);
                // Blend weight based on original RRF rank position.
                let blend = match pos {
                    0..=2 => 0.75,
                    3..=9 => 0.60,
                    _ => 0.40,
                };
                r.score = (1.0_f64 - blend).mul_add(rrf_score, blend * rerank_score);
                ranked_output.push(r);
            }
        }
        // Re-sort by blended score.
        ranked_output.sort_by(|a, b| b.score.total_cmp(&a.score));
        ranked_output.append(results);
        *results = ranked_output;
    }

    /// Structured hybrid search with automatic LLM query expansion.
    ///
    /// 1. Run initial FTS with the raw query.
    /// 2. If a [`GenerationEngine`](crate::generate::GenerationEngine) is
    ///    provided *and* the initial FTS lacks a strong signal, expand the
    ///    query into multiple sub-queries (lex / vec / hyde).
    /// 3. Run FTS + vector search for each sub-query, collecting ranked
    ///    key lists.
    /// 4. Fuse all lists with Reciprocal Rank Fusion (RRF).
    /// 5. Optionally rerank the top candidates with a
    ///    [`RerankEngine`](crate::rerank::RerankEngine).
    /// 6. Return the final `SearchResult` list, scored and sorted.
    ///
    /// # Errors
    ///
    /// Returns an error if any database query or embedding operation fails.
    pub fn structured_search(
        &self,
        query: &str,
        limit: usize,
        collection: Option<&str>,
        embed: &mut crate::embed::EmbeddingEngine,
        generator: Option<&dyn crate::generate::QueryExpander>,
        reranker: Option<&crate::rerank::RerankEngine>,
    ) -> Result<Vec<SearchResult>> {
        let fetch_limit = limit * 3;

        let initial_fts = self
            .search_fts(query, fetch_limit, collection)
            .ok()
            .unwrap_or_default();
        let fts_scores: Vec<f64> = initial_fts.iter().map(|r| r.score).collect();
        let queries = self.expand_queries(query, &fts_scores, generator);

        Ok(self.execute_search_pipeline(
            query,
            &queries,
            initial_fts,
            limit,
            collection,
            embed,
            reranker,
        ))
    }

    /// Search with pre-expanded queries, skipping LLM expansion.
    ///
    /// Use this when the caller (e.g. an MCP tool or external LLM) has
    /// already generated query variations.  Accepts a raw query for the
    /// initial FTS probe plus a list of typed sub-queries.
    ///
    /// # Errors
    ///
    /// Returns an error if any database query or embedding operation fails.
    pub fn search_with_queries(
        &self,
        query: &str,
        queries: &[search::Query],
        limit: usize,
        collection: Option<&str>,
        embed: &mut crate::embed::EmbeddingEngine,
        reranker: Option<&crate::rerank::RerankEngine>,
    ) -> Result<Vec<SearchResult>> {
        let fetch_limit = limit * 3;
        let initial_fts = self
            .search_fts(query, fetch_limit, collection)
            .ok()
            .unwrap_or_default();

        Ok(self.execute_search_pipeline(
            query,
            queries,
            initial_fts,
            limit,
            collection,
            embed,
            reranker,
        ))
    }

    /// Shared search pipeline: FTS + sub-queries → RRF → rerank.
    #[allow(clippy::too_many_arguments)]
    fn execute_search_pipeline(
        &self,
        query: &str,
        queries: &[search::Query],
        initial_fts: Vec<SearchResult>,
        limit: usize,
        collection: Option<&str>,
        embed: &mut crate::embed::EmbeddingEngine,
        reranker: Option<&crate::rerank::RerankEngine>,
    ) -> Vec<SearchResult> {
        let fetch_limit = limit * 3;

        let mut all_lists: Vec<Vec<String>> = Vec::new();
        let mut all_weights: Vec<f64> = Vec::new();
        let mut result_map: HashMap<String, SearchResult> = HashMap::new();

        // Helper: collect search results into the shared map and ranked list.
        let mut collect = |results: Vec<SearchResult>, weight: f64| {
            let keys: Vec<String> = results.iter().map(|r| r.doc.display_path()).collect();
            for r in results {
                result_map.entry(r.doc.display_path()).or_insert(r);
            }
            if !keys.is_empty() {
                all_lists.push(keys);
                all_weights.push(weight);
            }
        };

        collect(initial_fts, 1.0);

        let has_vecs = self.has_vectors();
        for q in queries {
            match q.kind {
                search::QueryType::Lex => {
                    if let Ok(hits) = self.search_fts(&q.text, fetch_limit, collection) {
                        collect(hits, 0.8);
                    }
                }
                search::QueryType::Vec | search::QueryType::Hyde => {
                    if has_vecs
                        && let Ok(emb) = embed.embed_query(&q.text)
                        && let Ok(hits) = self.search_vec(&emb, fetch_limit, collection)
                    {
                        collect(hits, 1.0);
                    }
                }
            }
        }

        // RRF fusion.
        let list_refs: Vec<&[String]> = all_lists.iter().map(Vec::as_slice).collect();
        let fused = search::rrf(&list_refs, Some(&all_weights), 60);

        let mut results: Vec<SearchResult> = fused
            .iter()
            .filter_map(|hit| {
                result_map.remove(&hit.key).map(|mut r| {
                    r.score = hit.score;
                    r
                })
            })
            .collect();

        // Normalize RRF scores to [0, 1] so the reranker blend (which mixes
        // RRF + reranker at 0.25/0.75 weights) gets both inputs on the same
        // scale instead of RRF being two orders of magnitude smaller.
        let rrf_scores: Vec<f64> = results.iter().map(|r| r.score).collect();
        let normalized = search::normalize_scores(&rrf_scores);
        for (r, ns) in results.iter_mut().zip(normalized) {
            r.score = ns;
        }

        // Optional reranking.
        if let Some(ranker) = reranker {
            self.apply_reranking(query, &mut results, limit, ranker);
        }

        results.truncate(limit);
        self.attach_context(&mut results);
        results
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;
    use crate::collections::ConfigManager;
    use crate::ingest::ingest_collection;

    fn open_store() -> (tempfile::TempDir, Store) {
        let dir = tempdir().expect("tempdir");
        let db = dir.path().join("t.sqlite");
        let store = Store::open(&db, ConfigManager::new("test")).expect("open store");
        (dir, store)
    }

    #[test]
    fn backup_database_creates_bak_file() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("index.sqlite");
        fs::write(&db, b"hello").unwrap();
        let bak = Store::backup_database(&db).unwrap();
        assert!(bak.exists(), "backup file must exist");
        assert!(
            bak.to_string_lossy().contains(".bak-"),
            "backup name must include .bak-"
        );
        assert_eq!(fs::read(&bak).unwrap(), b"hello");
    }

    /// Regression for the 2026-07 mass-deletion incident.
    ///
    /// Root cause: `cleanup_orphaned_content` filtered on `active = 1`, so
    /// content referenced only by inactive docs was deleted, and the
    /// `documents → content ON DELETE CASCADE` foreign key then hard-deleted
    /// those inactive document rows. This proves both fixes hold: cleanup no
    /// longer treats inactive-referenced content as orphaned, and the inactive
    /// document row AND its content row survive a full reindex + cleanup.
    #[test]
    fn inactive_documents_survive_full_reindex() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        fs::write(root.join("live.md"), "# live\nbody live").unwrap();
        let stale_body = "# stale\nbody stale";
        fs::write(root.join("stale.md"), stale_body).unwrap();

        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        let stale_hash = Store::hash_content(stale_body);

        // A prior scan deactivated stale.md; the file is now gone from disk.
        store.deactivate_document("c", "stale.md").unwrap();
        fs::remove_file(root.join("stale.md")).unwrap();
        assert_eq!(store.get_active_document_paths("c").unwrap().len(), 1);

        // Routine reindex (no --prune): stale is already inactive so it is
        // absent from active_paths and ingest never touches it; orphan cleanup
        // is gated behind --prune (see do_reindex).
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        // The exact operation that destroyed the KB — run it explicitly to
        // prove fix A: content referenced by an inactive doc is NOT orphaned.
        let reclaimed = store.cleanup_orphaned_content().unwrap();
        assert_eq!(
            reclaimed, 0,
            "inactive doc content must not be treated as orphaned"
        );

        assert!(
            store.document_exists("c", "stale.md").unwrap(),
            "inactive document row must survive"
        );
        assert!(
            store.content_exists(&stale_hash).unwrap(),
            "inactive document content row must survive"
        );
    }

    /// `cleanup_orphaned_content` reclaims only content referenced by ZERO
    /// documents. Inactive-referenced content survives; once the inactive doc
    /// rows are hard-deleted, the now-truly-orphaned content is reclaimed and
    /// the RESTRICT foreign key never blocks it.
    #[test]
    fn cleanup_reclaims_only_unreferenced_content() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        let body = "# Solo\nbody text";
        fs::write(root.join("a.md"), body).unwrap();

        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        let hash = Store::hash_content(body);

        // Referenced by the active doc → not orphaned.
        assert_eq!(store.cleanup_orphaned_content().unwrap(), 0);
        assert!(store.content_exists(&hash).unwrap());

        // Deactivate → content still referenced by the inactive row.
        store.deactivate_document("c", "a.md").unwrap();
        assert_eq!(
            store.cleanup_orphaned_content().unwrap(),
            0,
            "inactive-referenced content must survive"
        );
        assert!(store.content_exists(&hash).unwrap());

        // Hard-delete the inactive doc row → content now has zero refs.
        assert_eq!(store.delete_inactive_documents().unwrap(), 1);
        assert_eq!(
            store.cleanup_orphaned_content().unwrap(),
            1,
            "zero-ref content is reclaimed"
        );
        assert!(!store.content_exists(&hash).unwrap());
    }

    // ── Lifecycle (ADR-0004): 30-day deactivation window ─────────────────────

    use std::time::{Duration, SystemTime};

    fn rfc3339(t: SystemTime) -> String {
        humantime::format_rfc3339_seconds(t).to_string()
    }

    /// A newly-deactivated doc (deactivated_at ≈ now) is inside the 30-day
    /// buffer and must survive a routine reindex's purge step.
    #[test]
    fn newly_deactivated_survives_within_window() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        fs::write(root.join("a.md"), "# A\nbody").unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        let hash = Store::hash_content("# A\nbody");

        store.deactivate_document("c", "a.md").unwrap();

        // Routine reindex purge cutoff = now − 30d. deactivated_at=now > cutoff.
        let cutoff = rfc3339(SystemTime::now() - Duration::from_secs(30 * 86_400));
        let purged = store.purge_inactive_older_than(&cutoff).unwrap();
        assert_eq!(purged, 0, "newly-deactivated doc must survive the window");

        assert!(store.document_exists("c", "a.md").unwrap());
        assert!(store.content_exists(&hash).unwrap());
    }

    /// A doc deactivated 31 days ago is purged by the reindex purge step; its
    /// content is reclaimed only because no other document references the hash.
    #[test]
    fn old_inactive_is_purged_and_content_reclaimed() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        let body = "# Stale\nbody";
        fs::write(root.join("a.md"), body).unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        let hash = Store::hash_content(body);

        let now = SystemTime::now();
        store
            .deactivate_document_at(
                "c",
                "a.md",
                &rfc3339(now - Duration::from_secs(31 * 86_400)),
            )
            .unwrap();

        // content still referenced → not reclaimable yet.
        assert!(store.content_exists(&hash).unwrap());

        let cutoff = rfc3339(now - Duration::from_secs(30 * 86_400));
        assert_eq!(store.purge_inactive_older_than(&cutoff).unwrap(), 1);

        // doc row gone → content now has zero refs → cleanup reclaims it.
        assert!(!store.document_exists("c", "a.md").unwrap());
        assert_eq!(store.cleanup_orphaned_content().unwrap(), 1);
        assert!(!store.content_exists(&hash).unwrap());
    }

    /// Old inactive doc whose content is STILL referenced by another live doc:
    /// the doc row is purged but the content survives (shared hash).
    #[test]
    fn old_inactive_purged_but_shared_content_survives() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        // Two files with byte-identical content → same content hash.
        let body = "# Same\nidentical body";
        fs::write(root.join("a.md"), body).unwrap();
        fs::write(root.join("b.md"), body).unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        let hash = Store::hash_content(body);

        let now = SystemTime::now();
        store
            .deactivate_document_at(
                "c",
                "a.md",
                &rfc3339(now - Duration::from_secs(31 * 86_400)),
            )
            .unwrap();

        let cutoff = rfc3339(now - Duration::from_secs(30 * 86_400));
        assert_eq!(store.purge_inactive_older_than(&cutoff).unwrap(), 1);

        // b.md still references the content → must survive.
        assert_eq!(store.cleanup_orphaned_content().unwrap(), 0);
        assert!(store.content_exists(&hash).unwrap());
        assert!(store.document_exists("c", "b.md").unwrap());
    }

    /// Re-adding a file within the 30-day window reactivates it (active=1) and
    /// clears `deactivated_at` back to NULL.
    #[test]
    fn readd_within_window_reactivates_and_clears_timestamp() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        fs::write(root.join("a.md"), "# A\nbody").unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        store.deactivate_document("c", "a.md").unwrap();
        assert_eq!(store.get_active_document_paths("c").unwrap().len(), 0);

        // Re-ingest: file is back on disk, find_active_document returns None
        // (it only sees active rows), so ingest re-inserts → ON CONFLICT
        // reactivates and clears deactivated_at.
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();
        assert_eq!(store.get_active_document_paths("c").unwrap().len(), 1);

        // deactivated_at must be NULL again (would otherwise age into a purge).
        let ts: Option<String> = store
            .conn
            .query_row(
                "SELECT deactivated_at FROM documents WHERE collection='c' AND path='a.md'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(ts.is_none(), "reactivation must clear deactivated_at");
    }

    /// `--prune` purges ALL inactive docs regardless of age (manual clean slate).
    #[test]
    fn prune_purges_all_inactive_immediately() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        fs::write(root.join("a.md"), "# A\nbody").unwrap();
        fs::write(root.join("b.md"), "# B\nbody").unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        // One freshly deactivated (inside window), one back-dated.
        store.deactivate_document("c", "a.md").unwrap();
        store
            .deactivate_document_at(
                "c",
                "b.md",
                &rfc3339(SystemTime::now() - Duration::from_secs(60 * 86_400)),
            )
            .unwrap();

        // --prune path uses delete_inactive_documents (all inactive, any age).
        let purged = store.delete_inactive_documents().unwrap();
        assert_eq!(purged, 2);
        assert!(!store.document_exists("c", "a.md").unwrap());
        assert!(!store.document_exists("c", "b.md").unwrap());
    }

    // ── Snapshot (ADR-0004 §5) ──────────────────────────────────────────────

    #[test]
    fn snapshot_exports_consistent_copy() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        fs::write(root.join("a.md"), "# A\nbody a").unwrap();
        fs::write(root.join("b.md"), "# B\nbody b").unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        let snapshot_path = _db_dir.path().join("snap.sqlite");
        store.snapshot(&snapshot_path).unwrap();

        assert!(snapshot_path.exists(), "snapshot file must exist");
        assert!(
            snapshot_path.metadata().unwrap().len() > 0,
            "snapshot must not be empty"
        );

        let integrity = Store::verify_snapshot(&snapshot_path).unwrap();
        assert_eq!(integrity, "ok", "snapshot integrity must pass");

        // Same doc count as source.
        let snap_store = Store::open_path(&snapshot_path).unwrap();
        let src_count = store.count_active_documents().unwrap();
        let snap_count = snap_store.count_active_documents().unwrap();
        assert_eq!(src_count, snap_count, "doc counts must match");
    }

    #[test]
    fn snapshot_overwrites_existing() {
        let (_db_dir, store) = open_store();
        let coll = tempdir().unwrap();
        let root = coll.path();
        fs::write(root.join("a.md"), "# A\nbody").unwrap();
        ingest_collection(&store, "c", root, "**/*.md", false, false).unwrap();

        let sp = _db_dir.path().join("snap.sqlite");
        store.snapshot(&sp).unwrap();

        // Overwrite with same state.
        store.snapshot(&sp).unwrap();
        assert!(
            sp.metadata().unwrap().len() > 0,
            "overwritten snapshot must still have data",
        );
        assert_eq!(
            Store::verify_snapshot(&sp).unwrap(),
            "ok",
            "overwritten snapshot must pass integrity",
        );
    }

    // ── Trigger idempotency ─────────────────────────────────────────────────

    #[test]
    fn create_fts_triggers_is_idempotent() {
        // Call create_fts_triggers twice — must not crash or leave duplicates.
        let dir = tempdir().unwrap();
        let db = dir.path().join("t.sqlite");
        let store = Store::open(&db, ConfigManager::new("test")).unwrap();

        // First call already ran during Store::open → user_version is 2.
        // Second call must be a no-op.
        store.create_fts_triggers().unwrap(); // must not crash

        // Verify triggers exist exactly once.
        let count: i64 = store
            .conn
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='trigger' AND name LIKE 'documents_%'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 3, "exactly 3 FTS triggers must exist");
    }

    #[test]
    fn search_vec_scores_all_chunks_and_deduplicates_per_document() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("t.sqlite");
        let store = Store::open(&db, ConfigManager::new("test")).unwrap();

        let body = "# Doc\nfirst part.\n\nsecond part with deep answer.";
        let hash = Store::hash_content(body);
        store
            .insert_content(&hash, body, None, "2026-01-01T00:00:00Z")
            .unwrap();
        store
            .insert_document(
                "c",
                "doc.md",
                "Doc",
                &hash,
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
            )
            .unwrap();

        let chunks = vec![
            ChunkEmbedding::new(0usize, vec![1.0_f32, 0.0, 0.0]),
            ChunkEmbedding::new(18usize, vec![0.0_f32, 1.0, 0.0]),
        ];
        store
            .replace_embeddings_for_hash(&hash, &chunks, "test-model", "2026-01-01T00:00:00Z")
            .unwrap();

        let hits = store.search_vec(&[0.0, 1.0, 0.0], 10, None).unwrap();
        assert_eq!(
            hits.len(),
            1,
            "document should be deduplicated to best chunk"
        );
        assert_eq!(hits[0].chunk_pos, Some(18));
        assert!((hits[0].score - 1.0).abs() < 1e-6);

        // Replacing with 1 chunk cleans out seq=1 from both tables.
        store
            .replace_embeddings_for_hash(
                &hash,
                &[ChunkEmbedding::new(0usize, vec![1.0_f32, 0.0, 0.0])],
                "test-model",
                "2026-01-01T00:00:01Z",
            )
            .unwrap();
        let remaining_vec: i64 = store
            .conn
            .query_row("SELECT COUNT(*) FROM vectors_vec", [], |r| r.get(0))
            .unwrap();
        assert_eq!(remaining_vec, 1);

        // Validation rejects empty and mismatched embedding dimensions without clobbering existing data.
        assert!(
            store
                .replace_embeddings_for_hash(
                    &hash,
                    &[ChunkEmbedding::new(0, vec![])],
                    "test-model",
                    "2026-01-01T00:00:02Z",
                )
                .is_err()
        );
        assert!(
            store
                .replace_embeddings_for_hash(
                    &hash,
                    &[
                        ChunkEmbedding::new(0, vec![1.0, 0.0, 0.0]),
                        ChunkEmbedding::new(10, vec![1.0, 0.0]),
                    ],
                    "test-model",
                    "2026-01-01T00:00:03Z",
                )
                .is_err()
        );

        // Equal-score documents sort deterministically by (collection, path).
        let body_a = "other body";
        let hash_a = Store::hash_content(body_a);
        store
            .insert_content(&hash_a, body_a, None, "2026-01-01T00:00:00Z")
            .unwrap();
        store
            .insert_document(
                "c",
                "a.md",
                "A",
                &hash_a,
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
            )
            .unwrap();
        store
            .replace_embeddings_for_hash(
                &hash_a,
                &[ChunkEmbedding::new(0, vec![1.0, 0.0, 0.0])],
                "test-model",
                "2026-01-01T00:00:00Z",
            )
            .unwrap();
        let tied = store.search_vec(&[1.0, 0.0, 0.0], 10, None).unwrap();
        assert_eq!(tied.len(), 2);
        assert_eq!(tied[0].doc.path, "a.md");
        assert_eq!(tied[1].doc.path, "doc.md");
    }

    #[test]
    fn search_fts_matches_collection_context_and_refreshes() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("t.sqlite");
        let store = Store::open(&db, ConfigManager::new("nonexistent-test-idx")).unwrap();

        let body = "Standard troubleshooting notes.";
        let hash = Store::hash_content(body);
        store
            .insert_content(&hash, body, None, "2026-01-01T00:00:00Z")
            .unwrap();
        store
            .insert_document(
                "docs",
                "guide.md",
                "Troubleshooting",
                &hash,
                "2026-01-01T00:00:00Z",
                "2026-01-01T00:00:00Z",
            )
            .unwrap();

        assert!(
            store
                .search_fts("xanaducontexttoken", 10, None)
                .unwrap()
                .is_empty(),
            "baseline doc should not match unseen context token"
        );

        store
            .conn
            .execute(
                "UPDATE documents SET context = ?1 WHERE path = 'guide.md'",
                params!["Architecture handbook mentioning xanaducontexttoken"],
            )
            .unwrap();

        let hits = store.search_fts("xanaducontexttoken", 10, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc.path, "guide.md");

        // Refreshing against empty config clears synthetic context and syncs FTS5.
        let cleared = store.refresh_contexts().unwrap();
        assert_eq!(cleared, 1);
        assert!(
            store
                .search_fts("xanaducontexttoken", 10, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn fts_v1_migrates_to_v2_and_passes_integrity_check() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("legacy.sqlite");
        {
            let conn = Connection::open(&db).unwrap();
            conn.execute_batch(
                r"
                CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, abstract TEXT, created_at TEXT NOT NULL);
                CREATE TABLE documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    collection TEXT NOT NULL,
                    path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    modified_at TEXT NOT NULL,
                    active INTEGER NOT NULL DEFAULT 1,
                    deactivated_at TEXT,
                    UNIQUE(collection, path)
                );
                CREATE VIRTUAL TABLE documents_fts USING fts5(filepath, title, body, tokenize='porter unicode61');
                CREATE TABLE content_vectors (hash TEXT NOT NULL, seq INTEGER NOT NULL DEFAULT 0, pos INTEGER NOT NULL DEFAULT 0, model TEXT NOT NULL, embedded_at TEXT NOT NULL, PRIMARY KEY (hash, seq));
                INSERT INTO content (hash, doc, abstract, created_at) VALUES ('h1', 'legacy body text', NULL, '2026-01-01T00:00:00Z');
                INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('c', 'old.md', 'Legacy', 'h1', '2026-01-01T00:00:00Z', '2026-01-01T00:00:00Z', 1);
                PRAGMA user_version = 1;
                ",
            )
            .unwrap();
        }

        let store = Store::open(&db, ConfigManager::new("nonexistent-test-idx")).unwrap();
        let ver: i64 = store
            .conn
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, 2);

        store
            .conn
            .execute(
                "INSERT INTO documents_fts(documents_fts) VALUES('integrity-check')",
                [],
            )
            .unwrap();

        let hits = store.search_fts("legacy body", 10, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc.path, "old.md");
    }

    #[test]
    fn busy_timeout_is_set() {
        let dir = tempdir().unwrap();
        let db = dir.path().join("t.sqlite");
        // Open with a known env var value.
        unsafe {
            std::env::set_var("QMD_SQLITE_BUSY_TIMEOUT", "5000");
        }
        let store = Store::open(&db, ConfigManager::new("test")).unwrap();

        let timeout: i64 = store
            .conn
            .query_row("PRAGMA busy_timeout", [], |r| r.get(0))
            .unwrap();
        assert_eq!(timeout, 5000);

        unsafe {
            std::env::remove_var("QMD_SQLITE_BUSY_TIMEOUT");
        }
    }

    #[test]
    fn has_vectors_tracks_actual_chunk_rows() {
        let (_dir, store) = open_store();
        assert!(!store.has_vectors());

        let doc_body = "# Vec\nSome body";
        let hash = Store::hash_content(doc_body);
        store
            .insert_content(&hash, doc_body, None, "2026-01-01")
            .unwrap();
        store
            .insert_document("c", "vec.md", "Vec", &hash, "2026-01-01", "2026-01-01")
            .unwrap();
        store.ensure_vector_table(3).unwrap();
        assert!(
            !store.has_vectors(),
            "empty vectors_vec table must still report false"
        );

        let chunks = vec![ChunkEmbedding::new(0, vec![1.0, 0.0, 0.0])];
        store
            .replace_embeddings_for_hash(&hash, &chunks, "test-model", "2026-01-01")
            .unwrap();
        assert!(store.has_vectors());
    }
}
