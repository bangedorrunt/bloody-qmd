// governed-by: docs/decisions/0002-integrate-paperclip-arxiv-concepts.md

//! QMD CLI — powered by the qmd library.
//!
//! Interface is compatible with tobi/qmd v1.0.7.
//! All commands delegate to [`qmd::Store`], [`qmd::ingest`], and the
//! search/embed pipeline.  No raw SQL or duplicate logic lives here.

#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::missing_docs_in_private_items,
    clippy::too_many_arguments
)]

mod mcp;
mod sql;

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context as _, Result, bail};
use clap::{Parser, Subcommand};
use colored::Colorize as _;
use qmd::collections::{is_valid_name, tilde_path};
use qmd::formatter::{Format, FormatOptions, format_document, format_results};
use qmd::{Store, search};
use serde_json::json;

// ──────────────────────────────────────────────────────────────────────────────
// CLI definition
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Parser)]
#[command(
    name = "qmd",
    about = "Local knowledge-base search engine",
    version,
    propagate_version = true
)]
struct Cli {
    /// Index name (maps to ~/.cache/qmd/<index>.sqlite).
    #[arg(long, global = true)]
    index: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
#[non_exhaustive]
enum Commands {
    /// Add a directory to the index and run initial ingestion.
    Add {
        /// Path to directory or file (default: current directory).
        path: Option<PathBuf>,
        /// Collection name (defaults to directory name).
        #[arg(long)]
        name: Option<String>,
        /// Glob pattern for files to include.
        #[arg(long, default_value = "**/*.md")]
        mask: String,
    },

    /// Manage collections (add / list / remove / rename).
    Collection {
        #[command(subcommand)]
        cmd: CollectionCommands,
    },

    /// List all indexed collections (alias for `collection list`).
    Collections,

    /// Remove a collection from the index.
    Remove {
        /// Collection name.
        name: String,
        /// Skip confirmation prompt.
        #[arg(long, short)]
        yes: bool,
    },

    /// Incrementally re-index one or all collections.
    Index {
        /// Collection to re-index (omit for all).
        name: Option<String>,
        /// Force deactivation of removed files (bypass the cliff guard) and
        /// immediately purge ALL inactive docs (ignore the 30-day buffer).
        #[arg(long)]
        prune: bool,
        /// Re-insert every document even when its content hash is unchanged,
        /// regenerating derived fields (e.g. the gist). Needed after ingest
        /// logic changes; incremental scans otherwise skip every doc.
        #[arg(long)]
        force: bool,
    },

    /// Re-index all collections, optionally pulling from git first.
    Update {
        /// Run `git pull` in each collection directory before re-indexing.
        #[arg(long)]
        pull: bool,
        /// Force deactivation of removed files (bypass the cliff guard) and
        /// immediately purge ALL inactive docs (ignore the 30-day buffer).
        #[arg(long)]
        prune: bool,
    },

    /// Manage per-directory context annotations.
    Context {
        #[command(subcommand)]
        cmd: ContextCommands,
    },

    /// Full-text BM25 search.
    Search {
        /// Search query.
        query: String,
        /// Limit to specific collections (can be repeated: -c notes -c docs).
        #[arg(long, short = 'c')]
        collection: Vec<String>,
        /// Number of results (default: 5, or 20 with --json/--files).
        #[arg(long, short = 'n')]
        n: Option<usize>,
        /// Return all results without a limit.
        #[arg(long)]
        all: bool,
        /// Show full document content in results.
        #[arg(long)]
        full: bool,
        /// Add line numbers to output.
        #[arg(long)]
        line_numbers: bool,
        /// Minimum score threshold (0.0–1.0).
        #[arg(long)]
        min_score: Option<f64>,
        /// Use LLM query expansion + vector search (hybrid deep search).
        #[arg(long)]
        deep: bool,
        // Output format flags (mutually exclusive in practice)
        /// Output as JSON.
        #[arg(long)]
        json: bool,
        /// Output as Markdown.
        #[arg(long)]
        md: bool,
        /// Output as CSV.
        #[arg(long)]
        csv: bool,
        /// Output as XML.
        #[arg(long)]
        xml: bool,
        /// Output file paths only (docid,score,filepath,context).
        #[arg(long)]
        files: bool,
        /// Show score traces (explain results).
        #[arg(long)]
        explain: bool,
    },

    /// Semantic vector search.
    Vsearch {
        /// Search query.
        query: String,
        /// Limit to specific collections (can be repeated).
        #[arg(long, short = 'c')]
        collection: Vec<String>,
        /// Number of results (default: 5, or 20 with --json/--files).
        #[arg(long, short = 'n')]
        n: Option<usize>,
        /// Return all results without a limit.
        #[arg(long)]
        all: bool,
        /// Show full document content in results.
        #[arg(long)]
        full: bool,
        /// Add line numbers to output.
        #[arg(long)]
        line_numbers: bool,
        /// Minimum score threshold (default: 0.3).
        #[arg(long)]
        min_score: Option<f64>,
        // Output format flags
        /// Output as JSON.
        #[arg(long)]
        json: bool,
        /// Output as Markdown.
        #[arg(long)]
        md: bool,
        /// Output as CSV.
        #[arg(long)]
        csv: bool,
        /// Output as XML.
        #[arg(long)]
        xml: bool,
        /// Output file paths only.
        #[arg(long)]
        files: bool,
        /// Show score traces (explain results).
        #[arg(long)]
        explain: bool,
    },

    /// Hybrid BM25 + vector search with LLM query expansion and reranking.
    Query {
        /// Search query.
        query: String,
        /// Limit to specific collections (can be repeated).
        #[arg(long, short = 'c')]
        collection: Vec<String>,
        /// Number of results (default: 5, or 20 with --json/--files).
        #[arg(long, short = 'n')]
        n: Option<usize>,
        /// Return all results without a limit.
        #[arg(long)]
        all: bool,
        /// Show full document content in results.
        #[arg(long)]
        full: bool,
        /// Add line numbers to output.
        #[arg(long)]
        line_numbers: bool,
        /// Minimum score threshold (0.0–1.0).
        #[arg(long)]
        min_score: Option<f64>,
        // Output format flags
        /// Output as JSON.
        #[arg(long)]
        json: bool,
        /// Output as Markdown.
        #[arg(long)]
        md: bool,
        /// Output as CSV.
        #[arg(long)]
        csv: bool,
        /// Output as XML.
        #[arg(long)]
        xml: bool,
        /// Output file paths only.
        #[arg(long)]
        files: bool,
        /// Show score traces (explain results).
        #[arg(long)]
        explain: bool,
    },

    /// Generate embeddings for un-embedded documents.
    Embed {
        /// Re-embed all (even already embedded) documents.
        #[arg(long, short = 'f')]
        force: bool,
        /// Max total duration in minutes (0 = no cap).
        /// Also configurable via QMD_EMBED_MAX_DURATION_MS env var.
        #[arg(long, default_value_t = 30)]
        timeout: u64,
    },

    /// Retrieve a document by path, docid, or `collection/path`.
    /// Append `:N` to start at a specific line (e.g. `doc.md:42`).
    Get {
        /// Document identifier (path, collection/path, qmd://collection/path, or #docid).
        docid: String,
        /// Maximum lines to return.
        #[arg(long, short = 'l')]
        l: Option<usize>,
        /// First line to return (1-indexed).
        #[arg(long)]
        from: Option<usize>,
        /// Add line numbers to output.
        #[arg(long)]
        line_numbers: bool,
        /// Print full body (default: first 500 chars).
        #[arg(long)]
        full: bool,
        /// Output format flag.
        #[arg(long)]
        json: bool,
        /// Output as Markdown.
        #[arg(long)]
        md: bool,
    },

    /// Retrieve multiple documents by glob pattern or comma-separated list.
    MultiGet {
        /// Glob pattern (e.g. `notes/**`) or CSV list of paths/docids.
        pattern: String,
        /// Maximum lines per document.
        #[arg(long, short = 'l')]
        l: Option<usize>,
        /// Skip files larger than N bytes (default: 10240).
        #[arg(long, default_value = "10240")]
        max_bytes: usize,
        /// Output as JSON.
        #[arg(long)]
        json: bool,
        /// Output as Markdown.
        #[arg(long)]
        md: bool,
        /// Output as CSV.
        #[arg(long)]
        csv: bool,
        /// Output as XML.
        #[arg(long)]
        xml: bool,
        /// Output file paths only.
        #[arg(long)]
        files: bool,
    },

    /// List files in a collection or virtual path.
    Ls {
        /// Collection name, `collection/path`, or `qmd://collection/path` (omit for all collections).
        path: Option<String>,
    },

    /// Remove orphaned content and inactive documents, then vacuum the DB.
    Cleanup,

    /// Show index status and health.
    Status,

    /// Validate index health: collection paths, model pin, DB, vectors.
    Doctor,

    /// Start the MCP (Model Context Protocol) server.
    Mcp {
        #[command(subcommand)]
        cmd: Option<McpCommands>,
        /// Use HTTP transport instead of stdio.
        #[arg(long)]
        http: bool,
        /// Run as background daemon (requires --http).
        #[arg(long)]
        daemon: bool,
        /// HTTP port (default: 8181).
        #[arg(long, default_value = "8181")]
        port: u16,
    },

    /// Start the MCP server (alias for `mcp`).
    Serve,

    /// Download AI models for embed/rerank/generation.
    Pull {
        /// Refresh already-cached models.
        #[arg(long)]
        refresh: bool,
    },

    /// Manage local AI model files.
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },

    /// Execute a raw SQL query against the index database.
    Sql {
        /// SQL query to execute.
        query: String,
    },

    /// Export a checkpointed SQLite snapshot for consumer hosts.
    /// See ADR-0004 §5 for the multi-host topology.
    Snapshot {
        /// Target path (default: ~/.cache/qmd/index.shared.sqlite).
        path: Option<PathBuf>,
    },
}

// ── Collection sub-commands ───────────────────────────────────────────────────

#[derive(Subcommand)]
enum CollectionCommands {
    /// Add a directory as a new collection.
    Add {
        /// Path to directory or file (default: current directory).
        path: Option<PathBuf>,
        /// Collection name (defaults to directory name).
        #[arg(long)]
        name: Option<String>,
        /// Glob pattern for files to include.
        #[arg(long, default_value = "**/*.md")]
        mask: String,
    },
    /// List all indexed collections.
    List,
    /// Remove a collection (alias: rm).
    Remove {
        /// Collection name.
        name: String,
    },
    /// Remove a collection (alias for remove).
    #[command(name = "rm")]
    Rm {
        /// Collection name.
        name: String,
    },
    /// Rename a collection (alias: mv).
    Rename {
        /// Current collection name.
        old_name: String,
        /// New collection name.
        new_name: String,
    },
    /// Rename a collection (alias for rename).
    #[command(name = "mv")]
    Mv {
        /// Current collection name.
        old_name: String,
        /// New collection name.
        new_name: String,
    },
}

// ── Context sub-commands ──────────────────────────────────────────────────────

#[derive(Subcommand)]
enum ContextCommands {
    /// Add a context description for a path.
    /// Usage: `qmd context add [path] "description"`
    /// If path is omitted, the current directory is used.
    Add {
        /// Path or description text (if only one arg given, treated as description for cwd).
        arg1: String,
        /// Description text (if arg1 is a path).
        arg2: Option<String>,
    },
    /// Remove a context entry (alias: rm).
    Remove {
        /// Path to remove context for.
        path: String,
    },
    /// Remove a context entry (alias for remove).
    #[command(name = "rm")]
    Rm {
        /// Path to remove context for.
        path: String,
    },
    /// List all context entries.
    List,
    /// Check for missing context entries.
    Check,
}

// ── MCP sub-commands ──────────────────────────────────────────────────────────

#[derive(Subcommand)]
enum McpCommands {
    /// Stop the background MCP daemon.
    Stop,
}

// ── Model sub-commands ────────────────────────────────────────────────────────

#[derive(Subcommand)]
enum ModelAction {
    /// Check and download all preset models (embedding, reranker, LLM).
    Setup,
    /// List known models and their download status.
    List,
    /// Remove all downloaded model files from the cache.
    Clean,
    /// Download a single model by name.
    Pull {
        /// Model filename (e.g. `all-MiniLM-L6-v2.Q8_0.gguf`).
        name: String,
    },
}

// ──────────────────────────────────────────────────────────────────────────────
// main
// ──────────────────────────────────────────────────────────────────────────────

fn main() {
    if let Err(e) = run() {
        eprintln!("{} {e:#}", "error:".red().bold());
        std::process::exit(1);
    }
}

/// Apply terminal output policies early in main.
fn apply_output_policies() {
    // NO_COLOR support: disable colored output if env var is set.
    if is_no_color() {
        colored::control::set_override(false);
    }
}

fn run() -> Result<()> {
    apply_output_policies();
    let cli = Cli::parse();

    // `models` and `pull` do not need a Store — handle them before Store init.
    match &cli.command {
        Commands::Models { action: _ } => {
            if let Commands::Models { action } = cli.command {
                return tokio::runtime::Runtime::new()?.block_on(cmd_models(action));
            }
            unreachable!()
        }
        Commands::Pull { refresh } => {
            let refresh_bool = *refresh;
            return tokio::runtime::Runtime::new()?.block_on(cmd_pull(refresh_bool));
        }
        _ => {}
    }

    let index = cli.index.as_deref().unwrap_or("index");
    #[allow(clippy::arc_with_non_send_sync)]
    let store = std::sync::Arc::new(
        Store::with_index(index).with_context(|| format!("failed to open index '{index}'"))?,
    );

    match cli.command {
        Commands::Add { path, name, mask } => cmd_add(store.as_ref(), path, name, &mask),
        Commands::Collection { cmd } => cmd_collection(store.as_ref(), cmd),
        Commands::Collections => cmd_collections(store.as_ref()),
        Commands::Remove { name, yes } => cmd_remove(store.as_ref(), &name, yes),
        Commands::Index { name, prune, force } => {
            cmd_index(store.as_ref(), name.as_deref(), prune, force)
        }
        Commands::Update { pull, prune } => cmd_update(store.as_ref(), pull, prune),
        Commands::Context { cmd } => cmd_context(store.as_ref(), cmd),
        Commands::Search {
            query,
            collection,
            n,
            all,
            full,
            line_numbers,
            min_score,
            deep,
            json,
            md,
            csv,
            xml,
            files,
            explain,
        } => {
            let fmt = pick_format(json, md, csv, xml, files);
            let limit = effective_limit(pick_n(n, json || files), all);
            cmd_search(
                store.as_ref(),
                &query,
                &collection,
                limit,
                fmt,
                min_score,
                deep,
                full,
                line_numbers,
                explain,
            )
        }
        Commands::Vsearch {
            query,
            collection,
            n,
            all,
            full,
            line_numbers,
            min_score,
            json,
            md,
            csv,
            xml,
            files,
            explain,
        } => {
            let fmt = pick_format(json, md, csv, xml, files);
            let limit = effective_limit(pick_n(n, json || files), all);
            // vsearch defaults to min-score 0.3 if not set
            let vsearch_min_score = Some(min_score.unwrap_or(0.3));
            cmd_vsearch(
                store.as_ref(),
                &query,
                &collection,
                limit,
                fmt,
                vsearch_min_score,
                full,
                line_numbers,
                explain,
            )
        }
        Commands::Query {
            query,
            collection,
            n,
            all,
            full,
            line_numbers,
            min_score,
            json,
            md,
            csv,
            xml,
            files,
            explain,
        } => {
            let fmt = pick_format(json, md, csv, xml, files);
            let limit = effective_limit(pick_n(n, json || files), all);
            cmd_query(
                store.as_ref(),
                &query,
                &collection,
                limit,
                fmt,
                min_score,
                full,
                line_numbers,
                explain,
            )
        }
        Commands::Embed { force, timeout } => cmd_embed(store.as_ref(), force, timeout),
        Commands::Get {
            docid,
            l,
            from,
            line_numbers,
            full,
            json,
            md,
        } => {
            let fmt = if json {
                "json"
            } else if md {
                "md"
            } else {
                "cli"
            };
            cmd_get(store.as_ref(), &docid, full, l, from, line_numbers, fmt)
        }
        Commands::MultiGet {
            pattern,
            l,
            max_bytes,
            json,
            md,
            csv,
            xml,
            files,
        } => {
            let fmt = pick_format(json, md, csv, xml, files);
            cmd_multi_get(store.as_ref(), &pattern, max_bytes, l, fmt)
        }
        Commands::Ls { path } => cmd_ls(store.as_ref(), path.as_deref()),
        Commands::Cleanup => cmd_cleanup(store.as_ref()),
        Commands::Status => cmd_status(store.as_ref()),
        Commands::Doctor => cmd_doctor(store.as_ref()),
        Commands::Sql { query } => sql::cmd_sql(store.as_ref(), &query),
        Commands::Snapshot { path } => cmd_snapshot(store.as_ref(), path.as_deref()),
        Commands::Mcp {
            cmd,
            http,
            daemon,
            port,
        } => {
            if matches!(cmd, Some(McpCommands::Stop)) {
                cmd_mcp_stop();
                Ok(())
            } else if http {
                cmd_mcp_http(&store, port, daemon)
            } else {
                cmd_serve(store.as_ref())
            }
        }
        Commands::Serve => cmd_serve(store.as_ref()),
        // Already handled above — unreachable.
        Commands::Models { .. } | Commands::Pull { .. } => unreachable!(),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// Format / limit helpers
// ──────────────────────────────────────────────────────────────────────────────

/// Select output format string from mutually-exclusive flags.
const fn pick_format(json: bool, md: bool, csv: bool, xml: bool, files: bool) -> &'static str {
    if json {
        "json"
    } else if md {
        "md"
    } else if csv {
        "csv"
    } else if xml {
        "xml"
    } else if files {
        "files"
    } else {
        "cli"
    }
}

/// Default limit: 20 for json/files output, 5 otherwise. Overridden by -n.
fn pick_n(n: Option<usize>, is_wide: bool) -> usize {
    n.unwrap_or(if is_wide { 20 } else { 5 })
}

/// When `--all` is set, return `usize::MAX`; otherwise return the user-specified limit.
const fn effective_limit(limit: usize, all: bool) -> usize {
    if all { usize::MAX } else { limit }
}

// ──────────────────────────────────────────────────────────────────────────────
// Command implementations
// ──────────────────────────────────────────────────────────────────────────────

/// `qmd add [path] [--name <name>] [--mask <glob>]`
fn cmd_add(store: &Store, path: Option<PathBuf>, name: Option<String>, mask: &str) -> Result<()> {
    let abs_path = path.unwrap_or_else(|| PathBuf::from("."));
    let abs = abs_path
        .canonicalize()
        .with_context(|| format!("path not found: {}", abs_path.display()))?;

    let collection = name.unwrap_or_else(|| {
        abs.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("default")
            .to_string()
    });

    if !is_valid_name(&collection) {
        bail!("invalid collection name '{collection}' (use letters, digits, - or _)");
    }

    // Store a tilde-relative portable path so the config syncs across machines
    // with different usernames; `resolved_path()` re-expands `~` at read time.
    let stored_path = tilde_path(&abs);

    // Register in YAML config.
    store.config().add(&collection, &stored_path, mask)?;

    eprintln!(
        "{} '{}' → {}  ({})",
        "Adding".green().bold(),
        collection,
        stored_path,
        mask
    );

    // Run initial ingestion (needs the real absolute filesystem path).
    let (added, updated, removed) =
        qmd::ingest::ingest_collection(store, &collection, &abs, mask, false, false)
            .with_context(|| format!("ingestion failed for '{collection}'"))?;

    eprintln!(
        "{} {} added  {} updated  {} removed",
        "Done.".green().bold(),
        added,
        updated,
        removed
    );
    Ok(())
}

/// `qmd collection <add|list|remove|rm|rename|mv>`
fn cmd_collection(store: &Store, cmd: CollectionCommands) -> Result<()> {
    match cmd {
        CollectionCommands::Add { path, name, mask } => cmd_add(store, path, name, &mask),
        CollectionCommands::List => cmd_collections(store),
        CollectionCommands::Remove { name } | CollectionCommands::Rm { name } => {
            cmd_remove(store, &name, false)
        }
        CollectionCommands::Rename { old_name, new_name }
        | CollectionCommands::Mv { old_name, new_name } => {
            if !is_valid_name(&new_name) {
                bail!("invalid collection name '{new_name}' (use letters, digits, - or _)");
            }
            let renamed = store.config().rename(&old_name, &new_name)?;
            if !renamed {
                bail!("collection '{old_name}' not found");
            }
            store.rename_collection_documents(&old_name, &new_name)?;
            println!("Renamed '{old_name}' → '{new_name}'.");
            Ok(())
        }
    }
}

/// `qmd collections` / `qmd collection list`
fn cmd_collections(store: &Store) -> Result<()> {
    let cols = store.list_collections()?;
    if cols.is_empty() {
        println!("No collections. Use `qmd collection add .` to add one.");
        return Ok(());
    }
    println!("{} ({}):\n", "Collections".bold(), cols.len());
    for c in &cols {
        println!(
            "{} {}",
            c.name.cyan().bold(),
            format!("(qmd://{}/)", c.name).dimmed()
        );
        println!("  {}  {}", "Pattern:".dimmed(), c.glob_pattern);
        println!("  {}  {}", "Files:  ".dimmed(), c.active_count);
        println!(
            "  {}  {}",
            "Updated:".dimmed(),
            c.last_modified.as_deref().unwrap_or("never")
        );
        println!();
    }
    Ok(())
}

/// `qmd remove <name> [--yes]`
fn cmd_remove(store: &Store, name: &str, yes: bool) -> Result<()> {
    if !yes {
        eprint!("Remove collection '{name}'? This cannot be undone. [y/N] ");
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        if !matches!(line.trim().to_lowercase().as_str(), "y" | "yes") {
            println!("Aborted.");
            return Ok(());
        }
    }

    let (docs, content) = store.remove_collection_documents(name)?;
    store.config().remove(name)?;
    println!("Removed collection '{name}': {docs} documents, {content} content entries.");
    Ok(())
}

/// `qmd index [name]`
fn cmd_index(store: &Store, name: Option<&str>, prune: bool, force: bool) -> Result<()> {
    do_reindex(store, name, false, prune, force)
}

/// `qmd update [--pull] [--prune]`
fn cmd_update(store: &Store, pull: bool, prune: bool) -> Result<()> {
    do_reindex(store, None, pull, prune, false)
}

/// Shared re-index logic used by both `index` and `update`.
/// `qmd index [name]` / `qmd update [--pull]` — incremental re-index.
fn do_reindex(
    store: &Store,
    name: Option<&str>,
    pull: bool,
    prune: bool,
    force: bool,
) -> Result<()> {
    let collections = match name {
        Some(n) => {
            let cfg = store
                .config()
                .get(n)?
                .with_context(|| format!("collection '{n}' not found"))?;
            vec![(n.to_string(), cfg)]
        }
        None => store.config().list()?.into_iter().collect::<Vec<_>>(),
    };

    if collections.is_empty() {
        println!("No collections to index.");
        return Ok(());
    }

    // Best-effort backup before mutating the index. A failed backup must never
    // block a reindex — warn and continue.
    match Store::backup_database(store.db_path()) {
        Ok(path) => eprintln!("backup: {}", path.display()),
        Err(e) => eprintln!("warning: pre-reindex backup failed: {e}"),
    }

    let mut total_added = 0;
    let mut total_updated = 0;
    let mut total_removed = 0;

    for (coll_name, cfg) in &collections {
        let coll_path = cfg.resolved_path();
        let root = coll_path.as_path();

        // Optional git pull.
        if pull && root.join(".git").exists() {
            eprint!("  git pull '{coll_name}'… ");
            let _ = io::stderr().flush();
            let path_str = coll_path.to_string_lossy().to_string();
            match std::process::Command::new("git")
                .args(["-C", &path_str, "pull", "--ff-only", "--quiet"])
                .status()
            {
                Ok(s) if s.success() => eprintln!("ok"),
                Ok(s) => eprintln!("exit {}", s.code().unwrap_or(-1)),
                Err(e) => eprintln!("error: {e}"),
            }
        }

        eprint!("Indexing '{coll_name}'… ");
        let _ = io::stderr().flush();
        match qmd::ingest::ingest_collection(store, coll_name, root, &cfg.pattern, prune, force) {
            Ok((a, u, r)) => {
                eprintln!("+{a} ~{u} -{r}");
                total_added += a;
                total_updated += u;
                total_removed += r;
            }
            Err(e) => eprintln!("{} {e}", "error:".red()),
        }
    }

    // Lifecycle: purge inactive docs, THEN reclaim now-orphaned content/vectors.
    //   - --prune: purge ALL inactive immediately (manual clean slate), and the
    //     ingest cliff guard is bypassed so removed files are deactivated.
    //   - default: purge only docs inactive >30 days (recovery buffer for the
    //     cliff's false positives). Newly-deactivated docs always survive.
    // This is structurally safe: the FK is ON DELETE RESTRICT and the orphan
    // filters consider ALL documents, so only content/vectors referenced by
    // zero document rows are ever reclaimed. (ADR-0004.)
    let purged = if prune {
        store.delete_inactive_documents().unwrap_or(0)
    } else {
        let cutoff = humantime::format_rfc3339_seconds(
            std::time::SystemTime::now() - std::time::Duration::from_hours(720),
        )
        .to_string();
        store.purge_inactive_older_than(&cutoff).unwrap_or(0)
    };
    let content = store.cleanup_orphaned_content().unwrap_or(0);
    let vectors = store.cleanup_orphaned_vectors().unwrap_or(0);
    if purged > 0 || content > 0 || vectors > 0 {
        eprintln!(
            "lifecycle: purged {purged} inactive docs, reclaimed {content} content, {vectors} vectors"
        );
    }

    eprintln!(
        "{} +{total_added} ~{total_updated} -{total_removed}",
        "Total:".bold()
    );
    Ok(())
}

/// `qmd context add|remove|rm|list|check`
fn cmd_context(store: &Store, cmd: ContextCommands) -> Result<()> {
    let cfg = store.config();
    match cmd {
        ContextCommands::Add { arg1, arg2 } => {
            // If arg2 is present: arg1=path, arg2=description
            // If arg2 is absent:  arg1=description, path=current dir
            let (path_raw, description) = if let Some(desc) = arg2 {
                (arg1, desc)
            } else {
                // Use "." as path (current working directory / collection root)
                (".".to_string(), arg1)
            };

            let (coll, prefix) = parse_virtual_path_or_cwd(&path_raw);
            let ok = cfg.add_context(&coll, &prefix, &description)?;
            if ok {
                store.refresh_contexts()?;
                println!("Context added for '{coll}/{prefix}'.");
            } else {
                bail!("collection '{coll}' not found");
            }
        }
        ContextCommands::Remove { path } | ContextCommands::Rm { path } => {
            let (coll, prefix) = parse_virtual_path_or_cwd(&path);
            let ok = cfg.remove_context(&coll, &prefix)?;
            if ok {
                store.refresh_contexts()?;
                println!("Context removed.");
            } else {
                println!("No context entry found.");
            }
        }
        ContextCommands::List => {
            // List all contexts across all collections.
            let collections = cfg.list()?;
            let mut any = false;
            for (name, coll_cfg) in &collections {
                if let Some(ref map) = coll_cfg.context
                    && !map.is_empty()
                {
                    println!("{}", name.cyan().bold());
                    for (prefix, text) in map {
                        let display = if prefix.is_empty() || prefix == "/" {
                            "/".to_string()
                        } else {
                            format!("  {prefix}")
                        };
                        println!("{display}");
                        println!("    {}", text.dimmed());
                    }
                    any = true;
                }
            }
            if !any {
                println!("No contexts configured. Use 'qmd context add' to add one.");
            }
        }
        ContextCommands::Check => {
            // Report collections with missing context.
            let collections = cfg.list()?;
            let mut missing = vec![];
            for (name, coll_cfg) in &collections {
                let has_ctx = coll_cfg.context.as_ref().is_some_and(|m| !m.is_empty());
                if !has_ctx {
                    missing.push(name.clone());
                }
            }
            if missing.is_empty() {
                println!("All collections have context configured.");
            } else {
                println!("{} Collections without any context:\n", "Warning:".yellow());
                for name in &missing {
                    println!("  {}  {}", name.cyan(), format!("(qmd://{name}/)").dimmed());
                    println!(
                        "    {}",
                        format!(
                            "Suggestion: qmd context add qmd://{name}/ \"Description of {name}\""
                        )
                        .dimmed()
                    );
                }
            }
        }
    }
    Ok(())
}

/// Parse a `qmd://collection/path` virtual path.
/// If the input is "." or a bare collection name, extract accordingly.
fn parse_virtual_path_or_cwd(input: &str) -> (String, String) {
    if let Some(rest) = input.strip_prefix("qmd://") {
        let mut parts = rest.splitn(2, '/');
        let coll = parts.next().unwrap_or("").to_string();
        let prefix = parts.next().unwrap_or("").to_string();
        (coll, prefix)
    } else if input == "." || input == "./" {
        // Caller should supply the collection name from cwd; best effort: empty.
        (String::new(), String::new())
    } else {
        // Treat as "collection" or "collection/path"
        let mut parts = input.splitn(2, '/');
        let coll = parts.next().unwrap_or("").to_string();
        let prefix = parts.next().unwrap_or("").to_string();
        (coll, prefix)
    }
}

/// Whether NO_COLOR env var is set (disable ANSI color output).
fn is_no_color() -> bool {
    std::env::var("NO_COLOR").is_ok()
}

/// `qmd search <query> [--deep] [--min-score N]`
fn cmd_search(
    store: &Store,
    query: &str,
    collections: &[String],
    limit: usize,
    format: &str,
    min_score: Option<f64>,
    deep: bool,
    full: bool,
    line_numbers: bool,
    explain: bool,
) -> Result<()> {
    // Bail immediately on truly empty queries.
    if query.trim().is_empty() {
        bail!("query is empty");
    }

    // Determine whether FTS can handle this query at all.
    let fts_valid = search::validate_lex_query(query).is_none();

    // Helper: run FTS or deep search across one or many collections.
    let run_fts = |use_deep: bool| -> Result<Vec<qmd::SearchResult>> {
        if collections.len() > 1 {
            let mut all: Vec<qmd::SearchResult> = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for coll in collections {
                let r = if use_deep {
                    run_deep_search(store, query, Some(coll.as_str()), limit)?
                } else {
                    store.search_fts(query, limit, Some(coll.as_str()))?
                };
                for item in r {
                    if seen.insert(item.doc.hash.clone()) {
                        all.push(item);
                    }
                }
            }
            all.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            all.truncate(limit);
            Ok(all)
        } else {
            let collection = collections.first().map(String::as_str);
            if use_deep {
                run_deep_search(store, query, collection, limit)
            } else {
                store
                    .search_fts(query, limit, collection)
                    .map_err(Into::into)
            }
        }
    };

    let results = if deep {
        // Explicit --deep flag: always use structured search.
        run_fts(true)?
    } else if fts_valid {
        // Normal FTS path. If FTS returns nothing, fall back to structured
        // search so that Chinese text, long natural-language queries, and
        // other FTS-hostile inputs still get useful results.
        let fts_results = run_fts(false)?;
        if fts_results.is_empty() {
            eprintln!(
                "note: FTS returned no results for {query:?}; falling back to semantic search"
            );
            run_fts(true).unwrap_or_default()
        } else {
            fts_results
        }
    } else {
        // Query is invalid for FTS (pure punctuation, empty, too short ASCII).
        // Skip FTS entirely and go straight to structured search.
        eprintln!("note: query not suitable for keyword search; using semantic search");
        run_fts(true).unwrap_or_default()
    };

    print_results(
        store,
        results,
        format,
        query,
        min_score,
        full,
        line_numbers,
        explain,
    );
    Ok(())
}

/// `qmd vsearch <query> [--min-score N]`
fn cmd_vsearch(
    store: &Store,
    query: &str,
    collections: &[String],
    limit: usize,
    format: &str,
    min_score: Option<f64>,
    full: bool,
    line_numbers: bool,
    explain: bool,
) -> Result<()> {
    // Bail immediately on truly empty queries.
    if query.trim().is_empty() {
        bail!("query is empty");
    }

    // For queries that fail vector validation (too short, pure punctuation),
    // delegate entirely to cmd_search which has its own FTS→semantic fallback
    // chain — so callers always get results rather than an error.
    if search::validate_vec_query(query).is_some() {
        eprintln!(
            "note: query not suitable for semantic search; falling back to keyword/hybrid search"
        );
        // Do NOT forward vsearch's min_score (default 0.3) to cmd_search, because
        // keyword/hybrid results use a different scoring scale and would be filtered
        // out incorrectly (e.g. score 0.14 < 0.3 → empty results).
        return cmd_search(
            store,
            query,
            collections,
            limit,
            format,
            None, // let cmd_search use its own defaults
            false,
            full,
            line_numbers,
            explain,
        );
    }

    let mut engine = qmd::embed::EmbeddingEngine::load_default()
        .with_context(|| "embedding model not found — run `qmd pull` to download it")?;

    let emb = engine.embed_query(query)?;

    let results = if collections.len() > 1 {
        let mut all: Vec<qmd::SearchResult> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for coll in collections {
            let r = store.search_vec(&emb, limit, Some(coll.as_str()))?;
            for item in r {
                if seen.insert(item.doc.hash.clone()) {
                    all.push(item);
                }
            }
        }
        all.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        all.truncate(limit);
        all
    } else {
        let collection = collections.first().map(String::as_str);
        store.search_vec(&emb, limit, collection)?
    };

    print_results(
        store,
        results,
        format,
        query,
        min_score,
        full,
        line_numbers,
        explain,
    );
    Ok(())
}

/// `qmd query <query>` — full hybrid search (BM25 + vector + expansion + reranking).
fn cmd_query(
    store: &Store,
    query: &str,
    collections: &[String],
    limit: usize,
    format: &str,
    min_score: Option<f64>,
    full: bool,
    line_numbers: bool,
    explain: bool,
) -> Result<()> {
    let _model_cache = qmd::model::pin_model_cache();
    let results = if collections.len() > 1 {
        let mut all: Vec<qmd::SearchResult> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for coll in collections {
            let r = run_deep_search(store, query, Some(coll.as_str()), limit)?;
            for item in r {
                if seen.insert(item.doc.hash.clone()) {
                    all.push(item);
                }
            }
        }
        all.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        all.truncate(limit);
        all
    } else {
        let collection = collections.first().map(String::as_str);
        run_deep_search(store, query, collection, limit)?
    };
    print_results(
        store,
        results,
        format,
        query,
        min_score,
        full,
        line_numbers,
        explain,
    );
    Ok(())
}

/// Run hybrid deep search (used by `search --deep` and `query`).
fn run_deep_search(
    store: &Store,
    query: &str,
    collection: Option<&str>,
    limit: usize,
) -> Result<Vec<qmd::SearchResult>> {
    let mut embed = qmd::embed::EmbeddingEngine::load_default()
        .with_context(|| "embedding model not found — run `qmd pull` to download it")?;

    let llm_cfg = qmd::config::LlmConfig::load();

    let expander: Option<Box<dyn qmd::QueryExpander>> = if llm_cfg.is_remote() {
        let base_url = llm_cfg
            .base_url
            .clone()
            .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
        let api_key = llm_cfg.api_key.clone();
        let model = llm_cfg.model;
        match qmd::models::engine::RemoteDriver::new(base_url, api_key, model) {
            Ok(driver) => Some(Box::new(driver)),
            Err(e) => {
                eprintln!(
                    "warning: could not initialize remote expander ({e}), falling back to simple search"
                );
                None
            }
        }
    } else if qmd::generate::GenerationEngine::is_available() {
        eprintln!("Deep search via local LLM…");
        match qmd::generate::GenerationEngine::load_default() {
            Ok(engine) => Some(Box::new(engine)),
            Err(e) => {
                eprintln!("warning: could not load local LLM ({e}), falling back to simple search");
                None
            }
        }
    } else {
        eprintln!(
            "note: local LLM model not found (run `qmd pull` to enable deep search); \
             falling back to simple hybrid search"
        );
        None
    };

    let reranker = if qmd::rerank::RerankEngine::is_available() {
        match qmd::rerank::RerankEngine::load_default() {
            Ok(engine) => Some(engine),
            Err(e) => {
                eprintln!("warning: could not load reranker ({e}), skipping rerank phase");
                None
            }
        }
    } else {
        None
    };

    Ok(store.structured_search(
        query,
        limit,
        collection,
        &mut embed,
        expander.as_deref(),
        reranker.as_ref(),
    )?)
}

/// Shared result printing helper.
fn print_results(
    store: &Store,
    mut results: Vec<qmd::SearchResult>,
    format: &str,
    query: &str,
    min_score: Option<f64>,
    full: bool,
    line_numbers: bool,
    explain: bool,
) {
    if let Some(threshold) = min_score {
        results.retain(|r| r.score >= threshold);
    }

    let fmt = Format::parse(format).unwrap_or(Format::Cli);
    if results.is_empty() {
        match fmt {
            Format::Json => println!("[]"),
            Format::Csv => {}
            _ => println!("No results."),
        }
        return;
    }

    // `--full` prints the document body: search only attaches lightweight
    // fields, so load bodies on demand here.
    if full {
        for r in results.iter_mut() {
            if r.doc.body.is_none() {
                r.doc.body = store.get_body_by_hash(&r.doc.hash).ok().flatten();
            }
        }
    }

    let mut opts = FormatOptions::default();
    opts.query = query.to_string();
    opts.explain = explain;
    opts.full = full;
    opts.line_numbers = line_numbers;
    print!("{}", format_results(&results, fmt, &opts));
}

/// `qmd embed [-f] [--timeout N]`
fn cmd_embed(store: &Store, force: bool, timeout_minutes: u64) -> Result<()> {
    use indicatif::{ProgressBar, ProgressStyle};

    // Resolve max duration: CLI flag wins, then QMD_EMBED_MAX_DURATION_MS env
    // var (milliseconds), then default from the flag (30 min). 0 = no cap.
    let max_duration: Option<std::time::Duration> = if timeout_minutes > 0 {
        Some(std::time::Duration::from_secs(timeout_minutes * 60))
    } else if let Ok(ms) = std::env::var("QMD_EMBED_MAX_DURATION_MS")
        && let Ok(ms) = ms.parse::<u64>()
    {
        if ms > 0 {
            Some(std::time::Duration::from_millis(ms))
        } else {
            None
        }
    } else {
        None
    };

    let deadline = max_duration.map(|d| std::time::Instant::now() + d);

    if force {
        let cleared = store.clear_embeddings()?;
        eprintln!("Cleared {cleared} embeddings.");
    }

    let docs = store.unembedded_docs()?;
    if docs.is_empty() {
        eprintln!("All documents already have embeddings.");
        return Ok(());
    }

    eprintln!("Loading embedding model…");
    let mut engine = qmd::embed::EmbeddingEngine::load_default().with_context(|| {
        "embedding model not found.\n\
         Run `qmd pull` to download the required models, then retry."
    })?;

    let model_name = qmd::model::EMBED.filename;
    let now = humantime::format_rfc3339_seconds(std::time::SystemTime::now()).to_string();

    let total = docs.len();
    let pb = ProgressBar::new(total as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )
            .context("failed to create progress bar template")?
            .progress_chars("#>-"),
    );

    let chunker = qmd::chunk::Chunker::default();
    let cfg = store.config().load()?;

    for doc in docs {
        // Check timeout before each document.
        if let Some(dl) = deadline
            && std::time::Instant::now() >= dl
        {
            pb.finish_with_message("Timeout reached; remaining documents skipped.");
            eprintln!(
                "\nEmbed timeout ({timeout_minutes}m) reached — {remaining} documents skipped. \
                     Re-run `qmd embed` to continue.",
                remaining = total - pb.position() as usize,
            );
            break;
        }
        pb.set_message(format!("Embedding {}", doc.path));

        let folder_context = cfg.resolve_context(&doc.collection, &doc.path);
        let ctx = qmd::chunk::DocumentContext::new(
            &doc.collection,
            &doc.path,
            &doc.title,
            folder_context.as_deref(),
        );
        let prepared = qmd::chunk::prepare_document_chunks(&chunker, &ctx, &doc.body);
        let mut chunk_embeddings: Vec<qmd::store::ChunkEmbedding> =
            Vec::with_capacity(prepared.len());
        let mut chunk_err = None;
        for chunk in &prepared {
            match engine.embed_document(&chunk.embed_text, Some(&chunk.embed_title)) {
                Ok(emb) => {
                    chunk_embeddings.push(qmd::store::ChunkEmbedding::new(chunk.char_pos, emb))
                }
                Err(e) => {
                    chunk_err = Some(e);
                    break;
                }
            }
        }
        match chunk_err {
            Some(e) => pb.println(format!("warning: embed failed for {}: {e}", doc.path)),
            None => {
                if let Err(e) = store.replace_embeddings_for_hash(
                    &doc.hash,
                    &chunk_embeddings,
                    model_name,
                    &now,
                ) {
                    pb.println(format!("warning: embed store failed for {}: {e}", doc.path));
                }
            }
        }
        pb.inc(1);
    }
    pb.finish_with_message("Done.");
    eprintln!("\nEmbedded {total} documents.");
    Ok(())
}

fn fall_through_fuzzy(store: &Store, docid: &str) -> Result<(String, String)> {
    let hits = store.find_similar_files(docid, 1)?;
    hits.into_iter()
        .next()
        .map(|h| {
            let virtual_path = h.display.trim_start_matches("qmd://");
            let parts: Vec<&str> = virtual_path.splitn(2, '/').collect();
            if parts.len() == 2 {
                (parts[0].to_string(), parts[1].to_string())
            } else {
                (String::new(), h.path)
            }
        })
        .with_context(|| format!("no document matching '{docid}'"))
}

/// `qmd get <docid|collection/path[:line]> [-l N] [--from N] [--line-numbers]`
fn cmd_get(
    store: &Store,
    docid: &str,
    full: bool,
    lines: Option<usize>,
    from: Option<usize>,
    line_numbers: bool,
    format: &str,
) -> Result<()> {
    // Parse optional `:line` suffix (e.g. "doc.md:42").
    let (base_docid, start_line) = if let Some(pos) = docid.rfind(':') {
        let after = &docid[pos + 1..];
        if let Ok(n) = after.parse::<usize>() {
            (&docid[..pos], Some(n))
        } else {
            (docid, None)
        }
    } else {
        (docid, None)
    };

    // Effective start line: `:N` suffix wins over --from.
    let effective_from = start_line.or(from).unwrap_or(1);

    // Try docid (hash prefix) first.
    let located = store.find_document_by_docid(base_docid)?;

    let (collection, path) = if let Some(pair) = located {
        pair
    } else if let Some((coll, p)) = base_docid.split_once('/') {
        // Try direct collection/path lookup.
        if store.get_document(coll, p)?.is_some() {
            (coll.to_string(), p.to_string())
        } else {
            fall_through_fuzzy(store, base_docid)?
        }
    } else {
        fall_through_fuzzy(store, base_docid)?
    };

    let mut doc = store
        .get_document(&collection, &path)?
        .with_context(|| format!("document not found: {collection}/{path}"))?;

    // Apply line range if requested.
    if effective_from > 1 || lines.is_some() {
        if let Some(ref body) = doc.body.clone() {
            let all_lines: Vec<&str> = body.lines().collect();
            let start = (effective_from.saturating_sub(1)).min(all_lines.len());
            let end = if let Some(n) = lines {
                (start + n).min(all_lines.len())
            } else {
                all_lines.len()
            };
            let slice = all_lines[start..end].join("\n");
            doc.body = Some(if line_numbers {
                add_line_numbers(&slice, effective_from)
            } else {
                slice
            });
        }
    } else if line_numbers && let Some(ref body) = doc.body.clone() {
        doc.body = Some(add_line_numbers(body, 1));
    }

    let fmt = Format::parse(format).unwrap_or(Format::Cli);
    let mut opts = FormatOptions::default();
    opts.full = full || lines.is_some() || effective_from > 1;
    print!("{}", format_document(&doc, fmt, &opts));
    Ok(())
}

/// `qmd multi-get <pattern> [-l N] [--max-bytes N]`
fn cmd_multi_get(
    store: &Store,
    pattern: &str,
    max_bytes: usize,
    lines: Option<usize>,
    format: &str,
) -> Result<()> {
    let fmt = Format::parse(format).unwrap_or(Format::Cli);

    // Determine if `pattern` is a glob or a CSV list of docids/paths.
    let docs: Vec<qmd::Document> = if pattern.contains('*') || pattern.contains('?') {
        // Glob mode: match_files_by_glob returns documents without body; fetch bodies.
        store
            .match_files_by_glob(pattern)?
            .into_iter()
            .filter_map(|d| store.get_document(&d.collection, &d.path).ok().flatten())
            .collect()
    } else {
        // CSV mode: each item is looked up individually.
        let mut result = Vec::new();
        for item in pattern.split(',') {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let located = store.find_document_by_docid(trimmed)?;
            let pair = if let Some(p) = located {
                Some(p)
            } else {
                store
                    .find_similar_files(trimmed, 1)?
                    .into_iter()
                    .next()
                    .map(|h| {
                        let vp = h.display.trim_start_matches("qmd://");
                        let parts: Vec<&str> = vp.splitn(2, '/').collect();
                        if parts.len() == 2 {
                            (parts[0].to_string(), parts[1].to_string())
                        } else {
                            (String::new(), h.path)
                        }
                    })
            };
            if let Some((coll, path)) = pair
                && let Some(doc) = store.get_document(&coll, &path)?
            {
                result.push(doc);
            }
        }
        result
    };

    if docs.is_empty() {
        println!("No documents matched '{pattern}'.");
        return Ok(());
    }

    let mut total_bytes = 0usize;
    let mut opts = FormatOptions::default();
    opts.full = true;

    for mut doc in docs {
        // Skip files above the byte budget (check body length).
        if max_bytes > 0 {
            let body_len = doc.body.as_deref().map_or(0, str::len);
            if body_len > max_bytes {
                eprintln!(
                    "skipping {} ({}KB > {}KB)",
                    doc.path,
                    body_len / 1024,
                    max_bytes / 1024
                );
                continue;
            }
        }

        // Apply per-document line limit.
        if let Some(n) = lines
            && let Some(ref body) = doc.body.clone()
        {
            doc.body = Some(body.lines().take(n).collect::<Vec<_>>().join("\n"));
        }

        let rendered = format_document(&doc, fmt, &opts);

        // Apply total byte budget.
        if max_bytes > 0 && total_bytes + rendered.len() > max_bytes * 100 {
            // Loose total guard: stop after 100× per-file limit.
            break;
        }

        print!("{rendered}");
        total_bytes += rendered.len();
    }
    Ok(())
}

/// `qmd ls [collection[/path]]`
fn cmd_ls(store: &Store, path: Option<&str>) -> Result<()> {
    let (collection, subpath) = match path {
        None => {
            // List all collections.
            let cols = store.list_collections()?;
            if cols.is_empty() {
                println!("No collections. Run 'qmd collection add .' to index files.");
            } else {
                println!("{}:\n", "Collections".bold());
                for c in &cols {
                    println!(
                        "  {}{}  {}",
                        "qmd://".dimmed(),
                        c.name.cyan(),
                        format!("({} files)", c.active_count).dimmed()
                    );
                }
            }
            return Ok(());
        }
        Some(p) => {
            // Strip qmd:// prefix.
            let rest = p.strip_prefix("qmd://").unwrap_or(p);
            let mut parts = rest.splitn(2, '/');
            let coll = parts.next().unwrap_or("").to_string();
            let sub = parts.next().map(str::to_string);
            (coll, sub)
        }
    };

    let files = store.list_files(&collection, subpath.as_deref())?;

    if files.is_empty() {
        println!(
            "No files in '{collection}'{}.",
            subpath
                .as_deref()
                .map(|p| format!("/{p}"))
                .unwrap_or_default()
        );
        return Ok(());
    }

    let max_size = files
        .iter()
        .map(|f| format_size(f.size).len())
        .max()
        .unwrap_or(4);

    for f in &files {
        println!(
            "{}  {}  {}{}/{}{}",
            format_size(f.size).dimmed(),
            f.modified_at.as_str().dimmed(),
            "qmd://".dimmed(),
            collection.dimmed(),
            "/".dimmed(),
            f.path.cyan()
        );
        let _ = max_size; // suppress warning
    }
    Ok(())
}

/// `qmd cleanup`
fn cmd_cleanup(store: &Store) -> Result<()> {
    // Order matters: delete the inactive DOCUMENT rows first, THEN clean up the
    // content/vectors they no longer reference. cleanup_orphaned_content now
    // only reclaims content referenced by zero documents (it no longer filters
    // on active=1), so the inactive rows must be gone before their content is
    // considered orphaned.
    eprint!("Deleting inactive documents… ");
    let inactive = store.delete_inactive_documents()?;
    println!("{inactive} documents removed");

    eprint!("Cleaning orphaned content… ");
    let content = store.cleanup_orphaned_content()?;
    println!("{content} entries removed");

    eprint!("Cleaning orphaned vectors… ");
    let vectors = store.cleanup_orphaned_vectors()?;
    println!("{vectors} entries removed");

    eprint!("Vacuuming database… ");
    store.vacuum()?;
    println!("done");

    println!(
        "{} cleaned {content} content, {vectors} vectors, {inactive} inactive docs.",
        "Cleanup:".green().bold()
    );
    Ok(())
}

/// `qmd snapshot [path]`
///
/// Exports a checkpointed, self-contained SQLite snapshot for consumer hosts
/// to atomically swap in.  Default target: `~/.cache/qmd/index.shared.sqlite`.
/// See ADR-0004 §5 for the multi-host topology.
fn cmd_snapshot(store: &Store, path: Option<&std::path::Path>) -> Result<()> {
    let target = match path {
        Some(p) => p.to_path_buf(),
        None => qmd::config::cache_dir()?.join("index.shared.sqlite"),
    };

    eprintln!(
        "Snapshotting {} → {}",
        store.db_path().display(),
        target.display(),
    );

    store.snapshot(&target)?;

    // Verify the snapshot.
    match Store::verify_snapshot(&target) {
        Ok(result) if result == "ok" => {
            let size = std::fs::metadata(&target).map_or(0, |m| m.len());
            eprintln!(
                "Snapshot written: {} ({}) — integrity check passed.",
                target.display(),
                format_size(size as usize),
            );
        }
        Ok(bad) => {
            // Remove the broken snapshot so it doesn't propagate.
            let _ = std::fs::remove_file(&target);
            bail!("snapshot integrity check failed: {bad}");
        }
        Err(e) => {
            let _ = std::fs::remove_file(&target);
            bail!("snapshot integrity check error: {e}");
        }
    }

    Ok(())
}

/// `qmd status`
fn cmd_status(store: &Store) -> Result<()> {
    let stats = store.stats()?;

    // Per-collection disk counts + drift detection. A collection is flagged
    // [needs reindex] when it has files on disk but no active docs, or when
    // active docs fall below 50 % of the disk count.
    let mut drift_any = false;
    let rows: Vec<(String, usize, usize, String, bool)> = stats
        .collections
        .iter()
        .map(|c| {
            let root = PathBuf::from(&c.pwd);
            let disk = if root.is_dir() {
                qmd::ingest::count_disk_files(&root, &c.glob_pattern).unwrap_or(0)
            } else {
                0
            };
            let drift = qmd::ingest::drift_needs_reindex(c.active_count, disk);
            if drift {
                drift_any = true;
            }
            (
                c.name.clone(),
                c.active_count,
                disk,
                c.glob_pattern.clone(),
                drift,
            )
        })
        .collect();

    let needs_attention = !stats.is_healthy() || drift_any;
    let health = if needs_attention {
        "needs attention".yellow().to_string()
    } else {
        "healthy".green().to_string()
    };

    println!("{} {health}", "Status:".bold());
    println!("  Documents  : {}", stats.total_docs);
    println!(
        "  Unembedded : {}",
        if stats.needs_embedding > 0 {
            stats.needs_embedding.to_string().yellow().to_string()
        } else {
            "0".to_string()
        }
    );
    println!(
        "  Vectors DB : {}",
        if stats.has_vectors { "yes" } else { "no" }
    );
    if let Some(days) = stats.days_stale {
        println!("  Stale days : {days}");
    }

    if !rows.is_empty() {
        println!(
            "\n  {:<20} {:<6} {:<6} {}",
            "Collection".bold(),
            "Docs".bold(),
            "Disk".bold(),
            "Pattern".bold()
        );
        for (name, active, disk, pattern, drift) in &rows {
            let marker = if *drift {
                format!(" {}", "[needs reindex]".yellow())
            } else {
                String::new()
            };
            let active_disp = if *drift {
                active.to_string().yellow().to_string()
            } else {
                active.to_string()
            };
            println!("  {name:<20} {active_disp:<6} {disk:<6} {pattern}{marker}");
        }
    }
    Ok(())
}

/// `qmd doctor` — validate each collection (path exists / form / disk-vs-DB
/// drift), the embedding model file, an optional model pin, the DB, and the
/// vector table. Exits nonzero if any path is missing or a collection has
/// zero active docs despite files on disk.
fn cmd_doctor(store: &Store) -> Result<()> {
    let home = dirs::home_dir();
    let stats = store.stats()?;
    let cfg = store.config();
    let collections = cfg.list()?;
    let model_dir = qmd::config::model_cache_dir()?;
    let model_pin = cfg.load().ok().and_then(|c| c.model);

    let mut fatal = false;
    let bump = |fatal: &mut bool, c: &qmd::doctor::Check| {
        let tag = match c.level {
            qmd::doctor::Level::Ok => "[ ok]".green().to_string(),
            qmd::doctor::Level::Warn => "[warn]".yellow().to_string(),
            qmd::doctor::Level::Fail => "[FAIL]".red().to_string(),
            _ => "[????]".to_string(),
        };
        println!("{tag} {}", c.message);
        if c.level == qmd::doctor::Level::Fail {
            *fatal = true;
        }
    };

    println!("{}", "qmd doctor".bold());
    println!(
        "database : {}",
        store.db_path().display().to_string().green()
    );

    for (name, coll) in &collections {
        let resolved = coll.resolved_path();
        let exists = resolved.exists();
        let active = stats
            .collections
            .iter()
            .find(|ci| ci.name == *name)
            .map_or(0, |ci| ci.active_count);
        let disk = if exists {
            qmd::ingest::count_disk_files(&resolved, &coll.pattern).unwrap_or(0)
        } else {
            0
        };
        for check in
            qmd::doctor::collection_checks(name, coll, exists, active, disk, home.as_deref())
        {
            bump(&mut fatal, &check);
        }
    }

    // Embedding model file (resolved filename, honouring QMD_EMBED_MODEL).
    let embed_name =
        std::env::var("QMD_EMBED_MODEL").unwrap_or_else(|_| qmd::model::EMBED.filename.to_string());
    match qmd::model::exists(&embed_name) {
        Ok(true) => println!("embed   : {} {}", embed_name, "[ok]".green()),
        Ok(false) => {
            fatal = true;
            println!("embed   : {} {}", embed_name, "[FAIL missing]".red());
        }
        Err(e) => println!("embed   : {} [warn: {e}]", embed_name.yellow()),
    }

    // Model pin (optional; ADR-0004).
    bump(
        &mut fatal,
        &qmd::doctor::model_pin_check(model_pin.as_ref(), &model_dir),
    );

    // Vectors.
    if stats.has_vectors {
        println!("vectors : {}", "[present]".green());
    } else {
        println!("vectors : {} (run `qmd embed`)", "[absent]".yellow());
    }

    if fatal {
        bail!("doctor: one or more checks failed");
    }
    println!("{}", "all checks passed".green());
    Ok(())
}

// ──────────────────────────────────────────────────────────────────────────────
// MCP server (stdio JSON-RPC 2.0)
// ──────────────────────────────────────────────────────────────────────────────

/// `qmd mcp` / `qmd serve` — stdio MCP server.
fn cmd_serve(store: &Store) -> Result<()> {
    use mcp::{McpRequest, McpResponse};

    let _model_cache = qmd::model::pin_model_cache();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let Ok(ln) = line else { break };
        if ln.trim().is_empty() {
            continue;
        }

        let req: McpRequest = match serde_json::from_str(&ln) {
            Ok(r) => r,
            Err(e) => {
                let resp = McpResponse::error(None, -32700, format!("Parse error: {e}"));
                writeln!(out, "{}", serde_json::to_string(&resp)?)?;
                out.flush()?;
                continue;
            }
        };

        let resp = handle_mcp_request(store, req);
        writeln!(out, "{}", serde_json::to_string(&resp)?)?;
        out.flush()?;
    }
    Ok(())
}

type SharedStore = std::sync::Arc<tokio::sync::Mutex<Store>>;

/// `qmd mcp --http [--port N] [--daemon]` — HTTP MCP server.
fn cmd_mcp_http(store: &std::sync::Arc<Store>, port: u16, daemon: bool) -> Result<()> {
    let _model_cache = qmd::model::pin_model_cache();
    if daemon {
        eprintln!("Starting qmd MCP daemon on http://127.0.0.1:{port}...");
    }

    // Open a separate connection to the same DB for the HTTP server.
    // WAL mode supports multiple concurrent readers.
    let db_path = store.db_path().to_path_buf();
    let config = store.config().clone();
    let http_store = Store::open(&db_path, config)
        .with_context(|| format!("failed to open {} for HTTP MCP server", db_path.display()))?;
    let shared = std::sync::Arc::new(tokio::sync::Mutex::new(http_store));

    let app = axum::Router::new()
        .route("/health", axum::routing::get(health_handler))
        .route("/", axum::routing::post(mcp_handler))
        .with_state(shared);

    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    eprintln!("MCP HTTP server listening on http://{addr}");
    eprintln!("  POST /  \u{2014} JSON-RPC 2.0 MCP endpoint");
    eprintln!("  GET  /health \u{2014} health check");

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .with_context(|| format!("failed to bind to {addr}"))?;
        axum::serve(listener, app)
            .await
            .with_context(|| "MCP HTTP server error")
    })?;

    Ok(())
}

async fn health_handler() -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "status": "ok",
        "service": "qmd-mcp",
        "version": env!("CARGO_PKG_VERSION"),
    }))
}

async fn mcp_handler(
    axum::extract::State(store): axum::extract::State<SharedStore>,
    axum::extract::Json(body): axum::extract::Json<serde_json::Value>,
) -> axum::Json<serde_json::Value> {
    let method = body.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let id = body.get("id").cloned();

    let response = match method {
        "initialize" => serde_json::json!({
            "jsonrpc": "2.0", "id": id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "qmd", "version": env!("CARGO_PKG_VERSION") }
            }
        }),
        "notifications/initialized" => serde_json::json!({
            "jsonrpc": "2.0", "id": id, "result": {}
        }),
        "tools/list" => {
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "tools": [
                        {
                            "name": "qmd_search",
                            "description": "Full-text BM25 search",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "query": { "type": "string" },
                                    "collection": { "type": "string" },
                                    "limit": { "type": "number" }
                                },
                                "required": ["query"]
                            }
                        },
                        {
                            "name": "qmd_vsearch",
                            "description": "Semantic vector search",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "query": { "type": "string" },
                                    "collection": { "type": "string" },
                                    "limit": { "type": "number" }
                                },
                                "required": ["query"]
                            }
                        },
                        {
                            "name": "qmd_get_file",
                            "description": "Retrieve document content by path or docid",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "docid": { "type": "string" },
                                    "full": { "type": "boolean" }
                                },
                                "required": ["docid"]
                            }
                        },
                        {
                            "name": "qmd_collections",
                            "description": "List indexed collections",
                            "inputSchema": {
                                "type": "object",
                                "properties": {}
                            }
                        },
                        {
                            "name": "qmd_multi_get",
                            "description": "Retrieve multiple documents by glob or comma-separated list",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "pattern": { "type": "string" },
                                    "max_bytes": { "type": "number" }
                                },
                                "required": ["pattern"]
                            }
                        },
                        {
                            "name": "qmd_status",
                            "description": "Index health and statistics",
                            "inputSchema": {
                                "type": "object",
                                "properties": {}
                            }
                        },
                        {
                            "name": "qmd_query",
                            "description": "Hybrid search with LLM expansion",
                            "inputSchema": {
                                "type": "object",
                                "properties": {
                                    "query": { "type": "string" },
                                    "collection": { "type": "string" },
                                    "limit": { "type": "number" }
                                },
                                "required": ["query"]
                            }
                        }
                    ]
                }
            })
        }
        "tools/call" => {
            let Some(params) = body.get("params") else {
                return axum::Json(serde_json::json!({
                    "jsonrpc": "2.0", "id": id,
                    "error": { "code": -32600, "message": "Missing params" }
                }));
            };
            let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments");
            let guard = store.lock().await;

            match tool_name {
                "qmd_search" => {
                    let query = args
                        .and_then(|a| a.get("query"))
                        .and_then(|q| q.as_str())
                        .unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    let limit = args
                        .and_then(|a| a.get("limit"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(10, |v| v as usize);
                    let collection = args
                        .and_then(|a| a.get("collection"))
                        .and_then(|c| c.as_str());
                    let results = guard.search_fts(query, limit, collection);
                    match results {
                        Ok(rows) => {
                            let items: Vec<_> = rows
                                .iter()
                                .map(|r| {
                                    serde_json::json!({
                                        "docid": r.doc.docid(),
                                        "file": r.doc.display_path(),
                                        "title": r.doc.title,
                                        "score": r.score,
                                    })
                                })
                                .collect();
                            serde_json::json!({
                                "jsonrpc": "2.0", "id": id,
                                "result": { "content": [{ "type": "text", "text": serde_json::to_string_pretty(&items).unwrap_or_default() }] }
                            })
                        }
                        Err(e) => serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "error": { "code": -32603, "message": e.to_string() }
                        }),
                    }
                }
                "qmd_vsearch" => {
                    let query = args
                        .and_then(|a| a.get("query"))
                        .and_then(|q| q.as_str())
                        .unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    let limit = args
                        .and_then(|a| a.get("limit"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(10, |v| v as usize);
                    let collection = args
                        .and_then(|a| a.get("collection"))
                        .and_then(|c| c.as_str());

                    let result = (|| -> Result<serde_json::Value> {
                        let mut engine = qmd::embed::EmbeddingEngine::load_default()?;
                        let emb = engine.embed_query(query)?;
                        let rows = guard.search_vec(&emb, limit, collection)?;
                        let items: Vec<_> = rows
                            .iter()
                            .map(|r| {
                                serde_json::json!({
                                    "docid": r.doc.docid(),
                                    "file": r.doc.display_path(),
                                    "title": r.doc.title,
                                    "score": r.score,
                                })
                            })
                            .collect();
                        Ok(serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "result": { "content": [{ "type": "text", "text": serde_json::to_string_pretty(&items).unwrap_or_default() }] }
                        }))
                    })();
                    match result {
                        Ok(v) => v,
                        Err(e) => serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "error": { "code": -32603, "message": e.to_string() }
                        }),
                    }
                }
                "qmd_get" | "qmd_get_file" => {
                    let docid = args
                        .and_then(|a| a.get("docid"))
                        .and_then(|d| d.as_str())
                        .unwrap_or("");
                    let located = guard.find_document_by_docid(docid).ok().flatten();
                    let result = located
                        .and_then(|(coll, path)| guard.get_document(&coll, &path).ok().flatten());
                    match result {
                        Some(doc) => serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "result": {
                                "content": [{ "type": "text", "text": doc.body.as_deref().unwrap_or("") }],
                                "file": doc.display_path(),
                                "title": doc.title,
                            }
                        }),
                        None => serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "error": { "code": -32602, "message": format!("Document not found: {docid}") }
                        }),
                    }
                }
                "qmd_multi_get" => {
                    let pattern = args
                        .and_then(|a| a.get("pattern"))
                        .and_then(|p| p.as_str())
                        .unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    let max_bytes = args
                        .and_then(|a| a.get("max_bytes"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(10240, |v| v as usize);
                    let docs: Vec<qmd::Document> = guard
                        .match_files_by_glob(pattern)
                        .unwrap_or_default()
                        .into_iter()
                        .filter_map(|d| guard.get_document(&d.collection, &d.path).ok().flatten())
                        .filter(|d| d.body.as_deref().is_none_or(|b| b.len() <= max_bytes))
                        .collect();
                    let items: Vec<_> = docs
                        .iter()
                        .map(|d| {
                            serde_json::json!({
                                "file": d.display_path(),
                                "title": d.title,
                                "body": d.body.as_deref().unwrap_or(""),
                            })
                        })
                        .collect();
                    serde_json::json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": { "content": [{ "type": "text", "text": serde_json::to_string_pretty(&items).unwrap_or_default() }] }
                    })
                }
                "qmd_collections" => match guard.list_collections() {
                    Ok(cols) => {
                        let items: Vec<_> = cols
                            .iter()
                            .map(|c| {
                                serde_json::json!({
                                    "name": c.name,
                                    "path": c.pwd,
                                    "docs": c.active_count,
                                })
                            })
                            .collect();
                        serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "result": { "collections": items }
                        })
                    }
                    Err(e) => serde_json::json!({
                        "jsonrpc": "2.0", "id": id,
                        "error": { "code": -32603, "message": e.to_string() }
                    }),
                },
                "qmd_status" => match guard.stats() {
                    Ok(stats) => serde_json::json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": {
                            "total_docs": stats.total_docs,
                            "needs_embedding": stats.needs_embedding,
                            "has_vectors": stats.has_vectors,
                            "is_healthy": stats.is_healthy(),
                        }
                    }),
                    Err(e) => serde_json::json!({
                        "jsonrpc": "2.0", "id": id,
                        "error": { "code": -32603, "message": e.to_string() }
                    }),
                },
                "qmd_query" => {
                    let query = args
                        .and_then(|a| a.get("query"))
                        .and_then(|q| q.as_str())
                        .unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    let limit = args
                        .and_then(|a| a.get("limit"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(10, |v| v as usize);
                    let collection = args
                        .and_then(|a| a.get("collection"))
                        .and_then(|c| c.as_str());

                    let result = (|| -> Result<serde_json::Value> {
                        let mut embed = qmd::embed::EmbeddingEngine::load_default()?;
                        let results = guard
                            .structured_search(query, limit, collection, &mut embed, None, None)?;
                        let items: Vec<_> = results
                            .iter()
                            .map(|r| {
                                serde_json::json!({
                                    "docid": r.doc.docid(),
                                    "file": r.doc.display_path(),
                                    "title": r.doc.title,
                                    "score": r.score,
                                })
                            })
                            .collect();
                        Ok(serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "result": { "content": [{ "type": "text", "text": serde_json::to_string_pretty(&items).unwrap_or_default() }] }
                        }))
                    })();
                    match result {
                        Ok(v) => v,
                        Err(e) => serde_json::json!({
                            "jsonrpc": "2.0", "id": id,
                            "error": { "code": -32603, "message": e.to_string() }
                        }),
                    }
                }
                _ => serde_json::json!({
                    "jsonrpc": "2.0", "id": id,
                    "error": { "code": -32601, "message": format!("Unknown tool: {tool_name}") }
                }),
            }
        }
        _ => serde_json::json!({
            "jsonrpc": "2.0", "id": id,
            "error": { "code": -32601, "message": format!("Unknown method: {method}") }
        }),
    };

    axum::Json(response)
}

/// `qmd mcp stop` — stop background daemon.
fn cmd_mcp_stop() {
    println!("No MCP daemon is running.");
}

fn handle_mcp_request(store: &Store, req: mcp::McpRequest) -> mcp::McpResponse {
    use mcp::{McpResponse, server_info, tools_list};

    match req.method.as_str() {
        "initialize" => {
            let mut resp = server_info();
            resp.id = req.id;
            resp
        }
        "notifications/initialized" => McpResponse::success(req.id, serde_json::json!({})),
        "tools/list" => {
            let mut resp = tools_list();
            resp.id = req.id;
            resp
        }

        "tools/call" => {
            let Some(ref params) = req.params else {
                return McpResponse::error(req.id, -32600, "Missing params".to_string());
            };
            let tool_name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments");

            match tool_name {
                "qmd_search" => {
                    let query = args
                        .and_then(|a| a.get("query"))
                        .and_then(|q| q.as_str())
                        .unwrap_or("");
                    #[allow(clippy::cast_possible_truncation)]
                    let limit = args
                        .and_then(|a| a.get("limit"))
                        .and_then(serde_json::Value::as_u64)
                        .map_or(10, |v| v as usize);
                    let collection = args
                        .and_then(|a| a.get("collection"))
                        .and_then(|c| c.as_str());

                    match store.search_fts(query, limit, collection) {
                        Ok(results) => {
                            let items: Vec<_> = results
                                .iter()
                                .map(|r| {
                                    json!({
                                        "docid": r.doc.docid(),
                                        "file": r.doc.display_path(),
                                        "title": r.doc.title,
                                        "score": r.score,
                                        "context": r.doc.context,
                                    })
                                })
                                .collect();
                            McpResponse::success(
                                req.id,
                                json!({
                                    "content": [{
                                        "type": "text",
                                        "text": serde_json::to_string_pretty(&items)
                                            .unwrap_or_default()
                                    }]
                                }),
                            )
                        }
                        Err(e) => McpResponse::error(req.id, -32603, e.to_string()),
                    }
                }

                "qmd_get" | "qmd_get_file" => {
                    let docid = args
                        .and_then(|a| a.get("docid"))
                        .and_then(|d| d.as_str())
                        .unwrap_or("");

                    let located = store.find_document_by_docid(docid).ok().flatten();
                    let result = located
                        .and_then(|(coll, path)| store.get_document(&coll, &path).ok().flatten());

                    match result {
                        Some(doc) => McpResponse::success(
                            req.id,
                            json!({
                                "content": [{
                                    "type": "text",
                                    "text": doc.body.as_deref().unwrap_or("")
                                }],
                                "file": doc.display_path(),
                                "title": doc.title,
                            }),
                        ),
                        None => McpResponse::error(
                            req.id,
                            -32602,
                            format!("Document not found: {docid}"),
                        ),
                    }
                }

                "qmd_collections" => match store.list_collections() {
                    Ok(cols) => {
                        let items: Vec<_> = cols
                            .iter()
                            .map(|c| {
                                json!({
                                    "name": c.name,
                                    "path": c.pwd,
                                    "docs": c.active_count,
                                    "last_modified": c.last_modified,
                                })
                            })
                            .collect();
                        McpResponse::success(
                            req.id,
                            json!({
                                "content": [{
                                    "type": "text",
                                    "text": serde_json::to_string_pretty(&items)
                                        .unwrap_or_default()
                                }]
                            }),
                        )
                    }
                    Err(e) => McpResponse::error(req.id, -32603, e.to_string()),
                },

                "qmd_status" => match store.stats() {
                    Ok(stats) => {
                        let status = json!({
                            "total_docs": stats.total_docs,
                            "needs_embedding": stats.needs_embedding,
                            "has_vectors": stats.has_vectors,
                            "is_healthy": stats.is_healthy(),
                        });
                        McpResponse::success(
                            req.id,
                            json!({
                                "content": [{
                                    "type": "text",
                                    "text": serde_json::to_string_pretty(&status)
                                        .unwrap_or_default()
                                }]
                            }),
                        )
                    }
                    Err(e) => McpResponse::error(req.id, -32603, e.to_string()),
                },

                _ => McpResponse::error(req.id, -32601, format!("Unknown tool: {tool_name}")),
            }
        }

        _ => McpResponse::error(req.id, -32601, format!("Unknown method: {}", req.method)),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// `qmd pull` — download models
// ──────────────────────────────────────────────────────────────────────────────

async fn cmd_pull(refresh: bool) -> Result<()> {
    use qmd::ModelManager;

    let manager = ModelManager::new()?;
    eprintln!("Checking models in {}…", manager.models_dir().display());
    let models = manager.list_models();
    let mut any_downloaded = false;

    for (name, repo, exists) in &models {
        if *exists && !refresh {
            eprintln!("  ok   {name}");
        } else {
            eprintln!("  dl   {name}  ({repo})");
            manager.download_model(name).await?;
            any_downloaded = true;
            eprintln!("  done {name}");
        }
    }

    if any_downloaded {
        eprintln!("All models ready.");
    } else {
        eprintln!("All models already present.");
    }
    Ok(())
}

// ──────────────────────────────────────────────────────────────────────────────
// `qmd models` — model management
// ──────────────────────────────────────────────────────────────────────────────

async fn cmd_models(action: ModelAction) -> Result<()> {
    use qmd::ModelManager;

    let manager = ModelManager::new()?;

    match action {
        ModelAction::Setup => {
            eprintln!("Checking models in {}…", manager.models_dir().display());
            let models = manager.list_models();
            let mut any_downloaded = false;

            for (name, repo, exists) in &models {
                if *exists {
                    eprintln!("  ok   {name}");
                } else {
                    eprintln!("  dl   {name}  ({repo})");
                    manager.download_model(name).await?;
                    any_downloaded = true;
                    eprintln!("  done {name}");
                }
            }

            if any_downloaded {
                eprintln!("All models ready.");
            } else {
                eprintln!("All models already present.");
            }
        }

        ModelAction::List => {
            let models = manager.list_models();
            eprintln!("{:<45} {:<8} REPO", "FILE", "STATUS");
            eprintln!("{}", "-".repeat(80));
            for (name, repo, exists) in models {
                let status = if exists { "ok" } else { "missing" };
                eprintln!("{name:<45} {status:<8} {repo}");
            }
        }

        ModelAction::Clean => {
            let count = manager.clean()?;
            if count == 0 {
                eprintln!("No models to remove.");
            } else {
                eprintln!("Removed {count} model file(s).");
            }
        }

        ModelAction::Pull { name } => {
            eprintln!("Downloading {name}…");
            let path = manager.download_model(&name).await?;
            eprintln!("Saved to {}", path.display());
        }
    }

    Ok(())
}

// ──────────────────────────────────────────────────────────────────────────────
// Helpers
// ──────────────────────────────────────────────────────────────────────────────

/// Format byte size as human-readable string.
#[allow(clippy::cast_precision_loss)]
fn format_size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

/// Prepend line numbers to each line of text, starting at `start` (1-indexed).
fn add_line_numbers(text: &str, start: usize) -> String {
    text.lines()
        .enumerate()
        .map(|(i, line)| format!("{:>6}  {line}", i + start))
        .collect::<Vec<_>>()
        .join("\n")
}
