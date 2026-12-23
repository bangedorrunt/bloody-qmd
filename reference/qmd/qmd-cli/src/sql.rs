// governed-by: docs/decisions/0002-integrate-paperclip-arxiv-concepts.md

//! SQL command implementation for QMD CLI.

use anyhow::Result;
use qmd::Store;

/// Execute a raw SQL query and print results.
pub fn cmd_sql(store: &Store, query: &str) -> Result<()> {
    let results = store.execute_sql(query)?;

    if results.is_empty() {
        println!("No results.");
        return Ok(());
    }

    // Print results as pretty-printed JSON.
    println!("{}", serde_json::to_string_pretty(&results)?);

    Ok(())
}
