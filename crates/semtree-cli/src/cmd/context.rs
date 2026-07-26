use std::path::Path;

use anyhow::{Result, anyhow};
use semtree_core::SemtreeConfig;
use semtree_rag::SearchMode;

use super::open_existing_session;

pub async fn run(
    query: &str,
    top_k: usize,
    index_dir: &Path,
    config: &SemtreeConfig,
    mode: &str,
    json: bool,
) -> Result<()> {
    let mode = SearchMode::parse(mode).ok_or_else(|| {
        anyhow!("unknown search mode '{mode}' (expected: hybrid, semantic, lexical)")
    })?;

    let session = open_existing_session(config, index_dir)?;
    let window = session.context(query, top_k, mode).await?;

    if json {
        println!("{}", serde_json::to_string_pretty(&window)?);
        return Ok(());
    }

    println!("=== Context for: \"{query}\" ===\n");
    for (i, snippet) in window.snippets.iter().enumerate() {
        println!(
            "[{}] {} - {}:{} (score: {:.3})",
            i + 1,
            snippet.name.as_deref().unwrap_or("?"),
            snippet.path,
            snippet.start_line,
            snippet.score
        );
        println!("```\n{}\n```\n", snippet.content);
    }

    println!("=== Prompt ===\n{}", window.prompt);
    Ok(())
}
