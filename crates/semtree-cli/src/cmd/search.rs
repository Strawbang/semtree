use std::path::Path;

use anyhow::{Result, anyhow};
use semtree_core::SemtreeConfig;
use semtree_rag::{SearchFilters, SearchMode};
use serde::Serialize;

use super::open_existing_session;

/// Raw filter values as typed on the command line.
#[derive(Default)]
pub struct FilterArgs {
    pub langs: Vec<String>,
    pub kinds: Vec<String>,
    pub path: Option<String>,
}

impl FilterArgs {
    fn resolve(self) -> Result<SearchFilters> {
        let mut filters = SearchFilters::default()
            .with_language_names(self.langs)?
            .with_kind_names(self.kinds)?;
        if let Some(path) = self.path {
            filters = filters.with_path(path);
        }
        Ok(filters)
    }
}

#[derive(Serialize)]
struct SearchResultJson {
    rank: usize,
    score: f32,
    name: Option<String>,
    kind: String,
    language: String,
    path: String,
    line: usize,
    content: String,
}

pub async fn run(
    query: &str,
    top_k: usize,
    index_dir: &Path,
    config: &SemtreeConfig,
    filters: FilterArgs,
    mode: &str,
    json: bool,
) -> Result<()> {
    // Parse the filters before loading the index: a typo should fail in
    // milliseconds, not after the embedding model boots.
    let filters = filters.resolve()?;
    let mode = SearchMode::parse(mode).ok_or_else(|| {
        anyhow!("unknown search mode '{mode}' (expected: hybrid, semantic, lexical)")
    })?;

    let session = open_existing_session(config, index_dir)?;
    let results = session.search(query, top_k, mode, &filters).await?;

    if json {
        let payload: Vec<SearchResultJson> = results
            .iter()
            .enumerate()
            .map(|(i, result)| SearchResultJson {
                rank: i + 1,
                score: result.score,
                name: result.chunk.name.clone(),
                kind: result.chunk.kind.to_string(),
                language: result.chunk.language.to_string(),
                path: result.chunk.path.display().to_string(),
                line: result.chunk.span.start_line + 1,
                content: result.chunk.content.clone(),
            })
            .collect();
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if results.is_empty() {
        println!("No results.");
        return Ok(());
    }

    println!("Results for: \"{query}\"\n");
    for (i, result) in results.iter().enumerate() {
        let chunk = result.chunk;
        println!(
            "{}. [{}] {}  (score: {:.3})\n   {}:{}",
            i + 1,
            chunk.kind,
            chunk.name.as_deref().unwrap_or("?"),
            result.score,
            chunk.path.display(),
            chunk.span.start_line + 1,
        );

        let preview: String = chunk.content.lines().take(3).collect::<Vec<_>>().join("\n");
        println!("   {preview}\n");
    }

    Ok(())
}
