//! Turning command-line options into a ready-to-serve server.

use std::path::PathBuf;

use anyhow::{Context, Result};
use semtree_core::SemtreeConfig;
use semtree_rag::IndexSession;

use crate::{SemtreeMcp, resolve_index_dir};

/// What to serve, and where its index lives.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// Project root to index and serve.
    pub source_root: PathBuf,
    /// Where to keep the index. Defaults to the config's `index_dir`, resolved
    /// against the project root.
    pub index_dir: Option<PathBuf>,
    /// Config file to read. Defaults to `.semtree.toml` in the project root.
    pub config: Option<PathBuf>,
}

/// Open the index described by `options` and wrap it in a server.
///
/// Does not index anything: the caller decides when to refresh, because that
/// step can take minutes and an MCP client is waiting.
pub fn open(options: &Options) -> Result<SemtreeMcp> {
    // Canonicalize up front so every path the server reports back is absolute
    // and unambiguous, whatever directory the MCP client launched it from.
    let source_root = options
        .source_root
        .canonicalize()
        .with_context(|| format!("cannot read project at {}", options.source_root.display()))?;

    let config = match &options.config {
        Some(path) => {
            let raw = std::fs::read_to_string(path)
                .with_context(|| format!("cannot read config at {}", path.display()))?;
            toml::from_str(&raw).with_context(|| format!("invalid config at {}", path.display()))?
        }
        None => SemtreeConfig::load(&source_root),
    };

    let index_dir = match &options.index_dir {
        Some(dir) => dir.clone(),
        None => resolve_index_dir(&source_root, &config.index_dir),
    };

    let (embedder, store) = semtree::backends_from_config(&config)?;
    let session = IndexSession::open(embedder, store, &index_dir)?;

    Ok(SemtreeMcp::new(session, source_root))
}
