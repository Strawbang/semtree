pub mod analyze;
pub mod context;
pub mod index;
pub mod init;
pub mod search;
pub mod stats;

use anyhow::{Result, bail};
use std::path::Path;

use semtree_core::SemtreeConfig;
use semtree_rag::{IndexSession, RagError};

/// Open the index at `index_dir`, creating an empty session if there is none.
pub fn open_session(config: &SemtreeConfig, index_dir: &Path) -> Result<IndexSession> {
    let (embedder, store) = semtree::backends_from_config(config)?;
    Ok(IndexSession::open(embedder, store, index_dir)?)
}

/// Open an index that must already exist. Read-only commands use this so
/// "nothing indexed yet" never looks like "nothing matched".
pub fn open_existing_session(config: &SemtreeConfig, index_dir: &Path) -> Result<IndexSession> {
    let (embedder, store) = semtree::backends_from_config(config)?;
    match IndexSession::open_existing(embedder, store, index_dir) {
        Err(RagError::NoIndex(dir)) => bail!(
            "No index found at {}. Run `semtree index <path>` first.",
            dir.display()
        ),
        other => Ok(other?),
    }
}
