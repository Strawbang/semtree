use std::path::Path;

use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use semtree_core::SemtreeConfig;
use semtree_rag::{RebuildReason, collect_indexable_files};

use super::open_session;

pub async fn run(path: &Path, index_dir: &Path, config: &SemtreeConfig, full: bool) -> Result<()> {
    let mut session = open_session(config, index_dir)?;

    // Say why before the work starts, not after: a rebuild of a large tree is
    // the slow path, and "this will take a while because X" is only useful up
    // front. A first-ever index needs no explanation.
    if let Some(reason) = session.pending_rebuild()
        && !matches!(reason, RebuildReason::Missing)
    {
        eprintln!("Rebuilding from scratch: {reason}.");
    }

    let bar = ProgressBar::new(collect_indexable_files(path).len() as u64);
    bar.set_style(
        ProgressStyle::with_template(
            "{spinner:.cyan} [{bar:40.cyan/blue}] {pos}/{len} files  ({elapsed})",
        )
        .unwrap()
        .progress_chars("=>-"),
    );

    let report = session
        .index(path, full, |done, _total| bar.set_position(done as u64))
        .await?;

    bar.finish_and_clear();
    session.save()?;

    let mode = if report.was_incremental() {
        "incremental"
    } else {
        "full"
    };
    println!(
        "Done ({mode}). Indexed {} chunks → {}",
        report.chunks_indexed,
        index_dir.display()
    );
    Ok(())
}
