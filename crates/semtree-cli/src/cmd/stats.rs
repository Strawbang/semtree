use std::path::Path;

use anyhow::Result;
use semtree_rag::{IndexStats, RagError};

pub fn run(index_dir: &Path) -> Result<()> {
    let stats = match IndexStats::open(index_dir) {
        Err(RagError::NoIndex(dir)) => anyhow::bail!(
            "No index found at {}. Run `semtree index <path>` first.",
            dir.display()
        ),
        other => other?,
    };

    println!("=== Index: {} ===\n", index_dir.display());

    if stats.chunks == 0 {
        println!("  Empty. Run `semtree index <path>` to fill it.");
        return Ok(());
    }

    println!("  Chunks   : {}", stats.chunks);
    println!("  Files    : {}", stats.files);
    if let Some(size) = dir_size(index_dir) {
        println!("  Size     : {}", human_bytes(size));
    }
    println!("  Embedder : {}", stats.embedder);
    println!("  Metric   : {}", stats.store);

    print_breakdown("By language", &stats.by_language, stats.chunks);
    print_breakdown("By kind", &stats.by_kind, stats.chunks);

    Ok(())
}

fn print_breakdown<T: std::fmt::Display>(title: &str, counts: &[(T, usize)], total: usize) {
    println!("\n{title}:");
    for (label, count) in counts {
        let pct = count * 100 / total;
        println!("  {:12} {count:>5}  ({pct}%)", format!("{label}:"));
    }
}

fn dir_size(dir: &Path) -> Option<u64> {
    std::fs::read_dir(dir).ok().map(|entries| {
        entries
            .flatten()
            .filter_map(|e| e.metadata().ok().map(|m| m.len()))
            .sum()
    })
}

fn human_bytes(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    }
}
