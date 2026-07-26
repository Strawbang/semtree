//! The `semtree-mcp` binary: serve a codebase to AI agents over MCP.

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use rmcp::{ServiceExt, transport::stdio};
use semtree_mcp::{Options, open, spawn_startup_refresh};
use tracing::info;

#[derive(Parser)]
#[command(
    name = "semtree-mcp",
    about = "MCP server for semtree: local semantic code search for AI agents",
    version
)]
struct Cli {
    /// Project to index and serve
    #[arg(default_value = ".")]
    project: PathBuf,

    /// Where to keep the index (default: index_dir from .semtree.toml, or <project>/.semtree)
    #[arg(long)]
    index_dir: Option<PathBuf>,

    /// Config file to read (default: .semtree.toml in the project)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Serve the index exactly as it is on disk, without catching up on edits
    #[arg(long)]
    no_refresh: bool,

    /// Rebuild the index from scratch at startup
    #[arg(long)]
    full: bool,
}

#[tokio::main]
async fn main() -> Result<()> {
    // stdout carries the MCP JSON-RPC stream and nothing else, so every log
    // line goes to stderr. A stray println here would corrupt the protocol.
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("semtree_mcp=info".parse()?),
        )
        .init();

    let cli = Cli::parse();

    let server = open(&Options {
        source_root: cli.project,
        index_dir: cli.index_dir,
        config: cli.config,
    })?;

    if cli.no_refresh {
        info!("serving the index as-is (--no-refresh)");
    } else {
        spawn_startup_refresh(&server, cli.full);
    }

    let service = server.serve(stdio()).await?;
    service.waiting().await?;
    Ok(())
}
