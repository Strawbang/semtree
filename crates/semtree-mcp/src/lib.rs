//! **semtree as an MCP server: local semantic code search for AI agents.**
//!
//! Exposes an indexed codebase over the Model Context Protocol so an agent can
//! find code by meaning instead of guessing filenames or grepping for exact
//! identifiers. Everything runs on-device: no API key, no daemon, no code
//! leaving the machine.
//!
//! The [`semtree-mcp`](crate) binary is the usual entry point; this library is
//! what it is built from, and what you would reuse to fold semtree's tools into
//! a larger MCP server of your own.
//!
//! # Tools
//!
//! | Tool | Answers |
//! |------|---------|
//! | `search_code` | "where is the code that does X?" - locations, cheap |
//! | `get_context` | "show me that code" - full source, prompt-shaped |
//! | `index_status` | "what is actually indexed here?" |
//! | `reindex` | "the tree changed, catch up" |
//!
//! The split between the first two is deliberate: an agent locating code pays
//! for filenames and line numbers, and only pays for source text once it knows
//! what it wants to read.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use rmcp::{
    ErrorData, ServerHandler,
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
};
use schemars::JsonSchema;
use semtree_rag::{IndexSession, RebuildReason, SearchFilters, SearchMode};
use serde::Deserialize;
use tokio::sync::RwLock;
use tracing::{info, warn};

mod format;
mod startup;

pub use startup::{Options, open};

/// Default number of results a tool returns when the caller does not say.
const DEFAULT_TOP_K: usize = 5;
/// Ceiling on `top_k`, so one call cannot flood an agent's context window.
const MAX_TOP_K: usize = 50;

#[derive(Deserialize, JsonSchema)]
pub struct SearchArgs {
    /// What you are looking for, in plain language. Describe behaviour
    /// ("where are auth tokens validated"), not filenames.
    pub query: String,
    /// Maximum number of results. Defaults to 5, capped at 50.
    #[serde(default)]
    pub top_k: Option<usize>,
    /// Restrict to these languages, e.g. ["rust", "typescript"].
    #[serde(default)]
    pub lang: Option<Vec<String>>,
    /// Restrict to these chunk kinds, e.g. ["function", "struct"].
    #[serde(default)]
    pub kind: Option<Vec<String>>,
    /// Restrict to files whose path contains this substring, e.g. "src/auth".
    #[serde(default)]
    pub path: Option<String>,
    /// Matching strategy: "hybrid" (default), "semantic", or "lexical".
    #[serde(default)]
    pub mode: Option<String>,
    /// Include each result's source code. Off by default: use `get_context`
    /// when you want to read the code.
    #[serde(default)]
    pub include_code: Option<bool>,
}

#[derive(Deserialize, JsonSchema)]
pub struct ContextArgs {
    /// What you are looking for, in plain language.
    pub query: String,
    /// How many chunks to include. Defaults to 5, capped at 50.
    #[serde(default)]
    pub top_k: Option<usize>,
}

#[derive(Deserialize, JsonSchema)]
pub struct ReindexArgs {
    /// Rebuild from scratch instead of updating only changed files.
    #[serde(default)]
    pub full: Option<bool>,
}

/// An indexed project served over MCP.
#[derive(Clone)]
pub struct SemtreeMcp {
    /// Behind a lock because `reindex` mutates the index while searches read
    /// it, and because the startup refresh runs concurrently with the first
    /// tool calls.
    session: Arc<RwLock<IndexSession>>,
    source_root: Arc<PathBuf>,
}

#[tool_router]
impl SemtreeMcp {
    /// Serve an already-open session over `source_root`.
    pub fn new(session: IndexSession, source_root: impl Into<PathBuf>) -> Self {
        Self {
            session: Arc::new(RwLock::new(session)),
            source_root: Arc::new(source_root.into()),
        }
    }

    /// Bring the index up to date with the files on disk, and persist it.
    ///
    /// Held under the write lock, so searches issued meanwhile wait rather than
    /// racing a half-updated index.
    pub async fn refresh(&self, full: bool) -> Result<String, semtree_rag::RagError> {
        let mut session = self.session.write().await;
        let report = session.index(&self.source_root, full, |_, _| {}).await?;
        session.save()?;

        let chunks = report.chunks_indexed;
        let summary = match &report.rebuilt {
            None => format!("Incremental update: {chunks} chunks re-indexed."),
            Some(RebuildReason::Requested) => format!("Full rebuild: {chunks} chunks indexed."),
            Some(reason) => format!("Full rebuild ({reason}): {chunks} chunks indexed."),
        };
        info!("{summary}");
        Ok(summary)
    }

    #[tool(
        name = "search_code",
        description = "Find code by meaning across the indexed project. Give a plain-language \
                       description of the behaviour you are looking for and get back the most \
                       relevant functions, types and methods with their file:line locations. \
                       Returns locations only unless include_code is set; call get_context to \
                       read the code."
    )]
    pub async fn search_code(
        &self,
        Parameters(args): Parameters<SearchArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let top_k = clamp_top_k(args.top_k);
        let mode = match args.mode.as_deref() {
            None => SearchMode::Hybrid,
            Some(raw) => SearchMode::parse(raw).ok_or_else(|| {
                ErrorData::invalid_params(
                    format!("unknown mode '{raw}' (expected: hybrid, semantic, lexical)"),
                    None,
                )
            })?,
        };

        let mut filters = SearchFilters::default()
            .with_language_names(args.lang.unwrap_or_default())
            .map_err(invalid_params)?
            .with_kind_names(args.kind.unwrap_or_default())
            .map_err(invalid_params)?;
        if let Some(path) = args.path {
            filters = filters.with_path(path);
        }

        let session = self.session.read().await;
        let results = session
            .search(&args.query, top_k, mode, &filters)
            .await
            .map_err(internal_error)?;

        Ok(text(format::results(
            &args.query,
            &results,
            args.include_code.unwrap_or(false),
        )))
    }

    #[tool(
        name = "get_context",
        description = "Fetch the source of the code most relevant to a plain-language query, \
                       assembled into a ready-to-read context block with file:line headers. Use \
                       this once search_code has told you roughly what you are after, or when \
                       you want the code itself rather than a list of locations."
    )]
    pub async fn get_context(
        &self,
        Parameters(args): Parameters<ContextArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let session = self.session.read().await;
        let window = session
            .context(&args.query, clamp_top_k(args.top_k), SearchMode::Hybrid)
            .await
            .map_err(internal_error)?;

        Ok(text(format::context(&window)))
    }

    #[tool(
        name = "index_status",
        description = "Report what is currently indexed: how many chunks and files, which \
                       languages, and which embedding model built the index. Use it when search \
                       results look thin, to tell an empty index apart from a query that simply \
                       did not match."
    )]
    pub async fn index_status(&self) -> Result<CallToolResult, ErrorData> {
        // A refresh holds the write lock, sometimes for a while on a first
        // index. Reporting that is more useful than blocking on a question
        // whose whole point is "what is going on right now".
        let Ok(session) = self.session.try_read() else {
            return Ok(text(format!(
                "Indexing {} right now; search results will be incomplete until it finishes.",
                self.source_root.display()
            )));
        };

        Ok(text(format::status(
            &session.stats(),
            &self.source_root,
            session.index_dir(),
        )))
    }

    #[tool(
        name = "reindex",
        description = "Bring the index up to date with the files on disk. Only changed files are \
                       re-embedded unless full is set. The server already refreshes at startup, \
                       so this is for picking up edits made during a session."
    )]
    pub async fn reindex(
        &self,
        Parameters(args): Parameters<ReindexArgs>,
    ) -> Result<CallToolResult, ErrorData> {
        let summary = self
            .refresh(args.full.unwrap_or(false))
            .await
            .map_err(internal_error)?;
        Ok(text(summary))
    }
}

// `#[tool_handler]` derives `list_tools`/`call_tool` from the `#[tool]` methods
// above; `get_info` is overridden so the server introduces itself as semtree
// rather than reporting rmcp's own crate name.
#[tool_handler]
impl ServerHandler for SemtreeMcp {
    fn get_info(&self) -> ServerConfig {
        // Both `Implementation` and `ServerConfig` are #[non_exhaustive], so start
        // from a default and override what matters.
        let mut server_info = Implementation::from_build_env();
        server_info.name = "semtree".into();
        server_info.version = env!("CARGO_PKG_VERSION").to_string();
        server_info.title = Some("semtree code search".into());
        server_info.description =
            Some("Local, on-device semantic search over an indexed codebase.".into());
        server_info.website_url = Some("https://github.com/rustkit-ai/semtree".into());

        let mut info = ServerConfig::default();
        info.capabilities = ServerCapabilities::builder().enable_tools().build();
        info.server_info = server_info;
        info.instructions = Some(format!(
            "Semantic code search over {}. Call `search_code` with a plain-language description \
             of what you are looking for to get file:line locations, then `get_context` to read \
             the code behind them. Prefer this over guessing filenames: it matches meaning, so \
             it finds code whose wording you could not have guessed.",
            self.source_root.display()
        ));
        info
    }
}

/// Spawn the startup refresh in the background.
///
/// Indexing a large tree can take minutes, and an MCP client that is still
/// waiting on `initialize` will give up long before that. So the server comes
/// up immediately and catches up behind the write lock: a tool call that
/// arrives mid-refresh waits for correct results instead of the whole session
/// failing to start.
pub fn spawn_startup_refresh(server: &SemtreeMcp, full: bool) {
    let server = server.clone();
    tokio::spawn(async move {
        if let Err(e) = server.refresh(full).await {
            warn!("startup indexing failed: {e}");
        }
    });
}

fn clamp_top_k(requested: Option<usize>) -> usize {
    requested.unwrap_or(DEFAULT_TOP_K).clamp(1, MAX_TOP_K)
}

fn text(body: String) -> CallToolResult {
    CallToolResult::success(vec![ContentBlock::text(body)])
}

fn internal_error(e: impl std::fmt::Display) -> ErrorData {
    ErrorData::internal_error(e.to_string(), None)
}

fn invalid_params(e: impl std::fmt::Display) -> ErrorData {
    ErrorData::invalid_params(e.to_string(), None)
}

/// Where the index for `source_root` lives, given a config's `index_dir`.
///
/// A relative `index_dir` is resolved against the project, not the process's
/// working directory: an MCP client starts servers from wherever it happens to
/// be, and `.semtree` is meant to sit next to the code.
pub fn resolve_index_dir(source_root: &Path, index_dir: &str) -> PathBuf {
    let configured = Path::new(index_dir);
    if configured.is_absolute() {
        configured.to_path_buf()
    } else {
        source_root.join(configured)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn top_k_is_bounded_on_both_ends() {
        assert_eq!(clamp_top_k(None), DEFAULT_TOP_K);
        assert_eq!(
            clamp_top_k(Some(0)),
            1,
            "zero results is never what a caller meant"
        );
        assert_eq!(clamp_top_k(Some(10_000)), MAX_TOP_K);
        assert_eq!(clamp_top_k(Some(7)), 7);
    }

    #[test]
    fn relative_index_dirs_follow_the_project_not_the_cwd() {
        let root = Path::new("/work/project");
        assert_eq!(
            resolve_index_dir(root, ".semtree"),
            PathBuf::from("/work/project/.semtree")
        );
        assert_eq!(
            resolve_index_dir(root, "/var/cache/semtree"),
            PathBuf::from("/var/cache/semtree")
        );
    }
}
