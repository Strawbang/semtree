//! What an agent actually gets back from each tool.
//!
//! Runs against deterministic fake backends, so the assertions are about the
//! server's behaviour and wording rather than about embedding quality.

mod fakes;

use std::sync::Arc;

use fakes::{BagOfWords, MemStore};
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::CallToolResult;
use semtree_mcp::{ContextArgs, ReindexArgs, SearchArgs, SemtreeMcp};
use semtree_rag::IndexSession;
use tempfile::TempDir;

fn fixture() -> TempDir {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("src");
    std::fs::create_dir_all(&src).unwrap();

    std::fs::write(
        src.join("auth.rs"),
        "/// Validates a bearer token against the session store.\n\
         pub fn verify_session_token(token: &str) -> bool {\n    !token.is_empty()\n}\n",
    )
    .unwrap();
    std::fs::write(
        src.join("shapes.py"),
        "def area_of_circle(radius):\n    return 3.14 * radius * radius\n",
    )
    .unwrap();

    dir
}

/// A server over `project`, with its index already built.
async fn server(project: &TempDir) -> (SemtreeMcp, TempDir) {
    let index_dir = tempfile::tempdir().unwrap();
    let session = IndexSession::open(
        Arc::new(BagOfWords::new("fake")),
        Arc::new(MemStore::default()),
        index_dir.path(),
    )
    .unwrap();

    let server = SemtreeMcp::new(session, project.path());
    server.refresh(false).await.unwrap();
    // The index dir is returned so the caller keeps it alive for the test.
    (server, index_dir)
}

fn body(result: CallToolResult) -> String {
    result
        .content
        .iter()
        .filter_map(|block| block.as_text().map(|t| t.text.clone()))
        .collect::<Vec<_>>()
        .join("\n")
}

fn search(query: &str) -> Parameters<SearchArgs> {
    Parameters(SearchArgs {
        query: query.to_string(),
        top_k: None,
        lang: None,
        kind: None,
        path: None,
        mode: Some("semantic".into()),
        include_code: None,
    })
}

#[tokio::test]
async fn search_returns_navigable_locations_without_the_code() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let out = body(
        server
            .search_code(search("verify session token"))
            .await
            .unwrap(),
    );

    assert!(out.contains("verify_session_token"), "got: {out}");
    assert!(
        out.contains("auth.rs:"),
        "locations are file:line, got: {out}"
    );
    assert!(
        !out.contains("!token.is_empty()"),
        "source code is not included by default, got: {out}"
    );
}

#[tokio::test]
async fn search_includes_code_on_request() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let mut args = search("verify session token");
    args.0.include_code = Some(true);
    let out = body(server.search_code(args).await.unwrap());

    assert!(out.contains("!token.is_empty()"), "got: {out}");
}

#[tokio::test]
async fn a_language_filter_admits_nothing_else() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let mut args = search("area of a circle");
    args.0.lang = Some(vec!["python".into()]);
    let out = body(server.search_code(args).await.unwrap());

    assert!(out.contains("area_of_circle"), "got: {out}");
    assert!(
        !out.contains("auth.rs"),
        "the Rust file is filtered out, got: {out}"
    );
}

#[tokio::test]
async fn an_unknown_filter_is_a_bad_request_not_an_empty_result() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let mut args = search("anything");
    args.0.lang = Some(vec!["klingon".into()]);
    let err = server.search_code(args).await.unwrap_err();

    let message = err.message.to_string();
    assert!(
        message.contains("klingon"),
        "names the bad value: {message}"
    );
    assert!(
        message.contains("rust"),
        "and lists what would have worked: {message}"
    );
}

#[tokio::test]
async fn an_unknown_mode_is_rejected() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let mut args = search("anything");
    args.0.mode = Some("telepathy".into());
    assert!(server.search_code(args).await.is_err());
}

#[tokio::test]
async fn a_query_that_matches_nothing_says_so() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(project.path().join("empty.rs"), "// nothing here\n").unwrap();
    let (server, _index) = server(&project).await;

    let out = body(
        server
            .search_code(search("quantum entanglement"))
            .await
            .unwrap(),
    );
    assert!(
        out.contains("No matches") || out.contains("index_status"),
        "an empty result explains itself rather than returning nothing: {out}"
    );
}

#[tokio::test]
async fn context_returns_the_source_itself() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let out = body(
        server
            .get_context(Parameters(ContextArgs {
                query: "verify session token".into(),
                top_k: Some(2),
            }))
            .await
            .unwrap(),
    );

    assert!(out.contains("!token.is_empty()"), "got: {out}");
    assert!(
        out.contains("auth.rs:"),
        "with a location to open, got: {out}"
    );
}

#[tokio::test]
async fn status_reports_what_is_indexed() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let out = body(server.index_status().await.unwrap());

    assert!(out.contains("rust"), "languages are listed: {out}");
    assert!(out.contains("python"), "all of them: {out}");
    assert!(out.contains("fake"), "the embedder is named: {out}");
}

#[tokio::test]
async fn reindex_picks_up_files_written_after_startup() {
    let project = fixture();
    let (server, _index) = server(&project).await;

    let before = body(
        server
            .search_code(search("evict oldest entry"))
            .await
            .unwrap(),
    );
    assert!(!before.contains("evict_oldest_entry"));

    std::fs::write(
        project.path().join("src/cache.rs"),
        "pub fn evict_oldest_entry() -> Option<String> {\n    None\n}\n",
    )
    .unwrap();

    let summary = body(
        server
            .reindex(Parameters(ReindexArgs { full: None }))
            .await
            .unwrap(),
    );
    assert!(summary.contains("Incremental"), "got: {summary}");

    let after = body(
        server
            .search_code(search("evict oldest entry"))
            .await
            .unwrap(),
    );
    assert!(after.contains("evict_oldest_entry"), "got: {after}");
}
