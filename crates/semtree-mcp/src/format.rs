//! Rendering tool results as text for an agent to read.
//!
//! Everything here is shaped around a reader that pays per token: locations
//! first, code only when asked, and an explicit sentence when there is nothing
//! to report - an empty response reads as a failure, and agents retry failures.

use std::path::Path;

use semtree_rag::{ContextWindow, IndexStats, SearchResult};

/// Lines of source shown per result when `include_code` is on. Enough to
/// recognize a function, not enough to be a substitute for reading it.
const PREVIEW_LINES: usize = 8;

pub fn results(query: &str, results: &[SearchResult<'_>], include_code: bool) -> String {
    if results.is_empty() {
        return format!(
            "No matches for \"{query}\".\n\
             The index may not cover this code, or the wording may be too specific. \
             Call index_status to see what is indexed."
        );
    }

    let mut out = format!("{} results for \"{query}\":\n\n", results.len());

    for (i, result) in results.iter().enumerate() {
        let chunk = result.chunk;
        out.push_str(&format!(
            "{}. {} {} - {}:{} (score {:.3})\n",
            i + 1,
            chunk.kind,
            chunk.name.as_deref().unwrap_or("(anonymous)"),
            chunk.path.display(),
            chunk.span.start_line + 1,
            result.score,
        ));

        // One line of doc comment is often the difference between "which of
        // these five results do I want" and having to open all five.
        if let Some(doc) = &chunk.doc
            && let Some(first) = doc.lines().find(|l| !l.trim().is_empty())
        {
            out.push_str(&format!("   {}\n", first.trim()));
        }

        if include_code {
            out.push_str("```\n");
            for line in chunk.content.lines().take(PREVIEW_LINES) {
                out.push_str(line);
                out.push('\n');
            }
            if chunk.content.lines().count() > PREVIEW_LINES {
                out.push_str("...\n");
            }
            out.push_str("```\n");
        }
    }

    out
}

pub fn context(window: &ContextWindow) -> String {
    if window.snippets.is_empty() {
        return format!(
            "No code matched \"{}\". Call index_status to check what is indexed.",
            window.query
        );
    }
    window.prompt.clone()
}

pub fn status(stats: &IndexStats, source_root: &Path, index_dir: &Path) -> String {
    if stats.chunks == 0 {
        return format!(
            "Nothing indexed yet for {} (index at {}). Call reindex to build it.",
            source_root.display(),
            index_dir.display(),
        );
    }

    let languages = stats
        .by_language
        .iter()
        .map(|(lang, count)| format!("{lang} ({count})"))
        .collect::<Vec<_>>()
        .join(", ");

    let mut out = format!(
        "Project  : {}\n\
         Index    : {}\n\
         Indexed  : {} chunks across {} files\n\
         Languages: {languages}\n\
         Embedder : {}\n",
        source_root.display(),
        index_dir.display(),
        stats.chunks,
        stats.files,
        stats.embedder,
    );

    // Fewer vectors than chunks means part of the indexed code is unreachable
    // by semantic search, which looks like "the query did not match".
    if let Some(vectors) = stats.vectors
        && vectors != stats.chunks
    {
        out.push_str(&format!(
            "Warning  : {vectors} vectors for {} chunks; run reindex with full=true\n",
            stats.chunks,
        ));
    }

    out
}

#[cfg(test)]
mod tests {
    use semtree_core::{Chunk, ChunkKind, Language, Span};

    use super::*;

    fn chunk() -> Chunk {
        Chunk {
            id: "c1".into(),
            path: "src/auth.rs".into(),
            language: Language::Rust,
            kind: ChunkKind::Function,
            name: Some("verify_token".into()),
            content: (1..=20)
                .map(|n| format!("line {n}"))
                .collect::<Vec<_>>()
                .join("\n"),
            span: Span::new(0, 10, 41, 60),
            doc: Some("Checks a bearer token against the session store.".into()),
        }
    }

    #[test]
    fn empty_results_say_so_and_suggest_a_next_step() {
        let out = results("where is the parser", &[], false);
        assert!(out.contains("No matches"));
        assert!(out.contains("index_status"), "points at a way to diagnose");
    }

    #[test]
    fn results_lead_with_a_navigable_location() {
        let chunk = chunk();
        let out = results(
            "token checks",
            &[SearchResult {
                score: 0.87,
                chunk: &chunk,
            }],
            false,
        );

        assert!(out.contains("src/auth.rs:42"), "file:line is clickable");
        assert!(out.contains("function verify_token"));
        assert!(out.contains("Checks a bearer token"), "doc line survives");
        assert!(!out.contains("line 1\n"), "code stays out unless asked");
    }

    #[test]
    fn code_is_previewed_not_dumped() {
        let chunk = chunk();
        let out = results(
            "token checks",
            &[SearchResult {
                score: 0.87,
                chunk: &chunk,
            }],
            true,
        );

        assert!(out.contains("line 1"));
        assert!(out.contains(&format!("line {PREVIEW_LINES}")));
        assert!(
            !out.contains("line 20"),
            "a long chunk is truncated rather than pasted whole"
        );
        assert!(out.contains("..."), "truncation is visible");
    }
}
