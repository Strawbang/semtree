# semtree-mcp

An [MCP](https://modelcontextprotocol.io) server that lets an AI agent search your codebase by meaning. Part of the [semtree](https://github.com/rustkit-ai/semtree) workspace.

Everything runs on-device: tree-sitter parsing, local embeddings, a local vector index. No API key, no daemon, no code leaving the machine.

## Install

```bash
cargo install semtree-mcp
```

## Use it

Register the server with your agent (Claude Code, Cursor, Windsurf, Zed - anything that speaks MCP):

```json
{
  "mcpServers": {
    "semtree": {
      "command": "semtree-mcp",
      "args": ["/abs/path/to/my-project"]
    }
  }
}
```

That is the whole setup. The server builds the index on first run and catches up on changed files every time it starts, so there is no separate indexing step to remember.

```bash
semtree-mcp ./my-project                # index dir from .semtree.toml, or ./my-project/.semtree
semtree-mcp ./my-project --no-refresh   # serve the index exactly as it is on disk
semtree-mcp ./my-project --full         # rebuild from scratch at startup
semtree-mcp ./my-project --index-dir /var/cache/semtree
```

Indexing a large tree takes a while, so the server answers `initialize` immediately and indexes in the background. A tool call that arrives mid-index waits for correct results rather than the session failing to start.

## Tools

| Tool | What the agent asks it |
|---|---|
| `search_code` | "where is the code that does X?" - returns `file:line` locations, no source |
| `get_context` | "show me that code" - returns the source, prompt-shaped |
| `index_status` | "what is actually indexed here?" |
| `reindex` | "I just edited files, catch up" |

The split between the first two is deliberate: locating code costs a few tokens per result, and the agent only pays for source text once it knows what it wants to read. `search_code` also takes `lang`, `kind` and `path` filters, and a `mode` of `hybrid` (default), `semantic` or `lexical`.

## Configuration

The server reads the same `.semtree.toml` as the CLI, from the project root:

```toml
[embed]
backend = "fastembed"   # fastembed | openai | ollama

[store]
backend = "usearch"     # usearch | qdrant

index_dir = ".semtree"
```

A relative `index_dir` is resolved against the project, not the directory the agent happened to launch the server from.

## As a library

The binary is a thin shell over `SemtreeMcp`, so you can fold semtree's tools into a larger MCP server of your own:

```rust,no_run
use semtree_mcp::{Options, open, spawn_startup_refresh};
use rmcp::{ServiceExt, transport::stdio};

# async fn run() -> anyhow::Result<()> {
let server = open(&Options {
    source_root: "./my-project".into(),
    ..Default::default()
})?;

spawn_startup_refresh(&server, false);
server.serve(stdio()).await?.waiting().await?;
# Ok(())
# }
```

## License

MIT

Part of [rustkit-ai](https://github.com/rustkit-ai) - open source Rust tools for the AI development era.
