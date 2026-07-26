use std::collections::HashMap;
use std::path::Path;

use semtree_core::Chunk;

use crate::RagError;

/// Persists chunk metadata alongside the vector index.
#[derive(Default)]
pub struct ChunkRegistry {
    chunks: HashMap<String, Chunk>,
}

impl ChunkRegistry {
    pub fn insert(&mut self, chunk: Chunk) {
        self.chunks.insert(chunk.id.clone(), chunk);
    }

    pub fn get(&self, id: &str) -> Option<&Chunk> {
        self.chunks.get(id)
    }

    pub fn remove(&mut self, id: &str) -> Option<Chunk> {
        self.chunks.remove(id)
    }

    pub fn iter(&self) -> impl Iterator<Item = &Chunk> {
        self.chunks.values()
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn save(&self, path: &Path) -> Result<(), RagError> {
        let data = serde_json::to_string(&self.chunks)
            .map_err(|e| RagError::Io(std::io::Error::other(e)))?;
        std::fs::write(path.join("chunks.json"), data)?;
        Ok(())
    }

    pub fn load(&mut self, path: &Path) -> Result<(), RagError> {
        let raw = std::fs::read_to_string(path.join("chunks.json"))?;
        self.chunks =
            serde_json::from_str(&raw).map_err(|e| RagError::Io(std::io::Error::other(e)))?;
        Ok(())
    }

    /// Read the chunk metadata of the index at `index_dir` on its own.
    ///
    /// Nothing here needs an embedder or a vector store, so anything that only
    /// asks *what was indexed* - stats, complexity analysis - can answer
    /// instantly instead of booting an embedding model first.
    pub fn open(index_dir: &Path) -> Result<Self, RagError> {
        if !index_dir.join("chunks.json").exists() {
            return Err(RagError::NoIndex(index_dir.to_path_buf()));
        }
        let mut registry = Self::default();
        registry.load(index_dir)?;
        Ok(registry)
    }
}
