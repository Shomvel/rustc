//! Process-global read-only `PersistentMetadataCache` & `InMemoryRmetaRegistry`.
//!
//! Powers Topics A & G in `kfrc-rustc-server`:
//! - Upstream `.rlib`/`.rmeta` metadata blobs (`libcore`, `liballoc`, `libstd`, hot deps)
//!   are extracted & validated ONCE per server lifetime and mounted zero-copy into every
//!   subsequent `CStore` compilation session.
//! - Newly compiled crates publish their encoded `.rmeta` bytes into `InMemoryRmetaRegistry`
//!   immediately upon `encode_metadata` completion so downstream crates load them directly
//!   from RAM without re-opening `.rlib` archives on disk.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::UNIX_EPOCH;

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sync::RwLock;

/// Cache key uniquely identifying an immutable on-disk crate metadata artifact.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MetadataCacheKey {
    pub path: PathBuf,
    pub file_len: u64,
    pub mtime_nanos: u128,
    pub target_triple: String,
    pub cfg_version: &'static str,
}

impl MetadataCacheKey {
    pub fn from_path(path: &Path, target_triple: &str, cfg_version: &'static str) -> Option<Self> {
        let meta = std::fs::metadata(path).ok()?;
        let mtime_nanos = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        Some(Self {
            path: path.to_path_buf(),
            file_len: meta.len(),
            mtime_nanos,
            target_triple: target_triple.to_owned(),
            cfg_version,
        })
    }
}

/// Process-global read-only cache of extracted & validated `.rmeta` blobs.
pub struct PersistentMetadataCache {
    entries: RwLock<FxHashMap<MetadataCacheKey, Arc<[u8]>>>,
}

impl PersistentMetadataCache {
    pub fn new() -> Self {
        Self { entries: RwLock::new(FxHashMap::default()) }
    }

    #[inline]
    pub fn get(&self, key: &MetadataCacheKey) -> Option<Arc<[u8]>> {
        self.entries.read().get(key).cloned()
    }

    pub fn insert(&self, key: MetadataCacheKey, bytes: Arc<[u8]>) {
        self.entries.write().insert(key, bytes);
    }

    pub fn len(&self) -> usize {
        self.entries.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&self) {
        self.entries.write().clear();
    }
}

impl Default for PersistentMetadataCache {
    fn default() -> Self {
        Self::new()
    }
}

/// In-memory `.rmeta` pipe for pipelined workspace builds inside `kfrc-rustc-server`.
///
/// Keyed by canonical output path (e.g., `target/release/deps/libfoo-xxxx.rmeta` or `.rlib`),
/// enabling downstream crates to mount upstream metadata directly from RAM with zero disk read.
pub struct InMemoryRmetaRegistry {
    entries: RwLock<FxHashMap<PathBuf, Arc<[u8]>>>,
}

impl InMemoryRmetaRegistry {
    pub fn new() -> Self {
        Self { entries: RwLock::new(FxHashMap::default()) }
    }

    pub fn publish(&self, path: PathBuf, bytes: Arc<[u8]>) {
        self.entries.write().insert(path, bytes);
    }

    #[inline]
    pub fn lookup(&self, path: &Path) -> Option<Arc<[u8]>> {
        self.entries.read().get(path).cloned()
    }

    pub fn invalidate(&self, path: &Path) {
        self.entries.write().remove(path);
    }

    pub fn len(&self) -> usize {
        self.entries.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for InMemoryRmetaRegistry {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_META_CACHE: OnceLock<PersistentMetadataCache> = OnceLock::new();
static GLOBAL_INMEM_RMETA: OnceLock<InMemoryRmetaRegistry> = OnceLock::new();

#[inline]
pub fn global_metadata_cache() -> &'static PersistentMetadataCache {
    GLOBAL_META_CACHE.get_or_init(PersistentMetadataCache::new)
}

#[inline]
pub fn global_inmem_rmeta() -> &'static InMemoryRmetaRegistry {
    GLOBAL_INMEM_RMETA.get_or_init(InMemoryRmetaRegistry::new)
}
