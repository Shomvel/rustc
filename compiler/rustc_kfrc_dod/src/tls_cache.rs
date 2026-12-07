//! Lock-free, atomic-free 1024-slot direct-mapped Thread-Local L1 Query Cache.
//!
//! Eliminates `ShardedHashMap` mutex lock/unlock & cache-line ping-pong on hot read-only
//! queries (`def_kind`, `type_of`, `layout_of`, `adt_def`, `is_copy`) under `-Z threads=N`.
//!
//! Every entry is tagged with a monotonically increasing `session_gen: u64` so stale entries
//! from prior compilations in persistent `kfrc-rustc-server` mode are rejected in O(1) with
//! zero cross-thread synchronization.

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering};

static SESSION_GEN: AtomicU64 = AtomicU64::new(1);

/// Bump the global compilation session generation (called once per `GlobalCtxt::new`).
#[inline]
pub fn bump_session_generation() -> u64 {
    SESSION_GEN.fetch_add(1, Ordering::Relaxed) + 1
}

/// Read the current session generation.
#[inline]
pub fn current_session_generation() -> u64 {
    SESSION_GEN.load(Ordering::Relaxed)
}

const L1_SLOTS: usize = 1024;
const L1_MASK: usize = L1_SLOTS - 1;

#[derive(Clone, Copy)]
#[repr(C)]
struct CacheEntry {
    /// High 32 bits: `session_gen as u32`, low 32 bits: tag/kind discriminant.
    gen_and_tag: u64,
    /// Query key (e.g., packed `(CrateNum << 32) | DefIndex` or `Ty` pointer address).
    key: u64,
    /// Cached value payload (e.g., packed `DefKind`, `TyIdx`, `PackedSizeAlign`, etc.).
    val: u64,
}

impl CacheEntry {
    const EMPTY: Self = Self { gen_and_tag: 0, key: 0, val: 0 };
}

/// Direct-mapped 1024-entry thread-local cache (24 KiB, fits squarely in L1D cache).
pub struct TlsQueryCache {
    slots: Box<[CacheEntry; L1_SLOTS]>,
}

impl TlsQueryCache {
    fn new() -> Self {
        Self { slots: Box::new([CacheEntry::EMPTY; L1_SLOTS]) }
    }

    #[inline]
    fn slot_index(tag: u32, key: u64) -> usize {
        // Fast FxHash-style multiplicative mixing (1 cycle on ARM64 / x86-64).
        let mixed = key.wrapping_mul(0x517cc1b727220a95) ^ ((tag as u64).wrapping_mul(0x9e3779b9));
        ((mixed >> 22) as usize) & L1_MASK
    }

    #[inline]
    fn pack_gen_tag(session_gen: u64, tag: u32) -> u64 {
        ((session_gen & 0xFFFF_FFFF) << 32) | (tag as u64)
    }

    #[inline]
    pub fn get(&self, session_gen: u64, tag: u32, key: u64) -> Option<u64> {
        let idx = Self::slot_index(tag, key);
        // SAFETY: `idx` is masked to `0..L1_SLOTS`.
        let entry = unsafe { *self.slots.get_unchecked(idx) };
        if entry.key == key && entry.gen_and_tag == Self::pack_gen_tag(session_gen, tag) {
            Some(entry.val)
        } else {
            None
        }
    }

    #[inline]
    pub fn insert(&mut self, session_gen: u64, tag: u32, key: u64, val: u64) {
        let idx = Self::slot_index(tag, key);
        // SAFETY: `idx` is masked to `0..L1_SLOTS`.
        unsafe {
            *self.slots.get_unchecked_mut(idx) = CacheEntry {
                gen_and_tag: Self::pack_gen_tag(session_gen, tag),
                key,
                val,
            };
        }
    }
}

thread_local! {
    static TLS_L1_CACHE: UnsafeCell<TlsQueryCache> = UnsafeCell::new(TlsQueryCache::new());
}

/// Well-known query tag constants for [`TlsQueryCache`].
pub mod query_tags {
    pub const COMPACT_TY_LOOKUP: u32 = 1;
    pub const DEF_KIND: u32 = 2;
    pub const LAYOUT_PACKED: u32 = 3;
    pub const IS_COPY_PRIMITIVE: u32 = 4;
    pub const COHERENCE_SELF_KEY: u32 = 5;
}

/// Lookup an entry in the calling worker thread's L1 cache with zero locks and zero atomics.
#[inline]
pub fn tls_get(session_gen: u64, tag: u32, key: u64) -> Option<u64> {
    TLS_L1_CACHE.with(|cell| {
        // SAFETY: thread-local, non-reentrant leaf operation.
        unsafe { (*cell.get()).get(session_gen, tag, key) }
    })
}

/// Insert an entry into the calling worker thread's L1 cache with zero locks and zero atomics.
#[inline]
pub fn tls_insert(session_gen: u64, tag: u32, key: u64, val: u64) {
    TLS_L1_CACHE.with(|cell| {
        // SAFETY: thread-local, non-reentrant leaf operation.
        unsafe { (*cell.get()).insert(session_gen, tag, key, val) }
    })
}
