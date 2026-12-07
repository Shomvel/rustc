//! 32-bit `TyIdx(u32)` + Structure-of-Arrays (SoA) `CompactTypePool`.
//!
//! Replaces repeated 8-byte `&'tcx TyKind` pointer-chasing and locked `tcx.layout_of`
//! queries with contiguous parallel arrays (`tag`, `flags`, `size_align`, `niche_range`,
//! `payload`) backed by a zero-lock thread-local L1 cache.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sync::Lock;

use crate::tls_cache::{query_tags, tls_get, tls_insert};

/// 4-byte crate-wide compact type index.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct TyIdx(pub u32);

impl TyIdx {
    pub const NONE: Self = Self(u32::MAX);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 != u32::MAX
    }
}

/// 1-byte physical type category tag.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TypeTag {
    Unknown = 0,
    Unit = 1,
    Never = 2,
    Bool = 3,
    Char = 4,
    Int = 5,
    Uint = 6,
    Float = 7,
    Ref = 8,
    MutRef = 9,
    RawPtr = 10,
    MutRawPtr = 11,
    Slice = 12,
    Str = 13,
    Array = 14,
    Tuple = 15,
    AdtStruct = 16,
    AdtEnum = 17,
    AdtUnion = 18,
    FnPtr = 19,
    FnDef = 20,
    Closure = 21,
    Simd = 22,
    Dynamic = 23,
    Other = 24,
}

/// 16-bit precomputed type property bitflags (`O(1)` array lookup + bitwise AND).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TypeFlags(pub u16);

impl TypeFlags {
    pub const EMPTY: Self = Self(0);
    pub const IS_COPY: u16 = 1 << 0;
    pub const IS_SIZED: u16 = 1 << 1;
    pub const IS_NONNULL: u16 = 1 << 2;
    pub const IS_FREEZE: u16 = 1 << 3;
    pub const HAS_DROP: u16 = 1 << 4;
    pub const IS_SCALAR: u16 = 1 << 5;
    pub const IS_SCALAR_PAIR: u16 = 1 << 6;
    pub const IS_ZST: u16 = 1 << 7;
    pub const IS_UNINHABITED: u16 = 1 << 8;
    pub const HAS_REGIONS: u16 = 1 << 9;
    /// Pure value: `Copy`, `Freeze`, no regions, no drop, no interior mutability.
    pub const IS_PURE_VALUE: u16 = 1 << 10;
    pub const IS_PRIMITIVE: u16 = 1 << 11;

    #[inline]
    pub const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    pub const fn with(self, bit: u16) -> Self {
        Self(self.0 | bit)
    }
}

/// 1-byte backend representation discriminant packed into [`PackedSizeAlign`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BackendReprTag {
    Unknown = 0,
    Zst = 1,
    Scalar = 2,
    ScalarPair = 3,
    SimdVector = 4,
    Memory = 5,
}

/// 8-byte pre-packed `(size: u48, log2_align: u8, backend_repr: u8)`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PackedSizeAlign(pub u64);

impl PackedSizeAlign {
    pub const UNKNOWN: Self = Self(0);

    #[inline]
    pub const fn new(size: u64, align: u64, repr: BackendReprTag) -> Self {
        let log2_align = if align == 0 { 0 } else { align.trailing_zeros() as u8 };
        let size_48 = size & 0x0000_FFFF_FFFF_FFFF;
        Self(size_48 | ((log2_align as u64) << 48) | ((repr as u64) << 56))
    }

    #[inline]
    pub const fn size(self) -> u64 {
        self.0 & 0x0000_FFFF_FFFF_FFFF
    }

    #[inline]
    pub const fn log2_align(self) -> u8 {
        ((self.0 >> 48) & 0xFF) as u8
    }

    #[inline]
    pub const fn align(self) -> u64 {
        1u64 << self.log2_align()
    }

    #[inline]
    pub const fn repr(self) -> u8 {
        ((self.0 >> 56) & 0xFF) as u8
    }
}

/// 8-byte pre-packed scalar validity / niche descriptor.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PackedNiche(pub u64);

impl PackedNiche {
    pub const FULL_RANGE: Self = Self(0);

    #[inline]
    pub const fn from_u32_range(lo: u32, hi: u32) -> Self {
        Self((lo as u64) | ((hi as u64) << 32))
    }

    #[inline]
    pub const fn lo(self) -> u32 {
        (self.0 & 0xFFFF_FFFF) as u32
    }

    #[inline]
    pub const fn hi(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

/// Flat Structure-of-Arrays (SoA) type table.
///
/// Hot loops touch only the exact column they need (`flags`, `size_align`, or `tag`),
/// tripling effective L1D cache density compared to chasing `&'tcx TyKind` trees.
#[derive(Default)]
pub struct CompactTypePool {
    pub tag: Vec<u8>,
    pub flags: Vec<u16>,
    pub size_align: Vec<u64>,
    pub niche_range: Vec<u64>,
    pub payload: Vec<u32>,
    ptr_to_idx: FxHashMap<usize, TyIdx>,
}

impl CompactTypePool {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            tag: Vec::with_capacity(cap),
            flags: Vec::with_capacity(cap),
            size_align: Vec::with_capacity(cap),
            niche_range: Vec::with_capacity(cap),
            payload: Vec::with_capacity(cap),
            ptr_to_idx: FxHashMap::with_capacity_and_hasher(cap, Default::default()),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.tag.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.tag.is_empty()
    }

    #[inline]
    pub fn lookup_ptr(&self, ty_ptr: usize) -> Option<TyIdx> {
        self.ptr_to_idx.get(&ty_ptr).copied()
    }

    pub fn intern(
        &mut self,
        ty_ptr: usize,
        tag: TypeTag,
        flags: TypeFlags,
        size_align: PackedSizeAlign,
        niche: PackedNiche,
        payload: u32,
    ) -> TyIdx {
        if let Some(&existing) = self.ptr_to_idx.get(&ty_ptr) {
            return existing;
        }
        let idx = TyIdx(self.tag.len() as u32);
        self.tag.push(tag as u8);
        self.flags.push(flags.0);
        self.size_align.push(size_align.0);
        self.niche_range.push(niche.0);
        self.payload.push(payload);
        self.ptr_to_idx.insert(ty_ptr, idx);
        idx
    }

    #[inline]
    pub fn get_flags(&self, idx: TyIdx) -> TypeFlags {
        TypeFlags(self.flags[idx.index()])
    }

    #[inline]
    pub fn get_size_align(&self, idx: TyIdx) -> PackedSizeAlign {
        PackedSizeAlign(self.size_align[idx.index()])
    }

    #[inline]
    pub fn get_tag(&self, idx: TyIdx) -> u8 {
        self.tag[idx.index()]
    }
}

/// Compact summary returned from the thread-local L1 cache on hit (packed into 1 `u64`).
#[derive(Clone, Copy, Debug)]
pub struct CachedTySummary {
    pub idx: TyIdx,
    pub flags: TypeFlags,
    pub tag: u8,
}

impl CachedTySummary {
    #[inline]
    const fn pack(self) -> u64 {
        (self.idx.0 as u64) | ((self.flags.0 as u64) << 32) | ((self.tag as u64) << 48)
    }

    #[inline]
    const fn unpack(v: u64) -> Self {
        Self {
            idx: TyIdx((v & 0xFFFF_FFFF) as u32),
            flags: TypeFlags(((v >> 32) & 0xFFFF) as u16),
            tag: ((v >> 48) & 0xFF) as u8,
        }
    }
}

/// Thread-safe crate-level `CompactTypePool` fronted by a zero-lock TLS L1 cache.
pub struct ShardedCompactTypePool {
    session_gen: u64,
    inner: Lock<CompactTypePool>,
}

impl ShardedCompactTypePool {
    pub fn new(session_gen: u64) -> Self {
        Self { session_gen, inner: Lock::new(CompactTypePool::with_capacity(256)) }
    }

    /// Zero-lock, zero-atomic TLS L1 lookup by `Ty<'tcx>` interned pointer address.
    #[inline]
    pub fn fast_lookup(&self, ty_ptr: usize) -> Option<CachedTySummary> {
        tls_get(self.session_gen, query_tags::COMPACT_TY_LOOKUP, ty_ptr as u64)
            .map(CachedTySummary::unpack)
    }

    /// Intern a type into the SoA pool and populate the calling thread's L1 cache.
    pub fn get_or_intern(
        &self,
        ty_ptr: usize,
        compute: impl FnOnce() -> (TypeTag, TypeFlags, PackedSizeAlign, PackedNiche, u32),
    ) -> (CachedTySummary, bool) {
        if let Some(hit) = self.fast_lookup(ty_ptr) {
            return (hit, true);
        }
        let pool = self.inner.lock();
        if let Some(idx) = pool.lookup_ptr(ty_ptr) {
            let summary = CachedTySummary {
                idx,
                flags: pool.get_flags(idx),
                tag: pool.get_tag(idx),
            };
            drop(pool);
            tls_insert(self.session_gen, query_tags::COMPACT_TY_LOOKUP, ty_ptr as u64, summary.pack());
            return (summary, false);
        }
        drop(pool);
        let (tag, flags, size_align, niche, payload) = compute();
        let mut pool = self.inner.lock();
        let idx = pool.intern(ty_ptr, tag, flags, size_align, niche, payload);
        let summary = CachedTySummary { idx, flags, tag: tag as u8 };
        drop(pool);
        tls_insert(self.session_gen, query_tags::COMPACT_TY_LOOKUP, ty_ptr as u64, summary.pack());
        (summary, false)
    }

    /// Access the underlying SoA pool under lock (e.g., for backend snapshot export).
    pub fn with_pool<R>(&self, f: impl FnOnce(&CompactTypePool) -> R) -> R {
        let guard = self.inner.lock();
        f(&guard)
    }
}
