//! Zero-loss `Borrowck <-> kfrc-cfg` golden semantic side-columns.
//!
//! All encodings (`AliasDomainTag`, `FuncFlags`, `ValueFactCompact`) are intentionally
//! byte-for-byte / bit-for-bit compatible with `kfrc-cfg`'s `alias.rs` and `ir.rs` so
//! `rustc_codegen_kfrc` can consume them with zero translation cost.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sharded::Sharded;
use rustc_hir::def_id::LocalDefId;

/// Compact 1-byte static Rust alias domain tag (byte-identical to `kfrc_cfg::alias::AliasDomain`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AliasDomainTag(pub u8);

impl AliasDomainTag {
    pub const NONE: Self = Self(0);
    pub const LOCAL_BASE: u8 = 1;
    pub const MAX_TRACKED_LOCALS: u32 = 63;
    pub const LOCAL_OVERFLOW: Self = Self(64);
    pub const UNIQUE_BASE: u8 = 65;
    pub const MAX_TRACKED_UNIQUES: u32 = 63;
    pub const FROZEN_BASE: u8 = 128;
    pub const MAX_TRACKED_FROZENS: u32 = 64;
    pub const READONLY_CONST: Self = Self(192);
    pub const SHARED_UNKNOWN: Self = Self(255);

    #[inline]
    pub const fn local(slot: u32) -> Self {
        if slot < Self::MAX_TRACKED_LOCALS {
            Self(Self::LOCAL_BASE + slot as u8)
        } else {
            Self::LOCAL_OVERFLOW
        }
    }

    #[inline]
    pub const fn unique(id: u32) -> Self {
        if id < Self::MAX_TRACKED_UNIQUES {
            Self(Self::UNIQUE_BASE + id as u8)
        } else {
            Self::SHARED_UNKNOWN
        }
    }

    #[inline]
    pub const fn frozen(id: u32) -> Self {
        if id < Self::MAX_TRACKED_FROZENS {
            Self(Self::FROZEN_BASE + id as u8)
        } else {
            Self::READONLY_CONST
        }
    }
}

/// 16-bit function feature flags (low 12 bits bit-identical to `kfrc_cfg::ir::FuncFlags`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FuncFlags(pub u16);

impl FuncFlags {
    pub const EMPTY: Self = Self(0);
    pub const HAS_LOOPS: u16 = 1 << 0;
    pub const HAS_SLOTS: u16 = 1 << 1;
    pub const HAS_MEMOPS: u16 = 1 << 2;
    pub const HAS_COPY_BYTES: u16 = 1 << 3;
    pub const HAS_CALLS: u16 = 1 << 4;
    pub const HAS_I128: u16 = 1 << 5;
    pub const HAS_FLOAT: u16 = 1 << 6;
    pub const HAS_SIMD: u16 = 1 << 7;
    pub const HAS_HEAP_OPS: u16 = 1 << 8;
    pub const HAS_BOUNDS_CHECK: u16 = 1 << 9;
    pub const HAS_AGGREGATES: u16 = 1 << 10;
    pub const HAS_SWITCH: u16 = 1 << 11;
    // Extended frontend-only golden facts (bits 12..15):
    pub const PURE_VALUE_FAST_PATH: u16 = 1 << 12;
    pub const ZERO_BORROWS: u16 = 1 << 13;
    pub const HAS_UNSAFE: u16 = 1 << 14;
    pub const HAS_RAW_PTRS: u16 = 1 << 15;

    #[inline]
    pub const fn has(self, bit: u16) -> bool {
        (self.0 & bit) != 0
    }

    #[inline]
    pub fn set(&mut self, bit: u16) {
        self.0 |= bit;
    }
}

/// 8-byte packed value fact for a MIR local/instruction (feeds `kfrc-cfg`'s `lattice.rs`).
///
/// Layout:
/// - bit 0: `NON_NULL`
/// - bit 1: `NON_ZERO`
/// - bit 2: `IS_FROZEN_REF` (`&T` where `T: Freeze`)
/// - bit 3: `IS_UNIQUE_REF` (`&mut T` or fresh `Box<T>`)
/// - bits 8..16: `known_align_log2` (0 = unknown)
/// - bits 16..32: `deref_bytes_clamped` (saturated to u16)
/// - bits 32..64: `inhabited_variant_mask` (0 = unknown/all)
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ValueFactCompact(pub u64);

impl ValueFactCompact {
    pub const UNKNOWN: Self = Self(0);
    pub const NON_NULL: u64 = 1 << 0;
    pub const NON_ZERO: u64 = 1 << 1;
    pub const IS_FROZEN_REF: u64 = 1 << 2;
    pub const IS_UNIQUE_REF: u64 = 1 << 3;

    #[inline]
    pub const fn with_flag(self, flag: u64) -> Self {
        Self(self.0 | flag)
    }

    #[inline]
    pub const fn with_align_log2(self, log2: u8) -> Self {
        Self((self.0 & !(0xFF << 8)) | ((log2 as u64) << 8))
    }

    #[inline]
    pub const fn with_deref_bytes(self, bytes: u16) -> Self {
        Self((self.0 & !(0xFFFF << 16)) | ((bytes as u64) << 16))
    }

    #[inline]
    pub const fn with_inhabited_variants(self, mask: u32) -> Self {
        Self((self.0 & 0xFFFF_FFFF) | ((mask as u64) << 32))
    }

    #[inline]
    pub const fn is_non_null(self) -> bool {
        (self.0 & Self::NON_NULL) != 0
    }
}

/// Golden DOD semantic facts emitted directly by `rustc_borrowck` for zero-copy backend consumption.
#[derive(Clone, Debug, Default)]
pub struct BorrowckSemanticFacts {
    /// Per-local `AliasDomainTag` (`local_idx` -> 1B alias provenance proven by borrowck).
    pub local_alias_facts: Vec<AliasDomainTag>,
    /// Per-local packed `ValueFactCompact` (`NonNull`, `NonZero`, align, deref bytes, enum variants).
    pub local_value_facts: Vec<ValueFactCompact>,
    /// Per-basic-block bitmask of locals `< 64` that are dead / moved-killed by block exit.
    pub dead_after_bb: Vec<u64>,
    /// Per-statement Move-Kill bitmask of locals `< 64` moved/killed during execution (Perceus reuse).
    pub dead_after_stmt: Vec<u64>,
    /// Bitmask of entry arguments (`bit i == 1`) consumed by owned move (cross-fn Perceus).
    pub owned_move_params: u64,
    /// Bitmask of locals `< 64` whose address was taken via raw pointer or escaped borrow.
    pub escaped_locals_mask: u64,
    /// Guaranteed dereferenceable byte count per entry argument (`0` if unknown).
    pub deref_arg_bytes: Vec<u32>,
    /// One-pass function feature bitflags (`FastScalar` vs `HotLoop` instant dispatch).
    pub func_flags: FuncFlags,
    /// True if this function cleared the Layer-0 zero-borrow pure-value fast path.
    pub used_fast_path: bool,
}

/// Lock-sharded crate-level store mapping `LocalDefId -> BorrowckSemanticFacts`.
pub struct BorrowckFactsStore {
    map: Sharded<FxHashMap<LocalDefId, BorrowckSemanticFacts>>,
}

impl BorrowckFactsStore {
    pub fn new() -> Self {
        Self { map: Sharded::default() }
    }

    #[inline]
    pub fn insert(&self, def_id: LocalDefId, facts: BorrowckSemanticFacts) {
        let mut shard = self.map.lock_shard_by_value(&def_id);
        shard.insert(def_id, facts);
    }

    #[inline]
    pub fn get(&self, def_id: LocalDefId) -> Option<BorrowckSemanticFacts> {
        let shard = self.map.lock_shard_by_value(&def_id);
        shard.get(&def_id).cloned()
    }

    pub fn len(&self) -> usize {
        self.map.lock_shards().map(|s| s.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for BorrowckFactsStore {
    fn default() -> Self {
        Self::new()
    }
}
