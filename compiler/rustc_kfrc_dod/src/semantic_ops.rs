//! Pillar 5: High-Level Rust Semantic Primitives & `ProvenInBounds` Direct Handoff.
//!
//! Preserves frontend-proven slice bounds (`for i in 0..s.len()`, `if idx < s.len() { s[idx] }`)
//! and structured iterator/slice loop semantics (`CountedSliceLoop`, `ChunksExact`, `Windows`,
//! `slice::copy_from_slice`) directly in compact DOD side-tables so `kfrc-cfg` avoids emitting
//! redundant `BoundsCheck` cold blocks and unlocks 80%+ Guardless SIMD vectorization.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sharded::Sharded;
use rustc_hir::def_id::LocalDefId;

/// High-level structured Rust loop / slice operation recognized by the frontend.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SemanticOpKind {
    CountedSliceLoop = 1,
    ChunksExactLoop = 2,
    WindowsLoop = 3,
    SliceIterLoop = 4,
    SliceCopyFromSlice = 5,
    SliceEqCmp = 6,
}

/// Record of one recognized high-level semantic op / counted loop inside a MIR body.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SemanticOpRecord {
    pub kind: SemanticOpKind,
    pub bb_idx: u32,
    pub base_local: u32,
    pub len_local: u32,
    pub step_bytes: u16,
}

/// Frontend-proven in-bounds slice indexing witness (`index_local < len(slice_local)`).
///
/// Consumed by `kfrc-cfg` to elide `BoundsCheck` & `panic_bounds_check` cold blocks without
/// having to reconstruct range proofs via SCEV/BCE.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ProvenInBoundsHint {
    pub bb_idx: u32,
    pub index_local: u32,
    pub len_local: u32,
}

/// Per-function high-level semantic hints emitted by the frontend.
#[derive(Clone, Debug, Default)]
pub struct FunctionSemanticHints {
    pub proven_in_bounds: Vec<ProvenInBoundsHint>,
    pub semantic_ops: Vec<SemanticOpRecord>,
}

/// Sharded crate-level store mapping `LocalDefId -> FunctionSemanticHints`.
pub struct SemanticOpsStore {
    map: Sharded<FxHashMap<LocalDefId, FunctionSemanticHints>>,
}

impl SemanticOpsStore {
    pub fn new() -> Self {
        Self { map: Sharded::default() }
    }

    pub fn insert(&self, def_id: LocalDefId, hints: FunctionSemanticHints) {
        if hints.proven_in_bounds.is_empty() && hints.semantic_ops.is_empty() {
            return;
        }
        self.map.lock_shard_by_value(&def_id).insert(def_id, hints);
    }

    #[inline]
    pub fn get(&self, def_id: LocalDefId) -> Option<FunctionSemanticHints> {
        self.map.lock_shard_by_value(&def_id).get(&def_id).cloned()
    }
}

impl Default for SemanticOpsStore {
    fn default() -> Self {
        Self::new()
    }
}
