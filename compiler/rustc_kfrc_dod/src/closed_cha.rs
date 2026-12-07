//! Pillar 7: Whole-Crate / Whole-Program Closed-World Class Hierarchy Analysis (CHA).
//!
//! Right after `coherence_checking`, the frontend knows the exact closed implementation set
//! of every crate-private trait (and in closed-world `--crate-type bin` builds, every trait
//! without dynamic loading). Publishing `ClosedChaTable` enables `kfrc-cfg` to:
//! - **SingleImpl (`len == 1`)**: statically devirtualize `dyn Trait` `CallIndirect` -> `CallDirect`
//!   and feed directly into `NetBenefitInliner`;
//! - **SmallImplSet (`len == 2..=3`)**: emit speculative inline vtable guards in hot loops.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sync::RwLock;
use rustc_hir::def_id::DefId;
use smallvec::SmallVec;

/// One concrete `impl Trait for SelfTy` target known to coherence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ChaImplTarget {
    pub impl_def_id: DefId,
    /// Structural hash of the concrete `Self` type (0 if generic/blanket).
    pub self_ty_hash: u64,
    pub is_generic_or_blanket: bool,
}

/// Devirtualization resolution for a single trait in the closed world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClosedTraitResolution {
    /// Zero concrete implementations exist (calls on `dyn Trait` are unreachable).
    Uninhabited,
    /// Exactly 1 non-generic implementation exists: 100% static devirtualization!
    SingleImpl(ChaImplTarget),
    /// 2–3 concrete implementations exist: eligible for speculative vtable-pointer inline guard.
    SmallImplSet(SmallVec<[ChaImplTarget; 3]>),
    /// Open trait (public in rlib, or >3 impls, or generic blanket impls).
    Open,
}

/// Crate-level Closed-World CHA table populated immediately after coherence.
#[derive(Default)]
pub struct ClosedChaTable {
    traits: RwLock<FxHashMap<DefId, ClosedTraitResolution>>,
}

impl ClosedChaTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&self, trait_def_id: DefId, resolution: ClosedTraitResolution) {
        self.traits.write().insert(trait_def_id, resolution);
    }

    #[inline]
    pub fn get(&self, trait_def_id: DefId) -> Option<ClosedTraitResolution> {
        self.traits.read().get(&trait_def_id).cloned()
    }

    pub fn len(&self) -> usize {
        self.traits.read().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
