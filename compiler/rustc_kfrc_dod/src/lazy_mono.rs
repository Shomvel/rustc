//! Pillar 1: Backend-Driven Demand / Lazy Monomorphization (`GenericCalleeId`).
//!
//! Instead of eagerly monomorphizing every syntactically reachable generic subtree
//! (including dead branches, folded configuration paths, and cold panic/formatting trees),
//! the frontend partitions mono items into exported roots vs lightweight deferred
//! `GenericCalleeId` handles. `kfrc-cfg`'s Kahn CGSCC partial-evaluator prunes dead
//! branches first and pulls only surviving `GenericCalleeId`s on demand.

use std::sync::atomic::{AtomicBool, Ordering};

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sync::Lock;
use rustc_hir::def_id::DefId;
use rustc_span::Symbol;

/// Compact 4-byte handle representing a deferred generic instantiation.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct GenericCalleeId(pub u32);

/// Descriptor for one deferred generic instantiation.
#[derive(Debug)]
pub struct LazyMonoEntry {
    pub id: GenericCalleeId,
    pub def_id: DefId,
    pub symbol: Symbol,
    /// True if all callers of this generic are cold/panic/unwind/fmt slow paths.
    pub is_cold_only: bool,
    /// Flipped to `true` by the backend when the call survives constant/partial-eval folding.
    pub demanded_live: AtomicBool,
}

/// Crate-level demand-driven monomorphization graph shared between frontend & `kfrc-cfg`.
#[derive(Default)]
pub struct LazyMonoGraph {
    inner: Lock<LazyMonoInner>,
}

#[derive(Default)]
struct LazyMonoInner {
    roots: Vec<Symbol>,
    entries: Vec<LazyMonoEntry>,
    sym_to_id: FxHashMap<Symbol, GenericCalleeId>,
}

impl LazyMonoGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_root(&self, symbol: Symbol) {
        self.inner.lock().roots.push(symbol);
    }

    pub fn register_deferred(
        &self,
        def_id: DefId,
        symbol: Symbol,
        is_cold_only: bool,
    ) -> GenericCalleeId {
        let mut guard = self.inner.lock();
        if let Some(&existing) = guard.sym_to_id.get(&symbol) {
            if !is_cold_only {
                guard.entries[existing.0 as usize].is_cold_only = false;
            }
            return existing;
        }
        let id = GenericCalleeId(guard.entries.len() as u32);
        guard.entries.push(LazyMonoEntry {
            id,
            def_id,
            symbol,
            is_cold_only,
            demanded_live: AtomicBool::new(false),
        });
        guard.sym_to_id.insert(symbol, id);
        id
    }

    /// Backend callback: demand monomorphization of a surviving generic callee.
    pub fn demand_live(&self, id: GenericCalleeId) -> bool {
        let guard = self.inner.lock();
        if let Some(entry) = guard.entries.get(id.0 as usize) {
            return !entry.demanded_live.swap(true, Ordering::AcqRel);
        }
        false
    }

    pub fn lookup_by_symbol(&self, symbol: Symbol) -> Option<GenericCalleeId> {
        self.inner.lock().sym_to_id.get(&symbol).copied()
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let guard = self.inner.lock();
        let roots = guard.roots.len();
        let deferred = guard.entries.len();
        let cold_only = guard.entries.iter().filter(|e| e.is_cold_only).count();
        (roots, deferred, cold_only)
    }
}
