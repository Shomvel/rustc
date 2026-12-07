//! Pre-Monomorphization Layout-Shape Polymorphism (`LayoutShapeKey` Erasure).
//!
//! Computes a physical `LayoutShapeKey` directly from `CompactTypePool` during
//! `rustc_monomorphize` before CGU partitioning and codegen. Generic instantiations
//! that differ only in nominal type identity (e.g., `Vec<*const A>::len` vs
//! `Vec<*const B>::len`, or `NonNull<Foo>` vs `NonNull<Bar>`) share identical
//! physical layouts and callees, enabling canonical single-codegen + symbol aliasing.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sync::Lock;
use rustc_hir::def_id::DefId;
use rustc_span::Symbol;
use smallvec::SmallVec;

/// Compact 16-byte physical shape of one generic type argument.
///
/// Erases nominal ADT identities while preserving every property that affects
/// ABI, memory layout, niche optimizations, signedness, and drop glue.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ArgShape {
    pub size: u64,
    pub align_log2: u8,
    pub backend_repr: u8,
    /// Distinguishes signed/unsigned/float/pointer/aggregate semantics where instructions differ.
    pub arith_class: u8,
    pub needs_drop: bool,
    /// Conservative guard: if the arg is a ZST/FnDef/Closure/dyn or carries distinct consts/vtables,
    /// we include a non-zero `nominal_salt` so we NEVER unsafely merge distinct dispatches!
    pub nominal_salt: u32,
}

/// Canonical pre-monomorphization deduplication key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LayoutShapeKey {
    pub def_id: DefId,
    pub arg_shapes: SmallVec<[ArgShape; 4]>,
    /// Hash of all direct callees resolved inside this instance (guarantees identical call graph).
    pub callee_graph_hash: u64,
}

/// Outcome of probing [`ShapeErasureTable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeErasureResult {
    /// First occurrence of this physical shape: must be codegen'd as canonical body.
    Canonical,
    /// Duplicate physical shape: can alias / tail-thunk to `canonical_symbol`.
    AliasOf(Symbol),
}

/// Export directive for a deduplicated generic instantiation (Pillar 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeAliasExport {
    pub alias_symbol: Symbol,
    pub canonical_symbol: Symbol,
    /// Exported / address-taken symbols emit a 5-byte `jmp canonical` thunk to preserve
    /// distinct function-pointer identity; internal non-addr-taken symbols are 0-byte aliases.
    pub needs_thunk: bool,
}

/// Thread-safe crate-level pre-mono shape deduplication registry.
#[derive(Default)]
pub struct ShapeErasureTable {
    inner: Lock<ShapeErasureInner>,
}

#[derive(Default)]
struct ShapeErasureInner {
    key_to_canonical: FxHashMap<LayoutShapeKey, Symbol>,
    alias_map: FxHashMap<Symbol, ShapeAliasExport>,
}

impl ShapeErasureTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an instance's `LayoutShapeKey` and symbol.
    /// Returns [`ShapeErasureResult::AliasOf`] if a physically identical instance already exists.
    pub fn register(
        &self,
        key: LayoutShapeKey,
        symbol: Symbol,
        needs_thunk: bool,
    ) -> ShapeErasureResult {
        let mut guard = self.inner.lock();
        if let Some(&canonical) = guard.key_to_canonical.get(&key) {
            if canonical != symbol {
                guard.alias_map.insert(
                    symbol,
                    ShapeAliasExport { alias_symbol: symbol, canonical_symbol: canonical, needs_thunk },
                );
                return ShapeErasureResult::AliasOf(canonical);
            }
            return ShapeErasureResult::Canonical;
        }
        guard.key_to_canonical.insert(key, symbol);
        ShapeErasureResult::Canonical
    }

    /// Lookup whether `symbol` was deduplicated to a canonical representative.
    pub fn canonical_for(&self, symbol: Symbol) -> Option<Symbol> {
        self.inner.lock().alias_map.get(&symbol).map(|e| e.canonical_symbol)
    }

    pub fn alias_export_for(&self, symbol: Symbol) -> Option<ShapeAliasExport> {
        self.inner.lock().alias_map.get(&symbol).copied()
    }

    pub fn dedup_count(&self) -> usize {
        self.inner.lock().alias_map.len()
    }
}
