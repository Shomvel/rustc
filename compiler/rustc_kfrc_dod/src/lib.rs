//! Data-Oriented Design (DOD) & Frontend–Backend Co-Design core crate (`Shomvel/rustc`).
//!
//! Isolates all Part II (DOD Fork) & Part III (Co-Design Pillars 1, 2, 3, 4, 5, 6, 7, 13)
//! subsystems into one clean workspace crate to minimize upstream `rustc` rebase conflicts:
//! - [`compact_ty`]: 32-bit `TyIdx(u32)` + SoA `CompactTypePool` with zero-lock TLS L1 cache.
//! - [`soa_mir`]: Heat/cold split 16-byte `FlatInstRec` + `ColdSpanTable` aligned with `kfrc-cfg`.
//! - [`internal_abi`]: **Pillar 2** — Rust-internal `WideMultiRegReturn` / `ColdPreserveMost` ABI & IPRA.
//! - [`borrowck_facts`]: **Pillar 3** — Zero-loss `Borrowck <-> kfrc-cfg` golden semantic arrays.
//! - [`shape_erasure`]: **Pillar 4** — Pre-monomorphization `LayoutShapeKey` erasure & alias exports.
//! - [`lazy_mono`]: **Pillar 1** — Backend-driven demand / lazy monomorphization graph.
//! - [`closed_cha`]: **Pillar 7** — Whole-crate / closed-world CHA trait devirtualization table.
//! - [`semantic_ops`]: **Pillar 5** — `ProvenInBounds` & high-level counted slice/iterator loop hints.
//! - [`workspace_graph`]: **Pillar 13** — Unified workspace memory graph & signature pipelining.
//! - [`persistent_cstore`]: Process-global read-only `.rmeta` blob cache & in-memory `.rmeta` pipe.
//! - [`small_bitset`] & [`tls_cache`]: Allocation-free `u64` bitsets & lock-free TLS L1 query cache.

pub mod borrowck_facts;
pub mod closed_cha;
pub mod compact_ty;
pub mod internal_abi;
pub mod lazy_mono;
pub mod persistent_cstore;
pub mod semantic_ops;
pub mod shape_erasure;
pub mod small_bitset;
pub mod soa_mir;
pub mod tls_cache;
pub mod workspace_graph;

use std::sync::atomic::{AtomicU64, Ordering};

pub use borrowck_facts::{
    AliasDomainTag, BorrowckFactsStore, BorrowckSemanticFacts, FuncFlags, ValueFactCompact,
};
pub use closed_cha::{ChaImplTarget, ClosedChaTable, ClosedTraitResolution};
pub use compact_ty::{
    BackendReprTag, CompactTypePool, PackedNiche, PackedSizeAlign, ShardedCompactTypePool, TyIdx,
    TypeFlags, TypeTag,
};
pub use internal_abi::{InternalAbiPlan, InternalAbiTable, InternalCallingConv, IpraClobberMask};
pub use lazy_mono::{GenericCalleeId, LazyMonoEntry, LazyMonoGraph};
pub use persistent_cstore::{
    InMemoryRmetaRegistry, MetadataCacheKey, PersistentMetadataCache, global_inmem_rmeta,
    global_metadata_cache,
};
pub use semantic_ops::{
    FunctionSemanticHints, ProvenInBoundsHint, SemanticOpKind, SemanticOpRecord, SemanticOpsStore,
};
pub use shape_erasure::{
    ArgShape, LayoutShapeKey, ShapeAliasExport, ShapeErasureResult, ShapeErasureTable,
};
pub use small_bitset::SmallBitSet;
pub use smallvec::SmallVec;
pub use soa_mir::{ColdSpanTable, FlatInstRec, FlatMirBody, FlatMirStore};
pub use tls_cache::{TlsQueryCache, bump_session_generation, current_session_generation};
pub use workspace_graph::{
    CrateExportSnapshot, CrossCrateFnSummary, WorkspaceMemoryGraph, global_workspace_graph,
};

/// Atomic counters for proving DOD + Co-Design Pillar hit rates (`-Z kfrc-dod-stats`).
#[derive(Debug, Default)]
pub struct DodTelemetry {
    // Part II DOD & Pipeline counters
    pub compact_ty_entries: AtomicU64,
    pub compact_ty_tls_hits: AtomicU64,
    pub borrowck_fast_path_hits: AtomicU64,
    pub borrowck_zero_borrows_skips: AtomicU64,
    pub borrowck_fallback_count: AtomicU64,
    pub borrowck_facts_emitted: AtomicU64,
    pub literal_table_fast_hits: AtomicU64,
    pub literal_table_elems_fast: AtomicU64,
    pub shape_erasure_checked: AtomicU64,
    pub shape_erasure_deduped: AtomicU64,
    pub lint_early_short_circuited: AtomicU64,
    pub lint_late_short_circuited: AtomicU64,
    pub var_debug_info_skipped: AtomicU64,
    pub lean_rmeta_mir_skipped: AtomicU64,
    pub parallel_meta_codegen_used: AtomicU64,
    pub flat_mono_cgu_used: AtomicU64,
    pub cstore_blob_cache_hits: AtomicU64,
    pub cstore_blob_cache_misses: AtomicU64,
    pub cstore_inmem_rmeta_hits: AtomicU64,
    pub tls_query_hits: AtomicU64,
    pub tls_query_misses: AtomicU64,
    // Part III Co-Design Pillar counters (Pillars 6, 2, 3, 4, 1, 7, 13, 5)
    pub p6_unwind_cleanups_elided: AtomicU64,
    pub p2_abi_wide_returns: AtomicU64,
    pub p2_abi_cold_preserve_most: AtomicU64,
    pub p2_abi_sret_eliminated: AtomicU64,
    pub p3_owned_move_params: AtomicU64,
    pub p3_frozen_refs_proven: AtomicU64,
    pub p1_lazy_mono_roots: AtomicU64,
    pub p1_lazy_mono_deferred: AtomicU64,
    pub p1_lazy_mono_cold_only: AtomicU64,
    pub p7_cha_traits_analyzed: AtomicU64,
    pub p7_cha_single_impl: AtomicU64,
    pub p7_cha_small_set: AtomicU64,
    pub p5_proven_in_bounds: AtomicU64,
    pub p5_semantic_loops: AtomicU64,
    pub p13_workspace_sigs_signaled: AtomicU64,
    pub p13_workspace_summaries_published: AtomicU64,
}

impl DodTelemetry {
    #[inline]
    pub fn inc(&self, counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn add(&self, counter: &AtomicU64, n: u64) {
        counter.fetch_add(n, Ordering::Relaxed);
    }

    pub fn format_summary(&self, crate_name: &str) -> String {
        let g = |c: &AtomicU64| c.load(Ordering::Relaxed);
        format!(
            "[kfrc-dod] crate={crate_name} \
             ty_pool(e={}, tls={}) \
             bck(fast={}, zb_skip={}, fb={}, facts={}, frozen={}, owned_mv={}) \
             lit(h={}, el={}) \
             p6_unwind_elided={} \
             p2_abi(wide={}, cold={}, no_sret={}) \
             p4_shape(chk={}, dedup={}) \
             p1_lazy(roots={}, def={}, cold={}) \
             p7_cha(all={}, single={}, small={}) \
             p5_sem(inb={}, loops={}) \
             p13_ws(sigs={}, sums={}) \
             lint(e={}, l={}) dbg_skip={} lean_mir={} par_cg={} flat={}",
            g(&self.compact_ty_entries),
            g(&self.compact_ty_tls_hits),
            g(&self.borrowck_fast_path_hits),
            g(&self.borrowck_zero_borrows_skips),
            g(&self.borrowck_fallback_count),
            g(&self.borrowck_facts_emitted),
            g(&self.p3_frozen_refs_proven),
            g(&self.p3_owned_move_params),
            g(&self.literal_table_fast_hits),
            g(&self.literal_table_elems_fast),
            g(&self.p6_unwind_cleanups_elided),
            g(&self.p2_abi_wide_returns),
            g(&self.p2_abi_cold_preserve_most),
            g(&self.p2_abi_sret_eliminated),
            g(&self.shape_erasure_checked),
            g(&self.shape_erasure_deduped),
            g(&self.p1_lazy_mono_roots),
            g(&self.p1_lazy_mono_deferred),
            g(&self.p1_lazy_mono_cold_only),
            g(&self.p7_cha_traits_analyzed),
            g(&self.p7_cha_single_impl),
            g(&self.p7_cha_small_set),
            g(&self.p5_proven_in_bounds),
            g(&self.p5_semantic_loops),
            g(&self.p13_workspace_sigs_signaled),
            g(&self.p13_workspace_summaries_published),
            g(&self.lint_early_short_circuited),
            g(&self.lint_late_short_circuited),
            g(&self.var_debug_info_skipped),
            g(&self.lean_rmeta_mir_skipped),
            g(&self.parallel_meta_codegen_used),
            g(&self.flat_mono_cgu_used),
        )
    }
}

/// Crate-scoped DOD + Co-Design context embedded directly inside `rustc_middle::ty::GlobalCtxt`.
///
/// Accessed via `tcx.kfrc_dod` from every compiler pass and zero-copy by `rustc_codegen_kfrc`.
pub struct DodCrateContext {
    pub session_gen: u64,
    pub ty_pool: ShardedCompactTypePool,
    pub borrowck_facts: BorrowckFactsStore,
    pub flat_mir: FlatMirStore,
    pub internal_abi: InternalAbiTable,
    pub shape_erasure: ShapeErasureTable,
    pub lazy_mono: LazyMonoGraph,
    pub closed_cha: ClosedChaTable,
    pub semantic_ops: SemanticOpsStore,
    pub telemetry: DodTelemetry,
}

impl DodCrateContext {
    pub fn new() -> Self {
        let session_gen = bump_session_generation();
        Self {
            session_gen,
            ty_pool: ShardedCompactTypePool::new(session_gen),
            borrowck_facts: BorrowckFactsStore::new(),
            flat_mir: FlatMirStore::new(),
            internal_abi: InternalAbiTable::new(),
            shape_erasure: ShapeErasureTable::new(),
            lazy_mono: LazyMonoGraph::new(),
            closed_cha: ClosedChaTable::new(),
            semantic_ops: SemanticOpsStore::new(),
            telemetry: DodTelemetry::default(),
        }
    }
}

impl Default for DodCrateContext {
    fn default() -> Self {
        Self::new()
    }
}
