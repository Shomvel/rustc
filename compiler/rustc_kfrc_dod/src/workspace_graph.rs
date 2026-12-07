//! Pillar 13: Unified Workspace Memory Graph + Signature-Level Early Pipelining.
//!
//! Shared across all crate compilations inside `kfrc-rustc-server`:
//! 1. **Signature-Level Early Pipelining (`CrateSignatureBarrier`)**:
//!    As soon as crate A finishes `coherence_checking` & item signature collection (5–15ms,
//!    BEFORE body `typeck`/`borrowck`/`codegen`!), it signals `publish_signatures_ready(crate_name)`,
//!    unblocking downstream crate B workers concurrently.
//! 2. **Cross-Crate Zero-Copy Export Summaries (`CrossCrateSummary`)**:
//!    Publishes compact `FuncFlags` + `InternalAbiPlan` + `IpraClobberMask` + purity/nounwind
//!    facts for every exported function into RAM so downstream crates get ThinLTO-grade
//!    interprocedural facts with zero `.rmeta` serialization/deserialization overhead.

use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sync::RwLock;

use crate::borrowck_facts::FuncFlags;
use crate::internal_abi::{InternalAbiPlan, IpraClobberMask};

/// Compact cross-crate exported function summary stored in workspace RAM.
#[derive(Clone, Debug)]
pub struct CrossCrateFnSummary {
    pub symbol: Arc<str>,
    pub func_flags: FuncFlags,
    pub abi_plan: InternalAbiPlan,
    pub ipra: Option<IpraClobberMask>,
    pub is_pure: bool,
    pub nounwind: bool,
}

/// Snapshot of a crate's exported summaries published into the workspace graph.
#[derive(Clone, Debug, Default)]
pub struct CrateExportSnapshot {
    pub crate_name: Arc<str>,
    pub signatures_ready: bool,
    pub metadata_ready: bool,
    pub fn_summaries: Vec<CrossCrateFnSummary>,
}

/// Process-global unified workspace memory graph shared inside `kfrc-rustc-server`.
pub struct WorkspaceMemoryGraph {
    crates: RwLock<FxHashMap<String, Arc<CrateExportSnapshot>>>,
    sig_ready_lock: Mutex<FxHashMap<String, bool>>,
    sig_ready_cvar: Condvar,
}

impl WorkspaceMemoryGraph {
    pub fn new() -> Self {
        Self {
            crates: RwLock::new(FxHashMap::default()),
            sig_ready_lock: Mutex::new(FxHashMap::default()),
            sig_ready_cvar: Condvar::new(),
        }
    }

    /// Pillar 13: Signal that `crate_name`'s `pub` API signatures & coherence are complete
    /// (called BEFORE body `typeck` / `borrowck` / `codegen`), waking waiting downstream crates.
    pub fn signal_signatures_ready(&self, crate_name: &str) {
        {
            let mut guard = self.sig_ready_lock.lock().unwrap();
            guard.insert(crate_name.to_owned(), true);
        }
        self.sig_ready_cvar.notify_all();

        let mut map = self.crates.write();
        map.entry(crate_name.to_owned()).or_insert_with(|| {
            Arc::new(CrateExportSnapshot {
                crate_name: Arc::from(crate_name),
                signatures_ready: true,
                metadata_ready: false,
                fn_summaries: Vec::new(),
            })
        });
    }

    /// Block a downstream crate worker until upstream `crate_name` signatures are ready
    /// (with bounded timeout to prevent deadlocks).
    pub fn wait_signatures_ready(&self, crate_name: &str, timeout: Duration) -> bool {
        let mut guard = self.sig_ready_lock.lock().unwrap();
        if guard.get(crate_name).copied().unwrap_or(false) {
            return true;
        }
        let (g, _) = self
            .sig_ready_cvar
            .wait_timeout_while(guard, timeout, |m| !m.get(crate_name).copied().unwrap_or(false))
            .unwrap();
        guard = g;
        guard.get(crate_name).copied().unwrap_or(false)
    }

    /// Publish finalized crate summaries into shared workspace RAM for zero-copy cross-crate inlining.
    pub fn publish_crate_summaries(&self, crate_name: &str, summaries: Vec<CrossCrateFnSummary>) {
        let snap = Arc::new(CrateExportSnapshot {
            crate_name: Arc::from(crate_name),
            signatures_ready: true,
            metadata_ready: true,
            fn_summaries: summaries,
        });
        self.crates.write().insert(crate_name.to_owned(), snap);
    }

    /// Lookup an upstream crate's in-memory export snapshot (zero disk I/O).
    #[inline]
    pub fn get_crate_snapshot(&self, crate_name: &str) -> Option<Arc<CrateExportSnapshot>> {
        self.crates.read().get(crate_name).cloned()
    }

    pub fn crate_count(&self) -> usize {
        self.crates.read().len()
    }
}

impl Default for WorkspaceMemoryGraph {
    fn default() -> Self {
        Self::new()
    }
}

static GLOBAL_WORKSPACE_GRAPH: OnceLock<WorkspaceMemoryGraph> = OnceLock::new();

#[inline]
pub fn global_workspace_graph() -> &'static WorkspaceMemoryGraph {
    GLOBAL_WORKSPACE_GRAPH.get_or_init(WorkspaceMemoryGraph::new)
}
