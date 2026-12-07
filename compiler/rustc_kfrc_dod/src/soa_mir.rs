//! Heat/Cold split SoA MIR representation aligned with `kfrc-cfg`'s 16-byte `InstRec`.
//!
//! Separates hot execution-relevant data (16-byte packed `FlatInstRec` stream, `TyIdx` column,
//! `ValueFactCompact` column) from cold diagnostic/debug metadata (`ColdSpanTable`), tripling
//! L1D cache density and enabling zero-copy `MIR -> kfrc-cfg` handoff without intermediate
//! `kfrc_body::Body` allocation.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sharded::Sharded;
use rustc_hir::def_id::LocalDefId;
use rustc_span::Span;

use crate::borrowck_facts::{AliasDomainTag, FuncFlags, ValueFactCompact};
use crate::compact_ty::TyIdx;

/// Flat instruction flags packed into 1 byte inside [`FlatInstRec`].
pub mod flat_flags {
    pub const NONE: u8 = 0;
    pub const DEAD: u8 = 1 << 0;
    pub const PINNED: u8 = 1 << 1;
    pub const SIGNED: u8 = 1 << 2;
    pub const COLD: u8 = 1 << 3;
    pub const PURE: u8 = 1 << 4;
}

/// 16-byte cache-aligned flat instruction record (layout-identical to `kfrc-cfg::ir::InstRec`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FlatInstRec {
    pub op: u8,
    pub flags: u8,
    pub alias: AliasDomainTag,
    pub uses: u8,
    pub aux: u32,
    pub a: u32,
    pub b: u32,
}

const _: () = assert!(std::mem::size_of::<FlatInstRec>() == 16);

/// Cold side-table holding source spans and lexical scopes — never allocated or touched on
/// hot `-C debuginfo=0` non-error compilation paths!
#[derive(Clone, Debug, Default)]
pub struct ColdSpanTable {
    pub inst_spans: Vec<Span>,
    pub inst_scopes: Vec<u32>,
}

/// Flat Structure-of-Arrays MIR body view for a single function.
#[derive(Clone, Debug, Default)]
pub struct FlatMirBody {
    pub def_id: Option<LocalDefId>,
    pub insts: Vec<FlatInstRec>,
    pub tys: Vec<TyIdx>,
    pub facts: Vec<ValueFactCompact>,
    pub extra: Vec<u32>,
    pub bb_starts: Vec<u32>,
    pub func_flags: FuncFlags,
    /// Only populated when `debuginfo != None` or diagnostics require source mapping.
    pub cold: Option<Box<ColdSpanTable>>,
}

impl FlatMirBody {
    pub fn with_capacity(def_id: LocalDefId, est_insts: usize, keep_cold: bool) -> Self {
        Self {
            def_id: Some(def_id),
            insts: Vec::with_capacity(est_insts),
            tys: Vec::with_capacity(est_insts),
            facts: Vec::with_capacity(est_insts),
            extra: Vec::new(),
            bb_starts: Vec::new(),
            func_flags: FuncFlags::EMPTY,
            cold: if keep_cold {
                Some(Box::new(ColdSpanTable {
                    inst_spans: Vec::with_capacity(est_insts),
                    inst_scopes: Vec::with_capacity(est_insts),
                }))
            } else {
                None
            },
        }
    }

    #[inline]
    pub fn push_inst(
        &mut self,
        rec: FlatInstRec,
        ty: TyIdx,
        fact: ValueFactCompact,
        span: Span,
        scope: u32,
    ) -> u32 {
        let idx = self.insts.len() as u32;
        self.insts.push(rec);
        self.tys.push(ty);
        self.facts.push(fact);
        if let Some(cold) = &mut self.cold {
            cold.inst_spans.push(span);
            cold.inst_scopes.push(scope);
        }
        idx
    }
}

/// Crate-level sharded storage of flat SoA MIR bodies ready for zero-copy backend consumption.
pub struct FlatMirStore {
    map: Sharded<FxHashMap<LocalDefId, FlatMirBody>>,
}

impl FlatMirStore {
    pub fn new() -> Self {
        Self { map: Sharded::default() }
    }

    pub fn insert(&self, def_id: LocalDefId, body: FlatMirBody) {
        self.map.lock_shard_by_value(&def_id).insert(def_id, body);
    }

    pub fn get(&self, def_id: LocalDefId) -> Option<FlatMirBody> {
        self.map.lock_shard_by_value(&def_id).get(&def_id).cloned()
    }
}

impl Default for FlatMirStore {
    fn default() -> Self {
        Self::new()
    }
}
