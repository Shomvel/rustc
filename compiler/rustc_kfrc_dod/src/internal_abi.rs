//! Pillar 2: Rust-Internal Calling Convention (`WideMultiRegReturn`, `ColdPreserveMost`) + IPRA.
//!
//! Strictly scoped to crate-internal, non-exported, non-address-taken `extern "Rust"` functions.
//! All exported symbols, `extern "C"`, FFI boundaries, and function-pointer targets strictly
//! adhere to the platform SysV / C ABI.

use rustc_data_structures::fx::FxHashMap;
use rustc_data_structures::sharded::Sharded;
use rustc_hir::def_id::DefId;
use rustc_span::Symbol;

/// Calling convention selected by the frontend–backend co-design contract.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum InternalCallingConv {
    /// Standard platform SysV / AAPCS64 ABI (mandatory for exported, FFI, and addr-taken fns).
    #[default]
    StandardSysV = 0,
    /// Wide multi-register return: returns 24B–48B aggregates / `Result<T, E>` directly in up to
    /// 6 GPRs (`rax, rdx, rcx, rsi, rdi, r8`) + 2 XMMs (`xmm0, xmm1`), eliminating `sret` slots.
    WideMultiRegReturn = 1,
    /// Cold slow-path convention (`#[cold]` / diverging `!` / growth helpers): callee preserves
    /// all GPRs except `rax`/`r11` so hot loops pay 0 caller-saved spills across cold branches.
    ColdPreserveMost = 2,
}

/// Frontend-computed internal ABI plan for one monomorphized function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct InternalAbiPlan {
    pub calling_conv: InternalCallingConv,
    pub is_crate_internal: bool,
    pub is_address_taken: bool,
    pub eliminates_sret: bool,
    /// Return value size in bytes (for wide multi-reg return planning).
    pub return_bytes: u16,
    /// Number of GPR registers used for wide direct return (`0..=6`).
    pub wide_return_gprs: u8,
    /// Number of XMM registers used for wide direct return (`0..=2`).
    pub wide_return_xmms: u8,
}

/// Bottom-up Interprocedural Register Allocation (IPRA) clobber mask written back by the
/// backend (`kfrc-cfg` Kahn CGSCC) once a callee finishes physical register allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IpraClobberMask {
    /// Bitmask of GPRs actually clobbered by this callee (bit `i` = physical GPR `i`).
    pub gpr_mask: u16,
    /// Bitmask of XMM/FP registers actually clobbered by this callee.
    pub xmm_mask: u16,
    pub clobbers_flags: bool,
    pub is_leaf: bool,
    pub stack_frame_bytes: u32,
}

impl Default for IpraClobberMask {
    fn default() -> Self {
        // Conservative default until backend writes back exact bottom-up register usage.
        Self {
            gpr_mask: 0xFFFF,
            xmm_mask: 0xFFFF,
            clobbers_flags: true,
            is_leaf: false,
            stack_frame_bytes: 0,
        }
    }
}

/// Crate-level sharded store for Pillar 2 internal ABI plans & bottom-up IPRA clobber masks.
pub struct InternalAbiTable {
    plans_by_sym: Sharded<FxHashMap<Symbol, InternalAbiPlan>>,
    plans_by_def: Sharded<FxHashMap<DefId, InternalAbiPlan>>,
    ipra_by_sym: Sharded<FxHashMap<Symbol, IpraClobberMask>>,
}

impl InternalAbiTable {
    pub fn new() -> Self {
        Self {
            plans_by_sym: Sharded::default(),
            plans_by_def: Sharded::default(),
            ipra_by_sym: Sharded::default(),
        }
    }

    pub fn insert_plan(&self, def_id: DefId, sym: Symbol, plan: InternalAbiPlan) {
        self.plans_by_sym.lock_shard_by_value(&sym).insert(sym, plan);
        self.plans_by_def.lock_shard_by_value(&def_id).insert(def_id, plan);
    }

    #[inline]
    pub fn get_plan_by_sym(&self, sym: Symbol) -> Option<InternalAbiPlan> {
        self.plans_by_sym.lock_shard_by_value(&sym).get(&sym).copied()
    }

    #[inline]
    pub fn get_plan_by_def(&self, def_id: DefId) -> Option<InternalAbiPlan> {
        self.plans_by_def.lock_shard_by_value(&def_id).get(&def_id).copied()
    }

    /// Backend bottom-up callback: record exact physical registers clobbered by `sym`.
    #[inline]
    pub fn record_ipra_clobber(&self, sym: Symbol, mask: IpraClobberMask) {
        self.ipra_by_sym.lock_shard_by_value(&sym).insert(sym, mask);
    }

    /// Caller regalloc query: retrieve callee's exact physical clobber mask if known.
    #[inline]
    pub fn get_ipra_clobber(&self, sym: Symbol) -> Option<IpraClobberMask> {
        self.ipra_by_sym.lock_shard_by_value(&sym).get(&sym).copied()
    }
}

impl Default for InternalAbiTable {
    fn default() -> Self {
        Self::new()
    }
}
