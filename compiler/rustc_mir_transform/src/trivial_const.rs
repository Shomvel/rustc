use std::ops::Deref;

use rustc_abi::{BackendRepr, FieldsShape, Size, TagEncoding, Variants};
use rustc_ast as ast;
use rustc_data_structures::fx::FxHashMap;
use rustc_hir as hir;
use rustc_hir::def::{CtorKind, CtorOf, DefKind, Res};
use rustc_hir::def_id::{DefId, LocalDefId};
use rustc_middle::mir::interpret::{AllocInit, Allocation, Pointer, Scalar, alloc_range};
use rustc_middle::mir::{
    Body, Const, ConstValue, Mutability, Operand, Place, RETURN_PLACE, Rvalue, START_BLOCK,
    StatementKind, TerminatorKind, UnevaluatedConst,
};
use rustc_middle::ty::{self, Ty, TyCtxt, TypeVisitableExt, TypingEnv};

/// If the given def is a trivial const, returns the value and type the const evaluates to.
///
/// A "trivial const" is a const which can be easily proven to evaluate successfully, and the value
/// that it evaluates to can be easily found without going through the usual MIR phases for a const.
pub(crate) fn trivial_const<'a, 'tcx: 'a, F, B>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
    body_provider: F,
) -> Option<(ConstValue, Ty<'tcx>)>
where
    F: FnOnce() -> B,
    B: Deref<Target = Body<'tcx>>,
{
    if !matches!(tcx.def_kind(def), DefKind::AssocConst | DefKind::Const | DefKind::AnonConst) {
        return None;
    }

    let body = body_provider();

    if body.has_opaque_types() {
        return None;
    }

    if body.basic_blocks.len() != 1 {
        return None;
    }

    let block = &body.basic_blocks[START_BLOCK];
    if block.statements.len() != 1 {
        return None;
    }

    if block.terminator().kind != TerminatorKind::Return {
        return None;
    }

    let StatementKind::Assign(box (place, rvalue)) = &block.statements[0].kind else {
        return None;
    };

    if *place != Place::from(RETURN_PLACE) {
        return None;
    }

    let Rvalue::Use(Operand::Constant(c)) = rvalue else {
        return None;
    };
    match c.const_ {
        Const::Ty(..) => None,
        Const::Unevaluated(UnevaluatedConst { def, args, .. }, _ty) => {
            if !args.is_empty() {
                return None;
            }
            tcx.trivial_const(def)
        }
        Const::Val(v, ty) => Some((v, ty)),
    }
}

// KFRC-PATCH: Wave 2 #1 — Pre-THIR HIR Literal-Table `trivial_const` Synthesizer.
// Directly synthesizes `ConstValue::Slice` / `Scalar(Pointer)` / `Indirect` + `Allocation`
// (with target-exact `TyAndLayout`, endianness, `AdtDef::discriminant_for_variant`, and
// `InitMask`) for large (`>= 16`) pure-literal `const` arrays/slices (`&[(char, char, Enum)]`,
// `&[(char, char)]`, `&[u8]`, `[u32; N]`, etc.), bypassing THIR, `mir_built`, `promote_temps`,
// `mir_borrowck`, and the Miri interpreter completely!
// Strictly two-phase: any mismatch or edge case returns `None` with zero side effects.
fn try_synth_hir_literal_table_const<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
) -> Option<(ConstValue, Ty<'tcx>)> {
    if !tcx.sess.opts.unstable_opts.kfrc_dod
        || !matches!(tcx.def_kind(def), DefKind::Const | DefKind::AssocConst)
        || tcx.generics_of(def).count() != 0
        || !tcx.nested_bodies_within(def).is_empty()
    {
        return None;
    }

    let body = tcx.hir_maybe_body_owned_by(def)?;
    let root_expr = body.value;

    enum TableKind {
        RefSlice,
        RefArray,
        ByValueArray,
    }

    let (table_kind, elems) = match root_expr.kind {
        hir::ExprKind::AddrOf(hir::BorrowKind::Ref, Mutability::Not, inner) => {
            let hir::ExprKind::Array(elems) = inner.kind else {
                return None;
            };
            (TableKind::RefSlice, elems)
        }
        hir::ExprKind::Array(elems) => (TableKind::ByValueArray, elems),
        _ => return None,
    };

    if elems.len() < 16 {
        return None;
    }

    let typeck = tcx.typeck(def);
    if typeck.tainted_by_errors.is_some() || !typeck.hidden_types.is_empty() {
        return None;
    }

    let const_ty = tcx.type_of(def).instantiate_identity();
    if const_ty.has_infer() || const_ty.has_param() || const_ty.references_error() {
        return None;
    }

    let (final_kind, elem_ty) = match (table_kind, const_ty.kind()) {
        (TableKind::RefSlice, ty::Ref(_, inner, Mutability::Not)) => match inner.kind() {
            ty::Slice(elem) => (TableKind::RefSlice, *elem),
            ty::Array(elem, len_ct) => {
                let expected_len = len_ct.try_to_target_usize(tcx)?;
                if expected_len != elems.len() as u64 {
                    return None;
                }
                (TableKind::RefArray, *elem)
            }
            _ => return None,
        },
        (TableKind::ByValueArray, ty::Array(elem, len_ct)) => {
            let expected_len = len_ct.try_to_target_usize(tcx)?;
            if expected_len != elems.len() as u64 {
                return None;
            }
            (TableKind::ByValueArray, *elem)
        }
        _ => return None,
    };

    // Ensure root expression has no unexpected coercions beyond slice reborrow + unsizing.
    let adjs = typeck.expr_adjustments(root_expr);
    let is_unsize_seq = match adjs {
        [] => true,
        [a0] => matches!(
            a0.kind,
            ty::adjustment::Adjust::Pointer(ty::adjustment::PointerCoercion::Unsize)
        ),
        [a0, a1] => matches!(
            (&a0.kind, &a1.kind),
            (
                ty::adjustment::Adjust::Deref(None),
                ty::adjustment::Adjust::Borrow(ty::adjustment::AutoBorrow::Ref(..)),
            )
        ),
        [a0, a1, a2] => matches!(
            (&a0.kind, &a1.kind, &a2.kind),
            (
                ty::adjustment::Adjust::Deref(None),
                ty::adjustment::Adjust::Borrow(ty::adjustment::AutoBorrow::Ref(..)),
                ty::adjustment::Adjust::Pointer(ty::adjustment::PointerCoercion::Unsize),
            )
        ),
        _ => false,
    };
    let adjs_ok = match final_kind {
        TableKind::RefSlice => is_unsize_seq,
        TableKind::RefArray => matches!(
            adjs,
            [] | [
                ty::adjustment::Adjustment { kind: ty::adjustment::Adjust::Deref(None), .. },
                ty::adjustment::Adjustment {
                    kind: ty::adjustment::Adjust::Borrow(ty::adjustment::AutoBorrow::Ref(..)),
                    ..
                },
            ]
        ),
        TableKind::ByValueArray => adjs.is_empty(),
    };
    if !adjs_ok {
        return None;
    }

    let typing_env = TypingEnv::fully_monomorphized();
    let elem_layout = tcx.layout_of(typing_env.as_query_input(elem_ty)).ok()?;
    if !elem_layout.is_sized() || elem_layout.size.bytes() == 0 {
        return None;
    }
    let elem_size = elem_layout.size;
    let elem_align = elem_layout.align.abi;

    // Precompute flat field plan for `elem_ty` (single scalar or flat tuple of scalars/unit-enums).
    enum FieldPlan {
        Bool { offset: Size },
        Char { offset: Size },
        Uint { offset: Size, size: Size, bits: u32 },
        Int { offset: Size, size: Size, bits: u32 },
        UnitEnum { offset: Size, size: Size, ctor_to_discr: FxHashMap<DefId, u128> },
    }

    let ptr_bits = tcx.data_layout.pointer_size().bits() as u32;
    let build_scalar_plan = |ty: Ty<'tcx>, offset: Size| -> Option<FieldPlan> {
        let layout = tcx.layout_of(typing_env.as_query_input(ty)).ok()?;
        if !matches!(layout.backend_repr, BackendRepr::Scalar(_)) {
            return None;
        }
        match ty.kind() {
            ty::Bool => Some(FieldPlan::Bool { offset }),
            ty::Char => Some(FieldPlan::Char { offset }),
            ty::Uint(u) => {
                let bits = u.bit_width().map_or(ptr_bits, |b| b as u32);
                Some(FieldPlan::Uint { offset, size: layout.size, bits })
            }
            ty::Int(i) => {
                let bits = i.bit_width().map_or(ptr_bits, |b| b as u32);
                Some(FieldPlan::Int { offset, size: layout.size, bits })
            }
            ty::Adt(adt, gargs)
                if adt.is_enum()
                    && gargs.is_empty()
                    && !adt.has_dtor(tcx)
                    && adt.variants().iter().all(|v| v.fields.is_empty()) =>
            {
                // Require direct tag encoding so writing `discriminant_for_variant` is bit-exact.
                let direct_ok = matches!(
                    layout.variants,
                    Variants::Single { .. }
                        | Variants::Multiple { tag_encoding: TagEncoding::Direct, .. }
                );
                if !direct_ok {
                    return None;
                }
                let mut ctor_to_discr =
                    FxHashMap::with_capacity_and_hasher(adt.variants().len(), Default::default());
                for (vidx, variant) in adt.variants().iter_enumerated() {
                    let Some((CtorKind::Const, ctor_did)) = variant.ctor else {
                        return None;
                    };
                    let discr = adt.discriminant_for_variant(tcx, vidx).val;
                    ctor_to_discr.insert(ctor_did, discr);
                }
                Some(FieldPlan::UnitEnum { offset, size: layout.size, ctor_to_discr })
            }
            _ => None,
        }
    };

    enum ElemPlan {
        Scalar(FieldPlan),
        Tuple(Vec<FieldPlan>),
    }

    let elem_plan = match elem_ty.kind() {
        ty::Tuple(sub_tys) if !sub_tys.is_empty() && sub_tys.len() <= 8 => {
            let FieldsShape::Arbitrary { offsets, .. } = &elem_layout.fields else {
                return None;
            };
            let mut plans = Vec::with_capacity(sub_tys.len());
            for (i, sub_ty) in sub_tys.iter().enumerate() {
                plans.push(build_scalar_plan(sub_ty, offsets[rustc_abi::FieldIdx::from_usize(i)])?);
            }
            ElemPlan::Tuple(plans)
        }
        _ => ElemPlan::Scalar(build_scalar_plan(elem_ty, Size::ZERO)?),
    };

    // Helper: parse one HIR scalar expression into `(Scalar, Size)` with exact overflow checking.
    let eval_scalar = |plan: &FieldPlan, expr: &hir::Expr<'tcx>| -> Option<(u128, Size, Size)> {
        if !typeck.expr_adjustments(expr).is_empty() {
            return None;
        }
        match plan {
            FieldPlan::Bool { offset } => match expr.kind {
                hir::ExprKind::Lit(lit) => match lit.node {
                    ast::LitKind::Bool(b) => Some((b as u128, *offset, Size::from_bytes(1))),
                    _ => None,
                },
                _ => None,
            },
            FieldPlan::Char { offset } => match expr.kind {
                hir::ExprKind::Lit(lit) => match lit.node {
                    ast::LitKind::Char(c) => Some((c as u32 as u128, *offset, Size::from_bytes(4))),
                    _ => None,
                },
                _ => None,
            },
            FieldPlan::Uint { offset, size, bits } => match expr.kind {
                hir::ExprKind::Lit(lit) => match lit.node {
                    ast::LitKind::Byte(b) if *bits == 8 => Some((b as u128, *offset, *size)),
                    ast::LitKind::Int(v, _) => {
                        let max = if *bits >= 128 { u128::MAX } else { (1u128 << *bits) - 1 };
                        if v.get() <= max {
                            Some((v.get(), *offset, *size))
                        } else {
                            None
                        }
                    }
                    _ => None,
                },
                _ => None,
            },
            FieldPlan::Int { offset, size, bits } => match expr.kind {
                hir::ExprKind::Lit(lit) => match lit.node {
                    ast::LitKind::Int(v, _) => {
                        let max = (1u128 << (*bits - 1)) - 1;
                        if v.get() <= max {
                            Some((v.get(), *offset, *size))
                        } else {
                            None
                        }
                    }
                    _ => None,
                },
                hir::ExprKind::Unary(hir::UnOp::Neg, inner) => {
                    if !typeck.expr_adjustments(inner).is_empty() {
                        return None;
                    }
                    let hir::ExprKind::Lit(lit) = inner.kind else {
                        return None;
                    };
                    let ast::LitKind::Int(v, _) = lit.node else {
                        return None;
                    };
                    let min_abs = 1u128 << (*bits - 1);
                    if v.get() > min_abs {
                        return None;
                    }
                    let mask = if *bits >= 128 { u128::MAX } else { (1u128 << *bits) - 1 };
                    let twos = (0u128.wrapping_sub(v.get())) & mask;
                    Some((twos, *offset, *size))
                }
                _ => None,
            },
            FieldPlan::UnitEnum { offset, size, ctor_to_discr } => match expr.kind {
                hir::ExprKind::Path(hir::QPath::Resolved(None, path)) => {
                    if !path.segments.iter().all(|s| s.args.is_none()) {
                        return None;
                    }
                    let Res::Def(DefKind::Ctor(CtorOf::Variant, CtorKind::Const), ctor_did) =
                        path.res
                    else {
                        return None;
                    };
                    let &discr = ctor_to_discr.get(&ctor_did)?;
                    Some((discr, *offset, *size))
                }
                _ => None,
            },
        }
    };

    let total_bytes = (elems.len() as u64).checked_mul(elem_size.bytes())?;
    let total_size = Size::from_bytes(total_bytes);
    let mut alloc = Allocation::new(total_size, elem_align, AllocInit::Uninit, ());

    for (idx, elem_expr) in elems.iter().enumerate() {
        let base = Size::from_bytes((idx as u64) * elem_size.bytes());
        match &elem_plan {
            ElemPlan::Scalar(fp) => {
                let (val, foff, fsz) = eval_scalar(fp, elem_expr)?;
                alloc
                    .write_scalar(&tcx, alloc_range(base + foff, fsz), Scalar::from_uint(val, fsz))
                    .ok()?;
            }
            ElemPlan::Tuple(plans) => {
                if !typeck.expr_adjustments(elem_expr).is_empty() {
                    return None;
                }
                let hir::ExprKind::Tup(sub_exprs) = elem_expr.kind else {
                    return None;
                };
                if sub_exprs.len() != plans.len() {
                    return None;
                }
                for (fp, se) in plans.iter().zip(sub_exprs.iter()) {
                    let (val, foff, fsz) = eval_scalar(fp, se)?;
                    alloc
                        .write_scalar(
                            &tcx,
                            alloc_range(base + foff, fsz),
                            Scalar::from_uint(val, fsz),
                        )
                        .ok()?;
                }
            }
        }
    }

    alloc.mutability = Mutability::Not;
    let const_alloc = tcx.mk_const_alloc(alloc);
    let alloc_id = tcx.reserve_and_set_memory_alloc(const_alloc);

    let const_val = match final_kind {
        TableKind::RefSlice => ConstValue::Slice { alloc_id, meta: elems.len() as u64 },
        TableKind::RefArray => {
            ConstValue::Scalar(Scalar::from_pointer(Pointer::from(alloc_id), &tcx))
        }
        TableKind::ByValueArray => ConstValue::Indirect { alloc_id, offset: Size::ZERO },
    };

    Some((const_val, const_ty))
}

pub(crate) fn trivial_const_provider<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
) -> Option<(ConstValue, Ty<'tcx>)> {
    // KFRC-PATCH: Try zero-THIR / zero-MIR / zero-Miri literal-table synthesis first!
    if let Some(res) = try_synth_hir_literal_table_const(tcx, def) {
        return Some(res);
    }
    trivial_const(tcx, def, || tcx.mir_built(def).borrow())
}
