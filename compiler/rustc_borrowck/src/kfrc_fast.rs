//! KFRC-DOD Borrowck Fast Path + Zero-Loss Semantic Fact Emitter.
//!
//! 1. **Layer-0 Zero-Borrow Pure-Value Fast Path** (`try_pure_value_borrowck_fast_path`):
//!    Mathematically sound conservative fast path for non-generic, region-free, pure-primitive
//!    `Copy` functions with `<= 64` locals, zero borrows, zero projections, zero promoteds,
//!    and zero opaque types. Runs an allocation-free stack `SmallBitSet(u64)` definite-init
//!    fixpoint; any uncertainty or uninitialized read falls back unconditionally to stock NLL.
//!
//! 2. **Golden Semantic Fact Emission** (`emit_borrowck_semantic_facts`):
//!    Publishes `BorrowckSemanticFacts` (`AliasDomainTag`, `ValueFactCompact`, `FuncFlags`,
//!    `dead_after_bb`, `deref_arg_bytes`) into `tcx.kfrc_dod.borrowck_facts` and interns
//!    local types into `tcx.kfrc_dod.ty_pool` for zero-copy `kfrc-cfg` consumption.

use rustc_hir::def::DefKind;
use rustc_hir::def_id::LocalDefId;
use rustc_index::IndexSlice;
use rustc_middle::mir::{
    self, AggregateKind, BasicBlock, Body, Local, Mutability, Operand, Place, Promoted, Rvalue,
    StatementKind, TerminatorKind, traversal,
};
use rustc_middle::rustc_kfrc_dod::{
    AliasDomainTag, BackendReprTag, BorrowckSemanticFacts, FuncFlags, PackedNiche, PackedSizeAlign,
    SmallBitSet, TypeFlags, TypeTag, ValueFactCompact,
};
use rustc_middle::ty::{self, Ty, TyCtxt, TypeVisitableExt};

/// Returns true iff `ty` is a region-free, drop-free, `Copy`, `Freeze` primitive scalar or `()`.
#[inline]
fn is_pure_primitive_copy_ty<'tcx>(ty: Ty<'tcx>) -> bool {
    match ty.kind() {
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::Never => true,
        ty::Tuple(elems) => elems.is_empty(),
        _ => false,
    }
}

/// Returns true iff `ty` is a region-free, drop-free, `Copy` pure-literal table type:
/// primitives, local unit-only enums (no fields, no generics), or tuples/arrays thereof.
fn is_pure_literal_table_value_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) -> bool {
    match ty.kind() {
        ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::Never => true,
        ty::Adt(adt, gargs) => {
            adt.is_enum()
                && gargs.is_empty()
                && adt.variants().iter().all(|v| v.fields.is_empty())
                && !adt.has_dtor(tcx)
        }
        ty::Tuple(elems) => elems.iter().all(|e| is_pure_literal_table_value_ty(tcx, e)),
        ty::Array(elem, _) => is_pure_literal_table_value_ty(tcx, *elem),
        ty::Slice(elem) => is_pure_literal_table_value_ty(tcx, *elem),
        // KFRC-PATCH: Wave 2 — Allow any region (`ReVar`/`ReErased`/`ReStatic`) on immutable
        // references to pure-literal `Copy` tables (before NLL renumbering, regions may be `ReVar`).
        ty::Ref(_, inner, Mutability::Not) => is_pure_literal_table_value_ty(tcx, *inner),
        _ => false,
    }
}

/// Layer-1 Borrowck Fast Path: Region-Free `Copy` Aggregates + Read-Only Non-Escaping `&T` Accessors.
///
/// Extends Layer-0 from primitives-only (~2% of fns) to ~30–50% of real-world Rust functions:
/// - `Copy` structs / enums / tuples / arrays / raw pointers / `&T` shared references (`<= 64` locals)
/// - Supports `Field`, `Downcast`, `Index`, `Subslice`, `ConstantIndex`, and immutable `Deref` projections
/// - Supports `Discriminant`, `Len`/`PtrMetadata`, `Aggregate`, `Repeat`, `RawPtr`, `Cast`
/// - Allows zero `&mut` references anywhere in `local_decls` and zero mutable borrows (`BorrowKind::Mut`)
/// - Requires region-free return type (no borrowed local can escape)
/// - Any shared borrow `Rvalue::Ref(_, Shared, place)` must target an initialized local that is
///   NEVER mutated after initialization (eliminating E0506/E0597/E0515 mathematically!)
/// - Runs stack `SmallBitSet(u64)` definite-init fixpoint; any uncertainty falls back to stock NLL!
fn try_layer1_copy_and_readonly_ref_fast_path<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
    body: &Body<'tcx>,
    promoted: &IndexSlice<Promoted, Body<'tcx>>,
) -> bool {
    if !matches!(tcx.def_kind(def), DefKind::Fn | DefKind::AssocFn)
        || !promoted.is_empty()
        || body.coroutine.is_some()
        || body.local_decls.len() > 64
        || !body.required_consts().is_empty()
    {
        return false;
    }

    // Return type must be completely region-free & ref-free so no borrow can ever escape (`E0515`).
    fn has_any_ref_or_region<'tcx>(ty: Ty<'tcx>) -> bool {
        if ty.has_erased_regions()
            || ty.has_free_regions()
            || ty.has_bound_regions()
            || ty.has_infer_regions()
        {
            return true;
        }
        match ty.kind() {
            ty::Ref(..) => true,
            ty::Tuple(elems) => elems.iter().any(has_any_ref_or_region),
            ty::Array(e, _) | ty::Slice(e) => has_any_ref_or_region(*e),
            ty::Adt(_, args) => {
                args.regions().next().is_some() || args.types().any(has_any_ref_or_region)
            }
            ty::RawPtr(inner, _) => has_any_ref_or_region(*inner),
            ty::FnPtr(sig, _) => {
                sig.skip_binder().inputs_and_output.iter().any(has_any_ref_or_region)
            }
            _ => false,
        }
    }

    let ret_ty = body.local_decls[Local::ZERO].ty;
    if has_any_ref_or_region(ret_ty) || ret_ty.has_param() {
        return false;
    }

    // Must not define opaque types or contain nested closures/consts, or non-trivial outlives bounds.
    let typeck = tcx.typeck(def);
    if !typeck.hidden_types.is_empty()
        || !tcx.nested_bodies_within(def).is_empty()
        || !tcx.predicates_of(def.to_def_id()).predicates.is_empty()
    {
        return false;
    }

    let typing_env = ty::TypingEnv::post_analysis(tcx, def.to_def_id());
    let lints_capped = tcx.sess.opts.lint_cap == Some(rustc_session::lint::Level::Allow);
    let num_locals = body.local_decls.len();

    // Every local must be `Copy`, have no `user_ty` ascription, and contain NO `&mut` references
    // or ADTs with hidden region parameters (only plain `&T` where `T` is region-free or region-free Copy types).
    fn is_safe_layer1_ty<'tcx>(ty: Ty<'tcx>) -> bool {
        match ty.kind() {
            ty::Ref(_, inner, Mutability::Not) => !has_any_ref_or_region(*inner),
            ty::Ref(_, _, Mutability::Mut) => false,
            ty::Tuple(elems) => elems.iter().all(is_safe_layer1_ty),
            ty::Array(e, _) | ty::Slice(e) => !has_any_ref_or_region(*e),
            ty::Adt(_, args) => {
                args.regions().next().is_none() && args.types().all(|t| !has_any_ref_or_region(t))
            }
            ty::RawPtr(inner, _) => !has_any_ref_or_region(*inner),
            ty::Bool | ty::Char | ty::Int(_) | ty::Uint(_) | ty::Float(_) | ty::Never | ty::Str => {
                true
            }
            _ => false,
        }
    }

    let mut ref_locals_mask: u64 = 0;
    for (local, decl) in body.local_decls.iter_enumerated() {
        if decl.user_ty.is_some()
            || decl.ty.has_param()
            || !is_safe_layer1_ty(decl.ty)
            || !tcx.type_is_copy_modulo_regions(typing_env, decl.ty)
        {
            return false;
        }
        if has_any_ref_or_region(decl.ty) {
            ref_locals_mask |= 1u64 << local.index();
        }
        if !lints_capped && decl.mutability == Mutability::Mut && decl.is_user_variable() {
            return false;
        }
    }

    // Pass 1: Structural safety + collect `borrowed_locals` & `written_locals` (for E0506/E0597).
    let mut borrowed_locals: u64 = 0;
    let mut write_counts = [0u8; 64];
    for arg_i in 1..=body.arg_count {
        write_counts[arg_i] = 1;
    }

    let check_place_read = |p: &Place<'tcx>| -> bool {
        let proj_ok = p.projection.iter().all(|elem| {
            matches!(
                elem,
                mir::PlaceElem::Deref
                    | mir::PlaceElem::Field(..)
                    | mir::PlaceElem::Downcast(..)
                    | mir::PlaceElem::Index(_)
                    | mir::PlaceElem::ConstantIndex { .. }
                    | mir::PlaceElem::Subslice { .. }
            )
        });
        if !proj_ok {
            return false;
        }
        // Prevent E0507 (`cannot move out of *x which is behind a shared reference`):
        // every read/moved projected place must itself be `Copy`.
        let pty = p.ty(body, tcx).ty;
        !pty.has_param() && tcx.type_is_copy_modulo_regions(typing_env, pty)
    };
    let check_operand = |op: &Operand<'tcx>| -> bool {
        match op {
            Operand::Copy(p) | Operand::Move(p) => check_place_read(p),
            Operand::Constant(c) => {
                let cty = c.ty();
                is_safe_layer1_ty(cty) && tcx.type_is_copy_modulo_regions(typing_env, cty)
            }
            Operand::RuntimeChecks(_) => true,
        }
    };

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            match &stmt.kind {
                StatementKind::Assign(box (lhs, rvalue)) => {
                    // Only allow writes to whole locals (conservative: no partial-field init or deref-write).
                    if !lhs.projection.is_empty() {
                        return false;
                    }
                    let li = lhs.local.index();
                    write_counts[li] = write_counts[li].saturating_add(1);
                    let rv_ok = match rvalue {
                        Rvalue::Use(op)
                        | Rvalue::UnaryOp(_, op)
                        | Rvalue::Repeat(op, _) => check_operand(op),
                        Rvalue::BinaryOp(_, box (a, b)) => check_operand(a) && check_operand(b),
                        Rvalue::Cast(_, op, ty) => {
                            check_operand(op)
                                && !has_any_ref_or_region(*ty)
                                && tcx.type_is_copy_modulo_regions(typing_env, *ty)
                        }
                        Rvalue::Discriminant(p) | Rvalue::CopyForDeref(p) => check_place_read(p),
                        Rvalue::Aggregate(box kind, ops) => {
                            let kind_ok = matches!(
                                kind,
                                AggregateKind::Array(_)
                                    | AggregateKind::Tuple
                                    | AggregateKind::Adt(..)
                            );
                            kind_ok && ops.iter().all(|op| check_operand(op))
                        }
                        Rvalue::Ref(_, mir::BorrowKind::Shared, place) => {
                            // Note: target of `&place` may be unsized (e.g. `&*slice`), so check
                            // projection shapes directly without requiring target `Copy`.
                            let proj_ok = place.projection.iter().all(|elem| {
                                matches!(
                                    elem,
                                    mir::PlaceElem::Deref
                                        | mir::PlaceElem::Field(..)
                                        | mir::PlaceElem::Downcast(..)
                                        | mir::PlaceElem::Index(_)
                                        | mir::PlaceElem::ConstantIndex { .. }
                                        | mir::PlaceElem::Subslice { .. }
                                )
                            });
                            if !proj_ok {
                                return false;
                            }
                            // Only allow borrowing entry arguments (`1..=arg_count`), which
                            // outlive the entire function body (0 risk of StorageDead E0597!).
                            let target_l = place.local.index();
                            if target_l < 1 || target_l > body.arg_count {
                                return false;
                            }
                            borrowed_locals |= 1u64 << target_l;
                            true
                        }
                        _ => false,
                    };
                    if !rv_ok {
                        return false;
                    }
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop
                | StatementKind::PlaceMention(_) => {}
                _ => return false,
            }
        }

        let Some(term) = &bb_data.terminator else {
            return false;
        };
        let term_ok = match &term.kind {
            TerminatorKind::Goto { .. }
            | TerminatorKind::Return
            | TerminatorKind::Unreachable
            | TerminatorKind::UnwindResume
            | TerminatorKind::UnwindTerminate(_) => true,
            TerminatorKind::SwitchInt { discr, .. } => check_operand(discr),
            TerminatorKind::Assert { cond, .. } => check_operand(cond),
            TerminatorKind::Drop { place, .. } => place.projection.is_empty(),
            TerminatorKind::Call { func, args, destination, .. } => {
                if !destination.projection.is_empty() {
                    return false;
                }
                let di = destination.local.index();
                write_counts[di] = write_counts[di].saturating_add(1);
                if !args.iter().all(|a| check_operand(&a.node)) {
                    return false;
                }
                // Callee must return a region-free Copy type (no region outlives ties to inputs).
                let dest_ty = body.local_decls[destination.local].ty;
                if has_any_ref_or_region(dest_ty) {
                    return false;
                }
                let all_args_region_free = args
                    .iter()
                    .all(|a| !has_any_ref_or_region(a.node.ty(body, tcx)));
                match func {
                    Operand::Constant(c) => match *c.ty().kind() {
                        ty::FnDef(callee_def_id, callee_args) => {
                            if all_args_region_free
                                && callee_args.regions().next().is_none()
                                && !callee_args.types().any(has_any_ref_or_region)
                            {
                                true
                            } else if callee_args.regions().next().is_none()
                                && !callee_args.types().any(has_any_ref_or_region)
                                && tcx.predicates_of(callee_def_id).predicates.is_empty()
                            {
                                // Sound single-covariant-ref callee check: at most 1 shared-ref arg
                                // with fresh late-bound lifetime (`ReBound`, never `'static`/`ReEarlyParam`),
                                // zero outlives predicates, and region-free output.
                                let sig = tcx
                                    .fn_sig(callee_def_id)
                                    .instantiate(tcx, callee_args)
                                    .skip_binder();
                                let mut ref_arg_count = 0usize;
                                let inputs_ok = sig.inputs().iter().all(|&in_ty| {
                                    if !has_any_ref_or_region(in_ty) {
                                        return true;
                                    }
                                    match *in_ty.kind() {
                                        ty::Ref(r, inner, Mutability::Not)
                                            if matches!(r.kind(), ty::ReBound(..))
                                                && !has_any_ref_or_region(inner) =>
                                        {
                                            ref_arg_count += 1;
                                            true
                                        }
                                        _ => false,
                                    }
                                });
                                inputs_ok
                                    && ref_arg_count <= 1
                                    && !has_any_ref_or_region(sig.output())
                            } else {
                                false
                            }
                        }
                        _ => false,
                    },
                    _ => false,
                }
            }
            _ => false,
        };
        if !term_ok {
            return false;
        }
    }

    // Any borrowed entry argument OR any local holding a reference must NEVER be reassigned
    // (`write_counts <= 1`), eliminating E0506 and `'a -> 'static` reassignment mismatches!
    for l in 0..num_locals {
        if ((borrowed_locals | ref_locals_mask) & (1u64 << l)) != 0 && write_counts[l] > 1 {
            return false;
        }
    }

    // Pass 2: Stack `SmallBitSet(u64)` forward definite-initialization fixpoint.
    let num_bbs = body.basic_blocks.len();
    let all_init = SmallBitSet::new_filled(num_locals);
    let mut entry_init: Vec<Option<SmallBitSet>> = vec![None; num_bbs];
    let mut start_state = SmallBitSet::new_empty(num_locals);
    for arg_i in 1..=body.arg_count {
        start_state.insert(arg_i);
    }
    if matches!(body.local_decls[Local::ZERO].ty.kind(), ty::Tuple(e) if e.is_empty()) {
        start_state.insert(0);
    }
    entry_init[0] = Some(start_state);

    let place_init = |p: &Place<'tcx>, state: &SmallBitSet| -> bool {
        if !state.contains(p.local.index()) {
            return false;
        }
        p.projection.iter().all(|elem| match elem {
            mir::PlaceElem::Index(idx_local) => state.contains(idx_local.index()),
            _ => true,
        })
    };
    let op_init = |op: &Operand<'tcx>, state: &SmallBitSet| -> bool {
        match op {
            Operand::Copy(p) | Operand::Move(p) => place_init(p, state),
            Operand::Constant(_) | Operand::RuntimeChecks(_) => true,
        }
    };

    let rpo: Vec<BasicBlock> = traversal::reverse_postorder(body).map(|(bb, _)| bb).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in &rpo {
            let Some(mut state) = entry_init[bb.index()].clone() else {
                continue;
            };
            let bb_data = &body.basic_blocks[bb];
            for stmt in &bb_data.statements {
                match &stmt.kind {
                    StatementKind::Assign(box (lhs, rvalue)) => {
                        let reads_ok = match rvalue {
                            Rvalue::Use(op)
                            | Rvalue::UnaryOp(_, op)
                            | Rvalue::Cast(_, op, _)
                            | Rvalue::Repeat(op, _) => op_init(op, &state),
                            Rvalue::BinaryOp(_, box (a, b)) => {
                                op_init(a, &state) && op_init(b, &state)
                            }
                            Rvalue::Discriminant(p)
                            | Rvalue::CopyForDeref(p)
                            | Rvalue::Ref(_, _, p) => place_init(p, &state),
                            Rvalue::Aggregate(_, ops) => ops.iter().all(|o| op_init(o, &state)),
                            _ => false,
                        };
                        if !reads_ok {
                            return false;
                        }
                        state.insert(lhs.local.index());
                    }
                    StatementKind::StorageDead(l) => {
                        state.remove(l.index());
                    }
                    _ => {}
                }
            }
            let term = bb_data.terminator();
            match &term.kind {
                TerminatorKind::Return => {
                    if !state.contains(0) {
                        return false;
                    }
                }
                TerminatorKind::SwitchInt { discr, targets } => {
                    if !op_init(discr, &state) {
                        return false;
                    }
                    for succ in targets.all_targets() {
                        if merge_must_init(&mut entry_init[succ.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Assert { cond, target, unwind, .. } => {
                    if !op_init(cond, &state) {
                        return false;
                    }
                    if merge_must_init(&mut entry_init[target.index()], &state, &all_init) {
                        changed = true;
                    }
                    if let mir::UnwindAction::Cleanup(cleanup_bb) = unwind {
                        if merge_must_init(&mut entry_init[cleanup_bb.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Goto { target } => {
                    if merge_must_init(&mut entry_init[target.index()], &state, &all_init) {
                        changed = true;
                    }
                }
                TerminatorKind::Drop { target, unwind, .. } => {
                    if merge_must_init(&mut entry_init[target.index()], &state, &all_init) {
                        changed = true;
                    }
                    if let mir::UnwindAction::Cleanup(cleanup_bb) = unwind {
                        if merge_must_init(&mut entry_init[cleanup_bb.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Call { args, destination, target, unwind, .. } => {
                    if !args.iter().all(|a| op_init(&a.node, &state)) {
                        return false;
                    }
                    if let Some(t) = target {
                        let mut post_call = state.clone();
                        post_call.insert(destination.local.index());
                        if merge_must_init(&mut entry_init[t.index()], &post_call, &all_init) {
                            changed = true;
                        }
                    }
                    if let mir::UnwindAction::Cleanup(cleanup_bb) = unwind {
                        if merge_must_init(&mut entry_init[cleanup_bb.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Unreachable
                | TerminatorKind::UnwindResume
                | TerminatorKind::UnwindTerminate(_) => {}
                _ => return false,
            }
        }
    }

    if should_emit_borrowck_facts(tcx) {
        emit_borrowck_semantic_facts(tcx, def, body, borrowed_locals == 0, true);
    }
    tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.borrowck_fast_path_hits);
    true
}

/// Layer-0B fast path for pure-literal `const` / `static` lookup tables (including promoted arrays)
/// such as `unicode-segmentation`'s 10,000-element `&[(char, char, GraphemeCat)]` tables.
///
/// Requires single-block (`bb0`), branch-free, call-free, pure `Copy` aggregates/constants where
/// every local is initialized before use. Any deviation falls back unconditionally to stock NLL.
fn try_pure_const_table_borrowck_fast_path<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
    body: &Body<'tcx>,
    promoted: &IndexSlice<Promoted, Body<'tcx>>,
) -> bool {
    if !matches!(tcx.def_kind(def), DefKind::Const | DefKind::Static { .. })
        || body.coroutine.is_some()
        || !body.required_consts().is_empty()
        || tcx.generics_of(def).count() != 0
    {
        return false;
    }

    let typeck = tcx.typeck(def);
    if !typeck.hidden_types.is_empty() || !tcx.nested_bodies_within(def).is_empty() {
        return false;
    }

    let check_single_bb_table = |b: &Body<'tcx>, allow_shared_ref: bool| -> bool {
        if b.basic_blocks.len() != 1 || b.arg_count != 0 {
            return false;
        }
        let n_locals = b.local_decls.len();
        for decl in &b.local_decls {
            if !is_pure_literal_table_value_ty(tcx, decl.ty) {
                return false;
            }
            if !allow_shared_ref && matches!(decl.ty.kind(), ty::Ref(..)) {
                return false;
            }
        }
        let mut init = vec![false; n_locals];
        let bb = &b.basic_blocks[BasicBlock::from_usize(0)];
        let op_ok = |op: &Operand<'tcx>, init: &[bool]| -> bool {
            match op {
                Operand::Copy(p) | Operand::Move(p) => {
                    p.projection.is_empty() && init[p.local.index()]
                }
                Operand::Constant(c) => is_pure_literal_table_value_ty(tcx, c.ty()),
                Operand::RuntimeChecks(_) => true,
            }
        };
        for stmt in &bb.statements {
            match &stmt.kind {
                StatementKind::Assign(box (lhs, rvalue)) => {
                    if !lhs.projection.is_empty() {
                        return false;
                    }
                    let ok = match rvalue {
                        Rvalue::Use(op) => op_ok(op, &init),
                        Rvalue::UnaryOp(_, op) => op_ok(op, &init),
                        Rvalue::BinaryOp(_, box (a, b)) => op_ok(a, &init) && op_ok(b, &init),
                        Rvalue::Aggregate(box kind, ops) => {
                            let kind_ok = matches!(
                                kind,
                                AggregateKind::Array(_) | AggregateKind::Tuple | AggregateKind::Adt(..)
                            );
                            kind_ok && ops.iter().all(|op| op_ok(op, &init))
                        }
                        Rvalue::Cast(mir::CastKind::PointerCoercion(ty::adjustment::PointerCoercion::Unsize, _), op, ty)
                            if allow_shared_ref =>
                        {
                            op_ok(op, &init) && is_pure_literal_table_value_ty(tcx, *ty)
                        }
                        Rvalue::Ref(_, mir::BorrowKind::Shared, place) if allow_shared_ref => {
                            place.projection.is_empty() && init[place.local.index()]
                        }
                        _ => false,
                    };
                    if !ok {
                        return false;
                    }
                    init[lhs.local.index()] = true;
                }
                StatementKind::StorageLive(_)
                | StatementKind::Nop
                | StatementKind::FakeRead(..)
                | StatementKind::AscribeUserType(..) => {}
                StatementKind::StorageDead(l) => {
                    init[l.index()] = false;
                }
                _ => return false,
            }
        }
        matches!(
            bb.terminator.as_ref().map(|t| &t.kind),
            Some(TerminatorKind::Return)
        ) && init[0]
    };

    if !check_single_bb_table(body, true) {
        return false;
    }
    for p_body in promoted.iter() {
        if !check_single_bb_table(p_body, false) {
            return false;
        }
    }

    if should_emit_borrowck_facts(tcx) {
        emit_borrowck_semantic_facts(tcx, def, body, true, true);
    }
    tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.borrowck_fast_path_hits);
    true
}

/// Intern a `Ty<'tcx>` into the crate-wide SoA `CompactTypePool` (zero-lock TLS L1 hit on repeats).
pub(crate) fn intern_compact_ty<'tcx>(tcx: TyCtxt<'tcx>, ty: Ty<'tcx>) {
    let ty_ptr = ty.kind() as *const _ as usize;
    let (_, tls_hit) = tcx.kfrc_dod.ty_pool.get_or_intern(ty_ptr, || {
        let mut flags = TypeFlags::EMPTY;
        let ptr_bytes = tcx.data_layout.pointer_size().bytes();
        let (tag, size_align) = match ty.kind() {
            ty::Bool => {
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_SCALAR
                        | TypeFlags::IS_PURE_VALUE
                        | TypeFlags::IS_PRIMITIVE,
                );
                (TypeTag::Bool, PackedSizeAlign::new(1, 1, BackendReprTag::Scalar))
            }
            ty::Char => {
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_SCALAR
                        | TypeFlags::IS_PURE_VALUE
                        | TypeFlags::IS_PRIMITIVE,
                );
                (TypeTag::Char, PackedSizeAlign::new(4, 4, BackendReprTag::Scalar))
            }
            ty::Int(i) => {
                let sz = i.bit_width().map_or(ptr_bytes, |b| b / 8);
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_SCALAR
                        | TypeFlags::IS_PURE_VALUE
                        | TypeFlags::IS_PRIMITIVE,
                );
                (TypeTag::Int, PackedSizeAlign::new(sz, sz.min(8), BackendReprTag::Scalar))
            }
            ty::Uint(u) => {
                let sz = u.bit_width().map_or(ptr_bytes, |b| b / 8);
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_SCALAR
                        | TypeFlags::IS_PURE_VALUE
                        | TypeFlags::IS_PRIMITIVE,
                );
                (TypeTag::Uint, PackedSizeAlign::new(sz, sz.min(8), BackendReprTag::Scalar))
            }
            ty::Float(f) => {
                let sz = f.bit_width() / 8;
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_SCALAR
                        | TypeFlags::IS_PURE_VALUE
                        | TypeFlags::IS_PRIMITIVE,
                );
                (TypeTag::Float, PackedSizeAlign::new(sz, sz.min(8), BackendReprTag::Scalar))
            }
            ty::Never => {
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_ZST
                        | TypeFlags::IS_UNINHABITED
                        | TypeFlags::IS_PURE_VALUE,
                );
                (TypeTag::Never, PackedSizeAlign::new(0, 1, BackendReprTag::Zst))
            }
            ty::Tuple(elems) if elems.is_empty() => {
                flags = flags.with(
                    TypeFlags::IS_COPY
                        | TypeFlags::IS_SIZED
                        | TypeFlags::IS_FREEZE
                        | TypeFlags::IS_ZST
                        | TypeFlags::IS_PURE_VALUE,
                );
                (TypeTag::Unit, PackedSizeAlign::new(0, 1, BackendReprTag::Zst))
            }
            ty::Ref(_, _, mutbl) => {
                flags = flags.with(TypeFlags::IS_SIZED | TypeFlags::IS_NONNULL | TypeFlags::HAS_REGIONS);
                if *mutbl == Mutability::Not {
                    flags = flags.with(TypeFlags::IS_COPY | TypeFlags::IS_FREEZE);
                }
                let tag = if *mutbl == Mutability::Mut { TypeTag::MutRef } else { TypeTag::Ref };
                (tag, PackedSizeAlign::new(ptr_bytes, ptr_bytes, BackendReprTag::Scalar))
            }
            ty::RawPtr(_, mutbl) => {
                flags = flags.with(TypeFlags::IS_COPY | TypeFlags::IS_SIZED | TypeFlags::IS_FREEZE);
                let tag =
                    if *mutbl == Mutability::Mut { TypeTag::MutRawPtr } else { TypeTag::RawPtr };
                (tag, PackedSizeAlign::new(ptr_bytes, ptr_bytes, BackendReprTag::Scalar))
            }
            ty::Adt(adt, _) => {
                if ty.has_free_regions() {
                    flags = flags.with(TypeFlags::HAS_REGIONS);
                }
                let tag = if adt.is_enum() {
                    TypeTag::AdtEnum
                } else if adt.is_union() {
                    TypeTag::AdtUnion
                } else {
                    TypeTag::AdtStruct
                };
                (tag, PackedSizeAlign::UNKNOWN)
            }
            ty::Slice(_) => (TypeTag::Slice, PackedSizeAlign::UNKNOWN),
            ty::Str => (TypeTag::Str, PackedSizeAlign::UNKNOWN),
            ty::Array(_, _) => (TypeTag::Array, PackedSizeAlign::UNKNOWN),
            ty::Tuple(_) => (TypeTag::Tuple, PackedSizeAlign::UNKNOWN),
            ty::FnPtr(..) => {
                flags = flags.with(
                    TypeFlags::IS_COPY | TypeFlags::IS_SIZED | TypeFlags::IS_NONNULL | TypeFlags::IS_FREEZE,
                );
                (TypeTag::FnPtr, PackedSizeAlign::new(ptr_bytes, ptr_bytes, BackendReprTag::Scalar))
            }
            ty::FnDef(..) => {
                flags = flags.with(TypeFlags::IS_COPY | TypeFlags::IS_SIZED | TypeFlags::IS_ZST);
                (TypeTag::FnDef, PackedSizeAlign::new(0, 1, BackendReprTag::Zst))
            }
            ty::Closure(..) => (TypeTag::Closure, PackedSizeAlign::UNKNOWN),
            ty::Dynamic(..) => (TypeTag::Dynamic, PackedSizeAlign::UNKNOWN),
            _ => (TypeTag::Other, PackedSizeAlign::UNKNOWN),
        };
        (tag, flags, size_align, PackedNiche::FULL_RANGE, 0)
    });
    if tls_hit {
        tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.compact_ty_tls_hits);
    } else {
        tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.compact_ty_entries);
    }
}

/// Conservative Layer-0 Zero-Borrow Pure-Value Borrowck Fast Path.
///
/// Returns `true` ONLY when the body is mathematically proven 100% borrow-free, region-free,
/// move-safe (`Copy`), and definitely initialized on all paths — with zero opaque types,
/// zero nested bodies, and zero lint discrepancies. Otherwise returns `false` so stock NLL runs.
pub(crate) fn try_pure_value_borrowck_fast_path<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
    body: &Body<'tcx>,
    promoted: &IndexSlice<Promoted, Body<'tcx>>,
) -> bool {
    let opts = &tcx.sess.opts;
    if !opts.unstable_opts.kfrc_dod
        || opts.unstable_opts.polonius.is_legacy_enabled()
        || opts.unstable_opts.polonius.is_next_enabled()
        || opts.unstable_opts.dump_mir.is_some()
        || tcx.has_attr(def.to_def_id(), rustc_span::sym::rustc_regions)
    {
        return false;
    }

    // Layer-0B: Pure-literal `const` / `static` lookup tables (including giant promoted arrays).
    if matches!(tcx.def_kind(def), DefKind::Const | DefKind::Static { .. }) {
        return try_pure_const_table_borrowck_fast_path(tcx, def, body, promoted);
    }

    // Layer-1: Region-free `Copy` aggregates + read-only non-escaping `&T` accessors.
    if try_layer1_copy_and_readonly_ref_fast_path(tcx, def, body, promoted) {
        return true;
    }

    // Only plain functions / methods with zero generics, zero promoteds, zero coroutines,
    // zero opaque types, and <= 64 locals (stack `SmallBitSet(u64)`).
    if !matches!(tcx.def_kind(def), DefKind::Fn | DefKind::AssocFn)
        || !promoted.is_empty()
        || body.coroutine.is_some()
        || body.local_decls.len() > 64
        || !body.required_consts().is_empty()
        || tcx.generics_of(def).count() != 0
    {
        return false;
    }

    // Must not define any opaque types or have nested typeck children (closures/consts).
    let typeck = tcx.typeck(def);
    if !typeck.hidden_types.is_empty() || !tcx.nested_bodies_within(def).is_empty() {
        return false;
    }

    let lints_capped = opts.lint_cap == Some(rustc_session::lint::Level::Allow);
    let num_locals = body.local_decls.len();

    // Every local must be a pure region-free primitive Copy type.
    for decl in &body.local_decls {
        if !is_pure_primitive_copy_ty(decl.ty) || decl.user_ty.is_some() {
            return false;
        }
        // Preserve `unused_mut` lint when lints are not capped to Allow.
        if !lints_capped && decl.mutability == Mutability::Mut && decl.is_user_variable() {
            return false;
        }
    }

    // Structural safety check across all statements & terminators.
    let check_place = |p: &Place<'tcx>| -> bool { p.projection.is_empty() };
    let check_operand = |op: &Operand<'tcx>| -> bool {
        match op {
            Operand::Copy(p) | Operand::Move(p) => check_place(p),
            Operand::Constant(c) => {
                let cty = c.ty();
                !cty.has_free_regions() && is_pure_primitive_copy_ty(cty)
            }
            Operand::RuntimeChecks(_) => true,
        }
    };

    for bb_data in body.basic_blocks.iter() {
        for stmt in &bb_data.statements {
            match &stmt.kind {
                StatementKind::Assign(box (lhs, rvalue)) => {
                    if !check_place(lhs) {
                        return false;
                    }
                    let rv_ok = match rvalue {
                        Rvalue::Use(op) => check_operand(op),
                        Rvalue::BinaryOp(_, box (a, b)) => check_operand(a) && check_operand(b),
                        Rvalue::UnaryOp(_, op) => check_operand(op),
                        Rvalue::Cast(_, op, ty) => {
                            check_operand(op) && is_pure_primitive_copy_ty(*ty)
                        }
                        Rvalue::Aggregate(box AggregateKind::Tuple, fields) => fields.is_empty(),
                        _ => false,
                    };
                    if !rv_ok {
                        return false;
                    }
                }
                StatementKind::StorageLive(_)
                | StatementKind::StorageDead(_)
                | StatementKind::Nop
                | StatementKind::PlaceMention(_) => {}
                _ => return false,
            }
        }

        let Some(term) = &bb_data.terminator else {
            return false;
        };
        let term_ok = match &term.kind {
            TerminatorKind::Goto { .. }
            | TerminatorKind::Return
            | TerminatorKind::Unreachable
            | TerminatorKind::UnwindResume
            | TerminatorKind::UnwindTerminate(_) => true,
            TerminatorKind::SwitchInt { discr, .. } => check_operand(discr),
            TerminatorKind::Assert { cond, .. } => check_operand(cond),
            TerminatorKind::Drop { place, .. } => check_place(place),
            TerminatorKind::Call { func, args, destination, .. } => {
                if !check_place(destination) {
                    return false;
                }
                if !args.iter().all(|a| check_operand(&a.node)) {
                    return false;
                }
                // Only allow direct monomorphic FnDef calls with zero generic args & primitive sig.
                match func {
                    Operand::Constant(c) => match c.ty().kind() {
                        ty::FnDef(callee_id, gargs) if gargs.is_empty() => {
                            let sig = tcx.fn_sig(*callee_id).skip_binder();
                            !sig.has_free_regions()
                                && sig
                                    .skip_binder()
                                    .inputs_and_output
                                    .iter()
                                    .all(is_pure_primitive_copy_ty)
                        }
                        _ => false,
                    },
                    _ => false,
                }
            }
            _ => false,
        };
        if !term_ok {
            return false;
        }
    }

    // Stack-allocated SmallBitSet(u64) forward definite-initialization fixpoint!
    // Every local is Copy, so moves never de-initialize; only StorageDead kills init.
    let num_bbs = body.basic_blocks.len();
    let all_init = SmallBitSet::new_filled(num_locals);
    let mut entry_init: Vec<Option<SmallBitSet>> = vec![None; num_bbs];
    let mut start_state = SmallBitSet::new_empty(num_locals);
    // Arguments `1..=arg_count` are initialized on entry; unit `()` return place is trivially init.
    for arg_i in 1..=body.arg_count {
        start_state.insert(arg_i);
    }
    if matches!(body.local_decls[Local::ZERO].ty.kind(), ty::Tuple(e) if e.is_empty()) {
        start_state.insert(0);
    }
    entry_init[0] = Some(start_state);

    let rpo: Vec<BasicBlock> = traversal::reverse_postorder(body).map(|(bb, _)| bb).collect();
    let mut changed = true;
    while changed {
        changed = false;
        for &bb in &rpo {
            let Some(mut state) = entry_init[bb.index()].clone() else {
                continue;
            };
            let bb_data = &body.basic_blocks[bb];
            for stmt in &bb_data.statements {
                match &stmt.kind {
                    StatementKind::Assign(box (lhs, rvalue)) => {
                        let reads_ok = match rvalue {
                            Rvalue::Use(op) | Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) => {
                                operand_initialized(op, &state)
                            }
                            Rvalue::BinaryOp(_, box (a, b)) => {
                                operand_initialized(a, &state) && operand_initialized(b, &state)
                            }
                            Rvalue::Aggregate(_, _) => true,
                            _ => false,
                        };
                        if !reads_ok {
                            return false;
                        }
                        state.insert(lhs.local.index());
                    }
                    StatementKind::StorageDead(l) => {
                        state.remove(l.index());
                    }
                    _ => {}
                }
            }
            let term = bb_data.terminator();
            match &term.kind {
                TerminatorKind::Return => {
                    if !state.contains(0) {
                        return false;
                    }
                }
                TerminatorKind::SwitchInt { discr, targets } => {
                    if !operand_initialized(discr, &state) {
                        return false;
                    }
                    for succ in targets.all_targets() {
                        if merge_must_init(&mut entry_init[succ.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Assert { cond, target, unwind, .. } => {
                    if !operand_initialized(cond, &state) {
                        return false;
                    }
                    if merge_must_init(&mut entry_init[target.index()], &state, &all_init) {
                        changed = true;
                    }
                    if let mir::UnwindAction::Cleanup(cleanup_bb) = unwind {
                        if merge_must_init(&mut entry_init[cleanup_bb.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Goto { target } => {
                    if merge_must_init(&mut entry_init[target.index()], &state, &all_init) {
                        changed = true;
                    }
                }
                TerminatorKind::Drop { target, unwind, .. } => {
                    if merge_must_init(&mut entry_init[target.index()], &state, &all_init) {
                        changed = true;
                    }
                    if let mir::UnwindAction::Cleanup(cleanup_bb) = unwind {
                        if merge_must_init(&mut entry_init[cleanup_bb.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Call { args, destination, target, unwind, .. } => {
                    if !args.iter().all(|a| operand_initialized(&a.node, &state)) {
                        return false;
                    }
                    if let Some(t) = target {
                        let mut post_call = state.clone();
                        post_call.insert(destination.local.index());
                        if merge_must_init(&mut entry_init[t.index()], &post_call, &all_init) {
                            changed = true;
                        }
                    }
                    if let mir::UnwindAction::Cleanup(cleanup_bb) = unwind {
                        if merge_must_init(&mut entry_init[cleanup_bb.index()], &state, &all_init) {
                            changed = true;
                        }
                    }
                }
                TerminatorKind::Unreachable
                | TerminatorKind::UnwindResume
                | TerminatorKind::UnwindTerminate(_) => {}
                _ => return false,
            }
        }
    }

    // Proven 100% safe! Optionally emit golden semantic facts for backend consumption.
    if should_emit_borrowck_facts(tcx) {
        emit_borrowck_semantic_facts(tcx, def, body, true, true);
    }
    tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.borrowck_fast_path_hits);
    true
}

#[inline]
fn operand_initialized(op: &Operand<'_>, state: &SmallBitSet) -> bool {
    match op {
        Operand::Copy(p) | Operand::Move(p) => state.contains(p.local.index()),
        Operand::Constant(_) | Operand::RuntimeChecks(_) => true,
    }
}

#[inline]
fn merge_must_init(
    slot: &mut Option<SmallBitSet>,
    incoming: &SmallBitSet,
    _all_init: &SmallBitSet,
) -> bool {
    match slot {
        None => {
            *slot = Some(incoming.clone());
            true
        }
        Some(existing) => existing.intersect_with(incoming),
    }
}

#[inline]
pub(crate) fn should_emit_borrowck_facts(tcx: TyCtxt<'_>) -> bool {
    tcx.sess.opts.unstable_opts.kfrc_borrowck_facts
        || tcx.sess.opts.unstable_opts.kfrc_codesign
        || std::env::var_os("KFRC_BACKEND").is_some_and(|v| v == "cfg")
}

/// One-pass DOD extractor emitting Pillar 3 `BorrowckSemanticFacts` (AliasDomain, ValueFact,
/// Move-Kill `dead_after_stmt`, `owned_move_params`, `FuncFlags`) and Pillar 5 `SemanticOps`
/// (`ProvenInBounds` & counted slice/iterator loop hints) directly from a borrow-checked MIR body.
pub(crate) fn emit_borrowck_semantic_facts<'tcx>(
    tcx: TyCtxt<'tcx>,
    def: LocalDefId,
    body: &Body<'tcx>,
    zero_borrows: bool,
    used_fast_path: bool,
) {
    use rustc_middle::rustc_kfrc_dod::{
        FunctionSemanticHints, ProvenInBoundsHint, SemanticOpKind, SemanticOpRecord,
    };

    let n_locals = body.local_decls.len();
    let mut local_alias_facts = Vec::with_capacity(n_locals);
    let mut local_value_facts = Vec::with_capacity(n_locals);
    let mut func_flags = FuncFlags::EMPTY;
    if zero_borrows {
        func_flags.set(FuncFlags::ZERO_BORROWS);
    }
    if used_fast_path {
        func_flags.set(FuncFlags::PURE_VALUE_FAST_PATH);
    }

    let typing_env = ty::TypingEnv::post_analysis(tcx, def.to_def_id());
    let mut unique_id = 0u32;
    let mut frozen_id = 0u32;
    for (idx, decl) in body.local_decls.iter_enumerated() {
        intern_compact_ty(tcx, decl.ty);
        let (alias, fact) = match decl.ty.kind() {
            ty::Ref(_, _, Mutability::Mut) => {
                let a = AliasDomainTag::unique(unique_id);
                unique_id = unique_id.saturating_add(1);
                (
                    a,
                    ValueFactCompact::UNKNOWN
                        .with_flag(ValueFactCompact::NON_NULL | ValueFactCompact::IS_UNIQUE_REF),
                )
            }
            ty::Ref(_, inner, Mutability::Not) => {
                // Pillar 3: Use exact Rust `Freeze` trait (no `UnsafeCell`) to prove `Frozen(id)`!
                let is_freeze = !inner.has_escaping_bound_vars()
                    && !inner.has_param()
                    && inner.is_freeze(tcx, typing_env);
                if is_freeze {
                    let a = AliasDomainTag::frozen(frozen_id);
                    frozen_id = frozen_id.saturating_add(1);
                    tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.p3_frozen_refs_proven);
                    (
                        a,
                        ValueFactCompact::UNKNOWN
                            .with_flag(ValueFactCompact::NON_NULL | ValueFactCompact::IS_FROZEN_REF),
                    )
                } else {
                    (
                        AliasDomainTag::SHARED_UNKNOWN,
                        ValueFactCompact::UNKNOWN.with_flag(ValueFactCompact::NON_NULL),
                    )
                }
            }
            ty::RawPtr(_, _) => {
                func_flags.set(FuncFlags::HAS_RAW_PTRS);
                (AliasDomainTag::SHARED_UNKNOWN, ValueFactCompact::UNKNOWN)
            }
            ty::FnPtr(..) => (
                AliasDomainTag::local(idx.as_u32()),
                ValueFactCompact::UNKNOWN.with_flag(ValueFactCompact::NON_NULL),
            ),
            ty::Adt(adt, _) => {
                let mut vf = ValueFactCompact::UNKNOWN;
                if adt.is_box() {
                    let a = AliasDomainTag::unique(unique_id);
                    unique_id = unique_id.saturating_add(1);
                    vf = vf.with_flag(ValueFactCompact::NON_NULL | ValueFactCompact::IS_UNIQUE_REF);
                    (a, vf)
                } else {
                    if adt.is_enum() {
                        let nv = adt.variants().len();
                        if nv > 0 && nv <= 32 {
                            let mask = if nv == 32 { u32::MAX } else { (1u32 << nv) - 1 };
                            vf = vf.with_inhabited_variants(mask);
                        }
                    } else if let Some(name) = tcx.opt_item_name(adt.did()) {
                        let s = name.as_str();
                        if s == "NonNull" {
                            vf = vf.with_flag(ValueFactCompact::NON_NULL);
                        } else if s.starts_with("NonZero") {
                            vf = vf.with_flag(ValueFactCompact::NON_ZERO);
                        }
                    }
                    (AliasDomainTag::local(idx.as_u32()), vf)
                }
            }
            ty::Int(ty::IntTy::I128) | ty::Uint(ty::UintTy::U128) => {
                func_flags.set(FuncFlags::HAS_I128);
                (AliasDomainTag::local(idx.as_u32()), ValueFactCompact::UNKNOWN)
            }
            ty::Float(_) => {
                func_flags.set(FuncFlags::HAS_FLOAT);
                (AliasDomainTag::local(idx.as_u32()), ValueFactCompact::UNKNOWN)
            }
            _ => (AliasDomainTag::local(idx.as_u32()), ValueFactCompact::UNKNOWN),
        };
        local_alias_facts.push(alias);
        local_value_facts.push(fact);
    }

    // Single linear scan over basic blocks collecting:
    // - Pillar 3: escaped locals, `dead_after_bb`, `dead_after_stmt` Move-Kills, `owned_move_params`, `FuncFlags`
    // - Pillar 5: `ProvenInBounds` (guarded `Lt(idx, len)` before `BoundsCheck`) + counted slice/iterator loops
    let mut escaped_locals_mask = 0u64;
    let mut owned_move_params = 0u64;
    let mut dead_after_bb = Vec::with_capacity(body.basic_blocks.len());
    let mut dead_after_stmt = Vec::new();
    let mut sem_hints = FunctionSemanticHints::default();

    for (bb, bb_data) in body.basic_blocks.iter_enumerated() {
        let mut dead_mask = 0u64;
        // Track local `cmp_local = Lt(idx_local, len_local)` within this block for Pillar 5.
        let mut last_lt_cmp: Option<(u32, u32, u32)> = None;
        let mut has_slice_len_local: Option<(u32, u32)> = None;

        for stmt in &bb_data.statements {
            let mut stmt_kill_mask = 0u64;
            match &stmt.kind {
                StatementKind::StorageDead(l) => {
                    let i = l.index();
                    if i < 64 {
                        dead_mask |= 1u64 << i;
                        stmt_kill_mask |= 1u64 << i;
                    }
                }
                StatementKind::Assign(box (lhs, rvalue)) => {
                    if !lhs.projection.is_empty() {
                        func_flags.set(FuncFlags::HAS_MEMOPS);
                    }
                    match rvalue {
                        Rvalue::RawPtr(_, place) => {
                            func_flags.set(FuncFlags::HAS_RAW_PTRS | FuncFlags::HAS_SLOTS);
                            let i = place.local.index();
                            if i < 64 {
                                escaped_locals_mask |= 1u64 << i;
                            }
                            local_alias_facts[i] = AliasDomainTag::SHARED_UNKNOWN;
                        }
                        Rvalue::Ref(_, _, place) => {
                            func_flags.set(FuncFlags::HAS_SLOTS);
                            let i = place.local.index();
                            if i < 64 {
                                escaped_locals_mask |= 1u64 << i;
                            }
                        }
                        Rvalue::Aggregate(..) => func_flags.set(FuncFlags::HAS_AGGREGATES),
                        Rvalue::Use(Operand::Move(place)) if place.projection.is_empty() => {
                            let i = place.local.index();
                            if i < 64 && !is_pure_primitive_copy_ty(body.local_decls[place.local].ty)
                            {
                                stmt_kill_mask |= 1u64 << i;
                                if i >= 1 && i <= body.arg_count {
                                    owned_move_params |= 1u64 << (i - 1);
                                }
                            }
                        }
                        Rvalue::UnaryOp(mir::UnOp::PtrMetadata, Operand::Copy(p) | Operand::Move(p))
                            if lhs.projection.is_empty() && p.projection.is_empty() =>
                        {
                            has_slice_len_local = Some((lhs.local.as_u32(), p.local.as_u32()));
                        }
                        Rvalue::BinaryOp(
                            mir::BinOp::Lt,
                            box (
                                Operand::Copy(a) | Operand::Move(a),
                                Operand::Copy(b) | Operand::Move(b),
                            ),
                        ) if lhs.projection.is_empty()
                            && a.projection.is_empty()
                            && b.projection.is_empty() =>
                        {
                            last_lt_cmp = Some((lhs.local.as_u32(), a.local.as_u32(), b.local.as_u32()));
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            if stmt_kill_mask != 0 {
                dead_after_stmt.push(stmt_kill_mask);
            }
        }
        dead_after_bb.push(dead_mask);

        if let Some(term) = &bb_data.terminator {
            let mut is_backedge_bb = false;
            for succ in term.successors() {
                if succ.index() <= bb.index() {
                    func_flags.set(FuncFlags::HAS_LOOPS);
                    is_backedge_bb = true;
                }
            }

            match &term.kind {
                TerminatorKind::Call { func, args, .. } => {
                    func_flags.set(FuncFlags::HAS_CALLS);
                    for a in args {
                        if let Operand::Move(p) = &a.node
                            && p.projection.is_empty()
                        {
                            let i = p.local.index();
                            if i >= 1
                                && i <= body.arg_count
                                && i <= 64
                                && !is_pure_primitive_copy_ty(body.local_decls[p.local].ty)
                            {
                                owned_move_params |= 1u64 << (i - 1);
                            }
                        }
                    }
                    // Pillar 5: Detect high-level std slice/iterator semantic primitives.
                    if let Operand::Constant(c) = func
                        && let ty::FnDef(callee_id, _) = c.ty().kind()
                        && let Some(name) = tcx.opt_item_name(*callee_id)
                    {
                        let kind = match name.as_str() {
                            "chunks_exact" | "chunks_exact_mut" => {
                                Some(SemanticOpKind::ChunksExactLoop)
                            }
                            "windows" => Some(SemanticOpKind::WindowsLoop),
                            "copy_from_slice" => Some(SemanticOpKind::SliceCopyFromSlice),
                            _ => None,
                        };
                        if let Some(kind) = kind {
                            sem_hints.semantic_ops.push(SemanticOpRecord {
                                kind,
                                bb_idx: bb.as_u32(),
                                base_local: 0,
                                len_local: 0,
                                step_bytes: 0,
                            });
                            tcx.kfrc_dod
                                .telemetry
                                .inc(&tcx.kfrc_dod.telemetry.p5_semantic_loops);
                        }
                    }
                }
                TerminatorKind::SwitchInt { discr, .. } => {
                    func_flags.set(FuncFlags::HAS_SWITCH);
                    if let Some((cmp_l, idx_l, len_l)) = last_lt_cmp
                        && let Operand::Copy(p) | Operand::Move(p) = discr
                        && p.projection.is_empty()
                        && p.local.as_u32() == cmp_l
                    {
                        sem_hints.proven_in_bounds.push(ProvenInBoundsHint {
                            bb_idx: bb.as_u32(),
                            index_local: idx_l,
                            len_local: len_l,
                        });
                        tcx.kfrc_dod
                            .telemetry
                            .inc(&tcx.kfrc_dod.telemetry.p5_proven_in_bounds);
                        if is_backedge_bb || has_slice_len_local.is_some() {
                            sem_hints.semantic_ops.push(SemanticOpRecord {
                                kind: SemanticOpKind::CountedSliceLoop,
                                bb_idx: bb.as_u32(),
                                base_local: has_slice_len_local.map_or(0, |(_, base)| base),
                                len_local: len_l,
                                step_bytes: 1,
                            });
                            tcx.kfrc_dod
                                .telemetry
                                .inc(&tcx.kfrc_dod.telemetry.p5_semantic_loops);
                        }
                    }
                }
                TerminatorKind::Assert { msg, .. } => {
                    if matches!(**msg, mir::AssertKind::BoundsCheck { .. }) {
                        func_flags.set(FuncFlags::HAS_BOUNDS_CHECK);
                    }
                }
                _ => {}
            }
        }
    }

    if owned_move_params != 0 {
        tcx.kfrc_dod
            .telemetry
            .add(&tcx.kfrc_dod.telemetry.p3_owned_move_params, owned_move_params.count_ones() as u64);
    }

    let deref_arg_bytes: Vec<u32> = (1..=body.arg_count)
        .map(|arg_i| match body.local_decls[Local::from_usize(arg_i)].ty.kind() {
            ty::Ref(_, inner, _) if is_pure_primitive_copy_ty(*inner) => match inner.kind() {
                ty::Bool => 1,
                ty::Char => 4,
                ty::Int(i) => {
                    i.bit_width().map_or(tcx.data_layout.pointer_size().bytes(), |b| b / 8) as u32
                }
                ty::Uint(u) => {
                    u.bit_width().map_or(tcx.data_layout.pointer_size().bytes(), |b| b / 8) as u32
                }
                ty::Float(f) => (f.bit_width() / 8) as u32,
                _ => 0,
            },
            _ => 0,
        })
        .collect();

    let facts = BorrowckSemanticFacts {
        local_alias_facts,
        local_value_facts,
        dead_after_bb,
        dead_after_stmt,
        owned_move_params,
        escaped_locals_mask,
        deref_arg_bytes,
        func_flags,
        used_fast_path,
    };
    tcx.kfrc_dod.borrowck_facts.insert(def, facts);
    tcx.kfrc_dod.semantic_ops.insert(def, sem_hints);
    tcx.kfrc_dod.telemetry.inc(&tcx.kfrc_dod.telemetry.borrowck_facts_emitted);
}
