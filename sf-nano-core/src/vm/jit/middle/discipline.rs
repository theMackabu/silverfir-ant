//! The shared stack-discipline engine.
//!
//! Both the planner's cache-free measure pass and the rewriter's residency-aware
//! emit pass evolve the same typed operand window: a `stack_height`, a
//! `spill_depth` splitting the window into a spilled prefix and a live suffix,
//! the per-slot `type_stack`, and an alias tag per live entry. This module owns
//! that evolution — one implementation of fill / spill / capacity / eviction —
//! so the two passes (and the exact-row pass D walker) cannot drift.
//!
//! The engine ([`Window`]) owns the typed state. A [`DisciplineDriver`] owns
//! only emission and SSA-value identity: `on_spill` / `on_fill` / `on_drop_cache`
//! maintain the rewriter's parallel `SsaValue` window and push ops. A measure
//! driver whose hooks do nothing (pass D) arrives with the exact-plan phase.
//! Value identities never live in the engine.

use crate::collections;

use crate::{
    error::WasmError,
    value_type::ValueType,
    vm::{
        jit::middle::{
            budget::{count_live_bank_budget_units, gp_value_budget_units},
            cell::{CellId, CellSet},
            frame::{FrameLayoutPlan, FrameSlot},
            scratch_lanes::{borrowed_gp_lanes, Operands, MAX_BORROWED_GP_LANES},
            ssa_ir::ir::SsaValue,
        },
        jit::wasm::{
            primitive_op::{self, PrimitiveOpKind},
            semantic_ir::SemanticOpKind,
        },
    },
};

// --- Per-op structural table -------------------------------------------------

/// The structural fill/spill discipline for one semantic op, driver-agnostic.
///
/// This is the single per-op table both passes read. Where the planner and
/// rewriter interpret the same op differently, the divergence is named here
/// (a dedicated variant) and each driver applies its own reading — the
/// differences stay visible in one place instead of two parallel matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StructuralAction {
    /// No fill or spill (`block`, `end`, `try_table`, `unreachable`).
    None,
    /// Make `pop` operands live, reserving room for `push` results.
    ///
    /// Primitives and local get/set/tee. The planner just fills (skipping while
    /// unreachable); the rewriter reserves capacity for the operands and the
    /// results before filling.
    PrimitiveFill { pop: u16, push: u16 },
    /// Fill the operands a control transfer hands over, then spill every other
    /// live value. On top of the stack are `consumed` values that the op itself
    /// uses up, and below them the `carried` ones, of which
    /// [`carried_in_lanes`] says how many are filled. Typed `loop` entries,
    /// `if`, the branch family, `throw`, `throw_ref`.
    FillCarriedSpillRest { carried: u16, consumed: u16 },
    /// Spill every live transient. `alloc_exn_ref`, `return` (void or
    /// multi-value).
    SpillAll,
    /// A wasm call. The planner spills everything; the rewriter keeps the live
    /// `params` argument suffix and publishes the rest.
    PrepareCall { params: u16 },
    /// A single-result return (`return` of one value).
    ///
    /// The planner treats it as [`SpillAll`](Self::SpillAll); the rewriter
    /// fills one value and spills the rest. The asymmetry is intentional and
    /// harmless: `mark_unreachable` overwrites `spill_depth = height` right
    /// after every return in the planner's semantic step, so the planner's
    /// spill-all can never reach a captured block-entry state. Do NOT normalize
    /// the two sides into one action.
    ReturnScalar,
    /// `else`. The planner fills the enclosing frame's result arity (control-
    /// stack aware); the rewriter does nothing (the semantic CFG accounts for
    /// the boundary).
    ElsePlannerFill,
}

/// Classify one semantic op's structural discipline.
///
/// `unreachable` returns [`StructuralAction::None`]; callers special-case it
/// before consulting this table because both passes skip it entirely (the
/// rewriter must not even run its trailing capacity check for it).
pub(crate) fn structural_action(op: &SemanticOpKind) -> StructuralAction {
    let carry = |carried, consumed| StructuralAction::FillCarriedSpillRest { carried, consumed };
    match op {
        SemanticOpKind::Primitive(PrimitiveOpKind::Unreachable) => StructuralAction::None,
        SemanticOpKind::Primitive(kind) => {
            let (pop, push) = primitive_op::stack_effect(kind);
            StructuralAction::PrimitiveFill {
                pop: pop as u16,
                push: push as u16,
            }
        }
        SemanticOpKind::LocalGet { .. } => StructuralAction::PrimitiveFill { pop: 0, push: 1 },
        SemanticOpKind::LocalSet { .. } => StructuralAction::PrimitiveFill { pop: 1, push: 0 },
        SemanticOpKind::LocalTee { .. } => StructuralAction::PrimitiveFill { pop: 1, push: 1 },
        SemanticOpKind::Block { .. }
        | SemanticOpKind::End
        | SemanticOpKind::TryTable { .. }
        | SemanticOpKind::OnThrow { .. }
        | SemanticOpKind::StackInFrame { .. }
        | SemanticOpKind::Rethrow => StructuralAction::None,
        // Only the loop's typed parameter suffix is part of its re-entry
        // contract. Keep that suffix live so the loop header and backedges can
        // exchange it through SSA block params instead of a frame round trip.
        // A void loop still has `params == 0` and therefore spills everything,
        // preserving the old boundary behavior for values below the loop.
        SemanticOpKind::Loop { params, .. } => carry(*params, 0),
        SemanticOpKind::AllocExnRef { .. }
        | SemanticOpKind::RaiseRef
        | SemanticOpKind::TakeException { .. } => StructuralAction::SpillAll,
        SemanticOpKind::If { params, .. } => carry(*params, 1),
        SemanticOpKind::Else { .. } => StructuralAction::ElsePlannerFill,
        SemanticOpKind::Br { arity, .. } => carry(*arity, 0),
        SemanticOpKind::BrIf { arity, .. } | SemanticOpKind::BrOnNull { arity, .. } => {
            carry(*arity, 1)
        }
        SemanticOpKind::BrOnNonNull { arity, .. }
        | SemanticOpKind::BrOnCast { arity, .. }
        | SemanticOpKind::BrOnCastFail { arity, .. } => carry(*arity, 0),
        SemanticOpKind::BrTable { entries } => {
            let arity = entries.first().map(|entry| entry.arity).unwrap_or(0);
            carry(arity, 1)
        }
        SemanticOpKind::CallDirect { params, .. }
        | SemanticOpKind::ReturnCallDirect { params, .. } => {
            StructuralAction::PrepareCall { params: *params }
        }
        SemanticOpKind::CallIndirect { params, .. }
        | SemanticOpKind::CallRef { params, .. }
        | SemanticOpKind::ReturnCallIndirect { params, .. }
        | SemanticOpKind::ReturnCallRef { params, .. } => StructuralAction::PrepareCall {
            params: params.saturating_add(1),
        },
        SemanticOpKind::ReturnVoid => StructuralAction::SpillAll,
        SemanticOpKind::ReturnOne => StructuralAction::ReturnScalar,
        SemanticOpKind::Return { arity } if *arity == 1 => StructuralAction::ReturnScalar,
        SemanticOpKind::Return { .. } => StructuralAction::SpillAll,
        SemanticOpKind::Throw { arity, .. } => carry(*arity, 0),
        SemanticOpKind::ThrowRef => carry(0, 1),
    }
}

/// How many of the top `carried` values of a stack of `types` a control
/// transfer hands over in lanes; the ones below travel in their frame slots.
///
/// Both ends of an edge ask this, so they agree. All values take lanes if that
/// leaves one for a branch condition. Otherwise the count also leaves one for
/// copying the rest from slot to slot, which [`carry_reserve`] accounts for.
pub(crate) fn carried_in_lanes(types: &[ValueType], carried: u16, budget: BankBudget) -> u16 {
    let types = &types[types.len().saturating_sub(carried as usize)..];
    let fits = |types: &[ValueType], (gp_free, fp_free): (usize, usize)| {
        let (gp, fp) = count_live_bank_budget_units(types, budget.gp_unit_bytes);
        gp + gp_free <= budget.gp_live_budget as usize
            && fp + fp_free <= budget.fp_live_budget as usize
    };
    if fits(types, (1, 0)) {
        return carried;
    }
    let (gp_copy, fp_copy) = carry_reserve(budget.gp_unit_bytes);
    let in_frame = (0..types.len())
        .find(|&start| fits(&types[start..], (1 + gp_copy, fp_copy)))
        .unwrap_or(types.len());
    (types.len() - in_frame) as u16
}

/// The lanes, by bank, for copying one carried value from slot to slot.
pub(crate) fn carry_reserve(gp_unit_bytes: u8) -> (usize, usize) {
    (gp_value_budget_units(ValueType::I64, gp_unit_bytes), 1)
}

// --- Pure window arithmetic --------------------------------------------------

/// New `spill_depth` after filling so at least `operand_count` values are live.
///
/// Filling only ever lowers `spill_depth` (restores spilled values); it never
/// raises it.
#[inline]
pub(crate) fn fill_target(height: u16, spill_depth: u16, operand_count: u16) -> u16 {
    spill_depth.min(height.saturating_sub(operand_count))
}

/// New `spill_depth` after spilling every live value.
#[inline]
pub(crate) fn spill_all_target(height: u16) -> u16 {
    height
}

/// New `spill_depth` after spilling every live value except the top `keep`.
#[inline]
pub(crate) fn spill_except_top_target(height: u16, spill_depth: u16, keep: u16) -> u16 {
    let live_count = height.saturating_sub(spill_depth);
    let count = live_count.saturating_sub(keep);
    spill_depth.saturating_add(count)
}

// --- Emission / identity driver ----------------------------------------------

/// Owns emission and SSA-value identity for one pass. The engine calls these
/// hooks so the driver's parallel `SsaValue` window and op list stay in lockstep
/// with the engine's typed window.
pub(crate) trait DisciplineDriver {
    /// Spill the bottom `count` live values, starting at `base_slot`. The
    /// emitter drains its live-value window and pushes `Spill` ops; the measure
    /// driver does nothing.
    fn on_spill(&mut self, base_slot: FrameSlot, count: usize);

    /// Restore `types` spilled values into the bottom of the live window,
    /// starting at `base_slot`. The emitter allocates fresh SSA values, pushes
    /// `Fill` ops, and prepends the values to its live window; the measure
    /// driver does nothing. Called in bottom-to-top slot order.
    fn on_fill(&mut self, base_slot: FrameSlot, types: &[ValueType]);

    /// Drop a cached local. The emitter pushes `CellDropCache`; the measure
    /// driver does nothing.
    fn on_drop_cache(&mut self, slot: CellId);

    /// Live snapshots of `slot` at `positions` stopped aliasing its cache lane
    /// and became real transients, one per position. The emitter reads the
    /// lane into a fresh value per snapshot and repoints each live entry at
    /// its own copy; the measure driver does nothing.
    fn on_dealias_cache(&mut self, slot: CellId, ty: ValueType, positions: &[usize]);

    /// A call boundary consumed the whole live window (results return in frame
    /// slots). The emitter clears its live-value window; the measure driver does
    /// nothing.
    fn on_call_boundary(&mut self);

    /// A call boundary left exactly one live scalar `result`. The emitter clears
    /// its live window and pushes `result`; the measure driver does nothing.
    fn on_call_boundary_scalar(&mut self, result: SsaValue);
}

/// Measure-side [`DisciplineDriver`] for pass D's exact-simulation walker.
///
/// The walker evolves only the typed [`Window`] (heights, spill depth, types,
/// alias tags) and observes cache eviction through the resident set the engine
/// mutates in place. It owns no `SsaValue` identity and emits nothing, so every
/// hook is a no-op.
pub(crate) struct NoEmit;

impl DisciplineDriver for NoEmit {
    fn on_spill(&mut self, _base_slot: FrameSlot, _count: usize) {}
    fn on_fill(&mut self, _base_slot: FrameSlot, _types: &[ValueType]) {}
    fn on_drop_cache(&mut self, _slot: CellId) {}
    fn on_dealias_cache(&mut self, _slot: CellId, _ty: ValueType, _positions: &[usize]) {}
    fn on_call_boundary(&mut self) {}
    fn on_call_boundary_scalar(&mut self, _result: SsaValue) {}
}

/// Whether a cached `local.get` / `local.tee` result can alias the cached slot
/// instead of occupying its own dynamic-bank unit.
///
/// The one exception is a 64-bit local on a 32-bit GP bank: its cached copy is a
/// real linear pair, so the loaded value needs its own registers and cannot be
/// discounted against the resident cache.
#[inline]
pub(crate) fn cached_cell_get_can_source_alias(ty: ValueType, gp_unit_bytes: u8) -> bool {
    !(matches!(ty, ValueType::I64) && gp_unit_bytes == 4)
}

/// Dynamic-bank budget configuration for capacity clamping.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BankBudget {
    pub gp_unit_bytes: u8,
    pub gp_live_budget: u8,
    /// GP lanes outside `gp_live_budget` that lowering may always borrow.
    pub gp_scratch_reserve: u8,
    pub fp_live_budget: u8,
}

// --- The engine --------------------------------------------------------------

/// The typed operand window evolved by both passes.
///
/// Invariants: `type_stack.len() == stack_height`, `live_types` and
/// `live_aliases` are the top `stack_height - spill_depth` entries, and
/// `type_stack[spill_depth..] == live_types`.
#[derive(Clone, Debug, Default)]
pub(crate) struct Window {
    stack_height: u16,
    spill_depth: u16,
    type_stack: collections::Vec<ValueType>,
    live_types: collections::Vec<ValueType>,
    live_aliases: collections::Vec<Option<CellId>>,
}

impl Window {
    /// Reset this window while retaining its backing storage.
    pub(crate) fn reset_without_aliases(
        &mut self,
        stack_height: u16,
        spill_depth: u16,
        type_stack: &[ValueType],
        live_types: &[ValueType],
    ) {
        debug_assert_eq!(type_stack.len(), stack_height as usize);
        self.stack_height = stack_height;
        self.spill_depth = spill_depth;
        self.type_stack.clear();
        self.type_stack.extend_from_slice(type_stack);
        self.live_types.clear();
        self.live_types.extend_from_slice(live_types);
        self.live_aliases.clear();
        self.live_aliases.resize(live_types.len(), None);
    }

    #[inline]
    pub(crate) fn height(&self) -> u16 {
        self.stack_height
    }

    #[inline]
    pub(crate) fn spill_depth(&self) -> u16 {
        self.spill_depth
    }

    #[inline]
    pub(crate) fn live_types(&self) -> &[ValueType] {
        &self.live_types
    }

    #[inline]
    pub(crate) fn live_aliases(&self) -> &[Option<CellId>] {
        &self.live_aliases
    }

    /// Types of the spilled values in `[new_spill_depth, spill_depth)`, i.e. the
    /// values a fill down to `new_spill_depth` would restore, bottom-to-top.
    pub(crate) fn spilled_types_for_fill(&self, new_spill_depth: u16) -> &[ValueType] {
        let start = new_spill_depth as usize;
        let end = self.spill_depth as usize;
        if start >= end || start >= self.type_stack.len() {
            return &[];
        }
        let end = end.min(self.type_stack.len());
        &self.type_stack[start..end]
    }

    // -- Semantic core mutation (value identity handled by the caller) --------

    /// Pop the top live value's type/alias, lowering height by one.
    pub(crate) fn pop_core(&mut self) {
        self.live_types.pop();
        self.live_aliases.pop();
        self.type_stack.pop();
        self.stack_height = self.stack_height.saturating_sub(1);
        self.spill_depth = self.spill_depth.min(self.stack_height);
    }

    /// Consume the top `count` live values' types/aliases.
    pub(crate) fn consume_core(&mut self, count: usize) {
        let new_len = self.live_types.len().saturating_sub(count);
        self.live_types.truncate(new_len);
        self.live_aliases.truncate(new_len);
        self.stack_height = self.stack_height.saturating_sub(count as u16);
        self.type_stack.truncate(self.stack_height as usize);
        self.spill_depth = self.spill_depth.min(self.stack_height);
    }

    /// Push `types` results with matching `aliases` onto the live window.
    pub(crate) fn push_core(&mut self, types: &[ValueType], aliases: &[Option<CellId>]) {
        debug_assert_eq!(types.len(), aliases.len());
        self.stack_height = self.stack_height.saturating_add(types.len() as u16);
        self.type_stack.extend_from_slice(types);
        self.live_types.extend_from_slice(types);
        self.live_aliases.extend_from_slice(aliases);
    }

    /// The type at absolute stack position `stack_index`, if any.
    #[inline]
    pub(crate) fn type_at_stack_index(&self, stack_index: u16) -> Option<ValueType> {
        self.type_stack.get(stack_index as usize).copied()
    }

    /// The frame slot of the value at absolute stack position `stack_index`,
    /// which may be the position above the top.
    pub(crate) fn operand_slot(&self, frame: FrameLayoutPlan, stack_index: u16) -> FrameSlot {
        frame.operand_slot_above(&self.type_stack[..usize::from(stack_index)])
    }

    /// Position of `stack_index` within the live-value window, or `None` when it
    /// falls in the spilled prefix or above the top. The driver resolves the
    /// position to an actual SSA value.
    #[inline]
    pub(crate) fn live_position(&self, stack_index: u16) -> Option<usize> {
        if stack_index < self.spill_depth || stack_index >= self.stack_height {
            return None;
        }
        Some((stack_index - self.spill_depth) as usize)
    }

    /// A call consuming `consumed` operands and producing `produced` results
    /// that return in frame slots (nothing left live). `result_types` types the
    /// produced slots (padded with `i64` when short, matching the emit path).
    pub(crate) fn finish_call(
        &mut self,
        driver: &mut impl DisciplineDriver,
        consumed: u16,
        produced: u16,
        result_types: &[ValueType],
    ) {
        let base = self.stack_height.saturating_sub(consumed) as usize;
        self.type_stack.truncate(base);
        self.type_stack.extend_from_slice(result_types);
        debug_assert!(
            result_types.len() >= produced as usize,
            "finish_call: result_types.len()={} but produced={}",
            result_types.len(),
            produced,
        );
        for _ in result_types.len()..(produced as usize) {
            self.type_stack.push(ValueType::I64);
        }
        self.stack_height = base as u16 + produced;
        self.spill_depth = self.stack_height;
        self.live_types.clear();
        self.live_aliases.clear();
        driver.on_call_boundary();
    }

    /// A call consuming `consumed` operands and leaving exactly one live scalar
    /// `result` of type `result_ty`.
    pub(crate) fn finish_call_scalar(
        &mut self,
        driver: &mut impl DisciplineDriver,
        consumed: u16,
        result: SsaValue,
        result_ty: ValueType,
    ) {
        let base = self.stack_height.saturating_sub(consumed);
        self.type_stack.truncate(base as usize);
        self.type_stack.push(result_ty);
        self.stack_height = base.saturating_add(1);
        self.spill_depth = base;
        self.live_types.clear();
        self.live_aliases.clear();
        self.live_types.push(result_ty);
        self.live_aliases.push(None);
        driver.on_call_boundary_scalar(result);
    }

    // -- Discipline transitions ----------------------------------------------

    /// Fill so at least `operand_count` values are live, notifying the driver of
    /// the restored values.
    pub(crate) fn fill(
        &mut self,
        driver: &mut impl DisciplineDriver,
        frame: FrameLayoutPlan,
        operand_count: u16,
    ) {
        let new_spill_depth = fill_target(self.stack_height, self.spill_depth, operand_count);
        if new_spill_depth >= self.spill_depth {
            return;
        }
        let start = new_spill_depth as usize;
        let end = (self.spill_depth as usize).min(self.type_stack.len());
        let fill_types = &self.type_stack[start..end];
        let base_slot = self.operand_slot(frame, new_spill_depth);
        driver.on_fill(base_slot, fill_types);
        let fill_len = fill_types.len();
        self.live_types.extend_from_slice(fill_types);
        self.live_types.rotate_right(fill_len);
        self.live_aliases
            .resize(self.live_aliases.len() + fill_len, None);
        self.live_aliases.rotate_right(fill_len);
        self.spill_depth = new_spill_depth;
    }

    /// Spill the bottom `count` live values, notifying the driver.
    pub(crate) fn spill(
        &mut self,
        driver: &mut impl DisciplineDriver,
        frame: FrameLayoutPlan,
        count: u16,
    ) {
        let count = (count as usize).min(self.live_types.len());
        if count == 0 {
            return;
        }
        let base_slot = self.operand_slot(frame, self.spill_depth);
        driver.on_spill(base_slot, count);
        self.live_types.drain(..count);
        self.live_aliases.drain(..count);
        self.spill_depth = self.spill_depth.saturating_add(count as u16);
    }

    /// Spill every live value.
    pub(crate) fn spill_all(&mut self, driver: &mut impl DisciplineDriver, frame: FrameLayoutPlan) {
        let count = spill_all_target(self.stack_height).saturating_sub(self.spill_depth);
        self.spill(driver, frame, count);
    }

    /// Spill every live value except the top `keep`.
    pub(crate) fn spill_except_top(
        &mut self,
        driver: &mut impl DisciplineDriver,
        frame: FrameLayoutPlan,
        keep: u16,
    ) {
        let target = spill_except_top_target(self.stack_height, self.spill_depth, keep);
        let count = target.saturating_sub(self.spill_depth);
        self.spill(driver, frame, count);
    }

    /// Convert every live snapshot of `slot` into a real transient before its
    /// cache lane is overwritten, when the bank budget has room.
    ///
    /// A cached `local.get` normally aliases the cache register at zero
    /// transient cost. That discount stops being valid when a later
    /// `local.set`/`local.tee` replaces the lane while an older snapshot is
    /// still live. Clearing the alias tags makes the engine charge those
    /// entries as real values, so machine lowering has a planned register for
    /// the one preserving copy the driver emits — the register-resident shape
    /// this code had before alias preservation existed, now budgeted. The top
    /// value is the store source; when it aliases the same slot the assignment
    /// is an identity and does not overwrite the lane.
    ///
    /// Returns false without changing anything when the de-aliased entries
    /// would not fit the budget; the caller must publish through the spill
    /// fallback instead.
    fn try_dealias_before_cache_overwrite(
        &mut self,
        driver: &mut impl DisciplineDriver,
        resident: &CellSet,
        cell_types: &[ValueType],
        budget: BankBudget,
        slot: CellId,
    ) -> bool {
        if self.live_aliases.last().copied().flatten() == Some(slot) {
            return true;
        }
        let positions: collections::Vec<usize> = self
            .live_aliases
            .iter()
            .enumerate()
            .filter_map(|(pos, alias)| (*alias == Some(slot)).then_some(pos))
            .collect();
        if positions.is_empty() {
            return true;
        }

        let ty = cell_types
            .get(slot.0 as usize)
            .copied()
            .unwrap_or(ValueType::I64);
        let (mut extra_gp, mut extra_fp) = (0usize, 0usize);
        if ty.is_fp() {
            extra_fp = positions.len();
        } else {
            extra_gp =
                gp_value_budget_units(ty, budget.gp_unit_bytes).saturating_mul(positions.len());
        }
        let (gp_live, fp_live) = self.effective_live_units(resident, budget.gp_unit_bytes);
        let (gp_cache, fp_cache) =
            count_cached_cell_budget_units(resident, cell_types, budget.gp_unit_bytes);
        if gp_live + gp_cache + extra_gp > budget.gp_live_budget as usize
            || fp_live + fp_cache + extra_fp > budget.fp_live_budget as usize
        {
            return false;
        }

        for &pos in &positions {
            self.live_aliases[pos] = None;
        }
        driver.on_dealias_cache(slot, ty, &positions);
        true
    }

    /// Publish every live snapshot of `slot` that would survive an overwrite
    /// of its cache lane — the budget-pressure fallback for
    /// [`Self::try_dealias_before_cache_overwrite`].
    ///
    /// Spill the live prefix through the last such snapshot so machine
    /// lowering never has to find an unplanned register to preserve it. The
    /// prefix is wider than the snapshots alone (the spill machinery is
    /// stack-shaped), which is why the register-preserving de-alias path is
    /// preferred whenever it fits.
    fn spill_aliases_before_cache_overwrite(
        &mut self,
        driver: &mut impl DisciplineDriver,
        frame: FrameLayoutPlan,
        slot: CellId,
    ) {
        if self.live_aliases.last().copied().flatten() == Some(slot) {
            return;
        }
        let Some(last_alias) = self
            .live_aliases
            .iter()
            .rposition(|alias| *alias == Some(slot))
        else {
            return;
        };
        self.spill(driver, frame, (last_alias + 1) as u16);
    }

    /// Reserve room for an op that consumes `operand_count` operands and pushes
    /// `result_types`: the extra GP/FP budget units the op needs beyond what the
    /// already-live operands cover, or that filling the operands demands.
    pub(crate) fn required_capacity(
        &self,
        operand_count: u16,
        result_units: (usize, usize),
        gp_unit_bytes: u8,
        resident_cache: &CellSet,
    ) -> (usize, usize) {
        let min_spill_depth = self.stack_height.saturating_sub(operand_count);
        let fill_types = self.spilled_types_for_fill(min_spill_depth);
        let (fill_gp, fill_fp) = count_live_bank_budget_units(fill_types, gp_unit_bytes);

        let already_live = self.live_types.len().min(operand_count as usize);
        let existing_start = self.live_types.len().saturating_sub(already_live);
        let mut existing_gp = 0usize;
        let mut existing_fp = 0usize;
        for (&ty, alias) in self.live_types[existing_start..]
            .iter()
            .zip(&self.live_aliases[existing_start..])
        {
            // Consuming a value that aliases a resident cache lane does not
            // free a transient lane for the result. Charging it as an ordinary
            // operand under-reserves by one and can overflow immediately after
            // an alias-heavy integer expression.
            if alias.is_some_and(|slot| resident_cache.contains(&slot)) {
                continue;
            }
            if ty.is_fp() {
                existing_fp += 1;
            } else {
                existing_gp += gp_value_budget_units(ty, gp_unit_bytes);
            }
        }
        let (result_gp, result_fp) = result_units;

        (
            fill_gp.max(result_gp.saturating_sub(existing_gp)),
            fill_fp.max(result_fp.saturating_sub(existing_fp)),
        )
    }

    /// Spill bottom transients (and, if none remain, evict the highest-numbered
    /// resident cached local) until the alias-discounted live window plus the
    /// resident cache fits the dynamic-bank budget, with room for an op that
    /// consumes `operand_count` operands and pushes `result_units`, and for the
    /// lanes `borrower` borrows beyond the reserve.
    ///
    /// Spilling may reach the op's own operands. Those are filled again before
    /// the op, so its need is measured anew after every step.
    ///
    /// The planner's lightweight measure pass never clamps, but it also never
    /// drives the engine — every engine consumer wants the clamp.
    pub(crate) fn ensure_capacity(
        &mut self,
        driver: &mut impl DisciplineDriver,
        frame: FrameLayoutPlan,
        resident: &mut CellSet,
        cell_types: &[ValueType],
        budget: BankBudget,
        operand_count: u16,
        result_units: (usize, usize),
        borrower: Option<&PrimitiveOpKind>,
    ) -> Result<(), WasmError> {
        let gp_reserve = usize::from(budget.gp_scratch_reserve);
        loop {
            let (extra_gp, extra_fp) =
                self.required_capacity(operand_count, result_units, budget.gp_unit_bytes, resident);
            let (gp_live, fp_live) = self.effective_live_units(resident, budget.gp_unit_bytes);
            let (gp_cache, fp_cache) =
                count_cached_cell_budget_units(resident, cell_types, budget.gp_unit_bytes);
            let gp_used = gp_live + gp_cache + extra_gp;
            // Few ops borrow beyond the reserve, so ask only when it matters.
            let borrowed = match borrower {
                Some(op)
                    if gp_used + MAX_BORROWED_GP_LANES
                        > gp_reserve + usize::from(budget.gp_live_budget) =>
                {
                    let operands = WindowOperands {
                        window: self,
                        resident,
                        first: self.stack_height.saturating_sub(operand_count),
                    };
                    borrowed_gp_lanes(op, &operands).saturating_sub(gp_reserve)
                }
                _ => 0,
            };
            if gp_used + borrowed <= budget.gp_live_budget as usize
                && fp_live + fp_cache + extra_fp <= budget.fp_live_budget as usize
            {
                return Ok(());
            }
            // Prefer spilling a transient over dropping a cache.
            if !self.live_types.is_empty() {
                self.spill(driver, frame, 1);
                continue;
            }
            // No transients to spill — drop the weakest cached local.
            if resident.is_empty() {
                return Err(WasmError::internal(
                    "discipline capacity: budget exceeded with nothing to evict",
                ));
            }
            let victim = *resident.iter().next_back().unwrap();
            resident.remove(&victim);
            driver.on_drop_cache(victim);
        }
    }

    /// Alias-discounted live budget: live entries whose alias tag is a resident
    /// cached local do not count against the dynamic bank.
    pub(crate) fn effective_live_units(
        &self,
        resident_cache: &CellSet,
        gp_unit_bytes: u8,
    ) -> (usize, usize) {
        let mut gp = 0usize;
        let mut fp = 0usize;
        for (ty, alias) in self.live_types.iter().zip(self.live_aliases.iter()) {
            if alias
                .and_then(|slot| resident_cache.contains(&slot).then_some(()))
                .is_some()
            {
                continue;
            }
            if ty.is_fp() {
                fp += 1;
            } else {
                gp += gp_value_budget_units(*ty, gp_unit_bytes);
            }
        }
        (gp, fp)
    }
}

/// The operands of the next op, the first at stack position `first`.
struct WindowOperands<'a> {
    window: &'a Window,
    resident: &'a CellSet,
    first: u16,
}

impl Operands for WindowOperands<'_> {
    fn address_stays(&self) -> bool {
        self.window
            .live_position(self.first)
            .and_then(|position| self.window.live_aliases[position])
            .is_some_and(|cell| self.resident.contains(&cell))
    }
}

/// GP/FP budget units held by a resident cached-local set.
pub(crate) fn count_cached_cell_budget_units(
    resident_cache: &CellSet,
    cell_types: &[ValueType],
    gp_unit_bytes: u8,
) -> (usize, usize) {
    let mut gp = 0usize;
    let mut fp = 0usize;
    for &slot in resident_cache {
        let ty = cell_types
            .get(slot.0 as usize)
            .copied()
            .unwrap_or(ValueType::I64);
        if ty.is_fp() {
            fp += 1;
        } else {
            gp += crate::vm::jit::middle::budget::gp_value_budget_units(ty, gp_unit_bytes);
        }
    }
    (gp, fp)
}

/// Apply one op's structural discipline in the rewriter's clamp-On sequence,
/// driven entirely through the engine. Both the rewriter (emit driver) and the
/// exact-simulation walker (measure driver) call THIS ONE function, so their
/// per-op fill/spill/capacity/eviction can never drift.
///
/// `unreachable` is skipped whole (no prefix, no trailing clamp), matching the
/// rewriter's early return. Every other op runs its structural action followed
/// by a trailing capacity clamp.
///
/// `declared_type` is the type decode recorded for the op's result. It is asked
/// for only when the op itself does not determine one, as for `global.get`.
pub(crate) fn apply_op_discipline<D: DisciplineDriver>(
    op: &SemanticOpKind,
    window: &mut Window,
    driver: &mut D,
    frame: FrameLayoutPlan,
    resident: &mut CellSet,
    cell_types: &[ValueType],
    budget: BankBudget,
    declared_type: impl FnOnce() -> Option<ValueType>,
) -> Result<(), WasmError> {
    if matches!(op, SemanticOpKind::Primitive(PrimitiveOpKind::Unreachable)) {
        return Ok(());
    }
    if let SemanticOpKind::LocalSet { idx } | SemanticOpKind::LocalTee { idx } = op {
        let slot = CellId(*idx);
        if resident.contains(&slot)
            && !window
                .try_dealias_before_cache_overwrite(driver, resident, cell_types, budget, slot)
        {
            window.spill_aliases_before_cache_overwrite(driver, frame, slot);
        }
    }
    match structural_action(op) {
        StructuralAction::None => {}
        StructuralAction::PrimitiveFill { pop, push } => {
            // Ensure capacity BEFORE filling (the fill must not be undone by a
            // subsequent spill), reserving room for the pushed results.
            let result_ty = match op {
                _ if push == 0 => None,
                SemanticOpKind::Primitive(PrimitiveOpKind::Select) => {
                    window.type_at_stack_index(window.height().saturating_sub(pop))
                }
                SemanticOpKind::Primitive(kind) => {
                    primitive_op::result_type(kind).or_else(declared_type)
                }
                SemanticOpKind::LocalGet { idx } | SemanticOpKind::LocalTee { idx } => {
                    cell_types.get(*idx as usize).copied()
                }
                _ => {
                    return Err(WasmError::internal(
                        "the type of an op's result is not known to the stack discipline",
                    ))
                }
            }
            .unwrap_or(ValueType::I64);
            let result_units = result_budget_units(result_ty, push, budget.gp_unit_bytes);
            let borrower = match op {
                SemanticOpKind::Primitive(kind) => Some(kind),
                _ => None,
            };
            window.ensure_capacity(
                driver,
                frame,
                resident,
                cell_types,
                budget,
                pop,
                result_units,
                borrower,
            )?;
            window.fill(driver, frame, pop);
            // The pre-fill check accounts for both restored operands and the
            // result values the operation will push.  The generic trailing
            // clamp below would only rescan the same live/cache sets with a
            // weaker `(0, 0)` reservation.
            return Ok(());
        }
        StructuralAction::FillCarriedSpillRest { carried, consumed } => {
            let carried_top = window.height().saturating_sub(consumed) as usize;
            let types = &window.type_stack[..carried_top];
            let keep = carried_in_lanes(types, carried, budget) + consumed;
            window.fill(driver, frame, keep);
            window.spill_except_top(driver, frame, keep);
        }
        StructuralAction::SpillAll => window.spill_all(driver, frame),
        // Publish live values below the top `params` call-arg suffix.
        StructuralAction::PrepareCall { params } => {
            window.spill_except_top(driver, frame, params);
        }
        StructuralAction::ReturnScalar => {
            window.fill(driver, frame, 1);
            window.spill_except_top(driver, frame, 1);
        }
        StructuralAction::ElsePlannerFill => {}
    }
    window.ensure_capacity(driver, frame, resident, cell_types, budget, 0, (0, 0), None)?;
    Ok(())
}

/// Budget units of `push` results of type `ty`.
fn result_budget_units(ty: ValueType, push: u16, gp_unit_bytes: u8) -> (usize, usize) {
    let count = push as usize;
    if ty.is_fp() {
        (0, count)
    } else {
        (gp_value_budget_units(ty, gp_unit_bytes) * count, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        apply_op_discipline, cached_cell_get_can_source_alias, BankBudget, DisciplineDriver, Window,
    };
    use crate::collections;
    use crate::value_type::ValueType;
    use crate::vm::jit::middle::cell::{CellId, CellSet};
    use crate::vm::jit::middle::frame::{plan_frame_layout, FrameSlot};
    use crate::vm::jit::middle::ssa_ir::ir::SsaValue;
    use crate::vm::jit::wasm::primitive_op::PrimitiveOpKind;
    use crate::vm::jit::wasm::semantic_ir::SemanticOpKind;

    #[derive(Default)]
    struct RecordingDriver {
        spills: collections::Vec<(FrameSlot, usize)>,
        dealiases: collections::Vec<(CellId, ValueType, collections::Vec<usize>)>,
    }

    impl DisciplineDriver for RecordingDriver {
        fn on_spill(&mut self, base_slot: FrameSlot, count: usize) {
            self.spills.push((base_slot, count));
        }

        fn on_fill(&mut self, _base_slot: FrameSlot, _types: &[ValueType]) {}

        fn on_drop_cache(&mut self, _slot: CellId) {}

        fn on_dealias_cache(&mut self, slot: CellId, ty: ValueType, positions: &[usize]) {
            self.dealiases.push((slot, ty, positions.to_vec().into()));
        }

        fn on_call_boundary(&mut self) {}

        fn on_call_boundary_scalar(&mut self, _result: SsaValue) {}
    }

    #[test]
    fn gp32_i64_cached_get_needs_real_linear_pair() {
        assert!(!cached_cell_get_can_source_alias(ValueType::I64, 4));
    }

    #[test]
    fn gp64_and_non_i64_cached_gets_can_source_alias() {
        assert!(cached_cell_get_can_source_alias(ValueType::I64, 8));
        assert!(cached_cell_get_can_source_alias(ValueType::I32, 4));
        assert!(cached_cell_get_can_source_alias(ValueType::F64, 4));
    }

    #[test]
    fn cached_alias_operand_does_not_pay_for_a_new_result_lane() {
        let slot = CellId(0);
        let resident = core::iter::once(slot).collect::<CellSet>();
        let window = Window {
            stack_height: 1,
            spill_depth: 0,
            type_stack: collections::vec![ValueType::I64],
            live_types: collections::vec![ValueType::I64],
            live_aliases: collections::vec![Some(slot)],
        };

        assert_eq!(window.required_capacity(1, (1, 0), 8, &resident), (1, 0));
        assert_eq!(
            window.required_capacity(1, (1, 0), 8, &CellSet::default()),
            (0, 0)
        );
    }

    #[test]
    fn cache_overwrite_spills_older_alias_snapshots_when_budget_is_full() {
        let slot0 = CellId(0);
        let slot1 = CellId(1);
        let mut resident = [slot0, slot1].into_iter().collect::<CellSet>();
        let frame = plan_frame_layout(2, 3, 0);
        let mut window = Window {
            stack_height: 3,
            spill_depth: 0,
            type_stack: collections::vec![ValueType::I32; 3],
            live_types: collections::vec![ValueType::I32; 3],
            live_aliases: collections::vec![None, Some(slot0), Some(slot1)],
        };
        let mut driver = RecordingDriver::default();

        apply_op_discipline(
            &SemanticOpKind::LocalSet { idx: slot0.0 },
            &mut window,
            &mut driver,
            frame,
            &mut resident,
            &[ValueType::I32, ValueType::I32],
            BankBudget {
                gp_unit_bytes: 8,
                gp_live_budget: 3,
                gp_scratch_reserve: 1,
                fp_live_budget: 0,
            },
            || None,
        )
        .expect("cache overwrite discipline");

        assert!(driver.dealiases.is_empty());
        assert_eq!(driver.spills, collections::vec![(frame.operand_slot(0), 2)]);
        assert_eq!(window.spill_depth(), 2);
        assert_eq!(window.live_aliases(), &[Some(slot1)]);
    }

    #[test]
    fn cache_overwrite_dealiases_snapshots_when_budget_has_room() {
        let slot0 = CellId(0);
        let slot1 = CellId(1);
        let mut resident = [slot0, slot1].into_iter().collect::<CellSet>();
        let frame = plan_frame_layout(2, 3, 0);
        let mut window = Window {
            stack_height: 3,
            spill_depth: 0,
            type_stack: collections::vec![ValueType::I32; 3],
            live_types: collections::vec![ValueType::I32; 3],
            live_aliases: collections::vec![None, Some(slot0), Some(slot1)],
        };
        let mut driver = RecordingDriver::default();

        apply_op_discipline(
            &SemanticOpKind::LocalSet { idx: slot0.0 },
            &mut window,
            &mut driver,
            frame,
            &mut resident,
            &[ValueType::I32, ValueType::I32],
            BankBudget {
                gp_unit_bytes: 8,
                gp_live_budget: 8,
                gp_scratch_reserve: 1,
                fp_live_budget: 0,
            },
            || None,
        )
        .expect("cache overwrite discipline");

        assert!(driver.spills.is_empty());
        assert_eq!(
            driver.dealiases,
            collections::vec![(slot0, ValueType::I32, collections::vec![1])]
        );
        assert_eq!(window.spill_depth(), 0);
        assert_eq!(window.live_aliases(), &[None, None, Some(slot1)]);
    }

    #[test]
    fn capacity_leaves_room_to_refill_operands_it_spilled() {
        // Both operands alias resident cells, and the bank is full of residents.
        let cells = [CellId(0), CellId(1), CellId(2)];
        let mut resident = cells.into_iter().collect::<CellSet>();
        let frame = plan_frame_layout(3, 2, 0);
        let mut window = Window {
            stack_height: 2,
            spill_depth: 0,
            type_stack: collections::vec![ValueType::F64; 2],
            live_types: collections::vec![ValueType::F64; 2],
            live_aliases: collections::vec![Some(cells[0]), Some(cells[1])],
        };
        let budget = BankBudget {
            gp_unit_bytes: 8,
            gp_live_budget: 0,
            gp_scratch_reserve: 1,
            fp_live_budget: 3,
        };

        apply_op_discipline(
            &SemanticOpKind::Primitive(PrimitiveOpKind::F64Add),
            &mut window,
            &mut RecordingDriver::default(),
            frame,
            &mut resident,
            &[ValueType::F64; 3],
            budget,
            || None,
        )
        .expect("primitive discipline");

        let (_, live) = window.effective_live_units(&resident, 8);
        let (_, cached) = super::count_cached_cell_budget_units(&resident, &[ValueType::F64; 3], 8);
        assert_eq!(window.live_types().len(), 2);
        assert!(live + cached <= 3, "{live} live and {cached} cached lanes");
    }

    #[test]
    fn typed_results_reserve_a_lane_in_their_own_bank() {
        // An FP bank full of residents; the op's opcode alone has no type.
        let global = PrimitiveOpKind::GlobalGet { idx: 0 };
        for (op, height) in [(global, 0u16), (PrimitiveOpKind::Select, 3)] {
            let cells = [CellId(0), CellId(1)];
            let mut resident = cells.into_iter().collect::<CellSet>();
            let mut window = Window::default();
            let stack = [ValueType::F64, ValueType::F64, ValueType::I32];
            let aliases = [Some(cells[0]), Some(cells[1]), None];
            window.push_core(&stack[..height as usize], &aliases[..height as usize]);

            apply_op_discipline(
                &SemanticOpKind::Primitive(op),
                &mut window,
                &mut RecordingDriver::default(),
                plan_frame_layout(2, 3, 0),
                &mut resident,
                &[ValueType::F64; 2],
                BankBudget {
                    gp_unit_bytes: 8,
                    gp_live_budget: 4,
                    gp_scratch_reserve: 1,
                    fp_live_budget: 2,
                },
                || Some(ValueType::F64),
            )
            .expect("typed result discipline");

            window.consume_core(height as usize);
            window.push_core(&[ValueType::F64], &[None]);
            let (_, live) = window.effective_live_units(&resident, 8);
            assert!(live + resident.iter().count() <= 2, "height {height}");
        }
    }

    #[test]
    fn identity_cache_set_keeps_same_slot_aliases_live() {
        let slot = CellId(0);
        let mut resident = [slot].into_iter().collect::<CellSet>();
        let frame = plan_frame_layout(1, 2, 0);
        let mut window = Window {
            stack_height: 2,
            spill_depth: 0,
            type_stack: collections::vec![ValueType::I32; 2],
            live_types: collections::vec![ValueType::I32; 2],
            live_aliases: collections::vec![Some(slot), Some(slot)],
        };
        let mut driver = RecordingDriver::default();

        apply_op_discipline(
            &SemanticOpKind::LocalSet { idx: slot.0 },
            &mut window,
            &mut driver,
            frame,
            &mut resident,
            &[ValueType::I32],
            BankBudget {
                gp_unit_bytes: 8,
                gp_live_budget: 1,
                gp_scratch_reserve: 1,
                fp_live_budget: 0,
            },
            || None,
        )
        .expect("identity cache set discipline");

        assert!(driver.spills.is_empty());
        assert_eq!(window.spill_depth(), 0);
        assert_eq!(window.live_aliases(), &[Some(slot), Some(slot)]);
    }
}
