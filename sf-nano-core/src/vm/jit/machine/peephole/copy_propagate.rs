//! Copy propagation pass.
//!
//! Tracks register aliases within a block and rewrites later uses to the
//! original source register. A linear copy of a linear value or of a cached
//! local is elided while its source stays unchanged. Writes to cached locals
//! and fixed registers are preserved, but their sources are still
//! canonicalized.

use crate::collections;

use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::machine::machine_ir::{
    self, MachineAddr, MachineArgSrc, MachineBlock, MachineBranchCond, MachineCallArgs,
    MachineCallLaneArg, MachineCallTarget, MachineConvertOp, MachineEdge, MachineInst,
    MachineInstKind, MachineMemWidth, MachineReg, MachineRegOwner, MachineResultSrc,
    MachineReturnValue, MachineStorageType, MachineTerminator, MachineValue,
};
use crate::vm::jit::machine::ownership::DynamicOwnershipTracker;

use super::helpers::{
    inst_uses_value, reg_live_after, terminator_uses_reg, written_memory, WrittenMemory,
};

/// One register that currently holds a copy: `(copy, source)`.
///
/// A source is resolved before it is recorded, and redefining it drops the
/// entry, so no source is ever itself a copy and one lookup resolves fully.
type Alias = (MachineReg, MachineReg);

/// Reusable scratch buffers for copy_propagate to avoid per-block allocation.
pub(super) struct CopyPropagateScratch {
    aliases: collections::Vec<Alias>,
    float_aliases: collections::Vec<Alias>,
    ownership: DynamicOwnershipTracker,
}

impl CopyPropagateScratch {
    pub(super) fn new(reg_count: usize) -> Self {
        Self {
            aliases: collections::Vec::new(),
            float_aliases: collections::Vec::new(),
            ownership: DynamicOwnershipTracker::new(reg_count),
        }
    }
}

pub(super) fn copy_propagate(
    block: &mut MachineBlock,
    config: BackendConfig,
    scratch: &mut CopyPropagateScratch,
) {
    let aliases = &mut scratch.aliases;
    let float_aliases = &mut scratch.float_aliases;
    let ownership = &mut scratch.ownership;
    aliases.clear();
    float_aliases.clear();
    ownership.reset_for_block(block, config);

    // Kept instructions are compacted to the front as the scan proceeds.
    let mut write = 0usize;
    for read in 0..block.ops.len() {
        if write != read {
            block.ops.swap(write, read);
        }
        let (done, later) = block.ops.split_at_mut(read + 1);
        let kind = &mut done[write].kind;

        if !aliases.is_empty() {
            rewrite_sources(kind, aliases);
        }
        if !float_aliases.is_empty() {
            rewrite_float_alias_sources(kind, float_aliases);
        }

        if is_alias_barrier(kind) {
            aliases.clear();
            float_aliases.clear();
            write += 1;
            continue;
        }

        if !aliases.is_empty() || !float_aliases.is_empty() {
            kind.for_each_defined_reg(|dst| {
                kill_alias(aliases, dst);
                kill_alias(float_aliases, dst);
            });
        }

        if let MachineInstKind::Move {
            owner: MachineRegOwner::LinearValue,
            ty: _,
            dst,
            src: MachineValue::Reg(src),
        } = *kind
        {
            if dst == src {
                continue;
            }
            // A linear copy of a linear value or of a cached local becomes
            // an alias of its source. A copy of a cached local is a
            // snapshot only if the local is rewritten while the copy is
            // still read, and `can_elide_reg_move` keeps every copy whose
            // source changes before its last read. Copies from fixed or
            // untracked registers stay explicit.
            if (ownership.is_linear_value_reg(src, config)
                || ownership.owner(src, config) == Some(MachineRegOwner::CachedCell))
                && machine_ir::same_reg_bank(dst, src, config)
                && can_elide_reg_move(later, &block.terminator, dst, src)
            {
                aliases.push((dst, src));
                continue;
            }
            if !machine_ir::is_fp_reg(dst, config) && machine_ir::is_fp_reg(src, config) {
                float_aliases.push((dst, src));
            }
        }

        ownership.apply_inst(kind, config);
        write += 1;
    }
    block.ops.truncate(write);

    if !aliases.is_empty() {
        rewrite_terminator_sources(&mut block.terminator, aliases);
    }
    if !float_aliases.is_empty() {
        if let MachineTerminator::ReturnScalar { value } = &mut block.terminator {
            rewrite_return_value(value, float_aliases);
        }
    }
}

/// Whether no alias is carried past `kind`.
fn is_alias_barrier(kind: &MachineInstKind) -> bool {
    matches!(written_memory(kind), WrittenMemory::Anything)
}

/// Whether every read of `dst` in `later` and the terminator can read `src`.
fn can_elide_reg_move(
    later: &[MachineInst],
    terminator: &MachineTerminator,
    dst: MachineReg,
    src: MachineReg,
) -> bool {
    let mut source_stable = true;

    for (index, inst) in later.iter().enumerate() {
        if !source_stable && inst_uses_value(&inst.kind, dst) {
            return false;
        }
        let mut defines_dst = false;
        let mut defines_src = false;
        inst.kind.for_each_defined_reg(|reg| {
            defines_dst |= reg == dst;
            defines_src |= reg == src;
        });
        if defines_dst {
            return true;
        }
        if is_alias_barrier(&inst.kind) {
            // copy_propagate clears aliases at helper calls, so a move can only
            // disappear here if its destination is dead after the barrier.
            return !reg_live_after(&later[index + 1..], terminator, dst);
        }
        source_stable &= !defines_src;
    }

    if terminator_call_args_use_reg(terminator, dst) || call_success_args_use_reg(terminator, dst) {
        return false;
    }
    source_stable || !terminator_uses_reg(terminator, dst)
}

fn terminator_call_args_use_reg(terminator: &MachineTerminator, reg: MachineReg) -> bool {
    match terminator {
        MachineTerminator::Call { args, .. } | MachineTerminator::TailCall { args, .. } => {
            call_args_use_reg(args, reg)
        }
        _ => false,
    }
}

/// Backends emit no moves on a call's success edge: a value it carries must
/// already be in the register of its parameter, so no copy can stand in.
fn call_success_args_use_reg(terminator: &MachineTerminator, reg: MachineReg) -> bool {
    matches!(terminator, MachineTerminator::Call { success, .. }
        if success.args.contains(&MachineValue::Reg(reg)))
}

fn call_args_use_reg(args: &MachineCallArgs, reg: MachineReg) -> bool {
    args.lane_args.iter().any(|arg| match arg {
        MachineCallLaneArg::Gp { src, .. } | MachineCallLaneArg::Fp { src, .. } => {
            arg_src_uses_reg(src, reg)
        }
        MachineCallLaneArg::GpPair { src, .. } => {
            arg_src_uses_reg(&src.lo, reg) || arg_src_uses_reg(&src.hi, reg)
        }
    })
}

fn arg_src_uses_reg(src: &MachineArgSrc, reg: MachineReg) -> bool {
    matches!(src, MachineArgSrc::Reg(src_reg) if *src_reg == reg)
}

// --- Alias rewriting ---

fn rewrite_sources(kind: &mut MachineInstKind, aliases: &[Alias]) {
    match kind {
        MachineInstKind::Move { src, .. }
        | MachineInstKind::IntUnary { src, .. }
        | MachineInstKind::FloatUnary { src, .. }
        | MachineInstKind::Convert { src, .. }
        | MachineInstKind::ConvertFloatToI64Pair { src, .. }
        | MachineInstKind::ReinterpretF64ToI64Pair { src, .. } => rewrite_value(src, aliases),
        #[cfg(sf_has_simd)]
        MachineInstKind::V128FromRaw { raw: src, .. }
        | MachineInstKind::V128ToRaw { src, .. }
        | MachineInstKind::SimdUnary { src, .. }
        | MachineInstKind::SimdExtractLane { src, .. } => rewrite_value(src, aliases),
        MachineInstKind::ConvertI64PairToFloat { src_lo, src_hi, .. }
        | MachineInstKind::ReinterpretI64PairToF64 { src_lo, src_hi, .. } => {
            rewrite_value(src_lo, aliases);
            rewrite_value(src_hi, aliases);
        }
        MachineInstKind::FloatConst { .. } => {}
        #[cfg(sf_has_simd)]
        MachineInstKind::V128Const { .. } => {}
        MachineInstKind::Load { addr, .. } => rewrite_addr(addr, aliases),
        MachineInstKind::Store { addr, src, .. } => {
            rewrite_addr(addr, aliases);
            rewrite_value(src, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdLoad { addr, .. } => rewrite_addr(addr, aliases),
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdStore { addr, src, .. } => {
            rewrite_addr(addr, aliases);
            rewrite_value(src, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdLoadLane { addr, vector, .. } => {
            rewrite_addr(addr, aliases);
            rewrite_value(vector, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdStoreLane { addr, vector, .. } => {
            rewrite_addr(addr, aliases);
            rewrite_value(vector, aliases);
        }
        MachineInstKind::IndexedLoad { base, index, .. } => {
            *base = resolve_alias(*base, aliases);
            *index = resolve_alias(*index, aliases);
        }
        MachineInstKind::IndexedStore {
            base, index, src, ..
        } => {
            *base = resolve_alias(*base, aliases);
            *index = resolve_alias(*index, aliases);
            rewrite_value(src, aliases);
        }
        MachineInstKind::IntBinary { lhs, rhs, .. }
        | MachineInstKind::IntCompare { lhs, rhs, .. }
        | MachineInstKind::FloatBinary { lhs, rhs, .. }
        | MachineInstKind::FloatCompare { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdBinary { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdTernary { a, b, c, .. } => {
            rewrite_value(a, aliases);
            rewrite_value(b, aliases);
            rewrite_value(c, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdShift { vector, shift, .. } => {
            rewrite_value(vector, aliases);
            rewrite_value(shift, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdReplaceLane { vector, scalar, .. } => {
            rewrite_value(vector, aliases);
            rewrite_value(scalar, aliases);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdShuffle { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        MachineInstKind::Int64PairBinary {
            lhs_lo,
            lhs_hi,
            rhs_lo,
            rhs_hi,
            ..
        } => {
            rewrite_value(lhs_lo, aliases);
            rewrite_value(lhs_hi, aliases);
            rewrite_value(rhs_lo, aliases);
            rewrite_value(rhs_hi, aliases);
        }
        MachineInstKind::Int64PairDivRem {
            lhs_lo,
            lhs_hi,
            rhs_lo,
            rhs_hi,
            ..
        } => {
            rewrite_value(lhs_lo, aliases);
            rewrite_value(lhs_hi, aliases);
            rewrite_value(rhs_lo, aliases);
            rewrite_value(rhs_hi, aliases);
        }
        MachineInstKind::Int64PairUnary { src_lo, src_hi, .. } => {
            rewrite_value(src_lo, aliases);
            rewrite_value(src_hi, aliases);
        }
        MachineInstKind::Int64MulFromSignExt32 { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        MachineInstKind::Int64PairShift {
            lhs_lo,
            lhs_hi,
            rhs,
            ..
        } => {
            rewrite_value(lhs_lo, aliases);
            rewrite_value(lhs_hi, aliases);
            rewrite_value(rhs, aliases);
        }
        MachineInstKind::Int64PairCompare {
            lhs_lo,
            lhs_hi,
            rhs_lo,
            rhs_hi,
            ..
        } => {
            rewrite_value(lhs_lo, aliases);
            rewrite_value(lhs_hi, aliases);
            rewrite_value(rhs_lo, aliases);
            rewrite_value(rhs_hi, aliases);
        }
        MachineInstKind::Select {
            on_true,
            on_false,
            cond,
            ..
        } => {
            rewrite_value(on_true, aliases);
            rewrite_value(on_false, aliases);
            rewrite_value(cond, aliases);
        }
        MachineInstKind::BitfieldExtractU { src, .. } => {
            *src = resolve_alias(*src, aliases);
        }
        MachineInstKind::IntBinaryShifted { lhs, rhs, .. } => {
            *lhs = resolve_alias(*lhs, aliases);
            *rhs = resolve_alias(*rhs, aliases);
        }
        MachineInstKind::TestBits { src, mask, .. } => {
            *src = resolve_alias(*src, aliases);
            rewrite_value(mask, aliases);
        }
        MachineInstKind::TrapIf { cond, .. } => rewrite_branch_cond(cond, aliases),
        MachineInstKind::CallRuntime(_)
        | MachineInstKind::EhThrow { .. }
        | MachineInstKind::EhThrowRef { .. }
        | MachineInstKind::EhAllocExnRef { .. } => {}
        MachineInstKind::RefFunc { .. } => {}
        MachineInstKind::StructNew { fields, .. } => {
            for (value_lo, value_hi) in fields.iter_mut() {
                rewrite_value(value_lo, aliases);
                if let Some(value_hi) = value_hi {
                    rewrite_value(value_hi, aliases);
                }
            }
        }
        MachineInstKind::StructNewDefault { .. } => {}
        MachineInstKind::RefAsNonNull { src, .. }
        | MachineInstKind::RefAbsolutize { src, .. }
        | MachineInstKind::RefI31 { src, .. }
        | MachineInstKind::I31GetS { src, .. }
        | MachineInstKind::I31GetU { src, .. }
        | MachineInstKind::AnyConvertExtern { src, .. }
        | MachineInstKind::ExternConvertAny { src, .. }
        | MachineInstKind::RefTest { src, .. }
        | MachineInstKind::RefCast { src, .. }
        | MachineInstKind::StructGet { src, .. }
        | MachineInstKind::ArrayNewDefault { length: src, .. }
        | MachineInstKind::ArrayLen { src, .. } => {
            rewrite_value(src, aliases);
        }
        MachineInstKind::ArrayNew {
            init_lo,
            init_hi,
            length,
            ..
        } => {
            rewrite_value(init_lo, aliases);
            if let Some(init_hi) = init_hi {
                rewrite_value(init_hi, aliases);
            }
            rewrite_value(length, aliases);
        }
        MachineInstKind::ArrayNewFixed { elements, .. } => {
            for (value_lo, value_hi) in elements {
                rewrite_value(value_lo, aliases);
                if let Some(value_hi) = value_hi {
                    rewrite_value(value_hi, aliases);
                }
            }
        }
        MachineInstKind::ArrayNewData { src, len, .. }
        | MachineInstKind::ArrayNewElem { src, len, .. } => {
            rewrite_value(src, aliases);
            rewrite_value(len, aliases);
        }
        MachineInstKind::RefEq { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        MachineInstKind::ArrayGet { ref_src, index, .. } => {
            rewrite_value(ref_src, aliases);
            rewrite_value(index, aliases);
        }
        MachineInstKind::ArraySet {
            ref_src,
            index,
            value_lo,
            value_hi,
            ..
        } => {
            rewrite_value(ref_src, aliases);
            rewrite_value(index, aliases);
            rewrite_value(value_lo, aliases);
            if let Some(value_hi) = value_hi {
                rewrite_value(value_hi, aliases);
            }
        }
        MachineInstKind::ArrayFill {
            ref_src,
            index,
            value_lo,
            value_hi,
            len,
            ..
        } => {
            rewrite_value(ref_src, aliases);
            rewrite_value(index, aliases);
            rewrite_value(value_lo, aliases);
            if let Some(value_hi) = value_hi {
                rewrite_value(value_hi, aliases);
            }
            rewrite_value(len, aliases);
        }
        MachineInstKind::ArrayCopy {
            dst_ref,
            dst_index,
            src_ref,
            src_index,
            len,
            ..
        } => {
            rewrite_value(dst_ref, aliases);
            rewrite_value(dst_index, aliases);
            rewrite_value(src_ref, aliases);
            rewrite_value(src_index, aliases);
            rewrite_value(len, aliases);
        }
        MachineInstKind::ArrayInitData {
            ref_src,
            dst_index,
            src_index,
            len,
            ..
        }
        | MachineInstKind::ArrayInitElem {
            ref_src,
            dst_index,
            src_index,
            len,
            ..
        } => {
            rewrite_value(ref_src, aliases);
            rewrite_value(dst_index, aliases);
            rewrite_value(src_index, aliases);
            rewrite_value(len, aliases);
        }
        MachineInstKind::StructSet {
            ref_src,
            value_lo,
            value_hi,
            ..
        } => {
            rewrite_value(ref_src, aliases);
            rewrite_value(value_lo, aliases);
            if let Some(value_hi) = value_hi {
                rewrite_value(value_hi, aliases);
            }
        }
        MachineInstKind::MemoryGrow { delta, .. } => {
            rewrite_value(delta, aliases);
        }
        MachineInstKind::MemoryFill { dest, val, len, .. }
        | MachineInstKind::TableFill {
            start: dest,
            val,
            len,
            ..
        } => {
            rewrite_value(dest, aliases);
            rewrite_value(val, aliases);
            rewrite_value(len, aliases);
        }
        MachineInstKind::MemoryCopy { dest, src, len, .. }
        | MachineInstKind::MemoryInit { dest, src, len, .. }
        | MachineInstKind::TableCopy { dest, src, len, .. }
        | MachineInstKind::TableInit { dest, src, len, .. } => {
            rewrite_value(dest, aliases);
            rewrite_value(src, aliases);
            rewrite_value(len, aliases);
        }
        MachineInstKind::TableGrow {
            init_val, delta, ..
        } => {
            rewrite_value(init_val, aliases);
            rewrite_value(delta, aliases);
        }
        MachineInstKind::DataDrop { .. } | MachineInstKind::ElemDrop { .. } => {}
    }
}

fn rewrite_terminator_sources(term: &mut MachineTerminator, aliases: &[Alias]) {
    match term {
        MachineTerminator::Jump(edge) => rewrite_edge(edge, aliases),
        MachineTerminator::Branch {
            cond,
            then_edge,
            else_edge,
        } => {
            rewrite_branch_cond(cond, aliases);
            rewrite_edge(then_edge, aliases);
            rewrite_edge(else_edge, aliases);
        }
        MachineTerminator::JumpTable { index, entries, .. } => {
            rewrite_value(index, aliases);
            for edge in entries {
                rewrite_edge(edge, aliases);
            }
        }
        // `can_elide_reg_move` keeps every copy the arguments or the success
        // edge of a call reads.
        MachineTerminator::Call { target, .. } => rewrite_call_target(target, aliases),
        MachineTerminator::TailCall { target, args } => {
            rewrite_call_target(target, aliases);
            let _ = args;
        }
        MachineTerminator::Return | MachineTerminator::Trap { .. } => {}
        MachineTerminator::ReturnScalar { value } => rewrite_return_value(value, aliases),
    }
}

fn rewrite_call_target(target: &mut MachineCallTarget, aliases: &[Alias]) {
    if let MachineCallTarget::Indirect {
        callee_target,
        callee_entry,
    } = target
    {
        if let Some(callee_target) = callee_target {
            *callee_target = resolve_alias(*callee_target, aliases);
        }
        *callee_entry = resolve_alias(*callee_entry, aliases);
    }
}

fn rewrite_return_value(value: &mut MachineReturnValue, aliases: &[Alias]) {
    match value {
        MachineReturnValue::ScalarGp { src, .. } | MachineReturnValue::ScalarFp { src, .. } => {
            rewrite_result_src(src, aliases);
        }
        MachineReturnValue::ScalarGpPair { lo, hi } => {
            rewrite_result_src(lo, aliases);
            rewrite_result_src(hi, aliases);
        }
    }
}

fn rewrite_result_src(src: &mut MachineResultSrc, aliases: &[Alias]) {
    if let MachineResultSrc::Reg(reg) = src {
        *reg = resolve_alias(*reg, aliases);
    }
}

fn rewrite_float_alias_sources(kind: &mut MachineInstKind, aliases: &[Alias]) {
    match kind {
        MachineInstKind::FloatUnary { src, .. } => rewrite_value(src, aliases),
        MachineInstKind::FloatBinary { lhs, rhs, .. }
        | MachineInstKind::FloatCompare { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        MachineInstKind::Store {
            ty,
            width: width @ (MachineMemWidth::U32 | MachineMemWidth::U64),
            src: MachineValue::Reg(src),
            ..
        } => {
            let source = resolve_alias(*src, aliases);
            if source != *src {
                *src = source;
                *ty = match width {
                    MachineMemWidth::U32 => MachineStorageType::Fp32,
                    _ => MachineStorageType::Fp64,
                };
            }
        }
        MachineInstKind::Convert { op, src, .. } if convert_src_accepts_fp(*op) => {
            rewrite_value(src, aliases);
        }
        _ => {}
    }
}

fn rewrite_branch_cond(cond: &mut MachineBranchCond, aliases: &[Alias]) {
    match cond {
        MachineBranchCond::Value(value) => rewrite_value(value, aliases),
        MachineBranchCond::IntCompare { lhs, rhs, .. } => {
            rewrite_value(lhs, aliases);
            rewrite_value(rhs, aliases);
        }
        MachineBranchCond::TestBits { src, mask, .. } => {
            rewrite_value(src, aliases);
            rewrite_value(mask, aliases);
        }
    }
}

fn rewrite_edge(edge: &mut MachineEdge, aliases: &[Alias]) {
    for arg in &mut edge.args {
        rewrite_value(arg, aliases);
    }
}

fn rewrite_addr(addr: &mut MachineAddr, aliases: &[Alias]) {
    addr.base = resolve_alias(addr.base, aliases);
}

fn rewrite_value(value: &mut MachineValue, aliases: &[Alias]) {
    if let MachineValue::Reg(reg) = value {
        *reg = resolve_alias(*reg, aliases);
    }
}

fn convert_src_accepts_fp(op: MachineConvertOp) -> bool {
    matches!(
        op,
        MachineConvertOp::I32TruncF32S
            | MachineConvertOp::I32TruncF32U
            | MachineConvertOp::I32TruncF64S
            | MachineConvertOp::I32TruncF64U
            | MachineConvertOp::I64TruncF32S
            | MachineConvertOp::I64TruncF32U
            | MachineConvertOp::I64TruncF64S
            | MachineConvertOp::I64TruncF64U
            | MachineConvertOp::I32TruncSatF32S
            | MachineConvertOp::I32TruncSatF32U
            | MachineConvertOp::I32TruncSatF64S
            | MachineConvertOp::I32TruncSatF64U
            | MachineConvertOp::I64TruncSatF32S
            | MachineConvertOp::I64TruncSatF32U
            | MachineConvertOp::I64TruncSatF64S
            | MachineConvertOp::I64TruncSatF64U
            | MachineConvertOp::F32DemoteF64
            | MachineConvertOp::F64PromoteF32
            | MachineConvertOp::I32ReinterpretF32
            | MachineConvertOp::I64ReinterpretF64
    )
}

fn resolve_alias(reg: MachineReg, aliases: &[Alias]) -> MachineReg {
    aliases
        .iter()
        .find(|(copy, _)| *copy == reg)
        .map_or(reg, |(_, source)| *source)
}

fn kill_alias(aliases: &mut collections::Vec<Alias>, reg: MachineReg) {
    aliases.retain(|(copy, source)| *copy != reg && *source != reg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::{MachineBlockId, MachineBlockParam, MACHINE_FP_REG};

    #[test]
    fn store_of_reinterpreted_float_bits_becomes_a_float_store() {
        let config = BackendConfig::with_volatility(8, 2, 0, 1, 2, 0, 1, 1, false, 3);
        let (bits, float) = (MachineReg(4), MachineReg(config.first_fp_reg()));
        for (width, ty) in [
            (MachineMemWidth::U32, MachineStorageType::Fp32),
            (MachineMemWidth::U64, MachineStorageType::Fp64),
        ] {
            let addr = MachineAddr {
                base: MACHINE_FP_REG,
                offset: 8,
            };
            let store = |ty, src| MachineInst {
                kind: MachineInstKind::Store {
                    ty,
                    addr,
                    width,
                    src: MachineValue::Reg(src),
                },
            };
            let reinterpret = MachineInst {
                kind: MachineInstKind::Move {
                    owner: MachineRegOwner::LinearValue,
                    ty: MachineStorageType::GpWord,
                    dst: bits,
                    src: MachineValue::Reg(float),
                },
            };
            let mut block = MachineBlock {
                id: MachineBlockId(0),
                params: collections::vec![MachineBlockParam {
                    reg: float,
                    ty,
                    owner: MachineRegOwner::LinearValue,
                }],
                ops: collections::vec![reinterpret, store(MachineStorageType::GpWord, bits)],
                terminator: MachineTerminator::Return,
            };
            let mut scratch = CopyPropagateScratch::new(config.total_reg_count() as usize);
            copy_propagate(&mut block, config, &mut scratch);
            assert_eq!(block.ops.last(), Some(&store(ty, float)));
        }
    }
}
