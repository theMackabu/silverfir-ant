//! Shared helper functions for peephole optimization passes.

use core::ops::Range;

use crate::collections;

use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::machine::machine_ir::{
    is_fp_reg, is_gp_reg, MachineAddr, MachineArgSrc, MachineBlock, MachineBranchCond,
    MachineCallArgs, MachineCallLaneArg, MachineCallResults, MachineCallTarget, MachineConvertOp,
    MachineEdge, MachineInst, MachineInstKind, MachineIntUnaryOp, MachineMemWidth, MachineReg,
    MachineResultDst, MachineResultSrc, MachineReturnValue, MachineStorageType, MachineTerminator,
    MachineValue, MACHINE_CTX_REG, MACHINE_FP_REG,
};

// --- Instruction rewriting ---

/// `Vec::retain_mut` limited to the instructions in `range`.
pub(super) fn retain_mut_in(
    ops: &mut collections::Vec<MachineInst>,
    range: Range<usize>,
    mut keep: impl FnMut(&mut MachineInst) -> bool,
) {
    let mut write = range.start;
    for read in range.clone() {
        if keep(&mut ops[read]) {
            if write != read {
                ops.swap(write, read);
            }
            write += 1;
        }
    }
    ops.drain(write..range.end);
}

// --- Instruction analysis ---

/// Check if `kind` defines (writes to) `reg`.
pub(super) fn inst_defines(kind: &MachineInstKind, reg: MachineReg) -> bool {
    let mut defines = false;
    kind.for_each_defined_reg(|def| {
        if def == reg {
            defines = true;
        }
    });
    defines
}

/// Check if an instruction uses `reg` as a source operand.
pub(super) fn inst_uses_value(kind: &MachineInstKind, reg: MachineReg) -> bool {
    let mut found = false;
    visit_source_values(kind, |v| {
        if matches!(v, MachineValue::Reg(r) if *r == reg) {
            found = true;
        }
    });
    found
}

/// Count how many times `reg` appears as a source operand in `kind`.
pub(super) fn count_value_uses(kind: &MachineInstKind, reg: MachineReg) -> usize {
    let mut count = 0;
    visit_source_values(kind, |v| {
        if matches!(v, MachineValue::Reg(r) if *r == reg) {
            count += 1;
        }
    });
    count
}

/// Visit every register an instruction reads.
pub(crate) fn visit_inst_source_regs(kind: &MachineInstKind, mut f: impl FnMut(MachineReg)) {
    visit_source_values(kind, |value| visit_value_source_reg(value, &mut f));
}

/// Visit all source (read) values in an instruction.
pub(crate) fn visit_source_values(kind: &MachineInstKind, mut f: impl FnMut(&MachineValue)) {
    match kind {
        MachineInstKind::Move { src, .. } => f(src),
        MachineInstKind::FloatConst { .. } => {}
        #[cfg(sf_has_simd)]
        MachineInstKind::V128Const { .. } => {}
        MachineInstKind::Load { addr, .. } => {
            f(&MachineValue::Reg(addr.base));
        }
        MachineInstKind::Store { addr, src, .. } => {
            f(&MachineValue::Reg(addr.base));
            f(src);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdLoad { addr, .. } => {
            f(&MachineValue::Reg(addr.base));
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdStore { addr, src, .. } => {
            f(&MachineValue::Reg(addr.base));
            f(src);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdLoadLane { addr, vector, .. } => {
            f(&MachineValue::Reg(addr.base));
            f(vector);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdStoreLane { addr, vector, .. } => {
            f(&MachineValue::Reg(addr.base));
            f(vector);
        }
        MachineInstKind::IndexedLoad { base, index, .. } => {
            f(&MachineValue::Reg(*base));
            f(&MachineValue::Reg(*index));
        }
        MachineInstKind::IndexedStore {
            base, index, src, ..
        } => {
            f(&MachineValue::Reg(*base));
            f(&MachineValue::Reg(*index));
            f(src);
        }
        MachineInstKind::IntUnary { src, .. }
        | MachineInstKind::FloatUnary { src, .. }
        | MachineInstKind::Convert { src, .. } => f(src),
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdUnary { src, .. } | MachineInstKind::SimdExtractLane { src, .. } => {
            f(src)
        }
        MachineInstKind::IntBinary { lhs, rhs, .. }
        | MachineInstKind::IntCompare { lhs, rhs, .. }
        | MachineInstKind::FloatBinary { lhs, rhs, .. }
        | MachineInstKind::FloatCompare { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdBinary { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdTernary { a, b, c, .. } => {
            f(a);
            f(b);
            f(c);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdShift { vector, shift, .. } => {
            f(vector);
            f(shift);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdReplaceLane { vector, scalar, .. } => {
            f(vector);
            f(scalar);
        }
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdShuffle { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        MachineInstKind::Int64PairBinary {
            lhs_lo,
            lhs_hi,
            rhs_lo,
            rhs_hi,
            ..
        } => {
            f(lhs_lo);
            f(lhs_hi);
            f(rhs_lo);
            f(rhs_hi);
        }
        MachineInstKind::Int64PairUnary {
            op:
                MachineIntUnaryOp::Extend8S
                | MachineIntUnaryOp::Extend16S
                | MachineIntUnaryOp::Extend32S,
            src_lo,
            ..
        } => {
            f(src_lo);
        }
        MachineInstKind::Int64PairUnary { src_lo, src_hi, .. } => {
            f(src_lo);
            f(src_hi);
        }
        MachineInstKind::Int64PairDivRem {
            lhs_lo,
            lhs_hi,
            rhs_lo,
            rhs_hi,
            ..
        } => {
            f(lhs_lo);
            f(lhs_hi);
            f(rhs_lo);
            f(rhs_hi);
        }
        MachineInstKind::Int64PairShift {
            lhs_lo,
            lhs_hi,
            rhs,
            ..
        } => {
            f(lhs_lo);
            f(lhs_hi);
            f(rhs);
        }
        MachineInstKind::Int64MulFromSignExt32 { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        MachineInstKind::Int64PairCompare {
            lhs_lo,
            lhs_hi,
            rhs_lo,
            rhs_hi,
            ..
        } => {
            f(lhs_lo);
            f(lhs_hi);
            f(rhs_lo);
            f(rhs_hi);
        }
        MachineInstKind::ConvertI64PairToFloat { src_lo, src_hi, .. } => {
            f(src_lo);
            f(src_hi);
        }
        MachineInstKind::ConvertFloatToI64Pair { src, .. }
        | MachineInstKind::ReinterpretF64ToI64Pair { src, .. } => f(src),
        MachineInstKind::ReinterpretI64PairToF64 { src_lo, src_hi, .. } => {
            f(src_lo);
            f(src_hi);
        }
        MachineInstKind::Select {
            on_true,
            on_false,
            cond,
            ..
        } => {
            f(on_true);
            f(on_false);
            f(cond);
        }
        MachineInstKind::BitfieldExtractU { src, .. } => {
            f(&MachineValue::Reg(*src));
        }
        MachineInstKind::IntBinaryShifted { lhs, rhs, .. } => {
            f(&MachineValue::Reg(*lhs));
            f(&MachineValue::Reg(*rhs));
        }
        MachineInstKind::TestBits { src, mask, .. } => {
            f(&MachineValue::Reg(*src));
            f(mask);
        }
        MachineInstKind::TrapIf { cond, .. } => visit_branch_cond_values(cond, &mut f),
        MachineInstKind::CallRuntime(_)
        | MachineInstKind::EhThrow { .. }
        | MachineInstKind::EhThrowRef { .. }
        | MachineInstKind::EhAllocExnRef { .. } => {}
        MachineInstKind::RefFunc { .. } => {}
        MachineInstKind::StructNew { fields, .. } => {
            for (value_lo, value_hi) in fields {
                f(value_lo);
                if let Some(value_hi) = value_hi {
                    f(value_hi);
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
        | MachineInstKind::ArrayLen { src, .. } => f(src),
        MachineInstKind::ArrayNew {
            init_lo,
            init_hi,
            length,
            ..
        } => {
            f(init_lo);
            if let Some(init_hi) = init_hi {
                f(init_hi);
            }
            f(length);
        }
        MachineInstKind::ArrayNewFixed { elements, .. } => {
            for (value_lo, value_hi) in elements {
                f(value_lo);
                if let Some(value_hi) = value_hi {
                    f(value_hi);
                }
            }
        }
        MachineInstKind::ArrayNewData { src, len, .. }
        | MachineInstKind::ArrayNewElem { src, len, .. } => {
            f(src);
            f(len);
        }
        MachineInstKind::RefEq { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        MachineInstKind::ArrayGet { ref_src, index, .. } => {
            f(ref_src);
            f(index);
        }
        MachineInstKind::ArraySet {
            ref_src,
            index,
            value_lo,
            value_hi,
            ..
        } => {
            f(ref_src);
            f(index);
            f(value_lo);
            if let Some(value_hi) = value_hi {
                f(value_hi);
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
            f(ref_src);
            f(index);
            f(value_lo);
            if let Some(value_hi) = value_hi {
                f(value_hi);
            }
            f(len);
        }
        MachineInstKind::ArrayCopy {
            dst_ref,
            dst_index,
            src_ref,
            src_index,
            len,
            ..
        } => {
            f(dst_ref);
            f(dst_index);
            f(src_ref);
            f(src_index);
            f(len);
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
            f(ref_src);
            f(dst_index);
            f(src_index);
            f(len);
        }
        MachineInstKind::StructSet {
            ref_src,
            value_lo,
            value_hi,
            ..
        } => {
            f(ref_src);
            f(value_lo);
            if let Some(value_hi) = value_hi {
                f(value_hi);
            }
        }
        MachineInstKind::MemoryGrow { delta, .. } => {
            f(delta);
        }
        MachineInstKind::MemoryFill { dest, val, len, .. }
        | MachineInstKind::TableFill {
            start: dest,
            val,
            len,
            ..
        } => {
            f(dest);
            f(val);
            f(len);
        }
        MachineInstKind::MemoryCopy { dest, src, len, .. }
        | MachineInstKind::MemoryInit { dest, src, len, .. }
        | MachineInstKind::TableCopy { dest, src, len, .. }
        | MachineInstKind::TableInit { dest, src, len, .. } => {
            f(dest);
            f(src);
            f(len);
        }
        MachineInstKind::TableGrow {
            init_val, delta, ..
        } => {
            f(init_val);
            f(delta);
        }
        MachineInstKind::DataDrop { .. } | MachineInstKind::ElemDrop { .. } => {}
    }
}

pub(super) fn visit_branch_cond_values(cond: &MachineBranchCond, mut f: impl FnMut(&MachineValue)) {
    match cond {
        MachineBranchCond::Value(value) => f(value),
        MachineBranchCond::IntCompare { lhs, rhs, .. } => {
            f(lhs);
            f(rhs);
        }
        MachineBranchCond::TestBits { src, mask, .. } => {
            f(src);
            f(mask);
        }
    }
}

pub(super) fn value_is_reg(v: &MachineValue, reg: MachineReg) -> bool {
    matches!(v, MachineValue::Reg(r) if *r == reg)
}

/// Whether `kind` is known to leave alone every register it does not name and
/// every address it does not access itself. Calls and operations backed by a
/// runtime helper are not.
pub(super) fn touches_only_operands(kind: &MachineInstKind) -> bool {
    matches!(
        kind,
        MachineInstKind::Move { .. }
            | MachineInstKind::Load { .. }
            | MachineInstKind::Store { .. }
            | MachineInstKind::IndexedLoad { .. }
            | MachineInstKind::IndexedStore { .. }
            | MachineInstKind::IntUnary { .. }
            | MachineInstKind::IntBinary { .. }
            | MachineInstKind::IntCompare { .. }
            | MachineInstKind::IntBinaryShifted { .. }
            | MachineInstKind::BitfieldExtractU { .. }
            | MachineInstKind::TestBits { .. }
            | MachineInstKind::Select { .. }
            | MachineInstKind::TrapIf { .. }
            | MachineInstKind::Convert {
                op: MachineConvertOp::I64ExtendI32U
                    | MachineConvertOp::I64ExtendI32S
                    | MachineConvertOp::I32WrapI64,
                ..
            }
    )
}

// --- Register masks ---

/// The bit of `reg` in a register mask, or zero for a register past the 64th.
pub(super) fn reg_bit(reg: MachineReg) -> u64 {
    1u64.checked_shl(u32::from(reg.0)).unwrap_or(0)
}

/// Every register below 64 that `block` mentions, parameters included.
pub(super) fn block_register_mask(block: &MachineBlock) -> u64 {
    let mut mask = 0;
    let mut note = |reg| mask |= reg_bit(reg);
    for param in &block.params {
        note(param.reg);
    }
    for inst in &block.ops {
        inst.kind.for_each_defined_reg(&mut note);
        visit_inst_source_regs(&inst.kind, &mut note);
    }
    visit_terminator_source_regs(&block.terminator, &mut note);
    mask
}

// --- Liveness queries ---

/// How many instructions [`reg_live_after`] looks at. Without a limit, a block
/// of n instructions that each ask takes n * n steps.
const LIVE_SEARCH_LIMIT: usize = 1024;

/// Whether `reg` may be used by an instruction in `ops` or the terminator
/// before being redefined. The answer is yes if the search ends undecided.
pub(crate) fn reg_live_after(
    ops: &[MachineInst],
    term: &MachineTerminator,
    reg: MachineReg,
) -> bool {
    for inst in ops.iter().take(LIVE_SEARCH_LIMIT) {
        if inst_uses_value(&inst.kind, reg) {
            return true;
        }
        if inst_defines(&inst.kind, reg) {
            return false;
        }
    }
    ops.len() > LIVE_SEARCH_LIMIT || terminator_uses_reg(term, reg)
}

/// Check if a terminator reads from `reg`.
pub(crate) fn terminator_uses_reg(term: &MachineTerminator, reg: MachineReg) -> bool {
    let mut found = false;
    visit_terminator_source_regs(term, |source| {
        found |= source == reg;
    });
    found
}

/// Visit every register a terminator reads outside its CFG edge arguments.
///
/// Edge arguments carry values to successor parameters; they are dependencies
/// rather than direct uses for dead-parameter propagation.
pub(super) fn visit_terminator_non_edge_source_regs(
    term: &MachineTerminator,
    mut f: impl FnMut(MachineReg),
) {
    match term {
        MachineTerminator::Jump(_) => {}
        MachineTerminator::Branch { cond, .. } => {
            visit_branch_cond_source_regs(cond, &mut f);
        }
        MachineTerminator::JumpTable { index, .. } => {
            visit_value_source_reg(index, &mut f);
        }
        MachineTerminator::Call { target, args, .. }
        | MachineTerminator::TailCall { target, args } => {
            visit_call_target_source_regs(target, &mut f);
            visit_call_arg_source_regs(args, &mut f);
        }
        MachineTerminator::Return | MachineTerminator::Trap { .. } => {}
        MachineTerminator::ReturnScalar { value } => {
            visit_return_value_source_regs(value, &mut f);
        }
    }
}

/// Visit every register read by a terminator.
///
/// Call result destinations are definitions, not reads, even when they also
/// appear in the success edge's post-call arguments.
pub(crate) fn visit_terminator_source_regs(
    term: &MachineTerminator,
    mut f: impl FnMut(MachineReg),
) {
    match term {
        MachineTerminator::Jump(edge) => visit_edge_source_regs(edge, &mut f),
        MachineTerminator::Branch {
            cond,
            then_edge,
            else_edge,
        } => {
            visit_branch_cond_source_regs(cond, &mut f);
            visit_edge_source_regs(then_edge, &mut f);
            visit_edge_source_regs(else_edge, &mut f);
        }
        MachineTerminator::JumpTable { index, entries, .. } => {
            visit_value_source_reg(index, &mut f);
            for edge in entries {
                visit_edge_source_regs(edge, &mut f);
            }
        }
        MachineTerminator::Call {
            target,
            args,
            results,
            success,
            ..
        } => {
            visit_call_target_source_regs(target, &mut f);
            visit_call_arg_source_regs(args, &mut f);
            for value in &success.args {
                if let MachineValue::Reg(reg) = *value {
                    if !call_results_define_reg(results, reg) {
                        f(reg);
                    }
                }
            }
        }
        MachineTerminator::TailCall { target, args } => {
            visit_call_target_source_regs(target, &mut f);
            visit_call_arg_source_regs(args, &mut f);
        }
        MachineTerminator::Return | MachineTerminator::Trap { .. } => {}
        MachineTerminator::ReturnScalar { value } => {
            visit_return_value_source_regs(value, &mut f);
        }
    }
}

fn visit_call_target_source_regs(target: &MachineCallTarget, f: &mut impl FnMut(MachineReg)) {
    match target {
        MachineCallTarget::Direct(_) => {}
        MachineCallTarget::Indirect {
            callee_target,
            callee_entry,
        } => {
            if let Some(callee_target) = callee_target {
                f(*callee_target);
            }
            f(*callee_entry);
        }
    }
}

fn visit_call_arg_source_regs(args: &MachineCallArgs, f: &mut impl FnMut(MachineReg)) {
    for arg in &args.lane_args {
        match arg {
            MachineCallLaneArg::Gp { src, .. } | MachineCallLaneArg::Fp { src, .. } => {
                visit_arg_source_reg(src, f);
            }
            MachineCallLaneArg::GpPair { src, .. } => {
                visit_arg_source_reg(&src.lo, f);
                visit_arg_source_reg(&src.hi, f);
            }
        }
    }
}

fn visit_arg_source_reg(src: &MachineArgSrc, f: &mut impl FnMut(MachineReg)) {
    if let MachineArgSrc::Reg(reg) = *src {
        f(reg);
    }
}

fn visit_return_value_source_regs(value: &MachineReturnValue, f: &mut impl FnMut(MachineReg)) {
    match value {
        MachineReturnValue::ScalarGp { src, .. } | MachineReturnValue::ScalarFp { src, .. } => {
            visit_result_source_reg(src, f);
        }
        MachineReturnValue::ScalarGpPair { lo, hi } => {
            visit_result_source_reg(lo, f);
            visit_result_source_reg(hi, f);
        }
    }
}

fn visit_result_source_reg(src: &MachineResultSrc, f: &mut impl FnMut(MachineReg)) {
    if let MachineResultSrc::Reg(reg) = *src {
        f(reg);
    }
}

pub(crate) fn call_results_define_reg(results: &MachineCallResults, reg: MachineReg) -> bool {
    match results {
        MachineCallResults::None | MachineCallResults::FrameFallback { .. } => false,
        MachineCallResults::ScalarGp { dst, .. } | MachineCallResults::ScalarFp { dst, .. } => {
            result_dst_is_reg(*dst, reg)
        }
        MachineCallResults::ScalarGpPair { lo, hi } => {
            result_dst_is_reg(*lo, reg) || result_dst_is_reg(*hi, reg)
        }
    }
}

fn result_dst_is_reg(dst: MachineResultDst, reg: MachineReg) -> bool {
    matches!(dst, MachineResultDst::Reg(dst) if dst == reg)
}

fn visit_edge_source_regs(edge: &MachineEdge, f: &mut impl FnMut(MachineReg)) {
    for value in &edge.args {
        visit_value_source_reg(value, f);
    }
}

fn visit_branch_cond_source_regs(cond: &MachineBranchCond, f: &mut impl FnMut(MachineReg)) {
    visit_branch_cond_values(cond, |value| visit_value_source_reg(value, f));
}

fn visit_value_source_reg(value: &MachineValue, f: &mut impl FnMut(MachineReg)) {
    if let MachineValue::Reg(reg) = *value {
        f(reg);
    }
}

// --- Move rewrite support ---

pub(super) fn rewrite_move_storage_type(
    dst: MachineReg,
    src: MachineValue,
    ty: MachineStorageType,
    config: BackendConfig,
) -> Option<MachineStorageType> {
    if is_fp_reg(dst, config) != ty.is_fp() {
        return None;
    }
    move_rewrite_supported(dst, src, config).then_some(ty)
}

fn move_rewrite_supported(dst: MachineReg, src: MachineValue, config: BackendConfig) -> bool {
    match src {
        MachineValue::Reg(src_reg) => reg_move_rewrite_supported(dst, src_reg, config),
        MachineValue::ReservedReg(_) => false,
        MachineValue::Imm64(_) => is_gp_reg(dst, config),
    }
}

fn reg_move_rewrite_supported(dst: MachineReg, src: MachineReg, config: BackendConfig) -> bool {
    let dst_is_fp = is_fp_reg(dst, config);
    let src_is_fp = is_fp_reg(src, config);
    !dst_is_fp || src_is_fp
}

// --- Memory overlap ---

pub(super) fn addrs_overlap(
    lhs_addr: MachineAddr,
    lhs_width: MachineMemWidth,
    rhs_addr: MachineAddr,
    rhs_bytes: u32,
) -> bool {
    if lhs_addr.base != rhs_addr.base {
        return false;
    }

    let lhs_start = i64::from(lhs_addr.offset);
    let lhs_end = lhs_start + i64::from(lhs_width.bytes());
    let rhs_start = i64::from(rhs_addr.offset);
    let rhs_end = rhs_start + i64::from(rhs_bytes);

    lhs_start < rhs_end && rhs_start < lhs_end
}

/// True if `base` is a runtime-owned address space that a Wasm-visible store
/// (linear memory, table) can never write: the frame and the runtime context.
fn is_runtime_owned_base(base: MachineReg) -> bool {
    base == MACHINE_FP_REG || base == MACHINE_CTX_REG
}

/// Memory an instruction may write, apart from the registers it defines.
#[derive(Clone, Copy)]
pub(super) enum WrittenMemory {
    Nothing,
    Range {
        addr: MachineAddr,
        bytes: u32,
    },
    /// Some address outside the frame and the runtime context.
    Guest,
    Anything,
}

impl WrittenMemory {
    /// Whether the write may change the value at `addr`.
    pub(super) fn may_change(self, addr: MachineAddr, width: MachineMemWidth) -> bool {
        match self {
            Self::Nothing => false,
            Self::Range {
                addr: written,
                bytes,
            } => write_may_alias(addr, width, written, bytes),
            Self::Guest => unknown_store_may_alias(addr.base),
            Self::Anything => true,
        }
    }
}

/// What `kind` may write. There is no default arm: a new instruction has to be
/// put in one of these groups before a pass keeps a value across it.
pub(super) fn written_memory(kind: &MachineInstKind) -> WrittenMemory {
    match kind {
        MachineInstKind::Move { .. }
        | MachineInstKind::FloatConst { .. }
        | MachineInstKind::Load { .. }
        | MachineInstKind::IndexedLoad { .. }
        | MachineInstKind::IntUnary { .. }
        | MachineInstKind::IntBinary { .. }
        | MachineInstKind::Int64PairBinary { .. }
        | MachineInstKind::Int64PairDivRem { .. }
        | MachineInstKind::Int64PairUnary { .. }
        | MachineInstKind::Int64PairShift { .. }
        | MachineInstKind::Int64MulFromSignExt32 { .. }
        | MachineInstKind::IntCompare { .. }
        | MachineInstKind::BitfieldExtractU { .. }
        | MachineInstKind::IntBinaryShifted { .. }
        | MachineInstKind::TestBits { .. }
        | MachineInstKind::Int64PairCompare { .. }
        | MachineInstKind::ConvertI64PairToFloat { .. }
        | MachineInstKind::ConvertFloatToI64Pair { .. }
        | MachineInstKind::ReinterpretF64ToI64Pair { .. }
        | MachineInstKind::ReinterpretI64PairToF64 { .. }
        | MachineInstKind::FloatUnary { .. }
        | MachineInstKind::FloatBinary { .. }
        | MachineInstKind::FloatCompare { .. }
        | MachineInstKind::Convert { .. }
        | MachineInstKind::Select { .. }
        | MachineInstKind::TrapIf { .. } => WrittenMemory::Nothing,
        #[cfg(sf_has_simd)]
        MachineInstKind::V128Const { .. }
        | MachineInstKind::SimdUnary { .. }
        | MachineInstKind::SimdBinary { .. }
        | MachineInstKind::SimdTernary { .. }
        | MachineInstKind::SimdShift { .. }
        | MachineInstKind::SimdExtractLane { .. }
        | MachineInstKind::SimdReplaceLane { .. }
        | MachineInstKind::SimdShuffle { .. }
        | MachineInstKind::SimdLoad { .. }
        | MachineInstKind::SimdLoadLane { .. } => WrittenMemory::Nothing,
        MachineInstKind::Store { addr, width, .. } => WrittenMemory::Range {
            addr: *addr,
            bytes: width.bytes(),
        },
        // A lane store writes less; its opcode would say how much.
        #[cfg(sf_has_simd)]
        MachineInstKind::SimdStore { addr, .. } | MachineInstKind::SimdStoreLane { addr, .. } => {
            WrittenMemory::Range {
                addr: *addr,
                bytes: 16,
            }
        }
        MachineInstKind::IndexedStore { .. }
        | MachineInstKind::MemoryFill { .. }
        | MachineInstKind::MemoryCopy { .. }
        | MachineInstKind::MemoryInit { .. }
        | MachineInstKind::TableFill { .. }
        | MachineInstKind::TableCopy { .. }
        | MachineInstKind::TableInit { .. } => WrittenMemory::Guest,
        // Growing also moves a memory or table and rewrites the views of it
        // that the runtime context holds.
        MachineInstKind::CallRuntime(_)
        | MachineInstKind::EhThrow { .. }
        | MachineInstKind::EhThrowRef { .. }
        | MachineInstKind::EhAllocExnRef { .. }
        | MachineInstKind::MemoryGrow { .. }
        | MachineInstKind::DataDrop { .. }
        | MachineInstKind::TableGrow { .. }
        | MachineInstKind::ElemDrop { .. }
        | MachineInstKind::RefFunc { .. }
        | MachineInstKind::RefAbsolutize { .. }
        | MachineInstKind::RefAsNonNull { .. }
        | MachineInstKind::RefEq { .. }
        | MachineInstKind::RefI31 { .. }
        | MachineInstKind::I31GetS { .. }
        | MachineInstKind::I31GetU { .. }
        | MachineInstKind::AnyConvertExtern { .. }
        | MachineInstKind::ExternConvertAny { .. }
        | MachineInstKind::RefTest { .. }
        | MachineInstKind::RefCast { .. }
        | MachineInstKind::StructNew { .. }
        | MachineInstKind::StructNewDefault { .. }
        | MachineInstKind::StructGet { .. }
        | MachineInstKind::StructSet { .. }
        | MachineInstKind::ArrayNew { .. }
        | MachineInstKind::ArrayNewDefault { .. }
        | MachineInstKind::ArrayNewFixed { .. }
        | MachineInstKind::ArrayNewData { .. }
        | MachineInstKind::ArrayNewElem { .. }
        | MachineInstKind::ArrayGet { .. }
        | MachineInstKind::ArraySet { .. }
        | MachineInstKind::ArrayFill { .. }
        | MachineInstKind::ArrayCopy { .. }
        | MachineInstKind::ArrayInitData { .. }
        | MachineInstKind::ArrayInitElem { .. }
        | MachineInstKind::ArrayLen { .. } => WrittenMemory::Anything,
    }
}

/// Whether nothing kept from before `kind` can be relied on after it, as for a
/// runtime call.
pub(super) fn may_write_anything(kind: &MachineInstKind) -> bool {
    matches!(written_memory(kind), WrittenMemory::Anything)
}

/// Conservative may-alias between a tracked entry and a plain `Store`.
///
/// Same base register: precise range overlap. Different base registers: two
/// Wasm-side bases (e.g. the linear-memory base and a computed pointer into
/// it) can address the same bytes, so they conservatively alias; a
/// runtime-owned base on either side cannot alias the other.
pub(super) fn store_may_alias(
    entry_addr: MachineAddr,
    entry_width: MachineMemWidth,
    store_addr: MachineAddr,
    store_width: MachineMemWidth,
) -> bool {
    write_may_alias(entry_addr, entry_width, store_addr, store_width.bytes())
}

fn write_may_alias(
    entry_addr: MachineAddr,
    entry_width: MachineMemWidth,
    store_addr: MachineAddr,
    store_bytes: u32,
) -> bool {
    if entry_addr.base == store_addr.base {
        return addrs_overlap(entry_addr, entry_width, store_addr, store_bytes);
    }
    !is_runtime_owned_base(entry_addr.base) && !is_runtime_owned_base(store_addr.base)
}

/// Conservative may-alias between a tracked entry and a store whose target
/// range is unknown (indexed store, bulk-memory op, table write). Only
/// runtime-owned bases are provably out of reach.
pub(super) fn unknown_store_may_alias(entry_base: MachineReg) -> bool {
    !is_runtime_owned_base(entry_base)
}

// --- Tracker invalidation ---

pub(super) fn kill_tracked_stores_by_reg(
    tracked: &mut collections::Vec<super::TrackedStore>,
    reg: MachineReg,
) {
    tracked.retain(|entry| entry.addr.base != reg && !value_is_reg(&entry.src, reg));
}

pub(super) fn kill_tracked_loads_by_reg(
    tracked: &mut collections::Vec<super::TrackedLoad>,
    reg: MachineReg,
) {
    tracked.retain(|entry| entry.addr.base != reg && entry.reg != reg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::MachineBlockId;

    #[test]
    fn visits_call_sources_once_without_treating_results_as_reads() {
        let result = MachineReg(5);
        let survivor = MachineReg(6);
        let term = MachineTerminator::Call {
            target: MachineCallTarget::Indirect {
                callee_target: Some(MachineReg(2)),
                callee_entry: MachineReg(3),
            },
            frame_delta: 0,
            args: MachineCallArgs {
                frame_params: Default::default(),
                lane_args: collections::vec![MachineCallLaneArg::Gp {
                    param_index: 0,
                    lane: 0,
                    src: MachineArgSrc::Reg(MachineReg(4)),
                    ty: MachineStorageType::GpWord,
                }],
            },
            results: MachineCallResults::ScalarGp {
                dst: MachineResultDst::Reg(result),
                ty: MachineStorageType::GpWord,
            },
            success: MachineEdge {
                target: MachineBlockId(1),
                args: collections::vec![MachineValue::Reg(result), MachineValue::Reg(survivor)],
            },
            on_throw: None,
        };

        let mut sources = collections::Vec::new();
        visit_terminator_source_regs(&term, |reg| sources.push(reg));

        assert_eq!(
            sources,
            collections::vec![MachineReg(2), MachineReg(3), MachineReg(4), survivor]
        );
        assert!(!terminator_uses_reg(&term, result));
        assert!(terminator_uses_reg(&term, survivor));
    }
}
