//! Elide provably redundant index zero-extensions on indexed memory ops.
//!
//! `IndexedLoad`/`IndexedStore` with `MachineIndexExtend::ZeroExtend32`
//! obligate the backend to zero-extend the 32-bit index before use. On
//! backends where every 32-bit integer instruction already writes a
//! zero-extended destination (x86_64 r32 and AArch64 W-register writes clear
//! bits 63:32), an index that such an instruction defined is already clean,
//! and the backend can index with the register directly.
//!
//! Gated on `BackendConfig::gp32_defs_zero_extend`; backends whose 32-bit
//! ops sign-extend (riscv64) leave it off. AArch64 runs the analysis only in
//! blocks containing a non-zero-offset load or a non-zero-offset store that
//! cannot use the scaled imm12 form. Within an eligible block every safe
//! access is still relaxed, preserving mixed-offset instruction fusions;
//! zero-only blocks retain the backend-native UXTW form.
//!
//! The whole-program form works on one summary per block, which says where
//! the value in each register at the block's end came from:
//!
//! 1. Backward: find the block parameters whose value reaches an index.
//! 2. With `clean_i32_index_sources`, clean those values once where they
//!    enter the function or leave a frame slot, instead of at every access.
//! 3. Forward: prove which parameters are clean on every incoming edge.
//!
//! # Soundness
//!
//! This is part of the sandbox. An index with a dirty upper half addresses
//! memory outside the guard range, so an access may lose its extension only
//! if its index is clean on every execution.
//!
//! **Default.** Only [`def_origin`] calls a definition clean, and it lists
//! the instructions it trusts. Everything else is dirty: an instruction this
//! pass does not know, an argument, a call result, a register read before it
//! is written, whatever survives a runtime call, and every block no path from
//! the entry reaches. Forgetting a case costs an extension.
//!
//! **Along a path.** Take any execution that reaches a relaxed access, and
//! follow its index back through moves and block parameters to the
//! definition it came from. If a trusted instruction wrote it, it is clean,
//! and moves and edges copy the whole register. If it came from a source that
//! step 2 cleaned, the inserted move or the narrowed load is on that path.
//! Any other definition is dirty and step 3 would have kept the extension.
//!
//! **Loops.** Step 3 assumes a parameter clean until an edge shows otherwise,
//! then takes that fact back and revisits every block that used it. It stops
//! at an assignment in which each clean parameter has a clean argument on
//! every reachable incoming edge, whichever order it visited them in. Then
//! induct over the edges an execution takes: the entry block's clean
//! parameters are the ones step 2 cleans there, and each edge taken passes
//! clean values to clean parameters. A loop cannot justify itself, because
//! the edge that first enters it is one of those edges.
//!
//! **Later passes** must keep it true. Debug builds check that they did, with
//! [`proven_indexes_are_clean`] on the final MachineIR. They may
//! copy blocks, redirect edges to a copy and bind parameters with moves. They
//! must not change which value reaches an index: replacing a 32-bit load by the
//! register that was stored, for one, would bring a dirty value back.
//!
//! **Step 2** rewrites the register, so it needs the value to be an i32 and
//! not a 64-bit value sharing the register. `GpWord` holds an i32 or a
//! reference, and a value is only cleaned when it reaches an index without
//! passing through an operation; only an i32 can.

use crate::collections;
use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::machine::machine_ir::{
    MachineAddr, MachineBlock, MachineCallResults, MachineConvertOp, MachineEdge,
    MachineIndexExtend, MachineInst, MachineInstKind, MachineIntUnaryOp, MachineIntWidth,
    MachineLoadExtension, MachineMemWidth, MachineParamLoc, MachineProgram, MachineReg,
    MachineResultDst, MachineStorageType, MachineTerminator, MachineValue, MACHINE_FIXED_REG_COUNT,
    MACHINE_FP_REG,
};

use super::loop_graph::{block_index_for_id, visit_edges};

/// Where the value in a GP register came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Origin {
    /// Unknown upper half.
    Dirty,
    Clean,
    /// The value this block parameter had on entry.
    Param(u8),
    /// A 64-bit load of an i32 frame slot by this op, which a 32-bit load
    /// could replace.
    Reload(u32),
}

/// An access whose index is still a block parameter's entry value.
struct ParamIndex {
    block: u32,
    op: u32,
    param: u8,
}

/// Lane sets are `u64` masks. Registers beyond them count as dirty.
fn lane(reg: MachineReg, lanes: usize) -> Option<usize> {
    let lane = usize::from(reg.0);
    (lane < lanes).then_some(lane)
}

fn lane_count(config: BackendConfig) -> usize {
    usize::from(config.first_fp_reg()).min(u64::BITS as usize)
}

/// The destination of an instruction that leaves its upper half zero on a
/// `gp32_defs_zero_extend` backend, whatever its operands hold there:
///
/// - `IntBinary`, `IntBinaryShifted`, `BitfieldExtractU` at i32: the last
///   instruction emitted is a 32-bit one that writes the destination, also
///   when the operation is an identity on a value already in place.
/// - `IntUnary` at i32: likewise. `Extend32S` is missing because it emits
///   nothing in place.
/// - `IntCompare`, `TestBits`: a 0 or 1 set in a cleared register.
/// - `I32WrapI64`: a 32-bit register move, also in place.
/// - `Load`, `IndexedLoad` of at most 32 bits: the hardware zero-extends.
///   Sign-extending loads are missing because they fill all 64 bits.
///
/// `tests/i32_upper_half.rs` executes these on dirty operands.
fn def_zero_extends(kind: &MachineInstKind) -> Option<MachineReg> {
    match kind {
        MachineInstKind::IntBinary {
            width: MachineIntWidth::I32,
            dst,
            ..
        }
        | MachineInstKind::IntUnary {
            width: MachineIntWidth::I32,
            op:
                MachineIntUnaryOp::Clz
                | MachineIntUnaryOp::Ctz
                | MachineIntUnaryOp::Popcnt
                | MachineIntUnaryOp::Extend8S
                | MachineIntUnaryOp::Extend16S,
            dst,
            ..
        }
        | MachineInstKind::BitfieldExtractU {
            width: MachineIntWidth::I32,
            dst,
            ..
        }
        | MachineInstKind::IntBinaryShifted {
            width: MachineIntWidth::I32,
            dst,
            ..
        } => Some(*dst),
        MachineInstKind::IntCompare { dst, .. }
        | MachineInstKind::TestBits { dst, .. }
        | MachineInstKind::Convert {
            op: MachineConvertOp::I32WrapI64,
            dst,
            ..
        } => Some(*dst),
        MachineInstKind::Load {
            dst,
            width: MachineMemWidth::U8 | MachineMemWidth::U16 | MachineMemWidth::U32,
            extension: MachineLoadExtension::None | MachineLoadExtension::ZeroExtend,
            ..
        }
        | MachineInstKind::IndexedLoad {
            dst,
            width: MachineMemWidth::U8 | MachineMemWidth::U16 | MachineMemWidth::U32,
            extension: MachineLoadExtension::None | MachineLoadExtension::ZeroExtend,
            ..
        } => Some(*dst),
        _ => None,
    }
}

/// The origin an instruction gives its destination, if not `Dirty`.
fn def_origin(
    kind: &MachineInstKind,
    at: usize,
    origins: &[Origin],
    config: BackendConfig,
) -> Option<(MachineReg, Origin)> {
    if let Some(dst) = def_zero_extends(kind) {
        return Some((dst, Origin::Clean));
    }
    match *kind {
        MachineInstKind::Move {
            ty: MachineStorageType::GpWord | MachineStorageType::GpI64,
            dst,
            src,
            ..
        } => match src {
            // A full-width move preserves the upper half.
            MachineValue::Reg(src) => Some((dst, origins[lane(src, origins.len())?])),
            MachineValue::Imm64(value) if value <= u64::from(u32::MAX) => {
                Some((dst, Origin::Clean))
            }
            _ => None,
        },
        MachineInstKind::Load {
            ty: MachineStorageType::GpWord,
            dst,
            addr:
                MachineAddr {
                    base: MACHINE_FP_REG,
                    ..
                },
            width: MachineMemWidth::U64,
            ..
        } if config.clean_i32_index_sources => Some((dst, Origin::Reload(at as u32))),
        _ => None,
    }
}

fn narrow_reload(kind: &mut MachineInstKind) {
    if let MachineInstKind::Load {
        width, extension, ..
    } = kind
    {
        *width = MachineMemWidth::U32;
        *extension = MachineLoadExtension::ZeroExtend;
    }
}

fn zero_extend_index(kind: &mut MachineInstKind) -> Option<(MachineReg, &mut MachineIndexExtend)> {
    match kind {
        MachineInstKind::IndexedLoad {
            index,
            index_extend: index_extend @ MachineIndexExtend::ZeroExtend32,
            ..
        }
        | MachineInstKind::IndexedStore {
            index,
            index_extend: index_extend @ MachineIndexExtend::ZeroExtend32,
            ..
        } => Some((*index, index_extend)),
        _ => None,
    }
}

// Keep this predicate in lockstep with the immediate fast path in
// `arm64::inst::encode_load_imm12`. The profitability policy is enabled only
// by the ARM64 backend, while this shared pass must still compile for every
// backend.
fn arm64_store_offset_fits_imm12(offset: i32, width: MachineMemWidth) -> bool {
    if offset < 0 {
        return false;
    }
    let bytes = match width {
        MachineMemWidth::U8 => 1,
        MachineMemWidth::U16 => 2,
        MachineMemWidth::U32 => 4,
        MachineMemWidth::U64 => 8,
    };
    let offset = offset as u32;
    offset <= 4095 * bytes && offset % bytes == 0
}

/// Whether ARM64 gains from relaxing the block this access is in.
fn profits_from_relaxation(kind: &MachineInstKind) -> bool {
    match kind {
        MachineInstKind::IndexedLoad {
            index_extend: MachineIndexExtend::ZeroExtend32,
            offset,
            ..
        } => *offset != 0,
        MachineInstKind::IndexedStore {
            index_extend: MachineIndexExtend::ZeroExtend32,
            offset,
            width,
            ..
        } => *offset != 0 && !arm64_store_offset_fits_imm12(*offset, *width),
        _ => false,
    }
}

/// Each register's origin at the start of a block. `live_in` holds registers
/// to treat as parameters although the block does not declare them.
fn entry_origins(block: &MachineBlock, live_in: u64, lanes: usize) -> impl Iterator<Item = Origin> {
    let params = block
        .params
        .iter()
        .filter(|param| {
            matches!(
                param.ty,
                MachineStorageType::GpWord | MachineStorageType::GpI64
            )
        })
        .filter_map(|param| lane(param.reg, lanes))
        .fold(live_in, |params, lane| params | 1 << lane);
    (0..lanes).map(move |lane| {
        if params >> lane & 1 != 0 {
            Origin::Param(lane as u8)
        } else {
            Origin::Dirty
        }
    })
}

/// Relax the accesses whose index this block proves clean on its own, advance
/// `origins` from the start of the block to its end, and report
/// the accesses that index with a parameter.
fn trace_block(
    block: &mut MachineBlock,
    config: BackendConfig,
    origins: &mut [Origin],
    mut param_index: impl FnMut(usize, u8),
) {
    let lanes = origins.len();
    let relax = !config.relax_index_extends_in_profitable_blocks_only
        || block
            .ops
            .iter()
            .any(|inst| profits_from_relaxation(&inst.kind));

    for at in 0..block.ops.len() {
        let (earlier, rest) = block.ops.split_at_mut(at);
        let kind = &mut rest[0].kind;
        if let Some((index, extend)) = zero_extend_index(kind).filter(|_| relax) {
            if let Some(lane) = lane(index, lanes) {
                match origins[lane] {
                    Origin::Dirty => {}
                    Origin::Clean => *extend = MachineIndexExtend::ProvenClean,
                    Origin::Param(param) => param_index(at, param),
                    Origin::Reload(load) => {
                        *extend = MachineIndexExtend::ProvenClean;
                        narrow_reload(&mut earlier[load as usize].kind);
                        origins[lane] = Origin::Clean;
                    }
                }
            }
        }

        advance_origins(kind, at, origins, config);
    }
    end_origins(&block.terminator, origins);
}

/// Update `origins` for the definitions of the op at `at`.
fn advance_origins(
    kind: &MachineInstKind,
    at: usize,
    origins: &mut [Origin],
    config: BackendConfig,
) {
    // Runtime calls are semantically opaque here. Native backends preserve
    // live MachineIR values around them, but dropping every fact is the
    // safer contract for this address-specific optimization.
    if matches!(kind, MachineInstKind::CallRuntime(_)) {
        origins.fill(Origin::Dirty);
        return;
    }
    // The instructions `def_origin` knows define that one register.
    let known = def_origin(kind, at, origins, config);
    let lanes = origins.len();
    let mut define = |reg, origin| {
        if let Some(lane) = lane(reg, lanes) {
            origins[lane] = origin;
        }
    };
    match known {
        Some((dst, origin)) => define(dst, origin),
        None => kind.for_each_defined_reg(|reg| define(reg, Origin::Dirty)),
    }
}

/// Update `origins` for what the end of the block defines: a call writes its
/// results after every op.
fn end_origins(terminator: &MachineTerminator, origins: &mut [Origin]) {
    if let MachineTerminator::Call { results, .. } = terminator {
        for reg in call_result_regs(results).into_iter().flatten() {
            if let Some(lane) = lane(reg, origins.len()) {
                origins[lane] = Origin::Dirty;
            }
        }
    }
}

fn call_result_regs(results: &MachineCallResults) -> [Option<MachineReg>; 2] {
    let reg = |dst: MachineResultDst| match dst {
        MachineResultDst::Reg(reg) => Some(reg),
        MachineResultDst::FrameSlot(_) => None,
    };
    match *results {
        MachineCallResults::ScalarGp { dst, .. } | MachineCallResults::ScalarFp { dst, .. } => {
            [reg(dst), None]
        }
        MachineCallResults::ScalarGpPair { lo, hi } => [reg(lo), reg(hi)],
        MachineCallResults::None | MachineCallResults::FrameFallback { .. } => [None, None],
    }
}

/// The incoming edges of every block, as linked lists through `edges`.
struct Predecessors {
    /// Per block, one more than the index of its latest edge, or 0.
    heads: collections::Vec<u32>,
    edges: collections::Vec<IncomingEdge>,
}

#[derive(Clone, Copy)]
struct IncomingEdge {
    source: u32,
    /// Which of the source's edges this is, for [`edge_by_number`].
    number: u32,
    next: u32,
}

impl Predecessors {
    fn new(blocks: &[MachineBlock]) -> Self {
        let mut heads = collections::vec![0u32; blocks.len()];
        let mut edges = collections::Vec::with_capacity(blocks.len() * 2);
        for (source, block) in blocks.iter().enumerate() {
            let mut number = 0;
            visit_edges(&block.terminator, |edge| {
                if let Some(target) = block_index_for_id(blocks, edge.target) {
                    edges.push(IncomingEdge {
                        source: source as u32,
                        number,
                        next: heads[target],
                    });
                    heads[target] = edges.len() as u32;
                }
                number += 1;
            });
        }
        Self { heads, edges }
    }

    fn of(&self, block: usize) -> impl Iterator<Item = IncomingEdge> + '_ {
        let mut next = self.heads[block];
        core::iter::from_fn(move || {
            let edge = *self.edges.get(next.checked_sub(1)? as usize)?;
            next = edge.next;
            Some(edge)
        })
    }
}

fn edge_by_number(terminator: &MachineTerminator, number: u32) -> Option<&MachineEdge> {
    match (terminator, number) {
        (MachineTerminator::Jump(edge), 0) => Some(edge),
        (MachineTerminator::Branch { then_edge, .. }, 0) => Some(then_edge),
        (MachineTerminator::Branch { else_edge, .. }, 1) => Some(else_edge),
        (MachineTerminator::JumpTable { entries, .. }, _) => entries.get(number as usize),
        (MachineTerminator::Call { success, .. }, 0) => Some(success),
        (MachineTerminator::Call { on_throw, .. }, 1) => on_throw.as_deref(),
        _ => None,
    }
}

/// The edge arguments bound to the parameters in `wanted`.
fn wanted_args<'a>(
    target: &'a MachineBlock,
    edge: &'a MachineEdge,
    wanted: u64,
    lanes: usize,
) -> impl Iterator<Item = (usize, Option<&'a MachineValue>)> {
    target
        .params
        .iter()
        .take(if wanted == 0 { 0 } else { usize::MAX })
        .enumerate()
        .filter_map(move |(position, param)| {
            let lane = lane(param.reg, lanes).filter(|lane| wanted >> lane & 1 != 0)?;
            Some((lane, edge.args.get(position)))
        })
}

/// The registers in which the function's own one-word arguments arrive.
fn word_arg_lanes(args: &[MachineParamLoc], lanes: usize) -> u64 {
    args.iter().fold(0, |words, arg| match *arg {
        MachineParamLoc::GpArg {
            lane: arg,
            ty: MachineStorageType::GpWord,
            ..
        } => {
            let reg = MachineReg(MACHINE_FIXED_REG_COUNT + u16::from(arg));
            words | lane(reg, lanes).map_or(0, |lane| 1u64 << lane)
        }
        _ => words,
    })
}

/// Relax index extends using facts proven across the complete MachineIR CFG.
///
/// `args` says which registers the function's own arguments arrive in. They
/// are live into the entry block without being among its parameters.
pub(super) fn relax_index_extends_in_program(
    program: &mut MachineProgram,
    args: &[MachineParamLoc],
    config: BackendConfig,
) {
    let has_obligation = program
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.ops)
        .any(|inst| zero_extend_index(&mut inst.kind).is_some());
    let Some(entry) = block_index_for_id(&program.blocks, program.entry).filter(|_| has_obligation)
    else {
        return;
    };

    let blocks = &mut program.blocks;
    let lanes = lane_count(config);
    // One row of `lanes` per block.
    let mut origins = collections::Vec::with_capacity(lanes * blocks.len());
    let mut param_indexes = collections::Vec::new();
    let word_args = word_arg_lanes(args, lanes);
    // Per block, the parameters whose entry value reaches an index.
    let mut wanted = collections::vec![0u64; blocks.len()];
    for (index, block) in blocks.iter_mut().enumerate() {
        let live_in = if index == entry { word_args } else { 0 };
        origins.extend(entry_origins(block, live_in, lanes));
        let origins = &mut origins[index * lanes..];
        trace_block(block, config, origins, |op, param| {
            wanted[index] |= 1 << param;
            param_indexes.push(ParamIndex {
                block: index as u32,
                op: op as u32,
                param,
            });
        });
    }
    if param_indexes.is_empty() {
        return;
    }

    let predecessors = Predecessors::new(blocks);
    want_sources(blocks, &predecessors, &mut origins, &mut wanted, lanes);
    let cleaned = if config.clean_i32_index_sources {
        lanes_to_clean(blocks, entry, word_args, &predecessors, &wanted, lanes)
    } else {
        collections::vec![0; blocks.len()]
    };
    let clean = clean_params(blocks, entry, &origins, &wanted, &cleaned, lanes);

    for ParamIndex { block, op, param } in param_indexes {
        if clean[block as usize].is_some_and(|clean| clean >> param & 1 != 0) {
            let kind = &mut blocks[block as usize].ops[op as usize].kind;
            if let Some((_, extend)) = zero_extend_index(kind) {
                *extend = MachineIndexExtend::ProvenClean;
            }
        }
    }
    for (block, mut lanes) in blocks.iter_mut().zip(cleaned) {
        while lanes != 0 {
            let reg = MachineReg(lanes.trailing_zeros() as u16);
            lanes &= lanes - 1;
            block.ops.insert(
                0,
                MachineInst {
                    kind: MachineInstKind::Convert {
                        op: MachineConvertOp::I32WrapI64,
                        dst: reg,
                        src: MachineValue::Reg(reg),
                    },
                },
            );
        }
    }
}

/// Extend `wanted` backward over the CFG, narrowing the frame reloads it
/// arrives at.
fn want_sources(
    blocks: &mut [MachineBlock],
    predecessors: &Predecessors,
    origins: &mut [Origin],
    wanted: &mut [u64],
    lanes: usize,
) {
    let mut queued: collections::Vec<bool> = wanted.iter().map(|lanes| *lanes != 0).collect();
    let mut worklist: collections::Vec<usize> =
        (0..blocks.len()).filter(|index| queued[*index]).collect();
    let mut reloads = collections::Vec::new();
    while let Some(target) = worklist.pop() {
        queued[target] = false;
        for IncomingEdge { source, number, .. } in predecessors.of(target) {
            let source = source as usize;
            let Some(edge) = edge_by_number(&blocks[source].terminator, number) else {
                continue;
            };
            for (_, arg) in wanted_args(&blocks[target], edge, wanted[target], lanes) {
                let Some(MachineValue::Reg(reg)) = arg else {
                    continue;
                };
                let Some(lane) = lane(*reg, lanes) else {
                    continue;
                };
                match origins[source * lanes + lane] {
                    Origin::Param(param) => {
                        if wanted[source] >> param & 1 == 0 {
                            wanted[source] |= 1 << param;
                            if !queued[source] {
                                queued[source] = true;
                                worklist.push(source);
                            }
                        }
                    }
                    Origin::Reload(load) => {
                        origins[source * lanes + lane] = Origin::Clean;
                        reloads.push((source, load as usize));
                    }
                    Origin::Dirty | Origin::Clean => {}
                }
            }
        }
    }
    for (block, load) in reloads {
        narrow_reload(&mut blocks[block].ops[load].kind);
    }
}

/// Per block, the wanted parameters to clean on entry: those of the function
/// itself, and the result of the call that leads only to this block.
fn lanes_to_clean(
    blocks: &[MachineBlock],
    entry: usize,
    word_args: u64,
    predecessors: &Predecessors,
    wanted: &[u64],
    lanes: usize,
) -> collections::Vec<u64> {
    // Another type would lose its upper half.
    let is_word = |block: usize, lane: usize| {
        blocks[block]
            .params
            .iter()
            .any(|param| usize::from(param.reg.0) == lane && param.ty == MachineStorageType::GpWord)
    };
    let mut cleaned = collections::vec![0u64; blocks.len()];
    cleaned[entry] = wanted[entry] & word_args;
    for lane in 0..lanes {
        if wanted[entry] >> lane & 1 != 0 && is_word(entry, lane) {
            cleaned[entry] |= 1 << lane;
        }
    }
    for block in blocks {
        let MachineTerminator::Call {
            results, success, ..
        } = &block.terminator
        else {
            continue;
        };
        let Some(target) = block_index_for_id(blocks, success.target) else {
            continue;
        };
        if predecessors.of(target).count() != 1 {
            continue;
        }
        let results = call_result_regs(results);
        for (lane, arg) in wanted_args(&blocks[target], success, wanted[target], lanes) {
            if matches!(arg, Some(MachineValue::Reg(reg)) if results.contains(&Some(*reg)))
                && is_word(target, lane)
            {
                cleaned[target] |= 1 << lane;
            }
        }
    }
    cleaned
}

/// Per block, the wanted parameters that every path leaves clean, or `None`
/// if no path reaches the block.
fn clean_params(
    blocks: &[MachineBlock],
    entry: usize,
    origins: &[Origin],
    wanted: &[u64],
    cleaned: &[u64],
    lanes: usize,
) -> collections::Vec<Option<u64>> {
    // `None` is a block not reached yet. Facts only ever go from clean to
    // dirty, so each block is revisited at most once per lane.
    let mut states: collections::Vec<Option<u64>> = collections::vec![None; blocks.len()];
    let mut queued = collections::vec![false; blocks.len()];
    let mut worklist = collections::vec![entry];
    states[entry] = Some(cleaned[entry]);
    while let Some(source) = worklist.pop() {
        queued[source] = false;
        let clean = states[source].unwrap_or(0);
        visit_edges(&blocks[source].terminator, |edge| {
            let Some(target) = block_index_for_id(blocks, edge.target) else {
                return;
            };
            let mut state = states[target].unwrap_or(wanted[target]);
            for (param, arg) in wanted_args(&blocks[target], edge, wanted[target], lanes) {
                let clean_arg = match arg {
                    Some(MachineValue::Reg(reg)) => match lane(*reg, lanes) {
                        Some(lane) => match origins[source * lanes + lane] {
                            Origin::Clean => true,
                            Origin::Param(param) => clean >> param & 1 != 0,
                            Origin::Dirty | Origin::Reload(_) => false,
                        },
                        None => false,
                    },
                    Some(MachineValue::Imm64(value)) => *value <= u64::from(u32::MAX),
                    _ => false,
                };
                if !clean_arg {
                    state &= !(1 << param);
                }
            }
            state |= cleaned[target];
            if states[target] != Some(state) {
                states[target] = Some(state);
                if !queued[target] {
                    queued[target] = true;
                    worklist.push(target);
                }
            }
        });
    }
    states
}

/// Whether every index marked `ProvenClean` still is, judged from `program`
/// alone. The passes after this one must keep it so.
pub(super) fn proven_indexes_are_clean(
    program: &MachineProgram,
    args: &[MachineParamLoc],
    config: BackendConfig,
) -> bool {
    let blocks = &program.blocks;
    let Some(entry) = block_index_for_id(blocks, program.entry) else {
        return true;
    };
    let lanes = lane_count(config);
    let word_args = word_arg_lanes(args, lanes);
    let mut origins = collections::Vec::with_capacity(lanes * blocks.len());
    let mut params = collections::Vec::with_capacity(blocks.len());
    // Accesses not settled by their own block: they need this parameter of it
    // to be clean, or cannot be clean at all if the mask is empty.
    let mut open = collections::Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        let live_in = if index == entry { word_args } else { 0 };
        origins.extend(entry_origins(block, live_in, lanes));
        let origins = &mut origins[index * lanes..];
        params.push(
            (0..lanes)
                .filter(|lane| matches!(origins[*lane], Origin::Param(_)))
                .fold(0u64, |params, lane| params | 1 << lane),
        );
        for (at, inst) in block.ops.iter().enumerate() {
            if let Some(reg) = proven_clean_index(&inst.kind) {
                match lane(reg, lanes).map(|lane| origins[lane]) {
                    Some(Origin::Clean) => {}
                    Some(Origin::Param(param)) => open.push((index, 1u64 << param)),
                    Some(Origin::Dirty | Origin::Reload(_)) | None => open.push((index, 0)),
                }
            }
            advance_origins(&inst.kind, at, origins, config);
        }
        end_origins(&block.terminator, origins);
    }
    if open.is_empty() {
        return true;
    }
    let cleaned = collections::vec![0; blocks.len()];
    let clean = clean_params(blocks, entry, &origins, &params, &cleaned, lanes);
    // An access that no path reaches makes no claim.
    open.iter()
        .all(|(block, param)| clean[*block].is_none_or(|clean| clean & param != 0))
}

fn proven_clean_index(kind: &MachineInstKind) -> Option<MachineReg> {
    match *kind {
        MachineInstKind::IndexedLoad {
            index,
            index_extend: MachineIndexExtend::ProvenClean,
            ..
        }
        | MachineInstKind::IndexedStore {
            index,
            index_extend: MachineIndexExtend::ProvenClean,
            ..
        } => Some(index),
        _ => None,
    }
}

/// Relax one block on its own, without predecessor facts.
pub(super) fn relax_index_extends_in_block(block: &mut MachineBlock, config: BackendConfig) {
    if block
        .ops
        .iter_mut()
        .any(|inst| zero_extend_index(&mut inst.kind).is_some())
    {
        let mut origins: collections::Vec<_> =
            entry_origins(block, 0, lane_count(config)).collect();
        trace_block(block, config, &mut origins, |_, _| {});
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collections;
    use crate::vm::jit::machine::machine_ir::{
        MachineBlockId, MachineBlockParam, MachineBranchCond, MachineCallArgs, MachineCallRuntime,
        MachineCallTarget, MachineConstId, MachineEdge, MachineFuncId, MachineIntBinaryOp,
        MachineRegOwner, MachineResultDst, MachineStorageType, MachineTerminator, MachineValue,
    };

    fn plain_policy() -> BackendConfig {
        BackendConfig::new(8, 16, 8, 3).with_gp32_zero_extending_defs()
    }

    fn arm64_policy() -> BackendConfig {
        plain_policy().with_profitable_block_index_extend_relaxation()
    }

    fn relax_index_extends(block: &mut MachineBlock) {
        relax_index_extends_in_block(block, plain_policy());
    }

    fn relax_index_extends_program(program: &mut MachineProgram) {
        relax_index_extends_in_program(program, &[], plain_policy());
    }

    fn block(ops: collections::Vec<MachineInst>) -> MachineBlock {
        MachineBlock {
            id: MachineBlockId(0),
            params: collections::Vec::new(),
            ops,
            terminator: MachineTerminator::Return,
        }
    }

    fn edge(target: u32, args: collections::Vec<MachineValue>) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args,
        }
    }

    fn cfg_block(
        id: u32,
        params: &[MachineReg],
        ops: collections::Vec<MachineInst>,
        terminator: MachineTerminator,
    ) -> MachineBlock {
        MachineBlock {
            id: MachineBlockId(id),
            params: params
                .iter()
                .copied()
                .map(MachineBlockParam::gp_word)
                .collect(),
            ops,
            terminator,
        }
    }

    fn program(blocks: collections::Vec<MachineBlock>) -> MachineProgram {
        MachineProgram {
            entry: MachineBlockId(0),
            fp_reg_init_widths: collections::Vec::new(),
            blocks,
        }
    }

    fn clean_cfg_chain(block_count: usize) -> MachineProgram {
        assert!(block_count >= 2);
        let mut blocks = collections::Vec::new();
        blocks.push(cfg_block(
            0,
            &[],
            collections::vec![add32(4, 4)],
            MachineTerminator::Jump(edge(1, collections::vec![MachineValue::Reg(MachineReg(4))])),
        ));
        for index in 1..block_count {
            let id = u32::try_from(index).expect("test block count fits u32");
            let last = index + 1 == block_count;
            blocks.push(cfg_block(
                id,
                &[MachineReg(5)],
                if last {
                    collections::vec![indexed_load(5)]
                } else {
                    collections::Vec::new()
                },
                if last {
                    MachineTerminator::Return
                } else {
                    MachineTerminator::Jump(edge(
                        id + 1,
                        collections::vec![MachineValue::Reg(MachineReg(5))],
                    ))
                },
            ));
        }
        program(blocks)
    }

    fn scrambled_diamond_loop_program() -> MachineProgram {
        // Physical storage deliberately differs from block-id / forward CFG
        // order, so an index-ordered LIFO worklist starts at unrelated tails.
        program(collections::vec![
            cfg_block(
                3,
                &[MachineReg(9)],
                collections::vec![indexed_load(9), add32(10, 9)],
                MachineTerminator::Jump(edge(
                    4,
                    collections::vec![MachineValue::Reg(MachineReg(10))],
                )),
            ),
            cfg_block(
                0,
                &[],
                collections::vec![add32(4, 4)],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(1, collections::vec![MachineValue::Reg(MachineReg(4))],),
                    else_edge: edge(2, collections::vec![MachineValue::Reg(MachineReg(4))],),
                },
            ),
            cfg_block(5, &[], collections::Vec::new(), MachineTerminator::Return),
            cfg_block(
                2,
                &[MachineReg(7)],
                collections::vec![add64(8, 7)],
                MachineTerminator::Jump(edge(
                    3,
                    collections::vec![MachineValue::Reg(MachineReg(8))],
                )),
            ),
            cfg_block(
                4,
                &[MachineReg(11)],
                collections::vec![indexed_load(11), add32(12, 11)],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(4, collections::vec![MachineValue::Reg(MachineReg(12))],),
                    else_edge: edge(5, collections::Vec::new()),
                },
            ),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![move_gp(6, 5)],
                MachineTerminator::Jump(edge(
                    3,
                    collections::vec![MachineValue::Reg(MachineReg(6))],
                )),
            ),
            cfg_block(
                6,
                &[MachineReg(13)],
                collections::vec![indexed_load(13)],
                MachineTerminator::Jump(edge(
                    6,
                    collections::vec![MachineValue::Reg(MachineReg(13))],
                )),
            ),
        ])
    }

    fn add32(dst: u16, lhs: u16) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IntBinary {
                width: MachineIntWidth::I32,
                op: MachineIntBinaryOp::Add,
                dst: MachineReg(dst),
                lhs: MachineValue::Reg(MachineReg(lhs)),
                rhs: MachineValue::Imm64(8),
            },
        }
    }

    fn add64(dst: u16, lhs: u16) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op: MachineIntBinaryOp::Add,
                dst: MachineReg(dst),
                lhs: MachineValue::Reg(MachineReg(lhs)),
                rhs: MachineValue::Imm64(8),
            },
        }
    }

    fn move_gp(dst: u16, src: u16) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::Move {
                owner: MachineRegOwner::LinearValue,
                ty: MachineStorageType::GpWord,
                dst: MachineReg(dst),
                src: MachineValue::Reg(MachineReg(src)),
            },
        }
    }

    fn extend32s_i32(dst: u16, src: u16) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IntUnary {
                width: MachineIntWidth::I32,
                op: MachineIntUnaryOp::Extend32S,
                dst: MachineReg(dst),
                src: MachineValue::Reg(MachineReg(src)),
            },
        }
    }

    fn indexed_load(index: u16) -> MachineInst {
        indexed_load_offset(index, 0)
    }

    fn indexed_load_offset(index: u16, offset: i32) -> MachineInst {
        indexed_load_offset_width(index, offset, MachineMemWidth::U32)
    }

    fn indexed_load_offset_width(index: u16, offset: i32, width: MachineMemWidth) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IndexedLoad {
                dst: MachineReg(9),
                base: MachineReg(2),
                index: MachineReg(index),
                index_extend: MachineIndexExtend::ZeroExtend32,
                offset,
                width,
                extension: MachineLoadExtension::None,
            },
        }
    }

    fn indexed_store_offset(index: u16, offset: i32) -> MachineInst {
        indexed_store_offset_width(index, offset, MachineMemWidth::U32)
    }

    fn indexed_store_offset_width(index: u16, offset: i32, width: MachineMemWidth) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IndexedStore {
                base: MachineReg(2),
                index: MachineReg(index),
                index_extend: MachineIndexExtend::ZeroExtend32,
                offset,
                width,
                src: MachineValue::Reg(MachineReg(9)),
            },
        }
    }

    fn extend_of(block: &MachineBlock, index: usize) -> MachineIndexExtend {
        match &block.ops[index].kind {
            MachineInstKind::IndexedLoad { index_extend, .. }
            | MachineInstKind::IndexedStore { index_extend, .. } => *index_extend,
            _ => panic!("not an indexed memory op"),
        }
    }

    fn store_addr_dummy() -> MachineInst {
        MachineInst {
            kind: MachineInstKind::Store {
                ty: MachineStorageType::GpWord,
                addr: MachineAddr {
                    base: MachineReg(2),
                    offset: 0,
                },
                width: MachineMemWidth::U64,
                src: MachineValue::Reg(MachineReg(9)),
            },
        }
    }

    fn reload(ty: MachineStorageType, dst: u16, base: MachineReg) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::Load {
                owner: MachineRegOwner::LinearValue,
                ty,
                dst: MachineReg(dst),
                addr: MachineAddr { base, offset: 16 },
                width: MachineMemWidth::U64,
                extension: MachineLoadExtension::None,
            },
        }
    }

    #[test]
    fn index_reload_narrows_once_and_stays_clean() {
        let narrow = plain_policy().with_clean_i32_index_sources();
        let word = MachineStorageType::GpWord;
        let mut b = block(collections::vec![
            reload(word, 4, MACHINE_FP_REG),
            indexed_load(4),
            indexed_store_offset(4, 8),
        ]);
        relax_index_extends_in_block(&mut b, narrow);
        assert!(matches!(
            b.ops[0].kind,
            MachineInstKind::Load {
                width: MachineMemWidth::U32,
                extension: MachineLoadExtension::ZeroExtend,
                ..
            }
        ));
        assert!(b.ops[1..]
            .iter_mut()
            .all(|inst| zero_extend_index(&mut inst.kind).is_none()));
    }

    #[test]
    fn keeps_reloads_that_do_not_prove_an_i32_index() {
        let narrow = plain_policy().with_clean_i32_index_sources();
        let (word, i64) = (MachineStorageType::GpWord, MachineStorageType::GpI64);
        let runtime_call = MachineInst {
            kind: MachineInstKind::CallRuntime(MachineCallRuntime {
                metadata: MachineConstId(0),
            }),
        };
        for (config, ops) in [
            // The flag is off.
            (
                plain_policy(),
                collections::vec![reload(word, 4, MACHINE_FP_REG), indexed_load(4)],
            ),
            // An i64 slot, and a load that is not from the frame.
            (
                narrow,
                collections::vec![reload(i64, 4, MACHINE_FP_REG), indexed_load(4)],
            ),
            (
                narrow,
                collections::vec![reload(word, 4, MachineReg(5)), indexed_load(4)],
            ),
            // A reload that never indexes memory may hold a reference.
            (
                narrow,
                collections::vec![reload(word, 4, MACHINE_FP_REG), indexed_load(6)],
            ),
            // The register no longer holds the slot.
            (
                narrow,
                collections::vec![
                    reload(word, 4, MACHINE_FP_REG),
                    reload(i64, 4, MACHINE_FP_REG),
                    indexed_load(4),
                ],
            ),
            (
                narrow,
                collections::vec![
                    reload(word, 4, MACHINE_FP_REG),
                    runtime_call,
                    indexed_load(4)
                ],
            ),
        ] {
            let mut b = block(ops.clone());
            relax_index_extends_in_block(&mut b, config);
            assert_eq!(b.ops, ops);
        }
    }

    #[test]
    fn relaxes_after_32bit_def() {
        let mut b = block(collections::vec![add32(5, 5), indexed_load(5)]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn keeps_extend_without_in_block_def() {
        let mut b = block(collections::vec![indexed_load(5)]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn keeps_extend_after_64bit_def() {
        let mut b = block(collections::vec![add64(5, 5), indexed_load(5)]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn redefinition_invalidates_cleanliness() {
        let mut b = block(collections::vec![add32(5, 5), add64(5, 5), indexed_load(5),]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 2), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn i32_extend32s_noop_does_not_establish_cleanliness() {
        let mut b = block(collections::vec![extend32s_i32(5, 5), indexed_load(5)]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn cleanliness_survives_unrelated_ops() {
        let mut b = block(collections::vec![
            add32(5, 5),
            store_addr_dummy(),
            indexed_load(5),
        ]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 2), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn clean_load_result_relaxes_following_index_use() {
        let mut b = block(collections::vec![indexed_load(5), {
            MachineInst {
                kind: MachineInstKind::IndexedLoad {
                    dst: MachineReg(10),
                    base: MachineReg(2),
                    index: MachineReg(9),
                    index_extend: MachineIndexExtend::ZeroExtend32,
                    offset: 0,
                    width: MachineMemWidth::U32,
                    extension: MachineLoadExtension::None,
                },
            }
        }]);
        relax_index_extends(&mut b);
        // First load's index has no in-block def; second indexes the
        // first's zero-extending U32 result.
        assert_eq!(extend_of(&b, 0), MachineIndexExtend::ZeroExtend32);
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn entry_block_param_is_unknown() {
        let entry = cfg_block(
            0,
            &[MachineReg(5)],
            collections::vec![indexed_load(5)],
            MachineTerminator::Return,
        );

        let mut p = program(collections::vec![entry]);
        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[0], 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn overwritten_param_is_dirty() {
        let mut b = cfg_block(
            0,
            &[MachineReg(5)],
            collections::vec![add64(5, 5), indexed_load(5)],
            MachineTerminator::Return,
        );

        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn relaxes_clean_block_parameter_across_edge() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(5, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(5))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(6)],
                collections::vec![indexed_load(6)],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn relaxes_local_and_cross_edge_indexes_together() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(5, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(5))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(6)],
                collections::vec![add32(7, 7), indexed_load(7), indexed_load(6)],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 1), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&p.blocks[1], 2), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn follows_a_parameter_through_a_move_chain() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(4, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(4))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![move_gp(6, 5), move_gp(7, 6), indexed_load(7)],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 2), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn scrambled_diamond_loop_relaxes_only_the_clean_loop() {
        let mut optimized = scrambled_diamond_loop_program();
        relax_index_extends_program(&mut optimized);
        let mixed_join =
            block_index_for_id(&optimized.blocks, MachineBlockId(3)).expect("mixed join exists");
        let clean_loop =
            block_index_for_id(&optimized.blocks, MachineBlockId(4)).expect("clean loop exists");
        let unreachable = block_index_for_id(&optimized.blocks, MachineBlockId(6))
            .expect("unreachable loop exists");
        assert_eq!(
            extend_of(&optimized.blocks[mixed_join], 0),
            MachineIndexExtend::ZeroExtend32
        );
        assert_eq!(
            extend_of(&optimized.blocks[clean_loop], 0),
            MachineIndexExtend::ProvenClean
        );
        assert_eq!(
            extend_of(&optimized.blocks[unreachable], 0),
            MachineIndexExtend::ZeroExtend32
        );
    }

    #[test]
    fn long_clean_chain_is_proved_to_its_end() {
        let mut p = clean_cfg_chain(1000);
        relax_index_extends_program(&mut p);
        assert_eq!(
            extend_of(p.blocks.last().expect("chain has a tail"), 0),
            MachineIndexExtend::ProvenClean
        );
    }

    fn cleaning_policy() -> BackendConfig {
        plain_policy().with_clean_i32_index_sources()
    }

    fn clean_move(reg: u16) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::Convert {
                op: MachineConvertOp::I32WrapI64,
                dst: MachineReg(reg),
                src: MachineValue::Reg(MachineReg(reg)),
            },
        }
    }

    fn regs(regs: &[u16]) -> collections::Vec<MachineValue> {
        regs.iter()
            .map(|reg| MachineValue::Reg(MachineReg(*reg)))
            .collect()
    }

    fn branch(then_edge: MachineEdge, else_edge: MachineEdge) -> MachineTerminator {
        MachineTerminator::Branch {
            cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
            then_edge,
            else_edge,
        }
    }

    #[test]
    fn function_parameter_is_cleaned_once_outside_its_loop() {
        // r5 indexes in the loop; r4 is only passed along.
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[MachineReg(4), MachineReg(5)],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(1, regs(&[4, 5]))),
            ),
            cfg_block(
                1,
                &[MachineReg(4), MachineReg(5)],
                collections::vec![indexed_load(5), add32(5, 5), indexed_load(5)],
                branch(edge(1, regs(&[4, 5])), edge(2, collections::Vec::new())),
            ),
            cfg_block(2, &[], collections::Vec::new(), MachineTerminator::Return),
        ]);
        relax_index_extends_in_program(&mut p, &[], cleaning_policy());
        assert_eq!(p.blocks[0].ops, collections::vec![clean_move(5)]);
        assert_eq!(p.blocks[1].ops.len(), 3);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&p.blocks[1], 2), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn parameters_that_never_index_or_are_not_words_are_left_alone() {
        let mut p = program(collections::vec![cfg_block(
            0,
            &[MachineReg(4), MachineReg(5)],
            collections::vec![add32(6, 4), indexed_load(6), indexed_load(5)],
            MachineTerminator::Return,
        )]);
        p.blocks[0].params[1].ty = MachineStorageType::GpI64;
        relax_index_extends_in_program(&mut p, &[], cleaning_policy());
        assert_eq!(p.blocks[0].ops.len(), 3);
        assert_eq!(extend_of(&p.blocks[0], 1), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&p.blocks[0], 2), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn undeclared_argument_is_cleaned_by_its_type() {
        // r4 and r5 are the first two argument registers.
        let arg = |lane, ty| MachineParamLoc::GpArg {
            slot: crate::vm::jit::middle::frame::FrameSlot(u16::from(lane)),
            param_index: u16::from(lane),
            lane,
            ty,
        };
        let mut p = program(collections::vec![cfg_block(
            0,
            &[],
            collections::vec![indexed_load(4), indexed_load(5)],
            MachineTerminator::Return,
        )]);
        relax_index_extends_in_program(
            &mut p,
            &[
                arg(0, MachineStorageType::GpWord),
                arg(1, MachineStorageType::GpI64),
            ],
            cleaning_policy(),
        );
        assert_eq!(p.blocks[0].ops[0], clean_move(4));
        assert_eq!(extend_of(&p.blocks[0], 1), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&p.blocks[0], 2), MachineIndexExtend::ZeroExtend32);
    }

    /// Block 0 calls into block 1 with the result in r4 and r5 surviving.
    fn call_block(success: MachineEdge) -> MachineBlock {
        cfg_block(
            0,
            &[],
            collections::Vec::new(),
            MachineTerminator::Call {
                target: MachineCallTarget::Direct(MachineFuncId(1)),
                frame_delta: 0,
                args: MachineCallArgs::default(),
                results: MachineCallResults::ScalarGp {
                    dst: MachineResultDst::Reg(MachineReg(4)),
                    ty: MachineStorageType::GpWord,
                },
                success,
                on_throw: None,
            },
        )
    }

    #[test]
    fn call_result_is_cleaned_where_the_call_returns() {
        let mut p = program(collections::vec![
            call_block(edge(1, regs(&[4, 5]))),
            cfg_block(
                1,
                &[MachineReg(6), MachineReg(7)],
                collections::vec![indexed_load(6), indexed_load(7)],
                MachineTerminator::Return,
            ),
        ]);
        relax_index_extends_in_program(&mut p, &[], cleaning_policy());
        assert_eq!(p.blocks[1].ops[0], clean_move(6));
        assert_eq!(extend_of(&p.blocks[1], 1), MachineIndexExtend::ProvenClean);
        // The survivor came from nowhere known.
        assert_eq!(extend_of(&p.blocks[1], 2), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn call_result_that_joins_another_path_stays_dirty() {
        let mut p = program(collections::vec![
            call_block(edge(1, regs(&[4]))),
            cfg_block(
                1,
                &[MachineReg(6)],
                collections::vec![indexed_load(6), add32(6, 6)],
                MachineTerminator::Jump(edge(1, regs(&[6]))),
            ),
        ]);
        let before = p.clone();
        relax_index_extends_in_program(&mut p, &[], cleaning_policy());
        assert_eq!(p, before);
    }

    #[test]
    fn reload_that_indexes_in_another_block_is_narrowed() {
        for (ty, narrowed) in [
            (MachineStorageType::GpWord, true),
            (MachineStorageType::GpI64, false),
        ] {
            let mut p = program(collections::vec![
                cfg_block(
                    0,
                    &[],
                    collections::vec![
                        reload(ty, 4, MACHINE_FP_REG),
                        reload(MachineStorageType::GpWord, 5, MACHINE_FP_REG),
                    ],
                    MachineTerminator::Jump(edge(1, regs(&[4, 5]))),
                ),
                cfg_block(
                    1,
                    &[MachineReg(6), MachineReg(7)],
                    collections::vec![indexed_load(6)],
                    MachineTerminator::Return,
                ),
            ]);
            let kept = p.blocks[0].ops[1].clone();
            relax_index_extends_in_program(&mut p, &[], cleaning_policy());
            assert_eq!(
                matches!(
                    p.blocks[0].ops[0].kind,
                    MachineInstKind::Load {
                        width: MachineMemWidth::U32,
                        ..
                    }
                ),
                narrowed
            );
            assert_eq!(
                extend_of(&p.blocks[1], 0) == MachineIndexExtend::ProvenClean,
                narrowed
            );
            assert_eq!(p.blocks[0].ops[1], kept);
        }
    }

    /// A function that indexes with its argument r4 in a loop, and with a value
    /// it stored and loaded back, after the pass has proved both clean.
    fn proven_program() -> MachineProgram {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[MachineReg(4), MachineReg(5)],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(1, regs(&[4, 5]))),
            ),
            cfg_block(
                1,
                &[MachineReg(4), MachineReg(5)],
                collections::vec![
                    MachineInst {
                        kind: MachineInstKind::IndexedStore {
                            base: MachineReg(2),
                            index: MachineReg(4),
                            index_extend: MachineIndexExtend::ZeroExtend32,
                            offset: 0,
                            width: MachineMemWidth::U32,
                            src: MachineValue::Reg(MachineReg(5)),
                        },
                    },
                    // Loads what was just stored into r9.
                    indexed_load(4),
                    indexed_load(9),
                ],
                branch(edge(1, regs(&[4, 5])), edge(2, collections::Vec::new())),
            ),
            cfg_block(2, &[], collections::Vec::new(), MachineTerminator::Return),
        ]);
        relax_index_extends_in_program(&mut p, &[], cleaning_policy());
        assert_eq!(p.blocks[0].ops, collections::vec![clean_move(4)]);
        for op in 0..3 {
            assert!(proven_clean_index(&p.blocks[1].ops[op].kind).is_some());
        }
        assert!(still_clean(&p));
        p
    }

    fn still_clean(program: &MachineProgram) -> bool {
        proven_indexes_are_clean(program, &[], cleaning_policy())
    }

    #[test]
    fn check_rejects_a_load_replaced_by_the_register_that_was_stored() {
        let mut p = proven_program();
        // The memory holds 32 bits of r5, but r5 itself is a dirty argument.
        p.blocks[1].ops[1] = move_gp(9, 5);
        assert!(!still_clean(&p));
        // Forwarding a register that is clean would have been fine.
        p.blocks[1].ops[1] = move_gp(9, 4);
        assert!(still_clean(&p));
    }

    #[test]
    fn check_rejects_a_lost_cleaning_move_and_a_new_dirty_edge() {
        let mut p = proven_program();
        p.blocks[0].ops.clear();
        assert!(!still_clean(&p));

        let mut p = proven_program();
        p.blocks[1].terminator = branch(edge(1, regs(&[5, 5])), edge(2, collections::Vec::new()));
        assert!(!still_clean(&p));

        let mut p = proven_program();
        p.blocks[1].ops.insert(1, add64(4, 4));
        assert!(!still_clean(&p));
    }

    #[test]
    fn check_accepts_exact_copies_and_ignores_unreachable_blocks() {
        // Unroll the loop once: 1 -> 3 -> 1.
        let mut p = proven_program();
        let mut copy = p.blocks[1].clone();
        copy.id = MachineBlockId(3);
        p.blocks.push(copy);
        p.blocks[1].terminator = branch(edge(3, regs(&[4, 5])), edge(2, collections::Vec::new()));
        assert!(still_clean(&p));

        // Not reached any more, and wrong if it were.
        p.blocks[1].terminator = MachineTerminator::Return;
        p.blocks[3].ops[1] = move_gp(9, 5);
        assert!(still_clean(&p));
    }

    #[test]
    fn mixed_predecessor_keeps_extend() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(5, 4)],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(1, collections::vec![MachineValue::Reg(MachineReg(5))],),
                    else_edge: edge(1, collections::vec![MachineValue::Reg(MachineReg(4))],),
                },
            ),
            cfg_block(
                1,
                &[MachineReg(6)],
                collections::vec![indexed_load(6)],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn clean_loop_parameter_reaches_greatest_fixed_point() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(4, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(4))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![indexed_load(5), add32(6, 5)],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(1, collections::vec![MachineValue::Reg(MachineReg(6))],),
                    else_edge: edge(2, collections::Vec::new()),
                },
            ),
            cfg_block(2, &[], collections::Vec::new(), MachineTerminator::Return,),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn dirty_loop_backedge_removes_tentative_cleanliness() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(4, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(4))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![indexed_load(5), add64(6, 5)],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(1, collections::vec![MachineValue::Reg(MachineReg(6))]),
                    else_edge: edge(2, collections::Vec::new()),
                },
            ),
            cfg_block(2, &[], collections::Vec::new(), MachineTerminator::Return),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn unknown_entry_fact_propagates_through_long_chain() {
        const BLOCK_COUNT: u32 = 256;
        let mut blocks = collections::Vec::new();
        blocks.push(cfg_block(
            0,
            &[MachineReg(4)],
            collections::Vec::new(),
            MachineTerminator::Jump(edge(1, collections::vec![MachineValue::Reg(MachineReg(4))])),
        ));
        for id in 1..BLOCK_COUNT {
            let last = id + 1 == BLOCK_COUNT;
            blocks.push(cfg_block(
                id,
                &[MachineReg(5)],
                if last {
                    collections::vec![indexed_load(5)]
                } else {
                    collections::Vec::new()
                },
                if last {
                    MachineTerminator::Return
                } else {
                    MachineTerminator::Jump(edge(
                        id + 1,
                        collections::vec![MachineValue::Reg(MachineReg(5))],
                    ))
                },
            ));
        }
        let mut p = program(blocks);

        relax_index_extends_program(&mut p);
        assert_eq!(
            extend_of(p.blocks.last().expect("long chain has a tail"), 0),
            MachineIndexExtend::ZeroExtend32
        );
    }

    #[test]
    fn call_result_is_unknown_but_clean_survivor_propagates() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(4, 4), add32(5, 5)],
                MachineTerminator::Call {
                    target: MachineCallTarget::Direct(MachineFuncId(1)),
                    frame_delta: 0,
                    args: MachineCallArgs::default(),
                    results: MachineCallResults::ScalarGp {
                        dst: MachineResultDst::Reg(MachineReg(4)),
                        ty: MachineStorageType::GpWord,
                    },
                    success: edge(
                        1,
                        collections::vec![
                            MachineValue::Reg(MachineReg(4)),
                            MachineValue::Reg(MachineReg(5)),
                        ],
                    ),
                    on_throw: None,
                },
            ),
            cfg_block(
                1,
                &[MachineReg(6), MachineReg(7)],
                collections::vec![indexed_load(6), indexed_load(7)],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ZeroExtend32);
        assert_eq!(extend_of(&p.blocks[1], 1), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn unreachable_cycle_cannot_self_prove_cleanliness() {
        let mut p = program(collections::vec![
            cfg_block(0, &[], collections::Vec::new(), MachineTerminator::Return,),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![indexed_load(5)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(5))],
                )),
            ),
        ]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn entry_self_backedge_does_not_prove_entry_argument() {
        let mut p = program(collections::vec![cfg_block(
            0,
            &[MachineReg(5)],
            collections::vec![indexed_load(5)],
            MachineTerminator::Jump(edge(0, collections::vec![MachineValue::Reg(MachineReg(5))],)),
        )]);

        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[0], 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn malformed_or_noncanonical_edge_values_stay_unknown() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::Vec::new(),
                MachineTerminator::JumpTable {
                    index: MachineValue::Imm64(0),
                    entries: collections::vec![
                        edge(1, collections::Vec::new()),
                        edge(
                            2,
                            collections::vec![MachineValue::ReservedReg(MachineReg(4))],
                        ),
                        edge(
                            3,
                            collections::vec![MachineValue::Imm64(u64::from(u32::MAX) + 1,)],
                        ),
                    ],
                    in_range: false,
                },
            ),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![indexed_load(5)],
                MachineTerminator::Return,
            ),
            cfg_block(
                2,
                &[MachineReg(6)],
                collections::vec![indexed_load(6)],
                MachineTerminator::Return,
            ),
            cfg_block(
                3,
                &[MachineReg(7)],
                collections::vec![indexed_load(7)],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_program(&mut p);
        for block in &p.blocks[1..] {
            assert_eq!(extend_of(block, 0), MachineIndexExtend::ZeroExtend32);
        }
    }

    #[test]
    fn runtime_call_clears_clean_facts() {
        let mut b = block(collections::vec![
            add32(5, 5),
            MachineInst {
                kind: MachineInstKind::CallRuntime(MachineCallRuntime {
                    metadata: MachineConstId(0),
                }),
            },
            indexed_load(5),
        ]);

        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 2), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn register_beyond_the_lane_masks_is_dirty() {
        let mut b = block(collections::vec![add32(130, 130), indexed_load(2)]);
        relax_index_extends(&mut b);
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ZeroExtend32);

        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(130, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(130))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(258)],
                collections::vec![indexed_load(258)],
                MachineTerminator::Return,
            ),
        ]);
        relax_index_extends_program(&mut p);
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn profitable_block_policy_relaxes_all_candidates_in_eligible_block() {
        let mut b = block(collections::vec![
            add32(5, 5),
            indexed_load_offset(5, 0),
            indexed_load_offset(5, 12),
            indexed_store_offset(5, 0),
            indexed_store_offset(5, -8),
        ]);

        relax_index_extends_in_block(&mut b, arm64_policy());
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&b, 2), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&b, 3), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&b, 4), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn profitable_block_policy_loads_trigger_for_every_width() {
        for width in [
            MachineMemWidth::U8,
            MachineMemWidth::U16,
            MachineMemWidth::U32,
            MachineMemWidth::U64,
        ] {
            let mut zero_offset = block(collections::vec![
                add32(5, 5),
                indexed_load_offset_width(5, 0, width),
            ]);
            relax_index_extends_in_block(&mut zero_offset, arm64_policy());
            assert_eq!(extend_of(&zero_offset, 1), MachineIndexExtend::ZeroExtend32);

            let mut nonzero_offset = block(collections::vec![
                add32(5, 5),
                indexed_load_offset_width(5, 1, width),
            ]);
            relax_index_extends_in_block(&mut nonzero_offset, arm64_policy());
            assert_eq!(
                extend_of(&nonzero_offset, 1),
                MachineIndexExtend::ProvenClean
            );
        }
    }

    #[test]
    fn profitable_block_policy_skips_zero_offset_store_only_block() {
        let mut b = block(collections::vec![add32(5, 5), indexed_store_offset(5, 0),]);

        relax_index_extends_in_block(&mut b, arm64_policy());
        assert_eq!(extend_of(&b, 1), MachineIndexExtend::ZeroExtend32);
    }

    #[test]
    fn profitable_block_policy_uses_arm64_store_imm12_boundaries() {
        for (width, bytes) in [
            (MachineMemWidth::U8, 1),
            (MachineMemWidth::U16, 2),
            (MachineMemWidth::U32, 4),
            (MachineMemWidth::U64, 8),
        ] {
            let max_imm12_offset = 4095 * bytes;
            let mut encodable = block(collections::vec![
                add32(5, 5),
                indexed_store_offset_width(5, max_imm12_offset, width),
            ]);
            relax_index_extends_in_block(&mut encodable, arm64_policy());
            assert_eq!(extend_of(&encodable, 1), MachineIndexExtend::ZeroExtend32);

            for unencodable_offset in [-bytes, max_imm12_offset + bytes] {
                let mut unencodable = block(collections::vec![
                    add32(5, 5),
                    indexed_store_offset_width(5, unencodable_offset, width),
                ]);
                relax_index_extends_in_block(&mut unencodable, arm64_policy());
                assert_eq!(extend_of(&unencodable, 1), MachineIndexExtend::ProvenClean);
            }

            if bytes > 1 {
                let mut misaligned = block(collections::vec![
                    add32(5, 5),
                    indexed_store_offset_width(5, max_imm12_offset - 1, width),
                ]);
                relax_index_extends_in_block(&mut misaligned, arm64_policy());
                assert_eq!(extend_of(&misaligned, 1), MachineIndexExtend::ProvenClean);
            }
        }
    }

    #[test]
    fn profitable_block_policy_relaxes_zero_offset_candidate_across_cfg() {
        let mut p = program(collections::vec![
            cfg_block(
                0,
                &[],
                collections::vec![add32(4, 4)],
                MachineTerminator::Jump(edge(
                    1,
                    collections::vec![MachineValue::Reg(MachineReg(4))],
                )),
            ),
            cfg_block(
                1,
                &[MachineReg(5)],
                collections::vec![indexed_load_offset(5, 0), indexed_load_offset(5, -8),],
                MachineTerminator::Return,
            ),
        ]);

        relax_index_extends_in_program(&mut p, &[], arm64_policy());
        assert_eq!(extend_of(&p.blocks[1], 0), MachineIndexExtend::ProvenClean);
        assert_eq!(extend_of(&p.blocks[1], 1), MachineIndexExtend::ProvenClean);
    }

    #[test]
    fn optimizer_gates_relaxation_on_gp32_zero_extending_config() {
        let make_program = || {
            program(collections::vec![cfg_block(
                0,
                &[],
                collections::vec![add32(5, 5), indexed_load(5)],
                MachineTerminator::Return,
            )])
        };

        let mut disabled = make_program();
        super::super::optimize(&mut disabled, &[], BackendConfig::new(8, 8, 0, 0));
        assert_eq!(
            extend_of(&disabled.blocks[0], 1),
            MachineIndexExtend::ZeroExtend32
        );

        let mut enabled = make_program();
        super::super::optimize(
            &mut enabled,
            &[],
            BackendConfig::new(8, 8, 0, 0).with_gp32_zero_extending_defs(),
        );
        assert_eq!(
            extend_of(&enabled.blocks[0], 1),
            MachineIndexExtend::ProvenClean
        );

        let mut profitable_blocks_only = make_program();
        super::super::optimize(
            &mut profitable_blocks_only,
            &[],
            BackendConfig::new(8, 8, 0, 0)
                .with_gp32_zero_extending_defs()
                .with_profitable_block_index_extend_relaxation(),
        );
        assert_eq!(
            extend_of(&profitable_blocks_only.blocks[0], 1),
            MachineIndexExtend::ZeroExtend32
        );
    }
}
