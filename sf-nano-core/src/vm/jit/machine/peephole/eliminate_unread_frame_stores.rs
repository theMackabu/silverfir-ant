//! Remove frame stores that no path reads.
//!
//! Forwarding hands a stored local to its loads through a register and leaves
//! the store behind. This backward liveness over frame words finds the stores
//! nothing can observe any more. The frame pointer is only ever the base of a
//! load or store (`validate_frame_pointer_discipline`), so no other access can
//! alias a frame word.
//!
//! Besides loads, a frame is read by the callee of a call, from `frame_delta`
//! up, and by operations not listed in [`leaves_frame_alone`], which are taken
//! to read all of it, as are returns through the frame. A trap or a return in
//! registers discards it. A throw caught in the same function is a plain branch,
//! and a call has an edge to the handler around it, so CFG edges cover both.
//!
//! References stay published in the frame, so a word that may hold one is
//! never removed.

use crate::collections;
use crate::vm::jit::machine::machine_ir::{
    MachineArgSrc, MachineBlock, MachineCallLaneArg, MachineInstKind, MachineResultSrc,
    MachineReturnValue, MachineStorageType, MachineTerminator, MACHINE_FP_REG,
};

use super::helpers::touches_only_operands;
use super::loop_graph::visit_edges;

/// A set of frame words. Words past the first 64 are not tracked and count as
/// read: hardly any function has that many, and one integer per set keeps the
/// pass cheap.
type Words = u64;
const EVERY_WORD: Words = Words::MAX;

/// The tracked words in `start..end`.
fn words(start: u32, end: u32) -> Words {
    let from = EVERY_WORD.checked_shl(start).unwrap_or(0);
    from & !EVERY_WORD.checked_shl(end).unwrap_or(0)
}

/// What one block does to the frame.
#[derive(Clone, Copy, Default)]
struct Flow {
    written: Words,
    /// Words read on some path from the start and from the end of the block.
    /// Both only grow while loops are settled.
    entry: Words,
    exit: Words,
}

/// A store dead unless its words turn out to be read after the block.
struct Candidate {
    block: usize,
    op: usize,
    stored: Words,
}

/// `blocks` are in id order. `holds_no_refs`: every value of the function is a
/// plain number.
pub(crate) fn eliminate_unread_frame_stores(
    blocks: &mut [MachineBlock],
    word_bytes: u8,
    holds_no_refs: bool,
) {
    let word_bytes = u32::from(word_bytes);
    let removable = |kind: &MachineInstKind| match kind {
        MachineInstKind::Store { ty, addr, .. } if addr.base == MACHINE_FP_REG => match ty {
            MachineStorageType::Fp32 | MachineStorageType::Fp64 => true,
            MachineStorageType::GpWord | MachineStorageType::GpI64 => holds_no_refs,
            MachineStorageType::V128 => false,
        },
        _ => false,
    };
    if !blocks
        .iter()
        .flat_map(|block| &block.ops)
        .any(|inst| removable(&inst.kind))
    {
        return;
    }

    let mut flow = collections::vec![Flow::default(); blocks.len()];
    let mut dead: collections::Vec<(usize, usize)> = collections::Vec::new();
    let mut candidates: collections::Vec<Candidate> = collections::Vec::new();
    let mut loops_back = collections::Vec::new();
    // Last block first, so that only edges back to an earlier or the same
    // block lead to one whose reads are not known yet.
    for (index, block) in blocks.iter().enumerate().rev() {
        let mut exit = 0;
        let mut is_latch = false;
        visit_edges(&block.terminator, |edge| {
            let target = edge.target.as_usize();
            is_latch |= target <= index;
            exit |= flow[target].entry;
        });
        if is_latch {
            loops_back.push(index);
        }
        let mut read = read_at_exit(&block.terminator, word_bytes);
        let mut written = 0;
        for (op, inst) in block.ops.iter().enumerate().rev() {
            let (addr, width) = match inst.kind {
                MachineInstKind::Load { addr, width, .. }
                | MachineInstKind::Store { addr, width, .. } => (addr, width),
                ref kind => {
                    if !leaves_frame_alone(kind) {
                        read = EVERY_WORD;
                    }
                    continue;
                }
            };
            if addr.base != MACHINE_FP_REG {
                continue;
            }
            // Negative offsets do not occur in the frame.
            let start = addr.offset as u32;
            let end = start + width.bytes();
            let accessed = words(start / word_bytes, end.div_ceil(word_bytes));
            if matches!(inst.kind, MachineInstKind::Load { .. }) {
                read |= accessed;
                continue;
            }
            if end > Words::BITS * word_bytes {
                continue;
            }
            if accessed & read == 0 && removable(&inst.kind) {
                if accessed & !written == 0 {
                    dead.push((index, op));
                } else if accessed & exit == 0 {
                    candidates.push(Candidate {
                        block: index,
                        op,
                        stored: accessed,
                    });
                }
            }
            // A store to part of a word leaves the rest readable.
            if start.is_multiple_of(word_bytes) && end.is_multiple_of(word_bytes) {
                read &= !accessed;
                written |= accessed;
            }
        }
        flow[index] = Flow {
            written,
            entry: read | exit & !written,
            exit,
        };
    }

    if !candidates.is_empty() {
        settle_loops(blocks, &loops_back, &mut flow);
        dead.extend(
            candidates
                .iter()
                .filter(|store| store.stored & flow[store.block].exit == 0)
                .map(|store| (store.block, store.op)),
        );
    }

    dead.sort_unstable();
    for in_block in dead.chunk_by(|a, b| a.0 == b.0) {
        let mut stores = in_block.iter().map(|&(_, op)| op).peekable();
        let mut op = 0;
        blocks[in_block[0].0].ops.retain(|_| {
            let drop = stores.next_if_eq(&op).is_some();
            op += 1;
            !drop
        });
    }
}

/// Carry reads around loops until every block has seen all of them.
fn settle_loops(blocks: &[MachineBlock], loops_back: &[usize], flow: &mut [Flow]) {
    // Not short-circuiting: every latch has to see the latest reads.
    while loops_back
        .iter()
        .fold(false, |grown, &index| grow(blocks, index, flow) | grown)
    {
        for index in (0..blocks.len()).rev() {
            grow(blocks, index, flow);
        }
    }
}

fn grow(blocks: &[MachineBlock], index: usize, flow: &mut [Flow]) -> bool {
    let mut exit = 0;
    visit_edges(&blocks[index].terminator, |edge| {
        exit |= flow[edge.target.as_usize()].entry;
    });
    let block = &mut flow[index];
    block.entry |= exit & !block.written;
    core::mem::replace(&mut block.exit, exit) != exit
}

/// The words the terminator itself, or what it transfers to, reads.
fn read_at_exit(terminator: &MachineTerminator, word_bytes: u32) -> Words {
    match terminator {
        MachineTerminator::Jump(_)
        | MachineTerminator::Branch { .. }
        | MachineTerminator::JumpTable { .. }
        | MachineTerminator::Trap { .. }
        | MachineTerminator::ReturnScalar {
            value:
                MachineReturnValue::ScalarGp {
                    src: MachineResultSrc::Reg(_),
                    ..
                }
                | MachineReturnValue::ScalarFp {
                    src: MachineResultSrc::Reg(_),
                    ..
                }
                | MachineReturnValue::ScalarGpPair {
                    lo: MachineResultSrc::Reg(_),
                    hi: MachineResultSrc::Reg(_),
                },
        } => 0,
        // The callee's frame starts at `frame_delta`.
        MachineTerminator::Call {
            frame_delta, args, ..
        } if args.lane_args.iter().all(in_register) => EVERY_WORD
            .checked_shl(frame_delta / word_bytes)
            .unwrap_or(0),
        MachineTerminator::Call { .. }
        | MachineTerminator::TailCall { .. }
        | MachineTerminator::Return
        | MachineTerminator::ReturnScalar { .. } => EVERY_WORD,
    }
}

fn in_register(arg: &MachineCallLaneArg) -> bool {
    match arg {
        MachineCallLaneArg::Gp { src, .. } | MachineCallLaneArg::Fp { src, .. } => {
            matches!(src, MachineArgSrc::Reg(_))
        }
        MachineCallLaneArg::GpPair { src, .. } => {
            matches!(
                (src.lo, src.hi),
                (MachineArgSrc::Reg(_), MachineArgSrc::Reg(_))
            )
        }
    }
}

/// Whether an operation other than a scalar load or store cannot reach the frame.
fn leaves_frame_alone(kind: &MachineInstKind) -> bool {
    match kind {
        MachineInstKind::FloatConst { .. }
        | MachineInstKind::FloatUnary { .. }
        | MachineInstKind::FloatBinary { .. }
        | MachineInstKind::FloatCompare { .. }
        | MachineInstKind::Convert { .. } => true,
        kind => touches_only_operands(kind),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::{
        MachineAddr, MachineBlockId, MachineBranchCond, MachineCallArgs, MachineCallResults,
        MachineCallRuntime, MachineCallTarget, MachineConstId, MachineEdge, MachineFrameRegion,
        MachineFuncId, MachineInst, MachineLoadExtension, MachineMemWidth, MachineReg,
        MachineRegOwner, MachineTrapKind, MachineValue, MACHINE_MEM0_BASE_REG,
    };

    const GP: MachineStorageType = MachineStorageType::GpWord;
    const FP: MachineStorageType = MachineStorageType::Fp64;
    const COND: MachineBranchCond = MachineBranchCond::Value(MachineValue::Reg(MachineReg(4)));

    fn frame(offset: i32) -> MachineAddr {
        MachineAddr {
            base: MACHINE_FP_REG,
            offset,
        }
    }

    fn store(ty: MachineStorageType, addr: MachineAddr, width: MachineMemWidth) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::Store {
                ty,
                addr,
                width,
                src: MachineValue::Reg(MachineReg(5)),
            },
        }
    }

    /// Store a whole word, or two of them on a 32-bit target.
    fn put(offset: i32) -> MachineInst {
        store(GP, frame(offset), MachineMemWidth::U64)
    }

    fn get(offset: i32) -> MachineInst {
        load(offset, MachineMemWidth::U64)
    }

    fn load(offset: i32, width: MachineMemWidth) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::Load {
                owner: MachineRegOwner::LinearValue,
                ty: GP,
                dst: MachineReg(6),
                addr: frame(offset),
                width,
                extension: MachineLoadExtension::None,
            },
        }
    }

    fn trap_if() -> MachineInst {
        MachineInst {
            kind: MachineInstKind::TrapIf {
                kind: MachineTrapKind::Unreachable,
                cond: COND,
            },
        }
    }

    fn edge(target: u32) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: collections::Vec::new(),
        }
    }

    fn jump(target: u32) -> MachineTerminator {
        MachineTerminator::Jump(edge(target))
    }

    fn branch(then: u32, otherwise: u32) -> MachineTerminator {
        MachineTerminator::Branch {
            cond: COND,
            then_edge: edge(then),
            else_edge: edge(otherwise),
        }
    }

    /// A return that hands its result over in a register.
    fn leave() -> MachineTerminator {
        MachineTerminator::ReturnScalar {
            value: MachineReturnValue::ScalarGp {
                src: MachineResultSrc::Reg(MachineReg(5)),
                ty: GP,
            },
        }
    }

    fn call(frame_delta: u32, success: u32) -> MachineTerminator {
        MachineTerminator::Call {
            target: MachineCallTarget::Direct(MachineFuncId(0)),
            frame_delta,
            args: MachineCallArgs {
                frame_params: MachineFrameRegion::default(),
                lane_args: collections::Vec::new(),
            },
            results: MachineCallResults::None,
            success: edge(success),
            on_throw: None,
        }
    }

    type Body = (collections::Vec<MachineInst>, MachineTerminator);

    fn program(bodies: collections::Vec<Body>) -> collections::Vec<MachineBlock> {
        bodies
            .into_iter()
            .enumerate()
            .map(|(id, (ops, terminator))| MachineBlock {
                id: MachineBlockId(id as u32),
                params: collections::Vec::new(),
                ops,
                terminator,
            })
            .collect()
    }

    /// Run the pass for a 64-bit target and a function without references.
    fn run(bodies: collections::Vec<Body>) -> collections::Vec<usize> {
        left(bodies, 8, true)
    }

    /// How many ops each block keeps.
    fn left(
        bodies: collections::Vec<Body>,
        word_bytes: u8,
        holds_no_refs: bool,
    ) -> collections::Vec<usize> {
        let mut blocks = program(bodies);
        eliminate_unread_frame_stores(&mut blocks, word_bytes, holds_no_refs);
        blocks.iter().map(|block| block.ops.len()).collect()
    }

    #[test]
    fn a_store_overwritten_before_any_read_goes() {
        // A trap in between discards the frame.
        let ops = collections::vec![put(8), trap_if(), put(8), get(8)];
        assert_eq!(run(collections::vec![(ops, leave())]), [3]);
        // Another word, or a read in between, leaves it alone.
        let ops = collections::vec![put(8), put(16), get(8), put(8), get(8), get(16)];
        assert_eq!(run(collections::vec![(ops, leave())]), [6]);
    }

    #[test]
    fn what_ends_the_function_decides_about_the_last_store() {
        let after = |terminator| run(collections::vec![(collections::vec![put(8)], terminator)]);
        assert_eq!(after(leave()), [0]);
        let trap = MachineTerminator::Trap {
            kind: MachineTrapKind::Unreachable,
        };
        assert_eq!(after(trap), [0]);
        assert_eq!(after(MachineTerminator::Return), [1]);
        let tail_call = MachineTerminator::TailCall {
            target: MachineCallTarget::Direct(MachineFuncId(0)),
            args: MachineCallArgs {
                frame_params: MachineFrameRegion::default(),
                lane_args: collections::Vec::new(),
            },
        };
        assert_eq!(after(tail_call), [1]);
    }

    #[test]
    fn a_callee_reads_the_frame_from_its_own_start() {
        let ops = collections::vec![put(8), put(16), put(24)];
        let rest = (collections::Vec::new(), leave());
        assert_eq!(run(collections::vec![(ops, call(16, 1)), rest]), [2, 0]);
    }

    #[test]
    fn a_read_on_any_path_keeps_the_store() {
        let bodies = |read: MachineInst| {
            collections::vec![
                (collections::vec![put(8)], branch(1, 2)),
                (collections::vec![read], leave()),
                (collections::vec![put(8), get(8)], leave()),
            ]
        };
        assert_eq!(run(bodies(get(8))), [1, 1, 2]);
        assert_eq!(run(bodies(get(16))), [0, 1, 2]);
    }

    #[test]
    fn reads_travel_around_loops() {
        // The header reads what the latch stored on the previous round, two
        // blocks and a back edge away. Nothing reads the word at 16.
        let bodies = collections::vec![
            (collections::vec![put(8)], jump(1)),
            (collections::vec![get(8)], branch(2, 4)),
            (collections::vec![put(8), put(16)], jump(3)),
            (collections::Vec::new(), jump(1)),
            (collections::Vec::new(), leave()),
        ];
        assert_eq!(run(bodies), [1, 1, 1, 0, 0]);
    }

    #[test]
    fn unknown_operations_read_the_whole_frame() {
        let runtime_call = MachineInst {
            kind: MachineInstKind::CallRuntime(MachineCallRuntime {
                metadata: MachineConstId(0),
            }),
        };
        let ops = collections::vec![put(8), runtime_call, put(8)];
        assert_eq!(run(collections::vec![(ops, leave())]), [2]);
    }

    #[test]
    fn a_partial_store_leaves_the_rest_of_the_word_readable() {
        let half = |offset| store(GP, frame(offset), MachineMemWidth::U32);
        let ops = collections::vec![put(8), half(8), get(8)];
        assert_eq!(run(collections::vec![(ops, leave())]), [3]);
        let ops = collections::vec![put(8), load(12, MachineMemWidth::U32)];
        assert_eq!(run(collections::vec![(ops, leave())]), [2]);
    }

    #[test]
    fn a_wide_store_on_a_32_bit_target_needs_both_words_unread() {
        for (read, kept) in [(8, 2), (12, 2), (16, 1)] {
            let wide = store(FP, frame(8), MachineMemWidth::U64);
            let ops = collections::vec![wide, load(read, MachineMemWidth::U32)];
            assert_eq!(left(collections::vec![(ops, leave())], 4, true), [kept]);
        }
    }

    #[test]
    fn untracked_words_are_never_removed() {
        let ops = collections::vec![put(63 * 8), put(64 * 8)];
        assert_eq!(run(collections::vec![(ops, leave())]), [1]);
        // A load across the limit still reads the last tracked word.
        let last = store(GP, frame(63 * 4), MachineMemWidth::U32);
        let ops = collections::vec![last, get(63 * 4)];
        assert_eq!(left(collections::vec![(ops, leave())], 4, true), [2]);
    }

    #[test]
    fn stores_that_may_hold_references_stay() {
        let ops = || collections::vec![put(8), store(FP, frame(16), MachineMemWidth::U64)];
        assert_eq!(left(collections::vec![(ops(), leave())], 8, false), [1]);
        assert_eq!(left(collections::vec![(ops(), leave())], 8, true), [0]);
    }

    #[test]
    fn stores_to_guest_memory_are_not_frame_stores() {
        let addr = MachineAddr {
            base: MACHINE_MEM0_BASE_REG,
            offset: 8,
        };
        let ops = collections::vec![store(GP, addr, MachineMemWidth::U64), put(8)];
        assert_eq!(run(collections::vec![(ops, leave())]), [1]);
    }

    /// Every load has to see the same store with and without the pass, along
    /// the same random paths through random control flow.
    #[test]
    fn loads_see_the_same_stores_on_every_path() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 32) % below
        };
        let mut removed = 0;
        for _ in 0..3000 {
            let count = 1 + random(6) as u32;
            let mut bodies = collections::Vec::new();
            for _ in 0..count {
                let mut ops = collections::Vec::new();
                for _ in 0..random(6) {
                    let offset = 8 * random(4) as i32;
                    ops.push(match random(5) {
                        0 | 1 => get(offset),
                        2 => trap_if(),
                        _ => put(offset),
                    });
                }
                let mut target = || random(u64::from(count)) as u32;
                let (a, b) = (target(), target());
                let terminator = match random(6) {
                    0 => leave(),
                    1 => MachineTerminator::Return,
                    2 => call(16, a),
                    3 => jump(a),
                    _ => branch(a, b),
                };
                bodies.push((ops, terminator));
            }
            let mut before = program(bodies);
            // Name each store by a value of its own.
            let mut name = 0;
            for inst in before.iter_mut().flat_map(|block| &mut block.ops) {
                if let MachineInstKind::Store { src, .. } = &mut inst.kind {
                    name += 1;
                    *src = MachineValue::Imm64(name);
                }
            }
            let mut after = before.clone();
            eliminate_unread_frame_stores(&mut after, 8, true);
            let ops = |blocks: &[MachineBlock]| blocks.iter().map(|b| b.ops.len()).sum::<usize>();
            removed += ops(&before) - ops(&after);
            for _ in 0..8 {
                let turns = random(1 << 32);
                assert_eq!(seen(&before, turns), seen(&after, turns), "{before:?}");
            }
        }
        assert!(removed > 1000, "the pass removed only {removed} stores");
    }

    /// The store each read sees on one path. A call reads from word 2 up, a
    /// return through the frame reads all four words.
    fn seen(blocks: &[MachineBlock], turns: u64) -> collections::Vec<u64> {
        let mut words = [0u64; 4];
        let mut seen = collections::Vec::new();
        let mut block = 0;
        for step in 0..32 {
            for inst in &blocks[block].ops {
                match inst.kind {
                    MachineInstKind::Load { addr, .. } => {
                        seen.push(words[addr.offset as usize / 8])
                    }
                    MachineInstKind::Store {
                        addr,
                        src: MachineValue::Imm64(name),
                        ..
                    } => words[addr.offset as usize / 8] = name,
                    _ => {}
                }
            }
            let next = match &blocks[block].terminator {
                MachineTerminator::Jump(edge) => edge,
                MachineTerminator::Branch {
                    then_edge,
                    else_edge,
                    ..
                } => {
                    if turns >> step & 1 == 0 {
                        then_edge
                    } else {
                        else_edge
                    }
                }
                MachineTerminator::Call { success, .. } => {
                    seen.extend(&words[2..]);
                    success
                }
                MachineTerminator::Return => {
                    seen.extend(&words);
                    break;
                }
                _ => break,
            };
            block = next.target.as_usize();
        }
        seen
    }
}
