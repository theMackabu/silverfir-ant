//! Store-to-load forwarding across a single-predecessor edge.
//!
//! A frame-homed local written at the end of one block and read at the
//! start of its only successor goes through memory:
//!
//! ```text
//! b7:  r5 <- ...; store [fp+8] <- r5; branch ... then b10 [r4] else b8 [r4]
//! b10: load r5 <- [fp+8]; jump_table r5 [...]
//! ```
//!
//! The block-local passes cannot see the pair. When the successor has exactly
//! one predecessor, and that predecessor leaves through a plain jump, branch
//! or jump table (no call clobbers registers on the edge), the register the
//! predecessor stored, or loaded the slot into, still holds the value when the
//! successor starts. It travels along the edge as an explicit block parameter.
//! A reload into that same register disappears. A reload into another register
//! becomes a copy at the start of the successor, before the holding register
//! can be reused. The edge itself never moves a value into another register:
//! on a conditional branch that would take a jump of its own. The frame store
//! stays: traps and other blocks still read the published value.
//!
//! Only frame slots are carried.

use crate::collections;

use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::machine::machine_ir::{
    is_fp_reg, MachineAddr, MachineBlock, MachineBlockId, MachineBlockParam, MachineInst,
    MachineInstKind, MachineLoadExtension, MachineMemWidth, MachineReg, MachineRegOwner,
    MachineStorageType, MachineTerminator, MachineValue, MACHINE_FIXED_REG_COUNT, MACHINE_FP_REG,
};

use super::forward_stored_values::is_forwardable_width;
use super::helpers::{inst_defines, inst_uses_value, written_memory};
use super::loop_graph::{block_index_for_id, visit_edges, visit_edges_mut};

/// Reloads are looked for among a successor's first few instructions only:
/// across the benchmark modules almost every forwardable reload opens the
/// block (about 95% at the first two positions), and bounding the scan keeps
/// the pass cheap in large functions.
const RELOAD_WINDOW: usize = 4;

/// How far from the end of the predecessor a value may have been stored or
/// loaded. A register rarely lives longer than that without being reused.
const HOLDER_WINDOW: usize = 32;

/// A frame reload near the start of a block.
#[derive(Clone, Copy)]
struct Reload {
    index: usize,
    owner: MachineRegOwner,
    ty: MachineStorageType,
    dst: MachineReg,
    addr: MachineAddr,
    width: MachineMemWidth,
    /// The register that holds the slot's value as the block starts.
    holder: Holder,
}

#[derive(Clone, Copy)]
enum Holder {
    Unknown,
    None,
    Reg(MachineReg, MachineStorageType),
}

pub(super) fn forward_stored_values_across_edges(
    blocks: &mut [MachineBlock],
    entry: MachineBlockId,
    config: BackendConfig,
) {
    // The registers written on the way are kept in one word.
    if config.total_reg_count() > 64 {
        return;
    }
    let only_predecessor = only_predecessors(blocks);
    let mut reloads = collections::Vec::with_capacity(RELOAD_WINDOW);
    let mut carried: collections::Vec<MachineBlockParam> = collections::Vec::new();
    let mut copies = collections::Vec::new();
    for successor in 0..blocks.len() {
        let Some(predecessor) = only_predecessor[successor] else {
            continue;
        };
        if predecessor == successor || blocks[successor].id == entry {
            continue;
        }
        if !matches!(
            blocks[predecessor].terminator,
            MachineTerminator::Jump(_)
                | MachineTerminator::Branch { .. }
                | MachineTerminator::JumpTable { .. }
        ) {
            continue;
        }
        find_reloads(&blocks[successor], &mut reloads);
        if reloads.is_empty() {
            continue;
        }
        find_holders(&blocks[predecessor], &mut reloads);

        carried.clear();
        copies.clear();
        reloads.retain(|reload| {
            let Holder::Reg(src, ty) = reload.holder else {
                return false;
            };
            if src != reload.dst
                && (is_fp_reg(src, config) != is_fp_reg(reload.dst, config)
                    || !can_write_at_start(&blocks[successor], reload)
                    || copies
                        .iter()
                        .any(|copy: &MachineInst| inst_defines(&copy.kind, src)))
                || !edges_preserve_reg(&blocks[predecessor], &blocks[successor], src)
            {
                return false;
            }
            if src != reload.dst {
                copies.push(MachineInst {
                    kind: MachineInstKind::Move {
                        owner: reload.owner,
                        ty: reload.ty,
                        dst: reload.dst,
                        src: MachineValue::Reg(src),
                    },
                });
            }
            let known = blocks[successor].params.iter().chain(&carried);
            if !known.into_iter().any(|param| param.reg == src) {
                carried.push(MachineBlockParam {
                    reg: src,
                    ty,
                    owner: MachineRegOwner::LinearValue,
                });
            }
            true
        });
        let block = &mut blocks[successor];
        for reload in reloads.iter().rev() {
            block.ops.remove(reload.index);
        }
        block.ops.splice(0..0, copies.drain(..));
        if carried.is_empty() {
            continue;
        }
        block.params.extend(carried.iter().copied());
        let successor_id = block.id;
        visit_edges_mut(&mut blocks[predecessor].terminator, |edge| {
            if edge.target == successor_id {
                edge.args
                    .extend(carried.iter().map(|param| MachineValue::Reg(param.reg)));
            }
        });
    }
}

/// The frame reloads in the first instructions of `block` that read what the
/// slot held as the block started, into a register not written before.
fn find_reloads(block: &MachineBlock, reloads: &mut collections::Vec<Reload>) {
    reloads.clear();
    for (index, inst) in block.ops.iter().take(RELOAD_WINDOW).enumerate() {
        let MachineInstKind::Load {
            owner,
            ty,
            dst,
            addr,
            width,
            extension: MachineLoadExtension::None,
        } = inst.kind
        else {
            continue;
        };
        if addr.base == MACHINE_FP_REG
            && is_forwardable_width(width)
            && !block.ops[..index].iter().any(|before| {
                written_memory(&before.kind).may_change(addr, width)
                    || inst_defines(&before.kind, dst)
            })
        {
            reloads.push(Reload {
                index,
                owner,
                ty,
                dst,
                addr,
                width,
                holder: Holder::Unknown,
            });
        }
    }
}

/// Find, for each reload, the register that holds its slot at the end of
/// `predecessor`: the last one stored there or loaded from it, if neither the
/// slot nor the register was written since.
fn find_holders(predecessor: &MachineBlock, reloads: &mut [Reload]) {
    let mut written_later = 0u64;
    let mut unknown = reloads.len();
    for inst in predecessor.ops.iter().rev().take(HOLDER_WINDOW) {
        let held = match inst.kind {
            MachineInstKind::Store {
                ty,
                addr,
                width,
                src: MachineValue::Reg(reg),
            }
            | MachineInstKind::Load {
                ty,
                dst: reg,
                addr,
                width,
                extension: MachineLoadExtension::None,
                ..
            } if reg.0 >= MACHINE_FIXED_REG_COUNT && written_later & (1 << reg.0) == 0 => {
                Some((addr, width, Holder::Reg(reg, ty)))
            }
            _ => None,
        };
        let written = written_memory(&inst.kind);
        for reload in reloads.iter_mut() {
            if !matches!(reload.holder, Holder::Unknown) {
                continue;
            }
            match held {
                Some((addr, width, holder)) if addr == reload.addr && width == reload.width => {
                    reload.holder = holder;
                }
                _ if written.may_change(reload.addr, reload.width) => reload.holder = Holder::None,
                _ => continue,
            }
            unknown -= 1;
        }
        if unknown == 0 {
            return;
        }
        inst.kind
            .for_each_defined_reg(|reg| written_later |= 1 << reg.0);
    }
}

/// The reload's register can be written as the block starts: no instruction
/// ahead of the reload reads what it held.
fn can_write_at_start(block: &MachineBlock, reload: &Reload) -> bool {
    !block.ops[..reload.index]
        .iter()
        .any(|before| inst_uses_value(&before.kind, reload.dst))
}

/// The predecessor of each block that has exactly one, from the current
/// terminators. Earlier whole-program passes can add blocks (memmove
/// recognition does), so a loop graph built before them may be stale.
pub(super) fn only_predecessors(blocks: &[MachineBlock]) -> collections::Vec<Option<usize>> {
    #[derive(Clone, Copy)]
    enum Incoming {
        None,
        One(usize),
        Many,
    }
    let mut incoming = collections::vec![Incoming::None; blocks.len()];
    for (source, block) in blocks.iter().enumerate() {
        visit_edges(&block.terminator, |edge| {
            let Some(target) = block_index_for_id(blocks, edge.target) else {
                return;
            };
            incoming[target] = match incoming[target] {
                Incoming::None => Incoming::One(source),
                Incoming::One(existing) if existing == source => Incoming::One(source),
                Incoming::One(_) | Incoming::Many => Incoming::Many,
            };
        });
    }
    incoming
        .into_iter()
        .map(|state| match state {
            Incoming::One(source) => Some(source),
            Incoming::None | Incoming::Many => None,
        })
        .collect()
}

/// `reg` reaches the successor unchanged: no edge from the predecessor binds
/// a successor parameter in `reg` to a different value.
fn edges_preserve_reg(
    predecessor: &MachineBlock,
    successor: &MachineBlock,
    reg: MachineReg,
) -> bool {
    let Some(position) = successor.params.iter().position(|param| param.reg == reg) else {
        return true;
    };
    let mut preserved = true;
    visit_edges(&predecessor.terminator, |edge| {
        if edge.target == successor.id && edge.args.get(position) != Some(&MachineValue::Reg(reg)) {
            preserved = false;
        }
    });
    preserved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::{
        MachineAddr, MachineBranchCond, MachineEdge, MachineInst, MachineIntBinaryOp,
        MachineIntWidth, MachineMemWidth, MachineStorageType,
    };

    const STORED: MachineReg = MachineReg(5);
    const OTHER: MachineReg = MachineReg(6);
    const COND: MachineReg = MachineReg(7);
    const SLOT: MachineAddr = MachineAddr {
        base: MACHINE_FP_REG,
        offset: 8,
    };

    fn edge(target: u32, args: collections::Vec<MachineValue>) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args,
        }
    }

    fn inst(kind: MachineInstKind) -> MachineInst {
        MachineInst { kind }
    }

    fn store(src: MachineReg) -> MachineInst {
        inst(MachineInstKind::Store {
            ty: MachineStorageType::GpWord,
            addr: SLOT,
            width: MachineMemWidth::U64,
            src: MachineValue::Reg(src),
        })
    }

    fn reload(dst: MachineReg) -> MachineInst {
        inst(MachineInstKind::Load {
            owner: MachineRegOwner::LinearValue,
            ty: MachineStorageType::GpWord,
            dst,
            addr: SLOT,
            width: MachineMemWidth::U64,
            extension: MachineLoadExtension::None,
        })
    }

    fn store_zero() -> MachineInst {
        inst(MachineInstKind::Store {
            ty: MachineStorageType::GpWord,
            addr: SLOT,
            width: MachineMemWidth::U64,
            src: MachineValue::Imm64(0),
        })
    }

    fn at_slot(offset: i32, mut access: MachineInst) -> MachineInst {
        if let MachineInstKind::Store { addr, .. } | MachineInstKind::Load { addr, .. } =
            &mut access.kind
        {
            addr.offset = offset;
        }
        access
    }

    fn copy(dst: MachineReg, src: MachineReg) -> MachineInst {
        inst(MachineInstKind::Move {
            owner: MachineRegOwner::LinearValue,
            ty: MachineStorageType::GpWord,
            dst,
            src: MachineValue::Reg(src),
        })
    }

    fn config() -> BackendConfig {
        BackendConfig::with_volatility(8, 6, 0, 2, 2, 0, 4, 0, false, 3)
    }

    fn increment(dst: MachineReg, src: MachineReg) -> MachineInst {
        inst(MachineInstKind::IntBinary {
            width: MachineIntWidth::I64,
            op: MachineIntBinaryOp::Add,
            dst,
            lhs: MachineValue::Reg(src),
            rhs: MachineValue::Imm64(1),
        })
    }

    /// b0 (params OTHER, COND) runs `pred_ops`, then branches to b1 with
    /// `then_args` or to b2. b1 has `succ_params` and runs `succ_ops`.
    fn program(
        pred_ops: collections::Vec<MachineInst>,
        succ_params: collections::Vec<MachineBlockParam>,
        then_args: collections::Vec<MachineValue>,
        succ_ops: collections::Vec<MachineInst>,
    ) -> collections::Vec<MachineBlock> {
        collections::vec![
            MachineBlock {
                id: MachineBlockId(0),
                params: collections::vec![
                    MachineBlockParam::gp_word(OTHER),
                    MachineBlockParam::gp_word(COND),
                ],
                ops: pred_ops,
                terminator: MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Reg(COND)),
                    then_edge: edge(1, then_args),
                    else_edge: edge(2, collections::Vec::new()),
                },
            },
            MachineBlock {
                id: MachineBlockId(1),
                params: succ_params,
                ops: succ_ops,
                terminator: MachineTerminator::Return,
            },
            MachineBlock {
                id: MachineBlockId(2),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Return,
            },
        ]
    }

    fn run(blocks: &mut [MachineBlock]) {
        forward_stored_values_across_edges(blocks, MachineBlockId(0), config());
    }

    fn then_args(blocks: &[MachineBlock]) -> &[MachineValue] {
        let MachineTerminator::Branch { then_edge, .. } = &blocks[0].terminator else {
            unreachable!("test predecessor ends in a branch");
        };
        &then_edge.args
    }

    #[test]
    fn reload_of_the_stored_register_becomes_an_edge_parameter() {
        let mut blocks = program(
            collections::vec![increment(STORED, OTHER), store(STORED)],
            collections::Vec::new(),
            collections::Vec::new(),
            collections::vec![reload(STORED), increment(OTHER, STORED)],
        );
        run(&mut blocks);
        assert_eq!(blocks[1].ops, collections::vec![increment(OTHER, STORED)]);
        assert_eq!(
            blocks[1].params,
            collections::vec![MachineBlockParam {
                reg: STORED,
                ty: MachineStorageType::GpWord,
                owner: MachineRegOwner::LinearValue,
            }]
        );
        assert_eq!(then_args(&blocks), &[MachineValue::Reg(STORED)]);
        // The publishing store stays for traps and other readers.
        assert_eq!(blocks[0].ops[1], store(STORED));
    }

    #[test]
    fn reload_into_another_register_copies_before_the_holder_is_reused() {
        let mut blocks = program(
            collections::vec![store(STORED)],
            collections::Vec::new(),
            collections::Vec::new(),
            collections::vec![at_slot(16, reload(STORED)), reload(OTHER)],
        );
        run(&mut blocks);
        assert_eq!(
            blocks[1].ops,
            collections::vec![copy(OTHER, STORED), at_slot(16, reload(STORED))]
        );
        assert_eq!(
            blocks[1].params,
            collections::vec![MachineBlockParam::gp_word(STORED)]
        );
        // The edge moves nothing into another register.
        assert_eq!(then_args(&blocks), &[MachineValue::Reg(STORED)]);
    }

    #[test]
    fn value_the_predecessor_loaded_is_carried_too() {
        let mut blocks = program(
            collections::vec![reload(STORED)],
            collections::Vec::new(),
            collections::Vec::new(),
            collections::vec![reload(STORED), increment(OTHER, STORED)],
        );
        run(&mut blocks);
        assert_eq!(blocks[1].ops, collections::vec![increment(OTHER, STORED)]);
        assert_eq!(then_args(&blocks), &[MachineValue::Reg(STORED)]);
    }

    /// Two slots trade registers: after the first copy, the second value is
    /// no longer in the register that held it.
    #[test]
    fn copy_does_not_read_a_register_an_earlier_copy_wrote() {
        let mut blocks = program(
            collections::vec![store(STORED), at_slot(16, store(OTHER))],
            collections::Vec::new(),
            collections::Vec::new(),
            collections::vec![reload(OTHER), at_slot(16, reload(STORED))],
        );
        run(&mut blocks);
        assert_eq!(
            blocks[1].ops,
            collections::vec![copy(OTHER, STORED), at_slot(16, reload(STORED))]
        );
    }

    #[test]
    fn register_already_passed_through_gains_no_second_parameter() {
        let mut blocks = program(
            collections::vec![store(STORED)],
            collections::vec![MachineBlockParam::gp_word(STORED)],
            collections::vec![MachineValue::Reg(STORED)],
            collections::vec![reload(STORED), increment(OTHER, STORED)],
        );
        run(&mut blocks);
        assert_eq!(blocks[1].ops, collections::vec![increment(OTHER, STORED)]);
        assert_eq!(blocks[1].params.len(), 1);
        assert_eq!(then_args(&blocks), &[MachineValue::Reg(STORED)]);
    }

    #[test]
    fn unchanged_when_the_value_cannot_be_proven_in_the_register() {
        let cases = [
            // The predecessor overwrites the register after storing it.
            program(
                collections::vec![store(STORED), increment(STORED, OTHER)],
                collections::Vec::new(),
                collections::Vec::new(),
                collections::vec![reload(STORED)],
            ),
            // The edge binds the register to a different value.
            program(
                collections::vec![store(STORED)],
                collections::vec![MachineBlockParam::gp_word(STORED)],
                collections::vec![MachineValue::Reg(OTHER)],
                collections::vec![reload(STORED)],
            ),
            // The successor overwrites the slot before reloading it.
            program(
                collections::vec![store(STORED)],
                collections::Vec::new(),
                collections::Vec::new(),
                collections::vec![store(OTHER), reload(STORED)],
            ),
            // The successor redefines the register before reloading it.
            program(
                collections::vec![store(STORED)],
                collections::Vec::new(),
                collections::Vec::new(),
                collections::vec![increment(STORED, OTHER), reload(STORED)],
            ),
            // The register to reload into still holds a value that is read.
            program(
                collections::vec![store(STORED)],
                collections::vec![MachineBlockParam::gp_word(OTHER)],
                collections::vec![MachineValue::Reg(OTHER)],
                collections::vec![increment(COND, OTHER), reload(OTHER)],
            ),
            // The register to reload into gets another value first.
            program(
                collections::vec![store(STORED)],
                collections::Vec::new(),
                collections::Vec::new(),
                collections::vec![increment(OTHER, COND), reload(OTHER)],
            ),
            // The predecessor writes the slot after loading it.
            program(
                collections::vec![reload(STORED), store_zero()],
                collections::Vec::new(),
                collections::Vec::new(),
                collections::vec![reload(STORED)],
            ),
        ];
        for original in cases {
            let mut blocks = original.clone();
            run(&mut blocks);
            assert_eq!(blocks, original);
        }
    }

    #[test]
    fn unchanged_when_the_successor_has_another_predecessor() {
        let mut original = program(
            collections::vec![store(STORED)],
            collections::Vec::new(),
            collections::Vec::new(),
            collections::vec![reload(STORED)],
        );
        original[2].terminator = MachineTerminator::Jump(edge(1, collections::Vec::new()));
        let mut blocks = original.clone();
        run(&mut blocks);
        assert_eq!(blocks, original);
    }
}
