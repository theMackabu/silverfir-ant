//! Unroll a loop that reads back what it stored a few iterations earlier.
//!
//! The SHA-256 message schedule computes each word from the word two places
//! before it:
//!
//! ```text
//! b1: ... r5 <- load [mem + i + 56]; ...; store [mem + i + 64] <- r6; i += 4
//! ```
//!
//! The load takes its value from the store two iterations back, while that
//! store is still in flight. Zen 5 forwards it quickly only from the latest
//! run of a store instruction; measured on such loops, a distance of `d`
//! iterations costs extra until the body is repeated `d` times, and nothing
//! is gained beyond that. So repeat it `d` times: the wanted store is then
//! always the latest run of its own copy.
//!
//! The copies are exact and each keeps its exit test, so the address analysis
//! only decides whether unrolling pays. It cannot affect correctness.

use crate::collections;
use crate::vm::jit::machine::machine_ir::{
    MachineBlock, MachineBlockId, MachineInstKind, MachineIntBinaryOp, MachineIntWidth,
    MachineMemWidth, MachineReg, MachineTerminator, MachineValue, MACHINE_FP_REG,
};

use super::hoist_loop_address_bases::visit_edges_mut;

/// From a distance of six on, the measured loops lose almost nothing.
const MAX_DISTANCE: usize = 4;
const MAX_BODY_OPS: usize = 32;

/// A value that is fixed for one iteration.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Root {
    /// What the register held when the iteration began.
    Entry(MachineReg),
    /// A frame slot, which the loop does not write.
    Frame(i32),
}

/// `first + second + offset`, modulo 2^32.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Address {
    first: Root,
    second: Option<Root>,
    offset: i32,
}

impl Address {
    fn root(root: Root) -> Self {
        Self {
            first: root,
            second: None,
            offset: 0,
        }
    }

    fn plus(self, other: Self) -> Option<Self> {
        if self.second.is_some() || other.second.is_some() {
            return None;
        }
        Some(Self {
            first: self.first,
            second: Some(other.first),
            offset: self.offset.wrapping_add(other.offset),
        })
    }

    fn plus_offset(self, offset: i32) -> Self {
        Self {
            offset: self.offset.wrapping_add(offset),
            ..self
        }
    }
}

/// The registers the body has written so far; `None` is an unknown value.
#[derive(Default)]
struct Values(collections::Vec<(MachineReg, Option<Address>)>);

impl Values {
    fn get(&self, reg: MachineReg) -> Option<Address> {
        match self.0.iter().find(|(written, _)| *written == reg) {
            Some((_, value)) => *value,
            None => Some(Address::root(Root::Entry(reg))),
        }
    }

    fn set(&mut self, reg: MachineReg, value: Option<Address>) {
        self.0.retain(|(written, _)| *written != reg);
        self.0.push((reg, value));
    }

    fn result_of(&self, kind: &MachineInstKind) -> Option<Address> {
        match *kind {
            MachineInstKind::Move {
                src: MachineValue::Reg(src),
                ..
            } => self.get(src),
            MachineInstKind::Load { addr, .. } if addr.base == MACHINE_FP_REG => {
                Some(Address::root(Root::Frame(addr.offset)))
            }
            MachineInstKind::IntBinary {
                width: MachineIntWidth::I32,
                op: MachineIntBinaryOp::Add,
                lhs: MachineValue::Reg(lhs),
                rhs,
                ..
            } => match rhs {
                MachineValue::Reg(rhs) => self.get(lhs)?.plus(self.get(rhs)?),
                MachineValue::Imm64(imm) => Some(self.get(lhs)?.plus_offset(imm as u32 as i32)),
                MachineValue::ReservedReg(_) => None,
            },
            _ => None,
        }
    }
}

struct Access {
    base: MachineReg,
    width: MachineMemWidth,
    address: Address,
}

pub(super) fn unroll_memory_recurrences(
    blocks: &mut collections::Vec<MachineBlock>,
    entry: MachineBlockId,
) {
    for index in 0..blocks.len() {
        if blocks[index].id == entry || blocks[index].id.as_usize() != index {
            continue;
        }
        if let Some(distance) = recurrence_distance(&blocks[index]) {
            repeat_body(blocks, index, distance);
        }
    }
}

/// The smallest number of iterations between a store and a load that reads
/// it back, if repeating the body that often helps.
fn recurrence_distance(block: &MachineBlock) -> Option<usize> {
    if block.ops.len() > MAX_BODY_OPS {
        return None;
    }
    let MachineTerminator::Branch {
        then_edge,
        else_edge,
        ..
    } = &block.terminator
    else {
        return None;
    };
    let back_args = &[then_edge, else_edge]
        .into_iter()
        .find(|edge| edge.target == block.id)?
        .args;
    let has_store = block
        .ops
        .iter()
        .any(|inst| matches!(inst.kind, MachineInstKind::IndexedStore { .. }));
    if !has_store {
        return None;
    }

    let mut values = Values::default();
    let mut loads = collections::Vec::<Access>::new();
    let mut stores = collections::Vec::<Access>::new();
    for inst in &block.ops {
        match inst.kind {
            // A frame write or a call would make `Root::Frame` stale.
            MachineInstKind::Store { .. } | MachineInstKind::CallRuntime(_) => return None,
            MachineInstKind::IndexedLoad {
                base,
                index,
                offset,
                width,
                ..
            } => loads.extend(values.get(index).map(|address| Access {
                base,
                width,
                address: address.plus_offset(offset),
            })),
            MachineInstKind::IndexedStore {
                base,
                index,
                offset,
                width,
                ..
            } => stores.extend(values.get(index).map(|address| Access {
                base,
                width,
                address: address.plus_offset(offset),
            })),
            _ => {}
        }
        let result = values.result_of(&inst.kind);
        inst.kind
            .for_each_defined_reg(|reg| values.set(reg, result));
    }

    // How far a root moves from one iteration to the next.
    let step = |root: Root| -> Option<i32> {
        let Root::Entry(reg) = root else {
            return Some(0);
        };
        let next = match block.params.iter().position(|param| param.reg == reg) {
            Some(position) => match back_args.get(position)? {
                MachineValue::Reg(arg) => values.get(*arg)?,
                MachineValue::ReservedReg(_) | MachineValue::Imm64(_) => return None,
            },
            None => values.get(reg)?,
        };
        (next.first == root && next.second.is_none()).then_some(next.offset)
    };

    let mut nearest: Option<i32> = None;
    for store in &stores {
        let Address { first, second, .. } = store.address;
        let Some(stride) = step(first)
            .and_then(|first| Some(first.wrapping_add(second.map_or(Some(0), step)?)))
            .filter(|stride| *stride != 0)
        else {
            continue;
        };
        for load in &loads {
            let same_place = load.base == store.base
                && load.width == store.width
                && (load.address.first, load.address.second) == (first, second);
            let gap = store.address.offset.wrapping_sub(load.address.offset);
            if same_place && gap.wrapping_rem(stride) == 0 && gap.wrapping_div(stride) > 0 {
                let distance = gap.wrapping_div(stride);
                nearest = Some(nearest.map_or(distance, |nearest| nearest.min(distance)));
            }
        }
    }
    // At distance one the wanted store already is the latest run.
    nearest
        .and_then(|distance| usize::try_from(distance).ok())
        .filter(|distance| (2..=MAX_DISTANCE).contains(distance))
}

/// Chain `count` copies of a self loop: each copy continues at the next one,
/// and the last returns to the first.
fn repeat_body(blocks: &mut collections::Vec<MachineBlock>, index: usize, count: usize) {
    let header = blocks[index].id;
    let body = blocks[index].clone();
    let first_copy = blocks.len();
    let copy_id = |copy: usize| match copy % count {
        0 => header,
        copy => MachineBlockId((first_copy + copy - 1) as u32),
    };
    for copy in 0..count {
        let mut block = body.clone();
        block.id = copy_id(copy);
        visit_edges_mut(&mut block.terminator, |edge| {
            if edge.target == header {
                edge.target = copy_id(copy + 1);
            }
        });
        if copy == 0 {
            blocks[index] = block;
        } else {
            blocks.push(block);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::{
        MachineAddr, MachineBlockParam, MachineBranchCond, MachineCompareKind, MachineEdge,
        MachineIndexExtend, MachineInst, MachineLoadExtension, MachineRegOwner, MachineSign,
        MachineStorageType, MACHINE_MEM0_BASE_REG,
    };

    const I: MachineReg = MachineReg(4);
    const ADDR: MachineReg = MachineReg(5);
    const VALUE: MachineReg = MachineReg(6);

    fn inst(kind: MachineInstKind) -> MachineInst {
        MachineInst { kind }
    }

    fn add(dst: MachineReg, lhs: MachineReg, rhs: MachineValue) -> MachineInst {
        inst(MachineInstKind::IntBinary {
            width: MachineIntWidth::I32,
            op: MachineIntBinaryOp::Add,
            dst,
            lhs: MachineValue::Reg(lhs),
            rhs,
        })
    }

    fn load(index: MachineReg, offset: i32) -> MachineInst {
        inst(MachineInstKind::IndexedLoad {
            dst: VALUE,
            base: MACHINE_MEM0_BASE_REG,
            index,
            index_extend: MachineIndexExtend::None,
            offset,
            width: MachineMemWidth::U32,
            extension: MachineLoadExtension::ZeroExtend,
        })
    }

    fn store(index: MachineReg, offset: i32) -> MachineInst {
        inst(MachineInstKind::IndexedStore {
            base: MACHINE_MEM0_BASE_REG,
            index,
            index_extend: MachineIndexExtend::None,
            offset,
            width: MachineMemWidth::U32,
            src: MachineValue::Reg(VALUE),
        })
    }

    fn frame_load(dst: MachineReg) -> MachineInst {
        inst(MachineInstKind::Load {
            owner: MachineRegOwner::LinearValue,
            ty: MachineStorageType::GpWord,
            dst,
            addr: MachineAddr {
                base: MACHINE_FP_REG,
                offset: 16,
            },
            width: MachineMemWidth::U64,
            extension: MachineLoadExtension::None,
        })
    }

    fn edge(target: u32, args: collections::Vec<MachineValue>) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args,
        }
    }

    /// b0 enters the self loop b1, which runs `ops`, steps `I` by `stride`
    /// and leaves to b2.
    fn program(
        mut ops: collections::Vec<MachineInst>,
        stride: u64,
    ) -> collections::Vec<MachineBlock> {
        ops.push(add(I, I, MachineValue::Imm64(stride)));
        let i = || collections::vec![MachineValue::Reg(I)];
        let block = |id, params, ops, terminator| MachineBlock {
            id: MachineBlockId(id),
            params,
            ops,
            terminator,
        };
        collections::vec![
            block(
                0,
                collections::Vec::new(),
                collections::Vec::new(),
                MachineTerminator::Jump(edge(1, i())),
            ),
            block(
                1,
                collections::vec![MachineBlockParam::gp_word(I)],
                ops,
                MachineTerminator::Branch {
                    cond: MachineBranchCond::IntCompare {
                        width: MachineIntWidth::I32,
                        kind: MachineCompareKind::Ne,
                        sign: MachineSign::Unsigned,
                        lhs: MachineValue::Reg(I),
                        rhs: MachineValue::Imm64(192),
                    },
                    then_edge: edge(1, i()),
                    else_edge: edge(2, i()),
                },
            ),
            block(
                2,
                collections::vec![MachineBlockParam::gp_word(I)],
                collections::Vec::new(),
                MachineTerminator::Return,
            ),
        ]
    }

    fn copies(ops: collections::Vec<MachineInst>, stride: u64) -> usize {
        let mut blocks = program(ops, stride);
        let before = blocks.len();
        unroll_memory_recurrences(&mut blocks, MachineBlockId(0));
        blocks.len() - before + 1
    }

    #[test]
    fn copies_chain_back_to_the_header_and_keep_their_exits() {
        let ops = collections::vec![load(I, 56), store(I, 64)];
        let mut blocks = program(ops.clone(), 4);
        let original = blocks[1].clone();
        unroll_memory_recurrences(&mut blocks, MachineBlockId(0));

        assert_eq!(blocks.len(), 4);
        for (index, next) in [(1, 3), (3, 1)] {
            let mut expected = original.clone();
            expected.id = MachineBlockId(index as u32);
            let MachineTerminator::Branch { then_edge, .. } = &mut expected.terminator else {
                unreachable!("test loop ends in a branch");
            };
            then_edge.target = MachineBlockId(next);
            assert_eq!(blocks[index], expected);
        }
    }

    #[test]
    fn repeats_the_body_once_per_iteration_of_distance() {
        let at = |load_offset| collections::vec![load(I, load_offset), store(I, 64)];
        assert_eq!(copies(at(60), 4), 1, "the latest store already forwards");
        assert_eq!(copies(at(56), 4), 2);
        assert_eq!(copies(at(52), 4), 3);
        assert_eq!(copies(at(48), 4), 4);
        assert_eq!(copies(at(44), 4), 1, "too far back");
        assert_eq!(copies(at(72), 4), 1, "reads ahead of the store");
        assert_eq!(copies(at(58), 4), 1, "never the same word");
    }

    #[test]
    fn nearest_store_decides() {
        let ops = collections::vec![load(I, 60), load(I, 56), store(I, 64)];
        assert_eq!(copies(ops, 4), 1);
        let ops = collections::vec![load(I, 36), load(I, 56), store(I, 64)];
        assert_eq!(copies(ops, 4), 2);
    }

    #[test]
    fn follows_addresses_through_adds_and_frame_loads() {
        // The shape of the SHA-256 message schedule.
        let ops = collections::vec![
            frame_load(ADDR),
            add(ADDR, ADDR, MachineValue::Reg(I)),
            add(MachineReg(7), ADDR, MachineValue::Imm64(64)),
            add(MachineReg(8), ADDR, MachineValue::Imm64(56)),
            load(MachineReg(8), 0),
            store(MachineReg(7), 0),
        ];
        assert_eq!(copies(ops, 4), 2);
    }

    #[test]
    fn downward_loops_count_too() {
        let step = u64::from(4u32.wrapping_neg());
        assert_eq!(
            copies(collections::vec![load(I, 72), store(I, 64)], step),
            2
        );
    }

    #[test]
    fn unknown_addresses_are_left_alone() {
        let reloaded = collections::vec![load(I, 0), load(VALUE, 56), store(VALUE, 64)];
        assert_eq!(copies(reloaded, 4), 1);
        let mut spills = collections::vec![load(I, 56), store(I, 64)];
        spills.push(inst(MachineInstKind::Store {
            ty: MachineStorageType::GpWord,
            addr: MachineAddr {
                base: MACHINE_FP_REG,
                offset: 16,
            },
            width: MachineMemWidth::U64,
            src: MachineValue::Reg(VALUE),
        }));
        assert_eq!(copies(spills, 4), 1);
    }
}
