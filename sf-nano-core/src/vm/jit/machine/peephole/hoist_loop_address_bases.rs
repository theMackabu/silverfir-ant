//! Precompute invariant linear-memory address bases at loop entry.
//!
//! An indexed Wasm access such as `[mem0 + object + field_offset]` needs a
//! scratch address add on targets that cannot encode both the dynamic Wasm
//! offset and the field displacement in one memory operand. When `object` is
//! loop invariant, compute the native `mem0 + zext32(object)` base once and
//! carry it around the loop as an ordinary block parameter. The individual
//! accesses then become plain base-plus-immediate loads/stores.
//!
//! This deliberately hoists only address arithmetic, never a memory access.
//! Wasm trap ordering is therefore unchanged.

use crate::collections;
use crate::vm::jit::machine::block_lists::BlockLists;
use crate::vm::{
    jit::backend::BackendConfig,
    jit::machine::machine_ir::{
        is_fp_reg, MachineAddr, MachineBlock, MachineBlockParam, MachineConvertOp,
        MachineIndexExtend, MachineInst, MachineInstKind, MachineIntBinaryOp, MachineIntWidth,
        MachineMemWidth, MachineProgram, MachineReg, MachineRegOwner, MachineStorageType,
        MachineTerminator, MachineValue, MACHINE_FIXED_REG_COUNT, MACHINE_MEM0_BASE_REG,
    },
};

use super::helpers::may_write_anything;
use super::loop_graph::{block_mentions_reg, pass_into_loop, visit_edges, LoopGraph};

pub(super) fn hoist_loop_address_bases(
    program: &mut MachineProgram,
    config: BackendConfig,
    loop_graph: &LoopGraph,
) {
    let blocks = &mut program.blocks;
    if config.gp_unit_bytes != 8 || blocks.len() < 2 {
        return;
    }

    // Inner/later loops first. A surrounding loop can still use another free
    // dynamic register after seeing the parameter introduced here.
    for natural_loop in loop_graph.loops.iter().rev() {
        try_hoist_one_base(
            blocks,
            natural_loop.header,
            &natural_loop.nodes,
            &loop_graph.predecessors,
            config,
        );
    }
}

fn try_hoist_one_base(
    blocks: &mut [MachineBlock],
    header: usize,
    loop_nodes: &[usize],
    predecessors: &BlockLists,
    config: BackendConfig,
) {
    if loop_nodes.is_empty() || loop_can_change_memory_base(blocks, loop_nodes) {
        return;
    }

    let mut in_loop = collections::vec![false; blocks.len()];
    for &block_index in loop_nodes {
        in_loop[block_index] = true;
    }
    let gp_end = MACHINE_FIXED_REG_COUNT
        + u16::from(config.gp_volatile_dynamic)
        + u16::from(config.gp_preserved_dynamic);

    // Prefer the invariant Wasm address used by the most accesses. Two uses
    // are enough to amortize the entry conversion/add on the first trip.
    // Build the loop def set once: testing it by rescanning every instruction
    // for every memory access made this pass quadratic in large loop bodies.
    let mut loop_defined = collections::vec![false; gp_end as usize];
    for &block_index in loop_nodes {
        for inst in &blocks[block_index].ops {
            inst.kind.for_each_defined_reg(|reg| {
                if let Some(defined) = loop_defined.get_mut(reg.0 as usize) {
                    *defined = true;
                }
            });
        }
    }
    let mut use_counts = collections::vec![0usize; gp_end as usize];
    for &block_index in loop_nodes {
        for inst in &blocks[block_index].ops {
            let Some(index) = mem0_index(&inst.kind) else {
                continue;
            };
            let Some(count) = use_counts.get_mut(index.0 as usize) else {
                continue;
            };
            if loop_defined[index.0 as usize] {
                continue;
            }
            *count += 1;
        }
    }
    let Some((index, use_count)) = use_counts
        .into_iter()
        .enumerate()
        .filter(|(_, count)| *count != 0)
        .max_by(|(index_a, count_a), (index_b, count_b)| {
            count_a.cmp(count_b).then_with(|| index_b.cmp(index_a))
        })
    else {
        return;
    };
    if use_count < 2 {
        return;
    }
    let index = MachineReg(index as u16);

    let Some(index_param) = blocks[header]
        .params
        .iter()
        .position(|param| param.reg == index)
    else {
        return;
    };

    // A MachineReg number is only a physical lane; a block edge can bind a
    // different logical value into that same lane. Prove that every loop
    // block which explicitly rebinds the lane carries this particular value
    // through as an identity argument before treating it as loop invariant.
    // Blocks without such a parameter leave the physical lane untouched.
    for &target in loop_nodes {
        let Some(target_param) = blocks[target]
            .params
            .iter()
            .position(|param| param.reg == index)
        else {
            continue;
        };
        let mut has_predecessor = false;
        let mut preserves_index = true;
        for &source in &predecessors[target] {
            visit_edges(&blocks[source].terminator, |edge| {
                if edge.target == blocks[target].id {
                    has_predecessor = true;
                    preserves_index &= matches!(
                        edge.args.get(target_param),
                        Some(MachineValue::Reg(reg)) if *reg == index
                    );
                }
            });
        }
        if !has_predecessor || !preserves_index {
            return;
        }
    }

    let mut entry_predecessors = collections::Vec::new();
    for &target in loop_nodes {
        for &source in &predecessors[target] {
            if in_loop[source] {
                continue;
            }
            if target != header {
                return;
            }
            let mut enters = false;
            let mut valid = true;
            visit_edges(&blocks[source].terminator, |edge| {
                if edge.target == blocks[target].id {
                    enters = true;
                    valid &= matches!(
                        edge.args.get(index_param),
                        Some(MachineValue::Reg(reg)) if *reg == index
                    );
                }
            });
            if !enters || !valid {
                return;
            }
            if !entry_predecessors.contains(&source) {
                entry_predecessors.push(source);
            }
        }
    }
    if entry_predecessors.is_empty() {
        return;
    }

    let spare = (MACHINE_FIXED_REG_COUNT..gp_end)
        .map(MachineReg)
        .find(|&reg| {
            loop_nodes
                .iter()
                .all(|&block_index| !block_mentions_reg(&blocks[block_index], reg))
                && entry_predecessors
                    .iter()
                    .all(|&source| !block_mentions_reg(&blocks[source], reg))
        });
    let Some(spare) = spare else {
        return;
    };

    // Seed the native base on every legal entry. The conversion preserves the
    // exact `uxtw` semantics of the indexed access before adding mem0.
    for &source in &entry_predecessors {
        blocks[source].ops.push(MachineInst {
            kind: MachineInstKind::Convert {
                op: MachineConvertOp::I64ExtendI32U,
                dst: spare,
                src: MachineValue::Reg(index),
            },
        });
        blocks[source].ops.push(MachineInst {
            kind: MachineInstKind::IntBinary {
                width: MachineIntWidth::I64,
                op: MachineIntBinaryOp::Add,
                dst: spare,
                lhs: MachineValue::Reg(MACHINE_MEM0_BASE_REG),
                rhs: MachineValue::Reg(spare),
            },
        });
    }

    for &block_index in loop_nodes {
        let block = &mut blocks[block_index];
        block.params.push(MachineBlockParam {
            reg: spare,
            ty: MachineStorageType::GpI64,
            owner: MachineRegOwner::LinearValue,
        });
        for inst in &mut block.ops {
            rewrite_access(&mut inst.kind, index, spare, &block.params, config);
        }
    }

    // The entry checks above enumerate every predecessor outside this loop.
    pass_into_loop(blocks, loop_nodes, &entry_predecessors, spare);
}

fn mem0_index(kind: &MachineInstKind) -> Option<MachineReg> {
    match kind {
        MachineInstKind::IndexedLoad {
            base,
            index,
            index_extend: MachineIndexExtend::ZeroExtend32,
            ..
        }
        | MachineInstKind::IndexedStore {
            base,
            index,
            index_extend: MachineIndexExtend::ZeroExtend32,
            ..
        } if *base == MACHINE_MEM0_BASE_REG => Some(*index),
        _ => None,
    }
}

fn rewrite_access(
    kind: &mut MachineInstKind,
    index: MachineReg,
    native_base: MachineReg,
    params: &[MachineBlockParam],
    config: BackendConfig,
) {
    let replacement = match *kind {
        MachineInstKind::IndexedLoad {
            dst,
            base: MACHINE_MEM0_BASE_REG,
            index: access_index,
            index_extend: MachineIndexExtend::ZeroExtend32,
            offset,
            width,
            extension,
        } if access_index == index => {
            let owner = params
                .iter()
                .find(|param| param.reg == dst)
                .map(|param| param.owner)
                .unwrap_or(MachineRegOwner::LinearValue);
            Some(MachineInstKind::Load {
                owner,
                ty: storage_type(MachineValue::Reg(dst), width, config),
                dst,
                addr: MachineAddr {
                    base: native_base,
                    offset,
                },
                width,
                extension,
            })
        }
        MachineInstKind::IndexedStore {
            base: MACHINE_MEM0_BASE_REG,
            index: access_index,
            index_extend: MachineIndexExtend::ZeroExtend32,
            offset,
            width,
            src,
        } if access_index == index => Some(MachineInstKind::Store {
            ty: storage_type(src, width, config),
            addr: MachineAddr {
                base: native_base,
                offset,
            },
            width,
            src,
        }),
        _ => None,
    };
    if let Some(replacement) = replacement {
        *kind = replacement;
    }
}

/// The type of a memory access that moves `value`.
fn storage_type(
    value: MachineValue,
    width: MachineMemWidth,
    config: BackendConfig,
) -> MachineStorageType {
    let is_fp = matches!(value, MachineValue::Reg(reg) if is_fp_reg(reg, config));
    match (width, is_fp) {
        (MachineMemWidth::U64, true) => MachineStorageType::Fp64,
        (_, true) => MachineStorageType::Fp32,
        (MachineMemWidth::U64, false) => MachineStorageType::GpI64,
        (_, false) => MachineStorageType::GpWord,
    }
}

fn loop_can_change_memory_base(blocks: &[MachineBlock], loop_nodes: &[usize]) -> bool {
    loop_nodes.iter().any(|&block_index| {
        let block = &blocks[block_index];
        let leaves_function = match block.terminator {
            MachineTerminator::Call { .. } | MachineTerminator::TailCall { .. } => true,
            MachineTerminator::Jump(_)
            | MachineTerminator::Branch { .. }
            | MachineTerminator::JumpTable { .. }
            | MachineTerminator::Return
            | MachineTerminator::ReturnScalar { .. }
            | MachineTerminator::Trap { .. } => false,
        };
        leaves_function || block.ops.iter().any(|inst| may_write_anything(&inst.kind))
    })
}

#[cfg(test)]
mod tests {
    use super::super::loop_graph::analyze_loop_graph;
    use super::*;
    use crate::vm::jit::machine::machine_ir::{
        MachineBlockId, MachineBranchCond, MachineEdge, MachineLoadExtension,
    };

    fn edge(target: u32, args: &[MachineReg]) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: args.iter().copied().map(MachineValue::Reg).collect(),
        }
    }

    fn indexed_load(dst: u16, index: MachineReg, offset: i32) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::IndexedLoad {
                dst: MachineReg(dst),
                base: MACHINE_MEM0_BASE_REG,
                index,
                index_extend: MachineIndexExtend::ZeroExtend32,
                offset,
                width: MachineMemWidth::U32,
                extension: MachineLoadExtension::None,
            },
        }
    }

    fn loop_program() -> MachineProgram {
        let index = MachineReg(5);
        let cond = MachineReg(6);
        MachineProgram {
            entry: MachineBlockId(0),
            fp_reg_init_widths: collections::Vec::new(),
            blocks: collections::vec![
                MachineBlock {
                    id: MachineBlockId(0),
                    params: collections::vec![
                        MachineBlockParam::gp_word(index),
                        MachineBlockParam::gp_word(cond),
                    ],
                    ops: collections::Vec::new(),
                    terminator: MachineTerminator::Jump(edge(1, &[index, cond])),
                },
                MachineBlock {
                    id: MachineBlockId(1),
                    params: collections::vec![
                        MachineBlockParam::gp_word(index),
                        MachineBlockParam::gp_word(cond),
                    ],
                    ops: collections::Vec::new(),
                    terminator: MachineTerminator::Branch {
                        cond: MachineBranchCond::Value(MachineValue::Reg(cond)),
                        then_edge: edge(2, &[index, cond]),
                        else_edge: edge(3, &[]),
                    },
                },
                MachineBlock {
                    id: MachineBlockId(2),
                    params: collections::vec![
                        MachineBlockParam::gp_word(index),
                        MachineBlockParam::gp_word(cond),
                    ],
                    ops: collections::vec![indexed_load(7, index, 4), indexed_load(8, index, 328),],
                    terminator: MachineTerminator::Jump(edge(1, &[index, cond])),
                },
                MachineBlock {
                    id: MachineBlockId(3),
                    params: collections::Vec::new(),
                    ops: collections::Vec::new(),
                    terminator: MachineTerminator::Return,
                },
            ],
        }
    }

    fn config() -> BackendConfig {
        BackendConfig::with_volatility(8, 6, 0, 2, 0, 0, 4, 0, false, 3)
    }

    #[test]
    fn hoists_reused_invariant_mem0_index_into_loop_parameter() {
        let mut program = loop_program();
        let loop_graph = analyze_loop_graph(&program.blocks, program.entry);

        hoist_loop_address_bases(&mut program, config(), &loop_graph);

        let spare = MachineReg(4);
        assert!(matches!(
            program.blocks[0].ops.as_slice(),
            [
                MachineInst {
                    kind: MachineInstKind::Convert {
                        op: MachineConvertOp::I64ExtendI32U,
                        dst,
                        src: MachineValue::Reg(MachineReg(5)),
                    },
                },
                MachineInst {
                    kind: MachineInstKind::IntBinary {
                        width: MachineIntWidth::I64,
                        op: MachineIntBinaryOp::Add,
                        dst: add_dst,
                        lhs: MachineValue::Reg(MACHINE_MEM0_BASE_REG),
                        rhs: MachineValue::Reg(rhs),
                    },
                },
            ] if *dst == spare && *add_dst == spare && *rhs == spare
        ));
        for block in &program.blocks[1..=2] {
            assert_eq!(block.params.last().map(|param| param.reg), Some(spare));
        }
        assert!(program.blocks[2].ops.iter().all(|inst| matches!(
            inst.kind,
            MachineInstKind::Load {
                addr: MachineAddr { base, .. },
                ..
            } if base == spare
        )));
        let MachineTerminator::Jump(backedge) = &program.blocks[2].terminator else {
            panic!("expected loop backedge");
        };
        assert_eq!(backedge.args.last(), Some(&MachineValue::Reg(spare)));
    }

    #[test]
    fn rewritten_float_accesses_stay_floats() {
        let config = BackendConfig::with_volatility(8, 6, 0, 2, 2, 0, 4, 0, false, 3);
        let (index, float) = (MachineReg(5), MachineReg(config.first_fp_reg()));
        let mut program = loop_program();
        let mut load = indexed_load(float.0, index, 8);
        if let MachineInstKind::IndexedLoad { width, .. } = &mut load.kind {
            *width = MachineMemWidth::U64;
        }
        let store = MachineInst {
            kind: MachineInstKind::IndexedStore {
                base: MACHINE_MEM0_BASE_REG,
                index,
                index_extend: MachineIndexExtend::ZeroExtend32,
                offset: 16,
                width: MachineMemWidth::U32,
                src: MachineValue::Reg(float),
            },
        };
        program.blocks[2].ops = collections::vec![load, store];
        let loop_graph = analyze_loop_graph(&program.blocks, program.entry);

        hoist_loop_address_bases(&mut program, config, &loop_graph);

        assert!(matches!(
            program.blocks[2].ops[..],
            [
                MachineInst {
                    kind: MachineInstKind::Load {
                        ty: MachineStorageType::Fp64,
                        ..
                    },
                },
                MachineInst {
                    kind: MachineInstKind::Store {
                        ty: MachineStorageType::Fp32,
                        ..
                    },
                },
            ]
        ));
    }

    #[test]
    fn does_not_hoist_across_memory_grow() {
        let mut program = loop_program();
        program.blocks[2].ops.push(MachineInst {
            kind: MachineInstKind::MemoryGrow {
                mem_idx: 0,
                dst: MachineReg(9),
                delta: MachineValue::Imm64(1),
            },
        });
        let original = program.clone();
        let loop_graph = analyze_loop_graph(&program.blocks, program.entry);

        hoist_loop_address_bases(&mut program, config(), &loop_graph);

        assert_eq!(program, original);
    }

    #[test]
    fn does_not_hoist_when_backedge_rebinds_the_index_lane() {
        let mut program = loop_program();
        let MachineTerminator::Jump(backedge) = &mut program.blocks[2].terminator else {
            panic!("expected loop backedge");
        };
        backedge.args[0] = MachineValue::Reg(MachineReg(7));
        let original = program.clone();
        let loop_graph = analyze_loop_graph(&program.blocks, program.entry);

        hoist_loop_address_bases(&mut program, config(), &loop_graph);

        assert_eq!(program, original);
    }
}
