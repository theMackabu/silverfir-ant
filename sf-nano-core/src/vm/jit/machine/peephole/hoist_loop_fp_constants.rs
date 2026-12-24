//! Keep a loop's floating-point constants in FP lanes the loop leaves free.
//!
//! An immediate operand of FP arithmetic is read from memory (or rebuilt from
//! integer registers) each time it executes. When a lane is unused throughout
//! a natural loop, the constant is materialized once on entry and carried
//! around the loop as an ordinary block parameter.
//!
//! Only volatile lanes are used, so no body gains a register save. Anything
//! that may clobber them, such as a call, disqualifies the loop.

use crate::collections;
use crate::vm::jit::backend::BackendConfig;
use crate::vm::jit::machine::machine_ir::{
    MachineBlock, MachineBlockParam, MachineFloatWidth, MachineInst, MachineInstKind, MachineReg,
    MachineTerminator, MachineValue,
};

use super::cache_loop_frame_words::{block_register_mask, reg_bit, transparent};
use super::helpers::visit_terminator_source_regs;
use super::hoist_loop_address_bases::{visit_edges_mut, LoopGraph, NaturalLoop};

struct LoopConstant {
    width: MachineFloatWidth,
    bits: u64,
    uses: usize,
}

pub(super) fn hoist_loop_fp_constants(
    blocks: &mut [MachineBlock],
    graph: &LoopGraph,
    config: BackendConfig,
) {
    if config.is_32bit_gp_target()
        || graph.loops.is_empty()
        || !blocks
            .iter()
            .flat_map(|block| &block.ops)
            .any(|inst| fp_constants(&inst.kind).next().is_some())
    {
        return;
    }
    let first_fp = config.first_fp_reg();
    let volatile_lanes = (first_fp..first_fp + u16::from(config.fp_volatile_dynamic))
        .fold(0, |mask, reg| mask | reg_bit(MachineReg(reg)));
    // Inner loops first, so the hottest constants get first pick of the lanes.
    for natural_loop in graph.loops.iter().rev() {
        hoist_from_loop(blocks, natural_loop, graph, volatile_lanes);
    }
}

fn hoist_from_loop(
    blocks: &mut [MachineBlock],
    natural_loop: &NaturalLoop,
    graph: &LoopGraph,
    volatile_lanes: u64,
) {
    let nodes = natural_loop.nodes.as_slice();
    let Some(mut constants) = loop_constants(blocks, nodes) else {
        return;
    };
    if constants.is_empty() {
        return;
    }
    let Some(preheaders) = loop_preheaders(blocks, natural_loop, graph) else {
        return;
    };
    let mut free = nodes.iter().fold(volatile_lanes, |free, &index| {
        free & !block_register_mask(&blocks[index])
    });
    // The entry jump reads its arguments after the constants are materialized.
    for &index in &preheaders {
        visit_terminator_source_regs(&blocks[index].terminator, |reg| free &= !reg_bit(reg));
    }

    // The sort is stable: equally used constants keep their program order.
    constants.sort_by_key(|constant| core::cmp::Reverse(constant.uses));
    constants.truncate(free.count_ones() as usize);
    for constant in constants {
        let carry = MachineReg(free.trailing_zeros() as u16);
        free &= free - 1;
        carry_constant(blocks, nodes, &preheaders, &constant, carry);
    }
}

/// The distinct nonzero constants the loop reads, or `None` when an operation
/// in it may clobber a volatile lane.
fn loop_constants(
    blocks: &[MachineBlock],
    nodes: &[usize],
) -> Option<collections::Vec<LoopConstant>> {
    let mut constants: collections::Vec<LoopConstant> = collections::Vec::new();
    for &index in nodes {
        if matches!(
            blocks[index].terminator,
            MachineTerminator::Call { .. } | MachineTerminator::TailCall { .. }
        ) {
            return None;
        }
        for inst in &blocks[index].ops {
            if !preserves_fp_lanes(&inst.kind) {
                return None;
            }
            for (width, bits) in fp_constants(&inst.kind) {
                match constants
                    .iter_mut()
                    .find(|found| found.width == width && found.bits == bits)
                {
                    Some(found) => found.uses += 1,
                    None => constants.push(LoopConstant {
                        width,
                        bits,
                        uses: 1,
                    }),
                }
            }
        }
    }
    Some(constants)
}

/// The blocks entering the loop. Every entry must be a plain jump to the
/// header, so the constants are not materialized on a path that skips the loop.
fn loop_preheaders(
    blocks: &[MachineBlock],
    natural_loop: &NaturalLoop,
    graph: &LoopGraph,
) -> Option<collections::Vec<usize>> {
    let NaturalLoop { header, nodes } = natural_loop;
    let mut preheaders = collections::Vec::new();
    for &target in nodes {
        for &source in &graph.predecessors[target] {
            if nodes.binary_search(&source).is_ok() {
                continue;
            }
            if target != *header || !matches!(blocks[source].terminator, MachineTerminator::Jump(_))
            {
                return None;
            }
            preheaders.push(source);
        }
    }
    (!preheaders.is_empty()).then_some(preheaders)
}

fn carry_constant(
    blocks: &mut [MachineBlock],
    nodes: &[usize],
    preheaders: &[usize],
    constant: &LoopConstant,
    carry: MachineReg,
) {
    let &LoopConstant { width, bits, .. } = constant;
    for &index in preheaders {
        blocks[index].ops.push(MachineInst {
            kind: MachineInstKind::FloatConst {
                width,
                dst: carry,
                bits,
            },
        });
    }
    for &index in nodes {
        blocks[index]
            .params
            .push(MachineBlockParam::fp(carry, width));
        for inst in &mut blocks[index].ops {
            let MachineInstKind::FloatBinary {
                width: inst_width,
                lhs,
                rhs,
                ..
            } = &mut inst.kind
            else {
                continue;
            };
            if *inst_width == width {
                for operand in [lhs, rhs] {
                    if *operand == MachineValue::Imm64(bits) {
                        *operand = MachineValue::Reg(carry);
                    }
                }
            }
        }
    }
    let ids: collections::Vec<_> = nodes.iter().map(|&index| blocks[index].id).collect();
    for &index in nodes.iter().chain(preheaders) {
        visit_edges_mut(&mut blocks[index].terminator, |edge| {
            if ids.contains(&edge.target) {
                edge.args.push(MachineValue::Reg(carry));
            }
        });
    }
}

/// The nonzero FP immediates `kind` computes with. Zero needs no memory access.
///
/// Comparisons keep theirs: on Zen 5, mandelbrot's escape test ran 3% slower
/// against a carried limit than against a reloaded one in the same code layout.
fn fp_constants(kind: &MachineInstKind) -> impl Iterator<Item = (MachineFloatWidth, u64)> {
    let operands = match *kind {
        MachineInstKind::FloatBinary {
            width, lhs, rhs, ..
        } => Some((width, [lhs, rhs])),
        _ => None,
    };
    operands.into_iter().flat_map(|(width, values)| {
        values.into_iter().filter_map(move |value| match value {
            MachineValue::Imm64(bits) if bits != 0 => Some((width, bits)),
            _ => None,
        })
    })
}

/// Whether volatile FP lanes other than the destination survive `kind`.
/// Conversions that call a runtime helper save the lanes around it.
fn preserves_fp_lanes(kind: &MachineInstKind) -> bool {
    transparent(kind)
        || matches!(
            kind,
            MachineInstKind::FloatConst { .. }
                | MachineInstKind::FloatUnary { .. }
                | MachineInstKind::FloatBinary { .. }
                | MachineInstKind::FloatCompare { .. }
                | MachineInstKind::Convert { .. }
        )
}

#[cfg(test)]
mod tests {
    use super::super::hoist_loop_address_bases::analyze_loop_graph;
    use super::*;
    use crate::vm::jit::machine::machine_ir::{
        MachineBlockId, MachineBranchCond, MachineCallRuntime, MachineCompareKind, MachineConstId,
        MachineEdge, MachineFloatBinaryOp,
    };

    const F64: MachineFloatWidth = MachineFloatWidth::F64;
    /// The first FP lane of `config`; the loop below keeps its value here.
    const FP0: u16 = 12;
    const THREE: u64 = 0x4008_0000_0000_0000;
    const HALF: u64 = 0x3fe0_0000_0000_0000;

    fn config(gp_unit_bytes: u8, fp_volatile: u8) -> BackendConfig {
        BackendConfig::with_volatility(gp_unit_bytes, 8, 0, 0, fp_volatile, 2, 4, 4, true, 0)
    }

    fn reg(index: u16) -> MachineValue {
        MachineValue::Reg(MachineReg(index))
    }

    fn edge(target: u32, args: &[u16]) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: args.iter().map(|&index| reg(index)).collect(),
        }
    }

    fn binary(width: MachineFloatWidth, dst: u16, lhs: MachineValue, bits: u64) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::FloatBinary {
                width,
                op: MachineFloatBinaryOp::Mul,
                dst: MachineReg(dst),
                lhs,
                rhs: MachineValue::Imm64(bits),
            },
        }
    }

    fn float_const(dst: u16, bits: u64) -> MachineInst {
        MachineInst {
            kind: MachineInstKind::FloatConst {
                width: F64,
                dst: MachineReg(dst),
                bits,
            },
        }
    }

    fn block(
        id: u32,
        ops: collections::Vec<MachineInst>,
        terminator: MachineTerminator,
    ) -> MachineBlock {
        MachineBlock {
            id: MachineBlockId(id),
            params: collections::vec![MachineBlockParam::fp(MachineReg(FP0), F64)],
            ops,
            terminator,
        }
    }

    /// b0 enters the loop b1 -> b2 -> b1, which exits to b3. The loop reads
    /// 0.5 once and 3.0 twice, in that order.
    fn loop_blocks() -> collections::Vec<MachineBlock> {
        collections::vec![
            block(
                0,
                collections::Vec::new(),
                MachineTerminator::Jump(edge(1, &[FP0]))
            ),
            block(
                1,
                collections::vec![
                    binary(F64, FP0, reg(FP0), HALF),
                    binary(F64, FP0, reg(FP0), THREE),
                ],
                MachineTerminator::Jump(edge(2, &[FP0])),
            ),
            block(
                2,
                collections::vec![
                    binary(F64, FP0, reg(FP0), THREE),
                    MachineInst {
                        kind: MachineInstKind::FloatCompare {
                            width: F64,
                            kind: MachineCompareKind::Lt,
                            dst: MachineReg(4),
                            lhs: reg(FP0),
                            rhs: MachineValue::Imm64(HALF),
                        },
                    },
                ],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(reg(4)),
                    then_edge: edge(1, &[FP0]),
                    else_edge: edge(3, &[FP0]),
                },
            ),
            block(3, collections::Vec::new(), MachineTerminator::Return),
        ]
    }

    fn run(blocks: &mut [MachineBlock], entry: u32, config: BackendConfig) {
        let entry = MachineBlockId(entry);
        let graph = analyze_loop_graph(blocks, entry);
        hoist_loop_fp_constants(blocks, &graph, config);
    }

    fn remaining_constants(blocks: &[MachineBlock]) -> collections::Vec<u64> {
        blocks
            .iter()
            .flat_map(|block| &block.ops)
            .flat_map(|inst| fp_constants(&inst.kind))
            .map(|(_, bits)| bits)
            .collect()
    }

    #[test]
    fn carries_constants_around_the_loop_but_not_out_of_it() {
        let mut blocks = loop_blocks();
        run(&mut blocks, 0, config(8, 4));
        assert_eq!(
            blocks[0].ops,
            [float_const(FP0 + 1, THREE), float_const(FP0 + 2, HALF)]
        );
        assert!(remaining_constants(&blocks).is_empty());
        for block in &blocks[1..3] {
            let lanes: collections::Vec<_> = block.params.iter().map(|p| p.reg.0).collect();
            assert_eq!(lanes, [FP0, FP0 + 1, FP0 + 2]);
        }
        let carried = [FP0, FP0 + 1, FP0 + 2];
        assert_eq!(
            blocks[0].terminator,
            MachineTerminator::Jump(edge(1, &carried))
        );
        assert_eq!(
            blocks[2].terminator,
            MachineTerminator::Branch {
                cond: MachineBranchCond::Value(reg(4)),
                then_edge: edge(1, &carried),
                else_edge: edge(3, &[FP0]),
            }
        );
        assert_eq!(blocks[3], loop_blocks()[3]);
    }

    #[test]
    fn leaves_zero_and_comparison_operands_in_place() {
        let mut blocks = loop_blocks();
        blocks[1].ops[0] = binary(F64, FP0, reg(FP0), 0);
        let before = blocks.clone();
        run(&mut blocks, 0, config(8, 4));
        assert_eq!(blocks[0].ops, [float_const(FP0 + 1, THREE)]);
        assert_eq!(blocks[1].ops[0], before[1].ops[0]);
        assert_eq!(blocks[2].ops[1], before[2].ops[1]);
    }

    #[test]
    fn prefers_the_most_used_constant_and_never_takes_a_preserved_lane() {
        // Two volatile lanes, one of them busy. The two preserved lanes after
        // them stay untouched.
        let mut blocks = loop_blocks();
        run(&mut blocks, 0, config(8, 2));
        assert_eq!(blocks[0].ops, [float_const(FP0 + 1, THREE)]);
        assert_eq!(remaining_constants(&blocks), [HALF]);
    }

    #[test]
    fn keeps_equal_bits_of_different_widths_apart() {
        let mut blocks = loop_blocks();
        blocks[1].ops[1] = binary(MachineFloatWidth::F32, FP0 + 1, reg(FP0 + 1), HALF);
        run(&mut blocks, 0, config(8, 8));
        let widths: collections::Vec<_> = blocks[0]
            .ops
            .iter()
            .map(|inst| match inst.kind {
                MachineInstKind::FloatConst { width, bits, .. } => (width, bits),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(
            widths,
            [(F64, HALF), (MachineFloatWidth::F32, HALF), (F64, THREE)]
        );
    }

    #[test]
    fn avoids_a_lane_the_entry_jump_reads() {
        let mut blocks = loop_blocks();
        // b0 passes its loop value in the lane that would come first.
        blocks[0].terminator = MachineTerminator::Jump(edge(1, &[FP0 + 1]));
        run(&mut blocks, 0, config(8, 4));
        assert_eq!(
            blocks[0].ops,
            [float_const(FP0 + 2, THREE), float_const(FP0 + 3, HALF)]
        );
    }

    #[test]
    fn hoists_out_of_the_inner_loop_when_the_outer_one_calls() {
        // b1 is an outer loop around the self-loop b2; b3 closes it.
        let call = MachineInst {
            kind: MachineInstKind::CallRuntime(MachineCallRuntime {
                metadata: MachineConstId(0),
            }),
        };
        let mut blocks = collections::vec![
            block(
                0,
                collections::Vec::new(),
                MachineTerminator::Jump(edge(1, &[FP0]))
            ),
            block(
                1,
                collections::vec![call.clone(), binary(F64, FP0, reg(FP0), HALF)],
                MachineTerminator::Jump(edge(2, &[FP0])),
            ),
            block(
                2,
                collections::vec![binary(F64, FP0, reg(FP0), THREE)],
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(reg(4)),
                    then_edge: edge(2, &[FP0]),
                    else_edge: edge(3, &[FP0]),
                },
            ),
            block(
                3,
                collections::Vec::new(),
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(reg(4)),
                    then_edge: edge(1, &[FP0]),
                    else_edge: edge(4, &[FP0]),
                },
            ),
            block(4, collections::Vec::new(), MachineTerminator::Return),
        ];
        run(&mut blocks, 0, config(8, 4));
        assert_eq!(
            blocks[1].ops,
            [
                call,
                binary(F64, FP0, reg(FP0), HALF),
                float_const(FP0 + 1, THREE)
            ]
        );
        assert_eq!(remaining_constants(&blocks), [HALF]);
        assert_eq!(blocks[3].params.len(), 1);
    }

    #[test]
    fn refuses_unsafe_loops() {
        for case in 0..6 {
            let mut blocks = loop_blocks();
            let mut entry = 0;
            let mut target = config(8, 4);
            match case {
                // Every volatile lane is busy.
                0 => target = config(8, 1),
                // 32-bit targets.
                1 => target = config(4, 4),
                // A runtime call clobbers the volatile lanes.
                2 => blocks[2].ops.push(MachineInst {
                    kind: MachineInstKind::CallRuntime(MachineCallRuntime {
                        metadata: MachineConstId(0),
                    }),
                }),
                // The entry block can also skip the loop.
                3 => {
                    blocks[0].terminator = MachineTerminator::Branch {
                        cond: MachineBranchCond::Value(reg(4)),
                        then_edge: edge(1, &[FP0]),
                        else_edge: edge(3, &[FP0]),
                    }
                }
                // The function starts inside the loop.
                4 => entry = 1,
                // There is no loop.
                5 => blocks[2].terminator = MachineTerminator::Jump(edge(3, &[FP0])),
                _ => unreachable!(),
            }
            let before = blocks.clone();
            run(&mut blocks, entry, target);
            assert_eq!(blocks, before, "unsafe case {case}");
        }
    }
}
