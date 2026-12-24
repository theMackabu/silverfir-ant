//! Remove block parameters whose incoming values are only carried around CFG
//! cycles and never consumed.

use crate::collections;
use crate::vm::jit::machine::machine_ir::{
    MachineBlock, MachineBlockParam, MachineReg, MachineTerminator, MachineValue,
};

use super::helpers::{visit_source_values, visit_terminator_non_edge_source_regs};
use super::hoist_loop_address_bases::{block_index_for_id, visit_edges, visit_edges_mut};

/// The current block's parameters whose fate is still open, by register.
///
/// The first instruction to touch a parameter's register settles it: a read
/// makes the parameter useful, a definition hides it from the rest of the
/// block. One table serves every block in turn.
struct OpenParams {
    node_of_reg: collections::Vec<Option<usize>>,
    count: usize,
}

impl OpenParams {
    fn get(&self, reg: MachineReg) -> Option<usize> {
        self.node_of_reg.get(usize::from(reg.0)).copied().flatten()
    }

    fn insert(&mut self, reg: MachineReg, node: usize) {
        let displaced = self.node_of_reg[usize::from(reg.0)].replace(node);
        self.count += usize::from(displaced.is_none());
    }

    fn settle(&mut self, reg: MachineReg) -> Option<usize> {
        let node = self.node_of_reg.get_mut(usize::from(reg.0))?.take();
        self.count -= usize::from(node.is_some());
        node
    }
}

pub(super) fn eliminate_dead_params(blocks: &mut [MachineBlock]) {
    // Parameters of all blocks are numbered consecutively, as graph nodes.
    let mut param_offsets = collections::Vec::with_capacity(blocks.len() + 1);
    let mut param_count = 0;
    let mut reg_count = 0;
    param_offsets.push(0);
    for block in blocks.iter() {
        param_count += block.params.len();
        param_offsets.push(param_count);
        for param in &block.params {
            reg_count = reg_count.max(usize::from(param.reg.0) + 1);
        }
    }
    if param_count == 0 {
        return;
    }

    let mut useful = collections::vec![false; param_count];
    let mut open = OpenParams {
        node_of_reg: collections::vec![None; reg_count],
        count: 0,
    };

    // A source parameter carried to a target parameter is useful exactly when
    // the target is useful. Each target heads a linked list of its sources, so
    // propagation is a worklist walk rather than repeated full-CFG scans.
    let mut dependency_head = collections::vec![usize::MAX; param_count];
    let mut dependencies = collections::Vec::<(usize, usize)>::new();

    for (block_index, block) in blocks.iter().enumerate() {
        for (param_index, param) in block.params.iter().enumerate() {
            // A call result placed in its cached cell's lane binds that
            // register twice in the continuation, as a value and as the
            // cell. Both arguments are the register itself, so the last
            // binding stands for it and the earlier one is dead.
            open.insert(param.reg, param_offsets[block_index] + param_index);
        }

        // Uses are visited before definitions so an instruction that reads
        // and overwrites the same register still consumes the parameter.
        for inst in &block.ops {
            if open.count == 0 {
                break;
            }
            visit_source_values(&inst.kind, |value| {
                if let MachineValue::Reg(reg) = value {
                    if let Some(node) = open.settle(*reg) {
                        useful[node] = true;
                    }
                }
            });
            inst.kind.for_each_defined_reg(|reg| {
                open.settle(reg);
            });
        }
        if open.count == 0 {
            continue;
        }
        visit_terminator_non_edge_source_regs(&block.terminator, |reg| {
            if let Some(node) = open.settle(reg) {
                useful[node] = true;
            }
        });

        // Edge arguments are dependencies, not direct uses.
        visit_edges(&block.terminator, |edge| {
            let Some(target_index) = block_index_for_id(blocks, edge.target) else {
                return;
            };
            let target_nodes = param_offsets[target_index]..param_offsets[target_index + 1];
            for (arg_index, arg) in edge.args.iter().enumerate() {
                let MachineValue::Reg(reg) = arg else {
                    continue;
                };
                let Some(source_node) = open.get(*reg) else {
                    continue;
                };
                let target_node = target_nodes.start + arg_index;
                if target_node >= target_nodes.end {
                    useful[source_node] = true;
                    continue;
                }
                dependencies.push((source_node, dependency_head[target_node]));
                dependency_head[target_node] = dependencies.len() - 1;
            }
        });
        for param in &block.params {
            open.settle(param.reg);
        }
    }

    let mut worklist: collections::Vec<usize> = useful
        .iter()
        .enumerate()
        .filter_map(|(node, is_useful)| is_useful.then_some(node))
        .collect();
    while let Some(target_node) = worklist.pop() {
        let mut dependency = dependency_head[target_node];
        while let Some(&(source_node, next)) = dependencies.get(dependency) {
            if !useful[source_node] {
                useful[source_node] = true;
                worklist.push(source_node);
            }
            dependency = next;
        }
    }
    if useful.iter().all(|&is_useful| is_useful) {
        return;
    }

    for block_index in 0..blocks.len() {
        // Taken out so the edges can be edited while targets are looked up.
        let mut terminator = core::mem::replace(
            &mut blocks[block_index].terminator,
            MachineTerminator::Return,
        );
        visit_edges_mut(&mut terminator, |edge| {
            let Some(target_index) = block_index_for_id(blocks, edge.target) else {
                return;
            };
            debug_assert!(
                rebound_params_agree(&blocks[target_index].params, &edge.args),
                "a register bound twice must receive one value"
            );
            let target_useful =
                &useful[param_offsets[target_index]..param_offsets[target_index + 1]];
            retain_useful(&mut edge.args, target_useful);
        });
        blocks[block_index].terminator = terminator;
    }
    for (block_index, block) in blocks.iter_mut().enumerate() {
        let block_useful = &useful[param_offsets[block_index]..param_offsets[block_index + 1]];
        retain_useful(&mut block.params, block_useful);
    }
}

/// Whether parameters that share a register also share their argument.
fn rebound_params_agree(params: &[MachineBlockParam], args: &[MachineValue]) -> bool {
    params
        .iter()
        .zip(args)
        .enumerate()
        .all(|(index, (param, arg))| {
            params[..index]
                .iter()
                .zip(args)
                .all(|(earlier, earlier_arg)| earlier.reg != param.reg || earlier_arg == arg)
        })
}

/// Drop the items whose parameter is dead. Items past the parameter list stay.
fn retain_useful<T>(items: &mut collections::Vec<T>, useful: &[bool]) {
    if useful.iter().all(|&is_useful| is_useful) {
        return;
    }
    let mut index = 0;
    items.retain(|_| {
        let keep = useful.get(index).copied().unwrap_or(true);
        index += 1;
        keep
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::{
        MachineBlockId, MachineBranchCond, MachineEdge, MachineInst, MachineInstKind,
        MachineRegOwner, MachineStorageType,
    };

    fn edge(target: u32, args: &[MachineReg]) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: args.iter().copied().map(MachineValue::Reg).collect(),
        }
    }

    fn block(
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

    #[test]
    fn keeps_only_the_cell_when_a_register_is_bound_as_value_and_cell() {
        let reg = MachineReg(4);
        let mut blocks = collections::vec![
            block(
                0,
                &[reg],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(1, &[reg, reg])),
            ),
            block(
                1,
                &[reg, reg],
                collections::Vec::new(),
                MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Reg(reg)),
                    then_edge: edge(2, &[]),
                    else_edge: edge(2, &[]),
                },
            ),
            block(2, &[], collections::Vec::new(), MachineTerminator::Return),
        ];
        let cell = MachineBlockParam::gp_word(reg).with_owner(MachineRegOwner::CachedCell);
        blocks[1].params[1] = cell;

        eliminate_dead_params(&mut blocks);

        assert_eq!(blocks[1].params, collections::vec![cell]);
        assert_eq!(blocks[0].params.len(), 1);
        assert_eq!(
            blocks[0].terminator,
            MachineTerminator::Jump(edge(1, &[reg]))
        );
    }

    #[test]
    fn removes_params_only_carried_around_a_cycle() {
        let carried = MachineReg(4);
        let mut blocks = collections::vec![
            block(
                10,
                &[carried],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(30, &[carried])),
            ),
            block(
                30,
                &[carried],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(10, &[carried])),
            ),
        ];

        eliminate_dead_params(&mut blocks);

        assert!(blocks.iter().all(|block| block.params.is_empty()));
        for block in &blocks {
            let MachineTerminator::Jump(edge) = &block.terminator else {
                panic!("expected jump");
            };
            assert!(edge.args.is_empty());
        }
    }

    #[test]
    fn propagates_usefulness_back_through_multiple_edges() {
        let carried = MachineReg(4);
        let mut blocks = collections::vec![
            block(
                10,
                &[carried],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(30, &[carried])),
            ),
            block(
                30,
                &[carried],
                collections::Vec::new(),
                MachineTerminator::Jump(edge(50, &[carried])),
            ),
            block(
                50,
                &[carried],
                collections::vec![MachineInst {
                    kind: MachineInstKind::Move {
                        owner: MachineRegOwner::LinearValue,
                        ty: MachineStorageType::GpWord,
                        dst: MachineReg(5),
                        src: MachineValue::Reg(carried),
                    },
                }],
                MachineTerminator::Return,
            ),
        ];

        eliminate_dead_params(&mut blocks);

        assert!(blocks.iter().all(|block| block.params.len() == 1));
        for block in &blocks[..2] {
            let MachineTerminator::Jump(edge) = &block.terminator else {
                panic!("expected jump");
            };
            assert_eq!(edge.args.as_slice(), &[MachineValue::Reg(carried)]);
        }
    }

    #[test]
    fn ignores_uses_after_the_incoming_value_is_redefined() {
        let carried = MachineReg(4);
        let mut blocks = collections::vec![
            block(
                10,
                &[carried],
                collections::vec![MachineInst {
                    kind: MachineInstKind::Move {
                        owner: MachineRegOwner::LinearValue,
                        ty: MachineStorageType::GpWord,
                        dst: carried,
                        src: MachineValue::Imm64(1),
                    },
                }],
                MachineTerminator::Jump(edge(30, &[carried])),
            ),
            block(
                30,
                &[carried],
                collections::vec![MachineInst {
                    kind: MachineInstKind::Move {
                        owner: MachineRegOwner::LinearValue,
                        ty: MachineStorageType::GpWord,
                        dst: MachineReg(5),
                        src: MachineValue::Reg(carried),
                    },
                }],
                MachineTerminator::Return,
            ),
        ];

        eliminate_dead_params(&mut blocks);

        assert!(blocks[0].params.is_empty());
        assert_eq!(blocks[1].params.len(), 1);
        let MachineTerminator::Jump(edge) = &blocks[0].terminator else {
            panic!("expected jump");
        };
        assert_eq!(edge.args.as_slice(), &[MachineValue::Reg(carried)]);
    }

    #[test]
    fn keeps_param_used_by_branch_condition() {
        let carried = MachineReg(4);
        let mut blocks = collections::vec![block(
            10,
            &[carried],
            collections::Vec::new(),
            MachineTerminator::Branch {
                cond: MachineBranchCond::Value(MachineValue::Reg(carried)),
                then_edge: edge(20, &[]),
                else_edge: edge(30, &[]),
            },
        )];

        eliminate_dead_params(&mut blocks);

        assert_eq!(blocks[0].params.len(), 1);
    }
}
