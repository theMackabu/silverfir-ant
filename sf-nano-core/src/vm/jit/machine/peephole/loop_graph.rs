//! The control-flow graph of a function: its edges, its natural loops, and
//! where code can be placed before one.

use crate::collections;
use crate::vm::jit::machine::block_lists::BlockLists;
use crate::vm::jit::machine::machine_ir::{
    MachineBlock, MachineBlockId, MachineReg, MachineTerminator, MachineValue,
};

use super::helpers::{inst_defines, inst_uses_value, terminator_uses_reg};

pub(super) struct LoopGraph {
    pub predecessors: BlockLists,
    pub latches_by_header: BlockLists,
    /// Every natural loop, by ascending header, except one headed by the
    /// function entry: entry values arrive outside the explicit CFG.
    pub loops: collections::Vec<NaturalLoop>,
}

pub(super) struct NaturalLoop {
    pub header: usize,
    /// The loop's blocks in ascending order. The header dominates them all,
    /// so the function entry is never among them.
    pub nodes: collections::Vec<usize>,
}

pub(super) fn analyze_loop_graph(blocks: &[MachineBlock], entry: MachineBlockId) -> LoopGraph {
    // Each distinct (source, target) edge once, grouped by source.
    let mut edges = collections::Vec::with_capacity(blocks.len() * 2);
    for source in 0..blocks.len() {
        let first = edges.len();
        visit_edges(&blocks[source].terminator, |edge| {
            let Some(target) = block_index_for_id(blocks, edge.target) else {
                return;
            };
            if !edges[first..].contains(&(source, target)) {
                edges.push((source, target));
            }
        });
    }
    let successors = BlockLists::from_pairs(blocks.len(), &edges);
    let reversed = edges
        .iter()
        .map(|&(source, target)| (target, source))
        .collect::<collections::Vec<_>>();
    let predecessors = BlockLists::from_pairs(blocks.len(), &reversed);

    let is_backward =
        |&(source, target): &(usize, usize)| blocks[target].id.0 <= blocks[source].id.0;
    if !edges.iter().any(is_backward) {
        return LoopGraph {
            predecessors,
            latches_by_header: BlockLists::from_pairs(blocks.len(), &[]),
            loops: collections::Vec::new(),
        };
    }

    // A natural-loop backedge must target a block that dominates its source.
    // Merely sharing an SCC proves that the edge participates in some cycle,
    // not that its target is that cycle's header. Treating every numerically
    // backward SCC edge as a latch manufactures many overlapping pseudo-loops
    // in large irreducible components.
    let entry_index = block_index_for_id(blocks, entry);
    let immediate_dominators = entry_index
        .map(|entry| compute_immediate_dominators(&successors, &predecessors, entry))
        .unwrap_or_else(|| collections::vec![None; blocks.len()]);
    // `edges` holds each edge once, so no header lists a latch twice.
    let latches = edges
        .iter()
        .filter(|edge| is_backward(edge))
        .filter(|&&(source, target)| dominates(&immediate_dominators, target, source))
        .map(|&(source, target)| (target, source))
        .collect::<collections::Vec<_>>();

    let latches_by_header = BlockLists::from_pairs(blocks.len(), &latches);
    let loops = latches_by_header
        .iter()
        .enumerate()
        .filter(|&(header, latches)| !latches.is_empty() && Some(header) != entry_index)
        .map(|(header, latches)| NaturalLoop {
            header,
            nodes: natural_loop_nodes(header, latches, &predecessors),
        })
        .collect();

    LoopGraph {
        predecessors,
        latches_by_header,
        loops,
    }
}

fn compute_immediate_dominators(
    successors: &BlockLists,
    predecessors: &BlockLists,
    entry: usize,
) -> collections::Vec<Option<usize>> {
    let mut visited = collections::vec![false; successors.len()];
    let mut reverse_postorder = collections::Vec::with_capacity(successors.len());
    let mut dfs = collections::vec![(entry, 0usize)];
    visited[entry] = true;
    while let Some((block, next_successor)) = dfs.last_mut() {
        if let Some(&successor) = successors[*block].get(*next_successor) {
            *next_successor += 1;
            if !visited[successor] {
                visited[successor] = true;
                dfs.push((successor, 0));
            }
        } else {
            let (block, _) = dfs.pop().unwrap();
            reverse_postorder.push(block);
        }
    }
    reverse_postorder.reverse();

    let mut rpo_index = collections::vec![usize::MAX; successors.len()];
    for (index, &block) in reverse_postorder.iter().enumerate() {
        rpo_index[block] = index;
    }
    let mut idom = collections::vec![None; successors.len()];
    idom[entry] = Some(entry);
    let mut changed = true;
    while changed {
        changed = false;
        for &block in reverse_postorder.iter().skip(1) {
            let mut reachable_predecessors = predecessors[block]
                .iter()
                .copied()
                .filter(|predecessor| idom[*predecessor].is_some());
            let Some(mut new_idom) = reachable_predecessors.next() else {
                continue;
            };
            for predecessor in reachable_predecessors {
                new_idom = intersect_dominators(&idom, &rpo_index, predecessor, new_idom);
            }
            if idom[block] != Some(new_idom) {
                idom[block] = Some(new_idom);
                changed = true;
            }
        }
    }

    idom
}

fn intersect_dominators(
    idom: &[Option<usize>],
    rpo_index: &[usize],
    mut lhs: usize,
    mut rhs: usize,
) -> usize {
    while lhs != rhs {
        while rpo_index[lhs] > rpo_index[rhs] {
            lhs = idom[lhs].expect("reachable block must have an immediate dominator");
        }
        while rpo_index[rhs] > rpo_index[lhs] {
            rhs = idom[rhs].expect("reachable block must have an immediate dominator");
        }
    }
    lhs
}

fn dominates(idom: &[Option<usize>], dominator: usize, mut block: usize) -> bool {
    if idom.get(block).copied().flatten().is_none() {
        return false;
    }
    loop {
        if block == dominator {
            return true;
        }
        let Some(parent) = idom[block] else {
            return false;
        };
        if parent == block {
            return false;
        }
        block = parent;
    }
}

fn natural_loop_nodes(
    header: usize,
    latches: &[usize],
    predecessors: &BlockLists,
) -> collections::Vec<usize> {
    if latches.iter().all(|&latch| latch == header) {
        return collections::vec![header];
    }
    // Most loops occupy a small fraction of a function. Keep compact visited
    // bits and collect discovered nodes directly instead of scanning every
    // block again to build the result. Preserve ascending order for callers.
    let mut included = collections::vec![0u64; predecessors.len().div_ceil(64)];
    included[header / 64] |= 1u64 << (header % 64);
    let mut nodes = collections::vec![header];
    let mut pending = collections::Vec::new();
    for &latch in latches {
        let bit = 1u64 << (latch % 64);
        if included[latch / 64] & bit == 0 {
            included[latch / 64] |= bit;
            nodes.push(latch);
            pending.push(latch);
        }
    }
    while let Some(block) = pending.pop() {
        if block == header {
            continue;
        }
        for &predecessor in &predecessors[block] {
            let bit = 1u64 << (predecessor % 64);
            if included[predecessor / 64] & bit == 0 {
                included[predecessor / 64] |= bit;
                nodes.push(predecessor);
                pending.push(predecessor);
            }
        }
    }
    nodes.sort_unstable();
    nodes
}

/// The blocks entering the loop, or `None` unless each one does so by a plain
/// jump to the header. Code added at their end then runs on no path that skips
/// the loop.
pub(super) fn loop_preheaders(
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

/// Append `value` to the arguments of every edge into the loop's blocks, to
/// match a parameter already added to each of them. `entries` are the blocks
/// outside the loop with an edge into it.
pub(super) fn pass_into_loop(
    blocks: &mut [MachineBlock],
    nodes: &[usize],
    entries: &[usize],
    value: MachineReg,
) {
    let mut ids: collections::Vec<_> = nodes.iter().map(|&index| blocks[index].id).collect();
    ids.sort_unstable();
    for &source in nodes.iter().chain(entries) {
        visit_edges_mut(&mut blocks[source].terminator, |edge| {
            if ids.binary_search(&edge.target).is_ok() {
                edge.args.push(MachineValue::Reg(value));
            }
        });
    }
}

pub(super) fn block_mentions_reg(block: &MachineBlock, reg: MachineReg) -> bool {
    block.params.iter().any(|param| param.reg == reg)
        || block
            .ops
            .iter()
            .any(|inst| inst_defines(&inst.kind, reg) || inst_uses_value(&inst.kind, reg))
        || terminator_uses_reg(&block.terminator, reg)
}

pub(super) fn block_index_for_id(blocks: &[MachineBlock], id: MachineBlockId) -> Option<usize> {
    let index = id.as_usize();
    if blocks.get(index).is_some_and(|block| block.id == id) {
        Some(index)
    } else {
        blocks.iter().position(|block| block.id == id)
    }
}

pub(super) fn visit_edges(
    terminator: &MachineTerminator,
    mut visit: impl FnMut(&crate::vm::jit::machine::machine_ir::MachineEdge),
) {
    match terminator {
        MachineTerminator::Jump(edge) => visit(edge),
        MachineTerminator::Branch {
            then_edge,
            else_edge,
            ..
        } => {
            visit(then_edge);
            visit(else_edge);
        }
        MachineTerminator::JumpTable { entries, .. } => {
            for edge in entries {
                visit(edge);
            }
        }
        MachineTerminator::Call {
            success, on_throw, ..
        } => {
            visit(success);
            if let Some(edge) = on_throw {
                visit(edge);
            }
        }
        MachineTerminator::TailCall { .. }
        | MachineTerminator::Return
        | MachineTerminator::ReturnScalar { .. }
        | MachineTerminator::Trap { .. } => {}
    }
}

pub(super) fn visit_edges_mut(
    terminator: &mut MachineTerminator,
    mut visit: impl FnMut(&mut crate::vm::jit::machine::machine_ir::MachineEdge),
) {
    match terminator {
        MachineTerminator::Jump(edge) => visit(edge),
        MachineTerminator::Branch {
            then_edge,
            else_edge,
            ..
        } => {
            visit(then_edge);
            visit(else_edge);
        }
        MachineTerminator::JumpTable { entries, .. } => {
            for edge in entries {
                visit(edge);
            }
        }
        MachineTerminator::Call {
            success, on_throw, ..
        } => {
            visit(success);
            if let Some(edge) = on_throw {
                visit(edge);
            }
        }
        MachineTerminator::TailCall { .. }
        | MachineTerminator::Return
        | MachineTerminator::ReturnScalar { .. }
        | MachineTerminator::Trap { .. } => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::machine::machine_ir::{MachineBranchCond, MachineEdge};

    fn edge(target: u32, args: &[MachineReg]) -> MachineEdge {
        MachineEdge {
            target: MachineBlockId(target),
            args: args.iter().copied().map(MachineValue::Reg).collect(),
        }
    }

    #[test]
    fn natural_loop_members_are_sorted_unique_and_stop_at_the_header() {
        let predecessors = BlockLists::from_pairs(
            194,
            &[
                (64, 0),
                (64, 65),
                (64, 130),
                (65, 64),
                (129, 65),
                (129, 130),
                (130, 129),
                (130, 64),
                (193, 64),
            ],
        );
        assert_eq!(
            natural_loop_nodes(64, &[130, 65, 130, 193, 64], &predecessors),
            collections::vec![64, 65, 129, 130, 193],
        );
        assert_eq!(
            natural_loop_nodes(64, &[64, 64], &predecessors),
            collections::vec![64]
        );
        assert_eq!(
            natural_loop_nodes(64, &[], &predecessors),
            collections::vec![64]
        );
    }

    #[test]
    fn acyclic_backward_edge_is_not_a_loop_latch() {
        let blocks = collections::vec![
            MachineBlock {
                id: MachineBlockId(0),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Return,
            },
            MachineBlock {
                id: MachineBlockId(1),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Jump(edge(0, &[])),
            },
        ];

        let loop_graph = analyze_loop_graph(&blocks, MachineBlockId(0));

        assert!(loop_graph
            .latches_by_header
            .iter()
            .all(|latches| latches.is_empty()));
        assert_eq!(&loop_graph.predecessors[0], &[1]);
    }

    #[test]
    fn irreducible_scc_edges_are_not_natural_loop_latches() {
        let blocks = collections::vec![
            MachineBlock {
                id: MachineBlockId(0),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(1, &[]),
                    else_edge: edge(2, &[]),
                },
            },
            MachineBlock {
                id: MachineBlockId(1),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Jump(edge(3, &[])),
            },
            MachineBlock {
                id: MachineBlockId(2),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Jump(edge(3, &[])),
            },
            MachineBlock {
                id: MachineBlockId(3),
                params: collections::Vec::new(),
                ops: collections::Vec::new(),
                terminator: MachineTerminator::Branch {
                    cond: MachineBranchCond::Value(MachineValue::Imm64(1)),
                    then_edge: edge(1, &[]),
                    else_edge: edge(2, &[]),
                },
            },
        ];

        let loop_graph = analyze_loop_graph(&blocks, MachineBlockId(0));

        assert!(loop_graph
            .latches_by_header
            .iter()
            .all(|latches| latches.is_empty()));
    }
}
