//! Dominators of a function's blocks.
//!
//! Lengauer and Tarjan's algorithm with path compression, which takes at most
//! `edges * log(blocks)` steps. The usual iteration to a fixed point walks up
//! the dominator tree for every edge, so a long chain of blocks that all
//! branch to one label costs the square of its length, and a guest can ask for
//! that with a few bytes per block.

use super::block_lists::BlockLists;
use crate::collections;

const NONE: u32 = u32::MAX;

pub(super) struct Dominators {
    /// By block. The entry is its own dominator; an unreachable block has none.
    immediate: collections::Vec<Option<usize>>,
    /// The reachable blocks, each after its immediate dominator.
    order: collections::Vec<usize>,
}

/// One reachable block. All fields refer to blocks by their number in a
/// depth-first search from the entry.
#[derive(Clone, Copy)]
struct Node {
    parent: u32,
    semi: u32,
    /// The node with the lowest `semi` on the compressed path to `ancestor`.
    label: u32,
    /// `NONE` until the node is linked to its parent.
    ancestor: u32,
    dominator: u32,
    /// First node whose semidominator is this one, and the next such node
    /// after this one.
    bucket: u32,
    next: u32,
}

impl Dominators {
    pub(super) fn compute(
        successors: &BlockLists,
        predecessors: &BlockLists,
        entry: usize,
    ) -> Self {
        let mut immediate = collections::vec![None; successors.len()];
        if entry >= successors.len() {
            return Self {
                immediate,
                order: collections::Vec::new(),
            };
        }
        let (order, numbers, mut nodes) = number_blocks(successors, entry);

        let mut path = collections::Vec::new();
        for w in (1..nodes.len()).rev() {
            for &predecessor in &predecessors[order[w]] {
                let number = numbers[predecessor];
                if number != NONE {
                    let best = lowest_semi(&mut nodes, &mut path, number);
                    nodes[w].semi = nodes[w].semi.min(nodes[best as usize].semi);
                }
            }
            let Node { parent, semi, .. } = nodes[w];
            nodes[w].next = nodes[semi as usize].bucket;
            nodes[semi as usize].bucket = w as u32;
            nodes[w].ancestor = parent;

            let mut v = core::mem::replace(&mut nodes[parent as usize].bucket, NONE);
            while v != NONE {
                let best = lowest_semi(&mut nodes, &mut path, v);
                nodes[v as usize].dominator = if nodes[best as usize].semi < nodes[v as usize].semi
                {
                    best
                } else {
                    parent
                };
                v = nodes[v as usize].next;
            }
        }

        immediate[entry] = Some(entry);
        for w in 1..nodes.len() {
            if nodes[w].dominator != nodes[w].semi {
                nodes[w].dominator = nodes[nodes[w].dominator as usize].dominator;
            }
            immediate[order[w]] = Some(order[nodes[w].dominator as usize]);
        }
        Self { immediate, order }
    }

    pub(super) fn immediate(&self) -> &[Option<usize>] {
        &self.immediate
    }

    /// Answers [`DominatorIntervals::dominates`] without walking the tree.
    pub(super) fn intervals(&self) -> DominatorIntervals {
        let mut size = collections::vec![0u32; self.immediate.len()];
        for &block in self.order.iter().rev() {
            size[block] += 1;
            if let Some(parent) = self.immediate[block].filter(|&parent| parent != block) {
                size[parent] += size[block];
            }
        }
        // Each block takes the next free range within that of its dominator.
        let mut first = collections::vec![0u32; self.immediate.len()];
        let mut free = collections::vec![0u32; self.immediate.len()];
        for &block in &self.order {
            if let Some(parent) = self.immediate[block].filter(|&parent| parent != block) {
                first[block] = free[parent];
                free[parent] += size[block];
            }
            free[block] = first[block] + 1;
        }
        DominatorIntervals { first, size }
    }
}

/// A block dominates those whose number falls into its range.
pub(super) struct DominatorIntervals {
    first: collections::Vec<u32>,
    /// Zero for an unreachable block.
    size: collections::Vec<u32>,
}

impl DominatorIntervals {
    /// Whether every path from the entry to `block` passes `dominator`. False
    /// if either is unreachable.
    pub(super) fn dominates(&self, dominator: usize, block: usize) -> bool {
        self.size[block] != 0
            && self.first[block] >= self.first[dominator]
            && self.first[block] - self.first[dominator] < self.size[dominator]
    }
}

/// The reachable blocks in depth-first preorder, each block's number, and the
/// nodes with their parents filled in.
fn number_blocks(
    successors: &BlockLists,
    entry: usize,
) -> (
    collections::Vec<usize>,
    collections::Vec<u32>,
    collections::Vec<Node>,
) {
    let mut order = collections::Vec::with_capacity(successors.len());
    let mut numbers = collections::vec![NONE; successors.len()];
    let mut nodes = collections::Vec::with_capacity(successors.len());
    let mut enter = |block: usize, parent: u32, numbers: &mut [u32]| {
        let number = nodes.len() as u32;
        numbers[block] = number;
        order.push(block);
        nodes.push(Node {
            parent,
            semi: number,
            label: number,
            ancestor: NONE,
            dominator: 0,
            bucket: NONE,
            next: NONE,
        });
    };
    enter(entry, NONE, &mut numbers);
    let mut stack = collections::vec![(entry, 0usize)];
    while let Some((block, next)) = stack.last_mut() {
        let Some(&successor) = successors[*block].get(*next) else {
            stack.pop();
            continue;
        };
        *next += 1;
        if numbers[successor] == NONE {
            enter(successor, numbers[*block], &mut numbers);
            stack.push((successor, 0));
        }
    }
    (order, numbers, nodes)
}

/// The node with the lowest semidominator among the linked ancestors of `v`
/// below their root, or `v` itself if it is not linked yet. Shortens the path
/// for the next query. `path` is scratch space.
fn lowest_semi(nodes: &mut [Node], path: &mut collections::Vec<u32>, v: u32) -> u32 {
    if nodes[v as usize].ancestor == NONE {
        return v;
    }
    let mut node = v;
    while nodes[nodes[node as usize].ancestor as usize].ancestor != NONE {
        path.push(node);
        node = nodes[node as usize].ancestor;
    }
    while let Some(node) = path.pop() {
        let above = nodes[nodes[node as usize].ancestor as usize];
        if nodes[above.label as usize].semi < nodes[nodes[node as usize].label as usize].semi {
            nodes[node as usize].label = above.label;
        }
        nodes[node as usize].ancestor = above.ancestor;
    }
    nodes[v as usize].label
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(blocks: usize, edges: &[(usize, usize)]) -> (BlockLists, BlockLists) {
        let reversed: collections::Vec<_> = edges.iter().map(|&(a, b)| (b, a)).collect();
        (
            BlockLists::from_pairs(blocks, edges),
            BlockLists::from_pairs(blocks, &reversed),
        )
    }

    /// The blocks reachable from `entry` without passing `without`.
    fn reachable(successors: &BlockLists, entry: usize, without: usize) -> collections::Vec<bool> {
        let mut seen = collections::vec![false; successors.len()];
        let mut stack = collections::vec![entry];
        while let Some(block) = stack.pop() {
            if block != without && !core::mem::replace(&mut seen[block], true) {
                stack.extend(successors[block].iter().copied());
            }
        }
        seen
    }

    /// Checks every pair of blocks against the definition: a block dominates
    /// another one that cannot be reached without it.
    fn check(blocks: usize, edges: &[(usize, usize)], entry: usize) {
        let (successors, predecessors) = graph(blocks, edges);
        let dominators = Dominators::compute(&successors, &predecessors, entry);
        let intervals = dominators.intervals();
        let from_entry = reachable(&successors, entry, usize::MAX);
        let without: collections::Vec<_> = (0..blocks)
            .map(|block| reachable(&successors, entry, block))
            .collect();
        let dominates = |a: usize, b: usize| from_entry[b] && !without[a][b];
        for b in 0..blocks {
            for a in 0..blocks {
                assert_eq!(
                    intervals.dominates(a, b),
                    dominates(a, b),
                    "{a} over {b} in {edges:?} from {entry}"
                );
            }
            // The strict dominator that all the other ones dominate.
            let nearest = (0..blocks).find(|&a| {
                a != b
                    && dominates(a, b)
                    && (0..blocks).all(|c| c == b || !dominates(c, b) || dominates(c, a))
            });
            let expected = if b == entry { Some(entry) } else { nearest };
            assert_eq!(dominators.immediate()[b], expected, "{b} in {edges:?}");
        }
    }

    #[test]
    fn random_graphs_agree_with_the_definition() {
        let mut state = 1u64;
        let mut random = |below: usize| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize % below
        };
        for _ in 0..3000 {
            let blocks = 1 + random(12);
            let edges: collections::Vec<_> = (0..random(3 * blocks))
                .map(|_| (random(blocks), random(blocks)))
                .collect();
            check(blocks, &edges, random(blocks));
        }
    }

    #[test]
    fn a_long_chain_into_one_label() {
        let blocks = 100_000;
        let edges: collections::Vec<_> = (0..blocks - 2)
            .flat_map(|block| [(block, block + 1), (block, blocks - 1)])
            .collect();
        let (successors, predecessors) = graph(blocks, &edges);
        let dominators = Dominators::compute(&successors, &predecessors, 0);
        assert_eq!(dominators.immediate()[blocks - 1], Some(0));
        assert_eq!(dominators.immediate()[blocks - 2], Some(blocks - 3));
        let intervals = dominators.intervals();
        assert!(intervals.dominates(1, blocks - 2));
        assert!(!intervals.dominates(1, blocks - 1));
    }

    #[test]
    fn an_entry_that_does_not_exist_dominates_nothing() {
        let (successors, predecessors) = graph(2, &[(0, 1)]);
        let dominators = Dominators::compute(&successors, &predecessors, 2);
        assert_eq!(dominators.immediate(), &[None, None]);
        assert!(!dominators.intervals().dominates(0, 1));
    }
}
