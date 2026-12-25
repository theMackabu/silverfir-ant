//! Explicit CFG formation from semantic Wasm IR.

use crate::collections;

use crate::vm::jit::wasm::{
    common::{BrTableEntry, SemanticTarget},
    primitive_op::PrimitiveOpKind,
    semantic_ir::{HandlerClause, SemanticOp, SemanticOpKind, SemanticProgram},
};

/// Explicit CFG block id used before final SSA block emission.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct CfgBlockId(pub u32);

impl CfgBlockId {
    #[inline]
    pub(crate) const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

/// One explicit semantic CFG block. Its last op decides its successors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CfgBlock {
    pub id: CfgBlockId,
    pub range: core::ops::Range<usize>,
}

/// Explicit semantic CFG used by the new middle-end pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SemanticCfg {
    pub entry: CfgBlockId,
    pub blocks: collections::Vec<CfgBlock>,
}

impl SemanticCfg {
    pub(crate) fn block_for_semantic_index(&self, semantic_index: usize) -> Option<CfgBlockId> {
        let mut lo = 0usize;
        let mut hi = self.blocks.len();
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if self.blocks[mid].range.end <= semantic_index {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        self.blocks
            .get(lo)
            .and_then(|block| block.range.contains(&semantic_index).then_some(block.id))
    }

    /// Whether `block` belongs to an exception handler. An exception enters it
    /// straight from a callee, so nothing it needs may be in a register.
    pub(crate) fn is_handler(semantic: &SemanticProgram, block: &CfgBlock) -> bool {
        matches!(
            semantic.ops[block.range.start].kind,
            SemanticOpKind::StackInFrame { .. }
        )
    }

    /// `block`'s successors in terminator edge order
    /// (Goto | BranchThen, BranchElse | BrTable(idx)).
    pub(crate) fn successors(
        &self,
        semantic: &SemanticProgram,
        block: &CfgBlock,
    ) -> collections::Vec<CfgBlockId> {
        let last = block.range.end - 1;
        let mut out = collections::Vec::new();
        for_each_semantic_successor(last, semantic.ops.len(), &semantic.ops[last], |target| {
            out.extend(self.block_for_semantic_index(target.index().as_usize()));
        });
        out
    }
}

/// Whether `block` ends in an op that never transfers control onward.
pub(crate) fn block_traps(semantic: &SemanticProgram, block: &CfgBlock) -> bool {
    matches!(
        control_kind(&semantic.ops[block.range.end - 1].kind),
        ControlKind::Trap
    )
}

/// Whether `block` ends by leaving the function, tail calls included.
pub(crate) fn block_returns(semantic: &SemanticProgram, block: &CfgBlock) -> bool {
    matches!(
        control_kind(&semantic.ops[block.range.end - 1].kind),
        ControlKind::Return
    )
}

pub(crate) fn build_semantic_cfg(semantic: &SemanticProgram) -> SemanticCfg {
    if semantic.ops.is_empty() {
        return SemanticCfg::default();
    }

    let blocks = retain_reachable_blocks(semantic, build_block_ranges(semantic))
        .into_iter()
        .enumerate()
        .map(|(block_index, range)| CfgBlock {
            id: CfgBlockId(block_index as u32),
            range,
        })
        .collect();

    SemanticCfg {
        entry: CfgBlockId(0),
        blocks,
    }
}

fn build_block_ranges(semantic: &SemanticProgram) -> collections::Vec<core::ops::Range<usize>> {
    let len = semantic.ops.len();
    let mut leaders = collections::vec![false; len + 1];
    leaders[0] = true;
    leaders[len] = true;

    for (index, op) in semantic.ops.iter().enumerate() {
        if !is_plain_fallthrough(index, semantic.ops.len(), op) {
            for_each_semantic_successor(index, semantic.ops.len(), op, |target| {
                let target_index = target.index().as_usize();
                if target_index < len {
                    leaders[target_index] = true;
                }
            });
        }

        if splits_after(&op.kind) && index + 1 < len {
            leaders[index + 1] = true;
        }
    }

    let starts = leaders
        .iter()
        .enumerate()
        .filter_map(|(index, is_leader)| is_leader.then_some(index))
        .collect::<collections::Vec<_>>();

    starts
        .windows(2)
        .filter_map(|window| {
            let start = window[0];
            let end = window[1];
            (start < end).then_some(start..end)
        })
        .collect()
}

fn retain_reachable_blocks(
    semantic: &SemanticProgram,
    block_ranges: collections::Vec<core::ops::Range<usize>>,
) -> collections::Vec<core::ops::Range<usize>> {
    if block_ranges.is_empty() {
        return block_ranges;
    }

    let semantic_to_block = build_semantic_to_block_map(semantic.ops.len(), &block_ranges);
    let mut visited = collections::vec![false; block_ranges.len()];
    let mut pending = collections::vec![0usize];

    while let Some(block_index) = pending.pop() {
        if visited.get(block_index).copied().unwrap_or(false) {
            continue;
        }
        visited[block_index] = true;

        let Some(last_semantic) = block_ranges[block_index].end.checked_sub(1) else {
            continue;
        };
        let op = &semantic.ops[last_semantic];

        for_each_semantic_successor(last_semantic, semantic.ops.len(), op, |target| {
            let target_block = semantic_to_block[target.index().as_usize()].as_usize();
            if target_block < visited.len() && !visited[target_block] {
                pending.push(target_block);
            }
        });
    }

    block_ranges
        .into_iter()
        .enumerate()
        .filter_map(|(index, range)| visited[index].then_some(range))
        .collect()
}

fn build_semantic_to_block_map(
    semantic_len: usize,
    block_ranges: &[core::ops::Range<usize>],
) -> collections::Vec<CfgBlockId> {
    let mut map = collections::vec![CfgBlockId::default(); semantic_len];
    for (block_index, range) in block_ranges.iter().enumerate() {
        for semantic_index in range.clone() {
            map[semantic_index] = CfgBlockId(block_index as u32);
        }
    }
    map
}

/// Which edge of a conditional branch falls through to the next op; the
/// opposite edge is the explicit branch target.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FallthroughEdge {
    /// The `then` edge falls through (`if`, `br_on_non_null`, `br_on_cast_fail`).
    Then,
    /// The `else` edge falls through (`br_if`, `br_on_null`, `br_on_cast`).
    Else,
}

/// How a semantic op transfers control out of its block.
///
/// This is the single source of truth for a semantic op's control behavior.
/// Successor enumeration and block-leader detection are both derived from it
/// so they cannot disagree.
enum ControlKind<'a> {
    /// Terminates the block with no successors (`unreachable`, `throw`).
    Trap,
    /// Returns from the function; no successors.
    Return,
    /// Unconditional branch to a single target.
    Goto(SemanticTarget),
    /// Conditional two-way branch to `target`, with the opposite edge falling
    /// through to the next op.
    Branch {
        target: SemanticTarget,
        fallthrough: FallthroughEdge,
    },
    /// Multi-way table branch.
    Table(&'a [BrTableEntry]),
    /// Goes to the clause that catches, or else to `otherwise`.
    Catch {
        clauses: &'a [HandlerClause],
        otherwise: Option<SemanticTarget>,
    },
    /// Falls through to the next op (or nowhere when it is the last op).
    Fallthrough,
}

fn control_kind(kind: &SemanticOpKind) -> ControlKind<'_> {
    match kind {
        SemanticOpKind::Primitive(PrimitiveOpKind::Unreachable)
        | SemanticOpKind::Throw { .. }
        | SemanticOpKind::ThrowRef => ControlKind::Trap,
        SemanticOpKind::ReturnVoid
        | SemanticOpKind::ReturnOne
        | SemanticOpKind::Return { .. }
        | SemanticOpKind::ReturnCallDirect { .. }
        | SemanticOpKind::ReturnCallIndirect { .. }
        | SemanticOpKind::ReturnCallRef { .. } => ControlKind::Return,
        SemanticOpKind::Br { target, .. } => ControlKind::Goto(*target),
        SemanticOpKind::BrIf { target, .. }
        | SemanticOpKind::BrOnNull { target, .. }
        | SemanticOpKind::BrOnCast { target, .. } => ControlKind::Branch {
            target: *target,
            fallthrough: FallthroughEdge::Else,
        },
        SemanticOpKind::OnThrow { handler } => ControlKind::Branch {
            target: *handler,
            fallthrough: FallthroughEdge::Then,
        },
        SemanticOpKind::BrOnNonNull { target, .. }
        | SemanticOpKind::BrOnCastFail { target, .. } => ControlKind::Branch {
            target: *target,
            fallthrough: FallthroughEdge::Then,
        },
        SemanticOpKind::BrTable { entries } => ControlKind::Table(entries),
        SemanticOpKind::If { else_target, .. } => ControlKind::Branch {
            target: *else_target,
            fallthrough: FallthroughEdge::Then,
        },
        SemanticOpKind::Else { end_target } => ControlKind::Goto(*end_target),
        SemanticOpKind::Catch { clauses, otherwise } => ControlKind::Catch {
            clauses,
            otherwise: *otherwise,
        },
        // Whatever a call lets out leaves the function, unless an `OnThrow`
        // follows. A `RaiseRef` has the branch to its handler behind it.
        SemanticOpKind::Primitive(_)
        | SemanticOpKind::LocalGet { .. }
        | SemanticOpKind::LocalSet { .. }
        | SemanticOpKind::LocalTee { .. }
        | SemanticOpKind::Block { .. }
        | SemanticOpKind::Loop { .. }
        | SemanticOpKind::End
        | SemanticOpKind::TryTable { .. }
        | SemanticOpKind::CallDirect { .. }
        | SemanticOpKind::CallIndirect { .. }
        | SemanticOpKind::CallRef { .. }
        | SemanticOpKind::AllocExnRef { .. }
        | SemanticOpKind::RaiseRef
        | SemanticOpKind::StackInFrame { .. } => ControlKind::Fallthrough,
    }
}

/// The next semantic op, when the current op is not the last one.
fn semantic_fallthrough(index: usize, len: usize) -> Option<SemanticTarget> {
    (index + 1 < len).then(|| SemanticTarget::new(index + 1))
}

fn for_each_semantic_successor(
    index: usize,
    len: usize,
    op: &SemanticOp,
    mut f: impl FnMut(SemanticTarget),
) {
    match control_kind(&op.kind) {
        ControlKind::Trap | ControlKind::Return => {}
        ControlKind::Goto(target) => f(target),
        ControlKind::Branch {
            target,
            fallthrough,
        } => match fallthrough {
            FallthroughEdge::Then => {
                if let Some(ft) = semantic_fallthrough(index, len) {
                    f(ft);
                }
                f(target);
            }
            FallthroughEdge::Else => {
                f(target);
                if let Some(ft) = semantic_fallthrough(index, len) {
                    f(ft);
                }
            }
        },
        ControlKind::Table(entries) => {
            for entry in entries {
                f(entry.target);
            }
        }
        ControlKind::Catch { clauses, otherwise } => {
            for clause in clauses {
                f(clause.target);
            }
            if let Some(target) = otherwise {
                f(target);
            }
        }
        ControlKind::Fallthrough => {
            if let Some(ft) = semantic_fallthrough(index, len) {
                f(ft);
            }
        }
    }
}

fn is_plain_fallthrough(index: usize, len: usize, op: &SemanticOp) -> bool {
    matches!(control_kind(&op.kind), ControlKind::Fallthrough) && index + 1 < len
}

fn splits_after(kind: &SemanticOpKind) -> bool {
    !matches!(control_kind(kind), ControlKind::Fallthrough)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::jit::wasm::semantic_ir::{SemanticOp, SemanticOpKind, SemanticProgram};

    #[test]
    fn builds_cfg_for_loop_with_its_backedge() {
        let semantic = SemanticProgram {
            local_count: 3,
            ops: collections::vec![
                SemanticOp {
                    kind: SemanticOpKind::Block {
                        params: 0,
                        results: 0
                    }
                },
                SemanticOp {
                    kind: SemanticOpKind::Loop {
                        params: 0,
                        results: 0
                    }
                },
                SemanticOp {
                    kind: SemanticOpKind::LocalGet { idx: 1 }
                },
                SemanticOp {
                    kind: SemanticOpKind::BrIf {
                        stack_drop: 0,
                        arity: 0,
                        target: SemanticTarget::new(8)
                    }
                },
                SemanticOp {
                    kind: SemanticOpKind::LocalGet { idx: 0 }
                },
                SemanticOp {
                    kind: SemanticOpKind::LocalSet { idx: 0 }
                },
                SemanticOp {
                    kind: SemanticOpKind::Br {
                        stack_drop: 0,
                        arity: 0,
                        target: SemanticTarget::new(1)
                    }
                },
                SemanticOp {
                    kind: SemanticOpKind::End
                },
                SemanticOp {
                    kind: SemanticOpKind::ReturnVoid
                },
            ],
            ..SemanticProgram::default()
        };

        let cfg = build_semantic_cfg(&semantic);

        assert_eq!(cfg.blocks.len(), 4);
        let successors = |block: usize| cfg.successors(&semantic, &cfg.blocks[block]);
        assert_eq!(
            successors(1),
            collections::vec![CfgBlockId(3), CfgBlockId(2)]
        );
        assert_eq!(successors(2), collections::vec![CfgBlockId(1)]);
    }
}
