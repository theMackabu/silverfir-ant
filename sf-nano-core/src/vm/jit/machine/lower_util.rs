use crate::collections;

use crate::{
    error::WasmError,
    vm::jit::middle::{
        cell::CellId,
        ssa_ir::{
            ir::{SsaBlock, SsaInst, SsaOp, SsaOperand, SsaProgram, SsaValue},
            uses::{visit_inst_uses, visit_terminator_uses},
        },
    },
};

/// The cell a cached-local op works on, or `None` for every other op.
#[inline]
pub(super) fn cache_op_cell(inst: &SsaInst) -> Option<CellId> {
    matches!(
        inst.op,
        SsaOp::CELL_GET_CACHE
            | SsaOp::CELL_SET_CACHE
            | SsaOp::CELL_ENSURE_CACHE
            | SsaOp::CELL_RESERVE_CACHE
            | SsaOp::CELL_DROP_CACHE
    )
    .then_some(CellId(inst.meta))
}

/// How many uses each value has left in the block being lowered.
///
/// Value ids are dense within a function, so the counts are a table indexed by
/// id. One table serves every block: `counted` lists the entries to clear.
#[derive(Default)]
pub(super) struct RemainingUses {
    counts: collections::Vec<u32>,
    counted: collections::Vec<SsaValue>,
}

impl RemainingUses {
    /// Forgets the previous block.
    fn clear(&mut self) {
        for value in self.counted.drain(..) {
            self.counts[value.0 as usize] = 0;
        }
    }

    #[inline]
    fn record(&mut self, value: SsaValue) {
        let index = value.0 as usize;
        if index >= self.counts.len() {
            self.counts.resize(index + 1, 0);
        }
        let count = &mut self.counts[index];
        if *count == 0 {
            self.counted.push(value);
        }
        *count += 1;
    }

    #[inline]
    pub(super) fn count(&self, value: SsaValue) -> u32 {
        self.counts.get(value.0 as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub(super) fn consume(&mut self, value: SsaValue) -> u32 {
        let Some(count) = self.counts.get_mut(value.0 as usize) else {
            return 0;
        };
        *count = count.saturating_sub(1);
        *count
    }
}

/// Use counts for `block`, built in `reuse`'s storage.
pub(super) fn compute_remaining_uses(
    block: &SsaBlock,
    program: &SsaProgram,
    reuse: RemainingUses,
) -> RemainingUses {
    let mut uses = reuse;
    uses.clear();
    for inst in &block.ops {
        visit_inst_uses(inst, program, &block.extra_args, |value| uses.record(value));
    }

    // Linear SSA: ops use each value once. Only the terminator's edges may use
    // a value again.
    debug_assert!(
        uses.counted.iter().all(|&value| uses.count(value) == 1),
        "an SSA-IR value has several uses within the ops of block {:?}",
        block.id,
    );

    visit_terminator_uses(&block.terminator, |value| uses.record(value));

    uses
}

pub(super) fn single_result(results: &[SsaValue]) -> Result<SsaValue, WasmError> {
    match results {
        [value] => Ok(*value),
        _ => Err(WasmError::internal(
            "machine lowering expected exactly one result".into(),
        )),
    }
}

pub(super) fn single_arg(args: &[SsaOperand]) -> Result<SsaOperand, WasmError> {
    match args {
        [value] => Ok(*value),
        _ => Err(WasmError::internal(
            "machine lowering expected exactly one argument".into(),
        )),
    }
}

pub(super) fn two_args(args: &[SsaOperand]) -> Result<(SsaOperand, SsaOperand), WasmError> {
    match args {
        [lhs, rhs] => Ok((*lhs, *rhs)),
        _ => Err(WasmError::internal(
            "machine lowering expected exactly two arguments".into(),
        )),
    }
}

pub(super) fn three_args(
    args: &[SsaOperand],
) -> Result<(SsaOperand, SsaOperand, SsaOperand), WasmError> {
    match args {
        [a, b, c] => Ok((*a, *b, *c)),
        _ => Err(WasmError::internal(
            "machine lowering expected exactly three arguments".into(),
        )),
    }
}

pub(super) fn four_args(
    args: &[SsaOperand],
) -> Result<(SsaOperand, SsaOperand, SsaOperand, SsaOperand), WasmError> {
    match args {
        [a, b, c, d] => Ok((*a, *b, *c, *d)),
        _ => Err(WasmError::internal(
            "machine lowering expected exactly four arguments".into(),
        )),
    }
}

pub(super) fn five_args(
    args: &[SsaOperand],
) -> Result<(SsaOperand, SsaOperand, SsaOperand, SsaOperand, SsaOperand), WasmError> {
    match args {
        [a, b, c, d, e] => Ok((*a, *b, *c, *d, *e)),
        _ => Err(WasmError::internal(
            "machine lowering expected exactly five arguments".into(),
        )),
    }
}
