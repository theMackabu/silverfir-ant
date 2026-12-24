//! Which cached cells may be dirty when each block is entered.
//!
//! A cached cell is dirty when its register is newer than its frame slot. A
//! block does one of three things to a cell's dirty bit, whatever the bit was
//! on entry: carry it through, clear it, or set it. So one scan of a block's
//! ops gives its whole effect as two bit rows, and the solver only combines
//! rows. The bits only ever get set, so any visiting order reaches the same
//! least fixed point.

use crate::collections;

use crate::vm::jit::{
    machine::machine_ir::{MachineFunctionAbi, MachineParamLoc},
    middle::{
        cell::CellId,
        ssa_ir::ir::{SsaBlock, SsaCallOp, SsaOp, SsaProgram},
    },
};

use super::{
    lower_cache_layout::for_each_block_successor,
    lower_context::{CachedCell, EntryCacheParam},
    lower_util::cache_op_cell,
};

type Word = usize;

/// One row of bits per block, one bit per cached cell, stored back to back.
struct BitRows {
    row_words: usize,
    words: collections::Vec<Word>,
}

impl BitRows {
    fn new(rows: usize, bits: usize) -> Self {
        let row_words = bits.div_ceil(Word::BITS as usize);
        Self {
            row_words,
            words: collections::vec![0; rows * row_words],
        }
    }

    fn row(&self, row: usize) -> &[Word] {
        &self.words[row * self.row_words..][..self.row_words]
    }

    fn row_mut(&mut self, row: usize) -> &mut [Word] {
        &mut self.words[row * self.row_words..][..self.row_words]
    }
}

fn bit(index: usize) -> (usize, Word) {
    let width = Word::BITS as usize;
    (index / width, 1 << (index % width))
}

fn test_bit(row: &[Word], index: usize) -> bool {
    let (word, mask) = bit(index);
    row[word] & mask != 0
}

fn write_bit(row: &mut [Word], index: usize, value: bool) {
    let (word, mask) = bit(index);
    if value {
        row[word] |= mask;
    } else {
        row[word] &= !mask;
    }
}

pub(super) struct BlockEntryDirty {
    rows: BitRows,
}

impl BlockEntryDirty {
    pub(super) fn is_dirty(&self, block: usize, cached_index: usize) -> bool {
        test_bit(self.rows.row(block), cached_index)
    }
}

/// Maps a cell to its index in the function's cached-cell list.
struct CachedCellIndex(collections::Vec<u32>);

impl CachedCellIndex {
    fn new(cached_cells: &[CachedCell]) -> Self {
        let len = cached_cells
            .iter()
            .map(|cached| cached.cell.0 as usize + 1)
            .max()
            .unwrap_or(0);
        let mut index = collections::vec![u32::MAX; len];
        for (position, cached) in cached_cells.iter().enumerate() {
            index[cached.cell.0 as usize] = position as u32;
        }
        Self(index)
    }

    fn get(&self, cell: CellId) -> Option<usize> {
        let index = self.0.get(cell.0 as usize).copied()?;
        (index != u32::MAX).then_some(index as usize)
    }
}

pub(super) fn compute_block_entry_cache_dirty(
    program: &SsaProgram,
    cached_cells: &[CachedCell],
    abi: &MachineFunctionAbi,
    entry_cache_params: &[collections::Vec<EntryCacheParam>],
    is_local_func: &[bool],
    call_preserved_cache_candidates: &[bool],
) -> BlockEntryDirty {
    let block_count = program.blocks.len();
    let mut entry_dirty = BitRows::new(block_count, cached_cells.len());
    if block_count == 0 || cached_cells.is_empty() {
        return BlockEntryDirty { rows: entry_dirty };
    }

    let cell_index = CachedCellIndex::new(cached_cells);
    let mut register_params = BitRows::new(1, cached_cells.len());
    for loc in &abi.param_locs {
        match *loc {
            MachineParamLoc::Frame { .. } => {}
            MachineParamLoc::GpArg { param_index, .. }
            | MachineParamLoc::GpArgPair { param_index, .. }
            | MachineParamLoc::FpArg { param_index, .. } => {
                if let Some(index) = cell_index.get(CellId(param_index)) {
                    write_bit(register_params.row_mut(0), index, true);
                }
            }
        }
    }
    let mut call_preserved = BitRows::new(1, cached_cells.len());
    for (index, &preserved) in call_preserved_cache_candidates.iter().enumerate() {
        write_bit(call_preserved.row_mut(0), index, preserved);
    }
    let scan = BlockScan {
        program,
        cell_index: &cell_index,
        is_local_func,
        register_params: register_params.row(0),
        call_preserved: call_preserved.row(0),
    };

    let entry_index = program.entry.as_usize();
    if let Some(entries) = entry_cache_params.get(entry_index) {
        for entry in entries.iter().filter(|entry| entry.needs_value) {
            let index = usize::from(entry.cached_index);
            if test_bit(scan.register_params, index) {
                write_bit(entry_dirty.row_mut(entry_index), index, true);
            }
        }
    }

    let mut entry_cells = BitRows::new(block_count, cached_cells.len());
    let mut carried = BitRows::new(block_count, cached_cells.len());
    let mut set = BitRows::new(block_count, cached_cells.len());
    let mut resident = BitRows::new(1, cached_cells.len());
    for (block_index, block) in program.blocks.iter().enumerate() {
        if let Some(cells) = program.block_entry_cached_cells.get(block_index) {
            for index in cells.iter().filter_map(|&cell| cell_index.get(cell)) {
                write_bit(entry_cells.row_mut(block_index), index, true);
            }
        }
        let entry_cells = entry_cells.row(block_index);
        carried.row_mut(block_index).copy_from_slice(entry_cells);
        resident.row_mut(0).copy_from_slice(entry_cells);
        scan.run(
            block,
            resident.row_mut(0),
            carried.row_mut(block_index),
            set.row_mut(block_index),
        );
    }

    let mut queued = collections::vec![true; block_count];
    let mut worklist: collections::Vec<usize> = (0..block_count).rev().collect();
    while let Some(block_index) = worklist.pop() {
        queued[block_index] = false;
        for_each_block_successor(&program.blocks[block_index].terminator, |successor| {
            if successor == entry_index || successor >= block_count {
                return;
            }
            let mut changed = false;
            for word in 0..entry_dirty.row_words {
                let exit = set.row(block_index)[word]
                    | (carried.row(block_index)[word] & entry_dirty.row(block_index)[word]);
                let target = &mut entry_dirty.row_mut(successor)[word];
                let next = *target | (exit & entry_cells.row(successor)[word]);
                changed |= next != *target;
                *target = next;
            }
            if changed && !queued[successor] {
                queued[successor] = true;
                worklist.push(successor);
            }
        });
    }

    BlockEntryDirty { rows: entry_dirty }
}

/// What every block scan reads.
struct BlockScan<'a> {
    program: &'a SsaProgram,
    cell_index: &'a CachedCellIndex,
    is_local_func: &'a [bool],
    /// Cells holding a parameter that arrives in a register, so its frame slot
    /// is stale until the first store.
    register_params: &'a [Word],
    /// Cells whose lane outlives a direct call to a local function.
    call_preserved: &'a [Word],
}

impl BlockScan<'_> {
    /// Reduces a block's ops to the dirty bits it carries through and the ones
    /// it sets. `resident` and `carried` start as the block's entry cells, and
    /// `set` starts empty.
    fn run(&self, block: &SsaBlock, resident: &mut [Word], carried: &mut [Word], set: &mut [Word]) {
        let is_entry = block.id == self.program.entry;
        for inst in &block.ops {
            if inst.op == SsaOp::CALL {
                // The call boundary saves every dirty cell.
                carried.fill(0);
                set.fill(0);
                if is_direct_local_ssa_call(self.program, self.is_local_func, inst.meta) {
                    for (word, preserved) in resident.iter_mut().zip(self.call_preserved) {
                        *word &= preserved;
                    }
                } else {
                    resident.fill(0);
                }
                continue;
            }
            let Some(index) = cache_op_cell(inst).and_then(|cell| self.cell_index.get(cell)) else {
                continue;
            };
            let dirty = match inst.op {
                SsaOp::CELL_SET_CACHE => true,
                SsaOp::CELL_DROP_CACHE => false,
                // A cell already in its lane keeps its state.
                _ if test_bit(resident, index) => continue,
                SsaOp::CELL_RESERVE_CACHE => false,
                _ => is_entry && test_bit(self.register_params, index),
            };
            write_bit(resident, index, inst.op != SsaOp::CELL_DROP_CACHE);
            write_bit(carried, index, false);
            write_bit(set, index, dirty);
        }
    }
}

/// Value-carry classification: a call whose continuation can receive caches
/// still holding their VALUES — a direct call to a local JIT body, matching
/// the residency solver's nomination, the plan's call survival, and
/// `prepare_cached_cells_for_local_call`'s emission. Distinct from the layout
/// sim's `is_local_jit_call` (lower_cache_layout), which additionally credits
/// fixed-local-only indirect calls: that one governs LANE-ASSIGNMENT stability
/// (a lane kept assigned across the call so the post-call reload lands in the
/// same lane), not value survival — measured worth 1.3k instructions on
/// sqlite, so the two classifications diverge on purpose.
fn is_direct_local_ssa_call(program: &SsaProgram, is_local_func: &[bool], call_index: u16) -> bool {
    match program.call_ops.get(call_index as usize) {
        Some(SsaCallOp::CallDirect { callee, .. }) => is_local_func
            .get(*callee as usize)
            .copied()
            .unwrap_or(false),
        Some(SsaCallOp::CallIndirect { .. } | SsaCallOp::CallRef { .. }) | None => false,
    }
}
