//! The cells a function keeps in registers.

use core::ops::Deref;

use crate::{
    collections,
    error::WasmError,
    value_type::ValueType,
    vm::jit::{
        machine::machine_ir::MachineStorageType,
        middle::{
            cell::CellId,
            frame::FrameSlot,
            ssa_ir::ir::{CellInfo, SsaOp, SsaProgram},
        },
    },
};

use super::{lower_regalloc::value_type_storage_type, lower_util::cache_op_cell};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CachedCell {
    pub cell: CellId,
    pub home: FrameSlot,
    pub value_ty: ValueType,
    pub ty: MachineStorageType,
    pub info: CellInfo,
}

const NOT_CACHED: u16 = u16::MAX;

/// Every cell named by a cache op, in the order the ops first name them, with
/// the reverse map from cell to position in that list.
#[derive(Default)]
pub(super) struct CachedCells {
    cells: collections::Vec<CachedCell>,
    index: collections::Vec<u16>,
}

impl Deref for CachedCells {
    type Target = [CachedCell];

    fn deref(&self) -> &[CachedCell] {
        &self.cells
    }
}

impl CachedCells {
    pub(super) fn collect(program: &SsaProgram) -> Result<Self, WasmError> {
        let mut cells = collections::Vec::<CachedCell>::new();
        // Whether a cell's type comes from a value it held, which outranks its
        // declared type.
        let mut typed = collections::Vec::new();
        let mut index = collections::vec![NOT_CACHED; program.cell_homes.len()];
        for inst in program.blocks.iter().flat_map(|block| &block.ops) {
            let Some(cell) = cache_op_cell(inst) else {
                continue;
            };
            let value = match inst.op {
                SsaOp::CELL_GET_CACHE => Some(inst.result),
                SsaOp::CELL_SET_CACHE => inst.args[0].as_value(),
                _ => None,
            };
            let cell_index = usize::from(cell.0);
            let position = index
                .get_mut(cell_index)
                .ok_or_else(|| WasmError::internal("cell has no frame home"))?;
            if *position == NOT_CACHED {
                *position = u16::try_from(cells.len())
                    .ok()
                    .filter(|position| *position != NOT_CACHED)
                    .ok_or_else(|| WasmError::internal("too many cached cells"))?;
                let value_ty = match value {
                    Some(value) => program.value_types.get(value.0 as usize),
                    None => program.cell_types.get(cell_index),
                }
                .copied()
                .unwrap_or(ValueType::I32);
                cells.push(CachedCell {
                    cell,
                    home: program.cell_homes[cell_index],
                    value_ty,
                    ty: value_type_storage_type(value_ty),
                    info: program
                        .cell_info
                        .get(cell_index)
                        .copied()
                        .unwrap_or_default(),
                });
                typed.push(value.is_some());
            } else if let Some(value) = value {
                let position = usize::from(*position);
                if !typed[position] {
                    let value_ty = program
                        .value_types
                        .get(value.0 as usize)
                        .copied()
                        .unwrap_or(ValueType::I32);
                    cells[position].value_ty = value_ty;
                    cells[position].ty = value_type_storage_type(value_ty);
                    typed[position] = true;
                }
            }
        }
        Ok(Self { cells, index })
    }

    #[inline]
    pub(super) fn index_of(&self, cell: CellId) -> Option<usize> {
        let position = self.index.get(usize::from(cell.0)).copied()?;
        (position != NOT_CACHED).then_some(usize::from(position))
    }
}
