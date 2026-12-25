//! GP lanes an op borrows while it is lowered.
//!
//! Some ops need registers that hold no SSA value, such as the address and the
//! view of a second memory. The backend sets a few lanes aside for this
//! (`BackendConfig::gp_internal_scratch`). An op that may borrow more than that
//! needs the planner to leave lanes free for it.
//!
//! Both sides use this table: the planner makes room for what it says, and
//! lowering asserts that no op borrows more.

use crate::{value_type::ValueType, vm::jit::wasm::primitive_op::PrimitiveOpKind};

/// No op borrows more than this.
pub(crate) const MAX_BORROWED_GP_LANES: usize = 2;

/// What the count for some ops depends on. `last` is the type of the op's last
/// operand. `address_stays` tells whether its first operand, the address, is in
/// a register the op may not overwrite because it holds a local.
pub(crate) trait Operands {
    fn last(&self) -> Option<ValueType>;
    fn address_stays(&self) -> bool;
}

/// The most lanes `op` may borrow at once.
pub(crate) fn borrowed_gp_lanes(op: &PrimitiveOpKind, operands: &impl Operands) -> usize {
    use PrimitiveOpKind::*;
    let lanes = match *op {
        // The address is computed in the result's register.
        I32Load { memidx, .. }
        | I64Load { memidx, .. }
        | I32Load8S { memidx, .. }
        | I32Load8U { memidx, .. }
        | I32Load16S { memidx, .. }
        | I32Load16U { memidx, .. }
        | I64Load8S { memidx, .. }
        | I64Load8U { memidx, .. }
        | I64Load16S { memidx, .. }
        | I64Load16U { memidx, .. }
        | I64Load32S { memidx, .. }
        | I64Load32U { memidx, .. } => far_memory_lanes(memidx).unwrap_or(0),
        F32Load { memidx, .. }
        | F64Load { memidx, .. }
        | I32Store { memidx, .. }
        | I64Store { memidx, .. }
        | F32Store { memidx, .. }
        | F64Store { memidx, .. }
        | I32Store8 { memidx, .. }
        | I32Store16 { memidx, .. }
        | I64Store8 { memidx, .. }
        | I64Store16 { memidx, .. }
        | I64Store32 { memidx, .. } => {
            far_memory_lanes(memidx).unwrap_or_else(|| usize::from(operands.address_stays()))
        }
        #[cfg(sf_has_simd)]
        V128Load { memidx, .. }
        | V128Store { memidx, .. }
        | SimdMemLoadV128 { memidx, .. }
        | SimdMemLoadLaneV128 { memidx, .. }
        | SimdMemStoreLaneV128 { memidx, .. } => {
            far_memory_lanes(memidx).unwrap_or_else(|| usize::from(operands.address_stays()))
        }
        // The global's address, and a reference made absolute or a raw v128.
        GlobalSet { retag, .. } => {
            1 + usize::from(retag || matches!(operands.last(), Some(ValueType::V128)))
        }
        // The widened index and the table length.
        TableSet { .. } => 2,
        GlobalGet { .. } | TableGet { .. } | TableSize { .. } => 1,
        MemorySize { mem_idx } => usize::from(mem_idx != 0),
        _ => 0,
    };
    debug_assert!(lanes <= MAX_BORROWED_GP_LANES);
    lanes
}

/// Memory 0 has its base in a fixed register. Any other memory needs a lane for
/// its view as well as one for the address.
fn far_memory_lanes(memidx: u32) -> Option<usize> {
    (memidx != 0).then_some(2)
}
