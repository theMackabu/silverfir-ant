//! Canonical frame layout planning.
//!
//! This remains the shared Wasm/native contract:
//! - locals keep their canonical frame homes
//! - call scratch sits after locals
//! - deep stack / call payloads live in operand slots after call scratch

use crate::{error::WasmError, value_type::ValueType, vm::jit::wasm::semantic_ir::SemanticProgram};

/// Slots a vector takes in a frame. Every other value takes one.
const VECTOR_SLOTS: u16 = 2;

/// Slots one value takes in a frame.
#[inline]
pub(crate) const fn value_slots(ty: ValueType) -> u16 {
    if matches!(ty, ValueType::V128) {
        VECTOR_SLOTS
    } else {
        1
    }
}

/// Slots that values of `types` take next to each other.
pub(crate) fn slots_of(types: &[ValueType]) -> u16 {
    types.iter().map(|&ty| value_slots(ty)).sum()
}

/// Slots that `count` values take next to each other. `types` names the types
/// of the first ones; where it ends early, the rest are no vectors.
pub(crate) fn span_slots(count: u16, types: &[ValueType]) -> u16 {
    let known = types.len().min(usize::from(count));
    count - known as u16 + slots_of(&types[..known])
}

/// The most slots a frame may have. Slots are numbered with 16 bits, and one
/// that wraps around is the home of a local, maybe one that holds a reference.
/// The distance to `u16::MAX` leaves room for sums of a slot and the length of
/// a span, such as the 1000 results of a call.
pub(crate) const MAX_FRAME_SLOTS: usize = 60_000;

/// Explicit `fp[...]` frame-relative slot selected during preparation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct FrameSlot(pub u16);

impl FrameSlot {
    #[inline]
    pub(crate) const fn advance(self, slots: u16) -> Self {
        Self(self.0 + slots)
    }
}

/// Explicit contiguous `fp[...]` frame-relative range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameSpan {
    pub start: FrameSlot,
    pub count: u16,
}

impl FrameSpan {
    #[inline]
    pub(crate) const fn new(start: FrameSlot, count: u16) -> Self {
        Self { start, count }
    }

    #[inline]
    pub(crate) const fn end(self) -> FrameSlot {
        self.start.advance(self.count)
    }
}

/// Canonical frame layout for one function.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct FrameLayoutPlan {
    pub locals: FrameSpan,
    pub call_scratch: Option<FrameSpan>,
    pub operands: FrameSpan,
    /// Size of the callee-local frame prefix before native call scratch.
    pub frame_prefix_size: u16,
    /// Whether values may differ in size, so that the position of one depends
    /// on the types before it.
    pub has_vectors: bool,
}

impl FrameLayoutPlan {
    /// The homes of locals of `types`, in order.
    pub(crate) fn local_homes(
        self,
        types: &[ValueType],
    ) -> impl Iterator<Item = FrameSlot> + use<'_> {
        types.iter().scan(self.locals.start, |next, &ty| {
            let home = *next;
            *next = home.advance(value_slots(ty));
            Some(home)
        })
    }

    /// The operand slot `offset` slots above the lowest one.
    #[inline]
    pub(crate) const fn operand_slot(self, offset: u16) -> FrameSlot {
        self.operands.start.advance(offset)
    }

    /// The slot of the operand that lies on top of values of `types`.
    #[inline]
    pub(crate) fn operand_slot_above(self, types: &[ValueType]) -> FrameSlot {
        self.operand_slot(if self.has_vectors {
            slots_of(types)
        } else {
            types.len() as u16
        })
    }

    #[inline]
    pub(crate) const fn total_slots(self) -> u16 {
        self.operands.end().0
    }

    /// The first `slots` slots, where a function leaves its results.
    #[inline]
    pub(crate) const fn return_results(self, slots: u16) -> FrameSpan {
        FrameSpan::new(FrameSlot(0), slots)
    }
}

/// The frame of a decoded function, which may need more slots than a frame can
/// have.
pub(crate) fn plan_function_frame(
    semantic: &SemanticProgram,
    call_scratch_slots: u16,
) -> Result<FrameLayoutPlan, WasmError> {
    let (local_slots, operand_slots) = if semantic.has_vectors {
        let locals = semantic.local_types.iter().map(|&ty| value_slots(ty));
        (
            locals.map(usize::from).sum(),
            usize::from(semantic.max_stack_height) * usize::from(VECTOR_SLOTS),
        )
    } else {
        (
            usize::from(semantic.local_count),
            usize::from(semantic.max_stack_height),
        )
    };
    check_frame_slots(local_slots + usize::from(call_scratch_slots), operand_slots)?;
    Ok(FrameLayoutPlan {
        has_vectors: semantic.has_vectors,
        ..plan_frame_layout(local_slots as u16, operand_slots as u16, call_scratch_slots)
    })
}

/// Fails if a frame cannot have that many slots.
pub(crate) fn check_frame_slots(locals: usize, operands: usize) -> Result<(), WasmError> {
    if locals.saturating_add(operands) > MAX_FRAME_SLOTS {
        return Err(WasmError::exhaustion("function needs too many stack slots"));
    }
    Ok(())
}

#[inline]
pub(crate) const fn plan_frame_layout(
    local_slots: u16,
    max_operand_slots: u16,
    call_scratch_slots: u16,
) -> FrameLayoutPlan {
    let locals = FrameSpan::new(FrameSlot(0), local_slots);
    let frame_prefix_size = local_slots;
    let call_scratch = if call_scratch_slots == 0 {
        None
    } else {
        Some(FrameSpan::new(
            FrameSlot(frame_prefix_size),
            call_scratch_slots,
        ))
    };
    let operand_base = frame_prefix_size + call_scratch_slots;
    FrameLayoutPlan {
        locals,
        call_scratch,
        operands: FrameSpan::new(FrameSlot(operand_base), max_operand_slots),
        frame_prefix_size,
        has_vectors: false,
    }
}
