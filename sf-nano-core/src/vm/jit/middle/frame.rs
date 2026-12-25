//! Canonical frame layout planning.
//!
//! This remains the shared Wasm/native contract:
//! - locals keep their canonical frame homes
//! - call scratch sits after locals
//! - deep stack / call payloads live in operand slots after call scratch

use crate::error::WasmError;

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
}

impl FrameLayoutPlan {
    #[inline]
    pub(crate) const fn local_slot(self, idx: u16) -> FrameSlot {
        self.locals.start.advance(idx)
    }

    #[inline]
    pub(crate) const fn operand_slot(self, idx: u16) -> FrameSlot {
        self.operands.start.advance(idx)
    }

    #[inline]
    pub(crate) const fn total_slots(self) -> u16 {
        self.operands.end().0
    }

    #[inline]
    pub(crate) const fn return_results(self, count: u16) -> FrameSpan {
        let _ = self;
        FrameSpan::new(FrameSlot(0), count)
    }
}

/// The frame of a function in a module, which may need more slots than a frame
/// can have.
pub(crate) fn plan_function_frame(
    local_count: u16,
    max_stack_height: u16,
    call_scratch_slots: u16,
) -> Result<FrameLayoutPlan, WasmError> {
    check_frame_slots(
        usize::from(local_count) + usize::from(call_scratch_slots),
        usize::from(max_stack_height),
    )?;
    Ok(plan_frame_layout(
        local_count,
        max_stack_height,
        call_scratch_slots,
    ))
}

pub(crate) fn check_frame_slots(locals: usize, max_stack_height: usize) -> Result<(), WasmError> {
    if locals.saturating_add(max_stack_height) > MAX_FRAME_SLOTS {
        return Err(WasmError::exhaustion("function needs too many stack slots"));
    }
    Ok(())
}

#[inline]
pub(crate) const fn plan_frame_layout(
    local_count: u16,
    max_stack_height: u16,
    call_scratch_slots: u16,
) -> FrameLayoutPlan {
    let locals = FrameSpan::new(FrameSlot(0), local_count);
    let frame_prefix_size = local_count;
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
        operands: FrameSpan::new(FrameSlot(operand_base), max_stack_height),
        frame_prefix_size,
    }
}
