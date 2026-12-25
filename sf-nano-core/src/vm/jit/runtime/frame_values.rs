//! Values next to each other in a frame, as compiled code passes them.

use crate::{
    error::WasmError,
    value_type::ValueType,
    vm::{
        jit::instance::JitInstance,
        jit::middle::frame::value_slots,
        jit::value_encoding::{try_machine_raw_to_value_in_store, value_to_machine_raw_in_store},
        value::Value,
    },
};

/// Reads or writes values one after another. Each takes the slots of its type.
pub(crate) struct FrameValues {
    next: *mut u64,
    gp_unit_bytes: u8,
}

impl FrameValues {
    /// # Safety
    ///
    /// Every value read or written must lie within a live frame, starting with
    /// one at `first`.
    #[inline]
    pub(crate) unsafe fn new(first: *mut u64, gp_unit_bytes: u8) -> Self {
        Self {
            next: first,
            gp_unit_bytes,
        }
    }

    #[inline]
    fn advance(&mut self, ty: ValueType) -> *mut u64 {
        let slot = self.next;
        self.next = slot.wrapping_add(usize::from(value_slots(ty)));
        slot
    }

    #[inline]
    pub(crate) fn read(&mut self, ty: ValueType, store: &JitInstance) -> Result<Value, WasmError> {
        let slot = self.advance(ty);
        #[cfg(sf_has_simd)]
        if ty == ValueType::V128 {
            // Safety: see `new`. A vector takes two slots.
            return Ok(Value::V128(unsafe { slot.cast::<[u8; 16]>().read() }));
        }
        // Safety: see `new`.
        let raw = unsafe { *slot };
        try_machine_raw_to_value_in_store(raw, ty, self.gp_unit_bytes, store)
    }

    /// Write `value`, whose type is `ty`.
    #[inline]
    pub(crate) fn write(&mut self, value: Value, ty: ValueType, store: &mut JitInstance) {
        let slot = self.advance(ty);
        #[cfg(sf_has_simd)]
        if let Value::V128(value) = value {
            // Safety: see `new`. A vector takes two slots.
            unsafe { slot.cast::<[u8; 16]>().write(value) };
            return;
        }
        let raw = value_to_machine_raw_in_store(value, self.gp_unit_bytes, store);
        // Safety: see `new`.
        unsafe { *slot = raw };
    }
}
