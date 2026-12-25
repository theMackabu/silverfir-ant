//! Heap-backed memory fixtures for native runtime tests, including aliasing
//! paths that deliberately do not use guard-page memory.
use crate::vm::entities::MemInst;
use crate::{config::Config, error::WasmError, utils::limits::Limits};

pub(crate) fn heap_memory(config: &Config, limits: Limits) -> Result<MemInst, WasmError> {
    MemInst::with_heap_pages(config, limits, limits.min())
}
