//! Native runtime context and ABI-visible cached storage views.
//!
//! This is the runtime object that native lowering targets. It stays local to
//! the native runtime boundary rather than becoming part of the generic VM API.
//!
//! NOTE: This Rust struct follows the host compiler ABI. Shared lowering must
//! use the explicit target-side layout helpers in [`super::layout`] rather
//! than assuming these host offsets/strides directly.
//!
//! ### Globals raw-ptr tail
//!
//! Global values live in `Rc<GlobalCell>` owned by individual `GlobalInst`s
//! (so imported globals share storage with the exporter). Every `global.get` /
//! `global.set` in JIT code needs a `*mut u64` for the backing cell.
//!
//! To keep the JIT lowering to two machine loads per access (indexed fetch
//! then deref) without pinning a dedicated register, the per-global raw
//! pointers are cached **inline at the tail of `NativeContext`**. The single
//! allocation layout is `header | [*mut u64; globals_len]`, with the tail
//! anchored by the zero-sized [`NativeContext::globals_ptrs_tail`] marker so
//! its offset is a compile-time constant (`offset_of!`). JIT code reads one
//! entry from that tail via runtime_base + const offset + idx * ptr size, then
//! dereferences.
//!
//! [`NativeContextBox`] is the owning handle (custom alloc/dealloc because
//! the allocation size depends on `globals_len` and `Box<NativeContext>` has
//! no way to track the tail).

use crate::collections;
use tracked_alloc::rc::Rc;

use crate::{
    error::WasmError,
    module::type_defs::CompositeType,
    vm::{
        jit::entities::FunctionInst,
        jit::entities::{ModuleInst, TableDispatchMode, TableInstJit},
        jit::instance::JitInstance,
        jit::runtime::{
            code::CompiledNativeModule,
            dispatch_view::{
                NativeDispatchMetadata, NativeFixedCallTableEntry, NativeFixedCallTableView,
                SelfAbsoluteFunctionRange,
            },
            host_stack::HostStackRatio,
            layout::local_call_info_abi_layout,
        },
        native_stack,
        tag::TagIdentity,
        value::{RefValue, FUNCADDR_TOP},
    },
};

/// Runtime escape state for a single wasm invocation. Thrown wasm exceptions
/// are carried separately from host-level `WasmError` traps, which no
/// handler catches.
#[derive(Debug, Default)]
pub(crate) enum PendingEscape {
    #[default]
    None,
    /// Uncaught wasm exception — carries an `exnref` pool handle that
    /// resolves through the shared reference registry to the payload.
    Throw { exn: RefValue, tag: TagIdentity },
}

impl PendingEscape {
    #[inline]
    pub(crate) fn into_error(self, store: &JitInstance) -> Option<WasmError> {
        let Self::Throw { exn, tag } = self else {
            return None;
        };
        let world = store.instance_backref().self_id().world();
        Some(WasmError {
            repr: crate::error::ErrorRepr::Exception {
                exn: crate::RefValue::from_vm(exn, world),
                tag,
                module_tag_name: None,
            },
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NativeMemoryView {
    pub(crate) base: *mut u8,
    pub(crate) len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NativeTableView {
    pub(crate) elements_base: *mut RefValue,
    pub(crate) elements_len: usize,
}

pub(crate) use super::dispatch_view::function_kind;
pub(crate) use super::dispatch_view::CallDispatchView as NativeFunctionView;

#[cfg(sf_has_guard_pages)]
type NativeStack = crate::vm::jit::runtime::guard_pages::GuardPageStack;
#[cfg(not(sf_has_guard_pages))]
type NativeStack = collections::Vec<u64>;

#[derive(Debug)]
pub(crate) struct ActivationState {
    error: Option<WasmError>,
    pending_escape: PendingEscape,
    #[cfg(sf_has_guard_pages)]
    trap_kind: u32,
}

#[repr(C)]
#[derive(Debug)]
pub(crate) struct NativeContext {
    pub(crate) stack_end: *mut u64,
    pub(crate) mem0_base: *mut u8,
    pub(crate) mem0_size: u64,
    pub(crate) memory_views_base: *const NativeMemoryView,
    pub(crate) memory_views_len: usize,
    pub(crate) table_views_base: *const NativeTableView,
    pub(crate) table_views_len: usize,
    pub(crate) function_views_base: *const NativeFunctionView,
    pub(crate) function_views_len: usize,
    pub(crate) local_call_infos_base: *const u8,
    pub(crate) local_call_infos_len: usize,
    pub(crate) fixed_call_table_views_base: *const NativeFixedCallTableView,
    pub(crate) fixed_call_table_views_len: usize,
    pub(crate) type_canon_base: *const u32,
    pub(crate) type_canon_len: usize,
    /// Number of globals the trailing `[*mut u64]` tail holds. Fixed for the
    /// life of the context (modules cannot change their global count at
    /// runtime). Kept in the ABI-visible area for host-side bounds-checking;
    /// JIT code never reloads it.
    pub(crate) globals_len: usize,
    pub(crate) store: *mut JitInstance,
    pub(crate) current_module: *const ModuleInst,
    pub(crate) error: Option<WasmError>,
    /// Pending wasm exception / trap in transit between runtime-call entry
    /// and the handler that catches it (or the function escape path).
    pub(crate) pending_escape: PendingEscape,
    /// End of the guarded wasm-stack reservation. Only used by the
    /// guard-page signal handler to classify stack overflow faults.
    #[cfg(sf_has_guard_pages)]
    pub(crate) stack_guard_end: *mut u8,
    /// Trap kind set by the guard-page signal handler (no allocation needed).
    /// 0 = no trap, otherwise a `MachineTrapKind` trap code.
    #[cfg(sf_has_guard_pages)]
    pub(crate) trap_kind: u32,
    memory_views: collections::Vec<NativeMemoryView>,
    table_views: collections::Vec<NativeTableView>,
    function_views: collections::Vec<NativeFunctionView>,
    fixed_call_table_views: collections::Vec<NativeFixedCallTableView>,
    fixed_call_entry_tables: collections::Vec<collections::Vec<NativeFixedCallTableEntry>>,
    type_canon: Option<Rc<[u32]>>,
    synced_table_revisions: collections::Vec<Option<u64>>,
    synced_module_revision: Option<u64>,
    synced_epoch: Option<usize>,
    dispatch_gp_unit_bytes: u8,
    /// For JIT code to read: whether the last runtime call that catches left
    /// `pending_escape` set, or the number of the clause that has caught.
    pub(crate) exception_answer: u32,
    stack: Option<NativeStack>,
    stack_top: *mut u64,
    /// The code that was entered last. Holding it keeps its address from being
    /// used for other code.
    ready_code: Option<Rc<CompiledNativeModule>>,
    /// Host stack with which guests may use all of the wasm stack, once known.
    ample_host_stack: usize,
    activations: u32,
    suspended_calls: u32,
    #[cfg(sf_call_trace)]
    pub(crate) trace_stack: collections::Vec<u32>,
    /// Zero-sized anchor marking the start of the trailing raw-ptr array.
    ///
    /// Uses `[u64; 0]` rather than `[*mut u64; 0]` so the marker's alignment
    /// (8) matches the struct's natural alignment on every target —
    /// otherwise on 32-bit hosts with 8-aligned `u64` fields, the tail
    /// marker would land at a 4-aligned offset while the struct size rounds
    /// up to 8, leaving stray padding between `offset_of!(tail)` and
    /// `size_of`. JIT code addresses the tail via
    /// `size_of::<NativeContext>()`, so the two must agree; this is checked
    /// by the `_GLOBALS_TAIL_IS_LAST` const assert.
    ///
    /// The actual tail data is `[*mut u64; globals_len]` (one host pointer
    /// per global); only the *starting offset* is what this marker pins.
    pub(crate) globals_ptrs_tail: [u64; 0],
}

impl NativeContext {
    /// Allocate and initialize a runtime context, returning an owning handle.
    ///
    /// The allocation size is `size_of::<NativeContext>() + n_globals *
    /// size_of::<*mut u64>()`; the trailing raw-ptr slots are zeroed. When
    /// `store` is non-null the initial `sync_views` call pulls the per-global
    /// `raw_ptr` into the tail; otherwise the tail stays nulled.
    ///
    /// Callers pass the wasm module's `globals.len()` as `n_globals`. The
    /// count is fixed for the life of the context: modules cannot change
    /// their global count at runtime, and `sync_globals_ptrs` only
    /// overwrites existing slots.
    #[inline]
    pub(crate) fn new(
        store: *mut JitInstance,
        stack_end: *mut u64,
        n_globals: usize,
    ) -> NativeContextBox {
        NativeContextBox::new(store, stack_end, n_globals)
    }

    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    pub(crate) fn sync_views(&mut self) {
        let Some(store) = (unsafe { self.store.as_ref() }) else {
            self.clear_views();
            return;
        };
        let epoch = crate::vm::entities::view_epoch();
        if self.synced_epoch == Some(epoch)
            && self.current_module == store.module() as *const ModuleInst
        {
            return;
        }
        self.synced_epoch = Some(epoch);
        if self.current_module != store.module() as *const ModuleInst
            || self.synced_module_revision != Some(store.module_revision())
        {
            self.sync_structure(store);
        }
        self.sync_memory_views_from(store);
        self.sync_table_views_from(store);
    }

    #[inline]
    pub(crate) fn sync_memory_views(&mut self) {
        if let Some(store) = unsafe { self.store.as_ref() } {
            self.sync_memory_views_from(store);
        }
    }

    #[inline]
    pub(crate) fn sync_table_views(&mut self) {
        if let Some(store) = unsafe { self.store.as_ref() } {
            self.sync_table_views_from(store);
        }
    }

    #[inline(always)]
    pub(crate) fn enter_activation(
        &mut self,
        compiled: &CompiledNativeModule,
        stack_bytes: usize,
        host_reserve: usize,
    ) -> Result<(*mut u64, ActivationState), WasmError> {
        if self.activations != self.suspended_calls {
            return Err(WasmError::internal(
                "native activation re-entered outside a runtime call",
            ));
        }
        self.ensure_stack(compiled, stack_bytes)?;
        self.seed_local_call_infos(compiled);
        self.sync_views();
        let state = ActivationState {
            error: self.error.take(),
            pending_escape: core::mem::take(&mut self.pending_escape),
            #[cfg(sf_has_guard_pages)]
            trap_kind: core::mem::replace(&mut self.trap_kind, 0),
        };
        let base = match native_stack::remaining() {
            Some(left) if left < self.ample_host_stack => {
                self.start_on_short_stack(left, compiled.host_stack(), host_reserve)
            }
            _ => self.stack_top,
        };
        self.activations += 1;
        Ok((base, state))
    }

    /// Remember that `compiled` has been entered, with all that this needs.
    #[inline]
    pub(crate) fn mark_ready(&mut self, compiled: &Rc<CompiledNativeModule>) {
        // Tracing hooks into every entry, which only the long way does.
        if !cfg!(sf_call_trace) && !self.is_ready_code(compiled) {
            self.ready_code = Some(Rc::clone(compiled));
        }
    }

    #[inline]
    fn is_ready_code(&self, compiled: &Rc<CompiledNativeModule>) -> bool {
        let ready = self.ready_code.as_ref();
        ready.is_some_and(|ready| Rc::ptr_eq(ready, compiled))
    }

    /// Where a call of `compiled` starts if [`Self::enter_activation`] would
    /// find nothing to do for it but to count, and `None` otherwise.
    #[inline]
    pub(crate) fn ready_stack(
        &self,
        compiled: &Rc<CompiledNativeModule>,
        module: &ModuleInst,
    ) -> Option<*mut u64> {
        let unchanged = self.is_ready_code(compiled)
            && core::ptr::eq(self.current_module, module)
            && self.synced_epoch == Some(crate::vm::entities::view_epoch());
        let idle = self.activations == self.suspended_calls
            && self.error.is_none()
            && matches!(self.pending_escape, PendingEscape::None);
        #[cfg(sf_has_guard_pages)]
        let idle = idle && self.trap_kind == 0;
        if !unchanged || !idle {
            return None;
        }
        if native_stack::remaining().is_some_and(|left| left < self.ample_host_stack) {
            return None;
        }
        Some(self.stack_top)
    }

    #[inline]
    pub(crate) fn begin_ready_call(&mut self) {
        self.activations += 1;
    }

    #[inline]
    pub(crate) fn end_ready_call(&mut self) {
        self.activations -= 1;
    }

    /// Where to start with `left` bytes of host stack: so close to the end of
    /// the wasm stack that this one overflows first. Every entry needs the
    /// reserve, even of code that makes no calls.
    #[cold]
    fn start_on_short_stack(
        &mut self,
        left: usize,
        ratio: HostStackRatio,
        reserve: usize,
    ) -> *mut u64 {
        let free = self.stack_end as usize - self.stack_top as usize;
        if self.activations == 0 {
            // With the whole wasm stack free, enough now is enough always.
            self.ample_host_stack = reserve.saturating_add(ratio.host_bytes_for(free));
        }
        let usable = match left.checked_sub(reserve) {
            // Slots of the wasm stack hold up to 16 bytes.
            Some(host_bytes) => free.min(ratio.wasm_bytes_for(host_bytes) & !15),
            None => 0,
        };
        self.stack_top.wrapping_byte_add(free - usable)
    }

    #[inline(always)]
    pub(crate) fn leave_activation(&mut self, state: ActivationState) {
        self.activations -= 1;
        self.error = state.error;
        self.pending_escape = state.pending_escape;
        #[cfg(sf_has_guard_pages)]
        {
            self.trap_kind = state.trap_kind;
        }
    }

    #[inline]
    pub(crate) fn suspend_for_call(&mut self, frame_end: *mut u64) -> *mut u64 {
        self.suspended_calls += 1;
        core::mem::replace(&mut self.stack_top, frame_end)
    }

    #[inline]
    pub(crate) fn resume_from_call(&mut self, stack_top: *mut u64) {
        self.suspended_calls -= 1;
        self.stack_top = stack_top;
    }

    #[cfg(sf_has_guard_pages)]
    fn ensure_stack(
        &mut self,
        compiled: &CompiledNativeModule,
        stack_bytes: usize,
    ) -> Result<(), WasmError> {
        let max_frame_bytes = compiled.max_frame_bytes();
        let usable = self
            .stack
            .as_ref()
            .is_some_and(|stack| stack.supports(stack_bytes, max_frame_bytes));
        if !usable {
            if self.activations != 0 {
                return Err(WasmError::internal(
                    "native stack cannot be replaced during an activation",
                ));
            }
            self.stack = Some(NativeStack::new(stack_bytes, max_frame_bytes)?);
        }
        if self.activations == 0 {
            if let Some(stack) = self.stack.as_ref() {
                self.stack_top = stack.base();
                self.stack_end = stack.end();
                self.stack_guard_end = stack.guard_end();
            }
        }
        Ok(())
    }

    #[cfg(not(sf_has_guard_pages))]
    fn ensure_stack(
        &mut self,
        _compiled: &CompiledNativeModule,
        stack_bytes: usize,
    ) -> Result<(), WasmError> {
        let stack_slots = stack_bytes / core::mem::size_of::<u64>();
        let usable = self
            .stack
            .as_ref()
            .is_some_and(|stack| stack.len() >= stack_slots);
        if !usable {
            if self.activations != 0 {
                return Err(WasmError::internal(
                    "native stack cannot be replaced during an activation",
                ));
            }
            self.stack = Some(collections::vec![0u64; stack_slots]);
        }
        if self.activations == 0 {
            if let Some(stack) = self.stack.as_mut() {
                self.stack_top = stack.as_mut_ptr();
                self.stack_end = unsafe { stack.as_mut_ptr().add(stack.len()) };
            }
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn seed_local_call_infos(&mut self, compiled: &CompiledNativeModule) {
        let metadata = compiled.dispatch_metadata();
        let base = metadata.local_call_infos().base();
        let len = metadata.local_call_infos().len();
        let gp_unit_bytes = compiled.backend().gp_unit_bytes;
        if self.local_call_infos_base != base
            || self.local_call_infos_len != len
            || self.dispatch_gp_unit_bytes != gp_unit_bytes
        {
            self.dispatch_gp_unit_bytes = gp_unit_bytes;
            self.seed_dispatch_metadata(metadata);
            self.synced_table_revisions.fill(None);
            self.synced_epoch = None;
        }
    }

    #[inline]
    pub(crate) fn seed_dispatch_metadata(&mut self, metadata: &NativeDispatchMetadata) {
        self.local_call_infos_base = metadata.local_call_infos().base();
        self.local_call_infos_len = metadata.local_call_infos().len();
    }

    fn clear_views(&mut self) {
        self.current_module = core::ptr::null();
        self.synced_module_revision = None;
        self.synced_epoch = None;
        self.globals_ptrs_mut().fill(core::ptr::null_mut());
        self.mem0_base = core::ptr::null_mut();
        self.mem0_size = 0;
        self.memory_views.clear();
        self.memory_views_base = core::ptr::null();
        self.memory_views_len = 0;
        self.table_views.clear();
        self.table_views_base = core::ptr::null();
        self.table_views_len = 0;
        self.synced_table_revisions.clear();
        self.function_views.clear();
        self.function_views_base = core::ptr::null();
        self.function_views_len = 0;
        self.fixed_call_table_views.clear();
        self.fixed_call_entry_tables.clear();
        self.fixed_call_table_views_base = core::ptr::null();
        self.fixed_call_table_views_len = 0;
        self.type_canon = None;
        self.type_canon_base = core::ptr::null();
        self.type_canon_len = 0;
    }

    fn sync_structure(&mut self, store: &JitInstance) {
        let module = store.module();
        self.current_module = module as *const ModuleInst;
        self.sync_globals_ptrs(store);
        self.bind_type_canon(module);
        self.rebuild_function_views(store);

        self.memory_views.clear();
        self.memory_views
            .resize(module.memories.len(), NativeMemoryView::default());
        self.memory_views_base = if self.memory_views.is_empty() {
            core::ptr::null()
        } else {
            self.memory_views.as_ptr()
        };
        self.memory_views_len = self.memory_views.len();

        let table_count = module.tables.len();
        self.table_views.clear();
        self.table_views
            .resize(table_count, NativeTableView::default());
        self.table_views_base = if self.table_views.is_empty() {
            core::ptr::null()
        } else {
            self.table_views.as_ptr()
        };
        self.table_views_len = table_count;

        self.synced_table_revisions.clear();
        self.synced_table_revisions.resize(table_count, None);
        self.fixed_call_entry_tables
            .resize_with(table_count, collections::Vec::new);
        self.fixed_call_table_views.clear();
        self.fixed_call_table_views
            .resize(table_count, NativeFixedCallTableView::default());
        self.fixed_call_table_views_base = if self.fixed_call_table_views.is_empty() {
            core::ptr::null()
        } else {
            self.fixed_call_table_views.as_ptr()
        };
        self.fixed_call_table_views_len = table_count;

        self.synced_module_revision = Some(store.module_revision());
    }

    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    fn sync_memory_views_from(&mut self, store: &JitInstance) {
        for (view, memory) in self.memory_views.iter_mut().zip(&store.module().memories) {
            let (base, len) = memory.memory_span();
            *view = NativeMemoryView {
                base: if len == 0 {
                    core::ptr::null_mut()
                } else {
                    base
                },
                len,
            };
        }
        if let Some(view) = self.memory_views.first().copied() {
            self.mem0_base = view.base;
            self.mem0_size = view.len as u64;
        } else {
            self.mem0_base = core::ptr::null_mut();
            self.mem0_size = 0;
        }
    }

    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    fn sync_table_views_from(&mut self, store: &JitInstance) {
        let module = store.module();
        let table_count = self.table_views.len().min(module.tables.len());
        for table_idx in 0..table_count {
            let table = &module.tables[table_idx];
            let revision = table.revision();
            if self.synced_table_revisions[table_idx] == Some(revision) {
                continue;
            }
            let view = {
                let elements = table.elements();
                NativeTableView {
                    elements_base: if elements.is_empty() {
                        core::ptr::null_mut()
                    } else {
                        elements.as_ptr() as *mut RefValue
                    },
                    elements_len: elements.len(),
                }
            };
            self.table_views[table_idx] = view;
            self.rebuild_fixed_call_table(store, table_idx);
            self.synced_table_revisions[table_idx] = Some(revision);
        }
    }

    /// Repopulate the inline raw-ptr tail with the current per-global backing
    /// pointers. The tail length is fixed at allocation time and is never
    /// resized here.
    ///
    /// When `store` reports fewer globals than the tail length (should not
    /// happen for a well-formed module; instance counts are baked at
    /// construction), extra tail slots are nulled defensively.
    fn sync_globals_ptrs(&mut self, store: &JitInstance) {
        let tail = self.globals_ptrs_mut();
        let mut written = 0usize;
        for (slot, global) in tail.iter_mut().zip(store.module().globals.iter()) {
            *slot = global.raw_ptr();
            written += 1;
        }
        for slot in tail.iter_mut().skip(written) {
            *slot = core::ptr::null_mut();
        }
    }

    /// Pointer to the first inline global raw-ptr slot, or null when there
    /// are no globals. For host-side access — JIT code does not need this
    /// (it reaches the tail via constant offset from `runtime_base`).
    #[inline]
    pub(crate) fn globals_ptrs_base(&self) -> *mut *mut u64 {
        if self.globals_len == 0 {
            core::ptr::null_mut()
        } else {
            // SAFETY: the tail was allocated with `globals_len` slots and is
            // part of the same allocation as `self`.
            unsafe {
                (self as *const NativeContext as *mut u8)
                    .add(core::mem::size_of::<NativeContext>())
                    .cast::<*mut u64>()
            }
        }
    }

    /// Mutable slice over the inline raw-ptr tail.
    ///
    /// # Safety
    ///
    /// Safe to call in this crate because every `NativeContext` is
    /// constructed through [`NativeContextBox`], which allocates
    /// `globals_len` trailing slots.
    #[inline]
    fn globals_ptrs_mut(&mut self) -> &mut [*mut u64] {
        if self.globals_len == 0 {
            return &mut [];
        }
        let base = self.globals_ptrs_base();
        unsafe { core::slice::from_raw_parts_mut(base, self.globals_len) }
    }

    fn rebuild_function_views(&mut self, store: &JitInstance) {
        let module = store.module();
        let type_canon: &[u32] = self.type_canon.as_deref().unwrap_or(&[]);
        let local_len = module.functions.len();
        let self_absolute_range = store.self_absolute_range();
        let total_len = local_len
            .checked_add(self_absolute_range.count)
            .expect("function-view length overflow");
        let mut function_views: collections::Vec<_> = module
            .functions
            .iter()
            .enumerate()
            .map(|(local_index, func)| {
                let is_local = matches!(func, FunctionInst::Local { .. });
                let (kind, local_target) = if is_local {
                    (function_kind::LOCAL, local_index as u32)
                } else {
                    (function_kind::EXTERNAL, u32::MAX)
                };
                let func_type = func.func_type();
                let type_canon = match func {
                    FunctionInst::Local { type_index, .. } => type_canon
                        .get(*type_index as usize)
                        .copied()
                        .unwrap_or(u32::MAX),
                    _ => module
                        .types
                        .as_slice()
                        .iter()
                        .position(|candidate| {
                            matches!(
                                &candidate.composite,
                                CompositeType::Func(candidate_func)
                                    if candidate_func.as_ref() == func_type
                            )
                        })
                        .and_then(|index| type_canon.get(index).copied())
                        .unwrap_or(u32::MAX),
                };
                NativeFunctionView {
                    kind,
                    type_canon,
                    local_target,
                }
            })
            .collect();

        function_views.resize(
            total_len,
            NativeFunctionView {
                kind: function_kind::EXTERNAL,
                type_canon: u32::MAX,
                local_target: u32::MAX,
            },
        );
        for local_index in 0..local_len {
            let Some(funcaddr) = store.funcaddr_for_local_index(local_index) else {
                continue;
            };
            let encoded = FUNCADDR_TOP
                .checked_sub(funcaddr)
                .expect("registered funcaddr exceeds the encoding range");
            let Some(delta) = encoded.checked_sub(self_absolute_range.base) else {
                // Host functions may be appended after native compilation.
                // Their newer absolute addresses sit below the baked range
                // and fall back, while their local handles use the prefix.
                continue;
            };
            if delta >= self_absolute_range.count {
                continue;
            }
            function_views[local_len + delta] = function_views[local_index];
        }

        self.function_views = function_views;
        self.function_views_base = if self.function_views.is_empty() {
            core::ptr::null()
        } else {
            self.function_views.as_ptr()
        };
        // This remains the local-handle discriminator. The owner-private
        // absolute views live in the allocation's suffix and are addressed by
        // generated code only after its baked range check.
        self.function_views_len = local_len;
    }

    fn rebuild_fixed_call_table(&mut self, store: &JitInstance, table_idx: usize) {
        let module = store.module();
        let mut entry_table = core::mem::take(&mut self.fixed_call_entry_tables[table_idx]);
        entry_table.clear();

        let mode = module
            .table_dispatch_modes
            .get(table_idx)
            .copied()
            .unwrap_or(TableDispatchMode::Generic);
        if matches!(
            mode,
            TableDispatchMode::FixedLocalOnly { .. } | TableDispatchMode::Cached
        ) {
            let self_absolute_range = store.self_absolute_range();
            let elements = module.tables[table_idx].elements();
            entry_table.reserve(elements.len());
            for handle in elements.iter().copied() {
                let entry =
                    match self.function_view_for_dispatch_handle(handle, self_absolute_range) {
                        Some(view) => NativeFixedCallTableEntry {
                            type_canon: view.type_canon,
                            local_target: view.local_target,
                            entry: self.local_call_entry_word(view.local_target) as u64,
                        },
                        None => NativeFixedCallTableEntry {
                            type_canon: u32::MAX,
                            local_target: u32::MAX,
                            entry: 0,
                        },
                    };
                entry_table.push(entry);
            }
        }

        self.fixed_call_table_views[table_idx] = NativeFixedCallTableView {
            entry_base: entry_table.as_ptr(),
            len: entry_table.len(),
        };
        self.fixed_call_entry_tables[table_idx] = entry_table;
    }

    /// The local function a table element names, if any. Private tables hold
    /// local handles (`0..local_len`); shared tables hold absolute handles,
    /// which name this instance's own functions only inside its baked
    /// self-absolute range and map into the function views' suffix exactly
    /// as generated code maps them.
    #[inline]
    fn function_view_for_dispatch_handle(
        &self,
        handle: RefValue,
        self_absolute_range: SelfAbsoluteFunctionRange,
    ) -> Option<NativeFunctionView> {
        if handle.is_null() || handle.is_special() {
            return None;
        }
        let encoded = handle.encoded();
        let index = if encoded < self.function_views_len {
            encoded
        } else {
            let delta = encoded.checked_sub(self_absolute_range.base)?;
            if delta >= self_absolute_range.count {
                return None;
            }
            self.function_views_len.checked_add(delta)?
        };
        let view = self.function_views.get(index).copied()?;
        (view.kind == function_kind::LOCAL).then_some(view)
    }

    #[inline]
    fn local_call_entry_word(&self, local_target: u32) -> usize {
        if self.local_call_infos_base.is_null()
            || (local_target as usize) >= self.local_call_infos_len
        {
            return 0;
        }
        let layout = local_call_info_abi_layout(self.dispatch_gp_unit_bytes);
        let offset = local_target as usize * layout.stride as usize + layout.entry_offset as usize;
        unsafe {
            match self.dispatch_gp_unit_bytes {
                4 => {
                    core::ptr::read_unaligned(self.local_call_infos_base.add(offset).cast::<u32>())
                        as usize
                }
                8 => {
                    core::ptr::read_unaligned(self.local_call_infos_base.add(offset).cast::<u64>())
                        as usize
                }
                _ => 0,
            }
        }
    }

    fn bind_type_canon(&mut self, module: &ModuleInst) {
        let type_canon = Rc::clone(module.type_canon());
        self.type_canon_base = if type_canon.is_empty() {
            core::ptr::null()
        } else {
            type_canon.as_ptr()
        };
        self.type_canon_len = type_canon.len();
        self.type_canon = Some(type_canon);
    }

    #[inline]
    pub(crate) fn store(&self) -> Option<&JitInstance> {
        unsafe { self.store.as_ref() }
    }

    #[inline]
    pub(crate) fn store_mut(&mut self) -> Option<&mut JitInstance> {
        unsafe { self.store.as_mut() }
    }
}

/// Owning handle for a `NativeContext` with a trailing `[*mut u64; globals_len]`
/// tail. Keeps the header and tail in one allocation so the tail lives at a
/// constant offset from `runtime_base`, which is what keeps the JIT lowering
/// for `global.get`/`global.set` to two loads per access.
///
/// The backing allocation is a `tracked_alloc::vec::Vec<u64>` — this routes
/// through the project's tracked-allocation layer (sf-nano-core must not use
/// the `alloc` crate directly). `u64`'s 8-byte alignment matches
/// `NativeContext`'s alignment, and the Vec's fixed length holds the header
/// plus `n_globals` pointer-sized tail slots (rounded up to u64 units).
/// `Box<NativeContext>` would not work here: Box's drop uses `size_of`,
/// which only sees the header, leaving the tail bytes astray.
pub(crate) struct NativeContextBox {
    /// Sized tracked-alloc backing. Indexed as `u64` for 8-byte alignment.
    /// The first `size_of::<NativeContext>() / 8` slots hold the header;
    /// the rest hold the inline globals-ptr tail. We never push/reserve, so
    /// the data pointer is stable and can be reinterpreted as
    /// `*mut NativeContext`.
    backing: tracked_alloc::vec::Vec<u64>,
}

impl NativeContextBox {
    fn new(store: *mut JitInstance, stack_end: *mut u64, n_globals: usize) -> Self {
        // Backing size in bytes: fixed header + inline raw-ptr tail.
        let header_size = core::mem::size_of::<NativeContext>();
        let ptr_size = core::mem::size_of::<*mut u64>();
        let tail_size = n_globals
            .checked_mul(ptr_size)
            .expect("NativeContext tail size overflow");
        let total_bytes = header_size
            .checked_add(tail_size)
            .expect("NativeContext allocation size overflow");
        // Round up to u64 (8-byte) units. u64's alignment (8) is the
        // alignment we need to reinterpret as `*mut NativeContext` on every
        // supported target (including armv7 where `NativeContext` contains
        // u64 fields).
        let unit = core::mem::size_of::<u64>();
        debug_assert!(core::mem::align_of::<u64>() >= core::mem::align_of::<NativeContext>());
        let backing_units = total_bytes.div_ceil(unit);
        // `vec![0u64; N]` yields a Vec of exact length N with zero-initialised
        // contents, so the tail bytes beyond the header start as null raw_ptrs
        // before the first `sync_globals_ptrs` overwrites them.
        let mut backing: tracked_alloc::vec::Vec<u64> = collections::vec![0u64; backing_units];
        let raw = backing.as_mut_ptr() as *mut NativeContext;
        assert!(
            !raw.is_null(),
            "tracked_alloc Vec returned a null data pointer",
        );

        // SAFETY: `raw` points at zero-initialised, 8-aligned memory sized
        // to hold the header + tail. We write the full header here; tail
        // bytes beyond are already zero from the Vec's initialisation.
        unsafe {
            raw.write(NativeContext {
                stack_end,
                mem0_base: core::ptr::null_mut(),
                mem0_size: 0,
                memory_views_base: core::ptr::null(),
                memory_views_len: 0,
                table_views_base: core::ptr::null(),
                table_views_len: 0,
                function_views_base: core::ptr::null(),
                function_views_len: 0,
                local_call_infos_base: core::ptr::null(),
                local_call_infos_len: 0,
                fixed_call_table_views_base: core::ptr::null(),
                fixed_call_table_views_len: 0,
                type_canon_base: core::ptr::null(),
                type_canon_len: 0,
                globals_len: n_globals,
                store,
                current_module: core::ptr::null(),
                error: None,
                pending_escape: PendingEscape::None,
                #[cfg(sf_has_guard_pages)]
                stack_guard_end: stack_end.cast(),
                #[cfg(sf_has_guard_pages)]
                trap_kind: 0,
                memory_views: collections::Vec::new(),
                table_views: collections::Vec::new(),
                function_views: collections::Vec::new(),
                fixed_call_table_views: collections::Vec::new(),
                fixed_call_entry_tables: collections::Vec::new(),
                type_canon: None,
                synced_table_revisions: collections::Vec::new(),
                synced_module_revision: None,
                synced_epoch: None,
                dispatch_gp_unit_bytes: core::mem::size_of::<usize>() as u8,
                exception_answer: 0,
                stack: None,
                stack_top: core::ptr::null_mut(),
                ample_host_stack: usize::MAX,
                activations: 0,
                ready_code: None,
                suspended_calls: 0,
                #[cfg(sf_call_trace)]
                trace_stack: collections::Vec::new(),
                globals_ptrs_tail: [0u64; 0],
            });
        }
        let mut this = Self { backing };
        this.sync_views();
        this
    }

    /// Reinterpret the backing's data pointer as `*mut NativeContext`. The
    /// pointer is stable for the life of `self` because `backing` is never
    /// resized after construction.
    #[inline]
    pub(crate) fn as_ctx_ptr(&self) -> *mut NativeContext {
        self.backing.as_ptr() as *mut NativeContext
    }
}

impl core::ops::Deref for NativeContextBox {
    type Target = NativeContext;

    #[inline]
    fn deref(&self) -> &NativeContext {
        // SAFETY: the header was initialised in `new` and the backing Vec
        // outlives any `&Self` borrow; no push/reserve ever moves it.
        unsafe { &*self.as_ctx_ptr() }
    }
}

impl core::ops::DerefMut for NativeContextBox {
    #[inline]
    fn deref_mut(&mut self) -> &mut NativeContext {
        // SAFETY: see Deref. Exclusive borrow on self implies exclusive
        // access to the underlying NativeContext.
        unsafe { &mut *self.as_ctx_ptr() }
    }
}

impl Drop for NativeContextBox {
    fn drop(&mut self) {
        // Run NativeContext's Drop on the header first (cleans up its inner
        // Vecs), then let `backing` deallocate through tracked_alloc.
        // SAFETY: the NativeContext at the backing's start was initialised
        // in `new` and has not been dropped since.
        unsafe {
            core::ptr::drop_in_place(self.as_ctx_ptr());
        }
    }
}

// The inline raw-ptr tail must sit at the very end of the struct so the
// allocated bytes past `size_of::<NativeContext>()` host the tail slots.
// `native_runtime_abi_layout` also pins `globals_ptrs_inline_offset` to
// `size_of::<NativeContext>()`, so this invariant keeps JIT addresses
// agreeing with the actual in-memory tail position on native builds.
const _GLOBALS_TAIL_IS_LAST: () = {
    assert!(
        core::mem::offset_of!(NativeContext, globals_ptrs_tail)
            == core::mem::size_of::<NativeContext>()
    );
};

pub(crate) mod ctx_offset {
    use super::NativeContext;

    #[cfg(any(test, sf_has_guard_pages))]
    pub(crate) const STACK_END: u32 = core::mem::offset_of!(NativeContext, stack_end) as u32;
    pub(crate) const MEM0_BASE: u32 = core::mem::offset_of!(NativeContext, mem0_base) as u32;
    pub(crate) const MEM0_SIZE: u32 = core::mem::offset_of!(NativeContext, mem0_size) as u32;
    #[cfg(sf_has_guard_pages)]
    pub(crate) const STACK_GUARD_END: u32 =
        core::mem::offset_of!(NativeContext, stack_guard_end) as u32;
    #[cfg(sf_has_guard_pages)]
    pub(crate) const TRAP_KIND: u32 = core::mem::offset_of!(NativeContext, trap_kind) as u32;

    #[cfg(test)]
    mod test_only {
        use super::super::NativeContext;
        pub(crate) const MEMORY_VIEWS_BASE: u32 =
            core::mem::offset_of!(NativeContext, memory_views_base) as u32;
        pub(crate) const MEMORY_VIEWS_LEN: u32 =
            core::mem::offset_of!(NativeContext, memory_views_len) as u32;
        pub(crate) const TABLE_VIEWS_BASE: u32 =
            core::mem::offset_of!(NativeContext, table_views_base) as u32;
        pub(crate) const TABLE_VIEWS_LEN: u32 =
            core::mem::offset_of!(NativeContext, table_views_len) as u32;
        pub(crate) const FUNCTION_VIEWS_BASE: u32 =
            core::mem::offset_of!(NativeContext, function_views_base) as u32;
        pub(crate) const FUNCTION_VIEWS_LEN: u32 =
            core::mem::offset_of!(NativeContext, function_views_len) as u32;
        pub(crate) const LOCAL_CALL_INFOS_BASE: u32 =
            core::mem::offset_of!(NativeContext, local_call_infos_base) as u32;
        pub(crate) const LOCAL_CALL_INFOS_LEN: u32 =
            core::mem::offset_of!(NativeContext, local_call_infos_len) as u32;
        pub(crate) const FIXED_CALL_TABLE_VIEWS_BASE: u32 =
            core::mem::offset_of!(NativeContext, fixed_call_table_views_base) as u32;
        pub(crate) const FIXED_CALL_TABLE_VIEWS_LEN: u32 =
            core::mem::offset_of!(NativeContext, fixed_call_table_views_len) as u32;
        pub(crate) const TYPE_CANON_BASE: u32 =
            core::mem::offset_of!(NativeContext, type_canon_base) as u32;
        pub(crate) const TYPE_CANON_LEN: u32 =
            core::mem::offset_of!(NativeContext, type_canon_len) as u32;
    }
    #[cfg(test)]
    pub(crate) use test_only::*;
}

#[cfg(test)]
pub(crate) mod memory_view_offset {
    use super::NativeMemoryView;

    pub(crate) const BASE: u32 = core::mem::offset_of!(NativeMemoryView, base) as u32;
    pub(crate) const LEN: u32 = core::mem::offset_of!(NativeMemoryView, len) as u32;
}

#[cfg(test)]
pub(crate) mod table_view_offset {
    use super::NativeTableView;

    pub(crate) const ELEMENTS_BASE: u32 =
        core::mem::offset_of!(NativeTableView, elements_base) as u32;
    pub(crate) const ELEMENTS_LEN: u32 =
        core::mem::offset_of!(NativeTableView, elements_len) as u32;
}

#[cfg(test)]
pub(crate) mod function_view_offset {
    use super::NativeFunctionView;

    pub(crate) const KIND: u32 = core::mem::offset_of!(NativeFunctionView, kind) as u32;
    pub(crate) const TYPE_CANON: u32 = core::mem::offset_of!(NativeFunctionView, type_canon) as u32;
    pub(crate) const LOCAL_TARGET: u32 =
        core::mem::offset_of!(NativeFunctionView, local_target) as u32;
}

#[cfg(test)]
pub(crate) mod fixed_call_table_view_offset {
    use super::NativeFixedCallTableView;

    pub(crate) const ENTRY_BASE: u32 =
        core::mem::offset_of!(NativeFixedCallTableView, entry_base) as u32;
    pub(crate) const LEN: u32 = core::mem::offset_of!(NativeFixedCallTableView, len) as u32;
}

#[cfg(test)]
mod tests {
    #[cfg(any(sf_ir_dump, sf_jitdump))]
    use tracked_alloc::string::String;
    use tracked_alloc::{boxed::Box, rc::Rc};

    use super::*;
    use crate::{
        module::{
            entities::FunctionSpec,
            type_context::TypeContext,
            type_defs::{CompositeType, DefType, FunctionType},
        },
        value_type::ValueType,
        vm::{
            entities::Caller,
            jit::{
                entities::ModuleInst,
                instance::{tests::store as test_store, JitInstance},
            },
            link::LinkRegistry,
            value::{Value, FUNCADDR_TOP},
        },
    };

    fn host_noop(
        _caller: &mut Caller<'_>,
        _args: &[Value],
        _results: &mut [Value],
    ) -> Result<(), WasmError> {
        Ok(())
    }

    fn func_def(
        params: collections::Vec<ValueType>,
        results: collections::Vec<ValueType>,
    ) -> Rc<DefType> {
        Rc::new(DefType {
            composite: CompositeType::Func(Rc::new(FunctionType::new(params, results))),
            supertypes: collections::vec![],
            is_final: true,
            rec_group: None,
        })
    }

    fn store_with_registry(module: ModuleInst, registry: &LinkRegistry) -> Box<JitInstance> {
        let (_, instance_backref) = registry.reserve_instance();
        Box::new(JitInstance::new_with_registries(
            module,
            instance_backref,
            registry.function_registry_shared(),
            registry.ref_registry_shared(),
        ))
    }

    fn module_with_local() -> ModuleInst {
        let func_type = Rc::new(FunctionType::new(collections::vec![], collections::vec![]));
        let types = TypeContext::new(collections::vec![Rc::new(DefType {
            composite: CompositeType::Func(Rc::clone(&func_type)),
            supertypes: collections::vec![],
            is_final: true,
            rec_group: None,
        })]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        module.functions.push(FunctionInst::Local {
            spec: FunctionSpec::new(func_type, 1),
            type_index: 0,
        });
        module
    }

    #[test]
    fn refresh_function_views_canonicalizes_equivalent_type_indices() {
        let types = TypeContext::new(collections::vec![
            func_def(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64],
            ),
            func_def(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64],
            ),
        ]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        module.functions.push(FunctionInst::Local {
            spec: FunctionSpec::new(
                Rc::new(FunctionType::new(
                    collections::vec![ValueType::I32],
                    collections::vec![ValueType::I64],
                )),
                1,
            ),
            type_index: 1,
        });
        let mut store = test_store(module);
        for func_idx in 0..store.module().functions.len() {
            store.register_local_function(func_idx);
        }
        let n_globals = store.module().globals.len();
        let ctx = NativeContext::new(
            (&mut *store) as *mut JitInstance,
            core::ptr::null_mut(),
            n_globals,
        );

        assert_eq!(ctx.type_canon_len, 2);
        let type_canon =
            unsafe { core::slice::from_raw_parts(ctx.type_canon_base, ctx.type_canon_len) };
        assert_eq!(type_canon, &[0, 0]);
        assert_eq!(ctx.function_views_len, 1);
        let view = unsafe { &*ctx.function_views_base };
        assert_eq!(view.type_canon, 0);
    }

    #[test]
    fn self_absolute_function_views_follow_encoded_order_after_local_prefix() {
        let registry = LinkRegistry::new();
        let dropped_encoded = {
            let mut dropped_store = store_with_registry(module_with_local(), &registry);
            let dropped_handle = dropped_store.register_local_function(0);
            assert_eq!(dropped_handle.payload(), 0);
            let funcaddr = dropped_store
                .funcaddr_for_local_index(0)
                .expect("dropped local function registration");
            FUNCADDR_TOP - funcaddr
        };

        let mut module = module_with_local();
        let func_type = Rc::new(module.functions[0].func_type().clone());
        module.functions.push(FunctionInst::Host {
            type_index: u32::MAX,
            func_type: Rc::clone(&func_type),
            callback: crate::vm::entities::HostCallback::new(host_noop),
        });
        module.functions.push(FunctionInst::Local {
            spec: FunctionSpec::new(Rc::clone(&func_type), 1),
            type_index: 0,
        });

        let mut live_store = store_with_registry(module, &registry);
        for func_idx in 0..live_store.module().functions.len() {
            live_store.register_local_function(func_idx);
        }
        let local_zero_encoded = FUNCADDR_TOP
            - live_store
                .funcaddr_for_local_index(0)
                .expect("first live local function registration");
        let host_encoded = FUNCADDR_TOP
            - live_store
                .funcaddr_for_local_index(1)
                .expect("live host function registration");
        let local_two_encoded = FUNCADDR_TOP
            - live_store
                .funcaddr_for_local_index(2)
                .expect("second live local function registration");
        live_store.finalize_self_absolute_range();
        let self_absolute_range = live_store.self_absolute_range();

        // The embedding API can append host functions after compilation. The
        // baked self range stays fixed, while the function-view prefix grows.
        let late_host_index = live_store.module().functions.len();
        live_store.module_mut().functions.push(FunctionInst::Host {
            type_index: u32::MAX,
            func_type,
            callback: crate::vm::entities::HostCallback::new(host_noop),
        });
        live_store.register_local_function(late_host_index);
        let late_host_encoded = FUNCADDR_TOP
            - live_store
                .funcaddr_for_local_index(late_host_index)
                .expect("late host function registration");
        assert_eq!(registry.function_registry_shared().borrow().len(), 5);

        let n_globals = live_store.module().globals.len();
        let ctx = NativeContext::new(
            (&mut *live_store) as *mut JitInstance,
            core::ptr::null_mut(),
            n_globals,
        );

        assert_eq!(self_absolute_range.base, local_two_encoded);
        assert_eq!(self_absolute_range.count, 3);
        assert_eq!(local_zero_encoded - self_absolute_range.base, 2);
        assert_eq!(host_encoded - self_absolute_range.base, 1);
        assert!(dropped_encoded >= self_absolute_range.base + self_absolute_range.count);
        assert!(late_host_encoded < self_absolute_range.base);

        assert_eq!(ctx.function_views_len, 4);
        assert_eq!(ctx.function_views.len(), 7);
        let prefix = &ctx.function_views[..ctx.function_views_len];
        let absolute = &ctx.function_views[ctx.function_views_len..];
        assert_eq!(absolute, &[prefix[2], prefix[1], prefix[0]]);
        assert_eq!(absolute[0].local_target, 2);
        assert_eq!(absolute[1].kind, function_kind::EXTERNAL);
        assert_eq!(absolute[2].local_target, 0);
    }

    #[test]
    fn refresh_function_views_canonicalizes_equivalent_host_signatures() {
        let types = TypeContext::new(collections::vec![
            func_def(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64],
            ),
            func_def(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64],
            ),
        ]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        module.functions.push(FunctionInst::Host {
            type_index: u32::MAX,
            func_type: Rc::new(FunctionType::new(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I64],
            )),
            callback: crate::vm::entities::HostCallback::new(host_noop),
        });
        let mut store = test_store(module);
        for func_idx in 0..store.module().functions.len() {
            store.register_local_function(func_idx);
        }
        let n_globals = store.module().globals.len();
        let ctx = NativeContext::new(
            (&mut *store) as *mut JitInstance,
            core::ptr::null_mut(),
            n_globals,
        );

        assert_eq!(ctx.type_canon_len, 2);
        assert_eq!(ctx.function_views_len, 1);
        let view = unsafe { &*ctx.function_views_base };
        assert_eq!(view.type_canon, 0);
    }
}
