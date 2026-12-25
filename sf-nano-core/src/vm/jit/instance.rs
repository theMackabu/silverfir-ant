//! The JIT engine's runtime world.
//!
//! A `JitInstance` owns one instantiated module's entities plus the caches native
//! code addresses directly. It is JIT-owned by construction: the interpreter
//! keeps its own flat runtime state and only ever *reads* a foreign `JitInstance`
//! through a registry entry when both engines are compiled in.
//!
//! The instance owns its native context for its whole life: every activation,
//! nested or not, runs against that one context and its one wasm stack. The
//! module revision counts record-level changes (functions, globals, the
//! table and memory lists); element and byte writes go through the shared
//! entities' own cells and are tracked there.

use crate::collections;
use crate::config::Config;
use crate::vm::jit::entities::FunctionInst;
use tracked_alloc::rc::Rc;
use tracked_alloc::string::String;

use crate::vm::entities::{GlobalInst, MemInst, TableInst};
use crate::vm::jit::entities::{DataInst, ElementInst, ModuleInst};
use crate::vm::jit::gc_heap::{GcHeap, GcRef};
use crate::vm::jit::instantiate::ExportKind;
use crate::vm::jit::runtime::dispatch_view::SelfAbsoluteFunctionRange;
#[cfg(sf_has_simd)]
use crate::vm::link::SharedSimdRegistry;
use crate::vm::link::{
    alloc_exn_in, drop_caught_exn_in, keep_exn_in, FuncEntry, InstanceBackref, RefRegistryEntry,
    SharedFunctionRegistry, SharedRefRegistry,
};
use crate::vm::tag::TagIdentity;
use crate::vm::value::{RefValue, Value, FUNCADDR_TOP};
use core::cell::RefCell;

const UNREGISTERED_FUNCADDR: usize = usize::MAX;

pub(crate) struct JitInstance {
    module: ModuleInst,
    exports: collections::Vec<(String, ExportKind, usize)>,
    instance_backref: InstanceBackref,
    function_registry: SharedFunctionRegistry,
    local_funcaddrs: collections::Vec<usize>,
    /// Absolute-handle span occupied by this instance's registered functions.
    /// Linked functions retain their foreign identity and never populate it.
    self_absolute_range: SelfAbsoluteFunctionRange,
    ref_registry: SharedRefRegistry,
    #[cfg(sf_has_simd)]
    simd_registry: SharedSimdRegistry,
    gc_heap: Rc<RefCell<GcHeap>>,
    module_revision: u64,
    native_context: Option<crate::vm::jit::runtime::context::NativeContextBox>,
}

impl JitInstance {
    #[inline]
    pub(crate) fn new_with_registries(
        module: ModuleInst,
        instance_backref: InstanceBackref,
        function_registry: SharedFunctionRegistry,
        ref_registry: SharedRefRegistry,
        #[cfg(sf_has_simd)] simd_registry: SharedSimdRegistry,
    ) -> Self {
        let function_count = module.functions.len();
        function_registry.observe_local_function_count(function_count);
        Self {
            module,
            exports: collections::Vec::new(),
            instance_backref,
            function_registry,
            local_funcaddrs: collections::vec![UNREGISTERED_FUNCADDR; function_count],
            self_absolute_range: SelfAbsoluteFunctionRange::default(),
            ref_registry,
            #[cfg(sf_has_simd)]
            simd_registry,
            gc_heap: Rc::new(RefCell::new(GcHeap::new())),
            module_revision: 0,
            native_context: None,
        }
    }

    #[inline]
    pub(crate) fn instance_backref(&self) -> &InstanceBackref {
        &self.instance_backref
    }

    /// The engine configuration this store's module was created with.
    #[inline]
    pub(crate) fn config(&self) -> &Config {
        self.module.config()
    }

    #[inline]
    pub(crate) fn module(&self) -> &ModuleInst {
        &self.module
    }

    pub(crate) fn visit_host_refs(&self, visit: &mut impl FnMut(usize)) {
        for table in &self.module.tables {
            crate::host::visit_table(table, visit);
        }
        for global in &self.module.globals {
            crate::host::visit_global(global, visit);
        }
        for segment in &self.module.elements {
            for r in &segment.refs {
                crate::host::visit_ref(*r, visit);
            }
        }
        self.gc_heap().borrow().visit_host_refs(visit);
    }

    #[inline]
    pub(crate) fn module_mut(&mut self) -> &mut ModuleInst {
        self.module_revision = self.module_revision.wrapping_add(1);
        crate::vm::entities::bump_view_epoch();
        &mut self.module
    }

    #[inline]
    pub(crate) fn exports(&self) -> &[(String, ExportKind, usize)] {
        &self.exports
    }

    #[inline]
    pub(crate) fn set_exports(&mut self, exports: collections::Vec<(String, ExportKind, usize)>) {
        self.exports = exports;
    }

    #[inline]
    pub(crate) fn function(&self, idx: usize) -> &FunctionInst {
        &self.module.functions[idx]
    }

    #[inline]
    pub(crate) fn table(&self, idx: usize) -> &TableInst {
        &self.module.tables[idx]
    }

    #[inline]
    pub(crate) fn table_mut(&mut self, idx: usize) -> &mut TableInst {
        self.module_revision = self.module_revision.wrapping_add(1);
        crate::vm::entities::bump_view_epoch();
        &mut self.module.tables[idx]
    }

    #[inline]
    pub(crate) fn memory(&self, idx: usize) -> &MemInst {
        &self.module.memories[idx]
    }

    #[inline]
    pub(crate) fn memory_mut(&mut self, idx: usize) -> &mut MemInst {
        self.module_revision = self.module_revision.wrapping_add(1);
        crate::vm::entities::bump_view_epoch();
        &mut self.module.memories[idx]
    }

    #[inline]
    pub(crate) fn global(&self, idx: usize) -> &GlobalInst {
        &self.module.globals[idx]
    }

    #[inline]
    pub(crate) fn global_mut(&mut self, idx: usize) -> &mut GlobalInst {
        self.module_revision = self.module_revision.wrapping_add(1);
        crate::vm::entities::bump_view_epoch();
        &mut self.module.globals[idx]
    }

    #[inline]
    pub(crate) fn data_segment_mut(&mut self, idx: usize) -> Option<&mut DataInst> {
        self.module.data.get_mut(idx)
    }

    #[inline]
    pub(crate) fn element_segment_mut(&mut self, idx: usize) -> Option<&mut ElementInst> {
        self.module.elements.get_mut(idx)
    }

    #[inline]
    pub(crate) fn module_revision(&self) -> u64 {
        self.module_revision
    }

    #[inline]
    pub(crate) fn native_context(
        &self,
    ) -> Option<*mut crate::vm::jit::runtime::context::NativeContext> {
        self.native_context
            .as_ref()
            .map(|context| context.as_ctx_ptr())
    }

    #[inline]
    pub(crate) fn install_native_context(
        &mut self,
        context: crate::vm::jit::runtime::context::NativeContextBox,
    ) -> *mut crate::vm::jit::runtime::context::NativeContext {
        self.native_context.get_or_insert(context).as_ctx_ptr()
    }

    #[inline]
    pub(crate) fn gc_heap(&self) -> &Rc<RefCell<GcHeap>> {
        &self.gc_heap
    }

    /// Allocate a fresh exception object carrying the given tag identity and
    /// payload. The object is registry-owned, so the returned handle stays
    /// valid after this store is dropped.
    pub(crate) fn alloc_exn(
        &mut self,
        tag: TagIdentity,
        fields: collections::Vec<Value>,
    ) -> RefValue {
        alloc_exn_in(&self.ref_registry, tag, fields)
    }

    pub(crate) fn keep_exn(&self, handle: RefValue) {
        keep_exn_in(&self.ref_registry, handle);
    }

    pub(crate) fn drop_caught_exn(&self, handle: RefValue) {
        drop_caught_exn_in(&self.ref_registry, handle);
    }

    /// The tag of the exception object `handle` names, if it names one.
    pub(crate) fn exn_tag(&self, handle: RefValue) -> Option<TagIdentity> {
        match self.ref_registry.borrow().get(handle.pooled_index()?)? {
            RefRegistryEntry::Exn(exn) => Some(exn.tag),
            _ => None,
        }
    }

    pub(crate) fn register_local_function(&mut self, local_index: usize) -> RefValue {
        self.function_registry
            .observe_local_function_count(self.module.functions.len());
        let funcaddr = self.function_registry.register(FuncEntry {
            owner: self.instance_backref.self_id(),
            local_index: u32::try_from(local_index)
                .expect("local function index exceeds the funcaddr encoding"),
        });
        if self.local_funcaddrs.len() <= local_index {
            self.local_funcaddrs
                .resize(local_index + 1, UNREGISTERED_FUNCADDR);
        }
        self.local_funcaddrs[local_index] = funcaddr;
        let handle = RefValue::new(local_index);
        self.module.ensure_function_handle_capacity(local_index + 1);
        self.module.set_function_handle(local_index, handle);
        handle
    }

    #[inline]
    pub(crate) fn funcaddr_for_local_index(&self, local_index: usize) -> Option<usize> {
        let funcaddr = self.local_funcaddrs.get(local_index).copied()?;
        (funcaddr != UNREGISTERED_FUNCADDR).then_some(funcaddr)
    }

    /// Finalize the owner-private absolute-handle span after initial function
    /// registration. Linked imports carry another instance's absolute identity
    /// and never enter this range. Instantiation calls this once before native
    /// compilation.
    pub(crate) fn finalize_self_absolute_range(&mut self) {
        let self_id = self.instance_backref.self_id();
        let mut self_abs_base = usize::MAX;
        let mut self_abs_hi = 0usize;

        for local_index in 0..self.module.functions.len() {
            let Some(funcaddr) = self.funcaddr_for_local_index(local_index) else {
                continue;
            };
            let entry = self
                .function_entry_for_funcaddr(funcaddr)
                .expect("registered local function is missing from the function arena");
            assert!(
                entry.owner == self_id && entry.local_index as usize == local_index,
                "registered local function has a mismatched arena identity"
            );
            let encoded = FUNCADDR_TOP
                .checked_sub(funcaddr)
                .expect("registered funcaddr exceeds the encoding range");
            self_abs_base = self_abs_base.min(encoded);
            self_abs_hi = self_abs_hi.max(encoded);
        }

        self.self_absolute_range = if self_abs_base == usize::MAX {
            SelfAbsoluteFunctionRange::default()
        } else {
            SelfAbsoluteFunctionRange {
                base: self_abs_base,
                count: self_abs_hi - self_abs_base + 1,
            }
        };
    }

    #[inline]
    pub(crate) fn self_absolute_range(&self) -> SelfAbsoluteFunctionRange {
        self.self_absolute_range
    }

    pub(crate) fn function_entry_for_handle(&self, handle: RefValue) -> Option<FuncEntry> {
        self.function_registry.entry_for_handle(handle)
    }

    #[inline]
    pub(crate) fn function_entry_for_funcaddr(&self, funcaddr: usize) -> Option<FuncEntry> {
        self.function_registry.borrow().get(funcaddr).copied()
    }

    pub(crate) fn register_i31(&mut self, value: i32) -> RefValue {
        if let Some((idx, _)) = self.ref_registry.borrow().iter().enumerate().find(
            |(_, entry)| matches!(entry, RefRegistryEntry::I31(existing) if *existing == value),
        ) {
            return RefValue::from_pool_index(idx);
        }
        let idx = {
            let mut registry = self.ref_registry.borrow_mut();
            let idx = registry.len();
            registry.push(RefRegistryEntry::I31(value));
            idx
        };
        RefValue::from_pool_index(idx)
    }

    pub(crate) fn register_gc_ref(&mut self, gc_ref: GcRef) -> RefValue {
        let idx = {
            let mut registry = self.ref_registry.borrow_mut();
            let idx = registry.len();
            registry.push(RefRegistryEntry::Gc {
                owner: self.instance_backref.self_id(),
                gc_ref,
            });
            idx
        };
        RefValue::from_pool_index(idx)
    }

    pub(crate) fn ref_entry_for_handle(&self, handle: RefValue) -> Option<RefRegistryEntry> {
        let idx = handle.pooled_index()?;
        self.ref_registry.borrow().get(idx).cloned()
    }

    #[cfg(sf_has_simd)]
    // JitInstance a v128 payload out-of-line and return the 64-bit raw handle used by
    // the current frame/global storage ABI.
    pub(crate) fn intern_v128(&self, value: [u8; 16]) -> u64 {
        self.simd_registry.intern(value)
    }

    #[inline]
    #[cfg(sf_has_simd)]
    // Resolve a stored raw handle back into the concrete v128 payload.
    pub(crate) fn get_v128(&self, raw: u64) -> Option<[u8; 16]> {
        self.simd_registry.get(raw)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::vm::link::LinkRegistry;
    use tracked_alloc::boxed::Box;

    pub(crate) fn store(module: ModuleInst) -> Box<JitInstance> {
        let registry = LinkRegistry::new();
        let (_, instance_backref) = registry.reserve_instance();
        Box::new(JitInstance::new_with_registries(
            module,
            instance_backref,
            registry.function_registry_shared(),
            registry.ref_registry_shared(),
            #[cfg(sf_has_simd)]
            registry.simd_registry_shared(),
        ))
    }

    #[cfg(sf_interp)]
    mod interp {
        use super::*;

        fn store_with(registry: &LinkRegistry) -> alloc::boxed::Box<JitInstance> {
            let (_, instance_backref) = registry.reserve_instance();
            alloc::boxed::Box::new(JitInstance::new_with_registries(
                ModuleInst::default(),
                instance_backref,
                registry.function_registry_shared(),
                registry.ref_registry_shared(),
                #[cfg(sf_has_simd)]
                registry.simd_registry_shared(),
            ))
        }

        #[test]
        fn shared_registry_resolves_store_owned_exceptions() {
            let registry = LinkRegistry::new();
            let mut store = store_with(&registry);
            let tag = TagIdentity::mint_fresh();
            let fields = collections::vec![Value::I32(23)];
            let handle = store.alloc_exn(tag, fields.clone());

            let resolved = registry
                .arenas()
                .resolve_exn(handle)
                .expect("JitInstance-owned exception");

            assert_eq!(resolved.tag, tag);
            assert_eq!(resolved.fields, fields);
        }

        #[test]
        fn store_owned_exception_survives_its_origin_store() {
            let registry = LinkRegistry::new();
            let (handle, tag, fields) = {
                let mut store = store_with(&registry);
                let tag = TagIdentity::mint_fresh();
                let fields = collections::vec![Value::I32(41)];
                (store.alloc_exn(tag, fields.clone()), tag, fields)
            };

            let arenas = registry.arenas();
            let first = arenas
                .resolve_exn(handle)
                .expect("registry must keep the exception alive");
            let second = arenas
                .resolve_exn(handle)
                .expect("repeated resolution must retain the same object");
            assert!(Rc::ptr_eq(&first, &second));
            assert_eq!(first.tag, tag);
            assert_eq!(first.fields, fields);
        }

        #[test]
        fn exception_and_other_pooled_handles_do_not_alias() {
            let registry = LinkRegistry::new();
            let mut store = store_with(&registry);
            let i31 = store.register_i31(7);
            let arenas = registry.arenas();
            let exn = alloc_exn_in(&arenas.refs, TagIdentity::mint_fresh(), collections::vec![]);

            assert_ne!(i31, exn);
            assert!(arenas.resolve_exn(i31).is_none());
            assert!(arenas.resolve_exn(exn).is_some());
        }
    }
}
