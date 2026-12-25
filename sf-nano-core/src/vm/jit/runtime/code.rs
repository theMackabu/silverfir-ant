use core::cell::Cell;

use tracked_alloc::{boxed::Box, rc::Rc};

use crate::collections;

use crate::{
    error::WasmError,
    vm::{
        jit::backend::BackendConfig,
        jit::machine::machine_ir::{
            MachineConstData, MachineConstId, MachineFuncId, MachineFunctionAbi, MachineModule,
            MachineModuleAbi,
        },
        jit::runtime::{
            context::NativeContext, dispatch_view::NativeDispatchMetadata,
            host_stack::HostStackRatio,
        },
    },
};

/// Native entry point: identical signature across all architectures.
pub(crate) type NativeRootEntry = unsafe extern "C" fn(*mut NativeContext, *mut u64) -> u32;

pub(crate) trait CodegenModuleView: core::fmt::Debug {
    fn backend(&self) -> BackendConfig;
    #[cfg(any(sf_backend_arm64, sf_backend_x64))]
    fn memory0_is64(&self) -> Option<bool>;

    fn runtime_for(&self, id: MachineFuncId) -> Option<&MachineFunctionAbi>;
    fn const_ptr(&self, id: MachineConstId) -> Option<*const u8>;
}

#[derive(Clone, Debug)]
pub(crate) struct AlignedConstData {
    storage: Box<[u64]>,
}

impl AlignedConstData {
    pub(crate) fn new(record: &MachineConstData) -> Result<Self, WasmError> {
        if record.align as usize > core::mem::align_of::<u64>() {
            return Err(WasmError::internal(
                "machine const requires unsupported alignment",
            ));
        }

        let words = record.bytes.len().div_ceil(core::mem::size_of::<u64>());
        let mut storage = collections::vec![0u64; words.max(1)].into_boxed_slice();
        unsafe {
            core::ptr::copy_nonoverlapping(
                record.bytes.as_ptr(),
                storage.as_mut_ptr().cast::<u8>(),
                record.bytes.len(),
            );
        }
        Ok(Self { storage })
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.storage.as_ptr().cast::<u8>()
    }

    #[inline]
    pub(crate) fn words(&self) -> &[u64] {
        &self.storage
    }

    /// Rebuild a constant from the words an earlier allocation held.
    pub(crate) fn from_le_words(bytes: &[u8]) -> Self {
        let storage: collections::Vec<u64> = bytes
            .chunks_exact(8)
            .map(|word| u64::from_le_bytes(word.try_into().unwrap()))
            .collect();
        Self {
            storage: if storage.is_empty() {
                collections::vec![0u64; 1].into_boxed_slice()
            } else {
                storage.into_boxed_slice()
            },
        }
    }
}

/// Sizes the guard region under the wasm stack; only the guard-page runtime
/// consumes it.
#[cfg(sf_has_guard_pages)]
#[inline]
fn max_frame_bytes(abi: &MachineModuleAbi) -> usize {
    abi.functions
        .iter()
        .map(|function| usize::from(function.total_frame_slots) * core::mem::size_of::<u64>())
        .max()
        .unwrap_or(0)
}

#[derive(Debug)]
pub(crate) struct CompiledNativeModule {
    backend: BackendConfig,
    targets_active_backend: bool,
    module: Option<MachineModule>,
    abi: Option<MachineModuleAbi>,
    aligned_consts: collections::Vec<AlignedConstData>,
    dispatch_metadata: NativeDispatchMetadata,
    /// The largest among its functions, once they are compiled.
    host_stack: Cell<HostStackRatio>,
    #[cfg(sf_has_guard_pages)]
    max_frame_bytes: usize,
}

impl CompiledNativeModule {
    pub(crate) fn new(
        backend: BackendConfig,
        module: MachineModule,
        abi: MachineModuleAbi,
    ) -> Result<Self, WasmError> {
        if backend.is_32bit_gp_target() {
            module.validate_32bit_gp_target(backend.first_fp_reg())?;
        }
        let mut aligned_consts = collections::Vec::with_capacity(module.consts.len());
        for konst in &module.consts {
            aligned_consts.push(AlignedConstData::new(konst)?);
        }
        let dispatch_metadata = NativeDispatchMetadata::new(backend, &abi);
        #[cfg(sf_has_guard_pages)]
        let max_frame_bytes = max_frame_bytes(&abi);
        Ok(Self {
            backend,
            targets_active_backend: backend == crate::vm::jit::arch::backend_config(),
            module: Some(module),
            abi: Some(abi),
            aligned_consts,
            dispatch_metadata,
            host_stack: Cell::new(HostStackRatio::UNKNOWN),
            #[cfg(sf_has_guard_pages)]
            max_frame_bytes,
        })
    }

    pub(crate) fn from_streamed(
        backend: BackendConfig,
        abi: MachineModuleAbi,
        aligned_consts: collections::Vec<AlignedConstData>,
    ) -> Self {
        let dispatch_metadata = NativeDispatchMetadata::new(backend, &abi);
        #[cfg(sf_has_guard_pages)]
        let max_frame_bytes = max_frame_bytes(&abi);
        Self {
            backend,
            targets_active_backend: backend == crate::vm::jit::arch::backend_config(),
            module: None,
            abi: Some(abi),
            aligned_consts,
            dispatch_metadata,
            host_stack: Cell::new(HostStackRatio::UNKNOWN),
            #[cfg(sf_has_guard_pages)]
            max_frame_bytes,
        }
    }

    #[inline]
    pub(crate) const fn backend(&self) -> BackendConfig {
        self.backend
    }

    /// Whether this code was compiled for the backend the process runs.
    /// The active configuration is fixed per build, so this is decided once.
    #[inline]
    pub(crate) const fn targets_active_backend(&self) -> bool {
        self.targets_active_backend
    }

    #[inline]
    pub(crate) fn module(&self) -> &MachineModule {
        match &self.module {
            Some(module) => module,
            None => panic!("compiled machine module is not retained for this backend"),
        }
    }

    #[inline]
    pub(crate) fn abi(&self) -> &MachineModuleAbi {
        match &self.abi {
            Some(abi) => abi,
            None => panic!("compiled machine ABI is not retained for this backend"),
        }
    }

    #[cfg(sf_has_guard_pages)]
    #[inline]
    pub(crate) const fn max_frame_bytes(&self) -> usize {
        self.max_frame_bytes
    }

    #[inline]
    pub(crate) fn strip_machine_ir_for_runtime(&mut self) {
        self.module = None;
    }

    #[inline]
    pub(crate) fn const_ptr(&self, id: MachineConstId) -> Option<*const u8> {
        self.aligned_consts
            .get(id.0 as usize)
            .map(AlignedConstData::as_ptr)
    }

    #[inline]
    pub(crate) const fn dispatch_metadata(&self) -> &NativeDispatchMetadata {
        &self.dispatch_metadata
    }

    #[inline]
    pub(crate) fn aligned_consts(&self) -> &[AlignedConstData] {
        &self.aligned_consts
    }

    /// Record where the finished code's call-info table is and how much host
    /// stack its functions use.
    pub(crate) fn publish(
        &self,
        info_table: *const u8,
        host_stack: impl IntoIterator<Item = HostStackRatio>,
    ) {
        self.dispatch_metadata
            .local_call_infos()
            .publish(info_table);
        let largest = host_stack.into_iter().max();
        self.host_stack
            .set(largest.unwrap_or(HostStackRatio::NO_CALLS));
    }

    #[inline]
    pub(crate) fn host_stack(&self) -> HostStackRatio {
        self.host_stack.get()
    }
}

impl CodegenModuleView for CompiledNativeModule {
    #[inline]
    fn backend(&self) -> BackendConfig {
        self.backend
    }

    #[cfg(any(sf_backend_arm64, sf_backend_x64))]
    fn memory0_is64(&self) -> Option<bool> {
        self.abi.as_ref().and_then(|abi| abi.memory0_is64)
    }

    #[inline]
    fn runtime_for(&self, id: MachineFuncId) -> Option<&MachineFunctionAbi> {
        self.abi
            .as_ref()
            .and_then(|abi| abi.functions.get(id.0 as usize))
    }

    #[inline]
    fn const_ptr(&self, id: MachineConstId) -> Option<*const u8> {
        CompiledNativeModule::const_ptr(self, id)
    }
}

#[derive(Clone, Debug)]
pub(crate) struct NativeCode {
    compiled: Rc<CompiledNativeModule>,
    func_id: MachineFuncId,
    entry: Option<NativeRootEntry>,
}

impl NativeCode {
    #[inline]
    pub(crate) fn new(compiled: Rc<CompiledNativeModule>, func_id: MachineFuncId) -> Self {
        Self {
            compiled,
            func_id,
            entry: None,
        }
    }

    #[inline]
    pub(crate) fn with_entry(mut self, entry: Option<NativeRootEntry>) -> Self {
        self.entry = entry;
        self
    }

    #[inline]
    pub(crate) const fn func_id(&self) -> MachineFuncId {
        self.func_id
    }

    #[inline]
    pub(crate) fn compiled(&self) -> &CompiledNativeModule {
        &self.compiled
    }

    #[cfg(test)]
    pub(crate) fn compiled_rc(&self) -> &Rc<CompiledNativeModule> {
        &self.compiled
    }

    #[inline]
    pub(crate) fn native_entry(&self) -> Option<NativeRootEntry> {
        self.entry
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NativeCodeCache {
    compiled: bool,
}

impl NativeCodeCache {
    #[inline]
    pub(crate) const fn is_compiled(self) -> bool {
        self.compiled
    }

    #[inline]
    pub(crate) const fn compiled() -> Self {
        Self { compiled: true }
    }
}
