//! Compiling a module's functions on several threads.
//!
//! Callers compile against their callees' frame sizes, so every function is
//! decoded and summarized before any is compiled. Each step is a fork and a
//! join over one queue. Which thread compiles a function cannot affect its
//! code: the caller links the results in function order.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::collections;
use crate::error::WasmError;
use crate::vm::jit::arch;
use crate::vm::jit::arch::common::text_emitter::TextEmitter;
use crate::vm::jit::arch::common::types::{DirectCallPatch, FunctionArtifact, LocalPtrPatch};
use crate::vm::jit::entities::ModuleInst;
use crate::vm::jit::runtime::host_stack::HostStackRatio;
use tracked_alloc::phase_span_with_function;

use super::{full_optimization_for_bytecode_size, CompileInputs, CompileState, DecodedBudget};

/// Bytecode that takes about as long to compile as several thread starts.
/// Below this much per thread, another thread costs more than it saves.
const MIN_BYTES_PER_THREAD: usize = 2048;
const MAX_THREADS: usize = 16;

/// `FunctionArtifact` is not `Send`: its emitter can point into a shared
/// `CodeBuffer`. Threads emit into owned text and hand over this pointer-free
/// form.
struct OwnedFunctionArtifact {
    text: collections::Vec<u8>,
    addr_sites: collections::Vec<u32>,
    local_ptr_patches: collections::Vec<LocalPtrPatch>,
    direct_call_patches: collections::Vec<DirectCallPatch>,
    #[cfg(sf_has_guard_pages)]
    body_local_error_offset: usize,
    internal_entry_offset: usize,
    host_stack: HostStackRatio,
    #[cfg(sf_has_debug_regions)]
    debug_regions: collections::Vec<crate::vm::jit::arch::common::types::DebugRegion>,
}

impl OwnedFunctionArtifact {
    fn from_artifact(mut artifact: FunctionArtifact) -> Self {
        Self {
            addr_sites: artifact.text.take_addr_sites(),
            text: artifact.text.finish(),
            local_ptr_patches: artifact.local_ptr_patches,
            direct_call_patches: artifact.direct_call_patches,
            #[cfg(sf_has_guard_pages)]
            body_local_error_offset: artifact.body_local_error_offset,
            internal_entry_offset: artifact.internal_entry_offset,
            host_stack: artifact.host_stack,
            #[cfg(sf_has_debug_regions)]
            debug_regions: artifact.debug_regions,
        }
    }

    fn into_artifact(self) -> FunctionArtifact {
        let mut text = TextEmitter::from_owned(self.text);
        text.set_addr_sites(self.addr_sites);
        FunctionArtifact {
            text,
            local_ptr_patches: self.local_ptr_patches,
            direct_call_patches: self.direct_call_patches,
            #[cfg(sf_has_guard_pages)]
            body_local_error_offset: self.body_local_error_offset,
            internal_entry_offset: self.internal_entry_offset,
            host_stack: self.host_stack,
            #[cfg(sf_has_debug_regions)]
            debug_regions: self.debug_regions,
        }
    }
}

/// The threads and the order in which they take a module's functions.
pub(super) struct CompilePool {
    threads: usize,
    /// Local functions, longest body first: a long one started last would
    /// leave the other threads idle while it finishes.
    order: collections::Vec<u32>,
}

impl CompilePool {
    /// `None` when compiling on the calling thread alone is the better choice.
    pub(super) fn for_module(module: &ModuleInst) -> Option<Self> {
        // Hosted 32-bit targets stay serial for their memory footprint. Under
        // QEMU, Rust's cgroup probe also faults there before returning a count.
        if cfg!(target_pointer_width = "32") || !module.config().get_parallel_compilation() {
            return None;
        }
        let budget = module.config().get_compiler_ram_budget_bytes();
        let mut bodies = collections::Vec::new();
        for (func_idx, function) in module.functions.iter().enumerate() {
            let Some(spec) = function.spec() else {
                continue;
            };
            // A bounded budget keeps the low-memory path strictly streaming;
            // here all emitted text is retained until it is linked.
            if !full_optimization_for_bytecode_size(budget, spec.code().len()) {
                return None;
            }
            bodies.push((spec.code().len(), func_idx as u32));
        }
        let total_bytes: usize = bodies.iter().map(|(len, _)| len).sum();
        let useful = (total_bytes / MIN_BYTES_PER_THREAD)
            .min(bodies.len())
            .min(MAX_THREADS);
        if useful < 2 {
            return None;
        }
        // Asking the host reads cgroup files, so ask only when it matters.
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(useful));
        if threads < 2 {
            return None;
        }
        bodies.sort_by_key(|&(len, _)| core::cmp::Reverse(len));
        Some(Self {
            threads,
            order: bodies.into_iter().map(|(_, func_idx)| func_idx).collect(),
        })
    }

    /// Run `work` once for every function and return the results in function
    /// order. `state` builds what each thread keeps from one function to the
    /// next; the final states are returned too.
    fn run<S: Send, R: Send>(
        &self,
        state: impl Fn() -> S + Sync,
        work: impl Fn(&mut S, usize) -> Result<R, WasmError> + Sync,
    ) -> Result<(collections::Vec<(usize, R)>, collections::Vec<S>), WasmError> {
        let next = AtomicUsize::new(0);
        let thread = || {
            let mut state = state();
            let mut results = collections::Vec::new();
            while let Some(&func_idx) = self.order.get(next.fetch_add(1, Ordering::Relaxed)) {
                let func_idx = func_idx as usize;
                results.push((func_idx, work(&mut state, func_idx)));
            }
            (results, state)
        };
        let mut results = collections::Vec::with_capacity(self.order.len());
        let mut states = collections::Vec::with_capacity(self.threads);
        std::thread::scope(|scope| {
            // This thread works too, so one that fails to start is only slower.
            let others: collections::Vec<_> = (1..self.threads)
                .filter_map(|_| {
                    std::thread::Builder::new()
                        .spawn_scoped(scope, &thread)
                        .ok()
                })
                .collect();
            let mut collect = |(thread_results, state)| {
                results.extend::<collections::Vec<_>>(thread_results);
                states.push(state);
            };
            collect(thread());
            for other in others {
                match other.join() {
                    Ok(output) => collect(output),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });
        // Function order also makes the reported error independent of timing.
        results.sort_unstable_by_key(|&(func_idx, _)| func_idx);
        let results = results
            .into_iter()
            .map(|(func_idx, result)| Ok((func_idx, result?)))
            .collect::<Result<_, WasmError>>()?;
        Ok((results, states))
    }

    /// Compile every local function. Adds the ABIs, constants and counts to
    /// `module` and returns the unlinked code by function index.
    pub(super) fn compile(
        &self,
        inputs: &CompileInputs<'_>,
        module: &mut CompileState,
    ) -> Result<collections::Vec<Option<FunctionArtifact>>, WasmError> {
        let (summaries, _) = self.run(
            || DecodedBudget::new(inputs, self.threads),
            |budget, func_idx| {
                let (semantic, abi) = inputs.decode_with_abi(func_idx)?;
                Ok((abi, budget.keep(semantic)))
            },
        )?;
        let mut decoded = collections::Vec::new();
        decoded.resize_with(module.view.abi.functions.len(), Mutex::default);
        for (func_idx, (abi, semantic)) in summaries {
            module.view.abi.functions[func_idx] = abi;
            decoded[func_idx] = Mutex::new(semantic);
        }

        let (functions, threads) = self.run(
            || CompileState::new(inputs.backend, module.view.abi.clone()),
            |state, func_idx| {
                // Only the thread that took this function touches its slot.
                let decoded = decoded[func_idx]
                    .lock()
                    .map_or(None, |mut slot| slot.take());
                let (machine, abi) = inputs.lower(func_idx, decoded, state)?;
                let _phase = phase_span_with_function("arch_lower_func", Some(func_idx as u32));
                let artifact = arch::dispatch_compile_function(&state.view, &machine)?;
                Ok((OwnedFunctionArtifact::from_artifact(artifact), abi))
            },
        )?;
        for thread in threads {
            // Emitted code points at these constants. Moving their boxes into
            // the module keeps the addresses.
            module
                .view
                .aligned_consts
                .extend(thread.view.aligned_consts);
            module.counts += thread.counts;
        }
        let mut artifacts = collections::Vec::new();
        artifacts.resize_with(module.view.abi.functions.len(), || None);
        for (func_idx, (artifact, abi)) in functions {
            module.view.abi.functions[func_idx] = abi;
            artifacts[func_idx] = Some(artifact.into_artifact());
        }
        Ok(artifacts)
    }
}
