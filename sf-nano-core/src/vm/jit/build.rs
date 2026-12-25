//! Compiling a module's functions to native code.
//!
//! This file is the driver: it decides how each function is compiled and
//! takes it from bytecode to MachineIR. `link` places the emitted code and
//! installs it, `cache` stores and reloads it, `parallel` compiles on several
//! threads, and `batch` keeps the whole module's IR for a dump.

use core::sync::atomic::{AtomicUsize, Ordering};

use tracked_alloc::collections::BTreeMap;
use tracked_alloc::{phase_span, phase_span_with_function};

#[cfg(sf_ir_dump)]
use crate::vm::jit::debug::ir_dump;
use crate::{
    collections,
    config::Config,
    error::WasmError,
    module::entities::FunctionSpec,
    vm::{
        jit::arch::{self, common::types::FunctionArtifact},
        jit::backend::BackendConfig,
        jit::code_cache,
        jit::entities::{ModuleInst, TableDispatchMode},
        jit::instance::JitInstance,
        jit::machine::{
            derive_param_locs_from_types, derive_return_abi,
            lower_single_function_with_table_dispatch_modes,
            machine_ir::{
                MachineFrameRegion, MachineFuncId, MachineFunction, MachineFunctionAbi,
                MachineModuleAbi, MachineParamLoc, MachineReturnAbi,
            },
            optimize_function, ConstPoolBuilder, LowerFunctionInput,
        },
        jit::middle::{
            frame::{
                check_frame_slots, plan_frame_layout, plan_function_frame, slots_of,
                FrameLayoutPlan, FrameSpan,
            },
            prepare_function, ModuleFacts, PrepareInput,
        },
        jit::runtime::{
            code::{AlignedConstData, CodegenModuleView, CompiledNativeModule},
            dispatch_view::SelfAbsoluteFunctionRange,
        },
        jit::template,
        jit::wasm::{
            context::{CompileContext, DecodeFacts, FunctionBody},
            decode,
            semantic_ir::SemanticProgram,
        },
    },
};

mod batch;
mod cache;
mod link;
#[cfg(sf_has_std)]
mod parallel;

use link::Linker;

/// Minimal native stats surface for CLI/debug output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JitStatsSnapshot {
    pub groups: usize,
    pub ssa_ops: usize,
    pub mir_ops: usize,
    pub bytes_emitted: usize,
    pub groups_skipped: usize,
    pub ops_skipped: usize,
}

static STATS_GROUPS: AtomicUsize = AtomicUsize::new(0);
static STATS_SSA_OPS: AtomicUsize = AtomicUsize::new(0);
static STATS_MIR_OPS: AtomicUsize = AtomicUsize::new(0);
static STATS_BYTES: AtomicUsize = AtomicUsize::new(0);

pub(crate) fn set_native_stats(
    groups: usize,
    ssa_ops: usize,
    mir_ops: usize,
    bytes_emitted: usize,
) {
    STATS_GROUPS.store(groups, Ordering::Relaxed);
    STATS_SSA_OPS.store(ssa_ops, Ordering::Relaxed);
    STATS_MIR_OPS.store(mir_ops, Ordering::Relaxed);
    STATS_BYTES.store(bytes_emitted, Ordering::Relaxed);
}

#[inline]
pub fn jit_stats_snapshot() -> JitStatsSnapshot {
    JitStatsSnapshot {
        groups: STATS_GROUPS.load(Ordering::Relaxed),
        ssa_ops: STATS_SSA_OPS.load(Ordering::Relaxed),
        mir_ops: STATS_MIR_OPS.load(Ordering::Relaxed),
        bytes_emitted: STATS_BYTES.load(Ordering::Relaxed),
        groups_skipped: 0,
        ops_skipped: 0,
    }
}

const COMPILE_EXPANSION_FACTOR: u32 = 160;
const OVER_BUDGET_TEMPLATE_UNSUPPORTED: &str =
    "function exceeds compiler RAM budget and is not supported by template jit";

#[inline]
fn full_optimization_for_bytecode_size(budget: u32, bytecode_size: usize) -> bool {
    if budget == u32::MAX {
        return true;
    }
    let Ok(bytecode_size) = u32::try_from(bytecode_size) else {
        return false;
    };
    bytecode_size
        .checked_mul(COMPILE_EXPANSION_FACTOR)
        .map(|estimated| estimated <= budget)
        .unwrap_or(false)
}

#[inline]
fn over_budget_template_unsupported() -> WasmError {
    WasmError::exhaustion(OVER_BUDGET_TEMPLATE_UNSUPPORTED)
}

/// Whether this is a hosted 64-bit compilation without a memory limit.
fn compiler_memory_is_ample(config: &Config, backend: BackendConfig) -> bool {
    config.get_compiler_ram_budget_bytes() == u32::MAX && backend.gp_unit_bytes == 8
}

fn decode_function_semantic(
    config: &Config,
    facts: &DecodeFacts<'_>,
    func_idx: usize,
    backend: BackendConfig,
) -> Result<SemanticProgram, WasmError> {
    let body = facts
        .body(func_idx as u32)
        .ok_or_else(|| WasmError::internal("function to decode has no body"))?;
    let mut semantic = decode_function_semantic_raw(facts, body)?;
    // The bounded-memory template decision is priced from the original body.
    // Keep that input unchanged with a finite budget. The inliner's footprint
    // model covers single-word scalar GP lowering only: 32-bit MCU backends
    // (including configurations with an unlimited compiler budget) retain
    // their ordinary function boundaries and pair-lowering costs.
    if compiler_memory_is_ample(config, backend) && body.code.len() <= 256 {
        crate::vm::jit::wasm::inline::inline_small_calls(
            &mut semantic,
            backend.call_scratch_slots,
            |callee| {
                let body = facts.body(callee)?;
                // Avoid decoding large callees just to reject their expansion.
                if body.code.len() > 128 || body.locals.len() + body.func_type.params().len() > 8 {
                    return None;
                }
                decode_function_semantic_raw(facts, body).ok()
            },
        );
    }
    Ok(semantic)
}

fn decode_function_semantic_raw(
    facts: &DecodeFacts<'_>,
    body: FunctionBody<'_>,
) -> Result<SemanticProgram, WasmError> {
    let (params, results) = (body.func_type.params(), body.func_type.results());
    let local_count = (params.len() as u16).saturating_add(body.locals.len() as u16);
    let mut local_types = collections::Vec::with_capacity(local_count as usize);
    local_types.extend_from_slice(params);
    local_types.extend_from_slice(body.locals);
    decode::decode_to_semantic_ir(
        body.code,
        CompileContext::with_value_types(
            facts,
            params.len() as u16,
            local_count,
            results.len() as u16,
            &local_types,
            results,
        ),
    )
}

#[derive(Clone, Debug)]
struct FunctionStaticSummary {
    id: MachineFuncId,
    frame: FrameLayoutPlan,
    param_locs: collections::Vec<MachineParamLoc>,
    result_slots: u16,
    return_abi: MachineReturnAbi,
}

impl FunctionStaticSummary {
    fn abi(self) -> MachineFunctionAbi {
        let return_results = frame_return_results(self.frame, self.result_slots);
        MachineFunctionAbi {
            id: self.id,
            param_locs: self.param_locs,
            frame_prefix_slots: self.frame.frame_prefix_size,
            total_frame_slots: self.frame.total_slots(),
            helper_scratch: self.frame.call_scratch.map(frame_span_region),
            return_results,
            return_abi: self.return_abi,
            init_locals: collections::Vec::new(),
        }
    }
}

fn frame_return_results(frame: FrameLayoutPlan, slots: u16) -> Option<MachineFrameRegion> {
    (slots > 0).then(|| frame_span_region(frame.return_results(slots)))
}

/// What emitting one function reads of its module.
#[derive(Debug)]
struct EmitView<'a> {
    backend: BackendConfig,
    abi: &'a MachineModuleAbi,
    /// The final ABI of the function itself. The module may have only what its
    /// callers need to know.
    function: &'a MachineFunctionAbi,
    aligned_consts: &'a [AlignedConstData],
}

impl CodegenModuleView for EmitView<'_> {
    fn backend(&self) -> BackendConfig {
        self.backend
    }

    #[cfg(any(sf_backend_arm64, sf_backend_x64))]
    fn memory0_is64(&self) -> Option<bool> {
        self.abi.memory0_is64
    }

    fn runtime_for(&self, id: MachineFuncId) -> Option<&MachineFunctionAbi> {
        if id == self.function.id {
            return Some(self.function);
        }
        self.abi.functions.get(id.0 as usize)
    }

    fn const_ptr(
        &self,
        id: crate::vm::jit::machine::machine_ir::MachineConstId,
    ) -> Option<*const u8> {
        self.aligned_consts
            .get(id.0 as usize)
            .map(AlignedConstData::as_ptr)
    }
}

#[inline]
fn frame_span_region(span: FrameSpan) -> MachineFrameRegion {
    MachineFrameRegion {
        base_slot: span.start.0,
        slots: span.count,
    }
}

fn build_static_summaries(
    module: &ModuleInst,
    inputs: &CompileInputs<'_>,
    abi: &mut MachineModuleAbi,
) -> Result<DecodedFunctions, WasmError> {
    let mut decoded = DecodedFunctions::new();
    let mut budget = DecodedBudget::new(inputs, 1);
    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };
        abi.functions[func_idx] = if full_optimization_for_bytecode_size(
            module.config().get_compiler_ram_budget_bytes(),
            spec.code().len(),
        ) {
            let (semantic, abi) = inputs.decode_with_abi(func_idx)?;
            decoded.extend(budget.keep(semantic).map(|semantic| (func_idx, semantic)));
            abi
        } else {
            template_static_abi(inputs.backend, spec, func_idx, !module.memories.is_empty())?
        };
    }
    Ok(decoded)
}

fn template_static_abi(
    backend: BackendConfig,
    spec: &FunctionSpec,
    func_idx: usize,
    has_memory: bool,
) -> Result<MachineFunctionAbi, WasmError> {
    let _phase = phase_span_with_function("template_scan", Some(func_idx as u32));
    let scan = template::scan_function(backend, spec, has_memory).map_err(|err| {
        if template::is_template_unsupported(&err) {
            over_budget_template_unsupported()
        } else {
            err
        }
    })?;
    check_frame_slots(
        usize::from(scan.local_count) + usize::from(backend.call_scratch_slots),
        usize::from(scan.max_stack_height),
    )?;
    let frame = plan_frame_layout(
        scan.local_count,
        scan.max_stack_height,
        backend.call_scratch_slots,
    );
    let return_results = frame_return_results(frame, scan.result_count);
    Ok(FunctionStaticSummary {
        id: MachineFuncId(func_idx as u32),
        frame,
        // Indirect calls know only the type of their callee, so the ABI must
        // follow from the type whichever way a function is compiled.
        param_locs: derive_param_locs_from_types(spec.func_type().params(), backend),
        result_slots: scan.result_count,
        return_abi: derive_return_abi(spec.func_type().results(), return_results, backend),
    }
    .abi())
}

/// An ABI table with every function's frame facts still to be filled in.
fn blank_module_abi(module: &ModuleInst) -> MachineModuleAbi {
    MachineModuleAbi {
        #[cfg(any(sf_backend_arm64, sf_backend_x64))]
        memory0_is64: module.memories.first().map(|memory| memory.limits.is64),
        functions: (0..module.functions.len())
            .map(|index| MachineFunctionAbi {
                id: MachineFuncId(index as u32),
                ..MachineFunctionAbi::default()
            })
            .collect(),
    }
}

/// A function is local exactly when it has a body to compile.
fn local_function_flags(module: &ModuleInst) -> collections::Vec<bool> {
    let functions = module.functions.iter();
    functions.map(|func| func.spec().is_some()).collect()
}

#[derive(Clone, Copy, Default)]
struct CompileCounts {
    groups: usize,
    ssa_ops: usize,
    mir_ops: usize,
}

impl core::ops::AddAssign for CompileCounts {
    fn add_assign(&mut self, other: Self) {
        self.groups += other.groups;
        self.ssa_ops += other.ssa_ops;
        self.mir_ops += other.mir_ops;
    }
}

/// Decoded functions kept between the frame-size pass and compilation, by
/// function index, so that they need not be decoded again. A map, because
/// memory-limited targets keep none and should not pay per function for it.
type DecodedFunctions = BTreeMap<usize, SemanticProgram>;

/// How much more decoded IR may be kept. The IR is some 18 times the size of
/// its bytecode, so keeping all of a large module's would dominate the
/// compiler's peak memory. Whatever does not fit is decoded a second time.
struct DecodedBudget(usize);

impl DecodedBudget {
    const TOTAL_BYTES: usize = 4 << 20;

    fn new(inputs: &CompileInputs<'_>, threads: usize) -> Self {
        let ample = compiler_memory_is_ample(inputs.config, inputs.backend);
        Self(if ample {
            Self::TOTAL_BYTES / threads
        } else {
            0
        })
    }

    fn keep(&mut self, semantic: SemanticProgram) -> Option<SemanticProgram> {
        self.0 = self.0.checked_sub(size_of_val(&semantic.ops[..]))?;
        Some(semantic)
    }
}

/// What one thread carries from each function it compiles to the next.
struct CompileState {
    aligned_consts: collections::Vec<AlignedConstData>,
    const_pool: ConstPoolBuilder,
    counts: CompileCounts,
}

impl CompileState {
    fn new() -> Self {
        Self {
            aligned_consts: collections::Vec::new(),
            const_pool: ConstPoolBuilder::new(),
            counts: CompileCounts::default(),
        }
    }

    fn sync_consts(&mut self) -> Result<(), WasmError> {
        for record in &self.const_pool.records()[self.aligned_consts.len()..] {
            self.aligned_consts.push(AlignedConstData::new(record)?);
        }
        Ok(())
    }
}

/// Everything compiling a function reads besides the callee ABIs. It is plain
/// shared data, so one value serves every compiling thread.
struct CompileInputs<'a> {
    backend: BackendConfig,
    config: &'a Config,
    decode_facts: &'a DecodeFacts<'a>,
    is_local_func: &'a [bool],
    table_dispatch_modes: &'a [TableDispatchMode],
    self_absolute_range: SelfAbsoluteFunctionRange,
    #[cfg(sf_has_guard_pages)]
    use_guard_pages: bool,
    #[cfg(sf_has_guard_pages)]
    use_stack_guard_pages: bool,
}

impl CompileInputs<'_> {
    fn decode(&self, func_idx: usize) -> Result<SemanticProgram, WasmError> {
        decode_function_semantic(self.config, self.decode_facts, func_idx, self.backend)
    }

    /// Decode an optimized function and derive the ABI its callers compile
    /// against.
    fn decode_with_abi(
        &self,
        func_idx: usize,
    ) -> Result<(SemanticProgram, MachineFunctionAbi), WasmError> {
        let _phase = phase_span_with_function("sem_scan", Some(func_idx as u32));
        let semantic = self.decode(func_idx)?;
        let frame = plan_function_frame(&semantic, self.backend.call_scratch_slots)?;
        let (params, results) = (
            &semantic.local_types[..usize::from(semantic.params)],
            &semantic.result_types,
        );
        let result_slots = slots_of(results);
        let return_results = frame_return_results(frame, result_slots);
        let abi = FunctionStaticSummary {
            id: MachineFuncId(func_idx as u32),
            frame,
            param_locs: derive_param_locs_from_types(params, self.backend),
            result_slots,
            return_abi: derive_return_abi(results, return_results, self.backend),
        }
        .abi();
        Ok((semantic, abi))
    }

    fn emit_view<'a>(
        &self,
        abi: &'a MachineModuleAbi,
        function: &'a MachineFunctionAbi,
        state: &'a CompileState,
    ) -> EmitView<'a> {
        EmitView {
            backend: self.backend,
            abi,
            function,
            aligned_consts: &state.aligned_consts,
        }
    }

    /// Compile one function down to MachineIR, ready for emission. `callees`
    /// has the ABI of every function.
    fn lower(
        &self,
        func_idx: usize,
        decoded: Option<SemanticProgram>,
        callees: &[MachineFunctionAbi],
        state: &mut CompileState,
    ) -> Result<(MachineFunction, MachineFunctionAbi), WasmError> {
        let phase = phase_span_with_function("sem_decode", Some(func_idx as u32));
        let semantic = decoded.map_or_else(|| self.decode(func_idx), Ok)?;
        let result_count = semantic.results;
        drop(phase);

        let phase = phase_span_with_function("ssa_lower", Some(func_idx as u32));
        let prepared = prepare_function(
            PrepareInput {
                config: self.backend,
                function_index: Some(func_idx as u32),
            },
            ModuleFacts {
                is_local_func: self.is_local_func,
            },
            semantic,
        )?;
        drop(phase);
        let ssa_ops = prepared.ssa.blocks.iter().map(|block| block.ops.len());
        let ssa_ops = ssa_ops.sum();

        let phase = phase_span_with_function("machine_lower_func", Some(func_idx as u32));
        let (mut machine, abi) = lower_single_function_with_table_dispatch_modes(
            self.backend,
            LowerFunctionInput {
                id: MachineFuncId(func_idx as u32),
                frame: prepared.frame,
                ssa: prepared.ssa,
                result_count,
            },
            callees,
            self.is_local_func,
            self.table_dispatch_modes,
            self.self_absolute_range,
            &mut state.const_pool,
            #[cfg(sf_has_guard_pages)]
            self.use_guard_pages,
            #[cfg(sf_has_guard_pages)]
            self.use_stack_guard_pages,
        )?;
        optimize_function(&mut machine, &abi.param_locs, self.backend);
        if self.backend.is_32bit_gp_target() {
            machine
                .program
                .validate_32bit_gp_target(self.backend.first_fp_reg(), self.backend)?;
        }
        drop(phase);
        let mir_ops = machine.program.blocks.iter().map(|block| block.ops.len());
        state.counts += CompileCounts {
            groups: 1,
            ssa_ops,
            mir_ops: mir_ops.sum(),
        };
        state.sync_consts()?;
        Ok((machine, abi))
    }
}

fn compile_streaming(
    backend: BackendConfig,
    module: &ModuleInst,
    store: &JitInstance,
) -> Result<(), WasmError> {
    let cache_fingerprint = (code_cache::SUPPORTED
        && (module.config().get_code_cache() || module.code_cache_input.borrow().is_some()))
    .then(|| code_cache::fingerprint(module, store, backend));
    if let Some(fingerprint) = cache_fingerprint {
        let offered = module.code_cache_input.borrow_mut().take();
        if let Some(blob) = offered {
            if cache::load(backend, module, &blob, &fingerprint)? {
                module.code_cache_loaded.set(true);
                return Ok(());
            }
        }
    }

    let decode_facts = DecodeFacts::new(store);
    let is_local_func = local_function_flags(module);
    let inputs = CompileInputs {
        backend,
        config: module.config(),
        decode_facts: &decode_facts,
        is_local_func: &is_local_func,
        table_dispatch_modes: module.table_dispatch_modes(),
        self_absolute_range: store.self_absolute_range(),
        #[cfg(sf_has_guard_pages)]
        use_guard_pages: module.memories.first().is_some_and(|m| m.has_guard_pages())
            && backend.gp_unit_bytes == 8,
        #[cfg(sf_has_guard_pages)]
        use_stack_guard_pages: backend.gp_unit_bytes == 8,
    };
    let mut abi = blank_module_abi(module);
    let mut state = CompileState::new();

    let arch_lower_phase = phase_span("arch_lower");

    // Functions other threads already compiled, by function index. Empty when
    // this thread compiles each one as it links it.
    let mut precompiled: collections::Vec<Option<FunctionArtifact>> = collections::Vec::new();
    #[cfg(sf_has_std)]
    if let Some(pool) = parallel::CompilePool::for_module(module) {
        precompiled = pool.compile(&inputs, &mut abi, &mut state)?;
    }
    let mut decoded = if precompiled.is_empty() {
        build_static_summaries(module, &inputs, &mut abi)?
    } else {
        DecodedFunctions::new()
    };

    let mut linker = Linker::new(module)?;
    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };

        let func_id = MachineFuncId(func_idx as u32);
        let start = linker.start_function();
        let precompiled_artifact = precompiled.get_mut(func_idx).and_then(Option::take);
        let template_requested = !full_optimization_for_bytecode_size(
            module.config().get_compiler_ram_budget_bytes(),
            spec.code().len(),
        );
        let artifact = if let Some(artifact) = precompiled_artifact {
            artifact
        } else if template_requested {
            let template_phase = phase_span_with_function("template_jit", Some(func_idx as u32));
            match template::compile_function_into_buffer(
                &inputs.emit_view(&abi, &abi.functions[func_idx], &state),
                spec,
                func_id,
                &mut linker.executable,
                !module.memories.is_empty(),
            ) {
                Ok(artifact) => {
                    state.counts.groups += 1;
                    drop(template_phase);
                    artifact
                }
                Err(err) if template::is_template_unsupported(&err) => {
                    linker.executable.set_len(start.scratch_base);
                    drop(template_phase);
                    return Err(over_budget_template_unsupported());
                }
                Err(err) => return Err(err),
            }
        } else {
            let decoded = decoded.remove(&func_idx);
            let (machine, function_abi) =
                inputs.lower(func_idx, decoded, &abi.functions, &mut state)?;
            let _phase = phase_span_with_function("arch_lower_func", Some(func_idx as u32));
            let artifact = arch::dispatch_compile_function_into_buffer(
                &inputs.emit_view(&abi, &function_abi, &state),
                &machine,
                &mut linker.executable,
            )?;
            abi.functions[func_idx] = function_abi;
            artifact
        };

        linker.link(func_idx, start, artifact)?;
    }
    let mut linked = linker.finish(backend, &abi)?;
    if let Some(fingerprint) = cache_fingerprint.filter(|_| module.config().get_code_cache()) {
        let image = cache::export(&mut linked, &abi, fingerprint);
        *module.code_cache_image.borrow_mut() = Some(image);
    }
    drop(arch_lower_phase);

    #[cfg(sf_jitdump)]
    linked.record_jitdump(module);
    set_native_stats(
        state.counts.groups,
        state.counts.ssa_ops,
        state.counts.mir_ops,
        linked.function_bytes(),
    );
    let compiled = CompiledNativeModule::from_streamed(backend, abi, state.aligned_consts);
    linked.install(module, compiled)
}

pub(crate) fn ensure_module_compiled(store: &JitInstance) -> Result<(), WasmError> {
    let backend = arch::backend_config();
    let module = store.module();
    let all_compiled = module
        .functions
        .iter()
        .filter_map(|func| func.spec())
        .all(|spec| {
            spec.get_native_code()
                .map(|code| code.compiled().backend() == backend)
                .unwrap_or(false)
        });
    if all_compiled {
        return Ok(());
    }

    #[cfg(sf_ir_dump)]
    let ir_dump_enabled = ir_dump::dump_enabled();
    #[cfg(not(sf_ir_dump))]
    let ir_dump_enabled = false;
    if ir_dump_enabled {
        batch::compile_whole_module(backend, module, store)
    } else {
        compile_streaming(backend, module, store)
    }
}

#[cfg(test)]
mod tests;
