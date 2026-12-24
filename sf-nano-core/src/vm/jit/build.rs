use crate::collections;
use crate::vm::jit::code_cache;
use tracked_alloc::collections::BTreeMap;
use tracked_alloc::rc::Rc;
use tracked_alloc::{phase_span, phase_span_with_function};

use core::sync::atomic::{AtomicUsize, Ordering};

use crate::config::Config;
use crate::module::entities::FunctionSpec;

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

#[cfg(sf_ir_dump)]
use crate::vm::jit::debug::ir_dump;
use crate::vm::jit::entities::TableDispatchMode;
use crate::vm::{jit::backend::BackendConfig, jit::entities::ModuleInst};
use crate::{
    error::WasmError,
    vm::{
        jit::arch,
        jit::arch::common::{
            helpers::page_align_function,
            types::{DirectCallPatch, DirectCallPatchSite, FunctionArtifact},
        },
        jit::instance::JitInstance,
        jit::machine::{
            derive_param_locs_from_types, derive_return_abi,
            lower_module_with_table_dispatch_modes,
            lower_single_function_with_table_dispatch_modes,
            machine_ir::{
                MachineFrameRegion, MachineFuncId, MachineFunction, MachineFunctionAbi,
                MachineModuleAbi, MachineParamLoc, MachineReturnAbi,
            },
            optimize_function, optimize_module, ConstPoolBuilder, LowerFunctionInput,
            LowerModuleInput, LoweredMachineModule,
        },
        jit::middle::{
            frame::{plan_frame_layout, FrameLayoutPlan, FrameSlot, FrameSpan},
            prepare_function, ModuleFacts, PrepareInput,
        },
        jit::runtime::{
            code::{
                AlignedConstData, CodegenModuleView, CompiledNativeModule, NativeCode,
                NativeCodeCache, NativeRootEntry,
            },
            code_buf::CodeBuffer,
            dispatch_view::{
                NativeLocalCallInfo32, NativeLocalCallInfo64, SelfAbsoluteFunctionRange,
            },
        },
        jit::template,
        jit::wasm::{
            context::{CompileContext, DecodeFacts, FunctionBody},
            decode,
            semantic_ir::SemanticProgram,
        },
    },
};

#[cfg(sf_has_std)]
mod parallel;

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
    .map_err(|_err| WasmError::internal("native decode failed for function"))
}

#[derive(Clone, Debug)]
struct FunctionStaticSummary {
    id: MachineFuncId,
    frame: FrameLayoutPlan,
    param_locs: collections::Vec<MachineParamLoc>,
    result_count: u16,
    return_abi: MachineReturnAbi,
}

impl FunctionStaticSummary {
    fn abi(self) -> MachineFunctionAbi {
        let return_results = frame_return_results(self.frame, self.result_count);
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

fn frame_return_results(frame: FrameLayoutPlan, result_count: u16) -> Option<MachineFrameRegion> {
    (result_count > 0).then(|| frame_span_region(frame.return_results(result_count)))
}

fn frame_return_abi(return_results: Option<MachineFrameRegion>) -> MachineReturnAbi {
    return_results
        .map(|results| MachineReturnAbi::FrameFallback { results })
        .unwrap_or(MachineReturnAbi::None)
}

#[derive(Clone, Debug)]
struct FunctionEmitSummary {
    entry: NativeRootEntry,
    internal_entry_addr: usize,
    text_len: usize,
    #[cfg(sf_has_guard_pages)]
    body_local_error_addr: usize,
    #[cfg(sf_jitdump)]
    debug_regions: collections::Vec<crate::vm::jit::arch::common::types::DebugRegion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingPatch {
    function_base: usize,
    patch: DirectCallPatch,
}

#[derive(Debug)]
struct StreamingCompiledModule {
    backend: BackendConfig,
    abi: MachineModuleAbi,
    aligned_consts: collections::Vec<AlignedConstData>,
}

impl StreamingCompiledModule {
    fn new(backend: BackendConfig, abi: MachineModuleAbi) -> Self {
        Self {
            backend,
            abi,
            aligned_consts: collections::Vec::new(),
        }
    }

    fn sync_consts(&mut self, const_pool: &ConstPoolBuilder) -> Result<(), WasmError> {
        for record in &const_pool.records()[self.aligned_consts.len()..] {
            self.aligned_consts.push(AlignedConstData::new(record)?);
        }
        Ok(())
    }

    fn finish(self) -> CompiledNativeModule {
        CompiledNativeModule::from_streamed(self.backend, self.abi, self.aligned_consts)
    }
}

impl CodegenModuleView for StreamingCompiledModule {
    fn backend(&self) -> BackendConfig {
        self.backend
    }

    #[cfg(any(sf_backend_arm64, sf_backend_x64))]
    fn memory0_is64(&self) -> Option<bool> {
        self.abi.memory0_is64
    }

    fn runtime_for(&self, id: MachineFuncId) -> Option<&MachineFunctionAbi> {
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

/// Patch a call target into the code buffer using this ISA's address encoding.
fn patch_code_buffer_word(
    executable: &mut crate::vm::jit::runtime::code_buf::CodeBuffer,
    code_offset: usize,
    value: usize,
) {
    #[cfg(sf_backend_riscv32)]
    {
        executable.patch_u32(code_offset, value as u32);
    }
    #[cfg(any(sf_backend_arm64, sf_backend_riscv64, sf_backend_x64))]
    {
        executable.patch_u64(code_offset, value as u64);
    }
    #[cfg(any(sf_backend_armv7a, sf_backend_thumbm))]
    {
        crate::vm::jit::arch::arm32::compile::patch_movw_movt_code_buffer(
            executable,
            code_offset,
            value as u32,
        );
    }
}

fn patch_direct_call_code_buffer(
    executable: &mut crate::vm::jit::runtime::code_buf::CodeBuffer,
    function_base: usize,
    patch: &DirectCallPatch,
    callee_addr: usize,
) -> Result<(), WasmError> {
    match patch.site {
        #[cfg(not(any(sf_backend_arm64, sf_backend_x64)))]
        DirectCallPatchSite::AddressLiteral { offset } => {
            let code_offset = function_base
                .checked_add(offset)
                .ok_or_else(|| WasmError::internal("direct-call patch offset overflow"))?;
            patch_code_buffer_word(executable, code_offset, callee_addr);
            Ok(())
        }
        #[cfg(sf_backend_x64)]
        DirectCallPatchSite::X64Rel32 { rel32_offset } => {
            let code_offset = function_base
                .checked_add(rel32_offset)
                .ok_or_else(|| WasmError::internal("direct-call patch offset overflow"))?;
            let next_inst_addr = (executable.as_ptr() as usize)
                .checked_add(code_offset)
                .and_then(|addr| addr.checked_add(4))
                .ok_or_else(|| WasmError::internal("direct-call patch address overflow"))?;
            let rel = (callee_addr as i64) - (next_inst_addr as i64);
            let rel32 = i32::try_from(rel).map_err(|_| {
                WasmError::internal("x86_64 direct-call target is out of rel32 range")
            })?;
            executable.patch_u32(code_offset, rel32 as u32);
            Ok(())
        }
        #[cfg(sf_backend_arm64)]
        DirectCallPatchSite::Arm64Bl {
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
        } => patch_arm64_direct_branch_code_buffer(
            executable,
            function_base,
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
            callee_addr,
            true,
        ),
        #[cfg(sf_backend_arm64)]
        DirectCallPatchSite::Arm64B {
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
        } => patch_arm64_direct_branch_code_buffer(
            executable,
            function_base,
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
            callee_addr,
            false,
        ),
    }
}

#[cfg(sf_backend_arm64)]
fn patch_arm64_direct_branch_code_buffer(
    executable: &mut crate::vm::jit::runtime::code_buf::CodeBuffer,
    function_base: usize,
    inst_offset: usize,
    fallback_veneer_offset: usize,
    fallback_literal_offset: usize,
    callee_addr: usize,
    link: bool,
) -> Result<(), WasmError> {
    let fallback_literal_code_offset = function_base
        .checked_add(fallback_literal_offset)
        .ok_or_else(|| WasmError::internal("arm64 fallback literal offset overflow"))?;
    executable.patch_u64(fallback_literal_code_offset, callee_addr as u64);

    let inst_code_offset = function_base
        .checked_add(inst_offset)
        .ok_or_else(|| WasmError::internal("arm64 direct branch offset overflow"))?;
    let inst_addr = unsafe { executable.as_ptr().add(inst_code_offset) } as usize;
    let fallback_code_offset = function_base
        .checked_add(fallback_veneer_offset)
        .ok_or_else(|| WasmError::internal("arm64 fallback veneer offset overflow"))?;
    let fallback_addr = unsafe { executable.as_ptr().add(fallback_code_offset) } as usize;
    let target = if arm64_branch_delta_words(inst_addr, callee_addr).is_ok() {
        callee_addr
    } else {
        fallback_addr
    };
    let delta_words = arm64_branch_delta_words(inst_addr, target)?;
    let encoded = if link {
        arch::arm64::enc::bl(delta_words)
    } else {
        arch::arm64::enc::b(delta_words)
    };
    executable.patch_u32(inst_code_offset, encoded);
    Ok(())
}

#[cfg(sf_backend_arm64)]
fn arm64_branch_delta_words(from_addr: usize, to_addr: usize) -> Result<i32, WasmError> {
    let delta_bytes = to_addr as isize - from_addr as isize;
    if delta_bytes & 0b11 != 0 {
        return Err(WasmError::internal(
            "arm64 direct branch target is unaligned",
        ));
    }
    let delta_words = delta_bytes / 4;
    const IMM26_WORD_MIN: isize = -(1 << 25);
    const IMM26_WORD_MAX: isize = (1 << 25) - 1;
    if !(IMM26_WORD_MIN..=IMM26_WORD_MAX).contains(&delta_words) {
        return Err(WasmError::internal(
            "arm64 direct-call veneer is out of range",
        ));
    }
    Ok(delta_words as i32)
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
    let frame = plan_frame_layout(
        scan.local_count,
        scan.max_stack_height,
        backend.call_scratch_slots,
    );
    let return_results = frame_return_results(frame, scan.result_count);
    Ok(FunctionStaticSummary {
        id: MachineFuncId(func_idx as u32),
        frame,
        // Streaming template bodies read parameters from canonical frame
        // slots, without SSA entry bindings. Both public stubs and local
        // callers must populate those slots instead of sending register
        // arguments.
        param_locs: (0..spec.func_type().params().len())
            .map(|index| MachineParamLoc::Frame {
                param_index: index as u16,
                slot: FrameSlot(index as u16),
            })
            .collect(),
        result_count: scan.result_count,
        return_abi: frame_return_abi(return_results),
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

fn emit_function_info_bytes(
    backend: BackendConfig,
    abi: &MachineModuleAbi,
    emitted: &[Option<FunctionEmitSummary>],
) -> collections::Vec<u8> {
    if backend.gp_unit_bytes == 8 {
        let mut bytes = collections::Vec::with_capacity(
            abi.functions.len() * core::mem::size_of::<NativeLocalCallInfo64>(),
        );
        for (func_idx, runtime) in abi.functions.iter().enumerate() {
            let info = NativeLocalCallInfo64 {
                entry: emitted
                    .get(func_idx)
                    .and_then(|slot| {
                        slot.as_ref()
                            .map(|summary| summary.internal_entry_addr as u64)
                    })
                    .unwrap_or(0),
                total_frame_bytes: u64::from(runtime.total_frame_slots) * 8,
                frame_prefix_slots: u64::from(runtime.frame_prefix_slots),
            };
            bytes.extend_from_slice(&info.entry.to_le_bytes());
            bytes.extend_from_slice(&info.total_frame_bytes.to_le_bytes());
            bytes.extend_from_slice(&info.frame_prefix_slots.to_le_bytes());
        }
        return bytes;
    }

    let mut bytes = collections::Vec::with_capacity(
        abi.functions.len() * core::mem::size_of::<NativeLocalCallInfo32>(),
    );
    for (func_idx, runtime) in abi.functions.iter().enumerate() {
        let info = NativeLocalCallInfo32 {
            entry: emitted
                .get(func_idx)
                .and_then(|slot| {
                    slot.as_ref()
                        .map(|summary| summary.internal_entry_addr as u32)
                })
                .unwrap_or(0),
            total_frame_bytes: u32::from(runtime.total_frame_slots) * 8,
            frame_prefix_slots: u32::from(runtime.frame_prefix_slots),
        };
        bytes.extend_from_slice(&info.entry.to_le_bytes());
        bytes.extend_from_slice(&info.total_frame_bytes.to_le_bytes());
        bytes.extend_from_slice(&info.frame_prefix_slots.to_le_bytes());
    }
    bytes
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
    view: StreamingCompiledModule,
    const_pool: ConstPoolBuilder,
    counts: CompileCounts,
}

impl CompileState {
    fn new(backend: BackendConfig, abi: MachineModuleAbi) -> Self {
        Self {
            view: StreamingCompiledModule::new(backend, abi),
            const_pool: ConstPoolBuilder::new(),
            counts: CompileCounts::default(),
        }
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
        let frame = plan_frame_layout(
            semantic.local_count,
            semantic.max_stack_height,
            self.backend.call_scratch_slots,
        );
        let return_results = frame_return_results(frame, semantic.results);
        let (params, results) = (
            &semantic.local_types[..usize::from(semantic.params)],
            &semantic.result_types,
        );
        let abi = FunctionStaticSummary {
            id: MachineFuncId(func_idx as u32),
            frame,
            param_locs: derive_param_locs_from_types(params, self.backend),
            result_count: semantic.results,
            return_abi: derive_return_abi(results, return_results, self.backend),
        }
        .abi();
        Ok((semantic, abi))
    }

    /// Compile one function down to MachineIR, ready for emission.
    fn lower(
        &self,
        func_idx: usize,
        decoded: Option<SemanticProgram>,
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
            &mut state.view.abi.functions,
            self.is_local_func,
            self.table_dispatch_modes,
            self.self_absolute_range,
            &mut state.const_pool,
            #[cfg(sf_has_guard_pages)]
            self.use_guard_pages,
            #[cfg(sf_has_guard_pages)]
            self.use_stack_guard_pages,
        )?;
        optimize_function(&mut machine, self.backend);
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
        state.view.sync_consts(&state.const_pool)?;
        Ok((machine, abi))
    }
}

fn link_streaming_artifact(
    executable: &mut CodeBuffer,
    base_ptr: *const u8,
    func_idx: usize,
    stream_base: usize,
    scratch_base: usize,
    artifact: FunctionArtifact,
    emitted: &mut [Option<FunctionEmitSummary>],
    pending_direct_patches: &mut [collections::Vec<PendingPatch>],
    sites: &mut collections::Vec<(usize, u8)>,
) -> Result<(), WasmError> {
    let FunctionArtifact {
        mut text,
        local_ptr_patches,
        direct_call_patches,
        #[cfg(sf_has_guard_pages)]
        body_local_error_offset,
        internal_entry_offset,
        #[cfg(sf_has_debug_regions)]
        debug_regions,
    } = artifact;
    #[cfg(all(sf_has_debug_regions, not(sf_jitdump)))]
    let _ = debug_regions;
    let text_len = text.len();
    let addr_sites = text.take_addr_sites();
    let function_base = if let Some(text) = text.into_owned() {
        let function_base = page_align_function(stream_base, text_len);
        let extra_padding = function_base.saturating_sub(executable.len());
        if extra_padding > 0 {
            arch::dispatch_emit_nop_padding(executable, extra_padding);
        }
        executable.emit_bytes(&text);
        function_base
    } else {
        let function_base = page_align_function(stream_base, text_len);
        let extra_padding = function_base.saturating_sub(scratch_base);
        if extra_padding > 0 {
            executable.move_region(scratch_base, scratch_base + extra_padding, text_len);
            executable.set_len(scratch_base);
            arch::dispatch_emit_nop_padding(executable, extra_padding);
            executable.set_len(function_base + text_len);
        }
        function_base
    };

    // Bail before any patch address is formed: past this point offsets are
    // turned into pointers inside the arena, which is only sound while
    // every emit above actually landed.
    if executable.exhausted() {
        return Err(crate::vm::jit::code_arena_exhausted());
    }

    sites.extend(
        addr_sites
            .iter()
            .map(|&offset| (function_base + offset as usize, code_cache::SITE_MOV64)),
    );
    sites.extend(
        local_ptr_patches
            .iter()
            .map(|patch| (function_base + patch.literal_offset, code_cache::SITE_LIT64)),
    );
    #[cfg(sf_backend_arm64)]
    sites.extend(direct_call_patches.iter().map(|patch| match patch.site {
        DirectCallPatchSite::Arm64Bl {
            fallback_literal_offset,
            ..
        }
        | DirectCallPatchSite::Arm64B {
            fallback_literal_offset,
            ..
        } => (
            function_base + fallback_literal_offset,
            code_cache::SITE_LIT64,
        ),
    }));

    for patch in &local_ptr_patches {
        let target_addr = unsafe { base_ptr.add(function_base + patch.target_offset) } as usize;
        #[cfg(sf_arm32_isa_thumb)]
        let target_addr = arch::arm32::thumb_interworking_bit(target_addr);
        patch_code_buffer_word(
            executable,
            function_base + patch.literal_offset,
            target_addr,
        );
    }

    let internal_entry_addr =
        unsafe { base_ptr.add(function_base + internal_entry_offset) } as usize;
    #[cfg(sf_arm32_isa_thumb)]
    let internal_entry_addr = arch::arm32::thumb_interworking_bit(internal_entry_addr);
    for patch in &direct_call_patches {
        let callee_idx = patch.callee.0 as usize;
        if callee_idx == func_idx {
            patch_direct_call_code_buffer(executable, function_base, patch, internal_entry_addr)?;
            continue;
        }
        if let Some(summary) = emitted.get(callee_idx).and_then(|slot| slot.as_ref()) {
            patch_direct_call_code_buffer(
                executable,
                function_base,
                patch,
                summary.internal_entry_addr,
            )?;
        } else {
            let pending = pending_direct_patches
                .get_mut(callee_idx)
                .ok_or_else(|| WasmError::internal("direct callee patch list is out of range"))?;
            pending.push(PendingPatch {
                function_base,
                patch: *patch,
            });
        }
    }

    let entry = unsafe { executable.fn_ptr::<NativeRootEntry>(function_base) };
    #[cfg(sf_arm32_isa_thumb)]
    let entry: NativeRootEntry = unsafe {
        core::mem::transmute::<usize, NativeRootEntry>(arch::arm32::thumb_interworking_bit(
            entry as usize,
        ))
    };
    emitted[func_idx] = Some(FunctionEmitSummary {
        entry,
        internal_entry_addr,
        text_len,
        #[cfg(sf_has_guard_pages)]
        body_local_error_addr: unsafe { executable.ptr(function_base + body_local_error_offset) }
            as usize,
        #[cfg(sf_jitdump)]
        debug_regions,
    });

    let pending = core::mem::take(
        pending_direct_patches
            .get_mut(func_idx)
            .ok_or_else(|| WasmError::internal("pending direct patch list is out of range"))?,
    );
    for patch in pending {
        let callee_addr = emitted
            .get(func_idx)
            .and_then(|slot| slot.as_ref().map(|summary| summary.internal_entry_addr))
            .ok_or_else(|| WasmError::internal("pending direct callee address is missing"))?;
        patch_direct_call_code_buffer(executable, patch.function_base, &patch.patch, callee_addr)?;
    }
    Ok(())
}

fn finish_native_compile_streaming(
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
            if load_code_cache(backend, module, &blob, &fingerprint)? {
                module.code_cache_loaded.set(true);
                return Ok(());
            }
        }
    }
    let mut sites: collections::Vec<(usize, u8)> = collections::Vec::new();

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
    let mut emitted: collections::Vec<Option<FunctionEmitSummary>> =
        collections::vec![None; module.functions.len()];
    let mut pending_direct_patches =
        collections::vec![collections::Vec::new(); module.functions.len()];
    let mut state = CompileState::new(backend, blank_module_abi(module));

    let arch_lower_phase = phase_span("arch_lower");

    // Functions other threads already compiled, by function index. Empty when
    // this thread compiles each one as it links it.
    let mut precompiled: collections::Vec<Option<FunctionArtifact>> = collections::Vec::new();
    #[cfg(sf_has_std)]
    if let Some(pool) = parallel::CompilePool::for_module(module) {
        precompiled = pool.compile(&inputs, &mut state)?;
    }
    let mut decoded = if precompiled.is_empty() {
        build_static_summaries(module, &inputs, &mut state.view.abi)?
    } else {
        DecodedFunctions::new()
    };

    let mut executable = CodeBuffer::new(module.config()).map_err(WasmError::internal)?;
    executable.begin_write();
    executable.reset();
    let base_ptr = executable.as_ptr();

    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };

        let func_id = MachineFuncId(func_idx as u32);
        let stream_base = executable.len();
        let scratch_base = page_align_function(stream_base, 0);
        let initial_padding = scratch_base.saturating_sub(stream_base);
        if initial_padding > 0 {
            arch::dispatch_emit_nop_padding(&mut executable, initial_padding);
        }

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
                &state.view,
                spec,
                func_id,
                &mut executable,
                !module.memories.is_empty(),
            ) {
                Ok(artifact) => {
                    state.counts.groups += 1;
                    drop(template_phase);
                    artifact
                }
                Err(err) if template::is_template_unsupported(&err) => {
                    executable.set_len(scratch_base);
                    drop(template_phase);
                    return Err(over_budget_template_unsupported());
                }
                Err(err) => return Err(err),
            }
        } else {
            let (machine, _abi) = inputs.lower(func_idx, decoded.remove(&func_idx), &mut state)?;
            let _phase = phase_span_with_function("arch_lower_func", Some(func_idx as u32));
            arch::dispatch_compile_function_into_buffer(&state.view, &machine, &mut executable)?
        };

        link_streaming_artifact(
            &mut executable,
            base_ptr,
            func_idx,
            stream_base,
            scratch_base,
            artifact,
            &mut emitted,
            &mut pending_direct_patches,
            &mut sites,
        )?;
    }

    if pending_direct_patches
        .iter()
        .any(|patches| !patches.is_empty())
    {
        return Err(WasmError::internal(
            "native streaming compile finished with unresolved direct-call patches",
        ));
    }

    let function_info_table_offset = executable.len();
    let function_info_bytes = emit_function_info_bytes(backend, &state.view.abi, &emitted);
    executable.emit_bytes(&function_info_bytes);
    if executable.exhausted() {
        return Err(crate::vm::jit::code_arena_exhausted());
    }
    let written_len = executable.len();
    executable.finish_write(0, written_len);
    let function_info_base = unsafe { executable.as_ptr().add(function_info_table_offset) };
    if let Some(fingerprint) = cache_fingerprint.filter(|_| module.config().get_code_cache()) {
        let base = executable.as_ptr() as usize;
        let functions = emitted
            .iter()
            .zip(&state.view.abi.functions)
            .map(|(slot, abi)| {
                slot.as_ref().map(|summary| {
                    let function_base = summary.entry as usize - base;
                    code_cache::CachedFunction {
                        base: function_base,
                        internal_entry: summary.internal_entry_addr - base,
                        text_len: summary.text_len,
                        #[cfg(sf_has_guard_pages)]
                        error_offset: summary.body_local_error_addr - base,
                        #[cfg(not(sf_has_guard_pages))]
                        error_offset: function_base,
                        total_frame_slots: abi.total_frame_slots,
                        frame_prefix_slots: abi.frame_prefix_slots,
                    }
                })
            })
            .collect();
        *module.code_cache_image.borrow_mut() = Some(code_cache::CacheImage {
            fingerprint,
            text_len: written_len,
            info_table_offset: function_info_table_offset,
            functions,
            sites: core::mem::take(&mut sites),
        });
    }
    drop(arch_lower_phase);

    #[cfg(sf_jitdump)]
    {
        let module_name = &module.name;
        for (func_idx, entry) in emitted.iter().enumerate() {
            let Some(entry) = entry else {
                continue;
            };
            let func_base = entry.entry as *const u8;
            for region in &entry.debug_regions {
                if region.len > 0 {
                    let region_start = unsafe { func_base.add(region.offset) };
                    let code_bytes =
                        unsafe { core::slice::from_raw_parts(region_start, region.len) };
                    let symbol = tracked_alloc::format!(
                        "jit::{}::func{}::{}",
                        module_name,
                        func_idx,
                        region.label
                    );
                    crate::vm::jit::debug::jitdump::record_function(
                        region_start,
                        code_bytes,
                        &symbol,
                    );
                }
            }
        }
    }

    #[cfg(sf_has_guard_pages)]
    {
        let ranges: collections::Vec<_> = emitted
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|entry| {
                (
                    entry.entry as usize,
                    entry.entry as usize + entry.text_len,
                    entry.body_local_error_addr,
                )
            })
            .collect();
        crate::vm::jit::runtime::trap_signal::register_jit_ranges(&ranges);
    }

    let bytes: usize = emitted
        .iter()
        .filter_map(|slot| slot.as_ref().map(|entry| entry.text_len))
        .sum();
    set_native_stats(
        state.counts.groups,
        state.counts.ssa_ops,
        state.counts.mir_ops,
        bytes,
    );

    // Install the freshly-emitted buffer as the module's persistent
    // native buffer. Avoids the old swap pattern (which would allocate
    // a second CodeBuffer inside `native_code_buffer()` just to throw
    // it away after the swap) — significant on MCU targets where the
    // OS layer serves a fixed executable arena.
    module
        .install_native_code_buffer(executable)
        .map_err(WasmError::internal)?;

    let compiled = Rc::new(state.view.finish());
    compiled.publish_local_call_infos(function_info_base);

    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };
        let mut code = NativeCode::new(Rc::clone(&compiled), MachineFuncId(func_idx as u32));
        code = code.with_entry(
            emitted
                .get(func_idx)
                .and_then(|slot| slot.as_ref().map(|entry| entry.entry)),
        );
        spec.set_native_code(code, NativeCodeCache::compiled());
    }

    Ok(())
}

/// Install a code image in place of compiling. Returns `false`, leaving the
/// module untouched, when the image does not describe this instantiation.
fn load_code_cache(
    backend: BackendConfig,
    module: &ModuleInst,
    blob: &[u8],
    fingerprint: &code_cache::Fingerprint,
) -> Result<bool, WasmError> {
    let Some(image) = code_cache::ParsedImage::parse(blob, fingerprint) else {
        return Ok(false);
    };
    if image.functions.len() != module.functions.len()
        || image
            .functions
            .iter()
            .zip(&module.functions)
            .any(|(cached, function)| cached.is_some() != function.spec().is_some())
    {
        return Ok(false);
    }

    let mut executable = CodeBuffer::new(module.config()).map_err(WasmError::internal)?;
    if image.text.len() > executable.capacity() {
        return Ok(false);
    }
    executable.begin_write();
    executable.reset();
    executable.emit_bytes(image.text);
    if executable.exhausted() {
        return Ok(false);
    }
    let base = executable.as_ptr() as usize;

    let aligned_consts: collections::Vec<AlignedConstData> = image
        .consts
        .iter()
        .map(|bytes| AlignedConstData::from_le_words(bytes))
        .collect();
    for (offset, kind, target) in image.relocs() {
        let value = match target {
            Some(code_cache::RelocTarget::Code(target)) => base + target,
            Some(code_cache::RelocTarget::Const { index, offset }) => {
                aligned_consts[index].as_ptr() as usize + offset
            }
            Some(code_cache::RelocTarget::Host(index)) => {
                match code_cache::ParsedImage::host_address(index) {
                    Some(address) => address,
                    None => return Ok(false),
                }
            }
            None => return Ok(false),
        };
        let Some(bytes) = code_cache::encode_site(image.text, offset, kind, value as u64) else {
            return Ok(false);
        };
        for (index, chunk) in bytes[..code_cache::site_len(kind)]
            .chunks_exact(4)
            .enumerate()
        {
            executable.patch_u32(
                offset + index * 4,
                u32::from_le_bytes(chunk.try_into().unwrap()),
            );
        }
    }

    let mut abi = blank_module_abi(module);
    let mut emitted: collections::Vec<Option<FunctionEmitSummary>> =
        collections::vec![None; module.functions.len()];
    for (index, cached) in image.functions.iter().enumerate() {
        let Some(cached) = cached else {
            continue;
        };
        abi.functions[index].total_frame_slots = cached.total_frame_slots;
        abi.functions[index].frame_prefix_slots = cached.frame_prefix_slots;
        emitted[index] = Some(FunctionEmitSummary {
            entry: unsafe { executable.fn_ptr::<NativeRootEntry>(cached.base) },
            internal_entry_addr: base + cached.internal_entry,
            text_len: cached.text_len,
            #[cfg(sf_has_guard_pages)]
            body_local_error_addr: base + cached.error_offset,
            #[cfg(sf_jitdump)]
            debug_regions: collections::Vec::new(),
        });
    }

    let written_len = executable.len();
    executable.set_len(image.info_table_offset);
    executable.emit_bytes(&emit_function_info_bytes(backend, &abi, &emitted));
    executable.set_len(written_len);
    executable.finish_write(0, written_len);
    let function_info_base = unsafe { executable.as_ptr().add(image.info_table_offset) };

    #[cfg(sf_has_guard_pages)]
    {
        let ranges: collections::Vec<_> = emitted
            .iter()
            .filter_map(|slot| slot.as_ref())
            .map(|entry| {
                (
                    entry.entry as usize,
                    entry.entry as usize + entry.text_len,
                    entry.body_local_error_addr,
                )
            })
            .collect();
        crate::vm::jit::runtime::trap_signal::register_jit_ranges(&ranges);
    }

    module
        .install_native_code_buffer(executable)
        .map_err(WasmError::internal)?;
    let compiled = Rc::new(CompiledNativeModule::from_streamed(
        backend,
        abi,
        aligned_consts,
    ));
    compiled.publish_local_call_infos(function_info_base);
    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };
        let code = NativeCode::new(Rc::clone(&compiled), MachineFuncId(func_idx as u32))
            .with_entry(
                emitted
                    .get(func_idx)
                    .and_then(|slot| slot.as_ref().map(|entry| entry.entry)),
            );
        spec.set_native_code(code, NativeCodeCache::compiled());
    }
    Ok(true)
}

fn finish_native_compile(
    backend: BackendConfig,
    module: &ModuleInst,
    groups: usize,
    ssa_ops: usize,
    lowered: LoweredMachineModule,
    #[cfg(sf_ir_dump)] dump_lir_inputs: Option<&[ir_dump::DumpFunctionLir]>,
) -> Result<(), WasmError> {
    let mir_ops: usize = lowered
        .module
        .functions
        .iter()
        .map(|f| f.program.blocks.iter().map(|b| b.ops.len()).sum::<usize>())
        .sum();
    let arch_lower_phase = phase_span("arch_lower");
    let mut compiled = Rc::new(CompiledNativeModule::new(
        backend,
        lowered.module,
        lowered.abi,
    )?);
    let entries = arch::dispatch_compile_module(module, &compiled)?;
    drop(arch_lower_phase);

    let bytes: usize = entries
        .iter()
        .filter_map(|e| e.as_ref().map(|e| e.text_len))
        .sum();
    set_native_stats(groups, ssa_ops, mir_ops, bytes);

    #[cfg(sf_ir_dump)]
    if ir_dump::dump_enabled() {
        let code_slices: collections::Vec<(u32, &[u8])> = entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                entry.as_ref().map(|e| {
                    // On Thumb-2 builds `e.entry` carries the interworking
                    // bit (LSB=1) so callers BLX correctly. The raw text
                    // starts at the masked address; reading from the tagged
                    // pointer would shift every function by one byte.
                    let ptr = (e.entry as usize & !1usize) as *const u8;
                    let len = e.text_len;
                    (idx as u32, unsafe { core::slice::from_raw_parts(ptr, len) })
                })
            })
            .collect();
        let dump_regions: collections::Vec<ir_dump::DumpFunctionRegions> = entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                entry.as_ref().map(|e| ir_dump::DumpFunctionRegions {
                    func_idx: idx as u32,
                    regions: e.debug_regions.clone(),
                })
            })
            .collect();
        let _ = ir_dump::write_module_dump(
            &module.name,
            module.functions.len(),
            dump_lir_inputs.unwrap_or(&[]),
            compiled.module(),
            compiled.abi(),
            &code_slices,
            &dump_regions,
        );
    }

    // Nothing consumes MachineIR after codegen, so it never survives into
    // the runtime module.
    if let Some(compiled_mut) = Rc::get_mut(&mut compiled) {
        compiled_mut.strip_machine_ir_for_runtime();
    }

    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };
        let mut code = NativeCode::new(Rc::clone(&compiled), MachineFuncId(func_idx as u32));
        let native_entry = entries.get(func_idx).and_then(|e| e.as_ref());
        code = code.with_entry(native_entry.map(|e| e.entry));
        spec.set_native_code(code, NativeCodeCache::compiled());
    }

    Ok(())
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
    // The batch pipeline exists to hold whole-module IR for the dump; without
    // a dump requested, compilation streams.
    if !ir_dump_enabled {
        return finish_native_compile_streaming(backend, module, store);
    }

    let mut groups = 0usize;
    let mut ssa_ops = 0usize;
    let is_local_func = local_function_flags(module);
    let decode_facts = DecodeFacts::new(store);
    let mut prepared_functions: collections::Vec<LowerFunctionInput> = collections::Vec::new();
    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };
        let sem_decode_function_phase =
            phase_span_with_function("sem_decode", Some(func_idx as u32));
        let semantic = decode_function_semantic(module.config(), &decode_facts, func_idx, backend)?;
        drop(sem_decode_function_phase);

        let ssa_lower_function_phase = phase_span_with_function("ssa_lower", Some(func_idx as u32));
        let prepared = prepare_function(
            PrepareInput {
                config: backend,
                function_index: Some(func_idx as u32),
            },
            ModuleFacts {
                is_local_func: &is_local_func,
            },
            semantic,
        )?;
        drop(ssa_lower_function_phase);
        groups += 1;
        ssa_ops += prepared
            .ssa
            .blocks
            .iter()
            .map(|block| block.ops.len())
            .sum::<usize>();
        let func_id = MachineFuncId(func_idx as u32);
        let result_count = spec.func_type().results().len() as u16;
        prepared_functions.push(LowerFunctionInput {
            id: func_id,
            frame: prepared.frame,
            ssa: prepared.ssa,
            result_count,
        });
    }

    #[cfg(sf_ir_dump)]
    let dump_lir_inputs = if ir_dump::dump_enabled() {
        Some(
            prepared_functions
                .iter()
                .map(|prepared| ir_dump::DumpFunctionLir {
                    func_idx: prepared.id.0,
                    ssa: prepared.ssa.clone(),
                })
                .collect::<collections::Vec<_>>(),
        )
    } else {
        None
    };

    #[cfg(sf_has_guard_pages)]
    let use_guard_pages = module
        .memories
        .first()
        .map(|m| m.has_guard_pages())
        .unwrap_or(false);
    #[cfg(sf_has_guard_pages)]
    let use_guard_pages = use_guard_pages && backend.gp_unit_bytes == 8;
    #[cfg(sf_has_guard_pages)]
    let use_stack_guard_pages = backend.gp_unit_bytes == 8;
    let mut lowered = lower_module_with_table_dispatch_modes(
        LowerModuleInput {
            backend,
            functions: prepared_functions,
            #[cfg(sf_has_guard_pages)]
            use_guard_pages,
            #[cfg(sf_has_guard_pages)]
            use_stack_guard_pages,
        },
        module.table_dispatch_modes(),
        store.self_absolute_range(),
    )?;
    #[cfg(any(sf_backend_arm64, sf_backend_x64))]
    {
        lowered.abi.memory0_is64 = module.memories.first().map(|memory| memory.limits.is64);
    }
    let module_opt_phase = phase_span("module_opt");
    optimize_module(&mut lowered.module);
    if backend.is_32bit_gp_target() {
        lowered
            .module
            .validate_32bit_gp_target(backend.first_fp_reg())?;
    }
    drop(module_opt_phase);

    finish_native_compile(
        backend,
        module,
        groups,
        ssa_ops,
        lowered,
        #[cfg(sf_ir_dump)]
        dump_lir_inputs.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use tracked_alloc::rc::Rc;
    #[cfg(any(sf_ir_dump, sf_jitdump))]
    use tracked_alloc::string::String;

    use super::ensure_module_compiled;
    use crate::collections;
    use crate::{
        module::{
            entities::FunctionSpec,
            type_context::TypeContext,
            type_defs::{CompositeType, DefType, FunctionType},
        },
        utils::limits::Limits,
        value_type::ValueType,
        vm::{
            jit::entities::FunctionInst, jit::entities::ModuleInst,
            jit::instance::tests::store as test_store,
        },
    };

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

    #[test]
    fn semantic_call_expansion_precedes_both_frame_plans() {
        use crate::vm::jit::wasm::semantic_ir::SemanticOpKind;
        for budget in [u32::MAX, 65_536] {
            let mut module = ModuleInst::new(
                crate::config::Config::new().compiler_ram_budget_bytes(budget),
                #[cfg(any(sf_ir_dump, sf_jitdump))]
                String::from("inline-test"),
                TypeContext::new(collections::vec![func_def(
                    collections::vec![ValueType::I32],
                    collections::vec![ValueType::I32],
                )]),
            );
            let ty = Rc::new(FunctionType::new(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I32],
            ));
            for (index, code) in [
                &[0x20, 0x00, 0x41, 0x01, 0x6a, 0x0b][..],
                &[0x20, 0x00, 0x10, 0x00, 0x0b][..],
            ]
            .into_iter()
            .enumerate()
            {
                let mut spec = FunctionSpec::new(Rc::clone(&ty), index as u32);
                spec.set_code(code.into());
                module.functions.push(FunctionInst::Local {
                    spec,
                    type_index: 0,
                });
            }
            let store = test_store(module);
            let module = store.module();
            let decode_facts = super::DecodeFacts::new(&store);
            let raw =
                super::decode_function_semantic_raw(&decode_facts, decode_facts.body(1).unwrap())
                    .unwrap();
            assert!(raw
                .ops
                .iter()
                .any(|op| matches!(op.kind, SemanticOpKind::CallDirect { .. })));
            let backend = crate::vm::jit::arch::backend_config();
            let mut pair_backend = backend;
            pair_backend.gp_unit_bytes = 4;
            assert_eq!(
                super::decode_function_semantic(module.config(), &decode_facts, 1, pair_backend)
                    .unwrap(),
                raw
            );
            let semantic =
                super::decode_function_semantic(module.config(), &decode_facts, 1, backend)
                    .unwrap();
            if backend.gp_unit_bytes == 8 && budget == u32::MAX {
                assert_eq!(semantic.local_count, 2);
                assert!(!semantic
                    .ops
                    .iter()
                    .any(|op| matches!(op.kind, SemanticOpKind::CallDirect { .. })));
            } else {
                assert_eq!(semantic, raw);
            }
            semantic.validate().unwrap();
            let is_local_func = super::local_function_flags(module);
            let inputs = super::CompileInputs {
                backend,
                config: module.config(),
                decode_facts: &decode_facts,
                is_local_func: &is_local_func,
                table_dispatch_modes: module.table_dispatch_modes(),
                self_absolute_range: store.self_absolute_range(),
                #[cfg(sf_has_guard_pages)]
                use_guard_pages: false,
                #[cfg(sf_has_guard_pages)]
                use_stack_guard_pages: false,
            };
            let mut abi = super::blank_module_abi(module);
            super::build_static_summaries(module, &inputs, &mut abi).unwrap();
            let prepared = crate::vm::jit::middle::prepare_function(
                crate::vm::jit::middle::PrepareInput {
                    config: backend,
                    function_index: Some(1),
                },
                crate::vm::jit::middle::ModuleFacts {
                    is_local_func: &is_local_func,
                },
                semantic,
            )
            .unwrap();
            assert_eq!(
                abi.functions[1].total_frame_slots,
                prepared.frame.total_slots()
            );
        }
    }

    #[test]
    fn compiles_all_local_functions_once() {
        let types = TypeContext::new(collections::vec![
            func_def(collections::vec![], collections::vec![]),
            func_def(collections::vec![ValueType::I32], collections::vec![]),
        ]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        let mut spec0 = FunctionSpec::new(
            Rc::new(FunctionType::new(collections::vec![], collections::vec![])),
            0,
        );
        spec0.set_code((&[0x0b][..]).into());
        let mut spec1 = FunctionSpec::new(
            Rc::new(FunctionType::new(
                collections::vec![ValueType::I32],
                collections::vec![],
            )),
            1,
        );
        spec1.set_code((&[0x20, 0x00, 0x1a, 0x0b][..]).into());
        module.functions.push(FunctionInst::Local {
            spec: spec0,
            type_index: 0,
        });
        module.functions.push(FunctionInst::Local {
            spec: spec1,
            type_index: 1,
        });
        let store = test_store(module);

        ensure_module_compiled(&store).expect("native compile should succeed");

        let first = store.module().functions[0]
            .spec()
            .and_then(|spec| spec.get_native_code())
            .expect("first native code");
        let second = store.module().functions[1]
            .spec()
            .and_then(|spec| spec.get_native_code())
            .expect("second native code");

        assert!(Rc::ptr_eq(first.compiled_rc(), second.compiled_rc()));
        assert_eq!(first.func_id().0, 0);
        assert_eq!(second.func_id().0, 1);
    }

    #[test]
    fn compiles_function_with_f64_local() {
        // (func (param f64) (result f64) (local.get 0))
        // Bytecode: local.get 0, end
        let types = TypeContext::new(collections::vec![func_def(
            collections::vec![ValueType::F64],
            collections::vec![ValueType::F64],
        )]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        let mut spec = FunctionSpec::new(
            Rc::new(FunctionType::new(
                collections::vec![ValueType::F64],
                collections::vec![ValueType::F64],
            )),
            0,
        );
        spec.set_code((&[0x20, 0x00, 0x0b][..]).into());
        module.functions.push(FunctionInst::Local {
            spec,
            type_index: 0,
        });
        let store = test_store(module);

        ensure_module_compiled(&store).expect("f64 local function should compile");
    }

    #[test]
    fn compiles_function_with_f32_local_and_add() {
        // (func (param f32 f32) (result f32) (f32.add (local.get 0) (local.get 1)))
        // Bytecode: local.get 0, local.get 1, f32.add, end
        let types = TypeContext::new(collections::vec![func_def(
            collections::vec![ValueType::F32, ValueType::F32],
            collections::vec![ValueType::F32],
        )]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        let mut spec = FunctionSpec::new(
            Rc::new(FunctionType::new(
                collections::vec![ValueType::F32, ValueType::F32],
                collections::vec![ValueType::F32],
            )),
            0,
        );
        spec.set_code((&[0x20, 0x00, 0x20, 0x01, 0x92, 0x0b][..]).into());
        module.functions.push(FunctionInst::Local {
            spec,
            type_index: 0,
        });
        let store = test_store(module);

        ensure_module_compiled(&store).expect("f32 add function should compile");
    }

    #[test]
    fn compiles_function_with_f32_local_in_if() {
        // (func (param f32) (param i32) (result f32)
        //   (if (result f32) (local.get 1)
        //     (then (local.get 0))
        //     (else (f32.const 0))
        //   ))
        // Bytecode:
        //   local.get 1     ;; 0x20 0x01
        //   if (result f32)  ;; 0x04 0x7d
        //   local.get 0     ;; 0x20 0x00
        //   else             ;; 0x05
        //   f32.const 0     ;; 0x43 0x00 0x00 0x00 0x00
        //   end              ;; 0x0b
        //   end              ;; 0x0b
        let types = TypeContext::new(collections::vec![func_def(
            collections::vec![ValueType::F32, ValueType::I32],
            collections::vec![ValueType::F32],
        )]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        let mut spec = FunctionSpec::new(
            Rc::new(FunctionType::new(
                collections::vec![ValueType::F32, ValueType::I32],
                collections::vec![ValueType::F32],
            )),
            0,
        );
        spec.set_code(
            (&[
                0x20, 0x01, // local.get 1
                0x04, 0x7d, // if (result f32)
                0x20, 0x00, // local.get 0
                0x05, // else
                0x43, 0x00, 0x00, 0x00, 0x00, // f32.const 0
                0x0b, // end
                0x0b, // end (function)
            ][..])
                .into(),
        );
        module.functions.push(FunctionInst::Local {
            spec,
            type_index: 0,
        });
        let store = test_store(module);

        ensure_module_compiled(&store).expect("f32 if/else function should compile");
    }

    #[test]
    fn compiles_f32_kahan_sum_style_loop() {
        // Reduced from `float_exprs.wast` `f32.kahan_sum`.
        //
        // The important shape is:
        // - three F32 locals
        // - nested `local.tee` on F32 values
        // - a loop backedge guarded by `br_if`
        // - a live F32 value carried through the block right up to the
        //   terminator
        //
        // Native ARM64 compilation was previously failing here with:
        // "missing float-width tracking for machine reg ... at bN terminator".
        let ty = Rc::new(FunctionType::new(
            collections::vec![ValueType::I32, ValueType::I32],
            collections::vec![ValueType::F32],
        ));
        let types = TypeContext::new(collections::vec![func_def(
            collections::vec![ValueType::I32, ValueType::I32],
            collections::vec![ValueType::F32],
        )]);
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            types,
        );
        let mut spec = FunctionSpec::new(Rc::clone(&ty), 0);
        spec.set_locals(collections::vec![
            ValueType::F32,
            ValueType::F32,
            ValueType::F32
        ]);
        spec.set_code(
            (&[
                0x02, 0x40, // block
                0x03, 0x40, // loop
                0x20, 0x00, // local.get 0
                0x2a, 0x02, 0x00, // f32.load align=2 offset=0
                0x20, 0x04, // local.get 4
                0x93, // f32.sub
                0x22, 0x04, // local.tee 4
                0x20, 0x03, // local.get 3
                0x92, // f32.add
                0x22, 0x02, // local.tee 2
                0x20, 0x03, // local.get 3
                0x93, // f32.sub
                0x20, 0x04, // local.get 4
                0x93, // f32.sub
                0x21, 0x04, // local.set 4
                0x20, 0x00, // local.get 0
                0x41, 0x04, // i32.const 4
                0x6a, // i32.add
                0x21, 0x00, // local.set 0
                0x20, 0x02, // local.get 2
                0x21, 0x03, // local.set 3
                0x20, 0x01, // local.get 1
                0x41, 0x7f, // i32.const -1
                0x6a, // i32.add
                0x22, 0x01, // local.tee 1
                0x0d, 0x00, // br_if 0
                0x0b, // end loop
                0x0b, // end block
                0x20, 0x02, // local.get 2
                0x0b, // end
            ][..])
                .into(),
        );
        module.functions.push(FunctionInst::Local {
            spec,
            type_index: 0,
        });
        module.memories.push(
            crate::vm::jit::test_support::heap_memory(
                &crate::config::Config::new(),
                Limits::new(1, Some(1)).unwrap(),
            )
            .expect("test memory within runtime limits"),
        );
        let store = test_store(module);

        ensure_module_compiled(&store).expect("f32 kahan-style loop should compile");
    }
}
