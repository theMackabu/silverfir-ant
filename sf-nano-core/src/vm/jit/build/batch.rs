//! Compiling a module as a whole.
//!
//! This path keeps every function's IR until the end, for the IR dump. Without
//! a dump requested, compilation streams.

use tracked_alloc::rc::Rc;
use tracked_alloc::{phase_span, phase_span_with_function};

#[cfg(sf_ir_dump)]
use crate::vm::jit::debug::ir_dump;
use crate::{
    collections,
    error::WasmError,
    vm::{
        jit::arch,
        jit::backend::BackendConfig,
        jit::entities::ModuleInst,
        jit::instance::JitInstance,
        jit::machine::{
            lower_module_with_table_dispatch_modes, machine_ir::MachineFuncId, optimize_module,
            LowerFunctionInput, LowerModuleInput, LoweredMachineModule,
        },
        jit::middle::{prepare_function, ModuleFacts, PrepareInput},
        jit::runtime::code::CompiledNativeModule,
        jit::wasm::context::DecodeFacts,
    },
};

use super::{decode_function_semantic, link::attach_code, local_function_flags, set_native_stats};

pub(super) fn compile_whole_module(
    backend: BackendConfig,
    module: &ModuleInst,
    store: &JitInstance,
) -> Result<(), WasmError> {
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
    let dump_lir_inputs = prepared_functions
        .iter()
        .map(|prepared| ir_dump::DumpFunctionLir {
            func_idx: prepared.id.0,
            ssa: prepared.ssa.clone(),
        })
        .collect::<collections::Vec<_>>();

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
    optimize_module(&mut lowered.module, &lowered.abi.functions);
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
        &dump_lir_inputs,
    )
}

fn finish_native_compile(
    backend: BackendConfig,
    module: &ModuleInst,
    groups: usize,
    ssa_ops: usize,
    lowered: LoweredMachineModule,
    #[cfg(sf_ir_dump)] dump_lir_inputs: &[ir_dump::DumpFunctionLir],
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
        let written = ir_dump::write_module_dump(
            &module.name,
            module.functions.len(),
            dump_lir_inputs,
            compiled.module(),
            compiled.abi(),
            &code_slices,
            &dump_regions,
        );
        if let Err(error) = written {
            std::eprintln!("[sf-nano] native dump incomplete: {error}");
        }
    }

    // Nothing consumes MachineIR after codegen, so it never survives into
    // the runtime module.
    if let Some(compiled_mut) = Rc::get_mut(&mut compiled) {
        compiled_mut.strip_machine_ir_for_runtime();
    }

    attach_code(module, &compiled, |func_idx| {
        Some(entries.get(func_idx)?.as_ref()?.entry)
    });

    Ok(())
}
