//! Shared native eval: call a JIT-compiled function entry point.
//!
//! This is identical across all architectures since the entry signature
//! and call convention are the same.

use crate::{
    error::WasmError,
    module::type_defs::FunctionType,
    vm::{
        jit::runtime::{
            code::NativeCode, collect_native_results_from_stack, context::NativeContext,
            StoreAccess,
        },
        jit::value_encoding::value_to_machine_raw_in_store,
        value::Value,
    },
};

#[cfg(sf_has_guard_pages)]
use super::helpers::trap_error;
#[cfg(sf_has_guard_pages)]
use crate::vm::jit::machine::machine_ir::MachineTrapKind;
#[cfg(sf_has_guard_pages)]
use crate::vm::jit::runtime::trap_signal;

#[cfg(sf_call_trace)]
use crate::vm::jit::debug::function_trace;

pub(crate) fn eval(
    access: &mut StoreAccess<'_>,
    local_index: u32,
    func_type: &FunctionType,
    code: &NativeCode,
    args: &[Value],
    backend: &'static str,
) -> Result<crate::collections::Vec<Value>, WasmError> {
    let _ = backend;
    if args.len() != func_type.params().len() {
        return Err(WasmError::invalid("invalid argument count"));
    }

    let compiled = code.compiled();
    let func_id = code.func_id();
    let runtime = compiled
        .abi()
        .functions
        .get(func_id.0 as usize)
        .ok_or_else(|| WasmError::internal("native entry function is missing runtime metadata"))?;
    let entry = code
        .native_entry()
        .ok_or_else(|| WasmError::internal("native entry is missing finalized code"))?;
    let store_ptr = access.store_pointer()?;

    let (stack_bytes, n_globals, installed) = access.with_store(|store| {
        if store.module().functions.get(local_index as usize).is_none() {
            return Err(WasmError::internal(
                "native entry function index is out of range",
            ));
        }
        Ok((
            store.config().get_wasm_stack_bytes(),
            store.module().globals.len(),
            store.native_context(),
        ))
    })??;
    let ctx = match installed {
        Some(ctx) => ctx,
        None => {
            let created = NativeContext::new(store_ptr, core::ptr::null_mut(), n_globals);
            access.with_store_mut(|store| store.install_native_context(created))?
        }
    };

    let (stack_base, activation) =
        unsafe { (*ctx).enter_activation(compiled, stack_bytes) }?;

    let result = (|| {
        ensure_stack_capacity(
            stack_base,
            unsafe { (*ctx).stack_end },
            runtime.total_frame_slots,
        )?;
        access.with_store_mut(|store| unsafe {
            for (index, arg) in args.iter().enumerate() {
                *stack_base.add(index) =
                    value_to_machine_raw_in_store(*arg, compiled.backend().gp_unit_bytes, store);
            }
        })?;

        #[cfg(sf_call_trace)]
        {
            function_trace::init_from_env();
            function_trace::native_root_entry(unsafe { &mut *ctx }, local_index, backend);
        }

        #[cfg(sf_has_guard_pages)]
        {
            use crate::vm::jit::runtime::context::ctx_offset;
            trap_signal::install_signal_handler();
            trap_signal::set_context_offsets(
                ctx_offset::TRAP_KIND as usize,
                ctx_offset::STACK_END as usize,
                ctx_offset::STACK_GUARD_END as usize,
            );
            trap_signal::reset_debug_state();
        }

        let status = unsafe { entry(ctx, stack_base) };
        let ctx = unsafe { &mut *ctx };

        #[cfg(sf_has_guard_pages)]
        if ctx.trap_kind != 0 {
            let error = match ctx.trap_kind {
                trap_signal::TRAP_STACK_OVERFLOW => trap_error(MachineTrapKind::StackOverflow),
                _ => trap_error(MachineTrapKind::MemoryOutOfBounds),
            };
            #[cfg(sf_call_trace)]
            function_trace::native_trap_current(ctx, &error);
            return Err(error);
        }

        if status != 0 {
            let error = ctx
                .error
                .take()
                .or_else(|| {
                    core::mem::take(&mut ctx.pending_escape).into_error(access.id().world())
                })
                .unwrap_or_else(|| {
                    WasmError::internal("native root entry failed without setting an error")
                });
            #[cfg(sf_call_trace)]
            function_trace::native_trap_current(ctx, &error);
            return Err(error);
        }

        let out = unsafe {
            access.with_store_mut(|store| {
                collect_native_results_from_stack(
                    stack_base,
                    func_type.results(),
                    compiled.backend().gp_unit_bytes,
                    store,
                )
            })??
        };
        #[cfg(sf_call_trace)]
        {
            let results_len = func_type.results().len();
            let results = unsafe { core::slice::from_raw_parts(stack_base, results_len) };
            function_trace::native_root_exit(ctx, local_index, results);
        }
        Ok(out)
    })();
    unsafe { (*ctx).leave_activation(activation) };
    result
}

pub(crate) fn ensure_stack_capacity(
    fp: *mut u64,
    stack_end: *mut u64,
    total_frame_slots: u16,
) -> Result<(), WasmError> {
    let end =
        (fp as usize).saturating_add(total_frame_slots as usize * core::mem::size_of::<u64>());
    if end > stack_end as usize {
        return Err(WasmError::exhaustion("stack overflow"));
    }
    Ok(())
}
