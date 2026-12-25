//! Shared native eval: call a JIT-compiled function entry point.
//!
//! This is identical across all architectures since the entry signature
//! and call convention are the same.

use crate::{
    error::WasmError,
    module::type_defs::FunctionType,
    value_type::ValueType,
    vm::{
        jit::runtime::{
            code::NativeCode, context::NativeContext, frame_values::FrameValues, StoreAccess,
        },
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
use crate::vm::jit::{debug::function_trace, middle::frame::slots_of};

/// Where one evaluation takes its arguments from and leaves its results.
/// Slots carry numeric values as plain 64-bit words and need no store.
pub(crate) enum EvalIo<'a> {
    Values {
        args: &'a [Value],
        results: &'a mut [Value],
    },
    Slots {
        args: &'a [u64],
        results: &'a mut [u64],
    },
}

impl EvalIo<'_> {
    #[inline]
    fn arity(&self) -> (usize, usize) {
        match self {
            Self::Values { args, results } => (args.len(), results.len()),
            Self::Slots { args, results } => (args.len(), results.len()),
        }
    }
}

#[inline]
fn narrow_slot(slot: u64, ty: ValueType) -> u64 {
    match ty {
        ValueType::I32 | ValueType::F32 => slot as u32 as u64,
        _ => slot,
    }
}

pub(crate) fn eval(
    access: &mut StoreAccess<'_>,
    local_index: u32,
    func_type: &FunctionType,
    code: &NativeCode,
    mut io: EvalIo<'_>,
) -> Result<(), WasmError> {
    if io.arity() != (func_type.params().len(), func_type.results().len()) {
        return Err(WasmError::invalid("argument/result arity mismatch"));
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

    let (stack_bytes, host_reserve, n_globals, installed) = access.with_store(|store| {
        if store.module().functions.get(local_index as usize).is_none() {
            return Err(WasmError::internal(
                "native entry function index is out of range",
            ));
        }
        Ok((
            store.config().get_wasm_stack_bytes(),
            store.config().get_native_stack_reserve_bytes(),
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
        unsafe { (*ctx).enter_activation(compiled, stack_bytes, host_reserve) }?;

    let result = (|| {
        ensure_stack_capacity(
            stack_base,
            unsafe { (*ctx).stack_end },
            runtime.total_frame_slots,
        )?;
        match &io {
            EvalIo::Values { args, .. } => access.with_store_mut(|store| {
                // Safety: the frame has a home for every parameter.
                let mut frame =
                    unsafe { FrameValues::new(stack_base, compiled.backend().gp_unit_bytes) };
                for (arg, ty) in args.iter().zip(func_type.params()) {
                    frame.write(*arg, *ty, store);
                }
            })?,
            EvalIo::Slots { args, .. } => {
                for (index, (arg, ty)) in args.iter().zip(func_type.params()).enumerate() {
                    unsafe { *stack_base.add(index) = narrow_slot(*arg, *ty) };
                }
            }
        }

        #[cfg(sf_call_trace)]
        {
            function_trace::init_from_env();
            function_trace::native_root_entry(
                unsafe { &mut *ctx },
                local_index,
                crate::vm::jit::arch::active_native_backend_name(),
            );
        }

        #[cfg(sf_has_guard_pages)]
        {
            use crate::vm::jit::runtime::context::ctx_offset;
            trap_signal::install_signal_handler(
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
                    let escape = core::mem::take(&mut ctx.pending_escape);
                    escape.into_error(ctx.store()?)
                })
                .unwrap_or_else(|| {
                    WasmError::internal("native root entry failed without setting an error")
                });
            #[cfg(sf_call_trace)]
            function_trace::native_trap_current(ctx, &error);
            return Err(error);
        }

        match &mut io {
            EvalIo::Values { results, .. } => access.with_store_mut(|store| {
                // Safety: the function left all its results from slot zero on.
                let mut frame =
                    unsafe { FrameValues::new(stack_base, compiled.backend().gp_unit_bytes) };
                for (result, ty) in results.iter_mut().zip(func_type.results()) {
                    *result = frame.read(*ty, store)?;
                }
                Ok::<_, WasmError>(())
            })??,
            EvalIo::Slots { results, .. } => {
                for (index, (result, ty)) in results.iter_mut().zip(func_type.results()).enumerate()
                {
                    *result = narrow_slot(unsafe { *stack_base.add(index) }, *ty);
                }
            }
        }
        #[cfg(sf_call_trace)]
        {
            let results_len = usize::from(slots_of(func_type.results()));
            let results = unsafe { core::slice::from_raw_parts(stack_base, results_len) };
            function_trace::native_root_exit(ctx, local_index, results);
        }
        Ok(())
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
