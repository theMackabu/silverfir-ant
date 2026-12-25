//! Shared native eval: call a JIT-compiled function entry point.
//!
//! This is identical across all architectures since the entry signature
//! and call convention are the same.

use tracked_alloc::rc::Rc;

use crate::{
    error::WasmError,
    module::type_defs::FunctionType,
    value_type::ValueType,
    vm::{
        jit::instance::JitInstance,
        jit::runtime::{
            code::{CompiledNativeModule, NativeCode, NativeRootEntry},
            context::NativeContext,
            frame_values::FrameValues,
            StoreAccess,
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

#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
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

        unsafe { (*ctx).mark_ready(code.compiled_rc()) };
        let status = unsafe { entry(ctx, stack_base) };
        let ctx = unsafe { &mut *ctx };
        if let Some(error) = failure(ctx, status) {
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

/// The error with which a native entry that returned `status` has ended, if any.
#[inline]
fn failure(ctx: &mut NativeContext, status: u32) -> Option<WasmError> {
    #[cfg(sf_has_guard_pages)]
    let failed = status != 0 || ctx.trap_kind != 0;
    #[cfg(not(sf_has_guard_pages))]
    let failed = status != 0;
    failed.then(|| take_failure(ctx))
}

/// Leaves nothing of the failure in `ctx`, where the calls that wait for this
/// one would take it for their own.
#[cold]
fn take_failure(ctx: &mut NativeContext) -> WasmError {
    #[cfg(sf_has_guard_pages)]
    match core::mem::take(&mut ctx.trap_kind) {
        0 => {}
        trap_signal::TRAP_STACK_OVERFLOW => return trap_error(MachineTrapKind::StackOverflow),
        _ => return trap_error(MachineTrapKind::MemoryOutOfBounds),
    }
    let error = ctx.error.take().or_else(|| {
        let escape = core::mem::take(&mut ctx.pending_escape);
        escape.into_error(ctx.store()?)
    });
    error
        .unwrap_or_else(|| WasmError::internal("native root entry failed without setting an error"))
}

/// A call over plain slots that needs none of the preparations of [`eval`],
/// because the same code was entered before and nothing has changed since.
pub(crate) struct ReadyCall {
    ctx: *mut NativeContext,
    frame: *mut u64,
    entry: NativeRootEntry,
    /// One bit for each result of 32 bits, whose slot may hold more.
    narrow_results: u64,
    /// The code must outlive the call even if the instance lets go of it.
    code: Rc<CompiledNativeModule>,
}

impl ReadyCall {
    /// `None` if the call has to go through [`eval`], which also reports what
    /// is wrong with it. That includes every call with more results than
    /// `narrow_results` has bits.
    #[inline]
    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    pub(crate) fn prepare(
        store: &JitInstance,
        func_type: &FunctionType,
        code: &NativeCode,
        args: &[u64],
        results: &[u64],
    ) -> Option<Self> {
        let (params, returned) = (func_type.params(), func_type.results());
        if args.len() != params.len()
            || results.len() != returned.len()
            || results.len() > u64::BITS as usize
        {
            return None;
        }
        let ctx = store.native_context()?;
        let entry = code.native_entry()?;
        let compiled = code.compiled_rc();
        // Safety: the store owns the context, and no guest runs right now.
        let context = unsafe { &*ctx };
        let frame = context.ready_stack(compiled, store.module())?;
        let function = compiled.abi().functions.get(code.func_id().0 as usize)?;
        ensure_stack_capacity(frame, context.stack_end, function.total_frame_slots).ok()?;
        for (index, (arg, ty)) in args.iter().zip(params).enumerate() {
            // Safety: the frame has a home for every parameter.
            unsafe { *frame.add(index) = narrow_slot(*arg, *ty) };
        }
        let is_narrow = |ty: &ValueType| matches!(ty, ValueType::I32 | ValueType::F32);
        let narrow_results = returned
            .iter()
            .rev()
            .fold(0, |bits, ty| bits << 1 | u64::from(is_narrow(ty)));
        Some(Self {
            ctx,
            frame,
            entry,
            narrow_results,
            code: Rc::clone(compiled),
        })
    }

    #[inline]
    #[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
    pub(crate) fn run(self, results: &mut [u64]) -> Result<(), WasmError> {
        let Self {
            ctx,
            frame,
            entry,
            narrow_results,
            code: _code,
        } = self;
        #[cfg(sf_has_guard_pages)]
        trap_signal::reset_debug_state();
        // Safety: `prepare` has checked what `eval` establishes, and nothing
        // has run in between.
        unsafe {
            (*ctx).begin_ready_call();
            let status = entry(ctx, frame);
            let error = failure(&mut *ctx, status);
            (*ctx).end_ready_call();
            if let Some(error) = error {
                return Err(error);
            }
            for (index, result) in results.iter_mut().enumerate() {
                let slot = *frame.add(index);
                let narrow = narrow_results >> index & 1 != 0;
                *result = if narrow { u64::from(slot as u32) } else { slot };
            }
        }
        Ok(())
    }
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
