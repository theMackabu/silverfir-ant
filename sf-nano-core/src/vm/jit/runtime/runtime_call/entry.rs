use tracked_alloc::rc::Rc;

use crate::{
    error::WasmError,
    module::type_context::{check_function_types_equivalent, concrete_type_matches_cross_context},
    value_type::ValueType,
    vm::{
        jit::arch::backend_config,
        jit::entities::FunctionInst,
        jit::instance::JitInstance,
        jit::middle::frame::slots_of,
        jit::runtime::{
            self,
            common::{
                decode_metadata, internal_error, run_frame_call_with_status, trap_error,
                NativeCallStatus,
            },
            context::{NativeContext, PendingEscape},
            frame_values::FrameValues,
            preserved::{raise_exception_ref, take_exception},
            StoreAccess,
        },
        jit::value_encoding::localize,
        link::{value_matches_type, RefTypeOwner},
        tag::TagIdentity,
        value::{machine_raw_to_ref, RefValue, Value},
    },
};

#[cfg(test)]
use crate::vm::entities::Caller;

use super::abi::{
    RuntimeCallFrameRegion, RuntimeCallMeta, RuntimeCallTargetKind, RuntimeCallTypeCheckKind,
    RuntimeCatchClause,
};

/// Uniform entrypoint used by MachineIR runtime calls.
pub(crate) type RuntimeCallEntry =
    unsafe extern "C" fn(ctx: *mut NativeContext, frame: *mut u64, metadata: *const u8) -> u32;

#[inline]
pub(crate) fn call_runtime_entry_ptr() -> RuntimeCallEntry {
    runtime_call_entry
}

#[inline]
fn active_gp_unit_bytes() -> u8 {
    backend_config().gp_unit_bytes
}

#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
unsafe extern "C" fn runtime_call_entry(
    ctx: *mut NativeContext,
    frame: *mut u64,
    metadata: *const u8,
) -> u32 {
    run_frame_call_with_status(ctx, frame, metadata, |ctx, frame, meta| {
        invoke_runtime_call(ctx, frame, meta, metadata)
    })
}

#[inline]
unsafe fn frame_read(frame: *mut u64, slot: u16) -> u64 {
    unsafe { *frame.add(slot as usize) }
}

#[inline]
unsafe fn frame_write(frame: *mut u64, slot: u16, value: u64) {
    unsafe {
        *frame.add(slot as usize) = value;
    }
}

#[inline]
fn require_region_slots(
    region: RuntimeCallFrameRegion,
    expected: u16,
    label: &'static str,
) -> Result<(), WasmError> {
    if region.slots != expected {
        return Err(internal_error(label));
    }
    Ok(())
}

#[inline]
fn region_slot(
    region: RuntimeCallFrameRegion,
    index: u16,
    label: &'static str,
) -> Result<u16, WasmError> {
    if index >= region.slots {
        return Err(internal_error(label));
    }
    region
        .base_slot
        .checked_add(index)
        .ok_or_else(|| internal_error("runtime-call frame slot overflow"))
}

/// # Safety
///
/// `region` must lie in the live frame at `frame` and have the slots of every
/// value then read or written.
#[inline]
unsafe fn region_values(frame: *mut u64, region: RuntimeCallFrameRegion) -> FrameValues {
    unsafe {
        FrameValues::new(
            frame.add(usize::from(region.base_slot)),
            active_gp_unit_bytes(),
        )
    }
}

#[inline]
unsafe fn region_write(
    frame: *mut u64,
    region: RuntimeCallFrameRegion,
    index: u16,
    value: u64,
    label: &'static str,
) -> Result<(), WasmError> {
    unsafe {
        frame_write(frame, region_slot(region, index, label)?, value);
    }
    Ok(())
}

/// `metadata` is where `meta` has been read from.
#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
fn invoke_runtime_call(
    ctx: *mut NativeContext,
    frame: *mut u64,
    meta: &RuntimeCallMeta,
    metadata: *const u8,
) -> Result<NativeCallStatus, WasmError> {
    let frame_end = frame.wrapping_add(meta.frame_slots as usize);
    let status = match meta.target_kind()? {
        RuntimeCallTargetKind::RaiseException => {
            let raw = unsafe { frame_read(frame, meta.func_idx_source as u16) };
            raise_exception_ref(
                unsafe { &mut *ctx },
                machine_raw_to_ref(raw, active_gp_unit_bytes()),
            )?;
            NativeCallStatus::Thrown
        }
        RuntimeCallTargetKind::TakeException => {
            let first = metadata.wrapping_add(size_of::<RuntimeCallMeta>());
            return take_exception(unsafe { &mut *ctx }, frame, meta, |index| {
                let clause = first.wrapping_add(index * size_of::<RuntimeCatchClause>());
                unsafe { decode_metadata(clause) }.copied()
            });
        }
        RuntimeCallTargetKind::Immediate => call_runtime_by_local_index(
            ctx,
            frame,
            frame_end,
            meta.func_idx_source,
            meta.args,
            meta.results,
        )?,
        RuntimeCallTargetKind::FrameSlot => {
            let func_idx_slot = u16::try_from(meta.func_idx_source)
                .map_err(|_| internal_error("runtime-call func_idx source slot exceeds u16"))?;
            call_runtime_by_handle(
                ctx,
                frame,
                frame_end,
                machine_raw_to_ref(
                    unsafe { frame_read(frame, func_idx_slot) },
                    active_gp_unit_bytes(),
                ),
                meta.expected_type_idx,
                meta.type_check_kind()?,
                meta.args,
                meta.results,
            )?
        }
    };
    if meta.catches == 0 {
        return Ok(status);
    }
    unsafe {
        (*ctx).exception_answer = u32::from(status == NativeCallStatus::Thrown);
    }
    Ok(NativeCallStatus::Ok)
}

#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
fn call_runtime_by_local_index(
    ctx: *mut NativeContext,
    frame: *mut u64,
    frame_end: *mut u64,
    func_idx: u32,
    args_region: RuntimeCallFrameRegion,
    results_region: RuntimeCallFrameRegion,
) -> Result<NativeCallStatus, WasmError> {
    if let Some(status) =
        call_host_slots(ctx, frame, frame_end, func_idx, args_region, results_region)?
    {
        return Ok(status);
    }
    let mut target = runtime::current_store_access(unsafe { &*ctx })?;
    invoke_runtime_target(
        ctx,
        frame,
        frame_end,
        &mut target,
        func_idx,
        args_region,
        results_region,
    )
}

/// Call a host import that takes plain slots, handing it the frame's
/// argument slots directly. Returns `None` when the target is anything else.
#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
fn call_host_slots(
    ctx: *mut NativeContext,
    frame: *mut u64,
    frame_end: *mut u64,
    func_idx: u32,
    args_region: RuntimeCallFrameRegion,
    results_region: RuntimeCallFrameRegion,
) -> Result<Option<NativeCallStatus>, WasmError> {
    let (callback, func_type) = {
        let store = unsafe { &*ctx }
            .store()
            .ok_or_else(|| internal_error("runtime-call context is missing store"))?;
        match store.module().functions.get(func_idx as usize) {
            Some(FunctionInst::Host {
                callback,
                func_type,
                ..
            }) => match callback.slots() {
                Some(slots) => (Rc::clone(slots), Rc::clone(func_type)),
                None => return Ok(None),
            },
            _ => return Ok(None),
        }
    };

    require_region_slots(
        args_region,
        slots_of(func_type.params()),
        "runtime-call args span does not match function type",
    )?;
    require_region_slots(
        results_region,
        slots_of(func_type.results()),
        "runtime-call result span does not match function type",
    )?;

    let args = unsafe {
        core::slice::from_raw_parts(
            frame.add(args_region.base_slot as usize),
            args_region.slots as usize,
        )
    };
    let mut returned = crate::value::ValueBuffer::new(func_type.results().len(), 0u64);
    let stack_top = unsafe { (*ctx).suspend_for_call(frame_end) };
    let outcome = (callback.call)(args, &mut returned);
    let ctx = unsafe { &mut *ctx };
    ctx.resume_from_call(stack_top);
    // A handler that catches what the callee threw reads the views too.
    ctx.sync_views();
    match outcome {
        Ok(()) => {}
        Err(WasmError {
            repr: crate::error::ErrorRepr::Exception { exn, tag, .. },
        }) => return pass_on_exception(ctx, exn, tag).map(Some),
        Err(WasmError {
            repr:
                crate::error::ErrorRepr::HostThrow { .. }
                | crate::error::ErrorRepr::HostThrowValues { .. },
        }) => return Err(trap_error("slot callbacks cannot throw Wasm exceptions")),
        Err(other) => return Err(other),
    }

    for (index, (slot, ty)) in returned.iter().zip(func_type.results()).enumerate() {
        let raw = match ty {
            ValueType::I32 | ValueType::F32 => *slot as u32 as u64,
            _ => *slot,
        };
        unsafe {
            region_write(
                frame,
                results_region,
                index as u16,
                raw,
                "runtime-call result slot is out of bounds",
            )?;
        }
    }
    Ok(Some(NativeCallStatus::Ok))
}

#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
fn call_runtime_by_handle(
    ctx: *mut NativeContext,
    frame: *mut u64,
    frame_end: *mut u64,
    handle: RefValue,
    expected_type_idx: u32,
    type_check_kind: RuntimeCallTypeCheckKind,
    args_region: RuntimeCallFrameRegion,
    results_region: RuntimeCallFrameRegion,
) -> Result<NativeCallStatus, WasmError> {
    if handle.is_null() {
        // A `call_indirect` read the null from a table slot; a `call_ref`
        // was handed it.
        return Err(trap_error(match type_check_kind {
            RuntimeCallTypeCheckKind::IndirectCall => "uninitialized element",
            RuntimeCallTypeCheckKind::None | RuntimeCallTypeCheckKind::CallRef => {
                "null function reference"
            }
        }));
    }
    let (caller_handle, caller_id, owner_id, local_index) = {
        let caller_store = unsafe { &*ctx }
            .store()
            .ok_or_else(|| internal_error("runtime-call context is missing store"))?;
        let caller_id = caller_store.instance_backref().self_id();
        let localized = localize(caller_store, handle);
        if !localized.is_special() && localized.encoded() < caller_store.module().functions.len() {
            let local_index = u32::try_from(localized.encoded())
                .map_err(|_| internal_error("runtime-call local function index exceeds u32"))?;
            (
                caller_store.instance_backref().clone(),
                caller_id,
                caller_id,
                local_index,
            )
        } else {
            let entry = caller_store
                .function_entry_for_handle(localized)
                .ok_or_else(|| trap_error("invalid function reference"))?;
            (
                caller_store.instance_backref().clone(),
                caller_id,
                entry.owner,
                entry.local_index,
            )
        }
    };

    let mut target = if owner_id == caller_id {
        runtime::current_store_access(unsafe { &*ctx })?
    } else {
        let token = caller_handle
            .checkout(owner_id)
            .ok_or_else(|| internal_error("runtime-call referenced dead function owner"))?;
        StoreAccess::checked_out(token)
    };

    if target.id() == caller_id {
        target.with_store(|store| {
            validate_runtime_target_type(
                store,
                local_index,
                store,
                expected_type_idx,
                type_check_kind,
            )
        })??;
    } else {
        target.with_store(|owner_store| {
            let caller_store = unsafe { &*ctx }
                .store()
                .ok_or_else(|| internal_error("runtime-call context is missing store"))?;
            validate_runtime_target_type(
                owner_store,
                local_index,
                caller_store,
                expected_type_idx,
                type_check_kind,
            )
        })??;
    }

    invoke_runtime_target(
        ctx,
        frame,
        frame_end,
        &mut target,
        local_index,
        args_region,
        results_region,
    )
}

fn validate_runtime_target_type(
    owner_store: &JitInstance,
    local_index: u32,
    caller_store: &JitInstance,
    expected_type_idx: u32,
    type_check_kind: RuntimeCallTypeCheckKind,
) -> Result<(), WasmError> {
    if expected_type_idx == u32::MAX {
        return Ok(());
    }
    let callee = owner_store
        .module()
        .functions
        .get(local_index as usize)
        .ok_or_else(|| internal_error("runtime-call referenced invalid function index"))?;
    let actual_type_idx = callee.type_index();
    let compatible = if actual_type_idx != u32::MAX {
        concrete_type_matches_cross_context(
            &owner_store.module().types,
            actual_type_idx,
            &caller_store.module().types,
            expected_type_idx,
        )
    } else {
        let expected_type = caller_store
            .module()
            .get_type(expected_type_idx)
            .ok_or_else(|| internal_error("runtime-call expected type index is out of range"))?;
        expected_type.as_ref() == callee.func_type()
            || check_function_types_equivalent(
                expected_type.as_ref(),
                callee.func_type(),
                &caller_store.module().types,
            )
    };
    if compatible {
        return Ok(());
    }
    let trap = match type_check_kind {
        RuntimeCallTypeCheckKind::CallRef => "call_ref type mismatch",
        RuntimeCallTypeCheckKind::IndirectCall => "indirect call type mismatch",
        RuntimeCallTypeCheckKind::None => "call_ref type mismatch",
    };
    Err(trap_error(trap))
}

#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
fn invoke_runtime_target(
    ctx: *mut NativeContext,
    frame: *mut u64,
    frame_end: *mut u64,
    target: &mut StoreAccess<'_>,
    local_index: u32,
    args_region: RuntimeCallFrameRegion,
    results_region: RuntimeCallFrameRegion,
) -> Result<NativeCallStatus, WasmError> {
    let func_type = target.with_store(|store| {
        let callee = store
            .module()
            .functions
            .get(local_index as usize)
            .ok_or_else(|| internal_error("runtime-call referenced invalid function index"))?;
        Ok::<_, WasmError>(callee.func_type_rc())
    })??;

    require_region_slots(
        args_region,
        slots_of(func_type.params()),
        "runtime-call args span does not match function type",
    )?;
    require_region_slots(
        results_region,
        slots_of(func_type.results()),
        "runtime-call result span does not match function type",
    )?;

    let mut args = crate::value::ValueBuffer::new(func_type.params().len(), Value::default());
    {
        let frame_owner = unsafe { &*ctx }
            .store()
            .ok_or_else(|| internal_error("runtime-call context is missing frame owner"))?;
        // Safety: the region lies in the caller's frame and fits the types.
        let mut values = unsafe { region_values(frame, args_region) };
        for (slot, ty) in args.iter_mut().zip(func_type.params()) {
            *slot = values.read(*ty, frame_owner)?;
        }
    }
    let mut ret_vals = crate::value::ValueBuffer::new(func_type.results().len(), Value::default());
    let stack_top = unsafe { (*ctx).suspend_for_call(frame_end) };
    let outcome = runtime::eval_access(target, local_index, &args, &mut ret_vals);
    let ctx = unsafe { &mut *ctx };
    ctx.resume_from_call(stack_top);
    // A handler that catches what the callee threw reads the views too.
    ctx.sync_views();
    match outcome {
        Ok(()) => {}
        Err(WasmError {
            repr:
                crate::error::ErrorRepr::HostThrow {
                    tag,
                    args: exn_args,
                },
        }) => {
            if !validate_host_throw_payload(tag, &exn_args, ctx) {
                return Err(trap_error("host threw mistyped exception"));
            }
            let handle = target.with_store_mut(|store| store.alloc_exn(tag, exn_args))?;
            ctx.pending_escape = PendingEscape::Throw { exn: handle, tag };
            return Ok(NativeCallStatus::Thrown);
        }
        Err(WasmError {
            repr: crate::error::ErrorRepr::Exception { exn, tag, .. },
        }) => return pass_on_exception(ctx, exn, tag),
        Err(other) => return Err(other),
    };

    {
        let frame_owner = ctx
            .store_mut()
            .ok_or_else(|| internal_error("runtime-call context is missing frame owner"))?;
        // Safety: as for the arguments.
        let mut values = unsafe { region_values(frame, results_region) };
        for (value, ty) in ret_vals.iter().zip(func_type.results()) {
            values.write(*value, *ty, frame_owner);
        }
    }

    Ok(NativeCallStatus::Ok)
}

/// Another instance, or a nested call the host made, let an exception out. It
/// keeps its identity on the way through.
fn pass_on_exception(
    ctx: &mut NativeContext,
    exn: crate::RefValue,
    tag: TagIdentity,
) -> Result<NativeCallStatus, WasmError> {
    let store = ctx
        .store()
        .ok_or_else(|| internal_error("runtime-call context is missing store"))?;
    if exn.world != store.instance_backref().self_id().world() {
        return Err(trap_error("exception belongs to a different runtime world"));
    }
    if store.exn_tag(exn.raw) != Some(tag) {
        return Err(trap_error("invalid exception reference"));
    }
    ctx.pending_escape = PendingEscape::Throw { exn: exn.raw, tag };
    Ok(NativeCallStatus::Thrown)
}

/// Validate a host-throw payload against the tag signature. A mismatch means
/// the embedder built a malformed throw and should trap rather than propagate.
fn validate_host_throw_payload(tag: TagIdentity, payload: &[Value], ctx: &NativeContext) -> bool {
    let Some(store) = ctx.store() else {
        return false;
    };
    let Some(tag_inst) = store.module().tags.iter().find(|t| t.handle == tag) else {
        return false;
    };
    let Some(ty) = store.module().types.get_function_type(tag_inst.type_index) else {
        return false;
    };
    let params = ty.params();
    if payload.len() != params.len() {
        return false;
    }
    for (value, expected) in payload.iter().zip(params.iter()) {
        if !value_matches_type(value, *expected, RefTypeOwner::Jit(store)) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use crate::collections;
    use crate::vm::jit::entities::FunctionInst;
    #[cfg(any(sf_ir_dump, sf_jitdump))]
    use tracked_alloc::string::String;
    use tracked_alloc::{boxed::Box, rc::Rc};

    use super::*;
    use crate::{
        module::{type_context::TypeContext, type_defs::FunctionType},
        utils::limits::Limits,
        value_type::ValueType,
        vm::{
            jit::entities::ModuleInst,
            jit::instance::JitInstance,
            jit::runtime::{common::NativeCallStatus, context::NativeContextBox},
            link::{InstanceToken, LinkRegistry},
        },
    };

    fn test_context(module: ModuleInst) -> (InstanceToken, NativeContextBox) {
        let registry = LinkRegistry::new();
        let (id, instance) = registry.reserve_instance();
        let n_globals = module.globals.len();
        let store = Box::new(JitInstance::new_with_registries(
            module,
            instance,
            registry.function_registry_shared(),
            registry.ref_registry_shared(),
        ));
        registry.instance_table().occupy_jit(id, store).unwrap();
        let token = registry.instance_table().checkout(id).unwrap();
        let ctx = NativeContext::new(
            token.jit_pointer().unwrap(),
            core::ptr::null_mut(),
            n_globals,
        );
        (token, ctx)
    }

    fn call_runtime<T: Copy>(ctx: &mut NativeContext, frame: &mut [u64], meta: &T) -> u32 {
        let entry = call_runtime_entry_ptr();
        unsafe { entry(ctx, frame.as_mut_ptr(), (meta as *const T).cast::<u8>()) }
    }

    #[test]
    fn runtime_call_marshals_frame_slots() {
        fn host_add(
            _caller: &mut Caller,
            args: &[Value],
            results: &mut [Value],
        ) -> Result<(), WasmError> {
            let lhs = match args[0] {
                Value::I32(value) => value,
                _ => panic!("unexpected arg"),
            };
            let rhs = match args[1] {
                Value::I32(value) => value,
                _ => panic!("unexpected arg"),
            };
            results[0] = Value::I32(lhs + rhs);
            Ok(())
        }

        let func_type = Rc::new(FunctionType::new(
            collections::vec![ValueType::I32, ValueType::I32],
            collections::vec![ValueType::I32],
        ));
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            TypeContext::new(collections::Vec::new()),
        );
        module.functions.push(FunctionInst::Host {
            type_index: u32::MAX,
            func_type,
            callback: crate::vm::entities::HostCallback::new(host_add),
        });
        module.memories.push(
            crate::vm::jit::test_support::heap_memory(
                &crate::config::Config::new(),
                Limits::new(1, Some(1)).unwrap(),
            )
            .expect("test memory within runtime limits"),
        );
        let (_store, mut ctx) = test_context(module);
        let meta = RuntimeCallMeta {
            func_idx_source: 0,
            func_idx_source_kind: RuntimeCallTargetKind::Immediate as u32,
            expected_type_idx: u32::MAX,
            type_check_kind: RuntimeCallTypeCheckKind::None as u32,
            args: RuntimeCallFrameRegion {
                base_slot: 0,
                slots: 2,
            },
            results: RuntimeCallFrameRegion {
                base_slot: 0,
                slots: 1,
            },
            frame_slots: 3,
            catches: 0,
        };
        let mut frame = [7, 5, 99];

        let status = call_runtime(&mut ctx, &mut frame, &meta);

        assert_eq!(status, NativeCallStatus::Ok as u32);
        assert_eq!(frame[0], 12);
        assert!(ctx.error.is_none());
    }

    #[test]
    fn runtime_call_reads_dynamic_target_slot() {
        fn host_add(
            _caller: &mut Caller,
            args: &[Value],
            results: &mut [Value],
        ) -> Result<(), WasmError> {
            let lhs = match args[0] {
                Value::I32(value) => value,
                _ => panic!("unexpected arg"),
            };
            let rhs = match args[1] {
                Value::I32(value) => value,
                _ => panic!("unexpected arg"),
            };
            results[0] = Value::I32(lhs + rhs);
            Ok(())
        }

        let func_type = Rc::new(FunctionType::new(
            collections::vec![ValueType::I32, ValueType::I32],
            collections::vec![ValueType::I32],
        ));
        let mut module = ModuleInst::new(
            crate::config::Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("m"),
            TypeContext::new(collections::Vec::new()),
        );
        module.functions.push(FunctionInst::Host {
            type_index: u32::MAX,
            func_type,
            callback: crate::vm::entities::HostCallback::new(host_add),
        });
        module.memories.push(
            crate::vm::jit::test_support::heap_memory(
                &crate::config::Config::new(),
                Limits::new(1, Some(1)).unwrap(),
            )
            .expect("test memory within runtime limits"),
        );
        let (mut store, mut ctx) = test_context(module);
        store.jit_mut().unwrap().register_local_function(0);
        let meta = RuntimeCallMeta {
            func_idx_source: 2,
            func_idx_source_kind: RuntimeCallTargetKind::FrameSlot as u32,
            expected_type_idx: u32::MAX,
            type_check_kind: RuntimeCallTypeCheckKind::None as u32,
            args: RuntimeCallFrameRegion {
                base_slot: 0,
                slots: 2,
            },
            results: RuntimeCallFrameRegion {
                base_slot: 0,
                slots: 1,
            },
            frame_slots: 3,
            catches: 0,
        };
        let mut frame = [7, 5, 0];

        let status = call_runtime(&mut ctx, &mut frame, &meta);

        assert_eq!(status, NativeCallStatus::Ok as u32);
        assert_eq!(frame[0], 12);
        assert!(ctx.error.is_none());
    }
}
