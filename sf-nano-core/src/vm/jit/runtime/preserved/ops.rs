use crate::{
    collections,
    constants::WASM_PAGE_SIZE,
    error::WasmError,
    module::type_context::concrete_type_matches_cross_context,
    module::type_defs::{CompositeType, FieldType, PackedType, StorageType},
    value_type::ValueType,
    vm::{
        entities::{MemInst, TableInst},
        jit::arch::backend_config,
        jit::gc_heap::GcRef,
        jit::instance::JitInstance,
        jit::middle::frame::slots_of,
        jit::runtime::{
            self,
            common::{internal_error, trap_error, NativeCallStatus},
            context::{NativeContext, PendingEscape},
            frame_values::FrameValues,
            runtime_call::{RuntimeCallFrameRegion, RuntimeCallMeta, RuntimeCatchClause},
            StoreAccess,
        },
        jit::value_encoding::{
            absolutize, retag_for_container, try_machine_raw_to_value_in_store,
            value_to_machine_raw_in_store,
        },
        link::{ref_type_matches, InstanceId, RefRegistryEntry, RefTypeOwner},
        tag::TagIdentity,
        value::{machine_raw_to_ref, ref_to_machine_raw, RefValue, Value},
    },
};

#[inline]
fn current_store(ctx: &NativeContext) -> Result<&JitInstance, WasmError> {
    let store = ctx
        .store()
        .ok_or_else(|| internal_error("preserved helper context is missing store"))?;
    Ok(store)
}

#[inline]
fn current_store_mut(ctx: &mut NativeContext) -> Result<&mut JitInstance, WasmError> {
    ctx.store_mut()
        .ok_or_else(|| internal_error("preserved helper context is missing store"))
}

#[inline]
pub(super) fn active_gp_unit_bytes() -> u8 {
    backend_config().gp_unit_bytes
}

#[inline]
fn ref_from_machine(raw_ref: u64) -> RefValue {
    machine_raw_to_ref(raw_ref, active_gp_unit_bytes())
}

#[inline]
fn ref_to_machine(handle: RefValue) -> u64 {
    ref_to_machine_raw(handle, active_gp_unit_bytes())
}

pub(super) fn do_ref_absolutize(ctx: &NativeContext, raw_ref: u64) -> Result<u64, WasmError> {
    Ok(ref_to_machine(absolutize(
        current_store(ctx)?,
        ref_from_machine(raw_ref),
    )))
}

#[inline]
fn value_from_machine(
    ctx: &NativeContext,
    raw: u64,
    ty: crate::value_type::ValueType,
) -> Result<Value, WasmError> {
    try_machine_raw_to_value_in_store(
        raw,
        ty,
        active_gp_unit_bytes(),
        current_store(ctx).expect("store"),
    )
}

#[inline]
fn value_to_machine(store: &mut JitInstance, value: Value) -> u64 {
    value_to_machine_raw_in_store(value, active_gp_unit_bytes(), store)
}

#[inline]
unsafe fn frame_read(frame: *mut u64, slot: u16) -> u64 {
    unsafe { *frame.add(slot as usize) }
}

#[inline]
unsafe fn frame_write(frame: *mut u64, slot: u16, value: u64) {
    unsafe { *frame.add(slot as usize) = value };
}

#[inline]
fn require_arg_slots(actual: u16, expected: u16, label: &'static str) -> Result<(), WasmError> {
    if actual != expected {
        return Err(internal_error(label));
    }
    Ok(())
}

fn read_exn_payload_fields(
    frame: *mut u64,
    start_slot: u16,
    slot_count: u16,
    params: &[ValueType],
    store: &JitInstance,
    label: &'static str,
) -> Result<collections::Vec<Value>, WasmError> {
    require_arg_slots(slot_count, slots_of(params), label)?;
    // Safety: compiled code stored the payload in its frame, from `start_slot` on.
    let mut payload =
        unsafe { FrameValues::new(frame.add(usize::from(start_slot)), active_gp_unit_bytes()) };
    params.iter().map(|ty| payload.read(*ty, store)).collect()
}

/// The counterpart of [`read_exn_payload_fields`].
fn write_exn_payload_fields(
    frame: *mut u64,
    payload: RuntimeCallFrameRegion,
    params: &[ValueType],
    fields: &[Value],
    store: &mut JitInstance,
) -> Result<(), WasmError> {
    let label = "catch payload span does not match tag arity";
    require_arg_slots(payload.slots, slots_of(params), label)?;
    require_arg_slots(fields.len() as u16, params.len() as u16, label)?;
    // Safety: compiled code reserved these slots of its frame for the payload.
    let mut slots = unsafe {
        FrameValues::new(
            frame.add(usize::from(payload.base_slot)),
            active_gp_unit_bytes(),
        )
    };
    for (value, ty) in fields.iter().zip(params) {
        slots.write(*value, *ty, store);
    }
    Ok(())
}

pub(super) fn do_eh_alloc_exn_ref(
    ctx: &mut NativeContext,
    frame: *mut u64,
    tag_idx: u32,
    start_slot: u16,
    slot_count: u16,
) -> Result<u64, WasmError> {
    let store = current_store_mut(ctx)?;
    let tag_inst = store
        .module()
        .tags
        .get(tag_idx as usize)
        .copied()
        .ok_or_else(|| internal_error("eh_alloc_exn_ref: tag index out of range"))?;
    let tag_ty = store
        .module()
        .types
        .get_function_type(tag_inst.type_index)
        .cloned()
        .ok_or_else(|| internal_error("eh_alloc_exn_ref: tag has no function type"))?;
    let fields = read_exn_payload_fields(
        frame,
        start_slot,
        slot_count,
        tag_ty.params(),
        store,
        "eh_alloc_exn_ref args span does not match tag arity",
    )?;

    let handle = store.alloc_exn(tag_inst.handle, fields);
    store.keep_exn(handle);
    Ok(ref_to_machine(handle))
}

pub(super) fn do_eh_throw(
    ctx: &mut NativeContext,
    frame: *mut u64,
    tag_idx: u32,
    start_slot: u16,
    slot_count: u16,
) -> Result<(), WasmError> {
    let (tag_identity, exn_handle) = {
        let store = current_store_mut(ctx)?;
        let tag_inst = store
            .module()
            .tags
            .get(tag_idx as usize)
            .copied()
            .ok_or_else(|| internal_error("eh_throw: tag index out of range"))?;
        let tag_ty = store
            .module()
            .types
            .get_function_type(tag_inst.type_index)
            .cloned()
            .ok_or_else(|| internal_error("eh_throw: tag has no function type"))?;
        let fields = read_exn_payload_fields(
            frame,
            start_slot,
            slot_count,
            tag_ty.params(),
            store,
            "eh_throw args span does not match tag arity",
        )?;
        let exn_handle = store.alloc_exn(tag_inst.handle, fields);
        (tag_inst.handle, exn_handle)
    };

    raise_exception(ctx, tag_identity, exn_handle)
}

pub(super) fn do_eh_throw_ref(
    ctx: &mut NativeContext,
    frame: *mut u64,
    exnref_slot: u16,
) -> Result<(), WasmError> {
    let raw = unsafe { frame_read(frame, exnref_slot) };
    let exn_handle = ref_from_machine(raw);
    let tag_identity = raise_exception_ref(ctx, exn_handle)?;
    raise_exception(ctx, tag_identity, exn_handle)
}

/// Put the exception `exn` names in flight and return its tag.
pub(in crate::vm::jit::runtime) fn raise_exception_ref(
    ctx: &mut NativeContext,
    exn: RefValue,
) -> Result<TagIdentity, WasmError> {
    if exn.is_null() {
        return Err(trap_error("null reference"));
    }
    let tag = current_store(ctx)?
        .exn_tag(exn)
        .ok_or_else(|| trap_error("throw_ref operand is not an exception"))?;
    ctx.pending_escape = PendingEscape::Throw { exn, tag };
    Ok(tag)
}

/// Let the first clause that matches catch the exception in flight: write what
/// it asks for to the frame and answer with its number. If none does, answer
/// with one more than the last, or let the exception leave the function.
pub(in crate::vm::jit::runtime) fn take_exception(
    ctx: &mut NativeContext,
    frame: *mut u64,
    meta: &RuntimeCallMeta,
    clause: impl Fn(usize) -> Result<RuntimeCatchClause, WasmError>,
) -> Result<NativeCallStatus, WasmError> {
    let PendingEscape::Throw { exn, tag } = ctx.pending_escape else {
        return Err(internal_error(
            "exception handler entered without an exception",
        ));
    };
    for number in 0..meta.func_idx_source {
        let clause = clause(number as usize)?;
        if !catch_with(ctx, frame, exn, tag, clause)? {
            continue;
        }
        if clause.reference.slots != 0 {
            current_store(ctx)?.keep_exn(exn);
            unsafe { frame_write(frame, clause.reference.base_slot, ref_to_machine(exn)) };
        } else {
            current_store(ctx)?.drop_caught_exn(exn);
        }
        ctx.pending_escape = PendingEscape::None;
        ctx.exception_answer = number;
        return Ok(NativeCallStatus::Ok);
    }
    if meta.catches == 0 {
        return Ok(NativeCallStatus::Thrown);
    }
    ctx.exception_answer = meta.func_idx_source;
    Ok(NativeCallStatus::Ok)
}

/// Whether `clause` matches the exception. If so, its payload is written.
fn catch_with(
    ctx: &mut NativeContext,
    frame: *mut u64,
    exn: RefValue,
    tag: TagIdentity,
    clause: RuntimeCatchClause,
) -> Result<bool, WasmError> {
    if clause.tag_idx == u32::MAX {
        return Ok(true);
    }
    let store = current_store_mut(ctx)?;
    let tag_inst = store
        .module()
        .tags
        .get(clause.tag_idx as usize)
        .copied()
        .ok_or_else(|| internal_error("catch: tag index out of range"))?;
    if tag_inst.handle != tag {
        return Ok(false);
    }
    let tag_ty = store
        .module()
        .types
        .get_function_type(tag_inst.type_index)
        .cloned()
        .ok_or_else(|| internal_error("catch: tag has no function type"))?;
    let fields = match store.ref_entry_for_handle(exn) {
        Some(RefRegistryEntry::Exn(exn)) => exn,
        _ => return Err(trap_error("invalid exception reference during catch")),
    };
    write_exn_payload_fields(
        frame,
        clause.payload,
        tag_ty.params(),
        &fields.fields,
        store,
    )?;
    Ok(true)
}

fn raise_exception(
    ctx: &mut NativeContext,
    tag_identity: TagIdentity,
    exn_handle: RefValue,
) -> Result<(), WasmError> {
    ctx.pending_escape = PendingEscape::Throw {
        exn: exn_handle,
        tag: tag_identity,
    };

    Err(WasmError {
        repr: crate::error::ErrorRepr::Exception {
            exn: crate::RefValue::from_vm(
                exn_handle,
                current_store(ctx)?.instance_backref().self_id().world(),
            ),
            tag: tag_identity,
            module_tag_name: None,
        },
    })
}

#[inline]
pub(super) fn memory(ctx: &NativeContext, mem_idx: u32) -> Result<&MemInst, WasmError> {
    current_store(ctx)?
        .module()
        .memories
        .get(mem_idx as usize)
        .ok_or_else(|| internal_error("preserved helper referenced invalid memory index"))
}

#[inline]
pub(super) fn table(ctx: &NativeContext, table_idx: u32) -> Result<&TableInst, WasmError> {
    current_store(ctx)?
        .module()
        .tables
        .get(table_idx as usize)
        .ok_or_else(|| internal_error("preserved helper referenced invalid table index"))
}

pub(super) fn do_ref_func(ctx: &mut NativeContext, func_idx: u32) -> Result<u64, WasmError> {
    let store = current_store(ctx)?;
    let handle = store
        .module()
        .function_handle(func_idx as usize)
        .ok_or_else(|| internal_error("preserved helper referenced invalid function index"))?;
    Ok(ref_to_machine(handle))
}

pub(super) fn do_ref_as_non_null(raw_ref: u64) -> Result<u64, WasmError> {
    let handle = ref_from_machine(raw_ref);
    if handle.is_null() {
        return Err(trap_error("null reference"));
    }
    Ok(ref_to_machine(handle))
}

#[inline]
pub(super) fn do_ref_eq(lhs: u64, rhs: u64) -> u64 {
    u64::from(lhs == rhs)
}

pub(super) fn do_ref_i31(ctx: &mut NativeContext, raw_value: u64) -> Result<u64, WasmError> {
    let handle = current_store_mut(ctx)?.register_i31(raw_value as u32 as i32);
    Ok(ref_to_machine(handle))
}

fn decode_i31(store: &JitInstance, handle: RefValue) -> Result<i32, WasmError> {
    if handle.is_null() {
        return Err(trap_error("null i31 reference"));
    }
    if handle.is_extern() {
        return Err(trap_error("invalid i31 reference"));
    }
    match store.ref_entry_for_handle(handle) {
        Some(RefRegistryEntry::I31(value)) => Ok(value),
        _ => Err(trap_error("invalid i31 reference")),
    }
}

pub(super) fn do_i31_get_s(ctx: &mut NativeContext, raw_ref: u64) -> Result<u64, WasmError> {
    let handle = ref_from_machine(raw_ref);
    let value = decode_i31(current_store(ctx)?, handle)? as u32 & 0x7fff_ffff;
    let signed = if (value & 0x4000_0000) != 0 {
        value | 0x8000_0000
    } else {
        value
    };
    Ok(signed as u64)
}

pub(super) fn do_i31_get_u(ctx: &mut NativeContext, raw_ref: u64) -> Result<u64, WasmError> {
    let handle = ref_from_machine(raw_ref);
    let value = decode_i31(current_store(ctx)?, handle)? as u32 & 0x7fff_ffff;
    Ok(value as u64)
}

pub(super) fn do_any_convert_extern(raw_ref: u64) -> Result<u64, WasmError> {
    let handle = ref_from_machine(raw_ref)
        .to_any()
        .map_err(|_| trap_error("any.convert_extern: value is not in extern hierarchy"))?;
    Ok(ref_to_machine(handle))
}

pub(super) fn do_extern_convert_any(raw_ref: u64) -> Result<u64, WasmError> {
    let handle = ref_from_machine(raw_ref)
        .to_extern()
        .map_err(|_| trap_error("extern.convert_any: value is not in aggregate hierarchy"))?;
    Ok(ref_to_machine(handle))
}

#[inline]
fn decode_reftype(imm0: u32, imm1: u32) -> crate::value_type::RefType {
    let encoded = (u64::from(imm1) << 32) | u64::from(imm0);
    crate::value_type::RefType::decode_from_u64(encoded)
}

pub(super) fn do_ref_test(
    ctx: &NativeContext,
    imm0: u32,
    imm1: u32,
    raw_ref: u64,
) -> Result<u64, WasmError> {
    let target_type = decode_reftype(imm0, imm1);
    let handle = ref_from_machine(raw_ref);
    let is_match = if handle.is_null() {
        target_type.nullable
    } else {
        ref_type_matches(
            handle,
            &target_type.heap_type,
            RefTypeOwner::Jit(current_store(ctx)?),
        )?
    };
    Ok(u64::from(is_match))
}

pub(super) fn do_ref_cast(
    ctx: &NativeContext,
    imm0: u32,
    imm1: u32,
    raw_ref: u64,
) -> Result<u64, WasmError> {
    let target_type = decode_reftype(imm0, imm1);
    let handle = ref_from_machine(raw_ref);

    if handle.is_null() {
        return if target_type.nullable {
            Ok(ref_to_machine(handle))
        } else {
            Err(trap_error("cast failure"))
        };
    }

    if ref_type_matches(
        handle,
        &target_type.heap_type,
        RefTypeOwner::Jit(current_store(ctx)?),
    )? {
        Ok(ref_to_machine(handle))
    } else {
        Err(trap_error("cast failure"))
    }
}

pub(super) fn do_struct_new_default(
    ctx: &mut NativeContext,
    type_idx: u32,
) -> Result<u64, WasmError> {
    let store = current_store_mut(ctx)?;
    let fields = {
        let def_type = store
            .module()
            .types
            .get(type_idx)
            .ok_or_else(|| internal_error("preserved helper referenced invalid type index"))?;
        let struct_type = match &def_type.composite {
            CompositeType::Struct(struct_type) => struct_type,
            _ => return Err(internal_error("preserved helper expected a struct type")),
        };
        struct_type
            .fields
            .iter()
            .map(|field| Value::default_for_type(field.storage.to_valtype()))
            .collect()
    };
    let gc_ref = store.gc_heap().borrow_mut().alloc_struct(type_idx, fields);
    let handle = store.register_gc_ref(gc_ref);
    Ok(ref_to_machine(handle))
}

pub(super) fn do_struct_new(
    ctx: &mut NativeContext,
    type_idx: u32,
    payload_ptr: u64,
    count: u32,
) -> Result<u64, WasmError> {
    let store = current_store_mut(ctx)?;
    let count = count as usize;
    let raw_fields = if count == 0 {
        &[][..]
    } else {
        let ptr = payload_ptr as usize as *const u64;
        if ptr.is_null() {
            return Err(internal_error("struct.new payload pointer was null"));
        }
        unsafe { core::slice::from_raw_parts(ptr, count) }
    };
    let fields = {
        let def_type = store
            .module()
            .types
            .get(type_idx)
            .ok_or_else(|| internal_error("preserved helper referenced invalid type index"))?;
        let struct_type = match &def_type.composite {
            CompositeType::Struct(struct_type) => struct_type,
            _ => return Err(internal_error("preserved helper expected a struct type")),
        };
        if struct_type.fields.len() != count {
            return Err(internal_error(
                "struct.new field count mismatches struct type",
            ));
        }
        struct_type
            .fields
            .iter()
            .zip(raw_fields)
            .map(|(field, raw)| {
                try_machine_raw_to_value_in_store(
                    *raw,
                    field.storage.to_valtype(),
                    active_gp_unit_bytes(),
                    store,
                )
            })
            .collect::<Result<_, _>>()?
    };
    let gc_ref = store.gc_heap().borrow_mut().alloc_struct(type_idx, fields);
    let handle = store.register_gc_ref(gc_ref);
    Ok(ref_to_machine(handle))
}

fn struct_field_storage(
    store: &JitInstance,
    type_idx: u32,
    field_idx: u32,
) -> Result<StorageType, WasmError> {
    let def_type = store
        .module()
        .types
        .get(type_idx)
        .ok_or_else(|| internal_error("preserved helper referenced invalid type index"))?;
    let struct_type = match &def_type.composite {
        CompositeType::Struct(struct_type) => struct_type,
        _ => return Err(internal_error("preserved helper expected a struct type")),
    };
    struct_type
        .fields
        .get(field_idx as usize)
        .map(|field| field.storage)
        .ok_or_else(|| internal_error("preserved helper referenced invalid field index"))
}

struct ResolvedGcRef {
    access: StoreAccess<'static>,
    gc_ref: GcRef,
}

impl ResolvedGcRef {
    #[inline]
    fn owner(&self) -> InstanceId {
        self.access.id()
    }

    #[inline]
    fn with_store<R>(
        &self,
        use_store: impl for<'store> FnOnce(&'store JitInstance) -> Result<R, WasmError>,
    ) -> Result<R, WasmError> {
        self.access.with_store(use_store)?
    }

    #[inline]
    fn with_store_mut<R>(
        &mut self,
        use_store: impl for<'store> FnOnce(&'store mut JitInstance) -> Result<R, WasmError>,
    ) -> Result<R, WasmError> {
        self.access.with_store_mut(use_store)?
    }
}

fn gc_store_access(
    ctx: &NativeContext,
    owner: InstanceId,
    invalid_ref: &'static str,
) -> Result<StoreAccess<'static>, WasmError> {
    let current = current_store(ctx)?.instance_backref();
    if owner == current.self_id() {
        return runtime::current_store_access(ctx);
    }

    let token = current
        .checkout(owner)
        .ok_or_else(|| trap_error(invalid_ref))?;
    if token.jit_pointer().is_none() {
        return Err(trap_error(invalid_ref));
    }
    Ok(StoreAccess::checked_out(token))
}

#[inline(never)]
fn foreign_object_has_type(
    access: &StoreAccess<'_>,
    gc_ref: GcRef,
    current: &JitInstance,
    expected: u32,
) -> Result<bool, WasmError> {
    access.with_store(|origin| {
        let actual = origin.gc_heap().borrow().type_idx(gc_ref);
        actual.is_ok_and(|actual| {
            concrete_type_matches_cross_context(
                &origin.module().types,
                actual,
                &current.module().types,
                expected,
            )
        })
    })
}

/// Look up the object behind `handle`. If `type_idx` names a type of the
/// current instance, the object must be of that type. It may belong to another
/// instance.
///
/// Validation already rules out any other type. This keeps a value of one type
/// from being taken for another should validation ever miss a case.
fn resolve_gc_ref(
    ctx: &NativeContext,
    handle: RefValue,
    type_idx: Option<u32>,
    null_ref: &'static str,
    invalid_ref: &'static str,
) -> Result<ResolvedGcRef, WasmError> {
    if handle.is_null() {
        return Err(trap_error(null_ref));
    }
    if handle.is_extern() {
        return Err(trap_error(invalid_ref));
    }

    let current = current_store(ctx)?;
    let (owner, gc_ref) = match current.ref_entry_for_handle(handle) {
        Some(RefRegistryEntry::Gc { owner, gc_ref }) => (owner, gc_ref),
        _ => return Err(trap_error(invalid_ref)),
    };
    let access = gc_store_access(ctx, owner, invalid_ref)?;
    if let Some(expected) = type_idx {
        let has_type = if owner == current.instance_backref().self_id() {
            let actual = current.gc_heap().borrow().type_idx(gc_ref);
            actual.is_ok_and(|actual| current.module().is_declared_subtype(actual, expected))
        } else {
            foreign_object_has_type(&access, gc_ref, current, expected)?
        };
        if !has_type {
            return Err(trap_error(invalid_ref));
        }
    }
    Ok(ResolvedGcRef { access, gc_ref })
}

fn resolve_struct_ref(
    ctx: &NativeContext,
    handle: RefValue,
    type_idx: u32,
) -> Result<ResolvedGcRef, WasmError> {
    resolve_gc_ref(
        ctx,
        handle,
        Some(type_idx),
        "null structure reference",
        "invalid structure reference",
    )
}

fn extend_packed_field(value: Value, storage: StorageType, signed: bool) -> Value {
    match (value, storage) {
        (Value::I32(raw), StorageType::Packed(PackedType::I8)) => {
            if signed {
                Value::I32((raw as i8) as i32)
            } else {
                Value::I32(raw & 0xFF)
            }
        }
        (Value::I32(raw), StorageType::Packed(PackedType::I16)) => {
            if signed {
                Value::I32((raw as i16) as i32)
            } else {
                Value::I32(raw & 0xFFFF)
            }
        }
        _ => value,
    }
}

fn array_element_field(store: &JitInstance, type_idx: u32) -> Result<FieldType, WasmError> {
    let def_type = store
        .module()
        .types
        .get(type_idx)
        .ok_or_else(|| internal_error("preserved helper referenced invalid type index"))?;
    let array_type = match &def_type.composite {
        CompositeType::Array(array_type) => array_type,
        _ => return Err(internal_error("preserved helper expected an array type")),
    };
    Ok(array_type.element)
}

fn array_element_storage(store: &JitInstance, type_idx: u32) -> Result<StorageType, WasmError> {
    Ok(array_element_field(store, type_idx)?.storage)
}

fn data_array_element_size(storage: StorageType) -> Result<usize, WasmError> {
    match storage {
        StorageType::Packed(PackedType::I8) => Ok(1),
        StorageType::Packed(PackedType::I16) => Ok(2),
        StorageType::Val(ValueType::I32 | ValueType::F32) => Ok(4),
        StorageType::Val(ValueType::I64 | ValueType::F64) => Ok(8),
        StorageType::Val(ValueType::V128) => Err(internal_error(
            "v128 arrays are not supported by preserved helpers",
        )),
        StorageType::Val(ValueType::Ref(_) | ValueType::Unknown) => Err(internal_error(
            "preserved helper expected a numeric array element type",
        )),
    }
}

fn value_from_data_bytes(storage: StorageType, bytes: &[u8]) -> Result<Value, WasmError> {
    Ok(match storage {
        StorageType::Packed(PackedType::I8) => Value::I32(i32::from(bytes[0])),
        StorageType::Packed(PackedType::I16) => {
            Value::I32(i32::from(u16::from_le_bytes([bytes[0], bytes[1]])))
        }
        StorageType::Val(ValueType::I32) => {
            Value::I32(i32::from_le_bytes(bytes.try_into().unwrap()))
        }
        StorageType::Val(ValueType::I64) => {
            Value::I64(i64::from_le_bytes(bytes.try_into().unwrap()))
        }
        StorageType::Val(ValueType::F32) => Value::F32(f32::from_bits(u32::from_le_bytes(
            bytes.try_into().unwrap(),
        ))),
        StorageType::Val(ValueType::F64) => Value::F64(f64::from_bits(u64::from_le_bytes(
            bytes.try_into().unwrap(),
        ))),
        StorageType::Val(ValueType::V128) => {
            return Err(internal_error(
                "v128 arrays are not supported by preserved helpers",
            ));
        }
        StorageType::Val(ValueType::Ref(_) | ValueType::Unknown) => {
            return Err(internal_error(
                "preserved helper expected a numeric array element type",
            ));
        }
    })
}

/// `type_idx` is `None` for an instruction that takes an array of any type.
fn resolve_array_ref(
    ctx: &NativeContext,
    handle: RefValue,
    type_idx: Option<u32>,
) -> Result<ResolvedGcRef, WasmError> {
    resolve_gc_ref(
        ctx,
        handle,
        type_idx,
        "null array reference",
        "invalid array reference",
    )
}

pub(super) fn do_struct_get(
    ctx: &mut NativeContext,
    type_idx: u32,
    field_idx: u32,
    raw_ref: u64,
    signed: Option<bool>,
) -> Result<u64, WasmError> {
    let storage = struct_field_storage(current_store(ctx)?, type_idx, field_idx)?;
    let origin = resolve_struct_ref(ctx, ref_from_machine(raw_ref), type_idx)?;
    let gc_ref = origin.gc_ref;
    let value = origin.with_store(|origin_store| {
        let gc_heap = origin_store.gc_heap().borrow();
        let value = gc_heap
            .get_struct(gc_ref)
            .map_err(|_| trap_error("invalid structure reference"))?
            .fields
            .get(field_idx as usize)
            .copied()
            .ok_or_else(|| internal_error("preserved helper referenced invalid struct field"))?;
        Ok(value)
    })?;
    let value = match signed {
        Some(is_signed) => extend_packed_field(value, storage, is_signed),
        None => value,
    };
    // GC fields are absolute Values. The origin scope is closed before the
    // value is localized into the current instance's frame representation.
    Ok(value_to_machine(current_store_mut(ctx)?, value))
}

pub(super) fn do_struct_set(
    ctx: &mut NativeContext,
    type_idx: u32,
    field_idx: u32,
    raw_ref: u64,
    raw_value: u64,
) -> Result<(), WasmError> {
    let handle = ref_from_machine(raw_ref);
    let storage = struct_field_storage(current_store(ctx)?, type_idx, field_idx)?;
    let value = value_from_machine(ctx, raw_value, storage.to_valtype())?;
    let mut origin = resolve_struct_ref(ctx, handle, type_idx)?;
    let gc_ref = origin.gc_ref;
    origin.with_store_mut(|origin_store| {
        let mut gc_heap = origin_store.gc_heap().borrow_mut();
        let gc_struct = gc_heap
            .get_struct_mut(gc_ref)
            .map_err(|_| trap_error("invalid structure reference"))?;
        let Some(field) = gc_struct.fields.get_mut(field_idx as usize) else {
            return Err(internal_error(
                "preserved helper referenced invalid struct field",
            ));
        };
        *field = value;
        Ok(())
    })
}

pub(super) fn do_array_new_default(
    ctx: &mut NativeContext,
    type_idx: u32,
    length_raw: u64,
) -> Result<u64, WasmError> {
    let (elem_type, length) = {
        let store = current_store(ctx)?;
        let def_type = store
            .module()
            .types
            .get(type_idx)
            .ok_or_else(|| internal_error("preserved helper referenced invalid type index"))?;
        let array_type = match &def_type.composite {
            CompositeType::Array(array_type) => array_type,
            _ => return Err(internal_error("preserved helper expected an array type")),
        };
        (
            array_type.element.storage.to_valtype(),
            length_raw as u32 as usize,
        )
    };
    let init = Value::default_for_type(elem_type);
    let mut elements = crate::collections::Vec::new();
    elements
        .try_reserve(length)
        .map_err(|_| trap_error("out of memory"))?;
    elements.resize(length, init);
    let handle = {
        let store = current_store_mut(ctx)?;
        let gc_ref = store.gc_heap().borrow_mut().alloc_array(type_idx, elements);
        store.register_gc_ref(gc_ref)
    };
    Ok(ref_to_machine(handle))
}

pub(super) fn do_array_new(
    ctx: &mut NativeContext,
    type_idx: u32,
    init_raw: u64,
    length_raw: u64,
) -> Result<u64, WasmError> {
    let (init, length) = {
        let store = current_store_mut(ctx)?;
        let storage = array_element_storage(store, type_idx)?;
        let elem_type = storage.to_valtype();
        (
            try_machine_raw_to_value_in_store(init_raw, elem_type, active_gp_unit_bytes(), store)?,
            length_raw as u32 as usize,
        )
    };
    let mut elements = crate::collections::Vec::new();
    elements
        .try_reserve(length)
        .map_err(|_| trap_error("out of memory"))?;
    elements.resize(length, init);
    let handle = {
        let store = current_store_mut(ctx)?;
        let gc_ref = store.gc_heap().borrow_mut().alloc_array(type_idx, elements);
        store.register_gc_ref(gc_ref)
    };
    Ok(ref_to_machine(handle))
}

pub(super) fn do_array_get(
    ctx: &mut NativeContext,
    type_idx: u32,
    raw_ref: u64,
    raw_index: u64,
    signed: Option<bool>,
) -> Result<u64, WasmError> {
    let storage = array_element_storage(current_store(ctx)?, type_idx)?;
    let origin = resolve_array_ref(ctx, ref_from_machine(raw_ref), Some(type_idx))?;
    let gc_ref = origin.gc_ref;
    let index = raw_index as u32 as usize;
    let value = origin.with_store(|origin_store| {
        let gc_heap = origin_store.gc_heap().borrow();
        let value = gc_heap
            .get_array(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?
            .elements
            .get(index)
            .copied()
            .ok_or_else(|| trap_error("array element index out of bounds"))?;
        Ok(value)
    })?;
    let value = match signed {
        Some(is_signed) => extend_packed_field(value, storage, is_signed),
        None => value,
    };
    // As for struct.get, localize only after the absolute GC value has left
    // the origin materialization scope.
    Ok(value_to_machine(current_store_mut(ctx)?, value))
}

pub(super) fn do_array_len(ctx: &NativeContext, raw_ref: u64) -> Result<u64, WasmError> {
    let origin = resolve_array_ref(ctx, ref_from_machine(raw_ref), None)?;
    let gc_ref = origin.gc_ref;
    let len = origin.with_store(|origin_store| {
        let gc_heap = origin_store.gc_heap().borrow();
        Ok(gc_heap
            .get_array(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?
            .elements
            .len())
    })?;
    Ok(len as u32 as u64)
}

pub(super) fn do_array_set(
    ctx: &mut NativeContext,
    type_idx: u32,
    raw_ref: u64,
    raw_index: u64,
    raw_value: u64,
) -> Result<(), WasmError> {
    let handle = ref_from_machine(raw_ref);
    let index = raw_index as u32 as usize;
    let storage = array_element_storage(current_store(ctx)?, type_idx)?;
    let value = value_from_machine(ctx, raw_value, storage.to_valtype())?;
    let mut origin = resolve_array_ref(ctx, handle, Some(type_idx))?;
    let gc_ref = origin.gc_ref;
    origin.with_store_mut(|origin_store| {
        let mut gc_heap = origin_store.gc_heap().borrow_mut();
        let gc_array = gc_heap
            .get_array_mut(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?;
        let Some(element) = gc_array.elements.get_mut(index) else {
            return Err(trap_error("array element index out of bounds"));
        };
        *element = value;
        Ok(())
    })
}

pub(super) fn do_array_new_fixed(
    ctx: &mut NativeContext,
    type_idx: u32,
    payload_ptr: u64,
    count: u32,
) -> Result<u64, WasmError> {
    let store = current_store_mut(ctx)?;
    let storage = array_element_storage(store, type_idx)?;
    let count = count as usize;
    let raw_values = if count == 0 {
        &[][..]
    } else {
        let ptr = payload_ptr as usize as *const u64;
        if ptr.is_null() {
            return Err(internal_error("array.new_fixed payload pointer was null"));
        }
        unsafe { core::slice::from_raw_parts(ptr, count) }
    };
    let mut elements = crate::collections::Vec::new();
    elements
        .try_reserve(count)
        .map_err(|_| trap_error("out of memory"))?;
    for raw in raw_values {
        elements.push(try_machine_raw_to_value_in_store(
            *raw,
            storage.to_valtype(),
            active_gp_unit_bytes(),
            store,
        )?);
    }
    let gc_ref = store.gc_heap().borrow_mut().alloc_array(type_idx, elements);
    let handle = store.register_gc_ref(gc_ref);
    Ok(ref_to_machine(handle))
}

pub(super) fn do_array_fill(
    ctx: &mut NativeContext,
    type_idx: u32,
    raw_ref: u64,
    raw_index: u64,
    raw_value: u64,
    raw_len: u64,
) -> Result<(), WasmError> {
    let handle = ref_from_machine(raw_ref);
    let index = raw_index as u32 as usize;
    let len = raw_len as u32 as usize;
    let storage = array_element_storage(current_store(ctx)?, type_idx)?;
    let value = value_from_machine(ctx, raw_value, storage.to_valtype())?;
    let mut origin = resolve_array_ref(ctx, handle, Some(type_idx))?;
    let gc_ref = origin.gc_ref;
    origin.with_store_mut(|origin_store| {
        let mut gc_heap = origin_store.gc_heap().borrow_mut();
        let gc_array = gc_heap
            .get_array_mut(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?;
        if index.saturating_add(len) > gc_array.elements.len() {
            return Err(trap_error("array element index out of bounds"));
        }
        gc_array.elements[index..index + len].fill(value);
        Ok(())
    })
}

pub(super) fn do_array_copy(
    ctx: &mut NativeContext,
    dst_type_idx: u32,
    src_type_idx: u32,
    raw_dst_ref: u64,
    raw_dst_index: u64,
    raw_src_ref: u64,
    raw_src_index: u64,
    raw_len: u64,
) -> Result<(), WasmError> {
    let dst_handle = ref_from_machine(raw_dst_ref);
    let src_handle = ref_from_machine(raw_src_ref);
    let dst_index = raw_dst_index as u32 as usize;
    let src_index = raw_src_index as u32 as usize;
    let len = raw_len as u32 as usize;
    let mut dst = resolve_array_ref(ctx, dst_handle, Some(dst_type_idx))?;
    let src = resolve_array_ref(ctx, src_handle, Some(src_type_idx))?;
    let dst_gc_ref = dst.gc_ref;
    let src_gc_ref = src.gc_ref;

    if dst.owner() == src.owner() && dst_gc_ref == src_gc_ref {
        return dst.with_store_mut(|origin_store| {
            let mut gc_heap = origin_store.gc_heap().borrow_mut();
            let gc_array = gc_heap
                .get_array_mut(dst_gc_ref)
                .map_err(|_| trap_error("invalid array reference"))?;
            if src_index.saturating_add(len) > gc_array.elements.len()
                || dst_index.saturating_add(len) > gc_array.elements.len()
            {
                return Err(trap_error("array element index out of bounds"));
            }
            gc_array
                .elements
                .copy_within(src_index..src_index + len, dst_index);
            Ok(())
        });
    }

    let copied = src.with_store(|src_store| {
        let gc_heap = src_store.gc_heap().borrow();
        let src_array = gc_heap
            .get_array(src_gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?;
        if src_index.saturating_add(len) > src_array.elements.len() {
            return Err(trap_error("array element index out of bounds"));
        }
        Ok(src_array.elements[src_index..src_index + len].to_vec())
    })?;

    dst.with_store_mut(|dst_store| {
        let mut gc_heap = dst_store.gc_heap().borrow_mut();
        let dst_array = gc_heap
            .get_array_mut(dst_gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?;
        if dst_index.saturating_add(len) > dst_array.elements.len() {
            return Err(trap_error("array element index out of bounds"));
        }
        dst_array.elements[dst_index..dst_index + len].copy_from_slice(&copied);
        Ok(())
    })
}

pub(super) fn do_array_init_data(
    ctx: &mut NativeContext,
    type_idx: u32,
    data_idx: u32,
    raw_ref: u64,
    raw_dst_index: u64,
    raw_src_index: u64,
    raw_len: u64,
) -> Result<(), WasmError> {
    let handle = ref_from_machine(raw_ref);
    let dst_index = raw_dst_index as u32 as usize;
    let src_index = raw_src_index as u32 as usize;
    let len = raw_len as u32 as usize;
    let storage = array_element_storage(current_store(ctx)?, type_idx)?;
    let elem_size = data_array_element_size(storage)?;
    let mut origin = resolve_array_ref(ctx, handle, Some(type_idx))?;
    let gc_ref = origin.gc_ref;
    let array_len = origin.with_store(|origin_store| {
        let gc_heap = origin_store.gc_heap().borrow();
        Ok(gc_heap
            .get_array(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?
            .elements
            .len())
    })?;
    let values = {
        let current = current_store(ctx)?;
        let module = current.module();
        let data = module
            .data
            .get(data_idx as usize)
            .ok_or_else(|| trap_error("out of bounds memory access"))?;
        let src_byte = src_index;
        if len == 0 {
            if src_byte > data.bytes.len() || dst_index > array_len {
                return Err(trap_error("out of bounds memory access"));
            }
            return Ok(());
        }
        if data.is_dropped() {
            return Err(trap_error("out of bounds memory access"));
        }
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| trap_error("out of bounds memory access"))?;
        if src_byte.saturating_add(byte_len) > data.bytes.len()
            || dst_index.saturating_add(len) > array_len
        {
            return Err(trap_error("out of bounds memory access"));
        }
        let mut values = crate::collections::Vec::new();
        values
            .try_reserve(len)
            .map_err(|_| trap_error("out of memory"))?;
        for offset in 0..len {
            let start = src_byte + offset * elem_size;
            values.push(value_from_data_bytes(
                storage,
                &data.bytes[start..start + elem_size],
            )?);
        }
        values
    };
    origin.with_store_mut(|origin_store| {
        let mut gc_heap = origin_store.gc_heap().borrow_mut();
        let dst_array = gc_heap
            .get_array_mut(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?;
        dst_array.elements[dst_index..dst_index + len].copy_from_slice(&values);
        Ok(())
    })
}

pub(super) fn do_array_new_data(
    ctx: &mut NativeContext,
    type_idx: u32,
    data_idx: u32,
    raw_src_index: u64,
    raw_len: u64,
) -> Result<u64, WasmError> {
    let store = current_store_mut(ctx)?;
    let storage = array_element_storage(store, type_idx)?;
    let elem_size = data_array_element_size(storage)?;
    let src_index = raw_src_index as u32 as usize;
    let len = raw_len as u32 as usize;
    let data = store
        .module()
        .data
        .get(data_idx as usize)
        .ok_or_else(|| trap_error("out of bounds memory access"))?;
    let src_byte = src_index;
    if len == 0 {
        if src_byte > data.bytes.len() {
            return Err(trap_error("out of bounds memory access"));
        }
    } else {
        if data.is_dropped() {
            return Err(trap_error("out of bounds memory access"));
        }
        let byte_len = len
            .checked_mul(elem_size)
            .ok_or_else(|| trap_error("out of bounds memory access"))?;
        if src_byte.saturating_add(byte_len) > data.bytes.len() {
            return Err(trap_error("out of bounds memory access"));
        }
    }
    let mut elements = crate::collections::Vec::new();
    elements
        .try_reserve(len)
        .map_err(|_| trap_error("out of memory"))?;
    for offset in 0..len {
        let start = src_byte + offset * elem_size;
        elements.push(value_from_data_bytes(
            storage,
            &data.bytes[start..start + elem_size],
        )?);
    }
    let gc_ref = store.gc_heap().borrow_mut().alloc_array(type_idx, elements);
    let handle = store.register_gc_ref(gc_ref);
    Ok(ref_to_machine(handle))
}

pub(super) fn do_array_init_elem(
    ctx: &mut NativeContext,
    type_idx: u32,
    elem_idx: u32,
    raw_ref: u64,
    raw_dst_index: u64,
    raw_src_index: u64,
    raw_len: u64,
) -> Result<(), WasmError> {
    let handle = ref_from_machine(raw_ref);
    let dst_index = raw_dst_index as u32 as usize;
    let src_index = raw_src_index as u32 as usize;
    let len = raw_len as u32 as usize;
    let element_ref_type = match array_element_field(current_store(ctx)?, type_idx)?.storage {
        StorageType::Val(ValueType::Ref(ref_type)) => ref_type,
        _ => {
            return Err(internal_error(
                "preserved helper expected a reference array element type",
            ));
        }
    };
    let mut origin = resolve_array_ref(ctx, handle, Some(type_idx))?;
    let gc_ref = origin.gc_ref;
    let array_len = origin.with_store(|origin_store| {
        let gc_heap = origin_store.gc_heap().borrow();
        Ok(gc_heap
            .get_array(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?
            .elements
            .len())
    })?;
    let values = {
        let current = current_store(ctx)?;
        let module = current.module();
        let elem = module
            .elements
            .get(elem_idx as usize)
            .ok_or_else(|| trap_error("out of bounds table access"))?;
        if len == 0 {
            if src_index > elem.refs.len() || dst_index > array_len {
                return Err(trap_error("out of bounds table access"));
            }
            return Ok(());
        }
        if elem.is_dropped() {
            return Err(trap_error("out of bounds table access"));
        }
        if src_index.saturating_add(len) > elem.refs.len()
            || dst_index.saturating_add(len) > array_len
        {
            return Err(trap_error("out of bounds table access"));
        }
        let mut values = crate::collections::Vec::new();
        values
            .try_reserve(len)
            .map_err(|_| trap_error("out of memory"))?;
        for handle in &elem.refs[src_index..src_index + len] {
            values.push(Value::Ref(*handle, element_ref_type));
        }
        values
    };
    origin.with_store_mut(|origin_store| {
        let mut gc_heap = origin_store.gc_heap().borrow_mut();
        let dst_array = gc_heap
            .get_array_mut(gc_ref)
            .map_err(|_| trap_error("invalid array reference"))?;
        dst_array.elements[dst_index..dst_index + len].copy_from_slice(&values);
        Ok(())
    })
}

pub(super) fn do_array_new_elem(
    ctx: &mut NativeContext,
    type_idx: u32,
    elem_idx: u32,
    raw_src_index: u64,
    raw_len: u64,
) -> Result<u64, WasmError> {
    let store = current_store_mut(ctx)?;
    let element_ref_type = match array_element_field(store, type_idx)?.storage {
        StorageType::Val(ValueType::Ref(ref_type)) => ref_type,
        _ => {
            return Err(internal_error(
                "preserved helper expected a reference array element type",
            ));
        }
    };
    let src_index = raw_src_index as u32 as usize;
    let len = raw_len as u32 as usize;
    let elem = store
        .module()
        .elements
        .get(elem_idx as usize)
        .ok_or_else(|| trap_error("out of bounds table access"))?;
    if len == 0 {
        if src_index > elem.refs.len() {
            return Err(trap_error("out of bounds table access"));
        }
    } else {
        if elem.is_dropped() {
            return Err(trap_error("out of bounds table access"));
        }
        if src_index.saturating_add(len) > elem.refs.len() {
            return Err(trap_error("out of bounds table access"));
        }
    }
    let mut elements = crate::collections::Vec::new();
    elements
        .try_reserve(len)
        .map_err(|_| trap_error("out of memory"))?;
    for handle in &elem.refs[src_index..src_index + len] {
        elements.push(Value::Ref(*handle, element_ref_type));
    }
    let gc_ref = store.gc_heap().borrow_mut().alloc_array(type_idx, elements);
    let handle = store.register_gc_ref(gc_ref);
    Ok(ref_to_machine(handle))
}

/// Core memory-grow logic owned by the preserved-helper system. Returns the
/// Wasm result value (old page count on success, or the appropriate sentinel).
pub(super) fn do_memory_grow(
    ctx: &mut NativeContext,
    mem_idx: u32,
    delta_raw: u64,
) -> Result<u64, WasmError> {
    // Read the budget before borrowing the memory out of the context.
    let runtime_cap = ctx
        .store()
        .map(|store| store.config().get_wasm_memory_max_pages() as usize)
        .unwrap_or(0);
    let mem = memory(ctx, mem_idx)?;
    let is_64 = mem.limits.is64;
    let error_value = memory_grow_error_value(is_64);
    let delta_pages = decode_memory_grow_delta(delta_raw, is_64);

    let old_pages = mem.current_pages();
    // Host imports may omit a maximum and therefore carry no module-default
    // cap. Their memory index width still imposes the same Wasm page ceiling.
    let address_cap = if is_64 {
        crate::constants::MAX_MEM_PAGES_64
    } else {
        crate::constants::MAX_MEM_PAGES
    };
    let effective_max = mem.limits.effective_max().min(runtime_cap).min(address_cap);
    let result = match old_pages.checked_add(delta_pages) {
        None => error_value,
        Some(new_pages) if new_pages > effective_max => error_value,
        Some(new_pages) => {
            #[cfg(sf_has_guard_pages)]
            {
                let mut backing = mem.backing_mut();
                if let Some(guard) = backing.guard.as_mut() {
                    match guard.grow(delta_pages) {
                        Ok(_) => old_pages as u64,
                        Err(_) => error_value,
                    }
                } else {
                    drop(backing);
                    grow_heap(mem, new_pages, old_pages, error_value)
                }
            }
            #[cfg(not(sf_has_guard_pages))]
            {
                grow_heap(mem, new_pages, old_pages, error_value)
            }
        }
    };

    if memory_grow_succeeded(result, error_value) {
        ctx.sync_memory_views();
    }
    Ok(result)
}

fn grow_heap(mem: &MemInst, new_pages: usize, old_pages: usize, error_value: u64) -> u64 {
    if let Some(new_len) = new_pages.checked_mul(WASM_PAGE_SIZE) {
        let mut backing = mem.backing_mut();
        let additional = new_len.saturating_sub(backing.data.len());
        if backing.data.try_reserve(additional).is_err() {
            error_value
        } else {
            backing.data.resize(new_len, 0);
            old_pages as u64
        }
    } else {
        error_value
    }
}

#[inline]
fn memory_grow_error_value(is_64: bool) -> u64 {
    if is_64 {
        u64::MAX
    } else {
        u32::MAX as u64
    }
}

#[inline]
fn decode_memory_grow_delta(delta_pages_raw: u64, is_64: bool) -> usize {
    if is_64 {
        delta_pages_raw as usize
    } else {
        (delta_pages_raw as u32) as usize
    }
}

#[inline]
fn memory_grow_succeeded(result: u64, error_value: u64) -> bool {
    result != error_value
}

/// Interpret a raw helper operand using the selected resource's index type.
/// Backends pass full machine words; memory32/table32 ignore unused high bits.
#[inline]
pub(super) fn normalize_index(raw: usize, is64: bool) -> usize {
    if is64 {
        raw
    } else {
        raw as u32 as usize
    }
}

pub(super) fn do_memory_copy(
    ctx: &mut NativeContext,
    dst_mem_idx: u32,
    src_mem_idx: u32,
    dest: usize,
    src: usize,
    len: usize,
) -> Result<(), WasmError> {
    let store = ctx
        .store_mut()
        .ok_or_else(|| internal_error("preserved helper context is missing store"))?;
    let di = dst_mem_idx as usize;
    let si = src_mem_idx as usize;
    if di >= store.module().memories.len() || si >= store.module().memories.len() {
        return Err(internal_error(
            "preserved helper referenced invalid memory index",
        ));
    }
    let dst64 = store.module().memories[di].limits.is64;
    let src64 = store.module().memories[si].limits.is64;
    let dest = normalize_index(dest, dst64);
    let src = normalize_index(src, src64);
    let len = normalize_index(len, dst64 && src64);
    if di == si {
        let mem = store.memory(di);
        let mem_len = mem.memory_len();
        if src.saturating_add(len) > mem_len || dest.saturating_add(len) > mem_len {
            return Err(trap_error("out of bounds memory access"));
        }
        let data = unsafe { core::slice::from_raw_parts_mut(mem.memory_ptr(), mem_len) };
        data.copy_within(src..src + len, dest);
    } else {
        let src_mem = store.memory(si);
        let dst_mem = store.memory(di);
        let sl = src_mem.memory_len();
        let dl = dst_mem.memory_len();
        if src.saturating_add(len) > sl || dest.saturating_add(len) > dl {
            return Err(trap_error("out of bounds memory access"));
        }
        let ss = unsafe { core::slice::from_raw_parts(src_mem.memory_ptr(), sl) };
        let ds = unsafe { core::slice::from_raw_parts_mut(dst_mem.memory_ptr(), dl) };
        ds[dest..dest + len].copy_from_slice(&ss[src..src + len]);
    }
    Ok(())
}

pub(super) fn do_memory_init(
    ctx: &mut NativeContext,
    mem_idx: u32,
    data_idx: u32,
    dest: usize,
    src: usize,
    len: usize,
) -> Result<(), WasmError> {
    let store = ctx
        .store_mut()
        .ok_or_else(|| internal_error("preserved helper context is missing store"))?;
    let module = store.module();
    let mi = mem_idx as usize;
    let di = data_idx as usize;
    if mi >= module.memories.len() {
        return Err(internal_error(
            "preserved helper referenced invalid memory index",
        ));
    }
    if di >= module.data.len() {
        return Err(trap_error("out of bounds memory access"));
    }
    let dest = normalize_index(dest, module.memories[mi].limits.is64);
    let src = src as u32 as usize;
    let len = len as u32 as usize;
    let data_bytes = &module.data[di].bytes;
    let data_dropped = module.data[di].is_dropped();
    let mem_len = module.memories[mi].memory_len();
    if len == 0 {
        if src > data_bytes.len() || dest > mem_len {
            return Err(trap_error("out of bounds memory access"));
        }
        return Ok(());
    }
    if data_dropped {
        return Err(trap_error("out of bounds memory access"));
    }
    if src.saturating_add(len) > data_bytes.len() {
        return Err(trap_error("out of bounds memory access"));
    }
    if dest.saturating_add(len) > mem_len {
        return Err(trap_error("out of bounds memory access"));
    }
    unsafe {
        core::ptr::copy_nonoverlapping(
            data_bytes[src..].as_ptr(),
            module.memories[mi].memory_ptr().add(dest),
            len,
        );
    }
    Ok(())
}

pub(super) fn do_table_grow(
    ctx: &mut NativeContext,
    table_idx: u32,
    init_val_raw: u64,
    delta_raw: u64,
) -> Result<u64, WasmError> {
    let fill = {
        let store = current_store(ctx)?;
        let reachable = store.module().table_is_reachable(table_idx as usize);
        retag_for_container(store, ref_from_machine(init_val_raw), reachable)
    };
    let table = table(ctx, table_idx)?;
    let is_64 = table.limits.is64;
    let error_value = if is_64 { u64::MAX } else { u32::MAX as u64 };
    let delta = if is_64 {
        delta_raw as usize
    } else {
        delta_raw as u32 as usize
    };
    let mut elements = table.elements_mut();
    let old_len = elements.len();
    // An unspecified host maximum does not permit a table32 to outgrow its
    // index space. Module-defined tables already carry this default cap.
    let address_cap = if is_64 {
        crate::constants::MAX_TABLE_SIZE_64
    } else {
        crate::constants::MAX_TABLE_SIZE
    };
    let effective_max = table.limits.effective_max().min(address_cap);
    let result = match old_len.checked_add(delta) {
        None => error_value,
        Some(new_len) if new_len > effective_max => error_value,
        Some(_) if elements.try_reserve(delta).is_err() => error_value,
        Some(new_len) => {
            elements.resize_with(new_len, || fill);
            old_len as u64
        }
    };
    drop(elements);
    if result != error_value {
        ctx.sync_table_views();
    }
    Ok(result)
}

pub(super) fn do_table_fill(
    ctx: &mut NativeContext,
    table_idx: u32,
    start: usize,
    val_raw: u64,
    len: usize,
) -> Result<(), WasmError> {
    let fill = {
        let store = current_store(ctx)?;
        let reachable = store.module().table_is_reachable(table_idx as usize);
        retag_for_container(store, ref_from_machine(val_raw), reachable)
    };
    let table = table(ctx, table_idx)?;
    let start = normalize_index(start, table.limits.is64);
    let len = normalize_index(len, table.limits.is64);
    let mut elements = table.elements_mut();
    if start.saturating_add(len) > elements.len() {
        return Err(trap_error("out of bounds table access"));
    }
    elements[start..start + len].fill(fill);
    Ok(())
}

pub(super) fn do_table_copy(
    ctx: &mut NativeContext,
    dst_tbl: u32,
    src_tbl: u32,
    dest: usize,
    src: usize,
    len: usize,
) -> Result<(), WasmError> {
    let di = dst_tbl as usize;
    let si = src_tbl as usize;
    if di == si {
        let store = current_store(ctx)?;
        if di >= store.module().tables.len() {
            return Err(internal_error(
                "preserved helper referenced invalid table index",
            ));
        }
        let table = store.table(di);
        let dest = normalize_index(dest, table.limits.is64);
        let src = normalize_index(src, table.limits.is64);
        let len = normalize_index(len, table.limits.is64);
        let mut elements = table.elements_mut();
        if src.saturating_add(len) > elements.len() || dest.saturating_add(len) > elements.len() {
            return Err(trap_error("out of bounds table access"));
        }
        elements.copy_within(src..src + len, dest);
    } else {
        let (copied, dest) = {
            let store = current_store(ctx)?;
            let module = store.module();
            if di >= module.tables.len() || si >= module.tables.len() {
                return Err(internal_error(
                    "preserved helper referenced invalid table index",
                ));
            }
            let dst64 = module.tables[di].limits.is64;
            let src64 = module.tables[si].limits.is64;
            let dest = normalize_index(dest, dst64);
            let src = normalize_index(src, src64);
            let len = normalize_index(len, dst64 && src64);
            let src_elements = module.tables[si].elements();
            let dst_elements = module.tables[di].elements();
            if src.saturating_add(len) > src_elements.len()
                || dest.saturating_add(len) > dst_elements.len()
            {
                return Err(trap_error("out of bounds table access"));
            }
            let source_reachable = module.table_is_reachable(si);
            let destination_reachable = module.table_is_reachable(di);
            let mut copied = collections::Vec::new();
            copied
                .try_reserve(len)
                .map_err(|_| trap_error("out of memory"))?;
            if source_reachable == destination_reachable {
                copied.extend_from_slice(&src_elements[src..src + len]);
            } else {
                copied.extend(
                    src_elements[src..src + len]
                        .iter()
                        .map(|handle| retag_for_container(store, *handle, destination_reachable)),
                );
            }
            (copied, dest)
        };
        let store = current_store(ctx)?;
        let mut dst_elements = store.module().tables[di].elements_mut();
        dst_elements[dest..dest + copied.len()].copy_from_slice(&copied);
    }
    Ok(())
}

pub(super) fn do_table_init(
    ctx: &mut NativeContext,
    table_idx: u32,
    elem_idx: u32,
    dest: usize,
    src: usize,
    len: usize,
) -> Result<(), WasmError> {
    let ti = table_idx as usize;
    let ei = elem_idx as usize;
    let (copied, dest) = {
        let store = current_store(ctx)?;
        let module = store.module();
        if ti >= module.tables.len() {
            return Err(internal_error(
                "preserved helper referenced invalid table index",
            ));
        }
        if ei >= module.elements.len() {
            return Err(trap_error("out of bounds table access"));
        }
        let dest = normalize_index(dest, module.tables[ti].limits.is64);
        let src = src as u32 as usize;
        let len = len as u32 as usize;
        let elem = &module.elements[ei];
        let table_len = module.tables[ti].size();
        if len == 0 {
            if src > elem.refs.len() || dest > table_len {
                return Err(trap_error("out of bounds table access"));
            }
            return Ok(());
        }
        if src.saturating_add(len) > elem.refs.len() || dest.saturating_add(len) > table_len {
            return Err(trap_error("out of bounds table access"));
        }
        if elem.is_dropped() {
            return Err(trap_error("out of bounds table access"));
        }
        let reachable = module.table_is_reachable(ti);
        let mut copied = collections::Vec::new();
        copied
            .try_reserve(len)
            .map_err(|_| trap_error("out of memory"))?;
        if reachable {
            copied.extend_from_slice(&elem.refs[src..src + len]);
        } else {
            copied.extend(
                elem.refs[src..src + len]
                    .iter()
                    .map(|handle| retag_for_container(store, *handle, false)),
            );
        }
        (copied, dest)
    };
    let store = current_store(ctx)?;
    let mut table_elements = store.module().tables[ti].elements_mut();
    table_elements[dest..dest + copied.len()].copy_from_slice(&copied);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        module::type_context::TypeContext,
        module::type_defs::{ArrayType, DefType, StructType},
        vm::{jit::entities::ModuleInst, link::LinkRegistry},
        Config,
    };
    use tracked_alloc::rc::Rc;

    /// An instance without code whose types are, in this order: an array of
    /// i32, a subtype of it, an array of i64, a struct of i32 and one of i64.
    fn instance_with_objects(registry: &LinkRegistry) -> JitInstance {
        let define = |composite, supertypes| {
            Rc::new(DefType {
                composite,
                supertypes,
                is_final: false,
                rec_group: None,
            })
        };
        let field = |ty| FieldType::new(StorageType::Val(ty), true);
        let array = |ty| CompositeType::Array(ArrayType::new(field(ty)));
        let one_field = |ty| CompositeType::Struct(StructType::new(collections::vec![field(ty)]));
        let none = || collections::vec![];
        let types = TypeContext::new(collections::vec![
            define(array(ValueType::I32), none()),
            define(array(ValueType::I32), collections::vec![0]),
            define(array(ValueType::I64), none()),
            define(one_field(ValueType::I32), none()),
            define(one_field(ValueType::I64), none()),
        ]);
        let module = ModuleInst::new(
            Config::new(),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            tracked_alloc::string::String::from("objects"),
            types,
        );
        let (_, instance_backref) = registry.reserve_instance();
        JitInstance::new_with_registries(
            module,
            instance_backref,
            registry.function_registry_shared(),
            registry.ref_registry_shared(),
        )
    }

    #[test]
    fn objects_are_used_only_as_their_own_type() {
        let registry = LinkRegistry::new();
        let mut instance = instance_with_objects(&registry);
        let mut ctx = NativeContext::new(&mut instance, core::ptr::null_mut(), 0);
        let ctx = &mut ctx;
        let base = do_array_new_default(ctx, 0, 2).unwrap();
        let sub = do_array_new_default(ctx, 1, 2).unwrap();
        let other = do_array_new_default(ctx, 2, 2).unwrap();
        let narrow = do_struct_new_default(ctx, 3).unwrap();
        let wide = do_struct_new_default(ctx, 4).unwrap();

        for (type_idx, object, allowed) in [
            (0, base, true),
            (0, sub, true),
            (1, sub, true),
            (2, other, true),
            (1, base, false),
            (0, other, false),
            (2, base, false),
            (0, narrow, false),
        ] {
            let case = (type_idx, object);
            assert_eq!(
                do_array_get(ctx, type_idx, object, 0, None).is_ok(),
                allowed,
                "{case:?}"
            );
            assert_eq!(
                do_array_set(ctx, type_idx, object, 0, 1).is_ok(),
                allowed,
                "{case:?}"
            );
            assert_eq!(
                do_array_fill(ctx, type_idx, object, 0, 1, 1).is_ok(),
                allowed,
                "{case:?}"
            );
            assert_eq!(
                do_array_copy(ctx, type_idx, 0, object, 0, base, 0, 1).is_ok(),
                allowed,
                "{case:?}"
            );
            assert_eq!(
                do_array_copy(ctx, 0, type_idx, base, 0, object, 0, 1).is_ok(),
                allowed,
                "{case:?}"
            );
        }
        for (type_idx, object, allowed) in [
            (3, narrow, true),
            (4, wide, true),
            (3, wide, false),
            (4, narrow, false),
            (3, base, false),
        ] {
            let case = (type_idx, object);
            assert_eq!(
                do_struct_get(ctx, type_idx, 0, object, None).is_ok(),
                allowed,
                "{case:?}"
            );
            assert_eq!(
                do_struct_set(ctx, type_idx, 0, object, 1).is_ok(),
                allowed,
                "{case:?}"
            );
        }
        for array in [base, sub, other] {
            assert_eq!(do_array_len(ctx, array).unwrap(), 2);
        }
    }

    #[test]
    fn memory_grow_uses_unsigned_delta_for_32_bit_memories() {
        assert_eq!(
            decode_memory_grow_delta(u32::MAX as u64, false),
            u32::MAX as usize
        );
        assert_eq!(
            decode_memory_grow_delta(0x8000_0000u64, false),
            0x8000_0000usize
        );
    }

    #[test]
    fn memory_grow_success_check_uses_selected_error_sentinel() {
        assert!(memory_grow_succeeded(u32::MAX as u64, u64::MAX));
        assert!(!memory_grow_succeeded(u64::MAX, u64::MAX));
        assert!(!memory_grow_succeeded(u32::MAX as u64, u32::MAX as u64));
    }
}
