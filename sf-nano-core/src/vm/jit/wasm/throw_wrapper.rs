//! Callees that do nothing but throw.
//!
//! Compilers outline `throw` into small helpers. Decoding a call to one as the
//! throw itself lets it match an enclosing `try_table` statically. An import
//! may resolve to another instance's function, so the analysis needs the live
//! instance; it runs once per function, before any body is decoded.

use crate::collections;

use tracked_alloc::collections::BTreeMap;

use crate::{
    module::entities::FunctionSpec,
    opcodes::Opcode,
    utils::payload::Payload,
    value_type::ValueType,
    vm::{
        jit::{entities::FunctionInst, instance::JitInstance},
        tag::TagIdentity,
    },
};

#[derive(Clone, Debug)]
pub(super) enum ThrowWrapper {
    Throw(ThrowPayload),
    Conditional(ConditionalThrow),
}

#[derive(Clone, Debug)]
pub(super) enum ThrowPayloadOp {
    I32Const(u32),
    I64Const(u64),
    F32Const(u32),
    F64Const(u64),
    RefFunc(u32),
}

/// A throw of all the parameters in order, followed by `payload_ops`. That is
/// what a caller has on its stack after pushing the constants.
#[derive(Clone, Debug)]
pub(super) struct ThrowPayload {
    pub(super) tag_idx: Option<u32>,
    pub(super) tag_identity: TagIdentity,
    pub(super) payload_ops: collections::Vec<ThrowPayloadOp>,
}

#[derive(Clone, Debug)]
pub(super) struct ConditionalThrow {
    pub(super) tag_idx: u32,
    pub(super) compare_const: u32,
    pub(super) result_const: u32,
}

/// Every throwing helper among the instance's functions, by function index.
pub(super) fn find_all(store: &JitInstance) -> BTreeMap<u32, ThrowWrapper> {
    (0..store.module().functions.len() as u32)
        .filter_map(|func_idx| {
            let wrapper = with_local_spec(store, func_idx, |spec, owner_store| {
                analyze_throw(store, spec, owner_store)
                    .map(ThrowWrapper::Throw)
                    .or_else(|| {
                        analyze_conditional_throw(store, spec, owner_store)
                            .map(ThrowWrapper::Conditional)
                    })
            })?;
            Some((func_idx, wrapper))
        })
        .collect()
}

fn throw_tag(
    store: &JitInstance,
    owner_store: &JitInstance,
    tag_idx: u32,
) -> Option<(Option<u32>, TagIdentity, usize)> {
    let tag_inst = owner_store.module().tags.get(tag_idx as usize).copied()?;
    let tag_arity = owner_store
        .module()
        .types
        .get_function_type(tag_inst.type_index)?
        .params()
        .len();
    let caller_tag_idx = store
        .module()
        .tags
        .iter()
        .position(|tag| tag.handle == tag_inst.handle)
        .map(|idx| idx as u32);
    Some((caller_tag_idx, tag_inst.handle, tag_arity))
}

fn with_local_spec<R>(
    store: &JitInstance,
    func_idx: u32,
    analyze: impl for<'owner> FnOnce(&'owner FunctionSpec, &'owner JitInstance) -> Option<R>,
) -> Option<R> {
    match store.function(func_idx as usize) {
        FunctionInst::Local { spec, .. } => analyze(spec, store),
        FunctionInst::Linked { handle, .. } => {
            let entry = store.function_entry_for_handle(*handle)?;
            if entry.owner == store.instance_backref().self_id() {
                let FunctionInst::Local { spec, .. } = store.function(entry.local_index as usize)
                else {
                    return None;
                };
                return analyze(spec, store);
            }

            let owner = store.instance_backref().checkout(entry.owner)?;
            let owner_store = owner.jit()?;
            let FunctionInst::Local { spec, .. } = owner_store.function(entry.local_index as usize)
            else {
                return None;
            };
            analyze(spec, owner_store)
        }
        FunctionInst::Host { .. } => None,
    }
}

fn analyze_throw(
    store: &JitInstance,
    spec: &FunctionSpec,
    owner_store: &JitInstance,
) -> Option<ThrowPayload> {
    let params = spec.func_type().params().len() as u32;
    let bytes: &[u8] = spec.code();
    let mut code: Payload = bytes.into();
    let mut next_param = 0u32;
    let mut payload_ops = collections::Vec::new();
    let mut tag_idx = None;

    while !code.is_empty() {
        let op: Opcode = code.read_u8().ok()?.try_into().ok()?;
        match op {
            Opcode::LOCAL_GET => {
                let idx = code.read_leb128_u32().ok()?;
                if idx != next_param || idx >= params || !payload_ops.is_empty() {
                    return None;
                }
                next_param = next_param.saturating_add(1);
            }
            Opcode::I32_CONST => {
                payload_ops.push(ThrowPayloadOp::I32Const(code.read_leb128_i32().ok()? as u32));
            }
            Opcode::I64_CONST => {
                payload_ops.push(ThrowPayloadOp::I64Const(code.read_leb128_i64().ok()? as u64));
            }
            Opcode::F32_CONST => {
                payload_ops.push(ThrowPayloadOp::F32Const(code.read_f32().ok()?.to_bits()));
            }
            Opcode::F64_CONST => {
                payload_ops.push(ThrowPayloadOp::F64Const(code.read_f64().ok()?.to_bits()));
            }
            // The index counts the functions of the module it is in.
            Opcode::REF_FUNC if core::ptr::eq(store, owner_store) => {
                payload_ops.push(ThrowPayloadOp::RefFunc(code.read_leb128_u32().ok()?));
            }
            Opcode::THROW => {
                tag_idx = Some(code.read_leb128_u32().ok()?);
                break;
            }
            _ => return None,
        }
    }

    let tag_idx = tag_idx?;
    while !code.is_empty() {
        let op: Opcode = code.read_u8().ok()?.try_into().ok()?;
        if op != Opcode::END {
            return None;
        }
    }

    let (caller_tag_idx, tag_identity, tag_arity) = throw_tag(store, owner_store, tag_idx)?;
    let payload_arity = next_param as usize + payload_ops.len();
    if next_param != params || payload_arity != tag_arity {
        return None;
    }

    Some(ThrowPayload {
        tag_idx: caller_tag_idx,
        tag_identity,
        payload_ops,
    })
}

fn analyze_conditional_throw(
    store: &JitInstance,
    spec: &FunctionSpec,
    owner_store: &JitInstance,
) -> Option<ConditionalThrow> {
    if spec.func_type().params() != [ValueType::I32]
        || spec.func_type().results() != [ValueType::I32]
    {
        return None;
    }

    let bytes: &[u8] = spec.code();
    let mut code: Payload = bytes.into();

    if Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::LOCAL_GET
        || code.read_leb128_u32().ok()? != 0
        || Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::I32_CONST
    {
        return None;
    }
    let compare_const = code.read_leb128_i32().ok()? as u32;
    if Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::I32_NE
        || Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::IF
        || code.read_u8().ok()? != 0x40
        || Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::THROW
    {
        return None;
    }
    let raw_tag_idx = code.read_leb128_u32().ok()?;
    if Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::END
        || Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::I32_CONST
    {
        return None;
    }
    let result_const = code.read_leb128_i32().ok()? as u32;
    while !code.is_empty() {
        if Opcode::try_from(code.read_u8().ok()?).ok()? != Opcode::END {
            return None;
        }
    }

    let (caller_tag_idx, _tag_handle, tag_arity) = throw_tag(store, owner_store, raw_tag_idx)?;
    if tag_arity != 0 {
        return None;
    }
    Some(ConditionalThrow {
        tag_idx: caller_tag_idx?,
        compare_const,
        result_const,
    })
}
