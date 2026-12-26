use crate::vm::jit::entities::FunctionInst;
use crate::{
    error::WasmError,
    module::type_defs::FunctionType,
    vm::{
        entities::{is_slot_type, slot_to_value, value_to_slot, Caller, HostCallback, MemInst},
        jit::arch::common::eval::{eval as eval_native, EvalIo, ReadyCall},
        jit::build,
        jit::runtime::{code::NativeCode, StoreAccess},
        jit::value_encoding::absolutize,
        link::{value_matches_type, FuncEntry, InstanceBackref, RefTypeOwner},
        value::Value,
    },
};
use tracked_alloc::rc::Rc;

enum EvalTarget {
    Host {
        func_type: Rc<FunctionType>,
        callback: HostCallback,
        memory: Option<MemInst>,
    },
    Linked {
        entry: FuncEntry,
        instance_backref: InstanceBackref,
    },
    Local {
        func_type: Rc<FunctionType>,
        code: NativeCode,
    },
}

fn ensure_memory_is_free(access: &StoreAccess<'_>) -> Result<(), WasmError> {
    let memory_is_borrowed = access.with_store(|store| {
        store
            .module()
            .memories
            .iter()
            .any(MemInst::host_callback_borrowed)
    })?;
    if memory_is_borrowed {
        return Err(WasmError::trap(
            "linear memory is borrowed by a host callback",
        ));
    }
    Ok(())
}

/// Run a numeric-only function over plain slots. A local function with
/// current native code runs without building values; anything else goes
/// through [`eval`] and converts at the edge.
#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
pub(super) fn eval_slots(
    access: &mut StoreAccess<'_>,
    local_index: u32,
    args: &[u64],
    results: &mut [u64],
) -> Result<(), WasmError> {
    ensure_memory_is_free(access)?;

    /// What a slot call finds out about its function.
    enum SlotTarget<'a> {
        Ready(ReadyCall<'a>),
        Other(Rc<FunctionType>, Option<NativeCode>),
    }

    let target = access.with_store(|store| {
        let func = store
            .module()
            .functions
            .get(local_index as usize)
            .ok_or_else(|| WasmError::invalid("function index out of range"))?;
        let func_type = func.func_type();
        if args.len() != func_type.params().len() || results.len() != func_type.results().len() {
            return Err(WasmError::invalid("argument/result arity mismatch"));
        }
        if !func_type
            .params()
            .iter()
            .chain(func_type.results())
            .all(|ty| is_slot_type(*ty))
        {
            return Err(WasmError::invalid(
                "slot calls require a numeric-only signature",
            ));
        }
        let code = match func {
            FunctionInst::Local { spec, .. } => spec
                .get_native_code()
                .filter(|code| code.compiled().targets_active_backend()),
            FunctionInst::Host { .. } | FunctionInst::Linked { .. } => None,
        };
        let ready = code.and_then(|code| ReadyCall::prepare(store, func_type, code, args, results));
        Ok::<_, WasmError>(match ready {
            Some(ready) => SlotTarget::Ready(ready),
            None => SlotTarget::Other(func.func_type_rc(), code.cloned()),
        })
    })??;
    let (func_type, code) = match target {
        SlotTarget::Ready(ready) => return ready.run(),
        SlotTarget::Other(func_type, code) => (func_type, code),
    };

    if let Some(code) = code {
        return eval_native(
            access,
            local_index,
            &func_type,
            &code,
            EvalIo::Slots { args, results },
        );
    }

    let mut values = crate::value::ValueBuffer::new(args.len(), Value::default());
    for ((value, slot), ty) in values.iter_mut().zip(args).zip(func_type.params()) {
        *value = slot_to_value(*slot, *ty).unwrap_or_default();
    }
    let mut returned = crate::value::ValueBuffer::new(results.len(), Value::default());
    eval(access, local_index, &values, &mut returned)?;
    for (slot, value) in results.iter_mut().zip(returned.iter().copied()) {
        *slot = value_to_slot(value)
            .ok_or_else(|| WasmError::internal("numeric function returned a non-numeric value"))?;
    }
    Ok(())
}

#[cfg_attr(sf_has_optimize_attribute, optimize(speed))]
pub(super) fn eval(
    access: &mut StoreAccess<'_>,
    local_index: u32,
    args: &[Value],
    results: &mut [Value],
) -> Result<(), WasmError> {
    ensure_memory_is_free(access)?;

    let needs_compile = access.with_store(|store| {
        let func = store
            .module()
            .functions
            .get(local_index as usize)
            .ok_or_else(|| WasmError::internal("function index out of range"))?;
        let params = func.func_type().params();
        if args.len() != params.len() {
            return Err(WasmError::invalid("invalid argument count"));
        }
        if results.len() != func.func_type().results().len() {
            return Err(WasmError::invalid("argument/result arity mismatch"));
        }
        if !args
            .iter()
            .zip(params)
            .all(|(value, ty)| value_matches_type(value, *ty, RefTypeOwner::Jit(store)))
        {
            return Err(WasmError::invalid("argument type mismatch"));
        }
        Ok::<_, WasmError>(match func {
            FunctionInst::Local { spec, .. } => spec
                .get_native_code()
                .map(|code| !code.compiled().targets_active_backend())
                .unwrap_or(true),
            FunctionInst::Host { .. } | FunctionInst::Linked { .. } => false,
        })
    })??;
    if needs_compile {
        access.with_store(build::ensure_module_compiled)??;
    }

    let target = access.with_store(|store| -> Result<EvalTarget, WasmError> {
        let func = store
            .module()
            .functions
            .get(local_index as usize)
            .ok_or_else(|| WasmError::internal("function index out of range"))?;
        match func {
            FunctionInst::Host {
                func_type,
                callback,
                ..
            } => {
                let memory = store.module().memories.first().cloned();
                Ok(EvalTarget::Host {
                    func_type: Rc::clone(func_type),
                    callback: callback.clone(),
                    memory,
                })
            }
            FunctionInst::Linked { handle, .. } => {
                let absolute = absolutize(store, *handle);
                let entry = store
                    .function_entry_for_handle(absolute)
                    .ok_or_else(|| WasmError::internal("linked function handle not found"))?;
                Ok(EvalTarget::Linked {
                    entry,
                    instance_backref: store.instance_backref().clone(),
                })
            }
            FunctionInst::Local { spec, .. } => {
                let code = spec.get_native_code().cloned().ok_or_else(|| {
                    WasmError::internal("native runtime is missing compiled machine code")
                })?;
                Ok(EvalTarget::Local {
                    func_type: spec.func_type_rc(),
                    code,
                })
            }
        }
    })??;

    match target {
        EvalTarget::Host {
            func_type,
            callback,
            memory,
        } => {
            results.fill(Value::default());
            let mut caller = Caller::from_shared_memory(memory, access);
            callback.call(&mut caller, args, results)?;
            caller.validate_results(results, func_type.results())
        }
        EvalTarget::Linked {
            entry,
            instance_backref,
        } => {
            if entry.owner == access.id() {
                return eval(access, entry.local_index, args, results);
            }
            let owner = instance_backref
                .checkout(entry.owner)
                .ok_or_else(|| WasmError::internal("linked function owner no longer available"))?;
            let mut owner_access = StoreAccess::checked_out(owner);
            eval(&mut owner_access, entry.local_index, args, results)
        }
        EvalTarget::Local { func_type, code } => eval_native(
            access,
            local_index,
            &func_type,
            &code,
            EvalIo::Values { args, results },
        ),
    }
}
