//! The JIT's instantiated module: the `JitInstance`, the entity model, and the
//! frame layout the emitted native code reads directly.
//!
//! Embedders reach this through [`crate::Instance`], which picks an engine;
//! what is here is the JIT half of that choice, plus the import
//! declarations ([`Import`]) that both engines are driven from.

use crate::collections;
use crate::vm::jit::entities::FunctionInst;
use core::ops::Range;

use tracked_alloc::boxed::Box;
#[cfg(any(sf_ir_dump, sf_jitdump))]
use tracked_alloc::string::ToString;

use crate::error::WasmError;
use crate::module::entities::{
    ConstExpr, Data, Element, ElementInit, FunctionDef, GlobalDef, MemoryDef, TableDef, TagDef,
};
use crate::module::type_context::{
    check_function_types_equivalent, concrete_type_matches_cross_context, TypeContext,
};
use crate::module::type_defs::FunctionType;
use crate::module::Module;
use crate::op_decoder::{Decoder, OpStream, OpcodeHandler};
use crate::opcodes::{Opcode, OpcodeFC, WasmOpcode};
use crate::utils::limits::Limitable;
use crate::utils::payload::Payload;
use crate::value_type::{HeapType, ValueType};
use crate::vm::engine::Engine;
use crate::vm::entities::{GlobalInst, MemInst, TableInst};
use crate::vm::imports::*;
use crate::vm::instance::InstanceInstantiationError;
use crate::vm::jit::entities::TableDispatchMode;
use crate::vm::jit::entities::{
    DataInst, ElementInst, MemInstJit, ModuleInst, TableInstJit, TagInst,
};
use crate::vm::jit::expr_eval::eval_const_expr;
use crate::vm::jit::instance::JitInstance;
use crate::vm::jit::runtime;
use crate::vm::jit::value_encoding::{
    absolutize, global_value, retag_for_container, set_global_value,
};
use crate::vm::link::{InstanceId, InstanceLease, InstanceToken, LinkRegistry};
use crate::vm::tag::TagIdentity;
use crate::vm::value::{RefValue, Value};

// Raw-value type inspection and scalar encoding are used only when the JIT
// instantiates globals; keep them with that owner.
impl Value {
    fn value_type(&self) -> ValueType {
        match self {
            Value::I32(_) => ValueType::I32,
            Value::I64(_) => ValueType::I64,
            Value::F32(_) => ValueType::F32,
            Value::F64(_) => ValueType::F64,
            #[cfg(sf_has_simd)]
            Value::V128(_) => ValueType::V128,
            Value::Ref(_, ref_type) => ValueType::Ref(*ref_type),
            Value::Unknown => ValueType::Unknown,
        }
    }

    #[inline]
    fn to_raw(&self) -> u64 {
        match *self {
            Value::I32(v) => v as u32 as u64,
            Value::I64(v) => v as u64,
            Value::F32(v) => f32::to_bits(v) as u64,
            Value::F64(v) => f64::to_bits(v),
            #[cfg(sf_has_simd)]
            Value::V128(_) => panic!("v128 cannot be encoded as a scalar raw value"),
            Value::Ref(r, _) => r.encoded() as u64,
            Value::Unknown => 0,
        }
    }

    #[inline]
    fn from_raw(raw: u64, ty: ValueType) -> Self {
        match ty {
            ValueType::I32 => Value::I32(raw as i32),
            ValueType::I64 => Value::I64(raw as i64),
            ValueType::F32 => Value::F32(f32::from_bits(raw as u32)),
            ValueType::F64 => Value::F64(f64::from_bits(raw)),
            ValueType::Ref(ref_type) => Value::Ref(RefValue::new(raw as usize), ref_type),
            #[cfg(sf_has_simd)]
            ValueType::V128 => panic!("v128 cannot be decoded from a scalar raw value"),
            _ => Value::Unknown,
        }
    }
}

impl GlobalInst {
    fn from_value(value: &Value, mutable: bool, value_type: ValueType) -> Self {
        #[cfg(sf_has_simd)]
        if let Value::V128(value) = value {
            let mut global = GlobalInst::new_raw(0, mutable, value_type);
            global.set_vector(*value);
            return global;
        }
        GlobalInst::new_raw(value.to_raw(), mutable, value_type)
    }
}

pub(crate) struct JitInstanceLease {
    lease: InstanceLease,
}

#[derive(Clone, Copy)]
pub(crate) enum ExportKind {
    Func,
    Table,
    Memory,
    Global,
    Tag,
}

fn global_value_types_equivalent_cross_context(
    actual_type: &ValueType,
    expected_type: &ValueType,
    actual_ctx: Option<&TypeContext>,
    expected_ctx: &TypeContext,
) -> bool {
    match (actual_type, expected_type) {
        (ValueType::I32, ValueType::I32)
        | (ValueType::I64, ValueType::I64)
        | (ValueType::F32, ValueType::F32)
        | (ValueType::F64, ValueType::F64)
        | (ValueType::V128, ValueType::V128)
        | (ValueType::Unknown, ValueType::Unknown) => true,
        (ValueType::Ref(actual_ref), ValueType::Ref(expected_ref))
            if actual_ref.nullable == expected_ref.nullable =>
        {
            match (&actual_ref.heap_type, &expected_ref.heap_type) {
                (HeapType::Abstract(actual), HeapType::Abstract(expected)) => actual == expected,
                (HeapType::Concrete(actual_idx), HeapType::Concrete(expected_idx)) => actual_ctx
                    .is_some_and(|actual_ctx| {
                        concrete_type_matches_cross_context(
                            actual_ctx,
                            *actual_idx,
                            expected_ctx,
                            *expected_idx,
                        ) && concrete_type_matches_cross_context(
                            expected_ctx,
                            *expected_idx,
                            actual_ctx,
                            *actual_idx,
                        )
                    }),
                _ => false,
            }
        }
        _ => false,
    }
}

fn global_value_type_can_initialize_cross_context(
    actual_type: &ValueType,
    expected_type: &ValueType,
    actual_ctx: Option<&TypeContext>,
    expected_ctx: &TypeContext,
) -> bool {
    match (actual_type, expected_type) {
        (ValueType::I32, ValueType::I32)
        | (ValueType::I64, ValueType::I64)
        | (ValueType::F32, ValueType::F32)
        | (ValueType::F64, ValueType::F64)
        | (ValueType::V128, ValueType::V128)
        | (ValueType::Unknown, ValueType::Unknown) => true,
        (ValueType::Ref(actual_ref), ValueType::Ref(expected_ref))
            if !actual_ref.nullable || expected_ref.nullable =>
        {
            match (&actual_ref.heap_type, &expected_ref.heap_type) {
                (HeapType::Abstract(actual), HeapType::Abstract(expected)) => {
                    actual.is_subtype_of(expected)
                }
                (HeapType::Concrete(actual_idx), HeapType::Concrete(expected_idx)) => actual_ctx
                    .is_some_and(|actual_ctx| {
                        concrete_type_matches_cross_context(
                            actual_ctx,
                            *actual_idx,
                            expected_ctx,
                            *expected_idx,
                        )
                    }),
                (HeapType::Concrete(actual_idx), HeapType::Abstract(expected)) => actual_ctx
                    .is_some_and(|actual_ctx| {
                        HeapType::Concrete(*actual_idx)
                            .is_subtype_of(&HeapType::Abstract(*expected), actual_ctx)
                    }),
                (HeapType::Abstract(actual), HeapType::Concrete(expected_idx)) => {
                    HeapType::Abstract(*actual)
                        .is_subtype_of(&HeapType::Concrete(*expected_idx), expected_ctx)
                }
            }
        }
        _ => false,
    }
}

struct TableMutationScan {
    has_mutation: bool,
}

impl OpcodeHandler for TableMutationScan {
    fn on_decode_begin(&mut self) -> Result<(), WasmError> {
        self.has_mutation = false;
        Ok(())
    }

    fn on_stream<'x, 'y, 'z>(
        &mut self,
        stream: &mut OpStream<'x, 'y, 'z>,
    ) -> Result<(), WasmError> {
        while let Some(op) = stream.next()? {
            match op.wasm_op {
                WasmOpcode::OP(Opcode::TABLE_SET)
                | WasmOpcode::FC(OpcodeFC::TABLE_INIT)
                | WasmOpcode::FC(OpcodeFC::TABLE_COPY)
                | WasmOpcode::FC(OpcodeFC::TABLE_GROW)
                | WasmOpcode::FC(OpcodeFC::TABLE_FILL) => {
                    self.has_mutation = true;
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn on_decode_end(&mut self) -> Result<(), WasmError> {
        Ok(())
    }
}

use crate::module::entities::FunctionSpec;

/// Whether some byte of a body could start a table write.
///
/// Decoding every body to find none is slow, and almost no byte pattern in
/// other code passes for one: its operands must name a table, and for
/// `table.init` an element segment, that the module has. Reading them exactly
/// as the decoder does covers overlong encodings, so no write is ever missed.
fn may_mutate_table(module: &Module, code: &[u8]) -> bool {
    const TABLE_SET: u8 = Opcode::TABLE_SET as u8;
    const PREFIX_FC: u8 = Opcode::PREFIX_FC as u8;
    let (tables, elements) = (module.tables().len(), module.elements().len());
    let write_at = |start: usize| -> Option<()> {
        let mut payload = Payload::from(&code[start + 1..]);
        let prefixed = if code[start] == PREFIX_FC {
            Some(OpcodeFC::from_repr(payload.read_leb128_u32().ok()?)?)
        } else {
            None
        };
        let mut index_below = |count: usize| {
            let index = payload.read_leb128_u32().ok()?;
            ((index as usize) < count).then_some(())
        };
        match prefixed {
            None | Some(OpcodeFC::TABLE_GROW | OpcodeFC::TABLE_FILL) => {}
            Some(OpcodeFC::TABLE_INIT) => index_below(elements)?,
            Some(OpcodeFC::TABLE_COPY) => index_below(tables)?,
            Some(_) => return None,
        }
        index_below(tables)
    };
    code.iter()
        .enumerate()
        .filter(|(_, byte)| matches!(**byte, TABLE_SET | PREFIX_FC))
        .any(|(start, _)| write_at(start).is_some())
}

fn function_has_table_mutation(spec: &FunctionSpec) -> Result<bool, WasmError> {
    let mut scan = TableMutationScan {
        has_mutation: false,
    };
    {
        let mut decoder = Decoder::new(spec.code());
        decoder.add_handler(&mut scan);
        decoder.decode_function()?;
    }
    Ok(scan.has_mutation)
}

fn element_init_is_local_only(module: &Module, init: &ElementInit) -> bool {
    match init {
        ElementInit::FunctionIndexes(indices) => indices.iter().all(|idx| {
            module
                .functions()
                .get(*idx)
                .map(|func| !func.is_import())
                .unwrap_or(false)
        }),
        ElementInit::InitExprs { .. } => false,
    }
}

fn table_active_elements_are_local_only(module: &Module, table_idx: usize) -> bool {
    module.elements().iter().all(|element| match element {
        Element::Active {
            table_index, init, ..
        } if *table_index == table_idx => element_init_is_local_only(module, init),
        _ => true,
    })
}

fn module_declares_type_subtyping(module: &Module) -> bool {
    module
        .types()
        .as_slice()
        .iter()
        .any(|ty| !ty.supertypes.is_empty())
}

fn compute_static_table_dispatch_modes(
    module: &Module,
) -> Result<collections::Vec<TableDispatchMode>, WasmError> {
    let mut has_table_mutation = false;
    // Without a table there is no mode to choose and nothing to write.
    if !module.tables().is_empty() {
        for spec in module.functions().iter().filter_map(|func| func.spec()) {
            if may_mutate_table(module, spec.code()) && function_has_table_mutation(spec)? {
                has_table_mutation = true;
                break;
            }
        }
    }
    let mut modes = collections::Vec::with_capacity(module.tables().len());
    for (table_idx, table) in module.tables().iter().enumerate() {
        let fixed_size = table.limits().max() == Some(table.limits().min());
        let private_local = !table.is_import() && table.export_names().is_empty();
        let default_null = table.spec().init_expr().is_none();
        let local_only = table_active_elements_are_local_only(module, table_idx);
        let exact_type_checks = !module_declares_type_subtyping(module);
        let fixed_len = u32::try_from(table.limits().min()).ok();
        // Writers this module cannot see (host, interpreter, importers) all
        // bump the table revision; its own code has no table writes at all.
        let cacheable =
            !has_table_mutation && exact_type_checks && table.value_type() == ValueType::funcref();
        let fallback = if cacheable {
            TableDispatchMode::Cached
        } else {
            TableDispatchMode::Generic
        };
        let mode = if !has_table_mutation
            && fixed_size
            && private_local
            && default_null
            && local_only
            && exact_type_checks
        {
            fixed_len
                .map(|len| TableDispatchMode::FixedLocalOnly { len })
                .unwrap_or(fallback)
        } else {
            fallback
        };
        modes.push(mode);
    }
    Ok(modes)
}

impl JitInstanceLease {
    pub(crate) fn from_module_with_registry(
        engine: &Engine,
        module: Module,
        imports: &[Import],
        code_cache_input: Option<alloc::vec::Vec<u8>>,
        registry: &LinkRegistry,
    ) -> Result<Self, InstanceInstantiationError> {
        let config = *engine.config();
        let mut exports = collections::Vec::new();
        for (i, f) in module.functions().iter().enumerate() {
            for name in f.export_names() {
                exports.push((name.clone(), ExportKind::Func, i));
            }
        }
        for (i, t) in module.tables().iter().enumerate() {
            for name in t.export_names() {
                exports.push((name.clone(), ExportKind::Table, i));
            }
        }
        for (i, m) in module.memories().iter().enumerate() {
            for name in m.export_names() {
                exports.push((name.clone(), ExportKind::Memory, i));
            }
        }
        for (i, g) in module.globals().iter().enumerate() {
            for name in g.export_names() {
                exports.push((name.clone(), ExportKind::Global, i));
            }
        }
        for (i, t) in module.tags().iter().enumerate() {
            for name in t.export_names() {
                exports.push((name.clone(), ExportKind::Tag, i));
            }
        }

        let start_func_index = module.start_function_index();
        let table_reachable = module
            .tables()
            .iter()
            .map(|table| table.is_import() || !table.export_names().is_empty())
            .collect();
        let global_reachable = module
            .globals()
            .iter()
            .map(|global| global.is_import() || !global.export_names().is_empty())
            .collect();
        let escapable_functions = module
            .escapable_functions()
            .map_err(InstanceInstantiationError::Complete)?;
        let table_dispatch_modes = compute_static_table_dispatch_modes(&module)
            .map_err(InstanceInstantiationError::Complete)?;
        let Module {
            types,
            functions: mod_functions,
            tables: mod_tables,
            memories: mod_memories,
            globals: mod_globals,
            tags: mod_tags,
            elements: mod_elements,
            data: mod_data,
            ..
        } = module;

        let mut functions: collections::Vec<FunctionInst> =
            collections::Vec::with_capacity(mod_functions.len());
        for func in mod_functions {
            let type_index = func.type_index();
            match func.def {
                FunctionDef::Local(spec) => {
                    functions.push(FunctionInst::Local { spec, type_index });
                }
                FunctionDef::Import {
                    module: mod_name,
                    name,
                    func_type,
                    ..
                } => {
                    let import = imports
                        .iter()
                        .find(|i| i.module == mod_name && i.name == name);
                    match import {
                        Some(Import {
                            value: ImportValue::Func(imported_func),
                            ..
                        }) => {
                            let (actual_type, actual_type_idx, import_type_ctx) =
                                match imported_func {
                                    ImportedFunction::Host {
                                        func_type,
                                        type_index,
                                        type_ctx,
                                        ..
                                    } => (func_type.as_ref(), *type_index, type_ctx.as_ref()),
                                    ImportedFunction::Linked {
                                        func_type,
                                        type_index,
                                        type_ctx,
                                        ..
                                    } => (Some(func_type), *type_index, type_ctx.as_ref()),
                                };
                            if let Some(actual_type) = actual_type {
                                let compatible = if actual_type_idx != u32::MAX {
                                    import_type_ctx.is_some_and(|type_ctx| {
                                        concrete_type_matches_cross_context(
                                            type_ctx,
                                            actual_type_idx,
                                            &types,
                                            type_index,
                                        )
                                    })
                                } else if actual_type == &*func_type {
                                    true
                                } else if let Some(type_ctx) = import_type_ctx {
                                    check_function_types_equivalent(
                                        actual_type,
                                        &func_type,
                                        type_ctx,
                                    )
                                } else {
                                    actual_type.params() == func_type.params()
                                        && actual_type.results() == func_type.results()
                                };
                                if !compatible {
                                    return Err(WasmError::unlinkable(
                                        "incompatible import type: .",
                                    )
                                    .into());
                                }
                            }
                            match imported_func {
                                ImportedFunction::Host { callback, .. } => {
                                    functions.push(FunctionInst::Host {
                                        type_index,
                                        func_type,
                                        callback: callback.clone(),
                                    });
                                }
                                ImportedFunction::Linked { handle, .. } => {
                                    functions.push(FunctionInst::Linked {
                                        type_index,
                                        func_type,
                                        handle: *handle,
                                    });
                                }
                            }
                        }
                        _ => {
                            return Err(WasmError::unlinkable("missing function import: .").into());
                        }
                    }
                }
            }
        }

        let mut tables: collections::Vec<TableInst> =
            collections::Vec::with_capacity(mod_tables.len());
        for table in &mod_tables {
            match table.def() {
                TableDef::Local(_spec) => {
                    tables.push(TableInst::new(table.limits().clone(), table.value_type())?);
                }
                TableDef::Import {
                    module: mod_name,
                    name,
                    ..
                } => {
                    let import = imports
                        .iter()
                        .find(|i| i.module == *mod_name && i.name == *name);
                    match import {
                        Some(Import {
                            value: ImportValue::Table(import_limits, state),
                            ..
                        }) => {
                            if let Some(state) = state {
                                let actual_type = &state.table.value_type;
                                let declared_type = &table.value_type();
                                let compatible = global_value_types_equivalent_cross_context(
                                    actual_type,
                                    declared_type,
                                    state.type_ctx.as_ref(),
                                    &types,
                                );
                                if !compatible {
                                    return Err(WasmError::unlinkable(
                                        "incompatible import type: .",
                                    )
                                    .into());
                                }
                            }
                            let (actual_min, actual_max, actual_is64) =
                                if let Some(state) = state.as_ref() {
                                    (
                                        state.table.size(),
                                        state.table.limits.max(),
                                        state.table.limits.is64,
                                    )
                                } else {
                                    (import_limits.min(), import_limits.max(), import_limits.is64)
                                };
                            let declared_limits = table.limits();
                            if actual_is64 != declared_limits.is64 {
                                return Err(
                                    WasmError::unlinkable("incompatible import type: .").into()
                                );
                            }
                            if actual_min < declared_limits.min() {
                                return Err(
                                    WasmError::unlinkable("incompatible import type: .").into()
                                );
                            }
                            if let Some(d_max) = declared_limits.max() {
                                match actual_max {
                                    Some(a_max) if a_max <= d_max => {}
                                    _ => {
                                        return Err(WasmError::unlinkable(
                                            "incompatible import type: .",
                                        )
                                        .into());
                                    }
                                }
                            }
                            let table_inst = if let Some(state) = state {
                                let shared = state.table.clone_shared_elements();
                                let revision = state.table.clone_shared_revision();
                                TableInst::from_shared(
                                    state.table.limits,
                                    table.value_type(),
                                    shared,
                                    revision,
                                )
                            } else {
                                TableInst::new(*import_limits, table.value_type())?
                            };
                            tables.push(table_inst);
                        }
                        _ => {
                            return Err(WasmError::unlinkable("missing table import: .").into());
                        }
                    }
                }
            }
        }

        let mut memories: collections::Vec<MemInst> =
            collections::Vec::with_capacity(mod_memories.len());
        for mem in &mod_memories {
            match mem.def() {
                MemoryDef::Local(_spec) => {
                    #[cfg(sf_has_guard_pages)]
                    {
                        memories.push(MemInst::new_guarded(&config, mem.limits().clone())?);
                    }
                    #[cfg(not(sf_has_guard_pages))]
                    {
                        memories.push(MemInst::with_heap_pages(&config, mem.limits().clone(), 0)?);
                    }
                }
                MemoryDef::Import {
                    module: mod_name,
                    name,
                    ..
                } => {
                    let import = imports
                        .iter()
                        .find(|i| i.module == *mod_name && i.name == *name);
                    match import {
                        Some(Import {
                            value: ImportValue::Memory(import_limits, imported_memory),
                            ..
                        }) => {
                            let (actual_min, actual_max, actual_is64) =
                                if let Some(imported_memory) = imported_memory.as_ref() {
                                    (
                                        imported_memory.current_pages(),
                                        imported_memory.limits.max(),
                                        imported_memory.limits.is64,
                                    )
                                } else {
                                    (import_limits.min(), import_limits.max(), import_limits.is64)
                                };
                            let declared_limits = mem.limits();
                            if actual_is64 != declared_limits.is64 {
                                return Err(
                                    WasmError::unlinkable("incompatible import type: .").into()
                                );
                            }
                            if actual_min < declared_limits.min() {
                                return Err(
                                    WasmError::unlinkable("incompatible import type: .").into()
                                );
                            }
                            if let Some(d_max) = declared_limits.max() {
                                match actual_max {
                                    Some(a_max) if a_max <= d_max => {}
                                    _ => {
                                        return Err(WasmError::unlinkable(
                                            "incompatible import type: .",
                                        )
                                        .into());
                                    }
                                }
                            }
                            let mem_inst = if let Some(imported_memory) = imported_memory {
                                MemInst::from_shared(
                                    imported_memory.limits,
                                    imported_memory.clone_shared_backing(),
                                )
                            } else {
                                #[cfg(sf_has_guard_pages)]
                                {
                                    MemInst::new_guarded(&config, *import_limits)?
                                }
                                #[cfg(not(sf_has_guard_pages))]
                                {
                                    MemInst::with_heap_pages(&config, *import_limits, 0)?
                                }
                            };
                            memories.push(mem_inst);
                        }
                        _ => {
                            return Err(WasmError::unlinkable("missing memory import: .").into());
                        }
                    }
                }
            }
        }

        let mut globals: collections::Vec<GlobalInst> =
            collections::Vec::with_capacity(mod_globals.len());
        for global in &mod_globals {
            match global.def() {
                GlobalDef::Local(_spec) => {
                    let initial = Value::default_for_type(global.value_type());
                    globals.push(GlobalInst::from_value(
                        &initial,
                        global.mutable(),
                        global.value_type(),
                    ));
                }
                GlobalDef::Import {
                    module: mod_name,
                    name,
                    value_type,
                    mutable,
                } => {
                    let import = imports
                        .iter()
                        .find(|i| i.module == *mod_name && i.name == *name);
                    match import {
                        Some(Import {
                            value: ImportValue::Global(imported, imp_mutable),
                            ..
                        }) => {
                            if *imp_mutable != *mutable {
                                return Err(
                                    WasmError::unlinkable("incompatible import type: .").into()
                                );
                            }

                            match imported {
                                ImportedGlobal::Value(imported) => {
                                    let val = imported.vm_value();
                                    let val_type = val.value_type();
                                    if *mutable {
                                        if val_type != *value_type {
                                            return Err(WasmError::unlinkable(
                                                "incompatible import type: .",
                                            )
                                            .into());
                                        }
                                    } else if !val_type.can_initialize(value_type, &types) {
                                        return Err(WasmError::unlinkable(
                                            "incompatible import type: .",
                                        )
                                        .into());
                                    }
                                    globals.push(GlobalInst::from_value(
                                        &val,
                                        *mutable,
                                        *value_type,
                                    ));
                                }
                                ImportedGlobal::State(state) => {
                                    let actual_type = state.global.value_type;
                                    let actual_ctx = state.type_ctx.as_ref();
                                    let compatible = if *mutable {
                                        global_value_types_equivalent_cross_context(
                                            &actual_type,
                                            value_type,
                                            actual_ctx,
                                            &types,
                                        )
                                    } else {
                                        global_value_type_can_initialize_cross_context(
                                            &actual_type,
                                            value_type,
                                            actual_ctx,
                                            &types,
                                        )
                                    };
                                    if !compatible {
                                        return Err(WasmError::unlinkable(
                                            "incompatible import type: .",
                                        )
                                        .into());
                                    }
                                    globals.push(GlobalInst::from_shared(
                                        state.global.clone_shared_cell(),
                                        *mutable,
                                        *value_type,
                                    ));
                                }
                            }
                        }
                        _ => {
                            return Err(WasmError::unlinkable("missing global import: .").into());
                        }
                    }
                }
            }
        }

        let mut tag_insts: collections::Vec<TagInst> =
            collections::Vec::with_capacity(mod_tags.len());
        for tag in &mod_tags {
            match tag.def() {
                TagDef::Local(spec) => {
                    tag_insts.push(TagInst {
                        handle: TagIdentity::mint_fresh(),
                        type_index: spec.type_index(),
                    });
                }
                TagDef::Import {
                    module: mod_name,
                    name,
                    func_type,
                    type_index,
                } => {
                    let import = imports
                        .iter()
                        .find(|i| i.module == *mod_name && i.name == *name);
                    match import {
                        Some(Import {
                            value: ImportValue::Tag(state),
                            ..
                        }) => {
                            let actual_type = &state.func_type;
                            let actual_type_ctx = state.type_ctx.as_ref();
                            let actual_type_idx = state.type_index;
                            let compatible = if actual_type_idx != u32::MAX {
                                actual_type_ctx.is_some_and(|type_ctx| {
                                    concrete_type_matches_cross_context(
                                        type_ctx,
                                        actual_type_idx,
                                        &types,
                                        *type_index,
                                    )
                                })
                            } else if actual_type == tag.func_type() {
                                true
                            } else if let Some(type_ctx) = actual_type_ctx {
                                check_function_types_equivalent(
                                    actual_type,
                                    tag.func_type(),
                                    type_ctx,
                                )
                            } else {
                                actual_type.params() == func_type.params()
                                    && actual_type.results() == func_type.results()
                            };
                            if !compatible {
                                return Err(
                                    WasmError::unlinkable("incompatible import type: .").into()
                                );
                            }
                            tag_insts.push(TagInst {
                                handle: state.handle,
                                type_index: *type_index,
                            });
                        }
                        Some(_) => {
                            return Err(WasmError::unlinkable("incompatible import type: .").into());
                        }
                        None => {
                            return Err(WasmError::unlinkable("missing tag import: .").into());
                        }
                    }
                }
            }
        }

        let elements: collections::Vec<ElementInst> = mod_elements
            .iter()
            .map(|_| ElementInst::new(collections::Vec::new()))
            .collect();

        let data: collections::Vec<DataInst> = mod_data
            .iter()
            .map(|d| DataInst::new(d.get_init().to_vec().into()))
            .collect();

        let mut module_inst = ModuleInst::new(
            config,
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            "main".to_string(),
            types,
        );
        module_inst.functions = functions;
        module_inst.tables = tables;
        module_inst.memories = memories;
        module_inst.globals = globals;
        module_inst.tags = tag_insts;
        module_inst.elements = elements;
        module_inst.data = data;
        {
            module_inst.table_dispatch_modes = table_dispatch_modes;
        }
        module_inst.table_reachable = table_reachable;
        module_inst.global_reachable = global_reachable;
        *module_inst.code_cache_input.borrow_mut() = code_cache_input;
        let (instance_id, instance_backref) = registry.reserve_instance();
        let lease_handle = instance_backref.clone();
        let mut store = Box::new(JitInstance::new_with_registries(
            module_inst,
            instance_backref,
            registry.function_registry_shared(),
            registry.ref_registry_shared(),
        ));
        store.set_exports(exports);

        let init_result = (|| -> Result<(), WasmError> {
            let store_ptr = {
                let store = store.as_mut();
                for func_idx in 0..store.module().functions.len() {
                    // Runtime-added functions are escapable; parsed reachability
                    // covers only the original module's function indices.
                    if !escapable_functions.get(func_idx).copied().unwrap_or(true) {
                        continue;
                    }
                    if let Some(handle) = store.module().functions[func_idx].linked_handle() {
                        store.module_mut().set_function_handle(func_idx, handle);
                    } else {
                        store.register_local_function(func_idx);
                    }
                }
                store.finalize_self_absolute_range();
                // Imported value globals are created before local functions receive
                // world addresses. Normalize any reachable funcref cell now that the
                // complete local-index map exists.
                for global_idx in 0..store.module().globals.len() {
                    if !store.module().global_needs_funcref_retag(global_idx) {
                        continue;
                    }
                    let value = global_value(store.global(global_idx), store)?;
                    set_global_value(store, global_idx, value, true);
                }

                crate::vm::jit::build::ensure_module_compiled(store)?;

                for (i, global) in mod_globals.iter().enumerate() {
                    if let GlobalDef::Local(spec) = global.def() {
                        let value = eval_const_expr(spec.init_expr(), store)?;
                        let reachable = store.module().global_is_reachable(i);
                        set_global_value(store, i, value, reachable);
                    }
                }

                for (i, table) in mod_tables.iter().enumerate() {
                    if table.is_import() {
                        continue;
                    }

                    let Some(init_expr) = table.spec().init_expr() else {
                        continue;
                    };

                    let value = eval_const_expr(init_expr, store)?;
                    let init_ref = match value {
                        Value::Ref(handle, _) => {
                            let reachable = store.module().table_is_reachable(i);
                            retag_for_container(store, handle, reachable)
                        }
                        _ => {
                            return Err(WasmError::invalid(
                                "table initializer must evaluate to a reference",
                            ))
                        }
                    };

                    let table_inst = store.table_mut(i);
                    let mut elements = table_inst.elements_mut();
                    for slot in elements.iter_mut() {
                        *slot = init_ref;
                    }
                }

                for (i, element) in mod_elements.iter().enumerate() {
                    match element {
                        Element::Active {
                            table_index,
                            offset_expr,
                            init,
                        } => {
                            if *table_index >= store.module().tables.len() {
                                return Err(WasmError::unlinkable("unknown table"));
                            }
                            let offset = eval_offset(offset_expr, store.module())?;
                            let reachable = store.module().table_is_reachable(*table_index);
                            let refs = materialize_element_init(init, store, reachable)?;

                            let table = store.table_mut(*table_index);
                            let mut elements = table.elements_mut();
                            let range = segment_range(offset, refs.len(), elements.len())
                                .ok_or_else(|| {
                                    WasmError::unlinkable("out of bounds table access")
                                })?;
                            elements[range].copy_from_slice(&refs);
                            drop(elements);
                            store.module_mut().elements[i].drop_segment();
                        }
                        Element::Passive { init } => {
                            // Passive segments are not statically private. Their
                            // eventual table.init destination decides whether the
                            // absolute value is localized again.
                            let refs = materialize_element_init(init, store, true)?;
                            store.module_mut().elements[i] = ElementInst::new(refs);
                        }
                        Element::Declarative { .. } => {
                            store.module_mut().elements[i].drop_segment();
                        }
                    }
                }

                {
                    for memory in &store.module().memories {
                        memory.ensure_allocated()?;
                    }
                }

                for (i, data_seg) in mod_data.iter().enumerate() {
                    match data_seg {
                        Data::Active {
                            memory_index,
                            offset_expr,
                            init,
                        } => {
                            let offset = eval_offset(offset_expr, store.module())?;
                            let mem = store.memory_mut(*memory_index);
                            let range = segment_range(offset, init.len(), mem.memory_len())
                                .ok_or_else(|| {
                                    WasmError::unlinkable("out of bounds memory access")
                                })?;
                            let dst = unsafe {
                                core::slice::from_raw_parts_mut(
                                    mem.memory_ptr().add(range.start),
                                    init.len(),
                                )
                            };
                            dst.copy_from_slice(init);
                            store.module_mut().data[i].drop_segment();
                        }
                        Data::Passive { .. } => {}
                    }
                }
                core::ptr::from_mut(store)
            };

            if let Some(start_idx) = start_func_index {
                let start_idx = u32::try_from(start_idx)
                    .map_err(|_| WasmError::internal("start function index exceeds u32"))?;
                // SAFETY: `store_ptr` came from the unpublished boxed store
                // after the initialization materialization ended. The box
                // remains stable and the reserved slot stays vacant until
                // this evaluation returns.
                unsafe {
                    runtime::eval_initializing(store_ptr, instance_id, start_idx, &[], &mut [])?;
                }
            }

            Ok(())
        })();

        registry
            .instance_table()
            .occupy_jit(instance_id, store)
            .expect("freshly reserved JIT instance slot");
        let lease = InstanceLease::checkout(&lease_handle).expect("occupied JIT instance slot");

        match init_result {
            Ok(()) => Ok(JitInstanceLease { lease }),
            Err(error) => {
                let id = lease.into_occupied_id();
                Err(InstanceInstantiationError::Partial { id, error })
            }
        }
    }

    pub(crate) fn invoke_token(
        token: InstanceToken,
        name: &str,
        args: &[Value],
    ) -> Result<collections::Vec<Value>, WasmError> {
        let idx = {
            let store = token
                .jit()
                .ok_or_else(|| WasmError::internal("instance is not a JIT store"))?;
            let (_, _, idx) = store
                .exports()
                .iter()
                .find(|(n, k, _)| matches!(k, ExportKind::Func) && n == name)
                .ok_or_else(|| WasmError::invalid("exported function not found"))?;
            u32::try_from(*idx).map_err(|_| WasmError::internal("function index exceeds u32"))?
        };
        Self::eval_collected(token, idx, args)
    }

    fn eval_collected(
        token: InstanceToken,
        idx: u32,
        args: &[Value],
    ) -> Result<collections::Vec<Value>, WasmError> {
        let result_count = token
            .jit()
            .and_then(|store| store.module().functions.get(idx as usize))
            .map(|func| func.func_type().results().len())
            .ok_or_else(|| WasmError::invalid("function index out of range"))?;
        let mut results = collections::vec![Value::default(); result_count];
        runtime::eval(token, idx, args, &mut results)?;
        Ok(results)
    }

    /// The function index behind an exported name, resolved once.
    pub(crate) fn function_index_of_export(&self, name: &str) -> Option<usize> {
        self.store()
            .exports()
            .iter()
            .find(|(n, k, _)| matches!(k, ExportKind::Func) && n == name)
            .map(|(_, _, idx)| *idx)
    }

    /// Call by index, writing results into a caller-owned slice.
    pub(crate) fn call_function_index(
        &mut self,
        idx: usize,
        args: &[Value],
        results: &mut [Value],
    ) -> Result<(), WasmError> {
        let idx =
            u32::try_from(idx).map_err(|_| WasmError::invalid("function index out of range"))?;
        Self::call_function_index_token(self.checkout_for_invocation()?, idx, args, results)
    }

    pub(crate) fn call_function_index_token(
        token: InstanceToken,
        idx: u32,
        args: &[Value],
        results: &mut [Value],
    ) -> Result<(), WasmError> {
        Self::validate_invocation_index(&token, idx)?;
        runtime::eval(token, idx, args, results)
    }

    /// Serialize this instance's compiled code, if it recorded an image.
    pub(crate) fn export_code_cache(&self) -> Option<alloc::vec::Vec<u8>> {
        let module = self.store().module();
        let image = module.code_cache_image.borrow_mut().take()?;
        let image = &image;
        let code = module
            .functions
            .iter()
            .find_map(|function| function.spec()?.get_native_code().cloned())?;
        let consts: collections::Vec<&[u64]> = code
            .compiled()
            .aligned_consts()
            .iter()
            .map(|konst| konst.words())
            .collect();
        module.with_native_text(|text, base| {
            crate::vm::jit::code_cache::export(image, text.get(..image.text_len)?, base, &consts)
        })?
    }

    pub(crate) fn code_cache_loaded(&self) -> bool {
        self.store().module().code_cache_loaded.get()
    }

    /// Call a numeric-only function over plain slots, held by this lease alone.
    pub(crate) fn call_slots(
        &self,
        idx: usize,
        args: &[u64],
        results: &mut [u64],
    ) -> Result<(), WasmError> {
        let idx =
            u32::try_from(idx).map_err(|_| WasmError::invalid("function index out of range"))?;
        let token = self.lease.token();
        let store = token
            .jit_pointer()
            .ok_or_else(|| WasmError::internal("instance is not a JIT store"))?;
        // Safety: the lease keeps the store where it is for as long as `self`
        // is borrowed, and no reference to the store is live here.
        let mut access = unsafe { runtime::StoreAccess::initializing_raw(store, token.id()) };
        runtime::eval_slots_access(&mut access, idx, args, results)
    }

    pub(crate) fn call_slots_token(
        token: InstanceToken,
        idx: u32,
        args: &[u64],
        results: &mut [u64],
    ) -> Result<(), WasmError> {
        Self::validate_invocation_index(&token, idx)?;
        runtime::eval_slots(token, idx, args, results)
    }

    pub(crate) fn invoke_function_index(
        &mut self,
        idx: usize,
        args: &[Value],
    ) -> Result<collections::Vec<Value>, WasmError> {
        Self::invoke_function_index_token(self.checkout_for_invocation()?, idx, args)
    }

    pub(crate) fn invoke_function_index_token(
        token: InstanceToken,
        idx: usize,
        args: &[Value],
    ) -> Result<collections::Vec<Value>, WasmError> {
        let idx =
            u32::try_from(idx).map_err(|_| WasmError::invalid("function index out of range"))?;
        Self::eval_collected(token, idx, args)
    }

    pub(crate) fn has_function_export(&self, name: &str) -> bool {
        self.store()
            .exports()
            .iter()
            .any(|(n, k, _)| matches!(k, ExportKind::Func) && n == name)
    }

    pub(crate) fn store(&self) -> &JitInstance {
        self.lease
            .token()
            .jit()
            .expect("JIT instance lease must resolve to a JitInstance")
    }

    pub(crate) fn instance_id(&self) -> InstanceId {
        let id = self.store().instance_backref().self_id();
        debug_assert_eq!(id, self.lease.id());
        id
    }

    fn checkout_for_invocation(&self) -> Result<InstanceToken, WasmError> {
        self.lease
            .checkout_again()
            .ok_or_else(|| WasmError::internal("JIT instance is no longer available"))
    }

    fn validate_invocation_index(token: &InstanceToken, idx: u32) -> Result<(), WasmError> {
        let store = token
            .jit()
            .ok_or_else(|| WasmError::internal("instance is not a JIT store"))?;
        if store.module().functions.get(idx as usize).is_none() {
            return Err(WasmError::invalid("function index out of range"));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn has_exclusive_lease(&self) -> bool {
        self.lease.is_exclusive()
    }

    pub(crate) fn get_global(&self, name: &str) -> Result<Option<Value>, WasmError> {
        let store = self.store();
        Ok(self
            .store()
            .exports()
            .iter()
            .find(|(n, k, _)| matches!(k, ExportKind::Global) && n == name)
            .map(|(_, _, idx)| global_value(store.global(*idx), store))
            .transpose()?)
    }

    pub(crate) fn memory_pages(&self, name: &str) -> Option<usize> {
        for (n, kind, idx) in self.store().exports() {
            if n == name && matches!(kind, ExportKind::Memory) {
                return Some(self.store().memory(*idx).current_pages());
            }
        }
        None
    }

    pub(crate) fn table_size(&self, name: &str) -> Option<usize> {
        for (n, kind, idx) in self.store().exports() {
            if n == name && matches!(kind, ExportKind::Table) {
                return Some(self.store().table(*idx).size());
            }
        }
        None
    }

    pub(crate) fn function_type_at(&self, idx: usize) -> Option<FunctionType> {
        self.store()
            .module()
            .functions
            .get(idx)
            .map(|func| func.func_type().clone())
    }

    /// Whether an exported local function has been compiled to native code.
    ///
    /// Host functions, linked functions, and unknown export names return
    /// `None`.
    pub(crate) fn function_has_native_code(&self, name: &str) -> Option<bool> {
        let idx = self.function_index_of_export(name)?;
        match self.store().module().functions.get(idx)? {
            FunctionInst::Local { spec, .. } => Some(spec.has_native_code()),
            FunctionInst::Host { .. } | FunctionInst::Linked { .. } => None,
        }
    }

    /// Mint the function's absolute reference form for external use.
    pub(crate) fn function_handle_at(&self, idx: usize) -> Option<RefValue> {
        let store = self.store();
        let handle = store.module().function_handle(idx)?;
        if handle.is_null() {
            return None;
        }
        Some(absolutize(store, handle))
    }

    /// Resolve an exported tag to its runtime identity for host throws and
    /// exception classification. Cross-module linking uses typed exports.
    pub(crate) fn tag_identity(&self, name: &str) -> Option<TagIdentity> {
        let (_, _, idx) = self
            .store()
            .exports()
            .iter()
            .find(|(n, k, _)| matches!(k, ExportKind::Tag) && n == name)?;
        self.store().module().tags.get(*idx).map(|t| t.handle)
    }

    pub(crate) fn shared_table_state_at(&self, idx: usize) -> Option<ImportedTableState> {
        let store = self.store();
        if !store.module().table_is_reachable(idx) {
            return None;
        }
        store
            .module()
            .tables
            .get(idx)
            .cloned()
            .map(|table| ImportedTableState {
                table,
                type_ctx: Some(store.module().types.clone()),
            })
    }

    pub(crate) fn shared_global_state_at(&self, idx: usize) -> Option<ImportedGlobalState> {
        let store = self.store();
        if !store.module().global_is_reachable(idx) {
            return None;
        }
        store
            .module()
            .globals
            .get(idx)
            .cloned()
            .map(|global| ImportedGlobalState {
                global,
                type_ctx: Some(store.module().types.clone()),
            })
    }

    pub(crate) fn shared_memory_at(&self, idx: usize) -> Option<MemInst> {
        self.store().module().memories.get(idx).cloned()
    }
}

/// Where a segment of `len` items goes in a table or memory of `size`, if it
/// fits.
fn segment_range(offset: u64, len: usize, size: usize) -> Option<Range<usize>> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(len)?;
    (end <= size).then_some(start..end)
}

/// The offset of an active segment. It is unsigned, whatever its type.
fn eval_offset(expr: &ConstExpr, module: &ModuleInst) -> Result<u64, WasmError> {
    use crate::opcodes::Opcode;
    use crate::utils::payload::Payload;

    let bytes: &[u8] = expr;
    let mut code: Payload = bytes.into();
    let mut stack = collections::vec![];
    while !code.is_empty() {
        let op: Opcode = code.read_u8()?.try_into()?;
        match op {
            Opcode::I32_CONST => stack.push(Value::I32(code.read_leb128_i32()?)),
            Opcode::I64_CONST => stack.push(Value::I64(code.read_leb128_i64()?)),
            Opcode::GLOBAL_GET => {
                let idx = code.read_leb128_u32()? as usize;
                let global = module
                    .globals
                    .get(idx)
                    .ok_or_else(|| WasmError::invalid("global.get: index out of range"))?;
                stack.push(Value::from_raw(global.raw(), global.value_type));
            }
            Opcode::I32_ADD => {
                let rhs = match stack.pop() {
                    Some(Value::I32(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i32.add")),
                };
                let lhs = match stack.pop() {
                    Some(Value::I32(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i32.add")),
                };
                stack.push(Value::I32(lhs.wrapping_add(rhs)));
            }
            Opcode::I32_SUB => {
                let rhs = match stack.pop() {
                    Some(Value::I32(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i32.sub")),
                };
                let lhs = match stack.pop() {
                    Some(Value::I32(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i32.sub")),
                };
                stack.push(Value::I32(lhs.wrapping_sub(rhs)));
            }
            Opcode::I32_MUL => {
                let rhs = match stack.pop() {
                    Some(Value::I32(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i32.mul")),
                };
                let lhs = match stack.pop() {
                    Some(Value::I32(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i32.mul")),
                };
                stack.push(Value::I32(lhs.wrapping_mul(rhs)));
            }
            Opcode::I64_ADD => {
                let rhs = match stack.pop() {
                    Some(Value::I64(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i64.add")),
                };
                let lhs = match stack.pop() {
                    Some(Value::I64(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i64.add")),
                };
                stack.push(Value::I64(lhs.wrapping_add(rhs)));
            }
            Opcode::I64_SUB => {
                let rhs = match stack.pop() {
                    Some(Value::I64(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i64.sub")),
                };
                let lhs = match stack.pop() {
                    Some(Value::I64(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i64.sub")),
                };
                stack.push(Value::I64(lhs.wrapping_sub(rhs)));
            }
            Opcode::I64_MUL => {
                let rhs = match stack.pop() {
                    Some(Value::I64(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i64.mul")),
                };
                let lhs = match stack.pop() {
                    Some(Value::I64(value)) => value,
                    _ => return Err(WasmError::invalid("type mismatch in i64.mul")),
                };
                stack.push(Value::I64(lhs.wrapping_mul(rhs)));
            }
            Opcode::END => break,
            _ => {
                return Err(WasmError::invalid(
                    "offset must be a numeric const expression",
                ))
            }
        }
    }
    let value = stack
        .pop()
        .ok_or_else(|| WasmError::invalid("empty offset const expression"))?;
    match value {
        Value::I32(v) => Ok(u64::from(v as u32)),
        Value::I64(v) => Ok(v as u64),
        _ => Err(WasmError::invalid("offset must be i32 or i64")),
    }
}

fn materialize_element_init(
    init: &ElementInit,
    store: &mut JitInstance,
    reachable_destination: bool,
) -> Result<collections::Vec<RefValue>, WasmError> {
    match init {
        ElementInit::FunctionIndexes(indices) => indices
            .iter()
            .map(|&idx| {
                store
                    .module()
                    .function_handle(idx)
                    .map(|handle| retag_for_container(store, handle, reachable_destination))
                    .ok_or_else(|| WasmError::invalid("element function index out of range".into()))
            })
            .collect(),
        ElementInit::InitExprs { exprs, .. } => exprs
            .iter()
            .map(|expr| {
                let value = eval_const_expr(expr, store)?;
                match value {
                    Value::Ref(handle, _) => {
                        Ok(retag_for_container(store, handle, reachable_destination))
                    }
                    _ => Err(WasmError::invalid(
                        "element init must be a reference".into(),
                    )),
                }
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{module::Module, utils::limits::Limits, value_type::ValueType};

    trait TestJitInstanceLease: Sized {
        fn new(engine: &Engine, wasm_bytes: &[u8], imports: &[Import]) -> Result<Self, WasmError>;

        fn from_module(
            engine: &Engine,
            module: Module,
            imports: &[Import],
        ) -> Result<Self, WasmError>;

        fn invoke(
            &mut self,
            name: &str,
            args: &[Value],
        ) -> Result<collections::Vec<Value>, WasmError>;
    }

    impl TestJitInstanceLease for JitInstanceLease {
        fn new(engine: &Engine, wasm_bytes: &[u8], imports: &[Import]) -> Result<Self, WasmError> {
            let module = Module::new("main", wasm_bytes)?;
            Self::from_module(engine, module, imports)
        }

        fn from_module(
            engine: &Engine,
            module: Module,
            imports: &[Import],
        ) -> Result<Self, WasmError> {
            let registry = LinkRegistry::new();
            Self::from_module_with_registry(engine, module, imports, None, &registry)
                .map_err(|error| error.into_parts().1)
        }

        fn invoke(
            &mut self,
            name: &str,
            args: &[Value],
        ) -> Result<collections::Vec<Value>, WasmError> {
            Self::invoke_token(self.checkout_for_invocation()?, name, args)
        }
    }

    #[test]
    fn fixed_private_local_table_enables_local_only_dispatch_mode() {
        let wasm = wat::parse_str(
            r#"
            (module
              (type $t (func))
              (func $f)
              (table 1 1 funcref)
              (elem (i32.const 0) $f)
            )
            "#,
        )
        .expect("wat should encode");
        let module = Module::new("test", &wasm).expect("module should parse");
        let modes =
            compute_static_table_dispatch_modes(&module).expect("table facts should compute");
        assert_eq!(
            modes,
            collections::vec![TableDispatchMode::FixedLocalOnly { len: 1 }]
        );
    }

    #[test]
    fn table_mutation_keeps_dispatch_mode_generic() {
        let wasm = wat::parse_str(
            r#"
            (module
              (type $t (func))
              (func $f)
              (func $set (param i32 funcref)
                local.get 0
                local.get 1
                table.set 0)
              (table 1 1 funcref)
              (elem (i32.const 0) $f)
            )
            "#,
        )
        .expect("wat should encode");
        let module = Module::new("test", &wasm).expect("module should parse");
        let modes =
            compute_static_table_dispatch_modes(&module).expect("table facts should compute");
        assert_eq!(modes, collections::vec![TableDispatchMode::Generic]);
    }

    /// A module with one table and one element segment, whose only function
    /// has the given body.
    fn module_with_body(body: &[u8]) -> Module {
        let mut wasm = b"\0asm\x01\0\0\0".to_vec();
        let mut section = |id: u8, content: &[u8]| {
            wasm.extend([id, content.len() as u8]);
            wasm.extend(content);
        };
        section(1, &[1, 0x60, 0, 0]);
        section(3, &[1, 0]);
        section(4, &[1, 0x70, 0, 1]);
        section(5, &[1, 0, 1]);
        section(9, &[1, 1, 0, 1, 0]);
        section(12, &[0]);
        let mut code = std::vec![1, body.len() as u8 + 1, 0];
        code.extend(body);
        section(10, &code);
        Module::new("test", &wasm).expect("module should validate")
    }

    #[test]
    fn table_writes_are_found_in_every_encoding() {
        // An index or sub-opcode padded to each length a u32 LEB may have.
        let padded = |value: u8| {
            (1..=5).map(move |len| {
                let mut bytes = std::vec![0x80; len];
                bytes[0] |= value;
                bytes[len - 1] &= 0x7f;
                bytes
            })
        };
        let null = [0xd0, 0x70];
        let zeros = |count: usize| [0x41, 0].repeat(count);
        let indexed_null = [&zeros(1)[..], &null].concat();
        // Operands, sub-opcode if prefixed, number of indices, results.
        let writes = [
            (indexed_null.clone(), None, 1, 0),
            (zeros(3), Some(0x0c), 2, 0),
            (zeros(3), Some(0x0e), 2, 0),
            ([&null[..], &zeros(1)].concat(), Some(0x0f), 1, 1),
            ([&indexed_null[..], &zeros(1)].concat(), Some(0x11), 1, 0),
        ];
        for (operands, sub_opcode, indices, results) in writes {
            for index in padded(0) {
                for sub in padded(sub_opcode.unwrap_or(0)) {
                    let mut body = operands.clone();
                    match sub_opcode {
                        Some(_) => body.extend([&[0xfc][..], &sub].concat()),
                        None => body.push(0x26),
                    }
                    body.extend(index.repeat(indices));
                    body.extend([0x1a].repeat(results));
                    body.push(0x0b);
                    let module = module_with_body(&body);
                    assert_eq!(
                        compute_static_table_dispatch_modes(&module).unwrap(),
                        [TableDispatchMode::Generic],
                        "{body:02x?}"
                    );
                }
            }
        }
    }

    #[test]
    fn bytes_that_only_look_like_table_writes_are_decoded() {
        // i32.const 0x26 followed by unreachable reads as `table.set 0`.
        for (body, suspicious) in [
            (&[0x41, 0x26, 0x00, 0x0b][..], true),
            (&[0x41, 0x26, 0x1a, 0x0b][..], false),
            // memory.fill and table.size share the prefix but write no table.
            (&[0x41, 0, 0x41, 0, 0x41, 0, 0xfc, 0x0b, 0, 0x0b][..], false),
            (&[0xfc, 0x10, 0, 0x1a, 0x0b][..], false),
        ] {
            let module = module_with_body(body);
            assert_eq!(super::may_mutate_table(&module, body), suspicious);
            assert_eq!(
                compute_static_table_dispatch_modes(&module).unwrap(),
                [TableDispatchMode::Cached]
            );
        }
    }

    #[test]
    fn subtype_module_keeps_dispatch_mode_generic() {
        let wasm = wat::parse_str(
            r#"
            (module
              (type $super (sub (func)))
              (type $sub (sub $super (func)))
              (func $f (type $sub))
              (table 1 1 funcref)
              (elem (i32.const 0) $f)
            )
            "#,
        )
        .expect("wat should encode");
        let module = Module::new("test", &wasm).expect("module should parse");
        let modes =
            compute_static_table_dispatch_modes(&module).expect("table facts should compute");
        assert_eq!(modes, collections::vec![TableDispatchMode::Generic]);
    }

    #[test]
    fn unmutated_shared_or_growable_funcref_tables_use_cached_dispatch() {
        let wasm = wat::parse_str(
            r#"
            (module
              (func $f)
              (table (export "exported") 1 1 funcref)
              (table 1 8 funcref)
              (table 1 8 externref)
              (elem (table 0) (i32.const 0) func $f)
              (elem (table 1) (i32.const 0) func $f)
            )
            "#,
        )
        .expect("wat should encode");
        let module = Module::new("test", &wasm).expect("module should parse");
        let modes =
            compute_static_table_dispatch_modes(&module).expect("table facts should compute");
        assert_eq!(
            modes,
            collections::vec![
                TableDispatchMode::Cached,
                TableDispatchMode::Cached,
                TableDispatchMode::Generic,
            ]
        );
    }

    fn grow_shared_memory_for_test(memory: &MemInst, new_pages: usize) {
        let old_pages = memory.current_pages();
        assert!(new_pages >= old_pages);

        let mut backing = memory.backing_mut();
        #[cfg(sf_has_guard_pages)]
        if let Some(guard) = backing.guard.as_mut() {
            let delta_pages = new_pages - old_pages;
            guard
                .grow(delta_pages)
                .expect("shared guard memory grow should succeed");
            return;
        }
        backing
            .data
            .resize(new_pages * crate::constants::WASM_PAGE_SIZE, 0);
    }

    fn grow_shared_table_for_test(table: &TableInst, new_len: usize) {
        let mut elements = table.elements_mut();
        elements.resize(new_len, RefValue::null());
    }

    #[test]
    fn shared_memory_import_uses_live_size_and_shared_cap() {
        let shared_memory = crate::vm::jit::test_support::heap_memory(
            &crate::config::Config::new(),
            Limits::new(1, Some(2)).unwrap(),
        )
        .expect("test memory within runtime limits");
        grow_shared_memory_for_test(&shared_memory, 2);
        let wasm = wat::parse_str(r#"(module (import "env" "mem" (memory 2 2)))"#).unwrap();
        let module = Module::new("importer", &wasm).unwrap();
        let import = Import::memory_with_state(
            "env",
            "mem",
            Limits::new(2, Some(3)).unwrap(),
            Some(shared_memory),
        );

        let instance = JitInstanceLease::from_module(
            &crate::vm::engine::Engine::with_defaults(),
            module,
            &[import],
        )
        .expect("shared import should link");

        assert_eq!(instance.store().memory(0).current_pages(), 2);
        assert_eq!(instance.store().memory(0).limits.max(), Some(2));
    }

    #[test]
    fn shared_table_import_uses_live_size_and_shared_cap() {
        let shared_table =
            TableInst::new(Limits::new(1, Some(2)).unwrap(), ValueType::funcref()).unwrap();
        grow_shared_table_for_test(&shared_table, 2);
        let wasm =
            wat::parse_str(r#"(module (import "env" "table" (table 2 2 funcref)))"#).unwrap();
        let module = Module::new("importer", &wasm).unwrap();
        let import = Import::table_with_state(
            "env",
            "table",
            Limits::new(2, Some(3)).unwrap(),
            Some(ImportedTableState {
                table: shared_table,
                type_ctx: None,
            }),
        );

        let instance = JitInstanceLease::from_module(
            &crate::vm::engine::Engine::with_defaults(),
            module,
            &[import],
        )
        .expect("shared import should link");

        assert_eq!(instance.store().table(0).size(), 2);
        assert_eq!(instance.store().table(0).limits.max(), Some(2));
    }

    #[test]
    fn shared_global_import_aliases_mutations() {
        let source_wasm = wat::parse_str(
            r#"
            (module
              (global $g (mut i32) (i32.const 0))
              (export "g1" (global $g))
              (export "g2" (global $g)))
            "#,
        )
        .expect("source module should encode");
        let source = JitInstanceLease::new(
            &crate::vm::engine::Engine::with_defaults(),
            &source_wasm,
            &[],
        )
        .expect("source module should instantiate");
        let shared = source
            .shared_global_state_at(0)
            .expect("source global should be shareable");

        let importer_wasm = wat::parse_str(
            r#"
            (module
              (import "env" "g1" (global $g1 (mut i32)))
              (import "env" "g2" (global $g2 (mut i32)))
              (func (export "set_then_get") (result i32)
                i32.const 7
                global.set $g1
                global.get $g2))
            "#,
        )
        .expect("importer module should encode");
        let mut importer = JitInstanceLease::new(
            &crate::vm::engine::Engine::with_defaults(),
            &importer_wasm,
            &[
                Import::global_with_state("env", "g1", shared.clone()),
                Import::global_with_state("env", "g2", shared),
            ],
        )
        .expect("importer module should instantiate");

        let result = importer
            .invoke("set_then_get", &[])
            .expect("global aliasing invocation should succeed");
        assert_eq!(result.as_slice(), &[Value::I32(7)]);
        assert_eq!(
            source.get_global("g1").expect("global read should succeed"),
            Some(Value::I32(7))
        );
    }

    #[test]
    fn shared_global_import_rejects_same_index_different_concrete_types() {
        let mutable_source_wasm = wat::parse_str(
            r#"
            (module
              (type $a (struct (field i32)))
              (global $g (mut (ref null $a)) (ref.null $a))
              (export "g" (global $g)))
            "#,
        )
        .expect("mutable source module should encode");
        let mutable_source = JitInstanceLease::new(
            &crate::vm::engine::Engine::with_defaults(),
            &mutable_source_wasm,
            &[],
        )
        .expect("source module should instantiate");
        let mutable_shared = mutable_source
            .shared_global_state_at(0)
            .expect("source global should be shareable");
        let mutable_importer_wasm = wat::parse_str(
            r#"
            (module
              (type $b (array (mut i32)))
              (import "env" "g" (global $g (mut (ref null $b)))))
            "#,
        )
        .expect("mutable importer module should encode");

        assert!(JitInstanceLease::new(
            &crate::vm::engine::Engine::with_defaults(),
            &mutable_importer_wasm,
            &[Import::global_with_state("env", "g", mutable_shared)]
        )
        .is_err());

        let immutable_source_wasm = wat::parse_str(
            r#"
            (module
              (type $a (struct (field i32)))
              (global $g (ref null $a) (ref.null $a))
              (export "g" (global $g)))
            "#,
        )
        .expect("immutable source module should encode");
        let immutable_source = JitInstanceLease::new(
            &crate::vm::engine::Engine::with_defaults(),
            &immutable_source_wasm,
            &[],
        )
        .expect("source module should instantiate");
        let immutable_shared = immutable_source
            .shared_global_state_at(0)
            .expect("source global should be shareable");
        let immutable_importer_wasm = wat::parse_str(
            r#"
            (module
              (type $b (array (mut i32)))
              (import "env" "g" (global $g (ref null $b))))
            "#,
        )
        .expect("immutable importer module should encode");

        assert!(JitInstanceLease::new(
            &crate::vm::engine::Engine::with_defaults(),
            &immutable_importer_wasm,
            &[Import::global_with_state("env", "g", immutable_shared)]
        )
        .is_err());
    }

    #[test]
    fn imported_host_function_accepts_capturing_fn_callback() {
        let wasm = wat::parse_str(
            r#"
            (module
              (import "env" "add_bias" (func $add_bias (param i32) (result i32)))
              (func (export "run") (param i32) (result i32)
                local.get 0
                call $add_bias))
            "#,
        )
        .expect("host-callback module should encode");

        let bias = std::rc::Rc::new(core::cell::Cell::new(40));
        let observed_bias = std::rc::Rc::clone(&bias);
        let imports = [Import::func(
            "env",
            "add_bias",
            move |_caller, params, results| {
                let crate::Value::I32(value) = params[0] else {
                    return Err(WasmError::invalid("expected i32 host argument"));
                };
                results[0] = crate::Value::I32(value + observed_bias.get());
                observed_bias.set(observed_bias.get() + 1);
                Ok(())
            },
        )];
        let mut instance =
            JitInstanceLease::new(&crate::vm::engine::Engine::with_defaults(), &wasm, &imports)
                .expect("capturing callback should instantiate");

        let first = instance
            .invoke("run", &[Value::I32(2)])
            .expect("first callback invocation should succeed");
        let second = instance
            .invoke("run", &[Value::I32(2)])
            .expect("second callback invocation should succeed");

        assert_eq!(first.as_slice(), &[Value::I32(42)]);
        assert_eq!(second.as_slice(), &[Value::I32(43)]);
        assert_eq!(bias.get(), 42);
    }

    #[test]
    fn direct_self_tail_call_reuses_function_entry() {
        let wasm = wat::parse_str(
            r#"
            (module
              (func $fib (param $n i64) (param $a i64) (param $b i64) (result i64)
                local.get $n
                i64.eqz
                if
                  local.get $a
                  return
                end
                local.get $n
                i64.const 1
                i64.sub
                local.get $b
                local.get $a
                local.get $b
                i64.add
                return_call $fib)
              (func (export "run") (param i64) (result i64)
                local.get 0
                i64.const 0
                i64.const 1
                return_call $fib))
            "#,
        )
        .expect("tail-call module should encode");
        let mut instance =
            JitInstanceLease::new(&crate::vm::engine::Engine::with_defaults(), &wasm, &[])
                .expect("instantiation should succeed");

        let result = instance
            .invoke("run", &[Value::I64(10)])
            .expect("tail-recursive invocation should succeed");

        assert_eq!(result.as_slice(), &[Value::I64(55)]);
    }

    #[test]
    fn module_input_checks_simd_type_support() {
        let wasm = wat::parse_str("(module (type (func (param v128))))").unwrap();
        let module = Module::new("simd-input", &wasm);

        #[cfg(not(sf_has_simd))]
        assert_eq!(
            module.expect_err("unsupported SIMD types must be rejected"),
            crate::WasmError::invalid("SIMD is not supported in this build")
        );

        #[cfg(sf_has_simd)]
        JitInstanceLease::from_module(
            &crate::vm::engine::Engine::with_defaults(),
            module.expect("SIMD-enabled builds allow v128 types"),
            &[],
        )
        .expect("unused v128 types can be instantiated");
    }

    #[cfg(sf_has_simd)]
    #[test]
    fn invoke_rejects_unsupported_live_simd_ops_during_lowering() {
        let wasm = wat::parse_str(
            r#"
            (module
              (func (export "not") (param v128) (result v128)
                local.get 0
                v128.not))
            "#,
        )
        .expect("wat should encode a SIMD module");

        let mut instance =
            JitInstanceLease::new(&crate::vm::engine::Engine::with_defaults(), &wasm, &[])
                .expect("instantiation should succeed");
        let results = instance
            .invoke("not", &[Value::V128([0; 16])])
            .expect("live SIMD unary ops should lower and execute");
        assert_eq!(results.as_slice(), &[Value::V128([u8::MAX; 16])]);
    }

    #[cfg(sf_has_simd)]
    #[test]
    fn invoke_returns_live_v128_const() {
        let wasm = wat::parse_str(
            r#"
            (module
              (func (export "const") (result v128)
                (v128.const i32x4 1 2 3 4)))
            "#,
        )
        .expect("wat should encode a SIMD const module");

        let mut instance =
            JitInstanceLease::new(&crate::vm::engine::Engine::with_defaults(), &wasm, &[])
                .expect("instantiation should succeed");
        let expected = Value::V128([1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]);
        let results = instance
            .invoke("const", &[])
            .expect("v128.const should lower and execute");
        assert_eq!(results.as_slice(), &[expected]);
    }
}
