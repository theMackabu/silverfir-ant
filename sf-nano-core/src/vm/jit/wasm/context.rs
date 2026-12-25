//! Immutable semantic decode context.
//!
//! This is semantic/frontend-only metadata used while decoding a function body.

use crate::collections;

use tracked_alloc::collections::BTreeMap;

use crate::{
    module::type_defs::{ArrayType, CompositeType, FunctionType, StructType},
    op_decoder::{BlockType, Immediate},
    value_type::ValueType,
    vm::jit::{entities::TagInst, instance::JitInstance},
};

use super::throw_wrapper::{self, ThrowWrapper};

pub(in crate::vm::jit::wasm) enum TypeFacts<'a> {
    Func(&'a FunctionType),
    Struct(&'a StructType),
    Array(&'a ArrayType),
}

pub(in crate::vm::jit::wasm) struct TableFacts {
    pub(in crate::vm::jit::wasm) is64: bool,
    pub(in crate::vm::jit::wasm) value_type: ValueType,
    pub(in crate::vm::jit::wasm) reachable: bool,
}

pub(in crate::vm::jit::wasm) struct GlobalFacts {
    pub(in crate::vm::jit::wasm) value_type: ValueType,
    pub(in crate::vm::jit::wasm) needs_funcref_retag: bool,
}

/// The parts of a local function that decoding reads.
#[derive(Clone, Copy)]
pub(crate) struct FunctionBody<'a> {
    pub(crate) func_type: &'a FunctionType,
    pub(crate) locals: &'a [ValueType],
    pub(crate) code: &'a [u8],
}

pub(in crate::vm::jit::wasm) struct FunctionFacts<'a> {
    pub(in crate::vm::jit::wasm) func_type: &'a FunctionType,
    pub(in crate::vm::jit::wasm) type_index: u32,
    locals_and_code: Option<(&'a [ValueType], &'a [u8])>,
}

/// Every module fact decoding depends on, resolved once per compilation.
///
/// The instance itself is reference counted and stays on its own thread. This
/// view borrows only plain data, so any number of threads can decode from it.
pub(crate) struct DecodeFacts<'a> {
    pub(in crate::vm::jit::wasm) types: collections::Vec<TypeFacts<'a>>,
    pub(in crate::vm::jit::wasm) functions: collections::Vec<FunctionFacts<'a>>,
    pub(in crate::vm::jit::wasm) tables: collections::Vec<TableFacts>,
    pub(in crate::vm::jit::wasm) memory_is64: collections::Vec<bool>,
    pub(in crate::vm::jit::wasm) globals: collections::Vec<GlobalFacts>,
    pub(in crate::vm::jit::wasm) tags: &'a [TagInst],
    pub(in crate::vm::jit::wasm) throw_wrappers: BTreeMap<u32, ThrowWrapper>,
}

impl<'a> DecodeFacts<'a> {
    pub(crate) fn new(store: &'a JitInstance) -> Self {
        let module = store.module();
        Self {
            types: module
                .types
                .as_slice()
                .iter()
                .map(|def_type| match &def_type.composite {
                    CompositeType::Func(func_type) => TypeFacts::Func(func_type),
                    CompositeType::Struct(struct_type) => TypeFacts::Struct(struct_type),
                    CompositeType::Array(array_type) => TypeFacts::Array(array_type),
                })
                .collect(),
            functions: module
                .functions
                .iter()
                .map(|function| FunctionFacts {
                    func_type: function.func_type(),
                    type_index: function.type_index(),
                    locals_and_code: function.spec().map(|spec| (spec.locals(), &**spec.code())),
                })
                .collect(),
            tables: module
                .tables
                .iter()
                .enumerate()
                .map(|(index, table)| TableFacts {
                    is64: table.limits.is64,
                    value_type: table.value_type,
                    reachable: module.table_is_reachable(index),
                })
                .collect(),
            memory_is64: module
                .memories
                .iter()
                .map(|memory| memory.limits.is64)
                .collect(),
            globals: module
                .globals
                .iter()
                .enumerate()
                .map(|(index, global)| GlobalFacts {
                    value_type: global.value_type,
                    needs_funcref_retag: module.global_needs_funcref_retag(index),
                })
                .collect(),
            tags: &module.tags,
            throw_wrappers: throw_wrapper::find_all(store),
        }
    }

    /// The body of a local function, or `None` for an import.
    #[inline]
    pub(crate) fn body(&self, func_idx: u32) -> Option<FunctionBody<'a>> {
        let function = self.functions.get(func_idx as usize)?;
        let (locals, code) = function.locals_and_code?;
        Some(FunctionBody {
            func_type: function.func_type,
            locals,
            code,
        })
    }

    #[inline]
    pub(in crate::vm::jit::wasm) fn function_type(
        &self,
        type_idx: u32,
    ) -> Option<&'a FunctionType> {
        match self.types.get(type_idx as usize)? {
            TypeFacts::Func(func_type) => Some(func_type),
            TypeFacts::Struct(_) | TypeFacts::Array(_) => None,
        }
    }
}

/// Immutable decode context for one function body.
#[derive(Clone, Copy)]
pub(crate) struct CompileContext<'a> {
    pub(in crate::vm::jit::wasm) facts: &'a DecodeFacts<'a>,
    pub(in crate::vm::jit::wasm) local_count: u16,
    pub(in crate::vm::jit::wasm) params: u16,
    pub(in crate::vm::jit::wasm) results: u16,
    /// Per-local value types (params ++ non-param locals).
    /// When empty, the decode stage will not propagate type info.
    pub(in crate::vm::jit::wasm) local_types: &'a [ValueType],
    /// Function result types in signature order.
    pub(in crate::vm::jit::wasm) result_types: &'a [ValueType],
}

impl<'a> CompileContext<'a> {
    #[inline]
    pub(crate) const fn with_value_types(
        facts: &'a DecodeFacts<'a>,
        params: u16,
        local_count: u16,
        results: u16,
        local_types: &'a [ValueType],
        result_types: &'a [ValueType],
    ) -> Self {
        Self {
            facts,
            params,
            local_count,
            results,
            local_types,
            result_types,
        }
    }

    #[inline]
    fn resolve_block_type(&self, block_type: &BlockType) -> (u16, u16) {
        match block_type {
            BlockType::Empty => (0, 0),
            BlockType::ValueType(_) => (0, 1),
            BlockType::TypeIndex(idx) => self
                .facts
                .function_type(*idx as u32)
                .map(|ty| (ty.params().len() as u16, ty.results().len() as u16))
                .unwrap_or((0, 0)),
        }
    }

    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_block_type_from_imm(
        &self,
        imm: &Immediate,
    ) -> (u16, u16) {
        match imm {
            Immediate::Block(block_type) => self.resolve_block_type(block_type),
            _ => (0, 0),
        }
    }

    #[inline]
    fn resolve_block_result_types(&self, block_type: &BlockType) -> collections::Vec<ValueType> {
        match block_type {
            BlockType::Empty => collections::Vec::new(),
            BlockType::ValueType(value_type) => collections::vec![*value_type],
            BlockType::TypeIndex(idx) => self
                .facts
                .function_type(*idx as u32)
                .map(|ty| ty.results().to_vec().into())
                .unwrap_or_else(collections::Vec::new),
        }
    }

    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_block_result_types_from_imm(
        &self,
        imm: &Immediate,
    ) -> collections::Vec<ValueType> {
        match imm {
            Immediate::Block(block_type) => self.resolve_block_result_types(block_type),
            _ => collections::Vec::new(),
        }
    }

    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_type_index(&self, type_idx: u32) -> (u16, u16) {
        self.facts
            .function_type(type_idx)
            .map(|ty| (ty.params().len() as u16, ty.results().len() as u16))
            .unwrap_or((0, 0))
    }

    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_func_type(&self, func_idx: u32) -> (u16, u16) {
        let ty = self.facts.functions[func_idx as usize].func_type;
        (ty.params().len() as u16, ty.results().len() as u16)
    }

    /// Resolve an EH tag index to `(params, results)`. Results are always 0
    /// for valid wasm tags (validator rejects non-zero), but we read it out so
    /// the SIR layer stays honest.
    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_tag_type(&self, tag_idx: u32) -> (u16, u16) {
        let Some(tag_inst) = self.facts.tags.get(tag_idx as usize) else {
            return (0, 0);
        };
        self.facts
            .function_type(tag_inst.type_index)
            .map(|ty| (ty.params().len() as u16, ty.results().len() as u16))
            .unwrap_or((0, 0))
    }

    /// Types of the payload an exception with this tag carries.
    pub(in crate::vm::jit::wasm) fn tag_params(&self, tag_idx: u32) -> &[ValueType] {
        self.facts
            .tags
            .get(tag_idx as usize)
            .and_then(|tag| self.facts.function_type(tag.type_index))
            .map_or(&[], |ty| ty.params())
    }

    /// Resolve the block type embedded inside a `TryTable` immediate.
    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_try_table_block_type(
        &self,
        imm: &Immediate,
    ) -> (u16, u16) {
        match imm {
            Immediate::TryTable { block_type, .. } => self.resolve_block_type(block_type),
            _ => (0, 0),
        }
    }

    #[inline]
    pub(in crate::vm::jit::wasm) fn resolve_try_table_result_types(
        &self,
        imm: &Immediate,
    ) -> collections::Vec<ValueType> {
        match imm {
            Immediate::TryTable { block_type, .. } => self.resolve_block_result_types(block_type),
            _ => collections::Vec::new(),
        }
    }
}
