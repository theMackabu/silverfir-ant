use super::converted;
use crate::collections;
use crate::{
    error::WasmError,
    module::{entities::ConstExpr, type_context::TypeContext, type_defs::CompositeType, Module},
    opcodes::{
        Opcode::{self, *},
        OpcodeFB, OpcodeFD,
    },
    utils::payload::Payload,
    value_type::{AbstractHeapType, HeapType, RefType, ValueType},
};
/// Which globals a constant expression may read. By default, all immutable
/// ones.
#[derive(Debug, Clone, Default)]
pub(crate) struct ValidationContext {
    only_imported_globals: bool,
    validating_global_index: Option<usize>,
}

impl ValidationContext {
    pub(crate) fn global(index: usize) -> Self {
        Self {
            only_imported_globals: false,
            validating_global_index: Some(index),
        }
    }

    pub(crate) fn table_init() -> Self {
        Self {
            only_imported_globals: true,
            validating_global_index: None,
        }
    }
}

/// The operand stack of a constant expression.
struct Operands<'a> {
    types: &'a TypeContext,
    stack: collections::Vec<ValueType>,
}

impl Operands<'_> {
    fn push(&mut self, ty: ValueType) {
        self.stack.push(ty);
    }

    fn pop(&mut self, expected: ValueType) -> Result<ValueType, WasmError> {
        let actual = self
            .stack
            .pop()
            .ok_or_else(|| WasmError::invalid("not enough operands in constant expression"))?;
        if !actual.is_subtype_of(&expected, self.types) {
            return Err(WasmError::invalid("type mismatch in constant expression"));
        }
        Ok(actual)
    }
}

impl ConstExpr {
    /// Validate a constant expression with a specific validation context
    pub(crate) fn validate_in_context(
        &self,
        module: &Module,
        ctx: &ValidationContext,
    ) -> Result<ValueType, WasmError> {
        let mut code: Payload = Payload::from(self.as_ref());

        let mut stack = Operands {
            types: module.types(),
            stack: collections::Vec::new(),
        };
        while !code.is_empty() {
            let op: Opcode = code.read_u8()?.try_into()?;
            match op {
                I32_CONST => {
                    code.read_leb128_i32()?;
                    stack.push(ValueType::I32);
                }
                I64_CONST => {
                    code.read_leb128_i64()?;
                    stack.push(ValueType::I64);
                }
                F32_CONST => {
                    code.read_f32()?;
                    stack.push(ValueType::F32);
                }
                F64_CONST => {
                    code.read_f64()?;
                    stack.push(ValueType::F64);
                }
                REF_NULL => {
                    let heap_type = HeapType::parse(&mut code)?;
                    let reftype = ValueType::Ref(RefType::new(true, heap_type));
                    super::validate_valtype_ref(&reftype, module.types().len())?;
                    stack.push(reftype);
                }
                REF_FUNC => {
                    let function_index = code.read_leb128_u32()? as usize;
                    if module.functions().len() <= function_index {
                        return Err(WasmError::invalid(
                            "Invalid function index for ref.func".into(),
                        ));
                    }
                    let type_idx = module.functions()[function_index].type_index();
                    stack.push(ValueType::Ref(RefType::non_nullable_concrete(type_idx)));
                }
                GLOBAL_GET => {
                    let global_index = code.read_leb128_u32()? as usize;
                    if module.globals().len() <= global_index {
                        return Err(WasmError::invalid("unknown global"));
                    }
                    let global = &module.globals()[global_index];
                    if global.mutable() {
                        return Err(WasmError::invalid(
                            "constant expression cannot reference mutable global".into(),
                        ));
                    }
                    if ctx.only_imported_globals && !global.is_import() {
                        return Err(WasmError::invalid("unknown global"));
                    }
                    if let Some(current_global_idx) = ctx.validating_global_index {
                        if global_index >= current_global_idx {
                            return Err(WasmError::invalid("unknown global"));
                        }
                    }
                    stack.push(global.value_type());
                }
                // Extended constant expressions (binary arithmetic)
                I32_ADD | I32_SUB | I32_MUL => {
                    stack.pop(ValueType::I32)?;
                    stack.pop(ValueType::I32)?;
                    stack.push(ValueType::I32);
                }
                I64_ADD | I64_SUB | I64_MUL => {
                    stack.pop(ValueType::I64)?;
                    stack.pop(ValueType::I64)?;
                    stack.push(ValueType::I64);
                }
                PREFIX_FB => {
                    let fb_opcode: OpcodeFB = code.read_leb128_u32()?.try_into()?;
                    use OpcodeFB::*;
                    match fb_opcode {
                        REF_I31 => {
                            stack.pop(ValueType::I32)?;
                            let i31 = HeapType::Abstract(AbstractHeapType::I31);
                            stack.push(ValueType::Ref(RefType::new(false, i31)));
                        }
                        ANY_CONVERT_EXTERN => {
                            let external = stack.pop(ValueType::externref())?;
                            let any = HeapType::Abstract(AbstractHeapType::Any);
                            stack.push(converted(external, any));
                        }
                        EXTERN_CONVERT_ANY => {
                            let internal = stack.pop(ValueType::anyref())?;
                            let external = HeapType::Abstract(AbstractHeapType::Extern);
                            stack.push(converted(internal, external));
                        }
                        STRUCT_NEW | STRUCT_NEW_DEFAULT | ARRAY_NEW | ARRAY_NEW_DEFAULT
                        | ARRAY_NEW_FIXED => {
                            let typeidx = code.read_leb128_u32()?;
                            let composite = &module
                                .types()
                                .get(typeidx)
                                .ok_or_else(|| WasmError::invalid("Type index out of bounds"))?
                                .composite;
                            if matches!(fb_opcode, STRUCT_NEW_DEFAULT | ARRAY_NEW_DEFAULT)
                                && !composite.is_defaultable()
                            {
                                return Err(WasmError::invalid("type has no default value"));
                            }
                            match (fb_opcode, composite) {
                                (STRUCT_NEW, CompositeType::Struct(struct_type)) => {
                                    for field in struct_type.fields.iter().rev() {
                                        stack.pop(field.storage.to_valtype())?;
                                    }
                                }
                                (STRUCT_NEW_DEFAULT, CompositeType::Struct(_)) => {}
                                (ARRAY_NEW, CompositeType::Array(array_type)) => {
                                    stack.pop(ValueType::I32)?;
                                    stack.pop(array_type.element.storage.to_valtype())?;
                                }
                                (ARRAY_NEW_DEFAULT, CompositeType::Array(_)) => {
                                    stack.pop(ValueType::I32)?;
                                }
                                (ARRAY_NEW_FIXED, CompositeType::Array(array_type)) => {
                                    for _ in 0..code.read_leb128_u32()? {
                                        stack.pop(array_type.element.storage.to_valtype())?;
                                    }
                                }
                                _ => {
                                    return Err(WasmError::invalid(
                                        "wrong kind of type for a new object",
                                    ))
                                }
                            }
                            stack.push(ValueType::Ref(RefType::non_nullable_concrete(typeidx)));
                        }
                        _ => {
                            return Err(WasmError::invalid(
                                "Unsupported GC opcode in constant expression",
                            ));
                        }
                    }
                }
                PREFIX_FD => {
                    let fd_opcode_value = code.read_leb128_u32()?;
                    let fd_opcode: OpcodeFD = fd_opcode_value.try_into()?;
                    use OpcodeFD::*;
                    match fd_opcode {
                        V128_CONST => {
                            for _ in 0..16 {
                                code.read_u8()?;
                            }
                            stack.push(ValueType::V128);
                        }
                        _ => {
                            return Err(WasmError::invalid(
                                "Unsupported SIMD opcode in constant expression",
                            ));
                        }
                    }
                }
                END => {
                    return match stack.stack[..] {
                        [result] => Ok(result),
                        _ => Err(WasmError::invalid(
                            "Invalid stack length at the end of the code",
                        )),
                    };
                }
                _ => {
                    return Err(WasmError::invalid("Invalid opcode"));
                }
            }
        }
        Err(WasmError::invalid("Unexpected end of input"))
    }
}
