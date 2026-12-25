use tracked_alloc::string::String;

use crate::collections;
#[cfg(sf_has_std)]
use crate::config::Config;
use crate::op_decoder::{Decoder, Immediate, OpStream, OpcodeHandler};
use crate::opcodes::{Opcode, WasmOpcode};

#[cfg(not(sf_has_simd))]
use self::type_defs::{CompositeType, StorageType};
#[cfg(not(sf_has_simd))]
use crate::value_type::ValueType;
#[cfg(not(sf_has_simd))]
use entities::FunctionType;
use entities::{Data, Element, ElementInit, Function, Global, Memory, Table, Tag};

pub(crate) mod entities;
pub(crate) mod parser;
pub(crate) mod type_context;
pub(crate) mod type_defs;
pub(crate) mod validator;

use crate::error::WasmError;

/// A parsed, validated WebAssembly module, ready for instantiation.
///
/// Validation is independent of the execution engine. Instantiation checks
/// imports and runtime resource limits, but does not validate the code again.
#[derive(Debug)]
pub struct Module {
    pub host_imports: collections::Vec<(String, String, u8, usize)>,
    pub host_exports: collections::Vec<(String, u8, usize)>,
    name: String,
    binary_version: u32,
    pub(crate) types: type_context::TypeContext,
    pub(crate) functions: collections::Vec<Function>,
    pub(crate) tables: collections::Vec<Table>,
    pub(crate) memories: collections::Vec<Memory>,
    pub(crate) globals: collections::Vec<Global>,
    pub(crate) tags: collections::Vec<Tag>,
    pub(crate) elements: collections::Vec<Element>,
    pub(crate) data: collections::Vec<Data>,
    start_func_index: Option<usize>,
    data_count: Option<usize>,
    code_cache: core::cell::RefCell<Option<alloc::vec::Vec<u8>>>,
}

impl Module {
    /// Parse and validate a WebAssembly binary.
    ///
    /// This always performs full validation, including in `no_std` builds.
    /// The input is copied into owned module storage and may be released after
    /// this returns. `name` is a diagnostic label, not an import namespace.
    pub fn new(name: &str, bin: &[u8]) -> Result<Self, WasmError> {
        let module = parser::parse_module(name, bin)?;
        validator::Validator::new(&module).validate()?;
        Ok(module)
    }

    /// [`Self::new`], which validates function bodies on several threads where
    /// that is faster. The further threads need memory for a copy of the module
    /// each, and end before this returns.
    #[cfg(sf_has_std)]
    pub fn new_parallel(name: &str, bin: &[u8]) -> Result<Self, WasmError> {
        let module = parser::parse_module(name, bin)?;
        validator::Validator::new(&module).validate_in_parallel(bin)?;
        Ok(module)
    }

    /// [`Self::new`] for a module that an engine with `config` will run, on
    /// several threads where `config` allows and it is faster.
    #[cfg(sf_has_std)]
    pub(crate) fn new_for(config: &Config, name: &str, bin: &[u8]) -> Result<Self, WasmError> {
        // Every further thread holds a copy of the module.
        let ample_memory = config.get_compiler_ram_budget_bytes() == u32::MAX;
        if !config.get_parallel_compilation() || !ample_memory {
            return Self::new(name, bin);
        }
        Self::new_parallel(name, bin)
    }

    /// Parse a binary whose WebAssembly validity the caller has established.
    ///
    /// Binary decoding and target capability checks still run. This avoids
    /// repeating semantic validation when loading externally validated input;
    /// ordinary callers should use [`Self::new`].
    ///
    /// # Safety
    ///
    /// `bin` must be a valid WebAssembly core module under the proposals
    /// supported by this runtime, including all function bodies, type and index
    /// references, and constant expressions. Validation of another binary,
    /// successful WAT encoding, or successful decoding alone is insufficient.
    /// Passing an invalid module can lead to undefined behavior during later
    /// compilation or execution, even if this constructor returns `Ok`.
    ///
    /// Calling this constructor requires an explicit unsafe block:
    ///
    /// ```compile_fail
    /// sf_nano_core::Module::new_unchecked("empty", b"\0asm\x01\0\0\0").unwrap();
    /// ```
    pub unsafe fn new_unchecked(name: &str, bin: &[u8]) -> Result<Self, WasmError> {
        let module = parser::parse_module(name, bin)?;
        module.ensure_simd_supported()?;
        Ok(module)
    }

    pub(crate) fn ensure_simd_supported(&self) -> Result<(), WasmError> {
        #[cfg(not(sf_has_simd))]
        if self.requires_simd() {
            return Err(WasmError::invalid("SIMD is not supported in this build"));
        }
        Ok(())
    }

    #[cfg(not(sf_has_simd))]
    pub(crate) fn requires_simd(&self) -> bool {
        self.types
            .as_slice()
            .iter()
            .any(|def_type| match &def_type.composite {
                CompositeType::Func(func_type) => function_type_requires_simd(func_type),
                CompositeType::Struct(struct_type) => struct_type
                    .fields
                    .iter()
                    .any(|field| storage_type_requires_simd(&field.storage)),
                CompositeType::Array(array_type) => {
                    storage_type_requires_simd(&array_type.element.storage)
                }
            })
            || self
                .functions
                .iter()
                .any(|func| function_requires_simd(func))
            || self
                .globals
                .iter()
                .any(|global| matches!(global.value_type(), ValueType::V128))
            || self
                .tags
                .iter()
                .any(|tag| function_type_requires_simd(tag.func_type()))
            || self.elements.iter().any(element_requires_simd)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn version(&self) -> u32 {
        self.binary_version
    }

    pub(crate) fn types(&self) -> &type_context::TypeContext {
        &self.types
    }

    pub(crate) fn functions(&self) -> &[Function] {
        &self.functions
    }

    pub(crate) fn memories(&self) -> &[Memory] {
        &self.memories
    }

    pub(crate) fn tables(&self) -> &[Table] {
        &self.tables
    }

    pub(crate) fn globals(&self) -> &[Global] {
        &self.globals
    }

    pub(crate) fn tags(&self) -> &[Tag] {
        &self.tags
    }

    pub(crate) fn elements(&self) -> &[Element] {
        &self.elements
    }

    pub(crate) fn data(&self) -> &[Data] {
        &self.data
    }

    pub(crate) fn start_function_index(&self) -> Option<usize> {
        self.start_func_index
    }

    /// Offer a code image exported by `Instance::code_cache` from an earlier
    /// instantiation of this module. The JIT uses it instead of compiling
    /// when its fingerprint matches this instantiation exactly, and compiles
    /// as usual otherwise.
    ///
    /// The image is machine code and is executed as given. Only pass bytes
    /// from storage that untrusted parties cannot write.
    pub fn set_code_cache(&mut self, image: alloc::vec::Vec<u8>) {
        self.code_cache = core::cell::RefCell::new(Some(image));
    }

    pub(crate) fn take_code_cache(&self) -> Option<alloc::vec::Vec<u8>> {
        self.code_cache.borrow_mut().take()
    }

    pub(crate) fn data_count(&self) -> Option<usize> {
        self.data_count
    }

    /// Functions whose identity may leave direct-call-only code.
    ///
    /// Exactly the module's declared-reference set: function indices found
    /// in element segments, exports, and table/global constant initializers.
    /// A valid module's code-section `ref.func` operands are required to be
    /// a subset of this set, so function bodies are never scanned here; the
    /// validator enforces that requirement with this same set.
    pub(crate) fn escapable_functions(&self) -> Result<collections::Vec<bool>, WasmError> {
        let mut escapable = collections::vec![false; self.functions.len()];

        for (index, function) in self.functions.iter().enumerate() {
            if !function.export_names().is_empty() {
                escapable[index] = true;
            }
        }

        for element in &self.elements {
            match element.get_init() {
                ElementInit::FunctionIndexes(indices) => {
                    for &index in indices {
                        mark_escapable(&mut escapable, index)?;
                    }
                }
                ElementInit::InitExprs { exprs, .. } => {
                    for expr in exprs {
                        scan_ref_funcs(expr, &mut escapable)?;
                    }
                }
            }
        }

        for table in &self.tables {
            if let Some(expr) = table.spec().init_expr() {
                scan_ref_funcs(expr, &mut escapable)?;
            }
        }
        for global in &self.globals {
            if let Some(spec) = global.spec() {
                scan_ref_funcs(spec.init_expr(), &mut escapable)?;
            }
        }

        Ok(escapable)
    }
}

fn mark_escapable(escapable: &mut [bool], index: usize) -> Result<(), WasmError> {
    let slot = escapable
        .get_mut(index)
        .ok_or_else(|| WasmError::invalid("ref.func: function index out of range"))?;
    *slot = true;
    Ok(())
}

struct RefFuncScan<'a> {
    escapable: &'a mut [bool],
}

impl OpcodeHandler for RefFuncScan<'_> {
    fn on_decode_begin(&mut self) -> Result<(), WasmError> {
        Ok(())
    }

    fn on_stream<'x, 'y, 'z>(
        &mut self,
        stream: &mut OpStream<'x, 'y, 'z>,
    ) -> Result<(), WasmError> {
        while let Some(decoded) = stream.next()? {
            if let (WasmOpcode::OP(Opcode::REF_FUNC), Immediate::FunctionIndex(function_index)) =
                (decoded.wasm_op, &decoded.imm)
            {
                mark_escapable(self.escapable, *function_index as usize)?;
            }
        }
        Ok(())
    }

    fn on_decode_end(&mut self) -> Result<(), WasmError> {
        Ok(())
    }
}

fn scan_ref_funcs(code: &[u8], escapable: &mut [bool]) -> Result<(), WasmError> {
    let mut scan = RefFuncScan { escapable };
    let mut decoder = Decoder::new(code);
    decoder.add_handler(&mut scan);
    decoder.decode_function()
}

#[cfg(not(sf_has_simd))]
#[inline]
fn function_type_requires_simd(func_type: &FunctionType) -> bool {
    func_type
        .params()
        .iter()
        .chain(func_type.results().iter())
        .any(|value_type| matches!(value_type, ValueType::V128))
}

#[cfg(not(sf_has_simd))]
#[inline]
fn storage_type_requires_simd(storage: &StorageType) -> bool {
    matches!(storage, StorageType::Val(ValueType::V128))
}

#[cfg(not(sf_has_simd))]
#[inline]
fn function_requires_simd(func: &Function) -> bool {
    function_type_requires_simd(func.func_type())
        || func.spec().is_some_and(|spec| {
            spec.locals()
                .iter()
                .any(|value_type| matches!(value_type, ValueType::V128))
        })
}

#[cfg(not(sf_has_simd))]
#[inline]
fn element_requires_simd(element: &Element) -> bool {
    matches!(
        element.get_init(),
        ElementInit::InitExprs {
            value_type: ValueType::V128,
            ..
        }
    )
}

#[cfg(test)]
mod tests {
    use super::Module;

    #[test]
    fn parser_rejects_simd_value_types() {
        let wasm = wat::parse_str("(module (type (func (param v128))))")
            .expect("wat should encode a module with a v128 parameter");

        #[cfg(not(sf_has_simd))]
        {
            let err = Module::new("simd-types", &wasm)
                .expect_err("non-SIMD builds should reject v128 value types");
            assert_eq!(
                err,
                crate::WasmError::invalid("SIMD is not supported in this build")
            );
        }

        #[cfg(sf_has_simd)]
        {
            Module::new("simd-types", &wasm)
                .expect("SIMD-enabled builds should accept v128 type syntax");
        }
    }
}
