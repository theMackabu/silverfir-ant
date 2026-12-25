//! Moving a module's linked code into and out of a code cache image.

use crate::{
    collections,
    error::WasmError,
    vm::{
        jit::backend::BackendConfig,
        jit::code_cache::{
            encode_site, site_len, CacheImage, CachedFunction, Fingerprint, ParsedImage,
            RelocTarget,
        },
        jit::entities::ModuleInst,
        jit::machine::machine_ir::MachineModuleAbi,
        jit::runtime::{
            code::{AlignedConstData, CompiledNativeModule, NativeRootEntry},
            code_buf::CodeBuffer,
        },
    },
};

use super::{
    blank_module_abi,
    link::{function_info_bytes, LinkedCode, LinkedFunction},
};

/// Install a code image in place of compiling. Returns `false`, leaving the
/// module untouched, when the image does not describe this instantiation.
pub(super) fn load(
    backend: BackendConfig,
    module: &ModuleInst,
    blob: &[u8],
    fingerprint: &Fingerprint,
) -> Result<bool, WasmError> {
    let Some(image) = ParsedImage::parse(blob, fingerprint) else {
        return Ok(false);
    };
    if image.functions.len() != module.functions.len()
        || image
            .functions
            .iter()
            .zip(&module.functions)
            .any(|(cached, function)| cached.is_some() != function.spec().is_some())
    {
        return Ok(false);
    }

    let mut executable = CodeBuffer::new(module.config()).map_err(WasmError::internal)?;
    if image.text.len() > executable.capacity() {
        return Ok(false);
    }
    executable.begin_write();
    executable.reset();
    executable.emit_bytes(image.text);
    if executable.exhausted() {
        return Ok(false);
    }
    let base = executable.as_ptr() as usize;

    let aligned_consts: collections::Vec<AlignedConstData> = image
        .consts
        .iter()
        .map(|bytes| AlignedConstData::from_le_words(bytes))
        .collect();
    for (offset, kind, target) in image.relocs() {
        let value = match target {
            Some(RelocTarget::Code(target)) => base + target,
            Some(RelocTarget::Const { index, offset }) => {
                aligned_consts[index].as_ptr() as usize + offset
            }
            Some(RelocTarget::Host(index)) => match ParsedImage::host_address(index) {
                Some(address) => address,
                None => return Ok(false),
            },
            None => return Ok(false),
        };
        let Some(bytes) = encode_site(image.text, offset, kind, value as u64) else {
            return Ok(false);
        };
        for (index, chunk) in bytes[..site_len(kind)].chunks_exact(4).enumerate() {
            executable.patch_u32(
                offset + index * 4,
                u32::from_le_bytes(chunk.try_into().unwrap()),
            );
        }
    }

    let mut abi = blank_module_abi(module);
    let mut functions: collections::Vec<Option<LinkedFunction>> =
        collections::vec![None; module.functions.len()];
    for (index, cached) in image.functions.iter().enumerate() {
        let Some(cached) = cached else {
            continue;
        };
        abi.functions[index].total_frame_slots = cached.total_frame_slots;
        abi.functions[index].frame_prefix_slots = cached.frame_prefix_slots;
        functions[index] = Some(LinkedFunction {
            entry: unsafe { executable.fn_ptr::<NativeRootEntry>(cached.base) },
            internal_entry_addr: base + cached.internal_entry,
            text_len: cached.text_len,
            host_stack: cached.host_stack,
            #[cfg(sf_has_guard_pages)]
            body_local_error_addr: base + cached.error_offset,
            #[cfg(sf_jitdump)]
            debug_regions: collections::Vec::new(),
        });
    }

    let written_len = executable.len();
    executable.set_len(image.info_table_offset);
    executable.emit_bytes(&function_info_bytes(backend, &abi, &functions));
    executable.set_len(written_len);
    executable.finish_write(0, written_len);

    LinkedCode {
        executable,
        text_len: written_len,
        info_table_offset: image.info_table_offset,
        functions,
        sites: collections::Vec::new(),
    }
    .install(
        module,
        CompiledNativeModule::from_streamed(backend, abi, aligned_consts),
    )?;
    Ok(true)
}

/// Describe freshly linked code so that a later process can load it.
pub(super) fn export(
    linked: &mut LinkedCode,
    abi: &MachineModuleAbi,
    fingerprint: Fingerprint,
) -> CacheImage {
    let base = linked.executable.as_ptr() as usize;
    let functions = linked.functions.iter().zip(&abi.functions);
    let functions = functions
        .map(|(function, abi)| {
            let function = function.as_ref()?;
            let function_base = function.entry as usize - base;
            Some(CachedFunction {
                base: function_base,
                internal_entry: function.internal_entry_addr - base,
                text_len: function.text_len,
                #[cfg(sf_has_guard_pages)]
                error_offset: function.body_local_error_addr - base,
                #[cfg(not(sf_has_guard_pages))]
                error_offset: function_base,
                total_frame_slots: abi.total_frame_slots,
                frame_prefix_slots: abi.frame_prefix_slots,
                host_stack: function.host_stack,
            })
        })
        .collect();
    CacheImage {
        fingerprint,
        text_len: linked.text_len,
        info_table_offset: linked.info_table_offset,
        functions,
        sites: core::mem::take(&mut linked.sites),
    }
}
