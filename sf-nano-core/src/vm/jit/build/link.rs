//! Placing compiled functions in the code buffer and handing them to a module.
//!
//! [`Linker`] copies or keeps each function's text at its aligned address and
//! resolves the calls between functions. The result, [`LinkedCode`], is the
//! same whether the text was just compiled or came out of a code cache, and
//! [`LinkedCode::install`] is the one place where it becomes callable.

use tracked_alloc::rc::Rc;

use crate::{
    collections,
    error::WasmError,
    vm::{
        jit::arch,
        jit::arch::common::{
            helpers::page_align_function,
            types::{DirectCallPatch, DirectCallPatchSite, FunctionArtifact},
        },
        jit::backend::BackendConfig,
        jit::code_cache,
        jit::entities::ModuleInst,
        jit::machine::machine_ir::{MachineFuncId, MachineModuleAbi},
        jit::runtime::{
            code::{CompiledNativeModule, NativeCode, NativeCodeCache, NativeRootEntry},
            code_buf::CodeBuffer,
            dispatch_view::{NativeLocalCallInfo32, NativeLocalCallInfo64},
            host_stack::HostStackRatio,
        },
    },
};

/// Where one function landed in the code buffer.
#[derive(Clone, Debug)]
pub(super) struct LinkedFunction {
    pub entry: NativeRootEntry,
    pub internal_entry_addr: usize,
    pub text_len: usize,
    pub host_stack: HostStackRatio,
    #[cfg(sf_has_guard_pages)]
    pub body_local_error_addr: usize,
    #[cfg(sf_jitdump)]
    pub debug_regions: collections::Vec<crate::vm::jit::arch::common::types::DebugRegion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingPatch {
    function_base: usize,
    patch: DirectCallPatch,
}

/// Where the next function may start, before its size is known.
#[derive(Clone, Copy)]
pub(super) struct FunctionStart {
    stream_base: usize,
    pub scratch_base: usize,
}

/// Links functions, in index order, into one code buffer.
pub(super) struct Linker {
    pub executable: CodeBuffer,
    functions: collections::Vec<Option<LinkedFunction>>,
    /// Calls to functions not linked yet, by callee.
    pending_patches: collections::Vec<collections::Vec<PendingPatch>>,
    /// Every absolute address in the text, for the code cache to rebase.
    sites: collections::Vec<(usize, u8)>,
}

impl Linker {
    pub(super) fn new(module: &ModuleInst) -> Result<Self, WasmError> {
        let mut executable = CodeBuffer::new(module.config()).map_err(WasmError::internal)?;
        executable.begin_write();
        executable.reset();
        Ok(Self {
            executable,
            functions: collections::vec![None; module.functions.len()],
            pending_patches: collections::vec![collections::Vec::new(); module.functions.len()],
            sites: collections::Vec::new(),
        })
    }

    /// Pad to where a function compiled straight into the buffer begins.
    pub(super) fn start_function(&mut self) -> FunctionStart {
        let stream_base = self.executable.len();
        let scratch_base = page_align_function(stream_base, 0);
        let initial_padding = scratch_base.saturating_sub(stream_base);
        if initial_padding > 0 {
            arch::dispatch_emit_nop_padding(&mut self.executable, initial_padding);
        }
        FunctionStart {
            stream_base,
            scratch_base,
        }
    }

    /// Move a function to its final address, patch the calls it makes and
    /// those that were waiting for it.
    pub(super) fn link(
        &mut self,
        func_idx: usize,
        start: FunctionStart,
        artifact: FunctionArtifact,
    ) -> Result<(), WasmError> {
        let Self {
            executable,
            functions,
            pending_patches,
            sites,
        } = self;
        let FunctionArtifact {
            mut text,
            local_ptr_patches,
            direct_call_patches,
            #[cfg(sf_has_guard_pages)]
            body_local_error_offset,
            internal_entry_offset,
            host_stack,
            #[cfg(sf_jitdump)]
            debug_regions,
            #[cfg(all(sf_has_debug_regions, not(sf_jitdump)))]
                debug_regions: _,
        } = artifact;
        let text_len = text.len();
        let addr_sites = text.take_addr_sites();
        let function_base = if let Some(text) = text.into_owned() {
            let function_base = page_align_function(start.stream_base, text_len);
            let extra_padding = function_base.saturating_sub(executable.len());
            if extra_padding > 0 {
                arch::dispatch_emit_nop_padding(executable, extra_padding);
            }
            executable.emit_bytes(&text);
            function_base
        } else {
            let function_base = page_align_function(start.stream_base, text_len);
            let extra_padding = function_base.saturating_sub(start.scratch_base);
            if extra_padding > 0 {
                executable.move_region(
                    start.scratch_base,
                    start.scratch_base + extra_padding,
                    text_len,
                );
                executable.set_len(start.scratch_base);
                arch::dispatch_emit_nop_padding(executable, extra_padding);
                executable.set_len(function_base + text_len);
            }
            function_base
        };

        // Bail before any patch address is formed: past this point offsets are
        // turned into pointers inside the arena, which is only sound while
        // every emit above actually landed.
        if executable.exhausted() {
            return Err(crate::vm::jit::code_arena_exhausted());
        }

        sites.extend(
            addr_sites
                .iter()
                .map(|&offset| (function_base + offset as usize, code_cache::SITE_MOV64)),
        );
        sites.extend(
            local_ptr_patches
                .iter()
                .map(|patch| (function_base + patch.literal_offset, code_cache::SITE_LIT64)),
        );
        #[cfg(sf_backend_arm64)]
        sites.extend(direct_call_patches.iter().map(|patch| match patch.site {
            DirectCallPatchSite::Arm64Bl {
                fallback_literal_offset,
                ..
            }
            | DirectCallPatchSite::Arm64B {
                fallback_literal_offset,
                ..
            } => (
                function_base + fallback_literal_offset,
                code_cache::SITE_LIT64,
            ),
        }));

        for patch in &local_ptr_patches {
            let target_addr =
                unsafe { executable.as_ptr().add(function_base + patch.target_offset) } as usize;
            #[cfg(sf_arm32_isa_thumb)]
            let target_addr = arch::arm32::thumb_interworking_bit(target_addr);
            patch_code_buffer_word(
                executable,
                function_base + patch.literal_offset,
                target_addr,
            );
        }

        let internal_entry_addr = unsafe {
            executable
                .as_ptr()
                .add(function_base + internal_entry_offset)
        } as usize;
        #[cfg(sf_arm32_isa_thumb)]
        let internal_entry_addr = arch::arm32::thumb_interworking_bit(internal_entry_addr);
        for patch in &direct_call_patches {
            let callee_idx = patch.callee.0 as usize;
            if callee_idx == func_idx {
                patch_direct_call_code_buffer(
                    executable,
                    function_base,
                    patch,
                    internal_entry_addr,
                )?;
                continue;
            }
            if let Some(summary) = functions.get(callee_idx).and_then(|slot| slot.as_ref()) {
                patch_direct_call_code_buffer(
                    executable,
                    function_base,
                    patch,
                    summary.internal_entry_addr,
                )?;
            } else {
                let pending = pending_patches.get_mut(callee_idx).ok_or_else(|| {
                    WasmError::internal("direct callee patch list is out of range")
                })?;
                pending.push(PendingPatch {
                    function_base,
                    patch: *patch,
                });
            }
        }

        let entry = unsafe { executable.fn_ptr::<NativeRootEntry>(function_base) };
        #[cfg(sf_arm32_isa_thumb)]
        let entry: NativeRootEntry = unsafe {
            core::mem::transmute::<usize, NativeRootEntry>(arch::arm32::thumb_interworking_bit(
                entry as usize,
            ))
        };
        functions[func_idx] = Some(LinkedFunction {
            entry,
            internal_entry_addr,
            text_len,
            host_stack,
            #[cfg(sf_has_guard_pages)]
            body_local_error_addr: unsafe {
                executable.ptr(function_base + body_local_error_offset)
            } as usize,
            #[cfg(sf_jitdump)]
            debug_regions,
        });

        let pending = core::mem::take(
            pending_patches
                .get_mut(func_idx)
                .ok_or_else(|| WasmError::internal("pending direct patch list is out of range"))?,
        );
        for patch in pending {
            patch_direct_call_code_buffer(
                executable,
                patch.function_base,
                &patch.patch,
                internal_entry_addr,
            )?;
        }
        Ok(())
    }

    /// Append the call-info table and make the code executable.
    pub(super) fn finish(
        self,
        backend: BackendConfig,
        abi: &MachineModuleAbi,
    ) -> Result<LinkedCode, WasmError> {
        let Self {
            mut executable,
            functions,
            pending_patches,
            sites,
        } = self;
        if pending_patches.iter().any(|patches| !patches.is_empty()) {
            return Err(WasmError::internal(
                "native streaming compile finished with unresolved direct-call patches",
            ));
        }
        let info_table_offset = executable.len();
        executable.emit_bytes(&function_info_bytes(backend, abi, &functions));
        if executable.exhausted() {
            return Err(crate::vm::jit::code_arena_exhausted());
        }
        let text_len = executable.len();
        executable.finish_write(0, text_len);
        Ok(LinkedCode {
            executable,
            text_len,
            info_table_offset,
            functions,
            sites,
        })
    }
}

/// A module's finished code, not yet reachable from its functions.
pub(super) struct LinkedCode {
    pub executable: CodeBuffer,
    /// Everything written, the call-info table included.
    pub text_len: usize,
    pub info_table_offset: usize,
    pub functions: collections::Vec<Option<LinkedFunction>>,
    pub sites: collections::Vec<(usize, u8)>,
}

impl LinkedCode {
    /// Bytes of function text, without padding and tables.
    pub(super) fn function_bytes(&self) -> usize {
        let functions = self.functions.iter().flatten();
        functions.map(|function| function.text_len).sum()
    }

    /// Give the code to `module`: from here on its functions run natively.
    pub(super) fn install(
        self,
        module: &ModuleInst,
        compiled: CompiledNativeModule,
    ) -> Result<(), WasmError> {
        #[cfg(sf_has_guard_pages)]
        {
            let functions = self.functions.iter().flatten();
            let ranges: collections::Vec<_> = functions
                .map(|function| {
                    (
                        function.entry as usize,
                        function.entry as usize + function.text_len,
                        function.body_local_error_addr,
                    )
                })
                .collect();
            crate::vm::jit::runtime::trap_signal::register_jit_ranges(&ranges);
        }
        let info_table = unsafe { self.executable.as_ptr().add(self.info_table_offset) };

        // Install this buffer as the module's persistent native buffer. Going
        // through `native_code_buffer()` instead would allocate a second one,
        // and MCU targets serve them from a fixed executable arena.
        module
            .install_native_code_buffer(self.executable)
            .map_err(WasmError::internal)?;
        let compiled = Rc::new(compiled);
        let ratios = self.functions.iter().flatten();
        compiled.publish(info_table, ratios.map(|function| function.host_stack));
        attach_code(module, &compiled, |func_idx| {
            Some(self.functions.get(func_idx)?.as_ref()?.entry)
        });
        Ok(())
    }

    #[cfg(sf_jitdump)]
    pub(super) fn record_jitdump(&self, module: &ModuleInst) {
        let module_name = &module.name;
        for (func_idx, function) in self.functions.iter().enumerate() {
            let Some(function) = function else {
                continue;
            };
            let func_base = function.entry as *const u8;
            for region in &function.debug_regions {
                if region.len > 0 {
                    let region_start = unsafe { func_base.add(region.offset) };
                    let code_bytes =
                        unsafe { core::slice::from_raw_parts(region_start, region.len) };
                    let symbol = tracked_alloc::format!(
                        "jit::{}::func{}::{}",
                        module_name,
                        func_idx,
                        region.label
                    );
                    crate::vm::jit::debug::jitdump::record_function(
                        region_start,
                        code_bytes,
                        &symbol,
                    );
                }
            }
        }
    }
}

/// Point every local function of `module` at its native entry.
pub(super) fn attach_code(
    module: &ModuleInst,
    compiled: &Rc<CompiledNativeModule>,
    entry: impl Fn(usize) -> Option<NativeRootEntry>,
) {
    for (func_idx, func) in module.functions.iter().enumerate() {
        let Some(spec) = func.spec() else {
            continue;
        };
        let code = NativeCode::new(Rc::clone(compiled), MachineFuncId(func_idx as u32))
            .with_entry(entry(func_idx));
        spec.set_native_code(code, NativeCodeCache::compiled());
    }
}

/// The table the call paths read each function's entry and frame size from.
pub(super) fn function_info_bytes(
    backend: BackendConfig,
    abi: &MachineModuleAbi,
    functions: &[Option<LinkedFunction>],
) -> collections::Vec<u8> {
    if backend.gp_unit_bytes == 8 {
        let mut bytes = collections::Vec::with_capacity(
            abi.functions.len() * core::mem::size_of::<NativeLocalCallInfo64>(),
        );
        for (func_idx, runtime) in abi.functions.iter().enumerate() {
            let info = NativeLocalCallInfo64 {
                entry: functions
                    .get(func_idx)
                    .and_then(|slot| {
                        slot.as_ref()
                            .map(|summary| summary.internal_entry_addr as u64)
                    })
                    .unwrap_or(0),
                total_frame_bytes: u64::from(runtime.total_frame_slots) * 8,
                frame_prefix_slots: u64::from(runtime.frame_prefix_slots),
            };
            bytes.extend_from_slice(&info.entry.to_le_bytes());
            bytes.extend_from_slice(&info.total_frame_bytes.to_le_bytes());
            bytes.extend_from_slice(&info.frame_prefix_slots.to_le_bytes());
        }
        return bytes;
    }

    let mut bytes = collections::Vec::with_capacity(
        abi.functions.len() * core::mem::size_of::<NativeLocalCallInfo32>(),
    );
    for (func_idx, runtime) in abi.functions.iter().enumerate() {
        let info = NativeLocalCallInfo32 {
            entry: functions
                .get(func_idx)
                .and_then(|slot| {
                    slot.as_ref()
                        .map(|summary| summary.internal_entry_addr as u32)
                })
                .unwrap_or(0),
            total_frame_bytes: u32::from(runtime.total_frame_slots) * 8,
            frame_prefix_slots: u32::from(runtime.frame_prefix_slots),
        };
        bytes.extend_from_slice(&info.entry.to_le_bytes());
        bytes.extend_from_slice(&info.total_frame_bytes.to_le_bytes());
        bytes.extend_from_slice(&info.frame_prefix_slots.to_le_bytes());
    }
    bytes
}

/// Patch a call target into the code buffer using this ISA's address encoding.
fn patch_code_buffer_word(executable: &mut CodeBuffer, code_offset: usize, value: usize) {
    #[cfg(sf_backend_riscv32)]
    {
        executable.patch_u32(code_offset, value as u32);
    }
    #[cfg(any(sf_backend_arm64, sf_backend_riscv64, sf_backend_x64))]
    {
        executable.patch_u64(code_offset, value as u64);
    }
    #[cfg(any(sf_backend_armv7a, sf_backend_thumbm))]
    {
        crate::vm::jit::arch::arm32::compile::patch_movw_movt_code_buffer(
            executable,
            code_offset,
            value as u32,
        );
    }
}

fn patch_direct_call_code_buffer(
    executable: &mut CodeBuffer,
    function_base: usize,
    patch: &DirectCallPatch,
    callee_addr: usize,
) -> Result<(), WasmError> {
    match patch.site {
        #[cfg(not(any(sf_backend_arm64, sf_backend_x64)))]
        DirectCallPatchSite::AddressLiteral { offset } => {
            let code_offset = function_base
                .checked_add(offset)
                .ok_or_else(|| WasmError::internal("direct-call patch offset overflow"))?;
            patch_code_buffer_word(executable, code_offset, callee_addr);
            Ok(())
        }
        #[cfg(sf_backend_x64)]
        DirectCallPatchSite::X64Rel32 { rel32_offset } => {
            let code_offset = function_base
                .checked_add(rel32_offset)
                .ok_or_else(|| WasmError::internal("direct-call patch offset overflow"))?;
            let next_inst_addr = (executable.as_ptr() as usize)
                .checked_add(code_offset)
                .and_then(|addr| addr.checked_add(4))
                .ok_or_else(|| WasmError::internal("direct-call patch address overflow"))?;
            let rel = (callee_addr as i64) - (next_inst_addr as i64);
            let rel32 = i32::try_from(rel).map_err(|_| {
                WasmError::internal("x86_64 direct-call target is out of rel32 range")
            })?;
            executable.patch_u32(code_offset, rel32 as u32);
            Ok(())
        }
        #[cfg(sf_backend_arm64)]
        DirectCallPatchSite::Arm64Bl {
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
        } => patch_arm64_direct_branch_code_buffer(
            executable,
            function_base,
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
            callee_addr,
            true,
        ),
        #[cfg(sf_backend_arm64)]
        DirectCallPatchSite::Arm64B {
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
        } => patch_arm64_direct_branch_code_buffer(
            executable,
            function_base,
            inst_offset,
            fallback_veneer_offset,
            fallback_literal_offset,
            callee_addr,
            false,
        ),
    }
}

#[cfg(sf_backend_arm64)]
fn patch_arm64_direct_branch_code_buffer(
    executable: &mut CodeBuffer,
    function_base: usize,
    inst_offset: usize,
    fallback_veneer_offset: usize,
    fallback_literal_offset: usize,
    callee_addr: usize,
    link: bool,
) -> Result<(), WasmError> {
    let fallback_literal_code_offset = function_base
        .checked_add(fallback_literal_offset)
        .ok_or_else(|| WasmError::internal("arm64 fallback literal offset overflow"))?;
    executable.patch_u64(fallback_literal_code_offset, callee_addr as u64);

    let inst_code_offset = function_base
        .checked_add(inst_offset)
        .ok_or_else(|| WasmError::internal("arm64 direct branch offset overflow"))?;
    let inst_addr = unsafe { executable.as_ptr().add(inst_code_offset) } as usize;
    let fallback_code_offset = function_base
        .checked_add(fallback_veneer_offset)
        .ok_or_else(|| WasmError::internal("arm64 fallback veneer offset overflow"))?;
    let fallback_addr = unsafe { executable.as_ptr().add(fallback_code_offset) } as usize;
    let target = if arm64_branch_delta_words(inst_addr, callee_addr).is_ok() {
        callee_addr
    } else {
        fallback_addr
    };
    let delta_words = arm64_branch_delta_words(inst_addr, target)?;
    let encoded = if link {
        arch::arm64::enc::bl(delta_words)
    } else {
        arch::arm64::enc::b(delta_words)
    };
    executable.patch_u32(inst_code_offset, encoded);
    Ok(())
}

#[cfg(sf_backend_arm64)]
fn arm64_branch_delta_words(from_addr: usize, to_addr: usize) -> Result<i32, WasmError> {
    let delta_bytes = to_addr as isize - from_addr as isize;
    if delta_bytes & 0b11 != 0 {
        return Err(WasmError::internal(
            "arm64 direct branch target is unaligned",
        ));
    }
    let delta_words = delta_bytes / 4;
    const IMM26_WORD_MIN: isize = -(1 << 25);
    const IMM26_WORD_MAX: isize = (1 << 25) - 1;
    if !(IMM26_WORD_MIN..=IMM26_WORD_MAX).contains(&delta_words) {
        return Err(WasmError::internal(
            "arm64 direct-call veneer is out of range",
        ));
    }
    Ok(delta_words as i32)
}
