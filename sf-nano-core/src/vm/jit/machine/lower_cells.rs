//! Cached local management -- explicit drop / save helpers.

use crate::{
    error::WasmError,
    vm::{
        jit::machine::machine_ir::{
            InitLocal, MachineAddr, MachineBlockParam, MachineInst, MachineInstKind,
            MachineLoadExtension, MachineMemWidth, MachineRegOwner, MachineStorageType,
            MachineValue,
        },
        jit::middle::frame::FrameSlot,
    },
};

use super::{
    lower_context::{BlockLowerContext, BoundCachedCell, ValueRegs},
    lower_module::slot_offset_bytes,
    lower_regalloc::{canonical_cached_cell_mem_width, machine_block_params_for_value},
};

/// What becomes of the live caches at a compiled local call.
#[derive(Default)]
pub(super) struct CachedCellsAtCall {
    /// Registers of the caches that stay in their lanes.
    pub success_args: crate::collections::Vec<MachineValue>,
    pub continuation_params: crate::collections::Vec<MachineBlockParam>,
    /// Caches to load again where the call returns.
    pub reload: crate::collections::Vec<usize>,
}

impl<'a> BlockLowerContext<'a> {
    /// Save only cached locals that have been written since the last save.
    pub(super) fn emit_save_dirty_cached_cells(&mut self) -> Result<(), WasmError> {
        for index in 0..self.cached_cells().len() {
            if !self.is_cache_live(index) {
                continue;
            }
            if !self.is_cache_dirty(index) {
                continue;
            }
            let cached = self.bound_cached_cell(index).ok_or_else(|| {
                WasmError::internal("cached local binding missing during cache save")
            })?;
            self.emit_save_bound_cached_cell(&cached)?;
        }
        self.clear_cache_dirty();
        self.clear_cache_live();
        Ok(())
    }

    /// Save the dirty vector cells and keep them cached.
    #[cfg(sf_has_simd)]
    pub(super) fn save_dirty_vector_cells(&mut self) -> Result<(), WasmError> {
        for index in 0..self.cached_cells().len() {
            if !self.is_cache_live(index) || !self.is_cache_dirty(index) {
                continue;
            }
            let cached = self.bound_cached_cell(index).ok_or_else(|| {
                WasmError::internal("cached local binding missing during vector save")
            })?;
            if cached.ty == MachineStorageType::V128 {
                self.emit_save_bound_cached_cell(&cached)?;
                self.set_cache_dirty(index, false);
            }
        }
        Ok(())
    }

    /// Prepare cached locals for a compiled local call. The plan nominates
    /// non-ref caches to survive the call. One in a preserved lane continues
    /// there on the success edge; a dirty one is published first, so the frame
    /// is authoritative at the safepoint.
    ///
    /// Lane assignment places nominated caches in preserved lanes first, but
    /// short-lived values may have filled those lanes when the cache was
    /// loaded. A nominated cache in a volatile lane is dropped here and must be
    /// loaded again after the call.
    pub(super) fn prepare_cached_cells_for_local_call(
        &mut self,
    ) -> Result<CachedCellsAtCall, WasmError> {
        let mut at_call = CachedCellsAtCall::default();

        for index in 0..self.cached_cells().len() {
            if !self.is_cache_live(index) {
                continue;
            }
            let cached = self.bound_cached_cell(index).ok_or_else(|| {
                WasmError::internal("cached local binding missing during local-call cache prep")
            })?;
            let survives = self.plan_carries_cached_cell_across_local_call(index, &cached);
            if survives && self.cached_cell_regs_are_preserved(&cached) {
                if self.is_cache_dirty(index) {
                    self.emit_save_bound_cached_cell(&cached)?;
                    self.set_cache_dirty(index, false);
                }
                at_call
                    .success_args
                    .extend(cached_cell_success_args(&cached));
                at_call
                    .continuation_params
                    .extend(cached_cell_continuation_params(&cached));
                continue;
            }
            if survives {
                at_call.reload.push(index);
            }
            if self.is_cache_dirty(index) {
                self.emit_save_bound_cached_cell(&cached)?;
            }
            self.set_cache_live(index, false);
            self.set_cache_has_value(index, false);
            self.set_cache_dirty(index, false);
            self.clear_cache_binding(index);
        }

        Ok(at_call)
    }

    /// Frees one GP lane before a direct call by saving a cache that the call
    /// drops anyway.
    pub(super) fn drop_cell_the_call_discards(&mut self) -> Result<(), WasmError> {
        for index in 0..self.cached_cells().len() {
            let Some(cached) = self.bound_cached_cell(index) else {
                continue;
            };
            if self.is_cache_live(index)
                && !self.is_fp_reg(cached.reg)
                && !self.plan_carries_cached_cell_across_local_call(index, &cached)
            {
                return self.emit_drop_cached_cell(index);
            }
        }
        Ok(())
    }

    /// Loads the caches a call dropped although the plan keeps them resident.
    pub(super) fn reload_cached_cells(&mut self, indices: &[usize]) -> Result<(), WasmError> {
        for &index in indices {
            let cached = self.cached_cells()[index];
            self.ensure_cached_cell_loaded(cached.cell, index, cached.ty)?;
        }
        Ok(())
    }

    pub(super) fn emit_drop_cached_cell(&mut self, index: usize) -> Result<(), WasmError> {
        if !self.is_cache_live(index) {
            return Ok(());
        }
        let cached = self
            .bound_cached_cell(index)
            .ok_or_else(|| WasmError::internal("cached local binding missing during cache drop"))?;
        self.materialize_cache_aliases(cached.reg, &[])?;
        if let Some(hi_reg) = cached.hi_reg {
            self.materialize_cache_aliases(hi_reg, &[])?;
        }
        if self.is_cache_dirty(index) {
            self.emit_save_bound_cached_cell(&cached)?;
        }
        self.set_cache_live(index, false);
        self.set_cache_has_value(index, false);
        self.set_cache_dirty(index, false);
        self.clear_cache_binding(index);
        Ok(())
    }

    pub(super) fn evict_cached_cells_in_gp_regs(
        &mut self,
        regs: &[crate::vm::jit::machine::machine_ir::MachineReg],
    ) -> Result<(), WasmError> {
        for index in 0..self.cached_cells().len() {
            if !self.is_cache_live(index) {
                continue;
            }
            let Some(cached) = self.bound_cached_cell(index) else {
                continue;
            };
            if regs.contains(&cached.reg)
                || cached
                    .hi_reg
                    .map(|reg| regs.contains(&reg))
                    .unwrap_or(false)
            {
                self.emit_drop_cached_cell(index)?;
            }
        }
        Ok(())
    }

    /// Store the default of the listed locals into the function's own frame.
    /// Used at the entry block to satisfy the wasm contract for non-param
    /// locals that may be read before being written. Locals not in `locals`
    /// are guaranteed to be written before any read, so they need
    /// no explicit init store.
    pub(super) fn emit_init_locals(&mut self, locals: &[InitLocal]) -> Result<(), WasmError> {
        if locals.is_empty() {
            return Ok(());
        }
        let base = self.frame_base_reg();
        let gp_reg_width = self.gp_reg_width();
        for local in locals {
            let slot = FrameSlot(local.slot);
            let default = match local.is_ref {
                true => MachineValue::Imm64(self.gp_word_max_imm()),
                false => MachineValue::Imm64(0),
            };
            let base_offset = slot_offset_bytes(slot)?;
            if gp_reg_width == 4 {
                // 32-bit target: two 4-byte stores per i64-sized slot.
                self.emit_machine_inst(MachineInst {
                    kind: MachineInstKind::Store {
                        ty: MachineStorageType::GpWord,
                        addr: MachineAddr {
                            base,
                            offset: base_offset,
                        },
                        width: MachineMemWidth::U32,
                        src: default,
                    },
                });
                let hi_offset = base_offset
                    .checked_add(4)
                    .ok_or_else(|| WasmError::internal("frame slot zero-init offset overflow"))?;
                self.emit_machine_inst(MachineInst {
                    kind: MachineInstKind::Store {
                        ty: MachineStorageType::GpWord,
                        addr: MachineAddr {
                            base,
                            offset: hi_offset,
                        },
                        width: MachineMemWidth::U32,
                        src: MachineValue::Imm64(0),
                    },
                });
            } else {
                self.emit_machine_inst(MachineInst {
                    kind: MachineInstKind::Store {
                        ty: MachineStorageType::GpI64,
                        addr: MachineAddr {
                            base,
                            offset: base_offset,
                        },
                        width: MachineMemWidth::U64,
                        src: default,
                    },
                });
            }
        }
        Ok(())
    }

    pub(super) fn emit_reload_mem0_cache_regs(&mut self) {
        self.emit_machine_inst(MachineInst {
            kind: MachineInstKind::Load {
                owner: MachineRegOwner::LinearValue,
                ty: MachineStorageType::GpWord,
                dst: self.regfile().mem0_base(),
                addr: self.runtime_addr(self.runtime_abi_layout().context.mem0_base_offset),
                width: self.gp_word_mem_width(),
                extension: MachineLoadExtension::None,
            },
        });
        self.emit_machine_inst(MachineInst {
            kind: MachineInstKind::Load {
                owner: MachineRegOwner::LinearValue,
                ty: MachineStorageType::GpWord,
                dst: self.regfile().mem0_size(),
                addr: self.runtime_addr(self.runtime_abi_layout().context.mem0_size_offset),
                width: self.gp_word_mem_width(),
                extension: MachineLoadExtension::None,
            },
        });
    }

    fn plan_carries_cached_cell_across_local_call(
        &self,
        index: usize,
        cached: &BoundCachedCell,
    ) -> bool {
        self.cache_has_value(index)
            && self.prefers_preserved_cache_binding(index)
            && !cached.value_ty.is_ref()
    }

    fn cached_cell_regs_are_preserved(&self, cached: &BoundCachedCell) -> bool {
        self.regfile().is_preserved_dynamic_reg(cached.reg)
            && cached
                .hi_reg
                .map(|reg| self.regfile().is_preserved_dynamic_reg(reg))
                .unwrap_or(true)
    }

    fn emit_save_bound_cached_cell(&mut self, cached: &BoundCachedCell) -> Result<(), WasmError> {
        if matches!(cached.ty, MachineStorageType::GpI64) {
            let ops = self.i64_ops();
            ops.emit_save_cached_i64(self, cached)?;
            return Ok(());
        }
        #[cfg(sf_has_simd)]
        if matches!(cached.ty, MachineStorageType::V128) {
            self.emit_store_frame_v128(cached.home, cached.reg)?;
            return Ok(());
        }
        self.emit_machine_inst(MachineInst {
            kind: MachineInstKind::Store {
                ty: cached.ty,
                addr: self.frame_addr(cached.home)?,
                width: canonical_cached_cell_mem_width(cached.ty),
                src: MachineValue::Reg(cached.reg),
            },
        });
        Ok(())
    }
}

fn cached_cell_success_args(cached: &BoundCachedCell) -> crate::collections::Vec<MachineValue> {
    let mut args = crate::collections::Vec::with_capacity(1 + usize::from(cached.hi_reg.is_some()));
    args.push(MachineValue::Reg(cached.reg));
    if let Some(hi_reg) = cached.hi_reg {
        args.push(MachineValue::Reg(hi_reg));
    }
    args
}

fn cached_cell_continuation_params(
    cached: &BoundCachedCell,
) -> crate::collections::Vec<MachineBlockParam> {
    machine_block_params_for_value(
        ValueRegs {
            lo: cached.reg,
            hi: cached.hi_reg,
        },
        cached.ty,
    )
    .into_iter()
    .map(|param| param.with_owner(MachineRegOwner::CachedCell))
    .collect()
}
