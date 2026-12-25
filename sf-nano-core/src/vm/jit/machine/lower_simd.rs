use crate::{
    error::WasmError,
    opcodes::OpcodeFD,
    vm::{
        jit::machine::machine_ir::{
            MachineInst, MachineInstKind, MachineReg, MachineRegOwner, MachineValue,
        },
        jit::middle::frame::FrameSlot,
    },
};

use super::lower_context::BlockLowerContext;

impl<'a> BlockLowerContext<'a> {
    #[cfg(sf_has_simd)]
    pub(super) fn emit_load_frame_v128(
        &mut self,
        slot: FrameSlot,
        dst: MachineReg,
        owner: MachineRegOwner,
    ) -> Result<(), WasmError> {
        self.emit_machine_inst(MachineInst {
            kind: MachineInstKind::SimdLoad {
                owner,
                opcode: OpcodeFD::V128_LOAD as u32,
                dst,
                addr: self.frame_addr(slot)?,
            },
        });
        Ok(())
    }

    #[cfg(sf_has_simd)]
    pub(super) fn emit_store_frame_v128(
        &mut self,
        slot: FrameSlot,
        src: MachineReg,
    ) -> Result<(), WasmError> {
        self.emit_machine_inst(MachineInst {
            kind: MachineInstKind::SimdStore {
                opcode: OpcodeFD::V128_STORE as u32,
                addr: self.frame_addr(slot)?,
                src: MachineValue::Reg(src),
            },
        });
        Ok(())
    }
}
