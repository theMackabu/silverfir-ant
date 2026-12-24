use crate::vm::{
    jit::backend::BackendConfig,
    jit::machine::{
        machine_ir::{
            MachineEdge, MachineFunction, MachineFunctionAbi, MachineModule, MachineParamLoc,
            MachineTerminator,
        },
        peephole,
    },
};

use super::call_abi::collect_preserved_clobbers;

pub(crate) fn optimize_function(
    function: &mut MachineFunction,
    args: &[MachineParamLoc],
    config: BackendConfig,
) {
    peephole::optimize(&mut function.program, args, config);
    // Last, once no pass can turn another load into a register copy.
    peephole::eliminate_unread_frame_stores::eliminate_unread_frame_stores(
        &mut function.program.blocks,
        config.gp_unit_bytes,
        function.holds_no_refs,
    );
    #[cfg(any(debug_assertions, test))]
    function
        .program
        .validate(config)
        .expect("a peephole pass broke the MachineIR");
    // Derive ABI metadata once from final MachineIR. Peepholes may add or
    // remove definitions, so a pre-optimization scan would be both stale and
    // redundant.
    function.preserved_clobbers = collect_preserved_clobbers(&function.program, config);
}

/// Run ISA-agnostic MachineIR optimization passes on every function in a
/// module. This lives in the outer machine layer so `machine_ir/` remains a
/// passive definition package for backend-facing data structures.
pub(crate) fn optimize_module(module: &mut MachineModule, abi: &[MachineFunctionAbi]) {
    let config = module.config;
    for func in &mut module.functions {
        let args = abi
            .get(func.id.0 as usize)
            .filter(|abi| abi.id == func.id)
            .map_or(&[][..], |abi| &abi.param_locs);
        optimize_function(func, args, config);
        // The whole module stays in memory until emission, so give back the
        // slack. A function compiled on its own is emitted and freed at once.
        shrink_machine_function_storage(func);
    }
    module.functions.shrink_to_fit();
    module.consts.shrink_to_fit();
}

fn shrink_machine_function_storage(function: &mut MachineFunction) {
    function.program.fp_reg_init_widths.shrink_to_fit();
    function.program.blocks.shrink_to_fit();
    for block in &mut function.program.blocks {
        block.params.shrink_to_fit();
        block.ops.shrink_to_fit();
        shrink_machine_terminator_storage(&mut block.terminator);
    }
}

fn shrink_machine_terminator_storage(terminator: &mut MachineTerminator) {
    match terminator {
        MachineTerminator::Jump(edge) => shrink_machine_edge_storage(edge),
        MachineTerminator::Branch {
            then_edge,
            else_edge,
            ..
        } => {
            shrink_machine_edge_storage(then_edge);
            shrink_machine_edge_storage(else_edge);
        }
        MachineTerminator::JumpTable { entries, .. } => {
            for edge in entries.iter_mut() {
                shrink_machine_edge_storage(edge);
            }
            entries.shrink_to_fit();
        }
        MachineTerminator::Call { .. }
        | MachineTerminator::TailCall { .. }
        | MachineTerminator::Return
        | MachineTerminator::ReturnScalar { .. }
        | MachineTerminator::Trap { .. } => {}
    }
}

fn shrink_machine_edge_storage(edge: &mut MachineEdge) {
    edge.args.shrink_to_fit();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        collections,
        vm::jit::machine::machine_ir::{
            MachineBlock, MachineBlockId, MachineBlockParam, MachineFuncId, MachineReg,
            MachineResultSrc, MachineReturnValue, MachineStorageType,
        },
    };

    #[test]
    fn optimization_populates_preserved_clobber_metadata() {
        let config = BackendConfig::with_volatility(8, 1, 1, 1, 0, 0, 1, 0, false, 3);
        let preserved = MachineReg(5);
        let mut function = MachineFunction {
            id: MachineFuncId(0),
            program: crate::vm::jit::machine::machine_ir::MachineProgram {
                entry: MachineBlockId(0),
                fp_reg_init_widths: collections::Vec::new(),
                blocks: collections::vec![MachineBlock {
                    id: MachineBlockId(0),
                    params: collections::vec![MachineBlockParam::gp_word(preserved)],
                    ops: collections::Vec::new(),
                    terminator: MachineTerminator::ReturnScalar {
                        value: MachineReturnValue::ScalarGp {
                            src: MachineResultSrc::Reg(preserved),
                            ty: MachineStorageType::GpWord,
                        },
                    },
                }],
            },
            holds_no_refs: false,
            preserved_clobbers: collections::Vec::new(),
        };

        optimize_function(&mut function, &[], config);

        assert_eq!(function.preserved_clobbers.as_slice(), &[preserved]);
    }
}
