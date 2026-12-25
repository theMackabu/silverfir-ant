use tracked_alloc::rc::Rc;
#[cfg(any(sf_ir_dump, sf_jitdump))]
use tracked_alloc::string::String;

use super::ensure_module_compiled;
use crate::collections;
use crate::{
    module::{
        entities::FunctionSpec,
        type_context::TypeContext,
        type_defs::{CompositeType, DefType, FunctionType},
    },
    utils::limits::Limits,
    value_type::ValueType,
    vm::{
        jit::entities::FunctionInst, jit::entities::ModuleInst,
        jit::instance::tests::store as test_store,
    },
};

fn func_def(
    params: collections::Vec<ValueType>,
    results: collections::Vec<ValueType>,
) -> Rc<DefType> {
    Rc::new(DefType {
        composite: CompositeType::Func(Rc::new(FunctionType::new(params, results))),
        supertypes: collections::vec![],
        is_final: true,
        rec_group: None,
    })
}

#[test]
fn semantic_call_expansion_precedes_both_frame_plans() {
    use crate::vm::jit::wasm::semantic_ir::SemanticOpKind;
    for budget in [u32::MAX, 65_536] {
        let mut module = ModuleInst::new(
            crate::config::Config::new().compiler_ram_budget_bytes(budget),
            #[cfg(any(sf_ir_dump, sf_jitdump))]
            String::from("inline-test"),
            TypeContext::new(collections::vec![func_def(
                collections::vec![ValueType::I32],
                collections::vec![ValueType::I32],
            )]),
        );
        let ty = Rc::new(FunctionType::new(
            collections::vec![ValueType::I32],
            collections::vec![ValueType::I32],
        ));
        for (index, code) in [
            &[0x20, 0x00, 0x41, 0x01, 0x6a, 0x0b][..],
            &[0x20, 0x00, 0x10, 0x00, 0x0b][..],
        ]
        .into_iter()
        .enumerate()
        {
            let mut spec = FunctionSpec::new(Rc::clone(&ty), index as u32);
            spec.set_code(code.into());
            module.functions.push(FunctionInst::Local {
                spec,
                type_index: 0,
            });
        }
        let store = test_store(module);
        let module = store.module();
        let decode_facts = super::DecodeFacts::new(&store);
        let raw = super::decode_function_semantic_raw(&decode_facts, decode_facts.body(1).unwrap())
            .unwrap();
        assert!(raw
            .ops
            .iter()
            .any(|op| matches!(op.kind, SemanticOpKind::CallDirect { .. })));
        let backend = crate::vm::jit::arch::backend_config();
        let mut pair_backend = backend;
        pair_backend.gp_unit_bytes = 4;
        assert_eq!(
            super::decode_function_semantic(module.config(), &decode_facts, 1, pair_backend)
                .unwrap(),
            raw
        );
        let semantic =
            super::decode_function_semantic(module.config(), &decode_facts, 1, backend).unwrap();
        if backend.gp_unit_bytes == 8 && budget == u32::MAX {
            assert_eq!(semantic.local_count, 2);
            assert!(!semantic
                .ops
                .iter()
                .any(|op| matches!(op.kind, SemanticOpKind::CallDirect { .. })));
        } else {
            assert_eq!(semantic, raw);
        }
        semantic.validate().unwrap();
        let is_local_func = super::local_function_flags(module);
        let inputs = super::CompileInputs {
            backend,
            config: module.config(),
            decode_facts: &decode_facts,
            is_local_func: &is_local_func,
            table_dispatch_modes: module.table_dispatch_modes(),
            self_absolute_range: store.self_absolute_range(),
            #[cfg(sf_has_guard_pages)]
            use_guard_pages: false,
            #[cfg(sf_has_guard_pages)]
            use_stack_guard_pages: false,
        };
        let mut abi = super::blank_module_abi(module);
        super::build_static_summaries(module, &inputs, &mut abi).unwrap();
        let prepared = crate::vm::jit::middle::prepare_function(
            crate::vm::jit::middle::PrepareInput {
                config: backend,
                function_index: Some(1),
            },
            crate::vm::jit::middle::ModuleFacts {
                is_local_func: &is_local_func,
            },
            semantic,
        )
        .unwrap();
        assert_eq!(
            abi.functions[1].total_frame_slots,
            prepared.frame.total_slots()
        );
    }
}

#[test]
fn compiles_all_local_functions_once() {
    let types = TypeContext::new(collections::vec![
        func_def(collections::vec![], collections::vec![]),
        func_def(collections::vec![ValueType::I32], collections::vec![]),
    ]);
    let mut module = ModuleInst::new(
        crate::config::Config::new(),
        #[cfg(any(sf_ir_dump, sf_jitdump))]
        String::from("m"),
        types,
    );
    let mut spec0 = FunctionSpec::new(
        Rc::new(FunctionType::new(collections::vec![], collections::vec![])),
        0,
    );
    spec0.set_code((&[0x0b][..]).into());
    let mut spec1 = FunctionSpec::new(
        Rc::new(FunctionType::new(
            collections::vec![ValueType::I32],
            collections::vec![],
        )),
        1,
    );
    spec1.set_code((&[0x20, 0x00, 0x1a, 0x0b][..]).into());
    module.functions.push(FunctionInst::Local {
        spec: spec0,
        type_index: 0,
    });
    module.functions.push(FunctionInst::Local {
        spec: spec1,
        type_index: 1,
    });
    let store = test_store(module);

    ensure_module_compiled(&store).expect("native compile should succeed");

    let first = store.module().functions[0]
        .spec()
        .and_then(|spec| spec.get_native_code())
        .expect("first native code");
    let second = store.module().functions[1]
        .spec()
        .and_then(|spec| spec.get_native_code())
        .expect("second native code");

    assert!(Rc::ptr_eq(first.compiled_rc(), second.compiled_rc()));
    assert_eq!(first.func_id().0, 0);
    assert_eq!(second.func_id().0, 1);
}

#[test]
fn compiles_function_with_f64_local() {
    // (func (param f64) (result f64) (local.get 0))
    // Bytecode: local.get 0, end
    let types = TypeContext::new(collections::vec![func_def(
        collections::vec![ValueType::F64],
        collections::vec![ValueType::F64],
    )]);
    let mut module = ModuleInst::new(
        crate::config::Config::new(),
        #[cfg(any(sf_ir_dump, sf_jitdump))]
        String::from("m"),
        types,
    );
    let mut spec = FunctionSpec::new(
        Rc::new(FunctionType::new(
            collections::vec![ValueType::F64],
            collections::vec![ValueType::F64],
        )),
        0,
    );
    spec.set_code((&[0x20, 0x00, 0x0b][..]).into());
    module.functions.push(FunctionInst::Local {
        spec,
        type_index: 0,
    });
    let store = test_store(module);

    ensure_module_compiled(&store).expect("f64 local function should compile");
}

#[test]
fn compiles_function_with_f32_local_and_add() {
    // (func (param f32 f32) (result f32) (f32.add (local.get 0) (local.get 1)))
    // Bytecode: local.get 0, local.get 1, f32.add, end
    let types = TypeContext::new(collections::vec![func_def(
        collections::vec![ValueType::F32, ValueType::F32],
        collections::vec![ValueType::F32],
    )]);
    let mut module = ModuleInst::new(
        crate::config::Config::new(),
        #[cfg(any(sf_ir_dump, sf_jitdump))]
        String::from("m"),
        types,
    );
    let mut spec = FunctionSpec::new(
        Rc::new(FunctionType::new(
            collections::vec![ValueType::F32, ValueType::F32],
            collections::vec![ValueType::F32],
        )),
        0,
    );
    spec.set_code((&[0x20, 0x00, 0x20, 0x01, 0x92, 0x0b][..]).into());
    module.functions.push(FunctionInst::Local {
        spec,
        type_index: 0,
    });
    let store = test_store(module);

    ensure_module_compiled(&store).expect("f32 add function should compile");
}

#[test]
fn compiles_function_with_f32_local_in_if() {
    // (func (param f32) (param i32) (result f32)
    //   (if (result f32) (local.get 1)
    //     (then (local.get 0))
    //     (else (f32.const 0))
    //   ))
    // Bytecode:
    //   local.get 1     ;; 0x20 0x01
    //   if (result f32)  ;; 0x04 0x7d
    //   local.get 0     ;; 0x20 0x00
    //   else             ;; 0x05
    //   f32.const 0     ;; 0x43 0x00 0x00 0x00 0x00
    //   end              ;; 0x0b
    //   end              ;; 0x0b
    let types = TypeContext::new(collections::vec![func_def(
        collections::vec![ValueType::F32, ValueType::I32],
        collections::vec![ValueType::F32],
    )]);
    let mut module = ModuleInst::new(
        crate::config::Config::new(),
        #[cfg(any(sf_ir_dump, sf_jitdump))]
        String::from("m"),
        types,
    );
    let mut spec = FunctionSpec::new(
        Rc::new(FunctionType::new(
            collections::vec![ValueType::F32, ValueType::I32],
            collections::vec![ValueType::F32],
        )),
        0,
    );
    spec.set_code(
        (&[
            0x20, 0x01, // local.get 1
            0x04, 0x7d, // if (result f32)
            0x20, 0x00, // local.get 0
            0x05, // else
            0x43, 0x00, 0x00, 0x00, 0x00, // f32.const 0
            0x0b, // end
            0x0b, // end (function)
        ][..])
            .into(),
    );
    module.functions.push(FunctionInst::Local {
        spec,
        type_index: 0,
    });
    let store = test_store(module);

    ensure_module_compiled(&store).expect("f32 if/else function should compile");
}

#[test]
fn compiles_f32_kahan_sum_style_loop() {
    // Reduced from `float_exprs.wast` `f32.kahan_sum`.
    //
    // The important shape is:
    // - three F32 locals
    // - nested `local.tee` on F32 values
    // - a loop backedge guarded by `br_if`
    // - a live F32 value carried through the block right up to the
    //   terminator
    //
    // The backend must know the width of that value at the terminator.
    let ty = Rc::new(FunctionType::new(
        collections::vec![ValueType::I32, ValueType::I32],
        collections::vec![ValueType::F32],
    ));
    let types = TypeContext::new(collections::vec![func_def(
        collections::vec![ValueType::I32, ValueType::I32],
        collections::vec![ValueType::F32],
    )]);
    let mut module = ModuleInst::new(
        crate::config::Config::new(),
        #[cfg(any(sf_ir_dump, sf_jitdump))]
        String::from("m"),
        types,
    );
    let mut spec = FunctionSpec::new(Rc::clone(&ty), 0);
    spec.set_locals(collections::vec![
        ValueType::F32,
        ValueType::F32,
        ValueType::F32
    ]);
    spec.set_code(
        (&[
            0x02, 0x40, // block
            0x03, 0x40, // loop
            0x20, 0x00, // local.get 0
            0x2a, 0x02, 0x00, // f32.load align=2 offset=0
            0x20, 0x04, // local.get 4
            0x93, // f32.sub
            0x22, 0x04, // local.tee 4
            0x20, 0x03, // local.get 3
            0x92, // f32.add
            0x22, 0x02, // local.tee 2
            0x20, 0x03, // local.get 3
            0x93, // f32.sub
            0x20, 0x04, // local.get 4
            0x93, // f32.sub
            0x21, 0x04, // local.set 4
            0x20, 0x00, // local.get 0
            0x41, 0x04, // i32.const 4
            0x6a, // i32.add
            0x21, 0x00, // local.set 0
            0x20, 0x02, // local.get 2
            0x21, 0x03, // local.set 3
            0x20, 0x01, // local.get 1
            0x41, 0x7f, // i32.const -1
            0x6a, // i32.add
            0x22, 0x01, // local.tee 1
            0x0d, 0x00, // br_if 0
            0x0b, // end loop
            0x0b, // end block
            0x20, 0x02, // local.get 2
            0x0b, // end
        ][..])
            .into(),
    );
    module.functions.push(FunctionInst::Local {
        spec,
        type_index: 0,
    });
    module.memories.push(
        crate::vm::jit::test_support::heap_memory(
            &crate::config::Config::new(),
            Limits::new(1, Some(1)).unwrap(),
        )
        .expect("test memory within runtime limits"),
    );
    let store = test_store(module);

    ensure_module_compiled(&store).expect("f32 kahan-style loop should compile");
}
