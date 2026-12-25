//! Host functions may return any number of results, however they are called.
use sf_nano_core::value_type::ValueType;
use sf_nano_core::{
    Config, Engine, FunctionType, Import, Instance, Module, RuntimeWorld, Tier, Value,
};

/// The value of result `i`, in one of the four numeric types.
fn result(i: usize) -> Value {
    match i % 4 {
        0 => Value::I32(i as i32),
        1 => Value::I64(-(i as i64)),
        2 => Value::F32(i as f32 + 0.5),
        _ => Value::F64(-(i as f64)),
    }
}

fn wat(count: usize) -> String {
    let types: String = (0..count)
        .map(|i| ["i32 ", "i64 ", "f32 ", "f64 "][i % 4])
        .collect();
    let locals = |from: usize| -> String {
        (0..count)
            .map(|i| format!("(local.set {} ) ", from + count - 1 - i))
            .collect()
    };
    let loads = |from: usize| -> String {
        (0..count)
            .map(|i| format!("(local.get {}) ", from + i))
            .collect()
    };
    format!(
        r#"(module
            (type $many (func (param i32) (result {types})))
            (import "host" "many" (func $many (type $many)))
            (table funcref (elem $many))
            (export "itself" (func $many))
            (func (export "direct") (type $many) (call $many (local.get 0)))
            (func (export "indirect") (type $many)
                (call_indirect (type $many) (local.get 0) (i32.const 0)))
            (func (export "tail") (type $many) (return_call $many (local.get 0)))
            (func (export "kept") (type $many) (local {types})
                (call $many (local.get 0)) {sets} {gets}))"#,
        sets = locals(1),
        gets = loads(1),
    )
}

#[test]
fn host_functions_return_as_many_results_as_they_declare() {
    for count in [1, 8, 9, 100, 1000] {
        let wasm = wat::parse_str(wat(count)).unwrap();
        let types = (0..count)
            .map(|i| {
                [
                    ValueType::I32,
                    ValueType::I64,
                    ValueType::F32,
                    ValueType::F64,
                ][i % 4]
            })
            .collect::<Vec<_>>();
        let expected: Vec<Value> = (0..count).map(result).collect();
        for &tier in Tier::ALL {
            let host = Import::func_typed(
                "host",
                "many",
                move |_, args, results| {
                    assert_eq!(args, [Value::I32(7)]);
                    assert_eq!(results.len(), count);
                    for (i, slot) in results.iter_mut().enumerate() {
                        *slot = result(i);
                    }
                    Ok(())
                },
                FunctionType::new(vec![ValueType::I32], types.clone()),
            );
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[host]).unwrap();
            for how in ["direct", "indirect", "tail", "kept", "itself"] {
                let got = instance.invoke(how, &[Value::I32(7)]);
                assert_eq!(got.as_deref(), Ok(&expected[..]), "{tier:?} {count} {how}");
            }
        }
    }
}

#[test]
fn so_do_functions_of_another_instance() {
    for count in [9, 1000] {
        let types: String = (0..count)
            .map(|i| ["i32 ", "i64 ", "f32 ", "f64 "][i % 4])
            .collect();
        let values: String = (0..count)
            .map(|i| match result(i) {
                Value::I32(x) => format!("(i32.const {x}) "),
                Value::I64(x) => format!("(i64.const {x}) "),
                Value::F32(x) => format!("(f32.const {x}) "),
                Value::F64(x) => format!("(f64.const {x}) "),
                _ => unreachable!(),
            })
            .collect();
        let module = |body: String| {
            let wasm = wat::parse_str(format!(
                "(module (type $many (func (result {types}))) {body})"
            ));
            Module::new("guest", &wasm.unwrap()).unwrap()
        };
        let expected: Vec<Value> = (0..count).map(result).collect();
        for &tier in Tier::ALL {
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            let mut world = RuntimeWorld::new();
            let provider = module(format!(r#"(func (export "many") (type $many) {values})"#));
            let provider = world.instantiate(&engine, provider, &[]).unwrap();
            let export = world.instance(provider).unwrap().get_export("many");
            let import = Import::new("other", "many", export.unwrap().unwrap());
            let user = r#"(import "other" "many" (func $many (type $many)))
                (func (export "call") (type $many) (call $many))"#;
            let user = world
                .instantiate(&engine, module(user.into()), &[import])
                .unwrap();
            let got = world.invoke(user, "call", &[]);
            assert_eq!(got.as_deref(), Ok(&expected[..]), "{tier:?} {count}");
        }
    }
}
