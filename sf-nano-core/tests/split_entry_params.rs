//! Parameters survive an entry block that calls a helper and then splits.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

#[test]
fn params_survive_a_helper_call_before_a_table_access() {
    let wasm = wat::parse_str(
        r#"(module (memory 1) (table 2 funcref) (elem declare func $leaf) (func $leaf)
            (func (export "f") (param i64 f64 f32 i32) (result i64)
                (memory.copy (i32.const 0) (i32.const 8) (i32.const 67))
                (table.set (i32.const 1) (ref.func $leaf))
                (if (i32.eqz (local.get 3)) (then (return (i64.const -1))))
                (i64.add
                    (local.get 0)
                    (i64.add
                        (i64.trunc_f64_s (local.get 1))
                        (i64.trunc_f32_s (local.get 2))))))"#,
    )
    .unwrap();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let args = [
            Value::I64(1000),
            Value::F64(200.0),
            Value::F32(30.0),
            Value::I32(7),
        ];
        assert_eq!(
            instance.invoke("f", &args).unwrap(),
            [Value::I64(1230)],
            "{tier:?}"
        );
    }
}
