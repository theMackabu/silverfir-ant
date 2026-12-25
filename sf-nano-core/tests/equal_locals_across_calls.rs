//! Two locals that hold the same value each keep it across a call.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// The loop makes the planner keep both locals in registers across calls, and
/// the second load of the global becomes a copy of the first.
#[test]
fn locals_loaded_from_one_global_both_survive_a_call() {
    for ty in ["i32", "i64"] {
        let widen = |value: &str| match ty {
            "i32" => format!("(i64.extend_i32_u {value})"),
            _ => value.to_string(),
        };
        let sum = widen(&format!("({ty}.add (local.get $a) (local.get $b))"));
        let result = widen("(local.get $b)");
        let source = format!(
            r#"(module (memory 1) (global $g (mut {ty}) ({ty}.const 11))
                (func $first (param f64 i64) (result f64)
                    (local i64 i64 i64 i64 i64 i64 i64 i64 i64 i64) (local.get 0))
                (func $zero (param f64) (result i32)
                    (local i64 i64 i64 i64 i64 i64 i64 i64 i64 i64) (i32.wrap_i64 (local.get 5)))
                (func (export "f") (param i32 i64) (result i64) (local $b {ty}) (local $a {ty})
                    (local.set $a (global.get $g))
                    (local.set $b (global.get $g))
                    (if (call $zero (f64.const 0.5))
                        (then (loop $again
                            (drop (call $first (f64.const 1) {sum}))
                            (local.set $b ({ty}.load offset=12 (i32.const 32)))
                            (local.set $a ({ty}.const 1))
                            (br_if $again (i32.const 1))))
                        (else (drop (call $zero (call $first (f64.const 1) (i64.const 0))))))
                    {result}))"#
        );
        let wasm = wat::parse_str(source).unwrap();
        for &tier in Tier::ALL {
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            let result = instance.invoke("f", &[Value::I32(0), Value::I64(0)]);
            assert_eq!(result.unwrap(), [Value::I64(11)], "{tier:?} {ty}");
        }
    }
}
