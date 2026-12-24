//! Float locals keep their value and type across a table access, which splits
//! the machine block it is in.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

#[test]
fn float_locals_survive_table_accesses() {
    for ty in ["f32", "f64"] {
        let source = format!(
            r#"(module (table 2 funcref) (elem declare func $leaf) (func $leaf)
                (func (export "f") (param {ty} i32) (result {ty}) (local {ty} i32)
                    (local.set 2 ({ty}.mul (local.get 0) ({ty}.const 2)))
                    (loop $again
                        (table.set (local.get 3) (ref.func $leaf))
                        (local.set 2 ({ty}.add (local.get 2) (local.get 0)))
                        (local.set 2 (select (local.get 2) (local.get 0)
                            (i32.eqz (ref.is_null (table.get (local.get 3))))))
                        (local.set 3 (i32.add (local.get 3) (i32.const 1)))
                        (br_if $again (i32.lt_u (local.get 3) (local.get 1))))
                    ({ty}.add (local.get 2) (local.get 0))))"#
        );
        let wasm = wat::parse_str(source).unwrap();
        let value = |x: f64| match ty {
            "f32" => Value::F32(x as f32),
            _ => Value::F64(x),
        };
        for &tier in Tier::ALL {
            let engine = Engine::new(Config::new().tier(tier)).unwrap();
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            let result = instance.invoke("f", &[value(1.5), Value::I32(2)]);
            assert_eq!(result.unwrap(), [value(7.5)], "{tier:?} {ty}");
            assert!(instance.invoke("f", &[value(1.5), Value::I32(3)]).is_err());
        }
    }
}
