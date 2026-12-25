use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// What `table.grow` returns may go straight into a local. The table that
/// grows is still the one named, whichever its position.
#[test]
fn the_named_table_grows_wherever_the_result_goes() {
    const SIZES: [i32; 3] = [10, 20, 30];
    let sizes = "(table.size 0) (table.size 1) (table.size 2)";
    for &tier in Tier::ALL {
        for table in 0..SIZES.len() {
            let grow = format!("(table.grow {table} (ref.null func) (local.get $by))");
            for body in [
                format!("{grow} {sizes}"),
                format!("(local.set $old {grow}) (local.get $old) {sizes}"),
                format!("(local.set $by {grow}) (local.get $by) {sizes}"),
                format!("(drop (local.tee $old {grow})) (local.get $old) {sizes}"),
            ] {
                let wasm = wat::parse_str(format!(
                    r#"(module (table 10 90 funcref) (table 20 90 funcref) (table 30 90 funcref)
                        (func (export "f") (param $by i32) (result i32 i32 i32 i32)
                            (local $old i32) {body}))"#
                ))
                .unwrap();
                let engine = Engine::new(Config::new().tier(tier)).unwrap();
                let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
                let mut expected = SIZES;
                for by in [1, 0, 7] {
                    let old = expected[table];
                    expected[table] += by;
                    let results = instance.invoke("f", &[Value::I32(by)]).unwrap();
                    let wanted = [old, expected[0], expected[1], expected[2]].map(Value::I32);
                    assert_eq!(results.as_slice(), wanted, "{tier:?}: {body}");
                }
            }
        }
    }
}

/// Growing the wrong table would also put a function where its type does not
/// belong, for `call_ref` to call unchecked.
#[test]
fn a_function_does_not_enter_a_table_of_another_type() {
    let wasm = wat::parse_str(
        r#"(module
            (type $one (func (param i32) (result i32)))
            (type $many (func (param i64 i64 i64 i64 i64 i64) (result i64)))
            (table $typed 1 9 (ref null $one)) (table $any 1 9 funcref)
            (func $many (type $many) (local.get 5)) (elem declare func $many)
            (func (export "f") (result i32) (local $old i32)
                (local.set $old (table.grow $any (ref.func $many) (i32.const 1)))
                (call_ref $one (i32.const 7) (table.get $typed (local.get $old)))))"#,
    )
    .unwrap();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        assert!(instance.invoke("f", &[]).is_err(), "{tier:?}");
    }
}
