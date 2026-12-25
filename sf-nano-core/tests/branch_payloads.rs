//! Values carried by a branch reach the target, and reach only the target.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

fn check(name: &str, source: &str, cases: &[(i32, i32)]) -> Vec<String> {
    let wasm = wat::parse_str(source).unwrap();
    let mut wrong = Vec::new();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = match Instance::new(&engine, &wasm, &[]) {
            Ok(instance) => instance,
            Err(err) => {
                wrong.push(format!("{tier:?} {name}: {err:?}"));
                continue;
            }
        };
        for &(arg, expected) in cases {
            let result = instance.invoke("f", &[Value::I32(arg)]);
            if result
                .as_ref()
                .ok()
                .map(|r| r[..] == [Value::I32(expected)])
                != Some(true)
            {
                wrong.push(format!(
                    "{tier:?} {name}({arg}): {result:?}, not {expected}"
                ));
            }
        }
    }
    wrong
}

#[test]
fn branch_payloads_arrive_intact() {
    let mut wrong = Vec::new();
    // The join wants one result in the frame and the other in a register.
    wrong.extend(check(
        "br_if to a half-spilled join",
        r#"(module (func (export "f") (param i32) (result i32)
            (block (result i32 i32)
                (i32.const 1) (i32.const 2) (br_if 0 (local.get 0))
                (block (result i32) (i32.const 40)) (i32.add))
            (i32.add (i32.mul (i32.const 100))) ))"#
            .replace(
                "(i32.add (i32.mul (i32.const 100)))",
                "(i32.const 100) (i32.mul) (i32.add)",
            )
            .as_str(),
        &[(0, 4201), (1, 201)],
    ));
    // Both targets take their values from the frame, one slot apart.
    wrong.extend(check(
        "br_table to joins at different depths",
        r#"(module (func (export "f") (param i32) (result i32)
            (block $outer (result i32 i32)
                (i32.const 100)
                (block $inner (result i32 i32)
                    (i32.const 1) (i32.const 2) (local.get 0) (br_table $inner $outer $inner))
                (i32.add) (i32.add) (return))
            (i32.const 10) (i32.mul) (i32.add)))"#,
        &[(0, 103), (1, 21), (2, 103)],
    ));
    // The value below the payload is still needed when the branch is not taken.
    wrong.extend(check(
        "br_on_null past a value the fallthrough keeps",
        r#"(module (table 1 funcref) (elem (i32.const 0) $leaf) (func $leaf)
            (table $t 2 funcref) (elem (table $t) (i32.const 1) func $leaf)
            (func (export "f") (param i32) (result i32)
                (block $out (result i32)
                    (i32.const 100) (i32.const 5)
                    (table.get $t (local.get 0)) (br_on_null $out)
                    (drop) (i32.add) (return))
                (i32.const 1000) (i32.add)))"#,
        &[(0, 1005), (1, 105)],
    ));
    wrong.extend(check(
        "br_if past a value the fallthrough keeps",
        r#"(module (func (export "f") (param i32) (result i32)
            (block $out (result i32)
                (i32.const 100) (i32.const 5) (br_if $out (local.get 0))
                (i32.add) (return))
            (i32.const 1000) (i32.add)))"#,
        &[(0, 105), (1, 1005)],
    ));
    assert!(wrong.is_empty(), "{wrong:#?}");
}
