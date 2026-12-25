//! A local first written on only one path must read as zero on the other,
//! whatever `try_table` scopes come before the branch.
use sf_nano_core::{Config, Engine, Instance, Tier, Value};

#[test]
fn locals_skipped_after_try_table_read_as_zero() {
    // `dirty` leaves nonzero locals in the frame memory the next call reuses:
    // they are live across a call that cannot be inlined.
    let mut source = String::from(
        r#"(module
            (tag $skip)
            (table 1 funcref) (elem (i32.const 0) $leaf)
            (func $leaf)
            (func (export "dirty") (param i32) (result i32)
                (local i32 i32 i32 i32 i32 i32 i32 i32)"#,
    );
    for local in 1..=8 {
        source.push_str(&format!(
            "(local.set {local} (i32.add (local.get 0) (i32.const {local})))"
        ));
    }
    source.push_str("(call_indirect (i32.const 0)) (local.get 1)");
    for local in 2..=8 {
        source.push_str(&format!("(i32.add (local.get {local}))"));
    }
    source.push(')');

    let skips = [
        ("branch", "(br_if $out (local.get 0))"),
        (
            "throw",
            "(try_table (catch $skip $out) (if (local.get 0) (then (throw $skip))))",
        ),
    ];
    for (name, skip) in skips {
        for scopes in 0..=3 {
            source.push_str(&format!(
                r#"(func (export "{name}{scopes}") (param i32) (result i32) (local i32)
                    (block $out {} {skip} (local.set 1 (i32.const 7)))
                    (local.get 1))"#,
                "(try_table)".repeat(scopes)
            ));
        }
    }
    source.push(')');

    let wasm = wat::parse_str(source).unwrap();
    let mut wrong = Vec::new();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        for (name, _) in skips {
            for scopes in 0..=3 {
                for (skipped, expected) in [(1, 0), (0, 7)] {
                    instance.invoke("dirty", &[Value::I32(100)]).unwrap();
                    let function = format!("{name}{scopes}");
                    let result = instance.invoke(&function, &[Value::I32(skipped)]).unwrap();
                    if result != [Value::I32(expected)] {
                        wrong.push((tier, function, skipped, result));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}
