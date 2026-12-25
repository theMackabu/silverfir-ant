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

/// A handler in the same function reads locals set before the throw, both the
/// ones the throwing path wrote last and the ones it left alone.
#[test]
fn a_handler_reads_the_locals_set_before_the_throw() {
    let wasm = wat::parse_str(
        r#"(module (tag $t (param i32))
            (func (export "f") (param $x i32) (result i32)
                (local $a i32) (local $f f64) (local $kept i64)
                (local.set $a (i32.const 40))
                (local.set $f (f64.const 2))
                (local.set $kept (i64.const 1000))
                (block $caught (result i32)
                    (try_table (catch $t $caught)
                        (if (local.get $x) (then
                            (local.set $a (i32.const 100))
                            (local.set $f (f64.const 8))
                            (throw $t (local.get $x)))))
                    (local.set $kept (i64.const 0))
                    (i32.const 0))
                (i32.add (local.get $a))
                (i32.add (i32.trunc_f64_s (local.get $f)))
                (i32.add (i32.wrap_i64 (local.get $kept)))))"#,
    )
    .unwrap();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        for (x, expected) in [(0, 42), (5, 1113)] {
            let result = instance.invoke("f", &[Value::I32(x)]).unwrap();
            assert_eq!(result, [Value::I32(expected)], "{tier:?} {x}");
        }
    }
}
