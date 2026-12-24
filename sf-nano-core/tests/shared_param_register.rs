//! Reads of one parameter share its register until something else needs it.
//! After the parameter is overwritten, the first of those reads to die must
//! not hand the register on while another read still holds the old value.
use sf_nano_core::{Config, Engine, Instance, Value};

/// Runs `body` on parameter 0, which it leaves on the stack unchanged, and
/// returns what it left. The call cannot be inlined, so the parameter is not
/// worth caching and lives in its ABI register until it is overwritten.
fn run(ty: &str, body: &str, argument: Value) -> Value {
    let wasm = wat::parse_str(format!(
        r#"(module
            (memory 1)
            (func $spin (param i32)
              (if (local.get 0) (then
                (call $spin (i32.sub (local.get 0) (i32.const 1)))
                (call $spin (i32.const 0)))))
            (func (export "run") (param {ty}) (local $left {ty})
              {body}
              (local.set $left)
              (call $spin (i32.const 2))
              ({ty}.store (i32.const 0) (local.get $left)))
            (func (export "left") (result {ty}) ({ty}.load (i32.const 0))))"#
    ))
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    instance.invoke("run", &[argument]).unwrap();
    instance.invoke("left", &[]).unwrap()[0].clone()
}

#[test]
fn a_read_survives_the_death_of_another_read_of_the_same_param() {
    for (ty, old) in [
        ("i32", Value::I32(77)),
        ("i64", Value::I64(0x7654_3210_ffff_eeee)),
        ("f32", Value::F32(77.5)),
        ("f64", Value::F64(77.25)),
    ] {
        let compare = if ty.starts_with('i') { "gt_s" } else { "gt" };
        for consume in [
            // The compare takes over the register of the read it consumes.
            format!("(i32.store (i32.const 8) ({ty}.{compare}))"),
            format!("({ty}.store (i32.const 8) ({ty}.sub))"),
        ] {
            let consume = consume
                .replace(
                    &format!("({ty}.{compare})"),
                    &format!("({ty}.{compare} (local.get 0) (local.tee 0 ({ty}.const 3)))"),
                )
                .replace(
                    &format!("({ty}.sub)"),
                    &format!("({ty}.sub (local.get 0) (local.tee 0 ({ty}.const 3)))"),
                );
            let body = format!("(local.get 0) {consume}");
            assert_eq!(run(ty, &body, old.clone()), old, "{body}");
        }
        // The old value crosses to both arms of the branch it decides.
        let body = format!(
            r#"(local.get 0)
               ({ty}.{compare} (local.get 0) (local.tee 0 ({ty}.const 3)))
               (if (param {ty}) (result {ty}) (then) (else))"#
        );
        assert_eq!(run(ty, &body, old.clone()), old, "{body}");
    }
}
