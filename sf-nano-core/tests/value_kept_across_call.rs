//! A local kept in a register across a call has a register of its own there.
//! Reusing an equal value that another register holds before the call must not
//! replace it.
use sf_nano_core::{Config, Engine, Instance, Value};

#[test]
fn local_equal_to_an_earlier_constant_survives_a_call() {
    // `memory.fill` leaves its length, 3, in a scratch register just before
    // `$kept` is set to the same number. `$clobber` has too many locals to be
    // inlined, and computes in the scratch registers.
    for (ty, expected) in [("i32", Value::I32(48)), ("i64", Value::I64(48))] {
        let wasm = wat::parse_str(format!(
            r#"(module
                (memory 1)
                (global $seed (mut i32) (i32.const 11))
                (global $sum (mut {ty}) ({ty}.const 0))
                (func $clobber
                  (local i32 i32 i32 i32 i32 i32 i32 i32 i32)
                  (local.set 0 (i32.mul (global.get $seed) (i32.const 7)))
                  (local.set 1 (i32.mul (local.get 0) (global.get $seed)))
                  (local.set 2 (i32.mul (local.get 1) (local.get 0)))
                  (local.set 3 (i32.xor (local.get 2) (local.get 1)))
                  (local.set 4 (i32.xor (local.get 3) (local.get 0)))
                  (global.set $seed (i32.add
                    (i32.add (local.get 4) (local.get 3))
                    (i32.add (local.get 2) (i32.add (local.get 1) (local.get 0))))))
                (func (export "run") (result {ty})
                  (local $kept {ty}) (local $i i32) (local $j i32)
                  (loop $outer
                  (local.set $i (i32.const 0))
                  (loop $again
                    (memory.fill (i32.const 0) (i32.const 0) (i32.const 3))
                    (local.set $kept ({ty}.const 3))
                    (call $clobber)
                    (global.set $sum ({ty}.add (global.get $sum) (local.get $kept)))
                    (local.set $i (i32.add (local.get $i) (i32.const 1)))
                    (br_if $again (i32.lt_u (local.get $i) (i32.const 8))))
                  (local.set $j (i32.add (local.get $j) (i32.const 1)))
                  (br_if $outer (i32.lt_u (local.get $j) (i32.const 2))))
                  (global.get $sum)))"#
        ))
        .unwrap();
        let engine = Engine::new(Config::new()).unwrap();
        let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
        let results = instance.invoke("run", &[]).unwrap();
        assert_eq!(results.as_slice(), &[expected], "{ty}");
    }
}
