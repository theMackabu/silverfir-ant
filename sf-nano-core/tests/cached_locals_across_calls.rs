//! Locals the JIT keeps in callee-saved registers across direct calls.
#![cfg(all(sf_jit, sf_interp))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// `$a` and `$b` are worth keeping in callee-saved registers across `$mix`.
/// The indirect call empties the registers. `stacked` constants then fill them
/// before `$a` is loaded again, so `$a` can find every callee-saved register
/// taken and still be live at the direct call. The two inner blocks are part of
/// the shape that gets there.
fn module(stacked: usize) -> Vec<u8> {
    let constants = (0..stacked)
        .map(|n| format!("(i32.const {})\n", 3 * n + 46))
        .collect::<String>();
    // `$mix` replaces the last seven of the `stacked + 6` values before it.
    let fold = "i32.add\n".repeat(stacked - 1);
    wat::parse_str(format!(
        r#"(module
            (memory 1)
            (data (i32.const 0) "\01\02\03\04\05\06\07\08\09\0a\0b\0c\0d\0e\0f\10")
            (type $seven (func (param i32 i32 i32 i32 i32 i32 i32) (result i32)))
            (table 1 funcref)
            (elem (i32.const 0) $mix)
            (func $mix (type $seven)
                (local.get 0)
                (i32.add (i32.mul (i32.const 3)) (local.get 1))
                (i32.add (i32.mul (i32.const 3)) (local.get 2))
                (i32.add (i32.mul (i32.const 3)) (local.get 3))
                (i32.add (i32.mul (i32.const 3)) (local.get 4))
                (i32.add (i32.mul (i32.const 3)) (local.get 5))
                (i32.add (i32.mul (i32.const 3)) (local.get 6)))
            (func (export "run") (result i32)
                (local $a i32) (local $b i32) (local $n i32) (local $m i32)
                (local.set $a (i32.const 2))
                (local.set $b (i32.const 6))
                (local.set $n (i32.const 0))
                (loop $outer
                    (local.set $m (i32.const 0))
                    (loop $inner
                        (call_indirect (type $seven)
                            (i32.const 7) (i32.const 10) (i32.const 13) (i32.const 16)
                            (block (result i32) (i32.const 19))
                            (local.get $a) (i32.const 22) (i32.const 0))
                        (i32.const 25)
                        (i32.load8_s (local.get $b))
                        {constants}
                        (block (result i32) (i32.const 37))
                        (i32.const 40)
                        (i32.load16_s (local.get $a))
                        call $mix
                        {fold}
                        (local.set $b (i32.and (i32.const 7)))
                        (br_if $inner (i32.ne
                            (local.tee $m (i32.add (local.get $m) (i32.const 2)))
                            (i32.const 4))))
                    (local.set $n (i32.add (local.get $n) (i32.const 1)))
                    (br_if $outer (i32.lt_s (local.get $n) (i32.const 3))))
                (i32.add (i32.mul (local.get $b) (i32.const 8)) (local.get $a))))"#
    ))
    .expect("valid module")
}

fn run(tier: Tier, wasm: &[u8]) -> Vec<Value> {
    let engine = Engine::new(Config::new().tier(tier)).expect("engine");
    let mut instance = Instance::new(&engine, wasm, &[]).expect("instance");
    instance.invoke("run", &[]).expect("run")
}

#[test]
fn locals_survive_calls_whatever_the_register_pressure() {
    for stacked in 1..10 {
        let wasm = module(stacked);
        assert_eq!(
            run(Tier::Jit, &wasm),
            run(Tier::Interp, &wasm),
            "{stacked} stacked constants"
        );
    }
}
