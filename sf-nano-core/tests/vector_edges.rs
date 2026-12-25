//! Vectors around control flow and calls, and mixed-width floats that change
//! registers between blocks.
#![cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

fn run(body: &str, args: &[Value]) -> Vec<Value> {
    let wasm = wat::parse_str(format!("(module (memory 1) {body})")).unwrap();
    // The interpreter has no SIMD, so expected values are written out.
    let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    instance.invoke("run", args).unwrap()
}

#[test]
fn a_vector_local_survives_an_if_that_produces_a_vector() {
    let body = r#"(func (export "run") (param i32) (result i64 i64)
        (local $kept v128) (local $made v128)
        (local.set $kept (v128.const i64x2 7 8))
        (local.set $made (if (result v128) (local.get 0)
            (then (v128.const i64x2 100 200))
            (else (v128.const i64x2 300 400))))
        (i64.add (i64x2.extract_lane 0 (local.get $made)) (i64x2.extract_lane 0 (local.get $kept)))
        (i64.add (i64x2.extract_lane 1 (local.get $made)) (i64x2.extract_lane 1 (local.get $kept))))"#;
    assert_eq!(
        run(body, &[Value::I32(1)]),
        [Value::I64(107), Value::I64(208)]
    );
    assert_eq!(
        run(body, &[Value::I32(0)]),
        [Value::I64(307), Value::I64(408)]
    );
}

/// Every turn swaps two vectors, which needs a whole scratch register.
#[test]
fn a_loop_swaps_two_vectors() {
    let body = r#"(func (export "run") (param $n i32) (result i64 i64 i64 i64)
        (local $a v128) (local $b v128) (local $t v128)
        (local.set $a (v128.const i64x2 1 2)) (local.set $b (v128.const i64x2 3 4))
        (loop $l
            (local.set $t (local.get $a))
            (local.set $a (local.get $b))
            (local.set $b (local.get $t))
            (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        (i64x2.extract_lane 0 (local.get $a)) (i64x2.extract_lane 1 (local.get $a))
        (i64x2.extract_lane 0 (local.get $b)) (i64x2.extract_lane 1 (local.get $b)))"#;
    let lanes = |lanes: [i64; 4]| lanes.map(Value::I64);
    assert_eq!(run(body, &[Value::I32(3)]), lanes([3, 4, 1, 2]));
    assert_eq!(run(body, &[Value::I32(4)]), lanes([1, 2, 3, 4]));
}

/// Values of all three widths trade places on one edge. A value saved at the
/// width of the one replacing it would lose its upper part.
#[test]
fn values_of_different_widths_rotate_through_block_parameters() {
    let body = r#"(func (export "run") (param $n i32) (result i64 i64 f64 f32)
        (local $v v128) (local $d f64) (local $s f32)
        (local.set $v (v128.const i64x2 11 22))
        (local.set $d (f64.const 1.1)) (local.set $s (f32.const 2.5))
        (loop $l
            (block $out (result v128 f64 f32)
                (if (result f32 f64 v128) (i32.and (local.get $n) (i32.const 1))
                    (then (local.get $s) (local.get $d) (local.get $v))
                    (else (f32.add (local.get $s) (f32.const 1)) (f64.add (local.get $d) (f64.const 1))
                        (i64x2.add (local.get $v) (v128.const i64x2 1 1))))
                (local.set $v) (local.set $d) (local.set $s)
                (local.get $v) (local.get $d) (local.get $s))
            (local.set $s) (local.set $d) (local.set $v)
            (br_if $l (local.tee $n (i32.sub (local.get $n) (i32.const 1)))))
        (i64x2.extract_lane 0 (local.get $v)) (i64x2.extract_lane 1 (local.get $v))
        (local.get $d) (local.get $s))"#;
    assert_eq!(
        run(body, &[Value::I32(4)]),
        [
            Value::I64(13),
            Value::I64(24),
            Value::F64(3.1),
            Value::F32(4.5)
        ]
    );
}

/// `$t` is written before every read, so nothing asks for its initial value.
/// It is still loaded from the frame ahead of the branch, where an earlier
/// call may have left anything.
#[test]
fn an_unwritten_vector_local_may_be_loaded_early() {
    let body = r#"
        (func $dirty (param i64 i64 i64 i64 i64 i64 i64 i64) (result i64)
            (i64.add (local.get 0) (i64.add (local.get 3) (local.get 7))))
        (func $f (param $go i32) (result i64) (local $kept v128) (local $t v128)
            (if (local.get $go)
                (then (local.set $kept (v128.bitselect
                    (local.tee $t (local.get $kept))
                    (v128.const i64x2 -1 -1)
                    (f32x4.eq (local.get $t) (local.get $t))))))
            (i64.const 1))
        (func (export "run") (param $go i32) (result i64)
            (drop (call $dirty (i64.const -1) (i64.const -2) (i64.const -3) (i64.const -4)
                (i64.const -5) (i64.const -6) (i64.const -7) (i64.const -8)))
            (call $f (local.get $go)))"#;
    assert_eq!(run(body, &[Value::I32(1)]), [Value::I64(1)]);
    assert_eq!(run(body, &[Value::I32(0)]), [Value::I64(1)]);
}

/// Saving a vector to the frame needs an integer register, which must not be
/// one that already holds an argument.
#[test]
fn a_call_keeps_its_integer_arguments_while_vectors_are_saved() {
    let body = r#"
        (func $pick (param f32 v128 i32 i64) (result i64)
            (local i32 i32 i32 i32 i32 i32 i32 i32 i32)
            (i64.add (i64.mul (i64.extend_i32_u (local.get 2)) (i64.const 1000)) (local.get 3)))
        (func (export "run") (param $i i32) (param $j i64) (result i64 i64)
            (local $v v128)
            (local.set $v (i64x2.splat (local.get $j)))
            (call $pick (f32.const 0) (local.get $v) (local.get $i) (local.get $j))
            (i64x2.extract_lane 1 (local.get $v)))"#;
    assert_eq!(
        run(body, &[Value::I32(7), Value::I64(9)]),
        [Value::I64(7009), Value::I64(9)]
    );
}

/// The same with every argument register in use and vector arguments that
/// follow the integers.
#[test]
fn vector_arguments_after_integers_do_not_replace_them() {
    let body = r#"
        (func $sum (param i64 i64 i64 i64 i64 i64 v128 v128) (result i64)
            (local i32 i32 i32 i32 i32 i32 i32 i32 i32)
            (i64.add (i64.add
                (i64.add (local.get 0) (i64.mul (local.get 1) (i64.const 10)))
                (i64.add (i64.mul (local.get 2) (i64.const 100)) (i64.mul (local.get 3) (i64.const 1000))))
                (i64.add
                (i64.add (i64.mul (local.get 4) (i64.const 10000)) (i64.mul (local.get 5) (i64.const 100000)))
                (i64.add (i64x2.extract_lane 0 (local.get 6)) (i64x2.extract_lane 1 (local.get 7))))))
        (func (export "run") (param $x i64) (result i64)
            (local $a v128) (local $b v128)
            (local.set $a (i64x2.splat (i64.mul (local.get $x) (i64.const 1000000))))
            (local.set $b (i64x2.splat (i64.mul (local.get $x) (i64.const 20000000))))
            (i64.add
                (call $sum
                    (i64.add (local.get $x) (i64.const 0)) (i64.add (local.get $x) (i64.const 1))
                    (i64.add (local.get $x) (i64.const 2)) (i64.add (local.get $x) (i64.const 3))
                    (i64.add (local.get $x) (i64.const 4)) (i64.add (local.get $x) (i64.const 5))
                    (local.get $a) (local.get $b))
                (i64x2.extract_lane 0 (i64x2.sub (local.get $a) (local.get $a)))))"#;
    assert_eq!(run(body, &[Value::I64(1)]), [Value::I64(21_654_321)]);
}
