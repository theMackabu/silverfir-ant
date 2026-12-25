//! A value stored to memory and read back in the same block. Only if nothing in
//! between can change the memory does the load return what was stored, and only
//! if nothing changed its inputs can it be computed again.

use sf_nano_core::{Config, Engine, Instance, Value};

const R: i32 = 64;

fn run(func: &str, args: &[i32]) -> i32 {
    let wasm = wat::parse_str(format!(r#"(module (memory 1) {func})"#)).unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    let args: Vec<Value> = args.iter().copied().map(Value::I32).collect();
    match instance.invoke("run", &args).unwrap().as_slice() {
        [Value::I32(result)] => *result,
        other => panic!("unexpected results: {other:?}"),
    }
}

#[test]
fn a_local_assigned_between_its_read_and_the_sum_does_not_change_the_stored_value() {
    let func = r#"(func (export "run") (param $r i32) (param $s i32) (result i32) (local $v i32)
        (local.get $r)
        (local.get $s)
        (local.set $s (i32.const 100))
        (i32.add (i32.const 1))
        (i32.store offset=16)
        (local.set $v (i32.load offset=16 (local.get $r)))
        (local.get $v))"#;
    assert_eq!(run(func, &[R, 5]), 6);
}

#[cfg(target_pointer_width = "64")]
#[cfg(sf_jit)]
#[test]
fn a_vector_lane_store_changes_the_stored_value() {
    let func = r#"(func (export "run") (param $r i32) (param $s i32) (result i32) (local $v i32)
        (i32.store offset=16 (local.get $r) (i32.add (local.get $s) (i32.const 1)))
        (v128.store32_lane offset=16 0 (local.get $r) (v128.const i32x4 9 9 9 9))
        (local.set $v (i32.load offset=16 (local.get $r)))
        (local.get $v))"#;
    assert_eq!(run(func, &[R, 5]), 9);
}

/// Run `rounds` rounds of a loop that keeps its counter `$c` in memory at
/// `$r + 16` and writes the byte 255 at `buffer[$c]`, where the buffer is the
/// 12 bytes below the counter. `start` runs first; `next` is what each round
/// stores as the new counter. Returns the counter.
fn count(start: &str, next: &str, rounds: i32, c: i32, x: i32) -> i32 {
    let func = format!(
        r#"(func (export "run") (param $r i32) (param $c i32) (param $x i32) (result i32)
            (local $n i32) (local $buffer i32)
            (local.set $buffer (i32.add (local.get $r) (i32.const 4)))
            {start}
            (loop $again
                (if (i32.eq (local.get $n) (i32.const {rounds}))
                    (then (return (local.get $c))))
                (local.set $n (i32.add (local.get $n) (i32.const 1)))
                (i32.store offset=16 (local.get $r) {next})
                (i32.store8 (i32.add (local.get $buffer) (local.get $c)) (i32.const 255))
                (local.set $c (i32.load offset=16 (local.get $r)))
                (br_if $again (i32.ne (local.get $c) (i32.const 12))))
            (local.set $c (i32.const 0))
            (local.get $c))"#
    );
    run(&func, &[R, c, x])
}

/// The counter with its last byte overwritten by a round's 255.
fn overwritten(counter: i32) -> i32 {
    counter | 0xff00_0000_u32 as i32
}

const FROM_ZERO: &str = "(local.set $c (i32.const 0))";
const PLUS_ONE: &str = "(i32.add (local.get $c) (i32.const 1))";

#[test]
fn a_counter_below_its_bound_never_reaches_itself() {
    assert_eq!(count(FROM_ZERO, PLUS_ONE, 4, 0, 0), 4);
}

#[test]
fn a_counter_that_steps_over_its_bound_can_overwrite_itself() {
    // 0, 5, 10, 15: never 12
    let next = "(i32.add (local.get $c) (i32.const 5))";
    assert_eq!(count(FROM_ZERO, next, 4, 0, 0), overwritten(20));
}

#[test]
fn a_counter_taken_from_another_local_can_overwrite_itself() {
    let next = "(i32.add (local.get $x) (i32.const 1))";
    assert_eq!(count(FROM_ZERO, next, 2, 0, 14), overwritten(15));
}

#[test]
fn a_counter_that_starts_as_an_argument_can_overwrite_itself() {
    assert_eq!(count("", PLUS_ONE, 1, 15, 0), overwritten(16));
}

#[test]
fn a_buffer_taken_before_its_base_moves_can_hold_the_counter() {
    // `$r` moves so that the counter lies on the first byte of the buffer.
    let start = "(local.set $c (i32.const 0)) (local.set $r (i32.const 52))";
    assert_eq!(count(start, PLUS_ONE, 1, 0, 0), 255);
}
