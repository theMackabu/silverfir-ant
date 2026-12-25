//! Compiled code indexes memory with an i32 as a full register, so every i32
//! operation has to clear the upper half of its result, whatever its inputs
//! hold there. A slot callback sees the raw 64 bits.
#![cfg(sf_jit)]
use sf_nano_core::value_type::ValueType;
use sf_nano_core::{Config, Engine, FunctionType, Import, Instance, Tier};
use std::{cell::RefCell, rc::Rc};

/// Run `body` as the body of a function whose parameters `$x` and `$y` arrive
/// from sign-extending loads of -16 and -300, and return the raw slot of `$x`
/// afterwards. The indirect call keeps the loads out of the body's view.
fn raw_result(body: &str) -> u64 {
    let wasm = wat::parse_str(format!(
        r#"(module
            (type $f (func (param i32 i32)))
            (import "host" "see" (func $see (param i32)))
            (memory 1)
            (data (i32.const 0) "\f0") (data (i32.const 8) "\d4\fe")
            (table funcref (elem $body))
            (func $body (type $f) (param $x i32) (param $y i32)
                {body} (call $see (local.get $x)))
            (func (export "run")
                (call_indirect (type $f)
                    (i32.load8_s (i32.const 0)) (i32.load16_s (i32.const 8))
                    (i32.const 0))))"#
    ))
    .unwrap();
    let seen = Rc::new(RefCell::new(None));
    let sink = Rc::clone(&seen);
    let see = Import::func_slots(
        "host",
        "see",
        move |args, _| {
            *sink.borrow_mut() = Some(args[0]);
            Ok(())
        },
        FunctionType::new(vec![ValueType::I32], vec![]),
    )
    .unwrap();
    let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[see]).unwrap();
    instance.invoke("run", &[]).unwrap();
    let raw = seen.borrow_mut().take();
    raw.expect("the callback ran")
}

const X: u32 = -16i32 as u32;
const Y: u32 = -300i32 as u32;

#[test]
fn the_test_inputs_have_a_dirty_upper_half() {
    // Without this, the assertions below would prove nothing.
    assert_eq!(raw_result(""), -16i64 as u64);
}

#[test]
fn i32_operations_clear_the_upper_half_in_place() {
    let set = |value: String| format!("(local.set $x {value})");
    let mut cases: Vec<(String, Option<u32>)> = Vec::new();
    type Fold = fn(u32, u32) -> Option<u32>;
    let binary: [(&str, Fold); 15] = [
        ("add", |a, b| Some(a.wrapping_add(b))),
        ("sub", |a, b| Some(a.wrapping_sub(b))),
        ("mul", |a, b| Some(a.wrapping_mul(b))),
        ("and", |a, b| Some(a & b)),
        ("or", |a, b| Some(a | b)),
        ("xor", |a, b| Some(a ^ b)),
        ("shl", |a, b| Some(a.wrapping_shl(b))),
        ("shr_u", |a, b| Some(a.wrapping_shr(b))),
        ("shr_s", |a, b| Some((a as i32).wrapping_shr(b) as u32)),
        ("rotl", |a, b| Some(a.rotate_left(b & 31))),
        ("rotr", |a, b| Some(a.rotate_right(b & 31))),
        ("div_u", |a, b| a.checked_div(b)),
        ("rem_u", |a, b| a.checked_rem(b)),
        ("div_s", |a, b| {
            (a as i32).checked_div(b as i32).map(|q| q as u32)
        }),
        ("rem_s", |a, b| {
            (a as i32).checked_rem(b as i32).map(|r| r as u32)
        }),
    ];
    let constants = [
        0,
        1,
        2,
        3,
        5,
        8,
        9,
        12,
        31,
        32,
        255,
        256,
        65535,
        0x7fff_ffff,
        0x8000_0000,
        0xffff_fff0,
        u32::MAX,
    ];
    let get = |name: &str| format!("(local.get {name})");
    for (op, fold) in binary {
        let expr = |a: &str, b: &str| set(format!("(i32.{op} {a} {b})"));
        for constant in constants {
            let c = format!("(i32.const {})", constant as i32);
            cases.push((expr(&get("$x"), &c), fold(X, constant)));
            cases.push((expr(&get("$y"), &c), fold(Y, constant)));
            cases.push((expr(&c, &get("$x")), fold(constant, X)));
        }
        cases.push((expr(&get("$x"), &get("$y")), fold(X, Y)));
        cases.push((expr(&get("$y"), &get("$x")), fold(Y, X)));
        cases.push((expr(&get("$x"), &get("$x")), fold(X, X)));
    }
    let unary: [(&str, fn(u32) -> u32); 6] = [
        ("clz", |a| a.leading_zeros()),
        ("ctz", |a| a.trailing_zeros()),
        ("popcnt", |a| a.count_ones()),
        ("extend8_s", |a| a as i8 as i32 as u32),
        ("extend16_s", |a| a as i16 as i32 as u32),
        ("eqz", |a| u32::from(a == 0)),
    ];
    for (op, fold) in unary {
        cases.push((set(format!("(i32.{op} (local.get $x))")), Some(fold(X))));
        cases.push((set(format!("(i32.{op} (local.get $y))")), Some(fold(Y))));
    }
    let compare: [(&str, fn(u32, u32) -> bool); 4] = [
        ("eq", |a, b| a == b),
        ("ne", |a, b| a != b),
        ("lt_s", |a, b| (a as i32) < b as i32),
        ("ge_u", |a, b| a >= b),
    ];
    for (op, holds) in compare {
        cases.push((
            set(format!("(i32.{op} (local.get $x) (local.get $y))")),
            Some(u32::from(holds(X, Y))),
        ));
        cases.push((
            set(format!("(i32.{op} (local.get $x) (i32.const -16))")),
            Some(u32::from(holds(X, X))),
        ));
    }
    // Shapes that the compiler fuses into one instruction.
    for shift in [0, 1, 2, 3, 4, 31] {
        for (op, fold) in [
            ("add", (|a, b| a + b) as fn(u64, u64) -> u64),
            ("sub", |a, b| a.wrapping_sub(b)),
            ("or", |a, b| a | b),
        ] {
            cases.push((
                set(format!(
                    "(i32.{op} (local.get $x) (i32.shl (local.get $y) (i32.const {shift})))"
                )),
                Some(fold(u64::from(X), u64::from(Y << shift)) as u32),
            ));
        }
        cases.push((
            set(format!(
                "(i32.and (i32.shr_u (local.get $x) (i32.const {shift})) (i32.const 1))"
            )),
            Some(X >> shift & 1),
        ));
    }
    for (load, offset, value) in [
        ("load", 0, 0xf0),
        ("load8_u", 0, 0xf0),
        ("load16_u", 8, 0xfed4),
    ] {
        cases.push((
            set(format!("(i32.{load} (i32.const {offset}))")),
            Some(value),
        ));
    }
    cases.push((
        set("(i32.wrap_i64 (i64.extend_i32_s (local.get $x)))".to_string()),
        Some(X),
    ));

    // A folded operation that traps has no result to look at.
    let cases: Vec<_> = cases
        .into_iter()
        .filter_map(|(body, expected)| Some((body, u64::from(expected?))))
        .collect();
    assert!(cases.len() > 700, "only {} cases", cases.len());
    let wrong: Vec<String> = cases
        .iter()
        .map(|(body, expected)| (body, expected, raw_result(body)))
        .filter(|(_, expected, raw)| raw != *expected)
        .map(|(body, expected, raw)| format!("{body}: {raw:#x}, expected {expected:#x}"))
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
