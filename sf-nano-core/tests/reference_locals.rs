//! A local of a reference type that nothing has written is null. Its slot may
//! hold anything before, and zero is a valid reference.
use sf_nano_core::{
    Config, Engine, Import, Instance, InstanceId, Module, RuntimeWorld, Tier, Value,
};
use std::{cell::Cell, rc::Rc};

fn run(tier: Tier, wat: &str, argument: i32) -> Result<i32, String> {
    let wasm = wat::parse_str(wat).unwrap();
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).map_err(|error| format!("{error:?}"))?;
    // Once more, so that the second call finds a used stack.
    let mut result = Err(String::new());
    for _ in 0..2 {
        result = instance
            .invoke("run", &[Value::I32(argument)])
            .map(|values| match values[0] {
                Value::I32(value) => value,
                _ => unreachable!(),
            })
            .map_err(|error| format!("{error:?}"));
    }
    result
}

/// `body` leaves how many of its three locals 1, 2 and 3 are null.
fn count_nulls(ty: &str, before: &str) -> String {
    format!(
        r#"(module
            (tag $t)
            (table $functions 4 funcref)
            (func $nothing)
            (func $first (result i32) (i32.const 42))
            ;; leaves numbers that are not null all over the stack
            (func $fill (param i32) (result i32)
              (i32.const 1) (i32.const 2) (i32.const 3) (i32.const 4) (i32.const 5)
              (if (result i32) (local.get 0)
                (then (call $fill (i32.sub (local.get 0) (i32.const 1))))
                (else (i32.const 6)))
              i32.add i32.add i32.add i32.add i32.add)
            (func (export "run") (param $n i32) (result i32)
              (local $a {ty}) (local $b {ty}) (local $c {ty})
              {before}
              (i32.add (i32.add (ref.is_null (local.get $a)) (ref.is_null (local.get $b)))
                       (ref.is_null (local.get $c)))))"#
    )
}

/// The types that every engine knows.
const TYPES: [&str; 3] = ["funcref", "externref", "exnref"];

#[test]
fn unwritten_reference_locals_are_null() {
    for tier in Tier::ALL.iter().copied() {
        for ty in TYPES {
            for before in [
                "",
                "(call $nothing)",
                "(drop (call $fill (i32.const 20)))",
                "(loop $l (local.set $n (i32.sub (local.get $n) (i32.const 1)))
                   (br_if $l (local.get $n)))",
                "(block $out (br_if $out (local.get $n)) (local.set $b (local.get $a)))",
                "(block $h (try_table (catch $t $h) (throw $t)))",
            ] {
                let result = run(tier, &count_nulls(ty, before), 3);
                assert_eq!(result, Ok(3), "{tier:?} {ty} {before}");
            }
        }
    }
}

/// A self tail call is a jump back to the start of the same frame.
#[test]
fn a_tail_call_starts_with_null_again() {
    for tier in Tier::ALL.iter().copied() {
        let wat = r#"(module
            (func $f (export "run") (param i32) (result i32) (local $r funcref)
              (if (i32.eqz (ref.is_null (local.get $r))) (then (return (i32.const -1))))
              (local.set $r (ref.func $f))
              (if (local.get 0)
                (then (return_call $f (i32.sub (local.get 0) (i32.const 1)))))
              (ref.is_null (local.get $r))))"#;
        assert_eq!(run(tier, wat, 5), Ok(0), "{tier:?}");
    }
}

/// Zero, in place of null, was function 0.
#[test]
fn an_unwritten_local_is_no_function() {
    for tier in Tier::ALL.iter().copied() {
        let wat = r#"(module
            (type $v (func (result i32)))
            (table 1 funcref)
            (func $first (type $v) (i32.const 42))
            (func (export "run") (param i32) (result i32) (local $r funcref)
              (table.set 0 (i32.const 0) (local.get $r))
              (call_indirect (type $v) (i32.const 0))))"#;
        assert!(run(tier, wat, 0).is_err(), "{tier:?}");
    }
}

/// A call that a host function makes back into the module may run on the stack
/// of the call that waits for the host, right behind its frame.
#[test]
fn locals_are_null_in_a_call_from_a_host_function() {
    const GUEST: &str = r#"(module
        (import "" "call" (func $host (param i32) (result i32)))
        (elem declare func $walk)
        (func $walk (export "walk") (param $depth i32) (result i32)
          (local $function funcref) (local $number i64) (local $object externref)
          (local $sum i32)
          (local.set $sum
            (i32.add (i32.add (ref.is_null (local.get $function)) (i64.eqz (local.get $number)))
                     (ref.is_null (local.get $object))))
          (local.set $function (ref.func $walk))
          (local.set $number (i64.const 0x123456789abcdef))
          ;; numbers that wait on the stack while the host runs
          (i32.const 1000) (i32.const 2000) (i32.const 3000) (i32.const 4000)
          (if (result i32) (local.get $depth)
            (then (call $host (i32.sub (local.get $depth) (i32.const 1))))
            (else (i32.const 0)))
          (local.set $depth)
          drop drop drop drop
          ;; still set after the host is back
          (if (i32.or (ref.is_null (local.get $function)) (i64.eqz (local.get $number)))
            (then unreachable))
          (i32.add (local.get $sum) (local.get $depth))))"#;
    for tier in Tier::ALL.iter().copied() {
        let mut world = RuntimeWorld::new();
        let guest = Rc::new(Cell::new(None::<InstanceId>));
        let host = {
            let (handle, guest) = (world.handle(), Rc::clone(&guest));
            Import::func("", "call", move |_, arguments, results| {
                results[0] = handle.invoke(guest.get().unwrap(), 1, arguments)?[0].clone();
                Ok(())
            })
        };
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let module = Module::new("guest", &wat::parse_str(GUEST).unwrap()).unwrap();
        let id = world.instantiate(&engine, module, &[host]).unwrap();
        guest.set(Some(id));
        for depth in [0, 1, 5, 5, 20] {
            let result = world.handle().invoke(id, 1, &[Value::I32(depth)]).unwrap();
            assert_eq!(result[0], Value::I32(3 * (depth + 1)), "{tier:?} {depth}");
        }
    }
}

/// Every seventh local is a number, and has to stay zero.
#[test]
fn many_locals_of_both_kinds() {
    let is_number = |index: usize| index % 7 == 3;
    for tier in Tier::ALL.iter().copied() {
        for count in [1, 40, 300] {
            let mut locals = String::new();
            let mut sum = String::from("(i32.const 0)");
            for index in 0..count {
                let read = format!("(local.get {})", index + 1);
                if is_number(index) {
                    locals += "i64 ";
                    sum += &format!("(i64.eqz {read}) i32.add ");
                } else {
                    locals += "externref ";
                    sum += &format!("(ref.is_null {read}) i32.add ");
                }
            }
            let wat = format!(
                r#"(module
                    (func $fill (param i32) (result i32) (local {})
                      {}
                      (if (local.get 0)
                        (then (drop (call $fill (i32.sub (local.get 0) (i32.const 1))))))
                      (i32.wrap_i64 (local.get {count})))
                    (func (export "run") (param i32) (result i32) (local {locals})
                      (drop (call $fill (i32.const 2))) {sum}))"#,
                "i64 ".repeat(count),
                (1..=count)
                    .map(|local| format!("(local.set {local} (i64.const 0x1234567))"))
                    .collect::<String>(),
            );
            assert_eq!(run(tier, &wat, 0), Ok(count as i32), "{tier:?} {count}");
        }
    }
}

/// The interpreter has no structs and arrays.
#[cfg(sf_jit)]
#[test]
fn other_defaults_are_null() {
    for (ty, body) in [
        ("anyref", "(ref.is_null (local.get $x))"),
        ("eqref", "(ref.is_null (local.get $x))"),
        ("(ref null $s)", "(ref.is_null (local.get $x))"),
        ("(ref null $f)", "(ref.is_null (local.get $x))"),
        (
            "i32",
            "(ref.is_null (struct.get $s 0 (struct.new_default $s)))",
        ),
        (
            "i32",
            "(ref.is_null (array.get $a (array.new_default $a (i32.const 3)) (i32.const 2)))",
        ),
        ("i32", "(ref.is_null (table.get $t (i32.const 1)))"),
        ("i32", "(ref.is_null (global.get $g))"),
    ] {
        let wat = format!(
            r#"(module
                (type $f (func))
                (type $s (struct (field (mut externref))))
                (type $a (array (mut funcref)))
                (table $t 2 externref)
                (global $g (mut externref) (ref.null extern))
                (func (export "run") (param i32) (result i32) (local $x {ty}) {body}))"#
        );
        assert_eq!(run(Tier::Jit, &wat, 0), Ok(1), "{ty} {body}");
    }
}
