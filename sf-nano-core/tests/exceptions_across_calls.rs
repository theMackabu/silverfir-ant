//! A `try_table` catches what the functions called in it throw.

use std::{cell::Cell, rc::Rc};

use sf_nano_core::value_type::RefType;
use sf_nano_core::{
    Caller, Config, Engine, FunctionType, Import, Instance, Limits, Module, RefValue, RuntimeWorld,
    Tier, Value,
};

fn engine(tier: Tier) -> Engine {
    Engine::new(Config::new().tier(tier)).expect("engine")
}

fn instance(tier: Tier, source: &str, imports: &[Import]) -> Instance {
    let wasm = wat::parse_str(source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    Instance::new(&engine(tier), &wasm, imports).expect("instance")
}

/// Calls `run` with `args` in both engines and expects these results.
fn check(source: &str, args: &[Value], expected: &[Value]) {
    for &tier in Tier::ALL {
        let results = instance(tier, source, &[]).invoke("run", args);
        let results = results.unwrap_or_else(|error| panic!("{tier:?}: {error}\n{source}"));
        assert_eq!(results.as_slice(), expected, "{tier:?}\n{source}");
    }
}

/// The ways to call `$f`, which takes `(param i32) (result i32)`. The loop in
/// `$f` keeps it from being inlined.
const CALLS: [&str; 4] = [
    "(call $f (local.get $x))",
    "(call_indirect (type $t) (local.get $x) (i32.const 1))",
    "(call_indirect $shared (type $t) (local.get $x) (i32.const 1))",
    "(call_ref $t (local.get $x) (ref.func $f))",
];

const CALLEE: &str = r#"
    (type $t (func (param i32) (result i32)))
    (tag $e (param i32 i64 f32 f64))
    (tag $other (param i32))
    (tag $empty)
    (table $fixed 2 2 funcref)
    (table $shared (export "shared") 2 funcref)
    (elem (table $fixed) (i32.const 1) func $f)
    (elem (table $shared) (i32.const 1) func $f)
    (func $f (type $t) (local $i i32)
        (loop $again
            (local.set $i (i32.add (local.get $i) (i32.const 1)))
            (br_if $again (i32.lt_u (local.get $i) (i32.const 3))))
        (if (i32.eq (local.get 0) (i32.const 1))
            (then (throw $e (i32.const 11) (i64.const 0x1234567890) (f32.const 1.5) (f64.const 2.5))))
        (if (i32.eq (local.get 0) (i32.const 2)) (then (throw $other (i32.const 22))))
        (if (i32.eq (local.get 0) (i32.const 3)) (then (throw $empty)))
        (i32.add (local.get 0) (local.get $i)))"#;

#[test]
fn every_kind_of_call_reaches_every_kind_of_clause() {
    for call in CALLS {
        let source = format!(
            r#"(module {CALLEE}
            (func (export "run") (param $x i32) (result i32 i64 f64) (local $exn exnref) (local $d f64)
                (block $all_ref (result exnref)
                    (block $by_ref (result i32 i64 f32 f64 exnref)
                        (block $value (result i32)
                            (try_table (result i32)
                                    (catch $other $value) (catch_ref $e $by_ref)
                                    (catch_all_ref $all_ref)
                                {call})
                            (return (i64.const 1) (f64.const 1)))
                        (return (i64.const 2) (f64.const 2)))
                    (local.set $exn)
                    (local.set $d)
                    f64.promote_f32
                    (f64.add (local.get $d))
                    (if (ref.is_null (local.get $exn)) (then unreachable))
                    return)
                ref.is_null (i64.const 3) (f64.const 3)))"#
        );
        let expect = |x: i32, i: i32, l: i64, d: f64| {
            check(
                &source,
                &[Value::I32(x)],
                &[Value::I32(i), Value::I64(l), Value::F64(d)],
            )
        };
        expect(0, 3, 1, 1.0);
        expect(1, 11, 0x12_3456_7890, 4.0);
        expect(2, 22, 2, 2.0);
        expect(3, 0, 3, 3.0);
    }
}

#[test]
fn a_clause_without_a_payload_catches_every_tag() {
    for call in CALLS {
        for clause in ["catch_all $h", "catch $empty $h) (catch_all $h"] {
            let source = format!(
                r#"(module {CALLEE}
                (func (export "run") (param $x i32) (result i32)
                    (block $h (try_table ({clause}) {call} return))
                    (i32.const -1)))"#
            );
            check(&source, &[Value::I32(4)], &[Value::I32(7)]);
            for x in 1..=3 {
                check(&source, &[Value::I32(x)], &[Value::I32(-1)]);
            }
        }
    }
}

/// Locals of all types, some of them changed between two calls that may throw,
/// so that a handler sees which of the two it was.
#[test]
fn a_handler_sees_the_locals_as_they_were_at_the_call() {
    for call in CALLS {
        let source = format!(
            r#"(module {CALLEE}
            (func (export "run") (param $x i32) (param $n i32) (result i32 i64 f32 f64)
                (local $a i32) (local $b i64) (local $c f32) (local $d f64) (local $k i32)
                (local.set $a (i32.const 5))
                (local.set $b (i64.const 6))
                (block $h
                    (loop $next
                        (try_table (catch_all $h)
                            (local.set $a (i32.add (local.get $a) (local.get $n)))
                            (local.set $c (f32.add (local.get $c) (f32.const 0.5)))
                            {call} drop
                            (local.set $b (i64.add (local.get $b) (i64.const 10)))
                            (local.set $d (f64.add (local.get $d) (f64.const 0.25))))
                        (local.set $k (i32.add (local.get $k) (i32.const 1)))
                        (local.set $x (i32.eq (local.get $k) (local.get $n)))
                        (br_if $next (i32.lt_u (local.get $k) (i32.const 50)))))
                (local.get $a) (local.get $b) (local.get $c) (local.get $d)))"#
        );
        for n in [0, 1, 7, 49] {
            // With `n` rounds done, `x` becomes 1 and the next call throws.
            let rounds = if n == 0 { 50 } else { n };
            let starts = rounds + i32::from(n != 0);
            check(
                &source,
                &[Value::I32(0), Value::I32(n)],
                &[
                    Value::I32(5 + starts * n),
                    Value::I64(6 + 10 * i64::from(rounds)),
                    Value::F32(starts as f32 * 0.5),
                    Value::F64(f64::from(rounds) * 0.25),
                ],
            );
        }
    }
}

#[test]
fn an_exception_goes_to_the_innermost_clause_that_matches() {
    let source = format!(
        r#"(module {CALLEE}
        (func $middle (param $x i32) (result i32)
            (block $h (result i32)
                (try_table (result i32) (catch $other $h) (call $f (local.get $x)))
                (return (i32.add (i32.const 1000))))
            (i32.add (i32.const 100)))
        (func (export "run") (param $x i32) (result i32) (local $r i32)
            (i32.const 5)
            (block $outer
                (i32.const 6)
                (block $inner
                    (try_table (catch_all $outer)
                        (try_table (catch $empty $inner)
                            (drop (call $middle (local.get $x))))))
                (local.set $r (i32.add (i32.const 200))))
            (i32.add (local.get $r))
            (i32.add (i32.const 7))))"#
    );
    // Not thrown, or caught in `$middle`: 5 + 6 + 200 + 7.
    check(&source, &[Value::I32(0)], &[Value::I32(218)]);
    check(&source, &[Value::I32(2)], &[Value::I32(218)]);
    // `$empty` takes the inner clause, which goes to the same label.
    check(&source, &[Value::I32(3)], &[Value::I32(218)]);
    // `$e` is for the outer one: 5 + 7.
    check(&source, &[Value::I32(1)], &[Value::I32(12)]);
}

/// The label of a clause can be a loop with parameters, and handling can throw.
#[test]
fn a_handler_can_go_around_a_loop() {
    let source = r#"(module
        (tag $e (param i32))
        (func $f (param i32) (loop (br_if 0 (i32.const 0))) (throw $e (i32.sub (local.get 0) (i32.const 1))))
        (func (export "run") (param $n i32) (result i32) (local $count i32)
            (local.get $n)
            (loop $again (param i32)
                (local.set $n)
                (local.set $count (i32.add (local.get $count) (i32.const 1)))
                (if (local.get $n)
                    (then (try_table (catch $e $again) (call $f (local.get $n))) unreachable)))
            (local.get $count)))"#;
    check(source, &[Value::I32(100)], &[Value::I32(101)]);
}

#[test]
fn throw_ref_is_caught_like_a_call() {
    let source = r#"(module
        (tag $e (param i32 i64)) (tag $other (param i32 i64))
        (func $f (param i32) (loop (br_if 0 (i32.const 0))) (throw $e (local.get 0) (i64.const 9)))
        (func $again (param exnref) (loop (br_if 0 (i32.const 0))) (throw_ref (local.get 0)))
        (func (export "run") (param $x i32) (result i32) (local $exn exnref)
            (i32.const 1000)
            (block $first (result exnref)
                (try_table (catch_all_ref $first) (call $f (local.get $x)))
                unreachable)
            (local.set $exn)
            (block $here (result i32 i64)
                (try_table (catch $other $here) (catch $e $here) (throw_ref (local.get $exn)))
                unreachable)
            i32.wrap_i64
            i32.add
            (block $there (result i32 i64 exnref)
                (try_table (catch_ref $e $there) (call $again (local.get $exn)))
                unreachable)
            drop
            i32.wrap_i64
            i32.add
            i32.add
            i32.add))"#;
    check(source, &[Value::I32(7)], &[Value::I32(1000 + 16 + 16)]);
}

/// Shape from the wild: an exception with a host reference, kept in a global.
#[test]
fn references_survive_in_the_payload() {
    let source = r#"(module
        (tag $t (param externref i32)) (global $c (mut exnref) (ref.null exn))
        (func (export "catch") (param externref)
            (block $h (result externref i32 exnref)
                (try_table (catch_ref $t $h) (throw $t (local.get 0) (i32.const 3))) unreachable)
            (global.set $c) drop drop)
        (func (export "again") (result externref)
            (block $h (result externref i32)
                (try_table (catch $t $h) (throw_ref (global.get $c))) unreachable)
            drop))"#;
    for &tier in Tier::ALL {
        let host = || Value::Ref(RefValue::externref(9), RefType::externref());
        let mut instance = instance(tier, source, &[]);
        instance.invoke("catch", &[host()]).expect("caught");
        for _ in 0..2 {
            assert_eq!(instance.invoke("again", &[]).unwrap(), [host()], "{tier:?}");
        }
    }
    // A function reference in a payload is the function itself again.
    let source = r#"(module
        (type $v (func (result i32)))
        (tag $t (param funcref))
        (table $slot 1 funcref)
        (func $answer (type $v) (i32.const 42))
        (elem declare func $answer)
        (func $f (loop (br_if 0 (i32.const 0))) (throw $t (ref.func $answer)))
        (func (export "run") (result i32)
            (table.set $slot (i32.const 0)
                (block $h (result funcref) (try_table (catch $t $h) (call $f)) unreachable))
            (call_indirect (type $v) (i32.const 0))))"#;
    check(source, &[], &[Value::I32(42)]);
}

fn expect_traps() {
    let source = r#"(module
        (type $t (func (param i32) (result i32)))
        (table 3 funcref) (memory 1)
        (elem (i32.const 0) $divide $load)
        (func $divide (type $t) (loop (br_if 0 (i32.const 0))) (i32.div_u (i32.const 1) (local.get 0)))
        (func $load (type $t) (loop (br_if 0 (i32.const 0))) (i32.load (i32.const -4)))
        (func $deep (type $t) (i32.add (call $deep (local.get 0)) (i32.const 1)))
        (func (export "divide") (result i32)
            (block $h (try_table (catch_all $h) (return (call $divide (i32.const 0))))) (i32.const -1))
        (func (export "indirect") (param i32) (result i32)
            (block $h (try_table (catch_all $h)
                (return (call_indirect (type $t) (i32.const 0) (local.get 0))))) (i32.const -1))
        (func (export "deep") (result i32)
            (block $h (try_table (catch_all $h) (return (call $deep (i32.const 0))))) (i32.const -1)))"#;
    for &tier in Tier::ALL {
        let mut instance = instance(tier, source, &[]);
        let mut trap = |name: &str, args: &[Value]| {
            let error = instance.invoke(name, args).expect_err(name);
            assert!(!error.is_exception(), "{tier:?} {name}: {error}");
        };
        trap("divide", &[]);
        for index in 0..4 {
            trap("indirect", &[Value::I32(index)]);
        }
        trap("deep", &[]);
    }
}

/// RISC-V keeps return addresses on the host stack, which has to outlast the
/// wasm stack for the recursion to end in a trap.
#[test]
fn traps_are_not_exceptions() {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(expect_traps)
        .expect("thread")
        .join()
        .expect("every trap goes through");
}

/// A tail call leaves the `try_table` before the callee runs.
#[test]
fn tail_calls_are_not_covered() {
    let calls = [
        "(return_call $f (local.get $x))",
        "(return_call_indirect (type $t) (local.get $x) (i32.const 1))",
        "(return_call_ref $t (local.get $x) (ref.func $f))",
    ];
    for call in calls {
        let source = format!(
            r#"(module {CALLEE}
            (func (export "run") (param $x i32) (result i32)
                (block $h (try_table (catch_all $h) {call})) (i32.const -1)))"#
        );
        check(&source, &[Value::I32(0)], &[Value::I32(3)]);
        for &tier in Tier::ALL {
            let error = instance(tier, &source, &[])
                .invoke("run", &[Value::I32(2)])
                .expect_err("not caught");
            assert!(error.is_exception(), "{tier:?}: {error}");
        }
    }
}

/// The handler has to see the memory the callee left behind.
#[test]
fn memory_grown_before_the_throw_is_usable_in_the_handler() {
    let source = r#"(module
        (tag $e) (memory 1 20)
        (func $f (loop (br_if 0 (i32.const 0)))
            (drop (memory.grow (i32.const 16)))
            (i32.store (i32.const 1000000) (i32.const 77))
            (throw $e))
        (func (export "run") (result i32) (local $before i32)
            (local.set $before (i32.load (i32.const 0)))
            (block $h (try_table (catch $e $h) (call $f)))
            (i32.add (local.get $before) (i32.load (i32.const 1000000)))))"#;
    check(source, &[], &[Value::I32(77)]);
}

/// So does the handler that catches what the host throws.
#[test]
fn memory_grown_by_the_host_before_it_throws_is_usable_in_the_handler() {
    let wasm = wat::parse_str(
        r#"(module
        (import "host" "memory" (memory 1 20))
        (import "host" "values" (func $values))
        (import "host" "slots" (func $slots))
        (tag $e (export "e"))
        (func (export "throw") (throw $e))
        (func (export "values") (result i32 i32) (local $before i32)
            (local.set $before (i32.load (i32.const 0)))
            (block $h (try_table (catch $e $h) (call $values)) unreachable)
            (i32.store (i32.const 1000000) (i32.const 77))
            (memory.size)
            (i32.add (local.get $before) (i32.load (i32.const 1000000))))
        (func (export "slots") (result i32 i32) (local $before i32)
            (local.set $before (i32.load (i32.const 0)))
            (block $h (try_table (catch $e $h) (call $slots)) unreachable)
            (i32.store (i32.const 1000000) (i32.const 77))
            (memory.size)
            (i32.add (local.get $before) (i32.load (i32.const 1000000)))))"#,
    )
    .unwrap();
    for &tier in Tier::ALL {
        for name in ["values", "slots"] {
            let memory = Import::host_memory(Limits::new(1, Some(20)).unwrap()).unwrap();
            let grow = |memory: &Import| {
                let memory = memory.clone();
                move || assert_eq!(memory.host_memory_grow(16), Some(1))
            };
            let mut world = RuntimeWorld::new();
            let tag = Rc::new(Cell::new(None));
            let thrower = Rc::new(Cell::new(None));
            let (known, grow_first) = (Rc::clone(&tag), grow(&memory));
            let values = Import::func("host", "values", move |_, _, _| {
                grow_first();
                Err(Caller::throw(known.get().expect("tag"), vec![]))
            });
            let (known, grow_first) = (Rc::clone(&thrower), grow(&memory));
            let access = world.handle();
            let slots = move |_: &[u64], _: &mut [u64]| {
                grow_first();
                let (id, function) = known.get().expect("thrower");
                access.call_slots(id, function, &[], &mut [])
            };
            let no_values = FunctionType::new(vec![], vec![]);
            let slots = Import::func_slots("host", "slots", slots, no_values).unwrap();
            let memory = memory.alias("host", "memory");
            let module = Module::new("m", &wasm).unwrap();
            let id = world
                .instantiate(&engine(tier), module, &[memory, values, slots])
                .unwrap();
            let instance = world.instance(id).unwrap();
            tag.set(instance.tag_identity("e"));
            thrower.set(Some((id, 2)));
            let results = world.invoke(id, name, &[]).expect("caught");
            assert_eq!(results, [Value::I32(17), Value::I32(77)], "{tier:?} {name}");
        }
    }
}

const HOST: &str = r#"(module
    (import "host" "throw" (func $throw (param i32) (result i32)))
    (tag $e (export "e") (param i32 f64))
    (type $t (func (param i32) (result i32)))
    (table 1 funcref) (elem (i32.const 0) $throw)
    (func (export "direct") (param $x i32) (result i32) (local $y i32)
        (local.set $y (i32.add (local.get $x) (i32.const 1)))
        (block $h (result i32 f64)
            (try_table (result i32) (catch $e $h) (call $throw (local.get $x)))
            (return (i32.add (local.get $y))))
        i32.trunc_f64_s i32.add
        (i32.mul (local.get $y)))
    (func (export "indirect") (param $x i32) (result i32) (local $y i32)
        (local.set $y (i32.add (local.get $x) (i32.const 1)))
        (block $h (result i32 f64)
            (try_table (result i32) (catch $e $h)
                (call_indirect (type $t) (local.get $x) (i32.const 0)))
            (return (i32.add (local.get $y))))
        i32.trunc_f64_s i32.add
        (i32.mul (local.get $y))))"#;

/// The host learns the tag from the instance it is called by.
#[test]
fn what_the_host_throws_is_caught() {
    for &tier in Tier::ALL {
        let tag = Rc::new(Cell::new(None));
        let known = Rc::clone(&tag);
        let import = Import::func("host", "throw", move |_, args, results| {
            let Value::I32(x) = args[0] else {
                panic!("an i32")
            };
            if x < 0 {
                return Err(Caller::throw(
                    known.get().expect("tag"),
                    vec![Value::I32(x), Value::F64(8.0)],
                ));
            }
            results[0] = Value::I32(100);
            Ok(())
        });
        let mut instance = instance(tier, HOST, &[import]);
        tag.set(instance.tag_identity("e"));
        for name in ["direct", "indirect"] {
            for (x, expected) in [(1, 102), (-5, -12), (2, 103), (-3, -10)] {
                let results = instance.invoke(name, &[Value::I32(x)]).expect(name);
                assert_eq!(results, [Value::I32(expected)], "{tier:?} {name} {x}");
            }
        }
    }
}

/// An exception keeps its tag and payload on the way out of another instance.
#[test]
fn what_another_instance_throws_is_caught() {
    const THROWER: &str = r#"(module
        (tag $e (export "e") (param i32)) (tag $private)
        (func (export "f") (param i32) (result i32)
            (loop (br_if 0 (i32.const 0)))
            (if (i32.eq (local.get 0) (i32.const 1)) (then (throw $e (i32.const 41))))
            (if (i32.eq (local.get 0) (i32.const 2)) (then (throw $private)))
            (local.get 0)))"#;
    const CATCHER: &str = r#"(module
        (import "a" "f" (func $f (param i32) (result i32)))
        (import "a" "e" (tag $e (param i32)))
        (func $between (param i32) (result i32)
            (loop (br_if 0 (i32.const 0))) (call $f (local.get 0)))
        (func (export "run") (param $x i32) (result i32)
            (block $all
                (block $h (result i32)
                    (try_table (catch $e $h) (catch_all $all)
                        (return (i32.add (call $between (local.get $x)) (i32.const 500))))
                    unreachable)
                (return (i32.add (i32.const 1))))
            (i32.const -1)))"#;
    let module = |source: &str| Module::new("m", &wat::parse_str(source).unwrap()).unwrap();
    for &tier in Tier::ALL {
        let engine = engine(tier);
        let mut world = RuntimeWorld::new();
        let a = world.instantiate(&engine, module(THROWER), &[]).unwrap();
        let imports = world
            .instance(a)
            .unwrap()
            .exports()
            .expect("exports")
            .into_iter()
            .map(|(name, export)| Import::new("a", &name, export))
            .collect::<Vec<_>>();
        let b = world
            .instantiate(&engine, module(CATCHER), &imports)
            .unwrap();
        for (x, expected) in [(0, 500), (1, 42), (2, -1), (3, 503), (1, 42)] {
            let results = world.invoke(b, "run", &[Value::I32(x)]).expect("caught");
            assert_eq!(results, [Value::I32(expected)], "{tier:?} {x}");
        }
    }
}

/// More values than there are registers, with a value below them that the
/// label keeps, thrown in the function that catches and by one it calls.
#[test]
fn payloads_can_be_larger_than_the_register_file() {
    const TYPES: [&str; 4] = ["i32", "i64", "f32", "f64"];
    for count in [9, 16, 23] {
        let types: Vec<_> = (0..count).map(|index| TYPES[index % 4]).collect();
        let payload = types.join(" ");
        let values: String = (types.iter().enumerate())
            .map(|(index, ty)| format!("({ty}.const {}) ", index + 1))
            .collect();
        // Adds the values up as f64, each times its position.
        let sum: String = (types.iter().enumerate().rev())
            .map(|(index, ty)| {
                let convert = match *ty {
                    "f64" => "",
                    "f32" => "f64.promote_f32",
                    "i64" => "f64.convert_i64_s",
                    _ => "f64.convert_i32_s",
                };
                let weight = index + 1;
                format!("{convert} (f64.mul (f64.const {weight})) (local.set $s (f64.add (local.get $s)))\n")
            })
            .collect();
        let expected: usize = 1000 + (1..=count).map(|value| value * value).sum::<usize>();
        for (clause, reference, drop) in [("catch", "", ""), ("catch_ref", "exnref", "drop")] {
            for throw in [
                format!("{values} (throw $e)"),
                "(call $f)".to_string(),
                "(call_indirect (type $v) (i32.const 0))".to_string(),
            ] {
                let source = format!(
                    r#"(module
                    (type $v (func)) (tag $e (param {payload})) (table 1 funcref) (elem (i32.const 0) $f)
                    (func $f (type $v) (loop (br_if 0 (i32.const 0))) {values} (throw $e))
                    (func (export "run") (result f64) (local $s f64)
                        (f64.const 1000)
                        (block $h (result {payload} {reference})
                            (try_table ({clause} $e $h) {throw}) unreachable)
                        {drop} {sum}
                        (f64.add (local.get $s))))"#
                );
                check(&source, &[], &[Value::F64(expected as f64)]);
            }
        }
    }
}

/// `$check` is small enough to be inlined, and throws through a call of its own.
#[test]
fn calls_in_an_inlined_function_are_covered() {
    let source = r#"(module
        (tag $e (param i32))
        (func $fail (param i32) (loop (br_if 0 (i32.const 0))) (throw $e (local.get 0)))
        (func $check (param $x i32) (result i32) (local $kept i32)
            (local.set $kept (i32.mul (local.get $x) (i32.const 3)))
            (block $fine
                (br_if $fine (i32.lt_u (local.get $x) (i32.const 10)))
                (call $fail (local.get $x))
                (if (i32.eq (local.get $x) (i32.const 99)) (then (call $fail (i32.const 0)))))
            (local.get $kept))
        (func (export "run") (param $x i32) (result i32) (local $before i32)
            (local.set $before (i32.add (local.get $x) (i32.const 1000)))
            (block $h (result i32)
                (try_table (result i32) (catch $e $h)
                    (call $check (local.get $x)) (i32.add (call $check (i32.const 1))))
                (return (i32.add (local.get $before))))
            (i32.sub (local.get $before))))"#;
    check(source, &[Value::I32(4)], &[Value::I32(12 + 3 + 1004)]);
    check(source, &[Value::I32(50)], &[Value::I32(50 - 1050)]);
}

/// What the label receives comes in registers, and a call is the first thing
/// there, so all of it is stored at once. Locals want the same registers.
#[test]
fn code_at_the_label_can_begin_with_a_call() {
    let source = r#"(module
        (tag $e (param f64 f64 f64 f64 f64 f64 i64 i64 i64 i32))
        (func $fail (param $x i32)
            (loop (br_if 0 (i32.const 0)))
            (throw $e (f64.const 1) (f64.const 2) (f64.const 3) (f64.const 4) (f64.const 5)
                (f64.const 6) (i64.const 7) (i64.const 8) (i64.const 9) (local.get $x)))
        (func $mix (param i64 i64 i64 i32) (result f64)
            (loop (br_if 0 (i32.const 0)))
            (f64.convert_i64_s (i64.add (i64.mul (local.get 0) (local.get 1))
                (i64.add (local.get 2) (i64.extend_i32_s (local.get 3))))))
        (func (export "run") (param $n i32) (result f64)
            (local $k i32) (local $a f64) (local $b f64) (local $c f64) (local $d f64) (local $i i64) (local $j i64)
            (local.set $a (f64.const 100)) (local.set $b (f64.const 200)) (local.set $j (i64.const 1))
            (loop $next
                (block $h (result f64 f64 f64 f64 f64 f64 i64 i64 i64 i32)
                    (try_table (catch $e $h) (call $fail (local.get $k)))
                    unreachable)
                (call $mix)
                f64.add f64.mul f64.add f64.sub f64.add f64.add
                (local.set $a (f64.add (local.get $a)))
                (local.set $b (f64.add (local.get $b) (local.get $a)))
                (local.set $c (f64.add (local.get $c) (local.get $b)))
                (local.set $d (f64.add (local.get $d) (local.get $c)))
                (local.set $i (i64.add (local.get $i) (local.get $j)))
                (local.set $j (i64.add (local.get $j) (local.get $i)))
                (br_if $next (i32.lt_u (local.tee $k (i32.add (local.get $k) (i32.const 1))) (local.get $n))))
            (f64.add (local.get $d) (f64.convert_i64_s (local.get $j)))))"#;
    // One round: 1 + (2 + (3 - (4 + 5 * (6 + 7 * 8 + 9 + k)))).
    let (mut a, mut b, mut c, mut d, mut i, mut j) = (100.0, 200.0, 0.0, 0.0, 0i64, 1i64);
    for k in 0..9 {
        a += 1.0 + (2.0 + (3.0 - (4.0 + 5.0 * (6.0 + f64::from(7 * 8 + 9 + k)))));
        b += a;
        c += b;
        d += c;
        i += j;
        j += i;
    }
    check(source, &[Value::I32(9)], &[Value::F64(d + j as f64)]);
}

/// Inner loops keep locals in registers across the call that throws. The
/// handler has to find their last values, not what the frame held before.
#[test]
fn locals_kept_across_the_call_are_current_in_the_handler() {
    let source = r#"(module
        (tag $e)
        (func $f (param i32) (loop (br_if 0 (i32.const 0))) (if (local.get 0) (then (throw $e))))
        (func (export "run") (param $n i32) (result i32) (local $k i32) (local $a i32) (local $i i32)
            (block $h
                (loop $outer
                    (local.set $i (i32.const 0))
                    (loop $inner
                        (local.set $k (i32.add (local.get $k) (i32.const 1)))
                        (local.set $a (i32.add (i32.mul (local.get $a) (i32.const 3)) (local.get $k)))
                        (try_table (catch $e $h) (call $f (i32.eq (local.get $k) (local.get $n))))
                        (local.set $a (i32.xor (local.get $a) (local.get $k)))
                        (local.set $i (i32.add (local.get $i) (i32.const 1)))
                        (br_if $inner (i32.lt_u (local.get $i) (i32.const 10))))
                    (br $outer)))
            (i32.add (i32.mul (local.get $a) (i32.const 1000)) (local.get $k))))"#;
    for n in [1, 2, 9, 1000] {
        let mut a = 0i32;
        for k in 1..=n {
            a = a.wrapping_mul(3).wrapping_add(k);
            a ^= if k < n { k } else { 0 };
        }
        let expected = a.wrapping_mul(1000).wrapping_add(n);
        check(source, &[Value::I32(n)], &[Value::I32(expected)]);
    }
}

/// `$late` is set on every path but the one through the handler, where it is
/// still zero, whatever `$scribble` has left in the frame before.
#[test]
fn a_local_the_throw_kept_from_being_set_is_zero() {
    let fill = |count: usize| {
        (0..count)
            .map(|index| format!("(local.set {index} (i64.const -1)) "))
            .collect::<String>()
    };
    let source = format!(
        r#"(module
        (tag $e) (memory 1)
        (func $throw (loop (br_if 0 (i32.const 0))) (throw $e))
        (func $scribble (result i64) (local {}) {} (call $nothing)
            (i64.add (local.get 0) (local.get 39)))
        (func $nothing (loop (br_if 0 (i32.const 0))))
        (func $late (result i32) (local $late i32)
            (block $h
                (try_table (catch $e $h) (call $throw) (local.set $late (i32.const 5)))
                (i32.store (i32.const 0) (local.get $late)))
            (local.get $late))
        (func (export "run") (result i32) (drop (call $scribble)) (call $late)))"#,
        "i64 ".repeat(40),
        fill(40)
    );
    check(&source, &[], &[Value::I32(0)]);
}

/// A caught exception goes at once if nobody has a reference to it. Its payload
/// does not, and neither does an exception that is caught again without asking
/// for the reference while a global, an outer handler or the host has one.
#[test]
fn a_catch_drops_nothing_that_is_still_in_use() {
    let source = r#"(module
        (type $v (func (result i32)))
        (tag $e (param i32 funcref externref))
        (table $slot 1 funcref)
        (global $kept (mut exnref) (ref.null exn))
        (func $answer (type $v) (i32.const 42))
        (elem declare func $answer)
        (func $throw (param i32 externref) (loop (br_if 0 (i32.const 0)))
            (throw $e (local.get 0) (ref.func $answer) (local.get 1)))
        (func $again (param exnref) (loop (br_if 0 (i32.const 0))) (throw_ref (local.get 0)))
        ;; Many more exceptions, which would take a place that was given up.
        (func $others (local $n i32)
            (loop $next
                (block $h (try_table (catch_all $h) (call $throw (i32.const -1) (ref.null extern))))
                (br_if $next (i32.lt_u (local.tee $n (i32.add (local.get $n) (i32.const 1)))
                    (i32.const 20)))))
        (func (export "payload") (param $x externref) (result i32 externref)
            (local $n i32) (local $f funcref) (local $r externref)
            (block $h (result i32 funcref externref)
                (try_table (catch $e $h) (call $throw (i32.const 5) (local.get $x))) unreachable)
            (local.set $r) (local.set $f) (local.set $n)
            (call $others)
            (table.set $slot (i32.const 0) (local.get $f))
            (i32.add (local.get $n) (call_indirect (type $v) (i32.const 0)))
            (local.get $r))
        (func (export "nested") (param $x externref) (result i32 externref)
            (local $n i32) (local $r externref) (local $exn exnref)
            (block $outer (result i32 funcref externref)
                (try_table (catch $e $outer)
                    (block $inner (result i32 funcref externref exnref)
                        (try_table (catch_ref $e $inner)
                            (call $throw (i32.const 6) (local.get $x)))
                        unreachable)
                    (local.set $exn) drop drop drop
                    (block $here (try_table (catch_all $here) (call $again (local.get $exn))))
                    (call $others)
                    (throw_ref (local.get $exn)))
                unreachable)
            (local.set $r) drop (local.set $n)
            (call $others)
            (block $last (result i32 funcref externref)
                (try_table (catch $e $last) (call $again (local.get $exn))) unreachable)
            (local.set $r) drop (i32.add (local.get $n))
            (local.get $r))
        (func (export "local") (param $x externref) (result i32 externref)
            (local $n i32) (local $r externref) (local $exn exnref)
            (block $h (result i32 funcref externref exnref)
                (try_table (catch_ref $e $h)
                    (throw $e (i32.const 9) (ref.null func) (local.get $x)))
                unreachable)
            (local.set $exn) drop drop drop
            (block $here (try_table (catch_all $here) (call $again (local.get $exn))))
            (call $others)
            (block $last (result i32 funcref externref)
                (try_table (catch $e $last) (call $again (local.get $exn))) unreachable)
            (local.set $r) drop (local.get $r))
        (func (export "keep") (param $x externref)
            (block $h (result exnref)
                (try_table (catch_all_ref $h) (call $throw (i32.const 7) (local.get $x))) unreachable)
            (global.set $kept))
        (func (export "use") (result i32 externref) (local $n i32) (local $r externref)
            (call $others)
            (block $h (result i32 funcref externref)
                (try_table (catch $e $h) (call $again (global.get $kept))) unreachable)
            (local.set $r) drop (local.set $n)
            (call $others)
            (local.get $n) (local.get $r))
        (func (export "escape") (param $x externref) (call $throw (i32.const 8) (local.get $x)))
        (func (export "catch") (param exnref)
            (block $h (try_table (catch_all $h) (call $again (local.get 0)))) (call $others)))"#;
    let host = |label| Value::Ref(RefValue::externref(label), RefType::externref());
    for &tier in Tier::ALL {
        let mut instance = instance(tier, source, &[]);
        let mut call = |name: &str, args: &[Value]| instance.invoke(name, args).expect(name);
        assert_eq!(
            call("payload", &[host(3)]),
            [Value::I32(47), host(3)],
            "{tier:?}"
        );
        assert_eq!(
            call("nested", &[host(4)]),
            [Value::I32(12), host(4)],
            "{tier:?}"
        );
        assert_eq!(
            call("local", &[host(7)]),
            [Value::I32(9), host(7)],
            "{tier:?}"
        );
        call("keep", &[host(5)]);
        for _ in 0..3 {
            assert_eq!(call("use", &[]), [Value::I32(7), host(5)], "{tier:?}");
        }
        // The host still has the exception after the guest has caught it.
        let error = instance.invoke("escape", &[host(6)]).expect_err("uncaught");
        let exception = error.exception().expect("an exception");
        let reference = Value::Ref(exception, RefType::exnref());
        for _ in 0..2 {
            instance
                .invoke("catch", &[reference.clone()])
                .expect("caught");
            let fields = instance.exception_fields(exception).expect("its payload");
            assert_eq!(
                (&fields[0], &fields[2]),
                (&Value::I32(8), &host(6)),
                "{tier:?}"
            );
        }
    }
}

/// Nothing limits how deep a module nests, so no pass may recurse into it.
#[test]
fn a_call_can_be_under_very_many_try_tables() {
    // RISC-V refuses functions whose jumps would have to reach beyond 1 MB.
    const DEPTH: u32 = if cfg!(any(target_arch = "riscv32", target_arch = "riscv64")) {
        4_000
    } else {
        20_000
    };
    let number = |mut value: u32| {
        let mut bytes = Vec::new();
        while value > 127 {
            bytes.push(value as u8 | 128);
            value >>= 7;
        }
        bytes.push(value as u8);
        bytes
    };
    let section =
        |id: u8, content: &[u8]| [&[id][..], &number(content.len() as u32), content].concat();
    // (block (try_table (catch 0 $block) .. (call 1) ..)), and a throw.
    let mut nest = vec![0, 0x02, 0x40];
    for depth in 0..DEPTH {
        nest.extend([0x1f, 0x40, 1, 0, 0]);
        nest.extend(number(depth));
    }
    nest.extend([0x10, 1]);
    nest.extend(vec![0x0b; DEPTH as usize + 2]);
    let throw = [0, 0x03, 0x40, 0x41, 0, 0x0d, 0, 0x0b, 0x08, 0, 0x0b];
    let bodies = [
        &[2],
        &number(nest.len() as u32)[..],
        &nest,
        &[throw.len() as u8],
        &throw,
    ];
    let wasm = [
        b"\0asm\x01\0\0\0".to_vec(),
        section(1, &[1, 0x60, 0, 0]),
        section(3, &[2, 0, 0]),
        section(13, &[1, 0, 0]),
        section(7, b"\x01\x03run\0\0"),
        section(10, &bodies.concat()),
    ]
    .concat();
    for &tier in Tier::ALL {
        let mut instance = Instance::new(&engine(tier), &wasm, &[]).expect("instance");
        instance.invoke("run", &[]).expect("caught");
    }
}

/// A handler tries only so many clauses before it hands over to the next one
/// out. Every clause of a deep nest still has to get its exceptions, with its
/// own payload and with the values that its label keeps below it.
#[test]
fn every_level_of_a_nest_catches_its_own_tag() {
    const LEVELS: usize = 20;
    for per_level in [1, 3, 10] {
        let count = LEVELS * per_level;
        let tags: String = (0..count)
            .map(|tag| format!("(tag $t{tag} (param i32))"))
            .collect();
        let throws: String = (0..count)
            .map(|tag| {
                format!(
                    "(if (i32.eq (local.get 0) (i32.const {tag}))
                    (then (throw $t{tag} (i32.const {}))))",
                    7 * tag
                )
            })
            .collect();
        // From the inside out: the value kept below each label is its level.
        let mut body = "(call $throw (local.get $x)) (return (i32.const -1))".to_string();
        for level in (0..LEVELS).rev() {
            let clauses: String = (0..per_level)
                .map(|clause| format!("(catch $t{} $h{level})", level * per_level + clause))
                .collect();
            body = format!(
                "(i32.const {level})
                 (block $h{level} (result i32) (try_table {clauses} {body}) unreachable)
                 (return (i32.add (i32.mul (i32.const 1000))))"
            );
        }
        let source = format!(
            r#"(module {tags} (tag $none (param i32))
            (func $throw (param i32) (loop (br_if 0 (i32.const 0))) {throws}
                (if (i32.eq (local.get 0) (i32.const -2)) (then (throw $none (i32.const 5)))))
            (func (export "run") (param $x i32) (result i32) {body}))"#
        );
        for &tier in Tier::ALL {
            let mut instance = instance(tier, &source, &[]);
            let mut run = |x: i32| instance.invoke("run", &[Value::I32(x)]);
            for tag in (0..count).step_by(per_level.div_ceil(2)) {
                // `level + payload * 1000`
                let expected = (tag / per_level + 7 * tag * 1000) as i32;
                assert_eq!(
                    run(tag as i32).unwrap(),
                    [Value::I32(expected)],
                    "{tier:?} {tag}"
                );
            }
            assert_eq!(run(-1).unwrap(), [Value::I32(-1)], "{tier:?}");
            assert!(run(-2).unwrap_err().is_exception(), "{tier:?}");
        }
    }
}
