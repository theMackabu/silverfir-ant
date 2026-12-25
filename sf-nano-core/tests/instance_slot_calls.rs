//! `Instance::call_slots`, whose second call takes a shorter way than the first.

use std::cell::{Cell, OnceCell};
use std::rc::Rc;

use sf_nano_core::value_type::ValueType::{self, I32};
use sf_nano_core::{
    Config, Engine, FunctionType, Import, Instance, Module, RuntimeWorld, Tier, WasmError,
};

fn instance(tier: Tier, wat: &str, imports: &[Import]) -> Instance {
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    Instance::new(&engine, &wat::parse_str(wat).unwrap(), imports).unwrap()
}

fn import(
    name: &str,
    params: &[ValueType],
    results: &[ValueType],
    f: impl Fn(&[u64], &mut [u64]) -> Result<(), WasmError> + 'static,
) -> Import {
    let ty = FunctionType::new(params.to_vec(), results.to_vec());
    Import::func_slots("m", name, f, ty).unwrap()
}

#[test]
fn values_of_all_types_pass_unchanged() {
    for &tier in Tier::ALL {
        let instance = instance(
            tier,
            r#"(module (func (param i32 i64 f32 f64) (result f64 f32 i64 i32)
                (local.get 3) (local.get 2) (local.get 1) (local.get 0)))"#,
            &[],
        );
        let float = u64::from(1.5f32.to_bits());
        for round in 0..3 {
            let mut out = [u64::MAX; 4];
            // The upper half of a 32-bit value is not part of it.
            let args = [u64::MAX - round, 7 << 40, float | 9 << 32, 2.5f64.to_bits()];
            instance.call_slots(0, &args, &mut out).unwrap();
            let int = u64::from(u32::MAX) - round;
            assert_eq!(out, [args[3], float, args[1], int], "{tier:?} {round}");
        }
    }
}

#[test]
fn every_one_of_many_results_keeps_to_its_type() {
    for &tier in Tier::ALL {
        for count in [1, 63, 64, 65, 130, 1000] {
            // The upper half of a slot may still hold that of the i64.
            let result = |i: usize| match i % 3 {
                0 => ("i32 ", "(i32.wrap_i64 (local.get 0))"),
                1 => ("i64 ", "(local.get 0)"),
                _ => ("f32 ", "(f32.reinterpret_i32 (i32.wrap_i64 (local.get 0)))"),
            };
            let (types, values): (String, String) = (0..count).map(result).unzip();
            let wat = format!("(module (func (param i64) (result {types}) {values}))");
            let instance = instance(tier, &wat, &[]);
            let value = 0x1234_5678_3fc0_0001;
            let expected: Vec<u64> = (0..count)
                .map(|i| if i % 3 == 1 { value } else { 0x3fc0_0001 })
                .collect();
            for round in 0..3 {
                let mut out = vec![u64::MAX; count];
                instance.call_slots(0, &[value], &mut out).unwrap();
                assert_eq!(out, expected, "{tier:?}: call {round}, {count} results");
            }
        }
    }
}

#[test]
fn wrong_calls_are_refused_every_time() {
    for &tier in Tier::ALL {
        let instance = instance(
            tier,
            r#"(module (func (param i32) (result i32) (local.get 0))
                (func (param externref)) (func (result externref) (ref.null extern)))"#,
            &[],
        );
        for _ in 0..3 {
            let call = |index, args: &[u64], results| {
                instance.call_slots(index, args, &mut vec![0; results])
            };
            assert!(call(0, &[1], 1).is_ok(), "{tier:?}");
            assert!(call(0, &[], 1).is_err(), "{tier:?}: no argument");
            assert!(call(0, &[1, 2], 1).is_err(), "{tier:?}: two arguments");
            assert!(call(0, &[1], 0).is_err(), "{tier:?}: no result");
            assert!(call(1, &[0], 0).is_err(), "{tier:?}: takes a reference");
            assert!(call(2, &[], 1).is_err(), "{tier:?}: returns a reference");
            assert!(call(3, &[], 0).is_err(), "{tier:?}: no such function");
        }
    }
}

#[test]
fn a_call_after_a_trap_works() {
    for &tier in Tier::ALL {
        let fail = import("fail", &[], &[], |_, _| Err(WasmError::trap("host")));
        let instance = instance(
            tier,
            r#"(module (import "m" "fail" (func $fail)) (memory 1) (tag $t)
                (func (param i32) (result i32) (i32.load (local.get 0)))
                (func unreachable) (func (call $fail)) (func (throw $t))
                (func $deep (export "deep") (result i32) (i32.add (call $deep) (i32.const 1))))"#,
            &[fail],
        );
        for round in 0..3 {
            for (index, args) in [(1, &[1 << 20][..]), (2, &[]), (3, &[]), (4, &[]), (5, &[])] {
                let mut out = [0];
                let results = usize::from(index == 1 || index == 5);
                let trap = instance.call_slots(index, args, &mut out[..results]);
                assert!(trap.is_err(), "{tier:?} {round}: function {index}");
                let after = instance.call_slots(1, &[8], &mut out);
                assert_eq!(
                    (after, out),
                    (Ok(()), [0]),
                    "{tier:?} {round}: after {index}"
                );
            }
        }
    }
}

#[test]
fn calls_nest_through_the_host() {
    for &tier in Tier::ALL {
        let guest: Rc<OnceCell<Instance>> = Rc::default();
        let grown = Rc::new(Cell::new(0));
        let (weak, count) = (Rc::downgrade(&guest), Rc::clone(&grown));
        let back = import("back", &[I32], &[I32], move |args, results| {
            let guest = weak.upgrade().unwrap();
            let guest = guest.get().unwrap();
            // A trap further inside does not disturb the calls that wait.
            assert!(guest.call_slots(2, &[], &mut []).is_err());
            if args[0] as u32 % 8 == 0 {
                guest.call_slots(3, &[], &mut [0]).unwrap();
                count.set(count.get() + 1);
            }
            guest.call_slots(1, &[u64::from(args[0] as u32)], results)
        });
        // Keeps a value in a local and one in memory across the nested call.
        let wat = r#"(module (import "m" "back" (func $back (param i32) (result i32)))
            (memory 1)
            (func (param $n i32) (result i32) (local $kept i32)
                (if (i32.eqz (local.get $n)) (then (return (i32.const 0))))
                (local.set $kept (i32.mul (local.get $n) (i32.const 3)))
                (i32.store (i32.mul (local.get $n) (i32.const 4)) (local.get $n))
                (i32.add (call $back (i32.sub (local.get $n) (i32.const 1)))
                    (i32.sub (i32.sub (local.get $kept)
                            (i32.load (i32.mul (local.get $n) (i32.const 4))))
                        (local.get $n))))
            (func unreachable)
            (func (result i32) (memory.grow (i32.const 1))))"#;
        assert!(guest.set(instance(tier, wat, &[back])).is_ok());
        for _ in 0..3 {
            let mut sum = [0];
            guest.get().unwrap().call_slots(1, &[40], &mut sum).unwrap();
            assert_eq!(sum, [820], "{tier:?}");
        }
        assert_eq!(grown.get(), 15, "{tier:?}");
    }
}

#[test]
fn both_functions_of_one_instance_and_two_instances_take_turns() {
    for &tier in Tier::ALL {
        let wat = |value: i64| {
            format!(
                "(module (global $g (mut i64) (i64.const {value}))
                    (func (result i64) (global.get $g))
                    (func (param f32 f64) (result f64)
                        (global.set $g (i64.add (global.get $g) (i64.const 1)))
                        (f64.add (f64.promote_f32 (local.get 0)) (local.get 1))))"
            )
        };
        let (one, two) = (
            instance(tier, &wat(100), &[]),
            instance(tier, &wat(200), &[]),
        );
        for round in 0..5 {
            for (instance, start) in [(&one, 100), (&two, 200)] {
                let mut out = [0];
                instance.call_slots(0, &[], &mut out).unwrap();
                assert_eq!(out, [start + round], "{tier:?}");
                let args = [u64::from(0.5f32.to_bits()), 2.0f64.to_bits()];
                instance.call_slots(1, &args, &mut out).unwrap();
                assert_eq!(f64::from_bits(out[0]), 2.5, "{tier:?}");
            }
        }
    }
}

/// What a nested call ran into is over once the host has dealt with it.
#[test]
fn a_trap_that_the_host_handles_stays_inside() {
    for &tier in Tier::ALL {
        let guest: Rc<OnceCell<Instance>> = Rc::default();
        let weak = Rc::downgrade(&guest);
        let back = import("back", &[I32], &[I32], move |args, results| {
            let guest = weak.upgrade().unwrap();
            let mut out = [0];
            let trap = guest.get().unwrap().call_slots(2, args, &mut out);
            results[0] = if trap.is_err() { 42 } else { 7 };
            Ok(())
        });
        let wat = r#"(module (import "m" "back" (func $back (param i32) (result i32)))
            (memory 1)
            (func (param i32) (result i32) (call $back (local.get 0)))
            (func (param i32) (result i32) (i32.load (local.get 0)))
            (func $deep (param i32) (result i32)
                (i32.add (call $deep (local.get 0)) (i32.const 1))))"#;
        assert!(guest.set(instance(tier, wat, &[back])).is_ok());
        let guest = guest.get().unwrap();
        for round in 0..3 {
            for (address, expected) in [(1 << 20, 42), (0, 7)] {
                let mut out = [0];
                let result = guest.call_slots(1, &[address], &mut out);
                assert_eq!((result, out), (Ok(()), [expected]), "{tier:?} {round}");
            }
            assert!(guest.call_slots(3, &[0], &mut [0]).is_err(), "{tier:?}");
        }
    }
}

#[test]
fn a_missing_function_is_the_same_error_everywhere() {
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let module = Module::new("m", &wat::parse_str("(module (func))").unwrap()).unwrap();
        let world = RuntimeWorld::new();
        let (id, instance) = world.instantiate_owned(&engine, module, &[]).unwrap();
        for index in [1, usize::MAX] {
            let expected = Err(WasmError::invalid("function index out of range"));
            assert_eq!(
                instance.call_slots(index, &[], &mut []),
                expected,
                "{tier:?}"
            );
            let through_world = world.handle().call_slots(id, index, &[], &mut []);
            assert_eq!(through_world, expected, "{tier:?}");
        }
    }
}
