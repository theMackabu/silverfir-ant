//! Guests that recurse without end trap before the thread's own stack does.
//! A miss here is not a failed assertion but a crash of the test process.
//! Without std the end of the stack is unknown and nothing is limited.
#![cfg(sf_has_std)]

use sf_nano_core::{
    Config, Engine, Import, Instance, InstanceId, Module, RuntimeWorld, Tier, Value, WasmError,
};
use std::{cell::Cell, cell::RefCell, rc::Rc};

fn on_thread<R: Send + 'static>(kib: usize, run: impl FnOnce() -> R + Send + 'static) -> R {
    let builder = std::thread::Builder::new().stack_size(kib << 10);
    builder.spawn(run).unwrap().join().unwrap()
}

fn engine(tier: Tier) -> Engine {
    Engine::new(Config::new().tier(tier)).unwrap()
}

/// Functions that recurse without end from inside a loop, with `gp` integers
/// and `fp` floats or vectors live across the call. Those end up in registers
/// that every level saves on the native stack.
fn recursive_shapes() -> Vec<(String, Vec<u8>)> {
    let mut shapes = Vec::new();
    for (ty, add) in [("f64", "f64.add"), ("v128", "f64x2.add")] {
        for gp in [0, 1, 2, 3, 4, 6, 8, 10] {
            for fp in [0, 1, 2, 4, 6, 8, 10] {
                if ty == "v128"
                    && (fp == 0 || !cfg!(any(target_arch = "x86_64", target_arch = "aarch64")))
                {
                    continue;
                }
                let locals: String = (0..gp)
                    .map(|i| format!("(local $g{i} i64)"))
                    .chain((0..fp).map(|i| format!("(local $f{i} {ty})")))
                    .collect();
                let work: String = (0..gp)
                    .map(|i| {
                        format!("(local.set $g{i} (i64.add (local.get $g{i}) (local.get $g{i})))")
                    })
                    .chain((0..fp).map(|i| {
                        format!("(local.set $f{i} ({add} (local.get $f{i}) (local.get $f{i})))")
                    }))
                    .collect();
                let used: String = (0..gp)
                    .map(|i| format!("(global.set $a (local.get $g{i}))"))
                    .chain((0..fp).map(|i| format!("(global.set $b (local.get $f{i}))")))
                    .collect();
                let zero = if ty == "f64" {
                    "f64.const 0"
                } else {
                    "v128.const i64x2 0 0"
                };
                let wat = format!(
                    r#"(module
                    (global $a (mut i64) (i64.const 0)) (global $b (mut {ty}) ({zero}))
                    (func $f (export "f") {locals} (local $n i32)
                        {work}
                        (loop {work} (call $f) {work} {work}
                            (local.set $n (i32.add (local.get $n) (i32.const 1)))
                            (br_if 0 (i32.lt_u (local.get $n) (i32.const 9))))
                        {used}))"#
                );
                shapes.push((format!("{ty} {gp} {fp}"), wat::parse_str(wat).unwrap()));
            }
        }
    }
    for (name, functions) in [
        ("nothing", r#"(func $f (export "f") (call $f))"#),
        (
            "two",
            r#"(func $f (export "f") (call $g)) (func $g (call $f) (call $f))"#,
        ),
        (
            "table",
            r#"(table 1 funcref) (elem (i32.const 0) $f)
               (func $f (export "f") (call_indirect (i32.const 0)))"#,
        ),
        (
            "tail call between calls",
            r#"(func $f (export "f") (call $g)) (func $g (return_call $f))"#,
        ),
    ] {
        shapes.push((
            name.into(),
            wat::parse_str(format!("(module {functions})")).unwrap(),
        ));
    }
    shapes
}

#[test]
fn endless_recursion_traps_on_any_thread() {
    for kib in [192, 512, 1024, 2048] {
        on_thread(kib, || {
            for (name, wasm) in recursive_shapes() {
                // The interpreter has no vectors.
                let simd = |tier: &&Tier| tier.as_str() == "jit" || !name.starts_with("v128");
                for &tier in Tier::ALL.iter().filter(simd) {
                    let mut instance = Instance::new(&engine(tier), &wasm, &[]).unwrap();
                    for _ in 0..2 {
                        assert!(instance.invoke("f", &[]).is_err(), "{tier:?} {name}");
                    }
                }
            }
        });
    }
}

const REENTRANT: &str = r#"(module (import "h" "h" (func $h)) (func (export "f") (call $h)))"#;

/// The guest calls the host, which calls the next of `instances` guests.
fn recurse_through_host(tier: Tier, instances: usize) -> (WasmError, u32) {
    let wasm = wat::parse_str(REENTRANT).unwrap();
    let mut world = RuntimeWorld::new();
    let ids = Rc::new(RefCell::new(Vec::<InstanceId>::new()));
    let depth = Rc::new(Cell::new(0));
    for this in 0..instances {
        let (handle, peers, calls) = (world.handle(), Rc::clone(&ids), Rc::clone(&depth));
        let host = Import::func("h", "h", move |_, _, _| {
            calls.set(calls.get() + 1);
            let next = peers.borrow()[(this + 1) % instances];
            handle.call(next, 1, &[], &mut [])
        });
        let module = Module::new("guest", &wasm).unwrap();
        let id = world.instantiate(&engine(tier), module, &[host]).unwrap();
        ids.borrow_mut().push(id);
    }
    let first = ids.borrow()[0];
    let error = world.handle().call(first, 1, &[], &mut []).unwrap_err();
    (error, depth.get())
}

#[test]
fn recursion_through_the_host_traps_on_any_thread() {
    for kib in [512, 8192] {
        on_thread(kib, move || {
            for &tier in Tier::ALL {
                for instances in [1, 2] {
                    let (error, depth) = recurse_through_host(tier, instances);
                    assert!(
                        depth > 8,
                        "{tier:?} {instances} {kib}: {depth} levels, {error}"
                    );
                }
            }
        });
    }
}

/// Two modules whose functions call each other through a shared table, one of
/// them with many values to save at every level.
#[test]
fn recursion_between_linked_instances_traps_on_any_thread() {
    let work: String = (0..8)
        .map(|i| format!("(local.set $f{i} (f64.add (local.get $f{i}) (local.get $f{i})))"))
        .collect();
    let locals: String = (0..8).map(|i| format!("(local $f{i} f64)")).collect();
    let first = wat::parse_str(
        r#"(module (table (export "t") 2 funcref) (elem (i32.const 0) $f)
            (func $f (export "f") (call_indirect (i32.const 1))))"#,
    )
    .unwrap();
    let second = wat::parse_str(format!(
        r#"(module (import "a" "t" (table 2 funcref)) (elem (i32.const 1) $g)
            (func $g {locals} (local $n i32)
                (loop {work} (call_indirect (i32.const 0)) {work}
                    (local.set $n (i32.add (local.get $n) (i32.const 1)))
                    (br_if 0 (i32.lt_u (local.get $n) (i32.const 9))))))"#
    ))
    .unwrap();
    for kib in [512, 8192] {
        let (first, second) = (first.clone(), second.clone());
        on_thread(kib, move || {
            for &tier in Tier::ALL {
                let mut world = RuntimeWorld::new();
                let module = Module::new("a", &first).unwrap();
                let a = world.instantiate(&engine(tier), module, &[]).unwrap();
                let table = Import::new(
                    "a",
                    "t",
                    world.instance(a).unwrap().get_export("t").unwrap().unwrap(),
                );
                let module = Module::new("b", &second).unwrap();
                world.instantiate(&engine(tier), module, &[table]).unwrap();
                assert!(world.invoke(a, "f", &[]).is_err(), "{tier:?} {kib}");
            }
        });
    }
}

/// Recurse as deep as the thread allows, then throw at the bottom and catch
/// one level up, and again at every level on the way back.
#[test]
fn exceptions_are_caught_next_to_the_limit() {
    let wasm = wat::parse_str(
        r#"(module (tag $e (param i32))
            (func $f (export "f") (param $left i32) (result i32)
                (if (i32.eqz (local.get $left)) (then (throw $e (i32.const 1))))
                (block $caught (result i32)
                    (try_table (catch $e $caught)
                        (drop (call $f (i32.sub (local.get $left) (i32.const 1)))))
                    (unreachable))
                (throw $e (i32.add (i32.const 1))))
            (func (export "run") (param $depth i32) (result i32)
                (block $caught (result i32)
                    (try_table (catch $e $caught)
                        (drop (call $f (local.get $depth))))
                    (unreachable))))"#,
    )
    .unwrap();
    for kib in [256, 512, 8192] {
        let wasm = wasm.clone();
        on_thread(kib, move || {
            for &tier in Tier::ALL {
                let mut instance = Instance::new(&engine(tier), &wasm, &[]).unwrap();
                let mut run = |depth: i32| {
                    let result = instance.invoke("run", &[Value::I32(depth)]);
                    result.ok().map(|values| values[0] == Value::I32(depth + 1))
                };
                // The JIT does not catch what a called function throws. At any
                // depth, that must end in an error.
                if tier.as_str() == "jit" {
                    for depth in (0..20).map(|n| 1 << n) {
                        for depth in depth..depth + 20 {
                            assert_eq!(run(depth), None, "{kib} {depth}");
                        }
                    }
                    continue;
                }
                let (mut fits, mut overflows) = (1, 1 << 20);
                while overflows - fits > 1 {
                    let middle = (fits + overflows) / 2;
                    match run(middle) {
                        Some(right) => {
                            assert!(right, "{tier:?} {kib} {middle}");
                            fits = middle;
                        }
                        None => overflows = middle,
                    }
                }
                assert!(fits > 500, "{tier:?} {kib}: {fits}");
                for depth in fits - 20..=fits {
                    assert_eq!(run(depth), Some(true), "{tier:?} {kib} {depth}");
                }
            }
        });
    }
}

#[test]
fn a_roomy_thread_gives_the_whole_wasm_stack() {
    let wasm = wat::parse_str(
        r#"(module (global $n (export "n") (mut i32) (i32.const 0))
            (func $f (export "f")
                (global.set $n (i32.add (global.get $n) (i32.const 1))) (call $f))
            (func (export "count") (result i32) (global.get $n)))"#,
    )
    .unwrap();
    let depth = |kib| {
        let wasm = wasm.clone();
        on_thread(kib, move || {
            let depths = Tier::ALL.iter().map(|&tier| {
                let mut instance = Instance::new(&engine(tier), &wasm, &[]).unwrap();
                assert!(instance.invoke("f", &[]).is_err());
                format!("{:?}", instance.invoke("count", &[]).unwrap())
            });
            depths.collect::<Vec<_>>()
        })
    };
    assert_eq!(depth(8192), depth(65536));
}

#[test]
fn the_reserve_is_left_free() {
    on_thread(1024, || {
        let wasm = wat::parse_str(r#"(module (func (export "f")))"#).unwrap();
        for &tier in Tier::ALL {
            for (reserve, runs) in [(512 << 10, true), (2 << 20, false)] {
                let config = Config::new().tier(tier).native_stack_reserve_bytes(reserve);
                let engine = Engine::new(config).unwrap();
                let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
                assert_eq!(
                    instance.invoke("f", &[]).is_ok(),
                    runs,
                    "{tier:?} {reserve}"
                );
            }
        }
    });
}

/// On a stack that is not the thread's own nothing is known about its end, so
/// guests run as they would without this protection.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn guests_run_on_a_stack_of_the_embedder() {
    extern "C" fn run() {
        let wasm = wat::parse_str(
            r#"(module (func $f (export "f") (param i32) (result i32)
                (if (result i32) (local.get 0)
                    (then (i32.add (call $f (i32.sub (local.get 0) (i32.const 1))) (i32.const 1)))
                    (else (i32.const 0)))))"#,
        )
        .unwrap();
        for &tier in Tier::ALL {
            let mut instance = Instance::new(&engine(tier), &wasm, &[]).unwrap();
            let values = instance.invoke("f", &[Value::I32(2_000)]).unwrap();
            assert_eq!(values.as_slice(), &[Value::I32(2_000)]);
        }
    }
    let mut stack = vec![0u128; (8 << 20) / 16];
    let top = stack.as_mut_ptr_range().end;
    // Safety: `run` returns normally, and the old stack pointer is kept in a
    // register that it preserves.
    unsafe {
        core::arch::asm!(
            "mov r12, rsp", "mov rsp, {top}", "call {run}", "mov rsp, r12",
            top = in(reg) top, run = sym run, out("r12") _, clobber_abi("C"),
        );
    }
}
