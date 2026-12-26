use sf_nano_core::{Config, Engine, Import, InstanceId, Module, RuntimeWorld, Tier, Value};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

const GUEST: &str = r#"(module
    (import "host" "reenter" (func $reenter (param i32 i32) (result i32)))
    (import "host" "probe" (func $probe (param i32) (result i32)))
    (memory (export "memory") 1 4)
    (func $mid (param $depth i32) (param $seed i32) (result i32)
        (local $x i64) (local $y i32)
        (local.set $x (i64.mul (i64.extend_i32_u (local.get $seed)) (i64.const 1000003)))
        (local.set $y (i32.add (local.get $seed) (i32.const 17)))
        (i32.add
            (i32.add
                (local.get $y)
                (call $reenter (local.get $depth) (local.get $seed)))
            (i32.wrap_i64 (local.get $x))))
    (func $spin (export "spin") (param $depth i32) (param $seed i32) (result i32)
        (local $a i32) (local $b i64) (local $c i32)
        (local.set $a (i32.mul (local.get $seed) (i32.const 3)))
        (local.set $b (i64.extend_i32_u (i32.add (local.get $seed) (i32.const 7))))
        (local.set $c (i32.xor (local.get $seed) (i32.const 23130)))
        (if (result i32) (i32.eqz (local.get $depth))
            (then (local.get $a))
            (else
                (i32.add
                    (i32.add
                        (local.get $a)
                        (call $mid
                            (i32.sub (local.get $depth) (i32.const 1))
                            (i32.add (local.get $seed) (i32.const 1))))
                    (i32.add (i32.wrap_i64 (local.get $b)) (local.get $c))))))
    (func (export "fail") (result i32) unreachable)
    (func (export "wild") (result i32) (i32.load (i32.const -8)))
    (func (export "grow") (result i32) (memory.grow (i32.const 1)))
    (func (export "survive") (param $mode i32) (param $seed i32) (result i32)
        (local $kept i32)
        (local.set $kept (i32.mul (local.get $seed) (i32.const 31)))
        (i32.add
            (i32.add (local.get $kept) (call $probe (local.get $mode)))
            (local.get $seed)))
    (func (export "touch_grown") (result i32)
        (drop (call $probe (i32.const 3)))
        (i32.store (i32.const 65544) (i32.const 4242))
        (i32.add (i32.load (i32.const 65544)) (memory.size))))"#;

const SPIN: usize = 3;
const FAIL: usize = 4;
const WILD: usize = 5;
const GROW: usize = 6;

fn expected_spin(depth: i32, seed: i32) -> i32 {
    let a = seed.wrapping_mul(3);
    if depth == 0 {
        return a;
    }
    let b = seed.wrapping_add(7);
    let c = seed ^ 23130;
    a.wrapping_add(expected_mid(depth - 1, seed.wrapping_add(1)))
        .wrapping_add(b.wrapping_add(c))
}

fn expected_mid(depth: i32, seed: i32) -> i32 {
    let x = (seed as u32 as i64).wrapping_mul(1000003) as i32;
    seed.wrapping_add(17)
        .wrapping_add(expected_spin(depth, seed))
        .wrapping_add(x)
}

struct Guest {
    world: Rc<RefCell<RuntimeWorld>>,
    id: InstanceId,
    probes: Rc<Cell<u32>>,
}

fn guest(config: Config) -> Guest {
    let engine = Engine::new(config).unwrap();
    let world = Rc::new(RefCell::new(RuntimeWorld::new()));
    let target = Rc::new(Cell::new(None::<InstanceId>));
    let probes = Rc::new(Cell::new(0));

    let reenter = {
        let handle = world.borrow().handle();
        let target = Rc::clone(&target);
        Import::func("host", "reenter", move |_, args, results| {
            let id = target.get().unwrap();
            let out = handle.invoke(id, SPIN, args)?;
            results[0] = out[0];
            Ok(())
        })
    };
    let probe = {
        let handle = world.borrow().handle();
        let target = Rc::clone(&target);
        let probes = Rc::clone(&probes);
        Import::func("host", "probe", move |_, args, results| {
            let id = target.get().unwrap();
            probes.set(probes.get() + 1);
            let outcome = match args[0] {
                Value::I32(1) => handle.invoke(id, FAIL, &[]),
                Value::I32(2) => handle.invoke(id, WILD, &[]),
                Value::I32(3) => handle.invoke(id, GROW, &[]),
                _ => Ok(vec![Value::I32(0)].into()),
            };
            results[0] = Value::I32(match outcome {
                Ok(values) => match values[0] {
                    Value::I32(value) => value,
                    _ => unreachable!(),
                },
                Err(_) => 1000,
            });
            Ok(())
        })
    };

    let wasm = wat::parse_str(GUEST).unwrap();
    let id = world
        .borrow_mut()
        .instantiate(
            &engine,
            Module::new("guest", &wasm).unwrap(),
            &[reenter, probe],
        )
        .unwrap();
    target.set(Some(id));
    Guest { world, id, probes }
}

fn invoke(
    guest: &Guest,
    name: &str,
    args: &[Value],
) -> Result<Vec<Value>, sf_nano_core::WasmError> {
    let handle = guest.world.borrow().handle();
    let index = match name {
        "spin" => SPIN,
        "survive" => 7,
        "touch_grown" => 8,
        _ => unreachable!(),
    };
    handle
        .invoke(guest.id, index, args)
        .map(|values| values.to_vec())
}

fn on_deep_stack(run: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn nested_activations_keep_every_suspended_frame() {
    on_deep_stack(|| {
        for &tier in Tier::ALL {
            let guest = guest(Config::new().tier(tier));
            for (depth, seed) in [(0, 5), (1, 9), (2, -4), (7, 1234), (40, 77), (300, 3)] {
                let out = invoke(&guest, "spin", &[Value::I32(depth), Value::I32(seed)]).unwrap();
                assert_eq!(
                    out,
                    [Value::I32(expected_spin(depth, seed))],
                    "{tier:?} depth={depth}"
                );
            }
        }
    });
}

#[test]
fn a_nested_trap_leaves_the_suspended_activation_intact() {
    for &tier in Tier::ALL {
        let guest = guest(Config::new().tier(tier));
        for mode in [0, 1, 2, 1, 0, 2] {
            let seed = 11 + mode;
            let out = invoke(&guest, "survive", &[Value::I32(mode), Value::I32(seed)]).unwrap();
            let probed = if mode == 0 { 0 } else { 1000 };
            assert_eq!(
                out,
                [Value::I32(seed * 31 + probed + seed)],
                "{tier:?} mode={mode}"
            );
        }
        assert_eq!(guest.probes.get(), 6);
    }
}

#[test]
fn memory_grown_by_a_nested_activation_is_visible_to_its_caller() {
    for &tier in Tier::ALL {
        let guest = guest(Config::new().tier(tier));
        let out = invoke(&guest, "touch_grown", &[]).unwrap();
        assert_eq!(out, [Value::I32(4242 + 2)], "{tier:?}");
    }
}

#[test]
fn recursion_through_the_host_is_bounded_by_one_stack() {
    on_deep_stack(|| {
        for &tier in Tier::ALL {
            let guest = guest(Config::new().tier(tier).wasm_stack_bytes(64 * 1024));
            let runaway = invoke(&guest, "spin", &[Value::I32(1_000_000), Value::I32(1)]);
            assert!(runaway.is_err(), "{tier:?}");
            let out = invoke(&guest, "spin", &[Value::I32(12), Value::I32(6)]).unwrap();
            assert_eq!(out, [Value::I32(expected_spin(12, 6))], "{tier:?}");
        }
    });
}

/// The guest needs no operand stack at all, so only the depth can end this:
/// through one instance, and through two that call each other.
#[cfg(sf_interp)]
#[test]
fn recursion_without_any_operands_ends_too() {
    const F: usize = 1;
    let wasm =
        wat::parse_str(r#"(module (import "h" "h" (func $h)) (func (export "f") (call $h)))"#)
            .unwrap();
    on_deep_stack(move || {
        for instances in [1, 2] {
            let engine = Engine::new(Config::new().tier(Tier::Interp)).unwrap();
            let mut world = RuntimeWorld::new();
            let ids = Rc::new(RefCell::new(Vec::<InstanceId>::new()));
            let depth = Rc::new(Cell::new(0));
            for this in 0..instances {
                let (handle, peers, calls) = (world.handle(), Rc::clone(&ids), Rc::clone(&depth));
                let host = Import::func("h", "h", move |_, _, _| {
                    calls.set(calls.get() + 1);
                    let next = peers.borrow()[(this + 1) % instances];
                    handle.call(next, F, &[], &mut [])
                });
                let module = Module::new("guest", &wasm).unwrap();
                let id = world.instantiate(&engine, module, &[host]).unwrap();
                ids.borrow_mut().push(id);
            }
            let first = ids.borrow()[0];
            for _ in 0..2 {
                depth.set(0);
                assert!(world.handle().call(first, F, &[], &mut []).is_err());
                assert!(depth.get() > 300, "{}", depth.get());
            }
        }
    });
}

/// Two instances with stacks of their own size call each other through the
/// host. Every level keeps values across the call, and some levels catch what
/// a deeper one throws.
#[test]
fn nested_calls_and_exceptions_leave_waiting_frames_alone() {
    const STEP: usize = 1;
    let wasm = wat::parse_str(
        r#"(module
        (import "h" "next" (func $next (param i32 i32) (result i32)))
        (tag $odd (param i32))
        (func (export "step") (param $depth i32) (param $seed i32) (result i32)
            (local $a i32) (local $b i64)
            (local.set $a (i32.mul (local.get $seed) (i32.const 7)))
            (local.set $b (i64.extend_i32_s (i32.add (local.get $seed) (local.get $depth))))
            (if (i32.eqz (local.get $depth)) (then (return (local.get $a))))
            (i32.add
                (i32.add (local.get $a) (i32.wrap_i64 (local.get $b)))
                (call $guarded (i32.sub (local.get $depth) (i32.const 1)) (local.get $a))))
        (func $guarded (param $depth i32) (param $seed i32) (result i32)
            (local $kept i32)
            (local.set $kept (i32.xor (local.get $seed) (i32.const 0x5a5a)))
            (i32.add
                (local.get $kept)
                (block $caught (result i32)
                    (try_table (result i32) (catch $odd $caught)
                        (call $next (local.get $depth) (i32.add (local.get $seed) (i32.const 1)))
                        (if (i32.eqz (i32.rem_u (local.get $depth) (i32.const 3)))
                            (then (throw $odd (local.get $depth))))))))
    )"#,
    )
    .unwrap();
    /// Without std the interpreter counts nested calls, and a small operand
    /// stack leaves it few.
    const DEEPEST: i32 = if cfg!(sf_has_std) { 200 } else { 12 };
    fn step(depth: i32, seed: i32) -> i32 {
        let a = seed.wrapping_mul(7);
        if depth == 0 {
            return a;
        }
        let depth = depth - 1;
        let next = step(depth, a.wrapping_add(1));
        let inner = if depth % 3 == 0 { depth } else { next };
        a.wrapping_add(seed.wrapping_add(depth + 1))
            .wrapping_add((a ^ 0x5a5a).wrapping_add(inner))
    }
    on_deep_stack(move || {
        for &tier in Tier::ALL {
            let mut world = RuntimeWorld::new();
            let ids = Rc::new(RefCell::new(Vec::<InstanceId>::new()));
            for (this, stack) in [64 * 1024, 1024 * 1024].into_iter().enumerate() {
                let engine = Engine::new(Config::new().tier(tier).wasm_stack_bytes(stack)).unwrap();
                let (handle, peers) = (world.handle(), Rc::clone(&ids));
                let host = Import::func("h", "next", move |_, args, results| {
                    let next = peers.borrow()[1 - this];
                    results[0] = handle.invoke(next, STEP, args)?[0].clone();
                    Ok(())
                });
                let module = Module::new("step", &wasm).unwrap();
                let id = world.instantiate(&engine, module, &[host]).unwrap();
                ids.borrow_mut().push(id);
            }
            let first = ids.borrow()[0];
            for depth in [0, 1, 2, 3, 4, 9, 50, 200] {
                let depth = depth.min(DEEPEST);
                let args = [Value::I32(depth), Value::I32(3)];
                let result = world.handle().invoke(first, STEP, &args).unwrap();
                assert_eq!(result[0], Value::I32(step(depth, 3)), "{tier:?} {depth}");
            }
            // The smaller stack ends this, and both work afterwards.
            let endless = [Value::I32(1_000_000), Value::I32(3)];
            assert!(world.handle().invoke(first, STEP, &endless).is_err());
            for id in ids.borrow().iter() {
                let depth = DEEPEST.min(20);
                let args = [Value::I32(depth), Value::I32(5)];
                let result = world.handle().invoke(*id, STEP, &args).unwrap();
                assert_eq!(result[0], Value::I32(step(depth, 5)), "{tier:?} afterwards");
            }
        }
    });
}
