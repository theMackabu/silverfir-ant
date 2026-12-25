use sf_nano_core::value_type::ValueType;
use sf_nano_core::{
    Config, Engine, FunctionType, Import, InstanceId, Limits, Module, RuntimeWorld, Tier, Value,
    WorldAccess,
};
use std::{cell::Cell, rc::Rc};

const GUEST: &str = r#"(module
    (type $mix (func (param i32 i64 f32 f64) (result f64)))
    (import "host" "mix" (func $mix (type $mix)))
    (import "host" "pair" (func $pair (param i32) (result i32 i64)))
    (import "host" "tick" (func $tick))
    (table 1 funcref)
    (elem (i32.const 0) $mix)
    (func (export "direct") (type $mix)
        (call $mix (local.get 0) (local.get 1) (local.get 2) (local.get 3)))
    (func (export "indirect") (type $mix)
        (call_indirect (type $mix)
            (local.get 0) (local.get 1) (local.get 2) (local.get 3) (i32.const 0)))
    (func (export "echo_i32") (param i32) (result i32) (local.get 0))
    (func (export "echo_i64") (param i64) (result i64) (local.get 0))
    (func (export "echo_f32") (param f32) (result f32) (local.get 0))
    (func (export "echo_f64") (param f64) (result f64) (local.get 0))
    (func (export "widen") (param i32) (result i64) (i64.extend_i32_s (local.get 0)))
    (func (export "pair") (param i32) (result i32 i64) (call $pair (local.get 0)))
    (func (export "ticks") (param i32)
        (loop $again
            (call $tick)
            (br_if $again (local.tee 0 (i32.sub (local.get 0) (i32.const 1))))))
    (func (export "ref") (param externref) (result externref) (local.get 0)))"#;

const DIRECT: usize = 3;
const INDIRECT: usize = 4;
const ECHO_I32: usize = 5;
const ECHO_I64: usize = 6;
const ECHO_F32: usize = 7;
const ECHO_F64: usize = 8;
const WIDEN: usize = 9;
const PAIR: usize = 10;
const TICKS: usize = 11;
const REF: usize = 12;

fn mix(a: i32, b: i64, c: f32, d: f64) -> f64 {
    f64::from(a) * 3.0 + b as f64 + f64::from(c) * 0.5 - d
}

struct Guest {
    _world: RuntimeWorld,
    access: WorldAccess,
    id: InstanceId,
    ticks: Rc<Cell<u32>>,
}

fn guest(tier: Tier) -> Guest {
    let engine = Engine::new(Config::new().tier(tier)).unwrap();
    let mut world = RuntimeWorld::new();
    let ticks = Rc::new(Cell::new(0));
    let counted = Rc::clone(&ticks);
    let imports = [
        Import::func_slots(
            "host",
            "mix",
            |args, results| {
                let value = mix(
                    args[0] as u32 as i32,
                    args[1] as i64,
                    f32::from_bits(args[2] as u32),
                    f64::from_bits(args[3]),
                );
                results[0] = value.to_bits();
                Ok(())
            },
            FunctionType::new(
                vec![
                    ValueType::I32,
                    ValueType::I64,
                    ValueType::F32,
                    ValueType::F64,
                ],
                vec![ValueType::F64],
            ),
        )
        .unwrap(),
        Import::func_slots(
            "host",
            "pair",
            |args, results| {
                let seed = args[0] as u32 as i32;
                results[0] = (seed.wrapping_neg() as u32 as u64) | 0xdead_beef_0000_0000;
                results[1] = (i64::from(seed) << 40) as u64;
                Ok(())
            },
            FunctionType::new(vec![ValueType::I32], vec![ValueType::I32, ValueType::I64]),
        )
        .unwrap(),
        Import::func_slots(
            "host",
            "tick",
            move |_, _| {
                counted.set(counted.get() + 1);
                Ok(())
            },
            FunctionType::new(vec![], vec![]),
        )
        .unwrap(),
    ];
    let wasm = wat::parse_str(GUEST).unwrap();
    let id = world
        .instantiate(&engine, Module::new("guest", &wasm).unwrap(), &imports)
        .unwrap();
    let access = world.handle();
    Guest {
        _world: world,
        access,
        id,
        ticks,
    }
}

#[test]
fn slot_callbacks_serve_direct_and_indirect_calls_on_every_tier() {
    for &tier in Tier::ALL {
        let guest = guest(tier);
        for (a, b, c, d) in [
            (7, 11_i64, 2.5_f32, 0.25_f64),
            (-3, i64::MIN / 3, -1.0e-3, 9.0e200),
            (i32::MIN, -1, f32::MAX, -0.0),
        ] {
            let args = [Value::I32(a), Value::I64(b), Value::F32(c), Value::F64(d)];
            for index in [DIRECT, INDIRECT] {
                let out = guest.access.invoke(guest.id, index, &args).unwrap();
                assert_eq!(out.as_slice(), &[Value::F64(mix(a, b, c, d))], "{tier:?}");
            }
        }
        let out = guest
            .access
            .invoke(guest.id, PAIR, &[Value::I32(5)])
            .unwrap();
        assert_eq!(
            out.as_slice(),
            &[Value::I32(-5), Value::I64(5_i64 << 40)],
            "{tier:?}"
        );
        guest
            .access
            .invoke(guest.id, TICKS, &[Value::I32(1000)])
            .unwrap();
        assert_eq!(guest.ticks.get(), 1000, "{tier:?}");
    }
}

#[test]
fn slot_calls_carry_every_numeric_type_bit_for_bit() {
    for &tier in Tier::ALL {
        let guest = guest(tier);
        let call = |index: usize, args: &[u64], results: &mut [u64]| {
            guest
                .access
                .call_slots(guest.id, index, args, results)
                .unwrap()
        };
        let mut out = [0u64];

        call(ECHO_I32, &[0xffff_ffff_8000_0001], &mut out);
        assert_eq!(out, [0x8000_0001]);
        call(ECHO_I64, &[0x8123_4567_89ab_cdef], &mut out);
        assert_eq!(out, [0x8123_4567_89ab_cdef]);
        call(ECHO_F32, &[0x7fc0_1234], &mut out);
        assert_eq!(out, [0x7fc0_1234]);
        call(ECHO_F64, &[(-0.0_f64).to_bits()], &mut out);
        assert_eq!(out, [(-0.0_f64).to_bits()]);
        call(WIDEN, &[(-9_i32) as u32 as u64], &mut out);
        assert_eq!(out, [(-9_i64) as u64]);

        let args = [
            (-3_i32) as u32 as u64,
            (-40_i64) as u64,
            u64::from(1.5_f32.to_bits()),
            2.0_f64.to_bits(),
        ];
        call(DIRECT, &args, &mut out);
        assert_eq!(f64::from_bits(out[0]), mix(-3, -40, 1.5, 2.0));

        let mut pair = [0u64; 2];
        call(PAIR, &[6], &mut pair);
        assert_eq!(pair, [(-6_i32) as u32 as u64, (6_i64 << 40) as u64]);

        call(TICKS, &[250], &mut []);
        assert_eq!(guest.ticks.get(), 250);
    }
}

#[test]
fn slot_calls_reject_what_they_cannot_carry() {
    for &tier in Tier::ALL {
        let guest = guest(tier);
        let mut out = [0u64];
        assert!(guest
            .access
            .call_slots(guest.id, REF, &[0], &mut out)
            .is_err());
        assert!(guest
            .access
            .call_slots(guest.id, ECHO_I32, &[], &mut out)
            .is_err());
        assert!(guest
            .access
            .call_slots(guest.id, ECHO_I32, &[1], &mut [])
            .is_err());
        assert!(guest
            .access
            .call_slots(guest.id, 4096, &[1], &mut out)
            .is_err());
        guest
            .access
            .call_slots(guest.id, ECHO_I32, &[41], &mut out)
            .unwrap();
        assert_eq!(out, [41]);
    }
    assert!(Import::func_slots(
        "host",
        "ref",
        |_, _| Ok(()),
        FunctionType::new(vec![ValueType::externref()], vec![]),
    )
    .is_err());
}

#[test]
fn a_host_function_reached_through_a_slot_call_still_runs() {
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let mut world = RuntimeWorld::new();
        let host = Import::func("host", "twice", |_, args, results| {
            let Value::I32(value) = args[0] else {
                unreachable!()
            };
            results[0] = Value::I32(value * 2);
            Ok(())
        });
        let wasm = wat::parse_str(
            r#"(module
            (import "host" "twice" (func $twice (param i32) (result i32)))
            (export "twice" (func $twice)))"#,
        )
        .unwrap();
        let id = world
            .instantiate(&engine, Module::new("guest", &wasm).unwrap(), &[host])
            .unwrap();
        let mut out = [0u64];
        world
            .handle()
            .call_slots(id, 0, &[(-21_i32) as u32 as u64], &mut out)
            .unwrap();
        assert_eq!(out, [(-42_i32) as u32 as u64]);
    }
}

#[test]
fn a_host_memory_grows_from_the_guest_and_from_the_host() {
    let wasm = wat::parse_str(
        r#"(module (import "" "" (memory 1 4))
            (func (export "grow") (param i32) (result i32) (memory.grow (local.get 0)))
            (func (export "size") (result i32) (memory.size))
            (func (export "load") (param i32) (result i32) (i32.load (local.get 0))))"#,
    )
    .unwrap();
    for &tier in Tier::ALL {
        let engine = Engine::new(Config::new().tier(tier)).unwrap();
        let memory = Import::host_memory(Limits::new(1, Some(4)).unwrap()).unwrap();
        let mut world = RuntimeWorld::new();
        let id = world
            .instantiate(
                &engine,
                Module::new("guest", &wasm).unwrap(),
                &[memory.clone()],
            )
            .unwrap();
        let access = world.handle();
        let call = |index: usize, args: &[u64]| {
            let mut out = [0u64];
            access
                .call_slots(id, index, args, &mut out)
                .map(|()| out[0])
        };
        let pages = || memory.host_buffer().unwrap().1 / 65536;

        assert_eq!(call(0, &[1]).unwrap(), 1, "{tier:?}");
        assert_eq!((pages(), call(1, &[]).unwrap()), (2, 2), "{tier:?}");
        assert_eq!(memory.host_memory_grow(1), Some(2), "{tier:?}");
        assert_eq!((pages(), call(1, &[]).unwrap()), (3, 3), "{tier:?}");
        unsafe { memory.host_buffer().unwrap().0.add(3 * 65536 - 4).write(7) };
        assert_eq!(call(2, &[3 * 65536 - 4]).unwrap(), 7, "{tier:?}");
        assert!(call(2, &[3 * 65536]).is_err(), "{tier:?}");
        assert_eq!(call(0, &[2]).unwrap(), u64::from(u32::MAX), "{tier:?}");
        assert_eq!(pages(), 3, "{tier:?}");
    }
}
