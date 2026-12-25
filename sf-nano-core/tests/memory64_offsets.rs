//! Accesses to a 64-bit memory whose offset does not fit in 32 bits.

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

const PAGE: u128 = 65536;

struct Access {
    name: &'static str,
    bytes: u128,
    store: bool,
    /// The access with `OFFSET` in place of its offset, address in local 0.
    code: &'static str,
}

const SCALAR: &[Access] = &[
    Access {
        name: "i32.load8_u",
        bytes: 1,
        store: false,
        code: "(i64.extend_i32_u (i32.load8_u OFFSET (local.get 0)))",
    },
    Access {
        name: "i64.load",
        bytes: 8,
        store: false,
        code: "(i64.load OFFSET (local.get 0))",
    },
    Access {
        name: "f64.load",
        bytes: 8,
        store: false,
        code: "(i64.reinterpret_f64 (f64.load OFFSET (local.get 0)))",
    },
    Access {
        name: "i32.store16",
        bytes: 2,
        store: true,
        code: "(i32.store16 OFFSET (local.get 0) (i32.const -1)) (i64.const 0)",
    },
    Access {
        name: "i64.store",
        bytes: 8,
        store: true,
        code: "(i64.store OFFSET (local.get 0) (i64.const -1)) (i64.const 0)",
    },
    Access {
        name: "f32.store",
        bytes: 4,
        store: true,
        code: "(f32.store OFFSET (local.get 0) (f32.reinterpret_i32 (i32.const -1))) (i64.const 0)",
    },
];

#[cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]
const SIMD: &[Access] = &[
    Access {
        name: "v128.load",
        bytes: 16,
        store: false,
        code: "(i64x2.extract_lane 0 (v128.load OFFSET (local.get 0)))",
    },
    Access {
        name: "v128.load16_splat",
        bytes: 2,
        store: false,
        code: "(i64x2.extract_lane 0 (v128.load16_splat OFFSET (local.get 0)))",
    },
    Access {
        name: "v128.load32_lane",
        bytes: 4,
        store: false,
        code: "(i64x2.extract_lane 0
            (v128.load32_lane OFFSET 1 (local.get 0) (v128.const i64x2 0 0)))",
    },
    Access {
        name: "v128.store",
        bytes: 16,
        store: true,
        code: "(v128.store OFFSET (local.get 0) (v128.const i64x2 -1 -1)) (i64.const 0)",
    },
    Access {
        name: "v128.store8_lane",
        bytes: 1,
        store: true,
        code: "(v128.store8_lane OFFSET 3 (local.get 0) (v128.const i64x2 -1 -1)) (i64.const 0)",
    },
];

fn engine(tier: Tier) -> Engine {
    Engine::new(Config::new().tier(tier)).unwrap()
}

fn check(accesses: &[Access], tiers: &[Tier]) {
    let offsets = [
        0,
        65_528,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 1,
        (1 << 32) + 8,
        1 << 63,
        u64::MAX - 7,
        u64::MAX,
    ];
    // Adding the last ones to a large offset wraps 64 bits, back into memory.
    let addresses = [0, 8, 65_535, 1 << 32, 1 << 63, u64::MAX - 7, u64::MAX];
    for access in accesses {
        for offset in offsets {
            let code = access.code.replace("OFFSET", &format!("offset={offset}"));
            let wasm = wat::parse_str(format!(
                r#"(module (memory (export "memory") i64 1)
                    (func (export "run") (param i64) (result i64) {code}))"#
            ))
            .unwrap();
            for &tier in tiers {
                let mut instance = Instance::new(&engine(tier), &wasm, &[]).unwrap();
                for address in addresses {
                    let case =
                        format!("{} offset={offset} address={address} {tier:?}", access.name);
                    let start = u128::from(address) + u128::from(offset);
                    let fits = start + access.bytes <= PAGE;
                    let result = instance.invoke("run", &[Value::I64(address as i64)]);
                    assert_eq!(result.is_ok(), fits, "{case}");
                    // Every store writes only one bits.
                    let mut expected = vec![0; PAGE as usize];
                    if fits && access.store {
                        expected[start as usize..][..access.bytes as usize].fill(0xff);
                    }
                    let mut memory = instance.memory_mut().unwrap();
                    assert!(memory[..] == expected[..], "{case} wrote elsewhere");
                    memory.fill(0);
                }
            }
        }
    }
}

#[test]
fn scalar_accesses_use_the_whole_offset() {
    check(SCALAR, Tier::ALL);
}

// The interpreter has no SIMD.
#[cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]
#[test]
fn vector_and_lane_accesses_use_the_whole_offset() {
    check(SIMD, &[Tier::Jit]);
}

/// Several wide accesses in one function share added locals, which must not
/// disturb the function's own locals or the operands below the access.
#[test]
fn wide_accesses_keep_surrounding_values() {
    let wasm = wat::parse_str(
        r#"(module (memory i64 1)
            (func (export "run") (param $a i64) (param $go i32) (result i64)
                (local $x i64) (local $y f64)
                (local.set $x (i64.const 7)) (local.set $y (f64.const 2.5))
                (i64.add (local.get $x)
                    (if (result i64) (local.get $go)
                        (then
                            (i64.store offset=0x100000000 (local.get $a) (local.get $x))
                            (f64.store offset=0x100000000 (local.get $a) (local.get $y))
                            (i64.load offset=0x100000000 (local.get $a)))
                        (else (i64.trunc_f64_s (local.get $y)))))))"#,
    )
    .unwrap();
    for &tier in Tier::ALL {
        let mut instance = Instance::new(&engine(tier), &wasm, &[]).unwrap();
        let mut run = |go| instance.invoke("run", &[Value::I64(0), Value::I32(go)]);
        assert_eq!(run(0).unwrap(), [Value::I64(9)]);
        assert!(run(1).is_err());
        assert_eq!(run(0).unwrap(), [Value::I64(9)]);
    }
}
