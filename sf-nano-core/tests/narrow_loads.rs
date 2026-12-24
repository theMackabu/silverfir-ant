//! Narrow address reads preserve sign extension, trap order and instance reuse.
use sf_nano_core::{Config, Engine, Instance, Value};

#[test]
fn narrow_read_loops_match_memory_and_preserve_the_last_write_before_trapping() {
    let mut wat = String::from("(module (memory (export \"memory\") 1)");
    for (name, op) in [
        ("u8", "i64.load8_u"),
        ("s8", "i64.load8_s"),
        ("u16", "i64.load16_u"),
        ("s16", "i64.load16_s"),
    ] {
        wat.push_str(&format!(
            r#"(func (export "{name}") (param $p i32) (param $n i32) (result i64)
                (local $sum i64)
                (block $done (loop $next
                    (br_if $done (i32.eqz (local.get $n)))
                    (local.set $sum (i64.add (local.get $sum) ({op} offset=1 (local.get $p))))
                    (i64.store (i32.const 0) (local.get $sum))
                    (local.set $p (i32.add (local.get $p) (i32.const 1)))
                    (local.set $n (i32.sub (local.get $n) (i32.const 1)))
                    (br $next)))
                (local.get $sum))"#
        ));
    }
    wat.push(')');
    let wasm = wat::parse_str(&wat).unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    let initial: Vec<u8> = (0..65536).map(|n| ((n * 71) ^ (n >> 8)) as u8).collect();
    for (name, width, signed) in [
        ("u8", 1, false),
        ("s8", 1, true),
        ("u16", 2, false),
        ("s16", 2, true),
    ] {
        for (start, count) in [
            (32u32, 127u32),
            (65532, 5),
            (0xffff_ffff, 1),
            (0x8000_0000, 1),
            (65534, 1),
            (32, 1),
            (65535, 0),
        ] {
            instance.memory_mut().unwrap().copy_from_slice(&initial);
            let mut expected = initial.clone();
            let mut sum = 0i64;
            let mut success = true;
            for index in 0..count {
                let address = u64::from(start.wrapping_add(index)) + 1;
                let bytes = usize::try_from(address).ok().and_then(|address| {
                    address
                        .checked_add(width)
                        .and_then(|end| expected.get(address..end))
                });
                let Some(bytes) = bytes else {
                    success = false;
                    break;
                };
                let value = match (width, signed) {
                    (1, false) => i64::from(bytes[0]),
                    (1, true) => i64::from(bytes[0] as i8),
                    (2, false) => i64::from(u16::from_le_bytes([bytes[0], bytes[1]])),
                    (2, true) => i64::from(i16::from_le_bytes([bytes[0], bytes[1]])),
                    _ => unreachable!(),
                };
                sum = sum.wrapping_add(value);
                expected[..8].copy_from_slice(&sum.to_le_bytes());
            }
            let actual =
                instance.invoke(name, &[Value::I32(start as i32), Value::I32(count as i32)]);
            assert_eq!(
                actual.is_ok(),
                success,
                "{name}({start}, {count}): {actual:?}"
            );
            if success {
                assert_eq!(
                    actual.unwrap().as_slice(),
                    vec![Value::I64(sum)],
                    "{name}({start}, {count})"
                );
            }
            assert_eq!(
                &*instance.memory().unwrap(),
                expected.as_slice(),
                "{name}({start}, {count})"
            );
        }
    }
}

#[test]
fn narrow_equality_search_preserves_high_bits_branch_direction_and_traps() {
    let mut wat = String::from("(module (memory (export \"memory\") 1)");
    for (width, op, mask) in [(1, "i32.load8_u", 255), (2, "i32.load16_u", 65535)] {
        for xor in [false, true] {
            for ne in [false, true] {
                let loaded = format!("({op} (local.get $p))");
                let masked = format!("(i32.and (local.get $needle) (i32.const {mask}))");
                let comparison = if xor {
                    let difference = format!("(i32.xor {loaded} {masked})");
                    format!(
                        "(i32.{} {difference} (i32.const 0))",
                        if ne { "ne" } else { "eq" }
                    )
                } else {
                    format!("(i32.{} {loaded} {masked})", if ne { "ne" } else { "eq" })
                };
                wat.push_str(&format!(
                    r#"
                    (func (export "search{width}{xor}{ne}")
                        (param $p i32) (param $n i32) (param $needle i32) (result i32)
                        (block $done (loop $next
                            (br_if $done (i32.eqz (local.get $n)))
                            (i32.store (i32.const 0) (local.get $p))
                            (br_if $done {comparison})
                            (local.set $p (i32.add (local.get $p) (i32.const 1)))
                            (local.set $n (i32.sub (local.get $n) (i32.const 1)))
                            (br $next)))
                        (local.get $p))"#
                ));
            }
        }
    }
    wat.push(')');
    let wasm = wat::parse_str(&wat).unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    let initial: Vec<u8> = (0..65536).map(|n| ((n * 73) ^ (n >> 7)) as u8).collect();
    for width in [1usize, 2] {
        let mask = if width == 1 { 255 } else { 65535 };
        for xor in [false, true] {
            for ne in [false, true] {
                for needle in [0u32, 255, 65535, 0xabcd_12ff, 0x1234_8000, 0xffff_ffff] {
                    for (start, count) in [
                        (32u32, 256u32),
                        (65533, 5),
                        (65535, 1),
                        (0xffff_ffff, 1),
                        (32, 1),
                        (0xffff_ffff, 0),
                    ] {
                        let mut expected = initial.clone();
                        let mut p = start;
                        let mut success = true;
                        for _ in 0..count {
                            expected[..4].copy_from_slice(&p.to_le_bytes());
                            let value = usize::try_from(p).ok().and_then(|p| {
                                p.checked_add(width).and_then(|end| expected.get(p..end))
                            });
                            let Some(value) = value else {
                                success = false;
                                break;
                            };
                            let loaded = if width == 1 {
                                u32::from(value[0])
                            } else {
                                u32::from(u16::from_le_bytes([value[0], value[1]]))
                            };
                            if (loaded == needle & mask) != ne {
                                break;
                            }
                            p = p.wrapping_add(1);
                        }
                        instance.memory_mut().unwrap().copy_from_slice(&initial);
                        let name = format!("search{width}{xor}{ne}");
                        let actual = instance.invoke(
                            &name,
                            &[
                                Value::I32(start as i32),
                                Value::I32(count as i32),
                                Value::I32(needle as i32),
                            ],
                        );
                        assert_eq!(
                            actual.is_ok(),
                            success,
                            "{name}({start}, {count}, {needle}): {actual:?}"
                        );
                        if success {
                            assert_eq!(actual.unwrap().as_slice(), vec![Value::I32(p as i32)]);
                        }
                        assert_eq!(&*instance.memory().unwrap(), expected.as_slice());
                    }
                }
            }
        }
    }
}

#[test]
fn a_spilled_index_ignores_the_upper_half_of_a_wrapped_i64() {
    // More values live across the call than there are registers, so the
    // wrapped index goes through its frame slot before it addresses memory.
    let locals: String = (0..24).map(|i| format!("(local $l{i} i32)")).collect();
    let fill: String = (0..24)
        .map(|i| format!("(local.set $l{i} (i32.add (local.get $seed) (i32.const {i})))"))
        .collect();
    let sum: String = (0..24)
        .map(|i| format!("(local.set $s (i32.add (local.get $s) (local.get $l{i})))"))
        .collect();
    let wasm = wat::parse_str(format!(
        r#"(module (memory 1)
            (data (i32.const 64) "\2a\00\00\00\07\00\00\00")
            (func $touch (param i32) (result i32)
                (if (i32.eqz (local.get 0)) (then (return (i32.const 0))))
                (call $touch (i32.sub (local.get 0) (i32.const 1))))
            (func (export "run") (param $wide i64) (param $seed i32) (result i32 i32 i32 i64)
                (local $index i32) (local $s i32) {locals}
                (local.set $index (i32.wrap_i64 (local.get $wide)))
                {fill}
                (local.set $s (call $touch (i32.const 3)))
                {sum}
                (i32.load (local.get $index))
                (i32.load offset=4 (local.get $index))
                (local.get $s)
                (local.get $wide)))"#
    ))
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    for wide in [64, 0x7fff_ffff_0000_0040, -(1i64 << 32) + 64] {
        assert_eq!(
            instance
                .invoke("run", &[Value::I64(wide), Value::I32(5)])
                .unwrap()
                .as_slice(),
            &[
                Value::I32(42),
                Value::I32(7),
                Value::I32(24 * 5 + 276),
                Value::I64(wide),
            ],
            "{wide:#x}"
        );
    }
}

#[test]
fn an_index_that_crosses_a_call_is_cleaned_without_touching_i64_values() {
    // A sign-extending load leaves its upper half set. As an address, -16 is
    // out of bounds; taken as 64 bits it would point just below memory.
    let wasm = wat::parse_str(
        r#"(module (memory 1)
            (data (i32.const 0) "\f0") (data (i32.const 64) "\2a")
            (table funcref (elem $peek $minus $wide))
            (type $p (func (param i32) (result i32)))
            (type $r (func (result i32)))
            (type $w (func (param i64) (result i32 i64)))
            (func $peek (type $p) (i32.load8_u (local.get 0)))
            (func $minus (type $r) (i32.load8_s (i32.const 0)))
            (func $wide (type $w)
                (i32.load8_u (i32.wrap_i64 (local.get 0))) (local.get 0))
            (func (export "argument") (result i32)
                (call_indirect (type $p) (i32.load8_s (i32.const 0)) (i32.const 0)))
            (func (export "result") (result i32)
                (i32.load8_u (call_indirect (type $r) (i32.const 1))))
            (func (export "wide") (param i64) (result i32 i64)
                (call_indirect (type $w) (local.get 0) (i32.const 2))))"#,
    )
    .unwrap();
    let engine = Engine::new(Config::new()).unwrap();
    let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
    for name in ["argument", "result"] {
        let error = instance.invoke(name, &[]).unwrap_err();
        assert!(
            format!("{error:?}").contains("out of bounds"),
            "{name}: {error:?}"
        );
    }
    let wide = 0x7fff_ffff_0000_0040;
    assert_eq!(
        instance
            .invoke("wide", &[Value::I64(wide)])
            .unwrap()
            .as_slice(),
        &[Value::I32(42), Value::I64(wide)]
    );
}
