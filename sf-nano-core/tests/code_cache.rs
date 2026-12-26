#![cfg(sf_jit)]
use sf_nano_core::{Config, Engine, Import, Instance, Module, RuntimeWorld, Tier, Value};

fn guest(extra: &str) -> Vec<u8> {
    sized_guest(160, extra)
}

fn sized_guest(pads: usize, extra: &str) -> Vec<u8> {
    let mut functions = String::new();
    for index in 0..pads {
        functions.push_str(&format!(
            "(func $pad{index} (param i32) (result i32)
                (i32.add (local.get 0) (i32.const {index})))\n"
        ));
    }
    wat::parse_str(format!(
        r#"(module
        (type $unary (func (param i32) (result i32)))
        (import "host" "bump" (func $bump (param i32) (result i32)))
        (memory (export "memory") 1 4)
        (global $total (mut i64) (i64.const 0))
        (table 4 funcref)
        (elem (i32.const 0) $double $pad7 $pad9 $leaf)
        (data (i32.const 64) "silverfir")
        {functions}
        (func $leaf (param i32) (result i32) (i32.mul (local.get 0) (i32.const 3)))
        (func $double (param i32) (result i32) (i32.shl (local.get 0) (i32.const 1)))
        (func $pick (param i32) (result i32)
            (block $c (block $b (block $a
                (br_table $a $b $c $a (local.get 0)))
                (return (i32.const 11)))
                (return (i32.const 22)))
            (i32.const 33))
        (func (export "run") (param $seed i32) (result f64)
            (local $acc i32)
            (local.set $acc (call $leaf (call $pad11 (local.get $seed))))
            (local.set $acc (i32.add (local.get $acc)
                (call_indirect (type $unary) (local.get $seed)
                    (i32.and (local.get $seed) (i32.const 3)))))
            (local.set $acc (i32.add (local.get $acc) (call $bump (local.get $seed))))
            (local.set $acc (i32.add (local.get $acc) (call $pick (i32.and (local.get $seed) (i32.const 3)))))
            (memory.fill (i32.const 256) (local.get $seed) (i32.const 300))
            (memory.copy (i32.const 1024) (i32.const 64) (i32.const 9))
            (global.set $total (i64.add (global.get $total) (i64.extend_i32_s (local.get $acc))))
            (f64.add
                (f64.mul (f64.convert_i32_s (local.get $acc)) (f64.const 1.000244140625))
                (f64.add
                    (f64.convert_i32_u (i32.load8_u (i32.const 1030)))
                    (f64.convert_i64_s (global.get $total)))))
        (func (export "grow") (result i32) (memory.grow (i32.const 1)))
        (func (export "wild") (result i32) (i32.load (i32.const -4)))
        (func (export "fail") (result i32) unreachable)
        {extra})"#
    ))
    .unwrap()
}

fn engine(stamp: u64) -> Engine {
    Engine::new(
        Config::new()
            .tier(Tier::Jit)
            .code_cache(true)
            .code_cache_stamp(stamp),
    )
    .unwrap()
}

fn bump() -> Import {
    Import::func("host", "bump", |_, args, results| {
        let Value::I32(value) = args[0] else {
            unreachable!()
        };
        results[0] = Value::I32(value.wrapping_mul(7) ^ 0x55);
        Ok(())
    })
}

struct Loaded {
    world: RuntimeWorld,
    instance: Instance,
}

fn instantiate(engine: &Engine, wasm: &[u8], cache: Option<&[u8]>) -> Loaded {
    let world = RuntimeWorld::new();
    let mut module = Module::new("guest", wasm).unwrap();
    if let Some(cache) = cache {
        module.set_code_cache(cache.to_vec());
    }
    let (_, instance) = world.instantiate_owned(engine, module, &[bump()]).unwrap();
    Loaded { world, instance }
}

fn exercise(loaded: &mut Loaded) -> Vec<String> {
    let mut seen = Vec::new();
    for seed in [0, 1, 2, 3, 41, -7] {
        seen.push(format!(
            "{:?}",
            loaded.instance.invoke("run", &[Value::I32(seed)]).unwrap()
        ));
    }
    seen.push(format!(
        "{:?}",
        loaded.instance.invoke("grow", &[]).unwrap()
    ));
    seen.push(format!("{}", loaded.instance.invoke("wild", &[]).is_err()));
    seen.push(format!("{}", loaded.instance.invoke("fail", &[]).is_err()));
    seen.push(format!(
        "{:?}",
        loaded.instance.invoke("run", &[Value::I32(5)]).unwrap()
    ));
    let _ = &loaded.world;
    seen
}

fn supported() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
}

#[test]
fn a_reloaded_image_behaves_like_the_code_it_was_exported_from() {
    for pads in [12, 160] {
        let wasm = sized_guest(pads, "");
        let engine = engine(7);
        let mut fresh = instantiate(&engine, &wasm, None);
        assert!(!fresh.instance.code_cache_loaded());
        let image = fresh.instance.code_cache();
        assert_eq!(image.is_some(), supported());
        let expected = exercise(&mut fresh);
        let Some(image) = image else {
            continue;
        };
        for _ in 0..3 {
            let mut reloaded = instantiate(&engine, &wasm, Some(&image));
            assert!(reloaded.instance.code_cache_loaded());
            assert_eq!(exercise(&mut reloaded), expected);
            assert_eq!(reloaded.instance.code_cache(), None);
        }
        assert_eq!(fresh.instance.code_cache(), None);
        {}
    }
}

#[test]
fn independent_compilations_export_identical_images() {
    if !supported() {
        return;
    }
    let wasm = guest("");
    let engine = engine(7);
    let first = instantiate(&engine, &wasm, None);
    let keep_addresses_apart = instantiate(&engine, &guest("(func $extra)"), None);
    let second = instantiate(&engine, &wasm, None);
    let first_image = first.instance.code_cache().unwrap();
    assert_eq!(first_image, second.instance.code_cache().unwrap());
    assert_ne!(
        first_image,
        keep_addresses_apart.instance.code_cache().unwrap()
    );
}

#[test]
fn an_image_for_anything_else_is_ignored() {
    if !supported() {
        return;
    }
    let wasm = guest("");
    let image = instantiate(&engine(7), &wasm, None)
        .instance
        .code_cache()
        .unwrap();
    let expected = exercise(&mut instantiate(&engine(7), &wasm, None));

    let mut other_stamp = instantiate(&engine(8), &wasm, Some(&image));
    assert!(!other_stamp.instance.code_cache_loaded());
    assert_eq!(exercise(&mut other_stamp), expected);

    let changed = guest("(func $extra (result i32) (i32.const 1))");
    let other_module = instantiate(&engine(7), &changed, Some(&image));
    assert!(!other_module.instance.code_cache_loaded());

    for position in [0, 9, 17, 40, image.len() / 2, image.len() - 1] {
        let mut damaged = image.clone();
        damaged[position] ^= 0x40;
        let mut loaded = instantiate(&engine(7), &wasm, Some(&damaged));
        assert!(!loaded.instance.code_cache_loaded(), "byte {position}");
        assert_eq!(exercise(&mut loaded), expected);
    }
    for len in [0, 8, 63, 64, image.len() - 1] {
        let loaded = instantiate(&engine(7), &wasm, Some(&image[..len]));
        assert!(!loaded.instance.code_cache_loaded(), "length {len}");
    }

    let no_recording = Engine::new(Config::new().tier(Tier::Jit).code_cache_stamp(7)).unwrap();
    let mut consumer = instantiate(&no_recording, &wasm, Some(&image));
    assert!(consumer.instance.code_cache_loaded());
    assert_eq!(exercise(&mut consumer), expected);
}

/// Records may keep their size while their meaning changes, so nothing but the
/// format number tells an image of an earlier version apart.
#[test]
fn an_image_of_another_format_is_ignored() {
    if !supported() {
        return;
    }
    let wasm = guest("");
    let mut fresh = instantiate(&engine(7), &wasm, None);
    let image = fresh.instance.code_cache().unwrap();
    let expected = exercise(&mut fresh);
    let format = u32::from_le_bytes(image[4..8].try_into().unwrap());
    for other in [format - 1, format + 1] {
        let mut image = image.clone();
        image[4..8].copy_from_slice(&other.to_le_bytes());
        let mut loaded = instantiate(&engine(7), &wasm, Some(&image));
        assert!(!loaded.instance.code_cache_loaded(), "format {other}");
        assert_eq!(exercise(&mut loaded), expected);
    }
}

/// Reloaded code is held to the same share of the thread's stack. Without it
/// this does not fail but crash, as it does without std, where the end of the
/// stack is unknown.
#[cfg(sf_has_std)]
#[test]
fn endless_recursion_in_a_reloaded_image_traps_on_a_small_thread() {
    let run = || {
        let locals: String = (0..8).map(|i| format!("(local $f{i} f64)")).collect();
        let work: String = (0..8)
            .map(|i| format!("(local.set $f{i} (f64.add (local.get $f{i}) (local.get $f{i})))"))
            .collect();
        let wasm = guest(&format!(
            r#"(func $deep (export "deep") {locals} (local $n i32)
                (loop {work} (call $deep) {work}
                    (br_if 0 (i32.lt_u
                        (local.tee $n (i32.add (local.get $n) (i32.const 1)))
                        (i32.const 9)))))"#
        ));
        let mut fresh = instantiate(&engine(7), &wasm, None);
        let image = fresh.instance.code_cache();
        assert!(fresh.instance.invoke("deep", &[]).is_err());
        if let Some(image) = image {
            let mut reloaded = instantiate(&engine(7), &wasm, Some(&image));
            assert!(reloaded.instance.code_cache_loaded());
            assert!(reloaded.instance.invoke("deep", &[]).is_err());
        }
    };
    let thread = std::thread::Builder::new().stack_size(512 << 10);
    thread.spawn(run).unwrap().join().unwrap();
}
