//! Loading a module must end in an error or an instance, whatever the module
//! holds. An abort takes the whole process of the embedder with it.
use sf_nano_core::{Config, Engine, Instance, Tier, Value, WasmError};

fn leb(mut value: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            bytes.push(byte);
            return bytes;
        }
        bytes.push(byte | 0x80);
    }
}

/// A type index in the place of a heap type, which is a signed number.
fn heap_type(index: usize) -> Vec<u8> {
    let mut bytes = leb(index);
    if bytes.last().is_some_and(|last| last & 0x40 != 0) {
        *bytes.last_mut().unwrap() |= 0x80;
        bytes.push(0);
    }
    bytes
}

fn module(sections: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut wasm = b"\0asm\x01\0\0\0".to_vec();
    for (id, body) in sections {
        wasm.push(*id);
        wasm.extend(leb(body.len()));
        wasm.extend(body);
    }
    wasm
}

/// Instantiates `wasm` and calls its export `run`, if it has one, with every
/// engine of this build, on a thread with a small stack.
fn load(wasm: &[u8]) -> Vec<Result<(), WasmError>> {
    let tiers = [
        #[cfg(sf_jit)]
        Tier::Jit,
        #[cfg(sf_interp)]
        Tier::Interp,
    ];
    let load = |tier| {
        let engine = Engine::new(Config::new().tier(tier).parallel_compilation(false)).unwrap();
        let mut instance = Instance::new(&engine, wasm, &[])?;
        match instance.invoke("run", &[Value::I32(1)]) {
            Err(error) if format!("{error:?}").contains("not found") => Ok(()),
            result => result.map(|_| ()),
        }
    };
    std::thread::scope(|scope| {
        tiers
            .into_iter()
            .map(|tier| {
                std::thread::Builder::new()
                    .stack_size(512 * 1024)
                    .spawn_scoped(scope, move || load(tier))
                    .unwrap()
                    .join()
                    .unwrap()
            })
            .collect()
    })
}

fn assert_refused(name: &str, wasm: &[u8]) {
    for result in load(wasm) {
        assert!(result.is_err(), "{name} was accepted");
    }
}

fn assert_accepted(name: &str, wasm: &[u8]) {
    for result in load(wasm) {
        result.unwrap_or_else(|error| panic!("{name}: {error:?}"));
    }
}

const STRUCT: u8 = 0x5f;
const SUB: u8 = 0x50;
const FUNC: u8 = 0x60;
const REF_NULL: u8 = 0x63;
const I32: u8 = 0x7f;

/// `(sub $supertype (struct (field i32)))`
fn subtype(supertype: usize) -> Vec<u8> {
    [vec![SUB, 1], leb(supertype), vec![STRUCT, 1, I32, 0]].concat()
}

#[test]
fn chains_of_subtypes() {
    let root = vec![SUB, 0, STRUCT, 1, I32, 0];
    let chain = |depth: usize| {
        let types = (0..depth).map(subtype);
        let body = [
            leb(depth + 1),
            root.clone(),
            types.collect::<Vec<_>>().concat(),
        ]
        .concat();
        // A function that returns the last type as the first one.
        let count = depth + 2;
        let function = [
            vec![FUNC, 1, REF_NULL],
            heap_type(depth),
            vec![1, REF_NULL],
            heap_type(0),
        ];
        let body = [
            leb(count),
            body[leb(depth + 1).len()..].to_vec(),
            function.concat(),
        ]
        .concat();
        module(&[
            (1, body),
            (3, [vec![1], leb(depth + 1)].concat()),
            (10, vec![1, 4, 0, 0x20, 0, 0x0b]),
        ])
    };
    assert_accepted("depth 63", &chain(63));
    assert_refused("depth 64", &chain(64));
    assert_refused("depth 100000", &chain(100_000));
}

#[test]
fn circles_of_supertypes() {
    for length in 1..=3 {
        // Each type extends the next one, and the last extends the first.
        let types: Vec<u8> = (0..length)
            .flat_map(|index| subtype((index + 1) % length))
            .collect();
        let wasm = module(&[(1, [vec![1, 0x4e, length as u8], types].concat())]);
        assert_refused(&format!("a circle of {length}"), &wasm);
    }
}

#[test]
fn equal_chains_of_references() {
    for (length, references) in [(100_000, 1), (100, 2), (20_000, 3)] {
        // Two chains of structs that each refer to the one before. The end of
        // one is returned as the end of the other, so they are compared.
        let mut types = leb(2 * length + 1);
        for start in [0, length] {
            types.extend([STRUCT, 1, I32, 0]);
            for index in 1..length {
                types.extend([STRUCT, references]);
                for _ in 0..references {
                    types.push(REF_NULL);
                    types.extend(heap_type(start + index - 1));
                    types.push(0);
                }
            }
        }
        types.extend([FUNC, 1, REF_NULL]);
        types.extend(heap_type(length - 1));
        types.extend([1, REF_NULL]);
        types.extend(heap_type(2 * length - 1));
        let wasm = module(&[
            (1, types),
            (3, [vec![1], leb(2 * length)].concat()),
            (10, vec![1, 4, 0, 0x20, 0, 0x0b]),
        ]);
        assert_accepted(&format!("{length} types, {references} references"), &wasm);
    }
}

/// Four billion, the largest number that a vector can claim to hold.
const HUGE: [u8; 5] = [0xff, 0xff, 0xff, 0xff, 0x0f];

#[test]
fn vectors_that_claim_to_be_huge() {
    let function_type = (1, vec![1, FUNC, 0, 0]);
    let code = |body: &[u8]| {
        module(&[
            function_type.clone(),
            (3, vec![1, 0]),
            (10, [vec![1, body.len() as u8], body.to_vec()].concat()),
        ])
    };
    for section in [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 13] {
        assert_refused(
            &format!("section {section}"),
            &module(&[(section, HUGE.to_vec())]),
        );
    }
    for (name, start) in [
        ("types in a group", vec![1, 0x4e]),
        ("supertypes", vec![1, SUB]),
        ("fields", vec![1, STRUCT]),
        ("parameters", vec![1, FUNC]),
        ("results", vec![1, FUNC, 0]),
    ] {
        assert_refused(name, &module(&[(1, [start, HUGE.to_vec()].concat())]));
    }
    assert_refused("locals", &code(&[&HUGE[..], &[I32, 0x0b]].concat()));
    assert_refused(
        "labels",
        &code(&[&[0, 0x41, 0, 0x0e][..], &HUGE, &[0, 0x0b]].concat()),
    );
    assert_refused(
        "catches",
        &code(&[&[0, 0x1f, 0x40][..], &HUGE, &[0x0b, 0x0b]].concat()),
    );
    assert_refused(
        "types of select",
        &code(&[&[0, 0x1c][..], &HUGE, &[0x0b]].concat()),
    );
}

/// A module whose export `run` is `(func (param i32) (result i32) (local i32))`
/// with `depth` times `open` and `close` around nothing. Function 0 is empty.
fn nested(depth: usize, open: &[u8], close: &[u8]) -> Vec<u8> {
    let body = [
        vec![1, 1, I32],
        open.repeat(depth),
        close.repeat(depth),
        vec![0x20, 0, 0x0b],
    ]
    .concat();
    module(&[
        (1, vec![2, FUNC, 0, 0, FUNC, 1, I32, 1, I32]),
        (3, vec![2, 0, 1]),
        (7, vec![1, 3, b'r', b'u', b'n', 0, 1]),
        (10, [vec![2, 2, 0, 0x0b], leb(body.len()), body].concat()),
    ])
}

/// The compiler takes n * n steps for some of these, so they are no deeper than
/// it takes to overflow the stack of a compiler that recurses.
#[test]
fn nested_loops() {
    let close = [0x20, 1, 0x0d, 0, 0x0b]; // local.get 1, br_if 0, end
    assert_accepted("nested loops", &nested(3000, &[0x03, 0x40], &close));
}

#[test]
fn nested_try_tables() {
    // block, try_table (catch_all 0), and before each end a call that can throw
    let wasm = nested(
        60_000,
        &[0x02, 0x40, 0x1f, 0x40, 1, 2, 0],
        &[0x10, 0, 0x0b, 0x0b],
    );
    // The compiler may refuse a function with that many calls.
    for result in load(&wasm) {
        if let Err(error) = result {
            let error = format!("{error:?}");
            assert!(error.contains("more calls than fit"), "{error}");
        }
    }
}

/// Tables hold at most ten million elements, whatever they declare.
#[test]
fn large_tables() {
    const LIMIT: usize = 10_000_000;
    // `run` grows the table by `delta` and traps unless that returns `result`.
    let table = |min: usize, delta: usize, result: [u8; 2]| {
        let body = [
            &[0, 0xd0, 0x70, 0x41][..], // ref.null func, i32.const
            &heap_type(delta),
            &[0xfc, 0x0f, 0, 0x41, result[0], 0x47, 0x04, 0x40, 0x00, 0x0b], // table.grow, i32.ne, if unreachable
            &[0x41, result[1], 0x0b],
        ]
        .concat();
        module(&[
            (1, vec![1, FUNC, 1, I32, 1, I32]),
            (3, vec![1, 0]),
            (4, [vec![1, 0x70, 0], leb(min)].concat()),
            (7, vec![1, 3, b'r', b'u', b'n', 0, 0]),
            (10, [vec![1], leb(body.len()), body].concat()),
        ])
    };
    let minus_one = 0x7f;
    assert_refused("too many elements", &table(LIMIT + 1, 0, [0, 0]));
    assert_refused(
        "four billion elements",
        &table(u32::MAX as usize, 0, [0, 0]),
    );
    assert_accepted("growing to the limit", &table(1, LIMIT - 1, [1, 0]));
    assert_accepted("growing beyond it", &table(1, LIMIT, [minus_one, 0]));
}

/// More than 65535 values do not fit the slot numbers of the compiler.
#[test]
fn functions_with_many_parameters_and_results() {
    let function = |params: usize, results: usize| {
        let types = [
            vec![1, FUNC],
            leb(params),
            vec![I32; params],
            leb(results),
            vec![I32; results],
        ];
        let body = [vec![0], [0x20, 0].repeat(results), vec![0x0b]].concat();
        module(&[
            (1, types.concat()),
            (3, vec![1, 0]),
            (10, [vec![1], leb(body.len()), body].concat()),
        ])
    };
    assert_accepted("1000 of each", &function(1000, 1000));
    assert_refused("1001 parameters", &function(1001, 1));
    assert_refused("1001 results", &function(1, 1001));
    assert_refused("70000 parameters", &function(70_000, 1));
}

#[test]
fn segments_at_extreme_offsets() {
    let load = |wat: &str| load(&wat::parse_str(wat).unwrap());
    for wat in [
        r#"(module (memory i64 1) (data (i64.const -4) "12345678"))"#,
        r#"(module (memory 1) (data (i32.const -4) "12345678"))"#,
        "(module (table i64 1 funcref) (func $f) (elem (i64.const -1) func $f $f))",
        "(module (table 1 funcref) (func $f) (elem (i32.const -1) func $f $f))",
    ] {
        assert!(load(wat).iter().all(Result::is_err), "{wat}");
    }
    // An offset of 2 GB is not negative.
    let wat = r#"(module (memory 32769) (data (i32.const 0x80000000) "1"))"#;
    if cfg!(target_pointer_width = "64") {
        assert!(load(wat).iter().all(Result::is_ok), "{wat}");
    }
}

/// Values that wait on the stack across a call have a slot in the frame. The
/// slot after number 65535 is number 0, where the locals live.
#[test]
fn values_beyond_the_last_slot() {
    let waiting = |count: usize| {
        let body = [
            vec![1, 3, 0x70], // three funcref locals, all set to null
            [1, 2, 3].map(|local| [0xd0, 0x70, 0x21, local]).concat(),
            [0x20, 0, 0xad].repeat(count), // local.get 0, i64.extend_i32_u
            vec![0x10, 0],
            vec![0x1a; count],
            // trap unless they still are null
            [1, 2, 3]
                .map(|local| [0x20, local, 0xd1, 0x45, 0x04, 0x40, 0x00, 0x0b])
                .concat(),
            vec![0x20, 0, 0x0b],
        ]
        .concat();
        module(&[
            (1, vec![2, FUNC, 0, 0, FUNC, 1, I32, 1, I32]),
            (3, vec![2, 0, 1]),
            (7, vec![1, 3, b'r', b'u', b'n', 0, 1]),
            (10, [vec![2, 2, 0, 0x0b], leb(body.len()), body].concat()),
        ])
    };
    assert_accepted("2000 values", &waiting(2000));
    // With 65531 values the first one reaches a local.
    for count in [65_531, 65_534, 65_536, 131_080] {
        for result in load(&waiting(count)) {
            if let Err(error) = result {
                let error = format!("{error:?}");
                assert!(error.contains("too many stack slots"), "{count}: {error}");
            }
        }
    }
}
