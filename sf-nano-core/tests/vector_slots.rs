//! Vectors between scalars wherever values are passed in order: arguments,
//! results, block parameters, exceptions, host calls and globals.
#![cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]

use sf_nano_core::value_type::ValueType;
use sf_nano_core::{
    Config, Engine, FunctionType, Import, Instance, Module, RuntimeWorld, Tier, Value,
};

// The interpreter has no SIMD, so expected values are written out.
fn engine() -> Engine {
    Engine::new(Config::new().tier(Tier::Jit)).unwrap()
}

fn instantiate(source: &str, imports: &[Import]) -> Instance {
    let wasm = wat::parse_str(source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    Instance::new(&engine(), &wasm, imports).unwrap_or_else(|error| panic!("{error}\n{source}"))
}

fn vector(low: u64, high: u64) -> Value {
    Value::V128((u128::from(high) << 64 | u128::from(low)).to_le_bytes())
}

/// Value number `index` of a list. Both halves of a vector are recognizable,
/// and no two values or halves are equal.
fn sample(ty: &str, index: usize) -> Value {
    let index = index as u64 + 1;
    match ty {
        "i32" => Value::I32(0x100 + index as i32),
        "i64" => Value::I64(0x2_0000_0000 + index as i64),
        "f32" => Value::F32(index as f32 + 0.5),
        "f64" => Value::F64(index as f64 + 0.25),
        _ => vector(0xaaaa_0000_0000_0000 + index, 0xbbbb_0000_0000_0000 + index),
    }
}

fn samples(types: &[&str]) -> Vec<Value> {
    let types = types.iter().enumerate();
    types.map(|(index, ty)| sample(ty, index)).collect()
}

fn constant(value: &Value) -> String {
    match value {
        Value::I32(x) => format!("(i32.const {x})"),
        Value::I64(x) => format!("(i64.const {x})"),
        Value::F32(x) => format!("(f32.const {x})"),
        Value::F64(x) => format!("(f64.const {x})"),
        Value::V128(bytes) => {
            let bits = u128::from_le_bytes(*bytes);
            format!("(v128.const i64x2 {} {})", bits as u64, (bits >> 64) as u64)
        }
        other => panic!("{other:?}"),
    }
}

fn constants(values: &[Value]) -> String {
    values.iter().map(constant).collect()
}

fn gets(indices: impl Iterator<Item = usize>) -> String {
    indices
        .map(|index| format!("(local.get {index})"))
        .collect()
}

fn reversed<T: Clone>(list: &[T]) -> Vec<T> {
    list.iter().rev().cloned().collect()
}

fn value_type(ty: &str) -> ValueType {
    match ty {
        "i32" => ValueType::I32,
        "i64" => ValueType::I64,
        "f32" => ValueType::F32,
        "f64" => ValueType::F64,
        _ => ValueType::V128,
    }
}

/// A vector next to every other type, every order of three wide and narrow
/// values, and lists that exceed the argument registers around a vector.
fn signatures() -> Vec<Vec<&'static str>> {
    let mut lists = vec![vec!["v128"]];
    for scalar in ["i32", "i64", "f32", "f64", "v128"] {
        lists.extend([vec![scalar, "v128"], vec!["v128", scalar]]);
    }
    let types = ["i64", "f32", "v128"];
    for first in types {
        for second in types {
            lists.extend(types.map(|third| vec![first, second, third]));
        }
    }
    lists.retain(|list| list.contains(&"v128"));
    lists.push(vec!["v128"; 9]);
    for place in [0, 5, 11] {
        for scalars in [["i32", "i64"], ["f64", "f32"], ["i64", "f64"]] {
            let mut list: Vec<_> = (0..12).map(|index| scalars[index % 2]).collect();
            list.insert(place, "v128");
            lists.push(list);
        }
    }
    lists
}

#[test]
fn calls_of_every_kind_pass_and_return_vectors_between_scalars() {
    for types in signatures() {
        let back = reversed(&types);
        let (params, results) = (types.join(" "), back.join(" "));
        let count = types.len();
        let arguments = constants(&samples(&types));
        let forward = gets(0..count);
        let kept: String = back.iter().map(|ty| format!("(local {ty})")).collect();
        let keep: String = (0..count)
            .rev()
            .map(|index| format!("(local.set {index})"))
            .collect();
        let caller = |name: &str, call: &str| {
            // A vector and a scalar stay on the stack below the arguments.
            format!(
                "(func (export \"{name}\") (result {results})
                    {kept} (local $vector v128) (local $scalar i64)
                    (i64.const 77) (v128.const i64x2 88 99) {arguments} {call}
                    {keep} (local.set $vector) (local.set $scalar)
                    (if (i64.ne (local.get $scalar) (i64.const 77)) (then unreachable))
                    (if (i64.ne (i64x2.extract_lane 0 (local.get $vector)) (i64.const 88))
                        (then unreachable))
                    (if (i64.ne (i64x2.extract_lane 1 (local.get $vector)) (i64.const 99))
                        (then unreachable))
                    {})",
                gets(0..count),
            )
        };
        let source = format!(
            "(module (type $t (func (param {params}) (result {results})))
                (table 1 funcref) (elem (i32.const 0) $callee)
                (func $callee (export \"callee\") (type $t) {})
                (func $tail (type $t) {forward} (return_call $callee))
                (func $tail_table (type $t) {forward}
                    (return_call_indirect (type $t) (i32.const 0)))
                (func $tail_reference (type $t) {forward}
                    (return_call_ref $t (ref.func $callee)))
                {} {} {} {} {} {})",
            gets((0..count).rev()),
            caller("direct", "(call $callee)"),
            caller("table", "(call_indirect (type $t) (i32.const 0))"),
            caller("reference", "(call_ref $t (ref.func $callee))"),
            caller("tail", "(call $tail)"),
            caller("tail_table", "(call $tail_table)"),
            caller("tail_reference", "(call $tail_reference)"),
        );
        let mut instance = instantiate(&source, &[]);
        let expected = reversed(&samples(&types));
        let from_host = instance.invoke("callee", &samples(&types)).unwrap();
        assert_eq!(from_host, expected, "host call of {types:?}");
        for export in [
            "direct",
            "table",
            "reference",
            "tail",
            "tail_table",
            "tail_reference",
        ] {
            let got = instance.invoke(export, &[]).unwrap();
            assert_eq!(got, expected, "{export} call of {types:?}");
        }
    }
}

/// The caller's own parameters need more or less room than the callee's.
#[test]
fn tail_calls_change_the_width_of_the_arguments() {
    for types in signatures() {
        let back = reversed(&types).join(" ");
        let arguments = constants(&samples(&types));
        for own in ["", "i32", "v128 v128 v128 v128", "i64 v128 f32"] {
            let own_types: Vec<_> = own.split_whitespace().collect();
            let source = format!(
                "(module
                    (func $callee (param {}) (result {back}) {})
                    (func $between (param {own}) (result {back})
                        {arguments} (return_call $callee))
                    (func (export \"run\") (result {back}) {} (call $between)))",
                types.join(" "),
                gets((0..types.len()).rev()),
                constants(&samples(&own_types)),
            );
            let got = instantiate(&source, &[]).invoke("run", &[]).unwrap();
            assert_eq!(got, reversed(&samples(&types)), "{types:?} from {own:?}");
        }
    }
}

#[test]
fn host_functions_take_and_return_vectors_between_scalars() {
    for types in signatures() {
        let back = reversed(&types);
        let of = |types: &[&str]| types.iter().map(|ty| value_type(ty)).collect();
        let reverse = Import::func_typed(
            "host",
            "reverse",
            |_, args, results| {
                for (result, arg) in results.iter_mut().zip(args.iter().rev()) {
                    *result = arg.clone();
                }
                Ok(())
            },
            FunctionType::new(of(&types), of(&back)),
        );
        let source = format!(
            "(module (import \"host\" \"reverse\" (func $reverse (param {}) (result {results})))
                (func (export \"run\") (result {results}) {} (call $reverse)))",
            types.join(" "),
            constants(&samples(&types)),
            results = back.join(" "),
        );
        let got = instantiate(&source, &[reverse]).invoke("run", &[]).unwrap();
        assert_eq!(got, reversed(&samples(&types)), "{types:?}");
    }
}

#[test]
fn branches_and_exceptions_carry_vectors_between_scalars() {
    // Blocks that carry about ten integers are refused, with or without vectors.
    for types in signatures().into_iter().filter(|types| types.len() < 10) {
        let list = types.join(" ");
        let values = samples(&types);
        let arguments = constants(&values);
        let source = format!(
            "(module (tag $tag (param {list}))
                (func $id (param {list}) (result {list}) {})
                (func (export \"branch\") (param $n i32) (result {list})
                    (i64.const 5) (v128.const i64x2 6 7)
                    (block $out (result {list})
                        (block $other (result {list})
                            {arguments} (br_table $out $other $out (local.get $n)))
                        (call $id))
                    (return))
                (func (export \"loop\") (param $n i32) (result {list})
                    {arguments}
                    (loop $again (param {list}) (result {list})
                        (call $id)
                        (br_if $again (local.tee $n (i32.sub (local.get $n) (i32.const 1))))))
                (func (export \"throw\") (result {list})
                    (i64.const 5) (v128.const i64x2 6 7)
                    (block $caught (result {list})
                        (try_table (catch $tag $caught) {arguments} (throw $tag))
                        unreachable)
                    (return))
                (func $fail (loop (br_if 0 (i32.const 0))) {arguments} (throw $tag))
                (func (export \"call\") (result {list})
                    (i64.const 5)
                    (block $caught (result {list})
                        (try_table (catch $tag $caught) (call $fail))
                        unreachable)
                    (return)))",
            gets(0..types.len()),
        );
        let mut instance = instantiate(&source, &[]);
        for n in 0..3 {
            let got = instance.invoke("branch", &[Value::I32(n)]).unwrap();
            assert_eq!(got, values, "branch {n} with {types:?}");
        }
        let got = instance.invoke("loop", &[Value::I32(3)]).unwrap();
        assert_eq!(got, values, "loop with {types:?}");
        let got = instance.invoke("throw", &[]).unwrap();
        assert_eq!(got, values, "throw with {types:?}");
        let got = instance.invoke("call", &[]).unwrap();
        assert_eq!(got, values, "throw in a callee with {types:?}");
    }
}

/// More vectors than there are registers live across a call, next to scalars
/// and to a vector that is never written.
#[test]
fn locals_of_all_widths_survive_calls() {
    let types = ["v128", "i32", "v128", "f64", "v128", "v128", "i64", "f32"];
    let count = 40;
    let ty = |index: usize| types[index % types.len()];
    let values: Vec<_> = (0..count).map(|index| sample(ty(index), index)).collect();
    let locals: String = (0..count).map(|index| format!("{} ", ty(index))).collect();
    let set: String = (0..count)
        .map(|index| format!("(local.set {index} {})", constant(&values[index])))
        .collect();
    let source = format!(
        "(module (func $clobber (param v128) (result v128)
                (if (i32.wrap_i64 (i64x2.extract_lane 0 (local.get 0))) (then
                    (return (call $clobber
                        (i64x2.sub (local.get 0) (i64x2.splat (i64.const 1)))))))
                (local.get 0))
            (func (export \"run\") (result {locals} v128 v128)
                (local {locals}) (local $written v128) (local $unwritten v128)
                {set} (call $clobber (v128.const i64x2 3 3)) (local.set $written)
                {} (call $clobber (v128.const i64x2 2 2)) (drop)
                (local.get $written) (local.get $unwritten)))",
        gets(0..count),
    );
    let mut instance = instantiate(&source, &[]);
    let mut expected = values;
    expected.extend([vector(0, 0), vector(0, 0)]);
    assert_eq!(instance.invoke("run", &[]).unwrap(), expected);
}

/// The owner, another instance and the host see one global, and its
/// neighbours keep their values.
#[test]
fn instances_share_vector_globals() {
    let owner = "(module
        (global (export \"before\") (mut i64) (i64.const 11))
        (global $shared (export \"shared\") (mut v128) (v128.const i64x2 1 2))
        (global (export \"after\") (mut i64) (i64.const 22))
        (global $fixed (export \"fixed\") v128 (v128.const i64x2 3 4))
        (func (export \"read\") (result v128) (global.get $shared))
        (func (export \"write\") (param v128) (global.set $shared (local.get 0))))";
    let user = "(module
        (import \"owner\" \"shared\" (global $shared (mut v128)))
        (import \"owner\" \"fixed\" (global $fixed v128))
        (import \"host\" \"given\" (global $given v128))
        (global $copy v128 (global.get $fixed))
        (func (export \"read\") (result v128 v128 v128 v128)
            (global.get $shared) (global.get $fixed) (global.get $given) (global.get $copy))
        (func (export \"write\") (param v128) (global.set $shared (local.get 0))))";
    let [owner, user] = [owner, user].map(|source| wat::parse_str(source).unwrap());
    let (engine, mut world) = (engine(), RuntimeWorld::new());
    let owner = world
        .instantiate(&engine, Module::new("owner", &owner).unwrap(), &[])
        .unwrap();
    let exports = world.instance(owner).unwrap().exports().unwrap();
    let mut imports: Vec<_> = exports
        .into_iter()
        .map(|(name, value)| Import::new("owner", &name, value))
        .collect();
    imports.push(Import::global("host", "given", vector(5, 6), false));
    let user = world
        .instantiate(&engine, Module::new("user", &user).unwrap(), &imports)
        .unwrap();
    let others = [vector(3, 4), vector(5, 6), vector(3, 4)];
    let seen = |world: &mut RuntimeWorld, shared: Value| {
        assert_eq!(world.invoke(owner, "read", &[]).unwrap(), [shared.clone()]);
        let instance = world.instance(owner).unwrap();
        assert_eq!(instance.get_global("shared").unwrap(), Some(shared.clone()));
        for (name, value) in [("before", 11), ("after", 22)] {
            let global = instance.get_global(name).unwrap();
            assert_eq!(global, Some(Value::I64(value)), "{name}");
        }
        let mut expected = vec![shared];
        expected.extend(others.clone());
        assert_eq!(world.invoke(user, "read", &[]).unwrap(), expected);
    };
    seen(&mut world, vector(1, 2));
    let (first, second) = (vector(u64::MAX, 7), vector(8, u64::MAX));
    world.invoke(user, "write", &[first.clone()]).unwrap();
    seen(&mut world, first);
    world.invoke(owner, "write", &[second.clone()]).unwrap();
    seen(&mut world, second);
}

/// Vectors in structs and arrays are not supported. Every access is refused
/// before anything runs.
#[test]
fn vector_fields_are_refused() {
    let new = [
        "(struct.new_default $s)",
        "(array.new_default $a (i32.const 2))",
    ];
    for access in [
        format!("(drop (struct.get $s 0 {}))", new[0]),
        format!("(struct.set $s 0 {} (local.get 0))", new[0]),
        "(drop (struct.new $s (local.get 0)))".to_string(),
        format!("(drop (array.get $a {} (i32.const 0)))", new[1]),
        format!("(array.set $a {} (i32.const 0) (local.get 0))", new[1]),
        "(drop (array.new $a (local.get 0) (i32.const 2)))".to_string(),
        "(drop (array.new_fixed $a 1 (local.get 0)))".to_string(),
    ] {
        let wasm = wat::parse_str(format!(
            "(module (type $s (struct (field (mut v128)))) (type $a (array (mut v128)))
                (func (export \"run\") (local v128) {access}))"
        ))
        .unwrap();
        assert!(Instance::new(&engine(), &wasm, &[]).is_err(), "{access}");
    }
}
