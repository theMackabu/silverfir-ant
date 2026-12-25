//! Functions over the compiler RAM budget take the template compiler. Their
//! callers cannot tell, so they are called like any other function.
#![cfg(all(
    sf_jit,
    sf_interp,
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
))]

use sf_nano_core::{Config, Engine, Import, Instance, Module, RuntimeWorld, Tier, Value};

/// Enough for the callers below, too little for a body with `PADDING` nops.
const BUDGET: u32 = 160 * 400;
const PADDING: usize = 400;

fn engine(tier: Tier, budget: u32) -> Engine {
    let config = Config::new().tier(tier).compiler_ram_budget_bytes(budget);
    Engine::new(config).unwrap()
}

/// The JIT with and without a budget, and the interpreter.
fn engines() -> impl Iterator<Item = (String, Engine)> {
    Tier::ALL.iter().flat_map(|&tier| {
        [BUDGET, u32::MAX].map(|budget| (format!("{tier:?} {budget}"), engine(tier, budget)))
    })
}

/// `$callee` takes `types` and combines them so that each one and its place
/// matters.
fn callee(types: &[&str], result: &str) -> String {
    let convert = |from: &str| match (from, result) {
        ("i32", "i64") => "i64.extend_i32_s",
        _ => "",
    };
    let body: String = types
        .iter()
        .enumerate()
        .map(|(index, ty)| {
            if *ty == "i64" && result == "i32" {
                // One type at a time on the stack: compare on an empty one.
                format!(
                    "local.get {index} i64.const 1000 i64.lt_s local.set $bit
                     local.get $sum i32.const 3 i32.mul local.get $bit i32.add local.set $sum\n"
                )
            } else if convert(ty).is_empty() {
                format!(
                    "local.get $sum {result}.const 3 {result}.mul local.get {index} {result}.add
                     local.set $sum\n"
                )
            } else {
                // The template compiler has no widening: count it by its sign.
                format!(
                    "local.get {index} if local.get $sum i64.const 7 i64.add local.set $sum end\n"
                )
            }
        })
        .collect();
    format!(
        "(func $callee (export \"callee\") (type $t) (local $sum {result}) (local $bit i32)
            {} {body} local.get $sum)",
        "nop ".repeat(PADDING)
    )
}

fn arguments(types: &[&str]) -> (String, Vec<Value>) {
    let number = |index: usize| index as i32 * 11 + 5;
    let text = types.iter().enumerate();
    (
        text.clone()
            .map(|(index, ty)| format!("({ty}.const {}) ", number(index)))
            .collect(),
        text.map(|(index, ty)| match *ty {
            "i32" => Value::I32(number(index)),
            _ => Value::I64(number(index).into()),
        })
        .collect(),
    )
}

/// Signatures below, at and above the number of arguments passed in registers.
fn signatures() -> impl Iterator<Item = (Vec<&'static str>, &'static str)> {
    (0..=14).flat_map(|count| {
        let kinds = [["i32", "i32"], ["i64", "i64"], ["i32", "i64"]];
        kinds.into_iter().flat_map(move |kind| {
            let types: Vec<_> = (0..count).map(|index| kind[index % 2]).collect();
            ["i32", "i64"].map(|result| (types.clone(), result))
        })
    })
}

#[test]
fn optimized_functions_call_template_functions_in_every_way() {
    for (types, result) in signatures() {
        let signature = format!("(param {}) (result {result})", types.join(" "));
        let (constants, values) = arguments(&types);
        let forward: String = (0..types.len())
            .map(|index| format!("(local.get {index}) "))
            .collect();
        let caller = |name: &str, call: &str| {
            format!("(func (export \"{name}\") (result {result}) {constants} {call})")
        };
        let source = format!(
            "(module (type $t (func {signature})) (table 1 funcref) (elem (i32.const 0) $callee)
                {}
                (func $tail (type $t) {forward} (return_call $callee))
                (func $tail_table (type $t) {forward}
                    (return_call_indirect (type $t) (i32.const 0)))
                (func $tail_ref (type $t) {forward} (return_call_ref $t (ref.func $callee)))
                {} {} {} {} {} {})",
            callee(&types, result),
            caller("direct", "(call $callee)"),
            caller("table", "(call_indirect (type $t) (i32.const 0))"),
            caller("reference", "(call_ref $t (ref.func $callee))"),
            caller("tail", "(call $tail)"),
            caller("tail_table", "(call $tail_table)"),
            caller("tail_reference", "(call $tail_ref)"),
        );
        let wasm = wat::parse_str(&source).unwrap();
        let expected = Instance::new(&engine(Tier::Interp, u32::MAX), &wasm, &[])
            .unwrap()
            .invoke("callee", &values)
            .unwrap();
        for (name, engine) in engines() {
            let mut instance = Instance::new(&engine, &wasm, &[]).unwrap();
            let host = instance.invoke("callee", &values).unwrap();
            assert_eq!(host, expected, "{name}: host calls {signature}");
            for export in [
                "direct",
                "table",
                "reference",
                "tail",
                "tail_table",
                "tail_reference",
            ] {
                let got = instance.invoke(export, &[]).unwrap();
                assert_eq!(got, expected, "{name}: {export} call of {signature}");
            }
        }
    }
}

/// A template function in the table of one instance, called by another one.
#[test]
fn another_instance_calls_a_template_function_through_a_table() {
    for (types, result) in signatures().filter(|(types, _)| types.len() % 3 == 0) {
        let signature = format!("(param {}) (result {result})", types.join(" "));
        let (constants, values) = arguments(&types);
        let owner = format!(
            "(module (type $t (func {signature})) (table (export \"table\") 1 funcref)
                (elem (i32.const 0) $callee) {})",
            callee(&types, result)
        );
        let user = format!(
            "(module (type $t (func {signature})) (import \"owner\" \"table\" (table 1 funcref))
                (import \"owner\" \"callee\" (func $callee (type $t)))
                (func (export \"table\") (result {result})
                    {constants} (call_indirect (type $t) (i32.const 0)))
                (func (export \"import\") (result {result}) {constants} (call $callee)))"
        );
        let [owner, user] = [owner, user].map(|source| wat::parse_str(source).unwrap());
        for (name, engine) in engines() {
            let mut world = RuntimeWorld::new();
            let owner_id = world
                .instantiate(&engine, Module::new("owner", &owner).unwrap(), &[])
                .unwrap();
            let exports = world.instance(owner_id).unwrap().exports().unwrap();
            let imports: Vec<Import> = exports
                .into_iter()
                .map(|(export, value)| Import::new("owner", &export, value))
                .collect();
            let user_id = world
                .instantiate(&engine, Module::new("user", &user).unwrap(), &imports)
                .unwrap();
            let mut call = |id, export: &str, args: &[Value]| {
                let instance = world.instance_mut(id).unwrap();
                instance.invoke(export, args).unwrap()
            };
            let expected = call(owner_id, "callee", &values);
            for export in ["table", "import"] {
                let got = call(user_id, export, &[]);
                assert_eq!(got, expected, "{name}: {export} call of {signature}");
            }
        }
    }
}

/// The tests above mean nothing unless the callee really is over the budget:
/// then an instruction the template compiler does not take is refused.
#[test]
fn padded_functions_take_the_template_compiler() {
    let module = |padding: usize| {
        let nops = "nop ".repeat(padding);
        wat::parse_str(format!("(module (func {nops} f32.const 1 drop))")).unwrap()
    };
    let engine = engine(Tier::Jit, BUDGET);
    assert!(Instance::new(&engine, &module(0), &[]).is_ok());
    let refused = Instance::new(&engine, &module(PADDING), &[]).err().unwrap();
    assert!(refused.to_string().contains("RAM budget"), "{refused}");
}
