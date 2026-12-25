//! An operation may put its result in the register of one of its operands. It
//! must have read every operand by then. Each operation runs in all the forms
//! that let registers coincide, against one where every operand stays alive.
#![cfg(all(sf_jit, any(target_arch = "x86_64", target_arch = "aarch64")))]

use sf_nano_core::{Config, Engine, Instance, Tier, Value};

/// `operands>result` types with the operations of that shape. An operation may
/// carry immediates. `v` is a vector, compared as the lanes the name implies.
const SHAPES: &[(&str, &str)] = &[
    ("ff>f", "add sub mul div min max copysign"),
    ("f>f", "abs neg sqrt ceil floor trunc nearest"),
    ("ff>i", "eq ne lt gt le ge"),
    (
        "ii>i",
        "add sub mul div_s div_u rem_s rem_u and or xor shl shr_s shr_u rotl rotr",
    ),
    ("ii>i", "eq ne lt_s lt_u gt_s gt_u le_s le_u ge_s ge_u"),
    ("i>i", "clz ctz popcnt eqz extend8_s extend16_s"),
];

/// Operations whose operand and result types differ in width or kind.
const MIXED: &[(&str, &str, &str)] = &[
    ("i32.wrap_i64", "I", "i"),
    ("i64.extend_i32_s", "i", "I"),
    ("i64.extend_i32_u", "i", "I"),
    ("i64.extend32_s", "I", "I"),
    ("i32.trunc_f32_s", "f", "i"),
    ("i32.trunc_f32_u", "f", "i"),
    ("i32.trunc_f64_s", "F", "i"),
    ("i32.trunc_f64_u", "F", "i"),
    ("i64.trunc_f32_s", "f", "I"),
    ("i64.trunc_f32_u", "f", "I"),
    ("i64.trunc_f64_s", "F", "I"),
    ("i64.trunc_f64_u", "F", "I"),
    ("i32.trunc_sat_f32_s", "f", "i"),
    ("i32.trunc_sat_f32_u", "f", "i"),
    ("i32.trunc_sat_f64_s", "F", "i"),
    ("i32.trunc_sat_f64_u", "F", "i"),
    ("i64.trunc_sat_f32_s", "f", "I"),
    ("i64.trunc_sat_f32_u", "f", "I"),
    ("i64.trunc_sat_f64_s", "F", "I"),
    ("i64.trunc_sat_f64_u", "F", "I"),
    ("f32.convert_i32_s", "i", "f"),
    ("f32.convert_i32_u", "i", "f"),
    ("f32.convert_i64_s", "I", "f"),
    ("f32.convert_i64_u", "I", "f"),
    ("f64.convert_i32_s", "i", "F"),
    ("f64.convert_i32_u", "i", "F"),
    ("f64.convert_i64_s", "I", "F"),
    ("f64.convert_i64_u", "I", "F"),
    ("f32.demote_f64", "F", "f"),
    ("f64.promote_f32", "f", "F"),
    ("i32.reinterpret_f32", "f", "i"),
    ("i64.reinterpret_f64", "F", "I"),
    ("f32.reinterpret_i32", "i", "f"),
    ("f64.reinterpret_i64", "I", "F"),
    ("select", "iii", "i"),
    ("select", "IIi", "I"),
    ("select", "ffi", "f"),
    ("select", "FFi", "F"),
];

const VECTOR: &[(&str, &str, &str)] = &[
    ("vv", "v", "v128.and v128.andnot v128.or v128.xor i8x16.swizzle i32x4.dot_i16x8_s i16x8.q15mulr_sat_s"),
    ("vv", "v", "i8x16.narrow_i16x8_s i8x16.narrow_i16x8_u i16x8.narrow_i32x4_s i16x8.narrow_i32x4_u"),
    ("vv", "v", "i8x16.shuffle@0@17@2@19@4@21@6@23@8@25@10@27@12@29@14@31 i8x16.shuffle@16@17@18@19@4@5@6@7@24@25@26@27@12@13@14@15"),
    ("vv", "v", "i8x16.add i8x16.sub i8x16.add_sat_s i8x16.add_sat_u i8x16.sub_sat_s i8x16.sub_sat_u i8x16.min_s i8x16.min_u i8x16.max_s i8x16.max_u i8x16.avgr_u"),
    ("vv", "v", "i8x16.eq i8x16.ne i8x16.lt_s i8x16.lt_u i8x16.gt_s i8x16.gt_u i8x16.le_s i8x16.le_u i8x16.ge_s i8x16.ge_u"),
    ("vv", "v", "i16x8.add i16x8.sub i16x8.mul i16x8.add_sat_s i16x8.add_sat_u i16x8.sub_sat_s i16x8.sub_sat_u i16x8.min_s i16x8.min_u i16x8.max_s i16x8.max_u i16x8.avgr_u"),
    ("vv", "v", "i16x8.eq i16x8.ne i16x8.lt_s i16x8.lt_u i16x8.gt_s i16x8.gt_u i16x8.le_s i16x8.le_u i16x8.ge_s i16x8.ge_u"),
    ("vv", "v", "i32x4.add i32x4.sub i32x4.mul i32x4.min_s i32x4.min_u i32x4.max_s i32x4.max_u"),
    ("vv", "v", "i32x4.eq i32x4.ne i32x4.lt_s i32x4.lt_u i32x4.gt_s i32x4.gt_u i32x4.le_s i32x4.le_u i32x4.ge_s i32x4.ge_u"),
    ("vv", "v", "i64x2.add i64x2.sub i64x2.mul i64x2.eq i64x2.ne i64x2.lt_s i64x2.gt_s i64x2.le_s i64x2.ge_s"),
    ("vv", "v", "i16x8.extmul_low_i8x16_s i16x8.extmul_high_i8x16_s i16x8.extmul_low_i8x16_u i16x8.extmul_high_i8x16_u"),
    ("vv", "v", "i32x4.extmul_low_i16x8_s i32x4.extmul_high_i16x8_s i32x4.extmul_low_i16x8_u i32x4.extmul_high_i16x8_u"),
    ("vv", "v", "i64x2.extmul_low_i32x4_s i64x2.extmul_high_i32x4_s i64x2.extmul_low_i32x4_u i64x2.extmul_high_i32x4_u"),
    ("vv", "v", "f32x4.add f32x4.sub f32x4.mul f32x4.div f32x4.min f32x4.max f32x4.pmin f32x4.pmax"),
    ("vv", "v", "f64x2.add f64x2.sub f64x2.mul f64x2.div f64x2.min f64x2.max f64x2.pmin f64x2.pmax"),
    ("vv", "v", "f32x4.eq f32x4.ne f32x4.lt f32x4.gt f32x4.le f32x4.ge f64x2.eq f64x2.ne f64x2.lt f64x2.gt f64x2.le f64x2.ge"),
    ("vvv", "v", "v128.bitselect"),
    ("vvi", "v", "select"),
    ("v", "v", "v128.not i8x16.abs i8x16.neg i8x16.popcnt i16x8.abs i16x8.neg i32x4.abs i32x4.neg i64x2.abs i64x2.neg"),
    ("v", "v", "f32x4.abs f32x4.neg f32x4.sqrt f32x4.ceil f32x4.floor f32x4.trunc f32x4.nearest"),
    ("v", "v", "f64x2.abs f64x2.neg f64x2.sqrt f64x2.ceil f64x2.floor f64x2.trunc f64x2.nearest"),
    ("v", "v", "i16x8.extadd_pairwise_i8x16_s i16x8.extadd_pairwise_i8x16_u i32x4.extadd_pairwise_i16x8_s i32x4.extadd_pairwise_i16x8_u"),
    ("v", "v", "i16x8.extend_low_i8x16_s i16x8.extend_high_i8x16_s i16x8.extend_low_i8x16_u i16x8.extend_high_i8x16_u"),
    ("v", "v", "i32x4.extend_low_i16x8_s i32x4.extend_high_i16x8_s i32x4.extend_low_i16x8_u i32x4.extend_high_i16x8_u"),
    ("v", "v", "i64x2.extend_low_i32x4_s i64x2.extend_high_i32x4_s i64x2.extend_low_i32x4_u i64x2.extend_high_i32x4_u"),
    ("v", "v", "i32x4.trunc_sat_f32x4_s i32x4.trunc_sat_f32x4_u i32x4.trunc_sat_f64x2_s_zero i32x4.trunc_sat_f64x2_u_zero"),
    ("v", "v", "f32x4.convert_i32x4_s f32x4.convert_i32x4_u f64x2.convert_low_i32x4_s f64x2.convert_low_i32x4_u f32x4.demote_f64x2_zero f64x2.promote_low_f32x4"),
    ("vi", "v", "i8x16.shl i8x16.shr_s i8x16.shr_u i16x8.shl i16x8.shr_s i16x8.shr_u i32x4.shl i32x4.shr_s i32x4.shr_u i64x2.shl i64x2.shr_s i64x2.shr_u"),
    ("vi", "v", "i8x16.replace_lane@9 i16x8.replace_lane@5 i32x4.replace_lane@2"),
    ("vI", "v", "i64x2.replace_lane@1"),
    ("vf", "v", "f32x4.replace_lane@0 f32x4.replace_lane@3"),
    ("vF", "v", "f64x2.replace_lane@0 f64x2.replace_lane@1"),
    ("v", "i", "v128.any_true i8x16.all_true i16x8.all_true i32x4.all_true i64x2.all_true i8x16.bitmask i16x8.bitmask i32x4.bitmask i64x2.bitmask"),
    ("v", "i", "i8x16.extract_lane_s@9 i8x16.extract_lane_u@9 i16x8.extract_lane_s@5 i16x8.extract_lane_u@5 i32x4.extract_lane@2"),
    ("v", "f", "f32x4.extract_lane@0 f32x4.extract_lane@3"),
    ("v", "F", "f64x2.extract_lane@0 f64x2.extract_lane@1"),
    ("f", "v", "f32x4.splat"),
    ("F", "v", "f64x2.splat"),
    ("i", "v", "i8x16.splat i16x8.splat i32x4.splat"),
];

fn wasm_type(ty: char) -> &'static str {
    match ty {
        'i' => "i32",
        'I' => "i64",
        'f' => "f32",
        'F' => "f64",
        'v' => "v128",
        _ => unreachable!("{ty}"),
    }
}

/// The value of an operand, from the two raw words the caller passes for it.
fn unpack(ty: char, index: usize) -> String {
    let (low, high) = (2 * index, 2 * index + 1);
    match ty {
        'i' => format!("(i32.wrap_i64 (local.get {low}))"),
        'I' => format!("(local.get {low})"),
        'f' => format!("(f32.reinterpret_i32 (i32.wrap_i64 (local.get {low})))"),
        'F' => format!("(f64.reinterpret_i64 (local.get {low}))"),
        _ => format!("(i64x2.replace_lane 1 (i64x2.splat (local.get {low})) (local.get {high}))"),
    }
}

/// The two raw words of a result.
fn pack(ty: char, value: &str) -> String {
    let zero = "(i64.const 0)";
    match ty {
        'i' => format!("(i64.extend_i32_u {value}) {zero}"),
        'I' => format!("{value} {zero}"),
        'f' => format!("(i64.extend_i32_u (i32.reinterpret_f32 {value})) {zero}"),
        'F' => format!("(i64.reinterpret_f64 {value}) {zero}"),
        _ => format!("(i64x2.extract_lane 0 {value}) (i64x2.extract_lane 1 {value})"),
    }
}

/// A temporary with the value of a local, in a register the result may take.
fn temporary(ty: char, name: &str) -> String {
    unchanged(ty, &format!("(local.get {name})"))
}

/// `read`, passed through an operation that changes nothing.
fn unchanged(ty: char, read: &str) -> String {
    match ty {
        'i' => format!("(i32.xor {read} (global.get $zero32))"),
        'I' => format!("(i64.xor {read} (global.get $zero64))"),
        'v' => format!("(v128.not (v128.not {read}))"),
        _ => format!("({0}.neg ({0}.neg {read}))", wasm_type(ty)),
    }
}

/// Functions named `reference`, `f0`, `f1`.. taking two words per operand, and
/// `same`, which passes the first operand for every one of its type.
fn module(op: &str, operands: &str, result: char) -> (Vec<u8>, usize, bool) {
    let types: Vec<char> = operands.chars().collect();
    let op = op.replace('@', " ");
    let names: Vec<String> = (0..types.len()).map(|n| format!("$x{n}")).collect();
    let locals: String = names
        .iter()
        .zip(&types)
        .map(|(name, &ty)| format!("(local {name} {}) ", wasm_type(ty)))
        .collect();
    let apply = |args: &[String]| format!("({op} {})", args.join(" "));
    let get = |n: usize| format!("(local.get {})", names[n]);
    // Reading an operand once more keeps it, and its register, alive.
    let keep = |n: usize| format!("(global.set $sink_{} {})", types[n], get(n));

    let mut bodies: Vec<(String, String)> = Vec::new();
    let all: Vec<usize> = (0..types.len()).collect();
    for temporaries in 0..1usize << types.len() {
        let is_temporary = |n: usize| temporaries >> n & 1 == 1;
        let args: Vec<String> = all
            .iter()
            .map(|&n| match is_temporary(n) {
                true => temporary(types[n], &names[n]),
                false => get(n),
            })
            .collect();
        let kept: String = all
            .iter()
            .filter(|&&n| !is_temporary(n))
            .map(|&n| keep(n))
            .collect();
        let name = match temporaries {
            0 => "reference".to_string(),
            _ => format!("f{}", bodies.len() - 1),
        };
        bodies.push((name, format!("(local.set $r {}) {kept}", apply(&args))));
        if temporaries != 0 {
            // A local has a register of its own. A result that is used at once
            // takes one that is free by then, such as that of a temporary.
            let result = unchanged(result, &apply(&args));
            let name = format!("f{}", bodies.len() - 1);
            bodies.push((name, format!("(local.set $r {result}) {kept}")));
        }
    }
    let plain: Vec<String> = all.iter().map(|&n| get(n)).collect();
    for n in all.iter().copied().filter(|&n| types[n] == result) {
        // The result replaces the operand in the operand's own local.
        let others: String = all.iter().filter(|&&m| m != n).map(|&m| keep(m)).collect();
        let body = format!(
            "(local.set {} {}) {others} (local.set $r {})",
            names[n],
            apply(&plain),
            get(n)
        );
        bodies.push((format!("f{}", bodies.len() - 1), body));
    }
    let forms = bodies.len() - 1;
    let same = types.len() > 1 && types[0] == types[1];
    if same {
        let args: Vec<String> = all
            .iter()
            .map(|&n| get(if types[n] == types[0] { 0 } else { n }))
            .collect();
        let body = match types[0] == result {
            true => format!(
                "(local.set $x0 {}) (local.set $r (local.get $x0))",
                apply(&args)
            ),
            false => format!("(local.set $r {})", apply(&args)),
        };
        bodies.push(("same".to_string(), body));
    }

    let params = "(param i64 i64) ".repeat(types.len());
    let unpacked: String = all
        .iter()
        .map(|&n| format!("(local.set {} {}) ", names[n], unpack(types[n], n)))
        .collect();
    let mut source = String::from(
        "(module (global $zero32 (mut i32) (i32.const 0)) (global $zero64 (mut i64) (i64.const 0))
         (global $sink_i (mut i32) (i32.const 0)) (global $sink_I (mut i64) (i64.const 0))
         (global $sink_f (mut f32) (f32.const 0)) (global $sink_F (mut f64) (f64.const 0))
         (global $sink_v (mut v128) (v128.const i64x2 0 0))\n",
    );
    for (name, body) in &bodies {
        source.push_str(&format!(
            "(func (export \"{name}\") {params} (result i64 i64) {locals} (local $r {}) {unpacked} {body} {})\n",
            wasm_type(result),
            pack(result, "(local.get $r)")
        ));
    }
    source.push(')');
    let wasm = wat::parse_str(&source).unwrap_or_else(|error| panic!("{error}\n{source}"));
    (wasm, forms, same)
}

/// Any NaN stands for every other: which one an operation returns is open.
fn canonical(op: &str, result: char, words: [u64; 2]) -> [u64; 2] {
    let f64_lane = |word: u64| {
        if f64::from_bits(word).is_nan() {
            u64::MAX
        } else {
            word
        }
    };
    let f32_lane = |word: u32| {
        if f32::from_bits(word).is_nan() {
            u32::MAX
        } else {
            word
        }
    };
    let f32_lanes = |word: u64| {
        u64::from(f32_lane(word as u32)) | u64::from(f32_lane((word >> 32) as u32)) << 32
    };
    match result {
        'f' => [u64::from(f32_lane(words[0] as u32)), 0],
        'F' => [f64_lane(words[0]), 0],
        'v' if op.starts_with("f32x4") => words.map(f32_lanes),
        'v' if op.starts_with("f64x2") => words.map(f64_lane),
        _ => words,
    }
}

fn inputs(ty: char) -> Vec<[u64; 2]> {
    let single = |xs: &[f32]| -> Vec<u64> { xs.iter().map(|x| u64::from(x.to_bits())).collect() };
    let double = |xs: &[f64]| -> Vec<u64> { xs.iter().map(|x| x.to_bits()).collect() };
    let scalar = |words: Vec<u64>| words.into_iter().map(|word| [word, 0]).collect();
    match ty {
        'i' => scalar(vec![0, 1, 5, 0x8000_0000, 0xffff_ffff, 0x1234_89ab]),
        'I' => scalar(vec![0, 1, 37, 1 << 63, u64::MAX, 0x1234_5678_9abc_def0]),
        'f' => scalar(single(&[
            0.0,
            -0.0,
            1.5,
            -2.5,
            3e9,
            f32::INFINITY,
            f32::NAN,
        ])),
        'F' => scalar(double(&[
            0.0,
            -0.0,
            1.5,
            -2.5,
            3e9,
            f64::NEG_INFINITY,
            f64::NAN,
        ])),
        _ => {
            let pair = |a: f32, b: f32| u64::from(a.to_bits()) | u64::from(b.to_bits()) << 32;
            vec![
                [0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210],
                [0x8000_7fff_ff01_0080, 0x0503_1f0e_0010_ff07],
                [pair(-0.0, 1.5), pair(f32::NAN, -7.25)],
                [pair(0.0, -1.5), pair(3.0, f32::INFINITY)],
                [(-0.0f64).to_bits(), 2.5f64.to_bits()],
                [0.0f64.to_bits(), (-3.75f64).to_bits()],
            ]
        }
    }
}

fn check(op: &str, operands: &str, result: char, wrong: &mut Vec<String>) {
    let (wasm, forms, same) = module(op, operands, result);
    let engine = Engine::new(Config::new().tier(Tier::Jit)).unwrap();
    let mut instance = match Instance::new(&engine, &wasm, &[]) {
        Ok(instance) => instance,
        Err(error) => return wrong.push(format!("{op} was refused: {error:?}")),
    };
    // `None` is a trap.
    let mut call = |name: &str, args: &[[u64; 2]]| -> Option<[u64; 2]> {
        let args: Vec<Value> = args
            .iter()
            .flatten()
            .map(|&word| Value::I64(word as i64))
            .collect();
        let words = instance.invoke(name, &args).ok()?;
        match words[..] {
            [Value::I64(low), Value::I64(high)] => {
                Some(canonical(op, result, [low as u64, high as u64]))
            }
            _ => unreachable!(),
        }
    };
    let choices: Vec<Vec<[u64; 2]>> = operands.chars().map(inputs).collect();
    let total: usize = choices.iter().map(Vec::len).product();
    let mut bad = std::collections::BTreeSet::new();
    for number in 0..total {
        let mut rest = number;
        let args: Vec<[u64; 2]> = choices
            .iter()
            .map(|choice| {
                let arg = choice[rest % choice.len()];
                rest /= choice.len();
                arg
            })
            .collect();
        let want = call("reference", &args);
        for form in 0..forms {
            let got = call(&format!("f{form}"), &args);
            if got != want && bad.insert(form) {
                wrong.push(format!(
                    "{op} f{form} {args:x?}: {got:x?}, expected {want:x?}"
                ));
            }
        }
        if same {
            let first = operands.chars().next().unwrap();
            let equal: Vec<[u64; 2]> = operands
                .chars()
                .zip(&args)
                .map(|(ty, &arg)| if ty == first { args[0] } else { arg })
                .collect();
            let (got, want) = (call("same", &args), call("reference", &equal));
            if got != want && bad.insert(usize::MAX) {
                wrong.push(format!("{op} same {args:x?}: {got:x?}, expected {want:x?}"));
            }
        }
    }
}

#[test]
fn scalar_operations_read_all_operands_first() {
    let mut wrong = Vec::new();
    for (shape, ops) in SHAPES {
        let (operands, result) = shape.split_once('>').unwrap();
        for op in ops.split_whitespace() {
            for wide in [false, true] {
                let ty = |c: char| if wide { c.to_ascii_uppercase() } else { c };
                let kind = operands.chars().next().unwrap();
                // Comparisons give an i32 whatever they compare.
                let compares = op == "eqz"
                    || ["eq", "ne", "lt", "gt", "le", "ge"]
                        .contains(&op.split('_').next().unwrap());
                let result = result.chars().next().unwrap();
                let result = if compares { 'i' } else { ty(result) };
                let name = format!("{}.{op}", wasm_type(ty(kind)));
                let operands: String = operands.chars().map(ty).collect();
                check(&name, &operands, result, &mut wrong);
            }
        }
    }
    for &(op, operands, result) in MIXED {
        check(op, operands, result.chars().next().unwrap(), &mut wrong);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn vector_operations_read_all_operands_first() {
    let mut wrong = Vec::new();
    for &(operands, result, ops) in VECTOR {
        for op in ops.split_whitespace() {
            check(op, operands, result.chars().next().unwrap(), &mut wrong);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
