//! Spark 4.3.0 random suite: `rand`, `randn`, `uniform`, `randstr`.
//!
//! 1. Kernel RNG / math parity against JVM reference vectors.
//! 2. `restore()` payload hardening (valid-first single-field mutations).
//! 3. Embedded ANSI / legacy values, errors with full parameters, placement guards.
//! 4. Two-worker distributed execution over a Parquet scan.
//! 5. Live side-by-side parity with stock PySpark 4.3.0.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use goose_dataframe::Database;
use goose_function::FunctionId;
use goose_ir::{ExternalScalarRef, Fallibility, NullHandling, Volatility};
use goose_types::DataType as GooseType;
use serde_json::{Value, json};

use super::wave2_tests::{
    DistributedCluster, TempDir, analyze_sql, col_str, eval_embedded_result, open_embedded_db, write_wave2_parquet,
};
use crate::lower_plan::lower_read_to_plan;
use crate::spark_kernels::{
    BarrierPayload, KERNEL_VERSION, MAX_RANDSTR_LEN, Number, RandomPayload, SPARK_NAMESPACE, SeedPayload, SparkXorShiftRandom, UniformValue,
    fdlibm_log, spark_udf_registry, uniform_cast, uniform_range_proof, uniform_type,
};

// ---------------------------------------------------------------------------
// 1. Kernel parity
// ---------------------------------------------------------------------------

/// `new XORShiftRandom(seed)`: 3 x `nextDouble`, 5 x `nextGaussian` (fresh instance), as bits.
const XORSHIFT_VECTORS: &[(i64, [u64; 3], [u64; 5])] = &[
    (
        0,
        [0x3fe855fa65fe2d4c, 0x3fe0bfda186d8cf2, 0x3fb868adf4b63e48],
        [0x3ff9a7eebc759392, 0x3fc273d63f1acf95, 0xbfe402eb87901ade, 0xbfd22aaa92d82033, 0x3fedddffc58abf9c],
    ),
    (
        1,
        [0x3fe45d36fe13de68, 0x3fe32e28b982c625, 0x3fc14286a2cdce70],
        [0x3ffaf3f65dde5a4d, 0x3ff3a4473f5e0039, 0x3fe78dd49a297fcc, 0x3fdcda543dea2c6e, 0xbfd98dbcb345d63c],
    ),
    (
        -1,
        [0x3fd364c80f51cd8c, 0x3fd48d8643342e54, 0x3fecefe39f296487],
        [0xbff2d10d19544035, 0xbff1161f7a490d80, 0xbfca67629549aa54, 0x3fce4a039bb8865a, 0xc004a034bf5b928b],
    ),
    (
        42,
        [0x3fe3d06639e4c08b, 0x3fe04ea89c59f198, 0x3feaa40d7012f1c8],
        [0x40031369c11fb3d8, 0x3fc896844441a60d, 0x3fe77abeffa0ad8d, 0xbfe0b7e4e8bd739f, 0x40007b0d6a096aab],
    ),
];

/// `new XORShiftRandom(seed)`: 3 x `nextInt()`.
const NEXT_INT_VECTORS: &[(i64, [i32; 3])] = &[
    (0, [520798028, 1576938828, 437779267]),
    (1, [512468703, -837558680, 2053489943]),
    (-1, [20335744, 2141775558, -1723279260]),
    (42, [444206279, 1508163723, -1911958253]),
    (i64::MAX, [-1598723810, 642066133, 1201766355]),
    (i64::MIN, [-323407706, 2099386851, 1046686459]),
    (123456789, [-934249768, 26673778, -1643200137]),
];

/// `StrictMath.log(x)` bits.
const STRICT_LOG_VECTORS: &[(u64, u64)] = &[
    (0x3fb999999999999a, 0xc0026bb1bbb55515),
    (0x3fe0000000000000, 0xbfe62e42fefa39ef),
    (0x3fe8000000000000, 0xbfd269621134db92),
    (0x3ff3ae147ae147ae, 0x3fca7f70b7a83a7e),
    (0x0000000000000001, 0xc0874385446d71c3),
    (0x3fefffffffffffff, 0xbca0000000000000),
    (0x0010000000000000, 0xc086232bdd7abcd2),
    (0x01a56e1fc2f8f359, 0xc085963447f87fb5),
    (0x3feffffde7210be9, 0xbeb0c6f82d74d230),
];

#[test]
fn random_suite_kernel_rng_and_log_parity() {
    for (seed, doubles, gaussians) in XORSHIFT_VECTORS {
        let mut r = SparkXorShiftRandom::new(*seed);
        for (i, want) in doubles.iter().enumerate() {
            assert_eq!(r.next_double().to_bits(), *want, "seed {seed} nextDouble #{i}");
        }
        let mut r = SparkXorShiftRandom::new(*seed);
        for (i, want) in gaussians.iter().enumerate() {
            assert_eq!(r.next_gaussian().to_bits(), *want, "seed {seed} nextGaussian #{i}");
        }
    }
    for (seed, ints) in NEXT_INT_VECTORS {
        let mut r = SparkXorShiftRandom::new(*seed);
        for (i, want) in ints.iter().enumerate() {
            assert_eq!(r.next_bits(32), *want, "seed {seed} nextInt #{i}");
        }
    }
    for (x, want) in STRICT_LOG_VECTORS {
        assert_eq!(fdlibm_log(f64::from_bits(*x)).to_bits(), *want, "StrictMath.log({})", f64::from_bits(*x));
    }
    // Spark `Rand(7)` in partition 1 is `XORShiftRandom(7 + 1)`.
    assert_eq!(SparkXorShiftRandom::new(7i64.wrapping_add(1)).next_double().to_bits(), 0x3fdef422b6934f06);
}

/// `float_name` is JDK 17 `Double.toString` (`FloatingDecimal`), whose digits a DECIMAL
/// `uniform`, `bround` and two-argument `ceil` / `floor` of a DOUBLE use. Expected strings come
/// from JDK 17.0.12; the port also matched it on 35 million doubles (every power of two and
/// its neighbors, every power of ten and random bit patterns).
#[test]
fn random_suite_kernel_jdk17_double_to_string() {
    let cases: &[(f64, &str)] = &[
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (0.1, "0.1"),
        (0.001, "0.001"),
        (1e7, "1.0E7"),
        (1e23, "9.999999999999999E22"),
        (2e23, "1.9999999999999998E23"),
        (590295810358705651712.0, "5.9029581035870565E20"),
        (-590295810358705651712.0, "-5.9029581035870565E20"),
        (70368744177664.125, "7.036874417766412E13"),
        (9007199254740993.0, "9.007199254740992E15"),
        (5.960464477539063e-8, "5.9604644775390625E-8"),
        (f64::MAX, "1.7976931348623157E308"),
        (f64::MIN_POSITIVE, "2.2250738585072014E-308"),
        (f64::from_bits(1), "4.9E-324"),
        (f64::NAN, "NaN"),
        (f64::NEG_INFINITY, "-Infinity"),
    ];
    for &(v, want) in cases {
        assert_eq!(crate::spark_kernels::float_name(v), want, "{v:e}");
    }
}

/// `create_state` seeds `XORShiftRandom(seed + partitionIndex)` from the driver's partition
/// (or partition 0 for a single-row layout), and the stream continues across batches.
#[test]
fn random_suite_kernel_partition_index_and_batch_continuity() {
    use goose_function::{DriverContext, EvalContext, ScalarBatch};
    use goose_vector::{FlatVector, QueryDeadline, Vector};
    let never = || false;
    let ctx = EvalContext::new(&never, QueryDeadline::after_ms(None));
    let state = |layout: &str, partition: u64| {
        let payload = json!({"seed": 7, "layout": {"kind": layout}, "draw": {"kind": "Rand"}});
        let r = ext("random_stream", serde_json::to_vec(&payload).unwrap(), vec![], GooseType::Float64, false);
        spark_udf_registry().restore(&r, "test").unwrap().create_state(&DriverContext::new(partition)).unwrap()
    };
    let draws = |layout: &str, partition: u64, batches: &[usize]| {
        let mut state = state(layout, partition);
        let mut out = Vec::new();
        for &n in batches {
            match state.invoke(&ScalarBatch::new(&[], n), &ctx).unwrap() {
                Vector::Flat(FlatVector::Float64 { values, .. }) => out.extend(values.iter().map(|v| v.to_bits())),
                other => panic!("unexpected vector {other:?}"),
            }
        }
        out
    };
    let stream = |init: i64, n: usize| {
        let mut r = SparkXorShiftRandom::new(init);
        (0..n).map(|_| r.next_double().to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(draws("Driver", 0, &[2, 3]), stream(7, 5));
    assert_eq!(draws("Driver", 3, &[2, 3]), stream(10, 5));
    assert_eq!(draws("Driver", 3, &[1, 1, 3]), stream(10, 5));
    // A single-row layout is partition 0 whatever the driver, and admits one row only.
    assert_eq!(draws("SingleRow", 3, &[1]), stream(7, 1));
    let mut single = state("SingleRow", 3);
    single.invoke(&ScalarBatch::new(&[], 1), &ctx).unwrap();
    assert!(single.invoke(&ScalarBatch::new(&[], 1), &ctx).is_err());
}

fn dec(unscaled: &str, precision: u8, scale: i8) -> Number {
    Number::Decimal { unscaled: unscaled.into(), precision, scale }
}

#[test]
fn random_suite_uniform_type_cast_and_range_proof() {
    use GooseType::*;
    let f32n = |v: f32| Number::F32 { bits: v.to_bits() };
    let f64n = |v: f64| Number::F64 { bits: v.to_bits() };
    let cases: Vec<(Number, Number, GooseType)> = vec![
        (Number::I8 { v: 1 }, Number::I16 { v: 2 }, Int16),
        (Number::I32 { v: 1 }, Number::I64 { v: 2 }, Int64),
        (Number::I32 { v: 1 }, f32n(2.0), Float32),
        (f32n(1.5), f64n(2.5), Float64),
        (dec("10000", 10, 3), dec("20000", 5, 4), Decimal(5, 4)),
        (dec("20000", 5, 4), dec("10000", 10, 3), Decimal(10, 3)),
        (dec("15", 3, 1), dec("25", 3, 1), Decimal(3, 1)),
        (Number::I32 { v: 1 }, dec("25", 2, 1), Decimal(2, 1)),
        (dec("25", 2, 1), f64n(3.0), Float64),
    ];
    for (a, b, want) in cases {
        assert_eq!(uniform_type(&a, &b).unwrap(), want, "uniform_type({a:?}, {b:?})");
    }

    // Decimal endpoint validation.
    for bad in [dec("007", 3, 0), dec("1", 0, 0), dec("1", 39, 0), dec("1", 2, 3), dec("1", 2, -1), dec("100", 2, 0)] {
        assert!(bad.to_f64().is_err(), "{bad:?} must be rejected");
    }
    assert_eq!(dec("-25", 2, 1).to_f64().unwrap(), -2.5);

    use UniformValue as V;
    let cast_cases: Vec<(f64, GooseType, bool, Option<V>)> = vec![
        (2147483647.9, Int32, true, Some(V::I32(i32::MAX))),
        (2147483648.0, Int32, true, None),
        (2147483648.0, Int32, false, Some(V::I32(i32::MAX))),
        (-2147483648.9, Int32, true, Some(V::I32(i32::MIN))),
        (9223372036854775808.0, Int64, true, Some(V::I64(i64::MAX))),
        (-129.0, Int8, true, None),
        (-129.0, Int8, false, Some(V::I8(127))),
        (40000.0, Int16, false, Some(V::I16(-25536))),
        (f64::NAN, Int32, true, None),
        (f64::NAN, Int32, false, Some(V::I32(0))),
        (1e300, Float32, true, Some(V::F32(f32::INFINITY))),
        (0.65, Decimal(1, 1), true, Some(V::Decimal(7))),
        (0.95, Decimal(1, 1), true, None),
        (f64::INFINITY, Decimal(5, 2), false, None),
        (-1.25, Decimal(3, 1), false, Some(V::Decimal(-13))),
    ];
    for (x, ty, ansi, want) in cast_cases {
        let got = uniform_cast(x, &ty, ansi);
        match (got, want) {
            (Some(V::F32(g)), Some(V::F32(w))) => assert_eq!(g.to_bits(), w.to_bits()),
            (g, w) => assert_eq!(g, w, "uniform_cast({x}, {ty:?}, ansi={ansi})"),
        }
    }

    assert!(uniform_range_proof(0.0, 10.0, &Int32, true).is_ok());
    assert!(uniform_range_proof(0.0, 4294967296.0, &Int32, true).is_err());
    assert!(uniform_range_proof(0.0, 4294967296.0, &Int32, false).is_ok());
    assert!(uniform_range_proof(10.0, 2.0, &Decimal(5, 4), true).is_err());
    assert!(uniform_range_proof(0.0, f64::INFINITY, &Float64, true).is_ok());
}

// ---------------------------------------------------------------------------
// 2. restore() hardening
// ---------------------------------------------------------------------------

fn ext(name: &str, payload: Vec<u8>, args: Vec<GooseType>, ret: GooseType, nullable: bool) -> ExternalScalarRef {
    ExternalScalarRef {
        id: FunctionId::new(SPARK_NAMESPACE, name, KERNEL_VERSION),
        payload,
        argument_types: args,
        return_type: ret,
        volatility: Volatility::Volatile,
        fallibility: Fallibility::Infallible,
        nullable,
        null_handling: NullHandling::CalledOnNullInput,
    }
}

fn restore_random_stream(v: &Value, ret: &GooseType) -> bool {
    let r = ext("random_stream", serde_json::to_vec(v).unwrap(), vec![], ret.clone(), false);
    spark_udf_registry().restore(&r, "test").is_ok()
}

/// Every single-field mutation of `v`: an extra key in each object, each key removed,
/// and each scalar replaced by a value of another JSON type.
fn mutations(v: &Value) -> Vec<(String, Value)> {
    fn walk(v: &Value, path: &mut Vec<String>, out: &mut Vec<(Vec<String>, Value)>) {
        match v {
            Value::Object(m) => {
                out.push((path.clone(), Value::Null));
                for (k, c) in m {
                    path.push(k.clone());
                    walk(c, path, out);
                    path.pop();
                }
            }
            _ => out.push((path.clone(), v.clone())),
        }
    }
    fn at<'a>(v: &'a mut Value, path: &[String]) -> &'a mut Value {
        path.iter().fold(v, |v, k| &mut v[k.as_str()])
    }
    let mut nodes = Vec::new();
    walk(v, &mut Vec::new(), &mut nodes);
    let mut out = Vec::new();
    for (path, leaf) in nodes {
        let name = path.join(".");
        if matches!(at(&mut v.clone(), &path), Value::Object(_)) {
            let mut m = v.clone();
            at(&mut m, &path)["unexpected"] = json!(1);
            out.push((format!("{name}+unexpected"), m));
            continue;
        }
        // Every key is required, `seed` included (`null` is the unseeded form).
        let mut m = v.clone();
        let (key, parent) = path.split_last().unwrap();
        at(&mut m, parent).as_object_mut().unwrap().remove(key);
        out.push((format!("-{name}"), m));
        let wrong = match leaf {
            // Not an integer: serde also accepts a variant index as a tag.
            Value::String(_) => json!(true),
            Value::Bool(_) | Value::Number(_) | Value::Null => json!("x"),
            _ => unreachable!(),
        };
        let mut m = v.clone();
        *at(&mut m, &path) = wrong;
        out.push((format!("{name}=wrong-type"), m));
    }
    out
}

#[test]
fn random_suite_restore_rejects_every_single_field_mutation() {
    let f32b = 1.0f32.to_bits();
    let f64b = 2.0f64.to_bits();
    let numbers = [
        (json!({"kind": "I8", "v": 1}), json!({"kind": "I8", "v": 5})),
        (json!({"kind": "I16", "v": 1}), json!({"kind": "I16", "v": 5})),
        (json!({"kind": "I32", "v": 1}), json!({"kind": "I32", "v": 5})),
        (json!({"kind": "I64", "v": 1}), json!({"kind": "I64", "v": 5})),
        (json!({"kind": "F32", "bits": f32b}), json!({"kind": "F32", "bits": f32b})),
        (json!({"kind": "F64", "bits": f64b}), json!({"kind": "F64", "bits": f64b})),
        (
            json!({"kind": "Decimal", "unscaled": "15", "precision": 3, "scale": 1}),
            json!({"kind": "Decimal", "unscaled": "25", "precision": 3, "scale": 1}),
        ),
    ];
    let mut draws = vec![json!({"kind": "Rand"}), json!({"kind": "Randn"}), json!({"kind": "RandStr", "length": 4})];
    for ansi in [true, false] {
        for (min, max) in &numbers {
            draws.push(json!({"kind": "Uniform", "min": min, "max": max, "ansi": ansi}));
        }
    }
    let mut checked = 0;
    for layout in [json!({"kind": "Driver"}), json!({"kind": "SingleRow"})] {
        for draw in &draws {
            for seed in [json!(7), Value::Null] {
                let base = json!({"seed": seed, "layout": layout, "draw": draw});
                let ret = RandomPayload::decode(&serde_json::to_vec(&base).unwrap())
                    .and_then(|p| p.return_type())
                    .unwrap_or_else(|e| panic!("valid base {base} rejected: {e}"));
                assert!(restore_random_stream(&base, &ret), "valid base {base} must restore");
                // Facts are part of the contract.
                let wrong_ret = if ret == GooseType::Utf8 { GooseType::Float64 } else { GooseType::Utf8 };
                assert!(!restore_random_stream(&base, &wrong_ret), "{base} with return type {wrong_ret:?}");
                let mut args = ext("random_stream", serde_json::to_vec(&base).unwrap(), vec![], ret.clone(), false);
                args.argument_types = vec![GooseType::Int64];
                assert!(spark_udf_registry().restore(&args, "test").is_err(), "{base} with runtime args");
                for (what, m) in mutations(&base) {
                    assert!(!restore_random_stream(&m, &ret), "mutation {what} of {base} must be rejected: {m}");
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 500, "only {checked} mutations checked");

    // Value-level invalid payloads.
    let driver = json!({"kind": "Driver"});
    let bad_values = [
        json!({"kind": "RandStr", "length": MAX_RANDSTR_LEN + 1}),
        json!({"kind": "RandStr", "length": -1}),
        json!({"kind": "Uniform", "min": {"kind": "I8", "v": 128}, "max": {"kind": "I8", "v": 1}, "ansi": true}),
        json!({"kind": "Uniform", "min": {"kind": "I32", "v": 0}, "max": {"kind": "Decimal", "unscaled": "007", "precision": 3, "scale": 0}, "ansi": true}),
        json!({"kind": "Uniform", "min": {"kind": "I32", "v": 0}, "max": {"kind": "Decimal", "unscaled": "1", "precision": 2, "scale": 3}, "ansi": true}),
        // Not provably convertible: 10 does not fit DECIMAL(5,4).
        json!({"kind": "Uniform", "min": {"kind": "Decimal", "unscaled": "10000", "precision": 10, "scale": 3}, "max": {"kind": "Decimal", "unscaled": "20000", "precision": 5, "scale": 4}, "ansi": false}),
    ];
    for draw in bad_values {
        let p = json!({"seed": 0, "layout": driver, "draw": draw});
        for ret in [GooseType::Utf8, GooseType::Int8, GooseType::Int32, GooseType::Int64, GooseType::Decimal(5, 4), GooseType::Decimal(3, 0)] {
            assert!(!restore_random_stream(&p, &ret), "{p} must be rejected");
        }
    }
    // Positional (array) forms of the payload and of its tagged enums.
    for positional in [
        json!([7, {"kind": "Driver"}, {"kind": "Rand"}]),
        json!([null, {"kind": "Driver"}, {"kind": "Rand"}]),
        json!({"seed": 7, "layout": ["Driver"], "draw": {"kind": "Rand"}}),
        json!({"seed": 7, "layout": driver, "draw": ["RandStr", 4]}),
        json!({"seed": 7, "layout": driver, "draw": {"kind": "Uniform", "min": ["I32", 1], "max": {"kind": "I32", "v": 5}, "ansi": true}}),
    ] {
        assert!(!restore_random_stream(&positional, &GooseType::Float64), "{positional} must be rejected");
        assert!(!restore_random_stream(&positional, &GooseType::Utf8), "{positional} must be rejected");
        assert!(!restore_random_stream(&positional, &GooseType::Int32), "{positional} must be rejected");
        let err = RandomPayload::decode(positional.to_string().as_bytes()).unwrap_err();
        assert!(err.contains("array (positional form)"), "{positional}: {err}");
    }
    // A repeated key at any depth (`serde_json::Value` would keep only the last one).
    for repeated in [
        r#"{"seed":7,"seed":[1],"layout":{"kind":"Driver"},"draw":{"kind":"Rand"}}"#,
        r#"{"seed":7,"seed":null,"layout":{"kind":"Driver"},"draw":{"kind":"Rand"}}"#,
        r#"{"seed":7,"se\u0065d":8,"layout":{"kind":"Driver"},"draw":{"kind":"Rand"}}"#,
        r#"{"seed":7,"layout":{"kind":"Driver","kind":"SingleRow"},"draw":{"kind":"Rand"}}"#,
        r#"{"seed":7,"layout":{"kind":"Driver"},"draw":{"kind":"RandStr","length":4,"length":5}}"#,
    ] {
        let err = RandomPayload::decode(repeated.as_bytes()).unwrap_err();
        assert!(err.contains("repeated key `"), "{repeated}: {err}");
    }
    for repeated in [r#"{"seed":7,"seed":[1]}"#, r#"{"seed":7,"seed":null}"#, r#"{"seed":null,"seed":7}"#] {
        let err = SeedPayload::decode(repeated.as_bytes()).unwrap_err();
        assert!(err.contains("repeated key `seed`"), "{repeated}: {err}");
    }
    let err = SeedPayload::decode(br#"{"seed":[1]}"#).unwrap_err();
    assert!(err.contains("array (positional form)"), "{err}");
    assert!(SeedPayload::decode(br#"7"#).is_err());
    assert!(SeedPayload::decode(br#"{"seed":7}"#).is_ok());
    let err = BarrierPayload::decode(br#"[false]"#).unwrap_err();
    assert!(err.contains("array (positional form)"), "{err}");
    let err = BarrierPayload::decode(br#"{"nullable":false,"nullable":true}"#).unwrap_err();
    assert!(err.contains("repeated key `nullable`"), "{err}");
    assert_eq!(BarrierPayload::decode(br#"{"nullable":true}"#), Ok(BarrierPayload { nullable: true }));
    let huge = json!({"seed": 0, "layout": driver, "draw": {"kind": "Rand"}, "pad": "x".repeat(5000)});
    assert!(!restore_random_stream(&huge, &GooseType::Float64));
    assert!(RandomPayload::decode(&serde_json::to_vec(&huge).unwrap()).unwrap_err().contains("exceeds"));

    // spark.randn@1 keeps its wire contract and is now closed.
    let randn = |payload: &str, args: Vec<GooseType>| {
        spark_udf_registry()
            .restore(&ext("randn", payload.as_bytes().to_vec(), args, GooseType::Float64, false), "test")
            .is_ok()
    };
    assert!(randn(r#"{"seed":1}"#, vec![]));
    assert!(randn(r#"{"seed":null}"#, vec![]));
    assert!(!randn(r#"{"seed":1,"unexpected":1}"#, vec![]));
    assert!(!randn(r#"{"seed":"1"}"#, vec![]));
    assert!(!randn(r#"{"seed":1}"#, vec![GooseType::Int64]));
    assert!(!randn(r#"{}"#, vec![]));
    assert!(!randn(r#"[1]"#, vec![]));
    assert!(!randn(r#"[null]"#, vec![]));

    // spark.volatile_barrier@1.
    let barrier = |payload: &str, nullable: bool| {
        spark_udf_registry()
            .restore(&ext("volatile_barrier", payload.as_bytes().to_vec(), vec![GooseType::Float64], GooseType::Float64, nullable), "test")
            .is_ok()
    };
    assert!(barrier(r#"{"nullable":false}"#, false));
    assert!(barrier(r#"{"nullable":true}"#, true));
    assert!(!barrier(r#"{"nullable":false,"unexpected":1}"#, false));
    assert!(!barrier(r#"{}"#, false));
}

// ---------------------------------------------------------------------------
// 3. Embedded SQL
// ---------------------------------------------------------------------------

fn wire_error(db: &Arc<Database>, sql: &str, ansi: bool) -> tonic::Status {
    let err = match eval_embedded_result(db, sql, ansi) {
        Ok(_) => panic!("expected an error for `{sql}` (ansi={ansi}), got Ok"),
        Err(e) => e,
    };
    if err.details().is_empty() {
        std::error::Error::source(&err)
            .and_then(|s| s.downcast_ref::<crate::errors::SparkError>())
            .map(|se| se.clone().into_status())
            .unwrap_or(err)
    } else {
        err
    }
}

fn values(db: &Arc<Database>, sql: &str, ansi: bool) -> Vec<Vec<Option<String>>> {
    let (_, b) = eval_embedded_result(db, sql, ansi).unwrap_or_else(|e| panic!("`{sql}` (ansi={ansi}): {e}"));
    let n = b.first().map_or(0, |b| b.num_columns());
    (0..n).map(|c| col_str(&b, c)).collect()
}

fn one_row(db: &Arc<Database>, sql: &str, ansi: bool) -> Vec<String> {
    values(db, sql, ansi).into_iter().map(|c| c.into_iter().map(|v| v.unwrap_or_else(|| "NULL".into())).collect::<Vec<_>>().join(",")).collect()
}

/// `(exception kind, error class, SQLSTATE, parameters)` for each Spark error case
/// (`random.sql.out` plus seed / length edge cases), verified against Spark 4.3.0.
const AE: &str = "org.apache.spark.sql.AnalysisException";
const EAE: &str = "org.apache.spark.sql.catalyst.ExtendedAnalysisException";

fn spark_errors() -> Vec<(&'static str, &'static str, &'static str, &'static str, Value)> {
    const UIT: &str = "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE";
    const NFI: &str = "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT";
    const WNA: &str = "WRONG_NUM_ARGS.WITHOUT_SUGGESTION";
    const DOC: &str = "https://spark.apache.org/docs/latest";
    const SEED: &str = "(\"INT\" or \"BIGINT\")";
    const VOR: &str = "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE";
    const DUP: &str = "INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES";
    let neg_length = json!({"exprName": "`length`", "valueRange": "[0, 2147483647]", "currentValue": "-1", "sqlExpr": "\"randstr(-1)\""});
    let dup_args = json!({"args": "`a`, `a`", "caseSensitiveConfig": "\"spark.sql.caseSensitive\""});
    vec![
        ("SELECT rand(1.0)", EAE, UIT, "42K09", json!({"inputSql": "\"1.0\"", "inputType": "\"DECIMAL(2,1)\"", "paramIndex": "first", "requiredType": SEED, "sqlExpr": "\"rand(1.0)\""})),
        ("SELECT rand('1')", EAE, UIT, "42K09", json!({"inputSql": "\"1\"", "inputType": "\"STRING\"", "paramIndex": "first", "requiredType": SEED, "sqlExpr": "\"rand(1)\""})),
        ("SELECT uniform(0, 1, cast(NULL as float)) AS result", EAE, UIT, "42K09", json!({"inputSql": "\"CAST(NULL AS FLOAT)\"", "inputType": "\"FLOAT\"", "paramIndex": "third", "requiredType": SEED, "sqlExpr": "\"uniform(0, 1, CAST(NULL AS FLOAT))\""})),
        ("SELECT uniform(10, 20, col) AS result FROM VALUES (0), (1), (2) tab(col)", EAE, NFI, "42K09", json!({"inputExpr": "\"col\"", "inputName": "`seed`", "inputType": "integer or floating-point", "sqlExpr": "\"uniform(10, 20, col)\""})),
        ("SELECT uniform(col, 10, 0) AS result FROM VALUES (0), (1), (2) tab(col)", EAE, NFI, "42K09", json!({"inputExpr": "\"col\"", "inputName": "`min`", "inputType": "integer or floating-point", "sqlExpr": "\"uniform(col, 10, 0)\""})),
        ("SELECT uniform(10) AS result", AE, WNA, "42605", json!({"actualNum": "1", "docroot": DOC, "expectedNum": "[2, 3]", "functionName": "`uniform`"})),
        ("SELECT uniform(10, 20, 30, 40) AS result", AE, WNA, "42605", json!({"actualNum": "4", "docroot": DOC, "expectedNum": "[2, 3]", "functionName": "`uniform`"})),
        ("SELECT uniform(10.0F, 20.0F, 0.0F) AS result", EAE, UIT, "42K09", json!({"inputSql": "\"0.0\"", "inputType": "\"FLOAT\"", "paramIndex": "third", "requiredType": SEED, "sqlExpr": "\"uniform(10.0, 20.0, 0.0)\""})),
        ("SELECT uniform(10.0F, 20.0F, 0.0D) AS result", EAE, UIT, "42K09", json!({"inputSql": "\"0.0\"", "inputType": "\"DOUBLE\"", "paramIndex": "third", "requiredType": SEED, "sqlExpr": "\"uniform(10.0, 20.0, 0.0)\""})),
        ("SELECT uniform(cast(10 as decimal(10, 3)), cast(20 as decimal(10, 3)), cast(0 as decimal(10, 3)))", EAE, UIT, "42K09", json!({"inputSql": "\"CAST(0 AS DECIMAL(10,3))\"", "inputType": "\"DECIMAL(10,3)\"", "paramIndex": "third", "requiredType": SEED, "sqlExpr": "\"uniform(CAST(10 AS DECIMAL(10,3)), CAST(20 AS DECIMAL(10,3)), CAST(0 AS DECIMAL(10,3)))\""})),
        ("SELECT uniform('abc', 10, 0) AS result", EAE, UIT, "42K09", json!({"inputSql": "\"abc\"", "inputType": "\"STRING\"", "paramIndex": "first", "requiredType": "\"NUMERIC\"", "sqlExpr": "\"uniform(abc, 10, 0)\""})),
        ("SELECT uniform(0, 'def', 0) AS result", EAE, UIT, "42K09", json!({"inputSql": "\"def\"", "inputType": "\"STRING\"", "paramIndex": "second", "requiredType": "\"NUMERIC\"", "sqlExpr": "\"uniform(0, def, 0)\""})),
        ("SELECT uniform(0, 10, 'ghi') AS result", EAE, UIT, "42K09", json!({"inputSql": "\"ghi\"", "inputType": "\"STRING\"", "paramIndex": "third", "requiredType": SEED, "sqlExpr": "\"uniform(0, 10, ghi)\""})),
        ("SELECT randstr(col, 0) AS result FROM VALUES (0), (1), (2) tab(col)", EAE, NFI, "42K09", json!({"inputExpr": "\"col\"", "inputName": "`length`", "inputType": "integer", "sqlExpr": "\"randstr(col, 0)\""})),
        ("SELECT randstr(10, col) AS result FROM VALUES (0), (1), (2) tab(col)", EAE, NFI, "42K09", json!({"inputExpr": "\"col\"", "inputName": "`seed`", "inputType": "integer", "sqlExpr": "\"randstr(10, col)\""})),
        ("SELECT randstr(10, 0, 1) AS result", AE, WNA, "42605", json!({"actualNum": "3", "docroot": DOC, "expectedNum": "[1, 2]", "functionName": "`randstr`"})),
        ("SELECT randstr(-1, 0) AS result", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1, 0)\"", "valueRange": "[0, 2147483647]"})),
        ("SELECT randstr(10, \"a\") AS result FROM VALUES (0) tab(a)", EAE, UIT, "42K09", json!({"inputSql": "\"a\"", "inputType": "\"STRING\"", "paramIndex": "second", "requiredType": SEED, "sqlExpr": "\"randstr(10, a)\""})),
        ("SELECT randstr(10, 1.5) AS result FROM VALUES (0) tab(a)", EAE, UIT, "42K09", json!({"inputSql": "\"1.5\"", "inputType": "\"DECIMAL(2,1)\"", "paramIndex": "second", "requiredType": SEED, "sqlExpr": "\"randstr(10, 1.5)\""})),
        // Seed foldability and arity of `rand` / `randn` / `random`.
        ("SELECT rand(id) FROM range(1)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT rand(nvl(1, 2))", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"nvl(1, 2)\"", "exprWithSeed": "\"rand(nvl(1, 2))\""})),
        ("SELECT randn(try_add(1, 2))", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"try_add(1, 2)\"", "exprWithSeed": "\"randn(try_add(1, 2))\""})),
        ("SELECT uniform(0, 10, nvl(1, 2))", EAE, NFI, "42K09", json!({"inputName": "`seed`", "inputType": "integer or floating-point", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"uniform(0, 10, nvl(1, 2))\""})),
        ("SELECT rand(1, 2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT random(1, 2)", AE, WNA, "42605", json!({"functionName": "`random`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT randn(1Y)", EAE, UIT, "42K09", json!({"sqlExpr": "\"randn(1)\"", "paramIndex": "first", "inputSql": "\"1\"", "inputType": "\"TINYINT\"", "requiredType": SEED})),
        ("SELECT randstr(DATE '2020-01-01', 0)", EAE, UIT, "42K09", json!({"sqlExpr": "\"randstr(DATE '2020-01-01', 0)\"", "paramIndex": "first", "inputSql": "\"DATE '2020-01-01'\"", "inputType": "\"DATE\"", "requiredType": "\"INT\""})),
        // A NullType length keeps `RandStr`'s implicit cast, so it stays non-foldable.
        ("SELECT randstr(n, 0) FROM VALUES (NULL) t(n)", EAE, NFI, "42K09", json!({"inputExpr": "\"n\"", "inputName": "`length`", "inputType": "integer", "sqlExpr": "\"randstr(n, 0)\""})),
        ("SELECT randn(length(x)) FROM VALUES ('a') t(x)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"length(x)\"", "exprWithSeed": "\"randn(length(x))\""})),
        // A NULL endpoint keeps `uniform` nondeterministic through the aggregate checks.
        ("SELECT count(uniform(NULL, 1, 0))", EAE, "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION", "42845", json!({"sqlExpr": "\"count(uniform(NULL, 1, 0))\""})),
        ("SELECT count(1) FILTER (WHERE uniform(NULL, 1, 0) IS NULL)", AE, "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", "42903", json!({"filterExpr": "\"(uniform(NULL, 1, 0) IS NULL)\""})),
        // A call that is always NULL keeps its arguments through analysis.
        ("SELECT rand(round(id, NULL)) FROM range(1)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"round(id, NULL)\"", "exprWithSeed": "\"rand(round(id, NULL))\""})),
        ("SELECT rand(bround(id, NULL)) FROM range(1)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"bround(id, NULL)\"", "exprWithSeed": "\"rand(bround(id, NULL))\""})),
        ("SELECT rand(unix_timestamp(s, NULL)) FROM VALUES ('2020-01-01') t(s)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"unix_timestamp(s, NULL)\"", "exprWithSeed": "\"rand(unix_timestamp(s, NULL))\""})),
        ("SELECT count(round(uniform(NULL, 1, 0), NULL))", EAE, "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION", "42845", json!({"sqlExpr": "\"count(round(uniform(NULL, 1, 0), NULL))\""})),
        ("SELECT count(bround(uniform(NULL, 1, 0), NULL))", EAE, "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION", "42845", json!({"sqlExpr": "\"count(bround(uniform(NULL, 1, 0), NULL))\""})),
        // `FunctionResolution` checks FILTER (nondeterministic, then non-BOOLEAN) before
        // CheckAnalysis' seed and aggregate-argument checks, for window aggregates too. An
        // input type error leaves the aggregate unresolved and comes first.
        ("SELECT count(1) FILTER (WHERE uniform(NULL, 1, 0)) OVER ()", AE, "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", "42903", json!({"filterExpr": "\"uniform(NULL, 1, 0)\""})),
        ("SELECT count(1) FILTER (WHERE rand(id) > 0.5) OVER () FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", "42903", json!({"filterExpr": "\"(rand(id) > 0.5)\""})),
        ("SELECT count(1) FILTER (WHERE 1) OVER ()", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT count(uniform(NULL, 1, 0)) FILTER (WHERE 1)", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT count(rand(id)) FILTER (WHERE 1) FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT count(1) FILTER (WHERE rand(id) > 0.5) FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", "42903", json!({"filterExpr": "\"(rand(id) > 0.5)\""})),
        ("SELECT count(rand(1)) FILTER (WHERE rand(id) > 0) FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", "42903", json!({"filterExpr": "\"(rand(id) > 0)\""})),
        ("SELECT count(uniform(NULL, 1, 0)) FILTER (WHERE id > 0) FROM range(2)", EAE, "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION", "42845", json!({"sqlExpr": "\"count(uniform(NULL, 1, 0)) FILTER (WHERE (id > 0))\""})),
        ("SELECT count(rand(id)) FILTER (WHERE id > 0) FROM range(2)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT count(randstr(-1)) FILTER (WHERE 1) FROM range(2)", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        ("SELECT count(1) FILTER (WHERE randstr(id) = 'a') FROM range(2)", EAE, NFI, "42K09", json!({"inputExpr": "\"id\"", "inputName": "`length`", "inputType": "integer", "sqlExpr": "\"randstr(id)\""})),
        // A window aggregate's arguments bind before its FILTER, as a plain aggregate's do.
        ("SELECT count(randstr(-1)) FILTER (WHERE 1) OVER ()", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        ("SELECT count(rand(id)) FILTER (WHERE 1) OVER () FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        // `FunctionResolution` errors anywhere in the SELECT list precede a CheckAnalysis seed
        // error; other CheckAnalysis errors follow it.
        ("SELECT count(rand(id)) FILTER (WHERE rand(1, 2) > 0) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT rand(id), rand(1, 2) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT count(rand(id)), count(1) FILTER (WHERE 1) FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT rand(id), count(1) FILTER (WHERE 1) FROM range(2) GROUP BY id", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT count(rand(id)) OVER (), count(1) FILTER (WHERE 1) OVER () FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT count(rand(id)), randstr(-1) FROM range(2)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT count(uniform(NULL, 1, 0)), count(rand(id)) FROM range(2)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        // `ToTimestamp` evaluates its input before it reads a NULL pattern.
        ("SELECT to_timestamp(raise_error('x'), NULL)", "org.apache.spark.SparkRuntimeException", "USER_RAISED_EXCEPTION", "P0001", json!({"errorMessage": "x"})),
        // A NullType endpoint is NULL in a later argument's type error too.
        ("SELECT uniform(n, 1, 'x') FROM VALUES (NULL) t(n)", EAE, UIT, "42K09", json!({"sqlExpr": "\"uniform(NULL, 1, x)\"", "paramIndex": "third", "inputSql": "\"x\"", "inputType": "\"STRING\"", "requiredType": SEED})),
        // A builder's foldability check is a `FunctionResolution` error too, and an input
        // check error (CheckAnalysis) waits for the rest of the SELECT list to resolve.
        ("SELECT rand(id), ceil(1, id) FROM range(2)", AE, "NON_FOLDABLE_ARGUMENT", "42K08", json!({"funcName": "`ceil`", "paramName": "`scale`", "paramType": "\"INT\""})),
        ("SELECT rand(id), randstr(-1), rand(1, 2) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT uniform(id, 1, 0), rand(1, 2) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT randstr(-1), count(1) FILTER (WHERE rand() > 0) FROM range(2)", AE, "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC", "42903", json!({"filterExpr": "\"(rand() > 0)\""})),
        ("SELECT count(randstr(-1)) FILTER (WHERE rand()) FROM range(2)", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        // A held seed error inside an aggregate still lets a later item's resolution error win.
        ("SELECT count(rand(id)) FILTER (WHERE randstr(-1) = 'x'), rand(1, 2) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        // A window aggregate's FILTER is checked before its window spec resolves, and so are
        // its arguments, with or without a FILTER; a resolution error in the spec still comes
        // before an input check error in the arguments.
        ("SELECT count(1) FILTER (WHERE 1) OVER (PARTITION BY rand(1, 2))", AE, "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN", "42903", json!({"filterExpr": "\"1\""})),
        ("SELECT count(rand(1, 2)) OVER (PARTITION BY randstr(-1))", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT count(randstr(-1)) OVER (PARTITION BY rand(1, 2))", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        // The window function's check error precedes its spec's seed error, and its arity
        // (a resolution error) precedes the spec's check error.
        ("SELECT count(randstr(-1)) OVER (PARTITION BY rand(id)) FROM range(2)", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        ("SELECT count(randstr(-1)) OVER (ORDER BY rand(id)) FROM range(2)", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        ("SELECT lag(id, 1, 2, 3, 4) OVER (PARTITION BY randstr(-1) ORDER BY id) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`lag`", "expectedNum": "[0, 1, 2, 3, 4]", "actualNum": "5", "docroot": DOC})),
        // ... but an argument's own error keeps the call unresolved, so its arity is never checked.
        ("SELECT lag(randstr(-1), 1, 2, 3, 4) OVER (ORDER BY id) FROM range(2)", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        // A window aggregate resolves the functions in its FILTER even when its argument fails.
        ("SELECT count(randstr(-1)) FILTER (WHERE rand(1, 2) > 0) OVER ()", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        // `regexp_replace` checks its position in CheckAnalysis, after the earlier seed.
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', 0) FROM range(2)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT lag(id, 1, 2, 3, 4) OVER (PARTITION BY rand(id) ORDER BY id) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`lag`", "expectedNum": "[0, 1, 2, 3, 4]", "actualNum": "5", "docroot": DOC})),
        // A resolution error in an aggregate's FILTER precedes a check error in its argument.
        ("SELECT count(randstr(-1)) FILTER (WHERE rand(1, 2) > 0)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT count(randstr(-1)) FILTER (WHERE rand(seed => 1) > 0)", AE, "NAMED_PARAMETERS_NOT_SUPPORTED", "4274K", json!({"functionName": "`rand`"})),
        ("SELECT rand(id), rand(seed => 0) FROM range(2)", AE, "NAMED_PARAMETERS_NOT_SUPPORTED", "4274K", json!({"functionName": "`rand`"})),
        // `date_format` checks its input type before a NULL pattern folds the call.
        ("SELECT randstr(length(date_format(1, NULL)), 0)", EAE, UIT, "42K09", json!({"sqlExpr": "\"date_format(1, NULL)\"", "paramIndex": "first", "inputSql": "\"1\"", "inputType": "\"INT\"", "requiredType": "(\"TIMESTAMP\" or \"TIME\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")"})),
        // A NULL `regexp_replace` position keeps the call, and its column, through analysis.
        ("SELECT randstr(length(regexp_replace(CAST(id AS STRING), 'a', 'b', NULL)), 0) FROM range(2)", EAE, NFI, "42K09", json!({"inputName": "`length`", "inputType": "integer", "inputExpr": "\"length(regexp_replace(CAST(id AS STRING), a, b, NULL))\"", "sqlExpr": "\"randstr(length(regexp_replace(CAST(id AS STRING), a, b, NULL)), 0)\""})),
        // A window spec's error does not stop the FILTER resolving, and every `lag` / `lead`
        // argument resolves before the first one's check error is reported.
        ("SELECT count(randstr(-1)) FILTER (WHERE rand(1, 2) > 0) OVER (PARTITION BY randstr(-2))", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT lag(randstr(-1), rand(1, 2), 2, 3, 4) OVER (ORDER BY id) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT lead(randstr(-1), rand(1, 2), 2, 3, 4) OVER (ORDER BY id) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT date_format(array(INTERVAL '1' DAY), NULL)", EAE, UIT, "42K09", json!({"sqlExpr": "\"date_format(array(INTERVAL '1' DAY), NULL)\"", "paramIndex": "first", "inputSql": "\"array(INTERVAL '1' DAY)\"", "inputType": "\"ARRAY<INTERVAL DAY>\"", "requiredType": "(\"TIMESTAMP\" or \"TIME\" or \"(TIMESTAMP_LTZ(P) OR TIMESTAMP_NTZ(P) WITH P IN [7, 9])\")"})),
        // A call Spark keeps non-foldable until optimization (`nvl`, `nvl2`, `nullif`) is not a
        // foldable scale or position in either mode, even where legacy would fold it.
        ("SELECT regexp_replace('a', 'a', 'b', nvl(1 % 0, 1))", EAE, NFI, "42K09", json!({"inputName": "`position`", "inputType": "\"INT\"", "inputExpr": "\"nvl((1 % 0), 1)\"", "sqlExpr": "\"regexp_replace(a, a, b, nvl((1 % 0), 1))\""})),
        ("SELECT regexp_replace('a', 'a', 'b', nullif(1, 2))", EAE, NFI, "42K09", json!({"inputName": "`position`", "inputType": "\"INT\"", "inputExpr": "\"nullif(1, 2)\"", "sqlExpr": "\"regexp_replace(a, a, b, nullif(1, 2))\""})),
        ("SELECT round(2, nvl(1 % 0, 1))", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"nvl((1 % 0), 1)\"", "sqlExpr": "\"round(2, nvl((1 % 0), 1))\""})),
        ("SELECT bround(2, nvl(1, 2))", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"bround(2, nvl(1, 2))\""})),
        ("SELECT round(2, CAST(nvl2(1, 1, 2) AS INT) + 0)", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"(CAST(nvl2(1, 1, 2) AS INT) + 0)\"", "sqlExpr": "\"round(2, (CAST(nvl2(1, 1, 2) AS INT) + 0))\""})),
        ("SELECT round(2, id) FROM range(1)", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"id\"", "sqlExpr": "\"round(2, id)\""})),
        ("SELECT ceil(2, nvl(1, 2))", AE, "NON_FOLDABLE_ARGUMENT", "42K08", json!({"funcName": "`ceil`", "paramName": "`scale`", "paramType": "\"INT\""})),
        ("SELECT floor(2, nvl(1, 2))", AE, "NON_FOLDABLE_ARGUMENT", "42K08", json!({"funcName": "`floor`", "paramName": "`scale`", "paramType": "\"INT\""})),
        // ... which CheckAnalysis reports after an earlier seed error.
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', nvl(1, 2)) FROM range(1)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT rand(id), round(2, nvl(1, 2)) FROM range(1)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        // Every `lag` / `lead` argument and every window key resolves before an earlier one's
        // check error is reported, and the offset is read only once all have resolved.
        ("SELECT lag(randstr(-1), rand(1, 2)) OVER (ORDER BY 1)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT lead(randstr(-1), rand(1, 2)) OVER (ORDER BY 1)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT lead(id, 1, randstr(-1), rand(1, 2)) OVER (ORDER BY id) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT lag(id, 2147483648L, randstr(-1)) OVER (ORDER BY id) FROM range(2)", EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        ("SELECT count(1) OVER (PARTITION BY randstr(-1) ORDER BY rand(1, 2))", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT count(1) OVER (PARTITION BY randstr(-1), rand(1, 2) ORDER BY id) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT count(1) OVER (ORDER BY randstr(-1), rand(1, 2)) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        // CheckAnalysis checks a window function's arguments and keys in order, so an earlier
        // one's check error comes before a later one's seed error.
        ("SELECT lag(randstr(-1), rand(id)) OVER (ORDER BY 1) FROM range(2)", EAE, VOR, "42K09", neg_length.clone()),
        ("SELECT lead(randstr(-1), rand(id)) OVER (ORDER BY 1) FROM range(2)", EAE, VOR, "42K09", neg_length.clone()),
        ("SELECT count(1) OVER (PARTITION BY randstr(-1) ORDER BY rand(id)) FROM range(2)", EAE, VOR, "42K09", neg_length.clone()),
        ("SELECT lag(randstr(-1), 1, 1, rand(id), 5) OVER (ORDER BY 1) FROM range(2)", EAE, VOR, "42K09", neg_length.clone()),
        ("SELECT lag(rand(id), randstr(-1), 1, true, 5) OVER (ORDER BY 1) FROM range(2)", EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT lag(rand(id), 1, 1, true, 5) OVER (ORDER BY 1) FROM range(2)", AE, WNA, "42605", json!({"functionName": "`lag`", "expectedNum": "[0, 1, 2, 3, 4]", "actualNum": "5", "docroot": DOC})),
        // `RoundBase` and `RegExpReplace` check the input types before the foldability.
        ("SELECT round(2, nvl(true, false))", EAE, UIT, "42K09", json!({"sqlExpr": "\"round(2, nvl(true, false))\"", "paramIndex": "second", "inputSql": "\"nvl(true, false)\"", "inputType": "\"BOOLEAN\"", "requiredType": "\"INT\""})),
        ("SELECT bround(2, nvl(true, false))", EAE, UIT, "42K09", json!({"sqlExpr": "\"bround(2, nvl(true, false))\"", "paramIndex": "second", "inputSql": "\"nvl(true, false)\"", "inputType": "\"BOOLEAN\"", "requiredType": "\"INT\""})),
        ("SELECT round(array(1), nvl(1, 2))", EAE, UIT, "42K09", json!({"sqlExpr": "\"round(array(1), nvl(1, 2))\"", "paramIndex": "first", "inputSql": "\"array(1)\"", "inputType": "\"ARRAY<INT>\"", "requiredType": "\"NUMERIC\""})),
        ("SELECT bround(DATE'2020-01-01', nvl(true, false))", EAE, UIT, "42K09", json!({"sqlExpr": "\"bround(DATE '2020-01-01', nvl(true, false))\"", "paramIndex": "first", "inputSql": "\"DATE '2020-01-01'\"", "inputType": "\"DATE\"", "requiredType": "\"NUMERIC\""})),
        ("SELECT round(2, nvl(X'01', X'01'))", EAE, UIT, "42K09", json!({"sqlExpr": "\"round(2, nvl(X'01', X'01'))\"", "paramIndex": "second", "inputSql": "\"nvl(X'01', X'01')\"", "inputType": "\"BINARY\"", "requiredType": "\"INT\""})),
        ("SELECT regexp_replace('a', 'a', 'b', nvl(true, false))", EAE, UIT, "42K09", json!({"sqlExpr": "\"regexp_replace(a, a, b, nvl(true, false))\"", "paramIndex": "4th", "inputSql": "\"nvl(true, false)\"", "inputType": "\"BOOLEAN\"", "requiredType": "\"INT\""})),
        ("SELECT regexp_replace(array(1), 'a', 'b', nvl(1, 2))", EAE, UIT, "42K09", json!({"sqlExpr": "\"regexp_replace(array(1), a, b, nvl(1, 2))\"", "paramIndex": "first", "inputSql": "\"array(1)\"", "inputType": "\"ARRAY<INT>\"", "requiredType": "\"STRING\""})),
        ("SELECT regexp_replace('a', array('a'), 'b', nvl(1, 2))", EAE, UIT, "42K09", json!({"sqlExpr": "\"regexp_replace(a, array(a), b, nvl(1, 2))\"", "paramIndex": "second", "inputSql": "\"array(a)\"", "inputType": "\"ARRAY<STRING>\"", "requiredType": "\"STRING\""})),
        ("SELECT regexp_replace('a', 'a', named_struct('a', 1), nvl(1, 2))", EAE, UIT, "42K09", json!({"sqlExpr": "\"regexp_replace(a, a, named_struct(a, 1), nvl(1, 2))\"", "paramIndex": "third", "inputSql": "\"named_struct(a, 1)\"", "inputType": "\"STRUCT<a: INT NOT NULL>\"", "requiredType": "\"STRING\""})),
        ("SELECT regexp_replace(true, 'a', 'b', nvl(1, 2))", EAE, NFI, "42K09", json!({"inputName": "`position`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"regexp_replace(true, a, b, nvl(1, 2))\""})),
        // A lambda's resolution error comes before an earlier item's check, seed or
        // evaluation error.
        ("SELECT randstr(-1), transform(array(1), (a, a) -> a)", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT randstr(-1), aggregate(array(1), 0, (a, a) -> a)", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT rand(id), transform(array(1), (a, a) -> a) FROM range(1)", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT randstr('bad', 0), transform(array(1), (a, a) -> a)", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT randstr(-1), transform(array(1), (a, b, c) -> a)", AE, "INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH", "42K0D", json!({"expectedNumArgs": "3", "actualNumArgs": "1"})),
        ("SELECT randstr(-1), abs(x -> x)", AE, "INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION", "42K0D", json!({"class": "org.apache.spark.sql.catalyst.expressions.Abs"})),
        // A held lambda error loses to a later item's `FunctionResolution` error.
        ("SELECT randstr(-1), transform(array(1), (a, a) -> a), rand(1, 2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT transform(array(1), (a, a) -> a), rand(1, 2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        // After a window spec's error, the function's arguments are still checked in order.
        ("SELECT lag(randstr(-1), rand(id)) OVER (ORDER BY randstr(-2)) FROM range(2)", EAE, VOR, "42K09", neg_length.clone()),
        // Any numeric scale or position is implicitly cast to INT before the foldability check.
        ("SELECT round(2, nvl(1L, 2L))", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"round(2, nvl(1, 2))\""})),
        ("SELECT bround(2, nvl(1L, 2L))", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"bround(2, nvl(1, 2))\""})),
        ("SELECT regexp_replace('a', 'a', 'b', nvl(1L, 2L))", EAE, NFI, "42K09", json!({"inputName": "`position`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"regexp_replace(a, a, b, nvl(1, 2))\""})),
        ("SELECT round(2, nvl(1D, 2D))", EAE, NFI, "42K09", json!({"inputName": "`scale`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1.0, 2.0)\"", "sqlExpr": "\"round(2, nvl(1.0, 2.0))\""})),
        ("SELECT regexp_replace('a', 'a', 'b', nvl(1.0, 2.0))", EAE, NFI, "42K09", json!({"inputName": "`position`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1.0, 2.0)\"", "sqlExpr": "\"regexp_replace(a, a, b, nvl(1.0, 2.0))\""})),
        // An unresolved column is a CheckAnalysis error: held in item order, so a later item's
        // `FunctionResolution` error and an earlier item's check or lambda error still win.
        ("SELECT transform(array(1), (a, a) -> a), missing, rand(1, 2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT missing, rand(1, 2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT missing, rand(1, 2) FROM range(1) GROUP BY id", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT randstr(-1), missing", EAE, VOR, "42K09", neg_length.clone()),
        ("SELECT randstr(-1), missing FROM range(1) GROUP BY id", EAE, VOR, "42K09", neg_length.clone()),
        ("SELECT transform(array(1), (a, a) -> a), missing", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT missing, transform(array(1), (a, a) -> a)", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT missing, randstr(-1)", EAE, "UNRESOLVED_COLUMN.WITHOUT_SUGGESTION", "42703", json!({"objectName": "`missing`"})),
        // A missing struct field wins over every CheckAnalysis error, but not `FunctionResolution`.
        ("SELECT missing, named_struct('a', 1).b, rand(1, 2)", AE, WNA, "42605", json!({"functionName": "`rand`", "expectedNum": "[0, 1]", "actualNum": "2", "docroot": DOC})),
        ("SELECT missing, named_struct('a', 1).b", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`b`", "fields": "`a`"})),
        ("SELECT randstr(-1), named_struct('a', 1).b", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`b`", "fields": "`a`"})),
        ("SELECT named_struct('a', 1).b, missing", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`b`", "fields": "`a`"})),
        // A lambda parameter's missing field is a lambda resolution error: it wins over a
        // resolution-time evaluation error and a plain missing field, in either order.
        ("SELECT transform(array(named_struct('f', 1)), x -> x.g), randstr('abc', 0)", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`g`", "fields": "`f`"})),
        ("SELECT randstr('abc', 0), transform(array(named_struct('f', 1)), x -> x.g)", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`g`", "fields": "`f`"})),
        ("SELECT named_struct('a', 1).b, transform(array(named_struct('f', 1)), x -> x.g)", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`g`", "fields": "`f`"})),
        ("SELECT transform(array(named_struct('f', 1)), x -> x.g), named_struct('a', 1).b", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`g`", "fields": "`f`"})),
        ("SELECT transform(array(named_struct('f', 1)), x -> x.g), transform(array(1), (a, a) -> a)", AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`g`", "fields": "`f`"})),
        ("SELECT transform(array(1), (a, a) -> a), transform(array(named_struct('f', 1)), x -> x.g)", AE, DUP, "42K0D", dup_args.clone()),
        ("SELECT missing AS m, m + 1", EAE, "UNRESOLVED_COLUMN.WITHOUT_SUGGESTION", "42703", json!({"objectName": "`missing`"})),
        ("SELECT transform(1, x -> x), nosuch, upper(y -> y)", AE, "INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION", "42K0D", json!({"class": "org.apache.spark.sql.catalyst.expressions.Upper"})),
    ]
}

/// Errors whose identity depends on `spark.sql.ansi.enabled`: `(sql, ansi, kind, class, state, params)`.
fn spark_mode_errors() -> Vec<(&'static str, bool, &'static str, &'static str, &'static str, Value)> {
    const ARITH: &str = "org.apache.spark.SparkArithmeticException";
    let ansi = "\"spark.sql.ansi.enabled\"";
    vec![
        ("SELECT randstr('abc', 0)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'abc'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr('abc', 0), named_struct('a', 1).b", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'abc'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr('abc', 0), named_struct('a', 1).b", false, AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`b`", "fields": "`a`"})),
        ("SELECT named_struct('a', 1).b, randstr('abc', 0)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'abc'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT named_struct('a', 1).b, randstr('abc', 0)", false, AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`b`", "fields": "`a`"})),
        // Only a lambda parameter's dotted field resolves with the lambda: `x['g']` does not.
        ("SELECT transform(array(named_struct('f', 1)), x -> x['g']), randstr('abc', 0)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'abc'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr('abc', 0), transform(array(named_struct('f', 1)), x -> x['g'])", false, AE, "FIELD_NOT_FOUND", "42704", json!({"fieldName": "`g`", "fields": "`f`"})),
        ("SELECT randstr(2147483648L, 0)", true, "org.apache.spark.SparkArithmeticException", "CAST_OVERFLOW", "22003", json!({"value": "2147483648L", "sourceType": "\"BIGINT\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr(2147483648L, 0)", false, EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"exprName": "`length`", "valueRange": "[0, 2147483647]", "currentValue": "-2147483648", "sqlExpr": "\"randstr(2147483648, 0)\""})),
        ("SELECT randstr(-1e10D, 0)", false, EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"exprName": "`length`", "valueRange": "[0, 2147483647]", "currentValue": "-2147483648", "sqlExpr": "\"randstr(-1.0E10, 0)\""})),
        ("SELECT randstr(3e9F, 0)", true, "org.apache.spark.SparkArithmeticException", "CAST_OVERFLOW", "22003", json!({"value": "3.0E9", "sourceType": "\"FLOAT\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr(-2147483648.5D, 0)", true, EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"exprName": "`length`", "valueRange": "[0, 2147483647]", "currentValue": "-2147483648", "sqlExpr": "\"randstr(-2.1474836485E9, 0)\""})),
        ("SELECT randstr(12345678901.5, 0)", true, "org.apache.spark.SparkArithmeticException", "CAST_OVERFLOW", "22003", json!({"value": "12345678901.5BD", "sourceType": "\"DECIMAL(12,1)\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr(1e10D, 0)", true, "org.apache.spark.SparkArithmeticException", "CAST_OVERFLOW", "22003", json!({"value": "1.0E10D", "sourceType": "\"DOUBLE\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        // The INT conversion fails before Connect's length budget applies.
        ("SELECT randstr('2147483648', 0)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'2147483648'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr('5.7', 0)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'5.7'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr(4294967297BD, 0)", true, "org.apache.spark.SparkArithmeticException", "CAST_OVERFLOW", "22003", json!({"value": "4294967297BD", "sourceType": "\"DECIMAL(10,0)\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        // A DECIMAL literal is `BigDecimal`-backed: ANSI truncates it through `toDouble`.
        ("SELECT randstr(-0.99999999999999999, 0)", true, EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"exprName": "`length`", "valueRange": "[0, 2147483647]", "currentValue": "-1", "sqlExpr": "\"randstr(-0.99999999999999999, 0)\""})),
        // Legacy `CAST(DATE AS INT)` is always NULL but keeps its column through analysis.
        ("SELECT rand(CAST(d AS INT)) FROM VALUES (DATE '2020-01-01') t(d)", false, EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"CAST(d AS INT)\"", "exprWithSeed": "\"rand(CAST(d AS INT))\""})),
        // ... and still evaluates that child.
        ("SELECT CAST(CAST(raise_error('x') AS DATE) AS INT)", false, "org.apache.spark.SparkRuntimeException", "USER_RAISED_EXCEPTION", "P0001", json!({"errorMessage": "x"})),
        // A NULL pattern gives NULL only after a STRING input is evaluated.
        ("SELECT unix_timestamp(CAST(1 DIV id AS STRING), NULL) FROM range(1)", true, ARITH, "DIVIDE_BY_ZERO", "22012", json!({"config": ansi})),
        ("SELECT to_date(CAST(1 DIV id AS STRING), NULL) FROM range(1)", true, ARITH, "DIVIDE_BY_ZERO", "22012", json!({"config": ansi})),
        ("SELECT to_timestamp(CAST(1 DIV id AS STRING), NULL) FROM range(1)", true, ARITH, "DIVIDE_BY_ZERO", "22012", json!({"config": ansi})),
        // A constant argument Spark evaluates while resolving its call fails before any
        // CheckAnalysis error, a held seed error included.
        ("SELECT rand(id), randstr('bad', 0) FROM range(2)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'bad'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT rand(id), randstr(2147483648L, 0) FROM range(2)", true, ARITH, "CAST_OVERFLOW", "22003", json!({"value": "2147483648L", "sourceType": "\"BIGINT\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr(-1), rand(id), randstr('bad', 0) FROM range(2)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'bad'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT count(randstr('bad')) OVER (PARTITION BY rand(id)) FROM range(2)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'bad'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT rand(id), randstr('bad', 0) FROM range(2)", false, EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        // The other constant arguments Spark evaluates while resolving their call: a `lag`
        // offset and a `regexp_replace` position. Legacy casts and negation do not fail.
        ("SELECT rand(id), lag(id, -2147483648) OVER (ORDER BY id) FROM range(2)", true, ARITH, "ARITHMETIC_OVERFLOW", "22003", json!({"message": "overflow", "alternative": "", "config": ansi})),
        ("SELECT rand(id), lag(id, -2147483648) OVER (ORDER BY id) FROM range(2)", false, EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT rand(id), lag(id, 2147483648L) OVER (ORDER BY id) FROM range(2)", true, ARITH, "CAST_OVERFLOW", "22003", json!({"value": "2147483648L", "sourceType": "\"BIGINT\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', 2147483648L) FROM range(2)", true, ARITH, "CAST_OVERFLOW", "22003", json!({"value": "2147483648L", "sourceType": "\"BIGINT\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', 2147483648L) FROM range(2)", false, EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', 'x') FROM range(2)", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'x'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        // Legacy `1 DIV 0` is a NULL position.
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', 1 DIV 0) FROM range(2)", false, EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        ("SELECT rand(id), regexp_replace('a', 'a', 'b', 'x') FROM range(2)", false, EAE, "SEED_EXPRESSION_IS_UNFOLDABLE", "42K08", json!({"seedExpr": "\"id\"", "exprWithSeed": "\"rand(id)\""})),
        // An aggregate FILTER's resolution-time evaluation error precedes its argument's check.
        ("SELECT count(randstr(-1)) FILTER (WHERE randstr('bad', 0) = 'x')", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'bad'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        // ConstantFolding evaluates the whole struct before SimplifyExtractValueOps picks `b`.
        ("SELECT named_struct('a', unix_timestamp('bad', 'yyyy'), 'b', 1).b", true, "org.apache.spark.SparkDateTimeException", "CANNOT_PARSE_TIMESTAMP", "22007", json!({"message": "Text 'bad' could not be parsed at index 0", "func": "`try_to_timestamp`"})),
        ("SELECT count(randstr(-1)) FILTER (WHERE randstr('bad', 0) = 'x')", false, EAE, "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE", "42K09", json!({"currentValue": "-1", "exprName": "`length`", "sqlExpr": "\"randstr(-1)\"", "valueRange": "[0, 2147483647]"})),
        // A resolution-time evaluation error precedes an unresolved column in either order.
        ("SELECT missing, randstr('bad')", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'bad'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT randstr('bad'), missing", true, "org.apache.spark.SparkNumberFormatException", "CAST_INVALID_INPUT", "22018", json!({"expression": "'bad'", "sourceType": "\"STRING\"", "targetType": "\"INT\"", "ansiConfig": ansi})),
        ("SELECT missing, randstr('bad')", false, EAE, "UNRESOLVED_COLUMN.WITHOUT_SUGGESTION", "42703", json!({"objectName": "`missing`"})),
        ("SELECT randstr('bad'), missing", false, EAE, "UNRESOLVED_COLUMN.WITHOUT_SUGGESTION", "42703", json!({"objectName": "`missing`"})),
        // ANSI coercion casts a bare INTERVAL to STRING; legacy coercion does not.
        ("SELECT regexp_replace(make_interval(1), 'a', 'b', nvl(1, 2))", true, EAE, "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT", "42K09", json!({"inputName": "`position`", "inputType": "\"INT\"", "inputExpr": "\"nvl(1, 2)\"", "sqlExpr": "\"regexp_replace(make_interval(1, 0, 0, 0, 0, 0, 0.000000), a, b, nvl(1, 2))\""})),
        ("SELECT regexp_replace(make_interval(1), 'a', 'b', nvl(1, 2))", false, EAE, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09", json!({"sqlExpr": "\"regexp_replace(make_interval(1, 0, 0, 0, 0, 0, 0.000000), a, b, nvl(1, 2))\"", "paramIndex": "first", "inputSql": "\"make_interval(1, 0, 0, 0, 0, 0, 0.000000)\"", "inputType": "\"INTERVAL\"", "requiredType": "\"STRING\""})),
    ]
}

/// `(sql, ansi, session zone, Spark's error, Connect's refusal)`: Spark fails, and Connect,
/// which cannot reproduce where, refuses instead of dropping the failing part.
const SPARK_REFUSED: &[(&str, bool, &str, &str, &str)] = &[
    // A NULL-scale `round` beside anything else that can fail, whatever wraps it: Spark keeps
    // the call, so the rest of the expression is still evaluated.
    ("SELECT y + round(id, NULL) FROM (SELECT id, 1 DIV id AS y FROM range(2))", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT id % 2 AS k, max(1 DIV id) + round(id % 2, NULL) FROM range(2) GROUP BY id % 2", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT (1 DIV id) + coalesce(round(id, NULL), NULL) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT (1 DIV id) + IF(id > 5, round(id, NULL), NULL) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT (1 DIV id) + CASE WHEN id > 5 THEN bround(id, NULL) END FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT (1 DIV 0) + round(1, NULL)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    // ... or over a constant part, which ConstantFolding evaluates when the call does not fold.
    ("SELECT round(id + (1 DIV 0), NULL) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT bround(id + (1 DIV 0), NULL) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    // `arrays_zip` never folds, so neither does a call over it.
    ("SELECT round(size(arrays_zip(array(1 DIV 0))), NULL)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    ("SELECT bround(size(arrays_zip(array(1 DIV 0))), NULL)", true, "UTC", "DIVIDE_BY_ZERO", "U-round-scale"),
    // A constant condition is folded even when a branch Spark defers keeps the conditional.
    ("SELECT IF(1 DIV 0 = 0, nvl(1, 2), 1)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT CASE WHEN 1 DIV 0 = 0 THEN nvl(1, 2) ELSE 1 END", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT round(id + IF(1 DIV 0 = 0, nvl(1, 2), 1), NULL) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // A NULL only ConstantFolding derives: a call that is not null-intolerant (`ToUnixTimestamp`,
    // `GetTimestamp`), or a pattern / position that folds to NULL. Spark evaluates the rest.
    ("SELECT (1 DIV 0) + unix_timestamp('x', NULL)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + to_unix_timestamp(NULL, 'yyyy')", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + year(to_date('x', NULL))", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + year(to_timestamp(NULL, 'yyyy'))", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT date_format(CAST(1 DIV 0 AS TIMESTAMP), IF(true, CAST(NULL AS STRING), 'yyyy'))", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + length(date_format(CAST(id AS TIMESTAMP), IF(true, CAST(NULL AS STRING), 'yyyy'))) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + length(regexp_replace('a', 'a', 'b', IF(true, CAST(NULL AS INT), 1)))", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // A NULL `regexp_replace` position keeps the call for the constant argument check.
    ("SELECT randstr(length(regexp_replace(CAST(1 DIV 0 AS STRING), 'a', 'b', NULL)), 0)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT rand(id), regexp_replace('a', 'a', 'b', 1 DIV 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // A constant argument Spark evaluates (`randstr`'s length) whose failing part `simplify`
    // would drop: NullPropagation folds `(1 DIV 0) + NULL`, but only after analysis.
    ("SELECT randstr(round(1, (1 DIV 0) + NULL), 0)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT randstr(round(1, map(1, CAST(NULL AS INT), 2, 1 % 0)[1]), 0)", true, "UTC", "REMAINDER_BY_ZERO", "U-constant-fold"),
    // ConstantFolding evaluates every constant call, not only the ones Connect can fold,
    // before SimplifyConditionals, SimplifyExtractValueOps or a NULL from folding drop a part.
    ("SELECT map(1, CAST(NULL AS INT), 2, 1 % 0)[1]", true, "UTC", "REMAINDER_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(unix_timestamp('bad', 'yyyy') = 0, 1, 1)", true, "UTC", "CANNOT_PARSE_TIMESTAMP", "U-constant-fold"),
    ("SELECT (1 DIV 0) + IF(true, NULL, NULL)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // `And.eval` / `Or.eval` read the left side first once ReplaceExpressions has made the
    // call foldable, and ConstantFolding evaluates the constant parts of one that is not,
    // unless a conditional that does not fold swallows the failure.
    ("SELECT IF((1 DIV 0 = 0) AND nvl(false, true), nvl(1, 2), 1)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT round(id + IF((1 DIV 0 = 0) AND nvl(false, true), nvl(1, 2), 1), NULL) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF((1 DIV 0 = 0) OR nvl(true, false), nvl(1, 2), 1)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF((1 DIV 0 = 0) AND ifnull(false, true), ifnull(1, 2), 1)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0 = 0) AND nvl(false, true)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT id FROM range(2) WHERE (1 DIV 0 = 0) AND nvl(false, true)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT id FROM range(2) WHERE id = 0 AND (1 DIV 0 = 0) AND nvl(false, true)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT false AND (id = 1 DIV 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (id = 1 DIV 0) AND false FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT coalesce(NULL, (1 DIV 0 = 0) AND nvl(false, true))", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // NullPropagation makes a conditional that reads a column fold whole, so ConstantFolding
    // evaluates the part Connect would swallow as a branch.
    ("SELECT IF((1 DIV 0 = 0) AND nvl(false, true), uniform(NULL, 1, 0), 1D)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF((1 DIV 0 = 0) AND nvl(false, true), id IS NULL, true) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(isnull(id) OR ((1 DIV 0 = 0) AND false), 1, 2) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(isnotnull(id), IF(1 DIV 0 = 0, 1, 1), 2) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(isnotnull(id), 1 DIV 0, 2) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // ConstantFolding runs before the inner IF is simplified, so the AND / OR does not fold.
    ("SELECT false AND (IF(id = 0, 1L, 1L) = 1 DIV 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT true OR (IF(id = 0, 1L, 1L) = 1 DIV 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(id = 0, false, false) AND (1 DIV 0 = 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(id = 0, true, true) OR (1 DIV 0 = 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // A conditional that reads a column but folds whole once simplified: Coalesce truncation,
    // or NullPropagation making the fallible part itself constant.
    ("SELECT coalesce(IF(1 DIV 0 = 0, 1L, 1L), id) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // NullPropagation unwraps a `coalesce` left with one argument, which is then no branch.
    ("SELECT coalesce(NULL, IF(1 DIV 0 = 0, 1L, 1L) = id) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT nvl(NULL, IF(1 DIV 0 = 0, 1L, 1L) = id) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // ... and when that argument folds whole, the ones before it folded with it first.
    ("SELECT coalesce(IF(1 DIV 0 = 0, CAST(NULL AS BIGINT), CAST(NULL AS BIGINT)), 1L, IF(id = 0, CAST(NULL AS BIGINT), CAST(NULL AS BIGINT))) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT coalesce(IF(id = 0, NULL, NULL), 1 DIV 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT coalesce(NULL, (id = 5) OR (false AND (id = 1 DIV 0))) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT nvl(NULL, (id = 5) OR (false AND (id = 1 DIV 0))) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // ConstantFolding evaluates the elements SimplifyExtractValueOps would drop.
    ("SELECT IF(id = 0, false, false) AND (array(1 DIV 0, id)[1] = 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(id = 0, true, true) OR (array(1 DIV 0, id)[1] = 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(id = 0, false, false) AND (named_struct('a', 1 DIV 0, 'b', id).b = 0) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT array(1 DIV 0, id)[1] FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT get(array(1 DIV 0, id), 5) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT named_struct('a', 1 DIV 0, 'b', id).b FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT nvl(IF(1 DIV 0 = 0, 1L, 1L), id) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(isnotnull(id), IF(1 DIV IF(isnull(id), 1, 0) = 0, 1, 1), 2) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT IF(isnotnull(id), (1 DIV IF(isnull(id), 1, 0) = 0) AND false, true) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // Connect has no BOOLEAN -> INT cast, so these are refused before simplification.
    ("SELECT IF(isnotnull(id), IF(1 DIV CAST(isnull(id) AS INT) = 0, 1, 1), 2) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-cast-pair"),
    ("SELECT IF(isnotnull(id), (1 DIV CAST(isnull(id) AS INT) = 0) AND false, true) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-cast-pair"),
    // An arity Connect cannot report as `WRONG_NUM_ARGS` still wins over every other item's error.
    ("SELECT abs(1, 2), missing, randstr(-1)", true, "UTC", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "U-argument-count"),
    ("SELECT abs(1, 2), missing, randstr(-1)", false, "UTC", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "U-argument-count"),
    ("SELECT randstr(-1), missing, abs(1, 2)", true, "UTC", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "U-argument-count"),
    ("SELECT randstr(-1), missing, abs(1, 2)", false, "UTC", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "U-argument-count"),
    ("SELECT transform(array(1), (a, a) -> a), abs(1, 2), missing", true, "UTC", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "U-argument-count"),
    ("SELECT transform(array(1), (a, a) -> a), abs(1, 2), missing", false, "UTC", "WRONG_NUM_ARGS.WITHOUT_SUGGESTION", "U-argument-count"),
    // `RoundBase` is not null-intolerant, so `ceil` / `floor` of a NULL with a scale is a
    // ConstantFolding NULL.
    ("SELECT (1 DIV 0) + CAST(ceil(NULL, 1) AS BIGINT)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + CAST(floor(NULL, 1) AS BIGINT)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    ("SELECT (1 DIV 0) + CAST(ceil(NULL, -1) AS BIGINT) FROM range(2)", true, "UTC", "DIVIDE_BY_ZERO", "U-constant-fold"),
    // The STRING -> TIMESTAMP cast under a NULL `date_format` pattern overflows in the session
    // zone: this wall clock fits in UTC but not in Los Angeles, and the next one the reverse.
    ("SELECT randstr(length(date_format('+294247-01-10 03:00:00', NULL)), 0)", true, "America/Los_Angeles", "CAST_INVALID_INPUT", "U-constant-fold"),
    ("SELECT randstr(length(date_format('-290308-12-21 19:59:05', NULL)), 0)", true, "UTC", "CAST_INVALID_INPUT", "U-constant-fold"),
];

/// `(sql, Spark's ANSI rows as JSON)`: Connect over-refuses these under ANSI
/// (`docs/divergences.md`).
const SPARK_OVER_REFUSED: &[(&str, &str)] = &[
    ("SELECT IF(isnull(id), 1 DIV 0, 2) FROM range(2)", "[[2], [2]]"),
    ("SELECT isnull(id) AND (1 DIV 0 = 0) FROM range(2)", "[[false], [false]]"),
    ("SELECT IF(1 DIV IF(id = 1, 0, 0) = 0, 1, 1) FROM range(2)", "[[1], [1]]"),
];

/// Placement runs while compiling: the rejection of `sql` in session zone `tz`.
fn assert_rejection_in(sql: &str, ansi: bool, tz: &str, id: &str) {
    let plan = crate::from_sql::parse_query(sql).unwrap_or_else(|e| panic!("parse {sql}: {e}"));
    let settings = [("spark.sql.ansi.enabled", ansi.to_string()), ("spark.sql.session.timeZone", tz.to_string())]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    let conf = crate::logical::Snapshot { settings, now: 1_700_000_000_000_000 };
    let err = crate::analyze::analyze(plan, &conf, &Default::default())
        .and_then(|read| crate::lower_plan::compile_embedded(read, &std::sync::atomic::AtomicBool::new(false)))
        .err()
        .unwrap_or_else(|| panic!("expected [{id}] for `{sql}` (ansi={ansi}, {tz}), got Ok"));
    assert!(err.message().contains(&format!("[{id}]")), "expected [{id}] for `{sql}` ({tz}), got: {}", err.message());
}

fn assert_error(db: &Arc<Database>, sql: &str, ansi: bool, kind: &str, class: &str, state: &str, params: &Value) {
    let (reason, got_class, got_state, got_params) = crate::errors::decode_error_full(wire_error(db, sql, ansi));
    let want: BTreeMap<String, String> = serde_json::from_value(params.clone()).unwrap();
    assert_eq!(
        (reason.as_str(), got_class.as_str(), got_state.as_str(), &got_params),
        (kind, class, state, &want),
        "`{sql}` (ansi={ansi})"
    );
}

/// Placement runs while compiling, before the test harness would wrap its status.
fn assert_rejection(sql: &str, ansi: bool, id: &str) {
    let err = analyze_sql(sql, ansi)
        .and_then(|read| crate::lower_plan::compile_embedded(read, &std::sync::atomic::AtomicBool::new(false)))
        .err()
        .unwrap_or_else(|| panic!("expected [{id}] for `{sql}` (ansi={ansi}), got Ok"));
    assert_eq!(err.code(), tonic::Code::Unimplemented, "`{sql}`: {}", err.message());
    assert!(err.message().contains(&format!("[{id}]")), "expected [{id}] for `{sql}`, got: {}", err.message());
}

/// Seeded single-row values, identical in both modes (Spark 4.3.0 partition 0).
const SPARK_VALUES: &[(&str, &[&str])] = &[
    (
        "SELECT rand(0), rand(1 + 2), rand(CAST(1 AS BIGINT)), rand(NULL), random(1)",
        &["0.7604953758285915", "0.25738143505962285", "0.6363787615254752", "0.7604953758285915", "0.6363787615254752"],
    ),
    ("SELECT rand(5), uniform(0, 100, 5), randstr(4, 5), randn(5)", &["0.02390696427502892", "2", "R0Tm", "1.5298496477243015"]),
    // Truncation and SimplifyExtractValueOps drop parts ConstantFolding never evaluates.
    (
        "SELECT coalesce(1L, id, 1 DIV 0), array(id, 1 DIV id)[0], named_struct('a', id, 'b', 1 DIV id).a FROM range(2)",
        &["1,1", "0,1", "0,1"],
    ),
    // Only the arguments truncation leaves are checked for a swallowed failure.
    ("SELECT coalesce(1L, IF(id = 0, 2L, 2L), 1 DIV 0) FROM range(2)", &["1,1"]),
    (
        "SELECT uniform(1.5F, 2.5D, 0), uniform(0, 2147483647, 0), uniform(-9223372036854775808L, 9223372036854775807L, 0), uniform(1, 2, 2147483648L)",
        &["2.2604953758285915", "1633151383", "4805291530294812672", "1"],
    ),
    (
        "SELECT uniform(0.5BD, 0.6BD, 0), uniform(CAST(99.5 AS DECIMAL(3,1)), CAST(99.9 AS DECIMAL(3,1)), 7), uniform(1, 2.5BD, 3), uniform(CAST(1 AS TINYINT), 5, 3)",
        &["0.6", "99.6", "1.4", "2"],
    ),
    (
        "SELECT uniform(1, 99999999999999999999999999999999999999, 3)",
        &["25738143505962284000000000000000000000"],
    ),
    (
        "SELECT randstr(10, 0), randstr(1.5, 0), randstr(1.9D, 0), randstr(-0.9D, 0), randstr('5', 0), randstr(' 5 ', 0), randstr(NULL, 0), randstr(0, 0)",
        &["ceV0PXaR2I", "c", "c", "", "ceV0P", "ceV0P", "", ""],
    ),
    // A draw on a one-row VALUES is partition 0 too; repeated seeds restart the stream.
    ("SELECT uniform(0, 1000, 5), uniform(0, 1000, 5), randstr(3, 5), randstr(3, 5) FROM VALUES (1) t(x)", &["23", "23", "R0T", "R0T"]),
    // Seeds Spark folds through any foldable expression.
    (
        "SELECT randn(length('abc')), randn(year(DATE '2020-01-01')), randn(bit_length('abc')), randn(octet_length('abc'))",
        &["-1.1854930781734352", "-0.2439556732172126", "-2.4656575828961267", "-1.1854930781734352"],
    ),
    // A NullType seed is a typed NULL literal (seed 0) before the foldability check.
    ("SELECT rand(n), randn(n), randstr(3, n), uniform(0, 10, n) FROM VALUES (NULL) t(n)", &["0.7604953758285915", "1.6034991609278433", "ceV", "7"]),
    // Java 17 `Double.toString`: `1e23` is `9.999999999999999E22`, and `2^69` (a power of
    // two, whose lower neighbor is half as far) is `5.9029581035870565E20`.
    ("SELECT uniform(1e23BD, 1e23BD, 0)", &["99999999999999990000000"]),
    ("SELECT uniform(590295810358705651712BD, 590295810358705651712BD, 0)", &["590295810358705650000"]),
    // The same digits round a DOUBLE: 70368744177664.125 prints as 7.036874417766412E13.
    (
        "SELECT ceil(70368744177664.125D, 2), floor(70368744177664.125D, 2), bround(70368744177664.125D, 2), round(70368744177664.125D, 2)",
        &["70368744177664.12", "70368744177664.12", "70368744177664.12", "70368744177664.12"],
    ),
    // A NULL scale gives NULL without evaluating its argument expression (a column Spark
    // still computes fails closed, see `U-round-scale`).
    ("SELECT round(id, NULL), bround(id, NULL), round(uniform(NULL, 1, 0), NULL), round(1 / id, NULL) FROM range(1)", &["NULL", "NULL", "NULL", "NULL"]),
    // ... also as a GROUP BY key, or a DISTINCT tuple member.
    ("SELECT count(*) FROM range(2) GROUP BY round(id, NULL)", &["2"]),
    ("SELECT count(*) FROM range(2) GROUP BY round(1 DIV id, NULL)", &["2"]),
    ("SELECT round(id, NULL), count(*) FROM range(3) GROUP BY round(id, NULL)", &["NULL", "3"]),
    ("SELECT count(DISTINCT id, round(id, NULL)) FROM range(3)", &["0"]),
    // An aggregate result only a pruned column reads is not computed; a NULL-propagating call
    // over one (`date_format` with a NULL pattern) folds it away.
    ("SELECT c FROM (SELECT round(sum(1 DIV id), NULL) AS r, count(*) AS c FROM range(2))", &["2"]),
    ("SELECT date_format(max(CAST(1 DIV id AS TIMESTAMP)), NULL) FROM range(2)", &["NULL"]),
    // A NULL pattern is ignored for a TIMESTAMP input.
    (
        "SELECT to_timestamp(TIMESTAMP '2020-01-01 00:00:00', NULL) = TIMESTAMP '2020-01-01 00:00:00', to_date(NULL, NULL), to_timestamp(NULL, NULL), unix_timestamp(NULL, NULL)",
        &["true", "NULL", "NULL", "NULL"],
    ),
    ("SELECT to_date(s, NULL), to_timestamp(s, NULL), unix_timestamp(s, NULL) FROM VALUES ('2020-01-01') t(s)", &["NULL", "NULL", "NULL"]),
    // `ToTimestamp` divides a TIMESTAMP_NTZ's microseconds as a TIMESTAMP's, whatever the pattern.
    (
        "SELECT unix_timestamp(TIMESTAMP_NTZ '2020-01-01 00:00:00', NULL), to_unix_timestamp(TIMESTAMP_NTZ '2020-01-01 00:00:00', 'yyyy'), unix_timestamp(CAST(NULL AS TIMESTAMP_NTZ), NULL), unix_timestamp(TIMESTAMP_NTZ '1969-12-31 23:59:59.5', 'yyyy'), unix_timestamp(TIMESTAMP '2020-01-01 00:00:00', NULL)",
        &["1577836800", "1577836800", "NULL", "0", "1577836800"],
    ),
    // A well-formed STRING converts before a NULL pattern gives NULL.
    ("SELECT randstr(length(date_format('2020-01-01', NULL)), 0), date_format(DATE '2020-01-01', NULL)", &["", "NULL"]),
    // A fallible condition may go only when every branch agrees with ELSE.
    ("SELECT IF(1 DIV id = 0, 1, 1), (1 DIV id) + NULL FROM range(2)", &["1,1", "NULL,NULL"]),
    ("SELECT IF(1 DIV id = 0, nvl(1, 2), 1) FROM range(2)", &["1,1"]),
    // Only `arrays_zip` itself stays unfolded below a NULL scale.
    ("SELECT round(size(arrays_zip(array(1))), NULL), round(size(array(1 DIV 0)), NULL)", &["NULL", "NULL"]),
    // An empty global aggregate still has its one row, in partition 0.
    ("SELECT c, uniform(0, 10, 0), randstr(5, 0) FROM (SELECT count(*) AS c FROM range(0))", &["0", "7", "ceV0P"]),
    ("SELECT c, uniform(0, 10, 0), randstr(5, 0) FROM (SELECT count(*) AS c FROM range(10) WHERE id < 0)", &["0", "7", "ceV0P"]),
    // A sort, a limit or an unused window over that row is removed (`EliminateSorts`,
    // `EliminateLimits`, `ColumnPruning`), and a global aggregate of it is one row again.
    ("SELECT c, uniform(0, 10, 0) FROM (SELECT count(*) AS c FROM range(10) ORDER BY c)", &["10", "7"]),
    ("SELECT c, uniform(0, 10, 0) FROM (SELECT count(*) AS c FROM range(10) LIMIT 1)", &["10", "7"]),
    ("SELECT c, uniform(0, 10, 0) FROM (SELECT c, row_number() OVER (ORDER BY c) AS r FROM (SELECT count(*) AS c FROM range(10)))", &["10", "7"]),
    ("SELECT m, uniform(0, 10, 0) FROM (SELECT max(c) AS m FROM (SELECT count(*) AS c FROM range(10)))", &["10", "7"]),
    // A NULL position or pattern gives NULL over a column, and a NULL call folds as a seed.
    (
        "SELECT regexp_replace(CAST(id AS STRING), 'a', 'b', NULL), date_format(CAST(id AS TIMESTAMP), IF(true, CAST(NULL AS STRING), 'yyyy')) FROM range(2)",
        &["NULL,NULL", "NULL,NULL"],
    ),
    ("SELECT rand(unix_timestamp('x', NULL)), rand(unix_timestamp(NULL, 'yyyy'))", &["0.7604953758285915", "0.7604953758285915"]),
    // A constant part below a NULL scale that folds, or that NullPropagation removes.
    ("SELECT round(id + ((1 DIV 0) + NULL), NULL), round(id + (1 + 1), NULL) FROM range(2)", &["NULL,NULL", "NULL,NULL"]),
    // NullPropagation runs before ConstantFolding: these never evaluate `1 DIV 0`.
    ("SELECT (1 DIV 0) + NULL, (1 DIV 0) + CAST(NULL AS INT), (1 DIV 0) + coalesce(NULL, NULL), round(1, NULL)", &["NULL", "NULL", "NULL", "NULL"]),
    // `ToTimestamp.nullable` reads the pattern as written, before the optimizer folds it.
    (
        "SELECT unix_timestamp(TIMESTAMP_NTZ '2020-01-01', IF(true, 'yyyy', NULL)), unix_timestamp(DATE '2020-01-01', IF(true, 'yyyy', NULL)), to_unix_timestamp(TIMESTAMP_NTZ '2020-01-01', IF(true, 'yyyy', NULL)), unix_timestamp('2020', IF(true, 'yyyy', NULL)), unix_timestamp(TIMESTAMP_NTZ '2020-01-01', 'yyyy')",
        &["1577836800", "1577836800", "1577836800", "1577836800", "1577836800"],
    ),
    // In UTC this wall clock converts, with or without an explicit zone.
    ("SELECT randstr(length(date_format('+294247-01-10 03:00:00', NULL)), 0), randstr(length(date_format('+294247-01-10 03:00:00 UTC', NULL)), 0)", &["", ""]),
    // The conditions of a conditional that does not fold are folded as branches: a failure
    // is swallowed, and SimplifyConditionals or BooleanSimplification drops the part.
    ("SELECT IF(1 DIV 0 = 0, id, id), IF(id = 1 DIV 0, id, id), IF((1 DIV 0 = 0) AND nvl(false, true), id, id) FROM range(2)", &["0,1", "0,1", "0,1"]),
    ("SELECT CASE WHEN id = 0 THEN 1 WHEN 1 DIV 0 = 0 THEN 1 ELSE 1 END, IF(1 DIV id = 0, nvl(1, 2), 1), IF((1 DIV 0 = 0) AND id = 0, 1, 1) FROM range(2)", &["1,1", "1,1", "1,1"]),
    ("SELECT IF((1 DIV 0 = 0) AND ifnull(false, true), id, id + 1), IF(id = 0, (1 DIV 0 = 0) AND false, true), IF(id = 0, IF(1 DIV 0 = 0, 1, 1), 2) FROM range(2)", &["1,2", "false,true", "1,2"]),
    // A foldable AND / OR skips its right side once the left decides.
    ("SELECT IF(nvl(false, true) AND (1 DIV 0 = 0), nvl(1, 2), 1), nvl(true, false) OR (1 DIV 0 = 0)", &["1", "true"]),
    // `RoundBase.eval` with a NULL scale never evaluates its input; a NullPropagation NULL
    // folds its parent.
    ("SELECT round(1 + (1 DIV 0), NULL), (1 DIV 0) + NULL, (1 DIV 0) + ceil(NULL), ceil(NULL, 1), floor(NULL, -1)", &["NULL", "NULL", "NULL", "NULL", "NULL"]),
    // ConstantPropagation does not make this IF fold, so its condition is swallowed.
    ("SELECT id FROM range(2) WHERE id = 1 AND IF(id = 1 DIV 0, true, true)", &["1"]),
    // A branch the simplified condition drops is never folded: no conditional folds whole.
    ("SELECT false AND (IF(1 DIV 0 = 0, id, id) = 1), IF(id = 0, IF(1 DIV 0 = 0, 1, 1), 2) FROM range(2)", &["false,false", "1,2"]),
    // A conditional that still reads a column, or whose fallible part is never a branch, and an
    // AND / OR that folds whole or whose fallible part is not constant: nothing fails.
    (
        "SELECT IF(1 DIV 0 = 0, id, id), IF(false, 1 DIV 0, 1), coalesce(1, 1 DIV 0), false AND (1 DIV 0 = 0), false AND (id DIV 0 = 0), IF(isnotnull(id), IF(1 DIV id = 0, 1, 1), 2), IF(id = 0, false, false) AND (IF(1 DIV 0 = 0, id, id) = 1), IF((id + 9223372036854775807) * 0 = 0, 1, 2) FROM range(2)",
        &["0,1", "1,1", "1,1", "false,false", "false,false", "1,1", "false,false", "1,1"],
    ),
];

/// Seeded single-row values that depend on `spark.sql.ansi.enabled`.
const SPARK_MODE_VALUES: &[(&str, bool, &[&str])] = &[
    ("SELECT randstr('abc', 0), randstr('', 0)", false, &["", ""]),
    // `DateFormatClass` is null-intolerant: NullPropagation folds it over a NULL pattern literal.
    ("SELECT (1 DIV 0) + date_format(TIMESTAMP '2020-01-01 00:00:00', NULL)", true, &["NULL"]),
    // Legacy `1 DIV 0` is NULL, so none of the ConstantFolding NULLs above fails.
    ("SELECT round(id + (1 DIV 0), NULL), bround(id + (1 DIV 0), NULL) FROM range(2)", false, &["NULL,NULL", "NULL,NULL"]),
    (
        "SELECT randstr(length(regexp_replace(CAST(1 DIV 0 AS STRING), 'a', 'b', NULL)), 0), (1 DIV 0) + unix_timestamp('x', NULL), date_format(CAST(1 DIV 0 AS TIMESTAMP), IF(true, CAST(NULL AS STRING), 'yyyy'))",
        false,
        &["", "NULL", "NULL"],
    ),
    // Legacy `1 DIV 0` is NULL, so nothing below a NULL-scale `round` or a NULL pattern fails.
    ("SELECT count(r) FILTER (WHERE 1 DIV id > 0) FROM (SELECT id, round(id, NULL) AS r FROM range(2)) t", false, &["0"]),
    ("SELECT round(y, NULL), round(y, NULL) FROM (SELECT 1 DIV id AS y FROM range(2))", false, &["NULL,NULL", "NULL,NULL"]),
    ("SELECT randstr(length(date_format(CAST(1 DIV 0 AS TIMESTAMP), NULL)), 0)", false, &[""]),
    // ANSI `Decimal.roundToInt` of a `BigDecimal`-backed literal goes through `toDouble`.
    // BIGINT truncates exactly.
    (
        "SELECT rand(CAST(0.99999999999999999 AS INT)), randstr(0.99999999999999999, 0), rand(CAST(0.99999999999999999 AS BIGINT))",
        true,
        &["0.6363787615254752", "c", "0.7604953758285915"],
    ),
    // Legacy `Decimal.toInt` truncates exactly, and `UTF8String.toInt` truncates a fraction.
    (
        "SELECT randstr(0.99999999999999999, 0), randstr(-0.99999999999999999, 0), randstr(4294967297BD, 0)",
        false,
        &["", "", "c"],
    ),
    (
        "SELECT randstr('2147483648', 0), randstr('5.7', 0), randstr(' -0.5 ', 0), randstr('.', 0)",
        false,
        &["", "ceV0P", "", ""],
    ),
    // Legacy `1 DIV 0` is NULL: the same inputs that fail under ANSI give NULL (and seed 0).
    ("SELECT count(round(1 DIV id, NULL)) FILTER (WHERE 1 DIV id > 0) FROM range(2)", false, &["0"]),
    ("SELECT count(round(1 DIV id, NULL)) FILTER (WHERE p) FROM (SELECT id, 1 DIV id > 0 AS p FROM range(2)) t", false, &["0"]),
    ("SELECT randstr(IF(1 DIV 0 = 0, 1, 1), 0)", false, &["c"]),
    ("SELECT unix_timestamp(CAST(1 DIV id AS STRING), NULL), to_date(CAST(1 DIV id AS STRING), NULL) FROM range(2)", false, &["NULL,NULL", "NULL,NULL"]),
    ("SELECT rand(unix_timestamp(CAST(1 DIV 0 AS STRING), NULL))", false, &["0.7604953758285915"]),
    ("SELECT (1 DIV id) + round(id, NULL), (1 DIV id) + bround(id, NULL) FROM range(2)", false, &["NULL,NULL", "NULL,NULL"]),
    ("SELECT randstr(round(1, IF(1 DIV 0 = 0, NULL, NULL)), 0)", false, &[""]),
    ("SELECT l.k FROM (SELECT id AS k, 1 DIV id AS y FROM range(2)) l JOIN range(2) r ON l.k = r.id AND round(l.y, NULL) > r.id", false, &[]),
    // ... and nothing beside a NULL-scale call or below a folded constant fails either.
    (
        "SELECT y + round(id, NULL), (1 DIV id) + coalesce(round(id, NULL), NULL), (1 DIV id) + IF(id > 5, round(id, NULL), NULL) FROM (SELECT id, 1 DIV id AS y FROM range(2))",
        false,
        &["NULL,NULL", "NULL,NULL", "NULL,NULL"],
    ),
    (
        "SELECT (1 DIV 0) + IF(true, NULL, NULL), (1 DIV 0) + round(1, NULL), named_struct('a', unix_timestamp('bad', 'yyyy'), 'b', 1).b",
        false,
        &["NULL", "NULL", "1"],
    ),
    ("SELECT randstr(round(1, (1 DIV 0) + NULL), 0), map(1, CAST(NULL AS INT), 2, 1 % 0)[1]", false, &["", "NULL"]),
    (
        "SELECT IF(1 DIV 0 = 0, nvl(1, 2), 1), CASE WHEN 1 DIV 0 = 0 THEN nvl(1, 2) ELSE 1 END, round(size(arrays_zip(array(1 DIV 0))), NULL), bround(size(arrays_zip(array(1 DIV 0))), NULL)",
        false,
        &["1", "1", "NULL", "NULL"],
    ),
    ("SELECT round(id + IF(1 DIV 0 = 0, nvl(1, 2), 1), NULL) FROM range(2)", false, &["NULL,NULL"]),
    // Legacy folds a plain `coalesce` over `1 % 0` into a valid position and scale.
    ("SELECT regexp_replace('a', 'a', 'b', coalesce(1 % 0, 1)), round(2, coalesce(1 % 0, 1))", false, &["b", "2"]),
    (
        "SELECT IF((1 DIV 0 = 0) AND nvl(false, true), nvl(1, 2), 1), IF((1 DIV 0 = 0) OR nvl(true, false), nvl(1, 2), 1), IF((1 DIV 0 = 0) AND ifnull(false, true), ifnull(1, 2), 1), (1 DIV 0 = 0) AND nvl(false, true), coalesce(NULL, (1 DIV 0 = 0) AND nvl(false, true))",
        false,
        &["1", "1", "1", "false", "false"],
    ),
    ("SELECT round(id + IF((1 DIV 0 = 0) AND nvl(false, true), nvl(1, 2), 1), NULL), false AND (id = 1 DIV 0), (id = 1 DIV 0) AND false FROM range(2)", false, &["NULL,NULL", "false,false", "false,false"]),
    ("SELECT id FROM range(2) WHERE (1 DIV 0 = 0) AND nvl(false, true) OR id = 0 AND (1 DIV 0 = 0) AND nvl(false, true)", false, &[]),
    ("SELECT (1 DIV 0) + CAST(ceil(NULL, 1) AS BIGINT), (1 DIV 0) + CAST(floor(NULL, 1) AS BIGINT), (1 DIV 0) + CAST(ceil(NULL, -1) AS BIGINT)", false, &["NULL", "NULL", "NULL"]),
    // Legacy `1 DIV 0` is NULL, so the conditionals and AND / OR refused under ANSI fold.
    // `<=>` keeps the live schema check off the known `uniform` NULL-endpoint nullability.
    ("SELECT IF((1 DIV 0 = 0) AND nvl(false, true), uniform(NULL, 1, 0), 1D) <=> 1D", false, &["true"]),
    (
        "SELECT IF((1 DIV 0 = 0) AND nvl(false, true), id IS NULL, true), IF(isnull(id) OR ((1 DIV 0 = 0) AND false), 1, 2), IF(isnotnull(id), IF(1 DIV 0 = 0, 1, 1), 2), IF(isnotnull(id), 1 DIV 0, 2) FROM range(2)",
        false,
        &["true,true", "2,2", "1,1", "NULL,NULL"],
    ),
    ("SELECT false AND (IF(id = 0, 1L, 1L) = 1 DIV 0), true OR (IF(id = 0, 1L, 1L) = 1 DIV 0) FROM range(2)", false, &["false,false", "true,true"]),
    (
        "SELECT IF(id = 0, false, false) AND (1 DIV 0 = 0), IF(id = 0, true, true) OR (1 DIV 0 = 0), coalesce(IF(1 DIV 0 = 0, 1L, 1L), id), nvl(IF(1 DIV 0 = 0, 1L, 1L), id) FROM range(2)",
        false,
        &["false,false", "true,true", "1,1", "1,1"],
    ),
    (
        "SELECT IF(isnotnull(id), IF(1 DIV IF(isnull(id), 1, 0) = 0, 1, 1), 2), IF(isnotnull(id), (1 DIV IF(isnull(id), 1, 0) = 0) AND false, true) FROM range(2)",
        false,
        &["1,1", "false,false"],
    ),
    (
        "SELECT coalesce(NULL, IF(1 DIV 0 = 0, 1L, 1L) = id), nvl(NULL, IF(1 DIV 0 = 0, 1L, 1L) = id), coalesce(NULL, (id = 5) OR (false AND (id = 1 DIV 0))), nvl(NULL, (id = 5) OR (false AND (id = 1 DIV 0))) FROM range(2)",
        false,
        &["false,true", "false,true", "false,false", "false,false"],
    ),
    (
        "SELECT coalesce(IF(1 DIV 0 = 0, CAST(NULL AS BIGINT), CAST(NULL AS BIGINT)), 1L, IF(id = 0, CAST(NULL AS BIGINT), CAST(NULL AS BIGINT))), coalesce(IF(id = 0, NULL, NULL), 1 DIV 0) FROM range(2)",
        false,
        &["1,1", "NULL,NULL"],
    ),
    (
        "SELECT IF(id = 0, false, false) AND (array(1 DIV 0, id)[1] = 0), IF(id = 0, true, true) OR (array(1 DIV 0, id)[1] = 0), IF(id = 0, false, false) AND (named_struct('a', 1 DIV 0, 'b', id).b = 0), array(1 DIV 0, id)[1], get(array(1 DIV 0, id), 5), named_struct('a', 1 DIV 0, 'b', id).b FROM range(2)",
        false,
        &["false,false", "true,true", "false,false", "0,1", "NULL,NULL", "0,1"],
    ),
    // Refused under ANSI, where Spark gives the same values (`docs/divergences.md`).
    (
        "SELECT IF(isnull(id), 1 DIV 0, 2), isnull(id) AND (1 DIV 0 = 0), IF(1 DIV IF(id = 1, 0, 0) = 0, 1, 1) FROM range(2)",
        false,
        &["2,2", "false,false", "1,1"],
    ),
];

#[test]
fn random_suite_embedded_values_errors_and_guards() {
    let db = open_embedded_db();
    for ansi in [true, false] {
        for (sql, want) in SPARK_VALUES {
            assert_eq!(one_row(&db, sql, ansi), want.to_vec(), "`{sql}` (ansi={ansi})");
        }
        // Result types follow `Uniform.dataType`; NULL endpoints give a typed NULL.
        let read = analyze_sql(
            "SELECT uniform(1Y, 2S, 3), uniform(1, 2.5BD, 3), uniform(1.5F, 2, 0), uniform(NULL, 1, 0), uniform(1, CAST(NULL AS INT), 0), randstr(3)",
            ansi,
        )
        .unwrap();
        let got: Vec<_> = read.plan.output.iter().map(|a| (a.ty.clone(), a.nullable)).collect();
        use crate::types::T;
        assert_eq!(
            got,
            vec![
                (T::Short, false),
                (T::Decimal(2, 1), false),
                (T::Float, false),
                (T::Double, true),
                (T::Int, true),
                (T::String, false),
            ],
            "ansi={ansi}"
        );
        assert_eq!(
            one_row(&db, "SELECT uniform(NULL, 1, 0), uniform(1, CAST(NULL AS INT), 0)", ansi),
            ["NULL", "NULL"]
        );
        // One-argument `ceil` / `floor` of a DOUBLE stay exact (Connect reports them
        // non-nullable where Spark says nullable, so they are not in the live schema check).
        assert_eq!(
            one_row(&db, "SELECT ceil(70368744177664.125D), floor(70368744177664.125D)", ansi),
            ["70368744177665", "70368744177664"]
        );
        let huge = one_row(&db, "SELECT uniform(0, 1e300D, 0)", ansi);
        assert_eq!(huge[0].parse::<f64>().unwrap(), 7.604953758285915e299);

        for (sql, kind, class, state, params) in spark_errors() {
            assert_error(&db, sql, ansi, kind, class, state, &params);
        }
        for (sql, mode, want) in SPARK_MODE_VALUES {
            if *mode == ansi {
                assert_eq!(one_row(&db, sql, ansi), want.to_vec(), "`{sql}` (ansi={ansi})");
            }
        }
        // A NULL endpoint lowers to a NULL literal after analysis.
        assert_eq!(one_row(&db, "SELECT uniform(n, 10, 0), uniform(0, n, 0) FROM VALUES (NULL) t(n)", ansi), ["NULL", "NULL"]);
        assert_eq!(one_row(&db, "SELECT uniform(NULL, 1, 0) IS NULL", ansi), ["true"]);
        assert_eq!(one_row(&db, "SELECT uniform(NULL, 1, 0) FROM range(3)", ansi), ["NULL,NULL,NULL"]);
        // A HAVING that drops the global aggregate's row leaves no draw.
        let none = values(&db, "SELECT c, uniform(0, 10, 0) FROM (SELECT count(*) AS c FROM range(10) HAVING c > 100)", ansi);
        assert!(none.iter().all(Vec::is_empty), "{none:?}");
        for id in [
            ("SELECT randstr(2000000, 0)", "U-randstr-size"),
            ("SELECT randstr('2000000', 0)", "U-randstr-size"),
            // Only a global aggregate followed by projections and filters is one row in
            // partition 0: a constant key, a window, a grouped aggregate, a union or a join
            // fails closed, and so does a seeded HAVING predicate.
            ("SELECT c, uniform(0, 10, 0) FROM (SELECT count(*) AS c FROM range(10) GROUP BY 'a')", "U-seed-source"),
            ("SELECT c, r, uniform(0, 10, 0) FROM (SELECT c, row_number() OVER (ORDER BY c) AS r FROM (SELECT count(*) AS c FROM range(10)))", "U-seed-source"),
            ("SELECT c, uniform(0, 10, 0) FROM (SELECT c FROM (SELECT count(*) AS c FROM range(10)) GROUP BY c)", "U-seed-source"),
            ("SELECT c, uniform(0, 10, 0) FROM (SELECT count(*) AS c FROM range(10) UNION ALL SELECT count(*) FROM range(5))", "U-seed-source"),
            ("SELECT c, id, uniform(0, 10, 0) FROM (SELECT count(*) AS c FROM range(10)) JOIN range(2)", "U-join"),
            ("SELECT count(*) AS c FROM range(10) HAVING rand(1) < 0.7", "U-seed-position"),
            ("SELECT uniform(CAST(10 AS DECIMAL(10,3)), CAST(2 AS DECIMAL(5,4)), 0)", "U-random-guard"),
            ("SELECT IF(id = 0, uniform(0, 10, 7), 0) FROM range(2)", "U-seed-guard"),
            ("SELECT id FROM range(3) WHERE randstr(3, 1) > 'a'", "U-seed-position"),
            ("SELECT (SELECT uniform(0, 10, 0))", "U-subquery"),
            ("WITH c AS (SELECT uniform(0, 10, 0) AS u) SELECT * FROM c UNION ALL SELECT * FROM c", "U-multi"),
            ("SELECT * FROM range(2) a JOIN range(2) b ON a.id = uniform(0, 2, 0)", "U-join"),
        ] {
            assert_rejection(id.0, ansi, id.1);
        }
    }
    for (sql, ansi, kind, class, state, params) in spark_mode_errors() {
        assert_error(&db, sql, ansi, kind, class, state, &params);
    }
    // A computed DECIMAL length: legacy truncates exactly, ANSI depends on the value's
    // representation (Spark gives "c" here) and fails closed.
    let computed = "SELECT randstr(CAST(0.5 AS DECIMAL(20, 17)) + CAST(0.49999999999999999 AS DECIMAL(20, 17)), 0)";
    assert_eq!(one_row(&db, computed, false), [""]);
    assert_rejection(computed, true, "U-constant-fold");
    // A folded DOUBLE -> INT seed cast is exact under ANSI; legacy narrowing fails closed.
    assert_eq!(one_row(&db, "SELECT rand(cast(3 / 7 AS int))", true), ["0.7604953758285915"]);
    assert_rejection("SELECT rand(cast(3 / 7 AS int))", false, "U-legacy-narrowing");
    assert_rejection("SELECT rand(CAST(0.99999999999999999 AS INT))", false, "U-legacy-narrowing");
    // Spark raises DIVIDE_BY_ZERO for each: a constant seed Connect cannot fold, a COUNT
    // FILTER the NULL argument would elide (directly or through a column), a constant argument
    // whose fallible condition `simplify` drops or that a NULL-propagating call hides, and a NULL
    // scale around an aggregate or window result in any operator, which Spark still computes.
    for (sql, id) in [
        ("SELECT rand(unix_timestamp(CAST(1 DIV 0 AS STRING), NULL))", "U-constant-fold"),
        ("SELECT randstr(length(date_format(CAST(1 DIV 0 AS TIMESTAMP), NULL)), 0)", "U-constant-fold"),
        ("SELECT count(round(id, NULL)) FILTER (WHERE 1 DIV id > 0) FROM range(2)", "U-constant-fold"),
        ("SELECT count(r) FILTER (WHERE 1 DIV id > 0) FROM (SELECT id, round(id, NULL) AS r FROM range(2)) t", "U-constant-fold"),
        ("SELECT count(round(1 DIV id, NULL)) FILTER (WHERE 1 DIV id > 0) FROM range(2)", "U-constant-fold"),
        ("SELECT count(round(1 DIV id, NULL)) FILTER (WHERE p) FROM (SELECT id, 1 DIV id > 0 AS p FROM range(2)) t", "U-constant-fold"),
        ("SELECT randstr(IF(1 DIV 0 = 0, 1, 1), 0)", "U-constant-fold"),
        ("SELECT round(sum(1 DIV id), NULL) FROM range(2)", "U-round-scale"),
        ("SELECT round(sum(1 DIV id) OVER (), NULL) FROM range(2)", "U-round-scale"),
        ("SELECT round(sum(1 DIV id) + 1, NULL) FROM range(2)", "U-round-scale"),
        ("SELECT max(round(sum(1 DIV id) + 1, NULL)) OVER () FROM range(2) GROUP BY id", "U-round-scale"),
        ("SELECT sum(round(s + 1, NULL)) FROM (SELECT sum(1 DIV id) AS s FROM range(2))", "U-round-scale"),
        ("SELECT count(*) FROM (SELECT sum(1 DIV id) AS s FROM range(2)) GROUP BY round(s + 1, NULL)", "U-round-scale"),
        // ... or around a column a fallible projection, a CTE or a subquery computes. Spark keeps
        // a multi-use projection or one below a Sort (`CollapseProject`) and runs every
        // subquery; Connect refuses even where Spark collapses the projection and gives NULL.
        ("SELECT round(y, NULL), round(y, NULL) FROM (SELECT 1 DIV id AS y FROM range(2))", "U-round-scale"),
        ("SELECT round(y, NULL) FROM (SELECT id, 1 DIV id AS y FROM range(2) ORDER BY id)", "U-round-scale"),
        ("SELECT round(y, NULL) FROM (SELECT 1 DIV id AS y FROM range(2))", "U-round-scale"),
        ("WITH t AS (SELECT count(*) AS n, max(1 DIV id) AS s FROM range(2)) SELECT n, round(s, NULL) FROM t", "U-round-scale"),
        ("SELECT round((SELECT max(1 DIV id) FROM range(2)), NULL)", "U-round-scale"),
        // ... or beside a fallible argument of a parent that would fold over its NULL, in any
        // operator, a join's ON condition included.
        ("SELECT (1 DIV id) + round(id, NULL) FROM range(2)", "U-round-scale"),
        ("SELECT (1 DIV id) + bround(id, NULL) FROM range(2)", "U-round-scale"),
        ("SELECT (1 DIV id) + r FROM (SELECT id, round(id, NULL) AS r FROM range(2))", "U-round-scale"),
        ("SELECT id FROM range(2) WHERE (1 DIV id) + round(id, NULL) > 0", "U-round-scale"),
        ("SELECT l.k FROM (SELECT id AS k, 1 DIV id AS y FROM range(2)) l JOIN range(2) r ON l.k = r.id AND round(l.y, NULL) > r.id", "U-round-scale"),
        // A foldable conditional or AND / OR whose dropped part can fail: Spark evaluates it.
        ("SELECT randstr(round(1, IF(1 DIV 0 = 0, NULL, NULL)), 0)", "U-constant-fold"),
        ("SELECT CASE WHEN 1 DIV 0 = 0 THEN 1 ELSE 1 END", "U-constant-fold"),
        ("SELECT (1 DIV 0 = 0) AND false", "U-constant-fold"),
        // Spark raises CAST_INVALID_INPUT while folding the implicit STRING -> TIMESTAMP cast.
        ("SELECT randstr(length(date_format('bad', NULL)), 0)", "U-constant-fold"),
    ] {
        assert_rejection(sql, true, id);
    }
    for (sql, ansi, tz, _, id) in SPARK_REFUSED {
        assert_rejection_in(sql, *ansi, tz, id);
    }
    for (sql, _) in SPARK_OVER_REFUSED {
        assert_rejection(sql, true, "U-constant-fold");
    }
    // The same NULL-pattern literal that overflows in Los Angeles converts in UTC.
    assert_eq!(one_row(&db, SPARK_REFUSED[SPARK_REFUSED.len() - 2].0, true), [""]);
    let read = analyze_sql("SELECT unix_timestamp(TIMESTAMP_NTZ '2020-01-01', IF(true, 'yyyy', NULL)), unix_timestamp(TIMESTAMP_NTZ '2020-01-01', 'yyyy')", true).unwrap();
    assert_eq!(read.plan.output.iter().map(|a| a.nullable).collect::<Vec<_>>(), [true, false]);
    // Under legacy `1 DIV 0` is NULL, but Connect still cannot fold these NULL scales away.
    assert_rejection("SELECT round(max(id), NULL) FROM range(2)", false, "U-round-scale");
    // `unix_timestamp` can raise `long overflow` and zone refusals in every mode, so a
    // foldable conditional cannot drop it under legacy either (Spark gives 1 here).
    assert_rejection("SELECT IF(unix_timestamp('bad', 'yyyy') = 0, 1, 1)", false, "U-constant-fold");
    for ansi in [true, false] {
        // Spark converts these inputs through `GetTimestamp` despite the NULL pattern.
        assert_rejection("SELECT to_date(TIMESTAMP '2020-01-01 10:00:00', NULL)", ansi, "U-to-date-input");
        assert_rejection("SELECT to_timestamp(DATE '2020-01-01', NULL)", ansi, "U-to-date-input");
        // A refusal precedes a deferred seed error, and an unknown function a held one.
        assert_rejection("SELECT rand(id), nofunc(1) FROM range(1)", ansi, "U-function-name");
        assert_rejection("SELECT rand(id), randstr(-1), nofunc(1) FROM range(2)", ansi, "U-function-name");
        // An arity refusal is a `FunctionResolution` error (Spark: WRONG_NUM_ARGS), so it
        // precedes a held lambda or check error.
        assert_rejection("SELECT transform(array(1), (a, a) -> a), abs(1, 2)", ansi, "U-argument-count");
        assert_rejection("SELECT randstr(-1), abs(1, 2)", ansi, "U-argument-count");
    }
    assert_eq!(one_row(&db, "SELECT IF((1 DIV 0 = 0) AND nvl(false, true), uniform(NULL, 1, 0), 1D)", false), ["1.0"]);
    // Spark simplifies `id = id` and drops the inner IF before its IF folds (it gives 1);
    // Connect cannot order those rules, so it fails closed.
    assert_rejection("SELECT IF(id = id, IF(1 DIV 0 = 0, 1, 1), 2) FROM range(2)", true, "U-constant-fold");

    // Multi-use and filtered draws observe one value per row (volatile_barrier).
    assert_eq!(one_row(&db, "SELECT u, u + 0 FROM (SELECT uniform(0, 100, 5) AS u)", true), ["2", "2"]);
    assert_eq!(one_row(&db, "SELECT s, length(s) FROM (SELECT randstr(4, 5) AS s) WHERE s <> ''", true), ["R0Tm", "4"]);

    // Multi-row seeded streams: Spark's values depend on the session's partition layout,
    // so only the domain is pinned here (see D8-seeded-random).
    let cols = values(&db, "SELECT uniform(10, 20, 0), randstr(10, 0), rand(0) FROM range(200)", true);
    assert_eq!(cols[0].len(), 200);
    assert!(cols[0].iter().all(|v| (10..20).contains(&v.as_deref().unwrap().parse::<i32>().unwrap())));
    assert!(cols[1].iter().all(|v| {
        let s = v.as_deref().unwrap();
        s.len() == 10 && s.bytes().all(|b| b.is_ascii_alphanumeric())
    }));
    assert!(cols[2].iter().all(|v| (0.0..1.0).contains(&v.as_deref().unwrap().parse::<f64>().unwrap())));

    // Runtime output budget: kernel batches hold at most 64 rows, so 1 MiB strings stay
    // within the 64 MiB per-batch budget (the budget is a defensive bound).
    let rows = (0..65).map(|i| format!("({i})")).collect::<Vec<_>>().join(", ");
    let ok = values(&db, &format!("SELECT length(randstr(1048576, 0)) FROM VALUES {rows} t(x)"), true);
    assert_eq!(ok[0], vec![Some("1048576".to_string()); 65]);
}

// ---------------------------------------------------------------------------
// 4. Distributed
// ---------------------------------------------------------------------------

#[test]
fn random_suite_distributed_two_worker_parquet_scan() {
    let dir = TempDir::new("random");
    write_wave2_parquet(dir.path(), "part-000.parquet", &(1..=20).collect::<Vec<_>>());
    write_wave2_parquet(dir.path(), "part-001.parquet", &(21..=40).collect::<Vec<_>>());
    let path = dir.path().to_string_lossy();
    let db = open_embedded_db();

    // A file scan carries no row ordinal, so a draw directly over it fails closed.
    for (sql, id) in [
        (format!("SELECT id, uniform(0, 10, 0) FROM parquet.`{path}`"), "U-seed-source"),
        (format!("SELECT id, randstr(5) FROM parquet.`{path}`"), "U-draw-scan"),
        (format!("SELECT c, uniform(0, 10, 0) FROM (SELECT grp, count(*) AS c FROM parquet.`{path}` GROUP BY grp)"), "U-seed-source"),
        (format!("SELECT c, u FROM (SELECT count(*) AS c FROM parquet.`{path}`) JOIN (SELECT uniform(0, 10, 0) AS u)"), "U-join"),
    ] {
        assert_rejection(&sql, true, id);
    }

    // A global aggregate's single row is in Spark partition 0, like a one-row source.
    let sql = format!(
        "SELECT c, uniform(0, 10, 0) AS u, randstr(5, 0) AS s, uniform(1.5BD, 2.5BD, 3) AS d \
         FROM (SELECT count(*) AS c FROM parquet.`{path}` WHERE id > 0)"
    );
    let (read, emb) = eval_embedded_result(&db, &sql, true).expect("embedded");
    let emb: Vec<_> = (0..4).map(|c| col_str(&emb, c)).collect();
    let s = |v: &str| vec![Some(v.to_string())];
    assert_eq!(emb, vec![s("40"), s("7"), s("ceV0P"), s("1.8")]);
    let envelope = lower_read_to_plan(&read).expect("lower");

    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let cluster = DistributedCluster::start().await;
        let dist = cluster.execute_and_assert_two_workers(&envelope, "random_suite_dist").await;
        let dist: Vec<_> = (0..4).map(|c| col_str(&dist, c)).collect();
        assert_eq!(dist, emb, "embedded vs distributed");
        cluster.stop().await;
    });
}

// ---------------------------------------------------------------------------
// 5. Live PySpark 4.3.0 parity
// ---------------------------------------------------------------------------

#[tokio::test]
async fn random_suite_live_pyspark_4_3_0_connect_parity() {
    use crate::pb::spark_connect_service_server::SparkConnectServiceServer;
    use std::process::Command;

    let python = std::env::var("GOOSE_PYSPARK_PYTHON")
        .unwrap_or_else(|_| "/Volumes/WorkSSD/code/goose-connect/tmp/compat/venv-4.3.0/bin/python".into());
    if !Path::new(&python).exists() {
        if std::env::var("GOOSE_REQUIRE_PYSPARK").as_deref() == Ok("1") {
            panic!("GOOSE_REQUIRE_PYSPARK=1 but PySpark python not found at {python}");
        }
        return;
    }

    let server = crate::tests::test_server();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let srv = tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(SparkConnectServiceServer::new(server))
            .serve_with_incoming_shutdown(incoming, async {
                // A dropped sender also means shutdown.
                let _ = rx.await;
            })
            .await
            .expect("serve");
    });

    let mut values: Vec<(String, Option<bool>)> =
        SPARK_VALUES.iter().map(|(q, _)| (q.to_string(), None)).collect();
    values.push(("SELECT c, uniform(0, 10, 0), randstr(5, 0), rand(3) FROM (SELECT count(*) AS c FROM range(10) HAVING c > 0)".into(), None));
    values.push(("SELECT uniform(1Y, 2S, 3), uniform(1, 2.5BD, 3), uniform(1.5F, 2, 0), randstr(3, 1)".into(), None));
    values.extend(SPARK_MODE_VALUES.iter().map(|(q, mode, _)| (q.to_string(), Some(*mode))));
    let mut errors: Vec<(String, Option<bool>)> = spark_errors().into_iter().map(|e| (e.0.to_string(), None)).collect();
    errors.extend(spark_mode_errors().into_iter().map(|e| (e.0.to_string(), Some(e.1))));
    let refused: Vec<_> = SPARK_REFUSED.iter().map(|(q, ansi, tz, class, id)| json!([q, ansi, tz, class, id])).collect();
    let cases = json!({"values": values, "errors": errors, "refused": refused, "over_refused": SPARK_OVER_REFUSED}).to_string();

    let script = r#"
import json, sys
sys.path.insert(0, sys.argv[2])
import runner
from golden import encode
from pyspark.sql import SparkSession as ClassicSparkSession
from pyspark.sql.connect.session import SparkSession as ConnectSparkSession

cases = json.loads(sys.argv[3])
spark = (ClassicSparkSession.builder.master("local[1]").appName("goose-random-oracle")
         .config("spark.ui.enabled", "false").getOrCreate())
spark.sparkContext.setLogLevel("OFF")
session = ConnectSparkSession.builder.remote(sys.argv[1]).getOrCreate()

def fields(schema):
    return [(f.name, f.dataType.simpleString(), f.nullable) for f in schema.fields]

def spark_error(q):
    try:
        spark.sql(q).collect()
    except Exception as exc:
        return {"condition": exc.getCondition(), "sql_state": exc.getSqlState(),
                "parameters": dict(exc.getMessageParameters()), "exception": type(exc).__name__}
    raise AssertionError(f"Spark succeeded: {q}")

checked = 0
try:
    for ansi in ("true", "false"):
        spark.conf.set("spark.sql.ansi.enabled", ansi)
        session.conf.set("spark.sql.ansi.enabled", ansi)
        for q, mode in cases["values"]:
            if mode is not None and str(mode).lower() != ansi:
                continue
            s_df = spark.sql(q)
            exp = [[encode(v) for v in r] for r in s_df.collect()]
            tbl, schema = session.sql(q)._to_table()
            assert fields(schema) == fields(s_df.schema), f"[ansi={ansi}] schema {q}: {fields(schema)} != {fields(s_df.schema)}"
            got = runner.extract_arrow_table(tbl, schema)
            assert got == exp, f"[ansi={ansi}] values {q}: {got} != {exp}"
            checked += 1
        for q, mode in cases["errors"]:
            if mode is not None and str(mode).lower() != ansi:
                continue
            s_err = spark_error(q)
            try:
                session.sql(q)._to_table()
                raise AssertionError(f"[ansi={ansi}] Goose succeeded: {q}")
            except AssertionError:
                raise
            except Exception as exc:
                g = runner.error(exc)
                g_err = {"condition": g["condition"], "sql_state": g["sql_state"],
                         "parameters": g["parameters"], "exception": g["exception"]}
            assert g_err == s_err, f"[ansi={ansi}] {q}:\n  goose={g_err}\n  spark={s_err}"
            checked += 1
    # Spark fails with `cond`; Connect refuses with `rid` rather than return a row.
    for q, ansi, tz, cond, rid in cases["refused"]:
        for conf in (spark.conf, session.conf):
            conf.set("spark.sql.ansi.enabled", str(ansi).lower())
            conf.set("spark.sql.session.timeZone", tz)
        assert spark_error(q)["condition"] == cond, f"[{tz}] Spark {q}: {spark_error(q)}"
        try:
            session.sql(q)._to_table()
            raise AssertionError(f"[{tz}] Goose succeeded: {q}")
        except AssertionError:
            raise
        except Exception as exc:
            assert f"[{rid}]" in str(exc), f"[{tz}] {q}: expected [{rid}], got {exc}"
        checked += 1
    # Spark returns `rows` under ANSI; Connect refuses.
    for conf in (spark.conf, session.conf):
        conf.set("spark.sql.ansi.enabled", "true")
        conf.set("spark.sql.session.timeZone", "UTC")
    for q, rows in cases["over_refused"]:
        got = [list(r) for r in spark.sql(q).collect()]
        assert got == json.loads(rows), f"Spark {q}: {got}"
        try:
            session.sql(q)._to_table()
            raise AssertionError(f"Goose succeeded: {q}")
        except AssertionError:
            raise
        except Exception as exc:
            assert "[U-constant-fold]" in str(exc), f"{q}: expected [U-constant-fold], got {exc}"
        checked += 1
finally:
    session.stop()
    spark.stop()
print("checked", checked)
"#;

    let golden_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/golden");
    let remote = format!("sc://127.0.0.1:{}", addr.port());
    let output = tokio::task::spawn_blocking(move || {
        Command::new(&python)
            .env("TZ", "UTC")
            .args(["-c", script, &remote, golden_dir.to_str().unwrap(), &cases])
            .output()
            .expect("spawn python")
    })
    .await
    .expect("join python");
    // The server task ends once the receiver sees the signal; a send error means it already ended.
    let _ = tx.send(());
    srv.await.expect("join server");
    assert!(
        output.status.success(),
        "PySpark random suite parity failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
