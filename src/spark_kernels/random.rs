//! Vectorized Spark random number generator kernels using Spark's exact
//! `XORShiftRandom` (`scala.util.hashing.MurmurHash3.bytesHash` seed hashing
//! + Marsaglia xorshift64 + Java `Random` bit extraction & Box-Muller).
//!
//! - `spark.randn@1` (`randn([seed])`, legacy wire contract)
//! - `spark.random_stream@1` (`rand`, `randn`, `uniform`, `randstr`)

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, MutableBuffer, StringViewBuilder, Vector};
use serde::{Deserialize, Serialize};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkRandnUdf))?;
    builder.register_scalar(Arc::new(SparkRandomStreamUdf))?;
    builder.register_scalar(Arc::new(SparkVolatileBarrierUdf))?;
    Ok(())
}

/// Largest constant `randstr` length Connect admits. Spark allocates `byte[length]` per row.
pub const MAX_RANDSTR_LEN: u32 = 1 << 20;
const MAX_RANDSTR_ROW_BYTES: usize = 16 << 20;
const MAX_RANDSTR_BATCH_BYTES: usize = 64 << 20;
const MAX_RANDOM_PAYLOAD_BYTES: usize = 4096;

/// Per-driver entropy for an unseeded draw. The counter keeps two drivers that
/// start on the same clock tick on different streams.
fn entropy_seed() -> i64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // A clock before the epoch only loses the time component; the counter still separates streams.
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    (nanos ^ NEXT.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9e37_79b9_7f4a_7c15)) as i64
}

// ---------------------------------------------------------------------------
// Spark XORShiftRandom (bit-exact parity with org.apache.spark.util.random.XORShiftRandom)
// ---------------------------------------------------------------------------

#[inline]
fn murmur3_mix(mut h: u32, mut k: u32) -> u32 {
    k = k.wrapping_mul(0xcc9e_2d51);
    k = k.rotate_left(15);
    k = k.wrapping_mul(0x1b87_3593);
    h ^= k;
    h = h.rotate_left(13);
    h = h.wrapping_mul(5).wrapping_add(0xe654_6b64);
    h
}

#[inline]
fn murmur3_bytes_hash(data: &[u8; 8], seed: u32) -> u32 {
    let mut h = seed;
    let k0 = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    h = murmur3_mix(h, k0);
    let k1 = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
    h = murmur3_mix(h, k1);
    h ^= 8;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

fn hash_seed(seed: i64) -> u64 {
    let bytes = seed.to_be_bytes();
    let low = murmur3_bytes_hash(&bytes, 0x3c07_4a61);
    let high = murmur3_bytes_hash(&bytes, low);
    ((high as u64) << 32) | (low as u64)
}

pub struct SparkXorShiftRandom {
    seed: u64,
    have_next_gaussian: bool,
    next_gaussian: f64,
}

impl SparkXorShiftRandom {
    pub fn new(init: i64) -> Self {
        Self {
            seed: hash_seed(init),
            have_next_gaussian: false,
            next_gaussian: 0.0,
        }
    }

    /// Java `Random.next(bits)`; `next_bits(32)` is `nextInt()`.
    #[inline]
    pub fn next_bits(&mut self, bits: u32) -> i32 {
        let mut s = self.seed;
        s ^= s << 21;
        s ^= s >> 35;
        s ^= s << 4;
        self.seed = s;
        let mask = if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 };
        (s & mask) as i32
    }

    #[inline]
    pub fn next_double(&mut self) -> f64 {
        let hi = (self.next_bits(26) as i64) << 27;
        let lo = self.next_bits(27) as i64;
        ((hi + lo) as f64) / ((1u64 << 53) as f64)
    }

    pub fn next_gaussian(&mut self) -> f64 {
        if self.have_next_gaussian {
            self.have_next_gaussian = false;
            return self.next_gaussian;
        }
        loop {
            let v1 = 2.0 * self.next_double() - 1.0;
            let v2 = 2.0 * self.next_double() - 1.0;
            let s = v1 * v1 + v2 * v2;
            if s < 1.0 && s != 0.0 {
                // `StrictMath.sqrt` is IEEE correctly rounded like `f64::sqrt`.
                let mult = (-2.0 * fdlibm_log(s) / s).sqrt();
                self.next_gaussian = v2 * mult;
                self.have_next_gaussian = true;
                return v1 * mult;
            }
        }
    }

    /// `ExpressionImplUtils.randStr`: one `nextInt()` per character, `Math.abs(v % 62)`.
    fn push_randstr(&mut self, length: usize, out: &mut Vec<u8>) {
        const ABC: &[u8; 62] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
        for _ in 0..length {
            out.push(ABC[(self.next_bits(32) % 62).unsigned_abs() as usize]);
        }
    }
}

/// fdlibm e_log.c (`__ieee754_log`), which `java.lang.StrictMath.log` follows bit for bit.
/// The libm crate's log is musl's table-driven rewrite and differs (ln(1.23)).
pub fn fdlibm_log(mut x: f64) -> f64 {
    const LN2_HI: f64 = 6.93147180369123816490e-01;
    const LN2_LO: f64 = 1.90821492927058770002e-10;
    const TWO54: f64 = 1.80143985094819840000e+16;
    const LG: [f64; 7] = [
        6.666666666666735130e-01,
        3.999999999940941908e-01,
        2.857142874366239149e-01,
        2.222219843214978396e-01,
        1.818357216161805012e-01,
        1.531383769920937332e-01,
        1.479819860511658591e-01,
    ];
    let hi = |x: f64| (x.to_bits() >> 32) as i32;
    let mut hx = hi(x);
    let lx = x.to_bits() as u32;
    let mut k = 0i32;
    if hx < 0x00100000 {
        if ((hx & 0x7fffffff) as u32 | lx) == 0 {
            return f64::NEG_INFINITY;
        }
        if hx < 0 {
            return f64::NAN;
        }
        k -= 54;
        x *= TWO54;
        hx = hi(x);
    }
    if hx >= 0x7ff00000 {
        return x + x;
    }
    k += (hx >> 20) - 1023;
    hx &= 0x000fffff;
    let i = (hx + 0x95f64) & 0x100000;
    x = f64::from_bits(((hx | (i ^ 0x3ff00000)) as u64) << 32 | (x.to_bits() & 0xffff_ffff));
    k += i >> 20;
    let f = x - 1.0;
    let dk = k as f64;
    if (0x000fffff & (2 + hx)) < 3 {
        if f == 0.0 {
            return if k == 0 { 0.0 } else { dk * LN2_HI + dk * LN2_LO };
        }
        let r = f * f * (0.5 - 0.33333333333333333 * f);
        return if k == 0 { f - r } else { dk * LN2_HI - ((r - dk * LN2_LO) - f) };
    }
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (LG[1] + w * (LG[3] + w * LG[5]));
    let t2 = z * (LG[0] + w * (LG[2] + w * (LG[4] + w * LG[6])));
    let r = t2 + t1;
    if ((hx - 0x6147a) | (0x6b851 - hx)) > 0 {
        let hfsq = 0.5 * f * f;
        if k == 0 { f - (hfsq - s * (hfsq + r)) } else { dk * LN2_HI - ((hfsq - (s * (hfsq + r) + dk * LN2_LO)) - f) }
    } else if k == 0 {
        f - s * (f - r)
    } else {
        dk * LN2_HI - ((s * (f - r) - dk * LN2_LO) - f)
    }
}

// ---------------------------------------------------------------------------
// spark.randn@1 (`randn([seed])`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedPayload {
    /// Required: `{}` is not an unseeded draw.
    #[serde(deserialize_with = "Option::deserialize")]
    pub seed: Option<i64>,
}

impl SeedPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize seed payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        decode_objects(bytes).map_err(|e| format!("invalid seed payload: {e}"))
    }
}

/// Decodes a JSON object payload that has no arrays and no repeated key at any depth. Serde's
/// derived visitors also accept a struct, or an internally tagged enum, as a positional array,
/// and `serde_json::Value` keeps only the last of repeated keys.
fn decode_objects<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    let Strict { object } = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
    if !object {
        return Err("expected a JSON object".into());
    }
    serde_json::from_slice(bytes).map_err(|e| e.to_string())
}

/// A JSON scalar, or an object of such values with distinct keys.
struct Strict {
    object: bool,
}

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Strict;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON scalar or object")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, _: A) -> Result<Strict, A::Error> {
                Err(serde::de::Error::custom("array (positional form)"))
            }
            fn visit_bool<E>(self, _: bool) -> Result<Strict, E> {
                Ok(Strict { object: false })
            }
            fn visit_i64<E>(self, _: i64) -> Result<Strict, E> {
                Ok(Strict { object: false })
            }
            fn visit_u64<E>(self, _: u64) -> Result<Strict, E> {
                Ok(Strict { object: false })
            }
            fn visit_f64<E>(self, _: f64) -> Result<Strict, E> {
                Ok(Strict { object: false })
            }
            fn visit_str<E>(self, _: &str) -> Result<Strict, E> {
                Ok(Strict { object: false })
            }
            fn visit_unit<E>(self) -> Result<Strict, E> {
                Ok(Strict { object: false })
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Strict, A::Error> {
                let mut keys = std::collections::HashSet::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !keys.insert(key.clone()) {
                        return Err(serde::de::Error::custom(format!("repeated key `{key}`")));
                    }
                    map.next_value::<Strict>()?;
                }
                Ok(Strict { object: true })
            }
        }
        d.deserialize_any(Visitor)
    }
}

struct SparkRandnUdf;

impl ScalarUdf for SparkRandnUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "randn", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if !req.argument_types.is_empty() {
            return Err(UdfValueError::InvalidArgument("randn expects 0 runtime args".into()).into());
        }
        Ok(ResolvedSignature { argument_types: Vec::new() })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if !arg_types.is_empty() {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "randn expects 0 arguments".into(),
            )));
        }
        let cfg = SeedPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: DataType::Float64,
                volatility: Volatility::Volatile,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(SparkRandnBound { seed: cfg.seed }),
        ))
    }
}

struct SparkRandnBound {
    seed: Option<i64>,
}

impl BoundUdf for SparkRandnBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        let init = self.seed.unwrap_or_else(entropy_seed);
        Ok(Box::new(SparkRandnState { rng: SparkXorShiftRandom::new(init) }))
    }
}

struct SparkRandnState {
    rng: SparkXorShiftRandom,
}

impl UdfState for SparkRandnState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = MutableBuffer::<f64>::with_capacity(n);
        for _ in 0..n {
            out.push(self.rng.next_gaussian());
        }
        Ok(Vector::Flat(FlatVector::Float64 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.random_stream@1 (`rand`, `randn`, `uniform`, `randstr`)
// ---------------------------------------------------------------------------
//
// Every draw owns one `XORShiftRandom(seed + partitionIndex)` stream per driver, advanced
// row by row exactly as Spark's per-partition `initialize(partitionIndex)` + `eval`.

/// One stream per occurrence. `seed: None` draws per-driver entropy (Spark's hidden
/// `ResolveRandomSeed` seed is also unobservable).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RandomPayload {
    /// Required, so a truncated payload never turns a seeded draw into an unseeded one.
    #[serde(deserialize_with = "Option::deserialize")]
    pub seed: Option<i64>,
    pub layout: Layout,
    pub draw: Draw,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Layout {
    /// `seed + DriverContext::partition_index()`.
    Driver {},
    /// The draw sits on a provably single-row source (`OneRowRelation`, one-row `VALUES`, or a
    /// global aggregate's row followed only by projections and filters), which Spark always
    /// evaluates in partition 0. More than one row is a contract violation.
    SingleRow {},
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Draw {
    Rand {},
    Randn {},
    RandStr { length: u32 },
    Uniform { min: Number, max: Number, ansi: bool },
}

/// A constant `uniform` endpoint with its Spark type.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", deny_unknown_fields)]
pub enum Number {
    I8 { v: i8 },
    I16 { v: i16 },
    I32 { v: i32 },
    I64 { v: i64 },
    F32 { bits: u32 },
    F64 { bits: u64 },
    Decimal { unscaled: String, precision: u8, scale: i8 },
}

impl RandomPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize random payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_RANDOM_PAYLOAD_BYTES {
            return Err(format!("random payload exceeds {MAX_RANDOM_PAYLOAD_BYTES} bytes"));
        }
        decode_objects(bytes).map_err(|e| format!("invalid random payload: {e}"))
    }

    /// Validates the payload and derives the Spark result type.
    pub fn return_type(&self) -> Result<DataType, String> {
        match &self.draw {
            Draw::Rand {} | Draw::Randn {} => Ok(DataType::Float64),
            Draw::RandStr { length } if *length <= MAX_RANDSTR_LEN => Ok(DataType::Utf8),
            Draw::RandStr { length } => Err(format!("randstr length {length} exceeds {MAX_RANDSTR_LEN}")),
            Draw::Uniform { min, max, ansi } => {
                let ty = uniform_type(min, max)?;
                let (a, b) = (min.to_f64()?, max.to_f64()?);
                uniform_range_proof(a, b, &ty, *ansi)?;
                Ok(ty)
            }
        }
    }
}

const MAX_DECIMAL_PRECISION: u8 = 38;

impl Number {
    fn integral_rank(&self) -> Option<u8> {
        match self {
            Number::I8 { .. } => Some(0),
            Number::I16 { .. } => Some(1),
            Number::I32 { .. } => Some(2),
            Number::I64 { .. } => Some(3),
            _ => None,
        }
    }

    /// Spark `Cast(x, DoubleType)`: exact for integrals up to 2^53, round-to-nearest otherwise;
    /// `Decimal.toDouble` is `BigDecimal.doubleValue` (correctly rounded).
    pub fn to_f64(&self) -> Result<f64, String> {
        Ok(match self {
            Number::I8 { v } => f64::from(*v),
            Number::I16 { v } => f64::from(*v),
            Number::I32 { v } => f64::from(*v),
            Number::I64 { v } => *v as f64,
            Number::F32 { bits } => f64::from(f32::from_bits(*bits)),
            Number::F64 { bits } => f64::from_bits(*bits),
            Number::Decimal { unscaled, precision, scale } => {
                let value = parse_canonical_unscaled(unscaled)?;
                if *precision == 0 || *precision > MAX_DECIMAL_PRECISION || *scale < 0 || *scale as u8 > *precision {
                    return Err(format!("invalid decimal({precision},{scale})"));
                }
                if value.unsigned_abs() >= 10u128.pow(u32::from(*precision)) {
                    return Err(format!("unscaled {value} exceeds decimal({precision},{scale})"));
                }
                format!("{value}e-{scale}")
                    .parse::<f64>()
                    .map_err(|e| format!("decimal to double: {e}"))?
            }
        })
    }
}

fn parse_canonical_unscaled(s: &str) -> Result<i128, String> {
    let value: i128 = s.parse().map_err(|_| format!("invalid unscaled decimal {s:?}"))?;
    if value.to_string() != s {
        return Err(format!("non-canonical unscaled decimal {s:?}"));
    }
    Ok(value)
}

/// `Uniform.dataType` (`randomExpressions.scala`): wider integral, then DOUBLE, then FLOAT,
/// then `lhs.isWiderThan(rhs) ? lhs : rhs` for two decimals, else the decimal side.
pub fn uniform_type(min: &Number, max: &Number) -> Result<DataType, String> {
    if let (Some(x), Some(y)) = (min.integral_rank(), max.integral_rank()) {
        return Ok([DataType::Int8, DataType::Int16, DataType::Int32, DataType::Int64][usize::from(x.max(y))].clone());
    }
    Ok(match (min, max) {
        (Number::F64 { .. }, _) | (_, Number::F64 { .. }) => DataType::Float64,
        (Number::F32 { .. }, _) | (_, Number::F32 { .. }) => DataType::Float32,
        (Number::Decimal { precision: p1, scale: s1, .. }, Number::Decimal { precision: p2, scale: s2, .. }) => {
            let wider = i16::from(*p1) - i16::from(*s1) >= i16::from(*p2) - i16::from(*s2) && s1 >= s2;
            let (p, s) = if wider { (*p1, *s1) } else { (*p2, *s2) };
            DataType::Decimal(p, s)
        }
        (Number::Decimal { precision, scale, .. }, _) | (_, Number::Decimal { precision, scale, .. }) => {
            DataType::Decimal(*precision, *scale)
        }
        _ => return Err("uniform endpoints must be numeric".into()),
    })
}

/// A `uniform` result cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UniformValue {
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    F32(f32),
    F64(f64),
    Decimal(i128),
}

/// Spark's outer `Cast(DOUBLE, dataType)` of `uniform`. `None` is a value Spark does not
/// return as a number (ANSI overflow error, or NULL from a decimal overflow / non-finite input).
pub fn uniform_cast(x: f64, ty: &DataType, ansi: bool) -> Option<UniformValue> {
    // `CastUtils.doubleTo*Exact` / `DoubleExactNumeric.to*`: floor/ceil bounds, then truncate.
    let exact = |min: f64, max: f64| x.floor() <= max && x.ceil() >= min;
    Some(match ty {
        DataType::Float64 => UniformValue::F64(x),
        DataType::Float32 => UniformValue::F32(x as f32),
        DataType::Int8 if ansi => UniformValue::I8(exact(-128.0, 127.0).then_some(x as i8)?),
        DataType::Int16 if ansi => UniformValue::I16(exact(-32768.0, 32767.0).then_some(x as i16)?),
        DataType::Int32 if ansi => {
            UniformValue::I32(exact(f64::from(i32::MIN), f64::from(i32::MAX)).then_some(x as i32)?)
        }
        // `Long.MaxValue` widens to 2^63, so 2^63 passes and saturates like Java's `(long)`.
        DataType::Int64 if ansi => UniformValue::I64(exact(i64::MIN as f64, i64::MAX as f64).then_some(x as i64)?),
        // Legacy: Java `(int)`/`(long)` saturate (NaN -> 0); byte/short narrow through int.
        DataType::Int8 => UniformValue::I8((x as i32) as i8),
        DataType::Int16 => UniformValue::I16((x as i32) as i16),
        DataType::Int32 => UniformValue::I32(x as i32),
        DataType::Int64 => UniformValue::I64(x as i64),
        DataType::Decimal(p, s) => UniformValue::Decimal(super::math::f64_to_decimal_half_up(x, *p, *s)?),
        _ => return None,
    })
}

/// Largest `nextDouble()` value, `(2^53 - 1) / 2^53`.
const MAX_UNIT: f64 = 1.0 - f64::EPSILON / 2.0;

/// `uniform` computes `x(u) = a + (b - a) * u` in IEEE double order. `x` is monotone in
/// `u` (IEEE rounding is monotone), and every cast target's admissible set is an interval
/// (the decimal map `Double.toString` + HALF_UP is monotone too), so the two extreme draws
/// `u = 0` and `u = MAX_UNIT` prove every row converts.
pub fn uniform_range_proof(a: f64, b: f64, ty: &DataType, ansi: bool) -> Result<(), String> {
    if *ty == DataType::Float64 {
        return Ok(());
    }
    let d = b - a;
    for u in [0.0, MAX_UNIT] {
        let x = a + d * u;
        if uniform_cast(x, ty, ansi).is_none() {
            return Err(format!("uniform({a}, {b}) draw {x} does not convert to {ty:?}"));
        }
    }
    Ok(())
}

struct SparkRandomStreamUdf;

impl ScalarUdf for SparkRandomStreamUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "random_stream", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if !req.argument_types.is_empty() {
            return Err(UdfValueError::InvalidArgument("random_stream expects 0 runtime args".into()).into());
        }
        Ok(ResolvedSignature { argument_types: Vec::new() })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
            "random_stream is only constructed from a lowered payload".into(),
        )))
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let invalid = |e: String| UdfError::Fatal(UdfFatalError::InvalidPayload(e));
        if !arg_types.is_empty() {
            return Err(invalid("random_stream expects 0 arguments".into()));
        }
        let cfg = RandomPayload::decode(payload).map_err(invalid)?;
        let return_type = cfg.return_type().map_err(invalid)?;
        let draw = match &cfg.draw {
            Draw::Rand {} => BoundDraw::Rand,
            Draw::Randn {} => BoundDraw::Randn,
            Draw::RandStr { length } => BoundDraw::RandStr(*length as usize),
            Draw::Uniform { min, max, ansi } => {
                let a = min.to_f64().map_err(invalid)?;
                let b = max.to_f64().map_err(invalid)?;
                BoundDraw::Uniform { a, d: b - a, ty: return_type.clone(), ansi: *ansi }
            }
        };
        Ok((
            UdfFacts {
                return_type,
                volatility: Volatility::Volatile,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(SparkRandomStreamBound {
                seed: cfg.seed,
                single_row: cfg.layout == Layout::SingleRow {},
                draw,
            }),
        ))
    }
}

#[derive(Clone)]
enum BoundDraw {
    Rand,
    Randn,
    RandStr(usize),
    Uniform { a: f64, d: f64, ty: DataType, ansi: bool },
}

struct SparkRandomStreamBound {
    seed: Option<i64>,
    single_row: bool,
    draw: BoundDraw,
}

impl BoundUdf for SparkRandomStreamBound {
    fn create_state(&self, ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        let partition = if self.single_row { 0 } else { ctx.partition_index() };
        // Spark adds an `Int` partition index to the `Long` seed with JVM wrap-around.
        let init = self.seed.unwrap_or_else(entropy_seed).wrapping_add(partition as i64);
        Ok(Box::new(SparkRandomStreamState {
            rng: SparkXorShiftRandom::new(init),
            draw: self.draw.clone(),
            single_row: self.single_row,
            rows: 0,
        }))
    }
}

struct SparkRandomStreamState {
    rng: SparkXorShiftRandom,
    draw: BoundDraw,
    single_row: bool,
    rows: u64,
}

impl UdfState for SparkRandomStreamState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        self.rows = self.rows.saturating_add(n as u64);
        if self.single_row && self.rows > 1 {
            return Err(UdfError::Fatal(UdfFatalError::ContractViolation(format!(
                "single-row random stream received {} rows",
                self.rows
            ))));
        }
        let rng = &mut self.rng;
        let flat = match &self.draw {
            BoundDraw::Rand => {
                let mut out = MutableBuffer::<f64>::with_capacity(n);
                (0..n).for_each(|_| out.push(rng.next_double()));
                FlatVector::Float64 { values: out.freeze(), nulls: None }
            }
            BoundDraw::Randn => {
                let mut out = MutableBuffer::<f64>::with_capacity(n);
                (0..n).for_each(|_| out.push(rng.next_gaussian()));
                FlatVector::Float64 { values: out.freeze(), nulls: None }
            }
            BoundDraw::RandStr(length) => randstr_batch(rng, *length, n, ctx)?,
            BoundDraw::Uniform { a, d, ty, ansi } => uniform_batch(rng, *a, *d, ty, *ansi, n)?,
        };
        Ok(Vector::Flat(flat))
    }
}

fn randstr_batch(
    rng: &mut SparkXorShiftRandom,
    length: usize,
    n: usize,
    ctx: &EvalContext<'_>,
) -> Result<FlatVector, UdfError> {
    let exhausted = |what: &str| {
        UdfError::Fatal(UdfFatalError::ResourceExhausted(format!(
            "randstr({length}) over {n} rows exceeds the {what} output budget"
        )))
    };
    if length > MAX_RANDSTR_ROW_BYTES {
        return Err(exhausted("16 MiB per-row"));
    }
    if length.checked_mul(n).is_none_or(|total| total > MAX_RANDSTR_BATCH_BYTES) {
        return Err(exhausted("64 MiB per-batch"));
    }
    let mut row = Vec::new();
    row.try_reserve_exact(length).map_err(|_| exhausted("allocatable"))?;
    // The rows are ASCII and at most 16 MiB, so a builder failure is an allocation or
    // evaluation memory-limit failure.
    let mut out = StringViewBuilder::try_with_capacity(n)
        .map_err(|e| UdfError::Fatal(UdfFatalError::ResourceExhausted(e.to_string())))?;
    for i in 0..n {
        if i % 1024 == 0 && ctx.is_cancelled() {
            return Err(UdfError::Fatal(UdfFatalError::Cancelled("randstr cancelled".into())));
        }
        row.clear();
        rng.push_randstr(length, &mut row);
        // The alphabet is ASCII, so the bytes are always valid UTF-8.
        let s = std::str::from_utf8(&row)
            .map_err(|e| UdfError::Fatal(UdfFatalError::ContractViolation(format!("randstr utf8: {e}"))))?;
        out.try_append_str(s).map_err(|e| UdfError::Fatal(UdfFatalError::ResourceExhausted(e.to_string())))?;
    }
    Ok(out.finish())
}

fn uniform_batch(
    rng: &mut SparkXorShiftRandom,
    a: f64,
    d: f64,
    ty: &DataType,
    ansi: bool,
    n: usize,
) -> Result<FlatVector, UdfError> {
    macro_rules! fill {
        ($t:ty, $variant:ident, $flat:ident $(, $extra:ident : $val:expr)*) => {{
            let mut out = MutableBuffer::<$t>::with_capacity(n);
            for _ in 0..n {
                // Spark order: `Add(min, Multiply(Subtract(max, min), Rand))`, no FMA.
                let x = a + d * rng.next_double();
                match uniform_cast(x, ty, ansi) {
                    Some(UniformValue::$variant(v)) => out.push(v),
                    other => {
                        return Err(UdfError::Fatal(UdfFatalError::ContractViolation(format!(
                            "uniform draw {x} produced {other:?} for {ty:?} despite the range proof"
                        ))));
                    }
                }
            }
            FlatVector::$flat { values: out.freeze(), $($extra: $val,)* nulls: None }
        }};
    }
    Ok(match ty {
        DataType::Int8 => fill!(i8, I8, Int8),
        DataType::Int16 => fill!(i16, I16, Int16),
        DataType::Int32 => fill!(i32, I32, Int32),
        DataType::Int64 => fill!(i64, I64, Int64),
        DataType::Float32 => fill!(f32, F32, Float32),
        DataType::Float64 => fill!(f64, F64, Float64),
        DataType::Decimal(p, s) => fill!(i128, Decimal, Decimal128, precision: *p, scale: *s),
        other => {
            return Err(UdfError::Fatal(UdfFatalError::ContractViolation(format!(
                "uniform result type {other:?}"
            ))));
        }
    })
}

// ---------------------------------------------------------------------------
// spark.volatile_barrier@1 — stateless Volatility::Volatile identity barrier
// ---------------------------------------------------------------------------
//
// Marks a Spark volatile `Project` (`materialize: true`) as volatile to
// GooseDB's optimizer (`project_exprs_non_volatile` in `push.rs:463` and
// `must_retain_expr` in `projection_pruning.rs:270`) without moving,
// duplicating, or reordering any RNG draw.

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BarrierPayload {
    pub nullable: bool,
}

impl BarrierPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize barrier payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        decode_objects(bytes).map_err(|e| format!("invalid barrier payload: {e}"))
    }
}

struct SparkVolatileBarrierUdf;

impl ScalarUdf for SparkVolatileBarrierUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "volatile_barrier", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 1 {
            return Err(UdfValueError::InvalidArgument(
                "volatile_barrier expects 1 runtime arg".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: req.argument_types.to_vec(),
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types.len() != 1 {
            return Err(UdfError::Fatal(UdfFatalError::InvalidPayload(
                "volatile_barrier expects 1 argument".into(),
            )));
        }
        let cfg = BarrierPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        Ok((
            UdfFacts {
                return_type: arg_types[0].clone(),
                volatility: Volatility::Volatile,
                fallibility: Fallibility::Infallible,
                nullable: cfg.nullable,
                null_handling: NullHandling::CalledOnNullInput,
            },
            Arc::new(SparkVolatileBarrierBound),
        ))
    }
}

struct SparkVolatileBarrierBound;

impl BoundUdf for SparkVolatileBarrierBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkVolatileBarrierState))
    }
}

struct SparkVolatileBarrierState;

impl UdfState for SparkVolatileBarrierState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        Ok(batch.args()[0].clone())
    }
}
