//! E1 prototype: Spark-exact scalars through GooseDB's local scalar extension point.
//! Built only with `--features e1` against a locally patched GooseDB.
use std::sync::Arc;

use goose_dataframe::ScalarValue::{Float64, Int32, Int64, Null};
use goose_dataframe::{
    BoundUdf, DataType, Database, ScalarUdf, SelectivityVector, UdfArg, UdfError, UdfState, Vector, Volatility,
};

pub fn register(db: &Database) -> Result<(), String> {
    for udf in [Arc::new(Rand) as Arc<dyn ScalarUdf>, Arc::new(Ln)] {
        db.register_scalar_udf(udf).map_err(|e| format!("{e:?}"))?;
    }
    Ok(())
}

// Scala MurmurHash3.bytesHash, as used by XORShiftRandom.hashSeed.
fn bytes_hash(data: &[u8], seed: u32) -> u32 {
    let mix_last = |h: u32, k: u32| h ^ k.wrapping_mul(0xcc9e2d51).rotate_left(15).wrapping_mul(0x1b873593);
    let mut h = seed;
    let chunks = data.chunks_exact(4);
    let tail = chunks.remainder();
    for c in chunks {
        h = mix_last(h, u32::from_le_bytes(c.try_into().unwrap())).rotate_left(13).wrapping_mul(5).wrapping_add(0xe6546b64);
    }
    if !tail.is_empty() {
        let k = tail.iter().rev().fold(0u32, |k, &b| (k << 8) | b as u32);
        h = mix_last(h, k);
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^ (h >> 16)
}

/// org.apache.spark.util.random.XORShiftRandom.
pub struct XorShift(u64);

impl XorShift {
    pub fn new(init: i64) -> Self {
        let bytes = init.to_be_bytes();
        let low = bytes_hash(&bytes, 0x3c074a61);
        let high = bytes_hash(&bytes, low);
        Self(((high as u64) << 32) | low as u64)
    }
    fn next(&mut self, bits: u32) -> u64 {
        let mut s = self.0 ^ (self.0 << 21);
        s ^= s >> 35;
        s ^= s << 4;
        self.0 = s;
        s & ((1 << bits) - 1)
    }
    pub fn next_double(&mut self) -> f64 {
        ((self.next(26) << 27) + self.next(27)) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

fn active(a: Option<&SelectivityVector>, row: usize) -> bool {
    a.is_none_or(|a| a.is_selected(row))
}

/// spark_rand(seed): Rand(seed) with XORShiftRandom(seed + partitionIndex).
/// ponytail: partitionIndex is GooseDB's driver id; equal to Spark's only while
/// both run one partition (local[1], inputs within one morsel). See report.
struct Rand;
struct RandBound(i64);
struct RandState(XorShift);

impl ScalarUdf for Rand {
    fn name(&self) -> &str {
        "spark_rand"
    }
    fn arity(&self) -> (usize, Option<usize>) {
        (1, Some(1))
    }
    fn volatility(&self) -> Volatility {
        Volatility::Volatile
    }
    fn bind(&self, args: &[UdfArg]) -> Result<Arc<dyn BoundUdf>, UdfError> {
        match args[0].constant {
            Some(Int64(s)) => Ok(Arc::new(RandBound(s))),
            Some(Int32(s)) => Ok(Arc::new(RandBound(s as i64))),
            _ => Err(UdfError::TypeMismatch("spark_rand seed must be a constant integer".into())),
        }
    }
}

impl BoundUdf for RandBound {
    fn return_type(&self) -> DataType {
        DataType::Float64
    }
    fn never_fails(&self) -> bool {
        true
    }
    fn partition_state(&self, partition: usize) -> Box<dyn UdfState> {
        Box::new(RandState(XorShift::new(self.0.wrapping_add(partition as i64))))
    }
}

impl UdfState for RandState {
    fn invoke(&mut self, _: &[&Vector], a: Option<&SelectivityVector>, rows: usize) -> Result<Vector, UdfError> {
        // Only active rows advance the stream, as in Spark's per-row eval.
        let out: Vec<_> =
            (0..rows).map(|r| if active(a, r) { Float64(self.0.next_double()) } else { Null(DataType::Float64) }).collect();
        Vector::from_scalars(&DataType::Float64, &out).map_err(|e| UdfError::TypeMismatch(format!("{e:?}")))
    }
}

/// fdlibm e_log.c (__ieee754_log), which java.lang.StrictMath.log follows bit for bit.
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

/// spark_ln(x): java.lang.StrictMath.log.
struct Ln;

impl ScalarUdf for Ln {
    fn name(&self) -> &str {
        "spark_ln"
    }
    fn arity(&self) -> (usize, Option<usize>) {
        (1, Some(1))
    }
    fn volatility(&self) -> Volatility {
        Volatility::Immutable
    }
    fn bind(&self, args: &[UdfArg]) -> Result<Arc<dyn BoundUdf>, UdfError> {
        if args[0].data_type != DataType::Float64 {
            return Err(UdfError::TypeMismatch("spark_ln takes DOUBLE".into()));
        }
        Ok(Arc::new(Ln))
    }
}

impl BoundUdf for Ln {
    fn return_type(&self) -> DataType {
        DataType::Float64
    }
    fn never_fails(&self) -> bool {
        true
    }
    fn partition_state(&self, _: usize) -> Box<dyn UdfState> {
        Box::new(Ln)
    }
}

impl UdfState for Ln {
    fn invoke(&mut self, args: &[&Vector], a: Option<&SelectivityVector>, rows: usize) -> Result<Vector, UdfError> {
        let out: Vec<_> = (0..rows)
            .map(|r| match active(a, r).then(|| args[0].get_scalar(r)) {
                Some(Float64(x)) => Float64(fdlibm_log(x)),
                _ => Null(DataType::Float64),
            })
            .collect();
        Vector::from_scalars(&DataType::Float64, &out).map_err(|e| UdfError::TypeMismatch(format!("{e:?}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xorshift_matches_spark() {
        // Spark 4.3.0: SELECT rand(0) on one partition.
        assert_eq!(XorShift::new(0).next_double(), 0.7604953758285915);
        assert_eq!(fdlibm_log(3.0), 1.0986122886681096);
        assert_eq!(fdlibm_log(1.23), 0.2070141693843261);
    }

}
