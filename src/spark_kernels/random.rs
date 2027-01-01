//! Vectorized Spark random number generator kernels using Spark's exact
//! `XORShiftRandom` (`scala.util.hashing.MurmurHash3.bytesHash` seed hashing
//! + Marsaglia xorshift64 + Java `Random` bit extraction & Box-Muller).
//!
//! - `spark.randn@1` (`randn([seed])`)

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, MutableBuffer, Vector};
use serde::{Deserialize, Serialize};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkRandnUdf))?;
    builder.register_scalar(Arc::new(SparkVolatileBarrierUdf))?;
    Ok(())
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

    #[inline]
    fn next_bits(&mut self, bits: u32) -> i32 {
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
                let mult = (-2.0 * s.ln() / s).sqrt();
                self.next_gaussian = v2 * mult;
                self.have_next_gaussian = true;
                return v1 * mult;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// spark.randn@1 (`randn([seed])`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeedPayload {
    pub seed: Option<i64>,
}

impl SeedPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize seed payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid seed payload: {e}"))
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
        _arg_types: &[DataType],
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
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
        let init = self.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as i64)
                .unwrap_or(0)
        });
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
// spark.volatile_barrier@1 — stateless Volatility::Volatile identity barrier
// ---------------------------------------------------------------------------
//
// Marks a Spark volatile `Project` (`materialize: true`) as volatile to
// GooseDB's optimizer (`project_exprs_non_volatile` in `push.rs:463` and
// `must_retain_expr` in `projection_pruning.rs:270`) without moving,
// duplicating, or reordering any RNG draw.

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BarrierPayload {
    pub nullable: bool,
}

impl BarrierPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize barrier payload: {e}"))
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|e| format!("invalid barrier payload: {e}"))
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
