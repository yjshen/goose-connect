//! Vectorized Spark 4.3.0 float-vector similarity, distance, norm, and normalization kernels:
//! - `spark.vector_norm@1` (`vector_norm(array<float>[, degree]) -> float`)
//! - `spark.vector_normalize@1` (`vector_normalize(array<float>[, degree]) -> array<float>`)
//! - `spark.vector_cosine_similarity@1` (`vector_cosine_similarity(array<float>, array<float>) -> float`)
//! - `spark.vector_inner_product@1` (`vector_inner_product(array<float>, array<float>) -> float`)
//! - `spark.vector_l2_distance@1` (`vector_l2_distance(array<float>, array<float>) -> float`)
//!
//! Matches Spark 4.3.0 `VectorFunctionImplUtils.java`: all intermediate accumulations
//! use `f64` precision to avoid premature single-precision overflow/underflow, NULL
//! vector elements produce NULL outputs, dimension mismatches raise
//! `VECTOR_DIMENSION_MISMATCH`, and unsupported norm degrees raise
//! `INVALID_VECTOR_NORM_DEGREE`.

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_variant::{VariantBuilder, VariantRef};
use goose_vector::{FlatVector, MutableBitmap, MutableBuffer, VariantVectorBuilder, Vector};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::complex::float32_name;
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkVectorNormUdf))?;
    builder.register_scalar(Arc::new(SparkVectorNormalizeUdf))?;
    builder.register_scalar(Arc::new(SparkVectorCosineSimilarityUdf))?;
    builder.register_scalar(Arc::new(SparkVectorInnerProductUdf))?;
    builder.register_scalar(Arc::new(SparkVectorL2DistanceUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn spark_user_error(
    condition: &'static str,
    kind: SparkExceptionKind,
    args: Vec<String>,
) -> UdfValueError {
    let spark = SparkErrorSite::new(condition, kind).error(args);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: spark.condition.into_owned(),
            sqlstate: spark.sql_state.map(std::borrow::Cow::into_owned),
            exception_kind: Some(kind.wire_name().into()),
            parameters: spark.params.into_iter().map(|(k, v)| (k.into_owned(), v)).collect(),
        },
    }
}

fn refusal_error(id: &'static str, msg: &str) -> UdfValueError {
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: format!("UNIMPLEMENTED [{id}]: {msg}"),
        detail: UserErrorDetail {
            error_class: id.into(),
            sqlstate: None,
            exception_kind: None,
            parameters: vec![],
        },
    }
}

fn invalid_degree_error(func_name: &str, degree: f32) -> UdfValueError {
    spark_user_error(
        "INVALID_VECTOR_NORM_DEGREE",
        SparkExceptionKind::Runtime,
        vec![format!("`{func_name}`"), float32_name(degree)],
    )
}

fn dimension_mismatch_error(func_name: &str, left_dim: usize, right_dim: usize) -> UdfValueError {
    spark_user_error(
        "VECTOR_DIMENSION_MISMATCH",
        SparkExceptionKind::Runtime,
        vec![
            format!("`{func_name}`"),
            left_dim.to_string(),
            right_dim.to_string(),
        ],
    )
}

const MAX_VECTOR_ROW_BYTES: usize = 16 * 1024 * 1024;
const MAX_VECTOR_BATCH_BYTES: usize = 64 * 1024 * 1024;

#[inline]
fn chunk8_sum(t: [f64; 8]) -> f64 {
    ((((((t[0] + t[1]) + t[2]) + t[3]) + t[4]) + t[5]) + t[6]) + t[7]
}

/// Extracts a `VariantRef::Array` of `Float` elements into `out`.
/// Returns `Ok(false)` if any element is `VariantRef::JsonNull` (NULL element -> NULL result).
fn extract_float_array(
    var: VariantRef<'_>,
    out: &mut Vec<f32>,
    ctx_name: &str,
) -> Result<bool, UdfError> {
    let VariantRef::Array(arr) = var else {
        return Err(
            UdfFatalError::ContractViolation(format!("{ctx_name} expected Variant::Array")).into(),
        );
    };
    out.clear();
    let len = arr.len();
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| UdfFatalError::ResourceExhausted(format!("{ctx_name} vector length overflow")))?;
    if bytes > MAX_VECTOR_ROW_BYTES {
        return Err(UdfFatalError::ResourceExhausted(format!(
            "{ctx_name} input vector exceeds per-row memory budget"
        ))
        .into());
    }
    out.try_reserve(len).map_err(|e| {
        UdfFatalError::ResourceExhausted(format!("{ctx_name} buffer allocation failed: {e}"))
    })?;
    for i in 0..len {
        let elem = arr.get_checked(i).map_err(|e| {
            UdfFatalError::ContractViolation(format!("{ctx_name} corrupt array elem {i}: {e}"))
        })?;
        match elem {
            VariantRef::JsonNull => return Ok(false),
            VariantRef::Float(x) => out.push(x as f32),
            _ => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "{ctx_name} expected Float element at {i}"
                ))
                .into());
            }
        }
    }
    Ok(true)
}

/// Returns the length of a `VariantRef::Array` without unpacking elements.
fn array_len(var: VariantRef<'_>, ctx_name: &str) -> Result<usize, UdfError> {
    let VariantRef::Array(arr) = var else {
        return Err(
            UdfFatalError::ContractViolation(format!("{ctx_name} expected Variant::Array")).into(),
        );
    };
    Ok(arr.len())
}

/// Computes the Lp norm of `elems` in `f64` precision matching Spark 4.3.0
/// `VectorFunctionImplUtils.vectorNormAsDouble`.
/// Validates `degree` before inspecting elements (matching Spark's exact dispatch order).
fn compute_norm_f64(
    var: VariantRef<'_>,
    degree: f32,
    func_name: &str,
    buf: &mut Vec<f32>,
) -> Result<Option<f64>, UdfError> {
    #[derive(Clone, Copy)]
    enum Degree {
        L1,
        L2,
        Inf,
    }
    let kind = if degree == 1.0_f32 {
        Degree::L1
    } else if degree == 2.0_f32 {
        Degree::L2
    } else if degree == f32::INFINITY {
        Degree::Inf
    } else {
        return Err(invalid_degree_error(func_name, degree).into());
    };

    if !extract_float_array(var, buf, func_name)? {
        return Ok(None);
    }
    if buf.is_empty() {
        return Ok(Some(0.0_f64));
    }

    let norm = match kind {
        Degree::L1 => {
            // Exact 8-element chunked accumulation matching VectorFunctionImplUtils.vectorL1Norm.
            let mut sum = 0.0_f64;
            let mut chunks = buf.chunks_exact(8);
            for c in &mut chunks {
                sum += chunk8_sum([
                    f64::from(c[0]).abs(),
                    f64::from(c[1]).abs(),
                    f64::from(c[2]).abs(),
                    f64::from(c[3]).abs(),
                    f64::from(c[4]).abs(),
                    f64::from(c[5]).abs(),
                    f64::from(c[6]).abs(),
                    f64::from(c[7]).abs(),
                ]);
            }
            for &x in chunks.remainder() {
                sum += f64::from(x).abs();
            }
            sum
        }
        Degree::L2 => {
            // Exact 8-element chunked accumulation matching VectorFunctionImplUtils.vectorL2Norm.
            let mut sum_sq = 0.0_f64;
            let mut chunks = buf.chunks_exact(8);
            for c in &mut chunks {
                let d0 = f64::from(c[0]);
                let d1 = f64::from(c[1]);
                let d2 = f64::from(c[2]);
                let d3 = f64::from(c[3]);
                let d4 = f64::from(c[4]);
                let d5 = f64::from(c[5]);
                let d6 = f64::from(c[6]);
                let d7 = f64::from(c[7]);
                sum_sq += chunk8_sum([
                    d0 * d0,
                    d1 * d1,
                    d2 * d2,
                    d3 * d3,
                    d4 * d4,
                    d5 * d5,
                    d6 * d6,
                    d7 * d7,
                ]);
            }
            for &x in chunks.remainder() {
                let d = f64::from(x);
                sum_sq += d * d;
            }
            sum_sq.sqrt()
        }
        Degree::Inf => {
            // Match Java Math.max(maxAbs, Math.abs((double) x)): NaN MUST propagate
            // (unlike Rust's f64::max which ignores NaN).
            let mut max_abs = 0.0_f64;
            for &x in buf.iter() {
                let a = f64::from(x).abs();
                if a.is_nan() || max_abs.is_nan() {
                    max_abs = f64::NAN;
                } else if a > max_abs {
                    max_abs = a;
                }
            }
            max_abs
        }
    };
    Ok(Some(norm))
}

// ---------------------------------------------------------------------------
// 1. spark.vector_norm@1
// ---------------------------------------------------------------------------

struct SparkVectorNormUdf;

impl ScalarUdf for SparkVectorNormUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "vector_norm", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(
                UdfValueError::InvalidArgument("vector_norm expects 2 args".into()).into(),
            );
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Variant, DataType::Float32],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Variant, DataType::Float32] {
            return Err(UdfFatalError::InvalidPayload(
                "vector_norm expects (Variant, Float32)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Float32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkVectorNormBound),
        ))
    }
}

struct SparkVectorNormBound;
impl BoundUdf for SparkVectorNormBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkVectorNormState { buf: Vec::new() }))
    }
}
struct SparkVectorNormState {
    buf: Vec<f32>,
}
impl UdfState for SparkVectorNormState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec_arg = &batch.args()[0];
        let Vector::Flat(FlatVector::Float32 { values: degs, nulls: deg_nulls }) = &batch.args()[1]
        else {
            return Err(
                UdfFatalError::ContractViolation("vector_norm expected Float32 degree".into())
                    .into(),
            );
        };

        let mut out = MutableBuffer::<f32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;
        for i in 0..n {
            if deg_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.push(0.0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }
            let Some(var) = vec_arg.variant_at(i) else {
                out.push(0.0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            match compute_norm_f64(var, degs[i], "vector_norm", &mut self.buf)? {
                Some(norm) => out.push(norm as f32),
                None => {
                    out.push(0.0);
                    nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                }
            }
        }
        Ok(Vector::Flat(FlatVector::Float32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// 2. spark.vector_normalize@1
// ---------------------------------------------------------------------------

struct SparkVectorNormalizeUdf;

impl ScalarUdf for SparkVectorNormalizeUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "vector_normalize", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(
                UdfValueError::InvalidArgument("vector_normalize expects 2 args".into()).into(),
            );
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Variant, DataType::Float32],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Variant, DataType::Float32] {
            return Err(UdfFatalError::InvalidPayload(
                "vector_normalize expects (Variant, Float32)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Variant,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkVectorNormalizeBound),
        ))
    }
}

struct SparkVectorNormalizeBound;
impl BoundUdf for SparkVectorNormalizeBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkVectorNormalizeState { buf: Vec::new() }))
    }
}
struct SparkVectorNormalizeState {
    buf: Vec<f32>,
}
impl UdfState for SparkVectorNormalizeState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let vec_arg = &batch.args()[0];
        let Vector::Flat(FlatVector::Float32 { values: degs, nulls: deg_nulls }) = &batch.args()[1]
        else {
            return Err(
                UdfFatalError::ContractViolation("vector_normalize expected Float32 degree".into())
                    .into(),
            );
        };

        let mut out = VariantVectorBuilder::try_with_capacity(n)
            .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        let mut builder = VariantBuilder::new();
        let mut batch_bytes = 0usize;
        for i in 0..n {
            if deg_nulls.as_ref().is_some_and(|bm| !bm.is_set(i)) {
                out.append_null();
                continue;
            }
            let Some(var) = vec_arg.variant_at(i) else {
                out.append_null();
                continue;
            };
            let Some(norm) = compute_norm_f64(var, degs[i], "vector_normalize", &mut self.buf)?
            else {
                out.append_null();
                continue;
            };
            if self.buf.is_empty() {
                if batch_bytes.saturating_add(16) > MAX_VECTOR_BATCH_BYTES {
                    return Err(UdfFatalError::ResourceExhausted(
                        "vector_normalize output exceeded memory budget".into(),
                    )
                    .into());
                }
                batch_bytes = batch_bytes.saturating_add(16);
                builder.clear();
                builder.begin_array();
                builder
                    .end_array()
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                out.try_append_builder(&mut builder)
                    .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
                continue;
            }
            if norm == 0.0_f64 {
                out.append_null();
                continue;
            }
            // GooseDB Variant encoding: 16-byte array header + 12 bytes per float element.
            let est_row_bytes = self.buf.len().saturating_mul(12).saturating_add(16);
            if est_row_bytes > MAX_VECTOR_ROW_BYTES
                || batch_bytes.saturating_add(est_row_bytes) > MAX_VECTOR_BATCH_BYTES
            {
                return Err(UdfFatalError::ResourceExhausted(
                    "vector_normalize output exceeded memory budget".into(),
                )
                .into());
            }
            batch_bytes = batch_bytes.saturating_add(est_row_bytes);
            builder.clear();
            builder.begin_array();
            for &x in &self.buf {
                let v = (f64::from(x) / norm) as f32;
                if v == 0.0 && v.is_sign_negative() {
                    return Err(refusal_error(
                        "U-signed-zero",
                        "signed zero produced by vector_normalize in nested value",
                    )
                    .into());
                }
                builder.add_f32(v);
            }
            builder
                .end_array()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
            out.try_append_builder(&mut builder)
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?;
        }
        Ok(Vector::Flat(
            out.try_finish()
                .map_err(|e| UdfFatalError::ResourceExhausted(e.to_string()))?,
        ))
    }
}

// ---------------------------------------------------------------------------
// 3. spark.vector_cosine_similarity@1
// ---------------------------------------------------------------------------

struct SparkVectorCosineSimilarityUdf;

impl ScalarUdf for SparkVectorCosineSimilarityUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "vector_cosine_similarity", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument(
                "vector_cosine_similarity expects 2 args".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Variant, DataType::Variant],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Variant, DataType::Variant] {
            return Err(UdfFatalError::InvalidPayload(
                "vector_cosine_similarity expects (Variant, Variant)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Float32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkVectorBinaryBound { kind: VectorBinaryKind::CosineSimilarity }),
        ))
    }
}

// ---------------------------------------------------------------------------
// 4. spark.vector_inner_product@1
// ---------------------------------------------------------------------------

struct SparkVectorInnerProductUdf;

impl ScalarUdf for SparkVectorInnerProductUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "vector_inner_product", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument(
                "vector_inner_product expects 2 args".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Variant, DataType::Variant],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Variant, DataType::Variant] {
            return Err(UdfFatalError::InvalidPayload(
                "vector_inner_product expects (Variant, Variant)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Float32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkVectorBinaryBound { kind: VectorBinaryKind::InnerProduct }),
        ))
    }
}

// ---------------------------------------------------------------------------
// 5. spark.vector_l2_distance@1
// ---------------------------------------------------------------------------

struct SparkVectorL2DistanceUdf;

impl ScalarUdf for SparkVectorL2DistanceUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "vector_l2_distance", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        if req.argument_types.len() != 2 {
            return Err(UdfValueError::InvalidArgument(
                "vector_l2_distance expects 2 args".into(),
            )
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![DataType::Variant, DataType::Variant],
        })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if arg_types != [DataType::Variant, DataType::Variant] {
            return Err(UdfFatalError::InvalidPayload(
                "vector_l2_distance expects (Variant, Variant)".into(),
            )
            .into());
        }
        Ok((
            UdfFacts {
                return_type: DataType::Float32,
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Fallible,
                nullable: true,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkVectorBinaryBound { kind: VectorBinaryKind::L2Distance }),
        ))
    }
}

#[derive(Clone, Copy)]
enum VectorBinaryKind {
    CosineSimilarity,
    InnerProduct,
    L2Distance,
}

impl VectorBinaryKind {
    fn func_name(self) -> &'static str {
        match self {
            Self::CosineSimilarity => "vector_cosine_similarity",
            Self::InnerProduct => "vector_inner_product",
            Self::L2Distance => "vector_l2_distance",
        }
    }
}

struct SparkVectorBinaryBound {
    kind: VectorBinaryKind,
}

impl BoundUdf for SparkVectorBinaryBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkVectorBinaryState {
            kind: self.kind,
            left_buf: Vec::new(),
            right_buf: Vec::new(),
        }))
    }
}

struct SparkVectorBinaryState {
    kind: VectorBinaryKind,
    left_buf: Vec<f32>,
    right_buf: Vec<f32>,
}

impl UdfState for SparkVectorBinaryState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        let left_vec = &batch.args()[0];
        let right_vec = &batch.args()[1];
        let fname = self.kind.func_name();

        let mut out = MutableBuffer::<f32>::with_capacity(n);
        let mut nulls: Option<MutableBitmap> = None;

        for i in 0..n {
            let (Some(lv), Some(rv)) = (left_vec.variant_at(i), right_vec.variant_at(i)) else {
                out.push(0.0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            };
            let llen = array_len(lv, fname)?;
            let rlen = array_len(rv, fname)?;
            if llen != rlen {
                return Err(dimension_mismatch_error(fname, llen, rlen).into());
            }
            if llen == 0 {
                match self.kind {
                    VectorBinaryKind::CosineSimilarity => {
                        out.push(0.0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    }
                    VectorBinaryKind::InnerProduct | VectorBinaryKind::L2Distance => {
                        out.push(0.0_f32);
                    }
                }
                continue;
            }
            if !extract_float_array(lv, &mut self.left_buf, fname)?
                || !extract_float_array(rv, &mut self.right_buf, fname)?
            {
                out.push(0.0);
                nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                continue;
            }

            match self.kind {
                VectorBinaryKind::CosineSimilarity => {
                    // Exact 8-element chunked accumulation matching VectorFunctionImplUtils.vectorCosineSimilarity.
                    let mut dot = 0.0_f64;
                    let mut n1_sq = 0.0_f64;
                    let mut n2_sq = 0.0_f64;
                    let mut lc = self.left_buf.chunks_exact(8);
                    let mut rc = self.right_buf.chunks_exact(8);
                    for (la, rb) in (&mut lc).zip(&mut rc) {
                        let a0 = f64::from(la[0]);
                        let a1 = f64::from(la[1]);
                        let a2 = f64::from(la[2]);
                        let a3 = f64::from(la[3]);
                        let a4 = f64::from(la[4]);
                        let a5 = f64::from(la[5]);
                        let a6 = f64::from(la[6]);
                        let a7 = f64::from(la[7]);
                        let b0 = f64::from(rb[0]);
                        let b1 = f64::from(rb[1]);
                        let b2 = f64::from(rb[2]);
                        let b3 = f64::from(rb[3]);
                        let b4 = f64::from(rb[4]);
                        let b5 = f64::from(rb[5]);
                        let b6 = f64::from(rb[6]);
                        let b7 = f64::from(rb[7]);
                        dot += chunk8_sum([
                            a0 * b0,
                            a1 * b1,
                            a2 * b2,
                            a3 * b3,
                            a4 * b4,
                            a5 * b5,
                            a6 * b6,
                            a7 * b7,
                        ]);
                        n1_sq += chunk8_sum([
                            a0 * a0,
                            a1 * a1,
                            a2 * a2,
                            a3 * a3,
                            a4 * a4,
                            a5 * a5,
                            a6 * a6,
                            a7 * a7,
                        ]);
                        n2_sq += chunk8_sum([
                            b0 * b0,
                            b1 * b1,
                            b2 * b2,
                            b3 * b3,
                            b4 * b4,
                            b5 * b5,
                            b6 * b6,
                            b7 * b7,
                        ]);
                    }
                    for (&a, &b) in lc.remainder().iter().zip(rc.remainder()) {
                        let da = f64::from(a);
                        let db = f64::from(b);
                        dot += da * db;
                        n1_sq += da * da;
                        n2_sq += db * db;
                    }
                    let norm_prod = (n1_sq * n2_sq).sqrt();
                    if norm_prod == 0.0_f64 {
                        out.push(0.0);
                        nulls.get_or_insert_with(|| MutableBitmap::new_all_set(n)).unset(i);
                    } else {
                        out.push((dot / norm_prod) as f32);
                    }
                }
                VectorBinaryKind::InnerProduct => {
                    // Exact 8-element chunked accumulation matching VectorFunctionImplUtils.vectorInnerProduct.
                    let mut dot = 0.0_f64;
                    let mut lc = self.left_buf.chunks_exact(8);
                    let mut rc = self.right_buf.chunks_exact(8);
                    for (la, rb) in (&mut lc).zip(&mut rc) {
                        dot += chunk8_sum([
                            f64::from(la[0]) * f64::from(rb[0]),
                            f64::from(la[1]) * f64::from(rb[1]),
                            f64::from(la[2]) * f64::from(rb[2]),
                            f64::from(la[3]) * f64::from(rb[3]),
                            f64::from(la[4]) * f64::from(rb[4]),
                            f64::from(la[5]) * f64::from(rb[5]),
                            f64::from(la[6]) * f64::from(rb[6]),
                            f64::from(la[7]) * f64::from(rb[7]),
                        ]);
                    }
                    for (&a, &b) in lc.remainder().iter().zip(rc.remainder()) {
                        dot += f64::from(a) * f64::from(b);
                    }
                    out.push(dot as f32);
                }
                VectorBinaryKind::L2Distance => {
                    // Exact 8-element chunked accumulation matching VectorFunctionImplUtils.vectorL2Distance.
                    let mut sum_sq = 0.0_f64;
                    let mut lc = self.left_buf.chunks_exact(8);
                    let mut rc = self.right_buf.chunks_exact(8);
                    for (la, rb) in (&mut lc).zip(&mut rc) {
                        let d0 = f64::from(la[0]) - f64::from(rb[0]);
                        let d1 = f64::from(la[1]) - f64::from(rb[1]);
                        let d2 = f64::from(la[2]) - f64::from(rb[2]);
                        let d3 = f64::from(la[3]) - f64::from(rb[3]);
                        let d4 = f64::from(la[4]) - f64::from(rb[4]);
                        let d5 = f64::from(la[5]) - f64::from(rb[5]);
                        let d6 = f64::from(la[6]) - f64::from(rb[6]);
                        let d7 = f64::from(la[7]) - f64::from(rb[7]);
                        sum_sq += chunk8_sum([
                            d0 * d0,
                            d1 * d1,
                            d2 * d2,
                            d3 * d3,
                            d4 * d4,
                            d5 * d5,
                            d6 * d6,
                            d7 * d7,
                        ]);
                    }
                    for (&a, &b) in lc.remainder().iter().zip(rc.remainder()) {
                        let diff = f64::from(a) - f64::from(b);
                        sum_sq += diff * diff;
                    }
                    out.push(sum_sq.sqrt() as f32);
                }
            }
        }

        Ok(Vector::Flat(FlatVector::Float32 {
            values: out.freeze(),
            nulls: nulls.map(MutableBitmap::freeze),
        }))
    }
}
