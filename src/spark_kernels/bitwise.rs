//! Vectorized Spark bitwise scalar kernels:
//! - `spark.bit_count@1` (`bit_count`)
//! - `spark.bit_get@1` (`bit_get` / `getbit`)
//! - `spark.shift_left@1` (`shiftleft` / `<<`)
//! - `spark.shift_right@1` (`shiftright` / `>>`)
//! - `spark.shift_right_unsigned@1` (`shiftrightunsigned` / `>>>`)

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{FlatVector, MutableBuffer, Vector};
use serde::{Deserialize, Serialize};

use crate::errors::{SparkErrorSite, SparkExceptionKind};

use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkBitCountUdf))?;
    builder.register_scalar(Arc::new(SparkBitGetUdf))?;
    builder.register_scalar(Arc::new(SparkShiftUdf { kind: ShiftKind::Left }))?;
    builder.register_scalar(Arc::new(SparkShiftUdf { kind: ShiftKind::Right }))?;
    builder.register_scalar(Arc::new(SparkShiftUdf { kind: ShiftKind::RightUnsigned }))?;
    builder.register_scalar(Arc::new(SparkBitBinaryUdf { kind: BitBinKind::And }))?;
    builder.register_scalar(Arc::new(SparkBitBinaryUdf { kind: BitBinKind::Or }))?;
    builder.register_scalar(Arc::new(SparkBitBinaryUdf { kind: BitBinKind::Xor }))?;
    builder.register_scalar(Arc::new(SparkBitNotUdf))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// spark.bit_count@1
// ---------------------------------------------------------------------------

struct SparkBitCountUdf;

impl ScalarUdf for SparkBitCountUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "bit_count", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.bit_count expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Null => DataType::Int64,
            DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64 => arg.clone(),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.bit_count unsupported input type {other}"
                ))
                .into());
            }
        };
        Ok(ResolvedSignature {
            argument_types: vec![target],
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
        let [arg] = arg_types else {
            return Err(
                UdfFatalError::InvalidPayload("spark.bit_count expects 1 argument".into()).into(),
            );
        };
        if !matches!(
            arg,
            DataType::Boolean
                | DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
        ) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.bit_count unsupported input type ({arg})"
            ))
            .into());
        }
        let facts = UdfFacts {
            return_type: DataType::Int32,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkBitCountBound {
                input_type: arg.clone(),
            }),
        ))
    }
}

struct SparkBitCountBound {
    input_type: DataType,
}

impl BoundUdf for SparkBitCountBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkBitCountState {
            input_type: self.input_type.clone(),
        }))
    }
}

struct SparkBitCountState {
    input_type: DataType,
}

impl UdfState for SparkBitCountState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let mut out = MutableBuffer::<i32>::with_capacity(n);
        match (&self.input_type, &batch.args()[0]) {
            (DataType::Boolean, Vector::Flat(FlatVector::Boolean { values, .. })) => {
                for i in 0..n {
                    out.push(i32::from(values.is_set(i)));
                }
            }
            (DataType::Int8, Vector::Flat(FlatVector::Int8 { values, .. })) => {
                for &v in &values[..n] {
                    // Spark BitwiseCount uses Java Long.bitCount((byte) v) with sign-extension.
                    out.push((i64::from(v) as u64).count_ones() as i32);
                }
            }
            (DataType::Int16, Vector::Flat(FlatVector::Int16 { values, .. })) => {
                for &v in &values[..n] {
                    out.push((i64::from(v) as u64).count_ones() as i32);
                }
            }
            (DataType::Int32, Vector::Flat(FlatVector::Int32 { values, .. })) => {
                for &v in &values[..n] {
                    out.push((i64::from(v) as u64).count_ones() as i32);
                }
            }
            (DataType::Int64, Vector::Flat(FlatVector::Int64 { values, .. })) => {
                for &v in &values[..n] {
                    out.push((v as u64).count_ones() as i32);
                }
            }
            (_, other) => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "spark.bit_count expected flat {:?}, got {}",
                    self.input_type,
                    other.data_type()
                ))
                .into());
            }
        }
        Ok(Vector::Flat(FlatVector::Int32 {
            values: out.freeze(),
            nulls: None,
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.bit_get@1 (`bit_get` / `getbit`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitGetPayload {
    pub func_name: String,
}

impl BitGetPayload {
    pub fn encode(&self) -> Result<Vec<u8>, String> {
        serde_json::to_vec(self).map_err(|e| format!("serialize bit_get payload: {e}"))
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.is_empty() {
            return Ok(Self {
                func_name: "bit_get".into(),
            });
        }
        serde_json::from_slice(bytes).map_err(|e| format!("invalid bit_get payload: {e}"))
    }
}

fn bit_position_range_error(func_name: &str, pos: i32, bit_size: i32) -> UdfValueError {
    let spark = SparkErrorSite::new(
        "INVALID_PARAMETER_VALUE.BIT_POSITION_RANGE",
        SparkExceptionKind::SparkIllegalArgument,
    )
    .error(vec![
        "`pos`".into(),
        format!("`{func_name}`"),
        bit_size.to_string(),
        pos.to_string(),
    ]);
    UdfValueError::Structured {
        code: ErrorCode::UserError,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "INVALID_PARAMETER_VALUE.BIT_POSITION_RANGE".into(),
            sqlstate: Some("22023".into()),
            exception_kind: Some(SparkExceptionKind::SparkIllegalArgument.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

struct SparkBitGetUdf;

impl ScalarUdf for SparkBitGetUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "bit_get", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [target, pos] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.bit_get expects 2 arguments, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target_ty = match target {
            DataType::Null => DataType::Int64,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => target.clone(),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.bit_get unsupported target type {other}"
                ))
                .into());
            }
        };
        if !matches!(pos, DataType::Null | DataType::Int32) {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.bit_get unsupported pos type {pos}"
            ))
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![target_ty, DataType::Int32],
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
        let [target, pos] = arg_types else {
            return Err(
                UdfFatalError::InvalidPayload("spark.bit_get expects 2 arguments".into()).into(),
            );
        };
        let bit_size = match target {
            DataType::Int8 => 8,
            DataType::Int16 => 16,
            DataType::Int32 => 32,
            DataType::Int64 => 64,
            other => {
                return Err(UdfFatalError::InvalidPayload(format!(
                    "spark.bit_get unsupported target type ({other})"
                ))
                .into());
            }
        };
        if *pos != DataType::Int32 {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.bit_get expected Int32 pos, got ({pos})"
            ))
            .into());
        }
        let decoded = BitGetPayload::decode(payload)
            .map_err(|e| UdfError::Fatal(UdfFatalError::InvalidPayload(e)))?;
        let facts = UdfFacts {
            return_type: DataType::Int8,
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkBitGetBound {
                input_type: target.clone(),
                bit_size,
                func_name: decoded.func_name,
            }),
        ))
    }
}

struct SparkBitGetBound {
    input_type: DataType,
    bit_size: i32,
    func_name: String,
}

impl BoundUdf for SparkBitGetBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkBitGetState {
            input_type: self.input_type.clone(),
            bit_size: self.bit_size,
            func_name: self.func_name.clone(),
        }))
    }
}

struct SparkBitGetState {
    input_type: DataType,
    bit_size: i32,
    func_name: String,
}

impl UdfState for SparkBitGetState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 {
            values: pos_vals,
            nulls: pos_nulls,
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation(format!(
                "spark.bit_get expected flat Int32 pos, got {}",
                batch.args()[1].data_type()
            ))
            .into());
        };
        let pos_slice = &pos_vals[..n];
        let mut out = MutableBuffer::<i8>::with_capacity(n);
        let mut nulls: Option<goose_vector::MutableBitmap> = None;
        let bit_size = self.bit_size;

        macro_rules! eval_int {
            ($vals:expr, $vnulls:expr) => {{
                for i in 0..n {
                    if $vnulls.as_ref().is_some_and(|bm| !bm.is_set(i))
                        || pos_nulls.as_ref().is_some_and(|bm| !bm.is_set(i))
                    {
                        out.push(0);
                        nulls
                            .get_or_insert_with(|| goose_vector::MutableBitmap::new_all_set(n))
                            .unset(i);
                        continue;
                    }
                    let p = pos_slice[i];
                    if p < 0 || p >= bit_size {
                        return Err(bit_position_range_error(&self.func_name, p, bit_size).into());
                    }
                    let v = i64::from($vals[i]);
                    out.push(((v >> p) & 1) as i8);
                }
            }};
        }

        match (&self.input_type, &batch.args()[0]) {
            (DataType::Int8, Vector::Flat(FlatVector::Int8 { values, nulls: vn })) => {
                eval_int!(values, vn)
            }
            (DataType::Int16, Vector::Flat(FlatVector::Int16 { values, nulls: vn })) => {
                eval_int!(values, vn)
            }
            (DataType::Int32, Vector::Flat(FlatVector::Int32 { values, nulls: vn })) => {
                eval_int!(values, vn)
            }
            (DataType::Int64, Vector::Flat(FlatVector::Int64 { values, nulls: vn })) => {
                eval_int!(values, vn)
            }
            (_, other) => {
                return Err(UdfFatalError::ContractViolation(format!(
                    "spark.bit_get expected flat {:?}, got {}",
                    self.input_type,
                    other.data_type()
                ))
                .into());
            }
        }
        Ok(Vector::Flat(FlatVector::Int8 {
            values: out.freeze(),
            nulls: nulls.map(goose_vector::MutableBitmap::freeze),
        }))
    }
}

// ---------------------------------------------------------------------------
// spark.shift_left@1 / spark.shift_right@1 / spark.shift_right_unsigned@1
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShiftKind {
    Left,
    Right,
    RightUnsigned,
}

impl ShiftKind {
    fn name(self) -> &'static str {
        match self {
            Self::Left => "shift_left",
            Self::Right => "shift_right",
            Self::RightUnsigned => "shift_right_unsigned",
        }
    }
}

struct SparkShiftUdf {
    kind: ShiftKind,
}

impl ScalarUdf for SparkShiftUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, self.kind.name(), KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [lhs, rhs] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.{} expects 2 arguments, got {}",
                self.kind.name(),
                req.argument_types.len()
            ))
            .into());
        };
        let lhs_ty = match lhs {
            DataType::Null => DataType::Int32,
            DataType::Int32 | DataType::Int64 => lhs.clone(),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.{} unsupported lhs type {other}",
                    self.kind.name()
                ))
                .into());
            }
        };
        if !matches!(rhs, DataType::Null | DataType::Int32) {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.{} unsupported rhs type {rhs}",
                self.kind.name()
            ))
            .into());
        }
        Ok(ResolvedSignature {
            argument_types: vec![lhs_ty, DataType::Int32],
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
        let [lhs, rhs] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} expects 2 arguments",
                self.kind.name()
            ))
            .into());
        };
        if !matches!(lhs, DataType::Int32 | DataType::Int64) || *rhs != DataType::Int32 {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} unsupported types ({lhs}, {rhs})",
                self.kind.name()
            ))
            .into());
        }
        let facts = UdfFacts {
            return_type: lhs.clone(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Infallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkShiftBound {
                kind: self.kind,
                is_i64: *lhs == DataType::Int64,
            }),
        ))
    }
}

struct SparkShiftBound {
    kind: ShiftKind,
    is_i64: bool,
}

impl BoundUdf for SparkShiftBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkShiftState {
            kind: self.kind,
            is_i64: self.is_i64,
        }))
    }
}

struct SparkShiftState {
    kind: ShiftKind,
    is_i64: bool,
}

impl UdfState for SparkShiftState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _ctx: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.len();
        let Vector::Flat(FlatVector::Int32 {
            values: shift_vals, ..
        }) = &batch.args()[1]
        else {
            return Err(UdfFatalError::ContractViolation(format!(
                "spark.{} expected flat Int32 shift, got {}",
                self.kind.name(),
                batch.args()[1].data_type()
            ))
            .into());
        };
        let shift = &shift_vals[..n];

        if self.is_i64 {
            let Vector::Flat(FlatVector::Int64 { values, .. }) = &batch.args()[0] else {
                return Err(UdfFatalError::ContractViolation(format!(
                    "spark.{} expected flat Int64 lhs, got {}",
                    self.kind.name(),
                    batch.args()[0].data_type()
                ))
                .into());
            };
            let mut out = MutableBuffer::<i64>::with_capacity(n);
            match self.kind {
                ShiftKind::Left => {
                    for i in 0..n {
                        out.push(values[i].wrapping_shl(shift[i] as u32));
                    }
                }
                ShiftKind::Right => {
                    for i in 0..n {
                        out.push(values[i].wrapping_shr(shift[i] as u32));
                    }
                }
                ShiftKind::RightUnsigned => {
                    for i in 0..n {
                        out.push(((values[i] as u64).wrapping_shr(shift[i] as u32)) as i64);
                    }
                }
            }
            Ok(Vector::Flat(FlatVector::Int64 {
                values: out.freeze(),
                nulls: None,
            }))
        } else {
            let Vector::Flat(FlatVector::Int32 { values, .. }) = &batch.args()[0] else {
                return Err(UdfFatalError::ContractViolation(format!(
                    "spark.{} expected flat Int32 lhs, got {}",
                    self.kind.name(),
                    batch.args()[0].data_type()
                ))
                .into());
            };
            let mut out = MutableBuffer::<i32>::with_capacity(n);
            match self.kind {
                ShiftKind::Left => {
                    for i in 0..n {
                        out.push(values[i].wrapping_shl(shift[i] as u32));
                    }
                }
                ShiftKind::Right => {
                    for i in 0..n {
                        out.push(values[i].wrapping_shr(shift[i] as u32));
                    }
                }
                ShiftKind::RightUnsigned => {
                    for i in 0..n {
                        out.push(((values[i] as u32).wrapping_shr(shift[i] as u32)) as i32);
                    }
                }
            }
            Ok(Vector::Flat(FlatVector::Int32 {
                values: out.freeze(),
                nulls: None,
            }))
        }
    }
}

#[derive(Clone, Copy)]
enum BitBinKind {
    And,
    Or,
    Xor,
}

impl BitBinKind {
    fn name(self) -> &'static str {
        match self {
            Self::And => "bit_and",
            Self::Or => "bit_or",
            Self::Xor => "bit_xor",
        }
    }
}

struct SparkBitBinaryUdf {
    kind: BitBinKind,
}

impl ScalarUdf for SparkBitBinaryUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, self.kind.name(), KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [lhs, rhs] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("bitwise binary expects 2 args".into()).into());
        };
        let ty = match (lhs, rhs) {
            (DataType::Null, DataType::Null) => DataType::Int32,
            (DataType::Null, t) | (t, DataType::Null)
                if matches!(t, DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64) =>
            {
                t.clone()
            }
            (l, r)
                if l == r
                    && matches!(
                        l,
                        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64
                    ) =>
            {
                l.clone()
            }
            _ => {
                return Err(UdfValueError::InvalidArgument(
                    "bitwise binary expects 2 equal integral args".into(),
                )
                .into());
            }
        };
        Ok(ResolvedSignature { argument_types: vec![ty.clone(), ty] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [lhs, rhs] = arg_types else {
            return Err(
                UdfFatalError::InvalidPayload("bitwise binary expects 2 arguments".into()).into(),
            );
        };
        if lhs != rhs
            || !matches!(lhs, DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64)
        {
            return Err(UdfFatalError::InvalidPayload(format!(
                "bitwise binary unsupported types ({lhs}, {rhs})"
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: lhs.clone(),
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkBitBinaryBound { kind: self.kind }),
        ))
    }
}

struct SparkBitBinaryBound {
    kind: BitBinKind,
}
impl BoundUdf for SparkBitBinaryBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkBitBinaryState { kind: self.kind }))
    }
}
struct SparkBitBinaryState {
    kind: BitBinKind,
}
impl UdfState for SparkBitBinaryState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        macro_rules! eval_int {
            ($ty:ty, $variant:ident, $lv:expr, $ln:expr, $rv:expr, $rn:expr) => {{
                let mut out = MutableBuffer::<$ty>::with_capacity(n);
                let mut nulls: Option<goose_vector::MutableBitmap> = None;
                for i in 0..n {
                    if $ln.as_ref().is_some_and(|bm| !bm.is_set(i))
                        || $rn.as_ref().is_some_and(|bm| !bm.is_set(i))
                    {
                        out.push(0);
                        nulls
                            .get_or_insert_with(|| goose_vector::MutableBitmap::new_all_set(n))
                            .unset(i);
                        continue;
                    }
                    let v = match self.kind {
                        BitBinKind::And => $lv[i] & $rv[i],
                        BitBinKind::Or => $lv[i] | $rv[i],
                        BitBinKind::Xor => $lv[i] ^ $rv[i],
                    };
                    out.push(v);
                }
                Ok(Vector::Flat(FlatVector::$variant {
                    values: out.freeze(),
                    nulls: nulls.map(goose_vector::MutableBitmap::freeze),
                }))
            }};
        }
        match (&batch.args()[0], &batch.args()[1]) {
            (Vector::Flat(FlatVector::Int8 { values: lv, nulls: ln }), Vector::Flat(FlatVector::Int8 { values: rv, nulls: rn })) => {
                eval_int!(i8, Int8, lv, ln, rv, rn)
            }
            (Vector::Flat(FlatVector::Int16 { values: lv, nulls: ln }), Vector::Flat(FlatVector::Int16 { values: rv, nulls: rn })) => {
                eval_int!(i16, Int16, lv, ln, rv, rn)
            }
            (Vector::Flat(FlatVector::Int32 { values: lv, nulls: ln }), Vector::Flat(FlatVector::Int32 { values: rv, nulls: rn })) => {
                eval_int!(i32, Int32, lv, ln, rv, rn)
            }
            (Vector::Flat(FlatVector::Int64 { values: lv, nulls: ln }), Vector::Flat(FlatVector::Int64 { values: rv, nulls: rn })) => {
                eval_int!(i64, Int64, lv, ln, rv, rn)
            }
            _ => Err(UdfFatalError::ContractViolation("bit_binary type mismatch".into()).into()),
        }
    }
}

struct SparkBitNotUdf;
impl ScalarUdf for SparkBitNotUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "bit_not", KERNEL_VERSION)
    }
    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument("bit_not expects 1 arg".into()).into());
        };
        let ty = match arg {
            DataType::Null => DataType::Int32,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => arg.clone(),
            _ => {
                return Err(UdfValueError::InvalidArgument("bit_not expects integral type".into()).into());
            }
        };
        Ok(ResolvedSignature { argument_types: vec![ty] })
    }
    fn bind(&self, _args: &[UdfArg]) -> Result<Vec<u8>, UdfError> {
        Ok(Vec::new())
    }
    fn restore(
        &self,
        arg_types: &[DataType],
        _payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        let [ty] = arg_types else {
            return Err(UdfFatalError::InvalidPayload("bit_not expects 1 argument".into()).into());
        };
        if !matches!(ty, DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64) {
            return Err(UdfFatalError::InvalidPayload(format!(
                "bit_not unsupported type ({ty})"
            ))
            .into());
        }
        Ok((
            UdfFacts {
                return_type: ty.clone(),
                volatility: Volatility::Immutable,
                fallibility: Fallibility::Infallible,
                nullable: false,
                null_handling: NullHandling::Strict,
            },
            Arc::new(SparkBitNotBound),
        ))
    }
}
struct SparkBitNotBound;
impl BoundUdf for SparkBitNotBound {
    fn create_state(&self, _ctx: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkBitNotState))
    }
}
struct SparkBitNotState;
impl UdfState for SparkBitNotState {
    fn invoke(&mut self, batch: &ScalarBatch<'_>, _ctx: &EvalContext<'_>) -> Result<Vector, UdfError> {
        let n = batch.len();
        macro_rules! eval_not {
            ($ty:ty, $variant:ident, $v:expr, $nulls:expr) => {{
                let mut out = MutableBuffer::<$ty>::with_capacity(n);
                for i in 0..n {
                    out.push(!$v[i]);
                }
                Ok(Vector::Flat(FlatVector::$variant { values: out.freeze(), nulls: $nulls.clone() }))
            }};
        }
        match &batch.args()[0] {
            Vector::Flat(FlatVector::Int8 { values, nulls }) => eval_not!(i8, Int8, values, nulls),
            Vector::Flat(FlatVector::Int16 { values, nulls }) => eval_not!(i16, Int16, values, nulls),
            Vector::Flat(FlatVector::Int32 { values, nulls }) => eval_not!(i32, Int32, values, nulls),
            Vector::Flat(FlatVector::Int64 { values, nulls }) => eval_not!(i64, Int64, values, nulls),
            _ => Err(UdfFatalError::ContractViolation("bit_not expected integral".into()).into()),
        }
    }
}
