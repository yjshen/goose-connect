//! Spark ANSI checked & TRY scalar arithmetic kernels (`neg`, `add`, `sub`,
//! `mul`, `div`, `int_div`, `mod`, and `try_*` variants).

use std::sync::Arc;

use goose_common::{ErrorCode, UserErrorDetail};
use goose_function::{
    BoundUdf, DriverContext, EvalContext, FunctionError, FunctionId, NullHandling, ResolveRequest,
    ResolvedSignature, ScalarBatch, ScalarUdf, UdfArg, UdfError, UdfFacts, UdfFatalError,
    UdfRegistryBuilder, UdfState, UdfValueError,
};
use goose_ir::{Fallibility, Volatility};
use goose_types::DataType;
use goose_vector::{AlignedBuffer, FlatVector, MutableBitmap, MutableBuffer, Vector};

use crate::errors::{ANSI, SparkErrorSite, SparkExceptionKind};

use super::decimal::{
    DecimalModError, MAX_DECIMAL_U128, POW10_I128, decimal_add_sub, decimal_arith_output_type,
    decimal_div, decimal_mod, decimal_mul,
};
use super::raise_error::decimal_str_param;
use super::vec_util::{DecimalSlice, flat_decimal_slice};
use super::{KERNEL_VERSION, SPARK_NAMESPACE};

pub(super) fn register(builder: &mut UdfRegistryBuilder) -> Result<(), FunctionError> {
    builder.register_scalar(Arc::new(SparkNegUdf))?;
    for kind in [
        ArithKind::Add,
        ArithKind::Sub,
        ArithKind::Mul,
        ArithKind::Div,
        ArithKind::IntDiv,
        ArithKind::Mod,
        ArithKind::TryAdd,
        ArithKind::TrySub,
        ArithKind::TryMul,
        ArithKind::TryDiv,
        ArithKind::TryIntDiv,
        ArithKind::TryMod,
    ] {
        builder.register_scalar(Arc::new(SparkArithUdf { kind }))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// spark.neg@1 — ANSI unary minus for Int8/Int16/Int32/Int64 (alternative = "")
// ---------------------------------------------------------------------------

fn neg_overflow_error() -> UdfValueError {
    let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
        .error(vec!["overflow".into(), String::new(), ANSI.into()]);
    UdfValueError::Structured {
        code: ErrorCode::Overflow,
        message: spark.to_string(),
        detail: UserErrorDetail {
            error_class: "ARITHMETIC_OVERFLOW".into(),
            sqlstate: Some("22003".into()),
            exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
            parameters: spark
                .params
                .into_iter()
                .map(|(k, v)| (k.into_owned(), v))
                .collect(),
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NegType {
    Int8,
    Int16,
    Int32,
    Int64,
}

impl NegType {
    fn from_data_type(ty: &DataType) -> Option<Self> {
        match ty {
            DataType::Int8 => Some(Self::Int8),
            DataType::Int16 => Some(Self::Int16),
            DataType::Int32 => Some(Self::Int32),
            DataType::Int64 => Some(Self::Int64),
            _ => None,
        }
    }

    const fn return_type(self) -> DataType {
        match self {
            Self::Int8 => DataType::Int8,
            Self::Int16 => DataType::Int16,
            Self::Int32 => DataType::Int32,
            Self::Int64 => DataType::Int64,
        }
    }
}

struct SparkNegUdf;

impl ScalarUdf for SparkNegUdf {
    fn id(&self) -> FunctionId {
        FunctionId::new(SPARK_NAMESPACE, "neg", KERNEL_VERSION)
    }

    fn resolve(&self, req: &ResolveRequest<'_>) -> Result<ResolvedSignature, UdfError> {
        let [arg] = req.argument_types else {
            return Err(UdfValueError::InvalidArgument(format!(
                "spark.neg expects 1 argument, got {}",
                req.argument_types.len()
            ))
            .into());
        };
        let target = match arg {
            DataType::Null => DataType::Int64,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => arg.clone(),
            other => {
                return Err(UdfValueError::InvalidCast(format!(
                    "spark.neg does not support ({other})"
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
        payload: &[u8],
    ) -> Result<(UdfFacts, Arc<dyn BoundUdf>), UdfError> {
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.neg expects empty payload, got {} bytes",
                payload.len()
            ))
            .into());
        }
        let [arg] = arg_types else {
            return Err(
                UdfFatalError::InvalidPayload("spark.neg expects 1 argument type".into()).into(),
            );
        };
        let Some(neg_type) = NegType::from_data_type(arg) else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.neg unsupported argument type ({arg})"
            ))
            .into());
        };
        let facts = UdfFacts {
            return_type: neg_type.return_type(),
            volatility: Volatility::Immutable,
            fallibility: Fallibility::Fallible,
            nullable: false,
            null_handling: NullHandling::Strict,
        };
        Ok((facts, Arc::new(SparkNegBound { neg_type })))
    }
}

struct SparkNegBound {
    neg_type: NegType,
}

impl BoundUdf for SparkNegBound {
    fn create_state(&self, _context: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkNegState {
            neg_type: self.neg_type,
        }))
    }
}

struct SparkNegState {
    neg_type: NegType,
}

impl UdfState for SparkNegState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _context: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.rows();
        let arg = &batch.args()[0];
        match self.neg_type {
            NegType::Int8 => {
                let Vector::Flat(FlatVector::Int8 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int8 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int8 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
            NegType::Int16 => {
                let Vector::Flat(FlatVector::Int16 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int16 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int16 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
            NegType::Int32 => {
                let Vector::Flat(FlatVector::Int32 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int32 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int32 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
            NegType::Int64 => {
                let Vector::Flat(FlatVector::Int64 { values, .. }) = arg else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int64 argument".into(),
                    )
                    .into());
                };
                let mut out = Vec::with_capacity(n);
                for &v in &values[..n] {
                    out.push(v.checked_neg().ok_or_else(neg_overflow_error)?);
                }
                Ok(Vector::Flat(FlatVector::Int64 {
                    values: AlignedBuffer::from_slice(&out),
                    nulls: None,
                }))
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Spark ANSI checked & TRY arithmetic scalar kernels (Int32, Int64, Float, Decimal)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ArithKind {
    Add,
    Sub,
    Mul,
    Div,
    IntDiv,
    Mod,
    TryAdd,
    TrySub,
    TryMul,
    TryDiv,
    TryIntDiv,
    TryMod,
}

impl ArithKind {
    const fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::IntDiv => "int_div",
            Self::Mod => "mod",
            Self::TryAdd => "try_add",
            Self::TrySub => "try_sub",
            Self::TryMul => "try_mul",
            Self::TryDiv => "try_div",
            Self::TryIntDiv => "try_int_div",
            Self::TryMod => "try_mod",
        }
    }

    const fn is_try(self) -> bool {
        matches!(
            self,
            Self::TryAdd
                | Self::TrySub
                | Self::TryMul
                | Self::TryDiv
                | Self::TryIntDiv
                | Self::TryMod
        )
    }

    const fn supports_float(self) -> bool {
        matches!(
            self,
            Self::Add
                | Self::Sub
                | Self::Mul
                | Self::Div
                | Self::TryAdd
                | Self::TrySub
                | Self::TryMul
                | Self::TryDiv
        )
    }

    const fn supports_decimal(self) -> bool {
        !matches!(self, Self::IntDiv | Self::TryIntDiv)
    }

    pub(super) fn decimal_overflow_error(value: String, out_p: u8, out_s: i8) -> UdfValueError {
        let spark = SparkErrorSite::new(
            "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION",
            SparkExceptionKind::Arithmetic,
        )
        .error(vec![
            value,
            out_p.to_string(),
            out_s.to_string(),
            ANSI.into(),
        ]);
        UdfValueError::Structured {
            code: ErrorCode::Overflow,
            message: spark.to_string(),
            detail: UserErrorDetail {
                error_class: spark.condition.into_owned(),
                sqlstate: spark.sql_state.map(std::borrow::Cow::into_owned),
                exception_kind: Some(spark.exception_kind.wire_name().to_owned()),
                parameters: spark
                    .params
                    .into_iter()
                    .map(|(k, v)| (k.into_owned(), v))
                    .collect(),
            },
        }
    }

    fn overflow_error(self) -> UdfValueError {
        let (msg, alt) = match self {
            Self::Add => (
                "overflow",
                " Use 'try_add' to tolerate overflow and return NULL instead.",
            ),
            Self::Sub => (
                "overflow",
                " Use 'try_subtract' to tolerate overflow and return NULL instead.",
            ),
            Self::Mul => (
                "overflow",
                " Use 'try_multiply' to tolerate overflow and return NULL instead.",
            ),
            Self::Div | Self::IntDiv => (
                "Overflow in integral divide",
                " Use 'try_divide' to tolerate overflow and return NULL instead.",
            ),
            _ => ("overflow", ""),
        };
        let spark = SparkErrorSite::new("ARITHMETIC_OVERFLOW", SparkExceptionKind::Arithmetic)
            .error(vec![msg.into(), alt.into(), ANSI.into()]);
        UdfValueError::Structured {
            code: ErrorCode::Overflow,
            message: spark.to_string(),
            detail: UserErrorDetail {
                error_class: "ARITHMETIC_OVERFLOW".into(),
                sqlstate: Some("22003".into()),
                exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
                parameters: spark
                    .params
                    .into_iter()
                    .map(|(k, v)| (k.into_owned(), v))
                    .collect(),
            },
        }
    }

    fn division_impossible_error() -> UdfValueError {
        UdfValueError::Structured {
            code: ErrorCode::Overflow,
            message: "Division impossible".into(),
            detail: UserErrorDetail {
                error_class: "ArithmeticException".into(),
                sqlstate: None,
                exception_kind: Some(SparkExceptionKind::PlainArithmetic.wire_name().into()),
                parameters: Vec::new(),
            },
        }
    }

    fn divide_by_zero_error(self) -> UdfValueError {
        let condition = if matches!(self, Self::Mod) {
            "REMAINDER_BY_ZERO"
        } else {
            "DIVIDE_BY_ZERO"
        };
        let spark = SparkErrorSite::new(condition, SparkExceptionKind::Arithmetic)
            .error(vec![ANSI.into()]);
        UdfValueError::Structured {
            code: ErrorCode::DivisionByZero,
            message: spark.to_string(),
            detail: UserErrorDetail {
                error_class: condition.into(),
                sqlstate: Some("22012".into()),
                exception_kind: Some(SparkExceptionKind::Arithmetic.wire_name().into()),
                parameters: spark
                    .params
                    .into_iter()
                    .map(|(k, v)| (k.into_owned(), v))
                    .collect(),
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArithType {
    Int32,
    Int64,
    Float32,
    Float64,
    Decimal {
        lhs_p: u8,
        lhs_s: i8,
        rhs_p: u8,
        rhs_s: i8,
        out_p: u8,
        out_s: i8,
    },
}

impl ArithType {
    fn from_pair(kind: ArithKind, lhs: &DataType, rhs: &DataType) -> Option<Self> {
        match (lhs, rhs) {
            (DataType::Int32, DataType::Int32) => Some(Self::Int32),
            (DataType::Int64, DataType::Int64) => Some(Self::Int64),
            (DataType::Float32, DataType::Float32) if kind.supports_float() => Some(Self::Float32),
            (DataType::Float64, DataType::Float64) if kind.supports_float() => Some(Self::Float64),
            (DataType::Decimal(p1, s1), DataType::Decimal(p2, s2)) if kind.supports_decimal() => {
                let (out_p, out_s) = decimal_arith_output_type(kind, *p1, *s1, *p2, *s2)?;
                Some(Self::Decimal {
                    lhs_p: *p1,
                    lhs_s: *s1,
                    rhs_p: *p2,
                    rhs_s: *s2,
                    out_p,
                    out_s,
                })
            }
            _ => None,
        }
    }

    const fn return_type(self) -> DataType {
        match self {
            Self::Int32 => DataType::Int32,
            Self::Int64 => DataType::Int64,
            Self::Float32 => DataType::Float32,
            Self::Float64 => DataType::Float64,
            Self::Decimal { out_p, out_s, .. } => DataType::Decimal(out_p, out_s),
        }
    }
}

fn integral_to_decimal_type(ty: &DataType) -> Option<DataType> {
    match ty {
        DataType::Int8 => Some(DataType::Decimal(3, 0)),
        DataType::Int16 => Some(DataType::Decimal(5, 0)),
        DataType::Int32 => Some(DataType::Decimal(10, 0)),
        DataType::Int64 => Some(DataType::Decimal(20, 0)),
        DataType::Decimal(p, s) => Some(DataType::Decimal(*p, *s)),
        _ => None,
    }
}

struct SparkArithUdf {
    kind: ArithKind,
}

impl ScalarUdf for SparkArithUdf {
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

        // Decimal path: preserve operand (p1, s1) and (p2, s2), coercing integral peers via
        // Spark's DecimalType.forType rules.
        if self.kind.supports_decimal()
            && (matches!(lhs, DataType::Decimal(..)) || matches!(rhs, DataType::Decimal(..)))
        {
            let resolved_lhs = match lhs {
                DataType::Null => rhs.clone(),
                other => integral_to_decimal_type(other).ok_or_else(|| {
                    UdfValueError::InvalidCast(format!(
                        "spark.{} does not support ({lhs}, {rhs})",
                        self.kind.name()
                    ))
                })?,
            };
            let resolved_rhs = match rhs {
                DataType::Null => lhs.clone(),
                other => integral_to_decimal_type(other).ok_or_else(|| {
                    UdfValueError::InvalidCast(format!(
                        "spark.{} does not support ({lhs}, {rhs})",
                        self.kind.name()
                    ))
                })?,
            };
            return Ok(ResolvedSignature {
                argument_types: vec![resolved_lhs, resolved_rhs],
            });
        }

        let allow_float = self.kind.supports_float();
        let target = match (lhs, rhs) {
            (DataType::Null, DataType::Null) => Some(DataType::Int64),
            (DataType::Null, b) | (b, DataType::Null) => match b {
                DataType::Int32 | DataType::Int64 => Some(b.clone()),
                DataType::Float32 | DataType::Float64 if allow_float => Some(b.clone()),
                _ => None,
            },
            (DataType::Int32, DataType::Int32) => Some(DataType::Int32),
            (DataType::Int64, DataType::Int64)
            | (DataType::Int32, DataType::Int64)
            | (DataType::Int64, DataType::Int32) => Some(DataType::Int64),
            (DataType::Float32, DataType::Float32) if allow_float => Some(DataType::Float32),
            (DataType::Float64, DataType::Float64)
            | (DataType::Float32, DataType::Float64)
            | (DataType::Float64, DataType::Float32)
                if allow_float =>
            {
                Some(DataType::Float64)
            }
            _ => None,
        };
        let Some(dt) = target else {
            return Err(UdfValueError::InvalidCast(format!(
                "spark.{} does not support ({lhs}, {rhs})",
                self.kind.name()
            ))
            .into());
        };
        Ok(ResolvedSignature {
            argument_types: vec![dt.clone(), dt],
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
        if !payload.is_empty() {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} expects empty payload, got {} bytes",
                self.kind.name(),
                payload.len()
            ))
            .into());
        }
        let [lhs, rhs] = arg_types else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} expects 2 argument types",
                self.kind.name()
            ))
            .into());
        };
        let Some(arith_type) = ArithType::from_pair(self.kind, lhs, rhs) else {
            return Err(UdfFatalError::InvalidPayload(format!(
                "spark.{} unsupported argument types ({lhs}, {rhs})",
                self.kind.name()
            ))
            .into());
        };
        let is_try = self.kind.is_try();
        let decimal_mod_can_raise_division_impossible = matches!(
            arith_type,
            ArithType::Decimal { lhs_p, lhs_s, rhs_s, .. }
                if matches!(self.kind, ArithKind::Mod | ArithKind::TryMod)
                    && i32::from(lhs_p) - i32::from(lhs_s) + i32::from(rhs_s) >= 40
        );
        let infallible_narrow_decimal = matches!(
            arith_type,
            ArithType::Decimal { out_p, .. }
                if out_p < 38
                    && matches!(self.kind, ArithKind::Add | ArithKind::Sub | ArithKind::Mul)
        );
        let facts = UdfFacts {
            return_type: arith_type.return_type(),
            volatility: Volatility::Immutable,
            fallibility: if (is_try && !decimal_mod_can_raise_division_impossible)
                || infallible_narrow_decimal
            {
                Fallibility::Infallible
            } else {
                Fallibility::Fallible
            },
            nullable: is_try,
            null_handling: NullHandling::Strict,
        };
        Ok((
            facts,
            Arc::new(SparkArithBound {
                kind: self.kind,
                arith_type,
            }),
        ))
    }
}

struct SparkArithBound {
    kind: ArithKind,
    arith_type: ArithType,
}

impl BoundUdf for SparkArithBound {
    fn create_state(&self, _context: &DriverContext) -> Result<Box<dyn UdfState>, UdfError> {
        Ok(Box::new(SparkArithState {
            kind: self.kind,
            arith_type: self.arith_type,
        }))
    }
}

struct SparkArithState {
    kind: ArithKind,
    arith_type: ArithType,
}

impl UdfState for SparkArithState {
    fn invoke(
        &mut self,
        batch: &ScalarBatch<'_>,
        _context: &EvalContext<'_>,
    ) -> Result<Vector, UdfError> {
        let n = batch.rows();
        let lhs_vec = &batch.args()[0];
        let rhs_vec = &batch.args()[1];
        match self.arith_type {
            ArithType::Int32 => {
                let (
                    Vector::Flat(FlatVector::Int32 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Int32 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int32 arguments".into(),
                    )
                    .into());
                };
                eval_i32(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Int64 => {
                let (
                    Vector::Flat(FlatVector::Int64 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Int64 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Int64 arguments".into(),
                    )
                    .into());
                };
                eval_i64(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Float32 => {
                let (
                    Vector::Flat(FlatVector::Float32 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Float32 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Float32 arguments".into(),
                    )
                    .into());
                };
                eval_f32(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Float64 => {
                let (
                    Vector::Flat(FlatVector::Float64 { values: lhs, .. }),
                    Vector::Flat(FlatVector::Float64 { values: rhs, .. }),
                ) = (lhs_vec, rhs_vec)
                else {
                    return Err(UdfFatalError::ContractViolation(
                        "expected flat Float64 arguments".into(),
                    )
                    .into());
                };
                eval_f64(self.kind, &lhs[..n], &rhs[..n])
            }
            ArithType::Decimal {
                lhs_s,
                rhs_s,
                out_p,
                out_s,
                ..
            } => {
                let lhs = flat_decimal_slice(lhs_vec, n)?;
                let rhs = flat_decimal_slice(rhs_vec, n)?;
                eval_decimal(self.kind, lhs, lhs_s, rhs, rhs_s, out_p, out_s, n)
            }
        }
    }
}

fn eval_i32(kind: ArithKind, lhs: &[i32], rhs: &[i32]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    if !kind.is_try() {
        for i in 0..n {
            let (a, b) = (lhs[i], rhs[i]);
            let v = match kind {
                ArithKind::Add => a.checked_add(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Sub => a.checked_sub(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Mul => a.checked_mul(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Div | ArithKind::IntDiv => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_div(b).ok_or_else(|| kind.overflow_error())?
                }
                ArithKind::Mod => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_rem(b).unwrap_or(0)
                }
                _ => unreachable!(),
            };
            out.push(v);
        }
        return Ok(Vector::Flat(FlatVector::Int32 {
            values: AlignedBuffer::from_slice(&out),
            nulls: None,
        }));
    }

    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        let res = match kind {
            ArithKind::TryAdd => a.checked_add(b),
            ArithKind::TrySub => a.checked_sub(b),
            ArithKind::TryMul => a.checked_mul(b),
            ArithKind::TryDiv | ArithKind::TryIntDiv => a.checked_div(b),
            ArithKind::TryMod => {
                if b == 0 {
                    None
                } else {
                    Some(a.checked_rem(b).unwrap_or(0))
                }
            }
            _ => unreachable!(),
        };
        match res {
            Some(v) => out.push(v),
            None => {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
    }
    Ok(Vector::Flat(FlatVector::Int32 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

fn eval_i64(kind: ArithKind, lhs: &[i64], rhs: &[i64]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    if !kind.is_try() {
        for i in 0..n {
            let (a, b) = (lhs[i], rhs[i]);
            let v = match kind {
                ArithKind::Add => a.checked_add(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Sub => a.checked_sub(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Mul => a.checked_mul(b).ok_or_else(|| kind.overflow_error())?,
                ArithKind::Div | ArithKind::IntDiv => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_div(b).ok_or_else(|| kind.overflow_error())?
                }
                ArithKind::Mod => {
                    if b == 0 {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    a.checked_rem(b).unwrap_or(0)
                }
                _ => unreachable!(),
            };
            out.push(v);
        }
        return Ok(Vector::Flat(FlatVector::Int64 {
            values: AlignedBuffer::from_slice(&out),
            nulls: None,
        }));
    }

    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        let res = match kind {
            ArithKind::TryAdd => a.checked_add(b),
            ArithKind::TrySub => a.checked_sub(b),
            ArithKind::TryMul => a.checked_mul(b),
            ArithKind::TryDiv | ArithKind::TryIntDiv => a.checked_div(b),
            ArithKind::TryMod => {
                if b == 0 {
                    None
                } else {
                    Some(a.checked_rem(b).unwrap_or(0))
                }
            }
            _ => unreachable!(),
        };
        match res {
            Some(v) => out.push(v),
            None => {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
    }
    Ok(Vector::Flat(FlatVector::Int64 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

fn eval_f32(kind: ArithKind, lhs: &[f32], rhs: &[f32]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        match kind {
            ArithKind::Add | ArithKind::TryAdd => out.push(a + b),
            ArithKind::Sub | ArithKind::TrySub => out.push(a - b),
            ArithKind::Mul | ArithKind::TryMul => out.push(a * b),
            ArithKind::Div => {
                if b == 0.0 {
                    return Err(kind.divide_by_zero_error().into());
                }
                out.push(a / b);
            }
            ArithKind::TryDiv => {
                if b == 0.0 {
                    out.push(0.0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                } else {
                    out.push(a / b);
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(Vector::Flat(FlatVector::Float32 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

fn eval_f64(kind: ArithKind, lhs: &[f64], rhs: &[f64]) -> Result<Vector, UdfError> {
    let n = lhs.len();
    let mut out = Vec::with_capacity(n);
    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let (a, b) = (lhs[i], rhs[i]);
        match kind {
            ArithKind::Add | ArithKind::TryAdd => out.push(a + b),
            ArithKind::Sub | ArithKind::TrySub => out.push(a - b),
            ArithKind::Mul | ArithKind::TryMul => out.push(a * b),
            ArithKind::Div => {
                if b == 0.0 {
                    return Err(kind.divide_by_zero_error().into());
                }
                out.push(a / b);
            }
            ArithKind::TryDiv => {
                if b == 0.0 {
                    out.push(0.0);
                    nulls
                        .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                        .unset(i);
                } else {
                    out.push(a / b);
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(Vector::Flat(FlatVector::Float64 {
        values: AlignedBuffer::from_slice(&out),
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

#[allow(clippy::too_many_arguments)]
fn eval_decimal(
    kind: ArithKind,
    lhs: DecimalSlice<'_>,
    lhs_s: i8,
    rhs: DecimalSlice<'_>,
    rhs_s: i8,
    out_p: u8,
    out_s: i8,
    n: usize,
) -> Result<Vector, UdfError> {
    let mut out = MutableBuffer::<i128>::with_capacity(n);
    let limit = MAX_DECIMAL_U128[out_p as usize];

    if !kind.is_try() {
        // Fast hoisted paths for the common zero-scale-reduction cases (covers TPC-H Q1/Q6).
        if matches!(kind, ArithKind::Mul)
            && i32::from(lhs_s) + i32::from(rhs_s) == i32::from(out_s)
        {
            for i in 0..n {
                let a = lhs.get(i);
                let b = rhs.get(i);
                let prod = a
                    .checked_mul(b)
                    .filter(|v| v.unsigned_abs() <= limit)
                    .ok_or_else(|| {
                        let approx = format!(
                            "{} * {}",
                            decimal_str_param(a, lhs_s),
                            decimal_str_param(b, rhs_s)
                        );
                        ArithKind::decimal_overflow_error(approx, out_p, out_s)
                    })?;
                out.push(prod);
            }
            return Ok(Vector::Flat(FlatVector::Decimal128 {
                values: out.freeze(),
                precision: out_p,
                scale: out_s,
                nulls: None,
            }));
        }
        if matches!(kind, ArithKind::Add | ArithKind::Sub) && out_s == lhs_s.max(rhs_s) {
            let mul_a = POW10_I128[(out_s - lhs_s) as usize];
            let mul_b = POW10_I128[(out_s - rhs_s) as usize];
            let is_sub = matches!(kind, ArithKind::Sub);
            for i in 0..n {
                let raw_a = lhs.get(i);
                let raw_b = rhs.get(i);
                let sa = if mul_a == 1 {
                    Some(raw_a)
                } else {
                    raw_a.checked_mul(mul_a)
                };
                let sb = if mul_b == 1 {
                    Some(raw_b)
                } else {
                    raw_b.checked_mul(mul_b)
                };
                let v = match (sa, sb) {
                    (Some(a), Some(b)) => {
                        let r = if is_sub { a.checked_sub(b) } else { a.checked_add(b) };
                        r.filter(|x| x.unsigned_abs() <= limit)
                    }
                    _ => decimal_add_sub(raw_a, lhs_s, raw_b, rhs_s, is_sub, out_p, out_s),
                }
                .ok_or_else(|| {
                    let op = if is_sub { "-" } else { "+" };
                    let approx = format!(
                        "{} {op} {}",
                        decimal_str_param(raw_a, lhs_s),
                        decimal_str_param(raw_b, rhs_s)
                    );
                    ArithKind::decimal_overflow_error(approx, out_p, out_s)
                })?;
                out.push(v);
            }
            return Ok(Vector::Flat(FlatVector::Decimal128 {
                values: out.freeze(),
                precision: out_p,
                scale: out_s,
                nulls: None,
            }));
        }

        for i in 0..n {
            let a = lhs.get(i);
            let b = rhs.get(i);
            let dec_ovf = |op: &str| {
                ArithKind::decimal_overflow_error(
                    format!(
                        "{} {op} {}",
                        decimal_str_param(a, lhs_s),
                        decimal_str_param(b, rhs_s)
                    ),
                    out_p,
                    out_s,
                )
            };
            let v = match kind {
                ArithKind::Add => decimal_add_sub(a, lhs_s, b, rhs_s, false, out_p, out_s)
                    .ok_or_else(|| dec_ovf("+"))?,
                ArithKind::Sub => decimal_add_sub(a, lhs_s, b, rhs_s, true, out_p, out_s)
                    .ok_or_else(|| dec_ovf("-"))?,
                ArithKind::Mul => decimal_mul(a, lhs_s, b, rhs_s, out_p, out_s)
                    .ok_or_else(|| dec_ovf("*"))?,
                ArithKind::Div => match decimal_div(a, lhs_s, b, rhs_s, out_p, out_s) {
                    Ok(Some(v)) => v,
                    Ok(None) => return Err(dec_ovf("/").into()),
                    Err(()) => return Err(kind.divide_by_zero_error().into()),
                },
                ArithKind::Mod => match decimal_mod(a, lhs_s, b, rhs_s, out_p, out_s) {
                    Ok(Some(v)) => v,
                    Ok(None) => return Err(dec_ovf("%").into()),
                    Err(DecimalModError::DivideByZero) => {
                        return Err(kind.divide_by_zero_error().into());
                    }
                    Err(DecimalModError::DivisionImpossible) => {
                        return Err(ArithKind::division_impossible_error().into());
                    }
                },
                _ => unreachable!(),
            };
            out.push(v);
        }
        return Ok(Vector::Flat(FlatVector::Decimal128 {
            values: out.freeze(),
            precision: out_p,
            scale: out_s,
            nulls: None,
        }));
    }

    let mut nulls: Option<MutableBitmap> = None;
    for i in 0..n {
        let a = lhs.get(i);
        let b = rhs.get(i);
        let res = match kind {
            ArithKind::TryAdd => decimal_add_sub(a, lhs_s, b, rhs_s, false, out_p, out_s),
            ArithKind::TrySub => decimal_add_sub(a, lhs_s, b, rhs_s, true, out_p, out_s),
            ArithKind::TryMul => decimal_mul(a, lhs_s, b, rhs_s, out_p, out_s),
            ArithKind::TryDiv => decimal_div(a, lhs_s, b, rhs_s, out_p, out_s).ok().flatten(),
            ArithKind::TryMod => match decimal_mod(a, lhs_s, b, rhs_s, out_p, out_s) {
                Ok(v) => v,
                Err(DecimalModError::DivideByZero) => None,
                Err(DecimalModError::DivisionImpossible) => {
                    return Err(ArithKind::division_impossible_error().into());
                }
            },
            _ => unreachable!(),
        };
        match res {
            Some(v) => out.push(v),
            None => {
                out.push(0);
                nulls
                    .get_or_insert_with(|| MutableBitmap::new_all_set(n))
                    .unset(i);
            }
        }
    }
    Ok(Vector::Flat(FlatVector::Decimal128 {
        values: out.freeze(),
        precision: out_p,
        scale: out_s,
        nulls: nulls.map(MutableBitmap::freeze),
    }))
}

