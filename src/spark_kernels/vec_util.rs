//! Vector extraction and output construction helpers for Spark kernels.

use goose_function::{UdfError, UdfFatalError};
use goose_value::ScalarValue;
use goose_vector::{FlatVector, MutableBitmap, Vector};

// ---------------------------------------------------------------------------
// Vector extraction helpers (handles Flat Decimal128, Flat Int64 narrow
// decimal, Constant, and Dictionary layouts cleanly)
// ---------------------------------------------------------------------------

pub(super) fn flat_decimal_slice<'a>(v: &'a Vector, n: usize) -> Result<DecimalSlice<'a>, UdfError> {
    match v {
        Vector::Flat(FlatVector::Decimal128 { values, .. }) => Ok(DecimalSlice::I128(&values[..n])),
        Vector::Flat(FlatVector::Int64 { values, .. }) => Ok(DecimalSlice::I64(&values[..n])),
        _ => Err(UdfFatalError::ContractViolation(format!(
            "expected flat Decimal128 or narrow Int64 argument, got {}",
            v.data_type()
        ))
        .into()),
    }
}

pub(super) enum DecimalSlice<'a> {
    I128(&'a [i128]),
    I64(&'a [i64]),
}

impl DecimalSlice<'_> {
    #[inline(always)]
    pub(super) fn get(&self, i: usize) -> i128 {
        match self {
            Self::I128(s) => s[i],
            Self::I64(s) => i128::from(s[i]),
        }
    }
}

#[inline]
pub(super) fn bool_flat_vector(vals: &[bool]) -> Vector {
    let mut bm = MutableBitmap::new_all_unset(vals.len());
    for (i, &b) in vals.iter().enumerate() {
        if b {
            bm.set(i);
        }
    }
    Vector::Flat(FlatVector::Boolean {
        values: bm.freeze(),
        nulls: None,
    })
}

#[inline]
pub(super) fn read_bool_at(v: &Vector, row: usize) -> bool {
    match v {
        Vector::Flat(FlatVector::Boolean { values, .. }) => values.is_set(row),
        Vector::Constant(c) => matches!(c.value(), ScalarValue::Boolean(true)),
        _ => matches!(v.get_scalar(row), ScalarValue::Boolean(true)),
    }
}

#[inline]
pub(super) fn read_i64_at(v: &Vector, row: usize) -> Option<i64> {
    match v {
        Vector::Flat(FlatVector::Int64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row])
            }
        }
        Vector::Flat(FlatVector::Int32 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(i64::from(values[row]))
            }
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Int64(x) => Some(x),
            ScalarValue::Int32(x) => Some(i64::from(x)),
            ScalarValue::Int16(x) => Some(i64::from(x)),
            ScalarValue::Int8(x) => Some(i64::from(x)),
            ScalarValue::Null(_) => None,
            _ => None,
        },
    }
}

#[inline]
pub(super) fn read_f64_at(v: &Vector, row: usize) -> Option<f64> {
    match v {
        Vector::Flat(FlatVector::Float64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row])
            }
        }
        Vector::Flat(FlatVector::Float32 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(f64::from(values[row]))
            }
        }
        Vector::Flat(FlatVector::Int64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row] as f64)
            }
        }
        Vector::Flat(FlatVector::Int32 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(f64::from(values[row]))
            }
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Float64(x) => Some(x),
            ScalarValue::Float32(x) => Some(f64::from(x)),
            ScalarValue::Int64(x) => Some(x as f64),
            ScalarValue::Int32(x) => Some(f64::from(x)),
            ScalarValue::Int16(x) => Some(f64::from(x)),
            ScalarValue::Int8(x) => Some(f64::from(x)),
            ScalarValue::Null(_) => None,
            _ => None,
        },
    }
}

#[inline]
pub(super) fn read_decimal_at(v: &Vector, row: usize) -> Option<i128> {
    match v {
        Vector::Flat(FlatVector::Decimal128 { values, nulls, .. }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(values[row])
            }
        }
        Vector::Flat(FlatVector::Int64 { values, nulls }) => {
            if nulls.as_ref().is_some_and(|n| !n.is_set(row)) {
                None
            } else {
                Some(i128::from(values[row]))
            }
        }
        _ => match v.get_scalar(row) {
            ScalarValue::Decimal128(x, _, _) => Some(x),
            ScalarValue::Int64(x) => Some(i128::from(x)),
            ScalarValue::Null(_) => None,
            _ => None,
        },
    }
}

