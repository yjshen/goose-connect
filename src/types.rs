//! Spark data types, literal serialization and signature helpers.
pub use crate::ir::DataType as T;
use crate::ir::{DayTimeField, Literal, YearMonthField};
use arrow_schema::{DataType as A, IntervalUnit, TimeUnit as ATU};
pub use goose_dataframe::internal::DataType as Phys;
use tonic::Status;

pub const TIME_PRECISION_METADATA_KEY: &str = "SPARK::time::precision";

pub(crate) struct RExpr {
    pub(crate) ty: T,
    pub(crate) nullable: bool,
    pub(crate) name: String,
}

/// Implicit conversions always use the enclosing session, even inside TRY.
pub(crate) fn implicit_cast(
    x: crate::logical::Expr,
    target: &T,
    ctx: &crate::logical::Ctx,
) -> crate::logical::Result<crate::logical::Expr> {
    if x.ty == *target {
        return Ok(x);
    }
    // No binder may add or drop a collation silently: `analyze::collation` retypes the
    // operands of the functions it has audited itself.
    if contains_collation(&x.ty) || contains_collation(target) {
        return Err(crate::unsupported("collation", "implicit cast of a collated string"));
    }
    // `CalendarIntervalType` is not atomic: legacy coercion never casts it, and the one ANSI
    // implicit cast (to STRING) is not bound, so no caller may convert the carrier silently.
    if contains_calendar_interval(&x.ty) {
        return Err(crate::unsupported("type", "implicit cast from INTERVAL"));
    }
    // Spark never performs implicit casts between ANSI intervals and numeric types
    // (only explicit `CAST` / `TRY_CAST` is permitted).
    let is_iv = |t: &T| matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..));
    if (is_iv(&x.ty) && is_numeric(target)) || (is_numeric(&x.ty) && is_iv(target)) {
        return Err(crate::errors::SparkErrorSite::new(
            "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE",
            crate::errors::SparkExceptionKind::Analysis,
        )
        .error(vec![
            "\"implicit_cast\"".into(),
            "first".into(),
            format!("\"{}\"", spark_sql_type(target)),
            // ponytail: the caller and parameter index are unknown here, so `sqlExpr` and
            // `paramIndex` stay generic; binders with exact params check before casting.
            format!("\"{}\"", crate::scalar::expr_sql_preview(&x)),
            format!("\"{}\"", spark_sql_type(&x.ty)),
        ])
        .into_status());
    }
    // Keep implicitly widened divisors atomic in deep division chains.
    // Explicit integer casts retain their provenance for aggregate proofs.
    if let (crate::logical::Kind::Lit(Literal::Int(i)), T::Double) = (&x.kind, target) {
        return crate::logical::Expr::lit(Literal::Double(f64::from(*i)));
    }
    crate::scalar::Func::Cast.definition().bind_with(
        vec![x],
        crate::scalar::Params::target(target.clone()),
        ctx,
    )
}

/// Spark `UpCastRule.canUpCast`. It uses numeric precedence, not ANSI comparison coercion.
/// Unlike `Cast.canANSIStoreAssign`, it takes two TIME precisions for an up-cast only when
/// they are equal, and any two qualifiers of one interval family always.
pub(crate) fn can_upcast(from: &T, to: &T) -> bool {
    match (from, to) {
        (T::Null, _)
        | (T::Timestamp, T::Long)
        | (T::Long, T::Timestamp)
        | (T::Date | T::Timestamp | T::TimestampNtz, T::Timestamp | T::TimestampNtz) => true,
        (T::YearMonthInterval(..), T::YearMonthInterval(..))
        | (T::DayTimeInterval(..), T::DayTimeInterval(..)) => true,
        (T::Time(p1), T::Time(p2)) => p1 == p2,
        // UpCastRule.scala:39-51: DATE and the timestamp family widen to a timestamp whose
        // fractional precision is at least the source's, across LTZ and NTZ.
        (T::Date, T::TimestampNanos { .. }) => true,
        (f, t) if timestamp_precision(f).zip(timestamp_precision(t)).is_some_and(|(a, b)| a <= b) => true,
        (T::YearMonthInterval(..) | T::DayTimeInterval(..) | T::Time(..), T::String) => true,
        // `UpCastRule`: a calendar interval up-casts only to itself and to STRING.
        (T::CalendarInterval, T::CalendarInterval | T::String) => true,
        (T::CalendarInterval, _) | (_, T::CalendarInterval) => false,
        (T::YearMonthInterval(..) | T::DayTimeInterval(..) | T::Time(..), _) => false,
        (T::Array(a, n), T::Array(b, m)) => (!n || *m) && can_upcast(a, b),
        (T::Map(k, a, n), T::Map(l, b, m)) => (!n || *m) && can_upcast(k, l) && can_upcast(a, b),
        (T::Struct(a), T::Struct(b)) => {
            a.len() == b.len()
                && a.iter().zip(b).all(|(x, y)| (!x.nullable || y.nullable) && can_upcast(&x.ty, &y.ty))
        }
        (T::Array(..) | T::Map(..) | T::Struct(..), _) => false,
        (_, T::String) => true,
        (T::Decimal(p, 0), i) if is_integral(i) => *p < integral_decimal(i).unwrap().0,
        (_, T::Decimal(p, s)) => {
            integral_decimal(from).is_some_and(|(q, t)| t <= *s && q as i8 - t <= *p as i8 - s)
        }
        (T::Decimal(..), _) => false,
        _ => from == to || is_numeric(from) && common_type(from, to, false).as_ref() == Some(to),
    }
}

/// Fractional-second precision of a timestamp type (`TimestampFamily.fractionalPrecision`).
pub(crate) fn timestamp_precision(t: &T) -> Option<u8> {
    match t {
        T::Timestamp | T::TimestampNtz => Some(6),
        T::TimestampNanos { precision, .. } => Some(*precision),
        _ => None,
    }
}

/// True when the temporal `to` is the tightest common type of itself and `from`, so casting
/// `from` to it loses nothing. This is not `can_upcast`: TIME(3) widens to TIME(6) here.
pub(crate) fn temporal_widens_to(from: &T, to: &T) -> bool {
    is_temporal_foundation(to) && tightest_common_type(from, to, false).as_ref() == Some(to)
}

pub fn is_string(t: &T) -> bool {
    matches!(t, T::String)
}

pub fn is_integral(t: &T) -> bool {
    matches!(t, T::Byte | T::Short | T::Int | T::Long)
}

pub fn is_fractional(t: &T) -> bool {
    matches!(t, T::Float | T::Double)
}

pub fn is_numeric(t: &T) -> bool {
    is_integral(t) || is_fractional(t) || matches!(t, T::Decimal(..))
}

pub fn is_temporal_foundation(t: &T) -> bool {
    matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..) | T::Time(..))
}

pub fn contains_temporal_foundation(t: &T) -> bool {
    match t {
        T::YearMonthInterval(..) | T::DayTimeInterval(..) | T::Time(..) => true,
        T::Array(e, _) => contains_temporal_foundation(e),
        T::Map(k, v, _) => contains_temporal_foundation(k) || contains_temporal_foundation(v),
        T::Struct(fields) => fields.iter().any(|f| contains_temporal_foundation(&f.ty)),
        _ => false,
    }
}

/// True when `t` is Spark's `CalendarIntervalType` or holds one at any depth.
pub fn contains_calendar_interval(t: &T) -> bool {
    match t {
        T::CalendarInterval => true,
        T::Array(e, _) => contains_calendar_interval(e),
        T::Map(k, v, _) => contains_calendar_interval(k) || contains_calendar_interval(v),
        T::Struct(fields) => fields.iter().any(|f| contains_calendar_interval(&f.ty)),
        _ => false,
    }
}

/// Whether `t` is or holds a string with an explicit collation (`T::CollatedString`). Only
/// the audited collation paths accept one; everything else fails closed with `U-collation`.
pub fn contains_collation(t: &T) -> bool {
    match t {
        T::CollatedString(_) => true,
        T::Array(e, _) => contains_collation(e),
        T::Map(k, v, _) => contains_collation(k) || contains_collation(v),
        T::Struct(fields) => fields.iter().any(|f| contains_collation(&f.ty)),
        _ => false,
    }
}

/// `t` with every collated string replaced by the default `STRING`: the same physical type.
pub fn strip_collation(t: &T) -> T {
    match t {
        T::CollatedString(_) => T::String,
        T::Array(e, n) => T::Array(Box::new(strip_collation(e)), *n),
        T::Map(k, v, n) => T::Map(Box::new(strip_collation(k)), Box::new(strip_collation(v)), *n),
        T::Struct(fields) => T::Struct(
            fields
                .iter()
                .map(|f| crate::ir::Field { name: f.name.clone(), ty: strip_collation(&f.ty), nullable: f.nullable })
                .collect(),
        ),
        other => other.clone(),
    }
}

pub fn contains_time(t: &T) -> bool {
    match t {
        T::Time(..) => true,
        T::Array(e, _) => contains_time(e),
        T::Map(k, v, _) => contains_time(k) || contains_time(v),
        T::Struct(fields) => fields.iter().any(|f| contains_time(&f.ty)),
        _ => false,
    }
}

/// Whether `t` is or holds a nanosecond timestamp. Only the audited casts, `typeof` and
/// same-type plumbing accept one; everything else fails closed with `U-type`.
pub fn contains_timestamp_nanos(t: &T) -> bool {
    match t {
        T::TimestampNanos { .. } => true,
        T::Array(e, _) => contains_timestamp_nanos(e),
        T::Map(k, v, _) => contains_timestamp_nanos(k) || contains_timestamp_nanos(v),
        T::Struct(fields) => fields.iter().any(|f| contains_timestamp_nanos(&f.ty)),
        _ => false,
    }
}

/// Converts a Spark logical `DataType` into a compact `JsonTypeNode` for JSON UDF payloads. A
/// nanosecond timestamp has no JSON encoding yet and is refused.
pub fn to_json_type_node(ty: &T) -> Result<crate::spark_kernels::JsonTypeNode, Status> {
    use crate::spark_kernels::JsonTypeNode as J;
    Ok(match ty {
        T::Null => J::Null,
        T::Boolean => J::Boolean,
        T::Byte => J::Byte,
        T::Short => J::Short,
        T::Int => J::Int,
        T::Long => J::Long,
        T::Float => J::Float,
        T::Double => J::Double,
        T::Decimal(p, s) => J::Decimal(*p, *s),
        T::String => J::String,
        // The JSON kernels read and write plain strings only.
        T::CollatedString(_) => return Err(crate::unsupported("collation", "collated string in a JSON schema")),
        T::Binary => J::Binary,
        T::Date => J::Date,
        T::Timestamp => J::Timestamp,
        T::TimestampNtz => J::TimestampNtz,
        T::Time(precision) => J::Time { precision: *precision },
        T::TimestampNanos { .. } => return Err(crate::unsupported("type", "nanosecond timestamp in JSON")),
        T::YearMonthInterval(start, end) => {
            J::YearMonthInterval { start: *start as u8, end: *end as u8 }
        }
        T::DayTimeInterval(start, end) => J::DayTimeInterval { start: *start as u8, end: *end as u8 },
        // The JSON kernels neither read nor write the calendar interval carrier.
        T::CalendarInterval => return Err(crate::unsupported("type", "INTERVAL in a JSON schema")),
        T::Array(e, _) => J::Array(Box::new(to_json_type_node(e)?)),
        T::Map(k, v, _) => {
            J::Map(Box::new(to_json_type_node(k)?), Box::new(to_json_type_node(v)?))
        }
        T::Struct(fields) => J::Struct(
            fields
                .iter()
                .map(|f| Ok((f.name.clone(), to_json_type_node(&f.ty)?)))
                .collect::<Result<_, Status>>()?,
        ),
    })
}

/// Decimal precision/scale an integral type converts to (Spark `DecimalType.forType`).
pub fn integral_decimal(t: &T) -> Option<(u8, i8)> {
    Some(match t {
        T::Byte => (3, 0),
        T::Short => (5, 0),
        T::Int => (10, 0),
        T::Long => (20, 0),
        T::Decimal(p, s) => (*p, *s),
        _ => return None,
    })
}

/// Spark `DataType.asNullable`: recursively marks container elements, map values, and struct fields nullable.
pub fn as_nullable(t: &T) -> T {
    match t {
        T::Array(e, _) => T::Array(Box::new(as_nullable(e)), true),
        T::Map(k, v, _) => T::Map(Box::new(as_nullable(k)), Box::new(as_nullable(v)), true),
        T::Struct(fields) => T::Struct(
            fields
                .iter()
                .map(|f| crate::ir::Field {
                    name: f.name.clone(),
                    ty: as_nullable(&f.ty),
                    nullable: true,
                })
                .collect(),
        ),
        _ => t.clone(),
    }
}

/// Spark `findTightestCommonType` (NO decimal-vs-decimal or decimal-vs-int/float widening;
/// struct field names must match case-insensitively).
/// Under `ansi == true`, `Float` + `Int`/`Long` widens to `Double`; under `ansi == false`,
/// `Float` + `Int`/`Long` widens to `Float` (matching Spark `TypeCoercionBase.findTightestCommonType`).
pub fn tightest_common_type(a: &T, b: &T, ansi: bool) -> Option<T> {
    if a == b {
        return Some(a.clone());
    }
    let rank = |t: &T| match t {
        T::Byte => Some(1),
        T::Short => Some(2),
        T::Int => Some(3),
        T::Long => Some(4),
        T::Float => Some(6),
        T::Double => Some(7),
        _ => None,
    };
    Some(match (a, b) {
        (T::Null, t) | (t, T::Null) => t.clone(),
        (T::Array(x, nx), T::Array(y, ny)) => {
            T::Array(Box::new(tightest_common_type(x, y, ansi)?), *nx || *ny)
        }
        (T::Map(k, x, nx), T::Map(l, y, ny)) => T::Map(
            Box::new(tightest_common_type(k, l, ansi)?),
            Box::new(tightest_common_type(x, y, ansi)?),
            *nx || *ny,
        ),
        (T::Struct(f1), T::Struct(f2)) if f1.len() == f2.len() => {
            let mut fields = Vec::with_capacity(f1.len());
            for (x, y) in f1.iter().zip(f2) {
                if !x.name.eq_ignore_ascii_case(&y.name) {
                    return None;
                }
                fields.push(crate::ir::Field {
                    name: x.name.clone(),
                    ty: tightest_common_type(&x.ty, &y.ty, ansi)?,
                    nullable: x.nullable || y.nullable,
                });
            }
            T::Struct(fields)
        }
        (T::Float, i) | (i, T::Float) if ansi && is_integral(i) => T::Double,
        // Spark `TypeCoercionHelper.findTightestCommonType`: Integral + Decimal(p, s) -> Decimal(p, s)
        // when Decimal(p, s) can hold the integral type without precision loss (`p - s >= int_digits`,
        // where Byte=3, Short=5, Int=10, Long=20).
        (i, T::Decimal(p, s)) | (T::Decimal(p, s), i)
            if is_integral(i) && can_upcast(i, &T::Decimal(*p, *s)) =>
        {
            T::Decimal(*p, *s)
        }
        (x, y) if rank(x).is_some() && rank(y).is_some() => {
            if rank(x) > rank(y) {
                x.clone()
            } else {
                y.clone()
            }
        }
        (T::Date, T::Timestamp | T::TimestampNtz) => b.clone(),
        (T::Timestamp | T::TimestampNtz, T::Date) => a.clone(),
        (T::YearMonthInterval(s1, e1), T::YearMonthInterval(s2, e2)) => {
            T::YearMonthInterval((*s1).min(*s2), (*e1).max(*e2))
        }
        (T::DayTimeInterval(s1, e1), T::DayTimeInterval(s2, e2)) => {
            T::DayTimeInterval((*s1).min(*s2), (*e1).max(*e2))
        }
        (T::Time(p1), T::Time(p2)) => T::Time((*p1).max(*p2)),
        _ => return None,
    })
}

/// Returns true if Spark's `findWiderTypeForTwo` (which promotes strings in Legacy or coerces
/// string-to-numeric/temporal in ANSI) would coerce `(a, b)` even though our `common_type` cannot.
pub fn spark_would_coerce_with_string(a: &T, b: &T, ansi: bool) -> bool {
    if a == b || *a == T::Null || *b == T::Null {
        return true;
    }
    match (a, b) {
        (T::Array(x, _), T::Array(y, _)) => spark_would_coerce_with_string(x, y, ansi),
        (T::Map(k1, v1, _), T::Map(k2, v2, _)) => {
            spark_would_coerce_with_string(k1, k2, ansi)
                && spark_would_coerce_with_string(v1, v2, ansi)
        }
        (T::Struct(f1), T::Struct(f2)) if f1.len() == f2.len() => f1.iter().zip(f2).all(|(x, y)| {
            x.name.eq_ignore_ascii_case(&y.name)
                && spark_would_coerce_with_string(&x.ty, &y.ty, ansi)
        }),
        (T::String, other) | (other, T::String) => {
            if ansi {
                // `AnsiStringPromotionTypeCoercion.findWiderTypeForString` also casts the string
                // to TIME, but never to an ANSI interval.
                is_numeric(other)
                    || matches!(other, T::Date | T::Timestamp | T::TimestampNtz | T::Boolean | T::Time(_))
            } else {
                // Legacy string promotion covers atomic types only, which excludes BINARY
                // here and `CalendarIntervalType` always.
                !is_complex(other) && !matches!(other, T::Binary | T::CalendarInterval)
            }
        }
        _ => common_type(a, b, ansi).is_some(),
    }
}

/// Returns true if Spark Legacy `TypeCoercion.stringPromotion` (`TypeCoercion.scala:112-118`)
/// can promote `t` to `STRING` when a `STRING` sibling is present (excludes `BOOLEAN`, `BINARY`,
/// and complex types).
pub fn spark_can_promote_to_string_legacy(t: &T) -> bool {
    !is_complex(t) && !matches!(t, T::Boolean | T::Binary | T::CalendarInterval)
}

/// Result of checking Spark's multi-argument `findWiderCommonType(tys)` when our
/// `common_type` fold returns `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparkMultiTypeCompat {
    /// Spark provably merges `tys` (e.g. via Legacy string promotion or ANSI string coercion),
    /// even though our `common_type` does not yet lower it.
    Compatible,
    /// Spark provably returns `None` (`DATA_DIFF_TYPES`), independent of argument order.
    Incompatible,
    /// Compatibility is not proven here; callers must fail closed with `UNIMPLEMENTED`
    /// immediately without masking potential type mismatches.
    Unknown,
}

/// Given a set of branch/list types `tys` that failed our `common_type` fold, classifies
/// whether Spark's `findWiderCommonType(tys)` is `Compatible`, `Incompatible`, or `Unknown`,
/// independent of argument order.
pub fn spark_multi_type_compat(tys: &[&T], ansi: bool) -> SparkMultiTypeCompat {
    let non_null = || tys.iter().copied().filter(|t| **t != T::Null);
    let has_string = non_null().any(|t| *t == T::String);
    let has_boolean = non_null().any(|t| *t == T::Boolean);
    let has_interval = non_null().any(|t| matches!(t, T::YearMonthInterval(..) | T::DayTimeInterval(..)));
    let has_time = non_null().any(|t| matches!(t, T::Time(..)));
    let has_complex = non_null().any(is_complex);

    // Complex types can never unify with non-matching outer kinds (e.g. Array + Interval/Int/Map/Struct)
    // in either ANSI or Legacy mode.
    if has_complex {
        let same_outer_kind = non_null().all(|t| matches!(t, T::Array(..)))
            || non_null().all(|t| matches!(t, T::Map(..)))
            || non_null().all(|t| matches!(t, T::Struct(..)));
        return if same_outer_kind {
            SparkMultiTypeCompat::Unknown
        } else {
            SparkMultiTypeCompat::Incompatible
        };
    }

    // `CalendarIntervalType` is not atomic: no coercion rule widens it with another type, in
    // either mode (`coalesce(make_interval(1), '1 day')` is DATA_DIFF_TYPES with ANSI off too).
    if non_null().any(|t| *t == T::CalendarInterval) {
        return if non_null().all(|t| *t == T::CalendarInterval) {
            SparkMultiTypeCompat::Unknown
        } else {
            SparkMultiTypeCompat::Incompatible
        };
    }

    if !ansi {
        if has_string {
            return if non_null().all(spark_can_promote_to_string_legacy) {
                SparkMultiTypeCompat::Compatible
            } else {
                // Legacy `TypeCoercion.stringPromotion` rejects BOOLEAN and BINARY alongside STRING.
                SparkMultiTypeCompat::Incompatible
            };
        }
        // Without STRING in Legacy mode, BOOLEAN never widens with any other non-NULL type,
        // and intervals/TIME never widen across families or with non-matching scalar types.
        if (has_boolean && non_null().any(|t| *t != T::Boolean)) || has_interval || has_time {
            return SparkMultiTypeCompat::Incompatible;
        }
        return SparkMultiTypeCompat::Unknown;
    }

    // ANSI mode: intervals never unify with non-interval types (not even STRING), nor YM with DT.
    if has_interval {
        return SparkMultiTypeCompat::Incompatible;
    }
    // ANSI mode: TIME can only potentially unify with TIME or STRING; any other non-Null
    // type (e.g. INT in `COALESCE(CAST(NULL AS TIME), 1, '1')`) guarantees DATA_DIFF_TYPES.
    if has_time {
        return if non_null().any(|t| !matches!(t, T::Time(..) | T::String)) {
            SparkMultiTypeCompat::Incompatible
        } else {
            SparkMultiTypeCompat::Unknown
        };
    }
    // ANSI mode: BOOLEAN can only widen with BOOLEAN, NULL, or STRING (Spark ANSI coerces
    // STRING to BOOLEAN, e.g. `COALESCE(TRUE, '1') -> true`). Mixing BOOLEAN with any other
    // type (e.g. INT in `CASE WHEN 1 THEN 1 ELSE TRUE END`) guarantees DATA_DIFF_TYPES.
    if has_boolean {
        return if non_null().any(|t| !matches!(t, T::Boolean | T::String)) {
            SparkMultiTypeCompat::Incompatible
        } else {
            SparkMultiTypeCompat::Compatible
        };
    }
    // ANSI mode: STRING merges with a single mutually-compatible numeric/date/timestamp/binary family.
    if has_string {
        let common_other = non_null()
            .filter(|t| **t != T::String)
            .try_fold(T::Null, |acc, t| common_type(&acc, t, true));
        if let Some(c) = common_other
            && (is_numeric(&c) || matches!(c, T::Date | T::Timestamp | T::TimestampNtz | T::Binary))
        {
            return SparkMultiTypeCompat::Compatible;
        }
    }
    SparkMultiTypeCompat::Unknown
}

/// Structural equality requiring matching struct field names (case-insensitive) while ignoring
/// container/field nullability flags.
pub fn same_type_ignore_nullability(a: &T, b: &T) -> bool {
    match (a, b) {
        (T::Array(x, _), T::Array(y, _)) => same_type_ignore_nullability(x, y),
        (T::Map(k1, v1, _), T::Map(k2, v2, _)) => {
            same_type_ignore_nullability(k1, k2) && same_type_ignore_nullability(v1, v2)
        }
        (T::Struct(f1), T::Struct(f2)) => {
            f1.len() == f2.len()
                && f1.iter().zip(f2).all(|(x, y)| {
                    x.name.eq_ignore_ascii_case(&y.name)
                        && same_type_ignore_nullability(&x.ty, &y.ty)
                })
        }
        _ => a == b,
    }
}

/// Spark `findTightestCommonType` + decimal widening, for set ops, CASE and coalesce.
pub fn common_type(a: &T, b: &T, ansi: bool) -> Option<T> {
    if a == b {
        return Some(a.clone());
    }
    let rank = |t: &T| match t {
        T::Byte => Some(1),
        T::Short => Some(2),
        T::Int => Some(3),
        T::Long => Some(4),
        T::Float => Some(6),
        T::Double => Some(7),
        _ => None,
    };
    Some(match (a, b) {
        (T::Null, t) | (t, T::Null) => t.clone(),
        (T::Array(x, nx), T::Array(y, ny)) => T::Array(Box::new(common_type(x, y, ansi)?), *nx || *ny),
        (T::Map(k, x, nx), T::Map(l, y, ny)) => {
            T::Map(Box::new(common_type(k, l, ansi)?), Box::new(common_type(x, y, ansi)?), *nx || *ny)
        }
        (T::Struct(f1), T::Struct(f2)) if f1.len() == f2.len() => {
            let mut fields = Vec::with_capacity(f1.len());
            for (a, b) in f1.iter().zip(f2) {
                if !a.name.eq_ignore_ascii_case(&b.name) {
                    return None;
                }
                fields.push(crate::ir::Field {
                    name: a.name.clone(),
                    ty: common_type(&a.ty, &b.ty, ansi)?,
                    nullable: a.nullable || b.nullable,
                });
            }
            T::Struct(fields)
        }
        (T::Float, i) | (i, T::Float) if ansi && is_integral(i) => T::Double,
        (T::Decimal(..), f) | (f, T::Decimal(..)) if is_fractional(f) => T::Double,
        (x, y) if matches!(x, T::Decimal(..)) || matches!(y, T::Decimal(..)) => {
            let (p1, s1) = integral_decimal(x)?;
            let (p2, s2) = integral_decimal(y)?;
            let s = s1.max(s2);
            let int = (p1 as i16 - s1 as i16).max(p2 as i16 - s2 as i16);
            let p = (int + s as i16).min(38) as u8;
            T::Decimal(p, s.min((38 - int) as i8))
        }
        (x, y) if rank(x).is_some() && rank(y).is_some() => {
            if rank(x) > rank(y) {
                x.clone()
            } else {
                y.clone()
            }
        }
        (T::Date, T::Timestamp | T::TimestampNtz) => b.clone(),
        (T::Timestamp | T::TimestampNtz, T::Date) => a.clone(),
        (T::YearMonthInterval(s1, e1), T::YearMonthInterval(s2, e2)) => {
            T::YearMonthInterval((*s1).min(*s2), (*e1).max(*e2))
        }
        (T::DayTimeInterval(s1, e1), T::DayTimeInterval(s2, e2)) => {
            T::DayTimeInterval((*s1).min(*s2), (*e1).max(*e2))
        }
        (T::Time(p1), T::Time(p2)) => T::Time((*p1).max(*p2)),
        _ => return None,
    })
}

/// GooseDB SQL type for a Spark type.
pub fn goose_type(t: &T) -> Result<String, Status> {
    Ok(match t {
        T::Null => "INTEGER".into(), // ponytail: untyped NULL needs some type; INTEGER is cheapest.
        T::Boolean => "BOOLEAN".into(),
        T::Byte => "TINYINT".into(),
        T::Short => "SMALLINT".into(),
        T::Int => "INTEGER".into(),
        T::Long => "BIGINT".into(),
        T::Float => "REAL".into(),
        T::Double => "DOUBLE".into(),
        T::Decimal(p, s) => format!("DECIMAL({p}, {s})"),
        T::String | T::CollatedString(_) => "VARCHAR".into(),
        T::Binary => "BLOB".into(),
        T::Date => "DATE".into(),
        T::Timestamp => "TIMESTAMPTZ".into(),
        T::TimestampNtz => "TIMESTAMP".into(),
        T::YearMonthInterval(..) => "INTEGER".into(),
        T::DayTimeInterval(..) | T::Time(..) => "BIGINT".into(),
        // The 16-byte carrier of `spark_kernels::CalendarInterval`.
        T::CalendarInterval => "BLOB".into(),
        T::TimestampNanos { .. } => "DECIMAL(22, 0)".into(),
        T::Array(..) | T::Map(..) | T::Struct(_) => "VARIANT".into(),
    })
}

/// Spark's lowercase catalog string for a type (`DataType.catalogString`), used by `typeof()`.
pub fn spark_simple_type(t: &T) -> String {
    match t {
        T::Null => "void".into(),
        T::Boolean => "boolean".into(),
        T::Byte => "tinyint".into(),
        T::Short => "smallint".into(),
        T::Int => "int".into(),
        T::Long => "bigint".into(),
        T::Float => "float".into(),
        T::Double => "double".into(),
        T::Decimal(p, s) => format!("decimal({p},{s})"),
        T::String => "string".into(),
        T::CollatedString(c) => format!("string collate {}", c.name()),
        T::Binary => "binary".into(),
        T::Date => "date".into(),
        T::Timestamp => "timestamp".into(),
        T::TimestampNtz => "timestamp_ntz".into(),
        T::YearMonthInterval(s, e) => {
            if s == e {
                format!("interval {}", s.as_str())
            } else {
                format!("interval {} to {}", s.as_str(), e.as_str())
            }
        }
        T::DayTimeInterval(s, e) => {
            if s == e {
                format!("interval {}", s.as_str())
            } else {
                format!("interval {} to {}", s.as_str(), e.as_str())
            }
        }
        T::Time(p) => format!("time({p})"),
        T::CalendarInterval => "interval".into(),
        T::TimestampNanos { precision, ntz } => {
            format!("timestamp_{}({precision})", if *ntz { "ntz" } else { "ltz" })
        }
        T::Array(e, _) => format!("array<{}>", spark_simple_type(e)),
        T::Map(k, v, _) => format!("map<{},{}>", spark_simple_type(k), spark_simple_type(v)),
        T::Struct(fields) => format!(
            "struct<{}>",
            fields
                .iter()
                .map(|f| format!("{}:{}", f.name, spark_simple_type(&f.ty)))
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}

/// Spark's SQL name for a type, as it appears in generated column names.
pub fn spark_sql_type(t: &T) -> String {
    match t {
        T::Null => "VOID".into(),
        T::Boolean => "BOOLEAN".into(),
        T::Byte => "TINYINT".into(),
        T::Short => "SMALLINT".into(),
        T::Int => "INT".into(),
        T::Long => "BIGINT".into(),
        T::Float => "FLOAT".into(),
        T::Double => "DOUBLE".into(),
        T::Decimal(p, s) => format!("DECIMAL({p},{s})"),
        T::String => "STRING".into(),
        T::CollatedString(c) => format!("STRING COLLATE {}", c.name()),
        T::Binary => "BINARY".into(),
        T::Date => "DATE".into(),
        T::Timestamp => "TIMESTAMP".into(),
        T::TimestampNtz => "TIMESTAMP_NTZ".into(),
        T::YearMonthInterval(s, e) => {
            if s == e {
                format!("INTERVAL {}", s.as_str().to_ascii_uppercase())
            } else {
                format!(
                    "INTERVAL {} TO {}",
                    s.as_str().to_ascii_uppercase(),
                    e.as_str().to_ascii_uppercase()
                )
            }
        }
        T::DayTimeInterval(s, e) => {
            if s == e {
                format!("INTERVAL {}", s.as_str().to_ascii_uppercase())
            } else {
                format!(
                    "INTERVAL {} TO {}",
                    s.as_str().to_ascii_uppercase(),
                    e.as_str().to_ascii_uppercase()
                )
            }
        }
        T::Time(p) => format!("TIME({p})"),
        T::CalendarInterval => "INTERVAL".into(),
        T::TimestampNanos { precision, ntz } => {
            format!("TIMESTAMP_{}({precision})", if *ntz { "NTZ" } else { "LTZ" })
        }
        T::Array(e, _) => format!("ARRAY<{}>", spark_sql_type(e)),
        T::Map(k, v, _) => format!("MAP<{}, {}>", spark_sql_type(k), spark_sql_type(v)),
        T::Struct(fields) => format!(
            "STRUCT<{}>",
            fields
                .iter()
                .map(|f| format!(
                    "{}: {}{}",
                    f.name,
                    spark_sql_type(&f.ty),
                    if f.nullable { "" } else { " NOT NULL" }
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Spark type for a GooseDB output column.
pub fn from_arrow(t: &A) -> Result<T, Status> {
    Ok(match t {
        A::Null => T::Null,
        A::Boolean => T::Boolean,
        A::Int8 => T::Byte,
        A::Int16 => T::Short,
        A::Int32 => T::Int,
        A::Int64 => T::Long,
        A::Float32 => T::Float,
        A::Float64 => T::Double,
        A::Decimal128(p, s) => T::Decimal(*p, *s),
        A::Utf8 | A::LargeUtf8 | A::Utf8View => T::String,
        A::Binary | A::LargeBinary | A::BinaryView => T::Binary,
        A::Date32 => T::Date,
        A::Timestamp(_, Some(_)) => T::Timestamp,
        A::Timestamp(_, None) => T::TimestampNtz,
        A::Interval(IntervalUnit::YearMonth) => {
            T::YearMonthInterval(YearMonthField::Year, YearMonthField::Month)
        }
        A::Duration(ATU::Microsecond) => {
            T::DayTimeInterval(DayTimeField::Day, DayTimeField::Second)
        }
        A::Time64(ATU::Nanosecond) => T::Time(6),
        A::List(f) | A::LargeList(f) | A::FixedSizeList(f, _) => {
            T::Array(Box::new(from_arrow(f.data_type())?), f.is_nullable())
        }
        A::Struct(fields) => T::Struct(
            fields
                .iter()
                .map(|f| {
                    Ok(crate::ir::Field {
                        name: f.name().clone(),
                        ty: from_arrow(f.data_type())?,
                        nullable: f.is_nullable(),
                    })
                })
                .collect::<Result<_, Status>>()?,
        ),
        A::Map(entries, _) => match entries.data_type() {
            A::Struct(kv) if kv.len() == 2 => T::Map(
                Box::new(from_arrow(kv[0].data_type())?),
                Box::new(from_arrow(kv[1].data_type())?),
                kv[1].is_nullable(),
            ),
            other => return Err(crate::unsupported("local", format!("GooseDB map entries {other}"))),
        },
        other => return Err(crate::unsupported("local", format!("GooseDB column type {other}"))),
    })
}

/// Returns true if `t` is a complex (`ARRAY`, `STRUCT`, or `MAP`) type.
pub fn is_complex(t: &T) -> bool {
    matches!(t, T::Array(..) | T::Struct(_) | T::Map(..))
}

/// Returns true if `t` is a `MAP` or recursively contains a `MAP` type.
pub fn contains_map(t: &T) -> bool {
    match t {
        T::Map(..) => true,
        T::Array(e, _) => contains_map(e),
        T::Struct(fields) => fields.iter().any(|f| contains_map(&f.ty)),
        _ => false,
    }
}

/// Spark `OrderUtils.isOrderable` / `RowOrdering.isOrderable`:
/// recursively orderable (scalars with valid decimal precision/scale, and `ARRAY`/`STRUCT`
/// containing no `MAP` anywhere inside).
pub fn is_orderable_type(t: &T) -> bool {
    match t {
        // Spark `CalendarIntervalType` extends `DataType` directly and has no ordering.
        T::Map(..) | T::CalendarInterval => false,
        T::Array(e, _) => is_orderable_type(e),
        T::Struct(fields) => fields.iter().all(|f| is_orderable_type(&f.ty)),
        T::Decimal(p, s) => (1..=38).contains(p) && *s >= 0 && *s <= *p as i8,
        _ => true,
    }
}

/// Spark equatable types (`=`, `!=`, `<=>`, `IN`, `JOIN`, `DISTINCT`, `UNION DISTINCT`,
/// `INTERSECT`, `EXCEPT`, `MIN`, `MAX`): identical to `is_orderable_type` in Spark 4.3.0.
pub fn is_equatable_type(t: &T) -> bool {
    is_orderable_type(t)
}

/// Spark groupable types (`GROUP BY`, `COUNT(DISTINCT ...)`, etc.):
/// orderable types PLUS `MAP` (and `ARRAY`/`STRUCT` containing `MAP`), provided map keys are orderable.
pub fn is_groupable_type(t: &T) -> bool {
    match t {
        // Grouping by the binary carrier is not proven against Spark's interval hashing.
        T::CalendarInterval => false,
        T::Map(k, v, _) => is_orderable_type(k) && is_groupable_type(v),
        T::Array(e, _) => is_groupable_type(e),
        T::Struct(fields) => fields.iter().all(|f| is_groupable_type(&f.ty)),
        T::Decimal(p, s) => (1..=38).contains(p) && *s >= 0 && *s <= *p as i8,
        _ => true,
    }
}

/// Spark `DataType.equalsIgnoreNameAndCompatibleNullability` / positional structural equality
/// ignoring struct field names and container nullability flags.
pub fn same_type_ignore_names(a: &T, b: &T) -> bool {
    match (a, b) {
        (T::Array(x, _), T::Array(y, _)) => same_type_ignore_names(x, y),
        (T::Map(k1, v1, _), T::Map(k2, v2, _)) => {
            same_type_ignore_names(k1, k2) && same_type_ignore_names(v1, v2)
        }
        (T::Struct(f1), T::Struct(f2)) => {
            f1.len() == f2.len()
                && f1.iter().zip(f2).all(|(x, y)| same_type_ignore_names(&x.ty, &y.ty))
        }
        _ => a == b,
    }
}

/// Builds a recursive `MapSortNode` descriptor for a Spark type.
pub fn map_sort_node(ty: &T) -> crate::spark_kernels::MapSortNode {
    use crate::spark_kernels::MapSortNode;
    if !contains_map(ty) {
        return MapSortNode::Pass;
    }
    match ty {
        T::Map(_, v, _) => MapSortNode::Map {
            value: Box::new(map_sort_node(v)),
        },
        T::Array(e, _) => MapSortNode::Array(Box::new(map_sort_node(e))),
        T::Struct(fields) => MapSortNode::Struct(fields.iter().map(|f| map_sort_node(&f.ty)).collect()),
        _ => MapSortNode::Pass,
    }
}

/// Returns `Some(node)` if `from -> to` is a Spark complex cast the widen kernel rewrites
/// without failing on a valid value: a no-op or widening up-cast, or an explicit cast that
/// truncates a TIME precision or an interval qualifier. It checks `resolvableNullability` and
/// forbids lossy or truncating conversions inside `MAP` keys.
pub fn complex_widen_node(
    from: &T,
    to: &T,
    in_map_key: bool,
) -> Option<crate::spark_kernels::ComplexWidenNode> {
    use crate::spark_kernels::ComplexWidenNode;
    if from == to || *from == T::Null {
        return Some(ComplexWidenNode::Pass);
    }
    match (from, to) {
        (T::Array(e1, n1), T::Array(e2, n2)) => {
            if *n1 && !*n2 {
                return None;
            }
            if **e1 == T::Null {
                return Some(ComplexWidenNode::Pass);
            }
            Some(ComplexWidenNode::Array(Box::new(complex_widen_node(e1, e2, in_map_key)?)))
        }
        (T::Struct(f1), T::Struct(f2)) => {
            if f1.len() != f2.len() {
                return None;
            }
            let mut nodes = Vec::with_capacity(f1.len());
            for (a, b) in f1.iter().zip(f2) {
                if a.nullable && !b.nullable {
                    return None;
                }
                nodes.push(complex_widen_node(&a.ty, &b.ty, in_map_key)?);
            }
            Some(ComplexWidenNode::Struct(nodes))
        }
        (T::Map(k1, v1, n1), T::Map(k2, v2, n2)) => {
            if *n1 && !*n2 {
                return None;
            }
            if **k1 == T::Null && **v1 == T::Null {
                return Some(ComplexWidenNode::Pass);
            }
            let key = complex_widen_node(k1, k2, true)?;
            let value = complex_widen_node(v1, v2, in_map_key)?;
            Some(ComplexWidenNode::Map {
                key: Box::new(key),
                value: Box::new(value),
            })
        }
        (T::Byte, T::Short | T::Int | T::Long)
        | (T::Short, T::Int | T::Long)
        | (T::Int, T::Long)
        | (T::Float, T::Double) => Some(ComplexWidenNode::Pass),
        (T::Byte | T::Short, T::Float) => Some(ComplexWidenNode::IntToFloat32),
        (T::Int | T::Long, T::Float) if !in_map_key => Some(ComplexWidenNode::IntToFloat32),
        (T::Byte | T::Short | T::Int, T::Double) => Some(ComplexWidenNode::IntToFloat64),
        (T::Long, T::Double) if !in_map_key => Some(ComplexWidenNode::IntToFloat64),
        (T::Byte | T::Short | T::Int | T::Long, T::Decimal(p, s))
            if (1..=38).contains(p) && *s >= 0 && can_upcast(from, to) =>
        {
            Some(ComplexWidenNode::IntToDecimal(*s))
        }
        (T::Decimal(p1, s1), T::Decimal(p2, s2))
            if (1..=38).contains(p1)
                && (1..=38).contains(p2)
                && *s1 >= 0
                && *s2 >= *s1
                && (*p1 as i16 - *s1 as i16) <= (*p2 as i16 - *s2 as i16) =>
        {
            if s1 == s2 {
                Some(ComplexWidenNode::Pass)
            } else {
                Some(ComplexWidenNode::DecimalToDecimal {
                    from_scale: *s1,
                    to_scale: *s2,
                })
            }
        }
        (T::Decimal(p, s), T::Double)
            if !in_map_key && (1..=38).contains(p) && *s >= 0 && *s <= *p as i8 =>
        {
            Some(ComplexWidenNode::DecimalToFloat64)
        }
        // Spark inserts a `Cast` between temporal precisions and interval qualifiers, and that
        // cast truncates to the target's last field: an interval may hold a value finer than
        // its own qualifier (`CAST(80.654321BD AS INTERVAL HOUR TO MINUTE)`), so only a target
        // ending in the finest field keeps every value. A truncated map key could collide
        // with another key, so that stays unsupported.
        (T::Time(_), T::Time(9)) => Some(ComplexWidenNode::Pass),
        (T::Time(_), T::Time(p)) if !in_map_key && *p < 9 => Some(ComplexWidenNode::TimeTruncate(*p)),
        (T::YearMonthInterval(..), T::YearMonthInterval(_, YearMonthField::Month)) => {
            Some(ComplexWidenNode::Pass)
        }
        (T::YearMonthInterval(..), T::YearMonthInterval(_, YearMonthField::Year)) if !in_map_key => {
            Some(ComplexWidenNode::YmTruncateToYear)
        }
        (T::DayTimeInterval(..), T::DayTimeInterval(_, DayTimeField::Second)) => {
            Some(ComplexWidenNode::Pass)
        }
        (T::DayTimeInterval(..), T::DayTimeInterval(_, end)) if !in_map_key => {
            Some(ComplexWidenNode::DtTruncate(*end as u8))
        }
        _ => None,
    }
}

/// Merge nullability flags of two structurally identical types (`same_type_ignore_names(a, b)`),
/// keeping `a`'s struct field names.
pub fn merge_same_type_nullability(a: &T, b: &T) -> Option<T> {
    if !same_type_ignore_names(a, b) {
        return None;
    }
    Some(match (a, b) {
        (T::Array(x, nx), T::Array(y, ny)) => {
            T::Array(Box::new(merge_same_type_nullability(x, y)?), *nx || *ny)
        }
        (T::Map(k1, v1, n1), T::Map(k2, v2, n2)) => T::Map(
            Box::new(merge_same_type_nullability(k1, k2)?),
            Box::new(merge_same_type_nullability(v1, v2)?),
            *n1 || *n2,
        ),
        (T::Struct(f1), T::Struct(f2)) => T::Struct(
            f1.iter()
                .zip(f2)
                .map(|(x, y)| {
                    Some(crate::ir::Field {
                        name: x.name.clone(),
                        ty: merge_same_type_nullability(&x.ty, &y.ty)?,
                        nullable: x.nullable || y.nullable,
                    })
                })
                .collect::<Option<Vec<_>>>()?,
        ),
        _ => a.clone(),
    })
}

/// Arrow type PySpark expects for a Spark type (preserving logical struct field names).
pub fn to_arrow(t: &T, session_tz: &str) -> Result<A, Status> {
    to_arrow_inner(t, session_tz, false)
}

/// Arrow `Field` preserving Spark field metadata (including `SPARK::time::precision` for `Time(p)`).
pub fn to_arrow_field(
    name: impl Into<String>,
    t: &T,
    nullable: bool,
    session_tz: &str,
) -> Result<arrow_schema::Field, Status> {
    to_arrow_field_inner(name, t, nullable, session_tz, false)
}

/// Physical Arrow `Field` with deduplicated nested struct names and Spark field metadata.
pub fn to_arrow_field_physical(
    name: impl Into<String>,
    t: &T,
    nullable: bool,
    session_tz: &str,
) -> Result<arrow_schema::Field, Status> {
    to_arrow_field_inner(name, t, nullable, session_tz, true)
}

fn to_arrow_field_inner(
    name: impl Into<String>,
    t: &T,
    nullable: bool,
    session_tz: &str,
    dedup_struct_fields: bool,
) -> Result<arrow_schema::Field, Status> {
    let field = arrow_schema::Field::new(
        name,
        to_arrow_inner(t, session_tz, dedup_struct_fields)?,
        nullable,
    );
    if let T::Time(p) = t {
        Ok(field.with_metadata(std::collections::HashMap::from([(
            TIME_PRECISION_METADATA_KEY.to_string(),
            p.to_string(),
        )])))
    } else {
        Ok(field)
    }
}

fn to_arrow_inner(t: &T, session_tz: &str, dedup_struct_fields: bool) -> Result<A, Status> {
    use arrow_schema::Field as F;
    Ok(match t {
        T::Null => A::Null,
        T::Boolean => A::Boolean,
        T::Byte => A::Int8,
        T::Short => A::Int16,
        T::Int => A::Int32,
        T::Long => A::Int64,
        T::Float => A::Float32,
        T::Double => A::Float64,
        T::Decimal(p, s) => A::Decimal128(*p, *s),
        // Spark `ArrowUtils.toArrowType`: every `StringType` is Utf8 whatever its collation.
        T::String | T::CollatedString(_) => A::Utf8,
        T::Binary => A::Binary,
        T::Date => A::Date32,
        T::Timestamp => A::Timestamp(ATU::Microsecond, Some(session_tz.into())),
        T::TimestampNtz => A::Timestamp(ATU::Microsecond, None),
        T::YearMonthInterval(..) => A::Interval(IntervalUnit::YearMonth),
        T::DayTimeInterval(..) => A::Duration(ATU::Microsecond),
        T::Time(_) => A::Time64(ATU::Nanosecond),
        // Spark `ArrowUtils.toArrowType(CalendarIntervalType)`.
        T::CalendarInterval => A::Interval(IntervalUnit::MonthDayNano),
        // Spark's Arrow `Timestamp(NANOSECOND)` output is not implemented yet.
        T::TimestampNanos { .. } => {
            return Err(crate::unsupported("type", "nanosecond timestamp result column"));
        }
        T::Array(e, null) => A::List(std::sync::Arc::new(to_arrow_field_inner(
            "element",
            e,
            *null,
            session_tz,
            dedup_struct_fields,
        )?)),
        T::Struct(fields) => {
            let names: Vec<String> = if dedup_struct_fields {
                let mut counts: std::collections::HashMap<&str, usize> =
                    std::collections::HashMap::with_capacity(fields.len());
                for f in fields {
                    *counts.entry(f.name.as_str()).or_insert(0) += 1;
                }
                let mut next_idx: std::collections::HashMap<&str, usize> =
                    std::collections::HashMap::new();
                fields
                    .iter()
                    .map(|f| {
                        if counts[f.name.as_str()] > 1 {
                            let idx = next_idx.entry(f.name.as_str()).or_insert(0);
                            let out = format!("{}_{}", f.name, *idx);
                            *idx += 1;
                            out
                        } else {
                            f.name.clone()
                        }
                    })
                    .collect()
            } else {
                fields.iter().map(|f| f.name.clone()).collect()
            };
            A::Struct(
                fields
                    .iter()
                    .zip(names)
                    .map(|(f, name)| {
                        to_arrow_field_inner(name, &f.ty, f.nullable, session_tz, dedup_struct_fields)
                    })
                    .collect::<Result<Vec<_>, Status>>()?
                    .into(),
            )
        }
        T::Map(k, v, null) => {
            let entries = F::new(
                "entries",
                A::Struct(
                    vec![
                        to_arrow_field_inner("key", k, false, session_tz, dedup_struct_fields)?,
                        to_arrow_field_inner("value", v, *null, session_tz, dedup_struct_fields)?,
                    ]
                    .into(),
                ),
                false,
            );
            A::Map(std::sync::Arc::new(entries), false)
        }
    })
}

// --- literals ------------------------------------------------------------------------

fn lit(ty: T, name: String, null: bool) -> RExpr {
    RExpr { ty, nullable: null, name }
}

fn typed(ty: T, name: String) -> Result<RExpr, Status> {
    goose_type(&ty)?;
    Ok(lit(ty, name, false))
}

pub(crate) fn literal(l: &Literal) -> Result<RExpr, Status> {
    use Literal as L;
    match l {
        L::Null(T::Null) => Ok(lit(T::Null, "NULL".into(), true)),
        L::Null(t) => {
            goose_type(t)?;
            Ok(lit(t.clone(), "NULL".into(), true))
        }
        L::Boolean(b) => typed(T::Boolean, b.to_string()),
        L::Byte(v) => typed(T::Byte, v.to_string()),
        L::Short(v) => typed(T::Short, v.to_string()),
        L::Int(v) => typed(T::Int, v.to_string()),
        L::Long(v) => typed(T::Long, v.to_string()),
        L::Float(v) => float(T::Float, format!("{v:?}")),
        L::Double(v) => float(T::Double, format!("{v:?}")),
        L::Decimal { value, precision, scale } => {
            let s = decimal_str(*value, *scale);
            typed(T::Decimal(*precision, *scale), s)
        }
        L::String(s) => typed(T::String, s.clone()),
        L::Binary(bytes) => {
            use std::fmt::Write;
            let mut s = String::with_capacity(bytes.len() * 2 + 3);
            s.push_str("X'");
            for b in bytes {
                let _ = write!(&mut s, "{b:02X}");
            }
            s.push('\'');
            typed(T::Binary, s)
        }
        L::Date(d) => {
            let s = civil_date(*d as i64);
            typed(T::Date, format!("DATE '{s}'"))
        }
        L::Timestamp(us) | L::LocalTimestamp(us) => {
            let s = civil_ts(*us);
            // ponytail: LTZ literal text is UTC; matches the server's UTC session zone only.
            typed(T::Timestamp, format!("TIMESTAMP '{s}'"))
        }
        L::TimestampNtz(us) => {
            let s = civil_ts(*us);
            typed(T::TimestampNtz, format!("TIMESTAMP_NTZ '{s}'"))
        }
        L::YearMonthInterval { months, start, end } => {
            typed(T::YearMonthInterval(*start, *end), format_ym_ansi(*months, *start, *end))
        }
        L::DayTimeInterval { micros, start, end } => {
            typed(T::DayTimeInterval(*start, *end), format_dt_ansi(*micros, *start, *end))
        }
        L::Time { nanos, precision } => {
            typed(T::Time(*precision), format!("TIME '{}'", format_time_sql(*nanos, *precision)))
        }
        // Spark `Literal.sql`: `INTERVAL '<CalendarInterval.toString>'`.
        L::CalendarInterval { months, days, micros } => {
            let value =
                crate::spark_kernels::CalendarInterval { months: *months, days: *days, micros: *micros };
            typed(T::CalendarInterval, format!("INTERVAL '{value}'"))
        }
        L::TimestampNanos { nanos, precision, ntz } => typed(
            T::TimestampNanos { precision: *precision, ntz: *ntz },
            format!("TIMESTAMP_{} '{}'", if *ntz { "NTZ" } else { "LTZ" }, civil_ts_nanos(*nanos, *precision)),
        ),
        L::LocalTimestampNanos { nanos, precision } => typed(
            T::TimestampNanos { precision: *precision, ntz: false },
            format!("TIMESTAMP_LTZ '{}'", civil_ts_nanos(*nanos, *precision)),
        ),
    }
}

pub(crate) fn format_ym_ansi(months: i32, start: YearMonthField, end: YearMonthField) -> String {
    let sign = if months < 0 { "-" } else { "" };
    let abs = months.unsigned_abs();
    match (start, end) {
        (YearMonthField::Year, YearMonthField::Year) => {
            format!("INTERVAL '{sign}{}' YEAR", abs / 12)
        }
        (YearMonthField::Month, YearMonthField::Month) => {
            format!("INTERVAL '{months}' MONTH")
        }
        _ => format!("INTERVAL '{sign}{}-{}' YEAR TO MONTH", abs / 12, abs % 12),
    }
}

pub(crate) fn format_dt_ansi(micros: i64, start: DayTimeField, end: DayTimeField) -> String {
    const US_PER_SEC: u64 = 1_000_000;
    const US_PER_MIN: u64 = 60 * US_PER_SEC;
    const US_PER_HOUR: u64 = 60 * US_PER_MIN;
    const US_PER_DAY: u64 = 24 * US_PER_HOUR;

    let sign = if micros < 0 { "-" } else { "" };
    let mut rest = micros.unsigned_abs();
    let mut body = String::from(sign);
    let fmt_sec = |us: u64| -> String {
        let secs = us / US_PER_SEC;
        let frac = us % US_PER_SEC;
        if frac == 0 {
            format!("{secs:02}")
        } else {
            let f = format!("{frac:06}");
            format!("{secs:02}.{}", f.trim_end_matches('0'))
        }
    };
    match start {
        DayTimeField::Day => {
            body.push_str(&(rest / US_PER_DAY).to_string());
            rest %= US_PER_DAY;
        }
        DayTimeField::Hour => {
            body.push_str(&format!("{:02}", rest / US_PER_HOUR));
            rest %= US_PER_HOUR;
        }
        DayTimeField::Minute => {
            body.push_str(&format!("{:02}", rest / US_PER_MIN));
            rest %= US_PER_MIN;
        }
        DayTimeField::Second => {
            body.push_str(&fmt_sec(rest));
            rest = 0;
        }
    }
    if start < DayTimeField::Hour && DayTimeField::Hour <= end {
        body.push_str(&format!(" {:02}", rest / US_PER_HOUR));
        rest %= US_PER_HOUR;
    }
    if start < DayTimeField::Minute && DayTimeField::Minute <= end {
        body.push_str(&format!(":{:02}", rest / US_PER_MIN));
        rest %= US_PER_MIN;
    }
    if start < DayTimeField::Second && DayTimeField::Second <= end {
        body.push(':');
        body.push_str(&fmt_sec(rest));
    }
    let from = start.as_str().to_ascii_uppercase();
    let to = end.as_str().to_ascii_uppercase();
    let suffix = if start == end { from } else { format!("{from} TO {to}") };
    format!("INTERVAL '{body}' {suffix}")
}

/// Spark 4.3.0 `Literal.sql` formatting for `TimeType` (`literals.scala:691-698`):
/// for `precision > 6` (`TIME(7)..TIME(9)`), truncate to `precision` and pad fractional digits
/// to exact `precision` so the SQL literal preserves its precision; for `precision <= 6`, strip
/// trailing fractional zeros (`FractionTimeFormatter`).
pub(crate) fn format_time_sql(nanos: i64, precision: u8) -> String {
    if precision > 6 {
        let factor = 10_i64.pow(u32::from(9 - precision));
        let truncated = (nanos / factor) * factor;
        let total_secs = truncated.div_euclid(1_000_000_000);
        let frac = truncated.rem_euclid(1_000_000_000);
        let h = total_secs / 3600;
        let m = (total_secs % 3600) / 60;
        let s = total_secs % 60;
        let frac_full = format!("{frac:09}");
        let frac_padded = &frac_full[..usize::from(precision)];
        format!("{h:02}:{m:02}:{s:02}.{frac_padded}")
    } else {
        format_time_fraction(nanos)
    }
}

pub(crate) fn format_time_fraction(nanos: i64) -> String {
    let total_secs = nanos.div_euclid(1_000_000_000);
    let frac = nanos.rem_euclid(1_000_000_000);
    let h = total_secs / 3600;
    let m = (total_secs % 3600) / 60;
    let s = total_secs % 60;
    if frac == 0 {
        format!("{h:02}:{m:02}:{s:02}")
    } else {
        let f = format!("{frac:09}");
        format!("{h:02}:{m:02}:{s:02}.{}", f.trim_end_matches('0'))
    }
}

fn float(ty: T, name: String) -> Result<RExpr, Status> {
    goose_type(&ty)?;
    Ok(lit(ty, name, false))
}

pub(crate) fn decimal_str(v: i128, scale: i8) -> String {
    if scale <= 0 {
        return if v == 0 { "0".into() } else { format!("{v}{}", "0".repeat(scale.unsigned_abs() as usize)) };
    }
    let neg = v < 0;
    let digits = v.unsigned_abs().to_string();
    let s = scale as usize;
    let digits = format!("{digits:0>width$}", width = s + 1);
    let (i, f) = digits.split_at(digits.len() - s);
    format!("{}{i}.{f}", if neg { "-" } else { "" })
}

/// Days since 1970-01-01 -> Spark's ISO date text: a four-digit year, `-` before a negative
/// year (`-0001`) and `+` before one above 9999 (`+999999`).
pub(crate) fn civil_date(days: i64) -> String {
    let (y, m, d) = crate::spark_kernels::civil_from_days(days);
    let sign = if y < 0 { "-" } else if y > 9999 { "+" } else { "" };
    format!("{sign}{:04}-{m:02}-{d:02}", y.unsigned_abs())
}

/// Microseconds since the epoch -> `YYYY-MM-DD hh:mm:ss.ffffff`.
pub(crate) fn civil_ts(us: i64) -> String {
    let secs = us.div_euclid(1_000_000);
    let frac = us.rem_euclid(1_000_000);
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    format!("{} {:02}:{:02}:{:02}.{frac:06}", civil_date(days), sod / 3600, sod / 60 % 60, sod % 60)
}

/// Nanoseconds since the epoch -> `YYYY-MM-DD hh:mm:ss` and exactly `precision` floored
/// fractional digits, as Spark's `Literal.sql` pads a nanosecond timestamp
/// (`padToNanosPrecision`, literals.scala:639-650).
pub(crate) fn civil_ts_nanos(nanos: i128, precision: u8) -> String {
    const NANOS_PER_SECOND: i128 = 1_000_000_000;
    // |nanos| is about 2^63 * 1000 at most (an i64-micros instant plus a zone offset), so
    // whole seconds fit an i64.
    let secs = nanos.div_euclid(NANOS_PER_SECOND) as i64;
    let frac = format!("{:09}", nanos.rem_euclid(NANOS_PER_SECOND));
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    format!(
        "{} {:02}:{:02}:{:02}.{}",
        civil_date(days),
        sod / 3600,
        sod / 60 % 60,
        sod % 60,
        &frac[..usize::from(precision.min(9))]
    )
}

pub(crate) fn case_name(names: &[&str]) -> String {
    let mut label = "CASE".to_string();
    let mut pairs = names.chunks_exact(2);
    for pair in &mut pairs {
        label += &format!(" WHEN {} THEN {}", pair[0], pair[1]);
    }
    if let [tail] = pairs.remainder() {
        label += &format!(" ELSE {tail}");
    }
    label + " END"
}
/// Spark DecimalPrecision.adjustPrecisionScale with allowPrecisionLoss=true.
fn adjust(p: i32, s: i32) -> T {
    let (p, s) = if p <= 38 {
        (p, s)
    } else {
        let int_digits = p - s;
        let min_scale = s.min(6);
        (38, (38 - int_digits).max(min_scale))
    };
    T::Decimal(p as u8, s as i8)
}

/// Result type of a binary arithmetic operator, or None if Spark would need a coercion
/// this table does not model.
pub(crate) fn arith_type(op: &str, a: &T, b: &T, ansi: bool) -> Option<T> {
    let dec = |t: &T| matches!(t, T::Decimal(..));
    if !is_numeric(a) || !is_numeric(b) {
        return None;
    }
    if op == "/" && !dec(a) && !dec(b) {
        return Some(T::Double);
    }
    if (dec(a) && is_fractional(b)) || (dec(b) && is_fractional(a)) {
        return Some(T::Double);
    }
    if dec(a) || dec(b) {
        let (p1, s1) = integral_decimal(a)?;
        let (p2, s2) = integral_decimal(b)?;
        let (p1, s1, p2, s2) = (p1 as i32, s1 as i32, p2 as i32, s2 as i32);
        return Some(match op {
            "+" | "-" => {
                let s = s1.max(s2);
                adjust((p1 - s1).max(p2 - s2) + s + 1, s)
            }
            "*" => adjust(p1 + p2 + 1, s1 + s2),
            "/" => {
                let s = 6.max(s1 + p2 + 1);
                adjust(p1 - s1 + s2 + s, s)
            }
            "%" => {
                let s = s1.max(s2);
                adjust((p1 - s1).min(p2 - s2) + s, s)
            }
            _ => return None,
        });
    }
    common_type(a, b, ansi)
}

/// Common type for comparison operands (Spark ANSI: string vs number/temporal casts the string;
/// complex types use positional sameType or recursive `findTightestCommonType` with NO decimal widening).
pub(crate) fn compare_type(a: &T, b: &T, ansi: bool) -> Option<T> {
    if is_complex(a) || is_complex(b) {
        if is_complex(a) && is_complex(b) && same_type_ignore_names(a, b) {
            return merge_same_type_nullability(a, b);
        }
        return tightest_common_type(a, b, ansi);
    }
    match (a, b) {
        (s, n) | (n, s) if is_string(s) && is_numeric(n) => {
            Some(if is_integral(n) { T::Long } else { T::Double })
        }
        (T::Date, T::String) | (T::String, T::Date) => Some(T::Date),
        (T::Timestamp, T::String) | (T::String, T::Timestamp) => Some(T::Timestamp),
        (T::TimestampNtz, T::String) | (T::String, T::TimestampNtz) => Some(T::TimestampNtz),
        _ => common_type(a, b, ansi),
    }
}
