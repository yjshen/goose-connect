//! Spark data types, literal serialization and signature helpers.
pub use crate::ir::DataType as T;
use crate::ir::Literal;
use arrow_schema::{DataType as A, TimeUnit as ATU};
pub use goose_dataframe::internal::DataType as Phys;
use tonic::Status;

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

// Spark UpCastRule uses numeric precedence, not ANSI comparison coercion.
pub(crate) fn can_upcast(from: &T, to: &T) -> bool {
    match (from, to) {
        (T::Null, _)
        | (T::Timestamp, T::Long)
        | (T::Long, T::Timestamp)
        | (T::Date | T::Timestamp | T::TimestampNtz, T::Timestamp | T::TimestampNtz) => true,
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
        T::String => "VARCHAR".into(),
        T::Binary => "BLOB".into(),
        T::Date => "DATE".into(),
        T::Timestamp => "TIMESTAMPTZ".into(),
        T::TimestampNtz => "TIMESTAMP".into(),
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
        T::Binary => "binary".into(),
        T::Date => "date".into(),
        T::Timestamp => "timestamp".into(),
        T::TimestampNtz => "timestamp_ntz".into(),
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
        T::Binary => "BINARY".into(),
        T::Date => "DATE".into(),
        T::Timestamp => "TIMESTAMP".into(),
        T::TimestampNtz => "TIMESTAMP_NTZ".into(),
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

/// Returns true if `t` is a `MAP` or recursively contains a `MAP` type.
pub fn contains_map(t: &T) -> bool {
    match t {
        T::Map(..) => true,
        T::Array(e, _) => contains_map(e),
        T::Struct(fields) => fields.iter().any(|f| contains_map(&f.ty)),
        _ => false,
    }
}

/// Arrow type PySpark expects for a Spark type (preserving logical struct field names).
pub fn to_arrow(t: &T, session_tz: &str) -> Result<A, Status> {
    to_arrow_inner(t, session_tz, false)
}

/// Physical Arrow type matching Spark `ArrowUtils.toArrowSchema(..., errorOnDuplicatedFieldNames = false)`:
/// disambiguates duplicate field names inside nested `STRUCT`s as `{name}_0, {name}_1, ...`.
pub fn to_arrow_physical(t: &T, session_tz: &str) -> Result<A, Status> {
    to_arrow_inner(t, session_tz, true)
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
        T::String => A::Utf8,
        T::Binary => A::Binary,
        T::Date => A::Date32,
        T::Timestamp => A::Timestamp(ATU::Microsecond, Some(session_tz.into())),
        T::TimestampNtz => A::Timestamp(ATU::Microsecond, None),
        T::Array(e, null) => A::List(std::sync::Arc::new(F::new(
            "element",
            to_arrow_inner(e, session_tz, dedup_struct_fields)?,
            *null,
        ))),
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
                        Ok(F::new(
                            name,
                            to_arrow_inner(&f.ty, session_tz, dedup_struct_fields)?,
                            f.nullable,
                        ))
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
                        F::new("key", to_arrow_inner(k, session_tz, dedup_struct_fields)?, false),
                        F::new("value", to_arrow_inner(v, session_tz, dedup_struct_fields)?, *null),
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

/// Days since 1970-01-01 -> YYYY-MM-DD (Howard Hinnant's civil_from_days).
pub(crate) fn civil_date(days: i64) -> String {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Microseconds since the epoch -> `YYYY-MM-DD hh:mm:ss.ffffff`.
pub(crate) fn civil_ts(us: i64) -> String {
    let secs = us.div_euclid(1_000_000);
    let frac = us.rem_euclid(1_000_000);
    let (days, sod) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    format!("{} {:02}:{:02}:{:02}.{frac:06}", civil_date(days), sod / 3600, sod / 60 % 60, sod % 60)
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

/// Common type for comparison operands (Spark ANSI: string vs number/temporal casts the string).
pub(crate) fn compare_type(a: &T, b: &T, ansi: bool) -> Option<T> {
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
