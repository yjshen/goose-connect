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
                is_numeric(other)
                    || matches!(other, T::Date | T::Timestamp | T::TimestampNtz | T::Boolean)
            } else {
                !is_complex(other) && !matches!(other, T::Binary)
            }
        }
        _ => common_type(a, b, ansi).is_some(),
    }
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
        T::Map(..) => false,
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

/// Returns `Some(node)` if `from -> to` is a safe, infallible Spark complex upcast
/// (checking `resolvableNullability` and forbidding lossy key conversions inside `MAP` keys).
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
