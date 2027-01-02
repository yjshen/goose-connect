//! Schema-driven decoder from lossless `goose.variant_bin` (`VariantRef`) binary columns
//! to typed Apache Arrow `ListArray`, `StructArray`, and `MapArray` columns matching Spark's
//! resolved physical schema.
//!
//! In-engine physical layout (Invariant I1-I4):
//! - `ARRAY<E>` -> `Variant::Array([e0, e1, ...])`
//! - `STRUCT<f0: T0, ...>` -> positional `Variant::Array([v0, v1, ...])`
//! - `MAP<K, V>` -> insertion-order `Variant::Array([[k0, v0], [k1, v1], ...])`
//! - Top-level SQL `NULL` -> Arrow `BinaryArray` null bitmap
//! - Nested SQL `NULL` -> `VariantRef::JsonNull`
//! - `Variant::Object` is never emitted for Spark complex types.

use std::sync::Arc;

use arrow_array::builder::{
    BinaryBuilder, BooleanBuilder, Date32Builder, Decimal128Builder, DurationMicrosecondBuilder,
    Float32Builder, Float64Builder, Int8Builder, Int16Builder, Int32Builder, Int64Builder,
    IntervalYearMonthBuilder, NullBufferBuilder, StringBuilder, Time64NanosecondBuilder,
    TimestampMicrosecondBuilder,
};
use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, ListArray, MapArray, NullArray, StructArray};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{DataType as ArrowType, Field, IntervalUnit, TimeUnit};
use goose_variant::VariantRef;
use tonic::Status;

fn decode_err(msg: impl Into<String>) -> Status {
    Status::internal(msg.into())
}

/// Decodes a `goose.variant_bin` Arrow `Binary` / `LargeBinary` column into a typed Arrow
/// `ListArray`, `StructArray`, or `MapArray` guided by `field`.
pub fn decode_variant_bin_column(col: &ArrayRef, field: &Arc<Field>) -> Result<ArrayRef, Status> {
    if col.is_empty() {
        return Ok(arrow_array::new_empty_array(field.data_type()));
    }
    let mut rows: Vec<Option<VariantRef<'_>>> = Vec::with_capacity(col.len());
    match col.data_type() {
        ArrowType::Binary => {
            let arr = col.as_binary::<i32>();
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    rows.push(None);
                } else {
                    let v = VariantRef::from_bytes(arr.value(i))
                        .map_err(|e| decode_err(format!("invalid goose.variant_bin payload: {e}")))?;
                    v.validate_deep()
                        .map_err(|e| decode_err(format!("corrupt goose.variant_bin payload: {e}")))?;
                    if matches!(v, VariantRef::JsonNull) {
                        return Err(decode_err(
                            "root VariantRef::JsonNull in non-null goose.variant_bin slot",
                        ));
                    }
                    rows.push(Some(v));
                }
            }
        }
        ArrowType::LargeBinary => {
            let arr = col.as_binary::<i64>();
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    rows.push(None);
                } else {
                    let v = VariantRef::from_bytes(arr.value(i))
                        .map_err(|e| decode_err(format!("invalid goose.variant_bin payload: {e}")))?;
                    v.validate_deep()
                        .map_err(|e| decode_err(format!("corrupt goose.variant_bin payload: {e}")))?;
                    if matches!(v, VariantRef::JsonNull) {
                        return Err(decode_err(
                            "root VariantRef::JsonNull in non-null goose.variant_bin slot",
                        ));
                    }
                    rows.push(Some(v));
                }
            }
        }
        other => {
            return Err(decode_err(format!(
                "expected Binary goose.variant_bin column for {}, got {other}",
                field.name()
            )));
        }
    }
    build_arrow_array(&rows, field.data_type(), field.is_nullable(), false)
}

/// Slot state during recursive decoding:
/// - `None` at top level (`parent_masked == false`): SQL NULL row.
/// - `None` inside a Struct child (`parent_masked == true`): parent Struct row was NULL;
///   for non-nullable child fields, Arrow requires a non-null placeholder value in the child buffer.
/// - `Some(VariantRef::JsonNull)`: nested SQL NULL element/field (must be nullable).
fn build_arrow_array(
    rows: &[Option<VariantRef<'_>>],
    dt: &ArrowType,
    nullable: bool,
    parent_masked: bool,
) -> Result<ArrayRef, Status> {
    let n = rows.len();
    match dt {
        ArrowType::Null => {
            for r in rows {
                if !matches!(r, None | Some(VariantRef::JsonNull)) {
                    return Err(decode_err("expected JsonNull for Null/Void leaf"));
                }
            }
            Ok(Arc::new(NullArray::new(n)))
        }
        ArrowType::Boolean => {
            let mut b = BooleanBuilder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(false),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Boolean"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Boolean(v)) => b.append_value(*v),
                    Some(_) => return Err(decode_err("expected VariantRef::Boolean")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Int8 => {
            let mut b = Int8Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Int8"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => {
                        let v = i8::try_from(*v)
                            .map_err(|_| decode_err(format!("Int8 out of range: {v}")))?;
                        b.append_value(v);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Int8")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Int16 => {
            let mut b = Int16Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Int16"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => {
                        let v = i16::try_from(*v)
                            .map_err(|_| decode_err(format!("Int16 out of range: {v}")))?;
                        b.append_value(v);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Int16")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Int32 => {
            let mut b = Int32Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Int32"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => {
                        let v = i32::try_from(*v)
                            .map_err(|_| decode_err(format!("Int32 out of range: {v}")))?;
                        b.append_value(v);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Int32")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Int64 => {
            let mut b = Int64Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Int64"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => b.append_value(*v),
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Int64")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Float32 => {
            let mut b = Float32Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0.0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Float32"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Float(v)) => {
                        let f = *v as f32;
                        if v.is_finite() && f64::from(f) != *v {
                            return Err(decode_err(format!(
                                "Float32 lossy/overflow conversion in Variant: {v}"
                            )));
                        }
                        b.append_value(f);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Float for Float32")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Float64 => {
            let mut b = Float64Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0.0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Float64"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Float(v)) => b.append_value(*v),
                    Some(_) => return Err(decode_err("expected VariantRef::Float for Float64")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Decimal128(p, s) => {
            let mut b = Decimal128Builder::with_capacity(n)
                .with_data_type(ArrowType::Decimal128(*p, *s));
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Decimal128"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Decimal(v, scale)) => {
                        if *scale != *s {
                            return Err(decode_err(format!(
                                "Decimal scale mismatch in Variant: got {scale}, expected {s}"
                            )));
                        }
                        if !crate::spark_kernels::is_valid_decimal_precision(*v, *p) {
                            return Err(decode_err(format!(
                                "Decimal value {v} exceeds precision {p}"
                            )));
                        }
                        b.append_value(*v);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Decimal")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Date32 => {
            let mut b = Date32Builder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Date32"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Date32(d)) => b.append_value(*d),
                    Some(_) => return Err(decode_err("expected VariantRef::Date32")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Timestamp(TimeUnit::Microsecond, tz) => {
            let mut b = TimestampMicrosecondBuilder::with_capacity(n)
                .with_data_type(ArrowType::Timestamp(TimeUnit::Microsecond, tz.clone()));
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Timestamp"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::TimestampMicros(us)) => b.append_value(*us),
                    Some(_) => return Err(decode_err("expected VariantRef::TimestampMicros")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        // Spark `TimeType(p)`: nanoseconds of day. The precision lives in the field metadata;
        // the codec only validates the day range and never truncates.
        ArrowType::Time64(TimeUnit::Nanosecond) => {
            let mut b = Time64NanosecondBuilder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Time64"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => {
                        if !(0..86_400_000_000_000).contains(v) {
                            return Err(decode_err(format!("Time64 nanos of day out of range: {v}")));
                        }
                        b.append_value(*v);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Time64")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        // Spark `YearMonthIntervalType`: signed months.
        ArrowType::Interval(IntervalUnit::YearMonth) => {
            let mut b = IntervalYearMonthBuilder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Interval"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => {
                        let v = i32::try_from(*v).map_err(|_| {
                            decode_err(format!("YearMonth interval out of range: {v}"))
                        })?;
                        b.append_value(v);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Interval")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        // Spark `DayTimeIntervalType`: signed microseconds, on the wire as `Duration`.
        ArrowType::Duration(TimeUnit::Microsecond) => {
            let mut b = DurationMicrosecondBuilder::with_capacity(n);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(0),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Duration"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Int(v)) => b.append_value(*v),
                    Some(_) => return Err(decode_err("expected VariantRef::Int for Duration")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Utf8 => {
            let mut b = StringBuilder::with_capacity(n, n * 8);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value(""),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Utf8"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::String(s)) => b.append_value(s),
                    Some(_) => return Err(decode_err("expected VariantRef::String")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::Binary => {
            let mut b = BinaryBuilder::with_capacity(n, n * 8);
            for r in rows {
                match r {
                    None if parent_masked && !nullable => b.append_value([]),
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Binary"));
                        }
                        b.append_null();
                    }
                    Some(VariantRef::Binary(bytes)) => b.append_value(bytes),
                    Some(_) => return Err(decode_err("expected VariantRef::Binary")),
                }
            }
            Ok(Arc::new(b.finish()))
        }
        ArrowType::List(elem_field) => {
            let mut offsets = Vec::with_capacity(n + 1);
            offsets.push(0i32);
            let mut nulls = NullBufferBuilder::new(n);
            let mut children: Vec<Option<VariantRef<'_>>> = Vec::new();
            for r in rows {
                match r {
                    None if parent_masked && !nullable => {
                        nulls.append_non_null();
                        offsets.push(*offsets.last().unwrap());
                    }
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable List"));
                        }
                        nulls.append_null();
                        offsets.push(*offsets.last().unwrap());
                    }
                    Some(VariantRef::Array(arr)) => {
                        nulls.append_non_null();
                        for idx in 0..arr.len() {
                            let elem = arr.get_checked(idx).map_err(|e| {
                                decode_err(format!("corrupt List element at {idx}: {e}"))
                            })?;
                            children.push(Some(elem));
                        }
                        let off = i32::try_from(children.len())
                            .map_err(|_| decode_err("ListArray offset overflow"))?;
                        offsets.push(off);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Array for List")),
                }
            }
            let values = build_arrow_array(
                &children,
                elem_field.data_type(),
                elem_field.is_nullable(),
                false,
            )?;
            let list = ListArray::try_new(
                elem_field.clone(),
                OffsetBuffer::new(offsets.into()),
                values,
                nulls.finish(),
            )
            .map_err(|e| decode_err(format!("failed to construct ListArray: {e}")))?;
            Ok(Arc::new(list))
        }
        ArrowType::Struct(fields) => {
            let mut nulls = NullBufferBuilder::new(n);
            if fields.is_empty() {
                for r in rows {
                    match r {
                        None if parent_masked && !nullable => nulls.append_non_null(),
                        None | Some(VariantRef::JsonNull) => {
                            if !nullable {
                                return Err(decode_err("unexpected NULL for non-nullable Struct"));
                            }
                            nulls.append_null();
                        }
                        Some(VariantRef::Array(arr)) if arr.is_empty() => nulls.append_non_null(),
                        Some(VariantRef::Array(arr)) => {
                            return Err(decode_err(format!(
                                "empty Struct expected 0 elements, got {}",
                                arr.len()
                            )));
                        }
                        Some(_) => return Err(decode_err("expected VariantRef::Array for Struct")),
                    }
                }
                return Ok(Arc::new(StructArray::new_empty_fields(n, nulls.finish())));
            }
            let width = fields.len();
            let mut cols: Vec<Vec<Option<VariantRef<'_>>>> =
                (0..width).map(|_| Vec::with_capacity(n)).collect();
            for r in rows {
                match r {
                    None if parent_masked && !nullable => {
                        nulls.append_non_null();
                        for col in &mut cols {
                            col.push(None);
                        }
                    }
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Struct"));
                        }
                        nulls.append_null();
                        for col in &mut cols {
                            col.push(None);
                        }
                    }
                    Some(VariantRef::Array(arr)) => {
                        if arr.len() != width {
                            return Err(decode_err(format!(
                                "Struct arity mismatch: expected {width}, got {}",
                                arr.len()
                            )));
                        }
                        nulls.append_non_null();
                        for (j, col) in cols.iter_mut().enumerate() {
                            let fval = arr.get_checked(j).map_err(|e| {
                                decode_err(format!("corrupt Struct field {j} in VariantRef::Array: {e}"))
                            })?;
                            col.push(Some(fval));
                        }
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Array for Struct")),
                }
            }
            let mut child_arrays = Vec::with_capacity(width);
            for (f, col_vals) in fields.iter().zip(cols.iter()) {
                child_arrays.push(build_arrow_array(
                    col_vals,
                    f.data_type(),
                    f.is_nullable(),
                    true,
                )?);
            }
            let s = StructArray::try_new(fields.clone(), child_arrays, nulls.finish())
                .map_err(|e| decode_err(format!("failed to construct StructArray: {e}")))?;
            Ok(Arc::new(s))
        }
        ArrowType::Map(entries_field, keys_sorted) => {
            let ArrowType::Struct(kv_fields) = entries_field.data_type() else {
                return Err(decode_err("Map entries field must be Struct(key, value)"));
            };
            if kv_fields.len() != 2 {
                return Err(decode_err("Map entries struct must have 2 fields"));
            }
            let mut offsets = Vec::with_capacity(n + 1);
            offsets.push(0i32);
            let mut nulls = NullBufferBuilder::new(n);
            let mut keys: Vec<Option<VariantRef<'_>>> = Vec::new();
            let mut vals: Vec<Option<VariantRef<'_>>> = Vec::new();
            for r in rows {
                match r {
                    None if parent_masked && !nullable => {
                        nulls.append_non_null();
                        offsets.push(*offsets.last().unwrap());
                    }
                    None | Some(VariantRef::JsonNull) => {
                        if !nullable {
                            return Err(decode_err("unexpected NULL for non-nullable Map"));
                        }
                        nulls.append_null();
                        offsets.push(*offsets.last().unwrap());
                    }
                    Some(VariantRef::Array(arr)) => {
                        nulls.append_non_null();
                        for idx in 0..arr.len() {
                            let entry = arr.get_checked(idx).map_err(|e| {
                                decode_err(format!("corrupt Map entry at {idx}: {e}"))
                            })?;
                            let VariantRef::Array(pair) = entry else {
                                return Err(decode_err(
                                    "expected [key, value] VariantRef::Array for Map entry",
                                ));
                            };
                            if pair.len() != 2 {
                                return Err(decode_err(format!(
                                    "Map entry pair must have length 2, got {}",
                                    pair.len()
                                )));
                            }
                            let k = pair.get_checked(0).map_err(|e| {
                                decode_err(format!("corrupt Map key at {idx}: {e}"))
                            })?;
                            let v = pair.get_checked(1).map_err(|e| {
                                decode_err(format!("corrupt Map value at {idx}: {e}"))
                            })?;
                            keys.push(Some(k));
                            vals.push(Some(v));
                        }
                        let off = i32::try_from(keys.len())
                            .map_err(|_| decode_err("MapArray offset overflow"))?;
                        offsets.push(off);
                    }
                    Some(_) => return Err(decode_err("expected VariantRef::Array for Map")),
                }
            }
            let key_arr = build_arrow_array(
                &keys,
                kv_fields[0].data_type(),
                kv_fields[0].is_nullable(),
                false,
            )?;
            let val_arr = build_arrow_array(
                &vals,
                kv_fields[1].data_type(),
                kv_fields[1].is_nullable(),
                false,
            )?;
            let entries = StructArray::try_new(kv_fields.clone(), vec![key_arr, val_arr], None)
                .map_err(|e| decode_err(format!("failed to construct Map entries StructArray: {e}")))?;
            let map = MapArray::try_new(
                entries_field.clone(),
                OffsetBuffer::new(offsets.into()),
                entries,
                nulls.finish(),
                *keys_sorted,
            )
            .map_err(|e| decode_err(format!("failed to construct MapArray: {e}")))?;
            Ok(Arc::new(map))
        }
        other => Err(decode_err(format!(
            "unsupported Arrow target type in goose.variant_bin decoder: {other}"
        ))),
    }
}
