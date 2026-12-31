//! LocalRelation transport is decided once, before any Coordinator request.
use super::*;
use arrow_array::types::{Float32Type, Float64Type, Int32Type, Int64Type};
use sha2::{Digest, Sha256};
use std::io::{self, Write};

const MAX_BYTES: usize = 64 << 20;

pub(super) struct Upload {
    pub alias: String,
    pub bytes: Vec<u8>,
    pub digest: String,
}

pub(super) fn input(import: &Import) -> Result<(SchemaRef, Option<StreamReader<&[u8]>>), Status> {
    use ir::DataType as T;
    // Match the analyzer's scalar imports, including when placement erases an empty input.
    for field in &import.fields {
        match field.ty {
            T::Boolean | T::Int | T::Long | T::Float | T::Double | T::String => {}
            T::Array(..) => {
                return Err(unsupported("local", "Coordinator Arrow uploads do not support list inputs"));
            }
            _ => return Err(unsupported("local", "unsupported Coordinator Arrow upload type")),
        }
    }
    let schema = import_schema(import)?;
    goose_io::arrow_ipc::schema_from_arrow(&schema)
        .map_err(|_| unsupported("local", "unsupported Coordinator Arrow upload type"))?;
    let Some(data) = import.data.as_deref() else {
        return Ok((schema, None));
    };
    if data.len() > MAX_BYTES {
        return Err(too_large());
    }
    let reader = StreamReader::try_new(data, None).map_err(err)?;
    let source = reader.schema();
    if source.fields().len() != import.fields.len() {
        return Err(unsupported("local", "LocalRelation column count mismatch"));
    }
    for (actual, field) in source.fields().iter().zip(&import.fields) {
        if types::from_arrow(actual.data_type())? != field.ty {
            return Err(unsupported("local", "declared schema needs conversion"));
        }
    }
    Ok((schema, Some(reader)))
}

// The emitter owns final composition and byte offsets. Only inspect
// bounded candidates here; the upload path never mutates executable SQL.
pub(super) fn inline(
    config: &CoordinatorConfig,
    import: &Import,
    alias: &str,
    cancelled: &AtomicBool,
) -> Result<Option<String>, Status> {
    let (schema, input) = input(import)?;
    // Fable #25: decide by schema type before any value. An all-NULL string,
    // binary or nested column must not inline just because no value is read.
    use ArrowType::{Boolean, Float32, Float64, Int32, Int64};
    if !schema.fields().iter().all(|f| matches!(f.data_type(), Boolean | Int32 | Int64 | Float32 | Float64)) {
        return Ok(None);
    }
    let mut types = import.fields.iter().map(|f| types::goose_type(&f.ty)).collect::<Result<Vec<_>, _>>()?;
    types.push("BIGINT".into());
    let names = schema.fields().iter().map(|f| f.name().as_str()).collect::<Vec<_>>().join(",");
    let mut cte = format!("WITH {alias}({names}) AS (");
    let mut total = 0;
    let mut remaining = MAX_BYTES;
    for batch in input.into_iter().flatten() {
        check_cancelled(cancelled)?;
        let batch = batch.map_err(err)?;
        let rows = batch.num_rows();
        if total + rows > config.inline_local_max_rows {
            return Ok(None);
        }
        remaining = remaining.checked_sub(physical_bytes(&batch)?).ok_or_else(too_large)?;
        let batch = normalize_batch(&batch, &schema, total as i64, cancelled).map_err(runtime)?;
        if append_values(&mut cte, &types, &batch, total, config.inline_local_max_bytes).is_none() {
            return Ok(None);
        }
        total += rows;
    }
    if total == 0 {
        let columns = types.iter().map(|t| format!("CAST(NULL AS {t})")).collect::<Vec<_>>();
        cte.push_str(&format!("SELECT {} WHERE FALSE", columns.join(",")));
    }
    cte.push_str(") ");
    Ok((total == 0 || cte.len() <= config.inline_local_max_bytes).then_some(cte))
}

pub(super) fn prepare(import: Import, cancelled: &AtomicBool, alias: String) -> Result<Upload, Status> {
    let (schema, input) = input(&import)?;
    let mut writer = StreamWriter::try_new(Encoded::default(), &schema).map_err(encode_error)?;
    let mut total = 0;
    let mut remaining = MAX_BYTES;
    if let Some(input) = input {
        for batch in input {
            check_cancelled(cancelled)?;
            let batch = batch.map_err(err)?;
            let rows = batch.num_rows();
            if rows > MAX_ROWS - total {
                return Err(unsupported("local", format!("LocalRelation exceeds {MAX_ROWS} rows")));
            }
            // Charge before casts and before building __ord. A bit-packed bool
            // or repeated string view can expand far beyond its wire size.
            remaining = remaining.checked_sub(physical_bytes(&batch)?).ok_or_else(too_large)?;
            let batch = normalize_batch(&batch, &schema, total as i64, cancelled).map_err(runtime)?;
            encode(&mut writer, &batch, cancelled)?;
            total += rows;
        }
    }
    check_cancelled(cancelled)?;
    let Encoded { bytes, hash } = writer.into_inner().map_err(encode_error)?;
    Ok(Upload { alias, bytes, digest: format!("{:x}", hash.finalize()) })
}

fn too_large() -> Status {
    unsupported("local", "LocalRelation exceeds 64 MiB")
}

fn physical_bytes(batch: &RecordBatch) -> Result<usize, Status> {
    let rows = batch.num_rows();
    let bitmap = rows.div_ceil(8);
    let mut bytes = rows * 8; // __ord
    for col in batch.columns() {
        if col.null_count() != 0 {
            bytes += bitmap;
        }
        bytes += match col.data_type() {
            ArrowType::Boolean => bitmap,
            ArrowType::Int32 | ArrowType::Float32 => 4 * rows,
            ArrowType::Int64 | ArrowType::Float64 => 8 * rows,
            ArrowType::Utf8 => 4 * (rows + 1) + col.as_string::<i32>().value_data().len(),
            ArrowType::LargeUtf8 => 4 * (rows + 1) + col.as_string::<i64>().value_data().len(),
            ArrowType::Utf8View => 4 * (rows + 1) + col.as_string_view().total_bytes_len(),
            _ => return Err(unsupported("local", "unsupported Coordinator Arrow upload type")),
        };
        if bytes > MAX_BYTES {
            return Err(too_large());
        }
    }
    Ok(bytes)
}

fn append_values(
    cte: &mut String,
    types: &[String],
    batch: &RecordBatch,
    total: usize,
    limit: usize,
) -> Option<()> {
    for row in 0..batch.num_rows() {
        cte.push_str(if total + row == 0 { "VALUES (" } else { ",(" });
        for (i, (col, ty)) in batch.columns().iter().zip(types).enumerate() {
            if i != 0 {
                cte.push(',');
            }
            // Keep free-form strings and non-finite numbers out of query history.
            let value = if col.is_null(row) {
                "NULL".to_owned()
            } else {
                match col.data_type() {
                    ArrowType::Boolean => col.as_boolean().value(row).to_string(),
                    ArrowType::Int32 => col.as_primitive::<Int32Type>().value(row).to_string(),
                    ArrowType::Int64 => match col.as_primitive::<Int64Type>().value(row) {
                        i64::MIN => format!("'{}'", i64::MIN),
                        n => n.to_string(),
                    },
                    ArrowType::Float32 => float(col.as_primitive::<Float32Type>().value(row).into())?,
                    ArrowType::Float64 => float(col.as_primitive::<Float64Type>().value(row))?,
                    _ => return None,
                }
            };
            cte.push_str(&format!("CAST({value} AS {ty})"));
            if cte.len() > limit {
                return None;
            }
        }
        cte.push(')');
    }
    Some(())
}

fn float(value: f64) -> Option<String> {
    // Quoted round-trip decimal text avoids integer inference and preserves -0.
    value.is_finite().then(|| format!("'{value:?}'"))
}

#[derive(Default)]
struct Encoded {
    bytes: Vec<u8>,
    hash: Sha256,
}

impl Write for Encoded {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.len() > MAX_BYTES - self.bytes.len() {
            return Err(io::ErrorKind::FileTooLarge.into());
        }
        // Vec's normal doubling can overshoot the cap when a large buffer arrives first.
        let needed = self.bytes.len() + buf.len();
        if needed > self.bytes.capacity() {
            self.bytes.reserve_exact(needed.next_power_of_two() - self.bytes.len());
        }
        self.bytes.extend_from_slice(buf);
        self.hash.update(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn encode_error(error: arrow_schema::ArrowError) -> Status {
    match error {
        arrow_schema::ArrowError::IoError(_, e) if e.kind() == io::ErrorKind::FileTooLarge => too_large(),
        other => err(other),
    }
}

fn encode(
    writer: &mut StreamWriter<Encoded>,
    batch: &RecordBatch,
    cancelled: &AtomicBool,
) -> Result<(), Status> {
    let mut start = 0;
    while start < batch.num_rows() {
        check_cancelled(cancelled)?;
        let mut rows = batch.num_rows() - start;
        while rows > 1 && estimate(batch, start, rows) > 16 << 20 {
            rows /= 2;
        }
        // A single variable-length value cannot be split across batches.
        if estimate(batch, start, rows) >= 128 << 20 {
            return Err(unsupported("local", "row exceeds Coordinator Arrow batch limit"));
        }
        writer.write(&batch.slice(start, rows)).map_err(encode_error)?;
        start += rows;
    }
    Ok(())
}

// Conservative bound for scalar IPC buffers, alignment and Goose's decoded
// vector charge. Arrow slices retain the original backing allocation.
fn estimate(batch: &RecordBatch, start: usize, rows: usize) -> usize {
    batch
        .columns()
        .iter()
        .map(|col| {
            let bytes = if col.data_type() == &ArrowType::Utf8 {
                let offsets = col.as_string::<i32>().value_offsets();
                (offsets[start + rows] - offsets[start]) as usize
            } else {
                0
            };
            1024 + 32 * rows + 2 * bytes
        })
        .sum()
}

#[cfg(test)]
#[test]
fn encoded_limit_includes_framing_and_eos() {
    let mut writer = StreamWriter::try_new(Encoded::default(), &Schema::empty()).unwrap();
    writer.get_mut().bytes.resize(MAX_BYTES - 1, 0);
    let status = encode_error(writer.finish().unwrap_err());
    assert!(status.message().contains("[U-local]") && status.message().contains("64 MiB"));
    assert!(writer.get_ref().bytes.len() <= MAX_BYTES);
}
