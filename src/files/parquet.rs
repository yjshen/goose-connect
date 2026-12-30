//! Footer-only schema admission. Arrow coercions would discard distinctions
//! such as adjusted-to-UTC timestamps, unsigned integers and logical UNKNOWN.
use super::LocalFile;
use crate::{
    ir::{DataType as T, Field},
    logical::Result,
    unsupported,
};
use parquet::{
    basic::{ConvertedType as C, LogicalType as L, TimeUnit, Type as P},
    errors::ParquetError,
    file::metadata::ParquetMetaDataReader,
    schema::types::ColumnDescriptor,
};
use std::{collections::HashSet, fs::File};
use tonic::Status;

fn invalid() -> Status {
    unsupported("parquet-type", "unsupported Parquet schema or Spark field metadata")
}

fn decimal(physical: P, width: i32, p: i32, s: i32) -> Result<T> {
    let max = match physical {
        P::INT32 => 9,
        P::INT64 => 18,
        P::BYTE_ARRAY => 38,
        P::FIXED_LEN_BYTE_ARRAY if (1..=16).contains(&width) => {
            ((1u128 << (8 * width - 1)) - 1).ilog10() as i32
        }
        _ => return Err(invalid()),
    };
    if !(1..=max).contains(&p) || !(0..=p).contains(&s) {
        return Err(invalid());
    }
    Ok(T::Decimal(p as u8, s as i8))
}

fn column(c: &ColumnDescriptor) -> Result<T> {
    let p = c.physical_type();
    let dec = || decimal(p, c.type_length(), c.type_precision(), c.type_scale());
    // Prefer the modern logical annotation. Never fall back to the old
    // converted type when an unsupported logical annotation is present.
    if let Some(logical) = c.logical_type_ref() {
        return Ok(match (p, logical) {
            (P::INT32, L::Integer(i)) if i.is_signed => match i.bit_width {
                8 => T::Byte,
                16 => T::Short,
                32 => T::Int,
                _ => return Err(invalid()),
            },
            (P::INT64, L::Integer(i)) if i.is_signed && i.bit_width == 64 => T::Long,
            (P::INT32, L::Date) => T::Date,
            (P::INT64, L::Timestamp(t))
                if t.is_adjusted_to_u_t_c && matches!(t.unit, TimeUnit::MILLIS | TimeUnit::MICROS) =>
            {
                T::Timestamp
            }
            (P::BYTE_ARRAY, L::String) => T::String,
            (_, L::Decimal(_)) => dec()?,
            _ => return Err(invalid()),
        });
    }
    Ok(match (p, c.converted_type()) {
        (P::BOOLEAN, C::NONE) => T::Boolean,
        (P::INT32, C::INT_8) => T::Byte,
        (P::INT32, C::INT_16) => T::Short,
        (P::INT32, C::NONE | C::INT_32) => T::Int,
        (P::INT64, C::NONE | C::INT_64) => T::Long,
        (P::FLOAT, C::NONE) => T::Float,
        (P::DOUBLE, C::NONE) => T::Double,
        (_, C::DECIMAL) => dec()?,
        (P::BYTE_ARRAY, C::UTF8) => T::String,
        (P::BYTE_ARRAY | P::FIXED_LEN_BYTE_ARRAY, C::NONE) => T::Binary,
        (P::INT32, C::DATE) => T::Date,
        (P::INT64, C::TIMESTAMP_MILLIS | C::TIMESTAMP_MICROS) | (P::INT96, C::NONE) => T::Timestamp,
        _ => return Err(invalid()),
    })
}

fn check_spark(value: &str, fields: &[Field]) -> Result<()> {
    let json: serde_json::Value = serde_json::from_str(value).map_err(|_| invalid())?;
    let declared = json["fields"].as_array().ok_or_else(invalid)?;
    if json["type"] != "struct" || declared.len() != fields.len() {
        return Err(invalid());
    }
    for (d, field) in declared.iter().zip(fields) {
        // Spark JSON uses canonical type names. Parsing arbitrary DDL here
        // would silently coerce CHAR and VARCHAR annotations to STRING.
        let ty = match field.ty {
            T::Byte => "byte".into(),
            T::Short => "short".into(),
            T::Int => "integer".into(),
            T::Long => "long".into(),
            _ => crate::types::spark_sql_type(&field.ty).to_ascii_lowercase(),
        };
        if d["name"].as_str() != Some(&field.name)
            || d.get("metadata").is_some_and(|m| !m.as_object().is_some_and(|o| o.is_empty()))
            || d["type"] != ty
        {
            return Err(invalid());
        }
    }
    Ok(())
}

pub(super) fn schema(file: &mut LocalFile) -> Result<Vec<Field>> {
    let corrupt = || file.failure("FAILED_READ_FILE.CANNOT_READ_FILE_FOOTER");
    let handle = File::open(&file.path).map_err(|e| match e.kind() {
        std::io::ErrorKind::NotFound => file.failure("FAILED_READ_FILE.FILE_NOT_EXIST"),
        _ => corrupt(),
    })?;
    // Match the opened footer to the listing before accepting its schema.
    let opened = handle
        .metadata()
        .and_then(|meta| super::Fingerprint::read(&meta))
        .map_err(|e| unsupported("scan-path", e))?;
    if opened != file.fingerprint {
        return Err(unsupported("scan-path", file.display()));
    }
    let metadata = ParquetMetaDataReader::new().parse_and_finish(&handle).map_err(|e| {
        // The pinned reader validates decimal storage before exposing the schema.
        match e {
            ParquetError::General(msg)
                if msg.starts_with("Invalid DECIMAL")
                    || msg.starts_with("DECIMAL ")
                    || msg.starts_with("Cannot represent ") && msg.contains(" as DECIMAL") =>
            {
                invalid()
            }
            _ => corrupt(),
        }
    })?;
    let info = metadata.file_metadata();
    let keys = info.key_value_metadata().map(Vec::as_slice).unwrap_or_default();
    let desc = info.schema_descr();
    let int96 = desc.columns().iter().any(|c| c.physical_type() == P::INT96);
    // DataSourceUtils compares writer versions lexicographically, even without legacy markers.
    if keys.iter().any(|kv| match kv.key.as_str() {
        "org.apache.spark.legacyDateTime" | "org.apache.spark.legacyINT96" => true,
        "org.apache.spark.version" => {
            kv.value.as_deref().is_some_and(|v| v < "3.0.0" || int96 && v < "3.1.0")
        }
        _ => false,
    }) {
        return Err(unsupported("parquet-legacy-datetime", file.display()));
    }
    if desc.root_schema().get_fields().iter().any(|f| !f.is_primitive()) {
        return Err(invalid());
    }
    if desc.num_columns() == 0 {
        return Err(unsupported("scan-empty-schema", file.display()));
    }
    let mut fields = Vec::new();
    let mut names = HashSet::new();
    for c in desc.columns() {
        super::check_name(c.name())?;
        if c.max_rep_level() != 0 {
            return Err(invalid());
        }
        if !names.insert(c.name().to_ascii_lowercase()) {
            return Err(unsupported("case-collision", c.name()));
        }
        fields.push(Field { name: c.name().into(), ty: column(c)?, nullable: true });
    }
    for kv in keys.iter().filter(|kv| kv.key == "org.apache.spark.sql.parquet.row.metadata") {
        check_spark(kv.value.as_deref().ok_or_else(invalid)?, &fields)?;
    }
    // PyArrow can write a zero-row group with data_page_offset = 0.
    // GooseDB rejects that offset even though there is no page to read.
    // Only bypass page access when both footer counts agree on zero.
    file.empty_groups = info.num_rows() == 0
        && metadata.num_row_groups() > 0
        && metadata.row_groups().iter().all(|group| group.num_rows() == 0);
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_decimal_precision_bounds() {
        for (p, width, limit) in [
            (P::INT32, 0, 9),
            (P::INT64, 0, 18),
            (P::BYTE_ARRAY, 0, 38),
            (P::FIXED_LEN_BYTE_ARRAY, 1, 2),
            (P::FIXED_LEN_BYTE_ARRAY, 2, 4),
            (P::FIXED_LEN_BYTE_ARRAY, 4, 9),
            (P::FIXED_LEN_BYTE_ARRAY, 8, 18),
            (P::FIXED_LEN_BYTE_ARRAY, 15, 35),
            (P::FIXED_LEN_BYTE_ARRAY, 16, 38),
        ] {
            assert!(decimal(p, width, limit, limit).is_ok());
            for (precision, scale) in [(limit + 1, 0), (0, 0), (1, -1), (1, 2)] {
                let e = decimal(p, width, precision, scale).unwrap_err();
                assert!(e.message().contains("[U-parquet-type]"));
            }
        }
        assert!(decimal(P::FIXED_LEN_BYTE_ARRAY, 0, 1, 0).is_err());
        assert!(decimal(P::FIXED_LEN_BYTE_ARRAY, 17, 38, 4).is_err());
    }
}
