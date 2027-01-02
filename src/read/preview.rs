//! Spark Dataset.showString for scalar file previews.
use super::*;
use arrow_array::types::{Date32Type, Float32Type, Float64Type, TimestampMicrosecondType};
use arrow_schema::TimeUnit;
use chrono::{Datelike, FixedOffset, NaiveDate, Offset};

// Bound retained cells (including container overhead) and padded output
// separately. Both limits are well below Arrow Utf8's signed 32-bit offsets.
const MAX_BYTES: usize = 8 * 1024 * 1024;

fn too_large() -> Status {
    unsupported("show", "preview exceeds the 8 MiB display budget")
}

pub(super) fn schema() -> SchemaRef {
    Arc::new(Schema::new(vec![Field::new("show_string", ArrowType::Utf8, false)]))
}

pub(super) fn count(request: &pb::ShowString) -> usize {
    request.num_rows.clamp(0, i32::MAX - 16) as usize
}

fn escape(text: &str) -> impl Iterator<Item = char> + '_ {
    text.chars().flat_map(|ch| {
        let escaped = match ch {
            '\n' => 'n',
            '\r' => 'r',
            '\t' => 't',
            '\x0c' => 'f',
            '\x08' => 'b',
            '\x0b' => 'v',
            '\x07' => 'a',
            c => return [Some(c), None].into_iter().flatten(),
        };
        [Some('\\'), Some(escaped)].into_iter().flatten()
    })
}

fn hex(bytes: &[u8]) -> impl Iterator<Item = char> + '_ {
    const DIGITS: &[u8] = b"0123456789ABCDEF";
    let pairs = bytes.iter().enumerate().flat_map(|(i, &b)| {
        [' ', DIGITS[(b >> 4) as usize] as char, DIGITS[(b & 15) as usize] as char]
            .into_iter()
            .skip(usize::from(i == 0))
    });
    std::iter::once('[').chain(pairs).chain(std::iter::once(']'))
}

// Consume at most one extra character, even for a multi-megabyte input.
// Spark measures truncation in UTF-16 units after escaping.
fn cell(chars: impl Iterator<Item = char>, limit: usize, remaining: usize) -> Result<String, Status> {
    let mut text = String::new();
    let mut units = 0;
    for c in chars {
        if limit != 0 && units + c.len_utf16() > limit {
            let suffix = if limit < 4 { "" } else { "..." };
            let keep = limit - suffix.len();
            while units > keep {
                units -= text.pop().unwrap().len_utf16();
            }
            // Java's UTF-8 encoder replaces a split surrogate with '?'.
            if units < keep {
                text.push('?');
            }
            text.push_str(suffix);
            break;
        }
        if text.len() + c.len_utf8() > remaining {
            return Err(too_large());
        }
        text.push(c);
        units += c.len_utf16();
    }
    Ok(text)
}

// Spark Utils.stringHalfWidth counts UTF-16 units plus one for full-width characters.
fn width(s: &str) -> usize {
    s.encode_utf16()
        .map(|c| match c {
            0x1100..=0x115f
            | 0x2e80..=0xa4cf
            | 0xac00..=0xd7a3
            | 0xf900..=0xfaff
            | 0xfe10..=0xfe19
            | 0xfe30..=0xfe6f
            | 0xff00..=0xff60
            | 0xffe0..=0xffe6 => 2,
            _ => 1,
        })
        .sum()
}

fn timestamp(zone: &str, us: i64) -> Result<String, Status> {
    let range = || unsupported("show", "timestamp outside display range");
    let instant = chrono::DateTime::from_timestamp_micros(us).ok_or_else(range)?;
    use crate::spark_kernels::{SparkZone, ZoneConvError};
    // Spark's zone resolution, so short IDs such as HST are the JDK's fixed offsets.
    let offset = match crate::spark_kernels::resolve_spark_zone(zone) {
        Some(SparkZone::Fixed(secs)) => {
            FixedOffset::east_opt(secs).ok_or_else(|| unsupported("show", "invalid time zone offset"))?
        }
        Some(SparkZone::Iana(tz)) => {
            // The checked zone rules: a local year whose offset JDK 17 and chrono-tz disagree on,
            // or one past the transition horizon, is refused instead of shown at a wrong time.
            SparkZone::Iana(tz).utc_micros_to_local_checked(us).map_err(|e| match e {
                ZoneConvError::Overflow => range(),
                ZoneConvError::UnsupportedIanaRange => {
                    unsupported("literal-zone", "timestamp preview outside the JDK-verified zone rules")
                }
            })?;
            instant.with_timezone(&tz).offset().fix()
        }
        None => return Err(unsupported("show", "unknown time zone")),
    };
    let local = instant.naive_utc().checked_add_offset(offset).ok_or_else(range)?;
    let text = local.format("%Y-%m-%d %H:%M:%S%.6f").to_string();
    Ok(text.trim_end_matches('0').trim_end_matches('.').to_owned())
}

fn value(col: &ArrayRef, i: usize, limit: usize, remaining: usize) -> Result<String, Status> {
    if col.is_null(i) {
        return cell("NULL".chars(), limit, remaining);
    }
    let text = match col.data_type() {
        ArrowType::Utf8 => return cell(escape(col.as_string::<i32>().value(i)), limit, remaining),
        ArrowType::Binary => return cell(hex(col.as_binary::<i32>().value(i)), limit, remaining),
        ArrowType::Float32 => analyze::float32_name(col.as_primitive::<Float32Type>().value(i)),
        ArrowType::Float64 => {
            let v = col.as_primitive::<Float64Type>().value(i);
            analyze::float_name(v, format!("{v:?}"), format!("{v:e}"))
        }
        ArrowType::Date32 => {
            let days = col.as_primitive::<Date32Type>().value(i);
            days.checked_add(NaiveDate::default().num_days_from_ce())
                .and_then(NaiveDate::from_num_days_from_ce_opt)
                .ok_or_else(|| unsupported("show", "date outside display range"))?
                .to_string()
        }
        ArrowType::Timestamp(TimeUnit::Microsecond, Some(zone)) => {
            timestamp(zone, col.as_primitive::<TimestampMicrosecondType>().value(i))?
        }
        // Only bounded scalar numbers and booleans reach the Arrow formatter.
        _ => arrow_cast::display::array_value_to_string(col, i).map_err(err)?,
    };
    cell(text.chars(), limit, remaining)
}

pub(crate) struct Preview {
    count: usize,
    truncate: i32,
    vertical: bool,
    names: Vec<String>,
    rows: Vec<Vec<String>>,
    remaining: usize,
    more: bool,
}

impl Preview {
    pub fn new(request: &pb::ShowString, schema: &Schema) -> Result<Self, Status> {
        let mut names = vec![];
        let mut remaining = MAX_BYTES;
        for field in schema.fields() {
            use ArrowType::*;
            if !matches!(
                field.data_type(),
                Null | Boolean
                    | Int8
                    | Int16
                    | Int32
                    | Int64
                    | Float32
                    | Float64
                    | Decimal128(..)
                    | Utf8
                    | Binary
                    | Date32
                    | Timestamp(TimeUnit::Microsecond, Some(_))
            ) {
                return Err(unsupported("show", "unsupported preview type"));
            }
            let name = cell(escape(field.name()), 0, remaining)?;
            remaining = remaining.checked_sub(size_of::<String>() + name.capacity()).ok_or_else(too_large)?;
            names.push(name);
        }
        Ok(Self {
            count: count(request),
            truncate: request.truncate,
            vertical: request.vertical,
            names,
            rows: vec![],
            remaining,
            more: false,
        })
    }

    pub fn push(&mut self, batch: RecordBatch) -> Result<(), Status> {
        let limit = self.truncate.max(0) as usize;
        for i in 0..batch.num_rows() {
            if self.rows.len() == self.count {
                self.more = true;
                break;
            }
            let overhead = size_of::<Vec<String>>() + batch.num_columns() * size_of::<String>();
            self.remaining = self.remaining.checked_sub(overhead).ok_or_else(too_large)?;
            let mut row = Vec::with_capacity(batch.num_columns());
            for col in batch.columns() {
                let text = value(col, i, limit, self.remaining)?;
                self.remaining = self.remaining.checked_sub(text.capacity()).ok_or_else(too_large)?;
                row.push(text);
            }
            self.rows.push(row);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<RecordBatch, Status> {
        let mut text = Output(String::new());
        let mut widths = vec![3; self.names.len()];
        for row in &self.rows {
            for (w, cell) in widths.iter_mut().zip(row) {
                *w = (*w).max(width(cell));
            }
        }
        if self.vertical {
            let names = self.names.iter().map(|s| width(s)).max().unwrap_or(0).max(3);
            let data = widths.into_iter().max().unwrap_or(3);
            for (i, row) in self.rows.iter().enumerate() {
                let header = format!("-RECORD {i}");
                text.push(&header)?;
                text.fill('-', (names + data + 5).saturating_sub(header.len()))?;
                text.push("\n")?;
                for (name, cell) in self.names.iter().zip(row) {
                    text.push(" ")?;
                    text.padded(name, names, false)?;
                    text.push(" | ")?;
                    text.padded(cell, data, false)?;
                    text.push(" \n")?;
                }
            }
        } else {
            for (w, name) in widths.iter_mut().zip(&self.names) {
                *w = (*w).max(width(name));
            }
            let border = |text: &mut Output| {
                text.push("+")?;
                for &w in &widths {
                    text.fill('-', w)?;
                    text.push("+")?;
                }
                text.push("\n")
            };
            let line = |text: &mut Output, row: &[String]| {
                text.push("|")?;
                for (cell, &w) in row.iter().zip(&widths) {
                    text.padded(cell, w, self.truncate > 0)?;
                    text.push("|")?;
                }
                text.push("\n")
            };
            border(&mut text)?;
            line(&mut text, &self.names)?;
            border(&mut text)?;
            for row in &self.rows {
                line(&mut text, row)?;
            }
            border(&mut text)?;
        }
        // Dataset.showString (v4.3.0) appends one footer without a newline.
        // The caller's println is separate from the Connect string value.
        if self.vertical && self.rows.is_empty() {
            text.push("(0 rows)")?;
        } else if self.more {
            let n = self.rows.len();
            text.push(&format!("only showing top {n} row{}", if n == 1 { "" } else { "s" }))?;
        }
        RecordBatch::try_new(schema(), vec![Arc::new(arrow_array::StringArray::from(vec![text.0]))])
            .map_err(err)
    }
}

struct Output(String);

impl Output {
    fn push(&mut self, s: &str) -> Result<(), Status> {
        if s.len() > MAX_BYTES - self.0.len() {
            return Err(too_large());
        }
        self.0.push_str(s);
        Ok(())
    }

    fn fill(&mut self, ch: char, count: usize) -> Result<(), Status> {
        if count > (MAX_BYTES - self.0.len()) / ch.len_utf8() {
            return Err(too_large());
        }
        self.0.extend(std::iter::repeat_n(ch, count));
        Ok(())
    }

    fn padded(&mut self, s: &str, columns: usize, right: bool) -> Result<(), Status> {
        let spaces = columns - width(s);
        if right {
            self.fill(' ', spaces)?;
        }
        self.push(s)?;
        if !right {
            self.fill(' ', spaces)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::{BinaryArray, Date32Array, Float32Array, Int32Array, StringArray};

    fn show(col: ArrayRef, n: i32, truncate: i32, vertical: bool) -> Result<String, Status> {
        let request = pb::ShowString { num_rows: n, truncate, vertical, ..Default::default() };
        let batch = RecordBatch::try_from_iter([("x", col)]).unwrap();
        let mut preview = Preview::new(&request, &batch.schema())?;
        preview.push(batch)?;
        let batch = preview.finish()?;
        Ok(batch.column(0).as_string::<i32>().value(0).to_owned())
    }

    fn rejected(err: Status) {
        assert!(err.message().contains("[U-show]"), "{err}");
    }

    #[test]
    fn unsupported_columns_are_rejected_even_for_no_rows() {
        let child = Arc::new(Field::new("child", ArrowType::Utf8, true));
        for ty in [
            ArrowType::Struct(vec![child.clone()].into()),
            ArrowType::List(child.clone()),
            ArrowType::Map(child, false),
            ArrowType::Timestamp(TimeUnit::Microsecond, None),
            ArrowType::Timestamp(TimeUnit::Second, Some("UTC".into())),
            ArrowType::LargeBinary,
        ] {
            let schema = Schema::new(vec![Field::new("x", ty, true)]);
            rejected(Preview::new(&Default::default(), &schema).err().unwrap());
        }
    }

    #[test]
    fn exact_footer_and_vertical_zero_rows_follow_dataset_show_string() {
        let rows: ArrayRef = Arc::new(Int32Array::from(vec![1, 2]));
        assert_eq!(show(rows.clone(), 0, 0, true).unwrap(), "(0 rows)");
        assert_eq!(show(Arc::new(Int32Array::from(Vec::<i32>::new())), 1, 0, true).unwrap(), "(0 rows)");
        assert_eq!(
            show(rows.clone(), 0, 0, false).unwrap(),
            "+---+\n|x  |\n+---+\n+---+\nonly showing top 0 rows"
        );
        assert_eq!(
            show(rows.clone(), 1, 0, true).unwrap(),
            "-RECORD 0--\n x   | 1   \nonly showing top 1 row"
        );
        assert_eq!(show(rows, 2, 4, false).unwrap(), "+---+\n|  x|\n+---+\n|  1|\n|  2|\n+---+\n");
    }

    #[test]
    fn dates_timestamps_and_escaped_text() {
        for date in [100_000_000, i32::MAX, i32::MIN] {
            rejected(show(Arc::new(Date32Array::from(vec![date])), 1, 0, false).unwrap_err());
        }
        assert!(show(Arc::new(Date32Array::from(vec![0])), 1, 0, false).unwrap().contains("1970-01-01"));
        for (tz, expected) in [
            ("+05:30", "1970-01-01 05:30:00.1234"),
            ("-08:00", "1969-12-31 16:00:00.1234"),
            ("UTC", "1970-01-01 00:00:00.1234"),
            ("Z", "1970-01-01 00:00:00.1234"),
            ("America/Los_Angeles", "1969-12-31 16:00:00.1234"),
        ] {
            assert_eq!(timestamp(tz, 123_400).unwrap(), expected);
        }
        rejected(timestamp("no/such/zone", 0).unwrap_err());
        rejected(timestamp("UTC", i64::MAX).unwrap_err());
        // Spark shows 2025-06-30 20:00:00 (JDK 17: -04:00) and 2007-07-01 09:00:00; chrono-tz
        // would show 21:00 and 08:00, so those years, and IANA years >= 2099, are refused.
        let zone_refused = |err: Status| assert!(err.message().contains("[U-literal-zone]"), "{err}");
        let asuncion = arrow_array::TimestampMicrosecondArray::from(vec![1_751_328_000_000_000])
            .with_timezone("America/Asuncion");
        zone_refused(show(Arc::new(asuncion), 1, 0, false).unwrap_err());
        zone_refused(timestamp("Asia/Choibalsan", 1_183_248_000_000_000).unwrap_err());
        zone_refused(timestamp("America/Los_Angeles", 4_102_444_800_000_000).unwrap_err());
        assert_eq!(timestamp("America/Asuncion", 1_704_067_200_000_000).unwrap(), "2023-12-31 21:00:00");
        // JDK SHORT_IDS: HST is a fixed -10:00 (chrono-tz Honolulu: 13:30 in 1900, and no horizon).
        assert_eq!(timestamp("HST", -2_208_988_800_000_000).unwrap(), "1899-12-31 14:00:00");
        assert_eq!(timestamp("HST", 4_102_444_800_000_000).unwrap(), "2099-12-31 14:00:00");
        assert_eq!(timestamp("EST", 0).unwrap(), "1969-12-31 19:00:00");
        assert_eq!(timestamp("MST", 0).unwrap(), "1969-12-31 17:00:00");
        assert_eq!(cell(escape("a\nbcde"), 6, 100).unwrap(), "a\\n...");
        assert_eq!(cell(escape("\u{1f600}ab"), 3, 100).unwrap(), "\u{1f600}a");
        assert_eq!(cell(hex(&[0, 0xff, 0x2a]), 0, 100).unwrap(), "[00 FF 2A]");
    }

    #[test]
    fn float32_cells_match_jdk17_to_pretty_string() {
        let cases = [
            (262144.125, "262144.12"),
            (131072.125, "131072.12"),
            (131072.625, "131072.62"),
            (131072.375, "131072.38"),
            (-262144.125, "-262144.12"),
            (f32::from_bits(1), "1.4E-45"),
            (-f32::from_bits(1), "-1.4E-45"),
            (f32::from_bits(2), "2.8E-45"),
            (f32::from_bits(71), "1.0E-43"),
            (f32::MIN_POSITIVE.next_down(), "1.1754942E-38"),
            (f32::MIN_POSITIVE, "1.17549435E-38"),
            (f32::MIN_POSITIVE.next_up(), "1.1754945E-38"),
            (f32::MAX, "3.4028235E38"),
            (f32::from_bits(0x69000000), "9.6714065E24"),
            (11111111111.0, "1.11111107E10"),
            (1e7, "1.0E7"),
            (1e7f32.next_down(), "9999999.0"),
            (1e-3, "0.001"),
            (1e-3f32.next_down(), "9.999999E-4"),
            (1e-4, "1.0E-4"),
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (f32::NAN, "NaN"),
            (f32::INFINITY, "Infinity"),
            (f32::NEG_INFINITY, "-Infinity"),
        ];
        let floats: ArrayRef = Arc::new(Float32Array::from_iter_values(cases.iter().map(|c| c.0)));
        for (i, (v, expected)) in cases.into_iter().enumerate() {
            assert_eq!(value(&floats, i, 0, 100).unwrap(), expected, "{v:?}");
        }
    }

    #[test]
    fn preview_budget_bounds_cells_padding_and_row_storage() {
        let huge = "a".repeat(MAX_BYTES + 1);
        let s: ArrayRef = Arc::new(StringArray::from(vec![huge.as_str()]));
        let binary: ArrayRef = Arc::new(BinaryArray::from(vec![huge.as_bytes()]));
        for (column, prefix) in [(s, "aaa..."), (binary, "[61...")] {
            assert!(show(column.clone(), i32::MAX, 6, false).unwrap().contains(prefix));
            rejected(show(column, i32::MAX, 0, false).unwrap_err());
        }
        let wide = "x".repeat(128 * 1024);
        let mut values = vec![""; 1000];
        values[0] = &wide;
        let column: ArrayRef = Arc::new(StringArray::from(values));
        for vertical in [false, true] {
            rejected(show(column.clone(), i32::MAX, 0, vertical).unwrap_err());
        }
        let tiny: ArrayRef = Arc::new(Int32Array::from(vec![1; 200_000]));
        rejected(show(tiny, i32::MAX, 20, false).unwrap_err());
    }
}
