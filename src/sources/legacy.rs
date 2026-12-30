//! Preserve decode-time validation for readers that are still rejected at binding.
use super::{PreparedScan, Provider};
use crate::{
    ir::{DataType, Field, RawScan},
    logical::Result,
    unsupported,
};
use std::{collections::HashMap, sync::Arc};
use tonic::Status;

pub(super) struct Legacy(pub &'static str);

impl Provider for Legacy {
    fn name(&self) -> &'static str {
        self.0
    }

    fn validate_options(&self, options: &HashMap<String, String>, schema: Option<&[Field]>) -> Result<()> {
        parse(self.0, options, schema).map(|_| ())
    }

    fn prepare(&self, _: Arc<RawScan>, _: &HashMap<String, String>) -> Result<Box<dyn PreparedScan>> {
        match self.0 {
            "text" => Err(unsupported("format", "text")),
            _ => Err(unsupported("source", "CSV or JSON")),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum FileFormat {
    Json,
    Csv { header: bool, infer: bool, sep: String, quote: String, escape: String, null_value: String },
    Text { whole: bool, line_sep: Option<String> },
}

fn parse(name: &str, options: &HashMap<String, String>, schema: Option<&[Field]>) -> Result<FileFormat> {
    let unsupported_reader = |what: String| unsupported("proto-option", format!("DataFrameReader {what}"));
    let mut format = match name {
        "json" => FileFormat::Json,
        "csv" => FileFormat::Csv {
            header: false,
            infer: false,
            sep: ",".into(),
            quote: "\"".into(),
            escape: "\\".into(),
            null_value: String::new(),
        },
        "text" => {
            if let Some(fields) = schema
                && !matches!(fields, [Field { ty: DataType::String, .. }])
            {
                return Err(Status::invalid_argument("text requires a single STRING column"));
            }
            FileFormat::Text { whole: false, line_sep: None }
        }
        other => return Err(crate::unsupported("format", other)),
    };
    let mut seen = std::collections::HashSet::new();
    for (k, v) in options {
        let mut key = k.to_ascii_lowercase();
        if key == "delimiter" {
            key = "sep".into();
        }
        if !seen.insert(key.clone()) {
            return Err(unsupported_reader(format!("conflicting options for {key}")));
        }
        let boolean = || {
            v.to_ascii_lowercase()
                .parse::<bool>()
                .map_err(|_| Status::invalid_argument(format!("DataFrameReader {k} must be true or false")))
        };
        let byte = || {
            if v.len() == 1 && v.is_ascii() {
                Ok(v.clone())
            } else {
                Err(unsupported_reader(format!("CSV {k} requires one ASCII byte")))
            }
        };
        match (&mut format, key.as_str()) {
            (FileFormat::Csv { header, .. }, "header") => *header = boolean()?,
            (FileFormat::Csv { infer, .. }, "inferschema") => *infer = boolean()?,
            (FileFormat::Csv { sep, .. }, "sep") => {
                // Spark CSVExprUtils decodes escaped delimiters before parsing.
                *sep = match v.as_str() {
                    "\\t" => "\t".into(),
                    "\\r" => "\r".into(),
                    "\\b" => "\x08".into(),
                    "\\f" => "\x0c".into(),
                    "\\\"" | "\\'" | "\\\\" => v[1..].into(),
                    "\\" => {
                        return Err(Status::invalid_argument("CSV delimiter cannot be a single backslash"));
                    }
                    _ => byte()?,
                }
            }
            (FileFormat::Csv { quote, .. }, "quote") => *quote = byte()?,
            (FileFormat::Csv { escape, .. }, "escape") => *escape = byte()?,
            (FileFormat::Csv { null_value, .. }, "nullvalue") => *null_value = v.clone(),
            // The JSON stream reader handles multi-line objects and top-level arrays.
            (FileFormat::Json, "multiline") if boolean()? => {}
            (FileFormat::Json, "infertimestamp") if !boolean()? => {}
            (FileFormat::Text { whole, .. }, "wholetext") => *whole = boolean()?,
            (FileFormat::Text { line_sep, .. }, "linesep") => {
                if v.is_empty() {
                    return Err(Status::invalid_argument("lineSep cannot be empty"));
                }
                *line_sep = Some(v.clone());
            }
            _ => return Err(unsupported_reader(format!("option {k}"))),
        }
    }
    Ok(format)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_defaults_and_overrides() {
        assert_eq!(
            parse("csv", &HashMap::new(), None).unwrap(),
            FileFormat::Csv {
                header: false,
                infer: false,
                sep: ",".into(),
                quote: "\"".into(),
                escape: "\\".into(),
                null_value: String::new(),
            }
        );
        let opts = [
            ("HEADER", "True"),
            ("inferSchema", "true"),
            ("delimiter", "|"),
            ("nullValue", "NA"),
            ("quote", "'"),
            ("escape", "!"),
        ];
        let options = opts.into_iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        assert_eq!(
            parse("csv", &options, None).unwrap(),
            FileFormat::Csv {
                header: true,
                infer: true,
                sep: "|".into(),
                null_value: "NA".into(),
                quote: "'".into(),
                escape: "!".into(),
            }
        );
    }
}
