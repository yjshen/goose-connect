//! Bind local file inputs to one scan with an explicit projection per file.
mod parquet;
mod paths;

use crate::{
    errors::{SparkErrorSite, SparkExceptionKind, plain_analysis},
    ir::{DataType as T, Field, FileFormat},
    logical::{Attr, Budget, Id, Op, Result},
    unsupported,
};
use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};
use tonic::Status;

#[derive(Clone, Debug, PartialEq)]
pub struct LocalFile {
    pub path: String,
    pub empty_groups: bool,
    listed: PathBuf,
    fingerprint: Fingerprint,
}

#[derive(Clone, Debug, PartialEq)]
struct Fingerprint {
    is_file: bool,
    len: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64),
}

impl Fingerprint {
    fn read(meta: &fs::Metadata) -> io::Result<Self> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;
        Ok(Self {
            is_file: meta.is_file(),
            len: meta.len(),
            modified: meta.modified()?,
            #[cfg(unix)]
            identity: (meta.dev(), meta.ino()),
        })
    }
}

impl LocalFile {
    #[cfg(test)]
    pub fn fixture() -> Self {
        paths::resolve(&["Cargo.toml".into()], None).unwrap().pop().unwrap()
    }

    fn display(&self) -> String {
        format!("file:{}", self.listed.display())
    }

    fn changed(&self, e: io::Error) -> Status {
        match e.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::NotADirectory => {
                self.failure("FAILED_READ_FILE.FILE_NOT_EXIST")
            }
            _ => unsupported("scan-runtime", self.display()),
        }
    }

    pub fn check(&self) -> Result<()> {
        let real = self.listed.canonicalize().map_err(|e| self.changed(e))?;
        if real != Path::new(&self.path) {
            return Err(unsupported("scan-runtime", self.display()));
        }
        let current =
            real.metadata().and_then(|meta| Fingerprint::read(&meta)).map_err(|e| self.changed(e))?;
        if current != self.fingerprint {
            return Err(unsupported("scan-runtime", self.display()));
        }
        Ok(())
    }

    pub fn failure(&self, condition: &'static str) -> Status {
        SparkErrorSite::new(condition, SparkExceptionKind::SparkException)
            .error(vec![self.display()])
            .into_status()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScanColumn {
    pub id: Id,
    pub ty: T,
    // One physical name per file, or None for a typed NULL.
    pub names: Arc<[Option<String>]>,
}

impl ScanColumn {
    pub fn can_anchor(&self) -> bool {
        matches!(
            self.ty,
            T::Boolean
                | T::Byte
                | T::Short
                | T::Int
                | T::Long
                | T::Float
                | T::Double
                | T::Date
                | T::Timestamp
                | T::Decimal(..)
                | T::String
        ) && self.names.iter().all(Option::is_some)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FileScan {
    pub files: Arc<[LocalFile]>,
    pub columns: Vec<ScanColumn>,
    pub row_anchor: Option<Id>,
}

fn check_name(name: &str) -> Result<()> {
    if name.is_empty()
        || name.contains('\0')
        || !name.is_ascii()
        || name.eq_ignore_ascii_case("_tmp_metadata_row_index")
    {
        return Err(unsupported("parquet-type", "empty, non-ASCII or reserved Parquet column name"));
    }
    Ok(())
}

fn check_conf(conf: &HashMap<String, String>) -> Result<()> {
    let defaults = crate::default_conf();
    for (k, v) in conf {
        let supported = match k.as_str() {
            "spark.sql.parquet.datetimeRebaseModeInRead" | "spark.sql.parquet.int96RebaseModeInRead" => {
                v.eq_ignore_ascii_case("EXCEPTION") || v.eq_ignore_ascii_case("CORRECTED")
            }
            "spark.sql.caseSensitive" => v.eq_ignore_ascii_case("false"),
            key if key.starts_with("spark.sql.parquet.") => {
                defaults.get(key).is_some_and(|default| default.eq_ignore_ascii_case(v))
            }
            _ => continue,
        };
        if !supported {
            return Err(unsupported("parquet-conf", k));
        }
    }
    Ok(())
}

fn check_schema(fields: &[Field]) -> Result<()> {
    let mut seen = HashSet::new();
    let duplicate =
        fields.iter().map(|f| f.name.to_ascii_lowercase()).filter(|name| !seen.insert(name.clone())).min();
    if let Some(name) = duplicate {
        return Err(plain_analysis("COLUMN_ALREADY_EXISTS", [format!("`{}`", name.replace("`", "``"))]));
    }
    for field in fields {
        check_name(&field.name)?;
        if !matches!(
            field.ty,
            T::Boolean
                | T::Byte
                | T::Short
                | T::Int
                | T::Long
                | T::Float
                | T::Double
                | T::Date
                | T::Timestamp
                | T::Decimal(..)
                | T::String
                | T::Binary
        ) {
            return Err(unsupported("parquet-type", &field.name));
        }
    }
    Ok(())
}

pub fn bind(
    paths: Vec<String>,
    format: FileFormat,
    schema: Option<Vec<Field>>,
    conf: &HashMap<String, String>,
    budget: &mut Budget,
) -> Result<(Op, Vec<Attr>)> {
    let options = match format {
        FileFormat::Parquet { options } => options,
        FileFormat::Csv { .. } | FileFormat::Json => return Err(unsupported("source", "CSV or JSON")),
        FileFormat::Text { .. } => return Err(unsupported("format", "text")),
    };
    check_conf(conf)?;
    if paths.is_empty() || paths.iter().any(String::is_empty) {
        return Err(unsupported("parquet-option", "missing or empty input path"));
    }
    if let Some(key) = options.keys().min() {
        return Err(unsupported("parquet-option", key));
    }
    let root = std::env::var_os("GOOSE_CONNECT_ROOT");
    let mut files = paths::resolve(&paths, root.as_deref().map(Path::new))?;
    if let Some(fields) = &schema {
        check_schema(fields)?;
    }
    let mut fields = schema;
    let infer = fields.is_none();
    let mut physical = Vec::new();
    for file in &mut files {
        let footer = parquet::schema(file)?;
        if infer {
            if let Some(expected) = &fields {
                if *expected != footer {
                    return Err(unsupported("parquet-schema-merge", file.display()));
                }
            } else {
                fields = Some(footer.clone());
            }
        }
        physical
            .push(footer.into_iter().map(|f| (f.name.to_ascii_lowercase(), f)).collect::<HashMap<_, _>>());
    }
    let fields = fields.ok_or_else(|| plain_analysis("UNABLE_TO_INFER_SCHEMA", ["Parquet".into()]))?;
    if fields.is_empty() {
        return Err(unsupported("scan-empty-schema", "no fields"));
    }
    let mut columns = vec![];
    let mut attrs = vec![];
    for field in fields {
        let id = budget.id()?;
        let mut names = Vec::with_capacity(files.len());
        let key = field.name.to_ascii_lowercase();
        for file in &physical {
            let found = file.get(&key);
            if found.is_some_and(|f| f.ty != field.ty) {
                return Err(unsupported("parquet-schema-cast", &field.name));
            }
            names.push(found.map(|f| f.name.clone()));
        }
        columns.push(ScanColumn { id, ty: field.ty.clone(), names: names.into() });
        attrs.push(Attr { id, name: field.name, ty: field.ty, nullable: true, qualifier: None });
    }
    let op = if files.is_empty() {
        Op::Empty(columns.into_iter().map(|c| (c.id, c.ty)).collect())
    } else {
        Op::Scan(FileScan { files: files.into(), columns, row_anchor: None })
    };
    Ok((op, attrs))
}

#[cfg(test)]
mod tests;
