//! Bind local file inputs to one scan with an explicit projection per file.
mod parquet;
mod paths;

use crate::{
    backend::{Discovery, Evidence, ExecutionGuard},
    errors::{SparkErrorSite, SparkExceptionKind, plain_analysis},
    ir::{DataType as T, Field, RawScan},
    logical::{Attr, Budget, Result},
    sources::{BoundScan, NativeFunction, PreparedScan, Provider, Scan, ScanBounds, ScanColumn, ScanInput},
    unsupported,
};
use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
    time::SystemTime,
};
use tonic::Status;

#[derive(Clone, Debug, PartialEq)]
pub struct LocalFile {
    pub path: String,
    pub known_empty: bool,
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
        if crate::types::contains_temporal_foundation(&field.ty) {
            return Err(unsupported("type", "interval/time in Parquet"));
        }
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

pub struct Parquet;

impl Provider for Parquet {
    fn name(&self) -> &'static str {
        "parquet"
    }

    fn owns_conf(&self, key: &str) -> bool {
        key.starts_with("spark.sql.parquet.")
    }

    fn schema_error(&self, detail: &str) -> Option<Status> {
        Some(crate::unsupported("parquet-type", detail))
    }

    fn requires_path(&self) -> bool {
        // Missing paths have a reader-specific refusal after configuration checks.
        false
    }

    fn prepare(&self, raw: Arc<RawScan>, conf: &HashMap<String, String>) -> Result<Box<dyn PreparedScan>> {
        check_conf(conf)?;
        if raw.paths.is_empty() || raw.paths.iter().any(String::is_empty) {
            return Err(unsupported("parquet-option", "missing or empty input path"));
        }
        if let Some(key) = raw.options.keys().next() {
            return Err(unsupported("parquet-option", key));
        }
        Ok(Box::new(PreparedParquet(raw)))
    }
}

#[derive(Debug)]
struct PreparedParquet(Arc<RawScan>);

#[derive(Debug)]
pub struct ParquetEvidence {
    files: Vec<LocalFile>,
    inferred: Option<Vec<Field>>,
    physical: Vec<HashMap<String, (usize, Field)>>,
    bounds: Vec<Option<parquet::Bounds>>,
}

pub fn discover(raw: &RawScan, cancelled: &AtomicBool) -> Result<ParquetEvidence> {
    let root = std::env::var_os("GOOSE_CONNECT_ROOT");
    let mut files = paths::resolve(&raw.paths, root.as_deref().map(Path::new), cancelled)?;
    if let Some(fields) = &raw.schema {
        check_schema(fields)?;
    }
    let mut inferred = None;
    let mut physical = Vec::new();
    let mut bounds = Vec::new();
    for file in &mut files {
        crate::backend::check_cancelled(cancelled)?;
        let (footer, stats) = parquet::schema(file)?;
        bounds.push(stats);
        // Stop at the first conflicting footer, before opening a later file.
        if raw.schema.is_none() {
            if let Some(expected) = &inferred {
                if *expected != footer {
                    return Err(unsupported("parquet-schema-merge", file.display()));
                }
            } else {
                inferred = Some(footer.clone());
            }
        }
        physical.push(
            footer
                .into_iter()
                .enumerate()
                .map(|(idx, f)| (f.name.to_ascii_lowercase(), (idx, f)))
                .collect::<HashMap<_, _>>(),
        );
    }
    Ok(ParquetEvidence { files, inferred, physical, bounds })
}

impl PreparedScan for PreparedParquet {
    fn discovery(&self) -> Discovery {
        Discovery::LocalParquetFooters(self.0.clone())
    }

    fn bind(self: Box<Self>, evidence: Evidence, budget: &mut Budget) -> Result<BoundScan> {
        let Evidence::LocalParquetFooters(data) = evidence else {
            return Err(Status::internal("missing Parquet footer evidence"));
        };
        let ParquetEvidence { files, inferred, physical, bounds } = data.as_ref();
        let fields = self
            .0
            .schema
            .as_ref()
            .or(inferred.as_ref())
            .ok_or_else(|| plain_analysis("UNABLE_TO_INFER_SCHEMA", ["Parquet".into()]))?;
        if fields.is_empty() {
            return Err(unsupported("scan-empty-schema", "no fields"));
        }
        let mut columns = vec![];
        let mut attrs = vec![];
        let mut ranges = HashMap::new();
        for field in fields {
            let id = budget.id()?;
            let mut names = Vec::with_capacity(files.len());
            let mut indices = Vec::with_capacity(files.len());
            let key = field.name.to_ascii_lowercase();
            for file in physical {
                let found = file.get(&key);
                if found.is_some_and(|(_, f)| f.ty != field.ty) {
                    return Err(unsupported("parquet-schema-cast", &field.name));
                }
                names.push(found.map(|(_, f)| f.name.clone()));
                indices.push(found.map(|(idx, _)| *idx));
            }
            // A missing projected column is a typed NULL in that file.
            if crate::types::is_integral(&field.ty) {
                let mut range = None;
                for (name, file) in names.iter().zip(bounds) {
                    let Some(file) = file else {
                        range = None;
                        break;
                    };
                    if name.is_none() || file.rows == 0 {
                        continue;
                    }
                    let Some(&(l, h)) = file.ranges.get(&key) else {
                        range = None;
                        break;
                    };
                    range = Some(range.map_or((l, h), |(a, b): (i64, i64)| (a.min(l), b.max(h))));
                }
                if let Some(range) = range {
                    ranges.insert(id, range);
                }
            }
            columns.push(ScanColumn {
                id,
                ty: field.ty.clone(),
                names: names.into(),
                indices: indices.into(),
            });
            attrs.push(Attr {
                id,
                name: field.name.clone(),
                ty: field.ty.clone(),
                nullable: true,
                qualifier: None,
            });
        }
        let inputs = files
            .iter()
            .map(|file| ScanInput::NativeCall {
                function: NativeFunction::ReadParquet,
                path: file.path.clone(),
                known_empty: file.known_empty,
            })
            .collect();
        let guards = files.iter().cloned().map(ExecutionGuard::LocalFileFingerprint).collect();
        let bounds = bounds
            .iter()
            .try_fold(0u64, |n, file| n.checked_add(file.as_ref()?.rows))
            .map(|rows| ScanBounds { rows, ranges });
        let first_fields: Arc<[Option<(String, T)>]> = physical
            .iter()
            .map(|file| {
                file.values()
                    .find(|(idx, _)| *idx == 0)
                    .map(|(_, f)| (f.name.clone(), f.ty.clone()))
            })
            .collect();
        Ok(BoundScan {
            scan: Scan { inputs, columns, guards, bounds, first_fields },
            attrs,
        })
    }
}

#[cfg(test)]
mod tests;
