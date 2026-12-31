//! Render allowlisted scan inputs and their aligned projections.
use crate::{
    backend::ExecutionGuard,
    logical::{Budget, Id, Result},
    sources::{NativeFunction, RemoteTarget, Scan, ScanInput},
    types::{goose_type, quote_str},
    unsupported,
};
use tonic::Status;

fn quote_ident(name: &str) -> Result<String> {
    if name.is_empty() || name.contains('\0') {
        return Err(Status::invalid_argument("empty scan identifier or embedded NUL"));
    }
    Ok(format!(r#""{}""#, name.replace('"', r#""""#)))
}

fn remote_relation(target: &RemoteTarget) -> Result<String> {
    let named = |mount: &str, namespace: &[String], table: &str| -> Result<String> {
        let mut parts = vec![quote_ident(mount)?];
        for part in namespace {
            parts.push(quote_ident(part)?);
        }
        parts.push(quote_ident(table)?);
        Ok(parts.join("."))
    };
    Ok(match target {
        RemoteTarget::Managed { mount, namespace, table } => named(mount, namespace, table)?,
        RemoteTarget::Iceberg { mount, namespace, table, snapshot_id } => {
            format!("{} AT (VERSION => {snapshot_id})", named(mount, namespace, table)?)
        }
        RemoteTarget::IcebergUri { uri, snapshot_id } => {
            format!("read_iceberg({}, snapshot_id => {snapshot_id})", quote_str(uri))
        }
    })
}

pub fn probe(target: &RemoteTarget) -> Result<String> {
    let sql = format!("SELECT * FROM {} LIMIT 0", remote_relation(target)?);
    if sql.len() > Budget::LIMIT {
        return Err(unsupported("expansion", "SQL byte budget"));
    }
    Ok(sql)
}

fn relation(input: &ScanInput) -> Result<String> {
    Ok(match input {
        ScanInput::NativeCall { function, path, .. } => {
            let name = match function {
                NativeFunction::ReadParquet => "read_parquet",
            };
            format!("{name}({})", quote_str(path))
        }
        ScanInput::Remote(target) => remote_relation(target)?,
        #[cfg(test)]
        ScanInput::NamedRelation(parts) => {
            if parts.is_empty() {
                return Err(Status::invalid_argument("missing relation identifier"));
            }
            parts.iter().map(|part| quote_ident(part)).collect::<Result<Vec<_>>>()?.join(".")
        }
        ScanInput::LocalBatches => "__gc_local".into(),
    })
}

// Only ordered LocalRelation imports expose an ordinal to the pipeline.
pub fn local(columns: &[Id], ord: Id) -> Result<String> {
    let cols =
        columns.iter().enumerate().map(|(i, id)| format!("v{i} AS _{id}")).collect::<Vec<_>>().join(", ");
    let table = relation(&ScanInput::LocalBatches)?;
    Ok(format!("SELECT {cols}, __ord AS _{ord}, __ord AS _0 FROM {table}"))
}

pub fn render(scan: &Scan) -> Result<String> {
    let mut sql = String::new();
    for (i, input) in scan.inputs.iter().enumerate() {
        let known_empty = matches!(input, ScanInput::NativeCall { known_empty: true, .. });
        if i != 0 {
            sql.push_str(" UNION ALL ");
        }
        sql.push_str("SELECT ");
        if let ScanInput::Remote(target) = input {
            let Some(guard) = scan.guards.get(i) else {
                return Err(Status::internal("missing remote schema guard"));
            };
            let fields = match guard {
                ExecutionGuard::RemoteSchema(guard) if &guard.target == target => &guard.fields,
                ExecutionGuard::RemoteSchema(_) | ExecutionGuard::LocalFileFingerprint(_) => {
                    return Err(Status::internal("wrong remote schema guard"));
                }
            };
            // Placement may prune columns, but must preserve their original order and types.
            let mut remaining = fields.iter();
            for column in &scan.columns {
                let name = column.names.get(i).and_then(Option::as_ref);
                if !remaining.any(|f| name == Some(&f.name) && column.ty == f.ty) {
                    return Err(Status::internal("projection disagrees with remote schema guard"));
                }
            }
        }
        if scan.columns.is_empty() {
            sql.push_str("1 AS _row");
        }
        for (j, c) in scan.columns.iter().enumerate() {
            if j != 0 {
                sql.push_str(", ");
            }
            let value = match &c.names[i] {
                Some(name) if !known_empty => quote_ident(name)?,
                _ => format!("CAST(NULL AS {})", goose_type(&c.ty)?),
            };
            sql.push_str(&format!("{value} AS _{}", c.id));
            if sql.len() > Budget::LIMIT {
                return Err(unsupported("expansion", "SQL byte budget"));
            }
        }
        if known_empty {
            sql.push_str(" WHERE FALSE");
        } else {
            sql.push_str(" FROM ");
            sql.push_str(&relation(input)?);
        }
        if sql.len() > Budget::LIMIT {
            return Err(unsupported("expansion", "SQL byte budget"));
        }
    }
    Ok(sql)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir::DataType as T, sources::ScanColumn};
    use std::sync::Arc;

    fn input(path: String) -> ScanInput {
        ScanInput::NativeCall { function: NativeFunction::ReadParquet, path, known_empty: false }
    }

    #[test]
    fn scan_identifiers_and_union_expansion_are_bounded() {
        for parts in [vec![], vec!["".into()], vec!["db".into(), "a\0b".into()]] {
            let error = relation(&ScanInput::NamedRelation(parts)).unwrap_err();
            assert_eq!(error.code(), tonic::Code::InvalidArgument);
            assert!(!error.message().contains("parquet"));
        }
        let scan = Scan {
            inputs: vec![input("fixture".into()); 2].into(),
            guards: Arc::default(),
            columns: vec![ScanColumn { id: 1, ty: T::Int, names: vec![Some("x".repeat(524_288)); 2].into() }],
            bounds: None,
            row_anchor: None,
        };
        assert!(render(&scan).unwrap_err().message().contains("[U-expansion]"));
        let scan = Scan {
            inputs: vec![input("x".repeat(Budget::LIMIT))].into(),
            guards: Arc::default(),
            columns: vec![],
            bounds: None,
            row_anchor: None,
        };
        assert!(render(&scan).unwrap_err().message().contains("[U-expansion]"));
    }
}
