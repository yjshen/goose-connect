//! Render allowlisted scan inputs and their aligned projections.
use crate::{
    backend::ExecutionGuard,
    emit::{Fragment, RemoteSite},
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

// Record byte positions while writing the identifier. A qualified name's
// primary site is just its final quoted component, before any AT clause.
fn remote_relation(sql: &mut String, target: &RemoteTarget) -> Result<std::ops::Range<usize>> {
    match target {
        RemoteTarget::Managed { mount, namespace, table }
        | RemoteTarget::Iceberg { mount, namespace, table, .. } => {
            for name in std::iter::once(mount).chain(namespace) {
                sql.push_str(&quote_ident(name)?);
                sql.push('.');
            }
            let start = sql.len();
            sql.push_str(&quote_ident(table)?);
            let span = start..sql.len();
            if let RemoteTarget::Iceberg { snapshot_id, .. } = target {
                sql.push_str(&format!(" AT (VERSION => {snapshot_id})"));
            }
            Ok(span)
        }
        RemoteTarget::IcebergUri { uri, snapshot_id } => {
            // c2f8d660 bind_table_factor locates an unresolved table
            // function at its name, not at the URI argument.
            let start = sql.len();
            sql.push_str("read_iceberg");
            let span = start..sql.len();
            sql.push('(');
            sql.push_str(&quote_str(uri));
            sql.push_str(&format!(", snapshot_id => {snapshot_id})"));
            Ok(span)
        }
    }
}

pub fn probe(target: &RemoteTarget) -> Result<String> {
    let mut sql = String::from("SELECT * FROM ");
    remote_relation(&mut sql, target)?;
    sql.push_str(" LIMIT 0");
    if sql.len() > Budget::LIMIT {
        return Err(unsupported("expansion", "SQL byte budget"));
    }
    Ok(sql)
}

fn relation(sql: &mut String, input: &ScanInput) -> Result<Option<std::ops::Range<usize>>> {
    match input {
        ScanInput::NativeCall { function, path, .. } => {
            let name = match function {
                NativeFunction::ReadParquet => "read_parquet",
            };
            sql.push_str(&format!("{name}({})", quote_str(path)));
        }
        ScanInput::Remote(target) => return remote_relation(sql, target).map(Some),
        #[cfg(test)]
        ScanInput::NamedRelation(parts) => {
            if parts.is_empty() {
                return Err(Status::invalid_argument("missing relation identifier"));
            }
            sql.push_str(&parts.iter().map(|part| quote_ident(part)).collect::<Result<Vec<_>>>()?.join("."));
        }
    }
    Ok(None)
}

// Only ordered LocalRelation imports expose an ordinal to the pipeline.
pub fn local(columns: &[Id], ord: Id, table: &str) -> String {
    let cols =
        columns.iter().enumerate().map(|(i, id)| format!("v{i} AS _{id}")).collect::<Vec<_>>().join(", ");
    format!("SELECT {cols}, __ord AS _{ord}, __ord AS _0 FROM {table}")
}

pub fn render(scan: &Scan, guard_base: usize) -> Result<Fragment> {
    let mut sql = String::new();
    let mut remote_sites = vec![];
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
            if let Some(table_span) = relation(&mut sql, input)? {
                // A site's guard index is positional. Never assume alignment.
                if !matches!(scan.guards.get(i), Some(ExecutionGuard::RemoteSchema(_))) {
                    return Err(Status::internal("remote site without its schema guard"));
                }
                remote_sites.push(RemoteSite { guard_index: guard_base + i, table_span });
            }
        }
        if sql.len() > Budget::LIMIT {
            return Err(unsupported("expansion", "SQL byte budget"));
        }
    }
    Ok(Fragment { sql, remote_sites })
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
            let error = relation(&mut String::new(), &ScanInput::NamedRelation(parts)).unwrap_err();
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
        assert!(render(&scan, 0).unwrap_err().message().contains("[U-expansion]"));
        let scan = Scan {
            inputs: vec![input("x".repeat(Budget::LIMIT))].into(),
            guards: Arc::default(),
            columns: vec![],
            bounds: None,
            row_anchor: None,
        };
        assert!(render(&scan, 0).unwrap_err().message().contains("[U-expansion]"));
    }
}
