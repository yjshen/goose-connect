//! Render allowlisted scan inputs and their aligned projections.
use crate::{
    logical::{Budget, Id, Result},
    sources::{NativeFunction, Scan, ScanInput},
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

fn relation(input: &ScanInput) -> Result<String> {
    Ok(match input {
        ScanInput::NativeCall { function, path, .. } => {
            let name = match function {
                NativeFunction::ReadParquet => "read_parquet",
            };
            format!("{name}({})", quote_str(path))
        }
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
