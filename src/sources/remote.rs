//! Pure preparation and binding for remote catalog and snapshot reads.
use super::*;
use crate::ir;

/// The operator resolves Spark names to Goose mounts during discovery.
#[derive(Clone, Debug, PartialEq)]
pub enum RemoteRequest {
    Named { parts: Vec<String>, snapshot_id: Option<i64> },
    Uri { uri: String, snapshot_id: i64 },
}

/// Canonical discovery key and the only remote input accepted by the emitter.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum RemoteTarget {
    Managed { mount: String, namespace: Vec<String>, table: String },
    Iceberg { mount: String, namespace: Vec<String>, table: String, snapshot_id: i64 },
    IcebergUri { uri: String, snapshot_id: i64 },
}

pub(super) struct IcebergProvider;

pub(super) fn check_conf(conf: &HashMap<String, String>) -> Result<()> {
    if conf.get("spark.sql.caseSensitive").is_some_and(|v| !v.eq_ignore_ascii_case("false")) {
        return Err(unsupported("configuration", "spark.sql.caseSensitive"));
    }
    Ok(())
}

fn snapshot_id<'a>(options: impl IntoIterator<Item = (&'a String, &'a String)>) -> Result<i64> {
    let mut normalized = HashMap::new();
    for (key, value) in options {
        if normalized.insert(key.to_ascii_lowercase(), value).is_some() {
            return Err(Status::invalid_argument("duplicate Iceberg option"));
        }
    }
    if normalized.keys().any(|k| k != "snapshot-id") {
        return Err(unsupported("proto-option", "Iceberg supports only snapshot-id"));
    }
    normalized
        .get("snapshot-id")
        .ok_or_else(|| unsupported("format", "Iceberg requires explicit snapshot-id"))?
        .parse::<i64>()
        .ok()
        .filter(|id| *id >= 0)
        .ok_or_else(|| Status::invalid_argument("Iceberg snapshot-id must be a non-negative i64"))
}

impl Provider for IcebergProvider {
    fn name(&self) -> &'static str {
        "iceberg"
    }

    fn validate_options(
        &self,
        options: &HashMap<String, String>,
        schema: Option<&[ir::Field]>,
    ) -> Result<()> {
        if schema.is_some() {
            return Err(unsupported("proto-option", "Iceberg user schema"));
        }
        snapshot_id(options).map(|_| ())
    }

    fn prepare(&self, raw: Arc<RawScan>, conf: &HashMap<String, String>) -> Result<Box<dyn PreparedScan>> {
        check_conf(conf)?;
        if raw.schema.is_some() {
            return Err(unsupported("proto-option", "Iceberg user schema"));
        }
        let [path] = raw.paths.as_slice() else {
            return Err(unsupported("proto-option", "Iceberg requires exactly one table or URI"));
        };
        let snapshot_id = snapshot_id(&raw.options)?;
        let request = if path.contains("://") {
            RemoteRequest::Uri { uri: path.clone(), snapshot_id }
        } else {
            if path.contains(['/', '\\', ':']) {
                return Err(unsupported("source", "Iceberg cannot read filesystem paths"));
            }
            RemoteRequest::Named { parts: ir::split_name(path)?, snapshot_id: Some(snapshot_id) }
        };
        Ok(Box::new(request))
    }
}

impl RemoteRequest {
    pub fn table_not_found(&self) -> Status {
        match self {
            Self::Named { parts, .. } => crate::errors::table_not_found(parts),
            // Never expose storage locations in a diagnostic.
            Self::Uri { .. } => crate::errors::table_not_found(&["iceberg".into()]),
        }
    }
}

impl PreparedScan for RemoteRequest {
    fn discovery(&self) -> Discovery {
        Discovery::Schema(self.clone())
    }

    fn bind(self: Box<Self>, evidence: Evidence, budget: &mut Budget) -> Result<BoundScan> {
        let Evidence::RemoteSchema(guard) = evidence else {
            return Err(Status::internal("missing remote schema evidence"));
        };
        if guard.request != *self {
            return Err(Status::failed_precondition("remote schema target changed"));
        }
        let qualifier = match self.as_ref() {
            Self::Named { parts, .. } => parts.last().cloned(),
            Self::Uri { .. } => None,
        };
        let mut columns = Vec::new();
        let mut attrs = Vec::new();
        for (idx, field) in guard.fields.iter().enumerate() {
            let id = budget.id()?;
            columns.push(ScanColumn {
                id,
                ty: field.ty.clone(),
                names: vec![Some(field.name.clone())].into(),
                indices: vec![Some(idx)].into(),
            });
            attrs.push(Attr {
                id,
                name: field.name.clone(),
                ty: field.ty.clone(),
                // A replacement between probe and Execute can invalidate non-null facts.
                // Keep reported nullability in the guard only, never in simplifications.
                nullable: true,
                qualifier: qualifier.clone(),
            });
        }
        let first_fields = vec![guard.fields.first().map(|f| (f.name.clone(), f.ty.clone()))].into();
        Ok(BoundScan {
            scan: Scan {
                inputs: vec![ScanInput::Remote(guard.target.clone())].into(),
                guards: vec![ExecutionGuard::RemoteSchema(guard)].into(),
                columns,
                row_anchor: None,
                bounds: None,
                first_fields,
            },
            attrs,
        })
    }
}
