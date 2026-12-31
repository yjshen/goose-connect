//! Operator policy, per-operation discovery and the GooseDB SQL schema contract.
use super::*;
use std::collections::HashSet;

pub(super) struct Catalog {
    mounts: HashMap<String, String>,
    prefixes: Vec<String>,
}

// Stock joins components and reparses them as a RelationRef. SQL quoting
// alone cannot preserve quotes, separators or glob syntax on that path.
fn component(s: &str) -> bool {
    !s.is_empty()
        && !s.contains(['"', '\'', '`', '*', '?', '[', ']', '.', '/', '\\', ':'])
        && !s.chars().any(|c| c.is_whitespace() || c.is_control())
}

// Check the original spelling before any URL library can normalize dot segments.
// Accept only literal directory prefixes, without credentials or encoded paths.
fn valid_uri(uri: &str) -> bool {
    let Some((scheme, rest)) = uri.split_once("://") else { return false };
    let (host, path) = rest.split_once('/').unwrap_or((rest, ""));
    goose_io::is_remote_uri(uri)
        && !scheme.eq_ignore_ascii_case("file")
        && scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme.bytes().all(|c| c.is_ascii_alphanumeric() || b"+.-".contains(&c))
        && !host.is_empty()
        && !host.contains('@')
        && !uri.chars().any(|c| c.is_control() || c.is_whitespace())
        && !uri.contains(['%', '\\', '?', '#', '*', '[', ']'])
        && !path.split('/').any(|part| matches!(part, "." | ".."))
}

impl Catalog {
    pub(super) fn parse(map: Option<&str>, allowlist: Option<&str>) -> Result<Self, &'static str> {
        let mut mounts = HashMap::new();
        let invalid = "invalid GOOSE_CONNECT_CATALOG_MAP";
        let map = map.unwrap_or_default();
        if !map.is_empty() {
            for pair in map.split(',') {
                let (catalog, mount) = pair.split_once('=').ok_or(invalid)?;
                if !component(catalog)
                    || !component(mount)
                    || mount.contains('=')
                    || mounts.insert(catalog.to_ascii_lowercase(), mount.to_owned()).is_some()
                {
                    return Err(invalid);
                }
            }
        }
        let mut prefixes = Vec::new();
        if let Some(list) = allowlist.filter(|s| !s.is_empty()) {
            for prefix in list.split(',').map(str::trim) {
                if !valid_uri(prefix) {
                    return Err("invalid GOOSE_CONNECT_ICEBERG_URI_ALLOWLIST");
                }
                prefixes.push(prefix.trim_end_matches('/').to_owned());
            }
        }
        Ok(Self { mounts, prefixes })
    }

    fn resolve(&self, request: &RemoteRequest) -> Result<RemoteTarget, Status> {
        match request {
            RemoteRequest::Named { parts, snapshot_id } => {
                let [catalog, namespace @ .., table] = parts.as_slice() else {
                    return Err(unsupported("source", "remote table requires a mapped catalog and table"));
                };
                if !parts.iter().all(|part| component(part)) {
                    return Err(Status::invalid_argument("invalid remote table identifier"));
                }
                let mount = self
                    .mounts
                    .get(&catalog.to_ascii_lowercase())
                    .ok_or_else(|| unsupported("source", "unmapped Spark catalog"))?
                    .clone();
                // Match stock's fallback for a missing table, including file extensions.
                let joined = format!("{mount}.{}", parts[1..].join("."));
                if goose_io::looks_like_data_location_with_registry(&joined, &Default::default()) {
                    return Err(unsupported("source", "remote table name resembles a data location"));
                }
                let namespace = namespace.to_vec();
                let table = table.clone();
                Ok(match snapshot_id {
                    None => RemoteTarget::Managed { mount, namespace, table },
                    Some(id) => RemoteTarget::Iceberg { mount, namespace, table, snapshot_id: *id },
                })
            }
            RemoteRequest::Uri { uri, snapshot_id } => {
                if !valid_uri(uri)
                    || !self.prefixes.iter().any(|prefix| {
                        uri.strip_prefix(prefix).is_some_and(|tail| tail.is_empty() || tail.starts_with('/'))
                    })
                {
                    return Err(Status::permission_denied("Iceberg URI outside the operator allowlist"));
                }
                Ok(RemoteTarget::IcebergUri { uri: uri.clone(), snapshot_id: *snapshot_id })
            }
        }
    }
}

fn fields(schema: &Schema, record: &Value) -> Result<Arc<[ir::Field]>, Status> {
    let mismatch = || Status::data_loss("Coordinator Arrow and terminal schemas disagree");
    let expected = record["schema"].as_array().ok_or_else(mismatch)?;
    if schema.fields().len() != expected.len() {
        return Err(mismatch());
    }
    if expected.is_empty() {
        return Err(unsupported("scan-empty-schema", "empty remote schema"));
    }
    let mut names = HashSet::new();
    let mut fields = Vec::new();
    for (field, dto) in schema.fields().iter().zip(expected) {
        let name = field.name();
        if name.is_empty() || name.contains('\0') || !name.is_ascii() {
            return Err(unsupported("source", "invalid or non-ASCII remote column name"));
        }
        if !names.insert(name.to_ascii_lowercase()) {
            return Err(unsupported("case-collision", "ambiguous remote column names"));
        }
        if field.metadata().keys().any(|k| k.starts_with("ARROW:extension:")) {
            return Err(unsupported("type", "remote Arrow extension column"));
        }
        // c2f8d660 maps both Iceberg timestamp flavors to TIMESTAMP / UTC micros.
        // Compare the SQL spelling used in FieldDto, including decimal scale.
        let sql_type = match field.data_type() {
            ArrowType::Boolean => "BOOLEAN",
            ArrowType::Int8 => "TINYINT",
            ArrowType::Int16 => "SMALLINT",
            ArrowType::Int32 => "INTEGER",
            ArrowType::Int64 => "BIGINT",
            ArrowType::Float32 => "REAL",
            ArrowType::Float64 => "DOUBLE",
            ArrowType::Decimal128(p, s) if (1..=38).contains(p) && (0..=*p as i8).contains(s) => {
                &format!("DECIMAL({p},{s})")
            }
            ArrowType::Utf8 => "VARCHAR",
            ArrowType::Binary => "BINARY",
            ArrowType::Date32 => "DATE",
            _ => return Err(unsupported("type", "unsupported or ambiguous remote Arrow type")),
        };
        if dto["name"] != name.as_str()
            || dto["nullable"] != field.is_nullable()
            || dto["data_type"] != sql_type
        {
            return Err(mismatch());
        }
        fields.push(ir::Field {
            name: name.clone(),
            ty: types::from_arrow(field.data_type())?,
            nullable: field.is_nullable(),
        });
    }
    Ok(fields.into())
}

// Fable #26: every distinct canonical target costs one probe job per bind.
const MAX_TARGETS: usize = 32;
const MAX_CONCURRENT_PROBES: usize = 8;

impl CoordinatorClient {
    pub(crate) async fn discover(self: &Arc<Self>, op: &Operation, requests: Requests) -> EvidenceMap {
        let started = Instant::now();
        let mut leaf_count = 0;
        let mut evidence = EvidenceMap::with_capacity(requests.len());
        let mut groups = HashMap::<RemoteTarget, Vec<_>>::new();
        for (key, request) in requests {
            leaf_count += request.leaf_count;
            let result = match request.discovery {
                Err(status) => Err(status),
                Ok(Discovery::None) => Ok(Evidence::None),
                Ok(Discovery::LocalParquetFooters(_)) => {
                    Err(unsupported("source", "remote Parquet cannot read gateway paths"))
                }
                Ok(Discovery::Schema(request)) => match self.config.catalog.resolve(&request) {
                    Err(status) => Err(status),
                    Ok(target) => {
                        groups.entry(target).or_default().push((key, request));
                        continue;
                    }
                },
            };
            evidence.insert(key, result);
        }
        // Refuse the whole read before any probe, never a partial subset of its tables.
        if groups.len() > MAX_TARGETS {
            let error = unsupported("source", format!("more than {MAX_TARGETS} distinct remote tables"));
            for (key, _) in groups.into_values().flatten() {
                evidence.insert(key, Err(error.clone()));
            }
            logging::discovery_finished(0, leaf_count, started.elapsed());
            return evidence;
        }

        // Detached tasks own the DELETE even if the discovery future itself is dropped.
        let cancel = op.remote_cancel.child_token();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let permits = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_PROBES));
        let mut pending = Vec::new();
        for (target, keys) in groups {
            let client = self.clone();
            let job = Job::Probe(target.clone());
            let token = cancel.child_token();
            let permits = permits.clone();
            // Queued probes spend the same operation deadline. A cancelled
            // queued probe returns from `run` before submitting anything.
            let deadline = Instant::now() + Duration::from_millis(self.config.timeout_ms);
            let handle = tokio::spawn(async move {
                let _permit =
                    permits.acquire_owned().await.map_err(|_| Status::internal("probe limiter closed"))?;
                let (schema, record) = client.run(job, None, token, deadline).await?;
                let owner = record["coordinator_id"].as_str().map(str::to_owned);
                Ok::<_, RunError>((fields(&schema, &record)?, owner))
            });
            pending.push((target, keys, handle));
        }
        let unique_targets = pending.len();
        for (target, keys, handle) in pending {
            let result = handle.await.map_err(|e| RunError::from(err(e))).and_then(|r| r);
            for (key, request) in keys {
                let entry = match &result {
                    Ok((fields, owner)) => Ok(Evidence::RemoteSchema(RemoteSchemaGuard {
                        request,
                        target: target.clone(),
                        fields: fields.clone(),
                        base_url: self.config.base_url.to_string(),
                        owner: owner.clone(),
                    })),
                    Err(error) => Err(error.probe_status(&request)),
                };
                evidence.insert(key, entry);
            }
        }
        logging::discovery_finished(unique_targets, leaf_count, started.elapsed());
        evidence
    }

    /// Validate every remote guard against the emitted table sites and return
    /// the Execute affinity hint: the probes' common owner, if they agree.
    pub(super) fn guard(&self, q: &Executable) -> Result<Option<String>, Status> {
        // Fable #25: an import left after emission is an upload. Never stage
        // one beside remote tables, and never degrade the read to LocalScaleUp.
        if !q.imports.is_empty() && !q.remote_sites.is_empty() {
            return Err(unsupported(
                "source",
                "remote scans cannot be combined with an uploaded LocalRelation import",
            ));
        }
        if q.imports.len() > 1 {
            return Err(unsupported("source", "multiple Coordinator imports"));
        }
        let invalid = || Status::failed_precondition("invalid remote schema guard");
        // None: no guard yet. Some(owner): the owner shared by all guards so far.
        let mut affinity: Option<Option<&str>> = None;
        for (index, guard) in q.guards.iter().enumerate() {
            let schema = match guard {
                ExecutionGuard::LocalFileFingerprint(_) => {
                    return Err(unsupported("source", "remote execution cannot enforce local file guards"));
                }
                ExecutionGuard::RemoteSchema(schema) => schema,
            };
            // Each occurrence, including a self-join or self-union, owns one guard and
            // one site. Its projection was checked in scan_emit.
            let mut sites = q.remote_sites.iter().filter(|site| site.guard_index == index);
            let (Some(site), None) = (sites.next(), sites.next()) else { return Err(invalid()) };
            if q.sql.get(site.table_span.clone()).is_none_or(str::is_empty)
                || schema.fields.is_empty()
                || schema.base_url != self.config.base_url.as_str()
                || self.config.catalog.resolve(&schema.request)? != schema.target
            {
                return Err(invalid());
            }
            let owner = schema.owner.as_deref();
            // Probes may land on different coordinators. Drop the hint rather than fail.
            affinity = Some(match affinity {
                Some(shared) if shared != owner => None,
                _ => owner,
            });
        }
        if q.local_scans != 0 || q.remote_sites.len() != q.guards.len() {
            return Err(Status::failed_precondition("missing remote schema guard"));
        }
        Ok(affinity.flatten().map(str::to_owned))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_schema::TimeUnit;

    #[test]
    fn invalid_column_names_are_distinct_from_case_collisions() {
        let check = |names: &[&str]| {
            let columns = names.iter().map(|&name| Field::new(name, ArrowType::Int64, false));
            let dto = names.iter().map(|name| json!({"name":name,"data_type":"BIGINT","nullable":false}));
            fields(&Schema::new(columns.collect::<Vec<_>>()), &json!({"schema":dto.collect::<Vec<_>>() }))
                .unwrap_err()
        };
        for name in ["", "a\0b", "\u{e9}"] {
            crate::errors::tests::assert_same_error(
                check(&[name]),
                unsupported("source", "invalid or non-ASCII remote column name"),
            );
        }
        assert!(check(&["x", "X"]).message().contains("[U-case-collision]"));
    }

    #[test]
    fn only_exact_sql_primitives_without_extension_metadata_are_discoverable() {
        let check = |field: Field, ty: &str| {
            let record = json!({"schema":[{"name":"x","data_type":ty,"nullable":false}]});
            fields(&Schema::new(vec![field]), &record)
        };
        let column = |ty| Field::new("x", ty, false);
        for (ty, sql) in [
            (ArrowType::Boolean, "BOOLEAN"),
            (ArrowType::Int8, "TINYINT"),
            (ArrowType::Int16, "SMALLINT"),
            (ArrowType::Int32, "INTEGER"),
            (ArrowType::Int64, "BIGINT"),
            (ArrowType::Float32, "REAL"),
            (ArrowType::Float64, "DOUBLE"),
            (ArrowType::Decimal128(15, 2), "DECIMAL(15,2)"),
            (ArrowType::Utf8, "VARCHAR"),
            (ArrowType::Binary, "BINARY"),
            (ArrowType::Date32, "DATE"),
        ] {
            let actual = check(column(ty.clone()), sql).unwrap();
            assert_eq!(actual[0].ty, types::from_arrow(&ty).unwrap());
            assert!(!actual[0].nullable);
        }
        for ty in [
            ArrowType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            ArrowType::Timestamp(TimeUnit::Microsecond, None),
            ArrowType::UInt64,
            ArrowType::Decimal128(9, -1),
            ArrowType::Decimal128(4, 5),
            ArrowType::Decimal256(9, 3),
            ArrowType::Null,
            ArrowType::Date64,
            ArrowType::LargeBinary,
            ArrowType::LargeUtf8,
            ArrowType::Utf8View,
        ] {
            assert_eq!(check(column(ty), "TIMESTAMP").unwrap_err().code(), tonic::Code::Unimplemented);
        }
        for (key, value) in [("name", "goose.variant_json"), ("name", "unknown"), ("metadata", "{}")] {
            let f = column(ArrowType::Utf8)
                .with_metadata(HashMap::from([(format!("ARROW:extension:{key}"), value.into())]));
            assert_eq!(check(f, "VARCHAR").unwrap_err().code(), tonic::Code::Unimplemented);
        }
    }
}
