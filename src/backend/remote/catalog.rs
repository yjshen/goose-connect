//! Operator policy, per-operation schema discovery via `POST /api/v1/catalog/describe`,
//! and remote plan guard validation.
use super::*;
use goose_plan::{PlanField, PlanType, ScanBinding};
use std::collections::HashSet;

pub(super) struct Catalog {
    mounts: HashMap<String, String>,
    prefixes: Vec<String>,
}

// Stock joins components and reparses them as a RelationRef. Reject quotes,
// separators, and glob syntax up front.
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

pub(super) fn target_table_name(mount: &str, namespace: &[String], table: &str) -> String {
    let mut parts = Vec::with_capacity(namespace.len() + 2);
    parts.push(mount);
    for ns in namespace {
        parts.push(ns.as_str());
    }
    parts.push(table);
    parts.join(".")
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
                if goose_lakehouse::looks_like_data_location_with_registry(&joined, &Default::default()) {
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

fn fields_from_plan(plan_fields: &[PlanField]) -> Result<Arc<[ir::Field]>, Status> {
    if plan_fields.is_empty() {
        return Err(unsupported("scan-empty-schema", "empty remote schema"));
    }
    let mut names = HashSet::new();
    let mut fields = Vec::with_capacity(plan_fields.len());
    for field in plan_fields {
        let name = &field.name;
        if name.is_empty() || name.contains('\0') || !name.is_ascii() {
            return Err(unsupported("source", "invalid or non-ASCII remote column name"));
        }
        if !names.insert(name.to_ascii_lowercase()) {
            return Err(unsupported("case-collision", "ambiguous remote column names"));
        }
        // Iceberg timestamps map both LTZ and NTZ flavors to TimestampMicros in GooseDB,
        // so keep remote discovery restricted to unambiguous primitive types.
        let ty = match &field.data_type {
            PlanType::Boolean => ir::DataType::Boolean,
            PlanType::Int8 => ir::DataType::Byte,
            PlanType::Int16 => ir::DataType::Short,
            PlanType::Int32 => ir::DataType::Int,
            PlanType::Int64 => ir::DataType::Long,
            PlanType::Float32 => ir::DataType::Float,
            PlanType::Float64 => ir::DataType::Double,
            PlanType::Decimal { precision, scale }
                if (1..=38).contains(precision) && (0..=*precision as i8).contains(scale) =>
            {
                ir::DataType::Decimal(*precision, *scale)
            }
            PlanType::Utf8 => ir::DataType::String,
            PlanType::Binary => ir::DataType::Binary,
            PlanType::Date32 => ir::DataType::Date,
            _ => return Err(unsupported("type", "unsupported or ambiguous remote column type")),
        };
        fields.push(ir::Field {
            name: name.clone(),
            ty,
            nullable: field.nullable,
        });
    }
    Ok(fields.into())
}

fn describe_body(target: &RemoteTarget) -> Value {
    match target {
        RemoteTarget::Managed { mount, namespace, table } => {
            json!({ "table": target_table_name(mount, namespace, table) })
        }
        RemoteTarget::Iceberg { mount, namespace, table, snapshot_id } => {
            json!({
                "table": target_table_name(mount, namespace, table),
                "snapshot_id": snapshot_id,
            })
        }
        RemoteTarget::IcebergUri { uri, snapshot_id } => {
            json!({
                "iceberg_uri": uri,
                "snapshot_id": snapshot_id,
            })
        }
    }
}

fn valid_owner(raw: &str) -> Option<String> {
    (!raw.is_empty() && raw.bytes().all(|b| b.is_ascii_graphic())).then(|| raw.to_owned())
}

// Fable #26: every distinct canonical target costs one describe call per bind.
const MAX_TARGETS: usize = 32;
const MAX_CONCURRENT_PROBES: usize = 8;

impl CoordinatorClient {
    async fn describe_target(
        self: Arc<Self>,
        target: RemoteTarget,
        token: CancellationToken,
        deadline: Instant,
    ) -> Result<(Arc<[ir::Field]>, Option<String>), RunError> {
        let req = self.request(Method::POST, "catalog/describe", None)?.json(&describe_body(&target));
        let response = tokio::select! {
            biased;
            _ = token.cancelled() => return Err(Status::cancelled("client disconnected").into()),
            _ = tokio::time::sleep_until(deadline) => return Err(deadline_error().into()),
            result = self.send(req) => result?,
        };
        let status = response.status().as_u16();
        let header_owner = response
            .headers()
            .get(OWNER)
            .and_then(|v| v.to_str().ok())
            .and_then(valid_owner);
        if status != 200 {
            return Err(response_diagnostic(response, None, Phase::Describe)
                .await
                .unwrap_or_else(|| http_error(status).into()));
        }
        let body = tokio::select! {
            biased;
            _ = token.cancelled() => return Err(Status::cancelled("client disconnected").into()),
            _ = tokio::time::sleep_until(deadline) => return Err(deadline_error().into()),
            result = json_body(response) => result?,
        };
        let owner = header_owner.or_else(|| body["coordinator_id"].as_str().and_then(valid_owner));
        let raw_fields = body.get("fields").filter(|v| v.is_array()).ok_or_else(protocol)?;
        let plan_fields: Vec<PlanField> = serde_json::from_value(raw_fields.clone()).map_err(|_| protocol())?;
        Ok((fields_from_plan(&plan_fields)?, owner))
    }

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
        // Refuse the whole read before any describe call, never a partial subset of its tables.
        if groups.len() > MAX_TARGETS {
            let error = unsupported("source", format!("more than {MAX_TARGETS} distinct remote tables"));
            for (key, _) in groups.into_values().flatten() {
                evidence.insert(key, Err(error.clone()));
            }
            logging::discovery_finished(0, leaf_count, started.elapsed());
            return evidence;
        }

        let cancel = op.remote_cancel.child_token();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let permits = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_PROBES));
        let mut pending = Vec::new();
        for (target, keys) in groups {
            let client = self.clone();
            let target_for_task = target.clone();
            let token = cancel.child_token();
            let permits = permits.clone();
            let deadline = Instant::now() + Duration::from_millis(self.config.timeout_ms);
            let handle = tokio::spawn(async move {
                let _permit = tokio::select! {
                    biased;
                    _ = token.cancelled() => return Err(Status::cancelled("client disconnected").into()),
                    _ = tokio::time::sleep_until(deadline) => return Err(deadline_error().into()),
                    permit = permits.acquire_owned() => {
                        permit.map_err(|_| Status::internal("probe limiter closed"))?
                    }
                };
                client.describe_target(target_for_task, token, deadline).await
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

    /// Validate every remote guard against the compiled plan's remote scans and return
    /// the Execute affinity hint: the describe calls' common owner, if they agree.
    pub(super) fn guard(&self, q: &CompiledPlan) -> Result<Option<String>, Status> {
        // Fable #25: an oversized import queued for upload must never be combined
        // with remote tables, and must never degrade a distributed read to LocalScaleUp.
        if !q.pending_uploads.is_empty() && !q.remote_scans.is_empty() {
            return Err(unsupported(
                "source",
                "remote scans cannot be combined with an uploaded LocalRelation import",
            ));
        }
        if q.pending_uploads.len() > 1 {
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
            // Each occurrence, including a self-join or self-union, owns one guard and one scan.
            let mut scans = q.remote_scans.iter().filter(|scan| scan.guard_index == index);
            let (Some(scan), None) = (scans.next(), scans.next()) else { return Err(invalid()) };
            let binding = q.envelope.scans.get(scan.scan_id as usize).ok_or_else(invalid)?;
            let binding_matches = match (&schema.target, binding) {
                (
                    RemoteTarget::Managed { mount, namespace, table },
                    ScanBinding::CatalogTable { name, snapshot_id: None },
                ) => {
                    let expected = target_table_name(mount, namespace, table);
                    scan.table_name == expected && name == &expected
                }
                (
                    RemoteTarget::Iceberg { mount, namespace, table, snapshot_id },
                    ScanBinding::CatalogTable { name, snapshot_id: Some(sid) },
                ) => {
                    let expected = target_table_name(mount, namespace, table);
                    scan.table_name == expected && name == &expected && sid == snapshot_id
                }
                (
                    RemoteTarget::IcebergUri { uri, snapshot_id },
                    ScanBinding::IcebergTable { location, snapshot_id: Some(sid) },
                ) => scan.table_name == *uri && location == uri && sid == snapshot_id,
                _ => false,
            };
            if !binding_matches
                || schema.fields.is_empty()
                || schema.base_url != self.config.base_url.as_str()
                || self.config.catalog.resolve(&schema.request)? != schema.target
            {
                return Err(invalid());
            }
            let owner = schema.owner.as_deref();
            // Describe calls may land on different coordinators. Drop the hint rather than fail.
            affinity = Some(match affinity {
                Some(shared) if shared != owner => None,
                _ => owner,
            });
        }
        if q.local_scans != 0 || q.remote_scans.len() != q.guards.len() {
            return Err(Status::failed_precondition("missing remote schema guard"));
        }
        Ok(affinity.flatten().map(str::to_owned))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_column_names_are_distinct_from_case_collisions() {
        let check = |names: &[&str]| {
            let plan_fields: Vec<PlanField> = names
                .iter()
                .map(|&name| PlanField {
                    name: name.into(),
                    data_type: PlanType::Int64,
                    nullable: false,
                })
                .collect();
            fields_from_plan(&plan_fields).unwrap_err()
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
    fn only_exact_supported_plan_primitives_are_discoverable() {
        let check = |data_type: PlanType| {
            fields_from_plan(&[PlanField {
                name: "x".into(),
                data_type,
                nullable: false,
            }])
        };
        for (plan_ty, expected) in [
            (PlanType::Boolean, ir::DataType::Boolean),
            (PlanType::Int8, ir::DataType::Byte),
            (PlanType::Int16, ir::DataType::Short),
            (PlanType::Int32, ir::DataType::Int),
            (PlanType::Int64, ir::DataType::Long),
            (PlanType::Float32, ir::DataType::Float),
            (PlanType::Float64, ir::DataType::Double),
            (PlanType::Decimal { precision: 15, scale: 2 }, ir::DataType::Decimal(15, 2)),
            (PlanType::Utf8, ir::DataType::String),
            (PlanType::Binary, ir::DataType::Binary),
            (PlanType::Date32, ir::DataType::Date),
        ] {
            let actual = check(plan_ty).unwrap();
            assert_eq!(actual[0].ty, expected);
            assert!(!actual[0].nullable);
        }
        for plan_ty in [
            PlanType::TimestampMicros,
            PlanType::UInt8,
            PlanType::UInt16,
            PlanType::UInt32,
            PlanType::UInt64,
            PlanType::Decimal { precision: 9, scale: -1 },
            PlanType::Decimal { precision: 4, scale: 5 },
            PlanType::Decimal { precision: 39, scale: 2 },
            PlanType::Null,
            PlanType::Variant,
        ] {
            assert_eq!(check(plan_ty).unwrap_err().code(), tonic::Code::Unimplemented);
        }
    }
}
