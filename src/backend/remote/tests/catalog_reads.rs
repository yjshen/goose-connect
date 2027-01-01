use super::*;
use crate::ir::Expr as E;
use crate::logical::Budget;
use crate::lower_plan::RemoteScanRef;
use goose_plan::{PlanNode, ScanBinding};

const TABLE: &str = "SELECT x FROM main.orders";

fn mapped_config() -> CoordinatorConfig {
    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some("main=main"), None).unwrap();
    c
}

fn plan_field(name: &str, data_type: Value, nullable: bool) -> Value {
    json!({"name": name, "data_type": data_type, "nullable": nullable})
}

fn describe_response(fields: Value, owner: Option<&str>) -> Response {
    let mut builder = http::Response::builder()
        .status(200)
        .header(header::CONTENT_TYPE, "application/json");
    if let Some(owner) = owner {
        builder = builder.header(OWNER, owner);
    }
    builder.body(Body::from(json!({"fields": fields}).to_string())).unwrap().into()
}

fn empty(schema: Vec<Field>) -> Vec<u8> {
    ipc(&Arc::new(Schema::new(schema)), &[]).unwrap()
}

fn probe() -> Vec<Response> {
    vec![describe_response(json!([plan_field("x", json!({"type": "int64"}), false)]), Some("node-1"))]
}

fn iceberg(path: &str, id: &str) -> pb::Relation {
    let source = pb::read::DataSource {
        paths: vec![path.into()],
        format: Some("IceBerg".into()),
        options: HashMap::from([("Snapshot-ID".to_owned(), id.to_owned())]),
        ..Default::default()
    };
    reader(pb::read::ReadType::DataSource(source))
}

fn reader(read_type: pb::read::ReadType) -> pb::Relation {
    pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            read_type: Some(read_type),
            ..Default::default()
        })),
        ..Default::default()
    }
}

async fn bind(server: &Server, rel: pb::Relation) -> Result<CompiledPlan, Status> {
    let op = Operation::new(default_conf())?;
    let plan = from_proto::plan_with_default(&rel, "parquet")?;
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    server.backend.compile(analyze::analyze(plan, &op.conf, &map)?, &op.cancelled)
}

#[tokio::test]
async fn named_analysis_and_sql_execution_each_use_one_fresh_describe() {
    // Execute must observe the renamed column even in the same session.
    let mut replies = vec![describe_response(
        json!([plan_field("old_x", json!({"type": "int64"}), true)]),
        Some("node-1"),
    )];
    replies.extend(probe());
    replies.extend([pending(), response(200, ARROW, data()), success(3)]);
    let (server, log) = mock(mapped_config(), replies);
    let rel = reader(pb::read::ReadType::NamedTable(pb::read::NamedTable {
        unparsed_identifier: "main.orders".into(),
        ..Default::default()
    }));
    let plan = pb::Plan { op_type: Some(pb::plan::OpType::Root(rel)) };
    let analysis = read::analyze_plan(
        &server,
        Request::new(pb::AnalyzePlanRequest {
            session_id: "remote".into(),
            analyze: Some(areq::Analyze::Schema(areq::Schema { plan: Some(plan) })),
            ..Default::default()
        }),
    )
    .await
    .unwrap()
    .into_inner();
    let Some(aresp::Result::Schema(schema)) = analysis.result else { panic!("missing analysis schema") };
    let Some(dt::Kind::Struct(row)) = schema.schema.unwrap().kind else { panic!("expected struct") };
    assert_eq!(row.fields[0].name, "old_x");
    assert!(row.fields[0].nullable);
    let (rows, end) = observe(&server, "SELECT orders.x FROM main.orders").await;
    end.unwrap();
    assert_eq!(rows, [3]);
    let requests = log.lock().unwrap();
    assert_eq!(requests.len(), 5);
    for index in [0, 1] {
        assert!(requests[index].url().path().ends_with("/catalog/describe"));
        assert_eq!(request_body(&requests[index]), json!({"table": "main.orders"}));
    }
    assert!(requests[2].url().path().ends_with("/plan"));
    assert_eq!(requests[2].headers()[OWNER], "node-1");
    let execution = request_body(&requests[2]);
    assert_eq!(
        execution["plan"]["scans"][0],
        json!({"kind": "catalog_table", "name": "main.orders"})
    );
}

#[tokio::test]
async fn catalog_projection_uses_physical_names_and_rejects_changed_output() {
    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some("lake=mounted"), None).unwrap();
    let fields = json!([
        plan_field("ignore", json!({"type": "int32"}), false),
        plan_field("a\"b", json!({"type": "int64"}), true)
    ]);
    let (server, log) = mock(
        c,
        vec![
            describe_response(fields, Some("node-1")),
            pending(),
            response(200, ARROW, empty(vec![Field::new("changed", ArrowType::Int32, true)])),
            control(200, record("CANCELLED")),
        ],
    );
    let (rows, error) = observe(&server, r#"SELECT `a"b` FROM LAKE.db.sub.`t-x`"#).await;
    assert_eq!(error.unwrap_err().code(), Code::DataLoss);
    assert!(rows.is_empty());
    wait_for(&log, 4).await;
    let requests = log.lock().unwrap();
    assert_eq!(request_body(&requests[0]), json!({"table": "mounted.db.sub.t-x"}));
    let plan_body = request_body(&requests[1]);
    assert_eq!(
        plan_body["plan"]["scans"][0],
        json!({"kind": "catalog_table", "name": "mounted.db.sub.t-x"})
    );
    assert_eq!(requests[3].method(), Method::DELETE);
}

#[tokio::test]
async fn iceberg_paths_are_pinned_and_bound_to_the_same_target() {
    for (path, expected_describe, expected_binding, expected_name) in [
        (
            "lake.ns.tbl",
            json!({"table": "main.ns.tbl", "snapshot_id": 17}),
            ScanBinding::CatalogTable { name: "main.ns.tbl".into(), snapshot_id: Some(17) },
            "main.ns.tbl",
        ),
        (
            "s3://bucket/db/o'rders",
            json!({"iceberg_uri": "s3://bucket/db/o'rders", "snapshot_id": 17}),
            ScanBinding::IcebergTable { location: "s3://bucket/db/o'rders".into(), snapshot_id: Some(17) },
            "s3://bucket/db/o'rders",
        ),
    ] {
        let mut c = config();
        c.catalog = catalog::Catalog::parse(Some("lake=main"), Some("gs://a/,s3://bucket/db/")).unwrap();
        let (server, log) = mock(c, probe());
        let q = bind(&server, iceberg(path, "0017")).await.unwrap();
        assert_eq!(request_body(&log.lock().unwrap()[0]), expected_describe);
        assert_eq!(q.envelope.scans[0], expected_binding);
        assert_eq!(q.guards.len(), 1);
        let [scan] = &q.remote_scans[..] else { panic!() };
        assert_eq!(scan.guard_index, 0);
        assert_eq!(scan.scan_id, 0);
        assert_eq!(scan.table_name, expected_name);
        let embedded = test_server();
        let op = Operation::new(default_conf()).unwrap();
        // Forge the transport to reach the embedded guard check itself.
        let mut q = q;
        q.transport = Transport::Embedded;
        let error =
            embedded.backend.start(&op, embedded.session("embedded").unwrap(), q).await.err().unwrap();
        assert!(error.message().contains("remote schema guard"));
        let error = bind(&embedded, iceberg(path, "17")).await.err().unwrap();
        assert!(error.message().contains("Iceberg requires a remote Coordinator"));
    }
}

#[tokio::test]
async fn iceberg_execution_never_retries_without_the_requested_snapshot() {
    for succeed in [true, false] {
        let mut replies = probe();
        if succeed {
            replies.extend([pending(), response(200, ARROW, data()), success(3)]);
        } else {
            let mut failure = record("FAILED");
            failure["error_code"] = json!("invalid_sql");
            replies.push(control(200, failure));
        }
        let (server, log) = mock(mapped_config(), replies);
        let mut responses = read::stream(
            server.backend.clone(),
            server.session("iceberg").unwrap(),
            "iceberg".into(),
            "op".into(),
            pb::plan::OpType::Root(iceberg("main.orders", "9223372036854775807")),
        );
        let first = responses.next().await.unwrap();
        if succeed {
            let Some(ResponseType::ArrowBatch(batch)) = first.unwrap().response_type else {
                panic!("missing Iceberg batch");
            };
            assert_eq!(batch.row_count, 3);
            assert!(matches!(
                responses.next().await.unwrap().unwrap().response_type,
                Some(ResponseType::ResultComplete(_))
            ));
        } else {
            assert_eq!(first.unwrap_err().code(), Code::Internal);
        }
        assert!(responses.next().await.is_none());
        let requests = log.lock().unwrap();
        let posts: Vec<_> = requests.iter().filter(|r| r.method() == Method::POST).map(request_body).collect();
        assert_eq!(posts.len(), 2);
        assert_eq!(posts[0], json!({"table": "main.orders", "snapshot_id": 9223372036854775807_i64}));
        assert_eq!(
            posts[1]["plan"]["scans"][0],
            json!({"kind": "catalog_table", "name": "main.orders", "snapshot_id": "9223372036854775807"})
        );
    }
}

#[tokio::test]
async fn unset_catalog_map_never_submits_main_orders() {
    let (server, log) = mock(config(), vec![]);
    let status = observe(&server, TABLE).await.1.unwrap_err();
    crate::errors::tests::assert_same_error(status, unsupported("source", "unmapped Spark catalog"));
    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn ambiguous_or_file_like_relations_never_reach_the_coordinator() {
    let (server, log) = mock(mapped_config(), vec![]);
    for sql in [r#"SELECT * FROM main.`"orders"`"#, r#"SELECT * FROM main.`bad"ns`.orders"#] {
        let status = observe(&server, sql).await.1.unwrap_err();
        assert_eq!(status.code(), Code::InvalidArgument, "{sql}: {status}");
    }
    for name in ["main.parquet", "main.csv", "main.ns.PARQUET"] {
        let sql = format!("SELECT * FROM {name}");
        let status = observe(&server, &sql).await.1.unwrap_err();
        assert!(status.message().contains("[U-source]") && status.message().contains("data location"));
        assert!(bind(&server, iceberg(name, "1")).await.is_err());
    }
    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn case_sensitive_remote_reads_fail_before_discovery() {
    let (server, log) = mock(mapped_config(), vec![]);
    let mut conf = default_conf();
    conf.insert("spark.sql.caseSensitive".into(), "true".into());
    let op = Operation::new(conf).unwrap();
    for rel in [sql_relation(TABLE), iceberg("main.orders", "1")] {
        let plan = from_proto::plan_with_default(&rel, "parquet").unwrap();
        let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
        let status = analyze::analyze(plan, &op.conf, &map).err().unwrap();
        crate::errors::tests::assert_same_error(
            status,
            unsupported("configuration", "spark.sql.caseSensitive"),
        );
    }
    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn rejected_sources_do_not_submit_or_fall_back_to_files() {
    for value in ["bad", "a=", "a=b,A=c", "a=b.c", ",", "=m"] {
        assert!(catalog::Catalog::parse(Some(value), None).is_err());
    }
    for ch in ['"', '\'', '`', '*', '?', '[', ']', '.', '/', '\\', ':', '\0', ' ', '\t', '\u{7f}'] {
        assert!(catalog::Catalog::parse(Some(&format!("lake=a{ch}b")), None).is_err(), "{ch:?}");
    }
    for value in
        ["file:///tmp", "unknown://bucket/db", "s3://bucket/db/../", "s3://user@bucket/", "s3://bucket/,"]
    {
        assert!(catalog::Catalog::parse(None, Some(value)).is_err());
    }
    let (server, log) = mock(mapped_config(), vec![]);
    for name in ["orders", "main.", "other.orders", "main.`bad", "main.`a.b`"] {
        let table = reader(pb::read::ReadType::NamedTable(pb::read::NamedTable {
            unparsed_identifier: name.into(),
            ..Default::default()
        }));
        assert!(bind(&server, table).await.is_err(), "{name}");
    }
    for id in ["", "-1", "1.2", "9223372036854775808", "1) LIMIT 0 --"] {
        assert!(bind(&server, iceberg("main.orders", id)).await.is_err());
    }
    for change in ["missing", "schema", "multi", "snapshot-id", "branch", "tag", "as-of-timestamp", "other"] {
        let mut input = iceberg("main.orders", "0");
        let Some(pb::relation::RelType::Read(read)) = &mut input.rel_type else { unreachable!() };
        let Some(pb::read::ReadType::DataSource(source)) = &mut read.read_type else { unreachable!() };
        match change {
            "missing" => source.options.clear(),
            "schema" => source.schema = Some("a long".into()),
            "multi" => source.paths.push("main.orders".into()),
            key => {
                source.options.insert(key.into(), "1".into());
            }
        }
        assert!(bind(&server, input).await.is_err(), "{change}");
    }
    for path in ["orders", "/tmp/o", "main./file", "file:///tmp/o", "s3://bucket/db/o", "other.o"] {
        assert!(bind(&server, iceberg(path, "0")).await.is_err());
    }
    assert!(log.lock().unwrap().is_empty());

    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some(""), Some("s3://bucket/db")).unwrap();
    let (server, log) = mock(c, vec![]);
    for path in [
        "main.orders",
        "s3://bucket/db2/t",
        "s3://bucket/db/../t",
        "s3://bucket/db/%2e%2e/t",
        "s3://bucket/db/t?secret",
        "s3://bucket/db/t#version",
    ] {
        assert!(bind(&server, iceberg(path, "0")).await.is_err(), "{path}");
    }
    assert!(log.lock().unwrap().is_empty());
}

fn concurrent_probes(c: CoordinatorConfig) -> (Server, RequestsLog) {
    let (mut server, log) = mock(c, vec![]);
    let GooseBackend::Remote(client) = &mut server.backend else { unreachable!() };
    let requests = log.clone();
    Arc::get_mut(client).unwrap().transport = Some(Box::new(move |req| {
        let reply = if req.url().path().ends_with("/catalog/describe") {
            probe().remove(0)
        } else if req.url().path().ends_with("/plan") {
            pending()
        } else if req.url().path().ends_with("/results") {
            response(200, ARROW, empty(vec![Field::new("x", ArrowType::Int64, false)]))
        } else {
            success(0)
        };
        requests.lock().unwrap().push(req);
        Box::pin(std::future::ready(reply))
    }));
    (server, log)
}

#[tokio::test]
async fn deduplication_uses_resolved_target_and_snapshot_but_never_reuses_column_ids() {
    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some("first=lake,second=lake"), None).unwrap();
    let (server, log) = concurrent_probes(c);
    let op = Operation::new(default_conf()).unwrap();
    let mut requests = Requests::new();
    for (name, id) in [("first.t", "01"), ("second.t", "1"), ("second.t", "2")] {
        let plan = from_proto::plan_with_default(&iceberg(name, id), "parquet").unwrap();
        requests.extend(sources::collect(&plan, &op.conf.settings));
    }
    let map = server.backend.discover(&op, requests).await;
    assert_eq!(map.len(), 3);
    let mut budget = Budget::default();
    for key in map.keys() {
        let first = key.bind(&op.conf.settings, &map, &mut budget).unwrap();
        let second = key.bind(&op.conf.settings, &map, &mut budget).unwrap();
        assert_ne!(first.attrs[0].id, second.attrs[0].id);
    }
    assert_eq!(
        log.lock().unwrap().iter().filter(|r| r.url().path().ends_with("/catalog/describe")).count(),
        2
    );
}

#[tokio::test]
async fn cancelling_a_describe_or_dropping_its_rpc_aborts_cleanly() {
    for disconnect in [false, true] {
        let (server, log) = mock(mapped_config(), vec![stalled("application/json")]);
        let op = Operation::new(default_conf()).unwrap();
        let plan = from_sql::parse_query(TABLE).unwrap();
        let requests = sources::collect(&plan, &op.conf.settings);
        let mut discovery = Box::pin(server.backend.discover(&op, requests));
        tokio::select! {
            _ = wait_for(&log, 1) => {}
            _ = &mut discovery => panic!("stalled describe finished"),
        }
        if disconnect {
            drop(discovery);
        } else {
            op.remote_cancel.cancel();
            let map = discovery.await;
            assert_eq!(map.values().next().unwrap().as_ref().unwrap_err().code(), Code::Cancelled);
        }
        check_requests(&log, &[DESCRIBE]);
    }
}

#[tokio::test]
async fn describe_rejects_malformed_field_payloads() {
    for wrong in [
        json!({}),
        json!({"fields": null}),
        json!({"fields": "not-an-array"}),
        json!({"fields": [{"name": "x"}]}),
        json!({"fields": [{"name": "x", "data_type": {"type": "unknown"}, "nullable": false}]}),
    ] {
        let (server, log) = mock(mapped_config(), vec![control(200, wrong)]);
        assert_eq!(observe(&server, TABLE).await.1.unwrap_err().code(), Code::DataLoss);
        check_requests(&log, &[DESCRIBE]);
    }
}

#[tokio::test]
async fn structured_failures_preserve_their_source_on_discovery_and_execution() {
    for (http, error, expected) in [
        (404, "table_not_found", Code::Internal),
        (403, "access_denied", Code::PermissionDenied),
        (401, "auth_required", Code::Unavailable),
        (400, "invalid_sql", Code::InvalidArgument),
        (400, "invalid_request", Code::InvalidArgument),
        (504, "timeout", Code::DeadlineExceeded),
        (503, "transport", Code::Unavailable),
        (404, "not_found", Code::Internal),
    ] {
        for execute in [false, true] {
            let envelope = json!({"code":error, "message":"private table_not_found access_denied"});
            let mut failed = record("FAILED");
            failed["error_code"] = json!(error);
            let mut modern = failed.clone();
            modern["error_envelope"] = envelope.clone();
            let job_code = if execute && error == "invalid_sql" { Code::Internal } else { expected };
            let sync_code = if execute && http == 403 { Code::Unavailable } else { job_code };
            let cases: Vec<(Vec<Response>, Code)> = if execute {
                vec![
                    (vec![control(http, json!({"error":envelope}))], sync_code),
                    (vec![control(200, modern)], job_code),
                    (vec![pending(), control(500, Value::Null), control(200, failed)], job_code),
                ]
            } else {
                vec![(vec![control(http, json!({"error":envelope}))], sync_code)]
            };
            for (failure, code) in cases {
                let mut replies = if execute { probe() } else { vec![] };
                replies.extend(failure);
                let mut c = config();
                c.catalog = catalog::Catalog::parse(Some("main=hidden"), None).unwrap();
                let (server, _) = mock(c, replies);
                let status = observe(&server, TABLE).await.1.unwrap_err();
                assert_eq!(status.code(), code, "execute={execute} {error}: {status}");
                assert!(!status.message().contains("private"));
                if code == Code::PermissionDenied {
                    assert_eq!(status.message(), "Coordinator table access denied");
                } else if matches!(http, 401 | 403) {
                    assert_eq!(status.message(), "Coordinator authentication or gateway access failure");
                }
                if error == "table_not_found" {
                    crate::errors::tests::assert_same_error(
                        status,
                        crate::errors::analysis(
                            "TABLE_OR_VIEW_NOT_FOUND",
                            [
                                "`main`.`orders`".into(),
                                "[`system`.`builtin`, `system`.`session`, `spark_catalog`.`default`]".into(),
                            ],
                        ),
                    );
                } else {
                    assert!(!status.message().contains("TABLE_OR_VIEW_NOT_FOUND"));
                }
            }
        }
    }
    for http in [401, 403, 408, 503, 504] {
        let (server, _) =
            mock(mapped_config(), vec![control(http, json!({"error":{"code":"table_not_found"}}))]);
        assert_eq!(observe(&server, TABLE).await.1.unwrap_err().code(), http_error(http).code());
    }
}

#[tokio::test]
async fn results_http_403_confirms_terminal_access_denied_or_falls_back_to_unavailable() {
    let mut denied = record("FAILED");
    denied["error_code"] = json!("access_denied");
    denied["error"] = json!("private denied detail");
    let mut succeeded = record("SUCCEEDED");
    succeeded["total_rows"] = json!(0);
    for (terminal, expected_code, expected_msg) in [
        (control(200, denied.clone()), Code::PermissionDenied, "Coordinator table access denied"),
        (control(403, Value::Null), Code::Unavailable, "Coordinator authentication or gateway access failure"),
        (control(200, succeeded.clone()), Code::Unavailable, "Coordinator authentication or gateway access failure"),
    ] {
        let mut replies = probe();
        replies.extend([pending(), control(403, Value::Null), terminal]);
        let (server, _) = mock(mapped_config(), replies);
        let status = observe(&server, TABLE).await.1.unwrap_err();
        assert_eq!(status.code(), expected_code, "{status}");
        assert_eq!(status.message(), expected_msg, "{status}");
        assert!(!status.message().contains("private"));
    }
}

#[tokio::test]
async fn non_json_gateway_404_never_identifies_a_missing_table() {
    let missing = || response(404, "text/html", "table_not_found");
    let (server, _) = mock(mapped_config(), vec![missing()]);
    let status = observe(&server, TABLE).await.1.unwrap_err();
    crate::errors::tests::assert_same_error(
        status,
        SparkError::internal_error("Coordinator request failed (HTTP 404)").into_status(),
    );
    let stream = || response(200, ARROW, empty(vec![Field::new("x", ArrowType::Int64, false)]));
    for failure in [
        vec![missing()],
        vec![pending(), missing(), success(0)],
        vec![pending(), stream(), missing(), control(200, record("CANCELLED"))],
    ] {
        let mut replies = probe();
        replies.extend(failure);
        let (server, _) = mock(mapped_config(), replies);
        let status = observe(&server, TABLE).await.1.unwrap_err();
        crate::errors::tests::assert_same_error(
            status,
            SparkError::internal_error("Coordinator request failed (HTTP 404)").into_status(),
        );
    }
}

#[tokio::test]
async fn discovery_owner_is_only_an_affinity_hint_for_execution() {
    let mut start = record("RUNNING");
    start["coordinator_id"] = Value::Null;
    let mut end = record("SUCCEEDED");
    end["coordinator_id"] = Value::Null;
    end["total_rows"] = json!(3);
    let replies = vec![
        describe_response(json!([plan_field("x", json!({"type": "int64"}), false)]), None),
        control(202, start),
        response(200, ARROW, data()),
        control(200, end),
    ];
    let (server, log) = mock(mapped_config(), replies);
    observe(&server, TABLE).await.1.unwrap();
    assert!(
        log.lock()
            .unwrap()
            .iter()
            .all(|r| !r.headers().contains_key(OWNER) && r.url().host_str() == Some("example.invalid"))
    );

    for owner in [json!("node-2"), Value::Null] {
        let mut replies = probe();
        let mut start = record("RUNNING");
        let mut end = record("SUCCEEDED");
        start["coordinator_id"] = owner.clone();
        end["coordinator_id"] = owner.clone();
        end["total_rows"] = json!(3);
        replies.extend([control(202, start), response(200, ARROW, data()), control(200, end)]);
        let (server, log) = mock(mapped_config(), replies);
        observe(&server, TABLE).await.1.unwrap();
        let requests = log.lock().unwrap();
        assert_eq!(requests[1].headers()[OWNER], "node-1");
        for req in &requests[2..] {
            assert_eq!(req.headers().get(OWNER).map(|v| v.to_str().unwrap()), owner.as_str());
        }
    }
}

#[tokio::test]
async fn count_only_scan_requires_exactly_one_guard() {
    let (server, log) = mock(mapped_config(), probe());
    let mut q = bind(&server, sql_relation("SELECT count(*) FROM main.orders")).await.unwrap();
    let GooseBackend::Remote(client) = &server.backend else { unreachable!() };
    assert_eq!(client.guard(&q).unwrap().as_deref(), Some("node-1"));
    // A guard without its own compiled scan cannot be enforced.
    q.guards.push(q.guards[0].clone());
    let error = client.guard(&q).unwrap_err();
    assert_eq!((error.code(), error.message()), (Code::FailedPrecondition, "invalid remote schema guard"));
    q.guards.truncate(1);
    let guard = match &mut q.guards[0] {
        ExecutionGuard::RemoteSchema(guard) => guard,
        ExecutionGuard::LocalFileFingerprint(_) => panic!("unexpected local guard"),
    };
    guard.target = RemoteTarget::Managed { mount: "other".into(), namespace: vec![], table: "orders".into() };
    assert_eq!(client.guard(&q).unwrap_err().code(), Code::FailedPrecondition);
    q.guards.clear();
    assert_eq!(client.guard(&q).unwrap_err().code(), Code::FailedPrecondition);
    check_requests(&log, &[DESCRIBE]);
}

#[tokio::test]
async fn reported_non_nullability_cannot_fold_a_remote_null_check() {
    let replies = vec![describe_response(
        json!([plan_field("o_orderkey", json!({"type": "int64"}), false)]),
        Some("node-1"),
    )];
    let (server, _) = mock(mapped_config(), replies);
    let q = bind(&server, sql_relation("SELECT o_orderkey IS NULL FROM main.orders")).await.unwrap();
    let ExecutionGuard::RemoteSchema(guard) = &q.guards[0] else { panic!("missing remote guard") };
    assert!(!guard.fields[0].nullable);
    assert!(q.envelope.exprs.iter().any(|e| matches!(e, goose_plan::ExprNode::IsNull { .. })));
}

#[tokio::test]
async fn distributed_orders_query_prunes_to_four_inputs() {
    let fields = [
        ("o_orderkey", json!({"type": "int64"})),
        ("o_custkey", json!({"type": "int64"})),
        ("o_orderstatus", json!({"type": "utf8"})),
        ("o_totalprice", json!({"type": "decimal", "precision": 15, "scale": 2})),
        ("o_orderdate", json!({"type": "date32"})),
        ("o_orderpriority", json!({"type": "utf8"})),
        ("o_clerk", json!({"type": "utf8"})),
        ("o_shippriority", json!({"type": "int32"})),
        ("o_comment", json!({"type": "utf8"})),
    ];
    let dto: Vec<_> = fields.iter().map(|(n, ty)| plan_field(n, ty.clone(), false)).collect();
    let (server, _) = mock(mapped_config(), vec![describe_response(json!(dto), Some("node-1"))]);
    let sql = "SELECT COUNT(*) AS n, MAX(o_orderkey) AS k, MAX(o_custkey) AS c, \
               MAX(o_orderstatus) AS s, MAX(o_comment) AS cm FROM main.orders";
    let q = bind(&server, sql_relation(sql)).await.unwrap();
    assert_eq!(q.physical, [Phys::Int64, Phys::Int64, Phys::Int64, Phys::Utf8, Phys::Utf8]);
    let scan = q
        .envelope
        .nodes
        .iter()
        .find_map(|n| match n {
            PlanNode::TableScan { projection, .. } => Some(projection),
            _ => None,
        })
        .expect("missing TableScan");
    assert_eq!(scan.as_ref().map(Vec::len), Some(4));
}

#[tokio::test]
async fn remote_scans_track_exact_identifiers_through_nested_sets() {
    let (server, log) = concurrent_probes(mapped_config());
    let sql = "SELECT x FROM (SELECT x, 'é' AS s FROM main.orders
        UNION ALL SELECT x, 'é' FROM main.ns.items UNION ALL SELECT x, 'é' FROM main.orders)
        WHERE x > 0 ORDER BY x LIMIT 5";
    let q = bind(&server, sql_relation(sql)).await.unwrap();
    assert_eq!(q.guards.len(), 3);
    assert_eq!(q.remote_scans.len(), 3);
    for (i, expected_name) in ["main.orders", "main.ns.items", "main.orders"].iter().enumerate() {
        let scan = &q.remote_scans[i];
        assert_eq!(scan.guard_index, i);
        assert_eq!(scan.table_name, *expected_name);
        assert_eq!(
            q.envelope.scans[scan.scan_id as usize],
            ScanBinding::CatalogTable { name: (*expected_name).into(), snapshot_id: None }
        );
    }
    // Two distinct targets, three guards: Execute runs as one Coordinator plan job.
    let op = Operation::new(default_conf()).unwrap();
    let running = server.backend.start(&op, server.session("union").unwrap(), q).await.unwrap();
    running.finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert_eq!(requests.len(), 5);
    assert!(requests[2].url().path().ends_with("/plan"));
    assert_eq!(requests[2].headers()[OWNER], "node-1");
}

fn union_all(left: Box<Plan>, right: Box<Plan>) -> Plan {
    Plan::new(Node::SetOp {
        left,
        right,
        op: ir::SetOpKind::Union,
        all: true,
        by_name: false,
        allow_missing: false,
    })
}

fn local_plan(batch: &RecordBatch) -> Box<Plan> {
    Plan::boxed(Node::LocalRelation {
        data: Some(ipc(&batch.schema(), &[batch.clone()]).unwrap().into()),
        schema: None,
    })
}

// Compile, then start: an oversized import queued for upload beside remote scans is refused before submission.
async fn mixed(server: &Server, p: Plan) -> Result<CompiledPlan, Status> {
    let op = Operation::new(default_conf()).unwrap();
    let map = server.backend.discover(&op, sources::collect(&p, &op.conf.settings)).await;
    let q = server.backend.compile(analyze::analyze(p, &op.conf, &map)?, &op.cancelled)?;
    if q.pending_uploads.is_empty() {
        return Ok(q);
    }
    Err(server.backend.start(&op, server.session("mixed").unwrap(), q).await.err().unwrap())
}

#[tokio::test]
async fn coordinator_rejects_multiple_pending_uploads_before_submission() {
    let (server, log) = mock(mapped_config(), vec![]);
    let err = mixed(&server, union_all(local_plan(&batch(33)), local_plan(&batch(33)))).await.err().unwrap();
    assert!(err.message().contains("[U-source]") && err.message().contains("import"), "{err}");
    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn one_bounded_local_relation_inlines_beside_remote_scans() {
    let (server, log) = concurrent_probes(mapped_config());
    let table = || Box::new(from_sql::parse_query(TABLE).unwrap());
    let q = mixed(&server, union_all(local_plan(&batch(32)), table())).await.unwrap();
    assert!(q.pending_uploads.is_empty());
    assert!(q.envelope.scans.iter().any(|s| matches!(s, ScanBinding::InlineArrow { .. })));
    let [scan] = &q.remote_scans[..] else { panic!("{:?}", q.remote_scans) };
    assert_eq!(scan.table_name, "main.orders");
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap().finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
    drop(requests);

    // 33 rows, >8 KiB, or any string column (even all NULL) falls back to upload and is refused beside remote scans.
    let wide = RecordBatch::try_from_iter(
        (0..40).map(|i| (format!("c{i}"), Arc::new(Int64Array::from_iter_values(0..32)) as ArrayRef)),
    )
    .unwrap();
    let wide_sql = format!("SELECT {} FROM main.orders", vec!["x"; 40].join(", "));
    let text =
        RecordBatch::try_from_iter([("s", Arc::new(StringArray::from(vec!["a"])) as ArrayRef)]).unwrap();
    let nulls = RecordBatch::try_from_iter([
        ("v", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
        ("s", Arc::new(StringArray::from(vec![None::<&str>])) as ArrayRef),
    ])
    .unwrap();
    for p in [
        union_all(
            local_plan(&nulls),
            Box::new(from_sql::parse_query("SELECT x, CAST(x AS STRING) FROM main.orders").unwrap()),
        ),
        union_all(local_plan(&batch(33)), table()),
        union_all(local_plan(&wide), Box::new(from_sql::parse_query(&wide_sql).unwrap())),
        union_all(
            local_plan(&text),
            Box::new(from_sql::parse_query("SELECT CAST(x AS STRING) FROM main.orders").unwrap()),
        ),
    ] {
        let before = log.lock().unwrap().len();
        let err = mixed(&server, p).await.err().unwrap();
        assert!(err.message().contains("[U-source]") && err.message().contains("import"), "{err}");
        // Only discovery describe calls; no upload and no execution plan job.
        let requests = log.lock().unwrap();
        assert!(requests[before..].iter().all(|r| r.url().path().ends_with("/catalog/describe")));
    }
}

const TWO: &str = "SELECT x FROM main.orders UNION ALL SELECT x FROM main.ns.items";

async fn two_tables(sql: &str) -> (Server, RequestsLog, CompiledPlan) {
    let (server, log) = concurrent_probes(mapped_config());
    let q = bind(&server, sql_relation(sql)).await.unwrap();
    (server, log, q)
}

fn relation(parts: &[&str]) -> Status {
    crate::errors::table_not_found(&parts.iter().map(|p| p.to_string()).collect::<Vec<_>>())
}

fn unattributed() -> Status {
    SparkError::internal_error("Coordinator reported an unattributable missing table").into_status()
}

fn missing(q: &CompiledPlan, table_name: Option<&str>) -> Status {
    RunError::TableNotFound(table_name.map(str::to_owned)).execute_status(q)
}

#[tokio::test]
async fn multi_scan_guard_drops_affinity_on_owner_disagreement_and_refuses_unpaired_guards() {
    let (server, _, mut q) = two_tables(TWO).await;
    let GooseBackend::Remote(client) = &server.backend else { unreachable!() };
    assert_eq!(client.guard(&q).unwrap().as_deref(), Some("node-1"));
    let owner = |q: &mut CompiledPlan, i: usize, owner: Option<&str>| {
        let ExecutionGuard::RemoteSchema(g) = &mut q.guards[i] else { panic!() };
        g.owner = owner.map(str::to_owned);
    };
    for (left, right, expected) in [
        (Some("node-1"), Some("node-2"), None),
        (Some("node-1"), None, None),
        (None, None, None),
        (Some("node-2"), Some("node-2"), Some("node-2")),
    ] {
        owner(&mut q, 0, left);
        owner(&mut q, 1, right);
        assert_eq!(client.guard(&q).unwrap().as_deref(), expected);
    }
    // Every guard needs exactly one scan, and every scan must match its envelope binding.
    let saved_scan_id = q.remote_scans[1].scan_id;
    q.remote_scans[1].guard_index = 0;
    assert_eq!(client.guard(&q).unwrap_err().message(), "invalid remote schema guard");
    q.remote_scans[1].guard_index = 1;
    q.remote_scans[1].scan_id = 999;
    assert_eq!(client.guard(&q).unwrap_err().message(), "invalid remote schema guard");
    q.remote_scans[1].scan_id = saved_scan_id;
    q.remote_scans.pop();
    assert_eq!(client.guard(&q).unwrap_err().message(), "invalid remote schema guard");
    q.remote_scans.push(RemoteScanRef {
        scan_id: saved_scan_id,
        table_name: "main.ns.items".into(),
        guard_index: 1,
    });
    q.guards.pop();
    assert_eq!(client.guard(&q).unwrap_err().message(), "missing remote schema guard");
}

#[tokio::test]
async fn table_not_found_attributes_by_remote_scan_table_name() {
    // Single table: the only scan is named whatever the message says.
    let (_, _, single) = two_tables(TABLE).await;
    for name in [None, Some("main.orders"), Some("other")] {
        crate::errors::tests::assert_same_error(missing(&single, name), relation(&["main", "orders"]));
    }

    // Two tables: left missing, right missing, absent, mismatched.
    let (_, _, two) = two_tables(TWO).await;
    crate::errors::tests::assert_same_error(missing(&two, Some("main.orders")), relation(&["main", "orders"]));
    crate::errors::tests::assert_same_error(
        missing(&two, Some("main.ns.items")),
        relation(&["main", "ns", "items"]),
    );
    for wrong in [None, Some(""), Some("orders"), Some("main.other")] {
        crate::errors::tests::assert_same_error(missing(&two, wrong), unattributed());
    }

    // Self-union: same relation at two scans resolves to the shared Spark request.
    let (_, _, selfie) = two_tables("SELECT x FROM main.orders UNION ALL SELECT x FROM main.orders").await;
    crate::errors::tests::assert_same_error(
        missing(&selfie, Some("main.orders")),
        relation(&["main", "orders"]),
    );
    crate::errors::tests::assert_same_error(missing(&selfie, None), unattributed());

    // Two distinct Spark catalog aliases sharing one backend table name fail closed.
    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some("first=lake,second=lake"), None).unwrap();
    let (aliased_server, _) = concurrent_probes(c);
    let aliased = bind(
        &aliased_server,
        sql_relation("SELECT x FROM first.t UNION ALL SELECT x FROM second.t"),
    )
    .await
    .unwrap();
    crate::errors::tests::assert_same_error(missing(&aliased, Some("lake.t")), unattributed());
}

#[tokio::test]
async fn execute_time_missing_table_is_attributed_from_sync_and_async_envelopes() {
    for (message, expected) in [
        ("Table 'main.orders' not found", relation(&["main", "orders"])),
        ("Table 'main.ns.items' not found", relation(&["main", "ns", "items"])),
        ("private \"orders\" items", unattributed()),
    ] {
        let envelope = json!({"code": "table_not_found", "message": message});
        let mut failed = record("FAILED");
        failed["error_envelope"] = envelope.clone();
        for failure in [
            vec![control(404, json!({"error": envelope}))],
            vec![pending(), control(404, json!({"error": envelope}))],
            vec![control(200, failed.clone())],
            vec![pending(), control(500, Value::Null), control(200, failed)],
        ] {
            let q = two_tables(TWO).await.2;
            let (server, _) = mock(mapped_config(), failure);
            let op = Operation::new(default_conf()).unwrap();
            let running = server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap();
            let status = running.finish().await.unwrap_err();
            assert!(!status.message().contains("private"));
            crate::errors::tests::assert_same_error(status, expected.clone());
        }
    }
}

#[tokio::test]
async fn sql_values_beside_remote_tables_execute_inline_without_upload() {
    let (server, log, q) = two_tables(
        "SELECT x FROM main.orders UNION ALL SELECT * FROM VALUES (CAST(1 AS BIGINT)), (CAST(2 AS BIGINT))",
    )
    .await;
    assert!(q.pending_uploads.is_empty());
    assert!(q.envelope.nodes.iter().any(|n| matches!(n, PlanNode::Values { .. })));
    assert_eq!(q.remote_scans.len(), 1);
    let op = Operation::new(default_conf()).unwrap();
    let running = server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap();
    running.finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
}

#[tokio::test]
async fn too_many_distinct_targets_fail_before_any_describe() {
    let (server, log) = concurrent_probes(mapped_config());
    let op = Operation::new(default_conf()).unwrap();
    let sql = (0..33).map(|i| format!("SELECT x FROM main.t{i}")).collect::<Vec<_>>().join(" UNION ALL ");
    let plan = from_sql::parse_query(&sql).unwrap();
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    assert_eq!(map.len(), 33);
    for result in map.values() {
        crate::errors::tests::assert_same_error(
            result.clone().unwrap_err(),
            unsupported("source", "more than 32 distinct remote tables"),
        );
    }
    assert!(log.lock().unwrap().is_empty());
    // Exactly 32 targets, plus repeats of one, describe once per target.
    let sql = (0..32)
        .chain([0, 0])
        .map(|i| format!("SELECT x FROM main.t{i}"))
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    let plan = from_sql::parse_query(&sql).unwrap();
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    assert!(map.values().all(Result::is_ok));
    assert_eq!(
        log.lock().unwrap().iter().filter(|r| r.url().path().ends_with("/catalog/describe")).count(),
        32
    );
}

#[tokio::test]
async fn discovery_runs_at_most_eight_describes_at_once() {
    let (mut server, log) = mock(mapped_config(), vec![]);
    let GooseBackend::Remote(client) = &mut server.backend else { unreachable!() };
    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (a, p, requests) = (active.clone(), peak.clone(), log.clone());
    Arc::get_mut(client).unwrap().transport = Some(Box::new(move |req| {
        requests.lock().unwrap().push(req);
        let (a, p) = (a.clone(), p.clone());
        p.fetch_max(a.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            a.fetch_sub(1, Ordering::SeqCst);
            probe().remove(0)
        })
    }));
    let op = Operation::new(default_conf()).unwrap();
    let sql = (0..12).map(|i| format!("SELECT x FROM main.t{i}")).collect::<Vec<_>>().join(" UNION ALL ");
    let plan = from_sql::parse_query(&sql).unwrap();
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    assert!(map.values().all(Result::is_ok));
    assert_eq!(peak.load(Ordering::SeqCst), 8);
    assert_eq!(log.lock().unwrap().len(), 12);
}

#[tokio::test]
async fn remote_join_tracks_both_remote_scans_and_runs_as_one_job() {
    let (server, log, q) =
        two_tables("SELECT i.x FROM main.orders o JOIN main.ns.items i ON o.x = i.x WHERE o.x > 0").await;
    assert_eq!(q.guards.len(), 2);
    let [left, right] = &q.remote_scans[..] else { panic!("{:?}", q.remote_scans) };
    assert_eq!((left.guard_index, right.guard_index), (0, 1));
    assert_eq!(left.table_name, "main.orders");
    assert_eq!(right.table_name, "main.ns.items");
    assert!(q.envelope.nodes.iter().any(|n| matches!(n, PlanNode::Join { .. })));
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("join").unwrap(), q).await.unwrap().finish().await.unwrap();
    let requests = log.lock().unwrap();
    let posts = requests.iter().filter(|r| r.method() == Method::POST).collect::<Vec<_>>();
    // Two describe calls, then a single plan execution job without uploads.
    assert_eq!(posts.len(), 3);
    assert!(posts[2].url().path().ends_with("/plan"));
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
}

#[tokio::test]
async fn bounded_local_relation_joins_a_remote_table_inline() {
    let (server, log) = concurrent_probes(mapped_config());
    let column = |q: &str| E::Column { name: vec![q.into(), "x".into()], plan_id: None };
    let alias = |input, name: &str| Plan::boxed(Node::Alias { input, name: name.into(), columns: vec![] });
    let join = |local: &RecordBatch| {
        let join = Plan::boxed(Node::Join {
            left: alias(local_plan(local), "l"),
            right: alias(Box::new(from_sql::parse_query("SELECT * FROM main.orders").unwrap()), "o"),
            kind: ir::JoinKind::Inner,
            on: Some(E::Function {
                name: "==".into(),
                args: vec![column("l"), column("o")],
                distinct: false,
                filter: None,
            }),
            using: vec![],
            natural: false,
        });
        Plan::new(Node::Project { input: Some(join), exprs: vec![column("o")] })
    };
    let q = mixed(&server, join(&batch(32))).await.unwrap();
    assert!(q.pending_uploads.is_empty());
    assert!(q.envelope.scans.iter().any(|s| matches!(s, ScanBinding::InlineArrow { .. })));
    let [scan] = &q.remote_scans[..] else { panic!() };
    assert_eq!(scan.table_name, "main.orders");
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap().finish().await.unwrap();
    assert!(log.lock().unwrap().iter().all(|r| !r.url().path().contains("uploads")));
    let err = mixed(&server, join(&batch(33))).await.err().unwrap();
    assert!(err.message().contains("[U-source]") && err.message().contains("import"), "{err}");
}

#[tokio::test]
async fn inline_local_relation_preserves_every_join_remote_scan_ref() {
    let (server, log) = concurrent_probes(mapped_config());
    let column = |q: &str| E::Column { name: vec![q.into(), "x".into()], plan_id: None };
    let alias = |input, name: &str| Plan::boxed(Node::Alias { input, name: name.into(), columns: vec![] });
    let table = |sql: &str, name| alias(Box::new(from_sql::parse_query(sql).unwrap()), name);
    let inner = |left, right, l: &str, r: &str| {
        Plan::boxed(Node::Join {
            left,
            right,
            kind: ir::JoinKind::Inner,
            on: Some(E::Function {
                name: "==".into(),
                args: vec![column(l), column(r)],
                distinct: false,
                filter: None,
            }),
            using: vec![],
            natural: false,
        })
    };
    // local JOIN orders JOIN items: inline scan + two remote scans.
    let join = inner(
        inner(alias(local_plan(&batch(4)), "l"), table("SELECT * FROM main.orders", "o"), "l", "o"),
        table("SELECT * FROM main.ns.items", "i"),
        "o",
        "i",
    );
    let p = Plan::new(Node::Project { input: Some(join), exprs: vec![column("i")] });
    let q = mixed(&server, p).await.unwrap();
    assert!(q.pending_uploads.is_empty());
    assert!(q.envelope.scans.iter().any(|s| matches!(s, ScanBinding::InlineArrow { .. })));
    let [orders, items] = &q.remote_scans[..] else { panic!("{:?}", q.remote_scans) };
    for (scan, name, parts) in [
        (orders, "main.orders", &["main", "orders"][..]),
        (items, "main.ns.items", &["main", "ns", "items"]),
    ] {
        assert_eq!(scan.table_name, name);
        crate::errors::tests::assert_same_error(missing(&q, Some(name)), relation(parts));
    }
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap().finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
    // Two describe calls, then one plan execution job.
    assert_eq!(requests.iter().filter(|r| r.method() == Method::POST).count(), 3);
}
