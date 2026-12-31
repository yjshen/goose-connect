use super::*;
use crate::ir::Expr as E;
use crate::logical::Budget;

const TABLE: &str = "SELECT x FROM main.orders";

fn mapped_config() -> CoordinatorConfig {
    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some("main=main"), None).unwrap();
    c
}

fn field(name: &str, ty: &str, nullable: bool) -> Value {
    json!({"name":name,"data_type":ty,"nullable":nullable})
}

fn schema_job(fields: Value) -> Value {
    let mut job = record("SUCCEEDED");
    job["total_rows"] = json!(0);
    job["ephemeral"] = json!(true);
    job["schema"] = fields;
    job
}

fn empty(schema: Vec<Field>) -> Vec<u8> {
    ipc(&Arc::new(Schema::new(schema)), &[]).unwrap()
}

fn probe() -> Vec<Response> {
    vec![
        pending(),
        response(200, ARROW, empty(vec![Field::new("x", ArrowType::Int64, false)])),
        control(200, schema_job(json!([field("x", "BIGINT", false)]))),
    ]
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

async fn bind(server: &Server, rel: pb::Relation) -> Result<Executable, Status> {
    let op = Operation::new(default_conf())?;
    let plan = from_proto::plan_with_default(&rel, "parquet")?;
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    server.backend.emit(analyze::analyze(plan, &op.conf, &map)?, "test".into(), &op.cancelled)
}

#[tokio::test]
async fn named_analysis_and_sql_execution_each_use_one_fresh_probe() {
    // Execute must observe the renamed column even in the same session.
    let mut replies = vec![
        pending(),
        response(200, ARROW, empty(vec![Field::new("old_x", ArrowType::Int64, true)])),
        control(200, schema_job(json!([field("old_x", "BIGINT", true)]))),
    ];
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
    assert_eq!(requests.len(), 9);
    for index in [0, 3] {
        assert_eq!(
            request_body(&requests[index]),
            json!({
                "sql":r#"SELECT * FROM "main"."orders" LIMIT 0"#,
                "read_only":true, "ephemeral":true, "wait_ms":0, "result_mode":"stream_arrow",
                "limits":{"timeout_ms":30000}
            })
        );
    }
    let execution = request_body(&requests[6]);
    assert!(execution["ephemeral"].is_null());
    assert_eq!(requests[6].headers()[OWNER], "node-1");
    assert_eq!(execution["sql"], r#"SELECT _1 FROM (SELECT "x" AS _1 FROM "main"."orders") q"#);
}

#[tokio::test]
async fn catalog_projection_uses_physical_names_and_rejects_changed_output() {
    let mut c = config();
    c.catalog = catalog::Catalog::parse(Some("lake=mounted"), None).unwrap();
    let schema =
        vec![Field::new("ignore", ArrowType::Int32, false), Field::new("a\"b", ArrowType::Int64, true)];
    let job = schema_job(json!([field("ignore", "INTEGER", false), field("a\"b", "BIGINT", true)]));
    let (server, log) = mock(
        c,
        vec![
            pending(),
            response(200, ARROW, empty(schema)),
            control(200, job),
            pending(),
            response(200, ARROW, empty(vec![Field::new("changed", ArrowType::Int32, true)])),
            control(200, record("CANCELLED")),
        ],
    );
    let (rows, error) = observe(&server, r#"SELECT `a"b` FROM LAKE.db.sub.`t-x`"#).await;
    assert_eq!(error.unwrap_err().code(), Code::DataLoss);
    assert!(rows.is_empty());
    wait_for(&log, 6).await;
    let requests = log.lock().unwrap();
    let sql = request_body(&requests[3])["sql"].as_str().unwrap().to_owned();
    assert!(sql.contains(r#"SELECT "a""b" AS _2 FROM "mounted"."db"."sub"."t-x""#), "{sql}");
    assert!(!sql.contains("ignore"));
    assert_eq!(requests[5].method(), Method::DELETE);
}

#[tokio::test]
async fn iceberg_paths_are_pinned_quoted_and_bound_to_the_same_target() {
    for (path, rendered) in [
        ("lake.ns.tbl", r#""main"."ns"."tbl" AT (VERSION => 17)"#),
        ("s3://bucket/db/o'rders", "read_iceberg('s3://bucket/db/o''rders', snapshot_id => 17)"),
    ] {
        let mut c = config();
        c.catalog = catalog::Catalog::parse(Some("lake=main"), Some("gs://a/,s3://bucket/db/")).unwrap();
        let (server, log) = mock(c, probe());
        let q = bind(&server, iceberg(path, "0017")).await.unwrap();
        assert_eq!(request_body(&log.lock().unwrap()[0])["sql"], format!("SELECT * FROM {rendered} LIMIT 0"));
        assert!(q.sql.contains(&format!(r#"SELECT "x" AS _1 FROM {rendered}"#)));
        assert_eq!(q.guards.len(), 1);
        let [site] = &q.remote_sites[..] else { panic!() };
        assert_eq!(site.guard_index, 0);
        assert_eq!(
            &q.sql[site.table_span.clone()],
            if path.starts_with("s3:") { "read_iceberg" } else { r#""tbl""# }
        );
        let embedded = test_server();
        let op = Operation::new(default_conf()).unwrap();
        // Forge the transport to reach the embedded guard check itself.
        let mut q = q;
        q.transport = emit::Transport::Embedded;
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
            "test".into(),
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
        let jobs: Vec<_> = requests.iter().filter(|r| r.method() == Method::POST).map(request_body).collect();
        assert_eq!(jobs.len(), 2);
        for job in jobs {
            assert!(
                job["sql"]
                    .as_str()
                    .unwrap()
                    .contains(r#""main"."orders" AT (VERSION => 9223372036854775807)"#)
            );
        }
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
        // Route by method and path since the two probes run concurrently.
        let index = if req.method() == Method::POST {
            0
        } else if req.url().path().ends_with("/results") {
            1
        } else {
            2
        };
        requests.lock().unwrap().push(req);
        Box::pin(std::future::ready(probe().remove(index)))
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
    assert_eq!(log.lock().unwrap().iter().filter(|r| r.method() == Method::POST).count(), 2);
}

#[tokio::test]
async fn cancelling_a_discovery_or_dropping_its_rpc_deletes_the_attached_job() {
    for disconnect in [false, true] {
        let (server, log) =
            mock(mapped_config(), vec![pending(), stalled(ARROW), control(200, record("CANCELLED"))]);
        let op = Operation::new(default_conf()).unwrap();
        let plan = from_sql::parse_query(TABLE).unwrap();
        let requests = sources::collect(&plan, &op.conf.settings);
        let mut discovery = Box::pin(server.backend.discover(&op, requests));
        tokio::select! {
            _ = wait_for(&log, 2) => {}
            _ = &mut discovery => panic!("stalled probe finished"),
        }
        if disconnect {
            drop(discovery);
        } else {
            op.remote_cancel.cancel();
            let map = discovery.await;
            assert_eq!(map.values().next().unwrap().as_ref().unwrap_err().code(), Code::Cancelled);
        }
        wait_for(&log, 3).await;
        check_requests(&log, &[SUBMIT, RESULTS, CANCEL]);
    }
}

#[tokio::test]
async fn discovery_requires_zero_rows_eos_eof_and_matching_terminal_schema() {
    let schema = vec![Field::new("x", ArrowType::Int64, false), Field::new("y", ArrowType::Utf8, true)];
    let bytes = empty(schema);
    let x = field("x", "BIGINT", false);
    let y = field("y", "VARCHAR", true);
    for wrong in [
        Value::Null,
        json!([x]),
        json!([y, x]),
        json!([field("X", "BIGINT", false), y]),
        json!([field("x", "INTEGER", false), y]),
        json!([x, field("y", "VARCHAR", false)]),
        json!([x, {"name":"y", "data_type":"VARCHAR"}]),
    ] {
        let (server, log) = mock(
            mapped_config(),
            vec![pending(), response(200, ARROW, bytes.clone()), control(200, schema_job(wrong))],
        );
        assert_eq!(observe(&server, TABLE).await.1.unwrap_err().code(), Code::DataLoss);
        check_requests(&log, &[SUBMIT, RESULTS, STATUS]);
    }
    let job = schema_job(json!([x, y]));
    for (body, terminal, last, code) in [
        (Body::from(data()), record("CANCELLED"), CANCEL, Code::DataLoss),
        (Body::from(bytes[..bytes.len() - 8].to_vec()), job.clone(), STATUS, Code::DataLoss),
        (abort_body(bytes.clone()), job.clone(), STATUS, Code::Unavailable),
        (Body::from(bytes.clone()), record("FAILED"), STATUS, Code::Internal),
        (Body::from(bytes.clone()), record("CANCELLED"), STATUS, Code::Cancelled),
        (Body::from([bytes, vec![42]].concat()), record("CANCELLED"), CANCEL, Code::DataLoss),
    ] {
        let (server, log) =
            mock(mapped_config(), vec![pending(), response(200, ARROW, body), control(200, terminal)]);
        let status = observe(&server, TABLE).await.1.unwrap_err();
        assert_eq!(status.code(), code, "{status}");
        wait_for(&log, 3).await;
        check_requests(&log, &[SUBMIT, RESULTS, last]);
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
            let gateway = if http == 403 { Code::Unavailable } else { job_code };
            for (failure, code) in [
                (vec![control(http, json!({"error":envelope}))], gateway),
                (vec![control(200, modern)], job_code),
                (vec![pending(), control(500, Value::Null), control(200, failed)], job_code),
            ] {
                let mut replies = if execute { probe() } else { vec![] };
                replies.extend(failure);
                let mut c = config();
                c.catalog = catalog::Catalog::parse(Some("main=hidden"), None).unwrap();
                let (server, _) = mock(c, replies);
                let status = observe(&server, TABLE).await.1.unwrap_err();
                assert_eq!(status.code(), code, "{error}: {status}");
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
    for execute in [false, true] {
        for (terminal, expected_code, expected_msg) in [
            (control(200, denied.clone()), Code::PermissionDenied, "Coordinator table access denied"),
            (control(403, Value::Null), Code::Unavailable, "Coordinator authentication or gateway access failure"),
            (control(200, succeeded.clone()), Code::Unavailable, "Coordinator authentication or gateway access failure"),
        ] {
            let mut replies = if execute { probe() } else { vec![] };
            replies.extend([pending(), control(403, Value::Null), terminal]);
            let (server, _) = mock(mapped_config(), replies);
            let status = observe(&server, TABLE).await.1.unwrap_err();
            assert_eq!(status.code(), expected_code, "execute={execute}: {status}");
            assert_eq!(status.message(), expected_msg, "execute={execute}: {status}");
            assert!(!status.message().contains("private"));
        }
    }
}

#[tokio::test]
async fn non_json_gateway_404_never_identifies_a_missing_table() {
    let missing = || response(404, "text/html", "table_not_found");
    for execute in [false, true] {
        let stream = || response(200, ARROW, empty(vec![Field::new("x", ArrowType::Int64, false)]));
        for failure in [
            vec![missing()],
            vec![pending(), missing(), success(0)],
            vec![pending(), stream(), missing(), control(200, record("CANCELLED"))],
        ] {
            let mut replies = if execute { probe() } else { vec![] };
            replies.extend(failure);
            let (server, _) = mock(mapped_config(), replies);
            let status = observe(&server, TABLE).await.1.unwrap_err();
            crate::errors::tests::assert_same_error(
                status,
                SparkError::internal_error("Coordinator request failed (HTTP 404)").into_status(),
            );
        }
    }
}

#[tokio::test]
async fn invalid_sql_distinguishes_probes_from_shallow_and_deep_remote_execution() {
    let rewritten = "Invalid SQL statement at Line: 1, Column: 135";
    let failure = |message| control(400, json!({"error":{"code":"invalid_sql","message":message}}));
    let (server, _) = mock(mapped_config(), vec![failure(rewritten)]);
    let status = observe(&server, TABLE).await.1.unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert!(status.message().contains("Iceberg snapshot"));

    for (message, depth) in
        [(rewritten, 0), (rewritten, 130), ("SQL parse error: SQL nesting limit exceeded", 0)]
    {
        let mut replies = probe();
        replies.push(failure(message));
        let (server, _) = mock(mapped_config(), replies);
        let mut q = bind(&server, sql_relation(TABLE)).await.unwrap();
        assert_eq!(q.remote_sites.len(), 1);
        if depth > 0 {
            q.sql = format!("{}{}{}", "SELECT * FROM (".repeat(depth), q.sql, ") q".repeat(depth));
        }
        let op = Operation::new(default_conf()).unwrap();
        let running = server.backend.start(&op, server.session("remote").unwrap(), q).await.unwrap();
        let status = running.finish().await.unwrap_err();
        if depth == 0 && message == rewritten {
            assert_eq!(status.code(), Code::Internal);
            assert!(!status.message().contains("snapshot"));
        } else {
            crate::errors::tests::assert_same_error(
                status,
                unsupported("expansion", "emitted SQL exceeds parser depth"),
            );
        }
    }
}

#[tokio::test]
async fn discovery_owner_is_only_an_affinity_hint_for_execution() {
    let mut replies = Vec::new();
    for ephemeral in [true, false] {
        let mut start = record("RUNNING");
        start["coordinator_id"] = Value::Null;
        let mut end = schema_job(json!([field("x", "BIGINT", false)]));
        end["coordinator_id"] = Value::Null;
        end["ephemeral"] = json!(ephemeral);
        replies.extend([
            control(202, start),
            response(200, ARROW, empty(vec![Field::new("x", ArrowType::Int64, false)])),
            control(200, end),
        ]);
    }
    let (server, log) = mock(mapped_config(), replies);
    observe(&server, TABLE).await.1.unwrap();
    assert!(
        log.lock()
            .unwrap()
            .iter()
            .all(|r| !r.headers().contains_key(OWNER) && r.url().host_str() == Some("example.invalid"))
    );

    let mut start = record("QUEUED");
    start.as_object_mut().unwrap().remove("coordinator_id");
    let mut replies = probe();
    replies.insert(0, control(202, start));
    let (server, log) = mock(mapped_config(), replies);
    bind(&server, sql_relation(TABLE)).await.unwrap();
    {
        let requests = log.lock().unwrap();
        assert!(!requests[1].headers().contains_key(OWNER));
        assert_eq!(requests[2].headers()[OWNER], "node-1");
        assert_eq!(requests[3].headers()[OWNER], "node-1");
    }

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
        assert_eq!(requests[3].headers()[OWNER], "node-1");
        for req in &requests[4..] {
            assert_eq!(req.headers().get(OWNER).map(|v| v.to_str().unwrap()), owner.as_str());
        }
    }
}

#[tokio::test]
async fn count_only_scan_uses_a_constant_and_requires_exactly_one_guard() {
    let (server, log) = mock(mapped_config(), probe());
    let mut q = bind(&server, sql_relation("SELECT count(*) FROM main.orders")).await.unwrap();
    assert!(q.sql.contains(r#"SELECT 1 AS _row FROM "main"."orders""#), "{}", q.sql);
    let GooseBackend::Remote(client) = &server.backend else { unreachable!() };
    assert_eq!(client.guard(&q).unwrap().as_deref(), Some("node-1"));
    // A guard without its own emitted site cannot be enforced.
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
    check_requests(&log, &[SUBMIT, RESULTS, STATUS]);
}

#[tokio::test]
async fn reported_non_nullability_cannot_fold_a_remote_null_check() {
    let replies = vec![
        pending(),
        response(200, ARROW, empty(vec![Field::new("o_orderkey", ArrowType::Int64, false)])),
        control(200, schema_job(json!([field("o_orderkey", "BIGINT", false)]))),
    ];
    let (server, _) = mock(mapped_config(), replies);
    let q = bind(&server, sql_relation("SELECT o_orderkey IS NULL FROM main.orders")).await.unwrap();
    let ExecutionGuard::RemoteSchema(guard) = &q.guards[0] else { panic!("missing remote guard") };
    assert!(!guard.fields[0].nullable);
    assert!(q.sql.contains(r#""o_orderkey" AS _1"#) && q.sql.contains("_1 IS NULL"), "{}", q.sql);
}

#[tokio::test]
async fn distributed_orders_query_prunes_to_four_quoted_inputs() {
    let fields = [
        ("o_orderkey", ArrowType::Int64, "BIGINT"),
        ("o_custkey", ArrowType::Int64, "BIGINT"),
        ("o_orderstatus", ArrowType::Utf8, "VARCHAR"),
        ("o_totalprice", ArrowType::Decimal128(15, 2), "DECIMAL(15,2)"),
        ("o_orderdate", ArrowType::Date32, "DATE"),
        ("o_orderpriority", ArrowType::Utf8, "VARCHAR"),
        ("o_clerk", ArrowType::Utf8, "VARCHAR"),
        ("o_shippriority", ArrowType::Int32, "INTEGER"),
        ("o_comment", ArrowType::Utf8, "VARCHAR"),
    ];
    let replies = || {
        let schema = fields.iter().map(|(n, ty, _)| Field::new(*n, ty.clone(), false)).collect();
        let dto = fields.iter().map(|(n, _, sql)| field(n, sql, false)).collect::<Vec<_>>();
        vec![pending(), response(200, ARROW, empty(schema)), control(200, schema_job(json!(dto)))]
    };
    let (server, _) = mock(mapped_config(), replies());
    let sql = "SELECT COUNT(*) AS n, MAX(o_orderkey) AS k, MAX(o_custkey) AS c, \
               MAX(o_orderstatus) AS s, MAX(o_comment) AS cm FROM main.orders";
    let q = bind(&server, sql_relation(sql)).await.unwrap();
    assert_eq!(q.physical, [Phys::Int64, Phys::Int64, Phys::Int64, Phys::Utf8, Phys::Utf8]);
    assert!(q.sql.contains(r#"SELECT "o_orderkey" AS _1, "o_custkey" AS _2, "o_orderstatus" AS _3, "o_comment" AS _9 FROM "main"."orders""#), "{}",q.sql);
    assert!(!q.sql.contains(r#"SELECT * FROM "main""#));
}

#[tokio::test]
async fn remote_sites_track_exact_identifiers_through_nested_sets() {
    let (server, log) = concurrent_probes(mapped_config());
    let sql = "SELECT x FROM (SELECT x, 'é' AS s FROM main.orders
        UNION ALL SELECT x, 'é' FROM main.ns.items UNION ALL SELECT x, 'é' FROM main.orders)
        WHERE x > 0 ORDER BY x LIMIT 5";
    let q = bind(&server, sql_relation(sql)).await.unwrap();
    assert_eq!(q.guards.len(), 3);
    assert_eq!(q.remote_sites.len(), 3);
    let mut prev = 0;
    for (i, name) in ["orders", "items", "orders"].iter().enumerate() {
        let site = &q.remote_sites[i];
        assert_eq!(site.guard_index, i);
        assert!(site.table_span.start > prev);
        assert_eq!(&q.sql[site.table_span.clone()], format!(r#""{name}""#));
        prev = site.table_span.end;
        let ExecutionGuard::RemoteSchema(g) = &q.guards[i] else { panic!() };
        assert!(matches!(&g.target, RemoteTarget::Managed { table, .. } if table == name));
    }
    // Two distinct targets, three guards: Execute runs as one Coordinator job.
    let op = Operation::new(default_conf()).unwrap();
    let running = server.backend.start(&op, server.session("union").unwrap(), q).await.unwrap();
    running.finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert_eq!(requests.len(), 9);
    assert!(request_body(&requests[6])["inputs"].is_null());
    assert_eq!(requests[6].headers()[OWNER], "node-1");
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
        data: Some(ipc(&batch.schema(), &[batch.clone()]).unwrap()),
        schema: None,
    })
}

// Emit, then start: an import left after emission is refused before submission.
async fn mixed(server: &Server, p: Plan) -> Result<Executable, Status> {
    let op = Operation::new(default_conf()).unwrap();
    let map = server.backend.discover(&op, sources::collect(&p, &op.conf.settings)).await;
    let q = server.backend.emit(analyze::analyze(p, &op.conf, &map)?, "test".into(), &op.cancelled)?;
    if q.imports.is_empty() {
        return Ok(q);
    }
    assert!(!q.sql.contains("VALUES"));
    Err(server.backend.start(&op, server.session("mixed").unwrap(), q).await.err().unwrap())
}

#[tokio::test]
async fn coordinator_rejects_multiple_imports_before_submission() {
    let (server, log) = mock(mapped_config(), vec![]);
    let err = mixed(&server, union_all(local_plan(&batch(3)), local_plan(&batch(3)))).await.err().unwrap();
    assert!(err.message().contains("[U-source]") && err.message().contains("import"), "{err}");
    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn one_bounded_local_relation_inlines_beside_remote_scans() {
    let (server, log) = concurrent_probes(mapped_config());
    let table = || Box::new(from_sql::parse_query(TABLE).unwrap());
    let q = mixed(&server, union_all(local_plan(&batch(32)), table())).await.unwrap();
    assert!(
        q.imports.is_empty() && q.sql.starts_with("WITH __gc_local_test(v0,__ord) AS (VALUES ("),
        "{}",
        q.sql
    );
    let [site] = &q.remote_sites[..] else { panic!("{:?}", q.remote_sites) };
    assert!(site.table_span.start > q.sql.find(") SELECT").unwrap());
    assert_eq!(&q.sql[site.table_span.clone()], r#""orders""#);
    let requests_before = log.lock().unwrap().len();
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap().finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
    assert!(request_body(&requests[requests_before])["inputs"].is_null());
    drop(requests);

    // 33 rows, more than 8 KiB in 32 rows, any string column (even all
    // NULL), or a second import: each falls back to an upload and is refused before submission.
    let wide = RecordBatch::try_from_iter(
        (0..40).map(|i| (format!("c{i}"), Arc::new(Int64Array::from_iter_values(0..32)) as ArrayRef)),
    )
    .unwrap();
    let wide_sql = format!("SELECT {} FROM main.orders", vec!["x"; 40].join(", "));
    let text =
        RecordBatch::try_from_iter([("s", Arc::new(StringArray::from(vec!["a"])) as ArrayRef)]).unwrap();
    // Fable #25: a string column is refused by type, even when all NULL.
    let nulls = RecordBatch::try_from_iter([
        ("v", Arc::new(Int64Array::from(vec![1])) as ArrayRef),
        ("s", Arc::new(StringArray::from(vec![None::<&str>])) as ArrayRef),
    ])
    .unwrap();
    let three = union_all(local_plan(&batch(1)), local_plan(&batch(1)));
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
        union_all(Box::new(three), table()),
    ] {
        let before = log.lock().unwrap().len();
        let err = mixed(&server, p).await.err().unwrap();
        assert!(err.message().contains("[U-source]") && err.message().contains("import"), "{err}");
        // Only discovery probes (one job each); no upload and no execution job.
        let requests = log.lock().unwrap();
        assert!(requests[before..].iter().all(|r| !r.url().path().contains("uploads")));
        let posts = requests[before..].iter().filter(|r| r.method() == Method::POST).count();
        assert_eq!(posts * 3, requests.len() - before);
    }
}

const TWO: &str = "SELECT x FROM main.orders UNION ALL SELECT x FROM main.ns.items";

async fn two_tables(sql: &str) -> (Server, RequestsLog, Executable) {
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

fn missing(q: &Executable, location: Location) -> Status {
    RunError::TableNotFound(location).execute_status(q)
}

#[tokio::test]
async fn multi_scan_guard_drops_affinity_on_owner_disagreement_and_refuses_unpaired_guards() {
    let (server, _, mut q) = two_tables(TWO).await;
    let GooseBackend::Remote(client) = &server.backend else { unreachable!() };
    assert_eq!(client.guard(&q).unwrap().as_deref(), Some("node-1"));
    let owner = |q: &mut Executable, i: usize, owner: Option<&str>| {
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
    // Every guard needs exactly one site, and every site exactly one guard.
    let span = q.remote_sites[1].table_span.clone();
    q.remote_sites[1].guard_index = 0;
    assert_eq!(client.guard(&q).unwrap_err().message(), "invalid remote schema guard");
    q.remote_sites[1].guard_index = 1;
    q.remote_sites[1].table_span = span.start..q.sql.len() + 1;
    assert_eq!(client.guard(&q).unwrap_err().message(), "invalid remote schema guard");
    q.remote_sites[1].table_span = span;
    q.remote_sites.pop();
    assert_eq!(client.guard(&q).unwrap_err().message(), "invalid remote schema guard");
    let site = emit::RemoteSite { guard_index: 1, table_span: q.remote_sites[0].table_span.clone() };
    q.remote_sites.push(site);
    q.guards.pop();
    assert_eq!(client.guard(&q).unwrap_err().message(), "missing remote schema guard");
}

#[tokio::test]
async fn table_not_found_names_only_the_exact_byte_span_or_the_single_site() {
    // Single table: the only site is named whatever the location says.
    let (_, _, single) = two_tables(TABLE).await;
    let span = single.remote_sites[0].table_span.clone();
    for location in [
        Location::Absent,
        Location::Invalid,
        Location::Span(span.clone()),
        Location::Span(span.start - 1..span.end),
    ] {
        crate::errors::tests::assert_same_error(missing(&single, location), relation(&["main", "orders"]));
    }

    // Two tables: left missing, right missing, absent, mismatched.
    let (_, _, two) = two_tables(TWO).await;
    let [left, right] = [0, 1].map(|i| two.remote_sites[i].table_span.clone());
    assert_eq!(&two.sql[left.clone()], r#""orders""#);
    assert_eq!(&two.sql[right.clone()], r#""items""#);
    crate::errors::tests::assert_same_error(
        missing(&two, Location::Span(left.clone())),
        relation(&["main", "orders"]),
    );
    crate::errors::tests::assert_same_error(
        missing(&two, Location::Span(right.clone())),
        relation(&["main", "ns", "items"]),
    );
    for wrong in [
        Location::Absent,
        Location::Invalid,
        Location::Span(left.start..right.end),
        Location::Span(left.start + 1..left.end - 1),
        Location::Span(0..6),
    ] {
        crate::errors::tests::assert_same_error(missing(&two, wrong), unattributed());
    }

    // Self-union: same relation at two spans. Either span names it; absent does not.
    let (_, _, selfie) = two_tables("SELECT x FROM main.orders UNION ALL SELECT x FROM main.orders").await;
    for site in &selfie.remote_sites {
        crate::errors::tests::assert_same_error(
            missing(&selfie, Location::Span(site.table_span.clone())),
            relation(&["main", "orders"]),
        );
    }
    crate::errors::tests::assert_same_error(missing(&selfie, Location::Absent), unattributed());
    // Duplicate spans are never exact, even when both sites name one relation.
    let mut dup = selfie;
    dup.remote_sites[1].table_span = dup.remote_sites[0].table_span.clone();
    let span = dup.remote_sites[0].table_span.clone();
    crate::errors::tests::assert_same_error(missing(&dup, Location::Span(span)), unattributed());
    let mut conflict = two;
    conflict.remote_sites[1].table_span = left.clone();
    crate::errors::tests::assert_same_error(missing(&conflict, Location::Span(left)), unattributed());
}

#[tokio::test]
async fn table_not_found_offsets_are_utf8_bytes_after_a_non_ascii_prefix() {
    let (_, _, q) =
        two_tables("SELECT x, 'é€' AS s FROM main.orders UNION ALL SELECT x, 'é€' FROM main.ns.items").await;
    let right = q.remote_sites[1].table_span.clone();
    let prefix = &q.sql[..right.start];
    assert!(prefix.contains('€'), "{}", q.sql);
    let chars = prefix.chars().count();
    assert!(chars < right.start);
    crate::errors::tests::assert_same_error(
        missing(&q, Location::Span(right.clone())),
        relation(&["main", "ns", "items"]),
    );
    // Character offsets would point elsewhere and must not be honored.
    let by_char = Location::Span(chars..chars + right.len());
    crate::errors::tests::assert_same_error(missing(&q, by_char), unattributed());
}

#[test]
fn sql_location_parsing_is_exact_and_fails_closed() {
    for (value, expected) in [
        (Value::Null, Location::Absent),
        (json!({}), Location::Absent),
        (json!({"primary":null}), Location::Absent),
        (json!({"primary":{"start":3,"end":9},"related":{"start":0,"end":1}}), Location::Span(3..9)),
        (json!({"primary":{"start":9,"end":9}}), Location::Invalid),
        (json!({"primary":{"start":9,"end":3}}), Location::Invalid),
        (json!({"primary":{"start":-1,"end":3}}), Location::Invalid),
        (json!({"primary":{"start":"1","end":3}}), Location::Invalid),
        (json!({"primary":[1,3]}), Location::Invalid),
        (json!("1..3"), Location::Invalid),
    ] {
        assert_eq!(Location::parse(&value), expected, "{value}");
    }
}

#[tokio::test]
async fn execute_time_missing_table_is_attributed_from_sync_and_async_envelopes() {
    let q = two_tables(TWO).await.2;
    let [left, right] = [0, 1].map(|i| q.remote_sites[i].table_span.clone());
    drop(q);
    for (span, expected) in [
        (Some(left), relation(&["main", "orders"])),
        (Some(right), relation(&["main", "ns", "items"])),
        (None, unattributed()),
    ] {
        let mut envelope = json!({"code":"table_not_found","message":"private \"orders\" items"});
        if let Some(span) = &span {
            envelope["sql_location"] = json!({"primary":{"start":span.start,"end":span.end}});
        }
        let mut failed = record("FAILED");
        failed["error_envelope"] = envelope.clone();
        for failure in [
            vec![control(404, json!({"error":envelope}))],
            vec![pending(), control(404, json!({"error":envelope}))],
            vec![control(200, failed.clone())],
            vec![pending(), control(500, Value::Null), control(200, failed)],
        ] {
            // Same base URL and catalog, so the bound guards still validate.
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
    assert!(q.imports.is_empty() && q.sql.contains("(VALUES ("), "{}", q.sql);
    assert_eq!(q.remote_sites.len(), 1);
    let op = Operation::new(default_conf()).unwrap();
    let running = server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap();
    running.finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
    assert!(request_body(&requests[3])["inputs"].is_null());
}

#[tokio::test]
async fn too_many_distinct_targets_fail_before_any_probe() {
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
    // Exactly 32 targets, plus repeats of one, probe once per target.
    let sql = (0..32)
        .chain([0, 0])
        .map(|i| format!("SELECT x FROM main.t{i}"))
        .collect::<Vec<_>>()
        .join(" UNION ALL ");
    let plan = from_sql::parse_query(&sql).unwrap();
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    assert!(map.values().all(Result::is_ok));
    assert_eq!(log.lock().unwrap().iter().filter(|r| r.method() == Method::POST).count(), 32);
}

#[tokio::test]
async fn discovery_runs_at_most_eight_probes_at_once() {
    let (mut server, log) = mock(mapped_config(), vec![]);
    let GooseBackend::Remote(client) = &mut server.backend else { unreachable!() };
    let active = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (a, p, requests) = (active.clone(), peak.clone(), log.clone());
    Arc::get_mut(client).unwrap().transport = Some(Box::new(move |req| {
        let index = if req.method() == Method::POST {
            0
        } else if req.url().path().ends_with("/results") {
            1
        } else {
            2
        };
        requests.lock().unwrap().push(req);
        let (a, p) = (a.clone(), p.clone());
        // A probe holds its slot from submission through its terminal record.
        if index == 0 {
            p.fetch_max(a.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        }
        Box::pin(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            if index == 2 {
                a.fetch_sub(1, Ordering::SeqCst);
            }
            probe().remove(index)
        })
    }));
    let op = Operation::new(default_conf()).unwrap();
    let sql = (0..12).map(|i| format!("SELECT x FROM main.t{i}")).collect::<Vec<_>>().join(" UNION ALL ");
    let plan = from_sql::parse_query(&sql).unwrap();
    let map = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    assert!(map.values().all(Result::is_ok));
    assert_eq!(peak.load(Ordering::SeqCst), 8);
    assert_eq!(log.lock().unwrap().len(), 36);
}

#[tokio::test]
async fn remote_join_tracks_both_table_spans_and_runs_as_one_job() {
    let (server, log, q) =
        two_tables("SELECT i.x FROM main.orders o JOIN main.ns.items i ON o.x = i.x WHERE o.x > 0").await;
    assert_eq!(q.guards.len(), 2);
    let [left, right] = &q.remote_sites[..] else { panic!("{:?}", q.remote_sites) };
    assert_eq!((left.guard_index, right.guard_index), (0, 1));
    assert_eq!(&q.sql[left.table_span.clone()], r#""orders""#);
    assert_eq!(&q.sql[right.table_span.clone()], r#""items""#);
    assert!(q.sql.contains(") _l INNER JOIN (") && q.sql.contains(") _r ON _l._"), "{}", q.sql);
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("join").unwrap(), q).await.unwrap().finish().await.unwrap();
    let requests = log.lock().unwrap();
    let posts = requests.iter().filter(|r| r.method() == Method::POST).collect::<Vec<_>>();
    // Two discovery probes, then a single execution job without uploads.
    assert_eq!(posts.len(), 3);
    assert!(request_body(posts[2])["inputs"].is_null());
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
}

#[tokio::test]
async fn bounded_local_relation_joins_a_remote_table_inline() {
    let (server, log) = concurrent_probes(mapped_config());
    let column = |q: &str| E::Column { name: vec![q.into(), "x".into()], plan_id: None };
    let alias = |input, name: &str| Plan::boxed(Node::Alias { input, name: name.into(), columns: vec![] });
    // The mock Coordinator answers with one BIGINT column x.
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
    assert!(q.imports.is_empty() && q.sql.starts_with("WITH __gc_local_test("), "{}", q.sql);
    let [site] = &q.remote_sites[..] else { panic!() };
    assert_eq!(&q.sql[site.table_span.clone()], r#""orders""#);
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap().finish().await.unwrap();
    assert!(log.lock().unwrap().iter().all(|r| !r.url().path().contains("uploads")));
    let err = mixed(&server, join(&batch(33))).await.err().unwrap();
    assert!(err.message().contains("[U-source]") && err.message().contains("import"), "{err}");
}

#[tokio::test]
async fn inline_local_relation_shifts_every_join_table_span() {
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
    // local JOIN orders JOIN items: the inline CTE prefix shifts both sites.
    let join = inner(
        inner(alias(local_plan(&batch(4)), "l"), table("SELECT * FROM main.orders", "o"), "l", "o"),
        table("SELECT * FROM main.ns.items", "i"),
        "o",
        "i",
    );
    let p = Plan::new(Node::Project { input: Some(join), exprs: vec![column("i")] });
    let q = mixed(&server, p).await.unwrap();
    assert!(q.imports.is_empty() && q.sql.starts_with("WITH __gc_local_test("), "{}", q.sql);
    let prefix = q.sql.find(") SELECT").unwrap();
    let [orders, items] = &q.remote_sites[..] else { panic!("{:?}", q.remote_sites) };
    for (site, text, parts) in
        [(orders, r#""orders""#, &["main", "orders"][..]), (items, r#""items""#, &["main", "ns", "items"])]
    {
        assert!(site.table_span.start > prefix, "{}", q.sql);
        assert_eq!(&q.sql[site.table_span.clone()], text);
        // The Coordinator's byte span names the same relation after the shift.
        let location = Location::Span(site.table_span.clone());
        crate::errors::tests::assert_same_error(missing(&q, location), relation(parts));
    }
    let op = Operation::new(default_conf()).unwrap();
    server.backend.start(&op, server.session("t").unwrap(), q).await.unwrap().finish().await.unwrap();
    let requests = log.lock().unwrap();
    assert!(requests.iter().all(|r| !r.url().path().contains("uploads")));
    // Two discovery probes, then one execution job.
    assert_eq!(requests.iter().filter(|r| r.method() == Method::POST).count(), 3);
}
