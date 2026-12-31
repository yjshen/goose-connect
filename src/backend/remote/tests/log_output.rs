//! Run the real logger and read pipeline in isolated processes. The existing
//! Coordinator transport fixture captures the HTTP requests without opening ports.
use super::*;

#[test]
fn logging_matrix() {
    logging::tests::check_output(
        "backend::remote::tests::log_output::logging_matrix",
        exercise(),
        check_events,
    );
}

async fn exercise() {
    let mut config = CoordinatorConfig::parse(
        "https://example.invalid/sentinel_url/",
        Some("sentinel_token".into()),
        None,
    )
    .unwrap();
    config.catalog = catalog::Catalog::parse(Some("main=sentinel_mount,other=sentinel_mount"), None).unwrap();
    let mut success = record("SUCCEEDED");
    success["total_rows"] = json!(3);
    success["routing_mode"] = json!("DistributedCluster");
    let mut running = record("RUNNING");
    running["routing_mode"] = json!("sentinel_route");
    let mut failed = record("FAILED");
    failed["routing_mode"] = json!("LocalScaleUp");
    failed["error_code"] = json!("invalid_request");
    let (server, requests) = mock(
        config,
        vec![
            control(400, json!({"error":{"code":"invalid_request","message":"sentinel_body"}})),
            pending(),
            response(200, ARROW, data()),
            control(200, success),
            control(202, running),
            stalled(ARROW),
            control(500, json!({"error":"sentinel_cleanup"})),
            control(200, failed),
        ],
    );

    let error = read_error(&server, sql_relation("SELECT x FROM main.sentinel_sql")).await;
    assert_eq!(error.code(), Code::InvalidArgument);
    {
        let requests = requests.lock().unwrap();
        assert_eq!(requests[0].headers()[header::AUTHORIZATION], "Bearer sentinel_token");
        assert!(request_body(&requests[0])["sql"].as_str().unwrap().contains("sentinel_sql"));
    }
    let (rows, result) = observe(&server, RANGE).await;
    result.unwrap();
    assert_eq!(rows, [3]);

    let stream = stream(&server, RANGE);
    wait_for(&requests, 6).await;
    drop(stream);
    wait_for(&requests, 7).await;
    assert_eq!(requests.lock().unwrap()[6].method(), Method::DELETE);

    // Three leaves, two scan keys and one canonical Coordinator probe.
    let plan = from_sql::parse_query(
        "SELECT * FROM main.t UNION ALL SELECT * FROM main.t UNION ALL SELECT * FROM other.t",
    )
    .unwrap();
    let op = Operation::new(default_conf()).unwrap();
    let evidence = server.backend.discover(&op, sources::collect(&plan, &op.conf.settings)).await;
    assert_eq!(evidence.len(), 2);
    assert_eq!(requests.lock().unwrap().len(), 8);

    let source = pb::read::DataSource {
        format: Some("parquet".into()),
        paths: vec!["sentinel_path.parquet".into()],
        ..Default::default()
    };
    let file = pb::Relation {
        rel_type: Some(pb::relation::RelType::Read(pb::Read {
            read_type: Some(pb::read::ReadType::DataSource(source)),
            ..Default::default()
        })),
        ..Default::default()
    };
    let error = read_error(&test_server(), file).await;
    assert!(error.message().contains("sentinel_path"));
}

async fn read_error(server: &Server, rel: pb::Relation) -> Status {
    let mut stream = server
        .execute_plan(Request::new(pb::ExecutePlanRequest {
            session_id: "sentinel_session".into(),
            operation_id: Some("sentinel_operation".into()),
            user_context: Some(pb::UserContext { user_id: "sentinel_user".into(), ..Default::default() }),
            plan: Some(pb::Plan { op_type: Some(pb::plan::OpType::Root(rel)) }),
            ..Default::default()
        }))
        .await
        .unwrap()
        .into_inner();
    let error = stream.next().await.unwrap().unwrap_err();
    assert!(stream.next().await.is_none());
    error
}

fn check_events(output: &str, level: &str, format: &str) {
    // Cleanup and cancellation run independently, so compare a multiset.
    let mut expected = vec![
        json!({"level":"WARN","event":"remote_cleanup_failed","resource_kind":"job","status_code":14}),
        json!({"level":"INFO","event":"read_finished","backend":"remote","rows":0,"status_code":3}),
        json!({"level":"INFO","event":"read_finished","backend":"remote","rows":3,"status_code":0}),
        json!({"level":"INFO","event":"read_finished","backend":"remote","rows":0,"status_code":1}),
        json!({"level":"INFO","event":"read_finished","backend":"embedded","rows":0,"status_code":13}),
        json!({"level":"DEBUG","event":"remote_job_finished","routing_mode":"unknown","status_code":3}),
        json!({"level":"DEBUG","event":"remote_job_finished","routing_mode":"DistributedCluster","status_code":0}),
        json!({"level":"DEBUG","event":"remote_job_finished","routing_mode":"unknown","status_code":1}),
        json!({"level":"DEBUG","event":"remote_job_finished","routing_mode":"LocalScaleUp","status_code":3}),
        json!({"level":"DEBUG","event":"discovery_finished","unique_targets":1,"leaf_count":3}),
        json!({"level":"DEBUG","event":"response_channel_closed","phase":"execute"}),
    ];
    for count in [1, 0, 0, 1] {
        expected.push(
            json!({"level":"DEBUG","event":"discovery_finished","unique_targets":count,"leaf_count":count}),
        );
    }
    let max = level.parse::<log::LevelFilter>().unwrap();
    expected.retain(|e| e["level"].as_str().unwrap().parse::<log::Level>().unwrap() <= max);
    for line in output.lines() {
        let mut event: Value = if format == "json" {
            serde_json::from_str(line).unwrap()
        } else {
            let mut words = line.split_whitespace();
            let mut fields = json!({"level":words.next().unwrap(), "target":words.next().unwrap()});
            for word in words {
                let (key, value) = word.split_once('=').unwrap();
                fields[key] = match value.parse::<u64>() {
                    Ok(n) => json!(n),
                    Err(_) => json!(value),
                };
            }
            fields
        };
        let fields = event.as_object_mut().unwrap();
        assert_eq!(fields.remove("target").unwrap(), "goose_connect");
        if matches!(
            fields["event"].as_str().unwrap(),
            "read_finished" | "remote_job_finished" | "discovery_finished"
        ) {
            assert!(fields.remove("elapsed_ms").unwrap().is_u64());
        }
        let index = expected
            .iter()
            .position(|e| e == &event)
            .unwrap_or_else(|| panic!("unexpected event at {level}/{format}: {event}"));
        expected.swap_remove(index);
    }
    assert!(expected.is_empty(), "missing events at {level}/{format}: {expected:?}");
}
