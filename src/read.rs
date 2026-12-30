//! Each read owns one query, a bounded response channel and, for local
//! imports, a private session dropped on every exit path.
mod preview;
use super::*;
use crate::logical::{Import, Read};
use arrow_array::{Int64Array, RecordBatchIterator};
use pb::execute_plan_response::{ArrowBatch, ResponseType, SqlCommandResult};
use tokio_stream::wrappers::ReceiverStream;

pub async fn execute_plan(
    server: &Server,
    request: Request<pb::ExecutePlanRequest>,
) -> Result<Response<ResponseStream>, Status> {
    let req = request.into_inner();
    let sess = server.session(&req.session_id)?;
    let op_type = req
        .plan
        .and_then(|p| p.op_type)
        .ok_or_else(|| Status::invalid_argument("missing plan"))?;
    // PySpark requests reattachable execution by default. Successful streams
    // always send ResultComplete, and no responses are retained for replay.
    let op = req.operation_id.unwrap_or_else(|| server.new_id());
    Ok(Response::new(stream(
        server.db.clone(),
        sess,
        req.session_id,
        op,
        op_type,
        server.new_id(),
    )))
}

pub async fn analyze_plan(
    server: &Server,
    request: Request<pb::AnalyzePlanRequest>,
) -> Result<Response<pb::AnalyzePlanResponse>, Status> {
    let req = request.into_inner();
    let sess = server.session(&req.session_id)?;
    let analyze = req
        .analyze
        .ok_or_else(|| Status::invalid_argument("missing analyze"))?;
    let s = sess.clone();
    let result = tokio::task::spawn_blocking(move || {
        if let areq::Analyze::Schema(schema) = analyze {
            let Some(pb::plan::OpType::Root(rel)) = schema.plan.and_then(|p| p.op_type) else {
                return Err(unsupported("command", "non-read schema"));
            };
            let read = self::analyze(&s, &rel).map_err(numbered)?;
            let schema = if let Some(pb::relation::RelType::ShowString(s)) = &rel.rel_type {
                preview::Preview::new(s, emit::schema(&read).map_err(numbered)?.as_ref())?;
                preview::schema()
            } else {
                emit::schema(&read).map_err(numbered)?
            };
            Ok(aresp::Result::Schema(aresp::Schema {
                schema: Some(spark_struct(schema.fields()).map_err(numbered)?),
            }))
        } else if matches!(
            analyze,
            areq::Analyze::SparkVersion(_) | areq::Analyze::DdlParse(_)
        ) {
            // Protocol metadata does not resolve or execute a relation.
            metadata(&s, analyze).map_err(numbered)
        } else {
            Err(unsupported("command", "unsupported AnalyzePlan operation"))
        }
    })
    .await
    .map_err(err)??;
    Ok(Response::new(pb::AnalyzePlanResponse {
        session_id: req.session_id,
        server_side_session_id: sess.server_id.clone(),
        result: Some(result),
    }))
}

pub fn numbered(s: Status) -> Status {
    if let Some(cause) = std::error::Error::source(&s).and_then(|e| e.downcast_ref::<errors::SparkError>()) {
        return cause.clone().into_status();
    }
    if !s.details().is_empty() {
        return s;
    }
    // The SQL parser reads the unsigned magnitude of a suffixed long
    // before unary minus. Its range diagnostic cannot be a Spark parse error.
    if s.message() == "[PARSE_SYNTAX_ERROR] number too large to fit in target type" {
        return unsupported("suffix", "integer literal outside the SQL parser range");
    }
    // The SQL parser accepts a different language. Only diagnostics
    // proved by Spark's grammar may escape as PARSE_SYNTAX_ERROR.
    if let Some(reason) = s.message().strip_prefix("[PARSE_SYNTAX_ERROR] ")
        && !matches!(
            reason,
            "LIMIT must precede OFFSET"
                | "ROW or ROWS after OFFSET"
                | "chained SQL predicates"
                | "fractional long suffix"
        )
    {
        return unsupported("sql-syntax", "syntax outside the verified Spark grammar");
    }
    if let Some(reason) = s.message().strip_prefix("[PARSE_SYNTAX_ERROR] ") {
        return errors::SparkErrorSite::new("PARSE_SYNTAX_ERROR", errors::SparkExceptionKind::Parse)
            .error(vec![reason.into(), String::new()])
            .into_status();
    }
    if s.code() == tonic::Code::Internal {
        return errors::SparkError::internal_error(s.message()).into_status();
    }
    s
}

pub fn metadata(sess: &Sess, request: areq::Analyze) -> Result<aresp::Result, Status> {
    Ok(match request {
        areq::Analyze::DdlParse(d) => {
            let t = ir::parse_ddl(&d.ddl_string)?;
            let a = types::to_arrow(&t, &sess.time_zone())?;
            aresp::Result::DdlParse(aresp::DdlParse { parsed: Some(spark_type(&a)?) })
        }
        areq::Analyze::SparkVersion(_) => {
            aresp::Result::SparkVersion(aresp::SparkVersion { version: SPARK_VERSION.into() })
        }
        _ => return Err(Status::internal("non-metadata request")),
    })
}

pub fn analyze(sess: &Sess, rel: &pb::Relation) -> Result<Read, Status> {
    let conf = sess.conf.lock().map_err(err)?.clone();
    let format = conf.get("spark.sql.sources.default").map_or("parquet", String::as_str);
    if let Some(pb::relation::RelType::ShowString(s)) = &rel.rel_type {
        let input = s.input.as_deref().ok_or_else(|| Status::invalid_argument("missing preview input"))?;
        let mut read = analyze::analyze(from_proto::plan_with_default(input, format)?, &conf)?;
        if !matches!(read.plan.ops.first(), Some(logical::Op::Scan(_) | logical::Op::Empty(_))) {
            return Err(unsupported("show", "relation ShowString"));
        }
        // Spark takes one extra row to decide whether to print a footer.
        read.plan.ops.push(logical::Op::Limit {
            count: Some(preview::count(s) as u64 + 1),
            offset: 0,
            order: vec![],
        });
        return Ok(read);
    }
    let ir = from_proto::plan_with_default(rel, format)?;
    analyze::analyze(ir, &conf)
}

fn import(session: &goose_dataframe::Session, import: Import) -> Result<(), Status> {
    let mut batches = vec![];
    let mut total = 0i64;
    let mut fields = import
        .fields
        .iter()
        .enumerate()
        .map(|(i, f)| Ok(Field::new(format!("v{i}"), types::to_arrow(&f.ty, "UTC")?, f.nullable)))
        .collect::<Result<Vec<_>, Status>>()?;
    fields.push(Field::new("__ord", ArrowType::Int64, false));
    let schema = Arc::new(Schema::new(fields));
    if let Some(data) = import.data {
        let input = StreamReader::try_new(std::io::Cursor::new(data), None).map_err(err)?;
        for batch in input {
            let batch = batch.map_err(err)?;
            let mut cols = vec![];
            for (col, f) in batch.columns().iter().zip(schema.fields()) {
                // Normalize LargeList and FixedSizeList to the declared
                // Arrow List before checking lossy VARIANT inputs.
                let col = arrow_cast::cast(col, f.data_type()).map_err(err)?;
                // The importer is the first VARIANT encoder. Reject before
                // transferring even the first batch to the C stream.
                if let ArrowType::List(_) = col.data_type() {
                    for list in col.as_list::<i32>().iter().flatten() {
                        let check = |v: f64| {
                            if !v.is_finite() {
                                Err(unsupported("nested-nonfinite", "nonfinite float in nested value"))
                            } else if v == 0.0 && v.is_sign_negative() {
                                Err(unsupported("signed-zero", "signed zero in nested value"))
                            } else {
                                Ok(())
                            }
                        };
                        match list.data_type() {
                            ArrowType::Float64 => list
                                .as_primitive::<arrow_array::types::Float64Type>()
                                .iter()
                                .flatten()
                                .try_for_each(check)?,
                            ArrowType::Float32 => list
                                .as_primitive::<arrow_array::types::Float32Type>()
                                .iter()
                                .flatten()
                                .map(f64::from)
                                .try_for_each(check)?,
                            _ => {}
                        }
                    }
                }
                cols.push(col);
            }
            let next = total + batch.num_rows() as i64;
            cols.push(Arc::new(Int64Array::from_iter_values(total..next)));
            total = next;
            batches.push(Ok(RecordBatch::try_new(schema.clone(), cols).map_err(err)?));
        }
    }
    if batches.is_empty() {
        batches.push(Ok(RecordBatch::new_empty(schema.clone())))
    }
    let ffi = FFI_ArrowArrayStream::new(Box::new(RecordBatchIterator::new(batches, schema)));
    // SAFETY: both descriptors use the Arrow C stream ABI. Ownership transfers
    // to the private session, which also owns the registered memory table.
    let stream: goose_io::ArrowArrayStream = unsafe { std::mem::transmute(ffi) };
    unsafe { session.import_arrow_stream("__gc_local", stream) }.map_err(err)
}

fn execute(
    sess: &Sess,
    db: &Arc<Database>,
    plan: pb::plan::OpType,
    nonce: String,
    on_start: impl FnOnce(goose_dataframe::QueryCancelHandle) -> Result<(), Status>,
    mut send: impl FnMut(ResponseType) -> Result<(), Status>,
) -> Result<(), Status> {
    use pb::plan::OpType;
    let rel = match plan {
        OpType::Root(rel) => rel,
        OpType::Command(cmd) => {
            let Some(pb::command::CommandType::SqlCommand(c)) = cmd.command_type else {
                return Err(unsupported("command", "non-read command"));
            };
            #[allow(deprecated)]
            let input = c.input.unwrap_or_else(|| pb::Relation {
                rel_type: Some(pb::relation::RelType::Sql(pb::Sql { query: c.sql, ..Default::default() })),
                ..Default::default()
            });
            let Some(pb::relation::RelType::Sql(sql)) = &input.rel_type else {
                return Err(unsupported("command", "SQL command input"));
            };
            if !matches!(from_sql::parse_statement(&sql.query)?, ir::Statement::Query(_)) {
                return Err(unsupported("command", "non-query SQL"));
            }
            // SQL queries return lazy relations. Their Root request binds and executes them.
            return send(ResponseType::SqlCommandResult(SqlCommandResult { relation: Some(input) }));
        }
        _ => return Err(unsupported("command", "compressed operation")),
    };
    let read = analyze(sess, &rel)?;
    let preview = match &rel.rel_type {
        Some(pb::relation::RelType::ShowString(s)) => {
            Some(preview::Preview::new(s, emit::schema(&read)?.as_ref())?)
        }
        _ => None,
    };
    let q = emit::emit(read, nonce)?;
    execute_query(sess, db, q, preview, on_start, send)
}

pub(crate) fn execute_query(
    sess: &Sess,
    db: &Arc<Database>,
    mut q: emit::Executable,
    preview: Option<preview::Preview<'_>>,
    on_start: impl FnOnce(goose_dataframe::QueryCancelHandle) -> Result<(), Status>,
    send: impl FnMut(ResponseType) -> Result<(), Status>,
) -> Result<(), Status> {
    use crate::reject::runtime;
    q.check_files().map_err(runtime)?;
    let private;
    let engine = if let Some(local) = q.import.take() {
        private = db.session(SessionOptions::default()).map_err(err)?;
        import(&private, local).map_err(runtime)?;
        &private
    } else {
        &sess.goose
    };
    let stream = engine.query(&q.sql, &[]).map_err(|e| {
        // GooseDB parses the emitted SQL inside query(). A native parser
        // refusal still precedes execution, even on the ExecutePlan RPC.
        let status = q.failure(&e);
        if e.code == goose_dataframe::internal::ErrorCode::InvalidSql { status } else { runtime(status) }
    })?;
    stream_batches(stream, q, preview, on_start, send).map_err(runtime)
}

fn stream_batches(
    stream: goose_dataframe::QueryStream,
    q: emit::Executable,
    mut preview: Option<preview::Preview<'_>>,
    on_start: impl FnOnce(goose_dataframe::QueryCancelHandle) -> Result<(), Status>,
    mut send: impl FnMut(ResponseType) -> Result<(), Status>,
) -> Result<(), Status> {
    if !stream.schema().fields.iter().map(|f| &f.data_type).eq(&q.physical) {
        return Err(q.runtime_error(format!(
            "unexpected physical types {:?}, expected {:?}",
            stream.schema().fields.iter().map(|f| &f.data_type).collect::<Vec<_>>(),
            q.physical
        )));
    }
    let cancel = stream.cancel_handle();
    on_start(cancel.clone())?;
    let stream = stream.into_arrow_c_stream().map_err(|e| q.failure(&e))?;
    // SAFETY: GooseDB transfers one owned Arrow C stream with its release callback.
    let ffi: FFI_ArrowArrayStream = unsafe { std::mem::transmute(stream) };
    let reader = RecordBatchStreamReader::try_new(ffi).map_err(|e| q.arrow_failure(e))?;
    let mut sent = false;
    let mut batch = |b: RecordBatch| -> Result<(), Status> {
        let data = ipc(&b.schema(), std::slice::from_ref(&b))?;
        send(ResponseType::ArrowBatch(ArrowBatch {
            row_count: b.num_rows() as i64,
            data,
            ..Default::default()
        }))
    };
    for b in reader {
        let b = b.map_err(|e| q.arrow_failure(e))?;
        let cols = b
            .columns()
            .iter()
            .zip(q.schema.fields())
            .map(|(col, field)| {
                spark_column(col, field).map_err(|e| {
                    if e.code() == tonic::Code::Internal { q.runtime_error(e.message()) } else { e }
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let b = RecordBatch::try_new(q.schema.clone(), cols).map_err(|e| q.runtime_error(e.to_string()))?;
        let delivered = match &mut preview {
            Some(table) => table.push(b),
            None => batch(b),
        };
        if let Err(e) = delivered {
            cancel.cancel();
            return Err(e);
        }
        sent = true;
    }
    if let Some(table) = preview {
        batch(table.finish()?)?;
    } else if !sent {
        batch(RecordBatch::new_empty(q.schema.clone()))?
    }
    Ok(())
}

async fn cancel_on_close<T>(tx: &tokio::sync::mpsc::Sender<T>, cancel: goose_dataframe::QueryCancelHandle) {
    tx.closed().await;
    cancel.cancel();
}

pub fn stream(
    db: Arc<Database>,
    sess: Arc<Sess>,
    session_id: String,
    op: String,
    plan: pb::plan::OpType,
    nonce: String,
) -> ResponseStream {
    let (tx, rx) = tokio::sync::mpsc::channel(2);
    let sink = tx.clone();
    let (started, handle) = tokio::sync::oneshot::channel();
    let mut job = tokio::task::spawn_blocking(move || {
        let mut seq = 0;
        let mut send = |r| {
            seq += 1;
            sink.blocking_send(Ok(pb::ExecutePlanResponse {
                session_id: session_id.clone(),
                server_side_session_id: sess.server_id.clone(),
                operation_id: op.clone(),
                response_id: format!("{op}-{seq}"),
                response_type: Some(r),
                ..Default::default()
            }))
            .map_err(|_| Status::cancelled("client disconnected"))
        };
        execute(
            &sess,
            &db,
            plan,
            nonce,
            |cancel| {
                started.send(cancel).map_err(|cancel| {
                    cancel.cancel();
                    Status::cancelled("read monitor dropped")
                })
            },
            &mut send,
        )?;
        send(ResponseType::ResultComplete(Default::default()))
    });
    tokio::spawn(async move {
        // A command or an early analysis failure drops the sender without
        // starting a query. In that case only the job result is meaningful.
        let result = if let Ok(cancel) = handle.await {
            tokio::select! {
                result = &mut job => result,
                _ = cancel_on_close(&tx, cancel) => job.await,
            }
        } else {
            job.await
        };
        if let Err(e) = result.map_err(err).and_then(|r| r) {
            // A disconnected client cannot receive the terminal status.
            if let Err(closed) = tx.send(Err(numbered(e))).await {
                eprintln!("read response channel closed: {closed:?}")
            }
        }
    });
    Box::pin(ReceiverStream::new(rx))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tests::{sql_relation, test_server};

    #[tokio::test]
    async fn reattachable_execute_completes_and_releases() {
        use pb::execute_plan_request::{RequestOption, request_option};
        use pb::release_execute_request::Release;
        use tokio_stream::StreamExt;

        let server = test_server();
        let mut responses = server
            .execute_plan(Request::new(pb::ExecutePlanRequest {
                session_id: "session".into(),
                operation_id: Some("operation".into()),
                plan: Some(pb::Plan {
                    op_type: Some(pb::plan::OpType::Root(sql_relation("SELECT 1"))),
                }),
                request_options: vec![RequestOption {
                    request_option: Some(request_option::RequestOption::ReattachOptions(
                        pb::ReattachOptions { reattachable: true },
                    )),
                }],
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        let first = responses.next().await.unwrap().unwrap();
        assert_eq!(first.session_id, "session");
        assert_eq!(first.operation_id, "operation");
        assert!(!first.server_side_session_id.is_empty());
        let Some(ResponseType::ArrowBatch(batch)) = first.response_type else {
            panic!("expected Arrow batch");
        };
        assert_eq!(batch.row_count, 1);
        let end = responses.next().await.unwrap().unwrap();
        assert!(matches!(end.response_type, Some(ResponseType::ResultComplete(_))));
        assert_eq!(end.operation_id, first.operation_id);
        assert_eq!(end.server_side_session_id, first.server_side_session_id);
        assert!(responses.next().await.is_none());

        let released = server
            .release_execute(Request::new(pb::ReleaseExecuteRequest {
                session_id: "session".into(),
                operation_id: "operation".into(),
                release: Some(Release::ReleaseAll(Default::default())),
                ..Default::default()
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(released.session_id, first.session_id);
        assert_eq!(released.server_side_session_id, first.server_side_session_id);
        assert_eq!(released.operation_id, Some(first.operation_id));
    }

    #[tokio::test]
    async fn late_arrow_failure_is_terminal() {
        use tokio_stream::StreamExt;
        // A parallel scan can schedule the failing final morsel first.
        let server = crate::tests::test_server_with_options(DatabaseOptions::new().with_num_threads(1));
        let mut responses = stream(
            server.db.clone(),
            server.session("late").unwrap(),
            "late".into(),
            server.new_id(),
            pb::plan::OpType::Root(sql_relation("SELECT 10 DIV (id-999999) FROM range(1000000)")),
            server.new_id(),
        );
        let mut batches = 0;
        loop {
            match responses.next().await.expect("stream ended without an error") {
                Ok(response) => match response.response_type {
                    Some(ResponseType::ArrowBatch(batch)) if batch.row_count > 0 => batches += 1,
                    _ => panic!("unexpected response before terminal error"),
                },
                Err(error) => {
                    assert!(error.message().starts_with("[DIVIDE_BY_ZERO]"), "{error}");
                    break;
                }
            }
        }
        assert!(batches > 0);
        assert!(responses.next().await.is_none());
    }

    #[tokio::test]
    async fn zero_step_is_a_plain_jvm_exception_for_both_rpcs() {
        use tokio_stream::StreamExt;
        let server = test_server();
        let plan = pb::Plan {
            op_type: Some(pb::plan::OpType::Root(pb::Relation {
                rel_type: Some(pb::relation::RelType::Range(pb::Range { end: 5, ..Default::default() })),
                ..Default::default()
            })),
        };
        let analyze = analyze_plan(
            &server,
            Request::new(pb::AnalyzePlanRequest {
                session_id: "range".into(),
                analyze: Some(areq::Analyze::Schema(areq::Schema { plan: Some(plan.clone()) })),
                ..Default::default()
            }),
        )
        .await
        .unwrap_err();
        let mut responses = execute_plan(
            &server,
            Request::new(pb::ExecutePlanRequest {
                session_id: "range".into(),
                plan: Some(plan),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .into_inner();
        let execute = responses.next().await.unwrap().unwrap_err();
        assert!(responses.next().await.is_none());
        for error in [analyze, execute] {
            assert_eq!(error.message(), "requirement failed: step (0) cannot be 0");
            crate::errors::tests::assert_plain_argument(error);
        }
    }

    #[tokio::test]
    async fn disconnect_cancels_before_first_pull() {
        let server = test_server();
        let sess = server.session("disconnect").unwrap();
        let mut query = sess.goose.query("SELECT * FROM range(1000)", &[]).unwrap();
        let (tx, rx) = tokio::sync::mpsc::channel::<()>(2);
        drop(rx);
        cancel_on_close(&tx, query.cancel_handle()).await;
        let Some(Err(error)) = query.next() else { panic!("query survived disconnect") };
        assert!(format!("{error:?}").to_lowercase().contains("cancel"), "{error:?}");
    }

    #[test]
    fn inferred_guards_and_null_conjuncts_ignore_codegen() {
        let sql =
            "SELECT id FROM (SELECT id, IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE 10 DIV id > 0 AND n>0";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
        let b = run(sql, &[("spark.sql.codegen.wholeStage", "false")]).unwrap();
        assert_eq!(b[0].num_rows(), 1);
        let b = run("SELECT id FROM range(2) WHERE IF(id=0,NULL,true) AND 1 DIV id > 0", &[]).unwrap();
        assert_eq!(b[0].num_rows(), 1);
    }

    pub(crate) fn run(sql: &str, settings: &[(&str, &str)]) -> Result<Vec<RecordBatch>, Status> {
        let server = test_server();
        let sess = server.session("read")?;
        for (k, v) in settings {
            sess.conf.lock().map_err(err)?.insert(k.to_string(), v.to_string());
        }
        let mut batches = vec![];
        execute(
            &sess,
            &server.db,
            pb::plan::OpType::Root(sql_relation(sql)),
            server.new_id(),
            |_| Ok(()),
            |r| {
                let ResponseType::ArrowBatch(b) = r else { panic!() };
                let reader = StreamReader::try_new(b.data.as_slice(), None).map_err(err)?;
                for row in reader {
                    batches.push(row.map_err(err)?)
                }
                Ok(())
            },
        )?;
        Ok(batches)
    }
    #[test]
    fn repeated_operands_follow_root_and_condition_order_without_cse() {
        // Assert externally visible execution, independent of Bound::verify.
        let err = run("SELECT id+9223372036854775807, 1 DIV (id-1), 1 DIV (id-1) FROM range(1,2)", &[])
            .unwrap_err();
        assert!(err.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{err}");
        let b = run("SELECT id>5 AND (1 DIV id>0 OR 1 DIV id<0), IF(id>5,1 DIV id,7) FROM range(1)", &[])
            .unwrap();
        assert!(!b[0].column(0).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap().value(0));
        assert_eq!(b[0].column(1).as_any().downcast_ref::<Int64Array>().unwrap().value(0), 7);
    }

    #[test]
    fn ansi_division_always_needs_dividend_for_non_null_divisor() {
        for input in [
            "n FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL",
            "n FROM (SELECT id,IF(id=0,NULL,id-1) n FROM range(3) LIMIT 2) WHERE n >= 0",
            "pmod(4,2) FROM range(1,2)",
        ] {
            let sql = format!("SELECT (id+9223372036854775807) DIV {input}");
            let e = run(&sql, &[]).unwrap_err();
            assert!(e.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{sql}: {e}");
        }
        let b = run("SELECT n FROM (SELECT IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE n IS NOT NULL", &[])
            .unwrap();
        assert!(b[0].schema().field(0).is_nullable());
    }

    #[test]
    fn case_keeps_later_conditions_live_only_on_the_unmatched_prefix() {
        let sql = "SELECT CASE WHEN id=0 THEN 7 WHEN 1 DIV id=1 THEN 9 ELSE 9 END FROM range(2)";
        let b = run(sql, &[]).unwrap();
        assert_eq!(
            b[0].column(0).as_any().downcast_ref::<arrow_array::Int32Array>().unwrap().values().as_ref(),
            &[7, 9]
        );
        // S6 drops a trailing WHEN that agrees with ELSE.
        let b = run("SELECT CASE WHEN id=1 THEN 7 WHEN 1 DIV id=1 THEN 9 ELSE 9 END FROM range(2)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int32Type>().values().as_ref(), &[9, 7]);
        let err =
            run("SELECT CASE WHEN id=1 THEN 7 WHEN 1 DIV id=1 THEN 8 ELSE 9 END FROM range(2)", &[]).unwrap_err();
        assert!(err.message().starts_with("[DIVIDE_BY_ZERO]"), "{err}");
        let b = run("SELECT CASE WHEN id=0 THEN 1e0 WHEN id=1 THEN -0e0 ELSE 0e0 END FROM range(3)", &[]).unwrap();
        let v = b[0].column(0).as_any().downcast_ref::<arrow_array::Float64Array>().unwrap();
        assert!(v.value(1).is_sign_negative() && v.value(2).is_sign_positive());
    }

    #[test]
    fn conditional_rule_precedence_and_comparison_identity() {
        let b = run("SELECT CASE WHEN 1 DIV id=2 THEN NULL WHEN true THEN NULL ELSE 2 END FROM range(2)", &[])
            .unwrap();
        assert_eq!(b[0].column(0).null_count(), 2);
        let contradiction = "SELECT id FROM range(3) WHERE 1 DIV id>0 AND (id<=0 AND 0<id)";
        assert_eq!(run(contradiction, &[]).unwrap()[0].num_rows(), 0);
        for sql in [
            "SELECT (1 DIV id IS NULL) OR (1 DIV id IS NOT NULL) FROM range(2)",
            "SELECT id FROM range(2) WHERE 1 DIV id>0 AND (NOT(id BETWEEN 1 AND 2) AND (id BETWEEN 1 AND 2))",
        ] {
            assert!(run(sql, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"), "{sql}");
        }
        for pred in ["pmod(1e0,2e0)=0", "1.0%2.0=0"] {
            let sql = format!("SELECT id FROM range(3) WHERE 1 DIV id>0 AND ({pred})");
            assert_eq!(run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"))[0].num_rows(), 0);
        }
    }

    #[test]
    fn predicate_contradictions_and_three_valued_complements() {
        for guard in [
            "id=0 AND id=1",
            "id>0 AND NOT(id>0)",
            "id>0 AND id<=0",
            "(id>0)=false AND id>0",
            "id+1<>1+id",
            "id*1<>id",
            "try_cast('1.5' AS INT) IS NOT NULL",
            "try_cast('2147483648' AS INT) IS NOT NULL",
        ] {
            let sql = format!("SELECT id FROM range(3) WHERE 1 DIV id>0 AND ({guard})");
            assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 0, "{guard}");
        }
        for guard in ["id>0 OR NOT(id>0)", "id>0 OR 0>=id", "id=0 OR 0<>id"] {
            let sql = format!("SELECT id FROM range(3) WHERE 1 DIV id>0 OR ({guard})");
            assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 3, "{guard}");
        }
        let b = run("SELECT p AND NOT p, p OR NOT p FROM (SELECT IF(id=0,NULL,true) p FROM range(2))", &[])
            .unwrap();
        for col in b[0].columns() {
            assert!(col.is_null(0));
        }
        for guard in [
            "NOT (n<=0 OR 10 DIV id<=0)",
            "NOT NOT (n>0 AND 10 DIV id>0)",
            "(n>0 AND 10 DIV id>0)=true",
            "(1 DIV id + n) IS NOT NULL",
        ] {
            let sql =
                format!("SELECT id FROM (SELECT id,IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE {guard}");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                &[1]
            );
        }
    }

    #[test]
    fn boolean_absorption_precedes_filter_splitting() {
        for (predicate, expected) in [
            ("(10 DIV id > 5 AND id <> 0) OR id <> 0", vec![1, 2]),
            ("id <> 0 OR (10 DIV id > 5 AND id <> 0)", vec![1, 2]),
            ("(10 DIV id > 5 OR id = 0) AND id = 0", vec![0]),
            ("id = 0 AND (10 DIV id > 5 OR id = 0)", vec![0]),
        ] {
            let sql = format!("SELECT id FROM range(3) WHERE {predicate} ORDER BY id");
            let b = run(&sql, &[]).unwrap();
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                expected
            );
        }
    }

    #[test]
    fn random_reference_does_not_pin_an_independent_failure() {
        let sql = "SELECT x FROM (SELECT id, (1 DIV id > 0 OR r >= 0e0) x \
                   FROM (SELECT id, rand() r FROM range(2))) WHERE id > 0";
        let b = run(sql, &[]).unwrap();
        assert_eq!(b[0].column(0).as_boolean().iter().collect::<Vec<_>>(), [Some(true)]);
    }

    #[test]
    fn commuted_filters_preserve_refinement_order() {
        let sql = "SELECT * FROM (SELECT * FROM (SELECT id FROM range(4) ORDER BY id) \
                   WHERE id<>0) WHERE 10 DIV id>0";
        let b = run(sql, &[]).unwrap();
        assert_eq!(
            b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
            &[1, 2, 3]
        );
    }

    #[test]
    fn filter_refines_lazy_sort_keys() {
        for guard in ["id <> 0", "id != 0", "id > 0", "id >= 1", "0 < id"] {
            let sql = format!("SELECT * FROM (SELECT id FROM range(4) ORDER BY 10 DIV id) WHERE {guard}");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                &[3, 2, 1]
            );
        }
        assert_eq!(
            run("SELECT id FROM range(-3,2) WHERE id<0 ORDER BY 10 DIV id", &[]).unwrap()[0].num_rows(),
            3
        );
        assert_eq!(
            run("SELECT id FROM range(-1,2) WHERE id<>0 ORDER BY 10 DIV id", &[]).unwrap()[0].num_rows(),
            2
        );
    }

    #[test]
    fn sharing_preserves_filter_and_constant_context() {
        let sql = "SELECT id FROM range(2) WHERE id>=0 AND ((id+0) BETWEEN IF(id=0,NULL,0) AND (1 DIV id))";
        let b = run(sql, &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
        let b = run("SELECT id FROM (SELECT id, IF(id=0,NULL,id) n FROM range(3) LIMIT 2) WHERE NOT ((n+1) IS NOT NULL)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[0]);
        let b = run("SELECT round(1.234, IF(1 IN (1,2),1,2))", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Decimal128Type>().value(0), 12);
    }

    #[test]
    fn date32_wrap_and_decimal_modes() {
        let b = run("SELECT date_add(date_add(DATE '1970-01-02',2147483647),-2147483647)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Date32Type>().value(0), 1);
        let sql = "SELECT 1.5+2.25,1.5-2.25,1.5*2.25,1.5/2.25,1.5%2.25,pmod(1.5,2.25),try_add(1.5,2.25),try_multiply(1.5,2.25)";
        for ansi in [true, false] {
            let b = run(sql, &[("spark.sql.ansi.enabled", if ansi { "true" } else { "false" })]).unwrap();
            for (i, f) in b[0].schema().fields().iter().enumerate() {
                assert_eq!(f.is_nullable(), !ansi || i >= 3, "{f:?}");
            }
        }
    }

    #[test]
    fn null_condition_requires_boolean_type() {
        for (sql, condition) in [
            ("SELECT id FROM range(3) WHERE NULL", "DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN"),
            ("SELECT id FROM range(3) WHERE 1", "DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN"),
            ("SELECT CASE WHEN NULL THEN 1 ELSE 2 END", "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE"),
        ] {
            assert!(run(sql, &[]).unwrap_err().message().starts_with(&format!("[{condition}]")));
        }
        assert_eq!(run("SELECT id FROM range(3) WHERE CAST(NULL AS BOOLEAN)", &[]).unwrap()[0].num_rows(), 0);
        let b = run(
            "SELECT IF(NULL,1,2),IF(n,1,2),IF(CAST(NULL AS BOOLEAN),1,2),\
             CASE WHEN CAST(NULL AS BOOLEAN) THEN 1 ELSE 2 END FROM (SELECT NULL n)",
            &[],
        )
        .unwrap();
        for col in b[0].columns() {
            assert_eq!(col.as_primitive::<arrow_array::types::Int32Type>().value(0), 2);
        }
    }

    #[test]
    fn between_coerces_each_comparison_independently() {
        let sql = "SELECT id BETWEEN 9007199254740993 AND 1e20, id BETWEEN 0e0 AND 9007199254740992 \
                   FROM range(9007199254740992,9007199254740994)";
        let b = run(sql, &[]).unwrap();
        let values = |i| b[0].column(i).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap();
        assert_eq!(values(0).iter().collect::<Vec<_>>(), vec![Some(false), Some(true)]);
        assert_eq!(values(1).iter().collect::<Vec<_>>(), vec![Some(true), Some(false)]);
        let b = run("SELECT id BETWEEN 0.5e0 AND 1 DIV id FROM range(2)", &[]).unwrap();
        assert_eq!(b[0].num_rows(), 2);
    }

    #[test]
    fn between_keeps_non_atomic_keys_until_their_last_reference() {
        for sql in
            ["SELECT (1 DIV 0) BETWEEN 0 AND 2", "SELECT id FROM range(2) WHERE (1 DIV id) BETWEEN 0 AND 2"]
        {
            let error = run(sql, &[]).unwrap_err();
            assert!(error.message().starts_with("[DIVIDE_BY_ZERO]"), "{sql}: {error}");
        }
        let b = run("SELECT id FROM range(2) WHERE id<>0 AND (1 DIV id) BETWEEN 0 AND 2", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
    }

    #[test]
    fn shared_inputs_respect_first_use_guards() {
        for (sql, rows) in [
            ("SELECT a FROM VALUES (0),(1),(2) t(a) WHERE a <> 0 AND (10 DIV a) BETWEEN 1 AND 100", 2),
            ("SELECT id FROM range(3) ORDER BY id=0 OR (1 DIV id BETWEEN 0 AND 2),id", 3),
        ] {
            assert_eq!(run(sql, &[]).unwrap().iter().map(RecordBatch::num_rows).sum::<usize>(), rows, "{sql}");
        }
        let b = run(
            "SELECT id BETWEEN 1.0 AND 1 DIV id, 1.5 BETWEEN id AND 3, \
                     IF((id*2) BETWEEN 0 AND 3,1,0) BETWEEN 0 AND 1 FROM range(3)",
            &[],
        )
        .unwrap();
        assert_eq!(
            b[0].column(0).as_boolean().iter().collect::<Vec<_>>(),
            vec![Some(false), Some(true), Some(false)]
        );
        assert!(b[0].schema().field(1).is_nullable());
        assert!(b[0].column(2).as_boolean().iter().all(|x| x == Some(true)));
        let b = run("SELECT id FROM range(3) WHERE id BETWEEN 0.0000000000000000001 AND 1", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[1]);
        assert_eq!(
            run("SELECT id FROM range(3) WHERE id BETWEEN NULL AND 1 DIV id", &[]).unwrap()[0].num_rows(),
            0
        );
    }

    #[test]
    fn between_has_one_draw_and_coalesce_stops_on_first_value() {
        let b = run(
            "SELECT rand() BETWEEN 0.55e0 AND 0.45e0, coalesce(NULL, NULL, id, 1 DIV id) FROM range(256)",
            &[],
        )
        .unwrap();
        for batch in b {
            let values = batch.column(0).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap();
            assert!(values.iter().all(|v| v == Some(false)));
        }
    }

    #[test]
    fn unwrap_cast_preserves_null_and_adjusts_rounded_bounds() {
        let sql = "SELECT CAST(CAST(id AS INT) AS BIGINT) > 2147483647, \
                   CAST(CAST(id AS INT) AS DOUBLE) < 1.5e0, \
                   1.5e0 < CAST(CAST(id AS INT) AS DOUBLE), \
                   CAST(IF(id=0,NULL,CAST(id AS INT)) AS BIGINT) < -2147483649 FROM range(3)";
        let b = run(sql, &[]).unwrap();
        let column = |i| b[0].column(i).as_any().downcast_ref::<arrow_array::BooleanArray>().unwrap();
        assert_eq!(column(0).iter().collect::<Vec<_>>(), vec![Some(false); 3]);
        assert_eq!(column(1).iter().collect::<Vec<_>>(), vec![Some(true), Some(true), Some(false)]);
        assert_eq!(column(2).iter().collect::<Vec<_>>(), vec![Some(false), Some(false), Some(true)]);
        assert_eq!(column(3).iter().collect::<Vec<_>>(), vec![None, Some(false), Some(false)]);
    }

    #[test]
    fn null_divisor_skips_constant_failure() {
        let sql = "SELECT (1/0)/CASE WHEN id>=0 THEN CAST(NULL AS DOUBLE) ELSE id END FROM range(2)";
        assert_eq!(run(sql, &[]).unwrap()[0].column(0).null_count(), 2);
    }

    #[test]
    fn division_error_priority() {
        let sql = "SELECT (id+9223372036854775807) DIV (id-1) FROM range(1,2)";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[ARITHMETIC_OVERFLOW]"));
        let interpreted = run(sql, &[("spark.sql.codegen.factoryMode", "NO_CODEGEN")]).unwrap_err();
        assert!(interpreted.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{interpreted}");
        let b = run(sql, &[("spark.sql.ansi.enabled", "false")]).unwrap();
        assert!(b[0].column(0).is_null(0));
    }
    #[test]
    fn extracted_arguments_cannot_overtake_an_earlier_failure() {
        for expr in [
            "(id+9223372036854775807) = ((1 DIV (id-1))+1)",
            "(id+9223372036854775807) <=> CAST((1 DIV (id-1)) AS INT)",
            "(id+9223372036854775807), (1 DIV (id-1))+1",
        ] {
            let err = run(&format!("SELECT {expr} FROM range(1,2)"), &[]).unwrap_err();
            assert!(err.message().starts_with("[ARITHMETIC_OVERFLOW]"), "{expr}: {err}");
        }
        let sql = "SELECT (id+9223372036854775807) DIV CAST('0' AS BIGINT) FROM range(1,2)";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[ARITHMETIC_OVERFLOW]"));
    }

    #[test]
    fn foldable_values_have_no_unbound_keys_or_row_markers() {
        for sql in [
            "SELECT * FROM VALUES (1 IN (1,2)) t(x)",
            "SELECT * FROM VALUES (pmod(3,2)) t(x)",
            "SELECT * FROM VALUES (3L % 2L) t(x)",
        ] {
            let b = run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            let column = b[0].column(0);
            assert_eq!(column.len(), 1);
            assert_eq!(column.null_count(), 0);
            match column.data_type() {
                arrow_schema::DataType::Boolean => assert!(column.as_boolean().value(0)),
                arrow_schema::DataType::Int32 => {
                    assert_eq!(column.as_primitive::<arrow_array::types::Int32Type>().value(0), 1)
                }
                arrow_schema::DataType::Int64 => {
                    assert_eq!(column.as_primitive::<arrow_array::types::Int64Type>().value(0), 1)
                }
                other => panic!("unexpected VALUES type {other:?}"),
            }
        }
    }

    #[test]
    fn values_extract_repeated_arguments_and_pmod_checks_the_adjusted_decimal() {
        let q = "SELECT * FROM VALUES (TRY_CAST(IF(false,'bad','1') AS INT)),(NULL) t(a)";
        let b = run(q, &[]).unwrap();
        assert_eq!(b.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);
        for q in ["SELECT pmod(-0.1,2.0)", "SELECT pmod(x,2) FROM VALUES (-0.1),(0.1) t(x)"] {
            let error = run(q, &[]).unwrap_err();
            assert!(error.message().contains("[NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION]"), "{error}");
        }
        run("SELECT pmod(0.1,2.0), pmod(-0.1,0.5)", &[]).unwrap();
    }

    #[test]
    fn expanded_projects_preserve_nested_and_direct_references() {
        for q in [
            "SELECT (id=0) BETWEEN false AND (id+1 BETWEEN 1 AND 2) FROM range(3)",
            "SELECT id FROM range(3) ORDER BY id+1 BETWEEN 1 AND 2,id+2 BETWEEN 2 AND 2,id",
            "SELECT * FROM (SELECT id+1 x FROM range(4)) WHERE x+1 BETWEEN 0 AND 2",
        ] {
            run(q, &[]).unwrap();
        }
        let q = "SELECT id FROM (SELECT id FROM range(3) LIMIT 2) WHERE id<>0 AND 1 DIV id BETWEEN 0 AND 3";
        let key = "spark.sql.codegen.maxFields";
        assert_eq!(run(q, &[(key, "1")]).unwrap()[0].num_rows(), 1);
        run(q, &[(key, "2")]).unwrap();
    }

    #[test]
    fn sort_cardinality_after_folding_and_filtering() {
        for (sql, rows) in [
            ("SELECT 1 x ORDER BY 10 DIV (x-1)", 1),
            ("SELECT 1 x FROM range(0) ORDER BY 10 DIV (x-1)", 0),
            ("SELECT x FROM (SELECT 1 x FROM range(3) ORDER BY 10 DIV (x-1)) ORDER BY x", 3),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
        for src in ["VALUES (0),(1) t(id)", "(SELECT * FROM VALUES (0),(1) t(id) OFFSET 0)"] {
            let q = format!("SELECT id FROM {src} WHERE id=0 ORDER BY 1 DIV id");
            for sql in [q.clone(), q.replace("id=0", "id>=0")] {
                assert!(run(&sql, &[]).unwrap_err().message().contains("U-sort-key-lazy"));
            }
        }
        for q in [
            "SELECT 1 DIV id FROM range(3) LIMIT 2 OFFSET 3",
            "SELECT id FROM range(3) ORDER BY 1 DIV id LIMIT 2 OFFSET 4",
        ] {
            assert_eq!(run(q, &[]).unwrap()[0].num_rows(), 0);
        }
    }

    #[test]
    fn shared_outputs_are_demanded_after_slicing() {
        for (sql, rows) in [
            (
                "SELECT * FROM (SELECT id,x,x+1 z FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 3)) WHERE id<>2",
                2,
            ),
            ("SELECT id,x,x FROM (SELECT id,10 DIV (id-3) x FROM range(8) LIMIT 2) ORDER BY id DESC", 2),
            (
                "SELECT id,y FROM (SELECT id,x+x y FROM (SELECT id,10 DIV (id-3) x FROM range(8)) LIMIT 2) WHERE id>5",
                0,
            ),
            (
                "SELECT b FROM (SELECT id,10 DIV (id-3) BETWEEN 1 AND 2 b FROM range(8) LIMIT 2) ORDER BY id DESC",
                2,
            ),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
        for q in [
            "SELECT x FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id OFFSET 1) WHERE id=1",
            "SELECT id FROM (SELECT id FROM range(3) OFFSET 1) ORDER BY id,1 DIV id BETWEEN 0 AND 1 LIMIT 1",
        ] {
            assert_eq!(run(q, &[]).unwrap()[0].num_rows(), 1);
        }
    }

    #[test]
    fn valid_spark_syntax_stays_outside_analysis_errors() {
        for (sql, reason) in [
            ("SELECT timestampdiff(MONTH, DATE '2023-01-01', DATE '2023-02-01')", "timestamp-unit"),
            ("SELECT timediff(HOUR, DATE '2023-01-01', DATE '2023-02-01')", "timestamp-unit"),
            ("SELECT DATE '+999999-03-18'", "literal"),
            ("SELECT TIMESTAMP '-000001'", "literal"),
            ("SELECT col.a FROM (SELECT NULL AS col) t", "field-extract"),
            ("SELECT explode(arr) AS col, explode(array(array(0))) AS arr", "generator"),
            ("SELECT col + 1 AS col2, explode(array(1,2,3)) AS col", "generator"),
        ] {
            let err = numbered(run(sql, &[]).unwrap_err());
            assert!(err.message().starts_with(&format!("UNIMPLEMENTED [U-{reason}]")), "{sql}: {err}");
        }
        let err = numbered(run("SELECT TIMESTAMP '4294967297'", &[]).unwrap_err());
        assert!(err.message().starts_with("[INVALID_TYPED_LITERAL]"));
    }

    #[test]
    fn unknown_syntax_is_a_numbered_rejection() {
        for q in ["SELECT 1 >> 2", "FROM range(3) SELECT id", "SELECT 1 FROM", "SELECT id FROM IDENTIFIER('range')(3)"] {
            assert!(numbered(run(q, &[]).unwrap_err()).message().contains("U-sql-syntax"), "{q}");
        }
        let q = "SELECT CASE WHEN offset+1=1 THEN 2 END FROM (SELECT 0 AS offset) LIMIT 1";
        assert!(numbered(run(q, &[]).unwrap_err()).message().contains("U-sql-syntax"));
        assert!(run("SET spark.sql.ansi.enabled", &[]).unwrap_err().message().contains("U-command"));
        let ts = "SELECT TIMESTAMP '2000-01-01 00:00:00.1234567'";
        assert!(run(ts, &[]).unwrap_err().message().contains("U-timestamp-precision"));
    }

    #[test]
    fn np9_redundant_limit_does_not_mask_error() {
        let sql = "SELECT id FROM (SELECT id,CASE WHEN id>0 THEN id END n FROM range(3) LIMIT 3) WHERE (CASE WHEN n IS NULL THEN CAST('bad' AS INT) ELSE 1 END)>0 AND n IS NOT NULL";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[CAST_INVALID_INPUT]"));
    }

    #[test]
    fn nested_caps_have_identical_local_and_range_demand() {
        for (sql, expected) in [
            ("SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) LIMIT 2", &[1, 2][..]),
            ("SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) LIMIT 2", &[-5, -10]),
            ("SELECT x FROM (SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) LIMIT 2) WHERE x>1", &[2]),
            ("SELECT x FROM (SELECT 10 DIV id x FROM range(10) LIMIT 5) LIMIT 0", &[]),
        ] {
            let b = run(sql, &[]).unwrap();
            assert_eq!(b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), expected);
        }
        let failure =
            run("SELECT x FROM (SELECT 10 DIV (id-1) x FROM range(10) LIMIT 5) LIMIT 2", &[]).unwrap_err();
        assert!(failure.message().starts_with("[DIVIDE_BY_ZERO]"));
        for sql in [
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM VALUES (0),(1),(2) t(id) LIMIT 2) LIMIT 1",
            "SELECT x FROM (SELECT 10 DIV (id-1) x FROM (SELECT id FROM VALUES (0),(1),(2) t(id) LIMIT 2)) LIMIT 1",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1, "{sql}");
        }
    }

    #[test]
    fn filtered_caps_require_proof_of_totality() {
        let total = "SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 5) WHERE x>1 LIMIT 2";
        assert_eq!(run(total, &[]).unwrap()[0].num_rows(), 2);
        let output_only = "SELECT x FROM (SELECT id,10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE id>0 LIMIT 2";
        assert!(run(output_only, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
        for sql in [
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 2",
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(9,0,-1) LIMIT 8) WHERE x>0 LIMIT 3",
            "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE id=0 OR 10 DIV (id-1)>0 LIMIT 1",
            "SELECT x FROM (SELECT x FROM (SELECT 10 DIV (id-3) x FROM range(10) LIMIT 7) WHERE x<0 LIMIT 3) WHERE x<-6 LIMIT 1",
            "SELECT x FROM (SELECT x FROM (SELECT 10 DIV (id-3) x FROM range(10) LIMIT 7) WHERE x<0 LIMIT 4) WHERE x<-4 LIMIT 1",
            "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(10) LIMIT 5) WHERE x<0 LIMIT 3",
            "SELECT id FROM (SELECT id FROM range(10) LIMIT 5) WHERE 10 DIV id>0 LIMIT 1",
            "SELECT x FROM (SELECT x FROM (SELECT 10 DIV (id-3) x FROM range(10) LIMIT 7) WHERE x<0 LIMIT 3) WHERE x>0 LIMIT 1",
        ] {
            assert!(run(sql, &[]).unwrap_err().message().contains("[U-limit-prefix]"), "{sql}");
        }
    }

    #[test]
    fn filtered_prefix_is_independent_of_batch_size() {
        let query = |i| {
            format!(
                "SELECT id FROM (SELECT id FROM (SELECT id,10 DIV (id-{i}) x FROM range(2000) LIMIT 1500) \
             WHERE x<1 LIMIT 3) WHERE id<>2"
            )
        };
        for i in [999, 1000] {
            for enabled in ["true", "false"] {
                let e = run(&query(i), &[("spark.sql.codegen.wholeStage", enabled)]).unwrap_err();
                assert!(e.message().contains("U-limit-prefix"), "{e}");
            }
        }
    }

    #[test]
    fn offsets_cross_deterministic_projects_but_respect_child_bounds() {
        for sql in [
            "SELECT 1 DIV id FROM (SELECT id FROM range(3) LIMIT 1) OFFSET 1",
            "SELECT 1 DIV 0 FROM (SELECT id FROM range(3) LIMIT 0)",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 0);
        }
        for sql in [
            "SELECT 10 DIV id FROM (SELECT id FROM range(3) LIMIT 2 OFFSET 1)",
            "SELECT 10 DIV a FROM (SELECT a FROM VALUES (0),(1),(2) t(a) ORDER BY a LIMIT 5 OFFSET 1)",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 2);
        }
        let sql = "SELECT x FROM (SELECT 10 DIV (id-2) x FROM range(5) LIMIT 4 OFFSET 1) LIMIT 1";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
        for sql in [
            "SELECT x FROM (SELECT 10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1 OFFSET 1",
            "SELECT IF(a=0,0,x) FROM (SELECT a,10 DIV a x FROM (SELECT a FROM VALUES (0),(1),(2),(3),(4) t(a) LIMIT 3 OFFSET 1)) LIMIT 1",
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
        }
        let sql = "SELECT x FROM (SELECT 10 DIV id x FROM range(5) LIMIT 3 OFFSET 1) LIMIT 1";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 1);
    }

    #[test]
    fn sort_prefix_and_lazy_comparison_keys() {
        // This DOUBLE prefix is not unique, but the divisor is strictly positive.
        let total = "SELECT id FROM range(9007199254740992,9007199254740996) ORDER BY CAST(id AS DOUBLE), 10 DIV id LIMIT 2";
        assert_eq!(run(total, &[]).unwrap()[0].num_rows(), 2);
        assert_eq!(
            run("SELECT id FROM range(5) ORDER BY id DESC, 10 DIV id LIMIT 5", &[]).unwrap()[0].num_rows(),
            5
        );
        assert_eq!(
            run("SELECT id FROM range(5) ORDER BY id NULLS LAST, 10 DIV id", &[]).unwrap()[0].num_rows(),
            5
        );
        for sql in [
            "SELECT id FROM range(9007199254740992,9007199254740996) ORDER BY CAST(id AS DOUBLE), 10 DIV (id-9007199254740992) LIMIT 2",
            "SELECT id FROM range(5) ORDER BY id%3, 10 DIV id LIMIT 2",
            "SELECT id FROM range(5) WHERE id<2 ORDER BY 10 DIV id LIMIT 3",
            "SELECT id FROM VALUES (0),(0),(1) t(id) ORDER BY id, 10 DIV id LIMIT 2",
        ] {
            assert!(run(sql, &[]).unwrap_err().message().contains("U-sort-key-lazy"), "{sql}");
        }
        let sql = "SELECT id FROM range(5) WHERE id=0 ORDER BY 10 DIV id";
        assert!(run(sql, &[]).unwrap_err().message().contains("[U-sort-key-lazy]"));
        for key in ["+id", "id+0", "id*1"] {
            let sql = format!("SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY {key})");
            assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 5);
        }
    }

    #[test]
    fn pure_pagination_uses_proven_arithmetic_bounds() {
        for (sql, ids) in [
            ("SELECT x FROM (SELECT id+1 x FROM range(10) LIMIT 3) OFFSET 2", &[3][..]),
            ("SELECT x FROM (SELECT id+1 x FROM range(10) OFFSET 1) LIMIT 2 OFFSET 1", &[3, 4]),
        ] {
            let b = run(sql, &[]).unwrap();
            assert_eq!(b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), ids);
        }
    }

    #[test]
    fn unique_range_keys_skip_only_comparator_work() {
        assert!(
            run("SELECT id FROM range(5) WHERE id=0 ORDER BY 10 DIV id LIMIT 3", &[])
                .unwrap_err()
                .message()
                .contains("U-sort-key-lazy")
        );
        assert!(
            run("SELECT id FROM range(5) WHERE id+1=1 ORDER BY 10 DIV id LIMIT 2", &[])
                .unwrap_err()
                .message()
                .contains("U-sort-key-lazy")
        );
        for (sql, ids) in [
            ("SELECT id FROM range(5) ORDER BY id, 10 DIV id", &[0, 1, 2, 3, 4][..]),
            ("SELECT id FROM range(5) ORDER BY id, id+9223372036854775807", &[0, 1, 2, 3, 4]),
            ("SELECT id FROM range(5) ORDER BY -id, 10 DIV id LIMIT 2", &[4, 3]),
            ("SELECT id FROM range(5) ORDER BY id*2, 10 DIV id LIMIT 2", &[0, 1]),
            ("SELECT id FROM range(5) ORDER BY id DESC, 10 DIV id LIMIT 2", &[4, 3]),
            ("SELECT id FROM range(5) ORDER BY id, id+9223372036854775807 LIMIT 2", &[0, 1]),
            ("SELECT id FROM range(5) ORDER BY id%3, id, 10 DIV id LIMIT 2", &[0, 3]),
            ("SELECT id FROM range(0,5,1,1) ORDER BY id, 10 DIV id", &[0, 1, 2, 3, 4]),
            ("SELECT id FROM (SELECT id FROM range(5) LIMIT 4) ORDER BY id, 10 DIV id", &[0, 1, 2, 3]),
            ("SELECT x FROM (SELECT id x FROM range(5)) ORDER BY x, 10 DIV x LIMIT 2", &[0, 1]),
            ("SELECT id FROM range(5) ORDER BY id, id+1", &[0, 1, 2, 3, 4]),
        ] {
            let b = run(sql, &[]).unwrap();
            assert_eq!(b[0].column(0).as_any().downcast_ref::<Int64Array>().unwrap().values().as_ref(), ids);
        }
        // S7 removes the first key, making division the primary comparator.
        let constant = "SELECT id FROM range(5) ORDER BY id*0, 10 DIV id LIMIT 2";
        assert!(run(constant, &[]).unwrap_err().message().starts_with("[DIVIDE_BY_ZERO]"));
        for (sql, rows) in [
            ("SELECT id FROM range(5) ORDER BY id, id+(1 DIV 0) LIMIT 2", 2),
            ("SELECT id FROM range(5) ORDER BY id, (10 DIV id) BETWEEN 0 AND 5 LIMIT 2", 2),
            ("SELECT IF(id=0,0,x) FROM (SELECT id,10 DIV id x FROM range(5) ORDER BY id, id+1)", 5),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
    }

    #[test]
    fn volatile_projects_keep_independent_siblings_lazy() {
        for (sql, values) in [
            ("SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand(3) r FROM range(2))", &[0, 1][..]),
            (
                "SELECT x,id FROM (SELECT id,rand(1) r,10 DIV id x FROM range(3)) WHERE id>0 AND r>=0",
                &[10, 5],
            ),
            ("SELECT x,r FROM (SELECT id,rand(1) r,10 DIV id x FROM range(3)) WHERE id>0", &[10, 5]),
        ] {
            let b = run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert_eq!(
                b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(),
                values
            );
        }
        let sql = "SELECT x,r>=0 FROM (SELECT id,1 DIV id x,rand(7) r FROM range(3)) WHERE id>0 AND x>0";
        assert!(run(sql, &[]).unwrap_err().message().contains("U-notnull-guard"));
        for (sql, rows) in [
            ("SELECT * FROM (SELECT id,10 DIV (id-2) x FROM range(5) LIMIT 3) WHERE id<>2", 2),
            ("SELECT * FROM (SELECT id,10 DIV (id-1) x FROM range(3) OFFSET 2) WHERE id>0", 1),
            ("SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id)", 3),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
        for (sql, rows) in [
            ("SELECT IF(id=0,0,x) FROM (SELECT id,1 DIV id x FROM range(3) ORDER BY id DESC)", 3),
            ("SELECT * FROM (SELECT id,10 DIV (id-2) x FROM range(5) ORDER BY id LIMIT 3) WHERE id<>2", 2),
        ] {
            assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), rows, "{sql}");
        }
    }

    #[test]
    fn codegen_boundaries_and_literal_leaves() {
        let sql = "SELECT IF(id=0,0,x),r>=0 FROM (SELECT id,1 DIV id x,rand() r FROM range(2))";
        let off = &[("spark.sql.codegen.wholeStage", "false")];
        for conf in [&[][..], off, &[("spark.sql.codegen.maxFields", "2")]] {
            assert_eq!(run(sql, conf).unwrap()[0].num_rows(), 2);
        }
        let child = "(SELECT id,CASE WHEN id=0 THEN NULL ELSE id END n FROM range(5) LIMIT 3)";
        let sql = format!("SELECT id FROM {child} WHERE (n>0 OR id>9) AND 10 DIV id>0");
        assert_eq!(run(&sql, off).unwrap()[0].num_rows(), 2);
        let sql = format!("SELECT id FROM {child} WHERE (n=1) IS NOT NULL AND 10 DIV id>0");
        assert_eq!(run(&sql, &[]).unwrap()[0].num_rows(), 2);
    }

    #[test]
    fn zero_does_not_execute_a_nonlocal_filter() {
        let sql = "SELECT id FROM range(2) WHERE 10 DIV id>1 LIMIT 0";
        assert_eq!(run(sql, &[]).unwrap()[0].num_rows(), 0);
    }

    #[test]
    fn same_project_seeds_have_equal_streams() {
        let sql = "SELECT r,rand(3) FROM (SELECT rand(3) r FROM range(200))";
        assert!(run(sql, &[]).unwrap_err().message().contains("U-seed-scope"));
        let b = run("SELECT rand(7), rand(7) FROM range(200)", &[]).unwrap();
        assert_eq!(b[0].column(0), b[0].column(1));
        let draws = b[0].column(0).as_primitive::<arrow_array::types::Float64Type>();
        assert_ne!(draws.value(0), draws.value(1));
        assert!(draws.values().iter().all(|v| (0.0..1.0).contains(v)));
    }

    #[test]
    fn explicit_proto_mode_wins_over_session() {
        use crate::ir::{DataType, EvalMode, Expr, Literal, Node, Plan};
        for (mode, ansi, expected) in [
            (EvalMode::Ansi, "false", true),
            (EvalMode::Legacy, "true", false),
            (EvalMode::Try, "true", false),
        ] {
            let conf = HashMap::from([("spark.sql.ansi.enabled".into(), ansi.into())]);
            let expr = Expr::Cast {
                expr: Box::new(Expr::Literal(Literal::String("bad".into()))),
                to: DataType::Int,
                mode,
                keep_name: true,
            };
            let p =
                analyze::analyze(Plan::new(Node::Project { input: None, exprs: vec![expr] }), &conf).unwrap();
            assert_eq!(p.plan.ops.last().unwrap().fallible(), expected);
        }
    }

    #[test]
    fn nullable_operators_guard_failing_arguments() {
        for sql in [
            "SELECT (CASE WHEN id=0 THEN NULL ELSE id END) DIV id FROM range(2)",
            "SELECT CASE WHEN id=0 THEN NULL ELSE 1 END + (1 DIV id) FROM range(2)",
            "SELECT id=0 OR 1 DIV id>0, id<>0 AND 1 DIV id>0 FROM range(2)",
            "SELECT CASE WHEN id=0 THEN 0 ELSE 1 DIV id END,coalesce(id,1 DIV id) FROM range(2)",
            "SELECT 1 DIV (CASE WHEN id=0 THEN NULL ELSE 1 END) FROM range(2)",
            "SELECT (1 DIV id) DIV (CASE WHEN id=0 THEN NULL ELSE 1 END) FROM range(2)",
        ] {
            assert_eq!(run(sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"))[0].num_rows(), 2);
        }
    }
    #[test]
    fn result_stream_and_duplicate_positions() {
        let batches = run("SELECT id,id FROM range(120000)", &[]).unwrap();
        assert!(batches.len() > 1);
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 120000);
        for b in batches {
            assert_eq!(b.column(0), b.column(1));
        }
    }
    #[test]
    fn timestamp_saturates_and_floors_epoch_seconds() {
        let b=run("SELECT CAST(CAST(x AS TIMESTAMP) AS BIGINT) FROM VALUES (9223372036854775807),(-9223372036854775808),(-1),(NULL) t(x)",&[]).unwrap();
        let values =
            b.iter().flat_map(|batch| batch.column(0).as_primitive::<arrow_array::types::Int64Type>().iter());
        assert_eq!(values.collect::<Vec<_>>(), vec![Some(9223372036854), Some(-9223372036855), Some(-1), None]);
    }

    #[test]
    fn binary_contract_sentinels() {
        let left = "CASE WHEN id=0 THEN NULL ELSE 2 END";
        let bad = "CAST(CASE WHEN id=0 THEN 'bad' ELSE '1' END AS INT)";
        for op in ["+", "-", "*", "=", "<>", "<", "<=", ">", ">="] {
            let sql = format!("SELECT ({left}) {op} {bad} FROM range(2)");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(b[0].column(0).is_null(0));
            assert!(!b[0].column(0).is_null(1));
        }
        let sql = format!("SELECT ({left}) <=> {bad} FROM range(2)");
        assert!(run(&sql, &[]).unwrap_err().message().starts_with("[CAST_INVALID_INPUT]"));
        for op in ["/", "DIV", "%"] {
            let sql = format!("SELECT {bad} {op} ({left}) FROM range(2)");
            let b = run(&sql, &[]).unwrap_or_else(|e| panic!("{sql}: {e}"));
            assert!(b[0].column(0).is_null(0));
        }
    }

    #[test]
    fn decimal_narrowing_and_float_zero() {
        let b = run("SELECT CAST(IF(id=0,0.99999999999999999,NULL) AS INT), \
                     CAST(0.99999999999999999 AS BIGINT), CAST(-0e0 AS FLOAT) FROM range(2)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int32Type>().value(0), 1);
        assert_eq!(b[0].column(1).as_primitive::<arrow_array::types::Int64Type>().value(0), 0);
        assert!(b[0].column(2).as_primitive::<arrow_array::types::Float32Type>().value(0).is_sign_negative());
    }
    #[test]
    fn integral_try_cast_literals_match_row_parsing() {
        for (text, ty, expected) in [
            (" 1 ", "INT", Some(1)),
            ("+7", "TINYINT", Some(7)),
            ("\t12\n", "SMALLINT", Some(12)),
            ("0012", "BIGINT", Some(12)),
            ("1.5", "INT", None),
            ("1e2", "INT", None),
            ("\u{1f}-128\u{7f}", "TINYINT", Some(-128)),
            ("128", "TINYINT", None),
            ("-32769", "SMALLINT", None),
            ("2147483648", "INT", None),
            ("-9223372036854775808", "BIGINT", Some(i64::MIN)),
            ("9223372036854775808", "BIGINT", None),
            ("+", "INT", None),
            ("\u{a0}1", "INT", None),
        ] {
            let sql = format!(
                "SELECT TRY_CAST('{text}' AS {ty}), TRY_CAST(s AS {ty}) \
                               FROM VALUES ('{text}') t(s)"
            );
            let b = run(&sql, &[]).unwrap_or_else(|err| panic!("{sql}: {err}"));
            for col in b[0].columns() {
                let v = arrow_cast::cast(col, &ArrowType::Int64).unwrap();
                assert_eq!(
                    v.as_primitive::<arrow_array::types::Int64Type>().iter().next(),
                    Some(expected),
                    "{sql}"
                );
            }
        }
    }

    #[test]
    fn try_only_recovers_body_errors() {
        for sql in ["SELECT try_add(CAST('x' AS INT),1)", "SELECT try_add('x'+1,1)"] {
            let err = run(sql, &[]).unwrap_err();
            assert!(err.message().starts_with("[CAST_INVALID_INPUT]"), "{sql}: {err}");
        }
        let b = run("SELECT try_add(2147483647,1),try_divide(1,0),try_multiply(2147483647,3)", &[]).unwrap();
        assert!(b[0].columns().iter().all(|v| v.is_null(0)));
        for (sql, id) in [
            ("SELECT try_add('bad',1)", "try-eval"),
            ("SELECT id FROM range(0,9223372036854775807,9223372036854775806)", "range-overflow"),
        ] {
            let err = run(sql, &[]).unwrap_err();
            assert!(err.message().contains(&format!("[U-{id}]")), "{sql}: {err}");
        }
    }

    #[test]
    fn replacements_and_filter_sort_motion() {
        let b = run("SELECT nvl(null,2), ifnull(3,1 DIV 0), nullif(1,1)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int32Type>().value(0), 2);
        assert_eq!(b[0].column(1).as_primitive::<arrow_array::types::Int64Type>().value(0), 3);
        assert!(b[0].column(2).is_null(0));
        let b = run("SELECT id FROM (SELECT id FROM range(3) ORDER BY id DESC) WHERE id>0", &[]).unwrap();
        assert_eq!(b[0].column(0).as_primitive::<arrow_array::types::Int64Type>().values().as_ref(), &[2, 1]);
    }

    #[test]
    fn list_and_string_selection_only_demand_needed_arms() {
        let b = run(
            "SELECT id IN (0, 1 DIV id), id IN (0, NULL), elt(1,'ok',CAST(1 DIV 0 AS STRING)) FROM range(2)",
            &[],
        )
        .unwrap();
        assert_eq!(b[0].column(0).as_boolean().iter().collect::<Vec<_>>(), vec![Some(true), Some(true)]);
        assert_eq!(b[0].column(1).as_boolean().iter().collect::<Vec<_>>(), vec![Some(true), None]);
        assert_eq!(b[0].column(2).as_string::<i32>().value(0), "ok");
        let sql = "SELECT elt(2,'one')";
        assert!(run(sql, &[]).unwrap_err().message().starts_with("[INVALID_ARRAY_INDEX]"));
        assert!(run(sql, &[("spark.sql.ansi.enabled", "false")]).unwrap()[0].column(0).is_null(0));
        assert!(run("SELECT elt(NULL,'one')", &[]).unwrap()[0].column(0).is_null(0));
    }

    #[test]
    fn strict_right_stops_at_each_nullable_argument() {
        let b = run("SELECT substring(IF(id=0,NULL,'xyz'), IF(id=1,NULL,1), CAST(IF(id<2,'bad','2') AS INT)) FROM range(3)", &[]).unwrap();
        assert_eq!(b[0].column(0).as_string::<i32>().iter().collect::<Vec<_>>(), vec![None, None, Some("xy")]);
    }

    #[test]
    fn exact_boundaries() {
        let b=run("SELECT 9007199254740993L=CAST(9007199254740992L AS DOUBLE), 9223372036854775807L DIV 1, -7 DIV 2, -7 % 2, pmod(-7,2)",&[]).unwrap();
        assert!(b[0].column(0).as_boolean().value(0));
        assert_eq!(b[0].column(1).as_primitive::<arrow_array::types::Int64Type>().value(0), i64::MAX);
        assert_eq!(b[0].column(2).as_primitive::<arrow_array::types::Int64Type>().value(0), -3);
        for (i, v) in [(3, -1), (4, 1)] {
            assert_eq!(b[0].column(i).as_primitive::<arrow_array::types::Int32Type>().value(0), v);
        }
    }
}
